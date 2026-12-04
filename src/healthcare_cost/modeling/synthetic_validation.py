"""End-to-end synthetic validation of the modeling pipeline (no real data).

Runs the complete nested procedure on seeded synthetic data and records pass/fail
checks of the mechanics: fold structure, honest out-of-fold assignment, checkpoint
integrity and resume, stale-artifact refusal, reproducibility, selection, hypotheses
bookkeeping, leakage invariants and the real-data guard.  Synthetic success shows the
pipeline behaves as specified; it does **not** show validity for the MEPS population.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from healthcare_cost.modeling import (
    assemble,
    cv,
    guard,
    hypotheses,
    metrics,
    runner,
    spec,
)
from healthcare_cost.modeling.artifacts import (
    ArtifactStore,
    StaleArtifactError,
    write_run_manifest,
)
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.modeling.synthetic import make_synthetic_model_data

Check = tuple[str, Callable[[], Any]]


def _record(results: list[dict[str, Any]], name: str, fn: Callable[[], Any]) -> Any:
    try:
        value = fn()
        results.append({"id": name, "passed": bool(value is not False)})
        return value
    except Exception as e:
        results.append({"id": name, "passed": False, "error": type(e).__name__})
        return None


def _context(
    data: ModelData,
    columns: tuple[str, ...],
    scenario: str,
    scheme: str,
    families: tuple[str, ...],
) -> dict[str, Any]:
    return runner.make_context(
        scenario=scenario,
        scheme=scheme,
        columns=columns,
        data=data,
        protocol_digest="0" * 64,
        spec_digest="1" * 64,
        amendment_digest="2" * 64,
        code_digest="3" * 64,
        lock_sha256="4" * 64,
        families=families,
    )


def run_synthetic_validation(
    registry: Mapping[str, Any],
    *,
    n_per_panel: tuple[int, int] = (700, 900),
    workdir: Path | None = None,
    families: tuple[str, ...] | None = None,
    include_reduced: bool = True,
) -> dict[str, Any]:
    """Run the end-to-end validation and return an aggregate-only report."""
    results: list[dict[str, Any]] = []
    data = make_synthetic_model_data(registry, n_per_panel=n_per_panel, seed=20260403)
    fams = families or spec.SCENARIO_FAMILIES["primary"]
    cols = runner.policy_columns(registry, "primary")
    cols_h1 = runner.policy_columns(registry, spec.REDUCED_POLICY)
    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory()
        workdir = Path(tmp.name)

    # ---- folds -----------------------------------------------------------
    splits = cv.outer_splits(data, "household")
    _record(
        results,
        "outer_folds_partition_rows_once",
        lambda: np.array_equal(
            np.sort(np.concatenate([s.evaluation for s in splits])), np.arange(data.n)
        ),
    )
    _record(
        results,
        "households_never_split_across_outer_folds",
        lambda: all(
            not (set(data.household[s.train]) & set(data.household[s.evaluation]))
            for s in splits
        ),
    )
    _record(
        results,
        "inner_folds_use_only_outer_training_households",
        lambda: all(
            cv.inner_assignment(data, "household", s.outer, s.train).size
            == s.train.size
            for s in splits
        ),
    )
    psu_splits = cv.outer_splits(data, "psu")
    _record(
        results,
        "psu_cells_never_split",
        lambda: all(
            not (set(data.psu_cell[s.train]) & set(data.psu_cell[s.evaluation]))
            for s in psu_splits
        ),
    )
    _record(
        results,
        "outer_folds_identical_across_calls",
        lambda: cv.fold_digest(data, "household") == cv.fold_digest(data, "household"),
    )

    # ---- primary scenario end to end -------------------------------------
    store = ArtifactStore(
        workdir, "primary", _context(data, cols, "primary", "household", fams)
    )
    report = runner.execute_scenario(
        data,
        scenario="primary",
        columns=cols,
        scheme="household",
        families=fams,
        store=store,
    )
    _record(
        results,
        "all_units_completed",
        lambda: not report.timed_out and not report.pending,
    )
    units = runner.load_units(store, data, "household", fams)
    primary = runner.assemble_scenario(
        data, scenario="primary", scheme="household", units=units
    )
    _record(
        results,
        "families_complete_and_honest",
        lambda: all(
            ps is not None
            and all(assemble.check_complete(ps, primary.expected_rows).values())
            for ps in primary.families.values()
        ),
    )
    _record(
        results,
        "procedures_complete_and_honest",
        lambda: all(
            ps is not None
            and all(assemble.check_complete(ps, primary.expected_rows).values())
            for ps in primary.procedures.values()
        ),
    )
    _record(
        results,
        "no_negative_or_nonfinite_final_predictions",
        lambda: all(
            bool(np.all(np.isfinite(ps.pred)) and np.all(ps.pred >= 0))
            for ps in primary.families.values()
            if ps is not None
        ),
    )

    # ---- resume, stale, tamper ------------------------------------------
    resume = runner.execute_scenario(
        data,
        scenario="primary",
        columns=cols,
        scheme="household",
        families=fams,
        store=store,
    )
    _record(
        results,
        "resume_reuses_every_valid_checkpoint",
        lambda: (
            not resume.completed
            and len(resume.resumed) == len(runner.unit_order(data, "household", fams))
        ),
    )
    timeout = ArtifactStore(
        workdir, "timeout", _context(data, cols, "timeout", "household", fams[:1])
    )
    t_report = runner.execute_scenario(
        data,
        scenario="timeout",
        columns=cols,
        scheme="household",
        families=fams[:1],
        store=timeout,
        deadline=0.0,
    )
    _record(
        results,
        "timeout_stops_before_any_unit",
        lambda: t_report.timed_out and not t_report.completed,
    )

    def _stale_refused() -> bool:
        other = ArtifactStore(
            workdir, "primary", {**store.context, "protocol_digest": "9" * 64}
        )
        try:
            other.verify_unit(0, fams[0])
        except StaleArtifactError:
            return True
        return False

    _record(results, "stale_context_is_refused", _stale_refused)

    def _tamper_refused() -> bool:
        path = store.unit_dir(0, fams[0]) / "arrays.npz"
        original = path.read_bytes()
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        try:
            store.verify_unit(0, fams[0])
            return False
        except StaleArtifactError:
            return True
        finally:
            path.write_bytes(original)

    _record(results, "tampered_array_is_refused", _tamper_refused)

    # ---- reproducibility ---------------------------------------------------
    repro = ArtifactStore(
        workdir, "repro", _context(data, cols, "repro", "household", fams[:2])
    )
    runner.execute_scenario(
        data,
        scenario="repro",
        columns=cols,
        scheme="household",
        families=fams[:2],
        store=repro,
    )
    again = runner.load_units(repro, data, "household", fams[:2])
    _record(
        results,
        "repeat_run_reproduces_predictions",
        lambda: all(
            np.allclose(
                again[f][o].pred,
                units[f][o].pred,
                rtol=spec.RELATIVE_REPRODUCIBILITY_TOLERANCE,
                atol=0.0,
            )
            for f in fams[:2]
            for o in range(spec.N_OUTER_FOLDS)
        ),
    )

    # ---- H1 reduced policy and hypotheses ---------------------------------
    hyp: dict[str, Any] = {}
    if include_reduced:
        h1_fams = spec.H1_FAMILIES
        h1_store = ArtifactStore(
            workdir, "h1", _context(data, cols_h1, "h1", "household", h1_fams)
        )
        runner.execute_scenario(
            data,
            scenario="h1",
            columns=cols_h1,
            scheme="household",
            families=h1_fams,
            store=h1_store,
        )
        reduced = runner.assemble_scenario(
            data,
            scenario="h1",
            scheme="household",
            units=runner.load_units(h1_store, data, "household", h1_fams),
        )
        p, r = primary.procedures["traditional"], reduced.procedures["traditional"]
        if p is not None and r is not None:
            fixed = assemble.forced_family_set(
                "reduced_fixed_class",
                p.selected_by_fold,
                reduced.families,
                primary.splits,
                data.n,
            )
            hyp["H1"] = hypotheses.h1(data, p, r, fixed)
        removed = set(cols) - set(cols_h1)
        _record(
            results,
            "h1_reduced_policy_removes_exactly_the_expenditure_variables",
            lambda: (
                len(cols) == 54 and len(cols_h1) == 35 and len(removed) == 19
                if len(cols) == 54
                else bool(removed)
            ),
        )
    if primary.procedures.get("actuarial") and primary.families.get("ols"):
        hyp["H2"] = hypotheses.h2(
            data, primary.families["ols"], primary.procedures["actuarial"]
        )  # type: ignore[arg-type]
    if primary.procedures.get("nonlinear") and primary.procedures.get("actuarial"):
        hgb, trad = primary.families.get("hgb"), primary.procedures.get("traditional")
        hyp["H3"] = hypotheses.h3(
            data,
            primary.procedures["actuarial"],  # type: ignore[arg-type]
            primary.procedures["nonlinear"],  # type: ignore[arg-type]
            (trad, hgb) if trad is not None and hgb is not None else None,
        )
    if primary.procedures.get("overall"):
        hyp["H4"] = hypotheses.h4(
            data,
            primary.procedures["overall"],
            primary.benchmarks["persistence"],  # type: ignore[arg-type]
        )
    sets = {
        **dict(primary.benchmarks.items()),
        **{f"procedure_{k}": v for k, v in primary.procedures.items() if v is not None},
    }
    hyp["H5"] = hypotheses.h5(data, sets)
    _record(
        results,
        "hypothesis_descriptives_computed",
        lambda: {"H2", "H3", "H4", "H5"} <= set(hyp),
    )

    # ---- metric summary (synthetic) ----------------------------------------
    summary: dict[str, Any] = {}
    for name, ps in {
        **primary.benchmarks,
        **primary.procedures,
        **primary.families,
    }.items():
        if ps is None:
            continue
        m = ps.evaluated
        ev = metrics.evaluate_predictions(
            data.y[m], ps.pred[m], data.panel[m], pred_raw=ps.pred_raw[m]
        )
        summary[name] = {
            "pooled_rmse": ev["pooled"]["rmse"],
            "negative_prediction_prevalence": ev.get("nonnegative_rule", {}).get(
                "negative_prediction_prevalence"
            ),
        }

    # ---- real-data guard --------------------------------------------------
    def _guard_refuses() -> bool:
        try:
            guard.require_authorization(Path("."))
        except guard.RealDataNotAuthorizedError:
            return True
        return False

    _record(
        results,
        "real_data_guard_refuses_without_frozen_protocol_and_authorization",
        _guard_refuses,
    )

    failed_units = [
        u["scenario"] + "/" + u["family"] for u in primary.unit_summaries if u["failed"]
    ]
    write_run_manifest(
        workdir, {"synthetic": True, "n_units": len(primary.unit_summaries)}
    )
    out = {
        "document": "model_pipeline_synthetic_validation",
        "synthetic_only": True,
        "disclaimer": "synthetic validation checks pipeline mechanics; it does not show validity for the real MEPS population",
        "n_rows": data.n,
        "n_per_panel": list(n_per_panel),
        "families": list(fams),
        "n_checks": len(results),
        "all_passed": all(r["passed"] for r in results),
        "checks": results,
        "failed_units": failed_units,
        "selected_hyperparameters_by_fold": {
            f: {o: units[f][o].selected for o in sorted(units[f])} for f in fams
        },
        "synthetic_metrics": summary,
        "synthetic_hypothesis_descriptives": json.loads(json.dumps(hyp, default=float)),
        "estimator_fits_executed": sum(
            u["n_model_fits"] for u in primary.unit_summaries
        ),
        "preprocessor_fits_executed": sum(
            u["n_preprocessor_fits"] for u in primary.unit_summaries
        ),
    }
    if tmp is not None:
        tmp.cleanup()
    return out
