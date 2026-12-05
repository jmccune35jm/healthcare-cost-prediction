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
    estimators,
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


class _FailingFitter(estimators.FamilyFitter):
    """Test double: every configuration fails in one prescribed outer fold."""

    def __init__(self, inner: estimators.FamilyFitter, family: str, outer: int | None):
        self.inner = inner
        self.family = family
        self.seeds = (
            {cv.model_seed(outer, j) for j in range(4)} if outer is not None else set()
        )

    def fit_predict(self, x_train, y_train, x_test, ctx, config_ids=None):  # type: ignore[no-untyped-def]
        if ctx.seed in self.seeds:
            ids = (
                list(config_ids)
                if config_ids is not None
                else spec.grid_ids(self.family)
            )
            return {
                cid: estimators.ConfigOutcome(failure="solver_error", detail="injected")
                for cid in ids
            }
        return self.inner.fit_predict(x_train, y_train, x_test, ctx, config_ids)


def _refuses_incomplete(ps: assemble.PredictionSet, data: ModelData) -> bool:
    try:
        hypotheses.h2(data, ps, ps)
    except assemble.IncompleteSetError:
        return True
    return False


def _perturb_later_panel(data: ModelData) -> ModelData:
    """Copy of ``data`` with different Panel 27 outcomes (to prove they are not used)."""
    from dataclasses import replace

    later = data.panel == cv.LATER_PANEL
    y = data.y.copy()
    y[later] = y[later] * 3.0 + 1000.0
    return replace(data, y=y)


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
            ps.complete
            and all(assemble.check_complete(ps, primary.expected_rows).values())
            for ps in primary.families.values()
        ),
    )
    _record(
        results,
        "procedures_complete_and_honest",
        lambda: all(
            ps.complete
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
        if p.complete and r.complete:
            same_class = assemble.forced_family_set(
                "reduced_same_class",
                p.selected_by_fold,
                reduced.families,
                primary.splits,
                data.n,
            )
            hyp["H1"] = hypotheses.h1(data, p, r, same_class, primary.splits)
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
    ols_set = primary.families.get("ols")
    actuarial = primary.procedures.get("actuarial")
    nonlinear = primary.procedures.get("nonlinear")
    if ols_set is not None and actuarial is not None:
        standalone = {
            f: primary.families[f]
            for f in ("two_part", "tweedie", "ridge")
            if f in primary.families
        }
        hyp["H2"] = hypotheses.h2(data, ols_set, actuarial, standalone, primary.splits)
    if nonlinear is not None and actuarial is not None:
        hgb, trad = primary.families.get("hgb"), primary.procedures.get("traditional")
        hyp["H3"] = hypotheses.h3(
            data,
            actuarial,
            nonlinear,
            (trad, hgb) if trad is not None and hgb is not None else None,
            primary.splits,
        )
    if primary.procedures.get("overall"):
        hyp["H4"] = hypotheses.h4(
            data, primary.procedures["overall"], primary.benchmarks["persistence"]
        )
    sets = {
        **dict(primary.benchmarks.items()),
        **{f"procedure_{k}": v for k, v in primary.procedures.items()},
    }
    hyp["H5"] = hypotheses.h5(data, sets)
    _record(
        results,
        "hypothesis_descriptives_computed",
        lambda: {"H1", "H2", "H3", "H4", "H5"} <= set(hyp) or not include_reduced,
    )

    # ---- metric summary (synthetic) ----------------------------------------
    summary: dict[str, Any] = {}
    for name, ps in {
        **primary.benchmarks,
        **primary.procedures,
        **primary.families,
    }.items():
        m = ps.evaluated
        ev = metrics.evaluate_predictions(
            data.y[m], ps.pred[m], data.panel[m], pred_raw=ps.pred_raw[m]
        )
        summary[name] = {
            "person_pooled_rmse": ev["pooled"]["rmse"],
            "equal_panel_rmse": ev["equal_panel"]["rmse"],
            "negative_prediction_prevalence": ev.get("nonnegative_rule", {}).get(
                "negative_prediction_prevalence"
            ),
        }

    # ---- failure policy (amendment 002, R3) --------------------------------
    mech_fams = ("ols", "tweedie", "two_part")
    mech_cols = cols

    def _run_with_failures(
        tag: str, failing: dict[str, int | None]
    ) -> runner.ScenarioPredictions:
        """Force every configuration of a family to fail in one outer fold."""
        originals = dict(estimators.FITTERS)
        try:
            for fam, outer in failing.items():
                estimators.FITTERS[fam] = _FailingFitter(originals[fam], fam, outer)
            st = ArtifactStore(
                workdir, tag, _context(data, mech_cols, tag, "household", mech_fams)
            )
            runner.execute_scenario(
                data,
                scenario=tag,
                columns=mech_cols,
                scheme="household",
                families=mech_fams,
                store=st,
            )
            return runner.assemble_scenario(
                data,
                scenario=tag,
                scheme="household",
                units=runner.load_units(st, data, "household", mech_fams),
            )
        finally:
            estimators.FITTERS.update(originals)

    one = _run_with_failures("fail_one_fold", {"tweedie": 1})
    tw = one.families["tweedie"]
    act = one.procedures["actuarial"]
    _record(
        results,
        "family_failing_in_one_fold_is_labelled_incomplete",
        lambda: (not tw.complete) and 1 in tw.failed_folds and not tw.evaluated.all(),
    )
    _record(
        results,
        "incomplete_family_is_never_scored_on_a_subset",
        lambda: _refuses_incomplete(tw, data),
    )
    _record(
        results,
        "failed_predictions_are_not_historical_means",
        lambda: bool(np.all(np.isnan(tw.pred[~tw.evaluated]))),
    )
    _record(
        results,
        "procedure_uses_remaining_valid_families_in_the_failed_fold_only",
        lambda: (
            act.complete
            and act.roster_by_fold[1] == ("two_part",)
            and all(
                act.roster_by_fold[o] == ("tweedie", "two_part") for o in (0, 2, 3, 4)
            )
            and set(act.failed_families_by_fold) == {1}
        ),
    )
    reference = primary.procedures["actuarial"]
    _record(
        results,
        "failure_in_one_fold_does_not_change_other_folds_selection",
        lambda: all(
            act.selected_by_fold[o] == reference.selected_by_fold[o]
            for o in (0, 2, 3, 4)
        ),
    )
    both = _run_with_failures("fail_all_actuarial", {"tweedie": 1, "two_part": 1})
    _record(
        results,
        "procedure_with_no_valid_family_in_a_fold_is_incomplete",
        lambda: (
            (not both.procedures["actuarial"].complete)
            and 1 in both.procedures["actuarial"].failed_folds
            and both.procedures["traditional"].complete
        ),
    )

    # ---- Panel 26 -> Panel 27 with the full roster and no Panel 27 influence --
    temporal_fams = spec.SCENARIO_FAMILIES["panel26_to_panel27"]

    def _temporal(tag: str, d: ModelData) -> runner.ScenarioPredictions:
        st = ArtifactStore(
            workdir, tag, _context(d, cols, tag, "temporal", temporal_fams)
        )
        runner.execute_scenario(
            d,
            scenario=tag,
            columns=cols,
            scheme="temporal",
            families=temporal_fams,
            store=st,
        )
        return runner.assemble_scenario(
            d,
            scenario=tag,
            scheme="temporal",
            units=runner.load_units(st, d, "temporal", temporal_fams),
        )

    t_a = _temporal("temporal_a", data)
    shifted = _perturb_later_panel(data)
    t_b = _temporal("temporal_b", shifted)
    _record(
        results,
        "temporal_trains_on_panel_26_only_and_evaluates_panel_27",
        lambda: all(
            set(data.panel[s.train]) == {cv.EARLIER_PANEL}
            and set(data.panel[s.evaluation]) == {cv.LATER_PANEL}
            for s in t_a.splits
        ),
    )
    _record(
        results,
        "temporal_uses_the_full_primary_roster_including_random_forest",
        lambda: (
            "rf" in t_a.families and "rf" in t_a.procedures["overall"].roster_by_fold[0]
        ),
    )
    _record(
        results,
        "panel_27_outcomes_do_not_influence_panel_26_selection",
        lambda: (
            all(
                t_a.families[f].selected_by_fold == t_b.families[f].selected_by_fold
                and t_a.families[f].inner_score_by_fold
                == t_b.families[f].inner_score_by_fold
                for f in temporal_fams
            )
            and t_a.procedures["overall"].selected_by_fold
            == t_b.procedures["overall"].selected_by_fold
        ),
    )

    # ---- restricted-roster (no random forest) matched assembly ---------------
    restricted = runner.assemble_scenario(
        data,
        scenario="primary",
        scheme="household",
        units=units,
        roster_excluding=spec.RESTRICTED_ROSTER_EXCLUDES,
    )
    _record(
        results,
        "restricted_roster_excludes_rf_and_is_labelled",
        lambda: (
            all(
                "rf" not in r
                for ps in restricted.procedures.values()
                for r in ps.roster_by_fold.values()
            )
            and all(
                ps.restricted_roster_excluding == ("rf",)
                for ps in restricted.procedures.values()
            )
            and all(
                ps.restricted_roster_excluding == ()
                for ps in primary.procedures.values()
            )
        ),
    )

    # ---- full-development selection (refit predictions are in-sample) -------------
    full_fams = ("ols", "tweedie")
    full_store = ArtifactStore(
        workdir, "full", _context(data, cols, "full", "full", full_fams)
    )
    runner.execute_scenario(
        data,
        scenario="full",
        columns=cols,
        scheme="full",
        families=full_fams,
        store=full_store,
    )
    full_splits = cv.outer_splits(data, "full")
    _record(
        results,
        "full_development_scheme_trains_on_all_rows_with_inner_seed_base_plus_5",
        lambda: (
            len(full_splits) == 1
            and full_splits[0].outer == spec.FULL_DEVELOPMENT_OUTER == 5
            and full_splits[0].train.size == data.n
            and np.array_equal(
                cv.inner_assignment(data, "full", 5, full_splits[0].train),
                cv.inner_assignment(data, "household", 5, full_splits[0].train),
            )
        ),
    )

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
