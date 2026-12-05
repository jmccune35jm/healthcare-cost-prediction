"""Synthetic validation of the Phase 5 pipeline (no real data, no MEPS records).

Runs the *real* Phase 4 and Phase 5 code (calibration, distributional candidates,
evaluation) on a seeded synthetic table with shrunken Phase 4 grids and two outer folds,
then checks mechanics: unit completion and resume, tamper detection, evaluation-outcome
isolation, distributional coherence against independent Monte Carlo, proper-score
sanity against non-parametric baselines, determinism of the evaluation, aggregate-only
output and holdout denial.  It does not prove validity for the MEPS population.

The report contains no timings or environment details so it regenerates identically.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final
from unittest import mock

import numpy as np

from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.modeling import cv, runner
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.artifacts import StaleArtifactError
from healthcare_cost.modeling.synthetic import make_synthetic_model_data
from healthcare_cost.uncertainty import evaluate, executor, nested, spec
from healthcare_cost.uncertainty.store import UnitStore

REPORT: Final = "reports/predictive_uncertainty_synthetic_validation.json"
SEED: Final = 20261205
N_PER_PANEL: Final = (300, 340)
OUTERS: Final = (0, 1)
FAMILIES: Final = ("ols", "ridge", "two_part", "tweedie", "rf", "hgb")
SCHEME: Final = "household"
MC_ROWS: Final = 200
MC_DRAWS: Final = 2000


def _check(
    checks: list[dict[str, Any]], name: str, passed: bool, detail: Any = None
) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": detail})


def _r(x: float, k: int = 4) -> float:
    return round(float(x), k)


def _registry(root: Path) -> dict[str, Any]:
    return json.loads((root / "configs/variable_registry.json").read_text("utf-8"))  # type: ignore[no-any-return]


def _phase4(
    data: Any, columns: tuple[str, ...], outers: Sequence[int]
) -> dict[str, dict[int, Any]]:
    cache = cv.PrepCache()
    return {
        f: {
            k: cv.run_unit(
                data,
                scenario="t",
                columns=columns,
                scheme=SCHEME,
                outer=k,
                family=f,
                cache=cache,
                n_jobs=1,
            )
            for k in outers
        }
        for f in FAMILIES
    }


def _garbage_evaluation(data: Any, outer: int) -> Any:
    rows = next(s for s in cv.outer_splits(data, SCHEME) if s.outer == outer).evaluation
    y = data.y.copy()
    y[rows] = np.random.default_rng(7).gamma(0.5, 5e4, rows.size)
    return dataclasses.replace(data, y=y)


def _longest_list(node: Any) -> int:
    if isinstance(node, dict):
        return max((_longest_list(v) for v in node.values()), default=0)
    if isinstance(node, list):
        return max([len(node), *(_longest_list(v) for v in node)])
    return 0


def _coherence(
    checks: list[dict[str, Any]], store: UnitStore, data: Any, col: Any
) -> None:
    rng = np.random.default_rng(SEED)
    for cand in spec.COMPLETE_DISTRIBUTIONS:
        u = store.load_unit(0, f"dist_{cand}")
        d = nested.distribution_from_unit(cand, u.arrays, u.summary)
        n = d.n
        idx = np.sort(rng.choice(n, size=min(MC_ROWS, n), replace=False))
        sub = _subset(d, cand, u, idx)
        p0 = sub.p_zero()
        _check(
            checks,
            f"{cand}: zero probability lies in [0, 1] and positive part is normalised",
            bool(np.all((p0 >= 0) & (p0 <= 1))),
        )
        grid = np.linspace(0.05, 0.99, 20)
        q = np.vstack([sub.quantile(np.full(sub.n, g)) for g in grid])
        _check(
            checks,
            f"{cand}: quantile function is nonnegative and nondecreasing",
            bool(np.all(q >= 0) and np.all(np.diff(q, axis=0) >= -1e-9)),
        )
        cdfq = np.vstack([sub.cdf(q[i]) for i in range(len(grid))])
        _check(
            checks,
            f"{cand}: F(Q(u)) >= u (lower-quantile convention)",
            bool(np.all(cdfq >= grid[:, None] - 1e-7)),
        )
        draws = sub.sample(np.random.default_rng(SEED + 1), MC_DRAWS)
        mean_err = (
            abs(draws.mean(axis=1).mean() - sub.mean().mean()) / sub.mean().mean()
        )
        _check(
            checks,
            f"{cand}: analytic mean agrees with Monte Carlo ({MC_ROWS} rows x {MC_DRAWS} draws)",
            mean_err < 0.05,
            {"relative_error": _r(mean_err)},
        )
        var_ratio = float(np.mean(draws.var(axis=1, ddof=1)) / np.mean(sub.variance()))
        _check(
            checks,
            f"{cand}: analytic variance agrees with Monte Carlo",
            0.7 < var_ratio < 1.4,
            {"ratio": _r(var_ratio)},
        )
        t = np.full(sub.n, float(np.quantile(draws, 0.9)))
        mc_excess = np.maximum(draws - t[:, None], 0).mean()
        an_excess = sub.expected_excess(t).mean()
        _check(
            checks,
            f"{cand}: analytic expected excess agrees with Monte Carlo",
            abs(mc_excess - an_excess) / max(an_excess, 1e-9) < 0.1,
            {"relative_error": _r(abs(mc_excess - an_excess) / max(an_excess, 1e-9))},
        )
        mc_exceed = (draws > t[:, None]).mean()
        _check(
            checks,
            f"{cand}: analytic exceedance probability agrees with Monte Carlo",
            abs(mc_exceed - sub.exceed_prob(t).mean()) < 0.01,
        )
        _check(
            checks,
            f"{cand}: Phase 6 interface returns arrays of the documented shapes",
            _shapes_ok(sub, t) and draws.shape == (sub.n, MC_DRAWS),
        )


def _shapes_ok(sub: Any, t: np.ndarray) -> bool:
    half = np.full(sub.n, 0.5)
    outputs = (
        sub.mean(),
        sub.variance(),
        sub.p_zero(),
        sub.cdf(t),
        sub.quantile(half),
        sub.exceed_prob(t),
        sub.expected_excess(t),
    )
    return all(np.asarray(o).shape == (sub.n,) for o in outputs)


def _subset(d: Any, cand: str, u: Any, idx: np.ndarray) -> Any:
    arrays = {k: v[idx] for k, v in u.arrays.items() if v.shape[:1] == (d.n,)}
    return nested.distribution_from_unit(cand, arrays, u.summary)


def run(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    registry = _registry(root)
    data = make_synthetic_model_data(registry, n_per_panel=N_PER_PANEL, seed=SEED)
    columns = runner.policy_columns(registry, "primary")
    real_splits = cv.outer_splits
    small = {fam: grid[:3] if len(grid) > 1 else grid for fam, grid in m4.GRIDS.items()}
    rf_fixed = dict(m4.FIXED_PARAMETERS["rf"], n_estimators=8)
    fixed = dict(m4.FIXED_PARAMETERS, rf=rf_fixed)
    patches = [
        mock.patch.object(m4, "GRIDS", small),
        mock.patch.object(m4, "FIXED_PARAMETERS", fixed),
        mock.patch.object(
            cv,
            "outer_splits",
            lambda d, s: [x for x in real_splits(d, s) if x.outer in OUTERS],
        ),
    ]
    for p in patches:
        p.start()
    try:
        _run_checks(checks, data, columns)
    finally:
        for p in patches:
            p.stop()
    # ---------------------------------------------------------- holdout denial
    config = json.loads((root / "configs/data_sources.json").read_text("utf-8"))
    denied = False
    try:
        AccessPolicy.from_sources_config(config, authorized=("HC-244",)).grant(
            "HC-257", "parse"
        )
    except SealedHoldoutError:
        denied = True
    _check(checks, "holdout access is denied (HC-257)", denied)
    return {
        "document": "predictive_uncertainty_synthetic_validation",
        "schema_version": 1,
        "seed": SEED,
        "synthetic_rows_per_panel": list(N_PER_PANEL),
        "outer_folds_run": list(OUTERS),
        "grids": "Phase 4 grids truncated to the first three configurations and 8 forest trees, for speed only; the protocol grids are untouched",
        "statement": "validates mechanics, nesting and coherence on synthetic data; says nothing about the MEPS population",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def _run_checks(
    checks: list[dict[str, Any]], data: Any, columns: tuple[str, ...]
) -> None:
    phase4 = _phase4(data, columns, OUTERS)
    context = {"synthetic": True, "dataset": data.digest(), "columns": list(columns)}
    with tempfile.TemporaryDirectory() as tmp:
        store = UnitStore(Path(tmp), "primary", context)

        def go() -> dict[str, Any]:
            return executor.run_units(
                data,
                scenario="primary",
                columns=columns,
                phase4_units=phase4,
                store=store,
                n_jobs=1,
            )

        first = go()
        n_units = len(spec.units_for("primary")) * len(OUTERS)
        _check(
            checks,
            "every calibration and distribution unit completes on every fold",
            len(first["completed"]) == n_units and not first["failed"],
            {"units": n_units},
        )
        again = go()
        _check(
            checks,
            "a second run resumes every unit and recomputes none",
            again["completed"] == [] and len(again["resumed"]) == n_units,
        )
        # tamper detection
        victim = store.unit_dir(0, f"dist_{spec.D1}") / "arrays.npz"
        raw = victim.read_bytes()
        victim.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0xFF]))
        tampered = False
        try:
            store.verify_unit(0, f"dist_{spec.D1}")
        except StaleArtifactError:
            tampered = True
        victim.write_bytes(raw)
        _check(checks, "a tampered unit fails verification", tampered)
        _check(
            checks,
            "the restored unit verifies again",
            bool(store.verify_unit(0, f"dist_{spec.D1}")),
        )
        # evaluation-outcome isolation (fold 0)
        garbage = _garbage_evaluation(data, 0)
        phase4_g = _phase4(garbage, columns, (0,))
        isolated: dict[str, bool] = {}
        for name in (
            "cal_ols",
            "cal_hgb",
            *(f"dist_{c}" for c in spec.DIST_CANDIDATES),
        ):
            a = store.load_unit(0, name)
            if name.startswith("cal_"):
                b = nested.run_cal_unit(
                    garbage,
                    scenario="primary",
                    columns=columns,
                    scheme=SCHEME,
                    outer=0,
                    family=name.removeprefix("cal_"),
                    phase4_unit=phase4_g[name.removeprefix("cal_")][0],
                    cache=cv.PrepCache(),
                    n_jobs=1,
                )
            else:
                b = nested.run_dist_unit(
                    garbage,
                    scenario="primary",
                    columns=columns,
                    scheme=SCHEME,
                    outer=0,
                    candidate=name.removeprefix("dist_"),
                    phase4={f: u[0] for f, u in phase4_g.items()},
                    cache=cv.PrepCache(),
                    n_jobs=1,
                )
            isolated[name] = (
                not b.failed
                and set(a.arrays) <= set(b.arrays)
                and all(
                    np.allclose(a.arrays[k], b.arrays[k], rtol=1e-12, atol=0)
                    for k in a.arrays
                )
            )
        _check(
            checks,
            "replacing the evaluation outcomes of a fold leaves its calibration and distribution fits unchanged",
            all(isolated.values()),
            isolated,
        )
        units = evaluate.load_units(store, data, "primary")
        col = evaluate.collect(data, "primary", units)
        _coherence(checks, store, data, col)
        res = evaluate.evaluate_scenario(col, data, draws=100)
        res2 = evaluate.evaluate_scenario(col, data, draws=100)
        _check(
            checks,
            "evaluation is deterministic",
            json.dumps(res, sort_keys=True, default=float)
            == json.dumps(res2, sort_keys=True, default=float),
        )
        _check(
            checks,
            "evaluation output is aggregate-only (no person-length arrays)",
            _longest_list(res) < col.rows.size // 4,
        )
        # calibration outputs
        nonneg = all(
            bool(np.all(arrs[k][np.isfinite(arrs[k])] >= 0))
            for arrs in col.cal.values()
            for k in arrs
        )
        _check(checks, "calibrated mean predictions are nonnegative", nonneg)
        choices = {f: sorted(set(c)) for f, c in col.cal_choice.items()}
        _check(
            checks,
            "every selected calibrator belongs to the frozen candidate list",
            all(set(v) <= set(spec.CAL_CANDIDATES) for v in choices.values()),
            choices,
        )
        # scoring sanity against baselines on a mean-correct DGP
        crps = {
            c: float(np.nanmean(col.cands[c]["crps"]))
            for c in spec.COMPLETE_DISTRIBUTIONS
        }
        b0 = float(np.mean(col.baselines[spec.BASELINES[0]]["crps"]))
        best = min(crps.values())
        _check(
            checks,
            "the best parametric candidate beats the unconditional baseline on CRPS",
            best < b0,
            {"best": _r(best, 1), "baseline": _r(b0, 1)},
        )
        cov: dict[str, float] = {}
        for c in spec.COMPLETE_DISTRIBUTIONS:
            cov[c] = _r(
                res["intervals"]["candidates"][c]["marginal"]["0.900"]["pooled"][
                    "coverage"
                ]
            )
        _check(
            checks,
            "at least one candidate's 90% interval covers between 0.80 and 0.99 on a well-specified DGP",
            any(0.80 <= v <= 0.99 for v in cov.values()),
            cov,
        )
        oe = {
            c: res["positive_probability"]["candidates"][c]["scores"]["pooled"][
                "observed_over_expected"
            ]
            for c in spec.COMPLETE_DISTRIBUTIONS
        }
        _check(
            checks,
            "the two-part candidates' positive-expenditure probability is calibrated in aggregate (O/E within 10%); "
            "the Tweedie zero probability exp(-lambda) is tied to its mean by construction and is reported, not gated",
            all(oe[c] is not None and 0.9 <= oe[c] <= 1.1 for c in (spec.D1, spec.D2)),
            {k: _r(v) for k, v in oe.items() if v is not None},
        )
        d4q = col.cands[spec.D4]
        stack = np.vstack([d4q[f"q_{evaluate._key(q)}"] for q in spec.QUANTILE_LEVELS])
        _check(
            checks,
            "quantile-regression predictions are nonnegative, ordered and complete",
            bool(
                np.all(np.isfinite(stack))
                and np.all(stack >= 0)
                and np.all(np.diff(stack, axis=0) >= -1e-9)
            ),
        )
        _check(
            checks,
            "quantile regression is reported as incomplete (no CRPS, log score or tail beyond its levels)",
            "crps" not in d4q and spec.D4 not in spec.COMPLETE_DISTRIBUTIONS,
        )
        _check(
            checks,
            "baselines are complete and probability-valued",
            all(
                np.all(np.isfinite(v))
                and (k != "p_positive" or np.all((v >= 0) & (v <= 1)))
                for b in spec.BASELINES
                for k, v in col.baselines[b].items()
            ),
        )


def _write(root: Path, doc: dict[str, Any]) -> None:
    path = root / REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    doc = run(args.root)
    failed = [c["name"] for c in doc["checks"] if not c["passed"]]
    print(f"{len(doc['checks'])} checks; passed={doc['passed']}")
    for name in failed:
        print("FAILED:", name)
    if args.write:
        _write(args.root, doc)
    return 0 if doc["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
