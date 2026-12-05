"""Fit-count and runtime budget (counts exact; timing from *synthetic* benchmarks only).

Counts follow the evaluation structure in ``cv.run_unit`` and are exact for the
nominal path (no failures, no refit fallback): per (scenario, outer fold, family) the
number of estimator fits is ``3 inner folds x fits(grid)`` plus one refit of the
selected configuration.  The two-part family fits each distinct logistic ``C`` and each
distinct Gamma ``alpha`` once per fold (7 component fits for the 12-configuration
grid) instead of 12 x 2.

Reuse that does not violate fold isolation: preprocessed inner-fold matrices are shared
by the families of the same preprocessing kind inside one (scenario, outer fold); the
reduced-policy (H1) scenario is a separate scenario with its own preprocessing; the
survey-weighted sensitivity F and all hypothesis computations reuse stored out-of-fold
predictions and fit nothing; no fit is duplicated across hypotheses because H1-H4 are
computed from the same stored prediction sets.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from healthcare_cost.modeling import cv, spec
from healthcare_cost.modeling.cv import _count_fits
from healthcare_cost.modeling.data import ModelData

REAL_COHORT_A_ROWS = (6579, 8109)  # frozen cohort A sizes (public aggregate counts)
SAFETY_FACTOR = 1.5  # applied to synthetic timings (real convergence may be slower)


def fits_per_unit(family: str) -> dict[str, int]:
    ids = spec.grid_ids(family)
    one = _count_fits(family, ids)
    refit = _count_fits(family, [ids[0]])
    return {
        "per_inner_fold": one,
        "inner_folds": spec.N_INNER_FOLDS * one,
        "refit": refit,
        "total": spec.N_INNER_FOLDS * one + refit,
    }


def scenario_fit_counts(
    scenario: str, families: Sequence[str], n_outer: int
) -> dict[str, Any]:
    per_family = {f: fits_per_unit(f) for f in families}
    kinds = sorted({spec.PREPROCESSING_KIND[f] for f in families})
    return {
        "scenario": scenario,
        "outer_folds": n_outer,
        "families": list(families),
        "units": n_outer * len(families),
        "estimator_fits_per_outer_fold": {f: v["total"] for f, v in per_family.items()},
        "estimator_fits_total": n_outer * sum(v["total"] for v in per_family.values()),
        "preprocessor_fits_total": n_outer * len(kinds) * (spec.N_INNER_FOLDS + 1),
    }


def scenario_outer_folds(scheme: str) -> int:
    return 1 if scheme in ("temporal", "full") else spec.N_OUTER_FOLDS


def plan_fit_counts() -> list[dict[str, Any]]:
    out = []
    for sc in spec.SCENARIO_PLAN:
        if sc["kind"] == "evaluation_only":
            out.append(
                {
                    "scenario": sc["name"],
                    "units": 0,
                    "estimator_fits_total": 0,
                    "note": "evaluation of stored primary predictions; no fits",
                }
            )
            continue
        fams = spec.SCENARIO_FAMILIES[sc["name"]]
        out.append(
            scenario_fit_counts(
                sc["name"], fams, scenario_outer_folds(sc["fold_scheme"])
            )
        )
    return out


def benchmark_units(
    data: ModelData,
    columns: tuple[str, ...],
    families: Sequence[str],
    *,
    scheme: str = "household",
    outer: int = 0,
    n_jobs: int = spec.MAX_WORKERS,
) -> dict[str, Any]:
    """Wall-clock seconds of one outer fold of each family on (synthetic) ``data``."""
    cache = cv.PrepCache()
    t_start = time.perf_counter()
    timings: dict[str, Any] = {}
    for family in families:
        res = cv.run_unit(
            data,
            scenario="benchmark",
            columns=columns,
            scheme=scheme,
            outer=outer,
            family=family,
            cache=cache,
            n_jobs=n_jobs,
        )
        timings[family] = {
            "seconds": res.seconds,
            "estimator_fits": res.n_model_fits,
            "failed": res.failed,
            "inner_failures": len(res.inner_failures),
        }
    return {
        "n_rows": data.n,
        "n_outer_training_rows": int(
            next(
                s for s in cv.outer_splits(data, scheme) if s.outer == outer
            ).train.size
        ),
        "synthetic": True,
        "families": timings,
        "total_seconds": time.perf_counter() - t_start,
    }


def estimate_runtime(timings: Mapping[str, Any]) -> dict[str, Any]:
    """Extrapolate per-scenario hours from per-family seconds (outer fold 0)."""
    per_family = {f: v["seconds"] for f, v in timings["families"].items()}
    scenarios: list[dict[str, Any]] = []
    cumulative = 0.0
    for sc in spec.SCENARIO_PLAN:
        if sc["kind"] == "evaluation_only":
            scenarios.append(
                {
                    "scenario": sc["name"],
                    "hours": 0.0,
                    "cumulative_hours": cumulative / 3600,
                }
            )
            continue
        fams = spec.SCENARIO_FAMILIES[sc["name"]]
        folds = scenario_outer_folds(sc["fold_scheme"])
        # temporal training uses ~half of the rows and the full-development training
        # partition is all rows (1.25x an outer-training partition): scale by row ratio
        scale = {"temporal": 0.5, "full": 1.25}.get(sc["fold_scheme"], 1.0)
        missing = [f for f in fams if f not in per_family]
        if missing:
            raise ValueError(f"no timing for families {missing}")
        sec = folds * scale * sum(per_family[f] for f in fams) * SAFETY_FACTOR
        cumulative += sec
        scenarios.append(
            {
                "scenario": sc["name"],
                "required": sc["required"],
                "hours": sec / 3600,
                "cumulative_hours": cumulative / 3600,
            }
        )
    return {
        "safety_factor": SAFETY_FACTOR,
        "scenarios": scenarios,
        "total_hours": cumulative / 3600,
        "budget_hours": spec.PLANNING_BUDGET_HOURS,
        "within_budget": cumulative / 3600 <= spec.PLANNING_BUDGET_HOURS,
    }


def realistic_size_data(registry: Mapping[str, Any], seed: int = 20260402) -> ModelData:
    from healthcare_cost.modeling.synthetic import make_synthetic_model_data

    return make_synthetic_model_data(
        registry, n_per_panel=REAL_COHORT_A_ROWS, seed=seed
    )


def summarize_row_counts(data: ModelData) -> dict[str, Any]:
    splits = cv.outer_splits(data, "household")
    return {
        "n": data.n,
        "outer_training_rows": [int(s.train.size) for s in splits],
        "outer_evaluation_rows": [int(s.evaluation.size) for s in splits],
        "median_eval": float(np.median([s.evaluation.size for s in splits])),
    }
