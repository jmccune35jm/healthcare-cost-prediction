"""Single source of truth for the Phase 4A model-development protocol constants.

Everything the protocol document and JSON state about grids, seeds, tolerances,
failure reasons and procedures is *read from this module* by the protocol builder,
and the verifier re-derives it, so the written protocol cannot drift from the code.

Nothing here fits anything.  Grids and rules are fixed from mathematical and
implementation arguments (documented in ``docs/model_development_protocol.md``),
never from empirical performance.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Final

# --------------------------------------------------------------------------- seeds
OUTER_FOLD_SEED: Final = 2026120201  # frozen: household outer folds
INNER_FOLD_SEED_BASE: Final = 20261202010  # frozen: + outer fold index (0..4)
MODEL_SEED: Final = 2026120204  # frozen model seed
TEMPORAL_INNER_FOLD_SEED: Final = 20261202015  # protocol-defined (sensitivity B only)
N_OUTER_FOLDS: Final = 5
FULL_DEVELOPMENT_OUTER: Final = (
    5  # pseudo outer index of the full-development selection
)
N_INNER_FOLDS: Final = 3
MAX_WORKERS: Final = 2
MAX_THREADS: Final = 2
MAX_CONFIGS_PER_FAMILY: Final = 12
PLANNING_BUDGET_HOURS: Final = 2.0

# ----------------------------------------------------------------- numerical policy
TIE_RELATIVE_TOLERANCE: Final = (
    1e-6  # relative, on the person-pooled inner-validation MSE
)
RANK_RCOND: Final = (
    1e-10  # OLS least-squares singular-value cutoff (standardized design)
)
REDUNDANCY_TOLERANCE: Final = (
    1e-10  # residual variance share below which a column is redundant
)
MIN_COLUMN_COUNT: Final = 10  # training rows needed for a level / state indicator
MIN_CLASS_COUNT: Final = 10  # each class of the logistic part needs this many rows
MIN_POSITIVE_COUNT: Final = 30  # positive rows needed for the Gamma part
PREDICTION_EXPLOSION_FACTOR: Final = (
    10.0  # raw prediction > factor * max(train y) is invalid
)
SOLVER_MAX_ITER: Final = 2000
SOLVER_TOL: Final = 1e-6
DEVIANCE_POWER: Final = 1.5  # common evaluation deviance power (not a fitting power)
DEVIANCE_PREDICTION_FLOOR: Final = (
    1.0  # constant-2024 dollars, evaluation deviance only
)
RELATIVE_REPRODUCIBILITY_TOLERANCE: Final = (
    1e-8  # repeat-run predictions (same machine)
)
CROSS_PLATFORM_TOLERANCE: Final = 1e-6  # relative, documented, not asserted in tests

# ------------------------------------------------------------------------- policies
PRIMARY_POLICY: Final = "primary"
REDUCED_POLICY: Final = "no_prior_year_expenditure"
FEATURE_POLICIES: Final = (
    "primary",
    "no_prior_year_expenditure",
    "demographic_ablation",
    "demographic_sensitivity",
    "condition_flag_sensitivity",
)
#: dollar-valued columns that are always ordered *last* for deterministic
#: redundancy pruning (an exact accounting total is dropped before its components)
REDUNDANCY_LAST: Final = ("TOTEXPY1",)

# ---------------------------------------------------------------------- families
#: complexity order used for deterministic tie-breaking across families
#: (simplest first; the frozen rule is "ties: the simpler model")
FAMILY_SIMPLICITY_ORDER: Final = ("ols", "tweedie", "two_part", "hgb", "rf")

BENCHMARK_FAMILIES: Final = ("mean", "persistence")
TUNED_FAMILIES: Final = ("ols", "ridge", "two_part", "tweedie", "rf", "hgb")
ALL_FAMILIES: Final = (*BENCHMARK_FAMILIES, *TUNED_FAMILIES)

#: protocol label -> (family key, frozen-specification label or None)
PROTOCOL_LABELS: Final = {
    "M0": ("mean", None),
    "M1": ("persistence", "frozen M0 (history ranking by TOTEXPY1; H4 comparator)"),
    "M2": ("ols", "frozen M1"),
    "M3": ("ridge", None),
    "M4": ("two_part", "frozen M3"),
    "M5": ("tweedie", "frozen M2"),
    "M6": ("rf", None),
    "M7": ("hgb", "frozen M4"),
}

PROCEDURES: Final[dict[str, tuple[str, ...]]] = {
    "traditional": ("ols", "tweedie", "two_part"),
    "actuarial": ("tweedie", "two_part"),
    "nonlinear": ("hgb", "rf"),
    "overall": ("ols", "tweedie", "two_part", "hgb", "rf"),
}
#: families fitted under the H1 reduced policy (the traditional roster only)
H1_FAMILIES: Final = PROCEDURES["traditional"]


@dataclass(frozen=True)
class Config:
    """One hyperparameter configuration (``id`` is stable and human readable)."""

    id: str
    params: dict[str, Any]


def _cfg(prefix: str, **params: Any) -> Config:
    parts = [f"{k}={'None' if v is None else v}" for k, v in params.items()]
    return Config(id=f"{prefix}|" + ",".join(parts), params=dict(params))


def _grid_ridge() -> tuple[Config, ...]:
    # most regularized (simplest) first
    return tuple(_cfg("ridge", alpha=a) for a in (1000.0, 100.0, 10.0, 1.0, 0.1))


def _grid_two_part() -> tuple[Config, ...]:
    # simplest first: small C (strong logistic penalty), large Gamma alpha
    return tuple(
        _cfg("two_part", C=c, alpha=a)
        for c, a in itertools.product((0.1, 1.0, 10.0), (1.0, 0.1, 0.01, 0.0))
    )


def _grid_tweedie() -> tuple[Config, ...]:
    return tuple(
        _cfg("tweedie", alpha=a, power=p)
        for a, p in itertools.product((1.0, 0.1, 0.01, 0.0), (1.1, 1.5, 1.9))
    )


def _grid_rf() -> tuple[Config, ...]:
    return tuple(
        _cfg("rf", max_depth=d, min_samples_leaf=leaf, max_features=mf)
        for d, leaf, mf in itertools.product((8, 16, None), (30, 10), (0.5, 1.0))
    )


def _grid_hgb() -> tuple[Config, ...]:
    return tuple(
        _cfg(
            "hgb",
            loss=loss,
            max_leaf_nodes=leaves,
            learning_rate=lr,
            max_iter=iters,
        )
        for loss, leaves, (lr, iters) in itertools.product(
            ("squared_error", "poisson"), (8, 16, 32), ((0.1, 100), (0.03, 300))
        )
    )


GRIDS: Final[dict[str, tuple[Config, ...]]] = {
    "ols": (_cfg("ols"),),
    "ridge": _grid_ridge(),
    "two_part": _grid_two_part(),
    "tweedie": _grid_tweedie(),
    "rf": _grid_rf(),
    "hgb": _grid_hgb(),
}

#: fixed (non-tuned) estimator settings
FIXED_PARAMETERS: Final[dict[str, dict[str, Any]]] = {
    "ols": {"solver": "numpy.linalg.lstsq (gelsd)", "rcond": RANK_RCOND},
    "ridge": {"solver": "cholesky", "fit_intercept": True},
    "two_part": {
        "logistic": {
            "penalty": "l2",
            "solver": "lbfgs",
            "max_iter": SOLVER_MAX_ITER,
            "tol": SOLVER_TOL,
        },
        "gamma": {
            "link": "log",
            "solver": "lbfgs",
            "max_iter": SOLVER_MAX_ITER,
            "tol": SOLVER_TOL,
            "fit_on": "positive outcomes only",
        },
    },
    "tweedie": {
        "link": "log",
        "solver": "lbfgs",
        "max_iter": SOLVER_MAX_ITER,
        "tol": SOLVER_TOL,
    },
    "rf": {
        "n_estimators": 200,
        "criterion": "squared_error",
        "bootstrap": True,
        "n_jobs": MAX_WORKERS,
    },
    "hgb": {
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
        "max_depth": None,
        "max_bins": 255,
        "early_stopping": False,
    },
}

PREPROCESSING_KIND: Final = {
    "ols": "linear",
    "ridge": "linear",
    "two_part": "glm",
    "tweedie": "glm",
    "rf": "tree",
    "hgb": "tree",
}


def _check_grids() -> None:
    for fam, grid in GRIDS.items():
        if len(grid) > MAX_CONFIGS_PER_FAMILY:
            raise ValueError(
                f"{fam}: more than {MAX_CONFIGS_PER_FAMILY} configurations"
            )
        if len({c.id for c in grid}) != len(grid):
            raise ValueError(f"{fam}: duplicate configuration ids")


_check_grids()


def grid_ids(family: str) -> tuple[str, ...]:
    return tuple(c.id for c in GRIDS[family])


def config_by_id(family: str, config_id: str) -> Config:
    for cfg in GRIDS[family]:
        if cfg.id == config_id:
            return cfg
    raise KeyError(f"{family}: unknown configuration {config_id!r}")


# --------------------------------------------------------------------- failures
FAILURE_REASONS: Final = (
    "not_converged",
    "nonfinite_coefficients",
    "nonfinite_prediction",
    "prediction_explosion",
    "degenerate_class",
    "too_few_positives",
    "solver_error",
    "numerical_warning",
)

# ------------------------------------------------------------------- scenarios
#: (name, policy, fold scheme, families, priority, kind) -- run order is the order here
#: kinds: "tuned" (independently tuned) or "fixed_hyperparameter" (reuse selected
#: hyperparameters) or "evaluation_only" (no refit)
SCENARIO_PLAN: Final[tuple[dict[str, Any], ...]] = (
    {
        "name": "primary",
        "policy": "primary",
        "fold_scheme": "household",
        "priority": 1,
        "kind": "tuned",
        "required": True,
        "role": "H1-H5 primary candidates, H4 ranking, all benchmarks",
    },
    {
        "name": "h1_no_prior_year",
        "policy": "no_prior_year_expenditure",
        "fold_scheme": "household",
        "priority": 2,
        "kind": "tuned",
        "required": True,
        "role": "H1 reduced-policy comparator (traditional roster only)",
    },
    {
        "name": "weighted_evaluation",
        "policy": "primary",
        "fold_scheme": "household",
        "priority": 3,
        "kind": "evaluation_only",
        "required": True,
        "role": "sensitivity F: survey-weighted B/C evaluation of stored primary predictions",
    },
    {
        "name": "demographic_ablation",
        "policy": "demographic_ablation",
        "fold_scheme": "household",
        "priority": 4,
        "kind": "tuned",
        "required": True,
        "role": "sensitivity C",
    },
    {
        "name": "psu_grouped",
        "policy": "primary",
        "fold_scheme": "psu",
        "priority": 5,
        "kind": "tuned",
        "required": True,
        "role": "sensitivity A",
    },
    {
        "name": "panel26_to_panel27",
        "policy": "primary",
        "fold_scheme": "temporal",
        "priority": 6,
        "kind": "tuned",
        "required": True,
        "role": "sensitivity B: full primary roster (incl. random forest); every preprocessing, tuning and family-selection decision uses Panel 26 only; evaluated on Panel 27",
    },
    {
        "name": "demographic_sensitivity",
        "policy": "demographic_sensitivity",
        "fold_scheme": "household",
        "priority": 7,
        "kind": "tuned",
        "required": True,
        "role": "sensitivity D (socioeconomic)",
    },
    {
        "name": "condition_flag_sensitivity",
        "policy": "condition_flag_sensitivity",
        "fold_scheme": "household",
        "priority": 8,
        "kind": "tuned",
        "required": True,
        "role": "sensitivity E",
    },
    {
        "name": "nominal_dollars",
        "policy": "primary",
        "fold_scheme": "household",
        "priority": 9,
        "kind": "tuned",
        "required": False,
        "role": "sensitivity G (optional; deferred first if the budget is exceeded)",
    },
    {
        "name": "full_development_selection",
        "policy": "primary",
        "fold_scheme": "full",
        "priority": 10,
        "kind": "tuned",
        "required": True,
        "role": "post-evaluation full-development selection (training-only inner folds, inner seed base + 5); refit predictions are in-sample, never out-of-sample estimates",
    },
    {
        "name": "full_development_h1_reduced",
        "policy": "no_prior_year_expenditure",
        "fold_scheme": "full",
        "priority": 11,
        "kind": "tuned",
        "required": True,
        "role": "full-development selection of the H1-reduced traditional procedure",
    },
)

FOLD_SCHEMES: Final = ("household", "psu", "temporal", "full")

#: families fitted (and tuned) per scenario; fixed in advance from cost, not results
SCENARIO_FAMILIES: Final[dict[str, tuple[str, ...]]] = {
    "primary": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
    "h1_no_prior_year": H1_FAMILIES,
    "demographic_ablation": ("ols", "two_part", "tweedie", "hgb"),
    "psu_grouped": ("ols", "two_part", "tweedie", "hgb"),
    "panel26_to_panel27": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
    "demographic_sensitivity": ("ols", "two_part", "tweedie", "hgb"),
    "condition_flag_sensitivity": ("ols", "two_part", "tweedie", "hgb"),
    "nominal_dollars": ("ols", "two_part", "tweedie", "hgb"),
    "full_development_selection": ("ols", "ridge", "two_part", "tweedie", "rf", "hgb"),
    "full_development_h1_reduced": H1_FAMILIES,
}

#: scenarios whose selection rosters exclude random forest (labelled restricted-roster;
#: never a full-roster comparison); compared with the primary result restricted alike
RESTRICTED_ROSTER_EXCLUDES: Final = ("rf",)
RESTRICTED_ROSTER_SCENARIOS: Final = (
    "demographic_ablation",
    "psu_grouped",
    "demographic_sensitivity",
    "condition_flag_sensitivity",
    "nominal_dollars",
)


def procedure_roster(name: str) -> tuple[str, ...]:
    return PROCEDURES[name]


def simplicity_rank(family: str) -> int:
    return FAMILY_SIMPLICITY_ORDER.index(family)
