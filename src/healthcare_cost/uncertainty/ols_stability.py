"""Phase 5A: numerical-stability diagnostics of the frozen OLS conditional-mean model.

Development data only; the original Phase 4 predictions are read, never overwritten.
Everything that defines the diagnostic procedure is a constant of this module and is
recorded, with the module's own SHA-256, in
``configs/ols_stability_diagnostic_protocol_v1.json`` which is committed *before* the
diagnostic is run (:func:`verify_protocol` refuses to run otherwise).  Perturbation
magnitudes, seeds, tolerances and variants are fixed here and never chosen after
looking at which one favours a model.

Questions answered (see ``docs/predictive_uncertainty_protocol.md`` for the narrative):

1. were the exact accounting dependencies removed as intended?
2. are the remaining dependencies exact, near-exact or introduced by preprocessing?
3. numerical rank under the frozen solver tolerance, singular spectrum, effective
   rank, condition numbers before and after scaling;
4. coefficient magnitude and stability across folds, and which singular directions
   carry the coefficient norm and the fitted variation (coefficient instability versus
   predictive instability);
5. equivalent column representations / solvers, deterministic removal of redundant
   accounting components, alternative rank tolerances, numerical precision;
6. small, explicitly hypothetical input perturbations of the correlated expenditure
   columns (rounding-scale, independent relative, identity-preserving);
7. comparison with the existing ridge candidate.

Nothing here selects a model; every variant is an exploratory stability candidate.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from scipy import linalg as sla
from scipy import stats

from healthcare_cost.data import specification as spec_mod
from healthcare_cost.modeling import cv, metrics, runner, spec
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.modeling.estimators import apply_nonnegative_rule
from healthcare_cost.modeling.preprocess import FoldPreprocessor

PROTOCOL_PATH: Final = "configs/ols_stability_diagnostic_protocol_v1.json"
PROTOCOL_ID: Final = "ols-stability-diagnostic-protocol-v1"
RESULT_JSON: Final = "reports/ols_stability_diagnostics.json"
RESULT_MD: Final = "reports/ols_stability_diagnostics.md"
MODULE_PATH: Final = "src/healthcare_cost/uncertainty/ols_stability.py"

SERVICE_COMPONENTS: Final = (
    "OBVEXPY1",
    "OPTEXPY1",
    "ERTEXPY1",
    "IPTEXPY1",
    "HHAEXPY1",
    "HHNEXPY1",
    "DVTEXPY1",
    "RXEXPY1",
    "OTHEXPY1",
    "VISEXPY1",
)
SOURCE_COMPONENTS: Final = (
    "TOTSLFY1",
    "TOTMCRY1",
    "TOTMCDY1",
    "TOTPRVY1",
    "TOTVAY1",
    "TOTTRIY1",
    "TOTOTHY1",
    "TOTWCPY1",
)
TOTAL: Final = "TOTEXPY1"
DOLLAR_VARIABLES: Final = (TOTAL, *SERVICE_COMPONENTS, *SOURCE_COMPONENTS)

#: design variants: each *removes variables before preprocessing* (A, B, C) or
#: *removes derived columns after preprocessing* (E, F); deterministic, no tuning
VARIANTS: Final[dict[str, dict[str, Any]]] = {
    "A_services_only": {
        "stage": "policy",
        "drop_variables": [TOTAL, *SOURCE_COMPONENTS],
        "description": "keep the ten service-type components; drop the total and the eight source totals",
    },
    "B_sources_only": {
        "stage": "policy",
        "drop_variables": [TOTAL, *SERVICE_COMPONENTS],
        "description": "keep the eight source totals; drop the total and the ten service-type components",
    },
    "C_total_only": {
        "stage": "policy",
        "drop_variables": [*SERVICE_COMPONENTS, *SOURCE_COMPONENTS],
        "description": "keep only the prior-year total; drop all service and source components",
    },
    "E_no_log1p_copies": {
        "stage": "columns",
        "rule": "drop every '__log1p' column of the frozen design",
        "description": "raw dollar scale only (removes the nonlinear duplicate of every dollar variable)",
    },
    "F_log1p_only_dollars": {
        "stage": "columns",
        "rule": "drop the raw column of every dollar variable, keep its '__log1p' copy",
        "description": "log1p scale only for dollar variables",
    },
}
#: truncated-SVD relative cut-offs (None = numpy default eps * max(m, n))
RCOND_GRID: Final = (spec.RANK_RCOND, None, 1e-8, 1e-6, 1e-4, 1e-3)
#: singular-direction groups by s_k / s_1
DIRECTION_BOUNDS: Final = (1e-2, 1e-3, 1e-4, 1e-5)
#: hypothetical input perturbations of the 19 dollar inputs of *evaluation* rows
PERTURBATIONS: Final[list[dict[str, Any]]] = [
    {
        "id": "P1_rounding_scale_absolute",
        "kind": "independent_absolute_uniform",
        "magnitude_dollars": 0.5,
        "seed": 2026120501,
        "description": "add independent U(-0.5, 0.5) dollars to every dollar input (rounding-scale noise that breaks accounting identities)",
    },
    {
        "id": "P2_independent_relative_0.1pct",
        "kind": "independent_relative_normal",
        "magnitude": 0.001,
        "seed": 2026120502,
        "description": "multiply every dollar input independently by 1 + 0.001 z, z ~ N(0, 1)",
    },
    {
        "id": "P3_independent_relative_1pct",
        "kind": "independent_relative_normal",
        "magnitude": 0.01,
        "seed": 2026120503,
        "description": "multiply every dollar input independently by 1 + 0.01 z, z ~ N(0, 1)",
    },
    {
        "id": "P4_identity_preserving_1pct",
        "kind": "common_relative_normal",
        "magnitude": 0.01,
        "seed": 2026120504,
        "description": "multiply all dollar inputs of a person by one common factor 1 + 0.01 z (accounting identities preserved)",
    },
]
TOLERANCES: Final[dict[str, Any]] = {
    "reproduction_rtol": 1e-9,
    "reproduction_atol": 1e-6,
    "equivalent_representation_rms_difference_over_sd_y": 1e-4,
    "near_exact_residual_share_below": 1e-6,
    "exact_residual_share_at_most": spec.REDUNDANCY_TOLERANCE,
    "ill_conditioned_condition_number_above": 1e4,
}
QUANTILES: Final = (0.5, 0.9, 0.99)
COEFFICIENT_THRESHOLD: Final = 1e5  # |coefficient| in dollars per SD flagged as extreme
FOLD_SCHEME: Final = "household"
POLICY: Final = "primary"


# --------------------------------------------------------------------- protocol
def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_protocol(root: Path) -> dict[str, Any]:
    p4 = json.loads(
        (root / "configs/model_development_protocol_v1.json").read_text("utf-8")
    )
    doc: dict[str, Any] = {
        "document": "ols_stability_diagnostic_protocol",
        "protocol_id": PROTOCOL_ID,
        "schema_version": 1,
        "status": "FROZEN_BEFORE_FITTING",
        "phase": "5A",
        "purpose": "diagnose the reported OLS condition number and offsetting coefficients before any Phase 5 uncertainty model is fitted",
        "scope": "development panels HC-244 and HC-252 only; household-grouped Phase 4 outer folds; primary feature policy; HC-257 is not reachable; Phase 4 predictions and artifacts are read, never overwritten; no person-level output",
        "parent_model_development_protocol_digest_sha256": p4["integrity"][
            "protocol_digest_sha256"
        ],
        "fold_scheme": FOLD_SCHEME,
        "policy": POLICY,
        "dollar_variables": {
            "total": TOTAL,
            "service_components": list(SERVICE_COMPONENTS),
            "source_components": list(SOURCE_COMPONENTS),
        },
        "variants": VARIANTS,
        "rcond_grid": [
            "frozen 1e-10"
            if r == spec.RANK_RCOND
            else ("numpy default" if r is None else r)
            for r in RCOND_GRID
        ],
        "direction_bounds_relative_to_largest_singular_value": list(DIRECTION_BOUNDS),
        "perturbations": PERTURBATIONS,
        "equivalent_representations_and_solvers": [
            "numpy lstsq (gelsd) with the frozen rcond (the original implementation)",
            "scipy lstsq gelsy",
            "scipy lstsq gelss",
            "QR factorization",
            "normal equations (deliberately worse conditioned)",
            "column order reversed",
            "columns rescaled by fixed powers of two",
            "design rounded to float32 and back (numerical precision perturbation)",
        ],
        "reported_quantiles_maximum": max(QUANTILES),
        "tolerances": TOLERANCES,
        "decision_rules": [
            "defect (stop for human review): the refit frozen OLS does not reproduce the stored Phase 4 predictions within the reproduction tolerance, OR a column that the documentation says is removed as exactly redundant (residual variance share against earlier columns in the pruner's priority order <= 1e-10) is still in the final design, OR independent solvers disagree with the frozen solver by more than 1% of the frozen out-of-fold RMSE while all agree among themselves",
            "otherwise, when the design condition number exceeds the ill-conditioning threshold, the implementation is retained and the stability limitation is documented; a revised linear representation stays an exploratory candidate",
        ],
        "honesty": "variants are fixed deterministic representations (no tuning), so their out-of-fold RMSE is an honest nested evaluation of that fixed representation; they were nevertheless motivated by an observed instability, so any ranking of variants is an exploratory description, not a model selection",
        "module": MODULE_PATH,
        "module_sha256": _sha256_file(root / MODULE_PATH),
        "no_cryptographic_signature": True,
    }
    doc["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except 'integrity'",
    }
    return doc


def _git(root: Path, *args: str) -> tuple[int, str]:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, check=False, text=True
    )
    return out.returncode, out.stdout.strip()


def verify_protocol(root: Path, *, require_committed: bool = True) -> list[str]:
    """Problems with the frozen diagnostic protocol (empty list when it verifies)."""
    path = root / PROTOCOL_PATH
    if not path.is_file():
        return ["diagnostic protocol file is missing"]
    doc = json.loads(path.read_text("utf-8"))
    problems: list[str] = []
    if doc.get("integrity", {}).get(
        "protocol_digest_sha256"
    ) != spec_mod.canonical_digest(doc):
        problems.append("diagnostic protocol digest does not recompute")
    if doc.get("module_sha256") != _sha256_file(root / MODULE_PATH):
        problems.append("diagnostic module changed after the protocol was frozen")
    rebuilt = build_protocol(root)
    for key, value in rebuilt.items():
        if key in ("integrity",):
            continue
        if json.dumps(value, sort_keys=True) != json.dumps(
            doc.get(key), sort_keys=True
        ):
            problems.append(
                f"protocol section {key!r} differs from the module constants"
            )
    if require_committed:
        for rel in (PROTOCOL_PATH, MODULE_PATH):
            code, out = _git(root, "status", "--porcelain", "--", rel)
            if code != 0 or out:
                problems.append(f"{rel} is not committed (freeze before fitting)")
    return problems


# ----------------------------------------------------------------- numerics
def dist_summary(a: np.ndarray) -> dict[str, float | int]:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    q = np.quantile(np.abs(a), QUANTILES)
    return {
        "n": int(a.size),
        "rms": float(math.sqrt(float(np.mean(a**2)))),
        "mean_abs": float(np.mean(np.abs(a))),
        "p50_abs": float(q[0]),
        "p90_abs": float(q[1]),
        "p99_abs": float(q[2]),
    }


def numerical_rank(s: np.ndarray, rcond: float | None, shape: tuple[int, int]) -> int:
    cut = (np.finfo(np.float64).eps * max(shape)) if rcond is None else rcond
    return int(np.sum(s > cut * s[0]))


def effective_rank(s: np.ndarray) -> float:
    """Roy-Vetterli entropy effective rank of the singular-value distribution."""
    p = s / s.sum()
    p = p[p > 0]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def stable_rank(s: np.ndarray) -> float:
    return float(np.sum(s**2) / s[0] ** 2)


def with_intercept(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x])


def spectrum_block(z: np.ndarray) -> dict[str, Any]:
    s = np.linalg.svd(z, compute_uv=False)
    n_rank = {
        (
            "frozen_1e-10"
            if r == spec.RANK_RCOND
            else "numpy_default"
            if r is None
            else f"{r:g}"
        ): numerical_rank(s, r, z.shape)
        for r in RCOND_GRID
    }
    return {
        "shape": [int(z.shape[0]), int(z.shape[1])],
        "condition_number": float(s[0] / s[-1]) if s[-1] > 0 else None,
        "singular_values_largest_5": [float(v) for v in s[:5]],
        "singular_values_smallest_8": [float(v) for v in s[-8:]],
        "relative_smallest_8": [float(v / s[0]) for v in s[-8:]],
        "numerical_rank_by_rcond": n_rank,
        "effective_rank_entropy": effective_rank(s),
        "stable_rank": stable_rank(s),
    }


def ols_beta(
    z: np.ndarray, y: np.ndarray, method: str, rcond: float | None
) -> np.ndarray:
    if method == "gelsd":
        return np.linalg.lstsq(z, y, rcond=rcond)[0]
    if method == "gelsy":
        return sla.lstsq(z, y, cond=rcond, lapack_driver="gelsy")[0]
    if method == "gelss":
        return sla.lstsq(z, y, cond=rcond, lapack_driver="gelss")[0]
    if method == "qr":
        q, r = np.linalg.qr(z)
        return sla.solve_triangular(r, q.T @ y)
    if method == "normal_equations":
        return np.linalg.solve(z.T @ z, z.T @ y)
    raise ValueError(f"unknown method {method!r}")


def pow2_factors(p: int) -> np.ndarray:
    return np.array([2.0 ** (((7 * j) % 17) - 8) for j in range(p)])


# --------------------------------------------------------------- fold design
class FoldDesign:
    """Linear-preprocessed design of one outer fold (training-fitted)."""

    def __init__(
        self,
        data: ModelData,
        columns: Sequence[str],
        split: cv.OuterSplit,
    ) -> None:
        self.columns = tuple(columns)
        self.split = split
        vtr = data.features.iloc[split.train]
        ctr = data.codes.iloc[split.train]
        self.pre = FoldPreprocessor("linear", self.columns, data.kinds).fit(vtr, ctr)
        self.names = list(self.pre.names_)
        self.xtr = self.pre.transform(vtr, ctr)
        self.xev = self.pre.transform(
            data.features.iloc[split.evaluation], data.codes.iloc[split.evaluation]
        )
        pre = self.pre
        assert pre._keep_constant is not None and pre._keep_final is not None
        raw = pre._assemble(vtr, ctr)[0]
        self.raw_tr = raw[:, pre._keep_constant][:, pre._keep_final]
        self.y_tr = data.y[split.train]
        self.y_ev = data.y[split.evaluation]

    def subset(self, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        idx = [self.names.index(n) for n in names]
        return self.xtr[:, idx], self.xev[:, idx], self.raw_tr[:, idx]


def owner(name: str) -> str:
    return name.split("__")[0].split("=")[0]


def keep_names(names: Sequence[str], rule: str) -> list[str]:
    if rule == "E_no_log1p_copies":
        return [n for n in names if not n.endswith("__log1p")]
    if rule == "F_log1p_only_dollars":
        return [
            n
            for n in names
            if not (owner(n) in DOLLAR_VARIABLES and "__" not in n and "=" not in n)
        ]
    raise ValueError(rule)


# ------------------------------------------------------------- identity audit
def identity_audit(features: Any, rows: np.ndarray) -> dict[str, Any]:
    f = features.iloc[rows]
    total = f[TOTAL].to_numpy(np.float64)
    out: dict[str, Any] = {}
    for label, comps in (
        ("total_minus_service_components", SERVICE_COMPONENTS),
        ("total_minus_source_components", SOURCE_COMPONENTS),
    ):
        r = total - f[list(comps)].sum(axis=1).to_numpy(np.float64)
        ok = np.isfinite(r)
        r = r[ok]
        v_tot = float(np.var(total[ok]))
        out[label] = {
            "n": int(r.size),
            "share_abs_le_0.005": float(np.mean(np.abs(r) <= 0.005)),
            "share_abs_le_0.5": float(np.mean(np.abs(r) <= 0.5)),
            "share_abs_le_5": float(np.mean(np.abs(r) <= 5.0)),
            "mean_abs_dollars": float(np.mean(np.abs(r))),
            "sd_dollars": float(np.std(r)),
            "variance_share_of_total": float(np.var(r) / v_tot) if v_tot > 0 else None,
        }
    return out


def vif_block(x: np.ndarray, names: Sequence[str], top: int = 12) -> dict[str, Any]:
    """Variance inflation factors of the (standardized) design columns."""
    xc = x - x.mean(axis=0)
    xc = xc / np.where(xc.std(axis=0) > 0, xc.std(axis=0), 1.0)
    _u, s, vt = np.linalg.svd(xc / math.sqrt(len(xc)), full_matrices=False)
    inv_diag = np.sum((vt.T / s) ** 2, axis=1)  # diag of (X'X/n)^{-1} == VIF
    order = np.argsort(inv_diag)[::-1][:top]
    return {
        "n_vif_above_10": int(np.sum(inv_diag > 10)),
        "n_vif_above_100": int(np.sum(inv_diag > 100)),
        "n_vif_above_1e4": int(np.sum(inv_diag > 1e4)),
        "n_vif_above_1e6": int(np.sum(inv_diag > 1e6)),
        "smallest_tolerance_1_over_vif": float(1.0 / inv_diag.max()),
        "top_vif": [{"column": names[j], "vif": float(inv_diag[j])} for j in order],
    }


def sequential_residual_shares(x: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Residual variance share of each design column against the columns that precede
    it in the preprocessor's priority order (the criterion the pruner applies)."""
    order = sorted(
        range(x.shape[1]),
        key=lambda j: (owner(names[j]) in spec.REDUNDANCY_LAST, j),
    )
    n, p = x.shape
    basis = np.zeros((n, p))
    k = 0
    shares = np.ones(p)
    for j in order:
        v = x[:, j].astype(np.float64).copy()
        norm0 = float(v @ v)
        for _ in range(2):
            if k:
                v -= basis[:, :k] @ (basis[:, :k].T @ v)
        norm = float(v @ v)
        shares[j] = norm / norm0 if norm0 > 0 else 0.0
        if shares[j] > 0:
            basis[:, k] = v / math.sqrt(norm)
            k += 1
    return shares


def direction_analysis(
    z_tr: np.ndarray, z_ev: np.ndarray, y_tr: np.ndarray, rcond: float
) -> dict[str, Any]:
    """Where the coefficient norm and the fitted variation live in singular directions."""
    u, s, vt = np.linalg.svd(z_tr, full_matrices=False)
    keep = s > rcond * s[0]
    uty = u.T @ y_tr
    coef_k = np.where(keep, uty / s, 0.0)  # coordinates of beta along v_k
    beta = vt.T @ coef_k
    rel = s / s[0]
    edges = [np.inf, *DIRECTION_BOUNDS, 0.0]
    yy = float(y_tr @ y_tr)
    beta_norm2 = float(beta @ beta)
    groups = []
    pred_total = z_ev @ beta
    for hi, lo in itertools.pairwise(edges):
        m = keep & (rel < hi) & (rel >= lo)
        if not m.any():
            continue
        contrib = z_ev @ (vt.T[:, m] @ coef_k[m])
        groups.append(
            {
                "relative_singular_value_range": [
                    float(lo),
                    None if np.isinf(hi) else float(hi),
                ],
                "n_directions": int(m.sum()),
                "share_of_coefficient_norm_squared": float(
                    np.sum(coef_k[m] ** 2) / beta_norm2
                ),
                "share_of_uncentered_training_sum_of_squares_fitted": float(
                    np.sum(uty[m] ** 2) / yy
                ),
                "evaluation_prediction_contribution_rms": float(
                    math.sqrt(float(np.mean(contrib**2)))
                ),
            }
        )
    return {
        "coefficient_norm": float(math.sqrt(beta_norm2)),
        "evaluation_prediction_rms": float(math.sqrt(float(np.mean(pred_total**2)))),
        "groups": groups,
    }


def loadings(
    z: np.ndarray, names: Sequence[str], k: int = 3, top: int = 5
) -> list[Any]:
    _u, s, vt = np.linalg.svd(z, full_matrices=False)
    labels = ["(intercept)", *names]
    out = []
    for i in range(1, k + 1):
        v = vt[-i]
        idx = np.argsort(np.abs(v))[::-1][:top]
        out.append(
            {
                "direction_from_smallest": i,
                "relative_singular_value": float(s[-i] / s[0]),
                "top_columns": [
                    {"column": labels[j], "loading": float(v[j])} for j in idx
                ],
            }
        )
    return out


# ------------------------------------------------------------ model wrappers
def fit_ols(
    design: FoldDesign,
    *,
    idx: Sequence[int] | None = None,
    rcond: float | None = spec.RANK_RCOND,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xtr = design.xtr if idx is None else design.xtr[:, list(idx)]
    xev = design.xev if idx is None else design.xev[:, list(idx)]
    beta = ols_beta(with_intercept(xtr), design.y_tr, "gelsd", rcond)
    return beta, with_intercept(xtr) @ beta, with_intercept(xev) @ beta


def ridge_beta(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge with an unpenalized intercept on a standardized design (closed form)."""
    xm, ym = x.mean(axis=0), float(y.mean())
    xc = x - xm
    a = xc.T @ xc + alpha * np.eye(x.shape[1])
    coef = np.linalg.solve(a, xc.T @ (y - ym))
    return np.concatenate([[ym - float(xm @ coef)], coef])


def perturb_features(
    features: Any, rows: np.ndarray, pert: Mapping[str, Any], fold: int
) -> Any:
    """Copy of the evaluation rows with the dollar inputs hypothetically perturbed."""
    f = features.iloc[rows].copy()
    rng = np.random.default_rng(int(pert["seed"]) + 1009 * fold)
    cols = list(DOLLAR_VARIABLES)
    vals = f[cols].to_numpy(np.float64)
    valid = np.isfinite(vals)
    if pert["kind"] == "independent_absolute_uniform":
        noise = rng.uniform(
            -pert["magnitude_dollars"], pert["magnitude_dollars"], vals.shape
        )
        new = vals + noise
    elif pert["kind"] == "independent_relative_normal":
        new = vals * (1.0 + pert["magnitude"] * rng.standard_normal(vals.shape))
    elif pert["kind"] == "common_relative_normal":
        factor = 1.0 + pert["magnitude"] * rng.standard_normal((vals.shape[0], 1))
        new = vals * factor
    else:
        raise ValueError(pert["kind"])
    new = np.where(
        vals >= 0, np.maximum(new, 0.0), new
    )  # nonnegative inputs stay nonnegative
    f[cols] = np.where(valid, new, vals)
    return f


# ------------------------------------------------------------------ main run
def _pool(parts: Sequence[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.zeros(0)


def run_diagnostics(
    root: Path,
    data: ModelData,
    registry: Mapping[str, Any],
    primary_units: Mapping[str, Mapping[int, cv.UnitResult]],
    *,
    log: Any = print,
) -> dict[str, Any]:
    """Execute the frozen diagnostic procedure (aggregate-only result tree)."""
    columns = runner.policy_columns(registry, POLICY)
    splits = cv.outer_splits(data, FOLD_SCHEME)
    y_all = data.y
    sd_y = float(np.std(y_all))
    folds: list[dict[str, Any]] = []
    ols_pred_oof = np.full(data.n, np.nan)
    ridge_pred_oof = np.full(data.n, np.nan)
    stored_ols = np.full(data.n, np.nan)
    stored_ridge = np.full(data.n, np.nan)
    variant_oof: dict[str, np.ndarray] = {}
    method_oof: dict[str, np.ndarray] = {}
    method_diff: dict[str, list[np.ndarray]] = {}
    rcond_oof: dict[str, np.ndarray] = {}
    rcond_diff: dict[str, list[np.ndarray]] = {}
    variant_diff: dict[str, list[np.ndarray]] = {}
    perturb_delta: dict[str, dict[str, list[np.ndarray]]] = {}
    perturb_rmse: dict[
        str, dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
    ] = {}
    coef_by_fold: list[dict[str, float]] = []
    ridge_coef_by_fold: list[dict[str, float]] = []
    full_models: list[tuple[FoldDesign, np.ndarray, np.ndarray]] = []
    classification_inputs: dict[str, Any] = {"reproduction_ok": True}
    design_cache: dict[str, dict[int, FoldDesign]] = {}

    def variant_design(name: str, split: cv.OuterSplit) -> FoldDesign:
        cache = design_cache.setdefault(name, {})
        if split.outer not in cache:
            drop = set(VARIANTS[name]["drop_variables"])
            cache[split.outer] = FoldDesign(
                data, [c for c in columns if c not in drop], split
            )
        return cache[split.outer]

    for split in splits:
        k = split.outer
        log(f"outer fold {k}")
        d = FoldDesign(data, columns, split)
        ztr, zev = with_intercept(d.xtr), with_intercept(d.xev)
        rows_ev, rows_tr = split.evaluation, split.train
        entry: dict[str, Any] = {"outer": k, "n_train": int(rows_tr.size)}
        entry["dropped_redundant_columns"] = list(d.pre.dropped_redundant_)
        entry["n_design_columns"] = len(d.names)
        entry["identity_audit_training_rows"] = identity_audit(data.features, rows_tr)
        entry["spectrum_standardized_with_intercept"] = spectrum_block(ztr)
        entry["spectrum_unstandardized_raw_scale_with_intercept"] = spectrum_block(
            with_intercept(d.raw_tr)
        )
        norms = np.linalg.norm(ztr, axis=0)
        entry["spectrum_column_equilibrated_unit_norm"] = spectrum_block(ztr / norms)
        dollar_idx = [j for j, n in enumerate(d.names) if owner(n) in DOLLAR_VARIABLES]
        other_idx = [j for j in range(len(d.names)) if j not in set(dollar_idx)]
        entry["spectrum_dollar_block_only"] = spectrum_block(d.xtr[:, dollar_idx])
        entry["spectrum_non_dollar_block_only"] = spectrum_block(d.xtr[:, other_idx])
        entry["vif"] = vif_block(d.xtr, d.names)
        shares = sequential_residual_shares(d.xtr, d.names)
        entry["sequential_residual_share_check"] = {
            "criterion": "residual variance share against earlier columns in the pruner's priority order; the frozen preprocessing drops a column when it is <= 1e-10",
            "smallest_share": float(shares.min()),
            "n_columns_at_or_below_pruning_tolerance": int(
                np.sum(shares <= spec.REDUNDANCY_TOLERANCE)
            ),
            "n_columns_below_near_exact_threshold": int(
                np.sum(shares < TOLERANCES["near_exact_residual_share_below"])
            ),
            "near_exact_columns": [
                {"column": d.names[j], "share": float(shares[j])}
                for j in np.argsort(shares)[:6]
                if shares[j] < TOLERANCES["near_exact_residual_share_below"]
            ],
        }
        entry["smallest_singular_directions"] = loadings(ztr, d.names)
        entry["direction_analysis_frozen_rcond"] = direction_analysis(
            ztr, zev, d.y_tr, spec.RANK_RCOND
        )
        # frozen OLS refit + comparison with stored Phase 4 predictions
        beta, _tr_pred, ev_pred = fit_ols(d)
        ols_pred_oof[rows_ev] = ev_pred
        stored = primary_units["ols"][k]
        stored_ols[rows_ev] = stored.pred_raw
        repro = bool(
            np.allclose(
                ev_pred,
                stored.pred_raw,
                rtol=TOLERANCES["reproduction_rtol"],
                atol=TOLERANCES["reproduction_atol"],
            )
        )
        classification_inputs["reproduction_ok"] &= repro
        entry["reproduces_stored_phase4_predictions"] = repro
        entry["reproduction_max_abs_difference_dollars"] = float(
            np.max(np.abs(ev_pred - stored.pred_raw))
        )
        entry["coefficients"] = {
            "norm": float(np.linalg.norm(beta[1:])),
            "n_abs_above_threshold": int(
                np.sum(np.abs(beta[1:]) > COEFFICIENT_THRESHOLD)
            ),
            "abs_quantiles": {
                f"p{int(100 * q)}": float(np.quantile(np.abs(beta[1:]), q))
                for q in QUANTILES
            },
            "share_of_norm_squared_on_dollar_columns": float(
                np.sum(beta[1:][dollar_idx] ** 2) / np.sum(beta[1:] ** 2)
            ),
        }
        coef_by_fold.append(
            dict(zip(d.names, (float(b) for b in beta[1:]), strict=True))
        )
        # ridge: the configuration Phase 4 selected in this fold
        ridge_unit = primary_units["ridge"][k]
        alpha = (
            float(ridge_unit.selected.split("=")[1])
            if ridge_unit.selected
            else math.nan
        )
        rb = ridge_beta(d.xtr, d.y_tr, alpha)
        rpred = with_intercept(d.xev) @ rb
        ridge_pred_oof[rows_ev] = rpred
        stored_ridge[rows_ev] = ridge_unit.pred_raw
        entry["ridge"] = {
            "alpha_selected_in_phase4": alpha,
            "reproduces_stored_phase4_predictions": bool(
                np.allclose(rpred, ridge_unit.pred_raw, rtol=1e-6, atol=1e-3)
            ),
            "coefficient_norm": float(np.linalg.norm(rb[1:])),
            "coefficient_norm_ratio_ridge_over_ols": float(
                np.linalg.norm(rb[1:]) / np.linalg.norm(beta[1:])
            ),
        }
        ridge_coef_by_fold.append(
            dict(zip(d.names, (float(b) for b in rb[1:]), strict=True))
        )
        full_models.append((d, beta, rb))
        # equivalent representations / solvers
        base_pred = ev_pred
        reps: dict[str, np.ndarray] = {}
        for method in ("gelsy", "gelss", "qr", "normal_equations"):
            b = ols_beta(ztr, d.y_tr, method, spec.RANK_RCOND)
            reps[method] = zev @ b
        perm = np.arange(ztr.shape[1])[::-1]
        bperm = ols_beta(ztr[:, perm], d.y_tr, "gelsd", spec.RANK_RCOND)
        reps["column_order_reversed"] = zev[:, perm] @ bperm
        f2 = pow2_factors(ztr.shape[1])
        b2 = ols_beta(ztr * f2, d.y_tr, "gelsd", spec.RANK_RCOND)
        reps["power_of_two_rescaled"] = (zev * f2) @ b2
        z32, ze32 = (
            ztr.astype(np.float32).astype(np.float64),
            zev.astype(np.float32).astype(np.float64),
        )
        b32 = ols_beta(z32, d.y_tr, "gelsd", spec.RANK_RCOND)
        reps["float32_rounded_design"] = ze32 @ b32
        entry["equivalent_representations_rms_difference_dollars"] = {
            name: float(math.sqrt(float(np.mean((p - base_pred) ** 2))))
            for name, p in reps.items()
        }
        for name, p in reps.items():
            method_oof.setdefault(name, np.full(data.n, np.nan))[rows_ev] = p
            method_diff.setdefault(name, []).append(p - base_pred)
        # alternative rank tolerances
        tol_entry: dict[str, Any] = {}
        for r in RCOND_GRID:
            label = (
                "frozen_1e-10"
                if r == spec.RANK_RCOND
                else ("numpy_default" if r is None else f"{r:g}")
            )
            b = ols_beta(ztr, d.y_tr, "gelsd", r)
            p = zev @ b
            rcond_oof.setdefault(label, np.full(data.n, np.nan))[rows_ev] = p
            rcond_diff.setdefault(label, []).append(p - base_pred)
            tol_entry[label] = {
                "rank": numerical_rank(
                    np.linalg.svd(ztr, compute_uv=False), r, ztr.shape
                ),
                "coefficient_norm": float(np.linalg.norm(b[1:])),
            }
        entry["rank_tolerance_variants"] = tol_entry
        # design variants
        vt: dict[str, Any] = {}
        for name, v in VARIANTS.items():
            if v["stage"] == "policy":
                vd = variant_design(name, split)
                vz_tr, vz_ev = with_intercept(vd.xtr), with_intercept(vd.xev)
                vnames = vd.names
                spec_v = spectrum_block(vz_tr)
            else:
                keep = keep_names(d.names, name)
                idx = [d.names.index(n) for n in keep]
                vz_tr, vz_ev = (
                    with_intercept(d.xtr[:, idx]),
                    with_intercept(d.xev[:, idx]),
                )
                vnames = keep
                spec_v = spectrum_block(vz_tr)
            b = ols_beta(vz_tr, d.y_tr, "gelsd", spec.RANK_RCOND)
            p = vz_ev @ b
            variant_oof.setdefault(name, np.full(data.n, np.nan))[rows_ev] = p
            variant_diff.setdefault(name, []).append(p - base_pred)
            vt[name] = {
                "n_columns": len(vnames),
                "condition_number": spec_v["condition_number"],
                "numerical_rank_frozen_rcond": spec_v["numerical_rank_by_rcond"][
                    "frozen_1e-10"
                ],
                "effective_rank": spec_v["effective_rank_entropy"],
                "coefficient_norm": float(np.linalg.norm(b[1:])),
                "max_abs_coefficient": float(np.max(np.abs(b[1:]))),
            }
        entry["design_variants"] = vt
        # input perturbations (evaluation rows; fitted models fixed)
        models: dict[str, tuple[FoldDesign, np.ndarray]] = {
            "ols_frozen": (d, beta),
            "ridge_phase4_alpha": (d, rb),
        }
        for vname in ("A_services_only", "C_total_only"):
            vd = variant_design(vname, split)
            vb = ols_beta(with_intercept(vd.xtr), d.y_tr, "gelsd", spec.RANK_RCOND)
            models[f"ols_{vname}"] = (vd, vb)
        for pert in PERTURBATIONS:
            pf = perturb_features(data.features, rows_ev, pert, k)
            codes_ev = data.codes.iloc[rows_ev]
            for mname, (md, mb) in models.items():
                x_new = md.pre.transform(pf, codes_ev)
                x_old = md.xev
                p_new = with_intercept(x_new) @ mb
                p_old = with_intercept(x_old) @ mb
                perturb_delta.setdefault(pert["id"], {}).setdefault(mname, []).append(
                    p_new - p_old
                )
                perturb_rmse.setdefault(pert["id"], {}).setdefault(mname, []).append(
                    (data.y[rows_ev], p_old, p_new)
                )
        folds.append(entry)

    # ------------------------------------------------------- pooled results
    cover = np.isfinite(ols_pred_oof)
    y = y_all[cover]

    def oof_metrics(raw: np.ndarray) -> dict[str, Any]:
        p, _ = apply_nonnegative_rule(raw[cover])
        return {
            "rmse": metrics.person_pooled_rmse(y, p),
            "mae": float(np.mean(np.abs(p - y))),
            "bias": float(np.mean(p - y)),
            "capture_top_5pct": metrics.capture_share(y, p, 0.05),
        }

    base = oof_metrics(ols_pred_oof)
    result_variants: dict[str, Any] = {}
    for name, arr in variant_oof.items():
        m = oof_metrics(arr)
        pd_ = _pool(variant_diff[name])
        result_variants[name] = {
            "description": VARIANTS[name]["description"],
            "oof": m,
            "rmse_difference_vs_frozen_ols": m["rmse"] - base["rmse"],
            "relative_rmse_difference_vs_frozen_ols": (m["rmse"] - base["rmse"])
            / base["rmse"],
            "prediction_difference_vs_frozen_ols_dollars": dist_summary(pd_),
            "per_fold": [f["design_variants"][name] for f in folds],
        }
    result_methods: dict[str, Any] = {}
    for name, arr in method_oof.items():
        pd_ = _pool(method_diff[name])
        result_methods[name] = {
            "oof": oof_metrics(arr),
            "prediction_difference_vs_frozen_ols_dollars": dist_summary(pd_),
            "rms_difference_over_sd_y": dist_summary(pd_)["rms"] / sd_y,
        }
    result_rcond: dict[str, Any] = {}
    for label, arr in rcond_oof.items():
        pd_ = _pool(rcond_diff[label])
        result_rcond[label] = {
            "oof": oof_metrics(arr),
            "prediction_difference_vs_frozen_ols_dollars": dist_summary(pd_),
            "ranks_by_fold": [
                f["rank_tolerance_variants"][label]["rank"] for f in folds
            ],
        }
    pert_result: dict[str, Any] = {}
    for pid, by_model in perturb_delta.items():
        pert_result[pid] = {}
        for mname, deltas in by_model.items():
            pairs = perturb_rmse[pid][mname]
            ys = np.concatenate([a for a, _, _ in pairs])
            old = np.concatenate([b for _, b, _ in pairs])
            new = np.concatenate([c for _, _, c in pairs])
            pert_result[pid][mname] = {
                "prediction_change_dollars": dist_summary(_pool(deltas)),
                "rms_change_over_sd_y": dist_summary(_pool(deltas))["rms"] / sd_y,
                "rmse_original_inputs": metrics.person_pooled_rmse(
                    ys, np.maximum(old, 0)
                ),
                "rmse_perturbed_inputs": metrics.person_pooled_rmse(
                    ys, np.maximum(new, 0)
                ),
            }
    # OLS versus ridge (out-of-fold; descriptive and selection-affected for 'best')
    pr_o, _ = apply_nonnegative_rule(ols_pred_oof[cover])
    pr_r, _ = apply_nonnegative_rule(ridge_pred_oof[cover])
    top_k = metrics.top_fraction_count(y.size, 0.05, "ceil")
    order_o, order_r = (
        np.argsort(-pr_o, kind="stable")[:top_k],
        np.argsort(-pr_r, kind="stable")[:top_k],
    )
    inter = len(set(order_o.tolist()) & set(order_r.tolist()))
    ols_vs_ridge = {
        "ols_oof": oof_metrics(ols_pred_oof),
        "ridge_oof": oof_metrics(ridge_pred_oof),
        "rmse_difference_ridge_minus_ols": oof_metrics(ridge_pred_oof)["rmse"]
        - base["rmse"],
        "prediction_difference_dollars": dist_summary(pr_r - pr_o),
        "aggregate_prediction_difference_dollars_per_person": float(
            np.mean(pr_r - pr_o)
        ),
        "aggregate_prediction_ratio_ridge_over_ols": float(pr_r.sum() / pr_o.sum()),
        "spearman_ols_ridge": float(stats.spearmanr(pr_o, pr_r)[0]),
        "top_5pct_set_overlap_share": inter / top_k,
        "top_5pct_set_jaccard": inter / (2 * top_k - inter),
        "capture_top_5pct_ols": metrics.capture_share(y, pr_o, 0.05),
        "capture_top_5pct_ridge": metrics.capture_share(y, pr_r, 0.05),
        "coefficient_norm_ratio_ridge_over_ols_by_fold": [
            f["ridge"]["coefficient_norm_ratio_ridge_over_ols"] for f in folds
        ],
        "note": "ridge is a family Phase 4 approved as an additional stabilized candidate; calling it 'better' after seeing outer-fold results is selection-affected",
    }
    # model-to-model prediction dispersion across the five fold models on all rows
    ols_all = np.stack(
        [
            with_intercept(_all_rows_design(d, data, columns)) @ b
            for d, b, _ in full_models
        ]
    )
    ridge_all = np.stack(
        [
            with_intercept(_all_rows_design(d, data, columns)) @ r
            for d, _, r in full_models
        ]
    )
    stability = {
        "definition": "per-person standard deviation, across the five outer-fold models, of the prediction for the same person (all 14,688 persons; each model saw 80% of the data, so this measures sensitivity of predictions to the training sample, including overlapping training sets)",
        "ols": dist_summary(ols_all.std(axis=0, ddof=0)),
        "ridge": dist_summary(ridge_all.std(axis=0, ddof=0)),
        "ols_mean_prediction_per_person_dollars": float(ols_all.mean()),
        "ridge_mean_prediction_per_person_dollars": float(ridge_all.mean()),
    }
    # coefficient stability across folds (intersection of columns)
    common = sorted(set.intersection(*[set(c) for c in coef_by_fold]))
    mat = np.array([[c[n] for n in common] for c in coef_by_fold])
    rmat = np.array([[c[n] for n in common] for c in ridge_coef_by_fold])
    sign_agree = float(np.mean(np.all(np.sign(mat) == np.sign(mat[0]), axis=0)))
    rsign_agree = float(np.mean(np.all(np.sign(rmat) == np.sign(rmat[0]), axis=0)))
    pair_corr = [
        float(np.corrcoef(mat[i], mat[j])[0, 1])
        for i in range(5)
        for j in range(i + 1, 5)
    ]
    rpair_corr = [
        float(np.corrcoef(rmat[i], rmat[j])[0, 1])
        for i in range(5)
        for j in range(i + 1, 5)
    ]
    coef_stability = {
        "n_columns_common_to_all_folds": len(common),
        "ols": {
            "mean_pairwise_fold_correlation": float(np.mean(pair_corr)),
            "share_of_columns_with_constant_sign": sign_agree,
            "median_coefficient_of_variation_across_folds": float(
                np.median(
                    np.std(mat, axis=0) / np.maximum(np.abs(mat.mean(axis=0)), 1e-12)
                )
            ),
            "top_mean_abs_coefficients": [
                {"column": common[j], "mean_abs": float(np.abs(mat[:, j]).mean())}
                for j in np.argsort(-np.abs(mat).mean(axis=0))[:8]
            ],
        },
        "ridge": {
            "mean_pairwise_fold_correlation": float(np.mean(rpair_corr)),
            "share_of_columns_with_constant_sign": rsign_agree,
            "median_coefficient_of_variation_across_folds": float(
                np.median(
                    np.std(rmat, axis=0) / np.maximum(np.abs(rmat.mean(axis=0)), 1e-12)
                )
            ),
            "top_mean_abs_coefficients": [
                {"column": common[j], "mean_abs": float(np.abs(rmat[:, j]).mean())}
                for j in np.argsort(-np.abs(rmat).mean(axis=0))[:8]
            ],
        },
    }
    # ---------------------------------------------------- classification
    all_dropped = [set(f["dropped_redundant_columns"]) for f in folds]
    service_total_removed = all(TOTAL in dr for dr in all_dropped)
    min_tol = min(f["vif"]["smallest_tolerance_1_over_vif"] for f in folds)
    exact_left = any(
        f["sequential_residual_share_check"]["n_columns_at_or_below_pruning_tolerance"]
        for f in folds
    )
    near_exact = [
        f["sequential_residual_share_check"]["n_columns_below_near_exact_threshold"]
        for f in folds
    ]
    cond = [
        f["spectrum_standardized_with_intercept"]["condition_number"] for f in folds
    ]
    solver_rms = {
        m: result_methods[m]["rms_difference_over_sd_y"]
        for m in (
            "gelsy",
            "gelss",
            "qr",
            "column_order_reversed",
            "power_of_two_rescaled",
        )
    }
    equiv_ok = all(
        v <= TOLERANCES["equivalent_representation_rms_difference_over_sd_y"]
        for v in solver_rms.values()
    )
    discrepancy_vs_rmse = max(
        result_methods[m]["prediction_difference_vs_frozen_ols_dollars"]["rms"]
        / base["rmse"]
        for m in ("gelsy", "gelss", "qr")
    )
    defect = (
        (not classification_inputs["reproduction_ok"])
        or exact_left
        or (discrepancy_vs_rmse > 0.01)
    )
    ill = max(cond) > TOLERANCES["ill_conditioned_condition_number_above"]
    classification = {
        "reproduces_stored_phase4_predictions_every_fold": classification_inputs[
            "reproduction_ok"
        ],
        "total_expenditure_removed_as_exactly_redundant_in_every_fold": service_total_removed,
        "exact_dependency_remaining_in_final_design": exact_left,
        "near_exact_columns_remaining_by_fold": near_exact,
        "smallest_column_tolerance_1_over_vif_over_folds": min_tol,
        "condition_numbers_standardized_by_fold": cond,
        "ill_conditioned": ill,
        "independent_solvers_and_equivalent_representations_agree_within_tolerance": equiv_ok,
        "solver_rms_difference_over_sd_y": solver_rms,
        "max_solver_discrepancy_over_frozen_rmse": discrepancy_vs_rmse,
        "substantive_defect_established": bool(defect),
        "verdict": (
            "STOP: a substantive defect criterion of the frozen diagnostic protocol was met"
            if defect
            else (
                "original implementation is correct and reproducible but numerically sensitive; retained, stability limitation documented"
                if ill
                else "original implementation is correct and numerically adequate"
            )
        ),
    }
    return {
        "document": "ols_stability_diagnostics",
        "status": "development data only; aggregate results; Phase 4 predictions untouched",
        "sd_of_outcome_dollars": sd_y,
        "frozen_ols_oof_metrics": base,
        "per_fold": folds,
        "equivalent_representations": result_methods,
        "rank_tolerances": result_rcond,
        "design_variants": result_variants,
        "input_perturbations": {
            "definitions": PERTURBATIONS,
            "results": pert_result,
        },
        "ols_versus_ridge": ols_vs_ridge,
        "prediction_stability_across_fold_models": stability,
        "coefficient_stability": coef_stability,
        "classification": classification,
        "tolerances": TOLERANCES,
    }


def _all_rows_design(
    d: FoldDesign, data: ModelData, columns: Sequence[str]
) -> np.ndarray:
    return d.pre.transform(data.features, data.codes)


def render_markdown(res: Mapping[str, Any]) -> str:
    c = res["classification"]
    f0 = res["per_fold"]
    lines = [
        "# OLS numerical-stability diagnostics (Phase 5A)",
        "",
        "> Development data only (HC-244, HC-252); Phase 4 predictions and artifacts untouched; "
        "aggregate results only. Variants are exploratory stability candidates, not model selections.",
        "",
        "## 1. Verdict",
        "",
        f"**{c['verdict']}.**",
        "",
        f"- Refit frozen OLS reproduces the stored Phase 4 predictions in every fold: {c['reproduces_stored_phase4_predictions_every_fold']}.",
        f"- Raw total expenditure removed as exactly redundant (sum of ten service components) in every fold: {c['total_expenditure_removed_as_exactly_redundant_in_every_fold']}.",
        f"- Exact dependency remaining in the final design (sequential residual share <= 1e-10): {c['exact_dependency_remaining_in_final_design']}; columns with a near-exact (< 1e-6) residual share by fold: {c['near_exact_columns_remaining_by_fold']}; smallest column tolerance (1/VIF against all other columns) over folds {c['smallest_column_tolerance_1_over_vif_over_folds']:.3g}.",
        f"- Condition numbers (standardized, with intercept) by fold: {', '.join(f'{x:.3g}' for x in c['condition_numbers_standardized_by_fold'])}; ill-conditioned: {c['ill_conditioned']}.",
        f"- Independent solvers and equivalent representations agree within tolerance: {c['independent_solvers_and_equivalent_representations_agree_within_tolerance']} (largest solver discrepancy {100 * c['max_solver_discrepancy_over_frozen_rmse']:.4g}% of the frozen RMSE).",
        f"- Substantive defect established: {c['substantive_defect_established']}.",
        "",
        "## 2. Accounting dependencies in the training data",
        "",
        "| fold | identity | share |r|<=$0.005 | share |r|<=$0.5 | mean |r| ($) | variance share of total |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for f in f0:
        for label, a in f["identity_audit_training_rows"].items():
            lines.append(
                f"| {f['outer']} | {label} | {a['share_abs_le_0.005']:.3f} | {a['share_abs_le_0.5']:.3f} | "
                f"{a['mean_abs_dollars']:.3g} | {a['variance_share_of_total']:.3g} |"
            )
    lines += [
        "",
        "Columns dropped as exactly redundant by the frozen preprocessing: "
        + "; ".join(
            f"fold {f['outer']}: {', '.join(f['dropped_redundant_columns'])}"
            for f in f0[:1]
        )
        + " (identical sets in other folds are listed in the JSON).",
        "",
        "## 3. Singular spectrum, rank and conditioning",
        "",
        "| fold | columns | cond. standardized | cond. raw scale | cond. column-equilibrated | rank (frozen 1e-10) | rank (1e-6) | rank (1e-4) | effective rank | cond. dollar block |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for f in f0:
        s = f["spectrum_standardized_with_intercept"]
        lines.append(
            f"| {f['outer']} | {s['shape'][1]} | {s['condition_number']:.3g} | "
            f"{f['spectrum_unstandardized_raw_scale_with_intercept']['condition_number']:.3g} | "
            f"{f['spectrum_column_equilibrated_unit_norm']['condition_number']:.3g} | "
            f"{s['numerical_rank_by_rcond']['frozen_1e-10']} | {s['numerical_rank_by_rcond']['1e-06']} | "
            f"{s['numerical_rank_by_rcond']['0.0001']} | {s['effective_rank_entropy']:.1f} | "
            f"{f['spectrum_dollar_block_only']['condition_number']:.3g} |"
        )
    lines += [
        "",
        "Columns with the largest variance inflation (fold 0): "
        + ", ".join(
            f"{t['column']} ({t['vif']:.3g})" for t in f0[0]["vif"]["top_vif"][:8]
        )
        + ".",
        "",
        "Smallest singular directions (fold 0):",
        "",
    ]
    for dd in f0[0]["smallest_singular_directions"]:
        lines.append(
            f"- direction {dd['direction_from_smallest']} (relative singular value {dd['relative_singular_value']:.3g}): "
            + ", ".join(
                f"{t['column']} ({t['loading']:+.2f})" for t in dd["top_columns"]
            )
        )
    lines += ["", "## 4. Coefficients: instability versus predictive instability", ""]
    cs = res["coefficient_stability"]
    lines += [
        f"- OLS: mean pairwise fold correlation of coefficients {cs['ols']['mean_pairwise_fold_correlation']:.3f}; "
        f"constant sign in {100 * cs['ols']['share_of_columns_with_constant_sign']:.0f}% of the {cs['n_columns_common_to_all_folds']} common columns; "
        f"median coefficient of variation {cs['ols']['median_coefficient_of_variation_across_folds']:.3g}.",
        f"- Ridge: mean pairwise fold correlation {cs['ridge']['mean_pairwise_fold_correlation']:.3f}; "
        f"constant sign {100 * cs['ridge']['share_of_columns_with_constant_sign']:.0f}%; "
        f"median coefficient of variation {cs['ridge']['median_coefficient_of_variation_across_folds']:.3g}.",
    ]
    ps = res["prediction_stability_across_fold_models"]
    lines += [
        f"- Person-level prediction standard deviation across the five fold models: OLS RMS ${ps['ols']['rms']:,.0f} "
        f"(p50 ${ps['ols']['p50_abs']:,.0f}, p99 ${ps['ols']['p99_abs']:,.0f}); ridge RMS ${ps['ridge']['rms']:,.0f} "
        f"(p50 ${ps['ridge']['p50_abs']:,.0f}, p99 ${ps['ridge']['p99_abs']:,.0f}).",
        "",
        "Share of the coefficient norm squared and of the evaluation-prediction scale carried by singular directions (fold 0):",
        "",
        "| relative singular value | directions | share of coef. norm^2 | evaluation contribution RMS ($) |",
        "| --- | --- | --- | --- |",
    ]
    for g in f0[0]["direction_analysis_frozen_rcond"]["groups"]:
        lo, hi = g["relative_singular_value_range"]
        lines.append(
            f"| [{lo:.0e}, {'inf' if hi is None else f'{hi:.0e}'}) | {g['n_directions']} | "
            f"{g['share_of_coefficient_norm_squared']:.3g} | {g['evaluation_prediction_contribution_rms']:,.0f} |"
        )
    lines += [
        "",
        "## 5. Equivalent representations, solvers and rank tolerances (versus the frozen OLS)",
        "",
        "| variant | out-of-fold RMSE | RMS prediction difference ($) | p99 |difference| ($) |",
        "| --- | --- | --- | --- |",
    ]
    for name, v in {
        **res["equivalent_representations"],
        **{f"rcond {k}": x for k, x in res["rank_tolerances"].items()},
    }.items():
        d = v["prediction_difference_vs_frozen_ols_dollars"]
        lines.append(
            f"| {name} | {v['oof']['rmse']:,.1f} | {d['rms']:.4g} | {d['p99_abs']:.4g} |"
        )
    lines += [
        "",
        "## 6. Deterministic removal of redundant accounting components (exploratory)",
        "",
        "| variant | description | out-of-fold RMSE | change vs frozen OLS | RMS prediction difference ($) | condition number (fold 0) |",
        "| --- | --- | --- | --- | --- | --- |",
        f"| frozen OLS | all 54 variables | {res['frozen_ols_oof_metrics']['rmse']:,.1f} | 0 | 0 | {f0[0]['spectrum_standardized_with_intercept']['condition_number']:.3g} |",
    ]
    for name, v in res["design_variants"].items():
        lines.append(
            f"| {name} | {v['description']} | {v['oof']['rmse']:,.1f} | {100 * v['relative_rmse_difference_vs_frozen_ols']:+.2f}% | "
            f"{v['prediction_difference_vs_frozen_ols_dollars']['rms']:,.0f} | {v['per_fold'][0]['condition_number']:.3g} |"
        )
    lines += [
        "",
        "## 7. Hypothetical input perturbations of the dollar inputs",
        "",
        "| perturbation | model | RMS prediction change ($) | p99 |change| ($) | RMSE original -> perturbed |",
        "| --- | --- | --- | --- | --- |",
    ]
    for pid, by in res["input_perturbations"]["results"].items():
        for mname, r in by.items():
            lines.append(
                f"| {pid} | {mname} | {r['prediction_change_dollars']['rms']:,.1f} | {r['prediction_change_dollars']['p99_abs']:,.1f} | "
                f"{r['rmse_original_inputs']:,.0f} -> {r['rmse_perturbed_inputs']:,.0f} |"
            )
    ov = res["ols_versus_ridge"]
    lines += [
        "",
        "## 8. OLS versus ridge (out-of-fold, Phase 4 configurations)",
        "",
        f"- RMSE: OLS ${ov['ols_oof']['rmse']:,.0f}, ridge ${ov['ridge_oof']['rmse']:,.0f} (difference {ov['rmse_difference_ridge_minus_ols']:+,.0f}).",
        f"- Person-level prediction difference (ridge minus OLS): RMS ${ov['prediction_difference_dollars']['rms']:,.0f}, p50 ${ov['prediction_difference_dollars']['p50_abs']:,.0f}, p99 ${ov['prediction_difference_dollars']['p99_abs']:,.0f}; "
        f"mean ${ov['aggregate_prediction_difference_dollars_per_person']:,.1f} per person (aggregate ratio {ov['aggregate_prediction_ratio_ridge_over_ols']:.4f}).",
        f"- Spearman correlation {ov['spearman_ols_ridge']:.4f}; top-5% set overlap {100 * ov['top_5pct_set_overlap_share']:.1f}% (Jaccard {ov['top_5pct_set_jaccard']:.3f}); "
        f"top-5% capture OLS {100 * ov['capture_top_5pct_ols']:.1f}% versus ridge {100 * ov['capture_top_5pct_ridge']:.1f}%.",
        f"- Coefficient norm ratio ridge/OLS by fold: {', '.join(f'{x:.4f}' for x in ov['coefficient_norm_ratio_ridge_over_ols_by_fold'])}.",
        f"- {ov['note']}.",
        "",
        "## 9. Interpretation and limits",
        "",
        "Rounded MEPS expenditure components make the ten service components and the eight source "
        "totals nearly, but not exactly, dependent. Exact dependencies are removed by the frozen "
        "preprocessing as designed; near-exact (rounding-scale) dependencies are not removed by "
        "design and are the source of the large offsetting coefficients. The diagnostics distinguish "
        "that coefficient instability from predictive instability using the quantities above. "
        "Variants are fixed deterministic representations whose out-of-fold RMSE is an honest "
        "evaluation of that representation, but they were motivated by an observed instability, so "
        "no ranking of variants is a model selection. The original frozen OLS and its Phase 4 "
        "predictions are unchanged.",
        "",
    ]
    return "\n".join(lines)
