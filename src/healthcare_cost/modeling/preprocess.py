"""Fold-local, model-specific preprocessing.

A :class:`FoldPreprocessor` is **fitted on training rows only** and then applied
unchanged to any other rows; nothing about validation, evaluation or holdout rows
can reach it.  Three kinds exist:

``linear``  (OLS and ridge)
    one-hot coded categories (reference level dropped), structural and ordinary
    missingness as separate levels / indicators, median imputation of numeric
    variables, ``log1p`` copies of nonnegative dollar variables, standardization,
    constant-column removal and deterministic exact-redundancy pruning.

``glm``     (two-part logistic and Gamma, Tweedie: log-link models)
    the ``linear`` treatment, except that nonnegative dollar and count predictors
    enter **only** as ``log1p`` (no raw-scale column).  The mean of a log-link model is
    ``exp(linear predictor)``; raw heavy-tailed dollar columns give extreme-leverage
    standardized values whose exponential is numerically unstable and is not a
    multiplicative effect in any useful sense.  This is a mathematical /
    implementation decision fixed before any real-data result.

``tree``    (random forest, histogram gradient boosting)
    ordered codes kept numeric for binary / ordinal variables, nominal variables
    one-hot coded, the same missingness treatment, no scaling, no ``log1p``, no
    redundancy pruning (an accounting total is a useful single split variable for
    axis-aligned trees and exact dependence does not harm them).

Reserved-code convention (from the frozen registry, applied by the Phase 3 frame):
``-1`` / ``-2`` structural, ``-7`` / ``-8`` / ``-9`` / ``-15`` ordinary item missing,
``-99`` parse failure (treated as ordinary missing and counted).  A *legitimate*
negative value (for example family income) carries code ``0`` and is a valid value.

No winsorizing, trimming, capping or outcome transformation is performed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.modeling import spec

FORBIDDEN_COLUMNS: Final = frozenset(
    {
        "TOTEXPY2",
        "TOTPRVY2",
        "LONGWT",
        "VARSTR",
        "VARPSU",
        "DUID",
        "DUPERSID",
        "PANEL",
    }
)
STRUCTURAL_CODES: Final = frozenset({-1, -2})
STATE_STRUCTURAL: Final = "S"
STATE_MISSING: Final = "M"


class PreprocessError(ValueError):
    """A preprocessing precondition failed."""


def _state(codes: np.ndarray) -> np.ndarray:
    """0 valid, 1 structural, 2 ordinary missing (including parse failure)."""
    out = np.full(codes.shape, 2, dtype=np.int8)
    out[codes == 0] = 0
    out[np.isin(codes, tuple(STRUCTURAL_CODES))] = 1
    return out


def _token(value: float) -> str:
    return f"{value:.12g}"


def _token_sort_key(token: str) -> tuple[int, float, str]:
    if token in (STATE_STRUCTURAL, STATE_MISSING):
        return (1, 0.0, token)
    return (0, float(token), token)


@dataclass
class _VarPlan:
    name: str
    kind: str
    onehot: bool
    median: float = 0.0
    struct_indicator: bool = False
    missing_indicator: bool = False
    log1p: bool = False
    log1p_only: bool = False
    kept_tokens: list[str] = field(default_factory=list)  # all kept, sorted
    reference: str | None = None
    has_rare: bool = False
    n_valid: int = 0
    n_structural: int = 0
    n_missing: int = 0
    n_negative: int = 0


@dataclass
class FoldPreprocessor:
    """Learned-on-training-rows transformer (see the module docstring)."""

    kind: str
    columns: tuple[str, ...]
    kinds: Mapping[str, str]
    min_count: int = spec.MIN_COLUMN_COUNT
    redundancy_tolerance: float = spec.REDUNDANCY_TOLERANCE

    def __post_init__(self) -> None:
        if self.kind not in ("linear", "glm", "tree"):
            raise PreprocessError("kind must be 'linear', 'glm' or 'tree'")
        self.columns = tuple(self.columns)
        bad = [c for c in self.columns if c in FORBIDDEN_COLUMNS]
        if bad:
            raise PreprocessError(f"forbidden columns requested: {bad}")
        unknown = [c for c in self.columns if c not in self.kinds]
        if unknown:
            raise PreprocessError(f"columns without a modeling kind: {unknown}")
        self._plans: list[_VarPlan] = []
        self._raw_names: list[str] = []
        self._raw_owner: list[str] = []
        self._keep_constant: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._keep_final: np.ndarray | None = None
        self._fitted = False
        self.names_: list[str] = []
        self.dropped_constant_: list[str] = []
        self.dropped_redundant_: list[str] = []
        self.unseen_level_rows_ = 0
        self.n_train_ = 0

    # ------------------------------------------------------------------ fit
    def _wants_onehot(self, kind: str) -> bool:
        if kind == "nominal":
            return True
        return self.kind in ("linear", "glm") and kind in ("binary", "ordinal")

    def _plan_variable(
        self, name: str, values: np.ndarray, codes: np.ndarray
    ) -> _VarPlan:
        kind = self.kinds[name]
        plan = _VarPlan(name=name, kind=kind, onehot=self._wants_onehot(kind))
        state = _state(codes)
        valid = (state == 0) & np.isfinite(values)
        state = np.where((state == 0) & ~valid, 2, state).astype(np.int8)
        plan.n_valid = int(valid.sum())
        plan.n_structural = int((state == 1).sum())
        plan.n_missing = int((state == 2).sum())
        if plan.onehot:
            tokens = np.empty(values.shape, dtype=object)
            tokens[valid] = [_token(v) for v in values[valid]]
            tokens[state == 1] = STATE_STRUCTURAL
            tokens[state == 2] = STATE_MISSING
            uniq, counts = np.unique(tokens.astype(str), return_counts=True)
            frequent = [
                (t, int(c))
                for t, c in zip(uniq, counts, strict=True)
                if c >= self.min_count
            ]
            plan.has_rare = any(c < self.min_count for c in counts)
            if frequent:
                top = max(c for _, c in frequent)
                plan.reference = min(
                    (t for t, c in frequent if c == top), key=_token_sort_key
                )
            plan.kept_tokens = sorted((t for t, _ in frequent), key=_token_sort_key)
        else:
            plan.median = float(np.median(values[valid])) if plan.n_valid else 0.0
            plan.struct_indicator = plan.n_structural >= self.min_count
            plan.missing_indicator = plan.n_missing >= self.min_count
            if kind == "dollar" and self.kind == "linear":
                plan.log1p = True
            if kind in ("dollar", "count") and self.kind == "glm":
                plan.log1p_only = True
            if kind == "dollar":
                plan.n_negative = int((values[valid] < 0).sum())
        return plan

    def _blocks(
        self, plan: _VarPlan, values: np.ndarray, codes: np.ndarray, count_unseen: bool
    ) -> list[tuple[str, np.ndarray]]:
        state = _state(codes)
        valid = (state == 0) & np.isfinite(values)
        state = np.where((state == 0) & ~valid, 2, state).astype(np.int8)
        out: list[tuple[str, np.ndarray]] = []
        if plan.onehot:
            tokens = np.empty(values.shape, dtype=object)
            tokens[valid] = [_token(v) for v in values[valid]]
            tokens[state == 1] = STATE_STRUCTURAL
            tokens[state == 2] = STATE_MISSING
            tok = tokens.astype(str)
            kept = set(plan.kept_tokens)
            in_kept = np.isin(tok, plan.kept_tokens)
            if count_unseen:
                self.unseen_level_rows_ += int((~in_kept).sum())
            for t in plan.kept_tokens:
                if t == plan.reference:
                    continue
                out.append((f"{plan.name}={t}", (tok == t).astype(np.float64)))
            if plan.has_rare:
                # rare (seen with < min_count rows) and unseen levels share one
                # column; with no rare level in training they map to the reference
                out.append(
                    (
                        f"{plan.name}=__rare",
                        (~np.isin(tok, list(kept))).astype(np.float64),
                    )
                )
            return out
        x = np.where(valid, values, plan.median).astype(np.float64)
        if plan.log1p_only:
            out.append((f"{plan.name}__log1p", np.log1p(np.maximum(x, 0.0))))
        else:
            out.append((plan.name, x))
        if plan.struct_indicator:
            out.append((f"{plan.name}__structural", (state == 1).astype(np.float64)))
        if plan.missing_indicator:
            out.append((f"{plan.name}__missing", (state == 2).astype(np.float64)))
        if plan.log1p:
            out.append((f"{plan.name}__log1p", np.log1p(np.maximum(x, 0.0))))
        return out

    def _assemble(
        self, values: pd.DataFrame, codes: pd.DataFrame, count_unseen: bool = False
    ) -> tuple[np.ndarray, list[str], list[str]]:
        cols: list[np.ndarray] = []
        names: list[str] = []
        owners: list[str] = []
        for plan in self._plans:
            v = values[plan.name].to_numpy(np.float64)
            c = codes[plan.name].to_numpy(np.int64)
            for nm, arr in self._blocks(plan, v, c, count_unseen):
                cols.append(arr)
                names.append(nm)
                owners.append(plan.name)
        if not cols:
            raise PreprocessError("no columns were produced")
        return np.column_stack(cols), names, owners

    def _check_frames(self, values: pd.DataFrame, codes: pd.DataFrame) -> None:
        for frame, what in ((values, "values"), (codes, "codes")):
            missing = [c for c in self.columns if c not in frame.columns]
            if missing:
                raise PreprocessError(f"{what} lack columns {missing}")
        if len(values) != len(codes):
            raise PreprocessError("values and codes must be aligned")

    def fit(self, values: pd.DataFrame, codes: pd.DataFrame) -> FoldPreprocessor:
        """Learn every parameter from the supplied (training) rows only."""
        self._check_frames(values, codes)
        if len(values) == 0:
            raise PreprocessError("cannot fit on zero rows")
        self.n_train_ = len(values)
        self._plans = [
            self._plan_variable(
                c, values[c].to_numpy(np.float64), codes[c].to_numpy(np.int64)
            )
            for c in self.columns
        ]
        raw, names, owners = self._assemble(values, codes)
        self._raw_names, self._raw_owner = names, owners
        spread = raw.max(axis=0) - raw.min(axis=0)
        keep = spread > 0
        self._keep_constant = keep
        self.dropped_constant_ = [n for n, k in zip(names, keep, strict=True) if not k]
        x = raw[:, keep]
        kept_names = [n for n, k in zip(names, keep, strict=True) if k]
        kept_owner = [o for o, k in zip(owners, keep, strict=True) if k]
        if self.kind in ("linear", "glm"):
            self._mean = x.mean(axis=0)
            scale = x.std(axis=0)
            self._scale = np.where(scale > 0, scale, 1.0)
            z = (x - self._mean) / self._scale
            order = sorted(
                range(z.shape[1]),
                key=lambda j: (kept_owner[j] in spec.REDUNDANCY_LAST, j),
            )
            kept_idx = _prune_redundant(z, order, self.redundancy_tolerance)
            self.dropped_redundant_ = [
                kept_names[j] for j in range(z.shape[1]) if j not in set(kept_idx)
            ]
            final = np.zeros(z.shape[1], dtype=bool)
            final[kept_idx] = True
            self._keep_final = final
            self.names_ = [n for n, f in zip(kept_names, final, strict=True) if f]
        else:
            self._keep_final = np.ones(x.shape[1], dtype=bool)
            self.names_ = kept_names
        if not self.names_:
            raise PreprocessError("all columns were constant or redundant")
        self._fitted = True
        return self

    # ------------------------------------------------------------ transform
    def transform(self, values: pd.DataFrame, codes: pd.DataFrame) -> np.ndarray:
        """Apply the fitted transformation (never re-estimates anything)."""
        if not self._fitted or self._keep_constant is None or self._keep_final is None:
            raise PreprocessError("transform before fit")
        self._check_frames(values, codes)
        raw, _, _ = self._assemble(values, codes, count_unseen=True)
        x = raw[:, self._keep_constant]
        if self.kind in ("linear", "glm"):
            assert self._mean is not None
            assert self._scale is not None
            x = (x - self._mean) / self._scale
        out = np.ascontiguousarray(x[:, self._keep_final])
        if not np.all(np.isfinite(out)):
            raise PreprocessError("non-finite values after preprocessing")
        return out

    # ------------------------------------------------------------- metadata
    def metadata(self) -> dict[str, Any]:
        """Aggregate-only description of what was learned (no person-level data)."""
        if not self._fitted:
            raise PreprocessError("metadata before fit")
        return {
            "kind": self.kind,
            "n_train_rows": self.n_train_,
            "n_input_columns": len(self.columns),
            "n_raw_columns": len(self._raw_names),
            "n_final_columns": len(self.names_),
            "final_column_names": list(self.names_),
            "dropped_constant": list(self.dropped_constant_),
            "dropped_redundant": list(self.dropped_redundant_),
            "structural_state_counts": {
                p.name: p.n_structural for p in self._plans if p.n_structural
            },
            "ordinary_missing_counts": {
                p.name: p.n_missing for p in self._plans if p.n_missing
            },
            "negative_dollar_values": {
                p.name: p.n_negative for p in self._plans if p.n_negative
            },
            "reference_levels": {p.name: p.reference for p in self._plans if p.onehot},
            "rare_level_columns": [
                p.name for p in self._plans if p.onehot and p.has_rare
            ],
            "unseen_level_rows_transformed": int(self.unseen_level_rows_),
        }


def _prune_redundant(
    z: np.ndarray, order: Sequence[int], tolerance: float
) -> list[int]:
    """Indices kept by sequential Gram-Schmidt in the *given* priority order.

    A column is dropped when the share of its (unit) variance not explained by the
    already accepted columns is at most ``tolerance``.  Deterministic: the result
    depends on the priority order and the data only, never on a random choice.
    """
    n, p = z.shape
    basis = np.zeros((n, p))
    k = 0
    kept: list[int] = []
    for j in order:
        v = z[:, j].astype(np.float64).copy()
        norm0 = float(v @ v)
        if norm0 <= 0:
            continue
        for _ in range(2):  # re-orthogonalize for numerical stability
            if k:
                v -= basis[:, :k] @ (basis[:, :k].T @ v)
        norm = float(v @ v)
        if norm / norm0 > tolerance:
            basis[:, k] = v / np.sqrt(norm)
            k += 1
            kept.append(j)
    return sorted(kept)
