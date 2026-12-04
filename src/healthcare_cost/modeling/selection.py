"""Deterministic selection rules (hyperparameters and families).

Score: the pooled inner-validation **equal-panel MSE**, i.e. the mean over panels of
the panel MSE computed on *all* inner-validation observations pooled over the inner
folds (never a mean of fold RMSEs).  Selection on MSE is identical to selection on
RMSE (monotone) and avoids a square root inside the tie tolerance.

Tie rule: every candidate whose score is within ``TIE_RELATIVE_TOLERANCE`` (relative to
the best score) of the best is tied; the tied candidate that comes first in the
simplicity order wins (for configurations, the order of the grid, simplest first; for
families, ``spec.FAMILY_SIMPLICITY_ORDER``).  Hyperparameter selection (within one
family) and family selection (across families) are separate calls and never share
scores across different outer folds.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from healthcare_cost.modeling import spec
from healthcare_cost.modeling.metrics import mse_by_panel, pooled_mse


class SelectionError(ValueError):
    """Selection was impossible (no eligible candidate, invalid score)."""


def pooled_inner_score(
    y: np.ndarray, pred_nonneg: np.ndarray, panel: np.ndarray
) -> tuple[float, dict[str, float]]:
    """Equal-panel MSE of pooled inner-validation predictions (and its panel MSEs)."""
    if not np.all(np.isfinite(pred_nonneg)):
        raise SelectionError("inner predictions must all be finite")
    panels = mse_by_panel(y, pred_nonneg, panel)
    return pooled_mse(panels), panels


def pick(
    scores: Mapping[str, float],
    simplicity_order: Sequence[str],
    tolerance: float = spec.TIE_RELATIVE_TOLERANCE,
) -> str:
    """The winning key: lowest score; ties within ``tolerance`` go to the simplest."""
    if not scores:
        raise SelectionError("no eligible candidate")
    bad = [k for k, v in scores.items() if not math.isfinite(v) or v < 0]
    if bad:
        raise SelectionError(f"invalid scores for {bad}")
    unknown = [k for k in scores if k not in simplicity_order]
    if unknown:
        raise SelectionError(f"candidates outside the simplicity order: {unknown}")
    best = min(scores.values())
    limit = best * (1.0 + tolerance)
    tied = [k for k in simplicity_order if k in scores and scores[k] <= limit]
    return tied[0]


def ranking(
    scores: Mapping[str, float],
    simplicity_order: Sequence[str],
    tolerance: float = spec.TIE_RELATIVE_TOLERANCE,
) -> list[str]:
    """Candidates in successive-selection order (used for the refit fallback)."""
    remaining = dict(scores)
    out: list[str] = []
    while remaining:
        winner = pick(remaining, simplicity_order, tolerance)
        out.append(winner)
        del remaining[winner]
    return out


def select_family(
    selected_scores: Mapping[str, float],
    roster: Sequence[str],
    tolerance: float = spec.TIE_RELATIVE_TOLERANCE,
) -> str:
    """Family chosen inside one outer-training partition from its inner scores.

    ``selected_scores[family]`` is the pooled inner-validation score of that family's
    own selected configuration in the *same* outer fold.
    """
    use = {f: s for f, s in selected_scores.items() if f in roster}
    order = [f for f in spec.FAMILY_SIMPLICITY_ORDER if f in roster]
    return pick(use, order, tolerance)
