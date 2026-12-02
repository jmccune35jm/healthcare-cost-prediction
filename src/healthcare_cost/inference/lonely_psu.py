"""Taylor-linearization variance of a total with an explicit lonely-PSU rule.

What this is
------------
The standard one-stage, with-replacement-style stratified cluster estimator of
the variance of a weighted total ``Y_hat = sum_i w_i z_i`` is

    V = sum_h V_h,    V_h = n_h / (n_h - 1) * sum_j (y_hj - ybar_h)^2

where ``y_hj = sum_{i in PSU (h, j)} w_i z_i`` and ``n_h`` is the number of PSUs
in stratum ``h`` *among the observations being analysed* (so a stratum can be
"lonely" in a subpopulation even if the design has several PSUs; see the domain
note below).  ``z_i`` is the caller's linearized (influence) value: for a mean it
is ``(x_i - mu_hat) / sum w``.  No finite-population correction is applied.

A stratum with ``n_h = 1`` has no within-stratum information (``0/0``).  This
module never silently assigns it variance zero, and never assumes the lone PSU
is a certainty unit.  Two explicit rules are provided:

``average`` (primary secondary-analysis rule)
    Each lonely stratum contributes the **average** of the contributions
    ``V_h`` of the non-lonely strata: ``V_h* = mean_{h' not lonely} V_h'``.
    Equivalent to scaling the non-lonely variance by ``L / (L - L_s)`` when the
    contributions are exchangeable (``L`` strata, ``L_s`` lonely).  This is the
    analogue of ``survey.lonely.psu = "average"`` in R's ``survey`` package,
    whose documentation notes that the properties of this option "have not been
    investigated thoroughly" and that it may be appropriate when lonely PSUs
    arise from missing-at-random PSUs.  It is **not** conservative.

``centered`` (sensitivity rule)
    The lone PSU's total is centered at the **grand mean of all PSU totals**
    instead of its own stratum mean: ``V_h* = (y_h1 - ybar_grand)^2``.  This is
    the idea behind R's ``"adjust"`` and Stata's ``singleunit(centered)`` and is
    conservative when the lonely stratum truly differs from the others.  The
    formula here is this project's explicit statement; it is not asserted to
    reproduce any package to the last digit.

Both rules apply only to the linearization estimator.  They require at least one
non-lonely stratum; with none, the variance is not estimable and
:class:`LonelyPsuError` is raised.  Choosing the rule must never use holdout
design variables.

Pooled panels
-------------
When panels are combined, strata and PSUs are identified by ``(VARSTR, VARPSU)``
*without* a panel component (the documentation directs direct pooling of the
variance structure for Panels 24 and later): a cell shared by two panels is one
cluster whose total is the sum over both panels' weighted values.

Domain note
-----------
Subpopulation estimates must pass the **full** sample with out-of-domain
observations carrying ``z_i = 0``; a PSU is then counted whether or not it holds
domain observations.  Dropping out-of-domain records instead manufactures
artificial lonely strata, so :func:`design_variance` operates on whatever
stratum/PSU labels it is given and the caller is responsible for supplying the
full-sample labels.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

LonelyRule = Literal["average", "centered"]


class LonelyPsuError(ValueError):
    """Variance cannot be estimated under the requested lonely-PSU treatment."""


@dataclass(frozen=True)
class DesignVariance:
    variance: float
    rule: str
    n_strata: int
    n_psus: int
    n_lonely_strata: int
    lonely_strata: tuple[str, ...]
    contribution_nonlonely: float
    contribution_lonely: float


def lonely_scale_factor(psus_per_stratum: Sequence[int]) -> float:
    """``L / (L - L_s)``: the ``average``-rule inflation of non-lonely variance."""
    counts = [int(c) for c in psus_per_stratum]
    if any(c < 1 for c in counts):
        raise ValueError("every stratum must have at least one PSU")
    lonely = sum(1 for c in counts if c == 1)
    if lonely == len(counts):
        raise LonelyPsuError("every stratum has a single PSU: variance not estimable")
    return len(counts) / (len(counts) - lonely)


def design_variance(
    z: ArrayLike,
    weights: ArrayLike,
    stratum: Sequence[Hashable],
    psu: Sequence[Hashable],
    *,
    rule: LonelyRule = "average",
) -> DesignVariance:
    """Variance of ``sum_i w_i z_i`` under the stated lonely-PSU rule."""
    zv = np.asarray(z, dtype=np.float64)
    wv = np.asarray(weights, dtype=np.float64)
    if zv.ndim != 1 or zv.shape != wv.shape or zv.size == 0:
        raise ValueError("z and weights must be equal-length non-empty 1-D arrays")
    if not (np.all(np.isfinite(zv)) and np.all(np.isfinite(wv))):
        raise ValueError("z and weights must be finite")
    if np.any(wv < 0):
        raise ValueError("weights must be nonnegative")
    if len(stratum) != zv.size or len(psu) != zv.size:
        raise ValueError("stratum and psu must match the length of z")
    if rule not in ("average", "centered"):
        raise ValueError("rule must be 'average' or 'centered'")

    totals: dict[tuple[str, str], float] = {}
    for s, p, value in zip(stratum, psu, wv * zv, strict=True):
        key = (str(s), str(p))
        totals[key] = totals.get(key, 0.0) + float(value)

    by_stratum: dict[str, list[float]] = {}
    for (s, _p), total in totals.items():
        by_stratum.setdefault(s, []).append(total)

    lonely = sorted(s for s, v in by_stratum.items() if len(v) == 1)
    ordinary = {s: v for s, v in by_stratum.items() if len(v) >= 2}
    if not ordinary:
        raise LonelyPsuError("no stratum has two or more PSUs: variance not estimable")

    contributions = {}
    for s, v in ordinary.items():
        arr = np.asarray(v)
        contributions[s] = (
            len(arr) / (len(arr) - 1) * float(np.sum((arr - arr.mean()) ** 2))
        )
    ordinary_sum = float(sum(contributions.values()))

    if not lonely:
        lonely_sum = 0.0
    elif rule == "average":
        lonely_sum = len(lonely) * ordinary_sum / len(ordinary)
    else:
        grand = float(np.mean(list(totals.values())))
        lonely_sum = float(sum((by_stratum[s][0] - grand) ** 2 for s in lonely))

    return DesignVariance(
        variance=ordinary_sum + lonely_sum,
        rule=rule,
        n_strata=len(by_stratum),
        n_psus=len(totals),
        n_lonely_strata=len(lonely),
        lonely_strata=tuple(lonely),
        contribution_nonlonely=ordinary_sum,
        contribution_lonely=lonely_sum,
    )
