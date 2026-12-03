"""Disclosure safeguards for aggregate-only reporting (Phase 3).

Rules (all applied before anything is written):

* **Small cells.** A positive count below ``MIN_CELL`` (11) is suppressed (``None``).
  A zero count is shown.  Rates, means and other statistics inherit the suppression
  of the count that supports them.
* **Complementary suppression.** In a table whose margins are displayed, if exactly
  one cell of a row or column was suppressed, the smallest remaining positive cell
  of that line is suppressed as well, repeatedly, so a suppressed cell cannot be
  recovered by subtraction.
* **Quantiles.** Never above the 99th percentile, and a quantile ``q`` is reported
  only when at least ``MIN_CELL`` observations lie at or above it
  (``n (1 - q) >= 11``).
* **No extremes.** No maximum, minimum or order statistic is reported; histograms
  merge their open upper bin until it holds at least ``MIN_CELL`` observations, and
  tail curves stop where fewer than ``MIN_CELL`` persons remain.
* **No person-level content.** :func:`audit_report` rejects identifier-like keys,
  long digit strings, non-finite numbers and any small positive count.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_CELL: Final = 11
MAX_QUANTILE: Final = 0.99
SUPPRESSED: Final = None

FORBIDDEN_KEY_PARTS: Final = (
    "dupersid",
    "duid",
    "pid",
    "household_id",
    "maximum",
    "minimum",
    "record",
    "person_level",
    "row_",
)
_COUNT_KEY = re.compile(
    r"(^n$|^n_|_n$|_n_|count|persons|households|cases|psus|strata$|cells)"
)
_NON_PERSON_PARTS: Final = (
    "variable",
    "level",
    "distinct",
    "pattern",
    "categor",
    "rank",
    "panels",
    "bins",
    "groups",
    "policies",
    "figures",
    "threshold",
    "components",
    "eigen",
    "pairs",
    "capacity",
    "top_k",
)
_LONG_DIGITS = re.compile(r"\d{9,}")
_HEX_DIGEST = re.compile(r"\b(?:[0-9a-f]{64}|[0-9a-f]{40})\b")
_EXEMPT_COUNT_KEYS: Final = frozenset(
    {
        "n_strata",
        "n_psus",
        "strata_with_1_psu",
        "single_psu_strata",
        "n_variables",
        "n_panels",
        "n_cells_shared",
        "n_policies",
        "n_figures",
    }
)


class DisclosureError(ValueError):
    """A report violates the aggregate-only disclosure rules."""


def safe_count(n: int | float | None) -> int | None:
    """``n`` if it is zero or at least ``MIN_CELL``, else suppressed."""
    if n is None:
        return None
    k = int(n)
    return k if k == 0 or k >= MIN_CELL else None


def is_safe_count(n: int | float | None) -> bool:
    return safe_count(n) is not None or n == 0


def gate(value: float | None, support: int | float | None) -> float | None:
    """``value`` only when its supporting count passes the small-cell rule."""
    if value is None or support is None:
        return None
    if not is_safe_count(support) or int(support) == 0:
        return None
    return None if not math.isfinite(value) else float(value)


def quantile_allowed(q: float, n: int) -> bool:
    """May quantile ``q`` of ``n`` observations be reported?"""
    if not 0 < q <= MAX_QUANTILE:
        return False
    return n * (1.0 - q) >= MIN_CELL


def suppress_table(counts: ArrayLike, *, margins: bool = True) -> NDArray[np.object_]:
    """Suppress a 2-D table of counts; ``None`` marks a suppressed cell.

    With ``margins`` (row and column totals are displayed) complementary
    suppression is applied until no row or column has exactly one suppressed cell.
    """
    c = np.asarray(counts, dtype=np.int64)
    if c.ndim != 2:
        raise ValueError("counts must be 2-D")
    hidden = (c > 0) & (c < MIN_CELL)
    changed = margins
    while changed:
        changed = False
        for axis in (0, 1):
            for i in range(c.shape[1 - axis]):
                cells = [(j, i) if axis == 0 else (i, j) for j in range(c.shape[axis])]
                if sum(bool(hidden[t]) for t in cells) != 1:
                    continue
                # prefer the smallest positive cell; a true zero is hidden only when
                # no positive cell is left (otherwise the hidden cell equals the margin)
                candidates = [
                    (int(c[t]) == 0, int(c[t]), t) for t in cells if not hidden[t]
                ]
                if candidates:
                    hidden[min(candidates)[2]] = True
                    changed = True
    out = np.empty(c.shape, dtype=object)
    for idx in np.ndindex(c.shape):
        out[idx] = None if hidden[idx] else int(c[idx])
    return out


def suppress_vector(
    counts: Sequence[int], *, total_shown: bool = True
) -> list[int | None]:
    """Suppress a 1-D list of counts that sum to a displayed total."""
    c = [int(v) for v in counts]
    hidden = [0 < v < MIN_CELL for v in c]
    if total_shown and sum(hidden) == 1:
        candidates = [(v, i) for i, v in enumerate(c) if v > 0 and not hidden[i]]
        if candidates:
            hidden[min(candidates)[1]] = True
    return [None if h else v for h, v in zip(hidden, c, strict=True)]


def safe_quantiles(
    values: ArrayLike, levels: Sequence[float], *, method: str = "linear"
) -> dict[str, float | None]:
    """Quantiles of ``values`` for the requested levels, with disclosure gating."""
    x = np.asarray(values, dtype=np.float64)
    out: dict[str, float | None] = {}
    for q in levels:
        key = f"p{round(q * 100):d}"
        out[key] = (
            float(np.quantile(x, q, method=method))  # type: ignore[call-overload]
            if x.size and quantile_allowed(q, x.size)
            else None
        )
    return out


def safe_histogram(
    values: ArrayLike, edges: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Histogram whose bins all hold at least ``MIN_CELL`` observations.

    Bins are ``[edge_i, edge_{i+1})`` with an open final bin; values below the
    first edge are counted in the first bin.  The open upper bin absorbs bins that
    are too small, and small interior bins merge into their upper neighbour, so no
    bin reveals fewer than ``MIN_CELL`` persons (and no extreme value).  Returns
    ``(lower_edges, counts)``.
    """
    e = np.asarray(edges, dtype=np.float64)
    x = np.maximum(np.asarray(values, dtype=np.float64), e[0])
    raw, _ = np.histogram(x, bins=np.append(e, np.inf))
    counts = raw.astype(np.int64).tolist()
    bounds = e.tolist()
    while len(counts) > 1 and counts[-1] < MIN_CELL:
        moved = counts.pop()
        counts[-1] += moved
        bounds.pop()
    i = 0
    while i < len(counts) - 1:
        if 0 < counts[i] < MIN_CELL:
            moved = counts.pop(i)
            counts[i] += moved
            bounds.pop(i + 1)
        else:
            i += 1
    return np.asarray(bounds), np.asarray(counts, dtype=np.int64)


def round_down_two_significant(value: float) -> float:
    """Round a positive value down to two significant digits (never up)."""
    if not value > 0 or not math.isfinite(value):
        return value
    exponent = math.floor(math.log10(value)) - 1
    scale = 10.0**exponent
    return math.floor(value / scale) * scale


def survival_grid_limit(values: ArrayLike) -> float:
    """A coarse upper limit with at least ``MIN_CELL`` observations at or above it.

    The ``MIN_CELL``-th largest value, rounded *down* to two significant digits, so
    an exact order statistic is never exposed.  Used only to truncate a plotted
    tail; never reported as a statistic.
    """
    x = np.sort(np.asarray(values, dtype=np.float64))
    if x.size < MIN_CELL:
        return float("nan")
    return round_down_two_significant(float(x[-MIN_CELL]))


# ------------------------------------------------------------------------- audit
def _walk(node: Any, path: str, problems: list[str]) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            k = str(key)
            lowered = k.lower()
            if any(part in lowered for part in FORBIDDEN_KEY_PARTS):
                problems.append(f"{path}/{k}: forbidden key")
            if (
                _COUNT_KEY.search(lowered)
                and lowered not in _EXEMPT_COUNT_KEYS
                and not any(part in lowered for part in _NON_PERSON_PARTS)
                and isinstance(value, int)
                and not isinstance(value, bool)
                and 0 < value < MIN_CELL
            ):
                problems.append(f"{path}/{k}: small positive count {value}")
            _walk(value, f"{path}/{k}", problems)
    elif isinstance(node, list | tuple):
        for i, value in enumerate(node):
            _walk(value, f"{path}[{i}]", problems)
    elif isinstance(node, float):
        if not math.isfinite(node):
            problems.append(f"{path}: non-finite number")
    elif isinstance(node, str) and _LONG_DIGITS.search(_HEX_DIGEST.sub("", node)):
        problems.append(f"{path}: long digit string (possible identifier)")


def audit_report(report: Mapping[str, Any]) -> list[str]:
    """Problems found in a JSON-ready report (empty list when it is clean)."""
    problems: list[str] = []
    _walk(report, "", problems)
    return problems


def require_clean(report: Mapping[str, Any]) -> None:
    problems = audit_report(report)
    if problems:
        raise DisclosureError("; ".join(problems[:10]))
