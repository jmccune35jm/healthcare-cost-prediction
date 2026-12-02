"""Private input-validation and exact-arithmetic helpers.

Every public mathematical utility validates its inputs through these helpers so
that invalid data fail loudly and identically everywhere. Nothing here is part
of the public API.

Conventions
-----------
* Numeric inputs must be real (integer or floating) array-likes. Booleans,
  complex numbers, strings and ``object`` arrays are rejected with
  ``TypeError`` rather than silently coerced.
* Vectors must be one-dimensional, non-empty and finite (no NaN or +/-inf).
  Violations raise ``ValueError``.
* Inputs are copied to ``float64``; callers' arrays are never mutated.
"""

from __future__ import annotations

import math
import numbers
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def as_vector(
    values: ArrayLike,
    name: str,
    *,
    nonnegative: bool = False,
) -> FloatArray:
    """Return ``values`` as a validated, copied, 1-D finite ``float64`` array."""
    arr = np.asarray(values)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be a real numeric array; got dtype {arr.dtype}")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got {arr.ndim} dimension(s)")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    out = arr.astype(np.float64)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(out < 0):
        raise ValueError(f"{name} must be nonnegative")
    return out


def check_same_length(**vectors: FloatArray) -> int:
    """Require all named vectors to share a length; return that length."""
    lengths = {name: v.size for name, v in vectors.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"inputs must have equal length; got {lengths}")
    return next(iter(lengths.values()))


def as_weights(sample_weight: ArrayLike | None, n: int) -> FloatArray:
    """Validate optional nonnegative observation weights.

    ``None`` means unit weights. Weights must be finite, nonnegative, of length
    ``n`` and have a strictly positive sum. Individual zero weights are allowed
    (they remove an observation from the weighted estimand).
    """
    if sample_weight is None:
        return np.ones(n, dtype=np.float64)
    w = as_vector(sample_weight, "sample_weight", nonnegative=True)
    if w.size != n:
        raise ValueError(f"sample_weight must have length {n}; got {w.size}")
    if not np.sum(w) > 0:
        raise ValueError("sample_weight must have a strictly positive sum")
    return w


def weighted_sum(values: FloatArray, weights: FloatArray) -> float:
    """Sum of ``weights * values`` with correctly rounded accumulation.

    ``math.fsum`` makes the result independent of element order.
    """
    return math.fsum((values * weights).tolist())


def weighted_mean(values: FloatArray, weights: FloatArray) -> float:
    """Weighted mean ``sum(w*v) / sum(w)`` using order-independent summation."""
    return weighted_sum(values, weights) / math.fsum(weights.tolist())


def as_real_scalar(value: object, name: str) -> float:
    """Validate a finite real scalar (rejects bool, strings, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def as_exact_fraction(value: object, name: str) -> Fraction:
    """Interpret a user-supplied level (e.g. 0.95) as an exact rational.

    A float is converted through its shortest round-trip decimal representation,
    so ``0.07`` means exactly ``7/100`` and not the binary double nearest to it.
    This keeps rounding rules such as ``ceil(n * 0.07)`` free of floating-point
    artefacts (``100 * 0.07 == 7.000000000000001`` in binary floating point).
    ``Fraction`` and ``int`` inputs are used exactly.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number; got {type(value).__name__}")
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    as_float = float(value)
    if not math.isfinite(as_float):
        raise ValueError(f"{name} must be finite")
    return Fraction(repr(as_float))


def as_count(value: object, name: str) -> int:
    """Validate an integer count (rejects bool and non-integral values)."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}")
    return int(value)
