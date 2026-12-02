"""Synthetic clustered data for validating the inference procedures.

Everything here is simulated from stated distributions; no MEPS value is used.
The generators are deliberately hostile in the ways real expenditure data are
(zero inflation, heavy right tails, household clustering, unequal household
sizes), so that a procedure that behaves here is at least not trivially
fragile.  They make no claim about the real MEPS distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

HOUSEHOLD_SIZES = np.array([1, 2, 3, 4, 5, 6])
HOUSEHOLD_SIZE_PROBS = np.array([0.28, 0.32, 0.18, 0.14, 0.06, 0.02])


@dataclass(frozen=True)
class OutcomeModel:
    """Zero-inflated lognormal outcome with a household-level random effect."""

    zero_probability: float = 0.25
    sigma: float = 1.0  # lognormal shape: larger = heavier tail
    household_sd: float = 0.6
    covariate_slope: float = 0.8
    location: float = 6.0


@dataclass(frozen=True)
class ClusteredSample:
    household: NDArray[np.str_]
    y: FloatArray
    mean: FloatArray  # the true conditional mean E[y | x, household effect = 0]
    log_signal: FloatArray
    household_effect: FloatArray  # per person (shared within household)
    household_code: NDArray[np.int64]


def draw_households(
    rng: np.random.Generator, n_households: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(household_code_per_person, sizes)`` with unequal sizes."""
    sizes = rng.choice(HOUSEHOLD_SIZES, size=n_households, p=HOUSEHOLD_SIZE_PROBS)
    codes = np.repeat(np.arange(n_households), sizes)
    return codes.astype(np.int64), sizes.astype(np.int64)


def draw_outcomes(
    rng: np.random.Generator,
    n_households: int,
    model: OutcomeModel,
    *,
    household_shift: FloatArray | None = None,
) -> ClusteredSample:
    codes, sizes = draw_households(rng, n_households)
    n = codes.size
    x = rng.standard_normal(n)
    u_h = rng.standard_normal(n_households) * model.household_sd
    if household_shift is not None:
        if household_shift.shape != (n_households,):
            raise ValueError("household_shift must have one value per household")
        u_h = u_h + household_shift
    u = u_h[codes]
    log_signal = model.location + model.covariate_slope * x
    mu = log_signal + u
    positive = rng.random(n) >= model.zero_probability
    y = np.where(positive, np.exp(mu + model.sigma * rng.standard_normal(n)), 0.0)
    mean = (1 - model.zero_probability) * np.exp(log_signal + model.sigma**2 / 2)
    labels = np.array([f"HH{c:06d}" for c in codes])
    del sizes
    return ClusteredSample(labels, y, mean, log_signal, u, codes)


def correlated_noise(
    rng: np.random.Generator,
    codes: NDArray[np.int64],
    within_household_share: float,
) -> FloatArray:
    """Unit-variance noise with intra-household correlation ``share``."""
    if not 0 <= within_household_share < 1:
        raise ValueError("share must lie in [0, 1)")
    n_h = int(codes.max()) + 1
    shared = rng.standard_normal(n_h)[codes]
    own = rng.standard_normal(codes.size)
    return (
        np.sqrt(within_household_share) * shared
        + np.sqrt(1 - within_household_share) * own
    )


Truth = Literal["null", "alternative"]


def rmse_pair(
    rng: np.random.Generator,
    sample: ClusteredSample,
    truth: Truth,
    *,
    error_scale: float = 0.5,
    improvement: float = 0.6,
    noise_share: float = 0.3,
) -> tuple[FloatArray, FloatArray]:
    """(baseline, candidate) predictions.

    ``null``: ``m + d`` and ``m - d`` with ``d`` independent of ``y`` and
    symmetric, hence **equal** expected squared error and population
    ``RMSE_baseline - RMSE_candidate = 0``.
    ``alternative``: the candidate's error scale is multiplied by
    ``improvement < 1``, so the candidate is strictly better.
    """
    d = (
        error_scale
        * sample.mean
        * correlated_noise(rng, sample.household_code, noise_share)
    )
    if truth == "null":
        return sample.mean + d, sample.mean - d
    d2 = (
        error_scale
        * sample.mean
        * correlated_noise(rng, sample.household_code, noise_share)
    )
    return sample.mean + d, sample.mean + improvement * d2


def ranking_pair(
    rng: np.random.Generator,
    sample: ClusteredSample,
    truth: Truth,
    *,
    noise_sd: float = 1.0,
    improvement: float = 0.5,
    noise_share: float = 0.3,
) -> tuple[FloatArray, FloatArray]:
    """(model, historical) rankings on the log scale.

    ``null``: exchangeable independent noise of equal scale around the true
    log-mean, so the two rankings have the same distribution and the population
    capture difference is exactly 0.  ``alternative``: the model's noise scale is
    ``improvement * noise_sd``.
    """
    base = np.log(sample.mean + 1.0)
    e_hist = noise_sd * correlated_noise(rng, sample.household_code, noise_share)
    e_model = (noise_sd if truth == "null" else improvement * noise_sd) * (
        correlated_noise(rng, sample.household_code, noise_share)
    )
    return base + e_model, base + e_hist
