"""Synthetic stratified-cluster samples for the Phase 2D inference investigation.

Everything is simulated from stated distributions; no MEPS value is used and the
generators make no claim about the real MEPS distribution.  They add what the
Phase 2C generators lacked: strata, PSUs of unequal size, an explicit
three-level dependence structure (PSU, household, person) in both the outcome
and the *loss differential*, tied rankings and sparse catastrophic outcomes.

Truth definitions
-----------------
All predictions are ``mean * (1 + s_k * noise_k)`` with independent, mean-zero,
unit-variance noise (identical dependence structure for every model ``k``) and
a model-specific scale ``s_k``.  Because the noise is independent of the outcome
and has mean zero, two models with the same scale have *exactly* equal expected
squared error, whatever the dependence structure: that is the null of H1-H3.
A smaller scale for the candidate is the alternative.  The same construction on
the log scale defines rankings: two rankings with noise of equal scale are
exchangeable, so their expected captured shares are exactly equal (the null of
H4), including when scores are discretized into ties.

Because the noise carries a PSU component that differs by model, the *loss
differential has a PSU-level random effect with mean zero*: precisely the
situation that makes household resampling anti-conservative.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

HOUSEHOLD_SIZES: Final = np.array([1, 2, 3, 4, 5, 6])
HOUSEHOLD_SIZE_PROBS: Final = np.array([0.28, 0.32, 0.18, 0.14, 0.06, 0.02])
N_STRATA: Final = 60
CATASTROPHE_LOG_MEAN: Final = 9.5

# Model scale factors (multiplied by ``Scenario.error_scale``) per truth.
MODELS: Final = ("reduced", "full", "linear", "actuarial", "nonlinear")
TRUTHS: Final = ("T0_global_null", "T1_all_alternative", "T2_partial_null")
SCALE_FACTORS: Final = {
    # H1 compares (reduced, full); H2 (linear, actuarial); H3 (actuarial, nonlinear)
    "T0_global_null": dict.fromkeys(MODELS, 1.0),
    "T1_all_alternative": {
        "reduced": 1.0,
        "full": 0.5,
        "linear": 1.0,
        "actuarial": 0.6,
        "nonlinear": 0.35,
    },
    # H1 and H3 alternatives true; H2 and H4 are true nulls
    "T2_partial_null": {
        "reduced": 1.0,
        "full": 0.5,
        "linear": 1.0,
        "actuarial": 1.0,
        "nonlinear": 0.5,
    },
}
# Ranking noise factor of the *model* ranking relative to the historical one.
RANKING_FACTOR: Final = {
    "T0_global_null": 1.0,
    "T1_all_alternative": 0.3,
    "T2_partial_null": 1.0,
}
# Which hypotheses are true nulls under each truth.
TRUE_NULLS: Final = {
    "T0_global_null": ("H1", "H2", "H3", "H4"),
    "T1_all_alternative": (),
    "T2_partial_null": ("H2", "H4"),
}


@dataclass(frozen=True)
class Scenario:
    """One simulation scenario (design, dependence, tail, ties, sparsity)."""

    name: str
    sigma: float  # lognormal shape: larger = heavier right tail
    household_share: float  # share of loss-differential noise at household level
    psu_share: float  # share at PSU level
    household_effect_sd: float = 0.6
    psu_effect_sd: float = 0.0
    stratum_effect_sd: float = 0.0
    zero_probability: float = 0.25
    catastrophic_probability: float = 0.0
    ranking_levels: int | None = None
    equal_sizes: bool = False
    singleton_fraction: float = 0.0
    error_scale: float = 0.6
    ranking_noise_sd: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.household_share + self.psu_share < 1:
            raise ValueError("noise shares must sum to less than one")
        if not 0 <= self.singleton_fraction < 1:
            raise ValueError("singleton_fraction must lie in [0, 1)")
        if self.ranking_levels is not None and self.ranking_levels < 2:
            raise ValueError("ranking_levels must be at least 2")


@dataclass(frozen=True)
class SimSample:
    y: FloatArray
    mean: FloatArray
    stratum: IntArray  # per person
    psu: IntArray  # per person, globally unique PSU id
    household: IntArray  # per person, globally unique household id


def draw_design(
    rng: np.random.Generator, scenario: Scenario
) -> tuple[IntArray, IntArray, IntArray]:
    """Per-person ``(stratum, psu, household)`` ids with unequal PSU sizes."""
    stratum_ids: list[IntArray] = []
    psu_ids: list[IntArray] = []
    household_ids: list[IntArray] = []
    next_psu = 0
    next_household = 0
    for h in range(N_STRATA):
        if scenario.equal_sizes:
            n_psu = 3
        elif rng.random() < scenario.singleton_fraction:
            n_psu = 1
        else:
            n_psu = int(rng.choice([2, 3, 4, 5], p=[0.3, 0.4, 0.2, 0.1]))
        for _ in range(n_psu):
            if scenario.equal_sizes:
                n_hh = 15
            else:
                n_hh = int(np.clip(np.rint(rng.lognormal(np.log(12), 0.6)), 3, 80))
            sizes = rng.choice(HOUSEHOLD_SIZES, size=n_hh, p=HOUSEHOLD_SIZE_PROBS)
            persons = int(sizes.sum())
            stratum_ids.append(np.full(persons, h, dtype=np.int64))
            psu_ids.append(np.full(persons, next_psu, dtype=np.int64))
            household_ids.append(
                np.repeat(np.arange(next_household, next_household + n_hh), sizes)
            )
            next_psu += 1
            next_household += n_hh
    return (
        np.concatenate(stratum_ids),
        np.concatenate(psu_ids),
        np.concatenate(household_ids).astype(np.int64),
    )


def draw_sample(rng: np.random.Generator, scenario: Scenario) -> SimSample:
    """Zero-inflated lognormal outcomes with PSU/household/stratum effects."""
    stratum, psu, household = draw_design(rng, scenario)
    n = stratum.size
    n_strata = int(stratum.max()) + 1
    n_psu = int(psu.max()) + 1
    n_hh = int(household.max()) + 1
    x = rng.standard_normal(n)
    effect = (
        scenario.household_effect_sd * rng.standard_normal(n_hh)[household]
        + scenario.psu_effect_sd * rng.standard_normal(n_psu)[psu]
        + scenario.stratum_effect_sd * rng.standard_normal(n_strata)[stratum]
    )
    log_signal = 6.0 + 0.8 * x
    positive = rng.random(n) >= scenario.zero_probability
    y = np.where(
        positive,
        np.exp(log_signal + effect + scenario.sigma * rng.standard_normal(n)),
        0.0,
    )
    mean = (1 - scenario.zero_probability) * np.exp(log_signal + scenario.sigma**2 / 2)
    if scenario.catastrophic_probability > 0:
        event = rng.random(n) < scenario.catastrophic_probability
        y = y + np.where(
            event, np.exp(CATASTROPHE_LOG_MEAN + rng.standard_normal(n)), 0
        )
        mean = mean + scenario.catastrophic_probability * np.exp(
            CATASTROPHE_LOG_MEAN + 0.5
        )
    order = rng.permutation(n)  # file order is unrelated to the design
    return SimSample(
        y=y[order],
        mean=mean[order],
        stratum=stratum[order],
        psu=psu[order],
        household=household[order],
    )


def structured_noise(
    rng: np.random.Generator, sample: SimSample, scenario: Scenario
) -> FloatArray:
    """Unit-variance noise with PSU, household and person components."""
    n_psu = int(sample.psu.max()) + 1
    n_hh = int(sample.household.max()) + 1
    own = 1.0 - scenario.psu_share - scenario.household_share
    return (
        np.sqrt(scenario.psu_share) * rng.standard_normal(n_psu)[sample.psu]
        + np.sqrt(scenario.household_share)
        * rng.standard_normal(n_hh)[sample.household]
        + np.sqrt(own) * rng.standard_normal(sample.y.size)
    )


def model_predictions(
    rng: np.random.Generator, sample: SimSample, scenario: Scenario, truth: str
) -> dict[str, FloatArray]:
    """The five predictions behind H1-H3 for the requested truth."""
    factors = SCALE_FACTORS[truth]
    return {
        name: sample.mean
        * (
            1.0
            + scenario.error_scale
            * factors[name]
            * structured_noise(rng, sample, scenario)
        )
        for name in MODELS
    }


def _discretize(score: FloatArray, levels: int) -> FloatArray:
    ranks = np.empty(score.size, dtype=np.int64)
    ranks[np.argsort(score, kind="stable")] = np.arange(score.size)
    return (ranks * levels // score.size).astype(np.float64)


def ranking_scores(
    rng: np.random.Generator, sample: SimSample, scenario: Scenario, truth: str
) -> tuple[FloatArray, FloatArray]:
    """``(historical, model)`` ranking scores; discretized when ties are requested."""
    base = np.log(sample.mean + 1.0)
    hist = base + scenario.ranking_noise_sd * structured_noise(rng, sample, scenario)
    model = base + (
        scenario.ranking_noise_sd
        * RANKING_FACTOR[truth]
        * structured_noise(rng, sample, scenario)
    )
    if scenario.ranking_levels is not None:
        hist = _discretize(hist, scenario.ranking_levels)
        model = _discretize(model, scenario.ranking_levels)
    return hist, model
