"""Hypothetical household-preserving populations drawn from development records (Phase 6).

A population is a set of whole households sampled without replacement from the
development pool in a seeded random order.  Households are added whole while they fit
within the target size; a household that would overshoot is skipped (never split) and
the scan continues, so the realized size equals the target whenever the pool can
complete it, and is otherwise recorded as smaller.  A sampled MEPS person is not an
actual insured employer-group member and the population is not an employer portfolio.

Population membership is person-level information: it exists only in memory and in
git-ignored artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from healthcare_cost.financial_risk import spec


@dataclass(frozen=True)
class Population:
    """Rows (indices into the development table) of one hypothetical population."""

    target_size: int
    rows: np.ndarray  # rows of whole households, contiguous by household
    household_index: np.ndarray  # 0..H-1, aligned with ``rows``
    n_households: int
    seed_words: tuple[int, ...]

    @property
    def realized_size(self) -> int:
        return int(self.rows.size)


class HouseholdPool:
    """Index of the development pool by household (built once)."""

    def __init__(self, household_keys: np.ndarray) -> None:
        keys = np.asarray(household_keys).astype(str)
        uniq, inverse = np.unique(keys, return_inverse=True)
        order = np.argsort(inverse, kind="stable")
        counts = np.bincount(inverse, minlength=uniq.size)
        self.sizes = counts
        self.starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.order = order
        self.n_households = int(uniq.size)
        self.n_persons = int(keys.size)

    def rows_of(self, household: int) -> np.ndarray:
        s = int(self.starts[household])
        return self.order[s : s + int(self.sizes[household])]


def build_population(
    pool: HouseholdPool, target_size: int, seed_words: tuple[int, ...]
) -> Population:
    """Greedy whole-household fill in a seeded random household order."""
    if target_size <= 0:
        raise ValueError("target population size must be positive")
    rng = np.random.default_rng(np.random.SeedSequence(list(seed_words)))
    order = rng.permutation(pool.n_households)
    chosen: list[int] = []
    total = 0
    for h in order:
        size = int(pool.sizes[h])
        if total + size <= target_size:
            chosen.append(int(h))
            total += size
            if total == target_size:
                break
    rows = (
        np.concatenate([pool.rows_of(h) for h in chosen])
        if chosen
        else np.empty(0, dtype=np.int64)
    )
    hh_index = (
        np.repeat(np.arange(len(chosen)), [int(pool.sizes[h]) for h in chosen])
        if chosen
        else np.empty(0, dtype=np.int64)
    )
    return Population(
        target_size=int(target_size),
        rows=rows.astype(np.int64),
        household_index=hh_index.astype(np.int64),
        n_households=len(chosen),
        seed_words=tuple(int(s) for s in seed_words),
    )


def core_population(pool: HouseholdPool, n: int) -> Population:
    """The common fixed-composition population of size ``n`` used by every core unit."""
    return build_population(pool, n, (spec.POPULATION_SEED, int(n)))


def composition_population(pool: HouseholdPool, n: int, replicate: int) -> Population:
    """Replicate ``replicate`` of the random-composition (resampling) design."""
    return build_population(pool, n, (spec.COMPOSITION_SEED, int(n), int(replicate)))
