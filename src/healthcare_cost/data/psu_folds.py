"""PSU-grouped, outcome-independent development folds (Phase 2D sensitivity).

The grouping key is the shared ``(VARSTR, VARPSU)`` cell **without a panel
component**, as in the pooled variance structure: a cell that occurs in both
development panels is one group and is therefore never split between a training
and an evaluation fold.  Fold assignment hashes only the key and a fixed seed
(SHA-256), so it is deterministic and independent of every outcome and predictor.

This is a *sensitivity* to the primary five-outer/three-inner household-grouped
design (which is unchanged).  Households are nested in a cell in the documented
structure, so grouping by cell also keeps every household whole; the nesting is
checked, not assumed.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Final

PSU_FOLD_SEED: Final = 2026120205
N_OUTER_FOLDS: Final = 5
N_INNER_FOLDS: Final = 3
_KEY_RE: Final = re.compile(r"S[0-9]+\|U[0-9]+")


def inner_psu_seed(outer_fold: int) -> int:
    """Seed of the inner PSU-grouped assignment inside outer fold ``outer_fold``."""
    if isinstance(outer_fold, bool) or not isinstance(outer_fold, int):
        raise ValueError("outer_fold must be an integer")
    if not 0 <= outer_fold < N_OUTER_FOLDS:
        raise ValueError("outer_fold must be in 0..4")
    return PSU_FOLD_SEED * 10 + outer_fold


def _non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value.strip()):
        number = int(value.strip())
    else:
        raise ValueError(
            f"{name} must be a non-negative integer (reserved codes are not allowed)"
        )
    if number < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return number


def psu_cell_key(varstr: object, varpsu: object) -> str:
    """Canonical shared cell key ``S<varstr>|U<varpsu>`` (no panel component)."""
    return (
        f"S{_non_negative_int(varstr, 'VARSTR')}|U{_non_negative_int(varpsu, 'VARPSU')}"
    )


def assign_psu_fold(key: str, *, seed: int, n_folds: int) -> int:
    """Deterministic fold in ``range(n_folds)`` for a cell key and seed."""
    if _KEY_RE.fullmatch(key) is None:
        raise ValueError("not a canonical PSU cell key")
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError("n_folds must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    digest = hashlib.sha256(f"{seed}|{n_folds}|{key}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


def assign_psu_folds(
    keys: Iterable[str], *, seed: int = PSU_FOLD_SEED, n_folds: int = N_OUTER_FOLDS
) -> Mapping[str, int]:
    """Map each distinct cell key to its fold (persons inherit their cell's fold)."""
    return {
        k: assign_psu_fold(k, seed=seed, n_folds=n_folds) for k in sorted(set(keys))
    }


def person_folds(
    cell_keys: Sequence[str], *, seed: int = PSU_FOLD_SEED, n_folds: int = N_OUTER_FOLDS
) -> list[int]:
    """Fold of every person from the person's cell key."""
    by_cell = assign_psu_folds(cell_keys, seed=seed, n_folds=n_folds)
    return [by_cell[k] for k in cell_keys]


def check_household_nesting(
    household_keys: Sequence[str], cell_keys: Sequence[str]
) -> int:
    """Number of households; raise if any household spans two cells."""
    if len(household_keys) != len(cell_keys):
        raise ValueError("one cell key per person is required")
    seen: dict[str, str] = {}
    for household, cell in zip(household_keys, cell_keys, strict=True):
        previous = seen.setdefault(household, cell)
        if previous != cell:
            raise ValueError(f"household {household} spans two PSU cells")
    return len(seen)


def cells_crossing_folds(cell_keys: Sequence[str], folds: Sequence[int]) -> int:
    """Number of cells whose persons are not all in one fold (must be zero)."""
    if len(cell_keys) != len(folds):
        raise ValueError("one fold per person is required")
    by_cell: dict[str, set[int]] = defaultdict(set)
    for cell, fold in zip(cell_keys, folds, strict=True):
        by_cell[cell].add(fold)
    return sum(1 for folds_of_cell in by_cell.values() if len(folds_of_cell) > 1)
