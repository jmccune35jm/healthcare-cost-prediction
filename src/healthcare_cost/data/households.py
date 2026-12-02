"""Household grouping keys and outcome-independent fold assignment.

A household is identified by ``(panel, DUID)``.  ``DUID`` already embeds the
panel number (documented), but the key includes the panel explicitly so that an
accidental collision across panels is impossible by construction.  This module
does **not** claim that different keys imply different real households: the public
identifiers are encrypted and the data use agreement forbids linkage attempts, so
recurrence of a household across panels cannot be tested and is recorded as an
unresolved limitation.

Fold assignment depends only on the key and a seed (SHA-256), never on any
outcome, predictor or weight, so it is reproducible and cannot be optimized
against outcomes.  No assignment is generated or stored in Phase 2B.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

_DUID_RE = re.compile(r"[0-9]{7}")
_KEY_RE = re.compile(r"P[0-9]{2}:[0-9]{7}")


def household_key(panel: int, duid: str) -> str:
    """Return the canonical household key ``Pnn:ddddddd``."""
    if isinstance(panel, bool) or not isinstance(panel, int) or not 1 <= panel <= 99:
        raise ValueError("panel must be an integer in 1..99")
    if not isinstance(duid, str) or _DUID_RE.fullmatch(duid) is None:
        raise ValueError("DUID must be exactly seven digits (text, not a number)")
    return f"P{panel:02d}:{duid}"


def assign_fold(key: str, *, seed: int, n_folds: int) -> int:
    """Deterministic fold in ``range(n_folds)`` for a household key and seed."""
    if _KEY_RE.fullmatch(key) is None:
        raise ValueError("not a canonical household key")
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError("n_folds must be an integer >= 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    digest = hashlib.sha256(f"{seed}|{n_folds}|{key}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % n_folds


def assign_folds(keys: Iterable[str], *, seed: int, n_folds: int) -> Mapping[str, int]:
    """Map each distinct household key to its fold (persons inherit the key's fold)."""
    return {k: assign_fold(k, seed=seed, n_folds=n_folds) for k in sorted(set(keys))}
