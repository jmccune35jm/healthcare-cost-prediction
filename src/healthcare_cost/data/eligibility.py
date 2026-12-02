"""Candidate eligibility rules for the MEPS longitudinal files (logic only).

These are *definitions* of candidate rules with an explicit statement of which
future-year information each one uses.  They are pure functions of a handful of
cohort-definition integers and contain no data.  The structural report counts how
many documented records satisfy each rule; it does not examine any outcome.

Why the future-dependence column matters
----------------------------------------
Every candidate defines the cohort using information that is only known *after*
the prediction date (after Round 3 of the first year): presence in the second
year (`YEARIND`), participation in rounds 4-5 (`ALL5RDS`), death (`DIED`) or a
longitudinal weight built from whole-panel participation (`LONGWT`).  A forecaster
standing at the origin cannot apply them.  They are therefore *retrospective*
eligibility rules, and results describe people observed in both years, not
everyone alive at the origin.  Nothing here asserts the direction or size of the
resulting selection effect.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Final


@dataclass(frozen=True)
class CohortFlags:
    """Cohort-definition values for one person (``None`` = reserved/unusable)."""

    yearind: int | None
    all5rds: int | None
    died: int | None
    entrsrvy: int | None
    longwt_positive: bool | None


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    description: str
    predicate: Callable[[CohortFlags], bool]
    future_dependencies: tuple[str, ...]
    source: str  # "documentation" | "proposed"


def _eq(value: int | None, target: int) -> bool:
    return value is not None and value == target


def _pos(flags: CohortFlags) -> bool:
    return flags.longwt_positive is True


RULES: Final[Mapping[str, RuleSpec]] = {
    "R0_all_records": RuleSpec(
        "R0_all_records",
        "Every record on the file (documented: positive annual person weight).",
        lambda f: True,
        ("annual person weight positivity in either year",),
        "documentation",
    ),
    "R1_positive_longwt": RuleSpec(
        "R1_positive_longwt",
        "LONGWT > 0.",
        _pos,
        ("longitudinal weight constructed from whole-panel participation",),
        "documentation",
    ),
    "R2_both_years": RuleSpec(
        "R2_both_years",
        "YEARIND == 1 (in scope in both calendar years).",
        lambda f: _eq(f.yearind, 1),
        ("presence in the second calendar year",),
        "documentation",
    ),
    "R3_both_years_positive_weight": RuleSpec(
        "R3_both_years_positive_weight",
        "YEARIND == 1 and LONGWT > 0.",
        lambda f: _eq(f.yearind, 1) and _pos(f),
        (
            "presence in the second calendar year",
            "longitudinal weight constructed from whole-panel participation",
        ),
        "proposed",
    ),
    "R4_all_five_rounds": RuleSpec(
        "R4_all_five_rounds",
        "ALL5RDS == 1 (in scope and data collected in all five rounds).",
        lambda f: _eq(f.all5rds, 1),
        ("participation in rounds 4 and 5", "survival and in-scope status to round 5"),
        "documentation",
    ),
    "R5_both_years_no_death": RuleSpec(
        "R5_both_years_no_death",
        "YEARIND == 1 and DIED == 0.",
        lambda f: _eq(f.yearind, 1) and _eq(f.died, 0),
        ("presence in the second calendar year", "survival through the panel"),
        "proposed",
    ),
    "R6_documented_all5_or_died_nonentrant": RuleSpec(
        "R6_documented_all5_or_died_nonentrant",
        "ALL5RDS == 1 or (ENTRSRVY == 0 and DIED == 1) (AHRQ documentation example).",
        lambda f: _eq(f.all5rds, 1) or (_eq(f.entrsrvy, 0) and _eq(f.died, 1)),
        ("participation in rounds 4 and 5", "death during the panel"),
        "documentation",
    ),
    "R7_documented_all5_or_died_in_both_years": RuleSpec(
        "R7_documented_all5_or_died_in_both_years",
        "ALL5RDS == 1 or (DIED == 1 and YEARIND == 1) (AHRQ documentation example).",
        lambda f: _eq(f.all5rds, 1) or (_eq(f.died, 1) and _eq(f.yearind, 1)),
        ("participation in rounds 4 and 5", "death during the second year"),
        "documentation",
    ),
}


def evaluate_rules(flags: CohortFlags) -> dict[str, bool]:
    """Return ``{rule_id: satisfied}`` for every candidate rule."""
    return {rule_id: bool(spec.predicate(flags)) for rule_id, spec in RULES.items()}


def classify_longwt(value: Decimal) -> bool | None:
    """``True`` if a LONGWT value is positive, ``False`` if zero, else ``None``.

    Any negative value (the documented reserved codes are all negative) returns
    ``None``: a reserved code is never treated as a weight.
    """
    if not isinstance(value, Decimal):
        raise TypeError("value must be a Decimal")
    if value < 0:
        return None
    return value > 0
