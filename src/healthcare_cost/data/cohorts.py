"""Frozen cohort (eligibility) definitions for the research specification v1.

These are *definitions* (pure Boolean functions of a few structural integers).
They contain no data and compute no statistic.

Estimand cohorts
----------------
``A`` (unweighted development/holdout performance)
    ``R3 and TOTEXPY1 applicable and TOTEXPY2 applicable`` where
    ``R3 = YEARIND == 1 and LONGWT > 0``.

``B`` and ``C`` (weighted performance; population mean/aggregate)
    ``A and R7`` where ``R7 = ALL5RDS == 1 or (DIED == 1 and YEARIND == 1)`` is the
    documented AHRQ analytic subset that retains second-year decedents.

``B_all5rds_sensitivity``
    ``A and ALL5RDS == 1``, the only subset for which AHRQ states the weighted
    population (311.5 million for Panel 26).

Secondary payer analysis
    ``<base cohort> and PRVEVY1 == 1 and TOTPRVY2 applicable``.  ``PRVEVY1`` is
    documented as "EVER HAVE PRIVATE INSURANCE DURING <year 1>" (1 = yes, 2 =
    no); conditioning is on first-year coverage only, never on second-year
    coverage.  Legitimate zeros of ``TOTPRVY2`` are retained; a reserved code is
    never zero.

Applicability
-------------
A documented reserved (negative) code is *inapplicable*, not zero.  Outcome
applicability is therefore a structural property decided by the sign of the
as-written value, never by its magnitude.  No rule here imputes, zero-fills or
recodes an expenditure.

Future-dependence (disclosed, not hidden)
-----------------------------------------
Every rule uses information unknown at the prediction origin (presence in
Year 2, participation in later rounds, death, a weight built from whole-panel
participation).  The cohorts are *retrospective* analysis populations.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Final

from healthcare_cost.data.eligibility import RULES, CohortFlags

TOTEXP_RESERVED_CODES: Final[frozenset[int]] = frozenset({-15, -9, -8, -7, -1})

COHORT_A: Final = "A_R3"
COHORT_BC: Final = "BC_R7_within_R3"
COHORT_BC_ALL5RDS: Final = "BC_all5rds_sensitivity"

COHORT_DEFINITIONS: Final[dict[str, dict[str, object]]] = {
    COHORT_A: {
        "estimand": "A (unweighted performance)",
        "boolean": "YEARIND == 1 and LONGWT > 0 and TOTEXPY1 applicable "
        "and TOTEXPY2 applicable",
        "base_rule": "R3_both_years_positive_weight",
        "future_dependencies": [
            "presence in the second calendar year",
            "longitudinal weight constructed from whole-panel participation",
        ],
    },
    COHORT_BC: {
        "estimand": "B (weighted performance) and C (population mean/aggregate)",
        "boolean": "(ALL5RDS == 1 or (DIED == 1 and YEARIND == 1)) and "
        "YEARIND == 1 and LONGWT > 0 and TOTEXPY1 applicable and TOTEXPY2 applicable",
        "base_rule": "R7_documented_all5_or_died_in_both_years",
        "future_dependencies": [
            "presence in the second calendar year",
            "participation in rounds 4 and 5, or death",
            "longitudinal weight constructed from whole-panel participation",
        ],
    },
    COHORT_BC_ALL5RDS: {
        "estimand": "B/C sensitivity: the subset with an AHRQ-documented weighted "
        "population",
        "boolean": "ALL5RDS == 1 and YEARIND == 1 and LONGWT > 0 and TOTEXPY1 "
        "applicable and TOTEXPY2 applicable",
        "base_rule": "R4_all_five_rounds",
        "future_dependencies": [
            "participation in rounds 4 and 5",
            "survival and in-scope status to round 5",
            "presence in the second calendar year",
        ],
    },
}


@dataclass(frozen=True)
class Applicability:
    """Structural applicability of fields (``None`` = unparseable)."""

    totexpy1: bool | None
    totexpy2: bool | None
    prvevy1: int | None = None
    totprvy2: bool | None = None


def is_applicable(value: Decimal | None) -> bool:
    """A parsed expenditure is applicable iff it is non-negative.

    Documented reserved codes are all negative; any other negative value is also
    unusable.  ``None`` (unparseable) is inapplicable.  Zero is a legitimate
    applicable value.
    """
    return value is not None and value >= 0


def _a_applicable(app: Applicability) -> bool:
    return app.totexpy1 is True and app.totexpy2 is True


def in_cohort_a(flags: CohortFlags, app: Applicability) -> bool:
    return bool(RULES["R3_both_years_positive_weight"].predicate(flags)) and (
        _a_applicable(app)
    )


def in_cohort_bc(flags: CohortFlags, app: Applicability) -> bool:
    return in_cohort_a(flags, app) and bool(
        RULES["R7_documented_all5_or_died_in_both_years"].predicate(flags)
    )


def in_cohort_bc_all5rds(flags: CohortFlags, app: Applicability) -> bool:
    return in_cohort_a(flags, app) and flags.all5rds == 1


def in_secondary_payer(
    flags: CohortFlags, app: Applicability, *, base: str = COHORT_A
) -> bool:
    """``base`` cohort, ``PRVEVY1 == 1`` and an applicable ``TOTPRVY2``."""
    members = {
        COHORT_A: in_cohort_a,
        COHORT_BC: in_cohort_bc,
        COHORT_BC_ALL5RDS: in_cohort_bc_all5rds,
    }
    if base not in members:
        raise ValueError(f"unknown base cohort: {base}")
    return members[base](flags, app) and app.prvevy1 == 1 and app.totprvy2 is True


def membership(flags: CohortFlags, app: Applicability) -> dict[str, bool]:
    """Every frozen cohort flag for one person (used by the structural counts)."""
    out = {
        COHORT_A: in_cohort_a(flags, app),
        COHORT_BC: in_cohort_bc(flags, app),
        COHORT_BC_ALL5RDS: in_cohort_bc_all5rds(flags, app),
    }
    for base in (COHORT_A, COHORT_BC):
        out[f"secondary_payer|{base}"] = in_secondary_payer(flags, app, base=base)
    out["A_not_BC"] = out[COHORT_A] and not out[COHORT_BC]
    return out
