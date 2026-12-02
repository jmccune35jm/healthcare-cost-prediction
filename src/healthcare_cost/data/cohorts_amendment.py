"""Proposed Phase 2D eligibility amendment (survey-weighted estimands B and C).

The frozen v1 definitions in :mod:`healthcare_cost.data.cohorts` are untouched.
This module adds the *proposed* revised definitions as new, separately named
cohorts so that both the original and the revised rules remain verifiable.

Revision
--------
* Estimand A (unweighted) is unchanged: ``YEARIND == 1 and LONGWT > 0 and TOTEXPY1
  applicable and TOTEXPY2 applicable``.
* Estimands B and C (weighted) move from ``A and R7`` to ``A and ALL5RDS == 1``.
  AHRQ documents a weighted population only for ``ALL5RDS == 1`` (311.5 million
  for Panel 26; 316.7 million for Panel 27).  The expanded ``A and R7`` cohort
  (which adds second-year decedents) is kept as a sensitivity.

Whether adding the A restrictions to ``ALL5RDS == 1`` creates an additional
undocumented restriction is an empirical *structural* question answered by
:func:`all5rds_guard_check` from aggregate counts (never expenditure values).
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Final

from healthcare_cost.data import cohorts
from healthcare_cost.data.eligibility import CohortFlags

COHORT_A: Final = cohorts.COHORT_A
COHORT_BC_PRIMARY: Final = "BC_ALL5RDS_primary_v2"
COHORT_BC_R7_SENSITIVITY: Final = "BC_R7_sensitivity_v2"
COHORT_A_NOT_BC_PRIMARY: Final = "A_not_BC_primary_v2"

DOCUMENTED_ALL5RDS_POPULATIONS: Final[dict[str, dict[str, Any]]] = {
    "HC-244": {"cases": 6295, "population_millions": "311.5", "panel": 26},
    "HC-252": {"cases": 7812, "population_millions": "316.7", "panel": 27},
}

COHORT_DEFINITIONS_V2: Final[dict[str, dict[str, object]]] = {
    COHORT_A: dict(cohorts.COHORT_DEFINITIONS[cohorts.COHORT_A]),
    COHORT_BC_PRIMARY: {
        "estimand": "B (weighted performance) and C (population mean/aggregate), primary",
        "boolean": "ALL5RDS == 1 and YEARIND == 1 and LONGWT > 0 and TOTEXPY1 "
        "applicable and TOTEXPY2 applicable",
        "replaces": cohorts.COHORT_BC,
        "documented_weighted_population": "AHRQ: LONGWT applied to ALL5RDS == 1 cases "
        "(311.5 million, Panel 26; 316.7 million, Panel 27)",
        "future_dependencies": [
            "participation in rounds 4 and 5",
            "survival and in-scope status to round 5",
            "presence in the second calendar year",
        ],
    },
    COHORT_BC_R7_SENSITIVITY: {
        "estimand": "B/C sensitivity with second-year decedents retained",
        "boolean": "(ALL5RDS == 1 or (DIED == 1 and YEARIND == 1)) and YEARIND == 1 "
        "and LONGWT > 0 and TOTEXPY1 applicable and TOTEXPY2 applicable",
        "equals_v1_cohort": cohorts.COHORT_BC,
        "no_documented_weighted_population": True,
        "future_dependencies": list(
            cohorts.COHORT_DEFINITIONS[cohorts.COHORT_BC]["future_dependencies"]  # type: ignore[arg-type]
        ),
    },
}

BASES: Final = (COHORT_A, COHORT_BC_PRIMARY, COHORT_BC_R7_SENSITIVITY)


def in_bc_primary(flags: CohortFlags, app: cohorts.Applicability) -> bool:
    return cohorts.in_cohort_a(flags, app) and flags.all5rds == 1


def in_bc_r7_sensitivity(flags: CohortFlags, app: cohorts.Applicability) -> bool:
    return cohorts.in_cohort_bc(flags, app)


def in_secondary_payer(
    flags: CohortFlags, app: cohorts.Applicability, *, base: str = COHORT_A
) -> bool:
    """``base`` cohort, ``PRVEVY1 == 1`` and an applicable ``TOTPRVY2``."""
    members = {
        COHORT_A: cohorts.in_cohort_a,
        COHORT_BC_PRIMARY: in_bc_primary,
        COHORT_BC_R7_SENSITIVITY: in_bc_r7_sensitivity,
    }
    if base not in members:
        raise ValueError(f"unknown base cohort: {base}")
    return members[base](flags, app) and app.prvevy1 == 1 and app.totprvy2 is True


def membership(flags: CohortFlags, app: cohorts.Applicability) -> dict[str, bool]:
    """Every proposed-v2 cohort flag for one person."""
    out = {
        COHORT_A: cohorts.in_cohort_a(flags, app),
        COHORT_BC_PRIMARY: in_bc_primary(flags, app),
        COHORT_BC_R7_SENSITIVITY: in_bc_r7_sensitivity(flags, app),
    }
    out[COHORT_A_NOT_BC_PRIMARY] = out[COHORT_A] and not out[COHORT_BC_PRIMARY]
    for base in BASES:
        out[f"secondary_payer|{base}"] = in_secondary_payer(flags, app, base=base)
    return out


def all5rds_guard_check(
    source_id: str, panel_report: Mapping[str, Any]
) -> dict[str, Any]:
    """Does adding the A restrictions to ``ALL5RDS == 1`` remove anyone?

    ``panel_report`` is a per-panel structural report (aggregate counts only).  The
    check is exact: ``ALL5RDS == 1`` persons are in A iff none of them fails
    ``YEARIND == 1``, ``LONGWT > 0`` or the expenditure-applicability guard, and
    the cohort count equals the AHRQ-documented case count.
    """
    documented = DOCUMENTED_ALL5RDS_POPULATIONS[source_id]
    structure = panel_report["structure"]
    persons = panel_report["cohort_persons"][cohorts.COHORT_BC_ALL5RDS]
    millions = Decimal(
        panel_report["cohort_longwt_total_millions"][cohorts.COHORT_BC_ALL5RDS]
    )
    not_r3 = int(structure.get("ALL5RDS1_not_R3", 0))
    inapplicable = int(structure.get("R3_with_inapplicable_outcome_or_prior_year", 0))
    population_matches = millions.quantize(Decimal("0.1")) == Decimal(
        documented["population_millions"]
    )
    return {
        "source": source_id,
        "documented_cases": documented["cases"],
        "cohort_persons_ALL5RDS1_and_A": persons,
        "ALL5RDS1_persons_failing_R3": not_r3,
        "R3_persons_failing_expenditure_applicability": inapplicable,
        "cases_match_documentation": persons == documented["cases"],
        "documented_population_millions": documented["population_millions"],
        "weighted_population_millions": str(millions),
        "population_matches_documentation": population_matches,
        "additional_restriction_introduced": not (
            not_r3 == 0 and persons == documented["cases"] and population_matches
        ),
    }
