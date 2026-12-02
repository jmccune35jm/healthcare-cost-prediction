"""Phase 2D: revised weighted eligibility, common populations and PSU folds.

Structural flags and identifiers are synthetic; the only committed file read is
the Phase 2C aggregate cohort-count report.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from healthcare_cost.data import cohorts
from healthcare_cost.data import cohorts_amendment as amend
from healthcare_cost.data import psu_folds as pf
from healthcare_cost.data.eligibility import CohortFlags
from healthcare_cost.data.households import assign_fold

ROOT = Path(__file__).resolve().parents[1]
GOOD = cohorts.Applicability(True, True, prvevy1=1, totprvy2=True)


def flags(*, yearind=1, all5=1, died=0, longwt=True) -> CohortFlags:
    return CohortFlags(yearind, all5, died, 0, longwt)


# ------------------------------------------------------------- revised eligibility
def test_primary_weighted_cohort_is_a_and_all5rds() -> None:
    assert amend.in_bc_primary(flags(), GOOD)
    assert not amend.in_bc_primary(flags(all5=0), GOOD)
    assert not amend.in_bc_primary(flags(all5=0, died=1), GOOD)  # decedent only
    assert not amend.in_bc_primary(flags(all5=None), GOOD)


def test_r7_sensitivity_retains_second_year_decedents() -> None:
    decedent = flags(all5=0, died=1, yearind=1)
    assert amend.in_bc_r7_sensitivity(decedent, GOOD)
    assert not amend.in_bc_primary(decedent, GOOD)
    assert amend.in_bc_r7_sensitivity(flags(), GOOD)
    assert not amend.in_bc_r7_sensitivity(flags(all5=0, died=0), GOOD)


def test_every_member_of_the_weighted_cohorts_satisfies_the_a_restrictions() -> None:
    bad_apps = (
        cohorts.Applicability(False, True),
        cohorts.Applicability(True, False),
        cohorts.Applicability(None, True),
    )
    for app in bad_apps:
        assert not amend.in_bc_primary(flags(), app)
        assert not amend.in_bc_r7_sensitivity(flags(), app)
    assert not amend.in_bc_primary(flags(yearind=3), GOOD)
    assert not amend.in_bc_primary(flags(longwt=False), GOOD)
    assert not amend.in_bc_primary(flags(longwt=None), GOOD)


def test_unweighted_cohort_a_is_unchanged() -> None:
    assert amend.COHORT_A == cohorts.COHORT_A == "A_R3"
    assert (
        amend.COHORT_DEFINITIONS_V2[amend.COHORT_A]
        == cohorts.COHORT_DEFINITIONS[cohorts.COHORT_A]
    )
    assert cohorts.COHORT_DEFINITIONS[cohorts.COHORT_A]["boolean"].startswith(
        "YEARIND == 1 and LONGWT > 0"
    )
    assert "ALL5RDS" not in str(cohorts.COHORT_DEFINITIONS[cohorts.COHORT_A]["boolean"])


def test_v2_r7_sensitivity_equals_the_frozen_v1_weighted_cohort() -> None:
    grid = itertools.product(
        (1, 2, 3, None), (0, 1, None), (0, 1, None), (True, False, None)
    )
    for yearind, all5, died, longwt in grid:
        f = CohortFlags(yearind, all5, died, 0, longwt)
        for app in (GOOD, cohorts.Applicability(True, False)):
            assert amend.in_bc_r7_sensitivity(f, app) == cohorts.in_cohort_bc(f, app)
            assert amend.in_bc_primary(f, app) == cohorts.in_cohort_bc_all5rds(f, app)


def test_frozen_v1_definitions_are_untouched() -> None:
    assert set(cohorts.COHORT_DEFINITIONS) == {
        "A_R3",
        "BC_R7_within_R3",
        "BC_all5rds_sensitivity",
    }
    assert amend.COHORT_DEFINITIONS_V2[amend.COHORT_BC_PRIMARY]["replaces"] == (
        "BC_R7_within_R3"
    )
    assert amend.COHORT_BC_PRIMARY != cohorts.COHORT_BC_ALL5RDS


# ------------------------------------------------------- secondary payer population
def test_secondary_payer_populations_follow_each_base_cohort() -> None:
    for base in amend.BASES:
        assert amend.in_secondary_payer(flags(), GOOD, base=base)
        assert not amend.in_secondary_payer(
            flags(),
            cohorts.Applicability(True, True, prvevy1=2, totprvy2=True),
            base=base,
        )
        assert not amend.in_secondary_payer(
            flags(),
            cohorts.Applicability(True, True, prvevy1=1, totprvy2=False),
            base=base,
        )
    decedent = flags(all5=0, died=1)
    assert amend.in_secondary_payer(decedent, GOOD, base=amend.COHORT_BC_R7_SENSITIVITY)
    assert not amend.in_secondary_payer(decedent, GOOD, base=amend.COHORT_BC_PRIMARY)
    assert amend.in_secondary_payer(decedent, GOOD, base=amend.COHORT_A)
    with pytest.raises(ValueError, match="unknown base cohort"):
        amend.in_secondary_payer(flags(), GOOD, base="nope")


def test_membership_keys_and_nesting() -> None:
    m = amend.membership(flags(all5=0, died=1), GOOD)
    assert m[amend.COHORT_A]
    assert not m[amend.COHORT_BC_PRIMARY]
    assert m[amend.COHORT_BC_R7_SENSITIVITY]
    assert m[amend.COHORT_A_NOT_BC_PRIMARY]
    for f in (flags(), flags(all5=0, died=1), flags(all5=0, died=0)):
        member = amend.membership(f, GOOD)
        if member[amend.COHORT_BC_PRIMARY]:
            assert member[amend.COHORT_BC_R7_SENSITIVITY]
        if member[amend.COHORT_BC_R7_SENSITIVITY]:
            assert member[amend.COHORT_A]
        for base in amend.BASES:
            if member[f"secondary_payer|{base}"]:
                assert member[base]


# --------------------------------------------------- common-population decomposition
def test_common_population_identities() -> None:
    members = [
        amend.membership(f, GOOD)
        for f in (
            flags(),
            flags(all5=0, died=1),
            flags(all5=0, died=0),
            flags(yearind=2),
        )
    ]
    a = sum(m[amend.COHORT_A] for m in members)
    primary = sum(m[amend.COHORT_BC_PRIMARY] for m in members)
    rest = sum(m[amend.COHORT_A_NOT_BC_PRIMARY] for m in members)
    assert a == primary + rest == 3
    assert primary == 1


# --------------------------------------------------------- the ALL5RDS guard check
def _panel(source: str, *, persons=None, not_r3=0, bad=0, millions=None) -> dict:
    documented = amend.DOCUMENTED_ALL5RDS_POPULATIONS[source]
    return {
        "structure": {
            "ALL5RDS1_not_R3": not_r3,
            "R3_with_inapplicable_outcome_or_prior_year": bad,
        },
        "cohort_persons": {
            cohorts.COHORT_BC_ALL5RDS: documented["cases"]
            if persons is None
            else persons
        },
        "cohort_longwt_total_millions": {
            cohorts.COHORT_BC_ALL5RDS: (
                f"{float(documented['population_millions']) + 0.02:.3f}"
                if millions is None
                else millions
            )
        },
    }


@pytest.mark.parametrize("source", sorted(amend.DOCUMENTED_ALL5RDS_POPULATIONS))
def test_guard_check_reports_no_extra_restriction_when_everything_matches(
    source: str,
) -> None:
    result = amend.all5rds_guard_check(source, _panel(source))
    assert result["additional_restriction_introduced"] is False
    assert result["cases_match_documentation"] is True
    assert result["population_matches_documentation"] is True


@pytest.mark.parametrize(
    "overrides",
    [{"not_r3": 3}, {"persons": 6000}, {"millions": "299.900"}],
)
def test_guard_check_flags_any_additional_restriction(overrides: dict) -> None:
    result = amend.all5rds_guard_check("HC-244", _panel("HC-244", **overrides))
    assert result["additional_restriction_introduced"] is True


def test_committed_phase2c_counts_show_no_additional_restriction() -> None:
    report = json.loads((ROOT / "reports/cohort_counts_phase2c.json").read_text())
    for source, panel in report["panels"].items():
        result = amend.all5rds_guard_check(source, panel)
        assert result["additional_restriction_introduced"] is False, result
        assert result["ALL5RDS1_persons_failing_R3"] == 0
        assert result["R3_persons_failing_expenditure_applicability"] == 0


# --------------------------------------------------------------------- PSU folds
def test_cell_keys_have_no_panel_component_and_reject_reserved_codes() -> None:
    assert pf.psu_cell_key(2001, 3) == "S2001|U3"
    assert pf.psu_cell_key("2001", "03") == "S2001|U3"
    for bad in (-1, "-9", "x", True, None, 1.5):
        with pytest.raises(ValueError, match="non-negative integer"):
            pf.psu_cell_key(bad, 1)
    with pytest.raises(ValueError, match="non-negative integer"):
        pf.psu_cell_key(1, -9)


def test_shared_cell_in_two_panels_gets_one_fold() -> None:
    panel_a = [pf.psu_cell_key(s, p) for s in range(1, 40) for p in (1, 2, 3)]
    panel_b = [pf.psu_cell_key(s, p) for s in range(1, 40) for p in (2, 3, 4)]
    folds = pf.assign_psu_folds(panel_a + panel_b)
    persons = panel_a + panel_b
    assigned = pf.person_folds(persons)
    assert pf.cells_crossing_folds(persons, assigned) == 0
    assert len(folds) == len(set(persons))
    shared = set(panel_a) & set(panel_b)
    assert shared
    for cell in shared:
        assert {f for c, f in zip(persons, assigned, strict=True) if c == cell} == {
            folds[cell]
        }


def test_folds_are_deterministic_outcome_independent_and_balanced_in_cells() -> None:
    keys = [pf.psu_cell_key(s, p) for s in range(100, 200) for p in range(1, 5)]
    a = pf.assign_psu_folds(keys)
    assert a == pf.assign_psu_folds(reversed(keys))
    assert set(a.values()) == set(range(pf.N_OUTER_FOLDS))
    counts = [list(a.values()).count(f) for f in range(5)]
    assert min(counts) > 0.6 * max(counts)
    other = pf.assign_psu_folds(keys, seed=1)
    assert other != a  # the seed matters; nothing else (no outcome) is an input


def test_fold_hash_uses_its_own_seed_and_key_space() -> None:
    assert pf.PSU_FOLD_SEED == 2026120205
    seeds = {pf.inner_psu_seed(k) for k in range(5)}
    assert len(seeds) == 5
    assert pf.inner_psu_seed(0) == 20261202050
    for bad in (-1, 5, True, 1.0):
        with pytest.raises(ValueError, match="outer_fold"):
            pf.inner_psu_seed(bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="canonical PSU cell key"):
        pf.assign_psu_fold("P26:1234567", seed=1, n_folds=5)  # a household key
    with pytest.raises(ValueError, match="canonical household key"):
        assign_fold("S1|U1", seed=1, n_folds=5)  # and vice versa
    for kwargs in ({"n_folds": 1, "seed": 1}, {"n_folds": 5, "seed": -1}):
        with pytest.raises(ValueError, match="must be"):
            pf.assign_psu_fold("S1|U1", **kwargs)


def test_household_nesting_is_checked_not_assumed() -> None:
    households = ["H1", "H1", "H2", "H3"]
    cells = ["S1|U1", "S1|U1", "S1|U2", "S2|U1"]
    assert pf.check_household_nesting(households, cells) == 3
    with pytest.raises(ValueError, match="spans two PSU cells"):
        pf.check_household_nesting(["H1", "H1"], ["S1|U1", "S1|U2"])
    with pytest.raises(ValueError, match="one cell key per person"):
        pf.check_household_nesting(["H1"], [])
    # nesting means PSU grouping also keeps every household whole
    folds = pf.person_folds(cells)
    assert len({f for h, f in zip(households, folds, strict=True) if h == "H1"}) == 1
    assert pf.cells_crossing_folds(["a", "a"], [0, 1]) == 1
    with pytest.raises(ValueError, match="one fold per person"):
        pf.cells_crossing_folds(["a"], [])
