"""Phase 2C tests: eligibility cohorts, structural counts, feature-policy isolation.

Synthetic fixtures only; the committed registry (configuration, not data) is read
for the feature-policy checks.
"""

from __future__ import annotations

import copy
import itertools
import json
from decimal import Decimal
from pathlib import Path

import pytest

from healthcare_cost.data import cohort_counts as cc
from healthcare_cost.data import cohorts as co
from healthcare_cost.data.access import AccessPolicy, SealedHoldoutError
from healthcare_cost.data.eligibility import RULES, CohortFlags
from healthcare_cost.data.ingest import Schema
from healthcare_cost.data.layout import parse_sas_layout
from healthcare_cost.data.registry import (
    RegistryError,
    admitted_names,
    feature_set,
    policy_members,
    validate_registry,
    verify_policy_isolation,
)

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = json.loads((ROOT / "configs/variable_registry.json").read_text())
BY_NAME = {v["harmonized_name"]: v for v in REGISTRY["variables"]}


# ----------------------------------------------------------------- cohorts ----
def flags(yearind, all5, died, entr=0, pos=True) -> CohortFlags:
    return CohortFlags(yearind, all5, died, entr, pos)


APP_OK = co.Applicability(True, True, prvevy1=1, totprvy2=True)


def test_r3_and_r7_are_the_documented_boolean_definitions_exhaustively() -> None:
    values = (None, 0, 1, 2, 3)
    for yi, a5, d, w in itertools.product(
        values, values[:3], values[:3], (True, False, None)
    ):
        f = flags(yi, a5, d, 0, w)
        r3 = yi == 1 and w is True
        r7 = a5 == 1 or (d == 1 and yi == 1)
        assert RULES["R3_both_years_positive_weight"].predicate(f) is r3
        assert RULES["R7_documented_all5_or_died_in_both_years"].predicate(f) is r7
        assert co.in_cohort_a(f, APP_OK) is r3
        assert co.in_cohort_bc(f, APP_OK) is (r3 and r7)


def test_r3_imposes_no_all_five_rounds_or_complete_case_restriction() -> None:
    entrant = flags(1, 0, 0, entr=1)
    assert co.in_cohort_a(entrant, APP_OK)  # not ALL5RDS, still eligible
    assert not co.in_cohort_bc(entrant, APP_OK)  # not R7
    # predictor missingness is not an argument of any cohort function
    import inspect

    for fn in (co.in_cohort_a, co.in_cohort_bc, co.in_cohort_bc_all5rds):
        assert list(inspect.signature(fn).parameters) == ["flags", "app"]


def test_r7_keeps_second_year_decedents_present_in_both_years() -> None:
    decedent = flags(1, 0, 1)
    assert co.in_cohort_bc(decedent, APP_OK)
    year1_decedent = flags(2, 0, 1)  # died in year 1: no second-year outcome
    assert not co.in_cohort_a(year1_decedent, APP_OK)
    assert not co.in_cohort_bc(year1_decedent, APP_OK)


def test_inapplicable_expenditure_is_never_a_zero() -> None:
    f = flags(1, 1, 0)
    assert co.is_applicable(Decimal(0)) is True  # a legitimate recorded zero
    assert co.is_applicable(Decimal(12345)) is True
    for code in (-15, -9, -8, -7, -1, -2, -5):
        assert co.is_applicable(Decimal(code)) is False
    assert co.is_applicable(None) is False
    assert not co.in_cohort_a(f, co.Applicability(True, False))
    assert not co.in_cohort_a(f, co.Applicability(False, True))
    assert not co.in_cohort_a(f, co.Applicability(True, None))
    assert co.in_cohort_a(f, co.Applicability(True, True))


def test_all5rds_sensitivity_cohort() -> None:
    assert co.in_cohort_bc_all5rds(flags(1, 1, 0), APP_OK)
    assert not co.in_cohort_bc_all5rds(flags(1, 0, 1), APP_OK)


def test_secondary_payer_eligibility() -> None:
    f = flags(1, 1, 0)
    assert co.in_secondary_payer(f, co.Applicability(True, True, 1, True))
    # first-year coverage is the only coverage condition; zeros are retained
    assert co.in_secondary_payer(f, co.Applicability(True, True, 1, True))
    assert not co.in_secondary_payer(f, co.Applicability(True, True, 2, True))
    assert not co.in_secondary_payer(f, co.Applicability(True, True, None, True))
    assert not co.in_secondary_payer(f, co.Applicability(True, True, -1, True))
    # inapplicable second-year private payment is excluded, never zero-filled
    assert not co.in_secondary_payer(f, co.Applicability(True, True, 1, False))
    # base cohort rules still apply
    assert not co.in_secondary_payer(flags(2, 1, 0), APP_OK)
    assert not co.in_secondary_payer(flags(1, 0, 0), APP_OK, base=co.COHORT_BC)
    with pytest.raises(ValueError):
        co.in_secondary_payer(f, APP_OK, base="nope")
    # second-year coverage cannot condition membership: it is not an input at all
    assert "prvevy2" not in co.Applicability.__dataclass_fields__


def test_membership_common_population_decomposition() -> None:
    members = co.membership(flags(1, 0, 0, entr=1), APP_OK)
    assert members[co.COHORT_A] and not members[co.COHORT_BC] and members["A_not_BC"]
    both = co.membership(flags(1, 1, 0), APP_OK)
    assert both[co.COHORT_A] and both[co.COHORT_BC] and not both["A_not_BC"]


# ------------------------------------------------------- structural counts ----
SPEC = [
    ("DUID", 7, 0, True),
    ("PID", 3, 0, True),
    ("DUPERSID", 10, 0, True),
    ("YEARIND", 1, 0, False),
    ("ALL5RDS", 1, 0, False),
    ("DIED", 1, 0, False),
    ("ENTRSRVY", 1, 0, False),
    ("LONGWT", 10, 2, False),
    ("VARSTR", 4, 0, False),
    ("VARPSU", 1, 0, False),
    ("TOTEXPY1", 7, 0, False),
    ("TOTEXPY2", 7, 0, False),
    ("TOTPRVY2", 7, 0, False),
    ("PRVEVY1", 2, 0, False),
    ("AGEY1X", 2, 0, False),
]
DEFAULTS = {
    "DUID": "2600001",
    "PID": "101",
    "DUPERSID": "2600001101",
    "YEARIND": "1",
    "ALL5RDS": "1",
    "DIED": "0",
    "ENTRSRVY": "0",
    "LONGWT": "100.50",
    "VARSTR": "1001",
    "VARPSU": "1",
    "TOTEXPY1": "0",
    "TOTEXPY2": "0",
    "TOTPRVY2": "0",
    "PRVEVY1": "1",
    "AGEY1X": "40",
}


def _layout_text() -> str:
    col, lines = 1, []
    for i, (name, width, dec, char) in enumerate(SPEC):
        prefix = "INPUT " if i == 0 else "      "
        lines.append(f"{prefix}@{col} {name} {'$' if char else ''}{width}.{dec}")
        col += width
    lines[-1] += ";"
    return (
        "\n".join(lines + ["LABEL"] + [f"   {n}='{n} L'" for n, *_ in SPEC] + [";"])
        + "\n"
    )


def _line(**over: str) -> str:
    vals = {**DEFAULTS, **over}
    return "".join(
        vals[n].ljust(w) if char else vals[n].rjust(w) for n, w, _d, char in SPEC
    )


def _records(rows: list[dict[str, str]], tmp_path: Path):
    from healthcare_cost.data.access import AccessPolicy
    from healthcare_cost.data.ingest import read_records

    path = tmp_path / "x.dat"
    path.write_bytes("".join(_line(**r) + "\r\n" for r in rows).encode("ascii"))
    schema = Schema.from_layout(parse_sas_layout(_layout_text()))
    grant = AccessPolicy({"DEV": "development"}, authorized=["DEV"]).grant(
        "DEV", "parse"
    )
    return list(
        read_records(path, schema, source_id="DEV", grant=grant, strict=False)
    ), schema


def test_count_collector_counts_each_frozen_cohort(tmp_path: Path) -> None:
    rows = [
        {},  # ALL5RDS, both years, private yes
        {"DUID": "2600002", "PRVEVY1": "2"},  # no first-year private coverage
        {"DUID": "2600003", "ALL5RDS": "0", "DIED": "1"},  # decedent in both years: R7
        {"DUID": "2600004", "ALL5RDS": "0", "ENTRSRVY": "1"},  # R3 not R7
        {"DUID": "2600005", "YEARIND": "2", "TOTEXPY2": "-1"},  # year-1 only: out
        {"DUID": "2600006", "TOTPRVY2": "-1"},  # private payment inapplicable
        {"DUID": "2600007", "VARSTR": "1002", "VARPSU": "2", "AGEY1X": "-1"},
    ]
    records, schema = _records(rows, tmp_path)
    col = cc.CountCollector(schema=schema, predictors=["AGEY1X"])
    for r in records:
        col.add(r)
    out = col.to_json()
    assert out["records"] == 7
    assert out["cohort_persons"][co.COHORT_A] == 6
    assert out["cohort_persons"][co.COHORT_BC] == 5
    assert out["cohort_persons"]["A_not_BC"] == 1
    assert out["cohort_persons"][co.COHORT_BC_ALL5RDS] == 4
    assert out["cohort_persons"]["secondary_payer|" + co.COHORT_A] == 4
    assert out["structure"]["R3_not_R7"] == 1
    assert out["structure"]["DIED1_YEARIND1_not_ALL5RDS"] == 1
    assert "R3_with_inapplicable_outcome_or_prior_year" not in out["structure"]
    assert out["cohort_design_structure"][co.COHORT_A]["strata"] == 2
    assert out["predictor_missingness_cohort_A"]["persons"] == {
        "with_at_least_one_reserved_primary_predictor": 1,
        "with_no_reserved_primary_predictor": 5,
    }
    # aggregate output holds no identifier
    text = json.dumps(out)
    assert "2600001" not in text and "DUPERSID" not in text
    assert Decimal(out["cohort_longwt_total_millions"][co.COHORT_A]) >= 0


def test_cohort_counts_run_denies_sealed_holdout_before_reading(tmp_path: Path) -> None:
    with pytest.raises(SealedHoldoutError):
        cc.run(
            config_path=ROOT / "configs/data_sources.json",
            registry_path=ROOT / "configs/variable_registry.json",
            raw_root=tmp_path / "raw",
            processed_root=tmp_path / "processed",
            authorize=["HC-244", "HC-257"],
            out_json=tmp_path / "out.json",
        )
    assert not (tmp_path / "out.json").exists()
    config = json.loads((ROOT / "configs/data_sources.json").read_text())
    with pytest.raises(SealedHoldoutError):
        AccessPolicy.from_sources_config(config, authorized=["HC-257"])


# ----------------------------------------------------- feature-policy isolation --
def test_primary_policy_has_exactly_54_variables_including_age_sex_region() -> None:
    primary = policy_members(REGISTRY, "primary")
    assert len(primary) == 54 and primary == admitted_names(REGISTRY, "primary")
    assert {"AGEY1X", "SEX", "REGIONY1"} <= set(primary)


def test_no_identifier_design_future_or_unresolved_variable_in_primary() -> None:
    primary = policy_members(REGISTRY, "primary")
    for name in primary:
        v = BY_NAME[name]
        assert v["role"] == "predictor"
        assert v["reference_period"] in {"time_invariant", "Y1", "R1", "R2"}
        assert v["forecast_origin_status"] != "timing_unresolved"
        assert v["admission"] == "admit"
        assert not name.endswith("Y2")
    forbidden = {
        "DUID",
        "PID",
        "DUPERSID",
        "LONGWT",
        "VARSTR",
        "VARPSU",
        "YEARIND",
        "ALL5RDS",
        "DIED",
        "TOTEXPY2",
        "TOTPRVY2",
        "PANEL",
    }
    assert not forbidden & set(primary)
    assert not {n for n in primary if n.endswith("DXY1")}
    assert verify_policy_isolation(REGISTRY, "primary")["n_unresolved_timing"] == 0


def test_all_14_condition_flags_are_sensitivity_only() -> None:
    flagged = set(policy_members(REGISTRY, "condition_flag_sensitivity"))
    assert len(flagged) == 14
    # the documented first-year "ever diagnosed" flags (11 are literally *DXY1)
    assert {"CANCERY1", "ADHDADY1", "DIABDXY1_M18"} <= flagged
    assert sum(n.endswith("DXY1") for n in flagged) == 11
    for n in flagged:
        assert BY_NAME[n]["forecast_origin_status"] == "timing_unresolved"
        assert BY_NAME[n]["admission"] == "sensitivity_only"
    assert not flagged & set(policy_members(REGISTRY, "primary"))
    assert len(feature_set(REGISTRY, "condition_flag_sensitivity")) == 68


def test_demographic_ablation_removes_age_sex_region_together() -> None:
    ablated = policy_members(REGISTRY, "demographic_ablation")
    primary = set(policy_members(REGISTRY, "primary"))
    assert set(ablated) == primary - {"AGEY1X", "SEX", "REGIONY1"}
    assert len(ablated) == 51
    assert (
        verify_policy_isolation(REGISTRY, "demographic_ablation")["n_variables"] == 51
    )
    broken = copy.deepcopy(REGISTRY)
    broken["derived_policies"]["demographic_ablation"]["remove"] = ["AGEY1X", "SEX"]
    with pytest.raises(RegistryError):
        validate_registry(broken)


def test_h1_reduced_policy_removes_all_expenditure_features_keeps_utilization() -> None:
    reduced = set(policy_members(REGISTRY, "no_prior_year_expenditure"))
    primary = set(policy_members(REGISTRY, "primary"))
    removed = primary - reduced
    assert len(removed) == 19 and len(reduced) == 35
    assert all(BY_NAME[n]["units"].startswith("nominal US dollars") for n in removed)
    assert not any(
        BY_NAME[n]["units"].startswith("nominal US dollars") for n in reduced
    )
    counts = {n for n in primary if BY_NAME[n]["units"] == "count"}
    assert len(counts) == 10 and counts <= reduced  # utilization retained
    assert {"TOTEXPY1", "RXEXPY1", "TOTPRVY1", "OTHEXPY1"} <= removed
    # tampering with the removal list is rejected
    broken = copy.deepcopy(REGISTRY)
    broken["derived_policies"]["no_prior_year_expenditure"]["remove"].remove("TOTEXPY1")
    with pytest.raises(RegistryError):
        validate_registry(broken)


def test_derived_policies_cannot_add_variables() -> None:
    broken = copy.deepcopy(REGISTRY)
    broken["derived_policies"]["demographic_ablation"]["remove"] = [
        "AGEY1X",
        "SEX",
        "ZZZ",
    ]
    with pytest.raises(RegistryError):
        validate_registry(broken)
    broken2 = copy.deepcopy(REGISTRY)
    broken2["derived_policies"]["extra"] = {
        "base": "primary",
        "remove": ["SEX"],
        "remove_rule": "explicit",
    }
    with pytest.raises(RegistryError):
        validate_registry(broken2)
    with pytest.raises(ValueError):
        policy_members(REGISTRY, "not_a_policy")


def test_isolation_detects_tampered_primary_members() -> None:
    for bad_name, field, value in (
        ("TOTEXPY2", "role", "outcome"),
        ("LONGWT", "role", "survey_design"),
        ("DUPERSID", "role", "identifier"),
    ):
        tampered = copy.deepcopy(REGISTRY)
        entry = next(
            v for v in tampered["variables"] if v["harmonized_name"] == bad_name
        )
        entry["policy_membership"] = ["primary"]
        entry["admission"] = "admit"
        assert entry[field] == value
        with pytest.raises(RegistryError):
            verify_policy_isolation(tampered, "primary")
        with pytest.raises(RegistryError):
            validate_registry(tampered)
    unresolved = copy.deepcopy(REGISTRY)
    flag = next(
        v for v in unresolved["variables"] if v["harmonized_name"].endswith("DXY1")
    )
    flag["policy_membership"] = ["primary", "demographic_sensitivity"]
    with pytest.raises(RegistryError):
        verify_policy_isolation(unresolved, "primary")


def test_fairness_audit_variables_are_never_model_inputs() -> None:
    with pytest.raises(RegistryError):
        verify_policy_isolation(REGISTRY, "fairness_audit")
    with pytest.raises(ValueError):
        feature_set(REGISTRY, "fairness_audit")
    audit = set(policy_members(REGISTRY, "fairness_audit"))
    for pol in ("primary", "demographic_ablation", "no_prior_year_expenditure"):
        assert not audit & set(policy_members(REGISTRY, pol))
    assert not audit & set(feature_set(REGISTRY, "demographic_sensitivity"))


def test_committed_registry_validates_and_is_frozen() -> None:
    validate_registry(REGISTRY)
    assert REGISTRY["status"] == "frozen"
    assert REGISTRY["default_admission"] == "exclude"
    assert set(REGISTRY["derived_policies"]) == {
        "demographic_ablation",
        "no_prior_year_expenditure",
    }
