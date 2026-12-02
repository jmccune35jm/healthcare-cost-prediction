"""Layout parser and variable-registry governance tests (synthetic fixtures)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from healthcare_cost.data import registry as reg
from healthcare_cost.data import registry_spec as spec
from healthcare_cost.data.layout import (
    LayoutParseError,
    parse_reserved_codes,
    parse_sas_layout,
    record_length,
)

REPO = Path(__file__).resolve().parents[1]

SAS_TEXT = """\
Header prose that must be ignored.
   DATA PUFLIB.H999;
   INFILE 'H999.DAT' LRECL=40;
   INPUT @1 DUID $7.0
      @8 TOTEXPY1 6.0
      @14 TOTEXPY2 7.0
      @21 LONGWT 13.6
      @34 SEX 1.0
   ;
FORMAT
       TOTEXPY1     TOTEXPYA.
       SEX          SEXF.
       DUID         $DUIDF.
   ;
LABEL
      DUID        ='PANEL # + ENCRYPTED DU IDENTIFIER'
      TOTEXPY1    ='TOTAL HEALTH CARE EXP 23'
      TOTEXPY2    ='TOTAL HEALTH CARE EXP 24'
      LONGWT      ='LONGITUDINAL WEIGHT'
      SEX         ='SEX'
   ;
VALUE TOTEXPYA
  -15 = '-15 CANNOT BE COMPUTED'
  -1 = '-1 INAPPLICABLE'
  0 = '0'
  1 - 100 = '$1 - $100'
  ;
VALUE SEXF
  -9 = '-9 NOT ASCERTAINED'
  1 = '1 MALE'
  2 = '2 FEMALE'
  ;
VALUE $DUIDF
  ;
"""


def test_parse_layout_fields_and_labels() -> None:
    fields = parse_sas_layout(SAS_TEXT)
    assert list(fields) == ["DUID", "TOTEXPY1", "TOTEXPY2", "LONGWT", "SEX"]
    duid = fields["DUID"]
    assert (duid.start, duid.width, duid.decimals, duid.is_character) == (
        1,
        7,
        0,
        True,
    )
    assert fields["LONGWT"].decimals == 6
    assert fields["TOTEXPY2"].label == "TOTAL HEALTH CARE EXP 24"
    assert record_length(fields) == 34


def test_parse_layout_rejects_missing_or_duplicate_input() -> None:
    with pytest.raises(LayoutParseError):
        parse_sas_layout("no input statement here")
    with pytest.raises(LayoutParseError):
        parse_sas_layout("INPUT @1 A 1.0\n @2 A 1.0\n ;")
    with pytest.raises(LayoutParseError):
        parse_sas_layout("INPUT @1\n ;")


def test_parse_reserved_codes_uses_value_blocks() -> None:
    codes = parse_reserved_codes(SAS_TEXT)
    assert codes["TOTEXPY1"] == (-15, -1)
    assert codes["SEX"] == (-9,)
    assert "LONGWT" not in codes
    assert codes["DUID"] == ()


# ------------------------------------------------------------- registry rules
def _entry(**overrides: object) -> dict:
    entry = {
        "harmonized_name": "TOTEXPY1",
        "source_names": {"HC-1": "TOTEXPY1"},
        "availability": {"HC-1": True},
        "definition": "first-year total expenditures",
        "type": "integer",
        "units": "USD",
        "reference_period": "Y1",
        "earliest_availability": "after_round_3_interview_early_year_2",
        "documented_reserved_codes": [-1],
        "transformation": "none",
        "role": "predictor",
        "admission": "admit",
        "policy_membership": ["primary", "demographic_sensitivity"],
        "justification": "A substantive justification for admission.",
        "leakage_concerns": "A substantive leakage assessment statement.",
        "permitted_uses": ["model_input"],
        "documentation_reference": "synthetic",
        "information_timing": "first_year_annual_aggregate",
        "forecast_origin_status": "retrospective_first_year_measure",
        "retrospective_update_risk": "possible_revision_after_year_end",
    }
    entry.update(overrides)
    return entry


def _registry(*entries: dict) -> dict:
    return {
        "schema_version": 1,
        "status": "proposed_not_frozen",
        "default_admission": "exclude",
        "unlisted_variables_policy": "exclude",
        "panels": {"HC-1": {}},
        "exclusion_rules": [{"rule_id": "Y2", "pattern": r"Y2$"}],
        "variables": list(entries or [_entry()]),
    }


def test_valid_minimal_registry_passes() -> None:
    reg.validate_registry(_registry())
    assert reg.admitted_names(_registry(), "primary") == ("TOTEXPY1",)


def _invalid(*entries: dict) -> reg.RegistryError:
    with pytest.raises(reg.RegistryError) as info:
        reg.validate_registry(_registry(*entries))
    return info.value


def test_top_level_defaults_are_enforced() -> None:
    for key, value in [
        ("default_admission", "admit"),
        ("unlisted_variables_policy", "admit"),
        ("schema_version", 7),
        ("status", "draft"),
    ]:
        registry = _registry()
        registry[key] = value
        with pytest.raises(reg.RegistryError):
            reg.validate_registry(registry)
    registry = _registry()
    registry["exclusion_rules"] = []
    with pytest.raises(reg.RegistryError, match="exclusion rule"):
        reg.validate_registry(registry)


@pytest.mark.parametrize(
    "role", ["outcome", "identifier", "survey_design", "cohort_definition", "audit"]
)
def test_non_predictor_roles_can_never_be_admitted(role: str) -> None:
    err = _invalid(_entry(role=role))
    assert "never be admitted" in str(err) or "must have admission" in str(err)


@pytest.mark.parametrize("period", ["Y2", "R3", "R4", "R5", "two_year"])
def test_future_periods_cannot_be_admitted(period: str) -> None:
    assert "inadmissible" in str(_invalid(_entry(reference_period=period)))


def test_late_availability_cannot_be_admitted() -> None:
    err = _invalid(_entry(earliest_availability="round_3_interview_early_year_2"))
    assert "availability" in str(err)


def test_exclusion_rule_blocks_admission() -> None:
    err = _invalid(
        _entry(
            harmonized_name="TOTEXPY2",
            source_names={"HC-1": "TOTEXPY2"},
        )
    )
    assert "matches exclusion rule" in str(err)


def test_admission_requires_substantive_text() -> None:
    assert "justification" in str(_invalid(_entry(justification="ok")))
    assert "leakage_concerns" in str(_invalid(_entry(leakage_concerns="")))


def test_policy_membership_must_match_admission() -> None:
    assert "admit" in str(_invalid(_entry(policy_membership=["primary"])))
    assert "sensitivity_only" in str(
        _invalid(
            _entry(
                admission="sensitivity_only",
                policy_membership=["primary", "demographic_sensitivity"],
            )
        )
    )
    assert "audit_only" in str(
        _invalid(
            _entry(role="audit", admission="audit_only", policy_membership=["primary"])
        )
    )
    assert "excluded" in str(
        _invalid(_entry(admission="exclude", policy_membership=["primary"]))
    )
    assert "invalid policy_membership" in str(
        _invalid(_entry(policy_membership=["everything"]))
    )


def test_duplicates_and_missing_fields_detected() -> None:
    assert "duplicate harmonized_name" in str(
        _invalid(_entry(), _entry(source_names={"HC-1": "OTHER"}))
    )
    assert "already used" in str(_invalid(_entry(), _entry(harmonized_name="OTHER")))
    incomplete = _entry()
    del incomplete["justification"]
    assert "missing fields" in str(_invalid(incomplete))


def test_enum_violations_detected() -> None:
    for field, value in [
        ("role", "nonsense"),
        ("admission", "maybe"),
        ("type", "blob"),
        ("reference_period", "tomorrow"),
        ("earliest_availability", "never"),
    ]:
        assert f"invalid {field}" in str(_invalid(_entry(**{field: value})))


def test_availability_must_match_layout() -> None:
    registry = _registry()
    reg.validate_registry(registry, layout_names={"HC-1": ["TOTEXPY1"]})
    with pytest.raises(reg.RegistryError, match="disagrees with layout"):
        reg.validate_registry(registry, layout_names={"HC-1": ["SOMETHING_ELSE"]})
    bad = copy.deepcopy(registry)
    bad["variables"][0]["availability"]["HC-1"] = False
    with pytest.raises(reg.RegistryError, match="disagrees with layout"):
        reg.validate_registry(bad, layout_names={"HC-1": ["TOTEXPY1"]})


def test_admitted_names_rejects_unknown_policy() -> None:
    with pytest.raises(ValueError, match="unknown policy"):
        reg.admitted_names(_registry(), "everything")


# ---------------------------------------------------- builder (synthetic layout)
def test_builder_marks_unavailable_variables_with_synthetic_layouts() -> None:
    texts = dict.fromkeys(spec.PANELS, SAS_TEXT)
    built = spec.build_registry(texts)
    by_name = {v["harmonized_name"]: v for v in built["variables"]}
    assert by_name["TOTEXPY1"]["availability"] == dict.fromkeys(spec.PANELS, True)
    assert by_name["RXEXPY1"]["availability"] == dict.fromkeys(spec.PANELS, False)
    assert by_name["TOTEXPY1"]["documented_reserved_codes"] == [-15, -1]
    assert built["status"] == "proposed_not_frozen"
    assert built["panels"]["HC-257"]["documented_variable_count"] == 5


# ------------------------------------------------------ checked-in registry
@pytest.fixture(scope="module")
def checked_in() -> dict:
    return json.loads((REPO / "configs" / "variable_registry.json").read_text())


def test_checked_in_registry_is_valid_and_not_frozen(checked_in: dict) -> None:
    reg.validate_registry(checked_in)
    assert checked_in["status"] == "proposed_not_frozen"
    assert set(checked_in["panels"]) == {"HC-244", "HC-252", "HC-257"}


def test_every_registered_variable_exists_in_all_three_layouts(
    checked_in: dict,
) -> None:
    for variable in checked_in["variables"]:
        assert all(variable["availability"].values()), variable["harmonized_name"]


def test_checked_in_governance_invariants(checked_in: dict) -> None:
    primary = set(reg.admitted_names(checked_in, "primary"))
    sensitivity = set(reg.admitted_names(checked_in, "demographic_sensitivity"))
    audit = set(reg.admitted_names(checked_in, "fairness_audit"))
    assert primary <= sensitivity
    assert not (primary & audit)
    assert not (sensitivity & audit)
    by_name = {v["harmonized_name"]: v for v in checked_in["variables"]}
    for must_not_be_input in ("TOTEXPY2", "TOTPRVY2", "LONGWT", "VARSTR", "VARPSU"):
        assert must_not_be_input not in sensitivity
    for name in ("DUPERSID", "DUID", "PANEL", "YEARIND", "DIED", "ALL5RDS"):
        assert name not in sensitivity
    for name in ("RACETHX", "HISPANX", "RACEV1X"):
        assert name in audit
        assert name not in sensitivity
    # No second-year or Round 3-5 information in any model-input policy.
    for name in sensitivity:
        assert by_name[name]["reference_period"] in {"time_invariant", "Y1", "R1", "R2"}
    # Outcome and charge variables are never inputs.
    assert by_name["TOTEXPY2"]["role"] == "outcome"
    assert by_name["TOTTCHY2"]["admission"] == "exclude"
    # Race/ethnicity and socioeconomic status are not in the primary policy.
    for name in ("RACETHX", "POVCATY1", "EDUCYR", "MARRYY1X", "FAMINCY1"):
        assert name not in primary


def test_checked_in_registry_has_no_personal_paths(checked_in: dict) -> None:
    assert "/Users/" not in json.dumps(checked_in)
