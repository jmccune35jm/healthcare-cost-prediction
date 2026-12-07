"""Phase 3: development-only access, cohorts, sentinels, monetary conversion, isolation.

Synthetic fixed-width fixtures only; no real record is read.
"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from healthcare_cost.data import cohorts_amendment as ca
from healthcare_cost.data import dev_frame as df
from healthcare_cost.data.access import (
    AccessDeniedError,
    AccessPolicy,
    SealedHoldoutError,
)
from healthcare_cost.data.ingest import Record, Schema
from healthcare_cost.data.layout import parse_sas_layout
from healthcare_cost.data.registry import feature_set

ROOT = Path(__file__).resolve().parents[1]
INDEX = {
    2021: Decimal("100"),
    2022: Decimal("110"),
    2023: Decimal("121"),
    2024: Decimal("132"),
}
YEARS = (2021, 2022)

SPEC: list[tuple[str, int, int, bool]] = [
    ("DUID", 7, 0, True),
    ("PANEL", 2, 0, False),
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
    ("AGEY1X", 3, 0, False),
    ("SEX", 2, 0, False),
    ("RXTOTY1", 3, 0, False),
    ("RXEXPY1", 7, 0, False),
    ("FAMINCY1", 8, 0, False),
    ("RACETHX", 2, 0, False),
]
DEFAULTS = {
    "DUID": "2600001",
    "PANEL": "26",
    "YEARIND": "1",
    "ALL5RDS": "1",
    "DIED": "2",
    "ENTRSRVY": "1",
    "LONGWT": "100.00",
    "VARSTR": "1001",
    "VARPSU": "1",
    "TOTEXPY1": "1000",
    "TOTEXPY2": "2000",
    "TOTPRVY2": "500",
    "PRVEVY1": "1",
    "AGEY1X": "40",
    "SEX": "2",
    "RXTOTY1": "3",
    "RXEXPY1": "300",
    "FAMINCY1": "50000",
    "RACETHX": "3",
}


def _var(
    name: str,
    role: str,
    admission: str,
    units: str,
    period: str,
    policies: list[str],
    codes: list[int],
) -> dict[str, Any]:
    return {
        "harmonized_name": name,
        "role": role,
        "admission": admission,
        "units": units,
        "reference_period": period,
        "policy_membership": policies,
        "documented_reserved_codes": codes,
        "source_names": {"HC-244": name, "HC-252": name, "HC-257": name},
        "availability": {"HC-244": True, "HC-252": True, "HC-257": True},
        "type": "integer",
    }


NOMINAL = "nominal US dollars of the first year"
REGISTRY: dict[str, Any] = {
    "variables": [
        _var(
            "TOTEXPY1",
            "predictor",
            "admit",
            NOMINAL,
            "Y1",
            ["primary"],
            [-1, -7, -8, -9, -15],
        ),
        _var(
            "RXEXPY1",
            "predictor",
            "admit",
            NOMINAL,
            "Y1",
            ["primary"],
            [-1, -7, -8, -9, -15],
        ),
        _var(
            "RXTOTY1",
            "predictor",
            "admit",
            "count",
            "Y1",
            ["primary"],
            [-1, -2, -7, -8, -9, -15],
        ),
        _var(
            "AGEY1X",
            "predictor",
            "admit",
            "years",
            "Y1",
            ["primary"],
            [-1, -2, -7, -8, -9, -15],
        ),
        _var(
            "SEX",
            "predictor",
            "admit",
            "coded category",
            "time_invariant",
            ["primary"],
            [-1, -7, -8, -9, -15],
        ),
        _var(
            "FAMINCY1",
            "predictor",
            "sensitivity_only",
            "coded category or amount",
            "Y1",
            ["demographic_sensitivity"],
            [-1],
        ),
        _var(
            "RACETHX",
            "audit",
            "audit_only",
            "coded category",
            "time_invariant",
            ["fairness_audit"],
            [-1, -7, -8, -9, -15],
        ),
        _var(
            "TOTEXPY2",
            "outcome",
            "exclude",
            "nominal US dollars of the second year",
            "Y2",
            [],
            [-1],
        ),
    ],
    "derived_policies": {
        "no_prior_year_expenditure": {
            "base": "primary",
            "remove": ["TOTEXPY1", "RXEXPY1"],
        },
        "demographic_ablation": {"base": "primary", "remove": ["AGEY1X", "SEX"]},
    },
    "panels": {},
}
RESERVED = {
    "TOTEXPY1": (-1, -7, -8, -9, -15),
    "RXEXPY1": (-1, -7, -8, -9, -15),
    "RXTOTY1": (-1, -2, -7, -8, -9, -15),
    "AGEY1X": (-1, -2, -7, -8, -9, -15),
    "SEX": (-1, -7, -8, -9, -15),
    "FAMINCY1": (-1,),
    "RACETHX": (-1, -7, -8, -9, -15),
}


def _schema() -> Schema:
    col, lines = 1, []
    for i, (name, width, dec, char) in enumerate(SPEC):
        prefix = "INPUT " if i == 0 else "      "
        lines.append(f"{prefix}@{col} {name} {'$' if char else ''}{width}.{dec}")
        col += width
    lines[-1] += ";"
    text = (
        "\n".join(lines)
        + "\nLABEL\n"
        + "\n".join(f"   {n}='{n} LABEL'" for n, *_ in SPEC)
        + "\n;\n"
    )
    return Schema.from_layout(parse_sas_layout(text))


def _line(over: dict[str, str] | None = None) -> str:
    values = {**DEFAULTS, **(over or {})}
    return "".join(
        values[n].ljust(w) if char else values[n].rjust(w) for n, w, _d, char in SPEC
    )


def _build(rows: list[dict[str, str]], sid: str = "HC-244") -> df.PanelFrame:
    schema = _schema()
    records = [Record(_line(r), schema) for r in rows]
    # the synthetic layout lacks several registry names on purpose (absent variables)
    return df.build_panel_frame(
        records,
        schema=schema,
        registry=REGISTRY,
        source_id=sid,
        panel=26,
        years=YEARS,
        reserved=RESERVED,
        prices=INDEX,
    )


# ----------------------------------------------------------------- access control
def test_holdout_and_other_sources_are_refused_before_any_io(tmp_path: Path) -> None:
    for sid in ("HC-257", "HC-225", "BOGUS"):
        with pytest.raises(df.DevPipelineError):
            df.load_development_panels(
                config_path=tmp_path / "missing.json",
                registry_path=tmp_path / "missing.json",
                price_index_path=tmp_path / "missing.json",
                raw_root=tmp_path,
                processed_root=tmp_path,
                authorize=[sid],
            )
    with pytest.raises(df.DevPipelineError):
        _build([{}], sid="HC-257")


def test_access_policy_still_denies_the_holdout_on_the_real_configuration() -> None:
    import json

    config = json.loads((ROOT / "configs/data_sources.json").read_text())
    with pytest.raises(SealedHoldoutError):
        AccessPolicy.from_sources_config(config, authorized=["HC-257"])
    policy = AccessPolicy.from_sources_config(config, authorized=list(df.DEV_SOURCES))
    assert policy.authorized_sources == frozenset(df.DEV_SOURCES)
    with pytest.raises(AccessDeniedError):
        policy.grant("HC-257", "parse")


def test_dev_sources_are_exactly_the_two_development_panels() -> None:
    assert df.DEV_SOURCES == ("HC-244", "HC-252")
    assert df.HOLDOUT_SOURCE == "HC-257"


def test_no_holdout_data_file_exists() -> None:
    # Phase 7B performed the single authorized extraction; nothing else may exist
    found = {str(p.relative_to(ROOT)) for p in (ROOT / "data").rglob("h257*.dat")}
    assert found <= {"data/processed/meps_holdout/h257/h257.dat"}


# ---------------------------------------------------------------------- cohorts
def test_cohort_membership_and_applicability() -> None:
    frame = _build(
        [
            {},  # in A and primary B/C
            {"ALL5RDS": "2"},  # in A, not primary B/C
            {"ALL5RDS": "2", "DIED": "1"},  # R7 only
            {"YEARIND": "2"},  # not A
            {"LONGWT": "0.00"},  # not A
            {"TOTEXPY2": "-9"},  # inapplicable outcome: not A
            {"TOTEXPY1": "-1"},  # inapplicable prior year: not A
            {"TOTEXPY2": "0"},  # valid zero stays in A
            {"PRVEVY1": "2"},  # A but not secondary payer
            {"TOTPRVY2": "-1"},  # A, TOTPRVY2 inapplicable: not secondary
        ]
    )
    c = frame.cohorts
    assert c[ca.COHORT_A].tolist() == [1, 1, 1, 0, 0, 0, 0, 1, 1, 1]
    assert c[ca.COHORT_BC_PRIMARY].tolist() == [1, 0, 0, 0, 0, 0, 0, 1, 1, 1]
    assert c[ca.COHORT_BC_R7_SENSITIVITY].tolist() == [1, 0, 1, 0, 0, 0, 0, 1, 1, 1]
    assert c[ca.COHORT_A_NOT_BC_PRIMARY].tolist() == [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    secondary = c[f"secondary_payer|{ca.COHORT_A}"].tolist()
    assert secondary == [1, 1, 1, 0, 0, 0, 0, 1, 0, 0]
    assert not frame.flags["totexpy2_applicable"].iloc[5]


def test_outcome_zero_is_valid_and_reserved_is_missing_not_zero() -> None:
    frame = _build([{"TOTEXPY2": "0"}, {"TOTEXPY2": "-9"}, {}])
    y2 = frame.outcomes["y2"].to_numpy()
    assert y2[0] == 0.0
    assert np.isnan(y2[1])
    assert y2[2] == pytest.approx(2000 * 132 / 110)


# ------------------------------------------------------------ sentinel handling
def test_documented_reserved_codes_become_missing_with_their_code() -> None:
    frame = _build(
        [
            {"RXTOTY1": "-1"},
            {"RXTOTY1": "-2"},
            {"RXTOTY1": "-9"},
            {"RXTOTY1": "0"},
            {"RXTOTY1": "7"},
        ]
    )
    values = frame.features["RXTOTY1"].to_numpy()
    codes = frame.codes["RXTOTY1"].tolist()
    assert codes == [-1, -2, -9, 0, 0]
    assert np.isnan(values[:3]).all()
    assert values[3] == 0.0  # valid zero is not missing
    assert values[4] == 7.0
    assert [df.code_kind(c) for c in codes] == [
        "structural",
        "structural",
        "item_missing",
        "valid",
        "valid",
    ]


def test_legitimate_negative_income_is_not_missing() -> None:
    # only -1 is documented for FAMINCY1: -2 and -7 are legitimate negative amounts
    frame = _build([{"FAMINCY1": "-1"}, {"FAMINCY1": "-7"}, {"FAMINCY1": "-12000"}])
    values = frame.features["FAMINCY1"].to_numpy()
    assert frame.codes["FAMINCY1"].tolist() == [-1, 0, 0]
    assert np.isnan(values[0])
    assert values[1] == -7.0 and values[2] == -12000.0
    assert frame.undocumented_negative["FAMINCY1"] == 2


def test_unparseable_field_is_flagged_not_zero() -> None:
    schema = _schema()
    text = _line()
    start = sum(w for n, w, _d, _c in SPEC[: [n for n, *_ in SPEC].index("RXTOTY1")])
    broken = text[:start] + "abc" + text[start + 3 :]
    frame = df.build_panel_frame(
        [Record(broken, schema)],
        schema=schema,
        registry=REGISTRY,
        source_id="HC-244",
        panel=26,
        years=YEARS,
        reserved=RESERVED,
        prices=INDEX,
    )
    assert frame.codes["RXTOTY1"].iloc[0] == df.PARSE_FAILURE
    assert np.isnan(frame.features["RXTOTY1"].iloc[0])


# --------------------------------------------------------------- monetary units
def test_conversion_uses_each_variables_own_reference_year() -> None:
    frame = _build([{"TOTEXPY1": "1000", "TOTEXPY2": "1000"}])
    # year-1 variables use 2021 (panel year 1); the year-2 outcome uses 2022
    assert frame.outcomes["y1"].iloc[0] == pytest.approx(1000 * 132 / 100)
    assert frame.outcomes["y2"].iloc[0] == pytest.approx(1000 * 132 / 110)
    assert frame.features["TOTEXPY1"].iloc[0] == pytest.approx(1320.0)
    assert frame.nominal["TOTEXPY1"].iloc[0] == 1000.0
    assert frame.outcomes["y2_nominal"].iloc[0] == 1000.0


def test_only_monetary_variables_are_price_adjusted() -> None:
    frame = _build([{"RXTOTY1": "5", "AGEY1X": "41", "SEX": "2", "RXEXPY1": "300"}])
    assert frame.features["RXTOTY1"].iloc[0] == 5.0
    assert frame.features["AGEY1X"].iloc[0] == 41.0
    assert frame.features["SEX"].iloc[0] == 2.0
    assert frame.features["RXEXPY1"].iloc[0] == pytest.approx(300 * 1.32)
    assert "RXTOTY1" not in frame.nominal.columns
    assert (
        "FAMINCY1" not in frame.nominal.columns
    )  # "coded category or amount": not dollars


def test_second_panel_uses_its_own_calendar_years() -> None:
    schema = _schema()
    frame = df.build_panel_frame(
        [Record(_line(), schema)],
        schema=schema,
        registry=REGISTRY,
        source_id="HC-252",
        panel=27,
        years=(2022, 2023),
        reserved=RESERVED,
        prices=INDEX,
    )
    assert frame.outcomes["y1"].iloc[0] == pytest.approx(1000 * 132 / 110)
    assert frame.outcomes["y2"].iloc[0] == pytest.approx(2000 * 132 / 121)


# ------------------------------------------------------------- feature isolation
def test_feature_matrices_contain_exactly_the_registry_feature_set() -> None:
    frame = _build([{}, {"AGEY1X": "50"}])
    for policy in ("primary", "no_prior_year_expenditure", "demographic_ablation"):
        cols = tuple(df.feature_matrix(frame, REGISTRY, policy).columns)
        assert cols == tuple(sorted(feature_set(REGISTRY, policy)))
    assert "TOTEXPY1" not in df.feature_matrix(
        frame, REGISTRY, "no_prior_year_expenditure"
    )
    ablated = df.feature_matrix(frame, REGISTRY, "demographic_ablation")
    assert not {"AGEY1X", "SEX"} & set(ablated.columns)


def test_audit_outcome_identifier_and_design_never_enter_features() -> None:
    frame = _build([{}])
    forbidden = {"RACETHX", "TOTEXPY2", "DUID", "LONGWT", "VARSTR", "VARPSU", "YEARIND"}
    for policy in df.FEATURE_POLICIES:
        try:
            cols = set(df.feature_matrix(frame, REGISTRY, policy).columns)
        except Exception:
            continue
        assert not forbidden & cols
    assert not forbidden & set(frame.features.columns)
    assert "RACETHX" in frame.audit.columns
    with pytest.raises(df.DevPipelineError):
        df.feature_matrix(frame, REGISTRY, "fairness_audit")


def test_identifiers_are_not_retained() -> None:
    frame = _build([{"DUID": "2600123"}, {"DUID": "2600123"}, {"DUID": "2600456"}])
    assert list(frame.ids.columns) == ["household"]
    assert frame.ids["household"].tolist() == [0, 0, 1]
    dumped = repr(frame.ids.to_dict()) + repr(frame.design.to_dict())
    assert "2600123" not in dumped


def test_nominal_sensitivity_matrix_replaces_dollar_columns_only() -> None:
    frame = _build([{"TOTEXPY1": "1000", "RXTOTY1": "4"}])
    nominal = df.feature_matrix(frame, REGISTRY, "primary", nominal=True)
    assert nominal["TOTEXPY1"].iloc[0] == 1000.0
    assert nominal["RXTOTY1"].iloc[0] == 4.0


# -------------------------------------------------------- leakage and no learning
def test_features_do_not_depend_on_second_year_values() -> None:
    a = _build([{"TOTEXPY2": "10", "TOTPRVY2": "5"}, {"TOTEXPY2": "99999"}])
    b = _build([{"TOTEXPY2": "77777", "TOTPRVY2": "9"}, {"TOTEXPY2": "3"}])
    assert a.features.equals(b.features)
    assert a.codes.equals(b.codes)
    assert not a.outcomes["y2"].equals(b.outcomes["y2"])


def test_pipeline_is_rowwise_and_order_equivariant() -> None:
    rows = [
        {"TOTEXPY1": "100", "AGEY1X": "20"},
        {"TOTEXPY1": "9000", "AGEY1X": "70", "RXTOTY1": "-9"},
        {"TOTEXPY1": "300", "FAMINCY1": "-5"},
    ]
    fwd = _build(rows)
    rev = _build(rows[::-1])
    assert fwd.features.iloc[::-1].reset_index(drop=True).equals(rev.features)
    # dropping a row leaves every other row unchanged: nothing learned
    two = _build(rows[:2])
    assert two.features.equals(fwd.features.iloc[:2])


def test_analysis_code_never_uses_random_numbers() -> None:
    forbidden = (
        "np.random",
        "numpy.random",
        "default_rng",
        "import random",
        "RandomState",
    )
    for path in (ROOT / "src/healthcare_cost/analysis").glob("*.py"):
        text = path.read_text()
        assert not any(tok in text for tok in forbidden), path.name
    assert (
        "np.random" not in (ROOT / "src/healthcare_cost/data/dev_frame.py").read_text()
    )
