"""Phase 2B tests: panel access control, parsing, structural diagnostics.

Everything here uses small *synthetic* fixtures that mimic the MEPS file layout
conventions.  No test reads, downloads or depends on any real survey record.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from healthcare_cost.data import acquisition as acq
from healthcare_cost.data import eligibility as elig
from healthcare_cost.data import households as hh
from healthcare_cost.data import price_index as pix
from healthcare_cost.data import structural as st
from healthcare_cost.data import structural_report as sr
from healthcare_cost.data.access import (
    AccessDeniedError,
    AccessPolicy,
    PanelAccessGrant,
    SealedHoldoutError,
)
from healthcare_cost.data.ingest import (
    FieldParseError,
    IngestError,
    Record,
    RecordFormatError,
    Schema,
    SchemaError,
    parse_numeric,
    read_records,
)
from healthcare_cost.data.layout import (
    LayoutField,
    parse_reserved_codes,
    parse_sas_layout,
)
from healthcare_cost.data.registry import (
    RegistryError,
    admitted_names,
    validate_registry,
)

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- fixtures --
ROLES = {
    "DEV": "development",
    "DEV2": "development",
    "HOLD": "holdout",
    "CAND": "candidate_not_approved",
}
EXP = st.expenditure_variables()
SPEC: list[tuple[str, int, int, bool, str]] = [
    ("DUID", 7, 0, True, "PANEL # + ENCRYPTED DU IDENTIFIER"),
    ("PID", 3, 0, True, "PERSON NUMBER"),
    ("DUPERSID", 10, 0, True, "PERSON ID (DUID + PID)"),
    ("PANEL", 2, 0, False, "PANEL NUMBER"),
    ("DATAYEARY2", 4, 0, True, "DATA YEAR FOR SECOND YEAR"),
    ("YEARIND", 1, 0, False, "YEARS IN SCOPE FLAG"),
    ("ALL5RDS", 1, 0, False, "ALL FIVE ROUNDS FLAG"),
    ("DIED", 1, 0, False, "DIED FLAG"),
    ("INST", 1, 0, False, "INSTITUTIONALIZED FLAG"),
    ("MILITARY", 1, 0, False, "MILITARY FLAG"),
    ("ENTRSRVY", 1, 0, False, "ENTERED SURVEY FLAG"),
    ("LEFTUS", 1, 0, False, "LEFT US FLAG"),
    ("OTHER", 1, 0, False, "OTHER FLAG"),
    ("LONGWT", 10, 2, False, "LONGITUDINAL WEIGHT"),
    ("VARSTR", 4, 0, False, "VARIANCE STRATUM"),
    ("VARPSU", 1, 0, False, "VARIANCE PSU"),
    ("AGEY1X", 2, 0, False, "AGE Y1 (EDITED) 21"),
    *[(name, 7, 0, False, f"{name} LABEL 2{name[-1]}") for name in EXP],
]
DEFAULTS = {name: "0" for name, *_ in SPEC}
DEFAULTS.update(
    DUID="2600001",
    PID="101",
    DUPERSID="2600001101",
    PANEL="26",
    DATAYEARY2="2022",
    YEARIND="1",
    ALL5RDS="1",
    LONGWT="100.50",
    VARSTR="1001",
    VARPSU="1",
    AGEY1X="40",
)


def layout_text(spec=SPEC) -> str:
    col, lines = 1, []
    for i, (name, width, dec, char, _label) in enumerate(spec):
        prefix = "INPUT " if i == 0 else "      "
        lines.append(f"{prefix}@{col} {name} {'$' if char else ''}{width}.{dec}")
        col += width
    lines[-1] += ";"
    labels = ["LABEL"] + [f"   {n}='{lab}'" for n, *_rest, lab in spec] + [";"]
    return "\n".join(lines + labels) + "\n"


def layout(spec=SPEC) -> dict[str, LayoutField]:
    return parse_sas_layout(layout_text(spec))


def record_line(overrides: dict[str, str] | None = None, spec=SPEC) -> str:
    values = {**DEFAULTS, **(overrides or {})}
    out = []
    for name, width, _dec, char, _label in spec:
        text = values[name]
        assert len(text) <= width, name
        out.append(text.ljust(width) if char else text.rjust(width))
    return "".join(out)


def write_dat(path: Path, rows: list[dict[str, str]], *, eol: str = "\r\n") -> None:
    path.write_bytes("".join(record_line(r) + eol for r in rows).encode("ascii"))


def policy(*authorized: str) -> AccessPolicy:
    return AccessPolicy(ROLES, authorized=authorized)


def schema() -> Schema:
    return Schema.from_layout(layout())


# ----------------------------------------------------------- access control --
def test_default_deny_without_explicit_authorization() -> None:
    with pytest.raises(AccessDeniedError):
        policy().grant("DEV", "parse")
    with pytest.raises(AccessDeniedError):
        policy("DEV").grant("DEV2", "parse")


def test_authorized_development_source_receives_grant() -> None:
    grant = policy("DEV").grant("DEV", "parse")
    assert isinstance(grant, PanelAccessGrant)
    grant.require("DEV", "parse")


def test_holdout_can_never_be_authorized_or_granted() -> None:
    with pytest.raises(SealedHoldoutError):
        policy("HOLD")
    with pytest.raises(SealedHoldoutError):
        policy("DEV").grant("HOLD", "parse")
    with pytest.raises(SealedHoldoutError):
        policy("DEV").grant("HOLD", "extract")


def test_candidate_and_unknown_sources_denied() -> None:
    with pytest.raises(AccessDeniedError):
        policy("CAND")
    with pytest.raises(AccessDeniedError):
        policy("NOPE")
    with pytest.raises(AccessDeniedError):
        policy("DEV").grant("NOPE", "parse")


def test_grants_cannot_be_forged_or_misused() -> None:
    with pytest.raises(AccessDeniedError):
        PanelAccessGrant("HOLD", "parse")
    with pytest.raises(AccessDeniedError):
        PanelAccessGrant("HOLD", "parse", object())
    grant = policy("DEV", "DEV2").grant("DEV", "parse")
    with pytest.raises(AccessDeniedError):
        grant.require("DEV2", "parse")
    with pytest.raises(AccessDeniedError):
        grant.require("DEV", "extract")
    with pytest.raises(ValueError):
        policy("DEV").grant("DEV", "browse")


def test_missing_role_in_config_is_default_deny() -> None:
    cfg = {"sources": [{"source_id": "X"}]}
    with pytest.raises(AccessDeniedError):
        AccessPolicy.from_sources_config(cfg, authorized=["X"])


def test_read_records_requires_matching_parse_grant(tmp_path: Path) -> None:
    dat = tmp_path / "a.dat"
    write_dat(dat, [{}])
    with pytest.raises(TypeError):
        read_records(dat, schema(), source_id="DEV", grant=None)  # type: ignore[arg-type]
    wrong_source = policy("DEV", "DEV2").grant("DEV2", "parse")
    with pytest.raises(AccessDeniedError):
        read_records(dat, schema(), source_id="DEV", grant=wrong_source)
    wrong_purpose = policy("DEV").grant("DEV", "extract")
    with pytest.raises(AccessDeniedError):
        read_records(dat, schema(), source_id="DEV", grant=wrong_purpose)
    # a development grant is never valid for the holdout source id
    dev_grant = policy("DEV").grant("DEV", "parse")
    with pytest.raises(AccessDeniedError):
        read_records(dat, schema(), source_id="HOLD", grant=dev_grant)


def _source(
    sid: str, role: str, sub: str, payload: bytes
) -> tuple[dict[str, Any], bytes]:
    return (
        {
            "source_id": sid,
            "role": role,
            "dest_subdir": sub,
            "download_authorized": True,
            "panel": 26,
            "reference_years": [2021, 2022],
            "artifacts": [
                {
                    "artifact_id": f"{sub}dat",
                    "filename": f"{sub}dat.zip",
                    "role": "data",
                    "url": f"https://meps.ahrq.gov/mepsweb/data_files/pufs/{sub}/{sub}dat.zip",
                    "expected_sha256": hashlib.sha256(payload).hexdigest(),
                    "expected_size_bytes": len(payload),
                    "first_retrieved_at_utc": "2026-01-01T00:00:00Z",
                },
                {
                    "artifact_id": f"{sub}su",
                    "filename": f"{sub}su.txt",
                    "role": "programming_statements",
                    "url": f"https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/{sub}/{sub}su.txt",
                    "expected_sha256": hashlib.sha256(
                        layout_text().encode()
                    ).hexdigest(),
                    "expected_size_bytes": len(layout_text().encode()),
                    "first_retrieved_at_utc": "2026-01-01T00:00:00Z",
                },
            ],
        },
        payload,
    )


def _zip_bytes(path: Path, member: str, content: bytes) -> bytes:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(member, content)
    return path.read_bytes()


def test_extract_authorized_denies_holdout_before_touching_archive(
    tmp_path: Path,
) -> None:
    src, _ = _source("HOLD", "holdout", "h902", b"x")
    cfg = {"schema_version": acq.SCHEMA_VERSION, "sources": [src]}
    pol = AccessPolicy.from_sources_config(cfg)
    # archive does not even exist: denial must come first, and nothing is created
    with pytest.raises(SealedHoldoutError):
        acq.extract_authorized(cfg, pol, "HOLD", tmp_path / "raw", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_safe_extract_requires_grant(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _zip_bytes(archive, "a.dat", b"data")
    with pytest.raises(TypeError):
        acq.safe_extract(archive, tmp_path / "o")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        acq.safe_extract(archive, tmp_path / "o", grant=None)  # type: ignore[arg-type]


# ------------------------------------------------------------------ parsing --
def test_schema_requires_contiguous_documented_length() -> None:
    lay = layout()
    total = sum(f.width for f in lay.values())
    assert (
        Schema.from_layout(lay, documented_record_length=total).record_length == total
    )
    with pytest.raises(SchemaError):
        Schema.from_layout(lay, documented_record_length=total + 1)
    with pytest.raises(SchemaError):
        Schema.from_layout(lay, documented_variable_count=len(lay) + 1)
    gap = dict(lay)
    gap["PID"] = LayoutField("PID", 9, 3, 0, True, "")
    with pytest.raises(SchemaError):
        Schema.from_layout(gap)


@pytest.mark.parametrize(
    ("text", "decimals", "value", "written"),
    [
        ("   12", 0, "12", "12"),
        ("-1", 0, "-1", "-1"),
        ("1.50", 2, "1.50", "1.50"),
        ("150", 2, "1.50", "150"),  # implied decimals (SAS w.d semantics)
        ("-9", 2, "-0.09", "-9"),
    ],
)
def test_numeric_semantics(text: str, decimals: int, value: str, written: str) -> None:
    nv = parse_numeric(text, decimals)
    assert nv.value == Decimal(value)
    assert nv.as_written == Decimal(written)


@pytest.mark.parametrize(
    "text", ["", "   ", "1e5", "0x10", "1,000", "--1", "1 2", "NaN", "+3", "."]
)
def test_numeric_rejects_undocumented_forms(text: str) -> None:
    with pytest.raises(FieldParseError):
        parse_numeric(text, 0)


def test_identifiers_are_text_and_keep_leading_zeros(tmp_path: Path) -> None:
    dat = tmp_path / "a.dat"
    write_dat(dat, [{"PID": "001", "DUPERSID": "2600001001"}])
    stream = read_records(
        dat, schema(), source_id="DEV", grant=policy("DEV").grant("DEV", "parse")
    )
    rec = next(iter(stream))
    assert rec.identifier("PID") == "001"
    assert rec.identifier("DUPERSID") == "2600001001"


def test_record_is_redacted_in_repr_and_str() -> None:
    rec = Record(record_line(), schema())
    assert "2600001" not in repr(rec) and "2600001" not in str(rec)
    assert "redacted" in repr(rec)


@pytest.mark.parametrize("eol", ["\r\n", "\n"])
def test_both_line_endings_are_classified(tmp_path: Path, eol: str) -> None:
    dat = tmp_path / "a.dat"
    write_dat(dat, [{}, {"DUID": "2600002", "DUPERSID": "2600002101"}], eol=eol)
    stream = read_records(
        dat,
        schema(),
        source_id="DEV",
        grant=policy("DEV").grant("DEV", "parse"),
        strict=False,
    )
    assert sum(1 for _ in stream) == 2
    key = "crlf_terminated" if eol == "\r\n" else "lf_terminated"
    assert stream.stats.to_json()[key] == 2


def test_malformed_lines_are_counted_and_strict_mode_raises(tmp_path: Path) -> None:
    dat = tmp_path / "a.dat"
    good = record_line()
    dat.write_bytes(
        (
            good + "\r\n" + good[:-1] + "\r\n" + good + "X\r\n" + "\r\n" + good + "\r\n"
        ).encode("ascii")
    )
    grant = policy("DEV").grant("DEV", "parse")
    stream = read_records(dat, schema(), source_id="DEV", grant=grant, strict=False)
    assert sum(1 for _ in stream) == 2
    stats = stream.stats.to_json()
    assert stats["wrong_length_short"] == 1
    assert stats["wrong_length_long"] == 1
    assert stats["blank_lines"] == 1
    assert stats["malformed"] == 3
    with pytest.raises(RecordFormatError):
        list(read_records(dat, schema(), source_id="DEV", grant=grant, strict=True))


def test_non_ascii_and_symlink_are_rejected(tmp_path: Path) -> None:
    dat = tmp_path / "a.dat"
    raw = record_line().encode("ascii")
    dat.write_bytes(raw[:5] + "é".encode() + raw[6:] + b"\r\n")
    grant = policy("DEV").grant("DEV", "parse")
    stream = read_records(dat, schema(), source_id="DEV", grant=grant, strict=False)
    assert sum(1 for _ in stream) == 0 and stream.stats.non_ascii == 1
    link = tmp_path / "link.dat"
    link.symlink_to(dat)
    with pytest.raises(IngestError):
        read_records(link, schema(), source_id="DEV", grant=grant)


def test_field_scan_reports_names_only() -> None:
    rec = Record(record_line({"AGEY1X": "x1"}), schema())
    problems = rec.scan()
    assert problems == ["AGEY1X:not_numeric"]


# ---------------------------------------------------- eligibility / households --
def test_classify_longwt_never_treats_reserved_as_weight() -> None:
    assert elig.classify_longwt(Decimal("0.01")) is True
    assert elig.classify_longwt(Decimal("0")) is False
    for code in (-1, -7, -8, -9, -15):
        assert elig.classify_longwt(Decimal(code)) is None
    with pytest.raises(TypeError):
        elig.classify_longwt(1.5)  # type: ignore[arg-type]


def test_every_rule_documents_its_future_dependencies() -> None:
    assert elig.RULES
    for spec in elig.RULES.values():
        assert spec.future_dependencies, spec.rule_id
    flags = elig.CohortFlags(
        yearind=1, all5rds=1, died=0, entrsrvy=0, longwt_positive=True
    )
    result = elig.evaluate_rules(flags)
    assert (
        result["R0_all_records"]
        and result["R2_both_years"]
        and result["R3_both_years_positive_weight"]
    )
    unknown = elig.CohortFlags(None, None, None, None, None)
    assert not elig.evaluate_rules(unknown)["R2_both_years"]
    assert not elig.evaluate_rules(unknown)["R1_positive_longwt"]


def test_household_key_and_folds_are_outcome_independent_and_stable() -> None:
    assert hh.household_key(26, "2600001") == "P26:2600001"
    for bad in ("260001", "26000010", "2600O01", 2600001):
        with pytest.raises(ValueError):
            hh.household_key(26, bad)  # type: ignore[arg-type]
    keys = [hh.household_key(26, f"26{n:05d}") for n in range(400)]
    folds = hh.assign_folds(keys, seed=7, n_folds=5)
    assert folds == hh.assign_folds(reversed(keys), seed=7, n_folds=5)
    assert set(folds.values()) == {0, 1, 2, 3, 4}
    assert folds != hh.assign_folds(keys, seed=8, n_folds=5)
    # panels cannot collide even for the same DUID digits
    assert hh.household_key(26, "2600001") != hh.household_key(27, "2600001")
    with pytest.raises(ValueError):
        hh.assign_fold("not-a-key", seed=1, n_folds=5)


# ------------------------------------------------------ structural diagnostics --
def _totals(**over: int) -> dict[str, str]:
    """All expenditure fields zero except the given ones."""
    return {k: str(v) for k, v in over.items()}


def _collect(tmp_path: Path, rows: list[dict[str, str]], reserved=None) -> st.PanelRun:
    dat = tmp_path / "panel.dat"
    write_dat(dat, rows)
    sch = schema()
    return st.collect_panel(
        source_id="DEV",
        path=dat,
        schema=sch,
        reserved_codes=reserved or {},
        panel=26,
        years=(2021, 2022),
        registry_names=["AGEY1X"],
        grant=policy("DEV").grant("DEV", "parse"),
        doc_text="The file contains records for 4 persons.",
        expected_persons=None,
    )


ROWS = [
    {},  # discrepancy-free all-zero person
    {  # identity violated by exactly 2 (total 100, parts 98)
        "DUID": "2600002",
        "DUPERSID": "2600002101",
        **_totals(TOTEXPY2=100, TOTSLFY2=40, TOTMCRY2=58),
    },
    {  # reserved codes everywhere in year 2 (not in scope)
        "DUID": "2600002",
        "PID": "102",
        "DUPERSID": "2600002102",
        "YEARIND": "3",
        "ALL5RDS": "0",
        **_totals(**{n: -1 for n in EXP if n.endswith("Y2")}),
        "LONGWT": "-1.00",
    },
    {  # zero longitudinal weight, undocumented negative in AGEY1X
        "DUID": "2600003",
        "DUPERSID": "2600003101",
        "LONGWT": "0.00",
        "AGEY1X": "-5",
    },
]


def test_structural_pass_counts_without_statistics(tmp_path: Path) -> None:
    reserved = dict.fromkeys(EXP, (-15, -9, -8, -7, -1))
    run = _collect(tmp_path, ROWS, reserved)
    rep = run.report
    assert rep["records"]["physical_records"] == 4
    assert rep["records"]["matches_documentation"] is True
    assert rep["identifiers"]["dupersid_unique"] is True
    assert rep["identifiers"]["duid_pid_pairs_duplicated"] == 0
    assert rep["identifiers"]["problems"] == {}
    assert rep["households"]["households"] == 3
    assert rep["households"]["size_distribution"] == {"1": 2, "2": 1}
    ident = rep["accounting_identities"]["TOTEXP_equals_sum_of_ten_sources_Y2"]
    assert ident["discrepant_records"] == 1
    assert ident["discrepant_abs_gt_1_dollar"] == 1
    assert ident["max_abs_discrepancy_dollars"] == "2"
    assert ident["skipped_all_reserved"] == 1  # the all-reserved person
    assert ident["checked"] == 3
    y1 = rep["accounting_identities"]["TOTEXP_equals_sum_of_ten_sources_Y1"]
    assert y1["discrepant_records"] == 0 and y1["max_abs_discrepancy_dollars"] == "0"
    assert rep["expenditure_fields"]["TOTEXPY2"]["reserved_code_counts"] == {"-1": 1}
    assert rep["expenditure_fields"]["TOTEXPY2"]["applicable"] == 3
    assert (
        rep["variable_reserved_code_counts"]["AGEY1X"]["undocumented_negative_values"]
        == 1
    )
    classes = rep["longwt_class_by_yearind_and_all5rds"]
    assert classes["1|ALL5RDS=1"] == {
        "positive": 2,
        "zero": 1,
        "reserved_or_negative": 0,
        "unparseable": 0,
    }
    assert classes["3|ALL5RDS=0"]["reserved_or_negative"] == 1
    assert rep["eligibility_rule_counts"]["R3_both_years_positive_weight"] == 2
    assert rep["weight_population_totals_millions"]["positive_longwt"] == "0.000"


def test_report_has_no_forbidden_statistic_fields_or_identifiers(
    tmp_path: Path,
) -> None:
    run = _collect(tmp_path, ROWS)
    text = json.dumps(run.report, sort_keys=True)
    forbidden = (
        "mean",
        "median",
        "quantile",
        "percentile",
        "variance",
        "std",
        "correlation",
        "skew",
        "kurtosis",
        "histogram",
        "prevalence",
        "concentration",
        "rmse",
        "zero_expenditure",
    )
    keys: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                keys.add(str(k).lower())
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(run.report)
    for key in keys:
        assert not any(word in key for word in forbidden), key
    id_pool = set(run.collector.dupersids) | set(run.collector.household_rows)
    assert id_pool
    assert sr.privacy_scan(text, [id_pool]) == 0
    assert sr.privacy_scan("saw 2600001101 in a log", [id_pool]) == 1  # detector works


def test_collector_retains_no_per_person_expenditure_values(tmp_path: Path) -> None:
    run = _collect(tmp_path, ROWS)
    banned = ("amount", "expend", "totexp", "outcome")
    for name in st.PanelCollector.__dataclass_fields__:
        assert not any(word in name.lower() for word in banned), name
    # in-memory per-person state is limited to identifiers and design labels
    assert len(run.collector.design) == 4
    assert all(len(row) == 5 for row in run.collector.design)


def test_parse_digest_is_deterministic_and_value_sensitive(tmp_path: Path) -> None:
    dat = tmp_path / "p.dat"
    write_dat(dat, ROWS)
    grant = policy("DEV").grant("DEV", "parse")
    names = ["DUPERSID", "LONGWT", "AGEY1X", *EXP]
    one = st.parse_digest(
        source_id="DEV", path=dat, schema=schema(), names=names, grant=grant
    )
    two = st.parse_digest(
        source_id="DEV", path=dat, schema=schema(), names=names, grant=grant
    )
    assert one == two
    changed = [dict(r) for r in ROWS]
    changed[0]["AGEY1X"] = "41"
    write_dat(dat, changed)
    three = st.parse_digest(
        source_id="DEV", path=dat, schema=schema(), names=names, grant=grant
    )
    assert three != one


def test_cross_panel_structure_counts_overlaps(tmp_path: Path) -> None:
    a = _collect(tmp_path, ROWS)
    other = tmp_path / "b"
    other.mkdir()
    b = _collect(
        other,
        [ROWS[0], {"DUID": "2600009", "DUPERSID": "2600009101", "VARSTR": "2002"}],
    )
    cross = st.cross_panel_structure({"A": a, "B": b})
    assert cross["duid_values_in_both_panels"] == 1
    assert cross["dupersid_values_in_both_panels"] == 1
    assert cross["strata_shared_by_both_panels"] == 1
    assert cross["strata_only_in_second_panel"] == 1


def test_layout_checks() -> None:
    lay = layout()
    assert st.year_label_check(lay, (2021, 2022))["mismatched"] >= 0
    other = layout(
        [
            (n, w + (1 if n == "AGEY1X" else 0), d, c, label)
            for n, w, d, c, label in SPEC
        ]
    )
    har = st.layout_harmonization(
        {"A": lay, "B": other}, ["AGEY1X", "PID", "MISSING"], {"A": {}, "B": {}}
    )
    assert har["width_differs"] == ["AGEY1X"]
    assert har["missing_in_some_panel"] == ["MISSING"]


def test_documented_expectations_parse_only_documentation_text() -> None:
    text = (
        "The file contains records for 6,741 persons. "
        "weighted population estimate of 300.5 million\n"
        "YEARIND=1\n 6,579\n"
    )
    exp = st.documented_expectations(text)
    assert exp["persons"] == 6741 and exp["weighted_all5rds_millions"] == 300.5
    assert exp["table2_flag_equals_1"] == {"YEARIND": 6579}


# ------------------------------------------------------------- price index --
INDEX = {
    2021: Decimal("107.573"),
    2022: Decimal("110.256"),
    2023: Decimal("113.121"),
    2024: Decimal("116.049"),
}


def test_monetary_conversion_uses_each_variables_own_year() -> None:
    y1 = pix.convert_monetary_variable(
        Decimal(1000),
        units="nominal US dollars of the first year",
        period="Y1",
        panel_years=(2021, 2022),
        index=INDEX,
    )
    y2 = pix.convert_monetary_variable(
        Decimal(1000),
        units="nominal US dollars of the second year",
        period="Y2",
        panel_years=(2021, 2022),
        index=INDEX,
    )
    assert y1 == Decimal(1000) * INDEX[2024] / INDEX[2021]
    assert y2 == Decimal(1000) * INDEX[2024] / INDEX[2022]
    assert y1 > y2 > Decimal(1000)


def test_nonmonetary_and_reserved_values_are_never_converted() -> None:
    for units in ("count of events", "probability", "survey weight"):
        with pytest.raises(pix.PriceIndexError):
            pix.convert_monetary_variable(
                Decimal(3),
                units=units,
                period="Y1",
                panel_years=(2021, 2022),
                index=INDEX,
            )
    with pytest.raises(pix.PriceIndexError):
        pix.convert_monetary_variable(
            Decimal(-1),
            units="nominal US dollars",
            period="Y1",
            panel_years=(2021, 2022),
            index=INDEX,
        )
    with pytest.raises(pix.PriceIndexError):
        pix.monetary_reference_year("R3", (2021, 2022))


def test_threshold_round_trip_and_identity_in_reference_year() -> None:
    for year in INDEX:
        nominal = pix.convert_threshold_to_nominal(
            Decimal(50000), reference_year=year, index=INDEX
        )
        back = pix.convert_monetary_variable(
            nominal,
            units="nominal US dollars",
            period="Y1",
            panel_years=(year, year + 1),
            index={**INDEX, year + 1: INDEX[2024]},
        )
        assert abs(back - 50000) < Decimal("1e-9")
    assert (
        pix.convert_threshold_to_nominal(
            Decimal(25000), reference_year=2024, index=INDEX
        )
        == 25000
    )


def test_committed_price_index_matches_loader_and_is_complete() -> None:
    cfg = json.loads((ROOT / "configs" / "price_index.json").read_text())
    index = pix.load_index(cfg)
    assert set(pix.REQUIRED_YEARS) <= set(index)
    assert cfg["series"]["bea_series_code"] == "DHLTRG"
    assert cfg["base_year_for_constant_dollars"] == 2024
    assert index[2017] == Decimal("100.000")


def test_series_register_and_annual_extraction() -> None:
    register = "%SeriesCode,SeriesLabel,MetricName,CalculationType,Units,TableIdRowNo\n"
    with pytest.raises(pix.PriceIndexError):
        pix.verify_series_register(register)
    data = (
        "%SeriesCode,Period,Value\nDHLTRG,2021,107.573\nDHLTRG,2021Q1,1\nOTHER,2021,9\n"
    )
    with pytest.raises(pix.PriceIndexError):
        pix.extract_annual_series(data, "DHLTRG", [2021, 2022])  # 2022 missing
    assert pix.extract_annual_series(data, "DHLTRG", [2021]) == {
        2021: Decimal("107.573")
    }


# -------------------------------------------------------------- repo config --
def test_data_sources_roles_and_policy() -> None:
    cfg = json.loads((ROOT / "configs" / "data_sources.json").read_text())
    roles = {s["source_id"]: s["role"] for s in cfg["sources"]}
    assert roles == {
        "HC-244": "development",
        "HC-252": "development",
        "HC-257": "holdout",
        "HC-225": "candidate_not_approved",
        "HC-234": "candidate_not_approved",
        "HC-036": "candidate_not_approved",
    }
    acq.validate_sources_config(cfg)
    pol = AccessPolicy.from_sources_config(cfg, authorized=["HC-244", "HC-252"])
    with pytest.raises(SealedHoldoutError):
        AccessPolicy.from_sources_config(cfg, authorized=["HC-257"])
    with pytest.raises(AccessDeniedError):
        pol.grant("HC-225", "parse")
    for sid in ("HC-225", "HC-234", "HC-036"):
        src = next(s for s in cfg["sources"] if s["source_id"] == sid)
        assert src["download_authorized"] is False


# ---------------------------------------------------- end-to-end orchestration --
def _build_tree(tmp_path: Path):
    configs = tmp_path / "configs"
    raw = tmp_path / "data" / "raw" / "meps"
    processed = tmp_path / "data" / "processed" / "meps_dev"
    configs.mkdir()
    dev_dir, hold_dir = raw / "h901", raw / "h902"
    dev_dir.mkdir(parents=True)
    hold_dir.mkdir(parents=True)
    dat = tmp_path / "h901.dat"
    write_dat(dat, ROWS)
    dev_zip = dev_dir / "h901dat.zip"
    with zipfile.ZipFile(dev_zip, "w") as zf:
        zf.write(dat, "h901.dat")
    dev_payload = dev_zip.read_bytes()
    hold_payload = _zip_bytes(hold_dir / "h902dat.zip", "h902.dat", b"SEALED-SENTINEL")
    for sub in ("h901", "h902"):
        (raw / sub / f"{sub}su.txt").write_text(layout_text(), encoding="utf-8")
        docs = raw / "docs" / sub
        docs.mkdir(parents=True)
        (docs / f"{sub}su.txt").write_text(layout_text(), encoding="utf-8")
        (docs / f"{sub}doc.txt").write_text(
            "The file contains records for 4 persons.", encoding="utf-8"
        )
    dev, _ = _source("DEV", "development", "h901", dev_payload)
    hold, _ = _source("HOLD", "holdout", "h902", hold_payload)
    cfg = {"schema_version": acq.SCHEMA_VERSION, "sources": [dev, hold]}
    (configs / "data_sources.json").write_text(json.dumps(cfg))
    manifest = {
        "artifacts": [
            {
                "source_id": "DEV",
                "filename": "h901dat.zip",
                "archive_members": [
                    {
                        "name": "h901.dat",
                        "size_bytes": dat.stat().st_size,
                        "crc32": f"{acq._crc32_of_file(dat):08x}",
                    }
                ],
            }
        ]
    }
    (configs / "data_manifest.json").write_text(json.dumps(manifest))
    total = sum(f.width for f in layout().values())
    registry = {
        "panels": {
            sid: {
                "documented_record_length": total,
                "documented_variable_count": len(SPEC),
                "years": [2021, 2022],
            }
            for sid in ("DEV", "HOLD")
        },
        "variables": [
            {"harmonized_name": "AGEY1X", "availability": {"DEV": True, "HOLD": True}},
        ],
    }
    (configs / "variable_registry.json").write_text(json.dumps(registry))
    return configs, raw, processed, hold_payload


def _run(tmp_path: Path, authorize: list[str]):
    configs, raw, processed, _ = _build_tree(tmp_path)
    return sr.run(
        config_path=configs / "data_sources.json",
        registry_path=configs / "variable_registry.json",
        raw_root=raw,
        processed_root=processed,
        authorize=authorize,
        out_json=tmp_path / "reports" / "s.json",
        out_md=tmp_path / "reports" / "s.md",
        docs_checksums_out=configs / "docs.json",
        clock=lambda: "2026-01-01T00:00:00Z",
    )


def test_end_to_end_runner_on_synthetic_tree(tmp_path: Path) -> None:
    report = _run(tmp_path, ["DEV"])
    assert report["panels"]["DEV"]["records"]["physical_records"] == 4
    assert report["determinism"]["DEV"]["pass_1_equals_pass_2"] is True
    assert report["extraction"]["DEV"]["extracted_size_matches_manifest"] is True
    assert report["extraction"]["DEV"]["extracted_crc32_matches_manifest"] is True
    seal = report["holdout_seal"]["HOLD"]
    assert (
        seal["extracted_data_like_files"] == [] and seal["extracted_directories"] == []
    )
    assert seal["records_parsed"] == 0
    assert all(v.startswith("denied") for v in seal["access_probes"].values())
    assert not (tmp_path / "data" / "processed" / "meps_dev" / "h902").exists()
    md = (tmp_path / "reports" / "s.md").read_text()
    assert "aggregate" in md and "2600001" not in md
    assert report["privacy_scan"]["identifier_values_found_in_report"] == 0


def test_runner_denies_holdout_and_empty_authorization(tmp_path: Path) -> None:
    with pytest.raises(SealedHoldoutError):
        _run(tmp_path, ["HOLD"])
    assert not (tmp_path / "data" / "processed").exists()
    other = tmp_path / "second"
    other.mkdir()
    with pytest.raises(sr.VerificationAbortError):
        _run(other, [])


def test_runner_stops_before_extraction_on_checksum_mismatch(tmp_path: Path) -> None:
    configs, raw, processed, _ = _build_tree(tmp_path)
    with (raw / "h901" / "h901dat.zip").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(sr.VerificationAbortError):
        sr.run(
            config_path=configs / "data_sources.json",
            registry_path=configs / "variable_registry.json",
            raw_root=raw,
            processed_root=processed,
            authorize=["DEV"],
            out_json=tmp_path / "o.json",
            out_md=tmp_path / "o.md",
            docs_checksums_out=None,
        )
    assert not processed.exists()


def test_holdout_archive_bytes_are_untouched_by_a_run(tmp_path: Path) -> None:
    configs, raw, processed, payload = _build_tree(tmp_path)
    archive = raw / "h902" / "h902dat.zip"
    before = (archive.stat().st_mtime_ns, archive.read_bytes())
    sr.run(
        config_path=configs / "data_sources.json",
        registry_path=configs / "variable_registry.json",
        raw_root=raw,
        processed_root=processed,
        authorize=["DEV"],
        out_json=tmp_path / "o.json",
        out_md=tmp_path / "o.md",
        docs_checksums_out=None,
    )
    assert (archive.stat().st_mtime_ns, archive.read_bytes()) == before
    assert hashlib.sha256(before[1]).digest() == hashlib.sha256(payload).digest()


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    configs, raw, processed, _ = _build_tree(tmp_path)
    common = [
        "--config",
        str(configs / "data_sources.json"),
        "--registry",
        str(configs / "variable_registry.json"),
        "--raw-root",
        str(raw),
        "--processed-root",
        str(processed),
        "--out-json",
        str(tmp_path / "o.json"),
        "--out-md",
        str(tmp_path / "o.md"),
        "--docs-checksums-out",
        str(configs / "d.json"),
    ]
    assert sr.main([*common, "--authorize", "HOLD"]) == 2
    assert sr.main(common) == 1
    assert sr.main([*common, "--authorize", "DEV"]) == 0
    capsys.readouterr()


# ------------------------------------------------- registry timing policy --
def test_condition_flags_with_unresolved_timing_are_not_in_primary() -> None:
    registry = json.loads((ROOT / "configs" / "variable_registry.json").read_text())
    by_name = {v["harmonized_name"]: v for v in registry["variables"]}
    unresolved = [
        n
        for n, v in by_name.items()
        if v["forecast_origin_status"] == "timing_unresolved"
    ]
    assert len(unresolved) == 14
    primary = set(admitted_names(registry, "primary"))
    sens = set(admitted_names(registry, "condition_flag_sensitivity"))
    assert not primary & set(unresolved)
    assert set(unresolved) == sens
    assert not sens & set(admitted_names(registry, "demographic_sensitivity"))
    for name in unresolved:
        assert by_name[name]["admission"] == "sensitivity_only"
        assert by_name[name]["retrospective_update_risk"] == "unresolved"


def test_primary_policy_members_have_declared_timing() -> None:
    registry = json.loads((ROOT / "configs" / "variable_registry.json").read_text())
    by_name = {v["harmonized_name"]: v for v in registry["variables"]}
    for name in admitted_names(registry, "primary"):
        entry = by_name[name]
        assert entry["forecast_origin_status"] in {
            "available_at_round_1_or_2_origin_candidate",
            "retrospective_first_year_measure",
        }
        assert entry["information_timing"] != "not_a_predictor_input"


def test_registry_validator_rejects_unresolved_timing_in_primary() -> None:
    entry = {
        "harmonized_name": "XDXY1",
        "source_names": {"HC-1": "XDXY1"},
        "availability": {"HC-1": True},
        "definition": "synthetic condition flag",
        "type": "categorical",
        "units": "coded category",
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
        "information_timing": "first_year_condition_flag_timing_unresolved",
        "forecast_origin_status": "timing_unresolved",
        "retrospective_update_risk": "unresolved",
    }
    registry = {
        "schema_version": 1,
        "status": "proposed_not_frozen",
        "default_admission": "exclude",
        "unlisted_variables_policy": "exclude",
        "panels": {"HC-1": {}},
        "exclusion_rules": [{"rule_id": "Y2", "pattern": r"Y2$"}],
        "variables": [entry],
    }
    with pytest.raises(RegistryError, match="timing-unresolved"):
        validate_registry(registry)


def test_reserved_codes_exclude_value_range_labels() -> None:
    text = (
        "VALUE FAMINCYA\n  -1 = 'INAPPLICABLE'\n  -300 = '-$300 - -$300'\n"
        "  -15 = 'CANNOT BE COMPUTED'\n;\n"
        "FORMAT\n  FAMINCY1 FAMINCYA.\n;\n"
    )
    assert parse_reserved_codes(text)["FAMINCY1"] == (-15, -1)


# ------------------------------------------------ proposed specification --
def _spec() -> dict:
    return json.loads(
        (ROOT / "configs" / "research_specification_proposed.json").read_text()
    )


def test_specification_is_proposed_not_frozen_and_digest_verifies() -> None:
    from healthcare_cost.data.specification import canonical_digest

    spec = _spec()
    assert spec["status"] == "PROPOSED"
    assert spec["frozen"] is False
    assert spec["freeze_tag"] is None
    assert spec["fully_specified"] is False
    assert spec["integrity"]["is_freeze_digest"] is False
    assert spec["integrity"]["spec_digest_sha256"] == canonical_digest(spec)
    # Phase 2C preserves the original proposed specification byte-for-byte: it is
    # a historical record and is no longer regenerated from the (since amended)
    # registry, so its digest is pinned instead.
    assert (
        spec["integrity"]["spec_digest_sha256"]
        == "a45f36c4fdc4dbf85a71f651a188b1c8669f4ae67daf7e152f60903caa9536e4"
    )


def test_specification_language_and_holdout_governance() -> None:
    spec = _spec()
    label = spec["design"]["holdout_label"]
    assert "later-cohort retrospective holdout" in label
    assert "shared calendar-year exposure" in label
    text = json.dumps(spec).lower()
    assert "strictly prospective evaluation" in spec["design"]["claims_not_made"]
    assert spec["design"]["p26_to_p27_comparison"]["is_external_validation"] is False
    assert spec["governance"]["holdout"]["state"] == "sealed"
    assert spec["governance"]["holdout"]["extraction_authorized"] is False
    assert spec["governance"]["no_freeze_tag_created"] is True
    assert set(spec["design"]["not_downloaded_and_not_authorized"]) == {
        "HC-225",
        "HC-234",
        "HC-036",
    }
    assert "prospective evaluation" not in text.replace("strictly prospective", "")


def test_specification_hypotheses_follow_the_requested_design() -> None:
    hyp = _spec()["hypotheses"]
    assert hyp["confirmatory_family"] == ["H1", "H2", "H3", "H4"]
    assert hyp["multiplicity"]["method"] == "Holm"
    assert hyp["multiplicity"]["family_wise_alpha"] == 0.05
    assert hyp["direction"].startswith("one-sided")
    assert hyp["primary_metric_H1_H3"] == "RMSE"
    assert "top 5%" in hyp["H4"]["metric"]
    assert hyp["H4"]["descriptive_only"] == ["top 1%", "top 10%"]
    assert hyp["H5"].startswith("descriptive")
    assert (
        "household"
        in hyp["inference_for_paired_comparisons"]["proposed_primary"]["unit"]
    )


def test_specification_matches_committed_artifacts() -> None:
    spec = _spec()
    sources = json.loads((ROOT / "configs" / "data_sources.json").read_text())
    for src in sources["sources"]:
        if src["source_id"] in spec["design"]["datasets"]:
            data = next(a for a in src["artifacts"] if a["role"] == "data")
            entry = spec["design"]["datasets"][src["source_id"]]
            assert entry["archive_sha256"] == data["expected_sha256"]
            assert entry["role"] == src["role"]
    report = json.loads((ROOT / "reports" / "structural_verification.json").read_text())
    for sid, entry in spec["eligibility"]["observed_structural_counts"].items():
        assert entry["rule_counts"] == report["panels"][sid]["eligibility_rule_counts"]
        assert entry["cohort_reconciliation_matches_documentation"] is True
    primary = set(spec["predictors"]["policies"]["primary"])
    sens = set(spec["predictors"]["policies"]["condition_flag_sensitivity"])
    assert not primary & sens
    assert not primary & set(spec["predictors"]["audit_variables_never_inputs"])
    block = set(spec["predictors"]["prior_spend_and_utilization_block_for_H1"])
    assert block <= primary
    assert "TOTEXPY1" in block


def test_specification_constant_dollar_attachments_are_consistent() -> None:
    mon = _spec()["monetary_units"]
    assert mon["attachments_constant_2024"] == [25000, 50000, 100000]
    for amount, by_year in mon["attachments_nominal_equivalents"].items():
        assert Decimal(by_year["2024"]) == Decimal(amount)
        values = [Decimal(by_year[y]) for y in sorted(by_year)]
        assert values == sorted(values)  # inflation: nominal equivalent rises
    assert mon["future_inflation_as_feature"] is False


# --------------------------------------------- structural report on disk --
def test_committed_structural_report_is_aggregate_only() -> None:
    path = ROOT / "reports" / "structural_verification.json"
    text = path.read_text()
    report = json.loads(text)
    assert report["scope"]["person_level_content_in_report"] is False
    assert report["privacy_scan"]["identifier_values_found_in_report"] == 0
    assert report["holdout_seal"]["HC-257"]["records_parsed"] == 0
    assert report["holdout_seal"]["HC-257"]["extracted_data_like_files"] == []
    assert report["preflight_checksums"]["all_match"] is True
    assert "/Users/" not in text
    forbidden = (
        "mean",
        "median",
        "quantile",
        "percentile",
        "variance",
        "correlation",
        "histogram",
        "prevalence",
    )

    def keys(node: Any) -> set[str]:
        if isinstance(node, dict):
            out = {str(k).lower() for k in node}
            for v in node.values():
                out |= keys(v)
            return out
        if isinstance(node, list):
            return set().union(*(keys(v) for v in node)) if node else set()
        return set()

    for key in keys(report):
        assert not any(word in key for word in forbidden), key
    for panel in report["panels"].values():
        assert panel["records"]["matches_documentation"] is True
        assert panel["file_format"]["malformed"] == 0
        assert panel["field_scan"]["problems"] == {}
