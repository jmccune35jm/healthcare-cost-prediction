"""Deterministic development-only ingestion and harmonization (Phase 3).

This module turns the fixed-width records of the two *development* panels
(HC-244 and HC-252) into in-memory aligned tables for exploratory analysis.  It is
deliberately **not** a holdout pipeline: ``DEV_SOURCES`` is a closed set, a request
for any other source (HC-257 in particular) is refused before an access grant is
requested, and the access policy independently denies the sealed holdout.

Separation
----------
* ``ids``      household index only (the encrypted identifier text is discarded;
               no person identifier is kept at all)
* ``design``   stratum, PSU and longitudinal weight (never features)
* ``flags``    cohort-definition fields and applicability indicators
* ``features`` registry-admitted predictors only, by harmonized name
* ``audit``    fairness-audit variables, **never** part of a feature matrix
* ``outcomes`` first-year and second-year totals used for descriptive analysis

Reserved-code convention (documented project convention, applied to codes that
the panel's *own* SAS layout documents for that variable; nothing else is recoded):

* ``-1`` and ``-2``: structural / inapplicable (not in universe, skipped)
* ``-7``, ``-8``, ``-9``, ``-15``: ordinary item missing (refused, don't know,
  not ascertained, cannot be computed)
* a negative value that the layout does **not** document as reserved for that
  variable is a legitimate value (e.g. a negative family income when only ``-1`` is
  documented) and is kept; it is counted as ``undocumented_negative``
* an unparseable field has code ``-99`` (``PARSE_FAILURE``)

Monetary variables are converted to constant 2024 dollars with the variable's own
reference calendar year (``amount x I_2024 / I_year``); the nominal value is kept
alongside for the nominal sensitivity.  Counts, scores, categories and weights are
never price-adjusted.  There is no learned preprocessing: nothing here is fitted.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.data import cohorts, cohorts_amendment, price_index
from healthcare_cost.data.access import AccessPolicy
from healthcare_cost.data.eligibility import CohortFlags, classify_longwt
from healthcare_cost.data.ingest import FieldParseError, Record, Schema, read_records
from healthcare_cost.data.layout import parse_reserved_codes, parse_sas_layout
from healthcare_cost.data.registry import admitted_names, feature_set

DEV_SOURCES: Final = ("HC-244", "HC-252")
HOLDOUT_SOURCE: Final = "HC-257"

STRUCTURAL_CODES: Final = frozenset({-1, -2})
ITEM_MISSING_CODES: Final = frozenset({-7, -8, -9, -15})
PARSE_FAILURE: Final = -99
CONSTANT_DOLLAR_YEAR: Final = price_index.REFERENCE_YEAR

FEATURE_POLICIES: Final = (
    "primary",
    "no_prior_year_expenditure",
    "demographic_ablation",
    "demographic_sensitivity",
    "condition_flag_sensitivity",
)
AUDIT_POLICY: Final = "fairness_audit"

COHORT_COLUMNS: Final = (
    cohorts_amendment.COHORT_A,
    cohorts_amendment.COHORT_BC_PRIMARY,
    cohorts_amendment.COHORT_BC_R7_SENSITIVITY,
    cohorts_amendment.COHORT_A_NOT_BC_PRIMARY,
    *(f"secondary_payer|{b}" for b in cohorts_amendment.BASES),
)

STRUCTURE_FIELDS: Final = (
    "YEARIND",
    "ALL5RDS",
    "DIED",
    "ENTRSRVY",
    "LONGWT",
    "VARSTR",
    "VARPSU",
    "DUID",
)


class DevPipelineError(ValueError):
    """The development pipeline refused a request."""


def code_kind(code: int) -> str:
    """Classify a stored code: ``valid``, ``structural``, ``item_missing``, ..."""
    if code == 0:
        return "valid"
    if code in STRUCTURAL_CODES:
        return "structural"
    if code in ITEM_MISSING_CODES:
        return "item_missing"
    if code == PARSE_FAILURE:
        return "parse_failure"
    return "other"


@dataclass
class PanelFrame:
    """Aligned in-memory tables for one development panel (never written to git)."""

    source_id: str
    panel: int
    years: tuple[int, int]
    ids: pd.DataFrame
    design: pd.DataFrame
    flags: pd.DataFrame
    cohorts: pd.DataFrame
    outcomes: pd.DataFrame
    features: pd.DataFrame
    codes: pd.DataFrame
    nominal: pd.DataFrame
    audit: pd.DataFrame
    audit_codes: pd.DataFrame
    units: dict[str, str] = field(default_factory=dict)
    undocumented_negative: dict[str, int] = field(default_factory=dict)
    absent_variables: tuple[str, ...] = ()

    @property
    def n_records(self) -> int:
        return len(self.design)

    def mask(self, cohort: str) -> np.ndarray:
        return self.cohorts[cohort].to_numpy(dtype=bool)


# ----------------------------------------------------------------------- selection
def _variable_index(registry: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {v["harmonized_name"]: v for v in registry["variables"]}


def ingested_feature_names(registry: Mapping[str, Any]) -> tuple[str, ...]:
    """Every registry predictor that belongs to at least one policy (sorted)."""
    names: set[str] = set()
    for policy in ("primary", "demographic_sensitivity", "condition_flag_sensitivity"):
        names |= set(admitted_names(registry, policy))
    return tuple(sorted(names))


def ingested_audit_names(registry: Mapping[str, Any]) -> tuple[str, ...]:
    return admitted_names(registry, AUDIT_POLICY)


def feature_matrix(
    panel: PanelFrame,
    registry: Mapping[str, Any],
    policy: str,
    *,
    nominal: bool = False,
) -> pd.DataFrame:
    """The model-input columns of a feature policy, and nothing else.

    ``fairness_audit`` is refused (audit variables are never inputs).  Returned
    columns are exactly the registry's feature set for the policy, in sorted order.
    """
    if policy == AUDIT_POLICY:
        raise DevPipelineError("fairness-audit variables are never feature inputs")
    names = feature_set(registry, policy)
    missing = [n for n in names if n not in panel.features.columns]
    present = [n for n in names if n in panel.features.columns]
    if missing and not set(missing) <= set(panel.absent_variables):
        raise DevPipelineError(f"feature columns missing from the frame: {missing}")
    frame = panel.features[present].copy()
    if nominal:
        for col in present:
            if col in panel.nominal.columns:
                frame[col] = panel.nominal[col]
    return frame


def audit_frame(panel: PanelFrame) -> pd.DataFrame:
    """Fairness-audit variables (aggregate stratification only)."""
    return panel.audit


# --------------------------------------------------------------------------- build
def _int_or_none(nv: Any) -> int | None:
    if nv is None or nv.as_written != nv.as_written.to_integral_value():
        return None
    return int(nv.as_written)


def _num(rec: Record, name: str) -> Any:
    try:
        return rec.numeric(name)
    except FieldParseError:
        return None


@dataclass(frozen=True)
class _Plan:
    harmonized: str
    source: str
    documented: frozenset[int]
    monetary: bool
    factor: Decimal | None


def _plan_for(
    names: Sequence[str],
    index: Mapping[str, Mapping[str, Any]],
    schema: Schema,
    source_id: str,
    reserved: Mapping[str, tuple[int, ...]],
    panel_years: Sequence[int],
    prices: Mapping[int, Decimal],
) -> tuple[list[_Plan], list[str]]:
    plans: list[_Plan] = []
    absent: list[str] = []
    for name in names:
        entry = index[name]
        source = entry["source_names"].get(source_id)
        if (
            not entry["availability"].get(source_id, False)
            or source is None
            or source not in schema
        ):
            absent.append(name)
            continue
        if schema[source].is_character:
            raise DevPipelineError(f"{name}: character variables are not features")
        monetary = price_index.is_monetary_unit(entry["units"])
        factor: Decimal | None = None
        if monetary:
            year = price_index.monetary_reference_year(
                entry["reference_period"], panel_years
            )
            factor = price_index.conversion_factor(prices, year)
        plans.append(
            _Plan(name, source, frozenset(reserved.get(source, ())), monetary, factor)
        )
    return plans, absent


def _read_cell(rec: Record, plan: _Plan) -> tuple[float, float, int, bool]:
    """``(value, nominal_value, code, undocumented_negative)`` for one cell."""
    nv = _num(rec, plan.source)
    if nv is None:
        return float("nan"), float("nan"), PARSE_FAILURE, False
    written = nv.as_written
    if written < 0 and written == written.to_integral_value():
        code = int(written)
        if code in plan.documented:
            return float("nan"), float("nan"), code, False
    undocumented = written < 0
    nominal_value = float(nv.value)
    if plan.factor is not None:
        return float(nv.value * plan.factor), nominal_value, 0, undocumented
    return nominal_value, nominal_value, 0, undocumented


def _money(nv: Any, factor: Decimal, applicable: bool | None) -> tuple[float, float]:
    """``(constant-2024 value, nominal value)``; ``nan`` when inapplicable."""
    if nv is None or not applicable:
        return float("nan"), float("nan")
    return float(nv.value * factor), float(nv.value)


def build_panel_frame(
    records: Iterable[Record],
    *,
    schema: Schema,
    registry: Mapping[str, Any],
    source_id: str,
    panel: int,
    years: Sequence[int],
    reserved: Mapping[str, tuple[int, ...]],
    prices: Mapping[int, Decimal],
) -> PanelFrame:
    """Parse every record of one development panel into aligned tables."""
    if source_id not in DEV_SOURCES:
        raise DevPipelineError(
            f"{source_id}: not a development source; this pipeline never builds "
            "a holdout frame"
        )
    index = _variable_index(registry)
    feature_names = ingested_feature_names(registry)
    audit_names = ingested_audit_names(registry)
    f_plans, f_absent = _plan_for(
        feature_names, index, schema, source_id, reserved, years, prices
    )
    a_plans, a_absent = _plan_for(
        audit_names, index, schema, source_id, reserved, years, prices
    )
    y_factor = {
        tag: price_index.conversion_factor(prices, int(yr))
        for tag, yr in (("Y1", years[0]), ("Y2", years[1]))
    }

    household_codes: dict[str, int] = {}
    ids: list[int] = []
    design: list[tuple[str, str, float]] = []
    flag_rows: list[tuple[Any, ...]] = []
    cohort_rows: list[list[bool]] = []
    outcome_rows: list[tuple[float, ...]] = []
    f_vals: list[list[float]] = []
    f_nom: list[list[float]] = []
    f_codes: list[list[int]] = []
    a_vals: list[list[float]] = []
    a_codes: list[list[int]] = []
    neg_counts = {p.harmonized: 0 for p in f_plans}

    for rec in records:
        duid = rec.raw("DUID")
        ids.append(household_codes.setdefault(duid, len(household_codes)))
        yearind = _int_or_none(_num(rec, "YEARIND"))
        died = _int_or_none(_num(rec, "DIED"))
        all5 = _int_or_none(_num(rec, "ALL5RDS"))
        entr = _int_or_none(_num(rec, "ENTRSRVY"))
        longwt = _num(rec, "LONGWT")
        longwt_pos = classify_longwt(longwt.as_written) if longwt is not None else None
        strata, psu = _num(rec, "VARSTR"), _num(rec, "VARPSU")
        t1, t2 = _num(rec, "TOTEXPY1"), _num(rec, "TOTEXPY2")
        tp2 = _num(rec, "TOTPRVY2")
        prv = _int_or_none(_num(rec, "PRVEVY1"))
        app = cohorts.Applicability(
            totexpy1=cohorts.is_applicable(t1.as_written if t1 else None),
            totexpy2=cohorts.is_applicable(t2.as_written if t2 else None),
            prvevy1=prv,
            totprvy2=cohorts.is_applicable(tp2.as_written if tp2 else None),
        )
        member = cohorts_amendment.membership(
            CohortFlags(yearind, all5, died, entr, longwt_pos), app
        )
        cohort_rows.append([bool(member[c]) for c in COHORT_COLUMNS])
        design.append(
            (
                str(strata.as_written) if strata is not None else "",
                str(psu.as_written) if psu is not None else "",
                float(longwt.value) if longwt is not None and longwt_pos else 0.0,
            )
        )
        flag_rows.append(
            (
                -99 if yearind is None else yearind,
                -99 if all5 is None else all5,
                -99 if died is None else died,
                -99 if entr is None else entr,
                longwt_pos is True,
                bool(app.totexpy1),
                bool(app.totexpy2),
                -99 if prv is None else prv,
                bool(app.totprvy2),
            )
        )

        y1c, y1n = _money(t1, y_factor["Y1"], app.totexpy1)
        y2c, y2n = _money(t2, y_factor["Y2"], app.totexpy2)
        p2c, p2n = _money(tp2, y_factor["Y2"], app.totprvy2)
        outcome_rows.append((y1c, y1n, y2c, y2n, p2c, p2n))

        vr, nr, cr = [], [], []
        for plan in f_plans:
            value, nominal, code, neg = _read_cell(rec, plan)
            vr.append(value)
            nr.append(nominal)
            cr.append(code)
            neg_counts[plan.harmonized] += int(neg)
        f_vals.append(vr)
        f_nom.append(nr)
        f_codes.append(cr)
        avr, acr = [], []
        for plan in a_plans:
            value, _nominal, code, _neg = _read_cell(rec, plan)
            avr.append(value)
            acr.append(code)
        a_vals.append(avr)
        a_codes.append(acr)

    f_cols = [p.harmonized for p in f_plans]
    a_cols = [p.harmonized for p in a_plans]
    monetary_cols = [p.harmonized for p in f_plans if p.monetary]

    def frame(rows: list[list[Any]], cols: list[str], dtype: Any) -> pd.DataFrame:
        arr = np.asarray(rows, dtype=dtype).reshape(len(rows), len(cols))
        return pd.DataFrame(arr, columns=cols)

    nominal_all = frame(f_nom, f_cols, np.float64)
    return PanelFrame(
        source_id=source_id,
        panel=panel,
        years=(int(years[0]), int(years[1])),
        ids=pd.DataFrame({"household": np.asarray(ids, dtype=np.int64)}),
        design=pd.DataFrame(
            {
                "varstr": [d[0] for d in design],
                "varpsu": [d[1] for d in design],
                "longwt": np.asarray([d[2] for d in design], dtype=np.float64),
            }
        ),
        flags=pd.DataFrame(
            flag_rows,
            columns=[
                "yearind",
                "all5rds",
                "died",
                "entrsrvy",
                "longwt_positive",
                "totexpy1_applicable",
                "totexpy2_applicable",
                "prvevy1",
                "totprvy2_applicable",
            ],
        ),
        cohorts=pd.DataFrame(
            np.asarray(cohort_rows, dtype=bool).reshape(
                len(cohort_rows), len(COHORT_COLUMNS)
            ),
            columns=list(COHORT_COLUMNS),
        ),
        outcomes=pd.DataFrame(
            np.asarray(outcome_rows, dtype=np.float64).reshape(len(outcome_rows), 6),
            columns=[
                "y1",
                "y1_nominal",
                "y2",
                "y2_nominal",
                "totprvy2",
                "totprvy2_nominal",
            ],
        ),
        features=frame(f_vals, f_cols, np.float64),
        codes=frame(f_codes, f_cols, np.int16),
        nominal=nominal_all[monetary_cols],
        audit=frame(a_vals, a_cols, np.float64),
        audit_codes=frame(a_codes, a_cols, np.int16),
        units={n: str(index[n]["units"]) for n in f_cols + a_cols},
        undocumented_negative={k: v for k, v in neg_counts.items() if v},
        absent_variables=tuple(sorted(f_absent + a_absent)),
    )


# ---------------------------------------------------------------------------- load
def load_development_panels(
    *,
    config_path: Path,
    registry_path: Path,
    price_index_path: Path,
    raw_root: Path,
    processed_root: Path,
    authorize: Sequence[str] = DEV_SOURCES,
) -> dict[str, PanelFrame]:
    """Ingest the authorized development panels (default-deny; holdout refused)."""
    requested = tuple(authorize)
    bad = [s for s in requested if s not in DEV_SOURCES]
    if bad:
        raise DevPipelineError(
            f"refusing non-development source(s) {bad}; the sealed holdout is never "
            "opened by this pipeline"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    prices = price_index.load_index(
        json.loads(price_index_path.read_text(encoding="utf-8"))
    )
    policy = AccessPolicy.from_sources_config(config, authorized=requested)
    out: dict[str, PanelFrame] = {}
    for source in config["sources"]:
        sid = source["source_id"]
        if sid not in requested:
            continue
        sub = source["dest_subdir"]
        text = (raw_root / sub / f"{sub}su.txt").read_text(encoding="utf-8")
        meta = registry["panels"][sid]
        schema = Schema.from_layout(
            parse_sas_layout(text),
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        stream = read_records(
            processed_root / sub / f"{sub}.dat",
            schema,
            source_id=sid,
            grant=policy.grant(sid, "parse"),
            strict=False,
        )
        out[sid] = build_panel_frame(
            stream,
            schema=schema,
            registry=registry,
            source_id=sid,
            panel=int(meta["panel"]),
            years=meta["years"],
            reserved=parse_reserved_codes(text),
            prices=prices,
        )
    return out
