"""Two-stage holdout frame builder (executor layer; refuses to run on real data here).

The frozen Phase 3 builder (``dev_frame.build_panel_frame``) refuses every non-
development source and parses features and second-year outcomes in one pass, so it
cannot be reused for the holdout.  This module reproduces its parsing rules by calling
the same helper functions, but in **two stages** so that prediction generation never
sees an outcome:

* stage 1 (*predictor stage*) reads only the structure fields, first-year expenditure
  and the registry predictors / audit variables, through a projected record that raises
  :class:`OutcomeAccessError` on any access to ``TOTEXPY2`` or ``TOTPRVY2``;
* stage 2 (*outcome stage*) runs only after the predictions have been generated and
  sealed, reads only ``TOTEXPY2`` and ``TOTPRVY2`` and builds the final cohort flags.

Honest limitation: the extracted file is one fixed-width file, so each physical line
containing both is read into memory by the record stream; the isolation is enforced at
the field-access level and by the code boundary (prediction code receives only the
predictor table), not by physically separate files.  Cohort A also requires an
applicable second-year total; because the frozen specification states that every
YEARIND == 1, LONGWT > 0 person has the second-year outcome defined, stage 1 forms the
*candidate* set without it and stage 2 verifies that the final cohort equals the
candidate set (any difference is reported as an aggregate count; predictions are never
changed).

This module performs no file access itself and is exercised on synthetic data only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Final

import numpy as np
import pandas as pd

from healthcare_cost.data import cohorts, cohorts_amendment, price_index
from healthcare_cost.data.dev_frame import (
    COHORT_COLUMNS,
    PARSE_FAILURE,
    DevPipelineError,
    _int_or_none,
    _money,
    _num,
    _plan_for,
    _read_cell,
    _variable_index,
    ingested_audit_names,
    ingested_feature_names,
)
from healthcare_cost.data.eligibility import CohortFlags, classify_longwt
from healthcare_cost.data.households import household_key
from healthcare_cost.data.ingest import Record, Schema
from healthcare_cost.final_holdout import spec

PREDICTOR_REFERENCE_PERIODS: Final = frozenset(
    {"Y1", "R1", "R2", "R3", "time_invariant"}
)


class OutcomeAccessError(PermissionError):
    """The predictor stage tried to read a second-year outcome field."""


class FrameError(ValueError):
    """A structural precondition of the holdout frame failed."""


class ProjectedRecord:
    """A record restricted to an allowlist of source field names."""

    __slots__ = ("_allowed", "_rec")

    def __init__(self, rec: Record, allowed: frozenset[str]) -> None:
        self._rec = rec
        self._allowed = allowed

    def __repr__(self) -> str:
        return "<ProjectedRecord redacted>"

    __str__ = __repr__

    def _check(self, name: str) -> None:
        if name not in self._allowed:
            raise OutcomeAccessError(f"field {name!r} is outside the stage allowlist")

    def raw(self, name: str) -> str:
        self._check(name)
        return self._rec.raw(name)

    def numeric(self, name: str) -> Any:
        self._check(name)
        return self._rec.numeric(name)


@dataclass
class PredictorStage:
    """Everything the final procedures may use, and nothing about outcomes."""

    source_key: str
    panel: int
    years: tuple[int, int]
    n_records: int
    household: np.ndarray
    stratum: np.ndarray
    psu: np.ndarray
    weight: np.ndarray
    flags: pd.DataFrame
    y1: np.ndarray
    y1_nominal: np.ndarray
    features: pd.DataFrame
    codes: pd.DataFrame
    audit: pd.DataFrame
    audit_codes: pd.DataFrame
    candidate: np.ndarray
    absent_variables: tuple[str, ...] = ()
    undocumented_negative: dict[str, int] = field(default_factory=dict)
    y1_applicable: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))

    def digest(self) -> str:
        import hashlib

        h = hashlib.sha256()
        h.update("\n".join(map(str, self.household)).encode())
        h.update("|".join(self.features.columns).encode())
        h.update(np.ascontiguousarray(self.features.to_numpy(np.float64)).tobytes())
        h.update(np.ascontiguousarray(self.codes.to_numpy(np.int64)).tobytes())
        h.update(np.ascontiguousarray(self.y1).tobytes())
        h.update(self.candidate.tobytes())
        return h.hexdigest()


@dataclass
class OutcomeStage:
    y2: np.ndarray
    y2_nominal: np.ndarray
    totprvy2: np.ndarray
    y2_applicable: np.ndarray
    cohorts: pd.DataFrame


def _stage1_allowed(f_plans: Sequence[Any], a_plans: Sequence[Any]) -> frozenset[str]:
    allowed = set(spec.STRUCTURE_FIELDS)
    allowed |= {p.source for p in f_plans} | {p.source for p in a_plans}
    leak = allowed & set(spec.OUTCOME_FIELDS)
    if leak:
        raise OutcomeAccessError(f"outcome field(s) in the predictor allowlist: {leak}")
    return frozenset(allowed)


def read_predictor_stage(
    records: Iterable[Record],
    *,
    schema: Schema,
    registry: Mapping[str, Any],
    source_key: str,
    panel: int,
    years: Sequence[int],
    reserved: Mapping[str, tuple[int, ...]],
    prices: Mapping[int, Decimal],
    allowed_source_keys: Sequence[str] = (spec.HOLDOUT_SOURCE,),
) -> PredictorStage:
    """Stage 1: predictors, structure and the candidate set (no second-year outcome)."""
    if source_key not in allowed_source_keys:
        raise DevPipelineError(
            f"{source_key!r} is not an allowed source of the final-holdout frame"
        )
    index = _variable_index(registry)
    f_plans, f_absent = _plan_for(
        ingested_feature_names(registry),
        index,
        schema,
        source_key,
        reserved,
        years,
        prices,
    )
    a_plans, _a_absent = _plan_for(
        ingested_audit_names(registry),
        index,
        schema,
        source_key,
        reserved,
        years,
        prices,
    )
    for p in f_plans:
        period = index[p.harmonized]["reference_period"]
        if period not in PREDICTOR_REFERENCE_PERIODS:
            raise OutcomeAccessError(
                f"predictor {p.harmonized} has reference period {period!r}"
            )
    allowed = _stage1_allowed(f_plans, a_plans)
    y1_factor = price_index.conversion_factor(prices, int(years[0]))

    hh: list[str] = []
    strata: list[str] = []
    psus: list[str] = []
    weight: list[float] = []
    flag_rows: list[tuple[Any, ...]] = []
    y1c: list[float] = []
    y1n: list[float] = []
    y1_app: list[bool] = []
    candidate: list[bool] = []
    f_vals: list[list[float]] = []
    f_codes: list[list[int]] = []
    a_vals: list[list[float]] = []
    a_codes: list[list[int]] = []
    neg = {p.harmonized: 0 for p in f_plans}
    n_rec = 0
    for raw_rec in records:
        rec = ProjectedRecord(raw_rec, allowed)
        n_rec += 1
        hh.append(household_key(panel, rec.raw("DUID")))
        yearind = _int_or_none(_num(rec, "YEARIND"))  # type: ignore[arg-type]
        died = _int_or_none(_num(rec, "DIED"))  # type: ignore[arg-type]
        all5 = _int_or_none(_num(rec, "ALL5RDS"))  # type: ignore[arg-type]
        entr = _int_or_none(_num(rec, "ENTRSRVY"))  # type: ignore[arg-type]
        longwt = _num(rec, "LONGWT")  # type: ignore[arg-type]
        pos = classify_longwt(longwt.as_written) if longwt is not None else None
        st, ps = _num(rec, "VARSTR"), _num(rec, "VARPSU")  # type: ignore[arg-type]
        t1 = _num(rec, "TOTEXPY1")  # type: ignore[arg-type]
        prv = _int_or_none(_num(rec, "PRVEVY1"))  # type: ignore[arg-type]
        app1 = cohorts.is_applicable(t1.as_written if t1 else None)
        strata.append(str(st.as_written) if st is not None else "")
        psus.append(str(ps.as_written) if ps is not None else "")
        weight.append(float(longwt.value) if longwt is not None and pos else 0.0)
        flag_rows.append(
            (
                -99 if yearind is None else yearind,
                -99 if all5 is None else all5,
                -99 if died is None else died,
                -99 if entr is None else entr,
                pos is True,
                bool(app1),
                -99 if prv is None else prv,
            )
        )
        c, n_ = _money(t1, y1_factor, app1)
        y1c.append(c)
        y1n.append(n_)
        y1_app.append(bool(app1))
        flags = CohortFlags(yearind, all5, died, entr, pos)
        candidate.append(
            bool(
                cohorts.in_cohort_a(
                    flags,
                    cohorts.Applicability(
                        totexpy1=app1, totexpy2=True, prvevy1=prv, totprvy2=None
                    ),
                )
            )
        )
        vr, cr = [], []
        for plan in f_plans:
            value, _nominal, code, undoc = _read_cell(rec, plan)  # type: ignore[arg-type]
            vr.append(value)
            cr.append(code)
            neg[plan.harmonized] += int(undoc)
        f_vals.append(vr)
        f_codes.append(cr)
        avr, acr = [], []
        for plan in a_plans:
            value, _nominal, code, _u = _read_cell(rec, plan)  # type: ignore[arg-type]
            avr.append(value)
            acr.append(code)
        a_vals.append(avr)
        a_codes.append(acr)

    f_cols = [p.harmonized for p in f_plans]
    a_cols = [p.harmonized for p in a_plans]

    def frame(rows: list[list[Any]], cols: list[str], dtype: Any) -> pd.DataFrame:
        arr = np.asarray(rows, dtype=dtype).reshape(len(rows), len(cols))
        return pd.DataFrame(arr, columns=cols)

    return PredictorStage(
        source_key=source_key,
        panel=int(panel),
        years=(int(years[0]), int(years[1])),
        n_records=n_rec,
        household=np.asarray(hh, dtype=object),
        stratum=np.asarray(strata, dtype=object),
        psu=np.asarray(psus, dtype=object),
        weight=np.asarray(weight, dtype=np.float64),
        flags=pd.DataFrame(
            flag_rows,
            columns=[
                "yearind",
                "all5rds",
                "died",
                "entrsrvy",
                "longwt_positive",
                "totexpy1_applicable",
                "prvevy1",
            ],
        ),
        y1=np.asarray(y1c, dtype=np.float64),
        y1_nominal=np.asarray(y1n, dtype=np.float64),
        features=frame(f_vals, f_cols, np.float64),
        codes=frame(f_codes, f_cols, np.int64),
        audit=frame(a_vals, a_cols, np.float64),
        audit_codes=frame(a_codes, a_cols, np.int64),
        candidate=np.asarray(candidate, dtype=bool),
        absent_variables=tuple(f_absent),
        undocumented_negative=neg,
        y1_applicable=np.asarray(y1_app, dtype=bool),
    )


def read_outcome_stage(
    records: Iterable[Record],
    *,
    stage1: PredictorStage,
    prices: Mapping[int, Decimal],
) -> OutcomeStage:
    """Stage 2: second-year outcomes and the final cohort flags (after sealing)."""
    allowed = frozenset(spec.OUTCOME_FIELDS)
    y2_factor = price_index.conversion_factor(prices, int(stage1.years[1]))
    y2c: list[float] = []
    y2n: list[float] = []
    p2: list[float] = []
    y2_app: list[bool] = []
    member: list[list[bool]] = []
    i = -1
    for raw_rec in records:
        i += 1
        if i >= stage1.n_records:
            raise FrameError(
                "the outcome pass read more records than the predictor pass"
            )
        rec = ProjectedRecord(raw_rec, allowed)
        t2 = _num(rec, "TOTEXPY2")  # type: ignore[arg-type]
        tp2 = _num(rec, "TOTPRVY2")  # type: ignore[arg-type]
        a2 = cohorts.is_applicable(t2.as_written if t2 else None)
        ap = cohorts.is_applicable(tp2.as_written if tp2 else None)
        c, n_ = _money(t2, y2_factor, a2)
        y2c.append(c)
        y2n.append(n_)
        p2.append(_money(tp2, y2_factor, ap)[0])
        y2_app.append(bool(a2))
        f = stage1.flags.iloc[i]

        def opt(v: Any) -> int | None:
            return None if int(v) == PARSE_FAILURE else int(v)

        flags = CohortFlags(
            opt(f["yearind"]),
            opt(f["all5rds"]),
            opt(f["died"]),
            opt(f["entrsrvy"]),
            bool(f["longwt_positive"]),
        )
        app = cohorts.Applicability(
            totexpy1=bool(f["totexpy1_applicable"]),
            totexpy2=bool(a2),
            prvevy1=opt(f["prvevy1"]),
            totprvy2=bool(ap),
        )
        m = cohorts_amendment.membership(flags, app)
        member.append([bool(m[c_]) for c_ in COHORT_COLUMNS])
    if i + 1 != stage1.n_records:
        raise FrameError("the outcome pass read fewer records than the predictor pass")
    return OutcomeStage(
        y2=np.asarray(y2c, dtype=np.float64),
        y2_nominal=np.asarray(y2n, dtype=np.float64),
        totprvy2=np.asarray(p2, dtype=np.float64),
        y2_applicable=np.asarray(y2_app, dtype=bool),
        cohorts=pd.DataFrame(
            np.asarray(member, dtype=bool).reshape(len(member), len(COHORT_COLUMNS)),
            columns=list(COHORT_COLUMNS),
        ),
    )


def structural_checks(
    stage1: PredictorStage,
    *,
    expected_records: int | None = None,
    expected_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate-only structural acceptance checks of the predictor stage."""
    problems: list[str] = []
    if expected_records is not None and stage1.n_records != expected_records:
        problems.append("record count differs from the documented structure")
    cols = list(stage1.features.columns)
    if expected_columns is not None and cols != list(expected_columns):
        problems.append(
            "feature columns or their order differ from the frozen registry"
        )
    if stage1.n_records == 0:
        problems.append("no records")
    if int(stage1.candidate.sum()) == 0:
        problems.append("empty candidate set")
    if stage1.features.shape[0] != stage1.n_records:
        problems.append("feature table misaligned")
    return {
        "n_records": stage1.n_records,
        "n_candidates": int(stage1.candidate.sum()),
        "n_feature_columns": len(cols),
        "absent_variables": list(stage1.absent_variables),
        "problems": problems,
        "ok": not problems,
    }
