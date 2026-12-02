"""Structural cohort counts for the frozen eligibility rules (Phase 2C).

Aggregate counts only, over the two *development* panels.  No outcome value is
summarized: expenditure fields are used solely to decide applicability (the sign
of the as-written value), exactly as in the Phase 2B structural report.  The
sealed holdout (HC-257) is never opened: a request to read it is denied by
:class:`~healthcare_cost.data.access.AccessPolicy` before any file is touched.

Output: ``reports/cohort_counts_phase2c.json`` (aggregate counts, design
structure, predictor-missingness *counts* and weight totals).

Run::

    python -m healthcare_cost.data.cohort_counts --authorize HC-244 --authorize HC-252
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from healthcare_cost.data import cohorts
from healthcare_cost.data.access import AccessPolicy
from healthcare_cost.data.eligibility import CohortFlags, classify_longwt
from healthcare_cost.data.ingest import FieldParseError, Record, Schema, read_records
from healthcare_cost.data.layout import parse_sas_layout
from healthcare_cost.data.registry import policy_members

REPORT_SCHEMA_VERSION = 1
COHORT_KEYS = (
    cohorts.COHORT_A,
    cohorts.COHORT_BC,
    cohorts.COHORT_BC_ALL5RDS,
    "A_not_BC",
    "secondary_payer|" + cohorts.COHORT_A,
    "secondary_payer|" + cohorts.COHORT_BC,
)


def _int_or_none(nv: Any) -> int | None:
    if nv is None or nv.as_written != nv.as_written.to_integral_value():
        return None
    return int(nv.as_written)


@dataclass
class CountCollector:
    """Counts persons, households, weights and design cells per frozen cohort."""

    schema: Schema
    predictors: Sequence[str]
    records: int = 0
    counts: Counter[str] = field(default_factory=Counter)
    households: dict[str, set[str]] = field(default_factory=dict)
    weight_sums: dict[str, Decimal] = field(default_factory=dict)
    cells: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    structure: Counter[str] = field(default_factory=Counter)
    prvevy1_codes: dict[str, Counter[str]] = field(default_factory=dict)
    totprvy2_state: dict[str, Counter[str]] = field(default_factory=dict)
    predictor_reserved_persons: Counter[str] = field(default_factory=Counter)
    predictor_reserved_by_variable: dict[str, Counter[str]] = field(
        default_factory=dict
    )

    def _num(self, rec: Record, name: str) -> Any:
        try:
            return rec.numeric(name)
        except FieldParseError:
            return None

    def add(self, rec: Record) -> None:
        self.records += 1
        yearind = _int_or_none(self._num(rec, "YEARIND"))
        died = _int_or_none(self._num(rec, "DIED"))
        all5 = _int_or_none(self._num(rec, "ALL5RDS"))
        entr = _int_or_none(self._num(rec, "ENTRSRVY"))
        longwt = self._num(rec, "LONGWT")
        longwt_pos = classify_longwt(longwt.as_written) if longwt is not None else None
        flags = CohortFlags(yearind, all5, died, entr, longwt_pos)
        t1 = self._num(rec, "TOTEXPY1")
        t2 = self._num(rec, "TOTEXPY2")
        tp2 = self._num(rec, "TOTPRVY2")
        prv = _int_or_none(self._num(rec, "PRVEVY1"))
        app = cohorts.Applicability(
            totexpy1=cohorts.is_applicable(t1.as_written if t1 else None),
            totexpy2=cohorts.is_applicable(t2.as_written if t2 else None),
            prvevy1=prv,
            totprvy2=cohorts.is_applicable(tp2.as_written if tp2 else None),
        )
        member = cohorts.membership(flags, app)

        # structural identities that justify the rule definitions
        r3 = flags.yearind == 1 and longwt_pos is True
        r7 = all5 == 1 or (died == 1 and yearind == 1)
        if r3:
            self.structure["R3"] += 1
            if r7:
                self.structure["R3_and_R7"] += 1
            else:
                self.structure["R3_not_R7"] += 1
            if not (app.totexpy1 and app.totexpy2):
                self.structure["R3_with_inapplicable_outcome_or_prior_year"] += 1
        if r7:
            self.structure["R7"] += 1
            if not r3:
                self.structure["R7_not_R3"] += 1
        if all5 == 1 and not r3:
            self.structure["ALL5RDS1_not_R3"] += 1
        if died == 1 and yearind == 1 and all5 != 1:
            self.structure["DIED1_YEARIND1_not_ALL5RDS"] += 1
        if died == 1 and yearind == 1 and all5 == 1:
            self.structure["DIED1_YEARIND1_and_ALL5RDS"] += 1
        if longwt_pos is True:
            self.structure["LONGWT_positive"] += 1
        if prv is not None and prv < 0:
            self.structure["PRVEVY1_reserved_any_record"] += 1

        duid = rec.raw("DUID")
        strata = self._num(rec, "VARSTR")
        psu = self._num(rec, "VARPSU")
        cell = (
            str(strata.as_written) if strata is not None else "",
            str(psu.as_written) if psu is not None else "",
        )
        for key in COHORT_KEYS:
            if not member[key]:
                continue
            self.counts[key] += 1
            self.households.setdefault(key, set()).add(duid)
            self.cells.setdefault(key, set()).add(cell)
            if longwt is not None and longwt_pos is True:
                self.weight_sums[key] = (
                    self.weight_sums.get(key, Decimal(0)) + longwt.value
                )
            self.prvevy1_codes.setdefault(key, Counter())[
                "unparseable" if prv is None else str(prv)
            ] += 1
        for base in (cohorts.COHORT_A, cohorts.COHORT_BC):
            if member[base]:
                state = (
                    "applicable"
                    if app.totprvy2
                    else (
                        "unparseable"
                        if tp2 is None
                        else f"reserved:{int(tp2.as_written)}"
                    )
                )
                self.totprvy2_state.setdefault(base, Counter())[state] += 1

        if member[cohorts.COHORT_A]:
            any_reserved = False
            for name in self.predictors:
                nv = self._num(rec, name)
                if nv is not None and nv.as_written < 0:
                    any_reserved = True
                    self.predictor_reserved_by_variable.setdefault(name, Counter())[
                        str(int(nv.as_written))
                    ] += 1
            self.predictor_reserved_persons[
                "with_at_least_one_reserved_primary_predictor"
                if any_reserved
                else "with_no_reserved_primary_predictor"
            ] += 1

    def design_summary(self, key: str) -> dict[str, int]:
        per_stratum: Counter[str] = Counter(s for s, _ in self.cells.get(key, set()))
        return {
            "strata": len(per_stratum),
            "psus": len(self.cells.get(key, set())),
            "strata_with_1_psu": sum(1 for c in per_stratum.values() if c == 1),
            "strata_with_2_psus": sum(1 for c in per_stratum.values() if c == 2),
            "strata_with_3_or_more_psus": sum(
                1 for c in per_stratum.values() if c >= 3
            ),
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "records": self.records,
            "structure": dict(sorted(self.structure.items())),
            "cohort_persons": {k: self.counts[k] for k in COHORT_KEYS},
            "cohort_households": {
                k: len(self.households.get(k, set())) for k in COHORT_KEYS
            },
            "cohort_longwt_total_millions": {
                k: str(
                    (self.weight_sums.get(k, Decimal(0)) / Decimal(1_000_000)).quantize(
                        Decimal("0.001")
                    )
                )
                for k in COHORT_KEYS
            },
            "cohort_design_structure": {k: self.design_summary(k) for k in COHORT_KEYS},
            "prvevy1_codes_by_cohort": {
                k: dict(sorted(v.items()))
                for k, v in sorted(self.prvevy1_codes.items())
            },
            "totprvy2_applicability_by_base_cohort": {
                k: dict(sorted(v.items()))
                for k, v in sorted(self.totprvy2_state.items())
            },
            "predictor_missingness_cohort_A": {
                "persons": dict(sorted(self.predictor_reserved_persons.items())),
                "variables_with_any_reserved_code": len(
                    self.predictor_reserved_by_variable
                ),
                "primary_predictors": len(self.predictors),
            },
        }


def pooled_summary(collectors: Mapping[str, CountCollector]) -> dict[str, Any]:
    """Pooled-panel counts with shared ``(VARSTR, VARPSU)`` cells (no panel prefix)."""
    out: dict[str, Any] = {}
    for key in COHORT_KEYS:
        cell_sets = [c.cells.get(key, set()) for c in collectors.values()]
        union: set[tuple[str, str]] = set().union(*cell_sets)
        shared = (
            len(set.intersection(*cell_sets))
            if len(cell_sets) > 1 and all(cell_sets)
            else 0
        )
        per_stratum: Counter[str] = Counter(s for s, _ in union)
        out[key] = {
            "persons": sum(c.counts[key] for c in collectors.values()),
            "households": sum(
                len(c.households.get(key, set())) for c in collectors.values()
            ),
            "pooled_strata": len(per_stratum),
            "pooled_psu_cells": len(union),
            "psu_cells_shared_by_both_panels": shared,
            "pooled_strata_with_1_psu": sum(1 for v in per_stratum.values() if v == 1),
        }
    return out


def run(
    *,
    config_path: Path,
    registry_path: Path,
    raw_root: Path,
    processed_root: Path,
    authorize: Sequence[str],
    out_json: Path,
) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    policy = AccessPolicy.from_sources_config(config, authorized=authorize)
    predictors = policy_members(registry, "primary")
    panels: dict[str, Any] = {}
    collectors: dict[str, CountCollector] = {}
    for source in config["sources"]:
        sid = source["source_id"]
        if sid not in authorize:
            continue
        sub = source["dest_subdir"]
        text = (raw_root / sub / f"{sub}su.txt").read_text(encoding="utf-8")
        layout = parse_sas_layout(text)
        meta = registry["panels"][sid]
        schema = Schema.from_layout(
            layout,
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        names = [n for n in predictors if n in schema and not schema[n].is_character]
        collector = CountCollector(schema=schema, predictors=names)
        grant = policy.grant(sid, "parse")
        stream = read_records(
            processed_root / sub / f"{sub}.dat",
            schema,
            source_id=sid,
            grant=grant,
            strict=False,
        )
        for record in stream:
            collector.add(record)
        collectors[sid] = collector
        panels[sid] = collector.to_json()
    report = {
        "report_type": "cohort_counts_phase2c",
        "schema_version": REPORT_SCHEMA_VERSION,
        "scope": "aggregate counts over development panels only; no outcome statistic",
        "authorized_sources": sorted(authorize),
        "panels": panels,
        "pooled_development": pooled_summary(collectors),
        "cohort_definitions": cohorts.COHORT_DEFINITIONS,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", type=Path, default=Path("configs/data_sources.json")
    )
    parser.add_argument(
        "--registry", type=Path, default=Path("configs/variable_registry.json")
    )
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/meps"))
    parser.add_argument(
        "--processed-root", type=Path, default=Path("data/processed/meps_dev")
    )
    parser.add_argument("--authorize", action="append", default=[])
    parser.add_argument(
        "--out", type=Path, default=Path("reports/cohort_counts_phase2c.json")
    )
    args = parser.parse_args(argv)
    run(
        config_path=args.config,
        registry_path=args.registry,
        raw_root=args.raw_root,
        processed_root=args.processed_root,
        authorize=args.authorize,
        out_json=args.out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
