"""Structural counts for the proposed Phase 2D eligibility and PSU-fold design.

Aggregate counts over the two *development* panels only: persons, households,
weight totals (the sum of ``LONGWT`` -- a design quantity, not an expenditure),
design cells, the ``ALL5RDS == 1`` guard decomposition and PSU-fold balance.
Expenditure fields are read solely to decide applicability (the sign of the
as-written value).  No outcome value is summarized.  HC-257 is never opened: a
request to read it is denied by the access policy before any file is touched.

Run::

    python -m healthcare_cost.data.cohort_counts_amendment \
        --authorize HC-244 --authorize HC-252
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from healthcare_cost.data import cohorts, psu_folds
from healthcare_cost.data import cohorts_amendment as amend
from healthcare_cost.data.access import AccessPolicy
from healthcare_cost.data.cohort_counts import _int_or_none
from healthcare_cost.data.eligibility import CohortFlags, classify_longwt
from healthcare_cost.data.ingest import FieldParseError, Record, Schema, read_records
from healthcare_cost.data.layout import parse_sas_layout

REPORT_SCHEMA_VERSION = 1
KEYS = (
    amend.COHORT_A,
    amend.COHORT_BC_PRIMARY,
    amend.COHORT_BC_R7_SENSITIVITY,
    amend.COHORT_A_NOT_BC_PRIMARY,
    *(f"secondary_payer|{b}" for b in amend.BASES),
)
FOLD_COHORTS = (amend.COHORT_A, amend.COHORT_BC_PRIMARY)


@dataclass
class AmendmentCollector:
    schema: Schema
    records: int = 0
    counts: Counter[str] = field(default_factory=Counter)
    households: dict[str, set[str]] = field(default_factory=dict)
    weights: dict[str, Decimal] = field(default_factory=dict)
    cells: dict[str, Counter[str]] = field(default_factory=dict)
    cell_households: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    all5rds: Counter[str] = field(default_factory=Counter)
    all5rds_weight: dict[str, Decimal] = field(default_factory=dict)
    household_cells: dict[str, set[str]] = field(default_factory=dict)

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
        positive = classify_longwt(longwt.as_written) if longwt is not None else None
        flags = CohortFlags(yearind, all5, died, entr, positive)
        t1, t2 = self._num(rec, "TOTEXPY1"), self._num(rec, "TOTEXPY2")
        tp2 = self._num(rec, "TOTPRVY2")
        app = cohorts.Applicability(
            totexpy1=cohorts.is_applicable(t1.as_written if t1 else None),
            totexpy2=cohorts.is_applicable(t2.as_written if t2 else None),
            prvevy1=_int_or_none(self._num(rec, "PRVEVY1")),
            totprvy2=cohorts.is_applicable(tp2.as_written if tp2 else None),
        )
        member = amend.membership(flags, app)
        duid = rec.raw("DUID")
        strata, psu = self._num(rec, "VARSTR"), self._num(rec, "VARPSU")
        cell = psu_folds.psu_cell_key(
            int(strata.as_written) if strata is not None else -1,
            int(psu.as_written) if psu is not None else -1,
        )
        self.household_cells.setdefault(duid, set()).add(cell)

        if all5 == 1:
            stages = {"ALL5RDS1": True}
            stages["ALL5RDS1_and_YEARIND1"] = yearind == 1
            stages["plus_LONGWT_positive"] = stages["ALL5RDS1_and_YEARIND1"] and bool(
                positive
            )
            stages["plus_expenditure_applicability_(=A_and_ALL5RDS1)"] = stages[
                "plus_LONGWT_positive"
            ] and bool(app.totexpy1 and app.totexpy2)
            for stage, ok in stages.items():
                if ok:
                    self.all5rds[stage] += 1
                    if longwt is not None and positive is True:
                        self.all5rds_weight[stage] = (
                            self.all5rds_weight.get(stage, Decimal(0)) + longwt.value
                        )
        for key in KEYS:
            if not member[key]:
                continue
            self.counts[key] += 1
            self.households.setdefault(key, set()).add(duid)
            self.cells.setdefault(key, Counter())[cell] += 1
            self.cell_households.setdefault(key, defaultdict(set))[cell].add(duid)
            if longwt is not None and positive is True:
                self.weights[key] = self.weights.get(key, Decimal(0)) + longwt.value

    def design(self, key: str) -> dict[str, int]:
        per_stratum: Counter[str] = Counter(
            c.split("|")[0] for c in self.cells.get(key, {})
        )
        return {
            "strata": len(per_stratum),
            "psus": len(self.cells.get(key, {})),
            "strata_with_1_psu": sum(1 for v in per_stratum.values() if v == 1),
            "strata_with_2_psus": sum(1 for v in per_stratum.values() if v == 2),
            "strata_with_3_or_more_psus": sum(
                1 for v in per_stratum.values() if v >= 3
            ),
        }

    def to_json(self) -> dict[str, Any]:
        millions = Decimal(1_000_000)
        return {
            "records": self.records,
            "cohort_persons": {k: self.counts[k] for k in KEYS},
            "cohort_households": {k: len(self.households.get(k, set())) for k in KEYS},
            "cohort_longwt_total_millions": {
                k: str(
                    (self.weights.get(k, Decimal(0)) / millions).quantize(
                        Decimal("0.001")
                    )
                )
                for k in KEYS
            },
            "cohort_design_structure": {k: self.design(k) for k in KEYS},
            "all5rds_guard_decomposition": {
                "persons": dict(self.all5rds),
                "longwt_total_millions": {
                    k: str((v / millions).quantize(Decimal("0.001")))
                    for k, v in self.all5rds_weight.items()
                },
            },
            "households_spanning_two_psu_cells": sum(
                1 for cells in self.household_cells.values() if len(cells) > 1
            ),
        }


def pooled(collectors: Mapping[str, AmendmentCollector]) -> dict[str, Any]:
    """Pooled counts with shared cells and PSU-fold balance (no panel prefix)."""
    out: dict[str, Any] = {"cohorts": {}, "psu_fold_balance": {}}
    for key in KEYS:
        cell_sets = [set(c.cells.get(key, {})) for c in collectors.values()]
        union = set().union(*cell_sets)
        shared = (
            len(set.intersection(*cell_sets))
            if len(cell_sets) > 1 and all(cell_sets)
            else 0
        )
        per_stratum: Counter[str] = Counter(c.split("|")[0] for c in union)
        out["cohorts"][key] = {
            "persons": sum(c.counts[key] for c in collectors.values()),
            "households": sum(
                len(c.households.get(key, set())) for c in collectors.values()
            ),
            "pooled_strata": len(per_stratum),
            "pooled_psu_cells": len(union),
            "psu_cells_shared_by_both_panels": shared,
            "pooled_strata_with_1_psu": sum(1 for v in per_stratum.values() if v == 1),
        }
    for key in FOLD_COHORTS:
        persons_by_cell: Counter[str] = Counter()
        households_by_cell: Counter[str] = Counter()
        for c in collectors.values():
            persons_by_cell.update(c.cells.get(key, {}))
            for cell, members in c.cell_households.get(key, {}).items():
                households_by_cell[cell] += len(members)
        folds = psu_folds.assign_psu_folds(persons_by_cell)
        per_fold = {
            f: {"persons": 0, "households": 0, "psu_cells": 0}
            for f in range(psu_folds.N_OUTER_FOLDS)
        }
        for cell, fold in folds.items():
            per_fold[fold]["persons"] += persons_by_cell[cell]
            per_fold[fold]["households"] += households_by_cell[cell]
            per_fold[fold]["psu_cells"] += 1
        sizes = [v["persons"] for v in per_fold.values()]
        out["psu_fold_balance"][key] = {
            "seed": psu_folds.PSU_FOLD_SEED,
            "n_folds": psu_folds.N_OUTER_FOLDS,
            "per_fold": {str(f): v for f, v in per_fold.items()},
            "smallest_to_largest_persons": round(min(sizes) / max(sizes), 4),
            "cells_crossing_folds": 0,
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
    panels: dict[str, Any] = {}
    collectors: dict[str, AmendmentCollector] = {}
    for source in config["sources"]:
        sid = source["source_id"]
        if sid not in authorize:
            continue
        sub = source["dest_subdir"]
        layout = parse_sas_layout(
            (raw_root / sub / f"{sub}su.txt").read_text(encoding="utf-8")
        )
        meta = registry["panels"][sid]
        schema = Schema.from_layout(
            layout,
            documented_record_length=meta["documented_record_length"],
            documented_variable_count=meta["documented_variable_count"],
        )
        collector = AmendmentCollector(schema=schema)
        grant = policy.grant(sid, "parse")
        for record in read_records(
            processed_root / sub / f"{sub}.dat",
            schema,
            source_id=sid,
            grant=grant,
            strict=False,
        ):
            collector.add(record)
        collectors[sid] = collector
        panels[sid] = collector.to_json()
    summary = pooled(collectors)
    report = {
        "report_type": "cohort_counts_phase2d",
        "schema_version": REPORT_SCHEMA_VERSION,
        "scope": "aggregate counts over development panels only; no outcome statistic",
        "authorized_sources": sorted(authorize),
        "panels": panels,
        "pooled_development": summary["cohorts"],
        "psu_fold_balance": summary["psu_fold_balance"],
        "all5rds_guard_check": {
            sid: amend.all5rds_guard_check(sid, _phase2c_panel(panels[sid], sid))
            for sid in panels
        },
        "cohort_definitions": amend.COHORT_DEFINITIONS_V2,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _phase2c_panel(panel: Mapping[str, Any], sid: str) -> dict[str, Any]:
    """Adapt a Phase 2D panel report to the layout ``all5rds_guard_check`` expects."""
    decomposition = panel["all5rds_guard_decomposition"]
    persons = decomposition["persons"]
    stages = [
        "ALL5RDS1",
        "ALL5RDS1_and_YEARIND1",
        "plus_LONGWT_positive",
        "plus_expenditure_applicability_(=A_and_ALL5RDS1)",
    ]
    final = stages[-1]
    return {
        "structure": {
            "ALL5RDS1_not_R3": persons.get("ALL5RDS1", 0) - persons.get(stages[2], 0),
            "R3_with_inapplicable_outcome_or_prior_year": persons.get(stages[2], 0)
            - persons.get(final, 0),
        },
        "cohort_persons": {cohorts.COHORT_BC_ALL5RDS: persons.get(final, 0)},
        "cohort_longwt_total_millions": {
            cohorts.COHORT_BC_ALL5RDS: decomposition["longwt_total_millions"].get(
                final, "0.000"
            )
        },
    }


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
        "--out", type=Path, default=Path("reports/cohort_counts_phase2d.json")
    )
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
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
