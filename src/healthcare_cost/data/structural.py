"""Structural (non-statistical) verification of an authorized development panel.

This is **structural verification, not analysis**.  Every quantity produced here
is a count, a set size, a pass/fail flag or (for accounting identities only) a
maximum absolute discrepancy.  The module deliberately has no code path that
computes, and the report no field that holds:

* a mean, median, quantile, variance or distribution of any expenditure or
  utilization variable;
* a zero-expenditure prevalence, high-cost prevalence or concentration measure;
* a correlation, a predictor-outcome relationship or a group comparison of an
  outcome.

Counts of reserved (negative) codes are structural: they show which records the
documentation marks inapplicable or missing.  The number of *applicable* values
is reported as ``records - reserved``, which does not separate zero from positive.
The only dollar-scale quantity reported is the largest absolute difference between
a total and the sum of its payment-source components, needed to diagnose
structural problems.  Aggregate population totals of the longitudinal weight are
reported as a design diagnostic (they are not an outcome).

Person-level content is never printed, logged or stored here; a record is
reachable only through :class:`~healthcare_cost.data.ingest.Record`, whose
``repr`` is redacted.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.access import PanelAccessGrant
from healthcare_cost.data.eligibility import (
    RULES,
    CohortFlags,
    classify_longwt,
    evaluate_rules,
)
from healthcare_cost.data.ingest import (
    FieldParseError,
    NumericValue,
    Record,
    Schema,
    read_records,
)
from healthcare_cost.data.layout import LayoutField

PAYMENT_SOURCES: Final[tuple[str, ...]] = (
    "SLF",
    "MCR",
    "MCD",
    "PRV",
    "VA",
    "TRI",
    "OFD",
    "STL",
    "WCP",
    "OSR",
)
YEAR_SUFFIXES: Final[tuple[str, ...]] = ("Y1", "Y2")
RESERVED: Final[tuple[int, ...]] = (-15, -9, -8, -7, -2, -1)
COHORT_FLAGS: Final[tuple[str, ...]] = (
    "ALL5RDS",
    "DIED",
    "INST",
    "MILITARY",
    "ENTRSRVY",
    "LEFTUS",
    "OTHER",
)
SCOPE_VARS: Final[tuple[str, ...]] = (
    "INSCPYR1",
    "INSCPYR2",
    "INSCY1",
    "INSCY2",
    "INSCOPY1",
    "INSCOPY2",
    "PRVEVY1",
    "PRVEVY2",
)
ROUND_SCOPE_VARS: Final[tuple[str, ...]] = tuple(f"INSCOP{i}" for i in range(1, 6))
IDENTIFIER_VARS: Final[tuple[str, ...]] = ("DUID", "PID", "DUPERSID")
MAX_HOUSEHOLD_SIZE_BINS: Final = 12
_YEAR_TOKEN_RE: Final = re.compile(r"(?<!\d)(\d{2})(?!\d)\s*$")


def expenditure_variables() -> list[str]:
    """Names of the total, payment-source and combined-source expenditure fields."""
    names: list[str] = []
    for suffix in YEAR_SUFFIXES:
        names.append(f"TOTEXP{suffix}")
        names.append(f"TOTTCH{suffix}")
        names.extend(f"TOT{src}{suffix}" for src in PAYMENT_SOURCES)
        names.extend((f"TOTPTR{suffix}", f"TOTOTH{suffix}"))
    return names


def identity_definitions() -> dict[str, tuple[str, tuple[str, ...]]]:
    """Accounting identities: id -> (total field, component fields)."""
    ids: dict[str, tuple[str, tuple[str, ...]]] = {}
    for suffix in YEAR_SUFFIXES:
        ids[f"TOTEXP_equals_sum_of_ten_sources_{suffix}"] = (
            f"TOTEXP{suffix}",
            tuple(f"TOT{src}{suffix}" for src in PAYMENT_SOURCES),
        )
        ids[f"TOTPTR_equals_PRV_plus_TRI_{suffix}"] = (
            f"TOTPTR{suffix}",
            (f"TOTPRV{suffix}", f"TOTTRI{suffix}"),
        )
        ids[f"TOTOTH_equals_OFD_plus_STL_plus_OSR_{suffix}"] = (
            f"TOTOTH{suffix}",
            (f"TOTOFD{suffix}", f"TOTSTL{suffix}", f"TOTOSR{suffix}"),
        )
    return ids


# --------------------------------------------------------------------------- #
# Documentation-derived expectations (text of official documentation only)
# --------------------------------------------------------------------------- #

_TABLE2_RE = re.compile(
    r"(YEARIND|ALL5RDS|DIED|INST|MILITARY|ENTRSRVY|LEFTUS|OTHER)=1[^\n]*\n\s*([\d,]+)\s*\n"
)
_RECORDS_RE = re.compile(r"contains records for ([\d,]+) persons")
_WEIGHTED_RE = re.compile(r"weighted population estimate of ([\d.]+) million")


def documented_expectations(doc_text: str) -> dict[str, Any]:
    """Counts and weighted-population statement parsed from file documentation."""
    table2 = {k: int(v.replace(",", "")) for k, v in _TABLE2_RE.findall(doc_text)}
    flat = re.sub(r"\s+", " ", doc_text)
    n_match = _RECORDS_RE.search(flat)
    w_match = _WEIGHTED_RE.search(flat)
    return {
        "persons": int(n_match.group(1).replace(",", "")) if n_match else None,
        "table2_flag_equals_1": table2,
        "weighted_all5rds_millions": float(w_match.group(1)) if w_match else None,
    }


# --------------------------------------------------------------------------- #
# Layout-level (no data) checks
# --------------------------------------------------------------------------- #


def year_label_check(
    layout: Mapping[str, LayoutField], years: Sequence[int]
) -> dict[str, int]:
    """Check that ``Y1``/``Y2`` variable labels carry the panel's own two-digit year."""
    expected = {"Y1": f"{years[0] % 100:02d}", "Y2": f"{years[1] % 100:02d}"}
    checked = mismatched = untokened = 0
    for name, spec in layout.items():
        base = name[:-1] if name.endswith("X") else name
        suffix = base[-2:]
        if suffix not in expected:
            continue
        match = _YEAR_TOKEN_RE.search(spec.label.strip().rstrip(")").strip())
        if match is None:
            untokened += 1
            continue
        checked += 1
        if match.group(1) != expected[suffix]:
            mismatched += 1
    return {"checked": checked, "mismatched": mismatched, "no_year_token": untokened}


def layout_harmonization(
    layouts: Mapping[str, Mapping[str, LayoutField]],
    names: Sequence[str],
    reserved: Mapping[str, Mapping[str, tuple[int, ...]]],
) -> dict[str, Any]:
    """Cross-panel layout agreement for ``names`` (documentation only)."""
    panels = sorted(layouts)
    missing = []
    width_diff = []
    decimals_diff = []
    type_diff = []
    reserved_diff = []
    for name in names:
        present = [p for p in panels if name in layouts[p]]
        if len(present) != len(panels):
            missing.append(name)
            continue
        specs = [layouts[p][name] for p in panels]
        if len({s.width for s in specs}) > 1:
            width_diff.append(name)
        if len({s.decimals for s in specs}) > 1:
            decimals_diff.append(name)
        if len({s.is_character for s in specs}) > 1:
            type_diff.append(name)
        if len({reserved[p].get(name, ()) for p in panels}) > 1:
            reserved_diff.append(name)
    return {
        "variables_checked": len(names),
        "missing_in_some_panel": sorted(missing),
        "width_differs": sorted(width_diff),
        "decimals_differ": sorted(decimals_diff),
        "character_flag_differs": sorted(type_diff),
        "documented_reserved_codes_differ": sorted(reserved_diff),
        "documented_reserved_codes_detail": {
            name: {p: list(reserved[p].get(name, ())) for p in panels}
            for name in sorted(reserved_diff)
        },
    }


# --------------------------------------------------------------------------- #
# Single-pass collector
# --------------------------------------------------------------------------- #


def _empty_class_counts() -> dict[str, int]:
    return {"positive": 0, "zero": 0, "reserved_or_negative": 0, "unparseable": 0}


@dataclass
class IdentityTally:
    total: int = 0
    skipped_reserved: int = 0
    inconsistent_applicability: int = 0
    checked: int = 0
    discrepant: int = 0
    abs_gt_one: int = 0
    max_abs: Decimal = field(default_factory=lambda: Decimal(0))


@dataclass
class PanelCollector:
    """Accumulates structural counts from one pass over well-formed records."""

    schema: Schema
    reserved_codes: Mapping[str, tuple[int, ...]]
    panel: int
    years: tuple[int, int]
    registry_names: tuple[str, ...]

    records: int = 0
    scan_problems: Counter[str] = field(default_factory=Counter)
    reserved_counts: dict[str, Counter[str]] = field(default_factory=dict)
    undocumented_negative: Counter[str] = field(default_factory=Counter)
    unparseable: Counter[str] = field(default_factory=Counter)
    decimal_form: dict[str, Counter[str]] = field(default_factory=dict)
    id_problems: Counter[str] = field(default_factory=Counter)
    identity: dict[str, IdentityTally] = field(default_factory=dict)
    cohort_counts: Counter[str] = field(default_factory=Counter)
    yearind_values: Counter[str] = field(default_factory=Counter)
    longwt_by_group: dict[tuple[str, str], dict[str, int]] = field(default_factory=dict)
    flags_by_yearind: dict[str, Counter[str]] = field(default_factory=dict)
    scope_tables: dict[str, Counter[tuple[str, str]]] = field(default_factory=dict)
    applicability: dict[tuple[str, str], Counter[str]] = field(default_factory=dict)
    coverage_transition: Counter[str] = field(default_factory=Counter)
    rule_counts: Counter[str] = field(default_factory=Counter)
    weight_sums: dict[str, Decimal] = field(default_factory=dict)
    # retained only in memory for household/design/cross-panel structure
    duids: list[str] = field(default_factory=list)
    dupersids: list[str] = field(default_factory=list)
    design: list[tuple[str, str, bool, bool, bool]] = field(default_factory=list)
    household_design: dict[str, set[tuple[str, str]]] = field(default_factory=dict)
    household_rows: Counter[str] = field(default_factory=Counter)
    household_eligible_rows: Counter[str] = field(default_factory=Counter)
    household_groups: dict[str, set[str]] = field(default_factory=dict)
    pid_seen: set[tuple[str, str]] = field(default_factory=set)
    pid_duplicates: int = 0
    panel_values: Counter[str] = field(default_factory=Counter)
    datayear_values: Counter[str] = field(default_factory=Counter)

    def __post_init__(self) -> None:
        self._identity_defs = identity_definitions()
        for ident in self._identity_defs:
            self.identity[ident] = IdentityTally()
        self._expenditure = tuple(expenditure_variables())
        self._tracked = tuple(
            dict.fromkeys(
                [
                    *self.registry_names,
                    *self._expenditure,
                    *SCOPE_VARS,
                    *ROUND_SCOPE_VARS,
                    *COHORT_FLAGS,
                    "YEARIND",
                    "LONGWT",
                    "LSAQWT",
                    "VARSTR",
                    "VARPSU",
                    "SAQRDS24",
                ]
            )
        )
        self._tracked = tuple(
            n
            for n in self._tracked
            if n in self.schema and not self.schema[n].is_character
        )
        self._reserved_sets = {
            n: frozenset(Decimal(c) for c in self.reserved_codes.get(n, ()))
            for n in self._tracked
        }
        for name in self._tracked:
            self.reserved_counts[name] = Counter()
            if self.schema[name].decimals > 0:
                self.decimal_form[name] = Counter()

    # -- helpers -------------------------------------------------------------
    def _value(self, rec: Record, name: str) -> NumericValue | None:
        try:
            nv = rec.numeric(name)
        except FieldParseError:
            self.unparseable[name] += 1
            return None
        spec = self.schema[name]
        if spec.decimals > 0:
            form = "explicit_point" if nv.explicit_point else "implied_decimals"
            self.decimal_form[name][form] += 1
            if nv.explicit_point and nv.fractional_digits > spec.decimals:
                self.decimal_form[name]["more_fraction_digits_than_layout"] += 1
        elif nv.explicit_point and nv.fractional_digits > 0:
            self.decimal_form.setdefault(name, Counter())["point_in_integer_field"] += 1
        return nv

    def _small_int(self, nv: NumericValue | None) -> int | None:
        if nv is None or nv.as_written != nv.as_written.to_integral_value():
            return None
        return int(nv.as_written)

    # -- main entry ------------------------------------------------------------
    def add(self, rec: Record) -> None:
        self.records += 1
        for problem in rec.scan():
            self.scan_problems[problem] += 1

        values: dict[str, NumericValue | None] = {}
        for name in self._tracked:
            values[name] = self._value(rec, name)
            nv = values[name]
            if nv is None:
                continue
            if nv.as_written < 0:
                if nv.as_written in self._reserved_sets[name]:
                    self.reserved_counts[name][str(int(nv.as_written))] += 1
                else:
                    self.undocumented_negative[name] += 1

        self._identifiers(rec)
        yearind = self._small_int(values.get("YEARIND"))
        yi_label = str(yearind) if yearind in (1, 2, 3) else "other"
        self.yearind_values[yi_label] += 1

        flags = {n: self._small_int(values.get(n)) for n in COHORT_FLAGS}
        all5 = flags["ALL5RDS"]
        for name, val in flags.items():
            if val == 1:
                self.cohort_counts[f"{name}=1"] += 1
            self.flags_by_yearind.setdefault(yi_label, Counter())[
                f"{name}={val if val in (0, 1) else 'other'}"
            ] += 1
        if yearind == 1:
            self.cohort_counts["YEARIND=1"] += 1

        longwt = values.get("LONGWT")
        wclass: bool | None = (
            classify_longwt(longwt.as_written) if longwt is not None else None
        )
        if longwt is None:
            cls = "unparseable"
        elif wclass is None:
            cls = "reserved_or_negative"
        else:
            cls = "positive" if wclass else "zero"
        key = (yi_label, f"ALL5RDS={all5 if all5 in (0, 1) else 'other'}")
        self.longwt_by_group.setdefault(key, _empty_class_counts())[cls] += 1

        cohort = CohortFlags(
            yearind=yearind,
            all5rds=all5,
            died=flags["DIED"],
            entrsrvy=flags["ENTRSRVY"],
            longwt_positive=wclass,
        )
        satisfied = evaluate_rules(cohort)
        for rule_id, ok in satisfied.items():
            if ok:
                self.rule_counts[rule_id] += 1
        if wclass is True and longwt is not None:
            self._add_weight("positive_longwt", longwt.value)
            if all5 == 1:
                self._add_weight("positive_longwt_and_all5rds", longwt.value)
            if yearind == 1:
                self._add_weight("positive_longwt_and_yearind1", longwt.value)

        if yearind == 1:
            c1 = self._small_int(values.get("PRVEVY1"))
            c2 = self._small_int(values.get("PRVEVY2"))
            self.coverage_transition[
                f"PRVEVY1={'unparseable' if c1 is None else c1}"
                f"|PRVEVY2={'unparseable' if c2 is None else c2}"
            ] += 1
        for var in SCOPE_VARS:
            code = self._small_int(values.get(var))
            self.scope_tables.setdefault(var, Counter())[
                (yi_label, "unparseable" if code is None else str(code))
            ] += 1
        for fld in ("TOTEXPY1", "TOTEXPY2"):
            self._applicability(fld, yi_label, values.get(fld))

        self._identities(values)

        # design structure
        strata = values.get("VARSTR")
        psu = values.get("VARPSU")
        strata_s = str(strata.as_written) if strata is not None else ""
        psu_s = str(psu.as_written) if psu is not None else ""
        duid = self.duids[-1]
        positive = wclass is True
        self.design.append((strata_s, psu_s, positive, yearind == 1, all5 == 1))
        self.household_design.setdefault(duid, set()).add((strata_s, psu_s))
        self.household_rows[duid] += 1
        if positive and yearind == 1:
            self.household_eligible_rows[duid] += 1
        self.household_groups.setdefault(duid, set()).add(yi_label)

    # -- component checks --------------------------------------------------
    def _add_weight(self, key: str, value: Decimal) -> None:
        self.weight_sums[key] = self.weight_sums.get(key, Decimal(0)) + value

    def _applicability(self, name: str, yi_label: str, nv: NumericValue | None) -> None:
        bucket = self.applicability.setdefault((name, yi_label), Counter())
        if nv is None:
            bucket["unparseable"] += 1
        elif nv.as_written < 0:
            bucket[f"reserved:{int(nv.as_written)}"] += 1
        else:
            bucket["applicable"] += 1

    def _identifiers(self, rec: Record) -> None:
        try:
            duid = rec.identifier("DUID")
            pid = rec.identifier("PID")
            person = rec.identifier("DUPERSID")
            panel_text = rec.raw("PANEL").strip(" ")
        except FieldParseError:
            self.id_problems["identifier_not_exact_alphanumeric"] += 1
            self.duids.append("")
            self.dupersids.append("")
            return
        if len(duid) != 7 or not duid.isdigit():
            self.id_problems["duid_not_seven_digits"] += 1
        if len(pid) != 3 or not pid.isdigit():
            self.id_problems["pid_not_three_digits"] += 1
        if person != duid + pid:
            self.id_problems["dupersid_not_duid_plus_pid"] += 1
        if panel_text != str(self.panel):
            self.id_problems["panel_field_differs_from_expected"] += 1
        if not duid.startswith(f"{self.panel:02d}"):
            self.id_problems["duid_prefix_differs_from_panel"] += 1
        self.panel_values[panel_text] += 1
        if (duid, pid) in self.pid_seen:
            self.pid_duplicates += 1
        self.pid_seen.add((duid, pid))
        self.duids.append(duid)
        self.dupersids.append(person)
        if "DATAYEARY2" in self.schema:
            self.datayear_values[rec.raw("DATAYEARY2").strip(" ")] += 1

    def _identities(self, values: Mapping[str, NumericValue | None]) -> None:
        for ident, (total, parts) in self._identity_defs.items():
            tally = self.identity[ident]
            tally.total += 1
            fields = [values.get(total), *(values.get(p) for p in parts)]
            if any(f is None for f in fields):
                tally.skipped_reserved += 1
                continue
            reserved_flags = [f.as_written < 0 for f in fields if f is not None]
            if all(reserved_flags):
                tally.skipped_reserved += 1
                continue
            if any(reserved_flags):
                tally.inconsistent_applicability += 1
                continue
            total_v = fields[0]
            assert total_v is not None
            diff = total_v.value - sum(
                (f.value for f in fields[1:] if f is not None), Decimal(0)
            )
            tally.checked += 1
            if diff != 0:
                tally.discrepant += 1
                if abs(diff) > 1:
                    tally.abs_gt_one += 1
                if abs(diff) > tally.max_abs:
                    tally.max_abs = abs(diff)


# --------------------------------------------------------------------------- #
# Finalization
# --------------------------------------------------------------------------- #


def _psu_structure(
    rows: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    by_stratum: dict[str, set[str]] = defaultdict(set)
    for stratum, psu in rows:
        by_stratum[stratum].add(psu)
    sizes = Counter(len(v) for v in by_stratum.values())
    return {
        "strata": len(by_stratum),
        "psus": sum(len(v) for v in by_stratum.values()),
        "strata_with_1_psu": sizes.get(1, 0),
        "strata_with_2_psus": sizes.get(2, 0),
        "strata_with_3_or_more_psus": sum(c for s, c in sizes.items() if s >= 3),
        "max_psus_in_a_stratum": max(sizes) if sizes else 0,
    }


def finalize_panel(
    collector: PanelCollector,
    *,
    expected_persons: int | None,
    documented: Mapping[str, Any],
    stats: Mapping[str, int],
) -> dict[str, Any]:
    """Convert a collector into aggregate-only JSON (no identifiers, no records)."""
    c = collector
    sizes = Counter(c.household_rows.values())
    capped = Counter()
    for size, n in sizes.items():
        capped[
            str(size)
            if size < MAX_HOUSEHOLD_SIZE_BINS
            else f"{MAX_HOUSEHOLD_SIZE_BINS}+"
        ] += n
    households = len(c.household_rows)
    inconsistent_design = sum(1 for v in c.household_design.values() if len(v) > 1)
    multi_group = sum(1 for v in c.household_groups.values() if len(v) > 1)
    eligible_households = sum(1 for n in c.household_eligible_rows.values() if n > 0)
    eligible_multi = sum(1 for n in c.household_eligible_rows.values() if n > 1)

    positive_rows = [(s, p) for s, p, pos, _, _ in c.design if pos]
    primary_rows = [(s, p) for s, p, pos, y1, _ in c.design if pos and y1]
    all5_rows = [(s, p) for s, p, pos, _, a5 in c.design if pos and a5]

    reserved_summary = {
        name: {
            "reserved_code_counts": dict(sorted(counts.items())),
            "undocumented_negative_values": int(c.undocumented_negative.get(name, 0)),
            "unparseable": int(c.unparseable.get(name, 0)),
        }
        for name, counts in sorted(c.reserved_counts.items())
    }
    expenditure = {}
    for name in expenditure_variables():
        if name not in c.reserved_counts:
            continue
        reserved_total = sum(c.reserved_counts[name].values())
        expenditure[name] = {
            "records": c.records,
            "reserved_total": reserved_total,
            "applicable": c.records - reserved_total - int(c.unparseable.get(name, 0)),
            "reserved_code_counts": dict(sorted(c.reserved_counts[name].items())),
            "undocumented_negative_values": int(c.undocumented_negative.get(name, 0)),
            "unparseable": int(c.unparseable.get(name, 0)),
        }

    identity = {
        ident: {
            "records": t.total,
            "skipped_all_reserved": t.skipped_reserved,
            "inconsistent_applicability": t.inconsistent_applicability,
            "checked": t.checked,
            "discrepant_records": t.discrepant,
            "discrepant_abs_gt_1_dollar": t.abs_gt_one,
            "max_abs_discrepancy_dollars": format(t.max_abs, "f"),
        }
        for ident, t in c.identity.items()
    }

    observed_flags = {k: int(v) for k, v in sorted(c.cohort_counts.items())}
    doc_flags = dict(documented.get("table2_flag_equals_1", {}))
    cohort_reconciliation = {
        key: {
            "documented": doc_flags.get(key.split("=")[0]),
            "observed": observed_flags.get(key, 0),
        }
        for key in (
            "YEARIND=1",
            "ALL5RDS=1",
            "DIED=1",
            "INST=1",
            "MILITARY=1",
            "ENTRSRVY=1",
            "LEFTUS=1",
            "OTHER=1",
        )
    }
    cohort_reconciliation["records_on_file"] = {
        "documented": documented.get("persons") or expected_persons,
        "observed": c.records,
    }

    longwt_table = {
        f"{yi}|{a5}": counts for (yi, a5), counts in sorted(c.longwt_by_group.items())
    }
    scope = {
        var: {f"YEARIND={yi}|code={code}": n for (yi, code), n in sorted(tab.items())}
        for var, tab in sorted(c.scope_tables.items())
    }
    applicability = {
        f"{name}|YEARIND={yi}": dict(sorted(tab.items()))
        for (name, yi), tab in sorted(c.applicability.items())
    }
    weights = {
        k: format(v / Decimal(1_000_000), ".3f")
        for k, v in sorted(c.weight_sums.items())
    }

    return {
        "file_format": dict(stats),
        "records": {
            "physical_records": c.records,
            "documented_persons": documented.get("persons") or expected_persons,
            "matches_documentation": c.records
            == (documented.get("persons") or expected_persons),
        },
        "field_scan": {
            "problems": {k: int(v) for k, v in sorted(c.scan_problems.items())},
            "all_fields_scanned": len(c.schema.fields),
            "character_fields_in_layout": sum(
                1 for f in c.schema.fields if f.is_character
            ),
            "numeric_fields_tracked_for_reserved_codes": len(c._tracked),
        },
        "identifiers": {
            "dupersid_unique": len(set(c.dupersids)) == len(c.dupersids)
            and "" not in c.dupersids,
            "unique_persons": len(set(c.dupersids)),
            "duid_pid_pairs_duplicated": c.pid_duplicates,
            "problems": {k: int(v) for k, v in sorted(c.id_problems.items())},
            "panel_field_distinct_values": sorted(c.panel_values),
            "datayear_y2_distinct_values": sorted(c.datayear_values),
            "numeric_preservation_note": (
                "DUID, PID and DUPERSID are read as exact text; PID keeps leading zeros"
            ),
        },
        "households": {
            "households": households,
            "size_distribution": dict(
                sorted(capped.items(), key=lambda kv: int(kv[0].rstrip("+")))
            ),
            "households_with_inconsistent_stratum_psu": inconsistent_design,
            "households_spanning_multiple_yearind_groups": multi_group,
            "households_with_primary_candidate_members": eligible_households,
            "households_with_two_or_more_primary_candidate_members": eligible_multi,
        },
        "cohort_reconciliation": cohort_reconciliation,
        "cohort_flags_by_yearind": {
            yi: dict(sorted(v.items())) for yi, v in sorted(c.flags_by_yearind.items())
        },
        "yearind_counts": dict(sorted(c.yearind_values.items())),
        "longwt_class_by_yearind_and_all5rds": longwt_table,
        "eligibility_rule_counts": {
            rule_id: int(c.rule_counts.get(rule_id, 0)) for rule_id in RULES
        },
        "scope_status_tables": scope,
        "private_coverage_transition_counts_yearind1": dict(
            sorted(c.coverage_transition.items())
        ),
        "outcome_applicability_by_yearind": applicability,
        "weight_population_totals_millions": weights,
        "documented_weighted_all5rds_millions": documented.get(
            "weighted_all5rds_millions"
        ),
        "design_structure": {
            "positive_longwt": _psu_structure(positive_rows),
            "primary_candidate_yearind1_positive_longwt": _psu_structure(primary_rows),
            "all5rds_positive_longwt": _psu_structure(all5_rows),
        },
        "expenditure_fields": expenditure,
        "accounting_identities": identity,
        "variable_reserved_code_counts": reserved_summary,
        "decimal_field_forms": {
            name: dict(sorted(form.items()))
            for name, form in sorted(c.decimal_form.items())
        },
    }


# --------------------------------------------------------------------------- #
# Orchestration helpers
# --------------------------------------------------------------------------- #


@dataclass
class PanelRun:
    report: dict[str, Any]
    collector: PanelCollector


def collect_panel(
    *,
    source_id: str,
    path: Path,
    schema: Schema,
    reserved_codes: Mapping[str, tuple[int, ...]],
    panel: int,
    years: tuple[int, int],
    registry_names: Sequence[str],
    grant: PanelAccessGrant,
    doc_text: str,
    expected_persons: int | None,
) -> PanelRun:
    """One structural pass over an authorized panel file."""
    collector = PanelCollector(
        schema=schema,
        reserved_codes=reserved_codes,
        panel=panel,
        years=years,
        registry_names=tuple(registry_names),
    )
    stream = read_records(path, schema, source_id=source_id, grant=grant, strict=False)
    for record in stream:
        collector.add(record)
    report = finalize_panel(
        collector,
        expected_persons=expected_persons,
        documented=documented_expectations(doc_text),
        stats=stream.stats.to_json(),
    )
    return PanelRun(report, collector)


def parse_digest(
    *,
    source_id: str,
    path: Path,
    schema: Schema,
    names: Sequence[str],
    grant: PanelAccessGrant,
) -> str:
    """SHA-256 over canonical parsed values of ``names`` (determinism check)."""
    digest = hashlib.sha256()
    stream = read_records(path, schema, source_id=source_id, grant=grant, strict=False)
    cols = [n for n in names if n in schema]
    for record in stream:
        parts: list[str] = []
        for name in cols:
            spec = schema[name]
            if spec.is_character or name in IDENTIFIER_VARS:
                parts.append(record.raw(name))
            else:
                try:
                    nv = record.numeric(name)
                    parts.append(f"{nv.value}|{nv.as_written}")
                except FieldParseError:
                    parts.append("!")
        digest.update("\x1f".join(parts).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def cross_panel_structure(runs: Mapping[str, PanelRun]) -> dict[str, Any]:
    """Overlap checks between development panels (identifier and design sets)."""
    ids = sorted(runs)
    result: dict[str, Any] = {"panels": ids}
    duid_sets = {p: set(runs[p].collector.household_rows) for p in ids}
    person_sets = {p: set(runs[p].collector.dupersids) for p in ids}
    strata_sets = {
        p: {s for s, _, pos, y1, _ in runs[p].collector.design if pos and y1}
        for p in ids
    }
    psu_sets = {
        p: {(s, u) for s, u, pos, y1, _ in runs[p].collector.design if pos and y1}
        for p in ids
    }
    if len(ids) == 2:
        a, b = ids
        result["duid_values_in_both_panels"] = len(duid_sets[a] & duid_sets[b])
        result["dupersid_values_in_both_panels"] = len(person_sets[a] & person_sets[b])
        result["strata_shared_by_both_panels"] = len(strata_sets[a] & strata_sets[b])
        result["stratum_psu_pairs_shared_by_both_panels"] = len(
            psu_sets[a] & psu_sets[b]
        )
        result["strata_only_in_first_panel"] = len(strata_sets[a] - strata_sets[b])
        result["strata_only_in_second_panel"] = len(strata_sets[b] - strata_sets[a])
        pooled_rows = [
            (s, u)
            for p in ids
            for s, u, pos, y1, _ in runs[p].collector.design
            if pos and y1
        ]
        result["pooled_primary_candidate_design_structure"] = _psu_structure(
            pooled_rows
        )
    result["household_key_note"] = (
        "key = (panel, DUID) as text; collisions across panels are impossible by "
        "construction, but recurrence of the same real household in two panels "
        "cannot be tested with the public identifiers"
    )
    return result
