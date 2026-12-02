"""Render the aggregate-only structural report as Markdown (no new computation)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _cell(value: Any) -> str:
    return str(value).replace("|", " / ")


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(c) for c in row) + " |")
    return "\n".join(lines)


def render_markdown(report: Mapping[str, Any]) -> str:
    out: list[str] = []
    out.append("# Structural Verification Report (Phase 2B)\n")
    out.append(f"**Status:** {report['status']}\n")
    out.append(
        f"Generated {report['generated_at_utc']}. This report contains **aggregate "
        "diagnostics only**: counts, set sizes, pass/fail flags and, for accounting "
        "identities, a maximum absolute discrepancy. It contains no person-level "
        "record, identifier or array, and no substantive statistic of any outcome.\n"
    )
    scope = report["scope"]
    out.append("## 1. Scope\n")
    out.append(
        f"* Authorized for extraction and parsing: {', '.join(scope['authorized_sources'])}"
    )
    out.append(
        f"* Sealed (not extracted, not parsed): {', '.join(scope['sealed_sources'])}"
    )
    out.append(
        "* Deliberately **not computed**: "
        + "; ".join(scope["statistics_not_computed"])
        + ".\n"
    )

    pre = report["preflight_checksums"]
    out.append("## 2. Checksum preflight\n")
    out.append(
        f"{pre['artifacts_checked']} pinned artifacts re-hashed; all match: "
        f"**{pre['all_match']}**; mismatches: {pre['mismatches'] or 'none'}.\n"
    )
    docs = report["documentation_copies"]
    out.append(
        f"Documentation copies checksummed: {docs['documentation_copies']} files "
        f"(tree digest `{docs['tree_digest_sha256'][:16]}...`). Agreement with pinned "
        "per-file artifacts: "
        + ", ".join(
            f"{k} {v}" for k, v in docs["agreement_with_pinned_artifacts"].items()
        )
        + ".\n"
    )

    out.append("## 3. Extraction and file format\n")
    rows = []
    for sid, panel in report["panels"].items():
        ff = panel["file_format"]
        ex = report["extraction"][sid]
        rows.append(
            [
                sid,
                ex["extracted_size_matches_manifest"],
                ex["extracted_crc32_matches_manifest"],
                ff["records"],
                ff["crlf_terminated"],
                ff["lf_terminated"],
                ff["unterminated_final"],
                ff["malformed"],
            ]
        )
    out.append(
        _table(
            [
                "Source",
                "Size = manifest",
                "CRC-32 = manifest",
                "Records",
                "CRLF",
                "LF",
                "Unterminated final",
                "Malformed",
            ],
            rows,
        )
    )
    out.append("")
    for sid, panel in report["panels"].items():
        scan = panel["field_scan"]
        out.append(
            f"* {sid}: {scan['all_fields_scanned']} fields syntax-scanned per record "
            f"({scan['character_fields_in_layout']} character fields, "
            f"{scan['numeric_fields_tracked_for_reserved_codes']} numeric fields tracked "
            "for reserved codes); "
            f"problem counts: {scan['problems'] or 'none'}."
        )
    out.append("")
    det = report["determinism"]
    out.append(
        "Deterministic parsing (two independent passes, canonical parsed values): "
        + ", ".join(
            f"{k} identical={v['pass_1_equals_pass_2']} ({v['fields_digested']} fields)"
            for k, v in det.items()
        )
        + ".\n"
    )

    out.append("## 4. Record counts versus documentation\n")
    rows = []
    for sid, panel in report["panels"].items():
        for key, val in panel["cohort_reconciliation"].items():
            rows.append(
                [
                    sid,
                    key,
                    val["documented"],
                    val["observed"],
                    val["documented"] == val["observed"],
                ]
            )
    out.append(_table(["Source", "Quantity", "Documented", "Observed", "Equal"], rows))
    out.append("")

    out.append("## 5. Identifiers and households\n")
    rows = []
    for sid, panel in report["panels"].items():
        i = panel["identifiers"]
        h = panel["households"]
        rows.append(
            [
                sid,
                i["dupersid_unique"],
                i["unique_persons"],
                i["duid_pid_pairs_duplicated"],
                i["problems"] or "none",
                ",".join(i["panel_field_distinct_values"]),
                ",".join(i["datayear_y2_distinct_values"]),
                h["households"],
                h["households_with_inconsistent_stratum_psu"],
                h["households_spanning_multiple_yearind_groups"],
            ]
        )
    out.append(
        _table(
            [
                "Source",
                "DUPERSID unique",
                "Persons",
                "Duplicated (DUID,PID)",
                "ID problems",
                "PANEL values",
                "DATAYEARY2 values",
                "Households",
                "Households with >1 (VARSTR,VARPSU)",
                "Households spanning YEARIND groups",
            ],
            rows,
        )
    )
    out.append("")
    for sid, panel in report["panels"].items():
        out.append(
            f"* {sid} household size distribution (members per household): {panel['households']['size_distribution']}"
        )
    cross = report["cross_panel"]
    out.append("")
    out.append(
        "Cross-panel structure: "
        + "; ".join(
            f"{k} = {v}"
            for k, v in cross.items()
            if k
            not in (
                "panels",
                "pooled_primary_candidate_design_structure",
                "household_key_note",
            )
        )
        + "."
    )
    out.append(f"\n{cross['household_key_note']}.\n")

    out.append("## 6. Eligibility structure (counts only)\n")
    rule_ids = list(next(iter(report["panels"].values()))["eligibility_rule_counts"])
    out.append(
        _table(
            ["Rule", *report["panels"].keys()],
            [
                [
                    r,
                    *[
                        p["eligibility_rule_counts"][r]
                        for p in report["panels"].values()
                    ],
                ]
                for r in rule_ids
            ],
        )
    )
    out.append("\nLONGWT class by YEARIND and ALL5RDS (record counts):\n")
    for sid, panel in report["panels"].items():
        rows = [
            [
                k,
                *[
                    v[c]
                    for c in ("positive", "zero", "reserved_or_negative", "unparseable")
                ],
            ]
            for k, v in panel["longwt_class_by_yearind_and_all5rds"].items()
        ]
        out.append(f"**{sid}**\n")
        out.append(
            _table(
                [
                    "YEARIND | ALL5RDS",
                    "LONGWT>0",
                    "LONGWT=0",
                    "reserved/negative",
                    "unparseable",
                ],
                rows,
            )
        )
        out.append("")
    out.append(
        "Weight population totals (millions; design diagnostic, not an outcome):\n"
    )
    rows = []
    for sid, panel in report["panels"].items():
        rows.append(
            [
                sid,
                panel["weight_population_totals_millions"],
                panel["documented_weighted_all5rds_millions"],
            ]
        )
    out.append(
        _table(
            [
                "Source",
                "Sum of LONGWT (millions) by group",
                "Documented ALL5RDS=1 estimate (millions)",
            ],
            rows,
        )
    )
    out.append("")

    out.append(
        "Private-coverage flags among YEARIND=1 records (coverage structure for the secondary-outcome population definition; not an expenditure statistic):\n"
    )
    for sid, panel in report["panels"].items():
        out.append(f"* {sid}: {panel['private_coverage_transition_counts_yearind1']}")
    out.append("")
    out.append("## 7. Outcome applicability and accounting identities\n")
    out.append(
        "Applicability = records whose field carries no documented reserved code; this does not separate zero from positive values.\n"
    )
    rows = []
    for sid, panel in report["panels"].items():
        for name in ("TOTEXPY1", "TOTEXPY2", "TOTPRVY1", "TOTPRVY2"):
            e = panel["expenditure_fields"][name]
            rows.append(
                [
                    sid,
                    name,
                    e["applicable"],
                    e["reserved_code_counts"],
                    e["undocumented_negative_values"],
                    e["unparseable"],
                ]
            )
    out.append(
        _table(
            [
                "Source",
                "Field",
                "Applicable",
                "Reserved codes (counts)",
                "Undocumented negatives",
                "Unparseable",
            ],
            rows,
        )
    )
    out.append("\nApplicability of the totals by YEARIND group:\n")
    for sid, panel in report["panels"].items():
        rows = [[k, v] for k, v in panel["outcome_applicability_by_yearind"].items()]
        out.append(f"**{sid}**\n")
        out.append(_table(["Field | YEARIND", "Counts"], rows))
        out.append("")
    out.append("Accounting identities (aggregate discrepancy diagnostics only):\n")
    rows = []
    for sid, panel in report["panels"].items():
        for ident, t in panel["accounting_identities"].items():
            rows.append(
                [
                    sid,
                    ident,
                    t["checked"],
                    t["skipped_all_reserved"],
                    t["inconsistent_applicability"],
                    t["discrepant_records"],
                    t["discrepant_abs_gt_1_dollar"],
                    t["max_abs_discrepancy_dollars"],
                ]
            )
    out.append(
        _table(
            [
                "Source",
                "Identity",
                "Checked",
                "All reserved (skipped)",
                "Mixed applicability",
                "Records with discrepancy",
                "Abs discrepancy > $1",
                "Max abs discrepancy ($)",
            ],
            rows,
        )
    )
    out.append("")

    out.append("## 8. Survey design structure (counts)\n")
    rows = []
    for sid, panel in report["panels"].items():
        for grp, d in panel["design_structure"].items():
            rows.append(
                [
                    sid,
                    grp,
                    d["strata"],
                    d["psus"],
                    d["strata_with_1_psu"],
                    d["strata_with_2_psus"],
                    d["strata_with_3_or_more_psus"],
                ]
            )
    pooled = cross.get("pooled_primary_candidate_design_structure")
    if pooled:
        rows.append(
            [
                "pooled",
                "primary candidate (YEARIND=1, LONGWT>0)",
                pooled["strata"],
                pooled["psus"],
                pooled["strata_with_1_psu"],
                pooled["strata_with_2_psus"],
                pooled["strata_with_3_or_more_psus"],
            ]
        )
    out.append(
        _table(
            [
                "Source",
                "Group",
                "Strata",
                "PSUs",
                "Strata with 1 PSU",
                "with 2",
                "with 3+",
            ],
            rows,
        )
    )
    out.append("")

    out.append("## 9. Layout and harmonization checks (documentation only)\n")
    lab = report["layout_checks"]["year_label_consistency"]
    out.append(
        "Year digits in Y1/Y2 variable labels versus the panel's calendar years: "
        + ", ".join(f"{k}: {v}" for k, v in lab.items())
        + ".\n"
    )
    har = report["layout_checks"]["cross_panel_harmonization_of_registered_variables"]
    out.append(
        f"Registered variables checked across HC-244/HC-252/HC-257: {har['variables_checked']}; "
        f"missing in some panel: {len(har['missing_in_some_panel'])}; width differs: {len(har['width_differs'])}; "
        f"decimals differ: {len(har['decimals_differ'])}; character flag differs: {len(har['character_flag_differs'])}; "
        f"documented reserved codes differ: {len(har['documented_reserved_codes_differ'])}.\n"
    )
    for name, codes in har["documented_reserved_codes_detail"].items():
        out.append(f"* documented reserved codes for {name}: {codes}")
    out.append("")
    if har["width_differs"]:
        out.append(
            "Variables whose field width differs between panels (same name; parsed with each panel's own layout): "
            + ", ".join(har["width_differs"])
            + ".\n"
        )

    out.append("## 10. Holdout seal\n")
    for sid, ev in report["holdout_seal"].items():
        out.append(f"**{sid}** ({ev['role']})\n")
        out.append(
            f"* archive SHA-256 and size match the Phase 2A pin: {ev['archive_sha256_matches_pin']} / {ev['archive_size_matches_pin']}"
        )
        out.append(
            f"* archive last modified {ev['archive_last_modified_utc']} (first retrieved {ev['archive_first_retrieved_at_utc']})"
        )
        out.append(
            f"* extracted data-like files: {ev['extracted_data_like_files'] or 'none'}; extracted directories: {ev['extracted_directories'] or 'none'}"
        )
        out.append(
            f"* member listing this phase: {ev['member_listing_performed_this_phase']}; extraction: {ev['member_extraction_performed']}; records parsed: {ev['records_parsed']}"
        )
        out.append(f"* access probes: {ev['access_probes']}\n")
    out.append(f"Privacy scan: {report['privacy_scan']}.\n")
    return "\n".join(out) + "\n"
