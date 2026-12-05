"""Supplementary engineering reconciliation of Phase 4B execution accounting.

Nothing here refits or changes an accepted Phase 4B empirical result.  It documents
how the execution accounting was reconstructed and which values cannot be recovered:

* per-scenario and per-family fit counts and compute seconds come from the verified
  per-unit records (``unit.json``, covered by checksummed receipts);
* wall-clock totals and the budget of each invocation come from the saved console
  logs of the three invocations (``artifacts/model_runs/*.log``), which print the
  invocation summary that Phase 4B later overwrote in ``run_manifest.json``;
* anything not recorded anywhere (for example the wall time of the first, interrupted
  primary invocation) is reported as ``None`` with a reason, never estimated.

It also verifies the reference denominator of the reported Panel 26 -> Panel 27
degradation and records which development comparisons are affected by model selection.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling import metrics, spec
from healthcare_cost.modeling.data import ModelData

UNKNOWN: Final = None


def scan_units(run_dir: Path) -> dict[str, Any]:
    """Aggregate every unit record of a run directory (no person-level content)."""
    by_scenario: dict[str, dict[str, Any]] = {}
    for unit_path in sorted(run_dir.glob("*/outer*/*/unit.json")):
        scenario = unit_path.parts[-4]
        family = unit_path.parts[-2]
        outer = int(unit_path.parts[-3].removeprefix("outer"))
        has_receipt = (unit_path.parent / "receipt.json").is_file()
        u = json.loads(unit_path.read_text("ascii"))
        sc = by_scenario.setdefault(
            scenario,
            {
                "units": 0,
                "units_with_receipt": 0,
                "failed_units": 0,
                "estimator_fits": 0,
                "preprocessor_fits": 0,
                "compute_seconds": 0.0,
                "families": defaultdict(
                    lambda: {
                        "units": 0,
                        "estimator_fits": 0,
                        "preprocessor_fits": 0,
                        "compute_seconds": 0.0,
                        "failed_units": 0,
                    }
                ),
                "outer_folds": set(),
            },
        )
        fam = sc["families"][family]
        for target in (sc, fam):
            target["units"] += 1
            target["estimator_fits"] += int(u["n_model_fits"])
            target["preprocessor_fits"] += int(u["n_preprocessor_fits"])
            target["compute_seconds"] += float(u["seconds"])
            target["failed_units"] += int(bool(u["failed"]))
        sc["units_with_receipt"] += int(has_receipt)
        sc["outer_folds"].add(outer)
    out: dict[str, Any] = {}
    for name, sc in sorted(by_scenario.items()):
        out[name] = {
            "units": sc["units"],
            "units_with_receipt": sc["units_with_receipt"],
            "failed_units": sc["failed_units"],
            "estimator_fits": sc["estimator_fits"],
            "preprocessor_fits": sc["preprocessor_fits"],
            "compute_seconds": round(sc["compute_seconds"], 1),
            "outer_folds": sorted(sc["outer_folds"]),
            "families": {
                f: {
                    k: (round(v, 1) if k == "compute_seconds" else v)
                    for k, v in d.items()
                }
                for f, d in sorted(sc["families"].items())
            },
        }
    return out


def parse_invocation_log(path: Path) -> dict[str, Any]:
    """Invocation summary printed at the end of a saved console log (``None`` if absent)."""
    if not path.is_file():
        return {"log": path.name, "available": False}
    lines = path.read_text("utf-8").splitlines()
    try:
        start = next(i for i, ln in enumerate(lines) if ln.strip() == "{")
    except StopIteration:
        return {"log": path.name, "available": True, "summary": None}
    summary = json.loads("\n".join(lines[start:]))
    return {
        "log": path.name,
        "available": True,
        "unit_lines": start - 1,
        "budget_hours": summary.get("budget_hours"),
        "wall_seconds_after_loading": summary.get("wall_seconds"),
        "timed_out": summary.get("timed_out"),
        "scenarios": {
            k: {
                "completed": v.get("completed"),
                "resumed": v.get("resumed"),
                "pending": v.get("pending"),
                "seconds": v.get("seconds"),
            }
            for k, v in summary.get("scenarios", {}).items()
        },
    }


def panel27_denominator(
    data: ModelData,
    primary: Any,
    temporal: Any,
    procedure: str = "overall",
) -> dict[str, Any]:
    """Verify the denominator of the reported Panel 26 -> Panel 27 degradation."""
    later = data.panel == data.panels[-1]
    ref, tmp = primary.procedures[procedure], temporal.procedures[procedure]
    primary_rows = ref.evaluated & later
    temporal_rows = tmp.evaluated
    same_rows = bool(np.array_equal(primary_rows, temporal_rows))
    y = data.y
    rmse_primary_panel = metrics.person_pooled_rmse(
        y[primary_rows], ref.pred[primary_rows]
    )
    rmse_temporal = metrics.person_pooled_rmse(
        y[temporal_rows], tmp.pred[temporal_rows]
    )
    rmse_primary_all = metrics.person_pooled_rmse(
        y[ref.evaluated], ref.pred[ref.evaluated]
    )
    rel = (rmse_temporal - rmse_primary_panel) / rmse_primary_panel
    return {
        "procedure": procedure,
        "later_panel": str(data.panels[-1]),
        "n_later_panel_persons": int(later.sum()),
        "temporal_evaluation_rows_equal_primary_later_panel_rows": same_rows,
        "denominator_rmse_primary_cv_restricted_to_later_panel": rmse_primary_panel,
        "numerator_rmse_temporal": rmse_temporal,
        "relative_degradation": rel,
        "reported_degradation_confirmed": bool(
            same_rows and math.isclose(round(100 * rel, 1), 2.8, abs_tol=0.051)
        ),
        "not_the_denominator": {
            "primary_cv_all_cohort_A_rmse": rmse_primary_all,
            "degradation_if_all_cohort_A_were_used_incorrectly": (
                rmse_temporal - rmse_primary_all
            )
            / rmse_primary_all,
        },
        "interpretation": (
            "The 2.8% compares the Panel 26 -> Panel 27 refit with the primary "
            "household-grouped CV predictions of the same Panel 27 persons. The two "
            "predictions of a Panel 27 person come from models with different training "
            "sets (primary: 80% of both panels; temporal: Panel 26 only), so the "
            "difference mixes a smaller, one-panel training set with a possible "
            "panel shift; it is not a strictly non-overlapping calendar-period test."
        ),
    }


SELECTION_TAXONOMY: Final[list[dict[str, str]]] = [
    {
        "comparison": "each prespecified procedure's pooled out-of-fold RMSE (traditional, actuarial, nonlinear, overall) and each standalone family",
        "status": "honest nested out-of-fold evaluation",
        "reason": "family and hyperparameters were chosen inside every outer-training partition from inner folds only; the outer fold never selected anything",
    },
    {
        "comparison": "H1, H2 and H3 contrasts between prespecified procedures",
        "status": "honest nested out-of-fold evaluation of each side; the contrast itself is descriptive",
        "reason": "both procedures are nested and defined before any result; no p-values; fold agreement is not an independent replication",
    },
    {
        "comparison": "statements such as 'ridge had the lowest pooled RMSE among single families' or 'OLS was the best procedure'",
        "status": "affected by model selection",
        "reason": "ranking models by outer-fold performance and then reporting the best one's score is a selection from the same outer results; the best score is optimistically biased and is not an honest estimate of the chosen model's future error",
    },
    {
        "comparison": "the decision to approve ridge as an additional candidate and to retain the actuarial and nonlinear procedures for Phase 5",
        "status": "informed by outer-fold results (human review)",
        "reason": "any later evaluation of those candidates on the same development folds is no longer an untouched test; only a sealed holdout can provide that, and it is not opened here",
    },
    {
        "comparison": "grid-edge selections, sensitivity-analysis deltas and fairness diagnostics",
        "status": "descriptive diagnostics on stored out-of-fold predictions",
        "reason": "no decision was based on them in Phase 4B; selection effects arise only if they are later used to choose among models",
    },
    {
        "comparison": "full-development selection and its refit predictions",
        "status": "in-sample (not an out-of-sample performance estimate)",
        "reason": "selection and refit use every development row; RMSE of those predictions measures fit, not prediction",
    },
]


def reconcile(
    root: Path,
    run_id: str,
    *,
    log_dir: Path,
    log_names: Sequence[str] = ("primary.log", "sens.log", "nominal.log"),
    data: ModelData | None = None,
    primary: Any = None,
    temporal: Any = None,
    reported: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Full reconciliation record (aggregate only)."""
    run_dir = root / "artifacts/model_runs" / run_id
    units = scan_units(run_dir)
    logs = [parse_invocation_log(log_dir / n) for n in log_names]
    log_scenarios: dict[str, list[str]] = defaultdict(list)
    wall_total = 0.0
    for lg in logs:
        if lg.get("available") and lg.get("wall_seconds_after_loading") is not None:
            wall_total += float(lg["wall_seconds_after_loading"])
        for sc in lg.get("scenarios", {}):
            log_scenarios[sc].append(lg["log"])
    rows = []
    for name, u in units.items():
        completed_in_logs = sum(
            (lg.get("scenarios", {}).get(name, {}) or {}).get("completed") or 0
            for lg in logs
        )
        resumed_in_logs = sum(
            (lg.get("scenarios", {}).get(name, {}) or {}).get("resumed") or 0
            for lg in logs
        )
        log_seconds = [
            (lg["log"], lg["scenarios"][name]["seconds"])
            for lg in logs
            if name in lg.get("scenarios", {})
        ]
        rows.append(
            {
                "scenario": name,
                "units_on_disk": u["units"],
                "units_completed_in_logged_invocations": completed_in_logs,
                "units_resumed_in_logged_invocations": resumed_in_logs,
                "units_without_logged_invocation": u["units"] - completed_in_logs,
                "estimator_fits_from_unit_records": u["estimator_fits"],
                "preprocessor_fits_from_unit_records": u["preprocessor_fits"],
                "compute_seconds_from_unit_records": u["compute_seconds"],
                "invocation_seconds_from_logs": log_seconds,
            }
        )
    result: dict[str, Any] = {
        "document": "phase4b_engineering_reconciliation",
        "scope": "execution accounting only; no accepted Phase 4B empirical result is altered, recomputed or replaced",
        "run_id": run_id,
        "sources": {
            "unit_records": "artifacts/model_runs/<run>/<scenario>/outer*/<family>/unit.json (checksummed receipts)",
            "invocation_logs": list(log_names),
            "overwritten": "artifacts/model_runs/<run>/run_manifest.json held only the last invocation (fixed file name, atomic replace)",
        },
        "units_by_scenario": units,
        "scenario_rows": rows,
        "invocations": logs,
        "wall_seconds_logged_invocations_total": round(wall_total, 1),
        "total_estimator_fits_from_unit_records": sum(
            u["estimator_fits"] for u in units.values()
        ),
        "total_compute_seconds_from_unit_records": round(
            sum(u["compute_seconds"] for u in units.values()), 1
        ),
        "recoverable": [
            "estimator and preprocessor fit counts of every unit, including both full-development scenarios",
            "compute seconds of every unit (time inside run_unit)",
            "wall seconds, budget and completed/resumed counts of the three logged invocations",
        ],
        "unavailable": [
            {
                "item": "wall time of the first, interrupted primary invocation",
                "reason": "the process ended with its shell call before writing any summary; only the units it completed (the 4 resumed by the next invocation) survive, with their compute seconds",
                "value": UNKNOWN,
            },
            {
                "item": "wall time of data loading, preflight and checksum verification",
                "reason": "wall_seconds was measured after loading",
                "value": UNKNOWN,
            },
            {
                "item": "invocation start/end timestamps and process identifiers",
                "reason": "never recorded; file modification times are filesystem metadata, not an execution record, and are not used",
                "value": UNKNOWN,
            },
            {
                "item": "the exact command line and environment of each invocation",
                "reason": "not recorded in any surviving artifact",
                "value": UNKNOWN,
            },
        ],
        "full_development": {
            name: units.get(name)
            for name in ("full_development_selection", "full_development_h1_reduced")
        },
        "selection_taxonomy": SELECTION_TAXONOMY,
        "phase5_remedy": "append-only, hash-chained, uniquely identified execution manifests (healthcare_cost.uncertainty.manifest); an interrupted invocation leaves a 'started' record without a 'finished' partner",
        "reported_phase4b_values_checked": dict(reported or {}),
    }
    if data is not None and primary is not None and temporal is not None:
        result["panel26_to_panel27_denominator"] = panel27_denominator(
            data, primary, temporal
        )
    result["families_in_roster_order"] = list(spec.TUNED_FAMILIES)
    return result


def render_markdown(rec: Mapping[str, Any]) -> str:
    lines = [
        "# Phase 4B engineering reconciliation (supplementary)",
        "",
        "> Execution accounting only. No accepted Phase 4B empirical result is altered, "
        "recomputed or replaced. Unavailable values are stated as unavailable, not estimated.",
        "",
        "## 1. Sources and what was overwritten",
        "",
        f"- Unit records: {rec['sources']['unit_records']}.",
        f"- Invocation logs: {', '.join(rec['sources']['invocation_logs'])}.",
        f"- Overwritten: {rec['sources']['overwritten']}.",
        "",
        "## 2. Reconstructed accounting by scenario",
        "",
        "| scenario | units | estimator fits | preprocessor fits | compute seconds (unit records) | invocation wall seconds (logs) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rec["scenario_rows"]:
        inv = (
            "; ".join(f"{n}: {s}" for n, s in r["invocation_seconds_from_logs"])
            or "n/a"
        )
        lines.append(
            f"| {r['scenario']} | {r['units_on_disk']} | "
            f"{r['estimator_fits_from_unit_records']} | "
            f"{r['preprocessor_fits_from_unit_records']} | "
            f"{r['compute_seconds_from_unit_records']} | {inv} |"
        )
    lines += [
        "",
        f"Total estimator fits (all scenarios, from unit records): "
        f"{rec['total_estimator_fits_from_unit_records']}; total compute seconds: "
        f"{rec['total_compute_seconds_from_unit_records']}; wall seconds of the logged "
        f"invocations: {rec['wall_seconds_logged_invocations_total']}.",
        "",
        "Full-development scenarios (previously blank in the Phase 4B table):",
        "",
        "| scenario | units | estimator fits | preprocessor fits | compute seconds |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, u in rec["full_development"].items():
        if u:
            lines.append(
                f"| {name} | {u['units']} | {u['estimator_fits']} | "
                f"{u['preprocessor_fits']} | {u['compute_seconds']} |"
            )
    lines += ["", "## 3. Logged invocations", ""]
    for lg in rec["invocations"]:
        if not lg.get("available"):
            lines.append(f"- {lg['log']}: not available.")
            continue
        lines.append(
            f"- {lg['log']}: budget {lg['budget_hours']} h, wall "
            f"{lg['wall_seconds_after_loading']} s (after loading), timed out: "
            f"{lg['timed_out']}; scenarios: "
            + ", ".join(
                f"{k} (completed {v['completed']}, resumed {v['resumed']})"
                for k, v in lg["scenarios"].items()
            )
        )
    lines += ["", "## 4. Unavailable values (not invented)", ""]
    for item in rec["unavailable"]:
        lines.append(f"- **{item['item']}**: unavailable. {item['reason']}.")
    d = rec.get("panel26_to_panel27_denominator")
    if d:
        lines += [
            "",
            "## 5. Panel 26 -> Panel 27 reference denominator",
            "",
            f"- Later panel: {d['later_panel']} ({d['n_later_panel_persons']} persons); "
            f"temporal evaluation rows equal the primary rows of that panel: "
            f"{d['temporal_evaluation_rows_equal_primary_later_panel_rows']}.",
            f"- Denominator (primary household-grouped CV, same persons, {d['procedure']} "
            f"procedure) RMSE ${d['denominator_rmse_primary_cv_restricted_to_later_panel']:,.0f}; "
            f"numerator (temporal) ${d['numerator_rmse_temporal']:,.0f}; relative "
            f"degradation {100 * d['relative_degradation']:.2f}%.",
            f"- Reported 2.8% confirmed: {d['reported_degradation_confirmed']}. Using the "
            f"all-cohort primary RMSE (${d['not_the_denominator']['primary_cv_all_cohort_A_rmse']:,.0f}) "
            f"would give {100 * d['not_the_denominator']['degradation_if_all_cohort_A_were_used_incorrectly']:.1f}% "
            "and is not the reported figure.",
            f"- {d['interpretation']}",
        ]
    lines += ["", "## 6. Which development comparisons are selection-affected", ""]
    lines += [
        "| comparison | status | reason |",
        "| --- | --- | --- |",
    ]
    for t in rec["selection_taxonomy"]:
        lines.append(f"| {t['comparison']} | {t['status']} | {t['reason']} |")
    lines += [
        "",
        "Nested out-of-fold evaluation of a prespecified procedure is honest because every "
        "choice made for an outer fold used only that fold's training partition. It is not "
        "automatically equivalent to evaluating a model that was *chosen* by looking at the "
        "same outer-fold results.",
        "",
        "## 7. Remedy for Phase 5",
        "",
        rec["phase5_remedy"] + ".",
        "",
    ]
    return "\n".join(lines)
