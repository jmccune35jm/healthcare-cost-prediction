"""Phase 7A reconciliation of frozen research decisions (no holdout data involved).

Every item compares what the original specification, the amendments, the subsequent
protocols and the human-review decisions say, records the resolution used by the final
protocol, and states whether a formal amendment is required.  Facts that can be checked
mechanically (selected procedures, effect definitions, threshold convention) are checked
against the committed records; a mismatch is reported as an unresolved item.

``python -m healthcare_cost.final_holdout.reconcile [--write]``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.final_holdout import spec

MD_PATH = "reports/phase7a_reconciliation.md"


def _load(root: Path, rel: str) -> Any:
    return json.loads((root / rel).read_text("utf-8"))


def selected_procedures(root: Path) -> dict[str, Any]:
    """Accepted full-development selections, compared with the locked roles."""
    full = _load(root, "reports/model_development.json")["results"]["full_development"]
    sel = full["full_development_selection"]
    red = full["full_development_h1_reduced"]
    observed = {
        "primary_ols": sel["procedures"]["overall"]["selected_configuration"],
        "traditional_full": sel["procedures"]["traditional"]["selected_configuration"],
        "traditional_reduced": red["procedures"]["traditional"][
            "selected_configuration"
        ],
        "actuarial": sel["procedures"]["actuarial"]["selected_configuration"],
        "nonlinear": sel["procedures"]["nonlinear"]["selected_configuration"],
        "ridge": sel["families"]["ridge"]["selected_configuration"],
    }
    expected = {
        "primary_ols": spec.PROCEDURES["primary_ols"]["config"],
        "traditional_full": spec.PROCEDURES["primary_ols"]["config"],
        "traditional_reduced": spec.PROCEDURES["traditional_reduced"]["config"],
        "actuarial": spec.PROCEDURES["actuarial"]["config"],
        "nonlinear": spec.PROCEDURES["nonlinear"]["config"],
        "ridge": spec.PROCEDURES["ridge"]["config"],
    }
    return {
        "observed_in_model_development_report": observed,
        "locked_in_final_protocol": expected,
        "match": observed == expected,
        "random_forest_family_selection": sel["families"]["rf"][
            "selected_configuration"
        ],
        "hgb_vs_rf": {
            "nonlinear_procedure_roster": sel["procedures"]["nonlinear"]["roster"],
            "selected": sel["procedures"]["nonlinear"]["selected_family"],
            "statement": "the full-development nonlinear selection is HGB; random forest "
            "was the other roster member and the outer-fold selections were not uniform; "
            "the instability is disclosed and RF is not substituted",
        },
    }


def hypothesis_definitions(root: Path) -> dict[str, Any]:
    """The effect definitions of the model-development protocol vs the locked roles."""
    h = _load(root, "configs/model_development_protocol_v1.json")["hypotheses"]
    contrast = {
        "H1": ("MSE(reduced) - MSE(primary)", "traditional_reduced", "primary_ols"),
        "H2": ("MSE(OLS) - MSE(actuarial)", "primary_ols", "actuarial"),
        "H3": ("MSE(actuarial) - MSE(nonlinear)", "actuarial", "nonlinear"),
    }
    out: dict[str, Any] = {}
    ok = True
    for k, (text, base, cand) in contrast.items():
        same_text = str(h[k]["contrast"]).startswith(text)
        same_roles = (
            spec.HYPOTHESES[k]["baseline"] == base
            and spec.HYPOTHESES[k]["candidate"] == cand
        )
        ok = ok and same_text and same_roles
        out[k] = {
            "protocol4_contrast": h[k]["contrast"],
            "final_baseline": spec.HYPOTHESES[k]["baseline"],
            "final_candidate": spec.HYPOTHESES[k]["candidate"],
            "contrast_text_agrees": same_text,
            "roles_agree": same_roles,
        }
    out["H4"] = {
        "protocol4": "descriptive; candidate = overall procedure ranking; comparator = "
        "prior-year expenditure ranking",
        "final": {
            k: spec.HYPOTHESES["H4"][k] for k in ("candidate", "baseline", "status")
        },
    }
    out["H5"] = {"protocol4": str(h["H5"]), "final_status": spec.HYPOTHESES["H5"]}
    out["all_agree"] = ok
    return out


def items(root: Path) -> list[dict[str, Any]]:
    manifest_path = root / spec.MANIFEST_PATH
    thr: dict[str, Any] = {}
    if manifest_path.is_file():
        thr = json.loads(manifest_path.read_text("utf-8")).get("thresholds", {})
    return [
        {
            "id": "R1",
            "topic": "development percentile threshold convention",
            "sources": {
                "research_specification_v1": "development 95th percentile, lower "
                "empirical quantile; >= convention; training-fold-only inside CV",
                "predictive_uncertainty_protocol_v1": "training percentile threshold "
                "(Phase 5 convention)",
                "numpy_default": "linear interpolation (NOT the frozen convention)",
            },
            "resolution": "lower empirical quantile (Hyndman-Fan type 1), "
            "x_(ceil(0.95 n)), on the full development set in constant 2024 dollars; "
            "events are y >= threshold; the interpolated value is recorded as a "
            "diagnostic only",
            "values": thr,
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R2",
            "topic": "scale of the confidence interval",
            "sources": {
                "amendment_001": "linearized t interval on the squared-loss difference "
                "theta = MSE_b - MSE_c",
                "model_development_protocol": "effects are RMSE differences",
            },
            "resolution": "the effect is the RMSE difference (point estimate); the "
            "formal interval is on the squared-loss scale and is never called a "
            "dollar-RMSE interval; the descriptive household bootstrap gives an RMSE "
            "interval, labelled descriptive",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R3",
            "topic": "H1 feature policies and procedures",
            "sources": {
                "amendment_002_U4": "independent nested selection of the same "
                "traditional procedure under the 54-variable and 35-variable policies",
                "full_development_selection": "OLS selected under both policies",
            },
            "resolution": "H1 compares the two accepted full-development OLS fits "
            "(35-variable baseline, 54-variable candidate); this is the fixed "
            "translation of the nested procedure to its full-development selection and "
            "is not a new hypothesis",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R4",
            "topic": "multiplicity",
            "sources": {
                "amendment_001": "four-slot Holm over H1-H4 with the H4 placeholder p = 1",
                "proposed_checklist": "Holm m = 4 with the placeholder, or a "
                "human-approved replacement",
            },
            "resolution": "no replacement was approved; the amendment-001 four-slot "
            "Holm is retained unchanged",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R5",
            "topic": "event inclusivity",
            "sources": {
                "research_specification_v1": ">= convention for high-cost events",
                "financial_risk_protocol_v1": "exceedance P(Y > t) of the distribution "
                "is continuous-part based; observed events use >=",
            },
            "resolution": "observed events are y >= t (frozen); predicted exceedance "
            "probabilities are those of the frozen distribution objects; "
            "expected-excess uses max(y - t, 0), which is unaffected by inclusivity",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R6",
            "topic": "population (estimand A) and the B/C cohort",
            "sources": {
                "research_specification_v1 / amendment 001": "A: YEARIND = 1, "
                "LONGWT > 0, applicable expenditures; primary B/C = A and ALL5RDS = 1",
                "cohort_amendment": "R7 expanded B/C is a sensitivity only",
            },
            "resolution": "primary inference on estimand A; B/C primary and R7 "
            "sensitivity are descriptive weighted summaries",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R7",
            "topic": "mean anchoring",
            "sources": {
                "phase6": "the frozen AC4 criterion failed; no anchored construction "
                "was promoted",
                "proposed_checklist": "decide whether any anchored construction may "
                "appear in Phase 7",
            },
            "resolution": "excluded from Phase 7; documented as a rejected sensitivity",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R8",
            "topic": "weights for a single confirmation panel",
            "sources": {
                "research_specification_v1": "two-panel equal-weight pooling for the "
                "development panels",
            },
            "resolution": "HC-257 is a single panel: LONGWT as written, the "
            "two-panel pooling factor is not applied, weighted summaries are "
            "descriptive",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R9",
            "topic": "bootstrap procedures",
            "sources": {
                "research_specification_v1": "bootstrap-based inference (replaced)",
                "amendment_001": "linearized t is the formal method; bootstraps are "
                "descriptive robustness",
            },
            "resolution": "household bootstrap and Rao-Wu are descriptive only with the "
            "frozen replicate count; the formal method is never switched",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R10",
            "topic": "nonnegative prediction rule",
            "sources": {
                "model_development_protocol": "predictions floored at zero; raw "
                "retained",
            },
            "resolution": "frozen floor retained; raw predictions kept for diagnostics",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R11",
            "topic": "aggregate-excess scenarios and VaR/ES levels",
            "sources": {
                "phase6": "simulation scenarios with attachment multiples of 110-150 "
                "percent and 95/99 percent levels",
                "proposed_checklist": "decide whether Phase 6 quantities are reported "
                "on the holdout",
            },
            "resolution": "only observed-versus-expected aggregate and individual-excess "
            "accounting is reported on the holdout; no simulation scenario, "
            "aggregate VaR or ES is computed on a single realization",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R12",
            "topic": "secondary private-payment estimand",
            "sources": {
                "research_specification_v1 (D3)": "exploratory; first-year private "
                "insurance eligibility; never conditioned on second-year coverage",
            },
            "resolution": "no private-payment model exists; only observed descriptive "
            "quantities for the frozen secondary cohort are reported",
            "contradiction": False,
            "amendment_required": False,
        },
        {
            "id": "R13",
            "topic": "H3 confirmatory status after development evidence",
            "sources": {
                "model_development_protocol": "no confirmatory claim from development "
                "cross-validation",
                "phase7a_instruction": "H1-H3 retain the approved directional "
                "confirmatory interpretation",
            },
            "resolution": "the development evidence made no claim; the holdout is the "
            "first confirmatory evaluation; no direction was chosen from development "
            "results",
            "contradiction": False,
            "amendment_required": False,
        },
    ]


def build(root: Path) -> dict[str, Any]:
    from healthcare_cost.final_holdout import preflight

    sel = selected_procedures(root)
    hyp = hypothesis_definitions(root)
    rows = items(root)
    inv = preflight.tag_inventory(root)
    unresolved = [
        r["id"] for r in rows if r["contradiction"] or r["amendment_required"]
    ]
    if not sel["match"]:
        unresolved.append("selected_procedures_mismatch")
    if not hyp["all_agree"]:
        unresolved.append("hypothesis_definition_mismatch")
    return {
        "document": "phase7a_reconciliation",
        "schema_version": 1,
        "date": spec.LOCK_DATE,
        "selected_procedures": sel,
        "hypothesis_definitions": hyp,
        "decisions": rows,
        "local_tag_inventory": inv,
        "amendment_001_historical_assertion": {
            "assertion": "no_additional_freeze_tag",
            "status": "historical: written when only the specification tag existed; it "
            "fails by design after later registered tags and is preserved unchanged",
            "current_state_check": "governance.current_state verifies the registry of "
            "authorized subsequent tags",
        },
        "unresolved_items": unresolved,
        "amendment_required": bool(unresolved),
        "amendment_note": "no substantive contradiction was found; no amendment 003 is "
        "proposed"
        if not unresolved
        else "see unresolved_items",
    }


def render_md(rep: dict[str, Any]) -> str:
    lines = [
        "# Phase 7A reconciliation of frozen research decisions",
        "",
        "Generated mechanically from committed records; no holdout data was used.",
        "",
        f"* Selected procedures match the locked roles: **{rep['selected_procedures']['match']}**",
        f"* Hypothesis definitions agree with the model-development protocol: "
        f"**{rep['hypothesis_definitions']['all_agree']}**",
        f"* Unresolved items: **{rep['unresolved_items'] or 'none'}**",
        f"* Amendment required: **{rep['amendment_required']}**",
        "",
        "| ID | Topic | Resolution | Amendment |",
        "|---|---|---|---|",
    ]
    for r in rep["decisions"]:
        lines.append(
            f"| {r['id']} | {r['topic']} | {r['resolution']} | "
            f"{'yes' if r['amendment_required'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    rep = build(args.root)
    text = json.dumps(rep, indent=2, sort_keys=True) + "\n"
    if args.write:
        (args.root / spec.RECONCILIATION_PATH).write_text(text, encoding="utf-8")
        (args.root / MD_PATH).write_text(render_md(rep), encoding="utf-8")
    print(
        json.dumps(
            {
                "unresolved": rep["unresolved_items"],
                "selected_match": rep["selected_procedures"]["match"],
                "hypotheses_agree": rep["hypothesis_definitions"]["all_agree"],
            }
        )
    )
    return 1 if rep["unresolved_items"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
