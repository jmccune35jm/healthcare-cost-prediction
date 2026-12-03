"""The exploratory-analysis protocol: a locked, digest-protected pre-analysis record.

``configs/exploratory_analysis_protocol.json`` is written and committed **before**
any empirical summary is computed.  It records the authorized panels, cohort
definitions, monetary units, statistics, feature policies, missingness conventions,
plotting and disclosure rules, survey weighting, randomness (none), output
locations and prohibited activities, together with a canonical digest and a digest
of the analysis code.  The runner refuses to produce a report if the protocol digest
does not verify.

The analysis is exploratory.  The protocol does not change any frozen hypothesis or
primary feature policy; proposed changes go to a separate review document.

Commands::

    python -m healthcare_cost.analysis.protocol build      # writes the protocol once
    python -m healthcare_cost.analysis.protocol verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.analysis import (
    associations,
    diagnostics,
    disclosure,
    report,
    summaries,
)
from healthcare_cost.analysis import weighted as weighted_mod
from healthcare_cost.analysis.dynamics import RANK_FRACTIONS
from healthcare_cost.data import dev_frame
from healthcare_cost.data import specification as spec_mod
from healthcare_cost.evaluation import high_cost
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si

PROTOCOL_PATH: Final = "configs/exploratory_analysis_protocol.json"
ADDENDUM_PATH: Final = "configs/exploratory_analysis_protocol_addendum_001.json"
CODE_GLOBS: Final = (
    "src/healthcare_cost/analysis/*.py",
    "src/healthcare_cost/data/dev_frame.py",
)
LOCK_DATE: Final = "2026-12-02"
PROHIBITED: Final = (
    "fitting any predictive model",
    "hyperparameter search or tuning",
    "any access to HC-257 (extract, parse, inspect, summarize), or building a holdout feature pipeline",
    "inspecting Panel 28 or any panel other than HC-244 and HC-252",
    "simulating future portfolios",
    "starting Phase 4",
    "printing person-level records or identifiers",
    "reporting individual maxima or any quantile above the 99th percentile",
    "reporting cells with fewer than 11 persons",
    "supervised or outcome-informed feature selection or construction",
    "changing frozen hypotheses, thresholds or primary feature policies on the basis of observed associations",
    "causal or discrimination claims",
    "treating retrospective cohorts as prospective forecasts",
    "downloading HC-225, HC-234 or HC-036",
    "modifying the consumer-credit-risk repository",
)


class ProtocolError(ValueError):
    """The protocol is missing, altered or inconsistent with the code."""


def code_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for pattern in CODE_GLOBS:
        files += sorted(root.glob(pattern))
    return files


def analysis_code_digest(root: Path) -> tuple[str, dict[str, str]]:
    """Digest of every analysis source file (path-sorted), and per-file hashes."""
    hashes = {str(f.relative_to(root)): si.file_sha256(f) for f in code_files(root)}
    text = json.dumps(hashes, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("ascii")).hexdigest(), hashes


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    )
    return out.stdout.strip()


def build_protocol(root: Path) -> dict[str, Any]:
    """Assemble the protocol from the code's own constants (so they cannot drift)."""
    digest, hashes = analysis_code_digest(root)
    approved = json.loads((root / aa.APPROVED_PATH).read_text(encoding="utf-8"))
    dirty = _git(root, "status", "--porcelain", "--", "src", "tests", "pyproject.toml")
    if dirty:
        raise ProtocolError("commit the analysis code before locking the protocol")
    doc: dict[str, Any] = {
        "document": "exploratory_analysis_protocol",
        "schema_version": 1,
        "status": "LOCKED_BEFORE_EMPIRICAL_ANALYSIS",
        "nature": "exploratory and retrospective; not confirmatory; freezes nothing",
        "locked_on": LOCK_DATE,
        "governing_records": {
            "specification_digest_sha256": si.FROZEN_V1_DIGEST,
            "specification_tag": si.FREEZE_TAG,
            "amendment_digest_sha256": approved["integrity"]["amendment_digest_sha256"],
            "amendment_tag": aa.AMENDMENT_TAG,
            "frozen_hypotheses": "unchanged (H1-H3 formal under amendment 001 conditions, H4 descriptive); none is tested here",
        },
        "authorized_development_panels": {
            sid: {"panel": panel, "years": list(years)}
            for sid, panel, years in (
                ("HC-244", 26, (2021, 2022)),
                ("HC-252", 27, (2022, 2023)),
            )
        },
        "sealed_holdout": {
            "source": dev_frame.HOLDOUT_SOURCE,
            "status": "sealed; default-deny; never opened, parsed, inspected or summarized",
            "development_pipeline_refuses": "any source outside the two authorized panels",
        },
        "cohorts": {
            "A": "YEARIND == 1 and LONGWT > 0 and TOTEXPY1, TOTEXPY2 applicable (unweighted observed sample)",
            "primary_BC": "A and ALL5RDS == 1 (amended estimands B and C)",
            "R7_sensitivity": "A and (ALL5RDS == 1 or (DIED == 1 and YEARIND == 1))",
            "A_not_BC": "A and not primary B/C (common-population stratum)",
            "secondary_payer": "base cohort and PRVEVY1 == 1 and TOTPRVY2 applicable; coverage loss retained",
            "pooled_observed_sample": "concatenation of both panels' persons; NOT an equal-panel weighted statistic",
        },
        "monetary_units": {
            "primary": "constant 2024 US dollars: amount x I_2024 / I_t, t = the variable's own reference calendar year (BEA DHLTRG health Fisher index in configs/price_index.json)",
            "sensitivity": "nominal dollars",
            "never_adjusted": "counts, scores, categories, weights, design codes",
            "arithmetic": "Decimal conversion, stored as float64",
        },
        "reserved_code_convention": {
            "source": "the panel's own SAS layout (documented codes per variable)",
            "structural_inapplicable": sorted(dev_frame.STRUCTURAL_CODES),
            "ordinary_item_missing": sorted(dev_frame.ITEM_MISSING_CODES),
            "undocumented_negative": "kept as a legitimate value (e.g. negative family income) and counted",
            "parse_failure_code": dev_frame.PARSE_FAILURE,
            "no_imputation": True,
        },
        "statistics": {
            "quantile_levels": list(summaries.QUANTILE_LEVELS),
            "quantile_method": "linear interpolation (NumPy type 7); thresholds use the lower empirical quantile",
            "moments": "sd ddof=1; skewness and excess kurtosis biased moment estimators, n >= 100",
            "fixed_high_cost_thresholds_constant_2024": [
                int(t) for t in high_cost.FIXED_THRESHOLDS_CONSTANT_2024
            ],
            "development_percentile": "95th, lower empirical, labelled exploratory (not the frozen threshold)",
            "top_fractions": list(summaries.TOP_FRACTIONS),
            "ranking_fractions": list(RANK_FRACTIONS),
            "ranking_tie_rule": "ascending original index",
            "risk_levels": list(summaries.RISK_LEVELS),
            "transitions": "2x2 per fixed threshold plus within-year development 95th percentile",
            "baseline_groups": "zero, deciles of positive year-1 expenditure, top 5% and 1% overall",
            "associations": {
                "topics": {k: list(v) for k, v in associations.TOPICS.items()},
                "health_status": list(associations.HEALTH_STATUS),
                "insurance": list(associations.INSURANCE),
                "no_hypothesis_tests": True,
            },
            "feature_diagnostics": {
                "near_constant_top_share": diagnostics.NEAR_CONSTANT_SHARE,
                "correlation_flag": diagnostics.CORRELATION_FLAG,
                "accounting_identity_tolerance_dollars": diagnostics.IDENTITY_TOLERANCE,
                "service_components": list(diagnostics.SERVICE_COMPONENTS),
                "registered_sources": list(diagnostics.REGISTERED_SOURCES),
                "nominal_categoricals_excluded_from_vif": list(
                    diagnostics.NOMINAL_CATEGORICAL
                ),
            },
            "weighted_concentration": "not implemented",
        },
        "feature_policies": {
            "evaluated": list(dev_frame.FEATURE_POLICIES),
            "fairness_audit": "audit stratification only; never a feature matrix",
            "primary_unchanged": True,
            "source": "configs/variable_registry.json",
        },
        "missingness_conventions": "structural / item-missing / valid (valid zero reported separately); no inference about selection-bias direction",
        "survey_weighting": {
            "primary_cohort": "primary B/C",
            "estimators": [
                "equal-panel weighted mean (B)",
                "composite total (A)",
                "composite-ratio mean (descriptive)",
            ],
            "variance_or_inference": "none (descriptive only)",
            "composite_total_note": "not a single-calendar-year national estimate",
            "weights": "LONGWT",
            "design_labels": "(VARSTR, VARPSU) shared across panels",
        },
        "random_seeds": {
            "random_number_generators_used": False,
            "note": "the analysis is fully deterministic; no seeds exist",
        },
        "plotting_conventions": {
            "backend": "Agg",
            "figures": list(report.FIGURE_NAMES),
            "rendered_from": "the aggregate report only",
            "zero_handling": "labelled in every figure",
            "tails": "truncated where fewer than 11 persons remain; limit rounded down to 2 significant digits",
        },
        "output_locations": {
            "report_json": "reports/exploratory_analysis.json",
            "report_markdown": "reports/exploratory_analysis.md",
            "figures": "reports/figures/",
            "notebook": "notebooks/01_exploratory_analysis.ipynb",
            "person_level_data": "memory only; never written",
            "matplotlib_config": "artifacts/mplconfig (git-ignored)",
        },
        "disclosure_restrictions": {
            "min_cell": disclosure.MIN_CELL,
            "max_quantile": disclosure.MAX_QUANTILE,
            "quantile_rule": "report q only if n(1-q) >= 11",
            "no_maxima_or_minima": True,
            "complementary_suppression": "applied to count tables with displayed margins",
            "automatic_audit": "disclosure.audit_report on the finished report",
        },
        "prohibited_activities": list(PROHIBITED),
        "change_control": "any proposed change to frozen hypotheses, thresholds or primary feature policies is documented separately for human review (docs/phase3_proposed_decisions.md)",
        "code_reference": {
            "analysis_code_digest_sha256": digest,
            "files": hashes,
            "code_commit": _git(root, "rev-parse", "HEAD"),
            "code_commit_note": "the commit immediately before the protocol commit",
        },
    }
    doc["integrity"] = {
        "protocol_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON (sorted keys, compact separators, ascii) excluding 'integrity'",
    }
    return doc


def load_protocol(root: Path) -> dict[str, Any]:
    path = root / PROTOCOL_PATH
    if not path.is_file():
        raise ProtocolError(f"protocol not found: {PROTOCOL_PATH}")
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def verify_protocol(
    root: Path, *, check_code: bool = True, doc: dict[str, Any] | None = None
) -> list[str]:
    """Problems with the protocol (empty list when it verifies)."""
    d = doc if doc is not None else load_protocol(root)
    problems: list[str] = []
    if d.get("integrity", {}).get(
        "protocol_digest_sha256"
    ) != spec_mod.canonical_digest(d):
        problems.append("protocol digest does not recompute")
    if sorted(d.get("authorized_development_panels", {})) != sorted(
        dev_frame.DEV_SOURCES
    ):
        problems.append("authorized panels differ from the development panels")
    if dev_frame.HOLDOUT_SOURCE in d.get("authorized_development_panels", {}):
        problems.append("holdout listed as authorized")
    if d.get("random_seeds", {}).get("random_number_generators_used") is not False:
        problems.append("randomness declaration changed")
    if d.get("disclosure_restrictions", {}).get("min_cell") != disclosure.MIN_CELL:
        problems.append("minimum cell size differs from the code")
    if d.get("plotting_conventions", {}).get("figures") != list(report.FIGURE_NAMES):
        problems.append("figure list differs from the code")
    if d.get("statistics", {}).get("quantile_levels") != list(
        summaries.QUANTILE_LEVELS
    ):
        problems.append("quantile levels differ from the code")
    if d.get("statistics", {}).get("fixed_high_cost_thresholds_constant_2024") != [
        int(t) for t in high_cost.FIXED_THRESHOLDS_CONSTANT_2024
    ]:
        problems.append("fixed thresholds differ from the frozen thresholds")
    if (
        d.get("governing_records", {}).get("specification_digest_sha256")
        != si.FROZEN_V1_DIGEST
    ):
        problems.append("specification digest differs from the frozen digest")
    if list(d.get("prohibited_activities", [])) != list(PROHIBITED):
        problems.append("prohibited-activity list changed")
    if weighted_mod.THRESHOLDS != high_cost.FIXED_THRESHOLDS_CONSTANT_2024:
        problems.append("weighted thresholds differ from the frozen thresholds")
    if check_code:
        status = code_lock_status(root, doc=d)
        if not status["matches"]:
            problems.append("analysis code changed since the protocol was locked")
        problems += status["problems"]
    return problems


def load_addendum(root: Path) -> dict[str, Any] | None:
    path = root / ADDENDUM_PATH
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def code_lock_status(
    root: Path, *, doc: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Does the analysis code match the locked protocol (or its disclosed addendum)?

    The protocol itself is immutable.  A single disclosed addendum may record a
    code change made before any empirical result existed; it must chain to the
    protocol digest, carry its own digest and declare that no result had been seen.
    """
    d = doc if doc is not None else load_protocol(root)
    digest, _ = analysis_code_digest(root)
    locked = d.get("code_reference", {}).get("analysis_code_digest_sha256")
    if digest == locked:
        return {"matches": True, "locked_by": "protocol", "problems": []}
    add = load_addendum(root)
    problems: list[str] = []
    if add is None:
        return {"matches": False, "locked_by": None, "problems": problems}
    if add.get("integrity", {}).get(
        "addendum_digest_sha256"
    ) != spec_mod.canonical_digest(add):
        problems.append("addendum digest does not recompute")
    if add.get("protocol_digest_sha256") != d.get("integrity", {}).get(
        "protocol_digest_sha256"
    ):
        problems.append("addendum does not chain to the locked protocol")
    if add.get("previous_code_digest_sha256") != locked:
        problems.append("addendum does not start from the locked code digest")
    if add.get("no_empirical_result_computed_before_addendum") is not True:
        problems.append("addendum does not declare that no result had been seen")
    matches = not problems and add.get("analysis_code_digest_sha256") == digest
    return {
        "matches": bool(matches),
        "locked_by": "addendum_001" if matches else None,
        "problems": problems,
    }


def build_addendum(root: Path, reason: str, changed: list[str]) -> dict[str, Any]:
    """Record a pre-result code change (e.g. a defect found by the output audit)."""
    d = load_protocol(root)
    digest, hashes = analysis_code_digest(root)
    dirty = _git(root, "status", "--porcelain", "--", "src", "tests", "pyproject.toml")
    if dirty:
        raise ProtocolError("commit the analysis code before recording the addendum")
    doc: dict[str, Any] = {
        "document": "exploratory_analysis_protocol_addendum",
        "number": 1,
        "protocol_digest_sha256": d["integrity"]["protocol_digest_sha256"],
        "previous_code_digest_sha256": d["code_reference"][
            "analysis_code_digest_sha256"
        ],
        "reason": reason,
        "changed_files": changed,
        "scope": "output-disclosure audit only; no statistic, estimator, cohort, threshold or policy changed",
        "no_empirical_result_computed_before_addendum": True,
        "analysis_code_digest_sha256": digest,
        "files": hashes,
        "code_commit": _git(root, "rev-parse", "HEAD"),
    }
    doc["integrity"] = {
        "addendum_digest_sha256": spec_mod.canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON excluding 'integrity'",
    }
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "verify", "addendum"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, default=Path("."))
        if name == "addendum":
            p.add_argument("--reason", required=True)
            p.add_argument("--changed", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "build":
        target = args.root / PROTOCOL_PATH
        if target.exists():
            raise SystemExit("refusing to overwrite a locked protocol")
        doc = build_protocol(args.root)
        target.write_text(
            json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(doc["integrity"]["protocol_digest_sha256"])
        return 0
    if args.command == "addendum":
        target = args.root / ADDENDUM_PATH
        if target.exists():
            raise SystemExit("refusing to overwrite an addendum")
        add = build_addendum(args.root, args.reason, args.changed)
        target.write_text(
            json.dumps(add, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(add["integrity"]["addendum_digest_sha256"])
        return 0
    problems = verify_protocol(args.root)
    for p in problems:
        print(f"[FAIL] {p}")
    print("protocol verifies" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
