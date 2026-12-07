"""Phase 7B-R3 command line: evidence, reports, protocol, template and verification.

Everything here reads committed files and the read-only receipts only; the HC-257 records
are never opened.  ``freeze`` and ``authorize`` exist for the later human step: they refuse
without every approval field and are never run by the preparation work.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.final_holdout import (
    protocol,
    r1_executor,
    r3_executor,
    r3_protocol,
    receipts,
    spec,
)

ROOT = Path(__file__).resolve().parents[3]
# modules whose bytes define the scientific path (all frozen identities and dependencies)
SCIENTIFIC_DIRS = (
    "src/healthcare_cost/modeling",
    "src/healthcare_cost/preprocessing",
    "src/healthcare_cost/analysis",
    "src/healthcare_cost/data",
)
FROZEN_IDENTITY_MODULES = tuple(
    f"{protocol.CODE_DIR}/{m}.py" for m in protocol.CORRECTED_EXECUTOR_MODULES
)


def _write(root: Path, rel: str, doc: Any) -> None:
    (root / rel).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", "utf-8")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()


def build_structural_review(root: Path) -> dict[str, Any]:
    synth = json.loads((root / r3_protocol.SYNTHETIC_PATH).read_text("utf-8"))
    demo = synth.get("scenario", {}).get("structural_demo", {})
    names = {c["name"]: c["passed"] for c in synth["checks"]}
    doc = r3_protocol.AHRQ_DOCUMENTED
    return {
        "document": "phase7b_r3_structural_assertion_review",
        "schema_version": 1,
        "no_holdout_record_accessed": True,
        "documented_populations": {
            **{k: v for k, v in doc.items() if k != "source"},
            "source": doc["source"],
            "all5rds_meaning": "ALL5RDS=1: in scope and data collected in all five "
            "rounds of the panel; ALL5RDS=0 is the remainder",
            "internally_consistent": doc["all5rds_1_records"] + doc["all5rds_0_records"]
            == doc["total_records"]
            and doc["all5rds_1_weighted_population"]
            + doc["all5rds_0_weighted_population"]
            == doc["total_weighted_population"],
            "note_on_8389": "8,389 is the ALL5RDS=1 record count; the raw file has 8,872 "
            "records",
        },
        "frozen_assertion": {
            "location": f"{protocol.CODE_DIR}/executor.py::_structural (unchanged)",
            "stage": "after outcomes were read, on the evaluated cohort",
            "rule": "the number of primary B/C cases must equal the documented ALL5RDS=1 "
            "record count, and the B/C weighted population must equal the documented "
            "ALL5RDS=1 weighted population to 0.1 million",
            "implicit_assumption": "the analytic B/C cohort and the documented ALL5RDS=1 "
            "population are the same set of persons",
        },
        "distinction": {
            "documented_all5rds_population": "records with ALL5RDS=1 in the raw file "
            "(8,389), a property of the AHRQ file",
            "analytic_cohort": "estimand A (both years' eligibility rules: in scope in "
            "both years, positive longitudinal weight, applicable first-year "
            "expenditure, applicable outcome) intersected with ALL5RDS=1",
            "relationship": "the analytic cohort is a subset of the documented ALL5RDS=1 "
            "population; it equals it only if every ALL5RDS=1 record passes every "
            "eligibility rule, which the documentation alone does not establish",
            "observable_without_holdout_records": "not assessable: the overlap of "
            "ALL5RDS=1 with the eligibility rules requires reading HC-257 records, which "
            "this review did not do",
        },
        "finding": "the frozen assertion conflates two populations; if any ALL5RDS=1 "
        "record fails an unchanged eligibility rule it would stop the run for human "
        "review after the outcomes were read, which no automatic resume can undo",
        "proposed_mechanical_clarification": {
            "mode": r3_executor.STRUCTURAL_CLARIFIED,
            "status": "PROPOSED, opt-in; the frozen assertion remains the default",
            "changes_no_scientific_procedure": True,
            "removes_no_frozen_condition": "every documented count and weighted "
            "population is still checked; the only change is the population each check "
            "is applied to",
            "raw_population_checks": [
                "total records (8,872), ALL5RDS=1 records (8,389), ALL5RDS=0 records "
                "(483) and the ALL5RDS=1 weighted population (321,415,177) are verified "
                "from predictor-stage fields, before any prediction or outcome access",
            ],
            "analytic_cohort_reporting": [
                "the analytic B/C cohort size and weighted population are reported with "
                "a sequential decomposition of any shortfall from the ALL5RDS=1 "
                "population, as aggregates under the small-cell rule",
                "the check that the cohort is not larger than the ALL5RDS=1 population "
                "is retained",
            ],
            "selection": "chosen explicitly in the authorization (structural_assertion_mode) "
            "and recorded in the consumption receipt; it cannot change after consumption",
            "requires_explicit_human_review": True,
        },
        "synthetic_fixture": {
            "design": "a synthetic cohort with an ALL5RDS=1 record that is analytically "
            "ineligible",
            "frozen_mode_stops_for_review": names.get(
                "S1_frozen_assertion_stops_when_an_all5rds_record_is_ineligible"
            ),
            "clarified_mode_verifies_raw_and_reports_cohort": names.get(
                "S3_clarified_assertion_verifies_the_raw_population_and_reports_the_cohort"
            ),
            "mode_cannot_change_after_consumption": names.get(
                "S2_changing_the_structural_mode_after_consumption_is_refused"
            ),
            "scientific_results_identical": names.get(
                "S4_scientific_results_identical_under_either_assertion"
            ),
            "demonstration": demo,
        },
        "recommendation": "the human reviewer chooses the mode; if the frozen assertion is "
        "kept, a mismatch after outcome access is a stop-for-review event with no "
        "automatic recovery",
    }


def build_invariance(root: Path) -> dict[str, Any]:
    synth = json.loads((root / r3_protocol.SYNTHETIC_PATH).read_text("utf-8"))
    names = {c["name"]: c["passed"] for c in synth["checks"]}
    orig_doc = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    r1_doc = json.loads((root / r1_executor.RECOVERY_PROTOCOL_PATH).read_text("utf-8"))
    o_digest, _ = protocol.executor_modules_digest(
        root, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    r1_digest, _ = protocol.executor_modules_digest(root)
    r3_digest, _ = protocol.executor_modules_digest(
        root, protocol.R3_CORRECTED_EXECUTOR_MODULES
    )
    base = r3_protocol.R2_CHECKPOINT
    changed = _git(
        root, "diff", "--name-only", base, "--", *FROZEN_IDENTITY_MODULES
    ).splitlines()
    sci_changed = _git(root, "diff", "--name-only", base, "--", *SCIENTIFIC_DIRS)
    new_untracked = [
        p
        for p in _git(root, "ls-files", "--others", "--exclude-standard").splitlines()
        if p.startswith(tuple(SCIENTIFIC_DIRS))
    ]
    return {
        "document": "phase7b_r3_prediction_invariance",
        "schema_version": 1,
        "scope": "synthetic fixtures and previously reported authorized development data "
        "only; no HC-257 record was used",
        "static_evidence": {
            "baseline_commit": base,
            "frozen_identity_modules_changed_since_baseline": changed,
            "scientific_source_files_changed_since_baseline": sci_changed.splitlines(),
            "scientific_source_files_added_since_baseline": new_untracked,
            "original_executor_modules_digest_sha256": o_digest,
            "original_digest_equals_frozen_protocol": o_digest
            == orig_doc["code_reference"]["executor_modules_digest_sha256"],
            "r1_corrected_executor_modules_digest_sha256": r1_digest,
            "r1_digest_equals_frozen_r1_protocol": r1_digest
            == r1_doc["corrected_executor"]["modules_digest_sha256"],
            "r3_executor_modules_digest_sha256": r3_digest,
            "r3_adds_only": list(protocol.R3_EXECUTOR_MODULES),
            "dependency_files_match_original_protocol": protocol.dependency_hashes(root)
            == orig_doc["code_reference"]["dependency_files_sha256"],
        },
        "dynamic_evidence_synthetic": {
            "r3_resume_vs_uninterrupted_identical": names.get(
                "resumed_results_equal_the_uninterrupted_results"
            ),
            "r3_vs_r1_path_identical_seal_and_results": names.get(
                "I1_r3_path_seals_identical_predictions_and_results_to_the_r1_path"
            ),
            "sealed_predictions_not_replaced_after_failure": names.get(
                "14_sealed_predictions_were_not_replaced_after_failure"
            ),
            "report": r3_protocol.SYNTHETIC_PATH,
        },
        "development_data_evidence": {
            "reference": "reports/phase7b_r1_invariance.json (HC-244/HC-252 fit "
            "reproduction, committed in R1)",
            "r3_modifies_any_model_preprocessing_calibration_or_prediction_code": False,
            "statement": "R3 does not change the code that produced those results, so "
            "the R1 development-data invariance evidence applies unchanged",
        },
        "conclusion": "prediction-invariant: the R3 resume wraps the unchanged frozen "
        "procedures with verification and ownership logic only",
    }


def cmd_evidence(root: Path) -> int:
    _write(root, r3_protocol.HISTORY_PATH, r3_protocol.build_history_evidence(root))
    _write(root, r3_protocol.TERMINATION_PATH, r3_protocol.build_termination_report())
    print("history + termination reports written")
    return 0


def cmd_structural(root: Path) -> int:
    _write(root, r3_protocol.STRUCTURAL_PATH, build_structural_review(root))
    print("structural review written")
    return 0


def cmd_invariance(root: Path) -> int:
    _write(root, r3_protocol.INVARIANCE_PATH, build_invariance(root))
    print("invariance report written")
    return 0


def cmd_protocol(root: Path) -> int:
    doc = r3_protocol.build_protocol(root)
    _write(root, r3_executor.RECOVERY_PROTOCOL_PATH, doc)
    (root / r3_protocol.DOC_PATH).write_text(r3_protocol.render_doc(doc), "utf-8")
    _write(root, r3_executor.TEMPLATE_PATH, r3_protocol.build_template(root))
    print(
        json.dumps(
            {
                "protocol_digest_sha256": doc["integrity"]["protocol_digest_sha256"],
                "template_digest_sha256": r3_protocol.build_template(root)["integrity"][
                    "authorization_digest_sha256"
                ],
                "r3_executor_modules_digest_sha256": doc["r3_executor"][
                    "modules_digest_sha256"
                ],
            },
            indent=1,
        )
    )
    return 0


def cmd_verify(root: Path) -> int:
    problems = r3_protocol.verify_protocol(root)
    run_dir = root / spec.RUNS_DIR / r3_executor.RUN_NAME
    if run_dir.is_dir():
        ledger = receipts.Ledger(run_dir)
        problems += [f"ledger: {p}" for p in ledger.verify()]
        hist = json.loads((root / r3_protocol.HISTORY_PATH).read_text("utf-8"))
        if len(ledger.receipts()) < hist["n_receipts"]:
            problems.append("fewer receipts than the preserved history")
        for rec, want in zip(ledger._files(), hist["receipts"], strict=False):
            if r3_protocol._sha(rec) != want["file_sha256"]:
                problems.append(f"{rec.name} differs from the preserved evidence")
        problems += [
            f"authorization: {p}"
            for p in r3_protocol.authorization_problems(root, ledger)
        ]
    print(json.dumps({"verified": not problems, "problems": problems}, indent=1))
    return 0 if not problems else 1


def cmd_freeze(root: Path, args: argparse.Namespace) -> int:
    doc = r3_protocol.freeze_protocol(
        root,
        approved_digest=args.digest,
        approved_by=args.approved_by,
        approved_on=args.approved_on,
        statement=args.statement,
    )
    _write(root, r3_executor.RECOVERY_PROTOCOL_PATH, doc)
    print("R3 recovery protocol frozen by explicit human approval")
    return 0


def cmd_authorize(root: Path, args: argparse.Namespace) -> int:
    ledger = receipts.Ledger(root / spec.RUNS_DIR / r3_executor.RUN_NAME)
    doc = r3_protocol.complete_authorization(
        root,
        ledger,
        approved_by=args.approved_by,
        approved_on=args.approved_on,
        statement=args.statement,
        operator_identity=args.operator,
        structural_assertion_mode=args.structural_mode,
        weighted_population_gate=args.weighted_gate,
    )
    _write(root, r3_executor.AUTH_PATH, doc)
    print("R3 authorization written")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("evidence", "structural", "invariance", "protocol", "verify"):
        sub.add_parser(name)
    fr = sub.add_parser("freeze")
    fr.add_argument("--digest", required=True)
    for arg in ("approved-by", "approved-on", "statement"):
        fr.add_argument(f"--{arg}", required=True)
    au = sub.add_parser("authorize")
    for arg in ("approved-by", "approved-on", "statement", "operator"):
        au.add_argument(f"--{arg}", required=True)
    au.add_argument("--weighted-gate", required=True, choices=("integer", "millions"))
    au.add_argument(
        "--structural-mode", required=True, choices=r3_executor.STRUCTURAL_MODES
    )
    args = parser.parse_args(argv)
    root = ROOT
    handlers = {
        "evidence": cmd_evidence,
        "structural": cmd_structural,
        "invariance": cmd_invariance,
        "protocol": cmd_protocol,
        "verify": cmd_verify,
    }
    if args.command in handlers:
        return handlers[args.command](root)
    if args.command == "freeze":
        return cmd_freeze(root, args)
    return cmd_authorize(root, args)


if __name__ == "__main__":
    sys.exit(main())
