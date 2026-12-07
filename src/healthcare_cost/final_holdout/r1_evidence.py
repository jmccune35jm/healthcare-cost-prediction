"""Phase 7B-R1: preservation evidence of the original (failed) execution.

Reads only receipts, committed files, git object names and ``os.stat`` metadata.  The
extracted holdout file is never opened, read or hashed here; its identity is the one the
EXTRACTED receipt recorded, compared with the file size reported by ``os.stat``.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Final

from healthcare_cost.final_holdout import (
    fit,
    protocol,
    r1_executor,
    receipts,
    spec,
)

EVIDENCE_PATH: Final = "reports/phase7b_r1_original_execution_evidence.json"
ERROR_PREFIX: Final = "healthcare_cost.final_holdout.executor.ExecutionError: "


def _git(root: Path, *args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_error_message(log_text: str) -> str:
    for line in reversed(log_text.splitlines()):
        if line.startswith(ERROR_PREFIX):
            return line[len(ERROR_PREFIX) :]
    raise ValueError("no ExecutionError line in the log")


def build_evidence(
    root: Path, *, error_log_text: str, checkpoint_commits: dict[str, str]
) -> dict[str, Any]:
    led = receipts.Ledger(root / spec.RUNS_DIR / r1_executor.RUN_NAME)
    ident = r1_executor.failed_execution_identity(led)
    recs = led.receipts()
    run_dir = root / spec.RUNS_DIR / r1_executor.RUN_NAME
    proto_file = root / spec.PROTOCOL_PATH
    proto = json.loads(proto_file.read_text("utf-8"))
    manifest = json.loads((root / spec.MANIFEST_PATH).read_text("utf-8"))
    auth = json.loads((root / spec.AUTHORIZATION_PATH).read_text("utf-8"))
    tmpl = json.loads((root / spec.AUTH_TEMPLATE_PATH).read_text("utf-8"))
    extracted = (
        root
        / spec.HOLDOUT_ARCHIVE["extract_destination"]
        / spec.HOLDOUT_ARCHIVE["member"]
    )
    exec_digest_now, exec_hashes = protocol.executor_modules_digest(
        root, protocol.ORIGINAL_EXECUTOR_MODULES
    )
    tags = _git(root, "tag", "--list").split()
    full_error = original_error_message(error_log_text)
    first = recs[0]["payload"]
    extracted_stat = (
        extracted.stat().st_size if extracted.exists() else None
    )  # os.stat only
    return {
        "document": "phase7b_r1_original_execution_evidence",
        "schema_version": 1,
        "phase": "7B-R1",
        "purpose": "preservation record of the original, failed Phase 7B execution",
        "statement": (
            "The original execution is preserved unmodified.  HC-257 is classified as "
            "ACCESSED: the archive was verified, the authorized member was extracted and "
            "the predictor stage (identifiers, eligibility, predictors, weights, design "
            "variables and the prior-year expenditure) was read.  Outcomes were reportedly "
            "NOT read.  The holdout is not sealed and not untouched."
        ),
        "checkpoints": checkpoint_commits,
        "tags": {t: _git(root, "rev-list", "-n", "1", t) for t in sorted(tags)},
        "original_identities": {
            "protocol_digest_sha256": proto["integrity"]["protocol_digest_sha256"],
            "protocol_file_sha256": _sha(proto_file),
            "protocol_tag": spec.TAG,
            "artifact_manifest_digest_sha256": manifest["integrity"][
                "manifest_digest_sha256"
            ],
            "artifact_manifest_file_sha256": _sha(root / spec.MANIFEST_PATH),
            "authorization_digest_sha256": auth["integrity"][
                "authorization_digest_sha256"
            ],
            "authorization_file_sha256": _sha(root / spec.AUTHORIZATION_PATH),
            "authorization_template_digest_sha256": tmpl["integrity"][
                "authorization_digest_sha256"
            ],
            "executor_modules_digest_sha256": first["executor_modules_digest_sha256"],
            "executor_modules_digest_recomputed_from_current_files": exec_digest_now,
            "executor_identity_unchanged": exec_digest_now
            == first["executor_modules_digest_sha256"],
            "executor_module_sha256": exec_hashes,
        },
        "receipt_chain": {
            "n_receipts": ident["n_receipts"],
            "chain_verifies": led.verify() == [],
            "states_in_order": [r["state"] for r in recs],
            "receipt_file_sha256": ident["receipt_file_sha256"],
            "chain_head_sha256": ident["chain_head_sha256"],
            "failed_execution_digest_sha256": ident["failed_execution_digest_sha256"],
            "state_at_failure": ident["state_at_failure"],
            "all_files_read_only": all(
                not (p.stat().st_mode & 0o222)
                for p in sorted(led.dir.glob("receipt_*.json"))
            ),
            "payload_digest_sha256": {
                f"{r['sequence']:04d}_{r['state']}": fit.digest_json(r["payload"])
                for r in recs
            },
        },
        "archive": {
            "sha256": spec.HOLDOUT_ARCHIVE["sha256"],
            "size_bytes": spec.HOLDOUT_ARCHIVE["size_bytes"],
            "member": spec.HOLDOUT_ARCHIVE["member"],
            "member_size_bytes": spec.HOLDOUT_ARCHIVE["member_size_bytes"],
            "member_crc32": spec.HOLDOUT_ARCHIVE["member_crc32"],
        },
        "extracted_file": {
            "sha256_from_extracted_receipt": ident["extracted_file_sha256"],
            "size_bytes_from_extracted_receipt": ident["extracted_size_bytes"],
            "size_bytes_from_os_stat_now": extracted_stat,
            "size_matches_receipt": extracted_stat == ident["extracted_size_bytes"],
            "content_read_or_hashed_in_r1": False,
            "location_note": "git-ignored data/processed directory; unchanged",
        },
        "predictor_stage_digest_sha256": ident["predictor_stage_digest_sha256"],
        "original_error": {
            "exception": "ExecutionError",
            "full_message": full_error,
            "receipt_message_truncated_to_300_characters": recs[-1]["payload"][
                "message"
            ],
            "failed_check": "preprocessing_digest_sha256 differs from the manifest",
            "roles_failing": sorted(
                re.findall(r"(\w+): preprocessing_digest_sha256 differs", full_error)
            ),
            "other_check_messages_present": any(
                k in full_error
                for k in (
                    "parameter_digest_sha256",
                    "development_prediction_digest_sha256",
                    "configuration differs",
                    "calibrated_ols",
                    "development parameter digests",
                )
            ),
        },
        "outcome_unread_evidence": {
            "no_sealed_directory": not (run_dir / "sealed").exists(),
            "no_final_outputs_directory": not (run_dir / spec.OUTPUT_DIR_NAME).exists(),
            "run_directory_entries": sorted(p.name for p in run_dir.iterdir()),
            "no_OUTCOMES_READ_receipt": all(
                r["state"] != "OUTCOMES_READ" for r in recs
            ),
            "no_PREDICTIONS_SEALED_receipt": all(
                r["state"] != "PREDICTIONS_SEALED" for r in recs
            ),
            "outcome_stage_reader_runs_only_after_prediction_sealing": True,
            "failure_occurred_before_sealing_and_before_the_outcome_stage": True,
            "limitation": "evidence is receipt- and file-based; the absence of a "
            "persisted outcome artifact does not by itself prove that no outcome value "
            "was ever held in memory, but the frozen code path does not reach the outcome "
            "reader before sealed predictions exist",
        },
        "recovery_boundary": "no HC-257 record was opened, parsed, inspected or "
        "summarized during Phase 7B-R1",
    }
