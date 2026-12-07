"""Test-collection policy for checks that need private, git-ignored local artifacts.

A clean checkout (and therefore hosted CI) has no ``data/`` or ``artifacts/`` content.
Sixteen historical tests verify frozen identities by re-hashing files that only exist
on the author's machine:

* the development run outputs ``artifacts/model_runs/phase4b_run1/`` (the frozen
  final-holdout manifest binds the sha256 of their unit files), and
* the HC-257 archive ``data/raw/meps/h257/h257dat.zip`` (verified to be unchanged).

In a clean clone these tests cannot pass or fail meaningfully; they are skipped with an
explicit reason instead of being edited or deleted.  They run (and pass) in the full
local environment, where the artifacts exist.  Nothing else is skipped here: every other
test is data-free.  The tracked identities are covered separately, without any local
artifact, by ``tests/test_phase8a_publication.py`` (acceptance manifest).
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT_RUN = ROOT / "artifacts" / "model_runs" / "phase4b_run1"
HOLDOUT_ARCHIVE = ROOT / "data" / "raw" / "meps" / "h257" / "h257dat.zip"

#: node ids (relative to the repository root) that need the local artifacts above.
NEEDS_LOCAL_ARTIFACTS: tuple[str, ...] = (
    "tests/test_phase6_reporting.py::test_current_state_verifier_passes_and_names_the_authorized_tag",
    "tests/test_phase7_protocol.py::test_protocol_verifies_and_is_frozen_without_a_signature_claim",
    "tests/test_phase7_protocol.py::test_manifest_verifies_and_pins_every_role",
    "tests/test_phase7_protocol.py::test_synthetic_report_is_reproduced_exactly",
    "tests/test_phase7_protocol.py::test_holdout_archive_is_unchanged_and_never_extracted",
    "tests/test_phase7_protocol.py::test_current_state_and_final_protocol_verify_with_git",
    "tests/test_phase7b_r1_recovery.py::test_11_changing_the_original_manifest_fails_the_supplement_verification",
    "tests/test_phase7b_r1_recovery.py::test_supplement_tampering_is_detected",
    "tests/test_phase7b_r1_recovery.py::test_12_recovery_without_authorization_is_refused",
    "tests/test_phase7b_r1_recovery.py::test_recovery_protocol_was_frozen_by_a_human_and_an_unfrozen_copy_is_refused",
    "tests/test_phase7b_r1_recovery.py::test_13_original_authorization_cannot_start_any_continuation",
    "tests/test_phase7b_r1_recovery.py::test_original_protocol_manifest_and_executor_identities_are_unchanged",
    "tests/test_phase7b_r1_recovery.py::test_recovery_protocol_and_template_verify",
    "tests/test_phase7b_r3_resume.py::test_the_r3_protocol_is_frozen_by_the_recorded_human_approval_and_verifies",
    "tests/test_phase7b_r3_resume.py::test_the_consumed_r1_authorization_and_the_frozen_protocols_are_untouched",
    "tests/test_phase7b_r3_resume.py::test_the_tools_verify_command_passes_on_the_committed_state",
)


def local_artifacts_present() -> bool:
    return DEVELOPMENT_RUN.is_dir() and HOLDOUT_ARCHIVE.is_file()


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if local_artifacts_present():
        return
    reason = (
        "needs git-ignored local artifacts (development run outputs under artifacts/ "
        "and the HC-257 archive under data/) that a clean checkout does not have; "
        "see tests/conftest.py"
    )
    marker = pytest.mark.skip(reason=reason)
    needs = set(NEEDS_LOCAL_ARTIFACTS)
    for item in items:
        if item.nodeid in needs:
            item.add_marker(marker)
