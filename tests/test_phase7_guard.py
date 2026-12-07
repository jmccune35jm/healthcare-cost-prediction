"""Phase 7A: holdout default-deny, authorization validation and denial tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from healthcare_cost.data.access import (
    ROLE_HOLDOUT,
    AccessDeniedError,
    AccessPolicy,
    SealedHoldoutError,
)
from healthcare_cost.final_holdout import guard, pipeline_fixtures, spec

ROOT = Path(__file__).resolve().parents[1]
PROTO = "a" * 64
EXEC = "b" * 64


def _complete(doc: dict) -> dict:
    d = copy.deepcopy(doc)
    d.pop("integrity")
    d.update(document="phase7_authorization", active=True, opens_holdout=True)
    d["authorized_executor"]["operator_identity"] = "test operator"
    d["required_human_approval"].update(
        approved_by="reviewer", approved_on="2026-01-01", statement="approved"
    )
    d["integrity"] = {"authorization_digest_sha256": guard.authorization_digest(d)}
    return d


def _validate(doc: dict, **kw) -> None:
    guard.validate_authorization_document(
        doc,
        target=guard.REAL_TARGET,
        protocol_digest=kw.pop("protocol_digest", PROTO),
        executor_digest=kw.pop("executor_digest", EXEC),
    )


@pytest.fixture
def template() -> dict:
    return guard.build_template(protocol_digest=PROTO, executor_digest=EXEC)


def test_committed_authorization_is_the_phase7b_document_not_a_template():
    # Phase 7A shipped no authorization; Phase 7B added the human-completed one.
    doc = json.loads((ROOT / spec.AUTHORIZATION_PATH).read_text("utf-8"))
    assert doc["document"] == "phase7_authorization"
    assert doc["single_use"] is True
    # pinned: the original authorization is the approved one and is unmodified
    assert doc["integrity"]["authorization_digest_sha256"] == (
        "50323c5eb0f2d1cd6da65b2d3141fc76179ceafec5458749e6adc2f9321e32d8"
    )
    assert (
        guard.authorization_digest(doc)
        == doc["integrity"]["authorization_digest_sha256"]
    )


def test_default_deny_without_authorization_file(tmp_path):
    msg = guard.deny_without_authorization(tmp_path)
    assert "protocol" in msg or "authorization" in msg


def test_template_is_inactive_and_grants_nothing(template):
    assert template["active"] is False
    assert template["opens_holdout"] is False
    assert template["document"] == "phase7_authorization_template"
    with pytest.raises(guard.HoldoutDeniedError):
        _validate(template)


def test_template_names_exact_target(template):
    assert template["archive_sha256"] == spec.HOLDOUT_ARCHIVE["sha256"]
    assert template["protocol_digest_sha256"] == PROTO
    assert template["authorized_executor"]["executor_modules_digest_sha256"] == EXEC
    assert template["permitted_operations"] == list(spec.OPERATIONS)
    assert set(spec.PROHIBITED_OPERATIONS) <= set(template["prohibited_operations"])
    assert template["single_use"] is True


def test_completed_document_validates_structurally(template):
    _validate(_complete(template))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(active=False),
        lambda d: d.update(single_use=False),
        lambda d: d.update(opens_holdout=False),
        lambda d: d.update(archive_sha256="0" * 64),
        lambda d: d.update(source_id="HC-244"),
        lambda d: d.update(authorized_member="other.dat"),
        lambda d: d.update(protocol_digest_sha256="c" * 64),
        lambda d: d["authorized_executor"].update(
            executor_modules_digest_sha256="d" * 64
        ),
        lambda d: d["authorized_executor"].update(operator_identity=guard.PLACEHOLDER),
        lambda d: d["required_human_approval"].update(approved_by=guard.PLACEHOLDER),
        lambda d: d["required_human_approval"].update(statement=""),
        lambda d: d.update(permitted_operations=["extract_archive"]),
        lambda d: d.update(prohibited_operations=[]),
        lambda d: d.update(recovery_restrictions=[]),
    ],
)
def test_defective_authorization_is_refused(template, mutate):
    doc = _complete(template)
    mutate(doc)
    # re-sign the digest so only the targeted defect can be responsible
    doc["integrity"] = {"authorization_digest_sha256": guard.authorization_digest(doc)}
    with pytest.raises(guard.HoldoutDeniedError):
        _validate(doc)


def test_tampered_digest_is_refused(template):
    doc = _complete(template)
    doc["integrity"]["authorization_digest_sha256"] = "0" * 64
    with pytest.raises(guard.HoldoutDeniedError):
        _validate(doc)


def test_frozen_access_policy_never_grants_holdout_roles():
    cfg = json.loads((ROOT / "configs/data_sources.json").read_text("utf-8"))
    policy = AccessPolicy.from_sources_config(cfg)
    for purpose in ("extract", "parse"):
        with pytest.raises(AccessDeniedError):
            policy.grant(spec.HOLDOUT_SOURCE, purpose)
    with pytest.raises(SealedHoldoutError):
        AccessPolicy(
            {spec.HOLDOUT_SOURCE: ROLE_HOLDOUT}, authorized=[spec.HOLDOUT_SOURCE]
        )


def test_gate_refuses_real_holdout_with_synthetic_authorization():
    auth = pipeline_fixtures.synthetic_authorization(guard.REAL_TARGET)
    assert auth.from_file is False
    with pytest.raises(guard.HoldoutDeniedError):
        guard.HoldoutGate(auth)


def test_gate_refuses_forged_authorization():
    forged = guard.VerifiedAuthorization({}, guard.REAL_TARGET, object(), True)
    with pytest.raises(guard.HoldoutDeniedError):
        guard.HoldoutGate(forged)
    with pytest.raises(guard.HoldoutDeniedError):
        guard.HoldoutGate("not an authorization")  # type: ignore[arg-type]


def test_gate_issues_one_purpose_grant_for_its_synthetic_target_only():
    target = guard.Target(
        source_id="HC-244",
        archive_sha256="0" * 64,
        archive_size_bytes=1,
        member="x.dat",
        member_size_bytes=1,
        member_crc32="00000000",
        panel=26,
        years=(2021, 2022),
    )
    gate = guard.HoldoutGate(pipeline_fixtures.synthetic_authorization(target))
    gate.grant("HC-244", "extract")
    with pytest.raises(guard.HoldoutDeniedError):
        gate.grant("HC-244", "extract")  # once per purpose
    with pytest.raises(guard.HoldoutDeniedError):
        gate.grant(spec.HOLDOUT_SOURCE, "parse")  # not the authorized source
    assert gate.source_id == "HC-244"


def test_operation_not_in_the_authorization_is_refused():
    target = guard.Target(
        source_id="HC-244",
        archive_sha256="0" * 64,
        archive_size_bytes=1,
        member="x.dat",
        member_size_bytes=1,
        member_crc32="00000000",
        panel=26,
        years=(2021, 2022),
    )
    auth = pipeline_fixtures.synthetic_authorization(target)
    guard.require_operation(auth, spec.OPERATIONS[0])
    with pytest.raises(Exception, match=r"not authorized|prohibited"):
        guard.require_operation(auth, "publish_repository")
