"""Phase 5 governance: protocol builder/verifier, freezing, authorization guard
(default-deny, scope, tampering) and holdout denial.  No fitting, no real data."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.modeling import guard as guard4
from healthcare_cost.modeling.guard import (
    RealDataNotAuthorizedError,
    UnauthorizedScopeError,
)
from healthcare_cost.uncertainty import guard, protocol, spec

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ protocol
def test_protocol_build_is_deterministic_and_self_digested() -> None:
    a = protocol.build_protocol(ROOT)
    b = protocol.build_protocol(ROOT)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["integrity"]["protocol_digest_sha256"] == canonical_digest(a)
    assert a["status"] in ("PROPOSED",)


def test_protocol_pins_the_scientific_constants() -> None:
    doc = protocol.build_protocol(ROOT)
    text = json.dumps(doc, sort_keys=True)
    for token in (
        spec.D1,
        spec.D2,
        spec.D3,
        spec.D4,
        spec.CAL_IDENTITY,
        "HC-257",
        "predictive-uncertainty-protocol-v1",
    ):
        assert token in text
    assert doc["synthetic_validation"]["statement"].startswith("synthetic validation")
    ref = doc["code_reference"]
    assert len(ref["procedure_code_digest_sha256"]) == 64
    assert {Path(f).stem for f in ref["files"]} == set(protocol.PROCEDURE_MODULES)


def test_document_rendering_is_stable_and_names_prohibitions() -> None:
    doc = protocol.build_protocol(ROOT)
    text = protocol.render_doc(doc)
    assert text == protocol.render_doc(doc)
    assert "HC-257" in text
    assert "Phase 6" in text


def test_freeze_requires_the_exact_approved_digest(tmp_path: Path) -> None:
    doc = protocol.build_protocol(ROOT)
    with pytest.raises(ValueError):
        protocol.freeze_protocol(tmp_path, "0" * 64)  # no protocol on disk
    assert doc["status"] == "PROPOSED"


def test_verifier_reports_a_missing_protocol_file(tmp_path: Path) -> None:
    assert protocol.verify_protocol(tmp_path) == ["protocol file missing"]


# ------------------------------------------------------------- authorization
def _write_protocol(root: Path, status: str = "FROZEN") -> dict[str, object]:
    doc: dict[str, object] = {"status": status, "marker": "x"}
    doc["integrity"] = {"protocol_digest_sha256": canonical_digest(doc)}
    path = root / spec.PROTOCOL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def _authorization(root: Path, **overrides: object) -> dict[str, object]:
    auth = guard.build_authorization(root, protocol_commit="a" * 40)
    auth.update(overrides)
    if "integrity" not in overrides:
        auth.pop("integrity", None)
        auth["integrity"] = {"authorization_digest_sha256": canonical_digest(auth)}
    path = root / spec.AUTHORIZATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(auth), encoding="utf-8")
    return auth


@pytest.fixture
def lenient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Neutralise the checks that need the real repository; keep the guard's own logic."""
    monkeypatch.setattr(guard4, "require_authorization", lambda root: {})
    monkeypatch.setattr(protocol, "verify_protocol", lambda root, check_git=False: [])


def test_default_deny_without_any_phase5_files(tmp_path: Path) -> None:
    with pytest.raises(RealDataNotAuthorizedError):
        guard.require_authorization(tmp_path)


def test_a_proposed_protocol_cannot_be_authorized(tmp_path: Path) -> None:
    _write_protocol(tmp_path, "PROPOSED")
    with pytest.raises(RealDataNotAuthorizedError):
        guard.build_authorization(tmp_path, protocol_commit="a" * 40)


def test_valid_authorization_is_accepted_and_scoped(
    tmp_path: Path, lenient: None
) -> None:
    _write_protocol(tmp_path)
    _authorization(tmp_path)
    auth = guard.require_authorization(tmp_path)
    assert auth["opens_holdout"] is False
    for name in spec.SCENARIO_ORDER:
        guard.require_scope(auth, scenario=name)
    with pytest.raises(UnauthorizedScopeError):
        guard.require_scope(auth, scenario="holdout")


@pytest.mark.parametrize(
    "overrides",
    [
        {"opens_holdout": True},
        {"authorized_scope": "final_holdout_evaluation"},
        {"authorized_sources": ["HC-244", "HC-252", "HC-257"]},
        {"authorized_sources": ["HC-244"]},
        {"prohibited_sources": []},
        {"protocol_digest_sha256": "f" * 64},
    ],
)
def test_authorization_rejects_scope_creep(
    tmp_path: Path, lenient: None, overrides: dict[str, object]
) -> None:
    _write_protocol(tmp_path)
    _authorization(tmp_path, **overrides)
    with pytest.raises(RealDataNotAuthorizedError):
        guard.require_authorization(tmp_path)


def test_edited_authorization_fails_its_digest(tmp_path: Path, lenient: None) -> None:
    _write_protocol(tmp_path)
    auth = _authorization(tmp_path)
    edited = copy.deepcopy(auth)
    edited["authorized_on"] = "2030-01-01"
    (tmp_path / spec.AUTHORIZATION_PATH).write_text(json.dumps(edited), "utf-8")
    with pytest.raises(RealDataNotAuthorizedError):
        guard.require_authorization(tmp_path)


def test_unfrozen_protocol_in_the_working_tree_is_refused(
    tmp_path: Path, lenient: None
) -> None:
    _write_protocol(tmp_path)
    _authorization(tmp_path)
    _write_protocol(tmp_path, "PROPOSED")
    with pytest.raises(RealDataNotAuthorizedError):
        guard.require_authorization(tmp_path)


def test_problems_from_the_protocol_verifier_block_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(guard4, "require_authorization", lambda root: {})
    monkeypatch.setattr(
        protocol, "verify_protocol", lambda root, check_git=False: ["tag missing"]
    )
    _write_protocol(tmp_path)
    with pytest.raises(RealDataNotAuthorizedError, match="tag missing"):
        guard.require_authorization(tmp_path)


def test_scenarios_never_include_the_holdout() -> None:
    assert "holdout" not in " ".join(spec.SCENARIO_ORDER).lower()
    assert set(guard.AUTHORIZED_SOURCES) == {"HC-244", "HC-252"}
    assert "HC-257" in guard.PROHIBITED_SOURCES
