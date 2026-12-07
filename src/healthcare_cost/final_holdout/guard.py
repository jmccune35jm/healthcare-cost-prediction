"""Authorization guard and access gate for the single final holdout evaluation.

Phase 7A ships the *inactive* machinery only.  Nothing here grants access:

* :func:`require_final_authorization` refuses unless a *separate*, explicitly active
  human authorization file exists whose canonical digest recomputes, that names the exact
  frozen final-protocol digest, the exact HC-257 archive digest, the authorized executor
  identity (the digest of the frozen executor modules), the permitted and prohibited
  operations and the recovery restrictions, and that carries a human approval record.
  The committed template is ``active: false`` and a refusal is the only possible result.
* :class:`HoldoutGate` converts a *verified* authorization into the file-access grant
  needed by the frozen reader.  The frozen ``AccessPolicy`` can never authorize a source
  whose role is ``holdout`` (and is not modified); a one-purpose policy that labels the
  verified target as the sole authorized source is built here, only after verification.
  The gate refuses any source other than the one named by the verified authorization and
  refuses to hand out a token more than once.

This module reads no data.  It is exercised on synthetic targets and denial cases only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.access import ROLE_DEVELOPMENT, AccessPolicy, PanelAccessGrant
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.final_holdout import spec
from healthcare_cost.modeling.guard import (
    RealDataNotAuthorizedError,
    UnauthorizedScopeError,
)

PLACEHOLDER: Final = "REQUIRED_FROM_HUMAN_REVIEWER"
SCOPE: Final = "single_final_holdout_evaluation"


class HoldoutDeniedError(RealDataNotAuthorizedError):
    """The final holdout evaluation is not authorized."""


@dataclass(frozen=True)
class Target:
    """The one source a verified authorization may open."""

    source_id: str
    archive_sha256: str
    archive_size_bytes: int
    member: str
    member_size_bytes: int
    member_crc32: str
    panel: int
    years: tuple[int, int]


REAL_TARGET: Final = Target(
    source_id=spec.HOLDOUT_SOURCE,
    archive_sha256=spec.HOLDOUT_ARCHIVE["sha256"],
    archive_size_bytes=spec.HOLDOUT_ARCHIVE["size_bytes"],
    member=spec.HOLDOUT_ARCHIVE["member"],
    member_size_bytes=spec.HOLDOUT_ARCHIVE["member_size_bytes"],
    member_crc32=spec.HOLDOUT_ARCHIVE["member_crc32"],
    panel=spec.HOLDOUT_PANEL,
    years=spec.HOLDOUT_YEARS,
)


@dataclass(frozen=True)
class VerifiedAuthorization:
    """Proof that :func:`require_final_authorization` succeeded (cannot be forged)."""

    document: dict[str, Any]
    target: Target
    _token: object
    from_file: bool = False


_TOKEN: Final = object()


def authorization_digest(doc: dict[str, Any]) -> str:
    return canonical_digest({k: v for k, v in doc.items() if k != "integrity"})


def build_template(*, protocol_digest: str, executor_digest: str) -> dict[str, Any]:
    """The INACTIVE authorization template (grants nothing, names nothing as approved)."""
    doc: dict[str, Any] = {
        "document": "phase7_authorization_template",
        "schema_version": 1,
        "active": False,
        "inactive_notice": "TEMPLATE ONLY. It authorizes nothing: 'active' is false, no human "
        "approval is recorded and the sealed holdout HC-257 remains unreachable. To use it "
        "a human reviewer must copy it to configs/phase7_authorization.json, complete "
        "every REQUIRED_FROM_HUMAN_REVIEWER field and set 'active' to true, "
        "and the file digest must be recomputed.",
        "authorized_scope": SCOPE,
        "opens_holdout": False,
        "opens_holdout_when_active": True,
        "protocol_id": spec.PROTOCOL_ID,
        "protocol_digest_sha256": protocol_digest,
        "protocol_tag": spec.TAG,
        "source_id": spec.HOLDOUT_SOURCE,
        "archive_sha256": spec.HOLDOUT_ARCHIVE["sha256"],
        "archive_size_bytes": spec.HOLDOUT_ARCHIVE["size_bytes"],
        "authorized_member": spec.HOLDOUT_ARCHIVE["member"],
        "authorized_member_crc32": spec.HOLDOUT_ARCHIVE["member_crc32"],
        "authorized_executor": {
            "module": "healthcare_cost.final_holdout.run",
            "command": "execute",
            "executor_modules_digest_sha256": executor_digest,
            "operator_identity": PLACEHOLDER,
        },
        "permitted_operations": list(spec.OPERATIONS),
        "prohibited_operations": list(spec.PROHIBITED_OPERATIONS),
        "single_use": True,
        "required_human_approval": {
            "approved_by": PLACEHOLDER,
            "approved_on": PLACEHOLDER,
            "statement": PLACEHOLDER,
            "identity_verification": "not cryptographically verified; no signature is "
            "configured or claimed",
        },
        "structural_expectations": {
            "documented_all5rds_cases": PLACEHOLDER,
            "documented_all5rds_population_millions": PLACEHOLDER,
            "note": "official AHRQ documented counts for Panel 28, entered by the human "
            "reviewer from the official documentation; used only as a structural check",
        },
        "recovery_restrictions": [
            "the holdout is no longer untouched once the first authorized record access "
            "occurs; this is recorded in the receipts",
            "an interrupted execution may resume only under this protocol digest, these "
            "artifacts and this authorization",
            "a deterministic verification rerun or report regeneration is allowed only "
            "after completion and must reproduce the recorded result digest",
            "a post-access defect stops execution for human review; receipts are "
            "preserved, exposure is documented, mechanical corrections are distinguished "
            "from methodological changes, the holdout state is never silently reset and "
            "no model is retrained automatically",
            "no new protocol may be created after results are described as independent "
            "confirmation",
        ],
    }
    doc["integrity"] = {
        "authorization_digest_sha256": authorization_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except "
        "'integrity'",
    }
    return doc


def _fail(msg: str) -> None:
    raise HoldoutDeniedError(msg)


def validate_authorization_document(
    doc: dict[str, Any],
    *,
    target: Target,
    protocol_digest: str,
    executor_digest: str | None = None,
) -> None:
    """Every field check of a human-completed authorization (raises on any defect)."""
    if doc.get("document") != "phase7_authorization":
        _fail("the file is not an authorization (templates never authorize)")
    if doc.get("active") is not True:
        _fail("authorization is not active")
    if doc.get("authorized_scope") != SCOPE or doc.get("opens_holdout") is not True:
        _fail(f"authorization scope must be {SCOPE} with opens_holdout true")
    if doc.get("single_use") is not True:
        _fail("authorization must be single-use")
    if doc.get("protocol_digest_sha256") != protocol_digest:
        _fail("authorization does not name the exact final protocol digest")
    if executor_digest is not None and (
        doc.get("authorized_executor", {}).get("executor_modules_digest_sha256")
        != executor_digest
    ):
        _fail("authorization does not name the exact executor identity")
    for field_, want in (
        ("source_id", target.source_id),
        ("archive_sha256", target.archive_sha256),
        ("archive_size_bytes", target.archive_size_bytes),
        ("authorized_member", target.member),
        ("authorized_member_crc32", target.member_crc32),
    ):
        if doc.get(field_) != want:
            _fail(f"authorization field {field_!r} does not name the exact target")
    if tuple(doc.get("permitted_operations", ())) != spec.OPERATIONS:
        _fail("permitted operations differ from the frozen operation list")
    if not set(spec.PROHIBITED_OPERATIONS) <= set(doc.get("prohibited_operations", ())):
        _fail("authorization must carry every prohibited operation")
    approval = doc.get("required_human_approval", {})
    for k in ("approved_by", "approved_on", "statement"):
        v = approval.get(k)
        if not isinstance(v, str) or not v.strip() or v == PLACEHOLDER:
            _fail(f"human approval field {k!r} is missing or still a placeholder")
    operator = doc.get("authorized_executor", {}).get("operator_identity")
    if not isinstance(operator, str) or not operator.strip() or operator == PLACEHOLDER:
        _fail("authorized operator identity is missing or a placeholder")
    if not doc.get("recovery_restrictions"):
        _fail("recovery restrictions are missing")
    if doc.get("integrity", {}).get(
        "authorization_digest_sha256"
    ) != authorization_digest(doc):
        _fail("authorization digest does not recompute")


def require_final_authorization(
    root: Path,
    *,
    target: Target = REAL_TARGET,
    path: str = spec.AUTHORIZATION_PATH,
    protocol_digest: str | None = None,
    executor_digest: str | None = None,
    check_git: bool = True,
    chain: bool = True,
) -> VerifiedAuthorization:
    """Verify the explicit human authorization; refuse by default."""
    if chain:
        from healthcare_cost.financial_risk import guard as guard6

        guard6.require_authorization(root)  # Phase 6 -> 5 -> 4 chain
    from healthcare_cost.final_holdout import protocol

    proto_path = root / spec.PROTOCOL_PATH
    if not proto_path.is_file():
        _fail("the final holdout protocol is missing")
    proto = json.loads(proto_path.read_text("utf-8"))
    if proto.get("status") != "FROZEN":
        _fail(f"protocol status is {proto.get('status')!r}; execution requires FROZEN")
    problems = protocol.verify_protocol(root, check_git=check_git)
    if problems:
        _fail("final protocol does not verify: " + "; ".join(problems))
    auth_file = root / path
    if not auth_file.is_file():
        _fail("no active authorization file exists (default deny)")
    doc = json.loads(auth_file.read_text("utf-8"))
    proto_digest = protocol_digest or proto["integrity"]["protocol_digest_sha256"]
    validate_authorization_document(
        doc,
        target=target,
        protocol_digest=proto_digest,
        executor_digest=executor_digest,
    )
    return VerifiedAuthorization(doc, target, _TOKEN, True)


def require_operation(auth: VerifiedAuthorization, operation: str) -> None:
    if auth._token is not _TOKEN:
        raise HoldoutDeniedError("forged authorization object")
    if operation not in auth.document.get("permitted_operations", ()):
        raise UnauthorizedScopeError(f"operation {operation!r} is not authorized")
    if operation in auth.document.get("prohibited_operations", ()):
        raise UnauthorizedScopeError(f"operation {operation!r} is prohibited")


class HoldoutGate:
    """One-time conversion of a verified authorization into reader grants."""

    def __init__(self, auth: VerifiedAuthorization) -> None:
        if not isinstance(auth, VerifiedAuthorization) or auth._token is not _TOKEN:
            raise HoldoutDeniedError("a verified authorization is required")
        if auth.target.source_id == spec.HOLDOUT_SOURCE and not auth.from_file:
            raise HoldoutDeniedError(
                "the real holdout can only be opened with an authorization verified "
                "from the active authorization file"
            )
        self._auth = auth
        self._issued: set[str] = set()

    @property
    def source_id(self) -> str:
        return self._auth.target.source_id

    @property
    def member(self) -> str:
        return self._auth.target.member

    def grant(self, source_id: str, purpose: str) -> PanelAccessGrant:
        if source_id != self._auth.target.source_id:
            raise HoldoutDeniedError(
                f"{source_id!r} is not the source named by the authorization"
            )
        if purpose in self._issued:
            raise HoldoutDeniedError(f"a {purpose!r} grant was already issued")
        self._issued.add(purpose)
        policy = AccessPolicy({source_id: ROLE_DEVELOPMENT}, authorized=[source_id])
        return policy.grant(source_id, purpose)

    def policy(self) -> AccessPolicy:
        """One-purpose policy for the extraction helper (single authorized source)."""
        sid = self._auth.target.source_id
        return AccessPolicy({sid: ROLE_DEVELOPMENT}, authorized=[sid])


def deny_without_authorization(root: Path) -> str:
    """Return the refusal message of the default state (used by tests and checks)."""
    try:
        require_final_authorization(root, chain=False, check_git=False)
    except HoldoutDeniedError as e:
        return str(e)
    raise AssertionError("authorization unexpectedly succeeded")
