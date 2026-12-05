"""Phase 5 real-data guard: predictive-uncertainty fitting needs its own frozen protocol.

The Phase 4B authorization expressly excludes predictive-distribution fitting and
calibration, so Phase 5 fitting requires, in addition to the Phase 4 guard (frozen model
protocol, used by the verified loader), that

1. the predictive-uncertainty protocol verifies, is ``FROZEN`` and its annotated local tag
   matches (``protocol.verify_protocol(check_git=True)``);
2. ``configs/phase5_authorization.json`` exists, recomputes its own digest, names that
   protocol digest, authorizes ``development_fitting_predictive_uncertainty`` only, does
   not open the holdout, authorizes exactly HC-244 and HC-252 and prohibits HC-257.

Authorization is not permission to change the protocol; the sealed holdout is unreachable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.modeling.guard import (
    AUTHORIZED_SOURCES,
    PROHIBITED_SOURCES,
    RealDataNotAuthorizedError,
    UnauthorizedScopeError,
)
from healthcare_cost.uncertainty import spec

SCOPE: Final = "development_fitting_predictive_uncertainty"
AUTHORIZED_ON: Final = "2026-12-05"


def build_authorization(root: Path, *, protocol_commit: str) -> dict[str, Any]:
    protocol = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    if protocol.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError("only a FROZEN protocol can be authorized")
    doc: dict[str, Any] = {
        "document": "phase5_authorization",
        "schema_version": 1,
        "authorized_scope": SCOPE,
        "opens_holdout": False,
        "protocol_digest_sha256": protocol["integrity"]["protocol_digest_sha256"],
        "protocol_tag": spec.TAG,
        "protocol_commit": protocol_commit,
        "authorized_sources": list(AUTHORIZED_SOURCES),
        "prohibited_sources": list(PROHIBITED_SOURCES),
        "authorized_scenarios": list(spec.SCENARIO_ORDER),
        "authorized_on": AUTHORIZED_ON,
        "authorized_by": "Phase 5 prompt of the project owner (human-review decision); identity not cryptographically verified",
        "statement": "authorizes development-only calibration and predictive-distribution fitting under the frozen predictive-uncertainty protocol on HC-244 and HC-252; it grants no permission to modify the protocol, open HC-257, evaluate on the holdout, simulate aggregate portfolios or price stop-loss coverage",
    }
    doc["integrity"] = {
        "authorization_digest_sha256": canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except 'integrity'",
    }
    return doc


def require_authorization(root: Path) -> dict[str, Any]:
    from healthcare_cost.modeling import guard as guard4
    from healthcare_cost.uncertainty import protocol

    guard4.require_authorization(root)  # frozen Phase 4 protocol + loader authority
    path = root / spec.PROTOCOL_PATH
    if not path.is_file():
        raise RealDataNotAuthorizedError(
            "the predictive-uncertainty protocol is missing"
        )
    doc = json.loads(path.read_text("utf-8"))
    if doc.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError(
            f"protocol status is {doc.get('status')!r}; fitting requires FROZEN"
        )
    problems = protocol.verify_protocol(root, check_git=True)
    if problems:
        raise RealDataNotAuthorizedError(
            "protocol does not verify: " + "; ".join(problems)
        )
    auth_path = root / spec.AUTHORIZATION_PATH
    if not auth_path.is_file():
        raise RealDataNotAuthorizedError("no Phase 5 authorization file exists")
    auth = json.loads(auth_path.read_text("utf-8"))
    if auth.get("protocol_digest_sha256") != doc["integrity"]["protocol_digest_sha256"]:
        raise RealDataNotAuthorizedError(
            "authorization does not name this protocol digest"
        )
    if auth.get("authorized_scope") != SCOPE or auth.get("opens_holdout") is not False:
        raise RealDataNotAuthorizedError(f"authorization scope must be {SCOPE} only")
    if tuple(auth.get("authorized_sources", ())) != AUTHORIZED_SOURCES:
        raise RealDataNotAuthorizedError(
            "authorization must name exactly the development sources HC-244 and HC-252"
        )
    if not set(PROHIBITED_SOURCES) <= set(auth.get("prohibited_sources", ())):
        raise RealDataNotAuthorizedError("authorization must prohibit HC-257")
    if set(auth["authorized_sources"]) & set(PROHIBITED_SOURCES):
        raise RealDataNotAuthorizedError("a prohibited source is authorized")
    if auth.get("integrity", {}).get("authorization_digest_sha256") != canonical_digest(
        auth
    ):
        raise RealDataNotAuthorizedError("authorization digest does not recompute")
    return auth  # type: ignore[no-any-return]


def require_scope(auth: dict[str, Any], *, scenario: str) -> None:
    if scenario not in auth.get("authorized_scenarios", ()):
        raise UnauthorizedScopeError(f"scenario {scenario!r} is not authorized")
