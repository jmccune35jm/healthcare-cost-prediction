"""Phase 6 real-data guard: aggregate financial-risk simulation needs its own frozen protocol.

Phase 6 reads the accepted Phase 4/5 development artifacts and the verified development
loader.  In addition to the Phase 5 guard (which itself chains the Phase 4 guard), it
requires that

1. the financial-risk protocol verifies, is ``FROZEN`` and its annotated local tag
   matches (``protocol.verify_protocol(check_git=True)``);
2. ``configs/phase6_authorization.json`` exists, recomputes its own digest, names that
   protocol digest, authorizes ``development_aggregate_financial_risk_simulation`` only,
   does not open the holdout, authorizes exactly HC-244 and HC-252 and prohibits HC-257.

Authorization is not permission to change the protocol; the sealed holdout is unreachable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.financial_risk import spec
from healthcare_cost.modeling.guard import (
    AUTHORIZED_SOURCES,
    PROHIBITED_SOURCES,
    RealDataNotAuthorizedError,
    UnauthorizedScopeError,
)

SCOPE: Final = "development_aggregate_financial_risk_simulation"
AUTHORIZED_ON: Final = "2026-12-06"


def build_authorization(root: Path, *, protocol_commit: str) -> dict[str, Any]:
    protocol = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    if protocol.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError("only a FROZEN protocol can be authorized")
    doc: dict[str, Any] = {
        "document": "phase6_authorization",
        "schema_version": 1,
        "authorized_scope": SCOPE,
        "opens_holdout": False,
        "protocol_digest_sha256": protocol["integrity"]["protocol_digest_sha256"],
        "protocol_tag": spec.TAG,
        "protocol_commit": protocol_commit,
        "authorized_sources": list(AUTHORIZED_SOURCES),
        "prohibited_sources": list(PROHIBITED_SOURCES),
        "authorized_analyses": [
            "anchoring_validation",
            "household_dependence_estimation",
            "aggregate_simulation_core_matrix",
            "composition_resampling",
            "parameter_refit_sensitivity",
        ],
        "authorized_on": AUTHORIZED_ON,
        "authorized_by": "Phase 6 prompt of the project owner (human-review decision); identity not cryptographically verified",
        "statement": "authorizes development-only aggregate financial-risk simulation under the frozen financial-risk protocol on HC-244 and HC-252; it grants no permission to modify the protocol, open HC-257, evaluate on the holdout, begin Phase 7 or price stop-loss coverage",
    }
    doc["integrity"] = {
        "authorization_digest_sha256": canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except 'integrity'",
    }
    return doc


def require_authorization(root: Path) -> dict[str, Any]:
    from healthcare_cost.financial_risk import protocol
    from healthcare_cost.uncertainty import guard as guard5

    guard5.require_authorization(root)  # Phase 5 chain (which chains Phase 4)
    path = root / spec.PROTOCOL_PATH
    if not path.is_file():
        raise RealDataNotAuthorizedError("the financial-risk protocol is missing")
    doc = json.loads(path.read_text("utf-8"))
    if doc.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError(
            f"protocol status is {doc.get('status')!r}; simulation requires FROZEN"
        )
    problems = protocol.verify_protocol(root, check_git=True)
    if problems:
        raise RealDataNotAuthorizedError(
            "protocol does not verify: " + "; ".join(problems)
        )
    auth_path = root / spec.AUTHORIZATION_PATH
    if not auth_path.is_file():
        raise RealDataNotAuthorizedError("no Phase 6 authorization file exists")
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


def require_analysis(auth: dict[str, Any], *, analysis: str) -> None:
    if analysis not in auth.get("authorized_analyses", ()):
        raise UnauthorizedScopeError(f"analysis {analysis!r} is not authorized")
