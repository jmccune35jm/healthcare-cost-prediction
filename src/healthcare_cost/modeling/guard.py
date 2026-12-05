"""Real-data guard: fitting on MEPS records needs a frozen protocol and authorization.

Any loader of real person-level records for modeling must call
:func:`require_authorization`, which refuses unless

1. the model-development protocol verifies **and** its status is ``FROZEN`` (which
   includes the frozen procedure-module hashes and the amendment 002 record);
2. ``configs/phase4b_authorization.json`` exists, its own digest recomputes, it names
   that protocol digest, authorizes ``development_fitting`` only, does not open the
   holdout, authorizes exactly the development sources HC-244 and HC-252 and prohibits
   HC-257 explicitly.

Authorization is **not** permission to modify the protocol: it names the protocol it
runs and nothing in it can change a grid, fold, roster, objective or metric.  The
sealed holdout HC-257 is not reachable through this module at all: the development
loader rejects any source outside HC-244 / HC-252 before an access grant is requested
or a file is opened.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.specification import canonical_digest

AUTHORIZATION_PATH: Final = "configs/phase4b_authorization.json"
PROTOCOL_PATH: Final = "configs/model_development_protocol_v1.json"
AUTHORIZED_SOURCES: Final = ("HC-244", "HC-252")
PROHIBITED_SOURCES: Final = ("HC-257",)
AUTHORIZED_ON: Final = "2026-12-04"


class RealDataNotAuthorizedError(PermissionError):
    """Real-data modeling was requested without a frozen protocol and authorization."""


class UnauthorizedScopeError(PermissionError):
    """A scenario, source or feature policy outside the authorization was requested."""


def build_authorization(root: Path, *, protocol_commit: str) -> dict[str, Any]:
    """Authorization record naming the frozen protocol (written once, by the operator)."""
    from healthcare_cost.modeling import spec

    protocol = json.loads((root / PROTOCOL_PATH).read_text("utf-8"))
    if protocol.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError("only a FROZEN protocol can be authorized")
    amendment = json.loads(
        (root / "configs/amendments/research_spec_v1_amendment_002.json").read_text()
    )
    doc: dict[str, Any] = {
        "document": "phase4b_authorization",
        "schema_version": 1,
        "authorized_scope": "development_fitting",
        "opens_holdout": False,
        "protocol_digest_sha256": protocol["integrity"]["protocol_digest_sha256"],
        "protocol_tag": protocol["freeze"]["tag"],
        "protocol_commit": protocol_commit,
        "amendment_002_digest_sha256": amendment["integrity"][
            "amendment_digest_sha256"
        ],
        "authorized_sources": list(AUTHORIZED_SOURCES),
        "prohibited_sources": list(PROHIBITED_SOURCES),
        "authorized_scenarios": [s["name"] for s in spec.SCENARIO_PLAN],
        "authorized_feature_policies": list(spec.FEATURE_POLICIES),
        "expected_cohort_A": {"HC-244": 6579, "HC-252": 8109},
        "authorized_on": AUTHORIZED_ON,
        "authorized_by": "project owner (human-review decision opening Phase 4B); identity not cryptographically verified",
        "statement": "authorizes development-only fitting of the frozen model-development protocol on HC-244 and HC-252; it grants no permission to modify the protocol, open HC-257, evaluate on the holdout, fit predictive distributions, develop calibrators or simulate portfolios",
    }
    doc["integrity"] = {
        "authorization_digest_sha256": canonical_digest(doc),
        "digest_convention": "sha256 of canonical JSON of every top-level field except 'integrity'",
    }
    return doc


def require_authorization(
    root: Path, *, protocol_path: str = PROTOCOL_PATH
) -> dict[str, Any]:
    from healthcare_cost.modeling import protocol  # local import: avoids a cycle

    path = root / protocol_path
    if not path.is_file():
        raise RealDataNotAuthorizedError(
            "the model-development protocol does not exist"
        )
    doc = json.loads(path.read_text("utf-8"))
    if doc.get("status") != "FROZEN":
        raise RealDataNotAuthorizedError(
            f"protocol status is {doc.get('status')!r}; real-data fitting requires FROZEN"
        )
    report = protocol.verify_protocol(root, protocol_path=protocol_path)
    if report["problems"]:
        raise RealDataNotAuthorizedError(
            "protocol does not verify: " + "; ".join(report["problems"])
        )
    auth_path = root / AUTHORIZATION_PATH
    if not auth_path.is_file():
        raise RealDataNotAuthorizedError("no Phase 4B authorization file exists")
    auth = json.loads(auth_path.read_text("utf-8"))
    digest = doc["integrity"]["protocol_digest_sha256"]
    if auth.get("protocol_digest_sha256") != digest:
        raise RealDataNotAuthorizedError(
            "authorization does not name this protocol digest"
        )
    if (
        auth.get("authorized_scope") != "development_fitting"
        or auth.get("opens_holdout") is not False
    ):
        raise RealDataNotAuthorizedError(
            "authorization scope must be development_fitting only"
        )
    if tuple(auth.get("authorized_sources", ())) != AUTHORIZED_SOURCES:
        raise RealDataNotAuthorizedError(
            "authorization must name exactly the development sources HC-244 and HC-252"
        )
    if not set(PROHIBITED_SOURCES) <= set(auth.get("prohibited_sources", ())):
        raise RealDataNotAuthorizedError("authorization must prohibit HC-257")
    if set(auth["authorized_sources"]) & set(PROHIBITED_SOURCES):
        raise RealDataNotAuthorizedError("a prohibited source is authorized")
    stored = auth.get("integrity", {}).get("authorization_digest_sha256")
    if stored != canonical_digest(auth):
        raise RealDataNotAuthorizedError("authorization digest does not recompute")
    return auth  # type: ignore[no-any-return]


def require_scope(
    auth: dict[str, Any],
    *,
    scenario: str | None = None,
    policy: str | None = None,
    source: str | None = None,
) -> None:
    """Refuse a scenario, feature policy or source the authorization does not name."""
    if scenario is not None and scenario not in auth.get("authorized_scenarios", ()):
        raise UnauthorizedScopeError(f"scenario {scenario!r} is not authorized")
    if policy is not None and policy not in auth.get("authorized_feature_policies", ()):
        raise UnauthorizedScopeError(f"feature policy {policy!r} is not authorized")
    if source is not None and source not in auth.get("authorized_sources", ()):
        raise UnauthorizedScopeError(f"source {source!r} is not authorized")
