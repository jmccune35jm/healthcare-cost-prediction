"""Real-data guard: fitting on MEPS records needs a frozen protocol and authorization.

Phase 4A may only fit *synthetic* data.  Any loader of real person-level records for
modeling must call :func:`require_authorization`, which refuses unless

1. the model-development protocol verifies **and** its status is ``FROZEN``;
2. ``configs/phase4b_authorization.json`` exists, names that protocol digest, authorizes
   ``development_fitting`` only and does not open the holdout.

No such authorization exists in Phase 4A, so every real-data path raises.  The sealed
holdout HC-257 is not reachable through this module at all: the development loader
rejects any source outside HC-244 / HC-252 before an access grant is requested.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

AUTHORIZATION_PATH: Final = "configs/phase4b_authorization.json"
PROTOCOL_PATH: Final = "configs/model_development_protocol_v1.json"


class RealDataNotAuthorizedError(PermissionError):
    """Real-data modeling was requested without a frozen protocol and authorization."""


def require_authorization(
    root: Path, *, protocol_path: str = PROTOCOL_PATH
) -> dict[str, object]:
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
    return auth
