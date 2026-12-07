"""Append-only, hash-chained execution receipts and the one-time lifecycle.

Every state transition of the final holdout evaluation appends one immutable receipt
(exclusive-create, never rewritten) naming the SHA-256 of the previous receipt.  The
ledger enforces the lifecycle order, records the *first authorized record access* (after
which the holdout is no longer untouched), seals predictions (their digest is recorded
before any outcome is read) and classifies later invocations:

* ``resume``                    an interrupted execution under the same frozen protocol,
                                artifacts and authorization (never a new evaluation);
* ``deterministic_verification_rerun``  recomputation of the sealed evaluation that must
                                reproduce the recorded result digest;
* ``report_regeneration``       re-rendering aggregate reports from the recorded result;
* anything else (a *new evaluation*, a changed protocol, a post-access change) is
  refused: the holdout state is never silently reset.

Receipts hold aggregate settings, digests and counts only.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.final_holdout import spec

GENESIS: Final = "0" * 64
SCHEMA: Final = 1
RESUME_KINDS: Final = (
    "resume",
    "deterministic_verification_rerun",
    "report_regeneration",
)
FAILURE_STATE: Final = "FAILED_FOR_REVIEW"


class ReceiptError(RuntimeError):
    """A receipt is missing, altered, out of order or already exists."""


class LifecycleError(RuntimeError):
    """A lifecycle rule (order, one-time access, recovery) was violated."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=float
    ).encode("ascii")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_digest(arrays: Mapping[str, np.ndarray]) -> str:
    """Order-independent digest of named prediction arrays (sealing)."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name], dtype=np.float64)
        h.update(name.encode("ascii"))
        h.update(str(a.shape).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


class Ledger:
    """Receipt chain in ``base/receipts``."""

    def __init__(self, base: Path) -> None:
        self.base = Path(base)
        self.dir = self.base / "receipts"

    # ------------------------------------------------------------------ reading
    def _files(self) -> list[Path]:
        return sorted(self.dir.glob("receipt_*.json")) if self.dir.is_dir() else []

    def receipts(self) -> list[dict[str, Any]]:
        out = []
        for p in self._files():
            out.append(json.loads(p.read_text("ascii")))
        return out

    def state(self) -> str:
        """Last lifecycle state (``SEALED`` before any receipt)."""
        for r in reversed(self.receipts()):
            if r["state"] in spec.STATES:
                return str(r["state"])
        return "SEALED"

    def is_failed(self) -> bool:
        rs = self.receipts()
        return bool(rs) and rs[-1]["state"] == FAILURE_STATE

    def first_access_recorded(self) -> bool:
        return any(r["state"] == "EXTRACTED" for r in self.receipts())

    def first_receipt(self) -> dict[str, Any] | None:
        rs = self.receipts()
        return rs[0] if rs else None

    # ------------------------------------------------------------------ writing
    def append(
        self, state: str, payload: Mapping[str, Any], *, kind: str = "start"
    ) -> Path:
        if state not in (*spec.STATES, FAILURE_STATE, "NOTE"):
            raise LifecycleError(f"unknown state {state!r}")
        self.dir.mkdir(parents=True, exist_ok=True)
        files = self._files()
        prev = _sha(files[-1].read_bytes()) if files else GENESIS
        current = self.state()
        if state in spec.STATES:
            self._check_transition(current, state, kind)
        record = {
            "schema": SCHEMA,
            "sequence": len(files) + 1,
            "state": state,
            "kind": kind,
            "previous_receipt_sha256": prev,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "payload": dict(payload),
        }
        path = self.dir / f"receipt_{record['sequence']:04d}_{state}.json"
        data = _canonical(record)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        return path

    @staticmethod
    def _check_transition(current: str, new: str, kind: str) -> None:
        order = spec.STATES
        if kind == "start":
            if current != "SEALED" and new == "AUTHORIZED":
                raise LifecycleError(
                    "a second start is refused: the holdout evaluation is one-time; "
                    "use resume, a deterministic verification rerun or report "
                    "regeneration"
                )
            if order.index(new) != order.index(current) + 1:
                raise LifecycleError(f"illegal transition {current} -> {new}")
        elif kind == "resume":
            if order.index(new) != order.index(current) + 1:
                raise LifecycleError(f"illegal resume transition {current} -> {new}")
        else:
            raise LifecycleError(f"unknown transition kind {kind!r}")

    # --------------------------------------------------------------- verification
    def verify(self) -> list[str]:
        """Chain, order and seal problems (empty list = verified)."""
        problems: list[str] = []
        prev = GENESIS
        last_state = "SEALED"
        for p in self._files():
            raw = p.read_bytes()
            rec = json.loads(raw.decode("ascii"))
            if rec["previous_receipt_sha256"] != prev:
                problems.append(f"{p.name}: chain broken")
            if raw != _canonical(rec):
                problems.append(f"{p.name}: not canonical (altered)")
            if p.stat().st_mode & 0o222:
                problems.append(f"{p.name}: writable")
            st = rec["state"]
            if st in spec.STATES:
                if spec.STATES.index(st) != spec.STATES.index(last_state) + 1:
                    problems.append(f"{p.name}: out of order {last_state} -> {st}")
                last_state = st
            prev = _sha(raw)
        return problems

    def verify_seal(self, sealed_path: Path) -> bool:
        """The sealed predictions on disk still hash to the recorded digest."""
        for r in self.receipts():
            if r["state"] == "PREDICTIONS_SEALED":
                with np.load(sealed_path, allow_pickle=False) as z:
                    arrays = {k.replace("__", "/"): z[k] for k in z.files}
                return seal_digest(arrays) == r["payload"]["seal_digest_sha256"]
        return False

    def sealed_before_outcomes(self) -> bool:
        states = [r["state"] for r in self.receipts()]
        return "PREDICTIONS_SEALED" in states and (
            "OUTCOMES_READ" not in states
            or states.index("PREDICTIONS_SEALED") < states.index("OUTCOMES_READ")
        )

    # ------------------------------------------------------------------- recovery
    def classify_invocation(
        self, kind: str, *, protocol_digest: str, authorization_digest: str
    ) -> str:
        """Allowed continuation kinds; refuses anything that would reset the holdout."""
        first = self.first_receipt()
        if first is None:
            if kind != "start":
                raise LifecycleError("no execution exists to resume or verify")
            return "start"
        if kind == "start":
            raise LifecycleError(
                "the holdout evaluation was already started; a new start would reset "
                "its one-time state"
            )
        if kind not in RESUME_KINDS:
            raise LifecycleError(f"unknown invocation kind {kind!r}")
        p = first["payload"]
        if (
            p.get("protocol_digest_sha256") != protocol_digest
            or p.get("authorization_digest_sha256") != authorization_digest
        ):
            raise LifecycleError(
                "protocol or authorization differs from the one that started this run; "
                "stop for human review"
            )
        state = self.state()
        if kind == "resume" and state == "REPORTED":
            raise LifecycleError("the execution is complete; nothing to resume")
        if kind != "resume" and state != "REPORTED":
            raise LifecycleError(f"{kind} requires a completed execution")
        return kind
