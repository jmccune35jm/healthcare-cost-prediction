"""Append-only, hash-chained execution manifests (Phase 5).

Phase 4B wrote one fixed-name ``run_manifest.json`` per run directory, so a later
invocation silently replaced the record of an earlier one.  Phase 5 never overwrites a
record: every invocation appends a uniquely identified ``started`` record *before* any
work and a ``finished`` record afterwards (an invocation that dies leaves a ``started``
record without a ``finished`` partner, which is itself evidence).  Each record names
the SHA-256 of the previous record, forming a chain that :func:`verify_chain` checks.

Records are created with exclusive-create semantics (``O_EXCL``); an existing file is
never opened for writing.  They hold aggregate settings and counts only.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

MANIFEST_DIR: Final = "manifests"
SCHEMA: Final = 1
GENESIS: Final = "0" * 64


class ManifestError(RuntimeError):
    """A manifest record is missing, altered, out of order or already exists."""


def _canonical(obj: Any) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=float
    ).encode("ascii")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _records(base: Path) -> list[Path]:
    d = base / MANIFEST_DIR
    return sorted(d.glob("record_*.json")) if d.is_dir() else []


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def append_record(
    base: Path,
    *,
    kind: str,
    invocation_id: str,
    payload: Mapping[str, Any],
) -> Path:
    """Append one record (``kind`` is ``started`` or ``finished``); never overwrites."""
    if kind not in ("started", "finished"):
        raise ManifestError(f"unknown record kind {kind!r}")
    d = Path(base) / MANIFEST_DIR
    d.mkdir(parents=True, exist_ok=True)
    existing = _records(Path(base))
    previous = GENESIS
    seq = 1
    if existing:
        last = existing[-1]
        previous = _sha256(last.read_bytes())
        seq = int(last.stem.split("_")[1]) + 1
    body = {
        "schema": SCHEMA,
        "sequence": seq,
        "kind": kind,
        "invocation_id": invocation_id,
        "recorded_utc": _utc_now(),
        "previous_record_sha256": previous,
        "payload": dict(payload),
    }
    path = d / f"record_{seq:06d}_{kind}_{invocation_id[:8]}.json"
    data = _canonical(body)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return path


def new_invocation_id() -> str:
    return uuid.uuid4().hex


def verify_chain(base: Path) -> dict[str, Any]:
    """Check sequence numbers, the hash chain and ``started``/``finished`` pairing."""
    problems: list[str] = []
    previous = GENESIS
    started: dict[str, int] = {}
    finished: dict[str, int] = {}
    records = _records(Path(base))
    for expected_seq, path in enumerate(records, start=1):
        raw = path.read_bytes()
        body = json.loads(raw)
        if body.get("sequence") != expected_seq:
            problems.append(f"{path.name}: sequence is not {expected_seq}")
        if body.get("previous_record_sha256") != previous:
            problems.append(f"{path.name}: hash chain broken")
        if _canonical(body) != raw:
            problems.append(f"{path.name}: not in canonical form (altered)")
        previous = _sha256(raw)
        inv = body.get("invocation_id", "")
        bucket = started if body.get("kind") == "started" else finished
        bucket[inv] = bucket.get(inv, 0) + 1
    interrupted = sorted(i for i in started if i not in finished)
    for inv in {**started, **finished}:
        if started.get(inv, 0) != 1 or finished.get(inv, 0) > 1:
            problems.append(f"invocation {inv[:8]}: duplicate or missing record")
    return {
        "n_records": len(records),
        "head_sha256": previous,
        "interrupted_invocations": [i[:8] for i in interrupted],
        "problems": problems,
        "ok": not problems,
    }
