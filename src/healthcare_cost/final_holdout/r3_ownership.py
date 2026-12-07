"""Phase 7B-R3: exclusive execution ownership, atomic receipt publication, signals.

Three small mechanisms that the durable bound resume (:mod:`r3_executor`) relies on.  They
read no holdout record and change no scientific code.

* :class:`ExecutionLock` gives one process at a time the right to advance the execution.
  Ownership is an operating-system advisory lock (``flock``) on a file in the run
  directory, *not* a process id: the kernel releases the lock when the owner dies for any
  reason (including ``SIGKILL``), so a held lock proves a live owner and a free lock proves
  that any earlier owner record is stale, independent of pid reuse.  The previous owner
  record (pid, host, invocation id) is returned only as audit information.  A previous
  owner on another host cannot be judged by a local lock and is refused.
* :class:`AtomicLedger` publishes every receipt atomically: the canonical bytes are written
  and synced to a private temporary file and then ``link``-ed to the final receipt name
  (which fails if the name exists), so a crash can never leave a partial receipt and two
  writers can never both create the same sequence number.  The bytes are identical to those
  of the unmodified :class:`receipts.Ledger`; verification is unchanged.  Handled signals
  are blocked while a receipt is being published.
* :func:`install_interrupt_handlers` turns ``SIGTERM``/``SIGHUP``/``SIGINT`` into
  :class:`ProcessInterrupted` (a ``BaseException``): a *process interruption*, never a
  material execution failure, so it does not write ``FAILED_FOR_REVIEW``.

Limits (documented, not hidden): ``flock`` is advisory and local; a receipt chain without an
external anchor cannot detect deletion of its last receipts; ``SIGKILL`` and power loss
cannot be handled, only recovered from.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import socket
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import FrameType
from typing import Any, Final

from healthcare_cost.final_holdout import receipts, spec

LOCK_NAME: Final = "r3_execution.lock"
HANDLED_SIGNALS: Final = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
TEMP_PREFIX: Final = ".tmp_receipt_"


class OwnershipError(RuntimeError):
    """The execution is owned by another live invocation or ownership is unclear."""


class ProcessInterrupted(BaseException):
    """A handled signal ended the process (an interruption, not a material failure)."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"interrupted by signal {signum}")
        self.signum = int(signum)


# ----------------------------------------------------------------------- signals
@contextlib.contextmanager
def signals_blocked() -> Iterator[None]:
    """Defer handled signals while a short critical section runs."""
    old = signal.pthread_sigmask(signal.SIG_BLOCK, set(HANDLED_SIGNALS))
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)


def install_interrupt_handlers() -> Callable[[], None]:
    """Install handlers (main thread only); returns a function that restores them."""

    def handler(signum: int, _frame: FrameType | None) -> None:
        raise ProcessInterrupted(signum)

    previous = {s: signal.signal(s, handler) for s in HANDLED_SIGNALS}

    def restore() -> None:
        for s, h in previous.items():
            signal.signal(s, h)

    return restore


# ----------------------------------------------------------------- atomic receipts
def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class AtomicLedger(receipts.Ledger):
    """:class:`receipts.Ledger` with atomic, crash-safe receipt publication."""

    def append(
        self, state: str, payload: Mapping[str, Any], *, kind: str = "start"
    ) -> Path:
        if state not in (*spec.STATES, receipts.FAILURE_STATE, "NOTE"):
            raise receipts.LifecycleError(f"unknown state {state!r}")
        self.dir.mkdir(parents=True, exist_ok=True)
        with signals_blocked():
            files = self._files()
            prev = receipts._sha(files[-1].read_bytes()) if files else receipts.GENESIS
            current = self.state()
            if state in spec.STATES:
                self._check_transition(current, state, kind)
            record = {
                "schema": receipts.SCHEMA,
                "sequence": len(files) + 1,
                "state": state,
                "kind": kind,
                "previous_receipt_sha256": prev,
                "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "payload": dict(payload),
            }
            path = self.dir / f"receipt_{record['sequence']:04d}_{state}.json"
            data = receipts._canonical(record)
            tmp = self.dir / f"{TEMP_PREFIX}{os.getpid()}_{uuid.uuid4().hex}"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(fd, view) :]
                os.fsync(fd)
            finally:
                os.close(fd)
            try:
                try:
                    os.link(tmp, path)  # atomic and exclusive: fails if the name exists
                except FileExistsError as exc:
                    raise receipts.ReceiptError(f"{path.name} already exists") from exc
            finally:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(tmp)
            _fsync_dir(self.dir)
        return path

    def stale_temporary_files(self) -> list[str]:
        """Unpublished temporary receipts left by an interrupted writer (never trusted)."""
        if not self.dir.is_dir():
            return []
        return sorted(p.name for p in self.dir.glob(f"{TEMP_PREFIX}*"))

    def remove_stale_temporary_files(self) -> list[str]:
        names = self.stale_temporary_files()
        for n in names:
            with contextlib.suppress(FileNotFoundError):
                os.chmod(self.dir / n, 0o600)
                os.unlink(self.dir / n)
        return names


# ----------------------------------------------------------------- exclusive owner
class ExecutionLock:
    """Exclusive, kernel-backed ownership of one execution (see the module docstring)."""

    def __init__(self, run_dir: Path, *, durable_execution_id: str) -> None:
        self.path = Path(run_dir) / LOCK_NAME
        self.durable_execution_id = durable_execution_id
        self.invocation_id = uuid.uuid4().hex
        self._fd: int | None = None
        self.previous_owner: dict[str, Any] | None = None

    def owner_record(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "invocation_id": self.invocation_id,
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "durable_execution_id_sha256": self.durable_execution_id,
        }

    def acquire(self) -> ExecutionLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise OwnershipError(
                "another invocation currently owns this execution (exclusive lock "
                "held); concurrent invocations are refused"
            ) from exc
        try:
            raw = os.pread(fd, 1 << 16, 0).decode("utf-8", "replace").strip()
            previous: dict[str, Any] | None = None
            if raw:
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    previous = {"unparseable_owner_record": True}
                else:
                    previous = parsed if isinstance(parsed, dict) else None
            if previous and previous.get("host") not in (None, socket.gethostname()):
                raise OwnershipError(
                    "the previous owner record names another host; staleness cannot "
                    "be established by a local lock; stop for human review"
                )
            self.previous_owner = previous
            os.ftruncate(fd, 0)
            os.pwrite(fd, json.dumps(self.owner_record(), sort_keys=True).encode(), 0)
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def previous_owner_is_stale(self) -> bool:
        """A previous owner never released its record: it ended without cleanup.

        The free lock proves that process is not alive; a released record is a clean end.
        """
        prev = self.previous_owner
        return prev is not None and not prev.get("released")

    def pid_alive_advisory(self) -> bool | None:
        """Advisory only: whether the previous owner's pid exists (never decisive)."""
        pid = (self.previous_owner or {}).get("pid")
        if not isinstance(pid, int):
            return None
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            os.ftruncate(fd, 0)
            os.pwrite(
                fd,
                json.dumps(
                    {**self.owner_record(), "released": True}, sort_keys=True
                ).encode(),
                0,
            )
            os.fsync(fd)
        finally:
            os.close(fd)  # closing drops the flock

    def __enter__(self) -> ExecutionLock:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()
