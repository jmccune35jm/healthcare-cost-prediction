"""Phase 7B-R1 command line: the guarded corrected continuation and status checks.

``python -m healthcare_cost.final_holdout.r1_run <command>``.

``execute`` is the controlled continuation of the failed Phase 7B execution.  It is never
run by Phase 7B-R1: it refuses unless the recovery protocol is FROZEN and a separate,
active, human-completed, single-use recovery authorization exists that names every bound
identity (see :mod:`r1_executor`).  The original authorization is never accepted.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from healthcare_cost.final_holdout import (
    protocol,
    r1_executor,
    r1_manifest,
    receipts,
    spec,
)


def _ledger(root: Path) -> receipts.Ledger:
    return receipts.Ledger(root / spec.RUNS_DIR / r1_executor.RUN_NAME)


def cmd_execute(root: Path) -> int:
    from healthcare_cost.final_holdout import run

    ledger = _ledger(root)
    digest = protocol.executor_modules_digest(root)[0]
    auth, _expected, _rdoc = r1_executor.require_recovery_authorization(
        root, ledger, executor_digest=digest
    )
    supplement = json.loads((root / r1_manifest.SUPPLEMENT_PATH).read_text("utf-8"))
    ctx = run.build_real_context(root, auth, run_name=r1_executor.RUN_NAME)
    out = r1_executor.execute_r1(ctx, supplement=supplement)
    print(json.dumps(out, sort_keys=True))
    return 0


def cmd_status(root: Path) -> int:
    """Lifecycle state and recoverability from the receipts only (reads no record)."""
    led = _ledger(root)
    ident = None
    reason = None
    try:
        ident = r1_executor.require_recoverable(led)
    except r1_executor.RecoveryDeniedError as e:
        reason = str(e)
    print(
        json.dumps(
            {
                "state": led.state(),
                "n_receipts": len(led.receipts()),
                "chain_problems": led.verify(),
                "recoverable": ident is not None,
                "not_recoverable_reason": reason,
                "failed_execution_digest_sha256": None
                if ident is None
                else ident["failed_execution_digest_sha256"],
                "corrected_executor_modules_digest_sha256": protocol.executor_modules_digest(
                    root
                )[0],
                "recovery_authorization_present": (
                    root / r1_executor.RECOVERY_AUTH_PATH
                ).is_file(),
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_verify(root: Path) -> int:
    """Supplement integrity (static) and the original manifest."""
    problems = r1_manifest.verify_supplement(root)
    print(json.dumps({"supplement_problems": problems}, sort_keys=True))
    return 0 if not problems else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("execute")
    sub.add_parser("status")
    sub.add_parser("verify")
    args = parser.parse_args(argv)
    if args.command == "execute":
        return cmd_execute(args.root)
    if args.command == "status":
        return cmd_status(args.root)
    return cmd_verify(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
