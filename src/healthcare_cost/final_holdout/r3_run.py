"""Phase 7B-R3 command line: the durable bound resume and read-only status checks.

``python -m healthcare_cost.final_holdout.r3_run <command>``.

``execute`` consumes the R3 authorization on its first invocation and resumes the same
durable execution on every later one (see :mod:`r3_executor`).  It refuses unless the R3
recovery protocol is FROZEN and a separate, active, human-completed, single-use R3
authorization exists.  Run it as a long-lived background command (``block_until_ms: 0``
with ``AwaitShell`` where the tool supports it) so a shell lifecycle cannot interrupt it;
if it is interrupted anyway, running the same command again resumes the same execution.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from healthcare_cost.final_holdout import (
    protocol,
    r1_manifest,
    r3_executor,
    r3_ownership,
    spec,
)


def _run_dir(root: Path) -> Path:
    return root / spec.RUNS_DIR / r3_executor.RUN_NAME


def _digests(root: Path) -> tuple[str, str]:
    r3 = protocol.executor_modules_digest(root, protocol.R3_CORRECTED_EXECUTOR_MODULES)[
        0
    ]
    r1 = protocol.executor_modules_digest(root)[0]
    return r3, r1


def cmd_execute(root: Path) -> int:
    from healthcare_cost.final_holdout import run

    ledger = r3_ownership.AtomicLedger(_run_dir(root))
    r3, r1 = _digests(root)
    auth, expected, _doc = r3_executor.require_authorization(
        root, ledger, r3_executor_digest=r3, r1_executor_digest=r1
    )
    supplement = json.loads((root / r1_manifest.SUPPLEMENT_PATH).read_text("utf-8"))
    ctx = run.build_real_context(root, auth, run_name=r3_executor.RUN_NAME)
    ctx = replace(ctx, executor_digest=r3)
    out = r3_executor.execute_r3(ctx, supplement=supplement, expected=expected)
    print(json.dumps(out, sort_keys=True))
    return 0


def cmd_status(root: Path) -> int:
    """Lifecycle state, durable identity and checkpoint from the receipts only."""
    from healthcare_cost.final_holdout import receipts

    run_dir = _run_dir(root)
    out = r3_executor.describe(receipts.Ledger(run_dir), run_dir)
    out["r3_executor_modules_digest_sha256"] = _digests(root)[0]
    out["r3_authorization_present"] = (root / r3_executor.AUTH_PATH).is_file()
    print(json.dumps(out, sort_keys=True, default=str))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("execute")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    if args.command == "execute":
        return cmd_execute(args.root)
    return cmd_status(args.root)


if __name__ == "__main__":
    raise SystemExit(main())
