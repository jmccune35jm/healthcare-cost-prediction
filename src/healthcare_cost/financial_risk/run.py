"""Command line of the Phase 6 executor layer.

``python -m healthcare_cost.financial_risk.run <command>``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

PREFLIGHT_JSON = "reports/phase6_preflight.json"
RECONCILE_JSON = "reports/phase5_reconciliation.json"
RECONCILE_MD = "reports/phase5_reconciliation.md"
#: paths that Phase 6 itself creates or edits (the preflight tolerates them)
PHASE6_PREFIXES = (
    "src/healthcare_cost/financial_risk/",
    "src/healthcare_cost/governance/current_state.py",
    "tests/test_phase6",
    "configs/authorized_subsequent_tags.json",
    "configs/financial_risk_protocol_v1.json",
    "configs/phase6_authorization.json",
    "docs/financial_risk_protocol.md",
    "docs/phase7_proposed_holdout_checklist.md",
    "docs/current_state_verification.md",
    "reports/",
    "notebooks/04_financial_risk.ipynb",
    "pyproject.toml",
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def cmd_preflight(root: Path, write: bool, pytest_summary: str | None) -> int:
    from healthcare_cost.financial_risk import preflight

    rec = preflight.run_preflight(
        root, allowed_prefixes=PHASE6_PREFIXES, pytest_summary=pytest_summary
    )
    text = preflight.dumps(rec)
    if write:
        _write(root / PREFLIGHT_JSON, text)
    print(text)
    return 0 if rec["ok"] else 1


def cmd_reconcile5(root: Path, write: bool) -> int:
    from healthcare_cost.financial_risk import reconcile5

    rec = reconcile5.reconcile(root)
    if write:
        _write(
            root / RECONCILE_JSON,
            json.dumps(rec, indent=1, sort_keys=True, default=float) + "\n",
        )
        _write(root / RECONCILE_MD, reconcile5.render_markdown(rec))
    print(json.dumps({"written": write}))
    return 0


def cmd_authorize(root: Path, write: bool) -> int:
    import subprocess

    from healthcare_cost.financial_risk import guard, spec

    commit = subprocess.run(
        ["git", "rev-list", "-n", "1", spec.TAG],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout.strip()
    doc = guard.build_authorization(root, protocol_commit=commit)
    text = json.dumps(doc, indent=2, sort_keys=True) + "\n"
    if write:
        path = root / spec.AUTHORIZATION_PATH
        if path.exists():
            print("refusing to overwrite an existing authorization")
            return 2
        _write(path, text)
    print(doc["integrity"]["authorization_digest_sha256"])
    return 0


def cmd_rerun(root: Path, write: bool) -> int:
    from healthcare_cost.financial_risk import report, rerun_check

    rec = rerun_check.rerun(root, log=lambda m: print(m, flush=True))
    text = json.dumps(rec, indent=1, sort_keys=True) + "\n"
    if write:
        _write(root / report.RERUN_JSON, text)
    print(json.dumps({"passed": rec["passed"], "written": write}))
    return 0 if rec["passed"] else 1


def cmd_report(root: Path, write: bool) -> int:
    from healthcare_cost.financial_risk import report

    doc = report.compute(root)
    if write:
        report.write_json(root, doc)
    print(json.dumps({"written": write}))
    return 0


def cmd_render(root: Path, write: bool) -> int:
    from healthcare_cost.financial_risk import render

    render.render_all(root, write=write)
    print(json.dumps({"written": write}))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--write", action="store_true")
    p.add_argument("--pytest-summary", default=None)
    r = sub.add_parser("reconcile5")
    r.add_argument("--write", action="store_true")
    a = sub.add_parser("authorize")
    a.add_argument("--write", action="store_true")
    for name in ("rerun", "report", "render"):
        sub.add_parser(name).add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "rerun":
        return cmd_rerun(args.root, args.write)
    if args.command == "report":
        return cmd_report(args.root, args.write)
    if args.command == "render":
        return cmd_render(args.root, args.write)
    if args.command == "authorize":
        return cmd_authorize(args.root, args.write)
    if args.command == "preflight":
        return cmd_preflight(args.root, args.write, args.pytest_summary)
    if args.command == "reconcile5":
        return cmd_reconcile5(args.root, args.write)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
