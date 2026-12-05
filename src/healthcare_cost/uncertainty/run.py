"""Command line of the Phase 5 executor layer.

``python -m healthcare_cost.uncertainty.run <command>``; commands are added as the
corresponding stage is implemented (``preflight``, ``reconcile-4b``, ...).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

RECONCILIATION_JSON = "reports/phase4b_engineering_reconciliation.json"
RECONCILIATION_MD = "reports/phase4b_engineering_reconciliation.md"
PREFLIGHT_JSON = "reports/phase5_preflight.json"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def cmd_preflight(root: Path, write: bool, pytest_summary: str | None) -> int:
    from healthcare_cost.uncertainty import preflight

    rec = preflight.run_preflight(root, pytest_summary=pytest_summary)
    text = preflight.dumps(rec)
    if write:
        _write(root / PREFLIGHT_JSON, text)
    print(text)
    return 0 if rec["ok"] else 1


def cmd_reconcile_4b(root: Path, run_id: str, write: bool) -> int:
    from healthcare_cost.modeling import develop, loader, spec
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import reconcile4b

    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    sc = {s["name"]: s for s in scenario_plan(None)}
    primary, _u, _v = develop.load_scenario(root, run_id, data, sc["primary"], registry)
    temporal, _u2, _v2 = develop.load_scenario(
        root, run_id, data, sc["panel26_to_panel27"], registry
    )
    rec = reconcile4b.reconcile(
        root,
        run_id,
        log_dir=root / "artifacts/model_runs",
        data=data,
        primary=primary,
        temporal=temporal,
    )
    rec["frozen_protocol_digest_sha256"] = json.loads(
        (root / "configs/model_development_protocol_v1.json").read_text("utf-8")
    )["integrity"]["protocol_digest_sha256"]
    rec["scenario_plan"] = [s["name"] for s in spec.SCENARIO_PLAN]
    text = json.dumps(rec, indent=2, sort_keys=True, default=float) + "\n"
    if write:
        _write(root / RECONCILIATION_JSON, text)
        _write(root / RECONCILIATION_MD, reconcile4b.render_markdown(rec))
    print(reconcile4b.render_markdown(rec))
    return 0


def cmd_ols_protocol(root: Path, write: bool) -> int:
    from healthcare_cost.uncertainty import ols_stability as ols

    doc = ols.build_protocol(root)
    if write:
        target = root / ols.PROTOCOL_PATH
        if target.exists():
            print("refusing to overwrite the frozen diagnostic protocol")
            return 2
        _write(target, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(doc["integrity"]["protocol_digest_sha256"])
    return 0


def cmd_ols_diagnostics(root: Path, run_id: str, write: bool) -> int:
    from healthcare_cost.modeling import develop, loader
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import ols_stability as ols

    problems = ols.verify_protocol(root)
    if problems:
        print("diagnostic protocol is not frozen/verified:", "; ".join(problems))
        return 3
    data, _ = loader.load_verified(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    sc = {s["name"]: s for s in scenario_plan(None)}
    _sp, units, _view = develop.load_scenario(
        root, run_id, data, sc["primary"], registry
    )
    res = ols.run_diagnostics(root, data, registry, units)
    proto = json.loads((root / ols.PROTOCOL_PATH).read_text("utf-8"))
    res["protocol_digest_sha256"] = proto["integrity"]["protocol_digest_sha256"]
    res["phase4_run_id"] = run_id
    text = json.dumps(res, indent=2, sort_keys=True, default=float) + "\n"
    md = ols.render_markdown(res)
    if write:
        _write(root / ols.RESULT_JSON, text)
        _write(root / ols.RESULT_MD, md)
    print(md)
    return 0 if not res["classification"]["substantive_defect_established"] else 4


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--write", action="store_true")
    p.add_argument("--pytest-summary", default=None)
    r = sub.add_parser("reconcile-4b")
    r.add_argument("--run-id", default="phase4b_run1")
    r.add_argument("--write", action="store_true")
    o = sub.add_parser("ols-protocol")
    o.add_argument("--write", action="store_true")
    d = sub.add_parser("ols-diagnostics")
    d.add_argument("--run-id", default="phase4b_run1")
    d.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    root: Path = args.root
    if args.command == "preflight":
        return cmd_preflight(root, args.write, args.pytest_summary)
    if args.command == "reconcile-4b":
        return cmd_reconcile_4b(root, args.run_id, args.write)
    if args.command == "ols-protocol":
        return cmd_ols_protocol(root, args.write)
    if args.command == "ols-diagnostics":
        return cmd_ols_diagnostics(root, args.run_id, args.write)
    return 2


if __name__ == "__main__":
    sys.exit(main())
