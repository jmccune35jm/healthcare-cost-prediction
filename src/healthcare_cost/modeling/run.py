"""Command line for the Phase 4A pipeline.

Safe in Phase 4A (synthetic data or aggregates only)::

    python -m healthcare_cost.modeling.run plan
    python -m healthcare_cost.modeling.run synthetic-validate [--write]
    python -m healthcare_cost.modeling.run benchmark [--write]
    python -m healthcare_cost.modeling.run reconcile [--write]

Real-data execution (Phase 4B only)::

    python -m healthcare_cost.modeling.run execute --scenario primary ...

``execute`` refuses unless the protocol is FROZEN and a Phase 4B authorization naming
its digest exists (see ``guard``); it can never reach the sealed holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.modeling import budget, guard, protocol, runner, spec


def _write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(doc, indent=2, sort_keys=True, default=float) + "\n", "utf-8"
    )


def _registry(root: Path) -> dict[str, Any]:
    return json.loads((root / "configs/variable_registry.json").read_text("utf-8"))  # type: ignore[no-any-return]


def cmd_plan(root: Path) -> int:
    for item in budget.plan_fit_counts():
        print(json.dumps(item, sort_keys=True))
    return 0


def cmd_synthetic_validate(root: Path, write: bool) -> int:
    from healthcare_cost.modeling.synthetic_validation import run_synthetic_validation

    started = time.time()
    code_digest, _ = protocol.modeling_code_digest(root)
    report = run_synthetic_validation(_registry(root))
    report["modeling_code_digest_sha256"] = code_digest
    report["wall_seconds"] = round(time.time() - started, 1)
    if write:
        _write(root / protocol.SYNTHETIC_REPORT, report)
    print(f"checks={report['n_checks']} all_passed={report['all_passed']}")
    return 0 if report["all_passed"] else 1


def cmd_benchmark(root: Path, write: bool) -> int:
    registry = _registry(root)
    data = budget.realistic_size_data(registry)
    primary = budget.benchmark_units(
        data,
        runner.policy_columns(registry, "primary"),
        spec.SCENARIO_FAMILIES["primary"],
    )
    reduced = budget.benchmark_units(
        data,
        runner.policy_columns(registry, spec.REDUCED_POLICY),
        spec.H1_FAMILIES,
    )
    estimate = budget.estimate_runtime(primary)
    report = {
        "document": "model_pipeline_benchmark",
        "synthetic": True,
        "disclaimer": "timings are from seeded synthetic data of the size of cohort A, one outer fold per family, 2 threads; real convergence and tree depth may differ, so a 1.5x safety factor is applied",
        "n_rows": primary["n_rows"],
        "n_outer_training_rows": primary["n_outer_training_rows"],
        "primary_policy": primary,
        "reduced_policy": reduced,
        "estimate": estimate,
    }
    if write:
        _write(root / protocol.BENCHMARK_REPORT, report)
    print(json.dumps(estimate, indent=1))
    return 0


def cmd_reconcile(root: Path, write: bool) -> int:
    from healthcare_cost.modeling import reconcile

    eda = json.loads((root / "reports/exploratory_analysis.json").read_text("utf-8"))
    report = reconcile.build_report(root, eda)
    if write:
        _write(root / "reports/phase4a_reconciliation.json", report)
    print(
        "identical_for_every_person:",
        {
            sid: {y: v["identical_for_every_person"] for y, v in by.items()}
            for sid, by in report["accounting_identity"].items()
        },
    )
    return 0


def cmd_execute(root: Path, scenario: str) -> int:
    try:
        guard.require_authorization(root)
    except guard.RealDataNotAuthorizedError as e:
        print(f"refused: {e}")
        return 3
    print("authorization verified; the Phase 4B executor is not part of Phase 4A")
    return 4


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    for name in ("synthetic-validate", "benchmark", "reconcile"):
        sub.add_parser(name).add_argument("--write", action="store_true")
    e = sub.add_parser("execute")
    e.add_argument("--scenario", default="primary")
    args = parser.parse_args(argv)
    root: Path = args.root
    if args.command == "plan":
        return cmd_plan(root)
    if args.command == "synthetic-validate":
        return cmd_synthetic_validate(root, args.write)
    if args.command == "benchmark":
        return cmd_benchmark(root, args.write)
    if args.command == "reconcile":
        return cmd_reconcile(root, args.write)
    return cmd_execute(root, args.scenario)


if __name__ == "__main__":
    sys.exit(main())
