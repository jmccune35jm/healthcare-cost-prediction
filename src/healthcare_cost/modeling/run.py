"""Command line for the Phase 4A pipeline.

Safe in Phase 4A (synthetic data or aggregates only)::

    python -m healthcare_cost.modeling.run plan
    python -m healthcare_cost.modeling.run synthetic-validate [--write]
    python -m healthcare_cost.modeling.run benchmark [--write]
    python -m healthcare_cost.modeling.run reconcile [--write]

Real-data execution (Phase 4B only)::

    python -m healthcare_cost.modeling.run authorize --protocol-commit <sha>
    python -m healthcare_cost.modeling.run verify-data
    python -m healthcare_cost.modeling.run execute --scenario primary [--run-id ID]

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


def cmd_authorize(root: Path, protocol_commit: str) -> int:
    """Write the Phase 4B authorization once (refuses to overwrite)."""
    path = root / guard.AUTHORIZATION_PATH
    if path.exists():
        print("refused: authorization already exists; it is never overwritten")
        return 3
    try:
        doc = guard.build_authorization(root, protocol_commit=protocol_commit)
    except guard.RealDataNotAuthorizedError as e:
        print(f"refused: {e}")
        return 3
    _write(path, doc)
    print(f"wrote {guard.AUTHORIZATION_PATH}")
    print("authorization digest", doc["integrity"]["authorization_digest_sha256"])
    return 0


def cmd_verify_data(root: Path) -> int:
    """Load the development table (authorized, development sources only) and verify it."""
    from healthcare_cost.modeling import loader

    try:
        _, report = loader.load_verified(root)
    except guard.RealDataNotAuthorizedError as e:
        print(f"refused: {e}")
        return 3
    except (loader.ModelDataError, loader.DevelopmentSourceError) as e:
        print(f"data verification failed: {e}")
        return 5
    print(json.dumps(report, indent=2, sort_keys=True, default=float))
    return 0


def cmd_execute(
    root: Path, scenario: str, run_id: str, budget_hours: float, n_jobs: int
) -> int:
    from healthcare_cost.modeling import execute
    from healthcare_cost.modeling.artifacts import StaleArtifactError

    names = [s for s in scenario.split(",") if s]
    try:
        summary = execute.execute(
            root,
            scenarios=names,
            run_id=run_id,
            budget_hours=budget_hours,
            n_jobs=n_jobs,
            log=lambda m: print(m, flush=True),
        )
    except (guard.RealDataNotAuthorizedError, guard.UnauthorizedScopeError) as e:
        print(f"refused: {e}")
        return 3
    except execute.ExecutionRefusedError as e:
        print(f"refused: {e}")
        return 3
    except StaleArtifactError as e:
        print(f"stale or corrupt artifact: {e}")
        return 6
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "data_verification"},
            indent=2,
            sort_keys=True,
            default=float,
        )
    )
    return 2 if summary["timed_out"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan")
    for name in ("synthetic-validate", "benchmark", "reconcile"):
        sub.add_parser(name).add_argument("--write", action="store_true")
    e = sub.add_parser("execute")
    e.add_argument("--scenario", default="primary", help="name, comma list, or all")
    e.add_argument("--run-id", default="phase4b_run1")
    e.add_argument("--budget-hours", type=float, default=spec.PLANNING_BUDGET_HOURS)
    e.add_argument("--n-jobs", type=int, default=spec.MAX_WORKERS)
    sub.add_parser("verify-data")
    sub.add_parser("authorize").add_argument("--protocol-commit", required=True)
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
    if args.command == "authorize":
        return cmd_authorize(root, args.protocol_commit)
    if args.command == "verify-data":
        return cmd_verify_data(root)
    return cmd_execute(root, args.scenario, args.run_id, args.budget_hours, args.n_jobs)


if __name__ == "__main__":
    sys.exit(main())
