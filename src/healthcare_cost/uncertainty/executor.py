"""Guarded, checkpointed development-only executor of Phase 5 (executor layer).

Order of operations for a real run: Phase 5 authorization guard (frozen protocol, tag,
authorization naming its digest) -> read-only integrity preflight (archives, extracted
development files, sealed holdout) -> verified development loader (HC-244 / HC-252 only)
-> per scenario: scope check, verification of the Phase 4 units it carries forward,
context digest, resumable unit execution with an **append-only hash-chained manifest** of
invocations -> aggregate run summary.

This module contains no statistical choice: units, grids and rosters come from ``spec``
and ``nested``.  A wall-clock deadline is checked between units; completed units stay
valid and the same command resumes.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import cv, develop, loader, preflight, runner
from healthcare_cost.modeling import execute as exec4
from healthcare_cost.modeling import protocol as protocol4
from healthcare_cost.modeling.artifacts import assert_git_ignored, context_digest
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.uncertainty import guard, manifest, nested, spec
from healthcare_cost.uncertainty import protocol as protocol5
from healthcare_cost.uncertainty.store import UnitStore


class ExecutionRefusedError(RuntimeError):
    """The executor refused to start (preflight, authorization or scope)."""


def run_directory(root: Path, run_id: str) -> Path:
    return root / spec.RUNS_DIR / run_id


def frozen_inputs(root: Path) -> dict[str, str]:
    """Digests every Phase 5 checkpoint context must agree with."""
    proto5 = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    out = dict(exec4.frozen_context_inputs(root))
    out["phase4_protocol_digest"] = out.pop("protocol_digest")
    out["protocol5_digest"] = proto5["integrity"]["protocol_digest_sha256"]
    out["code5_digest"], _ = protocol5.procedure_code_digest(root)
    a1 = json.loads((root / aa.APPROVED_PATH).read_text("utf-8"))
    a2doc = json.loads((root / a2.APPROVED_PATH).read_text("utf-8"))
    out["amendments"] = hashlib.sha256(
        (
            a1["integrity"]["amendment_digest_sha256"]
            + a2doc["integrity"]["amendment_digest_sha256"]
        ).encode("ascii")
    ).hexdigest()
    out["spec_digest"] = si.FROZEN_V1_DIGEST
    out["protocol4_lock"] = hashlib.sha256(
        b"".join((root / n).read_bytes() for n in protocol4.LOCK_FILES)
    ).hexdigest()
    return out


def scenario_context(
    inputs: Mapping[str, str],
    data: ModelData,
    scenario: str,
    columns: Sequence[str],
    phase4_context_digest: str,
) -> dict[str, Any]:
    sc = spec.SCENARIOS[scenario]
    return {
        **inputs,
        "scenario": scenario,
        "fold_scheme": sc["fold_scheme"],
        "dataset_digest": data.digest(),
        "feature_policy_digest": runner.feature_policy_digest(columns),
        "fold_digest": cv.fold_digest(data, sc["fold_scheme"]),
        "phase4_run_id": spec.PHASE4_RUN_ID,
        "phase4_context_digest": phase4_context_digest,
        "mean_families": list(sc["mean_families"]),
        "candidates": list(spec.DIST_CANDIDATES),
        "seeds": {"model": spec.MODEL_SEED5, "bootstrap": spec.BOOTSTRAP_SEED},
    }


def unit_order(data: ModelData, scenario: str) -> list[tuple[int, str]]:
    scheme = spec.SCENARIOS[scenario]["fold_scheme"]
    return [
        (s.outer, name)
        for s in cv.outer_splits(data, scheme)
        for name in spec.units_for(scenario)
    ]


def run_units(
    data: ModelData,
    *,
    scenario: str,
    columns: tuple[str, ...],
    phase4_units: Mapping[str, Mapping[int, cv.UnitResult]],
    store: UnitStore,
    deadline: float | None = None,
    n_jobs: int = spec.MAX_WORKERS,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run (or resume) every unit of one scenario; returns an aggregate report."""
    sc = spec.SCENARIOS[scenario]
    scheme = sc["fold_scheme"]
    cache = cv.PrepCache()
    report: dict[str, Any] = {
        "scenario": scenario,
        "completed": [],
        "resumed": [],
        "pending": [],
        "failed": [],
        "timed_out": False,
        "model_fits": 0,
        "compute_seconds": 0.0,
    }
    order = unit_order(data, scenario)
    t0 = time.monotonic()
    for idx, (outer, name) in enumerate(order):
        key = store.unit_key(scenario, outer, name)
        if store.has_receipt(outer, name):
            store.verify_unit(outer, name)  # raises StaleArtifactError on mismatch
            report["resumed"].append(key)
            continue
        if deadline is not None and time.monotonic() >= deadline:
            report["timed_out"] = True
            report["pending"] = [
                store.unit_key(scenario, o, n)
                for o, n in order[idx:]
                if not store.has_receipt(o, n)
            ]
            break
        phase4_fold = {f: u[outer] for f, u in phase4_units.items() if outer in u}
        if name.startswith("cal_"):
            family = name.removeprefix("cal_")
            unit = nested.run_cal_unit(
                data,
                scenario=scenario,
                columns=columns,
                scheme=scheme,
                outer=outer,
                family=family,
                phase4_unit=phase4_fold[family],
                cache=cache,
                n_jobs=n_jobs,
            )
        else:
            unit = nested.run_dist_unit(
                data,
                scenario=scenario,
                columns=columns,
                scheme=scheme,
                outer=outer,
                candidate=name.removeprefix("dist_"),
                phase4=phase4_fold,
                cache=cache,
                n_jobs=n_jobs,
            )
        store.write_unit(unit)
        report["completed"].append(key)
        report["model_fits"] += unit.n_model_fits
        report["compute_seconds"] += unit.seconds
        if unit.failed:
            report["failed"].append({"unit": key, "reason": unit.failure_reason})
        if log:
            tag = "FAILED " + unit.failure_reason if unit.failed else "ok"
            log(f"{key}: {tag} ({unit.seconds:.1f}s, {unit.n_model_fits} fits)")
    report["wall_seconds"] = round(time.monotonic() - t0, 1)
    report["compute_seconds"] = round(report["compute_seconds"], 1)
    return report


def open_scenario(
    root: Path,
    data: ModelData,
    registry: Mapping[str, Any],
    name: str,
    base: Path,
    inputs: Mapping[str, str],
    plan4: Mapping[str, Any],
) -> tuple[UnitStore, ModelData, tuple[str, ...], Mapping[str, Mapping[int, Any]]]:
    """Scenario view, carried-forward Phase 4 units and the unit store of one scenario."""
    sc = spec.SCENARIOS[name]
    p4 = plan4[sc["phase4_scenario"]]
    _sp, units4, view = develop.load_scenario(
        root, spec.PHASE4_RUN_ID, data, p4, registry
    )
    ctx4, columns, _fams = exec4.scenario_context(root, view, p4, registry)
    ctx = scenario_context(inputs, view, name, columns, context_digest(ctx4))
    return UnitStore(base, name, ctx), view, columns, units4


def execute(
    root: Path,
    *,
    scenarios: Sequence[str] | None = None,
    run_id: str = spec.DEFAULT_RUN_ID,
    budget_minutes: float = 120.0,
    n_jobs: int = spec.MAX_WORKERS,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run (or resume) the requested scenarios on the verified development table."""
    auth = guard.require_authorization(root)
    pre = preflight.run_preflight(root)
    if not pre["ok"]:
        raise ExecutionRefusedError("preflight failed: " + "; ".join(pre["problems"]))
    names = list(scenarios) if scenarios else list(spec.SCENARIO_ORDER)
    unknown = [n for n in names if n not in spec.SCENARIOS]
    if unknown:
        raise ExecutionRefusedError(f"unknown scenario(s): {unknown}")
    for n in names:
        guard.require_scope(auth, scenario=n)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    data, verification = loader.load_verified(root)
    log("loaded and verified the development table")
    base = run_directory(root, run_id)
    assert_git_ignored(base, root)
    inputs = frozen_inputs(root)
    inv = manifest.new_invocation_id()
    manifest.append_record(
        base,
        kind="started",
        invocation_id=inv,
        payload={
            "scenarios": names,
            "protocol5_digest": inputs["protocol5_digest"],
            "dataset_digest": data.digest(),
            "n_jobs": n_jobs,
            "budget_minutes": budget_minutes,
        },
    )
    deadline = time.monotonic() + budget_minutes * 60.0
    started = time.monotonic()
    summary: dict[str, Any] = {
        "run_id": run_id,
        "invocation": inv[:8],
        "data_verification": verification,
        "scenarios": {},
        "timed_out": False,
    }
    plan4 = {s["name"]: s for s in exec4.scenario_plan(None)}
    for name in names:
        store, view, columns, units4 = open_scenario(
            root, data, registry, name, base, inputs, plan4
        )
        rep = run_units(
            view,
            scenario=name,
            columns=columns,
            phase4_units=units4,
            store=store,
            deadline=deadline,
            n_jobs=n_jobs,
            log=log,
        )
        summary["scenarios"][name] = rep
        if rep["timed_out"]:
            summary["timed_out"] = True
            log(f"stopped between units at the time limit in {name}")
            break
    summary["wall_seconds"] = round(time.monotonic() - started, 1)
    manifest.append_record(
        base,
        kind="finished",
        invocation_id=inv,
        payload={
            "timed_out": summary["timed_out"],
            "wall_seconds": summary["wall_seconds"],
            "scenarios": {
                n: {
                    "completed": len(r["completed"]),
                    "resumed": len(r["resumed"]),
                    "pending": len(r["pending"]),
                    "failed": r["failed"],
                    "model_fits": r["model_fits"],
                    "compute_seconds": r["compute_seconds"],
                }
                for n, r in summary["scenarios"].items()
            },
        },
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Run (or resume) Phase 5 development units"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--run-id", default=spec.DEFAULT_RUN_ID)
    parser.add_argument("--budget-minutes", type=float, default=120.0)
    args = parser.parse_args(argv)
    summary = execute(
        args.root,
        scenarios=args.scenarios,
        run_id=args.run_id,
        budget_minutes=args.budget_minutes,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    print(json.dumps(summary, indent=1, sort_keys=True, default=str))
    return 0 if not summary["timed_out"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
