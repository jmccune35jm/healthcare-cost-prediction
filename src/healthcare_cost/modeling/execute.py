"""Guarded, checkpointed development-only executor (Phase 4B).

``execute`` walks the scenarios of the frozen protocol (``spec.SCENARIO_PLAN``) in
priority order and runs each unit through the *frozen* procedure
(``cv.run_unit`` via ``runner.execute_scenario``).  This module only wires data in and
artifacts out; it contains no statistical choice.  Order of operations:

1. the authorization guard (frozen protocol + authorization naming its digest);
2. the read-only integrity preflight (archives, extracted development files, sealed
   holdout);
3. the guarded loader (HC-244 / HC-252 only) and its invariant checks;
4. per scenario: scope check, context digest (protocol, specification, amendments,
   dataset, feature policy, folds, frozen code, lock, seeds, grids, roster), artifact
   store under git-ignored ``artifacts/``, resumable unit execution;
5. a run manifest of aggregate counts.

A wall-clock deadline is checked *between* units; completed units stay valid and the
same command resumes.  Grids, folds, rosters and the objective are never altered.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from healthcare_cost.governance import amendment_002 as a2
from healthcare_cost.governance import amendment_approval as aa
from healthcare_cost.governance import spec_integrity as si
from healthcare_cost.modeling import guard, loader, preflight, protocol, runner, spec
from healthcare_cost.modeling.artifacts import (
    ArtifactStore,
    assert_git_ignored,
    write_run_manifest,
)
from healthcare_cost.modeling.data import ModelData

RUNS_DIR: Final = "artifacts/model_runs"
DEFAULT_RUN_ID: Final = "phase4b_run1"


class ExecutionRefusedError(RuntimeError):
    """The executor refused to start (preflight, authorization or scope)."""


def scenario_plan(names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Scenario entries in priority order; unknown names are refused."""
    plan = sorted(spec.SCENARIO_PLAN, key=lambda s: s["priority"])
    if names is None or list(names) == ["all"]:
        return plan
    known = {s["name"] for s in plan}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ExecutionRefusedError(f"unknown scenario(s): {unknown}")
    chosen = set(names)
    return [s for s in plan if s["name"] in chosen]


def nominal_view(data: ModelData) -> ModelData:
    """Sensitivity G: the same persons with nominal outcomes and nominal dollar features."""
    if data.nominal is None or data.y_nominal is None or data.y_prev_nominal is None:
        raise ExecutionRefusedError("nominal sensitivity needs the nominal table")
    return dataclasses.replace(
        data,
        y=data.y_nominal,
        y_prev=data.y_prev_nominal,
        features=data.nominal,
    )


def run_directory(root: Path, run_id: str) -> Path:
    return root / RUNS_DIR / run_id


def frozen_context_inputs(root: Path) -> dict[str, str]:
    """Digests every checkpoint context must agree with (read from committed records)."""
    proto = json.loads((root / protocol.PROTOCOL_PATH).read_text("utf-8"))
    a1 = json.loads((root / aa.APPROVED_PATH).read_text("utf-8"))
    amend2 = json.loads((root / a2.APPROVED_PATH).read_text("utf-8"))
    code_digest, _ = protocol.modeling_code_digest(root)
    amendments = hashlib.sha256(
        (
            a1["integrity"]["amendment_digest_sha256"]
            + "|"
            + amend2["integrity"]["amendment_digest_sha256"]
        ).encode("ascii")
    ).hexdigest()
    lock = hashlib.sha256()
    for name in protocol.LOCK_FILES:
        lock.update((root / name).read_bytes())
    return {
        "protocol_digest": proto["integrity"]["protocol_digest_sha256"],
        "spec_digest": si.FROZEN_V1_DIGEST,
        "amendment_digest": amendments,
        "code_digest": code_digest,
        "lock_sha256": lock.hexdigest(),
    }


def scenario_context(
    root: Path,
    data: ModelData,
    scenario: Mapping[str, Any],
    registry: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[str, ...], tuple[str, ...]]:
    columns = runner.policy_columns(registry, scenario["policy"])
    families = tuple(spec.SCENARIO_FAMILIES[scenario["name"]])
    inputs = frozen_context_inputs(root)
    ctx = runner.make_context(
        scenario=scenario["name"],
        scheme=scenario["fold_scheme"],
        columns=columns,
        data=data,
        nominal=scenario["name"] == "nominal_dollars",
        families=families,
        **inputs,
    )
    return ctx, columns, families


def execute(
    root: Path,
    *,
    scenarios: Sequence[str] | None = None,
    run_id: str = DEFAULT_RUN_ID,
    budget_hours: float = spec.PLANNING_BUDGET_HOURS,
    n_jobs: int = spec.MAX_WORKERS,
    data: ModelData | None = None,
    skip_preflight: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run (or resume) the requested scenarios; returns an aggregate summary.

    ``data`` may be supplied by tests (synthetic tables); real runs load the verified
    development table.  ``skip_preflight`` is for synthetic tests only and is refused
    when ``data`` is not supplied.
    """
    if data is None and skip_preflight:
        raise ExecutionRefusedError("preflight cannot be skipped for real data")
    auth = guard.require_authorization(root)
    if not skip_preflight:
        pre = preflight.run_preflight(root)
        if not pre["ok"]:
            raise ExecutionRefusedError(
                "preflight failed: " + "; ".join(pre["problems"])
            )
    plan = scenario_plan(scenarios)
    for sc in plan:
        guard.require_scope(auth, scenario=sc["name"], policy=sc["policy"])
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    if data is None:
        data, verification = loader.load_verified(root)
        log("loaded and verified the development table")
    else:
        data.validate()
        verification = {"synthetic_or_supplied_table": True}
    base = run_directory(root, run_id)
    assert_git_ignored(base, root)
    deadline = time.monotonic() + budget_hours * 3600.0
    started = time.monotonic()
    summary: dict[str, Any] = {
        "run_id": run_id,
        "protocol_digest_sha256": auth["protocol_digest_sha256"],
        "budget_hours": budget_hours,
        "data_verification": verification,
        "scenarios": {},
        "timed_out": False,
    }
    for sc in plan:
        if sc["kind"] == "evaluation_only":
            summary["scenarios"][sc["name"]] = {"kind": "evaluation_only"}
            continue
        view = nominal_view(data) if sc["name"] == "nominal_dollars" else data
        ctx, columns, families = scenario_context(root, view, sc, registry)
        store = ArtifactStore(base, sc["name"], ctx)
        rep = runner.execute_scenario(
            view,
            scenario=sc["name"],
            columns=columns,
            scheme=sc["fold_scheme"],
            families=families,
            store=store,
            deadline=deadline,
            n_jobs=n_jobs,
            log=log,
        )
        summary["scenarios"][sc["name"]] = {
            "completed": len(rep.completed),
            "resumed": len(rep.resumed),
            "pending": rep.pending,
            "seconds": round(rep.seconds, 1),
            "timed_out": rep.timed_out,
        }
        if rep.timed_out:
            summary["timed_out"] = True
            log(f"stopped between units at the time limit in {sc['name']}")
            break
    summary["wall_seconds"] = round(time.monotonic() - started, 1)
    write_run_manifest(base, summary)
    return summary


class InvalidPredictionError(ValueError):
    """A stored, non-failed unit carries invalid predictions."""


def validate_units(
    units: Mapping[str, Mapping[int, Any]],
) -> dict[str, Any]:
    """Every non-failed unit must hold finite, nonnegative predictions of its fold.

    Failed units are legitimate (they are recorded and handled by the per-partition
    failure policy); a *successful* unit with non-finite or negative final predictions,
    or whose raw and final predictions disagree beyond the nonnegative rule, is refused.
    """
    import numpy as np

    n_ok = n_failed = 0
    for family, by_outer in units.items():
        for outer, u in by_outer.items():
            if u.failed:
                n_failed += 1
                continue
            p, raw = u.pred, u.pred_raw
            if p is None or raw is None or p.shape != u.evaluation_rows.shape:
                raise InvalidPredictionError(f"{family}/outer{outer}: shape mismatch")
            if not (np.all(np.isfinite(p)) and np.all(np.isfinite(raw))):
                raise InvalidPredictionError(f"{family}/outer{outer}: non-finite")
            if np.any(p < 0):
                raise InvalidPredictionError(f"{family}/outer{outer}: negative")
            if not np.allclose(p, np.maximum(raw, 0.0), rtol=0.0, atol=0.0):
                raise InvalidPredictionError(
                    f"{family}/outer{outer}: final differs from max(raw, 0)"
                )
            n_ok += 1
    return {"valid_units": n_ok, "failed_units": n_failed}
