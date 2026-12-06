"""Guarded, checkpointed, development-only executor of Phase 6 (executor layer).

Order of operations for a real run: Phase 6 authorization guard (frozen protocol, tag,
authorization naming its digest; chains the Phase 5 and Phase 4 guards) -> read-only
integrity preflight -> verified development loader (HC-244 / HC-252 only) -> verified
read of the accepted Phase 4/5 artifacts -> analyses in the parent (household
dependence, anchoring validation, reference functionals) -> a bounded worker pool of at
most two processes runs the prioritized core matrix, the composition resampling and the
parameter refits (each a unit with a receipt) -> an **append-only hash-chained
manifest** of invocations.

This module contains no statistical choice: units, sizes, seeds and rules come from
``spec`` and the procedure modules.  A wall-clock deadline is checked between units;
completed units stay valid and the same command resumes.  A failed unit is recorded
with its reason and is never retried silently.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import multiprocessing
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from healthcare_cost.financial_risk import (
    anchor_validation,
    anchoring,
    guard,
    population,
    refit,
    simulate,
    spec,
)
from healthcare_cost.financial_risk import protocol as protocol6
from healthcare_cost.financial_risk.inputs import FullDevelopment
from healthcare_cost.financial_risk.store import FinancialRiskStore, to_plain
from healthcare_cost.modeling import loader
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.artifacts import assert_git_ignored
from healthcare_cost.uncertainty import executor as executor5
from healthcare_cost.uncertainty import manifest

COMPOSITION_SIZES = tuple(spec.COMPOSITION_UNCERTAINTY["sizes"])
ANALYSES = ("analysis|dependence", "analysis|anchoring", "analysis|reference")


class ExecutionRefusedError(RuntimeError):
    """The executor refused to start (preflight, authorization or scope)."""


def run_directory(root: Path, run_id: str) -> Path:
    return root / spec.RUNS_DIR / run_id


def frozen_inputs(root: Path) -> dict[str, str]:
    """Digests every Phase 6 unit context must agree with."""
    out = dict(executor5.frozen_inputs(root))
    proto = json.loads((root / spec.PROTOCOL_PATH).read_text("utf-8"))
    out["protocol6_digest"] = proto["integrity"]["protocol_digest_sha256"]
    out["code6_digest"], _ = protocol6.procedure_code_digest(root)
    base5 = executor5.run_directory(root, spec.PHASE5_RUN_ID)
    out["phase5_manifest_head"] = manifest.verify_chain(base5)["head_sha256"]
    out["phase5_run_id"] = spec.PHASE5_RUN_ID
    return out


def unit_context(inputs: Mapping[str, str], dataset_digest: str) -> dict[str, Any]:
    return {
        **inputs,
        "dataset_digest": dataset_digest,
        "unit_schema": spec.UNIT_SCHEMA,
        "seeds": {
            "population": spec.POPULATION_SEED,
            "simulation": spec.SIM_SEED,
            "dependence": spec.DEPENDENCE_SEED,
            "parameter": spec.PARAMETER_SEED,
            "composition": spec.COMPOSITION_SEED,
            "risk_bootstrap": spec.RISK_BOOTSTRAP_SEED,
            "anchor_bootstrap": spec.ANCHOR_BOOTSTRAP_SEED,
        },
    }


# ------------------------------------------------------------------ task roster
def task_list(*, include_optional: bool = False) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = [
        {"id": f"sim|{u['id']}", "kind": "sim", "unit": u} for u in spec.core_units()
    ]
    tasks += [
        {"id": f"composition|{n}", "kind": "composition", "size": n}
        for n in COMPOSITION_SIZES
    ]
    tasks += [
        {"id": f"refit|{k:02d}", "kind": "refit", "refit": k}
        for k in range(spec.PARAMETER_UNCERTAINTY["refits"])
    ]
    if include_optional:
        tasks += [
            {"id": f"sim|{u['id']}", "kind": "sim", "unit": u}
            for u in spec.unit_matrix()
            if u["tier"] == "optional"
        ]
    return tasks


# --------------------------------------------------------------- unit computation
def build_marginals(
    fd: FullDevelopment, model: str, rows: np.ndarray
) -> tuple[Any, dict[str, Any] | None]:
    """Native or mean-anchored marginals of the population ``rows``."""
    if model in spec.NATIVE_MODELS:
        return fd.subset(model, rows), None
    family, anchor_name = model.split("_")
    base = fd.subset(family, rows)
    target = (fd.ols if anchor_name == "ols" else fd.ridge)[rows]
    return anchoring.anchor(base, target)


def run_sim_unit(
    unit: Mapping[str, Any], fd: FullDevelopment, rho_hat: float
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    n = int(unit["n"])
    pop = population.core_population(fd.pool, n)
    marg, anchor_report = build_marginals(fd, str(unit["model"]), pop.rows)
    rho = {"indep": 0.0, "hh_hat": rho_hat, "hh_hyp": spec.HYPOTHETICAL_RHO}[
        str(unit["dependence"])
    ]
    inp = simulate.SimInput(
        str(unit["id"]),
        marg,
        pop.household_index,
        float(rho),
        spec.derived_scenarios(shocks=bool(unit["shocks"]), tail=bool(unit["tail"])),
        observed_total=float(fd.y[pop.rows].sum()),
        tracked_pairs=simulate.tracked_pairs(pop.household_index),
    )
    series, history = simulate.run_unit(inp, max_reps=spec.max_reps(n))
    summary = simulate.summarize(inp, series, history)
    record = {
        "kind": "sim",
        "definition": dict(unit),
        "model_role": spec.MODEL_ROLES[str(unit["model"])],
        "population": {
            "target_size": n,
            "realized_size": pop.realized_size,
            "n_households": pop.n_households,
            "seed_words": list(pop.seed_words),
        },
        "unit_seed": int(inp.seed or 0),
        "anchoring": anchor_report,
        "summary": summary,
        "convergence_final": history[-1],
        "seconds": time.perf_counter() - t0,
        "failed": False,
    }
    return record, {"S_base": series.scenarios[spec.SCENARIO_BASE]["S"]}


def run_composition(size: int, fd: FullDevelopment) -> dict[str, Any]:
    t0 = time.perf_counter()
    models = {"D2": fd.d2, "D1": fd.d1}
    recs = [
        refit.composition_record(models, fd.pool, size, r)
        for r in range(spec.COMPOSITION_UNCERTAINTY["compositions"])
    ]
    return {
        "kind": "composition",
        "size": size,
        "summary": refit.summarize_composition(recs),
        "seconds": time.perf_counter() - t0,
        "failed": False,
    }


def run_refit(
    k: int,
    fd: FullDevelopment,
    data: Any,
    columns: tuple[str, ...],
    c_value: float,
    alpha: float,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rec = refit.parameter_refit_record(data, columns, fd.pool, c_value, alpha, k)
    rec["kind"] = "refit"
    rec["seconds"] = time.perf_counter() - t0
    return rec


# ------------------------------------------------------------------- worker side
_STATE: dict[str, Any] = {}


def _init(state: dict[str, Any]) -> None:
    _STATE.update(state)


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    kind = task["kind"]
    try:
        if kind == "sim":
            rec, arrays = run_sim_unit(task["unit"], _STATE["fd"], _STATE["rho_hat"])
        elif kind == "composition":
            rec, arrays = run_composition(task["size"], _STATE["fd"]), {}
        elif kind == "refit":
            rec, arrays = (
                run_refit(
                    task["refit"],
                    _STATE["fd"],
                    _STATE["data"],
                    _STATE["columns"],
                    _STATE["c_value"],
                    _STATE["alpha"],
                ),
                {},
            )
        else:
            raise ValueError(f"unknown task kind {kind!r}")
    except Exception as exc:  # recorded, never retried silently
        rec = {
            "kind": kind,
            "failed": True,
            "failure_reason": f"{type(exc).__name__}: {str(exc)[:200]}",
            "definition": {k: v for k, v in task.items() if k != "kind"},
            "seconds": 0.0,
        }
        arrays = {}
    return {"id": task["id"], "record": rec, "arrays": arrays}


@contextmanager
def _bounded_threads(n: int) -> Iterator[None]:
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in names}
    for k in names:
        os.environ[k] = str(n)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run_pool(
    tasks: Sequence[dict[str, Any]],
    store: FinancialRiskStore,
    state: dict[str, Any],
    *,
    deadline: float | None,
    workers: int = spec.MAX_WORKERS,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "completed": [],
        "resumed": [],
        "pending": [],
        "failed": [],
        "timed_out": False,
        "compute_seconds": 0.0,
    }
    todo: list[dict[str, Any]] = []
    for t in tasks:
        if store.has_receipt(t["id"]):
            store.verify_unit(t["id"])  # raises StaleArtifactError on mismatch
            report["resumed"].append(t["id"])
        else:
            todo.append(t)
    if not todo:
        return report
    t0 = time.monotonic()
    it = iter(todo)
    in_flight: dict[cf.Future[dict[str, Any]], dict[str, Any]] = {}
    exhausted = False
    with (
        _bounded_threads(1),
        cf.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init,
            initargs=(state,),
        ) as pool,
    ):

        def submit_next() -> None:
            nonlocal exhausted
            if exhausted:
                return
            if deadline is not None and time.monotonic() >= deadline:
                report["timed_out"] = True
                exhausted = True
                return
            task = next(it, None)
            if task is None:
                exhausted = True
                return
            in_flight[pool.submit(_run_task, task)] = task

        for _ in range(workers):
            submit_next()
        while in_flight:
            done, _ = cf.wait(in_flight, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                in_flight.pop(fut)
                res = fut.result()
                rec = res["record"]
                store.write_unit(res["id"], rec, res["arrays"] or None)
                report["completed"].append(res["id"])
                report["compute_seconds"] += float(rec.get("seconds", 0.0))
                if rec.get("failed"):
                    report["failed"].append(
                        {"unit": res["id"], "reason": rec.get("failure_reason")}
                    )
                if log:
                    tag = (
                        "FAILED " + str(rec.get("failure_reason"))
                        if rec.get("failed")
                        else "ok"
                    )
                    log(f"{res['id']}: {tag} ({rec.get('seconds', 0.0):.1f}s)")
                submit_next()
    report["pending"] = [t["id"] for t in todo if t["id"] not in report["completed"]]
    report["wall_seconds"] = round(time.monotonic() - t0, 1)
    report["compute_seconds"] = round(report["compute_seconds"], 1)
    return report


# ----------------------------------------------------------------------- analyses
def run_analyses(
    root: Path,
    data: Any,
    registry: Mapping[str, Any],
    fd: FullDevelopment,
    store: FinancialRiskStore,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Dependence, anchoring and reference functionals (parent process)."""
    from healthcare_cost.financial_risk import inputs

    done: dict[str, Any] = {}
    need = [a for a in ANALYSES if not store.has_receipt(a)]
    oof = None
    if "analysis|dependence" in need or "analysis|anchoring" in need:
        oof = inputs.load_out_of_fold(root, data, dict(registry))
    if "analysis|dependence" in need:
        t0 = time.perf_counter()
        assert oof is not None
        rec = anchor_validation.estimate_household_dependence(oof)
        rec.update(kind="analysis", seconds=time.perf_counter() - t0, failed=False)
        store.write_unit("analysis|dependence", rec)
        if log:
            log("analysis|dependence: ok")
    if "analysis|anchoring" in need:
        t0 = time.perf_counter()
        assert oof is not None
        rec = anchor_validation.evaluate_anchoring(oof)
        rec.update(kind="analysis", seconds=time.perf_counter() - t0, failed=False)
        store.write_unit("analysis|anchoring", rec)
        if log:
            log("analysis|anchoring: ok")
    if "analysis|reference" in need:
        ref: dict[str, Any] = {}
        for model, marg in (("D2", fd.d2), ("D1", fd.d1)):
            ref[model] = {
                str(n): {
                    **refit.functionals(
                        marg, population.core_population(fd.pool, n).rows
                    ),
                    "realized_size": population.core_population(
                        fd.pool, n
                    ).realized_size,
                }
                for n in refit.PARAMETER_SIZES
            }
        store.write_unit(
            "analysis|reference",
            {"kind": "analysis", "reference": ref, "seconds": 0.0, "failed": False},
        )
        if log:
            log("analysis|reference: ok")
    for a in ANALYSES:
        done[a] = store.load_unit(a)[0]
    return done


# -------------------------------------------------------------------------- run
def refit_context(
    root: Path,
    data: Any,
    registry: Mapping[str, Any],
    base5: Path,
    inputs5: Mapping[str, str],
) -> tuple[Any, tuple[str, ...], float, float]:
    """Hyperparameters held at their Phase 5 full-development selections."""
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import nested
    from healthcare_cost.uncertainty import spec as s5

    plan4 = {s["name"]: s for s in scenario_plan(None)}
    store5, view, columns, units4 = executor5.open_scenario(
        root, data, dict(registry), "full_development", base5, inputs5, plan4
    )
    outer = m4.FULL_DEVELOPMENT_OUTER
    fold4 = {f: u[outer] for f, u in units4.items() if outer in u}
    _cid, c_value = nested._logistic_c(fold4, "two_part")
    d2 = store5.load_unit(outer, f"dist_{s5.D2}")
    alpha = float(str(d2.summary["selected"]).split("=")[1])
    return view, tuple(columns), float(c_value), alpha


def execute(
    root: Path,
    *,
    run_id: str = spec.DEFAULT_RUN_ID,
    budget_minutes: float = float(spec.WALL_BUDGET_MINUTES),
    include_optional: bool = False,
    workers: int = spec.MAX_WORKERS,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run (or resume) the Phase 6 development-only analyses and the core matrix."""
    from healthcare_cost.financial_risk import inputs, preflight

    auth = guard.require_authorization(root)
    for analysis in auth["authorized_analyses"]:
        guard.require_analysis(auth, analysis=analysis)
    pre = preflight.run_preflight(root, allowed_prefixes=("",), verify_units=False)
    if not pre["ok"]:
        raise ExecutionRefusedError("preflight failed: " + "; ".join(pre["problems"]))
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    data, verification = loader.load_verified(root)
    log("loaded and verified the development table")
    base = run_directory(root, run_id)
    assert_git_ignored(base, root)
    inputs6 = frozen_inputs(root)
    store = FinancialRiskStore(base, unit_context(inputs6, data.digest()))
    inv = manifest.new_invocation_id()
    manifest.append_record(
        base,
        kind="started",
        invocation_id=inv,
        payload={
            "protocol6_digest": inputs6["protocol6_digest"],
            "code6_digest": inputs6["code6_digest"],
            "dataset_digest": data.digest(),
            "workers": workers,
            "budget_minutes": budget_minutes,
            "include_optional": include_optional,
        },
    )
    started = time.monotonic()
    deadline = started + budget_minutes * 60.0
    fd = inputs.load_full_development(root, data, registry)
    analyses = run_analyses(root, data, registry, fd, store, log)
    rho_hat = float(analyses["analysis|dependence"]["latent_correlation_used"])
    tasks = task_list(include_optional=include_optional)
    state: dict[str, Any] = {"fd": fd, "rho_hat": rho_hat}
    if any(t["kind"] == "refit" and not store.has_receipt(t["id"]) for t in tasks):
        base5 = executor5.run_directory(root, spec.PHASE5_RUN_ID)
        view, columns, c_value, alpha = refit_context(
            root, data, registry, base5, executor5.frozen_inputs(root)
        )
        state.update(data=view, columns=columns, c_value=c_value, alpha=alpha)
        log(f"refit hyperparameters held at C={c_value}, alpha={alpha}")
    rep = run_pool(tasks, store, state, deadline=deadline, workers=workers, log=log)
    summary = {
        "run_id": run_id,
        "invocation": inv[:8],
        "data_verification": verification,
        "latent_correlation_used": rho_hat,
        "pool": rep,
        "timed_out": rep["timed_out"],
        "wall_seconds": round(time.monotonic() - started, 1),
    }
    manifest.append_record(
        base,
        kind="finished",
        invocation_id=inv,
        payload=to_plain(
            {
                "timed_out": rep["timed_out"],
                "wall_seconds": summary["wall_seconds"],
                "completed": len(rep["completed"]),
                "resumed": len(rep["resumed"]),
                "pending": rep["pending"],
                "failed": rep["failed"],
                "compute_seconds": rep["compute_seconds"],
            }
        ),
    )
    return summary


def digest_of(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(to_plain(obj), sort_keys=True).encode("ascii")
    ).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Run (or resume) Phase 6 development units"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default=spec.DEFAULT_RUN_ID)
    parser.add_argument(
        "--budget-minutes", type=float, default=float(spec.WALL_BUDGET_MINUTES)
    )
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args(argv)
    summary = execute(
        args.root,
        run_id=args.run_id,
        budget_minutes=args.budget_minutes,
        include_optional=args.include_optional,
        log=lambda m: print(m, file=sys.stderr, flush=True),
    )
    print(json.dumps(to_plain(summary), indent=1, sort_keys=True))
    return 0 if not summary["timed_out"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
