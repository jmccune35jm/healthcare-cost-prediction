"""Independent bounded rerun of a predeclared unit subset (distinct from regeneration).

Report regeneration reads stored artifacts.  This module instead recomputes the
subset *from the frozen inputs*: it re-estimates the dependence, anchoring and
reference analyses, re-derives the latent correlation from its own dependence
analysis, and re-simulates, re-composes and refits the selected units into a fresh
git-ignored directory, then compares every number with the original run.

The subset is declared here, before the comparison is made, for coverage and not for
convenience: it spans every code path (independent, household-dependent, shocks,
tail stress, extended replications, an anchored construction, an empirical baseline,
a composition unit, two parameter refits and the three analyses).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.financial_risk import executor, guard, inputs, spec
from healthcare_cost.financial_risk.store import FinancialRiskStore, to_plain
from healthcare_cost.modeling import loader
from healthcare_cost.modeling.artifacts import assert_git_ignored
from healthcare_cost.uncertainty import executor as executor5

RERUN_ID: Final = "phase6_rerun_check"
SUBSET: Final = (
    "analysis|dependence",
    "analysis|anchoring",
    "analysis|reference",
    "sim|D2|indep|N1000",
    "sim|D2|hh_hat|N1000",
    "sim|D1|indep|N1000",
    "sim|B1|hh_hat|N1000",
    "sim|D2_ols|indep|N1000",
    "sim|D2|indep|N500",
    "composition|500",
    "refit|00",
    "refit|17",
)
#: same machine and software: strict; a different platform would use 1e-6
TOLERANCE_SAME_MACHINE: Final = 1e-12
TOLERANCE_CROSS_PLATFORM: Final = 1e-6
IGNORED_KEYS: Final = frozenset({"seconds"})


class RerunError(RuntimeError):
    """The rerun directory is not empty or the rerun could not start."""


def compare(a: Any, b: Any, tol: float, path: str = "") -> tuple[float, list[str]]:
    """Largest relative difference of two JSON-like values and the mismatching paths."""
    worst = 0.0
    bad: list[str] = []
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        keys = (set(a) | set(b)) - IGNORED_KEYS
        for k in sorted(keys, key=str):
            if k not in a or k not in b:
                bad.append(f"{path}/{k}: present in only one record")
                continue
            w, p = compare(a[k], b[k], tol, f"{path}/{k}")
            worst, bad = max(worst, w), bad + p
        return worst, bad
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        if len(a) != len(b):
            return math.inf, [f"{path}: length {len(a)} != {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            w, p = compare(x, y, tol, f"{path}[{i}]")
            worst, bad = max(worst, w), bad + p
        return worst, bad
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return (0.0, []) if a == b else (math.inf, [f"{path}: {a!r} != {b!r}"])
    if isinstance(a, int | float) and isinstance(b, int | float):
        if a == b:
            return 0.0, []
        scale = max(abs(a), abs(b), 1e-300)
        rel = abs(a - b) / scale
        return (rel, [] if rel <= tol else [f"{path}: relative difference {rel:.3e}"])
    return (0.0, []) if a == b else (math.inf, [f"{path}: {a!r} != {b!r}"])


def compare_arrays(
    x: Mapping[str, np.ndarray], y: Mapping[str, np.ndarray], tol: float
) -> tuple[float, list[str]]:
    if set(x) != set(y):
        return math.inf, ["array names differ"]
    worst = 0.0
    bad: list[str] = []
    for k in sorted(x):
        if x[k].shape != y[k].shape:
            return math.inf, [f"{k}: shape differs"]
        scale = np.maximum(np.maximum(np.abs(x[k]), np.abs(y[k])), 1e-300)
        rel = float(np.max(np.abs(x[k] - y[k]) / scale)) if x[k].size else 0.0
        worst = max(worst, rel)
        if rel > tol:
            bad.append(f"{k}: relative difference {rel:.3e}")
    return worst, bad


def rerun(
    root: Path,
    *,
    run_id: str = spec.DEFAULT_RUN_ID,
    rerun_id: str = RERUN_ID,
    tolerance: float = TOLERANCE_SAME_MACHINE,
    log: Any = print,
) -> dict[str, Any]:
    """Recompute :data:`SUBSET` from scratch and compare with the original run."""
    auth = guard.require_authorization(root)
    for analysis in auth["authorized_analyses"]:
        guard.require_analysis(auth, analysis=analysis)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    data, _verification = loader.load_verified(root)
    inputs6 = executor.frozen_inputs(root)
    context = executor.unit_context(inputs6, data.digest())
    original = FinancialRiskStore(executor.run_directory(root, run_id), context)
    base = executor.run_directory(root, rerun_id)
    assert_git_ignored(base, root)
    if base.exists() and any(base.rglob("receipt.json")):
        raise RerunError(
            f"{base} already holds units; the rerun needs a fresh directory"
        )
    fresh = FinancialRiskStore(base, context)
    started = time.monotonic()
    fd = inputs.load_full_development(root, data, registry)
    analyses = executor.run_analyses(root, data, registry, fd, fresh, log)
    rho_hat = float(analyses["analysis|dependence"]["latent_correlation_used"])
    wanted = set(SUBSET)
    tasks = [t for t in executor.task_list(include_optional=True) if t["id"] in wanted]
    state: dict[str, Any] = {"fd": fd, "rho_hat": rho_hat}
    if any(t["kind"] == "refit" for t in tasks):
        base5 = executor5.run_directory(root, spec.PHASE5_RUN_ID)
        view, columns, c_value, alpha = executor.refit_context(
            root, data, registry, base5, executor5.frozen_inputs(root)
        )
        state.update(data=view, columns=columns, c_value=c_value, alpha=alpha)
    pool = executor.run_pool(
        tasks, fresh, state, deadline=None, workers=spec.MAX_WORKERS, log=log
    )
    comparisons: dict[str, Any] = {}
    for uid in SUBSET:
        rec_a, arr_a = original.load_unit(uid)
        rec_b, arr_b = fresh.load_unit(uid)
        w1, bad1 = compare(to_plain(rec_a), to_plain(rec_b), tolerance)
        w2, bad2 = compare_arrays(arr_a, arr_b, tolerance)
        comparisons[uid] = {
            "max_relative_difference_summary_values": w1,
            "max_relative_difference_series": w2,
            "mismatches": (bad1 + bad2)[:5],
            "passed": not (bad1 or bad2),
        }
    report = {
        "document": "phase6_independent_rerun",
        "schema_version": 1,
        "purpose": "independent recomputation of a predeclared subset from the frozen inputs; distinct from regenerating reports from stored artifacts",
        "subset": list(SUBSET),
        "tolerance_relative": tolerance,
        "tolerance_scope": f"same machine and software; {TOLERANCE_CROSS_PLATFORM} would apply across platforms",
        "latent_correlation_used_by_rerun": rho_hat,
        "units": comparisons,
        "failed_units_in_rerun": pool["failed"],
        "wall_seconds": round(time.monotonic() - started, 1),
        "passed": all(c["passed"] for c in comparisons.values()) and not pool["failed"],
    }
    return to_plain(report)  # type: ignore[no-any-return]
