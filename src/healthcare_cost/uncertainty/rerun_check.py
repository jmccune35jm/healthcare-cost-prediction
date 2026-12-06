"""Bounded independent rerun of Phase 5 units (executor layer).

Refits a small, predeclared subset of units from scratch (fresh preprocessing cache, no
reuse of any Phase 5 artifact) and compares every stored array with the refit.  This is
an *independent rerun* of model fitting, distinct from the deterministic regeneration of
the reports from the stored artifacts.  Only comparison statistics are written; no
person-level value leaves memory.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np

from healthcare_cost.modeling import cv, loader
from healthcare_cost.modeling import execute as exec4
from healthcare_cost.uncertainty import executor, guard, nested, spec

OUTPUT: Final = "reports/phase5_independent_rerun.json"
SUBSET: Final = (
    (
        "primary",
        0,
        (
            "cal_ols",
            "cal_ridge",
            "cal_two_part",
            "cal_hgb",
            *(f"dist_{c}" for c in spec.DIST_CANDIDATES),
        ),
    ),
    (
        "panel26_to_panel27",
        0,
        (
            "cal_ols",
            "dist_D1_two_part_gamma",
            "dist_D2_two_part_lognormal",
            "dist_D3_tweedie_cpg",
        ),
    ),
)
TOLERANCE: Final = 1e-8  # same-machine relative tolerance of the frozen protocol


def _max_rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a), 1.0))) if a.size else 0.0


def run(root: Path, run_id: str = spec.DEFAULT_RUN_ID) -> dict[str, Any]:
    guard.require_authorization(root)
    registry = json.loads((root / "configs/variable_registry.json").read_text("utf-8"))
    data, _verification = loader.load_verified(root)
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    plan4 = {s["name"]: s for s in exec4.scenario_plan(None)}
    rows: list[dict[str, Any]] = []
    for scenario, outer, names in SUBSET:
        store, view, columns, units4 = executor.open_scenario(
            root, data, registry, scenario, base, inputs, plan4
        )
        scheme = spec.SCENARIOS[scenario]["fold_scheme"]
        phase4_fold = {f: u[outer] for f, u in units4.items() if outer in u}
        for name in names:
            stored = store.load_unit(outer, name)
            if name.startswith("cal_"):
                family = name.removeprefix("cal_")
                fresh = nested.run_cal_unit(
                    view,
                    scenario=scenario,
                    columns=columns,
                    scheme=scheme,
                    outer=outer,
                    family=family,
                    phase4_unit=phase4_fold[family],
                    cache=cv.PrepCache(),
                    n_jobs=spec.MAX_WORKERS,
                )
            else:
                fresh = nested.run_dist_unit(
                    view,
                    scenario=scenario,
                    columns=columns,
                    scheme=scheme,
                    outer=outer,
                    candidate=name.removeprefix("dist_"),
                    phase4=phase4_fold,
                    cache=cv.PrepCache(),
                    n_jobs=spec.MAX_WORKERS,
                )
            diffs = {
                k: _max_rel_diff(stored.arrays[k], fresh.arrays[k])
                for k in stored.arrays
                if k in fresh.arrays
            }
            missing = sorted(set(stored.arrays) - set(fresh.arrays))
            worst = max(diffs.values()) if diffs else float("inf")
            rows.append(
                {
                    "scenario": scenario,
                    "unit": name,
                    "fold": outer,
                    "arrays_compared": len(diffs),
                    "arrays_missing_in_refit": missing,
                    "max_relative_difference": worst,
                    "calibrator_or_selection_identical": json.dumps(
                        {
                            k: v
                            for k, v in stored.summary.items()
                            if k.startswith("selected")
                        },
                        sort_keys=True,
                        default=float,
                    )
                    == json.dumps(
                        {
                            k: v
                            for k, v in fresh.summary.items()
                            if k.startswith("selected")
                        },
                        sort_keys=True,
                        default=float,
                    ),
                    "within_tolerance": bool(
                        not fresh.failed and not missing and worst <= TOLERANCE
                    ),
                }
            )
    return {
        "document": "phase5_independent_rerun",
        "kind": "independent refit of a predeclared subset from scratch (not a regeneration of reports)",
        "tolerance_relative_same_machine": TOLERANCE,
        "units_refit": len(rows),
        "all_within_tolerance": all(r["within_tolerance"] for r in rows)
        and all(r["calibrator_or_selection_identical"] for r in rows),
        "units": rows,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    doc = run(args.root)
    path = args.root / OUTPUT
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="ascii")
    print(json.dumps({k: v for k, v in doc.items() if k != "units"}, indent=1))
    return 0 if doc["all_within_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
