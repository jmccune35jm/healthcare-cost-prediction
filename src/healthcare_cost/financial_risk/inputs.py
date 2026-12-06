"""Bridge from the accepted Phase 4/5 artifacts to Phase 6 simulation inputs.

Read-only.  Two views of the development table are produced:

* the **full-development** view: native D1/D2 distributions of the full-development
  refit evaluated on every development row, the original OLS and ridge predictions of
  the same refit (anchor targets), and the empirical baselines B1/B0 -- the marginals
  from which hypothetical populations are drawn.  These are in-sample model-implied
  distributions; a simulation built on them describes the models, it is not an observed
  out-of-sample performance;
* the **out-of-fold** view (primary scenario, household-grouped nested folds): per-fold
  D1/D2 distributions and original OLS/ridge predictions of persons who were not used to
  fit them -- the only data on which anchoring and household dependence are evaluated.

Person-level arrays live in memory only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from healthcare_cost.financial_risk import spec
from healthcare_cost.financial_risk.marginals import (
    EmpiricalMarginals,
    TwoPartMarginals,
)
from healthcare_cost.financial_risk.population import HouseholdPool
from healthcare_cost.modeling import cv
from healthcare_cost.modeling.data import ModelData
from healthcare_cost.uncertainty import evaluate, nested, scoring
from healthcare_cost.uncertainty import spec as s5

KIND = {s5.D1: "gamma", s5.D2: "lognormal"}


class InputError(RuntimeError):
    """A stored artifact does not have the expected form."""


@dataclass
class FullDevelopment:
    n: int
    y: np.ndarray
    household: np.ndarray
    pool: HouseholdPool
    d1: TwoPartMarginals
    d2: TwoPartMarginals
    ols: np.ndarray
    ridge: np.ndarray
    b1: EmpiricalMarginals
    b0: EmpiricalMarginals
    group_of_row: np.ndarray

    def native(self, model: str) -> Any:
        return {"D1": self.d1, "D2": self.d2, "B1": self.b1, "B0": self.b0}[model]

    def subset(self, model: str, rows: np.ndarray) -> Any:
        return self.native(model).subset(rows)


def _full_rows(rows: np.ndarray, n: int) -> np.ndarray:
    """Position of each development row in a unit that evaluates every row."""
    if rows.size != n or not np.array_equal(np.sort(rows), np.arange(n)):
        raise InputError("a full-development unit must evaluate every development row")
    return np.argsort(rows)


def load_full_development(
    root: Path,
    data: ModelData,
    registry: dict[str, Any],
    run_id: str = spec.PHASE5_RUN_ID,
) -> FullDevelopment:
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import executor

    plan4 = {s["name"]: s for s in scenario_plan(None)}
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    store, view, _cols, _u = executor.open_scenario(
        root, data, registry, "full_development", base, inputs, plan4
    )
    from healthcare_cost.modeling import spec as m4

    outer = m4.FULL_DEVELOPMENT_OUTER

    def unit(name: str) -> Any:
        u = store.load_unit(outer, name)
        if u.failed:
            raise InputError(f"{name} failed in Phase 5: {u.failure_reason}")
        return u

    n = view.n
    marg: dict[str, TwoPartMarginals] = {}
    for cand in (s5.D1, s5.D2):
        u = unit(f"dist_{cand}")
        order = _full_rows(u.evaluation_rows, n)
        arrays = {k: v[order] for k, v in u.arrays.items()}
        marg[cand] = TwoPartMarginals(
            nested.distribution_from_unit(cand, arrays, u.summary), KIND[cand]
        )
    anchors = {}
    for fam in ("ols", "ridge"):
        u = unit(f"cal_{fam}")
        order = _full_rows(u.evaluation_rows, n)
        anchors[fam] = np.asarray(u.arrays["base"], dtype=np.float64)[order]
    group = scoring.fixed_dollar_group(view.y_prev, s5.PRIOR_YEAR_EDGES)
    pools = {int(g): view.y[group == g] for g in np.unique(group)}
    b1 = EmpiricalMarginals(group, pools)
    b0 = EmpiricalMarginals(np.zeros(n, dtype=np.int64), {0: view.y})
    return FullDevelopment(
        n=n,
        y=view.y,
        household=view.household,
        pool=HouseholdPool(view.household),
        d1=marg[s5.D1],
        d2=marg[s5.D2],
        ols=anchors["ols"],
        ridge=anchors["ridge"],
        b1=b1,
        b0=b0,
        group_of_row=group,
    )


@dataclass
class OutOfFold:
    """Per outer fold: evaluated rows, outcome, base distributions and anchor targets."""

    folds: list[dict[str, Any]]
    n: int

    def households(self) -> np.ndarray:
        return np.concatenate([f["household"] for f in self.folds])

    def outcomes(self) -> np.ndarray:
        return np.concatenate([f["y"] for f in self.folds])


def load_out_of_fold(
    root: Path,
    data: ModelData,
    registry: dict[str, Any],
    run_id: str = spec.PHASE5_RUN_ID,
    scenario: str = "primary",
) -> OutOfFold:
    from healthcare_cost.modeling.execute import scenario_plan
    from healthcare_cost.uncertainty import executor

    plan4 = {s["name"]: s for s in scenario_plan(None)}
    base = executor.run_directory(root, run_id)
    inputs = executor.frozen_inputs(root)
    store, view, _cols, _u = executor.open_scenario(
        root, data, registry, scenario, base, inputs, plan4
    )
    units = evaluate.load_units(store, view, scenario)
    folds: list[dict[str, Any]] = []
    for s in cv.outer_splits(view, s5.SCENARIOS[scenario]["fold_scheme"]):
        rows = np.asarray(s.evaluation)
        rec: dict[str, Any] = {
            "outer": int(s.outer),
            "rows": rows,
            "y": view.y[rows],
            "household": view.household[rows],
        }
        for cand in (s5.D1, s5.D2):
            u = units[f"dist_{cand}"][s.outer]
            if u.failed:
                raise InputError(f"dist_{cand} failed in fold {s.outer}")
            order = _align(u.evaluation_rows, rows)
            arrays = {k: np.asarray(v)[order] for k, v in u.arrays.items()}
            rec[cand] = TwoPartMarginals(
                nested.distribution_from_unit(cand, arrays, u.summary), KIND[cand]
            )
        for fam in ("ols", "ridge"):
            u = units[f"cal_{fam}"][s.outer]
            if u.failed:
                raise InputError(f"cal_{fam} failed in fold {s.outer}")
            order = _align(u.evaluation_rows, rows)
            rec[f"target_{fam}"] = np.asarray(u.arrays["base"], dtype=np.float64)[order]
        folds.append(rec)
    return OutOfFold(folds=folds, n=int(sum(f["rows"].size for f in folds)))


def _align(unit_rows: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Index that reorders a unit's arrays into the order of ``rows``."""
    unit_rows = np.asarray(unit_rows)
    if unit_rows.size != rows.size:
        raise InputError("unit and fold evaluate different numbers of rows")
    order = np.argsort(unit_rows)
    pos = np.searchsorted(unit_rows[order], rows)
    if np.any(unit_rows[order][pos] != rows):
        raise InputError("unit and fold evaluate different rows")
    return order[pos]
