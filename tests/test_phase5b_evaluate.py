"""Evaluation layer: aggregate-only output, coverage, suppression, determinism
(synthetic data only, two outer folds)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.modeling import cv, runner
from healthcare_cost.uncertainty import evaluate, executor, spec
from healthcare_cost.uncertainty.store import UnitStore
from phase4a_helpers import load_registry, shrink_grids, small_data

OUTERS = (0, 1)
FAMILIES = ("ols", "ridge", "two_part", "tweedie", "rf", "hgb")


@pytest.fixture(scope="module")
def built(tmp_path_factory):  # type: ignore[no-untyped-def]
    mp = pytest.MonkeyPatch()
    shrink_grids(mp, keep=3, trees=8)
    real = cv.outer_splits
    mp.setattr(
        cv, "outer_splits", lambda d, s: [x for x in real(d, s) if x.outer in OUTERS]
    )
    try:
        data = small_data((260, 300), seed=33)
        columns = runner.policy_columns(load_registry(), "primary")
        cache = cv.PrepCache()
        phase4 = {
            f: {
                k: cv.run_unit(
                    data,
                    scenario="t",
                    columns=columns,
                    scheme="household",
                    outer=k,
                    family=f,
                    cache=cache,
                    n_jobs=1,
                )
                for k in OUTERS
            }
            for f in FAMILIES
        }
        base = tmp_path_factory.mktemp("p5")
        store = UnitStore(
            base, "primary", {"x": 1, "dataset": data.digest(), "c": list(columns)}
        )
        report = executor.run_units(
            data,
            scenario="primary",
            columns=columns,
            phase4_units=phase4,
            store=store,
            n_jobs=1,
        )
        assert not report["failed"]
        units = evaluate.load_units(store, data, "primary")
        col = evaluate.collect(data, "primary", units)
        res = evaluate.evaluate_scenario(col, data, draws=40)
        yield data, col, res
    finally:
        mp.undo()


def _walk(node):  # type: ignore[no-untyped-def]
    if isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_result_tree_is_json_serializable_aggregate_only(built) -> None:  # type: ignore[no-untyped-def]
    _data, col, res = built
    text = json.dumps(res, default=float)
    assert "evaluation_rows" not in text

    # nothing of the size of the evaluation sample is serialised element-wise
    def longest_list(node) -> int:  # type: ignore[no-untyped-def]
        if isinstance(node, dict):
            return max((longest_list(v) for v in node.values()), default=0)
        if isinstance(node, list):
            return max(len(node), *(longest_list(v) for v in node)) if node else 0
        return 0

    assert longest_list(res) < col.rows.size // 4
    assert res["n_evaluated"] == col.rows.size
    assert res["units"]["units_failed"] == 0
    assert all(c["complete"] for c in res["candidate_status"].values())


def test_every_evaluated_person_is_scored_exactly_once(built) -> None:  # type: ignore[no-untyped-def]
    _data, col, _res = built
    assert np.all(col.fold >= 0)
    assert set(np.unique(col.fold)) == set(OUTERS)
    assert np.unique(col.rows).size == col.rows.size
    for cand in (spec.D1, spec.D2, spec.D3):
        arr = col.cands[cand]
        for k in ("mean", "p0", "crps", "logscore"):
            assert np.all(np.isfinite(arr[k])), (cand, k)
        assert np.all((arr["p0"] >= 0) & (arr["p0"] <= 1))
        assert np.all(arr["crps"] >= 0)


def test_quantiles_are_ordered_and_nonnegative_in_every_candidate(built) -> None:  # type: ignore[no-untyped-def]
    _data, col, _res = built
    levels = sorted(evaluate.QUANTILE_NEEDED)
    for cand in spec.DIST_CANDIDATES:
        levels_c = [
            q
            for q in levels
            if np.isfinite(col.cands[cand][f"q_{evaluate._key(q)}"]).all()
        ]
        stack = np.vstack([col.cands[cand][f"q_{evaluate._key(q)}"] for q in levels_c])
        assert np.all(stack >= 0)
        assert np.all(np.diff(stack, axis=0) >= -1e-9), cand


def test_baselines_are_training_only_and_complete(built) -> None:  # type: ignore[no-untyped-def]
    _data, col, _res = built
    for b in spec.BASELINES:
        arr = col.baselines[b]
        assert all(np.isfinite(v).all() for v in arr.values()), b
        assert np.all((arr["p_positive"] >= 0) & (arr["p_positive"] <= 1))
    # unconditional baseline is constant within an outer fold
    b0 = col.baselines[spec.BASELINES[0]]
    for k in OUTERS:
        assert np.unique(b0["mean"][col.fold == k]).size == 1
        assert np.unique(b0["p_positive"][col.fold == k]).size == 1


def test_interval_coverage_is_a_proportion_and_widths_are_nonnegative(built) -> None:  # type: ignore[no-untyped-def]
    _data, _col, res = built
    for cand, block in res["intervals"]["candidates"].items():
        for level, by_panel in block["marginal"].items():
            pooled = by_panel["pooled"]
            assert 0.0 <= pooled["coverage"] <= 1.0, (cand, level)
            assert pooled["mean_width"] >= 0.0


def test_positive_probability_includes_baselines_and_candidates(built) -> None:  # type: ignore[no-untyped-def]
    _data, _col, res = built
    names = set(res["positive_probability"]["candidates"])
    assert set(spec.COMPLETE_DISTRIBUTIONS) <= names
    assert set(spec.BASELINES) <= names


def test_small_groups_are_suppressed() -> None:
    mask = np.zeros(evaluate.MIN_GROUP * 2, dtype=bool)
    mask[: evaluate.MIN_GROUP - 1] = True
    assert evaluate._suppress_group(mask, 1.0) == {"suppressed": True}
    mask[: evaluate.MIN_GROUP] = True
    assert evaluate._suppress_group(mask, 1.0) == 1.0


def test_evaluation_is_deterministic(built) -> None:  # type: ignore[no-untyped-def]
    data, col, res = built
    again = evaluate.evaluate_scenario(col, data, draws=40)
    assert json.dumps(again, default=float, sort_keys=True) == json.dumps(
        res, default=float, sort_keys=True
    )


def test_no_group_label_leaks_an_identifier(built, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _data, _col, res = built
    keys = {str(k) for k in _walk(res)}
    assert not any(k.isdigit() and len(k) >= 6 for k in keys)
