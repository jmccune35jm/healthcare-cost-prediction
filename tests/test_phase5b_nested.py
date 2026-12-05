"""Nested calibration / distribution units: leakage isolation, coherence, failure policy,
resume, tamper detection (synthetic data only)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.modeling import cv, runner
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.artifacts import StaleArtifactError
from healthcare_cost.uncertainty import calibration, dists, executor, nested, spec
from healthcare_cost.uncertainty.store import UnitStore
from phase4a_helpers import load_registry, shrink_grids, small_data

SCHEME = "household"
FAMILIES = ("ols", "ridge", "two_part", "tweedie", "rf", "hgb")
OUTERS = (0, 1)


@pytest.fixture(autouse=True)
def _small_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    shrink_grids(monkeypatch, keep=3, trees=8)


@pytest.fixture(scope="module")
def data():  # type: ignore[no-untyped-def]
    return small_data((260, 300), seed=21)


@pytest.fixture(scope="module")
def columns() -> tuple[str, ...]:
    return runner.policy_columns(load_registry(), "primary")


def _phase4(data, columns, outers=OUTERS):  # type: ignore[no-untyped-def]
    mp = pytest.MonkeyPatch()
    shrink_grids(mp, keep=3, trees=8)
    try:
        cache = cv.PrepCache()
        return {
            f: {
                k: cv.run_unit(
                    data,
                    scenario="t",
                    columns=columns,
                    scheme=SCHEME,
                    outer=k,
                    family=f,
                    cache=cache,
                    n_jobs=1,
                )
                for k in outers
            }
            for f in FAMILIES
        }
    finally:
        mp.undo()


@pytest.fixture(scope="module")
def phase4(data, columns):  # type: ignore[no-untyped-def]
    return _phase4(data, columns)


def _fold(phase4, k):  # type: ignore[no-untyped-def]
    return {f: u[k] for f, u in phase4.items()}


def _cal(data, columns, phase4, family, k=0):  # type: ignore[no-untyped-def]
    return nested.run_cal_unit(
        data,
        scenario="t",
        columns=columns,
        scheme=SCHEME,
        outer=k,
        family=family,
        phase4_unit=phase4[family][k],
        cache=cv.PrepCache(),
        n_jobs=1,
    )


def _dist(data, columns, phase4, candidate, k=0):  # type: ignore[no-untyped-def]
    return nested.run_dist_unit(
        data,
        scenario="t",
        columns=columns,
        scheme=SCHEME,
        outer=k,
        candidate=candidate,
        phase4=_fold(phase4, k),
        cache=cv.PrepCache(),
        n_jobs=1,
    )


# --------------------------------------------------------------- calibration units
@pytest.mark.parametrize("family", FAMILIES)
def test_cross_fit_reproduces_phase4_selection_score(data, columns, phase4, family):  # type: ignore[no-untyped-def]
    u = _cal(data, columns, phase4, family)
    assert not u.failed
    assert u.summary["cross_fit_reproduces_phase4_selection_score"]
    base = phase4[family][0].pred
    assert np.array_equal(u.arrays["base"], base)  # stored prediction untouched
    assert np.allclose(u.arrays["cal_identity"], np.maximum(base, 0.0))
    for k in spec.CAL_CANDIDATES:
        assert np.all(np.isfinite(u.arrays[f"cal_{k}"])) and np.all(
            u.arrays[f"cal_{k}"] >= 0
        )
    assert u.summary["selected_calibrator"] in spec.CAL_CANDIDATES
    assert np.array_equal(
        u.arrays["evaluation_rows"], phase4[family][0].evaluation_rows
    )


def test_calibrator_is_fitted_on_training_rows_only(data, columns, phase4, monkeypatch):  # type: ignore[no-untyped-def]
    seen: list[int] = []
    real = calibration.fit_calibrator

    def spy(kind, pred, y):  # type: ignore[no-untyped-def]
        seen.append(len(pred))
        return real(kind, pred, y)

    monkeypatch.setattr(calibration, "fit_calibrator", spy)
    u = _cal(data, columns, phase4, "ols")
    n_train = u.summary["n_training_rows"]
    split = cv.outer_splits(data, SCHEME)[0]
    assert n_train == split.train.size
    # final fits use all training rows; CV fits use strictly fewer; none use evaluation rows
    assert max(seen) == n_train and all(s <= n_train for s in seen)


def _with_garbage_evaluation_outcomes(data, k):  # type: ignore[no-untyped-def]
    rows = cv.outer_splits(data, SCHEME)[k].evaluation
    y = data.y.copy()
    y[rows] = np.random.default_rng(7).gamma(0.5, 5e4, rows.size)
    return dataclasses.replace(data, y=y)


@pytest.mark.parametrize("family", ["ols", "tweedie", "hgb"])
def test_evaluation_outcomes_cannot_reach_calibration(data, columns, phase4, family):  # type: ignore[no-untyped-def]
    d2 = _with_garbage_evaluation_outcomes(data, 0)
    p4b = _phase4(d2, columns, outers=(0,))
    a = _cal(data, columns, phase4, family)
    b = _cal(d2, columns, p4b, family)
    assert a.summary["selected_calibrator"] == b.summary["selected_calibrator"]
    for key in a.arrays:
        assert np.allclose(a.arrays[key], b.arrays[key], rtol=1e-12, atol=0), key


@pytest.mark.parametrize("candidate", spec.DIST_CANDIDATES)
def test_evaluation_outcomes_cannot_reach_distribution_fits(
    data, columns, phase4, candidate
):  # type: ignore[no-untyped-def]
    d2 = _with_garbage_evaluation_outcomes(data, 0)
    p4b = _phase4(d2, columns, outers=(0,))
    a = _dist(data, columns, phase4, candidate)
    b = _dist(d2, columns, p4b, candidate)
    assert not a.failed and not b.failed
    for key in a.arrays:
        assert np.allclose(a.arrays[key], b.arrays[key], rtol=1e-12, atol=0), key
    assert json.dumps(a.summary, sort_keys=True, default=float) == json.dumps(
        b.summary, sort_keys=True, default=float
    )


def test_future_inner_fold_labels_do_not_change_other_folds(data, columns, phase4):  # type: ignore[no-untyped-def]
    """Perturbing outcomes of outer fold 1 evaluation rows leaves outer fold 0 untouched."""
    d2 = _with_garbage_evaluation_outcomes(data, 1)
    rows1 = cv.outer_splits(data, SCHEME)[1].evaluation
    p4b = _phase4(d2, columns, outers=(0,))
    # fold-1 evaluation rows are *training* rows of fold 0: results must change there,
    # proving the check is sensitive (otherwise the previous tests would be vacuous)
    a = _dist(data, columns, phase4, spec.D3)
    b = _dist(d2, columns, p4b, spec.D3)
    train0 = set(cv.outer_splits(data, SCHEME)[0].train.tolist())
    assert set(rows1.tolist()) & train0
    assert not np.allclose(a.arrays["mu"], b.arrays["mu"], rtol=1e-6)


# --------------------------------------------------------- distribution coherence
def test_d1_carries_phase4_mean_and_is_coherent(data, columns, phase4):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D1)
    assert not u.failed
    assert u.summary["rms_difference_to_phase4_mean_prediction"] < 1e-6
    assert u.summary["scalars"]["phi"] > 0
    d = nested.distribution_from_unit(spec.D1, u.arrays, u.summary)
    assert np.allclose(d.mean(), (1 - d.p0) * d.positive.mean())
    assert np.all((d.p0 >= 0) & (d.p0 <= 1))
    assert np.allclose(d.mean(), phase4["two_part"][0].pred_raw, rtol=1e-8)


def test_d3_carries_phase4_mean_and_is_valid(data, columns, phase4):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D3)
    assert not u.failed
    assert u.summary["rms_difference_to_phase4_mean_prediction"] < 1e-6
    s = u.summary["scalars"]
    assert 1.0 < s["power"] < 2.0 and s["phi"] > 0
    d = nested.distribution_from_unit(spec.D3, u.arrays, u.summary)
    assert np.allclose(d.variance(), s["phi"] * d.mean() ** s["power"], rtol=1e-6)


def test_d2_selection_is_within_the_frozen_grid_and_retransforms(data, columns, phase4):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D2)
    assert not u.failed
    assert u.summary["selected"] in {f"alpha={a}" for a in spec.LOGNORMAL_ALPHA_GRID}
    d = nested.distribution_from_unit(spec.D2, u.arrays, u.summary)
    sigma2 = u.summary["scalars"]["sigma2"]
    assert np.allclose(d.positive.mean(), np.exp(u.arrays["m"] + sigma2 / 2))
    assert np.all(d.positive.mean() > np.exp(u.arrays["m"]))


def test_d4_quantiles_are_ordered_nonnegative(data, columns, phase4):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D4)
    assert not u.failed
    q = u.arrays["quantiles"]
    assert q.shape == (u.evaluation_rows.size, len(spec.QUANTILE_LEVELS))
    assert np.all(np.diff(q, axis=1) >= 0) and np.all(q >= 0)
    assert u.summary["selected"] in {g["id"] for g in spec.QUANTILE_GRID}


def test_distribution_functionals_are_valid_on_evaluation_rows(data, columns, phase4):  # type: ignore[no-untyped-def]
    y_eval = data.y[phase4["ols"][0].evaluation_rows]
    for cand in spec.COMPLETE_DISTRIBUTIONS:
        u = _dist(data, columns, phase4, cand)
        d = nested.distribution_from_unit(cand, u.arrays, u.summary)
        assert np.all(np.isfinite(d.crps(y_eval))) and np.all(d.crps(y_eval) >= 0)
        assert np.all(np.isfinite(d.log_score(y_eval)))
        qs = np.array([d.quantile(np.full(d.n, p)) for p in (0.05, 0.5, 0.95, 0.99)])
        assert np.all(np.diff(qs, axis=0) >= 0) and np.all(qs >= 0)
        grid = np.array(
            [d.cdf(np.full(d.n, t)) for t in (0, 1, 10, 1e2, 1e3, 1e4, 1e5)]
        )
        assert np.all(np.diff(grid, axis=0) >= -1e-12) and np.all(grid <= 1 + 1e-12)
        assert np.all(
            d.exceed_prob(np.full(d.n, 5e4)) <= d.exceed_prob(np.full(d.n, 5e3)) + 1e-12
        )
        sim = d.sample(np.random.default_rng(0), 400)
        assert np.all(sim >= 0) and np.all(np.isfinite(sim))


# ------------------------------------------------------------------ failure policy
def test_failed_phase4_unit_propagates_without_fallback(data, columns, phase4):  # type: ignore[no-untyped-def]
    broken = {f: dict(u) for f, u in phase4.items()}
    u0 = broken["tweedie"][0]
    broken["tweedie"][0] = dataclasses.replace(
        u0, failed=True, failure_reason="not_converged", pred=None, selected=None
    )
    d3 = _dist(data, columns, broken, spec.D3)
    assert d3.failed and d3.failure_reason == "phase4_unit_failed" and not d3.arrays
    cal = _cal(data, columns, broken, "tweedie")
    assert cal.failed and cal.failure_reason == "phase4_unit_failed"
    d1 = _dist(data, columns, broken, spec.D1)  # unaffected family still fits
    assert not d1.failed
    d4 = _dist(data, columns, broken, spec.D4)
    assert not d4.failed


# ------------------------------------------------- store, resume, tamper, interrupt
def _context(data, columns):  # type: ignore[no-untyped-def]
    return {"x": 1, "dataset": data.digest(), "columns": list(columns)}


def test_store_round_trip_tamper_and_stale_context(
    data, columns, phase4, tmp_path: Path
):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D1)
    store = UnitStore(tmp_path, "t", _context(data, columns))
    store.write_unit(u)
    loaded = store.load_unit(0, u.name)
    assert loaded.summary == json.loads(json.dumps(u.summary, default=float))
    assert np.array_equal(loaded.arrays["mu_positive"], u.arrays["mu_positive"])
    # tamper with the arrays
    f = store.unit_dir(0, u.name) / "arrays.npz"
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    f.write_bytes(bytes(raw))
    with pytest.raises(StaleArtifactError):
        store.verify_unit(0, u.name)
    # stale context
    store.write_unit(u)
    other = UnitStore(tmp_path, "t", {**_context(data, columns), "x": 2})
    with pytest.raises(StaleArtifactError):
        other.verify_unit(0, u.name)


def test_interrupted_write_leaves_no_receipt_and_is_recomputed(
    data, columns, phase4, tmp_path: Path
):  # type: ignore[no-untyped-def]
    u = _dist(data, columns, phase4, spec.D3)
    store = UnitStore(tmp_path, "t", _context(data, columns))
    store.write_unit(u)
    (
        store.unit_dir(0, u.name) / "receipt.json"
    ).unlink()  # simulated crash before receipt
    assert not store.has_receipt(0, u.name)
    store.write_unit(u)
    assert store.has_receipt(0, u.name) and store.verify_unit(0, u.name)


def test_run_units_resumes_and_respects_deadline(
    data, columns, phase4, tmp_path: Path, monkeypatch
):  # type: ignore[no-untyped-def]
    # one outer fold only: restrict the split list for speed
    real = cv.outer_splits
    monkeypatch.setattr(
        cv, "outer_splits", lambda d, s: [x for x in real(d, s) if x.outer == 0]
    )
    store = UnitStore(tmp_path, "primary", _context(data, columns))
    p4 = {f: {0: u[0]} for f, u in phase4.items()}
    first = executor.run_units(
        data,
        scenario="primary",
        columns=columns,
        phase4_units=p4,
        store=store,
        deadline=0.0,
        n_jobs=1,
    )
    assert (
        first["timed_out"] and first["completed"] == [] and len(first["pending"]) == 10
    )
    full = executor.run_units(
        data,
        scenario="primary",
        columns=columns,
        phase4_units=p4,
        store=store,
        n_jobs=1,
    )
    assert len(full["completed"]) == 10 and not full["failed"]
    again = executor.run_units(
        data,
        scenario="primary",
        columns=columns,
        phase4_units=p4,
        store=store,
        n_jobs=1,
    )
    assert again["completed"] == [] and len(again["resumed"]) == 10
    # identical results after a resume
    for name in spec.units_for("primary"):
        assert store.verify_unit(0, name)


def test_scenario_unit_names_cover_every_family_and_candidate() -> None:
    names = spec.units_for("primary")
    assert [n for n in names if n.startswith("cal_")] == [
        f"cal_{f}" for f in m4.SCENARIO_FAMILIES["primary"]
    ]
    assert [n for n in names if n.startswith("dist_")] == [
        f"dist_{c}" for c in spec.DIST_CANDIDATES
    ]
    assert (
        spec.SCENARIOS["psu_grouped"]["mean_families"]
        == m4.SCENARIO_FAMILIES["psu_grouped"]
    )
    assert dists.PROB_FLOOR == 1e-12
