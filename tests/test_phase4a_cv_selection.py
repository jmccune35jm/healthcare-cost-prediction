"""Nested CV structure, selection rules, failure policy and adversarial leakage tests."""

from __future__ import annotations

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest

from healthcare_cost.evaluation import high_cost
from healthcare_cost.modeling import (
    assemble,
    cv,
    estimators,
    runner,
    selection,
    spec,
)
from healthcare_cost.modeling.estimators import ConfigOutcome, FamilyFitter
from phase4a_helpers import load_registry, shrink_grids, small_data


@pytest.fixture(autouse=True)
def _small_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    shrink_grids(monkeypatch, keep=3, trees=8)


@pytest.fixture(scope="module")
def data():  # type: ignore[no-untyped-def]
    return small_data((260, 300), seed=21)


@pytest.fixture(scope="module")
def columns() -> tuple[str, ...]:
    return runner.policy_columns(load_registry(), "primary")


def unit(data, columns, family, outer=0, scheme="household"):  # type: ignore[no-untyped-def]
    return cv.run_unit(
        data,
        scenario="t",
        columns=columns,
        scheme=scheme,
        outer=outer,
        family=family,
        cache=cv.PrepCache(),
        n_jobs=1,
    )


# ------------------------------------------------------------------ fold structure
def _fold(seed: int, key: str, n: int) -> int:
    digest = hashlib.sha256(f"{seed}|{n}|{key}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") % n


def test_outer_folds_follow_the_frozen_hash_rule(data) -> None:  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, "household")
    assert spec.OUTER_FOLD_SEED == 2026120201 and len(splits) == 5
    for s in splits:
        want = [
            i
            for i, k in enumerate(data.household)
            if _fold(2026120201, k, 5) == s.outer
        ]
        assert s.evaluation.tolist() == want
        assert set(s.train).isdisjoint(s.evaluation)
        assert len(s.train) + len(s.evaluation) == data.n


def test_inner_folds_use_outer_training_households_and_documented_seed(data) -> None:  # type: ignore[no-untyped-def]
    s = cv.outer_splits(data, "household")[2]
    inner = cv.inner_assignment(data, "household", 2, s.train)
    assert set(inner) == {0, 1, 2}
    for pos, row in enumerate(s.train):
        assert inner[pos] == _fold(20261202010 + 2, data.household[row], 3)
    train_households = set(data.household[s.train])
    assert train_households.isdisjoint(set(data.household[s.evaluation]))
    for j in range(3):
        a = set(data.household[s.train[inner == j]])
        b = set(data.household[s.train[inner != j]])
        assert a.isdisjoint(b)


def test_outer_folds_identical_across_calls_and_scenarios(data, columns) -> None:  # type: ignore[no-untyped-def]
    a = cv.outer_splits(data, "household")
    b = cv.outer_splits(data, "household")
    assert all(
        np.array_equal(x.evaluation, y.evaluation) for x, y in zip(a, b, strict=True)
    )
    assert cv.fold_digest(data, "household") == cv.fold_digest(data, "household")
    assert cv.fold_digest(data, "household") != cv.fold_digest(data, "psu")


def test_psu_and_temporal_schemes(data) -> None:  # type: ignore[no-untyped-def]
    for s in cv.outer_splits(data, "psu"):
        assert set(data.psu_cell[s.train]).isdisjoint(set(data.psu_cell[s.evaluation]))
        assert set(data.household[s.train]).isdisjoint(
            set(data.household[s.evaluation])
        )
    (t,) = cv.outer_splits(data, "temporal")
    assert set(data.panel[t.train]) == {"HC-244"} and set(data.panel[t.evaluation]) == {
        "HC-252"
    }
    inner = cv.inner_assignment(data, "temporal", 0, t.train)
    assert set(inner) == {0, 1, 2}
    with pytest.raises(cv.FoldError):
        cv.outer_splits(data, "random")


# ------------------------------------------------------------------ selection rules
def test_pick_ties_go_to_the_simplest_and_tolerance_is_relative() -> None:
    order = ["a", "b", "c"]
    assert (
        selection.pick({"a": 100.0, "b": 100.0 * (1 + 5e-7), "c": 90.0}, order) == "c"
    )
    assert (
        selection.pick({"a": 100.0, "b": 99.99999}, order) == "a"
    )  # within 1e-6: tied
    assert selection.pick({"a": 100.0, "b": 99.0}, order) == "b"
    assert selection.pick({"c": 1.0, "b": 1.0}, order) == "b"
    with pytest.raises(selection.SelectionError):
        selection.pick({}, order)
    with pytest.raises(selection.SelectionError):
        selection.pick({"a": float("nan")}, order)
    with pytest.raises(selection.SelectionError):
        selection.pick({"zzz": 1.0}, order)


def test_ranking_is_successive_selection() -> None:
    order = ["a", "b", "c", "d"]
    assert selection.ranking({"a": 4.0, "b": 2.0, "c": 2.0, "d": 1.0}, order) == [
        "d",
        "b",
        "c",
        "a",
    ]


def test_family_selection_uses_simplicity_across_families_not_grid_order() -> None:
    scores = {"rf": 10.0, "hgb": 10.0, "ols": 10.0, "tweedie": 10.0, "two_part": 10.0}
    assert selection.select_family(scores, list(scores)) == "ols"
    assert selection.select_family(scores, ["hgb", "rf"]) == "hgb"
    assert selection.select_family(scores, ["tweedie", "two_part"]) == "tweedie"
    assert selection.select_family({"rf": 9.0, "hgb": 10.0}, ["hgb", "rf"]) == "rf"
    assert spec.FAMILY_SIMPLICITY_ORDER == ("ols", "tweedie", "two_part", "hgb", "rf")


def test_pooled_inner_score_is_person_pooled_mse_with_panel_mses_as_diagnostics() -> (
    None
):
    y = np.array([0.0, 10.0, 0.0, 0.0, 0.0, 100.0])
    p = np.zeros(6)
    panel = np.array(["A", "A", "A", "A", "A", "B"])
    score, panels = selection.pooled_inner_score(y, p, panel)
    assert panels == {"A": 20.0, "B": 10000.0}
    assert score == (10.0**2 + 100.0**2) / 6  # person pooled (amendment 002, R1)
    assert score != (20.0 + 10000.0) / 2  # not the equal-panel mean
    assert np.mean(list(panels.values())) == (20.0 + 10000.0) / 2  # secondary
    with pytest.raises(selection.SelectionError):
        selection.pooled_inner_score(y, np.full(6, np.nan), panel)


def test_procedure_rosters_exclude_ridge_and_separate_hyperparameter_from_family() -> (
    None
):
    assert set(spec.PROCEDURES) == {"traditional", "actuarial", "nonlinear", "overall"}
    assert spec.PROCEDURES["traditional"] == ("ols", "tweedie", "two_part")
    assert spec.PROCEDURES["actuarial"] == ("tweedie", "two_part")
    assert spec.PROCEDURES["nonlinear"] == ("hgb", "rf")
    assert spec.H1_FAMILIES == spec.PROCEDURES["traditional"]


# ------------------------------------------------------------------ nested units
def test_nested_unit_scores_inner_validation_and_refits_on_outer_training(
    data, columns
) -> None:  # type: ignore[no-untyped-def]
    u = unit(data, columns, "tweedie")
    assert not u.failed and u.selected in spec.grid_ids("tweedie")
    assert set(u.scores) == set(spec.grid_ids("tweedie")) and not u.inner_failures
    assert u.selected == selection.pick(u.scores, spec.grid_ids("tweedie"))
    assert u.pred is not None and u.pred.shape == u.evaluation_rows.shape
    assert np.all(u.pred >= 0) and np.all(np.isfinite(u.pred))
    assert u.n_model_fits == 3 * len(spec.grid_ids("tweedie")) + 1
    assert (
        u.n_preprocessor_fits == 4
    )  # three inner folds and the outer refit, once each


def test_preprocessor_cache_is_shared_only_within_one_outer_fold(data, columns) -> None:  # type: ignore[no-untyped-def]
    cache = cv.PrepCache()
    kw = dict(scenario="t", columns=columns, scheme="household", cache=cache, n_jobs=1)
    a = cv.run_unit(data, outer=1, family="tweedie", **kw)
    b = cv.run_unit(data, outer=1, family="two_part", **kw)  # same kind (glm): reuse
    assert a.n_preprocessor_fits == 4 and b.n_preprocessor_fits == 0
    c = cv.run_unit(data, outer=2, family="tweedie", **kw)  # new outer fold: refit all
    assert c.n_preprocessor_fits == 4
    d = cv.run_unit(data, outer=2, family="ols", **kw)  # different kind (linear)
    assert d.n_preprocessor_fits == 4


@pytest.mark.parametrize("family", ["ols", "tweedie", "two_part", "hgb"])
def test_evaluation_fold_outcomes_cannot_influence_selection_or_predictions(  # type: ignore[no-untyped-def]
    data, columns, family
) -> None:
    base = unit(data, columns, family, outer=1)
    ev = cv.outer_splits(data, "household")[1].evaluation
    tampered = replace(data, y=data.y.copy(), y_prev=data.y_prev.copy())
    tampered.y[ev] = tampered.y[ev][::-1] * 7.0 + 1e6  # adversarial outcome change
    after = unit(tampered, columns, family, outer=1)
    assert after.selected == base.selected and after.scores == base.scores
    assert np.allclose(
        after.pred, base.pred, rtol=spec.RELATIVE_REPRODUCIBILITY_TOLERANCE, atol=0.0
    )


@pytest.mark.parametrize("family", ["ols", "tweedie", "hgb"])
def test_evaluation_fold_features_do_not_change_the_fit(data, columns, family) -> None:  # type: ignore[no-untyped-def]
    base = unit(data, columns, family, outer=3)
    ev = cv.outer_splits(data, "household")[3].evaluation
    feats = data.features.copy()
    feats.iloc[ev] = feats.iloc[ev].to_numpy() * 3.0 + 11.0
    tampered = replace(data, features=feats)
    after = unit(tampered, columns, family, outer=3)
    assert (
        after.selected == base.selected and after.scores == base.scores
    )  # selection untouched


def test_changing_training_outcomes_does_change_the_fit_sensitivity_check(
    data, columns
) -> None:  # type: ignore[no-untyped-def]
    base = unit(data, columns, "ols", outer=1)
    tr = cv.outer_splits(data, "household")[1].train
    other = replace(data, y=data.y.copy())
    other.y[tr[:80]] += 5000.0
    assert not np.array_equal(unit(other, columns, "ols", outer=1).pred, base.pred)


def test_no_signal_data_is_not_beaten_by_an_honest_flexible_model(columns) -> None:  # type: ignore[no-untyped-def]
    """Permuting the outcome destroys signal: honest OOF OLS must not beat the mean."""
    d = small_data((260, 300), seed=33)
    rng = np.random.default_rng(0)
    d = replace(d, y=rng.permutation(d.y), y_prev=d.y_prev.copy())
    splits = cv.outer_splits(d, "household")
    units = {s.outer: unit(d, columns, "ols", outer=s.outer) for s in splits}
    fam = assemble.family_prediction_set("ols", units, splits, d.n)
    bench = assemble.benchmark_sets(d, splits)["mean"]
    from healthcare_cost.modeling.metrics import person_pooled_rmse

    ols_rmse = person_pooled_rmse(d.y, fam.pred)
    mean_rmse = person_pooled_rmse(d.y, bench.pred)
    assert ols_rmse > 0.95 * mean_rmse


def test_each_observation_gets_exactly_one_honest_outer_prediction(
    data, columns
) -> None:  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, "household")
    units = {s.outer: unit(data, columns, "ols", outer=s.outer) for s in splits}
    rows = cv.evaluation_rows_complete(units, data.n)
    assert sorted(rows.tolist()) == list(range(data.n))
    fam = assemble.family_prediction_set("ols", units, splits, data.n)
    assert fam.complete and fam.evaluated.all() and np.isfinite(fam.pred).all()
    broken = dict(units)
    broken[0] = replace(units[0], evaluation_rows=units[1].evaluation_rows)
    with pytest.raises(assemble.AssemblyError):
        assemble.family_prediction_set("ols", broken, splits, data.n)
    with pytest.raises(cv.FoldError):
        cv.evaluation_rows_complete({0: units[0]}, data.n)


def test_benchmarks_are_training_fold_mean_and_prior_year_persistence(data) -> None:  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, "household")
    b = assemble.benchmark_sets(data, splits)
    for s in splits:
        assert np.all(b["mean"].pred[s.evaluation] == data.y[s.train].mean())
    assert np.array_equal(b["persistence"].pred, data.y_prev)


def test_high_cost_thresholds_are_training_fold_only(data) -> None:  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, "household")
    base = assemble.fold_local_thresholds(data, splits)
    for s in splits:
        x = np.sort(data.y[s.train])
        lower = x[math.ceil(0.95 * x.size) - 1]
        assert (
            base[s.outer] == lower == high_cost.training_fold_threshold(data.y[s.train])
        )
    tampered = replace(data, y=data.y.copy())
    for s in splits:
        tampered.y[s.evaluation] *= 100.0
    # evaluation outcomes of fold f change the *other* folds' training sets, not fold f
    after = assemble.fold_local_thresholds(tampered, splits)
    assert all(after[s.outer] != base[s.outer] for s in splits)
    one = replace(data, y=data.y.copy())
    one.y[splits[2].evaluation] *= 100.0
    changed = assemble.fold_local_thresholds(one, splits)
    assert changed[2] == base[2]


# ------------------------------------------------------------------ failure policy
class Flaky(FamilyFitter):
    """Wraps a real fitter; ``fail(call_index, config_id)`` forces recorded failures."""

    def __init__(self, real: FamilyFitter, fail) -> None:  # type: ignore[no-untyped-def]
        self.real, self.fail, self.calls = real, fail, 0
        self.family = real.family

    def fit_predict(self, x_train, y_train, x_test, ctx, config_ids=None):  # type: ignore[no-untyped-def]
        k = self.calls
        self.calls += 1
        out = self.real.fit_predict(x_train, y_train, x_test, ctx, config_ids)
        for cid in list(out):
            if self.fail(k, cid):
                out[cid] = ConfigOutcome(failure="not_converged", detail="forced")
        return out


def test_config_failing_in_any_inner_fold_is_excluded_for_the_whole_outer_fold(  # type: ignore[no-untyped-def]
    data, columns, monkeypatch
) -> None:
    ids = spec.grid_ids("tweedie")
    target = ids[1]
    flaky = Flaky(
        estimators.FITTERS["tweedie"], lambda k, cid: k == 1 and cid == target
    )
    monkeypatch.setitem(estimators.FITTERS, "tweedie", flaky)
    u = unit(data, columns, "tweedie", outer=0)
    assert target not in u.scores and u.inner_failures[target].startswith("inner1:")
    assert u.selected != target and u.selected in ids and not u.failed


def test_refit_failure_falls_back_to_next_ranked_configuration(
    data, columns, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    clean = unit(data, columns, "tweedie", outer=0)
    top = clean.ranking[0]
    flaky = Flaky(estimators.FITTERS["tweedie"], lambda k, cid: k == 3 and cid == top)
    monkeypatch.setitem(estimators.FITTERS, "tweedie", flaky)
    u = unit(data, columns, "tweedie", outer=0)
    assert [a["config"] for a in u.refit_attempts[:2]] == clean.ranking[:2]
    assert u.refit_attempts[0]["ok"] is False and u.selected == clean.ranking[1]


def test_all_configurations_failing_marks_the_unit_failed_with_no_substitute(  # type: ignore[no-untyped-def]
    data, columns, monkeypatch
) -> None:
    flaky = Flaky(estimators.FITTERS["tweedie"], lambda k, cid: True)
    monkeypatch.setitem(estimators.FITTERS, "tweedie", flaky)
    u = unit(data, columns, "tweedie", outer=0)
    assert u.failed and u.pred is None and u.selected is None
    assert u.failure_reason == "all_configurations_failed_in_inner_cv"


def test_family_failing_in_one_fold_is_excluded_in_that_fold_only(  # type: ignore[no-untyped-def]
    data, columns
) -> None:
    splits = cv.outer_splits(data, "household")
    fams = ("ols", "tweedie", "two_part")
    units = {
        f: {s.outer: unit(data, columns, f, outer=s.outer) for s in splits}
        for f in fams
    }
    clean_sets = {
        f: assemble.family_prediction_set(f, units[f], splits, data.n) for f in fams
    }
    clean = assemble.procedure_set("traditional", fams, clean_sets, splits, data.n)
    units["tweedie"][3] = replace(
        units["tweedie"][3],
        failed=True,
        failure_reason="forced",
        pred=None,
        selected=None,
    )
    sets = {
        f: assemble.family_prediction_set(f, units[f], splits, data.n) for f in fams
    }
    tw = sets["tweedie"]
    assert not tw.complete and tw.failed_folds == {3: "forced"}
    assert not tw.evaluated[splits[3].evaluation].any()  # no substituted prediction
    assert np.isnan(tw.pred[splits[3].evaluation]).all()
    with pytest.raises(assemble.IncompleteSetError):
        tw.require_complete()
    proc = assemble.procedure_set("traditional", fams, sets, splits, data.n)
    assert proc.complete
    assert proc.roster_by_fold[3] == ("ols", "two_part")
    assert all(proc.roster_by_fold[o] == fams for o in (0, 1, 2, 4))
    assert proc.failed_families_by_fold == {3: {"tweedie": "forced"}}
    assert set(proc.selected_by_fold) == {0, 1, 2, 3, 4}
    assert proc.selected_by_fold[3] != "tweedie"
    for o in (0, 1, 2, 4):  # other folds are untouched by the failure in fold 3
        assert proc.selected_by_fold[o] == clean.selected_by_fold[o]


def test_olsfailure_is_a_family_failure_and_empty_fold_makes_a_procedure_incomplete(  # type: ignore[no-untyped-def]
    data, columns
) -> None:
    splits = cv.outer_splits(data, "household")
    fams = ("ols", "tweedie")
    units = {
        f: {s.outer: unit(data, columns, f, outer=s.outer) for s in splits}
        for f in fams
    }
    for f in fams:
        units[f][2] = replace(
            units[f][2], failed=True, failure_reason="forced", pred=None, selected=None
        )
    sets = {
        f: assemble.family_prediction_set(f, units[f], splits, data.n) for f in fams
    }
    proc = assemble.procedure_set("traditional", fams, sets, splits, data.n)
    assert not proc.complete and 2 in proc.failed_folds
    assert not proc.evaluated[splits[2].evaluation].any()
    with pytest.raises(assemble.IncompleteSetError):
        proc.require_complete()
    # a family that was not run at all is a prespecified restriction, not a failure
    restricted = assemble.procedure_set(
        "traditional", fams, {"ols": sets["ols"]}, splits, data.n
    )
    assert restricted.failed_families_by_fold == {2: {"ols": "forced"}}  # not tweedie


def test_procedure_family_choice_depends_only_on_inner_scores(data, columns) -> None:  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, "household")
    fams = ("ols", "tweedie", "two_part")
    units = {
        f: {s.outer: unit(data, columns, f, outer=s.outer) for s in splits}
        for f in fams
    }
    sets = {
        f: assemble.family_prediction_set(f, units[f], splits, data.n) for f in fams
    }
    proc = assemble.procedure_set("traditional", fams, sets, splits, data.n)
    for s in splits:
        scores = {f: units[f][s.outer].selected_score for f in fams}
        chosen = selection.select_family(scores, fams)
        assert proc.selected_by_fold[s.outer] == chosen
        assert np.array_equal(proc.pred[s.evaluation], sets[chosen].pred[s.evaluation])


# ------------------------------------------------------------------ H1 isolation
def test_h1_reduced_policy_uses_no_prior_year_expenditure_and_is_a_separate_context(  # type: ignore[no-untyped-def]
    data,
) -> None:
    reg = load_registry()
    primary = runner.policy_columns(reg, "primary")
    reduced = runner.policy_columns(reg, spec.REDUCED_POLICY)
    u = unit(data, reduced, "ols", outer=0)
    meta = u.diagnostics["preprocessing_outer_refit"]
    assert meta["n_input_columns"] == len(reduced) < len(primary)
    assert "TOTEXPY1" not in reduced
    kw = dict(
        scheme="household",
        data=data,
        protocol_digest="0" * 64,
        spec_digest="1" * 64,
        amendment_digest="2" * 64,
        code_digest="3" * 64,
        lock_sha256="4" * 64,
    )
    a = runner.make_context(scenario="primary", columns=primary, **kw)
    b = runner.make_context(scenario="h1", columns=reduced, **kw)
    assert a["feature_policy_digest"] != b["feature_policy_digest"]


def test_sensitivity_rosters_are_fixed_before_results_and_cost_based() -> None:
    fitted = {s["name"] for s in spec.SCENARIO_PLAN if s["kind"] != "evaluation_only"}
    assert set(spec.SCENARIO_FAMILIES) == fitted
    assert "rf" not in spec.SCENARIO_FAMILIES["demographic_ablation"]
    assert spec.SCENARIO_FAMILIES["h1_no_prior_year"] == spec.H1_FAMILIES
    assert set(spec.SCENARIO_FAMILIES["primary"]) == {
        "ols",
        "ridge",
        "two_part",
        "tweedie",
        "hgb",
        "rf",
    }
