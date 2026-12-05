"""Amendment-002 revisions: person-pooled objective, metrics, H definitions, schemes."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from healthcare_cost.modeling import (
    assemble,
    cv,
    hypotheses,
    metrics,
    protocol,
    runner,
    selection,
    spec,
)
from phase4a_helpers import load_registry, shrink_grids, small_data


@pytest.fixture(autouse=True)
def _small_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    shrink_grids(monkeypatch, keep=2, trees=6)


@pytest.fixture(scope="module")
def data():  # type: ignore[no-untyped-def]
    return small_data((240, 280), seed=5)


@pytest.fixture(scope="module")
def columns() -> tuple[str, ...]:
    return runner.policy_columns(load_registry(), "primary")


def _units(data, columns, families, scheme="household"):  # type: ignore[no-untyped-def]
    splits = cv.outer_splits(data, scheme)
    return {
        f: {
            s.outer: cv.run_unit(
                data,
                scenario="t",
                columns=columns,
                scheme=scheme,
                outer=s.outer,
                family=f,
                cache=cv.PrepCache(),
                n_jobs=1,
            )
            for s in splits
        }
        for f in families
    }


# --------------------------------------------------------------- selection (R1)
def test_person_pooled_and_equal_panel_scores_can_rank_candidates_differently() -> None:
    # panel A is large, panel B small
    y = np.concatenate([np.zeros(90), np.full(10, 100.0)])
    panel = np.array(["A"] * 90 + ["B"] * 10)
    cand1 = np.concatenate([np.full(90, 10.0), np.full(10, 100.0)])  # MSE_A 100, B 0
    cand2 = np.concatenate([np.zeros(90), np.full(10, 80.0)])  # MSE_A 0, B 400
    s1, p1 = selection.pooled_inner_score(y, cand1, panel)
    s2, p2 = selection.pooled_inner_score(y, cand2, panel)
    eq1, eq2 = np.mean(list(p1.values())), np.mean(list(p2.values()))
    assert (s1, s2) == (90.0, 40.0)  # person pooled prefers candidate 2
    assert (eq1, eq2) == (50.0, 200.0)  # equal-panel would prefer candidate 1
    assert selection.pick({"c1": s1, "c2": s2}, ["c1", "c2"]) == "c2"
    assert math.isclose(s1, np.mean((cand1 - y) ** 2))


def test_tie_tolerance_is_relative_and_a_zero_best_score_admits_only_exact_ties() -> (
    None
):
    order = ["a", "c", "b"]
    assert selection.pick({"a": 1.0000011, "b": 1.0, "c": 1.0000009}, order) == "c"
    assert selection.pick({"a": 1.0000011, "b": 1.0}, order) == "b"
    assert selection.pick({"a": 1e-300, "b": 0.0}, order) == "b"
    assert selection.pick({"a": 0.0, "b": 0.0}, order) == "a"


def test_unit_selection_score_equals_the_person_pooled_inner_mse(data, columns) -> None:  # type: ignore[no-untyped-def]
    u = cv.run_unit(
        data,
        scenario="t",
        columns=columns,
        scheme="household",
        outer=0,
        family="ols",
        cache=cv.PrepCache(),
        n_jobs=1,
    )
    cid = u.selected
    panel_mses = u.panel_scores[cid]
    # panel MSEs are diagnostics only; the stored score is the person-pooled MSE
    split = cv.outer_splits(data, "household")[0]
    inner = cv.inner_assignment(data, "household", 0, split.train)
    n_train = split.train.size
    assert u.selected_score is not None and n_train == inner.size
    n_by_panel = {
        lab: int((data.panel[split.train] == lab).sum()) for lab in panel_mses
    }
    weighted = sum(panel_mses[lab] * n_by_panel[lab] for lab in panel_mses) / n_train
    assert math.isclose(u.selected_score, weighted, rel_tol=1e-9)


# --------------------------------------------------------------------- metrics
def test_primary_pooled_metrics_are_person_pooled_with_equal_panel_secondary() -> None:
    rng = np.random.default_rng(1)
    y = np.where(rng.random(300) < 0.3, 0.0, rng.gamma(1.5, 800.0, 300))
    p = rng.gamma(2.0, 300.0, 300)
    panel = np.array(["P1"] * 100 + ["P2"] * 200)
    ev = metrics.evaluate_predictions(y, p, panel)
    assert math.isclose(ev["pooled"]["mse"], np.mean((p - y) ** 2))
    assert math.isclose(ev["pooled"]["rmse"], math.sqrt(np.mean((p - y) ** 2)))
    assert math.isclose(ev["pooled"]["mae"], np.mean(np.abs(p - y)))
    assert math.isclose(ev["pooled"]["bias"], np.mean(p - y))
    m1 = np.mean((p[:100] - y[:100]) ** 2)
    m2 = np.mean((p[100:] - y[100:]) ** 2)
    assert math.isclose(ev["equal_panel"]["mse"], (m1 + m2) / 2)
    assert math.isclose(ev["equal_panel"]["rmse"], math.sqrt((m1 + m2) / 2))
    assert ev["pooled"]["rmse"] != ev["equal_panel"]["rmse"]


def test_high_cost_average_precision_auc_and_capacity_match_independent_code() -> None:
    rng = np.random.default_rng(3)
    y = np.where(rng.random(2000) < 0.4, 0.0, rng.gamma(1.0, 3000.0, 2000))
    score = y * rng.uniform(0.3, 1.7, 2000) + rng.normal(0, 400, 2000)  # no ties
    out = metrics.high_cost_discrimination(y, score, 5000.0)
    event = y >= 5000.0
    assert out["n_events"] == int(event.sum())
    assert math.isclose(out["auc"], roc_auc_score(event, score), rel_tol=1e-12)
    assert math.isclose(
        out["average_precision"], average_precision_score(event, score), rel_tol=1e-9
    )
    k = math.ceil(0.05 * 2000)
    top = np.argsort(-score, kind="stable")[:k]
    cap = out["at_capacity"]["top_5pct"]
    assert cap["capacity_k"] == k
    assert cap["precision"] == pytest.approx(event[top].mean())
    assert cap["recall"] == pytest.approx(event[top].sum() / event.sum())
    assert cap["baseline_precision_prevalence"] == pytest.approx(event.mean())
    # an explicit (fold-specific) event vector gives the same answer for the same events
    again = metrics.high_cost_discrimination(y, score, event=event)
    assert again["auc"] == out["auc"]


def test_two_part_diagnostics_verify_the_identity_and_report_components() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0.05, 0.95, 500)
    mu = rng.gamma(2.0, 1000.0, 500)
    y = np.where(rng.random(500) < p, rng.gamma(2.0, 1000.0, 500), 0.0)
    out = metrics.two_part_diagnostics(y, p, mu, pred=p * mu)
    assert out["identity_E_equals_p_times_severity"]["holds_to_relative_1e-9"]
    assert out["positive_severity"]["n_positive"] == int((y > 0).sum())
    assert out["unconditional"]["rmse"] == pytest.approx(
        np.sqrt(np.mean((p * mu - y) ** 2))
    )
    assert out["brier_score"] == pytest.approx(np.mean((p - (y > 0)) ** 2))
    broken = metrics.two_part_diagnostics(y, p, mu, pred=p * mu + 5.0)
    assert not broken["identity_E_equals_p_times_severity"]["holds_to_relative_1e-9"]


def test_weighted_evaluation_uses_matched_rows_and_reports_both_aggregations() -> None:
    rng = np.random.default_rng(6)
    n = 400
    y = rng.gamma(1.0, 1000.0, n)
    p = y * rng.uniform(0.5, 1.5, n)
    panel = np.array(["A"] * 150 + ["B"] * 250)
    w = rng.uniform(0.5, 3.0, n)
    w[:5] = 0.0
    bc = rng.random(n) < 0.9
    out = metrics.weighted_bc_evaluation(y, p, panel, w, bc)
    m = bc & (w > 0)
    assert out["n_rows"] == int(m.sum())
    uw = out["unweighted_same_population"]
    assert uw["person_pooled_rmse"] == pytest.approx(
        np.sqrt(np.mean((p[m] - y[m]) ** 2))
    )
    sw = out["survey_weighted"]
    mse_a = np.average(
        (p[m & (panel == "A")] - y[m & (panel == "A")]) ** 2,
        weights=w[m & (panel == "A")],
    )
    mse_b = np.average(
        (p[m & (panel == "B")] - y[m & (panel == "B")]) ** 2,
        weights=w[m & (panel == "B")],
    )
    assert sw["equal_panel_rmse"] == pytest.approx(math.sqrt((mse_a + mse_b) / 2))
    assert sw["composite_weighted_rmse"] == pytest.approx(
        math.sqrt(np.average((p[m] - y[m]) ** 2, weights=w[m]))
    )
    assert "variance" in out["note"]


# ------------------------------------------------------------ hypotheses / sets
def test_contrasts_refuse_incomplete_sets_and_report_fold_directions(
    data, columns
) -> None:  # type: ignore[no-untyped-def]
    units = _units(data, columns, ("ols", "tweedie", "two_part"))
    splits = cv.outer_splits(data, "household")
    sets = {
        f: assemble.family_prediction_set(f, units[f], splits, data.n) for f in units
    }
    act = assemble.procedure_set(
        "actuarial", ("tweedie", "two_part"), sets, splits, data.n
    )
    h2 = hypotheses.h2(data, sets["ols"], act, {"tweedie": sets["tweedie"]}, splits)
    c = h2["contrast"]
    assert c["n"] == data.n
    assert len(c["outer_fold_directions"]["folds"]) == 5
    assert c["relative_rmse_improvement"] == pytest.approx(
        (c["comparator_pooled_rmse"] - c["candidate_pooled_rmse"])
        / c["comparator_pooled_rmse"]
    )
    assert set(c["panel_rmse_difference_comparator_minus_candidate"]) == set(
        data.panels
    )
    units["tweedie"][2] = replace(
        units["tweedie"][2],
        failed=True,
        failure_reason="forced",
        pred=None,
        selected=None,
    )
    bad = assemble.family_prediction_set("tweedie", units["tweedie"], splits, data.n)
    with pytest.raises(assemble.IncompleteSetError):
        hypotheses.h2(data, sets["ols"], bad)
    out = hypotheses.h2(data, sets["ols"], act, {"tweedie": bad}, splits)
    assert "incomplete" in out["standalone_families_vs_ols"]["tweedie"]


def test_h4_reports_capacity_share_dollars_and_fraction_of_hindsight(
    data, columns
) -> None:  # type: ignore[no-untyped-def]
    units = _units(data, columns, ("ols",))
    splits = cv.outer_splits(data, "household")
    ols = assemble.family_prediction_set("ols", units["ols"], splits, data.n)
    persistence = assemble.benchmark_sets(data, splits)["persistence"]
    h4 = hypotheses.h4(data, ols, persistence)
    top5 = h4["person_pooled"]["top_5pct"]
    k = math.ceil(0.05 * data.n)
    assert top5["capacity_k"] == k
    assert top5["random_expectation_share"] == pytest.approx(k / data.n)
    assert top5["model_captured_dollars"] == pytest.approx(
        top5["model_share"] * data.y.sum()
    )
    assert top5["absolute_improvement_percentage_points"] == pytest.approx(
        100 * (top5["model_share"] - top5["historical_ranking_share"])
    )
    assert top5["fraction_of_hindsight_model"] == pytest.approx(
        top5["model_share"] / top5["perfect_hindsight_share"]
    )
    assert set(h4["by_panel"]) == set(data.panels)


def test_h1_h3_variants_are_labelled_descriptive_and_h3_is_nonlinear_vs_actuarial(  # type: ignore[no-untyped-def]
    data, columns
) -> None:
    fams = ("ols", "tweedie", "two_part", "hgb", "rf")
    units = _units(data, columns, fams)
    sc = runner.assemble_scenario(data, scenario="t", scheme="household", units=units)
    trad, act, non = (
        sc.procedures[k] for k in ("traditional", "actuarial", "nonlinear")
    )
    h3 = hypotheses.h3(data, act, non, (trad, sc.families["hgb"]), sc.splits)
    assert h3["contrast"]["comparator"] == "actuarial"
    assert h3["contrast"]["candidate"] == "nonlinear"
    assert "descriptive" in h3["original_frozen_variant"]["definition"]
    assert set(h3["family_selection_frequency"]) == {"nonlinear", "actuarial"}
    reduced_cols = runner.policy_columns(load_registry(), spec.REDUCED_POLICY)
    ru = _units(data, reduced_cols, spec.H1_FAMILIES)
    red = runner.assemble_scenario(data, scenario="r", scheme="household", units=ru)
    same = assemble.forced_family_set(
        "same_class", trad.selected_by_fold, red.families, sc.splits, data.n
    )
    h1 = hypotheses.h1(data, trad, red.procedures["traditional"], same, sc.splits)
    assert "same_class_sensitivity" in h1
    assert "not a causal" in h1["interpretation"]
    assert h1["procedure_contrast"]["comparator"] == "traditional"


# ----------------------------------------------------- schemes and rosters
def test_restricted_roster_assembly_is_labelled_and_leaves_the_full_roster_alone(  # type: ignore[no-untyped-def]
    data, columns
) -> None:
    fams = ("ols", "tweedie", "two_part", "hgb", "rf")
    units = _units(data, columns, fams)
    full = runner.assemble_scenario(data, scenario="t", scheme="household", units=units)
    restricted = runner.assemble_scenario(
        data,
        scenario="t",
        scheme="household",
        units=units,
        roster_excluding=spec.RESTRICTED_ROSTER_EXCLUDES,
    )
    assert restricted.roster_excluding == ("rf",)
    assert full.roster_excluding == ()
    for ps in restricted.procedures.values():
        assert ps.restricted_roster_excluding == ("rf",)
        assert all("rf" not in r for r in ps.roster_by_fold.values())
    assert all(ps.restricted_roster_excluding == () for ps in full.procedures.values())
    assert restricted.procedures["nonlinear"].selected_by_fold == dict.fromkeys(
        range(5), "hgb"
    )
    assert set(full.procedures["nonlinear"].selected_by_fold.values()) <= {"hgb", "rf"}
    # standalone family results are identical in both
    assert np.array_equal(
        full.families["rf"].pred, restricted.families["rf"].pred, equal_nan=True
    )


def test_temporal_scheme_trains_on_panel_26_and_ignores_panel_27_outcomes(  # type: ignore[no-untyped-def]
    data, columns
) -> None:
    fams = spec.SCENARIO_FAMILIES["panel26_to_panel27"]
    assert "rf" in fams
    base = _units(data, columns, ("ols", "two_part", "rf"), scheme="temporal")
    later = data.panel == cv.LATER_PANEL
    y = data.y.copy()
    y[later] = y[later] * 7.0 + 123.0
    changed = replace(data, y=y)
    other = _units(changed, columns, ("ols", "two_part", "rf"), scheme="temporal")
    split = cv.outer_splits(data, "temporal")[0]
    assert set(data.panel[split.train]) == {cv.EARLIER_PANEL}
    assert set(data.panel[split.evaluation]) == {cv.LATER_PANEL}
    for f in base:
        a, b = base[f][0], other[f][0]
        assert a.selected == b.selected
        assert a.scores == b.scores  # tuning scores use Panel 26 only
        assert np.allclose(a.pred, b.pred, rtol=1e-8, atol=0.0)


def test_full_development_scheme_uses_all_rows_and_inner_seed_base_plus_five(
    data,
) -> None:  # type: ignore[no-untyped-def]
    (split,) = cv.outer_splits(data, "full")
    assert split.outer == spec.FULL_DEVELOPMENT_OUTER == 5
    assert split.train.size == data.n
    a = cv.inner_assignment(data, "full", 5, split.train)
    assert set(a.tolist()) == {0, 1, 2}
    expected = cv._hash_assignment(
        data.household[split.train], spec.INNER_FOLD_SEED_BASE + 5, 3
    )
    assert np.array_equal(a, expected)
    assert spec.SCENARIO_FAMILIES["full_development_selection"] == (
        "ols",
        "ridge",
        "two_part",
        "tweedie",
        "rf",
        "hgb",
    )


def test_estimators_record_coefficients_and_importances(data, columns) -> None:  # type: ignore[no-untyped-def]
    units = _units(data, columns, ("ols", "tweedie", "two_part", "rf"))
    for f in ("ols", "tweedie"):
        fit = units[f][0].diagnostics["fit"]
        names = units[f][0].diagnostics["preprocessing_outer_refit"][
            "final_column_names"
        ]
        assert len(fit["coef"]) == len(names)
    tp = units["two_part"][0].diagnostics["fit"]
    assert tp["coef_logistic"] and tp["coef_gamma"]
    imp = units["rf"][0].diagnostics["fit"]["impurity_importance"]
    assert math.isclose(sum(imp), 1.0, rel_tol=1e-9)


# ------------------------------------------------------------- data / layering
def test_audit_variables_cannot_overlap_the_feature_matrix(data) -> None:  # type: ignore[no-untyped-def]
    import pandas as pd

    from healthcare_cost.modeling.data import ModelDataError

    col = data.features.columns[0]
    bad = replace(data, audit=pd.DataFrame({col: np.zeros(data.n)}))
    with pytest.raises(ModelDataError, match="feature matrix"):
        bad.validate()
    ok = replace(data, audit=pd.DataFrame({"AUDIT_X": np.zeros(data.n)}))
    ok.validate()
    assert ok.digest() != data.digest()


def test_frozen_code_digest_covers_the_procedure_modules_only(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    _, hashes = protocol.modeling_code_digest(root)
    names = {Path(k).stem for k in hashes}
    assert names == set(protocol.FROZEN_PROCEDURE_MODULES)
    for executor in ("loader", "guard", "run", "preflight", "protocol"):
        assert executor not in names
