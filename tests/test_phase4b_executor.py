"""Phase 4B-1: executor, authorization and adversarial tests (synthetic data only).

No real person-level record is read here.  End-to-end executor tests use a seeded
synthetic table with deliberately small grids (the committed grids are untouched).
"""

from __future__ import annotations

import builtins
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ci_support import identifier_safe_run_id
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.modeling import (
    artifacts,
    cv,
    estimators,
    execute,
    guard,
    loader,
    preprocess,
    runner,
    spec,
)
from healthcare_cost.modeling import (
    run as run_cli,
)
from healthcare_cost.modeling.artifacts import ArtifactStore, StaleArtifactError
from phase4a_helpers import ROOT, load_registry, shrink_grids, small_data

TINY = (110, 130)


@pytest.fixture
def run_id():  # type: ignore[no-untyped-def]
    rid = identifier_safe_run_id()  # a hex suffix could look like a 9-digit identifier
    yield rid
    shutil.rmtree(execute.run_directory(ROOT, rid), ignore_errors=True)


def shrunk(monkeypatch: pytest.MonkeyPatch, keep: int = 2, trees: int = 5) -> None:
    """Small grids for speed.  The real guard (verified first, on the committed
    grids) is then stubbed with its own result, because shrunk grids intentionally
    differ from the frozen protocol -- which the real guard would (correctly) refuse."""
    auth = guard.require_authorization(ROOT)
    shrink_grids(monkeypatch, keep=keep, trees=trees)
    monkeypatch.setattr(guard, "require_authorization", lambda *a, **k: auth)


@pytest.fixture(scope="module")
def mid():  # type: ignore[no-untyped-def]
    return small_data((200, 230), seed=78)


@pytest.fixture(scope="module")
def tiny():  # type: ignore[no-untyped-def]
    return small_data(TINY, seed=77)


def _copy_repo(dst: Path) -> Path:
    root = dst / "repo"
    skip_top = {".venv", ".git", "data", "artifacts", "notebooks"}
    skip_any = {"__pycache__", ".pytest_cache", ".ruff_cache"}

    def ignore(directory: str, names: list[str]) -> list[str]:
        top = Path(directory).resolve() == ROOT.resolve()
        return [n for n in names if n in skip_any or (top and n in skip_top)]

    shutil.copytree(ROOT, root, ignore=ignore)
    return root


def _write_auth(root: Path, **changes: object) -> None:
    path = root / guard.AUTHORIZATION_PATH
    doc = json.loads(path.read_text())
    doc.update(changes)
    doc["integrity"] = {"authorization_digest_sha256": canonical_digest(doc)}
    path.write_text(json.dumps(doc, indent=2, sort_keys=True))


# ------------------------------------------------------------ authorization record
def test_committed_authorization_names_the_frozen_protocol_and_prohibits_hc257() -> (
    None
):
    auth = guard.require_authorization(ROOT)
    proto = json.loads((ROOT / guard.PROTOCOL_PATH).read_text())
    assert (
        auth["protocol_digest_sha256"] == proto["integrity"]["protocol_digest_sha256"]
    )
    assert auth["authorized_sources"] == ["HC-244", "HC-252"]
    assert "HC-257" in auth["prohibited_sources"]
    assert "HC-257" not in auth["authorized_sources"]
    assert auth["authorized_scope"] == "development_fitting"
    assert auth["opens_holdout"] is False
    assert "grants no permission to modify the protocol" in auth["statement"]
    assert set(auth["authorized_scenarios"]) == {s["name"] for s in spec.SCENARIO_PLAN}
    assert "audit" not in auth["authorized_feature_policies"]


def test_authorization_is_never_overwritten_by_the_cli(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    before = (root / guard.AUTHORIZATION_PATH).read_bytes()
    assert (
        run_cli.main(["--root", str(root), "authorize", "--protocol-commit", "x"]) == 3
    )
    assert (root / guard.AUTHORIZATION_PATH).read_bytes() == before


def test_incorrect_protocol_digest_in_the_authorization_is_refused(
    tmp_path: Path,
) -> None:
    root = _copy_repo(tmp_path)
    _write_auth(root, protocol_digest_sha256="0" * 64)
    with pytest.raises(guard.RealDataNotAuthorizedError, match="digest"):
        guard.require_authorization(root)
    with pytest.raises(guard.RealDataNotAuthorizedError):
        execute.execute(root, scenarios=["primary"], data=None)


def test_tampered_protocol_or_authorization_is_refused(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    auth_path = root / guard.AUTHORIZATION_PATH
    doc = json.loads(auth_path.read_text())
    doc["authorized_scenarios"].append("holdout_final")  # integrity not refreshed
    auth_path.write_text(json.dumps(doc))
    with pytest.raises(guard.RealDataNotAuthorizedError, match="recompute"):
        guard.require_authorization(root)
    root2 = _copy_repo(tmp_path / "b")
    p = root2 / guard.PROTOCOL_PATH
    proto = json.loads(p.read_text())
    proto["settings"] = {"altered": True}
    p.write_text(json.dumps(proto))
    with pytest.raises(guard.RealDataNotAuthorizedError, match="verify"):
        guard.require_authorization(root2)


@pytest.mark.parametrize(
    "changes",
    [
        {"authorized_sources": ["HC-244", "HC-252", "HC-257"]},
        {"authorized_sources": ["HC-244"]},
        {"prohibited_sources": []},
        {"opens_holdout": True},
        {"authorized_scope": "final_holdout_evaluation"},
    ],
)
def test_authorization_that_could_open_the_holdout_is_refused(
    tmp_path: Path, changes: dict[str, object]
) -> None:
    root = _copy_repo(tmp_path)
    _write_auth(root, **changes)
    with pytest.raises(guard.RealDataNotAuthorizedError):
        guard.require_authorization(root)


# ------------------------------------------------ unauthorized sources and policies
def test_unauthorized_scenarios_policies_and_sources_are_refused() -> None:
    auth = guard.require_authorization(ROOT)
    for kw in (
        {"scenario": "final_holdout"},
        {"policy": "audit"},
        {"policy": "everything"},
        {"source": "HC-257"},
        {"source": "HC-225"},
    ):
        with pytest.raises(guard.UnauthorizedScopeError):
            guard.require_scope(auth, **kw)  # type: ignore[arg-type]
    guard.require_scope(auth, scenario="primary", policy="primary", source="HC-244")
    with pytest.raises(execute.ExecutionRefusedError, match="unknown"):
        execute.scenario_plan(["not_a_scenario"])
    with pytest.raises(runner.RunnerError):
        runner.policy_columns(load_registry(), "audit")


def test_scenario_missing_from_the_authorization_is_refused(
    tmp_path: Path, tiny
) -> None:
    root = _copy_repo(tmp_path)
    keep = [s for s in spec.SCENARIO_PLAN if s["name"] != "psu_grouped"]
    _write_auth(root, authorized_scenarios=[s["name"] for s in keep])
    with pytest.raises(guard.UnauthorizedScopeError):
        execute.execute(root, scenarios=["psu_grouped"], data=tiny, skip_preflight=True)


# ---------------------------------------------------------------- holdout denial
def test_holdout_request_is_denied_before_any_file_is_opened(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*a: object, **k: object) -> None:
        raise AssertionError("a file was opened before the source check")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(loader.DevelopmentSourceError):
        loader.load_model_data(ROOT, sources=("HC-244", "HC-257"))
    with pytest.raises(loader.DevelopmentSourceError):
        loader.require_development_source("HC-257")
    with pytest.raises(loader.DevelopmentSourceError):
        loader.require_development_source("HC-225")
    loader.require_development_source("HC-244")


def test_executor_cli_refuses_when_preflight_cannot_be_skipped_for_real_data() -> None:
    with pytest.raises(execute.ExecutionRefusedError):
        execute.execute(ROOT, scenarios=["primary"], data=None, skip_preflight=True)


# ----------------------------------------------------------- data verification
def test_data_verification_rejects_bad_cohorts_audit_overlap_and_forbidden_features(
    tiny,
) -> None:
    reg = load_registry()
    prices = {2024: 1, 2023: 1}
    counts = {p: int((tiny.panel == p).sum()) for p in tiny.panels}
    bc = {p: int((tiny.in_bc & (tiny.panel == p)).sum()) for p in tiny.panels}
    with pytest.raises(loader.ModelDataError, match="cohort A sizes"):
        loader.verify_model_data(tiny, reg, prices)
    # the verifier itself is exercised up to the (synthetic) cohort check
    with pytest.raises(loader.ModelDataError, match="primary B/C"):
        loader.verify_model_data(tiny, reg, prices, expected_a=counts)
    # past the cohort checks: household prefixes, features, audit, missingness
    wrong_prefix = replace(
        tiny, household=np.asarray([f"X{h[1:]}" for h in tiny.household], dtype=object)
    )
    with pytest.raises(loader.ModelDataError, match="panel prefix"):
        loader.verify_model_data(
            wrong_prefix, reg, prices, expected_a=counts, expected_bc=bc
        )
    leaked = replace(tiny, features=tiny.features.assign(TOTEXPY2=tiny.y))
    with pytest.raises(loader.ModelDataError):
        loader.verify_model_data(leaked, reg, prices, expected_a=counts, expected_bc=bc)
    audit_overlap = replace(
        tiny, audit=tiny.features[["AGEY1X"]].copy(), audit_codes=tiny.codes[["AGEY1X"]]
    )
    with pytest.raises(loader.ModelDataError):
        audit_overlap.validate()
    codes = tiny.codes.copy()
    first = next(c for c in codes.columns if (codes[c] == 0).all())
    codes.loc[codes.index[0], first] = -9
    with pytest.raises(loader.ModelDataError, match="reserved-code cell"):
        loader.verify_model_data(
            replace(tiny, codes=codes), reg, prices, expected_a=counts, expected_bc=bc
        )


def test_monetary_conversion_check_detects_a_wrong_factor() -> None:
    reg = load_registry()
    d = small_data(TINY, seed=5)
    from decimal import Decimal

    prices = {2022: Decimal("1.05"), 2023: Decimal("1.03"), 2024: Decimal("1.0")}
    for p in d.panels:
        reg["panels"][p] = {**reg["panels"][p], "years": [2022, 2023]}
    nominal = d.features.copy()
    synth = replace(
        d,
        y_nominal=d.y / 1.03,
        y_prev_nominal=d.y_prev / 1.03,
        nominal=nominal,
    )
    with pytest.raises(loader.ModelDataError, match="index factor"):
        loader._verify_conversion(synth, reg, prices)


# ------------------------------------------------- end-to-end executor, synthetic
def test_synthetic_end_to_end_execution_and_exact_resume(  # type: ignore[no-untyped-def]
    tiny, run_id, monkeypatch
) -> None:
    shrunk(monkeypatch)
    logs: list[str] = []
    first = execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=logs.append,
    )
    sc = first["scenarios"]["h1_no_prior_year"]
    n_units = 5 * len(spec.SCENARIO_FAMILIES["h1_no_prior_year"])
    assert sc["completed"] == n_units and sc["resumed"] == 0 and not first["timed_out"]
    assert (
        first["protocol_digest_sha256"]
        == guard.require_authorization(ROOT)["protocol_digest_sha256"]
    )
    manifest = json.loads(
        (execute.run_directory(ROOT, run_id) / "run_manifest.json").read_text()
    )
    assert manifest["scenarios"]["h1_no_prior_year"]["completed"] == n_units
    again = execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=logs.append,
    )
    assert again["scenarios"]["h1_no_prior_year"]["resumed"] == n_units
    assert again["scenarios"]["h1_no_prior_year"]["completed"] == 0
    # the stored units are valid and assemble into complete family sets
    sc_plan = execute.scenario_plan(["h1_no_prior_year"])[0]
    ctx, _cols, fams = execute.scenario_context(ROOT, tiny, sc_plan, load_registry())
    store = ArtifactStore(execute.run_directory(ROOT, run_id), sc_plan["name"], ctx)
    units = runner.load_units(store, tiny, "household", fams)
    assert execute.validate_units(units)["valid_units"] == n_units
    preds = runner.assemble_scenario(
        tiny, scenario="h1_no_prior_year", scheme="household", units=units
    )
    assert all(ps.complete for ps in preds.families.values())
    # no person-level data in the aggregate run manifest
    text = json.dumps(manifest)
    assert "P26:" not in text and "P27:" not in text


def test_budget_expiry_interrupts_between_units_and_resume_reproduces(  # type: ignore[no-untyped-def]
    tiny, run_id, monkeypatch
) -> None:
    shrunk(monkeypatch)
    stop = execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        budget_hours=0.0,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    assert stop["timed_out"]
    assert stop["scenarios"]["h1_no_prior_year"]["completed"] == 0
    # complete in two stages: a few units, then a simulated crash (missing receipt)
    sc_plan = execute.scenario_plan(["h1_no_prior_year"])[0]
    ctx, _cols, _fams = execute.scenario_context(ROOT, tiny, sc_plan, load_registry())
    store = ArtifactStore(execute.run_directory(ROOT, run_id), sc_plan["name"], ctx)
    done = execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    assert not done["timed_out"]
    ref = store.load_unit(2, "two_part")
    (store.unit_dir(2, "two_part") / artifacts.RECEIPT_FILE).unlink()  # crash mid-unit
    resumed = execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    assert resumed["scenarios"]["h1_no_prior_year"]["completed"] == 1
    again = store.load_unit(2, "two_part")
    assert again.selected == ref.selected
    assert np.allclose(again.pred, ref.pred, rtol=1e-9, atol=1e-6)


def test_stale_artifacts_after_code_data_or_fold_changes_are_refused(  # type: ignore[no-untyped-def]
    tiny, run_id, monkeypatch
) -> None:
    shrunk(monkeypatch)
    kw = dict(
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    execute.execute(ROOT, data=tiny, **kw)  # type: ignore[arg-type]
    # incorrect dataset digest: one outcome changed
    changed = replace(tiny, y=tiny.y + 1.0)
    with pytest.raises(StaleArtifactError):
        execute.execute(ROOT, data=changed, **kw)  # type: ignore[arg-type]
    # modified fold membership: households reassigned (same rows, different folds)
    shuffled = replace(tiny, household=np.roll(tiny.household, 3))
    ctx_a = runner.make_context(
        scenario="x",
        scheme="household",
        columns=("AGEY1X",),
        data=tiny,
        **execute.frozen_context_inputs(ROOT),
    )
    ctx_b = runner.make_context(
        scenario="x",
        scheme="household",
        columns=("AGEY1X",),
        data=shuffled,
        **execute.frozen_context_inputs(ROOT),
    )
    assert ctx_a["fold_digest"] != ctx_b["fold_digest"]
    with pytest.raises(StaleArtifactError):
        execute.execute(ROOT, data=shuffled, **kw)  # type: ignore[arg-type]
    # changed code / protocol / lock digests
    real = execute.frozen_context_inputs
    for field in ("code_digest", "protocol_digest", "lock_sha256", "spec_digest"):

        def altered(root: Path, field: str = field) -> dict[str, str]:
            out = real(root)
            out[field] = "f" * 64
            return out

        monkeypatch.setattr(execute, "frozen_context_inputs", altered)
        with pytest.raises(StaleArtifactError):
            execute.execute(ROOT, data=tiny, **kw)  # type: ignore[arg-type]
    monkeypatch.setattr(execute, "frozen_context_inputs", real)
    execute.execute(ROOT, data=tiny, **kw)  # type: ignore[arg-type]  # still resumable


def test_a_modified_fold_membership_is_detected_in_a_stored_unit(  # type: ignore[no-untyped-def]
    tiny, run_id, monkeypatch
) -> None:
    shrunk(monkeypatch)
    execute.execute(
        ROOT,
        scenarios=["h1_no_prior_year"],
        run_id=run_id,
        data=tiny,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    sc_plan = execute.scenario_plan(["h1_no_prior_year"])[0]
    ctx, _cols, fams = execute.scenario_context(ROOT, tiny, sc_plan, load_registry())
    store = ArtifactStore(execute.run_directory(ROOT, run_id), sc_plan["name"], ctx)
    units = runner.load_units(store, tiny, "household", fams)
    other = {s.outer: s for s in cv.outer_splits(tiny, "household")}
    bad = {f: dict(by) for f, by in units.items()}
    u = bad["ols"][0]
    rows = other[0].evaluation.copy()
    rows[0], rows[1] = rows[1], rows[0]
    bad["ols"][0] = replace(u, evaluation_rows=rows)
    with pytest.raises(Exception, match="do not match the plan"):
        runner.assemble_scenario(
            tiny, scenario="h1_no_prior_year", scheme="household", units=bad
        )


# ---------------------------------------------------- leakage and contamination
def test_evaluation_outcomes_never_influence_selection_or_predictions(  # type: ignore[no-untyped-def]
    mid, monkeypatch
) -> None:
    shrink_grids(monkeypatch, keep=3, trees=5)
    cols = runner.policy_columns(load_registry(), "primary")
    split = next(s for s in cv.outer_splits(mid, "household") if s.outer == 0)
    y2 = mid.y.copy()
    y2[split.evaluation] = (
        np.random.default_rng(0).permutation(y2[split.evaluation]) * 7.0 + 123.0
    )  # destroy the evaluation outcomes entirely
    leaky = replace(mid, y=y2)
    for family in ("ols", "two_part", "tweedie", "hgb"):
        a = cv.run_unit(
            mid,
            scenario="t",
            columns=cols,
            scheme="household",
            outer=0,
            family=family,
            cache=cv.PrepCache(),
            n_jobs=1,
        )
        b = cv.run_unit(
            leaky,
            scenario="t",
            columns=cols,
            scheme="household",
            outer=0,
            family=family,
            cache=cv.PrepCache(),
            n_jobs=1,
        )
        assert not a.failed and not b.failed, (family, a.failure_reason)
        assert a.selected == b.selected and a.scores == b.scores
        assert np.array_equal(a.pred, b.pred)
        assert a.ranking == b.ranking


def test_evaluation_features_do_not_contaminate_fold_local_preprocessing(  # type: ignore[no-untyped-def]
    mid,
) -> None:
    cols = runner.policy_columns(load_registry(), "primary")
    split = next(s for s in cv.outer_splits(mid, "household") if s.outer == 1)
    kinds = mid.kinds

    def fit_meta(data):  # type: ignore[no-untyped-def]
        pre = preprocess.FoldPreprocessor("linear", tuple(cols), kinds)
        pre.fit(data.features.iloc[split.train], data.codes.iloc[split.train])
        return pre.metadata()

    base = fit_meta(mid)
    feats = mid.features.copy()
    numeric = [c for c in cols if kinds[c] in ("dollar", "count", "numeric")]
    feats.iloc[split.evaluation, [feats.columns.get_loc(c) for c in numeric]] = 1e9
    contaminated = replace(mid, features=feats)
    assert fit_meta(contaminated) == base
    # and the other direction: training rows do change what is learned
    feats2 = mid.features.copy()
    feats2.iloc[split.train[:50], [feats2.columns.get_loc(c) for c in numeric]] = 5e5
    assert fit_meta(replace(mid, features=feats2)) != base


# ----------------------------------------------------------- invalid predictions
def test_invalid_predictions_are_failures_and_a_corrupted_unit_is_refused(  # type: ignore[no-untyped-def]
    mid, monkeypatch
) -> None:
    shrunk(monkeypatch)
    cols = runner.policy_columns(load_registry(), "primary")

    class NaNFitter(estimators.FamilyFitter):
        def fit_predict(self, x_train, y_train, x_test, ctx, config_ids=None):  # type: ignore[no-untyped-def]
            ids = list(config_ids) if config_ids is not None else spec.grid_ids("ols")
            return {
                cid: estimators.ConfigOutcome(failure="nonfinite_prediction")
                for cid in ids
            }

    monkeypatch.setitem(cv.FITTERS, "ols", NaNFitter())
    bad = cv.run_unit(
        mid,
        scenario="t",
        columns=cols,
        scheme="household",
        outer=0,
        family="ols",
        cache=cv.PrepCache(),
        n_jobs=1,
    )
    assert bad.failed and bad.pred is None  # recorded as a failure, never imputed
    monkeypatch.undo()
    shrink_grids(monkeypatch, keep=2, trees=5)
    good = cv.run_unit(
        mid,
        scenario="t",
        columns=cols,
        scheme="household",
        outer=0,
        family="ols",
        cache=cv.PrepCache(),
        n_jobs=1,
    )
    assert not good.failed, good.failure_reason
    assert execute.validate_units({"ols": {0: good}})["valid_units"] == 1
    assert execute.validate_units({"ols": {0: bad}})["failed_units"] == 1
    for corrupt in (np.nan, -1.0, np.inf):
        p = good.pred.copy()
        p[0] = corrupt
        with pytest.raises(execute.InvalidPredictionError):
            execute.validate_units({"ols": {0: replace(good, pred=p)}})
    raw = good.pred_raw.copy()
    raw[:] = raw + 1.0
    with pytest.raises(execute.InvalidPredictionError, match="max"):
        execute.validate_units({"ols": {0: replace(good, pred_raw=raw)}})


def test_execute_cli_exit_codes(tmp_path: Path) -> None:
    root = _copy_repo(tmp_path)
    (root / guard.AUTHORIZATION_PATH).unlink()
    assert run_cli.main(["--root", str(root), "execute", "--scenario", "primary"]) == 3
    assert run_cli.main(["--root", str(root), "verify-data"]) == 3


def test_nominal_view_swaps_only_dollar_values(tiny) -> None:
    reg = load_registry()
    assert reg  # registry loads
    with pytest.raises(execute.ExecutionRefusedError):
        execute.nominal_view(tiny)
    nom = small_data(TINY, seed=9)
    view = execute.nominal_view(
        replace(
            nom,
            y_nominal=nom.y * 2,
            y_prev_nominal=nom.y_prev * 2,
            nominal=nom.features * 1,
        )
    )
    assert np.allclose(view.y, nom.y * 2) and view.n == nom.n


def test_changed_grids_make_the_guard_refuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Grids are part of the frozen protocol: altering them at run time is refused."""
    guard.require_authorization(ROOT)
    shrink_grids(monkeypatch, keep=2, trees=5)
    with pytest.raises(guard.RealDataNotAuthorizedError, match="differs"):
        guard.require_authorization(ROOT)


def test_synthetic_evaluation_produces_clean_aggregate_results(  # type: ignore[no-untyped-def]
    mid, run_id, monkeypatch, tmp_path
) -> None:
    from healthcare_cost.modeling import develop

    shrunk(monkeypatch)
    names = [
        "primary",
        "h1_no_prior_year",
        "demographic_ablation",
        "panel26_to_panel27",
        "full_development_h1_reduced",
    ]
    execute.execute(
        ROOT,
        scenarios=names,
        run_id=run_id,
        data=mid,
        skip_preflight=True,
        n_jobs=1,
        log=lambda m: None,
    )
    res = develop.evaluate_run(ROOT, run_id, data=mid, log=lambda m: None)
    assert res["status"] == "complete"
    keys = sorted(
        {p.split(": ")[0].rsplit("/", 1)[-1] for p in res["disclosure_problems"]}
    )
    assert res["disclosure_problems"] == [], keys
    prim = res["primary"]
    for name in (
        "mean",
        "persistence",
        "ols",
        "ridge",
        "two_part",
        "tweedie",
        "rf",
        "hgb",
    ):
        assert prim["sets"][name]["complete"]
    for proc in ("traditional", "actuarial", "nonlinear", "overall"):
        assert prim["sets"][f"procedure:{proc}"]["complete"]
    pooled = prim["sets"]["ols"]["metrics"]["pooled"]
    assert pooled["rmse"] == pytest.approx(np.sqrt(pooled["mse"]))
    # H1 verification: expenditure-derived predictors absent, utilization counts kept
    ver = prim["hypotheses"]["H1"]["policy_verification"]
    assert ver["expenditure_derived_predictors_absent_from_reduced"]
    assert ver["utilization_counts_retained"]
    assert prim["hypotheses"]["confirmatory"] is False
    # the restricted roster is labelled and never contains RF
    rr = res["restricted_roster_primary"]
    assert rr["excluding"] == ["rf"]
    sens = res["sensitivities"]
    assert "restricted" in sens["demographic_ablation"]["roster"]
    assert "full primary roster" in sens["panel26_to_panel27"]["roster"]
    assert sens["psu_grouped"]["status"] == "not run (deferred)"
    full = res["full_development"]["full_development_h1_reduced"]
    assert "never reported as out-of-sample" in full["status"]
    # aggregate only: no household keys, no person-level arrays
    text = json.dumps(res, default=float)
    assert "P26:" not in text and "P27:" not in text
    assert prim["calibration"]["procedure:overall"]["by_predicted_group"]["deciles"]
    assert prim["two_part"]["identity_E_equals_p_times_severity"][
        "holds_to_relative_1e-9"
    ]
    hc = prim["high_cost"]["sets"]["procedure:overall"]["fold_specific_p95"]
    assert hc["n_events"] is None or hc["n_events"] >= 11
    # report generation is deterministic, aggregate-only and independent of refitting
    from healthcare_cost.modeling import reportgen

    doc = reportgen.build_report(res, provenance={"run_id": "synthetic"})
    out = tmp_path / "root"
    reportgen.write_json(out / reportgen.REPORT_JSON, doc)
    first = reportgen.render(out)
    assert len(first["figures"]) == 12
    snapshot = {
        f: (out / f).read_bytes()
        for f in [reportgen.REPORT_MD, reportgen.NOTEBOOK]
        + [f"{reportgen.FIGURE_DIR}/{n}" for n in first["figures"]]
    }
    reportgen.render(out)
    for f, payload in snapshot.items():
        assert (out / f).read_bytes() == payload, f"{f} is not deterministic"
    md = (out / reportgen.REPORT_MD).read_text()
    assert "not** confirmed" in md and "was not accessed" in md
    assert "P26:" not in md and "P27:" not in md
    nb = json.loads((out / reportgen.NOTEBOOK).read_text())
    assert all(c.get("outputs", []) == [] for c in nb["cells"])
    from healthcare_cost.analysis import disclosure

    assert disclosure.audit_report(doc) == []
