"""Phase 7B-R1: fitted-state fingerprint versus evaluation diagnostics (synthetic only).

Adversarial regression tests 1-10 plus the original-defect regression.  No holdout record
is used: synthetic records only.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from healthcare_cost.final_holdout import (
    executor,
    fit,
    pipeline_fixtures,
    r1_executor,
    r1_fingerprint,
    r1_synthetic,
    r1_validation,
    spec,
    synthetic,
)
from healthcare_cost.modeling import spec as m4
from healthcare_cost.modeling.preprocess import FoldPreprocessor
from platform_fixtures import assert_dev_predictions_invariant, make_platform_fixture

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def world():
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    return synthetic.make_world(
        reg, prices, n_dev_households=120, n_hold_households=120
    )


@pytest.fixture(scope="module")
def cols(world):
    return pipeline_fixtures.policy_columns(world.registry)


@pytest.fixture(scope="module")
def populations(world, cols):
    recs = list(world.hold_records)
    fields_ = r1_synthetic.nominal_source_fields(world, cols["primary"])
    mod = recs
    for i, (_c, src) in enumerate(fields_[:3]):
        mod = r1_synthetic.with_nominal_level(
            mod, world.schema, src, list(range(i, len(recs), 17)), 9
        )
    pops = {
        "clean": recs,
        "unseen": mod,
        "unseen_reversed": list(reversed(mod)),
        "unseen_half": mod[: len(mod) // 2],
        "unseen_shuffled": [
            mod[i] for i in np.random.default_rng(3).permutation(len(mod))
        ],
    }
    return {
        k: r1_synthetic.role_study(*r1_synthetic.combined_for(world, v), cols)
        for k, v in pops.items()
    }


@pytest.fixture(scope="module")
def fx(world):
    return pipeline_fixtures.make_fixture(world)


@pytest.fixture(scope="module")
def sup(fx):
    return r1_validation.synthetic_supplement(fx)


def _fitted(world, cols, role="primary_ols"):
    p = spec.PROCEDURES[role]
    kind = m4.PREPROCESSING_KIND[p["family"]]
    data = world.dev
    train = np.arange(data.n)
    pre = FoldPreprocessor(kind, tuple(cols[p["policy"]]), data.kinds)
    pre.fit(data.features.iloc[train], data.codes.iloc[train])
    xtr = pre.transform(data.features.iloc[train], data.codes.iloc[train])
    return pre, xtr


# ------------------------------------------------------------ the original defect
def test_original_defect_reproduced_and_corrected(populations):
    """Regression: the original fingerprint depends on the evaluation rows (fails under
    the original semantics); the corrected fingerprints do not."""
    cmp = r1_synthetic.comparison(populations["clean"], populations["unseen"])
    assert all(c["original_fingerprint_changed"] for c in cmp.values())
    assert not any(c["fitted_state_fingerprint_changed"] for c in cmp.values())
    assert not any(c["training_metadata_changed"] for c in cmp.values())


# ----------------------------------------------- 1. unseen-category counts
def test_01_unseen_category_counts_do_not_alter_fitted_state(populations):
    a, b = populations["clean"], populations["unseen"]
    for role in a:
        assert (
            a[role]["fitted_state_digest_sha256"]
            == b[role]["fitted_state_digest_sha256"]
        )
        ca = a[role]["evaluation_diagnostics"]["unseen_level_rows_transformed"]
        cb = b[role]["evaluation_diagnostics"]["unseen_level_rows_transformed"]
        assert cb > ca


# ----------------------------------------------- 2. evaluation row counts
def test_02_evaluation_row_counts_do_not_alter_fitted_state(populations):
    a, b = populations["unseen"], populations["unseen_half"]
    for role in a:
        assert (
            a[role]["fitted_state_digest_sha256"]
            == b[role]["fitted_state_digest_sha256"]
        )
        assert (
            a[role]["training_metadata_digest_sha256"]
            == b[role]["training_metadata_digest_sha256"]
        )
    cmp = r1_synthetic.comparison(a, b)
    assert any(c["original_fingerprint_changed"] for c in cmp.values())


# ----------------------------------------------- 3. evaluation row ordering
@pytest.mark.parametrize("name", ["unseen_reversed", "unseen_shuffled"])
def test_03_evaluation_row_ordering_does_not_alter_fingerprints(populations, name):
    assert populations["unseen"] == populations[name]


# ----------------------------------------------- 4. diagnostics remain recorded
def test_04_diagnostics_remain_recorded(populations):
    for pop in populations.values():
        for fp in pop.values():
            assert set(fp["evaluation_diagnostics"]) == set(
                r1_fingerprint.EVALUATION_DIAGNOSTICS
            )
    assert r1_fingerprint.EVALUATION_DIAGNOSTICS == ("unseen_level_rows_transformed",)


def test_diagnostics_are_attributable_to_evaluation_rows(populations):
    for role, fp in populations["unseen"].items():
        base = populations["clean"][role]["evaluation_diagnostics"]
        assert (
            fp["evaluation_diagnostics"]["unseen_level_rows_transformed"]
            >= base["unseen_level_rows_transformed"]
        )


def test_original_digest_is_reconstructed_from_training_metadata(populations):
    for fp in populations["unseen"].values():
        assert (
            r1_fingerprint.reconstruct_legacy_digest(
                fp["training_metadata"], fp["evaluation_diagnostics"]
            )
            == fp["legacy_preprocessing_digest_sha256"]
        )


def test_unclassified_metadata_field_fails_closed():
    meta = dict.fromkeys(r1_fingerprint.FIELD_CLASSES, 0)
    meta["a_new_field"] = 1
    with pytest.raises(r1_fingerprint.FingerprintError):
        r1_fingerprint.split_metadata(meta)


def test_only_one_field_is_evaluation_dependent():
    cls = r1_fingerprint.FIELD_CLASSES
    assert [k for k, v in cls.items() if v == "C"] == ["unseen_level_rows_transformed"]
    assert set(cls.values()) <= {"A", "B", "C", "D"}


# ------------------------------------------------ 5-10: tampering fails verification
def _mutations(world, cols):
    out = {}
    pre, xtr = _fitted(world, cols)
    honest = r1_fingerprint.fitted_state_digest(r1_fingerprint.fitted_state(pre, xtr))

    def tampered(fn):
        p = copy.deepcopy(pre)
        fn(p)
        return r1_fingerprint.fitted_state_digest(r1_fingerprint.fitted_state(p, xtr))

    def imputation(p):
        plan = next(x for x in p._plans if x.kind in ("dollar", "count", "numeric"))
        plan.median += 1.0

    def scaling(p):
        p._scale = p._scale * 1.0001

    def category(p):
        plan = next(x for x in p._plans if x.onehot and x.kept_tokens)
        plan.kept_tokens = [*plan.kept_tokens[:-1], "99"]

    def ordering(p):
        p.names_ = list(reversed(p.names_))

    def mask(p):
        p._keep_final = ~p._keep_final

    out["imputation"] = tampered(imputation)
    out["scaling"] = tampered(scaling)
    out["category_mapping"] = tampered(category)
    out["feature_ordering"] = tampered(ordering)
    out["preprocessing_state"] = tampered(mask)
    return honest, out


@pytest.mark.parametrize(
    "name",
    [
        "imputation",  # 5
        "scaling",  # 6
        "category_mapping",  # 7
        "feature_ordering",  # 8
        "preprocessing_state",  # 10
    ],
)
def test_tampered_fitted_state_changes_fingerprint_and_fails_verification(
    world, cols, fx, sup, name, tmp_path
):
    honest, mutated = _mutations(world, cols)
    assert mutated[name] != honest
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    preds = fx.zero_preds
    good = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    assert r1_executor.manifest_checks_r1(ctx, preds, sup, good)["verified"]
    bad = dict(good)
    bad["primary_ols"] = mutated[name]
    with pytest.raises(executor.ExecutionError, match="fitted preprocessing state"):
        r1_executor.manifest_checks_r1(ctx, preds, sup, bad)


def test_fitted_state_covers_every_role_component(world, cols):
    pre, xtr = _fitted(world, cols)
    state = r1_fingerprint.fitted_state(pre, xtr)
    for key in (
        "plans",
        "raw_names",
        "raw_owner",
        "keep_constant",
        "mean",
        "scale",
        "keep_final",
        "final_names",
        "conventions",
        "train_matrix",
        "column_kinds",
    ):
        assert key in state
    assert state["scale"] is not None and state["mean"] is not None
    assert "unseen_level_rows_transformed" not in json.dumps(state)


# ----------------------------------------------- 9. changing a model parameter fails
@pytest.mark.parametrize(
    "key",
    [
        "parameter_digest_sha256",
        "development_prediction_digest_sha256",
        "configuration",
    ],
)
def test_09_changed_model_parameter_fails(fx, sup, key, tmp_path):
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    preds = fx.zero_preds
    digests = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    manifest = copy.deepcopy(ctx.manifest)
    manifest["fitted_procedures"]["mean"]["primary_ols"][key] = "tampered"
    ctx.manifest = manifest
    with pytest.raises(executor.ExecutionError, match="differs from the manifest"):
        r1_executor.manifest_checks_r1(ctx, preds, sup, digests)


def test_corrected_check_keeps_the_calibration_and_distribution_checks(
    fx, sup, tmp_path
):
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    preds = fx.zero_preds
    digests = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    manifest = copy.deepcopy(ctx.manifest)
    manifest["fitted_procedures"]["calibrated_ols"][
        "development_prediction_digest_sha256"
    ] = "x"
    ctx.manifest = manifest
    with pytest.raises(executor.ExecutionError, match="calibrated_ols"):
        r1_executor.manifest_checks_r1(ctx, preds, sup, digests)


def test_training_metadata_change_fails(fx, sup, tmp_path):
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    preds = fx.zero_preds
    digests = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    bad = copy.deepcopy(sup)
    bad["roles"]["ridge"]["training_metadata_digest_sha256"] = "0" * 64
    with pytest.raises(executor.ExecutionError, match="training-side"):
        r1_executor.manifest_checks_r1(ctx, preds, bad, digests)


def test_evaluation_diagnostic_below_development_value_fails(fx, sup, tmp_path):
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx")
    preds = fx.zero_preds
    digests = {r: sup["roles"][r]["fitted_state_digest_sha256"] for r in preds.mean}
    bad = copy.deepcopy(sup)
    bad["roles"]["ridge"]["evaluation_diagnostic_reference_development_only"][
        "unseen_level_rows_transformed"
    ] += 10
    with pytest.raises(executor.ExecutionError, match="below its development value"):
        r1_executor.manifest_checks_r1(ctx, preds, bad, digests)


# ------------------------------------------ the original check fails, corrected passes
def test_original_check_fails_and_corrected_passes_end_to_end(tmp_path):
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    world = synthetic.make_world(
        reg, prices, n_dev_households=300, n_hold_households=400
    )
    cols = pipeline_fixtures.policy_columns(reg)
    # platform-local manifest digests off the macOS arm64 reference (identical there)
    fx = make_platform_fixture(world, distributions=False)
    sup = r1_validation.synthetic_supplement(fx)
    unseen = r1_validation.unseen_level_records(world, cols["primary"], stride=41)
    comb, n_dev = r1_synthetic.combined_for(world, unseen)
    preds = fit.fit_and_predict(comb, n_dev, cols, include_distributions=False)
    ctx = pipeline_fixtures.make_context(fx, tmp_path / "ctx", hold_records=unseen)
    ctx.manifest = {
        "fitted_procedures": {
            **fx.manifest["fitted_procedures"],
            "distributions": {},
        }
    }
    with pytest.raises(executor.ExecutionError, match="preprocessing_digest_sha256"):
        executor._manifest_checks(ctx, preds)
    digests = r1_executor.fitted_state_digests(
        comb, n_dev, cols, spec.PROCEDURES, preds
    )
    out = r1_executor.manifest_checks_r1(ctx, preds, sup, digests)
    assert out["verified"] is True
    inc = out["evaluation_diagnostics_recorded"]
    assert all(
        v["evaluation_only_increment"]["unseen_level_rows_transformed"] > 0
        for v in inc.values()
    )
    # invariance: predictions of the development rows equal the zero-holdout fit
    # (exact on the reference environment, to a stated tolerance elsewhere)
    for role, f in preds.mean.items():
        assert_dev_predictions_invariant(
            fx.zero_preds.mean[role].pred, preds.dev_part(f.pred), what=role
        )
