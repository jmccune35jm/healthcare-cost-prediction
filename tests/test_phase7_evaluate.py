"""Phase 7A: evaluation building blocks on synthetic arrays only."""

from __future__ import annotations

import numpy as np
import pytest

from healthcare_cost.final_holdout import evaluate, spec


def _inputs(n: int = 40, **kw):
    rng = np.random.default_rng(1)
    y = rng.gamma(1.0, 3000.0, n)
    base = dict(
        y=y,
        y_prev=y * 0.9,
        household=np.arange(n).astype(object),
        stratum=np.repeat(np.arange(4), n // 4),
        psu=np.tile(np.arange(2), n // 2),
        weight=np.ones(n),
        in_bc=np.ones(n, dtype=bool),
        in_r7=np.ones(n, dtype=bool),
        mean={"primary_ols": y * 1.1},
        calibrated={},
        distributions={},
        dev_y=y,
        dev_y_prev=y,
    )
    base.update(kw)
    return evaluate.EvalInputs(**base)


def test_thresholds_use_the_lower_empirical_quantile():
    dev = np.arange(1.0, 101.0)  # n = 100: x_(ceil(95)) = 95
    thr = evaluate.thresholds(dev)
    assert thr["development_p95"] == 95.0
    assert thr["fixed_25000"] == 25_000.0 and thr["fixed_100000"] == 100_000.0
    assert float(np.quantile(dev, 0.95)) != 95.0  # linear interpolation differs


def test_cell_gate_suppresses_small_counts():
    assert evaluate._c(0) == 0
    assert evaluate._c(spec.MIN_CELL - 1) is None
    assert evaluate._c(spec.MIN_CELL) == spec.MIN_CELL


def test_validate_refuses_nonfinite_negative_or_misaligned():
    ok = _inputs()
    ok.validate()
    bad = _inputs()
    bad.y[0] = np.nan
    with pytest.raises(evaluate.EvaluationError):
        bad.validate()
    neg = _inputs()
    neg.mean["primary_ols"][3] = -1.0
    with pytest.raises(evaluate.EvaluationError):
        neg.validate()
    short = _inputs()
    short.weight = short.weight[:-1]
    with pytest.raises(evaluate.EvaluationError):
        short.validate()


def test_secondary_private_payment_is_descriptive_and_gated():
    n = 40
    assert evaluate.secondary_private_payment(_inputs())["status"] == "not_requested"
    sec = np.zeros(n, dtype=bool)
    sec[:5] = True  # below the small-cell minimum
    small = _inputs(y_private=np.full(n, 10.0), in_secondary=sec)
    out = evaluate.secondary_private_payment(small)
    assert out["status"] == "suppressed_small_cell" and out["n_persons"] is None
    sec[:20] = True
    big = _inputs(y_private=np.full(n, 10.0), in_secondary=sec)
    out = evaluate.secondary_private_payment(big)
    assert out["status"] == "reported"
    assert out["observed_mean_private_payment"] == 10.0
    assert "no model" in out["role"]


def test_secondary_private_payment_refuses_negative_values():
    n = 40
    sec = np.ones(n, dtype=bool)
    yp = np.full(n, 5.0)
    yp[2] = -1.0
    with pytest.raises(evaluate.EvaluationError):
        evaluate.secondary_private_payment(_inputs(y_private=yp, in_secondary=sec))


def test_baselines_are_the_two_mandatory_ones():
    b = evaluate.baselines(_inputs())
    assert set(b) == {"historical_mean", "prior_year_persistence"}
    assert np.all(b["historical_mean"] == b["historical_mean"][0])


def test_frozen_effect_conventions_are_unchanged():
    assert spec.HYPOTHESES["H1"]["baseline"] == "traditional_reduced"
    assert spec.HYPOTHESES["H2"]["baseline"] == "primary_ols"
    assert spec.HYPOTHESES["H3"]["baseline"] == "actuarial"
    assert spec.HYPOTHESES["H4"]["status"].startswith("descriptive")
    assert spec.EFFECT_DEFINITION.startswith("RMSE_baseline - RMSE_candidate")
    assert spec.FIXED_THRESHOLDS == (25_000.0, 50_000.0, 100_000.0)
    assert spec.EXPLORATORY_ATTACHMENT == 250_000.0
    assert spec.CAPTURE_FRACTIONS == {
        "top_5pct": 0.05,
        "top_1pct": 0.01,
        "top_10pct": 0.10,
    }
    assert spec.FEATURE_POLICY_COUNTS == {
        "primary": 54,
        "no_prior_year_expenditure": 35,
    }
