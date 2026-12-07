"""Platform-local synthetic manifests for the executor-level tests (Phase 8B-R1).

Why this exists.  The synthetic executor tests build a "frozen" manifest from a
zero-holdout reconstruction (the fitted models predicting only the development rows) and
later let the executor refit with development *and* holdout-like rows and compare the
development-row prediction digests.  On the macOS arm64 reference environment the
development predictions are bit-for-bit independent of how many evaluation rows are
appended, so the digests agree.

On x86-64 Linux the BLAS matrix-vector kernels evaluate the last ``n % 4`` rows of a
call with a different arithmetic path from the interior rows (OpenBLAS tail handling),
so ``X[:n] @ b`` and ``(X @ b)[:n]`` can differ in the last bit of a few development
rows.
Hosted CI measured this (diagnostic run 47929381591, docs/reproducibility.md): one row
of 617 differs by ~1e-16 relative; which procedures are affected depends on the runner's
CPU model and the pinned OpenBLAS core type, and no core type removes the effect.  The
SHA-256 of the prediction array is of course sensitive to one bit.

What this module does.  Off the reference environment, the platform-local fixture
regenerates *only* the development-prediction digests of the synthetic manifest from a
fit with the same evaluation-set shape as the executor's refit (same machine, same
BLAS), so the executor's exact digest comparison remains exact and meaningful.  Every
other manifest field (configuration, parameter digests, preprocessing fingerprints) is
kept from the zero-holdout reconstruction and still compared exactly.  A separate
numerical invariance check (``assert_dev_predictions_invariant``) preserves the
evaluation-row invariance property with a stated tolerance.  No cryptographic comparison
is relaxed and no test is skipped.

On the reference environment the original fixture is returned unchanged.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np

from ci_support import use_platform_local_paths
from healthcare_cost.final_holdout import (
    fit,
    pipeline_fixtures,
    r1_synthetic,
    synthetic,
)

#: captured at import time, before any test replaces ``pipeline_fixtures.make_fixture``
_REAL_MAKE_FIXTURE = pipeline_fixtures.make_fixture

#: Relative tolerance of the *numerical* invariance check of development predictions to
#: the number of appended evaluation rows.  Observed hosted-CI differences are at most
#: 8e-16 relative (about 4 ulp of a double, one row in several hundred).  1e-12 is
#: about 4,500 ulp: far above accumulated rounding of a dot product of < 1e3 terms and
#: nine orders of magnitude below any modelling-relevant difference.  Never used for a
#: digest.
INVARIANCE_RTOL = 1e-12


@dataclass
class PlatformFixture(pipeline_fixtures.Fixture):
    """A synthetic fixture whose manifest development digests are platform-local."""

    eval_preds: fit.FinalPredictions | None = None


def assert_dev_predictions_invariant(
    reference: np.ndarray, observed: np.ndarray, *, what: str = ""
) -> None:
    """Development predictions must not depend on appended evaluation rows.

    Exact on the reference environment, to ``INVARIANCE_RTOL`` elsewhere.
    """
    if not use_platform_local_paths():
        assert np.array_equal(reference, observed), what
        return
    np.testing.assert_allclose(
        observed, reference, rtol=INVARIANCE_RTOL, atol=0.0, err_msg=what
    )


def _check_invariance(zero: fit.FinalPredictions, full: fit.FinalPredictions) -> None:
    for role, f in zero.mean.items():
        assert_dev_predictions_invariant(
            f.pred, full.dev_part(full.mean[role].pred), what=f"mean/{role}"
        )
    zc, fc = zero.calibrated, full.calibrated
    for key, arr in zc["arrays"].items():
        assert_dev_predictions_invariant(
            np.asarray(arr),
            full.dev_part(fc["arrays"][key]),
            what=f"calibrated_ols/{key}",
        )
    for cand, arrays in zero.dist_arrays.items():
        for key, arr in arrays.items():
            if key == "evaluation_rows":
                continue
            assert_dev_predictions_invariant(
                np.asarray(arr),
                full.dev_part(full.dist_arrays[cand][key]),
                what=f"{cand}/{key}",
            )


def localize_manifest(
    manifest: dict[str, Any],
    zero: fit.FinalPredictions,
    full: fit.FinalPredictions,
    *,
    distributions: bool,
) -> dict[str, Any]:
    """Copy of ``manifest`` whose development-prediction digests come from ``full``.

    ``full`` must be a fit on the same development rows (and the same evaluation-set
    shape as the refit under test).  Everything except the digests of development-row
    predictions is carried over unchanged from the zero-holdout manifest.
    """
    if distributions:
        _check_invariance(zero, full)
    else:
        for role, f in zero.mean.items():
            assert_dev_predictions_invariant(
                f.pred, full.dev_part(full.mean[role].pred), what=f"mean/{role}"
            )
    out = copy.deepcopy(manifest)
    fp = out["fitted_procedures"]
    rec = fit.fit_records(full)
    for role, r in rec["mean"].items():
        fp["mean"][role]["development_prediction_digest_sha256"] = r[
            "development_prediction_digest_sha256"
        ]
    if rec["calibrated_ols"]:
        fp["calibrated_ols"]["development_prediction_digest_sha256"] = rec[
            "calibrated_ols"
        ]["development_prediction_digest_sha256"]
    if distributions:
        for cand, r in rec["distributions"].items():
            fp["distributions"][cand]["development_parameter_digests_sha256"] = r[
                "development_parameter_digests_sha256"
            ]
    return out


def make_platform_fixture(
    world: synthetic.SyntheticWorld, *, distributions: bool = True
) -> pipeline_fixtures.Fixture:
    """Drop-in for ``pipeline_fixtures.make_fixture`` (see the module docstring)."""
    fx = _REAL_MAKE_FIXTURE(world)
    if not use_platform_local_paths():
        return fx
    combined, n_dev = r1_synthetic.combined_for(world, world.hold_records)
    full = fit.fit_and_predict(
        combined, n_dev, fx.columns_by_policy, include_distributions=distributions
    )
    manifest = localize_manifest(
        fx.manifest, fx.zero_preds, full, distributions=distributions
    )
    return PlatformFixture(
        world=fx.world,
        columns_by_policy=fx.columns_by_policy,
        manifest=manifest,
        zero_preds=fx.zero_preds,
        eval_preds=full,
    )
