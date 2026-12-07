"""Phase 8B-R1: cross-platform CI remediation (engineering tests only).

Covers the test infrastructure added after the first hosted Linux runs:

* the committed-figure comparison policy (byte-exact on macOS arm64, decoded-pixel-exact
  elsewhere) and its sensitivity,
* the identifier-safe run id used by the synthetic evaluation test,
* the platform-local synthetic manifest (development-prediction digests regenerated on
  the machine under test) and the numerical invariance check,
* the hosted CI workflow properties (timeout, pipefail, no masking of a failing suite).

No scientific, protocol, model, holdout or executor code is touched, and no HC-257
record is read.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ci_support import FORCE_ENV, identifier_safe_run_id, is_reference_environment
from figure_compare import (
    MAX_CHANNEL_DIFFERENCE,
    MAX_DIFFERING_PIXEL_FRACTION,
    FigureMismatchError,
    compare_png_bytes,
)
from healthcare_cost.analysis import disclosure
from healthcare_cost.final_holdout import (
    executor,
    pipeline_fixtures,
    r1_executor,
    r1_synthetic,
    r1_validation,
    spec,
    synthetic,
)
from platform_fixtures import (
    INVARIANCE_RTOL,
    PlatformFixture,
    assert_dev_predictions_invariant,
    make_platform_fixture,
)

ROOT = Path(__file__).resolve().parents[1]
FIGURES = sorted((ROOT / "reports/figures").glob("fig1[345]_*.png"))
CI = ROOT / ".github/workflows/ci.yml"


# ------------------------------------------------------------------- figure policy
def test_the_figure_tolerances_are_exactly_zero():
    assert MAX_CHANNEL_DIFFERENCE == 0
    assert MAX_DIFFERING_PIXEL_FRACTION == 0.0


def test_committed_figures_exist_and_decode():
    assert len(FIGURES) >= 11 + 7
    for path in FIGURES:
        data = path.read_bytes()
        assert compare_png_bytes(data, data) == {
            "max_channel_difference": 0,
            "differing_pixel_fraction": 0.0,
        }


def _reencode(data: bytes, **save_kwargs) -> bytes:
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, "PNG", **save_kwargs)
    return out.getvalue()


def test_a_different_compressor_stream_with_the_same_pixels_is_accepted():
    """The only difference seen between platforms: the DEFLATE byte stream."""
    data = FIGURES[0].read_bytes()
    other = _reencode(data, compress_level=1)
    assert other != data  # the byte streams differ ...
    assert (
        compare_png_bytes(data, other)["max_channel_difference"] == 0
    )  # ... pixels not


def _with_pixel(data: bytes, xy: tuple[int, int], delta: int) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    px = list(image.getpixel(xy))
    px[0] = (px[0] + delta) % 256
    image.putpixel(xy, tuple(px))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


@pytest.mark.parametrize("delta", [1, 8, 128])
def test_a_single_changed_pixel_is_rejected_whatever_its_size(delta):
    data = FIGURES[0].read_bytes()
    with pytest.raises(FigureMismatchError, match="decoded pixels differ"):
        compare_png_bytes(data, _with_pixel(data, (3, 5), delta))


def test_a_changed_plot_element_is_rejected():
    data = FIGURES[0].read_bytes()
    image = Image.open(io.BytesIO(data)).convert("RGBA")
    w, h = image.size
    arr = np.asarray(image).copy()
    arr[h // 2 : h // 2 + 6, w // 4 : w // 4 + 40, :3] = 0  # a bar-sized black patch
    out = io.BytesIO()
    Image.fromarray(arr).save(out, "PNG")
    with pytest.raises(FigureMismatchError, match="decoded pixels differ"):
        compare_png_bytes(data, out.getvalue())


def test_different_dimensions_are_rejected():
    data = FIGURES[0].read_bytes()
    image = Image.open(io.BytesIO(data))
    out = io.BytesIO()
    image.crop((0, 0, image.size[0] - 1, image.size[1])).save(out, "PNG")
    with pytest.raises(FigureMismatchError, match="dimensions differ"):
        compare_png_bytes(data, out.getvalue())


def test_a_different_figure_is_rejected():
    a, b = FIGURES[0].read_bytes(), FIGURES[1].read_bytes()
    with pytest.raises(FigureMismatchError):
        compare_png_bytes(a, b)


def test_corrupt_and_non_png_data_are_rejected():
    data = FIGURES[0].read_bytes()
    with pytest.raises(FigureMismatchError, match="valid PNG"):
        compare_png_bytes(data, data[: len(data) // 2])
    with pytest.raises(FigureMismatchError, match="not a PNG"):
        compare_png_bytes(data, b"GIF89a" + data[6:])
    flipped = bytearray(data)
    flipped[len(flipped) // 2] ^= 0xFF  # corrupts the compressed stream or its CRC
    with pytest.raises(FigureMismatchError):
        compare_png_bytes(data, bytes(flipped))


def test_the_policy_is_byte_exact_on_the_reference_environment(tmp_path):
    from figure_compare import assert_matches_committed_figure

    committed = FIGURES[0]
    if is_reference_environment():
        # the committed file regenerated byte-for-byte is the original guarantee
        assert_matches_committed_figure(committed, committed)
        tmp = tmp_path / "reencoded.png"
        tmp.write_bytes(_reencode(committed.read_bytes(), compress_level=1))
        with pytest.raises(AssertionError, match="bytes differ"):
            assert_matches_committed_figure(committed, tmp)


# --------------------------------------------------------------------- run id
def test_the_run_id_can_never_trip_the_identifier_audit():
    long_digits = re.compile(r"\d{9,}")
    seen = {identifier_safe_run_id() for _ in range(5000)}
    assert len(seen) == 5000  # still unique
    for rid in seen:
        assert not long_digits.search(rid)
        assert disclosure.audit_report({"run_id": rid}) == []


def test_the_audit_itself_still_rejects_a_long_digit_string():
    """The test-side fix did not weaken the disclosure audit."""
    problems = disclosure.audit_report({"run_id": "_test_1234567890"})
    assert problems
    assert "long digit string" in problems[0]


# ----------------------------------------------------- platform-local fixture
@pytest.fixture(scope="module")
def world():
    reg = json.loads((ROOT / "configs/variable_registry.json").read_text("utf-8"))
    prices = json.loads((ROOT / "configs/price_index.json").read_text("utf-8"))
    return synthetic.make_world(
        reg, prices, n_dev_households=300, n_hold_households=400
    )


@pytest.fixture(scope="module")
def local_fixture(world):
    mp = pytest.MonkeyPatch()
    mp.setenv(FORCE_ENV, "1")
    try:
        return make_platform_fixture(world, distributions=False)
    finally:
        mp.undo()


def test_the_platform_local_fixture_changes_only_development_digests(
    world, local_fixture
):
    original = pipeline_fixtures.make_fixture(world)
    assert isinstance(local_fixture, PlatformFixture)
    assert local_fixture.zero_preds.n_hold == 0
    assert local_fixture.eval_preds.n_hold > 0
    a, b = (
        original.manifest["fitted_procedures"],
        local_fixture.manifest["fitted_procedures"],
    )
    for role, rec in a["mean"].items():
        for key, value in rec.items():
            if key != "development_prediction_digest_sha256":
                assert b["mean"][role][key] == value, (role, key)
    for key, value in a["calibrated_ols"].items():
        if key != "development_prediction_digest_sha256":
            assert b["calibrated_ols"][key] == value
    assert a["distributions"] == b["distributions"]  # untouched without distributions


def test_the_platform_local_manifest_is_exact_for_the_refit_shape_and_still_strict(
    world, local_fixture, tmp_path
):
    """The exact digest comparison passes for the refit shape, fails on tampering."""
    cols = local_fixture.columns_by_policy
    sup = r1_validation.synthetic_supplement(local_fixture)
    unseen = r1_validation.unseen_level_records(world, cols["primary"], stride=41)
    comb, n_dev = r1_synthetic.combined_for(world, unseen)
    from healthcare_cost.final_holdout import fit

    preds = fit.fit_and_predict(comb, n_dev, cols, include_distributions=False)
    ctx = pipeline_fixtures.make_context(
        local_fixture, tmp_path / "ctx", hold_records=unseen
    )
    ctx.manifest = {
        "fitted_procedures": {
            **local_fixture.manifest["fitted_procedures"],
            "distributions": {},
        }
    }
    digests = r1_executor.fitted_state_digests(
        comb, n_dev, cols, spec.PROCEDURES, preds
    )
    assert r1_executor.manifest_checks_r1(ctx, preds, sup, digests)["verified"]
    for role in ("primary_ols", "ridge", "nonlinear"):
        bad = json.loads(json.dumps(ctx.manifest))
        key = "development_prediction_digest_sha256"
        bad["fitted_procedures"]["mean"][role][key] = "0" * 64
        ctx.manifest = bad
        with pytest.raises(executor.ExecutionError, match="differs from the manifest"):
            r1_executor.manifest_checks_r1(ctx, preds, sup, digests)
        ctx.manifest = {
            "fitted_procedures": {
                **local_fixture.manifest["fitted_procedures"],
                "distributions": {},
            }
        }


def test_the_invariance_check_has_a_stated_tolerance_off_the_reference(monkeypatch):
    base = np.linspace(1.0, 5000.0, 400)
    monkeypatch.setenv(FORCE_ENV, "1")
    assert_dev_predictions_invariant(base, base)
    ulp = np.nextafter(base, np.inf)
    assert_dev_predictions_invariant(base, ulp)  # one-bit differences are absorbed
    assert np.max(np.abs(ulp - base) / base) < INVARIANCE_RTOL
    with pytest.raises(AssertionError):
        assert_dev_predictions_invariant(base, base * (1 + 1e-9))  # real change
    monkeypatch.delenv(FORCE_ENV)
    if is_reference_environment():
        with pytest.raises(AssertionError):
            assert_dev_predictions_invariant(base, ulp)  # exact on the reference


def test_the_default_fixture_is_the_original_one_on_the_reference(world, monkeypatch):
    monkeypatch.delenv(FORCE_ENV, raising=False)
    if is_reference_environment():
        fx = make_platform_fixture(world, distributions=False)
        assert not isinstance(fx, PlatformFixture)


# --------------------------------------------------------------------- CI workflow
def _ci() -> str:
    return CI.read_text("utf-8")


def test_the_ci_job_timeout_is_thirty_minutes():
    assert re.search(r"^\s+timeout-minutes: 30\s*$", _ci(), re.M)
    assert "timeout-minutes: 15" not in _ci()


def test_the_tests_step_fails_exactly_when_pytest_fails():
    text = _ci()
    block = text[text.index("- name: Tests") : text.index("- name: Summarize")]
    assert "id: pytest" in block
    assert re.search(r"shell: bash\b.*-e\b.*pipefail", block)
    assert "pytest -rfEs --tb=short" in block
    assert "| tee" in block
    assert "|| true" not in block
    assert not re.search(r"^\s*continue-on-error\s*:", text, re.M)
    assert "if:" not in block  # the Tests step always runs when reached


def test_the_diagnostic_annotation_cannot_mask_a_failing_suite():
    text = _ci()
    summary = text[text.index("- name: Summarize") : text.index("- name: Require")]
    final = text[text.index("- name: Require") :]
    assert "if: always()" in summary
    assert not re.search(r"^\s*(python -m )?pytest\b", summary, re.M)  # never runs it
    # the last step independently turns the job red unless the Tests step succeeded
    assert "if: always()" in final
    assert 'test "${{ steps.pytest.outcome }}" = "success"' in final
    assert text.rstrip().endswith('= "success"')  # nothing runs after it
    assert not re.search(r"^\s*continue-on-error\s*:", text, re.M)


def test_the_ci_pins_runner_locks_history_and_two_worker_limit():
    text = _ci()
    assert "runs-on: ubuntu-24.04" in text
    assert "fetch-depth: 0" in text
    assert "--require-hashes -r requirements-phase4.lock" in text
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert f'{var}: "2"' in text
    for use in re.findall(r"uses:\s*(\S+)", text):
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), use


def test_the_diagnostic_branch_workflow_is_not_part_of_main():
    assert not (ROOT / ".github/workflows/diag.yml").exists()
    assert not (ROOT / ".ci_diag").exists()


# ------------------------------------------------------------------ documentation
def test_the_documentation_states_the_platform_boundaries_and_no_stale_ci_claim():
    repro = " ".join((ROOT / "docs/reproducibility.md").read_text("utf-8").split())
    readme = " ".join((ROOT / "README.md").read_text("utf-8").split())
    for needle in (
        "macOS arm64",
        "byte for byte",
        "identical decoded",
        "No cross-platform empirical reproducibility is claimed",
        "Frozen fingerprint and recovery tests on Linux",
        "timeout is 30 minutes",
    ):
        assert needle in repro, needle
    assert "No cross-platform empirical" in readme
    stale = re.compile(
        r"never (executed|run)[^.]{0,40}hosted|has not been run on GitHub-hosted"
        r"|no remote,\s+push or hosted execution",
        re.I,
    )
    for rel in ("README.md", "docs/reproducibility.md", "docs/release_preparation.md"):
        assert not stale.search((ROOT / rel).read_text("utf-8")), rel
    limits = (ROOT / "docs/limitations_and_threats_to_validity.md").read_text("utf-8")
    assert not stale.search(limits)
