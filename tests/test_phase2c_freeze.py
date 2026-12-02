"""Phase 2C: the frozen specification, its integrity checks and amendment rules.

Only committed JSON, source files and synthetic temporary copies are used; no
person-level record is read.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from healthcare_cost.data import registry as reg
from healthcare_cost.data.specification import canonical_digest
from healthcare_cost.data.specification_v1 import (
    FROZEN_CODE_MODULES,
    PROVENANCE_FILES,
    build_frozen_specification,
    inner_fold_seed,
)
from healthcare_cost.data.specification_v1 import main as build_main
from healthcare_cost.governance import spec_integrity as si

ROOT = Path(__file__).resolve().parents[1]


def _spec() -> dict:
    return json.loads((ROOT / si.SPEC_PATH).read_text())


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A copy of every file the integrity check touches."""
    rels = {
        si.SPEC_PATH,
        si.MANIFEST_PATH,
        si.PROPOSED_PATH,
        *PROVENANCE_FILES.values(),
        *FROZEN_CODE_MODULES,
    }
    for rel in rels:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    return tmp_path


def _failed(report: si.VerificationReport) -> set[str]:
    return {c.name for c in report.failures()}


# ------------------------------------------------------------- committed freeze --
def test_committed_specification_verifies() -> None:
    report = si.verify_specification(ROOT)
    assert report.ok, report.render()
    report.raise_if_failed()


def test_builder_reproduces_the_committed_file_exactly() -> None:
    assert build_frozen_specification(ROOT) == _spec()
    assert build_frozen_specification(ROOT) == build_frozen_specification(ROOT)


def test_pinned_digest_matches_the_file() -> None:
    spec = _spec()
    assert spec["integrity"]["spec_digest_sha256"] == si.FROZEN_V1_DIGEST
    assert canonical_digest(spec) == si.FROZEN_V1_DIGEST
    assert re.fullmatch(r"[0-9a-f]{64}", si.FROZEN_V1_DIGEST)
    assert spec["integrity"]["is_freeze_digest"] is True


def test_status_and_scope() -> None:
    spec = _spec()
    assert spec["status"] == "FROZEN"
    assert spec["frozen"] is True
    assert spec["freeze_tag"] == "research-spec-v1"
    assert spec["freeze_scope"] == "initial research-design freeze"
    assert spec["fully_specified"] is False
    assert spec["supersedes"]["digest_sha256"] == si.PROPOSED_DIGEST
    assert spec["governance"]["software_release_tag"] is None
    assert spec["governance"]["no_remote_push_or_hosted_ci"] is True


def test_nine_decisions_are_resolved() -> None:
    resolutions = _spec()["decision_resolutions"]
    assert set(resolutions) == {f"D{i}" for i in range(1, 10)}
    assert all(text.startswith("approved") for text in resolutions.values())


# ------------------------------------------------------------------ the content --
def test_feature_policy_counts_and_isolation() -> None:
    policies = _spec()["predictors"]["policies"]
    assert {k: v["n_features"] for k, v in policies.items()} == {
        "primary": 54,
        "demographic_ablation": 51,
        "no_prior_year_expenditure": 35,
        "demographic_sensitivity": 65,
        "condition_flag_sensitivity": 68,
    }
    registry = json.loads((ROOT / "configs" / "variable_registry.json").read_text())
    flags = set(reg.policy_members(registry, "condition_flag_sensitivity"))
    primary = set(policies["primary"]["features"])
    assert not flags & primary
    assert len(flags) == 14
    audit = set(_spec()["predictors"]["fairness_audit_only"]["variables"])
    for entry in policies.values():
        assert not audit & set(entry["features"])
    assert {"AGEY1X", "SEX", "REGIONY1"} <= primary
    assert policies["demographic_ablation"]["removed_relative_to_primary"] == [
        "AGEY1X",
        "REGIONY1",
        "SEX",
    ]
    assert all(entry["isolation_verified"] for entry in policies.values())


def test_reduced_h1_policy_removes_every_expenditure_variable_and_keeps_counts() -> (
    None
):
    policies = _spec()["predictors"]["policies"]
    removed = policies["no_prior_year_expenditure"]["removed_relative_to_primary"]
    assert len(removed) == 19
    assert "TOTEXPY1" in removed
    kept = set(policies["no_prior_year_expenditure"]["features"])
    assert {"OBTOTVY1", "ERTOTY1", "RXTOTY1", "IPDISY1"} <= kept
    assert not any(name.endswith("EXPY1") for name in kept)


def test_cohort_counts_match_the_aggregate_report() -> None:
    cohorts = _spec()["cohorts"]
    counts = json.loads((ROOT / "reports" / "cohort_counts_phase2c.json").read_text())
    pooled = counts["pooled_development"]
    assert cohorts["structural_counts_pooled_development"]["persons"] == {
        k: v["persons"] for k, v in pooled.items()
    }
    assert set(cohorts["definitions"]) == {
        "A_R3",
        "BC_R7_within_R3",
        "BC_all5rds_sensitivity",
    }
    bc = cohorts["definitions"]["BC_R7_within_R3"]["boolean"]
    assert "ALL5RDS == 1 or (DIED == 1 and YEARIND == 1)" in bc
    assert "TOTEXPY2 applicable" in bc
    a = cohorts["definitions"]["A_R3"]["boolean"]
    assert a.startswith("YEARIND == 1 and LONGWT > 0")
    assert "ALL5RDS" not in a
    assert set(cohorts["eligibility_conditions_verified"]) == {
        "1_R3_requires_applicable_Y1_information_and_Y2_outcomes",
        "2_no_unnecessary_complete_case_or_all_five_round_restriction_for_A",
        "3_R7_consistent_with_documented_weighted_population",
        "4_inapplicable_expenditure_never_zero",
        "5_future_dependent_criteria_disclosed",
        "6_predictor_missingness_does_not_exclude",
    }
    assert "common_population_analysis" in cohorts


def test_pooling_and_lonely_psu_rules() -> None:
    survey = _spec()["survey"]
    pooling = survey["pooling"]
    assert "0.5 * LONGWT" in pooling["estimator_A_composite_totals"]["formula"]
    assert (
        "normalized within each panel"
        in (pooling["estimator_B_equal_weighted_panel_means"]["formula"])
    )
    assert pooling["pooled_rmse"].startswith("sqrt((1/P) sum_p MSE_p)")
    assert "no rule for combining LONGWT" in pooling["status"]
    assert "single calendar-year national estimate" in json.dumps(pooling)
    lonely = survey["lonely_psu"]
    assert lonely["primary_rule"] == "average"
    assert lonely["sensitivity_rule"].startswith("centered")
    assert lonely["error_if_no_non_singleton_stratum"] is True
    assert "shared cluster" in survey["variance_structure"]["shared_cells"]


def test_secondary_outcome_rules() -> None:
    secondary = _spec()["outcomes"]["secondary_exploratory"]
    assert secondary["variable"] == "TOTPRVY2"
    assert "PRVEVY1 == 1" in secondary["population"]
    assert "second-year coverage" in secondary["never_conditioned_on"]
    assert "retained" in secondary["zeros"]
    hypotheses = _spec()["hypotheses"]
    assert hypotheses["confirmatory_family"] == ["H1", "H2", "H3", "H4"]
    assert "TOTPRVY2" not in json.dumps(
        {k: v for k, v in hypotheses.items() if k != "secondary_outcome"}
    )


def test_high_cost_conventions_and_no_realized_percentile() -> None:
    high = _spec()["high_cost"]
    assert high["fixed_thresholds"] == [25000, 50000, 100000]
    assert high["development_percentile"]["level"] == 0.95
    assert high["development_percentile"]["computed_in_phase_2c"] is False
    assert "training fold only" in high["development_percentile"]["cross_validation"]
    assert high["classification"].startswith("an outcome at or above")
    assert high["h4_capacity"]["rule"].startswith("k = ceil(0.05 n)")
    assert high["h4_capacity"]["descriptive_fractions"] == ["1/100", "1/10"]


def test_inference_settings() -> None:
    inference = _spec()["inference"]
    assert inference["replicates"] == 20000
    assert inference["seed"] == 2026120202
    assert inference["unit"].startswith("household")
    assert inference["empirical_inference_authorized"] is False
    assert inference["multiplicity"].startswith("Holm")
    assert "UNADJUSTED" in inference["intervals"]["label"]
    assert "raw proportion" in inference["p_value_never"]
    assert inference["psu_robustness"]["required"] is True
    assert (
        inference["psu_robustness"]["is_not"]
        == "a full design-based variance estimator"
    )
    assert (
        "not claimed" in inference["not_claimed"]
        or "not presented" in (inference["not_claimed"])
    )
    validation = inference["synthetic_validation"]
    assert validation["data"] == "synthetic only; no MEPS value used"
    for scenario in validation["primary_procedure_results"].values():
        assert 0.03 <= scenario["type_I_mse_centered"] <= 0.07
        assert 0.03 <= scenario["type_I_capture_centered"] <= 0.07
    hyp = _spec()["hypotheses"]["multiplicity"]
    assert hyp == {"method": "Holm step-down", "family_wise_alpha": 0.05, "m": 4}


def test_model_budget_and_folds() -> None:
    model = _spec()["model_development"]
    assert model["cross_validation"]["outer_folds"] == 5
    assert model["cross_validation"]["inner_folds"] == 3
    assert model["tuning_budget"]["max_configurations_per_tuned_family"] == 12
    assert model["tuning_budget"]["max_workers"] == 2
    assert model["libraries_approved"]["prohibited"] == [
        "XGBoost",
        "LightGBM",
        "TensorFlow",
        "PyTorch",
    ]
    assert model["nothing_fitted"] is True
    assert "DEFERRED" in model["hyperparameter_grids"]


def test_inner_fold_seeds_are_distinct_and_outcome_independent() -> None:
    seeds = [inner_fold_seed(k) for k in range(5)]
    assert seeds == [20261202010 + k for k in range(5)]
    assert len(set(seeds)) == 5
    for bad in (-1, 5, True, 1.0):
        with pytest.raises(ValueError):
            inner_fold_seed(bad)  # type: ignore[arg-type]


def test_accounting_discrepancy_is_unresolved_and_not_called_rounding() -> None:
    accounting = _spec()["accounting_discrepancy"]
    assert accounting["status"] == "UNRESOLVED"
    assert accounting["cause"] == "unknown; rounding is NOT asserted"
    assert "retained" in accounting["decision"]
    maxima = [
        float(v["max_abs_discrepancy_dollars"])
        for v in accounting["checks_aggregate"].values()
    ]
    assert max(maxima) <= 4


def test_monetary_policy() -> None:
    money = _spec()["monetary_units"]
    assert money["primary_unit"] == "constant 2024 US dollars"
    assert money["sensitivities"] == ["nominal dollars"]
    assert money["realized_inflation_as_predictor"] is False
    assert money["annual_values"]["2024"] == "116.049"
    assert "DHLTRG" in money["index"]
    assert "not a real-time forecast" in money["interpretation"]


def test_holdout_stays_sealed_and_no_empirical_statistics_are_stored() -> None:
    spec = _spec()
    holdout = spec["governance"]["holdout"]
    assert holdout["state"] == "sealed"
    assert holdout["extraction_authorized"] is False
    assert holdout["parsing_authorized"] is False
    assert holdout["inspection_authorized"] is False
    assert holdout["archive_sha256"] == (
        "07727bb87e8400cbf735ee539b738e5eee668ebe010668f3eb3031561b526cb8"
    )
    assert spec["design"]["not_downloaded_and_not_authorized"] == [
        "HC-225",
        "HC-234",
        "HC-036",
    ]
    text = json.dumps(spec)
    # the only ten-digit integers are the four documented seeds: no person identifier
    tokens = set(re.findall(r"(?<![0-9a-zA-Z.])\d{9,10}(?![0-9a-zA-Z.])", text))
    assert tokens <= {
        "2026120201",
        "2026120202",
        "2026120203",
        "2026120204",
        "2026120302",
    }


def test_frozen_versus_deferred_is_recorded() -> None:
    parts = _spec()["frozen_vs_deferred"]
    assert set(parts["deferred"]) == {
        "model_development_protocol",
        "uncertainty_modeling_protocol",
        "final_holdout_protocol",
    }
    assert parts["frozen_now"]
    assert parts["no_ambiguity_blocking_freeze"] is True


# ----------------------------------------------------------------- tamper checks --
def test_sandbox_copy_verifies(sandbox: Path) -> None:
    assert si.verify_specification(sandbox).ok


def test_in_place_edit_without_digest_update_is_detected(sandbox: Path) -> None:
    path = sandbox / si.SPEC_PATH
    spec = json.loads(path.read_text())
    spec["inference"]["replicates"] = 10000
    path.write_text(json.dumps(spec, indent=2, sort_keys=True))
    failed = _failed(si.verify_specification(sandbox))
    assert "digest_recomputes" in failed
    assert "manifest_file_hash" in failed


def test_edit_with_recomputed_digest_is_still_detected(sandbox: Path) -> None:
    path = sandbox / si.SPEC_PATH
    spec = json.loads(path.read_text())
    spec["high_cost"]["fixed_thresholds"] = [1, 2, 3]
    spec["integrity"]["spec_digest_sha256"] = canonical_digest(spec)
    path.write_text(json.dumps(spec, indent=2, sort_keys=True))
    failed = _failed(si.verify_specification(sandbox))
    assert "digest_recomputes" not in failed
    assert "digest_matches_pinned" in failed
    assert "manifest_file_hash" in failed


def test_edit_updating_digest_and_manifest_is_caught_by_the_pinned_digest(
    sandbox: Path,
) -> None:
    path = sandbox / si.SPEC_PATH
    spec = json.loads(path.read_text())
    spec["inference"]["seed"] = 1
    spec["integrity"]["spec_digest_sha256"] = canonical_digest(spec)
    path.write_text(json.dumps(spec, indent=2, sort_keys=True))
    manifest_path = sandbox / si.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text())
    entry = next(e for e in manifest["specifications"] if e["version"] == "v1")
    entry["file_sha256"] = si.file_sha256(path)
    entry["digest_sha256"] = spec["integrity"]["spec_digest_sha256"]
    manifest_path.write_text(json.dumps(manifest))
    failed = _failed(si.verify_specification(sandbox))
    assert failed == {"digest_matches_pinned"}


def test_status_downgrade_is_detected(sandbox: Path) -> None:
    path = sandbox / si.SPEC_PATH
    spec = json.loads(path.read_text())
    spec["status"] = "PROPOSED"
    path.write_text(json.dumps(spec))
    assert "status_is_frozen" in _failed(si.verify_specification(sandbox))


@pytest.mark.parametrize("name", sorted(PROVENANCE_FILES))
def test_changing_a_pinned_file_is_detected(sandbox: Path, name: str) -> None:
    target = sandbox / PROVENANCE_FILES[name]
    target.write_bytes(target.read_bytes() + b"\n ")
    failed = _failed(si.verify_specification(sandbox))
    assert f"provenance_{name}" in failed


def test_changing_a_frozen_statistical_module_is_detected(sandbox: Path) -> None:
    target = sandbox / "src/healthcare_cost/inference/bootstrap.py"
    target.write_text(target.read_text() + "\n# tweak\n")
    assert "code_bootstrap.py" in _failed(si.verify_specification(sandbox))


def test_missing_files_are_detected(sandbox: Path) -> None:
    (sandbox / si.MANIFEST_PATH).unlink()
    assert "manifest_present" in _failed(si.verify_specification(sandbox))
    (sandbox / si.SPEC_PATH).unlink()
    assert _failed(si.verify_specification(sandbox)) == {"spec_file_present"}


def test_unparseable_spec_is_reported_not_raised(sandbox: Path) -> None:
    (sandbox / si.SPEC_PATH).write_text("{not json")
    assert _failed(si.verify_specification(sandbox)) == {"spec_parses"}


def test_modified_proposed_specification_is_detected(sandbox: Path) -> None:
    path = sandbox / si.PROPOSED_PATH
    proposed = json.loads(path.read_text())
    proposed["status"] = "FROZEN"
    path.write_text(json.dumps(proposed))
    failed = _failed(si.verify_specification(sandbox))
    assert "proposed_digest_preserved" in failed
    assert "proposed_status_unchanged" in failed


def test_report_raises_a_typed_error_listing_failures(sandbox: Path) -> None:
    (sandbox / PROVENANCE_FILES["data_sources"]).write_text("{}")
    with pytest.raises(si.SpecificationIntegrityError, match="provenance_data_sources"):
        si.verify_specification(sandbox).raise_if_failed()


# -------------------------------------------------------------------- git tag --
def _runner(tag_exists: bool, content: bytes):
    def run(args, cwd):
        if args[0] == "rev-parse":
            return (0 if tag_exists else 1), b""
        return 0, content

    return run


def test_git_tag_content_check(sandbox: Path) -> None:
    good = (sandbox / si.SPEC_PATH).read_bytes()
    ok = si.verify_specification(
        sandbox, check_git_tag=True, git_runner=_runner(True, good)
    )
    assert ok.ok
    bad = si.verify_specification(
        sandbox, check_git_tag=True, git_runner=_runner(True, good + b" ")
    )
    assert _failed(bad) == {"file_equals_tag_content"}
    missing = si.verify_specification(
        sandbox, check_git_tag=True, git_runner=_runner(False, good)
    )
    assert _failed(missing) == {"git_tag_present"}


# ------------------------------------------------------------------ amendments --
def _amendment(seq: int, spec_digest: str, **overrides) -> dict:
    doc = {
        "document": "research_specification_v1_amendment",
        "amends_version": "v1",
        "amendment_id": f"v1-amendment-{seq:03d}",
        "sequence": seq,
        "clause": "inference.replicates",
        "change": "increase to 40000",
        "reason": "Monte Carlo error",
        "approved_by": "reviewer",
        "approved_at": "2027-01-01",
        "opens_holdout": False,
        "integrity": {"amends_spec_digest_sha256": spec_digest},
    }
    doc.update(overrides)
    doc["integrity"] = {
        **doc["integrity"],
        "digest_sha256": si.amendment_digest(doc),
    }
    return doc


def _register(sandbox: Path, doc: dict, *, path: str | None = None) -> None:
    rel = path or f"{si.AMENDMENT_DIR}/amendment_001.json"
    target = sandbox / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc))
    manifest_path = sandbox / si.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text())
    manifest["amendments"].append(
        {
            "path": rel,
            "file_sha256": si.file_sha256(target),
            "digest_sha256": doc["integrity"]["digest_sha256"],
        }
    )
    manifest_path.write_text(json.dumps(manifest))


def test_valid_amendment_leaves_v1_untouched_and_verifies(sandbox: Path) -> None:
    before = (sandbox / si.SPEC_PATH).read_bytes()
    _register(sandbox, _amendment(1, si.FROZEN_V1_DIGEST))
    report = si.verify_specification(sandbox)
    assert report.ok, report.render()
    assert (sandbox / si.SPEC_PATH).read_bytes() == before


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"opens_holdout": True}, "may not open the holdout"),
        ({"approved_by": " "}, "approved_by"),
        ({"reason": ""}, "reason"),
        ({"amends_version": "v2"}, "amends_version"),
        ({"sequence": 2, "amendment_id": "v1-amendment-002"}, "sequence must be 1"),
        ({"amendment_id": "wrong"}, "amendment_id"),
    ],
)
def test_invalid_amendments_are_rejected(overrides: dict, fragment: str) -> None:
    doc = _amendment(1, si.FROZEN_V1_DIGEST, **overrides)
    problems = si.validate_amendment(
        doc, spec_digest=si.FROZEN_V1_DIGEST, expected_sequence=1
    )
    assert any(fragment in p for p in problems), problems


def test_amendment_for_another_digest_or_tampered_content_is_rejected() -> None:
    other = _amendment(1, "0" * 64)
    assert si.validate_amendment(
        other, spec_digest=si.FROZEN_V1_DIGEST, expected_sequence=1
    )
    doc = _amendment(1, si.FROZEN_V1_DIGEST)
    doc["change"] = "something else"
    problems = si.validate_amendment(
        doc, spec_digest=si.FROZEN_V1_DIGEST, expected_sequence=1
    )
    assert any("digest does not match" in p for p in problems)
    incomplete = {k: v for k, v in doc.items() if k != "approved_by"}
    assert si.validate_amendment(
        incomplete, spec_digest=si.FROZEN_V1_DIGEST, expected_sequence=1
    ) == ["missing field approved_by"]


def test_unapproved_amendment_in_the_manifest_fails_verification(
    sandbox: Path,
) -> None:
    _register(sandbox, _amendment(1, si.FROZEN_V1_DIGEST, opens_holdout=True))
    assert "amendment_001_valid" in _failed(si.verify_specification(sandbox))


def test_an_amendment_cannot_be_the_specification_file(sandbox: Path) -> None:
    doc = _amendment(1, si.FROZEN_V1_DIGEST)
    manifest_path = sandbox / si.MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text())
    manifest["amendments"].append(
        {"path": si.SPEC_PATH, "file_sha256": "x", "digest_sha256": "y"}
    )
    manifest_path.write_text(json.dumps(manifest))
    assert doc  # the document itself is irrelevant: the path is what is refused
    assert "amendment_001_separate_file" in _failed(si.verify_specification(sandbox))


def test_amendment_with_wrong_file_hash_fails(sandbox: Path) -> None:
    _register(sandbox, _amendment(1, si.FROZEN_V1_DIGEST))
    target = sandbox / si.AMENDMENT_DIR / "amendment_001.json"
    target.write_text(target.read_text() + " ")
    assert "amendment_001_file_hash" in _failed(si.verify_specification(sandbox))


# ------------------------------------------------------------------------- CLI --
def test_cli_verify_exit_codes(
    sandbox: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert si.main(["verify", "--root", str(sandbox)]) == 0
    assert "[FAIL]" not in capsys.readouterr().out
    (sandbox / PROVENANCE_FILES["price_index_config"]).write_text("{}")
    assert si.main(["verify", "--root", str(sandbox)]) == 1
    assert "[FAIL] provenance_price_index_config" in capsys.readouterr().out


def test_builders_refuse_to_overwrite(sandbox: Path) -> None:
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        build_main(["--root", str(sandbox), "--out", str(sandbox / si.SPEC_PATH)])
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        si.main(["write-manifest", "--root", str(sandbox)])


def test_manifest_records_v1_and_preserved_proposed_specification() -> None:
    manifest = json.loads((ROOT / si.MANIFEST_PATH).read_text())
    by_version = {e["version"]: e for e in manifest["specifications"]}
    assert by_version["v1"]["digest_sha256"] == si.FROZEN_V1_DIGEST
    assert by_version["v1"]["status"] == "FROZEN"
    assert by_version["v1-proposed"]["digest_sha256"] == si.PROPOSED_DIGEST
    assert by_version["v1-proposed"]["status"] == "PROPOSED"
    assert manifest["amendments"] == []
