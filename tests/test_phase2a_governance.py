"""Governance checks on the committed Phase 2A configuration and repository hygiene."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from healthcare_cost.data import acquisition as acq

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
TEXT_SUFFIXES = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".lock"}
SKIP_DIRS = {".venv", ".git", ".pytest_cache", ".ruff_cache", "data", "artifacts"}
APPROVED = {"HC-244", "HC-252", "HC-257"}


def _load(name: str) -> dict:
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


def _tracked_candidates() -> list[Path]:
    out = []
    for path in REPO.rglob("*"):
        rel = path.relative_to(REPO)
        if path.is_file() and not (set(rel.parts) & SKIP_DIRS):
            out.append(path)
    return out


# ------------------------------------------------------- data-sources config
def test_sources_config_validates_and_only_approved_candidates_are_authorized() -> None:
    config = _load("data_sources.json")
    acq.validate_sources_config(config)
    authorized = {s["source_id"] for s in config["sources"] if s["download_authorized"]}
    assert authorized == APPROVED
    unauthorized = [s for s in config["sources"] if not s["download_authorized"]]
    assert {s["source_id"] for s in unauthorized} >= {"HC-036", "HC-225", "HC-234"}
    for source in unauthorized:
        assert source["artifacts"] == []


def test_authorized_artifacts_are_official_pinned_and_data_is_zip_ascii() -> None:
    config = _load("data_sources.json")
    for source in config["sources"]:
        if not source["download_authorized"]:
            continue
        roles = {a["role"] for a in source["artifacts"]}
        assert roles == {"data", "programming_statements", "codebook", "documentation"}
        for artifact in source["artifacts"]:
            acq.validate_official_url(artifact["url"])
            assert re.fullmatch(r"[0-9a-f]{64}", artifact["expected_sha256"])
            assert artifact["expected_size_bytes"] > 0
        data = [a for a in source["artifacts"] if a["role"] == "data"]
        assert [a["filename"] for a in data] == [f"{source['dest_subdir']}dat.zip"]


def test_manifest_matches_pinned_config() -> None:
    config = _load("data_sources.json")
    manifest = _load("data_manifest.json")
    pins = {
        (s["source_id"], a["filename"]): (
            a["expected_sha256"],
            a["expected_size_bytes"],
        )
        for s in config["sources"]
        for a in s["artifacts"]
    }
    seen = {
        (e["source_id"], e["filename"]): (e["sha256"], e["size_bytes"])
        for e in manifest["artifacts"]
    }
    assert seen == pins
    assert set(manifest["skipped_unauthorized"]) == {"HC-036", "HC-225", "HC-234"}
    for entry in manifest["artifacts"]:
        acq.validate_official_url(entry["url"])
        if entry["filename"].endswith(".zip"):
            names = [m["name"] for m in entry["archive_members"]]
            assert names == [entry["filename"].replace("dat.zip", ".dat")]


def test_no_data_license_is_assigned() -> None:
    config = _load("data_sources.json")
    statement = config["license_statement"]
    assert statement.startswith("No open-source or Creative Commons license")
    flat = json.dumps(config).lower()
    for token in ("cc0", "cc-by", "creative commons attribution", "spdx"):
        assert token not in flat


# ------------------------------------------------------ design proposal config
def test_design_proposal_is_not_frozen_and_makes_honest_claims() -> None:
    proposal = _load("research_design_proposal.json")
    assert proposal["status"] == "proposed_not_frozen"
    assert proposal["frozen"] is False
    assert proposal["out_of_time_claims"] == {
        "later_cohort_holdout": True,
        "out_of_calendar_period": False,
        "strictly_prospective": False,
    }
    assert proposal["no_thresholds_from_holdout_outcomes"] is True
    assert proposal["inflation"]["future_inflation_as_predictor"] is False
    assert proposal["financial_risk"]["never_sum_individual_quantiles"] is True
    assert proposal["financial_risk"]["assume_independence"] is False
    assert proposal["financial_risk"]["status"] == "design_only"
    assert set(proposal["designs"]) == {"A", "B_prime", "C"}
    assert proposal["recommended_design"] == "B_prime"
    assert proposal["designs"]["B_prime"]["holdout"] == ["HC-257"]
    assert proposal["confirmatory_family"] == ["H1", "H2", "H3", "H4"]
    assert "H5" in proposal["descriptive"]


def test_holdout_panel_is_never_in_a_development_or_validation_role() -> None:
    proposal = _load("research_design_proposal.json")
    for name, design in proposal["designs"].items():
        development = set(design["development"])
        validation = design["validation"]
        validation_files = set(validation) if isinstance(validation, list) else set()
        assert not (development & set(design["holdout"])), name
        assert not (validation_files & set(design["holdout"])), name


def test_design_proposal_counts_match_documentation_table() -> None:
    proposal = _load("research_design_proposal.json")
    files = proposal["files"]
    assert {k: v["documented_persons"] for k, v in files.items()} == {
        "HC-244": 6741,
        "HC-252": 8292,
        "HC-257": 8872,
    }
    for info in files.values():
        assert info["documented_both_years"] < info["documented_persons"]


# --------------------------------------------------------- repository hygiene
def test_gitignore_blocks_raw_data_and_person_level_outputs() -> None:
    text = (REPO / ".gitignore").read_text()
    for pattern in ("data/raw/*", "data/processed/*", "*.zip", "*.dat", "artifacts/*"):
        assert pattern in text


def test_no_personal_absolute_paths_or_credentials_in_text_files() -> None:
    offenders: list[str] = []
    pattern = re.compile(r"/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|C:\\\\Users")
    secret = re.compile(
        r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}"
    )
    for path in _tracked_candidates():
        if path.suffix not in TEXT_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(text):
            offenders.append(f"path:{path.relative_to(REPO)}")
        if secret.search(text):
            offenders.append(f"secret:{path.relative_to(REPO)}")
    assert offenders == []


def test_no_data_or_binary_artifacts_outside_ignored_directories() -> None:
    forbidden = {
        ".dat", ".dta", ".sas7bdat", ".xpt", ".ssp", ".sav", ".zip", ".gz", ".csv",
        ".tsv", ".xlsx", ".xls", ".parquet", ".feather", ".arrow", ".sqlite", ".db",
        ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".h5", ".pt", ".onnx",
    }  # fmt: skip
    offenders = [
        str(p.relative_to(REPO))
        for p in _tracked_candidates()
        if p.suffix.lower() in forbidden
    ]
    assert offenders == []


def test_registry_and_config_contain_no_record_level_values() -> None:
    # Registry/config JSON may hold names, labels, codes and layouts only.
    registry = _load("variable_registry.json")
    allowed_keys = {
        "harmonized_name", "source_names", "availability", "definition", "type",
        "units", "reference_period", "earliest_availability",
        "documented_reserved_codes", "transformation", "role", "admission",
        "policy_membership", "justification", "leakage_concerns", "permitted_uses",
        "documentation_reference", "layout", "information_timing",
            "forecast_origin_status", "retrospective_update_risk",
    }  # fmt: skip
    for entry in registry["variables"]:
        assert set(entry) == allowed_keys
        for layout in entry["layout"].values():
            assert set(layout) == {
                "start",
                "width",
                "decimals",
                "is_character",
                "label",
            }


@pytest.mark.parametrize(
    "doc",
    [
        "cohort_design.md",
        "variable_dictionary.md",
        "survey_methodology.md",
        "evaluation_design.md",
        "data_provenance.md",
        "research_protocol.md",
        "mathematical_foundations.md",
        "roadmap.md",
        "reproducibility.md",
    ],
)
def test_phase2a_documents_exist_and_declare_status(doc: str) -> None:
    text = (REPO / "docs" / doc).read_text(encoding="utf-8")
    assert len(text) > 500
    assert "FROZEN" in text or "frozen" in text
