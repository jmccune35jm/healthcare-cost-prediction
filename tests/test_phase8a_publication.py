"""Phase 8A: publication readiness (acceptance manifest, audit, README, packaging).

Nothing here reads a data file or a holdout record: every test uses committed files,
git metadata, synthetic fixtures or temporary copies.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from healthcare_cost.publication import acceptance, audit, notebook_ids

ROOT = Path(__file__).resolve().parents[1]
_COPY_DIRS = ("configs", "reports", "src")
_COPY_FILES = (
    "requirements.lock",
    "requirements-phase3.lock",
    "requirements-phase4.lock",
)


def _read_json(rel: str):
    return json.loads((ROOT / rel).read_text("utf-8"))


def _git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def _has_tags_and_checkpoint() -> bool:
    tags = set(_git("tag", "--list").split())
    ok = subprocess.run(
        ["git", "cat-file", "-e", f"{acceptance.ACCEPTED_CHECKPOINT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    return set(acceptance.EXPECTED_TAGS) <= tags and ok.returncode == 0


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A private copy of everything the manifest verifier reads (no git, no data)."""
    dest = tmp_path_factory.mktemp("repo")
    for rel in _COPY_DIRS:
        shutil.copytree(
            ROOT / rel,
            dest / rel,
            ignore=shutil.ignore_patterns("__pycache__", "figures", "*.png"),
        )
    for rel in _COPY_FILES:
        shutil.copy(ROOT / rel, dest / rel)
    return dest


@pytest.fixture
def work(tree: Path, tmp_path: Path) -> Path:
    dest = tmp_path / "repo"
    shutil.copytree(tree, dest)
    return dest


# ----------------------------------------------------------- acceptance manifest
def test_manifest_digest_is_self_consistent():
    rec = _read_json(acceptance.MANIFEST_PATH)
    assert rec["integrity"]["manifest_digest_sha256"] == acceptance.manifest_digest(rec)
    assert rec["accepted_checkpoint_commit"] == acceptance.ACCEPTED_CHECKPOINT
    assert set(rec["tags"]) == set(acceptance.EXPECTED_TAGS)
    assert rec["accepted_identities"] == dict(sorted(acceptance.EXPECTED.items()))


def test_manifest_binds_the_accepted_receipt_chain_and_result():
    rec = _read_json(acceptance.MANIFEST_PATH)
    chain = rec["receipt_chain"]
    assert chain["n_receipts"] == 14
    assert chain["lifecycle_state"] == "REPORTED"
    assert chain["authorization_consumption_count"] == 1
    assert chain["invocation_count"] == 1
    assert chain["bound_resumes"] == 0
    assert chain["chain_head_sha256"] == acceptance.EXPECTED["final_chain_head"]
    assert chain["result_file_sha256"] == acceptance.EXPECTED["result_file_sha256"]
    assert len(chain["original_six_receipts"]) == 6
    assert rec["holdout_status"].startswith("accessed")


def test_manifest_matches_the_committed_files_without_git():
    problems = acceptance.verify_manifest(
        ROOT, require_git=False, check_local_run=False
    )
    assert problems == []


@pytest.mark.skipif(
    not _has_tags_and_checkpoint(), reason="tags or checkpoint absent in this checkout"
)
def test_manifest_matches_git_state():
    problems = acceptance.verify_manifest(
        ROOT, require_git=True, post_publication=bool(_git("remote"))
    )
    assert problems == []


@pytest.mark.parametrize(
    "rel",
    [
        "configs/final_holdout_protocol_v1.json",
        "configs/phase7b_r3_recovery_protocol.json",
        "configs/phase7_authorization.json",
        "configs/final_model_artifact_manifest.json",
        "reports/final_holdout_results.json",
        "requirements-phase4.lock",
    ],
)
def test_tampering_with_a_bound_file_is_detected(work: Path, rel: str):
    path = work / rel
    path.write_bytes(path.read_bytes() + b"\n ")
    problems = acceptance.verify_manifest(
        work, require_git=False, check_local_run=False
    )
    assert problems, rel


def test_tampering_with_frozen_dependency_code_is_detected(work: Path):
    path = work / "src/healthcare_cost/uncertainty/calibration.py"
    path.write_text(path.read_text("utf-8") + "\n# changed\n", "utf-8")
    problems = acceptance.verify_manifest(
        work, require_git=False, check_local_run=False
    )
    assert any("frozen_dependency_code" in p or "executor" in p for p in problems)


def test_a_mismatch_with_an_accepted_identity_stops_the_build(work: Path, monkeypatch):
    bad = dict(acceptance.EXPECTED, result_file_sha256="0" * 64)
    monkeypatch.setattr(acceptance, "EXPECTED", bad)
    with pytest.raises(ValueError, match="differ from the record"):
        acceptance.build_manifest(work)


def test_a_missing_manifest_is_a_problem(work: Path):
    (work / acceptance.MANIFEST_PATH).unlink()
    assert acceptance.verify_manifest(work, require_git=False) == [
        f"{acceptance.MANIFEST_PATH} is missing"
    ]


def test_the_manifest_records_its_limitations():
    text = " ".join(_read_json(acceptance.MANIFEST_PATH)["limitations"]).lower()
    for phrase in ("signature", "unsigned", "truncation", "git-ignored"):
        assert phrase in text


# ----------------------------------------------------------------------- audit
def test_the_committed_audit_has_no_blocking_findings():
    rep = _read_json(audit.REPORT_PATH)
    assert rep["blocking_findings_present"] is False
    assert rep["no_holdout_record_accessed"] is True
    assert len(rep["human_review_items"]) >= 2


def test_the_tracked_tree_has_no_forbidden_content():
    rep = audit.scan_tracked(ROOT)
    assert rep["findings"] == []


def test_every_notebook_is_clean_deterministic_and_output_free():
    problems = audit.notebook_problems(ROOT)
    assert len(problems) == 5
    assert not any(problems.values()), problems


def test_every_figure_is_a_tracked_clean_png():
    problems = audit.figure_problems(ROOT)
    assert len(problems) >= 50
    assert not any(problems.values()), problems


def test_data_and_artifact_patterns_stay_ignored():
    rep = audit.ignore_rules(ROOT)
    assert rep["sample_paths_that_must_be_ignored_but_are_not"] == []
    assert rep["publication_files_excluded_by_ignore_rules"] == []


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("path = '/" + "Users/someone/proj'", "personal_path"),
        ("api" + "_key = 'abcdefgh12345678'", "credential"),
        ("contact me@example.org", "email"),
        ("id 1234567890 here", "ten_digit_identifier"),
    ],
)
def test_the_audit_patterns_detect_what_they_claim_to(text: str, kind: str):
    hits: list[dict] = []
    allowed: list[dict] = []
    audit._scan_text("docs/x.md", text, hits, allowed)
    assert [h["kind"] for h in hits] == [kind]
    assert allowed == []


def test_test_sources_are_allow_listed_but_still_reported():
    hits: list[dict] = []
    allowed: list[dict] = []
    audit._scan_text("tests/t.py", "assert '/" + "Users/x' not in s", hits, allowed)
    assert hits == []
    assert [a["kind"] for a in allowed] == ["personal_path"]


def test_cell_id_convention():
    assert audit._index_based("phase4b-cell-003", 3)
    assert audit._index_based("cell-010", 10)
    assert not audit._index_based("phase4b-cell-003", 4)
    assert not audit._index_based("random-id", 0)


# -------------------------------------------------------------------- notebooks
def test_notebook_02_equals_the_deterministic_regeneration():
    committed = json.loads(
        (ROOT / "notebooks/02_model_development.ipynb").read_text("utf-8")
    )
    assert notebook_ids.phase4b_notebook() == committed


def test_notebook_05_does_not_show_log_scores_and_names_the_holdout():
    nb = json.loads((ROOT / "notebooks/05_final_holdout.ipynb").read_text("utf-8"))
    code = "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )
    assert "log_score" not in code
    text = json.dumps(nb)
    assert "HC-257" in text
    assert "constant 2024" in text


# ---------------------------------------------------------------------- README
def _readme() -> str:
    return (ROOT / "README.md").read_text("utf-8")


def test_readme_has_the_required_title_and_sections():
    text = _readme()
    assert text.startswith(
        "# Healthcare Expenditure Prediction & Financial Risk Modeling"
    )
    for heading in (
        "## Overview",
        "## Objectives",
        "## Data and cohort design",
        "## Methodology",
        "## Primary development findings",
        "## High-cost concentration and ranking",
        "## Predictive uncertainty and distributions",
        "## Aggregate financial risk (hypothetical simulation)",
        "## Final holdout findings (HC-257, Panel 28)",
        "## Statistical limitations",
        "## Reproducibility",
        "## Repository organization",
        "## Data use restrictions and citation",
        "## License",
    ):
        assert heading in text, heading


@pytest.mark.parametrize(
    "phrase",
    [
        "production-ready",
        "production ready",
        "validated for insurers",
        "statistically confirmed",
        "untouched holdout",
    ],
)
def test_readme_avoids_overclaiming_phrases(phrase: str):
    assert phrase not in _readme().lower()


def test_readme_states_the_governance_disclosure_and_license_split():
    text = _readme()
    assert "not untouched" in text
    assert "MIT" in text
    assert "HC-244" in text and "HC-252" in text and "HC-257" in text
    assert "C7" in text and "C8" in text
    assert "no confirmatory rejection is claimed" in text


def _dollars(n: float) -> str:
    return f"{round(n):,}"


def test_readme_holdout_numbers_equal_the_accepted_artifact():
    res = _read_json("reports/final_holdout_results.json")
    text = _readme().replace("\\$", "$")
    models = res["mean_metrics"]["models"]
    rmse = {k: models[k]["rmse"] for k in models}
    for key in (
        "primary_ols",
        "ridge",
        "nonlinear",
        "actuarial",
        "traditional_reduced",
        "prior_year_persistence",
        "historical_mean",
    ):
        assert f"${_dollars(rmse[key])}" in text, key
    h = res["inference"]
    # sign convention: baseline minus candidate
    d = {
        "H1": rmse["traditional_reduced"] - rmse["primary_ols"],
        "H2": rmse["primary_ols"] - rmse["actuarial"],
        "H3": rmse["actuarial"] - rmse["nonlinear"],
    }
    assert f"+${_dollars(d['H1'])}" in text
    assert f"−${_dollars(-d['H2'])}" in text
    assert f"+${_dollars(d['H3'])}" in text
    assert h is not None
    cap = models["primary_ols"]["capture"]["top_5pct"]
    assert f"{100 * cap['model']:.1f}%" in text
    ols = models["primary_ols"]
    assert f"{-100 * ols['aggregate_relative_error']:.1f}%" in text


def test_readme_aggregate_numbers_equal_the_artifact():
    res = _read_json("reports/final_holdout_results.json")
    text = _readme()
    b1 = res["financial_risk"]["models"]["B1_prior_year_group_empirical"]["aggregate"]
    assert b1["observed"] == 84363189.0
    assert "84.36M" in text and "78.73M" in text
    assert "1.0715" in text
    ols = res["mean_metrics"]["models"]["primary_ols"]
    assert ols["aggregate_relative_error"] == pytest.approx(-0.0667630751)


def test_readme_links_resolve_to_tracked_files():
    tracked = set(audit.tracked_files(ROOT)) | {
        str(p.relative_to(ROOT)) for p in (ROOT / "docs").glob("*.md")
    }
    text = _readme()
    for target in re.findall(r"\]\(([^)#]+)\)", text):
        if target.startswith(("http://", "https://")):
            continue
        assert target in tracked or (ROOT / target).exists(), target


def test_readme_uses_few_figures():
    figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", _readme())
    assert 3 <= len(figures) <= 6
    for f in figures:
        assert (ROOT / f).is_file()


# ------------------------------------------------------------------- figures
@pytest.mark.parametrize(
    "path",
    sorted(
        str(p.relative_to(ROOT)) for p in (ROOT / "reports/figures").glob("fig14_*.png")
    ),
)
def test_hypothetical_figures_are_distinguishable_from_results(path: str):
    # the footnote is rendered into the pixels; the renderer constant carries the text
    from healthcare_cost.financial_risk import render

    assert "Hypothetical" in render.HYPOTHETICAL_NOTE
    assert "not a forecast" in render.HYPOTHETICAL_NOTE
    assert (ROOT / path).stat().st_size > 5_000


def test_holdout_figure_footer_text_is_explicit():
    from healthcare_cost.final_holdout import render

    note = render.FIGURE_NOTE
    assert "HC-257" in note and "constant 2024 USD" in note and "descriptive" in note
    assert render.FIGURES[5][0] == "fig15_06_distribution_metrics"


# ------------------------------------------------------------- documentation
def test_supplemental_documents_exist_and_cross_reference():
    names = (
        "index.md",
        "execution_governance_and_recovery.md",
        "phase8a_supplemental_clarifications.md",
        "limitations_and_threats_to_validity.md",
        "data_use_and_citation.md",
        "release_preparation.md",
    )
    index = (ROOT / "docs/index.md").read_text("utf-8")
    for name in names:
        assert (ROOT / "docs" / name).is_file(), name
        if name != "index.md":
            assert name in index, name


def test_governance_document_reconciles_the_counts():
    text = (
        (ROOT / "docs/execution_governance_and_recovery.md")
        .read_text("utf-8")
        .replace("*", "")
    )
    for needle in (
        "one mechanical failure",
        "one process interruption",
        "one completed evaluation",
        "not an untouched",
        "no external anchor",
        "PREDICTIONS_SEALED",
        "descriptive",
    ):
        assert needle in text, needle
    evidence = _read_json("reports/phase7b_final_execution_evidence.json")
    assert evidence["n_receipts"] == len(evidence["receipts"]) == 14


def test_limitations_register_covers_the_required_topics():
    text = (
        (ROOT / "docs/limitations_and_threats_to_validity.md")
        .read_text("utf-8")
        .lower()
    )
    for topic in (
        "retrospective",
        "overlapping calendar years",
        "insurer liability",
        "household",
        "influential",
        "heavy-tailed",
        "collinearity",
        "miscalibration",
        "mean anchoring",
        "d4 is incomplete",
        "composition",
        "external replication",
    ):
        assert topic in text, topic


def test_supplemental_documents_contain_no_personal_paths_or_secrets():
    for p in (ROOT / "docs").glob("*.md"):
        text = p.read_text("utf-8")
        for kind in ("personal_path", "credential"):
            assert not audit.TEXT_PATTERNS[kind].search(text), (p.name, kind)


# ------------------------------------------------------------------ packaging
def test_project_metadata_is_1_0_0_and_consistent():
    import tomllib

    import healthcare_cost

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert meta["version"] == "1.0.0" == healthcare_cost.__version__
    assert meta["name"] == "healthcare-cost-prediction"
    assert meta["license"] == "MIT"
    assert meta["requires-python"] == ">=3.12"
    assert "Pre-Alpha" not in " ".join(meta["classifiers"])
    assert "Phase 1" not in meta["description"]
    assert "scripts" not in meta  # verifiers need a repository checkout, by design


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Build an sdist and a wheel from a private copy of the packaging inputs."""
    src = tmp_path_factory.mktemp("pkg")
    shutil.copytree(
        ROOT / "src",
        src / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
    )
    for name in (
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "MANIFEST.in",
        *_COPY_FILES,
    ):
        shutil.copy(ROOT / name, src / name)
    out = src / "dist"
    out.mkdir()
    code = (
        "import setuptools.build_meta as b;"
        f"b.build_sdist({str(out)!r});b.build_wheel({str(out)!r})"
    )
    subprocess.run(
        [sys.executable, "-c", code], cwd=src, check=True, capture_output=True
    )
    return next(out.glob("*.tar.gz")), next(out.glob("*.whl"))


def test_wheel_contains_only_package_code_and_metadata(built):
    _, wheel = built
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        blob = b"".join(z.read(n) for n in names)
    assert names
    for n in names:
        assert n.startswith(
            ("healthcare_cost/", "healthcare_cost_prediction-1.0.0.dist-info/")
        ), n
        assert n.endswith((".py", ".txt", "LICENSE", "METADATA", "WHEEL", "RECORD")), n
    assert not re.search(rb"/Users/[A-Za-z]|/home/[a-z]", blob)
    assert b"BEGIN PRIVATE KEY" not in blob


def test_sdist_contains_no_data_reports_or_tests(built):
    import tarfile

    sdist, _ = built
    with tarfile.open(sdist) as t:
        names = [m.name.split("/", 1)[1] for m in t.getmembers() if "/" in m.name]
        blob = b"".join(
            t.extractfile(m).read()
            for m in t.getmembers()
            if m.isfile()  # type: ignore[union-attr]
        )
    top = {n.split("/")[0] for n in names}
    assert top <= {
        "LICENSE",
        "MANIFEST.in",
        "PKG-INFO",
        "README.md",
        "pyproject.toml",
        "requirements.lock",
        "requirements-phase3.lock",
        "requirements-phase4.lock",
        "setup.cfg",
        "src",
    }, top
    assert not any(n.endswith(audit.FORBIDDEN_SUFFIXES) for n in names)
    assert not re.search(rb"/Users/[A-Za-z]", blob)
    assert b"BEGIN PRIVATE KEY" not in blob


def test_locks_are_hash_pinned_and_unchanged_from_the_manifest():
    rec = _read_json(acceptance.MANIFEST_PATH)
    for name in acceptance.LOCK_FILES:
        assert (
            acceptance.sha256_file(ROOT / name)
            == rec["lock_files"][name]["file_sha256"]
        )
        assert "--hash=sha256:" in (ROOT / name).read_text("utf-8")


def test_ci_workflow_is_pinned_and_data_free():
    text = (ROOT / ".github/workflows/ci.yml").read_text("utf-8")
    assert "runs-on: ubuntu-24.04" in text
    assert "-latest" not in " ".join(re.findall(r"runs-on:.*", text))
    assert 'python-version: "3.12.6"' in text
    assert "fetch-depth: 0" in text
    assert "--require-hashes -r requirements-phase4.lock" in text
    for use in re.findall(r"uses:\s*(\S+)", text):
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), use
    assert "permissions:\n  contents: read" in text
    low = text.lower()
    for banned in ("h257", "h244", "meps.ahrq.gov", "artifacts/", "data/raw"):
        assert banned not in low


# ------------------------------------------- clean-checkout test policy (conftest)
def _conftest():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "p8a_conftest", ROOT / "tests/conftest.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def test_every_local_artifact_test_exists():
    import ast

    for nodeid in _conftest().NEEDS_LOCAL_ARTIFACTS:
        rel, name = nodeid.split("::")
        tree = ast.parse((ROOT / rel).read_text("utf-8"))
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        assert name in names, nodeid
    assert len(set(_conftest().NEEDS_LOCAL_ARTIFACTS)) == 16


class _Item:
    def __init__(self, nodeid: str) -> None:
        self.nodeid = nodeid
        self.markers: list = []

    def add_marker(self, marker) -> None:
        self.markers.append(marker)


def test_only_the_listed_tests_are_skipped_without_local_artifacts(monkeypatch):
    mod = _conftest()
    listed = _Item(mod.NEEDS_LOCAL_ARTIFACTS[0])
    other = _Item("tests/test_phase8a_publication.py::test_cell_id_convention")
    monkeypatch.setattr(mod, "local_artifacts_present", lambda: False)
    mod.pytest_collection_modifyitems(None, [listed, other])
    assert len(listed.markers) == 1
    assert "git-ignored local artifacts" in listed.markers[0].kwargs["reason"]
    assert other.markers == []


def test_nothing_is_skipped_when_the_local_artifacts_exist(monkeypatch):
    mod = _conftest()
    item = _Item(mod.NEEDS_LOCAL_ARTIFACTS[0])
    monkeypatch.setattr(mod, "local_artifacts_present", lambda: True)
    mod.pytest_collection_modifyitems(None, [item])
    assert item.markers == []
