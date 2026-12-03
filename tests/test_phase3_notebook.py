"""Phase 3: the notebook is valid, output-free, and runs against a synthetic report."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import nbformat
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import synthetic_panels as sp
from healthcare_cost.analysis import report, run

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_exploratory_analysis.ipynb"


def load() -> nbformat.NotebookNode:
    return nbformat.read(NOTEBOOK, as_version=4)


def test_notebook_is_valid_and_has_no_outputs_or_execution_counts() -> None:
    nb = load()
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) >= 8
    for cell in code:
        assert cell.outputs == []
        assert cell.execution_count is None
    assert len({c.id for c in nb.cells}) == len(nb.cells)


def test_notebook_is_a_thin_presentation_layer() -> None:
    source = "\n".join(c.source for c in load().cells if c.cell_type == "code")
    for forbidden in (
        "read_records",
        "load_development_panels",
        "build_panel_frame",
        "data/raw",
        "HC-257",
        "h257",
        "sklearn",
        "np.random",
        "fit(",
        ".zip",
        "read_csv",
    ):
        assert forbidden not in source, forbidden
    assert "exploratory_analysis.json" in source
    assert "healthcare_cost.analysis" in source


def test_notebook_has_no_absolute_personal_paths() -> None:
    assert "/Users/" not in NOTEBOOK.read_text()


def test_notebook_code_cells_run_against_a_synthetic_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    panels = sp.make_panels()
    built = report.build_report(
        panels, sp.load_registry(), {"sealed_holdout_opened": False}
    )
    run.write_outputs(tmp_path, built)
    monkeypatch.setenv("HEALTHCARE_COST_ROOT", str(tmp_path))
    namespace: dict[str, Any] = {"__name__": "__notebook_test__"}
    for cell in load().cells:
        if cell.cell_type == "code":
            exec(compile(cell.source, "<notebook-cell>", "exec"), namespace)
    assert namespace["report"]["provenance"]["sealed_holdout_opened"] is False
    assert namespace["GROUPS"][-1] == "pooled_observed_sample"
