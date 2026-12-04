"""Shared fixtures and helpers for the Phase 4A tests (synthetic data only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from healthcare_cost.modeling import spec
from healthcare_cost.modeling.synthetic import make_synthetic_model_data

ROOT = Path(__file__).resolve().parents[1]


def load_registry() -> dict[str, Any]:
    return json.loads((ROOT / "configs/variable_registry.json").read_text())  # type: ignore[no-any-return]


def small_data(n_per_panel: tuple[int, int] = (260, 300), seed: int = 11):  # type: ignore[no-untyped-def]
    return make_synthetic_model_data(
        load_registry(), n_per_panel=n_per_panel, seed=seed
    )


def shrink_grids(
    monkeypatch: pytest.MonkeyPatch, keep: int = 2, trees: int = 10
) -> None:
    """Make end-to-end tests fast by keeping the first ``keep`` configurations.

    Only the tests do this; the protocol grids in ``spec`` are untouched on disk.
    """
    small = {
        fam: grid[:keep] if len(grid) > 1 else grid for fam, grid in spec.GRIDS.items()
    }
    monkeypatch.setattr(spec, "GRIDS", small)
    monkeypatch.setitem(spec.FIXED_PARAMETERS["rf"], "n_estimators", trees)
