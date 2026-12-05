"""Checkpointed execution of scenario units and assembly of their predictions.

``execute_scenario`` walks the units of one scenario in a fixed order (outer fold, then
family in roster order), skipping units whose checkpoint verifies and recomputing the
rest.  A wall-clock ``deadline`` is checked *between* units: on timeout the function
returns with ``timed_out = True`` and every completed unit remains a valid checkpoint,
so re-running with the same context resumes exactly where it stopped.  A checkpoint
from a different context raises :class:`StaleArtifactError` (never silently reused).

Nothing here chooses grids, folds or families from results: rosters come from
``spec.SCENARIO_FAMILIES`` and the folds from ``cv``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from healthcare_cost.data.registry import feature_set
from healthcare_cost.modeling import assemble, cv, spec
from healthcare_cost.modeling.artifacts import ArtifactStore
from healthcare_cost.modeling.data import ModelData


class RunnerError(ValueError):
    """A run could not be assembled."""


@dataclass
class ExecutionReport:
    scenario: str
    completed: list[str] = field(default_factory=list)
    resumed: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    timed_out: bool = False
    seconds: float = 0.0


def policy_columns(registry: Mapping[str, Any], policy: str) -> tuple[str, ...]:
    """Feature columns of a policy (registry order); the audit policy is refused."""
    if policy not in spec.FEATURE_POLICIES:
        raise RunnerError(f"unknown or non-feature policy {policy!r}")
    return tuple(feature_set(registry, policy))


def feature_policy_digest(columns: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(columns)).encode("ascii")).hexdigest()


def make_context(
    *,
    scenario: str,
    scheme: str,
    columns: Sequence[str],
    data: ModelData,
    protocol_digest: str,
    spec_digest: str,
    amendment_digest: str,
    code_digest: str,
    lock_sha256: str,
    nominal: bool = False,
    families: Sequence[str] = (),
) -> dict[str, Any]:
    """Everything a checkpoint must agree with to be reusable."""
    return {
        "scenario": scenario,
        "fold_scheme": scheme,
        "protocol_digest": protocol_digest,
        "spec_digest": spec_digest,
        "amendment_digest": amendment_digest,
        "dataset_digest": data.digest(),
        "feature_policy_digest": feature_policy_digest(columns),
        "fold_digest": cv.fold_digest(data, scheme),
        "code_digest": code_digest,
        "lock_sha256": lock_sha256,
        "nominal": nominal,
        "families": list(families),
        "seeds": {
            "outer": spec.OUTER_FOLD_SEED,
            "inner_base": spec.INNER_FOLD_SEED_BASE,
            "model": spec.MODEL_SEED,
            "temporal_inner": spec.TEMPORAL_INNER_FOLD_SEED,
        },
        "grids": {f: [c.id for c in spec.GRIDS[f]] for f in sorted(spec.GRIDS)},
    }


def unit_order(
    data: ModelData, scheme: str, families: Sequence[str]
) -> list[tuple[int, str]]:
    return [(s.outer, f) for s in cv.outer_splits(data, scheme) for f in families]


def execute_scenario(
    data: ModelData,
    *,
    scenario: str,
    columns: tuple[str, ...],
    scheme: str,
    families: Sequence[str],
    store: ArtifactStore,
    deadline: float | None = None,
    n_jobs: int = spec.MAX_WORKERS,
    log: Callable[[str], None] | None = None,
) -> ExecutionReport:
    """Run (or resume) every unit of a scenario; see the module docstring."""
    report = ExecutionReport(scenario)
    start = time.monotonic()
    cache = cv.PrepCache()
    units = unit_order(data, scheme, families)
    for idx, (outer, family) in enumerate(units):
        key = store.unit_key(scenario, outer, family)
        if store.has_receipt(outer, family):
            store.verify_unit(outer, family)  # raises StaleArtifactError on mismatch
            report.resumed.append(key)
            continue
        if deadline is not None and time.monotonic() >= deadline:
            report.timed_out = True
            report.pending = [
                store.unit_key(scenario, o, f)
                for o, f in units[idx:]
                if not store.has_receipt(o, f)
            ]
            break
        result = cv.run_unit(
            data,
            scenario=scenario,
            columns=columns,
            scheme=scheme,
            outer=outer,
            family=family,
            cache=cache,
            n_jobs=n_jobs,
        )
        store.write_unit(result)
        report.completed.append(key)
        if log:
            log(
                f"{key}: {'FAILED ' + result.failure_reason if result.failed else result.selected} "
                f"({result.seconds:.1f}s)"
            )
    report.seconds = time.monotonic() - start
    return report


def load_units(
    store: ArtifactStore, data: ModelData, scheme: str, families: Sequence[str]
) -> dict[str, dict[int, cv.UnitResult]]:
    """Verified checkpoints of a scenario, by family and outer fold."""
    out: dict[str, dict[int, cv.UnitResult]] = {f: {} for f in families}
    for outer, family in unit_order(data, scheme, families):
        if not store.has_receipt(outer, family):
            raise RunnerError(
                f"missing checkpoint {store.unit_key(store.scenario, outer, family)}"
            )
        out[family][outer] = store.load_unit(outer, family)
    return out


@dataclass
class ScenarioPredictions:
    """All prediction sets of one scenario (families, benchmarks, procedures)."""

    scenario: str
    splits: list[cv.OuterSplit]
    families: dict[str, assemble.PredictionSet]
    benchmarks: dict[str, assemble.PredictionSet]
    procedures: dict[str, assemble.PredictionSet]
    expected_rows: np.ndarray
    unit_summaries: list[dict[str, Any]]
    roster_excluding: tuple[str, ...] = ()


def assemble_scenario(
    data: ModelData,
    *,
    scenario: str,
    scheme: str,
    units: Mapping[str, Mapping[int, cv.UnitResult]],
    roster_excluding: Sequence[str] = (),
) -> ScenarioPredictions:
    """Predictions of every family, benchmark and selection procedure of a scenario.

    ``roster_excluding`` removes families from the *procedure* rosters only (used to
    form the matched restricted-roster primary result from stored primary units, at no
    refit cost); standalone family results are unaffected and every restricted
    procedure carries ``restricted_roster_excluding`` so it can never be mistaken for
    a full-roster result.
    """
    splits = cv.outer_splits(data, scheme)
    expected = np.zeros(data.n, dtype=bool)
    for s in splits:
        expected[s.evaluation] = True
    fam_sets: dict[str, assemble.PredictionSet] = {
        f: assemble.family_prediction_set(f, u, splits, data.n)
        for f, u in units.items()
    }
    excluded = tuple(roster_excluding)
    procs: dict[str, assemble.PredictionSet] = {}
    for name, roster in spec.PROCEDURES.items():
        # sensitivity scenarios run a prespecified, cost-based sub-roster; the roster
        # actually used is recorded on every procedure set (never chosen from results)
        usable = tuple(f for f in roster if f in units and f not in excluded)
        if not usable:
            continue
        ps = assemble.procedure_set(name, usable, fam_sets, splits, data.n)
        ps.restricted_roster_excluding = excluded
        procs[name] = ps
    return ScenarioPredictions(
        scenario=scenario,
        splits=splits,
        families=fam_sets,
        benchmarks=assemble.benchmark_sets(data, splits),
        procedures=procs,
        expected_rows=expected,
        unit_summaries=[u.summary() for fam in units.values() for u in fam.values()],
        roster_excluding=excluded,
    )
