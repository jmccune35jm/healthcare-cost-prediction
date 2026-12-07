"""Synthetic execution fixtures: a full executor context over synthetic data only.

Used by the synthetic end-to-end validation and by the tests.  The synthetic target is the
development source key ``HC-244`` with synthetic records zipped in a temporary archive; the
guard refuses the real holdout for any authorization not read from the active file.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from healthcare_cost.data.ingest import Record
from healthcare_cost.final_holdout import executor, fit, guard, spec, synthetic
from healthcare_cost.modeling import runner

ZERO_DIGEST = "0" * 64
MEMBER = "synthetic_holdout.dat"


@dataclass
class Fixture:
    world: synthetic.SyntheticWorld
    columns_by_policy: dict[str, tuple[str, ...]]
    manifest: dict[str, Any]
    zero_preds: fit.FinalPredictions


def policy_columns(registry: Mapping[str, Any]) -> dict[str, tuple[str, ...]]:
    return {
        p: tuple(runner.policy_columns(registry, p)) for p in spec.FEATURE_POLICY_COUNTS
    }


def make_fixture(world: synthetic.SyntheticWorld) -> Fixture:
    cols = policy_columns(world.registry)
    empty = pd.DataFrame({c: np.zeros(0) for c in world.dev.features.columns})
    emptyc = pd.DataFrame(
        {c: np.zeros(0, dtype=np.int64) for c in world.dev.features.columns}
    )
    comb, n = fit.build_combined(
        world.dev,
        empty,
        emptyc,
        household=[],
        psu_cell=[],
        weight=np.zeros(0),
        y_prev=np.zeros(0),
        label=synthetic.SYN_SOURCE,
    )
    preds = fit.fit_and_predict(comb, n, cols)
    manifest = {"fitted_procedures": fit.fit_records(preds)}
    return Fixture(world, cols, manifest, preds)


def write_archive(path: Path, records: list[Record]) -> guard.Target:
    body = ("\n".join(r._text for r in records) + "\n").encode("ascii")
    info = zipfile.ZipInfo(MEMBER, date_time=(2026, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(info, body)
    return guard.Target(
        source_id=synthetic.SYN_SOURCE,
        archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        archive_size_bytes=path.stat().st_size,
        member=MEMBER,
        member_size_bytes=len(body),
        member_crc32=f"{zlib.crc32(body) & 0xFFFFFFFF:08x}",
        panel=synthetic.SYN_PANEL,
        years=synthetic.SYN_YEARS,
    )


def synthetic_authorization(
    target: guard.Target, *, protocol_digest: str = "p" * 64
) -> guard.VerifiedAuthorization:
    """A *synthetic* verified authorization (never from file; refused for HC-257)."""
    doc = guard.build_template(
        protocol_digest=protocol_digest, executor_digest="e" * 64
    )
    doc.pop("integrity")
    doc.update(
        document="phase7_authorization",
        active=True,
        opens_holdout=True,
        source_id=target.source_id,
        archive_sha256=target.archive_sha256,
        archive_size_bytes=target.archive_size_bytes,
        authorized_member=target.member,
        authorized_member_crc32=target.member_crc32,
    )
    doc["authorized_executor"] = {
        **doc["authorized_executor"],
        "operator_identity": "synthetic test operator",
    }
    doc["required_human_approval"] = {
        **doc["required_human_approval"],
        "approved_by": "synthetic",
        "approved_on": "synthetic",
        "statement": "synthetic validation only",
    }
    doc["integrity"] = {"authorization_digest_sha256": guard.authorization_digest(doc)}
    return guard.VerifiedAuthorization(doc, target, guard._TOKEN, False)


def make_context(
    fx: Fixture,
    workdir: Path,
    *,
    hold_records: list[Record] | None = None,
    n_replicates: int = 200,
    draws: int = 60,
    structural: Mapping[str, Any] | None = None,
    manifest: Mapping[str, Any] | None = None,
    dev_digest: str | None = None,
) -> executor.ExecutionContext:
    workdir.mkdir(parents=True, exist_ok=True)
    recs = hold_records if hold_records is not None else fx.world.hold_records
    archive = workdir / "synthetic_archive.zip"
    target = write_archive(archive, recs)
    auth = synthetic_authorization(target)
    w = fx.world
    return executor.ExecutionContext(
        root=workdir,
        run_dir=workdir / "run",
        auth=auth,
        protocol_digest=auth.document["protocol_digest_sha256"],
        executor_digest="e" * 64,
        manifest_digest="m" * 64,
        archive_path=archive,
        extract=executor.standard_extract(workdir / "extracted"),
        open_records=executor.standard_open(w.schema),
        dev=w.dev,
        dev_digest=dev_digest or w.dev.digest(),
        registry=w.registry,
        prices=w.prices,
        schema=w.schema,
        reserved=w.reserved,
        columns_by_policy=fx.columns_by_policy,
        manifest=manifest or fx.manifest,
        n_replicates=n_replicates,
        draws=draws,
        allowed_source_keys=(synthetic.SYN_SOURCE,),
        structural=structural or {},
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))
