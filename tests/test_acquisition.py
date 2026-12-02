"""Acquisition integrity tests using synthetic fixtures only (no network, no data)."""

from __future__ import annotations

import hashlib
import io
import json
import stat
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest

from healthcare_cost.data import acquisition as acq
from healthcare_cost.data.access import AccessPolicy, PanelAccessGrant

GOOD_URL = "https://meps.ahrq.gov/mepsweb/data_files/pufs/h999/h999dat.zip"
PAYLOAD = b"synthetic-bytes-not-survey-data\n" * 10


def _grant() -> PanelAccessGrant:
    policy = AccessPolicy({"SYN": "development"}, authorized=["SYN"])
    return policy.grant("SYN", "extract")


def _extract(archive: Path, out: Path, **kwargs: Any) -> tuple[Path, ...]:
    return acq.safe_extract(archive, out, grant=_grant(), **kwargs)


def _opener(payload: bytes = PAYLOAD, calls: list[str] | None = None):
    def open_url(url: str, **_policy: Any) -> io.BytesIO:
        if calls is not None:
            calls.append(url)
        return io.BytesIO(payload)

    return open_url


def _no_network(url: str):  # pragma: no cover - must never run
    raise AssertionError(f"unexpected network access: {url}")


# --------------------------------------------------------------- source policy
@pytest.mark.parametrize(
    "url",
    [
        GOOD_URL,
        "https://meps.ahrq.gov/data_files/pufs/h244/h244dat.zip",
        "https://MEPS.AHRQ.GOV/mepsweb/data_stats/download_data/pufs/h244/h244su.txt",
        "https://meps.ahrq.gov:443/mepsweb/data_files/pufs/h244/h244dat.zip",
    ],
)
def test_official_urls_accepted(url: str) -> None:
    assert acq.validate_official_url(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://meps.ahrq.gov/mepsweb/data_files/pufs/h244/h244dat.zip",
        "ftp://meps.ahrq.gov/mepsweb/data_files/pufs/h244/h244dat.zip",
        "https://evil.example/mepsweb/data_files/pufs/h244/h244dat.zip",
        "https://meps.ahrq.gov.evil.example/mepsweb/data_files/pufs/h244/x.zip",
        "https://meps.ahrq.gov@evil.example/mepsweb/data_files/pufs/h244/x.zip",
        "https://user:pw@meps.ahrq.gov/mepsweb/data_files/pufs/h244/x.zip",
        "https://meps.ahrq.gov:8443/mepsweb/data_files/pufs/h244/x.zip",
        "https://meps.ahrq.gov:bad/mepsweb/data_files/pufs/h244/x.zip",
        "https://meps.ahrq.gov/other/path/x.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/../../secret.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs//x.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h244/x.zip?a=1",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h244/x.zip#frag",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/%2e%2e/x.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h244\\x.zip",
        " https://meps.ahrq.gov/mepsweb/data_files/pufs/h244/x.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h2 44/x.zip",
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h244/\u00e9.zip",
        "https://meps.ahrq.gov",
        "",
    ],
)
def test_untrusted_urls_rejected(url: str) -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_official_url(url)


def test_non_string_url_rejected() -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_official_url(None)  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["h244dat.zip", "a.b-c_d.txt", "X"])
def test_safe_filenames(name: str) -> None:
    assert acq.validate_filename(name) == name


@pytest.mark.parametrize(
    "name", ["", ".hidden", "../x", "a/b", "a\\b", "x" * 200, "a b", "..", None]
)
def test_unsafe_filenames(name: object) -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_filename(name)  # type: ignore[arg-type]


def test_redirect_guard_rejects_offsite_target() -> None:
    guard = acq._OfficialRedirectGuard()
    req = urllib.request.Request(GOOD_URL)
    with pytest.raises(urllib.error.URLError):
        guard.redirect_request(
            req, io.BytesIO(), 302, "Found", {}, "https://evil.example/x"
        )


def test_redirect_guard_allows_official_target() -> None:
    guard = acq._OfficialRedirectGuard()
    req = urllib.request.Request(GOOD_URL)
    new = guard.redirect_request(
        req,
        io.BytesIO(),
        302,
        "Found",
        {},
        "https://meps.ahrq.gov/mepsweb/data_files/pufs/h999/other.zip",
    )
    assert new is not None


def test_default_opener_validates_before_network() -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.default_opener("https://evil.example/mepsweb/data_files/pufs/x.zip")


# ------------------------------------------------------------------- hashing
def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    data = bytes(range(256)) * 5000
    target.write_bytes(data)
    digest, size = acq.sha256_file(target)
    assert digest == hashlib.sha256(data).hexdigest()
    assert size == len(data)


# ------------------------------------------------------------------- download
def test_acquire_downloads_and_hashes(tmp_path: Path) -> None:
    calls: list[str] = []
    record = acq.acquire_file(
        GOOD_URL, tmp_path, "h999dat.zip", opener=_opener(calls=calls)
    )
    assert calls == [GOOD_URL]
    assert record.status == "downloaded"
    assert record.size_bytes == len(PAYLOAD)
    assert record.sha256 == hashlib.sha256(PAYLOAD).hexdigest()
    assert record.checksum_pinned is False
    assert (tmp_path / "h999dat.zip").read_bytes() == PAYLOAD
    assert [p.name for p in tmp_path.iterdir()] == ["h999dat.zip"]


def test_acquire_is_idempotent_without_network(tmp_path: Path) -> None:
    first = acq.acquire_file(GOOD_URL, tmp_path, "h999dat.zip", opener=_opener())
    second = acq.acquire_file(
        GOOD_URL,
        tmp_path,
        "h999dat.zip",
        expected_sha256=first.sha256,
        expected_size_bytes=first.size_bytes,
        opener=_no_network,
    )
    assert second.status == "already_present"
    assert second.sha256 == first.sha256
    assert second.checksum_pinned is True


def test_pinned_checksum_enforced_on_download(tmp_path: Path) -> None:
    wrong = "0" * 64
    with pytest.raises(acq.IntegrityError):
        acq.acquire_file(
            GOOD_URL, tmp_path, "h999dat.zip", expected_sha256=wrong, opener=_opener()
        )
    assert list(tmp_path.iterdir()) == []  # no final file, no partial file


def test_pinned_size_enforced_on_download(tmp_path: Path) -> None:
    with pytest.raises(acq.IntegrityError):
        acq.acquire_file(
            GOOD_URL,
            tmp_path,
            "h999dat.zip",
            expected_size_bytes=len(PAYLOAD) + 1,
            opener=_opener(),
        )
    assert list(tmp_path.iterdir()) == []


def test_existing_file_contradicting_pin_is_never_replaced(tmp_path: Path) -> None:
    target = tmp_path / "h999dat.zip"
    target.write_bytes(b"tampered")
    with pytest.raises(acq.IntegrityError):
        acq.acquire_file(
            GOOD_URL,
            tmp_path,
            "h999dat.zip",
            expected_sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            opener=_no_network,
        )
    assert target.read_bytes() == b"tampered"


def test_existing_symlink_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real.bin"
    real.write_bytes(PAYLOAD)
    link = tmp_path / "h999dat.zip"
    link.symlink_to(real)
    with pytest.raises(acq.IntegrityError):
        acq.acquire_file(GOOD_URL, tmp_path, "h999dat.zip", opener=_no_network)


def test_size_cap_aborts_without_leaving_files(tmp_path: Path) -> None:
    with pytest.raises(acq.DownloadError):
        acq.acquire_file(
            GOOD_URL,
            tmp_path,
            "h999dat.zip",
            max_bytes=len(PAYLOAD) - 1,
            opener=_opener(),
        )
    assert list(tmp_path.iterdir()) == []


def test_empty_body_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(acq.DownloadError):
        acq.acquire_file(GOOD_URL, tmp_path, "h999dat.zip", opener=_opener(b""))
    assert list(tmp_path.iterdir()) == []


def test_network_failure_is_wrapped_and_leaves_no_file(tmp_path: Path) -> None:
    def failing(url: str):
        raise urllib.error.URLError("boom")

    with pytest.raises(acq.DownloadError):
        acq.acquire_file(GOOD_URL, tmp_path, "h999dat.zip", opener=failing)
    assert list(tmp_path.iterdir()) == []


def test_interrupted_stream_leaves_no_partial_file(tmp_path: Path) -> None:
    class Broken(io.BytesIO):
        def read(self, size: int = -1) -> bytes:
            if self.tell() > 0:
                raise OSError("connection reset")
            return super().read(8)

    with pytest.raises(acq.DownloadError):
        acq.acquire_file(
            GOOD_URL, tmp_path, "h999dat.zip", opener=lambda url: Broken(PAYLOAD)
        )
    assert list(tmp_path.iterdir()) == []


def test_acquire_rejects_bad_arguments(tmp_path: Path) -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.acquire_file("https://evil.example/x", tmp_path, "a.zip", opener=_opener())
    with pytest.raises(acq.UntrustedSourceError):
        acq.acquire_file(GOOD_URL, tmp_path, "../a.zip", opener=_opener())
    with pytest.raises(acq.UntrustedSourceError):
        acq.acquire_file(
            GOOD_URL, tmp_path, "a.zip", expected_sha256="XYZ", opener=_opener()
        )
    with pytest.raises(acq.UntrustedSourceError):
        acq.acquire_file(
            GOOD_URL, tmp_path, "a.zip", expected_size_bytes=0, opener=_opener()
        )
    with pytest.raises(ValueError, match="max_bytes"):
        acq.acquire_file(GOOD_URL, tmp_path, "a.zip", max_bytes=0, opener=_opener())
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------- archives
def _make_zip(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_list_members_reads_metadata_only(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"x.dat": b"abc" * 100, "docs/y.txt": b"hello"})
    members = acq.list_archive_members(archive)
    assert [m.name for m in members] == ["x.dat", "docs/y.txt"]
    assert members[0].size_bytes == 300
    assert len(members[0].crc32) == 8
    assert not members[0].is_directory


def test_list_members_rejects_non_zip(tmp_path: Path) -> None:
    bogus = tmp_path / "a.zip"
    bogus.write_bytes(b"not a zip")
    with pytest.raises(acq.ArchiveError):
        acq.list_archive_members(bogus)


def test_safe_extract_roundtrip_and_idempotence(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"x.dat": b"abc" * 100, "sub/y.txt": b"hello"})
    out = tmp_path / "out"
    first = _extract(archive, out)
    assert sorted(p.name for p in first) == ["x.dat", "y.txt"]
    assert (out / "x.dat").read_bytes() == b"abc" * 100
    mtime = (out / "x.dat").stat().st_mtime_ns
    again = _extract(archive, out)
    assert sorted(p.name for p in again) == ["x.dat", "y.txt"]
    assert (out / "x.dat").stat().st_mtime_ns == mtime
    assert not any(p.name.startswith(".partial-") for p in out.rglob("*"))


def test_safe_extract_refuses_to_overwrite_different_file(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"x.dat": b"abc"})
    out = tmp_path / "out"
    out.mkdir()
    (out / "x.dat").write_bytes(b"different")
    with pytest.raises(acq.IntegrityError):
        _extract(archive, out)
    assert (out / "x.dat").read_bytes() == b"different"


@pytest.mark.parametrize(
    "name",
    [
        "../evil.txt",
        "a/../../evil.txt",
        "/abs/evil.txt",
        "\\evil.txt",
        "C:/evil.txt",
        "a\\b.txt",
        "./x.txt",
    ],
)
def test_unsafe_member_names_rejected(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(zipfile.ZipInfo(name), b"x")
    out = tmp_path / "out"
    with pytest.raises(acq.ArchiveError):
        _extract(archive, out)
    assert not (tmp_path / "evil.txt").exists()
    assert not out.exists() or not any(out.rglob("*"))


def test_symlink_member_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    info = zipfile.ZipInfo("link")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(acq.ArchiveError, match="symlink"):
        _extract(archive, tmp_path / "out")


@pytest.mark.parametrize("second", ["a.txt", "A.TXT"])
def test_duplicate_members_rejected(tmp_path: Path, second: str) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("a.txt", b"1")
        if second == "a.txt":
            with pytest.warns(UserWarning, match="Duplicate name"):
                zf.writestr(second, b"2")
        else:
            zf.writestr(second, b"2")
    with pytest.raises(acq.ArchiveError, match="duplicate"):
        _extract(archive, tmp_path / "out")


def test_member_count_cap(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {f"f{i}.txt": b"x" for i in range(5)})
    with pytest.raises(acq.ArchiveError, match="more than"):
        _extract(archive, tmp_path / "out", max_members=4)


def test_total_size_cap(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"a.txt": b"x" * 100, "b.txt": b"y" * 100})
    with pytest.raises(acq.ArchiveError, match="cap"):
        _extract(archive, tmp_path / "out", max_total_bytes=150)
    assert not (tmp_path / "out" / "a.txt").exists()


def test_compression_ratio_guard(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"bomb.txt": b"\x00" * 1_000_000})
    with pytest.raises(acq.ArchiveError, match="compression ratio"):
        _extract(archive, tmp_path / "out", max_compression_ratio=50.0)


def test_corrupted_member_fails_crc_and_leaves_nothing(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("x.dat", b"A" * 64)
    raw = bytearray(archive.read_bytes())
    pos = raw.index(b"A" * 64)
    raw[pos + 10] = ord("B")  # flip one payload byte; central CRC now stale
    archive.write_bytes(bytes(raw))
    out = tmp_path / "out"
    with pytest.raises((acq.IntegrityError, acq.ArchiveError)):
        _extract(archive, out)
    assert not (out / "x.dat").exists()
    assert not any(p.name.startswith(".partial-") for p in out.rglob("*"))


def test_extract_through_symlinked_parent_is_blocked(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    _make_zip(archive, {"sub/x.txt": b"hi"})
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "sub").symlink_to(outside, target_is_directory=True)
    with pytest.raises(acq.ArchiveError, match="escapes"):
        _extract(archive, out)
    assert list(outside.iterdir()) == []


def test_invalid_zip_extract(tmp_path: Path) -> None:
    bogus = tmp_path / "a.zip"
    bogus.write_bytes(b"nope")
    with pytest.raises(acq.ArchiveError):
        _extract(bogus, tmp_path / "out")


# -------------------------------------------------------------- configuration
def _config(**overrides: object) -> dict:
    source = {
        "source_id": "HC-999",
        "download_authorized": True,
        "dest_subdir": "h999",
        "artifacts": [
            {
                "filename": "h999dat.zip",
                "url": GOOD_URL,
                "role": "data",
                "expected_sha256": None,
            }
        ],
    }
    source.update(overrides)  # type: ignore[arg-type]
    return {"schema_version": 1, "sources": [source]}


def test_valid_config_passes() -> None:
    acq.validate_sources_config(_config())


@pytest.mark.parametrize(
    "mutation",
    [
        {"download_authorized": "yes"},
        {"artifacts": []},
        {"dest_subdir": "../x"},
        {"source_id": ""},
        {
            "artifacts": [
                {"filename": "a.zip", "url": "https://evil.example/x", "role": "data"}
            ]
        },
        {
            "artifacts": [
                {"filename": "a.zip", "url": GOOD_URL, "role": "mystery"},
            ]
        },
        {
            "artifacts": [
                {"filename": "a.zip", "url": GOOD_URL, "role": "data"},
                {"filename": "a.zip", "url": GOOD_URL, "role": "data"},
            ]
        },
        {
            "artifacts": [
                {
                    "filename": "a.zip",
                    "url": GOOD_URL,
                    "role": "data",
                    "expected_sha256": "ABC",
                }
            ]
        },
    ],
)
def test_invalid_configs_rejected(mutation: dict) -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_sources_config(_config(**mutation))


def test_invalid_schema_and_duplicates_rejected() -> None:
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_sources_config({"schema_version": 2, "sources": []})
    with pytest.raises(acq.UntrustedSourceError):
        acq.validate_sources_config({"schema_version": 1, "sources": []})
    cfg = _config()
    cfg["sources"].append(dict(cfg["sources"][0]))
    with pytest.raises(acq.UntrustedSourceError, match="duplicate source_id"):
        acq.validate_sources_config(cfg)


# ------------------------------------------------------------- source runner
def _zip_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("h999.dat", "synthetic\r\n" * 5)
    return buffer.getvalue()


def test_acquire_sources_authorized_only_and_manifest(tmp_path: Path) -> None:
    cfg = _config()
    cfg["sources"].append(
        {"source_id": "HC-888", "download_authorized": False, "artifacts": []}
    )
    calls: list[str] = []
    manifest = acq.acquire_sources(
        cfg,
        tmp_path,
        opener=_opener(_zip_bytes(), calls),
        clock=lambda: "2026-01-01T00:00:00Z",
    )
    assert calls == [GOOD_URL]
    assert manifest["skipped_unauthorized"] == ["HC-888"]
    (entry,) = manifest["artifacts"]
    assert entry["status"] == "downloaded"
    assert entry["archive_members"][0]["name"] == "h999.dat"
    assert entry["retrieved_or_verified_at"] == "2026-01-01T00:00:00Z"
    assert (tmp_path / "h999" / "h999dat.zip").exists()
    # Nothing extracted automatically.
    assert not (tmp_path / "h999" / "h999.dat").exists()
    # Manifest is JSON-serializable and path-free.
    text = json.dumps(manifest)
    assert str(tmp_path) not in text


def test_acquire_sources_rerun_is_idempotent(tmp_path: Path) -> None:
    cfg = _config()
    acq.acquire_sources(cfg, tmp_path, opener=_opener(_zip_bytes()))
    again = acq.acquire_sources(cfg, tmp_path, opener=_no_network)
    assert again["artifacts"][0]["status"] == "already_present"


def test_naming_unauthorized_or_unknown_source_is_an_error(tmp_path: Path) -> None:
    cfg = _config()
    cfg["sources"].append(
        {"source_id": "HC-888", "download_authorized": False, "artifacts": []}
    )
    with pytest.raises(acq.UntrustedSourceError, match="not authorized"):
        acq.acquire_sources(cfg, tmp_path, only=["HC-888"], opener=_no_network)
    with pytest.raises(acq.UntrustedSourceError, match="unknown"):
        acq.acquire_sources(cfg, tmp_path, only=["HC-000"], opener=_no_network)


def test_unauthorized_source_with_artifacts_is_never_fetched(tmp_path: Path) -> None:
    cfg = _config(download_authorized=False)
    manifest = acq.acquire_sources(cfg, tmp_path, opener=_no_network)
    assert manifest["artifacts"] == []
    assert manifest["skipped_unauthorized"] == ["HC-999"]


def test_write_json_atomic_is_deterministic_and_clean(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    acq.write_json_atomic(target, {"b": 1, "a": [1, 2]})
    first = target.read_bytes()
    acq.write_json_atomic(target, {"a": [1, 2], "b": 1})
    assert target.read_bytes() == first
    assert first.endswith(b"\n")
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]


def test_write_json_atomic_failure_keeps_previous_content(tmp_path: Path) -> None:
    target = tmp_path / "m.json"
    acq.write_json_atomic(target, {"ok": True})
    with pytest.raises(TypeError):
        acq.write_json_atomic(target, {"bad": object()})
    assert json.loads(target.read_text()) == {"ok": True}
    assert [p.name for p in tmp_path.iterdir()] == ["m.json"]


# ------------------------------------------------------------------------ CLI
def test_cli_success_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(_config()))
    monkeypatch.setattr(acq, "default_opener", _opener(_zip_bytes()))
    manifest_path = tmp_path / "manifest.json"
    code = acq.main(
        [
            "--config",
            str(cfg_path),
            "--dest",
            str(tmp_path / "raw"),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 0
    assert json.loads(manifest_path.read_text())["artifacts"][0]["filename"] == (
        "h999dat.zip"
    )
    assert "downloaded" in capsys.readouterr().out

    cfg_path.write_text(json.dumps({"schema_version": 9}))
    code = acq.main(
        [
            "--config",
            str(cfg_path),
            "--dest",
            str(tmp_path / "raw"),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 1
    assert "acquisition failed" in capsys.readouterr().err
