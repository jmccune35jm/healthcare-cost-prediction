"""Verified, idempotent acquisition of official MEPS public-use artifacts.

Scope (Phase 2A).  This module fetches *files* and records *file-level*
provenance.  It never opens, parses, summarizes or scores person-level records,
and it does not import any numerical library.

Safety properties (each is covered by synthetic tests, no network required):

* **Official-source restriction.**  Only ``https`` URLs on an allow-listed host
  and path prefix are accepted, including every HTTP redirect target.
* **Authorization gate.**  A source in the configuration is processed only when
  it carries ``"download_authorized": true``.
* **Atomic writes.**  Bytes are streamed to a temporary file in the destination
  directory, hashed and size-checked, then moved into place with ``os.replace``.
  A failed or interrupted transfer never leaves a file at the final name.
* **Integrity.**  SHA-256 and byte size are recorded; pinned expectations are
  enforced.  A pre-existing file that contradicts a pin is an error, never
  silently replaced.
* **Idempotence.**  Re-running with the file already present re-verifies it and
  performs no network request.
* **Panel authorization (Phase 2B).**  Extraction of person-level files needs a
  :class:`~healthcare_cost.data.access.PanelAccessGrant`, which an
  :class:`~healthcare_cost.data.access.AccessPolicy` never issues for a sealed
  holdout source (default deny).  Metadata listing and hashing need no grant.
* **Safe archive handling.**  Archive members are listed from the central
  directory (metadata only).  Extraction, when requested, rejects absolute
  paths, ``..`` traversal, symlinks, special files, duplicate names, oversized
  or implausibly compressed members, and verifies the stored CRC-32.

No cryptographic authenticity beyond TLS to the official host is claimed: AHRQ
does not publish checksums in the documentation pages reviewed for Phase 2A, so
a recorded digest is a *trust-on-first-use* pin of what the official host served
on the retrieval date.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlsplit

from healthcare_cost.data.access import AccessPolicy, PanelAccessGrant

OFFICIAL_HOSTS: frozenset[str] = frozenset({"meps.ahrq.gov"})
OFFICIAL_PATH_PREFIXES: tuple[str, ...] = (
    "/mepsweb/data_files/pufs/",
    "/mepsweb/data_stats/download_data/pufs/",
    "/data_files/pufs/",
    "/data_stats/download_data/pufs/",
)
DEFAULT_MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_EXTRACT_BYTES = 4 * 1024 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_MEMBERS = 64
DEFAULT_MAX_COMPRESSION_RATIO = 500.0
SCHEMA_VERSION = 1
USER_AGENT = (
    "healthcare-cost-prediction-research/0.1 (official-source file acquisition)"
)

_FILENAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_CHUNK = 1024 * 1024

Opener = Callable[[str], IO[bytes]]


class AcquisitionError(Exception):
    """Base class for all acquisition failures."""


class UntrustedSourceError(AcquisitionError):
    """A URL, filename or configuration entry violates the source policy."""


class DownloadError(AcquisitionError):
    """A transfer failed (network error, empty or oversized body)."""


class IntegrityError(AcquisitionError):
    """A size, checksum or CRC expectation was not met."""


class ArchiveError(AcquisitionError):
    """An archive is malformed or unsafe to extract."""


# --------------------------------------------------------------------------- #
# Source policy
# --------------------------------------------------------------------------- #


def validate_official_url(
    url: str,
    *,
    hosts: frozenset[str] = OFFICIAL_HOSTS,
    path_prefixes: Sequence[str] = OFFICIAL_PATH_PREFIXES,
) -> str:
    """Return ``url`` if it is an allow-listed official HTTPS URL, else raise."""
    if not isinstance(url, str) or not url or url != url.strip():
        raise UntrustedSourceError("URL must be a non-empty string without padding")
    if any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in url):
        raise UntrustedSourceError("URL contains whitespace or non-ASCII characters")
    parts = urlsplit(url)
    if parts.scheme != "https":
        raise UntrustedSourceError("only https URLs are permitted")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise UntrustedSourceError("URL must not embed credentials")
    try:
        port = parts.port
    except ValueError as exc:
        raise UntrustedSourceError("URL has an invalid port") from exc
    if port not in (None, 443):
        raise UntrustedSourceError("non-default ports are not permitted")
    if (parts.hostname or "") not in hosts:
        raise UntrustedSourceError("host is not on the official-source allow-list")
    if parts.query or parts.fragment:
        raise UntrustedSourceError("query strings and fragments are not permitted")
    path = parts.path
    if "%" in path or "\\" in path:
        raise UntrustedSourceError("encoded or backslash path characters are rejected")
    segments = path.split("/")[1:]
    if not segments or any(seg in ("", ".", "..") for seg in segments):
        raise UntrustedSourceError("path contains empty or relative segments")
    if not any(path.startswith(prefix) for prefix in path_prefixes):
        raise UntrustedSourceError("path is outside the official data directories")
    return url


def validate_filename(name: str) -> str:
    """Return ``name`` if it is a single safe path component, else raise."""
    if not isinstance(name, str) or _FILENAME_RE.fullmatch(name) is None:
        raise UntrustedSourceError(f"unsafe filename: {name!r}")
    return name


def _validate_sha256(value: object, what: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise UntrustedSourceError(f"{what} must be 64 lowercase hex characters")
    return value


# --------------------------------------------------------------------------- #
# Hashing and atomic JSON
# --------------------------------------------------------------------------- #


def sha256_file(path: Path) -> tuple[str, int]:
    """Stream ``path`` through SHA-256; return ``(hexdigest, size_bytes)``."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _fsync_directory(directory: Path) -> None:
    # Best effort: directory fsync is unsupported on some platforms.
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` as deterministic JSON via temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


class _OfficialRedirectGuard(urllib.request.HTTPRedirectHandler):
    """Re-apply the source policy to every redirect target."""

    def __init__(
        self,
        hosts: frozenset[str] = OFFICIAL_HOSTS,
        path_prefixes: Sequence[str] = OFFICIAL_PATH_PREFIXES,
    ) -> None:
        super().__init__()
        self._hosts = hosts
        self._path_prefixes = tuple(path_prefixes)

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        try:
            validate_official_url(
                newurl, hosts=self._hosts, path_prefixes=self._path_prefixes
            )
        except UntrustedSourceError as exc:
            raise urllib.error.URLError(f"redirect rejected: {exc}") from exc
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def default_opener(
    url: str,
    *,
    timeout: float = 60.0,
    hosts: frozenset[str] = OFFICIAL_HOSTS,
    path_prefixes: Sequence[str] = OFFICIAL_PATH_PREFIXES,
) -> IO[bytes]:
    """Open an official URL with redirect validation (network access)."""
    validate_official_url(url, hosts=hosts, path_prefixes=path_prefixes)
    director = urllib.request.build_opener(_OfficialRedirectGuard(hosts, path_prefixes))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return director.open(request, timeout=timeout)  # type: ignore[return-value]


@dataclass(frozen=True)
class FileRecord:
    """Outcome of acquiring one file."""

    filename: str
    url: str
    size_bytes: int
    sha256: str
    status: str  # "downloaded" | "already_present"
    checksum_pinned: bool


def acquire_file(
    url: str,
    dest_dir: Path,
    filename: str,
    *,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    opener: Opener | None = None,
    hosts: frozenset[str] = OFFICIAL_HOSTS,
    path_prefixes: Sequence[str] = OFFICIAL_PATH_PREFIXES,
) -> FileRecord:
    """Fetch ``url`` into ``dest_dir/filename`` with verification and atomicity.

    ``hosts``/``path_prefixes`` default to the MEPS allow-list; a caller fetching
    another official source (e.g. the BEA price index) must pass its own explicit
    allow-list, which is applied to the URL and to every redirect.
    """
    validate_official_url(url, hosts=hosts, path_prefixes=path_prefixes)
    validate_filename(filename)
    expected_sha256 = _validate_sha256(expected_sha256, "expected_sha256")
    if expected_size_bytes is not None and (
        isinstance(expected_size_bytes, bool)
        or not isinstance(expected_size_bytes, int)
        or expected_size_bytes <= 0
    ):
        raise UntrustedSourceError("expected_size_bytes must be a positive integer")
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    pinned = expected_sha256 is not None

    if target.is_symlink():
        raise IntegrityError(f"refusing to use a symlink at {filename}")
    if target.exists():
        digest, size = sha256_file(target)
        _check_expectations(
            filename, digest, size, expected_sha256, expected_size_bytes
        )
        return FileRecord(filename, url, size, digest, "already_present", pinned)

    open_url: Opener
    if opener is not None:
        open_url = opener
    else:

        def open_url(u: str) -> IO[bytes]:
            return default_opener(u, hosts=hosts, path_prefixes=path_prefixes)

    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, prefix=".partial-")
    tmp = Path(tmp_name)
    try:
        hasher = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, "wb") as out, contextlib.closing(open_url(url)) as src:
                while chunk := src.read(_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        raise DownloadError(f"{filename}: exceeds {max_bytes} byte cap")
                    hasher.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            raise DownloadError(f"{filename}: transfer failed: {exc}") from exc
        if size == 0:
            raise DownloadError(f"{filename}: empty response body")
        digest = hasher.hexdigest()
        _check_expectations(
            filename, digest, size, expected_sha256, expected_size_bytes
        )
        os.replace(tmp, target)
        _fsync_directory(dest_dir)
    finally:
        tmp.unlink(missing_ok=True)
    return FileRecord(filename, url, size, digest, "downloaded", pinned)


def _check_expectations(
    filename: str,
    digest: str,
    size: int,
    expected_sha256: str | None,
    expected_size_bytes: int | None,
) -> None:
    if expected_size_bytes is not None and size != expected_size_bytes:
        raise IntegrityError(
            f"{filename}: size {size} != expected {expected_size_bytes}"
        )
    if expected_sha256 is not None and digest != expected_sha256:
        raise IntegrityError(f"{filename}: SHA-256 does not match the pinned value")


# --------------------------------------------------------------------------- #
# Archives (metadata only unless extraction is explicitly requested)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ArchiveMember:
    """Central-directory metadata for one archive member (no content read)."""

    name: str
    size_bytes: int
    compressed_bytes: int
    crc32: str
    is_directory: bool

    def to_json(self) -> dict[str, Any]:
        return {
            "compressed_bytes": self.compressed_bytes,
            "crc32": self.crc32,
            "is_directory": self.is_directory,
            "name": self.name,
            "size_bytes": self.size_bytes,
        }


def check_member_name(name: str) -> None:
    """Raise :class:`ArchiveError` if ``name`` is not a safe relative path."""
    if not name or "\x00" in name or any(ord(ch) < 0x20 for ch in name):
        raise ArchiveError("empty name or control characters in member name")
    if name.startswith(("/", "\\")) or _DRIVE_RE.match(name) or "\\" in name:
        raise ArchiveError(f"absolute or backslash path in member name: {name!r}")
    if any(part in ("", "..", ".") for part in name.rstrip("/").split("/")):
        raise ArchiveError(f"relative or empty path segment in member name: {name!r}")


def _is_symlink_or_special(info: zipfile.ZipInfo) -> bool:
    mode = (info.external_attr >> 16) & 0xFFFF
    if mode == 0:
        return False
    kind = stat.S_IFMT(mode)
    return kind not in (0, stat.S_IFREG, stat.S_IFDIR)


def list_archive_members(zip_path: Path) -> tuple[ArchiveMember, ...]:
    """Return member metadata from the central directory; reads no member data."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            infos = archive.infolist()
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"{zip_path.name}: not a valid zip archive") from exc
    return tuple(
        ArchiveMember(
            name=info.filename,
            size_bytes=info.file_size,
            compressed_bytes=info.compress_size,
            crc32=f"{info.CRC:08x}",
            is_directory=info.is_dir(),
        )
        for info in infos
    )


def safe_extract(
    zip_path: Path,
    dest_dir: Path,
    *,
    grant: PanelAccessGrant,
    max_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS,
    max_total_bytes: int = DEFAULT_MAX_EXTRACT_BYTES,
    max_compression_ratio: float = DEFAULT_MAX_COMPRESSION_RATIO,
) -> tuple[Path, ...]:
    """Extract ``zip_path`` into ``dest_dir`` safely; return the file paths.

    Every member is validated before any byte is written.  Extraction streams
    through a temporary file, enforces the declared size (a lying header cannot
    inflate output), verifies the stored CRC-32 and moves the result into place
    atomically.  Existing identical files are left untouched (idempotent); an
    existing file with different content is an error.

    ``grant`` is mandatory (Phase 2B): extraction writes person-level files, so
    it needs a grant for the *extract* purpose issued by an
    :class:`~healthcare_cost.data.access.AccessPolicy`; no grant is ever issued
    for a sealed holdout source.  The grant's source must be the one that owns
    ``zip_path`` (checked by :func:`extract_authorized`).
    """
    if not isinstance(grant, PanelAccessGrant):
        raise TypeError("safe_extract requires a PanelAccessGrant")
    grant.require(grant.source_id, "extract")
    try:
        archive = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as exc:
        raise ArchiveError(f"{zip_path.name}: not a valid zip archive") from exc
    with archive:
        infos = archive.infolist()
        if len(infos) > max_members:
            raise ArchiveError(f"archive has more than {max_members} members")
        seen: set[str] = set()
        total = 0
        for info in infos:
            check_member_name(info.filename)
            if _is_symlink_or_special(info):
                raise ArchiveError(f"symlink or special file member: {info.filename!r}")
            folded = info.filename.rstrip("/").casefold()
            if folded in seen:
                raise ArchiveError(f"duplicate member name: {info.filename!r}")
            seen.add(folded)
            if info.is_dir():
                continue
            total += info.file_size
            if total > max_total_bytes:
                raise ArchiveError("declared extracted size exceeds the cap")
            if (
                info.compress_size > 0
                and info.file_size / info.compress_size > max_compression_ratio
            ):
                raise ArchiveError(f"implausible compression ratio: {info.filename!r}")

        dest_dir.mkdir(parents=True, exist_ok=True)
        root = dest_dir.resolve()
        extracted: list[Path] = []
        written = 0
        for info in infos:
            target = (root / info.filename).resolve()
            if root != target and root not in target.parents:
                raise ArchiveError(f"member escapes destination: {info.filename!r}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise ArchiveError(f"destination is a symlink: {info.filename!r}")
            if target.exists():
                if _crc32_of_file(target) != info.CRC or target.stat().st_size != (
                    info.file_size
                ):
                    raise IntegrityError(
                        f"existing file differs from archive member: {info.filename!r}"
                    )
                extracted.append(target)
                continue
            written += _extract_member(archive, info, target)
            if written > max_total_bytes:
                raise ArchiveError("extracted bytes exceed the cap")
            extracted.append(target)
    return tuple(extracted)


def _crc32_of_file(path: Path) -> int:
    crc = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            crc = zlib.crc32(chunk, crc)
    return crc & 0xFFFFFFFF


def _extract_member(
    archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path
) -> int:
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".partial-")
    tmp = Path(tmp_name)
    try:
        crc = 0
        size = 0
        with os.fdopen(fd, "wb") as out, archive.open(info) as src:
            while chunk := src.read(min(_CHUNK, info.file_size + 1 - size)):
                size += len(chunk)
                if size > info.file_size:
                    raise ArchiveError(
                        f"member exceeds declared size: {info.filename!r}"
                    )
                crc = zlib.crc32(chunk, crc)
                out.write(chunk)
                if size == info.file_size:
                    break
            out.flush()
            os.fsync(out.fileno())
        if size != info.file_size:
            raise IntegrityError(f"member shorter than declared: {info.filename!r}")
        if (crc & 0xFFFFFFFF) != info.CRC:
            raise IntegrityError(f"CRC-32 mismatch: {info.filename!r}")
        os.replace(tmp, target)
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ArchiveError(f"corrupt member {info.filename!r}: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return size


def extract_authorized(
    config: Mapping[str, Any],
    policy: AccessPolicy,
    source_id: str,
    raw_root: Path,
    dest_root: Path,
) -> tuple[Path, ...]:
    """Verify the pinned archive of ``source_id`` and extract it under a grant.

    Order of operations: (1) obtain a grant (default deny, never for a sealed
    holdout) **before touching the archive**; (2) verify the archive against its
    pinned SHA-256 and size, stopping on any mismatch; (3) extract safely into
    ``dest_root/<dest_subdir>``.  Returns the extracted paths.
    """
    grant = policy.grant(source_id, "extract")
    validate_sources_config(config)
    matches = [s for s in config["sources"] if s["source_id"] == source_id]
    if len(matches) != 1:
        raise UntrustedSourceError(f"unknown source id: {source_id}")
    source = matches[0]
    data = [a for a in source.get("artifacts", []) if a.get("role") == "data"]
    if len(data) != 1:
        raise UntrustedSourceError(f"{source_id}: expected exactly one data artifact")
    artifact = data[0]
    subdir = source["dest_subdir"]
    archive = raw_root / subdir / artifact["filename"]
    if not archive.is_file() or archive.is_symlink():
        raise IntegrityError(f"{source_id}: archive missing or not a regular file")
    digest, size = sha256_file(archive)
    _check_expectations(
        artifact["filename"],
        digest,
        size,
        artifact.get("expected_sha256"),
        artifact.get("expected_size_bytes"),
    )
    return safe_extract(archive, dest_root / subdir, grant=grant)


# --------------------------------------------------------------------------- #
# Configuration and manifest
# --------------------------------------------------------------------------- #

_SOURCE_ROLES = frozenset({"development", "holdout", "candidate_not_approved"})

_ARTIFACT_ROLES = frozenset(
    {"data", "programming_statements", "codebook", "documentation"}
)


def validate_sources_config(config: Mapping[str, Any]) -> None:
    """Validate the structure and policy of a data-sources configuration."""
    if config.get("schema_version") != SCHEMA_VERSION:
        raise UntrustedSourceError("unsupported or missing schema_version")
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise UntrustedSourceError("'sources' must be a non-empty list")
    seen_ids: set[str] = set()
    seen_dirs: set[str] = set()
    for source in sources:
        if not isinstance(source, Mapping):
            raise UntrustedSourceError("each source must be an object")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            raise UntrustedSourceError("source_id must be a non-empty string")
        if source_id in seen_ids:
            raise UntrustedSourceError(f"duplicate source_id: {source_id}")
        seen_ids.add(source_id)
        if "role" in source and source["role"] not in _SOURCE_ROLES:
            raise UntrustedSourceError(f"{source_id}: invalid role")
        if not isinstance(source.get("download_authorized"), bool):
            raise UntrustedSourceError(f"{source_id}: download_authorized must be bool")
        artifacts = source.get("artifacts", [])
        if not isinstance(artifacts, list):
            raise UntrustedSourceError(f"{source_id}: artifacts must be a list")
        if source["download_authorized"] and not artifacts:
            raise UntrustedSourceError(f"{source_id}: authorized without artifacts")
        if artifacts:
            subdir = validate_filename(str(source.get("dest_subdir", "")))
            if subdir in seen_dirs:
                raise UntrustedSourceError(f"{source_id}: duplicate dest_subdir")
            seen_dirs.add(subdir)
        names: set[str] = set()
        for artifact in artifacts:
            if not isinstance(artifact, Mapping):
                raise UntrustedSourceError(f"{source_id}: artifact must be an object")
            validate_official_url(artifact.get("url", ""))
            filename = validate_filename(artifact.get("filename", ""))
            if filename in names:
                raise UntrustedSourceError(f"{source_id}: duplicate filename")
            names.add(filename)
            if artifact.get("role") not in _ARTIFACT_ROLES:
                raise UntrustedSourceError(f"{source_id}/{filename}: invalid role")
            _validate_sha256(artifact.get("expected_sha256"), "expected_sha256")


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def acquire_sources(
    config: Mapping[str, Any],
    dest_root: Path,
    *,
    only: Sequence[str] | None = None,
    opener: Opener | None = None,
    clock: Callable[[], str] = _utc_now,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
) -> dict[str, Any]:
    """Acquire every authorized artifact; return a provenance manifest.

    Sources without ``download_authorized: true`` are skipped and listed under
    ``skipped_unauthorized``.  Naming a non-authorized source in ``only`` is an
    error rather than a silent skip.  Nothing is analyzed or extracted.
    """
    validate_sources_config(config)
    by_id = {s["source_id"]: s for s in config["sources"]}
    if only is not None:
        unknown = sorted(set(only) - set(by_id))
        if unknown:
            raise UntrustedSourceError(f"unknown source ids: {unknown}")
        refused = sorted(i for i in only if not by_id[i]["download_authorized"])
        if refused:
            raise UntrustedSourceError(
                f"sources not authorized for download: {refused}"
            )
    entries: list[dict[str, Any]] = []
    skipped: list[str] = []
    for source in config["sources"]:
        sid = source["source_id"]
        if not source["download_authorized"] or (only is not None and sid not in only):
            skipped.append(sid)
            continue
        dest_dir = dest_root / source["dest_subdir"]
        for artifact in source["artifacts"]:
            record = acquire_file(
                artifact["url"],
                dest_dir,
                artifact["filename"],
                expected_sha256=artifact.get("expected_sha256"),
                expected_size_bytes=artifact.get("expected_size_bytes"),
                max_bytes=max_bytes,
                opener=opener,
            )
            entry: dict[str, Any] = {
                "checksum_pinned": record.checksum_pinned,
                "filename": record.filename,
                "retrieved_or_verified_at": clock(),
                "role": artifact["role"],
                "sha256": record.sha256,
                "size_bytes": record.size_bytes,
                "source_id": sid,
                "status": record.status,
                "url": record.url,
            }
            if record.filename.endswith(".zip"):
                members = list_archive_members(dest_dir / record.filename)
                entry["archive_members"] = [m.to_json() for m in members]
            entries.append(entry)
    return {
        "artifacts": entries,
        "generated_at": clock(),
        "schema_version": SCHEMA_VERSION,
        "skipped_unauthorized": skipped,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: acquire authorized artifacts and write a manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", action="append", dest="only")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        manifest = acquire_sources(config, args.dest, only=args.only)
        write_json_atomic(args.manifest, manifest)
    except (AcquisitionError, OSError, json.JSONDecodeError) as exc:
        print(f"acquisition failed: {exc}", file=sys.stderr)
        return 1
    for entry in manifest["artifacts"]:
        print(f"{entry['status']:16s} {entry['filename']:18s} {entry['sha256'][:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
