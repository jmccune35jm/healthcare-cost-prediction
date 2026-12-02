"""Strict fixed-width ingestion of authorized MEPS panels (structure only).

What this module does
---------------------
* Builds a validated :class:`Schema` from the official SAS layout (contiguous,
  non-overlapping columns whose end equals the documented record length and whose
  count equals the documented variable count).
* Streams a decoded ASCII file one physical record at a time, classifying
  malformed lines (wrong length, non-ASCII bytes, stray carriage returns,
  unterminated final line) without ever echoing a line.
* Parses numeric fields with :class:`decimal.Decimal` (no binary floating point),
  keeping the **as-written** value so documented negative reserved codes are
  preserved verbatim, and exposes identifiers only as exact text.

What it never does
------------------
* It never opens a source without a ``PanelAccessGrant`` (see
  :mod:`healthcare_cost.data.access`) for that source and the ``parse`` purpose
  (default deny; no grant is issued for a sealed holdout).
* It never prints, logs or serializes a record: :class:`Record` has a redacted
  ``repr`` and no iteration or mapping interface.
* It computes no statistic of any substantive variable.

SAS ``w.d`` informat semantics: when a numeric field contains an explicit decimal
point the point wins; otherwise the last ``d`` digits are implied decimals.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Final

from healthcare_cost.data.access import PanelAccessGrant
from healthcare_cost.data.layout import LayoutField

_NUMERIC_RE: Final = re.compile(r"-?(?:\d+(?:\.\d*)?|\.\d+)")
_IDENT_RE: Final = re.compile(r"[0-9A-Za-z]+")

GENERAL_RESERVED_CODES: Final[tuple[int, ...]] = (-15, -9, -8, -7, -2, -1)


class IngestError(Exception):
    """Base class for ingestion failures."""


class SchemaError(IngestError):
    """The layout is inconsistent with itself or with the documentation."""


class RecordFormatError(IngestError):
    """A physical record is malformed (strict mode only)."""


class FieldParseError(IngestError):
    """A field does not parse as documented."""


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Schema:
    """Validated fixed-width layout."""

    fields: tuple[LayoutField, ...]
    record_length: int
    _index: Mapping[str, LayoutField] = field(repr=False, compare=False)
    _scan_plan: tuple[tuple[str, int, int, bool], ...] = field(
        default=(), repr=False, compare=False
    )

    @classmethod
    def from_layout(
        cls,
        layout: Mapping[str, LayoutField],
        *,
        documented_record_length: int | None = None,
        documented_variable_count: int | None = None,
    ) -> Schema:
        if not layout:
            raise SchemaError("empty layout")
        ordered = tuple(sorted(layout.values(), key=lambda f: f.start))
        position = 1
        for item in ordered:
            if item.width <= 0:
                raise SchemaError(f"{item.name}: non-positive width")
            if item.start != position:
                kind = "gap" if item.start > position else "overlap"
                raise SchemaError(f"{kind} before {item.name} at column {item.start}")
            if item.decimals < 0:
                raise SchemaError(f"{item.name}: negative decimals")
            position += item.width
        length = position - 1
        if documented_record_length is not None and length != documented_record_length:
            raise SchemaError(
                f"layout record length {length} != documented "
                f"{documented_record_length}"
            )
        if (
            documented_variable_count is not None
            and len(ordered) != documented_variable_count
        ):
            raise SchemaError(
                f"layout variable count {len(ordered)} != documented "
                f"{documented_variable_count}"
            )
        plan = tuple(
            (f.name, f.start - 1, f.start - 1 + f.width, f.is_character)
            for f in ordered
        )
        return cls(ordered, length, {f.name: f for f in ordered}, plan)

    def __getitem__(self, name: str) -> LayoutField:
        try:
            return self._index[name]
        except KeyError:
            raise SchemaError(f"unknown variable {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._index

    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


class Record:
    """One physical record.  Content is reachable only field by field.

    ``repr``/``str`` are redacted so that an accidental ``print(record)`` or a
    traceback cannot leak a person-level line.
    """

    __slots__ = ("_schema", "_text")

    def __init__(self, text: str, schema: Schema) -> None:
        self._text = text
        self._schema = schema

    def __repr__(self) -> str:
        return "<Record redacted>"

    __str__ = __repr__

    def raw(self, name: str) -> str:
        """Exact text of a field (including padding)."""
        spec = self._schema[name]
        return self._text[spec.start - 1 : spec.start - 1 + spec.width]

    def identifier(self, name: str) -> str:
        """Exact text of an identifier field; must be alphanumeric, no padding."""
        text = self.raw(name)
        if _IDENT_RE.fullmatch(text) is None:
            raise FieldParseError(f"{name}: not an exact alphanumeric identifier")
        return text

    def scan(self) -> list[str]:
        """Syntax-check every field; return ``"NAME:problem"`` strings (usually none).

        Numeric fields must be blank-free and match the documented numeric form;
        character fields must be printable ASCII.  Only names of failing fields are
        returned, never field content.
        """
        problems: list[str] = []
        text = self._text
        for name, a, b, is_char in self._schema._scan_plan:
            chunk = text[a:b]
            if is_char:
                if not chunk.isprintable():
                    problems.append(f"{name}:non_printable_character")
                continue
            stripped = chunk.strip(" ")
            if not stripped:
                problems.append(f"{name}:blank_numeric")
            elif _NUMERIC_RE.fullmatch(stripped) is None:
                problems.append(f"{name}:not_numeric")
        return problems

    def numeric(self, name: str) -> NumericValue:
        spec = self._schema[name]
        return parse_numeric(self.raw(name), spec.decimals, name=name)


@dataclass(frozen=True)
class NumericValue:
    """A parsed numeric field.

    ``value`` follows SAS ``w.d`` semantics; ``as_written`` is the number exactly
    as typed (used to recognize negative reserved codes such as ``-1``).
    """

    value: Decimal
    as_written: Decimal
    explicit_point: bool
    fractional_digits: int


def parse_numeric(text: str, decimals: int, *, name: str = "field") -> NumericValue:
    """Parse a fixed-width numeric field exactly (``Decimal``)."""
    stripped = text.strip(" ")
    if not stripped:
        raise FieldParseError(f"{name}: blank numeric field")
    if _NUMERIC_RE.fullmatch(stripped) is None:
        raise FieldParseError(f"{name}: not a documented numeric form")
    written = Decimal(stripped)
    explicit = "." in stripped
    digits = len(stripped.split(".", 1)[1]) if explicit else 0
    value = written if explicit or decimals == 0 else written.scaleb(-decimals)
    return NumericValue(value, written, explicit, digits)


def is_reserved(value: NumericValue, codes: tuple[int, ...]) -> bool:
    """True if the as-written number equals a documented reserved code."""
    return value.as_written in {Decimal(c) for c in codes}


# --------------------------------------------------------------------------- #
# Streaming reader
# --------------------------------------------------------------------------- #


@dataclass
class ParseStats:
    """Counts only; never record content."""

    records: int = 0
    crlf_terminated: int = 0
    lf_terminated: int = 0
    unterminated_final: int = 0
    wrong_length_short: int = 0
    wrong_length_long: int = 0
    non_ascii: int = 0
    stray_carriage_return: int = 0
    blank_lines: int = 0
    bytes_read: int = 0

    @property
    def malformed(self) -> int:
        return (
            self.wrong_length_short
            + self.wrong_length_long
            + self.non_ascii
            + self.stray_carriage_return
            + self.blank_lines
        )

    def to_json(self) -> dict[str, int]:
        data = {k: int(v) for k, v in vars(self).items()}
        data["malformed"] = self.malformed
        return data


class RecordStream:
    """Iterator of :class:`Record` with running :class:`ParseStats`."""

    def __init__(
        self, path: Path, schema: Schema, *, strict: bool, source_id: str
    ) -> None:
        self._path = path
        self._schema = schema
        self._strict = strict
        self._source_id = source_id
        self.stats = ParseStats()

    def __iter__(self) -> Iterator[Record]:
        stats = self.stats
        length = self._schema.record_length
        with self._path.open("rb") as handle:
            for raw in handle:
                stats.bytes_read += len(raw)
                if raw.endswith(b"\r\n"):
                    body, kind = raw[:-2], "crlf"
                elif raw.endswith(b"\n"):
                    body, kind = raw[:-1], "lf"
                else:
                    body, kind = raw, "none"
                problem: str | None = None
                if not body:
                    stats.blank_lines += 1
                    problem = "blank line"
                elif b"\r" in body:
                    stats.stray_carriage_return += 1
                    problem = "stray carriage return"
                else:
                    try:
                        text = body.decode("ascii")
                    except UnicodeDecodeError:
                        stats.non_ascii += 1
                        problem = "non-ASCII bytes"
                    else:
                        if len(text) < length:
                            stats.wrong_length_short += 1
                            problem = "short record"
                        elif len(text) > length:
                            stats.wrong_length_long += 1
                            problem = "long record"
                if kind == "crlf":
                    stats.crlf_terminated += 1
                elif kind == "lf":
                    stats.lf_terminated += 1
                else:
                    stats.unterminated_final += 1
                if problem is not None:
                    if self._strict:
                        raise RecordFormatError(
                            f"{self._source_id}: {problem} at physical line "
                            f"{stats.records + 1}"
                        )
                    stats.records += 1
                    continue
                stats.records += 1
                yield Record(text, self._schema)


def read_records(
    path: Path,
    schema: Schema,
    *,
    source_id: str,
    grant: PanelAccessGrant,
    strict: bool = True,
) -> RecordStream:
    """Open an extracted panel file for parsing; requires a ``parse`` grant."""
    if not isinstance(grant, PanelAccessGrant):
        raise TypeError("read_records requires a PanelAccessGrant")
    grant.require(source_id, "parse")
    if path.is_symlink() or not path.is_file():
        raise IngestError(f"{source_id}: not a regular file")
    return RecordStream(path, schema, strict=strict, source_id=source_id)
