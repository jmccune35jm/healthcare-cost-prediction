"""Parser for the official MEPS SAS programming statements (layout metadata).

The AHRQ ``h*su.txt`` files contain the ``INPUT`` (column position, width,
decimals, character flag) and ``LABEL`` statements that document a fixed-width
ASCII public-use file.  They describe the *file layout* only; this module never
touches the data file itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_INPUT_START_RE = re.compile(r"\s*INPUT\s+@1\b")
_INPUT_FIELD_RE = re.compile(
    r"\s*(?:INPUT\s+)?@(\d+)\s+([A-Za-z0-9_]+)\s+(\$?)(\d+)\.(\d+)"
)
_LABEL_START_RE = re.compile(r"\s*LABEL\b")
_LABEL_FIELD_RE = re.compile(r"\s*(?:LABEL\s+)?([A-Za-z0-9_]+)\s*='(.*)'\s*$")


@dataclass(frozen=True)
class LayoutField:
    """One documented column of a fixed-width file."""

    name: str
    start: int
    width: int
    decimals: int
    is_character: bool
    label: str


class LayoutParseError(ValueError):
    """The SAS statement text does not have the expected structure."""


def parse_sas_layout(text: str) -> dict[str, LayoutField]:
    """Parse ``INPUT`` and ``LABEL`` statements into ordered layout fields."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if _INPUT_START_RE.match(ln)), None)
    if start is None:
        raise LayoutParseError("no INPUT @1 statement found")
    raw: dict[str, tuple[int, int, int, bool]] = {}
    for line in lines[start:]:
        match = _INPUT_FIELD_RE.match(line)
        if match:
            col, name, dollar, width, decimals = match.groups()
            if name in raw:
                raise LayoutParseError(f"duplicate variable in INPUT: {name}")
            raw[name] = (int(col), int(width), int(decimals), bool(dollar))
        if ";" in line and raw:
            break
    if not raw:
        raise LayoutParseError("INPUT statement contained no fields")

    labels: dict[str, str] = {}
    label_start = next(
        (i for i, ln in enumerate(lines) if _LABEL_START_RE.match(ln)), None
    )
    if label_start is not None:
        for line in lines[label_start:]:
            match = _LABEL_FIELD_RE.match(line)
            if match:
                labels[match.group(1)] = match.group(2)
            if line.strip().endswith(";") and labels and "='" not in line:
                break

    return {
        name: LayoutField(name, col, width, decimals, is_char, labels.get(name, ""))
        for name, (col, width, decimals, is_char) in raw.items()
    }


RESERVED_CODE_SET = frozenset({-15, -9, -8, -7, -2, -1})
_FORMAT_ASSIGN_RE = re.compile(r"^\s{2,}([A-Za-z0-9_]+)\s+(\$?[A-Za-z0-9_]+)\.\s*$")
_VALUE_START_RE = re.compile(r"^VALUE\s+(\$?[A-Za-z0-9_]+)\s*$")
_RESERVED_CODE_RE = re.compile(r"^\s*(-\d+)\s*=")


def parse_reserved_codes(text: str) -> dict[str, tuple[int, ...]]:
    """Map variable name to the documented negative (reserved) codes.

    Uses the ``FORMAT`` assignments and ``VALUE`` blocks of the SAS statements.
    These are *documented value labels*; no data value is examined.
    """
    codes_by_format: dict[str, list[int]] = {}
    current: str | None = None
    for line in text.splitlines():
        start = _VALUE_START_RE.match(line.rstrip())
        if start:
            current = start.group(1)
            codes_by_format[current] = []
            continue
        if current is not None:
            if line.strip() == ";":
                current = None
                continue
            match = _RESERVED_CODE_RE.match(line)
            if match and int(match.group(1)) in RESERVED_CODE_SET:
                # Only the documented missing-data codes: a value-range label such
                # as ``-300 = '-$300 - -$300'`` is a legitimate negative amount.
                codes_by_format[current].append(int(match.group(1)))
    result: dict[str, tuple[int, ...]] = {}
    for line in text.splitlines():
        match = _FORMAT_ASSIGN_RE.match(line)
        if match and match.group(2) in codes_by_format:
            result[match.group(1)] = tuple(sorted(set(codes_by_format[match.group(2)])))
    return result


def record_length(fields: dict[str, LayoutField]) -> int:
    """Return the last occupied column implied by the layout."""
    return max(f.start + f.width - 1 for f in fields.values())
