"""BEA PCE-Health annual price index: retrieval, verification and conversion.

Series (verified against BEA's own series register, not assumed)
----------------------------------------------------------------
AHRQ's price-index guidance names "PCE-Health" and cites BEA NIPA Table 2.5.4
("Price Indexes for Personal Consumption Expenditures by Function"), line 37
"Health".  BEA's series register maps that table line to series code ``DHLTRG``
(Fisher price index, 2017 = 100).  The retrieval step re-checks this mapping from
``SeriesRegister.txt`` on every run and refuses to continue if it changed.

This module never substitutes another series: if a required annual observation is
absent, :func:`extract_annual_series` raises.  Conversion uses the documented
formula ``factor_t = I_base / I_t`` with each *monetary* variable's own reference
year; counts, probabilities and other nonmonetary features are never adjusted
(:func:`convert_monetary_variable` refuses them).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Final

from healthcare_cost.data.acquisition import (
    AcquisitionError,
    UntrustedSourceError,
    acquire_file,
    validate_official_url,
    write_json_atomic,
)

BEA_HOSTS: Final = frozenset({"apps.bea.gov"})
BEA_PATH_PREFIXES: Final = ("/national/Release/TXT/",)
NIPA_ANNUAL_URL: Final = "https://apps.bea.gov/national/Release/TXT/NipaDataA.txt"
SERIES_REGISTER_URL: Final = (
    "https://apps.bea.gov/national/Release/TXT/SeriesRegister.txt"
)
TERMS_URL: Final = "https://www.bea.gov/about/policies-and-information/linking"
TERMS_QUOTE: Final = (
    "unless stated otherwise, the information posted on the BEA Web site is in the "
    "public domain and may be used or reproduced without specific permission. A "
    'citation such as "Source: U.S. Bureau of Economic Analysis" would be '
    "appreciated."
)

SERIES_ID: Final = "DHLTRG"
SERIES_LABEL: Final = "Health"
SERIES_METRIC: Final = "Fisher Price Index"
SERIES_TABLE_LINE: Final = "T20504:37"
BASE_PERIOD: Final = "2017=100"
REQUIRED_YEARS: Final[tuple[int, ...]] = (2021, 2022, 2023, 2024)
REFERENCE_YEAR: Final = 2024
SCHEMA_VERSION: Final = 1

_NUMBER_RE: Final = re.compile(r"[0-9]+(?:\.[0-9]+)?")


class PriceIndexError(Exception):
    """A price-index retrieval, verification or conversion rule was violated."""


# --------------------------------------------------------------------------- #
# Parsing and verification
# --------------------------------------------------------------------------- #


def verify_series_register(text: str) -> None:
    """Confirm BEA's register still maps ``DHLTRG`` to Table 2.5.4 line 37."""
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header or header[:2] != ["%SeriesCode", "SeriesLabel"]:
        raise PriceIndexError("unexpected SeriesRegister header")
    for row in reader:
        if row and row[0] == SERIES_ID:
            label, metric, calc = row[1], row[2], row[3]
            lines = row[5].split("|")
            if label != SERIES_LABEL or metric != SERIES_METRIC or calc != "Level":
                raise PriceIndexError(f"{SERIES_ID} definition changed in register")
            if SERIES_TABLE_LINE not in lines:
                raise PriceIndexError(
                    f"{SERIES_ID} no longer maps to Table 2.5.4 line 37"
                )
            return
    raise PriceIndexError(f"{SERIES_ID} not found in the BEA series register")


def extract_annual_series(
    text: str, series_id: str, years: Sequence[int]
) -> dict[int, Decimal]:
    """Return ``{year: index}`` for ``years`` from a BEA NIPA annual data file."""
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if not header or header[:3] != ["%SeriesCode", "Period", "Value"]:
        raise PriceIndexError("unexpected NipaDataA header")
    wanted = set(years)
    found: dict[int, Decimal] = {}
    for row in reader:
        if len(row) != 3 or row[0] != series_id:
            continue
        if not row[1].isdigit():
            continue  # not an annual period label
        year = int(row[1])
        if year not in wanted:
            continue
        value = row[2].replace(",", "")
        if _NUMBER_RE.fullmatch(value) is None:
            raise PriceIndexError(f"{series_id} {year}: not a plain number")
        if year in found:
            raise PriceIndexError(f"{series_id} {year}: duplicate observation")
        found[year] = Decimal(value)
    missing = sorted(wanted - set(found))
    if missing:
        raise PriceIndexError(f"required observations missing for {missing}")
    if any(v <= 0 for v in found.values()):
        raise PriceIndexError("price index values must be positive")
    return dict(sorted(found.items()))


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def conversion_factor(
    index: Mapping[int, Decimal], reference_year: int, base_year: int = REFERENCE_YEAR
) -> Decimal:
    """``I_base / I_reference``: multiply nominal dollars of ``reference_year``."""
    for year in (reference_year, base_year):
        if year not in index:
            raise PriceIndexError(f"no index observation for {year}")
    return index[base_year] / index[reference_year]


def monetary_reference_year(period: str, panel_years: Sequence[int]) -> int:
    """Calendar year of a first-/second-year monetary variable (``Y1``/``Y2``)."""
    if len(panel_years) != 2:
        raise PriceIndexError("panel_years must hold exactly two years")
    if period == "Y1":
        return int(panel_years[0])
    if period == "Y2":
        return int(panel_years[1])
    raise PriceIndexError(
        f"reference period {period!r} is not an annual monetary period"
    )


def is_monetary_unit(units: str) -> bool:
    """True if a registry ``units`` string denotes nominal dollars."""
    return units.startswith("nominal US dollars")


def convert_monetary_variable(
    amount: Decimal | int,
    *,
    units: str,
    period: str,
    panel_years: Sequence[int],
    index: Mapping[int, Decimal],
    base_year: int = REFERENCE_YEAR,
) -> Decimal:
    """Convert one nominal-dollar amount to constant ``base_year`` dollars.

    Refuses variables whose registry units are not nominal dollars (counts,
    probabilities, categories, scores, weights): they must never be price-adjusted.
    Reserved negative codes are not amounts and are refused too.
    """
    if not is_monetary_unit(units):
        raise PriceIndexError("only monetary variables may be price-adjusted")
    value = Decimal(amount) if isinstance(amount, int) else amount
    if not isinstance(value, Decimal):
        raise TypeError("amount must be int or Decimal")
    if value < 0:
        raise PriceIndexError("negative values (reserved codes) are not amounts")
    year = monetary_reference_year(period, panel_years)
    return value * conversion_factor(index, year, base_year)


def convert_threshold_to_nominal(
    amount_constant: Decimal,
    *,
    reference_year: int,
    index: Mapping[int, Decimal],
    base_year: int = REFERENCE_YEAR,
) -> Decimal:
    """Express a fixed constant-``base_year``-dollar amount in nominal dollars of
    ``reference_year`` (``amount * I_t / I_base``).  Used so that a single
    constant-dollar attachment point or high-cost threshold corresponds to
    year-specific nominal amounts."""
    return amount_constant / conversion_factor(index, reference_year, base_year)


# --------------------------------------------------------------------------- #
# Retrieval and the committed table
# --------------------------------------------------------------------------- #


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _head_last_modified(url: str, timeout: float = 30.0) -> str | None:
    """``Last-Modified`` of an allow-listed URL as UTC ISO text, or ``None``."""
    validate_official_url(url, hosts=BEA_HOSTS, path_prefixes=BEA_PATH_PREFIXES)
    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = response.headers.get("Last-Modified")
    except (urllib.error.URLError, OSError):
        return None
    if not value:
        return None
    return parsedate_to_datetime(value).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_price_index_config(
    *,
    nipa_text: str,
    register_text: str,
    nipa_sha256: str,
    nipa_size: int,
    register_sha256: str,
    last_modified_utc: str | None,
    retrieved_at_utc: str,
    ahrq_crosscheck: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Assemble the small, redistributable price-index table with provenance."""
    verify_series_register(register_text)
    years = tuple(sorted({2017, *REQUIRED_YEARS}))
    series = extract_annual_series(nipa_text, SERIES_ID, years)
    if series[2017] != Decimal("100.000"):
        raise PriceIndexError("series is not based 2017=100 as documented")
    config: dict[str, Any] = {
        "base_year_for_constant_dollars": REFERENCE_YEAR,
        "conversion_formula": "amount_in_2024_dollars = nominal_amount * I_2024 / I_t, "
        "t = the variable's own calendar reference year",
        "not_adjusted": (
            "utilization counts, probabilities, categories, scores, weights"
        ),
        "observations": {str(y): format(v, "f") for y, v in series.items()},
        "required_years": list(REQUIRED_YEARS),
        "retrieval": {
            "bea_file_last_modified_utc": last_modified_utc,
            "register_sha256": register_sha256,
            "register_url": SERIES_REGISTER_URL,
            "retrieved_at_utc": retrieved_at_utc,
            "source_file_sha256": nipa_sha256,
            "source_file_size_bytes": nipa_size,
            "source_file_url": NIPA_ANNUAL_URL,
            "vintage_note": (
                "BEA revises these indexes (annual updates and comprehensive "
                "revisions). Values are pinned to the file whose SHA-256 is given; "
                "a later vintage may differ in the last decimals or more."
            ),
        },
        "schema_version": SCHEMA_VERSION,
        "series": {
            "base_period": BASE_PERIOD,
            "bea_series_code": SERIES_ID,
            "bea_series_label": SERIES_LABEL,
            "bea_table_line": "NIPA Table 2.5.4, line 37",
            "bea_table_title": (
                "Price Indexes for Personal Consumption Expenditures by Function"
            ),
            "frequency": "annual",
            "measure": SERIES_METRIC,
            "name": "PCE-Health (as named in AHRQ price-index guidance)",
            "publisher": "U.S. Bureau of Economic Analysis (BEA)",
            "units": "index number",
        },
        "status": "verified_retrieved_not_frozen",
        "substitution_policy": "No other series may be substituted without approval.",
        "terms": {
            "assessment": (
                "BEA states that information on its Web site is in the public "
                "domain and may be reproduced without specific permission, so this "
                "small table is tracked; attribution is requested."
            ),
            "attribution": "Source: U.S. Bureau of Economic Analysis",
            "quote": TERMS_QUOTE,
            "url": TERMS_URL,
        },
    }
    if ahrq_crosscheck:
        config["ahrq_crosscheck"] = {
            "note": (
                "AHRQ 'Using Appropriate Price Indices' Table 3, 'PCE - Health', "
                "updated April 2026; an older vintage of the same BEA line, so small "
                "differences are revisions, not a different series."
            ),
            "values": {str(y): v for y, v in sorted(ahrq_crosscheck.items())},
        }
    return config


def load_index(config: Mapping[str, Any]) -> dict[int, Decimal]:
    """Read observations from a committed price-index config."""
    if config.get("schema_version") != SCHEMA_VERSION:
        raise PriceIndexError("unsupported schema_version")
    return {int(y): Decimal(v) for y, v in config["observations"].items()}


def retrieve_price_index(
    dest_dir: Path,
    *,
    opener: Callable[..., Any] | None = None,
    clock: Callable[[], str] = _utc_now,
    last_modified: Callable[[str], str | None] = _head_last_modified,
    ahrq_crosscheck: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Download BEA's annual NIPA file and series register and build the table."""
    stamp = clock()
    records = {}
    for url, name in (
        (NIPA_ANNUAL_URL, "NipaDataA.txt"),
        (SERIES_REGISTER_URL, "SeriesRegister.txt"),
    ):
        records[name] = acquire_file(
            url,
            dest_dir,
            name,
            max_bytes=64 * 1024 * 1024,
            opener=opener,
            hosts=BEA_HOSTS,
            path_prefixes=BEA_PATH_PREFIXES,
        )
    nipa_text = (dest_dir / "NipaDataA.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    register_text = (dest_dir / "SeriesRegister.txt").read_text(
        encoding="utf-8", errors="replace"
    )
    return build_price_index_config(
        nipa_text=nipa_text,
        register_text=register_text,
        nipa_sha256=records["NipaDataA.txt"].sha256,
        nipa_size=records["NipaDataA.txt"].size_bytes,
        register_sha256=records["SeriesRegister.txt"].sha256,
        last_modified_utc=last_modified(NIPA_ANNUAL_URL),
        retrieved_at_utc=stamp,
        ahrq_crosscheck=ahrq_crosscheck,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, required=True, help="git-ignored raw dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--ahrq-crosscheck",
        action="append",
        default=[],
        metavar="YEAR=VALUE",
        help="AHRQ-published PCE-Health value for a cross-check (repeatable)",
    )
    args = parser.parse_args(argv)
    try:
        cross: dict[int, str] = {}
        for item in args.ahrq_crosscheck:
            year, value = item.split("=", 1)
            cross[int(year)] = value
        config = retrieve_price_index(args.dest, ahrq_crosscheck=cross or None)
        write_json_atomic(args.out, config)
    except (AcquisitionError, UntrustedSourceError, PriceIndexError, OSError) as exc:
        print(f"price index retrieval failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(config["observations"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
