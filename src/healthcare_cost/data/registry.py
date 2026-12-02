"""Validation of the machine-readable variable registry and its admission policy.

The registry is **default-exclude**: a variable is usable as a model input only if
it is listed with an admitting decision, a justification and a leakage
assessment, and only if it passes every structural rule below.  The validator is
pure (no file or data access) so the same rules run in tests, in the registry
builder and in later phases.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_VERSION = 1

ROLES = frozenset(
    {
        "predictor",
        "audit",
        "identifier",
        "survey_design",
        "outcome",
        "cohort_definition",
    }
)
ADMISSIONS = frozenset({"admit", "sensitivity_only", "audit_only", "exclude"})
POLICIES = frozenset(
    {
        "primary",
        "demographic_sensitivity",
        "condition_flag_sensitivity",
        "fairness_audit",
    }
)
SENSITIVITY_POLICIES = ("demographic_sensitivity", "condition_flag_sensitivity")
INFORMATION_TIMING = frozenset(
    {
        "time_invariant",
        "round_1_report",
        "round_2_report",
        "first_year_annual_aggregate",
        "first_year_condition_flag_timing_unresolved",
        "not_a_predictor_input",
    }
)
FORECAST_ORIGIN_STATUS = frozenset(
    {
        "available_at_round_1_or_2_origin_candidate",
        "retrospective_first_year_measure",
        "timing_unresolved",
        "not_applicable",
    }
)
RETROSPECTIVE_UPDATE_RISK = frozenset(
    {
        "none_documented",
        "possible_revision_after_year_end",
        "unresolved",
        "not_applicable",
    }
)
REFERENCE_PERIODS = frozenset(
    {
        "time_invariant",
        "Y1",
        "R1",
        "R2",
        "R3",
        "R4",
        "R5",
        "Y2",
        "two_year",
        "not_applicable",
    }
)
# Periods that are known no later than the end of the first year (for the
# purposes of this project's provisional prediction-time definition).
ADMISSIBLE_PERIODS = frozenset({"time_invariant", "Y1", "R1", "R2"})
EARLIEST_AVAILABILITY = frozenset(
    {
        "sampling_frame",
        "round_1_interview",
        "round_2_interview",
        "after_round_3_interview_early_year_2",
        "round_3_interview_early_year_2",
        "rounds_4_5_year_2",
        "after_year_2",
        "not_applicable",
    }
)
VARIABLE_TYPES = frozenset(
    {
        "integer",
        "continuous",
        "binary",
        "categorical",
        "ordinal",
        "identifier",
        "string",
    }
)
REQUIRED_VARIABLE_FIELDS = (
    "harmonized_name",
    "source_names",
    "availability",
    "definition",
    "type",
    "units",
    "reference_period",
    "earliest_availability",
    "documented_reserved_codes",
    "transformation",
    "role",
    "admission",
    "policy_membership",
    "justification",
    "leakage_concerns",
    "permitted_uses",
    "documentation_reference",
    "information_timing",
    "forecast_origin_status",
    "retrospective_update_risk",
)
_ADMITTING = frozenset({"admit", "sensitivity_only"})


class RegistryError(ValueError):
    """The registry violates one or more governance rules."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def validate_registry(
    registry: Mapping[str, Any],
    *,
    layout_names: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Raise :class:`RegistryError` listing every rule violation found.

    ``layout_names`` optionally maps a panel/file id (e.g. ``"HC-257"``) to the
    variable names documented in its official layout; when supplied, declared
    availability must agree with the layout exactly.
    """
    problems: list[str] = []

    def bad(message: str) -> None:
        problems.append(message)

    if registry.get("schema_version") != SCHEMA_VERSION:
        bad("unsupported or missing schema_version")
    if registry.get("status") not in {"proposed_not_frozen", "frozen"}:
        bad("status must be 'proposed_not_frozen' or 'frozen'")
    if registry.get("default_admission") != "exclude":
        bad("default_admission must be 'exclude'")
    if registry.get("unlisted_variables_policy") != "exclude":
        bad("unlisted_variables_policy must be 'exclude'")

    panels = registry.get("panels")
    if not isinstance(panels, Mapping) or not panels:
        bad("'panels' must be a non-empty object")
        panels = {}

    rules: list[tuple[str, re.Pattern[str]]] = []
    for rule in registry.get("exclusion_rules", []):
        try:
            rules.append((rule["rule_id"], re.compile(rule["pattern"])))
        except (KeyError, TypeError, re.error):
            bad(f"invalid exclusion rule: {rule!r}")
    if not rules:
        bad("at least one exclusion rule is required")

    variables = registry.get("variables")
    if not isinstance(variables, list) or not variables:
        bad("'variables' must be a non-empty list")
        raise RegistryError(problems)

    seen_harmonized: set[str] = set()
    seen_sources: dict[tuple[str, str], str] = {}
    for index, entry in enumerate(variables):
        where = f"variables[{index}]"
        if not isinstance(entry, Mapping):
            bad(f"{where}: entry must be an object")
            continue
        missing = [f for f in REQUIRED_VARIABLE_FIELDS if f not in entry]
        if missing:
            bad(f"{where}: missing fields {missing}")
            continue
        name = entry["harmonized_name"]
        where = f"{where} ({name})"
        if not isinstance(name, str) or not name:
            bad(f"{where}: harmonized_name must be a non-empty string")
            continue
        if name in seen_harmonized:
            bad(f"{where}: duplicate harmonized_name")
        seen_harmonized.add(name)

        _check_enum(entry, "role", ROLES, where, bad)
        _check_enum(entry, "admission", ADMISSIONS, where, bad)
        _check_enum(entry, "type", VARIABLE_TYPES, where, bad)
        _check_enum(entry, "reference_period", REFERENCE_PERIODS, where, bad)
        _check_enum(entry, "earliest_availability", EARLIEST_AVAILABILITY, where, bad)
        _check_enum(entry, "information_timing", INFORMATION_TIMING, where, bad)
        _check_enum(entry, "forecast_origin_status", FORECAST_ORIGIN_STATUS, where, bad)
        _check_enum(
            entry, "retrospective_update_risk", RETROSPECTIVE_UPDATE_RISK, where, bad
        )

        source_names = entry["source_names"]
        availability = entry["availability"]
        if not isinstance(source_names, Mapping) or not isinstance(
            availability, Mapping
        ):
            bad(f"{where}: source_names and availability must be objects")
            continue
        if set(source_names) != set(availability):
            bad(f"{where}: source_names and availability must cover the same panels")
        if set(availability) != set(panels):
            bad(f"{where}: availability must cover exactly the registry panels")
        for panel, src in source_names.items():
            if not isinstance(src, str) or not src:
                bad(f"{where}: empty source name for {panel}")
                continue
            owner = seen_sources.setdefault((panel, src), name)
            if owner != name:
                bad(f"{where}: source {src} in {panel} already used by {owner}")
            if layout_names is not None and panel in layout_names:
                present = src in set(layout_names[panel])
                if bool(availability.get(panel)) != present:
                    bad(f"{where}: availability for {panel} disagrees with layout")

        memberships = entry["policy_membership"]
        if not isinstance(memberships, list) or not set(memberships) <= POLICIES:
            bad(f"{where}: invalid policy_membership")
            memberships = []
        _check_admission_rules(entry, memberships, rules, where, bad)

    if layout_names is not None:
        for panel, names in layout_names.items():
            if len(set(names)) != len(list(names)):
                bad(f"layout for {panel} contains duplicate names")

    if problems:
        raise RegistryError(problems)


def _check_enum(
    entry: Mapping[str, Any],
    field: str,
    allowed: frozenset[str],
    where: str,
    bad: Any,
) -> None:
    if entry.get(field) not in allowed:
        bad(f"{where}: invalid {field}: {entry.get(field)!r}")


def _check_admission_rules(
    entry: Mapping[str, Any],
    memberships: list[str],
    rules: Sequence[tuple[str, re.Pattern[str]]],
    where: str,
    bad: Any,
) -> None:
    role = entry["role"]
    admission = entry["admission"]

    if admission == "admit":
        expected = {"primary", "demographic_sensitivity"}
        if set(memberships) != expected:
            bad(f"{where}: 'admit' must belong to exactly {sorted(expected)}")
    elif admission == "sensitivity_only":
        if len(memberships) != 1 or memberships[0] not in SENSITIVITY_POLICIES:
            bad(
                f"{where}: 'sensitivity_only' belongs to exactly one of "
                f"{list(SENSITIVITY_POLICIES)}"
            )
    elif admission == "audit_only":
        if set(memberships) != {"fairness_audit"}:
            bad(f"{where}: 'audit_only' must belong only to fairness_audit")
    elif admission == "exclude" and memberships:
        bad(f"{where}: excluded variables must not belong to any policy")

    if admission in _ADMITTING:
        if role != "predictor":
            bad(f"{where}: role '{role}' can never be admitted as a predictor")
        if (
            entry["forecast_origin_status"] == "timing_unresolved"
            and admission == "admit"
        ):
            bad(f"{where}: timing-unresolved variables cannot enter the primary policy")
        if entry["reference_period"] not in ADMISSIBLE_PERIODS:
            bad(f"{where}: reference period {entry['reference_period']} inadmissible")
        if entry["earliest_availability"] not in {
            "sampling_frame",
            "round_1_interview",
            "round_2_interview",
            "after_round_3_interview_early_year_2",
        }:
            bad(f"{where}: earliest availability is not compatible with admission")
        for text_field in ("justification", "leakage_concerns"):
            value = entry[text_field]
            if not isinstance(value, str) or len(value.strip()) < 20:
                bad(f"{where}: {text_field} must be a substantive explanation")
        for panel, src in entry["source_names"].items():
            for rule_id, pattern in rules:
                if pattern.search(src):
                    bad(f"{where}: {src} ({panel}) matches exclusion rule {rule_id}")
    if admission == "audit_only" and role not in {"audit", "predictor"}:
        bad(f"{where}: audit_only requires an audit or predictor-eligible role")
    if role in {"outcome", "survey_design", "identifier", "cohort_definition"} and (
        admission != "exclude"
    ):
        bad(f"{where}: role '{role}' must have admission 'exclude'")


def admitted_names(registry: Mapping[str, Any], policy: str) -> tuple[str, ...]:
    """Return harmonized names belonging to ``policy`` (sorted)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    return tuple(
        sorted(
            v["harmonized_name"]
            for v in registry["variables"]
            if policy in v["policy_membership"]
        )
    )
