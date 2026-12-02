"""Declarative specification and builder for the variable registry (Phase 2A).

The specification below is a *proposal for human review*; nothing is frozen.  It
encodes the default-exclude admission policy and is cross-checked against the
official SAS layouts (column metadata only; no data file is read).

Naming.  The longitudinal files rename annual variables ``...Y1`` (first year)
and ``...Y2`` (second year); the harmonized names used here are the longitudinal
source names, which are identical across HC-244, HC-252 and HC-257 for every
registered variable (verified by the builder against each layout).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from healthcare_cost.data.acquisition import write_json_atomic
from healthcare_cost.data.layout import (
    parse_reserved_codes,
    parse_sas_layout,
    record_length,
)
from healthcare_cost.data.registry import SCHEMA_VERSION, validate_registry

PANELS: dict[str, dict[str, Any]] = {
    "HC-244": {"panel": 26, "years": [2021, 2022], "layout_file": "h244su.txt"},
    "HC-252": {"panel": 27, "years": [2022, 2023], "layout_file": "h252su.txt"},
    "HC-257": {"panel": 28, "years": [2023, 2024], "layout_file": "h257su.txt"},
}

EXCLUSION_RULES: list[dict[str, str]] = [
    {
        "rule_id": "R1_second_year_annual",
        "pattern": r"(?:Y2|YR2)(?:X|F|C)?(?:_M\d{2})?$",
        "rationale": "Annual second-year variables describe the outcome year.",
    },
    {
        "rule_id": "R2_round_4_5_or_second_year_suffix",
        "pattern": r"^[A-Z]+[45](?:X|H)?(?:_M?\d{2})?$",
        "rationale": "Rounds 4 and 5 occur entirely in the second year.",
    },
    {
        "rule_id": "R3_two_year_construct",
        "pattern": r"^(?:YEARIND|ALL5RDS|DIED|INST|MILITARY|ENTRSRVY|LEFTUS|OTHER)$",
        "rationale": "Constructed from both years (retrospective); cohort-definition only.",
    },
    {
        "rule_id": "R4_weights_and_design",
        "pattern": r"^(?:LONGWT|LSAQWT|VARSTR|VARPSU)$",
        "rationale": "Survey design variables are never predictors.",
    },
    {
        "rule_id": "R5_identifiers",
        "pattern": r"^(?:DUID|PID|DUPERSID|DOBMM|DOBYY|FAMIDY[R]?[12]|CPSFAMY[12]|HIEUIDY[12])$",
        "rationale": "Identifiers and quasi-identifiers are never predictors.",
    },
]

PRIMARY_JUSTIFICATION_NOTE = (
    "Proposed admission for human review; first-year information only."
)

_DOC_FYC = "HC-256/HC-251/HC-243/HC-233 documentation (Full-Year Consolidated), "
_DOC_LONG = "HC-244/252/257 documentation, "


def _all_panels(name: str) -> dict[str, str]:
    return dict.fromkeys(PANELS, name)


def _entry(
    name: str,
    *,
    definition: str,
    vtype: str,
    units: str,
    reference_period: str,
    earliest: str,
    role: str,
    admission: str,
    justification: str,
    leakage: str,
    doc: str,
    transformation: str = "none (use as documented; reserved negative codes recoded to missing/indicator in Phase 2B)",
    permitted_uses: Sequence[str] = ("model_input",),
    sensitivity_policy: str = "demographic_sensitivity",
) -> dict[str, Any]:
    policy = {
        "admit": ["primary", "demographic_sensitivity"],
        "sensitivity_only": [sensitivity_policy],
        "audit_only": ["fairness_audit"],
        "exclude": [],
    }[admission]
    return {
        "harmonized_name": name,
        "source_names": _all_panels(name),
        "availability": {},  # filled from layouts by build_registry
        "definition": definition,
        "type": vtype,
        "units": units,
        "reference_period": reference_period,
        "earliest_availability": earliest,
        "documented_reserved_codes": [],  # filled from layouts
        "transformation": transformation,
        "role": role,
        "admission": admission,
        "policy_membership": policy,
        "justification": justification,
        "leakage_concerns": leakage,
        "permitted_uses": list(permitted_uses),
        "documentation_reference": doc,
    }


def _spec_entries() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    add = out.append

    # ---------------------------------------------------------------- outcomes
    outcome_doc = _DOC_FYC + "Sec. 2.5.12 and Appendix 4 key (expenditure names)"
    payer_y2 = {
        "TOTEXPY2": "Total health care expenditures, second year (sum of all sources of payment; payments, not charges)",
        "TOTPRVY2": "Amount paid by private insurance, second year",
        "TOTMCRY2": "Amount paid by Medicare, second year",
        "TOTMCDY2": "Amount paid by Medicaid, second year",
        "TOTSLFY2": "Amount paid out of pocket by self/family, second year",
        "TOTVAY2": "Amount paid by VA/CHAMPVA (excluding TRICARE), second year",
        "TOTTRIY2": "Amount paid by TRICARE, second year",
        "TOTOFDY2": "Amount paid by other federal sources, second year",
        "TOTSTLY2": "Amount paid by other state and local sources, second year",
        "TOTWCPY2": "Amount paid by workers' compensation, second year",
        "TOTOSRY2": "Amount paid by other unclassified sources, second year",
        "TOTPTRY2": "Amount paid by private insurance plus TRICARE (TOTPRV+TOTTRI), second year",
        "TOTOTHY2": "Amount paid by other federal, state/local and unclassified (OFD+STL+OSR), second year",
    }
    for name, definition in payer_y2.items():
        primary = name == "TOTEXPY2"
        secondary = name == "TOTPRVY2"
        add(
            _entry(
                name,
                definition=definition,
                vtype="integer",
                units="nominal US dollars of the second year (rounded to whole dollars per layout)",
                reference_period="Y2",
                earliest="after_year_2",
                role="outcome",
                admission="exclude",
                justification=(
                    "Provisional PRIMARY outcome."
                    if primary
                    else "Provisional SECONDARY outcome (conditional on a coverage definition to be fixed)."
                    if secondary
                    else "Candidate descriptive/decomposition outcome; not a confirmatory target."
                ),
                leakage="Outcome-year information; must never enter any feature set.",
                doc=outcome_doc,
                permitted_uses=("outcome_construction", "descriptive_decomposition"),
            )
        )
    add(
        _entry(
            "TOTTCHY2",
            definition="Total charges for health care visits excluding prescribed medicines, second year",
            vtype="integer",
            units="nominal US dollars of the second year",
            reference_period="Y2",
            earliest="after_year_2",
            role="audit",
            admission="exclude",
            justification="Charges are not expenditures (payments); never an outcome; excludes Rx.",
            leakage="Outcome-year information.",
            doc=outcome_doc,
            permitted_uses=("documentation_contrast_only",),
        )
    )

    # ------------------------------------------- Y1 expenditures (predictors)
    y1_total_doc = _DOC_FYC + "Sec. 2.5.12; " + _DOC_LONG + "Sec. C.2.1.1 Table 1"
    y1_expend = {
        "TOTEXPY1": "Total health care expenditures, first year (sum of all sources of payment)",
        "TOTSLFY1": "First-year amount paid out of pocket by self/family",
        "TOTMCRY1": "First-year amount paid by Medicare",
        "TOTMCDY1": "First-year amount paid by Medicaid",
        "TOTPRVY1": "First-year amount paid by private insurance",
        "TOTVAY1": "First-year amount paid by VA/CHAMPVA (excluding TRICARE)",
        "TOTTRIY1": "First-year amount paid by TRICARE",
        "TOTWCPY1": "First-year amount paid by workers' compensation",
        "TOTOTHY1": "First-year amount paid by other federal, state/local and unclassified sources combined",
        "RXEXPY1": "First-year total prescribed-medicine expenditures",
        "OBVEXPY1": "First-year total office-based provider expenditures",
        "OPTEXPY1": "First-year total hospital outpatient (facility + physician) expenditures",
        "ERTEXPY1": "First-year total emergency room (facility + physician) expenditures",
        "IPTEXPY1": "First-year total inpatient hospital stay (facility + physician) expenditures",
        "DVTEXPY1": "First-year total dental expenditures",
        "HHAEXPY1": "First-year total agency home health expenditures",
        "HHNEXPY1": "First-year total non-agency home health expenditures",
        "VISEXPY1": "First-year total glasses/contact lens expenditures",
        "OTHEXPY1": "First-year total other medical equipment/supply expenditures",
    }
    for name, definition in y1_expend.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="integer",
                units="nominal US dollars of the first year",
                reference_period="Y1",
                earliest="after_round_3_interview_early_year_2",
                role="predictor",
                admission="admit",
                justification=(
                    "Prior-year spending is the standard strongest risk signal; "
                    + PRIMARY_JUSTIFICATION_NOTE
                ),
                leakage=(
                    "Describes first-year events only (12/31 cut). Complete only after the "
                    "Round 3 interview, which falls in the second year; the prediction "
                    "date must be defined accordingly (see cohort_design.md)."
                ),
                doc=y1_total_doc,
                transformation=(
                    "constant-dollar adjustment to a fixed reference year using a "
                    "development-independent index; log1p and zero-indicator derived in Phase 2B"
                ),
            )
        )
    add(
        _entry(
            "TOTTCHY1",
            definition="First-year total charges excluding prescribed medicines",
            vtype="integer",
            units="nominal US dollars of the first year",
            reference_period="Y1",
            earliest="after_round_3_interview_early_year_2",
            role="predictor",
            admission="exclude",
            justification="Charges are list-price artifacts, exclude Rx and add no documented information beyond payments; default exclude.",
            leakage="No temporal leakage, but charge scales differ across event types.",
            doc=y1_total_doc,
        )
    )

    # ------------------------------------------------- Y1 utilization counts
    util = {
        "OBTOTVY1": "Number of office-based provider visits, first year",
        "OBDRVY1": "Number of office-based physician visits, first year",
        "OPTOTVY1": "Number of hospital outpatient department provider visits, first year",
        "OPDRVY1": "Number of hospital outpatient department physician visits, first year",
        "ERTOTY1": "Number of emergency room visits, first year",
        "IPDISY1": "Number of hospital discharges, first year",
        "IPNGTDY1": "Number of nights in hospital for discharges, first year",
        "DVTOTY1": "Number of dental care visits, first year",
        "HHTOTDY1": "Number of home health provider days, first year",
        "RXTOTY1": "Number of prescribed medicines including refills, first year",
    }
    for name, definition in util.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="integer",
                units="count",
                reference_period="Y1",
                earliest="after_round_3_interview_early_year_2",
                role="predictor",
                admission="admit",
                justification="First-year utilization is a standard prior-use signal; "
                + PRIMARY_JUSTIFICATION_NOTE,
                leakage="First-year events only; same prediction-date caveat as first-year expenditures.",
                doc=_DOC_FYC + "Sec. 2.5.12; " + _DOC_LONG + "Sec. C.2.1.1 Table 1",
            )
        )

    # --------------------------------------------------- chronic conditions
    dx = {
        "HIBPDXY1": "Ever diagnosed with high blood pressure (age 18+), first-year file",
        "CHDDXY1": "Coronary heart disease diagnosis (age 18+), first-year file",
        "ANGIDXY1": "Angina diagnosis (age 18+), first-year file",
        "MIDXY1": "Heart attack (MI) diagnosis (age 18+), first-year file",
        "OHRTDXY1": "Other heart disease diagnosis (age 18+), first-year file",
        "STRKDXY1": "Stroke diagnosis (age 18+), first-year file",
        "EMPHDXY1": "Emphysema diagnosis (age 18+), first-year file",
        "CHOLDXY1": "High cholesterol diagnosis (age 18+), first-year file",
        "CANCERY1": "Cancer diagnosis (age 18+), first-year file",
        "ARTHDXY1": "Arthritis diagnosis (age 18+), first-year file",
        "DIABDXY1_M18": "Diabetes diagnosis, first-year file (modified 2018)",
        "ASTHDXY1": "Asthma diagnosis, first-year file",
        "ADHDADY1": "ADHD/ADD diagnosis (ages 5-17), first-year file",
        "BPMLDXY1": "Multiple diagnoses of high blood pressure (age 18+), first-year file",
        "JTPAIN1_M18": "Joint pain in last 12 months (age 18+), Round 1 (modified 2018)",
        "CHBRON1": "Chronic bronchitis in last 12 months (age 18+), Round 1",
    }
    for name, definition in dx.items():
        round1 = name in {"JTPAIN1_M18", "CHBRON1"}
        unresolved = not round1
        add(
            _entry(
                name,
                definition=definition,
                vtype="categorical",
                units="coded category",
                reference_period="R1" if round1 else "Y1",
                earliest="round_1_interview"
                if round1
                else "after_round_3_interview_early_year_2",
                role="predictor",
                admission="sensitivity_only" if unresolved else "admit",
                sensitivity_policy="condition_flag_sensitivity",
                justification=(
                    "Annual 'ever diagnosed' flag whose timing relative to a forecast origin "
                    "is unresolved (it may incorporate Round 3 reports, which are partly in "
                    "the second year); excluded from the primary policy and admitted only "
                    "to the pre-specified condition-flag sensitivity policy."
                    if unresolved
                    else "Round 1 item asked before any later-year information exists; "
                    + PRIMARY_JUSTIFICATION_NOTE
                ),
                leakage=(
                    "Annual priority-condition flags are built from the Priority Conditions "
                    "Enumeration across rounds, and Round 3 straddles the year boundary; "
                    "the documentation does not state whether a Round 3 report can set the "
                    "first-year flag, so the flag may carry second-year information. "
                    "Resolution requires information not in the public documentation."
                    if unresolved
                    else "Round 1 report; no second-year information."
                ),
                doc=_DOC_FYC + "Sec. 2.5.5; " + _DOC_LONG + "Sec. C.2.1.1 Table 1",
                transformation="recode reserved negative codes; binary ever-diagnosed indicator + missing indicator",
            )
        )

    # ------------------------------------------------------ health status
    status_r1_r2 = {
        "RTHLTH1": "Perceived health status, Round 1",
        "RTHLTH2": "Perceived health status, Round 2",
        "MNHLTH1": "Perceived mental health status, Round 1",
        "MNHLTH2": "Perceived mental health status, Round 2",
        "ACTLIM1": "Any limitation in work/housework/school, Round 1",
        "ADLHLP1": "Activities-of-daily-living help screener, Round 1",
        "IADLHP1": "Instrumental activities help screener, Round 1",
        "WLKLIM1": "Limitation in physical functioning, Round 1",
        "COGLIM1": "Cognitive limitations, Round 1",
        "SOCLIM1": "Social limitations, Round 1",
        "WLKDIF1": "Difficulty walking three blocks, Round 1",
        "MILDIF1": "Difficulty walking a mile, Round 1",
    }
    for name, definition in status_r1_r2.items():
        rnd = "R2" if name.endswith("2") else "R1"
        add(
            _entry(
                name,
                definition=definition,
                vtype="ordinal",
                units="coded category",
                reference_period=rnd,
                earliest="round_2_interview" if rnd == "R2" else "round_1_interview",
                role="predictor",
                admission="admit",
                justification="Self-reported health and function measured within the first year; "
                + PRIMARY_JUSTIFICATION_NOTE,
                leakage="Measured at a first-year round interview; no second-year content.",
                doc=_DOC_FYC + "Sec. 2.5.6; " + _DOC_LONG + "Sec. C.2.1.1 Table 1",
            )
        )
    for name, definition in {
        "K6SUM2": "Kessler-6 psychological distress score (SAQ, 30 days), Round 2",
        "PHQ22": "PHQ-2 depression screen score (SAQ, 2 weeks), Round 2",
    }.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="integer",
                units="scale score",
                reference_period="R2",
                earliest="round_2_interview",
                role="predictor",
                admission="sensitivity_only",
                justification="Self-administered questionnaire items have structural non-response; "
                "held out of the primary set pending a missingness review.",
                leakage="First-year round measurement; no second-year content.",
                doc=_DOC_FYC + "Sec. 2.5.6",
            )
        )
    for name, definition in {
        "RTHLTH3": "Perceived health status, Round 3 interview",
        "MNHLTH3": "Perceived mental health status, Round 3 interview",
        "ACTLIM3": "Any limitation in work/housework/school, Round 3",
        "WLKLIM3": "Limitation in physical functioning, Round 3",
        "JTPAIN3_M18": "Joint pain in last 12 months, Round 3 (modified 2018)",
        "CHBRON3": "Chronic bronchitis in last 12 months, Round 3",
    }.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="ordinal",
                units="coded category",
                reference_period="R3",
                earliest="round_3_interview_early_year_2",
                role="predictor",
                admission="exclude",
                justification="Round 3 is interviewed in the second year; excluded from the primary "
                "policy. A post-Round-3 prediction date would be a separate, pre-specified design.",
                leakage="Collected after the second year has begun; may reflect early second-year events.",
                doc=_DOC_LONG
                + "Sec. C.2.1.1 Table 1 (Round 3 sourcing note, footnote 2)",
            )
        )

    # ---------------------------------------------------------- insurance
    ins = {
        "INSCOVY1": (
            "Health insurance coverage indicator, first year (any private / public only / uninsured)",
            "categorical",
        ),
        "UNINSY1": ("Uninsured for all of the first year", "binary"),
        "INSURCY1": ("Full-year insurance coverage status, first year", "categorical"),
        "PRVEVY1": ("Ever had private insurance during the first year", "binary"),
        "MCREVY1": ("Ever had Medicare during the first year", "binary"),
        "MCDEVY1": ("Ever had Medicaid/CHIP during the first year", "binary"),
        "TRIEVY1": ("Ever had TRICARE/CHAMPVA during the first year", "binary"),
        "INSY1X": ("Insured on 12/31 of the first year (edited)", "binary"),
    }
    for name, (definition, vtype) in ins.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype=vtype,
                units="coded category",
                reference_period="Y1",
                earliest="after_round_3_interview_early_year_2",
                role="predictor",
                admission="admit",
                justification="Coverage drives who pays and the extent of care; "
                + PRIMARY_JUSTIFICATION_NOTE,
                leakage="First-year coverage only; second-year coverage is a separate (excluded) variable family.",
                doc=_DOC_FYC + "Sec. 2.5.11; " + _DOC_LONG + "Sec. C.2.1.1 Table 1",
            )
        )
    for name, definition in {
        "INSCOVY2": "Health insurance coverage indicator, second year",
        "UNINSY2": "Uninsured for all of the second year",
        "INSURCY2": "Full-year insurance coverage status, second year",
        "PRVEVY2": "Ever had private insurance during the second year",
        "INSCPYR2": "Ever in scope in the second year",
        "INSCY2": "In-scope status on 12/31 of the second year",
        "ELGRNDY2": "Eligibility status as of 12/31 of the second year",
    }.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="categorical",
                units="coded category",
                reference_period="Y2",
                earliest="after_year_2",
                role="cohort_definition",
                admission="exclude",
                justification="Known only retrospectively; may define the outcome population "
                "(e.g. secondary private-payment outcome) but never a feature.",
                leakage="Second-year information; defining a population by it conditions on the future.",
                doc=_DOC_FYC + "Sec. 2.5.11",
                permitted_uses=("population_definition_for_outcome_only",),
            )
        )

    # --------------------------------------------------- demographics/SES
    add(
        _entry(
            "AGEY1X",
            definition="Age as of 12/31 of the first year (edited/imputed; top-coded at 85 per FYC documentation)",
            vtype="integer",
            units="years",
            reference_period="Y1",
            earliest="sampling_frame",
            role="predictor",
            admission="admit",
            justification="Age is the dominant, legitimate actuarial risk factor; "
            + PRIMARY_JUSTIFICATION_NOTE,
            leakage="Known at prediction time. Age in the second year is a different variable.",
            doc=_DOC_FYC + "Sec. 2.5.3",
            transformation="none; spline/age-band bases derived in Phase 2B",
            permitted_uses=("model_input", "evaluation_stratification"),
        )
    )
    add(
        _entry(
            "SEX",
            definition="Sex as recorded in the survey",
            vtype="binary",
            units="coded category",
            reference_period="time_invariant",
            earliest="sampling_frame",
            role="predictor",
            admission="admit",
            justification="Sex is a standard risk-adjustment factor in health-cost modeling; "
            "inclusion is a proposed decision that requires explicit human approval.",
            leakage="Time-invariant; no temporal leakage.",
            doc=_DOC_FYC + "Sec. 2.5.3",
            permitted_uses=("model_input", "evaluation_stratification"),
        )
    )
    add(
        _entry(
            "REGIONY1",
            definition="Census region as of 12/31 of the first year",
            vtype="categorical",
            units="coded category",
            reference_period="Y1",
            earliest="after_round_3_interview_early_year_2",
            role="predictor",
            admission="admit",
            justification="Geographic price and practice-pattern variation; coarse (4 regions).",
            leakage="First-year geography only.",
            doc=_DOC_FYC + "Sec. 2.1 (Geographic variables)",
            permitted_uses=("model_input", "evaluation_stratification"),
        )
    )
    ses = {
        "POVCATY1": (
            "Family income as percent of poverty line (categorical), first year",
            "ordinal",
        ),
        "POVLEVY1": (
            "Family income as percent of poverty line (continuous), first year",
            "continuous",
        ),
        "FAMINCY1": (
            "Family total income, first year (income top-coded per documentation)",
            "integer",
        ),
        "EDUCYR": ("Years of education when first entering MEPS", "integer"),
        "HIDEG": ("Highest degree when first entering MEPS", "categorical"),
        "MARRYY1X": (
            "Marital status on 12/31 of the first year (edited/imputed)",
            "categorical",
        ),
        "FAMSY1": ("Size of responding 12/31 family, first year", "integer"),
        "EMPST1H": ("Employment status, Round 1 (imputed)", "categorical"),
        "EMPST2H": ("Employment status, Round 2 (imputed)", "categorical"),
    }
    for name, (definition, vtype) in ses.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype=vtype,
                units="coded category or amount",
                reference_period="R1"
                if name == "EMPST1H"
                else "R2"
                if name == "EMPST2H"
                else "time_invariant"
                if name in {"EDUCYR", "HIDEG"}
                else "Y1",
                earliest="round_1_interview"
                if name in {"EMPST1H", "EDUCYR", "HIDEG"}
                else "round_2_interview"
                if name == "EMPST2H"
                else "after_round_3_interview_early_year_2",
                role="predictor",
                admission="sensitivity_only",
                justification="Socioeconomic factors are excluded from the primary policy by default "
                "and evaluated as a pre-specified sensitivity to quantify their contribution.",
                leakage="First-year or time-invariant measurement; no second-year content.",
                doc=_DOC_FYC + "Sec. 2.5.3-2.5.4, 2.5.10",
                permitted_uses=("sensitivity_model_input", "evaluation_stratification"),
            )
        )
    aud = {
        "RACETHX": "Race/ethnicity (edited/imputed)",
        "RACEV1X": "Race (edited/imputed)",
        "HISPANX": "Hispanic ethnicity (edited/imputed)",
        "BORNUSA": "Person born in the US",
        "YRSINUS": "Years lived in the US",
        "INTVLANG": "Language the interview was completed in",
        "HWELLSPK": "How well person speaks English",
        "OTHLGSPK": "Speaks a language other than English at home",
    }
    for name, definition in aud.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="categorical",
                units="coded category",
                reference_period="time_invariant",
                earliest="sampling_frame",
                role="audit",
                admission="audit_only",
                justification="Protected or proxy attribute reserved for fairness and subgroup audits; "
                "the credit-risk exclusion policy is not imported, this is a fresh proposed decision.",
                leakage="Not a model input in any proposed policy.",
                doc=_DOC_FYC + "Sec. 2.5.3",
                permitted_uses=("fairness_audit_stratification",),
            )
        )

    # --------------------------------------------------------- identifiers
    for name, definition in {
        "DUID": "Panel number + encrypted dwelling-unit identifier (household cluster for CV grouping)",
        "PID": "Person number within dwelling unit",
        "DUPERSID": "Person identifier (DUID + PID)",
        "DOBMM": "Month of birth (quasi-identifier)",
        "DOBYY": "Year of birth (quasi-identifier)",
        "FAMIDYR1": "Annual family identifier, first year",
        "FAMIDYR2": "Annual family identifier, second year",
        "CPSFAMY1": "CPS-like family identifier, first year",
        "CPSFAMY2": "CPS-like family identifier, second year",
        "HIEUIDY1": "Health insurance eligibility unit identifier, first year",
        "HIEUIDY2": "Health insurance eligibility unit identifier, second year",
    }.items():
        add(
            _entry(
                name,
                definition=definition,
                vtype="string"
                if name in {"DUID", "DUPERSID", "PID"}
                or name.endswith(("Y1", "Y2", "YR1", "YR2"))
                else "integer",
                units="identifier",
                reference_period="not_applicable",
                earliest="sampling_frame",
                role="identifier",
                admission="exclude",
                justification="Identifiers never enter models; DUID/FAMID are used only for grouped resampling.",
                leakage="Identifier memorization and cluster leakage.",
                doc=_DOC_LONG
                + "Sec. C.2.1.1 Table 1; Sec. C.2.0 (DUPERSID construction)",
                permitted_uses=("join_key", "cv_grouping")
                if name in {"DUID", "DUPERSID", "FAMIDYR1", "HIEUIDY1"}
                else ("join_key",),
            )
        )

    # ------------------------------------------------------ survey design
    for name, definition, uses in (
        (
            "LONGWT",
            "Longitudinal person weight (Panel-specific); defined for persons with data in both years",
            ("estimation_weight",),
        ),
        ("VARSTR", "Variance estimation stratum", ("variance_estimation",)),
        (
            "VARPSU",
            "Variance estimation primary sampling unit",
            ("variance_estimation",),
        ),
        (
            "LSAQWT",
            "Longitudinal SAQ weight (not used for expenditure estimands)",
            ("not_used",),
        ),
    ):
        add(
            _entry(
                name,
                definition=definition,
                vtype="continuous" if "WT" in name else "integer",
                units="weight" if "WT" in name else "design code",
                reference_period="two_year",
                earliest="after_year_2",
                role="survey_design",
                admission="exclude",
                justification="Survey design information; never a model input.",
                leakage="Weights embed second-year response and post-stratification.",
                doc=_DOC_LONG + "Sec. C.2.1.3 (estimation variables)",
                permitted_uses=uses,
            )
        )

    # -------------------------------------------- cohort-definition fields
    for name, definition in {
        "PANEL": "Panel number (cohort identification)",
        "YEARIND": "Year indicator: 1 both years, 2 first year only, 3 second year only",
        "ALL5RDS": "In scope and data collected in all five rounds",
        "DIED": "Died during the two-year period",
        "INST": "Institutionalized for some time during the two years",
        "MILITARY": "Active-duty military during the two years",
        "ENTRSRVY": "Entered the survey after it began",
        "LEFTUS": "Moved out of the country after the survey began",
        "OTHER": "Other PSTATS values",
        "INSCPYR1": "Ever in scope in the first year",
        "INSCY1": "In-scope status on 12/31 of the first year",
        "ELGRNDY1": "Eligibility status as of 12/31 of the first year",
    }.items():
        two_year = name in {
            "YEARIND",
            "ALL5RDS",
            "DIED",
            "INST",
            "MILITARY",
            "ENTRSRVY",
            "LEFTUS",
            "OTHER",
        }
        add(
            _entry(
                name,
                definition=definition,
                vtype="categorical",
                units="coded category",
                reference_period="two_year"
                if two_year
                else "time_invariant"
                if name == "PANEL"
                else "Y1",
                earliest="after_year_2"
                if two_year
                else "sampling_frame"
                if name == "PANEL"
                else "after_round_3_interview_early_year_2",
                role="cohort_definition",
                admission="exclude",
                justification="Defines eligibility/cohort membership; some are constructed from both years "
                "and therefore condition on the future if used to restrict a prediction population.",
                leakage="Two-year constructs are retrospective (see cohort_design.md for the selection trade-off).",
                doc=_DOC_LONG
                + "Sec. C.2.1.2 (constructed variables for selection of group)",
                permitted_uses=("cohort_definition", "descriptive_audit"),
            )
        )
    return out


def _timing_fields(entry: Mapping[str, Any]) -> dict[str, str]:
    """Information-timing classification derived from the declared reference period."""
    period = entry["reference_period"]
    if entry["role"] not in {"predictor", "audit"} or period not in {
        "time_invariant",
        "R1",
        "R2",
        "Y1",
    }:
        return {
            "information_timing": "not_a_predictor_input",
            "forecast_origin_status": "not_applicable",
            "retrospective_update_risk": "not_applicable",
        }
    if period == "time_invariant":
        return {
            "information_timing": "time_invariant",
            "forecast_origin_status": "available_at_round_1_or_2_origin_candidate",
            "retrospective_update_risk": "none_documented",
        }
    if period in {"R1", "R2"}:
        return {
            "information_timing": "round_1_report"
            if period == "R1"
            else "round_2_report",
            "forecast_origin_status": "available_at_round_1_or_2_origin_candidate",
            "retrospective_update_risk": "none_documented",
        }
    if entry["policy_membership"] == ["condition_flag_sensitivity"]:
        return {
            "information_timing": "first_year_condition_flag_timing_unresolved",
            "forecast_origin_status": "timing_unresolved",
            "retrospective_update_risk": "unresolved",
        }
    return {
        "information_timing": "first_year_annual_aggregate",
        "forecast_origin_status": "retrospective_first_year_measure",
        "retrospective_update_risk": "possible_revision_after_year_end",
    }


def _cross_panel_summary(
    layouts: Mapping[str, Mapping[str, Any]],
    reserved: Mapping[str, Mapping[str, tuple[int, ...]]],
    names: Sequence[str],
) -> dict[str, Any]:
    """Documentation-level cross-panel agreement of registered variables."""
    width, reserved_diff = [], {}
    names = [n for n in names if all(n in layouts[p] for p in layouts)]
    for name in names:
        if len({layouts[p][name].width for p in layouts}) > 1:
            width.append(name)
        if len({reserved[p].get(name, ()) for p in layouts}) > 1:
            reserved_diff[name] = {p: list(reserved[p].get(name, ())) for p in layouts}
    return {
        "variables_checked": len(names),
        "field_width_differs_between_panels": sorted(width),
        "documented_reserved_codes_differ_between_panels": reserved_diff,
        "note": "Same source name in every panel; widths and documented reserved-code sets are panel-specific and each panel is parsed with its own layout.",
    }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("latin-1")).hexdigest()


def build_registry(layout_texts: Mapping[str, str]) -> dict[str, Any]:
    """Build and validate the registry using official layout text per panel id."""
    layouts = {pid: parse_sas_layout(layout_texts[pid]) for pid in PANELS}
    reserved = {pid: parse_reserved_codes(layout_texts[pid]) for pid in PANELS}
    panels: dict[str, Any] = {}
    unregistered_counts: dict[str, int] = {}
    entries = _spec_entries()
    registered = {e["harmonized_name"] for e in entries}
    for pid, meta in PANELS.items():
        fields = layouts[pid]
        panels[pid] = {
            **meta,
            "documented_variable_count": len(fields),
            "documented_record_length": record_length(fields),
            "layout_sha256": sha256_text(layout_texts[pid]),
        }
        unregistered_counts[pid] = len(set(fields) - registered)
    for entry in entries:
        name = entry["harmonized_name"]
        entry.update(_timing_fields(entry))
        entry["availability"] = {pid: name in layouts[pid] for pid in PANELS}
        codes: set[int] = set()
        for pid in PANELS:
            codes.update(reserved[pid].get(name, ()))
        entry["documented_reserved_codes"] = sorted(codes)
        entry["layout"] = {
            pid: {
                "start": layouts[pid][name].start,
                "width": layouts[pid][name].width,
                "decimals": layouts[pid][name].decimals,
                "is_character": layouts[pid][name].is_character,
                "label": layouts[pid][name].label,
            }
            for pid in PANELS
            if name in layouts[pid]
        }
    registry = {
        "schema_version": SCHEMA_VERSION,
        "status": "frozen",
        "frozen_by": "research_specification_v1 (initial research-design freeze, Phase 2C)",
        "default_admission": "exclude",
        "unlisted_variables_policy": "exclude",
        "panels": panels,
        "unregistered_documented_variables_default_excluded": unregistered_counts,
        "cross_panel_layout_summary": _cross_panel_summary(
            layouts, reserved, sorted(registered)
        ),
        "exclusion_rules": EXCLUSION_RULES,
        "policies": {
            "primary": "Proposed primary feature policy: first-year utilization, expenditure, "
            "conditions, health status, insurance, age, sex, region. No race/ethnicity, "
            "no socioeconomic variables.",
            "demographic_sensitivity": "Primary plus socioeconomic variables and SAQ mental-health "
            "items, evaluated as a pre-specified sensitivity.",
            "condition_flag_sensitivity": "Primary plus the annual first-year 'ever diagnosed' "
            "condition flags whose timing relative to a forecast origin is unresolved; "
            "evaluated only as a pre-specified sensitivity.",
            "fairness_audit": "Race, ethnicity, language and nativity used only to stratify "
            "evaluation; never model inputs.",
        },
        "derived_policies": {
            "demographic_ablation": {
                "base": "primary",
                "remove": ["AGEY1X", "REGIONY1", "SEX"],
                "remove_rule": "explicit",
                "purpose": "Pre-specified sensitivity: the primary policy without age, sex "
                "and region together (they are removed as a block, never singly).",
            },
            "no_prior_year_expenditure": {
                "base": "primary",
                "remove": sorted(
                    e["harmonized_name"]
                    for e in entries
                    if "primary" in e["policy_membership"]
                    and str(e["units"]).startswith("nominal US dollars")
                ),
                "remove_rule": "units_prefix",
                "purpose": "Reduced policy for hypothesis H1: removes EVERY expenditure-derived "
                "(dollar-valued) first-year variable of the primary policy. First-year "
                "utilization counts, health status, insurance and demographics are retained "
                "unless documented otherwise.",
            },
        },
        "variables": entries,
    }
    validate_registry(
        registry, layout_names={pid: list(layouts[pid]) for pid in PANELS}
    )
    return registry


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build the variable registry from layouts"
    )
    parser.add_argument("--layout-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    texts = {}
    for pid, meta in PANELS.items():
        stem = meta["layout_file"][:4]
        path = args.layout_dir / stem / meta["layout_file"]
        texts[pid] = path.read_text(encoding="latin-1")
    registry = build_registry(texts)
    write_json_atomic(args.out, registry)
    print(f"registry written: {len(registry['variables'])} variables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
