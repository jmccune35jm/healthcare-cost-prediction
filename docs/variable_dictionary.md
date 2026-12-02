# Variable Dictionary and Predictor Admission Policy (Phase 2A proposal, revised in Phase 2B)

**Status: PROPOSED; nothing is frozen.** Phase 2B moved the 14 annual condition flags out of the primary policy (Sec. 4), added per-variable information-timing fields and recorded the structural verification results (Sec. 8). The authoritative machine-readable
registry is `configs/variable_registry.json` (validated by
`healthcare_cost.data.registry.validate_registry`). The tables in Sec. 6 are
generated from it; if they disagree, the JSON governs. Tags: **[VERIFIED-DOC]**,
**[PROPOSED]**, **[UNRESOLVED]**, **[DEFERRED-2B]**, **[FROZEN]** (none).
Documentation retrieval date: 2026-12-02.

## 1. Default-exclude rule [PROPOSED]

Every documented variable is **excluded** unless it appears in the registry with
an admitting decision, a justification and a leakage assessment. The three
layouts document 2,737 / 2,648 / 2,837 variables; the registry lists 142 of
them, so 2,595 / 2,506 / 2,695 variables per panel are excluded by default
(`unregistered_documented_variables_default_excluded` in the JSON). The
following pattern rules additionally **block** admission and are enforced by the
validator (`exclusion_rules` in the JSON):

| Rule | Pattern | Rationale |
|---|---|---|
| R1 | second-year annual names (`...Y2`, `...YR2`, `...Y2X`, `..Y2_M18`) | outcome-year information |
| R2 | round 4/5 names (e.g. `RTHLTH4`, `AGE5X`, `INDCT5H`) | rounds 4-5 lie wholly in Year 2 |
| R3 | `YEARIND`, `ALL5RDS`, `DIED`, `INST`, `MILITARY`, `ENTRSRVY`, `LEFTUS`, `OTHER` | constructed from both years (retrospective) |
| R4 | `LONGWT`, `LSAQWT`, `VARSTR`, `VARPSU` | survey design variables are never predictors |
| R5 | `DUID`, `PID`, `DUPERSID`, `DOBMM`, `DOBYY`, family/HIEU identifiers | identifiers and quasi-identifiers |

Structural governance rules (also validator-enforced): only role `predictor` may
be admitted; admitted variables must have reference period in
{time-invariant, Y1, R1, R2} and earliest availability no later than "after the
Round 3 interview"; each admitted entry needs a substantive justification and
leakage statement; policy membership must match the admission decision.

## 2. Registry fields

Each entry records: exact source name per panel (`source_names`), harmonized
name, definition, type, units, per-panel availability (verified against each
layout), per-panel layout (start column, width, decimals, character flag, label),
reference period, earliest availability, documented reserved codes,
transformation, role (`predictor`, `audit`, `identifier`, `survey_design`,
`outcome`, plus `cohort_definition` as a documented extension), admission,
policy membership, justification, leakage concerns, permitted uses and a
documentation reference. "Documented reserved codes" are the negative codes in
the official `VALUE` formats of the *su* file; they say what the format
permits, **not** what occurs in the data.

## 3. Documented reserved codes [VERIFIED-DOC]

From the SAS `VALUE` blocks of the three *su* files: -1 INAPPLICABLE,
-2 DETERMINED IN PREVIOUS ROUND, -7 REFUSED, -8 DK, -9 NOT ASCERTAINED,
-15 CANNOT BE COMPUTED; for a small set of job-wage fields also -10 (an hourly-wage
threshold label in all three files; a "TOP CODED" label on additional variables in
Panels 27 and 28) and -13 INITIAL WAGE IMPUTED. (The
HC-210 notice states -9 was removed and -15 added from the 2018 files; both
appear in the three panels' formats.) Expenditure variables such as `TOTEXPY1`
document -15, -9, -8, -7, -1. All reserved codes are recoded before any
arithmetic (Phase 2B), and a person out of scope in a year (-1) is never treated
as zero spending.

Documented top-coding found: age is top-coded at 85 and income variables are
top-coded (*HC-256 doc Sec. 2.5.3, 2.5.4*). [UNRESOLVED] No documentation of
top-coding of expenditure variables was found in the sections reviewed.

## 4. Leakage controls [PROPOSED]

* **Prediction date** is after the Round 3 interview (Year 2). Year-1 annual
  aggregates are therefore admitted; **Round 3 point-in-time items** (e.g.
  `RTHLTH3`, `ACTLIM3`) are excluded because they are measured after Year 2 has
  begun.
* **Priority-condition flags** (`HIBPDXY1`, ...) come from the Priority
  Conditions Enumeration, asked in full in Round 1 for everyone and later only for
  new members (*HC-256 doc Sec. 2.5.5*). The *annual* flags are built across rounds
  and Round 3 straddles the year boundary; the public documentation does not say
  whether a Round 3 report can set the first-year flag. **Phase 2B decision
  (proposed): the 14 annual flags are removed from the primary policy** and
  admitted only to the pre-specified `condition_flag_sensitivity` policy. The two
  Round 1 items (`JTPAIN1_M18`, `CHBRON1`) stay in the primary policy.
* **Retrospective first-year measurements.** First-year annual aggregates
  (expenditures, utilization, insurance summaries) are complete only after Round 3
  and Medical Provider Component follow-back. They are labelled
  `retrospective_first_year_measure` in the registry and are *not* demonstrably
  available at a historical forecast origin; the analysis is a retrospective
  common-dollar evaluation, not a real-time forecast. Only time-invariant and
  Round 1/2 items are labelled `available_at_round_1_or_2_origin_candidate`.
* **Second-year variables** and **two-year constructs** are never features.
* **Survey weights and design IDs** (`LONGWT`, `VARSTR`, `VARPSU`) are never
  features; identifiers are never features.
* **Charges** (`TOTTCHY1`, `TOTTCHY2`) are excluded: charges are not payments and
  exclude prescribed medicines.
* **Outcome-derived features**: the Year-1 expenditure fields are admitted only as
  Year-1 quantities; any feature that sums across years is prohibited.
* Preprocessing (imputation, scaling, bin edges) is fitted on development data
  only (see `research_protocol.md`).

## 5. Feature policies [PROPOSED]

| Policy | Content | Purpose |
|---|---|---|
| `primary` (54 variables) | Year-1 expenditures and payer mix, utilization, Round 1 condition items, Round 1-2 health status and function, Year-1 insurance, age, sex, census region | The proposed modeling feature set |
| `condition_flag_sensitivity` (14 variables) | `primary` plus the 14 annual first-year condition flags | Pre-specified sensitivity for the unresolved flag timing |
| `demographic_sensitivity` (65 variables) | `primary` plus socioeconomic variables (poverty, income, education, marital status, family size, employment) and the SAQ mental-health scores | Pre-specified sensitivity to measure what socioeconomic information adds |
| `fairness_audit` (8 variables) | Race, ethnicity, nativity, years in the US, language variables | Evaluation stratification only; **never** model inputs |

Notes on the proposal:

* Age, sex and region are admitted to the primary policy because they are
  standard risk-adjustment factors; *this is a proposed decision that needs
  explicit human approval*, since using sex or age in a pricing-like context
  raises different considerations than in a risk-adjustment context. The
  credit-risk project's demographic exclusion policy was **not** imported; this
  is a fresh decision for a different domain.
* Race/ethnicity are audit-only. Adding them as a predictor would be a separate,
  explicitly approved sensitivity; none is proposed here.
* The primary policy contains some linear dependencies by construction
  (`TOTEXPY1` equals the sum of its payer components; service totals overlap the
  grand total). They are harmless to tree models and are handled by
  regularization or selection for linear models.

## 6. Registry contents

### Provisional outcomes and outcome-year variables (never inputs) (14)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `TOTEXPY2` | Total health care expenditures, second year (sum of all sources of payment; payments, not charges) | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTPRVY2` | Amount paid by private insurance, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTMCRY2` | Amount paid by Medicare, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTMCDY2` | Amount paid by Medicaid, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTSLFY2` | Amount paid out of pocket by self/family, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTVAY2` | Amount paid by VA/CHAMPVA (excluding TRICARE), second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTTRIY2` | Amount paid by TRICARE, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTOFDY2` | Amount paid by other federal sources, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTSTLY2` | Amount paid by other state and local sources, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTWCPY2` | Amount paid by workers' compensation, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTOSRY2` | Amount paid by other unclassified sources, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTPTRY2` | Amount paid by private insurance plus TRICARE (TOTPRV+TOTTRI), second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTOTHY2` | Amount paid by other federal, state/local and unclassified (OFD+STL+OSR), second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |
| `TOTTCHY2` | Total charges for health care visits excluding prescribed medicines, second year | Y2 | after_year_2 | -15,-9,-8,-7,-1 |

### First-year expenditures (primary policy: admit) (19)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `TOTEXPY1` | Total health care expenditures, first year (sum of all sources of payment) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTSLFY1` | First-year amount paid out of pocket by self/family | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTMCRY1` | First-year amount paid by Medicare | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTMCDY1` | First-year amount paid by Medicaid | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTPRVY1` | First-year amount paid by private insurance | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTVAY1` | First-year amount paid by VA/CHAMPVA (excluding TRICARE) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTTRIY1` | First-year amount paid by TRICARE | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTWCPY1` | First-year amount paid by workers' compensation | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `TOTOTHY1` | First-year amount paid by other federal, state/local and unclassified sources combined | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `RXEXPY1` | First-year total prescribed-medicine expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `OBVEXPY1` | First-year total office-based provider expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `OPTEXPY1` | First-year total hospital outpatient (facility + physician) expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `ERTEXPY1` | First-year total emergency room (facility + physician) expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `IPTEXPY1` | First-year total inpatient hospital stay (facility + physician) expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `DVTEXPY1` | First-year total dental expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `HHAEXPY1` | First-year total agency home health expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `HHNEXPY1` | First-year total non-agency home health expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `VISEXPY1` | First-year total glasses/contact lens expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `OTHEXPY1` | First-year total other medical equipment/supply expenditures | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |

### First-year utilization counts (primary policy: admit) (10)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `OBTOTVY1` | Number of office-based provider visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `OBDRVY1` | Number of office-based physician visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `OPTOTVY1` | Number of hospital outpatient department provider visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `OPDRVY1` | Number of hospital outpatient department physician visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ERTOTY1` | Number of emergency room visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `IPDISY1` | Number of hospital discharges, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `IPNGTDY1` | Number of nights in hospital for discharges, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `DVTOTY1` | Number of dental care visits, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `HHTOTDY1` | Number of home health provider days, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `RXTOTY1` | Number of prescribed medicines including refills, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Chronic conditions and health status (primary policy: admit) (14)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `JTPAIN1_M18` | Joint pain in last 12 months (age 18+), Round 1 (modified 2018) | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `CHBRON1` | Chronic bronchitis in last 12 months (age 18+), Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `RTHLTH1` | Perceived health status, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `RTHLTH2` | Perceived health status, Round 2 | R2 | round_2_interview | -15,-9,-8,-7,-2,-1 |
| `MNHLTH1` | Perceived mental health status, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `MNHLTH2` | Perceived mental health status, Round 2 | R2 | round_2_interview | -15,-9,-8,-7,-2,-1 |
| `ACTLIM1` | Any limitation in work/housework/school, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `ADLHLP1` | Activities-of-daily-living help screener, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `IADLHP1` | Instrumental activities help screener, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `WLKLIM1` | Limitation in physical functioning, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `COGLIM1` | Cognitive limitations, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `SOCLIM1` | Social limitations, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `WLKDIF1` | Difficulty walking three blocks, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `MILDIF1` | Difficulty walking a mile, Round 1 | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |

### Insurance (primary policy: admit) (8)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `INSCOVY1` | Health insurance coverage indicator, first year (any private / public only / uninsured) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `UNINSY1` | Uninsured for all of the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSURCY1` | Full-year insurance coverage status, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `PRVEVY1` | Ever had private insurance during the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `MCREVY1` | Ever had Medicare during the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `MCDEVY1` | Ever had Medicaid/CHIP during the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `TRIEVY1` | Ever had TRICARE/CHAMPVA during the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSY1X` | Insured on 12/31 of the first year (edited) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Age, sex and region (primary policy: admit) (3)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `AGEY1X` | Age as of 12/31 of the first year (edited/imputed; top-coded at 85 per FYC documentation) | Y1 | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `SEX` | Sex as recorded in the survey | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `REGIONY1` | Census region as of 12/31 of the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Socioeconomic and SAQ variables (demographic-sensitivity policy only) (11)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `K6SUM2` | Kessler-6 psychological distress score (SAQ, 30 days), Round 2 | R2 | round_2_interview | -15,-9,-8,-7,-2,-1 |
| `PHQ22` | PHQ-2 depression screen score (SAQ, 2 weeks), Round 2 | R2 | round_2_interview | -15,-9,-8,-7,-2,-1 |
| `POVCATY1` | Family income as percent of poverty line (categorical), first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `POVLEVY1` | Family income as percent of poverty line (continuous), first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `FAMINCY1` | Family total income, first year (income top-coded per documentation) | Y1 | after_round_3_interview_early_year_2 | -300,-15,-9,-8,-7,-1 |
| `EDUCYR` | Years of education when first entering MEPS | time_invariant | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `HIDEG` | Highest degree when first entering MEPS | time_invariant | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `MARRYY1X` | Marital status on 12/31 of the first year (edited/imputed) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `FAMSY1` | Size of responding 12/31 family, first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `EMPST1H` | Employment status, Round 1 (imputed) | R1 | round_1_interview | -15,-9,-8,-7,-2,-1 |
| `EMPST2H` | Employment status, Round 2 (imputed) | R2 | round_2_interview | -15,-9,-8,-7,-2,-1 |

### Fairness-audit attributes (never model inputs) (8)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `RACETHX` | Race/ethnicity (edited/imputed) | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `RACEV1X` | Race (edited/imputed) | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `HISPANX` | Hispanic ethnicity (edited/imputed) | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `BORNUSA` | Person born in the US | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `YRSINUS` | Years lived in the US | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `INTVLANG` | Language the interview was completed in | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `HWELLSPK` | How well person speaks English | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `OTHLGSPK` | Speaks a language other than English at home | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |

### Excluded first-year or Round 3 variables (7)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `TOTTCHY1` | First-year total charges excluding prescribed medicines | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-1 |
| `RTHLTH3` | Perceived health status, Round 3 interview | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `MNHLTH3` | Perceived mental health status, Round 3 interview | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ACTLIM3` | Any limitation in work/housework/school, Round 3 | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `WLKLIM3` | Limitation in physical functioning, Round 3 | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `JTPAIN3_M18` | Joint pain in last 12 months, Round 3 (modified 2018) | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `CHBRON3` | Chronic bronchitis in last 12 months, Round 3 | R3 | round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Second-year population-definition variables (never features) (7)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `INSCOVY2` | Health insurance coverage indicator, second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `UNINSY2` | Uninsured for all of the second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSURCY2` | Full-year insurance coverage status, second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `PRVEVY2` | Ever had private insurance during the second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSCPYR2` | Ever in scope in the second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSCY2` | In-scope status on 12/31 of the second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `ELGRNDY2` | Eligibility status as of 12/31 of the second year | Y2 | after_year_2 | -15,-9,-8,-7,-2,-1 |

### Cohort-definition variables (12)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `PANEL` | Panel number (cohort identification) | time_invariant | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `YEARIND` | Year indicator: 1 both years, 2 first year only, 3 second year only | two_year | after_year_2 | - |
| `ALL5RDS` | In scope and data collected in all five rounds | two_year | after_year_2 | - |
| `DIED` | Died during the two-year period | two_year | after_year_2 | - |
| `INST` | Institutionalized for some time during the two years | two_year | after_year_2 | - |
| `MILITARY` | Active-duty military during the two years | two_year | after_year_2 | - |
| `ENTRSRVY` | Entered the survey after it began | two_year | after_year_2 | - |
| `LEFTUS` | Moved out of the country after the survey began | two_year | after_year_2 | - |
| `OTHER` | Other PSTATS values | two_year | after_year_2 | - |
| `INSCPYR1` | Ever in scope in the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `INSCY1` | In-scope status on 12/31 of the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ELGRNDY1` | Eligibility status as of 12/31 of the first year | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Annual condition flags with unresolved timing (`condition_flag_sensitivity`, admission `sensitivity_only`) (14)

These annual first-year "ever diagnosed" flags may incorporate Round 3 reports, which are partly in the second year; their timing relative to a forecast origin is unresolved. They are **not** in the primary policy.

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `HIBPDXY1` | Ever diagnosed with high blood pressure (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `CHDDXY1` | Coronary heart disease diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ANGIDXY1` | Angina diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `MIDXY1` | Heart attack (MI) diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `OHRTDXY1` | Other heart disease diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `STRKDXY1` | Stroke diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `EMPHDXY1` | Emphysema diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `CHOLDXY1` | High cholesterol diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `CANCERY1` | Cancer diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ARTHDXY1` | Arthritis diagnosis (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `DIABDXY1_M18` | Diabetes diagnosis, first-year file (modified 2018) | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ASTHDXY1` | Asthma diagnosis, first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `ADHDADY1` | ADHD/ADD diagnosis (ages 5-17), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |
| `BPMLDXY1` | Multiple diagnoses of high blood pressure (age 18+), first-year file | Y1 | after_round_3_interview_early_year_2 | -15,-9,-8,-7,-2,-1 |

### Identifiers and survey-design variables (never features) (15)

| Name | Definition | Period | Earliest availability | Reserved codes (documented) |
|---|---|---|---|---|
| `DUID` | Panel number + encrypted dwelling-unit identifier (household cluster for CV grouping) | not_applicable | sampling_frame | - |
| `PID` | Person number within dwelling unit | not_applicable | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `DUPERSID` | Person identifier (DUID + PID) | not_applicable | sampling_frame | - |
| `DOBMM` | Month of birth (quasi-identifier) | not_applicable | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `DOBYY` | Year of birth (quasi-identifier) | not_applicable | sampling_frame | -15,-9,-8,-7,-2,-1 |
| `FAMIDYR1` | Annual family identifier, first year | not_applicable | sampling_frame | - |
| `FAMIDYR2` | Annual family identifier, second year | not_applicable | sampling_frame | - |
| `CPSFAMY1` | CPS-like family identifier, first year | not_applicable | sampling_frame | - |
| `CPSFAMY2` | CPS-like family identifier, second year | not_applicable | sampling_frame | - |
| `HIEUIDY1` | Health insurance eligibility unit identifier, first year | not_applicable | sampling_frame | - |
| `HIEUIDY2` | Health insurance eligibility unit identifier, second year | not_applicable | sampling_frame | - |
| `LONGWT` | Longitudinal person weight (panel-specific); observed positive for every record on HC-244 and HC-252 | two_year | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `VARSTR` | Variance estimation stratum | two_year | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `VARPSU` | Variance estimation primary sampling unit | two_year | after_year_2 | -15,-9,-8,-7,-2,-1 |
| `LSAQWT` | Longitudinal SAQ weight (not used for expenditure estimands) | two_year | after_year_2 | -15,-9,-8,-7,-2,-1 |

## 7. Unresolved items

Resolved in Phase 2B: availability of every registered variable in all three
layouts; units; the reserved-code sets; cross-panel width and reserved-code
differences (Sec. 8); presence of every registered numeric field in the parsed
development files with no syntax problems.

Still unresolved:

1. Timing of the annual condition flags within Year 1 (no public documentation).
2. Round 3 interview-date window: **no interview-date variable exists in the
   layouts**, so it cannot be resolved from the public files.
3. Codebook frequencies of SAQ item non-response (not mined; not needed for the
   structural checks).
4. Whether service-type expenditure sub-totals were registered consistently across
   panels beyond name matching (names matched in all three layouts; semantics not
   re-verified).
5. Panels 24/25 variable differences if those files are approved.

## 8. Phase 2B verification of the registry against the layouts and development files

* All 142 registered variables exist, under the same name, in the layouts of
  HC-244, HC-252 and HC-257 (checked again by `structural_report`).
* **Widths differ between panels** for 21 registered variables (for example
  `TOTEXPY1`, `TOTEXPY2`, `FAMINCY1`, `POVLEVY1`); each panel is always parsed with
  its own layout (`cross_panel_layout_summary` in the registry lists them).
  Decimals and character flags agree for all.
* **Documented reserved-code sets differ** between panels for `FAMINCY1`,
  `POVLEVY1`, `K6SUM2` and `PHQ22` (HC-257 documents a different set). The
  Phase 2A parser also listed `-300` for `FAMINCY1` in HC-244: that label is a
  value-range label for an actual negative income amount, not a missing-data
  code; the parser now keeps only the documented missing-data codes
  {-15, -9, -8, -7, -2, -1} and the registry was regenerated.
* In the development files `FAMINCY1` and `POVLEVY1` contain a few negative
  values that are not reserved codes (negative income is legitimate); they must
  not be recoded to missing.
* Character-type fields (family and eligibility-unit identifiers) are not
  numeric and are excluded from numeric tracking.
* New per-variable fields: `information_timing`, `forecast_origin_status`
  (`available_at_round_1_or_2_origin_candidate`, `retrospective_first_year_measure`,
  `timing_unresolved`, `not_applicable`) and `retrospective_update_risk`.

## 9. Phase 2C: frozen policies

The registry status is now `frozen`. Verified counts: primary 54; demographic
ablation (age, sex, region removed as a block) 51; `no_prior_year_expenditure`
(every first-year dollar variable removed, utilization counts kept) 35;
`demographic_sensitivity` 65; `condition_flag_sensitivity` 68 (primary plus the 14
condition flags). Fairness-audit variables are never model inputs.
