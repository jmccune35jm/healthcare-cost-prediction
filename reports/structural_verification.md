# Structural Verification Report (Phase 2B)

**Status:** STRUCTURAL AGGREGATE DIAGNOSTICS ONLY - NOT EXPLORATORY ANALYSIS

Generated 2026-12-02T20:09:40Z. This report contains **aggregate diagnostics only**: counts, set sizes, pass/fail flags and, for accounting identities, a maximum absolute discrepancy. It contains no person-level record, identifier or array, and no substantive statistic of any outcome.

## 1. Scope

* Authorized for extraction and parsing: HC-244, HC-252
* Sealed (not extracted, not parsed): HC-257
* Deliberately **not computed**: outcome mean or median; expenditure quantiles; outcome variance; high-cost prevalence; expenditure concentration; outcome correlations; predictor-outcome relationships; outcome distribution plots; model performance; group-level expenditure comparisons; zero-expenditure prevalence.

## 2. Checksum preflight

15 pinned artifacts re-hashed; all match: **True**; mismatches: none.

Documentation copies checksummed: 75 files (tree digest `8775bc74617928da...`). Agreement with pinned per-file artifacts: HC-244/h244cb.pdf identical_to_pinned_artifact, HC-244/h244doc.pdf identical_to_pinned_artifact, HC-244/h244ru.txt identical_to_pinned_artifact, HC-244/h244su.txt identical_to_pinned_artifact, HC-252/h252cb.pdf identical_to_pinned_artifact, HC-252/h252doc.pdf identical_to_pinned_artifact, HC-252/h252ru.txt identical_to_pinned_artifact, HC-252/h252su.txt identical_to_pinned_artifact, HC-257/h257cb.pdf identical_to_pinned_artifact, HC-257/h257doc.pdf identical_to_pinned_artifact, HC-257/h257ru.txt identical_to_pinned_artifact, HC-257/h257su.txt identical_to_pinned_artifact.

## 3. Extraction and file format

| Source | Size = manifest | CRC-32 = manifest | Records | CRLF | LF | Unterminated final | Malformed |
|---|---|---|---|---|---|---|---|
| HC-244 | True | True | 6741 | 6741 | 0 | 0 | 0 |
| HC-252 | True | True | 8292 | 8292 | 0 | 0 | 0 |

* HC-244: 2737 fields syntax-scanned per record (26 character fields, 147 numeric fields tracked for reserved codes); problem counts: none.
* HC-252: 2648 fields syntax-scanned per record (26 character fields, 147 numeric fields tracked for reserved codes); problem counts: none.

Deterministic parsing (two independent passes, canonical parsed values): HC-244 identical=True (142 fields), HC-252 identical=True (142 fields).

## 4. Record counts versus documentation

| Source | Quantity | Documented | Observed | Equal |
|---|---|---|---|---|
| HC-244 | YEARIND=1 | 6579 | 6579 | True |
| HC-244 | ALL5RDS=1 | 6295 | 6295 | True |
| HC-244 | DIED=1 | 155 | 155 | True |
| HC-244 | INST=1 | 21 | 21 | True |
| HC-244 | MILITARY=1 | 11 | 11 | True |
| HC-244 | ENTRSRVY=1 | 236 | 236 | True |
| HC-244 | LEFTUS=1 | 13 | 13 | True |
| HC-244 | OTHER=1 | 20 | 20 | True |
| HC-244 | records_on_file | 6741 | 6741 | True |
| HC-252 | YEARIND=1 | 8109 | 8109 | True |
| HC-252 | ALL5RDS=1 | 7812 | 7812 | True |
| HC-252 | DIED=1 | 149 | 149 | True |
| HC-252 | INST=1 | 31 | 31 | True |
| HC-252 | MILITARY=1 | 20 | 20 | True |
| HC-252 | ENTRSRVY=1 | 241 | 241 | True |
| HC-252 | LEFTUS=1 | 24 | 24 | True |
| HC-252 | OTHER=1 | 24 | 24 | True |
| HC-252 | records_on_file | 8292 | 8292 | True |

## 5. Identifiers and households

| Source | DUPERSID unique | Persons | Duplicated (DUID,PID) | ID problems | PANEL values | DATAYEARY2 values | Households | Households with >1 (VARSTR,VARPSU) | Households spanning YEARIND groups |
|---|---|---|---|---|---|---|---|---|---|
| HC-244 | True | 6741 | 0 | none | 26 | -001,2022 | 3374 | 0 | 116 |
| HC-252 | True | 8292 | 0 | none | 27 | -001,2023 | 4050 | 0 | 131 |

* HC-244 household size distribution (members per household): {'1': 1568, '2': 992, '3': 348, '4': 277, '5': 124, '6': 48, '7': 13, '8': 1, '9': 1, '10': 1, '11': 1}
* HC-252 household size distribution (members per household): {'1': 1898, '2': 1097, '3': 420, '4': 377, '5': 166, '6': 62, '7': 18, '8': 6, '9': 4, '10': 2}

Cross-panel structure: duid_values_in_both_panels = 0; dupersid_values_in_both_panels = 0; strata_shared_by_both_panels = 105; stratum_psu_pairs_shared_by_both_panels = 256; strata_only_in_first_panel = 0; strata_only_in_second_panel = 0.

key = (panel, DUID) as text; collisions across panels are impossible by construction, but recurrence of the same real household in two panels cannot be tested with the public identifiers.

## 6. Eligibility structure (counts only)

| Rule | HC-244 | HC-252 |
|---|---|---|
| R0_all_records | 6741 | 8292 |
| R1_positive_longwt | 6741 | 8292 |
| R2_both_years | 6579 | 8109 |
| R3_both_years_positive_weight | 6579 | 8109 |
| R4_all_five_rounds | 6295 | 7812 |
| R5_both_years_no_death | 6512 | 8048 |
| R6_documented_all5_or_died_nonentrant | 6446 | 7957 |
| R7_documented_all5_or_died_in_both_years | 6362 | 7873 |

LONGWT class by YEARIND and ALL5RDS (record counts):

**HC-244**

| YEARIND | ALL5RDS | LONGWT>0 | LONGWT=0 | reserved/negative | unparseable |
|---|---|---|---|---|
| 1 / ALL5RDS=0 | 284 | 0 | 0 | 0 |
| 1 / ALL5RDS=1 | 6295 | 0 | 0 | 0 |
| 2 / ALL5RDS=0 | 109 | 0 | 0 | 0 |
| 3 / ALL5RDS=0 | 53 | 0 | 0 | 0 |

**HC-252**

| YEARIND | ALL5RDS | LONGWT>0 | LONGWT=0 | reserved/negative | unparseable |
|---|---|---|---|---|
| 1 / ALL5RDS=0 | 297 | 0 | 0 | 0 |
| 1 / ALL5RDS=1 | 7812 | 0 | 0 | 0 |
| 2 / ALL5RDS=0 | 117 | 0 | 0 | 0 |
| 3 / ALL5RDS=0 | 66 | 0 | 0 | 0 |

Weight population totals (millions; design diagnostic, not an outcome):

| Source | Sum of LONGWT (millions) by group | Documented ALL5RDS=1 estimate (millions) |
|---|---|---|
| HC-244 | {'positive_longwt': '337.023', 'positive_longwt_and_all5rds': '311.540', 'positive_longwt_and_yearind1': '329.214'} | 311.5 |
| HC-252 | {'positive_longwt': '338.597', 'positive_longwt_and_all5rds': '316.722', 'positive_longwt_and_yearind1': '330.551'} | 316.7 |

Private-coverage flags among YEARIND=1 records (coverage structure for the secondary-outcome population definition; not an expenditure statistic):

* HC-244: {'PRVEVY1=1|PRVEVY2=1': 3717, 'PRVEVY1=1|PRVEVY2=2': 151, 'PRVEVY1=2|PRVEVY2=1': 168, 'PRVEVY1=2|PRVEVY2=2': 2543}
* HC-252: {'PRVEVY1=1|PRVEVY2=1': 4486, 'PRVEVY1=1|PRVEVY2=2': 200, 'PRVEVY1=2|PRVEVY2=1': 275, 'PRVEVY1=2|PRVEVY2=2': 3148}

## 7. Outcome applicability and accounting identities

Applicability = records whose field carries no documented reserved code; this does not separate zero from positive values.

| Source | Field | Applicable | Reserved codes (counts) | Undocumented negatives | Unparseable |
|---|---|---|---|---|---|
| HC-244 | TOTEXPY1 | 6688 | {'-1': 53} | 0 | 0 |
| HC-244 | TOTEXPY2 | 6632 | {'-1': 109} | 0 | 0 |
| HC-244 | TOTPRVY1 | 6688 | {'-1': 53} | 0 | 0 |
| HC-244 | TOTPRVY2 | 6632 | {'-1': 109} | 0 | 0 |
| HC-252 | TOTEXPY1 | 8226 | {'-1': 66} | 0 | 0 |
| HC-252 | TOTEXPY2 | 8175 | {'-1': 117} | 0 | 0 |
| HC-252 | TOTPRVY1 | 8226 | {'-1': 66} | 0 | 0 |
| HC-252 | TOTPRVY2 | 8175 | {'-1': 117} | 0 | 0 |

Applicability of the totals by YEARIND group:

**HC-244**

| Field | YEARIND | Counts |
|---|---|
| TOTEXPY1 / YEARIND=1 | {'applicable': 6579} |
| TOTEXPY1 / YEARIND=2 | {'applicable': 109} |
| TOTEXPY1 / YEARIND=3 | {'reserved:-1': 53} |
| TOTEXPY2 / YEARIND=1 | {'applicable': 6579} |
| TOTEXPY2 / YEARIND=2 | {'reserved:-1': 109} |
| TOTEXPY2 / YEARIND=3 | {'applicable': 53} |

**HC-252**

| Field | YEARIND | Counts |
|---|---|
| TOTEXPY1 / YEARIND=1 | {'applicable': 8109} |
| TOTEXPY1 / YEARIND=2 | {'applicable': 117} |
| TOTEXPY1 / YEARIND=3 | {'reserved:-1': 66} |
| TOTEXPY2 / YEARIND=1 | {'applicable': 8109} |
| TOTEXPY2 / YEARIND=2 | {'reserved:-1': 117} |
| TOTEXPY2 / YEARIND=3 | {'applicable': 66} |

Accounting identities (aggregate discrepancy diagnostics only):

| Source | Identity | Checked | All reserved (skipped) | Mixed applicability | Records with discrepancy | Abs discrepancy > $1 | Max abs discrepancy ($) |
|---|---|---|---|---|---|---|---|
| HC-244 | TOTEXP_equals_sum_of_ten_sources_Y1 | 6688 | 53 | 0 | 1357 | 112 | 4 |
| HC-244 | TOTPTR_equals_PRV_plus_TRI_Y1 | 6688 | 53 | 0 | 0 | 0 | 0 |
| HC-244 | TOTOTH_equals_OFD_plus_STL_plus_OSR_Y1 | 6688 | 53 | 0 | 0 | 0 | 0 |
| HC-244 | TOTEXP_equals_sum_of_ten_sources_Y2 | 6632 | 109 | 0 | 1408 | 139 | 4 |
| HC-244 | TOTPTR_equals_PRV_plus_TRI_Y2 | 6632 | 109 | 0 | 0 | 0 | 0 |
| HC-244 | TOTOTH_equals_OFD_plus_STL_plus_OSR_Y2 | 6632 | 109 | 0 | 0 | 0 | 0 |
| HC-252 | TOTEXP_equals_sum_of_ten_sources_Y1 | 8226 | 66 | 0 | 1644 | 166 | 4 |
| HC-252 | TOTPTR_equals_PRV_plus_TRI_Y1 | 8226 | 66 | 0 | 0 | 0 | 0 |
| HC-252 | TOTOTH_equals_OFD_plus_STL_plus_OSR_Y1 | 8226 | 66 | 0 | 0 | 0 | 0 |
| HC-252 | TOTEXP_equals_sum_of_ten_sources_Y2 | 8175 | 117 | 0 | 1568 | 173 | 3 |
| HC-252 | TOTPTR_equals_PRV_plus_TRI_Y2 | 8175 | 117 | 0 | 0 | 0 | 0 |
| HC-252 | TOTOTH_equals_OFD_plus_STL_plus_OSR_Y2 | 8175 | 117 | 0 | 0 | 0 | 0 |

## 8. Survey design structure (counts)

| Source | Group | Strata | PSUs | Strata with 1 PSU | with 2 | with 3+ |
|---|---|---|---|---|---|---|
| HC-244 | positive_longwt | 105 | 363 | 1 | 29 | 75 |
| HC-244 | primary_candidate_yearind1_positive_longwt | 105 | 363 | 1 | 29 | 75 |
| HC-244 | all5rds_positive_longwt | 105 | 363 | 1 | 29 | 75 |
| HC-252 | positive_longwt | 105 | 257 | 0 | 68 | 37 |
| HC-252 | primary_candidate_yearind1_positive_longwt | 105 | 257 | 0 | 68 | 37 |
| HC-252 | all5rds_positive_longwt | 105 | 257 | 0 | 68 | 37 |
| pooled | primary candidate (YEARIND=1, LONGWT>0) | 105 | 364 | 0 | 30 | 75 |

## 9. Layout and harmonization checks (documentation only)

Year digits in Y1/Y2 variable labels versus the panel's calendar years: HC-244: {'checked': 1449, 'mismatched': 0, 'no_year_token': 142}, HC-252: {'checked': 1447, 'mismatched': 0, 'no_year_token': 142}, HC-257: {'checked': 1445, 'mismatched': 0, 'no_year_token': 141}.

Registered variables checked across HC-244/HC-252/HC-257: 142; missing in some panel: 0; width differs: 21; decimals differ: 0; character flag differs: 0; documented reserved codes differ: 4.

* documented reserved codes for FAMINCY1: {'HC-244': [-1], 'HC-252': [-1], 'HC-257': [-15, -9, -8, -7, -1]}
* documented reserved codes for K6SUM2: {'HC-244': [-15, -9, -8, -7, -2, -1], 'HC-252': [-15, -9, -8, -7, -2, -1], 'HC-257': [-15, -1]}
* documented reserved codes for PHQ22: {'HC-244': [-15, -9, -8, -7, -2, -1], 'HC-252': [-15, -9, -8, -7, -2, -1], 'HC-257': [-15, -1]}
* documented reserved codes for POVLEVY1: {'HC-244': [-1], 'HC-252': [-1], 'HC-257': [-15, -9, -8, -7, -2, -1]}

Variables whose field width differs between panels (same name; parsed with each panel's own layout): CANCERY1, CHBRON1, ERTEXPY1, FAMINCY1, HHNEXPY1, IPNGTDY1, MILDIF1, OBDRVY1, OPTOTVY1, POVLEVY1, RXEXPY1, TOTEXPY1, TOTEXPY2, TOTMCDY1, TOTMCDY2, TOTOFDY2, TOTOTHY1, TOTSLFY1, TOTTRIY1, VISEXPY1, WLKDIF1.

## 10. Holdout seal

**HC-257** (holdout)

* archive SHA-256 and size match the Phase 2A pin: True / True
* archive last modified 2026-12-02T19:13:00Z (first retrieved 2026-12-02T19:13:00Z)
* extracted data-like files: none; extracted directories: none
* member listing this phase: False; extraction: False; records parsed: 0
* access probes: {'authorize_holdout': 'denied: SealedHoldoutError', 'grant_extract': 'denied: SealedHoldoutError', 'grant_parse': 'denied: SealedHoldoutError'}

Privacy scan: {'identifier_values_found_in_report': 0}.

