# Data Provenance

Status as of Phase 2A (documentation retrieved **2026-12-02T18:46:55Z**):

* **Verified documentation** - facts read from the official AHRQ MEPS pages and
  file documentation listed below. These are statements about what AHRQ
  documents, not about what the data contain.
* **Proposed decisions** - design choices awaiting human approval; nothing here
  is FROZEN.
* **Observed counts** - **none.** Person-level records have not been opened,
  parsed, summarized or inspected. Every sample size below is the *documented*
  value copied from the official documentation.

Machine-readable counterparts: `configs/data_sources.json` (sources, URLs,
pins), `configs/data_manifest.json` (first-retrieval record),
`configs/research_design_proposal.json`.

## 1. Verified sources (documentation read)

| Item | Value |
|---|---|
| Publisher | Agency for Healthcare Research and Quality (AHRQ), Medical Expenditure Panel Survey (MEPS), Household Component longitudinal files |
| Catalog | <https://meps.ahrq.gov/mepsweb/data_stats/download_data_files.jsp> |
| Detail pages | `https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-xxx` |
| Documentation retrieval time | 2026-12-02T18:46:55Z (`data/raw/meps/docs/DOCS_RETRIEVED_AT.txt`, git-ignored copy) |
| Archive retrieval times | 2026-12-02T19:12:46Z / 19:12:53Z / 19:13:00Z (HC-244 / HC-252 / HC-257) |

### Approved candidate files (downloaded; archives only)

| ID | Title (catalog) | Panel | Reference years | Release | Documented N | Both years (YEARIND=1) | All 5 rounds (ALL5RDS=1) |
|---|---|---|---|---|---|---|---|
| HC-244 | MEPS Panel 26 Longitudinal Data File | 26 | 2021-2022 | 2024-09-27 | 6,741 | 6,579 | 6,295 |
| HC-252 | MEPS Panel 27 Longitudinal Data File | 27 | 2022-2023 | 2025-09-26 | 8,292 | 8,109 | 7,812 |
| HC-257 | MEPS Panel 28 Longitudinal Data File | 28 | 2023-2024 | 2026-09-18 | 8,872 | 8,709 | 8,389 |

All three IDs exist with the documented titles and panels; none was substituted.
Documented variable counts: 2,737 / 2,648 / 2,837; record lengths 7,756 / 7,499 /
8,141. Population: U.S. civilian noninstitutionalized persons in the survey
population for all or part of the two-year period. Release formats listed on the
detail pages: ASCII with SAS, SPSS, Stata and R programming statements, SAS
transport, SAS V9, XLSX and Stata. **Only the ASCII archive and its documentation
were retrieved.**

Documented counts are **not** observed counts. As a file-size consistency check
only (ZIP central-directory metadata, no member opened): uncompressed member size
equals (documented record length + 2) x documented N exactly for all three files
(e.g. 7,758 x 6,741 = 52,296,678), i.e. consistent with fixed-width records
terminated by a two-byte line ending. This is arithmetic on file metadata, not an
inspection of any record, and does not replace the Phase 2B structural checks.

### Documentation inconsistencies recorded

* HC-244 and HC-252 documentation Table 2 carries a column header "N=6,078". The
  cell contents are consistent with each file's own N (6,741 and 8,292), so this is
  treated as a documentation typo. Phase 2B must not rely on 6,078.
* AHRQ's price-index guidance attributes PCE-Health to BLS in one passage and to
  BEA elsewhere; BEA is used in this project (see `evaluation_design.md`).
* **No revision history, errata or checksum list** was found on the pages
  reviewed. Absence of evidence is recorded as such; the retrieval date is the
  only version identifier available.

### Candidates proposed for approval (not downloaded)

| ID | Why proposed | Status |
|---|---|---|
| HC-225 (Panel 24, 2019-2020) | needed only for the strictly calendar-separated design C | `download_authorized: false` |
| HC-234 (Panel 25, 2020-2021) | optional additional development/sensitivity panel | `download_authorized: false` |
| HC-036 (1996-2024 pooled linkage file) | needed only if pooling Panels 24+ with earlier panels for variance | `download_authorized: false` |

The acquisition utility refuses to fetch an unauthorized source even if named.

## 2. Terms of use, citation and license

Verified text (HC-244 / HC-252 / HC-257 documentation, Sec. A "Data Use
Agreement"; same for all three):

* Individual identifiers have been removed; under sections 308(d) and 903(c) of
  the Public Health Service Act, the data "may not be used for any purpose other
  than for the purpose for which they were supplied"; any effort to determine the
  identity of reported cases is prohibited by law.
* Use only for statistical reporting and analysis; inadvertent identification
  must be reported to AHRQ and no use made of it; **no linkage** with
  individually identifiable records from data sets other than MEPS or the
  National Health Interview Survey (and MEPS-NHIS linkage only inside AHRQ/NCHS/Census
  data centers).
* Use of the data signifies agreement to the above.
* **Citation request:** cite AHRQ and the Medical Expenditure Panel Survey as the
  data source in publications or research based on the data.

The AHRQ copyright page (last revised 2011-01-19) states that material published
by AHRQ is in the public domain and requests citation of AHRQ and MEPS.

**License position.** No open-source or Creative Commons license is assigned to
the data. The Data Use Agreement above governs use. The repository's MIT license
covers repository code and prose only, **not** the data, and the data are not
redistributed through this repository.

Suggested attribution used in this project's documents: "Agency for Healthcare
Research and Quality, Medical Expenditure Panel Survey (MEPS) Household Component
Longitudinal Data Files HC-244, HC-252 and HC-257, public use files, retrieved
2026-12-02." The year/version wording should be revisited before any publication.

## 3. Acquisition record

* Downloaded under `data/raw/meps/h244|h252|h257/` (git-ignored; mode 0600):
  `h###dat.zip`, `h###su.txt` (SAS programming statements), `h###ru.txt` (R
  statements), `h###cb.pdf` (codebook) and `h###doc.pdf` (documentation).
* Documentation copies (HTML/text of catalog, detail, price-index, weights and
  data-use pages, plus the HC-225/HC-234 documentation read for the design
  comparison) are in `data/raw/meps/docs/` (git-ignored). **No HC-225 or HC-234
  data archive exists locally.**
* SHA-256, byte size and ZIP member metadata (name, uncompressed size, CRC-32)
  of each archive are in `configs/data_manifest.json` and pinned in
  `configs/data_sources.json`. Archive members were listed from the ZIP central
  directory in Phase 2A; **no `.dat` member was extracted or opened in Phase 2A.**
* Checksums are **trust-on-first-use**: AHRQ publishes no checksums on the pages
  reviewed, so the pins record what was received on 2026-12-02 and detect later
  change, not original authenticity. A hash mismatch on a later run is an error,
  not an overwrite.
* Retrieval used HTTPS to `meps.ahrq.gov` only, with host and path allow-listing,
  redirect checks, atomic writes, size caps and idempotent verification
  (`healthcare_cost.data.acquisition`; tests use synthetic fixtures only).

### 3a. Phase 2B: development extraction and the sealed holdout

* Every pinned artifact (15) was re-hashed and matched before anything was
  extracted. SHA-256 of all 75 documentation copies is recorded in
  `configs/documentation_checksums.json`; the copies of the per-file artifacts are
  byte-identical to the pinned downloads.
* Roles are in `configs/data_sources.json`: HC-244 and HC-252 `development`,
  HC-257 `holdout`, HC-225/HC-234/HC-036 `candidate_not_approved`. Access is
  **default deny**: a grant is issued per source and purpose (`extract`,
  `parse`), a holdout source can never be authorized, extraction and parsing
  require a grant, and a person-level record class has a redacted `repr`.
* HC-244 and HC-252 were extracted (mode 0600, size and CRC-32 matched to the
  archive metadata) to the git-ignored `data/processed/meps_dev/` and parsed
  twice with identical canonical digests. **HC-257 remains in its downloaded
  archive: not listed, extracted, parsed or opened.** The report records the
  archive hash and modification time, the absence of any extracted file, and
  denial probes.
* The structural report holds aggregate diagnostics only; none of the following was
  computed: outcome means or medians, expenditure quantiles, outcome variance,
  high-cost prevalence, expenditure concentration, outcome correlations,
  predictor-outcome relationships, outcome distributions, model performance,
  group-level expenditure comparisons or the prevalence of zero expenditure.

### 3b. External series: price index

`configs/price_index.json` records the BEA series, source URLs, SHA-256 of the
downloaded file, retrieval time, the AHRQ cross-check and the vintage warning
(BEA revises these series). BEA states its data may be reproduced; the MEPS terms
are unchanged and no license is assigned to MEPS data. Raw BEA files are in
`data/raw/price_index/` (git-ignored).

## 4. Variable registry

`configs/variable_registry.json` (142 variables, status `proposed_not_frozen`)
was built from the **official SAS layout** files (names, positions, labels) and
cross-checked against all three panels. It contains no record-level values.
Default admission is `exclude`; see `variable_dictionary.md`.

## 5. Handling rules

* Raw files live only in `data/raw/`; derived observation-level tables only in
  `data/processed/`. Both are git-ignored apart from placeholders.
* Person-level predictions, scores and model binaries go to `artifacts/`
  (git-ignored).
* Only public-use data are in scope. No employer data, proprietary data or
  protected health information (PHI); no credentials, paid APIs or external
  cloud resources.
* Do not link these files with individually identifiable records from any other
  data set; do not attempt re-identification.
* The final holdout (HC-257) must not be inspected before the frozen protocol is
  approved; neither Phase 2A nor Phase 2B extracted, listed, parsed or opened it.
* The repository must never contain raw data, extracts or row-level tables;
  `tests/test_phase2a_governance.py` enforces ignore patterns, absence of data
  file types and absence of personal absolute paths.

## 6. Tiers of statements in this document

| Tier | Content |
|---|---|
| Verified documentation | Sections 1 and 2 (read on 2026-12-02) |
| Proposed decisions | design choices and candidate downloads (Sec. 1 tables; `cohort_design.md`) |
| Unresolved | revision history; checksum provenance beyond first retrieval; observed counts; reserved-code usage in expenditure fields |
| Phase 2B (done) | documented and observed structure reconciled on the development panels only (`reports/structural_verification.md`) |
| Frozen | **none** |

## 7. Phase 2C provenance additions

The frozen specification records SHA-256 values for the registry, data sources,
price-index configuration, documentation checksums, data manifest, structural
report, aggregate cohort counts, synthetic inference validation, the proposed
specification and `requirements.lock`. HC-257 remains sealed; no holdout record
was extracted, parsed or inspected.

## 8. Phase 8A compliance review and attribution (2026-12-07)

The data-use terms were re-read from the public AHRQ documentation pages for HC-244,
HC-252 and HC-257 (documentation only; no records). The terms in section 2 are
unchanged. The tracked tree and its git history were scanned for forbidden file
types, person-level or identifier-like strings, credentials, e-mail addresses and
personal absolute paths; see `reports/phase8a_publication_audit.json`. Dataset
references, the suggested citation and the two-regime licensing summary are in
`data_use_and_citation.md`.

Status correction: the statements above that HC-257 "remains sealed" were true when
written. HC-257 predictors were accessed during the Phase 7B attempts and its outcomes
were read once in the final evaluation; see `execution_governance_and_recovery.md`.
