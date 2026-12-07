# Data use, attribution and licensing

Status: **Phase 8A supplemental**, reviewed 2026-12-07. This is a compliance
summary written by the project author, not legal advice. It adds to, and does not
replace, `data_provenance.md` section 2.

## Two separate licensing regimes

| Material | Terms |
|---|---|
| Code, configuration and prose written for this repository | **MIT License** (`LICENSE`, copyright 2026 Joseph McCune) |
| AHRQ MEPS public-use data (HC-244, HC-252, HC-257) | **Not** covered by the MIT license. No open license is assigned to the data. Use is governed by the AHRQ data use agreement in the official documentation. The data are not redistributed here. |

## What the AHRQ data use agreement requires (documentation Section A)

Re-read from the three public documentation pages on 2026-12-07 (documentation
pages only; no data records were read for this review):

* The data are released under sections 308(d) and 903(c) of the Public Health
  Service Act and may not be used for any purpose other than statistical reporting
  and analysis; any effort to determine the identity of reported cases is
  prohibited.
* Inadvertent identification must be reported to AHRQ and no use made of it.
* No linkage with individually identifiable records from data sets other than MEPS or
  the National Health Interview Survey.
* Use of the data signifies agreement. AHRQ requests that publications cite AHRQ and
  MEPS as the data source.

## How this project complies

* **No redistribution.** The repository contains no raw files, extracts, person-level
  tables, person-level predictions, serialized fitted models, or sealed prediction
  files. `data/`, `artifacts/`, model binaries and person-level outputs are
  git-ignored; the publication audit (`reports/phase8a_publication_audit.json`)
  checks the tracked tree and history for forbidden file types.
* **Aggregates only.** Reports contain aggregates under the project's small-cell
  rule. The final holdout report passed the disclosure audit.
* **No linkage and no re-identification** were attempted.
* **Purpose.** Statistical analysis of expenditure prediction and aggregate risk.
* **Hashes are not data.** Governance files record SHA-256 digests of the archives
  and the extracted file. They identify the AHRQ files; they are not derived
  person-level information.

## Dataset references

Each file is a public-use MEPS Household Component longitudinal data file,
retrieved from the AHRQ MEPS web site on 2026-12-02 (UTC).

| Dataset | Title | Panel and years | Documentation released | Role in this project |
|---|---|---|---|---|
| HC-244 | MEPS Panel 26 Longitudinal Data File | Panel 26, 2021–2022 | September 2024 | development |
| HC-252 | MEPS Panel 27 Longitudinal Data File | Panel 27, 2022–2023 | September 2025 | development |
| HC-257 | MEPS Panel 28 Longitudinal Data File | Panel 28, 2023–2024 | September 2026 | final holdout |

Suggested citation wording for derived work:

> Agency for Healthcare Research and Quality. Medical Expenditure Panel Survey
> (MEPS), Household Component Longitudinal Data Files HC-244 (Panel 26), HC-252
> (Panel 27) and HC-257 (Panel 28), public-use files. Rockville, MD: Agency for
> Healthcare Research and Quality. Data retrieved 2026-12-02 from
> https://meps.ahrq.gov/. Analyses in this repository are the author's own and have
> not been reviewed or endorsed by AHRQ.

Author-supplied bibliographic wording (publisher address, release months) should be
confirmed against the AHRQ pages by whoever publishes; AHRQ's own pages are the
authoritative source for the preferred citation form.

## Items for human review before any publication

* The governance files name the approver and carry approval statements; they are
  intentionally part of the record.
* The git author identity of every commit is a GitHub no-reply address (domain and
  count only are recorded in the audit).
* The HC-257 archive and extracted-member digests appear in governance files and in
  the acceptance manifest.
* The data cannot be relicensed through this repository: anyone who reproduces this
  work must obtain the files from AHRQ and accept its terms.
