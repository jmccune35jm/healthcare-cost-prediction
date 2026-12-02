# Data Provenance

Status: **PROVISIONAL. No data have been downloaded, opened, inspected,
summarized or modeled.** Everything below is a record of the *proposal*, not of
verified facts.

## Proposed source

| Item | Value | Verification status |
|---|---|---|
| Publisher | Agency for Healthcare Research and Quality (AHRQ), Medical Expenditure Panel Survey (MEPS) | named in the research brief; not yet checked against the catalog |
| Official catalog | <https://meps.ahrq.gov/mepsweb/data_stats/download_data_files.jsp> | not yet opened |

## Proposed files and partition

The identifiers, panel numbers and calendar spans below are **as stated in the
Phase 1 research brief** and have not been checked against the catalog or
documentation.

| Proposed role | File (as proposed) | Panel / years (as proposed) | Status |
|---|---|---|---|
| Development | HC-244 | Panel 26, 2021-2022 | unverified |
| Validation | HC-252 | Panel 27, 2022-2023 | unverified |
| Final temporal holdout | HC-257 | Panel 28, 2023-2024 | unverified (including whether the file exists in the proposed form) |

The role assignment is **provisional** until Phase 2 verifies eligibility, timing,
cohort independence, household clustering, survey design, variable harmonization
and expenditure definitions. No substitute dataset may be used without explicit
approval.

## Explicitly not yet established

The following are **not asserted anywhere in this repository** and must be taken
from primary documentation in Phase 2:

* Licensing, terms of use, redistribution and citation requirements.
* Variable names, codings, reserved/negative codes and their meanings.
* Sample counts, response and attrition rates.
* Definitions of expenditure measures (what is included, payer sources,
  nominal-dollar basis, any top-coding or imputation).
* Survey weight, stratum and PSU variable definitions and their panel-specific
  applicability.
* File format, size, checksums and release/revision dates.

## Phase 2 provenance record (to be completed)

For each file, record at retrieval time: access date; exact download URL;
documentation, codebook and any errata versions consulted; file size and SHA-256
checksum; the text or link of the terms of use in force; the recommended citation.
Store this in this document (or a linked file) and commit it; never commit the
data themselves.

## Handling rules

* Raw files live only in `data/raw/`; derived observation-level tables only in
  `data/processed/`. Both directories are git-ignored apart from a placeholder.
* Person-level predictions, scores and model binaries go to `artifacts/`, which is
  git-ignored.
* Only public-use data are in scope. No employer data, proprietary data or
  protected health information (PHI) will be used; there are no credentials,
  paid APIs or external cloud resources in this project.
* Repository code and documentation are MIT-licensed (see `LICENSE`). **That
  licence does not extend to MEPS data**, whose terms are separate and pending
  verification; data must not be redistributed through this repository.
