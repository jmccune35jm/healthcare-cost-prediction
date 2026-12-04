# Phase 4A: disposition of the Phase 3 proposed decisions (P3-01 to P3-10)

Phase 3 was approved as the Phase 4A checkpoint (`542d868`), together with the
following *principles* (the human reviewer's wording, condensed): a mandatory
historical-expenditure ranking comparator; rank-based secondary metrics; fold-local
preprocessing; household-grouped primary CV; PSU-grouped sensitivity; no complete-case
primary modeling; variable-specific missingness handling; explicit
accounting-redundancy diagnostics; preservation of extreme legitimate expenditures;
an unweighted primary training objective; and a separate survey-weighted evaluation.

Every other element of `docs/phase3_proposed_decisions.md` is treated as **not
approved**. The table gives, for each item, the disposition, what Phase 4A actually did,
and whether it touches a frozen item. Nothing here changes `research-spec-v1`,
amendment 001, a frozen threshold, the primary feature policy or an exclusion rule.

| ID | Phase 3 proposal (short) | Disposition | What Phase 4A implemented | Frozen item touched? |
|---|---|---|---|---|
| P3-01 | Prior-year ranking and high-cost persistence as mandatory comparators | **Approved principle; implemented** | M1 persistence benchmark in every scenario; H4 compares the nested overall model with the TOTEXPY1 ranking (top 5% primary, 1% and 10% sensitivities) next to perfect-hindsight and random-expectation bounds. High-cost persistence rates stay Phase 3 descriptive references (not recomputed). | No |
| P3-02 | Report persistent versus emerging high-cost persons separately | **Not approved; not implemented** | Nothing. Deferred to the review decision; it is a pure reporting addition and can be added to Phase 4B diagnostics without touching any frozen item if approved. | No |
| P3-03 | Zero-inflation- and tail-aware candidates beside direct approaches | **Only the part already inside the frozen families** | The frozen two-part (logistic x Gamma) and Tweedie families are the zero- and tail-aware candidates; selection uses training-fold evidence only (nested CV). No further family is added *for this reason*. RF and ridge are separate proposals (U3 in `docs/research_spec_amendment_002_proposal.md`). | No (see U3) |
| P3-04 | Rank-based, scale-free metrics next to squared error; no Pearson headline | **Approved principle; implemented** | Spearman correlation, capture shares and Tweedie deviance (power 1.5, floor $1) are secondary metrics; RMSE stays primary; Pearson correlation is never reported as a headline. | No |
| P3-05 | All preprocessing inside the training fold; distinct structural and item-missing states; no complete-case | **Approved principle; implemented** | `FoldPreprocessor` is fitted on training rows only (inner folds and, separately, the outer refit); structural (-1/-2) and ordinary missing (-7/-8/-9/-15/-99) are separate levels or indicators; legitimate negative income is a value; rare and unseen levels are pooled and counted; no complete-case step exists. Predictors absent from a panel are structurally missing there (code -2). Two refinements are recorded as U5 and U6. | No |
| P3-06 | Model-specific treatment of exact redundancy; no change to frozen variable lists | **Approved principle (explicit diagnostics); implemented** | Linear and log-link pipelines remove the exact service-type dependence deterministically and record every dropped column per fold; OLS records rank and condition number; variable lists are unchanged. The Phase 3 wording "within $1" is corrected in `docs/phase4a_eda_reconciliation.md` (U7). | No |
| P3-07 | Group resampling by household; weighted results descriptive | **Approved principle; implemented** | Primary CV is 5 x 3 household-grouped (the frozen rule); sensitivity A is PSU-grouped. | No |
| P3-08 | Keep thresholds; flag $100,000 as low-count; report counts | **Not approved as a flag; counts are reported by construction** | Thresholds are unchanged ($25k/$50k/$100k, `>=`). Every high-cost summary carries its event count (`n_events`), so low counts are visible; no low-count language or rule was added. | No |
| P3-09 | Weighted and unweighted results side by side; weighting is not a composition effect | **Approved principle; implemented** | Training is unweighted; sensitivity F evaluates stored predictions on the same primary B/C rows both ways. The decomposition was re-derived on matched cohorts (panel aggregation +7.83, weighting -1,292.58) in `docs/phase4a_eda_reconciliation.md`. | No |
| P3-10 | Audit-only variables, minimum cell size, no need interpretation | **Not approved as a new rule; frozen status preserved** | Audit variables stay excluded from every feature policy (the runner refuses the audit policy as a feature set). No audit or fairness analysis is run in Phase 4A. | No |

## What requires human approval before Phase 4B

The Phase 3 items above do **not** require an amendment. Four *protocol* choices made in
Phase 4A do depart from the frozen specification text (U1 to U4: H3 candidate and
comparator, Tweedie power selection, the added RF and ridge families, and the H1
operationalization). They are listed with options in
`docs/research_spec_amendment_002_proposal.md`. Because they change what H1 and H3
mean for the eventual holdout analysis, the protocol is left **PROPOSED** and is not
frozen.
