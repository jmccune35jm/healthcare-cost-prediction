# Specification amendment 002 (APPROVED)

Status: **APPROVED** on 2026-12-04 by the project owner's written human-review decision
(Option C, mixed approval of the Phase 4A proposal). The authoritative record is
`configs/amendments/research_spec_v1_amendment_002.json`; this page summarizes it. The
approval identity is not cryptographically verified and no signature is claimed (the
annotated tag `research-spec-v1-amendment-002` is an ordinary unsigned tag).

Linked, unchanged records: `research-spec-v1` (digest `114f2a42…0846`), approved
amendment 001 (digest `d47fe154…d8f`), the Phase 4A proposal
[`research_spec_amendment_002_proposal.md`](research_spec_amendment_002_proposal.md)
(commit `361c8c7`) and the proposed protocol digest `97ce6be5…e6a1`.

## Resolutions

| ID | Decision |
|---|---|
| U1 | Confirmatory H3 = nested-selected nonlinear (random forest, HGB) against nested-selected actuarial (two-part, Tweedie); both selection levels inside the training partition. The original frozen comparison is a descriptive sensitivity. The confirmatory family stays H1-H4. |
| U2 | Tweedie power and alpha selected jointly on inner-validation MSE over the 12-configuration grid; deviance at power 1.5 with the $1 floor in deviance only; the fitting power is not an independently validated distributional parameter. |
| U3 | Random forest and ridge approved. Random forest is eligible for the nonlinear and overall rosters; ridge is a descriptive benchmark outside every roster; OLS remains the H2 comparator. |
| U4 | H1 = independent nested selection of the same predefined traditional procedure (OLS, Tweedie, two-part) under the 54-variable and 35-variable policies on identical observations and folds; incremental predictive value of access to expenditure information, not a causal effect. The same-model-class comparison is a descriptive sensitivity. |

## Additional revisions

* **R1** primary selection objective and primary development metric: person-pooled MSE /
  RMSE (equal-panel MSE and RMSE become secondary); relative tie tolerance 1e-6 with the
  simplicity rule unchanged.
* **R2** the ten- and eight-source residual reconciliation is accepted; rounding is a
  possible explanation only, the cause is unresolved; official values unchanged.
* **R3** failure policy is per training partition (no global family removal); an
  incomplete family is labelled incomplete and not scored on a subset; failures never
  become mean predictions.
* **R4** restricted-roster (no random forest) sensitivities are approved and labelled;
  the Panel 26 to Panel 27 evaluation keeps the complete primary roster and uses Panel 26
  only for every choice.
* **R5** scope: development-only modeling after the protocol freeze; no holdout access,
  final holdout evaluation, distribution fitting, calibration development or portfolio
  simulation.
* **R6** everything else (cohorts, estimand A, fold seeds, thresholds, budget, amendment
  001, frozen inference modules) is unchanged.
