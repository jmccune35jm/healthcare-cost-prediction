# Proposed amendment 002 (for human decision; NOT approved, NOT in force)

**Status: PROPOSED.** This document is a request for a decision. It changes nothing:
`research-spec-v1` (digest `114f2a42…0846`), amendment 001 (digest `d47fe154…d8f`) and
the frozen inference modules are untouched. The model-development protocol
(`configs/model_development_protocol_v1.json`) stays `PROPOSED`, and real-data fitting
(Phase 4B) stays blocked, until you either approve these items, choose the
frozen-compatible alternative, or tell me to change them.

## Why a decision is needed

The frozen specification pre-registers four things that Phase 4A would otherwise have
to reinterpret. Each is a *material* change to what an H1 to H3 result means on the
sealed holdout, so none can be settled by an implementation default.

| ID | Frozen text | What the protocol draft does instead | Why it was drafted that way |
|---|---|---|---|
| U1 | H3: candidate M4 (one gradient-boosting family) against the traditional winner (best of OLS, Tweedie, two-part) | Candidate: nested-selected nonlinear model (HGB or random forest). Comparator: nested-selected *actuarial* model (Tweedie or two-part). The frozen wording is computed as a labelled variant. | Your Phase 4A brief specified H3 as "nested nonlinear vs nested actuarial". It differs from the frozen text in both arms (RF allowed; OLS excluded from the comparator). |
| U2 | Tweedie power chosen on development-CV *deviance*; one common power reused for all comparisons | Power (1.1, 1.5, 1.9) is a hyperparameter selected jointly with alpha on inner-validation MSE (equivalently RMSE). Deviances are never compared across powers; the common *evaluation* deviance uses power 1.5. | Your brief fixes the grid at power x alpha with the frozen RMSE-based selection rule; deviances at different powers are not comparable. |
| U3 | Candidate families M0 to M4 only | Adds `RandomForestRegressor` (nonlinear roster) and ridge (descriptive, outside every selection set). Ridge never competes for selection and never replaces OLS as the H2 comparator. | Your brief lists both families. |
| U4 | H1: "the same model class fitted with the reduced policy" | Primary: the *same selection procedure* is run independently under the reduced policy (family and hyperparameters re-selected). Variant: reduced policy forced to the model class the primary procedure chose in the same outer fold. | Prior-year information may change which class is best; forcing the class mixes two effects. |

Smaller clarifications (not blocking, disclosed):

* U5 preprocessing refinements (distinct structural and ordinary missingness; log1p-only
  dollar and count inputs for log-link models; deterministic redundancy pruning).
* U6 sensitivity B (Panel 26 to Panel 27) uses the protocol-defined inner-fold seed
  `20261202015`, because the frozen rule defines inner seeds for outer folds 0 to 4 only.
* U7 Phase 3 prose "within one dollar" is corrected in
  `docs/phase4a_eda_reconciliation.md` (the EDA outputs are not edited).

## Options

**Option A (recommended): approve U1 to U4 as drafted.** The protocol can then be
frozen, subject to your review of the remaining synthetic evidence. Final H1 to H3
inference on HC-257 would test the *nested procedures* defined in the protocol; the
frozen-wording variants stay as secondary descriptive contrasts. Cost: the confirmatory
estimand changes from "one pre-named model" to "a pre-specified selection procedure",
and a new amendment record, digest, tag and approval file are required (the amendment
001 process).

**Option B: frozen-compatible protocol.** Drop RF and ridge from every scenario (the
nonlinear roster becomes HGB only), define H3 as HGB against the traditional winner
(OLS, Tweedie or two-part, nested), define H1 as the same model class, and choose the
Tweedie power from development-CV deviance with one common power. The frozen text is
then followed literally, no amendment is needed for U1 to U4, and the primary run is
about 78% cheaper (random forest alone is about 78% of the primary-scenario runtime in the
synthetic benchmark). The Phase 4A code supports this with roster changes in
`spec.py` plus a protocol rebuild; the Tweedie-power rule (U2) would need a small code
change (select the power on pooled inner-validation deviance within each alpha).

**Option C: mixed.** Approve some of U1 to U4 and not others; tell me which.

## What I will not do without your decision

* I will not freeze the protocol, create the tag `model-development-protocol-v1`,
  create `configs/phase4b_authorization.json`, or fit any model on real records.
* I will not start Phase 4B.
