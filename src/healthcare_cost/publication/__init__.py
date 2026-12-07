"""Phase 8A publication-readiness tooling (no scientific procedure, no data access).

* :mod:`healthcare_cost.publication.acceptance` binds the accepted scientific record
  (results, protocols, recovery protocols, manifests, receipt-chain head, source
  identities) into one digest-carrying manifest and re-verifies it.
* :mod:`healthcare_cost.publication.audit` reviews the tracked repository for
  publication-sensitive content and checks notebooks, figures and ignore rules.

Neither module opens, parses or summarizes any HC-257 record, fits or evaluates any
model, or runs any simulation.  They read committed files, git metadata and (when
present) the receipt files of the completed local run.
"""
