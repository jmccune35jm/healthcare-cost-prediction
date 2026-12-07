"""Final holdout protocol (Phase 7A): preparation, freeze and a guarded executor.

Phase 7A never opens the sealed holdout.  This package contains the protocol
constants (:mod:`spec`), the two-stage holdout frame builder (:mod:`frame`), the
final fitted-procedure reconstruction (:mod:`fit`), the evaluation (:mod:`evaluate`),
the authorization guard and execution gate (:mod:`guard`), the receipts and lifecycle
(:mod:`receipts`), the single authorized workflow (:mod:`executor`) and a synthetic
end-to-end validation (:mod:`synthetic_validation`).  Everything is exercised on
synthetic data only.
"""
