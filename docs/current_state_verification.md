# Current-state governance verification

## The historical failure

`python -m healthcare_cost.governance.amendment_integrity` (the Phase 2D verifier of the
amendment-001 *proposal*) reports one failed check, `no_additional_freeze_tag`. It lists
the tags that exist beyond `research-spec-v1`:

- `research-spec-v1-amendment-001` (Phase 2E, approval of amendment 001)
- `research-spec-v1-amendment-002` (Phase 4A, approval of amendment 002)
- `model-development-protocol-v1` (Phase 4A)
- `predictive-uncertainty-protocol-v1` (Phase 5A)
- `financial-risk-protocol-v1` (Phase 6, after the first version of this note)

## Diagnosis

This is a **historical checkpoint assertion**, not a current integrity failure. At the
proposal checkpoint `research-spec-v1` was the only tag, so the assertion held. Approving
the amendment itself created a second tag, so the assertion could not hold afterwards,
and it has not held since. Every tag in the list was created by an explicit, human-
authorized phase step and is bound to a governing record.

The historical verifier is therefore left **unmodified, enabled and reproducible**. Its
failure is expected; nothing is bypassed, and no frozen record or existing tag was
changed or moved.

## The current-state verifier

`python -m healthcare_cost.governance.current_state verify` answers the question the
historical check cannot: *is the repository's tag set exactly the set of explicitly
authorized tags, unmoved, annotated, and bound to their governing records?* It

1. runs the historical verifier unchanged and requires that its **only** failure is
   exactly `no_additional_freeze_tag` and that the extra tags it names equal the
   authorized subsequent tags (any other failure, or any unlisted tag, is a failure);
2. checks the tag set against `configs/authorized_subsequent_tags.json`: names,
   annotated tags, pinned commits unmoved, ancestry of `HEAD`, and the governing record
   (file hash) of each tag;
3. runs the current approved-amendment and frozen-protocol verifiers.

`configs/authorized_subsequent_tags.json` carries its own canonical digest. A tag that is
not in it is unauthorized. Creating, moving or deleting a tag requires a new
human-reviewed authorization and a new registry record. Tags are ordinary unsigned
annotated local tags; no cryptographic signing is claimed.

## The Phase 6 tag

`financial-risk-protocol-v1` is listed as a self-referential entry: the tag's own commit
contains the registry that lists it, so its commit cannot be pinned in the same commit.
It is instead pinned by its governing protocol verifier (tag content equals the frozen
protocol file and digest). While the protocol is not yet frozen, the tag is tolerated as
absent.
