# Vendored factory assemblies (chimney-10x W1 build fix)

The 15 organelle-factory assemblies this workspace depends on are vendored
here as source snapshots (`Cargo.toml` + `src/` only — no `target/`,
`Cargo.lock`, `receipt.json`, `cas/`, or `dedup_store.db`).

## Why vendored

The factory originals live at
`~/workspace/organelle/factory/jobs/<job>/assembly/` and hardcode an
absolute path dep on the MAIN worktree:

```toml
organelle-contracts = { path = "/home/hatch/workspace/ingest-etl/organelle-contracts" }
```

That makes this branch unbuildable: the workspace's own
`organelle-contracts` member and the main worktree's copy collide in the
lockfile ("package collision in the lockfile"). Editing the shared factory
files is not an option — they are outside this repo, unversioned, and the
main worktree's build depends on them pointing at the main worktree.

## What changed in the vendored copies

Only the two path deps in each `Cargo.toml` (mechanical, relative):

- `organelle-contracts` → `../../organelle-contracts` (this worktree)
- `organelle-core` → `../../../organelle/core` (shared, non-colliding)

All `src/` files are byte-identical to the factory originals. Package
names/versions are unchanged, so dependent crates needed only a path
change (`../../organelle/factory/jobs/<job>/assembly` →
`../assemblies/<job>`).

## A3 divergence (2026-11-19, chimney-10x lane A3 — dead weight)

The vendored `src/` files are NO LONGER byte-identical to the factory
originals: 30 build warnings lived in the vendored assemblies (dead
imports, never-mutated `let mut`, discarded values, two dead items),
and lane A3 fixed them in place. Behaviour is unchanged in every case
(the fixes delete unused imports/dead code or rename discarded
bindings with a leading underscore). If the factory regenerates an
assembly, re-vendor it the same way AND re-apply the fixes below for
that assembly (or fix the factory template so the warnings stop being
generated).

Per-file fixes (all warning-driven, no behaviour change):

- `etl-wire-phase-3/src/u4.rs`: dropped unused `serde_json::json`
  import; deleted never-constructed private `DedupState`; renamed
  discarded `is_duplicate` to `_is_duplicate` (the detection result
  was computed but never read — the unit still runs the queries and
  passes the doc through, exactly as before).
- `etl-wire-phase-9/src/u5.rs`: dropped unused `serde_json::Value`.
- `etl-wire-phase-6/src/u3.rs`: dropped unused `Triple`, `State`,
  `EvidenceAnchor`, `EntityMention` imports (tests import their own);
  `let mut extraction` → `let extraction`; deleted unused `verbs`
  array (no text is available in `Extraction` to apply it to). The
  test module's own import was trimmed the same way (`Triple`,
  `State`, `EvidenceAnchor` unused there too — test-profile warning).
- `etl-wire-phase-6/src/u2.rs`: trimmed the test module's import to
  `Extraction` only (`EntityMention`, `Triple`, `State`,
  `EvidenceAnchor` unused — test-profile warning).
- `etl-wire-phase-6/src/u4.rs`: dropped top-level `EvidenceAnchor`,
  moved into the test module (tests use it).
- `etl-wire-phase-13/src/u3.rs`: dropped top-level `Stage`, moved
  into the test module.
- `etl-wire-phase-11/src/u7.rs`: dropped top-level `json`, moved
  into the test module.
- `etl-wire-phase-11/src/u2.rs`: `let mut batch` → `let batch`.
- `etl-wire-phase-11/src/u4.rs`: renamed discarded AIMD `state` to
  `_state` (the window update is computed but never read — the unit
  still computes it and passes the batch through, exactly as before).
- `etl-wire-phase-10/src/u4.rs`: dropped unused `stable_id`.
- `etl-wire-phase-8/src/u3.rs`: dropped top-level `EvidenceAnchor`
  and `State`; `State` moved into the test module (tests use it).
- `etl-wire-phase-8/src/u4.rs`: dropped top-level `EvidenceAnchor`,
  moved into the test module; `let mut processed_triple` →
  `let processed_triple`.
- `etl-wire-epic/src/u1.rs`: dropped top-level `sha2::{Digest,
  Sha256}`, moved into the test module.
- `etl-wire-epic/src/u2.rs`: dropped unused `EvidenceAnchor`,
  `serde_json::{json, Value}`; deleted never-called private
  `parse_provenance` (the `TimestampProvenanceType` enum it returned
  is still used by `execute`, so nothing else changed).
- `etl-wire-epic/src/u4.rs`: dropped unused `State` (tests import
  their own).
- `etl-wire-epic/src/u9.rs`: dropped unused `serde_json::Value`.
- `etl-wire-phase-15/src/u6.rs`: dropped unused `stable_id`;
  `let docs_json = ...` → `let _ = ...` (the serialization — and
  its `?` error propagation — still runs; only the binding is gone).
- `etl-wire-phase-14/src/u1.rs`: dropped top-level `stable_id`,
  moved into the test module.
- `etl-wire-phase-14/src/u7.rs`: dropped top-level `serde_json::Value`,
  moved into the test module.

## Provenance

Snapshotted 2026-11-19 from `~/workspace/organelle/factory/jobs/`
(`etl-wire-phase-1,3,4,5,6,7,8,9,10,11,12,13,14,15`, `etl-wire-epic`).
Phase-2 is not referenced by any workspace member and was not vendored.
If the factory regenerates an assembly, re-vendor it the same way and
re-apply the two path rewrites above. The factory originals remain the
source of truth for the main worktree.
