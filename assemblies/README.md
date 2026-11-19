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

## Provenance

Snapshotted 2026-11-19 from `~/workspace/organelle/factory/jobs/`
(`etl-wire-phase-1,3,4,5,6,7,8,9,10,11,12,13,14,15`, `etl-wire-epic`).
Phase-2 is not referenced by any workspace member and was not vendored.
If the factory regenerates an assembly, re-vendor it the same way and
re-apply the two path rewrites above. The factory originals remain the
source of truth for the main worktree.
