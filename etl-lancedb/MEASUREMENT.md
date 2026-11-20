# E3 gate: LanceDB Rust-SDK binary-size cost (measured)

Date: 2026-11-19. Lane E3, CHIMNEY 10/10 Wave E. Worktree
`ingest-etl-chimney10x-e3`, branch `chimney-10x-e3`, base `54831aa`.

R5 §3 left this gate open: the ~120 MB figure is a macOS arm64
native binary measurement, and the Rust link cost was unknown —
"measure before adopting". This file is the measurement.

## Method

- **Binaries:** `chimney` (the single consolidated binary) and
  `etl-load-embeddings` (the loader binary), debug profile, built
  with the exact workspace commands (`cargo build --workspace`,
  then `cargo build --workspace --features
  etl-load-embeddings/lancedb`). Same box, same toolchain
  (rustc 1.99.0), same source tree — the ONLY difference is the
  `lancedb` feature. Debug, not release: a release workspace build
  recompiles the DuckDB C++ core in release mode (~2 h on this box)
  and the debug delta already decides the gate (see the verdict).
- **Dependency tree:** `Cargo.lock` package count before/after
  (base lock vs post-E3 lock), `cargo tree -p etl-lancedb` for the
  subtree, and the downloaded `.crate` bytes for the new packages.
- **Disk:** `target/debug/deps` rlib size for the LanceDB subtree
  (informational — link cost is what the gate measures, rlib size
  is the compile cost).

## Numbers

(Filled after the builds land — see the lane report for the
provenance of each number.)

| Measurement | Without LanceDB | With LanceDB (`lancedb` feature) | Delta |
|---|---|---|---|
| `chimney` debug binary | TBD | TBD | TBD |
| `etl-load-embeddings` debug binary | TBD | TBD | TBD |
| `Cargo.lock` packages | 454 | TBD | TBD |
| New crates pulled in (unique) | — | TBD | TBD |
| Downloaded `.crate` bytes (new subtree) | — | TBD | TBD |

Dependency-tree notes (from the lock diff, verified):

- `lancedb =0.41.0` exact; the lock diff is purely additive — every
  pre-existing package keeps its exact version, no bumps, no
  removals.
- The subtree carries a second Arrow line: arrow **58.4.2**
  (lancedb's line) alongside the workspace's pinned arrow
  **=60.1.0** (D6). Both compile; the workspace's arrow-60 IPC
  path and this crate's arrow-58 LanceDB path never share a
  `RecordBatch` type (see `src/lib.rs`).
- The subtree includes DataFusion 54.2.0 + the `lance-*` 14.0.2
  crates — the bulk of the weight. No cloud/remote/embedding
  features are enabled (lancedb default features are empty
  upstream); the measured cost is the local-embedded minimum.

## Verdict

TBD after measurement — default vs feature-gated (default off),
E6-style: if the cost is large, the mirror stays feature-gated.
