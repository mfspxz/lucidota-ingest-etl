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
| `Cargo.lock` packages (stanzas) | 454 | 729 | +275 |
| New crates pulled in (unique names) | — | 225 | +225 |
| Downloaded `.crate` bytes (new subtree) | — | 42.1 MiB (44,141,488 B) | +42.1 MiB |

Dependency-tree notes (from the lock diff, verified):

- `lancedb =0.41.0` exact; the lock diff is purely additive — every
  pre-existing package keeps its exact version, no bumps, no
  removals (verified by (name, version) stanza diff, base `54831aa`
  vs this branch: 275 added stanzas, 0 removed).
- Of the +275 stanzas: 225 truly-new crate names (235 stanzas) +
  37 pre-existing names that gain a second version line (+40
  stanzas). The second lines are the arrow **58** line (12 crates:
  `arrow`, `arrow-array`, `arrow-buffer`, `arrow-data`,
  `arrow-schema`, `arrow-arith`, `arrow-cast`, `arrow-ipc`,
  `arrow-ord`, `arrow-row`, `arrow-select`, `arrow-string`), the
  `jiff` 1.x line (5 crates), `phf` 0.12/0.13 (4 crates), the
  `windows-*` 0.100 line (6 crates), plus `hashbrown` 0.12.3/0.14.5,
  `atoi` 2.0.0, `bitflags` 1.3.2, `comfy-table` 7.2.2, `indexmap`
  1.9.3, `num-bigint` 0.4.8, `rand`/`rand_core` 0.9.5,
  `strum`/`strum_macros` 0.28.0. No pre-existing version was
  replaced — the workspace's pinned lines all still resolve.
- The subtree carries a second Arrow line: arrow **58.4.2**
  (lancedb's line) alongside the workspace's pinned arrow
  **=60.1.0** (D6). Both compile; the workspace's arrow-60 IPC
  path and this crate's arrow-58 LanceDB path never share a
  `RecordBatch` type (see `src/lib.rs`).
- The subtree includes DataFusion 54.2.0 + the `lance-*` 14.0.2
  crates (22 `lance` crates) — the bulk of the weight. No
  cloud/remote/embedding features are enabled (lancedb default
  features are empty upstream); the measured cost is the
  local-embedded minimum.
- The 42.1 MiB is the sum of the 274 downloaded `.crate` files for
  the added stanzas (`~/.cargo/registry/cache/`), the 275th stanza
  being `etl-lancedb` itself (a workspace path member, no `.crate`).
  Largest: `jieba-rs` 4.6 MiB, `icu_segmenter` 4.3 MiB, `lance`
  3.3 MiB, `icu_segmenter_data` 3.0 MiB, `fst` 1.5 MiB,
  `lance-index` 1.4 MiB, `lancedb` 0.9 MiB.

## Verdict

TBD after measurement — default vs feature-gated (default off),
E6-style: if the cost is large, the mirror stays feature-gated.
