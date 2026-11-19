# E6 eval: SQLite CTEs vs LadybugDB for deep traversal

Date: 2026-11-19. Lane E6, CHIMNEY 10/10 Wave E. Worktree
`ingest-etl-chimney10x-e6`, branch `chimney-10x-e6`.

> **Verdict: SQLite CTEs win the eval on breadth (123 of 135 query
> pairs, 91%); LadybugDB wins the deep-traversal tail (12 pairs,
> 9%) by up to 294×. LadybugDB is an OPTIONAL backend
> (feature-gated, default off) — the CTE backend stays the
> default. The backend exists because the tail win is real and
> large, not because it wins in general. Full numbers in
> `EVAL-2026-11-19.json` (270 cases, every one matching the BFS
> oracle exactly).**

## The question

Does deep traversal over the entity/edge graph need more than SQLite
recursive CTEs? The eval measures it, three ways, on the same fixture
graphs: a Rust BFS oracle (ground truth), SQLite recursive CTEs, and
LadybugDB (Kuzu fork) Cypher. Every case asserts exact equality with
the oracle — a backend that is fast but wrong fails the eval outright.

## Method

- **Fixtures** (`src/fixture.rs`): deterministic xorshift64 graphs.
  S = 500 nodes / ~2,050 edges, M = 5,000 / ~25,300, L = 50,000 /
  ~250,300. Each has 3 planted chains (12 nodes, head→tail exactly
  11 hops — chain nodes carry NO random edges, so no shortcut
  exists) plus one hub (25 / 250 / 2,500 mass edges at S/M/L). Chain heads
  probe narrow-deep traversal; the hub probes wide-shallow fan-out.
  Edge states are deterministic by index (60% proven, 30% claimed,
  10% unknown).
- **Cases per size per backend**: 40 neighbourhood (depths 1, 2, 3,
  5, 8 × seeds chain0/chain1/chain2/hub × proven true/false) + 4
  shortest-path (chain head→tail × 3, hub→chain0-tail) + 1 load =
  45; 270 cases total across S/M/L × both backends. Neighbourhood
  semantics are identical across all three
  implementations: nodes other than the seed reachable within
  1..=k hops; the seed is excluded even via cycles; proven-only
  traverses only `Some(Proven)` edges.
- **Timing**: 1 warmup + 3 timed runs, median reported (min/max in
  the JSON). Wall time per case; the LadybugDB arm also records the
  engine's own exec/compile split and the connection-creation
  overhead (median over 50 creations).
- **SQLite side, competent form**: materialized undirected `adj`
  table + `(src, state)` index; recursive CTE with `UNION` (dedupes
  node–depth pairs — O(nodes × depths) rows, not path enumeration).
  Single-threaded, in-memory.
- **LadybugDB side, competent form**: in-memory DB, 256 MiB buffer
  pool, 1 thread, 120 s query timeout; bulk `COPY FROM CSV` load.
  Neighbourhoods use the `SHORTEST` recursive type (BFS, not WALK
  path enumeration — see below); proven-only uses the recursive
  comprehension filter, which prunes during expansion.
- **Conditions**: run on the shared lane box (4 CPUs, 8 GiB RAM)
  with five other lanes building concurrently; load average ~11
  during parts of the run. Medians are the signal; min/max spreads
  reflect load noise. Both arms run back-to-back in one process,
  so the comparison is under the same conditions. The recorded run
  took 983 s wall (S+M+L, both backends); the L CTE arm dominates
  it (the 84.5 s hub shortest path alone, × 4 runs).

## Cypher shapes (source-verified, not Neo4j lore)

LadybugDB is a Kuzu fork. The query shapes were verified against the
bundled grammar (`lbug-0.22.3/lbug-src/src/antlr4/Cypher.g4`) before
the engine was built, then confirmed empirically by the smoke test:

- There is **no `shortestPath()` function**. Shortest path is the
  `SHORTEST` recursive type *inside* the brackets:
  `[:Cooccurs* SHORTEST 1..12]`. There is no path-level
  `p = SHORTEST (...)` rule in this grammar.
- Neighbourhoods use `SHORTEST` (BFS: one shortest path per
  destination). The plain WALK form `-[*1..k]-` enumerates *paths*,
  which explodes combinatorially from a hub at depth 5–8 — using it
  for a reachability query would measure the path enumerator, not
  the traversal.
- Proven-only uses the recursive comprehension
  `* SHORTEST 1..k (r, m | WHERE r.state = 'proven')`
  (`iC_RecursiveComprehension`). The `ALL(r IN relationships(p)
  WHERE ...)` form exists in this engine but would pay the WALK
  enumeration cost, so it is not used.
- Empty CSV fields land as NULL: `DEFAULT_CSV_NULL_STRINGS = {""}`
  (`src/include/common/constants.h:140`). Contract-loaded edges
  (no state) are NULL-state in the engine, and NULL fails the
  proven predicate — unknown is not proven. Confirmed empirically
  by `copy_null_state_observed` in the smoke test
  (`COPY empty state field lands as: Null(String)`).

## Numbers

Recorded run 2026-11-19T17:31:04Z, 270 cases, **every case matching
the BFS oracle exactly** (a faster wrong answer would have failed
the eval). Medians of 3 timed runs after 1 warmup. Full per-case
medians/min/max in `EVAL-2026-11-19.json`.

Headline figures (median ms):

| size | query | SQLite CTE | LadybugDB | winner |
|------|-------|-----------|-----------|--------|
| S | load (500n / 2,059e) | 28.7 | 575.9 | CTE 20× |
| M | load (5,000n / 25,281e) | 411.6 | 3,289.5 | CTE 8× |
| L | load (50,000n / 252,473e) | 6,619.0 | 75,700.4 | CTE 11× |
| L | neighbourhood, chain head, any depth | 0.0–0.2 | 25–243 | CTE 100–1000× |
| L | neighbourhood k=3, hub | 4,312.0 | 3,192.9 | LadybugDB 1.4× |
| L | neighbourhood k=5, hub | 18,396.4 | 4,974.5 | LadybugDB 3.7× |
| L | neighbourhood k=8, hub | 41,512.2 | 5,046.7 | LadybugDB 8.2× |
| L | shortest path, chain pair (11 hops) | 0.4 | ~200 | CTE ~500× |
| L | shortest path, hub→tail (2 hops) | 84,523.2 | 287.3 | LadybugDB 294× |
| M | shortest path, hub→tail (4 hops) | 1,940.4 | 245.3 | LadybugDB 7.9× |
| S | shortest path, hub→tail (3 hops) | 90.3 | 33.1 | LadybugDB 2.7× |

Tally over 135 query pairs: **CTE wins 123 (91%), LadybugDB wins
12 (9%)**. LadybugDB's 12 wins are all hub-seed deep/wide cases
(k≥5 at M/L, k=3 hub at L, k=8 hub proven-only at S) plus the three
mass-crossing shortest paths. CTE wins everything else: all loads,
all chain walks (0.1–0.4 ms at every size), all shallow queries,
all S/M hub queries at k≤3.

Why the split is structural, not noise:

- **CTE cost is O(nodes × depths) rows.** The recursive CTE
  enumerates (node, depth) pairs with B-tree dedupe. From a hub at
  depth 8 over 50k nodes that is ~200k rows — 41.5 s. From a chain
  head it is a handful of rows — 0.1 ms. The cost tracks the
  reachable set, and the reachable set from a hub at depth 5+ is
  the whole graph.
- **LadybugDB cost is a fixed floor plus BFS.** Every query pays
  ~9–14 ms of compile (parse + bind + plan, constant across
  sizes) plus an exec floor that grows with graph size (~8 ms at S,
  ~15 ms at M, ~150–200 ms at L even for an 11-hop chain path —
  the SHORTEST machinery's per-query setup scales with the graph).
  Connection creation is negligible (median 11.7 µs over 50
  creations). Once the traversal itself dominates (hub at depth
  5+), the BFS is flat: ~5 s at L whether k=5 or k=8, while the
  CTE grows 18 s → 41 s.
- **Load is the surprise**: COPY bulk load is 8–20× *slower* than
  the CTE's individual INSERTs (L: 75.7 s vs 6.6 s; ~4k rows/s vs
  ~121k rows/s). The debug engine's COPY + CSR index build is
  expensive. A release build would narrow this — but the eval
  measures debug-vs-debug, and the load deficit is part of the
  verdict as measured.

## Verdict reasoning

The brief's decision rule: if SQLite CTEs win or tie, LadybugDB
stays OPTIONAL. CTEs win 123/135 pairs — the eval is not close on
breadth. So **LadybugDB is optional (feature `ladybug`, default
off); the CTE backend is the default.** No code change was needed
for the decision: the crate was built feature-gated from the
start, and the eval confirms that shape.

The 12 LadybugDB wins are the reason the backend exists at all:
deep/wide traversal at scale is exactly where the CTE's row
enumeration breaks down (84.5 s for one shortest path at L), and
LadybugDB answers the same query in 287 ms. Any workload that
routinely crosses the mass at depth 5+ wants the opt-in backend;
everything else — loads, shallow queries, chain walks, small
graphs — is faster on CTEs, without a 2.5-hour C++ build, a 4 GB
build tree, and a link-time strip workaround.

Caveat on the absolute numbers: both engines are debug builds
(`-O0`). A release build would change absolute times on both sides
(LadybugDB's load deficit and per-query floor would likely shrink
most). The verdict rests on the *shapes* — CTE cost tracking the
reachable set vs BFS flatness — which are structural, not
optimization artifacts. A release re-run is future work, not a
reason to delay the verdict.

## Pin record

- `lbug =0.22.3` (crates.io, 2026-11-06; latest 0.22.x at lane time).
  R5 had verified only 0.22.1; 0.22.3 was chosen after confirming it
  exists and builds.
- Built from the bundled C++ sources (`LBUG_BUILD_FROM_SOURCE=1`,
  enforced by `.cargo/config.toml` `[env]` + the `etl-graph`
  `build.rs` fail-closed gate). `lbug::get_library_source()` reports
  `"source"` (asserted by the smoke test); no prebuilt archive was
  downloaded. Network stubs on PATH during the build recorded zero
  fetch attempts.
- Storage version of the linked engine: **49** (smoke test output,
  `lbug 0.22.3 source-built, storage version 49`).
- Extensions: **none used, none vendored**. Traversal needs no
  extension; `INSTALL` is tripwired by test (`no_query_installs_an_extension`).
  The `algo` extension was deliberately not vendored (its contents
  were unverified per R5 §1). See `vendor/README.md` for the
  vendoring procedure if a future lane needs `vector`/`fts`.

## Build notes (reproduce it)

- The C++ core is 1,061 translation units. `cargo` forces
  `NUM_JOBS=1` into build scripts when `CARGO_BUILD_JOBS=1`, so the
  cmake inner build is capped at `-j1` through cargo (verified via
  `/proc/<cmake>/environ`: the cmake crate also skips `--parallel`
  when it detects cargo's jobserver). At `-j1` the build measures
  ~4 objects/min — about 4 hours. The lane build used a manual
  `cmake --build <OUT_DIR>/build --config Debug --parallel 2` step
  (same command the build script runs, plus `--parallel 2`),
  outside cargo, then re-ran cargo with `CARGO_BUILD_JOBS=1` — the
  build script found all targets up to date and proceeded. Every
  cargo invocation in this lane carries `CARGO_BUILD_JOBS=1`; the
  manual cmake step is the documented exception, and it is why the
  build took ~2h20m instead of ~4 hours.
- Build time (this lane): C++ core ~2h20m wall across two manual
  runs (96 min to 778/1061 objects, then a session kill, then
  43 min to completion — the build is incremental, the restart
  resumed cleanly). The Rust side links in seconds once the C++
  is built.
- Disk: the `lbug` build tree is 4.1 GB under
  `target/debug/build/lbug-*/out/` (1,097 objects + the stripped
  749 MB archive + the shared lib). The debug archive itself was
  2.83 GB before stripping.
- **Link OOM (read this before rebuilding)**: the `lbug` crate
  links `liblbug.a` with `--whole-archive`. With debug info, the
  2.83 GB archive OOM-kills the link on an 8 GB box (rustc SIGKILL
  during the `lbug` lib link). The lane fix: `objcopy
  --strip-debug` on the built archive (2.83 GB → 749 MB, all 1,076
  members intact, symbols kept) before running cargo — the build
  script then finds all targets up to date and the link fits in
  RAM. A clean rebuild on a small box needs the same strip step
  (or a bigger box, or `-g0` on the C++ configure — which would
  require rebuilding all 1,061 TUs). This is a property of the
  `lbug` crate's whole-archive link, not of `etl-graph`.

## Caveats

- **Random-graph diameter**: at M/L the random mass has diameter
  ~4–5 hops, so hub neighbourhoods at depth 5+ saturate to the whole
  graph. The depth probe is the planted chains (exact 11-hop
  head→tail), not the hub depths.
- **Load noise**: medians under a loaded box; absolute numbers are
  not reproducible to the millisecond, but the ratios and the
  scaling shape are.
- **In-memory only**: the LadybugDB backend opens in-memory
  databases. File-backed persistence needs a storage-version
  migration story (formats churn across minors per R5) and is out
  of scope for E6.
- **Upstream wart**: `lbug`'s `QueryResult` iterator contains a
  `value.try_into().unwrap()`. This crate only projects scalar
  STRING/INT64 columns it defined, so the conversion cannot fail on
  its queries. Fixing it means forking `lbug` — out of scope.
- **Fixture rehearsal (superseded)**: an earlier rehearsal run used
  a fixture draft in which chain nodes carried random edges; every
  chain distance collapsed to 2–4 hops and the fixture probed
  whole-graph BFS, not deep traversal. The fixture was fixed (chain
  nodes carry no random edges; each chain attaches to the mass at
  exactly one end) and the rehearsal numbers were discarded. The
  numbers in this document are from the fixed fixture only.
- **CTE rehearsal signal (fixed fixture, S+M, CTE arm only,
  2026-11-19, preview — not the record)**: the CTE arm at M took
  ~6 min for S+M; deep queries at M ran 2–7 s (k=8) and ~9–11 s
  (shortest path, max 12 hops). The recorded run supersedes these.
