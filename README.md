# ingest-etl — deterministic ingest ETL

Forked from the sealed `krx-etl` scaffold (`~/workspace/compute/etl-scaffold`),
extended for Zackary's "ingest ALL" order: embed (NVIDIA), chunk, read, graph,
extract, validate, normalize, transform, hash, timestamp — full ETL,
deterministic. Same input → same bytes out, always (data files; receipts carry
wall-clock by necessity).

## Pipeline

`walk → normalize → chunk → embed → graph → validate → load`

| Stage | What it does |
|---|---|
| `walk` | Sorted file walk (lexicographic byte order). Fixed exclusions (`target/`, `.git/`, `node_modules/`, `__pycache__/`, `build/`, `dist/`, `.DS_Store`). Files > 2 MiB or non-UTF-8 are recorded as skipped, never silently dropped. |
| `normalize` | Unicode NFC; CRLF/CR → LF; trailing whitespace stripped per line; 3+ blank lines → 1; single trailing LF. YAML frontmatter parsed (`created`/`published`/`share_url` preserved as source timestamps). `content_id` = SHA-256 of normalized text. |
| `chunk` | 2000 chars / 200 char overlap, greedy paragraph-boundary splits (blank-line paragraphs); overlong paragraphs hard-split. `chunk_id` = SHA-256(`chunk` ∥ content_id ∥ idx). |
| `embed` | Spawns the Rust `nv-embed` binary (NVIDIA NIM, OpenAI-compatible `/v1/embeddings`; resolved via `--embed-bin`, `NV_EMBED_BIN`, `PATH`, or next to this binary — never a hardcoded path). Auth via dynamic-credential surrogate — the raw key never enters this process. Model pinned in receipts (`nvidia/nemotron-3-embed-1b`, 2048 dims — the only embedding model servable on this account as of 2026-10-11). Fail-closed: any missing/ragged embedding aborts the run. |
| `graph` | Deterministic rules-first entity extract (email, url, uuid, ipv4, date, hexhash, semver, filepath) + co-occurrence edges per chunk. Max 48 entities/chunk (bounds O(n²) edges on dense machine output). |
| `validate` | Fail-closed: no empty chunks, unique chunk IDs, embedding present + uniform dims (when enabled), and a **coverage proof** — concatenation of chunk bodies (+ verbatim separators) must equal the normalized text exactly. |
| `load` | Writes hash-chained JSONL: each line carries `prev_hash → line_hash` (SHA-256). Deterministic sort orders. Plus `run-params.json` (every determinism parameter) and `manifest.json` (sealed stage receipts). |

Receipts reuse the sealed scaffold machinery: per-stage receipts with
input/output hashes (pipeline recomputes, never trusts), hash-chained
stage-to-stage, top-level `RunManifest` with `verify()`.

## Usage

```bash
cargo build --release
./target/release/ingest --corpus <name> --root <path> --out <dir> \
  [--no-embed] [--model auto] [--max-file-bytes N] [--run-id ID] [--seed N]
```

Outputs in `<out>/`: `files.jsonl`, `chunks.jsonl`, `entities.jsonl`,
`edges.jsonl`, `run-params.json`, `manifest.json`, `run-summary.json`.

## Determinism proof

`files/chunks/entities/edges.jsonl` + `run-params.json` are byte-identical
across repeated runs and across debug/release builds. Receipts
(`manifest.json`) carry wall-clock timestamps and differ per run by design,
as does `run-summary.json` (`wall_clock_ms` is elapsed time).

Re-verified 2026-11-19 (CHIMNEY 10/10 D1; log:
`docs/determinism-verification-2026-11-19.log`): two `chimney ingest
--no-embed` runs over the standard 2-file fixture produced the same
run-id (`ingest-readme-verify-f8af7fd49618877c`) and byte-identical
data files — `files.jsonl`
`648ab7caf88693e5f6098f4e937c686ae0ffc568fb1c8ddc0f9a457cc2fb0837`,
`chunks.jsonl`
`41917fcc6157d9aea7f0cadf70478e77dc4de131b4f1bd7bdff9bf3d78ae6950`,
`entities.jsonl` / `edges.jsonl` empty
(`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`),
`run-params.json`
`2075d4771f915c53b6a0c00c9ad88994642557e09130c85e47b0f1a5715ef9c4`
— while `manifest.json` and `run-summary.json` differed as designed.
The same claim is pinned by a test, not just re-verified:
`ingest/tests/deterministic_run_id.rs` runs the binary twice and
byte-compares the data files.

### Deterministic run-ids (D1)

With no `--run-id`, the run-id is derived from the run inputs, not
the wall clock:

```text
ingest-{corpus}-{sha256(canonical corpus path
  + sorted input file list (the real walk rules) + per-file
  mtime + size + config hash)[..16]}
```

Same inputs → same run-id; an explicit `--run-id` overrides.
`--seed N` (default 0) is the fixed knob for any future
nondeterminism — no RNG exists on the run path today, so the seed
currently binds only the run-id and the genesis hash, and is
recorded in `run-params.json` with the derivation. Formula:
`ingest::derive_run_id` (`ingest/src/lib.rs`); `chimney plan`
predicts the same run-id for the same inputs. Known limitation:
identity is mtime+size, not content hash — a rewrite preserving
both keeps the run-id (content addressing still lives in
`content_id`/`chunk_id`).

Wall-clock audit (D1): the only wall-clock inputs left on the run
path are evidence, never identity — manifest `sealed_at` and stage
started/finished timestamps, the monitor's run-start anchor
(freshness ages), and `wall_clock_ms`. None feeds the run-id, the
genesis hash, any content id, or any output bytes.

### `chimney determinism-proof` (D1)

The G1.3 double-ingest proof as a re-runnable binary command
(promoted from `etl-pipeline/tests/gate1.rs`, not reimplemented):
ingest a corpus twice into the same state DB with a counting
deterministic fake provider; the second run must make ZERO
provider calls and produce byte-identical structural dumps.
Offline and keyless (no network, no credentials), so CI can run
it. Exit 0 PASS / 1 FAIL / 2 usage.

```bash
chimney determinism-proof --synthetic --work ./proof-work   # 29-file G1.3 gate corpus
chimney determinism-proof --root ./corpus --work ./proof-work
```

2026-11-19 run on the synthetic fixture: run 1 made 2 provider
calls (25 embeddings), run 2 made 0, dumps byte-identical
(`sha256=0aa86c892810199796238499dbd5a97f8f39b76d67ad660ed4f0cf0c25db4f12`
in that work dir — dump hashes embed absolute paths, so they are
comparable within one work dir, not across them). The command
fails honestly: `--mutate-between a01.md` (synthetic only) makes
run 2 embed the changed chunk and the proof FAILs with exit 1.

## Corpora ingested (2026-10-11)

`out/` holds runs for: krampus-express, lucidota-core, percyphonai, percyphon,
diogenes, compute, gemini-shares, hypertimeline-sample (5000-event stride-49
sample of the 92 MB hypertimeline.jsonl).
