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
| `walk` | Sorted file walk (lexicographic byte order). Fixed exclusions (`target/`, `.git/`, `node_modules/`, `__pycache__/`, `build/`, `dist/`, `.DS_Store`). Files > 2 MiB or non-UTF-8 are recorded as skipped, never silently dropped. With `--expand-repomix` (WO-046), a walked Repomix pack statically expands into a container record plus one file record per member (payload byte ranges + per-member SHA-256 digests), so pack members ingest as first-class files. |
| `normalize` | Unicode NFC; CRLF/CR → LF; trailing whitespace stripped per line; 3+ blank lines → 1; single trailing LF. YAML frontmatter parsed (`created`/`published`/`share_url` preserved as source timestamps). `content_id` = SHA-256 of normalized text. |
| `chunk` | 2000 chars / 200 char overlap, greedy paragraph-boundary splits (blank-line paragraphs); overlong paragraphs hard-split. `chunk_id` = SHA-256(`chunk` ∥ content_id ∥ idx). |
| `embed` | Shells to `bin/nv_embed.py` (NVIDIA NIM, OpenAI-compatible `/v1/embeddings`). Auth via dynamic-credential surrogate — the raw key never enters this process. Model pinned in receipts (`nvidia/nemotron-3-embed-1b`, 2048 dims — the only embedding model servable on this account as of 2026-10-11). Fail-closed: any missing/ragged embedding aborts the run. |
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
  [--no-embed] [--model auto] [--max-file-bytes N] [--run-id ID]
```

Outputs in `<out>/`: `files.jsonl`, `chunks.jsonl`, `entities.jsonl`,
`edges.jsonl`, `run-params.json`, `manifest.json`, `run-summary.json`.

## Determinism proof

`files/chunks/entities/edges.jsonl` + `run-params.json` are byte-identical
across repeated runs and across debug/release builds (verified). Receipts
(`manifest.json`) carry wall-clock timestamps and differ per run by design.

## Corpora ingested (2026-10-11)

`out/` holds runs for: krampus-express, lucidota-core, percyphonai, percyphon,
diogenes, compute, gemini-shares, hypertimeline-sample (5000-event stride-49
sample of the 92 MB hypertimeline.jsonl).
