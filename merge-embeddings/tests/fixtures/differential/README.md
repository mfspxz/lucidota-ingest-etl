# Merge differential-test goldens (CHIMNEY 10/10 D1)

Golden outputs for `tests/differential_vs_python.rs`: the Rust
`merge-embeddings` binary must reproduce these byte-for-byte (or,
for the scale case's 4.4 MB `chunks.jsonl`, by sha256 + length).
The goldens were produced by the REAL Python reference, so a
passing test proves Rust == Python on identical inputs.

## Provenance

- Reference: Python 3.12.3 `bin/merge_embeddings.py`
- Reference sha256: `add777c6276fad5a87d824998c65a1d3bdb812247af4ceaefd98b76eeed90d70`
- Generated: 2026-11-19
- Generator: the test's own fixture code
  (`dump_inputs_for_golden_regeneration`, `--ignored`), then the
  reference run over those inputs — see the test file header for
  the full regeneration procedure.

## Layout

Per case (`edge`, `missing`, `nocid`, `scale`):

- `exit_code.txt` — the reference's exit code (`0` or `1`)
- `stdout.txt` — the reference's stdout bytes
- `out/<name>` — the reference's output files, full bytes
- `out/<name>.sha256` — `<hex>  <len>` sidecar, standing in for a
  large output file (scale `chunks.jsonl` only)

The `cli` case has no goldens: it pins the current clap contract
(exit 2, extras rejected), which deliberately differs from the
Python behaviour — see the test file header.

## What is NOT here

`real200` / `real535` / `realfull` from the original out-of-repo
runner: their source corpora (`tmp/compute-noembed` 66M,
`out/krampus-express` 15M) live outside the repo and cannot be
vendored. Their PASS verdicts stand in the original report
(`tmp/programme/merge-embed-test/MERGE-EMBEDDINGS-DIFF-REPORT.md`).
