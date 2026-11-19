# Splink differential goldens (CHIMNEY 10/10 E5)

Golden outputs for `tests/differential_vs_splink.rs`: the Rust
`etl-er` organelle must reproduce these on the same fixture data —
same candidate pairs, same per-field and total weights (within
1e-9), same clusters at two thresholds. The goldens were produced
by the REAL Splink library, so a passing test proves Rust == Splink
on identical inputs, without Python at test time.

## Provenance

- Reference: Splink **5.0.0 (pinned)**, DuckDB 2.0.0 backend
  (`pip install "splink==5.0.0"`, Python 3.12.3)
- Generated: 2026-11-19
- Generator: `generate_goldens.py` (test-only; refuses to run
  against any Splink other than 5.0.0)
- Venv: `~/workspace/splink-venv` (outside the repo, not committed)

## Layout

- `records.json` — the shared fixture: 10 records, the single source
  of truth for both sides (the Rust test deserialises it into
  `Vec<Record>`; the generator loads the same file into DuckDB).
- `golden.json` — Splink's outputs: 10 candidate pairs with
  per-field gamma + weight, total `match_weight`, `match_probability`,
  plus clusterings at w=15.0 (production match threshold) and
  w=log2(99)≈6.6294 (p=0.99 probe, exercises transitive closure).
- `generate_goldens.py` — the generator (see its header for the
  regeneration procedure).

## The fixture, by design

| records | shape | expected outcome |
|---|---|---|
| r01, r02 | exact duplicates (Smith) | match, 19.3985 |
| r03 | first-name typo vs r01/r02 | possible, 9.5359 |
| r04 | Jones — different surname | blocked out, never paired |
| r05 | null postcode vs r01/r02 | possible, 11.9892 (null scores 0) |
| r05 vs r03 | typo + null | non-match, 2.1265 |
| r06, r07 | exact duplicates (Brown) | match, 19.3985 |
| r08, r09 | exact duplicates (Taylor) | match, 19.3985 |
| r10 | first-name differs vs r08/r09 | possible, 9.5359 |

Bands at the false-merge-averse thresholds (match 15.0, review
5.0): 3 matches, 6 possible (held), 1 non-match. Clusters at 15.0:
{r01,r02}, {r06,r07}, {r08,r09} + 4 singletons. Clusters at the
6.63 probe: {r01,r02,r03,r05} and {r08,r09,r10} merge transitively
(the r03–r05 edge at 2.13 is below threshold, but both join via
r01/r02) — this is the transitive-closure behaviour the probe
threshold exists to pin.

## Splink semantics verified by probe (2026-11-19)

Before writing the Rust crate, a probe run established these
exactly (no guessing from docs):

- Per-field weights are log2: agree = log2(m/u), disagree =
  log2((1−m)/(1−u)); null (gamma −1) scores 0.0.
- `match_weight` = sum of per-field weights + log2 prior odds.
  Full-agreement pair: Splink 19.39854247622422 vs hand-computed
  19.398542476224215 — a ~7e-15 float summation-order difference,
  the reason for the 1e-9 test tolerance.
- `match_probability` = 1 / (1 + 2^(−w)).
- Blocking on surname excludes the Jones record entirely; pairs
  are (l, r) with l < r.
- `cluster_pairwise_predictions_at_threshold` accepts
  `threshold_match_weight` directly; cluster id is the minimum
  member id; singletons are included in the output.

## Regenerating goldens

Only when the fixture or the model changes deliberately, with a
recorded reason:

1. `~/workspace/splink-venv/bin/python tests/fixtures/splink/generate_goldens.py`
   (fresh venv: `python3 -m venv <dir> && <dir>/bin/pip install "splink==5.0.0"`)
2. Update this README with the new date + Splink/DuckDB versions.
3. Re-run `cargo test -p etl-er`; the differential test must pass
   before committing.

## What is NOT here

EM-estimated m/u: the goldens use FIXED m/u on both sides, so the
comparison validates the weight/cluster mechanics, not Splink's
EM. EM estimation is deliberately out of scope for the Rust
organelle (m/u are configured and pinned — see `src/model.rs`).
