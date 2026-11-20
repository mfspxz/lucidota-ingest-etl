# etl-retrieve test fixtures

## golden-unreranked.json

The byte-exact expected output of an UNRERANKED retrieve on the
4-chunk deliberate fixture (`tests/hybrid.rs` fixture: c_fts /
c_vec / c_both / c_neither, query `zqxj`, vector `[1,0,0,0]`,
limit 10, candidates 10, no rebuild).

Captured from the BASE (pre-E4) `chimney` binary — the E4 lane
must not change one byte of the unreranked path, and
`tests/rerank.rs::unreranked_output_is_byte_identical_to_e1`
pins it.

STATUS (2026-11-20): NOT CAPTURED YET. The file does not exist
in this tree. The 2026-11-19 capture claim previously recorded
here was wrong: the capture script (`/tmp/capture_golden.py`)
was lost in a daemon restart and the golden was never
committed. Capture is pending on the coordinator's central
verify (per-worktree builds are blocked on the duckdb
recompile).

Capture (run ONLY with `etl-retrieve/src/` byte-identical to
the E1 merge 979eee7 — verify with `git diff 979eee7 HEAD --
etl-retrieve/src/`, which must be empty — so the golden cannot
be accidentally regenerated from E4 code). `tests/rerank.rs`
must be held aside for the capture run (it reads the golden
this test writes):

```sh
mv tests/rerank.rs tests/rerank.rs.hold
cargo test --workspace --no-fail-fast   # runs tests/capture_golden.rs
mv tests/rerank.rs.hold tests/rerank.rs
```

The capture test (`tests/capture_golden.rs`, Rust — the 100%
Rust lane rule) writes the golden from the unmodified base.
Delete the capture test once the golden is committed. If the
fixture or the E1 output legitimately changes in a later lane,
regenerate from that lane's base the same way and record the
new HEAD here.
