# etl-retrieve test fixtures

## golden-unreranked.json

The byte-exact expected output of an UNRERANKED retrieve on the
4-chunk deliberate fixture (`tests/hybrid.rs` fixture: c_fts /
c_vec / c_both / c_neither, query `zqxj`, vector `[1,0,0,0]`,
limit 10, candidates 10, no rebuild).

Captured from the BASE (pre-E4) `chimney` binary — the E4 lane
must not change one byte of the unreranked path, and
`tests/rerank.rs::unreranked_output_is_byte_identical_to_e1`
pins it. Capture (run only with `etl-retrieve/` unmodified and
the base binary built):

```sh
python3 /tmp/capture_golden.py
```

The capture script refuses to run if any tracked file under
`etl-retrieve/` is modified, so the golden cannot be
accidentally regenerated from E4 code. If the fixture or the E1
output legitimately changes in a later lane, regenerate from
that lane's base the same way and record the new HEAD here.

Captured: 2026-11-19, HEAD 54831aa (E4 lane base).
