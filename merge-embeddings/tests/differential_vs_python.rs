//! Differential test: the Rust `merge-embeddings` binary vs the
//! old Python reference (`bin/merge_embeddings.py`), moved INTO the
//! repo (CHIMNEY 10/10 D1).
//!
//! Origin: `tmp/programme/merge-embed-test/diff_test.py` in the main
//! worktree (8 cases, all PASS — see
//! `MERGE-EMBEDDINGS-DIFF-REPORT.md` there: 36,302 records merged
//! and byte-compared). That script lived outside the repo, compared
//! against a hardcoded main-worktree binary path, and could not run
//! in CI. This file ports it to Rust with checked-in golden outputs.
//!
//! How it works: the fixture generators below (ported from
//! `diff_test.py`, same edge cases, same fixed mtimes/modes) build
//! deterministic inputs in a temp dir; the test runs the Rust
//! binary on them and byte-compares exit code, stdout, and every
//! output file against the goldens in
//! `tests/fixtures/differential/<case>/`. The goldens were produced
//! by the REAL Python reference — so a passing test still proves
//! Rust == Python, without Python or the main worktree at test
//! time.
//!
//! Golden provenance (see `tests/fixtures/differential/README.md`):
//! - reference: Python 3.12.3 `bin/merge_embeddings.py`,
//!   sha256 `add777c6276fad5a87d824998c65a1d3bdb812247af4ceaefd98b76eeed90d70`
//! - generated: 2026-11-19, by running the reference over the
//!   inputs this file generates (see `dump_inputs_for_golden_regeneration`)
//!
//! Ported cases: edge, missing, nocid, scale, cli.
//! NOT ported: real200 / real535 / realfull — their source corpora
//! (`tmp/compute-noembed` 66M, `out/krampus-express` 15M) live
//! outside the repo and cannot be vendored; their PASS verdicts
//! stand in the original report, cited above. Re-running them
//! needs the main worktree's `diff_test.py`.
//!
//! Deliberate deltas vs the original script:
//! - cli: the original expected exit 1 for 0/3 args and ignored
//!   extra args (Python `sys.argv[1:5]`). The Rust binary now
//!   parses args with clap (B2), so usage errors exit 2 and extra
//!   args are rejected — the workspace exit-code contract
//!   (0 ok / 1 failure / 2 usage). This test pins the CURRENT
//!   contract (2/2/2), not the Python behaviour.
//! - scale: the merged chunks.jsonl is ~4.4MB; the golden stores
//!   its sha256 + byte length, not the full bytes (a `.sha256`
//!   sidecar). Every other golden is full bytes.
//! - stderr is NOT compared (micro-delta #1 in the report: Rust
//!   prints one `[merge] FATAL:` line, Python a traceback).
//! - the scale fixture's pseudo-random vectors use a small
//!   xorshift PRNG, not Python's `random.Random(42)` — the values
//!   differ from the original run's, which is fine: the goldens
//!   were generated from THESE inputs, so the comparison is still
//!   Rust-vs-Python on identical inputs.
//!
//! Regenerating goldens (only when the merge semantics change
//! deliberately, with a recorded reason):
//! 1. `MERGE_DIFF_DUMP_DIR=/tmp/md-in cargo test -p merge-embeddings --test differential_vs_python -- --ignored dump_inputs_for_golden_regeneration`
//! 2. for each case: `python3 <main-worktree>/bin/merge_embeddings.py /tmp/md-in/<case>/noembed /tmp/md-in/<case>/emb.jsonl /tmp/md-out/<case> nvidia/nemotron-3.5-embed-1b`, capturing stdout + exit code
//! 3. copy stdout/exit code/output files into `tests/fixtures/differential/<case>/` (scale: sha256+len sidecar for chunks.jsonl)
//! 4. update the fixtures README with the reference sha256 + date
//!
//! Run `cargo build --workspace` before `cargo test --workspace`
//! (the documented verify flow) — the tests resolve the
//! `merge-embeddings` binary from the target dir.

use merge_embeddings::pyjson::{to_canonical, to_pretty2, JVal};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODEL: &str = "nvidia/nemotron-3.5-embed-1b";
const FIXED_MTIME: i64 = 1577934245; // 2020-01-02 03:04:05 UTC
const FIXTURES: &str = "tests/fixtures/differential";

fn merge_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_merge-embeddings"))
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(FIXTURES)
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "merge_diff_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn set_fixed_times(path: &Path) {
    let t = filetime::FileTime::from_unix_time(FIXED_MTIME, 0);
    filetime::set_file_times(path, t, t).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o640)).unwrap();
    }
}

// ---------------------------------------------------------------------------
// Fixture generators (ported from diff_test.py)
// ---------------------------------------------------------------------------

/// A chained record, the way the Rust LoadStage writes one:
/// `line_hash = sha256(prev_hash || 0x00 || canonical_payload)`.
fn chain_record(payload: JVal, prev: &str, rid: &str, seq: i64) -> JVal {
    let line_hash = sha256_hex(format!("{prev}\x00{}", to_canonical(&payload)).as_bytes());
    JVal::Object(vec![
        ("line_hash".to_string(), JVal::Str(line_hash)),
        ("payload".to_string(), payload),
        ("prev_hash".to_string(), JVal::Str(prev.to_string())),
        ("record_id".to_string(), JVal::Str(rid.to_string())),
        ("seq".to_string(), JVal::Int(seq)),
    ])
}

fn base_payload(cid: &str, text: &str) -> JVal {
    // body_end is the CHARACTER count (Python len()), not bytes.
    JVal::Object(vec![
        ("kind".to_string(), JVal::Str("chunk".to_string())),
        ("corpus".to_string(), JVal::Str("test".to_string())),
        ("rel_path".to_string(), JVal::Str("a/b.md".to_string())),
        ("content_id".to_string(), JVal::Str("c".repeat(64))),
        ("chunk_id".to_string(), JVal::Str(cid.to_string())),
        ("chunk_idx".to_string(), JVal::Int(0)),
        ("body_start".to_string(), JVal::Int(0)),
        ("body_end".to_string(), JVal::Int(text.chars().count() as i64)),
        ("overlap_chars".to_string(), JVal::Int(0)),
        ("text".to_string(), JVal::Str(text.to_string())),
        ("mtime_unix".to_string(), JVal::Int(1791665295)),
        ("source_created".to_string(), JVal::Null),
        ("source_published".to_string(), JVal::Null),
    ])
}

fn obj_get<'a>(v: &'a JVal, key: &str) -> Option<&'a JVal> {
    v.get(key)
}

fn obj_set(v: &mut JVal, key: &str, val: JVal) {
    v.set(key, val).unwrap();
}

fn reverse_object(v: &mut JVal) {
    if let JVal::Object(kvs) = v {
        kvs.reverse();
    }
}

/// The edge-case inputs: 12 records exercising unicode/escapes,
/// float repr, pre-existing embedding keys, nested/big-int/-0
/// payloads, control chars, duplicate chunk_id, reversed key
/// order, 10KB text, empty text, JSON-looking text, i64/u64-max
/// ints — plus CRLF + lone-CR + blank lines in the stream, and an
/// embeddings file with mixed spellings + poison lines.
/// Returns (noembed_dir, emb_path).
fn gen_edge(d: &Path) -> (PathBuf, PathBuf) {
    let noembed = d.join("noembed");
    std::fs::create_dir_all(&noembed).unwrap();
    let cids: Vec<String> =
        (0..12).map(|i| sha256_hex(format!("chunk-{i}").as_bytes())).collect();

    let mut payloads: Vec<JVal> = Vec::new();
    // 0: unicode + escapes.
    payloads.push(base_payload(
        &cids[0],
        "café — naïve façade 😀 \"quoted\" \\ backslash\ttab\nnewline\x01\x7f",
    ));
    // 1: floats exercising repr (payload floats, not embeddings).
    let mut p = base_payload(&cids[1], "floats");
    obj_set(&mut p, "score_tiny", JVal::Float(1e-5));
    obj_set(&mut p, "score_huge", JVal::Float(1e16));
    obj_set(&mut p, "score_plain", JVal::Float(0.1));
    obj_set(&mut p, "score_negzero", JVal::Float(-0.0));
    obj_set(&mut p, "score_long", JVal::Float(1.0000000000000002));
    obj_set(&mut p, "score_min", JVal::Float(5e-324));
    obj_set(&mut p, "score_max", JVal::Float(1.7976931348623157e308));
    obj_set(&mut p, "score_int", JVal::Float(1.0));
    payloads.push(p);
    // 2: pre-existing embedding keys (replace in place, keep position).
    let mut p = base_payload(&cids[2], "preexisting");
    obj_set(
        &mut p,
        "embedding",
        JVal::Array(vec![JVal::Int(0), JVal::Int(0), JVal::Int(0)]),
    );
    obj_set(&mut p, "embedding_model", JVal::Str("old-model".to_string()));
    obj_set(&mut p, "embedding_dim", JVal::Int(3));
    obj_set(&mut p, "embedding_model_version", JVal::Str("old-model".to_string()));
    payloads.push(p);
    // 3: nested, empty, null, bool, big int, -0, unicode keys.
    let mut p = base_payload(&cids[3], "nested");
    obj_set(
        &mut p,
        "nested",
        JVal::Object(vec![
            (
                "b".to_string(),
                JVal::Array(vec![
                    JVal::Int(1),
                    JVal::Object(vec![("c".to_string(), JVal::Array(vec![]))]),
                ]),
            ),
            ("a".to_string(), JVal::Object(vec![])),
        ]),
    );
    obj_set(&mut p, "bigint", JVal::BigInt("1000000000000000000000000000000".to_string()));
    obj_set(&mut p, "negbigint", JVal::BigInt("-1000000000000000000000000000000".to_string()));
    obj_set(&mut p, "negzero_int", JVal::Int(0));
    obj_set(&mut p, "flag", JVal::Bool(true));
    obj_set(&mut p, "nothing", JVal::Null);
    obj_set(&mut p, "clé", JVal::Str("välue".to_string()));
    payloads.push(p);
    // 4: DEL + control chars in text (ensure_ascii=False path).
    payloads.push(base_payload(&cids[4], "del\x7f bell\x07 vt\x0b ff\x0c"));
    // 5: duplicate chunk_id of record 0 (same embedding resolves twice).
    payloads.push(base_payload(&cids[0], "dup of zero"));
    // 6: payload keys in reverse-sorted order (order preservation).
    let mut p = base_payload(&cids[6], "reversed");
    reverse_object(&mut p);
    payloads.push(p);
    // 7: long text (10KB).
    payloads.push(base_payload(&cids[7], &"x".repeat(10_000)));
    // 8: empty text.
    payloads.push(base_payload(&cids[8], ""));
    // 9: text that looks like JSON.
    payloads.push(base_payload(&cids[9], "{\"not\": \"json\", \"a\": [1, 2]}"));
    // 10: chunk_idx/body ints incl. max i64 + u64-only value.
    let mut p = base_payload(&cids[10], "ints");
    obj_set(&mut p, "big_i64", JVal::Int(i64::MAX));
    obj_set(&mut p, "big_u64", JVal::UInt(u64::MAX));
    payloads.push(p);
    // 11: last record.
    payloads.push(base_payload(&cids[11], "last one"));

    // One record line with shuffled RECORD key order (merge must not care).
    let mut prev = "GENESIS".to_string();
    let mut lines: Vec<String> = Vec::new();
    for (i, p) in payloads.into_iter().enumerate() {
        let mut rec =
            chain_record(p, &prev, &sha256_hex(format!("rid-{i}").as_bytes()), i as i64);
        if let JVal::Str(h) = obj_get(&rec, "line_hash").unwrap() {
            prev = h.clone();
        }
        if i == 6 {
            reverse_object(&mut rec);
        }
        lines.push(to_canonical(&rec));
    }
    let mut chunks: Vec<u8> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if i == 4 {
            chunks.extend_from_slice(line.as_bytes());
            chunks.extend_from_slice(b"\r\n"); // CRLF line ending
        } else {
            chunks.extend_from_slice(line.as_bytes());
            chunks.extend_from_slice(b"\n");
        }
        if i == 5 {
            chunks.extend_from_slice(b"\r"); // lone-CR line boundary
        }
        if i == 2 {
            chunks.extend_from_slice(b"\n   \n"); // blank lines mid-file
        }
    }
    chunks.extend_from_slice(b"\n   \n");
    std::fs::write(noembed.join("chunks.jsonl"), chunks).unwrap();

    // Embeddings file: mixed spellings + poison lines.
    let emb_path = d.join("emb.jsonl");
    let mut emb = String::new();
    emb.push('\n'); // leading blank line
    // serde_json-style spellings (re-serialization must match Python).
    emb.push_str(&format!(
        "{{\"chunk_id\": \"{}\", \"embedding\": [1e-5, 1.0, -0.0, 1E+16], \"model\": \"m\", \"model_version\": \"m\"}}\n",
        cids[1]
    ));
    let vecs: Vec<(usize, Vec<JVal>)> = vec![
        (
            0,
            vec![
                JVal::Float(0.0),
                JVal::Float(-0.0),
                JVal::Float(1e-6),
                JVal::Float(3.2e-7),
                JVal::Float(1.5),
                JVal::Float(-0.00001),
                JVal::Float(1e16),
                JVal::Float(123.456),
            ],
        ),
        (2, vec![JVal::Int(9), JVal::Int(9), JVal::Int(9), JVal::Int(9)]),
        (
            3,
            vec![
                JVal::Float(1.7976931348623157e308),
                JVal::Float(5e-324),
                JVal::Float(-1.5),
                JVal::Float(2.5),
            ],
        ),
        (4, vec![JVal::Float(0.5), JVal::Float(0.5)]),
        (6, vec![JVal::Float(0.25); 6]),
        (7, vec![JVal::Float(1e-10), JVal::Float(2e-10)]),
        (8, vec![]),
        (9, vec![JVal::Float(7.0)]),
        (10, vec![JVal::Float(-0.0), JVal::Float(0.0)]),
        (11, vec![JVal::Float(3.141592653589793)]),
    ];
    for (i, vec) in vecs {
        emb.push_str(&to_canonical(&JVal::Object(vec![
            ("chunk_id".to_string(), JVal::Str(cids[i].clone())),
            ("embedding".to_string(), JVal::Array(vec)),
            ("model".to_string(), JVal::Str(MODEL.to_string())),
            ("model_version".to_string(), JVal::Str(MODEL.to_string())),
        ])));
        emb.push('\n');
    }
    // Duplicate chunk_id with a DIFFERENT vector: last offset wins.
    emb.push_str(&to_canonical(&JVal::Object(vec![
        ("chunk_id".to_string(), JVal::Str(cids[2].clone())),
        (
            "embedding".to_string(),
            JVal::Array(vec![JVal::Int(8), JVal::Int(8), JVal::Int(8), JVal::Int(8)]),
        ),
        ("model".to_string(), JVal::Str(MODEL.to_string())),
        ("model_version".to_string(), JVal::Str(MODEL.to_string())),
    ])));
    emb.push('\n');
    emb.push_str("this is not json\n"); // malformed: skipped
    emb.push_str("{\"embedding\": [1, 2, 3]}\n"); // no chunk_id: skipped
    emb.push_str("{\"chunk_id\": 42, \"embedding\": [1]}\n"); // int key: counted
    emb.push_str("{\"chunk_id\": null, \"embedding\": [1]}\n"); // null key: counted
    emb.push_str("{\"chunk_id\": [1], \"embedding\": [1]}\n"); // list key: skipped
    emb.push_str("{\"chunk_id\": 1.5, \"embedding\": [1]}\n"); // float key: counted
    emb.push_str("   \n");
    std::fs::write(&emb_path, emb).unwrap();

    // Side files: files.jsonl + entities.jsonl present, edges.jsonl ABSENT.
    for (name, body) in [
        ("files.jsonl", "{\"a\": 1}\n"),
        ("entities.jsonl", "{\"e\": \"x\"}\n{\"e\": \"y\"}\n"),
        ("manifest.json", "{\"manifest_id\": \"m1\"}\n"),
        ("run-summary.json", "{\"chunks\": 12}\n"),
    ] {
        let p = noembed.join(name);
        std::fs::write(&p, body).unwrap();
        set_fixed_times(&p);
    }
    let rp = JVal::Object(vec![
        ("corpus".to_string(), JVal::Str("test".to_string())),
        ("embed_enabled".to_string(), JVal::Bool(false)),
        (
            "nested".to_string(),
            JVal::Object(vec![(
                "a".to_string(),
                JVal::Array(vec![JVal::Int(1), JVal::Float(2.5)]),
            )]),
        ),
        ("note".to_string(), JVal::Str("café 😀".to_string())),
        ("ratio".to_string(), JVal::Float(1e-5)),
        ("embedding_model".to_string(), JVal::Str("old-model".to_string())),
        ("count".to_string(), JVal::Int(12)),
    ]);
    let p = noembed.join("run-params.json");
    std::fs::write(&p, to_pretty2(&rp)).unwrap();
    set_fixed_times(&p);
    (noembed, emb_path)
}

fn insert_line_after_split(path: &Path, index: usize, line: &[u8]) {
    let bytes = std::fs::read(path).unwrap();
    let mut parts: Vec<&[u8]> = bytes.split(|b| *b == b'\n').collect();
    parts.insert(index, line);
    std::fs::write(path, parts.join(&b'\n')).unwrap();
}

fn gen_missing(d: &Path) -> (PathBuf, PathBuf) {
    let (noembed, emb_path) = gen_edge(d);
    // Append a chunk whose chunk_id has no embedding (mid-file:
    // the orphan line is inserted at position 5).
    let orphan = base_payload(&"f".repeat(64), "orphan, no embedding");
    let rec = chain_record(orphan, "GENESIS", &"r".repeat(64), 99);
    insert_line_after_split(
        &noembed.join("chunks.jsonl"),
        5,
        to_canonical(&rec).as_bytes(),
    );
    (noembed, emb_path)
}

fn gen_nocid(d: &Path) -> (PathBuf, PathBuf) {
    let (noembed, emb_path) = gen_edge(d);
    let mut p = base_payload(&"e".repeat(64), "no cid key");
    if let JVal::Object(kvs) = &mut p {
        kvs.retain(|(k, _)| k != "chunk_id");
    }
    let rec = chain_record(p, "GENESIS", &"s".repeat(64), 98);
    insert_line_after_split(
        &noembed.join("chunks.jsonl"),
        3,
        to_canonical(&rec).as_bytes(),
    );
    (noembed, emb_path)
}

/// Deterministic xorshift64* PRNG (NOT Python's Mersenne Twister —
/// see the module docs: the goldens were generated from THESE
/// inputs, so the comparison is still Rust-vs-Python on identical
/// inputs).
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in [-1, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn round6(v: f64) -> f64 {
    (v * 1e6).round() / 1e6
}

fn gen_scale(d: &Path) -> (PathBuf, PathBuf) {
    let n = 5005;
    let noembed = d.join("noembed");
    std::fs::create_dir_all(&noembed).unwrap();
    let cids: Vec<String> =
        (0..n).map(|i| sha256_hex(format!("scale-{i}").as_bytes())).collect();
    let mut prev = "GENESIS".to_string();
    let mut chunks: Vec<u8> = Vec::new();
    for (i, c) in cids.iter().enumerate() {
        let text = format!("chunk {i} {}", "t".repeat(i % 97));
        let rec = chain_record(
            base_payload(c, &text),
            &prev,
            &sha256_hex(format!("rid-{i}").as_bytes()),
            i as i64,
        );
        if let JVal::Str(h) = obj_get(&rec, "line_hash").unwrap() {
            prev = h.clone();
        }
        chunks.extend_from_slice(to_canonical(&rec).as_bytes());
        chunks.extend_from_slice(b"\n");
    }
    chunks.extend_from_slice(b"\n   \n");
    std::fs::write(noembed.join("chunks.jsonl"), chunks).unwrap();

    let emb_path = d.join("emb.jsonl");
    let mut rng = XorShift64 { state: 42 };
    let mut emb = String::new();
    for c in &cids {
        let mut vec: Vec<JVal> =
            (0..8).map(|_| JVal::Float(round6(rng.uniform()))).collect();
        // Sprinkle tiny values (exponent-notation territory).
        if rng.unit() < 0.1 {
            let j = rng.below(8);
            vec[j] = JVal::Float([1e-6, 3.7e-8, -2.5e-5, 0.0][rng.below(4)]);
        }
        emb.push_str(&to_canonical(&JVal::Object(vec![
            ("chunk_id".to_string(), JVal::Str(c.clone())),
            ("embedding".to_string(), JVal::Array(vec)),
            ("model".to_string(), JVal::Str(MODEL.to_string())),
            ("model_version".to_string(), JVal::Str(MODEL.to_string())),
        ])));
        emb.push('\n');
    }
    std::fs::write(&emb_path, emb).unwrap();
    (noembed, emb_path)
}

fn generate(case: &str, d: &Path) -> (PathBuf, PathBuf) {
    match case {
        "edge" => gen_edge(d),
        "missing" => gen_missing(d),
        "nocid" => gen_nocid(d),
        "scale" => gen_scale(d),
        _ => panic!("unknown differential case: {case}"),
    }
}

// ---------------------------------------------------------------------------
// Golden comparison
// ---------------------------------------------------------------------------

enum Golden {
    Bytes(Vec<u8>),
    /// sha256 hex + byte length (large outputs: scale chunks.jsonl).
    Hash { hex: String, len: usize },
}

/// Load a case's golden outputs: `out/<name>` files are full
/// bytes; `out/<name>.sha256` sidecars (`"<hex>  <len>\n"`) stand
/// in for large files. `.sig` sidecars are repo signing metadata
/// (pl wsign), not merge-embeddings outputs, and are skipped.
fn load_goldens(case: &str) -> (i32, Vec<u8>, BTreeMap<String, Golden>) {
    let dir = fixtures_dir().join(case);
    let exit_code: i32 = std::fs::read_to_string(dir.join("exit_code.txt"))
        .unwrap_or_else(|e| panic!("golden exit_code.txt for {case} unreadable: {e}"))
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("golden exit_code.txt for {case} unparsable: {e}"));
    let stdout = std::fs::read(dir.join("stdout.txt"))
        .unwrap_or_else(|e| panic!("golden stdout.txt for {case} unreadable: {e}"));
    let mut files = BTreeMap::new();
    let out_dir = dir.join("out");
    for entry in std::fs::read_dir(&out_dir)
        .unwrap_or_else(|e| panic!("golden out/ for {case} unreadable: {e}"))
    {
        let entry = entry.unwrap();
        let name = entry.file_name().to_string_lossy().into_owned();
        // .sig sidecars are repo signing metadata (pl wsign), not
        // merge-embeddings outputs — the binary never produces them.
        // (Coordinator fix-up: the lane signed the goldens after its
        // last test run, so the sidecars broke the file-list
        // comparison on the next run.)
        if name.ends_with(".sig") {
            continue;
        }
        if let Some(base) = name.strip_suffix(".sha256") {
            let text = std::fs::read_to_string(entry.path()).unwrap();
            let mut parts = text.trim().split_whitespace();
            let hex = parts.next().unwrap_or("").to_string();
            let len: usize = parts.next().unwrap_or("").parse().unwrap_or(0);
            files.insert(base.to_string(), Golden::Hash { hex, len });
        } else {
            files.insert(name, Golden::Bytes(std::fs::read(entry.path()).unwrap()));
        }
    }
    (exit_code, stdout, files)
}

fn run_case(case: &str) {
    let base = tmpdir(case);
    let (noembed, emb_path) = generate(case, &base);
    let out_dir = base.join("out_rs");
    let output = Command::new(merge_bin())
        .arg(noembed.to_str().unwrap())
        .arg(emb_path.to_str().unwrap())
        .arg(out_dir.to_str().unwrap())
        .arg(MODEL)
        .output()
        .expect("run merge-embeddings binary");
    let (want_code, want_stdout, want_files) = load_goldens(case);
    assert_eq!(
        output.status.code(),
        Some(want_code),
        "{case}: exit code differs (stderr: {})",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        output.stdout, want_stdout,
        "{case}: stdout differs:\n--- golden ---\n{}\n--- actual ---\n{}",
        String::from_utf8_lossy(&want_stdout),
        String::from_utf8_lossy(&output.stdout)
    );
    // File lists must agree exactly (golden names, with .sha256
    // sidecars standing in for their base file).
    let mut actual_names: Vec<String> = std::fs::read_dir(&out_dir)
        .unwrap_or_else(|e| panic!("{case}: cannot list out dir: {e}"))
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    actual_names.sort();
    let want_names: Vec<String> = want_files.keys().cloned().collect();
    assert_eq!(actual_names, want_names, "{case}: output file lists differ");
    for (name, golden) in &want_files {
        let actual = std::fs::read(out_dir.join(name)).unwrap();
        match golden {
            Golden::Bytes(want) => {
                assert_eq!(actual, *want, "{case}: {name} bytes differ from the Python golden");
            }
            Golden::Hash { hex, len } => {
                assert_eq!(
                    actual.len(),
                    *len,
                    "{case}: {name} length differs from the Python golden ({len})"
                );
                assert_eq!(
                    sha256_hex(&actual),
                    *hex,
                    "{case}: {name} sha256 differs from the Python golden"
                );
            }
        }
    }
    // copy2'd files keep the source mtime + mode (the original
    // test compared py-vs-rs mtimes; here the source mtime/mode
    // are fixed by the generator, so the expectation is direct).
    if case == "edge" {
        for name in ["files.jsonl", "entities.jsonl", "manifest.json", "run-summary.json"] {
            let meta = std::fs::metadata(out_dir.join(name)).unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                assert_eq!(
                    meta.mtime(),
                    FIXED_MTIME,
                    "{case}: {name} mtime must be the fixed fixture mtime"
                );
                assert_eq!(
                    meta.mode() & 0o777,
                    0o640,
                    "{case}: {name} mode must be 0640"
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn differential_edge_matches_python() {
    run_case("edge");
}

#[test]
fn differential_missing_matches_python() {
    run_case("missing");
}

#[test]
fn differential_nocid_matches_python() {
    run_case("nocid");
}

#[test]
fn differential_scale_matches_python() {
    run_case("scale");
}

#[test]
fn cli_arg_handling_matches_the_current_contract() {
    // B2 clap migration (see module docs): usage errors exit 2
    // and extra args are rejected — NOT the Python behaviour
    // (exit 1, extras ignored). This pins the current contract.
    for argv in [&[] as &[&str], &["a", "b", "c"] as &[&str]] {
        let out = Command::new(merge_bin()).args(argv).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(2),
            "argv={argv:?} must exit 2 (usage): stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Usage"),
            "argv={argv:?} stderr must name Usage: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let base = tmpdir("cli");
    let (noembed, emb_path) = gen_edge(&base);
    let out = Command::new(merge_bin())
        .arg(noembed.to_str().unwrap())
        .arg(emb_path.to_str().unwrap())
        .arg(base.join("out").to_str().unwrap())
        .arg(MODEL)
        .arg("EXTRA")
        .arg("IGNORED")
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(2),
        "extra args must exit 2 (clap rejects them): stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&base);
}

/// Golden regeneration helper (ignored by default): writes the
/// deterministic inputs for every case under
/// `$MERGE_DIFF_DUMP_DIR/<case>/{noembed,emb.jsonl}`, so the
/// Python reference can be run over them to mint new goldens.
/// See the module docs for the full procedure.
#[test]
#[ignore]
fn dump_inputs_for_golden_regeneration() {
    let dump = std::env::var("MERGE_DIFF_DUMP_DIR")
        .expect("set MERGE_DIFF_DUMP_DIR to the dump directory");
    let dump = PathBuf::from(dump);
    for case in ["edge", "missing", "nocid", "scale"] {
        let dir = dump.join(case);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        generate(case, &dir);
        println!("dumped {case} inputs to {}", dir.display());
    }
}
