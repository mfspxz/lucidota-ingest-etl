//! WO-FB9 live-file proofs (INTEGRATION items — NOT the factory's
//! synthetic mock-DB / 4-row / closure proofs).
//!
//! GATED: every test is `#[ignore]`d AND requires `FB9_LIVE_PROOF=1`.
//! Plain `cargo test` — and the deterministic Verifier's 90s re-run —
//! never runs them. Run:
//!   FB9_LIVE_PROOF=1 cargo test -p etl-load-embeddings \
//!     --test fb9_live_proofs -- --ignored --test-threads=1
//!
//! Reads the REAL files in `~/workspace/drive-archive-embed/work`
//! (`FB9_WORK_DIR` override). Chunk seeding is id-faithful with
//! placeholder values (see `seed_chunks`) — the REAL state DB is
//! never opened (PK probes into the 6.8GB DB cost minutes per 40K
//! ids on this box; the loader never reads chunk text without
//! `--input-text`). Writes ONLY to tempdirs, except the two
//! deliverables: `work/embed6_boundary_manifest.json` (manifest
//! test) and `workorders/WO-FB9.dedup-report.json` (three-way test).
//! Never writes to the live .tmp / final files or the real DB.
//!
//! Expected values come from CHECK-20 (INTEGRATION-LOG.md §23,
//! parent-supplied full parse 00:47 CST) and the load-prep agent's
//! independent run (expected-net-run.log): expected NET load
//! 249,378 unique chunk_ids; NVIDIA 92,381 unique / 96 intra-file
//! dupes (16 identical-vector + 80 vector-mismatch); fallback
//! 199,317 unique / 40 intra-file dupes; overlap 42,320;
//! gemini-head ∩ NVIDIA out0 = 792/794; out1 head 96/98 over 98
//! DISTINCT head chunk_ids (2 survivors — check-20's 1-survivor
//! inference from line-excess arithmetic was wrong; direct
//! chunk_id measurement finds NO head/tail duplicate in out1).

use etl_load_embeddings::*;
use rusqlite::Connection;
use std::collections::{BTreeSet, HashMap};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES;

fn live_gate() {
    assert_eq!(
        std::env::var("FB9_LIVE_PROOF").unwrap_or_default(),
        "1",
        "live proof: set FB9_LIVE_PROOF=1 (and run with -- --ignored)"
    );
}

fn work_dir() -> PathBuf {
    if let Ok(d) = std::env::var("FB9_WORK_DIR") {
        return PathBuf::from(d);
    }
    PathBuf::from(std::env::var("HOME").unwrap())
        .join("workspace/drive-archive-embed/work")
}

fn fb_durable_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap())
        .join("workspace/drive-archive-embed/fb-durable")
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "etl_fb9_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Minimal DB with the loader's fixed schema (same tables as the
/// crate's `setup_db` test helper).
fn setup_db(path: &Path) -> Connection {
    let conn = Connection::open(path).unwrap();
    conn.execute_batch(
        "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, heading_json TEXT, line_start INTEGER, line_end INTEGER, text TEXT, sha256 TEXT);
         CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));
         CREATE TABLE receipts (id TEXT PRIMARY KEY, operation TEXT, started_at TEXT, ended_at TEXT, status TEXT, evidence_path TEXT, evidence_sha256 TEXT);
         CREATE TABLE tasks (id TEXT PRIMARY KEY, source_id TEXT, version TEXT, operation TEXT, config TEXT, state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, lease_owner TEXT, lease_until TEXT, next_retry TEXT, error TEXT);
         CREATE TABLE embedding_queue (chunk_id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, task_id TEXT, config TEXT, state TEXT, reason TEXT);",
    )
    .unwrap();
    conn
}

/// Cheap chunk_id extraction. Lines come in two JSON spellings:
/// the fb finals are compact (`{"chunk_id":"..."}`) while the
/// NVIDIA .tmp files use Python's default separators
/// (`{"chunk_id": "...", ...}`). Fall back to a full parse.
fn chunk_id_of_line(line: &str) -> Option<String> {
    for key in ["\"chunk_id\":\"", "\"chunk_id\": \""] {
        if let Some(start) = line.find(key) {
            let start = start + key.len();
            if let Some(end) = line[start..].find('"') {
                return Some(line[start..start + end].to_string());
            }
        }
    }
    serde_json::from_str::<serde_json::Value>(line)
        .ok()?
        .get("chunk_id")?
        .as_str()
        .map(|s| s.to_string())
}

/// Streaming scan of one file: total lines + chunk_id per line.
struct FileScan {
    total_lines: u64,
    /// chunk_id per physical line (None when the line has none).
    ids: Vec<Option<String>>,
}

fn scan_file(path: &Path) -> FileScan {
    let f = std::fs::File::open(path).unwrap();
    let reader = BufReader::new(f);
    let mut ids = Vec::new();
    for line in reader.lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        ids.push(chunk_id_of_line(&line));
    }
    FileScan {
        total_lines: ids.len() as u64,
        ids,
    }
}

fn distinct_ids(scan: &FileScan) -> BTreeSet<String> {
    scan.ids.iter().flatten().cloned().collect()
}

/// Full JSON parse of one line's embedding, encoded as f32 LE bytes
/// (the loader stores f32 LE blobs; JSON decimals parsed as f64 then
/// cast to f32 round identically to a direct f32 parse).
fn embedding_bytes_of_line(line: &str) -> Vec<u8> {
    let v: serde_json::Value = serde_json::from_str(line).unwrap();
    let arr = v.get("embedding").unwrap().as_array().unwrap();
    let mut out = Vec::with_capacity(arr.len() * 4);
    for x in arr {
        out.extend_from_slice(&((x.as_f64().unwrap() as f32).to_le_bytes()));
    }
    out
}

/// Embedding bytes for exactly the wanted chunk_ids (cheap chunk_id
/// pre-scan; full parse only for wanted lines).
fn embedding_bytes_for(path: &Path, wanted: &BTreeSet<String>) -> HashMap<String, Vec<u8>> {
    let f = std::fs::File::open(path).unwrap();
    let reader = BufReader::new(f);
    let mut out = HashMap::new();
    for line in reader.lines() {
        let line = line.unwrap();
        if line.trim().is_empty() {
            continue;
        }
        if let Some(cid) = chunk_id_of_line(&line) {
            if wanted.contains(&cid) {
                out.insert(cid, embedding_bytes_of_line(&line));
            }
        }
    }
    out
}

fn db_blob(conn: &Connection, chunk_id: &str, model: &str) -> Option<Vec<u8>> {
    conn.query_row(
        "SELECT vector FROM embeddings WHERE chunk_id = ?1 AND model = ?2",
        rusqlite::params![chunk_id, model],
        |r| r.get::<_, Vec<u8>>(0),
    )
    .ok()
}

fn db_models_for(conn: &Connection, chunk_id: &str) -> Vec<String> {
    let mut stmt = conn
        .prepare("SELECT model FROM embeddings WHERE chunk_id = ?1")
        .unwrap();
    let rows = stmt
        .query_map(rusqlite::params![chunk_id], |r| r.get::<_, String>(0))
        .unwrap();
    rows.map(|r| r.unwrap()).collect()
}

/// Seed the test DB's chunks table for exactly the given chunk_ids.
///
/// Id-faithful, value-placeholder: every load-set chunk_id is present
/// (sourced from the REAL embedding files, not invented), but
/// `source_hash` is a placeholder (`sh-<id>`, as the crate's own
/// `insert_chunk` helper does) and `text` is empty. This is SOUND for
/// these proofs because the loader never reads chunk `text` without
/// `--input-text` files (none are supplied — the input-text proof is
/// skipped) and never compares `source_hash` in the dedup / dims /
/// byte-identity assertions; the orphan check (id presence) still
/// applies, so a load-set id missing from the real DB would surface
/// as `stats.orphan > 0` and fail the inserted assertions.
///
/// The REAL state DB (6.8GB) is deliberately NOT read here: PK probes
/// into it cost ~2.4ms/row warm and far worse cold (measured: the
/// plain JOIN full-scans the index at 102s/1000 rows; even the driven
/// CROSS JOIN reads ~2GB of random pages for 41K ids on this box).
/// The real load (sequence step 2) runs against the real working DB,
/// where the real source_hash values live.
fn seed_chunks(conn: &mut Connection, ids: &BTreeSet<String>) {
    let tx = conn.transaction().unwrap();
    {
        let mut stmt = tx
            .prepare("INSERT INTO chunks (id, source_hash, text) VALUES (?1, ?2, ?3)")
            .unwrap();
        for id in ids {
            stmt.execute(rusqlite::params![id, format!("sh-{id}"), ""])
                .unwrap();
        }
    }
    tx.commit().unwrap();
}

fn mixed_cfg(db: &Path, files: Vec<PathBuf>) -> LoadConfig {
    let mut cfg = LoadConfig::mixed();
    cfg.db_path = db.to_path_buf();
    cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
    cfg.input_files = files;
    cfg.resolve_defaults();
    cfg
}

/// Sorted file-pair key, as `compute_file_pairs` emits it.
fn pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

// ---------------------------------------------------------------------------
// U2 live: out0 joint dedup 792/794 + byte-identity
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_out0_joint_dedup_792_794() {
    live_gate();
    let wd = work_dir();
    let nv = wd.join("embed6_out0.jsonl.tmp");
    let fb = wd.join("embed6_fb_out0.jsonl");
    let nv_scan = scan_file(&nv);
    let fb_scan = scan_file(&fb);
    assert_eq!(fb_scan.total_lines, 26_462, "out0 final line count");
    assert_eq!(nv_scan.total_lines, 15_894, "NVIDIA out0 .tmp line count");
    // Gemini head = first 794 physical lines of out0.
    let head_ids: BTreeSet<String> = fb_scan.ids[..794]
        .iter()
        .flatten()
        .cloned()
        .collect();
    assert_eq!(head_ids.len(), 794, "gemini head rows are 794 distinct ids");
    let nv_ids = distinct_ids(&nv_scan);
    let head_overlap: BTreeSet<String> =
        head_ids.intersection(&nv_ids).cloned().collect();
    assert_eq!(
        head_overlap.len(),
        792,
        "RE-MEASURED at test time: gemini-head ∩ NVIDIA out0"
    );
    let head_survivors: Vec<&String> =
        head_ids.difference(&nv_ids).collect();
    assert_eq!(head_survivors.len(), 2, "other 2 load (CHECK-20: 2 survive)");
    // Full-file intersection (the tail may overlap too — measured, not baked).
    let fb_ids = distinct_ids(&fb_scan);
    let full_overlap: BTreeSet<String> =
        fb_ids.intersection(&nv_ids).cloned().collect();
    // Distinct-count arithmetic (line totals would double-count the
    // intra-file dupes CHECK-20 found).
    let expected_inserted =
        (fb_ids.len() + nv_ids.len() - full_overlap.len()) as u64;

    let dir = tmpdir("out0");
    let db = dir.join("db.sqlite");
    let mut conn = setup_db(&db);
    let union_ids: BTreeSet<String> =
        fb_ids.union(&nv_ids).cloned().collect();
    eprintln!("[fb9] seeding {} chunks...", union_ids.len());
    seed_chunks(&mut conn, &union_ids);
    eprintln!("[fb9] seeded; loading out0 joint...");
    let cfg = mixed_cfg(&db, vec![nv.clone(), fb.clone()]);
    let report = load_embeddings(&cfg, &mut conn).unwrap();
    eprintln!("[fb9] loaded: inserted={}", report.stats.inserted);
    assert_eq!(
        report.stats.inserted, expected_inserted,
        "joint out0 load inserts distinct chunk_ids only"
    );
    assert_eq!(report.stats.rejected_dims_mismatch, 0);
    // file_pairs[(fb_out0, nv_out0)] == full cross-file overlap.
    let pk = pair("embed6_fb_out0.jsonl", "embed6_out0.jsonl.tmp");
    assert_eq!(
        report.dedup.file_pairs.get(&pk),
        Some(&(full_overlap.len() as u64)),
        "file_pairs must equal the re-measured cross-file overlap"
    );
    // Pre-flight AFTER: mixed file → MixedFileNotApplicable recorded.
    let prov = report
        .provenance
        .iter()
        .find(|p| p.file.ends_with("embed6_fb_out0.jsonl"))
        .expect("out0 provenance");
    assert!(
        matches!(
            prov.model_file_verdict,
            Some(ModelFileVerdict::MixedFileNotApplicable { .. })
        ),
        "out0 verdict after wiring: {:?}",
        prov.model_file_verdict
    );
    // Byte-identity of the surviving NVIDIA vectors: every overlapping
    // chunk's DB blob must equal the .tmp file's f32 LE bytes.
    let nv_bytes = embedding_bytes_for(&nv, &full_overlap);
    assert_eq!(nv_bytes.len(), full_overlap.len());
    for cid in &full_overlap {
        let models = db_models_for(&conn, cid);
        assert_eq!(models.len(), 1, "{cid}: exactly one winner row");
        assert!(
            models[0].starts_with("nvidia/nemotron-"),
            "{cid}: winner is NVIDIA, got {}",
            models[0]
        );
        let blob = db_blob(&conn, cid, &models[0]).unwrap();
        assert_eq!(
            &blob,
            nv_bytes.get(cid).unwrap(),
            "{cid}: surviving NVIDIA vector must be byte-identical to the .tmp file"
        );
    }
    // The other 2: gemini rows load, bytes match the out0 file.
    let surv_set: BTreeSet<String> =
        head_survivors.iter().map(|s| s.to_string()).collect();
    let fb_bytes = embedding_bytes_for(&fb, &surv_set);
    for cid in &surv_set {
        let models = db_models_for(&conn, cid);
        assert_eq!(models, vec!["gemini-embedding-001".to_string()]);
        let blob = db_blob(&conn, cid, "gemini-embedding-001").unwrap();
        assert_eq!(
            &blob,
            fb_bytes.get(cid).unwrap(),
            "{cid}: surviving gemini vector must be byte-identical to the out0 file"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// U2 live: out1 joint dedup 96/98 over 97 DISTINCT head ids (1 survivor)
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_out1_joint_dedup_96_98() {
    live_gate();
    let wd = work_dir();
    let nv = wd.join("embed6_out1.jsonl.tmp");
    let fb = wd.join("embed6_fb_out1.jsonl");
    let nv_scan = scan_file(&nv);
    let fb_scan = scan_file(&fb);
    assert_eq!(fb_scan.total_lines, 26_829, "out1 final line count");
    assert_eq!(nv_scan.total_lines, 14_926, "NVIDIA out1 .tmp line count");
    // Gemini head = first 98 physical lines of out1.
    let head_rows: Vec<&String> = fb_scan.ids[..98].iter().flatten().collect();
    let head_ids: BTreeSet<String> = head_rows.iter().map(|s| s.to_string()).collect();
    // Direct chunk_id measurement (load-prep + this test): 98 head
    // ROWS and 98 DISTINCT head chunk_ids — there is NO chunk_id in
    // both the head and the tail. Check-20's 1-survivor inference
    // from line-excess arithmetic was wrong; the FB9 writer's 2 was
    // right. Both survivors are NVIDIA-422 rejects (load-prep
    // check20-reconciliation.json: survivors_in_nv422 = 4, the 2
    // here + the 2 from out0).
    assert_eq!(head_rows.len(), 98, "gemini head rows");
    assert_eq!(
        head_ids.len(),
        98,
        "distinct gemini-head chunk_ids (no head/tail duplicate)"
    );
    let tail_ids: BTreeSet<String> = fb_scan.ids[98..]
        .iter()
        .flatten()
        .cloned()
        .collect();
    let head_tail_dupes: Vec<&String> =
        head_ids.intersection(&tail_ids).collect();
    assert!(
        head_tail_dupes.is_empty(),
        "no chunk_id in both the gemini head and the mistral tail: {head_tail_dupes:?}"
    );
    let nv_ids = distinct_ids(&nv_scan);
    let head_overlap: BTreeSet<String> =
        head_ids.intersection(&nv_ids).cloned().collect();
    assert_eq!(
        head_overlap.len(),
        96,
        "RE-MEASURED at test time: gemini-head ∩ NVIDIA out1"
    );
    let survivors: Vec<&String> = head_ids.difference(&nv_ids).collect();
    assert_eq!(survivors.len(), 2, "2 gemini survivors from out1");
    let fb_ids = distinct_ids(&fb_scan);
    let full_overlap: BTreeSet<String> =
        fb_ids.intersection(&nv_ids).cloned().collect();
    let expected_inserted =
        (fb_ids.len() + nv_ids.len() - full_overlap.len()) as u64;

    let dir = tmpdir("out1");
    let db = dir.join("db.sqlite");
    let mut conn = setup_db(&db);
    let union_ids: BTreeSet<String> =
        fb_ids.union(&nv_ids).cloned().collect();
    seed_chunks(&mut conn, &union_ids);
    let cfg = mixed_cfg(&db, vec![nv.clone(), fb.clone()]);
    let report = load_embeddings(&cfg, &mut conn).unwrap();
    assert_eq!(report.stats.inserted, expected_inserted);
    let pk = pair("embed6_fb_out1.jsonl", "embed6_out1.jsonl.tmp");
    assert_eq!(
        report.dedup.file_pairs.get(&pk),
        Some(&(full_overlap.len() as u64)),
        "file_pairs must equal the re-measured cross-file overlap"
    );
    let prov = report
        .provenance
        .iter()
        .find(|p| p.file.ends_with("embed6_fb_out1.jsonl"))
        .expect("out1 provenance");
    assert!(
        matches!(
            prov.model_file_verdict,
            Some(ModelFileVerdict::MixedFileNotApplicable { .. })
        ),
        "out1 verdict after wiring: {:?}",
        prov.model_file_verdict
    );
    // Both survivors load under gemini with byte-identical vectors.
    let surv_set: BTreeSet<String> =
        survivors.iter().map(|s| s.to_string()).collect();
    let fb_bytes = embedding_bytes_for(&fb, &surv_set);
    for surv in &survivors {
        let models = db_models_for(&conn, surv);
        assert_eq!(models, vec!["gemini-embedding-001".to_string()]);
        assert_eq!(
            &db_blob(&conn, surv, "gemini-embedding-001").unwrap(),
            fb_bytes.get(*surv).unwrap(),
            "{surv}: surviving gemini vector must be byte-identical"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// U2 live: mistral+cohere counted N (expected 0) + 10/10 fixture
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_mistral_cohere_counted_n() {
    live_gate();
    let wd = work_dir();
    // Mistral tails (out0 lines 795+, out1 lines 99+) vs the STALE
    // cohere .tmp files (excluded from the load — this is a
    // measurement, not a load input).
    for (fb_name, head_len, cohere_name) in [
        ("embed6_fb_out0.jsonl", 794usize, "embed6_fb_cohere_out0.jsonl.tmp"),
        ("embed6_fb_out1.jsonl", 98usize, "embed6_fb_cohere_out1.jsonl.tmp"),
    ] {
        let fb_scan = scan_file(&wd.join(fb_name));
        let tail_ids: BTreeSet<String> = fb_scan.ids[head_len..]
            .iter()
            .flatten()
            .cloned()
            .collect();
        let co_scan = scan_file(&wd.join(cohere_name));
        let co_ids = distinct_ids(&co_scan);
        let overlap: BTreeSet<String> =
            tail_ids.intersection(&co_ids).cloned().collect();
        assert_eq!(
            overlap.len(),
            0,
            "mistral+cohere counted N for {fb_name}: expected 0 (CHECK-20 C2)"
        );
    }

    // Fixture: 10 chunks under mistral AND cohere; mistral wins 10/10
    // by plan order, and the mistral vector BYTES survive.
    let dir = tmpdir("mc");
    let db = dir.join("db.sqlite");
    let mut conn = setup_db(&db);
    let mut ids = BTreeSet::new();
    for i in 0..10 {
        let cid = format!("mc{}", i);
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES (?1, ?2, ?3)",
            rusqlite::params![cid, format!("sh-{}", cid), "t"],
        )
        .unwrap();
        ids.insert(cid);
    }
    let mut mistral_lines = Vec::new();
    let mut cohere_lines = Vec::new();
    for i in 0..10 {
        let cid = format!("mc{}", i);
        mistral_lines.push(format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{},\"model\":\"mistral-embed\"}}",
            cid,
            vec_json(1024, 1.0 + i as f32, 0.0)
        ));
        cohere_lines.push(format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{},\"model\":\"embed-english-v3.0\"}}",
            cid,
            vec_json(1024, 9.0 + i as f32, 0.0)
        ));
    }
    let mf = dir.join("m.jsonl");
    let cf = dir.join("c.jsonl");
    std::fs::write(&mf, mistral_lines.join("\n")).unwrap();
    std::fs::write(&cf, cohere_lines.join("\n")).unwrap();
    let cfg = mixed_cfg(&db, vec![cf.clone(), mf.clone()]);
    let report = load_embeddings(&cfg, &mut conn).unwrap();
    assert_eq!(report.stats.inserted, 10);
    // per_model_counts is keyed "model|config".
    assert_eq!(
        report
            .per_model_counts
            .get("mistral-embed|mistral-embed/passage/float32"),
        Some(&10),
        "mistral wins 10/10"
    );
    assert_eq!(
        report
            .per_model_counts
            .get("embed-english-v3.0|embed-english-v3.0/search_document/float32"),
        None
    );
    for i in 0..10 {
        let cid = format!("mc{}", i);
        let models = db_models_for(&conn, &cid);
        assert_eq!(models, vec!["mistral-embed".to_string()]);
        let want = embedding_bytes_of_line(&mistral_lines[i]);
        assert_eq!(
            &db_blob(&conn, &cid, "mistral-embed").unwrap(),
            &want,
            "{cid}: mistral vector bytes survive"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// A JSON vector of `dims` floats, all `val` except the first `first`.
fn vec_json(dims: usize, first: f32, val: f32) -> String {
    let mut s = String::with_capacity(dims * 4);
    s.push('[');
    s.push_str(&first.to_string());
    for _ in 1..dims {
        s.push(',');
        s.push_str(&val.to_string());
    }
    s.push(']');
    s
}

// ---------------------------------------------------------------------------
// U4 live: pre-flight BEFORE (old behavior) on out0+model0 / out1+model1
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_preflight_before_out0_out1() {
    live_gate();
    let wd = work_dir();
    // BEFORE (isolated, old behavior): the first-row model disagrees
    // with the sidecar — PresentMismatch. AFTER (live load) the same
    // files load with MixedFileNotApplicable (asserted in the joint
    // tests above, which record the verdict on the report).
    for name in ["embed6_fb_out0.jsonl", "embed6_fb_out1.jsonl"] {
        let v = check_model_files(&wd.join(name), "gemini-embedding-001", DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .expect("fb file with a model file");
        match v {
            ModelFileVerdict::PresentMismatch {
                file_model,
                rows_model,
                ..
            } => {
                assert_eq!(file_model, "mistral-embed");
                assert_eq!(rows_model, "gemini-embedding-001");
            }
            other => panic!("{name}: expected PresentMismatch, got {other:?}"),
        }
    }
    // model2: the UNPREFIXED embed6_fb_model2.json is STILL MISSING —
    // the mistral supervisor wrote its model file provider-prefixed
    // (embed6_fb_mistral_model2.json), which the loader DOES resolve
    // (single candidate → PresentMatch for mistral rows).
    assert!(
        !wd.join("embed6_fb_model2.json").exists(),
        "unprefixed model2 must still be missing"
    );
    let v = check_model_files(
        &wd.join("embed6_fb_mistral_out2.jsonl"),
        "mistral-embed",
        DEFAULT_MAX_PROVIDER_BYTES,
    )
    .unwrap();
    assert!(
        matches!(
            v,
            Some(ModelFileVerdict::PresentMatch { ref model, .. })
                if model == "mistral-embed"
        ),
        "mistral_out2 verdict (prefixed file): {v:?}"
    );
}

// ---------------------------------------------------------------------------
// U2 live: three-way joint load over the whole §16 set + dedup report
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_three_way_joint_load() {
    live_gate();
    let wd = work_dir();
    let nv_names = [
        "embed6_out0.jsonl.tmp",
        "embed6_out1.jsonl.tmp",
        "embed6_out2.jsonl.tmp",
        "embed6_out3.jsonl.tmp",
        "embed6_out4.jsonl.tmp",
        "embed6_out5.jsonl.tmp",
    ];
    let fb_names = [
        "embed6_fb_out0.jsonl",
        "embed6_fb_mistral_out2.jsonl",
        "embed6_fb_out3.jsonl",
        "embed6_fb_out4.jsonl",
        "embed6_fb_out1.jsonl",
        "embed6_fb_out5.jsonl",
    ];
    let mut files: Vec<PathBuf> = nv_names
        .iter()
        .map(|n| wd.join(n))
        .chain(fb_names.iter().map(|n| wd.join(n)))
        .collect();
    // All load-set chunk_ids (re-measured here; CHECK-20: 249,378).
    let mut all_ids = BTreeSet::new();
    let mut total_lines = 0u64;
    for f in &files {
        let scan = scan_file(f);
        total_lines += scan.total_lines;
        all_ids.extend(distinct_ids(&scan));
    }
    assert_eq!(total_lines, 291_834, "gross load-set lines");
    assert_eq!(all_ids.len(), 249_378, "CHECK-20 distinct chunk_ids");

    let dir = tmpdir("threeway");
    let db = dir.join("db.sqlite");
    let mut conn = setup_db(&db);
    seed_chunks(&mut conn, &all_ids);
    let cfg = mixed_cfg(&db, files.clone());
    let report = load_embeddings(&cfg, &mut conn).unwrap();
    assert_eq!(
        report.stats.inserted, 249_378,
        "CHECK-20 expected NET load (not ~290,906)"
    );
    assert_eq!(report.stats.dupe, 96, "96 intra-file dupes (CHECK-20)");
    // The 96 are all same-model (nemotron-3, nemotron-3) repeats;
    // 16 have identical vectors, 80 differ (load-prep
    // nvidia_out1_dup_vector_check) — the differing 80 are counted
    // as dupe_vector_mismatch IN ADDITION to dupe.
    assert_eq!(
        report.stats.dupe_vector_mismatch, 80,
        "80 of the 96 dupes carry a different vector"
    );
    let dropped: u64 = report.dedup.dropped.values().sum::<u64>()
        + report.dedup.skipped_lower_priority.values().sum::<u64>();
    assert_eq!(
        dropped, 42_360,
        "drops = overlap 42,320 + 40 intra-fallback dupes"
    );
    let expected_per_model: HashMap<String, u64> = HashMap::from([
        (
            "mistral-embed|mistral-embed/passage/float32".to_string(),
            135_905,
        ),
        (
            "nvidia/nemotron-3-embed-1b|nemotron-3-embed-1b/passage/float32"
                .to_string(),
            80_536,
        ),
        (
            "gemini-embedding-001|gemini-embedding-001/passage/float32".to_string(),
            4,
        ),
        (
            "embed-english-v3.0|embed-english-v3.0/search_document/float32"
                .to_string(),
            21_088,
        ),
        (
            "nvidia/nemotron-3.5-embed-1b|nemotron-3.5-embed-1b/passage/float32"
                .to_string(),
            11_845,
        ),
    ]);
    assert_eq!(
        report.per_model_counts, expected_per_model,
        "per-model inserts must match the load-prep independent run"
    );
    // file_pairs carries the out0 cross-file overlap (re-measured).
    let pk = pair("embed6_fb_out0.jsonl", "embed6_out0.jsonl.tmp");
    let fb0 = distinct_ids(&scan_file(&wd.join("embed6_fb_out0.jsonl")));
    let nv0 = distinct_ids(&scan_file(&wd.join("embed6_out0.jsonl.tmp")));
    let ov0 = fb0.intersection(&nv0).count();
    assert_eq!(report.dedup.file_pairs.get(&pk), Some(&(ov0 as u64)));

    // Build WO-FB9.dedup-report.json from the LoadReport.
    let loaded_files: Vec<LoadedFileEntry> = files
        .iter()
        .map(|f| LoadedFileEntry {
            path: f.display().to_string(),
            sha256: sha256_file(f).unwrap(),
        })
        .collect();
    let input_hash_input: String = loaded_files
        .iter()
        .map(|e| format!("{}:{}\n", e.path, e.sha256))
        .collect();
    let verdicts: Vec<ModelFileVerdictEntry> = report
        .provenance
        .iter()
        .filter_map(|p| {
            let v = p.model_file_verdict.clone()?;
            let file_model = match &v {
                ModelFileVerdict::PresentMatch { model, .. } => Some(model.clone()),
                ModelFileVerdict::PresentMismatch { file_model, .. } => {
                    Some(file_model.clone())
                }
                _ => None,
            };
            Some(ModelFileVerdictEntry {
                path: p.file.clone(),
                verdict: v,
                file_model,
            })
        })
        .collect();
    let out_path = fb_durable_dir().join("workorders/WO-FB9.dedup-report.json");
    let audit_report = DedupAuditReport {
        work_order: "WO-FB9".to_string(),
        loaded_files,
        dedup: report.dedup.clone(),
        audit: report.audit_dedup.clone().expect("audit_dedup present"),
        model_file_verdicts: verdicts,
        report_path: out_path.clone(),
        generated_at: now_iso(),
        input_hash: {
            use sha2::Digest;
            let mut h = sha2::Sha256::new();
            h.update(input_hash_input.as_bytes());
            etl_load_embeddings::sha256_hex(&h.finalize())
        },
    };
    let sha = write_dedup_report(&audit_report, &out_path).unwrap();
    assert!(out_path.exists());
    println!("WO-FB9.dedup-report.json sha256={sha}");
    let _ = std::fs::remove_dir_all(&dir);
    // Keep `files` alive for the assertion above (it is moved by cfg).
    let _ = &files;
}

// ---------------------------------------------------------------------------
// U3 live: multi-range manifest derived from the real files
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn live_manifest_multi_range() {
    live_gate();
    let wd = work_dir();
    let frozen: [u64; 6] = [2502, 1374, 2695, 1853, 1886, 1535];
    let nv: Vec<(PathBuf, u64)> = (0..6)
        .map(|i| (wd.join(format!("embed6_out{i}.jsonl.tmp")), frozen[i]))
        .collect();
    let fb: Vec<PathBuf> = [
        "embed6_fb_out0.jsonl",
        "embed6_fb_out1.jsonl",
        "embed6_fb_mistral_out2.jsonl",
        "embed6_fb_out3.jsonl",
        "embed6_fb_out4.jsonl",
        "embed6_fb_out5.jsonl",
    ]
    .iter()
    .map(|n| wd.join(n))
    .collect();
    let manifest_out = wd.join("embed6_boundary_manifest.json");
    let (manifest, _) =
        derive_boundary_manifest(&nv, &fb, Some(&manifest_out), DEFAULT_MAX_PROVIDER_BYTES).unwrap();

    // out0: [0,794) gemini @3072d + [794,26462) mistral @1024d.
    let g0 = &manifest.fallback_files["embed6_fb_out0.jsonl"];
    assert_eq!(g0.ranges.len(), 2);
    assert_eq!(g0.ranges[0].model, "gemini-embedding-001");
    assert_eq!((g0.ranges[0].line_start, g0.ranges[0].line_end), (0, 794));
    assert_eq!(g0.ranges[0].dims, 3072);
    assert_eq!(g0.ranges[1].model, "mistral-embed");
    assert_eq!((g0.ranges[1].line_start, g0.ranges[1].line_end), (794, 26_462));
    assert_eq!(g0.ranges[1].dims, 1024);
    // out1: [0,98) gemini + [98,26829) mistral.
    let g1 = &manifest.fallback_files["embed6_fb_out1.jsonl"];
    assert_eq!(g1.ranges.len(), 2);
    assert_eq!((g1.ranges[0].line_start, g1.ranges[0].line_end), (0, 98));
    assert_eq!((g1.ranges[1].line_start, g1.ranges[1].line_end), (98, 26_829));
    // mistral_out2: single range, genuinely single-model.
    let g2 = &manifest.fallback_files["embed6_fb_mistral_out2.jsonl"];
    assert_eq!(g2.ranges.len(), 1);
    assert_eq!(g2.ranges[0].model, "mistral-embed");
    // NVIDIA out0: frozen boundary [0,2502) 3.5 + [2502,15894) 3.
    let n0 = &manifest.files["embed6_out0.jsonl.tmp"];
    assert_eq!(n0.ranges.len(), 2);
    assert_eq!((n0.ranges[0].line_start, n0.ranges[0].line_end), (0, 2502));
    assert_eq!((n0.ranges[1].line_start, n0.ranges[1].line_end), (2502, 15_894));

    // Verify PASSES on the re-derived manifest (loaded back from disk).
    let mut all: Vec<PathBuf> = nv.iter().map(|(p, _)| p.clone()).collect();
    all.extend(fb.iter().cloned());
    let reloaded = BoundaryManifest::load(&manifest_out, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
    verify_boundary_manifest(&reloaded, &all, DEFAULT_MAX_PROVIDER_BYTES).unwrap();

    // Verify FAILS LOUD on the single-range-for-mixed lie.
    let mut lie: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_out).unwrap())
            .unwrap();
    lie["fallback_files"]["embed6_fb_out0.jsonl"]["ranges"] =
        serde_json::json!([{
            "model": "gemini-embedding-001",
            "config": "gemini-embedding-001/passage/float32",
            "dims": 3072,
            "line_start": 0,
            "line_end": 26462
        }]);
    let lie_path = tmpdir("lie").join("manifest-lie.json");
    std::fs::write(&lie_path, serde_json::to_string_pretty(&lie).unwrap())
        .unwrap();
    let lie_manifest = BoundaryManifest::load(&lie_path, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
    let err = verify_boundary_manifest(&lie_manifest, &all, DEFAULT_MAX_PROVIDER_BYTES).unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("single-range"),
        "verify must fail loud on single-range-for-mixed, got: {msg}"
    );
}

// ---------------------------------------------------------------------------
// U1/U4 synthetic edges: triples, whole-file rejection, mixed + two
// disagreeing model files, no-model-no-manifest, row-500 rejection
// ---------------------------------------------------------------------------

fn fixture_row(cid: &str, model: Option<&str>, dims: usize) -> String {
    match model {
        Some(m) => format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{},\"model\":\"{}\"}}",
            cid,
            vec_json(dims, 1.0, 0.0),
            m
        ),
        None => format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{}}}",
            cid,
            vec_json(dims, 1.0, 0.0)
        ),
    }
}

fn fixture_cfg(db: &Path, files: Vec<PathBuf>) -> LoadConfig {
    mixed_cfg(db, files)
}

#[test]
#[ignore]
fn live_synthetic_edges() {
    live_gate();
    let dir = tmpdir("edges");
    let db = dir.join("db.sqlite");
    let mut conn = setup_db(&db);
    for (cid, text) in [("g1", "hello"), ("m1", "world")] {
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES (?1, ?2, ?3)",
            rusqlite::params![cid, format!("sh-{cid}"), text],
        )
        .unwrap();
    }
    // (a) mismatch-rejection triples: 2 mismatches, 0 loaded.
    let p = dir.join("triples.jsonl");
    std::fs::write(
        &p,
        [
            fixture_row("g1", Some("gemini-embedding-001"), 1024),
            fixture_row("m1", Some("mistral-embed"), 3072),
        ]
        .join("\n"),
    )
    .unwrap();
    let report = load_embeddings(&fixture_cfg(&db, vec![p]), &mut conn).unwrap();
    assert_eq!(report.stats.rejected_dims_mismatch, 2);
    assert_eq!(report.stats.inserted, 0);

    // (b) single-model file + disagreeing model file → whole-file rejection.
    let single = dir.join("embed6_fb_out9.jsonl");
    std::fs::write(
        &single,
        [fixture_row("m1", Some("mistral-embed"), 1024)].join("\n"),
    )
    .unwrap();
    std::fs::write(
        dir.join("embed6_fb_model9.json"),
        "{\"model\": \"gemini-embedding-001\"}",
    )
    .unwrap();
    let err = load_embeddings(&fixture_cfg(&db, vec![single.clone()]), &mut conn)
        .unwrap_err();
    assert!(
        format!("{err}").contains("model file mismatch"),
        "single-model mismatch must reject whole, got: {err}"
    );

    // (c) SAME two disagreeing model files, MIXED rows → loads with
    // MixedFileNotApplicable (check_model_files is never called).
    std::fs::write(
        dir.join("embed6_fb_mistral_model9.json"),
        "{\"model\": \"mistral-embed\"}",
    )
    .unwrap();
    std::fs::write(
        dir.join("embed6_fb_model9.json"),
        "{\"model\": \"gemini-embedding-001\"}",
    )
    .unwrap();
    std::fs::write(
        &single,
        [
            fixture_row("g1", Some("gemini-embedding-001"), 3072),
            fixture_row("m1", Some("mistral-embed"), 1024),
        ]
        .join("\n"),
    )
    .unwrap();
    let report =
        load_embeddings(&fixture_cfg(&db, vec![single.clone()]), &mut conn).unwrap();
    assert_eq!(report.stats.inserted, 2);
    let prov = &report.provenance[0];
    assert!(
        matches!(
            prov.model_file_verdict,
            Some(ModelFileVerdict::MixedFileNotApplicable { .. })
        ),
        "mixed + two disagreeing model files: {:?}",
        prov.model_file_verdict
    );

    // (d) no-model-no-manifest → whole-file rejection.
    let nomodel = dir.join("nomodel.jsonl");
    std::fs::write(&nomodel, [fixture_row("m1", None, 1024)].join("\n")).unwrap();
    let err = load_embeddings(&fixture_cfg(&db, vec![nomodel]), &mut conn)
        .unwrap_err();
    assert!(
        format!("{err}").contains("no per-row model and no manifest"),
        "no-model-no-manifest must reject whole, got: {err}"
    );

    // (e) row 500 without a model → that row rejected, the other 500 load.
    let late = dir.join("late.jsonl");
    let mut rows = Vec::new();
    for i in 0..501 {
        let cid = format!("r{i}");
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES (?1, ?2, ?3)",
            rusqlite::params![cid, format!("sh-{cid}"), "t"],
        )
        .unwrap();
        if i == 500 {
            rows.push(fixture_row(&cid, None, 1024));
        } else {
            rows.push(fixture_row(&cid, Some("mistral-embed"), 1024));
        }
    }
    std::fs::write(&late, rows.join("\n")).unwrap();
    let report = load_embeddings(&fixture_cfg(&db, vec![late]), &mut conn).unwrap();
    assert_eq!(report.stats.inserted, 500);
    assert_eq!(report.stats.lines, 501);
    assert!(!report.rejected_files.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// U3: the corrected label must not survive anywhere it is asserted.
// The phrase is built by join so this file itself does not contain it.
// ---------------------------------------------------------------------------

#[test]
#[ignore]
fn provenance_label_grep() {
    live_gate();
    let phrase = ["stale", "mistral", "partial"].join(" ");
    // Loader crate src/: NOTHING.
    let crate_src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut crate_hits = Vec::new();
    for entry in walk_rs(&crate_src) {
        let text = std::fs::read_to_string(&entry).unwrap();
        if text.contains(&phrase) {
            crate_hits.push(entry);
        }
    }
    assert!(
        crate_hits.is_empty(),
        "loader crate must not contain the label: {crate_hits:?}"
    );
    // fb-durable docs: ONLY the WO (quoting it to correct it), the
    // factory log (quoting it), and the signed INTEGRATION-LOG (the
    // correction record). Data dirs (work/, probe/, differential/,
    // cf-live-proof/) are not docs.
    let base = fb_durable_dir();
    let skip_dirs = ["work", "probe", "differential", "cf-live-proof"];
    let allowed: BTreeSet<String> = BTreeSet::from([
        "workorders/WO-FB9.txt".to_string(),
        "logs/fb9.log".to_string(),
        "INTEGRATION-LOG.md".to_string(),
    ]);
    let mut hits = BTreeSet::new();
    let mut stack = vec![base.clone()];
    while let Some(d) = stack.pop() {
        for entry in std::fs::read_dir(&d).unwrap() {
            let entry = entry.unwrap();
            let p = entry.path();
            let rel = p.strip_prefix(&base).unwrap().to_string_lossy().to_string();
            if p.is_dir() {
                if !skip_dirs.contains(&p.file_name().unwrap().to_string_lossy().as_ref())
                {
                    stack.push(p);
                }
                continue;
            }
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if !["md", "txt", "json", "log"].contains(&ext) {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(&p) {
                if text.contains(&phrase) {
                    hits.insert(rel);
                }
            }
        }
    }
    assert_eq!(
        hits, allowed,
        "phrase must occur ONLY in the three correcting records"
    );
}

fn walk_rs(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        if p.is_dir() {
            out.extend(walk_rs(&p));
        } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
            out.push(p);
        }
    }
    out
}
