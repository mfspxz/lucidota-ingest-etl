//! Merge embeddings into chained `chunks.jsonl` via an offset index.
//!
//! Rust port of `bin/merge_embeddings.py` (Phase E of the integration
//! programme, under Zack's 100% Rust order, 2026-11-18). Same CLI, same
//! file formats, same stdout log lines, same fail behavior — a run of
//! the Python script and a run of this binary on identical inputs
//! produce byte-identical outputs (verified by the differential
//! test in `tests/differential_vs_python.rs`, with goldens
//! produced by the Python reference in
//! `tests/fixtures/differential/`; the original out-of-repo
//! runner was `tmp/programme/merge-embed-test/diff_test.py`).
//!
//! CLI: `merge-embeddings <noembed_dir> <emb_path> <out_dir> <model>`
//! (fewer than 4 positionals is a usage error, exit 2; extra args are
//! rejected — the Python `sys.argv[1:5]` slice ignored extras and
//! exited 1 on a short unpack, the clap CLI does neither).
//!
//! This library is the single implementation behind both the
//! `merge-embeddings` shim binary and the `chimney merge-embeddings`
//! subcommand: same [`Args`], same [`run_cli`], so the two
//! invocations cannot drift apart.
//!
//! Method (unchanged from the Python): build a small `chunk_id` ->
//! file-offset index over the embeddings file, then stream the
//! no-embed `chunks.jsonl`, seeking to read each embedding on demand
//! (~10MB RAM, not 1GB). The hash chain is recomputed with the
//! embedding fields appended to each payload.
//!
//! Byte-compat notes (all deliberate, all covered by the differential
//! test):
//! - Payload canonicalization is Python `json.dumps` with tight
//!   separators and `ensure_ascii=False`, including Python's float
//!   `repr` (see `pyjson.rs`). Key order is the input file's order
//!   with the four embedding fields appended (or replaced in place).
//! - The `run-params.json` patch is Python `json.dump(indent=2)`
//!   (`ensure_ascii=True`, no trailing newline), and the
//!   `embeddings_merge_tool` label keeps the Python script's name
//!   verbatim — it is a provenance string the Python tool wrote, and
//!   changing it would break byte-compat with Python-produced runs.
//! - File copies are `shutil.copy2` semantics: content + permission
//!   bits + atime/mtime (via the `filetime` crate).
//! - `record_id` is interpolated into the output line RAW (no JSON
//!   escaping), exactly like the Python string concatenation.
//! - Error TEXT differs from Python (no tracebacks; one `[merge]
//!   FATAL: ...` line on stderr) but exit codes match (0 ok, 1 any
//!   failure), and partial `chunks.jsonl` output on a mid-run failure
//!   is identical (flushed before the error propagates).
//! - The merge loop emulates Python text-mode universal newlines:
//!   chunk lines split on `\n`, `\r\n`, and lone `\r`.
//!
//! Known micro-deltas vs Python (all outside the pipeline's input
//! domain; see `pyjson.rs` header for the JSON-layer ones):
//! - A non-string `chunk_id` in the embeddings file counts toward the
//!   printed index size (matching Python's `len(index)`) but can never
//!   satisfy a lookup; Python would match a non-string `chunk_id` in
//!   a chunk payload against an identical non-string key. No producer
//!   emits non-string chunk_ids.
//! - A non-scalar `seq` (array/object) errors here; Python would
//!   `repr` it into the line. `seq` is always an int in practice.

/// Order-preserving JSON parser + Python-exact serializer. Public
/// since D1: the differential test (`tests/differential_vs_python.rs`)
/// builds its fixtures with the same canonicalization the merge
/// uses — the differential evidence itself lives in the checked-in
/// golden outputs (produced by the real Python reference), not in
/// the fixture builder.
pub mod pyjson;

use clap::Parser;
use pyjson::{parse as parse_json, to_canonical, to_pretty2, JVal};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use thiserror::Error;

/// Provenance label written into run-params.json. Kept verbatim from
/// the Python tool for byte-compat (see the module docs).
const TOOL_LABEL: &str =
    "bin/merge_embeddings.py (offset-index streaming, chain recomputed)";

#[derive(Debug, Error)]
enum MergeError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid JSON: {0}")]
    Json(String),
    #[error("missing embedding for {0}")]
    MissingEmbedding(String),
    #[error("{0}")]
    Message(String),
}

/// SHA-256 hex, same one-liner as `ingest-etl/src/ingest_stages.rs`.
fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Python `bytes.strip()`: ASCII whitespace on both ends.
fn trim_ascii_ws(mut b: &[u8]) -> &[u8] {
    fn is_ws(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
    }
    while let Some((&first, rest)) = b.split_first() {
        if !is_ws(first) {
            break;
        }
        b = rest;
    }
    while let Some((&last, rest)) = b.split_last() {
        if !is_ws(last) {
            break;
        }
        b = rest;
    }
    b
}

/// `shutil.copy2`: content + permission bits (`fs::copy` on Unix) +
/// atime/mtime (via `filetime`).
fn copy2(src: &Path, dst: &Path) -> Result<(), MergeError> {
    fs::copy(src, dst)?;
    let md = fs::metadata(src)?;
    let mtime = filetime::FileTime::from_last_modification_time(&md);
    if md.accessed().is_ok() {
        filetime::set_file_times(dst, filetime::FileTime::from_last_access_time(&md), mtime)?;
    } else {
        filetime::set_file_mtime(dst, mtime)?;
    }
    Ok(())
}

/// Build the `chunk_id` -> byte-offset index over the embeddings file.
/// Returns the map (string chunk_ids only) plus the index size as
/// Python would print it: `len(index)` counts every parsed line whose
/// `chunk_id` exists and is hashable (i.e. not an array/object),
/// deduplicated by key. Lines that fail to parse, or lack `chunk_id`,
/// are skipped exactly like the Python `try/except: continue`.
fn build_index(emb_path: &Path) -> Result<(HashMap<String, u64>, usize), MergeError> {
    let f = File::open(emb_path)?;
    let mut reader = BufReader::new(f);
    let mut index: HashMap<String, u64> = HashMap::new();
    // Distinct non-string hashable chunk_ids (ints, floats, bools,
    // null), counted for `len(index)` but never looked up: chunk
    // payloads carry string chunk_ids, so these can never match.
    let mut other_keys: HashSet<String> = HashSet::new();
    let mut off: u64 = 0;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        let n = reader.read_until(b'\n', &mut buf)?;
        if n == 0 {
            break;
        }
        let line_off = off;
        off += n as u64;
        let line = trim_ascii_ws(&buf);
        if line.is_empty() {
            continue;
        }
        let Ok(v) = parse_json(line) else {
            continue;
        };
        let Some(cid) = v.get("chunk_id") else {
            continue;
        };
        match cid {
            JVal::Str(s) => {
                index.insert(s.clone(), line_off);
            }
            JVal::Array(_) | JVal::Object(_) => {
                // Unhashable in Python: TypeError -> skipped.
                continue;
            }
            other => {
                other_keys.insert(to_canonical(other));
            }
        }
    }
    let size = index.len() + other_keys.len();
    Ok((index, size))
}

/// The merge loop: stream `chunks.jsonl`, attach embeddings, recompute
/// the hash chain. Returns the record count. The caller flushes `out`
/// even when this returns Err (Python's buffered writer flushes on
/// interpreter shutdown, so partial output survives a mid-run failure
/// in both implementations).
fn merge_loop(
    index: &HashMap<String, u64>,
    emb: &mut BufReader<File>,
    fin: File,
    out: &mut BufWriter<File>,
    model: &str,
) -> Result<usize, MergeError> {
    let mut reader = BufReader::new(fin);
    let mut prev = "GENESIS".to_string();
    let mut n: usize = 0;
    let mut buf: Vec<u8> = Vec::new();
    let mut ebuf: Vec<u8> = Vec::new();
    loop {
        buf.clear();
        let m = reader.read_until(b'\n', &mut buf)?;
        if m == 0 {
            break;
        }
        // Universal-newline emulation (Python text mode splits on
        // \n, \r\n, and lone \r).
        for piece in buf.split(|&b| b == b'\r') {
            let line = trim_ascii_ws(piece);
            if line.is_empty() {
                continue;
            }
            let mut rec = parse_json(line).map_err(MergeError::Json)?;
            let rec_obj = match &mut rec {
                JVal::Object(_) => &mut rec,
                _ => {
                    return Err(MergeError::Message(
                        "chunk record is not a JSON object".to_string(),
                    ));
                }
            };
            let payload = match rec_obj.get_mut("payload") {
                Some(p) if p.is_object() => p,
                Some(_) => {
                    return Err(MergeError::Message(
                        "chunk payload is not a JSON object".to_string(),
                    ));
                }
                None => {
                    return Err(MergeError::Message(
                        "chunk record has no 'payload'".to_string(),
                    ));
                }
            };
            let cid = match payload.get("chunk_id") {
                Some(JVal::Str(s)) => s.clone(),
                Some(other) => {
                    // Python would look a non-string key up in the
                    // index; only a pathological same-typed emb key
                    // could match (see module docs). Report the miss
                    // with Python's f-string rendering.
                    let shown = other.py_str().unwrap_or_else(|| to_canonical(other));
                    return Err(MergeError::MissingEmbedding(shown));
                }
                None => String::new(),
            };
            let off = match index.get(&cid) {
                Some(&o) => o,
                None => return Err(MergeError::MissingEmbedding(cid)),
            };
            emb.seek(SeekFrom::Start(off))?;
            ebuf.clear();
            emb.read_until(b'\n', &mut ebuf)?;
            let emb_line = trim_ascii_ws(&ebuf);
            let emb_val = parse_json(emb_line).map_err(MergeError::Json)?;
            let vec = match emb_val.get("embedding") {
                Some(v) => v.clone(),
                None => {
                    return Err(MergeError::Message(
                        "embedding line has no 'embedding'".to_string(),
                    ));
                }
            };
            let dim = match vec.py_len() {
                Some(d) => d,
                None => {
                    return Err(MergeError::Message(
                        "embedding value has no len()".to_string(),
                    ));
                }
            };
            payload.set("embedding", vec).map_err(MergeError::Message)?;
            payload
                .set("embedding_dim", JVal::Int(dim as i64))
                .map_err(MergeError::Message)?;
            payload
                .set("embedding_model", JVal::Str(model.to_string()))
                .map_err(MergeError::Message)?;
            payload
                .set("embedding_model_version", JVal::Str(model.to_string()))
                .map_err(MergeError::Message)?;
            let canon = to_canonical(payload);
            let line_hash = sha256_hex(
                format!("{prev}\x00{canon}").as_bytes(),
            );
            let record_id = match rec_obj.get("record_id") {
                Some(JVal::Str(s)) => s.clone(),
                _ => {
                    return Err(MergeError::Message(
                        "chunk record_id is not a string".to_string(),
                    ));
                }
            };
            let seq = match rec_obj.get("seq") {
                Some(v) => match v.py_str() {
                    Some(s) => s,
                    None => {
                        return Err(MergeError::Message(
                            "chunk seq is not a scalar".to_string(),
                        ));
                    }
                },
                None => {
                    return Err(MergeError::Message(
                        "chunk record has no 'seq'".to_string(),
                    ));
                }
            };
            // record_id interpolated RAW, exactly like the Python
            // string concatenation (no JSON escaping).
            let line = format!(
                "{{\"line_hash\":\"{line_hash}\",\"payload\":{canon},\
                 \"prev_hash\":\"{prev}\",\"record_id\":\"{record_id}\",\"seq\":{seq}}}\n"
            );
            out.write_all(line.as_bytes())?;
            prev = line_hash;
            n += 1;
            if n.is_multiple_of(5000) {
                println!("[merge] {n}");
            }
        }
    }
    Ok(n)
}

/// Merge embeddings into chained `chunks.jsonl` via an offset index.
/// Streams the no-embed `chunks.jsonl`, seeking to read each
/// embedding on demand (~10MB RAM, not 1GB); the hash chain is
/// recomputed with the embedding fields appended to each payload.
#[derive(Debug, Parser)]
#[command(
    name = "merge-embeddings",
    version,
    about,
    after_help = "Example:\n  merge-embeddings ./noembed ./emb.jsonl ./out nvidia/nemotron-3-embed"
)]
pub struct Args {
    /// Directory holding the no-embed run (chunks.jsonl + receipts).
    pub noembed_dir: PathBuf,
    /// Embeddings JSONL: one {"chunk_id","embedding"} line per chunk.
    pub emb_path: PathBuf,
    /// Output directory (copies + merged chunks.jsonl).
    pub out_dir: PathBuf,
    /// Model name recorded on every merged chunk.
    pub model: String,
}

/// CLI entry point shared by the `merge-embeddings` shim and
/// `chimney merge-embeddings`.
pub fn run_cli(args: Args) -> ExitCode {
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[merge] FATAL: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), MergeError> {
    let noembed_dir = args.noembed_dir.clone();
    let emb_path = args.emb_path.clone();
    let out_dir = args.out_dir.clone();
    let model = args.model.clone();

    fs::create_dir_all(&out_dir)?;

    println!("[merge] building offset index...");
    let (index, index_len) = build_index(&emb_path)?;
    println!("[merge] index: {index_len} entries");

    for name in ["files.jsonl", "entities.jsonl", "edges.jsonl"] {
        let src = noembed_dir.join(name);
        if src.exists() {
            copy2(&src, &out_dir.join(name))?;
        }
    }

    println!("[merge] merging...");
    let emb_file = File::open(&emb_path)?;
    let mut emb = BufReader::new(emb_file);
    let fin = File::open(noembed_dir.join("chunks.jsonl"))?;
    let fout = File::create(out_dir.join("chunks.jsonl"))?;
    let mut out = BufWriter::with_capacity(1 << 20, fout);
    let result = merge_loop(&index, &mut emb, fin, &mut out, &model);
    // Flush even on failure (partial output survives, like Python's
    // buffered writer flushing at interpreter shutdown), but never let
    // a flush error mask the loop's own error.
    let flush_result = out.flush();
    let n = result?;
    flush_result?;
    println!("[merge] done: {n} chunks");

    for name in ["manifest.json", "run-params.json", "run-summary.json"] {
        let src = noembed_dir.join(name);
        if src.exists() {
            copy2(&src, &out_dir.join(name))?;
        }
    }
    let rp_path = out_dir.join("run-params.json");
    if rp_path.exists() {
        let text = fs::read(&rp_path)?;
        let mut rp = parse_json(&text).map_err(MergeError::Json)?;
        if !rp.is_object() {
            return Err(MergeError::Message(
                "run-params.json is not a JSON object".to_string(),
            ));
        }
        rp.set("embeddings_merged_posthoc", JVal::Bool(true))
            .map_err(MergeError::Message)?;
        rp.set(
            "embeddings_merge_tool",
            JVal::Str(TOOL_LABEL.to_string()),
        )
        .map_err(MergeError::Message)?;
        rp.set("embedding_model", JVal::Str(model.clone()))
            .map_err(MergeError::Message)?;
        fs::write(&rp_path, to_pretty2(&rp))?;
    }
    Ok(())
}
