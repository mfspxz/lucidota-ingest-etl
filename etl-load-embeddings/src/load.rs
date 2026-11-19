//! Parametrized load core (FB3-U2 port + FB7 mixed mode + FB8 dedup).
//!
//! Port of `load_embeddings.py` `main()` with the SAME checks in the SAME
//! order (H1-H7, H10-H12), parametrized over model / config / dims, plus the
//! H8/H9 fixes and the FB7/FB8 integrations:
//!
//! Check order (receipt):
//!   preflight -> setup -> proof -> dedup-select -> per-line -> post-load
//!   -> drain -> audit -> receipt
//!
//! - preflight: per-file provenance (manifest coverage / configured model /
//!   3-point row sample) + sidecar model-file cross-check. A whole-file
//!   rejection aborts the run BEFORE any row inserts; the rejection record is
//!   written to `<rejected_dir>/<basename>.file-rejected.json` (FB8-U4
//!   dropped the record — fixed here).
//! - setup: pragmas (catalogue.connect's + Python's three perf pragmas),
//!   chunks map, embeddings_before counts, stdout print.
//! - proof: sampled input-text proof (H7), point queries (U2 loaded the
//!   whole text map — fixed), Python-exact keys.
//! - dedup-select: streaming pre-pass (collects (chunk_id, resolved model)
//!   per loadable row) + chunked cross-model snapshot + winner selection.
//! - per-line: the U2 loop, CORRECTED (chunk_id/embedding keys, real schema,
//!   scoped seen, scoped dupe-vector compare, dedup decisions, per-row model
//!   resolution, rejected rows to `<rejected_dir>/<basename>.rejected.jsonl`).
//! - post-load: scoped checks (H9) + `{'checks': ...}` print.
//! - drain: per-pair queue drain in drain order + one tasks verify.
//! - audit: FB8 dedup audit (every load) + FB7 mixed audit (manifest loads)
//!   + reconciled per-model counts assert. An audit failure ERRORS the run
//!   (no receipt — the receipt claims "verified"); the rows stay committed
//!   and the operator investigates.
//! - receipt: file hashes + receipts-table row.
//!
//! RECONCILIATION vs the factory U2 (see also INTEGRATION-LOG.md §4):
//!   - reads `id`/`vec` — real keys are `chunk_id`/`embedding`. FIXED.
//!   - seen is model-blind (`select chunk_id`) — FIXED to the scoped
//!     (chunk_id, model, config) snapshot (U3; the dedup snapshot doubles as
//!     the seen set).
//!   - dupe-vector query unscoped (`where chunk_id=?1`) — FIXED to Python's
//!     scoped query (chunk_id AND model AND config).
//!   - `insert or ignore` + unconditional `inserted += 1` — if the insert
//!     were ignored, the count would lie. FIXED: rows-changed is checked;
//!     an ignored insert counts as a dupe (defensive; the seen gate makes it
//!     unreachable in correct operation).
//!   - progress print used the FULL path — Python uses path.name. FIXED.
//!   - proof read `id`/`text` and loaded the whole text map — the proof file
//!     uses `chunk_id`/`text` and Python uses point queries. FIXED.
//!   - proof key names (match_count/...) differed from Python's
//!     (match/mismatch/missing_chunk). FIXED.
//!   - batch flush hardcoded 500 — now `cfg.batch_size` (default 500).
//!   - the organelle opened an IN-MEMORY DB (no schema — the load would
//!     fail). FIXED: it opens `cfg.db_path`. Mutation class ReadOnly ->
//!     Write (the load INSERTs).
//!   - `embeddings_before` semantics: the stdout print uses the Python-exact
//!     distinct-chunk_ids count; the report carries the scoped snapshot size
//!     + the global row count + the distinct count, with a divergence note.

use crate::audit::{
    assert_per_model_matches, audit_dedup, audit_mixed_load, AuditResult, MixedLoadAuditData,
};
use crate::checks::{perform_checks, PostLoadChecks};
use crate::config::{
    lookup_provider_by_model, now_iso, provider_table_map, sha256_file, LoadConfig, LoadError,
    LoadStats, ProviderEntry,
};
use crate::dedup::{
    compute_file_pairs, decide_row, plan_rank, select_winners, ChunkWinners, DedupDecision,
    DedupReport, ExistingRow, JointScope,
};
use crate::drain::{drain_queue_multi, drain_reason, DrainReport};
use crate::per_row_dims::{
    dims_for_row, explicit_dims_mismatch, DimsError, RejectedRow,
};
use crate::manifest::{
    classify_embed6_file, derive_boundary_manifest, resolve_row_model, BoundaryManifest,
    Embed6Kind, RowResolution, FROZEN_N,
};
use crate::provenance::{
    check_model_files, check_out_provenance_with_rejection, ModelFileVerdict,
    OutModelProvenance, ProvenanceReport, RejectedModelRow,
};
use crate::receipt::{file_hashes_for, write_receipt, DupeExample, ReceiptData};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// Report types
// ---------------------------------------------------------------------------

/// Input-text proof result (H7) — Python-exact keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InputTextProof {
    pub input_text_sample: u64,
    #[serde(rename = "match")]
    pub match_count: u64,
    pub mismatch: u64,
    pub missing_chunk: u64,
    pub mismatch_examples: Vec<String>,
}

/// Full load report (FB3-U2 shape + FB7/FB8 extensions).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReport {
    pub chunks_in_db: u64,
    /// Scoped seen-set count: pre-existing rows for the incoming chunk_ids.
    pub embeddings_before: u64,
    /// Global row count (Python's `select count(*)`).
    pub embeddings_before_global: u64,
    /// Python-exact stdout value: distinct chunk_ids with any embedding.
    pub embeddings_before_distinct_chunks: u64,
    pub embeddings_before_divergence_note: String,
    pub input_text_proof: serde_json::Value,
    pub stats: LoadStats,
    pub l2_norms: Vec<f64>,
    pub orphan_examples: Vec<String>,
    pub dupe_examples: Vec<DupeExample>,
    pub check_order: Vec<String>,
    pub dedup: DedupReport,
    pub provenance: Vec<ProvenanceReport>,
    pub rejected_files: Vec<PathBuf>,
    pub post_load_checks: Option<PostLoadChecks>,
    pub drain: Option<DrainReport>,
    pub receipt: Option<ReceiptData>,
    pub manifest_sha256: Option<String>,
    pub audit_dedup: Option<AuditResult>,
    pub audit_mixed: Vec<MixedLoadAuditData>,
    pub loaded_pairs: Vec<(String, String)>,
    pub per_model_counts: HashMap<String, u64>,
    /// WO-FB9-U1: dims-mismatch rejections (capped at
    /// REJECTED_REPORT_CAP; the rejected FILE is the full record).
    /// Counted in `stats.rejected_dims_mismatch`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected_dims_mismatch_rows: Vec<RejectedRow>,
}

// ---------------------------------------------------------------------------
// Commit-counting test seam (FB3-U2 verbatim)
// ---------------------------------------------------------------------------

thread_local! {
    static COMMIT_COUNT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Reset the thread-local commit counter (test seam).
pub fn reset_commit_count() {
    COMMIT_COUNT.with(|c| c.set(0));
}

/// Read the thread-local commit counter (test seam).
pub fn commit_count() -> u64 {
    COMMIT_COUNT.with(|c| c.get())
}

fn do_commit(conn: &rusqlite::Connection) -> Result<(), LoadError> {
    conn.execute_batch("commit;")?;
    COMMIT_COUNT.with(|c| c.set(c.get() + 1));
    Ok(())
}

// ---------------------------------------------------------------------------
// JSON-superset compatibility layer (FB3-U2 verbatim)
// ---------------------------------------------------------------------------

/// Pre-scan a line, replacing bare NaN/Infinity/-Infinity tokens with sentinel
/// strings that survive serde_json parsing. Returns the rewritten line.
fn prescan_nonfinite(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if line[i..].starts_with("-Infinity") {
            out.push_str("\"__NEG_INF__\"");
            i += "-Infinity".len();
            continue;
        }
        if line[i..].starts_with("Infinity") {
            out.push_str("\"__POS_INF__\"");
            i += "Infinity".len();
            continue;
        }
        if line[i..].starts_with("NaN") {
            out.push_str("\"__NAN__\"");
            i += "NaN".len();
            continue;
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Extract a vector from a serde_json::Value, honoring the nonfinite sentinels.
/// A JSON `null` component is malformed: returns Err (line fails as bad_dims).
fn extract_vec(v: &serde_json::Value) -> Result<Vec<f32>, ()> {
    let arr = v.as_array().ok_or(())?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(n) = item.as_f64() {
            out.push(n as f32);
        } else if let Some(s) = item.as_str() {
            match s {
                "__NAN__" => out.push(f32::NAN),
                "__POS_INF__" => out.push(f32::INFINITY),
                "__NEG_INF__" => out.push(f32::NEG_INFINITY),
                _ => return Err(()),
            }
        } else {
            return Err(());
        }
    }
    Ok(out)
}

/// Pack helper (H3): '<{dims}f' (little-endian f32).
fn pack_f32_le(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for f in vec {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Per-file context + row resolution (shared by the pre-pass and the load loop)
// ---------------------------------------------------------------------------

/// Per-input-file context from the pre-flight.
struct FileCtx {
    path: PathBuf,
    basename: String,
    provenance: OutModelProvenance,
}

/// Resolve one row's model. Returns Ok(model) or Err(reject reason).
/// Shared by the dedup pre-pass and the load loop (one implementation).
fn resolve_line_model(
    row_model: Option<&str>,
    line_no: u64,
    provenance: &OutModelProvenance,
    manifest: Option<&BoundaryManifest>,
    basename: &str,
    configured_model: Option<&str>,
) -> Result<String, String> {
    match provenance {
        OutModelProvenance::PerFileManifest => {
            let manifest_model = manifest
                .and_then(|m| m.model_for_line(basename, line_no))
                .map(|r| r.model.as_str());
            match resolve_row_model(row_model, manifest_model) {
                RowResolution::Agreed { model } => Ok(model),
                RowResolution::ManifestDerived { model } => Ok(model),
                RowResolution::Rejected { reason } => Err(reason),
            }
        }
        OutModelProvenance::RowField => match row_model {
            Some(m) => Ok(m.to_string()),
            None => Err("missing per-row model".to_string()),
        },
        OutModelProvenance::ConfiguredModel => {
            let configured = configured_model.unwrap_or_default();
            match row_model {
                Some(m) => {
                    if m == configured {
                        Ok(m.to_string())
                    } else {
                        Err(format!(
                            "row model {} disagrees with configured model {}",
                            m, configured
                        ))
                    }
                }
                None => Ok(configured.to_string()),
            }
        }
    }
}

/// The first row model found in a file (scan at most 100 non-empty lines).
/// Used by the pre-flight model-file cross-check.
/// Bounded distinct-model scan (WO-FB9-U4). Streams the file once and
/// returns the set of distinct per-row `"model"` values found, whether
/// the scan reached EOF, and how many lines it read. Stops as soon as a
/// SECOND distinct model appears — that alone proves the file is mixed,
/// so a mixed file costs only its head rows; a single-model file costs
/// a full scan (the only way to PROVE single-model). Model-less rows
/// contribute nothing.
fn distinct_row_models(
    path: &Path,
) -> Result<(BTreeSet<String>, bool, u64), LoadError> {
    let f = std::fs::File::open(path)?;
    let reader = BufReader::new(f);
    let mut models: BTreeSet<String> = BTreeSet::new();
    let mut lines_read: u64 = 0;
    let mut scanned_full = false;
    for line in reader.lines() {
        let line = line?;
        lines_read += 1;
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) {
            if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
                models.insert(m.to_string());
                if models.len() >= 2 {
                    return Ok((models, false, lines_read));
                }
            }
        }
    }
    scanned_full = true;
    Ok((models, scanned_full, lines_read))
}

// ---------------------------------------------------------------------------
// Chunks map + cross-model snapshot
// ---------------------------------------------------------------------------

/// Load ALL chunk ids + source_hashes into memory (Python: `dict(select id,
/// source_hash from chunks)`).
fn load_chunks(conn: &rusqlite::Connection) -> Result<HashMap<String, String>, LoadError> {
    let mut chunks: HashMap<String, String> = HashMap::new();
    let mut stmt = conn.prepare("select id, source_hash from chunks")?;
    let rows = stmt.query_map([], |row| {
        let id: String = row.get(0)?;
        let sh: Option<String> = row.get(1)?;
        Ok((id, sh.unwrap_or_default()))
    })?;
    for r in rows {
        let (id, sh) = r?;
        chunks.insert(id, sh);
    }
    Ok(chunks)
}

/// Snapshot pre-existing rows for the incoming chunk_ids (chunked
/// parameterized IN queries — 500/batch). This snapshot is BOTH the dedup
/// pre-existing set AND the H8-scoped seen set.
fn snapshot_existing(
    conn: &rusqlite::Connection,
    chunk_ids: &BTreeSet<String>,
) -> Result<HashMap<String, Vec<ExistingRow>>, LoadError> {
    let mut existing: HashMap<String, Vec<ExistingRow>> = HashMap::new();
    if chunk_ids.is_empty() {
        return Ok(existing);
    }
    let ids: Vec<String> = chunk_ids.iter().cloned().collect();
    for chunk in ids.chunks(500) {
        let placeholders = std::iter::repeat("?")
            .take(chunk.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT chunk_id, model, config FROM embeddings WHERE chunk_id IN ({})",
            placeholders
        );
        let mut stmt = conn.prepare(&sql)?;
        let params: Vec<&dyn rusqlite::ToSql> =
            chunk.iter().map(|s| s as &dyn rusqlite::ToSql).collect();
        let rows = stmt.query_map(params.as_slice(), |r| {
            Ok(ExistingRow {
                chunk_id: r.get(0)?,
                model: r.get(1)?,
                config: r.get(2)?,
            })
        })?;
        for row in rows {
            let row = row?;
            existing.entry(row.chunk_id.clone()).or_default().push(row);
        }
    }
    Ok(existing)
}

/// The dedup pre-pass result.
struct PrePass {
    /// chunk_id -> models arriving for it this run (loadable rows only).
    incoming: BTreeMap<String, BTreeSet<String>>,
    /// chunk_id -> (file basename, model) arrivals in load order
    /// (loadable rows only). Drives the WO-FB9-U2 file-pair counts.
    arrivals: BTreeMap<String, Vec<(String, String)>>,
    /// Pre-existing rows for the incoming chunk_ids.
    existing: HashMap<String, Vec<ExistingRow>>,
    /// Winner selection per chunk.
    winners: HashMap<String, ChunkWinners>,
    /// WO-FB9-U2: per unordered file-pair overlapping-chunk_id counts
    /// dropped by plan order (computed from `arrivals` + `winners`).
    file_pairs: HashMap<(String, String), u64>,
    /// WO-FB9-U2: snapshot size (pre-existing rows for the incoming
    /// chunk_ids).
    snapshot_rows: u64,
}

/// Streaming dedup pre-pass: collect (chunk_id, resolved model) per loadable
/// row, snapshot the pre-existing rows, select winners. Rows that cannot load
/// (malformed, orphan, rejected-model, bad_dims, unknown-model) do NOT
/// participate in winner selection (an orphan gemini row must not cause a
/// cohere row to drop; a bad-dims gemini row must not either).
///
/// The pre-pass applies the SAME per-row validation as the load loop up to
/// the dedup decision (parse, chunk_id, embedding extractable, resolve,
/// table lookup, dims) — otherwise the two passes would disagree on which
/// rows load and the winner selection would be wrong.
///
/// Unknown-model INCOMING rows are SKIPPED here (the load loop rejects them
/// per-row into the rejected file — one bad row must not kill a 100K-row
/// load). Unknown-model PRE-EXISTING rows fail closed in `select_winners`
/// (a DB row under an unknown model is a real inconsistency: the dedup
/// cannot rank it).
fn dedup_pre_pass(
    file_ctxs: &[FileCtx],
    chunks: &HashMap<String, String>,
    manifest: Option<&BoundaryManifest>,
    configured_model: Option<&str>,
    table: &HashMap<String, ProviderEntry>,
    conn: &rusqlite::Connection,
) -> Result<PrePass, LoadError> {
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut arrivals: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for ctx in file_ctxs {
        let f = std::fs::File::open(&ctx.path)?;
        let reader = BufReader::new(f);
        let mut line_no: u64 = 0;
        for line in reader.lines() {
            let line = line?;
            let this_line = line_no;
            line_no += 1;
            if line.trim().is_empty() {
                continue;
            }
            let rewritten = prescan_nonfinite(&line);
            let v: serde_json::Value = match serde_json::from_str(&rewritten) {
                Ok(v) => v,
                Err(_) => continue, // malformed: the load loop counts bad_dims
            };
            let cid = match v.get("chunk_id").and_then(|x| x.as_str()) {
                Some(c) => c.to_string(),
                None => continue,
            };
            // Orphan rows never load — they must not affect winner selection.
            if !chunks.contains_key(&cid) {
                continue;
            }
            let row_model = v.get("model").and_then(|x| x.as_str());
            let model = match resolve_line_model(
                row_model,
                this_line,
                &ctx.provenance,
                manifest,
                &ctx.basename,
                configured_model,
            ) {
                Ok(m) => m,
                Err(_) => continue, // rejected-model rows never load
            };
            // Unknown model: skipped here, rejected per-row by the load loop.
            let entry = match table.get(&model) {
                Some(e) => e,
                None => continue,
            };
            // Bad-dims rows never load — they must not affect winner
            // selection either (same validation as the load loop).
            let vec_len = match v.get("embedding") {
                Some(vec_val) => match extract_vec(vec_val) {
                    Ok(vec) => Some(vec.len()),
                    Err(()) => None,
                },
                None => None,
            };
            let vec_ok = matches!(vec_len, Some(n) if n == entry.dims);
            if !vec_ok {
                continue;
            }
            // Explicit "dims" field (WO-FB9-U1(d)): a row whose claimed
            // dims disagree with its vector length is rejected by the
            // load loop — it must not affect winner selection either.
            if let Some(n) = vec_len {
                if explicit_dims_mismatch(n, v.get("dims").and_then(|x| x.as_u64()))
                    .is_some()
                {
                    continue;
                }
            }
            incoming.entry(cid.clone()).or_default().insert(model.clone());
            arrivals
                .entry(cid)
                .or_default()
                .push((ctx.basename.clone(), model));
        }
    }
    let chunk_ids: BTreeSet<String> = incoming.keys().cloned().collect();
    let existing = snapshot_existing(conn, &chunk_ids)?;
    let winners = select_winners(&incoming, &existing).map_err(|e| {
        // An unknown model in the PRE-EXISTING rows fails closed.
        LoadError::Dedup(e.to_string())
    })?;
    let file_pairs = compute_file_pairs(&arrivals, &winners);
    let snapshot_rows: u64 = existing.values().map(|v| v.len() as u64).sum();
    Ok(PrePass {
        incoming,
        arrivals,
        existing,
        winners,
        file_pairs,
        snapshot_rows,
    })
}

// ---------------------------------------------------------------------------
// Load core
// ---------------------------------------------------------------------------

/// Cap on rejected-model rows carried in-memory per file report (the rejected
/// FILE is the full record).
const REJECTED_REPORT_CAP: usize = 100;

/// Run the parametrized load. Same checks, same order as the Python original,
/// plus preflight / dedup-select / audit.
pub fn load_embeddings(
    cfg: &LoadConfig,
    conn: &mut rusqlite::Connection,
) -> Result<LoadReport, LoadError> {
    let mut check_order: Vec<String> = Vec::new();
    let table = provider_table_map();
    let configured_model = cfg.model.as_deref();

    // ---- manifest resolution (part of preflight) ----
    // --manifest given: load + validate. Absent: derive at load time for
    // embed6-shaped inputs (runtime artifact — never a committed fixture).
    let manifest_path: Option<PathBuf> = cfg.manifest_path.clone();
    let mut derived_manifest_path: Option<PathBuf> = None;
    let manifest: Option<BoundaryManifest> = match &manifest_path {
        Some(p) => Some(BoundaryManifest::load(p)?),
        None => {
            let mut frozen: Vec<(PathBuf, u64)> = Vec::new();
            let mut fallback: Vec<PathBuf> = Vec::new();
            for f in &cfg.input_files {
                let base = f
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_default();
                match classify_embed6_file(&base) {
                    Some(Embed6Kind::Frozen(n)) => {
                        frozen.push((f.clone(), FROZEN_N[n]));
                    }
                    Some(Embed6Kind::Fallback) => fallback.push(f.clone()),
                    None => {}
                }
            }
            if frozen.is_empty() && fallback.is_empty() {
                None
            } else {
                let out = cfg
                    .db_path
                    .parent()
                    .map(|p| p.join("boundary-manifest-derived.json"))
                    .unwrap_or_else(|| PathBuf::from("boundary-manifest-derived.json"));
                let (m, _) = derive_boundary_manifest(&frozen, &fallback, Some(&out))?;
                derived_manifest_path = Some(out);
                Some(m)
            }
        }
    };
    let manifest_sha256: Option<String> = match (&manifest_path, &derived_manifest_path) {
        (Some(p), _) | (_, Some(p)) => Some(sha256_file(p)?),
        _ => None,
    };

    // ---- preflight ----
    check_order.push("preflight".to_string());
    let mut file_ctxs: Vec<FileCtx> = Vec::new();
    let mut provenance_reports: Vec<ProvenanceReport> = Vec::new();
    let mut model_file_verdicts: Vec<(String, ModelFileVerdict)> = Vec::new();
    for path in &cfg.input_files {
        let basename = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string());
        let provenance = match check_out_provenance_with_rejection(
            path,
            manifest.as_ref(),
            configured_model,
        ) {
            Ok(p) => p,
            Err((e, rej)) => {
                // Whole-file rejection: persist the record, then abort the
                // run (zero rows inserted — the forward rule's guarantee).
                std::fs::create_dir_all(&cfg.rejected_dir)?;
                let rej_path = cfg
                    .rejected_dir
                    .join(format!("{}.file-rejected.json", basename));
                std::fs::write(&rej_path, serde_json::to_string_pretty(&rej)?)?;
                return Err(e.into());
            }
        };
        // Sidecar model-file cross-check (fb files only). WO-FB9-U4:
        // the verdict is computed from the file's DISTINCT per-row
        // model set, NOT from the first row — a mixed file NEVER gets
        // a PresentMismatch whole-file rejection for disagreeing with
        // its model file (that was the §13(b) over-strictness).
        //
        // ORDERING CONSTRAINT (recorded): the pre-flight runs BEFORE
        // the dedup-select pre-pass, so the distinct-model set cannot
        // ride the pass (which already streams every row); the bounded
        // scan is the mechanism — it stops as soon as a second distinct
        // model appears, and scans the whole file only to PROVE a file
        // is single-model.
        let mut file_verdict: Option<ModelFileVerdict> = None;
        let (distinct_models, _scanned_full, _lines_scanned) =
            distinct_row_models(path)?;
        if distinct_models.len() >= 2 {
            // Mixed file: the model-file cross-check is SKIPPED; per-row
            // resolution governs. Recorded verbatim per FB8-U2: "model
            // file present but not applicable: file is mixed-model".
            // (No check_model_files call here — for a mixed file the
            // model files are irrelevant, and two disagreeing model
            // files are NOT a corruption signal for it.)
            let verdict = ModelFileVerdict::MixedFileNotApplicable {
                path: path.to_path_buf(),
            };
            model_file_verdicts.push((basename.clone(), verdict.clone()));
            file_verdict = Some(verdict);
        } else if let Some(rows_model) = distinct_models.iter().next().cloned() {
            if let Some(verdict) = check_model_files(path, &rows_model)
                .map_err(|e| LoadError::Provenance(e.to_string()))?
            {
                if let ModelFileVerdict::PresentMismatch {
                    file_model,
                    rows_model: rm,
                    ..
                } = &verdict
                {
                    let rej = crate::provenance::FileRejection {
                        path: path.display().to_string(),
                        sha256: sha256_file(path)?,
                        sampled_row_keys: Vec::new(),
                        ledger_seq: None,
                        reason: format!(
                            "model file mismatch: sidecar says {}, rows say {}",
                            file_model, rm
                        ),
                    };
                    std::fs::create_dir_all(&cfg.rejected_dir)?;
                    let rej_path = cfg
                        .rejected_dir
                        .join(format!("{}.file-rejected.json", basename));
                    std::fs::write(&rej_path, serde_json::to_string_pretty(&rej)?)?;
                    return Err(LoadError::Provenance(format!(
                        "model file mismatch for {}: sidecar says {}, rows say {} — refusing to load",
                        basename, file_model, rm
                    )));
                }
                model_file_verdicts.push((basename.clone(), verdict.clone()));
                file_verdict = Some(verdict);
            }
        }
        let weakening_note = if provenance == OutModelProvenance::RowField {
            Some("provenance: row-field, no manifest cross-check".to_string())
        } else {
            None
        };
        provenance_reports.push(ProvenanceReport {
            file: path.display().to_string(),
            provenance: Some(provenance.clone()),
            weakening_note,
            rejected_model: Vec::new(),
            file_rejections: Vec::new(),
            model_file_verdict: file_verdict,
            rows_loaded: 0,
            rows_rejected: 0,
        });
        file_ctxs.push(FileCtx {
            path: path.clone(),
            basename,
            provenance,
        });
    }

    // ---- setup ----
    check_order.push("setup".to_string());
    // catalogue.connect() pragmas + Python's three perf pragmas.
    conn.busy_timeout(std::time::Duration::from_millis(120000))?;
    conn.execute_batch(
        "PRAGMA journal_mode=DELETE; PRAGMA foreign_keys=ON; \
         PRAGMA synchronous=OFF; PRAGMA cache_size=-65536; PRAGMA temp_store=MEMORY;",
    )?;

    let chunks = load_chunks(conn)?;
    let chunks_in_db = chunks.len() as u64;

    // Python-exact stdout value: distinct chunk_ids with any embedding.
    let embeddings_before_distinct_chunks: i64 = conn.query_row(
        "select count(distinct chunk_id) from embeddings",
        [],
        |row| row.get(0),
    )?;
    let embeddings_before_distinct_chunks = embeddings_before_distinct_chunks as u64;
    let embeddings_before_global: i64 =
        conn.query_row("select count(*) from embeddings", [], |row| row.get(0))?;
    let embeddings_before_global = embeddings_before_global as u64;
    println!(
        "{}",
        serde_json::json!({
            "chunks_in_db": chunks_in_db,
            "embeddings_before": embeddings_before_distinct_chunks,
        })
    );

    // ---- input-text proof (H7) ----
    check_order.push("proof".to_string());
    let input_text_proof: serde_json::Value = if cfg.input_text_files.is_empty() {
        serde_json::json!("skipped: no input-text file supplied")
    } else {
        let mut proof = InputTextProof {
            input_text_sample: 0,
            match_count: 0,
            mismatch: 0,
            missing_chunk: 0,
            mismatch_examples: Vec::new(),
        };
        for path in &cfg.input_text_files {
            let f = std::fs::File::open(path)?;
            let reader = BufReader::new(f);
            for (i, line) in reader.lines().enumerate() {
                let line = line?;
                if i % 500 != 0 {
                    continue;
                }
                let v: serde_json::Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                // The proof file uses `chunk_id` (Python: r['chunk_id']).
                let id = v.get("chunk_id").and_then(|x| x.as_str()).unwrap_or("");
                let text = v.get("text").and_then(|x| x.as_str()).unwrap_or("");
                proof.input_text_sample += 1;
                // Point query (Python) — NOT a full text map (U2's fix).
                let row: Option<Option<String>> = conn
                    .query_row("select text from chunks where id=?", [id], |r| {
                        r.get(0)
                    })
                    .ok();
                match row {
                    None => {
                        proof.missing_chunk += 1;
                        if proof.mismatch_examples.len() < 3 {
                            proof.mismatch_examples.push(id.to_string());
                        }
                    }
                    Some(db_text) => {
                        let db_text = db_text.unwrap_or_default();
                        if db_text == text {
                            proof.match_count += 1;
                        } else {
                            proof.mismatch += 1;
                            if proof.mismatch_examples.len() < 3 {
                                proof.mismatch_examples.push(id.to_string());
                            }
                        }
                    }
                }
            }
        }
        println!("{}", serde_json::to_value(&proof)?);
        serde_json::to_value(&proof)?
    };

    // ---- dedup-select ----
    check_order.push("dedup-select".to_string());
    let prepass = dedup_pre_pass(
        &file_ctxs,
        &chunks,
        manifest.as_ref(),
        configured_model,
        &table,
        conn,
    )?;
    let embeddings_before: u64 = prepass
        .existing
        .values()
        .map(|v| v.len() as u64)
        .sum();
    let divergence_note = format!(
        "intentional divergence (H8): Python prints the global distinct-chunk count {} as embeddings_before; \
         Rust prints the scoped seen-set count {} (pre-existing rows for the incoming chunk_ids); \
         global row count is {}",
        embeddings_before_distinct_chunks, embeddings_before, embeddings_before_global
    );

    // Scoped seen set: (chunk_id, model, config) triples from the snapshot.
    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    for (cid, rows) in &prepass.existing {
        for r in rows {
            seen.insert((cid.clone(), r.model.clone(), r.config.clone()));
        }
    }

    // ---- per-line ----
    check_order.push("per-line".to_string());
    let mut stats = LoadStats::default();
    let mut l2_norms: Vec<f64> = Vec::new();
    let mut orphan_examples: Vec<String> = Vec::new();
    let mut dupe_examples: Vec<DupeExample> = Vec::new();
    let mut dedup_report = DedupReport::new();
    let mut rejected_files: Vec<PathBuf> = Vec::new();
    let mut rejected_writers: HashMap<String, BufWriter<std::fs::File>> = HashMap::new();
    // Rejected rows per (file, model) for the FB7 audit recomputation.
    let mut rejected_per_file_model: HashMap<(String, String), u64> = HashMap::new();
    let mut rejected_rows_per_file: HashMap<String, Vec<String>> = HashMap::new();
    // WO-FB9-U1: dims-mismatch rejections (capped in-memory list; the
    // rejected FILE is the full record).
    let mut rejected_dims_rows: Vec<RejectedRow> = Vec::new();
    let mut inserted_per_pair: HashMap<(String, String), u64> = HashMap::new();
    let mut replaced_out_counts: HashMap<(String, String), u64> = HashMap::new();
    let mut loaded_chunk_ids: BTreeSet<String> = BTreeSet::new();
    let mut replaced_pairs: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut coexist_recorded: BTreeSet<(String, String, String)> = BTreeSet::new();
    let mut pending: u64 = 0;

    conn.execute_batch("begin;")?;

    for (file_idx, ctx) in file_ctxs.iter().enumerate() {
        let f = std::fs::File::open(&ctx.path)?;
        let reader = BufReader::new(f);
        let mut line_no: u64 = 0;
        for line in reader.lines() {
            let line = line?;
            let this_line = line_no;
            line_no += 1;
            if line.trim().is_empty() {
                continue;
            }
            stats.lines += 1;

            let rewritten = prescan_nonfinite(&line);
            let v: serde_json::Value = match serde_json::from_str(&rewritten) {
                Ok(v) => v,
                Err(_) => {
                    stats.bad_dims += 1;
                    continue;
                }
            };
            let cid = match v.get("chunk_id").and_then(|x| x.as_str()) {
                Some(s) => s.to_string(),
                None => {
                    stats.bad_dims += 1;
                    continue;
                }
            };
            let vec_val = match v.get("embedding") {
                Some(x) => x,
                None => {
                    stats.bad_dims += 1;
                    continue;
                }
            };
            let vec = match extract_vec(vec_val) {
                Ok(v) => v,
                Err(()) => {
                    stats.bad_dims += 1;
                    continue;
                }
            };
            let row_model = v.get("model").and_then(|x| x.as_str());

            // Resolve the row's model (per-row PRIMARY, manifest cross-check).
            let model = match resolve_line_model(
                row_model,
                this_line,
                &ctx.provenance,
                manifest.as_ref(),
                &ctx.basename,
                configured_model,
            ) {
                Ok(m) => m,
                Err(reason) => {
                    reject_row(
                        cfg,
                        &mut rejected_writers,
                        &mut rejected_files,
                        &mut provenance_reports[file_idx],
                        &mut rejected_per_file_model,
                        &mut rejected_rows_per_file,
                        &ctx.basename,
                        this_line,
                        &cid,
                        row_model.map(|s| s.to_string()),
                        manifest
                            .as_ref()
                            .and_then(|m| m.model_for_line(&ctx.basename, this_line))
                            .map(|r| r.model.clone()),
                        &reason,
                        &line,
                    )?;
                    continue;
                }
            };
            let entry: &ProviderEntry = match table.get(&model) {
                Some(e) => e,
                None => {
                    // Unknown model in a row the pre-pass skipped (orphan or
                    // malformed) — reject it (the pre-pass fails closed on
                    // unknown models for LOADABLE rows, so this is unreachable
                    // for rows that reach the insert path).
                    reject_row(
                        cfg,
                        &mut rejected_writers,
                        &mut rejected_files,
                        &mut provenance_reports[file_idx],
                        &mut rejected_per_file_model,
                        &mut rejected_rows_per_file,
                        &ctx.basename,
                        this_line,
                        &cid,
                        row_model.map(|s| s.to_string()),
                        None,
                        &format!("unknown model {} not in provider table", model),
                        &line,
                    )?;
                    continue;
                }
            };
            let config = entry.config.clone();
            let dims = entry.dims;

            // WO-FB9-U1 per-row dims rule: dims = the row's own vector
            // length, validated against the provider-table expected dims
            // for its model. A mismatch is REJECTED (never truncated,
            // padded, or loaded under a header's dims) with the
            // (model, expected, actual) triple named into the rejected
            // file, counted under `rejected_dims_mismatch` (distinct
            // from bad_dims), never deduped. An explicit "dims" field,
            // if present, is a claim the row must satisfy (never a
            // source trusted over the vector).
            let explicit_dims = v.get("dims").and_then(|x| x.as_u64());
            let dims_rejection: Option<(usize, usize)> =
                match explicit_dims_mismatch(vec.len(), explicit_dims) {
                    Some(pair) => Some(pair),
                    None => match dims_for_row(&model, vec.len()) {
                        Ok(_) => None,
                        Err(DimsError::Mismatch {
                            expected, actual, ..
                        }) => Some((expected, actual)),
                        // Unreachable: the table lookup above succeeded.
                        Err(DimsError::UnknownModel(_)) => None,
                    },
                };
            if let Some((expected, actual)) = dims_rejection {
                let reason = format!(
                    "dims mismatch for model {}: expected {}, actual {}",
                    model, expected, actual
                );
                stats.rejected_dims_mismatch += 1;
                if rejected_dims_rows.len() < REJECTED_REPORT_CAP {
                    rejected_dims_rows.push(RejectedRow {
                        chunk_id: cid.clone(),
                        line: this_line as usize,
                        model: model.clone(),
                        expected,
                        actual,
                    });
                }
                reject_row(
                    cfg,
                    &mut rejected_writers,
                    &mut rejected_files,
                    &mut provenance_reports[file_idx],
                    &mut rejected_per_file_model,
                    &mut rejected_rows_per_file,
                    &ctx.basename,
                    this_line,
                    &cid,
                    row_model.map(|s| s.to_string()),
                    manifest
                        .as_ref()
                        .and_then(|m| m.model_for_line(&ctx.basename, this_line))
                        .map(|r| r.model.clone()),
                    &reason,
                    &line,
                )?;
                continue;
            }

            // chunk join
            let source_hash = match chunks.get(&cid) {
                Some(sh) => sh.clone(),
                None => {
                    stats.orphan += 1;
                    if orphan_examples.len() < 5 {
                        orphan_examples.push(cid.clone());
                    }
                    continue;
                }
            };

            // dupe check (scoped seen set — same (chunk_id, model, config)).
            if seen.contains(&(cid.clone(), model.clone(), config.clone())) {
                stats.dupe += 1;
                if dupe_examples.len() < 5 {
                    dupe_examples.push(DupeExample {
                        chunk_id: cid.clone(),
                        file: ctx.basename.clone(),
                    });
                }
                // Dupe-vector compare, SCOPED (Python's query).
                let existing: Option<Vec<u8>> = conn
                    .query_row(
                        "select vector from embeddings where chunk_id = ?1 and model = ?2 and config = ?3",
                        rusqlite::params![cid, model, config],
                        |row| row.get(0),
                    )
                    .ok();
                if let Some(existing) = existing {
                    let packed = pack_f32_le(&vec);
                    if existing != packed {
                        stats.dupe_vector_mismatch += 1;
                    }
                }
                continue;
            }

            // dedup decision (cross-model; only provenance-passed rows reach
            // here — rejected rows are never deduped).
            let decision =
                decide_row(&cid, &model, &prepass.winners, &prepass.existing).map_err(|e| {
                    LoadError::Dedup(e.to_string())
                })?;
            match decision {
                DedupDecision::LoadWinner => {
                    // Replace pre-existing lower-priority rows (once per
                    // (chunk, old model, old config) — the replace-once guard).
                    if let Some(w) = prepass.winners.get(&cid) {
                        for (old_row, attributed) in &w.to_replace {
                            if *attributed != model {
                                continue;
                            }
                            let key = (
                                cid.clone(),
                                old_row.model.clone(),
                                old_row.config.clone(),
                            );
                            if replaced_pairs.contains(&key) {
                                continue;
                            }
                            replaced_pairs.insert(key);
                            conn.execute(
                                "DELETE FROM embeddings WHERE chunk_id = ?1 AND model = ?2 AND config = ?3",
                                rusqlite::params![cid, old_row.model, old_row.config],
                            )?;
                            dedup_report.record_replace(
                                &model,
                                &old_row.model,
                                &cid,
                            );
                            *replaced_out_counts
                                .entry((old_row.model.clone(), old_row.config.clone()))
                                .or_insert(0) += 1;
                        }
                        // Same-step coexistence: record each unordered pair
                        // once (incoming winners + pre-existing same-rank rows).
                        let mut same_step: BTreeSet<String> = BTreeSet::new();
                        for m in &w.winner_models {
                            same_step.insert(m.clone());
                        }
                        if let Some(rows) = prepass.existing.get(&cid) {
                            for er in rows {
                                if plan_rank(&er.model)
                                    .map(|r| r == w.winner_rank)
                                    .unwrap_or(false)
                                {
                                    same_step.insert(er.model.clone());
                                }
                            }
                        }
                        for other in &same_step {
                            if *other == model {
                                continue;
                            }
                            let (a, b) = if model <= *other {
                                (model.clone(), other.clone())
                            } else {
                                (other.clone(), model.clone())
                            };
                            let key = (cid.clone(), a.clone(), b.clone());
                            if coexist_recorded.contains(&key) {
                                continue;
                            }
                            coexist_recorded.insert(key);
                            dedup_report.record_coexist(&a, &b);
                        }
                    }
                    // Fall through to insert.
                }
                DedupDecision::DropLoser { winner_model } => {
                    dedup_report.record_drop(&winner_model, &model, &cid);
                    continue;
                }
                DedupDecision::SkipIncoming { existing_model } => {
                    dedup_report.record_skip(&existing_model, &model, &cid);
                    continue;
                }
                DedupDecision::ReplaceExisting { .. } | DedupDecision::CoexistSameStep => {
                    // decide_row never returns these (replace is driven by
                    // the winner map's to_replace; coexistence is recorded
                    // above). Unreachable — treat as load.
                }
            }

            // sampled L2 norms + finiteness every 500th INSERTED vector
            // (Python order: sampled BEFORE the increment).
            if stats.inserted % 500 == 0 {
                let mut sum_sq: f64 = 0.0;
                let mut nonfinite = false;
                for &fl in &vec {
                    if !fl.is_finite() {
                        nonfinite = true;
                    }
                    sum_sq += (fl as f64) * (fl as f64);
                }
                l2_norms.push(sum_sq.sqrt());
                if nonfinite {
                    stats.nonfinite_sample.push(cid.clone());
                }
            }

            let packed = pack_f32_le(&vec);
            let changed = conn.execute(
                "insert or ignore into embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) values(?1,?2,?3,?4,?5,?6,?7)",
                rusqlite::params![
                    cid,
                    model,
                    dims as i64,
                    config,
                    source_hash,
                    packed,
                    cfg.created_at,
                ],
            )?;
            if changed == 0 {
                // Defensive: the seen gate makes this unreachable, but if the
                // insert is ignored, do NOT count it as inserted (U2's bug).
                stats.dupe += 1;
                continue;
            }
            seen.insert((cid.clone(), model.clone(), config.clone()));
            stats.inserted += 1;
            pending += 1;
            *inserted_per_pair
                .entry((model.clone(), config.clone()))
                .or_insert(0) += 1;
            loaded_chunk_ids.insert(cid);
            provenance_reports[file_idx].rows_loaded += 1;

            if pending >= cfg.batch_size as u64 {
                do_commit(conn)?;
                conn.execute_batch("begin;")?;
                pending = 0;
            }
        }

        if pending > 0 {
            do_commit(conn)?;
            conn.execute_batch("begin;")?;
            pending = 0;
        }

        // Per-file progress (Python: {'file_done': path.name, **stats} —
        // the NAME, not the full path; stats are cumulative).
        let mut progress = serde_json::to_value(&stats)?;
        if let Some(obj) = progress.as_object_mut() {
            obj.insert(
                "file_done".to_string(),
                serde_json::json!(ctx.basename),
            );
        }
        println!("{}", progress);
    }

    // Final transaction close (already flushed; NOT counted as a commit).
    conn.execute_batch("commit;")?;

    // Flush + close the rejected-rows writers.
    for (_, mut w) in rejected_writers {
        w.flush()?;
    }

    dedup_report.finalize();
    // WO-FB9-U2: file-pair drop counts + joint scope, computed by the
    // dedup pre-pass (which streams every input file once and snapshots
    // the pre-existing rows). Set here so the report carries them
    // whether or not any row dropped.
    dedup_report.file_pairs = prepass.file_pairs.clone();
    dedup_report.joint_scope = JointScope {
        files: cfg
            .input_files
            .iter()
            .map(|p| {
                p.file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| p.display().to_string())
            })
            .collect(),
        snapshot_rows: prepass.snapshot_rows,
    };
    // final_per_model: count rows per model in the DB after the load.
    {
        let mut stmt = conn.prepare("SELECT model, COUNT(*) FROM embeddings GROUP BY model")?;
        let rows = stmt.query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?))
        })?;
        for row in rows {
            let (model, count) = row?;
            dedup_report.final_per_model.insert(model, count as u64);
        }
    }

    let mut loaded_pairs: Vec<(String, String)> = inserted_per_pair.keys().cloned().collect();
    loaded_pairs.sort();
    let mut per_model_counts: HashMap<String, u64> = HashMap::new();
    for ((model, config), count) in &inserted_per_pair {
        per_model_counts.insert(format!("{}|{}", model, config), *count);
    }

    // ---- post-load ----
    check_order.push("post-load".to_string());
    let check_pairs: Vec<(String, String, usize)> = loaded_pairs
        .iter()
        .filter_map(|(m, c)| {
            table
                .get(m)
                .map(|e| (m.clone(), c.clone(), e.dims))
        })
        .collect();
    let post_load_checks = perform_checks(conn, &check_pairs, &l2_norms)?;
    println!(
        "{}",
        serde_json::json!({ "checks": post_load_checks })
    );

    // ---- drain ----
    check_order.push("drain".to_string());
    // Drain pairs: the loaded pairs; if nothing loaded, the pairs the run
    // ATTEMPTED (pre-pass incoming models — Python drains its configured
    // pair even on a zero-insert run).
    let drain_pairs: Vec<(String, String)> = if !loaded_pairs.is_empty() {
        loaded_pairs.clone()
    } else {
        let mut pairs: BTreeSet<(String, String)> = BTreeSet::new();
        for models in prepass.incoming.values() {
            for m in models {
                if let Some(e) = table.get(m) {
                    pairs.insert((m.clone(), e.config.clone()));
                }
            }
        }
        // Configured mode with zero incoming rows: drain the configured pair
        // (Python behavior).
        if pairs.is_empty() {
            if let (Some(m), Some(c)) = (&cfg.model, &cfg.config) {
                pairs.insert((m.clone(), c.clone()));
            }
        }
        pairs.into_iter().collect()
    };
    let input_names: Vec<String> = cfg
        .input_files
        .iter()
        .map(|p| {
            p.file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| p.display().to_string())
        })
        .collect();
    let date_part: String = cfg.created_at.chars().take(10).collect();
    let drains: Vec<(String, String, String)> = drain_pairs
        .iter()
        .map(|(m, c)| {
            (
                m.clone(),
                c.clone(),
                drain_reason(m, c, &date_part, &input_names),
            )
        })
        .collect();
    let drain = drain_queue_multi(conn, &drains)?;

    // ---- audit ----
    check_order.push("audit".to_string());
    let loaded_ids: Vec<String> = loaded_chunk_ids.iter().cloned().collect();
    let audit_dedup_result = audit_dedup(conn, &loaded_ids)?;
    if !audit_dedup_result.passes {
        return Err(LoadError::Audit(format!(
            "dedup audit failed: duplicate (chunk_id, model) rows for {:?}",
            audit_dedup_result.duplicate_chunk_ids
        )));
    }
    // Reconciled per-model counts: snapshot (restricted to the loaded set) +
    // inserted - replaced. Compared against the DB (NOT the audit's own
    // counts — that would be tautological).
    let mut reconciled: HashMap<String, u64> = HashMap::new();
    for cid in &loaded_chunk_ids {
        if let Some(rows) = prepass.existing.get(cid) {
            for r in rows {
                *reconciled
                    .entry(format!("{}|{}", r.model, r.config))
                    .or_insert(0) += 1;
            }
        }
    }
    for (k, v) in &per_model_counts {
        *reconciled.entry(k.clone()).or_insert(0) += *v;
    }
    for ((m, c), v) in &replaced_out_counts {
        let k = format!("{}|{}", m, c);
        let e = reconciled.entry(k).or_insert(0);
        *e = e.saturating_sub(*v);
    }
    reconciled.retain(|_, v| *v > 0);
    assert_per_model_matches(conn, &loaded_ids, &reconciled)?;

    // FB7 mixed audit (manifest loads only).
    let mut audit_mixed: Vec<MixedLoadAuditData> = Vec::new();
    if let Some(m) = &manifest {
        let shard_files: Vec<PathBuf> = file_ctxs
            .iter()
            .filter(|ctx| {
                ctx.provenance == OutModelProvenance::PerFileManifest
                    && manifest
                        .as_ref()
                        .is_some_and(|mm| mm.files.contains_key(&ctx.basename))
            })
            .map(|ctx| ctx.path.clone())
            .collect();
        if !shard_files.is_empty() {
            let mut data = audit_mixed_load(conn, &shard_files, m)?;
            // Fill rejections + recompute matches (actual + rejected ==
            // expected per model).
            for d in data.iter_mut() {
                let mut per_model: HashMap<String, i64> = HashMap::new();
                let mut total: i64 = 0;
                for ((f, model), n) in &rejected_per_file_model {
                    if *f == d.file {
                        *per_model.entry(model.clone()).or_insert(0) += *n as i64;
                        total += *n as i64;
                    }
                }
                d.rejected_per_model = per_model;
                d.rejected_model = total;
                d.rejected_rows = rejected_rows_per_file
                    .get(&d.file)
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .take(REJECTED_REPORT_CAP)
                    .collect();
                d.recompute_matches();
                if !d.matches {
                    return Err(LoadError::Audit(format!(
                        "mixed-load audit failed for {}: expected {:?} != actual {:?} + rejected {:?}",
                        d.file, d.expected, d.actual, d.rejected_per_model
                    )));
                }
            }
            audit_mixed = data;
        }
    }

    // ---- receipt ----
    check_order.push("receipt".to_string());
    let files = file_hashes_for(&cfg.input_files)?;
    // Receipt pairs: loaded pairs; if nothing loaded, the attempted pairs.
    let receipt_pairs: Vec<(String, String)> = if !loaded_pairs.is_empty() {
        loaded_pairs.clone()
    } else {
        drain_pairs.clone()
    };
    let ended_at = now_iso();
    let receipt = write_receipt(conn, &receipt_pairs, &cfg.created_at, &ended_at, &files)?;

    Ok(LoadReport {
        chunks_in_db,
        embeddings_before,
        embeddings_before_global,
        embeddings_before_distinct_chunks,
        embeddings_before_divergence_note: divergence_note,
        input_text_proof,
        stats,
        l2_norms,
        orphan_examples,
        dupe_examples,
        check_order,
        dedup: dedup_report,
        provenance: provenance_reports,
        rejected_files,
        post_load_checks: Some(post_load_checks),
        drain: Some(drain),
        receipt: Some(receipt),
        manifest_sha256,
        audit_dedup: Some(audit_dedup_result),
        audit_mixed,
        loaded_pairs,
        per_model_counts,
        rejected_dims_mismatch_rows: rejected_dims_rows,
    })
}

/// Reject one row: write it to the file's rejected-rows file (lazy writer),
/// record it in the provenance report (capped) + the audit maps.
#[allow(clippy::too_many_arguments)]
fn reject_row(
    cfg: &LoadConfig,
    writers: &mut HashMap<String, BufWriter<std::fs::File>>,
    rejected_files: &mut Vec<PathBuf>,
    provenance_report: &mut ProvenanceReport,
    rejected_per_file_model: &mut HashMap<(String, String), u64>,
    rejected_rows_per_file: &mut HashMap<String, Vec<String>>,
    basename: &str,
    line_no: u64,
    chunk_id: &str,
    row_model: Option<String>,
    manifest_model: Option<String>,
    reason: &str,
    raw_line: &str,
) -> Result<(), LoadError> {
    // Lazy writer: create the rejected file only when a rejection occurs.
    if !writers.contains_key(basename) {
        std::fs::create_dir_all(&cfg.rejected_dir)?;
        let path = cfg
            .rejected_dir
            .join(format!("{}.rejected.jsonl", basename));
        let f = std::fs::File::create(&path)?;
        writers.insert(basename.to_string(), BufWriter::new(f));
        rejected_files.push(path);
    }
    let w = writers.get_mut(basename).expect("writer just created");
    // FB7-U1's rejected-row shape: {chunk_id, model, line, reject_reason, row}.
    let record = serde_json::json!({
        "chunk_id": chunk_id,
        "model": row_model,
        "line": line_no,
        "reject_reason": reason,
        "row": raw_line,
    });
    writeln!(w, "{}", record)?;
    provenance_report.rows_rejected += 1;
    if provenance_report.rejected_model.len() < REJECTED_REPORT_CAP {
        provenance_report.rejected_model.push(RejectedModelRow {
            file: basename.to_string(),
            line: line_no,
            reason: reason.to_string(),
            row_model: row_model.clone(),
            manifest_model: manifest_model.clone(),
        });
    }
    // The audit attributes rejections to the MANIFEST model when known
    // (the range the row belongs to), else the row model, else "unknown".
    let audit_model = manifest_model
        .or(row_model)
        .unwrap_or_else(|| "unknown".to_string());
    *rejected_per_file_model
        .entry((basename.to_string(), audit_model))
        .or_insert(0) += 1;
    rejected_rows_per_file
        .entry(basename.to_string())
        .or_default()
        .push(chunk_id.to_string());
    Ok(())
}

// ---------------------------------------------------------------------------
// Organelle impl
// ---------------------------------------------------------------------------

/// ParametrizedLoad organelle (FB3-U2). Mutation class is Write (the load
/// INSERTs). Input: the LoadConfig as JSON. Opens the REAL db_path (the
/// factory opened an empty in-memory DB — the load would have failed).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParametrizedLoad;

impl Organelle for ParametrizedLoad {
    fn name(&self) -> &str {
        "parametrized-load"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::Write
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParametrizedLoad")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let cfg: LoadConfig = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad config: {e}")))?;
        let mut conn = rusqlite::Connection::open(&cfg.db_path)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("sqlite: {e}")))?;
        let report = load_embeddings(&cfg, &mut conn)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("load: {e}")))?;
        let out = serde_json::to_value(&report)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ParametrizedLoad"),
            out,
        )])
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;

    /// The REAL schema (catalogue.py + embedding_queue) — every table the
    /// loader touches, so the drain/receipt/audit paths run for real.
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

    fn insert_chunk(conn: &Connection, id: &str, text: &str) {
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES (?1, ?2, ?3)",
            rusqlite::params![id, format!("sh-{}", id), text],
        )
        .unwrap();
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_load_{}_{}_{}",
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

    /// A JSON vector of `dims` floats, all `val` except the first which is
    /// `first` (so distinct vectors differ).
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

    fn row_json(cid: &str, model: Option<&str>, dims: usize, first: f32) -> String {
        match model {
            Some(m) => format!(
                "{{\"chunk_id\":\"{}\",\"embedding\":{},\"model\":\"{}\"}}",
                cid,
                vec_json(dims, first, 0.0),
                m
            ),
            None => format!(
                "{{\"chunk_id\":\"{}\",\"embedding\":{}}}",
                cid,
                vec_json(dims, first, 0.0)
            ),
        }
    }

    fn write_jsonl(path: &Path, lines: &[String]) {
        use std::io::Write;
        let mut f = std::fs::File::create(path).unwrap();
        for l in lines {
            writeln!(f, "{}", l).unwrap();
        }
    }

    fn base_cfg(db: &Path, model: &str) -> LoadConfig {
        let mut cfg = LoadConfig::for_model(model).unwrap();
        cfg.db_path = db.to_path_buf();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.resolve_defaults();
        cfg
    }

    const MISTRAL: &str = "mistral-embed";
    const GEMINI: &str = "gemini-embedding-001";
    const COHERE: &str = "embed-english-v3.0";

    #[test]
    fn dims_mismatch_rejected_with_triple() {
        // WO-FB9-U1: a dims mismatch is a REJECTION with the
        // (model, expected, actual) triple named — counted under
        // `rejected_dims_mismatch`, NOT bad_dims; nothing inserted.
        let dir = tmpdir("dims");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 4, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.rejected_dims_mismatch, 1);
        assert_eq!(report.stats.bad_dims, 0);
        assert_eq!(report.stats.inserted, 0);
        assert_eq!(report.rejected_dims_mismatch_rows.len(), 1);
        let r = &report.rejected_dims_mismatch_rows[0];
        assert_eq!(r.chunk_id, "c1");
        assert_eq!(r.model, "mistral-embed");
        assert_eq!(r.expected, 1024);
        assert_eq!(r.actual, 4);
        // The rejected file holds the row + the triple in the reason.
        let rej = std::fs::read_to_string(&report.rejected_files[0]).unwrap();
        assert!(rej.contains("\"chunk_id\":\"c1\""));
        assert!(rej.contains("expected 1024, actual 4"));
        let count: i64 = conn
            .query_row("select count(*) from embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dims_mismatch_both_directions() {
        // Short vector under a 3072d model AND long vector under a
        // 1024d model: both rejected, both triples recorded. Mixed
        // mode (no configured model) so the gemini row is not
        // rejected for model disagreement first.
        let dir = tmpdir("dims2");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "g1", "hello");
        insert_chunk(&conn, "m1", "world");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[
                row_json("g1", Some(GEMINI), 1024, 1.0),
                row_json("m1", Some(MISTRAL), 3072, 1.0),
            ],
        );
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.rejected_dims_mismatch, 2);
        assert_eq!(report.stats.inserted, 0);
        assert_eq!(report.rejected_dims_mismatch_rows.len(), 2);
        let triples: Vec<(String, usize, usize)> = report
            .rejected_dims_mismatch_rows
            .iter()
            .map(|r| (r.model.clone(), r.expected, r.actual))
            .collect();
        assert!(triples.contains(&("gemini-embedding-001".to_string(), 3072, 1024)));
        assert!(triples.contains(&("mistral-embed".to_string(), 1024, 3072)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_dims_field_disagreement_rejects() {
        // WO-FB9-U1(d): an explicit "dims" field that disagrees with
        // the vector length rejects (expected = claimed, actual = len).
        let dir = tmpdir("dims3");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        let line = format!(
            "{{\"chunk_id\":\"c1\",\"embedding\":{},\"model\":\"mistral-embed\",\"dims\":2048}}",
            vec_json(1024, 1.0, 0.0)
        );
        write_jsonl(&path, &[line]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.rejected_dims_mismatch, 1);
        assert_eq!(report.stats.inserted, 0);
        let r = &report.rejected_dims_mismatch_rows[0];
        assert_eq!((r.expected, r.actual), (2048, 1024));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn orphan_kept_with_example() {
        let dir = tmpdir("orphan");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("unknown", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.orphan, 1);
        assert_eq!(report.orphan_examples, vec!["unknown"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l2_sampling_indices() {
        let dir = tmpdir("l2");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        let path = dir.join("in.jsonl");
        let mut lines = Vec::new();
        for i in 0..501 {
            let id = format!("c{}", i);
            insert_chunk(&conn, &id, "t");
            lines.push(row_json(&id, None, 1024, 1.0));
        }
        write_jsonl(&path, &lines);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 501);
        assert_eq!(report.l2_norms.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nonfinite_recorded_not_rejected() {
        let dir = tmpdir("nonfinite");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        let path = dir.join("in.jsonl");
        // Bare NaN token (Python json.loads accepts it; serde_json rejects).
        let mut v = vec_json(1024, 0.0, 0.0);
        v = v.replacen("0", "NaN", 1);
        write_jsonl(
            &path,
            &[format!("{{\"chunk_id\":\"c1\",\"embedding\":{}}}", v)],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1);
        assert_eq!(report.stats.nonfinite_sample, vec!["c1"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn null_component_fails_bad_dims() {
        let dir = tmpdir("null");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        let path = dir.join("in.jsonl");
        let mut v = vec_json(1024, 0.0, 0.0);
        v = v.replacen("0", "null", 1);
        write_jsonl(
            &path,
            &[format!("{{\"chunk_id\":\"c1\",\"embedding\":{}}}", v)],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.bad_dims, 1);
        assert_eq!(report.stats.inserted, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batching_501_inserts_two_commits() {
        let dir = tmpdir("batch");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        let path = dir.join("in.jsonl");
        let mut lines = Vec::new();
        for i in 0..501 {
            let id = format!("c{}", i);
            insert_chunk(&conn, &id, "t");
            lines.push(row_json(&id, None, 1024, 1.0));
        }
        write_jsonl(&path, &lines);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        reset_commit_count();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 501);
        assert_eq!(commit_count(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_text_proof_match_mismatch_missing() {
        let dir = tmpdir("proof");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c0", "match-text");
        insert_chunk(&conn, "c500", "expected-text");
        let proof_path = dir.join("proof.jsonl");
        let mut lines = Vec::new();
        lines.push(r#"{"chunk_id":"c0","text":"match-text"}"#.to_string());
        for i in 1..500 {
            lines.push(format!(r#"{{"chunk_id":"f{}","text":"x"}}"#, i));
        }
        lines.push(r#"{"chunk_id":"c500","text":"wrong-text"}"#.to_string());
        for i in 501..1000 {
            lines.push(format!(r#"{{"chunk_id":"f{}","text":"x"}}"#, i));
        }
        lines.push(r#"{"chunk_id":"c1000","text":"whatever"}"#.to_string());
        write_jsonl(&proof_path, &lines);
        let in_path = dir.join("in.jsonl");
        write_jsonl(&in_path, &[row_json("c0", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![in_path];
        cfg.input_text_files = vec![proof_path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        let proof: InputTextProof =
            serde_json::from_value(report.input_text_proof.clone()).unwrap();
        assert_eq!(proof.input_text_sample, 3);
        assert_eq!(proof.match_count, 1);
        assert_eq!(proof.mismatch, 1);
        assert_eq!(proof.missing_chunk, 1);
        // Python-exact keys in the serialized form.
        let v = &report.input_text_proof;
        assert!(v.get("match").is_some());
        assert!(v.get("missing_chunk").is_some());
        assert!(v.get("match_count").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn input_text_proof_skipped_explicit_reason() {
        let dir = tmpdir("proofskip");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c0", "t");
        let in_path = dir.join("in.jsonl");
        write_jsonl(&in_path, &[row_json("c0", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![in_path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(
            report.input_text_proof,
            serde_json::json!("skipped: no input-text file supplied")
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn already_present_preserved_zero_and_check_order() {
        let dir = tmpdir("order");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c0", "t");
        let in_path = dir.join("in.jsonl");
        write_jsonl(&in_path, &[row_json("c0", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![in_path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.already_present, 0);
        assert_eq!(
            report.check_order,
            vec![
                "preflight",
                "setup",
                "proof",
                "dedup-select",
                "per-line",
                "post-load",
                "drain",
                "audit",
                "receipt",
            ]
        );
        assert!(report.receipt.is_some());
        assert!(report.post_load_checks.is_some());
        assert!(report.drain.is_some());
        assert!(report.audit_dedup.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dupe_is_scoped_by_model_h8() {
        // H8: the same chunk under gemini AND mistral BOTH load (Python's
        // model-blind seen would load ~0 of the second model). The same
        // chunk twice under ONE model is a dupe.
        let dir = tmpdir("h8");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        insert_chunk(&conn, "c2", "t");
        // Row-field mixed file: c1 under gemini + mistral, c2 twice mistral.
        let path = dir.join("mixed.jsonl");
        write_jsonl(
            &path,
            &[
                row_json("c1", Some(GEMINI), 3072, 1.0),
                row_json("c1", Some(MISTRAL), 1024, 1.0),
                row_json("c2", Some(MISTRAL), 1024, 1.0),
                row_json("c2", Some(MISTRAL), 1024, 2.0),
            ],
        );
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        // c1-gemini + c1-mistral + c2-mistral insert; c2-mistral dupe.
        // (The c1 gemini/mistral pair is a cross-model overlap — the dedup
        // DROPS the mistral row: gemini wins. So inserted = 2, dropped = 1.)
        assert_eq!(report.stats.inserted, 2);
        assert_eq!(report.stats.dupe, 1);
        assert_eq!(
            report
                .dedup
                .dropped
                .get(&(GEMINI.to_string(), MISTRAL.to_string())),
            Some(&1)
        );
        // The DB holds c1-gemini + c2-mistral (NOT c1-mistral — dropped).
        let models: Vec<(String, String)> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id, model FROM embeddings ORDER BY chunk_id, model")
                .unwrap();
            let rows = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
                .unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(
            models,
            vec![
                ("c1".to_string(), GEMINI.to_string()),
                ("c2".to_string(), MISTRAL.to_string()),
            ]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dupe_vector_mismatch_is_scoped() {
        let dir = tmpdir("dupvec");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        // Pre-existing mistral row for c1 (vector all-1.0).
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('c1', 'mistral-embed', 1024, 'mistral-embed/passage/float32', 'sh', ?1, 't')",
            rusqlite::params![vec![0u8; 4096]],
        )
        .unwrap();
        // Incoming mistral row with a DIFFERENT vector -> dupe + mismatch.
        // Incoming gemini row for c1 -> dedup drop (gemini wins over the
        // pre-existing... no: gemini is HIGHER priority than mistral, so the
        // gemini row REPLACES the mistral row. The mismatch count is 1
        // (from the mistral dupe only).
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[
                row_json("c1", Some(MISTRAL), 1024, 9.0),
                row_json("c1", Some(GEMINI), 3072, 1.0),
            ],
        );
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.dupe, 1);
        assert_eq!(report.stats.dupe_vector_mismatch, 1);
        assert_eq!(
            report
                .dedup
                .replaced
                .get(&(GEMINI.to_string(), MISTRAL.to_string())),
            Some(&1)
        );
        // The DB now holds only the gemini row for c1.
        let models: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT model FROM embeddings WHERE chunk_id='c1'")
                .unwrap();
            let rows = stmt.query_map([], |r| r.get(0)).unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(models, vec![GEMINI.to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn whole_file_rejected_no_model_no_manifest() {
        let dir = tmpdir("rejectfile");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        let path = dir.join("nomodel.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(err.to_string().contains("no per-row model and no manifest"));
        // Zero rows inserted.
        let count: i64 = conn
            .query_row("select count(*) from embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        // The rejection record is persisted (FB8-U4 dropped it).
        let rej_path = cfg
            .rejected_dir
            .join("nomodel.jsonl.file-rejected.json");
        assert!(rej_path.exists());
        let rej: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&rej_path).unwrap()).unwrap();
        assert_eq!(rej["ledger_seq"], serde_json::Value::Null);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_model_row_disagreement_rejected() {
        let dir = tmpdir("disagree");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        insert_chunk(&conn, "c2", "t");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[
                row_json("c1", Some(GEMINI), 3072, 1.0), // disagrees: configured mistral
                row_json("c2", None, 1024, 1.0),          // no model: inherits mistral
            ],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1);
        assert_eq!(report.provenance[0].rows_rejected, 1);
        assert_eq!(report.rejected_files.len(), 1);
        let rejected = std::fs::read_to_string(&report.rejected_files[0]).unwrap();
        assert!(rejected.contains("c1"));
        assert!(rejected.contains("disagrees with configured model"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dedup_gemini_wins_over_cohere_two_files() {
        let dir = tmpdir("dedup2");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        for i in 0..10 {
            insert_chunk(&conn, &format!("chunk-{}", i), "t");
        }
        let g_path = dir.join("g.jsonl");
        let c_path = dir.join("c.jsonl");
        let g_lines: Vec<String> = (0..10)
            .map(|i| row_json(&format!("chunk-{}", i), Some(GEMINI), 3072, 1.0))
            .collect();
        let c_lines: Vec<String> = (0..10)
            .map(|i| row_json(&format!("chunk-{}", i), Some(COHERE), 1024, 2.0))
            .collect();
        write_jsonl(&g_path, &g_lines);
        write_jsonl(&c_path, &c_lines);
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![g_path, c_path];
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 10);
        assert_eq!(
            report
                .dedup
                .dropped
                .get(&(GEMINI.to_string(), COHERE.to_string())),
            Some(&10)
        );
        assert_eq!(report.dedup.dropped_chunk_ids.len(), 10);
        assert!(report.dedup.replaced.is_empty());
        let cohere_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM embeddings WHERE model = 'embed-english-v3.0'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(cohere_count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dedup_skip_lower_priority_vs_preexisting() {
        let dir = tmpdir("dedupskip");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "chunk-X", "t");
        // Pre-existing gemini row.
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('chunk-X', 'gemini-embedding-001', 3072, 'gemini-embedding-001/passage/float32', 'sh', ?1, 't')",
            rusqlite::params![vec![0u8; 12288]],
        )
        .unwrap();
        let path = dir.join("c.jsonl");
        write_jsonl(&path, &[row_json("chunk-X", Some(COHERE), 1024, 2.0)]);
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 0);
        assert_eq!(
            report
                .dedup
                .skipped_lower_priority
                .get(&(GEMINI.to_string(), COHERE.to_string())),
            Some(&1)
        );
        // The gemini row is untouched.
        let model: String = conn
            .query_row(
                "SELECT model FROM embeddings WHERE chunk_id='chunk-X'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(model, GEMINI);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_mixed_load_with_audit() {
        let dir = tmpdir("manifest");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        for i in 0..5 {
            insert_chunk(&conn, &format!("c{}", i), "t");
        }
        // Frozen shard file: N=2 (c0,c1 are 3.5; c2,c3,c4 are 3).
        let shard = dir.join("embed6_out0.jsonl.tmp");
        write_jsonl(
            &shard,
            &[
                row_json("c0", Some(crate::manifest::MODEL_A), 2048, 1.0),
                row_json("c1", Some(crate::manifest::MODEL_A), 2048, 1.0),
                row_json("c2", Some(crate::manifest::MODEL_B), 2048, 1.0),
                row_json("c3", Some(crate::manifest::MODEL_B), 2048, 1.0),
                row_json("c4", Some(crate::manifest::MODEL_B), 2048, 1.0),
            ],
        );
        // Explicit manifest with N=2 (the loader's auto-derive would use
        // FROZEN_N[0]=2502 — wrong for this 5-line fixture).
        let manifest_path = dir.join("manifest.json");
        let (manifest, _) =
            derive_boundary_manifest(&[(shard.clone(), 2)], &[], Some(&manifest_path))
                .unwrap();
        assert_eq!(manifest.files.len(), 1);
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![shard];
        cfg.manifest_path = Some(manifest_path);
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 5);
        assert_eq!(
            report.provenance[0].provenance,
            Some(OutModelProvenance::PerFileManifest)
        );
        // Both nemotron models coexist (intra-step rule).
        assert_eq!(
            report
                .dedup
                .same_step_coexist
                .get(&(
                    "nvidia/nemotron-3-embed-1b".to_string(),
                    "nvidia/nemotron-3.5-embed-1b".to_string()
                )),
            None, // different chunks — no co-occurrence on ONE chunk
        );
        // The FB7 audit ran and passed.
        assert_eq!(report.audit_mixed.len(), 1);
        assert!(report.audit_mixed[0].matches);
        assert_eq!(
            report.audit_mixed[0].expected["nvidia/nemotron-3.5-embed-1b"],
            2
        );
        assert_eq!(
            report.audit_mixed[0].expected["nvidia/nemotron-3-embed-1b"],
            3
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_disagreement_rejected_not_deduped() {
        let dir = tmpdir("disagree2");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c0", "t");
        insert_chunk(&conn, "c1", "t");
        // Line 0 claims 3 but the manifest says 3.5 for line 0.
        let shard = dir.join("embed6_out0.jsonl.tmp");
        write_jsonl(
            &shard,
            &[
                row_json("c0", Some(crate::manifest::MODEL_B), 2048, 1.0),
                row_json("c1", Some(crate::manifest::MODEL_A), 2048, 1.0),
            ],
        );
        let manifest_path = dir.join("manifest.json");
        // Manifest with N=2: both lines are 3.5's range. (Derivation would
        // fail on this file — the counts don't match N — so build the
        // manifest by hand.)
        let manifest = BoundaryManifest {
            version: 1,
            derived_from: crate::manifest::DerivedFrom {
                frozen_counts_source: "test".into(),
                totals_source: "test".into(),
                model_strings_source: "test".into(),
            },
            files: [(
                "embed6_out0.jsonl.tmp".to_string(),
                crate::manifest::FileBoundary {
                    sha256: "x".into(),
                    total_lines: 2,
                    ranges: vec![crate::manifest::ModelRange {
                        model: crate::manifest::MODEL_A.to_string(),
                        config: crate::manifest::CONFIG_A.to_string(),
                        dims: 2048,
                        line_start: 0,
                        line_end: 2,
                    }],
                },
            )]
            .into_iter()
            .collect(),
            fallback_files: Default::default(),
        };
        std::fs::write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![shard];
        cfg.manifest_path = Some(manifest_path);
        cfg.resolve_defaults();
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1);
        assert_eq!(report.provenance[0].rows_rejected, 1);
        // The rejected row is NOT in the dedup report (rejected != dropped).
        assert!(report.dedup.dropped.is_empty());
        assert!(report.dedup.is_empty());
        // The audit accounts for the rejection: expected 2 x 3.5, actual 1,
        // rejected 1 (attributed to the manifest model 3.5) -> matches.
        assert_eq!(report.audit_mixed.len(), 1);
        assert!(report.audit_mixed[0].matches);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn membrane_smoke() {
        let o = ParametrizedLoad;
        assert_eq!(o.name(), "parametrized-load");
        assert_eq!(o.mutation_class(), MutationClass::Write);
    }
}
