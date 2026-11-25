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

use crate::arrow_rows::embedding_rows;
use crate::audit::{
    assert_per_model_matches, audit_dedup, audit_mixed_load, AuditResult, MixedLoadAuditData,
};
use crate::checks::{perform_checks, PostLoadChecks};
use crate::config::{
    now_iso, provider_table_map, sha256_file, LoadConfig, LoadError,
    LoadStats, ProviderEntry,
};
use crate::db::{SqliteLoadDb, SqliteLoadDbMut};
use crate::dedup::{
    compute_file_pairs, decide_row, plan_rank, select_winners, ChunkWinners, DedupDecision,
    DedupReport, ExistingRow, JointScope, PlanRank,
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
use crate::state::{plan_incremental, seal_file_watermarks};
use etl_bounded_io::{capped_lines, DEFAULT_MAX_PROVIDER_BYTES};
use etl_duck::{dedup_winners, DuckChunkWinners, DuckCore, DuckExistingRow};
use etl_schema::RunVersion;
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::io::{BufReader, BufWriter, Write};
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
    /// sha256 over the canonical JSON of the whole report (every field
    /// except this one) — the receipt pattern (CHIMNEY 10/10 D7).
    /// `verify()` recomputes it; any edit after sealing breaks the
    /// check. The receipts-table `receipt_id` is a Python-exact
    /// catalogue key over model/config + file hashes, NOT a seal over
    /// this report — `report_id` is the seal this report was missing.
    /// `#[serde(default)]` keeps pre-D7 reports deserializable (their
    /// `report_id` is empty, so `verify()` on them is false —
    /// correctly: they predate sealing).
    #[serde(default)]
    pub report_id: String,
    /// The code version that produced this report (CHIMNEY 10/10 D7):
    /// git commit (full + short), branch, workspace version — captured
    /// at build time, covered by the report seal. `#[serde(default)]`
    /// for pre-D7 reports (unknown git fields, unverifiable seal).
    #[serde(default)]
    pub run_version: RunVersion,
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
    /// Schema contracts enforced during the run (CHIMNEY 10/10 C5), as
    /// `{name, version}` refs — the run is auditable against the
    /// contracts that governed it. `#[serde(default)]` keeps older
    /// serialized reports deserializable.
    #[serde(default)]
    pub contracts: Vec<etl_schema::ContractRef>,
    /// Schema drift observed during the run (CHIMNEY 10/10 E9): one
    /// report per gated contract (the embedding contract, per row),
    /// listing added / removed / changed fields with counts — for
    /// REJECTED rows as well as accepted ones, so the operator sees
    /// what drifted even under `freeze`. `#[serde(default)]` keeps
    /// pre-E9 reports deserializable.
    #[serde(default)]
    pub drift: etl_schema::RunDriftReport,
    /// Embedding-history versions opened/closed by this run
    /// (CHIMNEY 10/10 E9, SCD2). `#[serde(default)]` keeps pre-E9
    /// reports deserializable.
    #[serde(default)]
    pub history: crate::history::HistorySummary,
    /// Absorb-mode contract-bump proposals written by this run, as
    /// file paths under `<rejected_dir>/contract-proposals/`.
    /// Written artifacts — never auto-applied. `#[serde(default)]`
    /// keeps pre-E9 reports deserializable.
    #[serde(default)]
    pub drift_proposals: Vec<PathBuf>,
    /// WO-FB9-U1: dims-mismatch rejections (capped at
    /// REJECTED_REPORT_CAP; the rejected FILE is the full record).
    /// Counted in `stats.rejected_dims_mismatch`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected_dims_mismatch_rows: Vec<RejectedRow>,
}

impl LoadReport {
    /// The canonical payload: every field except `report_id`, as one
    /// JSON value (serde_json sorts map keys, so the bytes are
    /// deterministic — the same report always hashes the same).
    /// Enumerated explicitly, like every other receipt's seal: a
    /// field added to the struct and not listed here is NOT covered,
    /// and the omission is visible in this list.
    fn canonical_hash(&self) -> String {
        let v = serde_json::json!({
            "run_version": self.run_version,
            "chunks_in_db": self.chunks_in_db,
            "embeddings_before": self.embeddings_before,
            "embeddings_before_global": self.embeddings_before_global,
            "embeddings_before_distinct_chunks": self.embeddings_before_distinct_chunks,
            "embeddings_before_divergence_note": self.embeddings_before_divergence_note,
            "input_text_proof": self.input_text_proof,
            "stats": self.stats,
            "l2_norms": self.l2_norms,
            "orphan_examples": self.orphan_examples,
            "dupe_examples": self.dupe_examples,
            "check_order": self.check_order,
            "dedup": self.dedup,
            "provenance": self.provenance,
            "rejected_files": self.rejected_files,
            "post_load_checks": self.post_load_checks,
            "drain": self.drain,
            "receipt": self.receipt,
            "manifest_sha256": self.manifest_sha256,
            "audit_dedup": self.audit_dedup,
            "audit_mixed": self.audit_mixed,
            "loaded_pairs": self.loaded_pairs,
            "per_model_counts": self.per_model_counts,
            "contracts": self.contracts,
            "drift": self.drift,
            "history": self.history,
            "drift_proposals": self.drift_proposals,
            "rejected_dims_mismatch_rows": self.rejected_dims_mismatch_rows,
        });
        let mut h = Sha256::new();
        h.update(v.to_string().as_bytes());
        crate::config::sha256_hex(&h.finalize())
    }

    /// Recompute the seal: true only if nothing changed since sealing.
    pub fn verify(&self) -> bool {
        self.canonical_hash() == self.report_id
    }}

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
/// `pub(crate)` so the row source (`arrow_rows`) runs the same prescan
/// on the JSONL leg.
pub(crate) fn prescan_nonfinite(line: &str) -> String {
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
/// Bounded distinct-model scan (WO-FB9-U4). Streams the file once and
/// returns the set of distinct per-row `"model"` values found, whether
/// the scan reached EOF, and how many lines it read. Stops as soon as a
/// SECOND distinct model appears — that alone proves the file is mixed,
/// so a mixed file costs only its head rows; a single-model file costs
/// a full scan (the only way to PROVE single-model). Model-less rows
/// contribute nothing. Reads through the row source (D6), so `.arrow` /
/// `.arrows` inputs work here too; lines are capped at `limit` bytes
/// (C2): a single oversized provider-output line fails cleanly instead
/// of OOMing. `lines_read` counts physical lines consumed (the row
/// source's `line_no` + 1 for the last row seen); unparseable rows
/// contribute nothing (their `value` is `None`). Replaces
/// `distinct_row_models` (FB9-U4): the pre-flight verdict is computed from
/// the file's DISTINCT model set, not the first row.
fn distinct_row_models(
    path: &Path,
    limit: u64,
) -> Result<(BTreeSet<String>, bool, u64), LoadError> {
    let mut models: BTreeSet<String> = BTreeSet::new();
    let mut lines_read: u64 = 0;
    for row in embedding_rows(path, limit)? {
        let row = row?;
        lines_read = row.line_no + 1;
        if let Some(v) = row.value {
            if let Some(m) = v.get("model").and_then(|x| x.as_str()) {
                models.insert(m.to_string());
                if models.len() >= 2 {
                    return Ok((models, false, lines_read));
                }
            }
        }
    }
    Ok((models, true, lines_read))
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
/// table lookup, dims, contract) — otherwise the two passes would disagree
/// on which rows load and the winner selection would be wrong.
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
    limit: u64,
    contract: &etl_schema::Contract,
) -> Result<PrePass, LoadError> {
    let mut incoming: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut arrivals: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for ctx in file_ctxs {
        // Row-source read (D6): JSONL leg or Arrow leg, same rows.
        // Bounded (C2): per-line / per-message cap on provider output.
        for row in embedding_rows(&ctx.path, limit)? {
            let row = row?;
            let this_line = row.line_no;
            let v: serde_json::Value = match row.value {
                Some(v) => v,
                None => continue, // malformed: the load loop counts bad_dims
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
            // Bad-dims and contract-invalid rows never load either
            // (same gate as the load loop — the dims check is the
            // contract's vector check parameterized with the
            // resolved model's dims, D2). The pre-pass must agree
            // with the load loop, or a rejected row could win the
            // dedup and drop a loadable loser. E9: the gate is the
            // mode-aware one — a drifted-but-acceptable row (warn /
            // absorb) participates in winner selection exactly as
            // the loop will load it; dims mismatches still reject
            // (never drift-accepted). The drift itself is recorded
            // by the load loop, not here, so it is counted once.
            let params =
                etl_schema::ValidationParams::with_vector_dimensions(entry.dims);
            if !contract
                .validate_gated_with_params(&v, &params)
                .is_accepted()
            {
                continue;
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
    // E2 shadow leg: the DuckDB dedup leg runs ALONGSIDE the Rust
    // leg on the same inputs; the outputs must be identical
    // (fail-closed on divergence). The Rust leg's output is the one
    // the load applies; the DuckDB leg is the verification leg.
    // Identical outputs are pinned by etl-duck's differential test
    // (tests/differential_dedup.rs, D6's proof pattern) — this call
    // is the production enforcement of the same invariant.
    verify_winners_with_duckdb(&incoming, &existing, &winners)?;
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

/// E2: run the DuckDB dedup leg on the pre-pass inputs and compare
/// its winners against the Rust leg's, exactly. Any divergence —
/// a missing chunk, a different rank, a different winner model, a
/// different replacement — fails the load with the first divergent
/// chunk named. A DuckDB failure itself also fails the load: the
/// shadow leg is load-bearing verification, not best-effort.
fn verify_winners_with_duckdb(
    incoming: &BTreeMap<String, BTreeSet<String>>,
    existing: &HashMap<String, Vec<ExistingRow>>,
    rust_winners: &HashMap<String, ChunkWinners>,
) -> Result<(), LoadError> {
    let core = DuckCore::open_in_memory()
        .map_err(|e| LoadError::Dedup(format!("duckdb shadow leg failed to open: {e}")))?;
    let duck_existing: HashMap<String, Vec<DuckExistingRow>> = existing
        .iter()
        .map(|(chunk_id, rows)| {
            (
                chunk_id.clone(),
                rows.iter()
                    .map(|row| DuckExistingRow {
                        chunk_id: row.chunk_id.clone(),
                        model: row.model.clone(),
                        config: row.config.clone(),
                    })
                    .collect(),
            )
        })
        .collect();
    let duck_winners = dedup_winners(&core, incoming, &duck_existing)
        .map_err(|e| LoadError::Dedup(format!("duckdb shadow leg failed: {e}")))?;
    let duck_as_loader = duck_winners_to_loader(&duck_winners)?;
    if duck_as_loader != *rust_winners {
        // Name the first divergent chunk (sorted) with both sides,
        // so the failure is diagnosable, not just "diverged".
        let mut chunk_ids: BTreeSet<&String> = BTreeSet::new();
        chunk_ids.extend(duck_as_loader.keys());
        chunk_ids.extend(rust_winners.keys());
        for chunk_id in chunk_ids {
            let duck_side = duck_as_loader.get(chunk_id);
            let rust_side = rust_winners.get(chunk_id);
            if duck_side != rust_side {
                return Err(LoadError::Dedup(format!(
                    "duckdb shadow leg diverged from rust dedup leg on chunk '{chunk_id}': duck={duck_side:?} rust={rust_side:?}"
                )));
            }
        }
        // Unreachable: the maps differ, so some chunk must differ.
        return Err(LoadError::Dedup(
            "duckdb shadow leg diverged from rust dedup leg (no differing chunk found)"
                .to_string(),
        ));
    }
    Ok(())
}

/// Convert DuckDB-leg winners to the loader's `ChunkWinners` shape
/// for the shadow-leg comparison. The conversion is mechanical
/// (rank int -> `PlanRank`, same fields, same order); the
/// differential test's conversion goes the OTHER direction
/// (Rust -> Duck), so a bug in either converter is caught by the
/// other.
fn duck_winners_to_loader(
    duck: &HashMap<String, DuckChunkWinners>,
) -> Result<HashMap<String, ChunkWinners>, LoadError> {
    let mut out: HashMap<String, ChunkWinners> = HashMap::new();
    for (chunk_id, w) in duck {
        let winner_rank = match w.winner_rank {
            0 => PlanRank::Nvidia,
            1 => PlanRank::Gemini,
            2 => PlanRank::Mistral,
            3 => PlanRank::Cohere,
            4 => PlanRank::Cloudflare,
            other => {
                return Err(LoadError::Dedup(format!(
                    "duckdb shadow leg returned out-of-range winner rank {other} for chunk '{chunk_id}' (expected 0..=4)"
                )));
            }
        };
        let to_replace = w
            .to_replace
            .iter()
            .map(|r| {
                (
                    ExistingRow {
                        chunk_id: chunk_id.clone(),
                        model: r.model.clone(),
                        config: r.config.clone(),
                    },
                    r.attributed_winner.clone(),
                )
            })
            .collect();
        out.insert(
            chunk_id.clone(),
            ChunkWinners {
                winner_rank,
                winner_models: w.winner_models.clone(),
                to_replace,
            },
        );
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Load core
// ---------------------------------------------------------------------------

/// Cap on rejected-model rows carried in-memory per file report (the rejected
/// FILE is the full record).
const REJECTED_REPORT_CAP: usize = 100;

/// Per-process loader run counter: two loads in one process with
/// identical inputs and the same created_at second still get
/// distinct run ids (the counter is the discriminator).
static LOADER_RUN_COUNTER: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// The loader run's id. The loader has no caller-supplied run id, so
/// one is derived from the run inputs: the DB path, the sorted input
/// file paths, the created_at stamp, the process id, and a
/// per-process counter. Unique per load (pid + counter discriminate
/// identical inputs); the counter also discriminates two loads in
/// one process in the same second.
fn loader_run_id(cfg: &LoadConfig) -> String {
    let n = LOADER_RUN_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut h = Sha256::new();
    h.update(b"chimney-loader-run/1");
    h.update(b"\x00");
    h.update(cfg.db_path.to_string_lossy().as_bytes());
    h.update(b"\x00");
    let mut inputs: Vec<&PathBuf> = cfg.input_files.iter().collect();
    inputs.sort();
    for f in inputs {
        h.update(f.to_string_lossy().as_bytes());
        h.update(b"\x00");
    }
    h.update(cfg.created_at.as_bytes());
    h.update(b"\x00");
    h.update(std::process::id().to_string().as_bytes());
    h.update(b"\x00");
    h.update(n.to_string().as_bytes());
    let digest = format!("{:x}", h.finalize());
    format!("load-{}", &digest[..16])
}

/// The loader's lineage directory: the rejected-rows dir (the
/// loader's file-output dir — rejected rows and whole-file
/// rejections land there). `resolve_defaults` fills an empty
/// rejected dir from the DB parent; a config that skipped it gets
/// the same formula here, locally (the config itself is untouched).
fn loader_lineage_dir(cfg: &LoadConfig) -> PathBuf {
    if !cfg.rejected_dir.as_os_str().is_empty() {
        return cfg.rejected_dir.clone();
    }
    let parent = cfg
        .db_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    parent.join("rejected")
}

/// Run the parametrized load. Same checks, same order as the Python original,
/// plus preflight / dedup-select / audit.
///
/// OpenLineage events (D3): START before preflight, COMPLETE after
/// the report seals, FAIL on any error — all appended to
/// `openlineage.jsonl` in the rejected-rows dir (the loader's
/// file-output dir), next to the rejected rows. The lineage write
/// never fails the load (START/COMPLETE warn and continue; FAIL is
/// best-effort and never masks the load error). The loader has no
/// monitor, so no monitors facet is ever emitted; the COMPLETE event
/// references the sealed report id as the manifest id.
pub fn load_embeddings(
    cfg: &LoadConfig,
    conn: &mut rusqlite::Connection,
) -> Result<LoadReport, LoadError> {
    let run_id = loader_run_id(cfg);
    let started_unix = chrono::Utc::now().timestamp();
    let lineage = etl_lineage::LineageEmitter::new(&loader_lineage_dir(cfg));
    let lineage_ctx = etl_lineage::RunContext::new(
        "etl-load-embeddings",
        &run_id,
        None,
        RunVersion::current(),
    );
    let inputs: Vec<etl_lineage::Dataset> = cfg
        .input_files
        .iter()
        .map(|p| etl_lineage::Dataset::file(p))
        .collect();
    let outputs = vec![etl_lineage::Dataset::sqlite(&cfg.db_path)];
    if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
        etl_lineage::EventType::Start,
        &lineage_ctx,
        etl_lineage::EventSpec {
            event_time_unix: started_unix,
            nominal_start_unix: started_unix,
            inputs: inputs.clone(),
            outputs: outputs.clone(),
            ..Default::default()
        },
    )) {
        eprintln!("warning: could not write lineage START event: {e}");
    }

    let mut contracts: Vec<etl_schema::ContractRef> = Vec::new();
    match load_embeddings_inner(cfg, conn, &mut contracts, &run_id) {
        Ok(report) => {
            // COMPLETE: the sealed report id is the loader's
            // manifest id; the contracts come from the sealed
            // report; input datasets gain their governing contract
            // facet (additive metadata — START listed the same
            // datasets without it).
            let completed_unix = chrono::Utc::now().timestamp();
            let complete_ctx = etl_lineage::RunContext::new(
                "etl-load-embeddings",
                &run_id,
                None,
                report.run_version.clone(),
            );
            let embedding_ref = report.contracts.iter().find(|c| c.name == "embedding");
            let version = report.run_version.clone();
            let inputs = inputs
                .into_iter()
                .map(|ds| match embedding_ref {
                    Some(r) => ds.with_contract(r, &version),
                    None => ds,
                })
                .collect();
            if let Err(e) = lineage.emit(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Complete,
                &complete_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: completed_unix,
                    nominal_start_unix: started_unix,
                    nominal_end_unix: Some(completed_unix),
                    inputs,
                    outputs,
                    manifest_id: Some(&report.report_id),
                    contracts: &report.contracts,
                    ..Default::default()
                },
            )) {
                eprintln!("warning: could not write lineage COMPLETE event: {e}");
            }
            Ok(report)
        }
        Err(e) => {
            // FAIL, best-effort: the contracts the run loaded before
            // failing ride along (possibly empty when the failure was
            // the contract load itself).
            let failed_unix = chrono::Utc::now().timestamp();
            lineage.emit_best_effort(&etl_lineage::RunEvent::new(
                etl_lineage::EventType::Fail,
                &lineage_ctx,
                etl_lineage::EventSpec {
                    event_time_unix: failed_unix,
                    nominal_start_unix: started_unix,
                    nominal_end_unix: Some(failed_unix),
                    inputs,
                    outputs,
                    contracts: &contracts,
                    error_message: Some(&e.to_string()),
                    ..Default::default()
                },
            ));
            Err(e)
        }
    }
}

/// Apply a run-time drift-mode override to a loaded contract
/// (CHIMNEY 10/10 E9). `None` keeps the contract's own mode
/// (shipped contracts: `freeze`). The override is a clone — the
/// shipped contract is never mutated.
fn apply_drift_override(
    contract: etl_schema::Contract,
    mode: Option<&etl_schema::DriftMode>,
) -> etl_schema::Contract {
    match mode {
        Some(m) => contract.with_drift_mode(*m),
        None => contract,
    }
}

/// The load core (see [`load_embeddings`]): preflight -> setup ->
/// proof -> dedup-select -> per-line -> post-load -> drain -> audit
/// -> receipt. `contracts_out` receives the shipped contracts the
/// run loaded, so a failed run's FAIL event still names the
/// contracts that governed it. `run_id` is the loader run's id
/// (`loader_run_id`) — the SCD2 validity stamp (E9) and the drift
/// proposal's `generated_by_run`.
fn load_embeddings_inner(
    cfg: &LoadConfig,
    conn: &mut rusqlite::Connection,
    contracts_out: &mut Vec<etl_schema::ContractRef>,
    run_id: &str,
) -> Result<LoadReport, LoadError> {
    let mut check_order: Vec<String> = Vec::new();
    let table = provider_table_map();
    let configured_model = cfg.model.as_deref();
    // Bounded reads (C2): a single cap for every provider-output read in
    // this run — whole manifest/model files and one line of a provider
    // output file. Zero (unset) means the 64 MiB default.
    let max_bytes = if cfg.max_provider_bytes == 0 {
        DEFAULT_MAX_PROVIDER_BYTES
    } else {
        cfg.max_provider_bytes
    };

    // Schema contracts (CHIMNEY 10/10 C5 + D2): the shipped
    // contracts gate every artifact this run writes or reads —
    // embedding rows (pre-pass + load loop), the boundary manifest
    // (manifest.rs, contract-first), rejected rows, and whole-file
    // rejections. A broken shipped contract fails the run closed —
    // never load unvalidated rows. All four are recorded in the
    // report's contracts list.
    //
    // Drift-mode overrides (CHIMNEY 10/10 E9): a per-contract
    // run-time response policy (`freeze` / `warn` / `absorb`) from
    // `cfg.drift_overrides`. An override for a contract this run
    // does not load is a typo — fail closed BEFORE any row is read.
    // The override changes only this run's policy (a clone with a
    // different mode) — never the contract's version or its YAML.
    if let Ok(known) = etl_schema::loader_contracts() {
        for name in cfg.drift_overrides.keys() {
            if !known.iter().any(|c| &c.name == name) {
                return Err(LoadError::Config(format!(
                    "unknown drift-mode override contract '{name}': this run loads {}",
                    known
                        .iter()
                        .map(|c| c.name.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
        }
    }
    let embedding_contract = apply_drift_override(
        etl_schema::embedding_contract().map_err(|e| {
            LoadError::Contract(format!("shipped embedding contract unusable: {e}"))
        })?,
        cfg.drift_overrides.get("embedding"),
    );
    let boundary_manifest_contract = apply_drift_override(
        etl_schema::boundary_manifest_contract().map_err(|e| {
            LoadError::Contract(format!(
                "shipped boundary-manifest contract unusable: {e}"
            ))
        })?,
        cfg.drift_overrides.get("boundary-manifest"),
    );
    let rejected_row_contract = apply_drift_override(
        etl_schema::rejected_row_contract().map_err(|e| {
            LoadError::Contract(format!("shipped rejected-row contract unusable: {e}"))
        })?,
        cfg.drift_overrides.get("rejected-row"),
    );
    let file_rejection_contract = apply_drift_override(
        etl_schema::file_rejection_contract().map_err(|e| {
            LoadError::Contract(format!(
                "shipped file-rejection contract unusable: {e}"
            ))
        })?,
        cfg.drift_overrides.get("file-rejection"),
    );

    // D3: the contracts this run loaded, for the FAIL event — a
    // failed run's lineage still names the contracts that governed
    // it (the sealed report carries the same four on success).
    contracts_out.extend([
        embedding_contract.reference(),
        boundary_manifest_contract.reference(),
        rejected_row_contract.reference(),
        file_rejection_contract.reference(),
    ]);

    // ---- incremental planning (CHIMNEY 10/10 D4) ----
    // Cursors live with the data: per-file watermarks in
    // `chimney_state` (the destination DB, never a sidecar file). A
    // file whose content hash matches its stored watermark is
    // unchanged — it is excluded from every later step (manifest,
    // preflight, load, receipt), so a no-change rerun processes
    // zero files. A first run (no watermark) processes everything;
    // the seal at the end writes the watermarks, and only on
    // success — every error return before the seal leaves the
    // stored watermark untouched (Meltano's state-on-clean-exit).
    // Planning is read-only apart from the CREATE TABLE IF NOT
    // EXISTS; it never writes a watermark.
    let plan = {
        let mut state_db = SqliteLoadDbMut::borrowed(conn);
        plan_incremental(&mut state_db, &cfg.input_files)?
    };

    // ---- embedding history (CHIMNEY 10/10 E9, SCD2) ----
    // The history table is created idempotently here (same precedent
    // as the chimney_state ensure in planning): a NEW table, never
    // an ALTER of the fixed embeddings schema. Every insert below
    // opens a version; every dedup-replace DELETE closes one first.
    crate::history::ensure_history_schema(conn)?;
    let active_files: Vec<PathBuf> = plan.active.iter().map(|f| f.path.clone()).collect();
    if !plan.skipped.is_empty() {
        println!(
            "{}",
            serde_json::json!({ "incremental": { "skipped_unchanged": plan.skipped, "active": active_files.len() } })
        );
    }

    // ---- manifest resolution (part of preflight) ----
    // --manifest given: load + validate. Absent: derive at load time for
    // embed6-shaped inputs (runtime artifact — never a committed fixture).
    let manifest_path: Option<PathBuf> = cfg.manifest_path.clone();
    let mut derived_manifest_path: Option<PathBuf> = None;
    let manifest: Option<BoundaryManifest> = match &manifest_path {
        Some(p) => Some(BoundaryManifest::load(p, max_bytes)?),
        None => {
            let mut frozen: Vec<(PathBuf, u64)> = Vec::new();
            let mut fallback: Vec<PathBuf> = Vec::new();
            for f in &active_files {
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
                let (m, _) =
                    derive_boundary_manifest(&frozen, &fallback, Some(&out), max_bytes)?;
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
    for path in &active_files {
        let basename = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.display().to_string());
        let provenance = match check_out_provenance_with_rejection(
            path,
            manifest.as_ref(),
            configured_model,
            max_bytes,
        ) {
            Ok(p) => p,
            Err((e, rej)) => {
                // Whole-file rejection: persist the record, then abort the
                // run (zero rows inserted — the forward rule's guarantee).
                // Gate (D2): the rejection record validates against its
                // contract before it is written (pre-scrub — scrubbing
                // keeps every JSON type intact).
                let rej_value = serde_json::to_value(&rej).map_err(|e| {
                    LoadError::Contract(format!("serialize file rejection: {e}"))
                })?;
                if let Err(v) = file_rejection_contract.validate(&rej_value) {
                    return Err(LoadError::Contract(format!(
                        "file rejection violates {} v{}: {}",
                        file_rejection_contract.name, file_rejection_contract.version, v
                    )));
                }
                std::fs::create_dir_all(&cfg.rejected_dir)?;
                let rej_path = cfg
                    .rejected_dir
                    .join(format!("{}.file-rejected.json", basename));
                // Scrubbed at write time (C1): the reason quotes the
                // provenance error, which quotes input-file content.
                let rej_json = serde_json::to_string_pretty(&rej)?;
                std::fs::write(&rej_path, etl_scrub::scrub(&rej_json).as_ref())?;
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
            distinct_row_models(path, max_bytes)?;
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
            if let Some(verdict) = check_model_files(path, &rows_model, max_bytes)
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
                    // Gate (D2): same file-rejection contract as the
                    // preflight site — every whole-file rejection is
                    // validated before it is written.
                    let rej_value = serde_json::to_value(&rej).map_err(|e| {
                        LoadError::Contract(format!("serialize file rejection: {e}"))
                    })?;
                    if let Err(v) = file_rejection_contract.validate(&rej_value) {
                        return Err(LoadError::Contract(format!(
                            "file rejection violates {} v{}: {}",
                            file_rejection_contract.name, file_rejection_contract.version, v
                        )));
                    }
                    std::fs::create_dir_all(&cfg.rejected_dir)?;
                    let rej_path = cfg
                        .rejected_dir
                        .join(format!("{}.file-rejected.json", basename));
                    // Scrubbed at write time (C1): the reason quotes
                    // model strings from the input file + sidecar.
                    let rej_json = serde_json::to_string_pretty(&rej)?;
                    std::fs::write(&rej_path, etl_scrub::scrub(&rej_json).as_ref())?;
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
            // Bounded (C2): per-line cap on the input-text file.
            for (i, line) in
                capped_lines(reader, max_bytes, &path.display().to_string()).enumerate()
            {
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
        max_bytes,
        &embedding_contract,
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
    // Schema drift observed this run (E9): recorded for every gated
    // row — rejected rows as well as accepted ones — so the report
    // shows what drifted even under `freeze`.
    let mut run_drift = etl_schema::RunDriftReport::default();
    // Embedding-history versions opened/closed this run (E9 SCD2).
    let mut history_summary = crate::history::HistorySummary::default();

    conn.execute_batch("begin;")?;

    for (file_idx, ctx) in file_ctxs.iter().enumerate() {
        // Row-source read (D6): JSONL leg or Arrow leg, same rows.
        // Bounded (C2): per-line / per-message cap on provider output.
        for row in embedding_rows(&ctx.path, max_bytes)? {
            let row = row?;
            // The raw row text for the rejects file: the verbatim
            // JSONL line on the JSONL leg, the canonical
            // re-serialization on the Arrow leg.
            let line = row.raw;
            let this_line = row.line_no;
            stats.lines += 1;

            let v: serde_json::Value = match row.value {
                Some(v) => v,
                None => {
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

            // Schema-contract gate (CHIMNEY 10/10 C5 + E9 drift modes):
            // every row is validated against the shipped embedding
            // contract BEFORE any insert. Under `freeze` (the
            // default) a violation rejects the row into the existing
            // rejects path with the typed reason — one bad row must
            // not kill a 100K-row load. Under `warn` / `absorb` the
            // row is accepted and its drift recorded in the run's
            // drift report. The drift is recorded on BOTH outcomes,
            // so the report shows what drifted even under `freeze`.
            // Placement is deliberate: AFTER the chunk_id/embedding
            // extraction above, so the established malformed-row
            // semantics are untouched (missing chunk_id,
            // missing/unparseable embedding, and null components
            // still count bad_dims exactly as the Python port does).
            // The gate catches what extraction cannot: wrong types on
            // model / model_version / usage, unknown fields under
            // freeze, and contract-version mismatch.
            match embedding_contract.validate_gated(&v) {
                etl_schema::GateOutcome::Accepted { drift } => {
                    run_drift.record(drift);
                }
                etl_schema::GateOutcome::Rejected { violation, drift } => {
                    run_drift.record(drift);
                    reject_row(
                        cfg,
                        &rejected_row_contract,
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
                        &format!(
                            "contract violation ({} v{}): {}",
                            embedding_contract.name, embedding_contract.version, violation
                        ),
                        &line,
                    )?;
                    continue;
                }
            }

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
                        &rejected_row_contract,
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
                        &rejected_row_contract,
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

            // (Merge note, FB9-onto-chimney-10x: this replaces the
            // contract re-validation gate (D2/E9) for the dims check —
            // the shape gate above already validated the row under the
            // same mode, so the only violation the re-validation could
            // newly surface was VectorDimensionMismatch, which this
            // check covers with the precise triple + rejected-file
            // record.)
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
                    &rejected_row_contract,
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
                            // History Mode (E9): close the replaced
                            // row's open version BEFORE the DELETE —
                            // the superseding run is this run, and
                            // the closed version keeps its full
                            // history (never an overwrite).
                            history_summary.versions_closed +=
                                crate::history::close_versions(
                                    conn,
                                    run_id,
                                    &cid,
                                    &old_row.model,
                                    &old_row.config,
                                )?;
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
            // History Mode (E9): open a version for the inserted row,
            // in the same transaction as the insert — the two commit
            // or roll back together, so the current view
            // (`valid_to IS NULL`) can never diverge from the
            // embeddings table.
            crate::history::open_version(
                conn,
                run_id,
                &crate::history::NewVersion {
                    chunk_id: &cid,
                    model: &model,
                    config: &config,
                    dimensions: dims as i64,
                    source_hash: &source_hash,
                    vector: &packed,
                    created_at: &cfg.created_at,
                },
            )?;
            history_summary.versions_opened += 1;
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
    // Least privilege (D7): the main flow keeps its Connection — it IS the
    // DB writer — but the helpers run through narrow adapters borrowed
    // from it; they never see the raw session.
    let post_load_checks =
        perform_checks(&SqliteLoadDb::borrowed(conn), &check_pairs, &l2_norms)?;
    println!(
        "{}",
        serde_json::json!({ "checks": post_load_checks })
    );
    // Load-stage integrity gate (KPX-193): the checks above were
    // print-only — a load with orphan embeddings or provenance deltas
    // sealed anyway. Now the run halts here (no drain, no receipt)
    // when a delta exceeds its caller-set threshold, with the failing
    // metric named in the error.
    post_load_checks.enforce(&cfg.integrity_thresholds)?;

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
    let input_names: Vec<String> = active_files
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
    let drain = drain_queue_multi(&mut SqliteLoadDbMut::borrowed(conn), &drains)?;

    // ---- audit ----
    check_order.push("audit".to_string());
    let loaded_ids: Vec<String> = loaded_chunk_ids.iter().cloned().collect();
    let audit_dedup_result = audit_dedup(&SqliteLoadDb::borrowed(conn), &loaded_ids)?;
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
    assert_per_model_matches(&SqliteLoadDb::borrowed(conn), &loaded_ids, &reconciled)?;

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
            let mut data =
                audit_mixed_load(&SqliteLoadDb::borrowed(conn), &shard_files, m)?;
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
    // Receipt covers the files THIS run processed (D4: skipped files
    // are not in this run's receipt — their seal is the earlier run's).
    let files = file_hashes_for(&active_files)?;
    // Receipt pairs: loaded pairs; if nothing loaded, the attempted pairs.
    let receipt_pairs: Vec<(String, String)> = if !loaded_pairs.is_empty() {
        loaded_pairs.clone()
    } else {
        drain_pairs.clone()
    };
    let ended_at = now_iso();
    let receipt = write_receipt(
        &mut SqliteLoadDbMut::borrowed(conn),
        &receipt_pairs,
        &cfg.created_at,
        &ended_at,
        &files,
    )?;

    // ---- watermark seal (CHIMNEY 10/10 D4) ----
    // ONLY on success: this is the last fallible step before the
    // report seals, so every error return above leaves no watermark
    // behind. Each file's derived fields (chunk count +
    // content-set hash) are recomputed from the target itself —
    // the same function the rebuild uses — then all rows commit
    // in one transaction. A fully-skipped run seals nothing: the
    // stored watermarks are already the truth.
    if !plan.active.is_empty() {
        let mut state_db = SqliteLoadDbMut::borrowed(conn);
        seal_file_watermarks(
            &mut state_db,
            &plan.active,
            &receipt.receipt_id,
            manifest_sha256.as_deref(),
            max_bytes,
        )?;
    }

    // ---- drift proposals (CHIMNEY 10/10 E9, absorb mode) ----
    // A proposal is a WRITTEN ARTIFACT in
    // `<rejected_dir>/contract-proposals/` (the loader's file-output
    // dir, next to the rejected rows and the lineage events). It
    // never applies itself: no code path here (or anywhere) writes a
    // contract from a proposal. A failed proposal write warns and
    // continues — the drift is already recorded in the report below,
    // and the proposal can be regenerated from it. Only the
    // embedding contract can propose: it is the one contract whose
    // rows arrive per-record from outside; the other three gate
    // loader-constructed records.
    let mut drift_proposals: Vec<PathBuf> = Vec::new();
    if let Some(report) = run_drift.contracts.get("embedding") {
        if let Some(proposal) =
            etl_schema::ContractBumpProposal::from_report(report, run_id)
        {
            let dir = loader_lineage_dir(cfg).join("contract-proposals");
            let path = dir.join(proposal.file_name());
            let write = (|| -> Result<(), LoadError> {
                std::fs::create_dir_all(&dir)?;
                let json = serde_json::to_string_pretty(&proposal)?;
                std::fs::write(&path, etl_scrub::scrub(&json).into_owned())?;
                Ok(())
            })();
            match write {
                Ok(()) => drift_proposals.push(path),
                Err(e) => eprintln!(
                    "warning: could not write drift proposal {}: {e}",
                    path.display()
                ),
            }
        }
    }

    let mut report = LoadReport {
        report_id: String::new(),
        run_version: RunVersion::current(),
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
        contracts: vec![
            embedding_contract.reference(),
            boundary_manifest_contract.reference(),
            rejected_row_contract.reference(),
            file_rejection_contract.reference(),
        ],
        drift: run_drift,
        history: history_summary,
        drift_proposals,
        rejected_dims_mismatch_rows: rejected_dims_rows,
    };
    report.report_id = report.canonical_hash();
    Ok(report)
}

/// Reject one row: write it to the file's rejected-rows file (lazy writer),
/// record it in the provenance report (capped) + the audit maps. The record
/// validates against the rejected-row contract before it is written (D2) —
/// a drifted record shape fails the run closed, never a bad rejected file.
#[allow(clippy::too_many_arguments)]
fn reject_row(
    cfg: &LoadConfig,
    contract: &etl_schema::Contract,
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
    // The writer was inserted just above (or already existed), so
    // get_mut always finds it — but a missing writer is a typed error
    // (C9), never a panic.
    let w = writers.get_mut(basename).ok_or_else(|| {
        LoadError::Other(format!(
            "internal: rejected-rows writer missing for {basename} after creation"
        ))
    })?;
    // FB7-U1's rejected-row shape: {chunk_id, model, line, reject_reason, row}.
    // The record is scrubbed at write time (CHIMNEY 10/10 C1): the raw
    // row and the reason quote input-file content, which can carry a
    // secret. Hashes (chunk_id) survive scrubbing by design.
    let record = serde_json::json!({
        "chunk_id": chunk_id,
        "model": row_model,
        "line": line_no,
        "reject_reason": reason,
        "row": raw_line,
    });
    if let Err(v) = contract.validate(&record) {
        return Err(LoadError::Contract(format!(
            "rejected row violates {} v{}: {}",
            contract.name, contract.version, v
        )));
    }
    writeln!(w, "{}", etl_scrub::scrub(&record.to_string()))?;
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
    use crate::db::StateDb;
    use crate::state::{content_set_hash, rebuild_file_watermark, verify_file_watermark};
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

    /// A chunk WITH a content sha256 + source id (D4: the rebuild's
    /// target-derived fields read these columns).
    fn insert_chunk_sha(conn: &Connection, id: &str, source_id: &str, sha: &str) {
        conn.execute(
            "INSERT INTO chunks (id, source_id, source_hash, text, sha256) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, source_id, format!("sh-{}", id), format!("text-{}", id), sha],
        )
        .unwrap();
    }

    /// Watermark rows in `chimney_state`: (source_id, content_hash,
    /// chunk_count, content_set_hash, run_id, manifest_id).
    fn watermark_rows(
        conn: &Connection,
    ) -> Vec<(String, String, i64, String, String, Option<String>)> {
        let mut stmt = conn
            .prepare("SELECT source_id, content_hash, chunk_count, content_set_hash, run_id, manifest_id FROM chimney_state ORDER BY source_id")
            .unwrap();
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, i64>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Option<String>>(5)?,
                ))
            })
            .unwrap();
        rows.map(|r| r.unwrap()).collect()
    }

    fn embeddings_count(conn: &Connection) -> i64 {
        conn.query_row("select count(*) from embeddings", [], |r| r.get(0))
            .unwrap()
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
    fn sealed_report_binds_the_run_version() {
        // D7: every load seals its report (report_id over the whole
        // report, run_version covered by it) — tampering with the
        // version OR any counted field breaks verify().
        let dir = tmpdir("seal");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1);
        assert!(report.verify(), "fresh seal verifies");
        assert_eq!(report.report_id.len(), 64);
        assert!(report.report_id.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(report.run_version, etl_schema::RunVersion::current());
        assert!(!report.run_version.commit.is_empty());
        assert_eq!(report.run_version.workspace_version, "0.1.0");
        // The seal survives a JSON round-trip (the cli prints the
        // report as JSON — the printed artifact is verifiable).
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["run_version"]["commit"], report.run_version.commit);
        let reparsed: LoadReport = serde_json::from_value(json).unwrap();
        assert!(reparsed.verify());
        // Tampering with the version breaks the seal.
        let mut tampered = report.clone();
        tampered.run_version.commit = "0".repeat(40);
        assert!(!tampered.verify());
        let mut tampered = report.clone();
        tampered.run_version.branch = "forged-branch".to_string();
        assert!(!tampered.verify());
        // Tampering with a counted field breaks the seal too.
        let mut tampered = report.clone();
        tampered.stats.inserted = 999;
        assert!(!tampered.verify());
        // A pre-D7 report (no report_id / run_version) still parses
        // and correctly fails verify().
        let mut old = serde_json::to_value(&report).unwrap();
        old.as_object_mut().unwrap().remove("report_id");
        old.as_object_mut().unwrap().remove("run_version");
        let parsed: LoadReport = serde_json::from_value(old).unwrap();
        assert!(!parsed.run_version.is_known());
        assert!(!parsed.verify());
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
        // D2: the persisted rejection validates against its contract.
        etl_schema::file_rejection_contract()
            .expect("file-rejection contract parses")
            .validate(&rej)
            .expect("file rejection must satisfy its contract");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // D3 lineage tests: a fixture load emits START + COMPLETE with a
    // matching runId; a rejected load emits START + FAIL. The events
    // land in openlineage.jsonl in the rejected-rows dir (the
    // loader's file-output dir), and validate against the
    // OpenLineage shape.

    #[test]
    fn lineage_start_complete_on_success() {
        let dir = tmpdir("lineage-ok");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1);
        let events =
            etl_lineage::read_events(&cfg.rejected_dir.join("openlineage.jsonl"))
                .expect("lineage file written");
        assert_eq!(events.len(), 2, "one START + one COMPLETE");
        assert_eq!(events[0]["eventType"], "START");
        assert_eq!(events[1]["eventType"], "COMPLETE");
        assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
        assert_eq!(events[1]["job"]["name"], "etl-load-embeddings");
        // COMPLETE references the sealed report id as the manifest
        // id, and the contracts facet carries the real versions from
        // the report.
        assert_eq!(
            events[1]["runFacets"]["lucidota_run"]["manifest_id"],
            report.report_id
        );
        assert_eq!(
            events[1]["runFacets"]["lucidota_run_version"]["run_version"]["commit"],
            report.run_version.commit
        );
        let facet_contracts = events[1]["runFacets"]["lucidota_contracts"]["contracts"]
            .as_array()
            .expect("contracts facet is a list");
        assert_eq!(facet_contracts.len(), 4);
        assert_eq!(facet_contracts[0]["name"], "embedding");
        // The version is the live contract's, never a hardcoded copy.
        assert_eq!(
            facet_contracts[0]["version"],
            etl_schema::embedding_contract().expect("embedding contract").version
        );
        // Input datasets gain the embedding contract facet on
        // COMPLETE (additive metadata — START listed them bare).
        assert_eq!(
            events[1]["inputs"][0]["facets"]["lucidota_schema"]["contract"]["name"],
            "embedding"
        );
        assert!(events[0]["inputs"][0]["facets"].is_null());
        // No monitors facet: the loader has no monitor.
        assert!(events[1]["runFacets"]["lucidota_monitors"].is_null());
        for e in &events {
            assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lineage_start_fail_on_whole_file_rejection() {
        let dir = tmpdir("lineage-fail");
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
        let events =
            etl_lineage::read_events(&cfg.rejected_dir.join("openlineage.jsonl"))
                .expect("lineage file written");
        assert_eq!(events.len(), 2, "one START + one FAIL");
        assert_eq!(events[0]["eventType"], "START");
        assert_eq!(events[1]["eventType"], "FAIL");
        assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
        let msg = events[1]["runFacets"]["errorMessage"]["message"]
            .as_str()
            .expect("FAIL carries an error message");
        assert!(msg.contains("no per-row model and no manifest"), "{msg}");
        // The contracts the run loaded before failing ride on FAIL.
        assert_eq!(
            events[1]["runFacets"]["lucidota_contracts"]["contracts"]
                .as_array()
                .expect("contracts facet is a list")
                .len(),
            4
        );
        // A failed run seals nothing: no manifest id.
        assert!(events[1]["runFacets"]["lucidota_run"]["manifest_id"].is_null());
        for e in &events {
            assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
        }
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
        let (manifest, _) = derive_boundary_manifest(
            &[(shard.clone(), 2)],
            &[],
            Some(&manifest_path),
            DEFAULT_MAX_PROVIDER_BYTES,
        )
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

    #[test]
    fn oversized_provider_line_fails_cleanly_not_oom() {
        // C2: a 2 KiB provider-output line with a 1 KiB cap must fail
        // with a named bounded-read error, not OOM and not a panic.
        // With a configured model the preflight sample is skipped, so
        // the cap trips in distinct_row_models (LoadError::BoundedRead).
        let dir = tmpdir("oversize");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        // One line, ~2.1 KiB: a huge "text" field keeps it one JSON line.
        let line = format!(
            "{{\"chunk_id\":\"c1\",\"model\":\"{MISTRAL}\",\"embedding\":[1.0,0.0,0.0,0.0],\"text\":\"{}\"}}",
            "x".repeat(2048)
        );
        write_jsonl(&path, &[line]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        cfg.max_provider_bytes = 1024;
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(
            err.to_string().contains("bounded-read limit"),
            "expected a bounded-read error, got: {err}"
        );
        // Zero rows inserted: the cap trips before the load loop runs.
        let count: i64 = conn
            .query_row("select count(*) from embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contract_unknown_field_row_rejected_not_loaded() {
        let dir = tmpdir("contract-freeze");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        insert_chunk(&conn, "c2", "t");
        let path = dir.join("in.jsonl");
        // A valid row smuggling an unknown field: the frozen embedding
        // contract must reject it.
        let mut bad = row_json("c1", None, 1024, 1.0);
        bad.pop();
        bad.push_str(r#","text":"smuggled"}"#);
        write_jsonl(&path, &[bad, row_json("c2", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        // The frozen contract rejects the smuggled-field row; the valid
        // row still loads. One bad row must not kill the load.
        assert_eq!(report.stats.inserted, 1);
        assert_eq!(report.provenance[0].rows_rejected, 1);
        assert_eq!(report.rejected_files.len(), 1);
        let rejected = std::fs::read_to_string(&report.rejected_files[0]).unwrap();
        assert!(rejected.contains("c1"));
        assert!(rejected.contains("contract violation"));
        assert!(rejected.contains("unknown field"));
        // D2: every line of the rejected-rows file validates against
        // the rejected-row contract — the rejects path is contracted
        // too, not just the load path.
        let rej_contract =
            etl_schema::rejected_row_contract().expect("rejected-row contract parses");
        for line in rejected.lines() {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            rej_contract
                .validate(&v)
                .expect("rejected row must satisfy its contract");
        }
        // The run is auditable against its contracts (D2: all four
        // loader contracts, with the bumped embedding version).
        assert_eq!(report.contracts.len(), 4);
        assert_eq!(report.contracts[0].name, "embedding");
        assert_eq!(report.contracts[0].version, "1.1.0");
        assert_eq!(report.contracts[1].name, "boundary-manifest");
        assert_eq!(report.contracts[1].version, "1.0.0");
        assert_eq!(report.contracts[2].name, "rejected-row");
        assert_eq!(report.contracts[2].version, "1.0.0");
        assert_eq!(report.contracts[3].name, "file-rejection");
        assert_eq!(report.contracts[3].version, "1.0.0");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contract_wrong_type_model_row_rejected() {
        let dir = tmpdir("contract-type");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        let path = dir.join("in.jsonl");
        // A non-string model would silently inherit the configured model
        // without the gate (row_model reads None for non-strings); the
        // contract catches it.
        let line = format!(
            "{{\"chunk_id\":\"c1\",\"embedding\":{},\"model\":42}}",
            vec_json(1024, 1.0, 0.0)
        );
        write_jsonl(&path, &[line]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 0);
        assert_eq!(report.provenance[0].rows_rejected, 1);
        let rejected = std::fs::read_to_string(&report.rejected_files[0]).unwrap();
        assert!(rejected.contains("contract violation"));
        assert!(rejected.contains("model"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contract_producer_shapes_load() {
        // Every field the three embed binaries emit must pass the
        // frozen contract: nv/fb-embed's model_version, cf-embed's
        // usage object (first batch line) and usage null (other lines).
        let dir = tmpdir("contract-shapes");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        insert_chunk(&conn, "c2", "t");
        insert_chunk(&conn, "c3", "t");
        let path = dir.join("in.jsonl");
        let lines = vec![
            format!(
                "{{\"chunk_id\":\"c1\",\"embedding\":{},\"model\":\"{MISTRAL}\",\"model_version\":\"{MISTRAL}\"}}",
                vec_json(1024, 1.0, 0.0)
            ),
            format!(
                "{{\"chunk_id\":\"c2\",\"embedding\":{},\"model\":\"{MISTRAL}\",\"usage\":{{\"prompt_tokens\":5}}}}",
                vec_json(1024, 2.0, 0.0)
            ),
            format!(
                "{{\"chunk_id\":\"c3\",\"embedding\":{},\"model\":\"{MISTRAL}\",\"usage\":null}}",
                vec_json(1024, 3.0, 0.0)
            ),
        ];
        write_jsonl(&path, &lines);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 3);
        assert_eq!(report.provenance[0].rows_rejected, 0);
        assert_eq!(report.contracts.len(), 4);
        assert_eq!(report.contracts[0].name, "embedding");
        assert_eq!(report.contracts[0].version, "1.1.0");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The D6 wired-path proof: the SAME embedding rows loaded via the
    /// JSONL leg, the Arrow IPC-file leg (`.arrow`), and the Arrow
    /// IPC-stream leg (`.arrows`) produce identical DB state and
    /// identical stats. RowField mode (no configured model), so the
    /// Arrow preflight sampler + `distinct_row_models` run for real.
    /// Timings are printed (run with --nocapture), not asserted.
    #[test]
    fn arrow_leg_matches_jsonl_leg_end_to_end() {
        let dir = tmpdir("arrow-legs");
        // 25 rows: 1 nonfinite sentinel FIRST (it must be the 0th
        // insert — the loader samples finiteness only when
        // `inserted % 500 == 0`, so a later sentinel would never be
        // sampled), 20 plain valid, 1 usage object, 1 usage-null +
        // model_version, 1 orphan, 1 bad-dims.
        let mut lines: Vec<String> = Vec::new();
        let mut sentinel_vec = vec_json(1024, 0.0, 0.0);
        sentinel_vec = sentinel_vec.replacen("0", "\"__NAN__\"", 1);
        lines.push(format!(
            "{{\"chunk_id\":\"c0\",\"embedding\":{sentinel_vec},\"model\":\"{MISTRAL}\"}}"
        ));
        for i in 1..21 {
            lines.push(row_json(&format!("c{i}"), Some(MISTRAL), 1024, i as f32));
        }
        lines.push(format!(
            "{{\"chunk_id\":\"c21\",\"embedding\":{},\"model\":\"{MISTRAL}\",\"usage\":{{\"prompt_tokens\":5}}}}",
            vec_json(1024, 21.0, 0.0)
        ));
        lines.push(format!(
            "{{\"chunk_id\":\"c22\",\"embedding\":{},\"model\":\"{MISTRAL}\",\"model_version\":\"{MISTRAL}\",\"usage\":null}}",
            vec_json(1024, 22.0, 0.0)
        ));
        lines.push(row_json("c23", Some(MISTRAL), 1024, 23.0)); // orphan
        lines.push(row_json("c24", Some(MISTRAL), 512, 24.0)); // bad dims

        let jsonl_path = dir.join("in.jsonl");
        write_jsonl(&jsonl_path, &lines);
        // The Arrow fixtures carry the SAME Values (parsed from the
        // same lines), so any divergence is the leg's fault.
        let values: Vec<serde_json::Value> = lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let batch =
            etl_arrow::values_to_batch(etl_arrow::SchemaKind::Embedding, &values).unwrap();
        let arrow_path = dir.join("in.arrow");
        std::fs::write(
            &arrow_path,
            etl_arrow::write_ipc_file_bytes(&etl_arrow::embedding_schema(), &[batch.clone()])
                .unwrap(),
        )
        .unwrap();
        let arrows_path = dir.join("in.arrows");
        std::fs::write(
            &arrows_path,
            etl_arrow::write_ipc_stream_bytes(&etl_arrow::embedding_schema(), &[batch]).unwrap(),
        )
        .unwrap();

        fn run_one(
            dir: &Path,
            tag: &str,
            input: PathBuf,
        ) -> (LoadReport, Vec<(String, String, i64, String, Vec<u8>)>, std::time::Duration)
        {
            let db = dir.join(format!("db-{tag}.sqlite"));
            let mut conn = setup_db(&db);
            for i in 0..23 {
                insert_chunk(&conn, &format!("c{i}"), "t");
            }
            insert_chunk(&conn, "c24", "t");
            let mut cfg = LoadConfig::mixed();
            cfg.db_path = db.clone();
            cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
            cfg.input_files = vec![input];
            cfg.resolve_defaults();
            let start = std::time::Instant::now();
            let report = load_embeddings(&cfg, &mut conn).unwrap();
            let elapsed = start.elapsed();
            let mut stmt = conn
                .prepare(
                    "select chunk_id, model, dimensions, config, vector from embeddings order by chunk_id",
                )
                .unwrap();
            let rows: Vec<(String, String, i64, String, Vec<u8>)> = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, i64>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, Vec<u8>>(4)?,
                    ))
                })
                .unwrap()
                .map(|r| r.unwrap())
                .collect();
            (report, rows, elapsed)
        }

        let (rep_jsonl, db_jsonl, t_jsonl) = run_one(&dir, "jsonl", jsonl_path.clone());
        let (rep_arrow, db_arrow, t_arrow) = run_one(&dir, "arrow", arrow_path.clone());
        let (rep_arrows, db_arrows, t_arrows) = run_one(&dir, "arrows", arrows_path.clone());

        // Expected counts, all three legs.
        for (tag, rep) in [("jsonl", &rep_jsonl), ("arrow", &rep_arrow), ("arrows", &rep_arrows)] {
            assert_eq!(rep.stats.lines, 25, "{tag}: lines");
            assert_eq!(rep.stats.inserted, 23, "{tag}: inserted");
            assert_eq!(rep.stats.orphan, 1, "{tag}: orphan");
            assert_eq!(rep.stats.bad_dims, 1, "{tag}: bad_dims");
            assert_eq!(rep.stats.dupe, 0, "{tag}: dupe");
            assert_eq!(rep.stats.nonfinite_sample, vec!["c0"], "{tag}: nonfinite");
            assert_eq!(
                rep.provenance[0].provenance,
                Some(OutModelProvenance::RowField),
                "{tag}: provenance"
            );
            assert_eq!(rep.provenance[0].rows_rejected, 0, "{tag}: rejected");
        }
        // Identical DB state, byte for byte (vectors included).
        assert_eq!(db_jsonl, db_arrow, "arrow file leg DB differs");
        assert_eq!(db_jsonl, db_arrows, "arrow stream leg DB differs");
        assert_eq!(db_jsonl.len(), 23);
        eprintln!(
            "[loader timings] fixture: 25 rows x 1024 dims | JSONL load: {:?} ({} bytes) | Arrow file load: {:?} ({} bytes) | Arrow stream load: {:?} ({} bytes)",
            t_jsonl,
            std::fs::metadata(&jsonl_path).unwrap().len(),
            t_arrow,
            std::fs::metadata(&arrow_path).unwrap().len(),
            t_arrows,
            std::fs::metadata(&arrows_path).unwrap().len(),
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An Arrow input with no per-row model and no manifest is
    /// refused whole-file, exactly like the JSONL leg (the forward
    /// rule, FB8-U4) — the Arrow sampler must see the same absence.
    #[test]
    fn arrow_leg_no_model_no_manifest_refused() {
        let dir = tmpdir("arrow-nomodel");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "t");
        let values =
            vec![serde_json::json!({"chunk_id": "c1", "embedding": [0.1, 0.2]})];
        let batch =
            etl_arrow::values_to_batch(etl_arrow::SchemaKind::Embedding, &values).unwrap();
        let path = dir.join("in.arrow");
        std::fs::write(
            &path,
            etl_arrow::write_ipc_file_bytes(&etl_arrow::embedding_schema(), &[batch]).unwrap(),
        )
        .unwrap();
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(err.to_string().contains("no per-row model"), "{err}");
        let count: i64 = conn
            .query_row("select count(*) from embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contract_vector_dims_mismatch_fails_with_params() {
        // D2: the embedding contract's vector check is parameterized
        // with the resolved model's dims — the YAML declares no fixed
        // length (dims are model-dependent), so shape-only validation
        // passes any length, but the parameterized check fails a
        // mismatch with the named violation. This is the check the
        // load loop and the pre-pass run per row.
        let contract = etl_schema::embedding_contract().expect("embedding contract parses");
        let row: serde_json::Value = serde_json::from_str(&row_json("c1", Some(MISTRAL), 4, 1.0))
            .unwrap();
        // Shape-only: no dims in the YAML, so any length passes.
        contract.validate(&row).expect("shape-only passes");
        // Mistral resolves to 1024 in the provider table; a 4-wide
        // row fails the parameterized check.
        let params = etl_schema::ValidationParams::with_vector_dimensions(1024);
        let err = contract.validate_with_params(&row, &params).unwrap_err();
        assert_eq!(err.kind(), "vector_dimension_mismatch");
        assert_eq!(
            err,
            etl_schema::ContractViolation::VectorDimensionMismatch {
                field: "embedding".to_string(),
                expected: 1024,
                found: 4,
            }
        );
        // The same row passes when the params match its length.
        let params = etl_schema::ValidationParams::with_vector_dimensions(4);
        contract
            .validate_with_params(&row, &params)
            .expect("matching dims pass");
    }

    // ---- D4: state in the destination + target-as-bookmark ----

    #[test]
    fn d4_first_run_writes_watermark() {
        let dir = tmpdir("d4-first");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk_sha(&conn, "c1", "doc-a", "sha-c1");
        insert_chunk_sha(&conn, "c2", "doc-a", "sha-c2");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json("c1", None, 1024, 1.0), row_json("c2", None, 1024, 2.0)],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path.clone()];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 2);
        let rows = watermark_rows(&conn);
        assert_eq!(rows.len(), 1);
        let (source_id, content_hash, chunk_count, set_hash, run_id, manifest_id) = &rows[0];
        assert_eq!(source_id, "file:in.jsonl");
        assert_eq!(content_hash, &sha256_file(&path).unwrap());
        assert_eq!(*chunk_count, 2);
        assert_eq!(
            set_hash,
            &content_set_hash(&["sha-c1".to_string(), "sha-c2".to_string()])
        );
        // Sealed with the run's receipt id; no boundary manifest here.
        assert_eq!(run_id, &report.receipt.as_ref().unwrap().receipt_id);
        assert_eq!(manifest_id, &None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn d4_second_run_processes_zero_files() {
        let dir = tmpdir("d4-second");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk_sha(&conn, "c1", "doc-a", "sha-c1");
        insert_chunk_sha(&conn, "c2", "doc-a", "sha-c2");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json("c1", None, 1024, 1.0), row_json("c2", None, 1024, 2.0)],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let first = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(first.stats.inserted, 2);
        assert_eq!(embeddings_count(&conn), 2);
        // No changes: the second run processes ZERO files.
        let second = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(second.stats.lines, 0);
        assert_eq!(second.stats.inserted, 0);
        assert!(second.provenance.is_empty());
        assert_eq!(embeddings_count(&conn), 2);
        // The watermark is untouched (same row, same run_id).
        assert_eq!(watermark_rows(&conn).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn d4_modified_file_reprocessed() {
        let dir = tmpdir("d4-modified");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk_sha(&conn, "c1", "doc-a", "sha-c1");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path.clone()];
        let first = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(first.stats.inserted, 1);
        // Append a row for a new chunk: the file changed, so the
        // next run reprocesses it (c1 already present, c2 inserted).
        insert_chunk_sha(&conn, "c2", "doc-a", "sha-c2");
        write_jsonl(
            &path,
            &[row_json("c1", None, 1024, 1.0), row_json("c2", None, 1024, 2.0)],
        );
        let second = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(second.stats.lines, 2);
        assert_eq!(second.stats.inserted, 1);
        assert_eq!(embeddings_count(&conn), 2);
        // The watermark resealed to the new content + chunk set.
        let rows = watermark_rows(&conn);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].1, sha256_file(&path).unwrap());
        assert_eq!(rows[0].2, 2);
        assert_eq!(
            rows[0].3,
            content_set_hash(&["sha-c1".to_string(), "sha-c2".to_string()])
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn d4_failed_run_writes_no_watermark() {
        // Mixed mode + rows with no per-row model: provenance fails
        // the run (whole-file rejection) after planning ran.
        let dir = tmpdir("d4-failed");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
        let mut cfg = LoadConfig::mixed();
        cfg.db_path = db.clone();
        cfg.created_at = "2026-11-19T00:00:00+00:00".to_string();
        cfg.input_files = vec![path];
        cfg.resolve_defaults();
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(err.to_string().contains("no per-row model"), "{err}");
        assert_eq!(embeddings_count(&conn), 0);
        // The table exists (planning ensures it) but holds NO row:
        // state is saved only on a clean exit.
        assert!(watermark_rows(&conn).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn d4_rebuild_matches_stored_after_load() {
        let dir = tmpdir("d4-rebuild");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk_sha(&conn, "c1", "doc-a", "sha-c1");
        insert_chunk_sha(&conn, "c2", "doc-a", "sha-c2");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json("c1", None, 1024, 1.0), row_json("c2", None, 1024, 2.0)],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path.clone()];
        load_embeddings(&cfg, &mut conn).unwrap();
        drop(conn);
        // Fresh adapter (a new connection): rebuild from the target
        // matches the stored watermark's derived fields.
        let db2 = SqliteLoadDbMut::open(&db).unwrap();
        let stored = db2
            .read_watermark("file:in.jsonl")
            .unwrap()
            .expect("watermark sealed");
        let rebuilt = rebuild_file_watermark(
            &db2,
            &path,
            etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap();
        assert_eq!(rebuilt, stored.derived());
        assert!(verify_file_watermark(
            &db2,
            &stored,
            &path,
            etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap());
        // Delete the stored row: rebuild still recomputes the same
        // fields from the target alone.
        drop(db2);
        let conn3 = Connection::open(&db).unwrap();
        conn3
            .execute(
                "DELETE FROM chimney_state WHERE source_id='file:in.jsonl'",
                [],
            )
            .unwrap();
        drop(conn3);
        let db4 = SqliteLoadDbMut::open(&db).unwrap();
        assert!(db4.read_watermark("file:in.jsonl").unwrap().is_none());
        let rebuilt2 = rebuild_file_watermark(
            &db4,
            &path,
            etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap();
        assert_eq!(rebuilt2, stored.derived());
        drop(db4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn d4_watermark_survives_loader_restart() {
        // The watermark lives in the DB, not in memory: close the
        // loader's connection, reopen it, and the rerun still
        // processes zero files.
        let dir = tmpdir("d4-restart");
        let db = dir.join("db.sqlite");
        let path = dir.join("in.jsonl");
        {
            let mut conn = setup_db(&db);
            insert_chunk_sha(&conn, "c1", "doc-a", "sha-c1");
            write_jsonl(&path, &[row_json("c1", None, 1024, 1.0)]);
            let mut cfg = base_cfg(&db, MISTRAL);
            cfg.input_files = vec![path.clone()];
            let first = load_embeddings(&cfg, &mut conn).unwrap();
            assert_eq!(first.stats.inserted, 1);
        }
        let mut conn2 = Connection::open(&db).unwrap();
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let second = load_embeddings(&cfg, &mut conn2).unwrap();
        assert_eq!(second.stats.lines, 0);
        assert_eq!(second.stats.inserted, 0);
        assert_eq!(embeddings_count(&conn2), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- E9: schema drift + History Mode (SCD2) ----

    /// A row with one extra field (drift): the extra field's raw JSON
    /// fragment, e.g. `"surprise": true`.
    fn row_json_extra(cid: &str, model: &str, dims: usize, extra: &str) -> String {
        format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":{},\"model\":\"{}\",{}}}",
            cid,
            vec_json(dims, 1.0, 0.0),
            model,
            extra
        )
    }

    fn history_rows(conn: &Connection) -> Vec<(String, String, String, Option<String>)> {
        let mut stmt = conn
            .prepare(
                "SELECT chunk_id, model, valid_from, valid_to FROM embedding_history ORDER BY chunk_id, model",
            )
            .unwrap();
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                ))
            })
            .unwrap();
        rows.map(|r| r.unwrap()).collect()
    }

    #[test]
    fn e9_scd2_reembed_new_model_keeps_both_versions() {
        // SCD2 end-to-end: load c1 under mistral, then re-embed c1
        // under nemotron (higher plan rank) — the dedup replaces the
        // row, and history keeps BOTH versions with correct validity
        // intervals. Rebuild from history reproduces the current view.
        let dir = tmpdir("e9-scd2");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        // Run 1: mistral (1024d).
        let f1 = dir.join("mistral.jsonl");
        write_jsonl(&f1, &[row_json("c1", Some(MISTRAL), 1024, 1.0)]);
        let mut cfg1 = base_cfg(&db, MISTRAL);
        cfg1.input_files = vec![f1];
        let r1 = load_embeddings(&cfg1, &mut conn).unwrap();
        assert_eq!(r1.stats.inserted, 1);
        assert_eq!(r1.history.versions_opened, 1);
        assert_eq!(r1.history.versions_closed, 0);
        assert!(r1.verify(), "sealed report must verify with E9 fields");
        assert_eq!(history_rows(&conn).len(), 1);
        let (run1, _) = {
            let h = history_rows(&conn);
            (h[0].2.clone(), h[0].3.clone())
        };
        // Run 2: nemotron-3.5 (2048d) — a DIFFERENT file (else the D4
        // watermark skips it as unchanged).
        let f2 = dir.join("nvidia.jsonl");
        write_jsonl(
            &f2,
            &[row_json("c1", Some("nvidia/nemotron-3.5-embed-1b"), 2048, 2.0)],
        );
        let mut cfg2 = base_cfg(&db, "nvidia/nemotron-3.5-embed-1b");
        cfg2.input_files = vec![f2];
        let r2 = load_embeddings(&cfg2, &mut conn).unwrap();
        assert_eq!(r2.stats.inserted, 1);
        assert_eq!(r2.history.versions_opened, 1);
        assert_eq!(r2.history.versions_closed, 1);
        assert!(r2.verify());
        // The embeddings table holds ONE row: the new model.
        assert_eq!(embeddings_count(&conn), 1);
        let model: String = conn
            .query_row("SELECT model FROM embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(model, "nvidia/nemotron-3.5-embed-1b");
        // History holds TWO versions; the current view shows the new one.
        let hist = history_rows(&conn);
        assert_eq!(hist.len(), 2, "both versions kept: {hist:?}");
        let current = crate::history::current_versions(&conn).unwrap();
        assert_eq!(current.len(), 1);
        assert_eq!(current[0].model, "nvidia/nemotron-3.5-embed-1b");
        assert!(current[0].is_current());
        // Validity intervals: the old version runs [run1, run2), the
        // new version [run2, NULL) — the run that closed the old one
        // is the run that opened the new one.
        let old = hist.iter().find(|h| h.1 == MISTRAL).unwrap();
        let new = hist
            .iter()
            .find(|h| h.1 == "nvidia/nemotron-3.5-embed-1b")
            .unwrap();
        assert_eq!(old.2, run1, "old version opened by run 1");
        assert_eq!(old.3.as_deref(), Some(new.2.as_str()), "closed by run 2");
        assert_ne!(new.2, run1, "run ids are distinct per load");
        assert_eq!(new.3, None, "new version is current");
        // Every version traces to its sealing run: the closing run id
        // is a real loader run id (load-<sha16>).
        assert!(new.2.starts_with("load-"), "run id shape: {}", new.2);
        // Rebuild from history reproduces the current view exactly.
        let before: Vec<(String, String, String, Vec<u8>)> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id, model, config, vector FROM embeddings ORDER BY chunk_id")
                .unwrap();
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                    ))
                })
                .unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        let rebuilt = crate::history::rebuild_embeddings_from_history(&conn).unwrap();
        assert_eq!(rebuilt, 1);
        let after: Vec<(String, String, String, Vec<u8>)> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id, model, config, vector FROM embeddings ORDER BY chunk_id")
                .unwrap();
            let rows = stmt
                .query_map([], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Vec<u8>>(3)?,
                    ))
                })
                .unwrap();
            rows.map(|r| r.unwrap()).collect()
        };
        assert_eq!(before, after, "rebuild reproduces the current view");
        // And history itself is untouched by the rebuild.
        assert_eq!(history_rows(&conn).len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e9_drift_freeze_default_rejects_and_reports() {
        // Default (no override): freeze — the drifted row is rejected
        // exactly as before E9, AND the drift is recorded in the run's
        // drift report (so the operator sees what drifted).
        let dir = tmpdir("e9-freeze");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json_extra("c1", MISTRAL, 1024, "\"surprise\": true")],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 0, "freeze rejects the drifted row");
        assert_eq!(report.rejected_files.len(), 1);
        assert_eq!(report.history.versions_opened, 0);
        assert!(report.drift_proposals.is_empty(), "freeze never proposes");
        let emb = report
            .drift
            .contracts
            .get("embedding")
            .expect("embedding drift report recorded");
        assert_eq!(emb.mode, etl_schema::DriftMode::Freeze);
        assert_eq!(emb.records_checked, 1);
        assert_eq!(emb.records_with_drift, 1);
        assert_eq!(emb.added_count(), 1);
        assert_eq!(emb.entries[0].field, "surprise");
        assert_eq!(emb.entries[0].kind, etl_schema::DriftKind::Added);
        assert!(report.verify());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e9_drift_warn_accepts_and_reports() {
        // Warn: the drifted row LOADS, and the drift is recorded.
        // Warn never proposes a bump.
        let dir = tmpdir("e9-warn");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json_extra("c1", MISTRAL, 1024, "\"surprise\": true")],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        cfg.drift_overrides.insert(
            "embedding".to_string(),
            etl_schema::DriftMode::Warn,
        );
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1, "warn accepts the drifted row");
        assert_eq!(report.history.versions_opened, 1);
        assert!(report.drift_proposals.is_empty(), "warn never proposes");
        let emb = report
            .drift
            .contracts
            .get("embedding")
            .expect("embedding drift report recorded");
        assert_eq!(emb.mode, etl_schema::DriftMode::Warn);
        assert_eq!(emb.added_count(), 1);
        assert_eq!(emb.entries[0].field, "surprise");
        assert!(report.verify());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e9_drift_absorb_accepts_reports_and_proposes_without_auto_bump() {
        // Absorb: the drifted row LOADS, the drift is recorded, and a
        // bump proposal is WRITTEN — while the shipped contract stays
        // exactly v1.1.0 (no auto-bump, anywhere).
        let dir = tmpdir("e9-absorb");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(
            &path,
            &[row_json_extra("c1", MISTRAL, 1024, "\"surprise\": true")],
        );
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        cfg.drift_overrides.insert(
            "embedding".to_string(),
            etl_schema::DriftMode::Absorb,
        );
        let report = load_embeddings(&cfg, &mut conn).unwrap();
        assert_eq!(report.stats.inserted, 1, "absorb accepts the drifted row");
        let emb = report
            .drift
            .contracts
            .get("embedding")
            .expect("embedding drift report recorded");
        assert_eq!(emb.mode, etl_schema::DriftMode::Absorb);
        assert_eq!(emb.added_count(), 1);
        // The proposal artifact exists, names the MINOR bump (added
        // field only), and proposes the observed field with its
        // inferred type (boolean — the value was `true`).
        assert_eq!(report.drift_proposals.len(), 1);
        let proposal_path = &report.drift_proposals[0];
        assert!(proposal_path.is_file(), "proposal written: {proposal_path:?}");
        assert_eq!(
            proposal_path.file_name().unwrap().to_string_lossy(),
            "embedding-1.1.0-to-1.2.0.proposal.json"
        );
        let proposal: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(proposal_path).unwrap(),
        )
        .unwrap();
        assert_eq!(proposal["contract"], "embedding");
        assert_eq!(proposal["from_version"], "1.1.0");
        assert_eq!(proposal["proposed_version"], "1.2.0");
        assert_eq!(proposal["bump"], "minor");
        assert_eq!(proposal["added_fields"][0]["path"], "surprise");
        assert_eq!(proposal["added_fields"][0]["logical_type"], "boolean");
        assert!(proposal["note"]
            .as_str()
            .unwrap_or("")
            .contains("PROPOSAL ONLY"));
        assert!(!proposal["generated_by_run"]
            .as_str()
            .unwrap_or("")
            .is_empty());
        assert!(report.verify());
        // NO AUTO-BUMP: the shipped contract is still v1.1.0 + freeze,
        // and the YAML on disk has no `surprise` field.
        let shipped = etl_schema::embedding_contract().expect("shipped contract");
        assert_eq!(shipped.version, "1.1.0");
        assert_eq!(shipped.drift_mode, etl_schema::DriftMode::Freeze);
        assert!(!shipped
            .schema
            .optional
            .iter()
            .any(|f| f.name == "surprise"));
        let yaml_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../etl-schema/contracts/embedding-v1.yaml");
        let yaml = std::fs::read_to_string(&yaml_path).expect("shipped YAML readable");
        assert!(yaml.contains("version: 1.1.0"), "YAML version unchanged");
        assert!(!yaml.contains("surprise"), "YAML has no auto-bumped field");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn e9_drift_unknown_override_contract_fails_closed() {
        let dir = tmpdir("e9-unknown");
        let db = dir.join("db.sqlite");
        let mut conn = setup_db(&db);
        insert_chunk(&conn, "c1", "hello");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &[row_json("c1", Some(MISTRAL), 1024, 1.0)]);
        let mut cfg = base_cfg(&db, MISTRAL);
        cfg.input_files = vec![path];
        cfg.drift_overrides
            .insert("nope".to_string(), etl_schema::DriftMode::Warn);
        let err = load_embeddings(&cfg, &mut conn).unwrap_err();
        assert!(matches!(err, LoadError::Config(_)), "{err:?}");
        assert!(err.to_string().contains("unknown drift-mode override"), "{err}");
        // Nothing loaded: the failure is before any row is read.
        assert_eq!(embeddings_count(&conn), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
