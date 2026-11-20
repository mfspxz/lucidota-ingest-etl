//! Load audits (FB7-U3 mixed-load audit + FB8-U3 dedup audit).
//!
//! Two audits run after every load (before the receipt):
//!   - [`audit_mixed_load`] (FB7-U3, manifest loads only): per shard file,
//!     the manifest's expected model split vs the DB's actual split
//!     (GROUP BY model, config, restricted to the shard's chunk set), plus
//!     shape checks (dims == 2048, length(vector) == 8192) on every row.
//!     A third model in a shard's chunk set is corruption (Rejected).
//!   - [`audit_dedup`] (FB8-U3, every load): per plan step, GROUP BY
//!     chunk_id, model HAVING COUNT(*) > 1 over the loaded chunk set —
//!     duplicate (chunk_id, model) rows (same model, different config) fail
//!     the audit. Same-step DIFFERENT models coexist legitimately.
//!
//! RECONCILIATION vs the factory units:
//!   - FB7-U3's manifest shapes (i64, version String) are DROPPED; the audit
//!     uses the canonical manifest (`manifest.rs`, u64/u32).
//!   - FB7-U3's `read_chunk_ids` read the WHOLE file into memory — FIX:
//!     streaming BufReader. Its IN (...) queries were unchunked — FIX:
//!     chunked (500/batch) parameterized queries (SQLite's variable limit
//!     vs 92K ids).
//!   - FB7-U3's shape check queried `SELECT dims, ...` — the real column is
//!     `dimensions` (the query would have errored "no such column"). FIXED.
//!   - FB7-U3's `classify_line` duplicates `resolve_row_model` — DROPPED
//!     (one canonical implementation in `manifest.rs`).
//!   - FB7-U3's `matches` is `expected == actual`, but rejected rows make
//!     actual < expected legitimately. The loader fills
//!     `rejected_per_model` (NEW field) + `rejected_model` (total count) +
//!     `rejected_rows` (chunk_ids, capped at 100 — the rejected FILE is the
//!     full record) and recomputes matches as
//!     expected == actual + rejected_per_model per model
//!     ([`MixedLoadAuditData::recompute_matches`]).
//!   - FB8-U3's PLAN_STEPS was incomplete (3 steps, missing Gemini/Mistral +
//!     4 CF models) and used wrong strings ("cohere/embed-english-v3.0",
//!     "baai/bge-large-en-v1.5"). FIX: plan steps derived from the canonical
//!     provider table ([`plan_steps`]).
//!   - FB8-U3's DedupReport (BTreeMap<String,u64> string keys) is DROPPED
//!     for U1's canonical DedupReport; its ModelFileVerdict (3 variants, no
//!     paths) is DROPPED for U2's.
//!   - FB8-U3's `build_in_list` interpolated ids into SQL strings — FIX:
//!     chunked parameterized queries. Its `duplicates.contains` O(n²) scan —
//!     FIX: BTreeSet.
//!   - FB8-U3's DedupAuditReport had a SELF-HASH bug (report_sha256 written
//!     as "" then set in memory only — the file and the returned value
//!     disagreed). FIX: the field is DROPPED; `write_dedup_report` returns
//!     the sha and the CALLER records it in the FinalReport/receipt.
//!   - FB8-U3's `assert_per_model_matches` was called with the audit's OWN
//!     counts (tautological). The loader calls it with the RECONCILED counts
//!     (snapshot + inserted - replaced); see `load.rs`.
//!
//! Least privilege (CHIMNEY 10/10 D7): the audits run through the
//! narrow [`AuditDb`] trait (`crate::db`) — embedding rows, shapes,
//! and duplicate detection over a chunk set — never a raw `Connection`.
//! The main flow shares its live connection via the borrowed adapter;
//! the organelles open their own via [`SqliteLoadDb::open`]. The SQL
//! lives in `db.rs`, verbatim what this module ran before D7.

use crate::config::{provider_table, LoadError};
use crate::db::{AuditDb, SqliteLoadDb};
use crate::dedup::DedupReport;
use crate::manifest::BoundaryManifest;
use crate::provenance::ModelFileVerdict;
use etl_bounded_io::{read_file_capped, DEFAULT_MAX_PROVIDER_BYTES};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

/// The authoritative audit SQL (corrected GROUP BY chunk_id, model).
pub const AUDIT_SQL_TEMPLATE: &str = "SELECT chunk_id, model, COUNT(*) AS c FROM embeddings WHERE chunk_id IN (<loaded chunk_id set>) AND model IN (<models of ONE plan step>) GROUP BY chunk_id, model HAVING c > 1;";

/// Per-model/config count SQL.
pub const PER_MODEL_SQL_TEMPLATE: &str = "SELECT model, config, COUNT(*) FROM embeddings WHERE chunk_id IN (<loaded set>) GROUP BY model, config";

/// Plan steps derived from the canonical provider table: each step is the
/// list of model strings in that step, in plan order (NVIDIA, Gemini,
/// Mistral, Cohere, Cloudflare).
pub fn plan_steps() -> Vec<Vec<String>> {
    let table = provider_table();
    let mut steps: Vec<Vec<String>> = vec![Vec::new(); 5];
    for e in table {
        let idx = match e.provider.as_str() {
            "nvidia" => 0,
            "gemini" => 1,
            "mistral" => 2,
            "cohere" => 3,
            "cloudflare" => 4,
            _ => continue,
        };
        steps[idx].push(e.model);
    }
    steps.retain(|s| !s.is_empty());
    steps
}

// ---------------------------------------------------------------------------
// FB7-U3 mixed-load audit
// ---------------------------------------------------------------------------

/// Per-shard mixed-load audit data (FB7-U3 shape + `rejected_per_model`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixedLoadAuditData {
    pub file: String,
    pub expected: HashMap<String, i64>,
    pub actual: HashMap<String, i64>,
    pub matches: bool,
    pub rejected_model: i64,
    pub rejected_rows: Vec<String>,
    /// Rejected rows per model (filled by the loader integration).
    #[serde(default)]
    pub rejected_per_model: HashMap<String, i64>,
}

impl MixedLoadAuditData {
    /// Recompute `matches` accounting for legitimately rejected rows:
    /// expected == actual + rejected_per_model, per model (zero-seeded).
    pub fn recompute_matches(&mut self) {
        let mut models: BTreeSet<String> = BTreeSet::new();
        for m in self.expected.keys() {
            models.insert(m.clone());
        }
        for m in self.actual.keys() {
            models.insert(m.clone());
        }
        for m in self.rejected_per_model.keys() {
            models.insert(m.clone());
        }
        self.matches = models.iter().all(|m| {
            let e = self.expected.get(m).copied().unwrap_or(0);
            let a = self.actual.get(m).copied().unwrap_or(0);
            let r = self.rejected_per_model.get(m).copied().unwrap_or(0);
            e == a + r
        });
    }
}

/// Post-load audit: for each shard input file, map chunk_id -> shard, then
/// query embeddings grouped by (model, config) restricted to that shard's
/// chunk set, and compare against the manifest's expected split.
/// Runs through the narrow [`AuditDb`] trait — no raw DB session.
///
/// COUNTING RULE (WO-FB9, fixed 2026-11-19): both sides count DISTINCT
/// chunk_ids per model. The file may repeat a chunk_id (intra-file dupes)
/// and the DB holds one row per (chunk, model, config), so line spans can
/// never match DB rows when dupes exist; and the chunked IN queries would
/// double-count a repeated id straddling a 500-line boundary. `expected`
/// is therefore built from distinct chunk_ids per manifest range, and the
/// DB queries run over the deduped id set.
pub fn audit_mixed_load(
    db: &dyn AuditDb,
    shard_input_files: &[PathBuf],
    manifest: &BoundaryManifest,
) -> Result<Vec<MixedLoadAuditData>, LoadError> {
    let mut out = Vec::new();

    for shard_path in shard_input_files {
        let basename = shard_path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| LoadError::Manifest("shard path has no basename".into()))?
            .to_string();

        // Load (line_no, chunk_id) pairs for this shard from its input
        // jsonl (streaming). Line numbers are PHYSICAL (0-based, every
        // line counted including empties) so they align with the
        // manifest's ranges.
        let lined_ids = read_chunk_ids(shard_path)?;
        // DISTINCT chunk_ids (sorted+deduped) for the DB queries: the
        // file may repeat a chunk_id (intra-file dupes — out1's .tmp
        // has 96), and a repeated id straddling a 500-line chunk
        // boundary would otherwise be counted TWICE by the chunked IN
        // queries (measured: +34 on out1). The DB holds one row per
        // (chunk, model, config); the audit counts rows, so its input
        // must be a set.
        let mut distinct: Vec<String> =
            lined_ids.iter().map(|(_, id)| id.clone()).collect();
        distinct.sort();
        distinct.dedup();

        // Expected split from manifest ranges for this file — DISTINCT
        // chunk_ids per model, NOT line spans: a duplicated chunk_id
        // occupies two lines but loads ONE row, so span counts can
        // never match the DB when intra-file dupes exist (measured:
        // out1 .tmp expects 13,552 model-3 lines but only 13,456
        // distinct model-3 chunks load).
        let fb = manifest.files.get(&basename).ok_or_else(|| {
            LoadError::Manifest(format!("manifest missing file {}", basename))
        })?;

        let mut expected: HashMap<String, i64> = HashMap::new();
        // AUDIT ZERO-COUNT RULE: seed both models at 0.
        expected.insert("nvidia/nemotron-3.5-embed-1b".to_string(), 0);
        expected.insert("nvidia/nemotron-3-embed-1b".to_string(), 0);
        {
            let mut sets: HashMap<String, BTreeSet<String>> = HashMap::new();
            for (line_no, cid) in &lined_ids {
                let model = fb
                    .model_for_line(*line_no)
                    .map(|r| r.model.clone())
                    .ok_or_else(|| {
                        LoadError::Manifest(format!(
                            "line {} outside manifest ranges in {}",
                            line_no, basename
                        ))
                    })?;
                sets.entry(model).or_default().insert(cid.clone());
            }
            for (m, s) in sets {
                *expected.entry(m).or_insert(0) += s.len() as i64;
            }
        }

        // Actual split from DB, restricted to this shard's chunk set.
        let mut actual: HashMap<String, i64> = HashMap::new();
        actual.insert("nvidia/nemotron-3.5-embed-1b".to_string(), 0);
        actual.insert("nvidia/nemotron-3-embed-1b".to_string(), 0);

        if !distinct.is_empty() {
            let rows = db.embedding_rows_for_chunks(&distinct)?;
            // Aggregate per model here (the chunked queries return raw rows).
            let mut counts: HashMap<String, i64> = HashMap::new();
            for (_cid, model, _config) in &rows {
                if model != "nvidia/nemotron-3.5-embed-1b"
                    && model != "nvidia/nemotron-3-embed-1b"
                {
                    return Err(LoadError::Audit(format!(
                        "corruption: unexpected model {} in shard {}",
                        model, basename
                    )));
                }
                *counts.entry(model.clone()).or_insert(0) += 1;
            }
            for (m, c) in counts {
                *actual.entry(m).or_insert(0) += c;
            }

            // Shape checks: dimensions == 2048 and length(vector) == 8192 on
            // every row (chunked inside the adapter). The column is
            // `dimensions`, not `dims`.
            for (dims, vlen) in db.embedding_shapes_for_chunks(&distinct)? {
                if dims != 2048 {
                    return Err(LoadError::Audit(format!(
                        "shape: dimensions {} != 2048 in shard {}",
                        dims, basename
                    )));
                }
                if vlen != 8192 {
                    return Err(LoadError::Audit(format!(
                        "shape: length(vector) {} != 8192 in shard {}",
                        vlen, basename
                    )));
                }
            }
        }

        let matches = expected == actual;

        out.push(MixedLoadAuditData {
            file: basename,
            expected,
            actual,
            matches,
            rejected_model: 0,
            rejected_rows: Vec::new(),
            rejected_per_model: HashMap::new(),
        });
    }

    Ok(out)
}

/// Stream (physical line number, chunk_id) pairs from an embedding
/// input file (one `{"chunk_id"}` per row). Reads through the row
/// source (D6), so `.arrow` / `.arrows` shard inputs work here too —
/// the mixed audit runs on manifest loads, and a hand-written
/// manifest may name an Arrow file. Rows are capped at the default
/// bounded-read limit (C2): the audit has no config, so the constant
/// applies. Line numbers are 0-based PHYSICAL lines — every line
/// counts, including empty ones (the row source counts them) — so
/// callers can align chunk_ids with manifest ranges. The list is NOT
/// deduped: callers that count rows must dedupe first (see
/// `audit_mixed_load`). An unparseable row is a manifest error (as
/// before: the audit is not the place that grades rows — the load
/// loop counts `bad_dims`).
fn read_chunk_ids(path: &Path) -> Result<Vec<(u64, String)>, LoadError> {
    let mut ids = Vec::new();
    for row in crate::arrow_rows::embedding_rows(path, DEFAULT_MAX_PROVIDER_BYTES)? {
        let row = row?;
        let v: serde_json::Value = row.value.ok_or_else(|| {
            LoadError::Manifest(format!(
                "bad row {} in {}: unparseable embedding row",
                row.line_no,
                path.display()
            ))
        })?;
        if let Some(id) = v.get("chunk_id").and_then(|x| x.as_str()) {
            ids.push((row.line_no, id.to_string()));
        }
    }
    Ok(ids)
}

// ---------------------------------------------------------------------------
// FB8-U3 dedup audit
// ---------------------------------------------------------------------------

/// Dedup audit result (FB8-U3 shape).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditResult {
    pub duplicate_chunk_ids: Vec<String>,
    pub per_model_counts: HashMap<String, u64>,
    pub total_rows: u64,
    pub passes: bool,
}

/// Run the dedup audit. Uses the corrected SQL: GROUP BY chunk_id, model
/// (per plan step). Duplicate = the same (chunk_id, model) twice (same model,
/// different config — the PK allows it; the loader must never create it).
/// Runs through the narrow [`AuditDb`] trait — no raw DB session.
pub fn audit_dedup(
    db: &dyn AuditDb,
    loaded_chunk_ids: &[String],
) -> Result<AuditResult, LoadError> {
    let mut duplicates: BTreeSet<String> = BTreeSet::new();

    for step in plan_steps() {
        if loaded_chunk_ids.is_empty() {
            break;
        }
        // Chunked inside the adapter (a duplicate's rows share a
        // chunk_id, so chunking by chunk_id never splits a pair).
        for cid in db.duplicate_chunk_ids(loaded_chunk_ids, &step)? {
            duplicates.insert(cid);
        }
    }
    let mut duplicate_chunk_ids: Vec<String> = duplicates.into_iter().collect();
    duplicate_chunk_ids.sort();

    // Per-model counts (model, config) grouped, over the loaded set.
    let mut per_model_counts: HashMap<String, u64> = HashMap::new();
    let mut total_rows: u64 = 0;
    if !loaded_chunk_ids.is_empty() {
        let rows = db.embedding_rows_for_chunks(loaded_chunk_ids)?;
        for (_cid, model, config) in &rows {
            let key = format!("{}|{}", model, config);
            *per_model_counts.entry(key).or_insert(0) += 1;
            total_rows += 1;
        }
    }

    let passes = duplicate_chunk_ids.is_empty();
    Ok(AuditResult {
        duplicate_chunk_ids,
        per_model_counts,
        total_rows,
        passes,
    })
}

/// Assert that the report's per-model counts equal the DB's GROUP BY counts
/// over the loaded set. The caller passes RECONCILED counts (snapshot +
/// inserted - replaced), NOT the audit's own counts (that would be
/// tautological). Runs through the narrow [`AuditDb`] trait.
pub fn assert_per_model_matches(
    db: &dyn AuditDb,
    loaded_chunk_ids: &[String],
    report_counts: &HashMap<String, u64>,
) -> Result<(), LoadError> {
    let audit = audit_dedup(db, loaded_chunk_ids)?;
    if audit.per_model_counts != *report_counts {
        return Err(LoadError::Audit(format!(
            "per-model counts mismatch: db={:?} report={:?}",
            audit.per_model_counts, report_counts
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dedup audit report (FB8-U3, self-hash fixed)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadedFileEntry {
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFileVerdictEntry {
    pub path: String,
    pub verdict: ModelFileVerdict,
    pub file_model: Option<String>,
}

/// The dedup audit report. NOTE: no `report_sha256` field — a report cannot
/// contain its own hash (FB8-U3's self-hash bug). `write_dedup_report`
/// returns the sha; the caller records it in the FinalReport/receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupAuditReport {
    pub work_order: String,
    pub loaded_files: Vec<LoadedFileEntry>,
    pub dedup: DedupReport,
    pub audit: AuditResult,
    pub model_file_verdicts: Vec<ModelFileVerdictEntry>,
    pub report_path: PathBuf,
    pub generated_at: String,
    pub input_hash: String,
}

#[derive(Debug, thiserror::Error)]
pub enum ReportError {
    #[error("io error: {0} Fix: check the report path's parent directory exists and is writable, then re-run")]
    Io(String),
    #[error("serialization error: {0} Fix: check the report file is valid JSON, or delete it and re-run to regenerate the report")]
    Serde(String),
}

impl ReportError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ReportError::Io(_) => "check the report path's parent directory exists and is writable, then re-run",
            ReportError::Serde(_) => "check the report file is valid JSON, or delete it and re-run to regenerate the report",
        })
    }
}

/// Write the dedup audit report; returns the sha256 of the written file.
pub fn write_dedup_report(report: &DedupAuditReport, path: &Path) -> Result<String, ReportError> {
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| ReportError::Serde(e.to_string()))?;
    // Scrubbed before write (CHIMNEY 10/10 C1): the report quotes file
    // paths and model strings from the inputs. The returned hash covers
    // the scrubbed bytes actually written, not the pre-scrub text.
    let json = etl_scrub::scrub(&json).into_owned();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| ReportError::Io(e.to_string()))?;
    }
    std::fs::write(path, json.as_bytes()).map_err(|e| ReportError::Io(e.to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(json.as_bytes());
    Ok(crate::config::sha256_hex(&hasher.finalize()))
}

pub fn read_dedup_report(path: &Path) -> Result<DedupAuditReport, ReportError> {
    // Bounded (C2): the report is a small JSON file; an oversized one
    // fails cleanly instead of OOMing.
    let bytes = read_file_capped(path, DEFAULT_MAX_PROVIDER_BYTES)
        .map_err(|e| ReportError::Io(e.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|e| ReportError::Serde(e.to_string()))
}

/// DedupAudit organelle (FB8-U3). ReadOnly. Input JSON: { "db_path": "...",
/// "loaded_chunk_ids": [...], "report_path": "...", "work_order": "...",
/// "input_hash": "...", "dedup": {...}, "model_file_verdicts": [...] }.
/// Returns the report + its sha (the sha is OUTSIDE the report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DedupAudit;

impl Organelle for DedupAudit {
    fn name(&self) -> &str {
        "dedup-audit"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "DedupAudit")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input = inputs
            .first()
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?;
        let text = input
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let req: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let db_path = req
            .get("db_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing db_path".into()))?;
        let report_path = req
            .get("report_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing report_path".into()))?;
        let work_order = req
            .get("work_order")
            .and_then(|v| v.as_str())
            .unwrap_or("WO-FB8")
            .to_string();
        let input_hash = req
            .get("input_hash")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let generated_at = req
            .get("generated_at")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let loaded_chunk_ids: Vec<String> = req
            .get("loaded_chunk_ids")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let dedup: DedupReport = req
            .get("dedup")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad dedup: {e}")))?
            .unwrap_or_default();
        let loaded_files: Vec<LoadedFileEntry> = req
            .get("loaded_files")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad loaded_files: {e}")))?
            .unwrap_or_default();
        let model_file_verdicts: Vec<ModelFileVerdictEntry> = req
            .get("model_file_verdicts")
            .cloned()
            .map(serde_json::from_value)
            .transpose()
            .map_err(|e| {
                OrganelleError::ExecutionFailed(format!("bad model_file_verdicts: {e}"))
            })?
            .unwrap_or_default();

        let db = SqliteLoadDb::open(Path::new(db_path))
            .map_err(|e| OrganelleError::ExecutionFailed(format!("open db: {e}")))?;
        let audit = audit_dedup(&db, &loaded_chunk_ids)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("audit: {e}")))?;

        let report = DedupAuditReport {
            work_order,
            loaded_files,
            dedup,
            audit,
            model_file_verdicts,
            report_path: PathBuf::from(report_path),
            generated_at,
            input_hash,
        };
        let sha = write_dedup_report(&report, &report.report_path)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("write report: {e}")))?;
        let out = serde_json::json!({ "report": report, "report_sha256": sha });
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "DedupAudit"),
            out,
        )])
    }
}

/// MixedLoadAudit organelle (FB7-U3). ReadOnly. Input JSON: {
/// "db_path": "...", "shard_input_files": [...], "manifest_path": "..." }.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixedLoadAudit;

impl Organelle for MixedLoadAudit {
    fn name(&self) -> &str {
        "mixed-load-audit"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "MixedLoadAudit")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input = inputs
            .first()
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?;
        let text = input
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let req: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let db_path = req
            .get("db_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing db_path".into()))?;
        let manifest_path = req
            .get("manifest_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing manifest_path".into()))?;
        let shard_files: Vec<PathBuf> = req
            .get("shard_input_files")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(PathBuf::from))
                    .collect()
            })
            .unwrap_or_default();
        let manifest =
            BoundaryManifest::load(Path::new(manifest_path), DEFAULT_MAX_PROVIDER_BYTES)
                .map_err(|e| OrganelleError::ExecutionFailed(format!("manifest: {e}")))?;
        let db = SqliteLoadDb::open(Path::new(db_path))
            .map_err(|e| OrganelleError::ExecutionFailed(format!("open db: {e}")))?;
        let data = audit_mixed_load(&db, &shard_files, &manifest)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("audit: {e}")))?;
        let out = serde_json::to_value(&data)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "MixedLoadAudit"),
            out,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_db_path(test_name: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let mut p = std::env::temp_dir();
        p.push(format!("dedup_audit_{}_{}_{}.db", test_name, pid, n));
        let _ = std::fs::remove_file(&p);
        p
    }

    fn setup_schema(conn: &Connection) {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS embeddings (
                chunk_id TEXT NOT NULL,
                model TEXT NOT NULL,
                config TEXT NOT NULL,
                dimensions INTEGER,
                vector BLOB,
                PRIMARY KEY (chunk_id, model, config)
            );
            CREATE INDEX IF NOT EXISTS idx_embeddings_chunk ON embeddings(chunk_id);",
        )
        .unwrap();
    }

    fn insert(conn: &Connection, chunk_id: &str, model: &str, config: &str) {
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, config, dimensions, vector) VALUES (?1, ?2, ?3, 2048, X'00')",
            rusqlite::params![chunk_id, model, config],
        )
        .unwrap();
    }

    #[test]
    fn plan_steps_cover_all_ten_models() {
        let steps = plan_steps();
        assert_eq!(steps.len(), 5);
        assert_eq!(steps[0].len(), 2); // NVIDIA: 3.5 + 3
        assert_eq!(steps[1], vec!["gemini-embedding-001"]);
        assert_eq!(steps[2], vec!["mistral-embed"]);
        assert_eq!(steps[3], vec!["embed-english-v3.0"]);
        assert_eq!(steps[4].len(), 5); // CF: 5 models
    }

    #[test]
    fn audit_passes_on_clean_fixture() {
        let path = unique_db_path("clean");
        let conn = Connection::open(&path).unwrap();
        setup_schema(&conn);
        let mut ids = Vec::new();
        for i in 0..10 {
            let cid = format!("chunk-{}", i);
            ids.push(cid.clone());
            insert(&conn, &cid, "nvidia/nemotron-3.5-embed-1b", "cfg");
            insert(&conn, &cid, "embed-english-v3.0", "cfg");
        }
        let db = SqliteLoadDb::borrowed(&conn);
        let res = audit_dedup(&db, &ids).unwrap();
        assert!(res.passes, "expected pass, got {:?}", res.duplicate_chunk_ids);
        assert!(res.duplicate_chunk_ids.is_empty());
        assert_eq!(res.total_rows, 20);
        drop(conn);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn audit_fails_duplicate_model_different_config() {
        let path = unique_db_path("dup_model");
        let conn = Connection::open(&path).unwrap();
        setup_schema(&conn);
        let cid = "chunk-dup".to_string();
        // Same (chunk, model), DIFFERENT config — the PK allows it; the
        // audit must flag it.
        insert(&conn, &cid, "embed-english-v3.0", "cfgA");
        insert(&conn, &cid, "embed-english-v3.0", "cfgB");
        let db = SqliteLoadDb::borrowed(&conn);
        let res = audit_dedup(&db, &[cid.clone()]).unwrap();
        assert!(!res.passes);
        assert_eq!(res.duplicate_chunk_ids, vec![cid]);
        drop(conn);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn audit_passes_different_models_same_step() {
        let path = unique_db_path("diff_models");
        let conn = Connection::open(&path).unwrap();
        setup_schema(&conn);
        let cid = "chunk-coexist".to_string();
        insert(&conn, &cid, "nvidia/nemotron-3.5-embed-1b", "cfg");
        insert(&conn, &cid, "nvidia/nemotron-3-embed-1b", "cfg");
        let db = SqliteLoadDb::borrowed(&conn);
        let res = audit_dedup(&db, &[cid]).unwrap();
        assert!(res.passes, "same-step different models must pass");
        assert!(res.duplicate_chunk_ids.is_empty());
        drop(conn);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn report_round_trip_and_sha_returned() {
        let path = unique_db_path("roundtrip");
        let conn = Connection::open(&path).unwrap();
        setup_schema(&conn);
        let cid = "chunk-rt".to_string();
        insert(&conn, &cid, "embed-english-v3.0", "cfg");
        let db = SqliteLoadDb::borrowed(&conn);
        let audit = audit_dedup(&db, &[cid]).unwrap();

        let mut dedup = DedupReport::default();
        dedup
            .dropped
            .insert(("a".to_string(), "b".to_string()), 3);

        let report = DedupAuditReport {
            work_order: "WO-FB8".to_string(),
            loaded_files: vec![LoadedFileEntry {
                path: "f.jsonl".to_string(),
                sha256: "abc".to_string(),
            }],
            dedup: dedup.clone(),
            audit,
            model_file_verdicts: vec![],
            report_path: PathBuf::from("/tmp/x.json"),
            generated_at: "2026-01-01T00:00:00Z".to_string(),
            input_hash: "deadbeef".to_string(),
        };

        let out_path = unique_db_path("report_out").with_extension("json");
        let sha = write_dedup_report(&report, &out_path).unwrap();
        assert_eq!(sha.len(), 64);
        // The sha is the hash of the FILE bytes (verifiable externally).
        let file_bytes = std::fs::read(&out_path).unwrap();
        let mut hasher = Sha256::new();
        hasher.update(&file_bytes);
        assert_eq!(sha, crate::config::sha256_hex(&hasher.finalize()));
        let read_back = read_dedup_report(&out_path).unwrap();
        assert_eq!(read_back.dedup, dedup);
        assert_eq!(read_back.audit, report.audit);
        drop(conn);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn recompute_matches_accounts_for_rejections() {
        let mut d = MixedLoadAuditData {
            file: "s0".to_string(),
            expected: [
                ("nvidia/nemotron-3.5-embed-1b".to_string(), 2),
                ("nvidia/nemotron-3-embed-1b".to_string(), 3),
            ]
            .into_iter()
            .collect(),
            actual: [
                ("nvidia/nemotron-3.5-embed-1b".to_string(), 2),
                ("nvidia/nemotron-3-embed-1b".to_string(), 2),
            ]
            .into_iter()
            .collect(),
            matches: false,
            rejected_model: 1,
            rejected_rows: vec!["c4".to_string()],
            rejected_per_model: [("nvidia/nemotron-3-embed-1b".to_string(), 1)]
                .into_iter()
                .collect(),
        };
        d.recompute_matches();
        assert!(d.matches);
    }

    /// In-memory AuditDb (D7): the audit runs against this fake with
    /// no SQLite at all — proof the worker performs its operations
    /// through the narrow API, not a raw session.
    struct FakeAuditDb {
        rows: Vec<(String, String, String)>,
        duplicates: Vec<String>,
    }

    impl AuditDb for FakeAuditDb {
        fn embedding_rows_for_chunks(
            &self,
            chunk_ids: &[String],
        ) -> Result<Vec<(String, String, String)>, LoadError> {
            Ok(self
                .rows
                .iter()
                .filter(|(c, _, _)| chunk_ids.contains(c))
                .cloned()
                .collect())
        }

        fn embedding_shapes_for_chunks(
            &self,
            _chunk_ids: &[String],
        ) -> Result<Vec<(i64, i64)>, LoadError> {
            Ok(vec![])
        }

        fn duplicate_chunk_ids(
            &self,
            chunk_ids: &[String],
            _models: &[String],
        ) -> Result<Vec<String>, LoadError> {
            Ok(self
                .duplicates
                .iter()
                .filter(|c| chunk_ids.contains(c))
                .cloned()
                .collect())
        }
    }

    #[test]
    fn audit_runs_through_the_narrow_api_without_sqlite() {
        let db = FakeAuditDb {
            rows: vec![
                ("c1".to_string(), "mistral-embed".to_string(), "cfg".to_string()),
                ("c1".to_string(), "mistral-embed".to_string(), "other".to_string()),
                ("c2".to_string(), "mistral-embed".to_string(), "cfg".to_string()),
            ],
            duplicates: vec!["c1".to_string()],
        };
        let ids = vec!["c1".to_string(), "c2".to_string()];
        let res = audit_dedup(&db, &ids).unwrap();
        assert!(!res.passes);
        assert_eq!(res.duplicate_chunk_ids, vec!["c1".to_string()]);
        assert_eq!(res.total_rows, 3);
        assert_eq!(res.per_model_counts["mistral-embed|cfg"], 2);
        assert_eq!(res.per_model_counts["mistral-embed|other"], 1);
        // And the reconciled-counts assert runs through the trait too.
        let mut reconciled = HashMap::new();
        reconciled.insert("mistral-embed|cfg".to_string(), 2);
        reconciled.insert("mistral-embed|other".to_string(), 1);
        assert_per_model_matches(&db, &ids, &reconciled).unwrap();
        reconciled.insert("mistral-embed|cfg".to_string(), 1);
        assert!(assert_per_model_matches(&db, &ids, &reconciled).is_err());
    }
    #[test]
    fn mixed_load_audit_passes_with_intra_file_dupes() {
        // WO-FB9 live-proof finding (out1 .tmp, 96 dupes): the audit
        // failed on a file with intra-file dupes — two defects: (1)
        // `expected` counted LINE spans while `actual` counts DISTINCT
        // chunk rows; (2) a repeated chunk_id straddling a 500-line
        // IN-chunk boundary was counted twice. Fixture: 502 lines,
        // N=2 (lines 0-1 are 3.5, the rest 3), chunk c2 repeated at
        // line 2 and line 501 (straddles the 500 boundary).
        let dir = std::env::temp_dir().join(format!(
            "mixed_audit_dupes_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let shard = dir.join("embed6_out9.jsonl.tmp");
        let mut lines = Vec::new();
        for i in 0..502 {
            let (cid, model) = if i < 2 {
                (format!("c{i}"), "nvidia/nemotron-3.5-embed-1b")
            } else if i == 501 {
                ("c2".to_string(), "nvidia/nemotron-3-embed-1b")
            } else {
                (format!("c{i}"), "nvidia/nemotron-3-embed-1b")
            };
            lines.push(format!(
                "{{\"chunk_id\":\"{cid}\",\"embedding\":[0.0],\"model\":\"{model}\"}}"
            ));
        }
        std::fs::write(&shard, lines.join("\n")).unwrap();
        let (manifest, _) = crate::manifest::derive_boundary_manifest(
            &[(shard.clone(), 2)],
            &[],
            None,
            DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap();
        let db_path = unique_db_path("mixed_dupes");
        let conn = Connection::open(&db_path).unwrap();
        setup_schema(&conn);
        let blob = vec![0u8; 8192];
        for i in 0..2 {
            conn.execute(
                "INSERT INTO embeddings (chunk_id, model, config, dimensions, vector) VALUES (?1, ?2, ?3, 2048, ?4)",
                rusqlite::params![format!("c{i}"), "nvidia/nemotron-3.5-embed-1b", "nemotron-3.5-embed-1b/passage/float32", blob],
            )
            .unwrap();
        }
        for i in 2..501 {
            conn.execute(
                "INSERT INTO embeddings (chunk_id, model, config, dimensions, vector) VALUES (?1, ?2, ?3, 2048, ?4)",
                rusqlite::params![format!("c{i}"), "nvidia/nemotron-3-embed-1b", "nemotron-3-embed-1b/passage/float32", blob],
            )
            .unwrap();
        }
        let db = SqliteLoadDb::borrowed(&conn);
        let data = audit_mixed_load(&db, &[shard], &manifest).unwrap();
        assert_eq!(data.len(), 1);
        assert!(
            data[0].matches,
            "expected {:?} == actual {:?}",
            data[0].expected, data[0].actual
        );
        assert_eq!(data[0].expected["nvidia/nemotron-3.5-embed-1b"], 2);
        assert_eq!(data[0].expected["nvidia/nemotron-3-embed-1b"], 499);
        assert_eq!(data[0].actual, data[0].expected);
        drop(conn);
        let _ = std::fs::remove_file(&db_path);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_report_errors() -> Vec<ReportError> {
        vec![
            ReportError::Io("io boom".to_string()),
            ReportError::Serde("serde boom".to_string()),
        ]
    }

    #[test]
    fn report_error_suggestion_present() {
        for e in all_report_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn report_error_display_has_fix() {
        for e in all_report_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }    }
}
