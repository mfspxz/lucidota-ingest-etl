//! Model provenance pre-flight + model-file tolerance (FB7-U4 + FB8-U2/U4).
//!
//! The forward rule: before loading ANY .out/.tmp file, the loader determines
//! the file's model provenance:
//!   (i) if the manifest covers the file, provenance is PerFileManifest and
//!       the manifest's ranges govern under FB7-U1's agreement rule;
//!   (ii) else if a configured model was passed (--model), provenance is
//!       ConfiguredModel (the Python-compatible single-model path; rows
//!       carrying a model field must AGREE with it or be rejected);
//!   (iii) else the loader samples the file's rows (FIRST, MIDDLE, LAST — the
//!       3-point pre-flight) and: (iii-a) if ANY sampled row carries a per-row
//!       "model" field, provenance is RowField (MIXED mode, recorded as an
//!       explicit WEAKENING — no manifest cross-check); (iii-b) if NO sampled
//!       row has a model field, the loader REJECTS THE WHOLE FILE before
//!       loading a single row.
//!
//! The 3-point sample is a PRE-FLIGHT only — it does not replace per-row
//! reading during the load (every row's model is still read and validated
//! during the load; a file whose first/middle/last rows carry a model but
//! whose row 500 does not is caught at row 500 by the rejection rule).
//!
//! RECONCILIATION vs the factory units:
//!   - FB7-U4's check returned PerFileManifest if a manifest path was given,
//!     WITHOUT verifying the manifest covers the file (bypassable). FB8-U4's
//!     check verified coverage but ERRORED on non-coverage — wrong for the
//!     map-shaped manifest (a mixed invocation legitimately has uncovered
//!     row-field files). Canonical semantics: PER-FILE coverage; uncovered
//!     files fall through to sampling.
//!   - FB7-U4's middle sample sought to file_size/2 and read ONE line (lands
//!     mid-line — the fragment never parses); its 1024-byte tail window holds
//!     ZERO complete lines for embedding files (lines are ~16-25KB). FB8-U4's
//!     sampler read the ENTIRE file into memory. The integrated sampler
//!     ([`sample_row_keys`]) is seek-based: first line; middle = seek to
//!     size/2, discard to the next newline, read the next full line; last =
//!     seek to size-1MB, read to end, take the last complete line.
//!   - FB8-U4's `load_out_file` built a FileRejection on whole-file rejection
//!     and then DROPPED it (`let _rej`) — the record was lost. The integrated
//!     pre-flight returns the rejection record to the caller (see
//!     [`check_out_provenance_with_rejection`]); the loader records it in the
//!     FinalReport + receipt + ledger.
//!   - FB8-U4's FileRejection.ledger_seq was a u64 defaulting to 0 (a fake
//!     seq). It is Option<u64> here: None until the ledger entry is written.
//!   - FB8-U2's `validate_model_exists` listed "cohere-embed-english-v3.0"
//!     (WRONG string) and omitted nvidia/CF. It now validates against the
//!     canonical provider table. Its `Corruption` variant (multiple model
//!     files disagree) was never checked — [`check_model_files`] reads ALL
//!     candidates and errors on disagreement.
//!   - DECISION (recorded): a PresentMismatch verdict (sidecar model file
//!     disagrees with the rows) REJECTS the file — fail-closed; the operator
//!     resolves the inconsistency. The rows are primary for identity, but a
//!     disagreeing sidecar means the run's provenance is inconsistent.
//!
//! WO-FB9-U3 CORRECTION (recorded, never edited into history): the
//! WO's label for the gemini heads (the "stale ... partial" wording
//! in WO-FB9 §U3) is WRONG. The gemini supervisor owned shards 0/1/2 (ledger seq 14924): the gate
//! stopped NEW gemini output, it did not erase the 989 gemini rows
//! already written (794 + 98 + 97). The gemini heads of out0/out1
//! are legitimate first segments of mixed files, handled by the
//! multi-range manifest (manifest.rs) and the per-row dims rule
//! (per_row_dims.rs) — not stale data.
//!
//! WO-FB9-U4 UNSOUNDNESS (recorded): fb-embed's model.json
//! derivation is UNSOUND for mixed files — it derives dims from the
//! FIRST output line's embedding length (main.rs:620-624) and the
//! model from the CLI arg, so a mixed file's model.json names the
//! head model and the head dims for the WHOLE file. Evidence,
//! embed6_fb_out0.jsonl + model0.json: model `mistral-embed` +
//! dims `3072` — doubly wrong (mistral is 1024d; the file's bulk
//! IS mistral but its head is gemini @3072d). CHECK-20 (00:47 CST)
//! confirms: model0/model1 claim dims 3072 but spot-check is 1024d
//! except line 1. A model.json is NEVER a dims source (dims come
//! from the row's own vector length vs the provider table) and
//! NEVER a whole-file model source (the pre-flight determines
//! mixed-ness from a bounded distinct-model scan and records
//! `MixedFileNotApplicable` for mixed files, skipping the
//! cross-check entirely). DO NOT rewrite fb-embed for this; the
//! wiring above is the fix.

use crate::config::{lookup_provider_by_model, sha256_file};
use crate::manifest::BoundaryManifest;
use etl_bounded_io::{
    read_file_to_string_capped, read_line_capped, BoundedReadError, DEFAULT_MAX_PROVIDER_BYTES,
};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Provenance of the per-row model for an .out/.tmp file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutModelProvenance {
    /// A manifest covers this file; its ranges govern (agreement rule).
    PerFileManifest,
    /// A configured --model governs (single-model, Python-compatible path).
    ConfiguredModel,
    /// Every row carries a per-row "model" field (MIXED mode, no cross-check).
    RowField,
}

/// Errors from the provenance pre-flight check.
#[derive(Debug, thiserror::Error)]
pub enum ProvenanceError {
    #[error("no per-row model and no manifest for {file} — refusing to load Fix: add a per-row \"model\" field to the input rows, or pass --manifest <path> to a boundary manifest")]
    NoModelNoManifest { file: String },
    #[error("out file read failed for {file}: {source} Fix: check the out file exists and is readable, then re-run the loader")]
    OutRead {
        file: String,
        #[source]
        source: std::io::Error,
    },
    #[error("model file mismatch for {file}: sidecar says {file_model}, rows say {rows_model} — refusing to load Fix: fix the sidecar model file (embed6_fb_model<N>.json) to match the rows, or delete it and re-run")]
    ModelFileMismatch {
        file: String,
        file_model: String,
        rows_model: String,
    },
    #[error("model files disagree: {0} Fix: delete the disagreeing model files (embed6_fb_*_model<N>.json) and re-run the embed step to regenerate them")]
    ModelFileCorruption(String),
    #[error("io error: {0} Fix: check the file path exists and is readable, then re-run the loader")]
    Io(String),
    #[error("arrow interchange: {0}")]
    Arrow(#[from] etl_arrow::EtlArrowError),
    #[error("bounded read: {0}")]
    BoundedRead(#[from] BoundedReadError),
}

impl ProvenanceError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `BoundedRead` and `Arrow` delegate to the inner
    /// suggestion — their Display already carries the inner
    /// `Fix: ...`, so no second Fix line is appended here.
    /// All other variants append the same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ProvenanceError::NoModelNoManifest { .. } => "add a per-row \"model\" field to the input rows, or pass --manifest <path> to a boundary manifest",
            ProvenanceError::OutRead { .. } => "check the out file exists and is readable, then re-run the loader",
            ProvenanceError::ModelFileMismatch { .. } => "fix the sidecar model file (embed6_fb_model<N>.json) to match the rows, or delete it and re-run",
            ProvenanceError::ModelFileCorruption(_) => "delete the disagreeing model files (embed6_fb_*_model<N>.json) and re-run the embed step to regenerate them",
            ProvenanceError::Io(_) => "check the file path exists and is readable, then re-run the loader",
            ProvenanceError::Arrow(e) => return e.suggestion(),
            ProvenanceError::BoundedRead(e) => return e.suggestion(),
        })
    }
}

impl From<ProvenanceError> for crate::config::LoadError {
    fn from(e: ProvenanceError) -> Self {
        crate::config::LoadError::Provenance(e.to_string())
    }
}

/// A row rejected for model reasons. Never deduped.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectedModelRow {
    pub file: String,
    pub line: u64,
    pub reason: String,
    pub row_model: Option<String>,
    pub manifest_model: Option<String>,
}

/// A whole-file rejection under the forward rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileRejection {
    pub path: String,
    pub sha256: String,
    pub sampled_row_keys: Vec<Vec<String>>,
    /// None until the ledger entry for this rejection is written.
    pub ledger_seq: Option<u64>,
    pub reason: String,
}

/// Report emitted by the pre-flight + load (per file).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceReport {
    pub file: String,
    pub provenance: Option<OutModelProvenance>,
    pub weakening_note: Option<String>,
    pub rejected_model: Vec<RejectedModelRow>,
    pub file_rejections: Vec<FileRejection>,
    pub rows_loaded: u64,
    pub rows_rejected: u64,
    /// WO-FB9-U4: the sidecar model-file verdict for this file, if the
    /// pre-flight evaluated one. A mixed file records
    /// `MixedFileNotApplicable` here — "model file present but not
    /// applicable: file is mixed-model" — and the cross-check is
    /// skipped entirely for it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_file_verdict: Option<ModelFileVerdict>,
}

/// The forward rule, verbatim (FB8-U4), for module docs and receipts.
pub const FORWARD_RULE_VERBATIM: &str = "before loading ANY .out/.tmp file, the loader determines the file's model provenance: (i) if --manifest names a manifest covering the file, provenance is PerFileManifest and the manifest's ranges govern under WO-FB7 U1's agreement rule (row field + manifest must agree verbatim or the row is REJECTED; the dedup then applies on top of the agreed model — a row rejected for model disagreement is NEVER deduped, it is rejected); (ii) else, the loader samples the file's rows (FIRST, MIDDLE, LAST — the 3-point pre-flight) and: (ii-a) if the rows carry per-row \"model\" fields, provenance is RowField and the loader loads in MIXED mode (per-row model, WO-FB7 U1's logic, WITHOUT a manifest — the row field alone determines the model, the dedup applies per row, and the loader records \"provenance: row-field, no manifest cross-check\" in the report as an explicit WEAKENING, because the independent cross-check is absent AND the dedup's winner choice then rests on the row field alone); (ii-b) if the rows carry NO \"model\" field on ANY sampled row, the loader REJECTS THE WHOLE FILE before loading a single row (error \"no per-row model and no manifest for <file> — refusing to load\", exit nonzero, zero rows inserted, the rejection recorded in the report + receipt + ledger). The 3-point sample is a PRE-FLIGHT only — it does not replace per-row reading during the load (every row's model is still read and validated during the load; a file whose first/middle/last rows carry a model but whose row 500 does not is caught at row 500 by the WO-FB7 U1 rejection rule, not by the pre-flight — and that row is rejected, not deduped).";

/// Integration note (NOT verbatim — the reconciled semantics):
/// the manifest check is PER-FILE (a map-shaped manifest legitimately covers
/// only some inputs; uncovered files fall through to sampling), and a
/// configured --model is a third provenance source (ConfiguredModel) between
/// the manifest and the row sample: it is the Python-compatible single-model
/// path, and rows carrying a model field must agree with it.
pub const FORWARD_RULE_INTEGRATION_NOTE: &str = "integration: manifest coverage is checked per file (uncovered files fall through to sampling — the manifest is a map); a configured --model is a third provenance source (ConfiguredModel) between the manifest and the row sample, and rows carrying a model field must agree with it or be rejected.";

 /// The dedup + forward-rule interaction note, verbatim (FB8-U4).
pub const DEDUP_INTERACTION_NOTE: &str = "the dedup report's per-pair counts are computed ONLY over rows that passed the provenance + agreement checks; a row rejected for model reasons never appears in dropped/replaced/skipped (it appears in rejected_model).";

/// The WO-FB4 wiring point note, verbatim (FB8-U4).
pub const WO_FB4_WIRING_NOTE: &str = "the pipeline flow (WO-FB4 U1's EmbedLaneDriver / run_embed_lane) MUST record per-row model from EmbedResponse.model into the .out rows it writes — EmbedResponse.model is \"as returned by the provider (may differ from the requested model when the provider resolves an alias)\" (provider.rs:61-66), so the flow writes the RETURNED model, never the requested one; if the flow ever writes a .out format without per-row model, it MUST write a per-file manifest alongside it (same FileBoundary shape) in the same step, atomically with the .out write (or the .out is unloadable by design — the loader's rejection is the backstop, not the plan).";

/// The 3-point sample: the JSON keys of the first / middle / last rows.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampledKeys {
    pub first: Option<Vec<String>>,
    pub middle: Option<Vec<String>>,
    pub last: Option<Vec<String>>,
}

impl SampledKeys {
    /// Did ANY sampled row carry a "model" key?
    pub fn any_has_model(&self) -> bool {
        [&self.first, &self.middle, &self.last]
            .iter()
            .any(|s| s.as_ref().is_some_and(|k| k.iter().any(|k| k == "model")))
    }

    /// All sampled key sets (for the rejection record).
    pub fn all_keys(&self) -> Vec<Vec<String>> {
        [&self.first, &self.middle, &self.last]
            .iter()
            .filter_map(|s| s.as_ref().cloned())
            .collect()
    }
}

fn keys_of(raw: &str) -> Option<Vec<String>> {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(serde_json::Value::Object(m)) => Some(m.keys().cloned().collect()),
        _ => None,
    }
}

/// Seek-based 3-point sample of a file's rows (FIRST, MIDDLE, LAST).
/// Never reads the whole file: first = the first non-empty line; middle =
/// seek to size/2, discard the partial line, read the next full line; last =
/// seek to size-1MB, read to end, take the last complete line.
/// Every line read is capped at `limit` bytes (C2): a single
/// oversized provider-output line fails cleanly instead of OOMing.
///
/// Arrow inputs (`.arrow` / `.arrows`, CHIMNEY 10/10 D6) cannot be
/// seek-sampled — IPC has no line structure — so they take the
/// two-pass streaming sampler (`etl_arrow::sample_ipc_row_keys`):
/// pass 1 counts rows, pass 2 picks rows 0, total/2, total-1. Same
/// keys out, same `any_has_model` question answered; the JSONL path
/// below is untouched.
pub fn sample_row_keys(path: &Path, limit: u64) -> Result<SampledKeys, ProvenanceError> {
    if etl_arrow::is_arrow_path(path) {
        let s = etl_arrow::sample_ipc_row_keys(path, etl_arrow::SchemaKind::Embedding, limit)?;
        return Ok(SampledKeys {
            first: s.first,
            middle: s.middle,
            last: s.last,
        });
    }
    let file_str = path.display().to_string();
    let map_err = |e: std::io::Error| ProvenanceError::OutRead {
        file: file_str.clone(),
        source: e,
    };
    let mut f = File::open(path).map_err(map_err)?;
    let size = f.metadata().map_err(map_err)?.len();
    if size == 0 {
        return Ok(SampledKeys::default());
    }

    // FIRST: the first non-empty line (scan at most 100 lines).
    let mut first: Option<Vec<String>> = None;
    {
        f.seek(SeekFrom::Start(0)).map_err(map_err)?;
        let mut reader = BufReader::new(f.try_clone().map_err(map_err)?);
        let mut line = String::new();
        for _ in 0..100 {
            line.clear();
            let n = read_line_capped(&mut reader, &mut line, limit, &file_str)?;
            if n == 0 {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            first = keys_of(line.trim_end());
            break;
        }
    }

    // MIDDLE: seek to size/2, discard the partial line, read the next line.
    let mut middle: Option<Vec<String>> = None;
    if size > 2 {
        f.seek(SeekFrom::Start(size / 2)).map_err(map_err)?;
        let mut reader = BufReader::new(f.try_clone().map_err(map_err)?);
        let mut discard = String::new();
        read_line_capped(&mut reader, &mut discard, limit, &file_str)?;
        let mut line = String::new();
        for _ in 0..10 {
            line.clear();
            let n = read_line_capped(&mut reader, &mut line, limit, &file_str)?;
            if n == 0 {
                break;
            }
            if line.trim().is_empty() {
                continue;
            }
            middle = keys_of(line.trim_end());
            break;
        }
    }

    // LAST: seek to size-1MB (or 0), read to end, take the last complete line.
    // (If the seek landed mid-file, the first line read is a fragment — skip
    // it; if it landed at 0, all lines are complete.)
    // Bounded by construction (C2): the seek window is TAIL_WINDOW, so
    // at most 1 MiB past the seek point is ever read here.
    let mut last: Option<Vec<String>> = None;
    {
        const TAIL_WINDOW: u64 = 1024 * 1024;
        let start = size.saturating_sub(TAIL_WINDOW);
        f.seek(SeekFrom::Start(start)).map_err(map_err)?;
        let mut tail = String::new();
        f.read_to_string(&mut tail).map_err(map_err)?;
        let mut lines: Vec<&str> = tail.lines().collect();
        if start > 0 && !lines.is_empty() {
            lines.remove(0); // fragment
        }
        for l in lines.iter().rev() {
            if l.trim().is_empty() {
                continue;
            }
            last = keys_of(l);
            break;
        }
    }

    Ok(SampledKeys {
        first,
        middle,
        last,
    })
}

/// The loader's pre-flight check, run BEFORE any row loads.
///
/// `manifest`: the parsed manifest (if any) — coverage is checked per file
/// by basename. `configured_model`: the --model value (if any).
pub fn check_out_provenance(
    out_path: &Path,
    manifest: Option<&BoundaryManifest>,
    configured_model: Option<&str>,
    limit: u64,
) -> Result<OutModelProvenance, ProvenanceError> {
    let basename = out_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if let Some(m) = manifest {
        if m.covers(&basename) {
            return Ok(OutModelProvenance::PerFileManifest);
        }
        // Uncovered file: fall through to sampling (the manifest is a map).
    }
    if configured_model.is_some() {
        return Ok(OutModelProvenance::ConfiguredModel);
    }
    let samples = sample_row_keys(out_path, limit)?;
    if samples.any_has_model() {
        Ok(OutModelProvenance::RowField)
    } else {
        Err(ProvenanceError::NoModelNoManifest {
            file: out_path.display().to_string(),
        })
    }
}

/// Pre-flight that returns the rejection record (not just the error) so the
/// caller can record a whole-file rejection in the report + receipt + ledger.
/// On success returns the provenance; on whole-file rejection returns the
/// FileRejection (with sha + sampled keys; ledger_seq None until written).
pub fn check_out_provenance_with_rejection(
    out_path: &Path,
    manifest: Option<&BoundaryManifest>,
    configured_model: Option<&str>,
    limit: u64,
) -> Result<OutModelProvenance, (ProvenanceError, FileRejection)> {
    match check_out_provenance(out_path, manifest, configured_model, limit) {
        Ok(p) => Ok(p),
        Err(e) => {
            let sha = sha256_file(out_path).unwrap_or_default();
            let samples = sample_row_keys(out_path, limit).unwrap_or_default();
            let rej = FileRejection {
                path: out_path.display().to_string(),
                sha256: sha,
                sampled_row_keys: samples.all_keys(),
                ledger_seq: None,
                reason: e.to_string(),
            };
            Err((e, rej))
        }
    }
}

// ---------------------------------------------------------------------------
// Model-file tolerance (FB8-U2)
// ---------------------------------------------------------------------------

/// Verdict for a file's sidecar model file(s).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFileVerdict {
    PresentMatch { path: PathBuf, model: String },
    PresentMismatch {
        path: PathBuf,
        file_model: String,
        rows_model: String,
    },
    Absent,
    MixedFileNotApplicable { path: PathBuf },
}

#[derive(Debug, thiserror::Error)]
pub enum ModelFileError {
    #[error("IO error: {0} Fix: check the model file path exists and is readable, then re-run")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0} Fix: fix the JSON in the model file (embed6_fb_model<N>.json), or delete it and re-run the embed step")]
    Json(#[from] serde_json::Error),
    #[error("Corruption: multiple model files disagree {0} Fix: delete the disagreeing model files and re-run the embed step to regenerate them")]
    Corruption(String),
    #[error("Invalid model: {0} not in provider table Fix: set the model file's model to one in the provider table (e.g. nvidia/nemotron-3.5-embed-1b)")]
    InvalidModel(String),
    #[error("bounded read: {0}")]
    BoundedRead(#[from] BoundedReadError),
}

impl ModelFileError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `BoundedRead` delegates to the inner
    /// [`BoundedReadError::suggestion`] — its Display already carries
    /// the inner `Fix: ...`, so no second Fix line is appended here.
    /// All other variants append the same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ModelFileError::Io(_) => "check the model file path exists and is readable, then re-run",
            ModelFileError::Json(_) => "fix the JSON in the model file (embed6_fb_model<N>.json), or delete it and re-run the embed step",
            ModelFileError::Corruption(_) => "delete the disagreeing model files and re-run the embed step to regenerate them",
            ModelFileError::InvalidModel(_) => "set the model file's model to one in the provider table (e.g. nvidia/nemotron-3.5-embed-1b)",
            ModelFileError::BoundedRead(e) => return e.suggestion(),
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelFileContent {
    model: String,
}

/// Model-file tolerance (FB8-U2): per-row fields are primary; the sidecar
/// model file is a cross-check only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelFileTolerance;

impl ModelFileTolerance {
    fn get_providers() -> Vec<&'static str> {
        vec!["gemini", "mistral", "cohere"]
    }

    /// Resolve the candidate model files for a shard: unprefixed
    /// `embed6_fb_model{N}.json` first, then provider-prefixed
    /// `embed6_fb_<provider>_model{N}.json`.
    pub fn resolve_model_file(shard: &str, work_dir: &Path) -> Vec<PathBuf> {
        let mut candidates = Vec::new();
        let unprefixed = work_dir.join(format!("embed6_fb_model{}.json", shard));
        if unprefixed.exists() {
            candidates.push(unprefixed);
        }
        for provider in Self::get_providers() {
            let prefixed = work_dir.join(format!("embed6_fb_{}_model{}.json", provider, shard));
            if prefixed.exists() {
                candidates.push(prefixed);
            }
        }
        candidates
    }

    pub fn cross_check_model_file(
        model_file: &Path,
        rows_model: &str,
        limit: u64,
    ) -> Result<ModelFileVerdict, ModelFileError> {
        // Bounded (C2): model.json is a small file the binary wrote.
        let content = read_file_to_string_capped(model_file, limit)?;
        let json: ModelFileContent = serde_json::from_str(&content)?;
        if json.model == rows_model {
            Ok(ModelFileVerdict::PresentMatch {
                path: model_file.to_path_buf(),
                model: json.model,
            })
        } else {
            Ok(ModelFileVerdict::PresentMismatch {
                path: model_file.to_path_buf(),
                file_model: json.model,
                rows_model: rows_model.to_string(),
            })
        }
    }

    /// Validate a model string against the canonical provider table.
    pub fn validate_model_exists(model: &str) -> Result<(), ModelFileError> {
        if lookup_provider_by_model(model).is_some() {
            Ok(())
        } else {
            Err(ModelFileError::InvalidModel(model.to_string()))
        }
    }
}

/// Extract the shard number from an fb output basename:
/// `embed6_fb_out2.jsonl.tmp` / `embed6_fb_mistral_out2.jsonl` -> "2".
pub fn shard_of(basename: &str) -> Option<String> {
    let stem = basename
        .strip_suffix(".jsonl.tmp")
        .or_else(|| basename.strip_suffix(".jsonl"))?;
    let digits: String = stem.chars().rev().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        Some(digits.chars().rev().collect())
    }
}

/// Check an input file's sidecar model file(s) against the rows' model.
/// Returns None when no model-file check applies (non-fb file, or no shard
/// number parses). Errors on disagreement between multiple model files
/// (Corruption). A PresentMismatch verdict is returned (not an error) — the
/// CALLER rejects the file (fail-closed decision, see module docs).
pub fn check_model_files(
    input_path: &Path,
    rows_model: &str,
    limit: u64,
) -> Result<Option<ModelFileVerdict>, ModelFileError> {
    let basename = input_path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_default();
    if !basename.starts_with("embed6_fb_") {
        return Ok(None);
    }
    let shard = match shard_of(&basename) {
        Some(s) => s,
        None => return Ok(None),
    };
    let work_dir = input_path.parent().unwrap_or_else(|| Path::new("."));
    let candidates = ModelFileTolerance::resolve_model_file(&shard, work_dir);
    if candidates.is_empty() {
        return Ok(Some(ModelFileVerdict::Absent));
    }
    // Read ALL candidates: disagreement between model files is corruption.
    // Bounded (C2): model files are small files the binary wrote.
    let mut models: Vec<(PathBuf, String)> = Vec::new();
    for c in &candidates {
        let content = read_file_to_string_capped(c, limit)?;
        let json: ModelFileContent = serde_json::from_str(&content)?;
        models.push((c.clone(), json.model));
    }
    let first = &models[0].1;
    for (p, m) in &models[1..] {
        if m != first {
            return Err(ModelFileError::Corruption(format!(
                "{} says {} but {} says {}",
                models[0].0.display(),
                first,
                p.display(),
                m
            )));
        }
    }
    let verdict =
        ModelFileTolerance::cross_check_model_file(&models[0].0, rows_model, limit)?;
    Ok(Some(verdict))
}

/// ForwardModelRule organelle (FB7-U4 + FB8-U4, reconciled): RUNS the
/// pre-flight check (the factory organelles only emitted the rule text / ran
/// a non-inserting demo).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForwardModelRule;

impl Organelle for ForwardModelRule {
    fn name(&self) -> &str {
        "forward-model-rule"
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
        vec![TypeRef::new(Layer::Global, "ForwardModelRule")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        // Input JSON: { "out_path": "...", "manifest_path": "..."|null,
        // "configured_model": "..."|null }
        let req: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let out_path = req
            .get("out_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing out_path".into()))?;
        let manifest = match req.get("manifest_path").and_then(|v| v.as_str()) {
            Some(mp) => Some(
                BoundaryManifest::load(Path::new(mp), DEFAULT_MAX_PROVIDER_BYTES)
                    .map_err(|e| OrganelleError::ExecutionFailed(format!("manifest: {e}")))?,
            ),
            None => None,
        };
        let configured_model = req.get("configured_model").and_then(|v| v.as_str());
        let out_p = Path::new(out_path);
        let report = match check_out_provenance_with_rejection(
            out_p,
            manifest.as_ref(),
            configured_model,
            DEFAULT_MAX_PROVIDER_BYTES,
        ) {
            Ok(p) => serde_json::json!({
                "rule": FORWARD_RULE_VERBATIM,
                "integration_note": FORWARD_RULE_INTEGRATION_NOTE,
                "provenance": p,
                "weakening_note": if p == OutModelProvenance::RowField {
                    Some("provenance: row-field, no manifest cross-check")
                } else {
                    None
                },
            }),
            Err((e, rej)) => serde_json::json!({
                "rule": FORWARD_RULE_VERBATIM,
                "error": e.to_string(),
                "file_rejection": rej,
            }),
        };
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ForwardModelRule"),
            report,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_prov_{}_{}_{}",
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

    fn write_file(dir: &Path, name: &str, content: &str) -> PathBuf {
        let p = dir.join(name);
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(content.as_bytes()).unwrap();
        p
    }

    #[test]
    fn no_model_no_manifest_rejected_whole() {
        let dir = tmpdir("nomodel");
        let out = write_file(
            &dir,
            "a.out",
            "{\"text\":\"x\"}\n{\"text\":\"y\"}\n{\"text\":\"z\"}\n",
        );
        let err = check_out_provenance(&out, None, None, DEFAULT_MAX_PROVIDER_BYTES).unwrap_err();
        assert!(matches!(
            err,
            ProvenanceError::NoModelNoManifest { .. }
        ));
        // The rejection record is RETURNED (FB8-U4 dropped it).
        let (_, rej) = check_out_provenance_with_rejection(
            &out,
            None,
            None,
            DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap_err();
        assert!(rej.path.contains("a.out"));
        assert!(!rej.sha256.is_empty());
        assert_eq!(rej.sampled_row_keys.len(), 3);
        assert_eq!(rej.ledger_seq, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn row_field_no_manifest_with_weakening() {
        let dir = tmpdir("rowfield");
        let out = write_file(
            &dir,
            "b.out",
            "{\"model\":\"embed-english-v3.0\",\"text\":\"x\"}\n{\"model\":\"gemini-embedding-001\",\"text\":\"y\"}\n{\"model\":\"gemini-embedding-001\",\"text\":\"z\"}\n",
        );
        let prov = check_out_provenance(&out, None, None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(prov, OutModelProvenance::RowField);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn configured_model_beats_sampling() {
        let dir = tmpdir("cfgmodel");
        let out = write_file(&dir, "c.out", "{\"text\":\"x\"}\n{\"text\":\"y\"}\n");
        let prov =
            check_out_provenance(&out, None, Some("mistral-embed"), DEFAULT_MAX_PROVIDER_BYTES)
                .unwrap();
        assert_eq!(prov, OutModelProvenance::ConfiguredModel);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn manifest_uncovered_file_falls_through_to_sampling() {
        let dir = tmpdir("fallthrough");
        // Manifest covers a DIFFERENT file; this file has row models, so it
        // falls through to RowField (FB8-U4 would have errored).
        let manifest = crate::manifest::BoundaryManifest {
            version: 1,
            derived_from: crate::manifest::DerivedFrom {
                frozen_counts_source: "t".into(),
                totals_source: "t".into(),
                model_strings_source: "t".into(),
            },
            files: [(
                "other.out".to_string(),
                crate::manifest::FileBoundary {
                    sha256: "x".into(),
                    total_lines: 1,
                    ranges: vec![crate::manifest::ModelRange {
                        model: "m".into(),
                        config: "c".into(),
                        dims: 1,
                        line_start: 0,
                        line_end: 1,
                    }],
                },
            )]
            .into_iter()
            .collect(),
            fallback_files: Default::default(),
        };
        let out = write_file(
            &dir,
            "fb.out",
            "{\"model\":\"mistral-embed\",\"text\":\"x\"}\n",
        );
        let prov =
            check_out_provenance(&out, Some(&manifest), None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(prov, OutModelProvenance::RowField);
        // And a covered file resolves to PerFileManifest.
        let out2 = write_file(&dir, "other.out", "{\"text\":\"x\"}\n");
        let prov2 =
            check_out_provenance(&out2, Some(&manifest), None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(prov2, OutModelProvenance::PerFileManifest);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn seek_sampler_finds_middle_model_in_long_file() {
        let dir = tmpdir("seek");
        // 1000 lines; lines 400..=600 carry a model (a band around the
        // middle). The seek-based middle sample must find one (FB7-U4's
        // mid-line seek read a fragment and never parsed).
        let mut content = String::new();
        for i in 0..1000u64 {
            if (400..=600).contains(&i) {
                content.push_str("{\"model\":\"mistral-embed\",\"text\":\"mid\"}\n");
            } else {
                content.push_str(&format!("{{\"text\":\"r{i}\"}}\n"));
            }
        }
        let out = write_file(&dir, "d.out", &content);
        let samples = sample_row_keys(&out, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert!(samples.any_has_model());
        assert!(samples.middle.is_some_and(|k| k.contains(&"model".to_string())));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arrow_sampler_finds_middle_model() {
        // D6: the Arrow preflight sampler (two-pass streaming) must
        // answer the same question as the JSONL seek sampler: 9 rows,
        // only the middle row (index 4) carries a model.
        let dir = tmpdir("arrow-sample");
        let rows: Vec<serde_json::Value> = (0..9)
            .map(|i| {
                if i == 4 {
                    serde_json::json!({"chunk_id": format!("c{i}"), "embedding": [0.1], "model": "mistral-embed"})
                } else {
                    serde_json::json!({"chunk_id": format!("c{i}"), "embedding": [0.1]})
                }
            })
            .collect();
        let batch =
            etl_arrow::values_to_batch(etl_arrow::SchemaKind::Embedding, &rows).unwrap();
        let path = dir.join("in.arrow");
        std::fs::write(
            &path,
            etl_arrow::write_ipc_file_bytes(&etl_arrow::embedding_schema(), &[batch]).unwrap(),
        )
        .unwrap();
        let samples = sample_row_keys(&path, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert!(samples.any_has_model());
        assert!(!samples.first.as_ref().unwrap().contains(&"model".to_string()));
        assert!(samples.middle.as_ref().unwrap().contains(&"model".to_string()));
        assert!(!samples.last.as_ref().unwrap().contains(&"model".to_string()));
        // And the full preflight resolves to RowField on it.
        let prov = check_out_provenance(&path, None, None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(prov, OutModelProvenance::RowField);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn shard_of_parses_names() {
        assert_eq!(shard_of("embed6_fb_out2.jsonl.tmp").as_deref(), Some("2"));
        assert_eq!(
            shard_of("embed6_fb_mistral_out2.jsonl").as_deref(),
            Some("2")
        );
        assert_eq!(
            shard_of("embed6_fb_cohere_out0.jsonl.tmp").as_deref(),
            Some("0")
        );
        assert_eq!(shard_of("full_out.jsonl").as_deref(), None);
    }

    #[test]
    fn model_file_tolerance_match_mismatch_absent() {
        let dir = tmpdir("modelfile");
        let mut f = File::create(dir.join("embed6_fb_model2.json")).unwrap();
        writeln!(f, r#"{{"model": "mistral-embed"}}"#).unwrap();
        let input = dir.join("embed6_fb_out2.jsonl.tmp");
        std::fs::write(&input, b"").unwrap();
        let v = check_model_files(&input, "mistral-embed", DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .unwrap();
        assert!(matches!(v, ModelFileVerdict::PresentMatch { .. }));
        let v = check_model_files(&input, "gemini-embedding-001", DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .unwrap();
        assert!(matches!(v, ModelFileVerdict::PresentMismatch { .. }));
        // No model file for shard 5 -> Absent.
        let input5 = dir.join("embed6_fb_out5.jsonl.tmp");
        std::fs::write(&input5, b"").unwrap();
        let v = check_model_files(&input5, "gemini-embedding-001", DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .unwrap();
        assert!(matches!(v, ModelFileVerdict::Absent));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_file_disagreement_is_corruption() {
        let dir = tmpdir("corrupt");
        std::fs::write(
            dir.join("embed6_fb_model2.json"),
            r#"{"model": "mistral-embed"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("embed6_fb_mistral_model2.json"),
            r#"{"model": "gemini-embedding-001"}"#,
        )
        .unwrap();
        let input = dir.join("embed6_fb_out2.jsonl.tmp");
        std::fs::write(&input, b"").unwrap();
        let r = check_model_files(&input, "mistral-embed", DEFAULT_MAX_PROVIDER_BYTES);
        assert!(matches!(r, Err(ModelFileError::Corruption(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_model_exists_uses_canonical_table() {
        assert!(ModelFileTolerance::validate_model_exists("embed-english-v3.0").is_ok());
        assert!(ModelFileTolerance::validate_model_exists("nvidia/nemotron-3.5-embed-1b").is_ok());
        assert!(ModelFileTolerance::validate_model_exists("@cf/baai/bge-m3").is_ok());
        // The factory's wrong string fails.
        assert!(ModelFileTolerance::validate_model_exists("cohere-embed-english-v3.0").is_err());
        assert!(ModelFileTolerance::validate_model_exists("unknown-model-123").is_err());
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_provenance_errors() -> Vec<ProvenanceError> {
        vec![
            ProvenanceError::NoModelNoManifest { file: "f.jsonl".to_string() },
            ProvenanceError::OutRead {
                file: "f.jsonl".to_string(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
            },
            ProvenanceError::ModelFileMismatch {
                file: "f.jsonl".to_string(),
                file_model: "a".to_string(),
                rows_model: "b".to_string(),
            },
            ProvenanceError::ModelFileCorruption("a vs b".to_string()),
            ProvenanceError::Io("io boom".to_string()),
            ProvenanceError::Arrow(etl_arrow::EtlArrowError::TooLarge {
                what: "IPC stream".to_string(),
                bytes: 2,
                limit: 1,
            }),
            ProvenanceError::BoundedRead(BoundedReadError::TooLarge {
                what: "f.jsonl".to_string(),
                limit: 1,
            }),
        ]
    }

    fn all_model_file_errors() -> Vec<ModelFileError> {
        let json_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        vec![
            ModelFileError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")),
            ModelFileError::Json(json_err),
            ModelFileError::Corruption("a vs b".to_string()),
            ModelFileError::InvalidModel("nope-model".to_string()),
            ModelFileError::BoundedRead(BoundedReadError::TooLarge {
                what: "model.json".to_string(),
                limit: 1,
            }),
        ]
    }

    #[test]
    fn provenance_error_suggestion_present() {
        for e in all_provenance_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn provenance_error_display_has_fix() {
        for e in all_provenance_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }

    #[test]
    fn model_file_error_suggestion_present() {
        for e in all_model_file_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn model_file_error_display_has_fix() {
        for e in all_model_file_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
