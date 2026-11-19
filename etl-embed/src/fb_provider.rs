//! `FbEmbedProvider`: subprocess wrapper over the `fb-embed` binary
//! (WO-FB1, integrated).
//!
//! Mirrors `NvEmbedProvider` (provider.rs) in structure: writes a
//! per-call input JSONL, runs the Rust binary as a subprocess, parses
//! the per-call output JSONL + rejected JSONL, and returns a
//! `BatchOutcome` in request order.
//!
//! INTEGRATION RECONCILIATION (see INTEGRATION-LOG.md §2 — read before
//! touching this file):
//! - The factory units each defined their own `EmbedItem`/`Embedding`/
//!   `Rejection`/`EmbedBatchResult` and a 2-variant String
//!   `ProviderError`. ALL dropped: this file uses the REAL
//!   `crate::provider` types (`EmbedRequest`/`EmbedResponse`/
//!   `BatchOutcome`/`ProviderRejection`/`ProviderError`, incl. the
//!   4-variant error with `QuotaExhausted` + `ResponseTooLarge`).
//! - `FallbackProviderConfig` is the U2 shape (provider/batch/pace/
//!   workers/input_type + `live_defaults` + `validate`); U1's config
//!   (`skip_file`/`model_json`, no provider/input_type) is DROPPED.
//! - BUG FIX (U1 `parse_out_file`): it read `v.get("vector")`, but
//!   fb-embed emits `"embedding"` (fb-embed main.rs:368-377; the
//!   NvEmbedProvider parses `"embedding"`). Every real output line
//!   would have failed with "missing vector". The integrated parser
//!   reads `"embedding"`; stubs emit `"embedding"`.
//! - BUG FIX (U1 `model_json`): one SHARED model.json path from
//!   config. fb-embed writes model.json only on success, so a shared
//!   file is overwritten per call. Integrated: per-call
//!   `fb-embed-<seq>-model.json` (WO-FB1-U5), dims read from it.
//! - BUG FIX (U5 `build_invocation`): it emitted `--input/--out/--skip/
//!   --model/--seq` flags. The fb-embed CLI is POSITIONAL:
//!   `fb-embed <provider> <in> <out> <model.json> [--skip <f>]
//!   --batch N --pace S`. The integrated invocation is positional.
//! - U4 wiring (missing in U1): nonzero exit classifies from captured
//!   stderr via `classify_subprocess_failure` (exit 2 → Permanent;
//!   "HTTP 429" + mistral/cohere → QuotaExhausted; gemini 429 →
//!   Retryable; else Retryable).
//! - U5 wiring (missing in U1): `RunScopedCheckpointState` behind a
//!   Mutex. Done ids are filtered from the subprocess input AND passed
//!   via `--skip`; after each call the embedded lines are APPENDED to
//!   `run_out_path` (the durable run artifact the loader consumes)
//!   and rejects to `run_out_path.rejected.jsonl`; ids are recorded
//!   in the checkpoint. `run_out_path` is accumulated run output, NOT
//!   a shared per-call out path (a shared out path would be
//!   overwritten per call — WO-FB1-U5's own analysis, design (a)).
//!
//! CONTRACT — resubmitted done ids produce NO outcome rows: the
//! provider never resubmits them and cannot rehydrate their vectors
//! (it does not read `run_out_path` back). Callers MUST filter the
//! done-set first (FB4 `run_embed_lane` does); a caller that passes
//! done ids anyway gets no rows for them, and the flow's accounting
//! will not hold for that call. This is by design, not a bug.

use etl_bounded_io::{
    capped_lines, capture_output_bounded, read_file_capped, read_file_to_string_capped,
    BoundedReadError, DEFAULT_MAX_LINE_BYTES, DEFAULT_MAX_PROVIDER_BYTES,
};
use crate::provider::{
    BatchOutcome, EmbedProvider, EmbedRequest, EmbedResponse, ProviderError,
    ProviderRejection,
};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

// ---------------------------------------------------------------------------
// FallbackProviderKind (U1's, kept verbatim)
// ---------------------------------------------------------------------------

/// The three fb-embed providers. `as_cli_arg()` returns the exact CLI
/// argument passed to the fb-embed binary, which also matches the
/// `provider` field in fb-embed's model.json.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FallbackProviderKind {
    Gemini,
    Mistral,
    Cohere,
}

impl FallbackProviderKind {
    /// The CLI arg / model.json "provider" field value.
    pub fn as_cli_arg(&self) -> &'static str {
        match self {
            FallbackProviderKind::Gemini => "gemini",
            FallbackProviderKind::Mistral => "mistral",
            FallbackProviderKind::Cohere => "cohere",
        }
    }

    /// The bare model id as requested (matches fb-embed model.json "model").
    pub fn model_id(&self) -> &'static str {
        match self {
            FallbackProviderKind::Gemini => "gemini-embedding-001",
            FallbackProviderKind::Mistral => "mistral-embed",
            FallbackProviderKind::Cohere => "embed-english-v3.0",
        }
    }

    /// Expected embedding dimensions for this provider's model
    /// (measured: gemini 3072, mistral 1024, cohere 1024).
    pub fn expected_dims(&self) -> usize {
        match self {
            FallbackProviderKind::Gemini => 3072,
            FallbackProviderKind::Mistral => 1024,
            FallbackProviderKind::Cohere => 1024,
        }
    }
}

// ---------------------------------------------------------------------------
// FallbackProviderConfig (U2's shape — canonical)
// ---------------------------------------------------------------------------

/// Per-provider construction config (WO-FB1-U2, G12). Note: batch_size
/// is a cost control, not a tuning knob. Cohere at batch 8 burned
/// budget at 12x inefficiency (ledger 14829).
///
/// Strict parsing (C6): unknown keys ERROR at parse time.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FallbackProviderConfig {
    pub provider: FallbackProviderKind,
    pub batch_size: usize,
    pub pace_secs: u64,
    pub workers: usize,
    pub input_type: String,
    /// Max bytes for any single provider-output read (C2). Default
    /// 64 MiB; 0 is rejected by `validate`.
    #[serde(default = "default_max_provider_bytes")]
    pub max_provider_bytes: u64,
}

fn default_max_provider_bytes() -> u64 {
    DEFAULT_MAX_PROVIDER_BYTES
}

impl FallbackProviderConfig {
    /// Live defaults (ledger 14828): gemini batch32 pace4 passage;
    /// mistral batch32 pace2 passage; cohere batch96 pace3
    /// search_document.
    pub fn live_defaults(provider: FallbackProviderKind) -> Self {
        let (batch_size, pace_secs, input_type) = match provider {
            FallbackProviderKind::Gemini => (32, 4, "passage"),
            FallbackProviderKind::Mistral => (32, 2, "passage"),
            FallbackProviderKind::Cohere => (96, 3, "search_document"),
        };
        Self {
            provider,
            batch_size,
            pace_secs,
            workers: 1,
            input_type: input_type.to_string(),
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.batch_size < 1 {
            return Err("batch_size must be >= 1".into());
        }
        if self.workers < 1 {
            return Err("workers must be >= 1".into());
        }
        if self.input_type.is_empty() {
            return Err("input_type cannot be empty".into());
        }
        if self.max_provider_bytes == 0 {
            return Err("max_provider_bytes must be > 0".into());
        }
        // pace_secs >= 0 is always true for u64
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Run-scoped checkpoint state (U5, adapted: ProviderError, not
// OrganelleError; build_invocation fixed to the positional CLI)
// ---------------------------------------------------------------------------

/// A single entry in the run-scoped skip file. Records an id that has
/// been embedded (or rejected) by some call in this run, so subsequent
/// calls can pass it via `--skip` and avoid resubmission.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkipEntry {
    pub chunk_id: String,
    pub status: String, // "embedded" | "rejected"
}

/// The run-scoped checkpoint state that the provider layer owns.
///
/// Two-layer resume model (documented honestly):
///   - In-call crash resume: fb-embed's own `<out>.tmp` file (per-call
///     out path).
///   - Cross-call / cross-process resume: this provider-owned skip file
///     (`fb-run-<run_id>-done.jsonl`) plus the DB done-set (WO-FB4).
///
/// The skip file accumulates every chunk id that has been embedded or
/// rejected across all `embed_batch` calls in this run. It is passed to
/// fb-embed via `--skip` on every call so already-done ids are never
/// resubmitted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunScopedCheckpointState {
    pub run_id: String,
    pub run_skip_path: PathBuf,
    pub run_out_path: PathBuf,
    pub done_ids: BTreeSet<String>,
    pub rejected_ids: BTreeSet<String>,
}

fn permanent(detail: impl Into<String>) -> ProviderError {
    ProviderError::Permanent { detail: detail.into() }
}

impl RunScopedCheckpointState {
    /// Construct a new checkpoint state for a run. If the skip file
    /// already exists on disk, its entries are loaded so that a fresh
    /// provider instance resumes across process boundaries within the
    /// same run.
    pub fn new(
        run_id: impl Into<String>,
        scratch_dir: impl AsRef<Path>,
        run_out_path: impl Into<PathBuf>,
    ) -> Result<Self, ProviderError> {
        let run_id = run_id.into();
        let scratch = scratch_dir.as_ref();
        let run_skip_path = scratch.join(format!("fb-run-{run_id}-done.jsonl"));
        let run_out_path = run_out_path.into();

        let mut done_ids = BTreeSet::new();
        let mut rejected_ids = BTreeSet::new();

        if run_skip_path.exists() {
            // Streamed (C2): the skip file accumulates one line per
            // embedded chunk across the whole run; a whole-file read
            // is unbounded. The id sets are held in memory by design.
            let f = std::fs::File::open(&run_skip_path).map_err(|e| {
                permanent(format!(
                    "failed to read skip file {}: {}",
                    run_skip_path.display(),
                    e
                ))
            })?;
            let lines = capped_lines(
                BufReader::new(f),
                DEFAULT_MAX_LINE_BYTES,
                &run_skip_path.display().to_string(),
            );
            for line in lines {
                let line = line.map_err(|e| match e {
                    BoundedReadError::TooLarge { .. } => ProviderError::from(e),
                    other => permanent(format!(
                        "failed to read skip file {}: {other}",
                        run_skip_path.display()
                    )),
                })?;
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                let entry: SkipEntry = serde_json::from_str(line).map_err(|e| {
                    permanent(format!(
                        "failed to parse skip entry in {}: {}",
                        run_skip_path.display(),
                        e
                    ))
                })?;
                match entry.status.as_str() {
                    "rejected" => {
                        rejected_ids.insert(entry.chunk_id);
                    }
                    _ => {
                        done_ids.insert(entry.chunk_id);
                    }
                }
            }
        }

        Ok(Self {
            run_id,
            run_skip_path,
            run_out_path,
            done_ids,
            rejected_ids,
        })
    }

    /// Override the default skip path (caller-overridable via constructor).
    pub fn with_skip_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.run_skip_path = path.into();
        self
    }

    /// The stable run-scoped out path (accumulated run output — the
    /// loader consumes this file, NOT the per-call out paths).
    pub fn run_out_path(&self) -> &Path {
        &self.run_out_path
    }

    /// The two checkpoint paths the provider owns for this run:
    ///   - `<run_out>.tmp` (in-call crash resume, managed by fb-embed)
    ///   - `<run_out>.rejected.jsonl` (rejected ids, accumulated here)
    pub fn checkpoint_paths(&self) -> (PathBuf, PathBuf) {
        let tmp = PathBuf::from(format!("{}.tmp", self.run_out_path.display()));
        let rejected = PathBuf::from(format!("{}.rejected.jsonl", self.run_out_path.display()));
        (tmp, rejected)
    }

    /// The run-scoped skip file path.
    pub fn run_skip_path(&self) -> &Path {
        &self.run_skip_path
    }

    /// Returns true if the given chunk id has already been embedded or
    /// rejected in this run.
    pub fn is_done(&self, chunk_id: &str) -> bool {
        self.done_ids.contains(chunk_id) || self.rejected_ids.contains(chunk_id)
    }

    /// Filter a batch of chunk ids down to those not yet done in this run.
    /// This is what the provider passes as the per-call input file.
    pub fn filter_new(&self, ids: &[String]) -> Vec<String> {
        ids.iter().filter(|id| !self.is_done(id)).cloned().collect()
    }

    /// Record the ids embedded by a completed call. Appends to the skip
    /// file so subsequent calls (and subsequent provider instances)
    /// skip them.
    pub fn record_embedded(&mut self, ids: &[String]) -> Result<(), ProviderError> {
        self.append_entries(ids, "embedded")?;
        for id in ids {
            self.done_ids.insert(id.clone());
        }
        Ok(())
    }

    /// Record the ids rejected by a completed call.
    pub fn record_rejected(&mut self, ids: &[String]) -> Result<(), ProviderError> {
        self.append_entries(ids, "rejected")?;
        for id in ids {
            self.rejected_ids.insert(id.clone());
        }
        Ok(())
    }

    fn append_entries(&self, ids: &[String], status: &str) -> Result<(), ProviderError> {
        if ids.is_empty() {
            return Ok(());
        }
        if let Some(parent) = self.run_skip_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    permanent(format!(
                        "failed to create skip dir {}: {}",
                        parent.display(),
                        e
                    ))
                })?;
            }
        }
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.run_skip_path)
            .map_err(|e| {
                permanent(format!(
                    "failed to open skip file {}: {}",
                    self.run_skip_path.display(),
                    e
                ))
            })?;
        for id in ids {
            let entry = SkipEntry {
                chunk_id: id.clone(),
                status: status.to_string(),
            };
            let line = serde_json::to_string(&entry)
                .map_err(|e| permanent(format!("failed to serialize skip entry: {e}")))?;
            writeln!(f, "{line}").map_err(|e| {
                permanent(format!(
                    "failed to write skip entry to {}: {}",
                    self.run_skip_path.display(),
                    e
                ))
            })?;
        }
        Ok(())
    }

    /// Build the argv for one fb-embed invocation (binary excluded).
    /// POSITIONAL — the real fb-embed CLI is
    /// `fb-embed <provider> <in> <out> <model.json> [--skip <f>]
    /// --batch N --pace S`. (U5's flag-based `--input/--out/--model/
    /// --seq` invocation was WRONG for the real CLI and is fixed here.)
    /// `out_path` is the PER-CALL out path in the scratch dir, NOT the
    /// run-scoped `run_out_path` (which would be overwritten per call).
    pub fn build_invocation(
        &self,
        provider: FallbackProviderKind,
        input_path: &Path,
        out_path: &Path,
        model_path: &Path,
        batch_size: usize,
        pace_secs: u64,
    ) -> Vec<String> {
        vec![
            provider.as_cli_arg().to_string(),
            input_path.display().to_string(),
            out_path.display().to_string(),
            model_path.display().to_string(),
            "--skip".to_string(),
            self.run_skip_path.display().to_string(),
            "--batch".to_string(),
            batch_size.to_string(),
            "--pace".to_string(),
            pace_secs.to_string(),
        ]
    }

    /// Per-call input file path (unique per call).
    pub fn call_input_path(&self, scratch_dir: &Path, call_seq: u64) -> PathBuf {
        scratch_dir.join(format!("fb-embed-{call_seq}-in.jsonl"))
    }

    /// Per-call output file path (unique per call; accumulated into
    /// `run_out_path` after the call).
    pub fn call_out_path(&self, scratch_dir: &Path, call_seq: u64) -> PathBuf {
        scratch_dir.join(format!("fb-embed-{call_seq}-out.jsonl"))
    }

    /// Per-call model file path (unique per call — fb-embed writes
    /// model.json only on success, so a shared model file would be
    /// overwritten).
    pub fn call_model_path(&self, scratch_dir: &Path, call_seq: u64) -> PathBuf {
        scratch_dir.join(format!("fb-embed-{call_seq}-model.json"))
    }
}

// ---------------------------------------------------------------------------
// Subprocess failure classification (U4, wired to the real provider)
// ---------------------------------------------------------------------------

/// Classify a nonzero fb-embed exit from the captured stderr (U4).
/// - Exit code 2 = unknown provider / unknown argument: configuration
///   error → Permanent.
/// - stderr contains "HTTP 429" and the provider is Mistral/Cohere:
///   fb-embed does NOT retry 429 for these providers — a 429 IS the
///   plan cap → QuotaExhausted (never retried by the flow).
/// - stderr contains "HTTP 429" and the provider is Gemini: fb-embed
///   retries Gemini 429s internally (6 attempts); a nonzero exit after
///   that is transient → Retryable.
/// - Anything else nonzero → Retryable (the binary already retried 6x
///   internally; the stage-level budget decides whether to try again).
pub fn classify_subprocess_failure(
    provider: FallbackProviderKind,
    code: Option<i32>,
    stderr: &str,
) -> ProviderError {
    // Scrub first (CHIMNEY 10/10 C1): subprocess stderr carries the
    // provider's error body, which can echo a secret; the scrubbed
    // text is what gets classified AND what lands in the error detail.
    // Classification keys on "HTTP 429" / the exit code, which
    // scrubbing preserves.
    let stderr = etl_scrub::scrub(stderr);
    let stderr = stderr.as_ref();
    // Bounded-read failure inside the binary (C2): the provider
    // returned more than the cap. Permanent, never retried — and
    // checked FIRST, before the 429 sniff: a byte count or a path in
    // the message could contain those digits.
    if stderr.contains("bounded-read limit") {
        return permanent(format!(
            "fb-embed bounded-read failure: {}",
            stderr.trim()
        ));
    }
    if code == Some(2) {
        return permanent(format!(
            "fb-embed exit 2 (configuration error): {}",
            stderr.trim()
        ));
    }
    if stderr.contains("HTTP 429") {
        return match provider {
            FallbackProviderKind::Mistral | FallbackProviderKind::Cohere => {
                ProviderError::QuotaExhausted {
                    status: Some(429),
                    detail: format!(
                        "fb-embed {} 429 (plan cap; fb-embed does not retry 429 for this provider): {}",
                        provider.as_cli_arg(),
                        stderr.trim()
                    ),
                    provider: provider.as_cli_arg().to_string(),
                }
            }
            FallbackProviderKind::Gemini => ProviderError::Retryable {
                status: Some(429),
                detail: format!("fb-embed gemini 429 after internal retries: {}", stderr.trim()),
            },
        };
    }
    ProviderError::Retryable {
        status: None,
        detail: format!("fb-embed exited with {code:?}: {}", stderr.trim()),
    }
}

// ---------------------------------------------------------------------------
// FbEmbedProvider: the field-bearing provider (U1's FbEmbedProviderData,
// renamed back per the WO; the bare organelle marker is
// FbEmbedProviderOrganelle below)
// ---------------------------------------------------------------------------

/// Subprocess provider over the `fb-embed` binary.
///
/// Construction: `new` / `new_with_run_id` / `from_env`. The run id
/// defaults to the `run_out_path` file stem (e.g. `run-out.jsonl` →
/// `run-out`); pass an explicit id with `new_with_run_id` when the
/// stem is not the run id. The skip file is created empty at
/// construction when missing, so `--skip` always points at an existing
/// file.
#[derive(Debug)]
pub struct FbEmbedProvider {
    binary: PathBuf,
    provider: FallbackProviderKind,
    model: &'static str,
    batch_size: usize,
    pace_secs: u64,
    workers: usize,
    input_type: String,
    scratch_dir: PathBuf,
    call_seq: AtomicU64,
    checkpoint: Mutex<RunScopedCheckpointState>,
    /// Max bytes for any single provider-output read (C2), from
    /// [`FallbackProviderConfig::max_provider_bytes`].
    max_provider_bytes: u64,
}

impl FbEmbedProvider {
    pub fn new(
        binary: PathBuf,
        scratch_dir: PathBuf,
        run_out_path: PathBuf,
        cfg: FallbackProviderConfig,
    ) -> Result<Self, ProviderError> {
        let run_id = run_out_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "fb-run".to_string());
        Self::new_with_run_id(binary, scratch_dir, run_out_path, run_id, cfg)
    }

    pub fn new_with_run_id(
        binary: PathBuf,
        scratch_dir: PathBuf,
        run_out_path: PathBuf,
        run_id: String,
        cfg: FallbackProviderConfig,
    ) -> Result<Self, ProviderError> {
        cfg.validate().map_err(permanent)?;
        std::fs::create_dir_all(&scratch_dir).map_err(|e| {
            permanent(format!(
                "cannot create fb-embed scratch dir {}: {}",
                scratch_dir.display(),
                e
            ))
        })?;
        let checkpoint = RunScopedCheckpointState::new(run_id, &scratch_dir, run_out_path)?;
        // Touch the skip file so `--skip` always points at an existing
        // file (fb-embed's behavior on a missing --skip file is
        // undocumented — never depend on it).
        if !checkpoint.run_skip_path.exists() {
            std::fs::write(checkpoint.run_skip_path(), b"").map_err(|e| {
                permanent(format!(
                    "cannot create skip file {}: {}",
                    checkpoint.run_skip_path().display(),
                    e
                ))
            })?;
        }
        Ok(FbEmbedProvider {
            binary,
            provider: cfg.provider,
            model: cfg.provider.model_id(),
            batch_size: cfg.batch_size,
            pace_secs: cfg.pace_secs,
            workers: cfg.workers,
            input_type: cfg.input_type,
            scratch_dir,
            call_seq: AtomicU64::new(0),
            checkpoint: Mutex::new(checkpoint),
            max_provider_bytes: cfg.max_provider_bytes,
        })
    }

    /// Construct from environment. Reads FB_EMBED_BIN; a missing binary
    /// is a configuration error, never a silent fallback to fake vectors.
    pub fn from_env(
        scratch_dir: PathBuf,
        run_out_path: PathBuf,
        cfg: FallbackProviderConfig,
    ) -> Result<Self, ProviderError> {
        let bin = std::env::var("FB_EMBED_BIN").map_err(|_| {
            permanent("FB_EMBED_BIN is not set (fb-embed binary path required)")
        })?;
        if bin.trim().is_empty() {
            return Err(permanent("FB_EMBED_BIN is empty (fb-embed binary path required)"));
        }
        Self::new(PathBuf::from(bin), scratch_dir, run_out_path, cfg)
    }

    /// fb-embed already retries 6x internally; the wrapper retries once.
    pub fn recommended_max_attempts(&self) -> u32 {
        1
    }

    /// The provider's input_type (Cohere: search_document; else passage).
    pub fn input_type(&self) -> &str {
        &self.input_type
    }

    /// The run-scoped skip file path (for the driver / receipts).
    pub fn run_skip_path(&self) -> PathBuf {
        self.checkpoint
            .lock()
            .map(|c| c.run_skip_path.clone())
            .unwrap_or_default()
    }

    /// The accumulated run output path (for the driver / loader).
    pub fn run_out_path(&self) -> PathBuf {
        self.checkpoint
            .lock()
            .map(|c| c.run_out_path.clone())
            .unwrap_or_default()
    }

    /// The rejected file path: ALWAYS `<out>.rejected.jsonl` (append
    /// convention, fb-embed main.rs:486, NvEmbedProvider provider.rs:295).
    /// NEVER rebuild from the seq template; NEVER use with_extension.
    fn rejected_path(out_path: &Path) -> PathBuf {
        PathBuf::from(format!("{}.rejected.jsonl", out_path.display()))
    }

    /// Read the model.json dims field. Bounded (C2): model.json is a
    /// small file the binary wrote; an oversized one is a broken
    /// provider client.
    fn read_model_dims(model_json: &Path, limit: u64) -> Result<usize, ProviderError> {
        let raw = read_file_to_string_capped(model_json, limit)?;
        let v: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            permanent(format!(
                "model.json {} is not valid JSON: {}",
                model_json.display(),
                e
            ))
        })?;
        let dims = v.get("dims").and_then(|d| d.as_u64()).ok_or_else(|| {
            permanent(format!(
                "model.json {} missing integer `dims` field",
                model_json.display()
            ))
        })?;
        Ok(dims as usize)
    }

    /// Parse the output JSONL file into a map chunk_id -> EmbedResponse.
    ///
    /// BUG FIX vs U1: reads the `"embedding"` key (what fb-embed
    /// actually emits), NOT `"vector"`.
    ///
    /// Bounded (C2): the output file is provider data; an oversized
    /// one fails with `ResponseTooLarge`, never OOMs the stage.
    fn parse_out_file(
        out_path: &Path,
        default_model: &str,
        limit: u64,
    ) -> Result<HashMap<String, EmbedResponse>, ProviderError> {
        let raw = read_file_to_string_capped(out_path, limit)?;
        let mut map: HashMap<String, EmbedResponse> = HashMap::new();
        for (lineno, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| {
                permanent(format!(
                    "fb-embed output {} line {}: bad JSON: {}",
                    out_path.display(),
                    lineno + 1,
                    e
                ))
            })?;
            let chunk_id = v
                .get("chunk_id")
                .and_then(|c| c.as_str())
                .ok_or_else(|| {
                    permanent(format!(
                        "fb-embed output {} line {}: missing chunk_id",
                        out_path.display(),
                        lineno + 1
                    ))
                })?
                .to_string();
            let model = v
                .get("model")
                .and_then(|m| m.as_str())
                .unwrap_or(default_model)
                .to_string();
            let vec_val = v.get("embedding").ok_or_else(|| {
                permanent(format!(
                    "fb-embed output {} line {}: missing embedding",
                    out_path.display(),
                    lineno + 1
                ))
            })?;
            let arr = vec_val.as_array().ok_or_else(|| {
                permanent(format!(
                    "fb-embed output {} line {}: embedding is not an array",
                    out_path.display(),
                    lineno + 1
                ))
            })?;
            let mut vector: Vec<f32> = Vec::with_capacity(arr.len());
            for (i, x) in arr.iter().enumerate() {
                let f = x.as_f64().ok_or_else(|| {
                    permanent(format!(
                        "fb-embed output {} line {}: embedding[{}] is not a number",
                        out_path.display(),
                        lineno + 1,
                        i
                    ))
                })?;
                vector.push(f as f32);
            }
            let dimensions = vector.len();
            if map
                .insert(
                    chunk_id.clone(),
                    EmbedResponse {
                        chunk_id,
                        vector,
                        dimensions,
                        model,
                        prompt_tokens: None,
                        neurons: None,
                    },
                )
                .is_some()
            {
                return Err(permanent(format!(
                    "fb-embed output {} line {}: duplicate chunk_id",
                    out_path.display(),
                    lineno + 1
                )));
            }
        }
        Ok(map)
    }

    /// Parse the rejected JSONL file into a map chunk_id -> rejection.
    /// Reasons pass through VERBATIM (G10: never substitute the 422 default).
    /// Bounded (C2) like the output file.
    fn parse_rejected_file(
        rejected_path: &Path,
        limit: u64,
    ) -> Result<HashMap<String, ProviderRejection>, ProviderError> {
        // A missing rejected file is treated as "no rejections" — but the
        // stub MUST write to `<out>.rejected.jsonl` so a wrong path fails the
        // set-equality check rather than silently reading "no rejections".
        // An oversized file is fatal, never "no rejections".
        let raw = match read_file_to_string_capped(rejected_path, limit) {
            Ok(s) => s,
            Err(BoundedReadError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                return Ok(HashMap::new())
            }
            Err(e) => return Err(e.into()),
        };
        let mut map: HashMap<String, ProviderRejection> = HashMap::new();
        for (lineno, line) in raw.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let v: serde_json::Value = serde_json::from_str(line).map_err(|e| {
                permanent(format!(
                    "fb-embed rejected {} line {}: bad JSON: {}",
                    rejected_path.display(),
                    lineno + 1,
                    e
                ))
            })?;
            let chunk_id = v
                .get("chunk_id")
                .and_then(|c| c.as_str())
                .ok_or_else(|| {
                    permanent(format!(
                        "fb-embed rejected {} line {}: missing chunk_id",
                        rejected_path.display(),
                        lineno + 1
                    ))
                })?
                .to_string();
            // VERBATIM reason passthrough (G10).
            let reason = v
                .get("reason")
                .and_then(|r| r.as_str())
                .unwrap_or("")
                .to_string();
            if map
                .insert(
                    chunk_id.clone(),
                    ProviderRejection { chunk_id, reason },
                )
                .is_some()
            {
                return Err(permanent(format!(
                    "fb-embed rejected {} line {}: duplicate chunk_id",
                    rejected_path.display(),
                    lineno + 1
                )));
            }
        }
        Ok(map)
    }

    /// Append the raw lines of `src` to `dst` (byte-preserving).
    /// A missing `src` appends nothing. Bounded (C2): `src` is a
    /// per-call provider output file.
    fn append_file(src: &Path, dst: &Path, limit: u64) -> Result<(), ProviderError> {
        use std::io::Write;
        let raw = match read_file_capped(src, limit) {
            Ok(b) => b,
            Err(BoundedReadError::Io { source, .. })
                if source.kind() == std::io::ErrorKind::NotFound =>
            {
                return Ok(())
            }
            Err(e) => return Err(e.into()),
        };
        if raw.is_empty() {
            return Ok(());
        }
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dst)
            .map_err(|e| {
                permanent(format!(
                    "cannot append to run output {}: {}",
                    dst.display(),
                    e
                ))
            })?;
        f.write_all(&raw).map_err(|e| {
            permanent(format!(
                "cannot append to run output {}: {}",
                dst.display(),
                e
            ))
        })?;
        Ok(())
    }
}

impl EmbedProvider for FbEmbedProvider {
    fn provider_id(&self) -> &str {
        self.provider.as_cli_arg()
    }

    fn model_id(&self) -> &str {
        self.model
    }

    fn embed_batch(&self, items: &[EmbedRequest]) -> Result<BatchOutcome, ProviderError> {
        // Empty batch is a no-op without spawning.
        if items.is_empty() {
            return Ok(BatchOutcome {
                embedded: Vec::new(),
                rejected: Vec::new(),
                routed_away: Vec::new(),
            });
        }

        // The checkpoint lock is held for the whole call: filter, spawn,
        // parse, accumulate, record. Concurrent embed_batch calls
        // serialize on it (they would contend on the provider API
        // anyway); this keeps the skip file and the run output
        // consistent without a second lock.
        let mut checkpoint = self
            .checkpoint
            .lock()
            .map_err(|_| permanent("fb-embed checkpoint lock poisoned"))?;

        // Filter done ids (CONTRACT: they produce NO outcome rows).
        let all_ids: Vec<String> = items.iter().map(|i| i.chunk_id.clone()).collect();
        let new_ids = checkpoint.filter_new(&all_ids);
        if new_ids.is_empty() {
            return Ok(BatchOutcome {
                embedded: Vec::new(),
                rejected: Vec::new(),
                routed_away: Vec::new(),
            });
        }
        let new_set: HashSet<&str> = new_ids.iter().map(|s| s.as_str()).collect();
        let new_items: Vec<&EmbedRequest> = items
            .iter()
            .filter(|i| new_set.contains(i.chunk_id.as_str()))
            .collect();

        let seq = self.call_seq.fetch_add(1, Ordering::SeqCst);
        let in_path = checkpoint.call_input_path(&self.scratch_dir, seq);
        let out_path = checkpoint.call_out_path(&self.scratch_dir, seq);
        let model_path = checkpoint.call_model_path(&self.scratch_dir, seq);
        // PATH RULE: rejected file is ALWAYS `<out>.rejected.jsonl`.
        let rejected_path = Self::rejected_path(&out_path);

        // Write input JSONL: one {"chunk_id","text"} line per NEW item.
        let mut input_buf = String::new();
        for item in &new_items {
            let line = serde_json::json!({
                "chunk_id": item.chunk_id,
                "text": item.text,
            });
            input_buf.push_str(&serde_json::to_string(&line).map_err(|e| {
                permanent(format!("serialize input line: {e}"))
            })?);
            input_buf.push('\n');
        }
        std::fs::write(&in_path, input_buf.as_bytes()).map_err(|e| {
            permanent(format!(
                "cannot write fb-embed input {}: {}",
                in_path.display(),
                e
            ))
        })?;

        // Positional invocation (see build_invocation docs).
        let argv = checkpoint.build_invocation(
            self.provider,
            &in_path,
            &out_path,
            &model_path,
            self.batch_size,
            self.pace_secs,
        );
        let mut cmd = Command::new(&self.binary);
        cmd.args(&argv);
        // Env passthrough for the child only — set on the Command, never
        // process-global.
        cmd.env("FB_EMBED_WORKERS", self.workers.to_string());

        let output = capture_output_bounded(
            &mut cmd,
            self.max_provider_bytes,
            &format!("fb-embed {}", self.binary.display()),
        )
        .map_err(|e| match e {
            // Bounded (C2): the child's stdout/stderr are provider
            // output; Command::output() would buffer them unbounded.
            // A flooding child fails with the named error, never OOMs.
            BoundedReadError::TooLarge { .. } => ProviderError::from(e),
            other => ProviderError::Retryable {
                status: None,
                detail: format!(
                    "failed to spawn fb-embed binary {}: {}",
                    self.binary.display(),
                    other
                ),
            },
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            return Err(classify_subprocess_failure(
                self.provider,
                output.status.code(),
                &stderr,
            ));
        }

        // Exit 0 but unreadable output -> Permanent.
        let out_map = Self::parse_out_file(&out_path, self.model, self.max_provider_bytes)?;
        let rejected_map = Self::parse_rejected_file(&rejected_path, self.max_provider_bytes)?;

        // Set-equality check over SUBMITTED ids only: every submitted
        // chunk embedded or rejected, no unrequested chunk. Mismatch ->
        // Permanent ("a broken provider client, not a per-chunk failure").
        let requested: HashSet<&str> =
            new_items.iter().map(|i| i.chunk_id.as_str()).collect();
        let mut seen: HashSet<&str> = HashSet::new();
        for id in out_map.keys() {
            if !requested.contains(id.as_str()) {
                return Err(permanent(format!(
                    "fb-embed returned unrequested chunk_id {id:?} (broken provider client, not a per-chunk failure)"
                )));
            }
            if !seen.insert(id.as_str()) {
                return Err(permanent(format!(
                    "fb-embed returned duplicate chunk_id {id:?} (broken provider client, not a per-chunk failure)"
                )));
            }
        }
        for id in rejected_map.keys() {
            if !requested.contains(id.as_str()) {
                return Err(permanent(format!(
                    "fb-embed rejected unrequested chunk_id {id:?} (broken provider client, not a per-chunk failure)"
                )));
            }
            if !seen.insert(id.as_str()) {
                return Err(permanent(format!(
                    "fb-embed chunk_id {id:?} both embedded and rejected (broken provider client, not a per-chunk failure)"
                )));
            }
        }
        for item in &new_items {
            if !seen.contains(item.chunk_id.as_str()) {
                return Err(permanent(format!(
                    "fb-embed omitted chunk_id {:?} (broken provider client, not a per-chunk failure)",
                    item.chunk_id
                )));
            }
        }

        // Verify per-call model.json dims against every returned vector.
        let dims = Self::read_model_dims(&model_path, self.max_provider_bytes)?;
        for emb in out_map.values() {
            if emb.vector.len() != dims {
                return Err(permanent(format!(
                    "fb-embed vector for chunk_id {:?} has length {} but model.json dims is {}",
                    emb.chunk_id,
                    emb.vector.len(),
                    dims
                )));
            }
        }

        // Accumulate into the run artifacts BEFORE recording in the
        // checkpoint: the skip file says "done" only once the vectors
        // are durably in run_out_path.
        let run_out = checkpoint.run_out_path.clone();
        let run_rejected = Self::rejected_path(&run_out);
        Self::append_file(&out_path, &run_out, self.max_provider_bytes)?;
        Self::append_file(&rejected_path, &run_rejected, self.max_provider_bytes)?;

        // Record ids in the checkpoint (appends to the skip file).
        let embedded_ids: Vec<String> = out_map.keys().cloned().collect();
        let rejected_ids: Vec<String> = rejected_map.keys().cloned().collect();
        checkpoint.record_embedded(&embedded_ids)?;
        checkpoint.record_rejected(&rejected_ids)?;

        // Preserve request order in `embedded` (downstream receipt
        // hashing is order-sensitive).
        let mut embedded: Vec<EmbedResponse> = Vec::with_capacity(out_map.len());
        let mut rejected: Vec<ProviderRejection> = Vec::with_capacity(rejected_map.len());
        for item in &new_items {
            if let Some(emb) = out_map.get(&item.chunk_id) {
                embedded.push(emb.clone());
            } else if let Some(rej) = rejected_map.get(&item.chunk_id) {
                rejected.push(rej.clone());
            }
        }

        Ok(BatchOutcome { embedded, rejected, routed_away: Vec::new() })
    }
}

// ---------------------------------------------------------------------------
// FbEmbedProviderOrganelle: the organelle unit struct (renamed from the
// bare `FbEmbedProvider` marker — the field-bearing provider now owns
// that name, parallel to FB6's CfProxyProviderOrganelle).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FbEmbedProviderOrganelle;

impl Organelle for FbEmbedProviderOrganelle {
    fn name(&self) -> &str {
        "fb-embed-provider"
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
        vec![TypeRef::new(Layer::Global, "FbEmbedProvider")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        // The organelle unit struct carries no configuration; the actual
        // provider work is done by FbEmbedProvider. This execute() is a
        // thin membrane: it validates the input shape and emits a marker
        // TypedValue describing the provider. The etl-embed integration
        // wires FbEmbedProvider directly for real embedding work.
        let text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let out = serde_json::json!({
            "provider": "fb-embed",
            "request": text,
        });
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "FbEmbedProvider"),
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
    use std::io::Write;
    use std::os::unix::fs::PermissionsExt;

    fn write_stub(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(body.as_bytes()).unwrap();
        drop(f);
        let mut perms = std::fs::metadata(&path).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).unwrap();
        path
    }

    fn make_cfg() -> FallbackProviderConfig {
        FallbackProviderConfig {
            provider: FallbackProviderKind::Gemini,
            batch_size: 4,
            pace_secs: 0,
            workers: 2,
            input_type: "passage".to_string(),
            max_provider_bytes: DEFAULT_MAX_PROVIDER_BYTES,
        }
    }

    fn make_cfg_for(kind: FallbackProviderKind) -> FallbackProviderConfig {
        FallbackProviderConfig::live_defaults(kind)
    }

    // Strict parsing (C6): unknown keys error at parse time, missing
    // required fields error, and a valid document parses (with
    // `max_provider_bytes` defaulted when omitted).

    fn valid_fallback_json() -> serde_json::Value {
        serde_json::json!({
            "provider": "Gemini",
            "batch_size": 4,
            "pace_secs": 0,
            "workers": 2,
            "input_type": "passage"
        })
    }

    #[test]
    fn fallback_config_strict_parse() {
        let cfg: FallbackProviderConfig =
            serde_json::from_value(valid_fallback_json()).expect("valid config parses");
        assert_eq!(cfg.provider, FallbackProviderKind::Gemini);
        assert_eq!(cfg.max_provider_bytes, DEFAULT_MAX_PROVIDER_BYTES);
    }

    #[test]
    fn fallback_config_rejects_unknown_key() {
        let mut v = valid_fallback_json();
        v["provder"] = serde_json::json!("Gemini");
        let err = serde_json::from_value::<FallbackProviderConfig>(v).unwrap_err();
        assert!(err.to_string().contains("unknown field"), "got: {err}");
    }

    #[test]
    fn fallback_config_rejects_missing_field() {
        let mut v = valid_fallback_json();
        v.as_object_mut().unwrap().remove("workers");
        let err = serde_json::from_value::<FallbackProviderConfig>(v).unwrap_err();
        assert!(err.to_string().contains("missing field"), "got: {err}");
    }

    fn make_items() -> Vec<EmbedRequest> {
        vec![
            EmbedRequest {
                chunk_id: "c0".to_string(),
                text: "hello".to_string(),
            },
            EmbedRequest {
                chunk_id: "c1".to_string(),
                text: "world".to_string(),
            },
        ]
    }

    fn make_provider(dir: &Path, stub: &PathBuf, cfg: FallbackProviderConfig) -> FbEmbedProvider {
        let scratch = dir.join("scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        FbEmbedProvider::new(
            stub.clone(),
            scratch,
            dir.join("run-out.jsonl"),
            cfg,
        )
        .unwrap()
    }

    // Stub that reads the input JSONL, writes an output JSONL with 3-dim
    // vectors under the "embedding" key (what the REAL fb-embed emits),
    // writes model.json at $4, writes an empty rejected file at
    // `<out>.rejected.jsonl`, and captures argv to `<scratch>/argv.txt`.
    const STUB_OK: &str = r#"#!/bin/sh
set -e
PROVIDER="$1"
IN="$2"
OUT="$3"
MODEL_JSON="$4"
shift 4
SCRATCH_DIR="$(dirname "$IN")"
printf '%s\n' "$PROVIDER" "$IN" "$OUT" "$MODEL_JSON" "$@" > "$SCRATCH_DIR/argv.txt"
printf '{"provider":"%s","model":"gemini-embedding-001","dims":3}' "$PROVIDER" > "$MODEL_JSON"
: > "$OUT"
: > "$OUT.rejected.jsonl"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(printf '%s' "$line" | sed -n 's/.*"chunk_id":"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","model":"gemini-embedding-001","embedding":[0.1,0.2,0.3]}\n' "$CID" >> "$OUT"
done < "$IN"
"#;

    // Stub that rejects every chunk with a verbatim 400 reason.
    const STUB_REJECT_400: &str = r#"#!/bin/sh
set -e
IN="$2"
OUT="$3"
MODEL_JSON="$4"
printf '{"provider":"gemini","model":"gemini-embedding-001","dims":3}' > "$MODEL_JSON"
: > "$OUT"
: > "$OUT.rejected.jsonl"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(printf '%s' "$line" | sed -n 's/.*"chunk_id":"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","reason":"HTTP 400 rejected by gemini-embedding-001: bad request body"}\n' "$CID" >> "$OUT.rejected.jsonl"
done < "$IN"
"#;

    // Stub that exits nonzero (retryable).
    const STUB_EXIT_1: &str = r#"#!/bin/sh
echo "transient failure" >&2
exit 1
"#;

    // Stub that exits 2 (configuration error -> Permanent).
    const STUB_EXIT_2: &str = r#"#!/bin/sh
echo "unknown provider" >&2
exit 2
"#;

    // Stub that exits 1 with a 429 on stderr (quota classification).
    const STUB_EXIT_429: &str = r#"#!/bin/sh
echo "[fb_embed] attempt 6: HTTP 429 Too Many Requests" >&2
exit 1
"#;

    // Stub that writes an oversized output file (C2): 4 KiB of padding
    // where the test cap is 1 KiB. The provider must fail cleanly with
    // ResponseTooLarge, never OOM.
    const STUB_OVERSIZED_OUT: &str = r#"#!/bin/sh
set -e
OUT="$3"
MODEL_JSON="$4"
printf '{"provider":"gemini","model":"gemini-embedding-001","dims":3}' > "$MODEL_JSON"
: > "$OUT.rejected.jsonl"
head -c 4096 /dev/zero | tr '\0' 'x' > "$OUT"
"#;

    // Stub that floods stderr forever (C2): the bounded capture must
    // kill it and fail cleanly instead of buffering forever.
    const STUB_FLOOD_STDERR: &str = r#"#!/bin/sh
yes "flooding stderr" | head -c 100000 >&2
exit 0
"#;

    // Stub that omits one chunk (set-equality failure).
    const STUB_OMIT: &str = r#"#!/bin/sh
set -e
IN="$2"
OUT="$3"
MODEL_JSON="$4"
printf '{"provider":"gemini","model":"gemini-embedding-001","dims":3}' > "$MODEL_JSON"
: > "$OUT"
: > "$OUT.rejected.jsonl"
FIRST=1
while IFS= read -r line; do
  [ -z "$line" ] && continue
  if [ "$FIRST" = "1" ]; then FIRST=0; continue; fi
  CID=$(printf '%s' "$line" | sed -n 's/.*"chunk_id":"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","model":"gemini-embedding-001","embedding":[0.1,0.2,0.3]}\n' "$CID" >> "$OUT"
done < "$IN"
"#;

    // Stub that returns an unexpected chunk.
    const STUB_UNEXPECTED: &str = r#"#!/bin/sh
set -e
IN="$2"
OUT="$3"
MODEL_JSON="$4"
printf '{"provider":"gemini","model":"gemini-embedding-001","dims":3}' > "$MODEL_JSON"
: > "$OUT"
: > "$OUT.rejected.jsonl"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(printf '%s' "$line" | sed -n 's/.*"chunk_id":"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","model":"gemini-embedding-001","embedding":[0.1,0.2,0.3]}\n' "$CID" >> "$OUT"
done < "$IN"
printf '{"chunk_id":"bogus","model":"gemini-embedding-001","embedding":[0.1,0.2,0.3]}\n' >> "$OUT"
"#;

    // Stub that returns wrong-dim vectors.
    const STUB_WRONG_DIMS: &str = r#"#!/bin/sh
set -e
IN="$2"
OUT="$3"
MODEL_JSON="$4"
printf '{"provider":"gemini","model":"gemini-embedding-001","dims":3}' > "$MODEL_JSON"
: > "$OUT"
: > "$OUT.rejected.jsonl"
while IFS= read -r line; do
  [ -z "$line" ] && continue
  CID=$(printf '%s' "$line" | sed -n 's/.*"chunk_id":"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","model":"gemini-embedding-001","embedding":[0.1,0.2]}\n' "$CID" >> "$OUT"
done < "$IN"
"#;

    fn tmpdir(tag: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "fb-provider-test-{}-{}-{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    #[test]
    fn membrane_smoke() {
        let o = FbEmbedProviderOrganelle;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn live_defaults_and_validate() {
        let gemini = FallbackProviderConfig::live_defaults(FallbackProviderKind::Gemini);
        assert_eq!((gemini.batch_size, gemini.pace_secs, gemini.input_type.as_str()), (32, 4, "passage"));
        let mistral = FallbackProviderConfig::live_defaults(FallbackProviderKind::Mistral);
        assert_eq!((mistral.batch_size, mistral.pace_secs, mistral.input_type.as_str()), (32, 2, "passage"));
        let cohere = FallbackProviderConfig::live_defaults(FallbackProviderKind::Cohere);
        assert_eq!((cohere.batch_size, cohere.pace_secs, cohere.input_type.as_str()), (96, 3, "search_document"));
        assert!(gemini.validate().is_ok());
        let mut bad = gemini.clone();
        bad.batch_size = 0;
        assert!(bad.validate().unwrap_err().contains("batch_size"));
        bad.batch_size = 32;
        bad.workers = 0;
        assert!(bad.validate().unwrap_err().contains("workers"));
        bad.workers = 1;
        bad.input_type = String::new();
        assert!(bad.validate().unwrap_err().contains("input_type"));
    }

    #[test]
    fn stub_round_trip_ok_and_argv() {
        let dir = tmpdir("ok");
        let stub = write_stub(&dir, "fb-embed", STUB_OK);
        let p = make_provider(&dir, &stub, make_cfg());
        let res = p.embed_batch(&make_items()).unwrap();
        assert_eq!(res.embedded.len(), 2);
        assert_eq!(res.rejected.len(), 0);
        assert_eq!(res.embedded[0].chunk_id, "c0");
        assert_eq!(res.embedded[1].chunk_id, "c1");
        assert_eq!(res.embedded[0].vector.len(), 3);
        assert_eq!(res.embedded[0].dimensions, 3);
        assert_eq!(res.embedded[0].model, "gemini-embedding-001");

        // Assert exact CLI argv captured by the stub: positional, with
        // per-call model.json and the run skip file.
        let argv = std::fs::read_to_string(dir.join("scratch").join("argv.txt")).unwrap();
        let lines: Vec<&str> = argv.lines().collect();
        assert_eq!(lines[0], "gemini");
        assert!(lines[1].ends_with("fb-embed-0-in.jsonl"), "{}", lines[1]);
        assert!(lines[2].ends_with("fb-embed-0-out.jsonl"), "{}", lines[2]);
        assert!(lines[3].ends_with("fb-embed-0-model.json"), "{}", lines[3]);
        assert_eq!(lines[4], "--skip");
        assert!(lines[5].ends_with("fb-run-run-out-done.jsonl"), "{}", lines[5]);
        assert_eq!(lines[6], "--batch");
        assert_eq!(lines[7], "4");
        assert_eq!(lines[8], "--pace");
        assert_eq!(lines[9], "0");

        // Run output accumulated.
        let run_out = std::fs::read_to_string(dir.join("run-out.jsonl")).unwrap();
        assert_eq!(run_out.lines().count(), 2);
        assert!(run_out.contains("\"embedding\":[0.1,0.2,0.3]"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stub_rejection_400_verbatim() {
        let dir = tmpdir("rej400");
        let stub = write_stub(&dir, "fb-embed", STUB_REJECT_400);
        let p = make_provider(&dir, &stub, make_cfg());
        let res = p.embed_batch(&make_items()).unwrap();
        assert_eq!(res.embedded.len(), 0);
        assert_eq!(res.rejected.len(), 2);
        for r in &res.rejected {
            assert!(r.reason.contains("400"), "reason must contain 400: {}", r.reason);
            assert!(!r.reason.contains("422"), "reason must NOT contain 422: {}", r.reason);
        }
        // Rejects accumulated into run_out.rejected.jsonl.
        let rej = std::fs::read_to_string(dir.join("run-out.jsonl.rejected.jsonl")).unwrap();
        assert_eq!(rej.lines().count(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stub_nonzero_exit_retryable() {
        let dir = tmpdir("exit1");
        let stub = write_stub(&dir, "fb-embed", STUB_EXIT_1);
        let p = make_provider(&dir, &stub, make_cfg());
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Retryable { .. }) => {}
            other => panic!("expected Retryable, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stub_exit_2_permanent() {
        let dir = tmpdir("exit2");
        let stub = write_stub(&dir, "fb-embed", STUB_EXIT_2);
        let p = make_provider(&dir, &stub, make_cfg());
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Permanent { .. }) => {}
            other => panic!("expected Permanent, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn oversized_provider_output_fails_cleanly() {
        // REQUIRED (C2): a provider returning more than the cap fails
        // with the named ResponseTooLarge error, not a crash and not
        // an OOM. The stub writes 4 KiB; the cap is 1 KiB.
        let dir = tmpdir("oversized-out");
        let stub = write_stub(&dir, "fb-embed", STUB_OVERSIZED_OUT);
        let mut cfg = make_cfg();
        cfg.max_provider_bytes = 1024;
        let p = make_provider(&dir, &stub, cfg);
        match p.embed_batch(&make_items()) {
            Err(ProviderError::ResponseTooLarge { what, limit }) => {
                assert_eq!(limit, 1024);
                assert!(what.contains("out.jsonl"), "what names the file: {what}");
            }
            other => panic!("expected ResponseTooLarge, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flooding_child_stderr_fails_cleanly() {
        // C2: a child flooding stderr is killed at the cap and fails
        // with the named error instead of buffering forever.
        let dir = tmpdir("flood-stderr");
        let stub = write_stub(&dir, "fb-embed", STUB_FLOOD_STDERR);
        let mut cfg = make_cfg();
        cfg.max_provider_bytes = 1024;
        let p = make_provider(&dir, &stub, cfg);
        assert!(matches!(
            p.embed_batch(&make_items()),
            Err(ProviderError::ResponseTooLarge { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_read_stderr_classifies_permanent_not_retryable() {
        // C2: a TooLarge failure inside the binary must not be
        // retried, and must not be misread as a 429/400 by the
        // substring classifier.
        let err = classify_subprocess_failure(
            FallbackProviderKind::Gemini,
            Some(1),
            "[fb_embed] FATAL: bounded read: provider response exceeds the 67108864-byte bounded-read limit",
        );
        assert!(matches!(err, ProviderError::Permanent { .. }));
    }

    #[test]
    fn mistral_429_is_quota_exhausted_gemini_429_is_retryable() {
        // Mistral: 429 is the plan cap.
        let dir = tmpdir("q429m");
        let stub = write_stub(&dir, "fb-embed", STUB_EXIT_429);
        let p = make_provider(&dir, &stub, make_cfg_for(FallbackProviderKind::Mistral));
        match p.embed_batch(&make_items()) {
            Err(ProviderError::QuotaExhausted { provider, status, .. }) => {
                assert_eq!(provider, "mistral");
                assert_eq!(status, Some(429));
            }
            other => panic!("expected QuotaExhausted for mistral, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);

        // Cohere: same.
        let dir = tmpdir("q429c");
        let stub = write_stub(&dir, "fb-embed", STUB_EXIT_429);
        let p = make_provider(&dir, &stub, make_cfg_for(FallbackProviderKind::Cohere));
        assert!(matches!(
            p.embed_batch(&make_items()),
            Err(ProviderError::QuotaExhausted { .. })
        ));
        let _ = std::fs::remove_dir_all(&dir);

        // Gemini: 429 is transient (retried internally by fb-embed).
        let dir = tmpdir("q429g");
        let stub = write_stub(&dir, "fb-embed", STUB_EXIT_429);
        let p = make_provider(&dir, &stub, make_cfg_for(FallbackProviderKind::Gemini));
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Retryable { status, .. }) => assert_eq!(status, Some(429)),
            other => panic!("expected Retryable for gemini, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn classify_subprocess_failure_unit() {
        // Exit 2 always Permanent regardless of provider.
        assert!(matches!(
            classify_subprocess_failure(FallbackProviderKind::Mistral, Some(2), "HTTP 429"),
            ProviderError::Permanent { .. }
        ));
        // No 429 in stderr -> Retryable even for mistral.
        assert!(matches!(
            classify_subprocess_failure(FallbackProviderKind::Mistral, Some(1), "boom"),
            ProviderError::Retryable { .. }
        ));
        // Signal-terminated (no code) -> Retryable.
        assert!(matches!(
            classify_subprocess_failure(FallbackProviderKind::Gemini, None, ""),
            ProviderError::Retryable { .. }
        ));
    }

    #[test]
    fn classify_subprocess_failure_scrubs_seeded_secrets() {
        let sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let stderr = format!("fb-embed FATAL: HTTP 500 after 6 attempts: upstream echoed {sk}");
        let err = classify_subprocess_failure(FallbackProviderKind::Mistral, Some(1), &stderr);
        let shown = err.to_string();
        assert!(!shown.contains(sk), "secret survived in {shown:?}");
        assert!(shown.contains(etl_scrub::REDACTED), "no redaction: {shown:?}");
        // Classification still works on the scrubbed text.
        assert!(matches!(err, ProviderError::Retryable { .. }));
    }

    #[test]
    fn empty_batch_no_op() {
        let dir = tmpdir("empty");
        // Point at a nonexistent binary: empty batch must not spawn.
        let p = FbEmbedProvider::new(
            dir.join("does-not-exist"),
            dir.clone(),
            dir.join("run-out.jsonl"),
            make_cfg(),
        )
        .unwrap();
        let res = p.embed_batch(&[]).unwrap();
        assert!(res.embedded.is_empty());
        assert!(res.rejected.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn from_env_requires_fb_embed_bin() {
        let saved = std::env::var("FB_EMBED_BIN").ok();
        std::env::remove_var("FB_EMBED_BIN");
        let dir = tmpdir("env");
        let res = FbEmbedProvider::from_env(
            dir.clone(),
            dir.join("run-out.jsonl"),
            make_cfg(),
        );
        assert!(res.is_err());
        if let Some(v) = saved {
            std::env::set_var("FB_EMBED_BIN", v);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_equality_missing_chunk_permanent() {
        let dir = tmpdir("omit");
        let stub = write_stub(&dir, "fb-embed", STUB_OMIT);
        let p = make_provider(&dir, &stub, make_cfg());
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Permanent { .. }) => {}
            other => panic!("expected Permanent, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn set_equality_unexpected_chunk_permanent() {
        let dir = tmpdir("unexpected");
        let stub = write_stub(&dir, "fb-embed", STUB_UNEXPECTED);
        let p = make_provider(&dir, &stub, make_cfg());
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Permanent { .. }) => {}
            other => panic!("expected Permanent, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_json_dims_mismatch_permanent() {
        let dir = tmpdir("dims");
        let stub = write_stub(&dir, "fb-embed", STUB_WRONG_DIMS);
        let p = make_provider(&dir, &stub, make_cfg());
        match p.embed_batch(&make_items()) {
            Err(ProviderError::Permanent { .. }) => {}
            other => panic!("expected Permanent, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn order_preservation() {
        let dir = tmpdir("order");
        let stub = write_stub(&dir, "fb-embed", STUB_OK);
        let p = make_provider(&dir, &stub, make_cfg());
        let items = vec![
            EmbedRequest { chunk_id: "z".to_string(), text: "z".to_string() },
            EmbedRequest { chunk_id: "a".to_string(), text: "a".to_string() },
            EmbedRequest { chunk_id: "m".to_string(), text: "m".to_string() },
        ];
        let res = p.embed_batch(&items).unwrap();
        let ids: Vec<&str> = res.embedded.iter().map(|e| e.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["z", "a", "m"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn provider_and_model_ids() {
        let dir = tmpdir("ids");
        let p = FbEmbedProvider::new(
            dir.join("bin"),
            dir.clone(),
            dir.join("run-out.jsonl"),
            make_cfg_for(FallbackProviderKind::Mistral),
        )
        .unwrap();
        assert_eq!(p.provider_id(), "mistral");
        assert_eq!(p.model_id(), "mistral-embed");
        assert_eq!(p.recommended_max_attempts(), 1);
        assert_eq!(p.input_type(), "passage");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn second_call_filters_done_ids_and_accumulates_run_out() {
        let dir = tmpdir("two-calls");
        let stub = write_stub(&dir, "fb-embed", STUB_OK);
        let p = make_provider(&dir, &stub, make_cfg());
        let first = p.embed_batch(&make_items()).unwrap();
        assert_eq!(first.embedded.len(), 2);

        // Second call: c1 already done, c2 is new. Only c2 is submitted
        // (the stub writes one line per input line); c1 gets NO row.
        let second_items = vec![
            EmbedRequest { chunk_id: "c1".to_string(), text: "world".to_string() },
            EmbedRequest { chunk_id: "c2".to_string(), text: "again".to_string() },
        ];
        let second = p.embed_batch(&second_items).unwrap();
        assert_eq!(second.embedded.len(), 1);
        assert_eq!(second.embedded[0].chunk_id, "c2");

        // Run output accumulated both calls: 3 lines total.
        let run_out = std::fs::read_to_string(dir.join("run-out.jsonl")).unwrap();
        assert_eq!(run_out.lines().count(), 3);

        // Skip file has c0, c1, c2 exactly once each.
        let skip = std::fs::read_to_string(p.run_skip_path()).unwrap();
        let mut seen = BTreeSet::new();
        for line in skip.lines() {
            let e: SkipEntry = serde_json::from_str(line).unwrap();
            assert!(seen.insert(e.chunk_id.clone()), "duplicate id {}", e.chunk_id);
        }
        assert_eq!(seen.len(), 3);

        // Third call with ONLY done ids: no spawn, no rows.
        let third = p.embed_batch(&make_items()).unwrap();
        assert!(third.embedded.is_empty());
        assert!(third.rejected.is_empty());
        // Run output unchanged (no resubmission).
        let run_out = std::fs::read_to_string(dir.join("run-out.jsonl")).unwrap();
        assert_eq!(run_out.lines().count(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fresh_provider_resumes_from_skip_file() {
        let dir = tmpdir("resume");
        let stub = write_stub(&dir, "fb-embed", STUB_OK);
        let p = make_provider(&dir, &stub, make_cfg());
        p.embed_batch(&make_items()).unwrap();
        drop(p);
        // Fresh provider over the same scratch + run-out: c0/c1 done.
        let p2 = make_provider(&dir, &stub, make_cfg());
        let res = p2.embed_batch(&make_items()).unwrap();
        assert!(res.embedded.is_empty(), "done ids must not resubmit");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn positional_invocation_shape() {
        let dir = tmpdir("invocation");
        let state = RunScopedCheckpointState::new("r5", &dir, dir.join("run-out.jsonl")).unwrap();
        let input = state.call_input_path(&dir, 7);
        let out = state.call_out_path(&dir, 7);
        let model = state.call_model_path(&dir, 7);
        let argv = state.build_invocation(
            FallbackProviderKind::Gemini,
            &input,
            &out,
            &model,
            32,
            4,
        );
        // Positional: provider, in, out, model, --skip, skip, --batch, --pace.
        assert_eq!(argv[0], "gemini");
        assert!(argv[1].ends_with("fb-embed-7-in.jsonl"));
        assert!(argv[2].ends_with("fb-embed-7-out.jsonl"));
        assert!(argv[3].ends_with("fb-embed-7-model.json"));
        assert_eq!(argv[4], "--skip");
        assert!(argv[5].ends_with("fb-run-r5-done.jsonl"));
        assert_eq!(argv[6], "--batch");
        assert_eq!(argv[7], "32");
        assert_eq!(argv[8], "--pace");
        assert_eq!(argv[9], "4");
        // No flag-style --input/--out/--model/--seq anywhere.
        assert!(!argv.iter().any(|a| a == "--input" || a == "--out" || a == "--model" || a == "--seq"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
