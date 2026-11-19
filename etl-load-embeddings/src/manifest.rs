//! Boundary manifest (FB7-U1 shapes + FB7-U2 writer/verifier, reconciled).
//!
//! The manifest maps each embed6 output file to its per-model line ranges.
//! It is a RUNTIME artifact, re-derived at load time — never committed as a
//! fixture (NVIDIA totals are now 92,477, was 53,389; the frozen pre-refire N
//! per shard 2502/1374/2695/1853/1886/1535 is UNCHANGED and is the
//! cross-check, not the total).
//!
//! Canonical shapes (FB7-U1, 0-indexed half-open, u64; BTreeMap for
//! deterministic serialization — U1's HashMap would serialize
//! non-deterministically):
//!   - [`ModelRange`] { model, config, dims, line_start inclusive,
//!     line_end exclusive } — U1's ModelRange + U2's RangeEntry unified.
//!   - [`FileBoundary`] { sha256, total_lines, ranges } (frozen files).
//!   - [`GrowingFileEntry`] (fallback files: single model, growing).
//!   - [`BoundaryManifest`] { version u32, derived_from, files,
//!     fallback_files } — U1's shapes + U2's `derived_from` +
//!     fallback map.
//!
//! RECONCILIATION vs the factory units:
//!   - FB7-U3's THIRD manifest variant (i64 line numbers, version String "1")
//!     is DROPPED; the audit is adapted to these canonical shapes.
//!   - FB8-U4's 1-based-INCLUSIVE ModelRange (start_line/end_line) is DROPPED
//!     — this is the 1-based-inclusive shape the brief misattributed to
//!     FB7-U3. The canonical range is 0-indexed half-open everywhere.
//!   - FB7-U2's writer read ENTIRE files into memory (fs::read) and checked
//!     totals against the STALE pre-refire FROZEN_TABLE. The integrated
//!     derivation ([`derive_boundary_manifest`]) streams (BufReader + streaming
//!     sha256) and RE-DERIVES totals at load time; only the frozen N per shard
//!     is checked.
//!   - FB7-U2's fallback entries had THREE bugs: dims always 2048 (wrong for
//!     gemini 3072d / mistral+cohere 1024d), config using the derived model
//!     for the entry but the HINT for the range (inconsistent when they
//!     differ), and config always /passage/float32 (cohere needs
//!     /search_document/float32). All three now come from the canonical
//!     provider table per derived model.
//!   - FB7-U2's FALLBACK_FILES list is STALE (missing out3/out4/out5) and the
//!     frozen files are named `embed6_out<N>.jsonl.tmp`, not
//!     `embed6_shard<N>.tmp`. NO hardcoded file lists: the caller passes
//!     explicit paths; [`classify_embed6_file`] classifies by basename.
//!   - FB7-U2's verifier did NOT verify fallback entries. The integrated
//!     verifier checks fallback models (first-row model == entry model);
//!     sha/total are NOT checked for growing files (they go stale by design).

use crate::config::{lookup_provider_by_model, sha256_hex};
use etl_bounded_io::{
    capped_lines, read_file_to_string_capped, read_line_capped, BoundedReadError,
    DEFAULT_MAX_PROVIDER_BYTES,
};
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::BufReader;
use std::path::{Path, PathBuf};

/// Frozen pre-refire N per shard (ledger 14924; UNCHANGED by the refire).
/// Shard N's first N lines are nemotron-3.5 rows; the rest are nemotron-3.
pub const FROZEN_N: [u64; 6] = [2502, 1374, 2695, 1853, 1886, 1535];

pub const MODEL_A: &str = "nvidia/nemotron-3.5-embed-1b";
pub const MODEL_B: &str = "nvidia/nemotron-3-embed-1b";
pub const CONFIG_A: &str = "nemotron-3.5-embed-1b/passage/float32";
pub const CONFIG_B: &str = "nemotron-3-embed-1b/passage/float32";
pub const DIMS_NVIDIA: u64 = 2048;

/// Where the manifest's numbers came from (FB7-U2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DerivedFrom {
    pub frozen_counts_source: String,
    pub totals_source: String,
    pub model_strings_source: String,
}

/// One model range: 0-indexed, half-open [line_start, line_end).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelRange {
    pub model: String,
    pub config: String,
    pub dims: u64,
    pub line_start: u64,
    pub line_end: u64,
}

/// A frozen file's boundary (sha + total + ranges).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileBoundary {
    pub sha256: String,
    pub total_lines: u64,
    pub ranges: Vec<ModelRange>,
}

/// A fallback (growing) file's entry. `model`/`config`/`dims` are the
/// FIRST segment's model (nominal — the entry's identity for single-model
/// files); `ranges` are authoritative for per-line resolution and may
/// hold several segments for a mixed file (WO-FB9-U3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GrowingFileEntry {
    pub model: String,
    pub config: String,
    pub dims: u64,
    pub total_lines: u64,
    pub growing_file: bool,
    pub ranges: Vec<ModelRange>,
}

/// The boundary manifest: frozen files + fallback files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryManifest {
    pub version: u32,
    pub derived_from: DerivedFrom,
    pub files: BTreeMap<String, FileBoundary>,
    /// Fallback files (growing, any model mix — one range per segment).
    /// Renamed from `fallback_single_model` in WO-FB9-U3; the old name
    /// is kept as a serde alias so FB7-era manifests still load.
    #[serde(alias = "fallback_single_model")]
    pub fallback_files: BTreeMap<String, GrowingFileEntry>,
}

/// Manifest errors.
#[derive(Debug, thiserror::Error)]
pub enum ManifestError {
    #[error("io: {0} Fix: check the manifest path exists and is readable, then re-run")]
    Io(#[from] std::io::Error),
    #[error("json: {0} Fix: delete the corrupt manifest and regenerate it with the embed step, or fix the JSON by hand")]
    Json(#[from] serde_json::Error),
    #[error("manifest stale: {0} Fix: regenerate the manifest with the embed step (the input files changed since it was written)")]
    Stale(String),
    #[error("mismatch: {0} Fix: regenerate the manifest with the embed step, or re-run the load against the files the manifest was built from")]
    Mismatch(String),
    #[error("missing: {0} Fix: pass an existing --manifest path, or re-run the embed step to produce the manifest")]
    Missing(String),
    #[error("contract violation: {0} Fix: the manifest failed its shipped ODCS contract — regenerate it with the embed step, or fix the named field against etl-schema/contracts/boundary-manifest-v1.yaml")]
    Contract(String),
    #[error("bounded read: {0}")]
    BoundedRead(#[from] BoundedReadError),
}

impl ManifestError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `BoundedRead` delegates to the inner
    /// [`BoundedReadError::suggestion`] — its Display already carries
    /// the inner `Fix: ...`, so no second Fix line is appended here.
    /// All other variants append the same text to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ManifestError::Io(_) => "check the manifest path exists and is readable, then re-run",
            ManifestError::Json(_) => "delete the corrupt manifest and regenerate it with the embed step, or fix the JSON by hand",
            ManifestError::Stale(_) => "regenerate the manifest with the embed step (the input files changed since it was written)",
            ManifestError::Mismatch(_) => "regenerate the manifest with the embed step, or re-run the load against the files the manifest was built from",
            ManifestError::Missing(_) => "pass an existing --manifest path, or re-run the embed step to produce the manifest",
            ManifestError::Contract(_) => "the manifest failed its shipped ODCS contract — regenerate it with the embed step, or fix the named field against etl-schema/contracts/boundary-manifest-v1.yaml",
            ManifestError::BoundedRead(e) => return e.suggestion(),
        })
    }
}

impl From<ManifestError> for crate::config::LoadError {
    fn from(e: ManifestError) -> Self {
        crate::config::LoadError::Manifest(e.to_string())
    }
}

/// Writer result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestWrite {
    pub manifest_path: PathBuf,
    pub files: Vec<String>,
    /// basename -> (total_lines, model_a_rows, model_b_rows)
    pub per_file: BTreeMap<String, (u64, u64, u64)>,
}

/// Per-file verification result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileVerification {
    pub file: String,
    pub total_lines: u64,
    pub model_a_rows: u64,
    pub model_b_rows: u64,
    pub sha256_ok: bool,
    pub boundary_ok: bool,
    pub growing_file: bool,
}

/// Whole-manifest verification result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestVerification {
    pub manifest_sha256: String,
    pub per_file: Vec<FileVerification>,
    pub grand_total_lines: u64,
    pub grand_model_a: u64,
    pub grand_model_b: u64,
}

/// What kind of embed6 file a basename is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Embed6Kind {
    /// `embed6_out<N>.jsonl.tmp` — frozen NVIDIA shard N (0-5).
    Frozen(usize),
    /// `embed6_fb_*.jsonl[.tmp]` — single-model fallback file.
    Fallback,
}

/// Classify an embed6 output file by basename. Returns None for non-embed6
/// files (canonical NVIDIA files, CF outputs, fixtures).
pub fn classify_embed6_file(basename: &str) -> Option<Embed6Kind> {
    if basename.starts_with("embed6_fb_")
        && (basename.ends_with(".jsonl") || basename.ends_with(".jsonl.tmp"))
    {
        return Some(Embed6Kind::Fallback);
    }
    if let Some(rest) = basename.strip_prefix("embed6_out") {
        if let Some(num) = rest.strip_suffix(".jsonl.tmp") {
            if let Ok(n) = num.parse::<usize>() {
                if n < FROZEN_N.len() {
                    return Some(Embed6Kind::Frozen(n));
                }
            }
        }
    }
    None
}

/// Fallback model hint from a fallback basename: the provider token in the
/// name. Unprefixed `embed6_fb_out<N>` files are gemini. The hint is used
/// ONLY when no row in the file carries a model field (per-row is primary).
pub fn fallback_hint(basename: &str) -> Option<&'static str> {
    if basename.contains("mistral") {
        Some("mistral-embed")
    } else if basename.contains("cohere") {
        Some("embed-english-v3.0")
    } else if basename.starts_with("embed6_fb_") {
        Some("gemini-embedding-001")
    } else {
        None
    }
}

/// Extract the per-row "model" field from one JSONL line (None if absent or
/// unparseable).
pub fn row_model(line: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(line).ok()?;
    v.get("model")?.as_str().map(|s| s.to_string())
}

impl FileBoundary {
    /// Validate: ranges ordered, contiguous, starting at 0, covering
    /// [0, total_lines) with no gaps or overlaps (FB7-U1).
    pub fn validate(&self) -> Result<(), ManifestError> {
        let mut expect: u64 = 0;
        for r in &self.ranges {
            if r.line_start != expect {
                return Err(ManifestError::Mismatch(format!(
                    "range for {} starts at {} (expected {})",
                    r.model, r.line_start, expect
                )));
            }
            if r.line_end < r.line_start {
                return Err(ManifestError::Mismatch(format!(
                    "range for {} is inverted: {}..{}",
                    r.model, r.line_start, r.line_end
                )));
            }
            expect = r.line_end;
        }
        if expect != self.total_lines {
            return Err(ManifestError::Mismatch(format!(
                "ranges cover [0, {}) but total_lines is {}",
                expect, self.total_lines
            )));
        }
        Ok(())
    }

    /// The model range covering a 0-based line number (half-open).
    pub fn model_for_line(&self, line: u64) -> Option<&ModelRange> {
        self.ranges
            .iter()
            .find(|r| line >= r.line_start && line < r.line_end)
    }
}

impl BoundaryManifest {
    /// Validate every entry (frozen + fallback).
    pub fn validate(&self) -> Result<(), ManifestError> {
        for (name, f) in &self.files {
            f.validate()
                .map_err(|e| ManifestError::Mismatch(format!("{}: {}", name, e)))?;
        }
        for (name, g) in &self.fallback_files {
            let b = FileBoundary {
                sha256: String::new(),
                total_lines: g.total_lines,
                ranges: g.ranges.clone(),
            };
            b.validate()
                .map_err(|e| ManifestError::Mismatch(format!("{}: {}", name, e)))?;
        }
        Ok(())
    }

    /// The model range covering a 0-based line of a file (by basename).
    /// Checks the frozen map first, then the fallback map.
    pub fn model_for_line(&self, basename: &str, line: u64) -> Option<&ModelRange> {
        if let Some(f) = self.files.get(basename) {
            return f.model_for_line(line);
        }
        if let Some(g) = self.fallback_files.get(basename) {
            return g
                .ranges
                .iter()
                .find(|r| line >= r.line_start && line < r.line_end);
        }
        None
    }

    /// Does this manifest cover this file (by basename)?
    pub fn covers(&self, basename: &str) -> bool {
        self.files.contains_key(basename)
            || self.fallback_files.contains_key(basename)
    }

    /// Load a manifest from a JSON file + validate it. Bounded (C2):
    /// the manifest is a small config file; an oversized one fails
    /// with `BoundedRead`, never OOMs. Contract-first (D2): the JSON
    /// validates against the shipped boundary-manifest contract
    /// BEFORE it deserializes into the struct — a shape violation is
    /// a named contract error, not a serde error, and unknown fields
    /// fail under freeze instead of being silently ignored.
    pub fn load(path: &Path, limit: u64) -> Result<BoundaryManifest, ManifestError> {
        let text = read_file_to_string_capped(path, limit)?;
        let value: serde_json::Value = serde_json::from_str(&text)?;
        let contract = etl_schema::boundary_manifest_contract().map_err(|e| {
            ManifestError::Contract(format!("shipped boundary-manifest contract unusable: {e}"))
        })?;
        if let Err(v) = contract.validate(&value) {
            return Err(ManifestError::Contract(format!(
                "manifest violates {} v{}: {}",
                contract.name, contract.version, v
            )));
        }
        let m: BoundaryManifest = serde_json::from_value(value)?;
        m.validate()?;
        Ok(m)
    }
}

/// The per-row model resolution (FB7-U1's 4-case decision table).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowResolution {
    /// Row field and manifest agree (or the row field alone in RowField mode).
    Agreed { model: String },
    /// No row field; the manifest range governs.
    ManifestDerived { model: String },
    /// Rejected with a reason.
    Rejected { reason: String },
}

/// Resolve one row's model from its row field + the manifest range (FB7-U1).
/// `row_model`: the row's "model" field (None if absent).
/// `manifest_model`: the manifest range's model for this line (None if the
/// line is outside all ranges — or if there is no manifest for this file).
pub fn resolve_row_model(
    row_model: Option<&str>,
    manifest_model: Option<&str>,
) -> RowResolution {
    match (row_model, manifest_model) {
        (Some(r), Some(m)) if r == m => RowResolution::Agreed {
            model: r.to_string(),
        },
        (Some(r), Some(m)) => RowResolution::Rejected {
            reason: format!("model disagreement: row field {} vs manifest {}", r, m),
        },
        (Some(r), None) => RowResolution::Rejected {
            reason: format!(
                "row model {} outside manifest ranges (no manifest range for this line)",
                r
            ),
        },
        (None, Some(m)) => RowResolution::ManifestDerived {
            model: m.to_string(),
        },
        (None, None) => RowResolution::Rejected {
            reason: "model undeterminable: no row model and no manifest range".to_string(),
        },
    }
}

/// Derive a boundary manifest from live files (streaming — never reads a
/// whole file into memory).
///
/// `frozen_files`: (path, frozen N) per NVIDIA shard. Checks: model_a rows ==
/// N; a+b == total (re-derived); boundary lines N-1/N are (3.5, 3).
/// `fallback_files`: fb files of any model mix. The entry holds ONE
/// [`ModelRange`] per per-row model segment (WO-FB9-U3 multi-range); a
/// single range for a mixed file is a defect, never a derivation. The
/// model is derived from the per-row segments, else the basename hint
/// when the file carries no model field; dims/config come from the
/// canonical provider table per segment model.
/// `out`: if Some, the manifest JSON is written there (pretty-printed).
pub fn derive_boundary_manifest(
    frozen_files: &[(PathBuf, u64)],
    fallback_files: &[PathBuf],
    out: Option<&Path>,
    limit: u64,
) -> Result<(BoundaryManifest, ManifestWrite), ManifestError> {
    let mut manifest = BoundaryManifest {
        version: 1,
        derived_from: DerivedFrom {
            frozen_counts_source: "FROZEN_N table (ledger 14924; pre-refire N per shard, UNCHANGED)".into(),
            totals_source: "re-derived at load time by streaming the live files (totals are NOT frozen)".into(),
            model_strings_source: "per-row model fields (primary) + canonical provider table (config/dims)".into(),
        },
        files: BTreeMap::new(),
        fallback_files: BTreeMap::new(),
    };
    let mut per_file: BTreeMap<String, (u64, u64, u64)> = BTreeMap::new();
    let mut file_names: Vec<String> = Vec::new();

    for (path, n) in frozen_files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ManifestError::Missing(format!("bad filename: {}", path.display())))?
            .to_string();
        let (sha, total, a, b, boundary_prev, boundary_cur) =
            scan_frozen_file(path, *n, limit)?;
        if a != *n {
            return Err(ManifestError::Mismatch(format!(
                "{}: model_a rows {} != frozen N {}",
                name, a, n
            )));
        }
        if a + b != total {
            return Err(ManifestError::Mismatch(format!(
                "{}: a+b {} != total {}",
                name,
                a + b,
                total
            )));
        }
        if *n > 0 && (*n as usize) < total as usize {
            if boundary_prev.as_deref() != Some(MODEL_A)
                || boundary_cur.as_deref() != Some(MODEL_B)
            {
                return Err(ManifestError::Mismatch(format!(
                    "{}: boundary lines N-1/N not (3.5, 3)",
                    name
                )));
            }
        }
        manifest.files.insert(
            name.clone(),
            FileBoundary {
                sha256: sha,
                total_lines: total,
                ranges: vec![
                    ModelRange {
                        model: MODEL_A.to_string(),
                        config: CONFIG_A.to_string(),
                        dims: DIMS_NVIDIA,
                        line_start: 0,
                        line_end: *n,
                    },
                    ModelRange {
                        model: MODEL_B.to_string(),
                        config: CONFIG_B.to_string(),
                        dims: DIMS_NVIDIA,
                        line_start: *n,
                        line_end: total,
                    },
                ],
            },
        );
        per_file.insert(name.clone(), (total, a, b));
        file_names.push(name);
    }

    for path in fallback_files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ManifestError::Missing(format!("bad filename: {}", path.display())))?
            .to_string();
        // Multi-range (WO-FB9-U3): one range per per-row model segment.
        // A single range for a mixed file would replicate the model0.json
        // lie; the scan below derives segments from transitions.
        let scan = scan_fallback_file(path, limit)?;
        let first_model = scan.segments.first().map(|s| s.model.clone());
        let model = match first_model {
            Some(m) => m,
            None => match fallback_hint(&name) {
                Some(h) => h.to_string(),
                None => {
                    return Err(ManifestError::Missing(format!(
                        "{}: model undeterminable (no row model, no basename hint)",
                        name
                    )))
                }
            },
        };
        // Every segment model must be in the provider table.
        for seg in &scan.segments {
            lookup_provider_by_model(&seg.model).ok_or_else(|| {
                ManifestError::Mismatch(format!(
                    "{}: segment model {} not in provider table",
                    name, seg.model
                ))
            })?;
        }
        let entry = lookup_provider_by_model(&model).ok_or_else(|| {
            ManifestError::Mismatch(format!(
                "{}: derived model {} not in provider table",
                name, model
            ))
        })?;
        let ranges = derive_ranges_from_scan(
            &scan,
            |m| {
                lookup_provider_by_model(m)
                    .map(|e| e.config.clone())
                    .unwrap_or_default()
            },
            |m| lookup_provider_by_model(m).map(|e| e.dims as u64).unwrap_or(0),
        );
        manifest.fallback_files.insert(
            name.clone(),
            GrowingFileEntry {
                model: model.clone(),
                config: entry.config.clone(),
                dims: entry.dims as u64,
                total_lines: scan.total_lines,
                growing_file: true,
                ranges,
            },
        );
        file_names.push(name);
    }

    if let Some(out_path) = out {
        // Gate (D2): the derived manifest validates against its
        // contract before it is written — a drifted struct fails
        // here, never a bad manifest on disk.
        let contract = etl_schema::boundary_manifest_contract().map_err(|e| {
            ManifestError::Contract(format!("shipped boundary-manifest contract unusable: {e}"))
        })?;
        let value = serde_json::to_value(&manifest)?;
        if let Err(v) = contract.validate(&value) {
            return Err(ManifestError::Contract(format!(
                "derived manifest violates {} v{}: {}",
                contract.name, contract.version, v
            )));
        }
        let json = serde_json::to_string_pretty(&manifest)?;
        std::fs::write(out_path, json.as_bytes())?;
    }

    Ok((
        manifest,
        ManifestWrite {
            manifest_path: out.map(|p| p.to_path_buf()).unwrap_or_default(),
            files: file_names,
            per_file,
        },
    ))
}

/// Stream one frozen file: (sha256, total_lines, model_a_rows, model_b_rows,
/// model of line N-1, model of line N). Line numbers are 0-based physical
/// lines (every line() item counts, including empty ones — an empty line has
/// no model and breaks the a+b==total check, failing the derivation
/// fail-closed).
fn scan_frozen_file(
    path: &Path,
    n: u64,
    limit: u64,
) -> Result<(String, u64, u64, u64, Option<String>, Option<String>), ManifestError> {
    let f = std::fs::File::open(path)?;
    let mut reader = BufReader::new(f);
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    let mut a: u64 = 0;
    let mut b: u64 = 0;
    let mut boundary_prev: Option<String> = None;
    let mut boundary_cur: Option<String> = None;
    let mut line = String::new();
    let what = path.display().to_string();
    loop {
        line.clear();
        // Bounded (C2): a single provider-output line is capped; a
        // 10 GB line fails cleanly instead of OOMing the scan.
        let read = read_line_capped(&mut reader, &mut line, limit, &what)?;
        if read == 0 {
            break;
        }
        hasher.update(line.as_bytes());
        let idx = total;
        total += 1;
        let m = row_model(line.trim_end());
        match m.as_deref() {
            Some(MODEL_A) => a += 1,
            Some(MODEL_B) => b += 1,
            _ => {}
        }
        if n > 0 && idx + 1 == n {
            boundary_prev = m.clone();
        }
        if idx == n {
            boundary_cur = m;
        }
    }
    Ok((
        sha256_hex(&hasher.finalize()),
        total,
        a,
        b,
        boundary_prev,
        boundary_cur,
    ))
}

/// A single contiguous run of one model within a fallback file.
/// Line numbers are 0-indexed, half-open [line_start, line_end) per
/// WO-FB7 U3. (WO-FB9-U3: the pure core of `scan_fallback_file`.)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSegment {
    pub model: String,
    pub line_start: u64,
    pub line_end: u64,
}

impl ModelSegment {
    pub fn len(&self) -> u64 {
        self.line_end.saturating_sub(self.line_start)
    }
    pub fn is_empty(&self) -> bool {
        self.line_end <= self.line_start
    }
}

/// Result of scanning a fallback file once (streaming — never reads the
/// whole file into memory). Replaces the old first-row-only scan, which
/// replicated the model0.json lie for a mixed file (one range [0,total)
/// under the first row's model).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FallbackScan {
    pub total_lines: u64,
    /// Maximal contiguous runs of one model, in file order.
    pub segments: Vec<ModelSegment>,
    /// Distinct models in first-appearance order.
    pub distinct_models: Vec<String>,
    /// 0-indexed line numbers where the model changes (== each segment
    /// start except the first).
    pub transition_lines: Vec<u64>,
}

impl FallbackScan {
    pub fn is_mixed(&self) -> bool {
        self.distinct_models.len() >= 2
    }
}

/// Pure core of the fallback scan: maximal contiguous model segments
/// from a sequence of per-row models (in file order). A transition is a
/// row whose model differs from the previous row's model.
pub fn scan_segments(models: &[String]) -> FallbackScan {
    let total_lines = models.len() as u64;
    let mut segments: Vec<ModelSegment> = Vec::new();
    let mut distinct: Vec<String> = Vec::new();
    let mut transitions: Vec<u64> = Vec::new();
    let mut current_model: Option<String> = None;
    let mut current_start: u64 = 0;
    for (idx, model) in models.iter().enumerate() {
        let i = idx as u64;
        match &current_model {
            None => {
                current_model = Some(model.clone());
                current_start = i;
                if !distinct.iter().any(|m| m == model) {
                    distinct.push(model.clone());
                }
            }
            Some(m) if m == model => {}
            Some(m) => {
                segments.push(ModelSegment {
                    model: m.clone(),
                    line_start: current_start,
                    line_end: i,
                });
                transitions.push(i);
                if !distinct.iter().any(|d| d == model) {
                    distinct.push(model.clone());
                }
                current_model = Some(model.clone());
                current_start = i;
            }
        }
    }
    if let Some(m) = current_model {
        segments.push(ModelSegment {
            model: m,
            line_start: current_start,
            line_end: total_lines,
        });
    }
    FallbackScan {
        total_lines,
        segments,
        distinct_models: distinct,
        transition_lines: transitions,
    }
}

/// Build one [`ModelRange`] per segment (same ModelRange shape — model /
/// config / dims / line_start / line_end — no new struct). The old lie
/// was a single range [0,total) using the first row's model.
pub fn derive_ranges_from_scan(
    scan: &FallbackScan,
    config_for: impl Fn(&str) -> String,
    dims_for: impl Fn(&str) -> u64,
) -> Vec<ModelRange> {
    scan.segments
        .iter()
        .map(|seg| ModelRange {
            model: seg.model.clone(),
            config: config_for(&seg.model),
            dims: dims_for(&seg.model),
            line_start: seg.line_start,
            line_end: seg.line_end,
        })
        .collect()
}

/// Verification result for a manifest's ranges against a scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RangesVerification {
    pub ok: bool,
    pub file: String,
    pub defects: Vec<String>,
}

/// Verify a manifest entry's ranges against a scan of the actual file.
/// Fails loud when a single range is claimed for a mixed file (the old
/// lie). Checks per-range model counts + boundary lines instead of the
/// first-row model only.
pub fn verify_ranges(file: &str, ranges: &[ModelRange], scan: &FallbackScan) -> RangesVerification {
    let mut defects: Vec<String> = Vec::new();
    if ranges.is_empty() {
        defects.push(format!("{file}: manifest has no ranges"));
        return RangesVerification {
            ok: false,
            file: file.to_string(),
            defects,
        };
    }
    // The old lie: single range for a mixed file.
    if ranges.len() == 1 && scan.is_mixed() {
        defects.push(format!(
            "{file}: DEFECT single-range manifest for mixed file; distinct models {:?}; transition lines {:?}",
            scan.distinct_models, scan.transition_lines
        ));
    }
    // Per-range model + boundary checks.
    for r in ranges {
        if r.line_end <= r.line_start {
            defects.push(format!(
                "{file}: range [{},{}) for model {} is empty or inverted",
                r.line_start, r.line_end, r.model
            ));
            continue;
        }
        if r.line_end > scan.total_lines {
            defects.push(format!(
                "{file}: range [{},{}) for model {} exceeds total_lines {}",
                r.line_start, r.line_end, r.model, scan.total_lines
            ));
            continue;
        }
        let seg = scan
            .segments
            .iter()
            .find(|s| s.line_start == r.line_start && s.line_end == r.line_end);
        match seg {
            Some(s) if s.model == r.model => {}
            Some(s) => defects.push(format!(
                "{file}: range [{},{}) claims model {} but scan says {}",
                r.line_start, r.line_end, r.model, s.model
            )),
            None => defects.push(format!(
                "{file}: range [{},{}) for model {} does not match any scan segment",
                r.line_start, r.line_end, r.model
            )),
        }
    }
    // Boundary-line assertions: for each transition line t, the previous
    // segment ends at t and the next starts at t.
    for (i, t) in scan.transition_lines.iter().enumerate() {
        let prev = &scan.segments[i];
        let next = &scan.segments[i + 1];
        if prev.line_end != *t {
            defects.push(format!(
                "{file}: transition line {} does not match prev segment end {}",
                t, prev.line_end
            ));
        }
        if next.line_start != *t {
            defects.push(format!(
                "{file}: transition line {} does not match next segment start {}",
                t, next.line_start
            ));
        }
    }
    RangesVerification {
        ok: defects.is_empty(),
        file: file.to_string(),
        defects,
    }
}

/// Stream one fallback file into a [`FallbackScan`]: total lines + the
/// per-row model segments (maximal contiguous runs) + distinct models +
/// transition lines. One pass, never loads the file into memory. Segment
/// boundaries are PHYSICAL line numbers (0-indexed, half-open). A row
/// without a model field carries no model evidence: it creates no
/// transition and does not close the current segment (the load loop
/// rejects it per-row under the forward rule); the final segment's
/// line_end is total_lines. Bounded (C2): per-line cap on provider
/// output — a single oversized line fails cleanly instead of OOMing.
pub fn scan_fallback_file(path: &Path, limit: u64) -> Result<FallbackScan, ManifestError> {
    let f = std::fs::File::open(path)?;
    let reader = BufReader::new(f);
    let mut segments: Vec<ModelSegment> = Vec::new();
    let mut distinct: Vec<String> = Vec::new();
    let mut transitions: Vec<u64> = Vec::new();
    let mut current_model: Option<String> = None;
    let mut current_start: u64 = 0;
    let mut total: u64 = 0;
    for line in capped_lines(reader, limit, &path.display().to_string()) {
        let line = line?;
        let i = total;
        total += 1;
        let Some(model) = row_model(&line) else {
            continue;
        };
        match &current_model {
            None => {
                current_model = Some(model.clone());
                current_start = i;
                if !distinct.iter().any(|m| m == &model) {
                    distinct.push(model);
                }
            }
            Some(m) if *m == model => {}
            Some(m) => {
                segments.push(ModelSegment {
                    model: m.clone(),
                    line_start: current_start,
                    line_end: i,
                });
                transitions.push(i);
                if !distinct.iter().any(|d| d == &model) {
                    distinct.push(model.clone());
                }
                current_model = Some(model);
                current_start = i;
            }
        }
    }
    if let Some(m) = current_model {
        segments.push(ModelSegment {
            model: m,
            line_start: current_start,
            line_end: total,
        });
    }
    Ok(FallbackScan {
        total_lines: total,
        segments,
        distinct_models: distinct,
        transition_lines: transitions,
    })
}

/// Verify a manifest against live files (streaming).
///
/// Frozen entries: sha + total + per-range counts + boundary (strict — a
/// stale sha is a `Stale` error: re-derive). Fallback entries: the first-row
/// model must still equal the entry model (sha/total NOT checked — growing
/// files go stale by design).
pub fn verify_boundary_manifest(
    manifest: &BoundaryManifest,
    files: &[PathBuf],
    limit: u64,
) -> Result<ManifestVerification, ManifestError> {
    let manifest_bytes = serde_json::to_vec(manifest)?;
    let manifest_sha = sha256_hex(&Sha256::digest(&manifest_bytes));

    let mut per_file: Vec<FileVerification> = Vec::new();
    let mut grand_total = 0u64;
    let mut grand_a = 0u64;
    let mut grand_b = 0u64;

    for path in files {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| ManifestError::Missing(format!("bad filename: {}", path.display())))?
            .to_string();

        if let Some(entry) = manifest.files.get(&name) {
            // Frozen: strict verification.
            let n = entry
                .ranges
                .iter()
                .find(|r| r.model == MODEL_A)
                .map(|r| r.line_end)
                .unwrap_or(0);
            let (actual_sha, actual_total, a, b, boundary_prev, boundary_cur) =
                scan_frozen_file(path, n, limit)?;
            if actual_total != entry.total_lines {
                return Err(ManifestError::Mismatch(format!(
                    "{}: total_lines {} != manifest {}",
                    name, actual_total, entry.total_lines
                )));
            }
            if actual_sha != entry.sha256 {
                return Err(ManifestError::Stale(format!(
                    "{}: file changed since derivation (sha256 mismatch) — re-derive",
                    name
                )));
            }
            let mut expected_a = 0u64;
            let mut expected_b = 0u64;
            for r in &entry.ranges {
                let span = r.line_end.saturating_sub(r.line_start);
                if r.model == MODEL_A {
                    expected_a += span;
                } else if r.model == MODEL_B {
                    expected_b += span;
                }
            }
            if a != expected_a || b != expected_b {
                return Err(ManifestError::Mismatch(format!(
                    "{}: model counts ({}, {}) != manifest ({}, {})",
                    name, a, b, expected_a, expected_b
                )));
            }
            let mut boundary_ok = true;
            if n > 0 && (n as usize) < actual_total as usize {
                if boundary_prev.as_deref() != Some(MODEL_A)
                    || boundary_cur.as_deref() != Some(MODEL_B)
                {
                    boundary_ok = false;
                }
            }
            if !boundary_ok {
                return Err(ManifestError::Mismatch(format!(
                    "{}: boundary lines N-1/N not (3.5, 3)",
                    name
                )));
            }
            grand_total += actual_total;
            grand_a += a;
            grand_b += b;
            per_file.push(FileVerification {
                file: name,
                total_lines: actual_total,
                model_a_rows: a,
                model_b_rows: b,
                sha256_ok: true,
                boundary_ok,
                growing_file: false,
            });
        } else if let Some(entry) = manifest.fallback_files.get(&name) {
            // Fallback: segment verification (growing file — sha/total
            // NOT checked). One range per segment; a single range for a
            // mixed file fails loud naming the defect (WO-FB9-U3).
            let scan = scan_fallback_file(path, limit)?;
            let res = verify_ranges(&name, &entry.ranges, &scan);
            if !res.ok {
                return Err(ManifestError::Mismatch(format!(
                    "{}: {}",
                    name,
                    res.defects.join("; ")
                )));
            }
            grand_total += scan.total_lines;
            per_file.push(FileVerification {
                file: name,
                total_lines: scan.total_lines,
                model_a_rows: 0,
                model_b_rows: 0,
                sha256_ok: false,
                boundary_ok: true,
                growing_file: true,
            });
        } else {
            return Err(ManifestError::Missing(format!(
                "manifest missing entry for {}",
                name
            )));
        }
    }

    Ok(ManifestVerification {
        manifest_sha256: manifest_sha,
        per_file,
        grand_total_lines: grand_total,
        grand_model_a: grand_a,
        grand_model_b: grand_b,
    })
}

/// BoundaryManifest organelle (FB7-U1). ReadOnly: it validates + resolves,
/// it does not write (the writer organelle is PerRowModelLoad).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryManifestOrganelle;

impl Organelle for BoundaryManifestOrganelle {
    fn name(&self) -> &str {
        "boundary-manifest"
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
        vec![TypeRef::new(Layer::Global, "BoundaryManifest")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let m: BoundaryManifest = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad manifest: {e}")))?;
        m.validate()
            .map_err(|e| OrganelleError::ExecutionFailed(format!("validate: {e}")))?;
        let out = serde_json::to_value(&m)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "BoundaryManifest"),
            out,
        )])
    }
}

/// PerRowModelLoad organelle (FB7-U2): derive + verify the manifest.
/// Mutation class is Write: derivation WRITES the manifest file (the
/// factory's ReadOnly was a membrane lie).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerRowModelLoad;

impl Organelle for PerRowModelLoad {
    fn name(&self) -> &str {
        "per-row-model-load"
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
        vec![TypeRef::new(Layer::Global, "PerRowModelLoad")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let raw = inputs
            .first()
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        // Input JSON: { "frozen": [[path, N], ...], "fallback": [path, ...],
        // "out": "path"|null }
        let req: serde_json::Value = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let mut frozen: Vec<(PathBuf, u64)> = Vec::new();
        if let Some(arr) = req.get("frozen").and_then(|v| v.as_array()) {
            for pair in arr {
                let p = pair.as_array().ok_or_else(|| {
                    OrganelleError::ExecutionFailed("frozen entry must be [path, N]".into())
                })?;
                let path = p
                    .first()
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad frozen path".into()))?;
                let n = p
                    .get(1)
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad frozen N".into()))?;
                frozen.push((PathBuf::from(path), n));
            }
        }
        let mut fallback: Vec<PathBuf> = Vec::new();
        if let Some(arr) = req.get("fallback").and_then(|v| v.as_array()) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    fallback.push(PathBuf::from(s));
                }
            }
        }
        let out = req
            .get("out")
            .and_then(|v| v.as_str())
            .map(PathBuf::from);
        let (manifest, write) = derive_boundary_manifest(
            &frozen,
            &fallback,
            out.as_deref(),
            DEFAULT_MAX_PROVIDER_BYTES,
        )
        .map_err(|e| OrganelleError::ExecutionFailed(format!("derive: {e}")))?;
        let out_json = serde_json::json!({ "manifest": manifest, "write": write });
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "PerRowModelLoad"),
            out_json,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_lines(dir: &Path, name: &str, lines: &[String]) -> PathBuf {
        let p = dir.join(name);
        let mut f = std::fs::File::create(&p).unwrap();
        for l in lines {
            writeln!(f, "{}", l).unwrap();
        }
        p
    }

    fn tmpdir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "etl_manifest_{}_{}_{}",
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

    fn row(cid: &str, model: &str) -> String {
        format!(
            "{{\"chunk_id\":\"{}\",\"embedding\":[1.0],\"model\":\"{}\"}}",
            cid, model
        )
    }

    #[test]
    fn classify_embed6_files() {
        assert_eq!(
            classify_embed6_file("embed6_out0.jsonl.tmp"),
            Some(Embed6Kind::Frozen(0))
        );
        assert_eq!(
            classify_embed6_file("embed6_out5.jsonl.tmp"),
            Some(Embed6Kind::Frozen(5))
        );
        assert_eq!(classify_embed6_file("embed6_out6.jsonl.tmp"), None);
        assert_eq!(
            classify_embed6_file("embed6_fb_out0.jsonl.tmp"),
            Some(Embed6Kind::Fallback)
        );
        assert_eq!(
            classify_embed6_file("embed6_fb_mistral_out2.jsonl"),
            Some(Embed6Kind::Fallback)
        );
        assert_eq!(classify_embed6_file("full_out.jsonl"), None);
        assert_eq!(classify_embed6_file("embed6_shard0.jsonl"), None);
        assert_eq!(
            fallback_hint("embed6_fb_mistral_out2.jsonl"),
            Some("mistral-embed")
        );
        assert_eq!(
            fallback_hint("embed6_fb_cohere_out0.jsonl.tmp"),
            Some("embed-english-v3.0")
        );
        assert_eq!(
            fallback_hint("embed6_fb_out3.jsonl"),
            Some("gemini-embedding-001")
        );
    }

    #[test]
    fn resolve_row_model_table() {
        assert_eq!(
            resolve_row_model(Some("m1"), Some("m1")),
            RowResolution::Agreed {
                model: "m1".to_string()
            }
        );
        assert!(matches!(
            resolve_row_model(Some("m1"), Some("m2")),
            RowResolution::Rejected { .. }
        ));
        assert!(matches!(
            resolve_row_model(Some("m1"), None),
            RowResolution::Rejected { .. }
        ));
        assert_eq!(
            resolve_row_model(None, Some("m2")),
            RowResolution::ManifestDerived {
                model: "m2".to_string()
            }
        );
        assert!(matches!(
            resolve_row_model(None, None),
            RowResolution::Rejected { .. }
        ));
    }

    #[test]
    fn derive_and_verify_frozen_file() {
        let dir = tmpdir("frozen");
        // N=2: lines 0,1 are 3.5; lines 2,3,4 are 3.
        let lines: Vec<String> = vec![
            row("c0", MODEL_A),
            row("c1", MODEL_A),
            row("c2", MODEL_B),
            row("c3", MODEL_B),
            row("c4", MODEL_B),
        ];
        let p = write_lines(&dir, "embed6_out0.jsonl.tmp", &lines);
        let out = dir.join("manifest.json");
        let (m, w) = derive_boundary_manifest(
            &[(p.clone(), 2)],
            &[],
            Some(&out),
            DEFAULT_MAX_PROVIDER_BYTES,
        )
        .unwrap();
        assert_eq!(w.per_file["embed6_out0.jsonl.tmp"], (5, 2, 3));
        let f = &m.files["embed6_out0.jsonl.tmp"];
        assert_eq!(f.total_lines, 5);
        assert_eq!(f.ranges.len(), 2);
        assert_eq!(f.ranges[0].line_start, 0);
        assert_eq!(f.ranges[0].line_end, 2);
        assert_eq!(f.ranges[1].line_start, 2);
        assert_eq!(f.ranges[1].line_end, 5);
        assert_eq!(m.model_for_line("embed6_out0.jsonl.tmp", 1).unwrap().model, MODEL_A);
        assert_eq!(m.model_for_line("embed6_out0.jsonl.tmp", 2).unwrap().model, MODEL_B);
        assert!(m.model_for_line("embed6_out0.jsonl.tmp", 5).is_none());

        let v = verify_boundary_manifest(&m, &[p.clone()], DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(v.grand_total_lines, 5);
        assert_eq!(v.grand_model_a, 2);
        assert_eq!(v.grand_model_b, 3);

        // Appending a row makes the manifest stale.
        {
            let mut f = std::fs::OpenOptions::new().append(true).open(&p).unwrap();
            writeln!(f, "{}", row("c5", MODEL_B)).unwrap();
        }
        assert!(matches!(
            verify_boundary_manifest(&m, &[p], DEFAULT_MAX_PROVIDER_BYTES),
            Err(ManifestError::Mismatch(_)) | Err(ManifestError::Stale(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_rejects_wrong_frozen_n() {
        let dir = tmpdir("wrongn");
        let lines: Vec<String> = vec![row("c0", MODEL_A), row("c1", MODEL_B)];
        let p = write_lines(&dir, "embed6_out0.jsonl.tmp", &lines);
        // Frozen N says 2, but only 1 model_a row exists.
        let r = derive_boundary_manifest(&[(p, 2)], &[], None, DEFAULT_MAX_PROVIDER_BYTES);
        assert!(matches!(r, Err(ManifestError::Mismatch(_))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_fallback_uses_table_dims_and_config() {
        let dir = tmpdir("fb");
        // Cohere fallback: dims must be 1024 and config search_document
        // (factory U2 hardcoded dims 2048 + /passage/float32 — WRONG).
        let lines: Vec<String> = vec![
            row("c0", "embed-english-v3.0"),
            row("c1", "embed-english-v3.0"),
        ];
        let p = write_lines(&dir, "embed6_fb_cohere_out0.jsonl.tmp", &lines);
        let (m, _) =
            derive_boundary_manifest(&[], &[p], None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        let g = &m.fallback_files["embed6_fb_cohere_out0.jsonl.tmp"];
        assert_eq!(g.model, "embed-english-v3.0");
        assert_eq!(g.dims, 1024);
        assert_eq!(g.config, "embed-english-v3.0/search_document/float32");
        assert!(g.growing_file);
        assert_eq!(g.ranges[0].dims, 1024);
        assert_eq!(g.ranges[0].config, "embed-english-v3.0/search_document/float32");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn derive_fallback_hint_when_no_row_model() {
        let dir = tmpdir("fbhint");
        let lines: Vec<String> = vec![
            "{\"chunk_id\":\"c0\",\"embedding\":[1.0]}".to_string(),
            "{\"chunk_id\":\"c1\",\"embedding\":[1.0]}".to_string(),
        ];
        let p = write_lines(&dir, "embed6_fb_mistral_out2.jsonl", &lines);
        let (m, _) =
            derive_boundary_manifest(&[], &[p], None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        let g = &m.fallback_files["embed6_fb_mistral_out2.jsonl"];
        assert_eq!(g.model, "mistral-embed");
        assert_eq!(g.dims, 1024);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_rejects_gap() {
        let b = FileBoundary {
            sha256: "x".to_string(),
            total_lines: 5,
            ranges: vec![ModelRange {
                model: MODEL_A.to_string(),
                config: CONFIG_A.to_string(),
                dims: 2048,
                line_start: 0,
                line_end: 3,
            }],
        };
        assert!(b.validate().is_err());
    }

    // --- WO-FB9-U3 multi-range segment tests ---

    fn seg_models(models: &[&str]) -> Vec<String> {
        models.iter().map(|m| m.to_string()).collect()
    }

    #[test]
    fn scan_segments_aba_transitions() {
        // A/B/A proves transitions, not just a head/tail split.
        let mut models = seg_models(&["A"; 10]);
        models.extend(seg_models(&["B"; 5]));
        models.extend(seg_models(&["A"; 7]));
        let scan = scan_segments(&models);
        assert_eq!(scan.total_lines, 22);
        assert_eq!(scan.segments.len(), 3);
        assert_eq!(
            scan.segments[0],
            ModelSegment {
                model: "A".into(),
                line_start: 0,
                line_end: 10
            }
        );
        assert_eq!(
            scan.segments[1],
            ModelSegment {
                model: "B".into(),
                line_start: 10,
                line_end: 15
            }
        );
        assert_eq!(
            scan.segments[2],
            ModelSegment {
                model: "A".into(),
                line_start: 15,
                line_end: 22
            }
        );
        assert_eq!(scan.transition_lines, vec![10, 15]);
        assert_eq!(scan.distinct_models, vec!["A".to_string(), "B".to_string()]);
        assert!(scan.is_mixed());
    }

    #[test]
    fn scan_segments_single_model() {
        let models = seg_models(&["gemini-embedding-001"; 97]);
        let scan = scan_segments(&models);
        assert_eq!(scan.segments.len(), 1);
        assert!(!scan.is_mixed());
        assert!(scan.transition_lines.is_empty());
    }

    #[test]
    fn derive_mixed_file_one_range_per_segment() {
        let dir = tmpdir("fb9mix");
        let mut lines: Vec<String> = (0..4)
            .map(|i| row(&format!("g{}", i), "gemini-embedding-001"))
            .collect();
        lines.extend(
            (0..3).map(|i| row(&format!("m{}", i), "mistral-embed")),
        );
        let p = write_lines(&dir, "embed6_fb_out0.jsonl", &lines);
        let (m, _) =
            derive_boundary_manifest(&[], &[p], None, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        let g = &m.fallback_files["embed6_fb_out0.jsonl"];
        assert_eq!(g.ranges.len(), 2);
        assert_eq!(g.ranges[0].model, "gemini-embedding-001");
        assert_eq!((g.ranges[0].line_start, g.ranges[0].line_end), (0, 4));
        assert_eq!(g.ranges[0].dims, 3072);
        assert_eq!(g.ranges[1].model, "mistral-embed");
        assert_eq!((g.ranges[1].line_start, g.ranges[1].line_end), (4, 7));
        assert_eq!(g.ranges[1].dims, 1024);
        // The entry's nominal model is the first segment; ranges govern.
        assert_eq!(g.model, "gemini-embedding-001");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_fails_on_single_range_for_mixed_file() {
        let mut models = seg_models(&["gemini-embedding-001"; 4]);
        models.extend(seg_models(&["mistral-embed"; 3]));
        let scan = scan_segments(&models);
        // The old lie: single range [0,total) using first row's model.
        let lie = vec![ModelRange {
            model: "gemini-embedding-001".into(),
            config: "gemini-embedding-001/passage/float32".into(),
            dims: 3072,
            line_start: 0,
            line_end: 7,
        }];
        let res = verify_ranges("embed6_fb_out0.jsonl", &lie, &scan);
        assert!(!res.ok);
        assert!(res
            .defects
            .iter()
            .any(|d| d.contains("DEFECT single-range")));
        assert!(res.defects.iter().any(|d| d.contains("mistral-embed")));
    }

    #[test]
    fn verify_passes_on_multi_range() {
        let mut models = seg_models(&["gemini-embedding-001"; 4]);
        models.extend(seg_models(&["mistral-embed"; 3]));
        let scan = scan_segments(&models);
        let ranges = derive_ranges_from_scan(
            &scan,
            |m| format!("{m}/passage/float32"),
            |m| if m.starts_with("gemini") { 3072 } else { 1024 },
        );
        let res = verify_ranges("embed6_fb_out0.jsonl", &ranges, &scan);
        assert!(res.ok, "defects: {:?}", res.defects);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_manifest_errors() -> Vec<ManifestError> {
        let json_err = serde_json::from_str::<serde_json::Value>("{bad").unwrap_err();
        vec![
            ManifestError::Io(std::io::Error::new(std::io::ErrorKind::NotFound, "missing")),
            ManifestError::Json(json_err),
            ManifestError::Stale("stale".to_string()),
            ManifestError::Mismatch("mismatch".to_string()),
            ManifestError::Missing("missing".to_string()),
            ManifestError::Contract("contract".to_string()),
            ManifestError::BoundedRead(BoundedReadError::TooLarge {
                what: "manifest.json".to_string(),
                limit: 1,
            }),
        ]
    }

    #[test]
    fn manifest_error_suggestion_present() {
        for e in all_manifest_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn manifest_error_display_has_fix() {
        for e in all_manifest_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }

    #[test]
    fn manifest_load_is_contract_first() {
        // D2: BoundaryManifest::load validates against the shipped
        // boundary-manifest contract BEFORE deserializing — a shape
        // violation is a named contract error, and unknown fields
        // fail under freeze instead of being silently ignored.
        let dir = std::env::temp_dir().join(format!(
            "etl_manifest_contract_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let manifest = BoundaryManifest {
            version: 1,
            derived_from: DerivedFrom {
                frozen_counts_source: "test".into(),
                totals_source: "test".into(),
                model_strings_source: "test".into(),
            },
            files: [(
                "a.jsonl".to_string(),
                FileBoundary {
                    sha256: "ab".repeat(32),
                    total_lines: 2,
                    ranges: vec![ModelRange {
                        model: MODEL_A.to_string(),
                        config: CONFIG_A.to_string(),
                        dims: DIMS_NVIDIA,
                        line_start: 0,
                        line_end: 2,
                    }],
                },
            )]
            .into_iter()
            .collect(),
            fallback_files: Default::default(),
        };
        let path = dir.join("manifest.json");
        std::fs::write(&path, serde_json::to_string_pretty(&manifest).unwrap()).unwrap();
        let loaded = BoundaryManifest::load(&path, DEFAULT_MAX_PROVIDER_BYTES)
            .expect("valid manifest loads");
        assert_eq!(loaded.version, 1);
        assert!(loaded.files.contains_key("a.jsonl"));
        // An unknown field fails under freeze with a named contract error.
        let mut v = serde_json::to_value(&manifest).unwrap();
        v["surprise"] = serde_json::json!(true);
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let err = BoundaryManifest::load(&path, DEFAULT_MAX_PROVIDER_BYTES).unwrap_err();
        assert!(
            matches!(err, ManifestError::Contract(_)),
            "expected a Contract error, got: {err:?}"
        );
        assert!(err.to_string().contains("unknown field"), "{err}");
        // A wrong-typed version fails the same way.
        let mut v = serde_json::to_value(&manifest).unwrap();
        v["version"] = serde_json::json!("one");
        std::fs::write(&path, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let err = BoundaryManifest::load(&path, DEFAULT_MAX_PROVIDER_BYTES).unwrap_err();
        assert!(
            matches!(err, ManifestError::Contract(_)),
            "expected a Contract error, got: {err:?}"
        );
        assert!(err.to_string().contains("version"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
