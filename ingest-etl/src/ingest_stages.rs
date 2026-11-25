//! Deterministic ingest stages: walk -> normalize -> chunk -> embed -> graph -> validate -> load.
//!
//! Determinism contract (recorded in every run's run-params.json):
//! - File walk: lexicographic byte order on relative paths; fixed exclusion
//!   set; fixed size cap. Same tree -> same record order.
//! - Normalize: Unicode NFC, CRLF/CR -> LF, trailing whitespace stripped per
//!   line, 3+ blank lines collapsed to one blank line, single trailing LF.
//!   Secret-scrub runs on the normalized text BEFORE content_id is
//!   computed (etl-scrub): API keys, bearer tokens, URL passwords,
//!   key=value secrets, PEM keys, high-entropy tokens -> `[REDACTED]`.
//!   Stored text is scrubbed text; raw bytes are never stored, only
//!   hashed (sha256_raw).
//! - Chunk: 2000 chars / 200 char overlap, greedy paragraph-boundary splits
//!   (paragraphs split on blank lines); overlong paragraphs hard-split.
//! - Content IDs: SHA-256 hex of the normalized text (`content_id`) and of
//!   raw bytes (`sha256_raw`). Chunk IDs: SHA-256 of content_id + chunk idx.
//! - Graph extract: hand-rolled deterministic scanners, sorted output.
//! - Embeddings: pinned model name+version in receipts; same model+input ->
//!   same vector (provider-side). The embed stage spawns the Rust
//!   `nv-embed` binary (credential surrogate via authd); the raw key
//!   never enters this process. No Python anywhere on this path.
//! - Output JSONL: every line hash-chained (prev_hash -> line_hash, SHA-256).
//!
//! Wall-clock timestamps appear only in receipts (run manifest), never in
//! data files. Data files are byte-deterministic for identical input trees.
//!
//! C7 boundary validation (BENCHMARK.md §5 steal #6): NormalizeStage and
//! ChunkStage validate every output record at their output boundary
//! (`validate_normalize_output` / `validate_chunking_output`) — required
//! fields present, JSON types correct, required strings non-empty, sizes
//! within the C4 limits (`MAX_DOC_BYTES` for normalized text,
//! `MAX_JSON_BYTES` for chunk text, `MAX_JSON_DEPTH` for payload depth).
//! This crate has NO quarantine path: an invalid record aborts the run
//! via the stage's existing error channel (`StageError::Failed`, which
//! the pipeline turns into `PipelineError::StageFailed` with no manifest
//! sealed) — the same fail-closed channel ValidateStage uses downstream.
//! Never a panic, never a silent drop, never passed downstream.

use crate::{
    drift::{apply_override, gate},
    quarantine::{
        drain_quarantine, quarantine_record, quarantine_snapshot, QuarantinedRecord,
    },
    Check, Metrics, Record, Stage, StageError, StageKind, StageOutput,
};
use etl_bounded_io::{
    read_file_to_string_capped, BoundedReadError, DEFAULT_MAX_PROVIDER_BYTES,
};
use etl_schema::EgressBatch;
use organelle_contracts::limits::{
    check_value_depth, JsonLimitError, MAX_DOC_BYTES, MAX_JSON_BYTES,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::UNIX_EPOCH;
use unicode_normalization::UnicodeNormalization;

pub const CHUNK_SIZE: usize = 2000;
pub const CHUNK_OVERLAP: usize = 200;
pub const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_WALK_RECORDS: usize = 200_000;
/// Max entities per chunk for edge generation (sorted order, first N kept).
/// Bounds the O(n^2) edge pairs on dense machine-generated chunks.
/// Recorded in run-params.json.
pub const MAX_ENTITIES_PER_CHUNK: usize = 48;

/// Directories never descended into (sorted, fixed).
const EXCLUDE_DIRS: &[&str] = &[
    ".DS_Store",
    ".git",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "target",
];

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Unicode/whitespace normalization. Deterministic, documented above.
pub fn normalize_text(s: &str) -> String {
    let nfc: String = s.nfc().collect();
    let s = nfc.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(s.len());
    let mut blank = false;
    for line in s.split('\n') {
        let t = line.trim_end();
        if t.is_empty() {
            if !blank {
                out.push('\n');
            }
            blank = true;
        } else {
            blank = false;
            out.push_str(t);
            out.push('\n');
        }
    }
    let trimmed = out.trim_end_matches('\n');
    if trimmed.is_empty() {
        String::new()
    } else {
        format!("{trimmed}\n")
    }
}

/// Parse `---\nkey: value\n---\n` YAML-ish frontmatter. Returns (meta, body).
/// Only flat `key: value` lines; quotes stripped. Deterministic.
pub fn parse_frontmatter(text: &str) -> (BTreeMap<String, String>, &str) {
    let mut meta = BTreeMap::new();
    if let Some(rest) = text.strip_prefix("---\n") {
        if let Some(end) = rest.find("\n---\n") {
            for line in rest[..end].lines() {
                if let Some((k, v)) = line.split_once(':') {
                    let k = k.trim();
                    let mut v = v.trim();
                    if v.len() >= 2
                        && ((v.starts_with('"') && v.ends_with('"'))
                            || (v.starts_with('\'') && v.ends_with('\'')))
                    {
                        v = &v[1..v.len() - 1];
                    }
                    if !k.is_empty() && !v.is_empty() {
                        meta.insert(k.to_string(), v.to_string());
                    }
                }
            }
            let body = &text[4 + end + 5..];
            return (meta, body);
        }
    }
    (meta, text)
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub idx: usize,
    pub body_start: usize,
    pub body_end: usize,
    pub overlap_chars: usize,
    pub text: String,
}

fn last_n_chars(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(n);
    chars[start..].iter().collect()
}

/// Greedy paragraph-boundary chunking with char overlap carried from the
/// previous chunk's tail. `body_start/body_end` are char offsets into the
/// normalized text covered by this chunk's *new* content.
pub fn chunk_text(text: &str, size: usize, overlap: usize) -> Vec<Chunk> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n == 0 {
        return Vec::new();
    }
    // Paragraph ranges (char offsets), split on blank lines.
    let mut paras: Vec<(usize, usize)> = Vec::new();
    let mut ps = 0usize;
    let mut k = 0usize;
    while k < n {
        if chars[k] == '\n' && k + 1 < n && chars[k + 1] == '\n' {
            let mut pe = k;
            while pe > ps && chars[pe - 1] == '\n' {
                pe -= 1;
            }
            paras.push((ps, pe));
            k += 2;
            ps = k;
        } else {
            k += 1;
        }
    }
    let mut pe = n;
    while pe > ps && chars[pe - 1] == '\n' {
        pe -= 1;
    }
    if pe > ps {
        paras.push((ps, pe));
    }

    let para_text = |r: (usize, usize)| -> String { chars[r.0..r.1].iter().collect() };
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    let mut pi = 0usize;
    let mut carry = String::new();
    while pi < paras.len() {
        let (ps0, _) = paras[pi];
        let pt = para_text(paras[pi]);
        let pt_len = pt.chars().count();
        if pt_len > size {
            // Overlong paragraph: hard-split into size-char pieces.
            let pc: Vec<char> = pt.chars().collect();
            let mut off = 0usize;
            while off < pc.len() {
                let e = (off + size).min(pc.len());
                let piece: String = pc[off..e].iter().collect();
                let full = format!("{carry}{piece}");
                chunks.push(Chunk {
                    idx,
                    body_start: ps0 + off,
                    body_end: ps0 + e,
                    overlap_chars: carry.chars().count(),
                    text: full,
                });
                idx += 1;
                carry = last_n_chars(&piece, overlap);
                off = e;
            }
            pi += 1;
            continue;
        }
        let mut body = String::new();
        let mut body_chars = 0usize;
        let mut pj = pi;
        let mut last_end = ps0;
        while pj < paras.len() {
            let t = para_text(paras[pj]);
            let tl = t.chars().count();
            let add = if body.is_empty() { tl } else { tl + 2 };
            if !body.is_empty() && body_chars + add > size {
                break;
            }
            if !body.is_empty() {
                body.push_str("\n\n");
                body_chars += 2;
            }
            body.push_str(&t);
            body_chars += tl;
            last_end = paras[pj].1;
            pj += 1;
        }
        let full = format!("{carry}{body}");
        chunks.push(Chunk {
            idx,
            body_start: ps0,
            body_end: last_end,
            overlap_chars: carry.chars().count(),
            text: full,
        });
        idx += 1;
        carry = last_n_chars(&body, overlap);
        pi = pj;
    }
    chunks
}

// ---------------------------------------------------------------------------
// Deterministic entity scanners (rules-first, no models).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entity {
    pub kind: String,
    pub value: String,
}

fn strip_token(t: &str) -> &str {
    t.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '"' | '\'' | ',' | ';' | ':' | '!' | '?' | '`'))
}

fn is_email(t: &str) -> bool {
    let t = strip_token(t);
    let parts: Vec<&str> = t.split('@').collect();
    if parts.len() != 2 {
        return false;
    }
    let (local, domain) = (parts[0], parts[1]);
    !local.is_empty()
        && domain.contains('.')
        && local
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "._%+-".contains(c))
        && domain
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
}

fn is_url(t: &str) -> bool {
    let t = strip_token(t);
    (t.starts_with("http://") || t.starts_with("https://")) && t.len() > 10
}

fn is_ipv4(t: &str) -> bool {
    let t = strip_token(t);
    let parts: Vec<&str> = t.split('.').collect();
    parts.len() == 4
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.len() <= 3 && p.chars().all(|c| c.is_ascii_digit()) && p.parse::<u8>().is_ok())
}

fn is_date(t: &str) -> bool {
    let t = strip_token(t);
    let b = t.as_bytes();
    t.len() == 10
        && b[4] == b'-'
        && b[7] == b'-'
        && t[..4].chars().all(|c| c.is_ascii_digit())
        && t[5..7].chars().all(|c| c.is_ascii_digit())
        && t[8..10].chars().all(|c| c.is_ascii_digit())
}

fn is_uuid(t: &str) -> bool {
    let t = strip_token(t);
    let b = t.as_bytes();
    t.len() == 36
        && [8, 13, 18, 23].iter().all(|&i| b[i] == b'-')
        && t.chars()
            .enumerate()
            .filter(|(i, _)| ![8, 13, 18, 23].contains(i))
            .all(|(_, c)| c.is_ascii_hexdigit())
}

fn is_hex_hash(t: &str) -> bool {
    let t = strip_token(t);
    (t.len() == 40 || t.len() == 64) && t.chars().all(|c| c.is_ascii_hexdigit())
}

fn is_semver(t: &str) -> bool {
    let t = strip_token(t.trim_start_matches('v'));
    let parts: Vec<&str> = t.split('.').collect();
    parts.len() == 3
        && parts
            .iter()
            .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
}

fn is_filepath(t: &str) -> bool {
    let t = strip_token(t);
    if !(t.contains('/') || t.starts_with("~/") || t.starts_with("./")) {
        return false;
    }
    // must look like a path with an extension, not a URL fragment
    if let Some(dot) = t.rfind('.') {
        let ext = &t[dot + 1..];
        (2..=6).contains(&ext.len())
            && ext.chars().all(|c| c.is_ascii_alphanumeric())
            && t[..dot].chars().any(|c| c == '/')
    } else {
        false
    }
}

/// Scan text, return sorted/deduped entities.
pub fn extract_entities(text: &str) -> Vec<Entity> {
    let mut set: BTreeSet<Entity> = BTreeSet::new();
    for raw in text.split(|c: char| c.is_whitespace()) {
        let t = strip_token(raw);
        if t.len() < 3 || t.len() > 300 {
            continue;
        }
        let kind = if is_email(t) {
            "email"
        } else if is_url(t) {
            "url"
        } else if is_uuid(t) {
            "uuid"
        } else if is_ipv4(t) {
            "ipv4"
        } else if is_date(t) {
            "date"
        } else if is_hex_hash(t) {
            "hexhash"
        } else if is_semver(t) {
            "semver"
        } else if is_filepath(t) {
            "filepath"
        } else {
            continue;
        };
        set.insert(Entity {
            kind: kind.to_string(),
            value: t.to_string(),
        });
    }
    set.into_iter().collect()
}

pub fn entity_id(kind: &str, value: &str) -> String {
    sha256_hex(format!("entity\x00{kind}\x00{value}").as_bytes())
}

pub fn edge_id(a: &str, b: &str, chunk_id: &str) -> String {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    sha256_hex(format!("edge\x00{x}\x00{y}\x00{chunk_id}").as_bytes())
}

// ---------------------------------------------------------------------------
// C7: stage-output boundary validation (BENCHMARK.md §5 steal #6).
//
// Records here are untyped JSON (`Record.payload: Value`), so every
// invalid shape is constructible and checked: missing field, wrong
// JSON type, empty required string, oversize text, over-deep payload,
// invalid range, inconsistent derived field (`text_norm_chars` must
// equal the char count of `text_norm`). One `validate_*` fn per
// boundary, pure and unit-testable; the stages call them on every
// output record and fail the run via `StageError` on the first
// violation (this crate's existing error channel — there is no
// quarantine path here).
// ---------------------------------------------------------------------------

/// A typed reason a record failed a stage-output boundary gate.
/// The Display form always names the boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryViolation {
    /// A required field is absent from the payload.
    MissingField { boundary: &'static str, field: &'static str },
    /// A field is present but has the wrong JSON type (including null
    /// where a value is required).
    WrongType { boundary: &'static str, field: &'static str, expected: &'static str },
    /// A required string field is empty.
    EmptyString { boundary: &'static str, field: &'static str },
    /// A field's bytes exceed a C4 limit.
    Oversize { boundary: &'static str, field: &'static str, bytes: usize, max: usize },
    /// A JSON value nests deeper than `MAX_JSON_DEPTH`.
    TooDeep { boundary: &'static str, field: &'static str, depth: usize, max: usize },
    /// A numeric range is invalid (start > end).
    InvalidRange { boundary: &'static str, field: &'static str, detail: String },
    /// A derived field disagrees with the field it derives from.
    Mismatch { boundary: &'static str, field: &'static str, detail: String },
}

impl fmt::Display for BoundaryViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryViolation::MissingField { boundary, field } => {
                write!(f, "{boundary}: missing field `{field}`")
            }
            BoundaryViolation::WrongType { boundary, field, expected } => {
                write!(
                    f,
                    "{boundary}: field `{field}` has the wrong JSON type (expected {expected})"
                )
            }
            BoundaryViolation::EmptyString { boundary, field } => {
                write!(f, "{boundary}: field `{field}` is empty")
            }
            BoundaryViolation::Oversize { boundary, field, bytes, max } => {
                write!(
                    f,
                    "{boundary}: field `{field}` is {bytes} bytes, exceeds limit of {max}"
                )
            }
            BoundaryViolation::TooDeep { boundary, field, depth, max } => {
                write!(
                    f,
                    "{boundary}: field `{field}` nests {depth} deep, exceeds limit of {max}"
                )
            }
            BoundaryViolation::InvalidRange { boundary, field, detail } => {
                write!(f, "{boundary}: field `{field}` has an invalid range: {detail}")
            }
            BoundaryViolation::Mismatch { boundary, field, detail } => {
                write!(f, "{boundary}: field `{field}` is inconsistent: {detail}")
            }
        }
    }
}

impl std::error::Error for BoundaryViolation {}

/// A required field: absent → `MissingField`, JSON null → `WrongType`
/// (null is a value of the wrong type, not an absence).
fn req_field<'a>(
    payload: &'a Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<&'a Value, BoundaryViolation> {
    match payload.get(field) {
        Some(v) if !v.is_null() => Ok(v),
        Some(_) => Err(BoundaryViolation::WrongType {
            boundary,
            field,
            expected: "non-null value",
        }),
        None => Err(BoundaryViolation::MissingField { boundary, field }),
    }
}

fn req_string<'a>(
    payload: &'a Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<&'a str, BoundaryViolation> {
    let v = req_field(payload, field, boundary)?;
    v.as_str().ok_or(BoundaryViolation::WrongType {
        boundary,
        field,
        expected: "string",
    })
}

fn req_nonempty_string<'a>(
    payload: &'a Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<&'a str, BoundaryViolation> {
    let s = req_string(payload, field, boundary)?;
    if s.is_empty() {
        return Err(BoundaryViolation::EmptyString { boundary, field });
    }
    Ok(s)
}

fn req_u64(
    payload: &Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<u64, BoundaryViolation> {
    let v = req_field(payload, field, boundary)?;
    v.as_u64().ok_or(BoundaryViolation::WrongType {
        boundary,
        field,
        expected: "unsigned integer",
    })
}

/// An optional string field: absent or null → `None`; any other
/// non-string value → `WrongType`.
fn opt_string<'a>(
    payload: &'a Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<Option<&'a str>, BoundaryViolation> {
    match payload.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_str().map(Some).ok_or(BoundaryViolation::WrongType {
            boundary,
            field,
            expected: "string or null",
        }),
    }
}

/// An optional non-empty string field: absent or null → `None`;
/// present must be a non-empty string, else `EmptyString` /
/// `WrongType`. Used for `sha256_raw` on skipped records (C7fix):
/// a `too_large` skip is never hashed, a `non_utf8` skip is.
fn opt_nonempty_string<'a>(
    payload: &'a Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<Option<&'a str>, BoundaryViolation> {
    match opt_string(payload, field, boundary)? {
        None => Ok(None),
        Some(s) if s.is_empty() => Err(BoundaryViolation::EmptyString { boundary, field }),
        Some(s) => Ok(Some(s)),
    }
}

fn check_depth(
    value: &Value,
    field: &'static str,
    boundary: &'static str,
) -> Result<(), BoundaryViolation> {
    if let Err(JsonLimitError::TooDeep { depth, max }) = check_value_depth(value) {
        return Err(BoundaryViolation::TooDeep { boundary, field, depth, max });
    }
    Ok(())
}

/// Shared shape of a normalized file record — the NormalizeStage
/// output (`kind: "file"`) and the ChunkStage filemeta record
/// (`kind: "filemeta"`) carry the same fields.
fn validate_file_record(
    payload: &Value,
    boundary: &'static str,
    kind: &'static str,
) -> Result<(), BoundaryViolation> {
    let k = req_string(payload, "kind", boundary)?;
    if k != kind {
        return Err(BoundaryViolation::WrongType {
            boundary,
            field: "kind",
            expected: kind,
        });
    }
    req_nonempty_string(payload, "corpus", boundary)?;
    req_nonempty_string(payload, "rel_path", boundary)?;
    req_u64(payload, "size_bytes", boundary)?;
    req_u64(payload, "mtime_unix", boundary)?;
    req_nonempty_string(payload, "sha256_raw", boundary)?;
    req_nonempty_string(payload, "content_id", boundary)?;
    // text_norm may legitimately be empty (an empty file normalizes
    // to "") — but it must be a string within MAX_DOC_BYTES.
    let text_norm = req_string(payload, "text_norm", boundary)?;
    if text_norm.len() > MAX_DOC_BYTES {
        return Err(BoundaryViolation::Oversize {
            boundary,
            field: "text_norm",
            bytes: text_norm.len(),
            max: MAX_DOC_BYTES,
        });
    }
    let chars = req_u64(payload, "text_norm_chars", boundary)?;
    let actual = text_norm.chars().count() as u64;
    if chars != actual {
        return Err(BoundaryViolation::Mismatch {
            boundary,
            field: "text_norm_chars",
            detail: format!("recorded {chars} but text_norm has {actual} chars"),
        });
    }
    opt_string(payload, "source_created", boundary)?;
    opt_string(payload, "source_published", boundary)?;
    opt_string(payload, "source_share_url", boundary)?;
    if let Some(extra) = payload.get("frontmatter_extra") {
        if !extra.is_null() {
            if !extra.is_object() {
                return Err(BoundaryViolation::WrongType {
                    boundary,
                    field: "frontmatter_extra",
                    expected: "object",
                });
            }
            check_depth(extra, "frontmatter_extra", boundary)?;
        }
    }
    check_depth(payload, "payload", boundary)?;
    Ok(())
}

/// Validate a NormalizeStage output record at the normalize→chunk
/// boundary. Skipped passthrough records (walk-marked `too_large` /
/// `non_utf8`, emitted unchanged) are checked for the walk shape they
/// must carry; normalized records go through the file-record check.
/// `sha256_raw` is OPTIONAL on skipped records (C7fix): WalkStage
/// never reads a `too_large` file, so it cannot hash it — hashing a
/// multi-GB file just to record a skip is wasteful — while a
/// `non_utf8` file IS read and hashed before the UTF-8 failure, so
/// it carries one. Both shapes pass; a skip record's identity is
/// corpus + rel_path + size_bytes. If `sha256_raw` IS present it
/// must still be a non-empty string. Pure and unit-testable.
pub fn validate_normalize_output(record: &Record) -> Result<(), BoundaryViolation> {
    const B: &'static str = "normalize-output";
    let p = &record.payload;
    if p.get("skipped").is_some() {
        let k = req_string(p, "kind", B)?;
        if k != "file" {
            return Err(BoundaryViolation::WrongType {
                boundary: B,
                field: "kind",
                expected: "file",
            });
        }
        req_nonempty_string(p, "corpus", B)?;
        req_nonempty_string(p, "rel_path", B)?;
        req_u64(p, "size_bytes", B)?;
        req_u64(p, "mtime_unix", B)?;
        // C7fix: optional — see the doc comment above. Every other
        // skipped-branch check is unchanged.
        opt_nonempty_string(p, "sha256_raw", B)?;
        req_nonempty_string(p, "skipped", B)?;
        check_depth(p, "payload", B)?;
        return Ok(());
    }
    validate_file_record(p, B, "file")
}

/// Validate a ChunkStage output record at the chunk→embed/graph
/// boundary: `filemeta` records go through the file-record check,
/// `chunk` records through the chunk check. Pure and unit-testable.
pub fn validate_chunking_output(record: &Record) -> Result<(), BoundaryViolation> {
    const B: &'static str = "chunk-output";
    let p = &record.payload;
    let kind = req_string(p, "kind", B)?;
    match kind {
        "filemeta" => validate_file_record(p, B, "filemeta"),
        "chunk" => {
            req_nonempty_string(p, "corpus", B)?;
            req_nonempty_string(p, "rel_path", B)?;
            req_nonempty_string(p, "content_id", B)?;
            req_nonempty_string(p, "chunk_id", B)?;
            req_u64(p, "chunk_idx", B)?;
            let start = req_u64(p, "body_start", B)?;
            let end = req_u64(p, "body_end", B)?;
            if start > end {
                return Err(BoundaryViolation::InvalidRange {
                    boundary: B,
                    field: "body_start/body_end",
                    detail: format!("body_start {start} > body_end {end}"),
                });
            }
            req_u64(p, "overlap_chars", B)?;
            let text = req_nonempty_string(p, "text", B)?;
            if text.len() > MAX_JSON_BYTES {
                return Err(BoundaryViolation::Oversize {
                    boundary: B,
                    field: "text",
                    bytes: text.len(),
                    max: MAX_JSON_BYTES,
                });
            }
            req_u64(p, "mtime_unix", B)?;
            opt_string(p, "source_created", B)?;
            opt_string(p, "source_published", B)?;
            check_depth(p, "payload", B)?;
            Ok(())
        }
        _ => Err(BoundaryViolation::WrongType {
            boundary: B,
            field: "kind",
            expected: "\"chunk\" or \"filemeta\"",
        }),
    }
}

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------

/// Sorted file walk shared by the run path and by run-id derivation
/// (CHIMNEY 10/10 D1): `WalkStage`, `chimney plan`, and
/// `ingest::derive_run_id` all walk through THIS function, so the
/// run-id can never drift from the files the run actually sees.
/// Entries sort by lexicographic byte order on the lossy path
/// string; `EXCLUDE_DIRS` + `extra_exclude` dir names are skipped.
/// A symlink to a directory reports `is_dir() == true` and IS
/// descended into; the walk stays deterministic because the sort
/// order and the exclusion rules are fixed. Public since D1;
/// formerly private with a hand-mirror in `chimney plan` (removed
/// — the mirror could drift).
pub fn collect_files(
    root: &Path,
    out: &mut Vec<PathBuf>,
    extra_exclude: &[String],
) -> std::io::Result<()> {
    let mut entries: Vec<PathBuf> = fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort_by(|a, b| {
        a.to_string_lossy()
            .as_bytes()
            .cmp(b.to_string_lossy().as_bytes())
    });
    for e in entries {
        let name = e
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default();
        if e.is_dir() {
            if !EXCLUDE_DIRS.contains(&name.as_str())
                && !extra_exclude.iter().any(|x| x == &name)
            {
                collect_files(&e, out, extra_exclude)?;
            }
        } else if e.is_file() {
            out.push(e);
        }
    }
    Ok(())
}

/// Extract: sorted file walk. Records kind="file".
pub struct WalkStage {
    pub root: PathBuf,
    pub corpus: String,
    pub max_file_bytes: u64,
    /// Corpus-specific extra dir names to skip (e.g. vendored third-party
    /// clones). Recorded in run-params.json. Empty for most corpora.
    pub extra_exclude: Vec<String>,
}

impl Stage for WalkStage {
    fn id(&self) -> &str {
        "walk"
    }
    fn kind(&self) -> StageKind {
        StageKind::Extract
    }
    fn checks(&self) -> Vec<Check> {
        vec![Check::RowCountBounds {
            min: 1,
            max: MAX_WALK_RECORDS,
        }]
    }
    fn run(&self, _input: &[Record]) -> Result<StageOutput, StageError> {
        let mut files = Vec::new();
        collect_files(&self.root, &mut files, &self.extra_exclude)
            .map_err(|e| StageError::Failed("walk".into(), format!("walk failed: {e}")))?;
        let mut records = Vec::with_capacity(files.len());
        let mut bytes_read = 0u64;
        for f in files {
            let rel = f
                .strip_prefix(&self.root)
                .map_err(|e| StageError::Failed("walk".into(), e.to_string()))?
                .to_string_lossy()
                .replace('\\', "/");
            let meta = fs::metadata(&f)
                .map_err(|e| StageError::Failed("walk".into(), format!("stat {rel}: {e}")))?;
            let size = meta.len();
            let mtime = meta
                .modified()
                .map_err(|e| StageError::Failed("walk".into(), e.to_string()))?
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if size > self.max_file_bytes {
                records.push(Record::new(json!({
                    "kind": "file", "corpus": self.corpus, "rel_path": rel,
                    "size_bytes": size, "mtime_unix": mtime,
                    "skipped": "too_large",
                })));
                continue;
            }
            let bytes = fs::read(&f)
                .map_err(|e| StageError::Failed("walk".into(), format!("read {rel}: {e}")))?;
            bytes_read += bytes.len() as u64;
            let sha_raw = sha256_hex(&bytes);
            match String::from_utf8(bytes) {
                Ok(text) => records.push(Record::new(json!({
                    "kind": "file", "corpus": self.corpus, "rel_path": rel,
                    "size_bytes": size, "mtime_unix": mtime,
                    "sha256_raw": sha_raw, "text": text,
                }))),
                Err(_) => records.push(Record::new(json!({
                    "kind": "file", "corpus": self.corpus, "rel_path": rel,
                    "size_bytes": size, "mtime_unix": mtime,
                    "sha256_raw": sha_raw, "skipped": "non_utf8",
                }))),
            }
        }
        let n = records.len();
        Ok(StageOutput {
            records,
            metrics: Metrics {
                records_read: 0,
                records_written: n,
                bytes_read,
                duration_ms: 0,
            },
        })
    }
}

/// Transform: normalize + frontmatter + content IDs.
pub struct NormalizeStage;

impl Stage for NormalizeStage {
    fn id(&self) -> &str {
        "normalize"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
    }
    fn checks(&self) -> Vec<Check> {
        vec![Check::RequiredFields(vec![
            "kind".into(),
            "corpus".into(),
            "rel_path".into(),
        ])]
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        let mut records = Vec::with_capacity(input.len());
        for r in input {
            let p = &r.payload;
            if p.get("skipped").is_some() || p.get("text").is_none() {
                records.push(r.clone());
                continue;
            }
            let text = p["text"].as_str().unwrap_or("");
            let norm = normalize_text(text);
            // Secret-scrub (CHIMNEY 10/10 C1): the scrub runs HERE, on the
            // canonical text, BEFORE content_id is computed — so every
            // downstream artifact (chunks, entities, embeddings input,
            // stored files) carries scrubbed text only, and all hashes
            // and the coverage check stay consistent over the scrubbed
            // text. sha256_raw still hashes the pre-scrub raw bytes: a
            // hash is not a leak. Frontmatter values are scrubbed too
            // (a share_url or extra key can carry a password/token).
            let norm = etl_scrub::scrub(&norm).into_owned();
            let (meta, _body) = parse_frontmatter(&norm);
            let meta: BTreeMap<String, String> = meta
                .into_iter()
                .map(|(k, v)| (k, etl_scrub::scrub(&v).into_owned()))
                .collect();
            let content_id = sha256_hex(norm.as_bytes());
            let mut payload = json!({
                "kind": "file",
                "corpus": p["corpus"], "rel_path": p["rel_path"],
                "size_bytes": p["size_bytes"], "mtime_unix": p["mtime_unix"],
                "sha256_raw": p["sha256_raw"],
                "content_id": content_id,
                "text_norm": norm,
                "text_norm_chars": norm.chars().count(),
                "source_created": meta.get("created"),
                "source_published": meta.get("published"),
                "source_share_url": meta.get("share_url"),
            });
            // keep any extra frontmatter keys deterministically
            let mut extra = BTreeMap::new();
            for (k, v) in &meta {
                if !["created", "published", "share_url"].contains(&k.as_str()) {
                    extra.insert(k.clone(), v.clone());
                }
            }
            if !extra.is_empty() {
                payload["frontmatter_extra"] = json!(extra);
            }
            records.push(Record::new(payload));
        }
        // C7 output gate: every record is validated at the
        // normalize→chunk boundary before it leaves the stage. This
        // crate has no quarantine path — the existing fail-closed
        // channel is StageError, which aborts the run with no manifest
        // sealed (same as ValidateStage downstream).
        for r in &records {
            validate_normalize_output(r)
                .map_err(|v| StageError::Failed("normalize".into(), v.to_string()))?;
        }
        let n = records.len();
        Ok(StageOutput {
            records,
            metrics: Metrics {
                records_read: input.len(),
                records_written: n,
                bytes_read: 0,
                duration_ms: 0,
            },
        })
    }
}

/// Transform: chunk files into 2000/200 paragraph-boundary chunks.
/// Emits kind="chunk" records plus kind="filemeta" records.
pub struct ChunkStage {
    pub size: usize,
    pub overlap: usize,
}

impl Stage for ChunkStage {
    fn id(&self) -> &str {
        "chunk"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
    }
    fn checks(&self) -> Vec<Check> {
        vec![Check::NoDuplicateIds]
    }
    fn contracts(&self) -> Vec<etl_schema::ContractRef> {
        // Parse-or-empty: run() fails closed on a broken shipped
        // contract, so a sealed run can never observe the empty case.
        // D2: this stage gates filemeta too (C5 was chunk-only).
        let mut refs = Vec::new();
        if let Ok(c) = etl_schema::chunk_contract() {
            refs.push(c.reference());
        }
        if let Ok(c) = etl_schema::filemeta_contract() {
            refs.push(c.reference());
        }
        refs
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        // The shipped chunk + filemeta contracts are load-bearing
        // gates: if either YAML is unusable, fail closed — never emit
        // unvalidated chunks or filemeta. E9: a thread-local
        // drift-mode override (if set) applies to the loaded
        // contracts — shipped contracts are all freeze, so this is a
        // no-op in production until a contract opts into warn/absorb.
        let contract = apply_override(etl_schema::chunk_contract().map_err(|e| {
            StageError::Failed(
                "chunk".into(),
                format!("shipped chunk contract unusable: {e}"),
            )
        })?);
        let filemeta_contract = apply_override(etl_schema::filemeta_contract().map_err(
            |e| {
                StageError::Failed(
                    "chunk".into(),
                    format!("shipped filemeta contract unusable: {e}"),
                )
            },
        )?);
        let mut records = Vec::new();
        for r in input {
            let p = &r.payload;
            if let Some(skip_reason) = p.get("skipped").and_then(|s| s.as_str()) {
                // KPX-191 (2026-11-25): a walk-skipped file (non_utf8 /
                // too_large — e.g. a byte-corrupted archive, which is
                // not valid UTF-8) was dropped HERE with no trace: the
                // run reported "nothing was rejected or quarantined"
                // while the item vanished. A skipped file is a
                // quarantine event, typed with the walk skip reason —
                // the exception register is the audit trail, and
                // ValidateStage already skips coverage for quarantined
                // files by design.
                let file_contract = etl_schema::file_contract().map_err(|e| {
                    StageError::Failed(
                        "chunk".into(),
                        format!("shipped file contract unusable: {e}"),
                    )
                })?;
                quarantine_record(QuarantinedRecord {
                    record_id: r.id.clone(),
                    stage: "chunk".to_string(),
                    contract: file_contract.name.clone(),
                    contract_version: file_contract.version.clone(),
                    violation_kind: skip_reason.to_string(),
                    reason: format!(
                        "walk skipped file ({skip_reason}): not ingested — {}",
                        p.get("rel_path").and_then(|s| s.as_str()).unwrap_or("")
                    ),
                    payload: p.clone(),
                });
                continue;
            }
            if p.get("text_norm").is_none() {
                continue;
            }
            let text = p["text_norm"].as_str().unwrap_or("");
            let content_id = p["content_id"].as_str().unwrap_or("");
            // filemeta keeps the full normalized text for coverage validation.
            // D2: the filemeta record carries the RAW inherited values
            // (no coercion — C5's opt_string_or_null is gone) and is
            // validated against the filemeta contract BEFORE it leaves
            // this stage. A violation quarantines the filemeta and the
            // whole file is skipped: its chunks would carry the same
            // bad values, and emitting chunks with no filemeta would
            // leave them uncoverage-checked. The quarantine record
            // carries corpus + rel_path, so ValidateStage skips
            // coverage for the file and the audit trail is complete.
            let filemeta = Record::new(json!({
                "kind": "filemeta",
                "corpus": p["corpus"], "rel_path": p["rel_path"],
                "size_bytes": p["size_bytes"], "mtime_unix": p["mtime_unix"],
                "sha256_raw": p["sha256_raw"], "content_id": content_id,
                "text_norm": text, "text_norm_chars": p["text_norm_chars"],
                "source_created": p["source_created"],
                "source_published": p["source_published"],
                "source_share_url": p["source_share_url"],
            }));
            // E9: the mode-aware gate — under freeze this rejects
            // exactly as before (quarantine); under warn/absorb the
            // record is accepted and its drift recorded in the run's
            // drift sink.
            if let Err(v) = gate(&filemeta_contract, &filemeta.payload) {
                quarantine_record(QuarantinedRecord::new(
                    &filemeta.id,
                    "chunk",
                    &filemeta_contract,
                    &v,
                    filemeta.payload,
                ));
                continue;
            }
            records.push(filemeta);
            for c in chunk_text(text, self.size, self.overlap) {
                // rel_path in the preimage: two files with identical bytes
                // must NOT share chunk_ids (found in diogenes: duplicate
                // files collided on content_id alone).
                let rel = p["rel_path"].as_str().unwrap_or("");
                let chunk_id = sha256_hex(
                    format!("chunk\x00{content_id}\x00{rel}\x00{}", c.idx).as_bytes(),
                );
                let record = Record::new(json!({
                    "kind": "chunk",
                    "corpus": p["corpus"], "rel_path": p["rel_path"],
                    "content_id": content_id, "chunk_id": chunk_id,
                    "chunk_idx": c.idx,
                    "body_start": c.body_start, "body_end": c.body_end,
                    "overlap_chars": c.overlap_chars,
                    "text": c.text,
                    "mtime_unix": p["mtime_unix"],
                    "source_created": p["source_created"],
                    "source_published": p["source_published"],
                }));
                // Contract gate (CHIMNEY 10/10 C5 + E9 drift modes):
                // every chunk record is validated against the shipped
                // chunk contract BEFORE it leaves this stage. Under
                // freeze a violation quarantines the record with the
                // typed reason — never a panic, never a silent drop.
                // Under warn/absorb the record is accepted and its
                // drift recorded in the run's drift sink. (In practice
                // this stage's own construction is well-formed; the
                // gate catches malformed fields inherited from
                // upstream records, e.g. a non-string frontmatter
                // value smuggled through normalize.)
                if let Err(v) = gate(&contract, &record.payload) {
                    quarantine_record(QuarantinedRecord::new(
                        &record.id,
                        "chunk",
                        &contract,
                        &v,
                        record.payload,
                    ));
                    continue;
                }
                records.push(record);
            }
        }
        // C7 output gate: every record is validated at the
        // chunk→embed/graph boundary before it leaves the stage. This
        // crate has no quarantine path — the existing fail-closed
        // channel is StageError, which aborts the run with no manifest
        // sealed (same as ValidateStage downstream).
        for r in &records {
            validate_chunking_output(r)
                .map_err(|v| StageError::Failed("chunk".into(), v.to_string()))?;
        }
        let n = records.len();
        Ok(StageOutput {
            records,
            metrics: Metrics {
                records_read: input.len(),
                records_written: n,
                bytes_read: 0,
                duration_ms: 0,
            },
        })
    }
}

/// Resolve the `nv-embed` binary the embed stage spawns.
///
/// Branch-agnostic, fail-closed resolution order:
/// 1. `NV_EMBED_BIN` env var (explicit path; same convention as the
///    `etl-embed` provider binaries — a set-but-missing path is an
///    error, never silently skipped).
/// 2. `nv-embed` on `PATH`.
/// 3. `nv-embed` next to the current executable (cargo places every
///    workspace binary in one target dir, so a `cargo build` of the
///    workspace makes this work with no configuration).
///
/// No hardcoded absolute paths: nothing here names a worktree.
/// Returns Err naming the fix when no binary is found.
pub fn resolve_nv_embed_bin() -> Result<PathBuf, String> {
    resolve_nv_embed_bin_from(
        std::env::var("NV_EMBED_BIN").ok(),
        std::env::var_os("PATH"),
        std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|p| p.to_path_buf())),
    )
}

/// Pure form of [`resolve_nv_embed_bin`]: inputs injected so tests can
/// exercise every branch without touching process env.
fn resolve_nv_embed_bin_from(
    env_bin: Option<String>,
    path_var: Option<std::ffi::OsString>,
    exe_dir: Option<PathBuf>,
) -> Result<PathBuf, String> {
    if let Some(p) = env_bin.filter(|s| !s.trim().is_empty()) {
        let p = PathBuf::from(&p);
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!(
            "NV_EMBED_BIN={} does not exist or is not a file; set it to the built nv-embed binary",
            p.display()
        ));
    }
    if let Some(p) = path_var.and_then(|pv| find_on_path("nv-embed", &pv)) {
        return Ok(p);
    }
    if let Some(dir) = exe_dir {
        let p = dir.join("nv-embed");
        if p.is_file() {
            return Ok(p);
        }
    }
    Err("no nv-embed binary found: set NV_EMBED_BIN to its path, put nv-embed on PATH, or run `cargo build -p nv-embed` so it sits next to this binary".to_string())
}

/// `PATH` lookup for `name` (no external `which` dependency).
fn find_on_path(name: &str, path_var: &std::ffi::OsStr) -> Option<PathBuf> {
    std::env::split_paths(path_var)
        .map(|d| d.join(name))
        .find(|p| p.is_file())
}

/// Transform: embed chunk texts via the Rust `nv-embed` binary
/// (subprocess). The raw credential never enters this process; the
/// binary fetches a surrogate from authd. No Python anywhere on this
/// path (CHIMNEY 10/10, W2).
pub struct EmbedStage {
    /// Path to the `nv-embed` binary to spawn. Resolve with
    /// [`resolve_nv_embed_bin`] (env var / PATH / next-to-exe);
    /// never a hardcoded worktree path.
    pub embed_bin: PathBuf,
    pub model: String,
    pub enabled: bool,
    /// If Some, skip the embed binary and read pre-computed embeddings
    /// from this JSONL file (chunk_id, embedding, model, model_version
    /// per line). Resume path for orphaned embed outputs. Recorded in
    /// run-params.
    pub embeddings_file: Option<PathBuf>,
    /// Per-run egress opt-in (CHIMNEY 10/10 D5): when true, the
    /// spawned `nv-embed` gets `--allow-egress`. Set by the driver
    /// from ITS gate decision — the stage never opts in on its own.
    /// Ignored when the stage is disabled or the resume path runs
    /// (no child is spawned either way).
    pub allow_egress: bool,
    /// Sink for the per-batch egress tuples the child reports in its
    /// `model.json` `egress_batches` array (D5). The driver reads it
    /// after the pipeline and records it in run-summary.json. `None`
    /// = no sink (unit tests, or callers that don't need receipts —
    /// the child still writes its own model.json either way).
    pub egress_sink: Option<Arc<Mutex<Vec<EgressBatch>>>>,
}

impl Stage for EmbedStage {
    fn id(&self) -> &str {
        "embed"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
    }
    fn contracts(&self) -> Vec<etl_schema::ContractRef> {
        // D2: this stage enforces the embedding contract on every
        // row it joins, so it records it — but only when enabled:
        // a disabled stage enforces nothing, and the manifest's
        // contract list is an audit claim, not a wishlist.
        // Parse-or-empty, same as ChunkStage: run() fails closed on
        // a broken shipped contract, so a sealed run never sees this
        // empty.
        let mut refs = Vec::new();
        if self.enabled {
            if let Ok(c) = etl_schema::embedding_contract() {
                refs.push(c.reference());
            }
        }
        refs
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        if !self.enabled {
            return Ok(StageOutput {
                records: input.to_vec(),
                metrics: Metrics {
                    records_read: input.len(),
                    records_written: input.len(),
                    bytes_read: 0,
                    duration_ms: 0,
                },
            });
        }
        let chunks: Vec<&Record> = input
            .iter()
            .filter(|r| r.payload.get("kind").and_then(|k| k.as_str()) == Some("chunk"))
            .collect();
        // Deterministic input order: (rel_path, chunk_idx).
        let mut ordered: Vec<&Record> = chunks;
        ordered.sort_by(|a, b| {
            let ka = (
                a.payload["rel_path"].as_str().unwrap_or(""),
                a.payload["chunk_idx"].as_u64().unwrap_or(0),
            );
            let kb = (
                b.payload["rel_path"].as_str().unwrap_or(""),
                b.payload["chunk_idx"].as_u64().unwrap_or(0),
            );
            ka.cmp(&kb)
        });
        let tmp = std::env::temp_dir().join(format!("ingest-embed-{}", std::process::id()));
        let in_path = tmp.with_extension("in.jsonl");
        let out_path = tmp.with_extension("out.jsonl");
        let model_path = tmp.with_extension("model.json");
        {
            let mut w = String::new();
            for r in &ordered {
                let cid = r.payload["chunk_id"].as_str().unwrap_or("");
                w.push_str(&serde_json::to_string(&json!({
                    "chunk_id": cid, "text": r.payload["text"],
                })).unwrap_or_default());
                w.push('\n');
            }
            fs::write(&in_path, w)
                .map_err(|e| StageError::Failed("embed".into(), format!("write input: {e}")))?;
        }
        let t0 = std::time::Instant::now();
        // Resume path: if a pre-computed embeddings file was supplied, skip
        // the embed binary entirely and read it directly.
        let out_text = if let Some(ref ef) = self.embeddings_file {
            // Bounded (C2): provider output is capped; an oversized
            // embeddings file fails cleanly, never OOMs.
            read_file_to_string_capped(ef, DEFAULT_MAX_PROVIDER_BYTES).map_err(|e| {
                StageError::Failed("embed".into(), format!("read embeddings_file: {e}"))
            })?
        } else {
            // The nv-embed CLI is a drop-in for the old Python script's:
            // <in.jsonl> <out.jsonl> <model.json> [model] — same input
            // format, same output/model.json formats. The driver's
            // per-run egress opt-in is forwarded as --allow-egress
            // (D5): without it the child fails its own gate, so an
            // opted-in ingest run would fail at the embed stage.
            let mut cmd = Command::new(&self.embed_bin);
            cmd.arg(&in_path)
                .arg(&out_path)
                .arg(&model_path)
                .arg(&self.model);
            if self.allow_egress {
                cmd.arg("--allow-egress");
            }
            let status = cmd.status().map_err(|e| {
                StageError::Failed(
                    "embed".into(),
                    format!("spawn nv-embed ({}): {e}", self.embed_bin.display()),
                )
            })?;
            if !status.success() {
                return Err(StageError::Failed(
                    "embed".into(),
                    format!("nv-embed exited {status} (see stderr); retry trail in run log"),
                ));
            }
            // Bounded (C2): glue output is provider output; capped.
            read_file_to_string_capped(&out_path, DEFAULT_MAX_PROVIDER_BYTES).map_err(|e| {
                StageError::Failed("embed".into(), format!("read output: {e}"))
            })?
        };
        // Join embeddings back by chunk_id. Fail closed on any miss.
        // Schema-contract gate (CHIMNEY 10/10 D2 + E9 drift modes):
        // every embedding row — from the spawned binary AND from the
        // --embeddings-file resume path (both feed out_text) — is
        // validated against the shipped embedding contract BEFORE it
        // joins. Shape-only: this stage has no provider table, so
        // dims are not checked here; the loader enforces dims per
        // resolved model. Under freeze a violation fails the run
        // closed (this stage has no quarantine path — same as its
        // parse errors); under warn/absorb the row joins and its
        // drift is recorded in the run's drift sink. This is the
        // Fivetran case: provider-output shape drift, caught where
        // the shape arrives.
        let embedding_contract = apply_override(etl_schema::embedding_contract().map_err(
            |e| {
                StageError::Failed(
                    "embed".into(),
                    format!("shipped embedding contract unusable: {e}"),
                )
            },
        )?);
        let mut emb: BTreeMap<String, (Vec<f64>, String, String)> = BTreeMap::new();
        for line in out_text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(line)
                .map_err(|e| StageError::Failed("embed".into(), format!("parse nv-embed output: {e}")))?;
            if let Err(violation) = gate(&embedding_contract, &v) {
                return Err(StageError::Failed(
                    "embed".into(),
                    format!(
                        "contract violation ({} v{}): {}",
                        embedding_contract.name, embedding_contract.version, violation
                    ),
                ));
            }
            let cid = v["chunk_id"].as_str().unwrap_or("").to_string();
            let vec: Vec<f64> = serde_json::from_value(v["embedding"].clone()).map_err(|e| {
                StageError::Failed("embed".into(), format!("bad embedding vector: {e}"))
            })?;
            emb.insert(
                cid,
                (
                    vec,
                    v["model"].as_str().unwrap_or("").to_string(),
                    v["model_version"].as_str().unwrap_or("").to_string(),
                ),
            );
        }
        // Bounded (C2): the model sidecar is a small file the glue
        // wrote. Missing/unreadable still falls back to {} (legacy
        // behavior), but an oversized file fails closed — never
        // silently swallowed, never OOMing.
        let model_info: Value = match read_file_to_string_capped(
            &model_path,
            DEFAULT_MAX_PROVIDER_BYTES,
        ) {
            Ok(t) => serde_json::from_str(&t).unwrap_or(json!({})),
            Err(e @ BoundedReadError::TooLarge { .. }) => {
                return Err(StageError::Failed(
                    "embed".into(),
                    format!("read model file: {e}"),
                ));
            }
            Err(_) => json!({}),
        };
        // D5: per-batch egress tuples from the child's model.json.
        // Only when the child actually ran (the resume path sends
        // nothing off-box, so it has no tuples and no model.json).
        // A child that ran but reports no `egress_batches` array
        // predates per-batch receipts — fail closed: the run's
        // receipts would silently omit every batch it sent. (The
        // stage transports the tuples; it does not verify the content
        // hashes — it does not know the child's batching, so it
        // cannot recompute them. An auditor recomputes from the
        // input file + the batch size; the chunk records' sealed
        // `embedding_model` cross-checks the count.)
        if self.embeddings_file.is_none() {
            match model_info.get("egress_batches") {
                Some(b) => {
                    let batches: Vec<EgressBatch> =
                        serde_json::from_value(b.clone()).map_err(|e| {
                            StageError::Failed(
                                "embed".into(),
                                format!("child model.json egress_batches unparsable: {e} Fix: rebuild nv-embed from this worktree (its model.json must carry an egress_batches array of per-batch provenance tuples)"),
                            )
                        })?;
                    if let Some(sink) = &self.egress_sink {
                        let mut guard = sink.lock().map_err(|_| {
                            StageError::Failed(
                                "embed".into(),
                                "egress sink lock poisoned: the driver failed while holding it Fix: re-run the ingest".to_string(),
                            )
                        })?;
                        guard.extend(batches);
                    }
                }
                None => {
                    return Err(StageError::Failed(
                        "embed".into(),
                        "child model.json has no egress_batches array — the nv-embed binary predates per-batch egress receipts Fix: rebuild nv-embed from this worktree, or point --embed-bin at a current build".to_string(),
                    ));
                }
            }
        }
        let _ = fs::remove_file(&in_path);
        let _ = fs::remove_file(&out_path);
        let _ = fs::remove_file(&model_path);

        let mut records: Vec<Record> = Vec::with_capacity(input.len());
        for r in input {
            if r.payload.get("kind").and_then(|k| k.as_str()) != Some("chunk") {
                records.push(r.clone());
                continue;
            }
            let cid = r.payload["chunk_id"].as_str().unwrap_or("");
            let (vec, model, version) = emb.remove(cid).ok_or_else(|| {
                StageError::Failed("embed".into(), format!("missing embedding for {cid}"))
            })?;
            let mut payload = r.payload.clone();
            payload["embedding"] = json!(vec);
            payload["embedding_dim"] = json!(vec.len());
            payload["embedding_model"] = json!(model);
            payload["embedding_model_version"] = json!(version);
            records.push(Record::new(payload));
        }
        if !emb.is_empty() {
            return Err(StageError::Failed(
                "embed".into(),
                format!("{} unjoined embeddings (input/output mismatch)", emb.len()),
            ));
        }
        let n = records.len();
        eprintln!(
            "[embed] model_info={}",
            serde_json::to_string(&model_info).unwrap_or_default()
        );
        Ok(StageOutput {
            records,
            metrics: Metrics {
                records_read: input.len(),
                records_written: n,
                bytes_read: 0,
                duration_ms: t0.elapsed().as_millis() as u64,
            },
        })
    }
}

/// Transform: deterministic rules-based entity/edge extraction per chunk.
pub struct GraphStage;

impl Stage for GraphStage {
    fn id(&self) -> &str {
        "graph"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
    }
    fn checks(&self) -> Vec<Check> {
        vec![Check::NoDuplicateIds]
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        let mut records: Vec<Record> = Vec::with_capacity(input.len());
        let mut seen_entities: BTreeSet<String> = BTreeSet::new();
        let mut seen_edges: BTreeSet<String> = BTreeSet::new();
        for r in input {
            records.push(r.clone());
            if r.payload.get("kind").and_then(|k| k.as_str()) != Some("chunk") {
                continue;
            }
            let text = r.payload["text"].as_str().unwrap_or("");
            let chunk_id = r.payload["chunk_id"].as_str().unwrap_or("");
            let corpus = r.payload["corpus"].as_str().unwrap_or("");
            let mut ents = extract_entities(text);
            if ents.len() > MAX_ENTITIES_PER_CHUNK {
                ents.truncate(MAX_ENTITIES_PER_CHUNK);
            }
            let mut ids: Vec<String> = Vec::with_capacity(ents.len());
            for e in &ents {
                let id = entity_id(&e.kind, &e.value);
                ids.push(id.clone());
                if seen_entities.insert(id.clone()) {
                    records.push(Record::new(json!({
                        "kind": "entity", "entity_id": id,
                        "entity_kind": e.kind, "value": e.value,
                        "chunk_id": chunk_id, "corpus": corpus,
                    })));
                }
            }
            for i in 0..ids.len() {
                for j in (i + 1)..ids.len() {
                    let eid = edge_id(&ids[i], &ids[j], chunk_id);
                    if seen_edges.insert(eid.clone()) {
                        records.push(Record::new(json!({
                            "kind": "edge", "edge_id": eid,
                            "a": ids[i], "b": ids[j],
                            "chunk_id": chunk_id, "corpus": corpus,
                        })));
                    }
                }
            }
        }
        let n = records.len();
        Ok(StageOutput {
            records,
            metrics: Metrics {
                records_read: input.len(),
                records_written: n,
                bytes_read: 0,
                duration_ms: 0,
            },
        })
    }
}

/// Transform: fail-closed validation. Returns input unchanged; any violation
/// is a StageError (aborts the run, no manifest sealed).
pub struct ValidateStage {
    pub embed_enabled: bool,
}

impl Stage for ValidateStage {
    fn id(&self) -> &str {
        "validate"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        let fail = |d: String| StageError::Failed("validate".into(), d);
        // Files that lost a chunk to contract quarantine (CHIMNEY 10/10
        // C5): their coverage is incomplete BY DESIGN — the quarantine
        // file is the audit trail. The coverage check below skips them;
        // aborting the run for a record we deliberately dropped would
        // defeat the quarantine.
        let quarantined_files: BTreeSet<(String, String)> = quarantine_snapshot()
            .iter()
            .filter_map(|q| {
                let corpus = q.payload.get("corpus")?.as_str()?;
                let rel = q.payload.get("rel_path")?.as_str()?;
                Some((corpus.to_string(), rel.to_string()))
            })
            .collect();
        let mut chunk_ids: BTreeSet<&str> = BTreeSet::new();
        let mut chunks_per_file: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        let mut dim: Option<usize> = None;
        // body text per file for coverage check
        let mut file_text: BTreeMap<(&str, &str), &str> = BTreeMap::new();
        let mut file_bodies: BTreeMap<(&str, &str), Vec<(&str, usize, usize)>> = BTreeMap::new();

        for r in input {
            let kind = r.payload.get("kind").and_then(|k| k.as_str()).unwrap_or("");
            match kind {
                "chunk" => {
                    let text = r.payload["text"].as_str().ok_or_else(|| fail("chunk missing text".into()))?;
                    if text.is_empty() {
                        return Err(fail("empty chunk text".into()));
                    }
                    let cid = r.payload["chunk_id"].as_str().unwrap_or("");
                    if !chunk_ids.insert(cid) {
                        return Err(fail(format!("duplicate chunk_id {cid}")));
                    }
                    let key = (
                        r.payload["corpus"].as_str().unwrap_or(""),
                        r.payload["rel_path"].as_str().unwrap_or(""),
                    );
                    *chunks_per_file.entry(key).or_insert(0) += 1;
                    file_bodies.entry(key).or_default().push((
                        cid,
                        r.payload["body_start"].as_u64().unwrap_or(0) as usize,
                        r.payload["body_end"].as_u64().unwrap_or(0) as usize,
                    ));
                    if self.embed_enabled {
                        let emb = r.payload.get("embedding").ok_or_else(|| {
                            fail(format!("chunk {cid} missing embedding"))
                        })?;
                        let v: Vec<f64> = serde_json::from_value(emb.clone())
                            .map_err(|_| fail(format!("chunk {cid} bad embedding")))?;
                        if v.is_empty() {
                            return Err(fail(format!("chunk {cid} empty embedding")));
                        }
                        match dim {
                            None => dim = Some(v.len()),
                            Some(d) if d != v.len() => {
                                return Err(fail(format!(
                                    "chunk {cid} embedding dim {} != {d}",
                                    v.len()
                                )))
                            }
                            _ => {}
                        }
                        if r.payload.get("embedding_model").is_none() {
                            return Err(fail(format!("chunk {cid} missing embedding_model")));
                        }
                    }
                }
                "filemeta" => {
                    let key = (
                        r.payload["corpus"].as_str().unwrap_or(""),
                        r.payload["rel_path"].as_str().unwrap_or(""),
                    );
                    file_text.insert(key, r.payload["text_norm"].as_str().unwrap_or(""));
                }
                _ => {}
            }
        }
        // Coverage: concat of chunk bodies (in body_start order) == text_norm.
        for (key, text) in &file_text {
            if quarantined_files.contains(&(key.0.to_string(), key.1.to_string())) {
                continue;
            }
            let t: &str = text;
            if t.is_empty() {
                continue;
            }
            let mut bodies = file_bodies.remove(key).unwrap_or_default();
            if bodies.is_empty() {
                return Err(fail(format!(
                    "filemeta {}/{} has no chunks",
                    key.0, key.1
                )));
            }
            bodies.sort_by_key(|b| b.1);
            let chars: Vec<char> = t.chars().collect();
            let mut rebuilt = String::new();
            let mut pos = 0usize;
            for (_, s, e) in &bodies {
                if *e > chars.len() || *s > *e || *s < pos {
                    return Err(fail(format!("file {}/{} body range out of bounds/overlap", key.0, key.1)));
                }
                // gap between previous body end and this body start holds the
                // paragraph separators — include verbatim
                rebuilt.push_str(&chars[pos..*s].iter().collect::<String>());
                rebuilt.push_str(&chars[*s..*e].iter().collect::<String>());
                pos = *e;
            }
            rebuilt.push_str(&chars[pos..].iter().collect::<String>());
            if rebuilt != *t {
                return Err(fail(format!(
                    "file {}/{} chunk coverage mismatch (rebuilt {} chars vs {} chars)",
                    key.0,
                    key.1,
                    rebuilt.chars().count(),
                    chars.len()
                )));
            }
        }
        let n = input.len();
        Ok(StageOutput {
            records: input.to_vec(),
            metrics: Metrics {
                records_read: n,
                records_written: n,
                bytes_read: 0,
                duration_ms: 0,
            },
        })
    }
}

/// Load: write hash-chained JSONL outputs. Sorts deterministically first.
pub struct LoadStage {
    pub out_dir: PathBuf,
}

fn write_chained_jsonl(
    path: &Path,
    items: &[(String, Value)],
    line_contract: &etl_schema::Contract,
) -> std::io::Result<usize> {
    use std::io::{BufWriter, Write};
    let f = fs::File::create(path)?;
    let mut out = BufWriter::with_capacity(1 << 20, f);
    let mut prev = "GENESIS".to_string();
    for (i, (rid, payload)) in items.iter().enumerate() {
        let canonical = serde_json::to_string(payload).unwrap_or_default();
        let line_hash = sha256_hex(format!("{prev}\x00{canonical}").as_bytes());
        let line = json!({
            "seq": i, "prev_hash": prev, "record_id": rid,
            "payload": payload, "line_hash": line_hash,
        });
        // Envelope gate (D2): every line validates against the
        // chained-line contract before it is written. Well-formed by
        // construction — this is defense-in-depth, and it fails the
        // run closed (typed io error) instead of writing a bad line.
        if let Err(v) = line_contract.validate(&line) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "contract violation ({} v{}): {}",
                    line_contract.name, line_contract.version, v
                ),
            ));
        }
        out.write_all(serde_json::to_string(&line).unwrap_or_default().as_bytes())?;
        out.write_all(b"\n")?;
        prev = line_hash;
    }
    out.flush()?;
    Ok(items.len())
}

/// The contracts LoadStage enforces + records (D2): one per dataset
/// this stage writes (file, filemeta, chunk, entity, edge,
/// quarantine, chained-line, run-params), plus the manifest version
/// the sealed manifest will conform to. Parse-or-empty per contract —
/// run() fails closed on a broken one, so a sealed run never sees a
/// gap. The run-params map is built from the same list in run();
/// the fixture test asserts the two agree.
fn load_stage_contracts() -> Vec<etl_schema::Contract> {
    let mut contracts = Vec::new();
    for f in [
        etl_schema::file_contract,
        etl_schema::filemeta_contract,
        etl_schema::chunk_contract,
        etl_schema::entity_contract,
        etl_schema::edge_contract,
        etl_schema::quarantine_contract,
        etl_schema::chained_line_contract,
        etl_schema::run_params_contract,
        etl_schema::manifest_contract,
    ] {
        if let Ok(c) = f() {
            contracts.push(c);
        }
    }
    contracts
}

impl Stage for LoadStage {
    fn id(&self) -> &str {
        "load"
    }
    fn kind(&self) -> StageKind {
        StageKind::Load
    }
    fn contracts(&self) -> Vec<etl_schema::ContractRef> {
        // This stage enforces every ingest-run dataset contract it
        // writes (D2) and records the manifest version the sealed
        // manifest will conform to. Parse-or-empty, same as
        // ChunkStage: run() fails closed on a broken shipped
        // contract, so a sealed run never sees this empty.
        load_stage_contracts()
            .iter()
            .map(|c| c.reference())
            .collect()
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        // The contracts this stage enforces come from the shipped
        // YAMLs, not from hardcoded strings — a broken shipped
        // contract fails the run closed, never a silent gap in the
        // audit trail.
        let load_contract = |name: &str,
                             f: fn() -> Result<
            etl_schema::Contract,
            etl_schema::ContractError,
        >|
         -> Result<etl_schema::Contract, StageError> {
            // E9: a thread-local drift-mode override (if set) applies
            // to every loaded contract — the mode only matters where
            // the mode-aware gate() is called (the payload gate
            // below); the self-constructed-artifact gates
            // (chained-line, quarantine, run-params) stay strict
            // validate() and ignore the mode.
            f().map(apply_override).map_err(|e| {
                StageError::Failed(
                    "load".into(),
                    format!("shipped {name} contract unusable: {e}"),
                )
            })
        };
        let file_contract = load_contract("file", etl_schema::file_contract)?;
        let filemeta_contract =
            load_contract("filemeta", etl_schema::filemeta_contract)?;
        let chunk_contract = load_contract("chunk", etl_schema::chunk_contract)?;
        let entity_contract = load_contract("entity", etl_schema::entity_contract)?;
        let edge_contract = load_contract("edge", etl_schema::edge_contract)?;
        let quarantine_contract =
            load_contract("quarantine", etl_schema::quarantine_contract)?;
        let chained_line_contract =
            load_contract("chained-line", etl_schema::chained_line_contract)?;
        let run_params_contract =
            load_contract("run-params", etl_schema::run_params_contract)?;
        let manifest_contract =
            load_contract("manifest", etl_schema::manifest_contract)?;
        fs::create_dir_all(&self.out_dir)
            .map_err(|e| StageError::Failed("load".into(), format!("mkdir out: {e}")))?;
        let mut files: Vec<(String, Value)> = vec![];
        let mut chunks: Vec<(String, Value)> = vec![];
        let mut entities: Vec<(String, Value)> = vec![];
        let mut edges: Vec<(String, Value)> = vec![];
        let mut seen: BTreeSet<String> = BTreeSet::new();
        for r in input {
            let kind = r.payload.get("kind").and_then(|k| k.as_str()).unwrap_or("");
            // Global dedupe of entities/edges by their content id.
            let dedupe_key = match kind {
                "entity" => r.payload["entity_id"].as_str().unwrap_or("").to_string(),
                "edge" => r.payload["edge_id"].as_str().unwrap_or("").to_string(),
                _ => String::new(),
            };
            if !dedupe_key.is_empty() && !seen.insert(dedupe_key) {
                continue;
            }
            // Payload gate (D2 + E9 drift modes): every record
            // validates against its dataset's contract BEFORE it is
            // written. Under freeze this stage has no quarantine
            // path (it drains the quarantine), so a violation aborts
            // the run with the typed reason. Under warn/absorb the
            // record is written and its drift recorded in the run's
            // drift sink. Upstream gates should have caught
            // everything; this is the last line.
            let gate_contract: Option<&etl_schema::Contract> = match kind {
                "file" => Some(&file_contract),
                "filemeta" => Some(&filemeta_contract),
                "chunk" => Some(&chunk_contract),
                "entity" => Some(&entity_contract),
                "edge" => Some(&edge_contract),
                _ => None,
            };
            if let Some(c) = gate_contract {
                if let Err(v) = gate(c, &r.payload) {
                    return Err(StageError::Failed(
                        "load".into(),
                        format!(
                            "contract violation ({} v{}): {} (record {})",
                            c.name, c.version, v, r.id
                        ),
                    ));
                }
            }
            let item = (r.id.clone(), r.payload.clone());
            match kind {
                "file" | "filemeta" => files.push(item),
                "chunk" => chunks.push(item),
                "entity" => entities.push(item),
                "edge" => edges.push(item),
                _ => {}
            }
        }
        // Deterministic sort orders.
        files.sort_by(|a, b| {
            a.1["rel_path"]
                .as_str()
                .unwrap_or("")
                .cmp(b.1["rel_path"].as_str().unwrap_or(""))
        });
        chunks.sort_by(|a, b| {
            (
                a.1["rel_path"].as_str().unwrap_or(""),
                a.1["chunk_idx"].as_u64().unwrap_or(0),
            )
                .cmp(&(
                    b.1["rel_path"].as_str().unwrap_or(""),
                    b.1["chunk_idx"].as_u64().unwrap_or(0),
                ))
        });
        entities.sort_by(|a, b| a.0.cmp(&b.0));
        edges.sort_by(|a, b| a.0.cmp(&b.0));

        let w = |name: &str, items: &[(String, Value)]| {
            write_chained_jsonl(&self.out_dir.join(name), items, &chained_line_contract)
                .map_err(|e| StageError::Failed("load".into(), format!("write {name}: {e}")))
        };
        w("files.jsonl", &files)?;
        w("chunks.jsonl", &chunks)?;
        w("entities.jsonl", &entities)?;
        w("edges.jsonl", &edges)?;

        // quarantine.jsonl (CHIMNEY 10/10 C5): records the chunk stage
        // quarantined for contract violations, hash-chained like the
        // other outputs. Always written, even when empty: the file's
        // presence proves the gate ran; its absence would be ambiguous.
        let quarantined = drain_quarantine();
        let qitems: Vec<(String, Value)> = quarantined
            .iter()
            .map(|q| {
                (
                    q.record_id.clone(),
                    serde_json::to_value(q).unwrap_or(json!({})),
                )
            })
            .collect();
        // Quarantine payloads validate too (D2): they are built from
        // the QuarantinedRecord struct, so this is defense-in-depth —
        // a drifted struct must fail the run, not write a bad file.
        for (_, payload) in &qitems {
            if let Err(v) = quarantine_contract.validate(payload) {
                return Err(StageError::Failed(
                    "load".into(),
                    format!(
                        "contract violation ({} v{}): {}",
                        quarantine_contract.name, quarantine_contract.version, v
                    ),
                ));
            }
        }
        w("quarantine.jsonl", &qitems)?;

        // run-params.json: every determinism parameter, recorded.
        // The contracts map is built from the loaded contracts, not
        // hardcoded — a new enforced contract appears here by
        // construction, and a drifted version cannot sneak in.
        let mut contracts_map = serde_json::Map::new();
        for c in [
            &file_contract,
            &filemeta_contract,
            &chunk_contract,
            &entity_contract,
            &edge_contract,
            &quarantine_contract,
            &chained_line_contract,
            &run_params_contract,
            &manifest_contract,
        ] {
            contracts_map.insert(c.name.clone(), json!(c.version.clone()));
        }
        let params = json!({
            "chunk_size_chars": CHUNK_SIZE,
            "chunk_overlap_chars": CHUNK_OVERLAP,
            "chunk_boundary": "paragraph (blank-line split), greedy; overlong paragraphs hard-split",
            "max_file_bytes": MAX_FILE_BYTES,
            "exclude_dirs": EXCLUDE_DIRS,
            "contracts": contracts_map,
            "quarantined_records": quarantined.len(),
            "quarantine_file": "quarantine.jsonl",
            "normalize": "unicode NFC; CRLF/CR->LF; trailing whitespace stripped per line; 3+ blank lines -> 1; single trailing LF",
            "content_id": "sha256_hex(normalized_text)",
            "chunk_id": "sha256_hex('chunk' || 0x00 || content_id || 0x00 || rel_path || 0x00 || chunk_idx)",
            "entity_id": "sha256_hex('entity' || 0x00 || kind || 0x00 || value)",
            "edge_id": "sha256_hex('edge' || 0x00 || a || 0x00 || b || 0x00 || chunk_id), a<=b",
            "jsonl_chaining": "line_hash = sha256_hex(prev_hash || 0x00 || canonical_payload_json); genesis prev_hash='GENESIS'",
            "record_id": "blake2b-256 (ingest-core, sealed scaffold primitive) over canonical payload",
            "walk_order": "lexicographic byte order on '/'-joined relative paths",
            "entity_scanners": ["email","url","uuid","ipv4","date(YYYY-MM-DD)","hexhash(40/64)","semver","filepath"],
            "max_entities_per_chunk": MAX_ENTITIES_PER_CHUNK,
            "frontmatter": "--- fenced flat key: value; created/published/share_url preserved as source timestamps",
            "secret_scrub": "etl-scrub at normalize (before content_id): API keys, bearer/basic tokens, JWTs, URL passwords, key=value secrets, PEM private keys, high-entropy tokens redacted to [REDACTED]; sha256 hex digests, UUIDs, and URLs without passwords preserved; sha256_raw still hashes pre-scrub raw bytes",
        });
        // Gate (D2): run-params validates against its own contract
        // before it is written — the file that records the contracts
        // is itself contracted.
        if let Err(v) = run_params_contract.validate(&params) {
            return Err(StageError::Failed(
                "load".into(),
                format!(
                    "contract violation ({} v{}): {}",
                    run_params_contract.name, run_params_contract.version, v
                ),
            ));
        }
        let params_json = serde_json::to_string_pretty(&params)
            .map_err(|e| StageError::Failed("load".into(), format!("serialize run-params: {e}")))?;
        fs::write(self.out_dir.join("run-params.json"), params_json)
            .map_err(|e| StageError::Failed("load".into(), format!("write run-params: {e}")))?;

        let n = input.len();
        Ok(StageOutput {
            records: input.to_vec(),
            metrics: Metrics {
                records_read: n,
                records_written: n,
                bytes_read: 0,
                duration_ms: 0,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quarantine::quarantine_count;
    use std::os::unix::fs::PermissionsExt;

    // EmbedStage::run writes pid-shared temp files
    // (/tmp/ingest-embed-<pid>.{in,out}.jsonl), so tests that run the
    // stage must not run concurrently in this process.
    static EMBED_SPAWN_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn chunk_record(chunk_id: &str, rel_path: &str, idx: u64, text: &str) -> Record {
        Record::new(json!({
            "kind": "chunk",
            "chunk_id": chunk_id,
            "rel_path": rel_path,
            "chunk_idx": idx,
            "text": text,
        }))
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir()
            .join(format!("ingest-a2-test-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    /// Stub nv-embed: honours the real binary's CLI contract
    /// (`<in.jsonl> <out.jsonl> <model.json> [model]`) with fixed fake
    /// 3-dim vectors, and records its argv next to itself so the test
    /// can prove the stage invoked THIS binary — and nothing else.
    /// Its model.json carries one `egress_batches` entry (D5) so the
    /// stage's receipt transport is exercised; the content hash is a
    /// fixed placeholder (the stage transports tuples, it does not
    /// verify hashes).
    const STUB_NV_EMBED: &str = r#"#!/bin/sh
# $1=in.jsonl $2=out.jsonl $3=model.json $4=model [$5=--allow-egress]
printf '%s\n' "$@" > "$(dirname "$0")/argv.log"
: > "$2"
while IFS= read -r line; do
  cid=$(printf '%s' "$line" | sed -n 's/.*"chunk_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","embedding":[0.1,0.2,0.3],"model":"stub","model_version":"stub"}\n' "$cid" >> "$2"
done < "$1"
printf '{"model":"stub","dims":3,"egress_batches":[{"batch_index":0,"chunks":2,"provenance":{"provider":"nvidia","model":"stub","config":"stub/passage/float32","content_hash":"abababababababababababababababababababababababababababababababab"}}]}\n' > "$3"
"#;

    /// Stub nv-embed WITHOUT `egress_batches` in its model.json: a
    /// pre-D5 child. The stage must fail closed on it (D5).
    const STUB_NV_EMBED_NO_BATCHES: &str = r#"#!/bin/sh
# $1=in.jsonl $2=out.jsonl $3=model.json $4=model
: > "$2"
while IFS= read -r line; do
  cid=$(printf '%s' "$line" | sed -n 's/.*"chunk_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","embedding":[0.1,0.2,0.3],"model":"stub","model_version":"stub"}\n' "$cid" >> "$2"
done < "$1"
printf '{"model":"stub","dims":3}\n' > "$3"
"#;

    /// Stub nv-embed that DRIFTS: every embedding row carries an extra
    /// `provider_note` field the embedding contract does not declare
    /// (E9 — the Fivetran case: provider-output shape drift).
    const STUB_NV_EMBED_DRIFTED: &str = r#"#!/bin/sh
# $1=in.jsonl $2=out.jsonl $3=model.json $4=model [$5=--allow-egress]
: > "$2"
while IFS= read -r line; do
  cid=$(printf '%s' "$line" | sed -n 's/.*"chunk_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","embedding":[0.1,0.2,0.3],"model":"stub","model_version":"stub","provider_note":"drifted"}\n' "$cid" >> "$2"
done < "$1"
printf '{"model":"stub","dims":3,"egress_batches":[{"batch_index":0,"chunks":2,"provenance":{"provider":"nvidia","model":"stub","config":"stub/passage/float32","content_hash":"abababababababababababababababababababababababababababababababab"}}]}\n' > "$3"
"#;

    #[test]
    fn embed_stage_spawns_the_configured_binary() {
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-stub");
        let stub = dir.join("fake-nv-embed");
        fs::write(&stub, STUB_NV_EMBED).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let input = vec![
            chunk_record("c1", "a.md", 0, "hello world"),
            chunk_record("c2", "a.md", 1, "second chunk"),
        ];
        let stage = EmbedStage {
            embed_bin: stub.clone(),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: false,
            egress_sink: None,
        };
        let out = stage
            .run(&input)
            .expect("embed stage must succeed against the stub binary");
        assert_eq!(out.records.len(), 2);
        for r in &out.records {
            assert_eq!(r.payload["embedding"], json!([0.1, 0.2, 0.3]));
            assert_eq!(r.payload["embedding_dim"], json!(3));
            assert_eq!(r.payload["embedding_model"], json!("stub"));
            assert_eq!(r.payload["embedding_model_version"], json!("stub"));
        }
        // The stub ran with the nv-embed CLI contract: in, out, model,
        // model-name. An interpreter spawn could never produce this log —
        // the stub is a shell script and the only spawned process.
        let argv = fs::read_to_string(dir.join("argv.log")).expect("stub argv log");
        let argv: Vec<&str> = argv.lines().collect();
        assert_eq!(argv.len(), 4, "stub argv: {argv:?}");
        assert!(argv[0].ends_with(".in.jsonl"), "argv[0]: {}", argv[0]);
        assert!(argv[1].ends_with(".out.jsonl"), "argv[1]: {}", argv[1]);
        assert!(argv[2].ends_with(".model.json"), "argv[2]: {}", argv[2]);
        assert_eq!(argv[3], "stub-model");
    }

    #[test]
    fn embed_stage_fails_closed_when_binary_missing() {
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-missing");
        let stage = EmbedStage {
            embed_bin: dir.join("does-not-exist"),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: false,
            egress_sink: None,
        };
        let input = vec![chunk_record("c1", "a.md", 0, "hello")];
        let err = stage.run(&input).unwrap_err();
        assert!(
            err.to_string().contains("nv-embed"),
            "error must name nv-embed: {err}"
        );
    }

    #[test]
    fn embed_stage_freeze_rejects_drifted_provider_rows() {
        // E9: the default is freeze — a provider row with an extra
        // field fails the run closed, exactly as before E9, and the
        // drift is recorded in the sink (so the run's drift report
        // shows what drifted even though the run failed).
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let _ = crate::drift::drain_drift();
        crate::drift::clear_drift_mode_overrides();
        let dir = tmp_dir("embed-drift-freeze");
        let stub = dir.join("fake-nv-embed");
        fs::write(&stub, STUB_NV_EMBED_DRIFTED).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let stage = EmbedStage {
            embed_bin: stub.clone(),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: false,
            egress_sink: None,
        };
        let input = vec![chunk_record("c1", "a.md", 0, "hello world")];
        let err = stage.run(&input).unwrap_err();
        assert!(
            err.to_string().contains("provider_note"),
            "rejection must name the drifted field: {err}"
        );
        let snap = crate::drift::drift_snapshot();
        let emb = snap.contracts.get("embedding").expect("embedding drift");
        assert_eq!(emb.mode, etl_schema::DriftMode::Freeze);
        assert_eq!(emb.added_count(), 1);
        assert_eq!(emb.entries[0].field, "provider_note");
        let _ = crate::drift::drain_drift();
    }

    #[test]
    fn embed_stage_warn_accepts_drifted_provider_rows_and_records_drift() {
        // E9: under warn, the drifted provider row JOINS (the extra
        // field is ignored downstream — the stage only reads
        // chunk_id/embedding/model/model_version) and the drift is
        // recorded in the run's drift sink. This is the Fivetran case
        // end-to-end on the ingest path.
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let _ = crate::drift::drain_drift();
        crate::drift::clear_drift_mode_overrides();
        crate::drift::set_drift_mode_override("embedding", etl_schema::DriftMode::Warn);
        let dir = tmp_dir("embed-drift-warn");
        let stub = dir.join("fake-nv-embed");
        fs::write(&stub, STUB_NV_EMBED_DRIFTED).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let stage = EmbedStage {
            embed_bin: stub.clone(),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: false,
            egress_sink: None,
        };
        let input = vec![
            chunk_record("c1", "a.md", 0, "hello world"),
            chunk_record("c2", "a.md", 1, "second chunk"),
        ];
        let out = stage.run(&input).expect("warn accepts drifted provider rows");
        assert_eq!(out.records.len(), 2);
        for r in &out.records {
            assert_eq!(r.payload["embedding"], json!([0.1, 0.2, 0.3]));
        }
        let snap = crate::drift::drift_snapshot();
        let emb = snap.contracts.get("embedding").expect("embedding drift");
        assert_eq!(emb.mode, etl_schema::DriftMode::Warn);
        assert_eq!(emb.records_checked, 2);
        assert_eq!(emb.records_with_drift, 2);
        assert_eq!(emb.added_count(), 2, "one added field per row");
        assert_eq!(emb.entries.len(), 1, "merged into one entry");
        assert_eq!(emb.entries[0].field, "provider_note");
        assert_eq!(emb.entries[0].count, 2);
        crate::drift::clear_drift_mode_overrides();
        let _ = crate::drift::drain_drift();
    }

    #[test]
    fn embed_stage_forwards_opt_in_and_transports_batch_tuples() {
        // D5: allow_egress forwards --allow-egress to the child (the
        // stub logs argv), and the child's model.json egress_batches
        // land in the sink for the driver's run-summary.
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-egress");
        let stub = dir.join("fake-nv-embed");
        fs::write(&stub, STUB_NV_EMBED).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let sink = Arc::new(Mutex::new(Vec::new()));
        let input = vec![
            chunk_record("c1", "a.md", 0, "hello world"),
            chunk_record("c2", "a.md", 1, "second chunk"),
        ];
        let stage = EmbedStage {
            embed_bin: stub.clone(),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: true,
            egress_sink: Some(Arc::clone(&sink)),
        };
        let out = stage.run(&input).expect("embed stage must succeed");
        assert_eq!(out.records.len(), 2);
        let argv = fs::read_to_string(dir.join("argv.log")).expect("stub argv log");
        let argv: Vec<&str> = argv.lines().collect();
        assert_eq!(argv.len(), 5, "stub argv: {argv:?}");
        assert_eq!(argv[3], "stub-model");
        assert_eq!(argv[4], "--allow-egress");
        let batches = sink.lock().unwrap();
        assert_eq!(batches.len(), 1, "one tuple from the stub's model.json");
        assert_eq!(batches[0].batch_index, 0);
        assert_eq!(batches[0].chunks, 2);
        assert_eq!(batches[0].provenance.provider, "nvidia");
        assert_eq!(batches[0].provenance.model, "stub");
        assert_eq!(batches[0].provenance.config, "stub/passage/float32");
    }

    #[test]
    fn embed_stage_fails_closed_when_child_reports_no_batches() {
        // D5: a child that ran but reports no egress_batches predates
        // per-batch receipts — the run fails closed instead of
        // silently omitting every batch it sent.
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-nobatches");
        let stub = dir.join("fake-nv-embed");
        fs::write(&stub, STUB_NV_EMBED_NO_BATCHES).unwrap();
        fs::set_permissions(&stub, fs::Permissions::from_mode(0o755)).unwrap();
        let sink = Arc::new(Mutex::new(Vec::new()));
        let input = vec![chunk_record("c1", "a.md", 0, "hello world")];
        let stage = EmbedStage {
            embed_bin: stub.clone(),
            model: "stub-model".to_string(),
            enabled: true,
            embeddings_file: None,
            allow_egress: true,
            egress_sink: Some(Arc::clone(&sink)),
        };
        let err = stage.run(&input).unwrap_err();
        assert!(
            err.to_string().contains("no egress_batches array"),
            "{err}"
        );
        assert!(err.to_string().contains("Fix: "), "{err}");
        assert!(sink.lock().unwrap().is_empty(), "no tuples on failure");
    }

    #[test]
    fn embed_stage_resume_path_sends_nothing_and_sinks_nothing() {
        // D5: the --embeddings-file resume path spawns no child and
        // sends nothing off-box, so the sink stays empty even when
        // one is attached.
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-resume-sink");
        let good = dir.join("good.jsonl");
        fs::write(
            &good,
            "{\"chunk_id\":\"c1\",\"embedding\":[0.1,0.2],\"model\":\"m\",\"model_version\":\"v\"}\n",
        )
        .unwrap();
        let sink = Arc::new(Mutex::new(Vec::new()));
        let input = vec![chunk_record("c1", "a.md", 0, "hello world")];
        let out = EmbedStage {
            embed_bin: dir.join("unused"),
            model: "m".to_string(),
            enabled: true,
            embeddings_file: Some(good),
            allow_egress: true,
            egress_sink: Some(Arc::clone(&sink)),
        }
        .run(&input)
        .expect("resume path loads");
        assert_eq!(out.records.len(), 1);
        assert!(
            sink.lock().unwrap().is_empty(),
            "resume path sends nothing, so it receipts nothing"
        );
    }


    /// Seeded secrets must not survive NormalizeStage; hashes and UUIDs
    /// (identifiers, not secrets) must survive intact.
    #[test]
    fn normalize_stage_scrubs_seeded_secrets() {
        let secret_sk = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
        let secret_url_pw = "hunter2-hunter2";
        let secret_token = "aB3xK9mQ2vL7nR4tY8wZ1pD6sF0hJ5cN";
        let hash = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
        let uuid = "123e4567-e89b-12d3-a456-426614174000";
        let text = format!(
            "# Notes\n\nkey {secret_sk}\nlogin https://alice:{secret_url_pw}@internal.example.com/x\nstandalone {secret_token}\nref {hash}\nref {uuid}\n"
        );
        let input = vec![Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "n.md",
            "size_bytes": text.len(), "mtime_unix": 0,
            "sha256_raw": sha256_hex(text.as_bytes()), "text": text,
        }))];
        let out = NormalizeStage.run(&input).expect("normalize runs");
        assert_eq!(out.records.len(), 1);
        let norm = out.records[0].payload["text_norm"]
            .as_str()
            .expect("text_norm present");
        for secret in [secret_sk, secret_url_pw, secret_token] {
            assert!(
                !norm.contains(secret),
                "seeded secret {secret:?} survived normalize: {norm:?}"
            );
        }
        assert!(norm.contains(etl_scrub::REDACTED), "no redaction happened");
        // Identifiers survive: scrubbing must not eat hashes or UUIDs.
        assert!(norm.contains(hash), "sha256 hash must survive scrubbing");
        assert!(norm.contains(uuid), "UUID must survive scrubbing");
        // content_id covers the SCRUBBED text (scrub runs before hashing).
        assert_eq!(
            out.records[0].payload["content_id"].as_str().unwrap(),
            sha256_hex(norm.as_bytes()),
            "content_id must hash the scrubbed text"
        );
    }

    #[test]
    fn no_python_spawn_on_production_path() {
        // The production embed path is ingest-etl/src/ingest_stages.rs
        // (the stage) + ingest/src/lib.rs (the CLI; main.rs is a thin
        // shim since B2). Neither may spawn the interpreter or reference
        // a .py script. The needles are built from pieces so the
        // literals never appear in this file — this test file IS one of
        // the files inspected.
        let stages_src = include_str!("ingest_stages.rs");
        let cli_shim = include_str!("../../ingest/src/main.rs");
        let cli_src = include_str!("../../ingest/src/lib.rs");
        let interp = ["py", "thon3"].concat();
        let script = ["nv_embed", ".py"].concat();
        let spawn = format!("Command::new(\"{interp}\")");
        for (name, src) in [
            ("ingest_stages.rs", stages_src),
            ("ingest/src/main.rs", cli_shim),
            ("ingest/src/lib.rs", cli_src),
        ] {
            assert!(!src.contains(&interp), "{name} still mentions {interp}");
            assert!(!src.contains(&script), "{name} still references {script}");
            assert!(!src.contains(&spawn), "{name} still spawns {interp}");
        }
        // Positive control: the stage really does spawn the configured
        // binary, and the CLI really does resolve it branch-agnostically.
        assert!(stages_src.contains("Command::new(&self.embed_bin)"));
        assert!(cli_src.contains("resolve_nv_embed_bin"));
    }

    #[test]
    fn resolve_prefers_env_bin_and_fails_closed_on_missing_env_bin() {
        let dir = tmp_dir("resolve-env");
        let bin = dir.join("nv-embed");
        fs::write(&bin, "#!/bin/sh\nexit 0\n").unwrap();
        let empty_path = dir.join("no-such-path-dir");
        let found = resolve_nv_embed_bin_from(
            Some(bin.to_string_lossy().into_owned()),
            Some(std::ffi::OsString::from(&empty_path)),
            None,
        )
        .expect("existing NV_EMBED_BIN must resolve");
        assert_eq!(found, bin);
        let err = resolve_nv_embed_bin_from(
            Some(dir.join("nope").to_string_lossy().into_owned()),
            Some(std::ffi::OsString::from(&empty_path)),
            None,
        )
        .unwrap_err();
        assert!(err.contains("NV_EMBED_BIN"), "error must name NV_EMBED_BIN: {err}");
    }

    #[test]
    fn resolve_falls_back_to_path_then_exe_dir_then_errors() {
        let dir = tmp_dir("resolve-path");
        let empty_path = dir.join("no-such-path-dir");
        let bindir = dir.join("bin");
        fs::create_dir(&bindir).unwrap();
        let bin = bindir.join("nv-embed");
        fs::write(&bin, "#!/bin/sh\nexit 0\n").unwrap();
        // PATH hit.
        let found = resolve_nv_embed_bin_from(
            None,
            Some(std::ffi::OsString::from(&bindir)),
            None,
        )
        .expect("nv-embed on PATH must resolve");
        assert_eq!(found, bin);
        // Exe-dir hit.
        let exedir = dir.join("exedir");
        fs::create_dir(&exedir).unwrap();
        fs::write(exedir.join("nv-embed"), "#!/bin/sh\nexit 0\n").unwrap();
        let found = resolve_nv_embed_bin_from(
            None,
            Some(std::ffi::OsString::from(&empty_path)),
            Some(exedir.clone()),
        )
        .expect("nv-embed next to exe must resolve");
        assert_eq!(found, exedir.join("nv-embed"));
        // Nothing anywhere: fail closed with the fix named.
        let err = resolve_nv_embed_bin_from(
            None,
            Some(std::ffi::OsString::from(&empty_path)),
            None,
        )
        .unwrap_err();
        assert!(err.contains("NV_EMBED_BIN"), "error must name the fix: {err}");
    }

    #[test]
    fn normalize_stage_leaves_clean_text_byte_identical() {
        let text = "# Clean\n\nNothing secret here, just prose and 12345.\n";
        let input = vec![Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "c.md",
            "size_bytes": text.len(), "mtime_unix": 0,
            "sha256_raw": sha256_hex(text.as_bytes()), "text": text,
        }))];
        let out = NormalizeStage.run(&input).expect("normalize runs");
        assert_eq!(
            out.records[0].payload["text_norm"].as_str().unwrap(),
            normalize_text(text),
            "clean text must pass through scrubbing unchanged"
        );
    }

    // C7 boundary-gate tests. Records here are untyped JSON, so every
    // invalid shape is constructible and asserted: missing field,
    // wrong type, empty string, oversize, over-deep, invalid range,
    // inconsistent derived field. Direct-validator tests prove the
    // typed reason; stage-run tests prove the gate wiring (invalid
    // output aborts the run via StageError naming the boundary).

    fn valid_file_payload() -> Value {
        json!({
            "kind": "file", "corpus": "test", "rel_path": "n.md",
            "size_bytes": 12, "mtime_unix": 0,
            "sha256_raw": "ab".repeat(32),
            "content_id": "cd".repeat(32),
            "text_norm": "# Notes\n",
            "text_norm_chars": 8,
            "source_created": null, "source_published": null,
            "source_share_url": null,
        })
    }

    fn valid_chunk_payload() -> Value {
        json!({
            "kind": "chunk", "corpus": "test", "rel_path": "n.md",
            "content_id": "cd".repeat(32), "chunk_id": "ef".repeat(32),
            "chunk_idx": 0, "body_start": 0, "body_end": 8,
            "overlap_chars": 0, "text": "# Notes\n",
            "mtime_unix": 0, "source_created": null, "source_published": null,
        })
    }

    #[test]
    fn c7_valid_normalize_chunk_and_filemeta_records_pass() {
        let file = Record::new(valid_file_payload());
        assert!(validate_normalize_output(&file).is_ok());
        // The record is unchanged by validation (pure gate).
        assert_eq!(file.payload, valid_file_payload());
        let chunk = Record::new(valid_chunk_payload());
        assert!(validate_chunking_output(&chunk).is_ok());
        let mut meta = valid_file_payload();
        meta["kind"] = json!("filemeta");
        assert!(validate_chunking_output(&Record::new(meta)).is_ok());
    }

    #[test]
    fn c7_normalize_missing_field_rejected() {
        let mut p = valid_file_payload();
        p.as_object_mut().unwrap().remove("corpus");
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::MissingField { boundary: "normalize-output", field: "corpus" }
        );
        assert!(err.to_string().starts_with("normalize-output:"), "{err}");
        // A null where a value is required is a wrong type, not a miss.
        let mut p = valid_file_payload();
        p["rel_path"] = Value::Null;
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::WrongType {
                boundary: "normalize-output",
                field: "rel_path",
                ..
            }
        ));
    }

    #[test]
    fn c7_normalize_wrong_type_rejected() {
        for (field, bad) in [
            ("size_bytes", json!("12")),
            ("mtime_unix", json!("0")),
            ("text_norm", json!(42)),
            ("text_norm_chars", json!("8")),
            ("source_created", json!(20260101)),
            ("frontmatter_extra", json!([1, 2])),
        ] {
            let mut p = valid_file_payload();
            p[field] = bad;
            let err = validate_normalize_output(&Record::new(p)).unwrap_err();
            assert!(
                matches!(err, BoundaryViolation::WrongType { field: f, .. } if f == field),
                "field {field}: {err}"
            );
            assert!(err.to_string().starts_with("normalize-output:"), "{err}");
        }
    }

    #[test]
    fn c7_normalize_empty_string_rejected() {
        for field in ["corpus", "rel_path", "sha256_raw", "content_id"] {
            let mut p = valid_file_payload();
            p[field] = json!("");
            let err = validate_normalize_output(&Record::new(p)).unwrap_err();
            assert_eq!(
                err,
                BoundaryViolation::EmptyString { boundary: "normalize-output", field }
            );
        }
        // Empty text_norm is LEGITIMATE (an empty file normalizes to
        // "") — it must pass.
        let mut p = valid_file_payload();
        p["text_norm"] = json!("");
        p["text_norm_chars"] = json!(0);
        assert!(validate_normalize_output(&Record::new(p)).is_ok());
    }

    #[test]
    fn c7_normalize_oversize_chars_mismatch_and_too_deep_rejected() {
        // Oversize: normalized text past MAX_DOC_BYTES.
        let mut p = valid_file_payload();
        p["text_norm"] = json!("x".repeat(MAX_DOC_BYTES + 1));
        p["text_norm_chars"] = json!(MAX_DOC_BYTES + 1);
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::Oversize {
                boundary: "normalize-output",
                field: "text_norm",
                bytes: MAX_DOC_BYTES + 1,
                max: MAX_DOC_BYTES
            }
        );
        // Inconsistent derived field: chars count disagrees with text.
        let mut p = valid_file_payload();
        p["text_norm_chars"] = json!(999);
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::Mismatch { boundary: "normalize-output", field: "text_norm_chars", .. }
        ));
        assert!(err.to_string().contains("recorded 999 but text_norm has 8"), "{err}");
        // Too deep: frontmatter_extra nesting past MAX_JSON_DEPTH.
        let mut deep = json!("leaf");
        for _ in 0..65 {
            deep = json!({"n": deep});
        }
        let mut p = valid_file_payload();
        p["frontmatter_extra"] = deep;
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::TooDeep { boundary: "normalize-output", field: "frontmatter_extra", depth: 65, max: 64 }
        ));
    }

    #[test]
    fn c7_chunk_missing_wrongtype_empty_range_oversize_rejected() {
        // Missing field.
        let mut p = valid_chunk_payload();
        p.as_object_mut().unwrap().remove("chunk_id");
        let err = validate_chunking_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::MissingField { boundary: "chunk-output", field: "chunk_id" }
        );
        // Wrong type.
        let mut p = valid_chunk_payload();
        p["chunk_idx"] = json!("0");
        let err = validate_chunking_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::WrongType { boundary: "chunk-output", field: "chunk_idx", .. }
        ));
        // Empty string.
        for field in ["content_id", "chunk_id", "text"] {
            let mut p = valid_chunk_payload();
            p[field] = json!("");
            let err = validate_chunking_output(&Record::new(p)).unwrap_err();
            assert_eq!(
                err,
                BoundaryViolation::EmptyString { boundary: "chunk-output", field }
            );
        }
        // Invalid range: body_start past body_end.
        let mut p = valid_chunk_payload();
        p["body_start"] = json!(9);
        let err = validate_chunking_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::InvalidRange { boundary: "chunk-output", field: "body_start/body_end", .. }
        ));
        assert!(err.to_string().contains("body_start 9 > body_end 8"), "{err}");
        // Oversize: chunk text past MAX_JSON_BYTES.
        let mut p = valid_chunk_payload();
        p["text"] = json!("x".repeat(MAX_JSON_BYTES + 1));
        let err = validate_chunking_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::Oversize { boundary: "chunk-output", field: "text", max: MAX_JSON_BYTES, .. }
        ));
        // Wrong kind entirely.
        let mut p = valid_chunk_payload();
        p["kind"] = json!("entity");
        let err = validate_chunking_output(&Record::new(p)).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::WrongType { boundary: "chunk-output", field: "kind", .. }
        ));
    }

    #[test]
    fn c7_skipped_passthrough_records_validated() {
        let skipped = Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "big.bin",
            "size_bytes": 3_000_000, "mtime_unix": 0,
            "sha256_raw": "ab".repeat(32), "skipped": "too_large",
        }));
        assert!(validate_normalize_output(&skipped).is_ok());
        let mut p = skipped.payload.clone();
        p.as_object_mut().unwrap().remove("rel_path");
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::MissingField { boundary: "normalize-output", field: "rel_path" }
        );
        // C7fix: a `too_large` skip WITHOUT sha256_raw passes —
        // WalkStage never reads (hence never hashes) an over-cap
        // file, and the C7 gate must not fail the run closed on it.
        // This is the exact shape WalkStage emits (ledger seq 15060).
        let too_large_no_hash = Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "huge.bin",
            "size_bytes": 3_000_000, "mtime_unix": 0,
            "skipped": "too_large",
        }));
        assert!(validate_normalize_output(&too_large_no_hash).is_ok());
        // The `non_utf8` skip DOES carry sha256_raw (the bytes were
        // read and hashed before the UTF-8 failure) — both skip
        // shapes pass the gate consistently.
        let non_utf8_with_hash = Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "binary.bin",
            "size_bytes": 4, "mtime_unix": 0,
            "sha256_raw": "ab".repeat(32), "skipped": "non_utf8",
        }));
        assert!(validate_normalize_output(&non_utf8_with_hash).is_ok());
        // A skip missing rel_path still fails even without the hash.
        let mut p = too_large_no_hash.payload.clone();
        p.as_object_mut().unwrap().remove("rel_path");
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::MissingField { boundary: "normalize-output", field: "rel_path" }
        );
        // If sha256_raw IS present on a skip it must be a non-empty
        // string: empty and wrong-typed values still fail.
        let mut p = too_large_no_hash.payload.clone();
        p["sha256_raw"] = json!("");
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::EmptyString { boundary: "normalize-output", field: "sha256_raw" }
        );
        let mut p = too_large_no_hash.payload.clone();
        p["sha256_raw"] = json!(42);
        let err = validate_normalize_output(&Record::new(p)).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::WrongType {
                boundary: "normalize-output",
                field: "sha256_raw",
                expected: "string or null",
            }
        );
    }

    #[test]
    fn c7fix_walk_then_normalize_with_too_large_file() {
        // Stage-level e2e (C7fix): a corpus with one normal file, one
        // too-large file, and one non-UTF8 file walks and normalizes
        // WITHOUT failing closed — the skips pass through unchanged
        // and the normal file normalizes. Before the fix the C7 gate
        // rejected the hash-less `too_large` record and the run died.
        let base = std::env::temp_dir().join(format!(
            "chimney_c7fix_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let corpus = base.join("corpus");
        std::fs::create_dir_all(&corpus).unwrap();
        std::fs::write(corpus.join("ok.md"), "# Ok\n\nFine.\n").unwrap();
        std::fs::write(corpus.join("large.md"), "y".repeat(500)).unwrap();
        std::fs::write(corpus.join("binary.bin"), [0xff, 0xfe, 0x00, 0x01]).unwrap();
        let walked = WalkStage {
            root: corpus.clone(),
            corpus: "c7fix".into(),
            max_file_bytes: 100,
            extra_exclude: vec![],
        }
        .run(&[])
        .unwrap();
        assert_eq!(walked.records.len(), 3, "walk must emit all 3 files");
        // The too_large record carries no sha256_raw (WalkStage never
        // read the file); the non_utf8 record does. Both must survive
        // NormalizeStage's C7 output gate.
        let too_large = walked
            .records
            .iter()
            .find(|r| r.payload.get("skipped").and_then(|s| s.as_str()) == Some("too_large"))
            .expect("a too_large skip record");
        assert!(too_large.payload.get("sha256_raw").is_none());
        let non_utf8 = walked
            .records
            .iter()
            .find(|r| r.payload.get("skipped").and_then(|s| s.as_str()) == Some("non_utf8"))
            .expect("a non_utf8 skip record");
        assert!(non_utf8.payload.get("sha256_raw").is_some());
        let normalized = NormalizeStage.run(&walked.records).unwrap();
        assert_eq!(normalized.records.len(), 3, "normalize passes skips through");
        let normalized_ok = normalized
            .records
            .iter()
            .find(|r| r.payload["rel_path"] == "ok.md")
            .expect("ok.md normalized");
        assert!(normalized_ok.payload.get("content_id").is_some());
        assert!(normalized_ok.payload.get("text_norm").is_some());
        // The skips are byte-identical passthroughs, not re-shaped.
        for r in &normalized.records {
            if r.payload.get("skipped").is_some() {
                assert!(r.payload.get("text_norm").is_none());
                assert!(r.payload.get("content_id").is_none());
            }
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn normalized_file_record(rel_path: &str, text: &str, source_created: Value) -> Record {
        Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": rel_path,
            "size_bytes": text.len(), "mtime_unix": 0,
            "sha256_raw": sha256_hex(text.as_bytes()),
            "content_id": sha256_hex(text.as_bytes()),
            "text_norm": text, "text_norm_chars": text.chars().count(),
            "source_created": source_created, "source_published": Value::Null,
        }))
    }

    #[test]
    fn chunk_stage_quarantines_contract_violating_chunks() {
        let _ = drain_quarantine();
        // A non-string frontmatter value smuggled through normalize:
        // the filemeta inherits source_created=42, which the filemeta
        // contract (string, nullable) rejects. D2: filemeta has a
        // contract and a quarantine path, so the filemeta quarantines
        // and the whole file is skipped — its chunks would carry the
        // same bad value, and chunks with no filemeta would dodge the
        // coverage check. (C5 coerced the filemeta value to null and
        // quarantined the chunk instead; the coercion is gone.)
        let input = vec![normalized_file_record("bad.md", "hello\n", json!(42))];
        let out = ChunkStage {
            size: 2000,
            overlap: 200,
        }
        .run(&input)
        .expect("chunk runs");
        // Nothing emitted — never panicked, never silently dropped.
        assert_eq!(out.records.len(), 0);
        let q = drain_quarantine();
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].stage, "chunk");
        assert_eq!(q[0].contract, "filemeta");
        assert_eq!(q[0].contract_version, "1.0.0");
        assert_eq!(q[0].violation_kind, "wrong_type");
        assert!(
            q[0].reason.contains("source_created"),
            "reason must name the field: {}",
            q[0].reason
        );
        assert_eq!(q[0].payload["rel_path"], "bad.md");
        assert_eq!(q[0].payload["source_created"], json!(42));
    }

    #[test]
    fn chunk_stage_warn_accepts_at_the_gate_but_c7_still_holds() {
        // E9 layering, pinned: under warn, the CONTRACT gate accepts
        // the drifted filemeta + chunk (nothing is quarantined) and
        // the drift is recorded in the sink — but the stage's own
        // structural boundary (C7 `validate_chunking_output`, a
        // hardcoded check, not contract-driven) still enforces its
        // invariants, so the run fails there. Warn governs the ODCS
        // contract, not the stage's output shape: a type-drifted
        // inherited field is structurally unsound for downstream
        // stages, and C7 stays strict by design. (The embed path has
        // no C7 gate on provider rows, so warn flows end-to-end
        // there — see the embed drift tests.)
        let _ = drain_quarantine();
        let _ = crate::drift::drain_drift();
        crate::drift::clear_drift_mode_overrides();
        crate::drift::set_drift_mode_override("filemeta", etl_schema::DriftMode::Warn);
        crate::drift::set_drift_mode_override("chunk", etl_schema::DriftMode::Warn);
        let input = vec![normalized_file_record("bad.md", "hello\n", json!(42))];
        let err = ChunkStage {
            size: 2000,
            overlap: 200,
        }
        .run(&input)
        .unwrap_err();
        assert!(
            err.to_string().contains("source_created"),
            "C7 must name the structurally bad field: {err}"
        );
        // Nothing quarantined: the contract gate ACCEPTED both records.
        assert_eq!(drain_quarantine().len(), 0);
        // ...and the drift was recorded for both contracts.
        let snap = crate::drift::drift_snapshot();
        for name in ["filemeta", "chunk"] {
            let r = snap.contracts.get(name).unwrap_or_else(|| {
                panic!("drift recorded for {name}: {:?}", snap.contracts.keys())
            });
            assert_eq!(r.mode, etl_schema::DriftMode::Warn);
            assert_eq!(r.changed_count(), 1, "{name}: one changed field");
            assert_eq!(r.entries[0].field, "source_created");
            assert_eq!(r.entries[0].expected.as_deref(), Some("string"));
            assert_eq!(r.entries[0].found.as_deref(), Some("integer"));
        }
        crate::drift::clear_drift_mode_overrides();
        let _ = crate::drift::drain_drift();
    }

    #[test]
    fn chunk_stage_valid_chunks_pass_through_untouched() {
        let _ = drain_quarantine();
        let input = vec![normalized_file_record("ok.md", "hello\n", Value::Null)];
        let out = ChunkStage {
            size: 2000,
            overlap: 200,
        }
        .run(&input)
        .expect("chunk runs");
        assert_eq!(out.records.len(), 2, "filemeta + chunk");
        assert_eq!(out.records[1].payload["kind"], "chunk");
        assert_eq!(quarantine_count(), 0);
        assert!(drain_quarantine().is_empty());
    }

    #[test]
    fn validate_stage_skips_coverage_for_quarantined_files() {
        let _ = drain_quarantine();
        // A filemeta with no chunks normally fails closed...
        let filemeta = Record::new(json!({
            "kind": "filemeta", "corpus": "test", "rel_path": "q.md",
            "text_norm": "hello world",
        }));
        let err = ValidateStage {
            embed_enabled: false,
        }
        .run(std::slice::from_ref(&filemeta))
        .unwrap_err();
        assert!(
            err.to_string().contains("has no chunks"),
            "unquarantined gap must fail closed: {err}"
        );
        // ...unless the file lost its chunks to contract quarantine.
        let contract = etl_schema::chunk_contract().expect("chunk contract");
        quarantine_record(QuarantinedRecord::new(
            "rec-q",
            "chunk",
            &contract,
            &etl_schema::ContractViolation::MissingField {
                field: "text".to_string(),
            },
            json!({"kind": "chunk", "corpus": "test", "rel_path": "q.md"}),
        ));
        let out = ValidateStage {
            embed_enabled: false,
        }
        .run(std::slice::from_ref(&filemeta))
        .expect("quarantined file skips coverage");
        assert_eq!(out.records.len(), 1);
        let _ = drain_quarantine();
    }

    #[test]
    fn load_stage_records_contracts_in_run_params() {
        let _ = drain_quarantine();
        let dir = tmp_dir("load-contracts");
        let input = vec![Record::new(json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "cid", "chunk_id": "chk", "chunk_idx": 0,
            "body_start": 0, "body_end": 5, "overlap_chars": 0,
            "text": "hello", "mtime_unix": 0,
            "source_created": Value::Null, "source_published": Value::Null,
        }))];
        let out = LoadStage {
            out_dir: dir.clone(),
        }
        .run(&input)
        .expect("load runs");
        assert_eq!(out.records.len(), 1);
        let params: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("run-params.json")).unwrap())
                .unwrap();
        assert_eq!(params["contracts"]["chunk"], json!("1.1.0"));
        assert_eq!(params["contracts"]["manifest"], json!("1.3.0"));
        // D2: the map records every contract LoadStage enforces, and
        // agrees with the stage's contracts() refs (drift guard).
        let refs: std::collections::BTreeSet<String> = LoadStage {
            out_dir: dir.clone(),
        }
        .contracts()
        .iter()
        .map(|r| r.name.clone())
        .collect();
        let keys: std::collections::BTreeSet<String> = params["contracts"]
            .as_object()
            .expect("contracts is an object")
            .keys()
            .cloned()
            .collect();
        assert_eq!(keys, refs, "run-params map drifted from LoadStage contracts()");
        assert_eq!(keys.len(), 9);
        // Every recorded version equals the shipped contract's version.
        for c in etl_schema::all_contracts().expect("registry parses") {
            if let Some(v) = params["contracts"].get(&c.name) {
                assert_eq!(v, &json!(c.version), "version pin drifted for {}", c.name);
            }
        }
        assert_eq!(params["quarantined_records"], json!(0));
        assert_eq!(params["quarantine_file"], json!("quarantine.jsonl"));
        // quarantine.jsonl exists even when empty: presence proves the
        // gate ran.
        assert!(dir.join("quarantine.jsonl").exists());
        assert_eq!(
            fs::read_to_string(dir.join("quarantine.jsonl")).unwrap(),
            ""
        );
    }

    #[test]
    fn c7_normalize_stage_run_aborts_on_invalid_output() {
        // Input missing `corpus`: normalize copies the null into its
        // output, and the output gate fails the run with the typed
        // reason naming the boundary — the record never goes downstream.
        let input = vec![Record::new(json!({
            "kind": "file", "rel_path": "n.md",
            "size_bytes": 8, "mtime_unix": 0,
            "sha256_raw": "ab".repeat(32), "text": "# Notes\n",
        }))];
        let err = NormalizeStage.run(&input).unwrap_err();
        assert!(err.to_string().contains("normalize-output"), "{err}");
        assert!(err.to_string().contains("corpus"), "{err}");
    }

    #[test]
    fn c7_chunk_stage_run_aborts_on_invalid_output() {
        // Input missing `content_id`: the filemeta + chunk records
        // carry an empty content_id, and the output gate fails the run.
        let input = vec![Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "n.md",
            "size_bytes": 8, "mtime_unix": 0,
            "sha256_raw": "ab".repeat(32),
            "text_norm": "# Notes\n", "text_norm_chars": 8,
        }))];
        let err = ChunkStage { size: CHUNK_SIZE, overlap: CHUNK_OVERLAP }
            .run(&input)
            .unwrap_err();
        assert!(err.to_string().contains("chunk-output"), "{err}");
        assert!(err.to_string().contains("content_id"), "{err}");
    }

    #[test]
    fn c7_chunk_stage_run_accepts_valid_normalize_output() {
        // The gate must not reject the records NormalizeStage actually
        // produces: normalize → chunk end to end over one doc.
        let input = vec![Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "n.md",
            "size_bytes": 8, "mtime_unix": 0,
            "sha256_raw": sha256_hex(b"# Notes\n"), "text": "# Notes\n",
        }))];
        let normed = NormalizeStage.run(&input).expect("normalize runs");
        let chunked = ChunkStage { size: CHUNK_SIZE, overlap: CHUNK_OVERLAP }
            .run(&normed.records)
            .expect("chunk runs over valid normalize output");
        assert_eq!(chunked.records.len(), 2, "filemeta + 1 chunk");
    }

    #[test]
    fn load_stage_writes_quarantined_records_to_quarantine_jsonl() {
        let _ = drain_quarantine();
        let dir = tmp_dir("load-quarantine");
        let contract = etl_schema::chunk_contract().expect("chunk contract");
        quarantine_record(QuarantinedRecord::new(
            "rec-q2",
            "chunk",
            &contract,
            &etl_schema::ContractViolation::UnknownField {
                field: "bogus".to_string(),
            },
            json!({"kind": "chunk", "bogus": 1}),
        ));
        LoadStage {
            out_dir: dir.clone(),
        }
        .run(&[])
        .expect("load runs");
        let params: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("run-params.json")).unwrap())
                .unwrap();
        assert_eq!(params["quarantined_records"], json!(1));
        let qtext = fs::read_to_string(dir.join("quarantine.jsonl")).unwrap();
        let lines: Vec<&str> = qtext.lines().collect();
        assert_eq!(lines.len(), 1);
        let line: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(line["payload"]["violation_kind"], json!("unknown_field"));
        assert_eq!(line["payload"]["contract_version"], json!("1.1.0"));
        assert_eq!(line["record_id"], json!("rec-q2"));
        assert_eq!(quarantine_count(), 0, "load drains the quarantine");
    }

    #[test]
    fn load_stage_rejects_contract_violating_payloads() {
        let _ = drain_quarantine();
        let dir = tmp_dir("load-gate");
        // An entity missing `corpus` fails the entity contract.
        let bad_entity = vec![Record::new(json!({
            "kind": "entity", "entity_id": "e1", "entity_kind": "email",
            "value": "a@b.c", "chunk_id": "c1",
        }))];
        let err = LoadStage {
            out_dir: dir.clone(),
        }
        .run(&bad_entity)
        .unwrap_err();
        assert!(
            err.to_string().contains("contract violation (entity v1.0.0)"),
            "error must name the contract: {err}"
        );
        assert!(err.to_string().contains("corpus"), "{err}");
        // A file record carrying raw pre-scrub `text` fails the file
        // contract under freeze — unscrubbed text must never land.
        let bad_file = vec![Record::new(json!({
            "kind": "file", "corpus": "test", "rel_path": "a.md",
            "size_bytes": 8, "mtime_unix": 0, "sha256_raw": "ab",
            "text": "raw unscrubbed text",
        }))];
        let err = LoadStage {
            out_dir: dir.clone(),
        }
        .run(&bad_file)
        .unwrap_err();
        assert!(
            err.to_string().contains("contract violation (file v1.0.0)"),
            "error must name the contract: {err}"
        );
        assert!(err.to_string().contains("text"), "{err}");
        // A chunk missing `text` fails the chunk contract.
        let bad_chunk = vec![Record::new(json!({
            "kind": "chunk", "corpus": "test", "rel_path": "a.md",
            "content_id": "cid", "chunk_id": "chk", "chunk_idx": 0,
            "body_start": 0, "body_end": 5, "overlap_chars": 0,
            "mtime_unix": 0,
            "source_created": Value::Null, "source_published": Value::Null,
        }))];
        let err = LoadStage {
            out_dir: dir.clone(),
        }
        .run(&bad_chunk)
        .unwrap_err();
        assert!(
            err.to_string().contains("contract violation (chunk v1.1.0)"),
            "error must name the contract: {err}"
        );
    }

    #[test]
    fn embed_stage_resume_path_validates_embedding_rows() {
        let _guard = EMBED_SPAWN_LOCK.lock().unwrap();
        let dir = tmp_dir("embed-resume");
        // Valid resume file: both chunks join.
        let good = dir.join("good.jsonl");
        fs::write(
            &good,
            "{\"chunk_id\":\"c1\",\"embedding\":[0.1,0.2],\"model\":\"m\",\"model_version\":\"v\"}\n\
             {\"chunk_id\":\"c2\",\"embedding\":[0.3,0.4],\"model\":\"m\",\"model_version\":\"v\"}\n",
        )
        .unwrap();
        let input = vec![
            chunk_record("c1", "a.md", 0, "hello world"),
            chunk_record("c2", "a.md", 1, "second chunk"),
        ];
        let out = EmbedStage {
            embed_bin: dir.join("unused"),
            model: "m".to_string(),
            enabled: true,
            embeddings_file: Some(good),
            allow_egress: false,
            egress_sink: None,
        }
        .run(&input)
        .expect("valid resume file loads");
        assert_eq!(out.records[0].payload["embedding"], json!([0.1, 0.2]));
        assert_eq!(out.records[0].payload["embedding_dim"], json!(2));
        // A row with an unknown field fails the embedding contract.
        let bad = dir.join("bad.jsonl");
        fs::write(
            &bad,
            "{\"chunk_id\":\"c1\",\"embedding\":[0.1,0.2],\"model\":\"m\",\"text\":\"smuggled\"}\n",
        )
        .unwrap();
        let err = EmbedStage {
            embed_bin: dir.join("unused"),
            model: "m".to_string(),
            enabled: true,
            embeddings_file: Some(bad),
            allow_egress: false,
            egress_sink: None,
        }
        .run(std::slice::from_ref(&input[0]))
        .unwrap_err();
        assert!(
            err.to_string().contains("contract violation (embedding v1.1.0)"),
            "error must name the contract: {err}"
        );
    }

    #[test]
    fn fixture_run_outputs_validate_against_their_contracts() {
        // D2 flagship: a real mini pipeline run (walk -> normalize ->
        // chunk -> graph -> validate -> load), then EVERY output file
        // validated line-by-line against its contract — envelope +
        // payload — plus run-params.json against its own.
        let _ = drain_quarantine();
        let base = tmp_dir("d2-fixture");
        let corpus = base.join("corpus");
        fs::create_dir_all(&corpus).unwrap();
        fs::write(
            corpus.join("a.md"),
            "# A\n\nHello world. Contact a@b.c or see https://example.com/x.\n",
        )
        .unwrap();
        fs::write(corpus.join("b.md"), "# B\n\nSecond file here.\n").unwrap();
        let out_dir = base.join("out");

        let walked = WalkStage {
            root: corpus.clone(),
            corpus: "test".to_string(),
            max_file_bytes: MAX_FILE_BYTES,
            extra_exclude: vec![],
        }
        .run(&[])
        .expect("walk runs");
        let normed = NormalizeStage.run(&walked.records).expect("normalize runs");
        let chunked = ChunkStage {
            size: CHUNK_SIZE,
            overlap: CHUNK_OVERLAP,
        }
        .run(&normed.records)
        .expect("chunk runs");
        let graphed = GraphStage.run(&chunked.records).expect("graph runs");
        let validated = ValidateStage {
            embed_enabled: false,
        }
        .run(&graphed.records)
        .expect("validate runs");
        LoadStage {
            out_dir: out_dir.clone(),
        }
        .run(&validated.records)
        .expect("load runs");

        let line_contract =
            etl_schema::chained_line_contract().expect("chained-line contract");
        let check_file = |name: &str, payload_contract: &etl_schema::Contract| -> usize {
            let text =
                fs::read_to_string(out_dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut n = 0;
            for (i, line) in text.lines().enumerate() {
                let v: Value = serde_json::from_str(line).unwrap();
                line_contract.validate(&v).unwrap_or_else(|e| {
                    panic!("{name}[{i}] envelope violates chained-line: {e}")
                });
                let payload = v.get("payload").expect("envelope has payload");
                payload_contract.validate(payload).unwrap_or_else(|e| {
                    panic!("{name}[{i}] payload violates {}: {e}", payload_contract.name)
                });
                n += 1;
            }
            n
        };
        assert_eq!(
            check_file("files.jsonl", &etl_schema::filemeta_contract().unwrap()),
            2,
            "files.jsonl holds the 2 filemeta records"
        );
        assert_eq!(
            check_file("chunks.jsonl", &etl_schema::chunk_contract().unwrap()),
            2,
            "one chunk per file"
        );
        let entities = check_file("entities.jsonl", &etl_schema::entity_contract().unwrap());
        assert!(entities >= 2, "email + url entities expected, got {entities}");
        let edges = check_file("edges.jsonl", &etl_schema::edge_contract().unwrap());
        assert!(edges >= 1, "co-occurrence edge expected, got {edges}");
        assert_eq!(
            check_file(
                "quarantine.jsonl",
                &etl_schema::quarantine_contract().unwrap()
            ),
            0,
            "clean fixture run quarantines nothing"
        );
        let params: Value = serde_json::from_str(
            &fs::read_to_string(out_dir.join("run-params.json")).unwrap(),
        )
        .unwrap();
        etl_schema::run_params_contract()
            .expect("run-params contract")
            .validate(&params)
            .expect("fixture run-params validates");
        assert_eq!(params["quarantined_records"], json!(0));
    }
}
