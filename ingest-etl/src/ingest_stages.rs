//! Deterministic ingest stages: walk -> normalize -> chunk -> embed -> graph -> validate -> load.
//!
//! Determinism contract (recorded in every run's run-params.json):
//! - File walk: lexicographic byte order on relative paths; fixed exclusion
//!   set; fixed size cap. Same tree -> same record order.
//! - Repomix expansion (WO-046, opt-in via `WalkStage::expand_repomix`):
//!   a walked Repomix pack expands in place into a container record plus
//!   one file record per member, in pack order; member `sha256_raw` is
//!   the sha256 of the member's payload slice (see `repomix`).
//! - Normalize: Unicode NFC, CRLF/CR -> LF, trailing whitespace stripped per
//!   line, 3+ blank lines collapsed to one blank line, single trailing LF.
//! - Chunk: 2000 chars / 200 char overlap, greedy paragraph-boundary splits
//!   (paragraphs split on blank lines); overlong paragraphs hard-split.
//! - Content IDs: SHA-256 hex of the normalized text (`content_id`) and of
//!   raw bytes (`sha256_raw`). Chunk IDs: SHA-256 of content_id + chunk idx.
//! - Graph extract: hand-rolled deterministic scanners, sorted output.
//! - Embeddings: pinned model name+version in receipts; same model+input ->
//!   same vector (provider-side). The embed stage shells to the Python glue
//!   (credential surrogate); the raw key never enters this process.
//! - Output JSONL: every line hash-chained (prev_hash -> line_hash, SHA-256).
//!
//! Wall-clock timestamps appear only in receipts (run manifest), never in
//! data files. Data files are byte-deterministic for identical input trees.

use crate::{Check, Metrics, Record, Stage, StageError, StageKind, StageOutput};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::UNIX_EPOCH;
use unicode_normalization::UnicodeNormalization;

pub const CHUNK_SIZE: usize = 2000;
pub const CHUNK_OVERLAP: usize = 200;
pub const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_WALK_RECORDS: usize = 200_000;
/// Largest Repomix pack the walk will read for static member expansion
/// (WO-046). Only consulted when `WalkStage::expand_repomix` is set: a
/// pack above the per-file cap is read for detection/expansion up to
/// this bound, never beyond it.
pub const MAX_REPOMIX_PACK_BYTES: u64 = 256 * 1024 * 1024;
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
// Stages
// ---------------------------------------------------------------------------

fn collect_files(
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
    /// Static Repomix expansion (WO-046): when set, a walked file that
    /// is a Repomix pack expands into one container record plus one
    /// file record per pack member (see `repomix`). When unset, packs
    /// ingest as ordinary single files, exactly as before.
    pub expand_repomix: bool,
}

impl WalkStage {
    /// Expand one detected Repomix pack into a container record plus
    /// one file record per member (WO-046). Payloads are sliced from
    /// the pack bytes — nothing is written to disk by the walk. Each
    /// member record carries the member's own path, its occurrence
    /// index, its payload byte range inside the pack, and
    /// `sha256_raw` = sha256 of the payload slice: the member digest,
    /// directly comparable to a recovery receipt. Members mirror
    /// ordinary file handling past that point (per-file size cap,
    /// non-UTF-8 payloads recorded as skipped, never dropped).
    fn expand_repomix_pack(
        &self,
        rel: &str,
        size: u64,
        mtime: u64,
        bytes: &[u8],
        pack_sha256: String,
        records: &mut Vec<Record>,
    ) -> Result<(), StageError> {
        let members = crate::repomix::parse_member_ranges(bytes)
            .map_err(|e| StageError::Failed("walk".into(), format!("{rel}: {e}")))?;
        records.push(Record::new(json!({
            "kind": "file", "corpus": self.corpus, "rel_path": rel,
            "size_bytes": size, "mtime_unix": mtime,
            "sha256_raw": pack_sha256, "skipped": "repomix_container",
            "member_count": members.len(),
        })));
        for m in &members {
            let slice = crate::repomix::payload(bytes, m);
            let member_rel = if m.occurrence == 0 {
                format!("{rel}/{}", m.path)
            } else {
                format!("{rel}/{}#occ{}", m.path, m.occurrence)
            };
            let mut rec = json!({
                "kind": "file", "corpus": self.corpus, "rel_path": member_rel,
                "container_rel_path": rel, "member_path": m.path,
                "member_occurrence": m.occurrence,
                "payload_start": m.payload_start, "payload_end": m.payload_end,
                "size_bytes": slice.len(), "mtime_unix": mtime,
                "sha256_raw": sha256_hex(slice),
            });
            if slice.len() as u64 > self.max_file_bytes {
                rec["skipped"] = json!("too_large");
            } else {
                match std::str::from_utf8(slice) {
                    Ok(text) => rec["text"] = json!(text),
                    Err(_) => rec["skipped"] = json!("non_utf8"),
                }
            }
            records.push(Record::new(rec));
        }
        Ok(())
    }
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
            let over_cap = size > self.max_file_bytes;
            if over_cap && !(self.expand_repomix && size <= MAX_REPOMIX_PACK_BYTES) {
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
            if self.expand_repomix && crate::repomix::is_repomix_pack(&bytes) {
                self.expand_repomix_pack(&rel, size, mtime, &bytes, sha_raw, &mut records)?;
                continue;
            }
            if over_cap {
                // Over the cap and not a pack: the read only served
                // pack detection; the per-file cap still applies.
                records.push(Record::new(json!({
                    "kind": "file", "corpus": self.corpus, "rel_path": rel,
                    "size_bytes": size, "mtime_unix": mtime,
                    "skipped": "too_large",
                })));
                continue;
            }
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
            let (meta, _body) = parse_frontmatter(&norm);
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
            // Repomix member provenance (WO-046) rides through
            // normalization untouched: these fields identify the
            // member inside its container pack and must survive to
            // the load output next to the member's digest.
            for k in [
                "container_rel_path",
                "member_path",
                "member_occurrence",
                "payload_start",
                "payload_end",
            ] {
                if let Some(v) = p.get(k) {
                    payload[k] = v.clone();
                }
            }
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
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
        let mut records = Vec::new();
        for r in input {
            let p = &r.payload;
            if p.get("skipped").is_some() || p.get("text_norm").is_none() {
                continue;
            }
            let text = p["text_norm"].as_str().unwrap_or("");
            let content_id = p["content_id"].as_str().unwrap_or("");
            // filemeta keeps the full normalized text for coverage validation
            let mut filemeta = json!({
                "kind": "filemeta",
                "corpus": p["corpus"], "rel_path": p["rel_path"],
                "size_bytes": p["size_bytes"], "mtime_unix": p["mtime_unix"],
                "sha256_raw": p["sha256_raw"], "content_id": content_id,
                "text_norm": text, "text_norm_chars": p["text_norm_chars"],
                "source_created": p["source_created"],
                "source_published": p["source_published"],
                "source_share_url": p["source_share_url"],
            });
            // Repomix member provenance (WO-046) rides through to the
            // load output; see NormalizeStage.
            for k in [
                "container_rel_path",
                "member_path",
                "member_occurrence",
                "payload_start",
                "payload_end",
            ] {
                if let Some(v) = p.get(k) {
                    filemeta[k] = v.clone();
                }
            }
            records.push(Record::new(filemeta));
            for c in chunk_text(text, self.size, self.overlap) {
                // rel_path in the preimage: two files with identical bytes
                // must NOT share chunk_ids (found in diogenes: duplicate
                // files collided on content_id alone).
                let rel = p["rel_path"].as_str().unwrap_or("");
                let chunk_id = sha256_hex(
                    format!("chunk\x00{content_id}\x00{rel}\x00{}", c.idx).as_bytes(),
                );
                records.push(Record::new(json!({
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
                })));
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

/// Transform: embed chunk texts via the NVIDIA NIM Python glue (subprocess).
/// The raw credential never enters this process; the glue uses a surrogate.
pub struct EmbedStage {
    pub script: PathBuf,
    pub model: String,
    pub enabled: bool,
    /// If Some, skip the glue and read pre-computed embeddings from this
    /// JSONL file (chunk_id, embedding, model, model_version per line).
    /// Resume path for orphaned glue outputs. Recorded in run-params.
    pub embeddings_file: Option<PathBuf>,
}

impl Stage for EmbedStage {
    fn id(&self) -> &str {
        "embed"
    }
    fn kind(&self) -> StageKind {
        StageKind::Transform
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
        // the glue entirely and read it directly.
        let out_text = if let Some(ref ef) = self.embeddings_file {
            fs::read_to_string(ef).map_err(|e| {
                StageError::Failed("embed".into(), format!("read embeddings_file: {e}"))
            })?
        } else {
            let status = Command::new("python3")
                .arg(&self.script)
                .arg(&in_path)
                .arg(&out_path)
                .arg(&model_path)
                .arg(&self.model)
                .status()
                .map_err(|e| StageError::Failed("embed".into(), format!("spawn glue: {e}")))?;
            if !status.success() {
                return Err(StageError::Failed(
                    "embed".into(),
                    format!("glue exited {status} (see stderr); retry trail in run log"),
                ));
            }
            fs::read_to_string(&out_path).map_err(|e| {
                StageError::Failed("embed".into(), format!("read output: {e}"))
            })?
        };
        // Join embeddings back by chunk_id. Fail closed on any miss.
        let mut emb: BTreeMap<String, (Vec<f64>, String, String)> = BTreeMap::new();
        for line in out_text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let v: Value = serde_json::from_str(line)
                .map_err(|e| StageError::Failed("embed".into(), format!("parse glue output: {e}")))?;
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
        let model_info: Value = serde_json::from_str(
            &fs::read_to_string(&model_path).unwrap_or_else(|_| "{}".into()),
        )
        .unwrap_or(json!({}));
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

fn write_chained_jsonl(path: &Path, items: &[(String, Value)]) -> std::io::Result<usize> {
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
        out.write_all(serde_json::to_string(&line).unwrap_or_default().as_bytes())?;
        out.write_all(b"\n")?;
        prev = line_hash;
    }
    out.flush()?;
    Ok(items.len())
}

impl Stage for LoadStage {
    fn id(&self) -> &str {
        "load"
    }
    fn kind(&self) -> StageKind {
        StageKind::Load
    }
    fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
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
            write_chained_jsonl(&self.out_dir.join(name), items)
                .map_err(|e| StageError::Failed("load".into(), format!("write {name}: {e}")))
        };
        w("files.jsonl", &files)?;
        w("chunks.jsonl", &chunks)?;
        w("entities.jsonl", &entities)?;
        w("edges.jsonl", &edges)?;

        // run-params.json: every determinism parameter, recorded.
        let params = json!({
            "chunk_size_chars": CHUNK_SIZE,
            "chunk_overlap_chars": CHUNK_OVERLAP,
            "chunk_boundary": "paragraph (blank-line split), greedy; overlong paragraphs hard-split",
            "max_file_bytes": MAX_FILE_BYTES,
            "exclude_dirs": EXCLUDE_DIRS,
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
        });
        fs::write(self.out_dir.join("run-params.json"), serde_json::to_string_pretty(&params).unwrap())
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
mod walk_repomix_tests {
    use super::*;

    fn test_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!(
            "ingest-walk-repomix-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn pack_bytes() -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"This file is a merged representation of the codebase, combined into a single document by Repomix.\n\n");
        p.extend_from_slice(b"<file path=\"a/one.txt\">\nhello one\n</file>\n");
        p.extend_from_slice(b"<file path=\"b/two.rs\">\nfn main() {}\n</file>\n");
        p
    }

    fn walk(root: &Path, max_file_bytes: u64, expand_repomix: bool) -> Vec<Value> {
        let stage = WalkStage {
            root: root.to_path_buf(),
            corpus: "test".into(),
            max_file_bytes,
            extra_exclude: vec![],
            expand_repomix,
        };
        let out = stage.run(&[]).expect("walk runs");
        out.records.iter().map(|r| r.payload.clone()).collect()
    }

    #[test]
    fn walk_expands_repomix_pack_when_enabled() {
        let d = test_dir("expand");
        fs::write(d.join("pack.txt"), pack_bytes()).unwrap();
        fs::write(d.join("plain.md"), b"plain\n").unwrap();
        let recs = walk(&d, MAX_FILE_BYTES, true);
        let by_rel = |rel: &str| recs.iter().find(|r| r["rel_path"] == rel);
        // The plain file is untouched by expansion.
        assert!(by_rel("plain.md").is_some());
        // The pack becomes a container record, not a text file.
        let container = by_rel("pack.txt").expect("container record");
        assert_eq!(container["skipped"], "repomix_container");
        assert_eq!(container["member_count"], 2);
        // Members are first-class file records with receipt digests.
        let one = by_rel("pack.txt/a/one.txt").expect("member one");
        assert_eq!(one["member_path"], "a/one.txt");
        assert_eq!(one["container_rel_path"], "pack.txt");
        assert_eq!(one["sha256_raw"], sha256_hex(b"hello one\n"));
        assert_eq!(one["text"], "hello one\n");
        let two = by_rel("pack.txt/b/two.rs").expect("member two");
        assert_eq!(two["sha256_raw"], sha256_hex(b"fn main() {}\n"));
        // Payload ranges point inside the pack at the payload bytes.
        let start = one["payload_start"].as_u64().unwrap() as usize;
        let end = one["payload_end"].as_u64().unwrap() as usize;
        assert_eq!(&pack_bytes()[start..end], b"hello one\n");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn walk_treats_pack_as_plain_file_when_disabled() {
        let d = test_dir("disabled");
        fs::write(d.join("pack.txt"), pack_bytes()).unwrap();
        let recs = walk(&d, MAX_FILE_BYTES, false);
        assert_eq!(recs.len(), 1);
        assert_eq!(recs[0]["rel_path"], "pack.txt");
        assert!(recs[0].get("text").is_some());
        assert!(recs.iter().all(|r| r.get("member_path").is_none()));
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn walk_pack_over_file_cap_expands_but_cap_still_applies() {
        let d = test_dir("overcap");
        fs::write(d.join("pack.txt"), pack_bytes()).unwrap();
        fs::write(d.join("big.bin"), vec![b'x'; 500]).unwrap();
        // Cap below every payload: pack still expands (pack cap governs
        // the container read); members over the cap are skipped with
        // their digests kept; the big non-pack file is skipped whole.
        let recs = walk(&d, 4, true);
        let by_rel = |rel: &str| recs.iter().find(|r| r["rel_path"] == rel);
        let container = by_rel("pack.txt").expect("container record");
        assert_eq!(container["skipped"], "repomix_container");
        let one = by_rel("pack.txt/a/one.txt").expect("member one");
        assert_eq!(one["skipped"], "too_large");
        assert_eq!(one["sha256_raw"], sha256_hex(b"hello one\n"));
        let big = by_rel("big.bin").expect("big file record");
        assert_eq!(big["skipped"], "too_large");
        let _ = fs::remove_dir_all(&d);
    }
}
