//! Mapper functions: explicit, tested shape translation for the parse
//! stage (phases 4-5).
//!
//! Divergences the stage owns (the wiring units are factory-generated
//! "Do not hand-edit" and are NEVER edited):
//!
//! 1. **u1 (WO-050) parses the URI, not the content.** ParserRegistry
//!    sets `ParsedDoc.text = apply_parser(kind, source.uri)` — the URI
//!    string, not the landed bytes. It never reads the filesystem (it
//!    is pure). The stage reads the landed bytes and injects the real
//!    text after u1 (`inject_text`). For `html` the unit's strip_tags
//!    ran on the URI (a no-op); the stage mirrors the unit's documented
//!    strip algorithm over the real text (`strip_tags_mirror`, pinned
//!    against the unit's own test vectors).
//! 2. **u2 (WO-051) overwrites the format.** FormatDetection replaces
//!    u1's extension-based format with a content-based one, and plain
//!    text with no markers becomes `"unknown"`. The stage preserves
//!    u1's format in metadata (`preserve_registry_format`) before u2
//!    runs, and quarantines `"unknown"` (the unit's own rule: unknown
//!    formats quarantine, never guessed).
//! 3. **u3 (WO-052) reports via metadata.** BoundedParsing returns the
//!    doc unchanged with `metadata.bounded_parsing = {accepted, reason,
//!    max_depth_observed, bytes_scanned}`. The stage reads the verdict
//!    (`bounded_verdict`); a rejection quarantines the doc.
//! 4. **u5 (WO-054) classifies only what the stage writes.** The
//!    taxonomy reads `metadata.parse_error` (`{kind, offset, detail,
//!    input_hash}`) and attaches `metadata.parser_error_taxonomy`. On
//!    failure paths the stage builds the `parse_error` object
//!    (`parse_error_for`) and runs u5 so the quarantine carries a typed
//!    record; on clean docs u5 passes through unchanged.
//! 5. **u6 (WO-055) is a test harness, not a pipeline step.** It errors
//!    for any `source_id` outside its two-case golden corpus, so the
//!    production flow never calls it. It is exercised directly (adapter
//!    call, golden-001 fixture) in the flow tests.
//! 6. **u5 phase 5 (WO-064) returns a report, not a Chunk.** Its
//!    declared output is `%global:Chunk` but the JSON is a
//!    `CrossChunkContextResult` (`{chunk_id, source_id,
//!    subject_marker, object_marker, simulated}`) — it does not
//!    deserialize as a Chunk. The stage parses the report
//!    (`parse_cross_chunk_report`) and passes the ORIGINAL chunk on to
//!    u6; the report is recorded in the run receipt. The core is still
//!    simulated (Phase C rebuild); the receipt says so.
//! 7. **u7 phase 5 (WO-066) emits a per-chunk Batch.** Its "ledger
//!    summary for the run" covers one chunk (`total_chunks: 1`). The
//!    stage aggregates across chunks; a `Quarantined` batch excludes
//!    the chunk from downstream extraction.

use organelle_contracts::{Chunk, ParsedDoc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Mirror of phase-4 u1's private `strip_tags`: drop anything between
/// `<` and `>`, collapse whitespace runs to single spaces, trim.
/// The unit applied this to the URI; the stage applies it to the real
/// text for `html` docs. Pinned against the unit's own test vectors
/// (`"<p>hi   there</p>" -> "hi there"`, `"plain" -> "plain"`).
pub fn strip_tags_mirror(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_tag = false;
    for ch in text.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_space = false;
    for ch in out.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    collapsed.trim().to_string()
}

/// Mapper 1 — inject the real landed text into the ParsedDoc u1
/// produced from the URI. `parser_id` selects the transform: `html/1.0`
/// strips tags (mirroring u1's `strip_tags`, which ran on the URI);
/// every other registered parser is passthrough. All other fields
/// (source_id, format, metadata, parser_id) are preserved verbatim.
pub fn inject_text(doc: &ParsedDoc, text: &str) -> ParsedDoc {
    let processed = if doc.parser_id == "html/1.0" {
        strip_tags_mirror(text)
    } else {
        text.to_string()
    };
    ParsedDoc {
        source_id: doc.source_id.clone(),
        format: doc.format.clone(),
        text: processed,
        metadata: doc.metadata.clone(),
        parser_id: doc.parser_id.clone(),
    }
}

/// Mapper 2 — preserve u1's extension-based format in metadata before
/// u2 overwrites `doc.format` with its content-based detection. Key:
/// `registry_format`. If metadata is not an object it is replaced with
/// an object carrying only this key (u1 always emits an object, so
/// this is a defensive branch, not a live path).
pub fn preserve_registry_format(doc: &ParsedDoc) -> ParsedDoc {
    let mut out = doc.clone();
    let format = doc.format.clone();
    if let Some(obj) = out.metadata.as_object_mut() {
        obj.insert("registry_format".to_string(), Value::String(format));
    } else {
        out.metadata = serde_json::json!({ "registry_format": format });
    }
    out
}

/// The bounded-parse verdict u3 reports in `metadata.bounded_parsing`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundedVerdict {
    pub accepted: bool,
    pub reason: Option<String>,
    pub max_depth_observed: usize,
    pub bytes_scanned: usize,
}

/// Mapper 3 — read u3's verdict out of the doc's metadata. Missing or
/// malformed `bounded_parsing` is a mapper error (the doc did not come
/// from u3), never a silent accept.
pub fn bounded_verdict(doc: &ParsedDoc) -> Result<BoundedVerdict, String> {
    let v = doc
        .metadata
        .get("bounded_parsing")
        .ok_or_else(|| "doc has no metadata.bounded_parsing (not a u3 output)".to_string())?;
    serde_json::from_value(v.clone())
        .map_err(|e| format!("malformed bounded_parsing verdict: {e}"))
}

/// The four typed parser failure classes (WO-054), as u5 spells them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserErrorKind {
    UnsupportedFormat,
    TruncatedInput,
    CorruptStructure,
    BudgetExceeded,
}

impl ParserErrorKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ParserErrorKind::UnsupportedFormat => "unsupported_format",
            ParserErrorKind::TruncatedInput => "truncated_input",
            ParserErrorKind::CorruptStructure => "corrupt_structure",
            ParserErrorKind::BudgetExceeded => "budget_exceeded",
        }
    }
}

/// Mapper 4 — build the `metadata.parse_error` object u5 classifies:
/// `{kind, offset, detail, input_hash}`. `input_hash` is the sha256 of
/// the raw input bytes (the evidence anchor u5's record carries).
pub fn parse_error_for(
    doc: &ParsedDoc,
    kind: ParserErrorKind,
    offset: usize,
    detail: &str,
    input_hash: &str,
) -> ParsedDoc {
    let mut out = doc.clone();
    let err = serde_json::json!({
        "kind": kind.as_str(),
        "offset": offset,
        "detail": detail,
        "input_hash": input_hash,
    });
    if let Some(obj) = out.metadata.as_object_mut() {
        obj.insert("parse_error".to_string(), err);
    } else {
        out.metadata = serde_json::json!({ "parse_error": err });
    }
    out
}

/// The typed record u5 attaches at `metadata.parser_error_taxonomy`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParserErrorRecord {
    pub kind: String,
    pub source_id: String,
    pub format: String,
    pub parser_id: String,
    pub offset: usize,
    pub detail: String,
    pub input_hash: String,
}

/// Mapper 5 — read u5's typed record back out of the doc's metadata.
/// Returns None when u5 passed the doc through (no `parse_error` was
/// present, so no record was attached).
pub fn taxonomy_record(doc: &ParsedDoc) -> Option<ParserErrorRecord> {
    let v = doc.metadata.get("parser_error_taxonomy")?;
    serde_json::from_value(v.clone()).ok()
}

/// u5 phase 5's actual output shape (declared `%global:Chunk`, really a
/// report). `simulated` is pinned true until the Phase C rebuild.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossChunkContextReport {
    pub chunk_id: String,
    pub source_id: String,
    pub subject_marker: String,
    pub object_marker: String,
    pub simulated: bool,
}

/// Mapper 6 — parse u5 phase 5's report. The flow keeps the ORIGINAL
/// chunk and records this report; the report must never be fed to u6
/// as a Chunk (it lacks text/byte_range/chunk_size).
pub fn parse_cross_chunk_report(value: &Value) -> Result<CrossChunkContextReport, String> {
    serde_json::from_value(value.clone())
        .map_err(|e| format!("u5 cross-chunk output is not a CrossChunkContextResult: {e}"))
}

/// Mapper 7 — parse a fan-out adapter result into chunks. The adapter
/// returns a bare value for one output, a JSON array for many, and
/// null for zero. u1 phase 5 always emits >= 1 chunk (empty text yields
/// one empty chunk), so null is an error here, not an empty vec.
pub fn parse_chunk_fanout(value: &Value) -> Result<Vec<Chunk>, String> {
    match value {
        Value::Null => Err("chunking fan-out returned null (expected >= 1 chunk)".to_string()),
        Value::Array(items) => items
            .iter()
            .map(|v| {
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("fan-out item is not a Chunk: {e}"))
            })
            .collect(),
        single => Ok(vec![serde_json::from_value(single.clone())
            .map_err(|e| format!("fan-out output is not a Chunk: {e}") )?]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Stage;

    fn parsed_doc() -> ParsedDoc {
        ParsedDoc {
            source_id: "s1".into(),
            format: "markdown".into(),
            text: "file:///x.md".into(),
            metadata: serde_json::json!({"uri": "file:///x.md"}),
            parser_id: "md/1.0".into(),
        }
    }

    #[test]
    fn inject_text_replaces_uri_text_and_preserves_rest() {
        let doc = parsed_doc();
        let out = inject_text(&doc, "# Hello\nReal content here");
        assert_eq!(out.text, "# Hello\nReal content here");
        assert_eq!(out.source_id, "s1");
        assert_eq!(out.format, "markdown");
        assert_eq!(out.parser_id, "md/1.0");
        assert_eq!(out.metadata, doc.metadata);
    }

    #[test]
    fn inject_text_strips_tags_for_html_parser() {
        let mut doc = parsed_doc();
        doc.parser_id = "html/1.0".into();
        doc.format = "html".into();
        let out = inject_text(&doc, "<p>hi   there</p> <b>bold</b>");
        assert_eq!(out.text, "hi there bold");
        assert!(!out.text.contains('<'));
    }

    #[test]
    fn strip_tags_mirror_matches_unit_vectors() {
        // Vectors from phase-4 u1's own strip_tags_deterministic test.
        assert_eq!(strip_tags_mirror("<p>hi   there</p>"), "hi there");
        assert_eq!(strip_tags_mirror("plain"), "plain");
        assert_eq!(strip_tags_mirror(""), "");
        assert_eq!(strip_tags_mirror("<div>a<b>c</b></div>"), "ac");
    }

    #[test]
    fn preserve_registry_format_keeps_u1_format() {
        let doc = parsed_doc();
        let out = preserve_registry_format(&doc);
        assert_eq!(out.metadata["registry_format"], "markdown");
        assert_eq!(out.format, "markdown");
        assert_eq!(out.metadata["uri"], "file:///x.md");
    }

    #[test]
    fn bounded_verdict_parses_accept_and_reject() {
        let mut doc = parsed_doc();
        doc.metadata = serde_json::json!({
            "bounded_parsing": {
                "accepted": true,
                "reason": null,
                "max_depth_observed": 3,
                "bytes_scanned": 42
            }
        });
        let v = bounded_verdict(&doc).unwrap();
        assert_eq!(
            v,
            BoundedVerdict {
                accepted: true,
                reason: None,
                max_depth_observed: 3,
                bytes_scanned: 42
            }
        );
        doc.metadata = serde_json::json!({
            "bounded_parsing": {
                "accepted": false,
                "reason": "depth budget exceeded: 300 > 256",
                "max_depth_observed": 0,
                "bytes_scanned": 300
            }
        });
        let v = bounded_verdict(&doc).unwrap();
        assert!(!v.accepted);
        assert!(v.reason.unwrap().contains("depth budget"));
    }

    #[test]
    fn bounded_verdict_missing_is_error() {
        let doc = parsed_doc();
        assert!(bounded_verdict(&doc).is_err());
    }

    #[test]
    fn parse_error_round_trips_through_taxonomy_record_shape() {
        let doc = parsed_doc();
        let with_err = parse_error_for(
            &doc,
            ParserErrorKind::BudgetExceeded,
            300,
            "depth budget exceeded",
            "abc123",
        );
        let err = &with_err.metadata["parse_error"];
        assert_eq!(err["kind"], "budget_exceeded");
        assert_eq!(err["offset"], 300);
        assert_eq!(err["detail"], "depth budget exceeded");
        assert_eq!(err["input_hash"], "abc123");
        // No taxonomy record yet (u5 has not run).
        assert!(taxonomy_record(&with_err).is_none());
        // A doc carrying u5's record parses back.
        let mut with_rec = with_err.clone();
        with_rec.metadata["parser_error_taxonomy"] = serde_json::json!({
            "kind": "budget_exceeded",
            "source_id": "s1",
            "format": "markdown",
            "parser_id": "md/1.0",
            "offset": 300,
            "detail": "depth budget exceeded",
            "input_hash": "abc123"
        });
        let rec = taxonomy_record(&with_rec).unwrap();
        assert_eq!(rec.kind, "budget_exceeded");
        assert_eq!(rec.offset, 300);
    }

    #[test]
    fn cross_chunk_report_parses_and_is_not_a_chunk() {
        let v = serde_json::json!({
            "chunk_id": "c1",
            "source_id": "s1",
            "subject_marker": "Subject",
            "object_marker": "Object",
            "simulated": true
        });
        let r = parse_cross_chunk_report(&v).unwrap();
        assert_eq!(r.subject_marker, "Subject");
        assert!(r.simulated);
        // And it does NOT deserialize as a Chunk (no text/byte_range).
        assert!(serde_json::from_value::<Chunk>(v).is_err());
    }

    #[test]
    fn chunk_fanout_parses_single_array_and_rejects_null() {
        let chunk = Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (0, 5),
            chunk_size: 2000,
        };
        let single = serde_json::to_value(&chunk).unwrap();
        assert_eq!(parse_chunk_fanout(&single).unwrap().len(), 1);
        let array = Value::Array(vec![single.clone(), single]);
        assert_eq!(parse_chunk_fanout(&array).unwrap().len(), 2);
        assert!(parse_chunk_fanout(&Value::Null).is_err());
    }

    #[test]
    fn sha256_hex_known_vector() {
        assert_eq!(
            sha256_hex(b"hello"),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
    }

    #[test]
    fn quality_batch_stage_is_readable() {
        // The flow keys chunk acceptance off the u7 batch stage.
        let b = organelle_contracts::Batch {
            batch_id: "cql-x".into(),
            stage: Stage::Quarantined,
            manifest_hash: "h".into(),
            receipt_chain_head: "h".into(),
        };
        assert_eq!(b.stage, Stage::Quarantined);
    }
}
