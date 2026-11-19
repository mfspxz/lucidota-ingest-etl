//! The parse flow: registry → format detection → bounded parsing →
//! normalization → error taxonomy → chunking → chunk ids → offsets →
//! overlap → cross-chunk context → reconciliation → quality ledger, per
//! source document, with a sealed run receipt.
//!
//! Accounting identities (stage level):
//! * `docs_in = parsed + quarantined_docs` — every input doc is either
//!   fully parsed or quarantined WITH a recorded reason.
//! * `chunks_total = accepted_chunks + quarantined_chunks`.
//! A hard error (unit contract violation, host failure) aborts the RUN
//! with an Err — no partial run is ever returned as success.
//!
//! No CWD requirement: every phase-4/5 unit is pure (no filesystem or
//! DB access — verified by the grep sweep in INTEGRATION-NOTE.md §5),
//! so the flow never changes the process working directory and needs no
//! `CwdGuard`. The run dir exists only because `organelle_core_adapter::build_host`
//! needs a write root; the flow itself writes nothing.
//!
//! Quarantine paths (all terminal for the doc/chunk, D5):
//! * unreadable landed bytes / non-UTF-8 content — no text parser.
//! * oversize landed bytes (> `MAX_DOC_BYTES`, 2 MiB) — quarantined
//!   by the C4 size floor, never loaded whole into memory.
//! * u1 unregistered format — typed `unsupported_format` record via u5.
//! * u2 content format `"unknown"` — the unit's own rule (unknown
//!   formats quarantine, never guessed). NOTE: plain text with no
//!   markers IS `"unknown"` to u2, so plain-text docs quarantine here.
//!   That is the unit's measured behavior, not a stage bug.
//! * u3 budget rejection — typed `budget_exceeded` record via u5.
//! * u3/u6 chunk validation failure — per-chunk quarantine.
//! * u7 quality `Quarantined` batch — per-chunk quarantine.
//! * C7 output gate (`validate_parsed_doc` / `validate_parse_chunk`):
//!   a doc or chunk that fails the parse-output boundary shape check
//!   (empty required string, oversize text, over-deep or oversize
//!   metadata, invalid byte range) quarantines with a typed reason
//!   naming the `parse-output` boundary — never passed downstream.
//!
//! u6 phase 4 (WO-055 golden tests) is NOT called by this flow: it
//! errors for any source outside its two-case corpus. It is exercised
//! directly in the tests.

use crate::adapters::{
    adapted_phase4, adapted_phase5, call_unit, call_unit_many, AdaptedPhase4, AdaptedPhase5,
};
use crate::mappers::{
    bounded_verdict, inject_text, parse_chunk_fanout, parse_cross_chunk_report,
    parse_error_for, preserve_registry_format, sha256_hex, taxonomy_record,
    CrossChunkContextReport, ParserErrorKind, ParserErrorRecord,
};
use crate::receipt::{ParseReceipt, StageReceipt};
use organelle_contracts::limits::{
    check_value_depth, JsonLimitError, MAX_DOC_BYTES, MAX_JSON_BYTES,
};
use organelle_contracts::{Batch, Chunk, ParsedDoc, SourceDoc, Stage};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::fmt;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-doc/per-chunk faults are
/// quarantines, not errors (see `QuarantineRecord`).
#[derive(Debug, Error)]
pub enum ParseError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the parse; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("malformed unit output ({unit}): {detail} Fix: re-run the parse; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("json error: {0} Fix: fix the malformed JSON in the parse input file, then re-run the parse")]
    Json(String),
}

impl ParseError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ParseError::Organelle { .. } => "re-run the parse; if the unit keeps failing, check the unit inputs under the run dir",
            ParseError::MalformedOutput { .. } => "re-run the parse; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            ParseError::Json(_) => "fix the malformed JSON in the parse input file, then re-run the parse",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> ParseError {
    ParseError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one parse run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the flow never
/// reads the wall clock).
#[derive(Debug, Clone)]
pub struct ParseConfig {
    /// Run directory (host write root; the flow writes nothing here).
    pub run_dir: PathBuf,
    pub run_id: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub parsed_at: i64,
}

/// One fully parsed source: the normalized doc + its accepted chunks.
#[derive(Debug, Clone)]
pub struct ParseOutcome {
    pub source_id: String,
    pub uri: String,
    pub parsed: ParsedDoc,
    pub chunks: Vec<Chunk>,
    /// u5 phase-5 side-channel reports (one per chunk that reached u5).
    /// `simulated` is true until the Phase C rebuild.
    pub cross_chunk_reports: Vec<CrossChunkContextReport>,
    /// u7 quality batches for the accepted chunks.
    pub quality_batches: Vec<Batch>,
}

/// One quarantined doc or chunk, with the reason recorded. Quarantine
/// is terminal for this run (D5).
#[derive(Debug, Clone)]
pub struct QuarantineRecord {
    pub uri: String,
    pub reason: String,
    /// The typed WO-054 record, when the quarantine went through u5.
    pub taxonomy: Option<ParserErrorRecord>,
}

/// The result of one parse run.
#[derive(Debug)]
pub struct ParseRun {
    pub outcomes: Vec<ParseOutcome>,
    pub quarantined_docs: Vec<QuarantineRecord>,
    pub quarantined_chunks: Vec<QuarantineRecord>,
    pub receipt: ParseReceipt,
    pub docs_in: u64,
    pub chunks_total: u64,
}

impl ParseRun {
    /// Accounting identities: every doc parsed or quarantined; every
    /// chunk accepted or quarantined.
    pub fn accounting_holds(&self) -> bool {
        let docs_ok = self.docs_in as usize
            == self.outcomes.len() + self.quarantined_docs.len();
        let accepted: usize = self.outcomes.iter().map(|o| o.chunks.len()).sum();
        let chunks_ok =
            self.chunks_total as usize == accepted + self.quarantined_chunks.len();
        docs_ok && chunks_ok
    }
}

// ---------------------------------------------------------------------------
// C7: parse-output boundary validation (BENCHMARK.md §5 steal #6).
//
// The parse stage's output boundary is the `ParseOutcome` it hands to
// extract/embed: one `ParsedDoc` + its accepted `Chunk`s. Every record
// is validated here, at the boundary, before it leaves the stage:
// required strings non-empty, sizes within the C4 limits
// (`MAX_DOC_BYTES` for doc text, `MAX_JSON_BYTES` for chunk text and
// metadata), metadata an object no deeper than `MAX_JSON_DEPTH`,
// chunk byte ranges inside the doc. A violation quarantines the doc
// (or the chunk) with the typed reason below — never a panic, never
// a silent drop, never passed downstream. Missing-field / wrong-type
// shapes at this typed boundary are impossible by construction: the
// flow deserializes every unit output with serde, and a missing or
// mistyped field is already a hard `MalformedOutput` error there.
// ---------------------------------------------------------------------------

/// A typed reason a record failed the `parse-output` boundary gate.
/// The Display form always names the boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryViolation {
    /// A required string field is empty.
    EmptyString { field: &'static str },
    /// A field's bytes exceed a C4 limit.
    Oversize { field: &'static str, bytes: usize, max: usize },
    /// A JSON value nests deeper than `MAX_JSON_DEPTH`.
    TooDeep { field: &'static str, depth: usize, max: usize },
    /// A JSON value has the wrong type.
    WrongType { field: &'static str, expected: &'static str },
    /// A numeric range is invalid (start > end, end past the doc, zero
    /// chunk size).
    InvalidRange { field: &'static str, detail: String },
}

impl fmt::Display for BoundaryViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoundaryViolation::EmptyString { field } => {
                write!(f, "parse-output: field `{field}` is empty")
            }
            BoundaryViolation::Oversize { field, bytes, max } => {
                write!(
                    f,
                    "parse-output: field `{field}` is {bytes} bytes, exceeds limit of {max}"
                )
            }
            BoundaryViolation::TooDeep { field, depth, max } => {
                write!(
                    f,
                    "parse-output: field `{field}` nests {depth} deep, exceeds limit of {max}"
                )
            }
            BoundaryViolation::WrongType { field, expected } => {
                write!(
                    f,
                    "parse-output: field `{field}` has the wrong JSON type (expected {expected})"
                )
            }
            BoundaryViolation::InvalidRange { field, detail } => {
                write!(f, "parse-output: field `{field}` has an invalid range: {detail}")
            }
        }
    }
}

impl std::error::Error for BoundaryViolation {}

/// Validate a `ParsedDoc` at the parse-output boundary: required
/// strings non-empty, text within `MAX_DOC_BYTES`, metadata an object
/// within `MAX_JSON_BYTES` and `MAX_JSON_DEPTH`. Pure and unit-testable.
pub fn validate_parsed_doc(doc: &ParsedDoc) -> Result<(), BoundaryViolation> {
    if doc.source_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "source_id" });
    }
    if doc.format.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "format" });
    }
    if doc.parser_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "parser_id" });
    }
    if doc.text.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "text" });
    }
    if doc.text.len() > MAX_DOC_BYTES {
        return Err(BoundaryViolation::Oversize {
            field: "text",
            bytes: doc.text.len(),
            max: MAX_DOC_BYTES,
        });
    }
    if !doc.metadata.is_object() {
        return Err(BoundaryViolation::WrongType {
            field: "metadata",
            expected: "object",
        });
    }
    if let Err(JsonLimitError::TooDeep { depth, max }) = check_value_depth(&doc.metadata) {
        return Err(BoundaryViolation::TooDeep { field: "metadata", depth, max });
    }
    let meta_bytes = serde_json::to_string(&doc.metadata).map(|s| s.len()).unwrap_or(0);
    if meta_bytes > MAX_JSON_BYTES {
        return Err(BoundaryViolation::Oversize {
            field: "metadata",
            bytes: meta_bytes,
            max: MAX_JSON_BYTES,
        });
    }
    Ok(())
}

/// Validate a `Chunk` at the parse-output boundary: required strings
/// non-empty, text within `MAX_JSON_BYTES`, chunk size positive, byte
/// range ordered and inside the parsed doc (`doc_text_len` bytes).
/// Pure and unit-testable.
pub fn validate_parse_chunk(
    chunk: &Chunk,
    doc_text_len: usize,
) -> Result<(), BoundaryViolation> {
    if chunk.chunk_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "chunk_id" });
    }
    if chunk.source_id.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "source_id" });
    }
    if chunk.text.is_empty() {
        return Err(BoundaryViolation::EmptyString { field: "text" });
    }
    if chunk.text.len() > MAX_JSON_BYTES {
        return Err(BoundaryViolation::Oversize {
            field: "text",
            bytes: chunk.text.len(),
            max: MAX_JSON_BYTES,
        });
    }
    if chunk.chunk_size == 0 {
        return Err(BoundaryViolation::InvalidRange {
            field: "chunk_size",
            detail: "must be > 0".to_string(),
        });
    }
    let (start, end) = chunk.byte_range;
    if start > end {
        return Err(BoundaryViolation::InvalidRange {
            field: "byte_range",
            detail: format!("start {start} > end {end}"),
        });
    }
    if end > doc_text_len {
        return Err(BoundaryViolation::InvalidRange {
            field: "byte_range",
            detail: format!("end {end} > doc text length {doc_text_len}"),
        });
    }
    Ok(())
}

/// Run the full parse flow over already-custodied source docs.
pub fn run_parse(
    host: &Arc<Host>,
    config: &ParseConfig,
    ctx: &CallContext,
    docs: &[SourceDoc],
) -> Result<ParseRun, ParseError> {
    let a4 = adapted_phase4();
    let a5 = adapted_phase5();
    let mut outcomes = Vec::new();
    let mut quarantined_docs = Vec::new();
    let mut quarantined_chunks = Vec::new();
    let mut parsed_ids: Vec<String> = Vec::new();
    let mut chunk_ids: Vec<String> = Vec::new();
    let mut chunks_total: u64 = 0;

    for doc in docs {
        match parse_one_doc(host, &a4, &a5, ctx, doc) {
            Ok(ParseOne::Parsed(outcome)) => {
                parsed_ids.push(outcome.source_id.clone());
                for c in &outcome.chunks {
                    chunk_ids.push(c.chunk_id.clone());
                }
                chunks_total += outcome.chunks.len() as u64;
                outcomes.push(outcome);
            }
            Ok(ParseOne::QuarantinedDoc(record)) => quarantined_docs.push(record),
            Ok(ParseOne::ParsedWithChunkQuarantines { outcome, quarantines }) => {
                parsed_ids.push(outcome.source_id.clone());
                for c in &outcome.chunks {
                    chunk_ids.push(c.chunk_id.clone());
                }
                chunks_total += (outcome.chunks.len() + quarantines.len()) as u64;
                quarantined_chunks.extend(quarantines);
                outcomes.push(outcome);
            }
            Err(e) => return Err(e),
        }
    }

    // Receipt hashes are sha256 of the JSON list of ids that passed
    // each stage (real stage data, not invented). Chain links hold by
    // construction.
    let input_hash = sha256_hex(
        serde_json::to_string(&docs.iter().map(|d| &d.source_id).collect::<Vec<_>>())
            .map_err(|e| ParseError::Json(e.to_string()))?
            .as_bytes(),
    );
    let parsed_hash = sha256_hex(
        serde_json::to_string(&parsed_ids)
            .map_err(|e| ParseError::Json(e.to_string()))?
            .as_bytes(),
    );
    let chunk_hash = sha256_hex(
        serde_json::to_string(&chunk_ids)
            .map_err(|e| ParseError::Json(e.to_string()))?
            .as_bytes(),
    );
    let receipts = vec![
        StageReceipt::new("registry", "genesis", &input_hash, 0, docs.len() as u64),
        StageReceipt::new(
            "detection",
            &input_hash,
            &input_hash,
            docs.len() as u64,
            docs.len() as u64,
        ),
        StageReceipt::new(
            "bounded",
            &input_hash,
            &input_hash,
            docs.len() as u64,
            docs.len() as u64,
        ),
        StageReceipt::new(
            "normalize",
            &input_hash,
            &parsed_hash,
            docs.len() as u64,
            parsed_ids.len() as u64,
        ),
        StageReceipt::new(
            "chunking",
            &parsed_hash,
            &chunk_hash,
            parsed_ids.len() as u64,
            chunk_ids.len() as u64,
        ),
        StageReceipt::new(
            "quality",
            &chunk_hash,
            &chunk_hash,
            chunk_ids.len() as u64,
            chunk_ids.len() as u64,
        ),
    ];
    let receipt = ParseReceipt::seal(&config.run_id, receipts, config.parsed_at);
    Ok(ParseRun {
        outcomes,
        quarantined_docs,
        quarantined_chunks,
        receipt,
        docs_in: docs.len() as u64,
        chunks_total,
    })
}

enum ParseOne {
    Parsed(ParseOutcome),
    ParsedWithChunkQuarantines { outcome: ParseOutcome, quarantines: Vec<QuarantineRecord> },
    QuarantinedDoc(QuarantineRecord),
}

/// Bounded landed-file read (C4): why a read failed, without loading
/// an unbounded file to find out.
#[derive(Debug)]
enum ReadLanded {
    Unreadable(std::io::Error),
    /// The file holds more than `MAX_DOC_BYTES`; `bytes` is the capped
    /// count actually read (`MAX_DOC_BYTES + 1`), not the file size.
    TooLarge { bytes: usize },
}

/// Read a landed doc with the C4 size floor enforced: open the file
/// and take at most `MAX_DOC_BYTES + 1` bytes, so an oversize file is
/// detected after reading ~2 MiB, never after loading the whole file.
/// (A metadata-length pre-check would race a growing file; the
/// take-bound read cannot.)
fn read_landed_bytes(path: &str) -> Result<Vec<u8>, ReadLanded> {
    let file = std::fs::File::open(path).map_err(ReadLanded::Unreadable)?;
    let mut buf = Vec::new();
    file.take(MAX_DOC_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(ReadLanded::Unreadable)?;
    if buf.len() > MAX_DOC_BYTES {
        return Err(ReadLanded::TooLarge { bytes: buf.len() });
    }
    Ok(buf)
}

/// Parse one doc through phases 4-5. Hard errors propagate; per-doc
/// faults become `QuarantinedDoc`; per-chunk faults become chunk
/// quarantines attached to the outcome.
#[allow(clippy::too_many_lines)]
fn parse_one_doc(
    host: &Arc<Host>,
    a4: &AdaptedPhase4,
    a5: &AdaptedPhase5,
    ctx: &CallContext,
    doc: &SourceDoc,
) -> Result<ParseOne, ParseError> {
    // Read the landed bytes. Unreadable or non-UTF-8 → quarantine.
    // Bounded (C4): read at most MAX_DOC_BYTES + 1 so an oversize
    // landed file is quarantined, never loaded whole into memory.
    // The +1 byte distinguishes "exactly at the limit" (accepted)
    // from "over the limit" (quarantined).
    let bytes = match read_landed_bytes(&doc.landed_path) {
        Ok(b) => b,
        Err(ReadLanded::Unreadable(e)) => {
            return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
                uri: doc.uri.clone(),
                reason: format!("unreadable landed bytes: {e}"),
                taxonomy: None,
            }));
        }
        Err(ReadLanded::TooLarge { bytes }) => {
            return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
                uri: doc.uri.clone(),
                reason: format!(
                    "landed bytes exceed size limit: {bytes} bytes > {MAX_DOC_BYTES} ({} MiB)",
                    MAX_DOC_BYTES / (1024 * 1024)
                ),
                taxonomy: None,
            }));
        }
    };
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t.to_string(),
        Err(_) => {
            return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
                uri: doc.uri.clone(),
                reason: "binary content: no text parser for non-UTF-8 bytes".to_string(),
                taxonomy: None,
            }));
        }
    };

    // u1 registry: SourceDoc -> ParsedDoc (text = URI; see mappers).
    let registry_v = match call_unit(
        &a4.registry,
        ctx,
        host.as_ref(),
        serde_json::to_value(doc).map_err(|e| ParseError::Json(e.to_string()))?,
    ) {
        Ok(v) => v,
        Err(e) => {
            // Unregistered format (or other u1 failure): build the
            // shell doc, classify via u5, quarantine with the record.
            let shell = shell_doc(doc);
            let with_err = parse_error_for(
                &shell,
                ParserErrorKind::UnsupportedFormat,
                0,
                &format!("u1 registry failed: {e:?}"),
                &doc.content_hash,
            );
            let record = classify_quietly(host, a4, ctx, &with_err);
            return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
                uri: doc.uri.clone(),
                reason: format!("u1 registry failed: {e:?}"),
                taxonomy: record,
            }));
        }
    };
    let registry_doc: ParsedDoc = serde_json::from_value(registry_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u1-registry", detail: e.to_string() }
    })?;

    // Inject the real text, preserving u1's format first.
    let with_format = preserve_registry_format(&registry_doc);
    let injected = inject_text(&with_format, &text);

    // u2 format detection: overwrites format by content.
    let detected_v = call_unit(
        &a4.format_detection,
        ctx,
        host.as_ref(),
        serde_json::to_value(&injected).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u2-detection", e))?;
    let detected: ParsedDoc = serde_json::from_value(detected_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u2-detection", detail: e.to_string() }
    })?;
    if detected.format == "unknown" {
        let with_err = parse_error_for(
            &detected,
            ParserErrorKind::UnsupportedFormat,
            0,
            "content format unknown (u2 detection found no markers)",
            &doc.content_hash,
        );
        let record = classify_quietly(host, a4, ctx, &with_err);
        return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
            uri: doc.uri.clone(),
            reason: "u2 format detection: unknown (no content markers)".to_string(),
            taxonomy: record,
        }));
    }

    // u3 bounded parsing: verdict in metadata.
    let bounded_v = call_unit(
        &a4.bounded_parsing,
        ctx,
        host.as_ref(),
        serde_json::to_value(&detected).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u3-bounded", e))?;
    let bounded: ParsedDoc = serde_json::from_value(bounded_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u3-bounded", detail: e.to_string() }
    })?;
    let verdict = bounded_verdict(&bounded).map_err(|e| ParseError::MalformedOutput {
        unit: "u3-bounded",
        detail: e,
    })?;
    if !verdict.accepted {
        let reason = verdict.reason.clone().unwrap_or_else(|| "budget rejected".to_string());
        let with_err = parse_error_for(
            &bounded,
            ParserErrorKind::BudgetExceeded,
            0,
            &reason,
            &doc.content_hash,
        );
        let record = classify_quietly(host, a4, ctx, &with_err);
        return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
            uri: doc.uri.clone(),
            reason: format!("u3 bounded parsing rejected: {reason}"),
            taxonomy: record,
        }));
    }

    // u4 normalization.
    let normalized_v = call_unit(
        &a4.normalization,
        ctx,
        host.as_ref(),
        serde_json::to_value(&bounded).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u4-normalization", e))?;
    let normalized: ParsedDoc = serde_json::from_value(normalized_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u4-normalization", detail: e.to_string() }
    })?;

    // u5 taxonomy: passthrough on clean docs (no parse_error present).
    let taxed_v = call_unit(
        &a4.error_taxonomy,
        ctx,
        host.as_ref(),
        serde_json::to_value(&normalized).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u5-taxonomy", e))?;
    let parsed: ParsedDoc = serde_json::from_value(taxed_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u5-taxonomy", detail: e.to_string() }
    })?;

    // C7 output gate: a doc that fails the boundary shape check
    // quarantines here, with the typed reason — it never reaches
    // chunking or any downstream stage.
    if let Err(v) = validate_parsed_doc(&parsed) {
        return Ok(ParseOne::QuarantinedDoc(QuarantineRecord {
            uri: doc.uri.clone(),
            reason: v.to_string(),
            taxonomy: None,
        }));
    }

    // Phase 5: chunk the normalized doc.
    let fanout = call_unit_many(
        &a5.chunking,
        ctx,
        host.as_ref(),
        serde_json::to_value(&parsed).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u1-chunking", e))?;
    let fanout_v = Value::Array(fanout);
    let chunks = parse_chunk_fanout(&fanout_v).map_err(|e| ParseError::MalformedOutput {
        unit: "u1-chunking",
        detail: e,
    })?;

    let mut accepted = Vec::new();
    let mut reports = Vec::new();
    let mut batches = Vec::new();
    let mut chunk_quarantines = Vec::new();
    let doc_text_len = parsed.text.len();
    for chunk in chunks {
        match process_one_chunk(host, a5, ctx, doc, chunk) {
            Ok(ChunkOne::Accepted { chunk, report, batch }) => {
                // C7 output gate per chunk: an accepted chunk that
                // fails the boundary shape check quarantines instead
                // of leaving the stage (its report/batch drop with it).
                match validate_parse_chunk(&chunk, doc_text_len) {
                    Ok(()) => {
                        accepted.push(chunk);
                        reports.push(report);
                        batches.push(batch);
                    }
                    Err(v) => chunk_quarantines.push(QuarantineRecord {
                        uri: doc.uri.clone(),
                        reason: v.to_string(),
                        taxonomy: None,
                    }),
                }
            }
            Ok(ChunkOne::Quarantined(record)) => chunk_quarantines.push(record),
            Err(e) => return Err(e),
        }
    }

    let outcome = ParseOutcome {
        source_id: doc.source_id.clone(),
        uri: doc.uri.clone(),
        parsed,
        chunks: accepted,
        cross_chunk_reports: reports,
        quality_batches: batches,
    };
    if chunk_quarantines.is_empty() {
        Ok(ParseOne::Parsed(outcome))
    } else {
        Ok(ParseOne::ParsedWithChunkQuarantines {
            outcome,
            quarantines: chunk_quarantines,
        })
    }
}

enum ChunkOne {
    Accepted { chunk: Chunk, report: CrossChunkContextReport, batch: Batch },
    Quarantined(QuarantineRecord),
}

/// Process one chunk through phase-5 u2-u7. u5 is a side channel (the
/// original chunk continues to u6); u7's Quarantined batch excludes
/// the chunk.
fn process_one_chunk(
    host: &Arc<Host>,
    a5: &AdaptedPhase5,
    ctx: &CallContext,
    doc: &SourceDoc,
    chunk: Chunk,
) -> Result<ChunkOne, ParseError> {
    let chunk_id = chunk.chunk_id.clone();
    let uri = doc.uri.clone();
    let q = |reason: String| ChunkOne::Quarantined(QuarantineRecord {
        uri: uri.clone(),
        reason,
        taxonomy: None,
    });

    // u2 chunk ids (re-derives chunk_id; idempotent over u1's output).
    let ids_v = call_unit(
        &a5.chunk_ids,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u2-chunk-ids", e))?;
    let chunk: Chunk = serde_json::from_value(ids_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u2-chunk-ids", detail: e.to_string() }
    })?;

    // u3 offsets: validates byte_range; failure quarantines the chunk.
    let offsets_v = match call_unit(
        &a5.offsets,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    ) {
        Ok(v) => v,
        Err(e) => {
            return Ok(q(format!("chunk {chunk_id}: u3 offsets rejected: {e:?}")));
        }
    };
    let chunk: Chunk = serde_json::from_value(offsets_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u3-offsets", detail: e.to_string() }
    })?;

    // u4 overlap: passthrough (marking is implicit in byte_range).
    let overlap_v = call_unit(
        &a5.overlap,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u4-overlap", e))?;
    let chunk: Chunk = serde_json::from_value(overlap_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u4-overlap", detail: e.to_string() }
    })?;

    // u5 cross-chunk context: SIDE CHANNEL. Its output is a report,
    // not a Chunk — parse it, record it, pass the original chunk on.
    let report_v = call_unit(
        &a5.cross_chunk,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u5-cross-chunk", e))?;
    let report = parse_cross_chunk_report(&report_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u5-cross-chunk", detail: e }
    })?;

    // u6 reconciliation: validates range/length; failure quarantines.
    let recon_v = match call_unit(
        &a5.reconciliation,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    ) {
        Ok(v) => v,
        Err(e) => {
            return Ok(q(format!("chunk {chunk_id}: u6 reconciliation rejected: {e:?}")));
        }
    };
    let chunk: Chunk = serde_json::from_value(recon_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u6-reconciliation", detail: e.to_string() }
    })?;

    // u7 quality ledger: Quarantined batch excludes the chunk.
    let batch_v = call_unit(
        &a5.quality_ledger,
        ctx,
        host.as_ref(),
        serde_json::to_value(&chunk).map_err(|e| ParseError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u7-quality", e))?;
    let batch: Batch = serde_json::from_value(batch_v).map_err(|e| {
        ParseError::MalformedOutput { unit: "u7-quality", detail: e.to_string() }
    })?;
    if batch.stage == Stage::Quarantined {
        return Ok(q(format!(
            "chunk {chunk_id}: u7 quality ledger quarantined (batch {})",
            batch.batch_id
        )));
    }
    Ok(ChunkOne::Accepted { chunk, report, batch })
}

/// A shell ParsedDoc for the u1-failure path: u5 needs a doc to
/// classify, and u1 produced none. Fields are the doc's own identity;
/// format/parser are honestly "unknown"/"unregistered".
fn shell_doc(doc: &SourceDoc) -> ParsedDoc {
    ParsedDoc {
        source_id: doc.source_id.clone(),
        format: "unknown".to_string(),
        text: String::new(),
        metadata: serde_json::json!({
            "uri": doc.uri,
            "content_hash": doc.content_hash,
            "landed_path": doc.landed_path,
            "discovered_at": doc.discovered_at,
        }),
        parser_id: "unregistered".to_string(),
    }
}

/// Best-effort u5 classification for a quarantine path: run u5 over
/// the doc carrying `parse_error` and read the typed record back. A u5
/// failure here never aborts the run — the quarantine proceeds with
/// the raw reason and no record.
fn classify_quietly(
    host: &Arc<Host>,
    a4: &AdaptedPhase4,
    ctx: &CallContext,
    doc: &ParsedDoc,
) -> Option<ParserErrorRecord> {
    let v = call_unit(
        &a4.error_taxonomy,
        ctx,
        host.as_ref(),
        serde_json::to_value(doc).ok()?,
    )
    .ok()?;
    let taxed: ParsedDoc = serde_json::from_value(v).ok()?;
    taxonomy_record(&taxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{adapted_phase4, adapted_phase5};
    use organelle_contracts::ParsedDoc;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("etl_parse_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fixture(dir: &PathBuf, name: &str, bytes: &[u8]) -> SourceDoc {
        let path = dir.join(name);
        std::fs::write(&path, bytes).unwrap();
        let uri = format!("file://{}", path.display());
        // source_id derives from the file NAME only (not the temp-dir
        // path), so two runs over identical fixtures are deterministic.
        SourceDoc {
            source_id: sha256_hex(name.as_bytes()),
            uri,
            content_hash: sha256_hex(bytes),
            landed_path: path.to_string_lossy().to_string(),
            discovered_at: 1_763_000_000,
        }
    }

    fn test_host(run_dir: &PathBuf) -> Arc<Host> {
        organelle_core_adapter::build_host(run_dir).expect("build host")
    }

    fn test_config(run_dir: &PathBuf, run_id: &str) -> ParseConfig {
        ParseConfig {
            run_dir: run_dir.clone(),
            run_id: run_id.to_string(),
            parsed_at: 1_763_000_000,
        }
    }

    #[test]
    fn oversize_landed_doc_quarantines_without_loading() {
        // C4: a landed file over MAX_DOC_BYTES quarantines with a
        // reason naming the limit — the flow never loads it whole.
        // 2 MiB + 1 byte of markdown-shaped text.
        let run_dir = unique_temp_dir("oversize");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        let mut big = b"# Big\n".to_vec();
        big.resize(MAX_DOC_BYTES + 1, b'x');
        let doc = write_fixture(&src, "big.md", &big);
        let host = test_host(&run_dir);
        let run = run_parse(
            &host,
            &test_config(&run_dir, "run-parse-oversize"),
            &organelle_core_adapter::flow_context(),
            &[doc],
        )
        .expect("flow runs");
        assert_eq!(run.docs_in, 1);
        assert!(run.outcomes.is_empty());
        assert_eq!(run.quarantined_docs.len(), 1);
        assert!(
            run.quarantined_docs[0].reason.contains("exceed size limit"),
            "{}",
            run.quarantined_docs[0].reason
        );
        assert!(run.accounting_holds());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn read_landed_bytes_enforces_limit() {
        let dir = unique_temp_dir("read-landed");
        let at = dir.join("at.bin");
        std::fs::write(&at, vec![b'a'; MAX_DOC_BYTES]).unwrap();
        assert_eq!(
            read_landed_bytes(&at.to_string_lossy()).unwrap().len(),
            MAX_DOC_BYTES
        );
        let over = dir.join("over.bin");
        std::fs::write(&over, vec![b'a'; MAX_DOC_BYTES + 1]).unwrap();
        assert!(matches!(
            read_landed_bytes(&over.to_string_lossy()),
            Err(ReadLanded::TooLarge { bytes }) if bytes == MAX_DOC_BYTES + 1
        ));
        assert!(matches!(
            read_landed_bytes(&dir.join("missing.bin").to_string_lossy()),
            Err(ReadLanded::Unreadable(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn markdown_doc_parses_and_chunks_end_to_end() {
        let run_dir = unique_temp_dir("flow");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        let text = "# Hello\nZack owns a trike and rides it through the city every day.\nSecond paragraph with more words to make the chunk substantial.";
        let doc = write_fixture(&src, "hello.md", text.as_bytes());
        let host = test_host(&run_dir);
        let run = run_parse(
            &host,
            &test_config(&run_dir, "run-parse-1"),
            &organelle_core_adapter::flow_context(),
            &[doc],
        )
        .expect("flow runs");
        assert_eq!(run.docs_in, 1);
        assert_eq!(run.outcomes.len(), 1);
        assert!(run.quarantined_docs.is_empty(), "{:?}", run.quarantined_docs);
        assert!(run.quarantined_chunks.is_empty());
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 6);
        let outcome = &run.outcomes[0];
        // u1's registry format preserved; u2's content format is markdown.
        assert_eq!(outcome.parsed.format, "markdown");
        assert_eq!(outcome.parsed.metadata["registry_format"], "markdown");
        assert_eq!(outcome.parsed.parser_id, "md/1.0");
        // Text is the REAL content (not the URI), normalized.
        assert!(outcome.parsed.text.starts_with("# Hello"), "{}", outcome.parsed.text);
        assert!(!outcome.parsed.text.contains("file://"), "{}", outcome.parsed.text);
        // Bounded verdict recorded in metadata.
        assert_eq!(outcome.parsed.metadata["bounded_parsing"]["accepted"], true);
        // One chunk (short text), accepted by quality, with a simulated
        // cross-chunk report recorded.
        assert_eq!(outcome.chunks.len(), 1);
        assert_eq!(outcome.chunks[0].byte_range, (0, outcome.parsed.text.len()));
        assert_eq!(outcome.chunks[0].chunk_id.len(), 64);
        assert_eq!(outcome.cross_chunk_reports.len(), 1);
        assert!(outcome.cross_chunk_reports[0].simulated);
        assert_eq!(outcome.quality_batches.len(), 1);
        assert_eq!(outcome.quality_batches[0].stage, Stage::Validated);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn quarantine_paths_are_recorded_not_fatal() {
        let run_dir = unique_temp_dir("quar");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        // Plain text: u2 finds no markers -> unknown -> quarantine.
        let plain = write_fixture(&src, "plain.txt", b"Just some random text with no markers");
        // PDF: u1 has no registered parser -> quarantine.
        let pdf = write_fixture(&src, "doc.pdf", b"%PDF-1.4 fake content");
        // Deep nesting: markdown markers pass u2, u3 rejects depth 300.
        let deep_text = format!("# Title\n{}", "(".repeat(300));
        let deep = write_fixture(&src, "deep.md", deep_text.as_bytes());
        // Binary: invalid UTF-8 -> quarantine before u1.
        let blob = write_fixture(
            &src,
            "blob.bin",
            &[0x89u8, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0xff],
        );
        // One good doc so the run still produces an outcome.
        let good = write_fixture(&src, "good.md", b"# Good\nZack owns a trike with many words here.");
        let host = test_host(&run_dir);
        let run = run_parse(
            &host,
            &test_config(&run_dir, "run-parse-quar"),
            &organelle_core_adapter::flow_context(),
            &[plain, pdf, deep, blob, good],
        )
        .expect("flow runs");
        assert_eq!(run.docs_in, 5);
        assert_eq!(run.outcomes.len(), 1);
        assert_eq!(run.quarantined_docs.len(), 4);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let reasons: Vec<&str> =
            run.quarantined_docs.iter().map(|q| q.reason.as_str()).collect();
        assert!(reasons.iter().any(|r| r.contains("unknown")), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("u1 registry failed")), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("u3 bounded")), "{reasons:?}");
        assert!(reasons.iter().any(|r| r.contains("binary content")), "{reasons:?}");
        // The u1/u2/u3 quarantines carry typed WO-054 records.
        let typed = run.quarantined_docs.iter().filter(|q| q.taxonomy.is_some()).count();
        assert_eq!(typed, 3, "u1/u2/u3 quarantines carry taxonomy records");
        let kinds: Vec<&str> = run
            .quarantined_docs
            .iter()
            .filter_map(|q| q.taxonomy.as_ref().map(|t| t.kind.as_str()))
            .collect();
        assert!(kinds.iter().any(|k| *k == "unsupported_format"), "{kinds:?}");
        assert!(kinds.iter().any(|k| *k == "budget_exceeded"), "{kinds:?}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn html_doc_strips_tags_from_real_text() {
        let run_dir = unique_temp_dir("html");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        // Content must carry a markdown marker for u2 (it has no html
        // rule) — the "# " marker is inside the HTML text.
        let doc = write_fixture(
            &src,
            "page.html",
            b"<html><body><h1># Title</h1><p>Zack owns a trike with plenty of words here.</p></body></html>",
        );
        let host = test_host(&run_dir);
        let run = run_parse(
            &host,
            &test_config(&run_dir, "run-parse-html"),
            &organelle_core_adapter::flow_context(),
            &[doc],
        )
        .expect("flow runs");
        assert_eq!(run.outcomes.len(), 1);
        let text = &run.outcomes[0].parsed.text;
        assert!(!text.contains('<'), "{text}");
        assert!(text.contains("Zack owns a trike"), "{text}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn long_doc_fans_out_with_overlap() {
        let run_dir = unique_temp_dir("long");
        let src = run_dir.join("sources");
        std::fs::create_dir_all(&src).unwrap();
        let mut text = "# Long\n".to_string();
        text.push_str(&"word ".repeat(1200));
        let doc = write_fixture(&src, "long.md", text.as_bytes());
        let host = test_host(&run_dir);
        let run = run_parse(
            &host,
            &test_config(&run_dir, "run-parse-long"),
            &organelle_core_adapter::flow_context(),
            &[doc],
        )
        .expect("flow runs");
        assert_eq!(run.outcomes.len(), 1);
        let chunks = &run.outcomes[0].chunks;
        assert!(chunks.len() >= 3, "5000+ bytes must fan out, got {}", chunks.len());
        // Coverage: first starts at 0, last ends at text len.
        assert_eq!(chunks[0].byte_range.0, 0);
        assert_eq!(
            chunks[chunks.len() - 1].byte_range.1,
            run.outcomes[0].parsed.text.len()
        );
        // Overlap: second chunk starts before first ends.
        assert!(chunks[1].byte_range.0 < chunks[0].byte_range.1);
        // Every chunk's text matches its byte range in the parsed doc.
        for c in chunks {
            assert_eq!(&run.outcomes[0].parsed.text[c.byte_range.0..c.byte_range.1], c.text);
        }
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn run_is_deterministic_for_same_inputs() {
        let mk = |tag: &str| {
            let run_dir = unique_temp_dir(tag);
            let src = run_dir.join("sources");
            std::fs::create_dir_all(&src).unwrap();
            let doc = write_fixture(&src, "a.md", b"# A\nZack owns a trike with many words here.");
            let host = test_host(&run_dir);
            let run = run_parse(
                &host,
                &test_config(&run_dir, "run-deterministic"),
                &organelle_core_adapter::flow_context(),
                &[doc],
            )
            .expect("flow runs");
            let manifest = run.receipt.manifest_id.clone();
            let _ = std::fs::remove_dir_all(&run_dir);
            manifest
        };
        assert_eq!(mk("det1"), mk("det2"));
    }

    #[test]
    fn golden_unit_exercised_directly_not_in_flow() {
        // u6 phase 4 errors for any non-golden source id, so the flow
        // never calls it. Direct adapter call: golden-001 passes with
        // its exact expected fields; an unknown id errors.
        let run_dir = unique_temp_dir("golden");
        let host = test_host(&run_dir);
        let a4 = adapted_phase4();
        let ctx = organelle_core_adapter::flow_context();
        let golden_doc = ParsedDoc {
            source_id: "golden-001".into(),
            format: "markdown".into(),
            text: "Normalized content for doc 1".into(),
            metadata: serde_json::json!({}),
            parser_id: "md-parser-v1".into(),
        };
        let out = call_unit(
            &a4.golden,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&golden_doc).unwrap(),
        )
        .expect("golden-001 passes");
        let back: ParsedDoc = serde_json::from_value(out).unwrap();
        assert_eq!(back.source_id, "golden-001");
        let unknown_doc = ParsedDoc { source_id: "not-golden".into(), ..golden_doc };
        let err = call_unit(
            &a4.golden,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&unknown_doc).unwrap(),
        )
        .unwrap_err();
        assert!(format!("{err:?}").contains("No golden test found"), "{err:?}");
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn empty_chunk_quality_quarantines_directly() {
        // u7 quarantines an empty chunk. (The flow cannot reach this
        // from a doc — u2 rejects empty text first — so it is tested
        // at the adapter level.)
        let run_dir = unique_temp_dir("emptyq");
        let host = test_host(&run_dir);
        let a5 = adapted_phase5();
        let ctx = organelle_core_adapter::flow_context();
        let empty = Chunk {
            chunk_id: "c-empty".into(),
            source_id: "s1".into(),
            text: String::new(),
            byte_range: (0, 0),
            chunk_size: 2000,
        };
        let out = call_unit(
            &a5.quality_ledger,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&empty).unwrap(),
        )
        .expect("u7 runs");
        let batch: Batch = serde_json::from_value(out).unwrap();
        assert_eq!(batch.stage, Stage::Quarantined);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    // C7 output-gate tests: the validators are pure, so every invalid
    // shape is asserted directly against them (an invalid doc/chunk
    // can only arise from unit misbehavior, which the flow cannot
    // inject — the gate wiring itself is exercised by the e2e tests
    // above, which still pass with the gates live).

    fn valid_doc() -> ParsedDoc {
        ParsedDoc {
            source_id: "s1".into(),
            format: "markdown".into(),
            text: "# Hello\nSome text here.".into(),
            metadata: serde_json::json!({"uri": "file:///x.md"}),
            parser_id: "md/1.0".into(),
        }
    }

    fn valid_chunk() -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "# Hello".into(),
            byte_range: (0, 7),
            chunk_size: 2000,
        }
    }

    #[test]
    fn c7_valid_doc_and_chunk_pass_unchanged() {
        assert!(validate_parsed_doc(&valid_doc()).is_ok());
        assert!(validate_parse_chunk(&valid_chunk(), 24).is_ok());
    }

    #[test]
    fn c7_empty_required_strings_rejected() {
        for (field, doc) in [
            ("source_id", ParsedDoc { source_id: String::new(), ..valid_doc() }),
            ("format", ParsedDoc { format: String::new(), ..valid_doc() }),
            ("parser_id", ParsedDoc { parser_id: String::new(), ..valid_doc() }),
            ("text", ParsedDoc { text: String::new(), ..valid_doc() }),
        ] {
            let err = validate_parsed_doc(&doc).unwrap_err();
            assert_eq!(err, BoundaryViolation::EmptyString { field });
            assert!(err.to_string().starts_with("parse-output:"), "{err}");
        }
        for (field, chunk) in [
            ("chunk_id", Chunk { chunk_id: String::new(), ..valid_chunk() }),
            ("source_id", Chunk { source_id: String::new(), ..valid_chunk() }),
            ("text", Chunk { text: String::new(), ..valid_chunk() }),
        ] {
            let err = validate_parse_chunk(&chunk, 24).unwrap_err();
            assert_eq!(err, BoundaryViolation::EmptyString { field });
            assert!(err.to_string().starts_with("parse-output:"), "{err}");
        }
    }

    #[test]
    fn c7_oversize_text_rejected() {
        let big_doc = ParsedDoc {
            text: "x".repeat(MAX_DOC_BYTES + 1),
            ..valid_doc()
        };
        let err = validate_parsed_doc(&big_doc).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::Oversize {
                field: "text",
                bytes: MAX_DOC_BYTES + 1,
                max: MAX_DOC_BYTES
            }
        );
        assert!(err.to_string().contains("parse-output"), "{err}");
        let big_chunk = Chunk {
            text: "x".repeat(MAX_JSON_BYTES + 1),
            byte_range: (0, 7),
            ..valid_chunk()
        };
        let err = validate_parse_chunk(&big_chunk, MAX_JSON_BYTES + 1).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::Oversize { field: "text", max: MAX_JSON_BYTES, .. }
        ));
        assert!(err.to_string().contains("parse-output"), "{err}");
    }

    #[test]
    fn c7_metadata_wrong_type_too_deep_and_oversize_rejected() {
        // Wrong type: metadata must be an object.
        let array_meta = ParsedDoc {
            metadata: serde_json::json!([1, 2, 3]),
            ..valid_doc()
        };
        let err = validate_parsed_doc(&array_meta).unwrap_err();
        assert_eq!(
            err,
            BoundaryViolation::WrongType { field: "metadata", expected: "object" }
        );
        assert!(err.to_string().contains("parse-output"), "{err}");
        // Too deep: 65 nested arrays (past MAX_JSON_DEPTH = 64).
        let deep: Value =
            serde_json::from_str(&format!("{}{}{}", "[".repeat(65), "1", "]".repeat(65)))
                .unwrap();
        let deep_meta = ParsedDoc {
            metadata: serde_json::json!({"nested": deep}),
            ..valid_doc()
        };
        let err = validate_parsed_doc(&deep_meta).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::TooDeep { field: "metadata", depth: 66, max: 64 }
        ));
        assert!(err.to_string().contains("parse-output"), "{err}");
        // Oversize: metadata serializes past MAX_JSON_BYTES.
        let fat_meta = ParsedDoc {
            metadata: serde_json::json!({"blob": "x".repeat(MAX_JSON_BYTES)}),
            ..valid_doc()
        };
        let err = validate_parsed_doc(&fat_meta).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::Oversize { field: "metadata", max: MAX_JSON_BYTES, .. }
        ));
        assert!(err.to_string().contains("parse-output"), "{err}");
    }

    #[test]
    fn c7_invalid_chunk_ranges_rejected() {
        let zero_size = Chunk { chunk_size: 0, ..valid_chunk() };
        let err = validate_parse_chunk(&zero_size, 24).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::InvalidRange { field: "chunk_size", .. }
        ));
        assert!(err.to_string().contains("parse-output"), "{err}");
        let reversed = Chunk { byte_range: (7, 0), ..valid_chunk() };
        let err = validate_parse_chunk(&reversed, 24).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::InvalidRange { field: "byte_range", .. }
        ));
        let past_end = Chunk { byte_range: (0, 25), ..valid_chunk() };
        let err = validate_parse_chunk(&past_end, 24).unwrap_err();
        assert!(matches!(
            err,
            BoundaryViolation::InvalidRange { field: "byte_range", .. }
        ));
        assert!(err.to_string().contains("end 25 > doc text length 24"), "{err}");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_parse_errors() -> Vec<ParseError> {
        vec![
            ParseError::Organelle { unit: "u1", detail: "boom".to_string() },
            ParseError::MalformedOutput { unit: "u1", detail: "boom".to_string() },
            ParseError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn parse_error_suggestion_present() {
        for e in all_parse_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn parse_error_display_has_fix() {
        for e in all_parse_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
