//! WO-159 EndToEndAcceptanceTest — REBUILD (Phase C).
//!
//! The stub verified nothing. The rebuild runs a real pipeline over
//! real input documents and verifies the real output:
//!
//! 1. chunking — 2000-char windows, 200 overlap (D8), byte offsets exact;
//! 2. deterministic rules-first mention extraction — maximal runs of
//!    capitalized words (a lone sentence-initial capitalized word is
//!    not a mention);
//! 3. entity normalization — via a real host call to the WO-080
//!    organelle (`en.normalize`), not a local copy;
//! 4. cross-chunk resolution — via a real host call to the WO-064
//!    organelle (`cx.resolve`);
//! 5. triple building — (entity, `mentioned_in`, chunk), state
//!    Claimed (rules extraction claims, never proves), every triple
//!    anchored to a mention span;
//! 6. persistence — chunks, entities, triples, and the batch written
//!    to the state DB in one transaction (host-approved path);
//! 7. verification — fresh read from the DB: chunk coverage per
//!    document (no gaps), every triple's chunk present, row counts
//!    reconciled against the computed counts.
//!
//! `accepted` is true only when every verification passes.

use crate::common::{
    as_object, build_manifest, failed, sha256_json, write_op, CAP_ETL_WRITE,
};
use crate::store::{
    persist_acceptance, record_batch, state_db_path, verify_acceptance_counts, ChunkRow,
    EntityRow, TripleRow,
};
use crate::wo080::normalize_surface;
use organelle_contracts::{
    try_stable_id, Batch, Chunk, Entity, EntityMention, EvidenceAnchor, Extraction, Stage, State,
    Triple,
};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

pub const CODON: &str = "ee";
pub const NAME: &str = "end-to-end-acceptance-test";
pub const CHUNK_SIZE: usize = 2000;
pub const CHUNK_OVERLAP: usize = 200;

/// One chunk window: char range + byte range.
fn chunk_windows(text: &str) -> Vec<(usize, usize, usize, usize)> {
    // (char_start, char_end, byte_start, byte_end)
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    if n == 0 {
        return vec![];
    }
    let byte_at = |ci: usize| -> usize {
        if ci >= n {
            text.len()
        } else {
            chars[ci].0
        }
    };
    let mut out = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + CHUNK_SIZE).min(n);
        out.push((start, end, byte_at(start), byte_at(end)));
        if end >= n {
            break;
        }
        start = end - CHUNK_OVERLAP;
    }
    out
}

fn chunk_document(source_id: &str, text: &str) -> Result<Vec<Chunk>, OrganelleError> {
    let mut out = Vec::new();
    for (i, (cs, ce, bs, be)) in chunk_windows(text).into_iter().enumerate() {
        let chunk_text: String = text.chars().skip(cs).take(ce - cs).collect();
        let chunk_id = try_stable_id(&serde_json::json!({
            "source_id": source_id, "ordinal": i,
            "text": chunk_text, "byte_range": [bs, be],
        }))
        .map_err(|e| failed(format!("ee.run: stable_id: {e}")))?;
        out.push(Chunk {
            chunk_id,
            source_id: source_id.to_string(),
            text: chunk_text,
            byte_range: (bs, be),
            chunk_size: CHUNK_SIZE,
        });
    }
    Ok(out)
}

/// Words (alphanumeric runs) with byte spans.
fn words_with_spans(text: &str) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            out.push((text[s..i].to_string(), s, i));
        }
    }
    if let Some(s) = start {
        out.push((text[s..].to_string(), s, text.len()));
    }
    out
}

fn is_capitalized_word(w: &str) -> bool {
    w.chars().count() >= 2 && w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
}

/// Is the byte position sentence-initial (start of text, or the last
/// non-whitespace char before it is a sentence terminator)?
fn is_sentence_initial(text: &str, byte_pos: usize) -> bool {
    let before = &text[..byte_pos];
    match before.chars().rev().find(|c| !c.is_whitespace()) {
        None => true,
        Some(c) => matches!(c, '.' | '!' | '?' | '…'),
    }
}

/// Maximal runs of capitalized words separated by spaces/tabs only.
/// A single-word run at a sentence-initial position is skipped (it
/// is capitalization by position, not a name).
fn extract_mentions(chunk: &Chunk) -> Vec<EntityMention> {
    let words = words_with_spans(&chunk.text);
    let mut mentions = Vec::new();
    let mut i = 0;
    while i < words.len() {
        if !is_capitalized_word(&words[i].0) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j + 1 < words.len() {
            let gap = &chunk.text[words[j].2..words[j + 1].1];
            if !is_capitalized_word(&words[j + 1].0)
                || gap.is_empty()
                || !gap.chars().all(|c| c == ' ' || c == '\t')
            {
                break;
            }
            j += 1;
        }
        // Run is words[i..=j].
        if !(j == i && is_sentence_initial(&chunk.text, words[i].1)) {
            let text = words[i..=j]
                .iter()
                .map(|w| w.0.clone())
                .collect::<Vec<_>>()
                .join(" ");
            mentions.push(EntityMention {
                text,
                span: (words[i].1, words[j].2),
                entity_id: None,
            });
        }
        i = j + 1;
    }
    mentions
}

fn run(
    ctx: &CallContext,
    host: &dyn HostRef,
    store_dir: &PathBuf,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"run\"",
            ctx.caller
        )));
    }
    let obj = as_object(input, "ee.run")?;
    let run_id = obj.get("run_id").and_then(|v| v.as_str()).ok_or_else(|| {
        failed("ee.run: missing or non-string field \"run_id\"")
    })?;
    if run_id.trim().is_empty() {
        return Err(failed("ee.run: run_id must not be empty"));
    }
    let docs = obj.get("documents").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("ee.run: missing or non-array field \"documents\"")
    })?;
    if docs.is_empty() {
        return Err(failed("ee.run: need at least one document"));
    }
    let mut doc_texts: Vec<(String, String)> = Vec::new();
    for (i, d) in docs.iter().enumerate() {
        let o = d.as_object().ok_or_else(|| {
            failed(format!("ee.run: documents[{i}] is not an object"))
        })?;
        let source_id = o.get("source_id").and_then(|v| v.as_str()).ok_or_else(|| {
            failed(format!("ee.run: documents[{i}] missing string source_id"))
        })?;
        let text = o.get("text").and_then(|v| v.as_str()).ok_or_else(|| {
            failed(format!("ee.run: documents[{i}] missing string text"))
        })?;
        doc_texts.push((source_id.to_string(), text.to_string()));
    }

    // Stages 1-2: chunk + extract.
    let mut all_chunks: Vec<Chunk> = Vec::new();
    let mut chunk_mentions: Vec<(Chunk, Vec<EntityMention>)> = Vec::new();
    for (source_id, text) in &doc_texts {
        for chunk in chunk_document(source_id, text)? {
            let mentions = extract_mentions(&chunk);
            chunk_mentions.push((chunk.clone(), mentions));
            all_chunks.push(chunk);
        }
    }

    // Stage 3: normalize each chunk's extraction via the real WO-080
    // organelle over the host.
    let mut entities: BTreeMap<String, Entity> = BTreeMap::new();
    let mut triples: Vec<Triple> = Vec::new();
    let mut triple_keys: BTreeSet<(String, String, String)> = BTreeSet::new();
    for (chunk, mentions) in &chunk_mentions {
        let extraction = Extraction {
            extraction_id: format!(
                "ext:{}",
                try_stable_id(&chunk.chunk_id)
                    .map_err(|e| failed(format!("ee.run: stable_id: {e}")))?
            ),
            chunk_id: chunk.chunk_id.clone(),
            entities: mentions.clone(),
            triples: vec![],
            extractor_id: "etl-native-rules/1.0".to_string(),
            evidence: mentions
                .iter()
                .map(|m| EvidenceAnchor {
                    source_id: chunk.source_id.clone(),
                    chunk_id: chunk.chunk_id.clone(),
                    span: m.span,
                })
                .collect(),
        };
        let normalized = host
            .call_organelle(
                CODON,
                &ctx.trace_id,
                crate::wo080::CODON,
                "normalize",
                serde_json::json!({"extraction": extraction}),
            )
            .map_err(|e| {
                failed(format!("ee.run: en.normalize via host failed: {e}"))
            })?;
        let ents: Vec<Entity> = serde_json::from_value(
            normalized.get("entities").cloned().unwrap_or(Value::Null),
        )
        .map_err(|e| failed(format!("ee.run: en.normalize returned bad entities: {e}")))?;
        for ent in ents {
            // Anchor: first mention in this chunk matching the entity.
            let mut anchor: Option<EvidenceAnchor> = None;
            for m in mentions {
                let key = normalize_surface(&m.text).map(|s| s.to_lowercase());
                let ent_keys: Vec<String> = std::iter::once(&ent.canonical_name)
                    .chain(ent.aliases.iter())
                    .map(|s| s.to_lowercase())
                    .collect();
                if let Some(k) = key {
                    if ent_keys.contains(&k) {
                        anchor = Some(EvidenceAnchor {
                            source_id: chunk.source_id.clone(),
                            chunk_id: chunk.chunk_id.clone(),
                            span: m.span,
                        });
                        break;
                    }
                }
            }
            let anchor = match anchor {
                Some(a) => a,
                None => continue, // No mention in this chunk -> no triple here.
            };
            let key = (
                ent.canonical_name.clone(),
                "mentioned_in".to_string(),
                chunk.chunk_id.clone(),
            );
            if triple_keys.insert(key) {
                triples.push(Triple {
                    subject: ent.canonical_name.clone(),
                    verb: "mentioned_in".to_string(),
                    object: chunk.chunk_id.clone(),
                    state: State::Claimed,
                    valid_from: 0,
                    valid_to: i64::MAX,
                    provenance: vec![anchor],
                });
            }
            entities.insert(ent.entity_id.clone(), ent);
        }
    }

    // Stage 4: cross-chunk resolution via the real WO-064 organelle.
    let resolved = host
        .call_organelle(
            CODON,
            &ctx.trace_id,
            crate::wo064::CODON,
            "resolve",
            serde_json::json!({"chunks": all_chunks}),
        )
        .map_err(|e| failed(format!("ee.run: cx.resolve via host failed: {e}")))?;
    let boundary_count = resolved["boundary_count"].as_u64().unwrap_or(0);

    // Stage 6: persist in one transaction (host-approved path).
    // Least privilege (D7): the unit extracts plain row data from
    // its computed chunks/entities/triples and hands it to one
    // narrow store call — it never holds a DB handle. The
    // aliases serialization, state formatting, and provenance-anchor
    // extraction below are the unit's domain logic, unchanged.
    let approved =
        host.approve_write_path(state_db_path(store_dir).to_str().unwrap_or_default())?;
    let chunk_rows: Vec<ChunkRow> = all_chunks
        .iter()
        .map(|c| ChunkRow {
            chunk_id: &c.chunk_id,
            source_id: &c.source_id,
            text: &c.text,
            start_off: c.byte_range.0 as i64,
            end_off: c.byte_range.1 as i64,
        })
        .collect();
    let mut entity_data: Vec<(&Entity, String)> = Vec::with_capacity(entities.len());
    for e in entities.values() {
        let aliases_json = serde_json::to_string(&e.aliases)
            .map_err(|e| failed(format!("ee.run: serialize aliases: {e}")))?;
        entity_data.push((e, aliases_json));
    }
    let entity_rows: Vec<EntityRow> = entity_data
        .iter()
        .map(|(e, aliases_json)| EntityRow {
            entity_id: &e.entity_id,
            canonical_name: &e.canonical_name,
            aliases_json,
        })
        .collect();
    let triple_states: Vec<String> = triples
        .iter()
        .map(|t| format!("{:?}", t.state).to_lowercase())
        .collect();
    let triple_rows: Vec<TripleRow> = triples
        .iter()
        .zip(triple_states.iter())
        .map(|(t, state)| TripleRow {
            subject: &t.subject,
            verb: &t.verb,
            object: &t.object,
            state,
            valid_from: t.valid_from,
            valid_to: t.valid_to,
            chunk_id: &t.provenance[0].chunk_id,
        })
        .collect();
    persist_acceptance(&approved, &chunk_rows, &entity_rows, &triple_rows)
        .map_err(|e| failed(format!("ee.run: {e}")))?;

    // Stage 7: verify from a FRESH read of the store (a separate
    // read-only open inside the store call, as before D7).
    let counts = verify_acceptance_counts(&state_db_path(store_dir))
        .map_err(|e| failed(format!("ee.run: reopen for verification: {e}")))?;
    let db_chunks = counts.chunks;
    let db_entities = counts.entities;
    let db_triples = counts.triples;
    let counts_ok = db_chunks as usize == all_chunks.len()
        && db_entities as usize == entities.len()
        && db_triples as usize == triples.len();
    // Every triple's chunk exists in the chunks table.
    let orphan_triples = counts.orphan_triples;
    let anchors_ok = orphan_triples == 0 && triples.iter().all(|t| !t.provenance.is_empty());
    // Coverage: per document, chunk byte ranges cover [0, len) with no gaps.
    let mut coverage_ok = true;
    for (source_id, text) in &doc_texts {
        let mut ranges: Vec<(usize, usize)> = all_chunks
            .iter()
            .filter(|c| &c.source_id == source_id)
            .map(|c| c.byte_range)
            .collect();
        ranges.sort();
        let len = text.len();
        if ranges.is_empty() {
            if len != 0 {
                coverage_ok = false;
            }
            continue;
        }
        if ranges[0].0 != 0 {
            coverage_ok = false;
        }
        let mut max_end = 0usize;
        for (s, e) in &ranges {
            if *s > max_end {
                coverage_ok = false; // Gap.
            }
            max_end = max_end.max(*e);
        }
        if max_end != len {
            coverage_ok = false;
        }
    }
    let accepted = counts_ok && anchors_ok && coverage_ok;
    let report = serde_json::json!({
        "run_id": run_id,
        "documents": doc_texts.len(),
        "chunks": all_chunks.len(),
        "entities": entities.len(),
        "triples": triples.len(),
        "boundary_count": boundary_count,
        "db_chunks": db_chunks,
        "db_entities": db_entities,
        "db_triples": db_triples,
        "counts_ok": counts_ok,
        "anchors_ok": anchors_ok,
        "coverage_ok": coverage_ok,
        "accepted": accepted,
    });
    // Record the batch row (a second approved write, same run).
    let batch = Batch {
        batch_id: format!("e2e-{}", sha256_json(&serde_json::json!({"run_id": run_id, "documents": doc_texts.len(), "report": report}))),
        stage: if accepted { Stage::Validated } else { Stage::Quarantined },
        manifest_hash: sha256_json(&report),
        receipt_chain_head: "root".to_string(),
    };
    // (Error text: the insert failure reads "ee.run: insert batch:
    // ..." exactly as before; the reopen failure loses the "reopen
    // for batch" qualifier — the open and the insert now share one
    // narrow call, so one prefix covers both.)
    record_batch(
        &approved,
        &batch.batch_id,
        &format!("{:?}", batch.stage).to_lowercase(),
        &batch.manifest_hash,
        &batch.receipt_chain_head,
    )
    .map_err(|e| failed(format!("ee.run: {e}")))?;
    Ok(serde_json::json!({ "batch": batch, "report": report }))
}

impl Organelle for EndToEndAcceptanceTest {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        ctx: &CallContext,
        host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "run" => run(ctx, host, &self.store_dir, &input),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

pub struct EndToEndAcceptanceTest {
    store_dir: PathBuf,
}

impl EndToEndAcceptanceTest {
    pub fn new(store_dir: PathBuf) -> Self {
        EndToEndAcceptanceTest { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-159: real end-to-end pipeline run (chunk, extract, normalize, resolve, persist, verify).",
            &[write_op(
                "run",
                "Run the real pipeline over input documents and verify the stored output.",
            )],
            vec![],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use crate::store::open_state_db_readonly;
    use std::sync::Arc;

    fn doc(source: &str, text: &str) -> Value {
        serde_json::json!({"source_id": source, "text": text})
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&EndToEndAcceptanceTest::manifest());
    }

    #[test]
    fn real_pipeline_run_accepts_and_persists() {
        let (host, dir) = test_host("wo159");
        crate::register_all(&host, &dir).unwrap();
        let long_text = format!(
            "Zack Cameron rides a tricycle through Vancouver. {}",
            "The city is full of bicycles and tricycles. ".repeat(120)
        );
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "run",
                serde_json::json!({
                    "run_id": "run-1",
                    "documents": [
                        doc("s1", "Zack Cameron rides a tricycle through Vancouver. Alice Smith watches from Harbour Green Park."),
                        doc("s2", &long_text),
                    ],
                }),
            )
            .expect("run")
            .output;
        assert_eq!(out["report"]["accepted"], true);
        assert_eq!(out["report"]["documents"], 2);
        assert!(out["report"]["chunks"].as_u64().unwrap() >= 3, "long doc must chunk: {}", out["report"]);
        assert!(out["report"]["entities"].as_u64().unwrap() >= 2);
        assert!(out["report"]["triples"].as_u64().unwrap() >= 2);
        assert_eq!(out["report"]["counts_ok"], true);
        assert_eq!(out["report"]["anchors_ok"], true);
        assert_eq!(out["report"]["coverage_ok"], true);
        assert_eq!(out["batch"]["stage"], "validated");
        // The rows are really in the DB.
        let conn = open_state_db_readonly(&state_db_path(&dir)).unwrap();
        let n: i64 = conn.query_row("SELECT COUNT(*) FROM chunks", [], |r| r.get(0)).unwrap();
        assert_eq!(n as u64, out["report"]["chunks"].as_u64().unwrap());
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn run_fails_without_its_host_composition_partners() {
        // Only ee is registered: the host calls to en/cx must fail,
        // proving the pipeline genuinely composes over the host.
        let (host, dir) = test_host("wo159alone");
        host.register(Arc::new(EndToEndAcceptanceTest::new(dir.clone())))
            .unwrap();
        let err = host.call(
            &flow_ctx(),
            CODON,
            "run",
            serde_json::json!({"run_id": "r", "documents": [doc("s1", "Zack Cameron rides. ")]}),
        );
        assert!(err.is_err(), "run without en/cx registered must fail, not fake it");
        cleanup(&dir);
    }

    #[test]
    fn run_denied_without_capability() {
        let (host, dir) = test_host("wo159deny");
        crate::register_all(&host, &dir).unwrap();
        let denied = host.call(
            &read_ctx(),
            CODON,
            "run",
            serde_json::json!({"run_id": "r", "documents": [doc("s1", "text")]}),
        );
        assert!(denied.is_err(), "run without etl.write must deny");
        cleanup(&dir);
    }

    #[test]
    fn empty_documents_rejected() {
        let (host, dir) = test_host("wo159empty");
        crate::register_all(&host, &dir).unwrap();
        let err = host.call(
            &flow_ctx(),
            CODON,
            "run",
            serde_json::json!({"run_id": "r", "documents": []}),
        );
        assert!(err.is_err());
        cleanup(&dir);
    }
}
