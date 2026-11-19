//! The extract flow: extraction (phase 6) → entity resolution
//! (phase 7) → bitemporal graph (phase 8), with a sealed run receipt.
//!
//! Per chunk (phase 6): `u1 contract → u2 versioning → u3 deterministic
//! (passthrough) → u4 anchoring → u5 confidence → u6 contradiction →
//! sort mapper → u7 reconciliation → u8 coverage`.
//!
//! Per extraction (phase 7): `u1 normalization` fans out to entities;
//! per entity `u2 blocking → u3 scoring → u4 thresholds`; survivors
//! group by canonical key and merge via `u5 canonical`; per canonical
//! entity `u6 merges → u8 quality`. `u7 split` runs only for entity
//! ids listed in `ExtractConfig.split_entity_ids` (repair op).
//!
//! Per triple (phase 8): extraction triples plus one `is_a` triple per
//! canonical entity (u1 bitemporal), then `u2 supersession → u3
//! authority → u4 provenance → u5 verification → u6 consistency`.
//!
//! Accounting identities (stage level):
//! * `chunks_in == extractions` (1:1 — u1 always returns one
//!   Extraction per chunk, even with zero triples).
//! * `triples_in == triples_out + quarantined_triples`, where
//!   `triples_in` is extraction triples + is_a triples.
//! A hard error (unit contract violation, host failure) aborts the RUN
//! with an Err — no partial run is ever returned as success.
//!
//! Quarantine paths (all terminal for the record, D5):
//! * u4 phase 7 rejects alias-less entities (score 0.6 < 0.70 review
//!   threshold). Phase-6 mentions are single words, so flow-derived
//!   entities have no aliases and ALL reject here — a measured
//!   composition fact (see `mappers` divergence 4), recorded not
//!   fixed. Entities with aliases pass; that path is tested directly.
//! * Extraction triples whose provenance does not verify (WO-094
//!   mirror) are quarantined. Derived `is_a` triples carry no anchors
//!   by construction and are KEPT as `DerivedNoAnchors` (the check is
//!   inapplicable, not failed) — counted separately in the run.
//! * u6 phase 8 `Quarantined` batches (empty subject/verb/object)
//!   exclude the triple.
//!
//! No CWD requirement: every phase-6/7/8 unit is pure (verified by
//! grep — INTEGRATION-NOTE.md §5), so the flow never changes the
//! process working directory and needs no `CwdGuard`.

use crate::adapters::{
    adapted_phase6, adapted_phase7, adapted_phase8, call_unit, call_unit_many, AdaptedPhase6,
    AdaptedPhase7, AdaptedPhase8,
};
use crate::mappers::{
    entities_to_canonical_input, extract_authority_report, extract_scoring_report,
    group_entities_by_canonical_key, parse_entity_fanout, sha256_hex,
    sort_triples_deterministically, verify_provenance, AuthorityReport, ProvenanceVerdict,
    ScoringReport,
};
use crate::receipt::{ExtractReceipt, StageReceipt};
use organelle_contracts::{
    try_stable_id, Batch, Chunk, Entity, Extraction, Stage, Triple,
};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run. Per-record faults are quarantines, not
/// errors (see `QuarantineRecord`).
#[derive(Debug, Error)]
pub enum ExtractError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the extract; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("malformed unit output ({unit}): {detail} Fix: re-run the extract; if the unit keeps emitting malformed output, check the unit inputs under the run dir")]
    MalformedOutput { unit: &'static str, detail: String },
    #[error("json error: {0} Fix: fix the malformed JSON in the extract input file, then re-run the extract")]
    Json(String),
}

impl ExtractError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            ExtractError::Organelle { .. } => "re-run the extract; if the unit keeps failing, check the unit inputs under the run dir",
            ExtractError::MalformedOutput { .. } => "re-run the extract; if the unit keeps emitting malformed output, check the unit inputs under the run dir",
            ExtractError::Json(_) => "fix the malformed JSON in the extract input file, then re-run the extract",
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> ExtractError {
    ExtractError::Organelle { unit, detail: format!("{e:?}") }
}

/// Configuration for one extract run. All paths absolute; the run
/// timestamp is caller-supplied (deterministic replay — the flow never
/// reads the wall clock).
#[derive(Debug, Clone)]
pub struct ExtractConfig {
    /// Run directory (host write root; the flow writes nothing here).
    pub run_dir: PathBuf,
    pub run_id: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub extracted_at: i64,
    /// Canonical entity ids to split via u7 phase 7 (repair op).
    /// Empty by default: splitting is on-demand, never automatic.
    pub split_entity_ids: Vec<String>,
}

/// One quarantined entity or triple, with the reason recorded.
/// Quarantine is terminal for this run (D5).
#[derive(Debug, Clone)]
pub struct QuarantineRecord {
    /// Entity id or triple stable id, whichever was quarantined.
    pub subject: String,
    pub reason: String,
}

/// The result of one extract run.
#[derive(Debug)]
pub struct ExtractRun {
    /// One extraction per input chunk (1:1).
    pub extractions: Vec<Extraction>,
    /// Canonical entities after merge (split parts included).
    pub entities: Vec<Entity>,
    /// Graph triples: verified extraction triples + derived is_a
    /// triples, all consistency-validated.
    pub triples: Vec<Triple>,
    /// u3 phase-7 scoring reports (one per entity that reached u3).
    pub scoring_reports: Vec<ScoringReport>,
    /// u3 phase-8 authority reports (one per triple that reached u3).
    pub authority_reports: Vec<AuthorityReport>,
    /// u8 phase-6 coverage batches (one per extraction).
    pub coverage_batches: Vec<Batch>,
    /// u8 phase-7 eval batches (one per canonical entity/part).
    pub eval_batches: Vec<Batch>,
    /// u6 phase-8 consistency batches (one per kept triple).
    pub consistency_batches: Vec<Batch>,
    pub quarantined_entities: Vec<QuarantineRecord>,
    pub quarantined_triples: Vec<QuarantineRecord>,
    /// is_a triples kept as DerivedNoAnchors (no anchors by
    /// construction; the WO-094 check is inapplicable, not failed).
    pub derived_triples: u64,
    pub receipt: ExtractReceipt,
    pub chunks_in: u64,
    pub triples_in: u64,
    pub entities_normalized: u64,
}

impl ExtractRun {
    /// Accounting identities: chunks 1:1 with extractions; triples in
    /// = triples out + quarantined.
    pub fn accounting_holds(&self) -> bool {
        let chunks_ok = self.chunks_in as usize == self.extractions.len();
        let triples_ok = self.triples_in as usize
            == self.triples.len() + self.quarantined_triples.len();
        chunks_ok && triples_ok
    }
}

/// A triple in the graph phase, with its origin tracked explicitly
/// (never sniffed from its fields): extraction triples must verify
/// their provenance; derived is_a triples carry no anchors.
struct GraphTriple {
    triple: Triple,
    derived: bool,
}

/// Run the full extract flow over already-parsed chunks.
pub fn run_extract(
    host: &Arc<Host>,
    config: &ExtractConfig,
    ctx: &CallContext,
    chunks: &[Chunk],
) -> Result<ExtractRun, ExtractError> {
    let a6 = adapted_phase6();
    let a7 = adapted_phase7();
    let a8 = adapted_phase8();

    // Phase 6: extraction.
    let (extractions, coverage_batches) = extract_chunks(host, &a6, ctx, chunks)?;
    let mut graph_triples: Vec<GraphTriple> = Vec::new();
    for e in &extractions {
        for t in &e.triples {
            graph_triples.push(GraphTriple { triple: t.clone(), derived: false });
        }
    }

    // Phase 7: entity resolution.
    let resolution = resolve_entities(host, &a7, ctx, config, &extractions)?;

    // Phase 8: is_a triples for canonical entities, then the graph chain.
    for entity in &resolution.entities {
        let isa_v = call_unit(
            &a8.bitemporal,
            ctx,
            host.as_ref(),
            serde_json::to_value(entity).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u1-bitemporal", e))?;
        let isa: Triple = serde_json::from_value(isa_v).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u1-bitemporal", detail: e.to_string() }
        })?;
        graph_triples.push(GraphTriple { triple: isa, derived: true });
    }
    let triples_in = graph_triples.len() as u64;

    let mut triples = Vec::new();
    let mut authority_reports = Vec::new();
    let mut consistency_batches = Vec::new();
    let mut quarantined_triples = Vec::new();
    let mut derived_triples: u64 = 0;
    for gt in graph_triples {
        match process_one_triple(host, &a8, ctx, gt)? {
            TripleOne::Accepted { triple, authority, batch, derived } => {
                if derived {
                    derived_triples += 1;
                }
                triples.push(triple);
                authority_reports.push(authority);
                consistency_batches.push(batch);
            }
            TripleOne::Quarantined(record) => quarantined_triples.push(record),
        }
    }

    // Receipt hashes are sha256 of the JSON list of ids that passed
    // each stage (real stage data, not invented). Chain links hold by
    // construction.
    let chunk_hash = hash_ids(
        &chunks.iter().map(|c| c.chunk_id.clone()).collect::<Vec<_>>(),
    )?;
    let extraction_hash = hash_ids(
        &extractions.iter().map(|e| e.extraction_id.clone()).collect::<Vec<_>>(),
    )?;
    let entity_hash = hash_ids(
        &resolution.entities.iter().map(|e| e.entity_id.clone()).collect::<Vec<_>>(),
    )?;
    let triple_ids: Vec<String> = triples
        .iter()
        .map(try_stable_id)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| ExtractError::Json(e.to_string()))?;
    let triple_hash = hash_ids(&triple_ids)?;
    let receipts = vec![
        StageReceipt::new("extraction", "genesis", &chunk_hash, 0, chunks.len() as u64),
        StageReceipt::new(
            "entities",
            &chunk_hash,
            &extraction_hash,
            chunks.len() as u64,
            extractions.len() as u64,
        ),
        StageReceipt::new(
            "canonicalization",
            &extraction_hash,
            &entity_hash,
            resolution.entities_normalized,
            resolution.entities.len() as u64,
        ),
        StageReceipt::new(
            "graph",
            &entity_hash,
            &triple_hash,
            resolution.entities.len() as u64,
            triples.len() as u64,
        ),
        StageReceipt::new(
            "consistency",
            &triple_hash,
            &triple_hash,
            triples.len() as u64,
            triples.len() as u64,
        ),
    ];
    let receipt = ExtractReceipt::seal(&config.run_id, receipts, config.extracted_at);
    Ok(ExtractRun {
        extractions,
        entities: resolution.entities,
        triples,
        scoring_reports: resolution.scoring_reports,
        authority_reports,
        coverage_batches,
        eval_batches: resolution.eval_batches,
        consistency_batches,
        quarantined_entities: resolution.quarantined,
        quarantined_triples,
        derived_triples,
        receipt,
        chunks_in: chunks.len() as u64,
        triples_in,
        entities_normalized: resolution.entities_normalized,
    })
}

fn hash_ids(ids: &[String]) -> Result<String, ExtractError> {
    let json = serde_json::to_string(ids).map_err(|e| ExtractError::Json(e.to_string()))?;
    Ok(sha256_hex(json.as_bytes()))
}

/// Phase 6: one extraction + one coverage batch per chunk.
fn extract_chunks(
    host: &Arc<Host>,
    a6: &AdaptedPhase6,
    ctx: &CallContext,
    chunks: &[Chunk],
) -> Result<(Vec<Extraction>, Vec<Batch>), ExtractError> {
    let mut extractions = Vec::new();
    let mut batches = Vec::new();
    for chunk in chunks {
        // u1 contract: Chunk -> Extraction.
        let v1 = call_unit(
            &a6.contract,
            ctx,
            host.as_ref(),
            serde_json::to_value(chunk).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u1-contract", e))?;
        let e1: Extraction = serde_json::from_value(v1).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u1-contract", detail: e.to_string() }
        })?;
        // u2 versioning: gate (extractor_id must be non-empty).
        let v2 = call_unit(
            &a6.versioning,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e1).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u2-versioning", e))?;
        let e2: Extraction = serde_json::from_value(v2).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u2-versioning", detail: e.to_string() }
        })?;
        // u3 deterministic: passthrough (no text in an Extraction).
        let v3 = call_unit(
            &a6.deterministic,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e2).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u3-deterministic", e))?;
        let e3: Extraction = serde_json::from_value(v3).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u3-deterministic", detail: e.to_string() }
        })?;
        // u4 anchoring: propagate evidence to anchor-less triples.
        let v4 = call_unit(
            &a6.anchoring,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e3).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u4-anchoring", e))?;
        let e4: Extraction = serde_json::from_value(v4).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u4-anchoring", detail: e.to_string() }
        })?;
        // u5 confidence: derives (but does not emit) confidence;
        // preserves ternary state.
        let v5 = call_unit(
            &a6.confidence,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e4).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u5-confidence", e))?;
        let e5: Extraction = serde_json::from_value(v5).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u5-confidence", detail: e.to_string() }
        })?;
        // u6 contradiction: downgrades conflicting triples to Unknown.
        // Its HashMap iteration randomizes triple order, so the stage
        // re-sorts deterministically afterwards.
        let v6 = call_unit(
            &a6.contradiction,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e5).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u6-contradiction", e))?;
        let e6: Extraction = serde_json::from_value(v6).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u6-contradiction", detail: e.to_string() }
        })?;
        let sorted = sort_triples_deterministically(&e6);
        // u7 reconciliation: passthrough (record computed, discarded).
        let v7 = call_unit(
            &a6.reconciliation,
            ctx,
            host.as_ref(),
            serde_json::to_value(&sorted).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u7-reconciliation", e))?;
        let e7: Extraction = serde_json::from_value(v7).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u7-reconciliation", detail: e.to_string() }
        })?;
        // u8 coverage: per-extraction Batch (chunks 1/1 — the stage
        // aggregates across extractions in the receipt).
        let v8 = call_unit(
            &a6.coverage,
            ctx,
            host.as_ref(),
            serde_json::to_value(&e7).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u8-coverage", e))?;
        let batch: Batch = serde_json::from_value(v8).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u8-coverage", detail: e.to_string() }
        })?;
        extractions.push(e7);
        batches.push(batch);
    }
    Ok((extractions, batches))
}

struct EntityResolution {
    entities: Vec<Entity>,
    scoring_reports: Vec<ScoringReport>,
    eval_batches: Vec<Batch>,
    quarantined: Vec<QuarantineRecord>,
    entities_normalized: u64,
}

/// Phase 7: normalize mentions to entities, score, threshold, merge
/// by canonical key, evaluate. u4 rejections quarantine the entity
/// (see module docs — flow-derived entities are alias-less and all
/// reject; the count is the measured fact).
fn resolve_entities(
    host: &Arc<Host>,
    a7: &AdaptedPhase7,
    ctx: &CallContext,
    config: &ExtractConfig,
    extractions: &[Extraction],
) -> Result<EntityResolution, ExtractError> {
    let mut survivors: Vec<Entity> = Vec::new();
    let mut scoring_reports = Vec::new();
    let mut quarantined = Vec::new();
    let mut normalized: u64 = 0;

    for extraction in extractions {
        // u1 normalization fans out to N entities (0 for no mentions).
        let fanout = call_unit_many(
            &a7.normalization,
            ctx,
            host.as_ref(),
            serde_json::to_value(extraction).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u1-normalization", e))?;
        let entities = parse_entity_fanout(&Value::Array(fanout)).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u1-normalization", detail: e }
        })?;
        normalized += entities.len() as u64;

        for entity in entities {
            // u2 blocking: passthrough.
            let b_v = call_unit(
                &a7.blocking,
                ctx,
                host.as_ref(),
                serde_json::to_value(&entity).map_err(|e| ExtractError::Json(e.to_string()))?,
            )
            .map_err(|e| org_err("u2-blocking", e))?;
            let blocked: Entity = serde_json::from_value(b_v).map_err(|e| {
                ExtractError::MalformedOutput { unit: "u2-blocking", detail: e.to_string() }
            })?;
            // u3 scoring: extract the report from the raw Value
            // BEFORE deserializing (Entity drops the extra field).
            let s_v = call_unit(
                &a7.scoring,
                ctx,
                host.as_ref(),
                serde_json::to_value(&blocked).map_err(|e| ExtractError::Json(e.to_string()))?,
            )
            .map_err(|e| org_err("u3-scoring", e))?;
            if let Some(report) = extract_scoring_report(&s_v) {
                scoring_reports.push(report);
            }
            let scored: Entity = serde_json::from_value(s_v).map_err(|e| {
                ExtractError::MalformedOutput { unit: "u3-scoring", detail: e.to_string() }
            })?;
            // u4 thresholds: alias-less entities ERROR here (score
            // 0.6 < 0.70). Quarantine, do not abort the run.
            match call_unit(
                &a7.thresholds,
                ctx,
                host.as_ref(),
                serde_json::to_value(&scored).map_err(|e| ExtractError::Json(e.to_string()))?,
            ) {
                Ok(t_v) => {
                    let passed: Entity = serde_json::from_value(t_v).map_err(|e| {
                        ExtractError::MalformedOutput {
                            unit: "u4-thresholds",
                            detail: e.to_string(),
                        }
                    })?;
                    survivors.push(passed);
                }
                Err(e) => {
                    quarantined.push(QuarantineRecord {
                        subject: scored.entity_id.clone(),
                        reason: format!(
                            "u4 merge thresholds rejected '{}' (alias-less: simulated score 0.6 < 0.70 review threshold): {e:?}",
                            scored.canonical_name
                        ),
                    });
                }
            }
        }
    }

    // Group survivors by canonical key; one u5 merge per group.
    let mut canonical: Vec<Entity> = Vec::new();
    for group in group_entities_by_canonical_key(&survivors) {
        let input = entities_to_canonical_input(&group);
        let c_v = call_unit(&a7.canonical, ctx, host.as_ref(), input)
            .map_err(|e| org_err("u5-canonical", e))?;
        let merged: Entity = serde_json::from_value(c_v).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u5-canonical", detail: e.to_string() }
        })?;
        // u6 merges: passthrough (in-memory; persistence is Phase C).
        let m_v = call_unit(
            &a7.merges,
            ctx,
            host.as_ref(),
            serde_json::to_value(&merged).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u6-merges", e))?;
        let merged: Entity = serde_json::from_value(m_v).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u6-merges", detail: e.to_string() }
        })?;
        // u7 split: ONLY for ids the caller listed (repair op).
        if config.split_entity_ids.contains(&merged.entity_id) {
            let s_v = call_unit_many(
                &a7.split,
                ctx,
                host.as_ref(),
                serde_json::to_value(&merged).map_err(|e| ExtractError::Json(e.to_string()))?,
            )
            .map_err(|e| org_err("u7-split", e))?;
            let entities = parse_entity_fanout(&Value::Array(s_v)).map_err(|e| {
                ExtractError::MalformedOutput { unit: "u7-split", detail: e }
            })?;
            canonical.extend(entities);
        } else {
            canonical.push(merged);
        }
    }

    // u8 quality: one eval Batch per canonical entity/part (metrics
    // are the unit's constants 0.95/0.88 — recorded, not measured).
    let mut eval_batches = Vec::new();
    for entity in &canonical {
        let q_v = call_unit(
            &a7.quality,
            ctx,
            host.as_ref(),
            serde_json::to_value(entity).map_err(|e| ExtractError::Json(e.to_string()))?,
        )
        .map_err(|e| org_err("u8-quality", e))?;
        let batch: Batch = serde_json::from_value(q_v).map_err(|e| {
            ExtractError::MalformedOutput { unit: "u8-quality", detail: e.to_string() }
        })?;
        eval_batches.push(batch);
    }

    Ok(EntityResolution {
        entities: canonical,
        scoring_reports,
        eval_batches,
        quarantined,
        entities_normalized: normalized,
    })
}

enum TripleOne {
    Accepted { triple: Triple, authority: AuthorityReport, batch: Batch, derived: bool },
    Quarantined(QuarantineRecord),
}

/// Phase 8 per-triple chain: supersession → authority → provenance →
/// verification (+ stage mirror) → consistency. Extraction triples
/// that fail provenance verification quarantine; derived is_a triples
/// are kept as DerivedNoAnchors.
fn process_one_triple(
    host: &Arc<Host>,
    a8: &AdaptedPhase8,
    ctx: &CallContext,
    gt: GraphTriple,
) -> Result<TripleOne, ExtractError> {
    let triple_id = try_stable_id(&gt.triple).map_err(|e| ExtractError::Json(e.to_string()))?;
    let derived = gt.derived;
    // u2 supersession: passthrough (the close-interval write lives at
    // the storage layer, not in this ReadOnly unit).
    let s_v = call_unit(
        &a8.supersession,
        ctx,
        host.as_ref(),
        serde_json::to_value(&gt.triple).map_err(|e| ExtractError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u2-supersession", e))?;
    let triple: Triple = serde_json::from_value(s_v).map_err(|e| {
        ExtractError::MalformedOutput { unit: "u2-supersession", detail: e.to_string() }
    })?;
    // u3 authority: extract the annotation from the raw Value BEFORE
    // deserializing (Triple drops the extra fields).
    let a_v = call_unit(
        &a8.authority,
        ctx,
        host.as_ref(),
        serde_json::to_value(&triple).map_err(|e| ExtractError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u3-authority", e))?;
    let authority = extract_authority_report(&a_v).ok_or_else(|| {
        ExtractError::MalformedOutput {
            unit: "u3-authority",
            detail: "u3 output lacks authority annotation fields".to_string(),
        }
    })?;
    let triple: Triple = serde_json::from_value(a_v).map_err(|e| {
        ExtractError::MalformedOutput { unit: "u3-authority", detail: e.to_string() }
    })?;
    // u4 provenance: passthrough (metadata parser is a Phase C stub).
    let p_v = call_unit(
        &a8.provenance,
        ctx,
        host.as_ref(),
        serde_json::to_value(&triple).map_err(|e| ExtractError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u4-provenance", e))?;
    let triple: Triple = serde_json::from_value(p_v).map_err(|e| {
        ExtractError::MalformedOutput { unit: "u4-provenance", detail: e.to_string() }
    })?;
    // u5 verification: round-trips the triple (its report is dropped
    // by the unit). The stage mirror computes the verdict.
    let v_v = call_unit(
        &a8.verification,
        ctx,
        host.as_ref(),
        serde_json::to_value(&triple).map_err(|e| ExtractError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u5-verification", e))?;
    let triple: Triple = serde_json::from_value(v_v).map_err(|e| {
        ExtractError::MalformedOutput { unit: "u5-verification", detail: e.to_string() }
    })?;
    match verify_provenance(&triple) {
        ProvenanceVerdict::Verified { .. } => {}
        ProvenanceVerdict::Unverified { reason } => {
            if derived {
                // Derived is_a triple: no anchors by construction.
                // The check is inapplicable, not failed — keep it.
            } else {
                return Ok(TripleOne::Quarantined(QuarantineRecord {
                    subject: triple_id,
                    reason: format!("u5 provenance verification failed: {reason}"),
                }));
            }
        }
    }
    // u6 consistency: Quarantined batch excludes the triple.
    let c_v = call_unit(
        &a8.consistency,
        ctx,
        host.as_ref(),
        serde_json::to_value(&triple).map_err(|e| ExtractError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u6-consistency", e))?;
    let batch: Batch = serde_json::from_value(c_v).map_err(|e| {
        ExtractError::MalformedOutput { unit: "u6-consistency", detail: e.to_string() }
    })?;
    if batch.stage == Stage::Quarantined {
        return Ok(TripleOne::Quarantined(QuarantineRecord {
            subject: triple_id,
            reason: format!(
                "u6 graph consistency quarantined (batch {})",
                batch.batch_id
            ),
        }));
    }
    Ok(TripleOne::Accepted { triple, authority, batch, derived })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::{adapted_phase6, adapted_phase7, adapted_phase8};
    use organelle_contracts::{EntityMention, EvidenceAnchor, State};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("etl_extract_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_host(run_dir: &PathBuf) -> Arc<Host> {
        organelle_core_adapter::build_host(run_dir).expect("build host")
    }

    fn test_config(run_dir: &PathBuf, run_id: &str) -> ExtractConfig {
        ExtractConfig {
            run_dir: run_dir.clone(),
            run_id: run_id.to_string(),
            extracted_at: 1_763_000_000,
            split_entity_ids: vec![],
        }
    }

    fn chunk(id: &str, text: &str) -> Chunk {
        Chunk {
            chunk_id: id.into(),
            source_id: "s1".into(),
            text: text.into(),
            byte_range: (0, text.len()),
            chunk_size: 2000,
        }
    }

    fn anchor() -> EvidenceAnchor {
        EvidenceAnchor { source_id: "s1".into(), chunk_id: "c1".into(), span: (0, 4) }
    }

    #[test]
    fn chunks_extract_to_triples_end_to_end() {
        let run_dir = unique_temp_dir("flow");
        let host = test_host(&run_dir);
        let chunks = vec![
            chunk("c1", "Zack owns Trike."),
            chunk("c2", "Alice Smith is tall. Alice Smith has Bike."),
            chunk("c3", "Zack is tall. Zack is short."),
        ];
        let run = run_extract(
            &host,
            &test_config(&run_dir, "run-extract-1"),
            &organelle_core_adapter::flow_context(),
            &chunks,
        )
        .expect("flow runs");
        assert_eq!(run.chunks_in, 3);
        assert_eq!(run.extractions.len(), 3);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 5);
        // Extraction 1: one triple (Zack, owns, Trike).
        assert_eq!(run.extractions[0].triples.len(), 1);
        assert_eq!(run.extractions[0].triples[0].subject, "Zack");
        assert_eq!(run.extractions[0].triples[0].verb, "owns");
        assert_eq!(run.extractions[0].triples[0].object, "Trike");
        assert_eq!(run.extractions[0].extractor_id, "rules/1.0");
        // Extraction 3: contradictory triples both downgraded Unknown.
        assert_eq!(run.extractions[2].triples.len(), 2);
        assert!(
            run.extractions[2].triples.iter().all(|t| t.state == State::Unknown),
            "contradictory triples downgrade to Unknown: {:?}",
            run.extractions[2].triples
        );
        // Triples are sorted deterministically within each extraction.
        for e in &run.extractions {
            let keys: Vec<(&str, &str, &str)> = e
                .triples
                .iter()
                .map(|t| (t.subject.as_str(), t.verb.as_str(), t.object.as_str()))
                .collect();
            let mut sorted = keys.clone();
            sorted.sort();
            assert_eq!(keys, sorted);
        }
        // Graph triples: 1 + 2 + 2 = 5 extraction triples, all with
        // anchors, all verified, all consistent.
        assert_eq!(run.triples_in, 5);
        assert_eq!(run.triples.len(), 5);
        assert!(run.quarantined_triples.is_empty());
        assert_eq!(run.authority_reports.len(), 5);
        assert_eq!(run.consistency_batches.len(), 5);
        assert!(run.consistency_batches.iter().all(|b| b.stage == Stage::Validated));
        // Entities: all single-word mentions (Zack, Trike, Alice,
        // Smith, Bike, Zack) — no aliases — ALL reject at u4. Measured fact.
        assert_eq!(run.entities_normalized, 6);
        assert!(run.entities.is_empty(), "no entity survives u4: {:?}", run.entities);
        assert_eq!(run.quarantined_entities.len(), 6);
        assert!(run.quarantined_entities.iter().all(|q| q.reason.contains("u4 merge thresholds")));
        // No canonical entities -> no is_a triples.
        assert_eq!(run.derived_triples, 0);
        // Coverage batches: one per extraction, all Staged.
        assert_eq!(run.coverage_batches.len(), 3);
        assert!(run.coverage_batches.iter().all(|b| b.stage == Stage::Staged));
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn run_is_deterministic_for_same_inputs() {
        let mk = |tag: &str| {
            let run_dir = unique_temp_dir(tag);
            let host = test_host(&run_dir);
            let chunks = vec![chunk("c1", "Zack owns Trike.")];
            let run = run_extract(
                &host,
                &test_config(&run_dir, "run-deterministic"),
                &organelle_core_adapter::flow_context(),
                &chunks,
            )
            .expect("flow runs");
            let manifest = run.receipt.manifest_id.clone();
            let _ = std::fs::remove_dir_all(&run_dir);
            manifest
        };
        assert_eq!(mk("det1"), mk("det2"));
    }

    #[test]
    fn multiword_entity_passes_thresholds_and_merges() {
        // The u4 pass path, exercised directly: a multi-word mention
        // gets heuristic aliases (first/last word) and scores 0.98.
        let run_dir = unique_temp_dir("multiword");
        let host = test_host(&run_dir);
        let a7 = adapted_phase7();
        let ctx = organelle_core_adapter::flow_context();
        let extraction = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![EntityMention {
                text: "Zack Morris".into(),
                span: (0, 11),
                entity_id: None,
            }],
            triples: vec![],
            extractor_id: "rules/1.0".into(),
            evidence: vec![],
        };
        // u1 normalization -> 1 entity with aliases Zack, Morris.
        let fanout = call_unit_many(
            &a7.normalization,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&extraction).unwrap(),
        )
        .expect("u1 runs");
        let entities = parse_entity_fanout(&Value::Array(fanout)).unwrap();
        assert_eq!(entities.len(), 1);
        assert_eq!(entities[0].canonical_name, "Zack Morris");
        assert!(entities[0].aliases.iter().any(|a| a == "Zack"));
        assert!(entities[0].aliases.iter().any(|a| a == "Morris"));
        // u2 blocking passthrough.
        let b_v = call_unit(
            &a7.blocking,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&entities[0]).unwrap(),
        )
        .expect("u2 runs");
        let blocked: Entity = serde_json::from_value(b_v).unwrap();
        // u3 scoring: report extracted from the raw Value.
        let s_v = call_unit(
            &a7.scoring,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&blocked).unwrap(),
        )
        .expect("u3 runs");
        let report = extract_scoring_report(&s_v).expect("scoring report present");
        // Names: canonical + 2 aliases -> C(3,2) = 3 pairs.
        assert_eq!(report.scores.len(), 3);
        assert!(report.scores.iter().all(|s| (0.0..=1.0).contains(&s.similarity)));
        let scored: Entity = serde_json::from_value(s_v).unwrap();
        // u4 thresholds PASSES (has aliases -> 0.98 >= 0.95).
        let t_v = call_unit(
            &a7.thresholds,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&scored).unwrap(),
        )
        .expect("u4 passes for aliased entity");
        let passed: Entity = serde_json::from_value(t_v).unwrap();
        // u5 canonical with a second candidate merges (D10 applies).
        let other = Entity {
            entity_id: "ent-other".into(),
            canonical_name: "Zackary".into(),
            aliases: vec!["Z".into()],
            merged_from: vec![],
        };
        let c_v = call_unit(
            &a7.canonical,
            &ctx,
            host.as_ref(),
            entities_to_canonical_input(&[passed.clone(), other]),
        )
        .expect("u5 runs");
        let merged: Entity = serde_json::from_value(c_v).unwrap();
        assert_eq!(merged.entity_id, passed.entity_id);
        assert_eq!(merged.canonical_name, "Zack Morris");
        assert!(merged.aliases.iter().any(|a| a == "Zackary"));
        assert!(merged.aliases.iter().any(|a| a == "Z"));
        assert!(merged.merged_from.iter().any(|m| m == "ent-other"));
        // u6 merges passthrough; u8 quality -> Staged batch.
        let m_v = call_unit(
            &a7.merges,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&merged).unwrap(),
        )
        .expect("u6 runs");
        let merged: Entity = serde_json::from_value(m_v).unwrap();
        let q_v = call_unit(
            &a7.quality,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&merged).unwrap(),
        )
        .expect("u8 runs");
        let batch: Batch = serde_json::from_value(q_v).unwrap();
        assert_eq!(batch.stage, Stage::Staged);
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn split_repairs_a_wrong_merge_directly() {
        let run_dir = unique_temp_dir("split");
        let host = test_host(&run_dir);
        let a7 = adapted_phase7();
        let ctx = organelle_core_adapter::flow_context();
        let merged = Entity {
            entity_id: "ent-merged".into(),
            canonical_name: "Zack".into(),
            aliases: vec!["Zachary".into()],
            merged_from: vec!["ent-a".into(), "ent-b".into()],
        };
        let parts_v = call_unit_many(
            &a7.split,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&merged).unwrap(),
        )
        .expect("u7 runs");
        let parts = parse_entity_fanout(&Value::Array(parts_v)).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].entity_id, "ent-a");
        assert_eq!(parts[1].entity_id, "ent-b");
        assert_eq!(parts[0].canonical_name, "Zack");
        // History preserved on both parts.
        assert_eq!(parts[0].aliases, vec!["Zachary".to_string()]);
        assert_eq!(parts[1].merged_from, vec!["ent-a".to_string(), "ent-b".to_string()]);
        // An entity with no merge history errors.
        let solo = Entity {
            entity_id: "ent-solo".into(),
            canonical_name: "Solo".into(),
            aliases: vec![],
            merged_from: vec![],
        };
        assert!(call_unit(&a7.split, &ctx, host.as_ref(), serde_json::to_value(&solo).unwrap())
            .is_err());
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn isa_triple_kept_as_derived_anchorless_triple_quarantined() {
        // process_one_triple directly: an anchor-less extraction
        // triple quarantines; the same triple marked derived is kept.
        let run_dir = unique_temp_dir("isa");
        let host = test_host(&run_dir);
        let a8 = adapted_phase8();
        let ctx = organelle_core_adapter::flow_context();
        let bare = Triple {
            subject: "ent-1".into(),
            verb: "is_a".into(),
            object: "Zack".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![],
        };
        // As an extraction triple: no anchors -> quarantine.
        let out = process_one_triple(
            &host,
            &a8,
            &ctx,
            GraphTriple { triple: bare.clone(), derived: false },
        )
        .expect("chain runs");
        assert!(
            matches!(out, TripleOne::Quarantined(_)),
            "anchor-less extraction triple must quarantine"
        );
        // As a derived is_a triple: kept, counted as derived.
        let out = process_one_triple(
            &host,
            &a8,
            &ctx,
            GraphTriple { triple: bare, derived: true },
        )
        .expect("chain runs");
        match out {
            TripleOne::Accepted { derived, authority, batch, .. } => {
                assert!(derived);
                assert_eq!(authority.source_id, "unknown");
                assert_eq!(batch.stage, Stage::Validated);
            }
            TripleOne::Quarantined(q) => panic!("derived triple must be kept: {q:?}"),
        }
        // An anchored triple verifies and is kept with its authority.
        let anchored = Triple {
            subject: "Zack".into(),
            verb: "owns".into(),
            object: "trike".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![anchor()],
        };
        let out = process_one_triple(
            &host,
            &a8,
            &ctx,
            GraphTriple { triple: anchored, derived: false },
        )
        .expect("chain runs");
        match out {
            TripleOne::Accepted { derived, authority, .. } => {
                assert!(!derived);
                assert_eq!(authority.source_id, "s1");
            }
            TripleOne::Quarantined(q) => panic!("anchored triple must verify: {q:?}"),
        }
        let _ = std::fs::remove_dir_all(&run_dir);
    }

    #[test]
    fn deterministic_extraction_unit_is_passthrough() {
        // WO-072's unit cannot apply the triple rule (no text in an
        // Extraction) — it returns the extraction unchanged. Pinned
        // so a future change names itself.
        let run_dir = unique_temp_dir("u3pass");
        let host = test_host(&run_dir);
        let a6 = adapted_phase6();
        let ctx = organelle_core_adapter::flow_context();
        let extraction = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![],
            triples: vec![Triple {
                subject: "Zack".into(),
                verb: "owns".into(),
                object: "trike".into(),
                state: State::Claimed,
                valid_from: 0,
                valid_to: i64::MAX,
                provenance: vec![anchor()],
            }],
            extractor_id: "rules/1.0".into(),
            evidence: vec![anchor()],
        };
        let out = call_unit(
            &a6.deterministic,
            &ctx,
            host.as_ref(),
            serde_json::to_value(&extraction).unwrap(),
        )
        .expect("u3 runs");
        let back: Extraction = serde_json::from_value(out).unwrap();
        assert_eq!(back, extraction);
        let _ = std::fs::remove_dir_all(&run_dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_extract_errors() -> Vec<ExtractError> {
        vec![
            ExtractError::Organelle { unit: "u1", detail: "boom".to_string() },
            ExtractError::MalformedOutput { unit: "u1", detail: "boom".to_string() },
            ExtractError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn extract_error_suggestion_present() {
        for e in all_extract_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn extract_error_display_has_fix() {
        for e in all_extract_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
