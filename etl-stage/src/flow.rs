//! The staging flow: validated embeddings → working DB (vectors +
//! FTS5) → consistency → publication, with a sealed run receipt.
//!
//! Flow per run:
//! `change-detect (DB) → krx checks (WO-111) → u1 stage → u6 gate →
//! u2 validate → phase-11 gates → ONE transaction (upsert embeddings +
//! FTS) → u7 consistency on DB read-back (pre-commit) → commit →
//! checkpoint → u3 publish → u9 no-op propagation → sealed receipt`.
//!
//! Accounting identity (run level):
//! `items_in = published + unchanged_skipped`.
//! Every input item is either published (new or changed) or skipped
//! byte-identical (unchanged). A hard error (check failure, consistency
//! failure, DB error, unit contract violation) aborts the RUN with an
//! Err — and when the error happens after the transaction opens, the
//! transaction is ROLLED BACK (no partial state is ever committed).
//!
//! Atomicity: the u7 consistency check runs INSIDE the transaction,
//! after the writes and before the commit, reading the sets back from
//! the same connection (which sees uncommitted writes). A failed check
//! rolls everything back. The receipt seals only after a successful
//! commit (or, in dry-run mode, after a deliberate rollback — see
//! below).
//!
//! Dry-run mode (`StageConfig.dry_run`): the full write path executes
//! inside the transaction (writes + read-back + u7), then the
//! transaction is ROLLED BACK instead of committed. Reported counts
//! are the in-txn counts; `StageRun.dry_run` flags the run so counts
//! are never mistaken for committed writes. The journal mode is left
//! untouched in dry-run mode (zero-impact proof runs against the
//! working copy).
//!
//! Write boundary: the host's write roots cover host-mediated writes
//! only. DB writes are governed by `db.rs`'s own guard (working copy
//! only, canonical refused) + the single-writer lock — the host never
//! touches the DB directly.
//!
//! No CWD requirement: no phase-10/11 unit touches the filesystem, so
//! this flow has no `CwdMismatch` guard (unlike etl-custody).

use crate::adapters::{
    adapted_consistency, adapted_phase10, adapted_phase11, call_unit, AdaptedPhase10,
    AdaptedPhase11,
};
use crate::db::{DbError, StageDb, WriteCounts};
use crate::health::HealthTracker;
use crate::mappers::{
    consistency_payload, deletion_envelope, embedding_to_db_row, embeddings_to_krx_records,
    invalidation_envelope, run_krx_checks, sha256_hex, ArtifactRef, DeletionEvent,
};
use crate::receipt::{StageReceipt, StageRunReceipt};
use organelle_contracts::{Batch, Embedding, Stage};
use organelle_host::{CallContext, Host, OrganelleError};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use thiserror::Error;

/// Hard errors: abort the run (rolling the transaction back when open).
#[derive(Debug, Error)]
pub enum StageError {
    #[error("organelle error in {unit}: {detail} Fix: re-run the stage; if the unit keeps failing, check the unit inputs under the run dir")]
    Organelle {
        unit: &'static str,
        /// Debug-formatted at construction: OrganelleError does not
        /// implement std::error::Error, so thiserror cannot hold it
        /// as a #[source].
        detail: String,
    },
    #[error("db error: {0}")]
    Db(#[from] DbError),
    #[error("krx-etl check failed: {0} Fix: fix the failing krx-etl check input (chunk ids, model, dims), then re-run the stage")]
    CheckFailed(String),
    #[error("index consistency check failed (transaction rolled back): {0} Fix: re-run the stage; the transaction was rolled back, so no partial rows were written")]
    ConsistencyFailed(String),
    #[error("duplicate chunk_id in stage input: {0} Fix: remove the duplicate chunk_id from the stage input, or re-run custody/parse to regenerate chunk ids, then re-run")]
    DuplicateChunkId(String),
    #[error("resource limit: {items} items exceed max_items {max} Fix: raise max_items in the stage config, or split the input into smaller runs")]
    OverLimit { items: usize, max: usize },
    #[error("health gate: {0} Fix: fix the health-gate failure named in the detail, then re-run the stage")]
    Health(String),
    #[error("mapper error: {0} Fix: fix the mapper input (embedding shape, chunk text), then re-run the stage")]
    Mapper(String),
    #[error("json error: {0} Fix: fix the malformed JSON in the stage input file, then re-run the stage")]
    Json(String),
}

impl StageError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one. `Db` delegates to the inner [`DbError::suggestion`] — its
    /// Display already carries the inner `Fix: ...`, so no second Fix
    /// line is appended here. All other variants append the same text
    /// to Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            StageError::Organelle { .. } => "re-run the stage; if the unit keeps failing, check the unit inputs under the run dir",
            StageError::CheckFailed(_) => "fix the failing krx-etl check input (chunk ids, model, dims), then re-run the stage",
            StageError::ConsistencyFailed(_) => "re-run the stage; the transaction was rolled back, so no partial rows were written",
            StageError::DuplicateChunkId(_) => "remove the duplicate chunk_id from the stage input, or re-run custody/parse to regenerate chunk ids, then re-run",
            StageError::OverLimit { .. } => "raise max_items in the stage config, or split the input into smaller runs",
            StageError::Health(_) => "fix the health-gate failure named in the detail, then re-run the stage",
            StageError::Mapper(_) => "fix the mapper input (embedding shape, chunk text), then re-run the stage",
            StageError::Json(_) => "fix the malformed JSON in the stage input file, then re-run the stage",
            StageError::Db(e) => return e.suggestion(),
        })
    }
}

fn org_err(unit: &'static str, e: OrganelleError) -> StageError {
    // Display, NOT Debug: Debug escapes inner JSON (\"...\"), which
    // corrupts any structured detail a unit embeds in its message.
    StageError::Organelle { unit, detail: format!("{e}") }
}

/// One item to stage: a validated embedding plus the chunk text and
/// source identity its FTS row needs. `source_hash` is the custody
/// stage's `SourceDoc.content_hash` (sha256 of the SOURCE bytes) —
/// caller-supplied, never invented by this stage.
#[derive(Debug, Clone)]
pub struct StageItem {
    pub embedding: Embedding,
    pub text: String,
    pub source_id: String,
    pub source_hash: String,
}

/// Configuration for one staging run. All timestamps are
/// caller-supplied (deterministic replay — the flow never reads the
/// wall clock).
#[derive(Debug, Clone)]
pub struct StageConfig {
    /// The working DB copy (guarded: the canonical DB is refused).
    pub db_path: PathBuf,
    pub run_id: String,
    /// Model + config recorded on embedding rows (production values:
    /// `nvidia/nemotron-3.5-embed-1b` /
    /// `nemotron-3.5-embed-1b/passage/float32`).
    pub model: String,
    pub config: String,
    /// ISO timestamp recorded as `created_at` on rows.
    pub created_at: String,
    /// Run timestamp (unix seconds), used as `sealed_at`.
    pub sealed_at: i64,
    /// Resource limit (WO-122): max items per run. Default 10,000
    /// (the unit's `ResourceBudget::default().max_ops`).
    pub max_items: usize,
    /// Apply the real WAL policy (`journal_mode=WAL` + checkpoint).
    /// Production runs: true. Dry runs: false (leave the DB untouched).
    pub wal_mode: bool,
    /// Dry-run: write in-transaction, verify, roll back. Zero net
    /// writes; counts reported are in-txn counts.
    pub dry_run: bool,
}

impl Default for StageConfig {
    fn default() -> Self {
        StageConfig {
            db_path: PathBuf::from("state.sqlite"),
            run_id: "stage-run".to_string(),
            model: "nvidia/nemotron-3.5-embed-1b".to_string(),
            config: "nemotron-3.5-embed-1b/passage/float32".to_string(),
            created_at: "2026-11-18T00:00:00Z".to_string(),
            sealed_at: 0,
            max_items: 10_000,
            wal_mode: true,
            dry_run: false,
        }
    }
}

/// One published item.
#[derive(Debug, Clone)]
pub struct StageOutcome {
    pub chunk_id: String,
    pub batch: Batch,
    /// The structured-log id u7 (WO-126) attached to this batch.
    pub log_id: String,
    /// The u7 (WO-106) reconciliation object for this batch's
    /// consistency check (proves the check ran with real sets).
    pub reconciliation: Value,
}

/// The result of one staging run.
#[derive(Debug)]
pub struct StageRun {
    pub outcomes: Vec<StageOutcome>,
    /// Chunk ids skipped byte-identical (already staged, same
    /// `source_hash` — WO-115).
    pub unchanged_skipped: Vec<String>,
    /// Measured write counts (committed, or in-txn when `dry_run`).
    pub write_counts: WriteCounts,
    /// Closing health summary (krx-health design — see `health.rs`).
    pub health: Value,
    pub receipt: StageRunReceipt,
    pub items_in: u64,
    pub dry_run: bool,
    /// WAL checkpoint triple `(busy, log_frames, checkpointed_frames)`.
    /// `(0, 0, 0)` when no checkpoint ran (dry-run or `wal_mode` off).
    pub checkpoint: (i64, i64, i64),
}

impl StageRun {
    /// Accounting identity: every input item is published or skipped
    /// unchanged.
    pub fn accounting_holds(&self) -> bool {
        self.items_in as usize == self.outcomes.len() + self.unchanged_skipped.len()
    }
}

/// Run the full staging flow over `items` into the working DB.
pub fn run_stage(
    host: &Arc<Host>,
    config: &StageConfig,
    ctx: &CallContext,
    items: &[StageItem],
) -> Result<StageRun, StageError> {
    // Fail closed on duplicate chunk ids and over-limit batches BEFORE
    // opening the DB (no lock taken, no writes possible).
    let mut seen_ids: HashSet<&str> = HashSet::new();
    for it in items {
        if !seen_ids.insert(it.embedding.chunk_id.as_str()) {
            return Err(StageError::DuplicateChunkId(it.embedding.chunk_id.clone()));
        }
    }
    if items.len() > config.max_items {
        return Err(StageError::OverLimit { items: items.len(), max: config.max_items });
    }
    if items.is_empty() {
        return Ok(empty_run(config));
    }

    let p10 = adapted_phase10();
    let p11 = adapted_phase11();
    let consistency = adapted_consistency();
    let mut health = HealthTracker::new();
    health.register("db-working");
    health.register("fts");
    health.register("vector-store");

    let mut db = StageDb::open(&config.db_path, config.wal_mode && !config.dry_run)?;
    health.record_success("db-working");

    // Change detection (WO-115, real): stored vs supplied source_hash.
    let chunk_ids: Vec<String> =
        items.iter().map(|i| i.embedding.chunk_id.clone()).collect();
    // Least privilege (D7): the flow reads through StageDb methods —
    // never a raw Connection (db.rs is the designated DB module).
    let stored = db.stored_source_hashes(&chunk_ids)
        .map_err(|e| record_db_failure(&mut health, e))?;
    let stored_map: HashMap<String, String> = stored.into_iter().collect();
    let mut to_stage: Vec<&StageItem> = Vec::new();
    let mut unchanged_skipped: Vec<String> = Vec::new();
    for it in items {
        match stored_map.get(&it.embedding.chunk_id) {
            Some(h) if h == &it.source_hash => {
                unchanged_skipped.push(it.embedding.chunk_id.clone());
            }
            _ => to_stage.push(it),
        }
    }

    if to_stage.is_empty() {
        // Nothing to stage: seal a receipt over the skip, no
        // transaction, no checkpoint, no writes at all.
        return Ok(skipped_run(config, items.len(), unchanged_skipped, health.summary()));
    }

    // krx-etl checks (WO-111, library adoption) BEFORE any writes.
    let staged_embeddings: Vec<Embedding> =
        to_stage.iter().map(|i| i.embedding.clone()).collect();
    let records = embeddings_to_krx_records(&staged_embeddings)
        .map_err(StageError::Mapper)?;
    let results = run_krx_checks(&records, 1, config.max_items);
    let failures: Vec<String> = results
        .iter()
        .filter(|r| !r.passed)
        .map(|r| format!("{}: {}", r.check, r.detail))
        .collect();
    if !failures.is_empty() {
        return Err(StageError::CheckFailed(failures.join("; ")));
    }

    // Per-embedding staging + validation + phase-11 gates (pure; no DB
    // writes yet — a failure here aborts before the transaction opens).
    let mut staged: Vec<StagedBatch> = Vec::new();
    for item in &to_stage {
        let sb = stage_one(host, ctx, &p10, &p11, &item.embedding)?;
        staged.push(StagedBatch { item, batch: sb.batch, log_id: sb.log_id });
    }

    // DB rows (mapper errors abort before the transaction opens).
    let mut rows = Vec::with_capacity(to_stage.len());
    for item in &to_stage {
        rows.push(
            embedding_to_db_row(
                &item.embedding,
                &config.model,
                &config.config,
                &item.source_hash,
                &config.created_at,
            )
            .map_err(StageError::Mapper)?,
        );
    }

    // ONE transaction: writes → read-back → u7 → commit (or rollback).
    let staged_ids: Vec<String> =
        to_stage.iter().map(|i| i.embedding.chunk_id.clone()).collect();
    let mut write_counts = WriteCounts::default();
    let reconciliations: Vec<Value>;
    {
        // Least privilege (D7): the transaction is a narrow StageTx —
        // upsert / read-back / commit / rollback only, no raw handle.
        let tx = db.transaction().map_err(|e| record_db_failure(&mut health, e))?;
        for row in rows.iter() {
            let n = tx.upsert_embedding(row).map_err(|e| record_db_failure(&mut health, e))?;
            write_counts.embeddings_upserted += n;
        }
        // ONE batched FTS upsert (one full-table scan for the batch —
        // chunk_id is UNINDEXED, so per-chunk deletes would scan the
        // ~1.1M-row FTS table once per chunk; see db.rs).
        let fts_items: Vec<(&str, &str, &str)> = to_stage
            .iter()
            .map(|i| (i.embedding.chunk_id.as_str(), i.source_id.as_str(), i.text.as_str()))
            .collect();
        let fc = tx
            .upsert_fts_batch(&fts_items)
            .map_err(|e| record_db_failure(&mut health, e))?;
        write_counts.fts_deleted += fc.fts_deleted;
        write_counts.fts_inserted += fc.fts_inserted;
        write_counts.fts_mappings_deleted += fc.fts_mappings_deleted;
        write_counts.fts_mappings_inserted += fc.fts_mappings_inserted;
        health.record_success("vector-store");
        health.record_success("fts");
        // Read-back INSIDE the transaction (sees uncommitted writes).
        let (fts_ids, vector_ids) = tx
            .read_index_sets(&staged_ids)
            .map_err(|e| record_db_failure(&mut health, e))?;
        // u7 per embedding with the REAL sets. Any failure rolls the
        // whole transaction back (the `?` drops `tx` uncommitted —
        // rusqlite rolls back on drop).
        let mut recs = Vec::with_capacity(staged.len());
        for sb in &staged {
            let payload = consistency_payload(
                &sb.item.embedding,
                &staged_ids,
                &fts_ids,
                &vector_ids,
            )
            .map_err(StageError::Mapper)?;
            let out = call_unit(&consistency, ctx, host.as_ref(), payload).map_err(|e| {
                StageError::ConsistencyFailed(format!(
                    "chunk {}: {e} (transaction rolled back)",
                    sb.item.embedding.chunk_id
                ))
            })?;
            recs.push(out.get("reconciliation").cloned().unwrap_or(Value::Null));
        }
        reconciliations = recs;
        if config.dry_run {
            tx.rollback().map_err(|e| record_db_failure(&mut health, e))?;
        } else {
            tx.commit().map_err(|e| record_db_failure(&mut health, e))?;
        }
    }
    let checkpoint = if config.dry_run {
        (0, 0, 0)
    } else {
        db.checkpoint().map_err(|e| record_db_failure(&mut health, e))?
    };

    // Publication (pure; the DB state is already committed or rolled
    // back — publish marks the batches, it does not write the DB).
    let mut outcomes = Vec::with_capacity(staged.len());
    for (sb, rec) in staged.into_iter().zip(reconciliations.into_iter()) {
        let published = publish_one(host, ctx, &p10, sb.batch)?;
        outcomes.push(StageOutcome {
            chunk_id: sb.item.embedding.chunk_id.clone(),
            batch: published,
            log_id: sb.log_id,
            reconciliation: rec,
        });
    }

    // Receipt: real hashes over real id lists; chain links hold by
    // construction.
    let staged_hash = sha256_hex(
        serde_json::to_string(&staged_ids).map_err(|e| StageError::Json(e.to_string()))?.as_bytes(),
    );
    let validated_ids: Vec<String> =
        outcomes.iter().map(|o| o.batch.batch_id.clone()).collect();
    let validated_hash = sha256_hex(
        serde_json::to_string(&validated_ids)
            .map_err(|e| StageError::Json(e.to_string()))?
            .as_bytes(),
    );
    let published_ids = validated_ids.clone();
    let published_hash = sha256_hex(
        serde_json::to_string(&published_ids)
            .map_err(|e| StageError::Json(e.to_string()))?
            .as_bytes(),
    );
    let n_staged = outcomes.len() as u64;
    let receipts = vec![
        StageReceipt::new(
            "change-detect",
            "genesis",
            &staged_hash,
            items.len() as u64,
            n_staged,
        ),
        StageReceipt::new("validate", &staged_hash, &validated_hash, n_staged, n_staged),
        StageReceipt::new("write", &validated_hash, &staged_hash, n_staged, n_staged),
        StageReceipt::new("consistency", &staged_hash, &staged_hash, n_staged, n_staged),
        StageReceipt::new("publish", &staged_hash, &published_hash, n_staged, n_staged),
    ];
    let receipt = StageRunReceipt::seal(&config.run_id, receipts, config.sealed_at);
    Ok(StageRun {
        outcomes,
        unchanged_skipped,
        write_counts,
        health: health.summary(),
        receipt,
        items_in: items.len() as u64,
        dry_run: config.dry_run,
        checkpoint,
    })
}

struct StagedBatch<'a> {
    item: &'a StageItem,
    batch: Batch,
    log_id: String,
}

struct ValidatedBatch {
    batch: Batch,
    log_id: String,
}

fn record_db_failure<E>(health: &mut HealthTracker, e: E) -> DbError
where
    E: Into<DbError> + std::fmt::Display,
{
    let msg = e.to_string();
    health.record_failure("db-working", &msg);
    e.into()
}

fn empty_run(config: &StageConfig) -> StageRun {
    let empty_hash = sha256_hex(b"[]");
    let receipts = vec![
        StageReceipt::new("change-detect", "genesis", &empty_hash, 0, 0),
        StageReceipt::new("validate", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("write", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("consistency", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("publish", &empty_hash, &empty_hash, 0, 0),
    ];
    StageRun {
        outcomes: vec![],
        unchanged_skipped: vec![],
        write_counts: WriteCounts::default(),
        health: HealthTracker::new().summary(),
        receipt: StageRunReceipt::seal(&config.run_id, receipts, config.sealed_at),
        items_in: 0,
        dry_run: config.dry_run,
        checkpoint: (0, 0, 0),
    }
}

fn skipped_run(
    config: &StageConfig,
    items_in: usize,
    unchanged_skipped: Vec<String>,
    health: Value,
) -> StageRun {
    let empty_hash = sha256_hex(b"[]");
    let receipts = vec![
        StageReceipt::new(
            "change-detect",
            "genesis",
            &empty_hash,
            items_in as u64,
            0,
        ),
        StageReceipt::new("validate", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("write", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("consistency", &empty_hash, &empty_hash, 0, 0),
        StageReceipt::new("publish", &empty_hash, &empty_hash, 0, 0),
    ];
    StageRun {
        outcomes: vec![],
        unchanged_skipped,
        write_counts: WriteCounts::default(),
        health,
        receipt: StageRunReceipt::seal(&config.run_id, receipts, config.sealed_at),
        items_in: items_in as u64,
        dry_run: config.dry_run,
        checkpoint: (0, 0, 0),
    }
}

/// Stage + validate + gate one embedding (pure — no DB writes).
/// u1 → u6 gate → u2 → phase-11 gates (u1/u3/u4/u5/u2/u7/u9).
fn stage_one(
    host: &Arc<Host>,
    ctx: &CallContext,
    p10: &AdaptedPhase10,
    p11: &AdaptedPhase11,
    emb: &Embedding,
) -> Result<ValidatedBatch, StageError> {
    let to_batch = |v: Value, unit: &'static str| -> Result<Batch, StageError> {
        serde_json::from_value(v).map_err(|e| {
            StageError::Json(format!("{unit} output is not a Batch: {e}"))
        })
    };
    let to_value = |b: &Batch| -> Result<Value, StageError> {
        serde_json::to_value(b).map_err(|e| StageError::Json(e.to_string()))
    };
    // u1 stage: Embedding → Batch(Staged).
    let v = call_unit(
        &p10.staging,
        ctx,
        host.as_ref(),
        serde_json::to_value(emb).map_err(|e| StageError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u1-staging", e))?;
    let mut batch = to_batch(v, "u1-staging")?;
    // u6 change-detection passthrough gate.
    let v = call_unit(&p10.change_detection, ctx, host.as_ref(), to_value(&batch)?)
        .map_err(|e| org_err("u6-change-detection", e))?;
    batch = to_batch(v, "u6-change-detection")?;
    // u2 validate: Staged → Validated.
    let v = call_unit(&p10.validation, ctx, host.as_ref(), to_value(&batch)?)
        .map_err(|e| org_err("u2-validation", e))?;
    batch = to_batch(v, "u2-validation")?;
    // Phase-11 gates (each a passthrough that preserves the batch).
    for (adapter, name) in [
        (&p11.retry_policy, "u1-retry-policy"),
        (&p11.resource_limits, "u3-resource-limits"),
        (&p11.backpressure, "u4-backpressure"),
        (&p11.single_writer, "u5-single-writer"),
        (&p11.dead_letter, "u2-dead-letter"),
    ] {
        let v = call_unit(adapter, ctx, host.as_ref(), to_value(&batch)?)
            .map_err(|e| org_err(name, e))?;
        batch = to_batch(v, name)?;
    }
    // u7 structured logging: capture the log id.
    let v = call_unit(&p11.logging, ctx, host.as_ref(), to_value(&batch)?)
        .map_err(|e| org_err("u7-logging", e))?;
    let log_id = v
        .get("structured_log")
        .and_then(|l| l.get("log_id"))
        .and_then(|l| l.as_str())
        .unwrap_or("")
        .to_string();
    batch = to_batch(v, "u7-logging")?;
    // u9 health gate: fail closed if the typed report ever says a
    // component is disabled (it is all-live by construction — a
    // disabled report would mean the stub changed).
    let v = call_unit(&p11.health_checks, ctx, host.as_ref(), to_value(&batch)?)
        .map_err(|e| org_err("u9-health", e))?;
    let disabled = v
        .get("health_report")
        .and_then(|r| r.get("disabled_components"))
        .and_then(|d| d.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    if disabled > 0 {
        return Err(StageError::Health(format!(
            "u9 health gate reports {disabled} disabled component(s) for batch {}",
            batch.batch_id
        )));
    }
    batch = to_batch(v, "u9-health")?;
    Ok(ValidatedBatch { batch, log_id })
}

/// Publish one validated batch: u3 → Published, then u9 deletion
/// propagation with zero deletions (documented no-op plan).
/// WO-116's u3-publication output must be a Published batch. A
/// non-Published batch is a typed error (C9: this was a
/// `debug_assert_eq!`, which panicked in debug builds and silently
/// mis-recorded in release).
fn require_published(batch: &Batch) -> Result<(), StageError> {
    if batch.stage == Stage::Published {
        Ok(())
    } else {
        Err(StageError::Json(format!(
            "u3 output stage is {:?}, expected Published",
            batch.stage
        )))
    }
}

fn publish_one(
    host: &Arc<Host>,
    ctx: &CallContext,
    p10: &AdaptedPhase10,
    batch: Batch,
) -> Result<Batch, StageError> {
    let v = call_unit(
        &p10.publication,
        ctx,
        host.as_ref(),
        serde_json::to_value(&batch).map_err(|e| StageError::Json(e.to_string()))?,
    )
    .map_err(|e| org_err("u3-publication", e))?;
    let batch: Batch = serde_json::from_value(v)
        .map_err(|e| StageError::Json(format!("u3 output is not a Batch: {e}")))?;
    require_published(&batch)?;
    let env = deletion_envelope(&batch, &[]).map_err(StageError::Mapper)?;
    let v = call_unit(&p10.deletion, ctx, host.as_ref(), env)
        .map_err(|e| org_err("u9-deletion", e))?;
    let batch: Batch = serde_json::from_value(v)
        .map_err(|e| StageError::Json(format!("u9 output is not a Batch: {e}")))?;
    Ok(batch)
}

/// Plan a selective invalidation (WO-116, real logic): which artifacts
/// downstream of `changed_sources` invalidate, which retain. PURE
/// PLANNING — applying the plan (deleting rows) is a separate,
/// destructive flow and is NOT done here.
pub fn plan_invalidation(
    host: &Arc<Host>,
    ctx: &CallContext,
    batch: &Batch,
    changed_sources: &[String],
    artifacts: &[ArtifactRef],
) -> Result<(Batch, Value), StageError> {
    let p10 = adapted_phase10();
    let env = invalidation_envelope(batch, changed_sources, artifacts)
        .map_err(StageError::Mapper)?;
    let v = call_unit(&p10.invalidation, ctx, host.as_ref(), env)
        .map_err(|e| org_err("u7-invalidation", e))?;
    let plan = v.get("invalidation_plan").cloned().unwrap_or(Value::Null);
    let out: Batch = serde_json::from_value(v)
        .map_err(|e| StageError::Json(format!("u7 output is not a Batch: {e}")))?;
    Ok((out, plan))
}

/// Plan a deletion propagation (WO-118, real logic): the ordered store
/// operations for purging a deleted source's artifacts. PURE PLANNING
/// — applying the plan (deleting rows) is a separate, destructive flow
/// and is NOT done here.
pub fn plan_deletion(
    host: &Arc<Host>,
    ctx: &CallContext,
    batch: &Batch,
    events: &[DeletionEvent],
) -> Result<(Batch, Value), StageError> {
    let p10 = adapted_phase10();
    let env = deletion_envelope(batch, events).map_err(StageError::Mapper)?;
    let v = call_unit(&p10.deletion, ctx, host.as_ref(), env)
        .map_err(|e| org_err("u9-deletion", e))?;
    let plan = v.get("propagation").cloned().unwrap_or(Value::Null);
    let out: Batch = serde_json::from_value(v)
        .map_err(|e| StageError::Json(format!("u9 output is not a Batch: {e}")))?;
    Ok((out, plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::create_test_db;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("etl_stage_flow_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_host(run_dir: &PathBuf) -> Arc<Host> {
        organelle_core_adapter::build_host(run_dir).expect("build host")
    }

    fn test_config(db_path: PathBuf, run_id: &str) -> StageConfig {
        StageConfig {
            db_path,
            run_id: run_id.to_string(),
            ..StageConfig::default()
        }
    }

    fn sample_items(n: usize) -> Vec<StageItem> {
        (0..n)
            .map(|i| StageItem {
                embedding: Embedding {
                    chunk_id: format!("c{}", i + 1),
                    vector_id: format!("m/nvidia/passage/float32:c{}", i + 1),
                    dimensions: 3,
                    vector: vec![0.1 * (i as f32 + 1.0), 0.2, 0.3],
                },
                text: format!("chunk number {} searchable text zebra", i + 1),
                source_id: "s1".to_string(),
                source_hash: "a".repeat(64),
            })
            .collect()
    }

    fn row_count(db_path: &PathBuf, table: &str) -> i64 {
        let conn = rusqlite::Connection::open(db_path).unwrap();
        conn.query_row(
            &format!("SELECT COUNT(*) FROM {table}"),
            [],
            |r| r.get(0),
        )
        .unwrap()
    }

    #[test]
    fn temp_db_end_to_end() {
        let dir = unique_temp_dir("e2e");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, true).unwrap();
        drop(db);
        let host = test_host(&dir);
        let items = sample_items(3);
        let run = run_stage(
            &host,
            &test_config(db_path.clone(), "run-stage-1"),
            &organelle_core_adapter::flow_context(),
            &items,
        )
        .expect("flow runs");
        assert_eq!(run.items_in, 3);
        assert_eq!(run.outcomes.len(), 3);
        assert!(run.unchanged_skipped.is_empty());
        assert!(run.accounting_holds());
        assert!(run.receipt.verify(), "run receipt verifies");
        assert_eq!(run.receipt.receipts.len(), 5);
        assert!(!run.dry_run);
        assert_eq!(run.write_counts.embeddings_upserted, 3);
        assert_eq!(run.write_counts.fts_inserted, 3);
        assert_eq!(run.write_counts.fts_mappings_inserted, 3);
        assert_eq!(run.write_counts.fts_deleted, 0);
        for o in &run.outcomes {
            assert_eq!(o.batch.stage, Stage::Published);
            assert!(!o.log_id.is_empty(), "structured log attached");
            assert_eq!(o.reconciliation["ok"], true, "u7 ran with real sets");
            assert_eq!(o.reconciliation["chunk_count"], 3);
        }
        // Rows are really in the DB.
        assert_eq!(row_count(&db_path, "embeddings"), 3);
        assert_eq!(row_count(&db_path, "fulltext"), 3);
        assert_eq!(row_count(&db_path, "fts_source_rows"), 3);
        // Vectors read back exactly (through the StageDb method —
        // the raw read_vector free fn is private to db.rs since D7).
        let conn = rusqlite::Connection::open(&db_path).unwrap();
        let db = StageDb::open(&db_path, false).unwrap();
        let v = db
            .read_vector("c1", "nvidia/nemotron-3.5-embed-1b", "nemotron-3.5-embed-1b/passage/float32")
            .unwrap()
            .unwrap();
        assert_eq!(v, vec![0.1f32, 0.2, 0.3]);
        drop(db);
        // FTS search finds the text.
        let found: Vec<String> = {
            let mut stmt = conn
                .prepare("SELECT chunk_id FROM fulltext WHERE fulltext MATCH 'zebra'")
                .unwrap();
            stmt.query_map([], |r| r.get::<_, String>(0))
                .unwrap()
                .map(|r| r.unwrap())
                .collect()
        };
        assert_eq!(found.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn double_stage_is_idempotent() {
        let dir = unique_temp_dir("double");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, false).unwrap();
        drop(db);
        let host = test_host(&dir);
        let ctx = organelle_core_adapter::flow_context();
        let items = sample_items(3);
        let run1 = run_stage(&host, &test_config(db_path.clone(), "run-dbl-1"), &ctx, &items)
            .expect("first run");
        assert_eq!(run1.outcomes.len(), 3);
        let run2 = run_stage(&host, &test_config(db_path.clone(), "run-dbl-2"), &ctx, &items)
            .expect("second run");
        assert_eq!(run2.outcomes.len(), 0);
        assert_eq!(run2.unchanged_skipped.len(), 3);
        assert_eq!(run2.write_counts.embeddings_upserted, 0);
        assert!(run2.accounting_holds());
        assert!(run2.receipt.verify());
        assert_eq!(row_count(&db_path, "embeddings"), 3, "no duplicate rows");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn changed_source_hash_re_stages_only_that_chunk() {
        let dir = unique_temp_dir("changed");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, false).unwrap();
        drop(db);
        let host = test_host(&dir);
        let ctx = organelle_core_adapter::flow_context();
        let items = sample_items(3);
        run_stage(&host, &test_config(db_path.clone(), "run-chg-1"), &ctx, &items)
            .expect("first run");
        let mut items2 = sample_items(3);
        items2[1].source_hash = "b".repeat(64);
        items2[1].text = "chunk number 2 CHANGED text zebra".to_string();
        let run2 = run_stage(&host, &test_config(db_path.clone(), "run-chg-2"), &ctx, &items2)
            .expect("second run");
        assert_eq!(run2.outcomes.len(), 1);
        assert_eq!(run2.outcomes[0].chunk_id, "c2");
        assert_eq!(run2.unchanged_skipped.len(), 2);
        assert_eq!(run2.write_counts.fts_deleted, 1, "old FTS row replaced");
        assert_eq!(row_count(&db_path, "fulltext"), 3, "still one row per chunk");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn over_limit_aborts_before_any_write() {
        let dir = unique_temp_dir("limit");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, false).unwrap();
        drop(db);
        let host = test_host(&dir);
        let items = sample_items(3);
        let mut cfg = test_config(db_path.clone(), "run-lim-1");
        cfg.max_items = 2;
        let err = run_stage(&host, &cfg, &organelle_core_adapter::flow_context(), &items).unwrap_err();
        assert!(matches!(err, StageError::OverLimit { .. }), "{err}");
        assert_eq!(row_count(&db_path, "embeddings"), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_chunk_ids_abort_before_any_write() {
        let dir = unique_temp_dir("dupe");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, false).unwrap();
        drop(db);
        let host = test_host(&dir);
        let mut items = sample_items(2);
        items[1].embedding.chunk_id = items[0].embedding.chunk_id.clone();
        let err = run_stage(
            &host,
            &test_config(db_path.clone(), "run-dupe-1"),
            &organelle_core_adapter::flow_context(),
            &items,
        )
        .unwrap_err();
        assert!(matches!(err, StageError::DuplicateChunkId(_)), "{err}");
        assert_eq!(row_count(&db_path, "embeddings"), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dry_run_writes_in_txn_then_rolls_back() {
        let dir = unique_temp_dir("dryrun");
        let db_path = dir.join("t.sqlite");
        let db = create_test_db(&db_path, false).unwrap();
        drop(db);
        let host = test_host(&dir);
        let items = sample_items(3);
        let mut cfg = test_config(db_path.clone(), "run-dry-1");
        cfg.dry_run = true;
        cfg.wal_mode = false;
        let run = run_stage(&host, &cfg, &organelle_core_adapter::flow_context(), &items)
            .expect("dry run completes");
        assert!(run.dry_run);
        assert_eq!(run.outcomes.len(), 3);
        assert_eq!(run.write_counts.embeddings_upserted, 3, "in-txn counts reported");
        assert!(run.receipt.verify());
        assert_eq!(row_count(&db_path, "embeddings"), 0, "zero net writes");
        assert_eq!(row_count(&db_path, "fulltext"), 0);
        assert_eq!(row_count(&db_path, "fts_source_rows"), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn canonical_db_is_refused_by_the_flow() {
        let dir = unique_temp_dir("canon");
        let host = test_host(&dir);
        let home = std::env::var("HOME").unwrap();
        let canon = PathBuf::from(home)
            .join("workspace/drive-archive-embed/extracted/drive-run/state.sqlite");
        let items = sample_items(1);
        let err = run_stage(
            &host,
            &test_config(canon, "run-canon-1"),
            &organelle_core_adapter::flow_context(),
            &items,
        )
        .unwrap_err();
        assert!(
            matches!(err, StageError::Db(DbError::CanonicalDb(_)) | StageError::Db(DbError::MissingDb(_))),
            "{err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_input_seals_an_empty_receipt_without_opening_the_db() {
        let dir = unique_temp_dir("empty");
        let host = test_host(&dir);
        // Deliberately nonexistent DB path: an empty run must not open it.
        let run = run_stage(
            &host,
            &test_config(dir.join("does-not-exist.sqlite"), "run-empty-1"),
            &organelle_core_adapter::flow_context(),
            &[],
        )
        .expect("empty run completes");
        assert_eq!(run.items_in, 0);
        assert!(run.accounting_holds());
        assert!(run.receipt.verify());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn published_check_is_a_typed_error_not_a_panic() {
        // C9: the u3-publication stage check was a debug_assert_eq!.
        let published = Batch {
            batch_id: "b1".into(),
            stage: Stage::Published,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        assert!(require_published(&published).is_ok());
        let validated = Batch { stage: Stage::Validated, ..published };
        let e = require_published(&validated).unwrap_err();
        assert!(matches!(e, StageError::Json(_)), "{e:?}");
        assert!(e.to_string().contains("expected Published"), "{e}");
    }

    #[test]
    fn plan_invalidation_splits_by_changed_source() {
        let dir = unique_temp_dir("inval");
        let host = test_host(&dir);
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Validated,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let artifacts = vec![
            ArtifactRef { kind: "chunk".into(), id: "c1".into(), source_id: "s1".into() },
            ArtifactRef { kind: "embedding".into(), id: "v1".into(), source_id: "s1".into() },
            ArtifactRef { kind: "chunk".into(), id: "c2".into(), source_id: "s2".into() },
        ];
        let (out, plan) = plan_invalidation(
            &host,
            &organelle_core_adapter::flow_context(),
            &batch,
            &["s1".to_string()],
            &artifacts,
        )
        .expect("plan builds");
        assert_eq!(plan["invalidated"].as_array().unwrap().len(), 2);
        assert_eq!(plan["retained"].as_array().unwrap().len(), 1);
        assert_eq!(out.batch_id, "b1", "batch identity preserved");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_deletion_covers_all_stores() {
        let dir = unique_temp_dir("del");
        let host = test_host(&dir);
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Published,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let events = vec![DeletionEvent {
            source_id: "s1".into(),
            chunk_ids: vec!["c2".into(), "c1".into()],
            triple_keys: vec!["t1".into()],
            vector_ids: vec!["v1".into()],
            index_keys: vec!["i1".into()],
        }];
        let (out, plan) = plan_deletion(&host, &organelle_core_adapter::flow_context(), &batch, &events)
            .expect("plan builds");
        assert_eq!(plan["source_id"], "s1");
        assert_eq!(plan["chunk_ids"], serde_json::json!(["c1", "c2"]));
        assert_eq!(plan["store_order"].as_array().unwrap().len(), 5);
        assert_eq!(out.stage, Stage::Published);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// DRY-RUN PROOF against the REAL working DB copy (ignored: run
    /// explicitly with `cargo test -p etl-stage -- --ignored dry_run`).
    /// Reads 3 real chunks + their stored source_hashes (read-only),
    /// runs the full stage flow in dry-run mode (writes in-txn,
    /// verifies via u7 read-back, rolls back), and proves ZERO net
    /// writes with targeted read-only checks (table counts + the 3
    /// rows' dimensions/source_hash, all indexed lookups — NOT a
    /// whole-file hash: the DB is 6.9 GB and a debug-mode sha256 of it
    /// takes ~5 minutes per pass). Rollback atomicity is SQLite's own
    /// guarantee; the temp-DB dry-run test proves it zeroes all three
    /// tables including FTS. Never writes the canonical DB; never
    /// flips the journal mode.
    #[test]
    #[ignore]
    fn dry_run_against_working_copy() {
        use rusqlite::OpenFlags;
        let home = std::env::var("HOME").unwrap();
        let db_path = PathBuf::from(&home)
            .join("workspace/drive-archive-embed/work/state-2026-11-18.sqlite");
        assert!(db_path.is_file(), "working copy must exist: {}", db_path.display());

        // Baseline state (read-only, indexed lookups only).
        let baseline = |p: &PathBuf| -> (i64, i64, Vec<(String, i64, String)>) {
            let ro =
                rusqlite::Connection::open_with_flags(p, OpenFlags::SQLITE_OPEN_READ_ONLY)
                    .unwrap();
            let emb_n: i64 =
                ro.query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0)).unwrap();
            let map_n: i64 =
                ro.query_row("SELECT COUNT(*) FROM fts_source_rows", [], |r| r.get(0)).unwrap();
            let rows: Vec<(String, i64, String)> = {
                let mut stmt = ro
                    .prepare(
                        "SELECT c.id, e.dimensions, e.source_hash \
                         FROM chunks c JOIN embeddings e ON e.chunk_id = c.id \
                         LIMIT 3",
                    )
                    .unwrap();
                let mapped = stmt
                    .query_map([], |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, i64>(1)?,
                            r.get::<_, String>(2)?,
                        ))
                    })
                    .unwrap();
                mapped.map(|r| r.unwrap()).collect()
            };
            (emb_n, map_n, rows)
        };
        let (emb_before, map_before, probe) = baseline(&db_path);
        assert_eq!(probe.len(), 3, "expected 3 real embedded chunks");
        assert!(
            probe.iter().all(|(_, d, _)| *d == 2048),
            "probe rows must be production 2048-dim: {probe:?}"
        );

        // The 3 chunks' text + source ids (read-only).
        let ro = rusqlite::Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let mut items: Vec<StageItem> = Vec::new();
        for (chunk_id, _, _) in &probe {
            let (source_id, text): (String, String) = ro
                .query_row(
                    "SELECT source_id, text FROM chunks WHERE id = ?1",
                    [chunk_id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            items.push(StageItem {
                embedding: Embedding {
                    chunk_id: chunk_id.clone(),
                    vector_id: format!("dry-run-test/nvidia/passage/float32:{chunk_id}"),
                    dimensions: 4,
                    // Deterministic small test vectors (rolled back;
                    // never persisted).
                    vector: vec![0.01, -0.02, 0.03, -0.04],
                },
                text,
                source_id,
                // Deliberately NOT the stored hash: change detection
                // must see these as CHANGED so the write path actually
                // executes (in-txn, then rolled back). Passing the
                // stored hash would skip all three as unchanged and
                // prove nothing about writes.
                source_hash: "f".repeat(64),
            });
        }
        drop(ro);

        let dir = unique_temp_dir("workdry");
        let host = test_host(&dir);
        let mut cfg = test_config(db_path.clone(), "run-work-dry-1");
        cfg.dry_run = true;
        cfg.wal_mode = false;
        let run = run_stage(&host, &cfg, &organelle_core_adapter::flow_context(), &items)
            .expect("dry run against working copy completes");
        assert!(run.dry_run);
        assert_eq!(run.outcomes.len(), 3);
        assert_eq!(run.write_counts.embeddings_upserted, 3);
        assert_eq!(run.write_counts.fts_inserted, 3);
        assert_eq!(run.write_counts.fts_mappings_inserted, 3);
        // The 3 chunks had ≥1 FTS row each (the corpus averages ~3
        // FTS rows per chunk); every deleted row's mapping goes with
        // it, 1:1.
        assert!(run.write_counts.fts_deleted >= 3, "old FTS rows replaced in-txn");
        assert_eq!(
            run.write_counts.fts_deleted, run.write_counts.fts_mappings_deleted,
            "each deleted FTS row loses exactly one mapping"
        );
        assert!(run.receipt.verify());

        // ZERO net writes: counts + probe rows identical afterwards.
        let (emb_after, map_after, probe_after) = baseline(&db_path);
        assert_eq!(emb_before, emb_after, "embeddings count unchanged");
        assert_eq!(map_before, map_after, "fts_source_rows count unchanged");
        assert_eq!(probe, probe_after, "probe rows (dims + source_hash) unchanged");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_stage_errors() -> Vec<StageError> {
        vec![
            StageError::Organelle { unit: "u1", detail: "boom".to_string() },
            StageError::Db(DbError::Io("io boom".to_string())),
            StageError::CheckFailed("check boom".to_string()),
            StageError::ConsistencyFailed("consistency boom".to_string()),
            StageError::DuplicateChunkId("chunk-1".to_string()),
            StageError::OverLimit { items: 11, max: 10 },
            StageError::Health("health boom".to_string()),
            StageError::Mapper("mapper boom".to_string()),
            StageError::Json("json boom".to_string()),
        ]
    }

    #[test]
    fn stage_error_suggestion_present() {
        for e in all_stage_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn stage_error_display_has_fix() {
        for e in all_stage_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
