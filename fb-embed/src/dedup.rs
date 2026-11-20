//! Queue dedup at ingest: content-hash grouping + claim/complete/lease
//! over the pinned [`DedupStage`] trait, backed by rusqlite.
//!
//! Built 2026-11-20 by the Pattern-10X P5 integration lane (D-P5-4) from
//! the P6 v2.1 factory assembly units u2–u5 (62/62 tests), line for line
//! where the trait permits. Home: `fb-embed/src/dedup.rs` on chimney-10x
//! (D-P5-2). The trait's only consumer is fb-embed (ingest path + drain
//! run); BOOT Step 7 owns the integration + drain execution on the
//! working DB.
//!
//! Scope — this is NOT the loader's dedup. `etl-load-embeddings/src/
//! dedup.rs` (FB8/FB9) decides cross-model chunk_id winner selection at
//! load; `etl-duck/src/dedup.rs` is the same decision in SQL; `etl-epic/
//! src/dedup.rs` dedups triples. This module decides only which
//! content-hash groups still need an embedding call, who owns the claim,
//! and when a claim is dead — the queue side, not the load side.
//!
//! Pinned decisions carried here:
//! - WAL-YES: [`open_connection`] verifies `journal_mode == 'wal'` and
//!   fails fast otherwise (no delete-mode fallback). An in-memory DB
//!   reports journal mode `memory`, so it is refused — WAL is a
//!   file-DB property. A file DB in delete mode is *converted* to WAL
//!   by the PRAGMA (that is the mechanism); the refusal case is a DB
//!   that cannot be WAL at all.
//! - A7b option-2: per-model drain state. [`drain_batch`] excludes
//!   chunks with a `model_pass_state` row for that (model, config),
//!   so each model pass drains only what it has not already decided.
//! - Lease 10 min ([`LEASE_SECONDS`] = 600, D-P5-6 confirmed).
//! - The 6-method [`DedupStage`] trait is pinned verbatim from
//!   WO-LAND-p5-composed.txt (supersedes WO-ORG-p6's 5-method trait +
//!   unit-4 note). Do not change a parameter, a return type, or a
//!   method name. Do NOT copy the p5-composed assembly's module-local
//!   traits (u3: 7-method key-based trait; u5: 5-method trait with
//!   ClaimResult) — those diverged from the pinned trait.
//!
//! Semantic notes where v2.1 and the pinned trait meet:
//! - The pinned [`Claim`] has no `Dead` variant (v2.1 u3 had one). A
//!   dead row (failed at max attempts) maps to `OwnedElsewhere`: the
//!   driver skips it without an embed call, which is the correct
//!   outcome for a task that will never embed.
//! - `claim` JUDGES expiry (D-P5-7, 2026-11-20 — MemRegistry semantics
//!   win): a `claimed` row whose lease has expired (`lease_until <=
//!   now`) is reclaimable inside `claim` itself (returns `Ours` with a
//!   fresh 10-min lease). Leases exist to be reclaimed; waiting on the
//!   sweeper adds latency plus a stuck-forever mode if it never runs.
//!   This closes the KNOWN FORK recorded by the P5 integration lane:
//!   v2.1 u3 never judged expiry, the p5-composed MemRegistry did, and
//!   the coordinator ruled the MemRegistry side wins. A live lease
//!   stays `OwnedElsewhere`; the sweeper still expires stale claims
//!   ([`sweep_expired`] moves them to `expired`).
//! - [`sweep_expired`] sets state `expired` (v2.1 u5), not `failed`:
//!   the registry DDL carries `expired` as a first-class state and
//!   [`RegistryStats`] counts it.
//! - A reclaim never changes `rep_chunk_id`: the registry rep wins
//!   over the task rep (v2.1 u3, pinned by its test).
//!
//! No DB is opened by this module except through [`open_connection`]
//! (WAL-verified) or a caller-supplied [`Connection`]. The drain
//! queries reference the working-DB tables (`chunks`,
//! `embedding_queue`, `embeddings`, `model_pass_state`); the stage
//! never touches the canonical DB — BOOT Step 7 owns that gate.

use rusqlite::{Connection, Transaction, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use thiserror::Error;

/// Errors from the dedup stage. One definition for the whole module —
/// v2.1 u2–u5 each vendored an identical copy; the landing dedupes them.
#[derive(Debug, Error)]
pub enum DedupError {
    #[error("sqlite: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("config is empty after trimming, cannot canonicalize: {0}")]
    BadConfig(String),
    #[error("chunk {0} has no sha256 (schema invariant broken)")]
    MissingHash(String),
    #[error("claim lost under worker {0} (swept or completed by another worker)")]
    ClaimLost(String),
    #[error("registry invariant violated: {0}")]
    Invariant(String),
}

/// Claim lease duration in seconds. PINNED: 600 (10 min, D-P5-6).
pub const LEASE_SECONDS: i64 = 600;
/// SQLite busy timeout for stage connections.
pub const BUSY_TIMEOUT_MS: i64 = 30_000;
/// Max registry attempts before a hash dead-letters.
pub const MAX_REGISTRY_ATTEMPTS: i64 = 3;
/// Heartbeat interval in seconds (lease renewal cadence).
pub const HEARTBEAT_SECS: u64 = 60;
/// Max characters of an error message stored in `last_error`.
pub const MAX_ERROR_CHARS: usize = 500;

// ---------------------------------------------------------------------------
// Canonicalization (v2.1 u2/u5, identical in both)
// ---------------------------------------------------------------------------

pub fn canonical_model(model: &str) -> String {
    model.trim().to_lowercase()
}

pub fn canonical_config(config: &str) -> Result<String, DedupError> {
    let trimmed = config.trim();
    if trimmed.is_empty() {
        return Err(DedupError::BadConfig(config.to_string()));
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(v) => serde_json::to_string(&v).map_err(|_| DedupError::BadConfig(config.to_string())),
        Err(_) => Ok(trimmed.to_string()),
    }
}

pub fn canonical_key(model: &str, config: &str) -> Result<(String, String), DedupError> {
    Ok((canonical_model(model), canonical_config(config)?))
}

// ---------------------------------------------------------------------------
// Time helpers (v2.1 u3/u4/u5, identical in all three; std-only, no chrono)
// ---------------------------------------------------------------------------

pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn iso_from_unix(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

pub fn now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    iso_from_unix(secs)
}

pub fn unix_from_iso(iso: &str) -> Result<i64, DedupError> {
    let b = iso.as_bytes();
    if b.len() != 20
        || b[4] != b'-'
        || b[7] != b'-'
        || b[10] != b'T'
        || b[13] != b':'
        || b[16] != b':'
        || b[19] != b'Z'
    {
        return Err(DedupError::BadConfig(format!("bad ISO timestamp: {iso}")));
    }
    for &i in &[0usize, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18] {
        if !b[i].is_ascii_digit() {
            return Err(DedupError::BadConfig(format!("bad ISO timestamp: {iso}")));
        }
    }
    let num = |i: usize, n: usize| -> Result<i64, DedupError> {
        iso[i..i + n]
            .parse::<i64>()
            .map_err(|_| DedupError::BadConfig(format!("bad ISO timestamp: {iso}")))
    };
    let (y, mo, d) = (num(0, 4)?, num(5, 2)?, num(8, 2)?);
    let (h, mi, s) = (num(11, 2)?, num(14, 2)?, num(17, 2)?);
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 59 {
        return Err(DedupError::BadConfig(format!("bad ISO timestamp: {iso}")));
    }
    let y_adj = if mo <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400;
    let mp = if mo > 2 { mo - 3 } else { mo + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Ok(days * 86400 + h * 3600 + mi * 60 + s)
}

pub fn add_seconds_iso(iso: &str, seconds: i64) -> Result<String, DedupError> {
    Ok(iso_from_unix(unix_from_iso(iso)? + seconds))
}

// ---------------------------------------------------------------------------
// Pinned types + trait (WO-LAND-p5-composed.txt unit 2, verbatim)
// ---------------------------------------------------------------------------

/// One chunk drained for a model pass: its id plus its content hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkRef {
    pub chunk_id: String,
    pub content_sha256: String,
}

/// One unit of embed work: all chunks sharing a content hash, with the
/// representative chunk whose vector the rest fan out from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedTask {
    pub content_sha256: String,
    pub rep_chunk_id: String,
    pub members: Vec<String>,
}

/// Outcome of a claim. PINNED: exactly these three variants.
/// (v2.1 u3 had a fourth, `Dead`; the pinned trait drops it — a dead
/// row maps to `OwnedElsewhere`, see the module docs.)
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Claim {
    Embedded { rep_chunk_id: String },
    Ours,
    OwnedElsewhere,
}

/// Registry row counts for one (model, config) pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegistryStats {
    pub claimed: usize,
    pub embedded: usize,
    pub failed: usize,
    pub expired: usize,
}

/// The dedup seam. PINNED — six methods, verbatim signatures from
/// WO-LAND-p5-composed.txt. The Wave-2 rusqlite stage
/// ([`RusqliteDedupStage`]) and the Composed in-memory stage both
/// implement this exact trait; do not change a parameter, a return
/// type, or a method name.
pub trait DedupStage {
    fn claim(
        &mut self,
        task: &EmbedTask,
        model: &str,
        config: &str,
        now_iso: &str,
    ) -> Result<Claim, DedupError>;
    fn complete(
        &mut self,
        task: &EmbedTask,
        model: &str,
        config: &str,
    ) -> Result<(), DedupError>;
    fn resolve(
        &self,
        chunk_id: &str,
        model: &str,
        config: &str,
    ) -> Result<Option<String>, DedupError>;
    fn sweep_expired(&mut self, now_iso: &str) -> Result<usize, DedupError>;
    fn set_failed(
        &mut self,
        content_sha256: &str,
        model: &str,
        config: &str,
        reason: &str,
    ) -> Result<(), DedupError>;
    fn stats(&self, model: &str, config: &str) -> Result<RegistryStats, DedupError>;
}

// ---------------------------------------------------------------------------
// Store: DDL + drain + connection (v2.1 u2)
// ---------------------------------------------------------------------------

/// Registry schema: `dedup_registry` (one row per content-hash group per
/// model/config), `chunk_embedding_map` (chunk -> rep fan-out), and
/// `model_pass_state` (A7b option-2 per-model drain state).
pub const DDL: &str = "CREATE TABLE IF NOT EXISTS dedup_registry (content_sha256 TEXT NOT NULL, model TEXT NOT NULL, config TEXT NOT NULL, rep_chunk_id TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('claimed','embedded','failed','expired','dead')), worker_id TEXT, claimed_at TEXT NOT NULL, lease_until TEXT, last_heartbeat TEXT, attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT, last_attempt_at TEXT, PRIMARY KEY (content_sha256, model, config)); CREATE INDEX IF NOT EXISTS dedup_registry_sweep ON dedup_registry (state, lease_until); CREATE TABLE IF NOT EXISTS chunk_embedding_map (chunk_id TEXT NOT NULL, content_sha256 TEXT NOT NULL, model TEXT NOT NULL, config TEXT NOT NULL, rep_chunk_id TEXT NOT NULL, PRIMARY KEY (chunk_id, model, config)); CREATE INDEX IF NOT EXISTS chunk_embedding_map_hash ON chunk_embedding_map (content_sha256, model, config); CREATE TABLE IF NOT EXISTS model_pass_state (chunk_id TEXT NOT NULL, model TEXT NOT NULL, config TEXT NOT NULL, state TEXT NOT NULL CHECK (state IN ('embedded','failed','dead','skipped')), reason TEXT, updated_at TEXT NOT NULL, PRIMARY KEY (chunk_id, model, config));";

/// Drain query (A7b option-2): chunks on the queue that this model pass
/// has not decided yet. `?1` model, `?2` config, `?3` limit.
pub const DRAIN_SQL: &str = "SELECT c.id, c.sha256 FROM chunks c JOIN embedding_queue q ON q.chunk_id = c.id LEFT JOIN model_pass_state m ON m.chunk_id = c.id AND m.model = ?1 AND m.config = ?2 WHERE q.state <> 'skipped' AND m.chunk_id IS NULL ORDER BY c.id LIMIT ?3";

/// Cursor variant of [`DRAIN_SQL`]: `?4` is the last chunk id drained.
pub const DRAIN_SQL_CURSOR: &str = "SELECT c.id, c.sha256 FROM chunks c JOIN embedding_queue q ON q.chunk_id = c.id LEFT JOIN model_pass_state m ON m.chunk_id = c.id AND m.model = ?1 AND m.config = ?2 WHERE q.state <> 'skipped' AND m.chunk_id IS NULL AND c.id > ?4 ORDER BY c.id LIMIT ?3";

/// Open a stage connection. WAL-YES: sets a 30s busy timeout, then
/// requires `journal_mode == 'wal'`, failing fast otherwise. There is
/// no delete-mode fallback. In-memory DBs are refused (their journal
/// mode is `memory`, never `wal`).
pub fn open_connection(path: &str) -> Result<Connection, DedupError> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_millis(BUSY_TIMEOUT_MS as u64))?;
    let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
    if mode != "wal" {
        return Err(DedupError::Invariant(format!(
            "journal_mode WAL refused (got '{mode}')"
        )));
    }
    Ok(conn)
}

/// Open an IMMEDIATE writer transaction (write lock acquired up front,
/// so contending writers serialize instead of failing on commit).
pub fn writer_tx(conn: &mut Connection) -> Result<Transaction<'_>, DedupError> {
    Ok(conn.transaction_with_behavior(TransactionBehavior::Immediate)?)
}

/// Drain up to `limit` undecided chunks for a model pass, optionally
/// resuming after `after` (exclusive cursor on chunk id). Keys are
/// canonicalized at entry.
pub fn drain_batch(
    conn: &Connection,
    model: &str,
    config: &str,
    limit: usize,
    after: Option<&str>,
) -> Result<Vec<ChunkRef>, DedupError> {
    let (model_c, config_c) = canonical_key(model, config)?;
    let limit_i64 = limit as i64;

    let sql = if after.is_some() {
        DRAIN_SQL_CURSOR
    } else {
        DRAIN_SQL
    };

    let mut stmt = conn.prepare(sql)?;
    let map_fn = |row: &rusqlite::Row<'_>| -> Result<ChunkRef, rusqlite::Error> {
        Ok(ChunkRef {
            chunk_id: row.get(0)?,
            content_sha256: row.get(1)?,
        })
    };

    let rows = if let Some(after_val) = after {
        stmt.query_map(rusqlite::params![model_c, config_c, limit_i64, after_val], map_fn)?
    } else {
        stmt.query_map(rusqlite::params![model_c, config_c, limit_i64], map_fn)?
    };

    let mut results = Vec::new();
    for row in rows {
        results.push(row?);
    }
    Ok(results)
}

// ---------------------------------------------------------------------------
// Claim (v2.1 u3) — returns the PINNED 3-variant Claim
// ---------------------------------------------------------------------------

/// Read one registry row: (rep_chunk_id, state, worker_id, attempts).
pub fn read_registry(
    tx: &Transaction,
    hash: &str,
    model: &str,
    config: &str,
) -> Result<Option<(String, String, Option<String>, i64)>, DedupError> {
    let mut stmt = tx.prepare(
        "SELECT rep_chunk_id, state, worker_id, attempts FROM dedup_registry \
         WHERE content_sha256 = ?1 AND model = ?2 AND config = ?3",
    )?;
    let mut rows = stmt.query(rusqlite::params![hash, model, config])?;
    match rows.next()? {
        Some(row) => {
            let rep: String = row.get(0)?;
            let state: String = row.get(1)?;
            let worker: Option<String> = row.get(2)?;
            let attempts: i64 = row.get(3)?;
            Ok(Some((rep, state, worker, attempts)))
        }
        None => Ok(None),
    }
}

/// Read one registry row's `lease_until`: `None` when the row is
/// absent or the lease is NULL. Used by [`handle_existing`] to judge
/// expiry on `claimed` rows (D-P5-7).
fn read_lease_until(
    tx: &Transaction,
    hash: &str,
    model: &str,
    config: &str,
) -> Result<Option<String>, DedupError> {
    let mut stmt = tx.prepare(
        "SELECT lease_until FROM dedup_registry \
         WHERE content_sha256 = ?1 AND model = ?2 AND config = ?3",
    )?;
    let mut rows = stmt.query(rusqlite::params![hash, model, config])?;
    match rows.next()? {
        Some(row) => {
            let lease: Option<String> = row.get(0)?;
            Ok(lease)
        }
        None => Ok(None),
    }
}

/// Claim a task at the current time. See [`claim_at`].
pub fn claim(
    tx: &Transaction,
    task: &EmbedTask,
    model: &str,
    config: &str,
    worker_id: &str,
) -> Result<Claim, DedupError> {
    claim_at(tx, task, model, config, worker_id, &now_iso())
}

/// Claim a task at an explicit `now` (the trait passes `now_iso` for
/// test determinism). Claim JUDGES expiry (D-P5-7): a `claimed` row
/// with an expired lease (`lease_until <= now`) is reclaimable here
/// (returns `Ours` with a fresh lease); a live lease stays
/// `OwnedElsewhere`. `failed` (under max attempts) and `expired`
/// rows are reclaimable too. A reclaim never changes `rep_chunk_id`.
pub fn claim_at(
    tx: &Transaction,
    task: &EmbedTask,
    model: &str,
    config: &str,
    worker_id: &str,
    now: &str,
) -> Result<Claim, DedupError> {
    let lease_until = add_seconds_iso(now, LEASE_SECONDS)?;

    if let Some((rep, state, _worker, attempts)) =
        read_registry(tx, &task.content_sha256, model, config)?
    {
        return handle_existing(
            tx,
            task,
            model,
            config,
            worker_id,
            now,
            &lease_until,
            rep,
            state,
            attempts,
        );
    }

    tx.execute(
        "INSERT INTO dedup_registry \
         (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
         VALUES (?1, ?2, ?3, ?4, 'claimed', ?5, ?6, ?7, ?6, 0) \
         ON CONFLICT (content_sha256, model, config) DO NOTHING",
        rusqlite::params![
            task.content_sha256,
            model,
            config,
            task.rep_chunk_id,
            worker_id,
            now,
            lease_until
        ],
    )?;

    match read_registry(tx, &task.content_sha256, model, config)? {
        Some((rep, state, worker, attempts)) => {
            if state == "claimed" && worker.as_deref() == Some(worker_id) {
                Ok(Claim::Ours)
            } else {
                handle_existing(
                    tx,
                    task,
                    model,
                    config,
                    worker_id,
                    now,
                    &lease_until,
                    rep,
                    state,
                    attempts,
                )
            }
        }
        None => Err(DedupError::Invariant(format!(
            "row absent after insert for hash {}",
            task.content_sha256
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_existing(
    tx: &Transaction,
    task: &EmbedTask,
    model: &str,
    config: &str,
    worker_id: &str,
    now: &str,
    lease_until: &str,
    rep: String,
    state: String,
    attempts: i64,
) -> Result<Claim, DedupError> {
    match state.as_str() {
        "embedded" => Ok(Claim::Embedded { rep_chunk_id: rep }),
        "claimed" => {
            // D-P5-7 (MemRegistry semantics win): claim judges expiry.
            // A claimed row whose lease has expired (lease_until <=
            // now, ISO strings compare lexicographically) is
            // reclaimable here — no waiting on the sweeper. A live
            // lease stays OwnedElsewhere. A NULL lease cannot be
            // judged expired, so it stays OwnedElsewhere too.
            match read_lease_until(tx, &task.content_sha256, model, config)? {
                Some(lease) if lease.as_str() <= now => {
                    try_reclaim(tx, task, model, config, worker_id, now, lease_until)
                }
                _ => Ok(Claim::OwnedElsewhere),
            }
        }
        "failed" => {
            if attempts < MAX_REGISTRY_ATTEMPTS {
                try_reclaim(tx, task, model, config, worker_id, now, lease_until)
            } else {
                eprintln!(
                    "dedup invariant: failed row at attempts={} >= MAX for hash {}",
                    attempts, task.content_sha256
                );
                // Pinned Claim has no Dead variant: a dead task is one
                // no worker may claim again, so it reads as owned
                // elsewhere (the driver skips it without an embed call).
                Ok(Claim::OwnedElsewhere)
            }
        }
        "expired" => try_reclaim(tx, task, model, config, worker_id, now, lease_until),
        "dead" => Ok(Claim::OwnedElsewhere),
        other => Err(DedupError::Invariant(format!(
            "unknown registry state: {other}"
        ))),
    }
}

/// Compare-and-swap reclaim of a `failed` (under max attempts),
/// `expired`, or `claimed`-with-expired-lease row (D-P5-7: claim
/// judges expiry). The UPDATE's WHERE clause is the guard: exactly one
/// contender wins, losers re-read and get the current outcome. The
/// expired-lease disjunct re-checks `lease_until <= now` inside the
/// UPDATE, so a concurrent renewal between the read and the write
/// cannot steal a live lease.
pub fn try_reclaim(
    tx: &Transaction,
    task: &EmbedTask,
    model: &str,
    config: &str,
    worker_id: &str,
    now: &str,
    lease_until: &str,
) -> Result<Claim, DedupError> {
    let changed = tx.execute(
        "UPDATE dedup_registry \
         SET state='claimed', worker_id=?1, claimed_at=?2, lease_until=?3, last_heartbeat=?2 \
         WHERE content_sha256=?4 AND model=?5 AND config=?6 \
         AND ((state='failed' AND attempts < ?7) OR state='expired' \
         OR (state='claimed' AND lease_until IS NOT NULL AND lease_until <= ?2))",
        rusqlite::params![
            worker_id,
            now,
            lease_until,
            task.content_sha256,
            model,
            config,
            MAX_REGISTRY_ATTEMPTS
        ],
    )?;

    if changed == 1 {
        match read_registry(tx, &task.content_sha256, model, config)? {
            Some((_rep, _state, _worker, _attempts)) => Ok(Claim::Ours),
            None => Err(DedupError::Invariant(format!(
                "row absent after reclaim for hash {}",
                task.content_sha256
            ))),
        }
    } else {
        match read_registry(tx, &task.content_sha256, model, config)? {
            Some((rep, state, _worker, _attempts)) => {
                if state == "embedded" {
                    Ok(Claim::Embedded { rep_chunk_id: rep })
                } else {
                    Ok(Claim::OwnedElsewhere)
                }
            }
            None => Ok(Claim::OwnedElsewhere),
        }
    }
}

// ---------------------------------------------------------------------------
// Complete (v2.1 u4)
// ---------------------------------------------------------------------------

/// True when the rep chunk already has a stored vector for this
/// (model, config) — a reclaim that finds the vector adopts it instead
/// of re-embedding.
pub fn reclaim_embeddings_check(
    tx: &Transaction,
    rep_chunk_id: &str,
    model: &str,
    config: &str,
) -> Result<bool, DedupError> {
    let mut stmt =
        tx.prepare("SELECT 1 FROM embeddings WHERE chunk_id=?1 AND model=?2 AND config=?3")?;
    match stmt.query_row(rusqlite::params![rep_chunk_id, model, config], |_row| Ok(())) {
        Ok(()) => Ok(true),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(false),
        Err(e) => Err(DedupError::Sqlite(e)),
    }
}

/// Fan out one embedded rep to all its member chunks: map rows, per-model
/// pass state, and the queue transition (blocked -> embedded only — a
/// chunk already embedded by an earlier pass keeps its first config).
pub fn fan_out(
    tx: &Transaction,
    members: &[String],
    rep_chunk_id: &str,
    content_sha256: &str,
    model: &str,
    config: &str,
) -> Result<(), DedupError> {
    let now = now_iso();
    for member in members {
        tx.execute(
            "INSERT OR REPLACE INTO chunk_embedding_map (chunk_id, content_sha256, model, config, rep_chunk_id) VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![member, content_sha256, model, config, rep_chunk_id],
        )?;
        tx.execute(
            "INSERT OR REPLACE INTO model_pass_state (chunk_id, model, config, state, reason, updated_at) VALUES (?1, ?2, ?3, 'embedded', NULL, ?4)",
            rusqlite::params![member, model, config, now],
        )?;
        tx.execute(
            "UPDATE embedding_queue SET state='embedded', config=?1 WHERE chunk_id=?2 AND state='blocked'",
            rusqlite::params![config, member],
        )?;
    }
    Ok(())
}

/// Complete a claim: optionally store the rep's vector, flip the
/// registry row claimed -> embedded (only if WE hold the claim —
/// otherwise [`DedupError::ClaimLost`]), and fan out to all members.
/// One transaction at the caller.
pub fn complete(
    tx: &Transaction,
    task: &EmbedTask,
    rep_chunk_id: &str,
    model: &str,
    config: &str,
    worker_id: &str,
    vector: Option<&[u8]>,
) -> Result<(), DedupError> {
    if let Some(v) = vector {
        tx.execute(
            "INSERT INTO embeddings (chunk_id, model, config, vector) VALUES (?1, ?2, ?3, ?4) ON CONFLICT (chunk_id, model, config) DO NOTHING",
            rusqlite::params![rep_chunk_id, model, config, v],
        )?;
    }
    let changed = tx.execute(
        "UPDATE dedup_registry SET state='embedded', worker_id=NULL, lease_until=NULL WHERE content_sha256=?1 AND model=?2 AND config=?3 AND state='claimed' AND worker_id=?4",
        rusqlite::params![task.content_sha256, model, config, worker_id],
    )?;
    if changed == 0 {
        return Err(DedupError::ClaimLost(worker_id.to_string()));
    }
    fan_out(tx, &task.members, rep_chunk_id, &task.content_sha256, model, config)?;
    Ok(())
}

/// Mark members dead in `model_pass_state` only (the queue row is
/// untouched — a dead pass decision is not a queue transition).
pub fn mark_members_dead(
    tx: &Transaction,
    members: &[String],
    model: &str,
    config: &str,
    reason: &str,
) -> Result<(), DedupError> {
    let now = now_iso();
    for member in members {
        tx.execute(
            "INSERT OR REPLACE INTO model_pass_state (chunk_id, model, config, state, reason, updated_at) VALUES (?1, ?2, ?3, 'dead', ?4, ?5)",
            rusqlite::params![member, model, config, reason, now],
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Sweep + fail + heartbeat + resolve (v2.1 u5)
// ---------------------------------------------------------------------------

/// Expire stale claims at the current time. See [`sweep_expired_at`].
pub fn sweep_expired(tx: &Transaction) -> Result<usize, DedupError> {
    sweep_expired_at(tx, &now_iso())
}

/// Expire stale claims at an explicit `now` (the trait passes `now_iso`
/// for test determinism). A claim expires only when BOTH its lease has
/// passed AND its last heartbeat is older than two heartbeat intervals
/// — state alone never sweeps. Expired rows become reclaimable.
pub fn sweep_expired_at(tx: &Transaction, now: &str) -> Result<usize, DedupError> {
    let stale_s = add_seconds_iso(now, -(2 * HEARTBEAT_SECS as i64))?;
    let n = tx.execute(
        "UPDATE dedup_registry SET state='expired', worker_id=NULL, lease_until=NULL \
         WHERE state='claimed' AND lease_until < ?1 AND last_heartbeat < ?2",
        rusqlite::params![now, stale_s],
    )?;
    Ok(n)
}

/// Mark a claim failed: bump attempts, store the (truncated) error, and
/// dead-letter at [`MAX_REGISTRY_ATTEMPTS`]. Only the owning worker
/// may fail its own claim — otherwise [`DedupError::ClaimLost`].
pub fn set_failed(
    tx: &Transaction,
    hash: &str,
    model: &str,
    config: &str,
    worker_id: &str,
    error: &str,
) -> Result<(), DedupError> {
    let err: String = error.chars().take(MAX_ERROR_CHARS).collect();
    let n = tx.execute(
        "UPDATE dedup_registry SET attempts = attempts + 1, last_error = ?1, last_attempt_at = ?2, \
         state = CASE WHEN attempts + 1 >= ?3 THEN 'dead' ELSE 'failed' END, \
         worker_id = NULL, lease_until = NULL \
         WHERE content_sha256 = ?4 AND model = ?5 AND config = ?6 AND state = 'claimed' AND worker_id = ?7",
        rusqlite::params![err, now_iso(), MAX_REGISTRY_ATTEMPTS, hash, model, config, worker_id],
    )?;
    if n == 0 {
        return Err(DedupError::ClaimLost(worker_id.to_string()));
    }
    Ok(())
}

/// Background lease renewer: every [`HEARTBEAT_SECS`], extends the
/// claim's lease and heartbeat from a fresh WAL-verified connection.
/// Dropping it stops the thread promptly (≤1s poll).
#[derive(Debug)]
pub struct Heartbeat {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Heartbeat {
    pub fn start(
        db_path: String,
        hash: String,
        model: String,
        config: String,
        worker_id: String,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let handle = std::thread::spawn(move || {
            let mut accumulated: u64 = 0;
            loop {
                if stop_thread.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
                if stop_thread.load(Ordering::SeqCst) {
                    break;
                }
                accumulated += 1;
                if accumulated >= HEARTBEAT_SECS {
                    accumulated = 0;
                    let _ = renew(&db_path, &hash, &model, &config, &worker_id);
                }
            }
        });
        Heartbeat {
            stop,
            handle: Some(handle),
        }
    }
}

fn renew(
    db_path: &str,
    hash: &str,
    model: &str,
    config: &str,
    worker_id: &str,
) -> Result<(), DedupError> {
    let conn = open_connection(db_path)?;
    let now_s = now_iso();
    let lease_until = add_seconds_iso(&now_s, LEASE_SECONDS)?;
    let _ = conn.execute(
        "UPDATE dedup_registry SET lease_until=?1, last_heartbeat=?2 \
         WHERE content_sha256=?3 AND model=?4 AND config=?5 AND state='claimed' AND worker_id=?6",
        rusqlite::params![lease_until, now_s, hash, model, config, worker_id],
    )?;
    Ok(())
}

impl Drop for Heartbeat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Resolve a chunk to its rep chunk id via the fan-out map (canonical
/// keys). `None` when the chunk has never been fanned out.
pub fn resolve(
    conn: &Connection,
    chunk_id: &str,
    model: &str,
    config: &str,
) -> Result<Option<String>, DedupError> {
    let (cm, cc) = canonical_key(model, config)?;
    let mut stmt = conn.prepare(
        "SELECT rep_chunk_id FROM chunk_embedding_map WHERE chunk_id=?1 AND model=?2 AND config=?3",
    )?;
    let mut rows = stmt.query(rusqlite::params![chunk_id, cm, cc])?;
    match rows.next()? {
        Some(row) => {
            let rep: String = row.get(0)?;
            Ok(Some(rep))
        }
        None => Ok(None),
    }
}

/// Count registry rows by state for one (model, config) pair.
/// `dead` rows exist in the registry but are not in [`RegistryStats`]
/// (the pinned struct has no dead field) — they are simply not counted.
pub fn stats_query(
    conn: &Connection,
    model: &str,
    config: &str,
) -> Result<RegistryStats, DedupError> {
    let (model_c, config_c) = canonical_key(model, config)?;
    let mut stmt = conn.prepare(
        "SELECT state, COUNT(*) FROM dedup_registry WHERE model = ?1 AND config = ?2 GROUP BY state",
    )?;
    let mut rows = stmt.query(rusqlite::params![model_c, config_c])?;
    let mut stats = RegistryStats::default();
    while let Some(row) = rows.next()? {
        let state: String = row.get(0)?;
        let n: i64 = row.get(1)?;
        match state.as_str() {
            "claimed" => stats.claimed = n as usize,
            "embedded" => stats.embedded = n as usize,
            "failed" => stats.failed = n as usize,
            "expired" => stats.expired = n as usize,
            _ => {}
        }
    }
    Ok(stats)
}

// ---------------------------------------------------------------------------
// The rusqlite stage: the pinned trait over one connection + worker id
// ---------------------------------------------------------------------------

/// The rusqlite-backed [`DedupStage`]. Owns one [`Connection`] and the
/// worker id all claims are made under. Every mutating trait method
/// runs in one IMMEDIATE transaction.
///
/// Construct with [`RusqliteDedupStage::open`] (WAL-verified file DB,
/// schema applied) or [`RusqliteDedupStage::from_connection`] (a
/// caller-supplied connection — e.g. in-memory for tests — schema
/// applied, no WAL check: the caller owns the connection's mode).
pub struct RusqliteDedupStage {
    conn: Connection,
    worker_id: String,
}

impl RusqliteDedupStage {
    pub fn open(path: &str, worker_id: &str) -> Result<Self, DedupError> {
        let conn = open_connection(path)?;
        conn.execute_batch(DDL)?;
        Ok(Self {
            conn,
            worker_id: worker_id.to_string(),
        })
    }

    pub fn from_connection(conn: Connection, worker_id: &str) -> Result<Self, DedupError> {
        conn.execute_batch(DDL)?;
        Ok(Self {
            conn,
            worker_id: worker_id.to_string(),
        })
    }

    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn connection(&self) -> &Connection {
        &self.conn
    }
}

impl DedupStage for RusqliteDedupStage {
    fn claim(
        &mut self,
        task: &EmbedTask,
        model: &str,
        config: &str,
        now_iso: &str,
    ) -> Result<Claim, DedupError> {
        let (model_c, config_c) = canonical_key(model, config)?;
        let worker_id = self.worker_id.clone();
        let tx = writer_tx(&mut self.conn)?;
        let c = claim_at(&tx, task, &model_c, &config_c, &worker_id, now_iso)?;
        tx.commit()?;
        Ok(c)
    }

    fn complete(
        &mut self,
        task: &EmbedTask,
        model: &str,
        config: &str,
    ) -> Result<(), DedupError> {
        let (model_c, config_c) = canonical_key(model, config)?;
        let worker_id = self.worker_id.clone();
        let rep = task.rep_chunk_id.clone();
        let tx = writer_tx(&mut self.conn)?;
        // The trait carries no vector: the caller stores the vector
        // (or adopts an existing one — see reclaim_embeddings_check)
        // before completing. This is the registry transition + fan-out.
        complete(&tx, task, &rep, &model_c, &config_c, &worker_id, None)?;
        tx.commit()?;
        Ok(())
    }

    fn resolve(
        &self,
        chunk_id: &str,
        model: &str,
        config: &str,
    ) -> Result<Option<String>, DedupError> {
        resolve(&self.conn, chunk_id, model, config)
    }

    fn sweep_expired(&mut self, now_iso: &str) -> Result<usize, DedupError> {
        let tx = writer_tx(&mut self.conn)?;
        let n = sweep_expired_at(&tx, now_iso)?;
        tx.commit()?;
        Ok(n)
    }

    fn set_failed(
        &mut self,
        content_sha256: &str,
        model: &str,
        config: &str,
        reason: &str,
    ) -> Result<(), DedupError> {
        let (model_c, config_c) = canonical_key(model, config)?;
        let worker_id = self.worker_id.clone();
        let tx = writer_tx(&mut self.conn)?;
        set_failed(&tx, content_sha256, &model_c, &config_c, &worker_id, reason)?;
        tx.commit()?;
        Ok(())
    }

    fn stats(&self, model: &str, config: &str) -> Result<RegistryStats, DedupError> {
        stats_query(&self.conn, model, config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rusqlite::Connection;
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    /// In-memory DB with the registry schema + the working-DB tables the
    /// drain/complete paths reference (chunks, embedding_queue,
    /// embeddings). No file is created.
    fn mem() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, text TEXT, sha256 TEXT); \
             CREATE TABLE embedding_queue (chunk_id TEXT PRIMARY KEY, config TEXT, state TEXT, reason TEXT); \
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, config TEXT, vector BLOB, PRIMARY KEY(chunk_id, model, config));",
        )
        .unwrap();
        conn
    }

    /// Test file-DB path. NEVER /tmp (standing order: no work product
    /// in /tmp, ever): cargo's per-target tmp dir, falling back to the
    /// crate's own target dir. Files are removed by the test.
    fn test_db_path(tag: &str) -> std::path::PathBuf {
        let base = std::env::var("CARGO_TARGET_TMPDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|_| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tmp-test-dbs")
            });
        let _ = std::fs::create_dir_all(&base);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        base.join(format!("dedup_{}_{}_{}.db", tag, std::process::id(), nanos))
    }

    fn cleanup_test_db(path: &std::path::Path) {
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(format!("{}-wal", path.display()));
        let _ = std::fs::remove_file(format!("{}-shm", path.display()));
    }

    fn task() -> EmbedTask {
        EmbedTask {
            content_sha256: "h1".into(),
            rep_chunk_id: "a".into(),
            members: vec!["a".into(), "b".into()],
        }
    }

    fn seed_registry(
        conn: &Connection,
        hash: &str,
        rep: &str,
        state: &str,
        worker: &str,
        attempts: i64,
        lease: &str,
        heartbeat: &str,
    ) {
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES (?1,'m','{}',?2,?3,?4,'2020-01-01T00:00:00Z',?5,?6,?7)",
            rusqlite::params![hash, rep, state, worker, lease, heartbeat, attempts],
        )
        .unwrap();
    }

    // --- u2 ports: store / drain / WAL -------------------------------------

    #[test]
    fn ddl_creates_three_tables_and_two_indexes() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();

        let mut stmt = conn
            .prepare("SELECT name FROM sqlite_master WHERE type IN ('table','index') AND name LIKE 'dedup_%' OR name LIKE 'chunk_%' OR name LIKE 'model_%'")
            .unwrap();
        let names: Vec<String> = stmt
            .query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();

        assert!(names.contains(&"dedup_registry".to_string()));
        assert!(names.contains(&"chunk_embedding_map".to_string()));
        assert!(names.contains(&"model_pass_state".to_string()));
        assert!(names.contains(&"dedup_registry_sweep".to_string()));
        assert!(names.contains(&"chunk_embedding_map_hash".to_string()));
    }

    #[test]
    fn open_connection_verifies_wal() {
        let path = test_db_path("wal");
        let path_str = path.to_string_lossy().to_string();
        let conn = open_connection(&path_str).unwrap();
        let mode: String = conn.query_row("PRAGMA journal_mode", [], |r| r.get(0)).unwrap();
        assert_eq!(mode, "wal");
        drop(conn);
        cleanup_test_db(&path);
    }

    #[test]
    fn open_connection_refuses_non_wal() {
        let result = open_connection(":memory:");
        assert!(matches!(result, Err(DedupError::Invariant(_))));
    }

    #[test]
    fn cursor_drain_returns_each_chunk_once() {
        let conn = mem();
        for i in 0..20 {
            let id = format!("c{:02}", i);
            let hash = format!("hash{:02}", i);
            conn.execute(
                "INSERT INTO chunks (id, text, sha256) VALUES (?1, ?2, ?3)",
                rusqlite::params![id, "text", hash],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO embedding_queue (chunk_id, config, state, reason) VALUES (?1, '{}', 'blocked', '')",
                rusqlite::params![format!("c{:02}", i)],
            )
            .unwrap();
        }

        let mut all = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let batch = drain_batch(&conn, "model", "{}", 8, after.as_deref()).unwrap();
            if batch.is_empty() {
                break;
            }
            after = Some(batch.last().unwrap().chunk_id.clone());
            all.extend(batch);
        }

        assert_eq!(all.len(), 20);
        for (i, chunk) in all.iter().enumerate() {
            assert_eq!(chunk.chunk_id, format!("c{:02}", i));
        }
    }

    #[test]
    fn retry_sweep_picks_up_undrained() {
        let conn = mem();
        for i in 0..5 {
            let id = format!("c{}", i);
            let hash = format!("hash{}", i);
            conn.execute(
                "INSERT INTO chunks (id, text, sha256) VALUES (?1, ?2, ?3)",
                rusqlite::params![id, "text", hash],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO embedding_queue (chunk_id, config, state, reason) VALUES (?1, '{}', 'blocked', '')",
                rusqlite::params![id],
            )
            .unwrap();
        }
        for i in 0..4 {
            let id = format!("c{}", i);
            conn.execute(
                "INSERT INTO model_pass_state (chunk_id, model, config, state, reason, updated_at) VALUES (?1, 'm', '{}', 'embedded', '', '2024-01-01')",
                rusqlite::params![id],
            )
            .unwrap();
        }

        let batch = drain_batch(&conn, "M", " {} ", 8, None).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].chunk_id, "c4");

        let batch2 = drain_batch(&conn, "m", "{}", 8, Some("c4")).unwrap();
        assert!(batch2.is_empty());
    }

    #[test]
    fn drain_excludes_skipped_and_is_per_model() {
        let conn = mem();

        conn.execute(
            "INSERT INTO chunks (id, text, sha256) VALUES ('c_skip', 'text', 'hash_skip')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue (chunk_id, config, state, reason) VALUES ('c_skip', '{}', 'skipped', '')",
            [],
        )
        .unwrap();

        conn.execute(
            "INSERT INTO chunks (id, text, sha256) VALUES ('c1', 'text', 'hash1')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue (chunk_id, config, state, reason) VALUES ('c1', '{}', 'blocked', '')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO model_pass_state (chunk_id, model, config, state, reason, updated_at) VALUES ('c1', 'm', '{}', 'embedded', '', '2024-01-01')",
            [],
        )
        .unwrap();

        conn.execute(
            "INSERT INTO chunks (id, text, sha256) VALUES ('c2', 'text', 'hash2')",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue (chunk_id, config, state, reason) VALUES ('c2', '{}', 'blocked', '')",
            [],
        )
        .unwrap();

        let batch_m = drain_batch(&conn, "m", "{}", 10, None).unwrap();
        assert_eq!(batch_m.len(), 1);
        assert_eq!(batch_m[0].chunk_id, "c2");

        let batch_m2 = drain_batch(&conn, "m2", "{}", 10, None).unwrap();
        assert_eq!(batch_m2.len(), 2);
        let ids: Vec<_> = batch_m2.iter().map(|c| c.chunk_id.as_str()).collect();
        assert!(ids.contains(&"c1"));
        assert!(ids.contains(&"c2"));
    }

    // --- u3 ports: claim ----------------------------------------------------
    // (u3's Claim::Ours { rep_chunk_id } is the pinned unit Claim::Ours;
    // u3's Claim::Dead is the pinned Claim::OwnedElsewhere — see module
    // docs. The two renamed tests pin the mapping.)

    #[test]
    fn claim_is_single_owner() {
        let mut conn = mem();
        let tx = conn.transaction().unwrap();
        let c1 = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(c1, Claim::Ours);
        let c2 = claim(&tx, &task(), "m", "c", "w2").unwrap();
        assert_eq!(c2, Claim::OwnedElsewhere);
        tx.commit().unwrap();
    }

    #[test]
    fn claim_embedded_returns_registry_rep() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','x','embedded','w0','2020-01-01T00:00:00Z','2030-01-01T00:00:00Z','2020-01-01T00:00:00Z',0)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let c = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(
            c,
            Claim::Embedded {
                rep_chunk_id: "x".into()
            }
        );
        tx.commit().unwrap();
    }

    #[test]
    fn claim_reclaims_expired_lease() {
        // D-P5-7: claim judges expiry (MemRegistry semantics win). A
        // claimed row with an expired lease is reclaimable here — the
        // claim returns Ours with a fresh lease, no sweeper needed.
        // (v2.1 name: claim_never_judges_expiry; the fork is closed.)
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','a','claimed','w0','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',0)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let c = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(c, Claim::Ours);
        // Reclaim keeps the registry rep, moves ownership to w1, and
        // issues a fresh live lease: a second claim is OwnedElsewhere.
        let (rep, state, worker, _) = read_registry(&tx, "h1", "m", "c").unwrap().unwrap();
        assert_eq!(rep, "a");
        assert_eq!(state, "claimed");
        assert_eq!(worker.as_deref(), Some("w1"));
        let c2 = claim(&tx, &task(), "m", "c", "w2").unwrap();
        assert_eq!(c2, Claim::OwnedElsewhere);
        tx.commit().unwrap();
    }

    #[test]
    fn reclaim_won_ours_uses_registry_rep() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','a','failed','w0','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',1)",
            [],
        )
        .unwrap();
        let mut t = task();
        t.rep_chunk_id = "z".into();
        let tx = conn.transaction().unwrap();
        let c = claim(&tx, &t, "m", "c", "w1").unwrap();
        assert_eq!(c, Claim::Ours);
        // A reclaim never changes rep_chunk_id: the registry rep wins.
        let (rep, _, _, _) = read_registry(&tx, "h1", "m", "c").unwrap().unwrap();
        assert_eq!(rep, "a");
        tx.commit().unwrap();
    }

    #[test]
    fn reclaim_race_single_winner_seeded() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','a','failed','w0','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',1)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let c1 = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(c1, Claim::Ours);
        let c2 = claim(&tx, &task(), "m", "c", "w2").unwrap();
        assert_eq!(c2, Claim::OwnedElsewhere);
        tx.commit().unwrap();
    }

    #[test]
    fn failed_at_max_is_owned_elsewhere() {
        // v2.1 name: failed_at_max_is_dead. The pinned Claim has no
        // Dead variant; a dead row maps to OwnedElsewhere.
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','a','failed','w0','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',3)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let c = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(c, Claim::OwnedElsewhere);
        tx.commit().unwrap();
    }

    #[test]
    fn dead_row_is_owned_elsewhere() {
        // v2.1 name: dead_row_is_dead. Same mapping as above.
        let mut conn = mem();
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h1','m','c','a','dead','w0','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z','2020-01-01T00:00:00Z',3)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let c = claim(&tx, &task(), "m", "c", "w1").unwrap();
        assert_eq!(c, Claim::OwnedElsewhere);
        tx.commit().unwrap();
    }

    #[test]
    fn contention_returns_owned_elsewhere() {
        let path = test_db_path("claim_contention");
        let path_str = path.to_string_lossy().to_string();

        {
            let conn = open_connection(&path_str).unwrap();
            conn.execute_batch(DDL).unwrap();
        }

        let barrier = Arc::new(Barrier::new(2));

        let p_a = path_str.clone();
        let b_a = barrier.clone();
        let handle_a = thread::spawn(move || {
            let mut conn = open_connection(&p_a).unwrap();
            let tx = writer_tx(&mut conn).unwrap();
            let c = claim(&tx, &task(), "m", "c", "wA").unwrap();
            assert_eq!(c, Claim::Ours);
            b_a.wait();
            thread::sleep(Duration::from_millis(500));
            tx.commit().unwrap();
        });

        let p_b = path_str.clone();
        let b_b = barrier.clone();
        let handle_b = thread::spawn(move || {
            let mut conn = open_connection(&p_b).unwrap();
            b_b.wait();
            let tx = writer_tx(&mut conn).unwrap();
            let c = claim(&tx, &task(), "m", "c", "wB").unwrap();
            tx.commit().unwrap();
            c
        });

        handle_a.join().unwrap();
        let c_b = handle_b.join().unwrap();
        assert_eq!(c_b, Claim::OwnedElsewhere);

        cleanup_test_db(&path);
    }

    // --- u4 ports: complete / fan-out --------------------------------------

    fn seed_claimed(conn: &Connection, worker: &str) {
        conn.execute("INSERT INTO dedup_registry (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) VALUES ('h1','m','{}','a','claimed',?1,'2026-11-19T00:00:00Z','2026-11-19T00:10:00Z','2026-11-19T00:00:00Z',0)", rusqlite::params![worker]).unwrap();
        conn.execute("INSERT INTO embedding_queue VALUES ('a', NULL, 'blocked', NULL)", [])
            .unwrap();
        conn.execute("INSERT INTO embedding_queue VALUES ('b', NULL, 'blocked', NULL)", [])
            .unwrap();
    }

    #[test]
    fn complete_inserts_transitions_and_fans_out() {
        let mut conn = mem();
        seed_claimed(&conn, "w1");
        let tx = conn.transaction().unwrap();
        complete(&tx, &task(), "a", "m", "{}", "w1", Some(b"vec")).unwrap();
        tx.commit().unwrap();

        let emb_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM embeddings WHERE chunk_id='a' AND model='m' AND config='{}'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(emb_count, 1);

        let (state, worker): (String, Option<String>) = conn
            .query_row(
                "SELECT state, worker_id FROM dedup_registry WHERE content_sha256='h1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(state, "embedded");
        assert!(worker.is_none());

        for m in ["a", "b"] {
            let rep: String = conn
                .query_row(
                    "SELECT rep_chunk_id FROM chunk_embedding_map WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(rep, "a");
            let ps: String = conn
                .query_row(
                    "SELECT state FROM model_pass_state WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(ps, "embedded");
            let (qs, qc): (String, Option<String>) = conn
                .query_row(
                    "SELECT state, config FROM embedding_queue WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert_eq!(qs, "embedded");
            assert_eq!(qc.as_deref(), Some("{}"));
        }
    }

    #[test]
    fn complete_adopts_existing_vector() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, config, vector) VALUES ('a','m','{}',?1)",
            rusqlite::params![b"existing".as_slice()],
        )
        .unwrap();
        seed_claimed(&conn, "w1");
        let tx = conn.transaction().unwrap();
        complete(&tx, &task(), "a", "m", "{}", "w1", None).unwrap();
        tx.commit().unwrap();

        let cnt: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM embeddings WHERE chunk_id='a' AND model='m' AND config='{}'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(cnt, 1);
        let state: String = conn
            .query_row(
                "SELECT state FROM dedup_registry WHERE content_sha256='h1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(state, "embedded");
        let map_cnt: i64 = conn
            .query_row("SELECT COUNT(*) FROM chunk_embedding_map", [], |r| r.get(0))
            .unwrap();
        assert_eq!(map_cnt, 2);
    }

    #[test]
    fn complete_lost_claim_errors() {
        let mut conn = mem();
        seed_claimed(&conn, "w1");
        {
            let tx = conn.transaction().unwrap();
            let err = complete(&tx, &task(), "a", "m", "{}", "w2", Some(b"vec")).unwrap_err();
            match err {
                DedupError::ClaimLost(w) => assert_eq!(w, "w2"),
                other => panic!("expected ClaimLost, got {other:?}"),
            }
            drop(tx);
        }
        let cnt: i64 = conn
            .query_row("SELECT COUNT(*) FROM embeddings", [], |r| r.get(0))
            .unwrap();
        assert_eq!(cnt, 0);
    }

    #[test]
    fn fan_out_uses_passed_rep() {
        let mut conn = mem();
        let tx = conn.transaction().unwrap();
        fan_out(&tx, &["a".to_string(), "b".to_string()], "x", "h1", "m", "{}").unwrap();
        tx.commit().unwrap();
        for m in ["a", "b"] {
            let rep: String = conn
                .query_row(
                    "SELECT rep_chunk_id FROM chunk_embedding_map WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(rep, "x");
        }
    }

    #[test]
    fn fan_out_first_pass_wins_queue() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO embedding_queue VALUES ('a', 'old', 'embedded', NULL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue VALUES ('b', NULL, 'blocked', NULL)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        fan_out(&tx, &["a".to_string(), "b".to_string()], "a", "h1", "m", "new").unwrap();
        tx.commit().unwrap();

        let (sa, ca): (String, Option<String>) = conn
            .query_row(
                "SELECT state, config FROM embedding_queue WHERE chunk_id='a'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(sa, "embedded");
        assert_eq!(ca.as_deref(), Some("old"));

        let (sb, cb): (String, Option<String>) = conn
            .query_row(
                "SELECT state, config FROM embedding_queue WHERE chunk_id='b'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(sb, "embedded");
        assert_eq!(cb.as_deref(), Some("new"));
    }

    #[test]
    fn reclaim_check_true_false() {
        let mut conn = mem();
        {
            let tx = conn.transaction().unwrap();
            let r = reclaim_embeddings_check(&tx, "a", "m", "{}").unwrap();
            assert!(!r);
            tx.commit().unwrap();
        }
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, config, vector) VALUES ('a','m','{}',NULL)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        let r = reclaim_embeddings_check(&tx, "a", "m", "{}").unwrap();
        assert!(r);
        tx.commit().unwrap();
    }

    #[test]
    fn mark_members_dead_writes_pass_state_only() {
        let mut conn = mem();
        conn.execute(
            "INSERT INTO embedding_queue VALUES ('a', NULL, 'blocked', NULL)",
            [],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue VALUES ('b', NULL, 'blocked', NULL)",
            [],
        )
        .unwrap();
        let tx = conn.transaction().unwrap();
        mark_members_dead(
            &tx,
            &["a".to_string(), "b".to_string()],
            "m",
            "{}",
            "boom",
        )
        .unwrap();
        tx.commit().unwrap();

        for m in ["a", "b"] {
            let (st, reason): (String, Option<String>) = conn
                .query_row(
                    "SELECT state, reason FROM model_pass_state WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap();
            assert_eq!(st, "dead");
            assert_eq!(reason.as_deref(), Some("boom"));
            let qs: String = conn
                .query_row(
                    "SELECT state FROM embedding_queue WHERE chunk_id=?1",
                    rusqlite::params![m],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(qs, "blocked");
        }
    }

    // --- u5 ports: sweep / fail / heartbeat / resolve ----------------------

    #[test]
    fn sweeper_reclaims_dead_ignores_live() {
        let mut conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w1",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        {
            let tx = conn.transaction().unwrap();
            let n = sweep_expired(&tx).unwrap();
            assert_eq!(n, 0);
            tx.commit().unwrap();
        }
        conn.execute(
            "UPDATE dedup_registry SET lease_until='2020-01-01T00:00:00Z', last_heartbeat='2020-01-01T00:00:00Z'",
            [],
        )
        .unwrap();
        {
            let tx = conn.transaction().unwrap();
            let n = sweep_expired(&tx).unwrap();
            assert_eq!(n, 1);
            tx.commit().unwrap();
        }
        let (state, worker): (String, Option<String>) = conn
            .query_row(
                "SELECT state, worker_id FROM dedup_registry WHERE content_sha256='h1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(state, "expired");
        assert!(worker.is_none());
    }

    #[test]
    fn sweeper_never_sweeps_by_state_alone() {
        let mut conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w1",
            0,
            "2020-01-01T00:00:00Z",
            &now_iso(),
        );
        {
            let tx = conn.transaction().unwrap();
            assert_eq!(sweep_expired(&tx).unwrap(), 0);
            tx.commit().unwrap();
        }
        conn.execute("DELETE FROM dedup_registry", []).unwrap();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w2",
            0,
            "2999-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        {
            let tx = conn.transaction().unwrap();
            assert_eq!(sweep_expired(&tx).unwrap(), 0);
            tx.commit().unwrap();
        }
    }

    #[test]
    fn three_failures_dead_letter() {
        let mut conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w0",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        for i in 0..3 {
            let worker = format!("w{i}");
            {
                let tx = conn.transaction().unwrap();
                set_failed(&tx, "h1", "m", "{}", &worker, "boom").unwrap();
                tx.commit().unwrap();
            }
            if i < 2 {
                let next = format!("w{}", i + 1);
                conn.execute(
                    "UPDATE dedup_registry SET state='claimed', worker_id=?1 WHERE content_sha256='h1'",
                    rusqlite::params![next],
                )
                .unwrap();
            }
        }
        let (state, attempts): (String, i64) = conn
            .query_row(
                "SELECT state, attempts FROM dedup_registry WHERE content_sha256='h1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(state, "dead");
        assert_eq!(attempts, 3);
        let tx = conn.transaction().unwrap();
        let err = set_failed(&tx, "h1", "m", "{}", "w9", "again").unwrap_err();
        assert!(matches!(err, DedupError::ClaimLost(_)));
        tx.commit().unwrap();
    }

    #[test]
    fn set_failed_truncates_error() {
        let mut conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w1",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        let big = "x".repeat(600);
        {
            let tx = conn.transaction().unwrap();
            set_failed(&tx, "h1", "m", "{}", "w1", &big).unwrap();
            tx.commit().unwrap();
        }
        let last: String = conn
            .query_row(
                "SELECT last_error FROM dedup_registry WHERE content_sha256='h1'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(last.chars().count(), 500);
    }

    #[test]
    fn set_failed_lost_claim_errors() {
        let mut conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w1",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        let tx = conn.transaction().unwrap();
        let err = set_failed(&tx, "h1", "m", "{}", "w2", "boom").unwrap_err();
        assert!(matches!(err, DedupError::ClaimLost(_)));
        tx.commit().unwrap();
    }

    #[test]
    fn heartbeat_drop_returns_promptly() {
        let path = test_db_path("sweep_hb");
        let path_str = path.to_string_lossy().to_string();
        {
            let conn = Connection::open(&path_str).unwrap();
            conn.execute_batch(DDL).unwrap();
        }
        let start = std::time::Instant::now();
        {
            let hb = Heartbeat::start(
                path_str.clone(),
                "h1".to_string(),
                "m".to_string(),
                "{}".to_string(),
                "w1".to_string(),
            );
            drop(hb);
        }
        let elapsed = start.elapsed();
        assert!(elapsed.as_secs() < 5, "drop took {:?}", elapsed);
        cleanup_test_db(&path);
    }

    #[test]
    fn resolve_returns_rep_and_none() {
        let conn = mem();
        conn.execute(
            "INSERT INTO chunk_embedding_map (chunk_id, content_sha256, model, config, rep_chunk_id) VALUES ('a','h1','m','{}','x')",
            [],
        )
        .unwrap();
        assert_eq!(resolve(&conn, "a", "m", "{}").unwrap(), Some("x".to_string()));
        assert_eq!(resolve(&conn, "zzz", "m", "{}").unwrap(), None);
    }

    #[test]
    fn resolve_canonicalizes_keys() {
        let conn = mem();
        conn.execute(
            "INSERT INTO chunk_embedding_map (chunk_id, content_sha256, model, config, rep_chunk_id) VALUES ('a','h1','m','{}','x')",
            [],
        )
        .unwrap();
        assert_eq!(
            resolve(&conn, "a", "M", " {} ").unwrap(),
            Some("x".to_string())
        );
    }

    #[test]
    fn resolve_error_discipline() {
        let conn = Connection::open_in_memory().unwrap();
        let err = resolve(&conn, "a", "m", "{}").unwrap_err();
        assert!(matches!(err, DedupError::Sqlite(_)));
    }

    // --- Trait-contract tests: RusqliteDedupStage vs the pinned trait -----
    // These are the P5 acceptance scenarios (D-P5-4): the same scenarios
    // run against the in-memory stage in the Composed job. The
    // expired-lease claim fork (v2.1 never judged expiry, the Composed
    // MemRegistry did) is CLOSED by D-P5-7 — MemRegistry semantics win,
    // pinned by trait_claim_reclaims_expired_lease.

    fn stage() -> RusqliteDedupStage {
        RusqliteDedupStage::from_connection(mem(), "w1").unwrap()
    }

    #[test]
    fn trait_claim_is_single_owner() {
        let mut s = stage();
        let now = now_iso();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
        assert_eq!(
            s.claim(&task(), "m", "{}", &now).unwrap(),
            Claim::OwnedElsewhere
        );
    }

    #[test]
    fn trait_claim_reclaims_expired_lease() {
        // D-P5-7: claim judges expiry (MemRegistry semantics win).
        // Expired lease -> Ours; unexpired lease -> OwnedElsewhere;
        // never-claimed -> Ours.
        let conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w0",
            0,
            "2020-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        seed_registry(
            &conn,
            "h2",
            "c",
            "claimed",
            "w0",
            0,
            "2999-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        let mut s = RusqliteDedupStage::from_connection(conn, "w1").unwrap();
        let now = now_iso();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
        let mut t2 = task();
        t2.content_sha256 = "h2".into();
        t2.rep_chunk_id = "c".into();
        assert_eq!(
            s.claim(&t2, "m", "{}", &now).unwrap(),
            Claim::OwnedElsewhere
        );
        let mut t3 = task();
        t3.content_sha256 = "h3".into();
        t3.rep_chunk_id = "e".into();
        assert_eq!(s.claim(&t3, "m", "{}", &now).unwrap(), Claim::Ours);
    }

    #[test]
    fn trait_reclaim_after_set_failed() {
        let mut s = stage();
        let now = now_iso();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
        s.set_failed("h1", "m", "{}", "boom").unwrap();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
    }

    #[test]
    fn trait_embedded_claim_fans_out() {
        let mut s = stage();
        let now = now_iso();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
        s.complete(&task(), "m", "{}").unwrap();
        // A later claim for the same hash — even with a different rep
        // in the task — returns the ORIGINAL rep.
        let mut t2 = task();
        t2.rep_chunk_id = "z".into();
        assert_eq!(
            s.claim(&t2, "m", "{}", &now).unwrap(),
            Claim::Embedded {
                rep_chunk_id: "a".into()
            }
        );
        assert_eq!(s.resolve("a", "m", "{}").unwrap(), Some("a".to_string()));
        assert_eq!(s.resolve("b", "m", "{}").unwrap(), Some("a".to_string()));
    }

    #[test]
    fn trait_resolve_none_before_fanout() {
        let mut s = stage();
        assert_eq!(s.resolve("a", "m", "{}").unwrap(), None);
        let now = now_iso();
        assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
        // Claimed but not completed: still no fan-out rows.
        assert_eq!(s.resolve("a", "m", "{}").unwrap(), None);
        s.complete(&task(), "m", "{}").unwrap();
        assert_eq!(s.resolve("a", "m", "{}").unwrap(), Some("a".to_string()));
    }

    #[test]
    fn trait_sweep_counts_only_expired() {
        let conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w0",
            0,
            "2020-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        seed_registry(
            &conn,
            "h2",
            "c",
            "claimed",
            "w0",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        let mut s = RusqliteDedupStage::from_connection(conn, "w1").unwrap();
        let now = now_iso();
        assert_eq!(s.sweep_expired(&now).unwrap(), 1);
        let stats = s.stats("m", "{}").unwrap();
        assert_eq!(stats.expired, 1);
        assert_eq!(stats.claimed, 1);
    }

    #[test]
    fn trait_stats_counts_exact() {
        let conn = mem();
        seed_registry(
            &conn,
            "h1",
            "a",
            "claimed",
            "w0",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        seed_registry(
            &conn,
            "h2",
            "a",
            "embedded",
            "w0",
            0,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        seed_registry(
            &conn,
            "h3",
            "a",
            "failed",
            "w0",
            1,
            "2999-01-01T00:00:00Z",
            &now_iso(),
        );
        seed_registry(
            &conn,
            "h4",
            "a",
            "expired",
            "w0",
            0,
            "2020-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        // Dead rows exist but are not in RegistryStats (no dead field).
        seed_registry(
            &conn,
            "h5",
            "a",
            "dead",
            "w0",
            3,
            "2020-01-01T00:00:00Z",
            "2020-01-01T00:00:00Z",
        );
        // A row for another model must not leak into these counts.
        conn.execute(
            "INSERT INTO dedup_registry \
             (content_sha256, model, config, rep_chunk_id, state, worker_id, claimed_at, lease_until, last_heartbeat, attempts) \
             VALUES ('h9','other','{}','a','claimed','w0','2020-01-01T00:00:00Z','2999-01-01T00:00:00Z','2020-01-01T00:00:00Z',0)",
            [],
        )
        .unwrap();
        let s = RusqliteDedupStage::from_connection(conn, "w1").unwrap();
        let stats = s.stats("m", "{}").unwrap();
        assert_eq!(
            stats,
            RegistryStats {
                claimed: 1,
                embedded: 1,
                failed: 1,
                expired: 1,
            }
        );
    }

    #[test]
    fn trait_complete_without_claim_errors() {
        let mut s = stage();
        let err = s.complete(&task(), "m", "{}").unwrap_err();
        assert!(matches!(err, DedupError::ClaimLost(_)));
    }

    #[test]
    fn trait_set_failed_dead_letter() {
        let mut s = stage();
        let now = now_iso();
        for _ in 0..3 {
            assert_eq!(s.claim(&task(), "m", "{}", &now).unwrap(), Claim::Ours);
            s.set_failed("h1", "m", "{}", "boom").unwrap();
        }
        // Dead-lettered: no worker may claim it again. The pinned
        // Claim has no Dead variant, so it reads as OwnedElsewhere.
        assert_eq!(
            s.claim(&task(), "m", "{}", &now).unwrap(),
            Claim::OwnedElsewhere
        );
        let stats = s.stats("m", "{}").unwrap();
        assert_eq!(stats.failed, 0);
        assert_eq!(stats.claimed, 0);
    }

    #[test]
    fn trait_open_refuses_memory() {
        // WAL-mode failure test at the stage level: :memory: can never
        // be WAL, so the stage refuses to open it.
        let result = RusqliteDedupStage::open(":memory:", "w1");
        assert!(matches!(result, Err(DedupError::Invariant(_))));
    }

    #[test]
    fn trait_open_enables_wal() {
        let path = test_db_path("stage_wal");
        let path_str = path.to_string_lossy().to_string();
        let s = RusqliteDedupStage::open(&path_str, "w1").unwrap();
        let mode: String = s
            .connection()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        // Schema was applied by open().
        let n: i64 = s
            .connection()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='dedup_registry'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(n, 1);
        drop(s);
        cleanup_test_db(&path);
    }
}
