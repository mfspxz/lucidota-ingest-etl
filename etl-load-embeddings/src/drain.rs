//! Queue drain (FB3-U5, multi-pair).
//!
//! Port of load_embeddings.py's drain (LOAD:138-164) with the config-column
//! WRITE addition — the ONE intentional DB divergence (Python sets
//! state+reason only; Rust also writes config, per FB3-U7).
//!
//! Intentional fix vs Python: the Python hardcodes the date `2026-11-18` in
//! the reason template. The Rust port derives the date from the run's
//! created_at so later loads are not mislabeled. (The differential harness
//! passes created_at=2026-11-18 to match Python's hardcoded date exactly.)
//!
//! Task-verify implication: the tasks UPDATE is unscoped by model BY DESIGN —
//! once ANY model embeds a chunk, its embed task becomes `verified`, even if
//! the canonical (NVIDIA) embedding is still missing. This preserves the
//! Python behavior exactly; whether that is correct for fallback loads is a
//! COORDINATOR decision, not a code bug.
//!
//! Multi-pair (mixed-mode) draining: the drain runs once per loaded
//! (model, config) pair, in DRAIN ORDER (lowest plan priority first,
//! canonical model last within a step), so the queue row after a deduped load
//! names the WINNING model only (FB8-U1's queue-drain interaction). The tasks
//! verify runs ONCE, after all per-pair queue updates (running it per pair
//! would double-count verified tasks — SQLite counts matched rows, and an
//! already-verified task still matches).
//!
//! `queue_drained` is the SUM of per-pair matches: a queue row matched by two
//! pairs (same-step coexistence) counts twice. The distinct count is
//! derivable from the queue_before/after maps (embedded_after -
//! embedded_before); the maps are the authoritative record.

use crate::config::LoadError;
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Drain report (FB3-U5 shape).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrainReport {
    pub queue_before: HashMap<String, i64>,
    pub queue_after: HashMap<String, i64>,
    pub queue_drained: i64,
    pub embed_tasks_blocked_before: i64,
    pub embed_tasks_blocked_after: i64,
    pub embed_tasks_verified: i64,
}

/// Drain order (first-drained → last-drained = winner): lowest plan priority
/// first; canonical model last within a step (nemotron-3.5 after nemotron-3;
/// bge-m3 after the other CF models).
pub const DRAIN_ORDER: [&str; 10] = [
    "@cf/baai/bge-base-en-v1.5",
    "@cf/baai/bge-large-en-v1.5",
    "@cf/baai/bge-small-en-v1.5",
    "@cf/qwen/qwen3-embedding-0.6b",
    "@cf/baai/bge-m3",
    "embed-english-v3.0",
    "mistral-embed",
    "gemini-embedding-001",
    "nvidia/nemotron-3-embed-1b",
    "nvidia/nemotron-3.5-embed-1b",
];

/// Sort (model, config, reason) drains into drain order. Unknown models sort
/// last (they cannot occur — the load loop only drains table models — but the
/// sort must be total).
pub fn sort_drains(
    drains: &mut Vec<(String, String, String)>,
) {
    drains.sort_by_key(|(model, _, _)| {
        DRAIN_ORDER
            .iter()
            .position(|m| m == model)
            .unwrap_or(usize::MAX)
    });
}

/// The queue-drain reason template (Python LOAD:148-149, date derived):
/// `embedded by <model> (<config>); loaded <date> from <file1+file2>`.
/// `date` is the run's created_at date part (YYYY-MM-DD); `files` are ALL
/// input file names joined with '+' (Python-exact — even files that
/// contributed zero rows are named).
pub fn drain_reason(model: &str, config: &str, date: &str, files: &[String]) -> String {
    format!(
        "embedded by {} ({}); loaded {} from {}",
        model,
        config,
        date,
        files.join("+")
    )
}

fn count_queue_by_state(conn: &Connection) -> Result<HashMap<String, i64>, LoadError> {
    let mut stmt = conn.prepare("select state, count(*) from embedding_queue group by state")?;
    let rows = stmt.query_map([], |r| {
        let s: String = r.get(0)?;
        let c: i64 = r.get(1)?;
        Ok((s, c))
    })?;
    let mut out = HashMap::new();
    for row in rows {
        let (s, c) = row?;
        out.insert(s, c);
    }
    Ok(out)
}

fn count_blocked_embed_tasks(conn: &Connection) -> Result<i64, LoadError> {
    let n: i64 = conn.query_row(
        "select count(*) from tasks where operation='embed' and state='blocked'",
        [],
        |r| r.get(0),
    )?;
    Ok(n)
}

/// Drain the queue for one (model, config) pair (FB3-U5's `drain_queue`).
pub fn drain_queue(
    conn: &mut Connection,
    model: &str,
    config: &str,
    reason: &str,
) -> Result<DrainReport, LoadError> {
    drain_queue_multi(
        conn,
        &[(model.to_string(), config.to_string(), reason.to_string())],
    )
}

/// Drain the queue for several (model, config, reason) triples, in drain
/// order, with ONE tasks-verify at the end. All updates run in a single
/// transaction (Python's `with c:`).
pub fn drain_queue_multi(
    conn: &mut Connection,
    drains: &[(String, String, String)],
) -> Result<DrainReport, LoadError> {
    let queue_before = count_queue_by_state(conn)?;
    let embed_tasks_blocked_before = count_blocked_embed_tasks(conn)?;

    let mut ordered: Vec<(String, String, String)> = drains.to_vec();
    sort_drains(&mut ordered);

    let tx = conn.transaction()?;
    let mut drained: i64 = 0;
    for (model, config, reason) in &ordered {
        // Drain UPDATE (model+config scoped) PLUS the config-column write.
        // Python sets state+reason only; the Rust port also writes config.
        let n = tx.execute(
            "update embedding_queue set state='embedded', reason=?, config=? \
             where chunk_id in (select chunk_id from embeddings where model=? and config=?)",
            rusqlite::params![reason, config, model, config],
        )? as i64;
        drained += n;
    }

    // Tasks verify (UNCHANGED, unscoped by design — see module docs).
    // Run ONCE: an already-verified task still matches the UPDATE and would
    // be double-counted if this ran per pair.
    let verified = tx.execute(
        "update tasks set state='verified', error=NULL \
         where operation='embed' and id in \
         (select task_id from embedding_queue where state='embedded')",
        [],
    )? as i64;

    tx.commit()?;

    let queue_after = count_queue_by_state(conn)?;
    let embed_tasks_blocked_after = count_blocked_embed_tasks(conn)?;

    Ok(DrainReport {
        queue_before,
        queue_after,
        queue_drained: drained,
        embed_tasks_blocked_before,
        embed_tasks_blocked_after,
        embed_tasks_verified: verified,
    })
}

/// QueueDrain organelle (FB3-U5). Mutation class is Write (the factory's
/// ReadOnly was a membrane lie — the drain UPDATES queue rows and tasks).
/// Input JSON: { "db_path": "...", "drains": [{ "model": "...", "config":
/// "...", "reason": "..." }, ...] }. Single-pair input is a 1-list.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueDrain;

impl Organelle for QueueDrain {
    fn name(&self) -> &str {
        "queue-drain"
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
        vec![TypeRef::new(Layer::Global, "QueueDrain")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let payload = inputs
            .get(0)
            .ok_or_else(|| OrganelleError::MembraneRejected("missing input".into()))?;
        let text = payload
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let req: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad json: {e}")))?;
        let db_path = req
            .get("db_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing db_path".into()))?;
        let mut drains: Vec<(String, String, String)> = Vec::new();
        // New shape: "drains" list. Legacy shape: single model/config/reason.
        if let Some(arr) = req.get("drains").and_then(|v| v.as_array()) {
            for d in arr {
                let model = d
                    .get("model")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad drain model".into()))?;
                let config = d
                    .get("config")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad drain config".into()))?;
                let reason = d
                    .get("reason")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad drain reason".into()))?;
                drains.push((
                    model.to_string(),
                    config.to_string(),
                    reason.to_string(),
                ));
            }
        } else {
            let model = req
                .get("model")
                .and_then(|v| v.as_str())
                .ok_or_else(|| OrganelleError::ExecutionFailed("missing model".into()))?;
            let config = req
                .get("config")
                .and_then(|v| v.as_str())
                .ok_or_else(|| OrganelleError::ExecutionFailed("missing config".into()))?;
            let reason = req
                .get("reason")
                .and_then(|v| v.as_str())
                .ok_or_else(|| OrganelleError::ExecutionFailed("missing reason".into()))?;
            drains.push((
                model.to_string(),
                config.to_string(),
                reason.to_string(),
            ));
        }
        let mut conn = Connection::open(db_path)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("open db: {e}")))?;
        let report = drain_queue_multi(&mut conn, &drains)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("drain: {e}")))?;
        let out = serde_json::to_value(&report)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "QueueDrain"),
            out,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE chunks (id TEXT PRIMARY KEY, source_hash TEXT, text TEXT);
             CREATE TABLE embeddings (chunk_id TEXT, model TEXT, dimensions INTEGER, config TEXT, source_hash TEXT, vector BLOB, created_at TEXT, PRIMARY KEY(chunk_id, model, config));
             CREATE TABLE embedding_queue (chunk_id TEXT PRIMARY KEY, source_id TEXT, source_hash TEXT, task_id TEXT, config TEXT, state TEXT, reason TEXT);
             CREATE TABLE tasks (id TEXT PRIMARY KEY, source_id TEXT, version TEXT, operation TEXT, config TEXT, state TEXT DEFAULT 'pending', attempts INTEGER DEFAULT 0, lease_owner TEXT, lease_until TEXT, next_retry TEXT, error TEXT);",
        )
        .unwrap();
        conn
    }

    fn seed_chunk_with_embedding(
        conn: &Connection,
        cid: &str,
        model: &str,
        config: &str,
        task_id: &str,
    ) {
        conn.execute(
            "INSERT INTO chunks (id, source_hash, text) VALUES (?1, 'sh', 't')",
            [cid],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES (?1, ?2, 4, ?3, 'sh', X'00000000', 't')",
            rusqlite::params![cid, model, config],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO embedding_queue (chunk_id, task_id, config, state, reason) VALUES (?1, ?2, '', 'pending', '')",
            rusqlite::params![cid, task_id],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO tasks (id, operation, state) VALUES (?1, 'embed', 'blocked')",
            [task_id],
        )
        .unwrap();
    }

    #[test]
    fn drain_single_pair_writes_config() {
        let mut conn = setup();
        seed_chunk_with_embedding(
            &conn,
            "c1",
            "mistral-embed",
            "mistral-embed/passage/float32",
            "t1",
        );
        let r = drain_queue(
            &mut conn,
            "mistral-embed",
            "mistral-embed/passage/float32",
            "embedded by mistral-embed (mistral-embed/passage/float32); loaded 2026-11-19 from f.jsonl",
        )
        .unwrap();
        assert_eq!(r.queue_drained, 1);
        assert_eq!(r.embed_tasks_verified, 1);
        assert_eq!(r.embed_tasks_blocked_before, 1);
        assert_eq!(r.embed_tasks_blocked_after, 0);
        // The config column IS written (the one intentional divergence).
        let (state, config): (String, String) = conn
            .query_row(
                "SELECT state, config FROM embedding_queue WHERE chunk_id='c1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(state, "embedded");
        assert_eq!(config, "mistral-embed/passage/float32");
    }

    #[test]
    fn drain_multi_winner_names_queue_row() {
        let mut conn = setup();
        // Chunk embedded under BOTH gemini and cohere (dedup replaced the
        // cohere row — but here both rows exist to test drain order).
        seed_chunk_with_embedding(
            &conn,
            "c1",
            "gemini-embedding-001",
            "gemini-embedding-001/passage/float32",
            "t1",
        );
        conn.execute(
            "INSERT INTO embeddings (chunk_id, model, dimensions, config, source_hash, vector, created_at) VALUES ('c1', 'embed-english-v3.0', 4, 'embed-english-v3.0/search_document/float32', 'sh', X'00000000', 't')",
            [],
        )
        .unwrap();
        // Drains passed in the WRONG order (gemini first) — sort_drains
        // must reorder so gemini (winner) drains LAST.
        let r = drain_queue_multi(
            &mut conn,
            &[
                (
                    "gemini-embedding-001".to_string(),
                    "gemini-embedding-001/passage/float32".to_string(),
                    "reason-gemini".to_string(),
                ),
                (
                    "embed-english-v3.0".to_string(),
                    "embed-english-v3.0/search_document/float32".to_string(),
                    "reason-cohere".to_string(),
                ),
            ],
        )
        .unwrap();
        // queue_drained counts per-pair matches (2); the queue row names the
        // winner (gemini) — the LAST drain wins.
        assert_eq!(r.queue_drained, 2);
        assert_eq!(r.embed_tasks_verified, 1); // verified ONCE, not twice
        let (config, reason): (String, String) = conn
            .query_row(
                "SELECT config, reason FROM embedding_queue WHERE chunk_id='c1'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(config, "gemini-embedding-001/passage/float32");
        assert_eq!(reason, "reason-gemini");
    }

    #[test]
    fn drain_reason_template() {
        let r = drain_reason(
            "mistral-embed",
            "mistral-embed/passage/float32",
            "2026-11-19",
            &["a.jsonl".to_string(), "b.jsonl".to_string()],
        );
        assert_eq!(
            r,
            "embedded by mistral-embed (mistral-embed/passage/float32); loaded 2026-11-19 from a.jsonl+b.jsonl"
        );
    }

    #[test]
    fn membrane_smoke() {
        let o = QueueDrain;
        assert_eq!(o.name(), "queue-drain");
        assert_eq!(o.mutation_class(), MutationClass::Write);
    }
}
