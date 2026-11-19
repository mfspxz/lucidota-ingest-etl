//! WO-117 BatchReplay — REBUILD (Phase C).
//!
//! The stub returned the batch untouched. The rebuild replays a real
//! receipt chain into the real state store: every receipt's output
//! hash is recomputed from its payload (SHA-256 of canonical JSON),
//! every chain link is checked (`receipt[i+1].input_hash ==
//! receipt[i].output_hash`), sequences must be contiguous from 0, and
//! only then are the payload operations (`put`/`delete` on the kv
//! table) applied in a single transaction, with the receipts
//! themselves recorded. A broken chain or a tampered payload fails
//! before any state changes. `state` reads the rebuilt kv table.

use crate::common::{
    as_object, build_manifest, failed, read_op, sha256_json, write_op, CAP_ETL_WRITE,
};
use crate::store::{open_state_db, open_state_db_readonly, state_db_path};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const CODON: &str = "br";
pub const NAME: &str = "batch-replay";

pub struct BatchReplay {
    store_dir: PathBuf,
}

impl BatchReplay {
    pub fn new(store_dir: PathBuf) -> Self {
        BatchReplay { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-117: replay a verified receipt chain into the state store and read the rebuilt state.",
            &[
                write_op("replay", "Verify a receipt chain and apply its operations to the kv store."),
                read_op("state", "Read the rebuilt kv state."),
            ],
            vec![],
        )
    }
}

struct Receipt {
    seq: i64,
    input_hash: String,
    output_hash: String,
    payload: Value,
}

fn parse_receipts(input: &Value) -> Result<Vec<Receipt>, OrganelleError> {
    let obj = as_object(input, "br.replay")?;
    let raw = obj.get("receipts").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("br.replay: missing or non-array field \"receipts\"")
    })?;
    if raw.is_empty() {
        return Err(failed("br.replay: need at least one receipt"));
    }
    let mut out = Vec::with_capacity(raw.len());
    for (i, v) in raw.iter().enumerate() {
        let what = format!("br.replay: receipts[{i}]");
        let o = v.as_object().ok_or_else(|| failed(format!("{what}: not an object")))?;
        let seq = o.get("seq").and_then(|x| x.as_i64()).ok_or_else(|| {
            failed(format!("{what}: missing or non-integer field \"seq\""))
        })?;
        let input_hash = o
            .get("input_hash")
            .and_then(|x| x.as_str())
            .ok_or_else(|| failed(format!("{what}: missing or non-string field \"input_hash\"")))?
            .to_string();
        let output_hash = o
            .get("output_hash")
            .and_then(|x| x.as_str())
            .ok_or_else(|| failed(format!("{what}: missing or non-string field \"output_hash\"")))?
            .to_string();
        let payload = o.get("payload").cloned().ok_or_else(|| {
            failed(format!("{what}: missing field \"payload\""))
        })?;
        out.push(Receipt {
            seq,
            input_hash,
            output_hash,
            payload,
        });
    }
    // Contiguous sequences from 0, in order.
    for (i, r) in out.iter().enumerate() {
        if r.seq != i as i64 {
            return Err(failed(format!(
                "br.replay: receipts[{}] has seq {}, expected {} (sequences must be contiguous from 0)",
                i, r.seq, i
            )));
        }
    }
    Ok(out)
}

fn verify_receipts(receipts: &[Receipt]) -> Result<(), OrganelleError> {
    for (i, r) in receipts.iter().enumerate() {
        let recomputed = sha256_json(&r.payload);
        if recomputed != r.output_hash {
            return Err(failed(format!(
                "br.replay: receipt seq {} output_hash mismatch (stored {}, recomputed {}) — payload tampered or mis-hashed",
                r.seq, r.output_hash, recomputed
            )));
        }
        if i > 0 && r.input_hash != receipts[i - 1].output_hash {
            return Err(failed(format!(
                "br.replay: chain broken at seq {} (input_hash {} != previous output_hash {})",
                r.seq, r.input_hash, receipts[i - 1].output_hash
            )));
        }
    }
    Ok(())
}

fn apply_payload(
    conn: &rusqlite::Connection,
    payload: &Value,
    seq: i64,
) -> Result<(), OrganelleError> {
    let what = format!("br.replay: payload of receipt seq {seq}");
    let o = payload
        .as_object()
        .ok_or_else(|| failed(format!("{what}: not an object")))?;
    let op = o
        .get("op")
        .and_then(|x| x.as_str())
        .ok_or_else(|| failed(format!("{what}: missing or non-string field \"op\"")))?;
    let key = o
        .get("key")
        .and_then(|x| x.as_str())
        .ok_or_else(|| failed(format!("{what}: missing or non-string field \"key\"")))?;
    match op {
        "put" => {
            let value = o.get("value").ok_or_else(|| {
                failed(format!("{what}: put is missing field \"value\""))
            })?;
            let value_str = match value {
                Value::String(s) => s.clone(),
                other => serde_json::to_string(other)
                    .map_err(|e| failed(format!("{what}: value does not serialize: {e}")))?,
            };
            conn.execute(
                "INSERT OR REPLACE INTO kv (key, value) VALUES (?1, ?2)",
                rusqlite::params![key, value_str],
            )
            .map_err(|e| failed(format!("{what}: kv put: {e}")))?;
        }
        "delete" => {
            conn.execute("DELETE FROM kv WHERE key = ?1", rusqlite::params![key])
                .map_err(|e| failed(format!("{what}: kv delete: {e}")))?;
        }
        other => {
            return Err(failed(format!(
                "{what}: unknown operation {other:?} (want \"put\" or \"delete\")"
            )));
        }
    }
    Ok(())
}

fn replay(
    ctx: &CallContext,
    host: &dyn HostRef,
    store_dir: &PathBuf,
    input: &Value,
) -> Result<Value, OrganelleError> {
    if !ctx.has(CAP_ETL_WRITE) {
        return Err(crate::common::denied(format!(
            "caller {} lacks capability {CAP_ETL_WRITE:?} for op \"replay\"",
            ctx.caller
        )));
    }
    let receipts = parse_receipts(input)?;
    // Verify the whole chain BEFORE touching any state.
    verify_receipts(&receipts)?;
    // Validate every payload's shape before applying any of them.
    for r in &receipts {
        let o = r.payload.as_object().ok_or_else(|| {
            failed(format!("br.replay: payload of receipt seq {} is not an object", r.seq))
        })?;
        match o.get("op").and_then(|x| x.as_str()) {
            Some("put") => {
                if !o.contains_key("value") || !o.contains_key("key") {
                    return Err(failed(format!(
                        "br.replay: put payload of receipt seq {} needs \"key\" and \"value\"",
                        r.seq
                    )));
                }
            }
            Some("delete") => {
                if !o.contains_key("key") {
                    return Err(failed(format!(
                        "br.replay: delete payload of receipt seq {} needs \"key\"",
                        r.seq
                    )));
                }
            }
            other => {
                return Err(failed(format!(
                    "br.replay: payload of receipt seq {} has unknown op {other:?}",
                    r.seq
                )));
            }
        }
    }
    let approved = host.approve_write_path(state_db_path(store_dir).to_str().unwrap_or_default())?;
    let mut conn = open_state_db(&approved).map_err(|e| failed(format!("br.replay: {e}")))?;
    let tx = conn
        .transaction()
        .map_err(|e| failed(format!("br.replay: begin transaction: {e}")))?;
    for r in &receipts {
        apply_payload(&tx, &r.payload, r.seq)?;
        tx.execute(
            "INSERT OR REPLACE INTO receipts (seq, input_hash, output_hash, payload) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![
                r.seq,
                r.input_hash,
                r.output_hash,
                serde_json::to_string(&r.payload).unwrap_or_default(),
            ],
        )
        .map_err(|e| failed(format!("br.replay: record receipt {}: {e}", r.seq)))?;
    }
    tx.commit()
        .map_err(|e| failed(format!("br.replay: commit: {e}")))?;
    // Read back the rebuilt state from the store.
    let snapshot = read_state(store_dir)?;
    let head = receipts.last().map(|r| r.output_hash.clone()).unwrap_or_default();
    let batch = Batch {
        batch_id: format!(
            "replay-{}",
            sha256_json(&serde_json::json!({"receipts": input["receipts"]}))
        ),
        stage: Stage::Validated,
        manifest_hash: sha256_json(&serde_json::json!({"state": snapshot})),
        receipt_chain_head: head,
    };
    Ok(serde_json::json!({
        "batch": batch,
        "applied": receipts.len(),
        "state": snapshot,
    }))
}

fn read_state(store_dir: &PathBuf) -> Result<BTreeMap<String, String>, OrganelleError> {
    let conn = open_state_db_readonly(&state_db_path(store_dir))
        .map_err(|e| failed(format!("br.state: {e}")))?;
    let mut stmt = conn
        .prepare("SELECT key, value FROM kv ORDER BY key")
        .map_err(|e| failed(format!("br.state: prepare: {e}")))?;
    let rows = stmt
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .map_err(|e| failed(format!("br.state: rows: {e}")))?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (k, v) = row.map_err(|e| failed(format!("br.state: row: {e}")))?;
        out.insert(k, v);
    }
    Ok(out)
}

impl Organelle for BatchReplay {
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
            "replay" => replay(ctx, host, &self.store_dir, &input),
            "state" => Ok(serde_json::json!({ "state": read_state(&self.store_dir)? })),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use std::sync::Arc;

    /// Build a correctly hashed chain from payloads.
    fn chain(payloads: Vec<Value>) -> Value {
        let mut receipts = Vec::new();
        let mut prev = "GENESIS".to_string();
        for (i, p) in payloads.into_iter().enumerate() {
            let out = sha256_json(&p);
            receipts.push(serde_json::json!({
                "seq": i, "input_hash": prev, "output_hash": out, "payload": p,
            }));
            prev = out;
        }
        serde_json::json!({"receipts": receipts})
    }

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(BatchReplay::new(dir.clone()))).unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&BatchReplay::manifest());
    }

    #[test]
    fn replay_puts_and_delete_rebuild_state() {
        let (host, dir) = setup("wo117");
        let input = chain(vec![
            serde_json::json!({"op": "put", "key": "a", "value": "1"}),
            serde_json::json!({"op": "put", "key": "b", "value": "2"}),
            serde_json::json!({"op": "delete", "key": "a"}),
            serde_json::json!({"op": "put", "key": "b", "value": "3"}),
        ]);
        let out = host.call(&flow_ctx(), CODON, "replay", input).expect("replay").output;
        assert_eq!(out["applied"], 4);
        assert_eq!(out["state"], serde_json::json!({"b": "3"}));
        // `state` reads the same rebuilt state back.
        let st = host.call(&read_ctx(), CODON, "state", serde_json::json!({})).unwrap().output;
        assert_eq!(st["state"], serde_json::json!({"b": "3"}));
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn tampered_payload_hash_rejected_before_any_write() {
        let (host, dir) = setup("wo117tamper");
        let mut input = chain(vec![
            serde_json::json!({"op": "put", "key": "a", "value": "1"}),
            serde_json::json!({"op": "put", "key": "b", "value": "2"}),
        ]);
        // Tamper the second payload without rehashing.
        input["receipts"][1]["payload"]["value"] = serde_json::json!("HACKED");
        assert!(host.call(&flow_ctx(), CODON, "replay", input).is_err());
        // No state was written: the store has no kv rows (state fails —
        // the DB was never created because verification precedes open).
        assert!(host.call(&read_ctx(), CODON, "state", serde_json::json!({})).is_err());
        cleanup(&dir);
    }

    #[test]
    fn broken_chain_link_rejected() {
        let (host, dir) = setup("wo117link");
        let mut input = chain(vec![
            serde_json::json!({"op": "put", "key": "a", "value": "1"}),
            serde_json::json!({"op": "put", "key": "b", "value": "2"}),
        ]);
        input["receipts"][1]["input_hash"] = serde_json::json!("deadbeef");
        assert!(host.call(&flow_ctx(), CODON, "replay", input).is_err());
        cleanup(&dir);
    }

    #[test]
    fn noncontiguous_sequence_rejected() {
        let (host, dir) = setup("wo117seq");
        let mut input = chain(vec![
            serde_json::json!({"op": "put", "key": "a", "value": "1"}),
            serde_json::json!({"op": "put", "key": "b", "value": "2"}),
        ]);
        input["receipts"][1]["seq"] = serde_json::json!(7);
        assert!(host.call(&flow_ctx(), CODON, "replay", input).is_err());
        cleanup(&dir);
    }

    #[test]
    fn replay_denied_without_capability() {
        let (host, dir) = setup("wo117deny");
        let input = chain(vec![serde_json::json!({"op": "put", "key": "a", "value": "1"})]);
        let denied = host.call(&read_ctx(), CODON, "replay", input);
        assert!(denied.is_err(), "replay without etl.write must deny");
        cleanup(&dir);
    }
}
