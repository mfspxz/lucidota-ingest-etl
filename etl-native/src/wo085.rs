//! WO-085 ReversibleMerges — REBUILD (Phase C).
//!
//! The stub was in-memory only (a pass-through). The rebuild persists
//! every merge to a hash-chained JSONL journal under the run dir, so a
//! merge can actually be undone: the merge record carries the full
//! pre-merge entity snapshots, and `undo` appends a reversal record
//! and returns the restored entities. Merge ids are deterministic
//! (SHA-256 of the canonical merge content), so repeating a merge is
//! idempotent. Write ops (`merge`, `undo`) are gated on `etl.write`
//! and write only to a host-approved path; `history` is ReadOnly and
//! verifies the chain on every read.

use crate::common::{
    as_object, build_manifest, failed, read_op, sha256_json, write_op, CAP_ETL_WRITE,
};
use organelle_contracts::{try_stable_id, Entity};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::path::PathBuf;

pub const CODON: &str = "rm";
pub const NAME: &str = "reversible-merges";
pub const JOURNAL_FILE: &str = "merges.jsonl";

pub struct ReversibleMerges {
    store_dir: PathBuf,
}

impl ReversibleMerges {
    pub fn new(store_dir: PathBuf) -> Self {
        ReversibleMerges { store_dir }
    }

    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-085: persistent, reversible entity merges over a hash-chained JSONL journal.",
            &[
                write_op("merge", "Merge entities into one canonical entity; appends a journal record."),
                write_op("undo", "Undo a merge by id; appends a reversal record and restores the inputs."),
                read_op("history", "Read the merge journal with chain verification."),
            ],
            vec![],
        )
    }

    fn journal_path(&self) -> PathBuf {
        self.store_dir.join(JOURNAL_FILE)
    }
}

fn record_hash(kind: &str, merge_id: &str, prev_hash: &str, body: &Value) -> String {
    sha256_json(&serde_json::json!({
        "kind": kind, "merge_id": merge_id, "prev_hash": prev_hash, "body": body,
    }))
}

fn read_journal(path: &PathBuf) -> Result<Vec<Value>, OrganelleError> {
    if !path.exists() {
        return Ok(vec![]);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| failed(format!("rm: read journal {}: {e}", path.display())))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(line).map_err(|e| {
            failed(format!("rm: journal line {} is not valid JSON: {e}", i + 1))
        })?);
    }
    Ok(out)
}

/// Verify the hash chain: every record's hash recomputes and every
/// prev_hash links to the previous record's hash.
fn verify_chain(entries: &[Value]) -> Result<(), OrganelleError> {
    let mut prev = "GENESIS".to_string();
    for (i, e) in entries.iter().enumerate() {
        let kind = e["kind"].as_str().unwrap_or("");
        let merge_id = e["merge_id"].as_str().unwrap_or("");
        let body = &e["body"];
        let expect = record_hash(kind, merge_id, &prev, body);
        if e["hash"].as_str() != Some(expect.as_str()) {
            return Err(failed(format!(
                "rm: journal chain broken at entry {i} (hash mismatch)"
            )));
        }
        if e["prev_hash"].as_str() != Some(prev.as_str()) {
            return Err(failed(format!(
                "rm: journal chain broken at entry {i} (prev_hash mismatch)"
            )));
        }
        prev = expect;
    }
    Ok(())
}

fn append_record(
    host: &dyn HostRef,
    path: &PathBuf,
    kind: &str,
    merge_id: &str,
    body: Value,
) -> Result<Value, OrganelleError> {
    // Host approval first; write ONLY to the approved path.
    let approved = host.approve_write_path(path.to_str().unwrap_or_default())?;
    if let Some(parent) = approved.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| failed(format!("rm: create store dir: {e}")))?;
    }
    let entries = read_journal(&approved)?;
    verify_chain(&entries)?;
    let prev = entries
        .last()
        .and_then(|e| e["hash"].as_str())
        .unwrap_or("GENESIS")
        .to_string();
    let hash = record_hash(kind, merge_id, &prev, &body);
    let record = serde_json::json!({
        "kind": kind,
        "merge_id": merge_id,
        "prev_hash": prev,
        "hash": hash,
        "body": body,
    });
    let line = serde_json::to_string(&record)
        .map_err(|e| failed(format!("rm: serialize record: {e}")))?;
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&approved)
        .map_err(|e| failed(format!("rm: open journal {}: {e}", approved.display())))?;
    writeln!(f, "{line}").map_err(|e| failed(format!("rm: append journal: {e}")))?;
    Ok(record)
}

fn merge_entities(inputs: &[Entity], canonical_name: &str) -> Result<Entity, OrganelleError> {
    let mut aliases: Vec<String> = Vec::new();
    let mut merged_from: Vec<String> = Vec::new();
    for e in inputs {
        for name in std::iter::once(&e.canonical_name).chain(e.aliases.iter()) {
            if name.eq_ignore_ascii_case(canonical_name) {
                continue;
            }
            if !aliases.iter().any(|a: &String| a.eq_ignore_ascii_case(name)) {
                aliases.push(name.clone());
            }
        }
        merged_from.push(e.entity_id.clone());
    }
    aliases.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));
    merged_from.sort();
    merged_from.dedup();
    let entity_id = format!(
        "ent:{}",
        try_stable_id(&canonical_name.to_lowercase())
            .map_err(|e| failed(format!("rm.merge: stable_id: {e}")))?
    );
    Ok(Entity {
        entity_id,
        canonical_name: canonical_name.to_string(),
        aliases,
        merged_from,
    })
}

impl Organelle for ReversibleMerges {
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
            "merge" | "undo" => {
                // Defense in depth: the host already gates Write ops on
                // the manifest capability; the organelle re-checks so a
                // direct handle() call can never bypass it.
                if !ctx.has(CAP_ETL_WRITE) {
                    return Err(crate::common::denied(format!(
                        "caller {} lacks capability {CAP_ETL_WRITE:?} for op {op:?}",
                        ctx.caller
                    )));
                }
                let obj = as_object(&input, &format!("rm.{op}"))?;
                let path = self.journal_path();
                if op == "merge" {
                    let raw = obj.get("entities").and_then(|v| v.as_array()).ok_or_else(
                        || failed("rm.merge: missing or non-array field \"entities\""),
                    )?;
                    if raw.len() < 2 {
                        return Err(failed("rm.merge: need at least 2 entities to merge"));
                    }
                    let mut inputs: Vec<Entity> = Vec::new();
                    for (i, v) in raw.iter().enumerate() {
                        inputs.push(serde_json::from_value(v.clone()).map_err(|e| {
                            failed(format!("rm.merge: entities[{i}] is not an Entity: {e}"))
                        })?);
                    }
                    let canonical = obj
                        .get("canonical_name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            failed("rm.merge: missing or non-string field \"canonical_name\"")
                        })?;
                    if canonical.trim().is_empty() {
                        return Err(failed("rm.merge: canonical_name must not be empty"));
                    }
                    let merged = merge_entities(&inputs, canonical)?;
                    let merge_id = format!(
                        "merge:{}",
                        sha256_json(&serde_json::json!({
                            "inputs": inputs, "canonical_name": canonical,
                        }))
                    );
                    // Idempotent: a merge with the same id already in
                    // the journal returns the recorded result.
                    let entries = read_journal(&path)?;
                    verify_chain(&entries)?;
                    if let Some(rec) = entries.iter().find(|e| {
                        e["kind"] == "merge" && e["merge_id"] == merge_id
                    }) {
                        return Ok(serde_json::json!({
                            "merge_id": merge_id,
                            "entity": rec["body"]["merged"],
                            "idempotent_replay": true,
                        }));
                    }
                    let body = serde_json::json!({
                        "inputs": inputs, "canonical_name": canonical, "merged": merged,
                    });
                    append_record(host, &path, "merge", &merge_id, body)?;
                    Ok(serde_json::json!({
                        "merge_id": merge_id,
                        "entity": merged,
                        "idempotent_replay": false,
                    }))
                } else {
                    let merge_id = obj.get("merge_id").and_then(|v| v.as_str()).ok_or_else(
                        || failed("rm.undo: missing or non-string field \"merge_id\""),
                    )?;
                    let entries = read_journal(&path)?;
                    verify_chain(&entries)?;
                    let rec = entries
                        .iter()
                        .find(|e| e["kind"] == "merge" && e["merge_id"] == merge_id)
                        .ok_or_else(|| {
                            failed(format!("rm.undo: no merge with id {merge_id:?}"))
                        })?
                        .clone();
                    if entries
                        .iter()
                        .any(|e| e["kind"] == "undo" && e["merge_id"] == merge_id)
                    {
                        return Err(failed(format!(
                            "rm.undo: merge {merge_id:?} is already undone"
                        )));
                    }
                    let restored = rec["body"]["inputs"].clone();
                    let body = serde_json::json!({ "restored": restored });
                    append_record(host, &path, "undo", merge_id, body)?;
                    Ok(serde_json::json!({
                        "merge_id": merge_id,
                        "restored": restored,
                    }))
                }
            }
            "history" => {
                let entries = read_journal(&self.journal_path())?;
                verify_chain(&entries)?;
                Ok(serde_json::json!({
                    "entries": entries,
                    "entry_count": entries.len(),
                    "chain_valid": true,
                }))
            }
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

    fn ent(id: &str, name: &str) -> Value {
        serde_json::to_value(Entity {
            entity_id: id.into(),
            canonical_name: name.into(),
            aliases: vec![],
            merged_from: vec![],
        })
        .unwrap()
    }

    fn setup(tag: &str) -> (Arc<organelle_host::Host>, PathBuf) {
        let (host, dir) = test_host(tag);
        host.register(Arc::new(ReversibleMerges::new(dir.clone())))
            .unwrap();
        (host, dir)
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&ReversibleMerges::manifest());
    }

    #[test]
    fn merge_undo_roundtrip_restores_exact_entities() {
        let (host, dir) = setup("wo085");
        let merged = host
            .call(
                &flow_ctx(),
                CODON,
                "merge",
                serde_json::json!({
                    "entities": [ent("e1", "Zack"), ent("e2", "Zachary Cameron")],
                    "canonical_name": "Zachary Cameron",
                }),
            )
            .expect("merge")
            .output;
        let merge_id = merged["merge_id"].as_str().unwrap().to_string();
        assert_eq!(merged["entity"]["canonical_name"], "Zachary Cameron");
        assert_eq!(merged["entity"]["aliases"], serde_json::json!(["Zack"]));
        assert_eq!(
            merged["entity"]["merged_from"],
            serde_json::json!(["e1", "e2"])
        );
        // Journal on disk, chain valid.
        let hist = host
            .call(&read_ctx(), CODON, "history", serde_json::json!({}))
            .expect("history")
            .output;
        assert_eq!(hist["entry_count"], 1);
        assert_eq!(hist["chain_valid"], true);
        assert!(dir.join(JOURNAL_FILE).exists());
        // Undo restores the exact inputs.
        let undone = host
            .call(
                &flow_ctx(),
                CODON,
                "undo",
                serde_json::json!({"merge_id": merge_id}),
            )
            .expect("undo")
            .output;
        assert_eq!(undone["restored"].as_array().unwrap().len(), 2);
        assert_eq!(undone["restored"][0]["entity_id"], "e1");
        assert_eq!(undone["restored"][1]["entity_id"], "e2");
        // Double undo fails.
        assert!(host
            .call(&flow_ctx(), CODON, "undo", serde_json::json!({"merge_id": merge_id}))
            .is_err());
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
    }

    #[test]
    fn merge_is_idempotent() {
        let (host, dir) = setup("wo085idem");
        let input = serde_json::json!({
            "entities": [ent("e1", "A"), ent("e2", "B")],
            "canonical_name": "A",
        });
        let first = host.call(&flow_ctx(), CODON, "merge", input.clone()).unwrap().output;
        let second = host.call(&flow_ctx(), CODON, "merge", input).unwrap().output;
        assert_eq!(first["merge_id"], second["merge_id"]);
        assert_eq!(second["idempotent_replay"], true);
        let hist = host.call(&read_ctx(), CODON, "history", serde_json::json!({})).unwrap().output;
        assert_eq!(hist["entry_count"], 1);
        cleanup(&dir);
    }

    #[test]
    fn merge_and_undo_denied_without_capability() {
        let (host, dir) = setup("wo085deny");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "merge",
            serde_json::json!({
                "entities": [ent("e1", "A"), ent("e2", "B")],
                "canonical_name": "A",
            }),
        );
        assert!(denied.is_err(), "merge without etl.write must deny");
        let denied = host.call(
            &read_ctx(),
            CODON,
            "undo",
            serde_json::json!({"merge_id": "merge:x"}),
        );
        assert!(denied.is_err(), "undo without etl.write must deny");
        // History stays open to the read context.
        assert!(host.call(&read_ctx(), CODON, "history", serde_json::json!({})).is_ok());
        cleanup(&dir);
    }

    #[test]
    fn merge_needs_two_entities() {
        let (host, dir) = setup("wo085one");
        let err = host.call(
            &flow_ctx(),
            CODON,
            "merge",
            serde_json::json!({"entities": [ent("e1", "A")], "canonical_name": "A"}),
        );
        assert!(err.is_err());
        cleanup(&dir);
    }
}
