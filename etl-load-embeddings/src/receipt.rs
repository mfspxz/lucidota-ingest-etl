//! Load receipt + final report (FB3-U6, fixed).
//!
//! The final report is the Python loader's final print, field for field, in
//! Python's key order: stats, orphan_examples, dupe_examples, queue_before,
//! queue_after, queue_drained, embed_tasks_blocked_before/after,
//! embed_tasks_verified, receipt_id, file_hashes, seconds. The Rust
//! extensions (check_order, post-load checks, dedup, provenance, audit)
//! follow as additional top-level keys; the differential harness compares the
//! Python-shaped subset.
//!
//! RECONCILIATION vs the factory U6:
//!   - `receipt_key` joined parts with `:` — WRONG vs catalogue.key() (JSON
//!     list). Fixed: [`receipt_key_single`] / [`receipt_key_mixed`] in
//!     config.rs (Python-exact, incl. the nested hashes list + `", "`
//!     separators).
//!   - The key's nested list is the hashes sorted BY VALUE
//!     (`sorted(file_hashes.values())`) — U6 used hashes in FILENAME order.
//!     Fixed.
//!   - `evidence_sha256` is the hash of the alphabetically-FIRST FILE
//!     (`file_hashes[sorted(file_hashes)[0]]`) — U6 used the first hash by
//!     VALUE. Fixed. (U6's test masked both bugs: file1→hash1, file2→hash2
//!     agree in both orders. The integrated test uses disagreeing orders.)
//!   - `now()` returned `"{secs}.{micros}"` (not ISO-8601). Fixed: chrono
//!     `now_iso()` (Python `datetime.now(timezone.utc).isoformat()` shape).
//!   - `write_receipt` ignored its `_ended_at` param (used now() instead).
//!     Fixed: the caller passes ended_at once; the receipt row and the
//!     report agree.
//!   - `execute()` returned a PLACEHOLDER report (receipt_id
//!     "placeholder_id", all zeros) — a simulation. The integrated organelle
//!     runs `write_receipt` for real.
//!   - FinalReport.queue_before/after were usize; Python prints the state→
//!     count DICTS. Fixed to HashMap<String, i64> (U5's DrainReport shape).
//!   - `seconds` is rounded to 1 decimal (Python: `round(..., 1)`).
//!   - The receipts INSERT names its columns (real names: id, operation,
//!     started_at, ended_at, status, evidence_path, evidence_sha256) — U6
//!     used a positional VALUES against a wrong test schema.
//!
//! Least privilege (CHIMNEY 10/10 D7): the receipt writer runs
//! through the narrow [`ReceiptDb`] trait (`crate::db`) — one
//! `insert_receipt` operation — never a raw `Connection`. The
//! INSERT lives in `db.rs`, verbatim what this module ran before D7.
//! The Python-exact key/evidence computation stays here.

use crate::checks::PostLoadChecks;
use crate::config::{
    receipt_key_mixed, receipt_key_single, sha256_file, LoadError, LoadStats,
};
use crate::db::{ReceiptDb, SqliteLoadDbMut};
use crate::dedup::DedupReport;
use crate::drain::DrainReport;
use crate::provenance::ProvenanceReport;
use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// One dupe example (Python: {'chunk_id': cid, 'file': path.name}, max 5).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DupeExample {
    pub chunk_id: String,
    pub file: String,
}

/// Receipt data: the receipt id + the file hashes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReceiptData {
    pub receipt_id: String,
    pub file_hashes: HashMap<String, String>,
}

/// The final report: Python's final print shape first (in Python's key
/// order), then the Rust extensions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinalReport {
    // --- Python-shaped fields (in Python's key order) ---
    pub stats: LoadStats,
    pub orphan_examples: Vec<String>,
    pub dupe_examples: Vec<DupeExample>,
    pub queue_before: HashMap<String, i64>,
    pub queue_after: HashMap<String, i64>,
    pub queue_drained: i64,
    pub embed_tasks_blocked_before: i64,
    pub embed_tasks_blocked_after: i64,
    pub embed_tasks_verified: i64,
    pub receipt_id: String,
    pub file_hashes: HashMap<String, String>,
    pub seconds: f64,
    // --- Rust extensions ---
    pub check_order: Vec<String>,
    pub chunks_in_db: u64,
    pub embeddings_before: u64,
    pub embeddings_before_global: u64,
    pub embeddings_before_divergence_note: String,
    pub input_text_proof: serde_json::Value,
    pub l2_norms: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub post_load_checks: Option<PostLoadChecks>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub drain: Option<DrainReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dedup: Option<DedupReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub provenance: Vec<ProvenanceReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rejected_files: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audit: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub loaded_pairs: Vec<(String, String)>,
}

/// SHA-256 (filename, hash) for each input file. Names are file NAMES
/// (Python's `p.name`), not full paths.
pub fn file_hashes_for(paths: &[std::path::PathBuf]) -> Result<Vec<(String, String)>, LoadError> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let name = p
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| p.display().to_string());
        let hash = sha256_file(p)?;
        out.push((name, hash));
    }
    Ok(out)
}

/// Write the load receipt into the receipts table.
///
/// `pairs`: the (model, config) pairs actually loaded, sorted. One pair →
/// the Python-exact key; several → the mixed-mode key.
/// `created_at`: the run's created_at (receipt started_at).
/// `ended_at`: the run's end time (receipt ended_at — passed once so the row
/// and the report agree).
/// `files`: (filename, sha256) per input file.
/// Runs through the narrow [`ReceiptDb`] trait — no raw DB session.
pub fn write_receipt(
    db: &mut dyn ReceiptDb,
    pairs: &[(String, String)],
    created_at: &str,
    ended_at: &str,
    files: &[(String, String)],
) -> Result<ReceiptData, LoadError> {
    let mut file_hashes: HashMap<String, String> = HashMap::new();
    for (name, hash) in files {
        file_hashes.insert(name.clone(), hash.clone());
    }
    let mut filenames: Vec<String> = file_hashes.keys().cloned().collect();
    filenames.sort();

    // Key list: hashes sorted BY VALUE (Python: sorted(file_hashes.values())).
    let mut key_hashes: Vec<String> = file_hashes.values().cloned().collect();
    key_hashes.sort();

    let receipt_id = if pairs.len() == 1 {
        receipt_key_single(&pairs[0].0, &pairs[0].1, &key_hashes)
    } else {
        receipt_key_mixed(pairs, &key_hashes)
    };

    // Scrubbed (CHIMNEY 10/10 C1): filenames come from CLI args and
    // can carry a secret-looking string. The receipt_id is NOT scrubbed:
    // it is a Python-exact key over model/config names + file hashes.
    let evidence_path = etl_scrub::scrub(&format!(
        "drive-archive-embed/work/{}",
        filenames.join("+")
    ))
    .into_owned();
    // Evidence sha: the hash of the alphabetically-FIRST FILE (Python:
    // file_hashes[sorted(file_hashes)[0]]) — NOT the first hash by value.
    let first_hash = filenames
        .first()
        .and_then(|f| file_hashes.get(f))
        .cloned()
        .unwrap_or_default();

    db.insert_receipt(&receipt_id, created_at, ended_at, &evidence_path, &first_hash)?;

    Ok(ReceiptData {
        receipt_id,
        file_hashes,
    })
}

/// LoadReceipt organelle (FB3-U6). Mutation class is Write (it INSERTs the
/// receipt). Input JSON: { "db_path": "...", "pairs": [[model, config], ...],
/// "created_at": "...", "ended_at": "...", "files": [[name, hash], ...] }.
/// Runs `write_receipt` for real (the factory returned a placeholder).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadReceipt;

impl Organelle for LoadReceipt {
    fn name(&self) -> &str {
        "load-receipt"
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
        vec![TypeRef::new(Layer::Global, "LoadReceipt")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input_text = inputs
            .first()
            .and_then(|v| v.data.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;
        let req: serde_json::Value = serde_json::from_str(input_text)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad input json: {e}")))?;
        let db_path = req
            .get("db_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing db_path".into()))?;
        let created_at = req
            .get("created_at")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing created_at".into()))?;
        let ended_at = req
            .get("ended_at")
            .and_then(|v| v.as_str())
            .ok_or_else(|| OrganelleError::ExecutionFailed("missing ended_at".into()))?;
        let mut pairs: Vec<(String, String)> = Vec::new();
        if let Some(arr) = req.get("pairs").and_then(|v| v.as_array()) {
            for p in arr {
                let m = p[0]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad pair model".into()))?;
                let c = p[1]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad pair config".into()))?;
                pairs.push((m.to_string(), c.to_string()));
            }
        }
        let mut files: Vec<(String, String)> = Vec::new();
        if let Some(arr) = req.get("files").and_then(|v| v.as_array()) {
            for f in arr {
                let n = f[0]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad file name".into()))?;
                let h = f[1]
                    .as_str()
                    .ok_or_else(|| OrganelleError::ExecutionFailed("bad file hash".into()))?;
                files.push((n.to_string(), h.to_string()));
            }
        }
        let mut db = SqliteLoadDbMut::open(std::path::Path::new(db_path))
            .map_err(|e| OrganelleError::ExecutionFailed(format!("open db: {e}")))?;
        let data = write_receipt(&mut db, &pairs, created_at, ended_at, &files)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("write_receipt: {e}")))?;
        // `data` is a concrete serializable struct, so to_value cannot
        // fail in practice — but a violated invariant is a typed error
        // (C9), never a panic.
        let data_json = serde_json::to_value(&data)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("serialize receipt: {e}")))?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "LoadReceipt"),
            data_json,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::receipt_key_single;
    use rusqlite::Connection;

    fn setup_db() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute(
            "CREATE TABLE receipts (id TEXT PRIMARY KEY, operation TEXT, started_at TEXT, ended_at TEXT, status TEXT, evidence_path TEXT, evidence_sha256 TEXT)",
            [],
        )
        .unwrap();
        conn
    }

    #[test]
    fn write_receipt_python_exact_key_and_evidence() {
        let mut conn = setup_db();
        // Filenames and hashes ordered to DISAGREE: by filename, a-file
        // comes first (hash zzz...); by hash value, 000... comes first.
        // The key's nested list sorts hashes BY VALUE; the evidence sha is
        // the hash of the FIRST FILE BY NAME.
        let files = vec![
            ("a-file.jsonl".to_string(), "zzz000".to_string()),
            ("b-file.jsonl".to_string(), "000aaa".to_string()),
        ];
        let pairs = vec![(
            "mistral-embed".to_string(),
            "mistral-embed/passage/float32".to_string(),
        )];
        let mut db = SqliteLoadDbMut::borrowed(&mut conn);
        let res = write_receipt(
            &mut db,
            &pairs,
            "2026-11-19T00:00:00+00:00",
            "2026-11-19T00:01:00+00:00",
            &files,
        )
        .unwrap();
        drop(db);

        // Key: hashes sorted by VALUE: ["000aaa", "zzz000"].
        let expected =
            receipt_key_single("mistral-embed", "mistral-embed/passage/float32", &[
                "000aaa".to_string(),
                "zzz000".to_string(),
            ]);
        assert_eq!(res.receipt_id, expected);
        // The filename-order key would differ — prove the test discriminates.
        let wrong = receipt_key_single("mistral-embed", "mistral-embed/passage/float32", &[
            "zzz000".to_string(),
            "000aaa".to_string(),
        ]);
        assert_ne!(res.receipt_id, wrong);

        let row: (String, String, String, String, String, String, String) = conn
            .query_row(
                "SELECT * FROM receipts WHERE id = ?",
                [res.receipt_id.as_str()],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                    ))
                },
            )
            .unwrap();
        assert_eq!(row.0, res.receipt_id);
        assert_eq!(row.1, "embedding_load");
        assert_eq!(row.2, "2026-11-19T00:00:00+00:00");
        assert_eq!(row.3, "2026-11-19T00:01:00+00:00");
        assert_eq!(row.4, "verified");
        assert_eq!(row.5, "drive-archive-embed/work/a-file.jsonl+b-file.jsonl");
        // Evidence sha = hash of the FIRST FILE BY NAME (a-file -> zzz000),
        // NOT the first hash by value (000aaa).
        assert_eq!(row.6, "zzz000");
    }

    #[test]
    fn receipt_idempotent() {
        let mut conn = setup_db();
        let files = vec![("f1".to_string(), "h1".to_string())];
        let pairs = vec![("m".to_string(), "c".to_string())];
        let mut db = SqliteLoadDbMut::borrowed(&mut conn);
        write_receipt(&mut db, &pairs, "t1", "t2", &files).unwrap();
        write_receipt(&mut db, &pairs, "t1", "t2", &files).unwrap();
        drop(db);
        let count: i64 = conn
            .query_row("SELECT count(*) FROM receipts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn membrane_smoke() {
        let o = LoadReceipt;
        assert_eq!(o.name(), "load-receipt");
        assert_eq!(o.mutation_class(), MutationClass::Write);
    }
}
