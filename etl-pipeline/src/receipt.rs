//! Pipeline receipts: the sealed top-level receipt for one pipeline
//! run, adopting krx-etl's `RunManifest` DESIGN with SHA-256 (D1).
//!
//! Same three checks as every stage receipt (see etl-custody
//! `receipt.rs`): the manifest hash, every stage receipt hash, and
//! every chain link (`receipt[i+1].input_hash ==
//! receipt[i].output_hash`). Each pipeline stage receipt's
//! `output_hash` IS the stage's own manifest id (a hash of that
//! stage's receipts) — the pipeline receipt chains stage manifests,
//! it does not re-hash stage data.

use etl_schema::RunVersion;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// One pipeline stage's receipt: the stage's manifest id, chained.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageReceipt {
    pub stage: String,
    /// The previous stage's manifest id ("genesis" for the first).
    pub input_hash: String,
    /// This stage's manifest id.
    pub output_hash: String,
    pub records_in: u64,
    pub records_out: u64,
    pub receipt_id: String,
}

impl StageReceipt {
    pub fn new(
        stage: &str,
        input_hash: &str,
        output_hash: &str,
        records_in: u64,
        records_out: u64,
    ) -> Self {
        let mut r = StageReceipt {
            stage: stage.to_string(),
            input_hash: input_hash.to_string(),
            output_hash: output_hash.to_string(),
            records_in,
            records_out,
            receipt_id: String::new(),
        };
        r.receipt_id = r.canonical_hash();
        r
    }

    fn canonical_hash(&self) -> String {
        let v = serde_json::json!({
            "stage": self.stage,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "records_in": self.records_in,
            "records_out": self.records_out,
        });
        sha256_hex(v.to_string().as_bytes())
    }

    pub fn verify(&self) -> bool {
        self.canonical_hash() == self.receipt_id
    }
}

/// The sealed top-level receipt for one pipeline run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineReceipt {
    /// sha256 over (run_id, receipt ids, run_version, sealed_at).
    pub manifest_id: String,
    pub run_id: String,
    /// The code version that produced this receipt (CHIMNEY 10/10 D7):
    /// git commit (full + short), branch, workspace version — captured
    /// at build time, covered by the manifest seal. `#[serde(default)]`
    /// keeps pre-D7 receipts deserializable (their `manifest_id` was
    /// sealed without this field, so `verify()` on them is false —
    /// correctly: they predate version binding).
    #[serde(default)]
    pub run_version: RunVersion,
    pub receipts: Vec<StageReceipt>,
    /// Unix seconds, supplied by the caller (deterministic replay).
    pub sealed_at: i64,
}

impl PipelineReceipt {
    pub fn seal(run_id: &str, receipts: Vec<StageReceipt>, sealed_at: i64) -> Self {
        let mut m = PipelineReceipt {
            manifest_id: String::new(),
            run_id: run_id.to_string(),
            run_version: RunVersion::current(),
            receipts,
            sealed_at,
        };
        m.manifest_id = m.canonical_hash();
        m
    }

    fn canonical_hash(&self) -> String {
        let receipt_ids: Vec<&str> = self.receipts.iter().map(|r| r.receipt_id.as_str()).collect();
        let v = serde_json::json!({
            "run_id": self.run_id,
            "receipt_ids": receipt_ids,
            "run_version": self.run_version,
            "sealed_at": self.sealed_at,
        });
        sha256_hex(v.to_string().as_bytes())
    }

    /// Full verification: manifest hash, every receipt hash, every
    /// chain link.
    pub fn verify(&self) -> bool {
        if self.canonical_hash() != self.manifest_id {
            return false;
        }
        if !self.receipts.iter().all(|r| r.verify()) {
            return false;
        }
        self.receipts
            .windows(2)
            .all(|w| w[1].input_hash == w[0].output_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> PipelineReceipt {
        let r0 = StageReceipt::new("custody", "genesis", "m1", 0, 3);
        let r1 = StageReceipt::new("parse", "m1", "m2", 3, 3);
        PipelineReceipt::seal("run-1", vec![r0, r1], 1_763_000_000)
    }

    #[test]
    fn sealed_receipt_verifies() {
        assert!(chain().verify());
    }

    #[test]
    fn tampered_count_fails_verify() {
        let mut m = chain();
        m.receipts[0].records_out = 999;
        assert!(!m.verify());
    }

    #[test]
    fn broken_chain_link_fails_verify() {
        let mut m = chain();
        m.receipts[1] = StageReceipt::new("parse", "WRONG", "m2", 3, 3);
        m.manifest_id = m.canonical_hash();
        assert!(!m.verify());
    }

    #[test]
    fn sealed_receipt_binds_the_run_version() {
        // D7: every sealed receipt records the code version that
        // produced it, and the seal covers it — tampering with any
        // version field breaks verify().
        let m = chain();
        assert!(m.verify());
        assert_eq!(m.run_version, RunVersion::current());
        assert!(!m.run_version.commit.is_empty());
        assert_eq!(m.run_version.workspace_version, "0.1.0");
        let json = serde_json::to_value(&m).expect("receipt serializes");
        assert_eq!(json["run_version"]["commit"], m.run_version.commit);
        let mut tampered = m.clone();
        tampered.run_version.commit = "0".repeat(40);
        assert!(!tampered.verify());
        let mut tampered = m.clone();
        tampered.run_version.branch = "forged-branch".to_string();
        assert!(!tampered.verify());
        let mut tampered = m.clone();
        tampered.run_version.workspace_version = "9.9.9".to_string();
        assert!(!tampered.verify());
    }

    #[test]
    fn pre_version_receipt_deserializes_but_does_not_verify() {
        // D7: a pre-D7 receipt (no run_version field) still parses —
        // with `unknown` git fields — and correctly fails verify().
        let m = chain();
        let old = serde_json::json!({
            "manifest_id": m.manifest_id,
            "run_id": m.run_id,
            "receipts": m.receipts,
            "sealed_at": m.sealed_at,
        });
        let parsed: PipelineReceipt = serde_json::from_value(old).expect("old shape parses");
        assert!(!parsed.run_version.is_known());
        assert!(!parsed.verify());
    }
}
