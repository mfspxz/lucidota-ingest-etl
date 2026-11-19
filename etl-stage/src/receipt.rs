//! Stage receipts: the staging run receipt, adopting krx-etl's
//! `RunManifest` DESIGN with SHA-256 (D1) instead of krx's blake2b-256
//! (WO-113, Phase B — verified against
//! `~/workspace/krampus-express/krx-etl/src/manifest.rs` 2026-11-18).
//!
//! Same design as `etl-custody::receipt` (and the same three `verify()`
//! checks: manifest hash, every receipt hash, every chain link
//! `receipt[i+1].input_hash == receipt[i].output_hash`). The crates
//! intentionally duplicate this small shape rather than sharing it:
//! each stage's receipt is its own sealed type with its own seal
//! inputs. (A future `etl-receipt` crate may unify them; that is a
//! migration, not a silent swap.)

use crate::mappers::sha256_hex;
use serde::{Deserialize, Serialize};

/// One stage's receipt: what went in, what came out, and the hashes
/// that bind them. `receipt_id` is sha256 over the canonical JSON of
/// the other fields.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageReceipt {
    pub stage: String,
    pub input_hash: String,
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

/// The sealed top-level receipt for one staging run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageRunReceipt {
    /// sha256 over (run_id, receipt ids, sealed_at).
    pub manifest_id: String,
    pub run_id: String,
    pub receipts: Vec<StageReceipt>,
    /// Unix seconds, supplied by the caller (deterministic replay: the
    /// receipt never reads the wall clock).
    pub sealed_at: i64,
}

impl StageRunReceipt {
    pub fn seal(run_id: &str, receipts: Vec<StageReceipt>, sealed_at: i64) -> Self {
        let mut m = StageRunReceipt {
            manifest_id: String::new(),
            run_id: run_id.to_string(),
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
            "sealed_at": self.sealed_at,
        });
        sha256_hex(v.to_string().as_bytes())
    }

    /// Full verification: manifest hash, every receipt hash, every
    /// chain link (receipt[i+1].input_hash == receipt[i].output_hash).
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

    fn chain() -> StageRunReceipt {
        let r0 = StageReceipt::new("change-detect", "genesis", "h1", 0, 3);
        let r1 = StageReceipt::new("validate", "h1", "h2", 3, 3);
        let r2 = StageReceipt::new("write", "h2", "h3", 3, 3);
        let r3 = StageReceipt::new("consistency", "h3", "h3", 3, 3);
        let r4 = StageReceipt::new("publish", "h3", "h4", 3, 3);
        StageRunReceipt::seal("run-1", vec![r0, r1, r2, r3, r4], 1_763_000_000)
    }

    #[test]
    fn sealed_receipt_verifies() {
        let m = chain();
        assert!(m.verify());
        assert_eq!(m.receipts.len(), 5);
    }

    #[test]
    fn tampered_count_fails_verify() {
        let mut m = chain();
        m.receipts[2].records_out = 999;
        assert!(!m.verify());
    }

    #[test]
    fn broken_chain_link_fails_verify() {
        let mut m = chain();
        m.receipts[2] = StageReceipt::new("write", "WRONG", "h3", 3, 3);
        m.manifest_id = m.canonical_hash();
        assert!(!m.verify(), "broken chain link must fail");
    }

    #[test]
    fn tampered_manifest_id_fails_verify() {
        let mut m = chain();
        m.manifest_id = "0".repeat(64);
        assert!(!m.verify());
    }
}
