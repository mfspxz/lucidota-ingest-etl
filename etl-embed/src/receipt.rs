//! Stage receipts: the embed run receipt, adopting krx-etl's
//! `RunManifest` DESIGN with SHA-256 (D1) instead of krx's blake2b-256.
//!
//! Same design as `etl-custody::receipt` (and the same three `verify()`
//! checks: manifest hash, every receipt hash, every chain link
//! `receipt[i+1].input_hash == receipt[i].output_hash`). The two crates
//! intentionally duplicate this small shape rather than sharing it:
//! each stage's receipt is its own sealed type with its own seal inputs,
//! and a shared receipt crate would couple stages' seal formats.
//! (A future `etl-receipt` crate may unify them; that is a migration,
//! not a silent swap.)

use crate::mappers::sha256_hex;
use serde::{Deserialize, Serialize};

/// Provenance for one (provider, model, dims) triple OBSERVED in a run
/// (WO-FB1-U6, integrated verbatim). Populated by the flow from the
/// provider responses it actually saw — never from config claims.
/// `sample_chunk_ids` holds at most 3 sample chunk ids per triple.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ProviderProvenance {
    pub provider: String,
    pub model: String,
    pub dimensions: usize,
    pub count: u64,
    pub sample_chunk_ids: Vec<String>,
}

/// One stage's receipt: what went in, what came out, and the hashes
/// that bind them. `receipt_id` is sha256 over the canonical JSON of
/// the other fields.
///
/// `provenance` (WO-FB1-U6) records which (provider, model, dims)
/// triples were OBSERVED producing the stage's output. It is
/// `serde(default)` + `skip_serializing_if` so old receipts (without
/// the field) still parse, and `canonical_hash` covers it ONLY when
/// present — a receipt with `provenance: None` hashes byte-identically
/// to the pre-provenance format.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageReceipt {
    pub stage: String,
    pub input_hash: String,
    pub output_hash: String,
    pub records_in: u64,
    pub records_out: u64,
    pub receipt_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Vec<ProviderProvenance>>,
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
            provenance: None,
        };
        r.receipt_id = r.canonical_hash();
        r
    }

    /// Attach observed provenance and re-seal. `provenance` is empty
    /// only when nothing was embedded (then None is kept).
    pub fn with_provenance(mut self, provenance: Vec<ProviderProvenance>) -> Self {
        if !provenance.is_empty() {
            self.provenance = Some(provenance);
            self.receipt_id = self.canonical_hash();
        }
        self
    }

    fn canonical_hash(&self) -> String {
        let mut v = serde_json::json!({
            "stage": self.stage,
            "input_hash": self.input_hash,
            "output_hash": self.output_hash,
            "records_in": self.records_in,
            "records_out": self.records_out,
        });
        // Covered ONLY when present: None hashes byte-identically to
        // the pre-provenance format (old receipts still verify).
        // `v` is a fresh json! object literal above, so the object arm
        // always matches — but a non-object here skips the insert
        // (C9) instead of panicking.
        if let Some(p) = &self.provenance {
            if let Some(obj) = v.as_object_mut() {
                obj.insert("provenance".to_string(), serde_json::to_value(p).unwrap_or_default());
            }
        }
        sha256_hex(v.to_string().as_bytes())
    }

    pub fn verify(&self) -> bool {
        self.canonical_hash() == self.receipt_id
    }
}

/// The sealed top-level receipt for one embed run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedReceipt {
    /// sha256 over (run_id, receipt ids, sealed_at).
    pub manifest_id: String,
    pub run_id: String,
    pub receipts: Vec<StageReceipt>,
    /// Unix seconds, supplied by the caller (deterministic replay: the
    /// receipt never reads the wall clock).
    pub sealed_at: i64,
}

impl EmbedReceipt {
    pub fn seal(run_id: &str, receipts: Vec<StageReceipt>, sealed_at: i64) -> Self {
        let mut m = EmbedReceipt {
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

    fn chain() -> EmbedReceipt {
        let r0 = StageReceipt::new("embed", "genesis", "h1", 0, 3);
        let r1 = StageReceipt::new("validate", "h1", "h2", 3, 3);
        let r2 = StageReceipt::new("index-gate", "h2", "h3", 3, 3);
        EmbedReceipt::seal("run-1", vec![r0, r1, r2], 1_763_000_000)
    }

    #[test]
    fn sealed_receipt_verifies() {
        let m = chain();
        assert!(m.verify());
        assert_eq!(m.receipts.len(), 3);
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
        m.receipts[1] = StageReceipt::new("validate", "WRONG", "h2", 3, 3);
        m.manifest_id = m.canonical_hash();
        assert!(!m.verify(), "broken chain link must fail");
    }

    #[test]
    fn tampered_manifest_id_fails_verify() {
        let mut m = chain();
        m.manifest_id = "0".repeat(64);
        assert!(!m.verify());
    }

    #[test]
    fn provenance_none_hashes_like_before() {
        // A receipt without provenance must hash identically to the
        // pre-provenance format: sha256 of the 5-field canonical JSON.
        let r = StageReceipt::new("embed", "genesis", "h1", 0, 3);
        let v = serde_json::json!({
            "stage": "embed",
            "input_hash": "genesis",
            "output_hash": "h1",
            "records_in": 0u64,
            "records_out": 3u64,
        });
        assert_eq!(r.receipt_id, sha256_hex(v.to_string().as_bytes()));
        assert!(r.verify());
    }

    #[test]
    fn provenance_roundtrips_and_seals() {
        let prov = vec![ProviderProvenance {
            provider: "gemini".to_string(),
            model: "gemini-embedding-001".to_string(),
            dimensions: 3072,
            count: 2,
            sample_chunk_ids: vec!["c1".to_string(), "c2".to_string()],
        }];
        let r = StageReceipt::new("embed", "genesis", "h1", 0, 3).with_provenance(prov);
        assert!(r.verify());
        let json = serde_json::to_string(&r).unwrap();
        let back: StageReceipt = serde_json::from_str(&json).unwrap();
        assert!(back.verify());
        assert_eq!(back.provenance.as_ref().unwrap().len(), 1);
        assert_eq!(back.provenance.as_ref().unwrap()[0].count, 2);
        // Tampering with provenance breaks the seal.
        let mut tampered = back.clone();
        tampered.provenance.as_mut().unwrap()[0].count = 999;
        assert!(!tampered.verify());
    }

    #[test]
    fn old_receipt_without_provenance_parses() {
        let json = r#"{"stage":"embed","input_hash":"genesis","output_hash":"h1","records_in":0,"records_out":3,"receipt_id":"x"}"#;
        let r: StageReceipt = serde_json::from_str(json).unwrap();
        assert!(r.provenance.is_none());
    }
}
