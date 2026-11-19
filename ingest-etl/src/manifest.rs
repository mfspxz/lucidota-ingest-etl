//! Run manifest: the sealed top-level receipt for a pipeline run.
//!
//! The manifest binds every stage receipt under one id. `verify()`
//! re-checks three things: the manifest hash, every stage receipt hash,
//! and every stage-to-stage chain link. If any one breaks, the answer is
//! "where did this data come from" is unknown — fail closed.

use chrono::{DateTime, Utc};
use etl_schema::ContractRef;
use serde::{Deserialize, Serialize};

use crate::receipt::{StageReceipt, ETL_PIPELINE_VERSION};

/// The sealed top-level receipt for one pipeline run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    /// blake2b-256 over (run_id, pipeline_version, receipt ids, contracts,
    /// sealed_at).
    pub manifest_id: String,
    pub run_id: String,
    pub pipeline_version: String,
    pub receipts: Vec<StageReceipt>,
    /// Schema contracts enforced during the run, as `{name, version}`
    /// refs (CHIMNEY 10/10 C5). Covered by the manifest hash: editing the
    /// contract list after sealing breaks `verify()`, so a run's audit
    /// claim is tamper-evident. Empty when no stage reported a contract.
    /// `#[serde(default)]` keeps pre-contracts manifests deserializable
    /// (their `manifest_id` was sealed without this field, so `verify()`
    /// on them is false — correctly: they predate contract auditing).
    #[serde(default)]
    pub contracts: Vec<ContractRef>,
    pub sealed_at: DateTime<Utc>,
}

impl RunManifest {
    pub fn seal(run_id: &str, receipts: Vec<StageReceipt>) -> Self {
        Self::seal_with_contracts(run_id, receipts, Vec::new())
    }

    pub fn seal_with_contracts(
        run_id: &str,
        receipts: Vec<StageReceipt>,
        contracts: Vec<ContractRef>,
    ) -> Self {
        let mut m = RunManifest {
            manifest_id: String::new(),
            run_id: run_id.to_string(),
            pipeline_version: ETL_PIPELINE_VERSION.to_string(),
            receipts,
            contracts,
            sealed_at: Utc::now(),
        };
        m.manifest_id = m.canonical_hash();
        m
    }

    fn canonical_hash(&self) -> String {
        let receipt_ids: Vec<&str> = self.receipts.iter().map(|r| r.receipt_id.as_str()).collect();
        let v = serde_json::json!({
            "run_id": self.run_id,
            "pipeline_version": self.pipeline_version,
            "receipt_ids": receipt_ids,
            "contracts": self.contracts,
            "sealed_at": self.sealed_at.to_rfc3339(),
        });
        crate::hash::content_hash(v.to_string().as_bytes())
    }

    /// Full verification: manifest hash, every receipt hash, every chain
    /// link (receipt[i+1].input_hash == receipt[i].output_hash).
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
    use crate::checks::Check;
    use crate::pipeline::{Pipeline, PipelineError};
    use crate::stage::{Metrics, Record, Stage, StageError, StageKind, StageOutput};

    struct ExtractAll {
        n: usize,
    }
    impl Stage for ExtractAll {
        fn id(&self) -> &str {
            "extract-all"
        }
        fn kind(&self) -> StageKind {
            StageKind::Extract
        }
        fn run(&self, _input: &[Record]) -> Result<StageOutput, StageError> {
            let records = (0..self.n)
                .map(|i| Record::new(serde_json::json!({"n": i})))
                .collect();
            Ok(StageOutput {
                records,
                metrics: Metrics::default(),
            })
        }
    }

    struct PassThrough;
    impl Stage for PassThrough {
        fn id(&self) -> &str {
            "pass-through"
        }
        fn kind(&self) -> StageKind {
            StageKind::Transform
        }
        fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
            Ok(StageOutput {
                records: input.to_vec(),
                metrics: Metrics::default(),
            })
        }
    }

    struct Bounded {
        min: usize,
        max: usize,
    }
    impl Stage for Bounded {
        fn id(&self) -> &str {
            "bounded"
        }
        fn kind(&self) -> StageKind {
            StageKind::Transform
        }
        fn checks(&self) -> Vec<Check> {
            vec![Check::RowCountBounds {
                min: self.min,
                max: self.max,
            }]
        }
        fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
            Ok(StageOutput {
                records: input.to_vec(),
                metrics: Metrics::default(),
            })
        }
    }

    struct Collect;
    impl Stage for Collect {
        fn id(&self) -> &str {
            "collect"
        }
        fn kind(&self) -> StageKind {
            StageKind::Load
        }
        fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
            Ok(StageOutput {
                records: input.to_vec(),
                metrics: Metrics::default(),
            })
        }
    }

    #[test]
    fn chain_links_hold_and_manifest_verifies() {
        let m = Pipeline::new("test-run-1")
            .add(ExtractAll { n: 3 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        assert!(m.verify());
        assert_eq!(m.receipts.len(), 3);
        assert_eq!(m.receipts[1].input_hash, m.receipts[0].output_hash);
        assert_eq!(m.receipts[2].input_hash, m.receipts[1].output_hash);
        assert_eq!(m.receipts[0].records_out, 3);
    }

    #[test]
    fn failing_check_aborts_with_no_manifest() {
        let err = Pipeline::new("test-run-2")
            .add(ExtractAll { n: 3 })
            .add(Bounded { min: 100, max: 200 })
            .add(Collect)
            .run("genesis")
            .expect_err("check must fail closed");
        assert!(matches!(err, PipelineError::CheckFailed { .. }));
    }

    #[test]
    fn tampered_payload_changes_output_hash() {
        let mut records = vec![Record::new(serde_json::json!({"a": 1}))];
        let h1 = crate::stage::hash_records(&records);
        records[0].payload = serde_json::json!({"a": 2});
        let h2 = crate::stage::hash_records(&records);
        assert_ne!(h1, h2);
    }

    #[test]
    fn tampered_receipt_fails_verify() {
        let mut m = Pipeline::new("test-run-3")
            .add(ExtractAll { n: 2 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        m.receipts[0].records_out = 999;
        assert!(!m.verify());
    }

    #[test]
    fn ordering_violations_rejected() {
        let bad_first = Pipeline::new("bad")
            .add(PassThrough)
            .add(Collect)
            .run("genesis");
        assert!(matches!(bad_first, Err(PipelineError::Ordering(_))));
        let bad_last = Pipeline::new("bad2")
            .add(ExtractAll { n: 1 })
            .add(PassThrough)
            .run("genesis");
        assert!(matches!(bad_last, Err(PipelineError::Ordering(_))));
    }

    #[test]
    fn pipeline_collects_stage_contracts_into_manifest() {
        struct Contracted;
        impl Stage for Contracted {
            fn id(&self) -> &str {
                "contracted"
            }
            fn kind(&self) -> StageKind {
                StageKind::Transform
            }
            fn contracts(&self) -> Vec<etl_schema::ContractRef> {
                vec![etl_schema::ContractRef {
                    name: "chunk".into(),
                    version: "1.0.0".into(),
                }]
            }
            fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
                Ok(StageOutput {
                    records: input.to_vec(),
                    metrics: Metrics::default(),
                })
            }
        }
        let m = Pipeline::new("test-run-contracts")
            .add(ExtractAll { n: 2 })
            .add(Contracted)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        assert!(m.verify());
        assert_eq!(m.contracts.len(), 1);
        assert_eq!(m.contracts[0].name, "chunk");
        assert_eq!(m.contracts[0].version, "1.0.0");
        // The sealed manifest validates against the shipped manifest
        // contract — the contract matches the actual struct shape.
        let v = serde_json::to_value(&m).expect("manifest serializes");
        etl_schema::manifest_contract()
            .expect("manifest contract parses")
            .validate(&v)
            .expect("sealed manifest must satisfy its contract");
        // Tampering with the contract list breaks verification: the
        // audit claim is tamper-evident.
        let mut tampered = m.clone();
        tampered.contracts.clear();
        assert!(!tampered.verify());
    }
}
