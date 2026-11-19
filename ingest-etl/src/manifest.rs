//! Run manifest: the sealed top-level receipt for a pipeline run.
//!
//! The manifest binds every stage receipt under one id. `verify()`
//! re-checks three things: the manifest hash, every stage receipt hash,
//! and every stage-to-stage chain link. If any one breaks, the answer is
//! "where did this data come from" is unknown — fail closed.

use chrono::{DateTime, Utc};
use etl_monitor::MonitorReport;
use etl_schema::{ContractRef, RunVersion};
use serde::{Deserialize, Serialize};

use crate::receipt::{StageReceipt, ETL_PIPELINE_VERSION};

/// The sealed top-level receipt for one pipeline run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    /// blake2b-256 over (run_id, pipeline_version, receipt ids, contracts,
    /// run_version, sealed_at).
    pub manifest_id: String,
    pub run_id: String,
    pub pipeline_version: String,
    /// The code version that produced this receipt (CHIMNEY 10/10 D7):
    /// git commit (full + short), branch, workspace version — captured
    /// at build time, covered by the manifest seal. `#[serde(default)]`
    /// keeps pre-D7 manifests deserializable (their `manifest_id` was
    /// sealed without this field, so `verify()` on them is false —
    /// correctly: they predate version binding, same precedent as the
    /// C5 `contracts` field).
    #[serde(default)]
    pub run_version: RunVersion,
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
    /// Five-pillar monitor report (C8), present when the run was
    /// monitored. An informational assessment, NOT covered by the
    /// manifest hash: the hash seals the receipt chain (evidence);
    /// the monitors section is a derived judgement over it, so it
    /// rides in the manifest JSON without changing what the seal
    /// proves. Old manifests without the field deserialize to None.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitors: Option<MonitorReport>,
}

impl RunManifest {
    pub fn seal(run_id: &str, receipts: Vec<StageReceipt>) -> Self {
        Self::seal_full(run_id, receipts, Vec::new(), None)
    }

    /// Seal with schema contracts attached (C5).
    pub fn seal_with_contracts(
        run_id: &str,
        receipts: Vec<StageReceipt>,
        contracts: Vec<ContractRef>,
    ) -> Self {
        Self::seal_full(run_id, receipts, contracts, None)
    }

    /// Seal with a monitor report attached (see `Pipeline::monitored`).
    pub fn seal_with_monitors(
        run_id: &str,
        receipts: Vec<StageReceipt>,
        monitors: Option<MonitorReport>,
    ) -> Self {
        Self::seal_full(run_id, receipts, Vec::new(), monitors)
    }

    /// Seal with both schema contracts and a monitor report
    /// (C5 + C8 merge: the pipeline collects contracts from its stages
    /// and a report from its monitor in the same run).
    pub fn seal_with_contracts_and_monitors(
        run_id: &str,
        receipts: Vec<StageReceipt>,
        contracts: Vec<ContractRef>,
        monitors: Option<MonitorReport>,
    ) -> Self {
        Self::seal_full(run_id, receipts, contracts, monitors)
    }

    fn seal_full(
        run_id: &str,
        receipts: Vec<StageReceipt>,
        contracts: Vec<ContractRef>,
        monitors: Option<MonitorReport>,
    ) -> Self {
        let mut m = RunManifest {
            manifest_id: String::new(),
            run_id: run_id.to_string(),
            pipeline_version: ETL_PIPELINE_VERSION.to_string(),
            run_version: RunVersion::current(),
            receipts,
            contracts,
            sealed_at: Utc::now(),
            monitors,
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
            "run_version": self.run_version,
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
                    version: "1.1.0".into(),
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
        assert_eq!(m.contracts[0].version, "1.1.0");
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

    #[test]
    fn monitored_run_seals_monitors_section() {
        let monitor = crate::Monitor::new("test-run-m1", chrono::Utc::now().timestamp());
        let m = Pipeline::new("test-run-m1")
            .monitored(monitor)
            .add(ExtractAll { n: 3 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        assert!(m.verify(), "monitored manifest still verifies");
        let monitors = m.monitors.as_ref().expect("monitors section present");
        assert_eq!(monitors.run_id, "test-run-m1");
        assert_eq!(
            monitors.pillars.volume.status,
            etl_monitor::Status::Ok,
            "3 records in, 3 out"
        );
        assert_eq!(
            monitors.pillars.lineage.status,
            etl_monitor::Status::Ok,
            "3 stages, chain verified"
        );
        // No contract in force on this run: schema WARNs, honestly.
        assert_eq!(monitors.pillars.schema.status, etl_monitor::Status::Warn);
        // The section lands in the manifest JSON under "monitors".
        let json = serde_json::to_value(&m).expect("manifest serializes");
        assert_eq!(json["monitors"]["pillars"]["volume"]["status"], "ok");
        assert_eq!(json["monitors"]["worst"], "warn");
    }

    #[test]
    fn monitored_contracted_run_reports_schema_ok() {
        // C8ing: the pipeline feeds the monitor the contracts its
        // stages record, so a contracted run's schema pillar is OK
        // with the refs — not the uncontracted WARN of the bare test
        // stages above.
        struct Contracted;
        impl Stage for Contracted {
            fn id(&self) -> &str {
                "contracted"
            }
            fn kind(&self) -> StageKind {
                StageKind::Transform
            }
            fn contracts(&self) -> Vec<etl_schema::ContractRef> {
                vec![
                    etl_schema::ContractRef {
                        name: "manifest".into(),
                        version: "1.3.0".into(),
                    },
                    etl_schema::ContractRef {
                        name: "chunk".into(),
                        version: "1.1.0".into(),
                    },
                ]
            }
            fn run(&self, input: &[Record]) -> Result<StageOutput, StageError> {
                Ok(StageOutput {
                    records: input.to_vec(),
                    metrics: Metrics::default(),
                })
            }
        }
        let monitor = crate::Monitor::new("test-run-m4", chrono::Utc::now().timestamp());
        let m = Pipeline::new("test-run-m4")
            .monitored(monitor)
            .add(ExtractAll { n: 2 })
            .add(Contracted)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        let monitors = m.monitors.as_ref().expect("monitors section present");
        assert_eq!(monitors.pillars.schema.status, etl_monitor::Status::Ok);
        assert_eq!(
            monitors.pillars.schema.details["contracts"][0],
            "chunk@1.1.0"
        );
        assert_eq!(
            monitors.pillars.schema.details["contracts"][1],
            "manifest@1.3.0"
        );
    }

    #[test]
    fn monitored_run_records_freshness_from_extract_output() {
        // C8ing: the Extract stage's output records carry rel_path +
        // mtime_unix (WalkStage); the monitor hook records them as
        // the run's inputs, so freshness judges real mtimes.
        struct ExtractFiles;
        impl Stage for ExtractFiles {
            fn id(&self) -> &str {
                "walk"
            }
            fn kind(&self) -> StageKind {
                StageKind::Extract
            }
            fn run(&self, _input: &[Record]) -> Result<StageOutput, StageError> {
                let now = chrono::Utc::now().timestamp();
                let records = ["a.md", "b.md"]
                    .iter()
                    .map(|rel| {
                        Record::new(serde_json::json!({
                            "kind": "file", "rel_path": rel, "mtime_unix": now,
                        }))
                    })
                    .collect();
                Ok(StageOutput {
                    records,
                    metrics: Metrics::default(),
                })
            }
        }
        let monitor = crate::Monitor::new("test-run-m5", chrono::Utc::now().timestamp());
        let m = Pipeline::new("test-run-m5")
            .monitored(monitor)
            .add(ExtractFiles)
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        let monitors = m.monitors.as_ref().expect("monitors section present");
        assert_eq!(
            monitors.pillars.freshness.status,
            etl_monitor::Status::Ok,
            "fresh fixture mtimes are fresh"
        );
        assert_eq!(monitors.pillars.freshness.details["inputs"], 2);
        assert_eq!(monitors.pillars.freshness.details["newest_age_days"], 0);
    }

    #[test]
    fn monitored_run_surfaces_chunk_quarantine_events() {
        // C8ing: a genuine ChunkStage contract quarantine (1 of 2
        // chunks — a wrong-typed inherited frontmatter value, the C5
        // trigger) reaches the monitor's quality details as a
        // sub-record event: the reasons map names the violation, and
        // the doc-level rate stays untouched (a chunk rate over a
        // doc denominator would be meaningless).
        use crate::ingest_stages::ChunkStage;
        use crate::quarantine::drain_quarantine;
        let _ = drain_quarantine();
        struct ExtractNormalized;
        impl Stage for ExtractNormalized {
            fn id(&self) -> &str {
                "extract-normalized"
            }
            fn kind(&self) -> StageKind {
                StageKind::Extract
            }
            fn run(&self, _input: &[Record]) -> Result<StageOutput, StageError> {
                let now = chrono::Utc::now().timestamp();
                // One good file, one whose chunk inherits a
                // non-string source_created (the C5 quarantine
                // trigger — see chunk_stage_quarantines_...).
                let good = Record::new(serde_json::json!({
                    "kind": "file", "corpus": "test", "rel_path": "ok.md",
                    "size_bytes": 6, "mtime_unix": now,
                    "sha256_raw": "aa", "content_id": "cc",
                    "text_norm": "hello\n", "text_norm_chars": 6,
                    "source_created": serde_json::Value::Null,
                    "source_published": serde_json::Value::Null,
                }));
                let bad = Record::new(serde_json::json!({
                    "kind": "file", "corpus": "test", "rel_path": "bad.md",
                    "size_bytes": 6, "mtime_unix": now,
                    "sha256_raw": "bb", "content_id": "dd",
                    "text_norm": "hello\n", "text_norm_chars": 6,
                    "source_created": 42,
                    "source_published": serde_json::Value::Null,
                }));
                Ok(StageOutput {
                    records: vec![good, bad],
                    metrics: Metrics::default(),
                })
            }
        }
        let monitor = crate::Monitor::new("test-run-m6", chrono::Utc::now().timestamp());
        let m = Pipeline::new("test-run-m6")
            .monitored(monitor)
            .add(ExtractNormalized)
            .add(ChunkStage {
                size: 2000,
                overlap: 200,
            })
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        let monitors = m.monitors.as_ref().expect("monitors section present");
        let q = &monitors.pillars.quality;
        assert_eq!(q.details["quarantine_events"], 1);
        assert_eq!(q.details["quarantined_records"], 0);
        assert!(
            q.details["reasons"]
                .as_object()
                .expect("reasons map")
                .keys()
                .any(|r| r.contains("source_created")),
            "reason must name the violated field: {}",
            q.details["reasons"]
        );
        // Sub-record events surface without failing the doc-level
        // pillar — and the chunk stage's 2 -> 3 expansion is a 0%
        // drop, not a volume verdict.
        assert_eq!(q.status, etl_monitor::Status::Ok);
        assert_eq!(monitors.pillars.volume.status, etl_monitor::Status::Ok);
        let _ = drain_quarantine();
    }

    #[test]
    fn zero_input_monitored_run_flags_volume_fail() {
        let monitor = crate::Monitor::new("test-run-m2", chrono::Utc::now().timestamp());
        let m = Pipeline::new("test-run-m2")
            .monitored(monitor)
            .add(ExtractAll { n: 0 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("empty run still seals");
        let monitors = m.monitors.as_ref().expect("monitors section present");
        assert_eq!(
            monitors.pillars.volume.status,
            etl_monitor::Status::Fail,
            "zero-input run must flag volume FAIL, not silently succeed"
        );
        assert_eq!(monitors.worst, etl_monitor::Status::Fail);
    }

    #[test]
    fn unmonitored_manifest_has_no_monitors_key() {
        let m = Pipeline::new("test-run-m3")
            .add(ExtractAll { n: 1 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        assert!(m.monitors.is_none());
        let json = serde_json::to_value(&m).expect("manifest serializes");
        assert!(json.get("monitors").is_none(), "absent, not null");
        // And an old manifest without the field still deserializes.
        let old = serde_json::json!({
            "manifest_id": m.manifest_id,
            "run_id": m.run_id,
            "pipeline_version": m.pipeline_version,
            "receipts": m.receipts,
            "sealed_at": m.sealed_at,
        });
        let parsed: crate::RunManifest =
            serde_json::from_value(old.clone()).expect("old shape parses");
        assert!(parsed.monitors.is_none());
        // D7: the old shape has no run_version, so it deserializes
        // with `unknown` git fields — and does NOT verify (it predates
        // version binding; same precedent as the C5 contracts field).
        // With the sealed run_version restored, the same JSON verifies.
        assert!(!parsed.verify());
        assert!(!parsed.run_version.is_known());
        let mut with_version = old.clone();
        with_version["run_version"] = serde_json::to_value(&m.run_version).expect("version json");
        let reparsed: crate::RunManifest =
            serde_json::from_value(with_version).expect("versioned shape parses");
        assert!(reparsed.verify());
    }

    #[test]
    fn sealed_manifest_binds_the_run_version() {
        // D7: every sealed manifest records the code version that
        // produced it, and the seal covers it — tampering with any
        // version field breaks verify().
        let m = Pipeline::new("test-run-version")
            .add(ExtractAll { n: 2 })
            .add(PassThrough)
            .add(Collect)
            .run("genesis")
            .expect("run seals");
        assert!(m.verify());
        assert_eq!(m.run_version, etl_schema::RunVersion::current());
        assert!(!m.run_version.commit.is_empty());
        assert!(!m.run_version.branch.is_empty());
        assert_eq!(m.run_version.workspace_version, "0.1.0");
        // The version lands in the manifest JSON under "run_version".
        let json = serde_json::to_value(&m).expect("manifest serializes");
        assert_eq!(json["run_version"]["commit"], m.run_version.commit);
        // Tampering with the commit breaks the seal.
        let mut tampered = m.clone();
        tampered.run_version.commit = "0".repeat(40);
        assert!(!tampered.verify());
        // Tampering with the branch breaks the seal too.
        let mut tampered = m.clone();
        tampered.run_version.branch = "forged-branch".to_string();
        assert!(!tampered.verify());
        // Tampering with the workspace version breaks the seal too.
        let mut tampered = m.clone();
        tampered.run_version.workspace_version = "9.9.9".to_string();
        assert!(!tampered.verify());
        // The sealed manifest validates against the shipped manifest
        // contract v1.3.0 — the contract pins the run_version shape.
        etl_schema::manifest_contract()
            .expect("manifest contract parses")
            .validate(&json)
            .expect("sealed manifest must satisfy its contract");
    }
}
