//! Mapper functions: explicit, tested shape translation between the
//! harness units' wire shapes and the stage's typed values.
//!
//! Wire shapes, read from the assemblies (phase 14 u1–u10, phase 15
//! u1–u7). Most units are `Batch` in/out (the contract type; serde
//! direct). The divergences live here:
//!
//! * WO-150 SyntheticCorpusGenerator: `Text` (seed) in, `Batch` out
//!   (batch_id = manifest_hash = receipt_chain_head = corpus hash).
//! * WO-156 TemporalTests: input is typed `Batch` but the unit
//!   deserializes the Value as a `TemporalFixture`
//!   `{batch, records, queries}` — NOT a Batch. Output is a JSON
//!   object `{"batch": Batch, "report": TemporalTestReport}` typed as
//!   `Batch` — also NOT a Batch. Both directions are mapped here.
//! * WO-164 ReleaseVerification: the `ReleaseManifest` travels INSIDE
//!   `batch.manifest_hash` as a serialized JSON string; the output
//!   batch carries the `ReleaseVerdict` JSON string in
//!   `receipt_chain_head` (which is therefore NOT a 64-hex hash — the
//!   WO-164 output batch must never be fed to WO-166's gate, whose
//!   gate 2 requires a 64-hex receipt head).
//! * WO-161 PipelineStatusCommand: output is a FABRICATED batch
//!   (batch_id `status-report-fabricated`); the mapper detects it so
//!   the flow never chains it forward.
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.

use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Parse a unit's `Batch` output.
pub fn parse_batch(unit: &'static str, value: &Value) -> Result<Batch, String> {
    serde_json::from_value(value.clone())
        .map_err(|e| format!("{unit}: expected Batch output: {e}"))
}

// ---------------------------------------------------------------- WO-150

/// Mapper — a corpus seed string → WO-150's `Text` input.
pub fn corpus_seed_input(seed: &str) -> Value {
    Value::String(seed.to_string())
}

// ---------------------------------------------------------------- WO-156

/// A record with a half-open validity interval, mirroring phase-14
/// u7's `TemporalRecord`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalRecord {
    pub record_id: String,
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub valid_from: i64,
    pub valid_to: i64,
    pub recorded_at: i64,
    pub supersedes: Option<String>,
}

/// A query against the temporal store at a specific time, mirroring
/// phase-14 u7's `TemporalQuery`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalQuery {
    pub query_id: String,
    pub subject: String,
    pub verb: String,
    pub at: i64,
}

/// Result of one temporal query, mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalQueryResult {
    pub query_id: String,
    pub at: i64,
    pub matched: Vec<String>,
    pub superseded: Vec<String>,
    pub late_arriving: Vec<String>,
    pub future_scheduled: Vec<String>,
}

/// The temporal test report, mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalTestReport {
    pub batch: Batch,
    pub results: Vec<TemporalQueryResult>,
    pub validity_ok: bool,
    pub supersession_ok: bool,
    pub late_arriving_ok: bool,
    pub future_scheduled_ok: bool,
    pub boundary_ok: bool,
    pub report_id: String,
}

impl TemporalTestReport {
    pub fn all_ok(&self) -> bool {
        self.validity_ok
            && self.supersession_ok
            && self.late_arriving_ok
            && self.future_scheduled_ok
            && self.boundary_ok
    }

    pub fn failed_flags(&self) -> Vec<&'static str> {
        let mut out = vec![];
        if !self.validity_ok {
            out.push("validity");
        }
        if !self.supersession_ok {
            out.push("supersession");
        }
        if !self.late_arriving_ok {
            out.push("late_arriving");
        }
        if !self.future_scheduled_ok {
            out.push("future_scheduled");
        }
        if !self.boundary_ok {
            out.push("boundary");
        }
        out
    }
}

/// The fixture WO-156 actually deserializes: `{batch, records,
/// queries}` — despite the declared `Batch` input type.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalFixture {
    pub batch: Batch,
    pub records: Vec<TemporalRecord>,
    pub queries: Vec<TemporalQuery>,
}

/// Mapper — build WO-156's fixture input from a batch + records +
/// queries.
pub fn temporal_fixture_input(
    batch: &Batch,
    records: &[TemporalRecord],
    queries: &[TemporalQuery],
) -> Result<Value, String> {
    let fixture = TemporalFixture {
        batch: batch.clone(),
        records: records.to_vec(),
        queries: queries.to_vec(),
    };
    serde_json::to_value(&fixture).map_err(|e| format!("temporal fixture JSON: {e}"))
}

/// Mapper — parse WO-156's output object `{"batch", "report"}` into
/// the output batch + the test report.
pub fn parse_temporal_output(value: &Value) -> Result<(Batch, TemporalTestReport), String> {
    let batch: Batch = serde_json::from_value(
        value.get("batch").cloned().ok_or("temporal output has no 'batch'")?,
    )
    .map_err(|e| format!("temporal output batch: {e}"))?;
    let report: TemporalTestReport = serde_json::from_value(
        value.get("report").cloned().ok_or("temporal output has no 'report'")?,
    )
    .map_err(|e| format!("temporal output report: {e}"))?;
    Ok((batch, report))
}

// ---------------------------------------------------------------- WO-161

/// The fabricated batch id WO-161 emits (its own test pins it).
pub const FABRICATED_STATUS_BATCH_ID: &str = "status-report-fabricated";

/// True iff this batch is WO-161's fabricated status output. The flow
/// uses this to refuse chaining it forward.
pub fn is_fabricated_status(batch: &Batch) -> bool {
    batch.batch_id == FABRICATED_STATUS_BATCH_ID
}

// ---------------------------------------------------------------- WO-164

/// One gate result inside a release manifest, mirroring phase-15 u5's
/// `GateResult`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// A release manifest, mirroring phase-15 u5's `ReleaseManifest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub batch_id: String,
    pub gates: Vec<GateResult>,
    pub expected_counts: Value,
    pub actual_counts: Value,
    pub expected_hashes: Vec<String>,
    pub actual_hashes: Vec<String>,
}

/// The release verdict, mirroring phase-15 u5's `ReleaseVerdict`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReleaseVerdict {
    pub batch_id: String,
    pub verified: bool,
    pub gates_passed: usize,
    pub gates_total: usize,
    pub counts_match: bool,
    pub hashes_match: bool,
    pub manifest_hash: String,
    pub reasons: Vec<String>,
}

/// Mapper — build the batch WO-164 expects: the manifest serialized
/// into `manifest_hash`, stage Validated, receipt head carried over.
pub fn release_manifest_batch(
    batch_id: &str,
    manifest: &ReleaseManifest,
    receipt_chain_head: &str,
) -> Result<Batch, String> {
    let manifest_json =
        serde_json::to_string(manifest).map_err(|e| format!("release manifest JSON: {e}"))?;
    Ok(Batch {
        batch_id: batch_id.to_string(),
        stage: Stage::Validated,
        manifest_hash: manifest_json,
        receipt_chain_head: receipt_chain_head.to_string(),
    })
}

/// Mapper — parse the verdict out of WO-164's output batch: the
/// verdict JSON string lives in `receipt_chain_head`.
pub fn parse_release_verdict(batch: &Batch) -> Result<ReleaseVerdict, String> {
    serde_json::from_str(&batch.receipt_chain_head)
        .map_err(|e| format!("release verdict JSON in receipt_chain_head: {e}"))
}

// ---------------------------------------------------------------- WO-166

/// Build the gate batch for WO-166 from the corpus batch + the gating
/// suites' verdict: same ids (all 64-hex corpus hash), stage Validated
/// iff the gating suites passed, else Quarantined (gate 3 then blocks,
/// correctly).
pub fn gate_batch(corpus_batch: &Batch, gating_passed: bool) -> Batch {
    Batch {
        batch_id: corpus_batch.batch_id.clone(),
        stage: if gating_passed { Stage::Validated } else { Stage::Quarantined },
        manifest_hash: corpus_batch.manifest_hash.clone(),
        receipt_chain_head: corpus_batch.receipt_chain_head.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus_batch() -> Batch {
        Batch {
            batch_id: "a".repeat(64),
            stage: Stage::Staged,
            manifest_hash: "a".repeat(64),
            receipt_chain_head: "a".repeat(64),
        }
    }

    #[test]
    fn temporal_fixture_shape_is_not_a_batch() {
        let v = temporal_fixture_input(
            &corpus_batch(),
            &[TemporalRecord {
                record_id: "r1".into(),
                subject: "zack".into(),
                verb: "owns".into(),
                object: "trike".into(),
                valid_from: 100,
                valid_to: 200,
                recorded_at: 100,
                supersedes: None,
            }],
            &[TemporalQuery { query_id: "q1".into(), subject: "zack".into(), verb: "owns".into(), at: 150 }],
        )
        .unwrap();
        // The fixture has batch/records/queries keys — a Batch has
        // batch_id/stage/manifest_hash/receipt_chain_head. The two
        // shapes share no field names.
        assert!(v.get("batch").is_some());
        assert!(v.get("records").is_some());
        assert!(v.get("queries").is_some());
        assert!(v.get("batch_id").is_none());
    }

    #[test]
    fn temporal_output_parses() {
        let v = serde_json::json!({
            "batch": {"batch_id": "b1", "stage": "validated", "manifest_hash": "mh", "receipt_chain_head": "rh"},
            "report": {
                "batch": {"batch_id": "b1", "stage": "staged", "manifest_hash": "mh", "receipt_chain_head": "rh"},
                "results": [],
                "validity_ok": true,
                "supersession_ok": true,
                "late_arriving_ok": true,
                "future_scheduled_ok": true,
                "boundary_ok": true,
                "report_id": "rid"
            }
        });
        let (batch, report) = parse_temporal_output(&v).unwrap();
        assert_eq!(batch.stage, Stage::Validated);
        assert!(report.all_ok());
        assert!(report.failed_flags().is_empty());
    }

    #[test]
    fn temporal_report_flags_failures() {
        let report = TemporalTestReport {
            batch: corpus_batch(),
            results: vec![],
            validity_ok: false,
            supersession_ok: true,
            late_arriving_ok: true,
            future_scheduled_ok: false,
            boundary_ok: true,
            report_id: "r".into(),
        };
        assert!(!report.all_ok());
        assert_eq!(report.failed_flags(), vec!["validity", "future_scheduled"]);
    }

    #[test]
    fn fabricated_status_detected() {
        let mut b = corpus_batch();
        assert!(!is_fabricated_status(&b));
        b.batch_id = FABRICATED_STATUS_BATCH_ID.to_string();
        assert!(is_fabricated_status(&b));
    }

    #[test]
    fn release_manifest_batch_carries_json_in_manifest_hash() {
        let manifest = ReleaseManifest {
            batch_id: "b1".into(),
            gates: vec![GateResult { name: "g".into(), passed: true, detail: "ok".into() }],
            expected_counts: serde_json::json!({"n": 1}),
            actual_counts: serde_json::json!({"n": 1}),
            expected_hashes: vec!["h1".into()],
            actual_hashes: vec!["h1".into()],
        };
        let b = release_manifest_batch("b1", &manifest, "rh").unwrap();
        assert_eq!(b.stage, Stage::Validated);
        let back: ReleaseManifest = serde_json::from_str(&b.manifest_hash).unwrap();
        assert_eq!(back.gates.len(), 1);
    }

    #[test]
    fn release_verdict_parses_from_receipt_head() {
        let b = Batch {
            batch_id: "b1".into(),
            stage: Stage::Published,
            manifest_hash: "mh".into(),
            receipt_chain_head: r#"{"batch_id": "b1", "verified": true, "gates_passed": 1, "gates_total": 1, "counts_match": true, "hashes_match": true, "manifest_hash": "mh", "reasons": []}"#.into(),
        };
        let v = parse_release_verdict(&b).unwrap();
        assert!(v.verified);
        assert_eq!(v.gates_passed, 1);
    }

    #[test]
    fn gate_batch_stage_follows_gating_verdict() {
        let g = gate_batch(&corpus_batch(), true);
        assert_eq!(g.stage, Stage::Validated);
        assert_eq!(g.manifest_hash.len(), 64);
        let b = gate_batch(&corpus_batch(), false);
        assert_eq!(b.stage, Stage::Quarantined);
    }
}
