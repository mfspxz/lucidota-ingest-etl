//! Mapper functions: explicit, tested shape translation between the
//! epic units' wire shapes and the stage's typed values.
//!
//! Wire shapes, read from the epic assembly (u1–u9):
//!
//! * WO-171 CanonicalSourceEventIdentity: `Text` in, `Triple` out
//!   (subject = stable_id(text), verb `canonical_source_event`,
//!   state Proven, validity [0, MAX)).
//! * WO-172 TimestampProvenance: `Triple` in/out. NOTE: the unit's
//!   execute maps state → provenance type internally and only ever
//!   writes Unknown when the input is already Unknown — its output is
//!   effectively the input triple unchanged (the `parse_provenance`
//!   date parser is dead code, never called by execute).
//! * WO-173 CrossExportDeduplication: `Triple` in/out (single-triple
//!   pass-through; the merge lives in the public `merge_pair`, used by
//!   the stage's dedup flow). The `DedupKey` (subject/verb/object/
//!   valid_from/valid_to) is mirrored here for the seen-set.
//! * WO-174 EvidenceBackedAgentExtraction: `Triple` in, `Triple` out
//!   OR ZERO OUTPUTS (drops triples without provenance). Through the
//!   adapter, zero outputs surface as `Ok(Value::Null)` — the flow
//!   maps Null to the drop; see `adapters::is_drop_error` for the
//!   legacy error form (kept as a fallback pin).
//! * WO-175 ExclusionPropagation: `Triple` in/out (excluded → Unknown).
//! * WO-176 TimelineReconciliation: `Triple` in/out. The flow feeds it
//!   TYPED triples only (identity path). The comma-separated-string
//!   stub path fabricates a Proven `reconciled_timeline` triple and is
//!   NEVER invoked by the stage (Phase C rebuild).
//! * WO-177 BuildManifestConsistency: `Triple` in (the `VerifyRequest`
//!   JSON in `object`), `Batch` out (stage Validated) or Err on any
//!   inconsistency. The output batch's `receipt_chain_head` is the
//!   EMPTY string — never feed it to WO-166's gate.
//! * WO-178 ChronologicalTemporalQa: `Batch` in/out pass-through.
//! * WO-179 HistoricalReconstructionEvaluation: `Batch` in (the
//!   `EvaluationInput` JSON in `manifest_hash`; unparseable → empty
//!   benchmark), `Batch` out (stage Validated, the `EvaluationReport`
//!   JSON in `manifest_hash`).
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.

use crate::dedup::DedupError;
use organelle_contracts::{try_stable_id, Batch, Stage, State, Triple};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Parse a unit's `Triple` output.
pub fn parse_triple(unit: &'static str, value: &Value) -> Result<Triple, String> {
    serde_json::from_value(value.clone())
        .map_err(|e| format!("{unit}: expected Triple output: {e}"))
}

/// Parse a unit's `Batch` output.
pub fn parse_batch(unit: &'static str, value: &Value) -> Result<Batch, String> {
    serde_json::from_value(value.clone())
        .map_err(|e| format!("{unit}: expected Batch output: {e}"))
}

// ---------------------------------------------------------------- WO-171

/// Mapper — event text → WO-171's `Text` input.
pub fn event_text_input(text: &str) -> Value {
    Value::String(text.to_string())
}

// ---------------------------------------------------------------- WO-173

/// The dedup key, mirroring the unit's `DedupKey`: two triples are the
/// same event across exports iff subject, verb, object, AND validity
/// interval all match. Same s/v/o with different validity is a
/// DIFFERENT key (not a duplicate).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DedupKey {
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub valid_from: i64,
    pub valid_to: i64,
}

impl DedupKey {
    pub fn from_triple(t: &Triple) -> Self {
        DedupKey {
            subject: t.subject.clone(),
            verb: t.verb.clone(),
            object: t.object.clone(),
            valid_from: t.valid_from,
            valid_to: t.valid_to,
        }
    }

    /// The seen-set id: sha256 (64-hex) over the canonical JSON of the
    /// key — the same 64-hex id shape krx-dedup's fail-closed load
    /// validates. Fallible (C9): serialization of a concrete key
    /// cannot fail in practice, but a violated invariant is a typed
    /// `DedupError::KeyId`, never a panic.
    pub fn key_id(&self) -> Result<String, DedupError> {
        try_stable_id(self).map_err(|e| DedupError::KeyId { detail: e.to_string() })
    }
}

/// Merge two triples that share a `DedupKey`, via the unit's public
/// `merge_pair`: provenance union (deduped, order-stable), stronger
/// state wins (Proven > Claimed > Unknown), validity intersected.
pub fn merge_triples(a: &Triple, b: &Triple) -> Triple {
    assembly_epic::u3::CrossExportDeduplication::merge_pair(a, b)
}

// ---------------------------------------------------------------- WO-177

/// One artifact to verify, mirroring phase-epic u7's `Artifact`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub name: String,
    pub content: String,
    /// Whether this artifact is the README (enables Build:/Fingerprint:
    /// labels).
    pub is_readme: bool,
}

/// The verification request, mirroring the unit's `VerifyRequest`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyRequest {
    pub artifacts: Vec<Artifact>,
}

/// Mapper — build the carrier triple WO-177 expects: the request JSON
/// in `object`, subject `build-manifest`, verb `verify`, state
/// Claimed (mirroring the unit's own test carrier).
pub fn verify_request_triple(request: &VerifyRequest) -> Result<Triple, String> {
    let object = serde_json::to_string(request).map_err(|e| format!("verify request JSON: {e}"))?;
    Ok(Triple {
        subject: "build-manifest".to_string(),
        verb: "verify".to_string(),
        object,
        state: State::Claimed,
        valid_from: 0,
        valid_to: i64::MAX,
        provenance: vec![],
    })
}

// ---------------------------------------------------------------- WO-179

/// One benchmark question with its known source evidence, mirroring
/// phase-epic u9's `BenchmarkQuestion`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkQuestion {
    pub question_id: String,
    pub question: String,
    pub expected_evidence: Vec<ExpectedEvidence>,
    pub unresolved: bool,
    pub expected_answer: Option<String>,
}

/// A single expected evidence anchor, mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedEvidence {
    pub source_id: String,
    pub chunk_id: String,
    pub span: (usize, usize),
}

/// A candidate answer produced by the system under evaluation,
/// mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateAnswer {
    pub question_id: String,
    pub answer: Option<String>,
    pub cited_evidence: Vec<ExpectedEvidence>,
    pub uncertainty_preserved: bool,
}

/// Per-question scoring result, mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionScore {
    pub question_id: String,
    pub answer_correct: bool,
    pub evidence_correct: bool,
    pub uncertainty_correct: bool,
    pub score: f64,
}

/// Aggregate evaluation report, mirroring the unit's struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub report_id: String,
    pub total_questions: usize,
    pub answer_accuracy: f64,
    pub evidence_accuracy: f64,
    pub uncertainty_accuracy: f64,
    pub overall_score: f64,
    pub per_question: Vec<QuestionScore>,
}

/// The benchmark payload carried inside the Batch manifest hash,
/// mirroring the unit's `EvaluationInput`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationInput {
    pub questions: Vec<BenchmarkQuestion>,
    pub candidates: Vec<CandidateAnswer>,
}

/// Mapper — build the batch WO-179 expects: the payload JSON in
/// `manifest_hash`, stage Staged, receipt head carried over.
pub fn evaluation_batch(
    batch_id: &str,
    input: &EvaluationInput,
    receipt_chain_head: &str,
) -> Result<Batch, String> {
    let payload = serde_json::to_string(input).map_err(|e| format!("evaluation input JSON: {e}"))?;
    Ok(Batch {
        batch_id: batch_id.to_string(),
        stage: Stage::Staged,
        manifest_hash: payload,
        receipt_chain_head: receipt_chain_head.to_string(),
    })
}

/// Mapper — parse the report out of WO-179's output batch: the report
/// JSON string lives in `manifest_hash`.
pub fn parse_evaluation_report(batch: &Batch) -> Result<EvaluationReport, String> {
    serde_json::from_str(&batch.manifest_hash)
        .map_err(|e| format!("evaluation report JSON in manifest_hash: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::EvidenceAnchor;

    fn anchor(source: &str, chunk: &str) -> EvidenceAnchor {
        EvidenceAnchor { source_id: source.into(), chunk_id: chunk.into(), span: (0, 5) }
    }

    fn triple(state: State, prov: Vec<EvidenceAnchor>) -> Triple {
        Triple {
            subject: "zack".into(),
            verb: "owns".into(),
            object: "trike".into(),
            state,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: prov,
        }
    }

    #[test]
    fn dedup_key_matches_across_exports() {
        let a = triple(State::Claimed, vec![anchor("s1", "c1")]);
        let b = triple(State::Proven, vec![anchor("s2", "c9")]);
        assert_eq!(DedupKey::from_triple(&a), DedupKey::from_triple(&b));
        assert_eq!(DedupKey::from_triple(&a).key_id().unwrap(), DedupKey::from_triple(&b).key_id().unwrap());
        assert_eq!(DedupKey::from_triple(&a).key_id().unwrap().len(), 64);
    }

    #[test]
    fn dedup_key_differs_on_validity() {
        let mut a = triple(State::Claimed, vec![]);
        let mut b = triple(State::Claimed, vec![]);
        b.valid_to = 100;
        assert_ne!(DedupKey::from_triple(&a), DedupKey::from_triple(&b));
        a.valid_to = 100;
        assert_eq!(DedupKey::from_triple(&a), DedupKey::from_triple(&b));
    }

    #[test]
    fn merge_triples_uses_unit_merge_pair() {
        let a = triple(State::Claimed, vec![anchor("s1", "c1")]);
        let b = triple(State::Proven, vec![anchor("s2", "c9")]);
        let m = merge_triples(&a, &b);
        assert_eq!(m.state, State::Proven);
        assert_eq!(m.provenance.len(), 2);
    }

    #[test]
    fn verify_request_triple_carries_json_in_object() {
        let req = VerifyRequest {
            artifacts: vec![Artifact {
                name: "manifest.json".into(),
                content: r#"{"build_id": "b-1", "config_fingerprint": "fp-1"}"#.into(),
                is_readme: false,
            }],
        };
        let t = verify_request_triple(&req).unwrap();
        assert_eq!(t.subject, "build-manifest");
        assert_eq!(t.verb, "verify");
        let back: VerifyRequest = serde_json::from_str(&t.object).unwrap();
        assert_eq!(back.artifacts.len(), 1);
    }

    #[test]
    fn evaluation_batch_and_report_round_trip() {
        let input = EvaluationInput {
            questions: vec![BenchmarkQuestion {
                question_id: "q1".into(),
                question: "What?".into(),
                expected_evidence: vec![ExpectedEvidence {
                    source_id: "s1".into(),
                    chunk_id: "c1".into(),
                    span: (0, 10),
                }],
                unresolved: false,
                expected_answer: Some("boot".into()),
            }],
            candidates: vec![],
        };
        let b = evaluation_batch("b1", &input, "rh").unwrap();
        let back: EvaluationInput = serde_json::from_str(&b.manifest_hash).unwrap();
        assert_eq!(back.questions.len(), 1);
        let out = Batch {
            batch_id: "b1".into(),
            stage: Stage::Validated,
            manifest_hash: r#"{"report_id": "r", "total_questions": 1, "answer_accuracy": 1.0, "evidence_accuracy": 1.0, "uncertainty_accuracy": 1.0, "overall_score": 1.0, "per_question": []}"#.into(),
            receipt_chain_head: "rh".into(),
        };
        let report = parse_evaluation_report(&out).unwrap();
        assert!((report.overall_score - 1.0).abs() < 1e-9);
    }
}
