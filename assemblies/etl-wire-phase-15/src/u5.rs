use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// A single gate result inside a release manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateResult {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// A release manifest: the thing that must verify before a release is declared.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseManifest {
    pub batch_id: String,
    pub gates: Vec<GateResult>,
    pub expected_counts: Value,
    pub actual_counts: Value,
    pub expected_hashes: Vec<String>,
    pub actual_hashes: Vec<String>,
}

/// The verification verdict produced by ReleaseVerification.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn verify_manifest(manifest: &ReleaseManifest) -> ReleaseVerdict {
    let mut reasons: Vec<String> = Vec::new();

    let gates_total = manifest.gates.len();
    let mut gates_passed = 0usize;
    for gate in &manifest.gates {
        if gate.passed {
            gates_passed += 1;
        } else {
            reasons.push(format!("gate failed: {}", gate.name));
        }
    }

    let counts_match = manifest.expected_counts == manifest.actual_counts;
    if !counts_match {
        reasons.push("counts mismatch".to_string());
    }

    let hashes_match = manifest.expected_hashes == manifest.actual_hashes;
    if !hashes_match {
        reasons.push("hashes mismatch".to_string());
    }

    let verified = gates_total > 0
        && gates_passed == gates_total
        && counts_match
        && hashes_match;

    let manifest_hash = stable_id(manifest);

    ReleaseVerdict {
        batch_id: manifest.batch_id.clone(),
        verified,
        gates_passed,
        gates_total,
        counts_match,
        hashes_match,
        manifest_hash,
        reasons,
    }
}

/// ReleaseVerification: WO-164 (wiring): re-implement the accepted WO-164 ReleaseVerification as a typed organelle with input %global:Batch and output %global:Batch. Release verification: the release manifest verifies (gate results, counts, hashes) before any release is declared. [REUSE] REUSE proof-ledger verification: typed interface only; Phase B adopts the ledger's verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseVerification;

impl Organelle for ReleaseVerification {
    fn name(&self) -> &str {
        "release-verification"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }

        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Batch".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {}", e))
        })?;

        // The manifest is carried inside the batch's manifest_hash field as
        // a serialized ReleaseManifest JSON string. If it is not present or
        // not parseable, verification fails closed.
        let manifest: ReleaseManifest = match serde_json::from_str(&batch.manifest_hash) {
            Ok(m) => m,
            Err(_) => {
                let verdict = ReleaseVerdict {
                    batch_id: batch.batch_id.clone(),
                    verified: false,
                    gates_passed: 0,
                    gates_total: 0,
                    counts_match: false,
                    hashes_match: false,
                    manifest_hash: sha256_hex(batch.manifest_hash.as_bytes()),
                    reasons: vec!["manifest missing or unparseable".to_string()],
                };
                return emit_verdict(&batch, verdict);
            }
        };

        let verdict = verify_manifest(&manifest);
        emit_verdict(&batch, verdict)
    }
}

fn emit_verdict(
    batch: &Batch,
    verdict: ReleaseVerdict,
) -> Result<Vec<TypedValue>, OrganelleError> {
    let next_stage = if verdict.verified {
        Stage::Published
    } else {
        Stage::Quarantined
    };

    let verdict_json = serde_json::to_value(&verdict).map_err(|e| {
        OrganelleError::OutputInvalid(format!("failed to serialize verdict: {}", e))
    })?;

    let out_batch = Batch {
        batch_id: batch.batch_id.clone(),
        stage: next_stage,
        manifest_hash: verdict.manifest_hash.clone(),
        receipt_chain_head: verdict_json.to_string(),
    };

    let data = serde_json::to_value(&out_batch).map_err(|e| {
        OrganelleError::OutputInvalid(format!("failed to serialize Batch: {}", e))
    })?;

    Ok(vec![TypedValue::new(
        TypeRef::new(Layer::Global, "Batch"),
        data,
    )])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_batch(manifest: &ReleaseManifest) -> Batch {
        Batch {
            batch_id: manifest.batch_id.clone(),
            stage: Stage::Validated,
            manifest_hash: serde_json::to_string(manifest).unwrap(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn good_manifest() -> ReleaseManifest {
        ReleaseManifest {
            batch_id: "b1".into(),
            gates: vec![
                GateResult {
                    name: "schema".into(),
                    passed: true,
                    detail: "ok".into(),
                },
                GateResult {
                    name: "counts".into(),
                    passed: true,
                    detail: "ok".into(),
                },
            ],
            expected_counts: serde_json::json!({"chunks": 3, "triples": 7}),
            actual_counts: serde_json::json!({"chunks": 3, "triples": 7}),
            expected_hashes: vec!["h1".into(), "h2".into()],
            actual_hashes: vec!["h1".into(), "h2".into()],
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = ReleaseVerification;
        assert_eq!(o.name(), "release-verification");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ReleaseVerification;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = ReleaseVerification;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, .. } => {
                assert_eq!(expected, "%global:Batch");
            }
            _ => panic!("expected TypeMismatch"),
        }
    }

    #[test]
    fn verifies_good_manifest() {
        let o = ReleaseVerification;
        let manifest = good_manifest();
        let batch = make_batch(&manifest);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.stage, Stage::Published);
        assert_eq!(out_batch.batch_id, "b1");
        let verdict: ReleaseVerdict =
            serde_json::from_str(&out_batch.receipt_chain_head).unwrap();
        assert!(verdict.verified);
        assert_eq!(verdict.gates_passed, 2);
        assert_eq!(verdict.gates_total, 2);
        assert!(verdict.counts_match);
        assert!(verdict.hashes_match);
    }

    #[test]
    fn quarantines_failed_gate() {
        let o = ReleaseVerification;
        let mut manifest = good_manifest();
        manifest.gates[0].passed = false;
        let batch = make_batch(&manifest);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.stage, Stage::Quarantined);
        let verdict: ReleaseVerdict =
            serde_json::from_str(&out_batch.receipt_chain_head).unwrap();
        assert!(!verdict.verified);
        assert_eq!(verdict.gates_passed, 1);
        assert!(verdict.reasons.iter().any(|r| r.contains("schema")));
    }

    #[test]
    fn quarantines_count_mismatch() {
        let o = ReleaseVerification;
        let mut manifest = good_manifest();
        manifest.actual_counts = serde_json::json!({"chunks": 3, "triples": 8});
        let batch = make_batch(&manifest);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.stage, Stage::Quarantined);
        let verdict: ReleaseVerdict =
            serde_json::from_str(&out_batch.receipt_chain_head).unwrap();
        assert!(!verdict.verified);
        assert!(!verdict.counts_match);
    }

    #[test]
    fn quarantines_hash_mismatch() {
        let o = ReleaseVerification;
        let mut manifest = good_manifest();
        manifest.actual_hashes = vec!["h1".into(), "hX".into()];
        let batch = make_batch(&manifest);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.stage, Stage::Quarantined);
        let verdict: ReleaseVerdict =
            serde_json::from_str(&out_batch.receipt_chain_head).unwrap();
        assert!(!verdict.verified);
        assert!(!verdict.hashes_match);
    }

    #[test]
    fn fails_closed_on_missing_manifest() {
        let o = ReleaseVerification;
        let batch = Batch {
            batch_id: "b2".into(),
            stage: Stage::Validated,
            manifest_hash: "not-json".into(),
            receipt_chain_head: "rh".into(),
        };
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        let out_batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(out_batch.stage, Stage::Quarantined);
        let verdict: ReleaseVerdict =
            serde_json::from_str(&out_batch.receipt_chain_head).unwrap();
        assert!(!verdict.verified);
    }

    #[test]
    fn deterministic_output() {
        let o = ReleaseVerification;
        let manifest = good_manifest();
        let batch = make_batch(&manifest);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&batch).unwrap(),
        );
        let a = o.execute(&[tv.clone()]).unwrap();
        let b = o.execute(&[tv]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }
}