use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};

/// Result of evaluating one gate in the release checklist.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateResult {
    pub gate: u8,
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// Full checklist evaluation for a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateChecklist {
    pub batch_id: String,
    pub gates: Vec<GateResult>,
    pub released: bool,
}

fn evaluate_gates(batch: &Batch) -> GateChecklist {
    let mut gates = Vec::new();

    // Gate 0: batch must have a non-empty batch_id.
    let g0_pass = !batch.batch_id.trim().is_empty();
    gates.push(GateResult {
        gate: 0,
        name: "batch-identity".to_string(),
        passed: g0_pass,
        detail: if g0_pass {
            "batch_id present".to_string()
        } else {
            "batch_id is empty".to_string()
        },
    });

    // Gate 1: manifest hash must be present and well-formed (64 hex chars).
    let mh = &batch.manifest_hash;
    let g1_pass = mh.len() == 64 && mh.chars().all(|c| c.is_ascii_hexdigit());
    gates.push(GateResult {
        gate: 1,
        name: "manifest-hash".to_string(),
        passed: g1_pass,
        detail: if g1_pass {
            "manifest_hash is a 64-char hex digest".to_string()
        } else {
            format!("manifest_hash invalid (len={})", mh.len())
        },
    });

    // Gate 2: receipt chain head must be present and well-formed.
    let rh = &batch.receipt_chain_head;
    let g2_pass = rh.len() == 64 && rh.chars().all(|c| c.is_ascii_hexdigit());
    gates.push(GateResult {
        gate: 2,
        name: "receipt-chain-head".to_string(),
        passed: g2_pass,
        detail: if g2_pass {
            "receipt_chain_head is a 64-char hex digest".to_string()
        } else {
            format!("receipt_chain_head invalid (len={})", rh.len())
        },
    });

    // Gate 3: batch must be in a releasable stage (Validated or Published).
    let g3_pass = matches!(batch.stage, Stage::Validated | Stage::Published);
    gates.push(GateResult {
        gate: 3,
        name: "stage-releasable".to_string(),
        passed: g3_pass,
        detail: match batch.stage {
            Stage::Validated => "stage is validated".to_string(),
            Stage::Published => "stage is published".to_string(),
            Stage::Staged => "stage is staged (not releasable)".to_string(),
            Stage::Quarantined => "stage is quarantined (blocked)".to_string(),
        },
    });

    let released = gates.iter().all(|g| g.passed);
    GateChecklist {
        batch_id: batch.batch_id.clone(),
        gates,
        released,
    }
}

/// FinalReleaseGate: WO-166 (wiring): re-implement the accepted WO-166 FinalReleaseGate as a typed organelle with input %global:Batch and output %global:Batch. Final release gate: the gate checklist (Gates 0-3) evaluates against the batch; a failed gate blocks release. [NEW] NEW: wire in (process).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinalReleaseGate;

impl Organelle for FinalReleaseGate {
    fn name(&self) -> &str {
        "final-release-gate"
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

        let checklist = evaluate_gates(&batch);

        if !checklist.released {
            let failed: Vec<String> = checklist
                .gates
                .iter()
                .filter(|g| !g.passed)
                .map(|g| format!("gate {} ({})", g.gate, g.name))
                .collect();
            return Err(OrganelleError::ExecutionFailed(format!(
                "release blocked: failed gates: {}",
                failed.join(", ")
            )));
        }

        let out_data = serde_json::to_value(&batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {}", e))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            out_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn hex64(c: char) -> String {
        std::iter::repeat(c).take(64).collect()
    }

    fn good_batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Validated,
            manifest_hash: hex64('a'),
            receipt_chain_head: hex64('b'),
        }
    }

    fn run(batch: &Batch) -> Result<Vec<TypedValue>, OrganelleError> {
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(batch).unwrap(),
        );
        FinalReleaseGate.execute(&[tv])
    }

    #[test]
    fn membrane_smoke() {
        let o = FinalReleaseGate;
        assert_eq!(o.name(), "final-release-gate");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn releases_valid_batch() {
        let out = run(&good_batch()).expect("should release");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let b: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(b.batch_id, "b1");
    }

    #[test]
    fn releases_published_batch() {
        let mut b = good_batch();
        b.stage = Stage::Published;
        assert!(run(&b).is_ok());
    }

    #[test]
    fn blocks_staged_batch() {
        let mut b = good_batch();
        b.stage = Stage::Staged;
        let err = run(&b).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("gate 3"), "msg={}", msg);
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn blocks_quarantined_batch() {
        let mut b = good_batch();
        b.stage = Stage::Quarantined;
        assert!(run(&b).is_err());
    }

    #[test]
    fn blocks_empty_batch_id() {
        let mut b = good_batch();
        b.batch_id = "".into();
        let err = run(&b).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => assert!(msg.contains("gate 0")),
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn blocks_bad_manifest_hash() {
        let mut b = good_batch();
        b.manifest_hash = "short".into();
        let err = run(&b).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => assert!(msg.contains("gate 1")),
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn blocks_bad_receipt_chain() {
        let mut b = good_batch();
        b.receipt_chain_head = "zzz".into();
        let err = run(&b).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => assert!(msg.contains("gate 2")),
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn rejects_wrong_input_count() {
        let err = FinalReleaseGate.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            json!({"chunk_id": "c1"}),
        );
        let err = FinalReleaseGate.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, .. } => {
                assert_eq!(expected, "%global:Batch");
            }
            other => panic!("unexpected error: {:?}", other),
        }
    }

    #[test]
    fn checklist_reports_all_gates() {
        let c = evaluate_gates(&good_batch());
        assert_eq!(c.gates.len(), 4);
        assert!(c.released);
        assert!(c.gates.iter().all(|g| g.passed));
    }
}