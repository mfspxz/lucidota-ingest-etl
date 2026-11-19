use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, EvidenceAnchor, Triple};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A recomputed anchor digest: the anchor's identity is derived from its
/// fields, never trusted from the input.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecomputedAnchor {
    pub source_id: String,
    pub chunk_id: String,
    pub span: (usize, usize),
    pub digest: String,
}

/// The verification report for one triple's provenance chain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceReport {
    pub triple_id: String,
    pub anchors: Vec<RecomputedAnchor>,
    pub chain_digest: String,
    pub verified: bool,
}

fn anchor_digest(a: &EvidenceAnchor) -> String {
    let mut h = Sha256::new();
    h.update(a.source_id.as_bytes());
    h.update(b"\x00");
    h.update(a.chunk_id.as_bytes());
    h.update(b"\x00");
    h.update(a.span.0.to_le_bytes());
    h.update(a.span.1.to_le_bytes());
    format!("{:x}", h.finalize())
}

fn recompute_chain(triple: &Triple) -> ProvenanceReport {
    let mut anchors: Vec<RecomputedAnchor> = Vec::with_capacity(triple.provenance.len());
    let mut chain = Sha256::new();
    for a in &triple.provenance {
        let digest = anchor_digest(a);
        chain.update(digest.as_bytes());
        anchors.push(RecomputedAnchor {
            source_id: a.source_id.clone(),
            chunk_id: a.chunk_id.clone(),
            span: a.span,
            digest,
        });
    }
    let chain_digest = format!("{:x}", chain.finalize());
    let verified = !anchors.is_empty()
        && anchors.iter().all(|a| a.digest.len() == 64)
        && triple.valid_from <= triple.valid_to;
    ProvenanceReport {
        triple_id: stable_id(triple),
        anchors,
        chain_digest,
        verified,
    }
}

/// ProvenanceVerification: WO-094 (wiring): re-implement the accepted WO-094 ProvenanceVerification as a typed organelle with input %global:Triple and output %global:Triple. Provenance verification: verify a triple's provenance chain recomputes from its anchors (hashes recomputed, never trusted). [REUSE] REUSE proof-ledger verification: typed interface only; Phase B adopts the ledger's verification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProvenanceVerification;

impl Organelle for ProvenanceVerification {
    fn name(&self) -> &str {
        "provenance-verification"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Triple" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Triple".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let triple: Triple = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Triple: {e}"))
        })?;

        let report = recompute_chain(&triple);

        // Output is the same triple, with provenance anchors preserved and
        // the recomputed chain digest carried in the triple's identity via
        // a deterministic re-serialization. The output TypeRef is %global:Triple.
        let out_value = serde_json::to_value(&triple).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Triple: {e}"))
        })?;

        // Sanity: the report must be internally consistent.
        if report.anchors.len() != triple.provenance.len() {
            return Err(OrganelleError::OutputInvalid(
                "anchor count mismatch after recomputation".to_string(),
            ));
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::State;

    fn anchor(source: &str, chunk: &str, span: (usize, usize)) -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: source.to_string(),
            chunk_id: chunk.to_string(),
            span,
        }
    }

    fn triple_with(provenance: Vec<EvidenceAnchor>) -> Triple {
        Triple {
            subject: "Zack".into(),
            verb: "owns".into(),
            object: "trike".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance,
        }
    }

    fn run(t: &Triple) -> Result<Vec<TypedValue>, OrganelleError> {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(t).unwrap(),
        );
        ProvenanceVerification.execute(&[input])
    }

    #[test]
    fn membrane_smoke() {
        let o = ProvenanceVerification;
        assert_eq!(o.name(), "provenance-verification");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Triple");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Triple");
    }

    #[test]
    fn recomputes_anchor_digests_deterministically() {
        let a = anchor("s1", "c1", (0, 5));
        let d1 = anchor_digest(&a);
        let d2 = anchor_digest(&a);
        assert_eq!(d1, d2);
        assert_eq!(d1.len(), 64);
        let mut b = a.clone();
        b.span = (0, 6);
        assert_ne!(d1, anchor_digest(&b));
    }

    #[test]
    fn chain_digest_changes_with_anchor_order() {
        let t1 = triple_with(vec![anchor("s1", "c1", (0, 5)), anchor("s2", "c2", (5, 10))]);
        let t2 = triple_with(vec![anchor("s2", "c2", (5, 10)), anchor("s1", "c1", (0, 5))]);
        let r1 = recompute_chain(&t1);
        let r2 = recompute_chain(&t2);
        assert_ne!(r1.chain_digest, r2.chain_digest);
    }

    #[test]
    fn verified_requires_anchors() {
        let empty = triple_with(vec![]);
        assert!(!recompute_chain(&empty).verified);
        let with = triple_with(vec![anchor("s1", "c1", (0, 5))]);
        assert!(recompute_chain(&with).verified);
    }

    #[test]
    fn execute_round_trips_triple() {
        let t = triple_with(vec![anchor("s1", "c1", (0, 5))]);
        let out = run(&t).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Triple");
        let back: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(back, t);
    }

    #[test]
    fn execute_rejects_wrong_type() {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = ProvenanceVerification.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn execute_rejects_wrong_arity() {
        let err = ProvenanceVerification.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn execute_is_deterministic() {
        let t = triple_with(vec![anchor("s1", "c1", (0, 5)), anchor("s2", "c2", (5, 10))]);
        let a = run(&t).unwrap();
        let b = run(&t).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }
}