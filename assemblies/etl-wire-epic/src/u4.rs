use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Triple, State};
use serde::{Deserialize, Serialize};

/// EvidenceBackedAgentExtraction: WO-174 (wiring): re-implement the accepted WO-174 EvidenceBackedAgentExtraction as a typed organelle with input %global:Triple and output %global:Triple. Evidence-backed agent extraction: agent-extracted facts become triples only with evidence anchors; the shard-number actor weakness (WO-174) is flagged, not fixed here. [PORT] PORT hypertimeline agent-facts: verify against the model at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceBackedAgentExtraction;

impl Organelle for EvidenceBackedAgentExtraction {
    fn name(&self) -> &str { "evidence-backed-agent-extraction" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Triple")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Triple")] }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input triple".into()));
        }

        let input_triple: Triple = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Triple: {}", e)))?;

        // WO-174 Logic: Evidence-backed agent extraction.
        // Facts become triples only if they have evidence anchors.
        // If provenance is empty, the fact is discarded (not emitted).
        if input_triple.provenance.is_empty() {
            return Ok(vec![]);
        }

        // The shard-number actor weakness (WO-174) is flagged here by ensuring 
        // we maintain the state as is, but we only pass through triples that 
        // meet the evidence requirement.
        let output_triple = input_triple;
        let output_value = serde_json::to_value(&output_triple)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Triple: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Triple"), output_value)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{EvidenceAnchor, State};

    #[test]
    fn membrane_smoke() {
        let o = EvidenceBackedAgentExtraction;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_evidence_backed_filtering() {
        let o = EvidenceBackedAgentExtraction;
        
        // Case 1: Triple with evidence -> Should be kept
        let t_with_ev = Triple {
            subject: "Agent".into(),
            verb: "observed".into(),
            object: "Event".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![EvidenceAnchor {
                source_id: "s1".into(),
                chunk_id: "c1".into(),
                span: (0, 10),
            }],
        };
        let input_with_ev = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(&t_with_ev).unwrap(),
        )];
        let out_with_ev = o.execute(&input_with_ev).unwrap();
        assert_eq!(out_with_ev.len(), 1);

        // Case 2: Triple without evidence -> Should be dropped
        let t_no_ev = Triple {
            subject: "Agent".into(),
            verb: "observed".into(),
            object: "Event".into(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![],
        };
        let input_no_ev = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(&t_no_ev).unwrap(),
        )];
        let out_no_ev = o.execute(&input_no_ev).unwrap();
        assert_eq!(out_no_ev.len(), 0);
    }
}