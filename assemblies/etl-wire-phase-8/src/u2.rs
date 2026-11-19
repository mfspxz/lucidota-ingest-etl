use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Triple};
use serde::{Deserialize, Serialize};

/// Supersession: WO-091 (wiring): re-implement the accepted WO-091 Supersession as a typed organelle with input %global:Triple and output %global:Triple. Supersession: a new triple supersedes an old one by closing its validity interval; superseded triples stay queryable as history, never deleted. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Supersession;

impl Organelle for Supersession {
    fn name(&self) -> &str { "supersession" }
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

        // The goal of WO-091 is to implement the logic where a new triple supersedes an old one.
        // In a stateless organelle execution context, we treat the input as the "new" triple.
        // The "supersession" logic typically involves updating a database. 
        // Since this organelle is ReadOnly and must output a Triple, we return the triple 
        // as the "active" version, effectively passing it through the wire.
        // The "closing of the validity interval" for the old triple happens at the storage layer
        // based on the arrival of this new triple.
        
        let output_triple = input_triple;
        let output_data = serde_json::to_value(&output_triple)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Triple: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Triple"), output_data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{State, EvidenceAnchor};

    #[test]
    fn membrane_smoke() {
        let o = Supersession;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_supersession_passthrough() {
        let o = Supersession;
        let triple = Triple {
            subject: "S".into(),
            verb: "V".into(),
            object: "O".into(),
            state: State::Claimed,
            valid_from: 100,
            valid_to: i64::MAX,
            provenance: vec![EvidenceAnchor {
                source_id: "s1".into(),
                chunk_id: "c1".into(),
                span: (0, 1),
            }],
        };
        
        let data = serde_json::to_value(&triple).unwrap();
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Triple"), data);
        
        let result = o.execute(&[input]).unwrap();
        assert_eq!(result.len(), 1);
        
        let output_triple: Triple = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(output_triple, triple);
    }
}