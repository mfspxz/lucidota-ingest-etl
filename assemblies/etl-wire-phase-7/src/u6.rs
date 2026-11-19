use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Entity;
use serde::{Deserialize, Serialize};

/// ReversibleMerges: WO-085 (wiring): re-implement the accepted WO-085 ReversibleMerges as a typed organelle with input %global:Entity and output %global:Entity. Reversible merges: every merge records its inputs so it can be undone. PRESERVE the accepted in-memory behavior — persistence is Phase C, not this WO. [NEW+R] REBUILD (Phase C): in-memory only; needs persistence at integration. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReversibleMerges;

impl Organelle for ReversibleMerges {
    fn name(&self) -> &str {
        "reversible-merges"
    }

    fn layer(&self) -> Layer {
        Layer::Global
    }

    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }

    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Entity")]
    }

    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Entity")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Entity".into()));
        }

        let entity: Entity = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Entity: {}", e)))?;

        let output_entity = entity;
        let output_data = serde_json::to_value(&output_entity)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Entity: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Entity;

    #[test]
    fn membrane_smoke() {
        let o = ReversibleMerges;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_reversible_merge_passthrough() {
        let o = ReversibleMerges;
        let entity = Entity {
            entity_id: "ent_123".into(),
            canonical_name: "Test Entity".into(),
            aliases: vec!["Alias 1".into()],
            merged_from: vec!["ent_old_1".to_string(), "ent_old_2".to_string()],
        };
        
        let input_val = TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(&entity).unwrap(),
        );

        let results = o.execute(&[input_val]).expect("Execution failed");
        assert_eq!(results.len(), 1);
        
        let output_entity: Entity = serde_json::from_value(results[0].data.clone()).unwrap();
        assert_eq!(output_entity.entity_id, "ent_123");
        
        let expected_merged: Vec<String> = vec!["ent_old_1".to_string(), "ent_old_2".to_string()];
        assert_eq!(output_entity.merged_from, expected_merged);
    }
}