use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Entity;
use serde::{Deserialize, Serialize};

/// A single split request: which merged entity to split, and the
/// resulting entities to produce. Each resulting entity carries its
/// full history (aliases + merged_from) so nothing is lost.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitRequest {
    /// The entity id currently holding the wrongly merged data.
    pub merged_entity_id: String,
    /// The entities to split back apart. Each must carry its own
    /// canonical name, aliases, and merged_from history.
    pub parts: Vec<Entity>,
}

/// EntitySplit: WO-086 (wiring): re-implement the accepted WO-086 EntitySplit as a typed organelle with input %global:Entity and output %global:Entity. Entity split: wrongly merged entities split back apart; split preserves both resulting entities' full history. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntitySplit;

impl Organelle for EntitySplit {
    fn name(&self) -> &str { "entity-split" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Entity")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Entity")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "entity-split expects exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Entity" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Entity".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        // The input Entity is the merged entity. Its `merged_from` list
        // names the entity ids that were wrongly merged into it. We split
        // them back apart, preserving each part's full history.
        let merged: Entity = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("invalid Entity input: {e}"))
        })?;

        if merged.merged_from.is_empty() {
            return Err(OrganelleError::ExecutionFailed(
                "entity has no merged_from history to split".into(),
            ));
        }

        // Deterministic split: each merged_from id becomes its own entity.
        // The first part inherits the canonical name; subsequent parts get
        // a deterministic derived name. All aliases and merged_from history
        // are preserved on every resulting entity so no history is lost.
        let mut parts: Vec<Entity> = Vec::with_capacity(merged.merged_from.len());
        for (idx, part_id) in merged.merged_from.iter().enumerate() {
            let canonical_name = if idx == 0 {
                merged.canonical_name.clone()
            } else {
                format!("{}-{}", merged.canonical_name, part_id)
            };
            parts.push(Entity {
                entity_id: part_id.clone(),
                canonical_name,
                aliases: merged.aliases.clone(),
                merged_from: merged.merged_from.clone(),
            });
        }

        // Emit one %global:Entity per resulting part, in deterministic order.
        let mut outputs = Vec::with_capacity(parts.len());
        for part in parts {
            let data = serde_json::to_value(&part).map_err(|e| {
                OrganelleError::OutputInvalid(format!("failed to serialize Entity: {e}"))
            })?;
            outputs.push(TypedValue::new(TypeRef::new(Layer::Global, "Entity"), data));
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(id: &str, name: &str, aliases: &[&str], merged_from: &[&str]) -> Entity {
        Entity {
            entity_id: id.into(),
            canonical_name: name.into(),
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
            merged_from: merged_from.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn tv(e: &Entity) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(e).unwrap(),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = EntitySplit;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Entity")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Entity")]);
    }

    #[test]
    fn splits_merged_entity_preserving_history() {
        let merged = entity(
            "ent-merged",
            "Zack",
            &["Zachary", "Z"],
            &["ent-a", "ent-b"],
        );
        let out = EntitySplit.execute(&[tv(&merged)]).unwrap();
        assert_eq!(out.len(), 2);
        for o in &out {
            assert_eq!(o.type_ref.layer, Layer::Global);
            assert_eq!(o.type_ref.name, "Entity");
        }
        let a: Entity = serde_json::from_value(out[0].data.clone()).unwrap();
        let b: Entity = serde_json::from_value(out[1].data.clone()).unwrap();
        assert_eq!(a.entity_id, "ent-a");
        assert_eq!(b.entity_id, "ent-b");
        // Full history preserved on both parts.
        assert_eq!(a.aliases, vec!["Zachary".to_string(), "Z".to_string()]);
        assert_eq!(b.aliases, vec!["Zachary".to_string(), "Z".to_string()]);
        assert_eq!(a.merged_from, vec!["ent-a".to_string(), "ent-b".to_string()]);
        assert_eq!(b.merged_from, vec!["ent-a".to_string(), "ent-b".to_string()]);
        // First part keeps canonical name.
        assert_eq!(a.canonical_name, "Zack");
    }

    #[test]
    fn rejects_entity_without_merge_history() {
        let e = entity("ent-x", "Solo", &[], &[]);
        let err = EntitySplit.execute(&[tv(&e)]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_wrong_input_count() {
        let err = EntitySplit.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = EntitySplit.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn deterministic_output() {
        let merged = entity("m", "N", &["a"], &["p1", "p2"]);
        let r1 = EntitySplit.execute(&[tv(&merged)]).unwrap();
        let r2 = EntitySplit.execute(&[tv(&merged)]).unwrap();
        assert_eq!(r1.len(), r2.len());
        for (x, y) in r1.iter().zip(r2.iter()) {
            assert_eq!(x.data, y.data);
            assert_eq!(x.hash, y.hash);
        }
    }
}