use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Entity;
use serde::{Deserialize, Serialize};

/// CanonicalEntityAssignment: WO-084 (wiring): re-implement the accepted WO-084 CanonicalEntityAssignment as a typed organelle with input %global:Entity and output %global:Entity. Canonical entity assignment: merged entities get one canonical id + name; aliases recorded; D10: an alias case-insensitively equal to the canonical name is NOT new. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalEntityAssignment;

/// Input payload for canonical entity assignment: a set of candidate
/// entities that should be merged into a single canonical entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalEntityAssignmentInput {
    /// Candidate entities to merge. The first entry is treated as the
    /// primary; its id and canonical name win.
    pub candidates: Vec<Entity>,
}

/// Output payload: the single canonical entity after merging.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalEntityAssignmentOutput {
    pub entity: Entity,
}

fn normalize_alias_key(s: &str) -> String {
    s.to_lowercase()
}

fn assign_canonical(input: CanonicalEntityAssignmentInput) -> Result<Entity, OrganelleError> {
    if input.candidates.is_empty() {
        return Err(OrganelleError::ExecutionFailed(
            "canonical entity assignment requires at least one candidate".into(),
        ));
    }

    let mut iter = input.candidates.into_iter();
    // The empty case returned above, so next() is Some — but a
    // violated invariant is a typed error (C9), never a panic.
    let Some(primary) = iter.next() else {
        return Err(OrganelleError::ExecutionFailed(
            "canonical entity assignment requires at least one candidate".into(),
        ));
    };

    let canonical_name = primary.canonical_name.clone();
    let canonical_key = normalize_alias_key(&canonical_name);

    let mut aliases: Vec<String> = Vec::new();
    let mut seen_alias_keys: Vec<String> = Vec::new();
    let mut merged_from: Vec<String> = Vec::new();

    // Seed aliases from the primary, applying D10.
    for a in primary.aliases.iter() {
        let key = normalize_alias_key(a);
        if key == canonical_key {
            continue;
        }
        if seen_alias_keys.iter().any(|k| k == &key) {
            continue;
        }
        seen_alias_keys.push(key);
        aliases.push(a.clone());
    }
    for m in primary.merged_from.iter() {
        if !merged_from.iter().any(|x| x == m) {
            merged_from.push(m.clone());
        }
    }

    for cand in iter {
        // Record the merged-from id.
        if !merged_from.iter().any(|x| x == &cand.entity_id) {
            merged_from.push(cand.entity_id.clone());
        }
        // Candidate's canonical name becomes an alias (D10 applies).
        let cand_name_key = normalize_alias_key(&cand.canonical_name);
        if cand_name_key != canonical_key && !seen_alias_keys.iter().any(|k| k == &cand_name_key) {
            seen_alias_keys.push(cand_name_key);
            aliases.push(cand.canonical_name.clone());
        }
        // Candidate's aliases also fold in (D10 applies).
        for a in cand.aliases.iter() {
            let key = normalize_alias_key(a);
            if key == canonical_key {
                continue;
            }
            if seen_alias_keys.iter().any(|k| k == &key) {
                continue;
            }
            seen_alias_keys.push(key);
            aliases.push(a.clone());
        }
        // Candidate's merged_from also folds in.
        for m in cand.merged_from.iter() {
            if !merged_from.iter().any(|x| x == m) {
                merged_from.push(m.clone());
            }
        }
    }

    Ok(Entity {
        entity_id: primary.entity_id,
        canonical_name,
        aliases,
        merged_from,
    })
}

impl Organelle for CanonicalEntityAssignment {
    fn name(&self) -> &str {
        "canonical-entity-assignment"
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
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        let expected = TypeRef::new(Layer::Global, "Entity");
        if input.type_ref.layer != expected.layer || input.type_ref.name != expected.name {
            return Err(OrganelleError::TypeMismatch {
                expected: format!("{:?}:{}", expected.layer, expected.name),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let parsed: CanonicalEntityAssignmentInput =
            serde_json::from_value(input.data.clone()).map_err(|e| {
                OrganelleError::ExecutionFailed(format!(
                    "failed to deserialize CanonicalEntityAssignmentInput: {e}"
                ))
            })?;

        let entity = assign_canonical(parsed)?;

        let out_value = serde_json::to_value(&entity).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Entity: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ent(id: &str, name: &str, aliases: &[&str], merged: &[&str]) -> Entity {
        Entity {
            entity_id: id.into(),
            canonical_name: name.into(),
            aliases: aliases.iter().map(|s| s.to_string()).collect(),
            merged_from: merged.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn run(input: CanonicalEntityAssignmentInput) -> Entity {
        let o = CanonicalEntityAssignment;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(&input).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Entity");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = CanonicalEntityAssignment;
        assert_eq!(o.name(), "canonical-entity-assignment");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Entity");
        assert_eq!(o.outputs()[0].name, "Entity");
    }

    #[test]
    fn single_candidate_passthrough() {
        let e = ent("e1", "Zack", &["Zachary"], &[]);
        let out = run(CanonicalEntityAssignmentInput {
            candidates: vec![e.clone()],
        });
        assert_eq!(out.entity_id, "e1");
        assert_eq!(out.canonical_name, "Zack");
        assert_eq!(out.aliases, vec!["Zachary".to_string()]);
    }

    #[test]
    fn merge_two_entities() {
        let a = ent("e1", "Zack", &["Zachary"], &[]);
        let b = ent("e2", "Zackary", &["Z"], &["m2"]);
        let out = run(CanonicalEntityAssignmentInput {
            candidates: vec![a, b],
        });
        assert_eq!(out.entity_id, "e1");
        assert_eq!(out.canonical_name, "Zack");
        assert!(out.aliases.contains(&"Zachary".to_string()));
        assert!(out.aliases.contains(&"Zackary".to_string()));
        assert!(out.aliases.contains(&"Z".to_string()));
        assert!(out.merged_from.contains(&"e2".to_string()));
        assert!(out.merged_from.contains(&"m2".to_string()));
    }

    #[test]
    fn d10_alias_equal_to_canonical_is_not_new() {
        let a = ent("e1", "Zack", &[], &[]);
        let b = ent("e2", "zack", &["ZACK"], &[]);
        let out = run(CanonicalEntityAssignmentInput {
            candidates: vec![a, b],
        });
        assert_eq!(out.canonical_name, "Zack");
        assert!(
            out.aliases.is_empty(),
            "case-insensitive equal alias must not be recorded: {:?}",
            out.aliases
        );
    }

    #[test]
    fn d10_primary_alias_equal_to_canonical_dropped() {
        let a = ent("e1", "Zack", &["zack", "Zachary"], &[]);
        let out = run(CanonicalEntityAssignmentInput { candidates: vec![a] });
        assert_eq!(out.aliases, vec!["Zachary".to_string()]);
    }

    #[test]
    fn duplicate_aliases_deduped_case_insensitively() {
        let a = ent("e1", "Zack", &["Zachary"], &[]);
        let b = ent("e2", "Other", &["zachary", "ZACHARY"], &[]);
        let out = run(CanonicalEntityAssignmentInput {
            candidates: vec![a, b],
        });
        let zach_count = out
            .aliases
            .iter()
            .filter(|s| s.eq_ignore_ascii_case("zachary"))
            .count();
        assert_eq!(zach_count, 1);
    }

    #[test]
    fn empty_candidates_rejected() {
        let o = CanonicalEntityAssignment;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(&CanonicalEntityAssignmentInput {
                candidates: vec![],
            })
            .unwrap(),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = CanonicalEntityAssignment;
        let err = o.execute(&[]).unwrap_err();
        match err {
            OrganelleError::MembraneRejected(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn wrong_type_ref_rejected() {
        let o = CanonicalEntityAssignment;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({"candidates": []}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { .. } => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn deterministic_output() {
        let a = ent("e1", "Zack", &["Zachary"], &[]);
        let b = ent("e2", "Zackary", &["Z"], &["m2"]);
        let input = CanonicalEntityAssignmentInput {
            candidates: vec![a, b],
        };
        let o = CanonicalEntityAssignment;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(&input).unwrap(),
        );
        let out1 = o.execute(&[tv.clone()]).unwrap();
        let out2 = o.execute(&[tv]).unwrap();
        assert_eq!(out1[0].hash, out2[0].hash);
        assert_eq!(out1[0].data, out2[0].data);
    }
}