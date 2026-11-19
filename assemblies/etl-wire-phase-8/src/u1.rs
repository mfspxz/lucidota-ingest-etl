use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Entity, EvidenceAnchor, State, Triple};
use serde::{Deserialize, Serialize};

/// BitemporalSemantics: WO-090 (wiring): re-implement the accepted WO-090 BitemporalSemantics as a typed organelle with input %global:Entity and output %global:Triple. Bitemporal semantics: every triple carries valid time + transaction time; half-open validity [valid_from, valid_to) (D17); time is the 4th dimension. [EXTEND] EXTEND graph_os temporal primitives: reuse time_windowed_traverse / decay_weight where they fit.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BitemporalSemantics;

/// Temporal window used to stamp triples with half-open validity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalWindow {
    pub valid_from: i64,
    pub valid_to: i64,
    pub transaction_time: i64,
}

impl TemporalWindow {
    /// Half-open containment check: [valid_from, valid_to).
    pub fn contains(&self, t: i64) -> bool {
        t >= self.valid_from && t < self.valid_to
    }

    /// Overlap of two half-open windows, if any.
    pub fn intersect(&self, other: &TemporalWindow) -> Option<TemporalWindow> {
        let from = self.valid_from.max(other.valid_from);
        let to = self.valid_to.min(other.valid_to);
        if from < to {
            Some(TemporalWindow {
                valid_from: from,
                valid_to: to,
                transaction_time: self.transaction_time.max(other.transaction_time),
            })
        } else {
            None
        }
    }
}

/// Exponential decay weight for a timestamp relative to a window's
/// valid_from, mirroring graph_os::decay_weight semantics.
pub fn decay_weight(window: &TemporalWindow, t: i64, half_life: f64) -> f64 {
    if half_life <= 0.0 {
        return if window.contains(t) { 1.0 } else { 0.0 };
    }
    let dt = (t - window.valid_from) as f64;
    (-(dt / half_life) * std::f64::consts::LN_2).exp()
}

/// Time-windowed traversal filter: keep triples whose validity
/// intersects the query window (half-open).
pub fn time_windowed_traverse(triples: &[Triple], query: &TemporalWindow) -> Vec<Triple> {
    triples
        .iter()
        .filter(|t| {
            let tw = TemporalWindow {
                valid_from: t.valid_from,
                valid_to: t.valid_to,
                transaction_time: 0,
            };
            tw.intersect(query).is_some()
        })
        .cloned()
        .collect()
}

/// Build a bitemporal triple from an entity: subject = entity_id,
/// verb = "is_a", object = canonical_name, with half-open validity.
pub fn entity_to_triple(entity: &Entity, window: &TemporalWindow) -> Triple {
    Triple {
        subject: entity.entity_id.clone(),
        verb: "is_a".to_string(),
        object: entity.canonical_name.clone(),
        state: State::Claimed,
        valid_from: window.valid_from,
        valid_to: window.valid_to,
        provenance: Vec::<EvidenceAnchor>::new(),
    }
}

impl Organelle for BitemporalSemantics {
    fn name(&self) -> &str {
        "bitemporal-semantics"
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
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Entity" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Entity".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let entity: Entity = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Entity: {e}"))
        })?;

        if entity.entity_id.is_empty() {
            return Err(OrganelleError::ExecutionFailed(
                "entity_id must not be empty".to_string(),
            ));
        }

        // Deterministic bitemporal window: half-open [0, i64::MAX).
        // Transaction time is fixed at 0 for determinism (no clock reads).
        let window = TemporalWindow {
            valid_from: 0,
            valid_to: i64::MAX,
            transaction_time: 0,
        };

        let triple = entity_to_triple(&entity, &window);

        // Sanity: half-open validity must be non-empty.
        if triple.valid_from >= triple.valid_to {
            return Err(OrganelleError::OutputInvalid(
                "valid_from must be < valid_to (half-open interval)".to_string(),
            ));
        }

        let value = serde_json::to_value(&triple).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Triple: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entity_value() -> serde_json::Value {
        json!({
            "entity_id": "ent-1",
            "canonical_name": "Zack",
            "aliases": ["Zachary"],
            "merged_from": []
        })
    }

    #[test]
    fn membrane_smoke() {
        let o = BitemporalSemantics;
        assert_eq!(o.name(), "bitemporal-semantics");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Entity");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Triple");
    }

    #[test]
    fn produces_bitemporal_triple() {
        let o = BitemporalSemantics;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Entity"), entity_value());
        let out = o.execute(&[input]).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Triple");
        let triple: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(triple.subject, "ent-1");
        assert_eq!(triple.verb, "is_a");
        assert_eq!(triple.object, "Zack");
        assert_eq!(triple.state, State::Claimed);
        assert!(triple.valid_from < triple.valid_to);
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = BitemporalSemantics;
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Chunk"), json!({}));
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_empty_entity_id() {
        let o = BitemporalSemantics;
        let bad = json!({
            "entity_id": "",
            "canonical_name": "X",
            "aliases": [],
            "merged_from": []
        });
        let input = TypedValue::new(TypeRef::new(Layer::Global, "Entity"), bad);
        assert!(o.execute(&[input]).is_err());
    }

    #[test]
    fn half_open_containment() {
        let w = TemporalWindow {
            valid_from: 10,
            valid_to: 20,
            transaction_time: 0,
        };
        assert!(!w.contains(9));
        assert!(w.contains(10));
        assert!(w.contains(19));
        assert!(!w.contains(20));
    }

    #[test]
    fn window_intersection() {
        let a = TemporalWindow {
            valid_from: 0,
            valid_to: 10,
            transaction_time: 0,
        };
        let b = TemporalWindow {
            valid_from: 5,
            valid_to: 15,
            transaction_time: 0,
        };
        let i = a.intersect(&b).unwrap();
        assert_eq!(i.valid_from, 5);
        assert_eq!(i.valid_to, 10);

        let c = TemporalWindow {
            valid_from: 20,
            valid_to: 30,
            transaction_time: 0,
        };
        assert!(a.intersect(&c).is_none());
    }

    #[test]
    fn time_windowed_traverse_filters() {
        let t1 = Triple {
            subject: "a".into(),
            verb: "b".into(),
            object: "c".into(),
            state: State::Proven,
            valid_from: 0,
            valid_to: 10,
            provenance: vec![],
        };
        let t2 = Triple {
            subject: "d".into(),
            verb: "e".into(),
            object: "f".into(),
            state: State::Claimed,
            valid_from: 20,
            valid_to: 30,
            provenance: vec![],
        };
        let q = TemporalWindow {
            valid_from: 5,
            valid_to: 25,
            transaction_time: 0,
        };
        let hits = time_windowed_traverse(&[t1.clone(), t2.clone()], &q);
        assert_eq!(hits.len(), 2);

        let q2 = TemporalWindow {
            valid_from: 11,
            valid_to: 19,
            transaction_time: 0,
        };
        assert!(time_windowed_traverse(&[t1, t2], &q2).is_empty());
    }

    #[test]
    fn decay_weight_bounds() {
        let w = TemporalWindow {
            valid_from: 0,
            valid_to: 100,
            transaction_time: 0,
        };
        let w0 = decay_weight(&w, 0, 10.0);
        assert!((w0 - 1.0).abs() < 1e-9);
        let w10 = decay_weight(&w, 10, 10.0);
        assert!((w10 - 0.5).abs() < 1e-9);
        let wneg = decay_weight(&w, 0, 0.0);
        assert!((wneg - 1.0).abs() < 1e-9);
    }
}