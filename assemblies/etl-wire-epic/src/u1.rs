use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, EvidenceAnchor, State, Triple};
use serde::{Deserialize, Serialize};

/// CanonicalSourceEventIdentity: WO-171 (wiring): re-implement the accepted WO-171 CanonicalSourceEventIdentity as a typed organelle with input %global:Text and output %global:Triple. Canonical source-event identity: event text becomes a Triple with a stable sha256 identity (D1); same event = same id across exports. [PORT] PORT hypertimeline model: verify against the model at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalSourceEventIdentity;

/// The canonical source-event identity payload: the stable sha256 id of
/// the event text plus the text itself. Serialized deterministically so
/// the same event text always yields the same id across exports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanonicalSourceEvent {
    pub event_id: String,
    pub event_text: String,
}

impl CanonicalSourceEvent {
    /// Build the canonical event identity from raw event text.
    /// The id is sha256 of the canonical JSON of the event text, so the
    /// same event text always produces the same id (D1).
    pub fn from_text(text: &str) -> Self {
        let event_text = text.to_string();
        let event_id = stable_id(&event_text);
        CanonicalSourceEvent {
            event_id,
            event_text,
        }
    }

    /// Convert the canonical event identity into a Triple. The subject is
    /// the stable event id, the verb is the fixed canonical relation, and
    /// the object is the event text. State is Proven because the identity
    /// is derived deterministically from the text itself.
    pub fn to_triple(&self) -> Triple {
        Triple {
            subject: self.event_id.clone(),
            verb: "canonical_source_event".to_string(),
            object: self.event_text.clone(),
            state: State::Proven,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: Vec::<EvidenceAnchor>::new(),
        }
    }
}

impl Organelle for CanonicalSourceEventIdentity {
    fn name(&self) -> &str {
        "canonical-source-event-identity"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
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
        let text = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let event = CanonicalSourceEvent::from_text(text);
        let triple = event.to_triple();

        let data = serde_json::to_value(&triple)
            .map_err(|e| OrganelleError::OutputInvalid(format!("triple serialize: {e}")))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Triple;
    use sha2::{Digest, Sha256};

    fn text_input(s: &str) -> TypedValue {
        TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!(s))
    }

    #[test]
    fn membrane_smoke() {
        let o = CanonicalSourceEventIdentity;
        assert_eq!(o.name(), "canonical-source-event-identity");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "Text")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "Triple")]);
    }

    #[test]
    fn produces_triple_with_stable_id() {
        let o = CanonicalSourceEventIdentity;
        let out = o.execute(&[text_input("hello world")]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref, TypeRef::new(Layer::Global, "Triple"));
        let triple: Triple = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(triple.subject.len(), 64);
        assert_eq!(triple.object, "hello world");
        assert_eq!(triple.state, State::Proven);
        assert_eq!(triple.verb, "canonical_source_event");
    }

    #[test]
    fn same_event_same_id_across_runs() {
        let o = CanonicalSourceEventIdentity;
        let a = o.execute(&[text_input("event-x")]).unwrap();
        let b = o.execute(&[text_input("event-x")]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }

    #[test]
    fn different_events_different_ids() {
        let o = CanonicalSourceEventIdentity;
        let a = o.execute(&[text_input("event-x")]).unwrap();
        let b = o.execute(&[text_input("event-y")]).unwrap();
        let ta: Triple = serde_json::from_value(a[0].data.clone()).unwrap();
        let tb: Triple = serde_json::from_value(b[0].data.clone()).unwrap();
        assert_ne!(ta.subject, tb.subject);
    }

    #[test]
    fn id_matches_sha256_of_text() {
        let text = "canonical";
        let event = CanonicalSourceEvent::from_text(text);
        let mut h = Sha256::new();
        h.update(serde_json::to_string(&text.to_string()).unwrap().as_bytes());
        let expected = format!("{:x}", h.finalize());
        assert_eq!(event.event_id, expected);
        assert_eq!(event.event_id.len(), 64);
    }

    #[test]
    fn rejects_non_string_input() {
        let o = CanonicalSourceEventIdentity;
        let bad = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(42),
        );
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = CanonicalSourceEventIdentity;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }
}