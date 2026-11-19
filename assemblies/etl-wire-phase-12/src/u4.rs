use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

/// AccessControlPropagation: WO-133 (wiring): re-implement the accepted WO-133 AccessControlPropagation as a typed organelle with input %global:Text and output %global:Text. Access-control propagation: authority requirements propagate with the data. PRESERVE the accepted behavior INCLUDING the list-returning stub — real enforcement is Phase C, not this WO. [NEW+R] REBUILD (Phase C): returns a list; real enforcement via organelle-host Authority. This wiring WO types the interface only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AccessControlPropagation;

impl Organelle for AccessControlPropagation {
    fn name(&self) -> &str {
        "access-control-propagation"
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
        vec![TypeRef::new(Layer::Global, "Text")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input".into()));
        }

        let input_text = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        // PRESERVE the accepted behavior INCLUDING the list-returning stub.
        // Real enforcement is Phase C; this wiring WO types the interface only.
        // The stub behavior returns the input text as the result.
        let output_text = input_text.to_string();

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(output_text),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_smoke() {
        let o = AccessControlPropagation;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_propagation_stub() {
        let o = AccessControlPropagation;
        let input_val = "test authority data";
        let inputs = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(input_val),
        )];

        let results = o.execute(&inputs).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].data.as_str().unwrap(), input_val);
        assert_eq!(results[0].type_ref.name, "Text");
        assert_eq!(results[0].type_ref.layer, Layer::Global);
    }

    #[test]
    fn test_invalid_input_type() {
        let o = AccessControlPropagation;
        let inputs = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(123), // Number instead of string
        )];

        let result = o.execute(&inputs);
        assert!(matches!(result, Err(OrganelleError::ExecutionFailed(_))));
    }
}