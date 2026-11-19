use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use sha2::{Sha256, Digest};
use serde::{Serialize, Deserialize};

/// SignedCheckpoints: WO-135 (wiring): re-implement the accepted WO-135 SignedCheckpoints as a typed organelle with input %global:Text and output %global:Text. Signed checkpoints: DO NOT POLISH THE FAKE. Re-implement the accepted interface (Text in, Text out) with the SAME fake behavior byte-for-byte (SHA256-as-signature, empty inclusion proof, hardcoded status) — this unit is RETIRED in Phase B and rebuilt over pl wsign in Phase C; the wiring WO only types its interface so the chain connects. [RETIRE+R] RETIRE + REBUILD: the current unit is a fake (forgeable hash signature, no Merkle tree, no verify function). Phase B retires it; Phase C rebuilds as a thin organelle over pl wsign (real key, real signatures, real Merkle tree, real verify path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedCheckpoints;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FakeCheckpointResponse {
    status: String,
    signature: String,
    inclusion_proof: Vec<String>,
}

impl Organelle for SignedCheckpoints {
    fn name(&self) -> &str { "signed-checkpoints" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Text")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Text")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input_text = inputs[0].data.as_str().ok_or_else(|| {
            OrganelleError::ExecutionFailed("expected string input".into())
        })?;

        // FAKE BEHAVIOR: SHA256-as-signature, empty inclusion proof, hardcoded status
        let mut hasher = Sha256::new();
        hasher.update(input_text.as_bytes());
        let signature = hex::encode(hasher.finalize());

        let response = FakeCheckpointResponse {
            status: "verified".to_string(),
            signature,
            inclusion_proof: vec![],
        };

        let output_json = serde_json::to_string(&response).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("serialization failed: {}", e))
        })?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!(output_json))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_smoke() {
        let o = SignedCheckpoints;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_fake_behavior() {
        let o = SignedCheckpoints;
        let input_val = "test-payload";
        let inputs = vec![TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!(input_val))];
        
        let results = o.execute(&inputs).expect("Execution failed");
        let output_text = results[0].data.as_str().expect("Output should be string");
        
        let response: FakeCheckpointResponse = serde_json::from_str(output_text).expect("Invalid JSON output");
        
        assert_eq!(response.status, "verified");
        assert!(response.inclusion_proof.is_empty());
        
        let mut hasher = Sha256::new();
        hasher.update(input_val.as_bytes());
        let expected_sig = hex::encode(hasher.finalize());
        assert_eq!(response.signature, expected_sig);
    }
}