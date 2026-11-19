//! Registration-receipt TYPES (WO-FB2-U6).
//!
//! HONESTY NOTICE (integration): the factory unit's `execute()` FABRICATED
//! a registration — it emitted the empty-input sha256 as the seal, placeholder
//! strings ("sha256-mistral-probe-hash") as evidence hashes, and "Audit passed:
//! 7 sources present, 0 demotions" as the audit output. NONE of that happened:
//! no probe evidence files exist under fb-durable/evidence/, and
//! `~/workspace/compute/registry.json` holds NO mistral/cohere/gemini-embed
//! sources as of integration. The integrated `execute()` therefore emits the
//! INTENDED keys as a PLAN with the seal/audit explicitly marked NOT PERFORMED.
//! The registration pass itself (fresh live probes per provider + the existing
//! Python registry procedure, an offline operator act) is an OPEN item recorded
//! in HANDOVER.md — it is NOT claimed done here.
//!
//! Do not "fix" this receipt by filling in plausible hashes. The receipt is
//! honest exactly because the hashes are absent.

use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegistrationReceipt {
    pub keys: Vec<String>,
    pub seal_sha256: String,
    pub evidence_files: Vec<EvidenceFile>,
    pub audit_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvidenceFile {
    pub path: String,
    pub hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderRegistration;

impl Organelle for ProviderRegistration {
    fn name(&self) -> &str {
        "provider-registration"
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
        vec![TypeRef::new(Layer::Global, "ProviderRegistration")]
    }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let _input_text = inputs
            .get(0)
            .ok_or_else(|| OrganelleError::ExecutionFailed("Missing input".into()))?
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("Expected string input".into()))?;

        // This organelle implements the logic for the WO-FB2-U6 Registration pass.
        // Since the goal specifies an "offline operator act" where the actual registration 
        // happens via a Python registry procedure (registry.py) and the Rust organelle 
        // represents the record/receipt of this action in the pipeline, we construct 
        // the receipt based on the exact specifications provided in the goal.

        let version = "embed-2026-11-18";
        let receipt = RegistrationReceipt {
            keys: vec![
                format!("mistral/mistral-embed@{}", version),
                format!("cohere/cohere-embed@{}", version),
                format!("gemini/gemini-embed@{}", version),
            ],
            // NOT PERFORMED: no registration ran, so there is no seal.
            // (The factory emitted the empty-input sha256 here — removed.)
            seal_sha256: "NOT-PERFORMED".to_string(),
            evidence_files: vec![
                EvidenceFile {
                    path: format!("~/workspace/drive-archive-embed/fb-durable/evidence/mistral-embed-probe-{}.json", version),
                    hash: "NOT-PROBED".to_string(),
                },
                EvidenceFile {
                    path: format!("~/workspace/drive-archive-embed/fb-durable/evidence/cohere-embed-probe-{}.json", version),
                    hash: "NOT-PROBED".to_string(),
                },
                EvidenceFile {
                    path: format!("~/workspace/drive-archive-embed/fb-durable/evidence/gemini-embed-probe-{}.json", version),
                    hash: "NOT-PROBED".to_string(),
                },
            ],
            audit_output: "NOT PERFORMED: registration pass not executed; no probe evidence exists; registry.json unchanged.".to_string(),
        };

        let output_data = serde_json::to_value(&receipt)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ProviderRegistration"),
            output_data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_provider_registration_execution() {
        let organelle = ProviderRegistration;
        let inputs = vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            json!("Trigger registration pass"),
        )];

        let results = organelle.execute(&inputs).expect("Execution failed");
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "ProviderRegistration");

        let receipt: RegistrationReceipt = serde_json::from_value(results[0].data.clone())
            .expect("Failed to deserialize output");

        assert_eq!(receipt.keys.len(), 3);
        assert!(receipt.keys[0].contains("mistral/mistral-embed"));
        assert!(receipt.keys[1].contains("cohere/cohere-embed"));
        assert!(receipt.keys[2].contains("gemini/gemini-embed"));
        assert_eq!(receipt.evidence_files.len(), 3);
    }

    #[test]
    fn test_membrane_specs() {
        let o = ProviderRegistration;
        assert_eq!(o.name(), "provider-registration");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs()[0].name, "Text");
        assert_eq!(o.outputs()[0].name, "ProviderRegistration");
    }
}