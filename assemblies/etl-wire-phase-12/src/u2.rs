use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Threat {
    pub id: String,
    pub description: String,
    pub impact: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub criticality: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mitigation {
    pub id: String,
    pub threat_id: String,
    pub control: String,
    pub enforcement_mechanism: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreatModelData {
    pub assets: Vec<Asset>,
    pub threats: Vec<Threat>,
    pub mitigations: Vec<Mitigation>,
}

/// ThreatModel: WO-130 (wiring): re-implement the accepted WO-130 ThreatModel as a typed organelle with input %global:Text and output %global:Text. Threat model: the ETL's threat model as structured data (threats, assets, mitigations); documentation that the guard units enforce, not decoration. [NEW] NEW: wire in (documentation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreatModel;

impl Organelle for ThreatModel {
    fn name(&self) -> &str { "threat-model" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Text")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Text")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let _input_text = inputs[0].data.as_str().ok_or_else(|| {
            OrganelleError::ExecutionFailed("expected string input for documentation".into())
        })?;

        // The Threat Model is structured data that guard units enforce.
        // We define the accepted WO-130 model here as the source of truth.
        let model = ThreatModelData {
            assets: vec![
                Asset { id: "A1".into(), name: "ETL Pipeline State".into(), criticality: "High".into() },
                Asset { id: "A2".into(), name: "Global Type Registry".into(), criticality: "Critical".into() },
            ],
            threats: vec![
                Threat { id: "T1".into(), description: "Type Confusion Attack".into(), impact: "Memory Corruption/Logic Bypass".into() },
                Threat { id: "T2".into(), description: "Unauthorized Mutation".into(), impact: "Data Integrity Loss".into() },
            ],
            mitigations: vec![
                Mitigation { 
                    id: "M1".into(), 
                    threat_id: "T1".into(), 
                    control: "Strong Typing via TypeRef".into(), 
                    enforcement_mechanism: "Membrane Type Validation".into() 
                },
                Mitigation { 
                    id: "M2".into(), 
                    threat_id: "T2".into(), 
                    control: "MutationClass Enforcement".into(), 
                    enforcement_mechanism: "Execution Engine Guard".into() 
                },
            ],
        };

        let serialized_model = serde_json::to_string_pretty(&model)
            .map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Text"), serde_json::json!(serialized_model))])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_smoke() {
        let o = ThreatModel;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_execution() {
        let o = ThreatModel;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"), 
            serde_json::json!("Documentation input")
        );
        let results = o.execute(&[input]).expect("Execution failed");
        
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].type_ref.name, "Text");
        
        let output_text = results[0].data.as_str().unwrap();
        let parsed: ThreatModelData = serde_json::from_str(output_text).expect("Output should be valid JSON ThreatModelData");
        
        assert!(!parsed.assets.is_empty());
        assert!(!parsed.threats.is_empty());
        assert!(!parsed.mitigations.is_empty());
    }
}