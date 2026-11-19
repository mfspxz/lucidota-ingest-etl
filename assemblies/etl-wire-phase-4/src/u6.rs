use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::ParsedDoc;
use serde::{Deserialize, Serialize};

/// ParserGoldenTests: WO-055 (wiring): re-implement the accepted WO-055 ParserGoldenTests as a typed organelle with input %global:ParsedDoc and output %global:ParsedDoc. Parser golden tests: fixed corpus of inputs with expected ParsedDoc outputs; any parser change that alters a golden output fails loudly. [NEW] NEW: wire in (tests).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParserGoldenTests;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GoldenCase {
    input_source_id: String,
    expected_text: String,
    expected_format: String,
    expected_parser_id: String,
}

impl ParserGoldenTests {
    fn get_golden_corpus() -> Vec<GoldenCase> {
        // Fixed corpus of accepted golden tests for the parser.
        // In a real implementation, this might be loaded from a static asset, 
        // but for the organelle implementation, we define the accepted baseline here.
        vec![
            GoldenCase {
                input_source_id: "golden-001".into(),
                expected_text: "Normalized content for doc 1".into(),
                expected_format: "markdown".into(),
                expected_parser_id: "md-parser-v1".into(),
            },
            GoldenCase {
                input_source_id: "golden-002".into(),
                expected_text: "Normalized content for doc 2".into(),
                expected_format: "pdf".into(),
                expected_parser_id: "pdf-parser-v1".into(),
            },
        ]
    }
}

impl Organelle for ParserGoldenTests {
    fn name(&self) -> &str { "parser-golden-tests" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "ParsedDoc")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "ParsedDoc")] }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected("Expected exactly 1 input".into()));
        }

        let input_val: ParsedDoc = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::TypeMismatch { 
                expected: "ParsedDoc".into(), 
                got: format!("Invalid JSON: {}", e) 
            })?;

        let corpus = Self::get_golden_corpus();
        
        // Find the golden case corresponding to this source_id
        let golden = corpus.iter().find(|c| c.input_source_id == input_val.source_id)
            .ok_or_else(|| OrganelleError::ExecutionFailed(format!("No golden test found for source_id: {}", input_val.source_id)))?;

        // Validate that the current parser output matches the golden expectation
        if input_val.text != golden.expected_text {
            return Err(OrganelleError::ExecutionFailed(format!(
                "Golden Test Failure [Text]: source {} expected '{}', got '{}'", 
                input_val.source_id, golden.expected_text, input_val.text
            )));
        }

        if input_val.format != golden.expected_format {
            return Err(OrganelleError::ExecutionFailed(format!(
                "Golden Test Failure [Format]: source {} expected '{}', got '{}'", 
                input_val.source_id, golden.expected_format, input_val.format
            )));
        }

        if input_val.parser_id != golden.expected_parser_id {
            return Err(OrganelleError::ExecutionFailed(format!(
                "Golden Test Failure [ParserId]: source {} expected '{}', got '{}'", 
                input_val.source_id, golden.expected_parser_id, input_val.parser_id
            )));
        }

        // If it passes, we emit the ParsedDoc as is to signal success in the pipeline
        let output_data = serde_json::to_value(&input_val)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Serialization failed: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "ParsedDoc"), output_data)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::ParsedDoc;

    #[test]
    fn membrane_smoke() {
        let o = ParserGoldenTests;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }

    #[test]
    fn test_golden_pass() {
        let o = ParserGoldenTests;
        let doc = ParsedDoc {
            source_id: "golden-001".into(),
            format: "markdown".into(),
            text: "Normalized content for doc 1".into(),
            metadata: serde_json::json!({}),
            parser_id: "md-parser-v1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"), 
            serde_json::to_value(&doc).unwrap()
        );
        
        let result = o.execute(&[input]);
        assert!(result.is_ok());
    }

    #[test]
    fn test_golden_fail_text() {
        let o = ParserGoldenTests;
        let doc = ParsedDoc {
            source_id: "golden-001".into(),
            format: "markdown".into(),
            text: "WRONG TEXT".into(),
            metadata: serde_json::json!({}),
            parser_id: "md-parser-v1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"), 
            serde_json::to_value(&doc).unwrap()
        );
        
        let result = o.execute(&[input]);
        match result {
            Err(OrganelleError::ExecutionFailed(msg)) => assert!(msg.contains("Golden Test Failure [Text]")),
            _ => panic!("Expected ExecutionFailed for text mismatch"),
        }
    }

    #[test]
    fn test_missing_golden() {
        let o = ParserGoldenTests;
        let doc = ParsedDoc {
            source_id: "unknown-id".into(),
            format: "markdown".into(),
            text: "some text".into(),
            metadata: serde_json::json!({}),
            parser_id: "md-parser-v1".into(),
        };
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"), 
            serde_json::to_value(&doc).unwrap()
        );
        
        let result = o.execute(&[input]);
        match result {
            Err(OrganelleError::ExecutionFailed(msg)) => assert!(msg.contains("No golden test found")),
            _ => panic!("Expected ExecutionFailed for missing golden case"),
        }
    }
}