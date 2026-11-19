use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::ParsedDoc;
use serde::{Deserialize, Serialize};

/// FormatDetection: WO-051 (wiring): re-implement the accepted WO-051 FormatDetection as a typed organelle with input %global:ParsedDoc and output %global:ParsedDoc. Format detection: content-based detection (magic bytes + structure, never extension alone); detected format recorded on the ParsedDoc; unknown formats quarantine, never guessed. [PORT] PORT KORPUS content classification: verify against KORPUS rules at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FormatDetection;

impl Organelle for FormatDetection {
    fn name(&self) -> &str { "format-detection" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "ParsedDoc")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "ParsedDoc")] }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        let input_val = inputs.get(0).ok_or_else(|| OrganelleError::ExecutionFailed("missing input".into()))?;
        
        let mut doc: ParsedDoc = serde_json::from_value(input_val.data.clone())
            .map_err(|e| OrganelleError::TypeMismatch { 
                expected: "ParsedDoc".into(), 
                got: format!("Invalid JSON: {}", e) 
            })?;

        let content = doc.text.as_bytes();
        
        // Content-based detection (Magic Bytes + Structure)
        // Rule: Never guess. If no match, mark as "unknown" for quarantine.
        let detected_format = if content.starts_with(b"%PDF") {
            "pdf".to_string()
        } else if content.starts_with(b"\x89PNG\r\n\x1a\n") {
            "png".to_string()
        } else if content.starts_with(b"PK\x03\x04") {
            "zip-archive".to_string()
        } else if content.starts_with(b"{\"") || (content.starts_with(b"[") && content.ends_with(b"]")) {
            if serde_json::from_slice::<serde_json::Value>(content).is_ok() {
                "json".to_string()
            } else {
                "unknown".to_string()
            }
        } else if content.starts_with(b"---") || doc.text.contains("---") {
            "yaml".to_string()
        } else if content.starts_with(b"# ") || doc.text.contains("\n# ") {
            "markdown".to_string()
        } else {
            "unknown".to_string()
        };

        doc.format = detected_format;

        let output_val = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(&doc).map_err(|e| OrganelleError::ExecutionFailed(e.to_string()))?
        );

        Ok(vec![output_val])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::ParsedDoc;

    fn create_parsed_doc(text: &str) -> TypedValue {
        let doc = ParsedDoc {
            source_id: "test-id".into(),
            format: "unspecified".into(),
            text: text.into(),
            metadata: serde_json::json!({}),
            parser_id: "init".into(),
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(&doc).unwrap()
        )
    }

    #[test]
    fn test_pdf_detection() {
        let o = FormatDetection;
        let input = create_parsed_doc("%PDF-1.4 content");
        let result = o.execute(&[input]).unwrap();
        let out_doc: ParsedDoc = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(out_doc.format, "pdf");
    }

    #[test]
    fn test_json_detection() {
        let o = FormatDetection;
        let input = create_parsed_doc("{\"key\": \"value\"}");
        let result = o.execute(&[input]).unwrap();
        let out_doc: ParsedDoc = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(out_doc.format, "json");
    }

    #[test]
    fn test_markdown_detection() {
        let o = FormatDetection;
        let input = create_parsed_doc("# Header\nSome text");
        let result = o.execute(&[input]).unwrap();
        let out_doc: ParsedDoc = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(out_doc.format, "markdown");
    }

    #[test]
    fn test_unknown_quarantine() {
        let o = FormatDetection;
        let input = create_parsed_doc("Just some random text with no markers");
        let result = o.execute(&[input]).unwrap();
        let out_doc: ParsedDoc = serde_json::from_value(result[0].data.clone()).unwrap();
        assert_eq!(out_doc.format, "unknown");
    }

    #[test]
    fn membrane_smoke() {
        let o = FormatDetection;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }
}