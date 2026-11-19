use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::ParsedDoc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// The four typed parser failure classes from WO-054.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParserErrorKind {
    UnsupportedFormat,
    TruncatedInput,
    CorruptStructure,
    BudgetExceeded,
}

/// A typed parser error carrying the evidence needed to reproduce it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParserErrorRecord {
    pub kind: ParserErrorKind,
    pub source_id: String,
    pub format: String,
    pub parser_id: String,
    /// Byte offset into the raw input where the failure was detected.
    pub offset: usize,
    /// Human-readable detail (deterministic, no timestamps).
    pub detail: String,
    /// sha256 of the raw input bytes (evidence anchor).
    pub input_hash: String,
}

impl ParserErrorRecord {
    fn new(
        kind: ParserErrorKind,
        source_id: &str,
        format: &str,
        parser_id: &str,
        offset: usize,
        detail: &str,
        input_hash: &str,
    ) -> Self {
        Self {
            kind,
            source_id: source_id.to_string(),
            format: format.to_string(),
            parser_id: parser_id.to_string(),
            offset,
            detail: detail.to_string(),
            input_hash: input_hash.to_string(),
        }
    }
}

/// Classify a parse failure into a typed error record.
///
/// The classifier inspects the ParsedDoc's metadata for a `parse_error`
/// object of the shape:
///   { "kind": "unsupported_format"|"truncated_input"|"corrupt_structure"|"budget_exceeded",
///     "offset": <usize>, "detail": <string> }
/// If present, it is normalized into a ParserErrorRecord and attached
/// under metadata.parser_error_taxonomy. If absent, the doc is passed
/// through unchanged (no failure to classify).
fn classify(doc: &ParsedDoc) -> Option<ParserErrorRecord> {
    let err = doc.metadata.get("parse_error")?;
    let kind_str = err.get("kind").and_then(Value::as_str)?;
    let kind = match kind_str {
        "unsupported_format" => ParserErrorKind::UnsupportedFormat,
        "truncated_input" => ParserErrorKind::TruncatedInput,
        "corrupt_structure" => ParserErrorKind::CorruptStructure,
        "budget_exceeded" => ParserErrorKind::BudgetExceeded,
        _ => return None,
    };
    let offset = err
        .get("offset")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(0);
    let detail = err
        .get("detail")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let input_hash = err
        .get("input_hash")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    Some(ParserErrorRecord::new(
        kind,
        &doc.source_id,
        &doc.format,
        &doc.parser_id,
        offset,
        &detail,
        &input_hash,
    ))
}

/// ParserErrorTaxonomy: WO-054 (wiring): re-implement the accepted WO-054 ParserErrorTaxonomy as a typed organelle with input %global:ParsedDoc and output %global:ParsedDoc. Parser error taxonomy: every parse failure maps to a typed error (unsupported format, truncated input, corrupt structure, budget exceeded); errors carry the evidence needed to reproduce them. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParserErrorTaxonomy;

impl Organelle for ParserErrorTaxonomy {
    fn name(&self) -> &str {
        "parser-error-taxonomy"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "ParsedDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "global:ParsedDoc".to_string(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let mut doc: ParsedDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize ParsedDoc: {e}"))
        })?;

        if let Some(record) = classify(&doc) {
            let record_value = serde_json::to_value(&record).map_err(|e| {
                OrganelleError::ExecutionFailed(format!(
                    "failed to serialize ParserErrorRecord: {e}"
                ))
            })?;
            if !doc.metadata.is_object() {
                doc.metadata = Value::Object(serde_json::Map::new());
            }
            if let Value::Object(map) = &mut doc.metadata {
                map.insert("parser_error_taxonomy".to_string(), record_value);
            }
        }

        let out_value = serde_json::to_value(&doc).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize ParsedDoc: {e}"))
        })?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_doc(metadata: Value) -> ParsedDoc {
        ParsedDoc {
            source_id: "s1".into(),
            format: "markdown".into(),
            text: "hello".into(),
            metadata,
            parser_id: "md/1.0".into(),
        }
    }

    fn run(doc: ParsedDoc) -> ParsedDoc {
        let o = ParserErrorTaxonomy;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(&doc).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "ParsedDoc");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ParserErrorTaxonomy;
        assert_eq!(o.name(), "parser-error-taxonomy");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn passthrough_when_no_error() {
        let doc = make_doc(json!({"stickers": ["a"]}));
        let out = run(doc.clone());
        assert_eq!(out, doc);
        assert!(out.metadata.get("parser_error_taxonomy").is_none());
    }

    #[test]
    fn classifies_unsupported_format() {
        let doc = make_doc(json!({
            "parse_error": {
                "kind": "unsupported_format",
                "offset": 0,
                "detail": "unknown magic",
                "input_hash": "abc"
            }
        }));
        let out = run(doc);
        let rec = out.metadata.get("parser_error_taxonomy").unwrap();
        assert_eq!(rec["kind"], "unsupported_format");
        assert_eq!(rec["source_id"], "s1");
        assert_eq!(rec["format"], "markdown");
        assert_eq!(rec["parser_id"], "md/1.0");
        assert_eq!(rec["offset"], 0);
        assert_eq!(rec["detail"], "unknown magic");
        assert_eq!(rec["input_hash"], "abc");
    }

    #[test]
    fn classifies_truncated_input() {
        let doc = make_doc(json!({
            "parse_error": {
                "kind": "truncated_input",
                "offset": 42,
                "detail": "eof mid-token",
                "input_hash": "h1"
            }
        }));
        let out = run(doc);
        let rec = out.metadata.get("parser_error_taxonomy").unwrap();
        assert_eq!(rec["kind"], "truncated_input");
        assert_eq!(rec["offset"], 42);
    }

    #[test]
    fn classifies_corrupt_structure() {
        let doc = make_doc(json!({
            "parse_error": {
                "kind": "corrupt_structure",
                "offset": 7,
                "detail": "bad nesting",
                "input_hash": "h2"
            }
        }));
        let out = run(doc);
        let rec = out.metadata.get("parser_error_taxonomy").unwrap();
        assert_eq!(rec["kind"], "corrupt_structure");
    }

    #[test]
    fn classifies_budget_exceeded() {
        let doc = make_doc(json!({
            "parse_error": {
                "kind": "budget_exceeded",
                "offset": 100,
                "detail": "token budget",
                "input_hash": "h3"
            }
        }));
        let out = run(doc);
        let rec = out.metadata.get("parser_error_taxonomy").unwrap();
        assert_eq!(rec["kind"], "budget_exceeded");
        assert_eq!(rec["offset"], 100);
    }

    #[test]
    fn unknown_kind_is_passthrough() {
        let doc = make_doc(json!({
            "parse_error": { "kind": "mystery", "offset": 1 }
        }));
        let out = run(doc.clone());
        assert_eq!(out, doc);
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = ParserErrorTaxonomy;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type_ref() {
        let o = ParserErrorTaxonomy;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            json!({"chunk_id": "c"}),
        );
        let err = o.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, got } => {
                assert_eq!(expected, "global:ParsedDoc");
                assert!(got.contains("Chunk"));
            }
            other => panic!("expected TypeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn deterministic_output() {
        let doc = make_doc(json!({
            "parse_error": {
                "kind": "truncated_input",
                "offset": 3,
                "detail": "x",
                "input_hash": "h"
            }
        }));
        let a = run(doc.clone());
        let b = run(doc);
        assert_eq!(a, b);
    }
}