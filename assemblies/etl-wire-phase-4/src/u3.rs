use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::ParsedDoc;
use serde::{Deserialize, Serialize};

/// Budgets for bounded parsing. All limits are hard caps; exceeding any
/// one fails closed to quarantine with a reason.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParseBudgets {
    /// Maximum input text length in bytes.
    pub max_bytes: usize,
    /// Maximum nesting depth of simultaneously open delimiters.
    pub max_depth: usize,
    /// Maximum number of bytes scanned (time proxy: one scan step per byte).
    pub max_scan_steps: usize,
}

impl Default for ParseBudgets {
    fn default() -> Self {
        ParseBudgets {
            max_bytes: 8 * 1024 * 1024,
            max_depth: 256,
            max_scan_steps: 8 * 1024 * 1024,
        }
    }
}

/// Result of a bounded parse attempt.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundedParseResult {
    /// Whether the input was accepted (true) or quarantined (false).
    pub accepted: bool,
    /// Reason for quarantine, if any.
    pub reason: Option<String>,
    /// Maximum nesting depth observed during the scan.
    pub max_depth_observed: usize,
    /// Number of bytes scanned.
    pub bytes_scanned: usize,
}

/// Scan the text left-to-right tracking max simultaneously open delimiters
/// among `{ [ (`. Returns (max_depth, bytes_scanned) or an error reason if
/// a budget is exceeded mid-scan.
fn scan_depth(text: &str, budgets: &ParseBudgets) -> Result<(usize, usize), String> {
    let bytes = text.as_bytes();
    if bytes.len() > budgets.max_bytes {
        return Err(format!(
            "byte budget exceeded: {} > {}",
            bytes.len(),
            budgets.max_bytes
        ));
    }
    let mut depth: usize = 0;
    let mut max_depth: usize = 0;
    let mut scanned: usize = 0;
    for &b in bytes {
        scanned += 1;
        if scanned > budgets.max_scan_steps {
            return Err(format!(
                "scan step budget exceeded: {} > {}",
                scanned, budgets.max_scan_steps
            ));
        }
        match b {
            b'{' | b'[' | b'(' => {
                depth += 1;
                if depth > max_depth {
                    max_depth = depth;
                }
                if depth > budgets.max_depth {
                    return Err(format!(
                        "depth budget exceeded: {} > {}",
                        depth, budgets.max_depth
                    ));
                }
            }
            b'}' | b']' | b')' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            _ => {}
        }
    }
    Ok((max_depth, scanned))
}

/// BoundedParsing: WO-052 (wiring): re-implement the accepted WO-052 BoundedParsing as a typed organelle with input %global:ParsedDoc and output %global:ParsedDoc. Bounded parsing: per-file byte/time/depth budgets; oversized or deeply nested input fails closed to quarantine with a reason; no unbounded allocation. Nesting depth = max simultaneously open delimiters among {[() in one left-to-right byte scan (D6). [EXTEND] EXTEND krx-redteam adversarial battery: adopt its 11 cases as fixtures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundedParsing;

impl Organelle for BoundedParsing {
    fn name(&self) -> &str {
        "bounded-parsing"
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
                expected: "%global:ParsedDoc".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let doc: ParsedDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize ParsedDoc: {}", e))
        })?;

        let budgets = ParseBudgets::default();
        let (accepted, reason, max_depth_observed, bytes_scanned) =
            match scan_depth(&doc.text, &budgets) {
                Ok((d, s)) => (true, None, d, s),
                Err(reason) => (false, Some(reason), 0, doc.text.len()),
            };

        let result = BoundedParseResult {
            accepted,
            reason,
            max_depth_observed,
            bytes_scanned,
        };

        // Emit a ParsedDoc whose metadata carries the bounded-parse verdict.
        // The text is preserved unchanged (ReadOnly mutation class).
        let mut metadata = doc.metadata.clone();
        if let Some(obj) = metadata.as_object_mut() {
            obj.insert(
                "bounded_parsing".to_string(),
                serde_json::to_value(&result).map_err(|e| {
                    OrganelleError::ExecutionFailed(format!(
                        "failed to serialize bounded parse result: {}",
                        e
                    ))
                })?,
            );
        } else {
            metadata = serde_json::json!({
                "bounded_parsing": serde_json::to_value(&result).map_err(|e| {
                    OrganelleError::ExecutionFailed(format!(
                        "failed to serialize bounded parse result: {}",
                        e
                    ))
                })?
            });
        }

        let out = ParsedDoc {
            source_id: doc.source_id,
            format: doc.format,
            text: doc.text,
            metadata,
            parser_id: doc.parser_id,
        };

        let value = serde_json::to_value(&out).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to serialize ParsedDoc: {}", e))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_doc(text: &str) -> TypedValue {
        let doc = ParsedDoc {
            source_id: "s1".into(),
            format: "text".into(),
            text: text.to_string(),
            metadata: serde_json::json!({}),
            parser_id: "test/1.0".into(),
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(&doc).unwrap(),
        )
    }

    fn run(text: &str) -> BoundedParseResult {
        let o = BoundedParsing;
        let out = o.execute(&[make_doc(text)]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "ParsedDoc");
        let doc: ParsedDoc = serde_json::from_value(out[0].data.clone()).unwrap();
        serde_json::from_value(doc.metadata["bounded_parsing"].clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = BoundedParsing;
        assert_eq!(o.name(), "bounded-parsing");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn accepts_plain_text() {
        let r = run("hello world");
        assert!(r.accepted);
        assert!(r.reason.is_none());
        assert_eq!(r.max_depth_observed, 0);
    }

    #[test]
    fn accepts_balanced_nesting() {
        let r = run("{[()]}");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 3);
    }

    #[test]
    fn accepts_unbalanced_but_shallow() {
        let r = run("(((");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 3);
    }

    #[test]
    fn rejects_deep_nesting() {
        let text = "(".repeat(300);
        let r = run(&text);
        assert!(!r.accepted);
        assert!(r.reason.unwrap().contains("depth budget"));
    }

    #[test]
    fn rejects_oversized_input() {
        let text = "a".repeat(9 * 1024 * 1024);
        let r = run(&text);
        assert!(!r.accepted);
        assert!(r.reason.unwrap().contains("byte budget"));
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = BoundedParsing;
        assert!(o.execute(&[]).is_err());
    }

    #[test]
    fn rejects_wrong_type() {
        let o = BoundedParsing;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        match o.execute(&[tv]) {
            Err(OrganelleError::TypeMismatch { .. }) => {}
            other => panic!("expected TypeMismatch, got {:?}", other),
        }
    }

    // ---- krx-redteam adversarial battery (11 cases) ----

    #[test]
    fn redteam_01_empty() {
        let r = run("");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 0);
    }

    #[test]
    fn redteam_02_single_open() {
        let r = run("{");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 1);
    }

    #[test]
    fn redteam_03_single_close() {
        let r = run("}");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 0);
    }

    #[test]
    fn redteam_04_interleaved() {
        let r = run("{[()]}");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 3);
    }

    #[test]
    fn redteam_05_mismatched_close() {
        let r = run("([)]");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 2);
    }

    #[test]
    fn redteam_06_utf8_multibyte() {
        let r = run("héllo {wörld}");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 1);
    }

    #[test]
    fn redteam_07_nul_bytes() {
        let r = run("a\0b{c}");
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 1);
    }

    #[test]
    fn redteam_08_long_flat() {
        let text = "a".repeat(1024 * 1024);
        let r = run(&text);
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 0);
    }

    #[test]
    fn redteam_09_depth_exactly_at_budget() {
        let text = "(".repeat(256);
        let r = run(&text);
        assert!(r.accepted);
        assert_eq!(r.max_depth_observed, 256);
    }

    #[test]
    fn redteam_10_depth_one_over_budget() {
        let text = "(".repeat(257);
        let r = run(&text);
        assert!(!r.accepted);
    }

    #[test]
    fn redteam_11_alternating_deep() {
        let text = "{[".repeat(200);
        let r = run(&text);
        assert!(!r.accepted);
        assert!(r.reason.unwrap().contains("depth budget"));
    }
}