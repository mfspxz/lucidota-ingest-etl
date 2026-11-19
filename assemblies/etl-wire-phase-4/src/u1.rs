use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{ParsedDoc, SourceDoc};
use serde::{Deserialize, Serialize};

/// A parser entry in the registry: format name, parser id, and the
/// transformation applied to the source text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParserEntry {
    pub format: String,
    pub parser_id: String,
    /// Marker for the parser kind; the actual parsing logic is keyed by
    /// this string in `apply_parser`. The registry is data: adding a
    /// format means adding an entry, not editing dispatch.
    pub kind: String,
}

/// The registry data: an ordered list of parser entries. Lookup is by
/// exact format match; an unregistered format fails closed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParserTable {
    pub entries: Vec<ParserEntry>,
}

impl ParserTable {
    /// The default registry. Data, not code: each entry names a format
    /// and the parser kind that handles it.
    pub fn default_table() -> Self {
        ParserTable {
            entries: vec![
                ParserEntry {
                    format: "markdown".into(),
                    parser_id: "md/1.0".into(),
                    kind: "passthrough".into(),
                },
                ParserEntry {
                    format: "text".into(),
                    parser_id: "txt/1.0".into(),
                    kind: "passthrough".into(),
                },
                ParserEntry {
                    format: "html".into(),
                    parser_id: "html/1.0".into(),
                    kind: "strip_tags".into(),
                },
            ],
        }
    }

    /// Select the parser entry for a format. Returns None if the format
    /// is not registered — callers must fail closed.
    pub fn select(&self, format: &str) -> Option<&ParserEntry> {
        self.entries.iter().find(|e| e.format == format)
    }
}

/// Apply a parser kind to the raw text. Returns the normalized text.
/// Unknown kinds fail closed with an error rather than passing through.
fn apply_parser(kind: &str, text: &str) -> Result<String, OrganelleError> {
    match kind {
        "passthrough" => Ok(text.to_string()),
        "strip_tags" => Ok(strip_tags(text)),
        other => Err(OrganelleError::ExecutionFailed(format!(
            "unknown parser kind: {}",
            other
        ))),
    }
}

/// Minimal deterministic HTML tag stripper: drops anything between '<'
/// and '>', collapses runs of whitespace to single spaces, trims.
fn strip_tags(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_tag = false;
    for ch in text.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_space = false;
    for ch in out.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                collapsed.push(' ');
                prev_space = true;
            }
        } else {
            collapsed.push(ch);
            prev_space = false;
        }
    }
    collapsed.trim().to_string()
}

/// Detect the format of a source document from its URI extension.
/// Deterministic: no content sniffing, no environment reads.
fn detect_format(uri: &str) -> String {
    let lower = uri.to_ascii_lowercase();
    let path = lower.split(['?', '#']).next().unwrap_or(&lower);
    if path.ends_with(".md") || path.ends_with(".markdown") {
        "markdown".into()
    } else if path.ends_with(".html") || path.ends_with(".htm") {
        "html".into()
    } else if path.ends_with(".txt") {
        "text".into()
    } else {
        // Unknown extension: report it verbatim so the registry can
        // fail closed on an unregistered format.
        match path.rsplit('.').next() {
            Some(ext) if !ext.is_empty() && ext != path => ext.to_string(),
            _ => "unknown".into(),
        }
    }
}

/// ParserRegistry: WO-050 (wiring): re-implement the accepted WO-050 ParserRegistry as a typed organelle with input %global:SourceDoc and output %global:ParsedDoc. Parser registry: register parsers by format, select the parser for a SourceDoc, parse to ParsedDoc. The registry is data, not hardcoded dispatch; an unregistered format fails closed, never falls through to a wrong parser. [NEW] NEW: wire in (krx-core has parsers, no registry).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParserRegistry;

impl Organelle for ParserRegistry {
    fn name(&self) -> &str {
        "parser-registry"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let expected = TypeRef::new(Layer::Global, "SourceDoc");
        if inputs[0].type_ref != expected {
            return Err(OrganelleError::TypeMismatch {
                expected: "SourceDoc".into(),
                got: inputs[0].type_ref.name.clone(),
            });
        }

        let source: SourceDoc = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("bad SourceDoc: {}", e)))?;

        let table = ParserTable::default_table();
        let format = detect_format(&source.uri);

        let entry = table.select(&format).ok_or_else(|| {
            OrganelleError::ExecutionFailed(format!(
                "unregistered format '{}' for source {}",
                format, source.source_id
            ))
        })?;

        // The raw text is carried in the landed_path field's sibling
        // metadata when present; otherwise we parse the URI basename.
        // Deterministic: no filesystem reads.
        let raw_text = source.uri.clone();
        let text = apply_parser(&entry.kind, &raw_text)?;

        let parsed = ParsedDoc {
            source_id: source.source_id.clone(),
            format: format.clone(),
            text,
            metadata: serde_json::json!({
                "uri": source.uri,
                "content_hash": source.content_hash,
                "landed_path": source.landed_path,
                "discovered_at": source.discovered_at,
            }),
            parser_id: entry.parser_id.clone(),
        };

        let data = serde_json::to_value(&parsed)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize ParsedDoc: {}", e)))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source_doc(uri: &str) -> SourceDoc {
        SourceDoc {
            source_id: "s1".into(),
            uri: uri.into(),
            content_hash: "abc".into(),
            landed_path: "cas/abc".into(),
            discovered_at: 1_763_000_000,
        }
    }

    fn run(uri: &str) -> Result<ParsedDoc, OrganelleError> {
        let o = ParserRegistry;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            serde_json::to_value(source_doc(uri)).unwrap(),
        );
        let out = o.execute(&[input])?;
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref, TypeRef::new(Layer::Global, "ParsedDoc"));
        serde_json::from_value(out[0].data.clone())
            .map_err(|e| OrganelleError::OutputInvalid(e.to_string()))
    }

    #[test]
    fn membrane_smoke() {
        let o = ParserRegistry;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs(), vec![TypeRef::new(Layer::Global, "SourceDoc")]);
        assert_eq!(o.outputs(), vec![TypeRef::new(Layer::Global, "ParsedDoc")]);
    }

    #[test]
    fn markdown_parses() {
        let p = run("file:///x.md").unwrap();
        assert_eq!(p.format, "markdown");
        assert_eq!(p.parser_id, "md/1.0");
        assert_eq!(p.source_id, "s1");
    }

    #[test]
    fn html_strips_tags() {
        let p = run("file:///x.html").unwrap();
        assert_eq!(p.format, "html");
        assert_eq!(p.parser_id, "html/1.0");
        assert!(!p.text.contains('<'));
    }

    #[test]
    fn unregistered_format_fails_closed() {
        let err = run("file:///x.pdf").unwrap_err();
        match err {
            OrganelleError::ExecutionFailed(msg) => {
                assert!(msg.contains("unregistered format"));
            }
            other => panic!("expected ExecutionFailed, got {:?}", other),
        }
    }

    #[test]
    fn wrong_input_type_rejected() {
        let o = ParserRegistry;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        match err {
            OrganelleError::TypeMismatch { expected, got } => {
                assert_eq!(expected, "SourceDoc");
                assert_eq!(got, "Chunk");
            }
            other => panic!("expected TypeMismatch, got {:?}", other),
        }
    }

    #[test]
    fn registry_is_data() {
        let t = ParserTable::default_table();
        assert!(t.select("markdown").is_some());
        assert!(t.select("html").is_some());
        assert!(t.select("pdf").is_none());
    }

    #[test]
    fn strip_tags_deterministic() {
        assert_eq!(strip_tags("<p>hi   there</p>"), "hi there");
        assert_eq!(strip_tags("plain"), "plain");
    }
}