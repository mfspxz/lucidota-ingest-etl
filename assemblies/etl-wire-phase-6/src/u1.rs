use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Chunk, EntityMention, EvidenceAnchor, Extraction, State, Triple};
use serde::{Deserialize, Serialize};

/// Extractor identity: name + version, pinned.
const EXTRACTOR_ID: &str = "rules/1.0";

/// The rule verbs, pinned by the WO-070 contract.
const RULE_VERBS: [&str; 4] = ["is", "has", "owns", "uses"];

/// A single rule-verb occurrence found in the chunk text.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct VerbOccurrence {
    verb: String,
    /// Byte offset of the verb start.
    start: usize,
    /// Byte offset of the verb end (exclusive).
    end: usize,
}

/// A capitalized mention found in the chunk text.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Mention {
    text: String,
    start: usize,
    end: usize,
}

/// ExtractionContract: WO-070 (wiring): re-implement the accepted WO-070 ExtractionContract as a typed organelle with input %global:Chunk and output %global:Extraction. Extraction contract: rules-first deterministic extraction (no LLM); every extraction names its extractor + version and anchors every claim to evidence. TRIPLE RULE (pinned): a triple is emitted for every rule-verb occurrence that has a subject mention before it. The object is the first capitalized mention at or after the verb end if one exists; otherwise the object is the next whitespace-delimited token after the verb — a lowercase common noun IS a valid object, and a triple is never dropped for lack of a capitalized object. The rule set includes at least the verbs is, has, owns, uses. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionContract;

impl Organelle for ExtractionContract {
    fn name(&self) -> &str {
        "extraction-contract"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Chunk")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Extraction")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Chunk" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Chunk".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let chunk: Chunk = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Chunk: {e}"))
        })?;

        let extraction = extract(&chunk);

        let value = serde_json::to_value(&extraction).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Extraction: {e}"))
        })?;
        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            value,
        )])
    }
}

/// Deterministic rules-first extraction over a chunk.
fn extract(chunk: &Chunk) -> Extraction {
    let text = &chunk.text;
    let mentions = find_capitalized_mentions(text);
    let verbs = find_rule_verbs(text);

    let mut triples: Vec<Triple> = Vec::new();
    let mut evidence: Vec<EvidenceAnchor> = Vec::new();

    for verb in &verbs {
        // Subject: the last capitalized mention that ends at or before the
        // verb start. If none exists, no triple is emitted for this verb.
        let subject = mentions
            .iter()
            .filter(|m| m.end <= verb.start)
            .last()
            .cloned();
        let subject = match subject {
            Some(s) => s,
            None => continue,
        };

        // Object: the first capitalized mention at or after the verb end.
        let object = mentions
            .iter()
            .find(|m| m.start >= verb.end)
            .cloned();

        let (object_text, object_span) = match object {
            Some(m) => (m.text, (m.start, m.end)),
            None => {
                // Fallback: the next whitespace-delimited token after the
                // verb. A lowercase common noun is a valid object.
                match next_token(text, verb.end) {
                    Some((tok, span)) => (tok, span),
                    None => continue,
                }
            }
        };

        let subject_span = (subject.start, subject.end);
        let verb_span = (verb.start, verb.end);

        let anchor = EvidenceAnchor {
            source_id: chunk.source_id.clone(),
            chunk_id: chunk.chunk_id.clone(),
            span: (subject_span.0, object_span.1),
        };
        evidence.push(anchor.clone());

        triples.push(Triple {
            subject: subject.text,
            verb: verb.verb.clone(),
            object: object_text,
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: vec![
                EvidenceAnchor {
                    source_id: chunk.source_id.clone(),
                    chunk_id: chunk.chunk_id.clone(),
                    span: subject_span,
                },
                EvidenceAnchor {
                    source_id: chunk.source_id.clone(),
                    chunk_id: chunk.chunk_id.clone(),
                    span: verb_span,
                },
                EvidenceAnchor {
                    source_id: chunk.source_id.clone(),
                    chunk_id: chunk.chunk_id.clone(),
                    span: object_span,
                },
            ],
        });
    }

    let entities: Vec<EntityMention> = mentions
        .iter()
        .map(|m| EntityMention {
            text: m.text.clone(),
            span: (m.start, m.end),
            entity_id: None,
        })
        .collect();

    let mut extraction = Extraction {
        extraction_id: String::new(),
        chunk_id: chunk.chunk_id.clone(),
        entities,
        triples,
        extractor_id: EXTRACTOR_ID.to_string(),
        evidence,
    };
    extraction.extraction_id = stable_id(&extraction);
    extraction
}

/// Find all capitalized mentions (a run of alphabetic characters whose
/// first character is uppercase). Deterministic, byte-offset based.
fn find_capitalized_mentions(text: &str) -> Vec<Mention> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() && b.is_ascii_uppercase() {
            // Must be at a word boundary: previous byte is not alphanumeric.
            let at_boundary = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
            if at_boundary {
                let start = i;
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                    j += 1;
                }
                // Only accept if the run is a single word (no internal
                // uppercase mid-word is fine; we take the whole run).
                let word = &text[start..j];
                out.push(Mention {
                    text: word.to_string(),
                    start,
                    end: j,
                });
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Find all rule-verb occurrences as whole words.
fn find_rule_verbs(text: &str) -> Vec<VerbOccurrence> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_alphabetic() {
                j += 1;
            }
            let word = &text[start..j];
            let lower = word.to_ascii_lowercase();
            if RULE_VERBS.contains(&lower.as_str()) {
                out.push(VerbOccurrence {
                    verb: lower,
                    start,
                    end: j,
                });
            }
            i = j;
            continue;
        }
        i += 1;
    }
    out
}

/// Return the next whitespace-delimited token at or after `from`, along
/// with its byte span. Skips leading whitespace.
fn next_token(text: &str, from: usize) -> Option<(String, (usize, usize))> {
    let bytes = text.as_bytes();
    let mut i = from;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    Some((text[start..i].to_string(), (start, i)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(text: &str) -> Chunk {
        Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: text.into(),
            byte_range: (0, text.len()),
            chunk_size: 2000,
        }
    }

    fn run(text: &str) -> Extraction {
        let o = ExtractionContract;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::to_value(chunk(text)).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Extraction");
        serde_json::from_value(out[0].data.clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = ExtractionContract;
        assert_eq!(o.name(), "extraction-contract");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Chunk");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Extraction");
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = ExtractionContract;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            json!({"x": 1}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = ExtractionContract;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn capitalized_object() {
        let e = run("Zack owns Trike.");
        assert_eq!(e.triples.len(), 1);
        let t = &e.triples[0];
        assert_eq!(t.subject, "Zack");
        assert_eq!(t.verb, "owns");
        assert_eq!(t.object, "Trike");
        assert_eq!(t.state, State::Claimed);
        assert_eq!(e.extractor_id, "rules/1.0");
        assert!(!e.evidence.is_empty());
        assert_eq!(e.extraction_id.len(), 64);
    }

    #[test]
    fn lowercase_object_is_valid() {
        let e = run("Zack owns a trike.");
        assert_eq!(e.triples.len(), 1);
        let t = &e.triples[0];
        assert_eq!(t.subject, "Zack");
        assert_eq!(t.verb, "owns");
        assert_eq!(t.object, "a");
    }

    #[test]
    fn all_rule_verbs() {
        let e = run("Zack is tall. Zack has Trike. Zack owns Trike. Zack uses Trike.");
        let verbs: Vec<&str> = e.triples.iter().map(|t| t.verb.as_str()).collect();
        assert!(verbs.contains(&"is"));
        assert!(verbs.contains(&"has"));
        assert!(verbs.contains(&"owns"));
        assert!(verbs.contains(&"uses"));
    }

    #[test]
    fn no_subject_no_triple() {
        let e = run("owns Trike.");
        assert!(e.triples.is_empty());
    }

    #[test]
    fn deterministic() {
        let a = run("Zack owns Trike.");
        let b = run("Zack owns Trike.");
        assert_eq!(a, b);
    }

    #[test]
    fn evidence_anchors_present() {
        let e = run("Zack owns Trike.");
        assert_eq!(e.evidence.len(), 1);
        assert_eq!(e.evidence[0].chunk_id, "c1");
        assert_eq!(e.evidence[0].source_id, "s1");
        assert_eq!(e.triples[0].provenance.len(), 3);
    }
}