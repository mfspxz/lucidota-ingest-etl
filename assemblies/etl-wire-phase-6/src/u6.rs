use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Extraction, Triple, State};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// ContradictionDetection: WO-075 (wiring): re-implement the accepted WO-075 ContradictionDetection as a typed organelle with input %global:Extraction and output %global:Extraction. Contradiction detection: conflicting triples about the same subject and verb are flagged and preserved as assertions — contradictions are data, never resolved by deletion. [EXTEND] EXTEND hypertimeline contradictions: model from hypertimeline, detection logic is new.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionDetection;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
struct TripleKey {
    subject: String,
    verb: String,
}

impl Organelle for ContradictionDetection {
    fn name(&self) -> &str { "contradiction-detection" }
    fn layer(&self) -> Layer { Layer::Global }
    fn mutation_class(&self) -> MutationClass { MutationClass::ReadOnly }
    fn inputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Extraction")] }
    fn outputs(&self) -> Vec<TypeRef> { vec![TypeRef::new(Layer::Global, "Extraction")] }

    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.is_empty() {
            return Err(OrganelleError::ExecutionFailed("Missing input Extraction".into()));
        }

        let extraction: Extraction = serde_json::from_value(inputs[0].data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to deserialize Extraction: {}", e)))?;

        let mut triples_map: HashMap<TripleKey, Vec<Triple>> = HashMap::new();
        
        for triple in &extraction.triples {
            let key = TripleKey {
                subject: triple.subject.clone(),
                verb: triple.verb.clone(),
            };
            triples_map.entry(key).or_default().push(triple.clone());
        }

        let mut processed_triples = Vec::new();

        for (_, group) in triples_map {
            if group.len() <= 1 {
                for t in group {
                    processed_triples.push(t);
                }
                continue;
            }

            for i in 0..group.len() {
                let t1 = &group[i];
                let mut is_contradictory = false;

                for j in 0..group.len() {
                    if i == j { continue; }
                    let t2 = &group[j];

                    if t1.object != t2.object {
                        let overlap_start = t1.valid_from.max(t2.valid_from);
                        let overlap_end = t1.valid_to.min(t2.valid_to);
                        
                        if overlap_start < overlap_end {
                            is_contradictory = true;
                            break;
                        }
                    }
                }

                let mut final_triple = t1.clone();
                if is_contradictory {
                    final_triple.state = State::Unknown;
                }
                processed_triples.push(final_triple);
            }
        }

        let mut output_extraction = extraction.clone();
        output_extraction.triples = processed_triples;

        let output_value = serde_json::to_value(&output_extraction)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("Failed to serialize Extraction: {}", e)))?;

        Ok(vec![TypedValue::new(TypeRef::new(Layer::Global, "Extraction"), output_value)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::{Triple, State};

    fn mock_extraction(triples: Vec<Triple>) -> TypedValue {
        let e = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![],
            triples,
            extractor_id: "test".into(),
            evidence: vec![],
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "Extraction"),
            serde_json::to_value(e).unwrap(),
        )
    }

    #[test]
    fn test_contradiction_detection() {
        let o = ContradictionDetection;
        
        let t1 = Triple {
            subject: "S1".into(),
            verb: "is".into(),
            object: "A".into(),
            state: State::Proven,
            valid_from: 0,
            valid_to: 100,
            provenance: vec![],
        };
        let t2 = Triple {
            subject: "S1".into(),
            verb: "is".into(),
            object: "B".into(),
            state: State::Proven,
            valid_from: 50,
            valid_to: 150,
            provenance: vec![],
        };
        let t3 = Triple {
            subject: "S1".into(),
            verb: "is".into(),
            object: "C".into(),
            state: State::Proven,
            valid_from: 200,
            valid_to: 300,
            provenance: vec![],
        };

        let input = vec![mock_extraction(vec![t1, t2, t3])];
        let result = o.execute(&input).unwrap();
        
        let out_ext: Extraction = serde_json::from_value(result[0].data.clone()).unwrap();
        
        let mut unknown_count = 0;
        let mut proven_count = 0;
        for t in out_ext.triples {
            if t.state == State::Unknown { unknown_count += 1; }
            if t.state == State::Proven { proven_count += 1; }
        }
        
        assert_eq!(unknown_count, 2);
        assert_eq!(proven_count, 1);
    }

    #[test]
    fn membrane_smoke() {
        let o = ContradictionDetection;
        let _ = (o.name(), o.layer(), o.mutation_class());
    }
}