use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::Entity;
use serde::{Deserialize, Serialize};

/// A single pairwise similarity score between two entity names.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairScore {
    pub left: String,
    pub right: String,
    pub similarity: f64,
}

/// The full scoring result for one entity against its candidates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringResult {
    pub entity_id: String,
    pub canonical_name: String,
    pub scores: Vec<PairScore>,
}

/// CandidateScoring: WO-082 (wiring): re-implement the accepted WO-082 CandidateScoring as a typed organelle with input %global:Entity and output %global:Entity. Candidate scoring: pairwise similarity scores; fuzzy = 1 - Levenshtein/max(len) on raw strings (D7; Alice Smith/Alicia Smith = 0.8333). [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateScoring;

fn levenshtein(a: &str, b: &str) -> usize {
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let n = a_chars.len();
    let m = b_chars.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr: Vec<usize> = vec![0; m + 1];
    for i in 1..=n {
        curr[0] = i;
        for j in 1..=m {
            let cost = if a_chars[i - 1] == b_chars[j - 1] { 0 } else { 1 };
            let del = prev[j] + 1;
            let ins = curr[j - 1] + 1;
            let sub = prev[j - 1] + cost;
            curr[j] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn fuzzy_similarity(a: &str, b: &str) -> f64 {
    let max_len = a.chars().count().max(b.chars().count());
    if max_len == 0 {
        return 1.0;
    }
    let dist = levenshtein(a, b);
    1.0 - (dist as f64) / (max_len as f64)
}

impl Organelle for CandidateScoring {
    fn name(&self) -> &str {
        "candidate-scoring"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Entity")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Entity")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Entity" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Entity".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let entity: Entity = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Entity: {}", e))
        })?;

        let mut names: Vec<String> = Vec::new();
        names.push(entity.canonical_name.clone());
        for alias in &entity.aliases {
            names.push(alias.clone());
        }

        let mut scores: Vec<PairScore> = Vec::new();
        for i in 0..names.len() {
            for j in (i + 1)..names.len() {
                let sim = fuzzy_similarity(&names[i], &names[j]);
                scores.push(PairScore {
                    left: names[i].clone(),
                    right: names[j].clone(),
                    similarity: sim,
                });
            }
        }

        let result = ScoringResult {
            entity_id: entity.entity_id.clone(),
            canonical_name: entity.canonical_name.clone(),
            scores,
        };

        let out_entity = Entity {
            entity_id: entity.entity_id,
            canonical_name: entity.canonical_name,
            aliases: entity.aliases,
            merged_from: entity.merged_from,
        };

        let mut data = serde_json::to_value(&out_entity).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Entity: {}", e))
        })?;
        if let serde_json::Value::Object(ref mut map) = data {
            map.insert(
                "scoring".to_string(),
                serde_json::to_value(&result).map_err(|e| {
                    OrganelleError::OutputInvalid(format!("failed to serialize scoring: {}", e))
                })?,
            );
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(name: &str, aliases: Vec<&str>) -> Entity {
        Entity {
            entity_id: "ent1".into(),
            canonical_name: name.into(),
            aliases: aliases.into_iter().map(|s| s.to_string()).collect(),
            merged_from: vec![],
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = CandidateScoring;
        assert_eq!(o.name(), "candidate-scoring");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn levenshtein_basic() {
        assert_eq!(levenshtein("", ""), 0);
        assert_eq!(levenshtein("abc", ""), 3);
        assert_eq!(levenshtein("", "abc"), 3);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
    }

    #[test]
    fn fuzzy_alice_alicia() {
        let sim = fuzzy_similarity("Alice Smith", "Alicia Smith");
        assert!((sim - 0.8333333333333334).abs() < 1e-9, "got {}", sim);
    }

    #[test]
    fn fuzzy_identical() {
        assert!((fuzzy_similarity("abc", "abc") - 1.0).abs() < 1e-9);
    }

    #[test]
    fn execute_produces_scores() {
        let o = CandidateScoring;
        let e = entity("Alice Smith", vec!["Alicia Smith"]);
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Entity"),
            serde_json::to_value(&e).unwrap(),
        );
        let out = o.execute(&[tv]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Entity");
        let scoring = &out[0].data["scoring"];
        let scores = scoring["scores"].as_array().unwrap();
        assert_eq!(scores.len(), 1);
        let sim = scores[0]["similarity"].as_f64().unwrap();
        assert!((sim - 0.8333333333333334).abs() < 1e-9);
    }

    #[test]
    fn execute_rejects_wrong_input_count() {
        let o = CandidateScoring;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn execute_rejects_wrong_type() {
        let o = CandidateScoring;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}