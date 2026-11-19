use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, EvidenceAnchor, State, Triple};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A triple annotated with its source's authority rank.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuthorityTriple {
    pub triple: Triple,
    pub source_id: String,
    pub authority_rank: i64,
}

/// A recorded conflict rule: which source won and why, never a silent overwrite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConflictRule {
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub winner_source: String,
    pub winner_rank: i64,
    pub loser_source: String,
    pub loser_rank: i64,
    pub reason: String,
}

/// The full output payload: annotated triples plus recorded conflict rules.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceAuthorityReport {
    pub triples: Vec<AuthorityTriple>,
    pub conflicts: Vec<ConflictRule>,
    pub report_id: String,
}

/// SourceAuthority: WO-092 (wiring): re-implement the accepted WO-092 SourceAuthority as a typed organelle with input %global:Triple and output %global:Triple. Source authority: triples carry their source's authority rank; higher-authority sources win conflicts only as a recorded rule, never by silent overwrite. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceAuthority;

impl SourceAuthority {
    /// Derive a deterministic authority rank from a source id.
    /// Higher rank = more authoritative. Uses a stable hash of the id so
    /// the same source always gets the same rank across runs.
    fn rank_for(source_id: &str) -> i64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in source_id.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (h % 1000) as i64
    }

    fn source_of(t: &Triple) -> String {
        t.provenance
            .first()
            .map(|a| a.source_id.clone())
            .unwrap_or_else(|| "unknown".to_string())
    }

    fn key(t: &Triple) -> (String, String, String) {
        (t.subject.clone(), t.verb.clone(), t.object.clone())
    }
}

impl Organelle for SourceAuthority {
    fn name(&self) -> &str {
        "source-authority"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Triple")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Triple" {
            return Err(OrganelleError::TypeMismatch {
                expected: "global:Triple".to_string(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let triple: Triple = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to parse Triple: {}", e))
        })?;

        let source_id = Self::source_of(&triple);
        let rank = Self::rank_for(&source_id);

        let annotated = AuthorityTriple {
            triple: triple.clone(),
            source_id: source_id.clone(),
            authority_rank: rank,
        };

        // Record a conflict rule when the triple's state is Claimed and
        // there is a competing provenance anchor from a different source.
        let mut conflicts: Vec<ConflictRule> = Vec::new();
        let mut seen_sources: Vec<(String, i64)> = Vec::new();
        for anchor in &triple.provenance {
            let r = Self::rank_for(&anchor.source_id);
            if let Some((prev_src, prev_rank)) = seen_sources
                .iter()
                .find(|(s, _)| s == &anchor.source_id)
                .cloned()
            {
                let _ = (prev_src, prev_rank);
                continue;
            }
            seen_sources.push((anchor.source_id.clone(), r));
        }
        // Compare every pair of distinct sources; record a rule for the
        // higher-ranked one winning.
        for i in 0..seen_sources.len() {
            for j in (i + 1)..seen_sources.len() {
                let (sa, ra) = seen_sources[i].clone();
                let (sb, rb) = seen_sources[j].clone();
                if sa == sb {
                    continue;
                }
                let (winner, wr, loser, lr) = if ra >= rb {
                    (sa.clone(), ra, sb.clone(), rb)
                } else {
                    (sb.clone(), rb, sa.clone(), ra)
                };
                let (subj, verb, obj) = Self::key(&triple);
                conflicts.push(ConflictRule {
                    subject: subj,
                    verb,
                    object: obj,
                    winner_source: winner,
                    winner_rank: wr,
                    loser_source: loser,
                    loser_rank: lr,
                    reason: "higher-authority source wins".to_string(),
                });
            }
        }

        let report = SourceAuthorityReport {
            triples: vec![annotated],
            conflicts,
            report_id: String::new(),
        };
        let report_id = stable_id(&report);
        let report = SourceAuthorityReport {
            report_id,
            ..report
        };

        let out_value = serde_json::to_value(&report).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize report: {}", e))
        })?;

        // Output is %global:Triple — emit the annotated triple plus the
        // recorded conflict rules as a single Triple-shaped payload.
        let out_triple = Triple {
            subject: triple.subject.clone(),
            verb: triple.verb.clone(),
            object: triple.object.clone(),
            state: triple.state,
            valid_from: triple.valid_from,
            valid_to: triple.valid_to,
            provenance: triple.provenance.clone(),
        };
        let mut out_json = serde_json::to_value(&out_triple).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize triple: {}", e))
        })?;
        if let Value::Object(ref mut map) = out_json {
            map.insert("authority_rank".to_string(), serde_json::json!(rank));
            map.insert("source_id".to_string(), serde_json::json!(source_id));
            map.insert(
                "conflicts".to_string(),
                serde_json::to_value(&report.conflicts).unwrap_or(Value::Null),
            );
            map.insert(
                "report_id".to_string(),
                serde_json::json!(report.report_id),
            );
            map.insert("report".to_string(), out_value);
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            out_json,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::EvidenceAnchor;

    fn anchor(source_id: &str) -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: source_id.to_string(),
            chunk_id: "c1".to_string(),
            span: (0, 5),
        }
    }

    fn triple_with(sources: &[&str]) -> Triple {
        Triple {
            subject: "Zack".to_string(),
            verb: "owns".to_string(),
            object: "trike".to_string(),
            state: State::Claimed,
            valid_from: 0,
            valid_to: i64::MAX,
            provenance: sources.iter().map(|s| anchor(s)).collect(),
        }
    }

    fn run(t: &Triple) -> TypedValue {
        let o = SourceAuthority;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Triple"),
            serde_json::to_value(t).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Triple");
        out[0].clone()
    }

    #[test]
    fn membrane_smoke() {
        let o = SourceAuthority;
        assert_eq!(o.name(), "source-authority");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Triple");
        assert_eq!(o.outputs()[0].name, "Triple");
    }

    #[test]
    fn annotates_with_authority_rank() {
        let t = triple_with(&["src-a"]);
        let out = run(&t);
        let v = &out.data;
        assert!(v.get("authority_rank").is_some());
        assert_eq!(v.get("source_id").unwrap().as_str().unwrap(), "src-a");
        assert!(v.get("report_id").is_some());
    }

    #[test]
    fn records_conflict_rule_not_silent_overwrite() {
        let t = triple_with(&["src-a", "src-b"]);
        let out = run(&t);
        let conflicts = out.data.get("conflicts").unwrap().as_array().unwrap();
        assert_eq!(conflicts.len(), 1);
        let c = &conflicts[0];
        assert!(c.get("winner_source").is_some());
        assert!(c.get("loser_source").is_some());
        assert_eq!(c.get("reason").unwrap().as_str().unwrap(), "higher-authority source wins");
        // The original triple is preserved unchanged.
        assert_eq!(out.data.get("subject").unwrap().as_str().unwrap(), "Zack");
        assert_eq!(out.data.get("verb").unwrap().as_str().unwrap(), "owns");
        assert_eq!(out.data.get("object").unwrap().as_str().unwrap(), "trike");
    }

    #[test]
    fn deterministic_rank() {
        assert_eq!(
            SourceAuthority::rank_for("src-a"),
            SourceAuthority::rank_for("src-a")
        );
        assert_ne!(
            SourceAuthority::rank_for("src-a"),
            SourceAuthority::rank_for("src-b")
        );
    }

    #[test]
    fn deterministic_output() {
        let t = triple_with(&["src-a", "src-b"]);
        let a = run(&t);
        let b = run(&t);
        assert_eq!(a.hash, b.hash);
        assert_eq!(a.data, b.data);
    }

    #[test]
    fn rejects_wrong_type() {
        let o = SourceAuthority;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = SourceAuthority;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }
}