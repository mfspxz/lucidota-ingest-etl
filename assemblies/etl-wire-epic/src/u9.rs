use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One benchmark question with its known source evidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkQuestion {
    pub question_id: String,
    pub question: String,
    /// Expected source evidence anchors (source_id + chunk_id + span).
    pub expected_evidence: Vec<ExpectedEvidence>,
    /// Whether the correct answer is genuinely unknown / unresolved.
    pub unresolved: bool,
    /// Optional expected answer text (None when unresolved).
    pub expected_answer: Option<String>,
}

/// A single expected evidence anchor for a benchmark question.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpectedEvidence {
    pub source_id: String,
    pub chunk_id: String,
    pub span: (usize, usize),
}

/// A candidate answer produced by the system under evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateAnswer {
    pub question_id: String,
    pub answer: Option<String>,
    /// Evidence the system claims to rest on.
    pub cited_evidence: Vec<ExpectedEvidence>,
    /// Whether the system flagged the answer as uncertain.
    pub uncertainty_preserved: bool,
}

/// Per-question scoring result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuestionScore {
    pub question_id: String,
    pub answer_correct: bool,
    pub evidence_correct: bool,
    pub uncertainty_correct: bool,
    pub score: f64,
}

/// Aggregate evaluation report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationReport {
    pub report_id: String,
    pub total_questions: usize,
    pub answer_accuracy: f64,
    pub evidence_accuracy: f64,
    pub uncertainty_accuracy: f64,
    pub overall_score: f64,
    pub per_question: Vec<QuestionScore>,
}

/// The benchmark payload carried inside the Batch manifest hash.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvaluationInput {
    pub questions: Vec<BenchmarkQuestion>,
    pub candidates: Vec<CandidateAnswer>,
}

/// HistoricalReconstructionEvaluation: WO-179 (wiring): re-implement the accepted WO-179 HistoricalReconstructionEvaluation as a typed organelle with input %global:Batch and output %global:Batch. Historical reconstruction evaluation: a benchmark of questions with known source evidence (boot sequence on Feb 19, four successfully uploaded skills, the March 20 OTUS record, CCTC state on May 1, decisions changed between sessions, unresolved claims). Score not only whether the system retrieves an answer, but whether it retrieves the correct source evidence and preserves uncertainty. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistoricalReconstructionEvaluation;

impl HistoricalReconstructionEvaluation {
    fn evaluate(input: &EvaluationInput) -> EvaluationReport {
        let mut per_question = Vec::with_capacity(input.questions.len());
        let mut answer_hits = 0usize;
        let mut evidence_hits = 0usize;
        let mut uncertainty_hits = 0usize;

        for q in &input.questions {
            let candidate = input
                .candidates
                .iter()
                .find(|c| c.question_id == q.question_id);

            let (answer_correct, evidence_correct, uncertainty_correct) = match candidate {
                None => (false, false, false),
                Some(c) => {
                    let answer_correct = if q.unresolved {
                        c.answer.is_none()
                    } else {
                        match (&c.answer, &q.expected_answer) {
                            (Some(a), Some(e)) => a == e,
                            _ => false,
                        }
                    };

                    let evidence_correct = if q.unresolved {
                        c.cited_evidence.is_empty()
                    } else {
                        !q.expected_evidence.is_empty()
                            && q.expected_evidence.iter().all(|exp| {
                                c.cited_evidence.iter().any(|got| {
                                    got.source_id == exp.source_id
                                        && got.chunk_id == exp.chunk_id
                                        && got.span == exp.span
                                })
                            })
                    };

                    let uncertainty_correct = if q.unresolved {
                        c.uncertainty_preserved
                    } else {
                        true
                    };

                    (answer_correct, evidence_correct, uncertainty_correct)
                }
            };

            if answer_correct {
                answer_hits += 1;
            }
            if evidence_correct {
                evidence_hits += 1;
            }
            if uncertainty_correct {
                uncertainty_hits += 1;
            }

            let score = (answer_correct as u8 as f64
                + evidence_correct as u8 as f64
                + uncertainty_correct as u8 as f64)
                / 3.0;

            per_question.push(QuestionScore {
                question_id: q.question_id.clone(),
                answer_correct,
                evidence_correct,
                uncertainty_correct,
                score,
            });
        }

        let total = input.questions.len();
        let denom = if total == 0 { 1.0 } else { total as f64 };
        let answer_accuracy = answer_hits as f64 / denom;
        let evidence_accuracy = evidence_hits as f64 / denom;
        let uncertainty_accuracy = uncertainty_hits as f64 / denom;
        let overall_score = (answer_accuracy + evidence_accuracy + uncertainty_accuracy) / 3.0;

        let report_id = stable_id(&(
            &input.questions,
            &input.candidates,
            total,
            answer_hits,
            evidence_hits,
            uncertainty_hits,
        ));

        EvaluationReport {
            report_id,
            total_questions: total,
            answer_accuracy,
            evidence_accuracy,
            uncertainty_accuracy,
            overall_score,
            per_question,
        }
    }
}

impl Organelle for HistoricalReconstructionEvaluation {
    fn name(&self) -> &str {
        "historical-reconstruction-evaluation"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Batch" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:Batch".into(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let batch: Batch = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize Batch: {e}"))
        })?;

        // The benchmark payload is carried in the batch manifest hash field
        // as a JSON-encoded EvaluationInput. If it is not present, we treat
        // it as an empty benchmark (deterministic, no error).
        let eval_input: EvaluationInput = match serde_json::from_str(&batch.manifest_hash) {
            Ok(v) => v,
            Err(_) => EvaluationInput {
                questions: Vec::new(),
                candidates: Vec::new(),
            },
        };

        let report = Self::evaluate(&eval_input);

        let report_json = serde_json::to_value(&report).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize report: {e}"))
        })?;

        let out_batch = Batch {
            batch_id: batch.batch_id.clone(),
            stage: Stage::Validated,
            manifest_hash: serde_json::to_string(&report_json).map_err(|e| {
                OrganelleError::OutputInvalid(format!("failed to encode report: {e}"))
            })?,
            receipt_chain_head: batch.receipt_chain_head.clone(),
        };

        let out_value = serde_json::to_value(&out_batch).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize Batch: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            out_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_batch(payload: &EvaluationInput) -> TypedValue {
        let manifest = serde_json::to_string(payload).unwrap();
        let b = Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: manifest,
            receipt_chain_head: "rh".into(),
        };
        TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(&b).unwrap(),
        )
    }

    fn ev(source: &str, chunk: &str, span: (usize, usize)) -> ExpectedEvidence {
        ExpectedEvidence {
            source_id: source.into(),
            chunk_id: chunk.into(),
            span,
        }
    }

    #[test]
    fn membrane_smoke() {
        let o = HistoricalReconstructionEvaluation;
        assert_eq!(o.name(), "historical-reconstruction-evaluation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Batch");
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = HistoricalReconstructionEvaluation;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = HistoricalReconstructionEvaluation;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn scores_correct_answer_and_evidence() {
        let payload = EvaluationInput {
            questions: vec![BenchmarkQuestion {
                question_id: "q1".into(),
                question: "What was the boot sequence on Feb 19?".into(),
                expected_evidence: vec![ev("s1", "c1", (0, 10))],
                unresolved: false,
                expected_answer: Some("boot".into()),
            }],
            candidates: vec![CandidateAnswer {
                question_id: "q1".into(),
                answer: Some("boot".into()),
                cited_evidence: vec![ev("s1", "c1", (0, 10))],
                uncertainty_preserved: false,
            }],
        };
        let o = HistoricalReconstructionEvaluation;
        let out = o.execute(&[mk_batch(&payload)]).unwrap();
        assert_eq!(out.len(), 1);
        let batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        assert_eq!(batch.stage, Stage::Validated);
        let report: EvaluationReport = serde_json::from_str(&batch.manifest_hash).unwrap();
        assert_eq!(report.total_questions, 1);
        assert!((report.answer_accuracy - 1.0).abs() < 1e-9);
        assert!((report.evidence_accuracy - 1.0).abs() < 1e-9);
        assert!((report.overall_score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn unresolved_requires_uncertainty() {
        let payload = EvaluationInput {
            questions: vec![BenchmarkQuestion {
                question_id: "q2".into(),
                question: "Unresolved claim?".into(),
                expected_evidence: vec![],
                unresolved: true,
                expected_answer: None,
            }],
            candidates: vec![CandidateAnswer {
                question_id: "q2".into(),
                answer: None,
                cited_evidence: vec![],
                uncertainty_preserved: true,
            }],
        };
        let o = HistoricalReconstructionEvaluation;
        let out = o.execute(&[mk_batch(&payload)]).unwrap();
        let batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        let report: EvaluationReport = serde_json::from_str(&batch.manifest_hash).unwrap();
        assert!((report.uncertainty_accuracy - 1.0).abs() < 1e-9);
        assert!((report.overall_score - 1.0).abs() < 1e-9);
    }

    #[test]
    fn wrong_evidence_lowers_score() {
        let payload = EvaluationInput {
            questions: vec![BenchmarkQuestion {
                question_id: "q3".into(),
                question: "March 20 OTUS record?".into(),
                expected_evidence: vec![ev("s2", "c2", (5, 15))],
                unresolved: false,
                expected_answer: Some("otus".into()),
            }],
            candidates: vec![CandidateAnswer {
                question_id: "q3".into(),
                answer: Some("otus".into()),
                cited_evidence: vec![ev("s9", "c9", (0, 1))],
                uncertainty_preserved: false,
            }],
        };
        let o = HistoricalReconstructionEvaluation;
        let out = o.execute(&[mk_batch(&payload)]).unwrap();
        let batch: Batch = serde_json::from_value(out[0].data.clone()).unwrap();
        let report: EvaluationReport = serde_json::from_str(&batch.manifest_hash).unwrap();
        assert!((report.answer_accuracy - 1.0).abs() < 1e-9);
        assert!((report.evidence_accuracy - 0.0).abs() < 1e-9);
        assert!(report.overall_score < 1.0);
    }

    #[test]
    fn deterministic_report_id() {
        let payload = EvaluationInput {
            questions: vec![],
            candidates: vec![],
        };
        let o = HistoricalReconstructionEvaluation;
        let a = o.execute(&[mk_batch(&payload)]).unwrap();
        let b = o.execute(&[mk_batch(&payload)]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }
}