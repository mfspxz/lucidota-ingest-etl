use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

/// Input contract for completeness reconciliation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationInput {
    pub discovered: u64,
    pub indexed: u64,
    pub pending: u64,
    pub blocked: u64,
    pub skipped: u64,
    pub quarantined: u64,
    pub failed: u64,
    #[serde(default)]
    pub missing_records: Vec<String>,
}

/// Output contract for completeness reconciliation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub discovered: u64,
    pub accounted: u64,
    pub gap: i64,
    pub reconciled: bool,
    pub missing_records: Vec<String>,
    pub summary: String,
}

/// CompletenessReconciliation: WO-136 (wiring): re-implement the accepted WO-136 CompletenessReconciliation as a typed organelle with input %global:Text and output %global:Text. Completeness reconciliation: every count reconciles (discovered = indexed + pending + blocked + skipped + quarantined + failed); any gap names the missing records. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletenessReconciliation;

impl Organelle for CompletenessReconciliation {
    fn name(&self) -> &str {
        "completeness-reconciliation"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let raw = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let parsed: ReconciliationInput = serde_json::from_str(raw)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid input json: {e}")))?;

        let accounted = parsed
            .indexed
            .checked_add(parsed.pending)
            .and_then(|v| v.checked_add(parsed.blocked))
            .and_then(|v| v.checked_add(parsed.skipped))
            .and_then(|v| v.checked_add(parsed.quarantined))
            .and_then(|v| v.checked_add(parsed.failed))
            .ok_or_else(|| OrganelleError::ExecutionFailed("count overflow".into()))?;

        let gap = parsed.discovered as i64 - accounted as i64;
        let reconciled = gap == 0;

        let mut missing_records = parsed.missing_records.clone();
        missing_records.sort();
        missing_records.dedup();

        let summary = if reconciled {
            format!(
                "reconciled: discovered={} accounted={}",
                parsed.discovered, accounted
            )
        } else if gap > 0 {
            let names = if missing_records.is_empty() {
                "unspecified".to_string()
            } else {
                missing_records.join(", ")
            };
            format!(
                "gap of {} unaccounted record(s); missing: {}",
                gap, names
            )
        } else {
            format!(
                "overcount: accounted={} exceeds discovered={} by {}",
                accounted,
                parsed.discovered,
                -gap
            )
        };

        let report = ReconciliationReport {
            discovered: parsed.discovered,
            accounted,
            gap,
            reconciled,
            missing_records,
            summary,
        };

        let out_json = serde_json::to_string(&report)
            .map_err(|e| OrganelleError::OutputInvalid(format!("serialize: {e}")))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(out_json),
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &str) -> ReconciliationReport {
        let o = CompletenessReconciliation;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(input),
        );
        let out = o.execute(&[tv]).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Text");
        let s = out[0].data.as_str().expect("string output");
        serde_json::from_str(s).expect("valid report json")
    }

    #[test]
    fn membrane_smoke() {
        let o = CompletenessReconciliation;
        assert_eq!(o.name(), "completeness-reconciliation");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn reconciles_when_counts_match() {
        let input = r#"{
            "discovered": 10,
            "indexed": 4,
            "pending": 2,
            "blocked": 1,
            "skipped": 1,
            "quarantined": 1,
            "failed": 1
        }"#;
        let r = run(input);
        assert!(r.reconciled);
        assert_eq!(r.gap, 0);
        assert_eq!(r.accounted, 10);
        assert!(r.missing_records.is_empty());
    }

    #[test]
    fn reports_gap_and_names_missing() {
        let input = r#"{
            "discovered": 10,
            "indexed": 4,
            "pending": 2,
            "blocked": 1,
            "skipped": 1,
            "quarantined": 0,
            "failed": 0,
            "missing_records": ["doc-b", "doc-a", "doc-a"]
        }"#;
        let r = run(input);
        assert!(!r.reconciled);
        assert_eq!(r.gap, 2);
        assert_eq!(r.accounted, 8);
        assert_eq!(r.missing_records, vec!["doc-a".to_string(), "doc-b".to_string()]);
        assert!(r.summary.contains("doc-a"));
        assert!(r.summary.contains("doc-b"));
    }

    #[test]
    fn reports_overcount() {
        let input = r#"{
            "discovered": 3,
            "indexed": 2,
            "pending": 2,
            "blocked": 0,
            "skipped": 0,
            "quarantined": 0,
            "failed": 0
        }"#;
        let r = run(input);
        assert!(!r.reconciled);
        assert_eq!(r.gap, -1);
        assert!(r.summary.contains("overcount"));
    }

    #[test]
    fn rejects_bad_input() {
        let o = CompletenessReconciliation;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("not json"),
        );
        assert!(o.execute(&[tv]).is_err());
    }
}