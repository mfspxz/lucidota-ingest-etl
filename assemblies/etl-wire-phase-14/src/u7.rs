use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{stable_id, Batch, Stage};
use serde::{Deserialize, Serialize};

/// A record with a half-open validity interval [valid_from, valid_to).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalRecord {
    pub record_id: String,
    pub subject: String,
    pub verb: String,
    pub object: String,
    pub valid_from: i64,
    pub valid_to: i64,
    /// Transaction time: when this record was recorded (unix seconds).
    pub recorded_at: i64,
    /// Supersedes the given record id, if any.
    pub supersedes: Option<String>,
}

/// A query against the temporal store at a specific time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalQuery {
    pub query_id: String,
    pub subject: String,
    pub verb: String,
    pub at: i64,
}

/// Result of a temporal query.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalQueryResult {
    pub query_id: String,
    pub at: i64,
    pub matched: Vec<String>,
    pub superseded: Vec<String>,
    pub late_arriving: Vec<String>,
    pub future_scheduled: Vec<String>,
}

/// The full temporal test fixture carried in a Batch payload.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalFixture {
    pub batch: Batch,
    pub records: Vec<TemporalRecord>,
    pub queries: Vec<TemporalQuery>,
}

/// Result of running the temporal test suite.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalTestReport {
    pub batch: Batch,
    pub results: Vec<TemporalQueryResult>,
    pub validity_ok: bool,
    pub supersession_ok: bool,
    pub late_arriving_ok: bool,
    pub future_scheduled_ok: bool,
    pub boundary_ok: bool,
    pub report_id: String,
}

/// HISTORICAL QUERY BOUNDARY RULE: a query time t matches a record iff
/// valid_from <= t < valid_to (strictly inside the half-open interval).
fn interval_contains(rec: &TemporalRecord, t: i64) -> bool {
    rec.valid_from <= t && t < rec.valid_to
}

fn run_query(records: &[TemporalRecord], q: &TemporalQuery) -> TemporalQueryResult {
    let mut matched = Vec::new();
    let mut superseded = Vec::new();
    let mut late_arriving = Vec::new();
    let mut future_scheduled = Vec::new();

    for rec in records {
        if rec.subject != q.subject || rec.verb != q.verb {
            continue;
        }
        if interval_contains(rec, q.at) {
            matched.push(rec.record_id.clone());
            if rec.supersedes.is_some() {
                superseded.push(rec.record_id.clone());
            }
            // Late-arriving: recorded after the query time but still valid at it.
            if rec.recorded_at > q.at {
                late_arriving.push(rec.record_id.clone());
            }
        }
        // Future scheduled: valid_from strictly after the query time.
        if rec.valid_from > q.at {
            future_scheduled.push(rec.record_id.clone());
        }
    }

    matched.sort();
    superseded.sort();
    late_arriving.sort();
    future_scheduled.sort();

    TemporalQueryResult {
        query_id: q.query_id.clone(),
        at: q.at,
        matched,
        superseded,
        late_arriving,
        future_scheduled,
    }
}

fn check_validity(records: &[TemporalRecord]) -> bool {
    records.iter().all(|r| r.valid_from < r.valid_to)
}

fn check_supersession(records: &[TemporalRecord]) -> bool {
    // Every supersedes target must exist and be a different record.
    let ids: std::collections::HashSet<&str> =
        records.iter().map(|r| r.record_id.as_str()).collect();
    records.iter().all(|r| match &r.supersedes {
        None => true,
        Some(target) => target != &r.record_id && ids.contains(target.as_str()),
    })
}

fn check_late_arriving(records: &[TemporalRecord], results: &[TemporalQueryResult]) -> bool {
    // A late-arriving record must have recorded_at > some query time at which it matched.
    for res in results {
        for rid in &res.late_arriving {
            if let Some(rec) = records.iter().find(|r| &r.record_id == rid) {
                if rec.recorded_at <= res.at {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    true
}

fn check_future_scheduled(records: &[TemporalRecord], results: &[TemporalQueryResult]) -> bool {
    for res in results {
        for rid in &res.future_scheduled {
            if let Some(rec) = records.iter().find(|r| &r.record_id == rid) {
                if rec.valid_from <= res.at {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    true
}

fn check_boundary(records: &[TemporalRecord], results: &[TemporalQueryResult]) -> bool {
    // Every matched record must satisfy valid_from <= at < valid_to.
    for res in results {
        for rid in &res.matched {
            if let Some(rec) = records.iter().find(|r| &r.record_id == rid) {
                if !interval_contains(rec, res.at) {
                    return false;
                }
            } else {
                return false;
            }
        }
    }
    true
}

/// TemporalTests: WO-156 (wiring): re-implement the accepted WO-156 TemporalTests as a typed organelle with input %global:Batch and output %global:Batch. Temporal tests: validity intervals, supersession, late-arriving records, future scheduled records; query times strictly inside intervals (HISTORICAL QUERY BOUNDARY RULE). [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TemporalTests;

impl Organelle for TemporalTests {
    fn name(&self) -> &str {
        "temporal-tests"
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
                "expected 1 input, got {}",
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

        let fixture: TemporalFixture = serde_json::from_value(input.data.clone())
            .map_err(|e| OrganelleError::ExecutionFailed(format!("invalid fixture: {e}")))?;

        let results: Vec<TemporalQueryResult> = fixture
            .queries
            .iter()
            .map(|q| run_query(&fixture.records, q))
            .collect();

        let validity_ok = check_validity(&fixture.records);
        let supersession_ok = check_supersession(&fixture.records);
        let late_arriving_ok = check_late_arriving(&fixture.records, &results);
        let future_scheduled_ok = check_future_scheduled(&fixture.records, &results);
        let boundary_ok = check_boundary(&fixture.records, &results);

        let mut report = TemporalTestReport {
            batch: fixture.batch.clone(),
            results,
            validity_ok,
            supersession_ok,
            late_arriving_ok,
            future_scheduled_ok,
            boundary_ok,
            report_id: String::new(),
        };
        report.report_id = stable_id(&report);

        let out_batch = Batch {
            batch_id: fixture.batch.batch_id.clone(),
            stage: Stage::Validated,
            manifest_hash: fixture.batch.manifest_hash.clone(),
            receipt_chain_head: report.report_id.clone(),
        };

        let payload = serde_json::json!({
            "batch": out_batch,
            "report": report,
        });

        let out = TypedValue::new(TypeRef::new(Layer::Global, "Batch"), payload);
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::Stage;
    use serde_json::Value;

    fn batch() -> Batch {
        Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        }
    }

    fn fixture() -> TemporalFixture {
        TemporalFixture {
            batch: batch(),
            records: vec![
                TemporalRecord {
                    record_id: "r1".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    object: "trike".into(),
                    valid_from: 100,
                    valid_to: 200,
                    recorded_at: 100,
                    supersedes: None,
                },
                TemporalRecord {
                    record_id: "r2".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    object: "bike".into(),
                    valid_from: 200,
                    valid_to: 300,
                    recorded_at: 250,
                    supersedes: Some("r1".into()),
                },
                TemporalRecord {
                    record_id: "r3".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    object: "car".into(),
                    valid_from: 500,
                    valid_to: 600,
                    recorded_at: 500,
                    supersedes: None,
                },
            ],
            queries: vec![
                TemporalQuery {
                    query_id: "q1".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    at: 150,
                },
                TemporalQuery {
                    query_id: "q2".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    at: 200,
                },
                TemporalQuery {
                    query_id: "q3".into(),
                    subject: "zack".into(),
                    verb: "owns".into(),
                    at: 400,
                },
            ],
        }
    }

    fn run(f: &TemporalFixture) -> TemporalTestReport {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            serde_json::to_value(f).unwrap(),
        );
        let out = TemporalTests.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let v: Value = out[0].data.clone();
        serde_json::from_value(v["report"].clone()).unwrap()
    }

    #[test]
    fn membrane_smoke() {
        let o = TemporalTests;
        assert_eq!(o.name(), "temporal-tests");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn boundary_rule_strict_inside() {
        let f = fixture();
        let report = run(&f);
        // q1 at 150 -> r1 only.
        assert_eq!(report.results[0].matched, vec!["r1".to_string()]);
        // q2 at 200 -> r2 only (r1 ends at 200, half-open).
        assert_eq!(report.results[1].matched, vec!["r2".to_string()]);
        // q3 at 400 -> nothing.
        assert!(report.results[2].matched.is_empty());
        assert!(report.boundary_ok);
    }

    #[test]
    fn supersession_detected() {
        let f = fixture();
        let report = run(&f);
        assert!(report.supersession_ok);
        assert_eq!(report.results[1].superseded, vec!["r2".to_string()]);
    }

    #[test]
    fn late_arriving_detected() {
        let f = fixture();
        let report = run(&f);
        // r2 recorded at 250 but matched at query time 200 -> late arriving.
        assert_eq!(report.results[1].late_arriving, vec!["r2".to_string()]);
        assert!(report.late_arriving_ok);
    }

    #[test]
    fn future_scheduled_detected() {
        let f = fixture();
        let report = run(&f);
        // q1 at 150: r2 (valid_from 200) and r3 (valid_from 500) are future.
        assert_eq!(
            report.results[0].future_scheduled,
            vec!["r2".to_string(), "r3".to_string()]
        );
        assert!(report.future_scheduled_ok);
    }

    #[test]
    fn validity_ok() {
        let f = fixture();
        let report = run(&f);
        assert!(report.validity_ok);
    }

    #[test]
    fn invalid_interval_rejected() {
        let mut f = fixture();
        f.records[0].valid_to = f.records[0].valid_from;
        let report = run(&f);
        assert!(!report.validity_ok);
    }

    #[test]
    fn bad_supersession_rejected() {
        let mut f = fixture();
        f.records[1].supersedes = Some("missing".into());
        let report = run(&f);
        assert!(!report.supersession_ok);
    }

    #[test]
    fn wrong_input_type_rejected() {
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            serde_json::json!({}),
        );
        let err = TemporalTests.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn deterministic_report_id() {
        let f = fixture();
        let r1 = run(&f);
        let r2 = run(&f);
        assert_eq!(r1.report_id, r2.report_id);
        assert_eq!(r1.report_id.len(), 64);
    }
}