//! WO-178 ChronologicalTemporalQa — REBUILD (Phase C).
//!
//! The stub passed the batch through. The rebuild runs real
//! temporal QA over timestamped records with strict parsing
//! (chrono, no keyword matching): RFC3339 with offsets, date-only
//! values (midnight UTC, flagged), `%Y-%m-%d %H:%M:%S` UTC, and
//! unix seconds (integer or numeric string). Checks per record:
//! parse validity, future-datedness against a reference `now`,
//! date-only flagging, estimated dates without an uncertainty
//! bound, late arrival (ingested far after the event), and the
//! input ordering (adjacent inversions). The Batch quarantines
//! when any record fails to parse.

use crate::common::{as_object, build_manifest, failed, read_op, sha256_json};
use chrono::{DateTime, NaiveDate, NaiveDateTime, TimeZone, Utc};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;

pub const CODON: &str = "tq";
pub const NAME: &str = "chronological-temporal-qa";

pub struct ChronologicalTemporalQa;

impl ChronologicalTemporalQa {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-178: real chronological/temporal QA — strict timestamp parsing, validity, ordering, future/late/estimated checks.",
            &[read_op(
                "qa",
                "Run temporal QA over timestamped records and report with a Batch verdict.",
            )],
            vec![],
        )
    }
}

pub const LATE_THRESHOLD_SECONDS: i64 = 86_400;

/// A parsed timestamp: unix seconds, whether it was date-only, and
/// the UTC offset in minutes (0 for UTC-assumed formats).
#[derive(Debug, Clone)]
pub struct ParsedTs {
    pub unix: i64,
    pub date_only: bool,
    pub offset_minutes: i64,
}

fn parse_timestamp(v: &Value) -> Result<ParsedTs, String> {
    // Integer JSON number: unix seconds.
    if let Some(n) = v.as_i64() {
        return Ok(ParsedTs {
            unix: n,
            date_only: false,
            offset_minutes: 0,
        });
    }
    let s = v
        .as_str()
        .ok_or_else(|| "timestamp must be a string or an integer".to_string())?;
    let s = s.trim();
    if s.is_empty() {
        return Err("timestamp is empty".to_string());
    }
    // Numeric string: unix seconds.
    if let Ok(n) = s.parse::<i64>() {
        return Ok(ParsedTs {
            unix: n,
            date_only: false,
            offset_minutes: 0,
        });
    }
    // RFC3339 (with offset).
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Ok(ParsedTs {
            unix: dt.timestamp(),
            date_only: false,
            offset_minutes: (dt.offset().local_minus_utc() / 60) as i64,
        });
    }
    // Date-only: midnight UTC. (0, 0, 0) is always a valid time, so the
    // None arm is unreachable in practice — but a violated invariant is
    // a typed error (C9), never a panic.
    if let Ok(d) = NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let midnight = d
            .and_hms_opt(0, 0, 0)
            .ok_or_else(|| "midnight is not a valid time".to_string())?;
        let dt: DateTime<Utc> = Utc.from_utc_datetime(&midnight);
        return Ok(ParsedTs {
            unix: dt.timestamp(),
            date_only: true,
            offset_minutes: 0,
        });
    }
    // Naive datetime: assumed UTC.
    if let Ok(dt) = NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S") {
        let dt: DateTime<Utc> = Utc.from_utc_datetime(&dt);
        return Ok(ParsedTs {
            unix: dt.timestamp(),
            date_only: false,
            offset_minutes: 0,
        });
    }
    Err(format!("unparseable timestamp {s:?}"))
}

fn qa(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "tq.qa")?;
    let records = obj.get("records").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("tq.qa: missing or non-array field \"records\"")
    })?;
    let now = crate::common::opt_i64(obj, "now").unwrap_or_else(|| Utc::now().timestamp());

    let mut by_record: Vec<Value> = Vec::new();
    let mut invalid: Vec<Value> = Vec::new();
    let mut future: Vec<String> = Vec::new();
    let mut date_only_count = 0usize;
    let mut estimated_missing: Vec<String> = Vec::new();
    let mut late_arriving: Vec<Value> = Vec::new();
    let mut valid_ts: Vec<(String, i64)> = Vec::new();

    for (i, r) in records.iter().enumerate() {
        let what = format!("tq.qa: records[{i}]");
        let o = r.as_object().ok_or_else(|| failed(format!("{what}: not an object")))?;
        let id = o
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| failed(format!("{what}: missing or non-string field \"id\"")))?
            .to_string();
        let ts_val = o.get("timestamp").ok_or_else(|| {
            failed(format!("{what}: missing field \"timestamp\""))
        })?;
        let estimated = o.get("estimated").and_then(|v| v.as_bool()).unwrap_or(false);
        let uncertainty = o.get("uncertainty_seconds").and_then(|v| v.as_i64());
        let ingested_at = o.get("ingested_at").and_then(|v| v.as_i64());
        match parse_timestamp(ts_val) {
            Ok(parsed) => {
                let is_future = parsed.unix > now;
                if is_future {
                    future.push(id.clone());
                }
                if parsed.date_only {
                    date_only_count += 1;
                }
                if estimated && uncertainty.is_none() {
                    estimated_missing.push(id.clone());
                }
                if let Some(ing) = ingested_at {
                    if ing - parsed.unix > LATE_THRESHOLD_SECONDS {
                        late_arriving.push(serde_json::json!({
                            "id": id,
                            "event_ts": parsed.unix,
                            "ingested_at": ing,
                            "delay_seconds": ing - parsed.unix,
                        }));
                    }
                }
                valid_ts.push((id.clone(), parsed.unix));
                let utc = Utc
                    .timestamp_opt(parsed.unix, 0)
                    .single()
                    .map(|d| d.to_rfc3339());
                by_record.push(serde_json::json!({
                    "id": id,
                    "valid": true,
                    "ts": parsed.unix,
                    "utc": utc,
                    "date_only": parsed.date_only,
                    "offset_minutes": parsed.offset_minutes,
                    "future": is_future,
                    "estimated": estimated,
                    "reason": Value::Null,
                }));
            }
            Err(reason) => {
                invalid.push(serde_json::json!({"id": id, "reason": reason}));
                by_record.push(serde_json::json!({
                    "id": id,
                    "valid": false,
                    "ts": Value::Null,
                    "utc": Value::Null,
                    "date_only": false,
                    "offset_minutes": Value::Null,
                    "future": false,
                    "estimated": estimated,
                    "reason": reason,
                }));
            }
        }
    }
    // Ordering: adjacent inversions among valid records in input order.
    let mut inversions = 0usize;
    let mut first_inversion: Value = Value::Null;
    for w in valid_ts.windows(2) {
        if w[0].1 > w[1].1 {
            inversions += 1;
            if first_inversion.is_null() {
                first_inversion = serde_json::json!({
                    "earlier_record": w[0].0, "earlier_ts": w[0].1,
                    "later_record": w[1].0, "later_ts": w[1].1,
                });
            }
        }
    }
    let report = serde_json::json!({
        "now": now,
        "total": records.len(),
        "valid": valid_ts.len(),
        "invalid": invalid,
        "future": future,
        "date_only_count": date_only_count,
        "estimated_missing_uncertainty": estimated_missing,
        "late_arriving": late_arriving,
        "adjacent_inversions": inversions,
        "first_inversion": first_inversion,
        "by_record": by_record,
    });
    let batch = Batch {
        batch_id: format!("temporal-qa-{}", sha256_json(&serde_json::json!({"records": records, "now": now}))),
        stage: if invalid.is_empty() {
            Stage::Validated
        } else {
            Stage::Quarantined
        },
        manifest_hash: sha256_json(&report),
        receipt_chain_head: "root".to_string(),
    };
    Ok(serde_json::json!({ "batch": batch, "report": report }))
}

impl Organelle for ChronologicalTemporalQa {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        _ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "qa" => qa(&input),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use std::sync::Arc;

    // Fixed reference time: 2026-11-18T00:00:00Z = 1794960000.
    const NOW: i64 = 1_794_960_000;

    fn call(records: Value) -> Value {
        let (host, dir) = test_host("wo178");
        host.register(Arc::new(ChronologicalTemporalQa)).unwrap();
        let out = host
            .call(
                &flow_ctx(),
                CODON,
                "qa",
                serde_json::json!({"records": records, "now": NOW}),
            )
            .expect("qa")
            .output;
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&ChronologicalTemporalQa::manifest());
    }

    #[test]
    fn mixed_records_produce_exact_findings() {
        let out = call(serde_json::json!([
            {"id": "r1", "timestamp": "2026-11-01T10:00:00Z"},
            {"id": "r2", "timestamp": "2026-11-02", "estimated": true},
            {"id": "r3", "timestamp": 1_794_000_000, "ingested_at": 1_794_200_000},
            {"id": "r4", "timestamp": "2026-12-25T00:00:00+02:00"},
            {"id": "r5", "timestamp": "not a date"},
            {"id": "r6", "timestamp": "2026-10-01 12:00:00"},
        ]));
        assert_eq!(out["report"]["total"], 6);
        assert_eq!(out["report"]["valid"], 5);
        assert_eq!(out["report"]["invalid"].as_array().unwrap().len(), 1);
        assert_eq!(out["report"]["invalid"][0]["id"], "r5");
        assert_eq!(out["report"]["date_only_count"], 1);
        assert_eq!(
            out["report"]["estimated_missing_uncertainty"],
            serde_json::json!(["r2"])
        );
        // r3: ingested 200,000s after the event -> late.
        assert_eq!(out["report"]["late_arriving"].as_array().unwrap().len(), 1);
        assert_eq!(out["report"]["late_arriving"][0]["id"], "r3");
        // r4 is in the future with a +02:00 offset.
        assert_eq!(out["report"]["future"], serde_json::json!(["r4"]));
        let r4 = out["report"]["by_record"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == "r4")
            .unwrap();
        assert_eq!(r4["offset_minutes"], 120);
        // r2 date-only parsed as midnight UTC.
        let r2 = out["report"]["by_record"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == "r2")
            .unwrap();
        assert_eq!(r2["utc"], "2026-11-02T00:00:00+00:00");
        assert_eq!(out["batch"]["stage"], "quarantined");
    }

    #[test]
    fn clean_ordered_records_validate() {
        let out = call(serde_json::json!([
            {"id": "a", "timestamp": 100},
            {"id": "b", "timestamp": 200, "estimated": true, "uncertainty_seconds": 60},
            {"id": "c", "timestamp": "2026-01-01T00:00:00Z"},
        ]));
        assert_eq!(out["batch"]["stage"], "validated");
        assert_eq!(out["report"]["adjacent_inversions"], 0);
        assert_eq!(
            out["report"]["estimated_missing_uncertainty"].as_array().unwrap().len(),
            0
        );
    }

    #[test]
    fn inversions_counted() {
        let out = call(serde_json::json!([
            {"id": "a", "timestamp": 300},
            {"id": "b", "timestamp": 100},
            {"id": "c", "timestamp": 200},
        ]));
        // Adjacent inversions: (a,b) only — (b,c) is ordered.
        assert_eq!(out["report"]["adjacent_inversions"], 1);
        assert_eq!(out["report"]["first_inversion"]["earlier_record"], "a");
        assert_eq!(out["report"]["first_inversion"]["later_record"], "b");
    }

    #[test]
    fn numeric_string_timestamps_parse() {
        let out = call(serde_json::json!([
            {"id": "n", "timestamp": "1700000000"},
        ]));
        assert_eq!(out["report"]["valid"], 1);
        assert_eq!(out["report"]["by_record"][0]["ts"], 1_700_000_000);
    }
}
