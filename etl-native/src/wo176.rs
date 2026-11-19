//! WO-176 TimelineReconciliation — REBUILD (Phase C).
//!
//! The stub took a comma-separated-list string and returned a
//! placeholder triple. The rebuild takes typed timelines (strict
//! JSON: each event needs an id, a unix timestamp, and a
//! subject/verb/object) and reconciles them for real: events are
//! deduplicated by event id across exports (first sighting wins;
//! a conflicting payload for the same id is reported, never
//! silently merged), and events sharing a subject/verb/object
//! merge into one triple whose half-open validity interval spans
//! the group's timestamps. Counts, spans, and duplicates removed
//! are all reported; nothing is invented.

use crate::common::{as_object, build_manifest, failed, read_op};
use organelle_contracts::{State, Triple};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub const CODON: &str = "tr";
pub const NAME: &str = "timeline-reconciliation";

pub struct TimelineReconciliation;

impl TimelineReconciliation {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-176: reconcile timelines across exports — dedupe by event id, merge shared subject/verb/object spans.",
            &[read_op(
                "reconcile",
                "Reconcile typed timelines into merged triples with a full report.",
            )],
            vec![],
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Event {
    event_id: String,
    ts: i64,
    subject: String,
    verb: String,
    object: String,
    timeline: String,
}

fn parse_event(
    v: &Value,
    timeline: &str,
    what: &str,
) -> Result<Event, OrganelleError> {
    let o = v.as_object().ok_or_else(|| failed(format!("{what}: event is not an object")))?;
    let get = |k: &str| -> Result<String, OrganelleError> {
        o.get(k)
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| failed(format!("{what}: missing or non-string field {k:?}")))
    };
    let event_id = get("event_id")?;
    let ts = o.get("ts").and_then(|x| x.as_i64()).ok_or_else(|| {
        failed(format!("{what}: missing or non-integer field \"ts\""))
    })?;
    let subject = get("subject")?;
    let verb = get("verb")?;
    let object = get("object")?;
    if event_id.is_empty() {
        return Err(failed(format!("{what}: event_id must not be empty")));
    }
    if subject.is_empty() || verb.is_empty() || object.is_empty() {
        return Err(failed(format!(
            "{what}: subject/verb/object must not be empty"
        )));
    }
    Ok(Event {
        event_id,
        ts,
        subject,
        verb,
        object,
        timeline: timeline.to_string(),
    })
}

fn reconcile(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "tr.reconcile")?;
    let timelines = obj.get("timelines").and_then(|v| v.as_array()).ok_or_else(|| {
        failed("tr.reconcile: missing or non-array field \"timelines\"")
    })?;
    let mut input_events = 0usize;
    let mut by_id: HashMap<String, Event> = HashMap::new();
    let mut first_seen_order: Vec<String> = Vec::new();
    let mut dupes_removed = 0usize;
    let mut conflicts: Vec<Value> = Vec::new();
    for (ti, t) in timelines.iter().enumerate() {
        let tobj = t.as_object().ok_or_else(|| {
            failed(format!("tr.reconcile: timelines[{ti}] is not an object"))
        })?;
        let name = tobj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let events = tobj.get("events").and_then(|v| v.as_array()).ok_or_else(|| {
            failed(format!("tr.reconcile: timelines[{ti}] missing or non-array field \"events\""))
        })?;
        for (ei, e) in events.iter().enumerate() {
            let what = format!("tr.reconcile: timelines[{ti}].events[{ei}]");
            let event = parse_event(e, &name, &what)?;
            input_events += 1;
            match by_id.get(&event.event_id) {
                None => {
                    first_seen_order.push(event.event_id.clone());
                    by_id.insert(event.event_id.clone(), event);
                }
                Some(existing) => {
                    dupes_removed += 1;
                    if existing.ts != event.ts
                        || existing.subject != event.subject
                        || existing.verb != event.verb
                        || existing.object != event.object
                    {
                        conflicts.push(serde_json::json!({
                            "event_id": event.event_id,
                            "first_timeline": existing.timeline,
                            "first": {"ts": existing.ts, "subject": existing.subject, "verb": existing.verb, "object": existing.object},
                            "later_timeline": event.timeline,
                            "later": {"ts": event.ts, "subject": event.subject, "verb": event.verb, "object": event.object},
                        }));
                    }
                }
            }
        }
    }
    // Merge by (subject, verb, object): validity spans the group's
    // timestamps, half-open [min_ts, max_ts + 1).
    let mut groups: BTreeMap<(String, String, String), Vec<&Event>> = BTreeMap::new();
    for id in &first_seen_order {
        let e = &by_id[id];
        groups
            .entry((e.subject.clone(), e.verb.clone(), e.object.clone()))
            .or_default()
            .push(e);
    }
    let mut triples: Vec<Triple> = Vec::new();
    let mut group_reports: Vec<Value> = Vec::new();
    let mut span_min: Option<i64> = None;
    let mut span_max: Option<i64> = None;
    for ((s, v, o), events) in &groups {
        // Groups are built by pushing at least one event each, so the
        // None arms are unreachable in practice — but a violated
        // invariant is a typed error (C9), never a panic.
        let min_ts = events
            .iter()
            .map(|e| e.ts)
            .min()
            .ok_or_else(|| failed("tl.reconcile: empty event group"))?;
        let max_ts = events
            .iter()
            .map(|e| e.ts)
            .max()
            .ok_or_else(|| failed("tl.reconcile: empty event group"))?;
        span_min = Some(span_min.map_or(min_ts, |m: i64| m.min(min_ts)));
        span_max = Some(span_max.map_or(max_ts, |m: i64| m.max(max_ts)));
        triples.push(Triple {
            subject: s.clone(),
            verb: v.clone(),
            object: o.clone(),
            state: State::Claimed,
            valid_from: min_ts,
            valid_to: max_ts + 1,
            provenance: vec![],
        });
        group_reports.push(serde_json::json!({
            "subject": s, "verb": v, "object": o,
            "event_count": events.len(),
            "valid_from": min_ts,
            "valid_to": max_ts + 1,
        }));
    }
    let report = serde_json::json!({
        "input_events": input_events,
        "unique_events": by_id.len(),
        "dupes_removed": dupes_removed,
        "conflicts": conflicts,
        "merged_triples": triples.len(),
        "groups": group_reports,
        "span": match (span_min, span_max) {
            (Some(a), Some(b)) => serde_json::json!([a, b]),
            _ => Value::Null,
        },
    });
    Ok(serde_json::json!({ "triples": triples, "report": report }))
}

impl Organelle for TimelineReconciliation {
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
            "reconcile" => reconcile(&input),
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

    fn ev(id: &str, ts: i64, s: &str, v: &str, o: &str) -> Value {
        serde_json::json!({"event_id": id, "ts": ts, "subject": s, "verb": v, "object": o})
    }

    fn call(timelines: Value) -> Result<Value, organelle_host::CallError> {
        let (host, dir) = test_host("wo176");
        host.register(Arc::new(TimelineReconciliation)).unwrap();
        let r = host.call(&flow_ctx(), CODON, "reconcile", serde_json::json!({"timelines": timelines}));
        let out = r.map(|ok| ok.output);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&TimelineReconciliation::manifest());
    }

    #[test]
    fn overlapping_exports_dedupe_and_merge_spans() {
        let out = call(serde_json::json!([
            {"name": "export-a", "events": [
                ev("e1", 100, "Zack", "owns", "trike"),
                ev("e2", 200, "Zack", "owns", "trike"),
            ]},
            {"name": "export-b", "events": [
                ev("e1", 100, "Zack", "owns", "trike"),
                ev("e3", 300, "Zack", "owns", "trike"),
                ev("e4", 50, "Alice", "visits", "park"),
            ]},
        ]))
        .unwrap();
        assert_eq!(out["report"]["input_events"], 5);
        assert_eq!(out["report"]["unique_events"], 4);
        assert_eq!(out["report"]["dupes_removed"], 1);
        assert_eq!(out["report"]["merged_triples"], 2);
        assert_eq!(out["report"]["span"], serde_json::json!([50, 300]));
        let trike = out["triples"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["object"] == "trike")
            .unwrap();
        assert_eq!(trike["valid_from"], 100);
        assert_eq!(trike["valid_to"], 301);
        assert_eq!(trike["state"], "claimed");
    }

    #[test]
    fn conflicting_payload_for_same_id_is_reported() {
        let out = call(serde_json::json!([
            {"name": "a", "events": [ev("e1", 100, "Zack", "owns", "trike")]},
            {"name": "b", "events": [ev("e1", 999, "Zack", "owns", "trike")]},
        ]))
        .unwrap();
        assert_eq!(out["report"]["dupes_removed"], 1);
        assert_eq!(out["report"]["conflicts"].as_array().unwrap().len(), 1);
        // First sighting wins: the merged triple keeps ts 100.
        assert_eq!(out["triples"][0]["valid_from"], 100);
    }

    #[test]
    fn malformed_events_fail_closed() {
        // Missing ts.
        assert!(call(serde_json::json!([
            {"name": "a", "events": [{"event_id": "e1", "subject": "s", "verb": "v", "object": "o"}]},
        ]))
        .is_err());
        // Empty event id.
        assert!(call(serde_json::json!([
            {"name": "a", "events": [ev("", 1, "s", "v", "o")]},
        ]))
        .is_err());
        // The old comma-separated-list stub input is not accepted.
        let (host, dir) = test_host("wo176stub");
        host.register(Arc::new(TimelineReconciliation)).unwrap();
        let err = host.call(&flow_ctx(), CODON, "reconcile", serde_json::json!({"timelines": "e1,e2,e3"}));
        assert!(err.is_err());
        cleanup(&dir);
    }

    #[test]
    fn empty_timelines_reconcile_to_nothing() {
        let out = call(serde_json::json!([])).unwrap();
        assert_eq!(out["report"]["input_events"], 0);
        assert_eq!(out["report"]["merged_triples"], 0);
        assert!(out["report"]["span"].is_null());
    }
}
