//! WO-093 TripleProvenance — REBUILD (Phase C).
//!
//! The stub's metadata parser was a no-op. The rebuild parses real
//! provenance metadata into evidence anchors and checks completeness:
//! every anchor needs a non-empty source id, a non-empty chunk id, and
//! a valid half-open span (start < end); a Proven triple with zero
//! anchors is incomplete (reported, never silently repaired — the
//! triple's state is never rewritten by this organelle).
//!
//! Metadata formats accepted:
//! * JSON object: `{"anchors": [{source_id, chunk_id, span: [s, e]}]}`,
//!   or a single anchor object with those three fields;
//! * JSON array of anchor objects;
//! * text: `source_id=s1;chunk_id=c1;span=0-12 | source_id=s2;...`
//!   (groups separated by `|`, pairs by `;`, span as `start-end`).
//! Anything else fails closed with the exact problem named.

use crate::common::{as_object, build_manifest, failed, read_op};
use organelle_contracts::{EvidenceAnchor, State, Triple};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;

pub const CODON: &str = "tp";
pub const NAME: &str = "triple-provenance";

pub struct TripleProvenance;

impl TripleProvenance {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-093: parse provenance metadata into evidence anchors and check triple provenance completeness.",
            &[read_op(
                "complete",
                "Parse metadata into anchors, attach them to the triple, and report completeness.",
            )],
            vec![],
        )
    }
}

fn parse_anchor_object(v: &Value, what: &str) -> Result<EvidenceAnchor, OrganelleError> {
    let obj = v.as_object().ok_or_else(|| failed(format!("{what}: anchor is not an object")))?;
    let source_id = obj
        .get("source_id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| failed(format!("{what}: anchor missing string source_id")))?;
    let chunk_id = obj
        .get("chunk_id")
        .and_then(|x| x.as_str())
        .ok_or_else(|| failed(format!("{what}: anchor missing string chunk_id")))?;
    let span = obj.get("span").ok_or_else(|| failed(format!("{what}: anchor missing span")))?;
    let (start, end) = match span {
        Value::Array(a) if a.len() == 2 => {
            let s = a[0].as_u64().ok_or_else(|| failed(format!("{what}: span start is not a non-negative integer")))?;
            let e = a[1].as_u64().ok_or_else(|| failed(format!("{what}: span end is not a non-negative integer")))?;
            (s as usize, e as usize)
        }
        Value::String(s) => parse_span_str(s, what)?,
        _ => return Err(failed(format!("{what}: span must be [start, end] or \"start-end\""))),
    };
    validate_anchor(source_id, chunk_id, start, end, what)?;
    Ok(EvidenceAnchor {
        source_id: source_id.to_string(),
        chunk_id: chunk_id.to_string(),
        span: (start, end),
    })
}

fn parse_span_str(s: &str, what: &str) -> Result<(usize, usize), OrganelleError> {
    let (a, b) = s
        .split_once('-')
        .ok_or_else(|| failed(format!("{what}: span {s:?} is not \"start-end\"")))?;
    let start: usize = a
        .trim()
        .parse()
        .map_err(|_| failed(format!("{what}: span start {a:?} is not a non-negative integer")))?;
    let end: usize = b
        .trim()
        .parse()
        .map_err(|_| failed(format!("{what}: span end {b:?} is not a non-negative integer")))?;
    Ok((start, end))
}

fn validate_anchor(
    source_id: &str,
    chunk_id: &str,
    start: usize,
    end: usize,
    what: &str,
) -> Result<(), OrganelleError> {
    if source_id.is_empty() {
        return Err(failed(format!("{what}: source_id must not be empty")));
    }
    if chunk_id.is_empty() {
        return Err(failed(format!("{what}: chunk_id must not be empty")));
    }
    if start >= end {
        return Err(failed(format!(
            "{what}: span [{start}, {end}) is empty or inverted (need start < end)"
        )));
    }
    Ok(())
}

/// Parse the text metadata format: groups separated by `|`, pairs by
/// `;`, each group needing source_id, chunk_id, span. Unknown keys
/// fail closed; duplicate keys in a group fail closed.
fn parse_text_metadata(text: &str) -> Result<Vec<EvidenceAnchor>, OrganelleError> {
    let mut anchors = Vec::new();
    if text.trim().is_empty() {
        return Ok(anchors);
    }
    for (gi, group) in text.split('|').enumerate() {
        let what = format!("tp.complete: metadata group {}", gi + 1);
        let group = group.trim();
        if group.is_empty() {
            return Err(failed(format!("{what}: empty group")));
        }
        let mut source_id: Option<String> = None;
        let mut chunk_id: Option<String> = None;
        let mut span: Option<(usize, usize)> = None;
        for pair in group.split(';') {
            let pair = pair.trim();
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair
                .split_once('=')
                .ok_or_else(|| failed(format!("{what}: pair {pair:?} has no '='")))?;
            let (k, v) = (k.trim(), v.trim());
            match k {
                "source_id" => {
                    if source_id.is_some() {
                        return Err(failed(format!("{what}: duplicate source_id")));
                    }
                    source_id = Some(v.to_string());
                }
                "chunk_id" => {
                    if chunk_id.is_some() {
                        return Err(failed(format!("{what}: duplicate chunk_id")));
                    }
                    chunk_id = Some(v.to_string());
                }
                "span" => {
                    if span.is_some() {
                        return Err(failed(format!("{what}: duplicate span")));
                    }
                    span = Some(parse_span_str(v, &what)?);
                }
                other => {
                    return Err(failed(format!("{what}: unknown key {other:?}")));
                }
            }
        }
        let source_id = source_id.ok_or_else(|| failed(format!("{what}: missing source_id")))?;
        let chunk_id = chunk_id.ok_or_else(|| failed(format!("{what}: missing chunk_id")))?;
        let (start, end) = span.ok_or_else(|| failed(format!("{what}: missing span")))?;
        validate_anchor(&source_id, &chunk_id, start, end, &what)?;
        anchors.push(EvidenceAnchor {
            source_id,
            chunk_id,
            span: (start, end),
        });
    }
    Ok(anchors)
}

/// Parse metadata in any accepted form.
pub fn parse_metadata(v: &Value) -> Result<Vec<EvidenceAnchor>, OrganelleError> {
    match v {
        Value::Null => Ok(vec![]),
        Value::String(s) => parse_text_metadata(s),
        Value::Array(items) => {
            let mut out = Vec::new();
            for (i, item) in items.iter().enumerate() {
                out.push(parse_anchor_object(item, &format!("tp.complete: anchors[{i}]"))?);
            }
            Ok(out)
        }
        Value::Object(obj) => {
            if let Some(anchors) = obj.get("anchors") {
                let items = anchors.as_array().ok_or_else(|| {
                    failed("tp.complete: \"anchors\" must be an array")
                })?;
                let mut out = Vec::new();
                for (i, item) in items.iter().enumerate() {
                    out.push(parse_anchor_object(item, &format!("tp.complete: anchors[{i}]"))?);
                }
                Ok(out)
            } else {
                Ok(vec![parse_anchor_object(v, "tp.complete: metadata")?])
            }
        }
        _ => Err(failed(
            "tp.complete: metadata must be a string, an object, or an array of anchor objects",
        )),
    }
}

fn complete(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "tp.complete")?;
    let triple_val = obj
        .get("triple")
        .ok_or_else(|| failed("tp.complete: missing field \"triple\""))?;
    let mut triple: Triple = serde_json::from_value(triple_val.clone())
        .map_err(|e| failed(format!("tp.complete: \"triple\" is not a Triple: {e}")))?;
    let new_anchors = match obj.get("metadata") {
        Some(m) => parse_metadata(m)?,
        None => vec![],
    };
    let mut added = 0usize;
    for a in new_anchors {
        if !triple.provenance.contains(&a) {
            triple.provenance.push(a);
            added += 1;
        }
    }
    // Completeness: every anchor valid (guaranteed by construction for
    // parsed anchors; re-check the pre-existing ones) and Proven
    // triples carry at least one anchor.
    let mut reasons: Vec<String> = Vec::new();
    for (i, a) in triple.provenance.iter().enumerate() {
        if a.source_id.is_empty() {
            reasons.push(format!("provenance[{i}]: empty source_id"));
        }
        if a.chunk_id.is_empty() {
            reasons.push(format!("provenance[{i}]: empty chunk_id"));
        }
        if a.span.0 >= a.span.1 {
            reasons.push(format!(
                "provenance[{}]: span [{}, {}) is empty or inverted",
                i, a.span.0, a.span.1
            ));
        }
    }
    if triple.state == State::Proven && triple.provenance.is_empty() {
        reasons.push("proven triple carries no provenance anchors".to_string());
    }
    let complete = reasons.is_empty();
    Ok(serde_json::json!({
        "triple": triple,
        "complete": complete,
        "anchors_added": added,
        "anchor_count": triple.provenance.len(),
        "reasons": reasons,
    }))
}

impl Organelle for TripleProvenance {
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
            "complete" => complete(&input),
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

    fn triple(state: State, provenance: Vec<EvidenceAnchor>) -> Value {
        serde_json::to_value(Triple {
            subject: "Zack".into(),
            verb: "owns".into(),
            object: "trike".into(),
            state,
            valid_from: 0,
            valid_to: 100,
            provenance,
        })
        .unwrap()
    }

    fn call(triple: Value, metadata: Value) -> Result<Value, organelle_host::CallError> {
        let (host, dir) = test_host("wo093");
        host.register(Arc::new(TripleProvenance)).unwrap();
        let r = host.call(
            &flow_ctx(),
            CODON,
            "complete",
            serde_json::json!({"triple": triple, "metadata": metadata}),
        );
        let out = r.map(|ok| ok.output);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&TripleProvenance::manifest());
    }

    #[test]
    fn text_metadata_parses_two_anchors() {
        let out = call(
            triple(State::Proven, vec![]),
            Value::String("source_id=s1;chunk_id=c1;span=0-12 | source_id=s2;chunk_id=c2;span=5-9".into()),
        )
        .unwrap();
        assert_eq!(out["complete"], true);
        assert_eq!(out["anchors_added"], 2);
        assert_eq!(out["triple"]["provenance"][1]["chunk_id"], "c2");
    }

    #[test]
    fn json_metadata_parses_and_dedups() {
        let existing = vec![EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "c1".into(),
            span: (0, 12),
        }];
        let out = call(
            triple(State::Claimed, existing),
            serde_json::json!({"anchors": [
                {"source_id": "s1", "chunk_id": "c1", "span": [0, 12]},
                {"source_id": "s1", "chunk_id": "c1", "span": "20-30"},
            ]}),
        )
        .unwrap();
        assert_eq!(out["anchors_added"], 1);
        assert_eq!(out["anchor_count"], 2);
        assert_eq!(out["complete"], true);
    }

    #[test]
    fn proven_without_anchors_is_incomplete() {
        let out = call(triple(State::Proven, vec![]), Value::Null).unwrap();
        assert_eq!(out["complete"], false);
        assert!(out["reasons"][0]
            .as_str()
            .unwrap()
            .contains("no provenance anchors"));
    }

    #[test]
    fn malformed_metadata_fails_closed() {
        // Unknown key.
        assert!(call(
            triple(State::Claimed, vec![]),
            Value::String("source_id=s1;chunk_id=c1;span=0-5;nope=1".into()),
        )
        .is_err());
        // Inverted span.
        assert!(call(
            triple(State::Claimed, vec![]),
            Value::String("source_id=s1;chunk_id=c1;span=9-9".into()),
        )
        .is_err());
        // Missing chunk_id.
        assert!(call(
            triple(State::Claimed, vec![]),
            Value::String("source_id=s1;span=0-5".into()),
        )
        .is_err());
        // Bad span shape.
        assert!(call(
            triple(State::Claimed, vec![]),
            serde_json::json!([{"source_id": "s1", "chunk_id": "c1", "span": [3]}]),
        )
        .is_err());
    }

    #[test]
    fn preexisting_bad_anchor_is_reported() {
        let bad = vec![EvidenceAnchor {
            source_id: "".into(),
            chunk_id: "c1".into(),
            span: (5, 5),
        }];
        let out = call(triple(State::Claimed, bad), Value::Null).unwrap();
        assert_eq!(out["complete"], false);
        assert_eq!(out["reasons"].as_array().unwrap().len(), 2);
    }
}
