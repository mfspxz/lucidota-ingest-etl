//! WO-145 RecoveryObjectives — REBUILD (Phase C).
//!
//! The stub sniffed keywords. The rebuild is a strict parser for
//! RPO/RTO definitions with a defined grammar, line-numbered errors,
//! and exact second conversions. No keyword matching anywhere:
//! a line either parses under the grammar or the whole parse fails
//! naming the line and the reason.
//!
//! Grammar (one objective per line):
//! ```text
//! <component> : rpo=<duration> rto=<duration>
//! ```
//! * `<component>` — `[A-Za-z0-9._-]+`, no spaces.
//! * `<duration>` — a non-negative integer + unit `s|m|h|d`
//!   (seconds, minutes, hours, days). `rpo` and `rto` may appear in
//!   either order; both are required exactly once; duplicates and
//!   unknown keys are errors.
//! * Blank lines and lines starting with `#` are ignored.
//! * A trailing `# comment` after the objectives is allowed.

use crate::common::{as_object, build_manifest, failed, read_op, sha256_json};
use organelle_contracts::{Batch, Stage};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;

pub const CODON: &str = "ro";
pub const NAME: &str = "recovery-objectives";

pub struct RecoveryObjectives;

impl RecoveryObjectives {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-145: strict RPO/RTO recovery-objective parser with exact second conversions.",
            &[read_op(
                "parse",
                "Parse recovery objectives text under the strict grammar.",
            )],
            vec![],
        )
    }
}

fn valid_component(name: &str) -> bool {
    !name.is_empty()
        && name.chars().all(|c| {
            c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-'
        })
}

fn parse_duration(s: &str, line_no: usize) -> Result<i64, OrganelleError> {
    let err = || {
        failed(format!(
            "ro.parse: line {line_no}: duration {s:?} is not <integer><s|m|h|d>"
        ))
    };
    if s.is_empty() {
        return Err(err());
    }
    let (num, unit) = s.split_at(s.len() - 1);
    let mult: i64 = match unit {
        "s" => 1,
        "m" => 60,
        "h" => 3_600,
        "d" => 86_400,
        _ => return Err(err()),
    };
    if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
        return Err(err());
    }
    let n: i64 = num.parse().map_err(|_| {
        failed(format!(
            "ro.parse: line {line_no}: duration value {num:?} overflows i64"
        ))
    })?;
    n.checked_mul(mult).ok_or_else(|| {
        failed(format!(
            "ro.parse: line {line_no}: duration {s:?} overflows i64 seconds"
        ))
    })
}

/// Parse objectives text. Returns the objectives in file order.
pub fn parse_objectives(text: &str) -> Result<Vec<Value>, OrganelleError> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen: Vec<String> = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        // Strip a trailing comment (a `#` preceded by whitespace or at line start).
        let line = match raw_line.find('#') {
            Some(p) if p == 0 || raw_line.as_bytes()[p - 1].is_ascii_whitespace() => {
                raw_line[..p].trim()
            }
            _ => raw_line.trim(),
        };
        if line.is_empty() {
            continue;
        }
        let (component, rest) = line.split_once(':').ok_or_else(|| {
            failed(format!(
                "ro.parse: line {line_no}: expected '<component>: rpo=<dur> rto=<dur>', found no ':'"
            ))
        })?;
        let component = component.trim();
        if !valid_component(component) {
            return Err(failed(format!(
                "ro.parse: line {line_no}: component {component:?} is not [A-Za-z0-9._-]+"
            )));
        }
        if seen.iter().any(|s| s == component) {
            return Err(failed(format!(
                "ro.parse: line {line_no}: duplicate component {component:?}"
            )));
        }
        seen.push(component.to_string());
        let mut rpo: Option<(String, i64)> = None;
        let mut rto: Option<(String, i64)> = None;
        for token in rest.split_whitespace() {
            let (k, v) = token.split_once('=').ok_or_else(|| {
                failed(format!(
                    "ro.parse: line {line_no}: token {token:?} is not key=value"
                ))
            })?;
            match k {
                "rpo" => {
                    if rpo.is_some() {
                        return Err(failed(format!(
                            "ro.parse: line {line_no}: duplicate rpo"
                        )));
                    }
                    rpo = Some((v.to_string(), parse_duration(v, line_no)?));
                }
                "rto" => {
                    if rto.is_some() {
                        return Err(failed(format!(
                            "ro.parse: line {line_no}: duplicate rto"
                        )));
                    }
                    rto = Some((v.to_string(), parse_duration(v, line_no)?));
                }
                other => {
                    return Err(failed(format!(
                        "ro.parse: line {line_no}: unknown key {other:?} (want rpo/rto)"
                    )));
                }
            }
        }
        let (rpo_raw, rpo_seconds) = rpo.ok_or_else(|| {
            failed(format!("ro.parse: line {line_no}: missing rpo for {component:?}"))
        })?;
        let (rto_raw, rto_seconds) = rto.ok_or_else(|| {
            failed(format!("ro.parse: line {line_no}: missing rto for {component:?}"))
        })?;
        out.push(serde_json::json!({
            "component": component,
            "rpo": rpo_raw,
            "rpo_seconds": rpo_seconds,
            "rto": rto_raw,
            "rto_seconds": rto_seconds,
        }));
    }
    if out.is_empty() {
        return Err(failed(
            "ro.parse: no objectives found (empty or comment-only input)",
        ));
    }
    Ok(out)
}

fn parse(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "ro.parse")?;
    let text = obj.get("text").and_then(|v| v.as_str()).ok_or_else(|| {
        failed("ro.parse: missing or non-string field \"text\"")
    })?;
    let objectives = parse_objectives(text)?;
    let batch = Batch {
        batch_id: format!("recovery-objectives-{}", sha256_json(&serde_json::json!({"text": text}))),
        stage: Stage::Validated,
        manifest_hash: sha256_json(&serde_json::json!({"objectives": objectives})),
        receipt_chain_head: "root".to_string(),
    };
    Ok(serde_json::json!({
        "batch": batch,
        "objectives": objectives,
        "count": objectives.len(),
    }))
}

impl Organelle for RecoveryObjectives {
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
            "parse" => parse(&input),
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

    fn call(text: &str) -> Result<Value, organelle_host::CallError> {
        let (host, dir) = test_host("wo145");
        host.register(Arc::new(RecoveryObjectives)).unwrap();
        let r = host.call(&flow_ctx(), CODON, "parse", serde_json::json!({"text": text}));
        let out = r.map(|ok| ok.output);
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&RecoveryObjectives::manifest());
    }

    #[test]
    fn valid_document_parses_exact_seconds() {
        let out = call(
            "# Recovery objectives\n\
             state-db: rpo=15m rto=1h\n\
             raw-cas: rto=2d rpo=0s  # order swapped, comment ok\n\
             \n\
             index: rpo=90s rto=30m\n",
        )
        .unwrap();
        assert_eq!(out["count"], 3);
        assert_eq!(out["objectives"][0]["rpo_seconds"], 900);
        assert_eq!(out["objectives"][0]["rto_seconds"], 3600);
        assert_eq!(out["objectives"][1]["rpo_seconds"], 0);
        assert_eq!(out["objectives"][1]["rto_seconds"], 172800);
        assert_eq!(out["objectives"][2]["rpo_seconds"], 90);
        assert_eq!(out["objectives"][2]["rto_seconds"], 1800);
        assert_eq!(out["batch"]["stage"], "validated");
    }

    #[test]
    fn malformed_lines_fail_with_line_numbers() {
        // No colon.
        let e = call("state-db rpo=15m rto=1h").unwrap_err();
        assert!(e.reason.contains("line 1"), "reason: {}", e.reason);
        // Bad unit.
        let e = call("state-db: rpo=15x rto=1h").unwrap_err();
        assert!(e.reason.contains("line 1"), "reason: {}", e.reason);
        // Missing rto.
        let e = call("state-db: rpo=15m").unwrap_err();
        assert!(e.reason.contains("missing rto"), "reason: {}", e.reason);
        // Unknown key.
        let e = call("state-db: rpo=15m rto=1h mttr=2h").unwrap_err();
        assert!(e.reason.contains("unknown key"), "reason: {}", e.reason);
        // Duplicate component on line 2.
        let e = call("a: rpo=1s rto=1s\na: rpo=1s rto=1s").unwrap_err();
        assert!(e.reason.contains("line 2"), "reason: {}", e.reason);
        // Bad component name.
        assert!(call("my db: rpo=1s rto=1s").is_err());
        // Empty input.
        assert!(call("# only a comment\n").is_err());
    }

    #[test]
    fn keyword_looking_text_does_not_parse() {
        // Prose mentioning RPO/RTO is not objectives — the parser
        // rejects it instead of sniffing numbers out of it.
        assert!(call("Our RPO is 15 minutes and RTO is 1 hour.").is_err());
    }
}
