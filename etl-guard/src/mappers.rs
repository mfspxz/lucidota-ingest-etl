//! Mapper functions: explicit, tested shape translation between the
//! guard units' wire shapes and the stage's typed values.
//!
//! Wire shapes, read from the assemblies (phase 12 u1–u7, phase 13
//! u1–u6):
//!
//! * WO-132 ContentSafety: `Bytes` in (JSON array of u8, or a string),
//!   `Text` out (a rendered multi-line verdict report — parsed back
//!   here, mirroring the unit's own test parser).
//! * WO-130 ThreatModel: `Text` in (any string; the unit ignores the
//!   content), `Text` out (pretty JSON `ThreatModelData`).
//! * WO-131 PathSafety: `Text` in (a relative path string), `Text` out
//!   (JSON `{ok, reason, normalized}` — note the output Value is the
//!   JSON object itself, NOT a string).
//! * WO-133 AccessControlPropagation: `Text` in/out, echo stub.
//! * WO-134 ReceiptVerification: `Text` in (a JSON *string* holding a
//!   `Vec<Receipt>`), `Text` out (a JSON *string* holding the
//!   `VerificationReport`).
//! * WO-136 CompletenessReconciliation: `Text` in (a JSON *string*
//!   holding a `ReconciliationInput`), `Text` out (a JSON *string*
//!   holding a `ReconciliationReport`).
//! * Phase-13 units: `Batch` in/out (the contract type; serde direct).
//!   WO-140 derives process-relative DB paths from
//!   `batch.manifest_hash` — the stage mirrors those formulas for its
//!   pre-checks (`live_db_path` / `backup_db_path`).
//!
//! The wiring units are factory-generated ("Do not hand-edit") and are
//! NEVER edited. Translation lives here, in the stage.

use organelle_contracts::limits::{check_value_depth, parse_json_bounded};
use organelle_contracts::Batch;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// sha256 hex of raw bytes (D1).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

// ---------------------------------------------------------------- WO-132

/// The content-safety verdict, parsed back from the unit's rendered
/// report text. Field-for-field the unit's `SafetyVerdict`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SafetyVerdict {
    pub safe: bool,
    pub byte_len: usize,
    pub bomb_suspected: bool,
    pub detected_format: Option<String>,
    pub text_checked: bool,
    pub text_has_control_chars: bool,
    pub text_has_null: bool,
    pub reasons: Vec<String>,
}

/// Mapper — raw bytes → WO-132's `Bytes` input: a JSON array of u8
/// numbers (the raw-bytes form; D16 — never the lossy string form, so
/// magic-byte detection sees real bytes).
pub fn bytes_to_safety_input(bytes: &[u8]) -> Value {
    Value::Array(bytes.iter().map(|b| Value::from(*b as u64)).collect())
}

/// Mapper — parse WO-132's rendered verdict report back into a typed
/// verdict. Mirrors the unit's own test parser (`parse_report` in
/// phase-12 u1.rs), extended to collect the `reasons:` list.
pub fn parse_safety_verdict(text: &str) -> Result<SafetyVerdict, String> {
    let mut v = SafetyVerdict {
        safe: false,
        byte_len: 0,
        bomb_suspected: false,
        detected_format: None,
        text_checked: false,
        text_has_control_chars: false,
        text_has_null: false,
        reasons: Vec::new(),
    };
    let mut saw_verdict = false;
    let mut in_reasons = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VERDICT: ") {
            v.safe = rest == "SAFE";
            saw_verdict = true;
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("byte_len: ") {
            v.byte_len = rest.parse().map_err(|_| format!("bad byte_len: {rest}"))?;
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("bomb_suspected: ") {
            v.bomb_suspected = rest == "true";
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("detected_format: ") {
            if rest != "none" {
                v.detected_format = Some(rest.to_string());
            }
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("text_checked: ") {
            v.text_checked = rest == "true";
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("text_has_control_chars: ") {
            v.text_has_control_chars = rest == "true";
            in_reasons = false;
        } else if let Some(rest) = line.strip_prefix("text_has_null: ") {
            v.text_has_null = rest == "true";
            in_reasons = false;
        } else if line == "reasons:" {
            in_reasons = true;
        } else if line == "reasons: none" {
            in_reasons = false;
        } else if in_reasons {
            if let Some(reason) = line.strip_prefix("- ") {
                v.reasons.push(reason.to_string());
            }
        }
    }
    if !saw_verdict {
        return Err(format!("safety report has no VERDICT line: {text:?}"));
    }
    Ok(v)
}

// ---------------------------------------------------------------- WO-130

/// The threat model, mirroring the unit's `ThreatModelData` (assets,
/// threats, mitigations). The unit emits pretty JSON of this struct.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreatModelData {
    pub assets: Vec<Asset>,
    pub threats: Vec<Threat>,
    pub mitigations: Vec<Mitigation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub id: String,
    pub name: String,
    pub criticality: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Threat {
    pub id: String,
    pub description: String,
    pub impact: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mitigation {
    pub id: String,
    pub threat_id: String,
    pub control: String,
    pub enforcement_mechanism: String,
}

/// Mapper — WO-130's input is any string (the unit ignores the content
/// and returns the static model). The stage passes a fixed label so the
/// call is self-describing in traces.
pub fn threat_model_input() -> Value {
    Value::String("etl-threat-model".to_string())
}

/// Mapper — parse WO-130's pretty-JSON threat model. Bounded parse
/// (C4): rejects input over `MAX_JSON_BYTES` / `MAX_JSON_DEPTH`
/// before serde_json sees it.
pub fn parse_threat_model(text: &str) -> Result<ThreatModelData, String> {
    parse_json_bounded(text).map_err(|e| format!("threat model JSON: {e}"))
}

// ---------------------------------------------------------------- WO-131

/// WO-131's path check result, mirroring the unit's private
/// `PathCheckResult` (`{ok, reason, normalized}`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathCheck {
    pub ok: bool,
    pub reason: String,
    pub normalized: String,
}

/// Mapper — a relative path string → WO-131's `Text` input.
pub fn path_safety_input(path: &str) -> Value {
    Value::String(path.to_string())
}

/// Mapper — parse WO-131's output. NOTE the shape divergence: unlike
/// WO-134/136 (which emit JSON *strings*), WO-131 emits the JSON
/// object itself as the `Text` value. Bounded (C4): the already-parsed
/// value is depth-checked against `MAX_JSON_DEPTH` before conversion.
pub fn parse_path_check(value: &Value) -> Result<PathCheck, String> {
    check_value_depth(value).map_err(|e| format!("path check JSON: {e}"))?;
    serde_json::from_value(value.clone()).map_err(|e| format!("path check JSON: {e}"))
}

// ---------------------------------------------------------------- WO-134

/// One receipt in a hash chain, mirroring phase-12 u5's `Receipt`.
/// Hash formula (unit): sha256 over `id|payload|prev_hash`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Receipt {
    pub id: String,
    pub payload: String,
    pub prev_hash: String,
    pub hash: String,
}

impl Receipt {
    /// Build a receipt with the unit's hash formula, so the stage can
    /// construct verifiable chains (e.g. in tests) without duplicating
    /// the formula by hand.
    pub fn new(id: &str, payload: &str, prev_hash: &str) -> Self {
        let mut h = Sha256::new();
        h.update(id.as_bytes());
        h.update(b"|");
        h.update(payload.as_bytes());
        h.update(b"|");
        h.update(prev_hash.as_bytes());
        Receipt {
            id: id.to_string(),
            payload: payload.to_string(),
            prev_hash: prev_hash.to_string(),
            hash: format!("{:x}", h.finalize()),
        }
    }
}

/// WO-134's verification report, mirroring the unit's struct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationReport {
    pub ok: bool,
    pub count: usize,
    pub reason: Option<String>,
}

/// Mapper — a receipt chain → WO-134's `Text` input: the JSON string
/// of the receipt array.
pub fn receipts_to_verification_input(receipts: &[Receipt]) -> Result<Value, String> {
    let s = serde_json::to_string(receipts).map_err(|e| format!("receipts JSON: {e}"))?;
    Ok(Value::String(s))
}

/// Mapper — parse WO-134's output (a JSON *string* holding the report).
/// Bounded parse (C4): see `parse_threat_model`.
pub fn parse_verification_report(text: &str) -> Result<VerificationReport, String> {
    parse_json_bounded(text).map_err(|e| format!("verification report JSON: {e}"))
}

// ---------------------------------------------------------------- WO-136

/// Completeness counts, the stage's input to WO-136.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReconciliationCounts {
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

/// WO-136's reconciliation report, mirroring the unit's struct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReconciliationReport {
    pub discovered: u64,
    pub accounted: u64,
    pub gap: i64,
    pub reconciled: bool,
    pub missing_records: Vec<String>,
    pub summary: String,
}

/// Mapper — counts → WO-136's `Text` input: the JSON string of the
/// `ReconciliationInput` (same fields as `ReconciliationCounts`).
pub fn counts_to_reconciliation_input(counts: &ReconciliationCounts) -> Result<Value, String> {
    let s = serde_json::to_string(counts).map_err(|e| format!("reconciliation input JSON: {e}"))?;
    Ok(Value::String(s))
}

/// Mapper — parse WO-136's output (a JSON *string* holding the report).
/// Bounded parse (C4): see `parse_threat_model`.
pub fn parse_reconciliation_report(text: &str) -> Result<ReconciliationReport, String> {
    parse_json_bounded(text).map_err(|e| format!("reconciliation report JSON: {e}"))
}

// ---------------------------------------------------------------- WO-140

/// WO-140's live-DB path formula, mirrored from phase-13 u1
/// (`live-<manifest_hash>.sqlite`, process-relative) and absolutized
/// against the run dir for the flow's pre-checks.
pub fn live_db_path(run_dir: &PathBuf, batch: &Batch) -> PathBuf {
    run_dir.join(format!("live-{}.sqlite", batch.manifest_hash))
}

/// WO-140's backup path formula, mirrored from phase-13 u1
/// (`backup-<manifest_hash>.sqlite`, process-relative) and absolutized
/// against the run dir for the flow's post-checks.
pub fn backup_db_path(run_dir: &PathBuf, batch: &Batch) -> PathBuf {
    run_dir.join(format!("backup-{}.sqlite", batch.manifest_hash))
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::limits::{MAX_JSON_BYTES, MAX_JSON_DEPTH};

    #[test]
    fn safety_input_is_byte_array() {
        let v = bytes_to_safety_input(b"hi");
        assert_eq!(v, serde_json::json!([104, 105]));
    }

    #[test]
    fn safety_verdict_parses_safe_report() {
        let text = "VERDICT: SAFE\nbyte_len: 11\nbomb_suspected: false\ndetected_format: none\ntext_checked: true\ntext_has_control_chars: false\ntext_has_null: false\nreasons: none\n";
        let v = parse_safety_verdict(text).unwrap();
        assert!(v.safe);
        assert_eq!(v.byte_len, 11);
        assert!(!v.bomb_suspected);
        assert_eq!(v.detected_format, None);
        assert!(v.reasons.is_empty());
    }

    #[test]
    fn safety_verdict_parses_unsafe_report_with_reasons() {
        let text = "VERDICT: UNSAFE\nbyte_len: 7\nbomb_suspected: false\ndetected_format: gzip\ntext_checked: true\ntext_has_control_chars: false\ntext_has_null: true\nreasons:\n- text contains NUL bytes\n";
        let v = parse_safety_verdict(text).unwrap();
        assert!(!v.safe);
        assert_eq!(v.detected_format.as_deref(), Some("gzip"));
        assert!(v.text_has_null);
        assert_eq!(v.reasons, vec!["text contains NUL bytes".to_string()]);
    }

    #[test]
    fn safety_verdict_rejects_report_without_verdict() {
        assert!(parse_safety_verdict("byte_len: 1\n").is_err());
    }

    #[test]
    fn threat_model_parses() {
        let text = r#"{"assets": [{"id": "A1", "name": "x", "criticality": "High"}], "threats": [{"id": "T1", "description": "d", "impact": "i"}], "mitigations": [{"id": "M1", "threat_id": "T1", "control": "c", "enforcement_mechanism": "m"}]}"#;
        let m = parse_threat_model(text).unwrap();
        assert_eq!(m.assets.len(), 1);
        assert_eq!(m.threats.len(), 1);
        assert_eq!(m.mitigations.len(), 1);
    }

    #[test]
    fn threat_model_rejects_deeply_nested_bomb() {
        // 200 levels of nesting: a clean typed rejection naming the
        // depth limit — no panic, no stack overflow.
        let bomb = format!("{}{}{}", "[".repeat(200), "1", "]".repeat(200));
        let err = parse_threat_model(&bomb).unwrap_err();
        assert!(err.contains("too deeply nested"), "{err}");
        assert!(err.contains("200"), "{err}");
        // 65 levels is past OUR limit (64) but under serde_json's
        // 128 — this pins the in-repo floor, not the library default.
        let over = format!("{}{}{}", "[".repeat(MAX_JSON_DEPTH + 1), "1", "]".repeat(MAX_JSON_DEPTH + 1));
        assert!(parse_threat_model(&over).unwrap_err().contains("too deeply nested"));
    }

    #[test]
    fn verification_report_rejects_oversize_input() {
        let big = format!(r#"{{"ok": true, "count": 1, "reason": "{}"}}"#, "x".repeat(MAX_JSON_BYTES));
        let err = parse_verification_report(&big).unwrap_err();
        assert!(err.contains("too large"), "{err}");
    }

    #[test]
    fn reconciliation_report_rejects_deeply_nested_bomb() {
        let bomb = format!("{}{}{}", "{".repeat(200), r#""a":1"#, "}".repeat(200));
        let err = parse_reconciliation_report(&bomb).unwrap_err();
        assert!(err.contains("too deeply nested"), "{err}");
    }

    #[test]
    fn path_check_rejects_over_deep_value() {
        // A Value nested 100 deep parses under serde_json's 128 but
        // violates our 64 — the from_value path enforces the floor too.
        let deep: Value =
            serde_json::from_str(&format!("{}{}{}", "[".repeat(100), "1", "]".repeat(100)))
                .unwrap();
        let err = parse_path_check(&deep).unwrap_err();
        assert!(err.contains("too deeply nested"), "{err}");
    }

    #[test]
    fn path_check_parses_object_not_string() {
        let v = serde_json::json!({"ok": true, "reason": "ok", "normalized": "a/b"});
        let c = parse_path_check(&v).unwrap();
        assert!(c.ok);
        assert_eq!(c.normalized, "a/b");
    }

    #[test]
    fn receipt_hash_formula_matches_unit() {
        // The unit's formula: sha256("id|payload|prev_hash"). Pin the
        // stage's mirror against a recorded vector.
        let r = Receipt::new("r0", "a", "");
        // Independent recompute of the unit's formula.
        let mut h = Sha256::new();
        h.update(b"r0|a|");
        assert_eq!(r.hash, format!("{:x}", h.finalize()));
        assert_eq!(r.hash.len(), 64);
    }

    #[test]
    fn verification_report_parses() {
        let r = parse_verification_report(r#"{"ok": true, "count": 3, "reason": null}"#).unwrap();
        assert_eq!(r, VerificationReport { ok: true, count: 3, reason: None });
        let r2 =
            parse_verification_report(r#"{"ok": false, "count": 1, "reason": "hash mismatch at index 1"}"#)
                .unwrap();
        assert!(!r2.ok);
        assert_eq!(r2.count, 1);
    }

    #[test]
    fn reconciliation_round_trip() {
        let counts = ReconciliationCounts {
            discovered: 10,
            indexed: 4,
            pending: 2,
            blocked: 1,
            skipped: 1,
            quarantined: 1,
            failed: 1,
            missing_records: vec![],
        };
        let v = counts_to_reconciliation_input(&counts).unwrap();
        let s = v.as_str().unwrap();
        let back: ReconciliationCounts = serde_json::from_str(s).unwrap();
        assert_eq!(back.discovered, 10);
        let report = parse_reconciliation_report(
            r#"{"discovered": 10, "accounted": 10, "gap": 0, "reconciled": true, "missing_records": [], "summary": "reconciled: discovered=10 accounted=10"}"#,
        )
        .unwrap();
        assert!(report.reconciled);
        assert_eq!(report.gap, 0);
    }

    #[test]
    fn db_path_formulas_are_relative_names() {
        use organelle_contracts::Stage;
        let batch = Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let run_dir = PathBuf::from("/run/x");
        assert_eq!(live_db_path(&run_dir, &batch), PathBuf::from("/run/x/live-mh.sqlite"));
        assert_eq!(backup_db_path(&run_dir, &batch), PathBuf::from("/run/x/backup-mh.sqlite"));
    }
}
