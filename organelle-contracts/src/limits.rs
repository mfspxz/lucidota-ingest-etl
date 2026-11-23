//! In-repo bomb-defence floor (CHIMNEY 10/10 Wave C, item C4).
//!
//! CHIMNEY never decompresses and never parses XML, so zip/entity
//! bombs are N/A by absence — but JSON depth bombs and unbounded
//! reads are real in-repo surfaces. These limits are the explicit
//! floor every stage's parse path enforces. The factory assembly's
//! ContentSafety (phase-12 WO-132, magic-byte + bomb detection) is a
//! second layer above, not a substitute: the in-repo floor must exist
//! regardless.
//!
//! Numbers (all pinned by tests in this module):
//! * `MAX_JSON_DEPTH = 64` — our own explicit JSON nesting limit,
//!   enforced by a string-aware pre-scan BEFORE serde_json sees the
//!   input. serde_json's own implicit 128-level recursion limit
//!   remains as a second layer below; nothing that passes 64 can
//!   reach it. 64 is far deeper than any real CHIMNEY report
//!   (threat models, verification/reconciliation reports nest ≤ 4).
//! * `MAX_JSON_BYTES = 1 MiB` — max bytes of one JSON text handed to
//!   a bounded parse. Generous for structured reports; a bomb is
//!   orders of magnitude larger.
//! * `MAX_DOC_BYTES = 2 MiB` — max landed-doc bytes etl-parse reads,
//!   matching ingest-etl's `MAX_FILE_BYTES` (2 MiB).

use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fmt;

/// Maximum JSON nesting depth (containers) a bounded parse accepts.
/// Our own limit — stricter than serde_json's implicit 128.
pub const MAX_JSON_DEPTH: usize = 64;

/// Maximum bytes of one JSON text a bounded parse accepts.
pub const MAX_JSON_BYTES: usize = 1024 * 1024;

/// Maximum bytes of one landed document etl-parse reads.
pub const MAX_DOC_BYTES: usize = 2 * 1024 * 1024;

/// A bounded-parse rejection: clean, typed, never a panic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonLimitError {
    /// Input exceeds `MAX_JSON_BYTES`.
    TooLarge { bytes: usize, max: usize },
    /// Input nests deeper than `MAX_JSON_DEPTH`.
    TooDeep { depth: usize, max: usize },
    /// Input passed the limits but is not valid JSON for the target.
    InvalidJson(String),
}

impl fmt::Display for JsonLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            JsonLimitError::TooLarge { bytes, max } => {
                write!(f, "JSON input too large: {bytes} bytes exceeds limit of {max}")?
            }
            JsonLimitError::TooDeep { depth, max } => {
                write!(f, "JSON input too deeply nested: depth {depth} exceeds limit of {max}")?
            }
            JsonLimitError::InvalidJson(detail) => write!(f, "invalid JSON: {detail}")?,
        }
        if let Some(s) = self.suggestion() {
            write!(f, " Fix: {s}")?;
        }
        Ok(())
    }
}

impl std::error::Error for JsonLimitError {}

impl JsonLimitError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            JsonLimitError::TooLarge { .. } => "split the JSON input into chunks under 1048576 bytes",
            JsonLimitError::TooDeep { .. } => "flatten the JSON input to under 64 levels of nesting",
            JsonLimitError::InvalidJson(_) => "fix the malformed JSON at the reported position, then re-run",
        })
    }
}

/// Maximum container-nesting depth of raw JSON text, counted by a
/// string-aware pre-scan: brackets inside strings (and escaped quotes)
/// do not count. A scalar has depth 0; `{"a": 1}` has depth 1.
/// Unbalanced closers never drive the count below 0 — malformed input
/// is serde_json's to reject, not this scan's.
pub fn json_depth(text: &str) -> usize {
    let mut depth = 0usize;
    let mut max = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for b in text.bytes() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'[' | b'{' => {
                depth += 1;
                max = max.max(depth);
            }
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    max
}

/// Depth of an already-parsed `Value`: scalars 0, an empty container
/// 1, otherwise 1 + the deepest child's depth. Iterative (explicit
/// stack) so a programmatically built deep value cannot overflow the
/// call stack here.
pub fn value_depth(value: &Value) -> usize {
    let mut max = 0usize;
    let mut stack: Vec<(&Value, usize)> = vec![(value, 0)];
    while let Some((v, depth)) = stack.pop() {
        match v {
            Value::Array(items) => {
                max = max.max(depth + 1);
                for item in items {
                    stack.push((item, depth + 1));
                }
            }
            Value::Object(map) => {
                max = max.max(depth + 1);
                for item in map.values() {
                    stack.push((item, depth + 1));
                }
            }
            _ => {
                max = max.max(depth);
            }
        }
    }
    max
}

/// Enforce the size + depth limits on raw JSON text, before parsing.
pub fn check_json_limits(text: &str) -> Result<(), JsonLimitError> {
    if text.len() > MAX_JSON_BYTES {
        return Err(JsonLimitError::TooLarge { bytes: text.len(), max: MAX_JSON_BYTES });
    }
    let depth = json_depth(text);
    if depth > MAX_JSON_DEPTH {
        return Err(JsonLimitError::TooDeep { depth, max: MAX_JSON_DEPTH });
    }
    Ok(())
}

/// Enforce the depth limit on an already-parsed `Value`.
pub fn check_value_depth(value: &Value) -> Result<(), JsonLimitError> {
    let depth = value_depth(value);
    if depth > MAX_JSON_DEPTH {
        return Err(JsonLimitError::TooDeep { depth, max: MAX_JSON_DEPTH });
    }
    Ok(())
}

/// Parse JSON text with the limits enforced first: oversize or
/// over-deep input is rejected cleanly, before serde_json allocates
/// for it. serde_json's own 128-level recursion limit remains as a
/// second layer below.
pub fn parse_json_bounded<T: DeserializeOwned>(text: &str) -> Result<T, JsonLimitError> {
    check_json_limits(text)?;
    serde_json::from_str(text).map_err(|e| JsonLimitError::InvalidJson(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nested_arrays(depth: usize) -> String {
        format!("{}{}{}", "[".repeat(depth), "1", "]".repeat(depth))
    }

    #[test]
    fn depth_scan_counts_nesting() {
        assert_eq!(json_depth("1"), 0);
        assert_eq!(json_depth(r#"{"a": 1}"#), 1);
        assert_eq!(json_depth(r#"{"a": [1, {"b": [2]}]}"#), 4);
        assert_eq!(json_depth(&nested_arrays(10)), 10);
    }

    #[test]
    fn depth_scan_ignores_brackets_in_strings() {
        // Brackets inside a string are data, not nesting.
        assert_eq!(json_depth(r#"{"a": "[[[[["}"#), 1);
        // An escaped quote must not end the string early.
        assert_eq!(json_depth(r#"{"a": "x\"[[[", "b": 1}"#), 1);
        // An escaped backslash before a quote DOES end the string.
        assert_eq!(json_depth(r#"{"a": "x\\", "b": [1]}"#), 2);
    }

    #[test]
    fn depth_64_accepted_65_rejected() {
        // Boundary: exactly MAX_JSON_DEPTH passes, one more fails.
        // 65 < serde_json's 128, so this pins OUR limit, not theirs.
        assert!(check_json_limits(&nested_arrays(64)).is_ok());
        let err = check_json_limits(&nested_arrays(65)).unwrap_err();
        assert_eq!(err, JsonLimitError::TooDeep { depth: 65, max: MAX_JSON_DEPTH });
        assert!(err.to_string().contains("too deeply nested"), "{err}");
    }

    #[test]
    fn deeply_nested_bomb_rejected_cleanly() {
        // 200 levels: past serde_json's 128 AND past our 64. Must be
        // a clean typed rejection — no panic, no stack overflow, no
        // allocation blow-up (the pre-scan rejects before parsing).
        let bomb = nested_arrays(200);
        let err = check_json_limits(&bomb).unwrap_err();
        assert_eq!(err, JsonLimitError::TooDeep { depth: 200, max: MAX_JSON_DEPTH });
        let parsed: Result<Value, _> = parse_json_bounded(&bomb);
        assert!(matches!(parsed, Err(JsonLimitError::TooDeep { depth: 200, .. })));
    }

    #[test]
    fn oversize_input_rejected_cleanly() {
        let big = format!(r#"{{"a": "{}"}}"#, "x".repeat(MAX_JSON_BYTES));
        let err = check_json_limits(&big).unwrap_err();
        assert!(matches!(err, JsonLimitError::TooLarge { .. }), "{err}");
        assert!(err.to_string().contains("too large"), "{err}");
        // Exactly at the limit passes the size check.
        let at_limit = format!(r#"{{"a": "{}"}}"#, "x".repeat(MAX_JSON_BYTES - 9));
        assert_eq!(at_limit.len(), MAX_JSON_BYTES);
        assert!(check_json_limits(&at_limit).is_ok());
    }

    #[test]
    fn bounded_parse_round_trip_and_invalid() {
        let v: Value = parse_json_bounded(r#"{"a": [1, 2]}"#).unwrap();
        assert_eq!(v["a"][1], 2);
        let err: Result<Value, _> = parse_json_bounded("{not json");
        assert!(matches!(err, Err(JsonLimitError::InvalidJson(_))));
    }

    #[test]
    fn value_depth_matches_scan() {
        let v: Value = serde_json::from_str(r#"{"a": [1, {"b": [2]}]}"#).unwrap();
        assert_eq!(value_depth(&v), 4);
        assert_eq!(value_depth(&Value::Null), 0);
        assert_eq!(value_depth(&serde_json::json!([[], {}])), 2);
        let deep: Value = serde_json::from_str(&nested_arrays(64)).unwrap();
        assert_eq!(value_depth(&deep), 64);
        assert!(check_value_depth(&deep).is_ok());
        // 100 deep parses fine under serde_json's 128 but violates ours.
        let over: Value = serde_json::from_str(&nested_arrays(100)).unwrap();
        assert_eq!(value_depth(&over), 100);
        assert!(matches!(
            check_value_depth(&over),
            Err(JsonLimitError::TooDeep { depth: 100, .. })
        ));
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_json_limit_errors() -> Vec<JsonLimitError> {
        vec![
            JsonLimitError::TooLarge { bytes: 2, max: 1 },
            JsonLimitError::TooDeep { depth: 65, max: MAX_JSON_DEPTH },
            JsonLimitError::InvalidJson("bad json".to_string()),
        ]
    }

    #[test]
    fn json_limit_error_suggestion_present() {
        for e in all_json_limit_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn json_limit_error_display_has_fix() {
        for e in all_json_limit_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
