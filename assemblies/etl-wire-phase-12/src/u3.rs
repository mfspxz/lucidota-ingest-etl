use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

/// PathSafety: WO-131 (wiring): re-implement the accepted WO-131 PathSafety as a typed organelle with input %global:Text and output %global:Text. Path safety: path validation layer 1 (no escapes, no traversal, canonical forms); rejecting paths fail closed. [EXTEND] EXTEND: unit's checks are layer 1; cap-std is the enforcement at integration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathSafety;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PathCheckResult {
    ok: bool,
    reason: String,
    normalized: String,
}

fn validate_path(input: &str) -> PathCheckResult {
    let raw = input.trim();
    if raw.is_empty() {
        return PathCheckResult {
            ok: false,
            reason: "empty path".to_string(),
            normalized: String::new(),
        };
    }
    // Reject NUL bytes and control characters.
    if raw.chars().any(|c| c == '\0' || (c.is_control() && c != '\t')) {
        return PathCheckResult {
            ok: false,
            reason: "control character in path".to_string(),
            normalized: String::new(),
        };
    }
    // Reject absolute paths (escapes from any root).
    if raw.starts_with('/') || raw.starts_with('\\') {
        return PathCheckResult {
            ok: false,
            reason: "absolute path not allowed".to_string(),
            normalized: String::new(),
        };
    }
    // Reject Windows drive prefixes like C:\ or C:/
    let bytes = raw.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return PathCheckResult {
            ok: false,
            reason: "drive-prefixed path not allowed".to_string(),
            normalized: String::new(),
        };
    }
    // Reject UNC-style prefixes.
    if raw.starts_with("//") || raw.starts_with("\\\\") {
        return PathCheckResult {
            ok: false,
            reason: "UNC path not allowed".to_string(),
            normalized: String::new(),
        };
    }
    // Split on both separators and walk components.
    let mut stack: Vec<&str> = Vec::new();
    for comp in raw.split(|c| c == '/' || c == '\\') {
        match comp {
            "" | "." => continue,
            ".." => {
                if stack.pop().is_none() {
                    return PathCheckResult {
                        ok: false,
                        reason: "path traversal escapes root".to_string(),
                        normalized: String::new(),
                    };
                }
            }
            other => {
                // Reject components that are just whitespace or contain suspicious chars.
                if other.trim().is_empty() {
                    return PathCheckResult {
                        ok: false,
                        reason: "whitespace-only component".to_string(),
                        normalized: String::new(),
                    };
                }
                stack.push(other);
            }
        }
    }
    if stack.is_empty() {
        return PathCheckResult {
            ok: false,
            reason: "path resolves to empty".to_string(),
            normalized: String::new(),
        };
    }
    let normalized = stack.join("/");
    PathCheckResult {
        ok: true,
        reason: "ok".to_string(),
        normalized,
    }
}

impl Organelle for PathSafety {
    fn name(&self) -> &str {
        "path-safety"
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
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Text" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Global:Text".to_string(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }
        let text = input
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let result = validate_path(text);
        let payload = serde_json::to_value(&result)
            .map_err(|e| OrganelleError::ExecutionFailed(format!("serialize: {e}")))?;
        let out = TypedValue::new(TypeRef::new(Layer::Global, "Text"), payload);
        Ok(vec![out])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(s: &str) -> PathCheckResult {
        let o = PathSafety;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(s),
        );
        let outs = o.execute(&[input]).expect("execute");
        assert_eq!(outs.len(), 1);
        serde_json::from_value(outs[0].data.clone()).expect("deserialize")
    }

    #[test]
    fn membrane_smoke() {
        let o = PathSafety;
        assert_eq!(o.name(), "path-safety");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
    }

    #[test]
    fn accepts_simple_relative() {
        let r = run("a/b/c.txt");
        assert!(r.ok);
        assert_eq!(r.normalized, "a/b/c.txt");
    }

    #[test]
    fn normalizes_dot_segments() {
        let r = run("./a/./b/../c");
        assert!(r.ok);
        assert_eq!(r.normalized, "a/c");
    }

    #[test]
    fn rejects_traversal_escape() {
        let r = run("../etc/passwd");
        assert!(!r.ok);
        assert!(r.reason.contains("traversal"));
    }

    #[test]
    fn rejects_absolute() {
        let r = run("/etc/passwd");
        assert!(!r.ok);
        assert!(r.reason.contains("absolute"));
    }

    #[test]
    fn rejects_drive_prefix() {
        let r = run("C:\\Windows\\System32");
        assert!(!r.ok);
        assert!(r.reason.contains("drive"));
    }

    #[test]
    fn rejects_unc() {
        let r = run("\\\\server\\share");
        assert!(!r.ok);
    }

    #[test]
    fn rejects_empty() {
        let r = run("   ");
        assert!(!r.ok);
    }

    #[test]
    fn rejects_nul() {
        let r = run("a\0b");
        assert!(!r.ok);
    }

    #[test]
    fn rejects_escape_after_descent() {
        let r = run("a/../../b");
        assert!(!r.ok);
    }

    #[test]
    fn type_mismatch_rejected() {
        let o = PathSafety;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Number"),
            serde_json::json!(1),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}