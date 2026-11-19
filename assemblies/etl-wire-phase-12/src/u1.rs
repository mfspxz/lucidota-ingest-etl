use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};

const BOMB_THRESHOLD: usize = 1024 * 1024;

const GZIP_MAGIC: &[u8] = &[0x1f, 0x8b];
const ZIP_MAGIC: &[u8] = &[0x50, 0x4b, 0x03, 0x04];
const ZSTD_MAGIC: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];
const SEVENZ_MAGIC: &[u8] = &[0x37, 0x7a, 0xbc, 0xaf, 0x27, 0x1c];

#[derive(Debug, Clone, Serialize, Deserialize)]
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

impl SafetyVerdict {
    fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(if self.safe { "VERDICT: SAFE\n" } else { "VERDICT: UNSAFE\n" });
        out.push_str(&format!("byte_len: {}\n", self.byte_len));
        out.push_str(&format!("bomb_suspected: {}\n", self.bomb_suspected));
        match &self.detected_format {
            Some(f) => out.push_str(&format!("detected_format: {}\n", f)),
            None => out.push_str("detected_format: none\n"),
        }
        out.push_str(&format!("text_checked: {}\n", self.text_checked));
        out.push_str(&format!("text_has_control_chars: {}\n", self.text_has_control_chars));
        out.push_str(&format!("text_has_null: {}\n", self.text_has_null));
        if self.reasons.is_empty() {
            out.push_str("reasons: none\n");
        } else {
            out.push_str("reasons:\n");
            for r in &self.reasons {
                out.push_str(&format!("- {}\n", r));
            }
        }
        out
    }
}

fn detect_format(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(GZIP_MAGIC) {
        return Some("gzip");
    }
    if bytes.starts_with(ZIP_MAGIC) {
        return Some("zip");
    }
    if bytes.starts_with(ZSTD_MAGIC) {
        return Some("zstd");
    }
    if bytes.starts_with(SEVENZ_MAGIC) {
        return Some("7z");
    }
    None
}

fn analyze(bytes: &[u8]) -> SafetyVerdict {
    let byte_len = bytes.len();
    let bomb_suspected = byte_len > BOMB_THRESHOLD;
    let detected_format = detect_format(bytes).map(|s| s.to_string());

    let text = String::from_utf8_lossy(bytes);
    let text_checked = true;
    let mut text_has_control_chars = false;
    let mut text_has_null = false;
    for ch in text.chars() {
        if ch == '\0' {
            text_has_null = true;
        }
        if ch.is_control() && ch != '\n' && ch != '\r' && ch != '\t' {
            text_has_control_chars = true;
        }
    }

    let mut reasons: Vec<String> = Vec::new();
    if bomb_suspected {
        reasons.push(format!(
            "byte length {} exceeds bomb threshold {}",
            byte_len, BOMB_THRESHOLD
        ));
    }
    if text_has_null {
        reasons.push("text contains NUL bytes".to_string());
    }
    if text_has_control_chars {
        reasons.push("text contains control characters".to_string());
    }

    let safe = reasons.is_empty();

    SafetyVerdict {
        safe,
        byte_len,
        bomb_suspected,
        detected_format,
        text_checked,
        text_has_control_chars,
        text_has_null,
        reasons,
    }
}

/// ContentSafety: WO-132 (wiring): re-implement the accepted WO-132 ContentSafety as a typed organelle with input %global:Bytes and output %global:Text. Content safety (D16 FIXED — DO NOT REGRESS): input is RAW BYTES (%global:Bytes). Real magic bytes on raw bytes: gzip [1f, 8b], zip [50, 4b, 03, 04], zstd [28, b5, 2f, fd], 7z [37, 7a, bc, af, 27, 1c]. Bomb threshold on BYTE length (1 MiB). Text checks on String::from_utf8_lossy separately. Output is the Text verdict report. Regression test REQUIRED: [1f, c2, 8b] does NOT match gzip. [NEW] NEW: wire in. D16 fix is load-bearing — the pre-fix unit took &str and could never see real magic bytes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContentSafety;

impl Organelle for ContentSafety {
    fn name(&self) -> &str {
        "content-safety"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Bytes")]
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
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "Bytes" {
            return Err(OrganelleError::TypeMismatch {
                expected: "Global:Bytes".to_string(),
                got: format!("{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let bytes = decode_bytes(&input.data)?;
        let verdict = analyze(&bytes);
        let report = verdict.render();

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(report),
        )])
    }
}

fn decode_bytes(data: &serde_json::Value) -> Result<Vec<u8>, OrganelleError> {
    if let Some(arr) = data.as_array() {
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            let n = v
                .as_u64()
                .ok_or_else(|| OrganelleError::ExecutionFailed("byte array element not u64".into()))?;
            if n > 255 {
                return Err(OrganelleError::ExecutionFailed(format!(
                    "byte value {} out of range",
                    n
                )));
            }
            out.push(n as u8);
        }
        return Ok(out);
    }
    if let Some(s) = data.as_str() {
        return Ok(s.as_bytes().to_vec());
    }
    Err(OrganelleError::ExecutionFailed(
        "expected byte array or string for Bytes input".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(bytes: &[u8]) -> SafetyVerdict {
        let o = ContentSafety;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Bytes"),
            serde_json::json!(bytes.to_vec()),
        );
        let out = o.execute(&[tv]).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.layer, Layer::Global);
        assert_eq!(out[0].type_ref.name, "Text");
        let text = out[0].data.as_str().expect("text output");
        parse_report(text)
    }

    fn parse_report(text: &str) -> SafetyVerdict {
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
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("VERDICT: ") {
                v.safe = rest == "SAFE";
            } else if let Some(rest) = line.strip_prefix("byte_len: ") {
                v.byte_len = rest.parse().unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("bomb_suspected: ") {
                v.bomb_suspected = rest == "true";
            } else if let Some(rest) = line.strip_prefix("detected_format: ") {
                if rest != "none" {
                    v.detected_format = Some(rest.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("text_checked: ") {
                v.text_checked = rest == "true";
            } else if let Some(rest) = line.strip_prefix("text_has_control_chars: ") {
                v.text_has_control_chars = rest == "true";
            } else if let Some(rest) = line.strip_prefix("text_has_null: ") {
                v.text_has_null = rest == "true";
            }
        }
        v
    }

    #[test]
    fn membrane_smoke() {
        let o = ContentSafety;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Bytes");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Text");
    }

    #[test]
    fn regression_gzip_false_positive() {
        // D16 regression: [1f, c2, 8b] must NOT match gzip [1f, 8b].
        let v = run(&[0x1f, 0xc2, 0x8b]);
        assert_eq!(v.detected_format, None);
    }

    #[test]
    fn detects_gzip() {
        let v = run(&[0x1f, 0x8b, 0x08, 0x00]);
        assert_eq!(v.detected_format.as_deref(), Some("gzip"));
    }

    #[test]
    fn detects_zip() {
        let v = run(&[0x50, 0x4b, 0x03, 0x04, 0x00]);
        assert_eq!(v.detected_format.as_deref(), Some("zip"));
    }

    #[test]
    fn detects_zstd() {
        let v = run(&[0x28, 0xb5, 0x2f, 0xfd, 0x00]);
        assert_eq!(v.detected_format.as_deref(), Some("zstd"));
    }

    #[test]
    fn detects_7z() {
        let v = run(&[0x37, 0x7a, 0xbc, 0xaf, 0x27, 0x1c, 0x00]);
        assert_eq!(v.detected_format.as_deref(), Some("7z"));
    }

    #[test]
    fn bomb_threshold_on_bytes() {
        let big = vec![0u8; BOMB_THRESHOLD + 1];
        let v = run(&big);
        assert!(v.bomb_suspected);
        assert!(!v.safe);
    }

    #[test]
    fn plain_text_safe() {
        let v = run(b"hello world");
        assert!(v.safe);
        assert_eq!(v.detected_format, None);
        assert!(v.text_checked);
    }

    #[test]
    fn null_byte_unsafe() {
        let v = run(b"abc\0def");
        assert!(v.text_has_null);
        assert!(!v.safe);
    }

    #[test]
    fn control_char_unsafe() {
        let v = run(&[0x01, 0x02, 0x03]);
        assert!(v.text_has_control_chars);
        assert!(!v.safe);
    }

    #[test]
    fn rejects_wrong_input_type() {
        let o = ContentSafety;
        let tv = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!("nope"),
        );
        let err = o.execute(&[tv]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}