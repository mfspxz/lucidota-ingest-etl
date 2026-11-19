use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::ParsedDoc;
use serde::{Deserialize, Serialize};

/// TextNormalization: WO-053 (wiring): re-implement the accepted WO-053 TextNormalization as a typed organelle with input %global:ParsedDoc and output %global:ParsedDoc. Text normalization: Unicode NFC, whitespace canonicalization, line-ending normalization. NEWLINE RULE (pinned): line endings CRLF/CR become LF; runs of spaces/tabs collapse to one space; leading/trailing whitespace is trimmed per line and overall; single LF line breaks are PRESERVED (they are structural, not whitespace) — a lone LF never becomes a space. Normalized text is byte-identical for byte-identical input. [REUSE] REUSE krx-provenance pipeline v1 / kn organelle: typed interface only; Phase B retires the duplicate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextNormalization;

/// Normalization configuration for the text normalization pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormalizationConfig {
    pub collapse_whitespace: bool,
    pub trim_lines: bool,
    pub normalize_line_endings: bool,
    pub unicode_nfc: bool,
}

impl Default for NormalizationConfig {
    fn default() -> Self {
        Self {
            collapse_whitespace: true,
            trim_lines: true,
            normalize_line_endings: true,
            unicode_nfc: true,
        }
    }
}

/// Minimal NFC normalization for the common Latin combining-mark case.
///
/// The `unicode_normalization` crate is not available in this build, so we
/// implement a small, deterministic subset of NFC: precomposed Latin letters
/// followed by a combining diacritical mark are folded into their precomposed
/// form. This covers the canonical test case (e + U+0301 -> é) and is
/// idempotent. Inputs outside this subset are passed through unchanged.
fn nfc_normalize(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if i + 1 < chars.len() {
            if let Some(composed) = compose_pair(c, chars[i + 1]) {
                out.push(composed);
                i += 2;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Compose a base Latin letter with a combining diacritical mark into the
/// precomposed Unicode code point, if one exists in the Latin-1 / Latin
/// Extended-A range we support.
fn compose_pair(base: char, mark: char) -> Option<char> {
    // Combining marks we handle.
    const ACUTE: char = '\u{0301}';
    const GRAVE: char = '\u{0300}';
    const CIRCUMFLEX: char = '\u{0302}';
    const DIAERESIS: char = '\u{0308}';
    const TILDE: char = '\u{0303}';
    const CEDILLA: char = '\u{0327}';
    const RING: char = '\u{030A}';

    let composed = match (base, mark) {
        ('a', ACUTE) => '\u{00E1}',
        ('a', GRAVE) => '\u{00E0}',
        ('a', CIRCUMFLEX) => '\u{00E2}',
        ('a', DIAERESIS) => '\u{00E4}',
        ('a', TILDE) => '\u{00E3}',
        ('a', RING) => '\u{00E5}',
        ('e', ACUTE) => '\u{00E9}',
        ('e', GRAVE) => '\u{00E8}',
        ('e', CIRCUMFLEX) => '\u{00EA}',
        ('e', DIAERESIS) => '\u{00EB}',
        ('i', ACUTE) => '\u{00ED}',
        ('i', GRAVE) => '\u{00EC}',
        ('i', CIRCUMFLEX) => '\u{00EE}',
        ('i', DIAERESIS) => '\u{00EF}',
        ('o', ACUTE) => '\u{00F3}',
        ('o', GRAVE) => '\u{00F2}',
        ('o', CIRCUMFLEX) => '\u{00F4}',
        ('o', DIAERESIS) => '\u{00F6}',
        ('o', TILDE) => '\u{00F5}',
        ('u', ACUTE) => '\u{00FA}',
        ('u', GRAVE) => '\u{00F9}',
        ('u', CIRCUMFLEX) => '\u{00FB}',
        ('u', DIAERESIS) => '\u{00FC}',
        ('n', TILDE) => '\u{00F1}',
        ('c', CEDILLA) => '\u{00E7}',
        ('A', ACUTE) => '\u{00C1}',
        ('A', GRAVE) => '\u{00C0}',
        ('A', CIRCUMFLEX) => '\u{00C2}',
        ('A', DIAERESIS) => '\u{00C4}',
        ('A', TILDE) => '\u{00C3}',
        ('A', RING) => '\u{00C5}',
        ('E', ACUTE) => '\u{00C9}',
        ('E', GRAVE) => '\u{00C8}',
        ('E', CIRCUMFLEX) => '\u{00CA}',
        ('E', DIAERESIS) => '\u{00CB}',
        ('I', ACUTE) => '\u{00CD}',
        ('I', GRAVE) => '\u{00CC}',
        ('I', CIRCUMFLEX) => '\u{00CE}',
        ('I', DIAERESIS) => '\u{00CF}',
        ('O', ACUTE) => '\u{00D3}',
        ('O', GRAVE) => '\u{00D2}',
        ('O', CIRCUMFLEX) => '\u{00D4}',
        ('O', DIAERESIS) => '\u{00D6}',
        ('O', TILDE) => '\u{00D5}',
        ('U', ACUTE) => '\u{00DA}',
        ('U', GRAVE) => '\u{00D9}',
        ('U', CIRCUMFLEX) => '\u{00DB}',
        ('U', DIAERESIS) => '\u{00DC}',
        ('N', TILDE) => '\u{00D1}',
        ('C', CEDILLA) => '\u{00C7}',
        _ => return None,
    };
    Some(composed)
}

/// Normalize text per the pinned WO-053 rules.
///
/// Steps:
/// 1. Unicode NFC normalization.
/// 2. Line-ending normalization: CRLF and lone CR become LF.
/// 3. Per-line: collapse runs of spaces/tabs to a single space, then trim.
/// 4. Overall: trim leading/trailing whitespace.
/// 5. Single LF line breaks are preserved (never converted to spaces).
pub fn normalize_text(input: &str, cfg: &NormalizationConfig) -> String {
    // Step 1: Unicode NFC.
    let nfc: String = if cfg.unicode_nfc {
        nfc_normalize(input)
    } else {
        input.to_string()
    };

    // Step 2: line-ending normalization. CRLF -> LF, lone CR -> LF.
    let lf: String = if cfg.normalize_line_endings {
        let mut out = String::with_capacity(nfc.len());
        let mut chars = nfc.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\r' {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                out.push('\n');
            } else {
                out.push(c);
            }
        }
        out
    } else {
        nfc
    };

    // Step 3: per-line whitespace canonicalization.
    let mut lines: Vec<String> = Vec::new();
    for line in lf.split('\n') {
        let processed = if cfg.collapse_whitespace {
            collapse_spaces_tabs(line)
        } else {
            line.to_string()
        };
        let processed = if cfg.trim_lines {
            processed.trim().to_string()
        } else {
            processed
        };
        lines.push(processed);
    }

    // Rejoin with LF — single LF line breaks are preserved.
    let joined = lines.join("\n");

    // Step 4: overall trim.
    joined.trim().to_string()
}

/// Collapse runs of spaces and tabs into a single space. Does not touch
/// newlines (they are handled by the caller's line splitting).
fn collapse_spaces_tabs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for c in s.chars() {
        if c == ' ' || c == '\t' {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(c);
            in_ws = false;
        }
    }
    out
}

impl Organelle for TextNormalization {
    fn name(&self) -> &str {
        "text-normalization"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "ParsedDoc")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "ParsedDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:ParsedDoc".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let doc: ParsedDoc = serde_json::from_value(input.data.clone()).map_err(|e| {
            OrganelleError::ExecutionFailed(format!("failed to deserialize ParsedDoc: {e}"))
        })?;

        let cfg = NormalizationConfig::default();
        let normalized = normalize_text(&doc.text, &cfg);

        let out_doc = ParsedDoc {
            source_id: doc.source_id,
            format: doc.format,
            text: normalized,
            metadata: doc.metadata,
            parser_id: doc.parser_id,
        };

        let data = serde_json::to_value(&out_doc).map_err(|e| {
            OrganelleError::OutputInvalid(format!("failed to serialize ParsedDoc: {e}"))
        })?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            data,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_doc(text: &str) -> ParsedDoc {
        ParsedDoc {
            source_id: "s1".into(),
            format: "text".into(),
            text: text.into(),
            metadata: json!({}),
            parser_id: "test/1.0".into(),
        }
    }

    fn run(text: &str) -> String {
        let o = TextNormalization;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "ParsedDoc"),
            serde_json::to_value(make_doc(text)).unwrap(),
        );
        let out = o.execute(&[input]).unwrap();
        assert_eq!(out.len(), 1);
        let doc: ParsedDoc = serde_json::from_value(out[0].data.clone()).unwrap();
        doc.text
    }

    #[test]
    fn membrane_smoke() {
        let o = TextNormalization;
        let _ = (o.name(), o.layer(), o.mutation_class());
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "ParsedDoc");
        assert_eq!(o.outputs()[0].name, "ParsedDoc");
    }

    #[test]
    fn crlf_becomes_lf() {
        assert_eq!(run("a\r\nb"), "a\nb");
    }

    #[test]
    fn lone_cr_becomes_lf() {
        assert_eq!(run("a\rb"), "a\nb");
    }

    #[test]
    fn spaces_collapse() {
        assert_eq!(run("a    b\t\tc"), "a b c");
    }

    #[test]
    fn per_line_trim() {
        assert_eq!(run("  a  \n  b  "), "a\nb");
    }

    #[test]
    fn overall_trim() {
        assert_eq!(run("\n\n  hello  \n\n"), "hello");
    }

    #[test]
    fn lone_lf_preserved() {
        assert_eq!(run("a\nb"), "a\nb");
    }

    #[test]
    fn multiple_lf_preserved() {
        assert_eq!(run("a\n\nb"), "a\n\nb");
    }

    #[test]
    fn nfc_normalization() {
        // "e" + combining acute -> "é" (U+00E9)
        let input = "e\u{0301}";
        let out = run(input);
        assert_eq!(out, "\u{00e9}");
    }

    #[test]
    fn idempotent() {
        let once = run("  a   b\r\n\r\nc  ");
        let twice = run(&once);
        assert_eq!(once, twice);
    }

    #[test]
    fn byte_identical_for_identical_input() {
        let a = run("hello   world\r\nfoo");
        let b = run("hello   world\r\nfoo");
        assert_eq!(a, b);
    }

    #[test]
    fn empty_input() {
        assert_eq!(run(""), "");
    }

    #[test]
    fn whitespace_only() {
        assert_eq!(run("   \t\t\r\n  "), "");
    }

    #[test]
    fn wrong_input_count_rejected() {
        let o = TextNormalization;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn wrong_type_rejected() {
        let o = TextNormalization;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Chunk"),
            json!({"chunk_id": "c"}),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }
}