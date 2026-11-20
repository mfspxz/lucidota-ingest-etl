//! Batch version-tag policy for the LanceDB mirror (CHIMNEY 10/10
//! Wave E, E3).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e3-lancedb`, unit u1 `LanceTagPolicy` (assembly direct
//! test 29 passed / 0 failed, job-verified). The organelle membrane
//! (`Organelle` impl, name `lance-tag-policy`) lives in that job's
//! assembly; this module is the pure policy the store actually
//! calls, so the tag name a batch writes and the tag name the
//! policy validates can never drift apart.
//!
//! Semantics (vendored verbatim from the unit): `tag_name` is
//! LENIENT — it never errors, an empty run id becomes `"run"` —
//! while [`validate_tag`] is STRICT — an empty run id is an error.
//! The store calls `validate_tag` at load time and `tag_name`
//! only for already-validated tags ([`BatchTag::tag_name`](crate::store::BatchTag::tag_name)).

/// Max run-id characters kept in a tag name (the rest is dropped).
pub const MAX_RUN_ID_CHARS: usize = 100;

/// Sanity cap on dims: far above any provider model (max 3072) and
/// far below `i32::MAX`, so the `usize` → `i32` conversion for the
/// Arrow schema can never fail on a validated value.
pub const MAX_DIMS: usize = 1_000_000;

/// Tag-policy failures. B3: every variant carries a `Fix:` line in
/// its Display and a matching [`TagPolicyError::suggestion`].
#[derive(Debug, thiserror::Error)]
pub enum TagPolicyError {
    #[error("run id is empty after trimming: a batch version tag needs a non-empty run id Fix: pass the loader run id (e.g. load-<hex>)")]
    EmptyRunId,
    #[error("invalid dims {dims} for the LanceDB mirror (must be 1..={max}) Fix: pass the model dims from the provider table (e.g. 1024 for mistral-embed)")]
    InvalidDims { dims: usize, max: usize },
}

impl TagPolicyError {
    /// Concrete next action for the user (B3).
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            TagPolicyError::EmptyRunId => "pass the loader run id (e.g. load-<hex>)",
            TagPolicyError::InvalidDims { .. } => {
                "pass the model dims from the provider table (e.g. 1024 for mistral-embed)"
            }
        })
    }
}

/// The native LanceDB version-tag name for a batch:
/// `{run_id}-b{batch_index}`, sanitized to tag-safe characters
/// (`[A-Za-z0-9._-]`, anything else becomes `-`, run id capped at
/// 100 chars). Lenient: never errors; an empty run id becomes
/// `"run"`.
pub fn tag_name(run_id: &str, batch_index: u64) -> String {
    let mut run = String::with_capacity(run_id.len());
    for c in run_id.chars().take(MAX_RUN_ID_CHARS) {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
            run.push(c);
        } else {
            run.push('-');
        }
    }
    if run.is_empty() {
        run.push_str("run");
    }
    format!("{run}-b{batch_index}")
}

/// Strict validation for a batch tag: non-empty run id, dims in
/// `1..=MAX_DIMS`. The store calls this at load time; see the
/// module docs for why `tag_name` stays lenient.
pub fn validate_tag(run_id: &str, batch_index: u64, dims: usize) -> Result<(), TagPolicyError> {
    if run_id.trim().is_empty() {
        return Err(TagPolicyError::EmptyRunId);
    }
    let _ = batch_index;
    if dims == 0 || dims > MAX_DIMS {
        return Err(TagPolicyError::InvalidDims {
            dims,
            max: MAX_DIMS,
        });
    }
    Ok(())
}

/// Parse a tag name back into `(run_id, batch_index)`. Splits at
/// the LAST `"-b"`; the run part is returned verbatim (the
/// sanitized form, not the pre-sanitize id). A name with no `"-b"`,
/// an empty run part, or a non-numeric suffix returns `None`.
pub fn parse_tag_name(name: &str) -> Option<(String, u64)> {
    let idx = name.rfind("-b")?;
    let (run, num) = name.split_at(idx);
    let num: u64 = num[2..].parse().ok()?;
    if run.is_empty() {
        return None;
    }
    Some((run.to_string(), num))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tag_name_sanitizes() {
        assert_eq!(tag_name("load-xyz", 3), "load-xyz-b3");
        assert_eq!(
            tag_name("weird/run:id with spaces", 3),
            "weird-run-id-with-spaces-b3"
        );
    }

    #[test]
    fn tag_name_empty_run_id_is_run() {
        assert_eq!(tag_name("", 3), "run-b3");
    }

    #[test]
    fn tag_name_caps_run_id_at_100_chars() {
        let long: String = "a".repeat(150);
        let name = tag_name(&long, 5);
        let (run, idx) = parse_tag_name(&name).unwrap();
        assert_eq!(run.len(), 100);
        assert_eq!(idx, 5);
    }

    #[test]
    fn validate_accepts_real_tags() {
        assert!(validate_tag("load-aaaa", 0, 1024).is_ok());
        assert!(validate_tag("load-bbbb", 7, 4).is_ok());
    }

    #[test]
    fn validate_rejects_empty_run_id() {
        assert!(matches!(
            validate_tag("", 0, 4),
            Err(TagPolicyError::EmptyRunId)
        ));
        assert!(matches!(
            validate_tag("   ", 0, 4),
            Err(TagPolicyError::EmptyRunId)
        ));
    }

    #[test]
    fn validate_rejects_bad_dims() {
        assert!(matches!(
            validate_tag("load-aaaa", 0, 0),
            Err(TagPolicyError::InvalidDims { .. })
        ));
        assert!(matches!(
            validate_tag("load-aaaa", 0, 1_000_001),
            Err(TagPolicyError::InvalidDims { .. })
        ));
    }

    #[test]
    fn parse_round_trip() {
        assert_eq!(
            parse_tag_name(&tag_name("load-xyz", 3)),
            Some(("load-xyz".to_string(), 3))
        );
        assert_eq!(
            parse_tag_name(&tag_name("weird/run:id", 7)),
            Some(("weird-run-id".to_string(), 7))
        );
    }

    #[test]
    fn parse_rejects_garbage() {
        assert!(parse_tag_name("no-suffix").is_none());
        assert!(parse_tag_name("run-b").is_none());
        assert!(parse_tag_name("run-bX").is_none());
        assert!(parse_tag_name("-b3").is_none());
    }

    #[test]
    fn error_fix_lines() {
        let variants = [
            TagPolicyError::EmptyRunId,
            TagPolicyError::InvalidDims {
                dims: 0,
                max: MAX_DIMS,
            },
        ];
        for v in &variants {
            let display = format!("{v}");
            assert!(display.contains("Fix: "), "missing Fix: in {display}");
            let suggestion = v.suggestion().expect("suggestion");
            assert!(!suggestion.is_empty());
            assert!(display.contains(suggestion), "suggestion not in display");
        }
    }
}
