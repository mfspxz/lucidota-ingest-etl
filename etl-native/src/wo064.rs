//! WO-064 CrossChunkContext — REBUILD (Phase C).
//!
//! The stub returned literal "Subject"/"Object" markers. The rebuild
//! does real cross-chunk resolution over an ordered neighbor set:
//! for each adjacent chunk pair within a source it reports the byte
//! gap/overlap, a capitalized phrase split across the boundary, a
//! hyphen-split word, and a sentence continuing across the boundary.
//! Pure computation over the input chunks; ReadOnly, no host services
//! needed beyond the call itself.

use crate::common::{as_object, build_manifest, failed, read_op, OpSpec};
use organelle_contracts::Chunk;
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;

pub const CODON: &str = "cx";
pub const NAME: &str = "cross-chunk-context";

pub struct CrossChunkContext;

impl CrossChunkContext {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-064: resolve entities, words and sentences spanning chunk boundaries across ordered neighbor chunks.",
            &[OpSpec {
                op: "resolve",
                description: "Analyze adjacent chunk pairs for boundary-spanning entities, hyphen-split words and continued sentences.",
                ..read_op("resolve", "")
            }],
            vec![],
        )
    }
}

/// Words (alphanumeric runs) with byte spans.
fn words_with_spans(text: &str) -> Vec<(&str, usize, usize)> {
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if c.is_alphanumeric() {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            out.push((&text[s..i], s, i));
        }
    }
    if let Some(s) = start {
        out.push((&text[s..], s, text.len()));
    }
    out
}

fn is_capitalized(w: &str) -> bool {
    w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
}

fn trailing_capitalized(text: &str) -> Vec<String> {
    let words = words_with_spans(text);
    let mut run: Vec<String> = Vec::new();
    for (w, _, _) in words.iter().rev() {
        if is_capitalized(w) {
            run.push(w.to_string());
        } else {
            break;
        }
    }
    run.reverse();
    run
}

fn leading_capitalized(text: &str) -> Vec<String> {
    let mut run: Vec<String> = Vec::new();
    for (w, _, _) in words_with_spans(text) {
        if is_capitalized(w) {
            run.push(w.to_string());
        } else {
            break;
        }
    }
    run
}

fn is_terminal(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…')
}

/// Last sentence fragment of `text`: after the last terminator, or the
/// whole text when there is none. Capped to the last 500 chars.
fn last_fragment(text: &str) -> String {
    let t = text.trim();
    let frag = match t.rfind(|c| is_terminal(c)) {
        Some(i) => t[i + 1..].trim(),
        None => t,
    };
    let frag = frag.trim();
    if frag.chars().count() > 500 {
        frag.chars().skip(frag.chars().count() - 500).collect()
    } else {
        frag.to_string()
    }
}

/// First sentence fragment of `text`: up to and including the first
/// terminator, or the whole text when there is none. Capped at 500 chars.
/// Fallible (C9): `find` guarantees a char at the returned index, so the
/// error arm is unreachable in practice — but a violated invariant is a
/// typed error, never a panic.
fn first_fragment(text: &str) -> Result<String, OrganelleError> {
    let t = text.trim();
    let frag = match t.find(|c| is_terminal(c)) {
        Some(i) => {
            let first = t[i..].chars().next().ok_or_else(|| {
                failed("cx.resolve: first_fragment: no char at terminator index")
            })?;
            let end = i + first.len_utf8();
            t[..end].trim()
        }
        None => t,
    };
    Ok(if frag.chars().count() > 500 {
        frag.chars().take(500).collect()
    } else {
        frag.to_string()
    })
}

fn analyze_pair(a: &Chunk, b: &Chunk) -> Result<Value, OrganelleError> {
    let (_a_start, a_end) = a.byte_range;
    let (b_start, _b_end) = b.byte_range;
    let gap = b_start.saturating_sub(a_end) as i64;
    let overlap = a_end.saturating_sub(b_start) as i64;

    // Split capitalized phrase: trailing capitalized run of `a` +
    // leading capitalized run of `b`.
    let split_entity = {
        let trail = trailing_capitalized(&a.text);
        let lead = leading_capitalized(&b.text);
        if !trail.is_empty() && !lead.is_empty() {
            let mut parts = trail;
            parts.extend(lead);
            Some(parts.join(" "))
        } else {
            None
        }
    };

    // Hyphen-split word: `a` ends with '-' and `b` starts lowercase.
    let split_word = {
        let a_trim = a.text.trim_end();
        let b_trim = b.text.trim_start();
        let b_first = b_trim.chars().next().unwrap_or(' ');
        if a_trim.ends_with('-') && b_first.is_lowercase() {
            let a_frag = a_trim[..a_trim.len() - 1]
                .rsplit(|c: char| c.is_whitespace())
                .next()
                .unwrap_or("");
            let b_word = words_with_spans(b_trim)
                .first()
                .map(|w| w.0)
                .unwrap_or("");
            if !a_frag.is_empty() && !b_word.is_empty() {
                Some(format!("{a_frag}{b_word}"))
            } else {
                None
            }
        } else {
            None
        }
    };

    // Continued sentence: `a` ends mid-sentence and `b` starts lowercase.
    let (split_sentence, continued_sentence) = {
        let a_trim = a.text.trim_end();
        let b_trim = b.text.trim_start();
        let a_last = a_trim.chars().last();
        let b_first = b_trim.chars().next();
        let mid_sentence = match a_last {
            Some(c) => !is_terminal(c) && c != '"' && c != '”' && c != ')' && c != ']',
            None => false,
        };
        let continues = mid_sentence && b_first.map(|c| c.is_lowercase()).unwrap_or(false);
        if continues {
            (
                true,
                Some(format!(
                    "{} {}",
                    last_fragment(&a.text),
                    first_fragment(&b.text)?
                )),
            )
        } else {
            (false, None)
        }
    };

    Ok(serde_json::json!({
        "source_id": a.source_id,
        "chunk_a": a.chunk_id,
        "chunk_b": b.chunk_id,
        "gap_bytes": gap,
        "overlap_bytes": overlap,
        "split_sentence": split_sentence,
        "continued_sentence": continued_sentence,
        "split_entity": split_entity,
        "split_word": split_word,
    }))
}

fn resolve(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "cx.resolve")?;
    let raw = obj
        .get("chunks")
        .and_then(|v| v.as_array())
        .ok_or_else(|| failed("cx.resolve: missing or non-array field \"chunks\""))?;
    let mut chunks: Vec<Chunk> = Vec::with_capacity(raw.len());
    for (i, c) in raw.iter().enumerate() {
        chunks.push(serde_json::from_value(c.clone()).map_err(|e| {
            failed(format!("cx.resolve: chunks[{i}] is not a Chunk: {e}"))
        })?);
    }
    // Order neighbors by source, then by start offset.
    chunks.sort_by(|x, y| {
        x.source_id
            .cmp(&y.source_id)
            .then(x.byte_range.0.cmp(&y.byte_range.0))
    });
    let mut resolutions = Vec::new();
    for pair in chunks.windows(2) {
        if pair[0].source_id != pair[1].source_id {
            continue;
        }
        resolutions.push(analyze_pair(&pair[0], &pair[1])?);
    }
    let boundary_count = resolutions.len();
    Ok(serde_json::json!({
        "chunk_count": chunks.len(),
        "boundary_count": boundary_count,
        "resolutions": resolutions,
    }))
}

impl Organelle for CrossChunkContext {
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
            "resolve" => resolve(&input),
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
    use organelle_contracts::Chunk;
    use std::sync::Arc;

    fn chunk(id: &str, source: &str, text: &str, start: usize, end: usize) -> Value {
        serde_json::to_value(Chunk {
            chunk_id: id.into(),
            source_id: source.into(),
            text: text.into(),
            byte_range: (start, end),
            chunk_size: 2000,
        })
        .unwrap()
    }

    fn call(chunks: Vec<Value>) -> Value {
        let (host, dir) = test_host("wo064");
        host.register(Arc::new(CrossChunkContext)).unwrap();
        let out = host
            .call(&flow_ctx(), CODON, "resolve", serde_json::json!({"chunks": chunks}))
            .expect("resolve")
            .output;
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&CrossChunkContext::manifest());
    }

    #[test]
    fn split_capitalized_phrase_detected() {
        let out = call(vec![
            chunk("c1", "s1", "He lives in New", 0, 15),
            chunk("c2", "s1", "York City now.", 15, 29),
        ]);
        assert_eq!(out["boundary_count"], 1);
        assert_eq!(out["resolutions"][0]["split_entity"], "New York City");
        assert_eq!(out["resolutions"][0]["gap_bytes"], 0);
    }

    #[test]
    fn continued_sentence_with_multibyte_text_does_not_split_chars() {
        // C9: first_fragment walks chars past a multi-byte prefix; the
        // continued sentence must keep the multi-byte chars intact.
        let out = call(vec![
            chunk("c1", "s1", "Le café au lait est", 0, 20),
            chunk("c2", "s1", "délicieux. Ensuite.", 20, 39),
        ]);
        assert_eq!(out["boundary_count"], 1);
        assert_eq!(out["resolutions"][0]["split_sentence"], true);
        assert_eq!(
            out["resolutions"][0]["continued_sentence"],
            "Le café au lait est délicieux."
        );
    }

    #[test]
    fn hyphen_split_word_detected() {
        let out = call(vec![
            chunk("c1", "s1", "The well-", 0, 9),
            chunk("c2", "s1", "known fact.", 9, 21),
        ]);
        assert_eq!(out["resolutions"][0]["split_word"], "wellknown");
    }

    #[test]
    fn continued_sentence_detected() {
        let out = call(vec![
            chunk("c1", "s1", "The quick brown fox", 0, 19),
            chunk("c2", "s1", "jumps over the dog.", 19, 38),
        ]);
        assert_eq!(out["resolutions"][0]["split_sentence"], true);
        assert_eq!(
            out["resolutions"][0]["continued_sentence"],
            "The quick brown fox jumps over the dog."
        );
    }

    #[test]
    fn clean_split_has_no_findings() {
        let out = call(vec![
            chunk("c1", "s1", "First sentence.", 0, 15),
            chunk("c2", "s1", "Second sentence.", 15, 31),
        ]);
        let r = &out["resolutions"][0];
        assert_eq!(r["split_sentence"], false);
        assert!(r["split_entity"].is_null());
        assert!(r["split_word"].is_null());
    }

    #[test]
    fn overlap_reported_and_cross_source_pairs_skipped() {
        let out = call(vec![
            chunk("c1", "s1", "aaa bbb", 0, 7),
            chunk("c2", "s1", "bbb ccc", 4, 11),
            chunk("c3", "s2", "other doc", 0, 9),
        ]);
        assert_eq!(out["boundary_count"], 1);
        assert_eq!(out["resolutions"][0]["overlap_bytes"], 3);
        assert_eq!(out["chunk_count"], 3);
    }

    #[test]
    fn unknown_op_rejected_by_host() {
        let (host, dir) = test_host("wo064bad");
        host.register(Arc::new(CrossChunkContext)).unwrap();
        let err = host.call(&flow_ctx(), CODON, "nope", serde_json::json!({}));
        assert!(err.is_err());
        cleanup(&dir);
    }
}
