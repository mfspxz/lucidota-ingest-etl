//! Shared typed intermediate values for the production ETL pipeline.
//!
//! Integration programme §3 (ORGANELLE_INTEGRATION_PROGRAMME.md). Every
//! pipeline stage outputs one of these types; a wire from unit A to unit B
//! exists iff A's declared output TypeRef equals B's declared input
//! TypeRef, by name. No stage outputs its own struct name.
//!
//! Every type is Serialize + Deserialize and carries its own stable
//! identity: sha256 of the DECLARATION-ORDER JSON serialization (D1).
//! For struct serialization, serde emits fields in declaration order,
//! so `serde_json::to_string` is deterministic for these types and
//! `stable_id` is stable across runs. NOTE (D4 fix, 2026-11-20): this
//! is NOT canonical JSON — the old doc comment claimed "canonical JSON"
//! while the code hashed declaration order. The canonical form (LCJ-1:
//! keys sorted, no floats, i64 integers) is [`stable_id_lcj1`]; both
//! are published during the M8c dual-publish window via
//! [`dual_stable_id`]. `stable_id` values NEVER change (history is
//! never rewritten); new code that needs cross-implementation hash
//! identity should use `stable_id_lcj1`.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fmt;

/// In-repo bomb-defence floor: explicit JSON depth + byte limits
/// every stage's parse path enforces (CHIMNEY 10/10 Wave C, item C4).
pub mod limits;

/// Ternary epistemic state (D2): every claim is proven, claimed, or
/// unknown — never binary, never guessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Proven,
    Claimed,
    Unknown,
}

/// Batch lifecycle stage (krx-etl RunManifest model).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Staged,
    Validated,
    Published,
    Quarantined,
}

/// One mention of an entity inside a chunk's text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityMention {
    pub text: String,
    /// Byte offsets into the chunk text, half-open [start, end).
    pub span: (usize, usize),
    /// Canonical entity id once resolved; None while the mention is
    /// still unlinked.
    pub entity_id: Option<String>,
}

/// A pointer back to the exact source text a claim rests on (WO-073).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceAnchor {
    pub source_id: String,
    pub chunk_id: String,
    /// Byte offsets into the chunk text, half-open [start, end).
    pub span: (usize, usize),
}

/// A discovered source, landed and content-addressed. %global:SourceDoc
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceDoc {
    /// sha256 of canonical source identity (WO-012).
    pub source_id: String,
    /// Normalized URI (MANIFEST DEDUP rule: trailing slash stripped,
    /// host case-folded).
    pub uri: String,
    /// sha256 of raw bytes.
    pub content_hash: String,
    /// CAS path (ref-file-cas).
    pub landed_path: String,
    /// Bitemporal transaction time (unix seconds).
    pub discovered_at: i64,
}

/// A parsed document: detected format + normalized text. %global:ParsedDoc
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedDoc {
    pub source_id: String,
    /// Detected format (WO-051).
    pub format: String,
    /// Normalized text (WO-053).
    pub text: String,
    /// Sticker features (WO-072).
    pub metadata: Value,
    /// Parser + version (WO-050/071).
    pub parser_id: String,
}

/// One chunk of a parsed document. %global:Chunk
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Chunk {
    /// sha256 of canonical chunk (WO-061).
    pub chunk_id: String,
    pub source_id: String,
    pub text: String,
    /// Source byte offsets, half-open [start, end) (WO-062).
    pub byte_range: (usize, usize),
    /// D8 chunk-size contract.
    pub chunk_size: usize,
}

/// The extraction result for one chunk. %global:Extraction
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Extraction {
    pub extraction_id: String,
    pub chunk_id: String,
    pub entities: Vec<EntityMention>,
    pub triples: Vec<Triple>,
    /// Extractor + version.
    pub extractor_id: String,
    /// Evidence anchors (WO-073).
    pub evidence: Vec<EvidenceAnchor>,
}

/// A resolved entity with its canonical name and aliases. %global:Entity
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entity {
    /// Canonical id (WO-084).
    pub entity_id: String,
    pub canonical_name: String,
    /// D10: an alias case-insensitively equal to the canonical name
    /// is NOT a new alias and must never appear here.
    pub aliases: Vec<String>,
    pub merged_from: Vec<String>,
}

/// One typed triple with ternary state and half-open validity.
/// %global:Triple
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Triple {
    pub subject: String,
    pub verb: String,
    pub object: String,
    /// Proven / claimed / unknown (D2).
    pub state: State,
    /// Half-open validity interval [valid_from, valid_to) (D17).
    pub valid_from: i64,
    pub valid_to: i64,
    pub provenance: Vec<EvidenceAnchor>,
}

/// An embedding for one chunk. %global:Embedding
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embedding {
    pub chunk_id: String,
    /// (model revision, provider identity, request config, content
    /// hash) — the D21 reproducibility boundary. Byte-identical vectors
    /// are NOT claimed unless the inference engine guarantees them.
    pub vector_id: String,
    pub dimensions: usize,
    /// Never stored for quarantine records (D9).
    pub vector: Vec<f32>,
}

/// A staged batch of pipeline output. %global:Batch
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Batch {
    pub batch_id: String,
    pub stage: Stage,
    /// krx-etl RunManifest model.
    pub manifest_hash: String,
    pub receipt_chain_head: String,
}

/// A `stable_id` serialization failure: clean, typed, never a panic
/// (CHIMNEY 10/10 C9). Unreachable for the contract types (structs of
/// strings/numbers/vecs serialize infallibly) — only a custom
/// `Serialize` impl that errors can produce it. Hand-rolled Display +
/// suggestion like [`limits::JsonLimitError`] (this crate has no
/// thiserror dependency, and C9 adds none).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StableIdError {
    Serialize(String),
}

impl fmt::Display for StableIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StableIdError::Serialize(detail) => {
                write!(f, "cannot serialize value for stable_id: {detail}")?
            }
        }
        if let Some(s) = self.suggestion() {
            write!(f, " Fix: {s}")?;
        }
        Ok(())
    }
}

impl std::error::Error for StableIdError {}

impl StableIdError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            StableIdError::Serialize(_) => "pass a value whose Serialize impl cannot fail (contract types, strings, numbers, JSON values); check a custom Serialize impl for the failing field",
        })
    }
}

fn sha256_hex_str(s: &str) -> String {
    let mut h = Sha256::new();
    h.update(s.as_bytes());
    format!("{:x}", h.finalize())
}

/// Sentinel for the `stable_id` / `stable_id_lcj1` serialize-error
/// fallback (D2 fix, 2026-11-20). The old fallback was sha256("") —
/// the id of the EMPTY STRING, a real value — so any two failing
/// values collided with each other AND with "". The sentinel is the
/// bare string `lucidota:stable-id-serialize-error` (no quotes): no
/// JSON serialization of any value equals those bytes, so the
/// fallback hash 5cf27d09… can never collide with a real content id.
pub const STABLE_ID_ERROR_SENTINEL: &str = "lucidota:stable-id-serialize-error";

/// Stable identity (D1): sha256 of the DECLARATION-ORDER JSON
/// serialization. Deterministic across runs for these types (serde
/// field order is declaration order). Never use a salted or
/// process-seeded hash. For the canonical-JSON (LCJ-1) form, see
/// [`stable_id_lcj1`].
///
/// The fallible form: returns the typed [`StableIdError`] when the
/// value's `Serialize` impl fails. Workspace callers on the run path
/// use this; the assemblies (generated code) keep calling the
/// infallible [`stable_id`] wrapper.
pub fn try_stable_id<T: Serialize>(value: &T) -> Result<String, StableIdError> {
    let json = serde_json::to_string(value).map_err(|e| StableIdError::Serialize(e.to_string()))?;
    Ok(sha256_hex_str(&json))
}

/// Stable identity (D1), infallible wrapper over [`try_stable_id`].
/// Serialization of the contract types (and every caller type: strings,
/// tuples, JSON values) cannot fail, so the fallback is unreachable for
/// all current callers; it exists only so this helper can never panic
/// (C9: the old `.expect()` here is gone). The fallback is the sha256
/// of [`STABLE_ID_ERROR_SENTINEL`], NOT sha256("") (D2 fix: the empty
/// string is a real value and must keep its own id). New code that
/// needs the failure signalled should call `try_stable_id`.
pub fn stable_id<T: Serialize>(value: &T) -> String {
    try_stable_id(value).unwrap_or_else(|_| sha256_hex_str(STABLE_ID_ERROR_SENTINEL))
}

/// Recursively canonicalize a `serde_json::Value` for LCJ-1 (M8c):
/// objects rebuilt with keys sorted by UTF-8 byte order (serde_json
/// Map is BTreeMap-backed), arrays recurse preserving order, floats
/// rejected, integers must fit i64.
fn canonical_value(v: &Value) -> Result<Value, StableIdError> {
    match v {
        Value::Object(m) => {
            let mut sorted = serde_json::Map::new();
            for (k, val) in m {
                sorted.insert(k.clone(), canonical_value(val)?);
            }
            Ok(Value::Object(sorted))
        }
        Value::Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                out.push(canonical_value(x)?);
            }
            Ok(Value::Array(out))
        }
        Value::Number(n) => {
            if n.is_f64() {
                Err(StableIdError::Serialize(
                    "canonical: floats are not permitted".to_string(),
                ))
            } else if n.as_i64().is_none() {
                Err(StableIdError::Serialize(
                    "canonical: integer outside i64 interop range".to_string(),
                ))
            } else {
                Ok(v.clone())
            }
        }
        _ => Ok(v.clone()),
    }
}

/// Serialize `value` to canonical JSON (LCJ-1): keys sorted by UTF-8
/// byte order recursively, compact separators, UTF-8 raw, no floats,
/// integers in i64 range.
pub fn canonical_json<T: Serialize>(value: &T) -> Result<String, StableIdError> {
    let val = serde_json::to_value(value).map_err(|e| StableIdError::Serialize(e.to_string()))?;
    let canon = canonical_value(&val)?;
    serde_json::to_string(&canon).map_err(|e| StableIdError::Serialize(e.to_string()))
}

/// LCJ-1 stable identity (M8c): sha256 of the canonical JSON
/// serialization. The fallible form; returns [`StableIdError`] when
/// serialization or canonicalization fails.
pub fn try_stable_id_lcj1<T: Serialize>(value: &T) -> Result<String, StableIdError> {
    let json = canonical_json(value)?;
    Ok(sha256_hex_str(&json))
}

/// LCJ-1 stable identity, infallible wrapper over
/// [`try_stable_id_lcj1`] with the same sentinel fallback as
/// [`stable_id`].
pub fn stable_id_lcj1<T: Serialize>(value: &T) -> String {
    try_stable_id_lcj1(value).unwrap_or_else(|_| sha256_hex_str(STABLE_ID_ERROR_SENTINEL))
}

/// Dual-publish helper (M8c window): (legacy declaration-order id,
/// LCJ-1 canonical id). Publish both until the cutover record lands.
pub fn dual_stable_id<T: Serialize>(value: &T) -> (String, String) {
    (stable_id(value), stable_id_lcj1(value))
}

/// The eight contract TypeRef names, in pipeline order. The factory's
/// TYPES lines reference these as `%global:<name>`.
pub const CONTRACT_TYPES: [&str; 8] = [
    "SourceDoc",
    "ParsedDoc",
    "Chunk",
    "Extraction",
    "Entity",
    "Triple",
    "Embedding",
    "Batch",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor() -> EvidenceAnchor {
        EvidenceAnchor {
            source_id: "s1".into(),
            chunk_id: "c1".into(),
            span: (0, 5),
        }
    }

    #[test]
    fn source_doc_round_trip() {
        let d = SourceDoc {
            source_id: "abc".into(),
            uri: "file:///x.md".into(),
            content_hash: "def".into(),
            landed_path: "cas/def".into(),
            discovered_at: 1_763_000_000,
        };
        let json = serde_json::to_string(&d).unwrap();
        let back: SourceDoc = serde_json::from_str(&json).unwrap();
        assert_eq!(d, back);
    }

    #[test]
    fn parsed_doc_round_trip() {
        let d = ParsedDoc {
            source_id: "s1".into(),
            format: "markdown".into(),
            text: "hello".into(),
            metadata: serde_json::json!({"stickers": ["a"]}),
            parser_id: "md/1.0".into(),
        };
        let json = serde_json::to_string(&d).unwrap();
        assert_eq!(d, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn chunk_round_trip() {
        let c = Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (0, 5),
            chunk_size: 2000,
        };
        let json = serde_json::to_string(&c).unwrap();
        assert_eq!(c, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn extraction_round_trip() {
        let e = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: vec![EntityMention {
                text: "Zack".into(),
                span: (0, 4),
                entity_id: None,
            }],
            triples: vec![Triple {
                subject: "Zack".into(),
                verb: "owns".into(),
                object: "trike".into(),
                state: State::Claimed,
                valid_from: 0,
                valid_to: i64::MAX,
                provenance: vec![anchor()],
            }],
            extractor_id: "rules/1.0".into(),
            evidence: vec![anchor()],
        };
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(e, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn entity_round_trip() {
        let e = Entity {
            entity_id: "ent1".into(),
            canonical_name: "Zack".into(),
            aliases: vec!["Zachary".into()],
            merged_from: vec!["m1".into()],
        };
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(e, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn triple_round_trip() {
        let t = Triple {
            subject: "a".into(),
            verb: "b".into(),
            object: "c".into(),
            state: State::Unknown,
            valid_from: 10,
            valid_to: 20,
            provenance: vec![],
        };
        let json = serde_json::to_string(&t).unwrap();
        assert_eq!(t, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn embedding_round_trip() {
        let e = Embedding {
            chunk_id: "c1".into(),
            vector_id: "nemotron-3.5-embed-1b/nvidia/passage/float32:abc".into(),
            dimensions: 3,
            vector: vec![0.1, 0.2, 0.3],
        };
        let json = serde_json::to_string(&e).unwrap();
        assert_eq!(e, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn batch_round_trip() {
        let b = Batch {
            batch_id: "b1".into(),
            stage: Stage::Staged,
            manifest_hash: "mh".into(),
            receipt_chain_head: "rh".into(),
        };
        let json = serde_json::to_string(&b).unwrap();
        assert_eq!(b, serde_json::from_str(&json).unwrap());
    }

    #[test]
    fn stable_id_deterministic_and_sensitive() {
        let a = Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (0, 5),
            chunk_size: 2000,
        };
        let b = a.clone();
        let mut c = a.clone();
        c.text = "hellx".into();
        assert_eq!(stable_id(&a), stable_id(&b));
        assert_ne!(stable_id(&a), stable_id(&c));
        assert_eq!(stable_id(&a).len(), 64);
    }

    /// A Serialize impl that always errors: the only way to reach the
    /// stable_id failure path (contract types serialize infallibly).
    struct FailingSerialize;

    impl Serialize for FailingSerialize {
        fn serialize<S: serde::Serializer>(&self, _s: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("boom"))
        }
    }

    #[test]
    fn try_stable_id_matches_stable_id_on_success() {
        let a = Chunk {
            chunk_id: "c1".into(),
            source_id: "s1".into(),
            text: "hello".into(),
            byte_range: (0, 5),
            chunk_size: 2000,
        };
        assert_eq!(try_stable_id(&a).unwrap(), stable_id(&a));
    }

    #[test]
    fn try_stable_id_failure_is_a_typed_error_with_fix() {
        let e = try_stable_id(&FailingSerialize).unwrap_err();
        let shown = e.to_string();
        assert!(shown.contains("boom"), "{shown}");
        assert!(shown.contains("Fix: "), "{shown}");
        assert!(
            e.suggestion().is_some_and(|s| !s.is_empty()),
            "{e:?} has no suggestion"
        );
    }

    #[test]
    fn stable_id_never_panics_on_unserializable_value() {
        // Fallback is the sha256 of the error sentinel (D2 fix) —
        // deterministic, unreachable for contract types (C9), and NOT
        // sha256(""): the empty string is a real value and keeps its
        // own id.
        assert_eq!(
            stable_id(&FailingSerialize),
            "5cf27d09afad78e073cb0bb256184d5492a77ac6e5a06903ecc12d5a1b9e7c2e"
        );
    }

    #[test]
    fn stable_id_values_unchanged() {
        // M7 convergence must not change any stored stable_id.
        let doc = SourceDoc {
            source_id: "abc".into(),
            uri: "file:///x.md".into(),
            content_hash: "def".into(),
            landed_path: "cas/def".into(),
            discovered_at: 1_763_000_000,
        };
        assert_eq!(
            stable_id(&doc),
            "53702ec1e43cea9e39b2f9e7edf18434e8d34ea0d1b3cdea185d86281490a00d"
        );
        assert_eq!(try_stable_id(&doc).unwrap(), stable_id(&doc));
    }

    #[test]
    fn stable_id_lcj1_sorted() {
        let doc = SourceDoc {
            source_id: "abc".into(),
            uri: "file:///x.md".into(),
            content_hash: "def".into(),
            landed_path: "cas/def".into(),
            discovered_at: 1_763_000_000,
        };
        assert_eq!(
            stable_id_lcj1(&doc),
            "4637548b3d88973d8e2d747e3db2b2a7bbbe97fcafce393d829e498f00f35230"
        );
        assert_eq!(
            canonical_json(&doc).unwrap(),
            "{\"content_hash\":\"def\",\"discovered_at\":1763000000,\"landed_path\":\"cas/def\",\"source_id\":\"abc\",\"uri\":\"file:///x.md\"}"
        );
    }

    #[test]
    fn dual_stable_id_agrees_when_sorted() {
        // A tuple serializes as a JSON array — order-insensitive, so
        // legacy and LCJ-1 agree.
        let (legacy, lcj1) = dual_stable_id(&("a", 1));
        assert_eq!(legacy, lcj1);
    }

    #[test]
    fn d2_sentinel_no_collision() {
        let sentinel = "5cf27d09afad78e073cb0bb256184d5492a77ac6e5a06903ecc12d5a1b9e7c2e";
        let empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        assert_eq!(stable_id(&FailingSerialize), sentinel);
        assert_ne!(stable_id(&FailingSerialize), empty);
        assert!(try_stable_id(&FailingSerialize).is_err());
        assert_eq!(stable_id_lcj1(&FailingSerialize), sentinel);
    }

    #[test]
    fn lcj1_rejects_floats() {
        let val = serde_json::json!({"x": 1.5});
        assert!(try_stable_id_lcj1(&val).is_err());
    }

    #[test]
    fn state_and_stage_serde() {
        assert_eq!(
            serde_json::to_string(&State::Proven).unwrap(),
            "\"proven\""
        );
        assert_eq!(
            serde_json::to_string(&Stage::Quarantined).unwrap(),
            "\"quarantined\""
        );
    }

    #[test]
    fn contract_types_are_eight() {
        assert_eq!(CONTRACT_TYPES.len(), 8);
        assert_eq!(CONTRACT_TYPES[0], "SourceDoc");
        assert_eq!(CONTRACT_TYPES[7], "Batch");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_stable_id_errors() -> Vec<StableIdError> {
        vec![StableIdError::Serialize("boom".to_string())]
    }

    #[test]
    fn stable_id_error_suggestion_present() {
        for e in all_stable_id_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn stable_id_error_display_has_fix() {
        for e in all_stable_id_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
