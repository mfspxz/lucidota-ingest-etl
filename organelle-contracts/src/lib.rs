//! Shared typed intermediate values for the production ETL pipeline.
//!
//! Integration programme §3 (ORGANELLE_INTEGRATION_PROGRAMME.md). Every
//! pipeline stage outputs one of these types; a wire from unit A to unit B
//! exists iff A's declared output TypeRef equals B's declared input
//! TypeRef, by name. No stage outputs its own struct name.
//!
//! Every type is Serialize + Deserialize and carries its own stable
//! identity: sha256 of canonical JSON (D1). For struct serialization,
//! serde emits fields in declaration order, so `serde_json::to_string`
//! is deterministic for these types and `stable_id` is stable across
//! runs. (Full WO-011 canonicalization — NFC, map key sorting — applies
//! to arbitrary JSON values and lives in the proof ledger's canon.rs;
//! these structs never carry unordered maps.)

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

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

/// Stable identity (D1): sha256 of the canonical JSON serialization.
/// Deterministic across runs for these types (serde field order is
/// declaration order). Never use a salted or process-seeded hash.
pub fn stable_id<T: Serialize>(value: &T) -> String {
    let json = serde_json::to_string(value).expect("contracts types serialize");
    let mut h = Sha256::new();
    h.update(json.as_bytes());
    format!("{:x}", h.finalize())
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
