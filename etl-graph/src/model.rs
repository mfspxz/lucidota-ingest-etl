//! Entity / edge record shapes for the graph store.
//!
//! These mirror the etl-schema contracts exactly:
//!
//! - [`Entity`] — `entity-v1.yaml` (`chimney.entity` v1.0.0): one
//!   extracted entity, as emitted by GraphStage into
//!   `entities.jsonl`.
//! - [`Edge`] — `edge-v1.yaml` (`chimney.edge` v1.0.0): one
//!   co-occurrence edge, as emitted by GraphStage into
//!   `edges.jsonl`. Edges are undirected: `a <= b` by entity_id.
//!
//! [`EntityState`] is the ternary state from the Krampus manual
//! (proven / claimed / unknown). It is NOT part of either contract:
//! contract-loaded records carry no state (`Edge::state` is `None`,
//! meaning "state not established"). The eval fixture sets state
//! explicitly to exercise state-filtered traversal (R5 §1: "proven-only
//! 2-hop neighbourhood of entity X is one query"), and a future lane
//! may promote state into the contracts — the store already persists
//! it as a nullable column/property.

use serde::{Deserialize, Serialize};

use crate::error::GraphError;

/// Ternary epistemic state (Krampus manual): proven (official record
/// / direct admission), claimed (observed, single-source,
/// uncorroborated), unknown (absence / not-yet-established). Serialised
/// lowercase, matching the Cypher/SQLite string form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EntityState {
    Proven,
    Claimed,
    Unknown,
}

impl EntityState {
    /// The stored string form: `"proven"`, `"claimed"`, `"unknown"`.
    pub fn as_str(self) -> &'static str {
        match self {
            EntityState::Proven => "proven",
            EntityState::Claimed => "claimed",
            EntityState::Unknown => "unknown",
        }
    }

    /// Parse the stored string form. Anything else is `None` — an
    /// unknown state string is never coerced into a known state.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "proven" => Some(EntityState::Proven),
            "claimed" => Some(EntityState::Claimed),
            "unknown" => Some(EntityState::Unknown),
            _ => None,
        }
    }
}

impl std::fmt::Display for EntityState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One extracted entity (`entity` contract v1.0.0).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entity {
    /// `sha256_hex('entity' || 0x00 || kind || 0x00 || value)`.
    pub entity_id: String,
    /// Scanner name (email/url/uuid/ipv4/date/hexhash/semver/filepath).
    pub entity_kind: String,
    /// The extracted value, verbatim from the chunk text.
    pub value: String,
    /// Chunk the entity was extracted from.
    pub chunk_id: String,
    /// Corpus the chunk belongs to.
    pub corpus: String,
}

impl Entity {
    /// Parse an entity payload (the `payload` of one chained-JSONL
    /// line of `entities.jsonl`). The payload must already have passed
    /// the entity contract; this checks the `kind` tag and extracts
    /// the fields, failing closed on a wrong-typed field.
    pub fn from_payload(
        payload: &serde_json::Value,
        path: &str,
        line: usize,
    ) -> Result<Self, GraphError> {
        let kind = req_str(payload, "kind", path, line, "entity")?;
        if kind != "entity" {
            return Err(GraphError::Record {
                path: path.to_string(),
                line,
                record: payload
                    .get("entity_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?")
                    .to_string(),
                detail: format!("expected kind \"entity\", found \"{kind}\""),
            });
        }
        Ok(Entity {
            entity_id: req_str(payload, "entity_id", path, line, "entity")?.to_string(),
            entity_kind: req_str(payload, "entity_kind", path, line, "entity")?.to_string(),
            value: req_str(payload, "value", path, line, "entity")?.to_string(),
            chunk_id: req_str(payload, "chunk_id", path, line, "entity")?.to_string(),
            corpus: req_str(payload, "corpus", path, line, "entity")?.to_string(),
        })
    }

    /// Serialise back to the contract payload shape (used by the
    /// fixture writer; production payloads come from GraphStage).
    pub fn to_payload(&self) -> serde_json::Value {
        serde_json::json!({
            "kind": "entity",
            "entity_id": self.entity_id,
            "entity_kind": self.entity_kind,
            "value": self.value,
            "chunk_id": self.chunk_id,
            "corpus": self.corpus,
        })
    }
}

/// One co-occurrence edge (`edge` contract v1.0.0). Undirected:
/// `a <= b` by entity_id, and `edge_id` is computed over the ordered
/// pair, so the same pair in the same chunk always yields the same
/// `edge_id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    /// `sha256_hex('edge' || 0x00 || a || 0x00 || b || 0x00 ||
    /// chunk_id)`, `a <= b`.
    pub edge_id: String,
    /// First entity_id (the lesser of the pair).
    pub a: String,
    /// Second entity_id (the greater of the pair).
    pub b: String,
    /// Chunk the two entities co-occur in.
    pub chunk_id: String,
    /// Corpus the chunk belongs to.
    pub corpus: String,
    /// Ternary state. `None` for contract-loaded edges: the edge-v1
    /// contract carries no state, and "not established" is not the
    /// same as [`EntityState::Unknown`] (which is an established
    /// absence). The eval fixture sets `Some(state)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state: Option<EntityState>,
}

impl Edge {
    /// Parse an edge payload (the `payload` of one chained-JSONL line
    /// of `edges.jsonl`). State is always `None`: the contract has no
    /// state field, and this parser never invents one.
    pub fn from_payload(
        payload: &serde_json::Value,
        path: &str,
        line: usize,
    ) -> Result<Self, GraphError> {
        let kind = req_str(payload, "kind", path, line, "edge")?;
        if kind != "edge" {
            return Err(GraphError::Record {
                path: path.to_string(),
                line,
                record: payload
                    .get("edge_id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("?")
                    .to_string(),
                detail: format!("expected kind \"edge\", found \"{kind}\""),
            });
        }
        Ok(Edge {
            edge_id: req_str(payload, "edge_id", path, line, "edge")?.to_string(),
            a: req_str(payload, "a", path, line, "edge")?.to_string(),
            b: req_str(payload, "b", path, line, "edge")?.to_string(),
            chunk_id: req_str(payload, "chunk_id", path, line, "edge")?.to_string(),
            corpus: req_str(payload, "corpus", path, line, "edge")?.to_string(),
            state: None,
        })
    }

    /// Serialise back to the contract payload shape (used by the
    /// fixture writer). State is NOT serialised: it is not part of
    /// the edge contract, and a fixture file must be a valid pipeline
    /// file. (The eval carries state alongside the loaded graph, not
    /// inside the JSONL.)
    pub fn to_payload(&self) -> serde_json::Value {
        serde_json::json!({
            "kind": "edge",
            "edge_id": self.edge_id,
            "a": self.a,
            "b": self.b,
            "chunk_id": self.chunk_id,
            "corpus": self.corpus,
        })
    }

    /// Attach a ternary state (eval fixtures only).
    pub fn with_state(mut self, state: EntityState) -> Self {
        self.state = Some(state);
        self
    }
}

/// A loaded graph: the entity set plus the edge set, ready for a
/// [`crate::GraphStore`].
#[derive(Clone, Debug, Default)]
pub struct GraphData {
    pub entities: Vec<Entity>,
    pub edges: Vec<Edge>,
}

impl GraphData {
    pub fn new(entities: Vec<Entity>, edges: Vec<Edge>) -> Self {
        GraphData { entities, edges }
    }
}

/// Extract a required string field from a payload, failing closed.
fn req_str<'a>(
    payload: &'a serde_json::Value,
    field: &str,
    path: &str,
    line: usize,
    what: &str,
) -> Result<&'a str, GraphError> {
    match payload.get(field).and_then(|v| v.as_str()) {
        Some(s) => Ok(s),
        None => Err(GraphError::Record {
            path: path.to_string(),
            line,
            record: payload
                .get("entity_id")
                .or_else(|| payload.get("edge_id"))
                .and_then(|v| v.as_str())
                .unwrap_or("?")
                .to_string(),
            detail: format!("{what} record is missing a string field \"{field}\""),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_round_trips_through_its_string_form() {
        for s in [EntityState::Proven, EntityState::Claimed, EntityState::Unknown] {
            assert_eq!(EntityState::parse(s.as_str()), Some(s));
        }
        assert_eq!(EntityState::parse("PROVEN"), None);
        assert_eq!(EntityState::parse(""), None);
    }

    #[test]
    fn entity_payload_round_trip() {
        let e = Entity {
            entity_id: "abc".into(),
            entity_kind: "email".into(),
            value: "a@b.invalid".into(),
            chunk_id: "c1".into(),
            corpus: "test".into(),
        };
        let back = Entity::from_payload(&e.to_payload(), "t", 0).unwrap();
        assert_eq!(back, e);
    }

    #[test]
    fn edge_payload_has_no_state() {
        // The contract shape carries no state: parsing never invents
        // one, and serialising never emits one.
        let e = Edge {
            edge_id: "e1".into(),
            a: "a".into(),
            b: "b".into(),
            chunk_id: "c1".into(),
            corpus: "test".into(),
            state: Some(EntityState::Proven),
        };
        let payload = e.to_payload();
        assert!(payload.get("state").is_none());
        let back = Edge::from_payload(&payload, "t", 0).unwrap();
        assert_eq!(back.state, None);
    }

    #[test]
    fn wrong_kind_fails_closed() {
        let payload = serde_json::json!({
            "kind": "edge", "entity_id": "x", "entity_kind": "email",
            "value": "v", "chunk_id": "c", "corpus": "t",
        });
        assert!(Entity::from_payload(&payload, "t", 0).is_err());
    }
}
