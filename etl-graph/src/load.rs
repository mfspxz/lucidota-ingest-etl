//! Chained-JSONL loader: `entities.jsonl` / `edges.jsonl` → [`GraphData`].
//!
//! The loader is the wired end of the proof path: it reads exactly the
//! files LoadStage writes (`ingest-etl/src/ingest_stages.rs`,
//! `write_chained_jsonl`), verifies them, and hands typed records to a
//! [`crate::GraphStore`]. Verification is fail-closed at four levels,
//! in order:
//!
//! 1. **Envelope** — every line validates against the `chained-line`
//!    contract (`seq`, `prev_hash`, `record_id`, `payload`,
//!    `line_hash` present and typed).
//! 2. **Chain** — `seq` runs 0..n without gaps, `prev_hash` links to
//!    the previous line's `line_hash` (`GENESIS` first), and
//!    `line_hash == sha256_hex(prev_hash || 0x00 || canonical
//!    payload)` recomputes. A truncated, reordered, or tampered file
//!    fails here.
//! 3. **Record id** — `record_id == blake2b-256(canonical payload)`
//!    (first 32 bytes of blake2b-512, lowercase hex — the same
//!    primitive as `ingest-etl/src/hash.rs`).
//! 4. **Payload contract + referential integrity** — each payload
//!    validates against its dataset contract (`entity` / `edge`
//!    v1.0.0), and every edge endpoint must exist in the entity set.
//!    A dangling edge fails the load instead of building a graph with
//!    a hole in it.
//!
//! Reads are bounded per line ([`MAX_JSONL_LINE_BYTES`], via
//! `etl-bounded-io`): a single hostile line cannot OOM the loader.
//! The loader holds the graph in memory — both backends need the full
//! record set for bulk load staging anyway. A streaming loader is
//! future work if entity counts outgrow memory.

use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use blake2::{Blake2b512, Digest as _};
use serde_json::Value;
use sha2::Sha256;

use crate::error::GraphError;
use crate::model::{Edge, Entity, GraphData};

/// Per-line byte cap for chained-JSONL reads (64 MiB — the same cap as
/// `etl-bounded-io`'s default provider cap). A legit entity/edge line
/// is under a kilobyte; 64 MiB is headroom, not a target.
pub const MAX_JSONL_LINE_BYTES: u64 = 64 * 1024 * 1024;

/// Lowercase hex of the SHA-256 digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

/// Lowercase hex of the blake2b-256 digest of `bytes`: the first 32
/// bytes of the blake2b-512 output — the same primitive as
/// `ingest-etl/src/hash.rs::content_hash`, which is what upstream
/// record ids are.
pub fn blake2b256_hex(bytes: &[u8]) -> String {
    let mut hasher = Blake2b512::new();
    hasher.update(bytes);
    let full = hasher.finalize();
    hex_encode(&full[..32])
}

/// Lowercase hex encoding (no `hex` dependency for five lines).
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// The canonical JSON spelling of a payload: `serde_json::to_string`
/// of the `Value`. `serde_json::Value` objects sort keys (BTreeMap,
/// `preserve_order` off), so this is deterministic — and it is exactly
/// what LoadStage hashes, so a loader recomputation agrees with the
/// writer bit-for-bit.
pub fn canonical_json(payload: &Value) -> String {
    serde_json::to_string(payload).unwrap_or_default()
}

/// The chained-line hash: `sha256_hex(prev_hash || 0x00 || canonical
/// payload)`, mirroring `write_chained_jsonl`.
pub fn line_hash_for(prev_hash: &str, payload: &Value) -> String {
    let canonical = canonical_json(payload);
    let mut bytes = Vec::with_capacity(prev_hash.len() + 1 + canonical.len());
    bytes.extend_from_slice(prev_hash.as_bytes());
    bytes.push(0);
    bytes.extend_from_slice(canonical.as_bytes());
    sha256_hex(&bytes)
}

/// The record id for a payload: `blake2b-256(canonical payload)`.
pub fn record_id_for(payload: &Value) -> String {
    blake2b256_hex(canonical_json(payload).as_bytes())
}

/// Read one chained-JSONL file, verifying envelope + chain + record
/// ids, and return the payloads in file order. Fails closed on the
/// first bad line — a partially verified file is never returned.
pub fn read_chained_jsonl(path: &Path) -> Result<Vec<Value>, GraphError> {
    let what = path.display().to_string();
    let file = File::open(path).map_err(|source| GraphError::Read {
        path: what.clone(),
        source,
    })?;
    let line_contract = etl_schema::chained_line_contract().map_err(|e| GraphError::Contract {
        path: what.clone(),
        line: 0,
        contract: "chained-line".to_string(),
        version: "?".to_string(),
        detail: format!("cannot load the chained-line contract itself: {e}"),
    })?;
    let reader = BufReader::with_capacity(1 << 20, file);
    let mut payloads = Vec::new();
    let mut prev_hash = "GENESIS".to_string();
    for (line_no, line) in etl_bounded_io::capped_lines(reader, MAX_JSONL_LINE_BYTES, &what)
        .enumerate()
    {
        let line = match line {
            Ok(l) => l,
            Err(e) if e.is_too_large() => {
                return Err(GraphError::LineTooLong {
                    path: what.clone(),
                    line: line_no,
                    limit: MAX_JSONL_LINE_BYTES,
                });
            }
            Err(e) => {
                return Err(GraphError::Read {
                    path: what.clone(),
                    source: std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()),
                });
            }
        };
        if line.is_empty() {
            // A blank line is not a record: fail closed rather than
            // silently skipping (a skipped line would break `seq`).
            return Err(GraphError::BadJson {
                path: what.clone(),
                line: line_no,
                detail: "blank line in chained JSONL".to_string(),
            });
        }
        let parsed: Value = serde_json::from_str(&line).map_err(|e| GraphError::BadJson {
            path: what.clone(),
            line: line_no,
            detail: e.to_string(),
        })?;
        if let Err(v) = line_contract.validate(&parsed) {
            return Err(GraphError::Contract {
                path: what.clone(),
                line: line_no,
                contract: line_contract.name.clone(),
                version: line_contract.version.clone(),
                detail: v.to_string(),
            });
        }
        let seq = parsed
            .get("seq")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| bad_envelope(&what, line_no, "seq is not an unsigned integer"))?;
        if seq as usize != line_no {
            return Err(GraphError::Chain {
                path: what.clone(),
                line: line_no,
                detail: format!("seq is {seq}, expected {line_no} (gap or reorder)"),
            });
        }
        let prev = parsed
            .get("prev_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad_envelope(&what, line_no, "prev_hash is not a string"))?;
        if prev != prev_hash {
            return Err(GraphError::Chain {
                path: what.clone(),
                line: line_no,
                detail: format!(
                    "prev_hash {prev} does not match the previous line_hash {prev_hash}"
                ),
            });
        }
        let payload = parsed.get("payload").cloned().ok_or_else(|| {
            bad_envelope(&what, line_no, "payload is missing")
        })?;
        let expect_hash = line_hash_for(prev, &payload);
        let got_hash = parsed
            .get("line_hash")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad_envelope(&what, line_no, "line_hash is not a string"))?;
        if got_hash != expect_hash {
            return Err(GraphError::Chain {
                path: what.clone(),
                line: line_no,
                detail: format!(
                    "line_hash {got_hash} does not recompute (expected {expect_hash}): payload tampered with after writing"
                ),
            });
        }
        let expect_rid = record_id_for(&payload);
        let got_rid = parsed
            .get("record_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| bad_envelope(&what, line_no, "record_id is not a string"))?;
        if got_rid != expect_rid {
            return Err(GraphError::Chain {
                path: what.clone(),
                line: line_no,
                detail: format!(
                    "record_id {got_rid} is not the blake2b-256 of the payload (expected {expect_rid})"
                ),
            });
        }
        prev_hash = got_hash.to_string();
        payloads.push(payload);
    }
    Ok(payloads)
}

/// Load `entities.jsonl` + `edges.jsonl` from one run directory into
/// typed records, verifying chain, contracts, and referential
/// integrity (every edge endpoint exists in the entity set).
pub fn load_graph_data(entities_path: &Path, edges_path: &Path) -> Result<GraphData, GraphError> {
    let entity_contract =
        etl_schema::entity_contract().map_err(|e| GraphError::Contract {
            path: entities_path.display().to_string(),
            line: 0,
            contract: "entity".to_string(),
            version: "?".to_string(),
            detail: format!("cannot load the entity contract itself: {e}"),
        })?;
    let edge_contract = etl_schema::edge_contract().map_err(|e| GraphError::Contract {
        path: edges_path.display().to_string(),
        line: 0,
        contract: "edge".to_string(),
        version: "?".to_string(),
        detail: format!("cannot load the edge contract itself: {e}"),
    })?;

    let entity_payloads = read_chained_jsonl(entities_path)?;
    let mut entities = Vec::with_capacity(entity_payloads.len());
    let mut ids: HashSet<String> = HashSet::with_capacity(entity_payloads.len());
    for (i, p) in entity_payloads.iter().enumerate() {
        if let Err(v) = entity_contract.validate(p) {
            return Err(GraphError::Contract {
                path: entities_path.display().to_string(),
                line: i,
                contract: entity_contract.name.clone(),
                version: entity_contract.version.clone(),
                detail: v.to_string(),
            });
        }
        let e = Entity::from_payload(p, &entities_path.display().to_string(), i)?;
        ids.insert(e.entity_id.clone());
        entities.push(e);
    }

    let edge_payloads = read_chained_jsonl(edges_path)?;
    let mut edges = Vec::with_capacity(edge_payloads.len());
    for (i, p) in edge_payloads.iter().enumerate() {
        if let Err(v) = edge_contract.validate(p) {
            return Err(GraphError::Contract {
                path: edges_path.display().to_string(),
                line: i,
                contract: edge_contract.name.clone(),
                version: edge_contract.version.clone(),
                detail: v.to_string(),
            });
        }
        let e = Edge::from_payload(p, &edges_path.display().to_string(), i)?;
        for end in [&e.a, &e.b] {
            if !ids.contains(end) {
                return Err(GraphError::DanglingEdge {
                    edge_id: e.edge_id.clone(),
                    entity_id: end.clone(),
                });
            }
        }
        edges.push(e);
    }

    Ok(GraphData::new(entities, edges))
}

fn bad_envelope(path: &str, line: usize, detail: &str) -> GraphError {
    GraphError::Chain {
        path: path.to_string(),
        line,
        detail: format!("envelope field invalid after contract validation: {detail}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_the_known_vector() {
        // sha256("") — the empty-string vector.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn blake2b256_is_the_first_32_bytes_of_blake2b512() {
        // blake2b-512("") starts 786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419...
        assert_eq!(
            blake2b256_hex(b""),
            "786a02f742015903c6c6fd852552d272912f4740e15847618a86e217f71f5419"
        );
    }

    #[test]
    fn hex_encode_is_lowercase() {
        assert_eq!(hex_encode(&[0x00, 0xAB, 0xFF]), "00abff");
    }
}
