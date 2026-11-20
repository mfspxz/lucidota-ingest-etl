//! Query shape for the LanceDB mirror (CHIMNEY 10/10 Wave E, E3).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e3-lancedb`, unit u3 `LanceQueryShape` (assembly direct
//! test 29 passed / 0 failed, job-verified). The organelle membrane
//! (`Organelle` impl, name `lance-query-shape`) lives in that job's
//! assembly; this module is the pure shape the store actually
//! calls: [`LanceStore::query_nearest`](crate::LanceStore::query_nearest)
//! validates through [`validate_query`] and post-orders through
//! [`order_hits`], so a query that cannot match a table fails
//! typed before LanceDB ever sees it, and the returned hits are
//! deterministic (distance, then chunk id) regardless of engine
//! order.

use serde::{Deserialize, Serialize};

use crate::tag_policy::MAX_DIMS;

/// Query-shape failures. B3: every variant carries a `Fix:` line
/// in its Display and a matching [`QueryShapeError::suggestion`].
#[derive(Debug, thiserror::Error)]
pub enum QueryShapeError {
    #[error("invalid dims {dims} for the LanceDB mirror (must be 1..={max}) Fix: pass the model dims from the provider table (e.g. 1024 for mistral-embed)")]
    InvalidDims { dims: usize, max: usize },
    #[error("query vector has {got} components, expected {expected} Fix: embed the query with the model whose dims match the table, or query the table for the query vector's dims")]
    QueryDimsMismatch { got: usize, expected: usize },
    #[error("query vector contains a non-finite value at position {position} Fix: re-embed the query — the query vector must be all finite floats")]
    QueryNonFinite { position: usize },
}

impl QueryShapeError {
    /// Concrete next action for the user (B3).
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            QueryShapeError::InvalidDims { .. } => {
                "pass the model dims from the provider table (e.g. 1024 for mistral-embed)"
            }
            QueryShapeError::QueryDimsMismatch { .. } => {
                "embed the query with the model whose dims match the table, or query the table for the query vector's dims"
            }
            QueryShapeError::QueryNonFinite { .. } => {
                "re-embed the query — the query vector must be all finite floats"
            }
        })
    }
}

/// Validate a query before it reaches LanceDB: dims in
/// `1..=MAX_DIMS`, the query exactly `dims` wide, every component
/// finite.
pub fn validate_query(dims: usize, query: &[f32]) -> Result<(), QueryShapeError> {
    if dims == 0 || dims > MAX_DIMS {
        return Err(QueryShapeError::InvalidDims {
            dims,
            max: MAX_DIMS,
        });
    }
    if query.len() != dims {
        return Err(QueryShapeError::QueryDimsMismatch {
            got: query.len(),
            expected: dims,
        });
    }
    if let Some(position) = query.iter().position(|f| !f.is_finite()) {
        return Err(QueryShapeError::QueryNonFinite { position });
    }
    Ok(())
}

/// One ordered hit: the chunk id + its distance to the query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hit {
    pub chunk_id: String,
    pub distance: f32,
}

/// Order hits deterministically: by distance ascending, ties by
/// chunk id; duplicate chunk ids keep the minimum distance only;
/// truncate to `limit`.
pub fn order_hits(mut hits: Vec<Hit>, limit: usize) -> Vec<Hit> {
    hits.sort_by(|a, b| {
        a.distance
            .total_cmp(&b.distance)
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });
    let mut out: Vec<Hit> = Vec::with_capacity(hits.len());
    for h in hits {
        if out.iter().any(|last: &Hit| last.chunk_id == h.chunk_id) {
            continue;
        }
        out.push(h);
    }
    out.truncate(limit);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_accepts() {
        assert!(validate_query(4, &[1.0, 0.0, 0.0, 0.0]).is_ok());
        assert!(validate_query(1024, &[0.0; 1024]).is_ok());
    }

    #[test]
    fn validate_rejects_zero_dims() {
        match validate_query(0, &[]) {
            Err(QueryShapeError::InvalidDims { dims, max }) => {
                assert_eq!(dims, 0);
                assert_eq!(max, MAX_DIMS);
            }
            other => panic!("expected InvalidDims, got {other:?}"),
        }
    }

    #[test]
    fn validate_rejects_mismatch() {
        match validate_query(4, &[1.0, 2.0]) {
            Err(QueryShapeError::QueryDimsMismatch { got, expected }) => {
                assert_eq!(got, 2);
                assert_eq!(expected, 4);
            }
            other => panic!("expected QueryDimsMismatch, got {other:?}"),
        }
    }

    #[test]
    fn validate_rejects_non_finite() {
        match validate_query(4, &[1.0, f32::NAN, 0.0, 0.0]) {
            Err(QueryShapeError::QueryNonFinite { position }) => {
                assert_eq!(position, 1);
            }
            other => panic!("expected QueryNonFinite, got {other:?}"),
        }
    }

    fn hit(id: &str, d: f32) -> Hit {
        Hit {
            chunk_id: id.to_string(),
            distance: d,
        }
    }

    #[test]
    fn order_sorts_by_distance() {
        let hits = vec![hit("c3", 3.0), hit("c1", 1.0), hit("c2", 2.0)];
        let out = order_hits(hits, 10);
        let ids: Vec<&str> = out.iter().map(|h| h.chunk_id.as_str()).collect();
        assert_eq!(ids, vec!["c1", "c2", "c3"]);
    }

    #[test]
    fn order_ties_break_by_chunk_id() {
        let hits = vec![hit("c2", 1.0), hit("c1", 1.0)];
        let out = order_hits(hits, 10);
        assert_eq!(out[0].chunk_id, "c1");
        assert_eq!(out[1].chunk_id, "c2");
    }

    #[test]
    fn order_dedupes_keeping_minimum() {
        let hits = vec![hit("c1", 2.0), hit("c1", 1.0), hit("c2", 1.5)];
        let out = order_hits(hits, 10);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].chunk_id, "c1");
        assert_eq!(out[0].distance, 1.0);
        assert_eq!(out[1].chunk_id, "c2");
        assert_eq!(out[1].distance, 1.5);
    }

    #[test]
    fn order_truncates_to_limit() {
        let hits = vec![hit("c3", 3.0), hit("c1", 1.0), hit("c2", 2.0)];
        let out = order_hits(hits, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].chunk_id, "c1");
        assert_eq!(out[1].chunk_id, "c2");
    }

    #[test]
    fn order_zero_limit_is_empty() {
        let hits = vec![hit("c1", 1.0), hit("c2", 2.0), hit("c3", 3.0)];
        let out = order_hits(hits, 0);
        assert!(out.is_empty());
    }

    #[test]
    fn error_fix_lines() {
        let variants = [
            QueryShapeError::InvalidDims {
                dims: 0,
                max: MAX_DIMS,
            },
            QueryShapeError::QueryDimsMismatch {
                got: 2,
                expected: 4,
            },
            QueryShapeError::QueryNonFinite { position: 1 },
        ];
        for v in &variants {
            let display = v.to_string();
            assert!(display.contains("Fix: "), "missing Fix: in {display}");
            let suggestion = v.suggestion().expect("suggestion must be Some");
            assert!(!suggestion.is_empty());
            assert!(
                display.contains(suggestion),
                "suggestion not contained in display: {suggestion} vs {display}"
            );
        }
    }
}
