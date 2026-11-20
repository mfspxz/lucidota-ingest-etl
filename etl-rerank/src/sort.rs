//! Reranked-hit sort order (CHIMNEY 10/10 Wave E, E4).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e4-rerank`, unit u2 `RerankSort` (assembly 13 passed
//! / 0 failed, job-verified). The organelle membrane (`Organelle`
//! impl, name `rerank-sort`) lives in that job's assembly; this
//! module is the pure sort the retrieval stage actually calls.
//!
//! Semantics (vendored verbatim from the unit): rerank score
//! descending, then RRF score descending, then chunk_id
//! ascending. NaN rerank scores compare Equal (never panic,
//! never unwrap) — the reranker itself refuses non-finite
//! scores, so a NaN here can only come from a caller-side
//! construction, and it must not break the ordering.
//!
//! The sort runs on [`RerankedHit`] keys, not on the retrieval
//! crate's fused hits: `etl-retrieve` builds one key per scored
//! hit, sorts the keys with [`sort_reranked`], and reorders its
//! hits by the resulting id order. This comparator is the single
//! ordering authority — the consumer never re-implements it.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankedHit {
    pub chunk_id: String,
    pub rerank_score: f64,
    pub rrf_score: f64,
}

pub fn sort_reranked(hits: &mut [RerankedHit]) {
    hits.sort_by(|a, b| {
        let rerank_cmp = b.rerank_score.partial_cmp(&a.rerank_score).unwrap_or(Ordering::Equal);
        if rerank_cmp != Ordering::Equal {
            return rerank_cmp;
        }
        let rrf_cmp = b.rrf_score.partial_cmp(&a.rrf_score).unwrap_or(Ordering::Equal);
        if rrf_cmp != Ordering::Equal {
            return rrf_cmp;
        }
        a.chunk_id.cmp(&b.chunk_id)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_orders_by_rerank_descending() {
        let mut hits = vec![
            RerankedHit {
                chunk_id: "c_fts".to_string(),
                rerank_score: -1.3,
                rrf_score: 0.5,
            },
            RerankedHit {
                chunk_id: "c_both".to_string(),
                rerank_score: -1.2,
                rrf_score: 0.5,
            },
            RerankedHit {
                chunk_id: "c_vec".to_string(),
                rerank_score: -1.4,
                rrf_score: 0.5,
            },
        ];
        sort_reranked(&mut hits);
        assert_eq!(hits[0].chunk_id, "c_both");
        assert_eq!(hits[1].chunk_id, "c_fts");
        assert_eq!(hits[2].chunk_id, "c_vec");
    }

    #[test]
    fn sort_tie_breaks_by_rrf_then_id() {
        let mut hits = vec![
            RerankedHit {
                chunk_id: "c_a".to_string(),
                rerank_score: -1.0,
                rrf_score: 0.3,
            },
            RerankedHit {
                chunk_id: "c_b".to_string(),
                rerank_score: -1.0,
                rrf_score: 0.5,
            },
            RerankedHit {
                chunk_id: "c_c".to_string(),
                rerank_score: -1.0,
                rrf_score: 0.5,
            },
        ];
        sort_reranked(&mut hits);
        assert_eq!(hits[0].chunk_id, "c_b");
        assert_eq!(hits[1].chunk_id, "c_c");
        assert_eq!(hits[2].chunk_id, "c_a");
    }

    #[test]
    fn sort_nan_scores_do_not_panic() {
        let mut hits = vec![
            RerankedHit {
                chunk_id: "c_nan".to_string(),
                rerank_score: f64::NAN,
                rrf_score: 0.5,
            },
            RerankedHit {
                chunk_id: "c_normal".to_string(),
                rerank_score: -1.0,
                rrf_score: 0.5,
            },
        ];
        sort_reranked(&mut hits);
        let ids: Vec<String> = hits.iter().map(|h| h.chunk_id.clone()).collect();
        assert_eq!(ids.len(), 2);
        assert!(ids.contains(&"c_nan".to_string()));
        assert!(ids.contains(&"c_normal".to_string()));
    }

    #[test]
    fn sort_is_stable_on_empty_and_singleton() {
        let mut empty: Vec<RerankedHit> = vec![];
        sort_reranked(&mut empty);
        assert!(empty.is_empty());

        let mut single = vec![RerankedHit {
            chunk_id: "c1".to_string(),
            rerank_score: -1.0,
            rrf_score: 0.5,
        }];
        sort_reranked(&mut single);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].chunk_id, "c1");
    }
}
