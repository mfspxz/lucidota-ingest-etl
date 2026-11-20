//! Rerank candidate-set bounding (CHIMNEY 10/10 Wave E, E4).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e4-rerank`, unit u3 `RerankBound` (assembly 13
//! passed / 0 failed, job-verified). The organelle membrane
//! (`Organelle` impl, name `rerank-bound`) lives in that job's
//! assembly; this module is the pure bounding the retrieval
//! stage actually calls.
//!
//! Semantics (vendored verbatim from the unit): the reranked set
//! IS the result — [`effective_top_n`] caps the scored pairs at
//! the candidates actually fused, and [`capped_result_len`] caps
//! the returned hits at `--limit` within that reranked set. A
//! `--limit` larger than the reranked set never pulls unranked
//! candidates back in.

pub fn effective_top_n(top_n: usize, candidate_len: usize) -> usize {
    top_n.min(candidate_len)
}

pub fn capped_result_len(pairs: usize, limit: usize) -> usize {
    pairs.min(limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_caps_at_candidate_count() {
        assert_eq!(effective_top_n(50, 4), 4);
        assert_eq!(effective_top_n(1, 4), 1);
        assert_eq!(effective_top_n(200, 4), 4);
    }

    #[test]
    fn bound_empty_candidates_is_zero() {
        assert_eq!(effective_top_n(50, 0), 0);
        assert_eq!(capped_result_len(0, 10), 0);
    }

    #[test]
    fn bound_limit_caps_within_reranked_set() {
        assert_eq!(capped_result_len(4, 10), 4);
        assert_eq!(capped_result_len(4, 2), 2);
        assert_eq!(capped_result_len(50, 10), 10);
    }
}
