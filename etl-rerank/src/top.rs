//! `--rerank-top` clamp for the rerank candidate set (CHIMNEY
//! 10/10 Wave E, E4).
//!
//! Factory-built pure logic: organelle-factory job
//! `chimney-e4-rerank`, unit u1 `RerankTopClamp` (assembly 13
//! passed / 0 failed, job-verified). The organelle membrane
//! (`Organelle` impl, name `rerank-top-clamp`) lives in that
//! job's assembly; this module is the pure clamp the CLI and the
//! retrieval stage actually call, so the bound a flag accepts
//! and the bound the stage enforces can never drift apart.
//!
//! Semantics (vendored verbatim from the unit): the requested
//! top-N is clamped to `1..=200`, default 50. A request of 0
//! scores one pair, never zero — `--rerank` with `--rerank-top 0`
//! still reranks; a request above 200 scores 200 pairs at most,
//! bounding the single batch forward pass.

/// Default `--rerank-top`: the fused top-50 candidates are
/// re-scored (one batch forward pass).
pub const DEFAULT_RERANK_TOP: usize = 50;
/// Minimum `--rerank-top`: at least one pair is scored.
pub const MIN_RERANK_TOP: usize = 1;
/// Maximum `--rerank-top`: the batch forward pass is bounded.
pub const MAX_RERANK_TOP: usize = 200;

pub fn clamp_rerank_top(top_n: usize) -> usize {
    top_n.clamp(MIN_RERANK_TOP, MAX_RERANK_TOP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_keeps_the_default() {
        assert_eq!(clamp_rerank_top(50), 50);
        assert_eq!(DEFAULT_RERANK_TOP, 50);
    }

    #[test]
    fn clamp_floors_at_one() {
        assert_eq!(clamp_rerank_top(0), 1);
        assert_eq!(clamp_rerank_top(1), 1);
        assert_eq!(MIN_RERANK_TOP, 1);
    }

    #[test]
    fn clamp_ceils_at_two_hundred() {
        assert_eq!(clamp_rerank_top(200), 200);
        assert_eq!(clamp_rerank_top(10_000), 200);
        assert_eq!(MAX_RERANK_TOP, 200);
    }
}
