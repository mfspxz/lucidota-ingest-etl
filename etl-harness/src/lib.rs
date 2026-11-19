//! etl-harness: the harness stage (integration programme phases 14–15).
//!
//! Composes the wired phase-14/15 units (WO-150–159, WO-160–166)
//! through `organelle-core-adapter` on the `etl-host` Host, with
//! explicit, tested mapper functions for the units' Batch/Text shapes
//! (see `mappers` and INTEGRATION-NOTE.md §3).
//!
//! Flow per run (`run_harness`): generate a deterministic synthetic
//! corpus (WO-150), run every phase-14 suite against it independently
//! (idempotency, crash injection, differential, deletion, ER
//! adversarial, temporal, retrieval, benchmarks, end-to-end), then run
//! the phase-15 migration/release chain (upgrade plan, status, dry
//! run, explicit execution, release verification, docs, final gate),
//! and seal the run receipt.
//!
//! Suites run INDEPENDENTLY against the corpus batch — the units mutate
//! batch fields incompatibly (WO-154 rewrites `manifest_hash` to a
//! non-64-hex value, WO-155 renames the batch, WO-164 puts a verdict
//! JSON string in `receipt_chain_head`), so linear chaining would
//! corrupt the batch. Each suite's outcome is recorded; the final gate
//! runs on a gate batch derived from the corpus batch + the gating
//! suites' verdict.
//!
//! Honest statuses: a suite that cannot fail meaningfully (pass-through
//! stubs, trivial criteria, simulations) is recorded as such and does
//! NOT gate release; only the deletion, temporal, release-verification,
//! and final-gate suites gate. WO-158 benchmarks are recorded but
//! non-gating: their synthetic measurement cannot pass by construction
//! (throughput and latency bounds jointly require frac == 0.5 exactly —
//! see `adapters.rs`).
//!
//! All harness units are pure (no filesystem/DB writes), so the harness
//! has no CWD requirement — unlike etl-guard/etl-custody.

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use flow::{
    run_harness, HarnessConfig, HarnessError, HarnessRun, HarnessVerdict, SuiteOutcome, SuiteStatus,
};
pub use mappers::{ReleaseManifest, ReleaseVerdict, TemporalQuery, TemporalRecord, TemporalTestReport};
pub use receipt::{HarnessReceipt, StageReceipt};
