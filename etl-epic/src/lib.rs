//! etl-epic: the epic stage (integration programme epic units).
//!
//! Composes the wired epic units (WO-171–179 — there is no WO-170 unit:
//! the mapping and the assembly both start at WO-171; the "WO-170–179"
//! range label in INTEGRATION-NOTE.md §1 is off by one at the low end)
//! through `organelle-core-adapter` on the `etl-host` Host, with
//! explicit, tested mapper functions for the units' Text/Triple/Batch
//! shapes (see `mappers` and INTEGRATION-NOTE.md §3).
//!
//! Flow per run (`run_epic`): event texts → canonical event triples
//! (WO-171) → timestamp provenance (WO-172) → evidence filter (WO-174,
//! drops triples without provenance) → exclusion propagation (WO-175)
//! → cross-export dedup (WO-173: the krx-dedup algorithm adopted as a
//! pattern in `dedup.rs`, merging via the unit's public `merge_pair`)
//! → timeline reconciliation (WO-176, stub) → build-manifest
//! consistency (WO-177) → chronological QA (WO-178, stub) → historical
//! reconstruction evaluation (WO-179), with a sealed run receipt.
//!
//! Phase B verdicts for this crate's REUSE rows (verified against
//! source, 2026-11-18): WO-173 ADOPTED (pattern — `DedupStore` is
//! Item-typed so the algorithm, not the struct, is adopted; see
//! `dedup.rs`); WO-177 ADOPTED (design — the RunManifest seal/verify
//! design, SHA-256 here). PORT rows: WO-171 UNVERIFIABLE (the
//! hypertimeline model has no canonical event-id formula — events are
//! keyed by `ref`); WO-172 PARTIAL (the model's `ts_estimated` flag
//! corresponds to Estimated→Unknown; the unit's date parser is dead
//! code and `generate_chronology.py` is not in this workspace); WO-174
//! CONSISTENT (model agent facts always carry `ref`); WO-175
//! DIVERGENT (model = regex mention-match + drop at extraction;
//! unit = marker entity-equality + demote to Unknown); WO-176
//! PENDING (PORT+R rebuild).
//!
//! All epic units are pure (no filesystem/DB writes), so the epic flow
//! has no CWD requirement. The dedup seen-set file
//! (`<run_dir>/epic_seen.jsonl`) is written by the STAGE (not a unit),
//! at an absolute path.

pub mod adapters;
pub mod dedup;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use dedup::{DedupError, TripleDedupStore};
pub use flow::{run_epic, EpicConfig, EpicError, EpicRun, EpicVerdict, StepOutcome, StepStatus};
pub use mappers::{
    Artifact, CandidateAnswer, DedupKey, EvaluationInput, EvaluationReport, ExpectedEvidence,
    VerifyRequest,
};
pub use receipt::{EpicReceipt, StageReceipt};
