//! etl-extract: the extract stage (integration programme phases 6–8).
//!
//! Composes the wired phase-6 units (WO-070–077: extraction contract,
//! extractor versioning, deterministic extraction, evidence anchoring,
//! confidence handling, contradiction detection, reconciliation,
//! coverage metrics), phase-7 units (WO-080–087: entity normalization,
//! blocking keys, candidate scoring, merge thresholds, canonical
//! assignment, reversible merges, entity split, ER quality) and
//! phase-8 units (WO-090–095: bitemporal semantics, supersession,
//! source authority, triple provenance, provenance verification,
//! graph consistency) through `organelle-core-adapter` on the
//! `etl-host` Host, with explicit, tested mapper functions for the
//! units' shape divergences (see `mappers` and INTEGRATION-NOTE.md
//! §3).
//!
//! Flow per chunk: phase 6 extracts (Chunk → Extraction, 1:1); phase
//! 7 resolves entities (Extraction → canonical Entities, grouped by
//! canonical key and merged via u5); phase 8 builds the graph
//! (extraction triples + one `is_a` triple per canonical entity,
//! authority-annotated, provenance-verified, consistency-checked).
//! u7 phase 7 (entity split) is a repair op, called only for ids the
//! caller lists.
//!
//! No CWD requirement: every phase-6/7/8 unit is pure (verified by
//! grep — INTEGRATION-NOTE.md §5), so the flow never changes the
//! process working directory and needs no `CwdGuard`.

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use flow::{run_extract, ExtractConfig, ExtractError, ExtractRun, QuarantineRecord};
pub use receipt::{ExtractReceipt, StageReceipt};
