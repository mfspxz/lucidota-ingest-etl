//! etl-stage: the staging stage (integration programme phases 10–11).
//!
//! Composes the wired phase-10/11 units (WO-110–118, WO-120–128) plus
//! phase-9 u7 (WO-106, post-write consistency) through
//! `organelle-core-adapter` on the ETL host, with explicit,
//! tested mapper functions and real SQLite writes against the WORKING
//! DB copy ONLY (see `db` for the fail-closed canonical-DB guard).
//!
//! Flow per run:
//! `change-detect (DB) → krx checks (WO-111) → u1 stage → u6 gate →
//! u2 validate → phase-11 gates → ONE transaction (upsert embeddings +
//! FTS) → u7 consistency on DB read-back (pre-commit) → commit →
//! checkpoint → u3 publish → u9 no-op propagation → sealed receipt`.
//! u4/u5/u8 (phase 10) and u6/u8 (phase 11) are adapted but NOT called
//! in the publish path (vacuous manifest / seal-corrupting harness /
//! simulated replay / simulated WAL / fabricated metrics — see
//! `adapters`); u7 (phase 10) and u9 (phase 10) serve the
//! `plan_invalidation` / `plan_deletion` entry points.
//!
//! Phase B adoptions (verified against source 2026-11-18):
//! WO-111 krx-etl checks (library), WO-113 krx-etl RunManifest
//! (design, SHA-256), WO-128 krx-health auto-disable (design).
//!
//! No CWD requirement: no phase-10/11 unit touches the filesystem, so
//! this flow has no `CwdMismatch` guard (unlike etl-custody).

pub mod adapters;
pub mod db;
pub mod flow;
pub mod health;
pub mod mappers;
pub mod receipt;

pub use db::{DbEmbeddingRow, DbError, StageDb, StageTx, WriteCounts};
pub use flow::{
    plan_deletion, plan_invalidation, run_stage, StageConfig, StageError, StageItem,
    StageOutcome, StageRun,
};
pub use health::{HealthTracker, MAX_CONSECUTIVE_FAILURES};
pub use mappers::{ArtifactRef, DeletionEvent};
pub use receipt::{StageReceipt, StageRunReceipt};
