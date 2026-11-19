//! etl-guard: the guard stage (integration programme phases 12–13).
//!
//! Composes the wired phase-12/13 units (WO-130–136, WO-140–145) through
//! `organelle-core-adapter` on the `etl-host` Host, with explicit,
//! tested mapper functions for the units' Text/Bytes/Batch shapes (see
//! `mappers` and INTEGRATION-NOTE.md §3).
//!
//! Flow per run (`run_guard`):
//! threat model → content safety → path safety → access control (stub)
//! → receipt verification → signed checkpoints (etl-native WO-135:
//! real Merkle tree + Ed25519, sign + verify round-trip) → completeness
//! reconciliation → DB backup → raw archive backup → extension checks
//! (unavailable as wired) → restore (simulated) → restore drills →
//! recovery objectives (stub). Every step yields a `CheckOutcome` with
//! an honest status; the verdict is Fail on any failed check,
//! Incomplete on any stub/simulated/unavailable gap, else Pass.
//!
//! WO-135: the phase-12 u6 SignedCheckpoints unit is a FAKE
//! (SHA256-as-signature, hardcoded "verified", empty inclusion proof —
//! retired in Phase B, rebuilt natively by etl-native in Phase C). It
//! is NEVER composed here; the checkpoint step calls the etl-native
//! rebuild (`sc`) through the host — register it with
//! `adapters::register_checkpoints` before running the guard.
//!
//! HARD RULE (INTEGRATION-NOTE.md §4, extended): WO-140's backup paths
//! (`live-<hash>.sqlite`, `backup-<hash>.sqlite`) are process-relative,
//! like custody's `cas/` + `dedup_store.db`. The pipeline binary MUST
//! run with CWD = the run directory; `run_guard` fail-closes (Err
//! `CwdMismatch`) when CWD != run_dir. Flow tests use a serial
//! `CwdGuard` (CWD is process-global).

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use adapters::register_checkpoints;
pub use flow::{run_guard, CheckOutcome, CheckStatus, GuardConfig, GuardError, GuardRun, GuardVerdict};
pub use mappers::{Receipt, ReconciliationCounts};
pub use receipt::{GuardReceipt, StageReceipt};
