//! etl-custody: the custody stage (integration programme phases 1–3).
//!
//! Composes the wired phase-3 units (WO-040–045) through
//! `organelle-core-adapter` on the `etl-host` Host, with explicit,
//! tested mapper functions for the three JSON schemas that share the
//! name "SourceDoc" (see `mappers` and INTEGRATION-NOTE.md §3).
//!
//! Flow per source:
//! `u1 discover → fan-out → LAND → u3 verify → u4 dedup → u5
//! idempotency → u6 batch`. LAND routes by content: UTF-8 text goes to
//! ref-file-cas (`fc` put, host call, cap `cas.write`); binary goes to
//! u2's byte-safe CAS (adapter, cap `etl.write`).
//!
//! HARD RULE (INTEGRATION-NOTE.md §4): u2's CAS root (`cas/`) and u4's
//! dedup store (`dedup_store.db`) are process-relative. The pipeline
//! binary MUST run with CWD = the run directory; `run_custody`
//! fail-closes (Err `CwdMismatch`) when CWD != run_dir.
//!
//! Flow tests use a serial `CwdGuard` and must run with
//! `--test-threads=1` for the flow test target (CWD is process-global).

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use flow::{run_custody, CustodyConfig, CustodyError, CustodyOutcome, CustodyRun};
pub use receipt::{CustodyReceipt, StageReceipt};
