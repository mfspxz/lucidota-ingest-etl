//! etl-parse: the parse stage (integration programme phases 4–5).
//!
//! Composes the wired phase-4 units (WO-050–055: parser registry,
//! format detection, bounded parsing, text normalization, error
//! taxonomy, golden tests) and phase-5 units (WO-060–066: chunking
//! spec, chunk ids, offsets, overlap, cross-chunk context,
//! reconciliation, quality ledger) through `organelle-core-adapter`
//! on the ETL host, with explicit, tested mapper functions for
//! the units' shape divergences (see `mappers` and
//! INTEGRATION-NOTE.md §3).
//!
//! Flow per source doc:
//! `u1 registry → inject text → u2 detection → u3 bounded → u4
//! normalize → u5 taxonomy → u1 chunking → u2 ids → u3 offsets → u4
//! overlap → u5 cross-chunk (side channel) → u6 reconciliation → u7
//! quality`. u6 phase 4 (golden tests) is a test harness, not a
//! pipeline step, and is never called by the flow.
//!
//! No CWD requirement: every phase-4/5 unit is pure (verified by grep
//! — INTEGRATION-NOTE.md §5), so the flow never changes the process
//! working directory and needs no `CwdGuard`.

pub mod adapters;
pub mod flow;
pub mod mappers;
pub mod receipt;

pub use flow::{
    run_parse, validate_parse_chunk, validate_parsed_doc, BoundaryViolation, ParseConfig,
    ParseError, ParseOutcome, ParseRun, QuarantineRecord,
};
pub use receipt::{ParseReceipt, StageReceipt};
