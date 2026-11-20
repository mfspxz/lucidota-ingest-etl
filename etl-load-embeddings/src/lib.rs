//! Rust loader for pre-computed embeddings (FB3 + FB6-U3 CF dims + FB7
//! per-row model identity + FB8 cross-model dedup).
//!
//! Port of `~/workspace/drive-archive-embed/work/load_embeddings.py` (183
//! lines) with the SAME checks in the SAME order, parametrized over
//! model/config/dims, plus the H8/H9 fixes, mixed-mode per-row model
//! identity (FB7), and cross-model dedup, ALWAYS ON (FB8).
//!
//! Module map:
//! - [`config`]: [`LoadConfig`], the canonical 10-entry provider table,
//!   [`LoadError`], shared helpers (sha256, `now_iso`, `catalogue_key`).
//! - [`load`]: the load core ([`load_embeddings`]) — preflight, setup,
//!   input-text proof, dedup pre-pass, per-line loop, post-load checks,
//!   drain, audit, receipt. The dedup pre-pass runs the DuckDB dedup
//!   leg (etl-duck) ALONGSIDE the Rust leg as a shadow verification
//!   leg (CHIMNEY 10/10 E2): identical winners or the load fails.
//! - [`manifest`]: FB7 boundary manifest (0-indexed half-open ranges),
//!   `resolve_row_model`, derivation + verification.
//! - [`provenance`]: FB7-U4/FB8-U4 forward rule (3-point pre-flight) +
//!   FB8-U2 model-file tolerance.
//! - [`dedup`]: FB8 cross-model dedup (`plan_rank`, winner selection,
//!   [`DedupReport`]).
//! - [`per_row_dims`]: WO-FB9-U1 per-row dims rule (the row's own vector
//!   length, validated against the provider table; model.json `dims` is
//!   never an input).
//! - [`checks`]: FB3-U4 scoped post-load checks (H9).
//! - [`drain`]: FB3-U5 queue drain (writes the `config` column — the ONE
//!   intentional DB divergence from the Python loader) + tasks verify.
//! - [`receipt`]: FB3-U6 receipt (catalogue JSON-list key + ISO `now()`).
//! - [`audit`]: FB7-U3 mixed-load audit + FB8-U3 dedup audit + report.
//! - [`db`]: the least-privilege boundary (CHIMNEY 10/10 D7) — narrow
//!   traits ([`AuditDb`], [`ChecksDb`], [`DrainDb`], [`ReceiptDb`])
//!   the helpers run through, plus the SQLite adapters. The main flow
//!   (`load`) keeps its `Connection`; the helpers never see one.
//! - [`arrow_rows`]: the embedding row source (CHIMNEY 10/10 D6) —
//!   one iterator over the JSONL leg and the Arrow IPC leg
//!   (`.arrow` / `.arrows` inputs); the load loop, dedup pre-pass,
//!   `distinct_row_models`, and the mixed audit all read through it.
//! - [`state`]: per-source watermarks living IN the destination DB
//!   (CHIMNEY 10/10 D4) — the `chimney_state` table, incremental
//!   planning (unchanged files skipped by content hash), the
//!   success-only seal, and the target-as-bookmark rebuild/verify.
//!   The ingest pipeline adopts the same table with `doc:`-namespaced
//!   source ids; only the loader is wired end-to-end in this lane.
//! - [`history`]: embedding history — History Mode (SCD2, CHIMNEY
//!   10/10 E9) — the `embedding_history` table: every row version
//!   with a validity interval in run ids (`valid_from` / `valid_to`,
//!   NULL = current), never an overwrite; the current view
//!   (`valid_to IS NULL`) and the rebuild-from-history primitive.
//!   Drift modes (E9) live in `etl-schema` ([`etl_schema::DriftMode`]);
//!   the loader applies them per contract via
//!   [`LoadConfig::drift_overrides`] and records the run's drift in
//!   [`LoadReport::drift`].
//! - [`promotion`]: staged promotion (CHIMNEY 10/10 E8, SQLMesh
//!   virtual environments adapted to a SQLite single-file store):
//!   loads land in a staging copy of prod and promote by atomic
//!   rename; a bad run cannot corrupt prod; rollback restores the
//!   pre-promotion bytes. The `chimney_promotions` ledger lives
//!   in the DB (see [`db::PromotionDb`]) and travels with the
//!   data it describes. The read side — dry-run plan, post-
//!   promotion audit, ledger listing — opens prod read-only
//!   (see [`db::PromotionDbRead`]).
//!
//! The DB schema is FIXED (no schema change, no ALTER). `vector_id` is
//! DROPPED at the DB boundary (no such column — coordinator decision,
//! ledger 14844). The canonical DB
//! (`~/workspace/drive-archive-embed/extracted/drive-run/state.sqlite`) is
//! DENYLISTED — the binary refuses to open it for writing (see
//! [`CANONICAL_DB_DENYLIST`]).

pub mod arrow_rows;
pub mod audit;
pub mod checks;
pub mod cli;
pub mod config;
pub mod db;
pub mod dedup;
pub mod drain;
pub mod history;
pub mod load;
pub mod manifest;
pub mod per_row_dims;
pub mod promotion;
pub mod provenance;
pub mod receipt;
pub mod state;

pub use arrow_rows::*;
pub use audit::*;
pub use checks::*;
pub use config::*;
pub use db::{
    AuditDb, ChecksDb, DrainDb, PromotionDb, PromotionDbRead, ReceiptDb, StateDb,
    SqliteLoadDb, SqliteLoadDbMut,
};
pub use dedup::*;
pub use drain::*;
pub use history::*;
pub use load::*;
pub use manifest::*;
pub use per_row_dims::*;
pub use promotion::*;
pub use provenance::*;
pub use receipt::*;
pub use state::*;

/// The canonical (original run26) DB. The loader NEVER writes here — the
/// working copy is `~/workspace/drive-archive-embed/work/state-2026-11-18.sqlite`.
/// This is the ONE hardcoded path in this crate: a safety guard, not a
/// default (WO-FB3 DO-NOT-TOUCH). The binary refuses any `--db` that
/// resolves (symlinks followed) to this path.
pub const CANONICAL_DB_DENYLIST: &str =
    "/home/hatch/workspace/drive-archive-embed/extracted/drive-run/state.sqlite";

/// True if `db_path` resolves to the denylisted canonical DB. A path that
/// cannot be canonicalized (missing file) is NOT denylisted here — the
/// config validation rejects a missing DB separately.
pub fn is_canonical_db(db_path: &std::path::Path) -> bool {
    let Ok(canon) = std::fs::canonicalize(db_path) else {
        return false;
    };
    let Ok(deny) = std::fs::canonicalize(CANONICAL_DB_DENYLIST) else {
        // Denylist target missing: fall back to a literal comparison so a
        // missing-file denylist can never silently allow the canonical path.
        return canon.to_string_lossy() == CANONICAL_DB_DENYLIST;
    };
    canon == deny
}
