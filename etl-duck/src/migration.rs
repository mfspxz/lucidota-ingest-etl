//! The v69 one-way migration: plan + open check.
//!
//! DuckDB 2.0 writes storage format **v69** (R3 §2). Files written
//! by 2.0 are unreadable by DuckDB <2.0 — a one-way migration to
//! plan, not a surprise to hit mid-run. The plan itself is a
//! document, not code:
//!
//! [`MIGRATION_PLAN_PATH`] — `docs/v69-migration-plan.md`, shipped
//! in this crate. The steps, in brief: inventory → backup (sha256)
//! → read-only verify → checkpoint (the one-way step) → verify
//! (integrity + row counts) → receipt. Rollback is
//! restore-from-backup ONLY: there is no v69→v68 downgrade.
//!
//! CHIMNEY has zero DuckDB files in production today (the evidence
//! DB is SQLite), so the plan is prospective — the migration is a
//! no-op until the first DuckDB file is written. What this module
//! provides is the plan's executable half: [`open_existing_file`]
//! opens a DuckDB file with this engine and verifies it (the
//! read-only-verify + verify steps), and `tests/migration.rs`
//! proves the core opens a v69 file by round-tripping a file this
//! engine wrote (engine v2.0.x ⇒ storage v69 — R3 §2, plus the
//! `libduckdb-sys` `.duckdb-release` pin `DUCKDB_RELEASE_VERSION
//! =v2.0.0`).
//!
//! There is deliberately NO live migration in this lane: no code
//! here rewrites anyone's DuckDB files. When the first production
//! DuckDB file exists, the plan's steps run by hand (or by a later
//! lane's migration binary), with the backup step first and the
//! receipt step last.

use crate::{DuckCore, EtlDuckError};
use std::path::Path;

/// The storage format version DuckDB 2.0 writes (R3 §2).
pub const STORAGE_FORMAT_VERSION: u32 = 69;

/// Path of the migration plan document, relative to the crate root.
pub const MIGRATION_PLAN_PATH: &str = "docs/v69-migration-plan.md";

/// The migration plan document, embedded at compile time so the
/// "doc exists and is referenced" gate is structural, not a
/// filesystem hope: if the doc is deleted, this crate stops
/// compiling. The migration test asserts on its contents.
pub const MIGRATION_PLAN: &str = include_str!("../docs/v69-migration-plan.md");

/// What opening an existing DuckDB file with this engine found:
/// the engine version that opened it, the tables inside, and the
/// full-scan integrity verdict. This is the plan's verify-step
/// record (step 4): a file that opens, scans clean, and shows the
/// expected tables is a migrated file.
///
/// DuckDB 2.0 has NO `integrity_check` pragma (measured 2026-11-19:
/// `PRAGMA integrity_check` fails with "Pragma Function with name
/// integrity_check does not exist" — that pragma is SQLite's, not
/// DuckDB's). The integrity check is therefore a full `SELECT *`
/// scan of every table: DuckDB verifies block checksums on read,
/// so a scan that completes IS the integrity proof, and any
/// corruption surfaces as a read error (fail-closed: the error
/// propagates, no report is returned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileOpenReport {
    /// The engine version that opened the file (`v2.0.0`).
    pub engine_version: String,
    /// The storage format version this engine writes (69).
    pub storage_format_version: u32,
    /// User tables in the file, sorted.
    pub tables: Vec<String>,
    /// Every table's full scan completed without a read error
    /// (DuckDB verifies block checksums on read — see the struct
    /// docs). Always `true` on a returned report: a failed scan
    /// propagates as an error instead (fail-closed).
    pub integrity_ok: bool,
    /// Row counts per table, in `tables` order.
    pub row_counts: Vec<i64>,
}

/// Open an existing DuckDB file with this engine and verify it
/// (migration plan steps 3–4: open + integrity check + table/row
/// inventory).
///
/// Opens read-write: opening a pre-v69 file with DuckDB 2.0 and
/// checkpointing is exactly the migration step, and even a plain
/// open may write (WAL recovery). Callers running the plan's
/// read-only verify step must copy the file first and open the
/// COPY — never the backup, never the original before backup.
/// The plan document says this twice; the function says it once
/// more here because it is the step most likely to be skipped.
pub fn open_existing_file(path: &Path) -> Result<FileOpenReport, EtlDuckError> {
    if !path.exists() {
        return Err(EtlDuckError::Io {
            what: format!("duckdb file '{}'", path.display()),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
        });
    }
    let core = DuckCore::open_file(path)?;
    let engine_version = core.engine_version()?;
    let conn = core.connection();
    let mut stmt = conn.prepare(
        "SELECT table_name FROM information_schema.tables \
         WHERE table_schema NOT IN ('information_schema', 'pg_catalog') \
         ORDER BY table_name",
    )?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
    let mut tables = Vec::new();
    for row in rows {
        tables.push(row?);
    }
    // Integrity check = full scan of every table (there is no
    // integrity_check pragma in DuckDB 2.0 — see the struct docs).
    // The scan counts rows as it goes, so one pass serves both the
    // integrity verdict and the row inventory. Any read error
    // (corruption) propagates as Err — fail-closed, no report.
    let mut row_counts = Vec::with_capacity(tables.len());
    for table in &tables {
        // Table names come from the catalog, not the caller — but
        // quote them anyway: a hostile table name must not inject.
        let quoted = table.replace('"', "\"\"");
        let mut stmt = conn.prepare(&format!("SELECT * FROM \"{quoted}\""))?;
        let mut rows = stmt.query([])?;
        let mut count: i64 = 0;
        while rows.next()?.is_some() {
            count += 1;
        }
        row_counts.push(count);
    }
    let integrity_ok = true;
    Ok(FileOpenReport {
        engine_version,
        storage_format_version: STORAGE_FORMAT_VERSION,
        tables,
        integrity_ok,
        row_counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migration_plan_doc_is_embedded_and_names_the_steps() {
        // Structural gate: the doc is include_str!'d, so deleting it
        // breaks the build. Content gate: it names every plan step.
        for step in [
            "Step 1",
            "Step 2",
            "Step 3",
            "Step 4",
            "Step 5",
            "v69",
            "one-way",
            "backup",
            "CHECKPOINT",
            "integrity_check",
            "rollback",
        ] {
            assert!(
                MIGRATION_PLAN.contains(step),
                "migration plan is missing {step:?}"
            );
        }
    }

    #[test]
    fn open_missing_file_fails_closed() {
        let err = open_existing_file(Path::new("/nonexistent/nope.duckdb")).unwrap_err();
        assert!(matches!(err, EtlDuckError::Io { .. }), "{err:?}");
    }
}
