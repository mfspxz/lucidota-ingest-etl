//! The [`DuckCore`] handle: one DuckDB connection, hardened.
//!
//! Every connection this crate opens gets the same hardening, applied
//! in [`DuckCore::open_in_memory`] / [`DuckCore::open_file`]:
//!
//! - `autoinstall_known_extensions=false` +
//!   `autoload_known_extensions=false` — the core never downloads an
//!   extension at run time (deterministic offline operation; R3 §5
//!   finding 5). The JSON extension this crate needs is statically
//!   linked via the `json` feature, so nothing is lost.
//! - `memory_limit='1GiB'` — a runaway query fails instead of OOMing
//!   the shared box.
//! - The engine version is asserted against the pinned 2.0 LTS line
//!   on open ([`DuckCore::assert_lts_line`]): the core refuses to
//!   run on any other engine version, because the v69 storage
//!   format, the VARIANT semantics, and the migration plan all
//!   assume 2.0.

use crate::EtlDuckError;
use std::path::Path;

/// The pinned engine line: DuckDB 2.0 LTS. `SELECT version()`
/// reports `v2.0.0` (no patch suffix on the LTS release).
pub const ENGINE_LINE_PREFIX: &str = "v2.0.";

/// One DuckDB connection, hardened on open.
///
/// `DuckCore` is deliberately small: it owns the connection and the
/// hardening, and exposes [`DuckCore::connection`] for the transform
/// modules ([`crate::records`], [`crate::dedup`]) to run their SQL
/// through. It is NOT `Sync`: `duckdb::Connection` is `Send` but the
/// core is used single-threaded by the batch pipeline (one core per
/// load / per transform call), and no shared-mutable handle is
/// offered.
pub struct DuckCore {
    conn: duckdb::Connection,
}

impl DuckCore {
    /// Open an in-memory database, hardened. The dedup shadow leg
    /// and all tests use this; no file is ever created.
    pub fn open_in_memory() -> Result<Self, EtlDuckError> {
        let conn = duckdb::Connection::open_in_memory()?;
        let core = Self { conn };
        core.harden()?;
        Ok(core)
    }

    /// Open (or create) a DuckDB file, hardened. Used by the v69
    /// migration path ([`crate::migration::open_existing_file`]) and
    /// by callers that need a persistent transform store. The file
    /// this engine writes is storage format v69 — see
    /// `docs/v69-migration-plan.md` before pointing this at a file
    /// an older DuckDB must still read.
    pub fn open_file(path: &Path) -> Result<Self, EtlDuckError> {
        let conn = duckdb::Connection::open(path)?;
        let core = Self { conn };
        core.harden()?;
        Ok(core)
    }

    /// The hardening every connection gets: offline + bounded +
    /// version-pinned. Runs once, at open.
    fn harden(&self) -> Result<(), EtlDuckError> {
        self.conn.execute_batch(
            "SET autoinstall_known_extensions=false; \
             SET autoload_known_extensions=false; \
             SET memory_limit='1GiB';",
        )?;
        self.assert_lts_line()?;
        Ok(())
    }

    /// The running engine's version string (`SELECT version()`),
    /// e.g. `v2.0.0`.
    pub fn engine_version(&self) -> Result<String, EtlDuckError> {
        let version: String = self
            .conn
            .query_row("SELECT version()", [], |row| row.get(0))?;
        Ok(version)
    }

    /// Assert the running engine is the pinned 2.0 LTS line.
    /// Returns the version string on success; fails closed with
    /// [`EtlDuckError::WrongEngineVersion`] otherwise.
    pub fn assert_lts_line(&self) -> Result<String, EtlDuckError> {
        let version = self.engine_version()?;
        if !version.starts_with(ENGINE_LINE_PREFIX) {
            return Err(EtlDuckError::WrongEngineVersion(version));
        }
        Ok(version)
    }

    /// The underlying connection, for the transform modules' SQL.
    /// Callers must not `SET` their way out of the hardening (no
    /// extension installs, no memory-limit raise) — the SQL this
    /// crate runs is reviewed against that rule.
    pub fn connection(&self) -> &duckdb::Connection {
        &self.conn
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn in_memory_core_opens_and_reports_lts_engine() {
        let core = DuckCore::open_in_memory().expect("in-memory open");
        let version = core.engine_version().expect("version query");
        assert!(
            version.starts_with(ENGINE_LINE_PREFIX),
            "engine version {version} is not the pinned 2.0 LTS line"
        );
        assert_eq!(core.assert_lts_line().unwrap(), version);
    }

    #[test]
    fn hardening_disables_extension_downloads() {
        let core = DuckCore::open_in_memory().expect("in-memory open");
        // The settings read back false: a later INSTALL/LOAD of a
        // non-statically-linked extension fails instead of fetching.
        let autoinstall: bool = core
            .connection()
            .query_row(
                "SELECT current_setting('autoinstall_known_extensions')::BOOLEAN",
                [],
                |row| row.get(0),
            )
            .expect("setting reads");
        let autoload: bool = core
            .connection()
            .query_row(
                "SELECT current_setting('autoload_known_extensions')::BOOLEAN",
                [],
                |row| row.get(0),
            )
            .expect("setting reads");
        assert!(!autoinstall, "autoinstall must be off");
        assert!(!autoload, "autoload must be off");
    }

    #[test]
    fn memory_limit_is_set() {
        let core = DuckCore::open_in_memory().expect("in-memory open");
        let limit: String = core
            .connection()
            .query_row("SELECT current_setting('memory_limit')", [], |row| {
                row.get(0)
            })
            .expect("setting reads");
        assert_eq!(limit, "1.0 GiB", "memory_limit must be 1GiB, got {limit}");
    }
}
