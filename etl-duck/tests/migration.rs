//! v69 migration tests: the core opens a v69 file.
//!
//! The migration plan is a document (`docs/v69-migration-plan.md`,
//! embedded as `etl_duck::migration::MIGRATION_PLAN` — deleting it
//! breaks the build; the unit test in `migration.rs` asserts it
//! names every step). These tests prove the plan's executable half:
//!
//! 1. A file written by this engine (v2.0.x ⇒ storage v69)
//!    round-trips through close/reopen with its rows intact.
//! 2. `open_existing_file` verifies it: engine version, table
//!    list, row counts, integrity verdict.
//! 3. The file carries the `DUCK` magic (it is a DuckDB file, not a
//!    SQLite file wearing a `.duckdb` name).
//!
//! This is NOT a live migration: no pre-v69 file exists to migrate
//! (CHIMNEY has zero DuckDB files in production), and no code here
//! rewrites anyone's files. The old-file → 2.0 direction is proven
//! per-file by the plan's Step 3 when the first production file
//! exists.

use etl_duck::migration::{open_existing_file, MIGRATION_PLAN, STORAGE_FORMAT_VERSION};
use etl_duck::DuckCore;
use std::path::PathBuf;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("etl_duck_migration_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn migration_plan_doc_exists_and_is_referenced() {
    // The crate docs reference the plan (lib.rs "The v69 one-way
    // migration" section); this test pins the reference chain:
    // doc file → include_str! → MIGRATION_PLAN const → this test.
    assert!(
        MIGRATION_PLAN.contains("Step 1"),
        "migration plan has no Step 1"
    );
    assert!(
        MIGRATION_PLAN.contains("Step 5"),
        "migration plan has no Step 5"
    );
    assert!(
        MIGRATION_PLAN.contains("one-way"),
        "migration plan does not say one-way"
    );
    // The doc file itself exists on disk next to the crate.
    let doc_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("docs/v69-migration-plan.md");
    assert!(doc_path.exists(), "migration plan doc missing on disk");
    let on_disk = std::fs::read_to_string(&doc_path).expect("doc readable");
    assert_eq!(on_disk, MIGRATION_PLAN, "embedded plan != doc on disk");
}

#[test]
fn core_opens_a_v69_file() {
    let dir = unique_temp_dir("v69");
    let path = dir.join("v69.duckdb");
    // Write the file with this engine (v2.0.x ⇒ v69), then close.
    {
        let core = DuckCore::open_file(&path).expect("create file db");
        core.connection()
            .execute_batch(
                "CREATE TABLE kv(k VARCHAR PRIMARY KEY, v INTEGER); \
                 INSERT INTO kv VALUES ('a', 1), ('b', 2), ('c', 3); \
                 CHECKPOINT;",
            )
            .expect("write rows + checkpoint");
    }
    // It is a DuckDB file (DUCK magic at byte offset 8, measured by
    // the E2 probe 2026-11-19: the first 8 bytes are a per-file
    // checksum that varies between files, "DUCK" follows), not SQLite.
    let bytes = std::fs::read(&path).expect("file readable");
    assert!(
        bytes.len() > 12 && &bytes[8..12] == b"DUCK",
        "file does not carry the DUCK magic at offset 8"
    );
    // Reopen + verify through the migration path.
    let report = open_existing_file(&path).expect("open existing file");
    assert_eq!(report.engine_version, "v2.0.0");
    assert_eq!(report.storage_format_version, STORAGE_FORMAT_VERSION);
    assert_eq!(report.storage_format_version, 69);
    assert!(report.integrity_ok, "full-scan integrity check failed");
    assert_eq!(report.tables, vec!["kv"]);
    assert_eq!(report.row_counts, vec![3]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn file_written_by_this_engine_reopens_with_rows_intact() {
    // A second round-trip shape: VARIANT data in the file (the
    // landing table persisted), reopened and read back identical.
    let dir = unique_temp_dir("v69variant");
    let path = dir.join("variant.duckdb");
    let records = vec![
        serde_json::json!({"id": 1, "v": [1, "x", null]}),
        serde_json::json!({"id": 2, "v": {"nested": true}}),
    ];
    {
        let core = DuckCore::open_file(&path).expect("create file db");
        etl_duck::load_values(&core, "landing", &records).expect("load into file");
        core.connection()
            .execute_batch("CHECKPOINT")
            .expect("checkpoint");
    }
    {
        let core = DuckCore::open_file(&path).expect("reopen file db");
        let back = etl_duck::read_values(&core, "landing").expect("read back");
        assert_eq!(back, records, "VARIANT rows changed across close/reopen");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
