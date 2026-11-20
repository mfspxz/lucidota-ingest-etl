//! Pin test (C6 pattern, like etl-retrieve's `no_network.rs`):
//! `lancedb` is pinned EXACT (=0.41.0) — the crate manifest must
//! carry the `=` pin and the workspace lockfile must resolve lancedb
//! to exactly 0.41.0. A float or a drifted lock fails this test.
//!
//! The pin record (version + verification date) lives in
//! `etl-lancedb/Cargo.toml`; this test is the enforcement.

use std::path::Path;

fn workspace_root() -> std::path::PathBuf {
    // CARGO_MANIFEST_DIR is etl-lancedb/; the workspace root is its parent.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("etl-lancedb lives in the workspace root")
        .to_path_buf()
}

#[test]
fn lancedb_pinned_exact_in_manifest() {
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
            .expect("read etl-lancedb Cargo.toml");
    assert!(
        manifest.contains("lancedb = \"=0.41.0\""),
        "etl-lancedb/Cargo.toml must pin lancedb = \"=0.41.0\" exactly (never float it)"
    );
}

#[test]
fn lancedb_resolves_to_0_41_0_in_lockfile() {
    let lock =
        std::fs::read_to_string(workspace_root().join("Cargo.lock")).expect("read Cargo.lock");
    // Parse the [[package]] stanzas: find the lancedb stanza and read
    // its version line.
    let mut in_lancedb = false;
    let mut found: Option<String> = None;
    for line in lock.lines() {
        let t = line.trim();
        if t == "[[package]]" {
            in_lancedb = false;
            continue;
        }
        if t == "name = \"lancedb\"" {
            in_lancedb = true;
            continue;
        }
        if in_lancedb && t.starts_with("version = ") {
            found = Some(
                t.trim_start_matches("version = ")
                    .trim_matches('"')
                    .to_string(),
            );
            break;
        }
    }
    assert_eq!(
        found.as_deref(),
        Some("0.41.0"),
        "Cargo.lock must resolve lancedb to exactly 0.41.0"
    );
}
