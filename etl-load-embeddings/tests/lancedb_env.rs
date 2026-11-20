//! Env-fallback test for the LanceDB mirror path (E3).
//!
//! Lives in `tests/` (its own process) deliberately: it mutates
//! process env (`CHIMNEY_LANCEDB_PATH`), which unit tests must never
//! do — parallel unit tests in the same process would race the var.
//! This binary runs one test, sequentially, in isolation.

use etl_load_embeddings::{LoadConfig, LANCEDB_PATH_ENV};

#[test]
fn lancedb_path_env_fallback() {
    // Unset: resolve_defaults leaves the mirror disabled.
    // SAFETY: this test binary runs a single test in its own
    // process; no other test in this process touches env.
    std::env::remove_var(LANCEDB_PATH_ENV);
    let mut cfg = LoadConfig::mixed();
    cfg.resolve_defaults();
    assert!(
        cfg.lancedb_path.is_none(),
        "unset env must leave lancedb_path None"
    );

    // Set: resolve_defaults fills the path from the env var.
    let want = "/tmp/chimney-test-lancedb-store";
    std::env::set_var(LANCEDB_PATH_ENV, want);
    let mut cfg = LoadConfig::mixed();
    cfg.resolve_defaults();
    assert_eq!(
        cfg.lancedb_path.as_deref(),
        Some(std::path::Path::new(want)),
        "env var must fill lancedb_path"
    );

    // An explicitly configured path always wins over the env var.
    let mut cfg = LoadConfig::mixed();
    cfg.lancedb_path = Some(std::path::PathBuf::from("/tmp/explicit-store"));
    cfg.resolve_defaults();
    assert_eq!(
        cfg.lancedb_path.as_deref(),
        Some(std::path::Path::new("/tmp/explicit-store")),
        "explicit config must win over the env var"
    );

    // An empty env value is unset.
    std::env::set_var(LANCEDB_PATH_ENV, "   ");
    let mut cfg = LoadConfig::mixed();
    cfg.resolve_defaults();
    assert!(
        cfg.lancedb_path.is_none(),
        "blank env must leave lancedb_path None"
    );

    std::env::remove_var(LANCEDB_PATH_ENV);
}
