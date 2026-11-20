//! Version-pin tests: the 2.0 LTS line, proven two ways.
//!
//! 1. The RUNNING engine reports `SELECT version()` = `v2.0.0`
//!    (the LTS release; `DuckCore` already asserts the `v2.0.`
//!    prefix on open — this test pins the exact release).
//! 2. The workspace `Cargo.lock` resolves `duckdb` and
//!    `libduckdb-sys` to exactly `1.20000.2` (the crate version
//!    that encodes engine v2.0.0), from crates.io — no git/path
//!    override, no floating resolution.
//!
//! If DuckDB ships a 2.0.1 patch, BOTH tests fail until the pin is
//! deliberately moved (workspace `Cargo.toml` + this file + the
//! crate docs, together). That is the point of a pin test.

use etl_duck::DuckCore;
use std::path::PathBuf;

const PINNED_CRATE_VERSION: &str = "1.20000.2";
const PINNED_ENGINE_VERSION: &str = "v2.0.0";

#[test]
fn engine_version_is_v200() {
    let core = DuckCore::open_in_memory().expect("duck core opens");
    let version = core.engine_version().expect("version query");
    assert_eq!(
        version, PINNED_ENGINE_VERSION,
        "engine is not the pinned 2.0.0 LTS release"
    );
}

#[test]
fn cargo_lock_pins_duckdb_crates() {
    let lock_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("Cargo.lock");
    let lock_text = std::fs::read_to_string(&lock_path).expect("Cargo.lock readable");
    let lock: toml::Value = toml::from_str(&lock_text).expect("Cargo.lock parses as TOML");
    let packages = lock
        .get("package")
        .and_then(|p| p.as_array())
        .expect("lock has [[package]] entries");
    let find = |name: &str| {
        packages
            .iter()
            .find(|p| p.get("name").and_then(|n| n.as_str()) == Some(name))
            .unwrap_or_else(|| panic!("Cargo.lock has no package '{name}'"))
    };
    for name in ["duckdb", "libduckdb-sys"] {
        let pkg = find(name);
        let version = pkg.get("version").and_then(|v| v.as_str()).unwrap_or("");
        assert_eq!(
            version, PINNED_CRATE_VERSION,
            "Cargo.lock pins {name} to {version}, not {PINNED_CRATE_VERSION}"
        );
        let source = pkg.get("source").and_then(|s| s.as_str()).unwrap_or("");
        assert!(
            source.starts_with("registry+https://github.com/rust-lang/crates.io-index"),
            "{name} source is not crates.io: {source}"
        );
    }
}
