//! Grep-level proof that `etl-lineage` has zero network access: no
//! network crate in its manifest, no network API token anywhere in
//! its source. This test lives in `tests/` (not `src/`) precisely so
//! the forbidden-token list below is not itself scanned.
//!
//! Unlike `etl-lint` (reads-only), this crate WRITES files by design
//! — it appends `openlineage.jsonl` in the run dir — so no write
//! tokens are banned here. The ban is network-only: lineage is local
//! JSONL, and no transport may ever be added to this crate.

use std::path::Path;

fn manifest_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

#[test]
fn manifest_has_no_network_dependency() {
    let manifest = std::fs::read_to_string(manifest_dir().join("Cargo.toml"))
        .expect("read etl-lineage Cargo.toml");
    // The manifest must name no network client crate.
    for dep in ["reqwest", "hyper", "ureq", "curl", "attohttpc", "isahc"] {
        assert!(
            !manifest.contains(dep),
            "etl-lineage Cargo.toml must not depend on {dep}"
        );
    }
    // And no async runtime / socket crate either (nothing here needs
    // one; a future dep addition must justify itself).
    for dep in ["tokio", "async-std", "smol", "socket2", "mio"] {
        assert!(
            !manifest.contains(dep),
            "etl-lineage Cargo.toml must not depend on {dep}"
        );
    }
}

#[test]
fn source_has_no_network_calls() {
    let src_dir = manifest_dir().join("src");
    let mut files = Vec::new();
    let mut stack = vec![src_dir];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("read src dir") {
            let entry = entry.expect("read dir entry");
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "rs") {
                files.push(path);
            }
        }
    }
    assert!(!files.is_empty(), "no Rust sources found under src/");

    // Network tokens: client crates, std sockets, process spawning
    // of network tools (curl/wget), and env-based URL fetching.
    // (Bare "http" is NOT a token: _schemaURL values are https URLs
    // by design — a URL string is not a network call.)
    let network_tokens = [
        "reqwest",
        "hyper",
        "ureq",
        "std::net",
        "TcpStream",
        "TcpListener",
        "UdpSocket",
        "SocketAddr",
        "tokio",
        "Command::new",
    ];
    for path in files {
        let text = std::fs::read_to_string(&path).expect("read source file");
        for token in network_tokens {
            assert!(
                !text.contains(token),
                "{}: forbidden token {token:?} — etl-lineage is local-only, no network",
                path.display()
            );
        }
    }
}
