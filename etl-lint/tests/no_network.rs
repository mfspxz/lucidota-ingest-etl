//! Grep-level proof that `etl-lint` has zero network access and zero
//! filesystem writes: no network crate in its manifest, no network or
//! write API token anywhere in its source. This test lives in
//! `tests/` (not `src/`) precisely so the forbidden-token list below
//! is not itself scanned.
//!
//! Reads are allowed: `fs::read_to_string` / `fs::metadata` /
//! `Path::exists` on the config file and the paths it names.

use std::path::Path;

fn manifest_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

#[test]
fn manifest_has_no_network_dependency() {
    let manifest = std::fs::read_to_string(manifest_dir().join("Cargo.toml"))
        .expect("read etl-lint Cargo.toml");
    // The manifest must name no network client crate.
    for dep in ["reqwest", "hyper", "ureq", "curl", "attohttpc", "isahc"] {
        assert!(
            !manifest.contains(dep),
            "etl-lint Cargo.toml must not depend on {dep}"
        );
    }
    // And no async runtime / socket crate either (nothing here needs
    // one; a future dep addition must justify itself).
    for dep in ["tokio", "async-std", "smol", "socket2", "mio"] {
        assert!(
            !manifest.contains(dep),
            "etl-lint Cargo.toml must not depend on {dep}"
        );
    }
}

#[test]
fn source_has_no_network_or_write_calls() {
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
    // Write tokens: file creation / writing / deletion / rename.
    // (Reads — read_to_string, metadata, exists, File::open — are
    // allowed and are NOT on this list.)
    let write_tokens = [
        "fs::write",
        "File::create",
        "create_dir",
        "remove_file",
        "remove_dir",
        "fs::rename",
        "OpenOptions",
        "write_all",
        "set_permissions",
    ];
    for path in files {
        let text = std::fs::read_to_string(&path).expect("read source file");
        for token in network_tokens.iter().chain(write_tokens.iter()) {
            assert!(
                !text.contains(token),
                "{}: forbidden token {token:?} — etl-lint is reads-only, no network, no writes",
                path.display()
            );
        }
    }
}
