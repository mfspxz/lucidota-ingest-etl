//! Grep-level proof that `etl-rerank` has zero network access:
//! no network crate in its manifest, no network API token
//! anywhere in its source, and exact pins for its ML
//! dependencies. This test lives in `tests/` (not `src/`)
//! precisely so the forbidden-token list below is not itself
//! scanned.
//!
//! The whole tree is crates.io only: candle is pure Rust (no
//! dylib download, no build-time network beyond the registry),
//! and the model weights are the operator's fetch, never the
//! crate's. (The rejected ort path needed a build-time dylib
//! download from pyke.io — one more reason it is not here.)
//!
//! Also pins the test-only boundary: production modules never
//! reference the synthetic fixture.

use std::path::Path;

fn manifest_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

#[test]
fn manifest_has_no_network_dependency() {
    let manifest = std::fs::read_to_string(manifest_dir().join("Cargo.toml"))
        .expect("read etl-rerank Cargo.toml");
    for dep in ["reqwest", "hyper", "ureq", "curl", "attohttpc", "isahc"] {
        assert!(
            !manifest.contains(dep),
            "etl-rerank Cargo.toml must not depend on {dep}"
        );
    }
    for dep in ["tokio", "async-std", "smol", "socket2", "mio"] {
        assert!(
            !manifest.contains(dep),
            "etl-rerank Cargo.toml must not depend on {dep}"
        );
    }
}

#[test]
fn manifest_pins_ml_dependencies_exact_and_has_no_ort() {
    let manifest = std::fs::read_to_string(manifest_dir().join("Cargo.toml"))
        .expect("read etl-rerank Cargo.toml");
    for dep in [
        "candle-core = \"=0.11.1\"",
        "candle-nn = \"=0.11.1\"",
        "candle-transformers = \"=0.11.1\"",
        "tokenizers = \"=0.23.2\"",
    ] {
        assert!(
            manifest.contains(dep),
            "etl-rerank Cargo.toml must pin {dep} exactly"
        );
    }
    // No 1.0.0 RC line for tokenizers.
    assert!(
        !manifest.contains("1.0.0-rc"),
        "etl-rerank Cargo.toml must not use the tokenizers 1.0.0 RC line"
    );
    // No ort dependency line (the manifest COMMENTS document why
    // ort is not used; a dependency line would be a different
    // thing entirely).
    for line in manifest.lines() {
        let trimmed = line.trim_start();
        assert!(
            !trimmed.starts_with("ort ") && !trimmed.starts_with("ort="),
            "etl-rerank Cargo.toml must not depend on ort (line: {line})"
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
                "{}: forbidden token {token:?} — etl-rerank is local-only, no network",
                path.display()
            );
        }
    }
}

#[test]
fn production_code_never_calls_the_fixture() {
    // The synthetic fixture is test support. If a production
    // module referenced it, a fake model could reach the run path
    // (the C7 failure shape). lib.rs may DECLARE the module
    // (`pub mod fixture;`); no production file may USE it.
    let src_dir = manifest_dir().join("src");
    for name in ["lib.rs", "error.rs", "model.rs", "reranker.rs"] {
        let text = std::fs::read_to_string(src_dir.join(name)).expect("read source file");
        assert!(
            !text.contains("fixture::"),
            "production file {name} must not reference fixture:: — the synthetic model is test-only"
        );
    }
}
