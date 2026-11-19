//! End-to-end tests for manifest-only sources (lane E7). These use
//! only the public API: manifests are YAML text/files, never Rust
//! struct literals — the YAML-only property is the point.

use etl_sources::{
    fetch, lint_manifest_file, lint_manifest_text, load_manifest, manifest_dir, FetchOptions,
};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "etl-sources-e2e-{}-{}-{}",
        std::process::id(),
        tag,
        n
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn no_auth(_name: &str) -> Option<String> {
    None
}

/// A brand-new source, defined ONLY by a YAML string written in this
/// test: no Rust struct, no code change, no new kind. The engine
/// fetches it end to end. If adding a source ever needs Rust again,
/// this test is where that shows up first.
#[test]
fn yaml_only_new_source_needs_no_rust() {
    let dir = temp_dir("yaml-only");
    let corpus = dir.join("notes");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("one.md"), b"# one\n").unwrap();
    std::fs::write(corpus.join("two.md"), b"# two\n").unwrap();
    std::fs::write(corpus.join("ignore.txt"), b"not md\n").unwrap();

    // The ENTIRE source definition is this YAML string.
    let yaml = format!(
        "version: 1\nname: yaml-only-probe\nkind: directory\nlocation: notes\nschedule: weekly\n\
         options:\n  include_extensions: [md]\n  max_depth: 1\n\
         output:\n  dataset: probe-dataset\n  contract:\n    name: file\n    version: 1.0.0\n"
    );
    let manifest_path = dir.join("probe.yaml");
    std::fs::write(&manifest_path, &yaml).unwrap();

    let findings = lint_manifest_text(&yaml, &dir);
    assert!(findings.is_empty(), "probe manifest should lint clean: {findings:?}");
    let manifest = load_manifest(&manifest_path).unwrap();
    assert_eq!(manifest.name, "yaml-only-probe");
    let out = fetch(
        &manifest,
        &manifest_dir(&manifest_path),
        &no_auth,
        &FetchOptions::local(1_700_000_000),
    )
    .unwrap();
    assert_eq!(out.source_name, "yaml-only-probe");
    assert_eq!(out.dataset, "probe-dataset");
    assert_eq!(out.fetched_at, 1_700_000_000);
    assert_eq!(out.items.len(), 2);
    assert!(out.items.iter().all(|i| i.uri.ends_with(".md")));
    assert!(out.items.iter().any(|i| i.bytes == b"# one\n"));
    assert!(out.items.iter().any(|i| i.bytes == b"# two\n"));

    let _ = std::fs::remove_dir_all(&dir);
}

/// The proof source: `manifests/corpus-md.yaml` — the pipeline's
/// corpus source converted to a manifest — runs end to end from its
/// manifest through the shared engine.
#[test]
fn proof_source_runs_end_to_end_from_its_manifest() {
    let manifest_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("manifests")
        .join("corpus-md.yaml");
    assert!(manifest_path.is_file(), "proof manifest missing: {}", manifest_path.display());

    let findings = lint_manifest_file(&manifest_path);
    assert!(findings.is_empty(), "proof manifest should lint clean: {findings:?}");
    let manifest = load_manifest(&manifest_path).unwrap();
    assert_eq!(manifest.name, "corpus-inputs");
    let out = fetch(
        &manifest,
        &manifest_dir(&manifest_path),
        &no_auth,
        &FetchOptions::local(1_700_000_000),
    )
    .unwrap();
    assert_eq!(out.dataset, "chimney-corpus");
    assert_eq!(out.contract.name, "file");
    assert_eq!(out.contract.version, "1.0.0");

    // The known fixture file is fetched, with real bytes and a real
    // hash; every item is a .jsonl under corpus-inputs.
    assert!(
        !out.items.is_empty(),
        "proof source fetched zero items from corpus-inputs"
    );
    let sample = out
        .items
        .iter()
        .find(|i| i.uri.ends_with("corpus-inputs/hypertimeline-sample.jsonl"))
        .expect("hypertimeline-sample.jsonl must be fetched");
    let on_disk = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("corpus-inputs")
            .join("hypertimeline-sample.jsonl"),
    )
    .unwrap();
    assert_eq!(sample.bytes, on_disk);
    assert_eq!(sample.size_bytes, on_disk.len() as u64);
    for item in &out.items {
        assert!(item.uri.contains("corpus-inputs/"), "{}", item.uri);
        assert!(item.uri.ends_with(".jsonl"), "{}", item.uri);
        assert_eq!(item.sha256.len(), 64);
        assert_eq!(item.id.len(), 64);
    }
    // Deterministic order: sorted by URI.
    let uris: Vec<_> = out.items.iter().map(|i| &i.uri).collect();
    let mut sorted = uris.clone();
    sorted.sort();
    assert_eq!(uris, sorted);
}

/// An `http` source fetches end to end against a local fixture
/// server (std TcpListener — no external network, no new deps). The
/// auth resolver is asked BY NAME and the token reaches the server
/// as a Bearer header.
#[test]
fn http_source_fetches_from_local_fixture_server() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 4096];
        let n = stream.read(&mut buf).unwrap();
        let request = String::from_utf8_lossy(&buf[..n]).to_string();
        let body = b"{\"hello\": \"tinsel\"}";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(response.as_bytes()).unwrap();
        stream.write_all(body).unwrap();
        stream.flush().unwrap();
        request
    });

    let yaml = format!(
        "version: 1\nname: local-http\nkind: http\nlocation: http://127.0.0.1:{}/feed\nschedule: once\n\
         auth_ref: FIXTURE_TOKEN\noutput:\n  dataset: http-dataset\n  contract:\n    name: file\n    version: 1.0.0\n",
        addr.port()
    );
    let findings = lint_manifest_text(&yaml, Path::new("."));
    assert!(findings.is_empty(), "http manifest should lint clean: {findings:?}");
    let manifest = etl_sources::parse_manifest_text(&yaml).unwrap();

    // The resolver records the NAME it was asked for — proof the
    // engine resolves auth by name and never sees a value in YAML.
    let asked_for = std::cell::RefCell::new(Vec::new());
    let out = fetch(
        &manifest,
        Path::new("."),
        &|name| {
            asked_for.borrow_mut().push(name.to_string());
            Some("fixture-secret-value".to_string())
        },
        &FetchOptions::with_egress(1_700_000_000),
    )
    .unwrap();
    assert_eq!(asked_for.borrow().as_slice(), ["FIXTURE_TOKEN"]);
    assert_eq!(out.items.len(), 1);
    assert_eq!(out.items[0].bytes, b"{\"hello\": \"tinsel\"}");
    assert_eq!(out.items[0].uri, format!("http://127.0.0.1:{}/feed", addr.port()));

    let request = server.join().unwrap();
    assert!(request.starts_with("GET /feed HTTP/1.1"), "{request}");
    // Header names arrive lowercase (hyper normalizes them).
    assert!(
        request
            .to_ascii_lowercase()
            .contains("authorization: bearer fixture-secret-value"),
        "{request}"
    );
}

/// An `http` source whose endpoint answers 4xx/5xx fails closed
/// with HttpStatus (no silent empty fetch).
#[test]
fn http_error_status_fails_closed() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut buf = [0u8; 1024];
        let _ = stream.read(&mut buf);
        stream
            .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
        stream.flush().unwrap();
    });
    let yaml = format!(
        "version: 1\nname: local-err\nkind: http\nlocation: http://127.0.0.1:{}/nope\nschedule: once\n\
         output:\n  dataset: d\n  contract:\n    name: file\n    version: 1.0.0\n",
        addr.port()
    );
    let manifest = etl_sources::parse_manifest_text(&yaml).unwrap();
    let err = fetch(&manifest, Path::new("."), &no_auth, &FetchOptions::with_egress(0)).unwrap_err();
    assert!(
        matches!(err, etl_sources::FetchError::HttpStatus { status: 503, .. }),
        "{err}"
    );
    server.join().unwrap();
}
