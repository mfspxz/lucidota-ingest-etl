//! OpenLineage end-to-end tests (CHIMNEY 10/10 D3).
//!
//! Runs the real `ingest` binary over small fixtures and asserts:
//! - a successful run writes `openlineage.jsonl` next to the digest
//!   with START + COMPLETE sharing one runId, the COMPLETE event
//!   referencing the sealed manifest id, real contract versions, and
//!   the monitor verdicts reused verbatim;
//! - a failing run (an embed binary that exits nonzero) writes START
//!   + FAIL, the FAIL naming the failure — the FAIL event is the
//!   most important one, and it must be emittable from the error
//!   path.
//!
//! Every event must validate against the OpenLineage shape
//! (`etl_lineage::validate_event_json`).
//!
//! Run `cargo build --workspace` before `cargo test --workspace`
//! (the documented verify flow).

use std::path::PathBuf;
use std::process::Command;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ingest_lineage_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn fixture_corpus(base: &PathBuf) -> PathBuf {
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("hello.txt"), "hello pipeline\nworld of graphs\n").unwrap();
    std::fs::write(
        corpus.join("notes.md"),
        "# Notes\n\nSome text about Rust and graphs.\n",
    )
    .unwrap();
    corpus
}

fn run_ingest(corpus: &PathBuf, out: &PathBuf, run_id: &str, extra_args: &[&str]) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_ingest");
    let mut cmd = Command::new(bin);
    cmd.args([
        "--corpus",
        "lineage-test",
        "--root",
        corpus.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--run-id",
        run_id,
    ]);
    cmd.args(extra_args);
    cmd.output().expect("run ingest binary")
}

#[test]
fn successful_run_emits_start_and_complete() {
    let base = unique_temp_dir("ok");
    let corpus = fixture_corpus(&base);
    let out = base.join("out");
    let output = run_ingest(&corpus, &out, "lineage-e2e-1", &["--no-embed"]);
    assert!(
        output.status.success(),
        "ingest failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The lineage file sits next to the digest.
    assert!(out.join("digest.json").is_file());
    let events = etl_lineage::read_events(&out.join("openlineage.jsonl"))
        .expect("lineage file written");
    assert_eq!(events.len(), 2, "one START + one COMPLETE");
    assert_eq!(events[0]["eventType"], "START");
    assert_eq!(events[1]["eventType"], "COMPLETE");
    assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
    assert_eq!(
        events[0]["run"]["runId"],
        etl_lineage::run_uuid("lineage-e2e-1")
    );
    assert_eq!(events[1]["job"]["namespace"], "chimney");
    assert_eq!(events[1]["job"]["name"], "ingest");
    // COMPLETE references the sealed manifest id.
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("manifest.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        events[1]["runFacets"]["lucidota_run"]["manifest_id"],
        manifest["manifest_id"]
    );
    assert_eq!(
        events[1]["runFacets"]["lucidota_run"]["run_id"],
        "lineage-e2e-1"
    );
    // The run version facet is the sealed receipt's version.
    assert_eq!(
        events[1]["runFacets"]["lucidota_run_version"]["run_version"]["commit"],
        manifest["run_version"]["commit"]
    );
    // Real contracts, from the sealed manifest — same list, same
    // versions, never a hardcoded copy.
    let facet_contracts = events[1]["runFacets"]["lucidota_contracts"]["contracts"]
        .as_array()
        .expect("contracts facet is a list");
    assert!(!facet_contracts.is_empty(), "ingest runs carry contracts");
    assert_eq!(
        facet_contracts.len(),
        manifest["contracts"].as_array().unwrap().len()
    );
    for (facet, sealed) in facet_contracts
        .iter()
        .zip(manifest["contracts"].as_array().unwrap())
    {
        assert_eq!(facet["name"], sealed["name"]);
        assert_eq!(facet["version"], sealed["version"]);
    }
    // Monitors reused verbatim: the facet's worst matches the
    // manifest's monitors section.
    assert_eq!(
        events[1]["runFacets"]["lucidota_monitors"]["worst"],
        manifest["monitors"]["worst"]
    );
    // Dataset schema facets reference contracts, never field lists.
    let chunks = events[1]["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|d| d["name"].as_str().unwrap_or("").ends_with("chunks.jsonl"))
        .expect("chunks.jsonl is an output dataset");
    assert_eq!(
        chunks["facets"]["lucidota_schema"]["contract"]["name"],
        "chunk"
    );
    assert!(chunks["facets"]["lucidota_schema"].get("fields").is_none());
    for e in &events {
        assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn failing_run_emits_start_and_fail() {
    let base = unique_temp_dir("fail");
    let corpus = fixture_corpus(&base);
    let out = base.join("out");
    // The embed binary exits nonzero immediately: the embed stage
    // fails, the pipeline fails closed, no manifest is sealed.
    // --allow-egress (D5): without it the run fails at the egress
    // gate (exit 2) before ever reaching the embed stage, and this
    // test would pin the wrong failure.
    let output = run_ingest(
        &corpus,
        &out,
        "lineage-fail-1",
        &["--embed-bin", "/bin/false", "--allow-egress"],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(!out.join("manifest.json").exists(), "no manifest on failure");
    let events = etl_lineage::read_events(&out.join("openlineage.jsonl"))
        .expect("lineage file written even on failure");
    assert_eq!(events.len(), 2, "one START + one FAIL");
    assert_eq!(events[0]["eventType"], "START");
    assert_eq!(events[1]["eventType"], "FAIL");
    assert_eq!(events[0]["run"]["runId"], events[1]["run"]["runId"]);
    assert_eq!(
        events[0]["run"]["runId"],
        etl_lineage::run_uuid("lineage-fail-1")
    );
    let msg = events[1]["runFacets"]["errorMessage"]["message"]
        .as_str()
        .expect("FAIL carries an error message");
    assert!(msg.contains("nv-embed"), "{msg}");
    // A failed run seals nothing: no manifest id, no contracts, no
    // monitors.
    assert!(events[1]["runFacets"]["lucidota_run"]["manifest_id"].is_null());
    assert!(events[1]["runFacets"]["lucidota_contracts"].is_null());
    assert!(events[1]["runFacets"]["lucidota_monitors"].is_null());
    for e in &events {
        assert!(etl_lineage::validate_event_json(e).is_ok(), "{e}");
    }
    let _ = std::fs::remove_dir_all(&base);
}
