//! Monitored-ingest end-to-end test (CHIMNEY 10/10 C8ing).
//!
//! Runs the real `ingest` binary over the standard 2-file fixture
//! (the same hello.txt + notes.md as etl-pipeline's
//! `fixture_corpus`) and asserts the digest carries REAL five-pillar
//! verdicts — freshness from the fixture mtimes, volume from the
//! stage counts, quality from the (genuinely empty) quarantine,
//! schema from the recorded contracts, lineage from the sealed
//! receipt chain — never "monitors: not recorded". A clean run
//! shows no spurious WARNs: worst is OK.
//!
//! Note on quality: the 1-of-2 quarantine the etl-pipeline path
//! shows on this fixture is a PARSE-stage property (u2 format
//! detection rejects hello.txt); the ingest path has no format
//! gate, and chunk contract violations are unreachable from real
//! files (frontmatter values are strings by construction), so the
//! ingest path genuinely quarantines nothing here. The quality
//! pillar honestly reports zero — it does not borrow the other
//! path's quarantine. The wiring that WOULD surface a genuine
//! quarantine is proven at the Pipeline level instead (ingest-etl
//! `monitored_run_surfaces_chunk_quarantine_events`, a real
//! ChunkStage contract violation).

use std::path::PathBuf;
use std::process::Command;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("ingest_monitored_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn digest_on_standard_fixture_carries_real_monitor_verdicts() {
    let base = unique_temp_dir("run");
    let corpus = base.join("corpus");
    let out = base.join("out");
    std::fs::create_dir_all(&corpus).unwrap();

    std::fs::write(corpus.join("hello.txt"), "hello pipeline\nworld of graphs\n").unwrap();
    std::fs::write(corpus.join("notes.md"), "# Notes\n\nSome text about Rust and graphs.\n")
        .unwrap();

    let bin = env!("CARGO_BIN_EXE_ingest");
    let output = Command::new(bin)
        .args([
            "--corpus",
            "monitored-test",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--no-embed",
            "--run-id",
            "ingest-monitored-1",
        ])
        .output()
        .expect("run ingest binary");
    assert!(
        output.status.success(),
        "ingest failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let text = std::fs::read_to_string(out.join("digest.txt")).expect("digest.txt written");
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("digest.json")).expect("digest.json written"),
    )
    .expect("digest.json parses");

    // The digest is sealed and the twins agree.
    assert!(etl_digest::RunDigest::verify_json(&json), "digest seal verifies");
    assert!(
        etl_digest::verify_twins(&text, &json),
        "text and JSON twins must carry the same numbers:\n{text}"
    );

    // Real verdicts, not "not recorded".
    assert!(!text.contains("not recorded"), "{text}");
    assert!(text.contains("worst monitor verdict: OK"), "{text}");
    assert_eq!(json["worst"], "ok");
    let m = &json["monitors"];
    assert_eq!(m["run_id"], "ingest-monitored-1");

    // Freshness from the fixture mtimes (written seconds ago).
    assert_eq!(m["pillars"]["freshness"]["status"], "ok");
    assert_eq!(m["pillars"]["freshness"]["details"]["inputs"], 2);
    assert_eq!(m["pillars"]["freshness"]["details"]["newest_age_days"], 0);

    // Volume from the stage counts: 2 files in, 7 stages.
    assert_eq!(m["pillars"]["volume"]["status"], "ok");
    assert_eq!(m["pillars"]["volume"]["details"]["inputs"], 2);
    assert_eq!(
        m["pillars"]["volume"]["details"]["stages"]
            .as_array()
            .expect("stage list")
            .len(),
        7
    );

    // Quality: the ingest path genuinely quarantines nothing on this
    // fixture — the pillar honestly reports zero.
    assert_eq!(m["pillars"]["quality"]["status"], "ok");
    assert_eq!(m["pillars"]["quality"]["details"]["quarantined_records"], 0);
    assert_eq!(m["pillars"]["quality"]["details"]["quarantine_events"], 0);
    assert_eq!(json["rejected_total"], 0);

    // Schema from the recorded contracts (D2: the --no-embed run
    // seals the nine LoadStage contracts; embedding is enforced
    // only when the stage is enabled, so it is not claimed here).
    assert_eq!(m["pillars"]["schema"]["status"], "ok");
    let contracts = m["pillars"]["schema"]["details"]["contracts"]
        .as_array()
        .expect("contracts list");
    assert_eq!(
        contracts
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "chained-line@1.0.0",
            "chunk@1.1.0",
            "edge@1.0.0",
            "entity@1.0.0",
            "file@1.0.0",
            "filemeta@1.0.0",
            "manifest@1.2.0",
            "quarantine@1.0.0",
            "run-params@1.0.0",
        ],
        "schema pillar must list every sealed contract, sorted"
    );

    // Lineage from the seal: 7 stages in order, chain verified.
    assert_eq!(m["pillars"]["lineage"]["status"], "ok");
    assert_eq!(m["pillars"]["lineage"]["details"]["chain_verified"], true);
    let executed = m["pillars"]["lineage"]["details"]["stages_executed"]
        .as_array()
        .expect("stage list");
    assert_eq!(executed.len(), 7);
    assert_eq!(executed[0], "walk");
    assert_eq!(executed[6], "load");

    // The sealed manifest carries the same monitors section.
    let manifest: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(out.join("manifest.json")).expect("manifest.json written"),
    )
    .expect("manifest.json parses");
    assert_eq!(manifest["monitors"]["worst"], "ok");
    assert_eq!(manifest["monitors"]["pillars"]["schema"]["status"], "ok");

    // Clean run: no spurious WARNs or FAILs anywhere in the digest text.
    assert!(!text.contains("WARN"), "{text}");
    assert!(!text.contains("FAIL"), "{text}");

    let _ = std::fs::remove_dir_all(&base);
}
