//! Egress-gate end-to-end tests (CHIMNEY 10/10 D5): the real `ingest`
//! shim fails closed on an embed-enabled run without a per-run
//! opt-in, and records the per-batch provenance tuples in
//! run-summary.json when opted in.
//!
//! Zero network in every case: the embed step runs against a stub
//! `nv-embed` (a shell script writing fake 3-dim vectors + a
//! model.json with one `egress_batches` entry), never the real
//! provider. The stub proves the driver forwards `--allow-egress`
//! (it logs its argv) and that the tuples flow child → EmbedStage →
//! run-summary.json.

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_ingest"))
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "ingest_gate_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Two-file corpus (two chunks — one per file).
fn corpus(base: &PathBuf) -> PathBuf {
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("a.md"), "# A\n\nHello world.\n").unwrap();
    std::fs::write(corpus.join("b.md"), "# B\n\nSecond file here.\n").unwrap();
    corpus
}

/// Stub nv-embed: fake 3-dim vectors, argv logged, model.json with
/// one `egress_batches` entry (D5). Ignores any extra args (the
/// forwarded `--allow-egress` is arg 5).
const STUB_NV_EMBED: &str = r#"#!/bin/sh
# $1=in.jsonl $2=out.jsonl $3=model.json $4=model [$5=--allow-egress]
printf '%s\n' "$@" > "$(dirname "$0")/argv.log"
: > "$2"
while IFS= read -r line; do
  cid=$(printf '%s' "$line" | sed -n 's/.*"chunk_id"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
  printf '{"chunk_id":"%s","embedding":[0.1,0.2,0.3],"model":"stub","model_version":"stub"}\n' "$cid" >> "$2"
done < "$1"
printf '{"model":"stub","dims":3,"egress_batches":[{"batch_index":0,"chunks":2,"provenance":{"provider":"nvidia","model":"stub","config":"stub/passage/float32","content_hash":"abababababababababababababababababababababababababababababababab"}}]}\n' > "$3"
"#;

fn stub(base: &PathBuf) -> PathBuf {
    let stub = base.join("fake-nv-embed");
    std::fs::write(&stub, STUB_NV_EMBED).unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    stub
}

fn ingest_cmd(corpus: &PathBuf, out: &PathBuf, stub: &PathBuf) -> Command {
    let mut cmd = Command::new(bin());
    cmd.args([
        "--corpus",
        "gate",
        "--root",
        corpus.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
        "--embed-bin",
        stub.to_str().unwrap(),
        "--run-id",
        "ingest-gate-1",
    ])
    .env_remove("CHIMNEY_ALLOW_EGRESS");
    cmd
}

fn run_summary(out: &PathBuf) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(out.join("run-summary.json")).unwrap()).unwrap()
}

#[test]
fn embed_enabled_without_opt_in_fails_closed_before_the_pipeline() {
    let base = tmpdir("denied");
    let corpus = corpus(&base);
    let out = base.join("out");
    let stub = stub(&base);
    let o = ingest_cmd(&corpus, &out, &stub).output().unwrap();
    assert_eq!(o.status.code(), Some(2), "gate denial must exit 2");
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert!(stderr.contains("egress not allowed"), "{stderr:?}");
    assert!(stderr.contains("integrate.api.nvidia.com"), "{stderr:?}");
    assert!(stderr.contains("Fix: "), "{stderr:?}");
    assert!(stderr.contains("--allow-egress"), "{stderr:?}");
    // The pipeline never started: no out dir, no stub invocation.
    assert!(!out.exists(), "gated run must not create the out dir");
    assert!(!base.join("argv.log").exists(), "the child must never spawn");
}

#[test]
fn allow_egress_flag_forwards_and_receipts_tuples() {
    let base = tmpdir("flag");
    let corpus = corpus(&base);
    let out = base.join("out");
    let stub = stub(&base);
    let o = ingest_cmd(&corpus, &out, &stub)
        .arg("--allow-egress")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "opt-in run must succeed: stdout={} stderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    // The driver forwarded the opt-in to the child.
    let argv = std::fs::read_to_string(base.join("argv.log")).unwrap();
    let argv: Vec<&str> = argv.lines().collect();
    assert_eq!(argv.len(), 5, "child argv: {argv:?}");
    assert_eq!(argv[4], "--allow-egress");
    // The tuples flowed child → EmbedStage → run-summary.json.
    let summary = run_summary(&out);
    assert_eq!(summary["egress_opt_in"], "flag");
    assert_eq!(summary["embed_enabled"], true);
    let batches = summary["egress_batches"].as_array().unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0]["batch_index"], 0);
    assert_eq!(batches[0]["chunks"], 2);
    assert_eq!(batches[0]["provenance"]["provider"], "nvidia");
    assert_eq!(batches[0]["provenance"]["model"], "stub");
    assert_eq!(batches[0]["provenance"]["config"], "stub/passage/float32");
    assert_eq!(summary["chunks"], 2);
}

#[test]
fn env_opt_in_receipts_the_run_as_env() {
    let base = tmpdir("env");
    let corpus = corpus(&base);
    let out = base.join("out");
    let stub = stub(&base);
    let o = ingest_cmd(&corpus, &out, &stub)
        .env("CHIMNEY_ALLOW_EGRESS", "1")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "env opt-in run must succeed: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let summary = run_summary(&out);
    assert_eq!(summary["egress_opt_in"], "env");
    assert_eq!(summary["egress_batches"].as_array().unwrap().len(), 1);
    // The flag is still forwarded to the child (the driver resolves
    // the opt-in from either source and passes the flag explicitly).
    let argv = std::fs::read_to_string(base.join("argv.log")).unwrap();
    assert!(argv.lines().any(|l| l == "--allow-egress"), "{argv:?}");
}

#[test]
fn no_embed_runs_need_no_opt_in() {
    let base = tmpdir("noembed");
    let corpus = corpus(&base);
    let out = base.join("out");
    let stub = stub(&base);
    let o = ingest_cmd(&corpus, &out, &stub)
        .arg("--no-embed")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "--no-embed run must succeed without opt-in: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    let summary = run_summary(&out);
    assert_eq!(summary["embed_enabled"], false);
    assert!(summary["egress_opt_in"].is_null());
    assert_eq!(summary["egress_batches"], serde_json::json!([]));
    assert!(!base.join("argv.log").exists(), "no child spawn on --no-embed");
}

#[test]
fn embeddings_file_runs_need_no_opt_in() {
    // A pre-computed embeddings file attaches vectors without any
    // provider call, so no opt-in is needed — and no tuples are
    // recorded (nothing was sent by this run).
    let base = tmpdir("embfile");
    let corpus = corpus(&base);
    let out = base.join("out");
    let stub = stub(&base);
    // Embeddings for both chunks (chunk_ids are content hashes — the
    // file must join, so generate it from a prior --no-embed run's
    // chunks.jsonl... simpler: run the stub once by hand over the
    // chunk list is overkill. Instead, run ingest WITH the stub and
    // opt-in first, harvest its chunks' embeddings, then re-run with
    // --embeddings-file. The harvest run's out dir is scratch.)
    let scratch = base.join("scratch");
    let o = ingest_cmd(&corpus, &scratch, &stub)
        .arg("--allow-egress")
        .output()
        .unwrap();
    assert!(o.status.success(), "harvest run must succeed");
    // Build the embeddings file from the scratch chunks.jsonl: each
    // line's payload carries chunk_id + embedding + embedding_model.
    let chunks = std::fs::read_to_string(scratch.join("chunks.jsonl")).unwrap();
    let mut emb = String::new();
    for line in chunks.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        let p = &v["payload"];
        emb.push_str(
            &serde_json::to_string(&serde_json::json!({
                "chunk_id": p["chunk_id"],
                "embedding": p["embedding"],
                "model": p["embedding_model"],
                "model_version": p["embedding_model_version"],
            }))
            .unwrap(),
        );
        emb.push('\n');
    }
    let emb_file = base.join("emb.jsonl");
    std::fs::write(&emb_file, emb).unwrap();
    // Now the real run: --embeddings-file, no opt-in, no embed-bin
    // needed at all (pass a nonexistent one to prove it is not used).
    let o = Command::new(bin())
        .args([
            "--corpus",
            "gate",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--embeddings-file",
            emb_file.to_str().unwrap(),
            "--run-id",
            "ingest-gate-2",
        ])
        .env_remove("CHIMNEY_ALLOW_EGRESS")
        .output()
        .unwrap();
    assert!(
        o.status.success(),
        "--embeddings-file run must succeed without opt-in: stdout={} stderr={}",
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    let summary = run_summary(&out);
    assert_eq!(summary["embed_enabled"], true);
    assert!(summary["egress_opt_in"].is_null());
    assert_eq!(summary["egress_batches"], serde_json::json!([]));
}
