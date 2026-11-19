//! CLI smoke tests (CHIMNEY 10/10 B2): `--help` / `--version` exit 0
//! with non-empty output on the `chimney` binary, every subcommand,
//! and every thin shim binary; plus shim<->subcommand equivalence
//! (same args, same behavior).
//!
//! The shim binaries are resolved from the same target dir as the
//! `chimney` binary, so run `cargo build --workspace` before
//! `cargo test --workspace` (the documented verify flow) — the tests
//! fail loudly, naming the missing binary, if a shim was never built.

use std::path::PathBuf;
use std::process::{Command, Stdio};

const SUBCOMMANDS: &[&str] = &[
    "ingest",
    "nv-embed",
    "fb-embed",
    "cf-embed",
    "merge-embeddings",
    "etl-load-embeddings",
    "etl-rpm-rs",
];

fn chimney() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_chimney"))
}

/// A shim binary from the same target dir as `chimney`.
fn shim(name: &str) -> PathBuf {
    let p = chimney()
        .parent()
        .expect("chimney binary has a parent dir")
        .join(name);
    assert!(
        p.exists(),
        "shim binary missing: {} (run `cargo build --workspace` first)",
        p.display()
    );
    p
}

fn tmpdir(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "chimney_cli_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn assert_help_and_version(bin: &PathBuf, args_prefix: &[&str], label: &str) {
    for flag in ["--help", "--version"] {
        let mut cmd = Command::new(bin);
        cmd.args(args_prefix).arg(flag);
        let out = cmd.output().unwrap_or_else(|e| panic!("{label} {flag}: spawn failed: {e}"));
        assert!(
            out.status.success(),
            "{label} {flag}: exit {} (stderr: {})",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            !stdout.trim().is_empty(),
            "{label} {flag}: empty stdout"
        );
        if flag == "--version" {
            assert!(
                stdout.contains("0.1.0"),
                "{label} --version must print the crate version: {stdout:?}"
            );
        }
        if flag == "--help" {
            assert!(
                stdout.contains("Example"),
                "{label} --help must include an example invocation: {stdout:?}"
            );
        }
    }
}

#[test]
fn top_level_help_and_version() {
    assert_help_and_version(&chimney(), &[], "chimney");
    // Top-level help lists every subcommand.
    let out = Command::new(chimney()).arg("--help").output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    for sub in SUBCOMMANDS {
        assert!(
            stdout.contains(sub),
            "chimney --help must list subcommand {sub}: {stdout:?}"
        );
    }
}

#[test]
fn no_subcommand_is_a_usage_error() {
    let out = Command::new(chimney()).output().unwrap();
    assert_eq!(out.status.code(), Some(2), "bare chimney must exit 2");
    assert!(
        !String::from_utf8_lossy(&out.stderr).trim().is_empty(),
        "bare chimney must print usage to stderr"
    );
}

#[test]
fn every_subcommand_help_and_version() {
    for sub in SUBCOMMANDS {
        assert_help_and_version(&chimney(), &[sub], &format!("chimney {sub}"));
    }
}

#[test]
fn every_shim_help_and_version() {
    for name in SUBCOMMANDS {
        let bin = shim(name);
        assert_help_and_version(&bin, &[], name);
    }
}

#[test]
fn shim_and_subcommand_usage_errors_agree() {
    // nv-embed with no args: both must exit 2 with the same usage
    // text (modulo the program name clap prints).
    for name in ["nv-embed", "merge-embeddings"] {
        let shim_out = Command::new(shim(name)).output().unwrap();
        let sub_out = Command::new(chimney()).arg(name).output().unwrap();
        assert_eq!(shim_out.status.code(), Some(2), "{name} shim: no args must exit 2");
        assert_eq!(sub_out.status.code(), Some(2), "chimney {name}: no args must exit 2");
        let normalize = |s: String| {
            s.replace(&format!("chimney-{name}"), name)
                .replace(&format!("chimney {name}"), name)
        };
        let shim_err = normalize(String::from_utf8_lossy(&shim_out.stderr).into_owned());
        let sub_err = normalize(String::from_utf8_lossy(&sub_out.stderr).into_owned());
        assert_eq!(shim_err, sub_err, "{name}: usage stderr must agree after bin-name normalization");
        assert!(shim_err.contains("Usage"), "{name}: usage must name Usage: {shim_err:?}");
    }
    // fb-embed with an unknown provider: the error text is ours, so it
    // must be byte-identical between shim and subcommand.
    let shim_out = Command::new(shim("fb-embed"))
        .args(["nope", "in.jsonl", "out.jsonl", "model.json"])
        .output()
        .unwrap();
    let sub_out = Command::new(chimney())
        .args(["fb-embed", "nope", "in.jsonl", "out.jsonl", "model.json"])
        .output()
        .unwrap();
    assert_eq!(shim_out.status.code(), Some(2));
    assert_eq!(sub_out.status.code(), Some(2));
    assert_eq!(shim_out.stderr, sub_out.stderr);
    assert!(String::from_utf8_lossy(&shim_out.stderr).contains("unknown provider: nope"));
}

#[test]
fn merge_shim_and_subcommand_are_byte_identical() {
    let base = tmpdir("merge");
    let noembed = base.join("noembed");
    std::fs::create_dir_all(&noembed).unwrap();
    let chunks = concat!(
        "{\"line_hash\":\"x\",\"payload\":{\"chunk_id\":\"c0\",\"text\":\"hello\"},\"prev_hash\":\"GENESIS\",\"record_id\":\"r0\",\"seq\":0}\n",
        "{\"line_hash\":\"y\",\"payload\":{\"chunk_id\":\"c1\",\"text\":\"world\"},\"prev_hash\":\"x\",\"record_id\":\"r1\",\"seq\":1}\n",
    );
    std::fs::write(noembed.join("chunks.jsonl"), chunks).unwrap();
    std::fs::write(noembed.join("files.jsonl"), "{\"n\":2}\n").unwrap();
    std::fs::write(noembed.join("run-params.json"), "{\"corpus\":\"t\"}").unwrap();
    let emb = base.join("emb.jsonl");
    std::fs::write(
        &emb,
        "{\"chunk_id\":\"c0\",\"embedding\":[0.1,0.2]}\n{\"chunk_id\":\"c1\",\"embedding\":[0.3,0.4]}\n",
    )
    .unwrap();
    let out_shim = base.join("out-shim");
    let out_sub = base.join("out-sub");
    for (bin, args, out) in [
        (shim("merge-embeddings"), vec![], &out_shim),
        (
            chimney(),
            vec!["merge-embeddings".to_string()],
            &out_sub,
        ),
    ] {
        let mut cmd = Command::new(bin);
        cmd.args(&args)
            .arg(noembed.to_str().unwrap())
            .arg(emb.to_str().unwrap())
            .arg(out.to_str().unwrap())
            .arg("test-model");
        let o = cmd.output().unwrap();
        assert!(
            o.status.success(),
            "merge failed: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(
            String::from_utf8_lossy(&o.stdout).contains("[merge] done: 2 chunks"),
            "merge stdout: {}",
            String::from_utf8_lossy(&o.stdout)
        );
    }
    // Every output file byte-identical between shim and subcommand.
    let mut names: Vec<String> = std::fs::read_dir(&out_shim)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, vec!["chunks.jsonl", "files.jsonl", "run-params.json"]);
    for name in &names {
        let a = std::fs::read(out_shim.join(name)).unwrap();
        let b = std::fs::read(out_sub.join(name)).unwrap();
        assert_eq!(a, b, "{name} differs between shim and subcommand");
    }
    // The merged chunks carry the embedding fields.
    let merged = std::fs::read_to_string(out_sub.join("chunks.jsonl")).unwrap();
    assert!(merged.contains("\"embedding_dim\":2"), "{merged}");
    assert!(merged.contains("\"embedding_model\":\"test-model\""), "{merged}");
}

#[test]
fn ingest_shim_and_subcommand_data_files_agree() {
    let base = tmpdir("ingest");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    std::fs::write(corpus.join("a.md"), "# A\n\nHello world.\n").unwrap();
    std::fs::write(corpus.join("b.md"), "# B\n\nSecond file here.\n").unwrap();
    let out_shim = base.join("out-shim");
    let out_sub = base.join("out-sub");
    for (bin, args, out) in [
        (shim("ingest"), vec![], &out_shim),
        (chimney(), vec!["ingest".to_string()], &out_sub),
    ] {
        let mut cmd = Command::new(bin);
        cmd.args(&args)
            .args([
                "--corpus",
                "equiv",
                "--root",
                corpus.to_str().unwrap(),
                "--out",
                out.to_str().unwrap(),
                "--no-embed",
                "--run-id",
                "ingest-equiv-1",
            ]);
        let o = cmd.output().unwrap();
        assert!(
            o.status.success(),
            "ingest failed: stdout={} stderr={}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
    }
    // Data files are deterministic: byte-identical between shim and
    // subcommand. (run-summary.json carries wall-clock ms, so it is
    // excluded by design.)
    for name in ["files.jsonl", "chunks.jsonl", "entities.jsonl", "edges.jsonl"] {
        let a = std::fs::read(out_shim.join(name)).unwrap();
        let b = std::fs::read(out_sub.join(name)).unwrap();
        assert_eq!(a, b, "{name} differs between shim and subcommand");
    }
}

#[test]
fn rpm_shim_and_subcommand_protocol_agree() {
    let base = tmpdir("rpm");
    let op = |state: &str| {
        format!("{{\"op\":\"peek\",\"state\":{state:?},\"rpm\":39,\"now\":0}}")
    };
    let mut outputs = Vec::new();
    for (i, bin, args) in [
        (0, shim("etl-rpm-rs"), vec![]),
        (1, chimney(), vec!["etl-rpm-rs".to_string()]),
    ] {
        let state = base.join(format!("rpm{i}.json"));
        let mut child = Command::new(bin)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let input = format!(
            "{}\n{{\"op\":\"acquire\",\"state\":{:?},\"rpm\":39,\"n\":1,\"now\":0}}\n",
            op(state.to_str().unwrap()),
            state.to_str().unwrap()
        );
        use std::io::Write as _;
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "rpm run {i} failed");
        outputs.push(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    assert_eq!(outputs[0], outputs[1], "rpm protocol output must agree");
    assert!(outputs[0].contains("\"granted\":true"), "{}", outputs[0]);
}
