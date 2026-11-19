//! Seeded-secret end-to-end test (CHIMNEY 10/10 C1 / R6 W3).
//!
//! Runs the real `ingest` binary over a corpus seeded with fake
//! secrets and asserts ZERO of them appear in ANY output: data files,
//! receipts (manifest.json, run-summary.json, run-params.json,
//! digest.json, digest.txt), stdout, or stderr. Also asserts the
//! scrub actually ran
//! (`[REDACTED]` present) and that identifiers which are NOT secrets
//! (a SHA-256 hex digest, a UUID, a long code identifier) survive
//! intact — scrubbing must not eat the receipts' hashes.
//!
//! All secrets below are fake, generated for this test; none is a
//! real credential.

use std::path::PathBuf;
use std::process::Command;

// --- Seeded fake secrets (one per scrub shape) ---
const SK: &str = "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890";
const BEARER: &str = "abcDEF1234567890ABCDEF1234567890";
const URL_PW: &str = "hunter2-hunter2";
const GH: &str = "ghp_abcdefghij1234567890ABCDEFGHIJ1234";
const AWS: &str = "AKIAIOSFODNN7EXAMPLE";
const PEM_BODY: &str = "MIIEowIBAAKCAQEA7bq9K8x2vN4mP0sT6uVwXyZ1aBcDeFgHiJkLmNoPqRsTuVwXyZ";
const TOKEN: &str = "aB3xK9mQ2vL7nR4tY8wZ1pD6sF0hJ5cN";
const FM_TOKEN: &str = "FmToKeN1234567890AbCdEfGhIjKlMnOp";
const APIKEY_VAL: &str = "apiKeyValue1234567890ABCD";
const FM_PW: &str = "frontmatter-pw-12345";

const SECRETS: &[&str] = &[
    SK, BEARER, URL_PW, GH, AWS, PEM_BODY, TOKEN, FM_TOKEN, APIKEY_VAL, FM_PW,
];

// --- Controls: identifiers that must SURVIVE scrubbing ---
const HASH: &str = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
const UUID: &str = "123e4567-e89b-12d3-a456-426614174000";
const IDENT: &str = "ThisIsAVeryLongFunctionNameForTestingPurposes1";

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ingest_secret_scrub_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn seeded_secrets_appear_in_zero_outputs() {
    let base = unique_temp_dir("run");
    let corpus = base.join("corpus");
    let out = base.join("out");
    std::fs::create_dir_all(&corpus).unwrap();

    std::fs::write(
        corpus.join("notes.md"),
        format!(
            "# Notes\n\nOpenAI key {SK}\nAuthorization: Bearer {BEARER}\nlogin https://alice:{URL_PW}@internal.example.com/x\nGithub {GH}\nAWS {AWS}\nstandalone token {TOKEN}\napi_key = \"{APIKEY_VAL}\"\n"
        ),
    )
    .unwrap();
    std::fs::write(
        corpus.join("key.md"),
        format!(
            "# Key file\n\n-----BEGIN RSA PRIVATE KEY-----\n{PEM_BODY}\n-----END RSA PRIVATE KEY-----\n"
        ),
    )
    .unwrap();
    std::fs::write(
        corpus.join("frontmatter.md"),
        format!(
            "---\nshare_url: https://bob:{FM_PW}@share.example.com/doc\ntoken: {FM_TOKEN}\n---\n\n# Doc with frontmatter\n\nBody text here.\n"
        ),
    )
    .unwrap();
    std::fs::write(
        corpus.join("clean.md"),
        format!("# Clean\n\nReference {HASH} and {UUID}; see {IDENT}.\n"),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_ingest");
    let output = Command::new(bin)
        .args([
            "--corpus",
            "secret-test",
            "--root",
            corpus.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--no-embed",
            "--run-id",
            "ingest-secret-test-1",
        ])
        .output()
        .expect("run ingest binary");
    assert!(
        output.status.success(),
        "ingest failed: stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();

    // Every output surface: data files, receipts, stdout, stderr.
    let mut surfaces: Vec<(String, String)> = vec![
        ("stdout".into(), stdout.clone()),
        ("stderr".into(), stderr.clone()),
    ];
    for name in [
        "files.jsonl",
        "chunks.jsonl",
        "entities.jsonl",
        "edges.jsonl",
        "manifest.json",
        "run-params.json",
        "run-summary.json",
        // B5 signed digest twins: sealed over pre-scrubbed inputs, so
        // they must carry zero secrets too (and must exist).
        "digest.json",
        "digest.txt",
    ] {
        let text = std::fs::read_to_string(out.join(name))
            .unwrap_or_else(|_| panic!("missing output file {name}"));
        surfaces.push((name.to_string(), text));
    }

    for secret in SECRETS {
        for (surface, text) in &surfaces {
            assert!(
                !text.contains(secret),
                "seeded secret {secret:?} leaked into {surface}"
            );
        }
    }

    // The scrub actually ran (not just empty outputs), and the URL host
    // survived while only the password was redacted.
    let chunks = surfaces
        .iter()
        .find(|(n, _)| n == "chunks.jsonl")
        .map(|(_, t)| t.as_str())
        .unwrap();
    assert!(
        chunks.contains("[REDACTED]"),
        "no redaction marker in chunks.jsonl — scrub did not run?\n{chunks}"
    );
    assert!(
        chunks.contains("internal.example.com"),
        "URL host must survive password redaction"
    );
    // Identifiers survive: hashes, UUIDs, long identifiers are not secrets.
    for control in [HASH, UUID, IDENT] {
        assert!(
            chunks.contains(control),
            "control identifier {control:?} was wrongly scrubbed"
        );
    }
    // The sealed manifest still verifies after scrubbing.
    assert!(
        stdout.contains("\"manifest_valid\": true"),
        "manifest must verify: {stdout}"
    );

    let _ = std::fs::remove_dir_all(&base);
}
