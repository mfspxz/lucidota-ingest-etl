//! WO-FB1-U7 live probe: the REAL fb-embed binary via the REAL
//! `FbEmbedProvider`, 2 chunks per fallback provider (gemini / mistral
//! / cohere). Asserts dims + model ids against the live providers.
//!
//! Gated on `FB_LIVE_PROBE=1` AND `#[ignore]` — spends real quota and
//! needs the provider keys in `~/workspace/keys/`. Run with:
//! `FB_LIVE_PROBE=1 cargo test -p etl-embed --test fb_live_probe -- --ignored`.
//! A failed probe is a FAILED test with the provider error recorded —
//! never a fake pass.

use etl_embed::{EmbedProvider, EmbedRequest, FbEmbedProvider, FallbackProviderConfig, FallbackProviderKind};
use std::path::PathBuf;

fn fb_bin() -> PathBuf {
    // Release binary from THIS worktree's target dir (branch-relative).
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/fb-embed")
}

fn live_probe_enabled() -> bool {
    std::env::var("FB_LIVE_PROBE").as_deref() == Ok("1")
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("etl_fbprobe_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn probe(kind: FallbackProviderKind, expected_dims: usize, expected_model: &str) {
    assert!(live_probe_enabled(), "FB_LIVE_PROBE=1 required");
    let bin = fb_bin();
    assert!(bin.exists(), "fb-embed binary built: {}", bin.display());
    let base = unique_temp_dir(kind.as_cli_arg());
    let scratch = base.join("scratch");
    let run_out = base.join("probe-out.jsonl");
    let cfg = FallbackProviderConfig::live_defaults(kind);
    let provider = FbEmbedProvider::new(bin, scratch, run_out.clone(), cfg)
        .expect("FbEmbedProvider builds");
    let items: Vec<EmbedRequest> = (1..=2)
        .map(|i| EmbedRequest {
            chunk_id: format!("probe-{i}"),
            text: format!("live probe chunk {i}: the city keeps its maps in layers and every layer tells a different story about the same streets."),
        })
        .collect();
    let out = provider.embed_batch(&items).unwrap_or_else(|e| {
        panic!("live probe failed for {}: {e}", kind.as_cli_arg())
    });
    assert_eq!(out.embedded.len(), 2, "both probe chunks embedded");
    assert!(out.rejected.is_empty(), "no rejections on probe texts");
    for r in &out.embedded {
        assert_eq!(r.dimensions, expected_dims, "dims for {}", kind.as_cli_arg());
        assert_eq!(r.vector.len(), expected_dims);
        assert_eq!(r.model, expected_model, "model for {}", kind.as_cli_arg());
        assert!(r.vector.iter().all(|v| v.is_finite()), "finite vectors");
    }
    assert!(run_out.exists(), "run output accumulated");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
#[ignore]
fn live_probe_gemini() {
    probe(FallbackProviderKind::Gemini, 3072, "gemini-embedding-001");
}

#[test]
#[ignore]
fn live_probe_mistral() {
    probe(FallbackProviderKind::Mistral, 1024, "mistral-embed");
}

#[test]
#[ignore]
fn live_probe_cohere() {
    probe(FallbackProviderKind::Cohere, 1024, "embed-english-v3.0");
}
