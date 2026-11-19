//! WO-FB6-U4 live proof: the REAL Cloudflare pair (bge-m3 + qwen3)
//! against the live CF AI proxy. 200 short chunks via m3 + 20 long
//! chunks via qwen3 (the low end of U4's 200-500 / 20-50 range),
//! routed by the pair's own token estimator (chars/4; <=448 -> m3,
//! 449-7168 -> qwen3). Records per-model counts, dims, and the neuron
//! usage the proxy reports (usage may be null for m3 — `None` means
//! "not reported", never zero).
//!
//! Gated on `CF_LIVE_PROBE=1` AND `#[ignore]` — spends real neurons
//! against the 2000/day seed budget and needs `CF_AI_PROXY_KEY` in
//! `~/workspace/keys/` + the cf-embed binary. Run with:
//! `CF_LIVE_PROBE=1 cargo test -p etl-embed --test cf_live_proof -- --ignored`.
//! Proof JSON lands in
//! `~/workspace/drive-archive-embed/fb-durable/cf-live-proof/`.
//! A full shard via CF is FORBIDDEN (~22k neurons > 10k/day budget).

use etl_embed::cf_provider::{CfEmbedModel, CfProxyProvider, CfProxyProviderPair};
use etl_embed::{EmbedProvider, EmbedRequest, ProviderError};
use std::path::PathBuf;

fn cf_bin() -> PathBuf {
    // Release binary from THIS worktree's target dir (branch-relative).
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/release/cf-embed")
}

fn live_probe_enabled() -> bool {
    std::env::var("CF_LIVE_PROBE").as_deref() == Ok("1")
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("etl_cfproof_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
#[ignore]
fn cf_live_proof_200_short_20_long() {
    assert!(live_probe_enabled(), "CF_LIVE_PROBE=1 required");
    let bin = cf_bin();
    assert!(bin.exists(), "cf-embed binary built: {}", bin.display());
    let base = unique_temp_dir("u4");
    let scratch = base.join("scratch");
    std::fs::create_dir_all(&scratch).unwrap();
    let short = CfProxyProvider::new(CfEmbedModel::BgeM3, 32, scratch.clone(), bin.clone())
        .expect("m3 provider builds");
    let long = CfProxyProvider::new(CfEmbedModel::Qwen3, 32, scratch.clone(), bin.clone())
        .expect("qwen3 provider builds");
    let pair = CfProxyProviderPair::new(short, long);

    // Short: ~400 chars -> ~100 est tokens -> m3. Long: ~3000 chars ->
    // ~750 est tokens -> qwen3 (well under the 7168 away-gate).
    let mut items: Vec<EmbedRequest> = Vec::with_capacity(220);
    for i in 1..=200 {
        items.push(EmbedRequest {
            chunk_id: format!("cf-short-{i:03}"),
            text: format!("Cloudflare short chunk {i}: the harbour keeps its boats in rows and every row knows the tide by heart. Short text for the m3 model, well under the token gate."),
        });
    }
    let long_text = "Cloudflare long chunk. ".repeat(120); // ~3000 chars
    for i in 1..=20 {
        items.push(EmbedRequest {
            chunk_id: format!("cf-long-{i:02}"),
            text: format!("{long_text} Record {i} carries the long-form pattern."),
        });
    }

    let mut embedded = 0usize;
    let mut m3 = 0usize;
    let mut qwen3 = 0usize;
    let mut neurons_total = 0f64;
    let mut neurons_reported = 0usize;
    let mut prompt_tokens_total = 0u64;
    let mut routed_away = 0usize;
    for batch in items.chunks(32) {
        let out = pair.embed_batch(batch).unwrap_or_else(|e: ProviderError| {
            panic!("CF live proof batch failed: {e}")
        });
        embedded += out.embedded.len();
        routed_away += out.routed_away.len();
        for r in &out.embedded {
            match r.model.as_str() {
                "@cf/baai/bge-m3" => {
                    m3 += 1;
                    assert_eq!(r.dimensions, 1024, "m3 dims");
                }
                "@cf/qwen/qwen3-embedding-0.6b" => {
                    qwen3 += 1;
                    assert_eq!(r.dimensions, 1024, "qwen3 dims");
                }
                other => panic!("unexpected CF model in response: {other}"),
            }
            assert!(r.vector.iter().all(|v| v.is_finite()), "finite vectors");
            if let Some(n) = r.neurons {
                neurons_total += n;
                neurons_reported += 1;
            }
            if let Some(t) = r.prompt_tokens {
                prompt_tokens_total += t;
            }
        }
        assert!(out.rejected.is_empty(), "no rejections on proof texts");
    }
    assert_eq!(embedded, 220, "all 220 chunks embedded");
    assert_eq!(m3, 200, "200 via m3");
    assert_eq!(qwen3, 20, "20 via qwen3");
    assert_eq!(routed_away, 0, "nothing routed away");

    let proof = serde_json::json!({
        "provider": "cloudflare",
        "short_chunks": 200,
        "long_chunks": 20,
        "m3_embedded": m3,
        "qwen3_embedded": qwen3,
        "routed_away": routed_away,
        "neurons_total_reported": neurons_total,
        "neurons_reported_chunks": neurons_reported,
        "prompt_tokens_total_reported": prompt_tokens_total,
    });
    eprintln!("CF_LIVE_PROOF {}", serde_json::to_string(&proof).unwrap());
    let art = PathBuf::from("/home/hatch/workspace/drive-archive-embed/fb-durable/cf-live-proof");
    std::fs::create_dir_all(&art).unwrap();
    std::fs::write(art.join("cf-live-proof.json"), serde_json::to_string_pretty(&proof).unwrap())
        .unwrap();
    let _ = std::fs::remove_dir_all(&base);
}
