# etl-rerank — the pinned model artifact

The reranker runs ONE model: **bge-reranker-v2-m3** (BAAI,
Apache-2.0, 568M params, XLM-RoBERTa-large cross-encoder) as
its safetensors checkpoint, scored locally on CPU with candle.
This document is the pin: repo, revision, hashes, fetch
commands, and the honest caveats. The loader enforces the pin
in `src/model.rs`; this file is the human-readable half.

## The pin

| Item | Value |
|---|---|
| Hub repo | `BAAI/bge-reranker-v2-m3` |
| Revision | `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` (main HEAD) |
| Licence | Apache-2.0 (upstream checkpoint, no conversion in the path) |
| Verified | 2026-11-20, against the Hub repo itself (see below) |

Weights — `model.safetensors` (fp32, single file):

| Item | Value |
|---|---|
| sha256 | `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286` |
| Size | 2,271,071,852 bytes (~2.1 GiB) |

Tokenizer — `tokenizer.json`:

| Item | Value |
|---|---|
| sha256 | `69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15` |
| Size | 17,098,273 bytes |

Config — `config.json` (parsed + architecture-validated, not
hash-enforced): `XLMRobertaForSequenceClassification`,
`xlm-roberta`, 24 layers, hidden 1024, 16 heads,
intermediate 4096, vocab 250002, `max_position_embeddings`
8194, `pad_token_id` 1, one output label.

## Fetch

```sh
huggingface-cli download BAAI/bge-reranker-v2-m3 \
  --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e \
  --local-dir <dir>
```

Then:

```sh
chimney retrieve --db state.sqlite --query "..." --rerank \
  --model-path <dir>
```

Or set `CHIMNEY_RERANKER_MODEL=<dir>` once and pass only
`--rerank`.

Verify by hand any time:

```sh
sha256sum <dir>/model.safetensors <dir>/tokenizer.json
# d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286
# 69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15
```

The loader verifies the same hashes on every load — the manual
check is for the operator's own confidence, not a substitute.

## How the pin was verified (2026-11-20)

- Revision: `git ls-remote` on the Hub repo returned HEAD =
  `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`.
- Hashes/sizes: a metadata-only clone (`GIT_LFS_SKIP_SMUDGE=1`,
  `--depth 1`) — the LFS pointer files carry the content sha256
  and size for every file, without downloading any weights. No
  model weights were downloaded to establish this pin.
- Architecture cross-check: `config.json` at the pinned
  revision says `XLMRobertaForSequenceClassification`,
  `xlm-roberta`, 24 layers, hidden 1024, vocab 250002,
  `max_position_embeddings` 8194, one output label — the
  cross-encoder contract the loader validates.

## Why candle (and why not ort)

ort was the preferred engine and is NOT used here, because ort
does not build on this VM. The evidence, all 2026-11-20:

- Every ort 1.x release is YANKED on crates.io (1.13.0–1.16.3),
  so only the 2.0 RC line resolves.
- Every resolvable ort-sys (2.0.0-rc.0 through rc.15) downloads
  its ONNX Runtime shared library from pyke.io at build time
  (`cdn.pyke.io` in rc.15, `parcel.pyke.io` in rc.0 — checked
  both dist tables / build scripts).
- That host returns **HTTP 403 (Cloudflare)** for this VM's
  egress IP, proven four ways: the ort-sys build script itself
  (ureq), curl HEAD, curl with a browser User-Agent, and a
  post-approval retry. The user approved the pyke.io download
  and it still 403s — the block is the CDN's IP policy, not
  our approval.
- There is no system libonnxruntime on the box, and ort-sys
  cannot build the runtime from source.

The task's candle fallback ("ONLY if ort does not build here")
therefore applies. Candle is pure Rust + crates.io: no dylib
download, no build-time network beyond the registry, no
approval needed. The model class is candle-transformers'
built-in `XLMRobertaForSequenceClassification`, which matches
HuggingFace's weight layout and forward (tanh classification
head over the `[CLS]` state).

## The ONNX pin, recorded for environments where ort builds

The ONNX export was pinned before the ort block was found, and
the pin is still valid for any environment whose egress
reaches pyke.io. It is NOT used by this crate (no ort
dependency, no ONNX code path), but it is recorded here so the
work is not lost:

- Repo: `onnx-community/bge-reranker-v2-m3-ONNX`,
  revision `6f5ff65298512715a1e669753bc754d2bc8f367b`
  (main HEAD, verified 2026-11-19).
- Primary: `onnx/model_quantized.onnx` (dynamic int8, single
  file), sha256
  `912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d`,
  570,727,094 bytes. `onnx/model_int8.onnx` is byte-identical.
- Tokenizer: `tokenizer.json`, sha256
  `8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3`,
  17,082,900 bytes.
- Caveats: the onnx-community org is NOT Hub-verified and the
  repo declares no licence of its own (the underlying weights
  are BAAI's Apache-2.0 checkpoint); the fp32 variant's
  external weights (`onnx/model.onnx_data`, 2,271,088,656
  bytes, sha256
  `f009aa6c6cf21986fd7e0021fa66b20ccce27abc6900a57c7109c8496811bcbe`)
  are loaded by ONNX Runtime, not hash-verified by a loader.
  Full variant table (8 variants) was in the pre-switch
  `src/model.rs`; the git history of this branch holds it.

## Caveats (recorded, not buried)

1. **The revision is a HEAD pin, not a tag.** BAAI could move
   main; the revision + sha256 together still pin the exact
   bytes, and the loader records the computed hash of whatever
   it loaded, so a moved main is visible, not silent.
2. **`config.json` is NOT hash-enforced.** It is parsed and its
   architecture fields are validated, but an operator may
   legitimately hold a config that differs in a cosmetic field.
   The weights hash is the identity; the config is the wiring
   diagram.
3. **A truncated BAAI download looks like a fine-tune.** Every
   weights file is named `model.safetensors`, so a corrupt
   download and a legitimate self-export are indistinguishable
   by name — both load as unpinned checkpoints. The mitigation
   is the sha256 recorded in the output meta: compare it
   against this pin. A mismatch is visible in every reranked
   result, never silent.
4. **No real-model test runs in the default suite.** The
   default tests use a synthetic safetensors fixture (see
   `src/fixture.rs`). Real-model proof is the `#[ignore]`d
   test in `tests/real_model.rs`, run manually with the pinned
   artifact present (procedure in that file).

## Contract the loader validates

- Directory layout: `config.json` + `model.safetensors` +
  `tokenizer.json`, all three present.
- Config: `architectures` contains
  `XLMRobertaForSequenceClassification`, `model_type` is
  `xlm-roberta`; the numeric fields parse into candle's
  `xlm_roberta::Config`.
- Weights: size cap 4 GiB; sha256 computed on every load;
  pinned iff hash + size match the pin.
- Tokenizer: hash-enforced when the weights are pinned.
- Forward: `input_ids` + `attention_mask` + all-zero
  `token_type_ids` in, one f32 logits tensor `[batch, 1]` out.
- Max pair length: 512 tokens by default (longest-first
  truncation), clamped to 8..=8192.
