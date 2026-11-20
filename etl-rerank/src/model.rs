//! The pinned model artifact: identity, hashes, layout.
//!
//! The reranker runs ONE model: bge-reranker-v2-m3 as its
//! safetensors checkpoint, straight from BAAI on the Hugging
//! Face Hub. The checkpoint is the upstream artifact (Apache-2.0,
//! 568M params, `XLMRobertaForSequenceClassification`, 24 layers,
//! hidden 1024, vocab 250002, max_position_embeddings 8194) — no
//! third-party conversion in the path.
//!
//! Pin, verified 2026-11-20 against the Hub repo itself (git
//! ls-remote for the revision; a metadata-only clone with LFS
//! content skipped for the per-file sha256/size — no weights were
//! downloaded to verify the pin):
//!
//! - Repo: `BAAI/bge-reranker-v2-m3`
//! - Revision: `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` (main HEAD)
//! - Weights: `model.safetensors`, sha256
//!   `d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286`,
//!   2,271,071,852 bytes (fp32).
//! - Tokenizer: `tokenizer.json`, sha256
//!   `69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15`,
//!   17,098,273 bytes.
//! - Config: `config.json` (parsed, architecture-validated, not
//!   hash-enforced — see below).
//!
//! Honest caveats, recorded not buried (see MODEL.md for the full
//! account):
//!
//! - The revision is a HEAD pin, not a tag. BAAI could move main;
//!   the revision + sha256 together still pin the exact bytes,
//!   and the loader records the computed hash of whatever it
//!   loaded, so a moved main is visible, not silent.
//! - `config.json` is NOT hash-enforced: it is parsed and its
//!   architecture fields (`architectures`,
//!   `model_type`) are validated, but an operator may legitimately
//!   hold a config that differs in a cosmetic field. The weights
//!   hash is the identity; the config is the wiring diagram.
//!
//! Enforcement rule: a model directory whose weights hash matches
//! the pin IS the pinned checkpoint, and its tokenizer must match
//! the pinned tokenizer hash too (all-or-nothing). Any other
//! directory is accepted — a self-export or fine-tune — and its
//! computed weights sha256 is recorded in the output meta as
//! provenance, so a substituted or corrupted checkpoint is
//! visible in every output rather than silently accepted. A
//! truncated BAAI download is indistinguishable from a legit
//! fine-tune by name (both are `model.safetensors`); the sha256
//! in the output meta is the audit trail, and operators compare
//! it against this pin.
//!
//! The pin is a parameter ([`Pin`], default [`BAAI_PIN`]) rather
//! than a hardcoded comparison, so tests can exercise the pinned
//! path against a synthetic checkpoint with a pin computed from
//! the fixture itself — the pinned path is tested, not trusted.

use crate::error::RerankError;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

/// The Hub repo the pinned artifact comes from.
pub const MODEL_REPO: &str = "BAAI/bge-reranker-v2-m3";

/// The pinned revision (full commit SHA of main HEAD, verified
/// 2026-11-20).
pub const MODEL_REVISION: &str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e";

/// Short revision, for the model id in output meta.
pub const MODEL_REVISION_SHORT: &str = "953dc6f6";

/// Model id recorded in output meta for the pinned checkpoint.
pub const MODEL_ID: &str = "BAAI/bge-reranker-v2-m3@953dc6f6";

/// Weights file name inside a model directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";

/// sha256 of the pinned `model.safetensors`.
pub const WEIGHTS_SHA256: &str = "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286";

/// Size in bytes of the pinned `model.safetensors`.
pub const WEIGHTS_SIZE: u64 = 2_271_071_852;

/// Tokenizer file name inside a model directory.
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// sha256 of the pinned `tokenizer.json`.
pub const TOKENIZER_SHA256: &str =
    "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15";

/// Size in bytes of the pinned `tokenizer.json`.
pub const TOKENIZER_SIZE: u64 = 17_098_273;

/// Config file name inside a model directory.
pub const CONFIG_FILE: &str = "config.json";

/// Exact fetch command for the pinned artifact, printed by the
/// fix line when no model is configured or the directory is
/// missing. `<dir>` is the operator's choice of local directory.
pub const FETCH_COMMAND: &str = "fetch the pinned artifact with: huggingface-cli download BAAI/bge-reranker-v2-m3 --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir <dir> (fetches model.safetensors, tokenizer.json and config.json); then pass --model-path <dir> (model.safetensors sha256 d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286, 2,271,071,852 bytes; see etl-rerank/MODEL.md)";

/// Largest weights file this crate will read (C2 bounded reads).
/// The pinned fp32 checkpoint is 2,271,071,852 bytes; 4 GiB
/// leaves headroom for a future variant without letting a stray
/// multi-GB file through.
pub const MAX_MODEL_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// A pinned checkpoint: the weights hash + size, the tokenizer
/// hash, and the model id recorded when the weights match.
/// The production pin is [`BAAI_PIN`]; tests build pins from
/// synthetic checkpoints to exercise the pinned path.
#[derive(Debug, Clone, Copy)]
pub struct Pin {
    /// Model id recorded in output meta when the weights match.
    pub model_id: &'static str,
    /// sha256 of the pinned `model.safetensors`.
    pub weights_sha256: &'static str,
    /// Size in bytes of the pinned `model.safetensors`.
    pub weights_size: u64,
    /// sha256 of the pinned `tokenizer.json`.
    pub tokenizer_sha256: &'static str,
}

/// The production pin: the BAAI checkpoint, 2026-11-20.
pub const BAAI_PIN: Pin = Pin {
    model_id: MODEL_ID,
    weights_sha256: WEIGHTS_SHA256,
    weights_size: WEIGHTS_SIZE,
    tokenizer_sha256: TOKENIZER_SHA256,
};

/// Provenance of a verified weights file: its computed hash and
/// size, and whether it matches the pin.
#[derive(Debug, Clone)]
pub struct WeightsProvenance {
    /// Computed sha256 of the weights file.
    pub sha256: String,
    /// Size in bytes of the weights file.
    pub size: u64,
    /// True when the file matches the pin (hash AND size).
    pub pinned: bool,
}

/// sha256 of a file, streamed in 64 KiB chunks (bounded memory
/// regardless of file size). The caller enforces the size cap
/// before hashing.
pub fn sha256_file(path: &Path) -> Result<String, RerankError> {
    let mut file = std::fs::File::open(path).map_err(|source| RerankError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf).map_err(|source| RerankError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// The three files a model directory must contain.
#[derive(Debug, Clone)]
pub struct ModelFiles {
    /// `config.json`.
    pub config: PathBuf,
    /// `model.safetensors`.
    pub weights: PathBuf,
    /// `tokenizer.json`.
    pub tokenizer: PathBuf,
}

/// Resolve the three file paths of a model directory. Existence
/// is checked by the loader, per file, so the error names the
/// file that is actually missing.
pub fn model_files(dir: &Path) -> ModelFiles {
    ModelFiles {
        config: dir.join(CONFIG_FILE),
        weights: dir.join(WEIGHTS_FILE),
        tokenizer: dir.join(TOKENIZER_FILE),
    }
}

/// Verify a weights file: size cap, then hash + size against the
/// pin. A mismatch is NOT an error — the file is an unpinned
/// checkpoint and its computed hash is the provenance. The
/// caller enforces the tokenizer hash only when `pinned` is
/// true.
pub fn verify_weights(path: &Path, pin: &Pin) -> Result<WeightsProvenance, RerankError> {
    if !path.is_file() {
        return Err(RerankError::WeightsMissing(
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| path.to_path_buf()),
        ));
    }
    let meta = std::fs::metadata(path).map_err(|source| RerankError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    if meta.len() > MAX_MODEL_BYTES {
        return Err(RerankError::ModelTooLarge {
            path: path.to_path_buf(),
            bytes: meta.len(),
            limit: MAX_MODEL_BYTES,
        });
    }
    let sha256 = sha256_file(path)?;
    let pinned = sha256 == pin.weights_sha256 && meta.len() == pin.weights_size;
    Ok(WeightsProvenance {
        sha256,
        size: meta.len(),
        pinned,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fetch_command_names_repo_revision_and_files() {
        assert!(FETCH_COMMAND.contains(MODEL_REPO));
        assert!(FETCH_COMMAND.contains(MODEL_REVISION));
        assert!(FETCH_COMMAND.contains("model.safetensors"));
        assert!(FETCH_COMMAND.contains("tokenizer.json"));
        assert!(FETCH_COMMAND.contains("--model-path"));
        assert!(FETCH_COMMAND.contains(WEIGHTS_SHA256));
    }

    #[test]
    fn model_files_resolve_the_three_names() {
        let files = model_files(Path::new("/m"));
        assert_eq!(files.config, Path::new("/m/config.json"));
        assert_eq!(files.weights, Path::new("/m/model.safetensors"));
        assert_eq!(files.tokenizer, Path::new("/m/tokenizer.json"));
    }

    #[test]
    fn sha256_file_matches_known_vector() {
        let dir = std::env::temp_dir().join(format!("etl_rerank_sha_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("x");
        std::fs::write(&f, b"abc").unwrap();
        // sha256("abc").
        assert_eq!(
            sha256_file(&f).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn verify_weights_classifies_pinned_and_unpinned() {
        let dir = std::env::temp_dir().join(format!("etl_rerank_vw_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("model.safetensors");
        std::fs::write(&f, b"abc").unwrap();
        let sha = sha256_file(&f).unwrap();
        // Unpinned against the production pin (a 3-byte file is
        // not the 2.27 GB checkpoint): accepted, not an error.
        let prov = verify_weights(&f, &BAAI_PIN).unwrap();
        assert!(!prov.pinned);
        assert_eq!(prov.sha256, sha);
        assert_eq!(prov.size, 3);
        // Pinned when the pin is built from the file itself.
        let pin = Pin {
            model_id: "test-pin",
            weights_sha256: Box::leak(sha.clone().into_boxed_str()),
            weights_size: 3,
            tokenizer_sha256: "unused",
        };
        let prov = verify_weights(&f, &pin).unwrap();
        assert!(prov.pinned);
        // Missing file is an error.
        let missing = dir.join("nope.safetensors");
        assert!(matches!(
            verify_weights(&missing, &BAAI_PIN).unwrap_err(),
            RerankError::WeightsMissing(_)
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
