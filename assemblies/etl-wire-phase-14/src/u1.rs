use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use organelle_contracts::{Batch, Stage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A single synthetic document produced by the generator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticDoc {
    pub doc_id: String,
    pub language: String,
    pub text: String,
    pub token_count: usize,
}

/// Aggregate statistics computed FROM the generated documents (D18).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusStats {
    pub doc_count: usize,
    pub total_tokens: usize,
    pub languages: Vec<String>,
    pub per_language_counts: Vec<(String, usize)>,
    pub corpus_hash: String,
}

/// The full synthetic corpus payload emitted alongside the Batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticCorpus {
    pub seed: String,
    pub docs: Vec<SyntheticDoc>,
    pub stats: CorpusStats,
}

/// Multilingual pool — deliberately excludes 'en' per WO-150.
const LANGUAGE_POOL: [&str; 6] = ["de", "fr", "es", "it", "pt", "nl"];

/// Deterministic 64-bit FNV-1a hash of a byte slice.
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic pseudo-random stream derived from a seed.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Rng {
            state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    fn next_range(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % (n as u64)) as usize
    }
}

const WORD_POOL: [&str; 24] = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
    "phi", "chi", "psi", "omega",
];

fn generate_corpus(seed: &str) -> SyntheticCorpus {
    let seed_hash = fnv1a(seed.as_bytes());
    let mut rng = Rng::new(seed_hash);

    let doc_count = 3 + rng.next_range(4); // 3..=6
    let mut docs: Vec<SyntheticDoc> = Vec::with_capacity(doc_count);

    for i in 0..doc_count {
        let lang_idx = rng.next_range(LANGUAGE_POOL.len());
        let language = LANGUAGE_POOL[lang_idx].to_string();

        let word_count = 8 + rng.next_range(13); // 8..=20
        let mut words: Vec<String> = Vec::with_capacity(word_count);
        for _ in 0..word_count {
            let w = WORD_POOL[rng.next_range(WORD_POOL.len())];
            words.push(w.to_string());
        }
        let text = words.join(" ");
        let token_count = words.len();

        let doc_id_seed = format!("{}:{}:{}:{}", seed, i, language, text);
        let doc_id = {
            let mut h = Sha256::new();
            h.update(doc_id_seed.as_bytes());
            format!("{:x}", h.finalize())
        };

        docs.push(SyntheticDoc {
            doc_id,
            language,
            text,
            token_count,
        });
    }

    // Stats computed FROM the generated documents (D18).
    let doc_count_actual = docs.len();
    let total_tokens: usize = docs.iter().map(|d| d.token_count).sum();

    let mut languages: Vec<String> = Vec::new();
    let mut per_language_counts: Vec<(String, usize)> = Vec::new();
    for d in &docs {
        if let Some(entry) = per_language_counts.iter_mut().find(|(l, _)| *l == d.language) {
            entry.1 += 1;
        } else {
            per_language_counts.push((d.language.clone(), 1));
            languages.push(d.language.clone());
        }
    }
    languages.sort();
    per_language_counts.sort_by(|a, b| a.0.cmp(&b.0));

    let mut corpus_hasher = Sha256::new();
    for d in &docs {
        corpus_hasher.update(d.doc_id.as_bytes());
        corpus_hasher.update(b"|");
        corpus_hasher.update(d.language.as_bytes());
        corpus_hasher.update(b"|");
        corpus_hasher.update(d.text.as_bytes());
        corpus_hasher.update(b"\n");
    }
    let corpus_hash = format!("{:x}", corpus_hasher.finalize());

    let stats = CorpusStats {
        doc_count: doc_count_actual,
        total_tokens,
        languages,
        per_language_counts,
        corpus_hash,
    };

    SyntheticCorpus {
        seed: seed.to_string(),
        docs,
        stats,
    }
}

/// SyntheticCorpusGenerator: WO-150 (wiring): re-implement the accepted WO-150 SyntheticCorpusGenerator as a typed organelle with input %global:Text and output %global:Batch. Synthetic corpus generator: deterministic synthetic documents (seed text in, batch out); stats computed FROM the generated documents (D18); multilingual pool excludes 'en'. [NEW] NEW: wire in.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyntheticCorpusGenerator;

impl Organelle for SyntheticCorpusGenerator {
    fn name(&self) -> &str {
        "synthetic-corpus-generator"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Text")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "Batch")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected 1 input, got {}",
                inputs.len()
            )));
        }
        let seed = inputs[0]
            .data
            .as_str()
            .ok_or_else(|| OrganelleError::ExecutionFailed("expected string".into()))?;

        let corpus = generate_corpus(seed);

        // Build the Batch from the generated corpus (D18: stats from docs).
        let batch = Batch {
            batch_id: corpus.stats.corpus_hash.clone(),
            stage: Stage::Staged,
            manifest_hash: corpus.stats.corpus_hash.clone(),
            receipt_chain_head: corpus.stats.corpus_hash.clone(),
        };

        let batch_value = serde_json::to_value(&batch)
            .map_err(|e| OrganelleError::OutputInvalid(format!("batch serialize: {e}")))?;

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "Batch"),
            batch_value,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use organelle_contracts::stable_id;

    fn run(seed: &str) -> (SyntheticCorpus, Batch) {
        let o = SyntheticCorpusGenerator;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(seed),
        );
        let out = o.execute(&[input]).expect("execute ok");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].type_ref.name, "Batch");
        let batch: Batch = serde_json::from_value(out[0].data.clone()).expect("batch decode");
        let corpus = generate_corpus(seed);
        (corpus, batch)
    }

    #[test]
    fn membrane_smoke() {
        let o = SyntheticCorpusGenerator;
        assert_eq!(o.name(), "synthetic-corpus-generator");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "Text");
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.outputs()[0].name, "Batch");
    }

    #[test]
    fn deterministic_across_runs() {
        let (c1, b1) = run("hello world");
        let (c2, b2) = run("hello world");
        assert_eq!(c1.stats.corpus_hash, c2.stats.corpus_hash);
        assert_eq!(b1, b2);
        assert_eq!(c1.docs.len(), c2.docs.len());
        for (a, b) in c1.docs.iter().zip(c2.docs.iter()) {
            assert_eq!(a.doc_id, b.doc_id);
            assert_eq!(a.text, b.text);
            assert_eq!(a.language, b.language);
        }
    }

    #[test]
    fn different_seeds_differ() {
        let (c1, _) = run("seed-a");
        let (c2, _) = run("seed-b");
        assert_ne!(c1.stats.corpus_hash, c2.stats.corpus_hash);
    }

    #[test]
    fn stats_computed_from_docs() {
        let (corpus, _) = run("stats-check");
        assert_eq!(corpus.stats.doc_count, corpus.docs.len());
        let total: usize = corpus.docs.iter().map(|d| d.token_count).sum();
        assert_eq!(corpus.stats.total_tokens, total);
        let sum_counts: usize = corpus.stats.per_language_counts.iter().map(|(_, c)| *c).sum();
        assert_eq!(sum_counts, corpus.docs.len());
        for d in &corpus.docs {
            assert_eq!(d.token_count, d.text.split(' ').count());
        }
    }

    #[test]
    fn multilingual_pool_excludes_en() {
        for seed in ["a", "b", "c", "d", "e", "f", "g", "h"] {
            let (corpus, _) = run(seed);
            for d in &corpus.docs {
                assert_ne!(d.language, "en");
                assert!(LANGUAGE_POOL.contains(&d.language.as_str()));
            }
        }
    }

    #[test]
    fn batch_matches_corpus_hash() {
        let (corpus, batch) = run("batch-check");
        assert_eq!(batch.batch_id, corpus.stats.corpus_hash);
        assert_eq!(batch.manifest_hash, corpus.stats.corpus_hash);
        assert_eq!(batch.receipt_chain_head, corpus.stats.corpus_hash);
        assert_eq!(batch.stage, Stage::Staged);
    }

    #[test]
    fn rejects_non_string_input() {
        let o = SyntheticCorpusGenerator;
        let input = TypedValue::new(
            TypeRef::new(Layer::Global, "Text"),
            serde_json::json!(42),
        );
        let err = o.execute(&[input]).unwrap_err();
        matches!(err, OrganelleError::ExecutionFailed(_));
    }

    #[test]
    fn rejects_wrong_arity() {
        let o = SyntheticCorpusGenerator;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn stable_id_of_batch_deterministic() {
        let (_, b1) = run("stable");
        let (_, b2) = run("stable");
        assert_eq!(stable_id(&b1), stable_id(&b2));
    }
}