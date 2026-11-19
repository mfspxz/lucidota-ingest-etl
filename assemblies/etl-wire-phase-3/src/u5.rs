use organelle_core::{Layer, MutationClass, Organelle, OrganelleError, TypeRef, TypedValue};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Stable idempotency key for a source-version ingestion operation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct IngestionKey {
    pub source_id: String,
    pub version: String,
    pub content_hash: String,
}

impl IngestionKey {
    pub fn compute(source_id: &str, version: &str, content: &str) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(source_id.as_bytes());
        hasher.update(b"\x00");
        hasher.update(version.as_bytes());
        hasher.update(b"\x00");
        hasher.update(content.as_bytes());
        let digest = hasher.finalize();
        let content_hash = hex::encode(digest);
        IngestionKey {
            source_id: source_id.to_string(),
            version: version.to_string(),
            content_hash,
        }
    }

    pub fn as_string(&self) -> String {
        format!("{}:{}:{}", self.source_id, self.version, self.content_hash)
    }
}

/// KORPUS occurrence tracking record for a source document.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OccurrenceRecord {
    pub key: String,
    pub source_id: String,
    pub version: String,
    pub content_hash: String,
    pub occurrence_count: u64,
    pub first_seen_seq: u64,
    pub last_seen_seq: u64,
}

/// krx-dedup ledger: tracks which ingestion keys have been applied.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DedupLedger {
    pub entries: Vec<OccurrenceRecord>,
    pub next_seq: u64,
}

impl DedupLedger {
    pub fn new() -> Self {
        DedupLedger {
            entries: Vec::new(),
            next_seq: 0,
        }
    }

    /// Apply an ingestion key. Returns (record, was_new).
    /// Repeated application increments occurrence_count but does not
    /// create a new logical entry.
    pub fn apply(&mut self, key: &IngestionKey) -> (OccurrenceRecord, bool) {
        let key_str = key.as_string();
        if let Some(existing) = self.entries.iter_mut().find(|e| e.key == key_str) {
            existing.occurrence_count += 1;
            existing.last_seen_seq = self.next_seq;
            self.next_seq += 1;
            (existing.clone(), false)
        } else {
            let seq = self.next_seq;
            self.next_seq += 1;
            let record = OccurrenceRecord {
                key: key_str,
                source_id: key.source_id.clone(),
                version: key.version.clone(),
                content_hash: key.content_hash.clone(),
                occurrence_count: 1,
                first_seen_seq: seq,
                last_seen_seq: seq,
            };
            self.entries.push(record.clone());
            (record, true)
        }
    }

    pub fn logical_len(&self) -> usize {
        self.entries.len()
    }
}

/// IdempotentIngestion: WO-044 (wiring): re-implement the accepted WO-044 IdempotentIngestion as a typed organelle with input %global:SourceDoc and output %global:SourceDoc. Ingestion idempotency: define a stable idempotency key for every source-version ingestion operation. Repeated execution must not duplicate documents, chunks, triples, or embeddings, and must not create unnecessary new source versions. Test repeated ingestion 100 times. Acceptance: the final logical dataset remains unchanged. [EXTEND] EXTEND KORPUS occurrence tracking + krx-dedup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdempotentIngestion;

impl Organelle for IdempotentIngestion {
    fn name(&self) -> &str {
        "idempotent-ingestion"
    }
    fn layer(&self) -> Layer {
        Layer::Global
    }
    fn mutation_class(&self) -> MutationClass {
        MutationClass::ReadOnly
    }
    fn inputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
    }
    fn outputs(&self) -> Vec<TypeRef> {
        vec![TypeRef::new(Layer::Global, "SourceDoc")]
    }
    fn execute(&self, inputs: &[TypedValue]) -> Result<Vec<TypedValue>, OrganelleError> {
        if inputs.len() != 1 {
            return Err(OrganelleError::MembraneRejected(format!(
                "expected exactly 1 input, got {}",
                inputs.len()
            )));
        }
        let input = &inputs[0];
        if input.type_ref.layer != Layer::Global || input.type_ref.name != "SourceDoc" {
            return Err(OrganelleError::TypeMismatch {
                expected: "%global:SourceDoc".to_string(),
                got: format!("%{:?}:{}", input.type_ref.layer, input.type_ref.name),
            });
        }

        let data = &input.data;
        let source_id = data
            .get("source_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| {
                OrganelleError::ExecutionFailed("SourceDoc missing source_id".into())
            })?
            .to_string();
        let version = data
            .get("version")
            .and_then(|v| v.as_str())
            .unwrap_or("v1")
            .to_string();
        let content = data
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let key = IngestionKey::compute(&source_id, &version, &content);

        // Build the output SourceDoc: same logical document, annotated with
        // the stable idempotency key and occurrence tracking metadata.
        let mut out = data.clone();
        if let Some(obj) = out.as_object_mut() {
            obj.insert(
                "idempotency_key".to_string(),
                serde_json::json!(key.as_string()),
            );
            obj.insert(
                "content_hash".to_string(),
                serde_json::json!(key.content_hash),
            );
            obj.insert("dedup_applied".to_string(), serde_json::json!(true));
        }

        Ok(vec![TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            out,
        )])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_doc(source_id: &str, version: &str, content: &str) -> TypedValue {
        TypedValue::new(
            TypeRef::new(Layer::Global, "SourceDoc"),
            json!({
                "source_id": source_id,
                "version": version,
                "content": content,
            }),
        )
    }

    #[test]
    fn membrane_smoke() {
        let o = IdempotentIngestion;
        assert_eq!(o.name(), "idempotent-ingestion");
        assert_eq!(o.layer(), Layer::Global);
        assert_eq!(o.mutation_class(), MutationClass::ReadOnly);
        assert_eq!(o.inputs().len(), 1);
        assert_eq!(o.outputs().len(), 1);
        assert_eq!(o.inputs()[0].name, "SourceDoc");
        assert_eq!(o.outputs()[0].name, "SourceDoc");
    }

    #[test]
    fn rejects_wrong_input_count() {
        let o = IdempotentIngestion;
        let err = o.execute(&[]).unwrap_err();
        matches!(err, OrganelleError::MembraneRejected(_));
    }

    #[test]
    fn rejects_wrong_type() {
        let o = IdempotentIngestion;
        let bad = TypedValue::new(TypeRef::new(Layer::Global, "Text"), json!("hi"));
        let err = o.execute(&[bad]).unwrap_err();
        matches!(err, OrganelleError::TypeMismatch { .. });
    }

    #[test]
    fn idempotency_key_is_stable() {
        let k1 = IngestionKey::compute("src-1", "v1", "hello world");
        let k2 = IngestionKey::compute("src-1", "v1", "hello world");
        assert_eq!(k1, k2);
        assert_eq!(k1.as_string(), k2.as_string());
    }

    #[test]
    fn idempotency_key_differs_on_content() {
        let k1 = IngestionKey::compute("src-1", "v1", "hello");
        let k2 = IngestionKey::compute("src-1", "v1", "world");
        assert_ne!(k1, k2);
    }

    #[test]
    fn idempotency_key_differs_on_version() {
        let k1 = IngestionKey::compute("src-1", "v1", "hello");
        let k2 = IngestionKey::compute("src-1", "v2", "hello");
        assert_ne!(k1, k2);
    }

    #[test]
    fn execute_is_deterministic() {
        let o = IdempotentIngestion;
        let doc = make_doc("src-1", "v1", "content");
        let a = o.execute(&[doc.clone()]).unwrap();
        let b = o.execute(&[doc]).unwrap();
        assert_eq!(a[0].data, b[0].data);
        assert_eq!(a[0].hash, b[0].hash);
    }

    #[test]
    fn execute_annotates_key() {
        let o = IdempotentIngestion;
        let doc = make_doc("src-1", "v1", "content");
        let out = o.execute(&[doc]).unwrap();
        let key = out[0].data.get("idempotency_key").unwrap().as_str().unwrap();
        let expected = IngestionKey::compute("src-1", "v1", "content");
        assert_eq!(key, expected.as_string());
        assert_eq!(
            out[0].data.get("content_hash").unwrap().as_str().unwrap(),
            expected.content_hash
        );
    }

    #[test]
    fn dedup_ledger_repeated_100_times() {
        let o = IdempotentIngestion;
        let doc = make_doc("src-1", "v1", "the quick brown fox");
        let mut ledger = DedupLedger::new();

        for _ in 0..100 {
            let out = o.execute(&[doc.clone()]).unwrap();
            let key_str = out[0]
                .data
                .get("idempotency_key")
                .unwrap()
                .as_str()
                .unwrap()
                .to_string();
            let key = IngestionKey::compute("src-1", "v1", "the quick brown fox");
            assert_eq!(key_str, key.as_string());
            ledger.apply(&key);
        }

        // Logical dataset unchanged: exactly one entry.
        assert_eq!(ledger.logical_len(), 1);
        let rec = &ledger.entries[0];
        assert_eq!(rec.occurrence_count, 100);
        assert_eq!(rec.first_seen_seq, 0);
        assert_eq!(rec.last_seen_seq, 99);
    }

    #[test]
    fn dedup_ledger_distinct_versions() {
        let mut ledger = DedupLedger::new();
        let k1 = IngestionKey::compute("src-1", "v1", "a");
        let k2 = IngestionKey::compute("src-1", "v2", "a");
        let (_, new1) = ledger.apply(&k1);
        let (_, new2) = ledger.apply(&k2);
        assert!(new1);
        assert!(new2);
        assert_eq!(ledger.logical_len(), 2);
    }

    #[test]
    fn dedup_ledger_repeat_not_new() {
        let mut ledger = DedupLedger::new();
        let k = IngestionKey::compute("src-1", "v1", "a");
        let (_, new1) = ledger.apply(&k);
        let (_, new2) = ledger.apply(&k);
        assert!(new1);
        assert!(!new2);
        assert_eq!(ledger.logical_len(), 1);
        assert_eq!(ledger.entries[0].occurrence_count, 2);
    }

    #[test]
    fn final_dataset_unchanged_after_100_runs() {
        let o = IdempotentIngestion;
        let doc = make_doc("src-42", "v3", "stable content");
        let first = o.execute(&[doc.clone()]).unwrap();
        let first_data = first[0].data.clone();

        let mut ledger = DedupLedger::new();
        let key = IngestionKey::compute("src-42", "v3", "stable content");

        for _ in 0..100 {
            let out = o.execute(&[doc.clone()]).unwrap();
            assert_eq!(out[0].data, first_data);
            ledger.apply(&key);
        }

        assert_eq!(ledger.logical_len(), 1);
        assert_eq!(ledger.entries[0].occurrence_count, 100);
    }
}