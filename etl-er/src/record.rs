//! A record: an id plus named field values, each present or missing.
//!
//! A field is **missing** when its key is absent OR its value is
//! null — the two are indistinguishable to the scorer, matching
//! Splink's null level (gamma = −1, weight 0). Values are compared
//! by exact string equality; no normalisation is applied, so the
//! Rust comparison and the Splink reference agree byte for byte.
//! Callers that want case-folding or trimming normalise BEFORE
//! building records.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One record to link. `fields` maps field name → value, where
/// `None` is an explicitly missing (null) value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Record {
    pub id: String,
    pub fields: BTreeMap<String, Option<String>>,
}

impl Record {
    /// Build a record from `(field, value)` pairs; `None` values are
    /// missing fields.
    pub fn new(id: impl Into<String>, fields: &[(&str, Option<&str>)]) -> Self {
        Record {
            id: id.into(),
            fields: fields
                .iter()
                .map(|(k, v)| (k.to_string(), v.map(str::to_string)))
                .collect(),
        }
    }

    /// The field's value, or `None` when the field is absent or null.
    pub fn get(&self, field: &str) -> Option<&str> {
        self.fields.get(field).and_then(|v| v.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_distinguishes_present_null_and_absent() {
        let r = Record::new("r1", &[("a", Some("x")), ("b", None)]);
        assert_eq!(r.get("a"), Some("x"));
        // Explicit null and absent key are both missing.
        assert_eq!(r.get("b"), None);
        assert_eq!(r.get("c"), None);
    }

    #[test]
    fn json_round_trip_preserves_null() {
        let r = Record::new("r1", &[("a", Some("x")), ("b", None)]);
        let json = serde_json::to_string(&r).expect("serialise");
        let back: Record = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(r, back);
        assert!(json.contains("\"b\":null"));
    }
}
