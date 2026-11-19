//! WO-080 EntityNormalization — REBUILD (Phase C).
//!
//! The stub derived aliases from first/last-word heuristics. The rebuild
//! is real normalization: Unicode NFC + whitespace collapse + surrounding
//! punctuation stripping, case-fold grouping, union-find merging of
//! mentions linked by a shared `entity_id`, frequency-based canonical
//! choice (most frequent surface form, ties broken by first sighting),
//! and D10 preserved — a surface form case-insensitively equal to the
//! canonical name is never an alias. Entity ids are deterministic
//! (`ent:` + stable_id of the canonical key). ReadOnly, pure.

use crate::common::{as_object, build_manifest, failed, read_op};
use organelle_contracts::{try_stable_id, Entity, EntityMention, Extraction};
use organelle_host::{CallContext, HostRef, Organelle, OrganelleError};
use organelle_manifest::OrganelleManifest;
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;

pub const CODON: &str = "en";
pub const NAME: &str = "entity-normalization";

pub struct EntityNormalization;

impl EntityNormalization {
    pub fn manifest() -> OrganelleManifest {
        build_manifest(
            NAME,
            CODON,
            "WO-080: normalize entity mentions to canonical entities (NFC, case-fold grouping, entity_id union, frequency canonical).",
            &[read_op(
                "normalize",
                "Normalize an Extraction's mentions into canonical Entities.",
            )],
            vec![],
        )
    }
}

/// Normalize one surface form: NFC, trim, collapse inner whitespace,
/// strip surrounding quotes/brackets and trailing sentence punctuation.
/// Returns `None` for an empty result.
pub fn normalize_surface(text: &str) -> Option<String> {
    let nfc: String = text.nfc().collect();
    let collapsed: String = nfc.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut s = collapsed.trim();
    // Strip surrounding quote/bracket characters, repeatedly.
    loop {
        let t = s.trim_matches(|c| matches!(c, '"' | '\'' | '«' | '»' | '„' | '“' | '”' | '‘' | '’' | '(' | '[' | '{' | '<'));
        let t = t.trim_matches(|c| matches!(c, '"' | '\'' | '»' | '”' | '’' | ')' | ']' | '}' | '>'));
        if t.len() == s.len() {
            s = t;
            break;
        }
        s = t;
    }
    // Trailing sentence punctuation is not part of a name.
    let s = s.trim_end_matches(|c| matches!(c, '.' | ',' | ';' | ':' | '!' | '?'));
    let s = s.trim();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Group key: Unicode lowercase of the normalized surface form.
fn group_key(surface: &str) -> String {
    surface.to_lowercase()
}

/// Union-find over mention indices.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        UnionFind {
            parent: (0..n).collect(),
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.parent[rb] = ra;
        }
    }
}

/// Normalize mentions into canonical entities. Shared by the organelle
/// op (and, via host call, by the WO-159 end-to-end pipeline).
pub fn normalize_mentions(mentions: &[EntityMention]) -> Result<Vec<Entity>, OrganelleError> {
    // Clean mentions, keeping first-seen order.
    struct Clean {
        surface: String,
        key: String,
        entity_id: Option<String>,
    }
    let mut clean: Vec<Clean> = Vec::new();
    for m in mentions {
        if let Some(surface) = normalize_surface(&m.text) {
            clean.push(Clean {
                key: group_key(&surface),
                surface,
                entity_id: m.entity_id.clone(),
            });
        }
    }
    let n = clean.len();
    let mut uf = UnionFind::new(n);
    // Union by identical key.
    {
        let mut by_key: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for (i, c) in clean.iter().enumerate() {
            if let Some(&j) = by_key.get(&c.key) {
                uf.union(i, j);
            } else {
                by_key.insert(c.key.clone(), i);
            }
        }
    }
    // Union by shared non-empty entity_id (an explicit link beats text).
    {
        let mut by_id: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for (i, c) in clean.iter().enumerate() {
            if let Some(id) = &c.entity_id {
                if id.is_empty() {
                    continue;
                }
                if let Some(&j) = by_id.get(id) {
                    uf.union(i, j);
                } else {
                    by_id.insert(id.clone(), i);
                }
            }
        }
    }
    // Collect groups in first-seen order of their earliest member.
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut root_to_group: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for i in 0..n {
        let r = uf.find(i);
        match root_to_group.get(&r) {
            Some(&g) => groups[g].push(i),
            None => {
                root_to_group.insert(r, groups.len());
                groups.push(vec![i]);
            }
        }
    }
    let mut entities = Vec::with_capacity(groups.len());
    for members in groups {
        // Canonical name: most frequent surface form; ties -> first seen.
        let mut counts: Vec<(String, usize, usize)> = Vec::new(); // (surface, count, first_idx)
        for &i in &members {
            let s = &clean[i].surface;
            if let Some(e) = counts.iter_mut().find(|(x, _, _)| x == s) {
                e.1 += 1;
            } else {
                counts.push((s.clone(), 1, i));
            }
        }
        counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.2.cmp(&b.2)));
        let canonical = counts[0].0.clone();
        // Aliases: distinct surface forms, excluding anything
        // case-insensitively equal to the canonical name (D10).
        let mut aliases: Vec<String> = Vec::new();
        for &i in &members {
            let s = &clean[i].surface;
            if s.eq_ignore_ascii_case(&canonical) {
                continue;
            }
            if !aliases.iter().any(|a: &String| a.eq_ignore_ascii_case(s)) {
                aliases.push(s.clone());
            }
        }
        aliases.sort_by(|a, b| a.to_lowercase().cmp(&b.to_lowercase()));
        // merged_from: sorted unique entity ids.
        let mut merged_from: Vec<String> = members
            .iter()
            .filter_map(|&i| clean[i].entity_id.clone())
            .filter(|id| !id.is_empty())
            .collect();
        merged_from.sort();
        merged_from.dedup();
        let entity_id = format!(
            "ent:{}",
            try_stable_id(&group_key(&canonical))
                .map_err(|e| failed(format!("en.normalize: stable_id: {e}")))?
        );
        entities.push(Entity {
            entity_id,
            canonical_name: canonical,
            aliases,
            merged_from,
        });
    }
    Ok(entities)
}

fn normalize(input: &Value) -> Result<Value, OrganelleError> {
    let obj = as_object(input, "en.normalize")?;
    let ext_val = obj
        .get("extraction")
        .cloned()
        .unwrap_or_else(|| input.clone());
    let extraction: Extraction = serde_json::from_value(ext_val)
        .map_err(|e| failed(format!("en.normalize: not an Extraction: {e}")))?;
    let entities = normalize_mentions(&extraction.entities)?;
    Ok(serde_json::json!({ "entities": entities }))
}

impl Organelle for EntityNormalization {
    fn manifest(&self) -> OrganelleManifest {
        Self::manifest()
    }

    fn handle(
        &self,
        _ctx: &CallContext,
        _host: &dyn HostRef,
        op: &str,
        input: Value,
    ) -> Result<Value, OrganelleError> {
        match op {
            "normalize" => normalize(&input),
            _ => Err(OrganelleError::not_found(format!(
                "unknown op {op:?} for {NAME}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_support::*;
    use std::sync::Arc;

    fn extraction(mentions: Vec<(&str, Option<&str>)>) -> Value {
        let e = Extraction {
            extraction_id: "e1".into(),
            chunk_id: "c1".into(),
            entities: mentions
                .into_iter()
                .enumerate()
                .map(|(i, (t, id))| EntityMention {
                    text: t.to_string(),
                    span: (i, i + t.len()),
                    entity_id: id.map(|s| s.to_string()),
                })
                .collect(),
            triples: vec![],
            extractor_id: "rules/1.0".into(),
            evidence: vec![],
        };
        serde_json::to_value(e).unwrap()
    }

    fn call(ext: Value) -> Value {
        let (host, dir) = test_host("wo080");
        host.register(Arc::new(EntityNormalization)).unwrap();
        let out = host
            .call(&flow_ctx(), CODON, "normalize", serde_json::json!({"extraction": ext}))
            .expect("normalize")
            .output;
        assert!(host.verify_chain().is_ok());
        cleanup(&dir);
        out
    }

    #[test]
    fn manifest_validates() {
        assert_manifest_valid(&EntityNormalization::manifest());
    }

    #[test]
    fn case_variants_collapse_with_no_alias_d10() {
        let out = call(extraction(vec![("Zack", None), ("zack", None), ("ZACK", None)]));
        assert_eq!(out["entities"].as_array().unwrap().len(), 1);
        assert_eq!(out["entities"][0]["canonical_name"], "Zack");
        assert_eq!(out["entities"][0]["aliases"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn nfc_variants_collapse() {
        // "Zoë" composed (U+00EB) vs decomposed (e + U+0308).
        let out = call(extraction(vec![("Zoë", None), ("Zoe\u{308}", None)]));
        assert_eq!(out["entities"].as_array().unwrap().len(), 1);
        assert_eq!(out["entities"][0]["canonical_name"], "Zoë");
    }

    #[test]
    fn shared_entity_id_unions_different_texts() {
        let out = call(extraction(vec![
            ("Zachary Cameron", Some("m1")),
            ("Zack", Some("m1")),
        ]));
        assert_eq!(out["entities"].as_array().unwrap().len(), 1);
        assert_eq!(out["entities"][0]["aliases"], serde_json::json!(["Zack"]));
        assert_eq!(out["entities"][0]["merged_from"], serde_json::json!(["m1"]));
    }

    #[test]
    fn canonical_is_most_frequent_form() {
        let out = call(extraction(vec![
            ("Zack", None),
            ("Zachary", None),
            ("Zachary", None),
        ]));
        // Different keys -> different groups; frequency decides within a group.
        // Use case variants of the same key instead:
        let out2 = call(extraction(vec![
            ("alice smith", None),
            ("Alice Smith", None),
            ("Alice Smith", None),
        ]));
        assert_eq!(out2["entities"].as_array().unwrap().len(), 1);
        assert_eq!(out2["entities"][0]["canonical_name"], "Alice Smith");
        let _ = out;
    }

    #[test]
    fn whitespace_and_quotes_stripped() {
        let out = call(extraction(vec![("  \"Zack\"  ", None), ("Zack.", None)]));
        assert_eq!(out["entities"].as_array().unwrap().len(), 1);
        assert_eq!(out["entities"][0]["canonical_name"], "Zack");
    }

    #[test]
    fn deterministic_ids() {
        let a = call(extraction(vec![("Zack", None)]));
        let b = call(extraction(vec![("Zack", None)]));
        assert_eq!(a["entities"][0]["entity_id"], b["entities"][0]["entity_id"]);
        assert_eq!(a["entities"][0]["entity_id"].as_str().unwrap().len(), 4 + 64);
    }

    #[test]
    fn empty_mentions_yield_no_entities() {
        let out = call(extraction(vec![("   ", None), ("", None)]));
        assert_eq!(out["entities"].as_array().unwrap().len(), 0);
    }
}
