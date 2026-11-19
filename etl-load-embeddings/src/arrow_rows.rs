//! Embedding row source: one iterator over the JSONL leg and the
//! Arrow leg (CHIMNEY 10/10 Wave D, backlog D6).
//!
//! The loader reads embedding rows from input files in four places —
//! the provenance preflight (`sample_row_keys`), `distinct_row_models`,
//! the dedup pre-pass, and the per-line load loop — and every one of
//! them used to parse JSONL lines. [`embedding_rows`] is the single
//! choke point now: `.jsonl` inputs keep the existing capped-lines
//! leg untouched (same per-line cap, same prescan, same empty-line
//! and line-number semantics); `.arrow` (IPC file) / `.arrows` (IPC
//! stream) inputs read Arrow batches and convert them to the same
//! `serde_json::Value` rows the load loop already processes.
//!
//! The Arrow leg replaces JSONL *parsing* on that leg only. The
//! contract gate, the model resolution, the dedup, the rejects path,
//! and the audit all run on the same `Value`s either way — the wired
//! path produces identical input vs the JSONL leg (pinned by the
//! `arrow_leg_matches_jsonl_leg` load test). JSONL stays as the
//! fallback/compat leg: nothing in this module deletes or bypasses
//! it, and the input-text proof loop (which reads *chunk* JSONL, not
//! embedding rows) is deliberately untouched.
//!
//! Row-number semantics: on the JSONL leg `line_no` is the physical
//! 0-based line number (empty lines consume numbers, exactly as the
//! old loops counted); on the Arrow leg it is the 0-based row index
//! across batches. Manifest `model_for_line` lookups use it the same
//! way on both legs (Arrow files are not manifest-covered in
//! practice — `classify_embed6_file` only matches `.jsonl` names —
//! but a hand-written manifest naming a `.arrow` file addresses the
//! same row sequence).

use crate::config::LoadError;
use etl_arrow::{batch_to_values, is_arrow_path, IpcBatchStream, SchemaKind};
use etl_bounded_io::{capped_lines, CappedLines};
use serde_json::Value;
use std::collections::VecDeque;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

/// One embedding input row, from either leg.
#[derive(Debug)]
pub struct EmbeddingRow {
    /// 0-based row index: the physical line number on the JSONL leg,
    /// the batch row index on the Arrow leg.
    pub line_no: u64,
    /// The raw row text: the JSONL line verbatim on the JSONL leg;
    /// the canonical re-serialization of the `Value` on the Arrow leg
    /// (used for the rejects file's `row` field — the Arrow leg has
    /// no source line to quote). Empty when `value` is `None` (the
    /// rejects path is only reached for parsed rows).
    pub raw: String,
    /// The parsed row, or `None` when the line/row was unparseable
    /// (JSONL: malformed JSON after the prescan; Arrow: a per-row
    /// conversion failure). Callers count `None` as `bad_dims` /
    /// skip, exactly as the old loops counted unparseable lines.
    pub value: Option<Value>,
}

/// The row iterator: JSONL lines or Arrow batches behind one `next()`.
pub struct EmbeddingRows {
    inner: RowsInner,
}

enum RowsInner {
    Jsonl {
        lines: CappedLines<BufReader<File>>,
        line_no: u64,
    },
    Arrow {
        batches: IpcBatchStream,
        pending: VecDeque<EmbeddingRow>,
        next_row: u64,
    },
}

/// Open the row source for one embedding input file. The leg is
/// selected by extension: `.arrow` / `.arrows` -> Arrow,
/// anything else -> JSONL (the historical default — including
/// extensionless `.tmp` files). `limit` is the per-line (JSONL) /
/// per-message (Arrow) byte cap; pass the run's `max_provider_bytes`.
/// For Arrow inputs the batch schema is validated up front, so a
/// chunk/filemeta file passed as embeddings fails before any row
/// loads instead of mid-load.
pub fn embedding_rows(path: &Path, limit: u64) -> Result<EmbeddingRows, LoadError> {
    if is_arrow_path(path) {
        let batches = IpcBatchStream::open(path, limit)?;
        if !etl_arrow::schema::schemas_match(
            batches.schema().as_ref(),
            &etl_arrow::embedding_schema(),
        ) {
            return Err(LoadError::Arrow(etl_arrow::EtlArrowError::SchemaMismatch {
                expected: "embedding".to_string(),
                found: etl_arrow::schema::describe_schema(batches.schema().as_ref()),
            }));
        }
        Ok(EmbeddingRows {
            inner: RowsInner::Arrow {
                batches,
                pending: VecDeque::new(),
                next_row: 0,
            },
        })
    } else {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        Ok(EmbeddingRows {
            inner: RowsInner::Jsonl {
                lines: capped_lines(reader, limit, &path.display().to_string()),
                line_no: 0,
            },
        })
    }
}

impl Iterator for EmbeddingRows {
    type Item = Result<EmbeddingRow, LoadError>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.inner {
            RowsInner::Jsonl { lines, line_no } => loop {
                let line = match lines.next()? {
                    Ok(l) => l,
                    // A bounded-read / I/O failure is fatal, exactly
                    // as the old loops' `line?` made it.
                    Err(e) => return Some(Err(LoadError::from(e))),
                };
                let this_line = *line_no;
                *line_no += 1;
                if line.trim().is_empty() {
                    continue;
                }
                // The prescan + parse of the old loops, unchanged.
                let rewritten = crate::load::prescan_nonfinite(&line);
                let value = serde_json::from_str(&rewritten).ok();
                return Some(Ok(EmbeddingRow {
                    line_no: this_line,
                    raw: line,
                    value,
                }));
            },
            RowsInner::Arrow {
                batches,
                pending,
                next_row,
            } => {
                if let Some(row) = pending.pop_front() {
                    return Some(Ok(row));
                }
                loop {
                    let batch = match batches.next()? {
                        Ok(b) => b,
                        Err(e) => return Some(Err(LoadError::Arrow(e))),
                    };
                    let base = *next_row;
                    *next_row += batch.num_rows() as u64;
                    // The schema was validated up front; a mid-file
                    // schema drift still fails the file (a batch
                    // whose schema differs from the header's is a
                    // corrupt file, not a bad row).
                    let rows = match batch_to_values(SchemaKind::Embedding, &batch) {
                        Ok(rows) => rows,
                        Err(e) => return Some(Err(LoadError::Arrow(e))),
                    };
                    for (i, r) in rows.into_iter().enumerate() {
                        let raw = match &r {
                            Ok(v) => serde_json::to_string(v).unwrap_or_default(),
                            Err(_) => String::new(),
                        };
                        pending.push_back(EmbeddingRow {
                            line_no: base + i as u64,
                            raw,
                            value: r.ok(),
                        });
                    }
                    if let Some(row) = pending.pop_front() {
                        return Some(Ok(row));
                    }
                    // An empty batch yields no rows; pull the next one.
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etl_arrow::{values_to_batch, write_ipc_file_bytes, write_ipc_stream_bytes};
    use etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES;
    use serde_json::json;

    fn fixture_rows() -> Vec<Value> {
        vec![
            json!({"chunk_id": "c1", "embedding": [0.1, 0.2], "model": "m1"}),
            json!({"chunk_id": "c2", "embedding": [0.3, "__NAN__"], "model": "m1", "usage": null}),
            json!({"chunk_id": "c3", "embedding": [0.5]}),
        ]
    }

    fn tmpdir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "arrow-rows-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_jsonl(path: &Path, rows: &[Value]) {
        let text: Vec<String> = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
        // A blank line in the middle: it must consume a line number
        // on the JSONL leg and never surface as a row.
        let mut joined = text.join("\n");
        joined.push('\n');
        let with_blank = joined.replacen('\n', "\n\n", 1);
        std::fs::write(path, with_blank).unwrap();
    }

    #[test]
    fn jsonl_leg_skips_blank_lines_but_counts_them() {
        let dir = tmpdir("jsonl");
        let path = dir.join("in.jsonl");
        write_jsonl(&path, &fixture_rows());
        let rows: Vec<EmbeddingRow> = embedding_rows(&path, DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(rows.len(), 3);
        // The blank line after row 0 consumed line number 1.
        assert_eq!(rows[0].line_no, 0);
        assert_eq!(rows[1].line_no, 2);
        assert_eq!(rows[2].line_no, 3);
        assert_eq!(rows[0].value.as_ref().unwrap()["chunk_id"], "c1");
        // Raw is the verbatim line.
        assert!(rows[0].raw.contains("\"chunk_id\":\"c1\""));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jsonl_leg_reports_malformed_lines_as_none() {
        let dir = tmpdir("malformed");
        let path = dir.join("in.jsonl");
        std::fs::write(&path, "{\"chunk_id\": \"c1\", \"embedding\": [0.1]}\n{bad json\n").unwrap();
        let rows: Vec<EmbeddingRow> = embedding_rows(&path, DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].value.is_some());
        assert!(rows[1].value.is_none());
        assert_eq!(rows[1].line_no, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arrow_leg_matches_jsonl_leg_row_for_row() {
        let dir = tmpdir("match");
        let rows = fixture_rows();
        let jsonl_path = dir.join("in.jsonl");
        write_jsonl(&jsonl_path, &rows);
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        for (name, bytes) in [
            ("in.arrow", write_ipc_file_bytes(&etl_arrow::embedding_schema(), &[batch.clone()]).unwrap()),
            ("in.arrows", write_ipc_stream_bytes(&etl_arrow::embedding_schema(), &[batch]).unwrap()),
        ] {
            let arrow_path = dir.join(name);
            std::fs::write(&arrow_path, &bytes).unwrap();
            let via_jsonl: Vec<EmbeddingRow> =
                embedding_rows(&jsonl_path, DEFAULT_MAX_PROVIDER_BYTES)
                    .unwrap()
                    .map(|r| r.unwrap())
                    .collect();
            let via_arrow: Vec<EmbeddingRow> =
                embedding_rows(&arrow_path, DEFAULT_MAX_PROVIDER_BYTES)
                    .unwrap()
                    .map(|r| r.unwrap())
                    .collect();
            assert_eq!(via_jsonl.len(), via_arrow.len(), "{name}");
            for (j, a) in via_jsonl.iter().zip(via_arrow.iter()) {
                // Same values (the JSONL blank line shifts line
                // numbers, so compare values + relative order, not
                // absolute line numbers).
                assert_eq!(
                    serde_json::to_string(j.value.as_ref().unwrap()).unwrap(),
                    serde_json::to_string(a.value.as_ref().unwrap()).unwrap(),
                    "{name}"
                );
            }
            // Arrow line numbers are dense row indices.
            assert_eq!(via_arrow[0].line_no, 0);
            assert_eq!(via_arrow[1].line_no, 1);
            assert_eq!(via_arrow[2].line_no, 2);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arrow_leg_rejects_a_wrong_schema_up_front() {
        let dir = tmpdir("wrong-schema");
        let chunk = json!({
            "kind": "chunk", "corpus": "t", "rel_path": "a.md",
            "content_id": "x", "chunk_id": "c1", "chunk_idx": 0,
            "body_start": 0, "body_end": 1, "overlap_chars": 0,
            "text": "hi", "mtime_unix": 0,
            "source_created": null, "source_published": null,
        });
        let batch = values_to_batch(SchemaKind::Chunk, &[chunk]).unwrap();
        let bytes = write_ipc_file_bytes(&etl_arrow::chunk_schema(), &[batch]).unwrap();
        let path = dir.join("chunk.arrow");
        std::fs::write(&path, &bytes).unwrap();
        let err = match embedding_rows(&path, DEFAULT_MAX_PROVIDER_BYTES) {
            Ok(_) => panic!("expected wrong-schema refusal"),
            Err(e) => e,
        };
        assert!(matches!(err, LoadError::Arrow(_)), "{err}");
        assert!(err.to_string().contains("schema mismatch"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arrow_leg_oversized_message_fails_cleanly() {
        let dir = tmpdir("oversized");
        let rows: Vec<Value> = (0..32)
            .map(|i| {
                let vec: Vec<Value> = (0..64).map(|_| json!(0.1)).collect();
                json!({"chunk_id": format!("c{i}"), "embedding": vec})
            })
            .collect();
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let bytes = write_ipc_stream_bytes(&etl_arrow::embedding_schema(), &[batch]).unwrap();
        let path = dir.join("big.arrows");
        std::fs::write(&path, &bytes).unwrap();
        let mut it = embedding_rows(&path, 1024).unwrap();
        let err = it.next().unwrap().unwrap_err();
        assert!(matches!(err, LoadError::Arrow(_)), "{err}");
        assert!(err.to_string().contains("exceeds"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
