//! Bounded Arrow IPC (streaming + file) read/write helpers.
//!
//! # The per-message cap
//!
//! Every read enforces a **per-message** byte cap (default
//! [`etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES`], 64 MiB — the C2
//! "one cap", reused, not invented). The enforcement point is
//! [`CountedReader`]: a `Read` wrapper that refuses to deliver more
//! than `limit + 1` bytes between resets (the `+1` is the oversize
//! probe, the same pattern as `etl_bounded_io::read_to_end_capped`).
//! The reader is reset after every batch, so the cap applies per IPC
//! message, not per file: a multi-GB file of small messages streams
//! fine, a single bloated message fails with the typed
//! [`EtlArrowError::TooLarge`]. This is the Arrow analogue of the
//! JSONL leg's per-line cap.
//!
//! The trip is detected without string matching: the counting reader
//! shares an `Rc<CountState>` with the stream, and sets the trip
//! flag when the cap bites. After a trip the stream is fused (later
//! `next()` calls return `None`): the underlying reader sits
//! mid-message, so continuing is meaningless.
//!
//! # Memory bounds
//!
//! - One IPC message is at most `limit` bytes on the wire.
//! - Converting a batch to `Value`s transiently materializes the
//!   batch as JSON values (roughly 4–6× the IPC bytes for embedding
//!   vectors: f64 8 bytes -> `serde_json::Number` + `Value` +
//!   `Vec` overhead). Bounded by the per-message cap, same class as
//!   the JSONL leg's per-line allocation.
//! - [`sample_ipc_row_keys`] never materializes values at all: it
//!   reads row *keys* from null bitmaps (see
//!   [`crate::convert::batch_row_keys`]).

use crate::convert::{batch_row_keys, SchemaKind};
use crate::EtlArrowError;
use arrow::datatypes::Schema;
use arrow::error::ArrowError;
use arrow::ipc::reader::{FileReader, StreamReader};
use arrow::ipc::writer::{FileWriter, StreamWriter};
use arrow::record_batch::RecordBatch;
use std::cell::Cell;
use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::Path;
use std::rc::Rc;

/// Which IPC framing a file uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpcFormat {
    /// Arrow IPC streaming format (`.arrows`): schema message, then
    /// record-batch messages, then end-of-stream. No footer, no
    /// seeking — the format for pipes and append-only writes.
    Stream,
    /// Arrow IPC file format (`.arrow` / Feather v2): magic +
    /// schema + batches + footer with block offsets. Seekable.
    File,
}

impl IpcFormat {
    /// The format for a path, by extension (`.arrows` -> stream,
    /// `.arrow` -> file). Anything else is not an Arrow path.
    pub fn from_path(path: &Path) -> Option<IpcFormat> {
        let name = path.file_name()?.to_string_lossy();
        if name.ends_with(".arrows") {
            Some(IpcFormat::Stream)
        } else if name.ends_with(".arrow") {
            Some(IpcFormat::File)
        } else {
            None
        }
    }
}

/// True when the path selects the Arrow leg (`.arrow` or `.arrows`).
pub fn is_arrow_path(path: &Path) -> bool {
    IpcFormat::from_path(path).is_some()
}

/// Shared cap state between a [`CountedReader`] and its owning
/// stream. Single-threaded by design (`Rc`, not `Arc`): IPC streams
/// in this crate are consumed on one thread.
struct CountState {
    limit: u64,
    count: Cell<u64>,
    tripped: Cell<bool>,
}

impl CountState {
    fn new(limit: u64) -> Self {
        CountState {
            limit,
            count: Cell::new(0),
            tripped: Cell::new(false),
        }
    }

    /// Reset the per-message byte count (called after every batch,
    /// and after reader construction, which consumes the schema /
    /// footer message). The trip flag is sticky: once tripped, the
    /// stream is dead.
    fn reset(&self) {
        self.count.set(0);
    }
}

/// A `Read` wrapper enforcing the per-message cap: it delivers at
/// most `limit + 1` bytes since the last reset, then fails with an
/// I/O error and sets the shared trip flag. The owning stream maps
/// that failure to the typed [`EtlArrowError::TooLarge`] by reading
/// the flag — no string matching on the I/O error.
struct CountedReader<R> {
    inner: R,
    state: Rc<CountState>,
}

impl<R> CountedReader<R> {
    fn new(inner: R, state: Rc<CountState>) -> Self {
        CountedReader { inner, state }
    }
}

impl<R: Read> Read for CountedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.state.tripped.get() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "ipc message byte cap already tripped",
            ));
        }
        let used = self.state.count.get();
        if used > self.state.limit {
            self.state.tripped.set(true);
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "ipc message exceeds the per-message byte cap",
            ));
        }
        // The +1 is the oversize probe: a read that would cross the
        // cap is allowed one byte past it, so the trip is detected
        // on this read instead of the next.
        let remaining = (self.state.limit - used + 1) as usize;
        let allowed = buf.len().min(remaining);
        let n = self.inner.read(&mut buf[..allowed])?;
        self.state.count.set(used + n as u64);
        if self.state.count.get() > self.state.limit {
            self.state.tripped.set(true);
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "ipc message exceeds the per-message byte cap",
            ));
        }
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for CountedReader<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// Translate one raw reader item into a capped result, resetting the
/// per-message counter on success and mapping a tripped read to the
/// typed `TooLarge` error.
fn translate_next(
    item: Option<Result<RecordBatch, ArrowError>>,
    state: &Rc<CountState>,
    what: &str,
) -> Option<Result<RecordBatch, EtlArrowError>> {
    match item {
        Some(Ok(batch)) => {
            state.reset();
            Some(Ok(batch))
        }
        Some(Err(e)) => {
            if state.tripped.get() {
                Some(Err(EtlArrowError::TooLarge {
                    what: what.to_string(),
                    bytes: state.count.get(),
                    limit: state.limit,
                }))
            } else {
                Some(Err(EtlArrowError::Ipc(e)))
            }
        }
        None => None,
    }
}

/// A streaming, per-message-capped IPC batch reader over a file.
///
/// Open with [`IpcBatchStream::open`]; iterate batches. After any
/// error the stream is fused (later `next()` calls return `None`).
pub struct IpcBatchStream {
    inner: BatchStreamInner,
    state: Rc<CountState>,
    failed: bool,
    what: String,
}

enum BatchStreamInner {
    Stream(StreamReader<CountedReader<BufReader<File>>>),
    File(FileReader<CountedReader<File>>),
}

impl IpcBatchStream {
    /// Open an IPC file for streaming batch reads. The format is
    /// selected by extension (`.arrow` -> file, `.arrows` ->
    /// stream); any other extension is
    /// [`EtlArrowError::NotArrowPath`]. `limit` is the per-message
    /// byte cap; pass [`DEFAULT_MAX_PROVIDER_BYTES`] for the C2
    /// default, or the loader's configured `max_provider_bytes`.
    pub fn open(path: &Path, limit: u64) -> Result<IpcBatchStream, EtlArrowError> {
        let what = path.display().to_string();
        let format = IpcFormat::from_path(path)
            .ok_or_else(|| EtlArrowError::NotArrowPath { path: what.clone() })?;
        let state = Rc::new(CountState::new(limit));
        let inner = match format {
            IpcFormat::Stream => {
                let file = File::open(path).map_err(|source| EtlArrowError::Io {
                    what: what.clone(),
                    source,
                })?;
                // The BufReader sits UNDER the counter, so the
                // counter sees logical bytes (no prefetch slop).
                let reader = StreamReader::try_new(
                    CountedReader::new(BufReader::new(file), Rc::clone(&state)),
                    None,
                )?;
                BatchStreamInner::Stream(reader)
            }
            IpcFormat::File => {
                let file = File::open(path).map_err(|source| EtlArrowError::Io {
                    what: what.clone(),
                    source,
                })?;
                let reader = FileReader::try_new(
                    CountedReader::new(file, Rc::clone(&state)),
                    None,
                )?;
                BatchStreamInner::File(reader)
            }
        };
        // Construction consumed the schema/footer message; the
        // per-message budget starts fresh at the first batch.
        state.reset();
        Ok(IpcBatchStream {
            inner,
            state,
            failed: false,
            what,
        })
    }

    /// The schema of the batches this stream yields (read from the
    /// IPC header, before any batch is read).
    pub fn schema(&self) -> std::sync::Arc<Schema> {
        match &self.inner {
            BatchStreamInner::Stream(r) => r.schema(),
            BatchStreamInner::File(r) => r.schema(),
        }
    }
}

impl Iterator for IpcBatchStream {
    type Item = Result<RecordBatch, EtlArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let item = match &mut self.inner {
            BatchStreamInner::Stream(r) => r.next(),
            BatchStreamInner::File(r) => r.next(),
        };
        let out = translate_next(item, &self.state, &self.what);
        if matches!(out, Some(Err(_))) {
            self.failed = true;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Byte-slice helpers (fixtures, tests, small payloads)
// ---------------------------------------------------------------------------

/// Write batches as IPC stream bytes (schema message + batch
/// messages + end-of-stream). The schema comes from the caller so an
/// empty batch list still writes a valid stream.
pub fn write_ipc_stream_bytes(
    schema: &Schema,
    batches: &[RecordBatch],
) -> Result<Vec<u8>, EtlArrowError> {
    let mut buf = Vec::new();
    {
        let mut writer = StreamWriter::try_new(&mut buf, schema)?;
        for batch in batches {
            writer.write(batch)?;
        }
        writer.finish()?;
    }
    Ok(buf)
}

/// Write batches as IPC file bytes (magic + schema + batches +
/// footer).
pub fn write_ipc_file_bytes(
    schema: &Schema,
    batches: &[RecordBatch],
) -> Result<Vec<u8>, EtlArrowError> {
    let mut buf = Vec::new();
    {
        let mut writer = FileWriter::try_new(&mut buf, schema)?;
        for batch in batches {
            writer.write(batch)?;
        }
        writer.finish()?;
    }
    Ok(buf)
}

/// Read IPC stream bytes. The whole buffer must fit under `limit`
/// (the bytes are already in memory; the check keeps the API honest)
/// and every message must fit under it too.
pub fn read_ipc_stream_bytes(
    bytes: &[u8],
    limit: u64,
) -> Result<Vec<RecordBatch>, EtlArrowError> {
    if bytes.len() as u64 > limit {
        return Err(EtlArrowError::TooLarge {
            what: "IPC stream bytes".to_string(),
            bytes: bytes.len() as u64,
            limit,
        });
    }
    let state = Rc::new(CountState::new(limit));
    let mut reader = StreamReader::try_new(
        CountedReader::new(Cursor::new(bytes), Rc::clone(&state)),
        None,
    )?;
    state.reset();
    let mut out = Vec::new();
    while let Some(item) = translate_next(reader.next(), &state, "IPC stream bytes") {
        out.push(item?);
    }
    Ok(out)
}

/// Read IPC file bytes. Same caps as [`read_ipc_stream_bytes`].
pub fn read_ipc_file_bytes(
    bytes: &[u8],
    limit: u64,
) -> Result<Vec<RecordBatch>, EtlArrowError> {
    if bytes.len() as u64 > limit {
        return Err(EtlArrowError::TooLarge {
            what: "IPC file bytes".to_string(),
            bytes: bytes.len() as u64,
            limit,
        });
    }
    let state = Rc::new(CountState::new(limit));
    let mut reader = FileReader::try_new(
        CountedReader::new(Cursor::new(bytes), Rc::clone(&state)),
        None,
    )?;
    state.reset();
    let mut out = Vec::new();
    while let Some(item) = translate_next(reader.next(), &state, "IPC file bytes") {
        out.push(item?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Row counting + sampling (preflight support)
// ---------------------------------------------------------------------------

/// Count the rows in an IPC file by streaming its batches (O(file)
/// time, O(one batch) memory). Used by the loader's Arrow preflight.
pub fn count_ipc_rows(path: &Path, limit: u64) -> Result<u64, EtlArrowError> {
    let mut total: u64 = 0;
    for batch in IpcBatchStream::open(path, limit)? {
        total += batch?.num_rows() as u64;
    }
    Ok(total)
}

/// The 3-point sample: the JSON keys of the first / middle / last
/// rows. The Arrow analogue of the loader's `SampledKeys` — the
/// preflight only ever asks "did any sampled row carry a `model`
/// key", so keys are all it needs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SampledRowKeys {
    pub first: Option<Vec<String>>,
    pub middle: Option<Vec<String>>,
    pub last: Option<Vec<String>>,
}

impl SampledRowKeys {
    /// Did ANY sampled row carry a "model" key?
    pub fn any_has_model(&self) -> bool {
        [&self.first, &self.middle, &self.last]
            .iter()
            .any(|s| s.as_ref().is_some_and(|k| k.iter().any(|k| k == "model")))
    }
}

/// Sample the first / middle / last row keys of an IPC file.
///
/// Two streaming passes (O(file) time, O(one batch) memory): pass 1
/// counts rows, pass 2 picks rows 0, `total/2`, `total-1`. No values
/// are materialized — keys come from null bitmaps
/// ([`batch_row_keys`]). A row that fails key extraction (schema
/// drift inside the file) samples as `None`, exactly like the JSONL
/// sampler's `keys_of` returning `None` on an unparseable line.
pub fn sample_ipc_row_keys(
    path: &Path,
    kind: SchemaKind,
    limit: u64,
) -> Result<SampledRowKeys, EtlArrowError> {
    let total = count_ipc_rows(path, limit)?;
    if total == 0 {
        return Ok(SampledRowKeys::default());
    }
    let targets = [0u64, total / 2, total - 1];
    let mut found: [Option<Vec<String>>; 3] = [None, None, None];
    let mut seen: u64 = 0;
    let stream = IpcBatchStream::open(path, limit)?;
    for batch in stream {
        let batch = batch?;
        let rows = batch.num_rows() as u64;
        for (i, target) in targets.iter().enumerate() {
            if found[i].is_none() && *target >= seen && *target < seen + rows {
                let row = (*target - seen) as usize;
                found[i] = batch_row_keys(kind, &batch, row).ok();
            }
        }
        seen += rows;
        if found.iter().all(|f| f.is_some()) {
            break;
        }
    }
    Ok(SampledRowKeys {
        first: found[0].clone(),
        middle: found[1].clone(),
        last: found[2].clone(),
    })
}

// ---------------------------------------------------------------------------
// Measured timings (filled in by the timing test run — numbers, not vibes)
// ---------------------------------------------------------------------------

/// Measured Arrow-vs-JSONL timings on the shared fixture.
///
/// (Filled in after the timing test run; see the `timings` tests.)
pub fn leg_timings_note() -> &'static str {
    "MEASURED 2026-11-19 (debug build, shared box, other lanes building; \
     rerun `cargo test -p etl-arrow timings -- --nocapture` for fresh numbers). \
     Parse leg, 2000 rows x 256 dims, full-precision floats \
     (etl-arrow timings_arrow_vs_jsonl_on_shared_fixture): JSONL 895.7 ms \
     (7,884,700 bytes) vs Arrow IPC-stream 384.2 ms (6,330,824 bytes) = \
     2.33x faster, 1.25x smaller; JSONL parse shifted 87,968/512,000 \
     components by 1 ulp, Arrow preserved f64 bits exactly. \
     End-to-end loader, 25 rows x 1024 dims, simple-valued floats \
     (etl-load-embeddings arrow_leg_matches_jsonl_leg_end_to_end): JSONL \
     load 39.1 ms (51,687 bytes) vs Arrow file 59.4 ms (311,562 bytes) vs \
     Arrow stream 60.4 ms (310,664 bytes) — at 25 rows the Arrow leg is \
     SLOWER and LARGER: fixed IPC/schema overhead dominates, the union \
     struct encoding carries a text-offsets column alongside the f64 \
     column, and the fixture's simple floats (0.0, 21.0) spell compactly \
     in JSON. The two fixtures bracket the regimes: Arrow wins where \
     the pipeline actually lives (378k rows, full-precision floats, \
     parse-bound) and loses on tiny files. No release-build numbers \
     taken; debug ratios are indicative, not final."
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::{batch_to_values, values_to_batch};
    use crate::schema::embedding_schema;
    use etl_bounded_io::DEFAULT_MAX_PROVIDER_BYTES;
    use serde_json::{json, Value};
    use std::time::Instant;

    fn fixture_rows(n: usize, dims: usize) -> Vec<Value> {
        // Deterministic values, no RNG: a cheap LCG-style hash per
        // component so the fixture is stable across runs.
        (0..n)
            .map(|i| {
                let vec: Vec<Value> = (0..dims)
                    .map(|j| {
                        let x = (i.wrapping_mul(2654435761).wrapping_add(j.wrapping_mul(40503))
                            % 100000) as f64
                            / 100000.0
                            - 0.5;
                        json!(x)
                    })
                    .collect();
                json!({
                    "chunk_id": format!("c{i:05}"),
                    "embedding": vec,
                    "model": "nvidia/nemotron-3.5-embed-1b",
                    "model_version": "v1",
                })
            })
            .collect()
    }

    fn tmpfile(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir()
            .join(format!("etl-arrow-{}-{name}", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn ipc_stream_round_trip() {
        let rows = fixture_rows(10, 8);
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let bytes = write_ipc_stream_bytes(&embedding_schema(), &[batch]).unwrap();
        let back = read_ipc_stream_bytes(&bytes, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(back.len(), 1);
        let values = batch_to_values(SchemaKind::Embedding, &back[0]).unwrap();
        assert_eq!(values.len(), 10);
        for (want, got) in rows.iter().zip(values.iter()) {
            assert_eq!(
                serde_json::to_string(want).unwrap(),
                serde_json::to_string(got.as_ref().unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn ipc_file_round_trip() {
        let rows = fixture_rows(10, 8);
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let bytes = write_ipc_file_bytes(&embedding_schema(), &[batch]).unwrap();
        let back = read_ipc_file_bytes(&bytes, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        assert_eq!(back.len(), 1);
        let values = batch_to_values(SchemaKind::Embedding, &back[0]).unwrap();
        assert_eq!(values.len(), 10);
        for (want, got) in rows.iter().zip(values.iter()) {
            assert_eq!(
                serde_json::to_string(want).unwrap(),
                serde_json::to_string(got.as_ref().unwrap()).unwrap()
            );
        }
    }

    #[test]
    fn oversized_ipc_bytes_fail_cleanly() {
        let rows = fixture_rows(10, 8);
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let stream = write_ipc_stream_bytes(&embedding_schema(), &[batch.clone()]).unwrap();
        let file = write_ipc_file_bytes(&embedding_schema(), &[batch]).unwrap();
        // A limit smaller than the payload fails with the typed error.
        let err = read_ipc_stream_bytes(&stream, 16).unwrap_err();
        assert!(matches!(err, EtlArrowError::TooLarge { .. }), "{err}");
        assert!(err.to_string().contains("exceeds"), "{err}");
        let err = read_ipc_file_bytes(&file, 16).unwrap_err();
        assert!(matches!(err, EtlArrowError::TooLarge { .. }), "{err}");
        assert!(err.to_string().contains("exceeds"), "{err}");
    }

    #[test]
    fn per_message_cap_trips_on_one_big_batch_but_not_many_small_ones() {
        // Two small batches whose TOTAL exceeds the limit stream
        // fine: the cap is per message, not per file.
        let rows = fixture_rows(4, 4);
        let b1 = values_to_batch(SchemaKind::Embedding, &rows[..2]).unwrap();
        let b2 = values_to_batch(SchemaKind::Embedding, &rows[2..]).unwrap();
        let bytes = write_ipc_stream_bytes(&embedding_schema(), &[b1, b2]).unwrap();
        // The whole stream is bigger than 2048 bytes, but each
        // message is smaller — streaming with a 2048-byte cap works.
        assert!(bytes.len() as u64 > 2048, "fixture too small: {}", bytes.len());
        let p = tmpfile("two-small.arrows", &bytes);
        let stream = IpcBatchStream::open(&p, 2048).unwrap();
        let batches: Vec<_> = stream.map(|r| r.unwrap()).collect();
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].num_rows() + batches[1].num_rows(), 4);
        let _ = std::fs::remove_file(&p);

        // One batch bigger than the cap trips, cleanly.
        let big_rows = fixture_rows(64, 64);
        let big = values_to_batch(SchemaKind::Embedding, &big_rows).unwrap();
        let big_bytes = write_ipc_stream_bytes(&embedding_schema(), &[big]).unwrap();
        let p2 = tmpfile("one-big.arrows", &big_bytes);
        let mut stream = IpcBatchStream::open(&p2, 2048).unwrap();
        let err = stream.next().unwrap().unwrap_err();
        assert!(matches!(err, EtlArrowError::TooLarge { .. }), "{err}");
        // The stream is fused after the trip.
        assert!(stream.next().is_none());
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn corrupt_ipc_fails_cleanly_not_a_panic() {
        let err = read_ipc_stream_bytes(b"this is not arrow ipc at all........", 1024)
            .unwrap_err();
        assert!(matches!(err, EtlArrowError::Ipc(_)), "{err}");
        let err = read_ipc_file_bytes(b"this is not arrow ipc at all........", 1024)
            .unwrap_err();
        assert!(matches!(err, EtlArrowError::Ipc(_)), "{err}");
    }

    #[test]
    fn format_dispatch_by_extension() {
        assert_eq!(
            IpcFormat::from_path(Path::new("out.arrow")),
            Some(IpcFormat::File)
        );
        assert_eq!(
            IpcFormat::from_path(Path::new("out.arrows")),
            Some(IpcFormat::Stream)
        );
        assert_eq!(IpcFormat::from_path(Path::new("out.jsonl")), None);
        assert_eq!(IpcFormat::from_path(Path::new("out")), None);
        assert!(is_arrow_path(Path::new("a/b.arrow")));
        assert!(!is_arrow_path(Path::new("a/b.jsonl")));
    }

    #[test]
    fn count_and_sample_ipc_rows() {
        let mut rows = fixture_rows(9, 4);
        // The middle row (index 4) carries no model — the sampler
        // must still see model on first/last.
        rows[4].as_object_mut().unwrap().remove("model");
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let bytes = write_ipc_file_bytes(&embedding_schema(), &[batch]).unwrap();
        let p = tmpfile("sample.arrow", &bytes);
        assert_eq!(count_ipc_rows(&p, DEFAULT_MAX_PROVIDER_BYTES).unwrap(), 9);
        let s = sample_ipc_row_keys(&p, SchemaKind::Embedding, DEFAULT_MAX_PROVIDER_BYTES)
            .unwrap();
        assert!(s.first.as_ref().unwrap().contains(&"model".to_string()));
        assert!(!s.middle.as_ref().unwrap().contains(&"model".to_string()));
        assert!(s.last.as_ref().unwrap().contains(&"model".to_string()));
        assert!(s.any_has_model());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn timings_arrow_vs_jsonl_on_shared_fixture() {
        // The measured comparison: both legs on the SAME fixture,
        // same rows, same box. Prints timings (run with --nocapture
        // to see them).
        //
        // Precision note (measured, not assumed): the Arrow leg
        // preserves f64 bits EXACTLY, so its output is byte-identical
        // to the original rows. The JSONL leg parses floats with
        // serde_json's default features — `float_roundtrip` is NOT
        // enabled anywhere in this workspace — so its parse may shift
        // a component by 1 ulp. The assertion therefore compares the
        // JSONL leg against the Arrow leg within 1 ulp per component
        // (and counts the shifted components), instead of demanding
        // byte identity from a leg that cannot promise it. The
        // loader's f32 cast makes a 1-ulp f64 shift unobservable
        // downstream. No speed ordering is asserted — a loaded box
        // makes that flaky.
        let rows = fixture_rows(2000, 256);
        let batch = values_to_batch(SchemaKind::Embedding, &rows).unwrap();
        let ipc_bytes = write_ipc_stream_bytes(&embedding_schema(), &[batch]).unwrap();
        let jsonl: Vec<String> = rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect();
        let jsonl_bytes: usize = jsonl.iter().map(|l| l.len() + 1).sum();

        // JSONL leg: per-line parse, as the loader does it.
        let start = Instant::now();
        let mut via_jsonl: Vec<Value> = Vec::with_capacity(rows.len());
        for line in &jsonl {
            via_jsonl.push(serde_json::from_str(line).unwrap());
        }
        let jsonl_elapsed = start.elapsed();

        // Arrow leg: IPC read + batch -> Value conversion.
        let start = Instant::now();
        let batches = read_ipc_stream_bytes(&ipc_bytes, DEFAULT_MAX_PROVIDER_BYTES).unwrap();
        let mut via_arrow: Vec<Value> = Vec::with_capacity(rows.len());
        for b in &batches {
            for r in batch_to_values(SchemaKind::Embedding, b).unwrap() {
                via_arrow.push(r.unwrap());
            }
        }
        let arrow_elapsed = start.elapsed();

        assert_eq!(via_jsonl.len(), via_arrow.len());
        // The Arrow leg is bit-exact against the original rows.
        for (orig, got) in rows.iter().zip(via_arrow.iter()) {
            assert_eq!(
                serde_json::to_string(orig).unwrap(),
                serde_json::to_string(got).unwrap()
            );
        }
        // The JSONL leg agrees with the Arrow leg within 1 ulp per
        // component; strings and structure agree exactly.
        let mut shifted: u64 = 0;
        let mut components: u64 = 0;
        for (a, b) in via_jsonl.iter().zip(via_arrow.iter()) {
            assert_eq!(a["chunk_id"], b["chunk_id"]);
            assert_eq!(a["model"], b["model"]);
            assert_eq!(a["model_version"], b["model_version"]);
            let av = a["embedding"].as_array().unwrap();
            let bv = b["embedding"].as_array().unwrap();
            assert_eq!(av.len(), bv.len());
            for (x, y) in av.iter().zip(bv.iter()) {
                components += 1;
                let x = x.as_f64().unwrap();
                let y = y.as_f64().unwrap();
                if x != y {
                    shifted += 1;
                    // Within a few ulps (a 1-ulp shift at |x| <= 0.5
                    // is ~1.1e-16; 4*EPSILON is generous headroom).
                    assert!(
                        (x - y).abs() <= 4.0 * f64::EPSILON * x.abs().max(1.0),
                        "JSONL leg shifted a component by more than a few ulps: {x} vs {y}"
                    );
                }
            }
        }
        eprintln!(
            "[etl-arrow timings] fixture: {} rows x {} dims | JSONL leg: {:?} ({} bytes) | Arrow leg: {:?} ({} bytes) | speedup: {:.2}x | bytes ratio: {:.2}x | JSONL 1-ulp shifts: {}/{} components",
            rows.len(),
            256,
            jsonl_elapsed,
            jsonl_bytes,
            arrow_elapsed,
            ipc_bytes.len(),
            jsonl_elapsed.as_secs_f64() / arrow_elapsed.as_secs_f64(),
            jsonl_bytes as f64 / ipc_bytes.len() as f64,
            shifted,
            components,
        );
    }
}
