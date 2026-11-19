//! Bounded reads for provider output, model data, and HTTP responses.
//!
//! CHIMNEY 10/10 Wave C, backlog C2 (R6 W6): provider reads were
//! unbounded — `read_to_string` on whole provider output/model files,
//! `resp.text()` / `resp.json()` on HTTP bodies, `read_to_end` on the
//! authd socket, and `Command::output()` on embed-binary subprocesses.
//! A malfunctioning provider (or proxy) could OOM the loader.
//!
//! Every read in this module enforces a byte cap and fails with the
//! named [`BoundedReadError::TooLarge`] error instead of growing memory
//! without bound. No read here ever allocates more than `limit + 1`
//! bytes for the payload itself (plus a small fixed buffer).
//!
//! The one cap: [`DEFAULT_MAX_PROVIDER_BYTES`] (64 MiB). A legit
//! provider response is ~400 KB (one batch of embeddings); a legit
//! embedding line is ~40 KB; a legit chunk-text line is at most ~2 MiB
//! (the ingest `MAX_FILE_BYTES` bound). 64 MiB is 160x headroom over
//! the largest legit whole read and 30x over the largest legit line,
//! while still bounding worst-case memory per read to a known number.
//! Callers that already have configuration (provider configs, the
//! loader's `LoadConfig`, the embed binaries' env vars) may pass a
//! different limit; the constant is the default everywhere.

use std::fs::File;
use std::io::{self, BufRead, Read};
use std::path::Path;
use std::process::Command;

/// Default cap for any single provider-output read: a whole file, a
/// whole HTTP response body, a subprocess stream, or a single line.
/// 64 MiB.
pub const DEFAULT_MAX_PROVIDER_BYTES: u64 = 64 * 1024 * 1024;

/// Default cap for a single line of provider output. Same value as
/// [`DEFAULT_MAX_PROVIDER_BYTES`] by design: one cap, one number to
/// reason about. (A legit line is far smaller; see the module docs.)
pub const DEFAULT_MAX_LINE_BYTES: u64 = DEFAULT_MAX_PROVIDER_BYTES;

/// A bounded read failed. `TooLarge` is the clean failure for an
/// oversized provider response: the caller must surface it, never
/// retry it (the same provider will return the same oversized output)
/// and never fall back to an unbounded read.
#[derive(Debug, thiserror::Error)]
pub enum BoundedReadError {
    /// The read exceeded its byte cap. `what` names the thing read
    /// (path, URL label, or stream); `limit` is the cap in bytes.
    #[error("{what} exceeds the {limit}-byte bounded-read limit Fix: raise the cap (--max-provider-bytes, or NV_EMBED_MAX_RESPONSE_BYTES / FB_EMBED_MAX_RESPONSE_BYTES / CF_EMBED_MAX_RESPONSE_BYTES; default 67108864) or split the input into smaller reads")]
    TooLarge { what: String, limit: u64 },
    /// An underlying I/O failure while reading `what`.
    #[error("io error reading {what}: {source} Fix: check the file path exists and is readable, then re-run")]
    Io {
        what: String,
        #[source]
        source: io::Error,
    },
    /// The bytes read were not valid UTF-8 where a `String` was required.
    #[error("invalid UTF-8 in {what}: {source} Fix: re-encode the input as UTF-8, or re-run the step that produced it")]
    InvalidUtf8 {
        what: String,
        #[source]
        source: std::string::FromUtf8Error,
    },
}

impl BoundedReadError {
    /// True only for [`BoundedReadError::TooLarge`]. Callers that
    /// degrade other read errors (e.g. an error body that fails
    /// mid-read degrades to an empty body) must still fail hard on
    /// `TooLarge` — a retry would fetch the same oversized output.
    pub fn is_too_large(&self) -> bool {
        matches!(self, BoundedReadError::TooLarge { .. })
    }

    /// Concrete next action for the user (B3). Every variant carries
    /// one; the same text is appended to the Display as `Fix: ...`.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            BoundedReadError::TooLarge { .. } => "raise the cap (--max-provider-bytes, or NV_EMBED_MAX_RESPONSE_BYTES / FB_EMBED_MAX_RESPONSE_BYTES / CF_EMBED_MAX_RESPONSE_BYTES; default 67108864) or split the input into smaller reads",
            BoundedReadError::Io { .. } => "check the file path exists and is readable, then re-run",
            BoundedReadError::InvalidUtf8 { .. } => "re-encode the input as UTF-8, or re-run the step that produced it",
        })
    }
}

/// Resolve a byte limit from an environment variable: parses as `u64`,
/// falls back to `default` when unset, unparsable, or zero. Used by the
/// embed binaries (`*_MAX_RESPONSE_BYTES`), which already configure
/// themselves through env vars.
pub fn limit_from_env(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// Read a reader to end, capped at `limit` bytes. Reads at most
/// `limit + 1` bytes (the extra byte is the oversize probe); returns
/// [`BoundedReadError::TooLarge`] when the input is longer. `what`
/// names the thing read for the error message.
///
/// Works for any [`Read`] — including `reqwest::blocking::Response`,
/// which implements `Read`, so HTTP bodies go through this instead of
/// the unbounded `Response::text()` / `Response::json()`.
pub fn read_to_end_capped<R: Read>(
    mut reader: R,
    limit: u64,
    what: &str,
) -> Result<Vec<u8>, BoundedReadError> {
    let mut buf = Vec::new();
    reader
        .by_ref()
        .take(limit.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|source| BoundedReadError::Io {
            what: what.to_string(),
            source,
        })?;
    if buf.len() as u64 > limit {
        return Err(BoundedReadError::TooLarge {
            what: what.to_string(),
            limit,
        });
    }
    Ok(buf)
}

/// Read a whole file, capped at `limit` bytes. Fails fast from the
/// file's metadata length when the file is already known to be too
/// large (no bytes read at all); the `take(limit + 1)` probe still
/// guards files whose size grows or is misreported.
pub fn read_file_capped(path: &Path, limit: u64) -> Result<Vec<u8>, BoundedReadError> {
    let what = path.display().to_string();
    let file = File::open(path).map_err(|source| BoundedReadError::Io {
        what: what.clone(),
        source,
    })?;
    if let Ok(meta) = file.metadata() {
        if meta.len() > limit {
            return Err(BoundedReadError::TooLarge { what, limit });
        }
    }
    read_to_end_capped(file, limit, &what)
}

/// Read a whole file as a UTF-8 string, capped at `limit` bytes.
/// The bounded replacement for `std::fs::read_to_string` on provider
/// output and model files.
pub fn read_file_to_string_capped(path: &Path, limit: u64) -> Result<String, BoundedReadError> {
    let what = path.display().to_string();
    let bytes = read_file_capped(path, limit)?;
    String::from_utf8(bytes).map_err(|source| BoundedReadError::InvalidUtf8 { what, source })
}

/// Read one line (up to and including `\n`), capped at `limit` bytes
/// for the line itself. Returns the number of bytes appended to `buf`
/// (0 at EOF), like [`BufRead::read_line`]. A line longer than `limit`
/// returns [`BoundedReadError::TooLarge`] — the caller must treat it
/// as fatal, not continue reading (the stream position is mid-line).
///
/// A line of exactly `limit` bytes plus its `\n` reads fine; only
/// lines longer than `limit` fail.
pub fn read_line_capped<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    limit: u64,
    what: &str,
) -> Result<usize, BoundedReadError> {
    let n = reader
        .by_ref()
        .take(limit.saturating_add(1))
        .read_line(buf)
        .map_err(|source| BoundedReadError::Io {
            what: what.to_string(),
            source,
        })?;
    // The take() probe read limit+1 bytes without reaching a newline:
    // the line is longer than the limit. (A line of exactly `limit`
    // bytes plus `\n` also reads limit+1 bytes, but ends with `\n`.)
    if n as u64 > limit && !buf.ends_with('\n') {
        return Err(BoundedReadError::TooLarge {
            what: what.to_string(),
            limit,
        });
    }
    Ok(n)
}

/// Line iterator over a [`BufRead`] with a per-line byte cap: the
/// bounded replacement for `BufRead::lines` on provider-output files.
/// Yields `Ok(line)` with the trailing `\n` (and `\r\n`) stripped,
/// like [`std::io::Lines`]; yields `Err(BoundedReadError::TooLarge)`
/// on a line longer than `limit`. After an error the iterator is
/// spent — callers must treat the error as fatal.
pub struct CappedLines<R: BufRead> {
    reader: R,
    limit: u64,
    what: String,
}

/// Build a [`CappedLines`] iterator over `reader` with a per-line cap
/// of `limit` bytes. `what` names the source for error messages.
pub fn capped_lines<R: BufRead>(reader: R, limit: u64, what: &str) -> CappedLines<R> {
    CappedLines {
        reader,
        limit,
        what: what.to_string(),
    }
}

impl<R: BufRead> Iterator for CappedLines<R> {
    type Item = Result<String, BoundedReadError>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut buf = String::new();
        match read_line_capped(&mut self.reader, &mut buf, self.limit, &self.what) {
            Ok(0) => None,
            Ok(_) => {
                if buf.ends_with('\n') {
                    buf.pop();
                    if buf.ends_with('\r') {
                        buf.pop();
                    }
                }
                Some(Ok(buf))
            }
            Err(e) => Some(Err(e)),
        }
    }
}

/// The result of [`capture_output_bounded`]: the child's exit status
/// plus its (capped) stdout and stderr.
#[derive(Debug)]
pub struct BoundedOutput {
    pub status: std::process::ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Run a child process and capture its stdout/stderr, each capped at
/// `limit` bytes: the bounded replacement for `Command::output()` on
/// embed-binary subprocesses. Stdin is null, as in `output()`.
///
/// On an oversized stream the child is killed immediately (so the
/// other pipe closes instead of deadlocking the wait) and
/// [`BoundedReadError::TooLarge`] is returned. The exit status is
/// still reaped before returning, so no zombie is left behind.
pub fn capture_output_bounded(
    cmd: &mut Command,
    limit: u64,
    what: &str,
) -> Result<BoundedOutput, BoundedReadError> {
    use std::process::Stdio;
    use std::sync::mpsc;

    let what = what.to_string();
    let mut child = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| BoundedReadError::Io {
            what: what.clone(),
            source,
        })?;
    let missing_pipe = |which: &str| BoundedReadError::Io {
        what: what.clone(),
        source: io::Error::new(
            io::ErrorKind::Other,
            format!("child {which} pipe missing after spawn with piped stdio"),
        ),
    };
    let stdout_pipe = child.stdout.take().ok_or_else(|| missing_pipe("stdout"))?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| missing_pipe("stderr"))?;

    // One reader thread per stream: both pipes must drain concurrently
    // or a child filling one pipe deadlocks the other. (ChildStdout
    // and ChildStderr are distinct types, so the two spawns are written
    // out — they cannot share one array literal.)
    let (tx, rx) = mpsc::channel::<(bool, Result<Vec<u8>, BoundedReadError>)>();
    {
        let tx = tx.clone();
        let stream_what = format!("{what} stdout");
        std::thread::spawn(move || {
            let res = read_to_end_capped(stdout_pipe, limit, &stream_what);
            let _ = tx.send((true, res));
        });
    }
    {
        let tx = tx.clone();
        let stream_what = format!("{what} stderr");
        std::thread::spawn(move || {
            let res = read_to_end_capped(stderr_pipe, limit, &stream_what);
            let _ = tx.send((false, res));
        });
    }
    drop(tx);

    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();
    let mut too_large: Option<BoundedReadError> = None;
    let mut io_err: Option<BoundedReadError> = None;
    for _ in 0..2 {
        let (is_stdout, res) = match rx.recv() {
            Ok(r) => r,
            Err(_) => {
                // Both reader threads died without sending. Kill and
                // reap the child, then fail — never leave it running.
                let _ = child.kill();
                let _ = child.wait();
                return Err(BoundedReadError::Io {
                    what,
                    source: io::Error::new(
                        io::ErrorKind::Other,
                        "bounded capture reader thread failed",
                    ),
                });
            }
        };
        match res {
            Ok(bytes) => {
                if is_stdout {
                    stdout_bytes = bytes;
                } else {
                    stderr_bytes = bytes;
                }
            }
            Err(e @ BoundedReadError::TooLarge { .. }) => {
                // Stop the flood: killing the child closes the other
                // pipe, so the second recv returns instead of hanging.
                let _ = child.kill();
                if too_large.is_none() {
                    too_large = Some(e);
                }
            }
            Err(e) => {
                let _ = child.kill();
                if io_err.is_none() {
                    io_err = Some(e);
                }
            }
        }
    }
    let status = child
        .wait()
        .map_err(|source| BoundedReadError::Io {
            what: what.clone(),
            source,
        })?;
    if let Some(e) = too_large {
        return Err(e);
    }
    if let Some(e) = io_err {
        return Err(e);
    }
    Ok(BoundedOutput {
        status,
        stdout: stdout_bytes,
        stderr: stderr_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    fn tmpfile(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = std::env::temp_dir()
            .join(format!("bounded-io-{}-{}", std::process::id(), name));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn oversized_file_fails_cleanly_with_named_error() {
        // The required C2 test shape: an oversized provider response
        // fails with the named TooLarge error, not a crash — and the
        // read never buffers the whole oversized input.
        let p = tmpfile("oversized", &vec![b'x'; 2048]);
        let err = read_file_to_string_capped(&p, 1024).unwrap_err();
        match &err {
            BoundedReadError::TooLarge { what, limit } => {
                assert_eq!(*limit, 1024);
                assert!(what.contains("oversized"));
            }
            other => panic!("expected TooLarge, got {other:?}"),
        }
        assert!(err.to_string().contains("exceeds the 1024-byte"));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn oversized_reader_fails_cleanly_without_buffering_it_all() {
        // A 2 MiB "provider response" against a 1 KiB cap: the error
        // must arrive without the 2 MiB ever being buffered.
        let big = Cursor::new(vec![b'y'; 2 * 1024 * 1024]);
        let err = read_to_end_capped(big, 1024, "provider response").unwrap_err();
        assert!(matches!(err, BoundedReadError::TooLarge { limit: 1024, .. }));
    }

    #[test]
    fn exact_limit_reads_fine_and_one_byte_over_fails() {
        let p = tmpfile("exact", &vec![b'z'; 1024]);
        assert_eq!(read_file_capped(&p, 1024).unwrap().len(), 1024);
        let p2 = tmpfile("one-over", &vec![b'z'; 1025]);
        assert!(matches!(
            read_file_capped(&p2, 1024).unwrap_err(),
            BoundedReadError::TooLarge { .. }
        ));
        let _ = std::fs::remove_file(&p);
        let _ = std::fs::remove_file(&p2);
    }

    #[test]
    fn oversized_line_fails_cleanly_and_short_lines_pass() {
        let data = format!("ok\n{}\n", "x".repeat(2048));
        let mut it = capped_lines(BufReader::new(Cursor::new(data)), 1024, "out.jsonl");
        assert_eq!(it.next().unwrap().unwrap(), "ok");
        let err = it.next().unwrap().unwrap_err();
        assert!(matches!(err, BoundedReadError::TooLarge { .. }));
    }

    #[test]
    fn line_of_exactly_limit_bytes_plus_newline_reads_fine() {
        let data = format!("{}\n", "x".repeat(1024));
        let mut it = capped_lines(BufReader::new(Cursor::new(data)), 1024, "out.jsonl");
        assert_eq!(it.next().unwrap().unwrap().len(), 1024);
        assert!(it.next().is_none());
    }

    #[test]
    fn capped_lines_strips_crlf_like_lines() {
        let data = "a\r\nb\nc";
        let lines: Vec<String> = capped_lines(BufReader::new(Cursor::new(data)), 1024, "t")
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(lines, vec!["a", "b", "c"]);
    }

    #[test]
    fn invalid_utf8_is_a_named_error_not_a_panic() {
        let p = tmpfile("bad-utf8", &[0xff, 0xfe, 0xfd]);
        let err = read_file_to_string_capped(&p, 1024).unwrap_err();
        assert!(matches!(err, BoundedReadError::InvalidUtf8 { .. }));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn limit_from_env_parses_and_falls_back() {
        let var = "BOUNDED_IO_TEST_LIMIT_XYZ";
        std::env::set_var(var, "2048");
        assert_eq!(limit_from_env(var, 1024), 2048);
        std::env::set_var(var, "not-a-number");
        assert_eq!(limit_from_env(var, 1024), 1024);
        std::env::set_var(var, "0");
        assert_eq!(limit_from_env(var, 1024), 1024);
        std::env::remove_var(var);
        assert_eq!(limit_from_env(var, 1024), 1024);
    }

    #[test]
    #[cfg(unix)]
    fn capture_output_bounded_returns_small_outputs() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("echo out; echo err >&2");
        let out = capture_output_bounded(&mut cmd, 1024, "test child").unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout, b"out\n");
        assert_eq!(out.stderr, b"err\n");
    }

    #[test]
    #[cfg(unix)]
    fn capture_output_bounded_kills_a_flooding_child() {
        // `yes` floods stdout forever; the cap must kill it and fail
        // cleanly instead of buffering forever.
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("yes | head -c 1000000");
        let err = capture_output_bounded(&mut cmd, 1024, "flooding child").unwrap_err();
        assert!(matches!(err, BoundedReadError::TooLarge { .. }));
    }

    #[test]
    #[cfg(unix)]
    fn capture_output_bounded_reports_exit_status() {
        let mut cmd = Command::new("sh");
        cmd.arg("-c").arg("echo boom >&2; exit 3");
        let out = capture_output_bounded(&mut cmd, 1024, "failing child").unwrap();
        assert_eq!(out.status.code(), Some(3));
        assert_eq!(out.stderr, b"boom\n");
    }
}

#[cfg(test)]
mod suggestion_tests {
    use super::*;

    fn all_bounded_read_errors() -> Vec<BoundedReadError> {
        vec![
            BoundedReadError::TooLarge { what: "out.jsonl".to_string(), limit: 1024 },
            BoundedReadError::Io {
                what: "out.jsonl".to_string(),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
            },
            BoundedReadError::InvalidUtf8 {
                what: "out.jsonl".to_string(),
                source: String::from_utf8(vec![0xff]).unwrap_err(),
            },
        ]
    }

    #[test]
    fn bounded_read_error_suggestion_present() {
        for e in all_bounded_read_errors() {
            assert!(e.suggestion().is_some_and(|s| !s.is_empty()), "{e:?} has no suggestion");
        }
    }

    #[test]
    fn bounded_read_error_display_has_fix() {
        for e in all_bounded_read_errors() {
            let shown = e.to_string();
            assert!(shown.contains("Fix: "), "{shown}");
            assert!(shown.contains(e.suggestion().unwrap()), "{shown}");
        }
    }
}
