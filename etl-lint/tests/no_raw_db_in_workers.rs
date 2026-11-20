//! Grep-level proof that no raw DB session escapes into a worker
//! module (CHIMNEY 10/10 lane D7): no `rusqlite`, `Connection`, or
//! `Transaction` token in the production code of the enumerated
//! worker modules. Workers reach the database only through narrow
//! APIs — the loader traits (`AuditDb` / `ChecksDb` / `DrainDb` /
//! `ReceiptDb`), the pipeline's `DoneSetSource`, the stage's
//! `StageDb` methods / `StageTx`, the native units' path-taking
//! store functions — never a raw session.
//!
//! Scope: the worker modules enumerated in `WORKER_MODULES`, explicit
//! by design (a new worker module must be ADDED here — the guard
//! fails closed on an unlisted file only in the sense that it is
//! unscanned, so reviewers: check the list on every new module).
//! Deliberately NOT scanned:
//!
//! * Designated DB modules — the ONLY places that hold a session:
//!   `etl-pipeline/src/db.rs` (`SqliteDoneSet`),
//!   `etl-stage/src/db.rs` (`StageDb` / `StageTx`),
//!   `etl-load-embeddings/src/db.rs` (loader traits + adapters),
//!   `etl-native/src/store.rs` (narrow path-taking functions).
//! * The loader's writer main flow: `etl-load-embeddings/src/load.rs`
//!   (it IS the DB writer) and `cli.rs` (the entry point that opens
//!   the connection and hands it to the main flow).
//! * `etl-load-embeddings/src/config.rs`: the error-type module. It
//!   names `rusqlite::Error` in the `LoadError::Sqlite` variant only
//!   — a carried error value, not a session, with no query
//!   capability. Changing it would reshape the error type for no
//!   privilege gain.
//! * `chimney/src/*`: the top-level orchestrator binary, not a
//!   worker. Its DB touches (`plan.rs` read-only planning counts,
//!   `determinism.rs` self-test reads) are its own reads, never
//!   handed to a worker.
//! * `assemblies/*/src/*`: factory-GENERATED code (C9 precedent).
//!   The correct fix for a raw session there is a factory template
//!   change, not hand edits.
//! * `#[cfg(test)]` modules and `tests/` dirs — test code may hold
//!   raw connections (seeding, assertions). (This file lives in
//!   `tests/` precisely so its own token list is never scanned.)
//!
//! The rest of the workspace was grep-verified clean of production
//! `rusqlite` / `Connection` / `Transaction` at D7 time (the only
//! other mentions are `etl-parse` / `etl-extract` doc comments
//! stating the units use no rusqlite) — but those crates are NOT in
//! the enumerated guard: the guard pins the audited worker modules.
//!
//! The needles are built from pieces (A2-style, as in C9) so the
//! literal tokens never appear as needle strings in this file — a
//! naive repo-wide grep must not flag the guard itself.

use std::path::{Path, PathBuf};

/// (file, line-anchored snippet, justification). ZERO entries: every
/// raw session found by D7 was convertible to a narrow API.
const ALLOWLIST: &[(&str, &str, &str)] = &[];

/// The worker modules, enumerated explicitly. Every file here must
/// be free of raw DB sessions in production code.
const WORKER_MODULES: &[&str] = &[
    // Embed lane + pipeline flow (etl-pipeline/src/db.rs excluded:
    // designated DB module).
    "etl-pipeline/src/embed_lane.rs",
    "etl-pipeline/src/flow.rs",
    "etl-pipeline/src/lib.rs",
    "etl-pipeline/src/receipt.rs",
    // Stage flow + helpers (etl-stage/src/db.rs excluded: designated
    // DB module).
    "etl-stage/src/adapters.rs",
    "etl-stage/src/flow.rs",
    "etl-stage/src/health.rs",
    "etl-stage/src/lib.rs",
    "etl-stage/src/mappers.rs",
    "etl-stage/src/receipt.rs",
    // Loader helpers (etl-load-embeddings/src/db.rs excluded:
    // designated DB module; load.rs/cli.rs excluded: writer main
    // flow + entry point; config.rs excluded: error-type module).
    "etl-load-embeddings/src/arrow_rows.rs",
    "etl-load-embeddings/src/audit.rs",
    "etl-load-embeddings/src/checks.rs",
    "etl-load-embeddings/src/dedup.rs",
    "etl-load-embeddings/src/drain.rs",
    "etl-load-embeddings/src/lib.rs",
    "etl-load-embeddings/src/main.rs",
    "etl-load-embeddings/src/manifest.rs",
    "etl-load-embeddings/src/promotion.rs",
    "etl-load-embeddings/src/provenance.rs",
    "etl-load-embeddings/src/receipt.rs",
    // Native work-order units + shared code (etl-native/src/store.rs
    // excluded: designated DB module).
    "etl-native/src/common.rs",
    "etl-native/src/lib.rs",
    "etl-native/src/merkle.rs",
    "etl-native/src/wo064.rs",
    "etl-native/src/wo080.rs",
    "etl-native/src/wo085.rs",
    "etl-native/src/wo093.rs",
    "etl-native/src/wo095.rs",
    "etl-native/src/wo105.rs",
    "etl-native/src/wo107.rs",
    "etl-native/src/wo117.rs",
    "etl-native/src/wo125.rs",
    "etl-native/src/wo127.rs",
    "etl-native/src/wo133.rs",
    "etl-native/src/wo135.rs",
    "etl-native/src/wo143.rs",
    "etl-native/src/wo145.rs",
    "etl-native/src/wo159.rs",
    "etl-native/src/wo161.rs",
    "etl-native/src/wo176.rs",
    "etl-native/src/wo178.rs",
    // Embed providers + flow (verified production-clean at D7).
    "etl-embed/src/adapters.rs",
    "etl-embed/src/cf_provider.rs",
    "etl-embed/src/fb_provider.rs",
    "etl-embed/src/flow.rs",
    "etl-embed/src/lib.rs",
    "etl-embed/src/mappers.rs",
    "etl-embed/src/provider.rs",
    "etl-embed/src/receipt.rs",
    // Guard stage (verified production-clean at D7).
    "etl-guard/src/adapters.rs",
    "etl-guard/src/flow.rs",
    "etl-guard/src/lib.rs",
    "etl-guard/src/mappers.rs",
    "etl-guard/src/receipt.rs",
    // Ingest pipeline (verified production-clean at D7).
    "ingest-etl/src/checks.rs",
    "ingest-etl/src/hash.rs",
    "ingest-etl/src/ingest_stages.rs",
    "ingest-etl/src/lib.rs",
    "ingest-etl/src/manifest.rs",
    "ingest-etl/src/pipeline.rs",
    "ingest-etl/src/quarantine.rs",
    "ingest-etl/src/receipt.rs",
    "ingest-etl/src/stage.rs",
    // Ingest binary crate (verified production-clean at D7).
    "ingest/src/lib.rs",
    "ingest/src/main.rs",
    // Digest (verified production-clean at D7).
    "etl-digest/src/lib.rs",
];

/// Raw-session needles, built from pieces so the literal tokens
/// never appear in this file. Each entry is (needle, kind label).
fn needles() -> Vec<(String, &'static str)> {
    vec![
        (["rus", "qlite"].concat(), "rusqlite"),
        (["Con", "nection"].concat(), "Connection"),
        (["Trans", "action"].concat(), "Transaction"),
    ]
}

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is etl-lint/; the workspace root is its parent.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("etl-lint lives in the workspace root")
        .to_path_buf()
}

/// One cleaned line: (line number, comment/string-stripped text, raw text).
type CleanedLine = (usize, String, String);

/// Strip comments and strings, blanking removed spans (state persists
/// across lines for multi-line strings / block comments / raw strings).
/// Port of the C9 inventory stripper (shared shape with
/// `no_panics_on_run_path.rs`).
fn clean_lines(text: &str) -> Vec<CleanedLine> {
    let mut out = Vec::new();
    let mut in_block = false;
    let mut in_str = false;
    let mut esc = false;
    let mut raw_hashes: Option<usize> = None;
    for (idx, line) in text.lines().enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let mut res: Vec<char> = Vec::with_capacity(chars.len());
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            let nxt = chars.get(i + 1).copied().unwrap_or('\0');
            if let Some(h) = raw_hashes {
                // The closing quote needs all h hashes after it on
                // this line; an empty tail must NOT count (`.all()` on
                // an empty iterator is vacuously true).
                if c == '"'
                    && chars.len() - (i + 1) >= h
                    && chars[i + 1..i + 1 + h].iter().all(|&x| x == '#')
                {
                    raw_hashes = None;
                    i += 1 + h;
                    continue;
                }
                i += 1;
                continue;
            }
            if in_block {
                if c == '*' && nxt == '/' {
                    in_block = false;
                    i += 2;
                    continue;
                }
                i += 1;
                continue;
            }
            if in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if c == '/' && nxt == '/' {
                break;
            }
            if c == '/' && nxt == '*' {
                in_block = true;
                i += 2;
                continue;
            }
            if c == 'r' && nxt == '"' {
                raw_hashes = Some(0);
                i += 2;
                continue;
            }
            if c == 'r' && nxt == '#' {
                let mut j = i + 1;
                while j < chars.len() && chars[j] == '#' {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '"' {
                    raw_hashes = Some(j - (i + 1));
                    i = j + 1;
                    continue;
                }
            }
            if c == '"' {
                in_str = true;
                i += 1;
                continue;
            }
            if c == '\'' {
                // Char literal 'x' / '\'' / '\n' — blank only when it
                // closes on this line within 4 chars; a lifetime 'a
                // keeps its quote (it is not a string).
                let mut j = i + 1;
                let mut closed = None;
                while j < chars.len() && j - i <= 4 {
                    if chars[j] == '\'' {
                        closed = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(j) = closed {
                    i = j + 1;
                    continue;
                }
                res.push(c);
                i += 1;
                continue;
            }
            res.push(c);
            i += 1;
        }
        out.push((idx + 1, res.into_iter().collect(), line.to_string()));
    }
    out
}

/// Drop `#[cfg(test)]` modules/items with brace-matching on the
/// cleaned text. Returns (kept lines, number of test items stripped).
fn strip_test_modules(cleaned: &[CleanedLine]) -> (Vec<CleanedLine>, usize) {
    let mut kept: Vec<CleanedLine> = Vec::new();
    let mut stripped = 0usize;
    let n = cleaned.len();
    let mut i = 0;
    while i < n {
        if cleaned[i].1.contains("#[cfg(test)]") {
            stripped += 1;
            let mut j = i + 1;
            while j < n
                && (cleaned[j].1.trim().is_empty() || cleaned[j].1.trim().starts_with("#["))
            {
                j += 1;
            }
            if j >= n {
                i = j;
                continue;
            }
            // Skip the following item: brace block or ;-terminated.
            let mut depth: i32 = 0;
            let mut started = false;
            let mut k = j;
            while k < n {
                for ch in cleaned[k].1.chars() {
                    if ch == '{' {
                        depth += 1;
                        started = true;
                    } else if ch == '}' {
                        depth -= 1;
                    }
                }
                k += 1;
                if started && depth == 0 {
                    break;
                }
                if !started && cleaned[k - 1].1.contains(';') {
                    break;
                }
            }
            i = k;
            continue;
        }
        kept.push(cleaned[i].clone());
        i += 1;
    }
    (kept, stripped)
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Count occurrences of `needle` in `line`. These needles are type
/// names, so they need a word boundary on BOTH sides (unlike C9's
/// method-call needles, which start with `.`): `MyConnection` or
/// `Connections` must not count, and neither must `rusqlitex`.
fn count_occurrences(line: &str, needle: &str) -> usize {
    let mut count = 0;
    let mut start = 0;
    while let Some(pos) = line[start..].find(needle) {
        let abs = start + pos;
        let left_ok =
            abs == 0 || !is_ident_char(line[..abs].chars().last().unwrap());
        let after = abs + needle.len();
        let right_ok = after >= line.len()
            || !is_ident_char(line[after..].chars().next().unwrap());
        if left_ok && right_ok {
            count += 1;
        }
        start = after;
    }
    count
}

#[test]
fn no_raw_db_sessions_in_worker_modules() {
    // Every allowlist entry needs a justification; an unjustified
    // entry is a failure by definition.
    for (file, snippet, why) in ALLOWLIST {
        assert!(!why.trim().is_empty(), "allowlist entry {file}:{snippet} has no justification");
    }

    let root = workspace_root();

    // Positive controls: the enumeration really covers the converted
    // workers — the eight native units, the four loader helpers, the
    // embed lane, and the stage flow.
    for probe in [
        "etl-native/src/wo105.rs",
        "etl-native/src/wo107.rs",
        "etl-native/src/wo117.rs",
        "etl-native/src/wo125.rs",
        "etl-native/src/wo127.rs",
        "etl-native/src/wo143.rs",
        "etl-native/src/wo159.rs",
        "etl-native/src/wo161.rs",
        "etl-load-embeddings/src/audit.rs",
        "etl-load-embeddings/src/checks.rs",
        "etl-load-embeddings/src/drain.rs",
        "etl-load-embeddings/src/receipt.rs",
        "etl-pipeline/src/embed_lane.rs",
        "etl-stage/src/flow.rs",
    ] {
        assert!(
            WORKER_MODULES.contains(&probe),
            "enumeration missed {probe}"
        );
    }
    // And the exclusions are NOT in the list (a listed designated DB
    // module would fail the guard by design — the list must stay the
    // worker set, not the whole tree).
    for excluded in [
        "etl-pipeline/src/db.rs",
        "etl-stage/src/db.rs",
        "etl-load-embeddings/src/db.rs",
        "etl-load-embeddings/src/load.rs",
        "etl-load-embeddings/src/cli.rs",
        "etl-load-embeddings/src/config.rs",
        "etl-native/src/store.rs",
        "chimney/src/plan.rs",
        "chimney/src/determinism.rs",
    ] {
        assert!(
            !WORKER_MODULES.contains(&excluded),
            "enumeration wrongly includes excluded {excluded}"
        );
    }

    let needles = needles();
    let mut hits: Vec<(String, usize, &'static str, String)> = Vec::new();
    let mut stripped_total = 0usize;
    for rel in WORKER_MODULES {
        let path = root.join(rel);
        assert!(path.is_file(), "enumerated worker module missing: {rel}");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("read {rel}: {e}"));
        let cleaned = clean_lines(&text);
        let (kept, stripped) = strip_test_modules(&cleaned);
        stripped_total += stripped;
        // Leak check: a surviving #[test] means the stripper failed
        // and test code is being scanned as production — fail loudly
        // rather than silently passing on a broken scan.
        for (lineno, clean, raw) in &kept {
            assert!(
                !clean.contains("#[test]"),
                "stripper leak in {rel}:{lineno}: #[test] survived stripping: {}",
                raw.trim()
            );
        }
        for (lineno, clean, raw) in &kept {
            for (needle, kind) in &needles {
                let n = count_occurrences(clean, needle);
                for _ in 0..n {
                    hits.push((rel.to_string(), *lineno, kind, raw.trim().to_string()));
                }
            }
        }
    }
    assert!(
        stripped_total > 0,
        "the stripper removed zero #[cfg(test)] items — the scan is not exercising test stripping"
    );

    // Apply the allowlist (file + line-anchored snippet must both match).
    let mut unallowed: Vec<(String, usize, &'static str, String)> = Vec::new();
    for hit in &hits {
        let allowed = ALLOWLIST.iter().any(|(file, snippet, _why)| {
            hit.0 == *file && hit.3.contains(snippet)
        });
        if !allowed {
            unallowed.push(hit.clone());
        }
    }
    if !unallowed.is_empty() {
        let mut msg = format!(
            "{} raw DB session site(s) in worker modules (route through the narrow API, or justify an allowlist entry):\n",
            unallowed.len()
        );
        for (file, lineno, kind, line) in &unallowed {
            msg.push_str(&format!("  {file}:{lineno} [{kind}] {line}\n"));
        }
        panic!("{msg}");
    }
}
