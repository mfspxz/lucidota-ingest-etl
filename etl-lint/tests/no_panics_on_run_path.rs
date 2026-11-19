//! Grep-level proof that the production run path carries ZERO panic
//! sites (CHIMNEY 10/10 lane C9): no `unwrap()` / `expect()` /
//! `panic!` / `assert!` / `unreachable!` / `todo!` /
//! `unimplemented!` (or their `debug_` / `_eq` / `_ne` variants) in
//! production code reachable from `main()`.
//!
//! Scope: every workspace member's `src/` tree, plus the factory
//! assembly units (`assemblies/*/src/u*.rs` — the units ARE run-path
//! code, adapted by the etl-* stages). Deliberately NOT scanned:
//!
//! * `#[cfg(test)]` modules and `tests/` dirs — test code may panic.
//!   (This file lives in `tests/` precisely so its own token list is
//!   never scanned.)
//! * `assemblies/*/src/lib.rs` `build()` fns: 96 `wire().expect()`
//!   sites in factory-generated code, with NO caller anywhere in the
//!   workspace (verified by grep at C9) — not on the run path. The
//!   correct fix is a factory template change (`try_build()`), not
//!   hand edits; hand-editing generated code would be reverted by the
//!   next regen. See the C9 lane report.
//!
//! The needles are built from pieces (A2-style) so the literal panic
//! call syntax never appears in this file — a naive repo-wide grep
//! must not flag the guard itself.
//!
//! Allowlist: `(file, line-anchored snippet, justification)` entries
//! for sites genuinely unreachable in production that cannot be
//! converted. Prefer ZERO entries; an entry without a justification
//! fails the test. C9 shipped with zero.

use std::path::{Path, PathBuf};

/// (file, line-anchored snippet, justification). ZERO entries: every
/// panic site found by C9 was convertible to a typed error.
const ALLOWLIST: &[(&str, &str, &str)] = &[];

/// Panic needles, built from pieces so the literal call syntax never
/// appears in this file. Each entry is (needle, kind label).
fn needles() -> Vec<(String, &'static str)> {
    let dot = ".";
    let bang = "!";
    let open = "(";
    let close = ")";
    vec![
        ([dot, "unw", "rap", open, close].concat(), "unwrap"),
        ([dot, "exp", "ect", open].concat(), "expect"),
        (["pan", "ic", bang].concat(), "panic"),
        (["debug_assert_eq", bang].concat(), "debug_assert_eq"),
        (["debug_assert_ne", bang].concat(), "debug_assert_ne"),
        (["debug_assert", bang].concat(), "debug_assert"),
        (["assert_eq", bang].concat(), "assert_eq"),
        (["assert_ne", bang].concat(), "assert_ne"),
        (["ass", "ert", bang].concat(), "assert"),
        (["unreach", "able", bang].concat(), "unreachable"),
        (["to", "do", bang].concat(), "todo"),
        (["unimple", "mented", bang].concat(), "unimplemented"),
    ]
}

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR is etl-lint/; the workspace root is its parent.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("etl-lint lives in the workspace root")
        .to_path_buf()
}

/// Parse the workspace `members` list out of the root Cargo.toml
/// (manual scan: no toml dep needed for a quoted-string list).
fn workspace_members(root: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(root.join("Cargo.toml")).expect("read root Cargo.toml");
    let mut members = Vec::new();
    let mut in_members = false;
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with("members") && t.contains('[') {
            in_members = true;
            continue;
        }
        if in_members {
            if t.starts_with(']') {
                break;
            }
            let name = t.trim_end_matches(',').trim();
            if let Some(name) = name.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                members.push(name.to_string());
            }
        }
    }
    assert!(!members.is_empty(), "parsed zero workspace members");
    members
}

/// One cleaned line: (line number, comment/string-stripped text, raw text).
type CleanedLine = (usize, String, String);

/// Strip comments and strings, blanking removed spans (state persists
/// across lines for multi-line strings / block comments / raw strings).
/// Port of the C9 inventory stripper.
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

/// Count occurrences of `needle` in `line`. Macro needles (`panic!`,
/// `assert!`, ...) need a word boundary on the left (the char before
/// must not be an identifier char — so `debug_assert!` is never
/// double-counted as `assert!`). Method-call needles (`.unwrap()`,
/// `.expect(`) start with `.`, which IS the boundary — the receiver's
/// last char before the dot is always an identifier char, so checking
/// it would reject every real call.
fn count_occurrences(line: &str, needle: &str) -> usize {
    let needs_boundary = !needle.starts_with('.');
    let mut count = 0;
    let mut start = 0;
    while let Some(pos) = line[start..].find(needle) {
        let abs = start + pos;
        let ok = !needs_boundary
            || abs == 0
            || !is_ident_char(line[..abs].chars().last().unwrap());
        if ok {
            count += 1;
        }
        start = abs + needle.len();
    }
    count
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn no_panics_on_the_production_run_path() {
    // Every allowlist entry needs a justification; an unjustified
    // entry is a failure by definition.
    for (file, snippet, why) in ALLOWLIST {
        assert!(!why.trim().is_empty(), "allowlist entry {file}:{snippet} has no justification");
    }

    let root = workspace_root();
    let members = workspace_members(&root);

    let mut files: Vec<PathBuf> = Vec::new();
    for m in &members {
        collect_rs_files(&root.join(m).join("src"), &mut files);
    }
    // Factory assembly units are run-path code (adapted by etl-*
    // stages); their lib.rs build() fns are excluded by design (see
    // the module doc) — only u*.rs is scanned here.
    let assemblies = root.join("assemblies");
    if let Ok(entries) = std::fs::read_dir(&assemblies) {
        for entry in entries.flatten() {
            let src = entry.path().join("src");
            if !src.is_dir() {
                continue;
            }
            if let Ok(units) = std::fs::read_dir(&src) {
                for unit in units.flatten() {
                    let p = unit.path();
                    let name = p.file_name().unwrap_or_default().to_string_lossy();
                    if p.extension().is_some_and(|e| e == "rs")
                        && name.starts_with('u')
                        && name[1..name.len() - 3].chars().all(|c| c.is_ascii_digit())
                    {
                        files.push(p);
                    }
                }
            }
        }
    }
    assert!(!files.is_empty(), "no production Rust sources found to scan");
    // Positive controls: the scan really covers the known run-path files.
    let rels: Vec<String> = files
        .iter()
        .map(|p| p.strip_prefix(&root).unwrap().to_string_lossy().into_owned())
        .collect();
    for probe in ["ingest/src/lib.rs", "assemblies/etl-wire-phase-7/src/u1.rs"] {
        assert!(rels.iter().any(|r| r == probe), "scan missed {probe}");
    }

    let needles = needles();
    let mut hits: Vec<(String, usize, &'static str, String)> = Vec::new();
    let mut stripped_total = 0usize;
    for path in &files {
        let rel = path.strip_prefix(&root).unwrap().to_string_lossy().into_owned();
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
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
            // Blank the pyjson parser's Result-returning `expect`
            // method (merge-embeddings/src/pyjson.rs): it returns
            // Result, it never panics — and its definition.
            let probe = clean
                .replace("self.expect(", "self.EXPECT(")
                .replace("fn expect(", "fn EXPECT(");
            for (needle, kind) in &needles {
                let n = count_occurrences(&probe, needle);
                for _ in 0..n {
                    hits.push((rel.clone(), *lineno, kind, raw.trim().to_string()));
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
            "{} panic site(s) on the production run path (convert to a typed error, or justify an allowlist entry):\n",
            unallowed.len()
        );
        for (file, lineno, kind, line) in &unallowed {
            msg.push_str(&format!("  {file}:{lineno} [{kind}] {line}\n"));
        }
        panic!("{msg}");
    }
}
