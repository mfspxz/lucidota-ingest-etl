//! Secret redaction for the Lucidota system / Krampus Express.
//!
//! CHIMNEY is the ETL pipeline inside that system; this crate is the
//! scrub layer every receipt, log, and error path funnels through
//! (CHIMNEY 10/10, Wave C item C1 / R6 W3: no secret-scrub code
//! existed anywhere before it).
//!
//! [`scrub`] redacts, deterministically and with zero dependencies
//! (hand-rolled scanners, no regex crate — the scrub layer must never
//! pull a new dependency into every binary):
//!
//! * API-key shapes: `sk-*` (OpenAI/Anthropic/Stripe), `ghp_`/`gho_`/
//!   `github_pat_` (GitHub), `xox[baprs]-` (Slack), `AKIA`/`ASIA`
//!   (AWS), `AIza` (Google), `hf_` (Hugging Face), `nvapi-` (NVIDIA),
//!   `dop_v1_` (DigitalOcean), `glpat-` (GitLab), `SG.` (SendGrid),
//!   `npm_`, `pypi-`, `hsurr:` (authd surrogates), `ya29.` / `1//` /
//!   `GOCSPX-` (Google OAuth), `r8_`, `shpat_`, `sq0atp-`/`sq0csp-`,
//!   `dapi` (Databricks).
//! * `Bearer` / `Basic` tokens (the scheme word is kept, the token is
//!   redacted) and JWTs (`eyJ...` three-segment tokens).
//! * Passwords in URLs (`scheme://user:password@host` — only the
//!   password is redacted; scheme, user, and host survive).
//! * `key=value` / `key: value` secrets (config lines, query strings,
//!   JSON `"password": "..."`): the key name is the signal, so the
//!   value is redacted whatever it looks like. Bare `key` is NOT a
//!   secret name (JSON `{"key": "chunk_id"}` must survive); only
//!   explicit secret names and `*_key` / `*_token` / `*_secret` /
//!   `*_password` suffixes count.
//! * PEM private-key blocks (whole block, headers included).
//! * Generic high-entropy tokens: standalone runs of 32+ mixed-class
//!   characters that look random (digit + case-transition density
//!   gates keep long code identifiers intact).
//!
//! Deliberately NOT redacted (false-positive guards, all pinned by
//! tests): SHA-256/SHA-1/MD5 hex digests and git SHAs (all-hex runs),
//! UUIDs, semver, file paths, URLs without passwords, emails, and
//! long camelCase identifiers. Receipts are hash-chained — redacting
//! a hash would break every chain — so the all-hex exclusion is
//! load-bearing, not cosmetic.
//!
//! Replacement is always the full literal [`REDACTED`]: no prefix or
//! suffix of a secret is ever kept (a kept prefix identifies the
//! account the key belongs to).
//!
//! `scrub` returns `Cow::Borrowed` when the input contains no secret,
//! so the clean path — the overwhelmingly common case — costs one
//! scan and no allocation.

use std::borrow::Cow;

/// The only replacement ever emitted. No prefix/suffix of a secret is kept.
pub const REDACTED: &str = "[REDACTED]";

/// Redact every secret shape in `text`. Deterministic: same input,
/// same output, always. Returns the input borrowed when clean.
pub fn scrub(text: &str) -> Cow<'_, str> {
    let spans = find_spans(text.as_bytes());
    if spans.is_empty() {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut pos = 0usize;
    for (s, e) in spans {
        out.push_str(&text[pos..s]);
        out.push_str(REDACTED);
        pos = e;
    }
    out.push_str(&text[pos..]);
    Cow::Owned(out)
}

/// `true` when `text` contains at least one secret shape.
pub fn contains_secret(text: &str) -> bool {
    !find_spans(text.as_bytes()).is_empty()
}

// ---------------------------------------------------------------------------
// Span finding: each pass appends (start, end) byte spans; spans are
// merged (sorted, overlaps coalesced) before rebuild. All patterns are
// ASCII, so byte indices are always char boundaries.
// ---------------------------------------------------------------------------

fn find_spans(b: &[u8]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    find_pem_blocks(b, &mut spans);
    find_jwts(b, &mut spans);
    find_prefixed_keys(b, &mut spans);
    find_bearer_tokens(b, &mut spans);
    find_url_passwords(b, &mut spans);
    find_key_values(b, &mut spans);
    find_high_entropy(b, &mut spans);
    spans.sort_unstable();
    // Merge overlaps / adjacency (adjacent spans merge into one
    // [REDACTED]; the boundary between two secrets is not information).
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s, e) in spans {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn is_token_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
}

fn is_b64_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-' || c == b'+' || c == b'/'
}

/// Length of the token run starting at `i` (token chars only).
fn token_run_len(b: &[u8], i: usize) -> usize {
    let mut n = 0;
    while i + n < b.len() && is_token_char(b[i + n]) {
        n += 1;
    }
    n
}

/// Length of the base64url run starting at `i` (no `/`, `+` allowed).
fn b64url_run_len(b: &[u8], i: usize) -> usize {
    let mut n = 0;
    while i + n < b.len() && (is_token_char(b[i + n]) || b[i + n] == b'+') {
        n += 1;
    }
    n
}

// --- PEM private-key blocks -----------------------------------------------

fn find_pem_blocks(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    const BEGIN: &[u8] = b"-----BEGIN ";
    const END_MARK: &[u8] = b"-----END ";
    const SUFFIX: &[u8] = b" PRIVATE KEY-----";
    let mut i = 0;
    while i + BEGIN.len() <= b.len() {
        if &b[i..i + BEGIN.len()] != BEGIN {
            i += 1;
            continue;
        }
        // Header must end with " PRIVATE KEY-----" on the same line.
        let line_end = b[i..]
            .iter()
            .position(|&c| c == b'\n')
            .map(|p| i + p)
            .unwrap_or(b.len());
        let header = &b[i..line_end];
        if !header.ends_with(SUFFIX) {
            i = line_end + 1;
            continue;
        }
        // Find the matching END marker; the block runs through its line.
        let mut j = line_end;
        let mut end = None;
        while j + END_MARK.len() <= b.len() {
            if &b[j..j + END_MARK.len()] == END_MARK {
                let eol = b[j..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .map(|p| j + p)
                    .unwrap_or(b.len());
                if b[j..eol].ends_with(SUFFIX) {
                    end = Some(eol);
                    break;
                }
            }
            j += 1;
        }
        match end {
            Some(e) => {
                spans.push((i, e));
                i = e;
            }
            // Unterminated block: redact the header plus following
            // base64-looking lines (the key material), stopping at the
            // first line that is not base64-shaped.
            None => {
                let mut e = line_end;
                loop {
                    let next = e + 1;
                    if next >= b.len() {
                        break;
                    }
                    let le = b[next..]
                        .iter()
                        .position(|&c| c == b'\n')
                        .map(|p| next + p)
                        .unwrap_or(b.len());
                    let line = &b[next..le];
                    if line.len() >= 20
                        && line
                            .iter()
                            .all(|&c| is_b64_char(c) || c == b'=')
                    {
                        e = le;
                    } else {
                        break;
                    }
                }
                spans.push((i, e));
                i = e;
            }
        }
    }
}

// --- JWTs -------------------------------------------------------------------

fn find_jwts(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    let mut i = 0;
    while i + 3 <= b.len() {
        if &b[i..i + 3] != b"eyJ" {
            i += 1;
            continue;
        }
        // Preceded by a token char => mid-token, not a JWT start.
        if i > 0 && is_token_char(b[i - 1]) {
            i += 1;
            continue;
        }
        let s1 = b64url_run_len(b, i);
        let mut j = i + s1;
        if s1 < 8 || j >= b.len() || b[j] != b'.' {
            i += 1;
            continue;
        }
        j += 1;
        let s2 = b64url_run_len(b, j);
        j += s2;
        if s2 < 8 || j >= b.len() || b[j] != b'.' {
            i += 1;
            continue;
        }
        j += 1;
        let s3 = b64url_run_len(b, j);
        if s3 < 8 || s1 + s2 + s3 < 32 {
            i += 1;
            continue;
        }
        spans.push((i, j + s3));
        i = j + s3;
    }
}

// --- Prefixed provider keys -------------------------------------------------

/// (prefix, minimum tail length, tail charset)
/// Charset: `T` = token chars, `U` = uppercase+digits (AWS),
/// `B` = base64url (Google `AIza`).
const PREFIXED: &[(&str, usize, u8)] = &[
    ("sk-", 16, b'T'), // OpenAI / Anthropic / Stripe sk_live_ tail via sk- is separate
    ("sk_live_", 16, b'T'),
    ("sk_test_", 16, b'T'),
    ("rk_live_", 16, b'T'),
    ("rk_test_", 16, b'T'),
    ("ghp_", 16, b'T'),
    ("gho_", 16, b'T'),
    ("ghu_", 16, b'T'),
    ("ghs_", 16, b'T'),
    ("ghr_", 16, b'T'),
    ("github_pat_", 16, b'T'),
    ("xoxb-", 8, b'T'),
    ("xoxp-", 8, b'T'),
    ("xoxa-", 8, b'T'),
    ("xoxr-", 8, b'T'),
    ("xoxs-", 8, b'T'),
    ("AKIA", 16, b'U'), // AWS access key id: exactly 20 chars
    ("ASIA", 16, b'U'), // AWS temporary credentials
    ("AIza", 35, b'B'), // Google API key: exactly 39 chars
    ("hf_", 20, b'T'),
    ("nvapi-", 16, b'T'),
    ("dop_v1_", 32, b'T'),
    ("glpat-", 16, b'T'),
    ("npm_", 20, b'T'),
    ("pypi-", 20, b'T'),
    ("hsurr:", 16, b'T'), // authd surrogate tokens
    ("ya29.", 16, b'T'),  // Google OAuth access token
    ("1//", 16, b'T'),    // Google OAuth refresh token
    ("GOCSPX-", 16, b'T'), // Google OAuth client secret
    ("r8_", 20, b'T'),
    ("shpat_", 16, b'T'),
    ("sq0atp-", 16, b'T'),
    ("sq0csp-", 16, b'T'),
    ("dapi", 16, b'T'), // Databricks (dapi + 32 hex)
    ("EAAC", 20, b'T'), // Facebook long-lived token
];

fn find_prefixed_keys(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    // SendGrid: SG.<22>.<43> — dots break token runs, handled structurally.
    find_sendgrid(b, spans);
    for &(prefix, min_tail, charset) in PREFIXED {
        let p = prefix.as_bytes();
        let mut i = 0;
        while i + p.len() <= b.len() {
            if &b[i..i + p.len()] != p {
                i += 1;
                continue;
            }
            // Must not be mid-token (e.g. "task-..." is not "sk-...").
            if i > 0 && is_token_char(b[i - 1]) {
                i += 1;
                continue;
            }
            let tail_start = i + p.len();
            let tail_len = match charset {
                b'U' => {
                    let mut n = 0;
                    while tail_start + n < b.len()
                        && (b[tail_start + n].is_ascii_uppercase()
                            || b[tail_start + n].is_ascii_digit())
                    {
                        n += 1;
                    }
                    n
                }
                b'B' => b64url_run_len(b, tail_start),
                _ => token_run_len(b, tail_start),
            };
            // AWS keys are exactly 20 chars; Google keys exactly 39.
            // A longer run is not that key shape — take exactly the key
            // length and let the generic pass judge the remainder.
            let take = match prefix {
                "AKIA" | "ASIA" => {
                    if tail_len >= 16 {
                        16
                    } else {
                        0
                    }
                }
                "AIza" => {
                    if tail_len >= 35 {
                        35
                    } else {
                        0
                    }
                }
                _ => {
                    if tail_len >= min_tail {
                        tail_len
                    } else {
                        0
                    }
                }
            };
            if take > 0 {
                spans.push((i, tail_start + take));
                i = tail_start + take;
            } else {
                i += 1;
            }
        }
    }
}

fn find_sendgrid(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    let mut i = 0;
    while i + 3 <= b.len() {
        if &b[i..i + 3] != b"SG." {
            i += 1;
            continue;
        }
        if i > 0 && is_token_char(b[i - 1]) {
            i += 1;
            continue;
        }
        let seg1 = token_run_len(b, i + 3);
        let j = i + 3 + seg1;
        if seg1 < 16 || j >= b.len() || b[j] != b'.' {
            i += 1;
            continue;
        }
        let seg2 = token_run_len(b, j + 1);
        if seg2 < 16 {
            i += 1;
            continue;
        }
        spans.push((i, j + 1 + seg2));
        i = j + 1 + seg2;
    }
}

// --- Bearer / Basic ---------------------------------------------------------

fn find_bearer_tokens(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    for scheme in [&b"Bearer"[..], &b"Basic"[..]] {
        let mut i = 0;
        while i + scheme.len() <= b.len() {
            if !b[i..i + scheme.len()].eq_ignore_ascii_case(scheme) {
                i += 1;
                continue;
            }
            // Scheme must start a word (not "unBearer").
            if i > 0 && (is_token_char(b[i - 1]) || b[i - 1] == b'.') {
                i += 1;
                continue;
            }
            let mut j = i + scheme.len();
            // One or more spaces/tabs, then the token.
            if j >= b.len() || (b[j] != b' ' && b[j] != b'\t') {
                i += 1;
                continue;
            }
            while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                j += 1;
            }
            let tok = b64url_run_len(b, j);
            // Base64 padding and dotted segments (a Bearer JWT's parts)
            // belong to the token.
            let mut end = j + tok;
            let mut total = tok;
            while end < b.len() && b[end] == b'=' {
                end += 1;
                total += 1;
            }
            while end < b.len() && b[end] == b'.' {
                let seg = b64url_run_len(b, end + 1);
                if seg == 0 {
                    break;
                }
                total += 1 + seg;
                end += 1 + seg;
                while end < b.len() && b[end] == b'=' {
                    end += 1;
                    total += 1;
                }
            }
            if total >= 8 {
                spans.push((j, end));
                i = end;
            } else {
                i += 1;
            }
        }
    }
}

// --- URL passwords ----------------------------------------------------------

fn find_url_passwords(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    let mut i = 0;
    while i + 3 <= b.len() {
        if &b[i..i + 3] != b"://" {
            i += 1;
            continue;
        }
        // Authority runs to the next /, ?, #, whitespace, or quote.
        let auth_start = i + 3;
        let mut j = auth_start;
        while j < b.len() {
            let c = b[j];
            if c == b'/' || c == b'?' || c == b'#' || c.is_ascii_whitespace() || c == b'"' || c == b'\'' || c == b'<' || c == b'>' {
                break;
            }
            j += 1;
        }
        // userinfo ends at '@'; the password is after the first ':' in it.
        if let Some(at) = b[auth_start..j].iter().position(|&c| c == b'@') {
            let userinfo = &b[auth_start..auth_start + at];
            if let Some(colon) = userinfo.iter().position(|&c| c == b':') {
                let pw_start = auth_start + colon + 1;
                let pw_end = auth_start + at;
                if pw_end > pw_start {
                    spans.push((pw_start, pw_end));
                }
            }
        }
        i = j.max(i + 1);
    }
}

// --- key=value / key: value -------------------------------------------------

/// Lowercased key is a secret name when it is exactly one of these, or
/// ends with one of the secret suffixes. Bare `key` is deliberately
/// absent: JSON `{"key": "chunk_id"}` must survive.
const SECRET_KEY_EXACT: &[&str] = &[
    "password",
    "passwd",
    "pwd",
    "secret",
    "token",
    "apikey",
    "api_key",
    "api-key",
    "auth",
    "bearer",
    "private_key",
    "private-key",
    "client_secret",
    "client-secret",
    "access_key",
    "access-key",
    "access_token",
    "access-token",
    "refresh_token",
    "refresh-token",
    "encryption_key",
    "signing_key",
    "master_key",
    "db_password",
    "db_pass",
];

const SECRET_KEY_SUFFIX: &[&str] = &[
    "_key", "-key", "_token", "-token", "_secret", "-secret", "_password", "-password",
    "_passwd", "_pwd", "_auth", "_credential", "_credentials", "_apikey", "_api_key",
];

fn is_secret_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    if SECRET_KEY_EXACT.contains(&lower.as_str()) {
        return true;
    }
    SECRET_KEY_SUFFIX
        .iter()
        .any(|suf| lower.ends_with(suf))
}

fn find_key_values(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    let mut i = 0;
    while i < b.len() {
        // Candidate key: [A-Za-z0-9_-]{2,64}, starting at a word boundary.
        if !is_token_char(b[i]) || (i > 0 && is_token_char(b[i - 1])) {
            i += 1;
            continue;
        }
        let key_start = i;
        let mut j = i;
        while j < b.len() && is_token_char(b[j]) && j - key_start < 64 {
            j += 1;
        }
        let key_len = j - key_start;
        if key_len < 2 {
            i = j.max(i + 1);
            continue;
        }
        let key = match std::str::from_utf8(&b[key_start..j]) {
            Ok(k) => k,
            Err(_) => {
                i = j;
                continue;
            }
        };
        if !is_secret_key(key) {
            i = j;
            continue;
        }
        // Optional whitespace, optional closing quote (JSON "key":),
        // then '=' or ':'.
        let mut k = j;
        while k < b.len() && (b[k] == b' ' || b[k] == b'\t') {
            k += 1;
        }
        if k < b.len() && (b[k] == b'"' || b[k] == b'\'') {
            k += 1;
            while k < b.len() && (b[k] == b' ' || b[k] == b'\t') {
                k += 1;
            }
        }
        if k >= b.len() || (b[k] != b'=' && b[k] != b':') {
            i = j;
            continue;
        }
        k += 1;
        while k < b.len() && (b[k] == b' ' || b[k] == b'\t') {
            k += 1;
        }
        if k >= b.len() {
            i = j;
            continue;
        }
        // Value: quoted (span inside the quotes) or bare (to delimiter).
        if b[k] == b'"' || b[k] == b'\'' {
            let q = b[k];
            let v_start = k + 1;
            let mut v_end = v_start;
            while v_end < b.len() && b[v_end] != q && b[v_end] != b'\n' {
                v_end += 1;
            }
            if v_end > v_start {
                spans.push((v_start, v_end));
            }
            i = v_end.max(j + 1);
        } else {
            let v_start = k;
            let mut v_end = v_start;
            while v_end < b.len() {
                let c = b[v_end];
                if c.is_ascii_whitespace()
                    || matches!(c, b',' | b';' | b'&' | b'#' | b'"' | b'\'' | b'<' | b'>' | b')' | b']' | b'}')
                {
                    break;
                }
                v_end += 1;
            }
            if v_end > v_start {
                spans.push((v_start, v_end));
            }
            i = v_end.max(j + 1);
        }
    }
}

// --- Generic high-entropy tokens ----------------------------------------------

/// A standalone run is secret-looking when it is long, mixed-class,
/// random-dense (digits + case transitions), not a hash, and not a
/// UUID. Long code identifiers fail the density gates.
fn is_uuid_shaped(run: &[u8]) -> bool {
    if run.len() != 36 {
        return false;
    }
    for (idx, &c) in run.iter().enumerate() {
        if matches!(idx, 8 | 13 | 18 | 23) {
            if c != b'-' {
                return false;
            }
        } else if !c.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

fn looks_secret_run(run: &[u8]) -> bool {
    if run.len() < 32 {
        return false;
    }
    // Hashes (all-hex) and UUIDs are identifiers, not secrets.
    if run.iter().all(|c| c.is_ascii_hexdigit()) {
        return false;
    }
    if is_uuid_shaped(run) {
        return false;
    }
    let mut lower = false;
    let mut upper = false;
    let mut digit = false;
    let mut symbol = false;
    let mut digits = 0usize;
    let mut transitions = 0usize;
    let mut prev_upper: Option<bool> = None;
    for &c in run {
        if c.is_ascii_lowercase() {
            lower = true;
            if prev_upper == Some(true) {
                transitions += 1;
            }
            prev_upper = Some(false);
        } else if c.is_ascii_uppercase() {
            upper = true;
            if prev_upper == Some(false) {
                transitions += 1;
            }
            prev_upper = Some(true);
        } else if c.is_ascii_digit() {
            digit = true;
            digits += 1;
        } else {
            symbol = true;
        }
    }
    let classes = [lower, upper, digit, symbol]
        .iter()
        .filter(|x| **x)
        .count();
    classes >= 3 && digits >= 3 && transitions >= 4
}

fn find_high_entropy(b: &[u8], spans: &mut Vec<(usize, usize)>) {
    let mut i = 0;
    while i < b.len() {
        // Run charset: token chars + '+' + trailing '=' padding.
        // '/' and '.' are NOT in the set: URL paths and JWT segments
        // must not merge into one run (JWTs have their own rule).
        if !is_token_char(b[i]) && b[i] != b'+' {
            i += 1;
            continue;
        }
        let start = i;
        let mut j = i;
        while j < b.len() && (is_token_char(b[j]) || b[j] == b'+') {
            j += 1;
        }
        // Trailing '=' padding belongs to the run.
        while j < b.len() && b[j] == b'=' && j - start < 512 {
            j += 1;
        }
        let run = &b[start..j];
        // Standalone only: must not be part of a URL / path / query /
        // dotted name. A preceding or following char in this set means
        // the run is a fragment of something larger, not a token.
        let before_ok = start == 0
            || !matches!(
                b[start - 1],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' | b'+' | b'/' | b'.' | b':' | b'?' | b'&' | b'=' | b'#'
            );
        let after_ok = j >= b.len()
            || !matches!(
                b[j],
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' | b'+' | b'/' | b'.' | b':' | b'?' | b'&' | b'=' | b'#'
            );
        if before_ok && after_ok && looks_secret_run(run) {
            spans.push((start, j));
        }
        i = j.max(i + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_scrubbed(input: &str, secret: &str) {
        let out = scrub(input);
        assert!(
            !out.contains(secret),
            "secret {secret:?} survived scrubbing in {out:?}"
        );
        assert!(out.contains(REDACTED), "no redaction happened in {out:?}");
    }

    fn assert_untouched(input: &str) {
        assert_eq!(scrub(input).as_ref(), input, "clean input was altered");
        assert!(!contains_secret(input));
    }

    #[test]
    fn openai_and_anthropic_keys() {
        assert_scrubbed(
            "key is sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890",
            "sk-proj-abcDEF1234567890ABCDEF1234567890abcdef1234567890",
        );
        assert_scrubbed(
            "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "sk-ant-api03-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        );
    }

    #[test]
    fn stripe_and_github_keys() {
        assert_scrubbed("live key sk_live_51H7exampleQWERTY1234567890ab", "sk_live_51H7exampleQWERTY1234567890ab");
        assert_scrubbed("token ghp_abcdefghij1234567890ABCDEFGHIJ1234", "ghp_abcdefghij1234567890ABCDEFGHIJ1234");
        assert_scrubbed(
            "fine-grained github_pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ1234567890abcdEFGH",
            "github_pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ1234567890abcdEFGH",
        );
    }

    #[test]
    fn aws_and_google_keys() {
        assert_scrubbed("aws AKIAIOSFODNN7EXAMPLE leaked", "AKIAIOSFODNN7EXAMPLE");
        assert_scrubbed(
            "gcp AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7",
            "AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q7",
        );
        assert_scrubbed("oauth ya29.AHES6ZRnQWERTY1234567890abcdefghij", "ya29.AHES6ZRnQWERTY1234567890abcdefghij");
    }

    #[test]
    fn hf_nvapi_slack_surrogate() {
        assert_scrubbed("hf_abcdefghij1234567890ABCDEFGHIJ1234", "hf_abcdefghij1234567890ABCDEFGHIJ1234");
        assert_scrubbed("nvapi-abcDEF1234567890abcdef1234567890AB", "nvapi-abcDEF1234567890abcdef1234567890AB");
        assert_scrubbed("xoxb-123456789012-ABCDEFGHIJ1234567890ab", "xoxb-123456789012-ABCDEFGHIJ1234567890ab");
        assert_scrubbed("surrogate hsurr:abcdef1234567890ABCDEF", "hsurr:abcdef1234567890ABCDEF");
    }

    #[test]
    fn bearer_and_basic_keep_scheme() {
        let out = scrub("Authorization: Bearer abcDEF1234567890ABCDEF1234567890");
        assert_eq!(out.as_ref(), "Authorization: Bearer [REDACTED]");
        let out = scrub("basic dXNlcjpwYXNzd29yZA==");
        assert_eq!(out.as_ref(), "basic [REDACTED]");
        assert_scrubbed("Bearer abcDEF1234567890", "abcDEF1234567890");
    }

    #[test]
    fn jwt_redacted_whole() {
        let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
        assert_scrubbed(&format!("token {jwt} here"), jwt);
    }

    #[test]
    fn url_password_redacted_host_kept() {
        let out = scrub("fetch https://alice:s3cret-p4ss@internal.example.com:8443/path?q=1 done");
        assert_eq!(
            out.as_ref(),
            "fetch https://alice:[REDACTED]@internal.example.com:8443/path?q=1 done"
        );
        let out = scrub("postgres://:hunter2@db.internal:5432/app");
        assert_eq!(out.as_ref(), "postgres://:[REDACTED]@db.internal:5432/app");
    }

    #[test]
    fn key_value_assignments() {
        assert_scrubbed("password=hunter2-hunter2", "hunter2-hunter2");
        assert_scrubbed("API_KEY: abcDEF1234567890", "abcDEF1234567890");
        assert_scrubbed("export GEMINI_API_KEY=AIzaSyA1B2C3D4E5F6G7H8I9J0", "AIzaSyA1B2C3D4E5F6G7H8I9J0");
        assert_scrubbed(r#"{"password": "hunter2-value", "user": "bob"}"#, "hunter2-value");
        assert_scrubbed("https://api.example.com/v1?api_key=abcDEF1234567890&limit=10", "abcDEF1234567890");
        assert_scrubbed("client_secret='s3cret-value-here'", "s3cret-value-here");
        // The key name survives; only the value is redacted.
        let out = scrub("password=hunter2");
        assert_eq!(out.as_ref(), "password=[REDACTED]");
    }

    #[test]
    fn pem_block_redacted_whole() {
        let block = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7bq9K8x2vN4mP0sT6uVwXyZ1aBcDeFgHiJkLmNoPqRsTuV\n-----END RSA PRIVATE KEY-----";
        let input = format!("before\n{block}\nafter");
        let out = scrub(&input);
        assert!(!out.contains("MIIEowIBAAKCAQEA7bq9K8x2vN4mP0sT6uVwXyZ1aBcDeFgHiJkLmNoPqRsTuV"));
        assert!(!out.contains("PRIVATE KEY"));
        assert!(out.contains("before") && out.contains("after"));
    }

    #[test]
    fn generic_high_entropy_token() {
        assert_scrubbed(
            "token is aB3xK9mQ2vL7nR4tY8wZ1pD6sF0hJ5cN here",
            "aB3xK9mQ2vL7nR4tY8wZ1pD6sF0hJ5cN",
        );
    }

    #[test]
    fn hashes_uuids_and_paths_survive() {
        // SHA-256 hex (64), SHA-1 (40), git short SHAs, UUIDs: identifiers.
        assert_untouched("chunk 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 done");
        assert_untouched("sha1 da39a3ee5e6b4b0d3255bfef95601890afd80709 ok");
        assert_untouched("id 123e4567-e89b-12d3-a456-426614174000 ok");
        assert_untouched("see https://example.com/docs/guide and /home/hatch/workspace/ingest-etl/src/lib.rs");
        assert_untouched("contact bob@example.com about v1.2.3 release");
        assert_untouched("call ThisIsAVeryLongFunctionNameForTestingPurposes1 now");
        assert_untouched(r#"{"key": "chunk_id", "kind": "chunk", "model": "gemini-embedding-001"}"#);
        assert_untouched("plain prose with no secrets at all, just words and numbers 12345");
        assert_untouched("");
    }

    #[test]
    fn sendgrid_structured() {
        assert_scrubbed(
            "SG.ABCDEFGHIJKLMNOPQRSTUV.abcdefghijklmnopqrstuvwxyz1234567890ABCDEFG",
            "SG.ABCDEFGHIJKLMNOPQRSTUV.abcdefghijklmnopqrstuvwxyz1234567890ABCDEFG",
        );
    }

    #[test]
    fn scrub_is_idempotent_and_borrowed_when_clean() {
        let clean = "nothing secret here";
        assert!(matches!(scrub(clean), Cow::Borrowed(_)));
        let dirty = "sk-abcDEF1234567890abcdef1234567890";
        let once = scrub(dirty).into_owned();
        assert_eq!(scrub(&once).as_ref(), once.as_str());
    }

    #[test]
    fn multiple_secrets_one_line() {
        let out = scrub("a sk-abcDEF1234567890abcdef1234567890 b password=hunter2 c");
        assert_eq!(out.as_ref(), "a [REDACTED] b password=[REDACTED] c");
    }
}
