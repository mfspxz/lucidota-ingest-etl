//! Static extraction for Repomix packs (WO-046).
//!
//! A Repomix pack is a single text file that statically contains many
//! files: a prose header, then one block per member of the form
//!
//! ```text
//! <file path="relative/path">
//! ...payload bytes...
//! </file>
//! ```
//!
//! This module is the static (no execution, no archive library) member
//! parser for that container format. It implements exactly the byte
//! convention the WO-045 hash proof verified against the real
//! 32,568,767-byte pack (3,834 members, every range reconciled with
//! the independent member index):
//!
//! - a member block opens with the literal `<file path="`;
//! - the path runs to the closing `">`;
//! - the byte after `">` must be `\n` — the payload begins immediately
//!   after that newline;
//! - the payload ends immediately before the first `</file>` at or
//!   after the payload start (strategy A; WO-045's fallback strategy B
//!   — last `</file>` before the next block — was needed zero times on
//!   the real pack, and a payload that itself contains the literal
//!   `</file>` is therefore cut at that literal, which the resulting
//!   payload hash exposes rather than hides).
//!
//! Payloads are sliced, never copied out of the pack by this module:
//! the caller receives byte ranges into the pack bytes and hashes /
//! decodes the slices it needs. Hashes attest the packed
//! representations — `sha256(payload)` is the member's digest, the
//! same value the recovery receipt records.
//!
//! Detection is conservative: a file is a Repomix pack only if its
//! header (first 8 KiB) carries the Repomix banner and the bytes
//! contain at least one member opening tag. A text file that merely
//! quotes a `<file path="` tag in prose is not a pack.

/// Banner fragment printed in every Repomix pack header.
const BANNER: &[u8] = b"by Repomix";
/// Member opening tag prefix.
const OPEN: &[u8] = b"<file path=\"";
/// Member closing tag.
const CLOSE: &[u8] = b"</file>";
/// Detection scans only this many leading bytes for the banner.
const HEADER_WINDOW: usize = 8192;

/// One statically-located member of a Repomix pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberRange {
    /// Member path exactly as packed.
    pub path: String,
    /// 0-based occurrence index among members sharing the same path
    /// (0 for the first; a pack may contain a path more than once).
    pub occurrence: usize,
    /// Byte offset of the first payload byte inside the pack.
    pub payload_start: usize,
    /// Byte offset one past the last payload byte inside the pack.
    pub payload_end: usize,
}

impl MemberRange {
    /// Payload length in bytes.
    pub fn len(&self) -> usize {
        self.payload_end - self.payload_start
    }

    /// True when the payload is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from > haystack.len() || haystack.len() - from < needle.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| from + p)
}

/// True iff `bytes` look like a Repomix pack: banner in the header
/// window and at least one member opening tag anywhere.
pub fn is_repomix_pack(bytes: &[u8]) -> bool {
    let head = &bytes[..bytes.len().min(HEADER_WINDOW)];
    find(head, BANNER, 0).is_some() && find(bytes, OPEN, 0).is_some()
}

/// Parse every member range out of a Repomix pack, in pack order.
///
/// Fail-closed: any structural violation (unterminated opening tag,
/// missing newline after `">`, non-UTF-8 path, empty path, missing
/// closing tag) is an `Err` naming the byte offset — a detected pack
/// is never half-expanded silently.
pub fn parse_member_ranges(bytes: &[u8]) -> Result<Vec<MemberRange>, String> {
    let mut out: Vec<MemberRange> = Vec::new();
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut cursor = 0usize;
    while let Some(tag_at) = find(bytes, OPEN, cursor) {
        let path_start = tag_at + OPEN.len();
        // Path runs to the closing `">`.
        let path_end = find(bytes, b"\">", path_start)
            .ok_or_else(|| format!("repomix: unterminated opening tag at byte {tag_at}"))?;
        let path_bytes = &bytes[path_start..path_end];
        let path = std::str::from_utf8(path_bytes)
            .map_err(|_| format!("repomix: non-UTF-8 member path at byte {tag_at}"))?
            .to_string();
        if path.is_empty() {
            return Err(format!("repomix: empty member path at byte {tag_at}"));
        }
        // The byte after `">` must be the payload-leading newline.
        let nl = path_end + 2;
        if bytes.get(nl) != Some(&b'\n') {
            return Err(format!(
                "repomix: expected newline after opening tag at byte {nl}"
            ));
        }
        let payload_start = nl + 1;
        let payload_end = find(bytes, CLOSE, payload_start)
            .ok_or_else(|| format!("repomix: missing closing tag for member at byte {tag_at}"))?;
        let occurrence = {
            let n = seen.entry(path.clone()).or_insert(0);
            let v = *n;
            *n += 1;
            v
        };
        out.push(MemberRange {
            path,
            occurrence,
            payload_start,
            payload_end,
        });
        cursor = payload_end + CLOSE.len();
    }
    Ok(out)
}

/// The payload bytes of one member, sliced from the pack.
pub fn payload<'a>(bytes: &'a [u8], member: &MemberRange) -> &'a [u8] {
    &bytes[member.payload_start..member.payload_end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn sha(b: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(b);
        format!("{:x}", h.finalize())
    }

    fn synthetic_pack() -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(b"This file is a merged representation of the codebase, combined into a single document by Repomix.\n\n");
        p.extend_from_slice(b"<file path=\"a/one.txt\">\nhello one\n</file>\n");
        p.extend_from_slice(b"<file path=\"b/two.rs\">\nfn main() {}\n</file>\n");
        // Duplicate path: second occurrence of a/one.txt.
        p.extend_from_slice(b"<file path=\"a/one.txt\">\nhello again\n</file>\n");
        p
    }

    #[test]
    fn detects_real_banner_and_rejects_prose() {
        assert!(is_repomix_pack(&synthetic_pack()));
        // Prose quoting a tag but with no banner is not a pack.
        assert!(!is_repomix_pack(b"docs mention <file path=\"x\"> inline\n"));
        // Banner but no member tag is not a pack.
        assert!(!is_repomix_pack(b"generated by Repomix, no members\n"));
        assert!(!is_repomix_pack(b""));
    }

    #[test]
    fn parses_ranges_with_receipt_convention() {
        let pack = synthetic_pack();
        let members = parse_member_ranges(&pack).expect("parse");
        assert_eq!(members.len(), 3);
        assert_eq!(members[0].path, "a/one.txt");
        assert_eq!(members[0].occurrence, 0);
        assert_eq!(payload(&pack, &members[0]), b"hello one\n");
        assert_eq!(members[1].path, "b/two.rs");
        assert_eq!(payload(&pack, &members[1]), b"fn main() {}\n");
        // Duplicate path gets the next occurrence index and its own range.
        assert_eq!(members[2].path, "a/one.txt");
        assert_eq!(members[2].occurrence, 1);
        assert_eq!(payload(&pack, &members[2]), b"hello again\n");
        // Digest of the slice is the member digest (receipt convention).
        assert_eq!(sha(payload(&pack, &members[0])), sha(b"hello one\n"));
    }

    #[test]
    fn payload_boundaries_are_exact() {
        // Payload keeps its own trailing newline; no separator is added
        // or removed (the convention WO-045 hashed against).
        let mut pack = Vec::new();
        pack.extend_from_slice(b"header by Repomix\n");
        pack.extend_from_slice(b"<file path=\"x\">\nABC</file>\n");
        let members = parse_member_ranges(&pack).expect("parse");
        assert_eq!(members.len(), 1);
        assert_eq!(payload(&pack, &members[0]), b"ABC");
        assert_eq!(members[0].len(), 3);
    }

    #[test]
    fn malformed_packs_fail_closed() {
        // Missing newline after the opening tag.
        let mut bad = Vec::new();
        bad.extend_from_slice(b"header by Repomix\n<file path=\"x\">ABC</file>\n");
        assert!(parse_member_ranges(&bad).is_err());
        // Missing closing tag.
        let mut bad2 = Vec::new();
        bad2.extend_from_slice(b"header by Repomix\n<file path=\"x\">\nABC\n");
        assert!(parse_member_ranges(&bad2).is_err());
        // Unterminated opening tag.
        let mut bad3 = Vec::new();
        bad3.extend_from_slice(b"header by Repomix\n<file path=\"x\n");
        assert!(parse_member_ranges(&bad3).is_err());
    }

    #[test]
    fn empty_payload_is_a_member() {
        let mut pack = Vec::new();
        pack.extend_from_slice(b"header by Repomix\n<file path=\"empty\">\n</file>\n");
        let members = parse_member_ranges(&pack).expect("parse");
        assert_eq!(members.len(), 1);
        assert!(members[0].is_empty());
    }
}
