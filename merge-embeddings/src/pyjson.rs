//! Order-preserving JSON values with Python-exact (`json` module)
//! serialization semantics.
//!
//! Why this exists instead of `serde_json::Value`: the Python
//! `merge_embeddings.py` canonicalizes payloads with
//! `json.dumps(payload, separators=(",", ":"), ensure_ascii=False)`.
//! Python dicts preserve insertion order, so the canonical form keeps
//! the input file's key order and appends the four embedding fields at
//! the end. `serde_json::Value` (without `preserve_order`) sorts keys
//! in a BTreeMap, which would reorder keys and break the hash chain
//! byte-compatibly. Enabling `preserve_order` workspace-wide is NOT an
//! option: `ingest-etl/src/stage.rs` relies on BTreeMap ordering for
//! content addressing, and `nv-embed`'s output bytes depend on sorted
//! keys. So this crate carries its own small JSON layer.
//!
//! Semantics matched to CPython 3.12 `json` (verified against the
//! interpreter during the differential test):
//! - Object key order = first-insertion order; duplicate keys replace
//!   the value in place (Python dict semantics).
//! - Floats render via `repr(float)`: shortest round-trip digits,
//!   scientific notation iff the decimal exponent is < -4 or >= 16,
//!   exponent always signed with >= 2 digits (`1e-05`, `1e+16`),
//!   `0.0`/`-0.0` keep `.0`, `NaN`/`Infinity`/`-Infinity` literals.
//! - Strings: `ensure_ascii=False` escapes only `"` `\` and control
//!   chars < 0x20; `ensure_ascii=True` also escapes everything >= 0x7f
//!   as `\uXXXX` (lowercase hex, surrogate pairs for astral chars).
//! - Integers are exact: i64/u64, plus arbitrary-size ints kept as raw
//!   digits (Python ints are unbounded). `-0` normalizes to `0`.
//! - `NaN`/`Infinity`/`-Infinity` bare literals parse (Python accepts
//!   them); they re-emit as themselves.
//!
//! Known deltas vs Python (all outside the pipeline's input domain):
//! - Lone surrogates (`"\ud800"` without a pair) are REJECTED here;
//!   Python accepts them. The Rust pipeline writes its JSON via
//!   serde_json, which also rejects lone surrogates, so no real input
//!   contains them.
//! - Nesting deeper than 500 levels is rejected (Python raises
//!   RecursionError at a similar depth; the exact limit differs).

/// A JSON value that preserves object key order.
#[derive(Debug, Clone, PartialEq)]
pub enum JVal {
    Null,
    Bool(bool),
    /// Fits in i64 (includes `-0`, normalized to 0 like Python).
    Int(i64),
    /// Fits in u64 but not i64.
    UInt(u64),
    /// Integer too large for u64: raw decimal digits, re-emitted
    /// verbatim (Python would print the same digits).
    BigInt(String),
    /// Includes NaN / +/-Infinity (Python `json` accepts those).
    Float(f64),
    Str(String),
    Array(Vec<JVal>),
    /// Insertion-ordered pairs; duplicate keys replace in place.
    Object(Vec<(String, JVal)>),
}

impl JVal {
    /// Look up a key on an object; `None` for non-objects and misses.
    pub fn get(&self, key: &str) -> Option<&JVal> {
        match self {
            JVal::Object(kvs) => kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Look up a key mutably on an object.
    pub fn get_mut(&mut self, key: &str) -> Option<&mut JVal> {
        match self {
            JVal::Object(kvs) => kvs.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Set a key on an object: replace in place if present (Python dict
    /// keeps the original position), else append at the end.
    /// Returns `Err` if `self` is not an object (C9: the old code
    /// panicked; callers check first, so this is unreachable in
    /// practice — but a violated invariant is a typed error, never a
    /// panic).
    pub fn set(&mut self, key: &str, val: JVal) -> Result<(), String> {
        match self {
            JVal::Object(kvs) => {
                if let Some(slot) = kvs.iter_mut().find(|(k, _)| k == key) {
                    slot.1 = val;
                } else {
                    kvs.push((key.to_string(), val));
                }
                Ok(())
            }
            _ => Err("JVal::set on non-object".to_string()),
        }
    }

    pub fn is_object(&self) -> bool {
        matches!(self, JVal::Object(_))
    }

    /// Python `len()`: array items, object keys, string code points.
    /// `None` for values Python would raise TypeError on.
    pub fn py_len(&self) -> Option<usize> {
        match self {
            JVal::Array(items) => Some(items.len()),
            JVal::Object(kvs) => Some(kvs.len()),
            JVal::Str(s) => Some(s.chars().count()),
            _ => None,
        }
    }

    /// Python `str()`: ints as digits, floats as `repr`, strings raw,
    /// `True`/`False`/`None`. `None` for arrays/objects (Python would
    /// `repr` them; no producer emits a non-scalar `seq`).
    pub fn py_str(&self) -> Option<String> {
        match self {
            JVal::Int(i) => Some(i.to_string()),
            JVal::UInt(u) => Some(u.to_string()),
            JVal::BigInt(raw) => Some(raw.clone()),
            JVal::Float(f) => Some(py_float(*f)),
            JVal::Str(s) => Some(s.clone()),
            JVal::Bool(true) => Some("True".to_string()),
            JVal::Bool(false) => Some("False".to_string()),
            JVal::Null => Some("None".to_string()),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Python float repr
// ---------------------------------------------------------------------------

/// Format an f64 exactly like CPython `repr(float)` / `json.dumps`.
/// Rust's `Display` for f64 already yields the shortest round-trip
/// digits and never uses scientific notation; this re-applies Python's
/// notation rule (scientific iff decimal exponent < -4 or >= 16) and
/// Python's exponent spelling (always signed, >= 2 digits).
pub fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }
    if f == 0.0 {
        return if f.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    let neg = f.is_sign_negative();
    // Shortest digits, plain decimal form, e.g. "0.00001", "123.45",
    // "10000000000000000". Never scientific, never trailing ".0".
    let plain = format!("{}", f.abs());
    let (int_part, frac_part) = match plain.split_once('.') {
        Some((i, fr)) => (i, fr),
        None => (plain.as_str(), ""),
    };
    // digits = all significant digits, no decimal point; exp10 such that
    // value = d.ddd * 10^exp10.
    let (digits, exp10): (String, i32) = if int_part != "0" {
        let digits = format!("{int_part}{frac_part}");
        let exp10 = int_part.len() as i32 - 1;
        (digits, exp10)
    } else {
        // 0.000ddd — count leading zeros in the fraction.
        let zeros = frac_part.bytes().take_while(|&b| b == b'0').count();
        let digits = frac_part[zeros..].to_string();
        let exp10 = -(zeros as i32) - 1;
        (digits, exp10)
    };
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..=15).contains(&exp10) {
        // Decimal form.
        if exp10 >= 0 {
            let cut = (exp10 + 1) as usize;
            if digits.len() > cut {
                out.push_str(&digits[..cut]);
                out.push('.');
                out.push_str(&digits[cut..]);
            } else {
                out.push_str(&digits);
                for _ in 0..(cut - digits.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp10 - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        // Scientific form: first digit, optional ".rest" with trailing
        // zeros stripped (Python: 1e+16, never 1.0e+16).
        let trimmed = digits.trim_end_matches('0');
        let mantissa_digits = if trimmed.is_empty() { "0" } else { trimmed };
        out.push_str(&mantissa_digits[..1]);
        if mantissa_digits.len() > 1 {
            out.push('.');
            out.push_str(&mantissa_digits[1..]);
        }
        out.push_str(&format!("e{exp10:+03}"));
    }
    out
}

// ---------------------------------------------------------------------------
// String escaping
// ---------------------------------------------------------------------------

/// Escape a string the way CPython `json` does. `ascii` selects
/// `ensure_ascii=True` (escape everything >= 0x7f as `\uXXXX`) vs
/// `ensure_ascii=False` (only `"`, `\`, and control chars < 0x20).
fn escape_str(s: &str, ascii: bool, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c if ascii && (c as u32) >= 0x7f => {
                let n = c as u32;
                if n > 0xFFFF {
                    let v = n - 0x10000;
                    let hi = 0xD800 + (v >> 10);
                    let lo = 0xDC00 + (v & 0x3FF);
                    out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
                } else {
                    out.push_str(&format!("\\u{n:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------

fn write_scalar(v: &JVal, ascii: bool, out: &mut String) {
    match v {
        JVal::Null => out.push_str("null"),
        JVal::Bool(true) => out.push_str("true"),
        JVal::Bool(false) => out.push_str("false"),
        JVal::Int(i) => out.push_str(&i.to_string()),
        JVal::UInt(u) => out.push_str(&u.to_string()),
        JVal::BigInt(raw) => out.push_str(raw),
        JVal::Float(f) => out.push_str(&py_float(*f)),
        JVal::Str(s) => escape_str(s, ascii, out),
        // Containers are delegated to the canonical writer (C9): both
        // callers dispatch on scalars only, so this arm is unreachable
        // in practice — but a container here serializes correctly
        // instead of panicking.
        _ => write_canonical(v, out),
    }
}

fn write_canonical(v: &JVal, out: &mut String) {
    match v {
        JVal::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        JVal::Object(kvs) => {
            out.push('{');
            for (i, (k, val)) in kvs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                escape_str(k, false, out);
                out.push(':');
                write_canonical(val, out);
            }
            out.push('}');
        }
        _ => write_scalar(v, false, out),
    }
}

/// `json.dumps(v, separators=(",", ":"), ensure_ascii=False)`.
pub fn to_canonical(v: &JVal) -> String {
    let mut out = String::new();
    write_canonical(v, &mut out);
    out
}

fn write_pretty(v: &JVal, indent: usize, out: &mut String) {
    match v {
        JVal::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                out.push_str(&"  ".repeat(indent + 1));
                write_pretty(item, indent + 1, out);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&"  ".repeat(indent));
            out.push(']');
        }
        JVal::Object(kvs) => {
            if kvs.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, val)) in kvs.iter().enumerate() {
                out.push_str(&"  ".repeat(indent + 1));
                escape_str(k, true, out);
                out.push_str(": ");
                write_pretty(val, indent + 1, out);
                if i + 1 < kvs.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str(&"  ".repeat(indent));
            out.push('}');
        }
        _ => write_scalar(v, true, out),
    }
}

/// `json.dumps(v, indent=2)` — `ensure_ascii=True` (the default), no
/// trailing newline (matching `json.dump`, which adds none).
pub fn to_pretty2(v: &JVal) -> String {
    let mut out = String::new();
    write_pretty(v, 0, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

/// Max nesting depth. Python raises RecursionError at a similar depth;
/// this bound exists to keep a hostile input from overflowing the stack.
const MAX_DEPTH: usize = 500;

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
    depth: usize,
}

fn is_ws(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r')
}

impl<'a> Parser<'a> {
    fn new(b: &'a [u8]) -> Self {
        Parser {
            b,
            pos: 0,
            depth: 0,
        }
    }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        Err(format!("{msg} at byte {}", self.pos))
    }

    fn ws(&mut self) {
        while self.pos < self.b.len() && is_ws(self.b[self.pos]) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", byte as char))
        }
    }

    fn expect_lit(&mut self, lit: &str) -> Result<(), String> {
        if self.b[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Ok(())
        } else {
            self.err(&format!("expected '{lit}'"))
        }
    }

    fn parse_value(&mut self) -> Result<JVal, String> {
        if self.depth > MAX_DEPTH {
            return self.err("nesting too deep");
        }
        self.ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(JVal::Str(self.parse_string()?)),
            Some(b't') => {
                self.expect_lit("true")?;
                Ok(JVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit("false")?;
                Ok(JVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit("null")?;
                Ok(JVal::Null)
            }
            Some(b'N') => {
                self.expect_lit("NaN")?;
                Ok(JVal::Float(f64::NAN))
            }
            Some(b'I') => {
                self.expect_lit("Infinity")?;
                Ok(JVal::Float(f64::INFINITY))
            }
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
            Some(_) => self.err("unexpected character"),
            None => self.err("unexpected end of input"),
        }
    }

    fn parse_object(&mut self) -> Result<JVal, String> {
        self.depth += 1;
        let result = self.parse_object_inner();
        self.depth -= 1;
        result
    }

    fn parse_object_inner(&mut self) -> Result<JVal, String> {
        self.expect(b'{')?;
        let mut kvs: Vec<(String, JVal)> = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JVal::Object(kvs));
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return self.err("expected object key string");
            }
            let key = self.parse_string()?;
            self.ws();
            self.expect(b':')?;
            let val = self.parse_value()?;
            // Duplicate key: replace in place (Python dict semantics).
            if let Some(slot) = kvs.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = val;
            } else {
                kvs.push((key, val));
            }
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Object(kvs));
                }
                _ => return self.err("expected ',' or '}' in object"),
            }
        }
    }

    fn parse_array(&mut self) -> Result<JVal, String> {
        self.depth += 1;
        let result = self.parse_array_inner();
        self.depth -= 1;
        result
    }

    fn parse_array_inner(&mut self) -> Result<JVal, String> {
        self.expect(b'[')?;
        let mut items: Vec<JVal> = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JVal::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Array(items));
                }
                _ => return self.err("expected ',' or ']' in array"),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        if self.pos + 4 > self.b.len() {
            return self.err("truncated \\u escape");
        }
        let mut n: u32 = 0;
        for i in 0..4 {
            let c = self.b[self.pos + i];
            let d = match c {
                b'0'..=b'9' => (c - b'0') as u32,
                b'a'..=b'f' => (c - b'a' + 10) as u32,
                b'A'..=b'F' => (c - b'A' + 10) as u32,
                _ => return self.err("invalid hex digit in \\u escape"),
            };
            n = n * 16 + d;
        }
        self.pos += 4;
        Ok(n)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        let mut seg_start = self.pos;
        loop {
            let Some(c) = self.peek() else {
                return self.err("unterminated string");
            };
            match c {
                b'"' => {
                    let seg = std::str::from_utf8(&self.b[seg_start..self.pos])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    out.push_str(seg);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let seg = std::str::from_utf8(&self.b[seg_start..self.pos])
                        .map_err(|_| "invalid UTF-8 in string".to_string())?;
                    out.push_str(seg);
                    self.pos += 1; // backslash
                    let esc = self.peek().ok_or("truncated escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let n = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&n) {
                                // High surrogate: a low-surrogate
                                // escape must follow immediately.
                                if self.peek() == Some(b'\\')
                                    && self.b.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let lo = self.parse_hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return self.err(
                                            "high surrogate not followed by low surrogate",
                                        );
                                    }
                                    let cp = 0x10000 + ((n - 0xD800) << 10) + (lo - 0xDC00);
                                    // cp is in 0x10000..=0x10FFFF by the
                                    // surrogate-range checks above, so
                                    // from_u32 cannot fail — but a
                                    // violated invariant is a typed
                                    // error (C9), never a panic.
                                    let Some(c) = char::from_u32(cp) else {
                                        return self.err("computed code point out of range");
                                    };
                                    out.push(c);
                                } else {
                                    return self.err(
                                        "lone surrogate in string escape \
                                         (Python accepts; this port rejects)",
                                    );
                                }
                            } else if (0xDC00..0xE000).contains(&n) {
                                return self.err(
                                    "lone surrogate in string escape \
                                     (Python accepts; this port rejects)",
                                );
                            } else {
                                // n is a \uXXXX value outside the
                                // surrogate range, so from_u32 cannot
                                // fail — but a violated invariant is a
                                // typed error (C9), never a panic.
                                let Some(c) = char::from_u32(n) else {
                                    return self.err("escape code point out of range");
                                };
                                out.push(c);
                            }
                        }
                        _ => return self.err("invalid escape"),
                    }
                    seg_start = self.pos;
                }
                0x00..=0x1F => {
                    return self.err("unescaped control character in string");
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<JVal, String> {
        let start = self.pos;
        // -Infinity (Python literal).
        if self.b[start..].starts_with(b"-Infinity") {
            self.pos += "-Infinity".len();
            return Ok(JVal::Float(f64::NEG_INFINITY));
        }
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return self.err("invalid number"),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.err("digit expected after decimal point");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return self.err("digit expected in exponent");
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        // The scanned bytes are ASCII digits/sign/dot/exponent by
        // construction, so from_utf8 cannot fail — but a violated
        // invariant is a typed error (C9), never a panic.
        let Ok(text) = std::str::from_utf8(&self.b[start..self.pos]) else {
            return self.err("number bytes are not valid UTF-8");
        };
        if is_float {
            // Valid JSON number grammar is a subset of Rust's float
            // grammar; overflow yields inf like Python.
            let f: f64 = text.parse().map_err(|_| "bad float".to_string())?;
            Ok(JVal::Float(f))
        } else {
            if text == "-0" {
                return Ok(JVal::Int(0)); // Python: json.loads("-0") == 0
            }
            if let Ok(i) = text.parse::<i64>() {
                return Ok(JVal::Int(i));
            }
            if let Ok(u) = text.parse::<u64>() {
                return Ok(JVal::UInt(u));
            }
            Ok(JVal::BigInt(text.to_string()))
        }
    }
}

/// Parse one JSON document (leading/trailing whitespace allowed;
/// anything else after the value is an error, like Python).
pub fn parse(bytes: &[u8]) -> Result<JVal, String> {
    let mut p = Parser::new(bytes);
    let v = p.parse_value()?;
    p.ws();
    if p.pos != p.b.len() {
        return Err(format!("extra data at byte {}", p.pos));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canon(s: &str) -> String {
        to_canonical(&parse(s.as_bytes()).unwrap())
    }

    #[test]
    fn float_repr_matches_python() {
        // Expected values verified against CPython 3.12 json.dumps.
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-1.0, "-1.0"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            (0.30000000000000004, "0.30000000000000004"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456789.123456789, "123456789.12345679"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (3.2e-7, "3.2e-07"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (2.5e-10, "2.5e-10"),
            (100.0, "100.0"),
            (1e100, "1e+100"),
            (123.456e7, "1234560000.0"),
            (0.5, "0.5"),
            (1e-4, "0.0001"),
            (9.999999999999999e15, "1e+16"),
            (1.0000000000000002, "1.0000000000000002"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
        ];
        for (f, want) in cases {
            assert_eq!(py_float(*f), *want, "py_float({f:?})");
        }
    }

    #[test]
    fn float_parse_reserializes_like_python() {
        // serde_json-style spellings re-emit as Python would.
        assert_eq!(canon("1e-5"), "1e-05");
        assert_eq!(canon("1.0"), "1.0");
        assert_eq!(canon("0.0"), "0.0");
        assert_eq!(canon("-0.0"), "-0.0");
        assert_eq!(canon("1E+16"), "1e+16");
        assert_eq!(canon("1e999"), "Infinity");
        assert_eq!(canon("-1e999"), "-Infinity");
        assert_eq!(canon("1e-999"), "0.0");
        assert_eq!(canon("NaN"), "NaN");
        assert_eq!(canon("Infinity"), "Infinity");
        assert_eq!(canon("-Infinity"), "-Infinity");
    }

    #[test]
    fn ints_exact() {
        assert_eq!(canon("-0"), "0");
        assert_eq!(canon("0"), "0");
        assert_eq!(canon("9223372036854775807"), "9223372036854775807");
        assert_eq!(canon("18446744073709551615"), "18446744073709551615");
        assert_eq!(canon("1000000000000000000000000000000"), "1000000000000000000000000000000");
        assert_eq!(canon("-1000000000000000000000000000000"), "-1000000000000000000000000000000");
    }

    #[test]
    fn key_order_and_duplicates() {
        // Order preserved; duplicate key replaces in place.
        assert_eq!(
            canon(r#"{"b": 1, "a": 2, "b": 3}"#),
            r#"{"b":3,"a":2}"#
        );
        assert_eq!(canon(r#"{"z": 1, "a": 2}"#), r#"{"z":1,"a":2}"#);
    }

    #[test]
    fn string_escapes_roundtrip() {
        let v = parse(r#""caf\u00e9 😀 \"q\" \\ \n \t \u0001 \u001f""#.as_bytes()).unwrap();
        assert_eq!(to_canonical(&v), "\"café 😀 \\\"q\\\" \\\\ \\n \\t \\u0001 \\u001f\"");
        // DEL passes through raw with ensure_ascii=False.
        assert_eq!(canon("\"\u{7f}\""), "\"\u{7f}\"");
        // ensure_ascii=True escapes DEL and non-ASCII.
        let v = parse("\"café 😀 \u{7f}\"".as_bytes()).unwrap();
        assert_eq!(to_pretty2(&v), "\"caf\\u00e9 \\ud83d\\ude00 \\u007f\"");
        // Surrogate pair decodes to the astral char.
        assert_eq!(canon(r#""\ud83d\ude00""#), "\"😀\"");
    }

    #[test]
    fn lone_surrogate_rejected() {
        assert!(parse(br#""\ud800""#).is_err());
        assert!(parse(br#""\udc00""#).is_err());
        assert!(parse(br#""\ud800\u0041""#).is_err());
    }

    #[test]
    fn strictness_matches_python() {
        // Trailing commas, single quotes, leading zeros, bare words.
        assert!(parse(b"[1,]").is_err());
        assert!(parse(b"{'a': 1}").is_err());
        assert!(parse(b"01").is_err());
        assert!(parse(b"1.").is_err());
        assert!(parse(b".5").is_err());
        assert!(parse(b"+1").is_err());
        assert!(parse(b"tru").is_err());
        assert!(parse(b"nul").is_err());
        assert!(parse(b"{\"a\": 1} extra").is_err());
        assert!(parse(b"").is_err());
        assert!(parse(b"   ").is_err());
        // Unescaped control character in a string.
        assert!(parse(b"\"a\x01b\"").is_err());
        // Trailing garbage after a number is extra data, not a number.
        assert!(parse(b"123abc").is_err());
    }

    #[test]
    fn pretty2_matches_python_indent2() {
        let v = parse(br#"{"b": [1, {"c": []}], "a": {}}"#).unwrap();
        assert_eq!(
            to_pretty2(&v),
            "{\n  \"b\": [\n    1,\n    {\n      \"c\": []\n    }\n  ],\n  \"a\": {}\n}"
        );
        let v = parse("{\"x\": 1.5, \"y\": \"café\"}".as_bytes()).unwrap();
        assert_eq!(to_pretty2(&v), "{\n  \"x\": 1.5,\n  \"y\": \"caf\\u00e9\"\n}");
        // No trailing newline.
        assert!(!to_pretty2(&v).ends_with('\n'));
    }

    #[test]
    fn set_replaces_in_place_or_appends() {
        let mut v = parse(br#"{"a": 1, "b": 2}"#).unwrap();
        v.set("b", JVal::Int(9)).unwrap();
        v.set("c", JVal::Int(3)).unwrap();
        assert_eq!(to_canonical(&v), r#"{"a":1,"b":9,"c":3}"#);
    }

    #[test]
    fn set_on_non_object_is_a_typed_error_not_a_panic() {
        // C9: the old set() panicked on a non-object.
        let mut v = parse(b"[1, 2]").unwrap();
        assert_eq!(v.set("k", JVal::Int(1)).unwrap_err(), "JVal::set on non-object");
        let mut v = parse(b"42").unwrap();
        assert!(v.set("k", JVal::Int(1)).is_err());
    }

    #[test]
    fn py_len_and_py_str() {
        assert_eq!(parse(b"[1,2,3]").unwrap().py_len(), Some(3));
        assert_eq!(parse(br#"{"a": 1}"#).unwrap().py_len(), Some(1));
        assert_eq!(parse("\"héllo\"".as_bytes()).unwrap().py_len(), Some(5));
        assert_eq!(parse(b"42").unwrap().py_len(), None);
        assert_eq!(parse(b"3").unwrap().py_str().as_deref(), Some("3"));
        assert_eq!(parse(b"3.0").unwrap().py_str().as_deref(), Some("3.0"));
        assert_eq!(parse(b"true").unwrap().py_str().as_deref(), Some("True"));
        assert_eq!(parse(b"null").unwrap().py_str().as_deref(), Some("None"));
        assert_eq!(parse(b"\"x\"").unwrap().py_str().as_deref(), Some("x"));
        assert_eq!(parse(b"[1]").unwrap().py_str(), None);
    }
}
