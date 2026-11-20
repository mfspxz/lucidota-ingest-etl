//! Durable asset state (E10, factory-built, lane-integrated).
//!
//! [`super::AssetState`] is the in-memory watermark; this module is
//! its durable half: the last-materialized content hash per asset,
//! sealed into a dedicated SQLite file (`asset-state.sqlite` —
//! never the pipeline working DB, never the canonical DB).
//!
//! Seal-after-success (D4 rule): a hash is recorded ONLY after its
//! materialization succeeds. [`record_decisions`] records
//! `Materialize` decisions only, in one transaction, atomically —
//! one bad decision records nothing.
//!
//! Provenance: factory job `chimney-e10-assets` (3 units, direct
//! cargo test 22/0 green in the assembly). The three units shipped
//! divergent copies of the shared types (u2's `is_valid_hash`
//! rejected digit-containing hashes — broken for real sha256;
//! u3's name rule rejected uppercase, contradicting
//! `etl_sources::is_valid_name`); integration reconciled them to
//! ONE canonical set below (u1's definitions, which match the
//! work-order spec and the etl-sources name shape). The organelle
//! membrane (`Organelle` impls, `*Data` structs, `execute`) is
//! factory scaffolding, not landed: `etl-assets` has no
//! organelle-core dependency, and the P6 precedent lands pure logic.
//! Tests below are the units' tests, minus the membrane_smoke tests
//! and adapted to the canonical error variants.

use rusqlite::{Connection, TransactionBehavior};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------
// Error (B3: every variant carries a suggestion + a Fix line)
// ---------------------------------------------------------------------------

/// A typed asset-state-store failure. Every variant's Display
/// carries a `Fix:` line, and [`AssetStoreError::suggestion`]
/// returns the same fix text.
#[derive(Debug, thiserror::Error)]
pub enum AssetStoreError {
    #[error("sqlite: {0} Fix: check the state DB path is writable and re-run")]
    Sqlite(#[from] rusqlite::Error),
    #[error("invalid asset name \"{0}\" Fix: use a source-shaped name ([A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars)")]
    BadName(String),
    #[error("invalid content hash \"{0}\" Fix: pass a 64-char lowercase hex sha256")]
    BadHash(String),
    #[error("journal_mode WAL refused (got '{0}') Fix: open the state DB through open_connection on a file path, not :memory:")]
    NotWal(String),
    #[error("asset state invariant violated: {0} Fix: inspect the state DB rows named in the message, fix or remove the bad row, then re-run")]
    Invariant(String),
}

impl AssetStoreError {
    /// Concrete next action for the user (B3). Every variant carries
    /// one; the text matches the `Fix:` line in its Display.
    pub fn suggestion(&self) -> Option<&'static str> {
        Some(match self {
            AssetStoreError::Sqlite(_) => "check the state DB path is writable and re-run",
            AssetStoreError::BadName(_) => {
                "use a source-shaped name ([A-Za-z0-9][A-Za-z0-9_-]*, max 64 chars)"
            }
            AssetStoreError::BadHash(_) => "pass a 64-char lowercase hex sha256",
            AssetStoreError::NotWal(_) => {
                "open the state DB through open_connection on a file path, not :memory:"
            }
            AssetStoreError::Invariant(_) => {
                "inspect the state DB rows named in the message, fix or remove the bad row, then re-run"
            }
        })
    }
}

// ---------------------------------------------------------------------------
// Validation (the programme's one name shape, one hash scheme)
// ---------------------------------------------------------------------------

/// Source-shaped asset name: `[A-Za-z0-9][A-Za-z0-9_-]*`, max 64
/// chars — the same shape as `etl_sources::is_valid_name`.
pub fn is_valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// D4 content hash: sha256 hex lowercase, exactly 64 chars.
pub fn is_valid_hash(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub const DDL: &str = "CREATE TABLE IF NOT EXISTS asset_state (asset TEXT NOT NULL PRIMARY KEY, content_sha256 TEXT NOT NULL, updated_at TEXT NOT NULL);";

pub const BUSY_TIMEOUT_MS: i64 = 30_000;

// ---------------------------------------------------------------------------
// Time (pinned std-only helpers — no chrono in this crate's dep set)
// ---------------------------------------------------------------------------

pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn iso_from_unix(secs: i64) -> String {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        y,
        m,
        d,
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

pub fn now_iso() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    iso_from_unix(secs)
}

// ---------------------------------------------------------------------------
// Store core (factory u1)
// ---------------------------------------------------------------------------

/// Open (creating) the dedicated asset-state file, verify its
/// journal mode is WAL, fail fast otherwise. The mode is checked,
/// never assumed; there is NO delete-mode fallback.
pub fn open_connection(path: &str) -> Result<Connection, AssetStoreError> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_millis(BUSY_TIMEOUT_MS as u64))?;
    conn.execute_batch(DDL)?;
    let mode: String = conn.query_row("PRAGMA journal_mode=WAL", [], |r| r.get(0))?;
    if mode != "wal" {
        return Err(AssetStoreError::NotWal(mode));
    }
    Ok(conn)
}

/// Load every stored hash, sorted by asset. A bad stored hash or
/// name is an [`AssetStoreError::Invariant`] naming the asset —
/// never returned silently.
pub fn load_all(conn: &Connection) -> Result<BTreeMap<String, String>, AssetStoreError> {
    let mut stmt = conn.prepare("SELECT asset, content_sha256 FROM asset_state ORDER BY asset")?;
    let rows = stmt.query_map([], |r| {
        let asset: String = r.get(0)?;
        let hash: String = r.get(1)?;
        Ok((asset, hash))
    })?;
    let mut out = BTreeMap::new();
    for row in rows {
        let (asset, hash) = row?;
        if !is_valid_name(&asset) {
            return Err(AssetStoreError::Invariant(format!(
                "asset name \"{asset}\" is not source-shaped"
            )));
        }
        if !is_valid_hash(&hash) {
            return Err(AssetStoreError::Invariant(format!(
                "asset \"{asset}\" has invalid content_sha256 \"{hash}\""
            )));
        }
        out.insert(asset, hash);
    }
    Ok(out)
}

/// The stored hash for one asset, if it ever materialized.
/// `QueryReturnedNoRows` means absent; every other error propagates.
pub fn get(conn: &Connection, asset: &str) -> Result<Option<String>, AssetStoreError> {
    if !is_valid_name(asset) {
        return Err(AssetStoreError::BadName(asset.to_string()));
    }
    let mut stmt = conn.prepare("SELECT content_sha256 FROM asset_state WHERE asset = ?1")?;
    let mut rows = stmt.query(rusqlite::params![asset])?;
    match rows.next()? {
        Some(row) => {
            let hash: String = row.get(0)?;
            if !is_valid_hash(&hash) {
                return Err(AssetStoreError::Invariant(format!(
                    "asset \"{asset}\" has invalid content_sha256 \"{hash}\""
                )));
            }
            Ok(Some(hash))
        }
        None => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Seal path (factory u2)
// ---------------------------------------------------------------------------

/// One plan decision, as sealed: `action` is exactly
/// `"materialize"` or `"skip"`; `current_hash` is the hash the
/// decision was made on (only meaningful for `materialize`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanDecision {
    pub asset: String,
    pub action: String,
    pub current_hash: String,
}

/// Create the `asset_state` table if it is missing (idempotent).
pub fn ensure_schema(conn: &Connection) -> Result<(), AssetStoreError> {
    conn.execute_batch(DDL).map_err(AssetStoreError::from)
}

/// Record one successful materialization. Validates name and hash
/// BEFORE touching the DB. Call only after the materialization
/// succeeds (seal-after-success).
pub fn record(conn: &Connection, asset: &str, content_hash: &str) -> Result<(), AssetStoreError> {
    if !is_valid_name(asset) {
        return Err(AssetStoreError::BadName(asset.to_string()));
    }
    if !is_valid_hash(content_hash) {
        return Err(AssetStoreError::BadHash(content_hash.to_string()));
    }
    ensure_schema(conn)?;
    let updated_at = now_iso();
    conn.execute(
        "INSERT OR REPLACE INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
        rusqlite::params![asset, content_hash, updated_at],
    )?;
    Ok(())
}

/// Record a plan's materializations: `Materialize` decisions only,
/// in ONE transaction. Validates EVERY decision first, so one bad
/// decision records NOTHING (atomic). Returns the count recorded.
pub fn record_decisions(
    conn: &mut Connection,
    decisions: &[PlanDecision],
) -> Result<usize, AssetStoreError> {
    for d in decisions {
        if !is_valid_name(&d.asset) {
            return Err(AssetStoreError::BadName(d.asset.clone()));
        }
        match d.action.as_str() {
            "materialize" => {
                if !is_valid_hash(&d.current_hash) {
                    return Err(AssetStoreError::BadHash(d.current_hash.clone()));
                }
            }
            "skip" => {}
            _ => {
                return Err(AssetStoreError::Invariant(format!(
                    "invalid action '{}' for asset '{}'",
                    d.action, d.asset
                )));
            }
        }
    }

    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let mut count = 0;
    let updated_at = now_iso();
    for d in decisions {
        if d.action == "materialize" {
            tx.execute(
                "INSERT OR REPLACE INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
                rusqlite::params![d.asset, d.current_hash, updated_at],
            )?;
            count += 1;
        }
    }
    tx.commit()?;
    Ok(count)
}

/// Forget one asset's stored hash. Returns true iff a row was deleted.
pub fn remove(conn: &Connection, asset: &str) -> Result<bool, AssetStoreError> {
    if !is_valid_name(asset) {
        return Err(AssetStoreError::BadName(asset.to_string()));
    }
    let changed = conn.execute(
        "DELETE FROM asset_state WHERE asset = ?1",
        rusqlite::params![asset],
    )?;
    Ok(changed == 1)
}

// ---------------------------------------------------------------------------
// Diff + JSON bridge (factory u3)
// ---------------------------------------------------------------------------

/// Stored-vs-observed freshness classification. All four lists are
/// sorted ascending.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateDiff {
    pub changed: Vec<String>,
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: Vec<String>,
}

/// Serialize a state map deterministically (keys sorted —
///
/// `BTreeMap` serializes in key order). Validates every entry first.
pub fn state_to_json(state: &BTreeMap<String, String>) -> Result<String, AssetStoreError> {
    for (name, hash) in state.iter() {
        if !is_valid_name(name) {
            return Err(AssetStoreError::BadName(name.clone()));
        }
        if !is_valid_hash(hash) {
            return Err(AssetStoreError::BadHash(hash.clone()));
        }
    }
    serde_json::to_string(state).map_err(|e| AssetStoreError::Invariant(e.to_string()))
}

/// Parse a state map, validating every entry. Invalid JSON is an
/// [`AssetStoreError::Invariant`] (input truncated to 200 chars).
pub fn state_from_json(text: &str) -> Result<BTreeMap<String, String>, AssetStoreError> {
    let map: BTreeMap<String, String> = serde_json::from_str(text).map_err(|_| {
        let truncated: String = text.chars().take(200).collect();
        AssetStoreError::Invariant(format!("state JSON does not parse: {truncated}"))
    })?;
    for (name, hash) in map.iter() {
        if !is_valid_name(name) {
            return Err(AssetStoreError::BadName(name.clone()));
        }
        if !is_valid_hash(hash) {
            return Err(AssetStoreError::BadHash(hash.clone()));
        }
    }
    Ok(map)
}

/// Classify stored vs observed hashes: `changed` (present in both,
/// hash differs), `added` (observed only), `removed` (stored only),
/// `unchanged` (present in both, same hash).
pub fn diff(
    stored: &BTreeMap<String, String>,
    observed: &BTreeMap<String, String>,
) -> StateDiff {
    let mut changed = Vec::new();
    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut unchanged = Vec::new();

    for (name, stored_hash) in stored.iter() {
        match observed.get(name) {
            Some(observed_hash) => {
                if observed_hash == stored_hash {
                    unchanged.push(name.clone());
                } else {
                    changed.push(name.clone());
                }
            }
            None => removed.push(name.clone()),
        }
    }
    for name in observed.keys() {
        if !stored.contains_key(name) {
            added.push(name.clone());
        }
    }

    StateDiff {
        changed,
        added,
        removed,
        unchanged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db_path(tag: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("asset_state_store_{tag}_{pid}_{nanos}.db"));
        p
    }

    fn cleanup(path: &std::path::Path) {
        let _ = std::fs::remove_file(path);
        let mut wal = path.as_os_str().to_owned();
        wal.push("-wal");
        let _ = std::fs::remove_file(std::path::PathBuf::from(wal));
        let mut shm = path.as_os_str().to_owned();
        shm.push("-shm");
        let _ = std::fs::remove_file(std::path::PathBuf::from(shm));
    }

    fn good_hash(seed: u8) -> String {
        let mut s = String::with_capacity(64);
        for i in 0..64 {
            let v = (seed as u32 + i as u32) % 16;
            s.push(std::char::from_digit(v, 16).unwrap());
        }
        s
    }

    fn mem() -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();
        conn
    }

    fn h() -> String {
        "a".repeat(64)
    }

    fn h_char(c: char) -> String {
        std::iter::repeat(c).take(64).collect()
    }

    // --- u1: store core ---

    #[test]
    fn ddl_creates_asset_state_table() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();
        let mut stmt = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='asset_state'")
            .unwrap();
        let names: Vec<String> = stmt
            .query_map([], |r| r.get::<_, String>(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(names, vec!["asset_state".to_string()]);
        let mut info = conn.prepare("PRAGMA table_info(asset_state)").unwrap();
        let cols: Vec<String> = info
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(cols, vec!["asset", "content_sha256", "updated_at"]);
    }

    #[test]
    fn open_connection_verifies_wal() {
        let path = temp_db_path("wal");
        let path_str = path.to_str().unwrap().to_string();
        let result = open_connection(&path_str);
        assert!(result.is_ok(), "open_connection failed: {:?}", result.err());
        let conn = result.unwrap();
        let mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='asset_state'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
        drop(conn);
        cleanup(&path);
    }

    #[test]
    fn open_connection_refuses_non_wal() {
        let result = open_connection(":memory:");
        match result {
            Err(AssetStoreError::NotWal(mode)) => {
                assert_ne!(mode, "wal");
            }
            other => panic!("expected NotWal, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn load_all_returns_sorted_validated_map() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();
        let h1 = good_hash(1);
        let h2 = good_hash(2);
        let h3 = good_hash(3);
        conn.execute(
            "INSERT INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
            rusqlite::params!["zeta", h1, "2024-01-01"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
            rusqlite::params!["alpha", h2, "2024-01-01"],
        )
        .unwrap();
        conn.execute(
            "INSERT INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
            rusqlite::params!["mike", h3, "2024-01-01"],
        )
        .unwrap();
        let map = load_all(&conn).unwrap();
        let keys: Vec<&String> = map.keys().collect();
        assert_eq!(keys, vec!["alpha", "mike", "zeta"]);
        assert_eq!(map.get("alpha"), Some(&h2));
        assert_eq!(map.get("mike"), Some(&h3));
        assert_eq!(map.get("zeta"), Some(&h1));

        conn.execute(
            "INSERT INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
            rusqlite::params!["badrow", "not-a-hash", "2024-01-01"],
        )
        .unwrap();
        match load_all(&conn) {
            Err(AssetStoreError::Invariant(msg)) => {
                assert!(msg.contains("badrow"), "message was: {msg}");
            }
            other => panic!("expected Invariant, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn get_present_absent_and_invalid() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(DDL).unwrap();
        let h = good_hash(7);
        conn.execute(
            "INSERT INTO asset_state (asset, content_sha256, updated_at) VALUES (?1, ?2, ?3)",
            rusqlite::params!["corpus-md", h, "2024-01-01"],
        )
        .unwrap();
        assert_eq!(get(&conn, "corpus-md").unwrap(), Some(h));
        assert_eq!(get(&conn, "missing").unwrap(), None);
        match get(&conn, "has space") {
            Err(AssetStoreError::BadName(n)) => assert_eq!(n, "has space"),
            other => panic!("expected BadName, got {:?}", other.map(|_| ())),
        }
    }

    #[test]
    fn name_and_hash_validation() {
        for ok in ["a", "corpus-md", "x9_y-z", "UPPER"] {
            assert!(is_valid_name(ok), "expected valid: {ok}");
        }
        let long_name = "a".repeat(65);
        for bad in ["", "has space", "a/b", long_name.as_str(), "-lead"] {
            assert!(!is_valid_name(bad), "expected invalid: {bad}");
        }
        let hex64 = "0123456789abcdef".repeat(4);
        assert!(is_valid_hash(&hex64));
        assert!(!is_valid_hash(&hex64[..63]));
        assert!(!is_valid_hash(&format!("{hex64}0")));
        let upper = "0123456789ABCDEF".repeat(4);
        assert!(!is_valid_hash(&upper));
        assert!(!is_valid_hash(&"z".repeat(64)));
    }

    // --- u2: seal path ---

    #[test]
    fn record_round_trips_with_timestamp() {
        let conn = mem();
        record(&conn, "raw", &h()).unwrap();
        let mut stmt = conn
            .prepare("SELECT content_sha256, updated_at FROM asset_state WHERE asset = ?1")
            .unwrap();
        let (hash, ts): (String, String) = stmt
            .query_row(rusqlite::params!["raw"], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        assert_eq!(hash, h());
        assert_eq!(ts.len(), 20);
        assert!(ts.ends_with('Z'));

        let h2 = "b".repeat(64);
        record(&conn, "raw", &h2).unwrap();
        let (hash2, _): (String, String) = stmt
            .query_row(rusqlite::params!["raw"], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap();
        assert_eq!(hash2, h2);
    }

    #[test]
    fn record_rejects_bad_name_and_hash_without_writing() {
        let conn = mem();
        let err = record(&conn, "has space", &h()).unwrap_err();
        assert!(matches!(err, AssetStoreError::BadName(_)));
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM asset_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);

        let err = record(&conn, "valid", "xyz").unwrap_err();
        assert!(matches!(err, AssetStoreError::BadHash(_)));
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM asset_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn record_decisions_records_only_materialize() {
        let mut conn = mem();
        let decisions = vec![
            PlanDecision {
                asset: "a".into(),
                action: "materialize".into(),
                current_hash: h(),
            },
            PlanDecision {
                asset: "b".into(),
                action: "skip".into(),
                current_hash: "".into(),
            },
            PlanDecision {
                asset: "c".into(),
                action: "materialize".into(),
                current_hash: "b".repeat(64),
            },
        ];
        let count = record_decisions(&mut conn, &decisions).unwrap();
        assert_eq!(count, 2);

        let a_hash: String = conn
            .query_row(
                "SELECT content_sha256 FROM asset_state WHERE asset = ?1",
                rusqlite::params!["a"],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(a_hash, h());
        let c_hash: String = conn
            .query_row(
                "SELECT content_sha256 FROM asset_state WHERE asset = ?1",
                rusqlite::params!["c"],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(c_hash, "b".repeat(64));
        let b_exists: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM asset_state WHERE asset = ?1",
                rusqlite::params!["b"],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(b_exists, 0);
    }

    #[test]
    fn record_decisions_is_atomic() {
        let mut conn = mem();
        let decisions = vec![
            PlanDecision {
                asset: "a".into(),
                action: "materialize".into(),
                current_hash: h(),
            },
            PlanDecision {
                asset: "b".into(),
                action: "explode".into(),
                current_hash: h(),
            },
        ];
        let err = record_decisions(&mut conn, &decisions).unwrap_err();
        assert!(matches!(err, AssetStoreError::Invariant(_)));
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM asset_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn record_decisions_rejects_bad_hash_atomically() {
        let mut conn = mem();
        let decisions = vec![
            PlanDecision {
                asset: "a".into(),
                action: "materialize".into(),
                current_hash: h(),
            },
            PlanDecision {
                asset: "b".into(),
                action: "materialize".into(),
                current_hash: "zz".into(),
            },
        ];
        let err = record_decisions(&mut conn, &decisions).unwrap_err();
        assert!(matches!(err, AssetStoreError::BadHash(_)));
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM asset_state", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0);
    }

    #[test]
    fn remove_deletes_once() {
        let conn = mem();
        record(&conn, "raw", &h()).unwrap();
        let deleted = remove(&conn, "raw").unwrap();
        assert!(deleted);
        let deleted_again = remove(&conn, "raw").unwrap();
        assert!(!deleted_again);
    }

    // --- u3: diff + JSON bridge ---

    #[test]
    fn json_round_trip_is_deterministic() {
        let mut m = BTreeMap::new();
        m.insert("zeta".to_string(), h_char('a'));
        m.insert("alpha".to_string(), h_char('b'));
        m.insert("mid".to_string(), h_char('c'));

        let s1 = state_to_json(&m).unwrap();
        let s2 = state_to_json(&m).unwrap();
        assert_eq!(s1, s2);

        let back = state_from_json(&s1).unwrap();
        assert_eq!(back, m);

        let alpha_pos = s1.find("alpha").unwrap();
        let mid_pos = s1.find("mid").unwrap();
        let zeta_pos = s1.find("zeta").unwrap();
        assert!(alpha_pos < mid_pos);
        assert!(mid_pos < zeta_pos);
    }

    #[test]
    fn json_rejects_bad_entries() {
        let mut m = BTreeMap::new();
        m.insert("good".to_string(), "notahash".to_string());
        match state_to_json(&m) {
            Err(AssetStoreError::BadHash(_)) => {}
            other => panic!("expected BadHash, got {:?}", other),
        }

        let bad_name_json = format!("{{\"BAD NAME\":\"{}\"}}", h_char('a'));
        match state_from_json(&bad_name_json) {
            Err(AssetStoreError::BadName(_)) => {}
            other => panic!("expected BadName, got {:?}", other),
        }

        match state_from_json("not json") {
            Err(AssetStoreError::Invariant(_)) => {}
            other => panic!("expected Invariant, got {:?}", other),
        }
    }

    #[test]
    fn diff_classifies_all_four() {
        let mut stored = BTreeMap::new();
        stored.insert("a".to_string(), h_char('1'));
        stored.insert("b".to_string(), h_char('1'));
        stored.insert("c".to_string(), h_char('1'));

        let mut observed = BTreeMap::new();
        observed.insert("a".to_string(), h_char('1'));
        observed.insert("b".to_string(), h_char('2'));
        observed.insert("d".to_string(), h_char('1'));

        let d = diff(&stored, &observed);
        assert_eq!(d.changed, vec!["b".to_string()]);
        assert_eq!(d.added, vec!["d".to_string()]);
        assert_eq!(d.removed, vec!["c".to_string()]);
        assert_eq!(d.unchanged, vec!["a".to_string()]);
    }

    #[test]
    fn diff_empty_states() {
        let empty = BTreeMap::new();
        let d = diff(&empty, &empty);
        assert!(d.changed.is_empty());
        assert!(d.added.is_empty());
        assert!(d.removed.is_empty());
        assert!(d.unchanged.is_empty());

        let mut obs = BTreeMap::new();
        obs.insert("x".to_string(), h_char('a'));
        let d2 = diff(&empty, &obs);
        assert_eq!(d2.added, vec!["x".to_string()]);
        assert!(d2.changed.is_empty());
        assert!(d2.removed.is_empty());
        assert!(d2.unchanged.is_empty());

        let d3 = diff(&obs, &empty);
        assert_eq!(d3.removed, vec!["x".to_string()]);
        assert!(d3.changed.is_empty());
        assert!(d3.added.is_empty());
        assert!(d3.unchanged.is_empty());
    }

    // --- shared: error discipline ---

    #[test]
    fn every_error_carries_a_suggestion_and_a_fix_line() {
        let variants: Vec<AssetStoreError> = vec![
            AssetStoreError::Sqlite(rusqlite::Error::InvalidQuery),
            AssetStoreError::BadName("bad name".to_string()),
            AssetStoreError::BadHash("nothash".to_string()),
            AssetStoreError::NotWal("memory".to_string()),
            AssetStoreError::Invariant("row x".to_string()),
        ];
        for v in variants {
            assert!(v.suggestion().is_some(), "missing suggestion for {v:?}");
            let display = format!("{v}");
            assert!(display.contains("Fix:"), "missing Fix: in {display}");
        }
    }

    // --- integration: the canonical rules catch the factory's divergences ---

    #[test]
    fn canonical_hash_rule_accepts_digits() {
        // u2's shipped is_valid_hash rejected any hash containing a
        // digit (is_ascii_lowercase && is_ascii_hexdigit) — broken
        // for real sha256. The canonical rule accepts digits.
        let real = "0123456789abcdef".repeat(4);
        assert!(is_valid_hash(&real));
        record(&mem(), "raw", &real).unwrap();
    }

    #[test]
    fn canonical_name_rule_accepts_uppercase() {
        // u3's shipped is_valid_name rejected uppercase, contradicting
        // etl_sources::is_valid_name. The canonical rule accepts it.
        assert!(is_valid_name("UPPER"));
        assert!(is_valid_name("Corpus-MD"));
    }
}
