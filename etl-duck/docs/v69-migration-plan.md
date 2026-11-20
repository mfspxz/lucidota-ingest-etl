# DuckDB v69 one-way migration plan (CHIMNEY 10/10, lane E2)

**Status:** prospective plan, not a live migration. CHIMNEY has zero
DuckDB files in production today (the evidence DB is SQLite), so
there is nothing to migrate yet. This document exists so the
migration is a planned step when the first DuckDB file appears —
not a surprise hit mid-run.

**Background (R3 §2):** DuckDB 2.0 LTS writes storage format **v69**
(new in 2.0: lazily loaded column metadata, FSST string dictionary
compression on by default, compact deletes, stronger corruption
validation). Files written by 2.0 are **unreadable by DuckDB <2.0**.
The migration is **one-way**: once a file is checkpointed in v69,
no older DuckDB can open it again, and there is no v69→v68
downgrade tool. DuckDB 2.0 itself reads older storage formats, so
the upgrade direction (old file → 2.0) works; the downgrade
direction does not exist.

**What happens to existing DuckDB files on upgrade:** nothing, until
they are opened by 2.0. A pre-v69 file opened by DuckDB 2.0 reads
fine; the file is rewritten into v69 format at the next
`CHECKPOINT` (explicit, or automatic on clean close / when the WAL
is checkpointed). From that moment the file is 2.0-only. A file
opened read-only (`ATTACH ... (READ_ONLY)`) is never rewritten and
stays readable by the older engine — read-only is the safe way to
inspect before committing.

## The plan

### Step 1 — Inventory

Find every DuckDB file the pipeline owns:

```sh
find ~/workspace -name '*.duckdb' -o -name '*.db' | xargs -I{} sh -c 'dd if="{}" bs=1 skip=8 count=4 2>/dev/null | grep -q DUCK && echo "{}"'
```

(DuckDB files carry the `DUCK` magic at byte offset 8 — measured
2026-11-19 by the E2 probe: the first 8 bytes are a per-file
checksum, `DUCK` follows at offset 8. SQLite files start with
`SQLite format 3` at offset 0 — the two are never confused.)
Record each file's path, size, and sha256 in the migration receipt.
Today the inventory is empty; re-run it before any migration.

No SQL surface exposes a file's storage version directly
(`PRAGMA database_list` returns only seq/name/file; there is no
`storage_version` setting — probe 2026-11-19). The version is
therefore proven by the chain: engine v2.0.x wrote it ⇒ v69,
plus the reopen + full-table scan in steps 3–4. (DuckDB 2.0 has
no `integrity_check` pragma — measured 2026-11-19, `PRAGMA
integrity_check` fails with "Pragma Function with name
integrity_check does not exist"; that pragma is SQLite's. The scan
IS the check: DuckDB verifies block checksums on read, so a full
scan that completes proves integrity and any corruption surfaces
as a read error.)

### Step 2 — Backup (before ANY 2.0 open)

Copy every inventoried file to a backup location OUTSIDE the working
tree, and verify the copy byte-for-byte:

```sh
cp file.duckdb file.duckdb.pre-v69.bak
sha256sum file.duckdb file.duckdb.pre-v69.bak   # must match
```

The backup is the ONLY rollback. Do not open the original with 2.0
until the backup's sha256 matches. Do not open the backup with 2.0
either — a backup opened read-write by 2.0 is a migrated backup,
and the rollback is gone.

### Step 3 — Read-only verify (on a COPY)

Copy the file again (a scratch copy, not the backup), open the
scratch copy with DuckDB 2.0 read-only, and confirm it reads:

```sql
ATTACH 'scratch.duckdb' AS s (READ_ONLY);
SELECT * FROM s.<each table>;          -- full scan: reads every
                                       -- block, verifying checksums;
                                       -- record the row counts
```

Or, in Rust: `etl_duck::open_existing_file` on the scratch copy
(it opens read-write, so the copy — never the original — is the
input; the function's report carries engine version, table list,
row counts, and the integrity verdict).

If the read-only verify fails, STOP: the file is corrupt or in a
format 2.0 cannot read. Do not proceed to Step 4. Investigate
against the backup.

### Step 4 — Checkpoint (the one-way step)

Open the ORIGINAL file with DuckDB 2.0 (read-write) and checkpoint
it:

```sql
CHECKPOINT;
```

This is the point of no return: the file is now v69, 2.0-only.
Immediately verify, in the same session:

```sql
SELECT * FROM <each table>;            -- full scan must complete
                                       -- with no read error, and
                                       -- counts must match Step 3
```

Record the before/after row counts in the receipt. Any mismatch is
a failed migration: restore from the Step 2 backup and investigate
— do not re-run the checkpoint hoping for a different result.

### Step 5 — Receipt

Append a migration receipt to the run ledger: file path, pre- and
post-migration sha256, engine version (`v2.0.0`), storage format
version (`v69`), table list + row counts before/after, integrity
verdict, backup location. The receipt is the proof the migration
happened and the record of where the rollback lives.

## Rollback

Restore the Step 2 backup over the migrated file and verify its
sha256. That is the entire rollback procedure — there is no
in-place downgrade, no `PRAGMA` to write an older format, no
export-then-import shortcut that preserves the file (a
`COPY TO` Parquet + re-import rebuilds the DATA, not the file, and
loses DuckDB-internal state: sequences, views, extensions config).
If the backup is gone, the rollback is gone: the file is v69
forever, readable only by DuckDB ≥2.0.

## What this lane proves (and does not)

Proven by `tests/migration.rs`: this crate's engine is v2.0.x, a
file it writes (v69 by construction) round-trips through
close/reopen with its rows intact, and `open_existing_file`
verifies it. NOT proven here (nothing to migrate yet): the
old-file → 2.0 upgrade direction on a real pre-v69 file. When the
first production DuckDB file exists, Step 3 on a scratch copy is
the proof for that file — run it before Step 4, every time, no
exceptions.
