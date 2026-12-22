//! Persistent 256-step per-image SQLite edit history (`SQLiteEditHistoryStore`).
//!
//! Faithfully ports `Services/SQLiteEditHistoryStore.swift` (schema v2, WAL mode,
//! `journal_size_limit = 256 KiB`, `wal_autocheckpoint = 64`, read-only pre-flight guard
//! against newer `user_version` schemas, atomic cursor + step transactions, Undo/Redo
//! stack, `go_to_step` preserving forward Redo tail until next mutation, `clear_history`,
//! and `bytes_on_disk`).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};

use spk_contracts::model::{FrameEdit, HistoryEntry, MAX_HISTORY_STEPS};
use spk_contracts::SpkError;

/// Authoritative SQLite `PRAGMA user_version` for [`SQLiteEditHistoryStore`].
pub const HISTORY_SCHEMA_VERSION: i32 = 2;

/// Detailed error returned by [`SQLiteEditHistoryStore`].
#[derive(Debug, thiserror::Error)]
pub enum HistoryError {
    #[error("History file uses newer schema {found} (this build supports up to {known})")]
    NewerSchema { found: i32, known: i32 },
    #[error("SQLite history error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("History JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("History I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("History step {step_id} not found for image '{image_id}'")]
    StepNotFound { image_id: String, step_id: i64 },
}

impl From<HistoryError> for SpkError {
    fn from(err: HistoryError) -> Self {
        SpkError::Storage(err.to_string())
    }
}

/// Snapshot returned when stepping through history (`undo`, `redo`, `go_to_step`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryStepSnapshot {
    pub entry: HistoryEntry,
    pub edit: FrameEdit,
}

/// Complete history view for UI presentation (`EditHistorySheet` / `Ctrl+Alt+H`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameHistoryView {
    pub image_id: String,
    pub entries: Vec<HistoryEntry>,
    pub cursor_id: i64,
    pub base_id: i64,
    pub last_id: i64,
    pub has_earlier_trimmed: bool,
    pub can_undo: bool,
    pub can_redo: bool,
}

#[derive(Clone, Copy, Debug)]
struct FrameShape {
    cursor: i64,
    earlier: bool,
    base: i64,
    last: i64,
}

/// Persistent SQLite-backed Undo/Redo and 256-step edit history store.
pub struct SQLiteEditHistoryStore {
    path: Option<PathBuf>,
    limit: usize,
    conn: Mutex<Option<Connection>>,
}

impl std::fmt::Debug for SQLiteEditHistoryStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SQLiteEditHistoryStore")
            .field("path", &self.path)
            .field("limit", &self.limit)
            .finish()
    }
}

impl SQLiteEditHistoryStore {
    /// Default file path `<root>/EditHistory/history.sqlite` (`SQLiteEditHistoryStore.swift:30-32`).
    pub fn default_file_in(root: &Path) -> PathBuf {
        root.join("EditHistory").join("history.sqlite")
    }

    /// Creates a lazy history store backed by `path` on disk (opened on first call).
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self::with_limit(path, MAX_HISTORY_STEPS)
    }

    /// Creates a lazy history store with a custom maximum step count per image (`>= 1`).
    pub fn with_limit(path: impl Into<PathBuf>, limit: usize) -> Self {
        Self {
            path: Some(path.into()),
            limit: limit.max(1),
            conn: Mutex::new(None),
        }
    }

    /// Creates an in-memory SQLite history store (useful for fast isolated unit tests).
    pub fn open_in_memory() -> Result<Self, HistoryError> {
        Self::open_in_memory_with_limit(MAX_HISTORY_STEPS)
    }

    /// Creates an in-memory SQLite history store with a custom step cap.
    pub fn open_in_memory_with_limit(limit: usize) -> Result<Self, HistoryError> {
        let conn = Connection::open_in_memory()?;
        Self::configure_and_migrate(&conn)?;
        Ok(Self {
            path: None,
            limit: limit.max(1),
            conn: Mutex::new(Some(conn)),
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn limit(&self) -> usize {
        self.limit
    }

    fn now_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    fn read_user_version(conn: &Connection) -> Result<i32, rusqlite::Error> {
        conn.query_row("PRAGMA user_version;", [], |r| r.get(0))
    }

    fn open_disk_file(path: &Path) -> Result<Connection, HistoryError> {
        if path.exists() {
            // Pre-flight read-only check: never mutate a newer build's database!
            let ro = Connection::open_with_flags(
                path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            let found = Self::read_user_version(&ro)?;
            drop(ro);
            if found > HISTORY_SCHEMA_VERSION {
                return Err(HistoryError::NewerSchema {
                    found,
                    known: HISTORY_SCHEMA_VERSION,
                });
            }
        } else if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open_with_flags(
            path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        Self::configure_and_migrate(&conn)?;
        Ok(conn)
    }

    fn configure_and_migrate(conn: &Connection) -> Result<(), HistoryError> {
        conn.busy_timeout(std::time::Duration::from_millis(2000))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA journal_size_limit = 262144;
             PRAGMA wal_autocheckpoint = 64;",
        )?;

        let found = Self::read_user_version(conn)?;
        if found > HISTORY_SCHEMA_VERSION {
            return Err(HistoryError::NewerSchema {
                found,
                known: HISTORY_SCHEMA_VERSION,
            });
        }
        if found < HISTORY_SCHEMA_VERSION {
            conn.execute_batch("BEGIN IMMEDIATE;")?;
            let migrate_res = (|| -> Result<(), rusqlite::Error> {
                if found == 1 {
                    let has_v1: bool = conn
                        .query_row(
                            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='history_step')",
                            [],
                            |r| r.get(0),
                        )
                        .unwrap_or(false);
                    if has_v1 {
                        conn.execute_batch("ALTER TABLE history_step RENAME TO history_step_1;")?;
                    }
                }
                conn.execute_batch(
                    "CREATE TABLE IF NOT EXISTS history_frame (
                        frame TEXT PRIMARY KEY NOT NULL,
                        cursor INTEGER NOT NULL,
                        earlier INTEGER NOT NULL DEFAULT 0
                     );
                     CREATE TABLE IF NOT EXISTS history_step (
                        frame TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        at_ms INTEGER NOT NULL,
                        origin TEXT NOT NULL,
                        label TEXT NOT NULL,
                        edit_json TEXT NOT NULL,
                        PRIMARY KEY (frame, seq)
                     );",
                )?;
                if found == 1 {
                    let has_v1_renamed: bool = conn
                        .query_row(
                            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='history_step_1')",
                            [],
                            |r| r.get(0),
                        )
                        .unwrap_or(false);
                    if has_v1_renamed {
                        conn.execute_batch(
                            "INSERT INTO history_step (frame, seq, at_ms, origin, label, edit_json)
                             SELECT frame, seq, CAST(at * 1000.0 AS INTEGER), origin, label, CAST(state AS TEXT)
                             FROM history_step_1;
                             DROP TABLE history_step_1;",
                        )?;
                    }
                }
                conn.execute_batch(&format!("PRAGMA user_version = {HISTORY_SCHEMA_VERSION};"))?;
                Ok(())
            })();
            match migrate_res {
                Ok(()) => {
                    conn.execute_batch("COMMIT;")?;
                    if found == 1 {
                        let _ = conn.execute_batch("VACUUM;");
                    }
                }
                Err(e) => {
                    let _ = conn.execute_batch("ROLLBACK;");
                    return Err(HistoryError::Sqlite(e));
                }
            }
        }
        Ok(())
    }

    fn with_conn<T>(
        &self,
        f: impl FnOnce(&mut Connection) -> Result<T, HistoryError>,
    ) -> Result<T, HistoryError> {
        let mut guard = self.conn.lock();
        if guard.is_none() {
            let p = self.path.as_deref().ok_or_else(|| {
                HistoryError::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "In-memory connection closed",
                ))
            })?;
            *guard = Some(Self::open_disk_file(p)?);
        }
        let conn = guard.as_mut().expect("connection initialized");
        f(conn)
    }

    fn query_shape(conn: &Connection, image_id: &str) -> Result<Option<FrameShape>, rusqlite::Error> {
        let frame_row: Option<(i64, i32)> = conn
            .query_row(
                "SELECT cursor, earlier FROM history_frame WHERE frame = ?1",
                params![image_id],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let Some((cursor, earlier_int)) = frame_row else {
            return Ok(None);
        };
        let bounds: (Option<i64>, Option<i64>, i64) = conn.query_row(
            "SELECT MIN(seq), MAX(seq), COUNT(*) FROM history_step WHERE frame = ?1",
            params![image_id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        match bounds {
            (Some(base), Some(last), count) if count > 0 => Ok(Some(FrameShape {
                cursor: cursor.clamp(base, last),
                earlier: earlier_int != 0,
                base,
                last,
            })),
            _ => Ok(None),
        }
    }

    fn upsert_cursor(
        tx: &rusqlite::Transaction<'_>,
        image_id: &str,
        cursor: i64,
        earlier: bool,
    ) -> Result<(), rusqlite::Error> {
        tx.execute(
            "INSERT INTO history_frame (frame, cursor, earlier) VALUES (?1, ?2, ?3)
             ON CONFLICT(frame) DO UPDATE SET cursor = excluded.cursor, earlier = excluded.earlier",
            params![image_id, cursor, i32::from(earlier)],
        )?;
        Ok(())
    }

    fn insert_step_and_trim(
        tx: &rusqlite::Transaction<'_>,
        image_id: &str,
        shape: &mut FrameShape,
        timestamp_ms: i64,
        label: &str,
        origin: &str,
        edit_json: &str,
        limit: usize,
    ) -> Result<i64, rusqlite::Error> {
        // Drop any forward Redo steps ahead of the current cursor.
        tx.execute(
            "DELETE FROM history_step WHERE frame = ?1 AND seq > ?2",
            params![image_id, shape.cursor],
        )?;
        shape.cursor += 1;
        shape.last = shape.cursor;
        tx.execute(
            "INSERT OR REPLACE INTO history_step (frame, seq, at_ms, origin, label, edit_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![image_id, shape.cursor, timestamp_ms, origin, label, edit_json],
        )?;

        let max_span = (limit as i64) - 1;
        if shape.last - shape.base > max_span {
            shape.base = shape.last - max_span;
            shape.earlier = true;
            tx.execute(
                "DELETE FROM history_step WHERE frame = ?1 AND seq < ?2",
                params![image_id, shape.base],
            )?;
        }
        Self::upsert_cursor(tx, image_id, shape.cursor, shape.earlier)?;
        Ok(shape.cursor)
    }

    /// Appends a single edit state onto `image_id`'s history (used by `StorageService::save_frame_edit`),
    /// capping retained steps at `self.limit` (`256` by default) and advancing the Undo/Redo cursor.
    pub fn push_edit(
        &self,
        image_id: &str,
        edit: &FrameEdit,
        label: &str,
        origin: &str,
    ) -> Result<HistoryEntry, HistoryError> {
        self.push_edit_at(image_id, edit, label, origin, Self::now_ms())
    }

    /// Appends a single edit state with an explicit Unix epoch millisecond timestamp.
    pub fn push_edit_at(
        &self,
        image_id: &str,
        edit: &FrameEdit,
        label: &str,
        origin: &str,
        timestamp_ms: i64,
    ) -> Result<HistoryEntry, HistoryError> {
        let edit_json = serde_json::to_string(edit)?;
        let limit = self.limit;
        let seq = self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let mut shape = Self::query_shape(&tx, image_id)?.unwrap_or(FrameShape {
                cursor: 0,
                earlier: false,
                base: 1,
                last: 0,
            });
            let seq = Self::insert_step_and_trim(
                &tx,
                image_id,
                &mut shape,
                timestamp_ms,
                label,
                origin,
                &edit_json,
                limit,
            )?;
            tx.commit()?;
            Ok(seq)
        })?;
        Ok(HistoryEntry {
            id: seq,
            image_id: image_id.to_owned(),
            timestamp_ms,
            label: label.to_owned(),
            origin: origin.to_owned(),
            edit_json,
        })
    }

    /// Records a `before -> after` darkroom transition (`SQLiteEditHistoryStore.append` parity):
    /// if `image_id` has no history yet, seeds `"Original"` with `before` first, then appends `after`
    /// (unless `before == after`, which is a no-op returning `Ok(None)`).
    pub fn record_transition(
        &self,
        image_id: &str,
        before: &FrameEdit,
        after: &FrameEdit,
        label: &str,
        origin: &str,
    ) -> Result<Option<HistoryEntry>, HistoryError> {
        if before == after {
            return Ok(None);
        }
        let before_json = serde_json::to_string(before)?;
        let after_json = serde_json::to_string(after)?;
        let timestamp_ms = Self::now_ms();
        let limit = self.limit;

        let seq = self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let mut shape = match Self::query_shape(&tx, image_id)? {
                Some(existing) => existing,
                None => {
                    tx.execute("DELETE FROM history_step WHERE frame = ?1", params![image_id])?;
                    tx.execute(
                        "INSERT INTO history_step (frame, seq, at_ms, origin, label, edit_json)
                         VALUES (?1, 1, ?2, 'original', 'Original', ?3)",
                        params![image_id, timestamp_ms, before_json],
                    )?;
                    Self::upsert_cursor(&tx, image_id, 1, false)?;
                    FrameShape {
                        cursor: 1,
                        earlier: false,
                        base: 1,
                        last: 1,
                    }
                }
            };
            let seq = Self::insert_step_and_trim(
                &tx,
                image_id,
                &mut shape,
                timestamp_ms,
                label,
                origin,
                &after_json,
                limit,
            )?;
            tx.commit()?;
            Ok(seq)
        })?;

        Ok(Some(HistoryEntry {
            id: seq,
            image_id: image_id.to_owned(),
            timestamp_ms,
            label: label.to_owned(),
            origin: origin.to_owned(),
            edit_json: after_json,
        }))
    }

    /// Lists all retained history steps (`<= 256`) for `image_id` in chronological `seq` order.
    pub fn list_entries(&self, image_id: &str) -> Result<Vec<HistoryEntry>, HistoryError> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT seq, at_ms, label, origin, edit_json
                 FROM history_step
                 WHERE frame = ?1
                 ORDER BY seq ASC",
            )?;
            let rows = stmt.query_map(params![image_id], |r| {
                Ok(HistoryEntry {
                    id: r.get(0)?,
                    image_id: image_id.to_owned(),
                    timestamp_ms: r.get(1)?,
                    label: r.get(2)?,
                    origin: r.get(3)?,
                    edit_json: r.get(4)?,
                })
            })?;
            let mut out = Vec::new();
            for row in rows {
                out.push(row?);
            }
            Ok(out)
        })
    }

    /// Returns the full [`FrameHistoryView`] (entries, active cursor, Undo/Redo availability) for `image_id`.
    pub fn view_history(&self, image_id: &str) -> Result<Option<FrameHistoryView>, HistoryError> {
        let entries = self.list_entries(image_id)?;
        if entries.is_empty() {
            return Ok(None);
        }
        let shape = self.with_conn(|conn| Ok(Self::query_shape(conn, image_id)?))?;
        let Some(shape) = shape else {
            return Ok(None);
        };
        Ok(Some(FrameHistoryView {
            image_id: image_id.to_owned(),
            entries,
            cursor_id: shape.cursor,
            base_id: shape.base,
            last_id: shape.last,
            has_earlier_trimmed: shape.earlier,
            can_undo: shape.cursor > shape.base,
            can_redo: shape.cursor < shape.last,
        }))
    }

    /// Loads the [`FrameEdit`] at the current Undo/Redo cursor for `image_id`, if any.
    pub fn current_edit(&self, image_id: &str) -> Result<Option<FrameEdit>, HistoryError> {
        let json_opt: Option<String> = self.with_conn(|conn| {
            let Some(shape) = Self::query_shape(conn, image_id)? else {
                return Ok(None);
            };
            let json = conn
                .query_row(
                    "SELECT edit_json FROM history_step WHERE frame = ?1 AND seq = ?2",
                    params![image_id, shape.cursor],
                    |r| r.get(0),
                )
                .optional()?;
            Ok(json)
        })?;
        match json_opt {
            Some(j) => Ok(Some(serde_json::from_str(&j)?)),
            None => Ok(None),
        }
    }

    /// Moves the Undo/Redo cursor to `step_id` while preserving forward Redo steps (`Go to This Step`).
    pub fn go_to_step(
        &self,
        image_id: &str,
        step_id: i64,
    ) -> Result<HistoryStepSnapshot, HistoryError> {
        let entry = self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let Some(shape) = Self::query_shape(&tx, image_id)? else {
                return Err(HistoryError::StepNotFound {
                    image_id: image_id.to_owned(),
                    step_id,
                });
            };
            let entry: Option<HistoryEntry> = tx
                .query_row(
                    "SELECT seq, at_ms, label, origin, edit_json
                     FROM history_step
                     WHERE frame = ?1 AND seq = ?2",
                    params![image_id, step_id],
                    |r| {
                        Ok(HistoryEntry {
                            id: r.get(0)?,
                            image_id: image_id.to_owned(),
                            timestamp_ms: r.get(1)?,
                            label: r.get(2)?,
                            origin: r.get(3)?,
                            edit_json: r.get(4)?,
                        })
                    },
                )
                .optional()?;
            let Some(entry) = entry else {
                return Err(HistoryError::StepNotFound {
                    image_id: image_id.to_owned(),
                    step_id,
                });
            };
            Self::upsert_cursor(&tx, image_id, step_id, shape.earlier)?;
            tx.commit()?;
            Ok(entry)
        })?;
        let edit: FrameEdit = serde_json::from_str(&entry.edit_json)?;
        Ok(HistoryStepSnapshot { entry, edit })
    }

    /// Steps backward one history entry (`Ctrl+Z`), returning `None` if already at the oldest retained step.
    pub fn undo(&self, image_id: &str) -> Result<Option<HistoryStepSnapshot>, HistoryError> {
        let target_seq = self.with_conn(|conn| {
            let Some(shape) = Self::query_shape(conn, image_id)? else {
                return Ok(None);
            };
            if shape.cursor <= shape.base {
                return Ok(None);
            }
            let prev_seq: Option<i64> = conn
                .query_row(
                    "SELECT MAX(seq) FROM history_step WHERE frame = ?1 AND seq < ?2",
                    params![image_id, shape.cursor],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            Ok(prev_seq)
        })?;
        match target_seq {
            Some(seq) => self.go_to_step(image_id, seq).map(Some),
            None => Ok(None),
        }
    }

    /// Steps forward one history entry (`Ctrl+Shift+Z` / `Ctrl+Y`), returning `None` if at the latest step.
    pub fn redo(&self, image_id: &str) -> Result<Option<HistoryStepSnapshot>, HistoryError> {
        let target_seq = self.with_conn(|conn| {
            let Some(shape) = Self::query_shape(conn, image_id)? else {
                return Ok(None);
            };
            if shape.cursor >= shape.last {
                return Ok(None);
            }
            let next_seq: Option<i64> = conn
                .query_row(
                    "SELECT MIN(seq) FROM history_step WHERE frame = ?1 AND seq > ?2",
                    params![image_id, shape.cursor],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            Ok(next_seq)
        })?;
        match target_seq {
            Some(seq) => self.go_to_step(image_id, seq).map(Some),
            None => Ok(None),
        }
    }

    /// Returns `(can_undo, can_redo)` for `image_id`.
    pub fn can_undo_redo(&self, image_id: &str) -> Result<(bool, bool), HistoryError> {
        self.with_conn(|conn| {
            let Some(shape) = Self::query_shape(conn, image_id)? else {
                return Ok((false, false));
            };
            Ok((shape.cursor > shape.base, shape.cursor < shape.last))
        })
    }

    /// Clears `image_id`'s history while keeping its current cursor state as `"Original"` (`MacHistoryPage` `Clear History…`).
    pub fn clear_history(&self, image_id: &str) -> Result<(), HistoryError> {
        self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            if let Some(shape) = Self::query_shape(&tx, image_id)? {
                tx.execute(
                    "DELETE FROM history_step WHERE frame = ?1 AND seq <> ?2",
                    params![image_id, shape.cursor],
                )?;
                tx.execute(
                    "UPDATE history_step SET label = 'Original', origin = 'original' WHERE frame = ?1 AND seq = ?2",
                    params![image_id, shape.cursor],
                )?;
                Self::upsert_cursor(&tx, image_id, shape.cursor, false)?;
            }
            tx.commit()?;
            Ok(())
        })
    }

    /// Clears `image_id`'s history and replaces its single `"Original"` baseline with `keeping`.
    pub fn clear_history_keeping(
        &self,
        image_id: &str,
        keeping: &FrameEdit,
    ) -> Result<(), HistoryError> {
        let edit_json = serde_json::to_string(keeping)?;
        let now_ms = Self::now_ms();
        self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            let cursor = Self::query_shape(&tx, image_id)?
                .map(|s| s.cursor)
                .unwrap_or(1);
            tx.execute("DELETE FROM history_step WHERE frame = ?1", params![image_id])?;
            tx.execute(
                "INSERT INTO history_step (frame, seq, at_ms, origin, label, edit_json)
                 VALUES (?1, ?2, ?3, 'original', 'Original', ?4)",
                params![image_id, cursor, now_ms, edit_json],
            )?;
            Self::upsert_cursor(&tx, image_id, cursor, false)?;
            tx.commit()?;
            Ok(())
        })
    }

    /// Completely removes history rows for deleted frames (`SQLiteEditHistoryStore.remove`).
    pub fn remove_frames<'a>(
        &self,
        image_ids: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), HistoryError> {
        let ids: Vec<&str> = image_ids.into_iter().collect();
        if ids.is_empty() {
            return Ok(());
        }
        self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            for id in ids {
                tx.execute("DELETE FROM history_step WHERE frame = ?1", params![id])?;
                tx.execute("DELETE FROM history_frame WHERE frame = ?1", params![id])?;
            }
            tx.commit()?;
            Ok(())
        })
    }

    /// Clears all history across the database except frames in `keep_ids`, then checkpoints and vacuums.
    pub fn clear_all_except(&self, keep_ids: &HashSet<String>) -> Result<(), HistoryError> {
        self.with_conn(|conn| {
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            if keep_ids.is_empty() {
                tx.execute_batch("DELETE FROM history_step; DELETE FROM history_frame;")?;
            } else {
                let mut existing = Vec::new();
                {
                    let mut stmt = tx.prepare("SELECT frame FROM history_frame")?;
                    let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
                    for row in rows {
                        existing.push(row?);
                    }
                }
                for frame in existing {
                    if !keep_ids.contains(&frame) {
                        tx.execute("DELETE FROM history_step WHERE frame = ?1", params![frame])?;
                        tx.execute("DELETE FROM history_frame WHERE frame = ?1", params![frame])?;
                    }
                }
            }
            tx.commit()?;
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); VACUUM;");
            Ok(())
        })
    }

    /// Computes total disk footprint of `history.sqlite` + `-wal` + `-shm` after folding the WAL (`Settings › Storage`).
    pub fn bytes_on_disk(&self) -> Result<u64, HistoryError> {
        let Some(ref db_path) = self.path else {
            return Ok(0);
        };
        if !db_path.exists() {
            return Ok(0);
        }
        let _ = self.with_conn(|conn| {
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            Ok(())
        });
        let mut total = 0u64;
        for suffix in ["", "-wal", "-shm"] {
            let mut os = db_path.as_os_str().to_os_string();
            os.push(suffix);
            let candidate = PathBuf::from(os);
            if let Ok(meta) = std::fs::metadata(&candidate) {
                total = total.saturating_add(meta.len());
            }
        }
        Ok(total)
    }
}
