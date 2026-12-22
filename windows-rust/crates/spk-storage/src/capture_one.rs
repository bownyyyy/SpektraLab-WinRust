//! Strictly read-only Capture One `.cocatalog` / `.cocatalogdb` and `.cosessiondb` reader.
//!
//! **Zero-Mutation Guarantee**:
//! Capture One databases are NEVER opened in-place by SQLite. Every probe, read, or sync first copies
//! the database bytes (and any existing `-wal` file) via plain read-only `std::fs::File::open` into an
//! isolated `tempfile::TempDir`, and opens ONLY that temporary snapshot with `SQLITE_OPEN_READ_ONLY`.
//! The user's `.cocatalog`, `.cocatalogdb`, and `.cosessiondb` files — their bytes, modification times,
//! and directory entries — are guaranteed 100% untouched.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use tempfile::TempDir;
use uuid::Uuid;

use spk_contracts::model::{CollectionKind, ColourLabel, SourceKind};
use spk_contracts::SpkError;

use crate::catalog_db::{
    collect_supported_files, colour_to_index, default_edit_for_file_kind, extract_image_metadata,
    format_utc_timestamp, index_to_colour, normalize_path_key, CatalogDatabase, CatalogError,
    ImageFileKind, COL_RECENT_IMPORTS,
};

/// Apple CoreData reference date offset (`2001-01-01T00:00:00Z` minus `1970-01-01T00:00:00Z` in seconds).
pub const COREDATA_EPOCH_OFFSET_SECS: i64 = 978_307_200;

/// Folders inside a Capture One session that belong to Capture One's internal cache/trash and are never walked as photos.
pub const CAPTURE_ONE_SESSION_SKIPS: &[&str] = &["CaptureOne", "Trash"];

#[derive(Debug, thiserror::Error)]
pub enum CaptureOneError {
    #[error("Capture One path not found: {0}")]
    NotFound(String),
    #[error("Unsupported Capture One database: {0}")]
    Unsupported(String),
    #[error("Capture One database is busy (mid-write): {0}")]
    SourceBusy(String),
    #[error("SQLite error reading Capture One snapshot: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("Catalog error: {0}")]
    Catalog(#[from] CatalogError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<CaptureOneError> for SpkError {
    fn from(err: CaptureOneError) -> Self {
        SpkError::Storage(err.to_string())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureOneKind {
    Catalog,
    Session,
}

/// Orientation, rotation, flip, and crop metadata extracted read-only from Capture One (`ZVARIANTLAYER` / `.cos`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CaptureOneGeometry {
    pub orientation: Option<i32>,
    pub rotation_deg: f32,
    pub flip: i32,
    /// Normalized or pixel crop `[x, y, w, h]` when stored in Capture One's layer table.
    pub crop_rect: Option<[f32; 4]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaptureOneVariantEntry {
    pub variant_uuid: String,
    pub position: u32,
    pub rating: u8,
    pub color_tag_index: i32,
    pub color_label: ColourLabel,
    pub geometry: CaptureOneGeometry,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaptureOneImageEntry {
    pub image_uuid: String,
    pub file_name: String,
    pub display_name: Option<String>,
    pub resolved_path: PathBuf,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub trashed: bool,
    pub capture_time_iso: Option<String>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens_model: Option<String>,
    pub iso: Option<u32>,
    pub variants: Vec<CaptureOneVariantEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureOneCollectionEntry {
    pub uuid: String,
    pub parent_uuid: Option<String>,
    pub name: String,
    pub kind: CollectionKind,
    pub folder_path: Option<PathBuf>,
    pub position: i32,
    pub image_uuids: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaptureOneProbeResult {
    pub kind: CaptureOneKind,
    pub name: String,
    pub document_uuid: String,
    pub format_version: Option<String>,
    pub image_count: usize,
    pub variant_count: usize,
    pub collection_count: usize,
    pub supported: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CaptureOneSnapshot {
    pub probe: CaptureOneProbeResult,
    pub source_path: PathBuf,
    pub db_file_path: PathBuf,
    pub collections: Vec<CaptureOneCollectionEntry>,
    pub images: Vec<CaptureOneImageEntry>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureOneSyncStats {
    pub added_images: usize,
    pub updated_images: usize,
    pub unchanged_images: usize,
    pub synced_collections: usize,
    pub conflicts_kept_spektralab: usize,
}

/// Detects whether `path` is a Capture One Catalog (`.cocatalog` / `.cocatalogdb`) or Session (`.cosessiondb` / session folder).
pub fn detect_capture_one_kind(path: &Path) -> Option<(CaptureOneKind, PathBuf, PathBuf)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "cocatalogdb" && path.is_file() {
        let pkg = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| path.to_path_buf());
        return Some((CaptureOneKind::Catalog, pkg, path.to_path_buf()));
    }
    if ext == "cosessiondb" && path.is_file() {
        let dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| path.to_path_buf());
        return Some((CaptureOneKind::Session, dir, path.to_path_buf()));
    }
    if path.is_dir() {
        if ext == "cocatalog" {
            if let Some(db) = find_file_with_ext(path, "cocatalogdb") {
                return Some((CaptureOneKind::Catalog, path.to_path_buf(), db));
            }
        }
        if let Some(db) = find_file_with_ext(path, "cocatalogdb") {
            return Some((CaptureOneKind::Catalog, path.to_path_buf(), db));
        }
        if let Some(db) = find_file_with_ext(path, "cosessiondb") {
            return Some((CaptureOneKind::Session, path.to_path_buf(), db));
        }
    }
    None
}

fn find_file_with_ext(dir: &Path, target_ext: &str) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case(target_ext))
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

/// Copies `db_path` (and optional `<db_path>-wal`) via read-only stream into a private `TempDir`
/// and opens ONLY the isolated temporary copy in `SQLITE_OPEN_READ_ONLY` mode!
fn open_isolated_temp_snapshot(db_path: &Path) -> Result<(TempDir, Connection), CaptureOneError> {
    if !db_path.is_file() {
        return Err(CaptureOneError::NotFound(db_path.display().to_string()));
    }
    let temp_dir = tempfile::Builder::new()
        .prefix("spk-c1-snap-")
        .tempdir()?;
    let snap_db = temp_dir.path().join("snapshot.sqlite");

    // Byte-copy avoids writing to Capture One. It is not a transactional snapshot of
    // a live writer: quick_check verifies structure, not freshness across DB and WAL.
    // A stable view requires the catalog to be idle for the duration of this copy.
    copy_bytes_read_only(db_path, &snap_db)?;

    let mut wal_os = db_path.as_os_str().to_os_string();
    wal_os.push("-wal");
    let src_wal = PathBuf::from(wal_os);
    // A missing WAL is normal, but if a WAL exists we must not silently import a stale
    // main database when its copy fails. quick_check cannot detect discarded commits.
    match std::fs::metadata(&src_wal) {
        Ok(_) => {
            let snap_wal = temp_dir.path().join("snapshot.sqlite-wal");
            copy_bytes_read_only(&src_wal, &snap_wal)
                .map_err(|e| CaptureOneError::SourceBusy(format!("Cannot snapshot Capture One WAL: {e}")))?;
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(CaptureOneError::Io(e)),
    }

    // If a `-wal` was copied, SQLite needs read-write ONLY on our private temp snapshot to fold the WAL;
    // otherwise open strictly `SQLITE_OPEN_READ_ONLY`. Either way, the user's file is never touched!
    let flags = if temp_dir.path().join("snapshot.sqlite-wal").is_file() {
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX
    } else {
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX
    };

    let conn = Connection::open_with_flags(&snap_db, flags)?;
    let integrity: String = conn
        .query_row("PRAGMA quick_check(1);", [], |r| r.get(0))
        .map_err(|e| CaptureOneError::SourceBusy(format!("Database snapshot unreadable: {e}")))?;
    if !integrity.eq_ignore_ascii_case("ok") {
        return Err(CaptureOneError::SourceBusy(format!(
            "Capture One database integrity check failed (likely mid-write): {integrity}"
        )));
    }
    Ok((temp_dir, conn))
}

fn copy_bytes_read_only(src: &Path, dst: &Path) -> Result<u64, std::io::Error> {
    let mut reader = std::fs::File::open(src)?;
    let mut writer = std::fs::File::create(dst)?;
    std::io::copy(&mut reader, &mut writer)
}

/// Probes a Capture One `.cocatalog` / `.cocatalogdb` or `.cosessiondb` without modifying the source.
pub fn probe_capture_one(path: &Path) -> Result<CaptureOneProbeResult, CaptureOneError> {
    let snap = read_capture_one_snapshot(path)?;
    Ok(snap.probe)
}

/// Reads the complete Capture One Catalog or Session snapshot via an isolated temp copy.
pub fn read_capture_one_snapshot(path: &Path) -> Result<CaptureOneSnapshot, CaptureOneError> {
    let Some((kind, root_dir, db_path)) = detect_capture_one_kind(path) else {
        return Err(CaptureOneError::Unsupported(format!(
            "'{}' is not a Capture One .cocatalog or .cosessiondb",
            path.display()
        )));
    };

    let name = match kind {
        CaptureOneKind::Catalog => root_dir
            .file_stem()
            .and_then(|s| s.to_str())
            .or_else(|| db_path.file_stem().and_then(|s| s.to_str()))
            .unwrap_or("Capture One Catalog")
            .to_owned(),
        CaptureOneKind::Session => db_path
            .file_stem()
            .and_then(|s| s.to_str())
            .or_else(|| root_dir.file_name().and_then(|s| s.to_str()))
            .unwrap_or("Capture One Session")
            .to_owned(),
    };

    // Check if `db_path` starts with `"SQLite format 3\0"` (Capture One SQLite DB) vs XML/JSON session file.
    let is_sqlite = {
        let mut f = std::fs::File::open(&db_path)?;
        let mut magic = [0u8; 16];
        use std::io::Read;
        f.read_exact(&mut magic).is_ok() && &magic == b"SQLite format 3\0"
    };

    if is_sqlite {
        let (_temp_guard, conn) = open_isolated_temp_snapshot(&db_path)?;
        let mut snapshot = parse_c1_sqlite_database(&conn, kind, &name, &root_dir, &db_path)?;
        if kind == CaptureOneKind::Session {
            augment_session_snapshot_from_folders(&root_dir, &mut snapshot)?;
        }
        Ok(snapshot)
    } else if kind == CaptureOneKind::Session {
        // Non-SQLite `.cosessiondb` (e.g., XML/JSON session descriptor): copy to temp first to prove read-only access,
        // then scan session folders (`Capture`, `Selects`, `Output`) skipping `CaptureOne/` and `Trash/`.
        let temp_dir = tempfile::Builder::new().prefix("spk-c1-sess-").tempdir()?;
        let snap_file = temp_dir.path().join("session.cosessiondb");
        copy_bytes_read_only(&db_path, &snap_file)?;
        let raw_text = std::fs::read_to_string(&snap_file).unwrap_or_default();
        let doc_uuid = extract_uuid_from_text(&raw_text)
            .unwrap_or_else(|| deterministic_path_uuid(&db_path));

        let mut snapshot = CaptureOneSnapshot {
            probe: CaptureOneProbeResult {
                kind: CaptureOneKind::Session,
                name,
                document_uuid: doc_uuid,
                format_version: Some("Capture One Session".to_owned()),
                image_count: 0,
                variant_count: 0,
                collection_count: 0,
                supported: true,
            },
            source_path: root_dir.clone(),
            db_file_path: db_path,
            collections: Vec::new(),
            images: Vec::new(),
        };
        augment_session_snapshot_from_folders(&root_dir, &mut snapshot)?;
        Ok(snapshot)
    } else {
        Err(CaptureOneError::Unsupported(format!(
            "'{}' is not a valid SQLite Capture One catalog database",
            db_path.display()
        )))
    }
}

fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>, rusqlite::Error> {
    let mut set = HashSet::new();
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table});"))?;
    let rows = stmt.query_map([], |r| r.get::<_, String>(1))?;
    for row in rows {
        set.insert(row?.to_uppercase());
    }
    Ok(set)
}

fn has_table(conn: &Connection, table: &str) -> bool {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND upper(name)=upper(?1))",
        params![table],
        |r| r.get::<_, bool>(0),
    )
    .unwrap_or(false)
}

fn parse_c1_sqlite_database(
    conn: &Connection,
    kind: CaptureOneKind,
    name: &str,
    root_dir: &Path,
    db_path: &Path,
) -> Result<CaptureOneSnapshot, CaptureOneError> {
    if kind == CaptureOneKind::Catalog && !has_table(conn, "ZIMAGE") {
        return Err(CaptureOneError::Unsupported(
            "Missing ZIMAGE table in Capture One catalog".to_owned(),
        ));
    }

    // 1. Read version info (`ZVERSIONINFO`)
    let format_version: Option<String> = if has_table(conn, "ZVERSIONINFO") {
        let cols = table_columns(conn, "ZVERSIONINFO")?;
        if cols.contains("ZVERSIONSTRING") {
            conn.query_row("SELECT ZVERSIONSTRING FROM ZVERSIONINFO LIMIT 1", [], |r| {
                r.get::<_, Option<String>>(0)
            })
            .optional()?
            .flatten()
        } else {
            // Fallback to 3rd column (`variant_c1_fixture.py`: `(Z_ENT, Z_PK, '16.8.6.25 Pro Mac', ...)`)
            conn.query_row("SELECT * FROM ZVERSIONINFO LIMIT 1", [], |r| {
                r.get::<_, Option<String>>(2)
            })
            .optional()?
            .flatten()
        }
    } else {
        None
    };

    // 2. Read document UUID & root collection (`ZDOCUMENTCONTENT`)
    let (doc_uuid, root_col_pk): (String, Option<i64>) = if has_table(conn, "ZDOCUMENTCONTENT") {
        let cols = table_columns(conn, "ZDOCUMENTCONTENT")?;
        let uuid_col = if cols.contains("ZDOCUMENTUUID") {
            "ZDOCUMENTUUID"
        } else {
            "NULL"
        };
        let root_col = if cols.contains("ZROOTCOLLECTION") {
            "ZROOTCOLLECTION"
        } else {
            "NULL"
        };
        let sql = format!("SELECT {uuid_col}, {root_col} FROM ZDOCUMENTCONTENT LIMIT 1");
        let row: Option<(Option<String>, Option<i64>)> = conn
            .query_row(&sql, [], |r| Ok((r.get(0)?, r.get(1)?)))
            .optional()?;
        match row {
            Some((Some(u), rc)) if !u.is_empty() => (u, rc),
            Some((_, rc)) => (deterministic_path_uuid(db_path), rc),
            None => (deterministic_path_uuid(db_path), None),
        }
    } else {
        (deterministic_path_uuid(db_path), None)
    };

    // 3. Read `ZPATHLOCATION` (`Z_PK -> PathBuf`)
    let mut locations: HashMap<i64, PathBuf> = HashMap::new();
    if has_table(conn, "ZPATHLOCATION") {
        let cols = table_columns(conn, "ZPATHLOCATION")?;
        let win_expr = if cols.contains("ZWINROOT") {
            "ZWINROOT"
        } else {
            "NULL"
        };
        let mac_expr = if cols.contains("ZMACROOT") {
            "ZMACROOT"
        } else {
            "NULL"
        };
        let vol_expr = if cols.contains("ZVOLUME") {
            "ZVOLUME"
        } else {
            "NULL"
        };
        let rel_expr = if cols.contains("ZRELATIVEPATH") {
            "ZRELATIVEPATH"
        } else {
            "''"
        };
        let is_rel_expr = if cols.contains("ZISRELATIVE") {
            "COALESCE(ZISRELATIVE, 0)"
        } else {
            "0"
        };
        let sql = format!(
            "SELECT Z_PK, {win_expr}, {mac_expr}, {vol_expr}, {rel_expr}, {is_rel_expr} FROM ZPATHLOCATION"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<String>>(4)?.unwrap_or_default(),
                r.get::<_, i64>(5)? != 0,
            ))
        })?;
        for row in rows {
            let (pk, win_root, mac_root, volume, rel_path, is_relative) = row?;
            let resolved = resolve_c1_location(
                root_dir,
                win_root.as_deref(),
                mac_root.as_deref(),
                volume.as_deref(),
                &rel_path,
                is_relative,
            );
            locations.insert(pk, resolved);
        }
    }

    // 4. Read `ZVARIANTLAYER` & `ZVARIANTMETADATA` & `ZVARIANT`
    let mut layer_geom: HashMap<i64, CaptureOneGeometry> = HashMap::new();
    let mut variant_to_geom: HashMap<i64, CaptureOneGeometry> = HashMap::new();
    if has_table(conn, "ZVARIANTLAYER") {
        let cols = table_columns(conn, "ZVARIANTLAYER")?;
        let var_col = if cols.contains("ZVARIANT") {
            "ZVARIANT"
        } else {
            "NULL"
        };
        let rot_col = if cols.contains("ZROTATION") {
            "COALESCE(ZROTATION, 0.0)"
        } else {
            "0.0"
        };
        let flip_col = if cols.contains("ZFLIP") {
            "COALESCE(ZFLIP, 0)"
        } else {
            "0"
        };
        let ori_col = if cols.contains("ZORIENTATION") {
            "ZORIENTATION"
        } else {
            "NULL"
        };
        let crop_cols = if cols.contains("ZCROPX")
            && cols.contains("ZCROPY")
            && cols.contains("ZCROPWIDTH")
            && cols.contains("ZCROPHEIGHT")
        {
            "ZCROPX, ZCROPY, ZCROPWIDTH, ZCROPHEIGHT"
        } else if cols.contains("ZCROPLEFT")
            && cols.contains("ZCROPTOP")
            && cols.contains("ZCROPRIGHT")
            && cols.contains("ZCROPBOTTOM")
        {
            "ZCROPLEFT, ZCROPTOP, (ZCROPRIGHT - ZCROPLEFT), (ZCROPBOTTOM - ZCROPTOP)"
        } else {
            "NULL, NULL, NULL, NULL"
        };
        let sql = format!(
            "SELECT Z_PK, {var_col}, {rot_col}, {flip_col}, {ori_col}, {crop_cols} FROM ZVARIANTLAYER"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            let cx: Option<f64> = r.get(5)?;
            let cy: Option<f64> = r.get(6)?;
            let cw: Option<f64> = r.get(7)?;
            let ch: Option<f64> = r.get(8)?;
            let crop_rect = match (cx, cy, cw, ch) {
                (Some(x), Some(y), Some(w), Some(h)) if w > 0.0 && h > 0.0 => {
                    Some([x as f32, y as f32, w as f32, h as f32])
                }
                _ => None,
            };
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<i64>>(1)?,
                CaptureOneGeometry {
                    orientation: r.get::<_, Option<i32>>(4)?,
                    rotation_deg: r.get::<_, f64>(2)? as f32,
                    flip: r.get::<_, i32>(3)?,
                    crop_rect,
                },
            ))
        })?;
        for row in rows {
            let (lpk, vpk_opt, geom) = row?;
            layer_geom.insert(lpk, geom.clone());
            if let Some(vpk) = vpk_opt {
                variant_to_geom.entry(vpk).or_insert(geom);
            }
        }
    }

    let mut layer_meta: HashMap<i64, (u8, i32)> = HashMap::new();
    if has_table(conn, "ZVARIANTMETADATA") {
        let cols = table_columns(conn, "ZVARIANTMETADATA")?;
        let layer_col = if cols.contains("ZLAYER") {
            "ZLAYER"
        } else {
            "Z_PK"
        };
        let rating_col = if cols.contains("ZBASIC_RATING") {
            "COALESCE(ZBASIC_RATING, 0)"
        } else {
            "0"
        };
        let color_col = if cols.contains("ZCOLOR_TAG_INDEX") {
            "COALESCE(ZCOLOR_TAG_INDEX, 0)"
        } else {
            "0"
        };
        let sql = format!("SELECT {layer_col}, {rating_col}, {color_col} FROM ZVARIANTMETADATA");
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, Option<i64>>(0)?,
                r.get::<_, i32>(1)?.clamp(0, 5) as u8,
                r.get::<_, i32>(2)?.clamp(0, 7),
            ))
        })?;
        for row in rows {
            if let (Some(lpk), rating, ctag) = row? {
                layer_meta.insert(lpk, (rating, ctag));
            }
        }
    }

    let mut variants_by_img_pk: HashMap<i64, Vec<CaptureOneVariantEntry>> = HashMap::new();
    if has_table(conn, "ZVARIANT") {
        let cols = table_columns(conn, "ZVARIANT")?;
        let idx_col = if cols.contains("ZINDEX") {
            "COALESCE(ZINDEX, 0)"
        } else {
            "0"
        };
        let uuid_col = if cols.contains("ZVARIANTUUID") {
            "ZVARIANTUUID"
        } else {
            "CAST(Z_PK AS TEXT)"
        };
        let img_col = if cols.contains("ZIMAGE") {
            "ZIMAGE"
        } else {
            "NULL"
        };
        let comb_col = if cols.contains("ZCOMBINEDSETTINGS") {
            "ZCOMBINEDSETTINGS"
        } else {
            "NULL"
        };
        let sql = format!(
            "SELECT Z_PK, {idx_col}, {uuid_col}, {img_col}, {comb_col}
             FROM ZVARIANT
             ORDER BY {idx_col} ASC, Z_PK ASC"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<i64>>(3)?,
                r.get::<_, Option<i64>>(4)?,
            ))
        })?;
        for row in rows {
            let (vpk, zindex, vuuid_opt, img_pk_opt, comb_pk_opt) = row?;
            let Some(img_pk) = img_pk_opt else {
                continue;
            };
            let vuuid = vuuid_opt.unwrap_or_else(|| format!("c1-var-{vpk}"));
            let (rating, ctag) = comb_pk_opt
                .and_then(|cpk| layer_meta.get(&cpk).copied())
                .or_else(|| layer_meta.get(&vpk).copied())
                .unwrap_or((0, 0));
            let geom = comb_pk_opt
                .and_then(|cpk| layer_geom.get(&cpk).cloned())
                .or_else(|| variant_to_geom.get(&vpk).cloned())
                .unwrap_or_default();

            let list = variants_by_img_pk.entry(img_pk).or_default();
            let pos = (list.len() as u32) + 1;
            let _ = zindex;
            list.push(CaptureOneVariantEntry {
                variant_uuid: vuuid,
                position: pos,
                rating,
                color_tag_index: ctag,
                color_label: index_to_colour(ctag),
                geometry: geom,
            });
        }
    }

    // 5. Read `ZIMAGE`
    let mut images = Vec::new();
    let mut pk_to_img_uuid: HashMap<i64, String> = HashMap::new();
    if has_table(conn, "ZIMAGE") {
        let cols = table_columns(conn, "ZIMAGE")?;
        let sel_expr = |col: &str, expr: &str, fallback: &str| -> String {
            if cols.contains(col) {
                expr.to_owned()
            } else {
                fallback.to_owned()
            }
        };
        let sel = |col: &str, fallback: &str| -> String { sel_expr(col, col, fallback) };
        let sql = format!(
            "SELECT Z_PK,
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {}
             FROM ZIMAGE
             ORDER BY Z_PK ASC",
            sel("ZIMAGEUUID", "CAST(Z_PK AS TEXT)"),
            sel("ZIMAGEFILENAME", "'unknown'"),
            sel("ZDISPLAYNAME", "NULL"),
            sel("ZIMAGELOCATION", "NULL"),
            sel_expr("ZISINSIDECATALOG", "COALESCE(ZISINSIDECATALOG, 0)", "0"),
            sel_expr("ZISTRASHED", "COALESCE(ZISTRASHED, 0)", "0"),
            sel("ZWIDTH", "NULL"),
            sel("ZHEIGHT", "NULL"),
            sel("ZEXP_DATE", "NULL"),
            sel("ZCAMERA_MAKE", "NULL"),
            sel("ZCAMERA_MODEL", "NULL"),
            sel("ZLENS", "NULL"),
            sel("ZISO", "NULL"),
            sel("ZORIENTATION", "NULL"),
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, Option<String>>(1)?,
                r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                r.get::<_, Option<String>>(3)?,
                r.get::<_, Option<i64>>(4)?,
                r.get::<_, i64>(5)? != 0,
                r.get::<_, i64>(6)? != 0,
                r.get::<_, Option<i64>>(7)?,
                r.get::<_, Option<i64>>(8)?,
                r.get::<_, Option<f64>>(9)?,
                r.get::<_, Option<String>>(10)?,
                r.get::<_, Option<String>>(11)?,
                r.get::<_, Option<String>>(12)?,
                r.get::<_, Option<f64>>(13)?,
                r.get::<_, Option<i32>>(14)?,
            ))
        })?;

        for row in rows {
            let (
                ipk,
                iuuid_opt,
                fname,
                dname,
                loc_pk_opt,
                inside_catalog,
                trashed,
                w_opt,
                h_opt,
                exp_date_opt,
                cam_make,
                cam_model,
                lens_model,
                iso_opt,
                img_ori_opt,
            ) = row?;

            let iuuid = iuuid_opt.unwrap_or_else(|| format!("c1-img-{ipk}"));
            let folder_base = if inside_catalog {
                loc_pk_opt
                    .and_then(|lpk| locations.get(&lpk).cloned())
                    .unwrap_or_else(|| root_dir.join("Originals"))
            } else {
                loc_pk_opt
                    .and_then(|lpk| locations.get(&lpk).cloned())
                    .unwrap_or_else(|| root_dir.to_path_buf())
            };
            let resolved_path = folder_base.join(&fname);

            let mut vars = variants_by_img_pk.remove(&ipk).unwrap_or_default();
            if vars.is_empty() {
                vars.push(CaptureOneVariantEntry {
                    variant_uuid: format!("{iuuid}-v1"),
                    position: 1,
                    rating: 0,
                    color_tag_index: 0,
                    color_label: ColourLabel::None,
                    geometry: CaptureOneGeometry {
                        orientation: img_ori_opt,
                        ..CaptureOneGeometry::default()
                    },
                });
            } else if let Some(ori) = img_ori_opt {
                for v in &mut vars {
                    if v.geometry.orientation.is_none() {
                        v.geometry.orientation = Some(ori);
                    }
                }
            }

            let capture_time_iso = exp_date_opt.and_then(c1_timestamp_to_iso);
            pk_to_img_uuid.insert(ipk, iuuid.clone());

            images.push(CaptureOneImageEntry {
                image_uuid: iuuid,
                file_name: fname,
                display_name: dname,
                resolved_path,
                width: w_opt.filter(|&x| x > 0).map(|x| x as u32),
                height: h_opt.filter(|&x| x > 0).map(|x| x as u32),
                trashed,
                capture_time_iso,
                camera_make: cam_make,
                camera_model: cam_model,
                lens_model,
                iso: iso_opt.filter(|&x| x > 0.0).map(|x| x.round() as u32),
                variants: vars,
            });
        }
    }

    // 6. Read `ZCOLLECTION` & `ZIMAGEINCOLLECTION`
    let mut col_members: HashMap<i64, Vec<String>> = HashMap::new();
    if has_table(conn, "ZIMAGEINCOLLECTION") {
        let cols = table_columns(conn, "ZIMAGEINCOLLECTION")?;
        if cols.contains("ZCOLLECTION") && cols.contains("ZIMAGE") {
            let mut stmt =
                conn.prepare("SELECT ZCOLLECTION, ZIMAGE FROM ZIMAGEINCOLLECTION ORDER BY Z_PK ASC")?;
            let rows = stmt.query_map([], |r| Ok((r.get::<_, Option<i64>>(0)?, r.get::<_, Option<i64>>(1)?)))?;
            for row in rows {
                if let (Some(cpk), Some(ipk)) = row? {
                    if let Some(iuuid) = pk_to_img_uuid.get(&ipk) {
                        col_members.entry(cpk).or_default().push(iuuid.clone());
                    }
                }
            }
        }
    }

    let mut collections = Vec::new();
    if has_table(conn, "ZCOLLECTION") {
        let cols = table_columns(conn, "ZCOLLECTION")?;
        let sel_expr = |col: &str, expr: &str, fallback: &str| -> String {
            if cols.contains(col) {
                expr.to_owned()
            } else {
                fallback.to_owned()
            }
        };
        let sel = |col: &str, fallback: &str| -> String { sel_expr(col, col, fallback) };
        let sql = format!(
            "SELECT Z_PK, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
             FROM ZCOLLECTION
             ORDER BY COALESCE({}, 0) ASC, Z_PK ASC",
            sel("ZUUID", "CAST(Z_PK AS TEXT)"),
            sel("ZNAME", "NULL"),
            sel("ZPARENT", "NULL"),
            sel_expr("ZCOLLECTIONINDEX", "COALESCE(ZCOLLECTIONINDEX, 0)", "0"),
            sel("ZFOLDERLOCATION", "NULL"),
            sel("ZALLIMAGESCOLLECTION", "NULL"),
            sel("ZLASTIMPORTSCOLLECTION", "NULL"),
            sel("ZLASTCAPTURESCOLLECTION", "NULL"),
            sel("ZTRASHCOLLECTION", "NULL"),
            sel("Z_ENT", "0"),
            sel("ZCOLLECTIONINDEX", "Z_PK"),
        );

        struct RawC1Col {
            pk: i64,
            uuid: String,
            name: Option<String>,
            parent_pk: Option<i64>,
            pos: i32,
            folder_loc_pk: Option<i64>,
            all_pk: Option<i64>,
            ri_pk: Option<i64>,
            rc_pk: Option<i64>,
            trash_pk: Option<i64>,
        }

        let mut stmt = conn.prepare(&sql)?;
        let raw_cols: Vec<RawC1Col> = stmt
            .query_map([], |r| {
                let _ent: i64 = r.get(10)?;
                Ok(RawC1Col {
                    pk: r.get(0)?,
                    uuid: r
                        .get::<_, Option<String>>(1)?
                        .unwrap_or_else(|| format!("c1-col-{}", r.get::<_, i64>(0).unwrap_or(0))),
                    name: r.get(2)?,
                    parent_pk: r.get(3)?,
                    pos: r.get::<_, i64>(4)? as i32,
                    folder_loc_pk: r.get(5)?,
                    all_pk: r.get(6)?,
                    ri_pk: r.get(7)?,
                    rc_pk: r.get(8)?,
                    trash_pk: r.get(9)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        let mut pk_to_uuid = HashMap::new();
        let mut system_pks = HashSet::new();
        if let Some(rc) = root_col_pk {
            system_pks.insert(rc);
        }
        let mut ri_pk_val: Option<i64> = None;

        for rc in &raw_cols {
            pk_to_uuid.insert(rc.pk, rc.uuid.clone());
            if rc.all_pk.is_some() || rc.ri_pk.is_some() || rc.trash_pk.is_some() {
                system_pks.insert(rc.pk);
                if let Some(p) = rc.all_pk {
                    system_pks.insert(p);
                }
                if let Some(p) = rc.ri_pk {
                    system_pks.insert(p);
                    ri_pk_val = Some(p);
                }
                if let Some(p) = rc.rc_pk {
                    system_pks.insert(p);
                }
                if let Some(p) = rc.trash_pk {
                    system_pks.insert(p);
                }
            }
        }

        for rc in raw_cols {
            if system_pks.contains(&rc.pk) {
                continue;
            }
            // Skip "Catalog" fixed row directly under root if it has no members and no folder
            if root_col_pk.is_some()
                && rc.parent_pk == root_col_pk
                && rc.name.as_deref() == Some("Catalog")
                && rc.folder_loc_pk.is_none()
                && !col_members.contains_key(&rc.pk)
            {
                continue;
            }

            let folder_path = rc.folder_loc_pk.and_then(|lpk| locations.get(&lpk).cloned());
            let kind = if folder_path.is_some() {
                CollectionKind::Folder
            } else {
                CollectionKind::Album
            };
            let display_name = rc
                .name
                .clone()
                .or_else(|| {
                    folder_path
                        .as_ref()
                        .and_then(|p| p.file_name())
                        .and_then(|s| s.to_str())
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| rc.uuid.clone());

            let parent_uuid = if ri_pk_val.is_some() && rc.parent_pk == ri_pk_val {
                Some(COL_RECENT_IMPORTS.to_owned())
            } else {
                rc.parent_pk
                    .filter(|ppk| !system_pks.contains(ppk))
                    .and_then(|ppk| pk_to_uuid.get(&ppk).cloned())
            };

            let members = col_members.remove(&rc.pk).unwrap_or_default();
            collections.push(CaptureOneCollectionEntry {
                uuid: rc.uuid,
                parent_uuid,
                name: display_name,
                kind,
                folder_path,
                position: rc.pos,
                image_uuids: members,
            });
        }
    }

    let variant_count: usize = images.iter().map(|i| i.variants.len()).sum();
    let probe = CaptureOneProbeResult {
        kind,
        name: name.to_owned(),
        document_uuid: doc_uuid,
        format_version,
        image_count: images.iter().filter(|i| !i.trashed).count(),
        variant_count,
        collection_count: collections.len(),
        supported: true,
    };

    Ok(CaptureOneSnapshot {
        probe,
        source_path: root_dir.to_path_buf(),
        db_file_path: db_path.to_path_buf(),
        collections,
        images,
    })
}

/// Scans a Capture One Session's folders (`Capture`, `Selects`, `Output`, etc.) strictly read-only,
/// skipping `CaptureOne/` and `Trash/` (`CaptureOneSource.sessionSkips`), and optionally merging
/// ratings/color tags/orientation from read-only `.cos` XML sidecars if present.
fn augment_session_snapshot_from_folders(
    session_root: &Path,
    snapshot: &mut CaptureOneSnapshot,
) -> Result<(), CaptureOneError> {
    let mut existing_norms: HashSet<String> = snapshot
        .images
        .iter()
        .map(|i| normalize_path_key(&i.resolved_path))
        .collect();

    let mut cos_index: HashMap<String, (u8, i32, CaptureOneGeometry)> = HashMap::new();
    let settings_root = session_root.join("CaptureOne");
    if settings_root.is_dir() {
        index_cos_sidecars_read_only(&settings_root, &mut cos_index);
    }

    let mut files = Vec::new();
    collect_supported_files(session_root, true, CAPTURE_ONE_SESSION_SKIPS, &mut files)?;

    for file_path in files {
        let norm = normalize_path_key(&file_path);
        if !existing_norms.insert(norm) {
            continue;
        }
        let fname = file_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_owned();
        let meta = extract_image_metadata(&file_path);
        let iuuid = deterministic_path_uuid(&file_path);
        let (rating, ctag, geom) = cos_index
            .get(&fname.to_lowercase())
            .cloned()
            .unwrap_or_else(|| {
                (
                    0,
                    0,
                    CaptureOneGeometry {
                        orientation: meta.orientation.map(i32::from),
                        ..CaptureOneGeometry::default()
                    },
                )
            });

        snapshot.images.push(CaptureOneImageEntry {
            image_uuid: iuuid.clone(),
            file_name: fname,
            display_name: None,
            resolved_path: file_path.clone(),
            width: meta.width,
            height: meta.height,
            trashed: false,
            capture_time_iso: meta.capture_time_iso,
            camera_make: meta.camera_make,
            camera_model: meta.camera_model,
            lens_model: meta.lens_model,
            iso: meta.iso,
            variants: vec![CaptureOneVariantEntry {
                variant_uuid: format!("{iuuid}-v1"),
                position: 1,
                rating,
                color_tag_index: ctag,
                color_label: index_to_colour(ctag),
                geometry: geom,
            }],
        });
    }

    // Populate session role collections (`Capture`, `Selects`, `Output`) if present on disk.
    for (idx, sub) in ["Capture", "Selects", "Output"].iter().enumerate() {
        let sub_dir = session_root.join(sub);
        if sub_dir.is_dir() {
            let prefix = format!("{}\\", normalize_path_key(&sub_dir));
            let members: Vec<String> = snapshot
                .images
                .iter()
                .filter(|img| normalize_path_key(&img.resolved_path).starts_with(&prefix))
                .map(|img| img.image_uuid.clone())
                .collect();
            let col_uuid = format!("c1-session-{}", sub.to_ascii_lowercase());
            if !snapshot.collections.iter().any(|c| c.uuid == col_uuid) {
                snapshot.collections.push(CaptureOneCollectionEntry {
                    uuid: col_uuid,
                    parent_uuid: None,
                    name: (*sub).to_owned(),
                    kind: CollectionKind::Folder,
                    folder_path: Some(sub_dir),
                    position: (idx as i32) + 1,
                    image_uuids: members,
                });
            }
        }
    }

    snapshot.probe.image_count = snapshot.images.iter().filter(|i| !i.trashed).count();
    snapshot.probe.variant_count = snapshot.images.iter().map(|i| i.variants.len()).sum();
    snapshot.probe.collection_count = snapshot.collections.len();
    Ok(())
}

/// Read-only scan of Capture One `.cos` XML sidecars for rating/color tag/orientation/crop when opening a `.cosessiondb`.
fn index_cos_sidecars_read_only(
    dir: &Path,
    out: &mut HashMap<String, (u8, i32, CaptureOneGeometry)>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            index_cos_sidecars_read_only(&p, out);
        } else if p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cos"))
        {
            let Some(stem) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let Ok(xml) = std::fs::read_to_string(&p) else {
                continue;
            };
            let rating = extract_cos_kv(&xml, "Rating")
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0)
                .clamp(0, 5) as u8;
            let ctag = extract_cos_kv(&xml, "ColorTagIndex")
                .or_else(|| extract_cos_kv(&xml, "ColorTag"))
                .and_then(|v| v.parse::<i32>().ok())
                .unwrap_or(0)
                .clamp(0, 7);
            let ori = extract_cos_kv(&xml, "Orientation").and_then(|v| v.parse::<i32>().ok());
            let rot = extract_cos_kv(&xml, "Rotation")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            out.insert(
                stem.to_lowercase(),
                (
                    rating,
                    ctag,
                    CaptureOneGeometry {
                        orientation: ori,
                        rotation_deg: rot,
                        flip: 0,
                        crop_rect: None,
                    },
                ),
            );
        }
    }
}

fn extract_cos_kv<'a>(xml: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("K=\"{key}\"");
    let pos = xml.find(&needle)?;
    let tail = &xml[pos + needle.len()..];
    let v_start = tail.find("V=\"")? + 3;
    let rest = &tail[v_start..];
    let v_end = rest.find('"')?;
    Some(&rest[..v_end])
}

/// Links a Capture One `.cocatalog` or `.cosessiondb` into a read-only local mirror `.spkcatalog`
/// under `<mirror_store_dir>/<doc_uuid>.spkcatalog`, preserving SpektraLab overrides & `FrameEdit`s!
pub fn link_capture_one_into_mirror(
    c1_path: &Path,
    mirror_store_dir: &Path,
    source_id_override: Option<String>,
) -> Result<(CatalogDatabase, CaptureOneSyncStats), CaptureOneError> {
    let snapshot = read_capture_one_snapshot(c1_path)?;
    let mirror_dir = mirror_store_dir.join(format!("{}.spkcatalog", snapshot.probe.document_uuid));
    std::fs::create_dir_all(mirror_dir.join("Cache").join("Previews"))?;
    let db_path = mirror_dir.join("Library.spkdb");

    let source_kind = match snapshot.probe.kind {
        CaptureOneKind::Catalog => SourceKind::CaptureOneCatalog,
        CaptureOneKind::Session => SourceKind::CaptureOneSession,
    };
    let source_id = source_id_override.unwrap_or_else(|| snapshot.probe.document_uuid.clone());
    let db = CatalogDatabase::open_backing_store(
        source_id,
        snapshot.probe.name.clone(),
        source_kind,
        snapshot.source_path.clone(),
        db_path,
        true,
    )?;

    let stats = apply_snapshot_to_database(&db, &snapshot, true)?;
    Ok((db, stats))
}

/// Copies a Capture One `.cocatalog` / `.cosessiondb` into a new writable SpektraLab `.spkcatalog`
/// (*Copy to SpektraLab Catalog…*, `MAC-LIBRARY-DATA.md` §2h).
pub fn copy_capture_one_to_catalog(
    c1_path: &Path,
    dest_catalog_dir: &Path,
) -> Result<(CatalogDatabase, CaptureOneSyncStats), CaptureOneError> {
    let snapshot = read_capture_one_snapshot(c1_path)?;
    let catalog = CatalogDatabase::create_or_open_catalog(dest_catalog_dir, None)?;
    catalog.set_meta(
        "copied_from_path",
        &snapshot.source_path.to_string_lossy(),
    )?;
    if let Some(ref fmt) = snapshot.probe.format_version {
        catalog.set_meta("copied_from_format", fmt)?;
    }
    catalog.set_meta("copied_at_ms", &now_ms().to_string())?;

    let stats = apply_snapshot_to_database(&catalog, &snapshot, false)?;
    Ok((catalog, stats))
}

/// Incrementally updates a copied `.spkcatalog` (or mirror) from its Capture One source (*Update from Capture One*).
/// Local SpektraLab rating/color overrides and `FrameEdit`s ALWAYS win on conflict!
pub fn update_catalog_from_capture_one(
    catalog: &CatalogDatabase,
    c1_path_override: Option<&Path>,
) -> Result<CaptureOneSyncStats, CaptureOneError> {
    let target_path = match c1_path_override {
        Some(p) => p.to_path_buf(),
        None => {
            if let Some(stored) = catalog.get_meta("copied_from_path")? {
                PathBuf::from(stored)
            } else {
                catalog.root_path().to_path_buf()
            }
        }
    };
    let snapshot = read_capture_one_snapshot(&target_path)?;
    catalog.set_meta("updated_at_ms", &now_ms().to_string())?;
    let mark_c1 = catalog.is_read_only();
    apply_snapshot_to_database(catalog, &snapshot, mark_c1)
}

fn apply_snapshot_to_database(
    db: &CatalogDatabase,
    snapshot: &CaptureOneSnapshot,
    mark_variants_read_only: bool,
) -> Result<CaptureOneSyncStats, CaptureOneError> {
    let now = now_ms();
    let mut stats = CaptureOneSyncStats::default();

    db.with_raw_conn(|conn| {
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        for img in &snapshot.images {
            let norm = normalize_path_key(&img.resolved_path);
            let file_kind = ImageFileKind::classify_path(&img.resolved_path)
                .unwrap_or(ImageFileKind::Raster);
            let fsize = std::fs::metadata(&img.resolved_path)
                .map(|m| m.len())
                .unwrap_or(0);
            let offline = !img.resolved_path.exists();
            let first_geom = img.variants.first().map(|v| &v.geometry);
            let c1_ori = first_geom.and_then(|g| g.orientation);
            let c1_crop_json = first_geom
                .and_then(|g| serde_json::to_string(g).ok());

            let existing_id: Option<String> = tx
                .query_row(
                    "SELECT id FROM images WHERE id = ?1 OR norm_path = ?2 LIMIT 1",
                    params![img.image_uuid, norm],
                    |r| r.get(0),
                )
                .optional()?;

            let img_id = match existing_id {
                None => {
                    tx.execute(
                        "INSERT INTO images (
                            id, path, norm_path, file_name, file_kind, file_size,
                            width, height, capture_time_iso, imported_at_ms, added_at_ms,
                            camera_make, camera_model, lens_model, iso,
                            trashed, removed, offline, described, from_capture_one,
                            c1_orientation, c1_crop_json
                         ) VALUES (
                            ?1, ?2, ?3, ?4, ?5, ?6,
                            ?7, ?8, ?9, ?10, ?11,
                            ?12, ?13, ?14, ?15,
                            ?16, 0, ?17, 1, 1,
                            ?18, ?19
                         )",
                        params![
                            img.image_uuid,
                            img.resolved_path.to_string_lossy().to_string(),
                            norm,
                            img.file_name,
                            file_kind.as_str(),
                            fsize as i64,
                            img.width,
                            img.height,
                            img.capture_time_iso,
                            now,
                            now,
                            img.camera_make,
                            img.camera_model,
                            img.lens_model,
                            img.iso,
                            i32::from(img.trashed),
                            i32::from(offline),
                            c1_ori,
                            c1_crop_json,
                        ],
                    )?;
                    stats.added_images += 1;
                    img.image_uuid.clone()
                }
                Some(eid) => {
                    tx.execute(
                        "UPDATE images
                         SET path = ?1, norm_path = ?2, file_name = ?3, file_size = ?4,
                             width = COALESCE(?5, width), height = COALESCE(?6, height),
                             capture_time_iso = COALESCE(?7, capture_time_iso),
                             camera_make = COALESCE(?8, camera_make),
                             camera_model = COALESCE(?9, camera_model),
                             lens_model = COALESCE(?10, lens_model),
                             iso = COALESCE(?11, iso),
                             trashed = ?12, offline = ?13,
                             c1_orientation = ?14, c1_crop_json = ?15
                         WHERE id = ?16",
                        params![
                            img.resolved_path.to_string_lossy().to_string(),
                            norm,
                            img.file_name,
                            fsize as i64,
                            img.width,
                            img.height,
                            img.capture_time_iso,
                            img.camera_make,
                            img.camera_model,
                            img.lens_model,
                            img.iso,
                            i32::from(img.trashed),
                            i32::from(offline),
                            c1_ori,
                            c1_crop_json,
                            eid,
                        ],
                    )?;
                    stats.updated_images += 1;
                    eid
                }
            };

            let default_edit = default_edit_for_file_kind(file_kind);
            let default_edit_json = serde_json::to_string(&default_edit)?;

            for var in &img.variants {
                let existing_var: Option<(Option<i32>, Option<i32>, i32)> = tx
                    .query_row(
                        "SELECT local_rating_override, local_color_override, has_edit
                         FROM variants WHERE id = ?1",
                        params![var.variant_uuid],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )
                    .optional()?;

                match existing_var {
                    None => {
                        tx.execute(
                            "INSERT INTO variants (
                                id, image_id, position, rating, color_tag,
                                c1_rating, c1_color_tag,
                                film_stock, paper_stock, edit_json, edit_revision, has_edit,
                                from_capture_one, keywords_json
                             ) VALUES (
                                ?1, ?2, ?3, ?4, ?5,
                                ?4, ?5,
                                ?6, ?7, ?8, 0, 0,
                                ?9, '[]'
                             )",
                            params![
                                var.variant_uuid,
                                img_id,
                                var.position,
                                i32::from(var.rating),
                                colour_to_index(var.color_label),
                                default_edit.film_stock,
                                Some(default_edit.print_stock.clone()),
                                default_edit_json,
                                i32::from(mark_variants_read_only),
                            ],
                        )?;
                    }
                    Some((loc_rating, loc_color, has_edit)) => {
                        if loc_rating.is_some() || loc_color.is_some() || has_edit != 0 {
                            stats.conflicts_kept_spektralab += 1;
                        }
                        let effective_rating = loc_rating.unwrap_or(i32::from(var.rating));
                        let effective_color =
                            loc_color.unwrap_or_else(|| colour_to_index(var.color_label));
                        tx.execute(
                            "UPDATE variants
                             SET position = ?1,
                                 c1_rating = ?2,
                                 c1_color_tag = ?3,
                                 rating = ?4,
                                 color_tag = ?5
                             WHERE id = ?6",
                            params![
                                var.position,
                                i32::from(var.rating),
                                colour_to_index(var.color_label),
                                effective_rating,
                                effective_color,
                                var.variant_uuid,
                            ],
                        )?;
                    }
                }
            }
        }

        // Sync Capture One collections and album memberships.
        for col in &snapshot.collections {
            let kind_str = match col.kind {
                CollectionKind::Project => "project",
                CollectionKind::Group => "group",
                CollectionKind::Folder => "folder",
                _ => "album",
            };
            let editable = i32::from(!mark_variants_read_only);
            tx.execute(
                "INSERT INTO collections (
                    id, parent_id, name, kind, position, origin, editable, folder_path, created_at_ms
                 ) VALUES (?1, ?2, ?3, ?4, ?5, 'capture_one', ?6, ?7, ?8)
                 ON CONFLICT(id) DO UPDATE SET
                    parent_id = excluded.parent_id,
                    name = excluded.name,
                    position = excluded.position,
                    folder_path = excluded.folder_path",
                params![
                    col.uuid,
                    col.parent_uuid,
                    col.name,
                    kind_str,
                    col.position,
                    editable,
                    col.folder_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().to_string()),
                    now,
                ],
            )?;
            for img_uuid in &col.image_uuids {
                let exists: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM images WHERE id = ?1)",
                    params![img_uuid],
                    |r| r.get(0),
                )?;
                if exists {
                    tx.execute(
                        "INSERT OR IGNORE INTO collection_images (collection_id, image_id, added_at_ms)
                         VALUES (?1, ?2, ?3)",
                        params![col.uuid, img_uuid, now],
                    )?;
                }
            }
            stats.synced_collections += 1;
        }

        tx.commit()?;
        Ok(())
    })?;

    Ok(stats)
}

fn resolve_c1_location(
    catalog_root: &Path,
    win_root: Option<&str>,
    mac_root: Option<&str>,
    volume: Option<&str>,
    rel_path: &str,
    is_relative: bool,
) -> PathBuf {
    let clean_rel = rel_path.trim_matches(['\\', '/']);
    if is_relative {
        let inside = catalog_root.join("Originals").join(clean_rel);
        if inside.exists() || clean_rel.is_empty() {
            return inside;
        }
        return catalog_root.join(clean_rel);
    }

    // Check if `rel_path` itself already starts with a Windows drive prefix (`E:\...` or `E:/...`,
    // which happens when `variant_c1_fixture.py` runs on Windows and stores `os.path.realpath(photos)[1:]`
    // -> `:\...\Photos` or `E:\...\Photos`).
    let bytes = rel_path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return PathBuf::from(rel_path);
    }
    if bytes.starts_with(b":\\") || bytes.starts_with(b":/") {
        // Recover drive letter from `catalog_root` if `ph[1:]` stripped `'E'` on Windows!
        let root_str = catalog_root.to_string_lossy();
        if let Some(drive_ch) = root_str.chars().next().filter(char::is_ascii_alphabetic) {
            return PathBuf::from(format!("{drive_ch}{rel_path}"));
        }
    }

    if let Some(wr) = win_root.filter(|s| !s.is_empty()) {
        let base = if wr.ends_with(['\\', '/']) {
            PathBuf::from(wr)
        } else if wr.len() == 2 && wr.ends_with(':') {
            PathBuf::from(format!("{wr}\\"))
        } else {
            PathBuf::from(wr)
        };
        return if clean_rel.is_empty() {
            base
        } else {
            base.join(clean_rel)
        };
    }

    if let Some(vol) = volume.filter(|s| !s.is_empty() && *s != "/") {
        if vol.len() >= 2 && vol.as_bytes()[1] == b':' {
            let base = PathBuf::from(format!("{}\\", vol.trim_end_matches(['\\', '/'])));
            return if clean_rel.is_empty() {
                base
            } else {
                base.join(clean_rel)
            };
        }
    }

    if let Some(mr) = mac_root.filter(|s| !s.is_empty()) {
        if mr == "/" {
            return PathBuf::from(format!("/{clean_rel}"));
        }
        return PathBuf::from(mr).join(clean_rel);
    }

    PathBuf::from(rel_path)
}

fn c1_timestamp_to_iso(raw_ts: f64) -> Option<String> {
    if !raw_ts.is_finite() || raw_ts <= 0.0 {
        return None;
    }
    let unix_secs = if raw_ts < 1_000_000_000.0 {
        (raw_ts.round() as i64) + COREDATA_EPOCH_OFFSET_SECS
    } else {
        raw_ts.round() as i64
    };
    let ms = unix_secs.saturating_mul(1000);
    let (_, _, dt_hm) = format_utc_timestamp(ms);
    let sec_part = (unix_secs.rem_euclid(60)) as u32;
    Some(format!(
        "{}T{}:{sec_part:02}",
        &dt_hm[0..10],
        &dt_hm[11..16]
    ))
}

fn deterministic_path_uuid(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let norm = normalize_path_key(path);
    let digest = Sha256::digest(norm.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    Uuid::from_bytes(bytes).to_string()
}

fn extract_uuid_from_text(text: &str) -> Option<String> {
    for token in text.split(|c: char| !c.is_ascii_hexdigit() && c != '-') {
        if token.len() == 36 && Uuid::parse_str(token).is_ok() {
            return Some(token.to_owned());
        }
    }
    None
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod snapshot_safety_tests {
    use super::*;

    #[test]
    fn unreadable_wal_is_reported_instead_of_importing_stale_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("source.sqlite");
        Connection::open(&db).unwrap().execute_batch("CREATE TABLE images(id INTEGER);").unwrap();
        // A directory deterministically fails a WAL byte-copy, including when run as administrator.
        std::fs::create_dir(dir.path().join("source.sqlite-wal")).unwrap();
        assert!(matches!(open_isolated_temp_snapshot(&db), Err(CaptureOneError::SourceBusy(_))));
    }
}
