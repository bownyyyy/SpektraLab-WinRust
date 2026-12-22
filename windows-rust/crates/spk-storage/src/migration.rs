//! Non-destructive legacy `SpektraLab-WinRust Library -> .spkcatalog` migration engine (`MacLibraryMove` / `MacLibraryMovePage` parity).
//!
//! Converts legacy in-app `library.json` stores (`Originals/` + linked folders + favourites + import batches)
//! into a user-placed `.spkcatalog` strictly by reference (never moving, copying, or deleting source files),
//! persisting completion state in `MacLibrary/moved.json`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use spk_contracts::model::{CollectionKind, FrameEdit};
use spk_contracts::SpkError;

use crate::catalog_db::{
    format_utc_timestamp, normalize_path_key, CatalogDatabase, CatalogError, ImportMode,
};

pub const MIGRATION_CHUNK_SIZE: usize = 200;

/// Legacy frame entry read from `library.json` (`LibraryFrame` in 1.x / early 2.x).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyFrameEntry {
    pub id: Uuid,
    pub file_path: Option<PathBuf>,
    #[serde(default)]
    pub imported_at_ms: i64,
    #[serde(default)]
    pub is_favourite: bool,
    #[serde(default)]
    pub is_demo: bool,
    #[serde(default)]
    pub is_composite: bool,
    #[serde(default)]
    pub copied_in_originals: bool,
    #[serde(default)]
    pub edit: Option<FrameEdit>,
}

/// Legacy `library.json` manifest shape.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LegacyLibraryManifest {
    #[serde(default)]
    pub frames: Vec<LegacyFrameEntry>,
    #[serde(default)]
    pub linked_folders: Vec<PathBuf>,
}

/// Summary statistics presented on the left column of `LibraryMigrationCover` (`MacLibraryMovePage.swift`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationPreviewSummary {
    pub candidate_pictures: usize,
    pub recent_import_batches: usize,
    pub favourites: usize,
    pub copied_in_originals: usize,
    pub linked_folders: usize,
    pub suggested_destination: PathBuf,
}

/// Result of a completed legacy library migration (`MacLibraryMove.Outcome`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MigrationOutcome {
    pub catalog_path: PathBuf,
    pub source_id: String,
    pub moved: usize,
    pub left_out: BTreeMap<String, String>,
    pub imports: usize,
    pub favourites: usize,
    pub folders: usize,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MigrationMoveRecord {
    pub catalog: String,
    pub source: String,
    pub at_ms: i64,
    pub frames: Vec<Uuid>,
    pub left: BTreeMap<String, String>,
    pub imports: usize,
    pub favourites: usize,
    pub folders: usize,
}

/// Persisted `MacLibrary/moved.json` (`MacLibraryMove.Record`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MigrationRecord {
    pub version: u32,
    #[serde(default)]
    pub moves: Vec<MigrationMoveRecord>,
    #[serde(default)]
    pub in_catalog: BTreeSet<Uuid>,
}

impl Default for MigrationRecord {
    fn default() -> Self {
        Self {
            version: 1,
            moves: Vec::new(),
            in_catalog: BTreeSet::new(),
        }
    }
}

impl MigrationRecord {
    pub fn known_ids(&self) -> BTreeSet<Uuid> {
        let mut set = self.in_catalog.clone();
        for mv in &self.moves {
            set.extend(mv.frames.iter().copied());
        }
        set
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MigrationPhase {
    Idle,
    Offered(MigrationPreviewSummary),
    Done(MigrationOutcome),
    Failed(String),
}

/// Stateful controller & executor for one-time legacy `SpektraLab-WinRust Library -> .spkcatalog` migration.
#[derive(Debug)]
pub struct LegacyLibraryMigrator {
    app_data_root: PathBuf,
    default_pictures_dir: PathBuf,
    put_off_this_session: bool,
    destination: PathBuf,
    phase: MigrationPhase,
}

impl LegacyLibraryMigrator {
    pub fn new(app_data_root: impl Into<PathBuf>, default_pictures_dir: impl Into<PathBuf>) -> Self {
        let app_data_root = app_data_root.into();
        let default_pictures_dir = default_pictures_dir.into();
        let destination = free_catalog_path(&default_pictures_dir, "SpektraLab-WinRust Library");
        Self {
            app_data_root,
            default_pictures_dir,
            put_off_this_session: false,
            destination,
            phase: MigrationPhase::Idle,
        }
    }

    pub fn record_path(&self) -> PathBuf {
        self.app_data_root.join("MacLibrary").join("moved.json")
    }

    pub fn legacy_manifest_path(&self) -> PathBuf {
        self.app_data_root.join("library.json")
    }

    pub fn phase(&self) -> &MigrationPhase {
        &self.phase
    }

    pub fn destination(&self) -> &Path {
        &self.destination
    }

    pub fn set_destination(&mut self, dest: impl Into<PathBuf>) {
        let p = dest.into();
        self.destination = ensure_spkcatalog_extension(&p);
    }

    /// Defers the migration prompt for the remainder of the current session (`Esc` = *Not Now*).
    pub fn not_now(&mut self) {
        self.put_off_this_session = true;
        self.phase = MigrationPhase::Idle;
    }

    /// Re-enables the migration prompt (`Settings › Library › Move into a Catalog…`).
    pub fn offer_again(&mut self, manifest: &LegacyLibraryManifest) -> &MigrationPhase {
        self.put_off_this_session = false;
        self.evaluate(manifest)
    }

    /// Selects a fresh non-colliding `.spkcatalog` destination after a failure (`retry`).
    pub fn retry_destination(&mut self, manifest: &LegacyLibraryManifest) -> &MigrationPhase {
        let parent = self
            .destination
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.default_pictures_dir.clone());
        let stem = self
            .destination
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("SpektraLab-WinRust Library");
        self.destination = free_catalog_path(&parent, stem);
        self.evaluate(manifest)
    }

    /// Reads `MacLibrary/moved.json`, setting aside unreadable files as `moved.unreadable-<ms>.json`.
    pub fn read_record(&self) -> MigrationRecord {
        let path = self.record_path();
        let Ok(bytes) = std::fs::read(&path) else {
            return MigrationRecord::default();
        };
        match serde_json::from_slice::<MigrationRecord>(&bytes) {
            Ok(rec) if rec.version == 1 => rec,
            _ => {
                let aside = path.with_file_name(format!("moved.unreadable-{}.json", now_ms()));
                let _ = std::fs::rename(&path, aside);
                MigrationRecord::default()
            }
        }
    }

    pub fn write_record(&self, record: &MigrationRecord) -> Result<(), SpkError> {
        let path = self.record_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_file_name(format!(".moved.tmp-{}.json", Uuid::new_v4()));
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|e| SpkError::Storage(format!("Encode moved.json failed: {e}")))?;
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    /// Marks newly created catalog frames as already belonging to a catalog (`noteInCatalog`).
    pub fn note_in_catalog(&self, ids: &[Uuid]) -> Result<(), SpkError> {
        if ids.is_empty() {
            return Ok(());
        }
        let mut rec = self.read_record();
        let before = rec.in_catalog.len();
        rec.in_catalog.extend(ids.iter().copied());
        if rec.in_catalog.len() != before {
            self.write_record(&rec)?;
        }
        Ok(())
    }

    /// Loads `library.json` from `<app_data_root>/library.json` if present.
    pub fn load_disk_manifest(&self) -> Result<LegacyLibraryManifest, SpkError> {
        let path = self.legacy_manifest_path();
        if !path.is_file() {
            return Ok(LegacyLibraryManifest::default());
        }
        let text = std::fs::read_to_string(&path)?;
        serde_json::from_str(&text)
            .map_err(|e| SpkError::Storage(format!("Invalid legacy library.json: {e}")))
    }

    /// Filters un-migrated candidate frames (`!is_demo && !is_composite && file_path.is_some()`).
    pub fn candidate_frames<'a>(
        &self,
        manifest: &'a LegacyLibraryManifest,
    ) -> Vec<&'a LegacyFrameEntry> {
        let known = self.read_record().known_ids();
        manifest
            .frames
            .iter()
            .filter(|f| {
                !f.is_demo && !f.is_composite && f.file_path.is_some() && !known.contains(&f.id)
            })
            .collect()
    }

    /// Evaluates whether the migration cover should be offered.
    pub fn evaluate(&mut self, manifest: &LegacyLibraryManifest) -> &MigrationPhase {
        let cands = self.candidate_frames(manifest);
        if cands.is_empty() || self.put_off_this_session {
            self.phase = MigrationPhase::Idle;
            return &self.phase;
        }
        let minutes: BTreeSet<i64> = cands.iter().map(|f| f.imported_at_ms / 60_000).collect();
        let favourites = cands.iter().filter(|f| f.is_favourite).count();
        let copied_in = cands.iter().filter(|f| f.copied_in_originals).count();
        let summary = MigrationPreviewSummary {
            candidate_pictures: cands.len(),
            recent_import_batches: minutes.len(),
            favourites,
            copied_in_originals: copied_in,
            linked_folders: manifest.linked_folders.len(),
            suggested_destination: self.destination.clone(),
        };
        self.phase = MigrationPhase::Offered(summary);
        &self.phase
    }

    /// Executes the non-destructive migration into `self.destination`, returning both the opened
    /// [`CatalogDatabase`] and the [`MigrationOutcome`]. Source files are strictly referenced in-place!
    pub fn run_migration(
        &mut self,
        manifest: &LegacyLibraryManifest,
    ) -> Result<(CatalogDatabase, MigrationOutcome), CatalogError> {
        let started = Instant::now();
        let cands = self.candidate_frames(manifest);
        let catalog_dir = ensure_spkcatalog_extension(&self.destination);
        let catalog = CatalogDatabase::create_or_open_catalog(&catalog_dir, None)?;

        let mut by_minute: BTreeMap<i64, Vec<&LegacyFrameEntry>> = BTreeMap::new();
        for f in &cands {
            by_minute
                .entry(f.imported_at_ms / 60_000)
                .or_default()
                .push(*f);
        }

        let mut moved_count = 0usize;
        let mut imports_count = 0usize;
        let mut left_out: BTreeMap<String, String> = BTreeMap::new();
        let mut frame_to_catalog_img: BTreeMap<Uuid, String> = BTreeMap::new();

        for (minute, group) in by_minute {
            let batch_ms = minute.saturating_mul(60_000);
            let (_, _, import_label) = format_utc_timestamp(batch_ms);
            let mut batch_album_id: Option<String> = None;

            for chunk in group.chunks(MIGRATION_CHUNK_SIZE) {
                let mut valid_paths = Vec::new();
                let mut norm_to_legacy: BTreeMap<String, Vec<&LegacyFrameEntry>> = BTreeMap::new();

                for entry in chunk {
                    match entry.file_path.as_ref() {
                        Some(p) if p.is_file() => {
                            let norm = normalize_path_key(p);
                            norm_to_legacy.entry(norm).or_default().push(*entry);
                            valid_paths.push(p.clone());
                        }
                        Some(p) => {
                            left_out.insert(
                                entry.id.to_string(),
                                format!("File missing at {}", p.display()),
                            );
                        }
                        None => {
                            left_out.insert(entry.id.to_string(), "No file path".to_owned());
                        }
                    }
                }

                if valid_paths.is_empty() {
                    continue;
                }

                let imp = catalog.import_paths(
                    &valid_paths,
                    Some(ImportMode::Reference),
                    false,
                    Some(&import_label),
                )?;
                if batch_album_id.is_none() && imp.recent_import_collection_id.is_some() {
                    batch_album_id = imp.recent_import_collection_id.clone();
                    imports_count += 1;
                }

                for (added_img_id, stored_path) in
                    imp.added_image_ids.iter().zip(imp.stored_paths.iter())
                {
                    let norm = normalize_path_key(stored_path);
                    if let Some(legacy_list) = norm_to_legacy.get(&norm) {
                        for leg in legacy_list {
                            frame_to_catalog_img.insert(leg.id, added_img_id.clone());
                            if let Some(ref edit) = leg.edit {
                                let _ = catalog.save_edit_with_revision(added_img_id, edit, None)?;
                            }
                        }
                    }
                }
            }
        }

        moved_count += frame_to_catalog_img.len();

        // Create "Favourites" album for starred legacy frames.
        let fav_img_ids: Vec<String> = cands
            .iter()
            .filter(|f| f.is_favourite)
            .filter_map(|f| frame_to_catalog_img.get(&f.id).cloned())
            .collect();
        let mut fav_count = 0usize;
        if !fav_img_ids.is_empty() {
            let fav_col =
                catalog.create_user_collection("Favourites", CollectionKind::Album, None)?;
            fav_count = catalog.add_images_to_collection(&fav_col.id, &fav_img_ids)?;
        }

        // Attach legacy linked folders as watched folders.
        let mut folders_count = 0usize;
        for lf in &manifest.linked_folders {
            if lf.is_dir() && catalog.add_watched_folder(lf, true, &[]).is_ok() {
                folders_count += 1;
            }
        }

        // Persist `MacLibrary/moved.json` BEFORE transitioning to Done so restarts never re-offer!
        let mut record = self.read_record();
        record.moves.push(MigrationMoveRecord {
            catalog: catalog.root_path().to_string_lossy().to_string(),
            source: catalog.source_id().to_owned(),
            at_ms: now_ms(),
            frames: cands.iter().map(|f| f.id).collect(),
            left: left_out.clone(),
            imports: imports_count,
            favourites: fav_count,
            folders: folders_count,
        });
        let _ = self.write_record(&record);

        let outcome = MigrationOutcome {
            catalog_path: catalog.root_path().to_path_buf(),
            source_id: catalog.source_id().to_owned(),
            moved: moved_count,
            left_out,
            imports: imports_count,
            favourites: fav_count,
            folders: folders_count,
            elapsed_secs: started.elapsed().as_secs_f64(),
        };
        self.phase = MigrationPhase::Done(outcome.clone());
        Ok((catalog, outcome))
    }
}

pub fn ensure_spkcatalog_extension(p: &Path) -> PathBuf {
    if p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("spkcatalog"))
    {
        p.to_path_buf()
    } else {
        let mut os = p.as_os_str().to_os_string();
        os.push(".spkcatalog");
        PathBuf::from(os)
    }
}

pub fn free_catalog_path(folder: &Path, base_name: &str) -> PathBuf {
    let first = folder.join(format!("{base_name}.spkcatalog"));
    if !first.exists() {
        return first;
    }
    for n in 2u32..10_000 {
        let candidate = folder.join(format!("{base_name} {n}.spkcatalog"));
        if !candidate.exists() {
            return candidate;
        }
    }
    folder.join(format!("{base_name}-{}.spkcatalog", Uuid::new_v4()))
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
