//! `spk-storage` (Worker 4) — SQLite `.spkcatalog` & `.spksession` engine, Linked Folders,
//! read-only Capture One `.cocatalogdb`/`.cosessiondb` reader, 256-step SQLite Edit History,
//! `SettingsClipboard`, Presets/Recipes/Managed LUTs/Watermarks stores, 3-tier LRU `Storage`,
//! and Windows Named-Pipe `AgentServer` + `CLI`/`MCP` JSON-RPC 2.0 Handler.

pub mod agent_pipe;
pub mod capture_one;
pub mod catalog_db;
pub mod history;
pub mod lru_cache;
pub mod migration;
pub mod presets_luts;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use parking_lot::{Mutex, RwLock};
use uuid::Uuid;

use spk_contracts::catalog::StockCatalog;
use spk_contracts::model::{
    CollectionKind, CollectionNode, ColourLabel, ExportRecipe, FacetFilter, FrameEdit,
    HistoryEntry, ImageRecord, PrintRecipe, SourceKind, SourceSummary, MAX_HISTORY_STEPS,
};
use spk_contracts::traits::StorageService;
use spk_contracts::{AssetLocator, SpkError};

use crate::agent_pipe::{AgentDispatcher, AgentPipeClient, AgentServer, McpServer};
use crate::capture_one::{
    copy_capture_one_to_catalog, detect_capture_one_kind, link_capture_one_into_mirror,
    update_catalog_from_capture_one, CaptureOneSyncStats, CAPTURE_ONE_SESSION_SKIPS,
};
use crate::catalog_db::{
    normalize_path_key, split_source_and_image, CatalogDatabase, CatalogError, ExtendedImageQuery,
    FolderSyncReport, ImportMode, ImportReport, MacFacets, PersistedSourceEntry,
    PersistedSourcesManifest, SessionFolderRole, VariantDetail, WatchedFolder,
};
use crate::history::{FrameHistoryView, HistoryStepSnapshot, SQLiteEditHistoryStore};
use crate::lru_cache::LruDiskCache;
use crate::migration::{LegacyLibraryManifest, LegacyLibraryMigrator, MigrationOutcome};
use crate::presets_luts::{
    atomic_write_bytes, CombinationStore, EditPresetStore, LutStore, SettingsClipboard,
    WatermarkStore,
};

// ============================================================================
// Slice 0 Stub (Retained Intact for Sibling Crate Compatibility)
// ============================================================================

#[derive(Debug, Default)]
pub struct StubStorageService {
    edits: Mutex<HashMap<String, FrameEdit>>,
    history: Mutex<HashMap<String, Vec<HistoryEntry>>>,
}

impl StubStorageService {
    pub fn new() -> Self {
        Self::default()
    }
}

impl StorageService for StubStorageService {
    fn list_sources(&self) -> Result<Vec<SourceSummary>, SpkError> {
        Ok(Vec::new())
    }

    fn list_collections(&self, _source_id: Option<&str>) -> Result<Vec<CollectionNode>, SpkError> {
        Ok(Vec::new())
    }

    fn query_images(
        &self,
        _source_id: Option<&str>,
        _collection_id: Option<&str>,
        _filter: &FacetFilter,
        _offset: usize,
        _limit: usize,
    ) -> Result<Vec<ImageRecord>, SpkError> {
        Ok(Vec::new())
    }

    fn load_frame_edit(&self, image_id: &str) -> Result<FrameEdit, SpkError> {
        Ok(self
            .edits
            .lock()
            .get(image_id)
            .cloned()
            .unwrap_or_default())
    }

    fn save_frame_edit(
        &self,
        image_id: &str,
        edit: &FrameEdit,
        history_label: &str,
        origin: &str,
    ) -> Result<(), SpkError> {
        self.edits.lock().insert(image_id.to_owned(), edit.clone());
        let json = serde_json::to_string(edit)
            .map_err(|e| SpkError::Storage(format!("Serialize FrameEdit failed: {e}")))?;
        let mut hist_map = self.history.lock();
        let list = hist_map.entry(image_id.to_owned()).or_default();
        let next_id = (list.len() as i64) + 1;
        list.push(HistoryEntry {
            id: next_id,
            image_id: image_id.to_owned(),
            timestamp_ms: 0,
            label: history_label.to_owned(),
            origin: origin.to_owned(),
            edit_json: json,
        });
        if list.len() > MAX_HISTORY_STEPS {
            let drain = list.len() - MAX_HISTORY_STEPS;
            list.drain(0..drain);
        }
        Ok(())
    }

    fn list_history(&self, image_id: &str) -> Result<Vec<HistoryEntry>, SpkError> {
        Ok(self
            .history
            .lock()
            .get(image_id)
            .cloned()
            .unwrap_or_default())
    }
}

// ============================================================================
// Production `SpkStorageService`
// ============================================================================

#[derive(Debug)]
struct SourcesState {
    order: Vec<String>,
    by_id: HashMap<String, Arc<CatalogDatabase>>,
    selected_id: Option<String>,
}

/// Full production storage, library, history, clipboard/LUT/preset, LRU cache, and agent backend.
#[derive(Debug)]
pub struct SpkStorageService {
    app_data_root: PathBuf,
    stock_catalog: StockCatalog,
    sources: RwLock<SourcesState>,
    history: SQLiteEditHistoryStore,
    clipboard: SettingsClipboard,
    combinations: CombinationStore,
    edit_presets: EditPresetStore,
    luts: LutStore,
    watermarks: WatermarkStore,
    lru_cache: LruDiskCache,
    migrator: Mutex<LegacyLibraryMigrator>,
    user_export_recipes: Mutex<Vec<ExportRecipe>>,
    user_print_recipes: Mutex<Vec<PrintRecipe>>,
}

impl SpkStorageService {
    /// Discovers `%LOCALAPPDATA%\SpektraLab-WinRust` and workspace/portable `AssetLocator`, opening all persistent stores.
    pub fn open_default() -> Result<Self, SpkError> {
        let locator = AssetLocator::discover()?;
        let base = spk_contracts::identity::data_dir();
        Self::new(base, locator)
    }

    /// Initializes a production `SpkStorageService` rooted at `app_data_root` (`%LOCALAPPDATA%\SpektraLab-WinRust` or test dir).
    pub fn new(app_data_root: impl Into<PathBuf>, locator: AssetLocator) -> Result<Self, SpkError> {
        let app_data_root = app_data_root.into();
        std::fs::create_dir_all(&app_data_root)?;

        let stock_catalog = StockCatalog::load_from_file(
            &locator.spektralab_assets_dir().join("StockCatalog.json"),
        )?;

        let history = SQLiteEditHistoryStore::new(SQLiteEditHistoryStore::default_file_in(
            &app_data_root,
        ));
        let clipboard =
            SettingsClipboard::new(Some(app_data_root.join("clipboard-groups.json")));
        let combinations =
            CombinationStore::new(Some(CombinationStore::default_file_in(&app_data_root)));
        let edit_presets =
            EditPresetStore::new(Some(EditPresetStore::default_file_in(&app_data_root)));
        let luts = LutStore::new(LutStore::default_folder_in(&app_data_root));
        let watermarks = WatermarkStore::new(
            WatermarkStore::default_folder_in(&app_data_root),
            app_data_root.join("Caches").join("Watermarks"),
        );
        let lru_cache = LruDiskCache::new(app_data_root.join("Caches").join("LRU"))?;

        let default_pictures = std::env::var("USERPROFILE")
            .map(|p| PathBuf::from(p).join("Pictures"))
            .unwrap_or_else(|_| app_data_root.join("Pictures"));
        let migrator = LegacyLibraryMigrator::new(&app_data_root, default_pictures);

        let user_export_recipes = load_json_vec_or_empty(&app_data_root.join("export-recipes.json"));
        let user_print_recipes = load_json_vec_or_empty(&app_data_root.join("print-recipes.json"));

        let svc = Self {
            app_data_root,
            stock_catalog,
            sources: RwLock::new(SourcesState {
                order: Vec::new(),
                by_id: HashMap::new(),
                selected_id: None,
            }),
            history,
            clipboard,
            combinations,
            edit_presets,
            luts,
            watermarks,
            lru_cache,
            migrator: Mutex::new(migrator),
            user_export_recipes: Mutex::new(user_export_recipes),
            user_print_recipes: Mutex::new(user_print_recipes),
        };
        svc.restore_persisted_sources();
        Ok(svc)
    }

    pub fn app_data_root(&self) -> &Path {
        &self.app_data_root
    }

    pub fn stock_catalog(&self) -> &StockCatalog {
        &self.stock_catalog
    }

    pub fn history_store(&self) -> &SQLiteEditHistoryStore {
        &self.history
    }

    pub fn clipboard(&self) -> &SettingsClipboard {
        &self.clipboard
    }

    pub fn combinations(&self) -> &CombinationStore {
        &self.combinations
    }

    pub fn edit_presets(&self) -> &EditPresetStore {
        &self.edit_presets
    }

    pub fn luts(&self) -> &LutStore {
        &self.luts
    }

    pub fn watermarks(&self) -> &WatermarkStore {
        &self.watermarks
    }

    pub fn lru_cache(&self) -> &LruDiskCache {
        &self.lru_cache
    }

    pub fn migrator(&self) -> &Mutex<LegacyLibraryMigrator> {
        &self.migrator
    }

    fn sources_manifest_path(&self) -> PathBuf {
        self.app_data_root.join("MacLibrary").join("sources.json")
    }

    fn linked_mirrors_dir(&self) -> PathBuf {
        self.app_data_root.join("Libraries").join("Linked")
    }

    fn folder_sources_dir(&self) -> PathBuf {
        self.app_data_root.join("Libraries").join("Sources")
    }

    fn restore_persisted_sources(&self) {
        let path = self.sources_manifest_path();
        if !path.is_file() {
            return;
        }
        let Ok(bytes) = std::fs::read(&path) else {
            return;
        };
        let Ok(manifest) = serde_json::from_slice::<PersistedSourcesManifest>(&bytes) else {
            // Set unreadable `sources.json` aside (`MAC-LIBRARY-DATA.md` §2g) instead of clobbering!
            let aside = path.with_file_name(format!("sources.unreadable-{}.json", now_ms()));
            let _ = std::fs::rename(&path, aside);
            return;
        };

        let mut state = self.sources.write();
        for entry in manifest.sources {
            let opened = match entry.kind {
                SourceKind::SpektraCatalog if entry.root_path.exists() => {
                    CatalogDatabase::create_or_open_catalog(&entry.root_path, Some(entry.id.clone()))
                        .ok()
                }
                SourceKind::SpektraSession if entry.root_path.exists() => {
                    CatalogDatabase::create_or_open_session(&entry.root_path, Some(entry.id.clone()))
                        .ok()
                }
                SourceKind::LinkedFolder | SourceKind::CaptureOneCatalog | SourceKind::CaptureOneSession
                    if entry.db_path.exists() =>
                {
                    CatalogDatabase::open_backing_store(
                        entry.id.clone(),
                        entry.name.clone(),
                        entry.kind,
                        entry.root_path.clone(),
                        entry.db_path.clone(),
                        entry.read_only,
                    )
                    .ok()
                }
                _ => None,
            };
            if let Some(db) = opened {
                let id = db.source_id().to_owned();
                if !state.by_id.contains_key(&id) {
                    state.order.push(id.clone());
                    state.by_id.insert(id, Arc::new(db));
                }
            }
        }
        if let Some(sel) = manifest.selected_source_id {
            if state.by_id.contains_key(&sel) {
                state.selected_id = Some(sel);
            }
        }
        if state.selected_id.is_none() {
            state.selected_id = state.order.first().cloned();
        }
    }

    fn persist_sources_manifest(&self) {
        let state = self.sources.read();
        let entries: Vec<PersistedSourceEntry> = state
            .order
            .iter()
            .filter_map(|id| state.by_id.get(id))
            .map(|db| PersistedSourceEntry {
                id: db.source_id().to_owned(),
                name: db.name().to_owned(),
                kind: db.kind(),
                root_path: db.root_path().to_path_buf(),
                db_path: db.db_path().to_path_buf(),
                read_only: db.is_read_only(),
            })
            .collect();
        let manifest = PersistedSourcesManifest {
            version: 1,
            selected_source_id: state.selected_id.clone(),
            sources: entries,
        };
        if let Ok(bytes) = serde_json::to_vec_pretty(&manifest) {
            let _ = atomic_write_bytes(&self.sources_manifest_path(), &bytes);
        }
    }

    fn register_and_select_db(&self, db: CatalogDatabase) -> Result<SourceSummary, CatalogError> {
        let id = db.source_id().to_owned();
        let arc_db = Arc::new(db);
        {
            let mut state = self.sources.write();
            if !state.by_id.contains_key(&id) {
                state.order.push(id.clone());
            }
            state.by_id.insert(id.clone(), Arc::clone(&arc_db));
            state.selected_id = Some(id);
        }
        self.persist_sources_manifest();
        arc_db.summary(true)
    }

    fn find_existing_by_root(&self, path: &Path) -> Option<Arc<CatalogDatabase>> {
        let norm = normalize_path_key(path);
        let state = self.sources.read();
        for id in &state.order {
            if let Some(db) = state.by_id.get(id) {
                if normalize_path_key(db.root_path()) == norm
                    || normalize_path_key(db.db_path()) == norm
                {
                    return Some(Arc::clone(db));
                }
            }
        }
        None
    }

    fn get_source_db(&self, source_id: Option<&str>) -> Result<Arc<CatalogDatabase>, CatalogError> {
        let state = self.sources.read();
        let target_id = match source_id {
            Some(id) => id,
            None => state
                .selected_id
                .as_deref()
                .ok_or_else(|| CatalogError::NotFound("No source is selected".to_owned()))?,
        };
        state
            .by_id
            .get(target_id)
            .cloned()
            .ok_or_else(|| CatalogError::NotFound(format!("Source '{target_id}' not found")))
    }

    // ========================================================================
    // Source Management (`.spkcatalog`, `.spksession`, Linked Folders, Capture One)
    // ========================================================================

    pub fn selected_source_id(&self) -> Option<String> {
        self.sources.read().selected_id.clone()
    }

    pub fn select_source(&self, source_id: &str) -> Result<SourceSummary, CatalogError> {
        let db = {
            let mut state = self.sources.write();
            let db = state
                .by_id
                .get(source_id)
                .cloned()
                .ok_or_else(|| CatalogError::NotFound(format!("No source '{source_id}'")))?;
            state.selected_id = Some(source_id.to_owned());
            db
        };
        self.persist_sources_manifest();
        db.summary(true)
    }

    pub fn source_summary(&self, source_id: &str) -> Result<SourceSummary, CatalogError> {
        let state = self.sources.read();
        let db = state
            .by_id
            .get(source_id)
            .ok_or_else(|| CatalogError::NotFound(format!("No source '{source_id}'")))?;
        let sel = state.selected_id.as_deref() == Some(source_id);
        db.summary(sel)
    }

    /// Removes a source from the open list without deleting any files on disk (`remove(source:)`).
    pub fn remove_source(&self, source_id: &str) -> bool {
        let removed = {
            let mut state = self.sources.write();
            state.order.retain(|x| x != source_id);
            let existed = state.by_id.remove(source_id).is_some();
            if state.selected_id.as_deref() == Some(source_id) {
                state.selected_id = state.order.first().cloned();
            }
            existed
        };
        if removed {
            self.persist_sources_manifest();
        }
        removed
    }

    /// Creates `<parent_folder>/<name>.spkcatalog` and selects it.
    pub fn create_catalog(
        &self,
        name: &str,
        parent_folder: &Path,
    ) -> Result<SourceSummary, CatalogError> {
        let dir = parent_folder.join(format!("{}.spkcatalog", name.trim()));
        if dir.exists() {
            return Err(CatalogError::InvalidParam(format!(
                "Catalog already exists at {}",
                dir.display()
            )));
        }
        let db = CatalogDatabase::create_or_open_catalog(&dir, None)?;
        self.register_and_select_db(db)
    }

    pub fn open_catalog(&self, catalog_dir: &Path) -> Result<SourceSummary, CatalogError> {
        if let Some(existing) = self.find_existing_by_root(catalog_dir) {
            return self.select_source(existing.source_id());
        }
        let db = CatalogDatabase::create_or_open_catalog(catalog_dir, None)?;
        self.register_and_select_db(db)
    }

    /// Creates `<parent_folder>/<name>/` with `Capture`, `Selects`, `Output`, `Trash`, and `<name>.spksession`.
    pub fn create_session(
        &self,
        name: &str,
        parent_folder: &Path,
    ) -> Result<SourceSummary, CatalogError> {
        let dir = parent_folder.join(name.trim());
        if dir.exists() {
            return Err(CatalogError::InvalidParam(format!(
                "Session folder already exists at {}",
                dir.display()
            )));
        }
        let db = CatalogDatabase::create_or_open_session(&dir, None)?;
        self.register_and_select_db(db)
    }

    pub fn open_session(&self, session_path: &Path) -> Result<SourceSummary, CatalogError> {
        if let Some(existing) = self.find_existing_by_root(session_path) {
            return self.select_source(existing.source_id());
        }
        let db = CatalogDatabase::create_or_open_session(session_path, None)?;
        let _ = db.scan_session();
        self.register_and_select_db(db)
    }

    /// Links any directory on disk in-place without copying files (`SourceKind::LinkedFolder`).
    pub fn link_folder(&self, folder_path: &Path) -> Result<SourceSummary, CatalogError> {
        if !folder_path.is_dir() {
            return Err(CatalogError::NotFound(format!(
                "Folder '{}' does not exist",
                folder_path.display()
            )));
        }
        if let Some(existing) = self.find_existing_by_root(folder_path) {
            return self.select_source(existing.source_id());
        }
        let id = Uuid::new_v4().to_string();
        let name = folder_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Linked Folder")
            .to_owned();
        let backing_dir = self.folder_sources_dir().join(format!("{id}.spkcatalog"));
        let db_path = backing_dir.join("Library.spkdb");
        let db = CatalogDatabase::open_backing_store(
            id,
            name,
            SourceKind::LinkedFolder,
            folder_path.to_path_buf(),
            db_path,
            false,
        )?;
        let _ = db.add_watched_folder(folder_path, true, CAPTURE_ONE_SESSION_SKIPS)?;
        self.register_and_select_db(db)
    }

    /// Opens a Capture One `.cocatalog` / `.cocatalogdb` or `.cosessiondb` strictly read-only via a temp snapshot!
    pub fn open_capture_one(&self, c1_path: &Path) -> Result<SourceSummary, SpkError> {
        let (_, root_dir, _) = detect_capture_one_kind(c1_path).ok_or_else(|| {
            SpkError::InvalidParam(format!(
                "'{}' is not a Capture One catalog or session",
                c1_path.display()
            ))
        })?;
        if let Some(existing) = self.find_existing_by_root(&root_dir) {
            return Ok(self.select_source(existing.source_id())?);
        }
        let (db, _stats) =
            link_capture_one_into_mirror(c1_path, &self.linked_mirrors_dir(), None)?;
        Ok(self.register_and_select_db(db)?)
    }

    /// Copies a Capture One source into a new writable SpektraLab `.spkcatalog` (*Copy to SpektraLab Catalog…*).
    pub fn copy_capture_one_to_spektra_catalog(
        &self,
        c1_path: &Path,
        dest_catalog_dir: &Path,
    ) -> Result<(SourceSummary, CaptureOneSyncStats), SpkError> {
        let (db, stats) = copy_capture_one_to_catalog(c1_path, dest_catalog_dir)?;
        let summary = self.register_and_select_db(db)?;
        Ok((summary, stats))
    }

    /// Updates a Capture One mirror or copied `.spkcatalog` from its Capture One database (*Update from Capture One*).
    pub fn update_source_from_capture_one(
        &self,
        source_id: Option<&str>,
    ) -> Result<CaptureOneSyncStats, SpkError> {
        let db = self.get_source_db(source_id)?;
        let stats = update_catalog_from_capture_one(&db, None)?;
        Ok(stats)
    }

    /// Universal path opener (`open_source` / `MacLibraryData.open`):
    /// handles `.spkcatalog`, `.spksession` / session folder, `.cocatalog` / `.cocatalogdb`,
    /// `.cosessiondb` / Capture One session folder, or any plain folder on disk (`LinkedFolder`).
    pub fn open_source_path(&self, path: &Path) -> Result<SourceSummary, SpkError> {
        if !path.exists() {
            return Err(SpkError::InvalidParam(format!(
                "Nothing is at {}",
                path.display()
            )));
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();

        if ext == "spkcatalog"
            || (path.is_dir() && path.join("Library.spkdb").is_file())
        {
            return Ok(self.open_catalog(path)?);
        }
        if ext == "spksession" {
            return Ok(self.open_session(path)?);
        }
        if detect_capture_one_kind(path).is_some() {
            return self.open_capture_one(path);
        }
        if path.is_dir() {
            let has_spksession = std::fs::read_dir(path)
                .ok()
                .is_some_and(|rd| {
                    rd.flatten().any(|e| {
                        e.path()
                            .extension()
                            .and_then(|x| x.to_str())
                            .is_some_and(|x| x.eq_ignore_ascii_case("spksession"))
                    })
                });
            if has_spksession {
                return Ok(self.open_session(path)?);
            }
            return Ok(self.link_folder(path)?);
        }
        Err(SpkError::InvalidParam(format!(
            "Unsupported library source path: {}",
            path.display()
        )))
    }

    /// Synchronizes watched folders, session folders, or Capture One snapshot for `source_id`.
    pub fn synchronize_source(&self, source_id: Option<&str>) -> Result<FolderSyncReport, SpkError> {
        let db = self.get_source_db(source_id)?;
        match db.kind() {
            SourceKind::CaptureOneCatalog | SourceKind::CaptureOneSession => {
                let stats = update_catalog_from_capture_one(&db, None)?;
                Ok(FolderSyncReport {
                    online_folders: 1,
                    added: stats.added_images,
                    ..FolderSyncReport::default()
                })
            }
            SourceKind::SpektraSession => {
                let mut rep = db.scan_session()?;
                let wf = db.sync_watched_folders()?;
                rep.added += wf.added;
                rep.moved += wf.moved;
                rep.missing += wf.missing;
                rep.restored += wf.restored;
                Ok(rep)
            }
            _ => Ok(db.sync_watched_folders()?),
        }
    }

    /// Runs non-destructive legacy `SpektraLab Library -> .spkcatalog` migration and registers the resulting catalog.
    pub fn run_legacy_migration(
        &self,
        manifest: &LegacyLibraryManifest,
    ) -> Result<(SourceSummary, MigrationOutcome), SpkError> {
        let (db, outcome) = self.migrator.lock().run_migration(manifest)?;
        let summary = self.register_and_select_db(db)?;
        Ok((summary, outcome))
    }

    // ========================================================================
    // Catalog / Session / Variant / Facet Operations
    // ========================================================================

    pub(crate) fn list_sources_internal(&self) -> Result<Vec<SourceSummary>, CatalogError> {
        let state = self.sources.read();
        let mut out = Vec::with_capacity(state.order.len());
        for id in &state.order {
            if let Some(db) = state.by_id.get(id) {
                let selected = state.selected_id.as_deref() == Some(id.as_str());
                out.push(db.summary(selected)?);
            }
        }
        Ok(out)
    }

    pub(crate) fn list_collections_internal(
        &self,
        source_id: Option<&str>,
    ) -> Result<Vec<CollectionNode>, CatalogError> {
        let state = self.sources.read();
        let target_opt = source_id.or(state.selected_id.as_deref());
        let Some(sid) = target_opt else {
            return Ok(Vec::new());
        };
        let db = state
            .by_id
            .get(sid)
            .cloned()
            .ok_or_else(|| CatalogError::NotFound(format!("Source '{sid}' not found")))?;
        drop(state);
        db.list_collections()
    }

    pub fn import_into_source(
        &self,
        source_id: &str,
        paths: &[PathBuf],
        mode: Option<ImportMode>,
        exclude_duplicates: bool,
    ) -> Result<(ImportReport, ImportMode), CatalogError> {
        let db = self.get_source_db(Some(source_id))?;
        if !db.accepts_imports() {
            return Err(CatalogError::ReadOnly);
        }
        let eff_mode = mode.unwrap_or_else(|| db.default_import_mode());
        let rep = db.import_paths(paths, Some(eff_mode), exclude_duplicates, None)?;
        Ok((rep, eff_mode))
    }

    pub fn add_watched_folder(
        &self,
        source_id: Option<&str>,
        folder: &Path,
        recursive: bool,
    ) -> Result<WatchedFolder, CatalogError> {
        self.get_source_db(source_id)?
            .add_watched_folder(folder, recursive, CAPTURE_ONE_SESSION_SKIPS)
    }

    pub fn list_watched_folders(
        &self,
        source_id: Option<&str>,
    ) -> Result<Vec<WatchedFolder>, CatalogError> {
        self.get_source_db(source_id)?.list_watched_folders()
    }

    pub fn relink_folder(
        &self,
        source_id: Option<&str>,
        old_folder: &Path,
        new_folder: &Path,
    ) -> Result<usize, CatalogError> {
        self.get_source_db(source_id)?
            .relink_folder_prefix(old_folder, new_folder)
    }

    pub fn move_session_images(
        &self,
        source_id: &str,
        image_ids: &[String],
        to_role: SessionFolderRole,
    ) -> Result<usize, CatalogError> {
        self.get_source_db(Some(source_id))?
            .move_session_images(image_ids, to_role)
    }

    pub fn restore_session_images(
        &self,
        source_id: &str,
        image_ids: &[String],
    ) -> Result<usize, CatalogError> {
        self.get_source_db(Some(source_id))?
            .restore_session_images(image_ids)
    }

    pub fn create_user_collection(
        &self,
        source_id: Option<&str>,
        name: &str,
        kind: CollectionKind,
        parent_id: Option<&str>,
    ) -> Result<CollectionNode, CatalogError> {
        self.get_source_db(source_id)?
            .create_user_collection(name, kind, parent_id)
    }

    pub fn add_images_to_collection(
        &self,
        source_id: Option<&str>,
        collection_id: &str,
        image_ids: &[String],
    ) -> Result<usize, CatalogError> {
        self.get_source_db(source_id)?
            .add_images_to_collection(collection_id, image_ids)
    }

    pub fn create_new_variant(
        &self,
        source_id: Option<&str>,
        image_id: &str,
    ) -> Result<VariantDetail, CatalogError> {
        self.get_source_db(source_id)?.create_new_variant(image_id)
    }

    pub fn clone_variant(
        &self,
        source_id: Option<&str>,
        image_id: &str,
        from_variant_id: Option<&str>,
    ) -> Result<VariantDetail, CatalogError> {
        self.get_source_db(source_id)?
            .clone_variant(image_id, from_variant_id)
    }

    pub fn promote_variant(
        &self,
        source_id: Option<&str>,
        image_id: &str,
        variant_id: &str,
    ) -> Result<(), CatalogError> {
        self.get_source_db(source_id)?
            .promote_variant(image_id, variant_id)
    }

    pub fn delete_variant(
        &self,
        source_id: Option<&str>,
        image_id: &str,
        variant_id: &str,
    ) -> Result<(), CatalogError> {
        self.get_source_db(source_id)?
            .delete_variant(image_id, variant_id)
    }

    pub fn list_variants(
        &self,
        source_id: Option<&str>,
        image_id: &str,
    ) -> Result<Vec<VariantDetail>, CatalogError> {
        self.get_source_db(source_id)?.list_variants(image_id)
    }

    pub fn set_rating(
        &self,
        source_id: &str,
        targets: &[String],
        rating: Option<u8>,
    ) -> Result<usize, CatalogError> {
        self.get_source_db(Some(source_id))?
            .set_rating(targets, rating)
    }

    pub fn set_color_label(
        &self,
        source_id: &str,
        targets: &[String],
        label: Option<ColourLabel>,
    ) -> Result<usize, CatalogError> {
        self.get_source_db(Some(source_id))?
            .set_color_label(targets, label)
    }

    pub fn set_keywords(
        &self,
        source_id: &str,
        target: &str,
        keywords: &[String],
    ) -> Result<(), CatalogError> {
        self.get_source_db(Some(source_id))?
            .set_keywords(target, keywords)
    }

    pub fn set_trashed(
        &self,
        source_id: &str,
        image_ids: &[String],
        trashed: bool,
    ) -> Result<usize, CatalogError> {
        let db = self.get_source_db(Some(source_id))?;
        if db.kind() == SourceKind::SpektraSession {
            if trashed {
                return db.move_session_images(image_ids, SessionFolderRole::Trash);
            } else {
                return db.restore_session_images(image_ids);
            }
        }
        db.set_trashed(image_ids, trashed)
    }

    pub fn has_image(&self, source_id: &str, target: &str) -> Result<bool, CatalogError> {
        self.get_source_db(Some(source_id))?.has_image(target)
    }

    pub fn find_image_record(
        &self,
        source_id: &str,
        target: &str,
    ) -> Result<ImageRecord, CatalogError> {
        let db = self.get_source_db(Some(source_id))?;
        db.get_image_record(target)
    }

    pub fn browse_facet_counts(&self, source: Option<&str>, collection: Option<&str>, query: &ExtendedImageQuery)
        -> Result<catalog_db::BrowserFacetCounts,catalog_db::BrowserPageError> {
        self.get_source_db(source)?.browse_facet_counts(collection,query)
    }

    pub fn browse_page(
        &self, source_id: Option<&str>, collection: Option<&str>, query: &ExtendedImageQuery,
        after: Option<&catalog_db::BrowserCursor>, limit: usize, count_on_first_page: bool,
    ) -> Result<catalog_db::BrowserPage, catalog_db::BrowserPageError> {
        self.get_source_db(source_id)?.browse_page(collection, query, after, limit, count_on_first_page)
    }

    pub fn query_images_extended(
        &self,
        source_id: Option<&str>,
        collection_id: Option<&str>,
        query: &ExtendedImageQuery,
        offset: usize,
        limit: usize,
    ) -> Result<(Vec<ImageRecord>, usize), CatalogError> {
        let state = self.sources.read();
        let target_opt = source_id.or(state.selected_id.as_deref());
        let Some(sid) = target_opt else {
            return Ok((Vec::new(), 0));
        };
        let db = state
            .by_id
            .get(sid)
            .cloned()
            .ok_or_else(|| CatalogError::NotFound(format!("Source '{sid}' not found")))?;
        drop(state);
        db.query_images_extended(collection_id, query, offset, limit)
    }

    pub fn compute_facets(
        &self,
        source_id: Option<&str>,
        collection_id: Option<&str>,
        query: &ExtendedImageQuery,
    ) -> Result<MacFacets, CatalogError> {
        let db = self.get_source_db(source_id)?;
        db.compute_facets(collection_id, query)
    }

    // ========================================================================
    // Unified `FrameEdit` + 256-Step `SQLiteEditHistoryStore` Operations
    // ========================================================================

    fn locate_db_for_image(&self, image_id: &str) -> (Option<Arc<CatalogDatabase>>, String) {
        let (src_opt, rest) = split_source_and_image(image_id);
        let state = self.sources.read();
        if let Some(sid) = src_opt {
            if let Some(db) = state.by_id.get(sid) {
                return (Some(Arc::clone(db)), rest.to_owned());
            }
        }
        if let Some(ref sel_id) = state.selected_id {
            if let Some(db) = state.by_id.get(sel_id) {
                if db.has_image(rest).unwrap_or(false) {
                    return (Some(Arc::clone(db)), rest.to_owned());
                }
            }
        }
        for id in &state.order {
            if let Some(db) = state.by_id.get(id) {
                if db.has_image(rest).unwrap_or(false) {
                    return (Some(Arc::clone(db)), rest.to_owned());
                }
            }
        }
        (None, image_id.to_owned())
    }

    fn history_key_for(&self, db_opt: Option<&CatalogDatabase>, local_img_id: &str) -> String {
        match db_opt {
            Some(db) => format!("{}/{}", db.source_id(), local_img_id),
            None => local_img_id.to_owned(),
        }
    }

    pub fn load_frame_edit_in_source(
        &self,
        source_id: &str,
        image_id: &str,
    ) -> Result<FrameEdit, CatalogError> {
        let db = self.get_source_db(Some(source_id))?;
        Ok(db.load_edit_with_revision(image_id)?.0)
    }

    pub fn save_frame_edit_for_source(
        &self,
        source_id: &str,
        image_id: &str,
        edit: &FrameEdit,
        history_label: &str,
        origin: &str,
    ) -> Result<(), SpkError> {
        let db = self.get_source_db(Some(source_id))?;
        db.save_edit_with_revision(image_id, edit, None)?;
        let hkey = self.history_key_for(Some(&db), image_id);
        self.history.push_edit(&hkey, edit, history_label, origin)?;
        Ok(())
    }

    /// Save one completed UI gesture. The history store seeds the actual pre-edit
    /// baseline on first touch and discards the redo tail only for a real edit.
    pub fn save_frame_transition(
        &self, image_id: &str, before: &FrameEdit, after: &FrameEdit, label: &str, origin: &str,
    ) -> Result<Option<HistoryEntry>, SpkError> {
        if before == after {
            return Ok(None);
        }
        let (db, local_id) = self.locate_db_for_image(image_id);
        if let Some(db) = &db {
            db.save_edit_with_revision(&local_id, after, None)?;
        }
        let key = self.history_key_for(db.as_deref(), &local_id);
        Ok(self.history.record_transition(&key, before, after, label, origin)?)
    }

    /// Steps backward (`Ctrl+Z`) on `image_id` and syncs the catalog's stored `FrameEdit`.
    pub fn undo(&self, image_id: &str) -> Result<Option<HistoryStepSnapshot>, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        let snap = self.history.undo(&hkey)?;
        if let (Some(ref db), Some(ref s)) = (&db_opt, &snap) {
            let _ = db.save_edit_with_revision(&local_id, &s.edit, None)?;
        }
        Ok(snap)
    }

    /// Steps forward (`Ctrl+Shift+Z` / `Ctrl+Y`) on `image_id` and syncs the catalog's stored `FrameEdit`.
    pub fn redo(&self, image_id: &str) -> Result<Option<HistoryStepSnapshot>, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        let snap = self.history.redo(&hkey)?;
        if let (Some(ref db), Some(ref s)) = (&db_opt, &snap) {
            let _ = db.save_edit_with_revision(&local_id, &s.edit, None)?;
        }
        Ok(snap)
    }

    /// Jumps to a specific history step (`Go to This Step`) while preserving Redo steps ahead of it.
    pub fn go_to_step(&self, image_id: &str, step_id: i64) -> Result<HistoryStepSnapshot, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        let snap = self.history.go_to_step(&hkey, step_id)?;
        if let Some(ref db) = db_opt {
            let _ = db.save_edit_with_revision(&local_id, &snap.edit, None)?;
        }
        Ok(snap)
    }

    pub fn clear_history(&self, image_id: &str) -> Result<(), SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        self.history.clear_history(&hkey)?;
        Ok(())
    }

    pub fn view_history(&self, image_id: &str) -> Result<Option<FrameHistoryView>, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        Ok(self.history.view_history(&hkey)?)
    }

    // ========================================================================
    // Export & Print Recipes (`ExportRecipe::built_in` + `PrintRecipe::built_in` + User)
    // ========================================================================

    pub fn list_export_recipes(&self) -> Vec<ExportRecipe> {
        let mut all = ExportRecipe::built_in().to_vec();
        all.extend(self.user_export_recipes.lock().iter().cloned());
        all
    }

    pub fn save_user_export_recipe(&self, recipe: ExportRecipe) -> Result<(), SpkError> {
        let mut guard = self.user_export_recipes.lock();
        if let Some(existing) = guard.iter_mut().find(|r| r.id == recipe.id) {
            *existing = recipe;
        } else {
            guard.push(recipe);
        }
        let bytes = serde_json::to_vec_pretty(&*guard)
            .map_err(|e| SpkError::Storage(format!("Encode export-recipes: {e}")))?;
        atomic_write_bytes(&self.app_data_root.join("export-recipes.json"), &bytes)
    }

    pub fn list_print_recipes(&self) -> Vec<PrintRecipe> {
        let mut all = PrintRecipe::built_in().to_vec();
        all.extend(self.user_print_recipes.lock().iter().cloned());
        all
    }

    pub fn save_user_print_recipe(&self, recipe: PrintRecipe) -> Result<(), SpkError> {
        let mut guard = self.user_print_recipes.lock();
        if let Some(existing) = guard.iter_mut().find(|r| r.id == recipe.id) {
            *existing = recipe;
        } else {
            guard.push(recipe);
        }
        let bytes = serde_json::to_vec_pretty(&*guard)
            .map_err(|e| SpkError::Storage(format!("Encode print-recipes: {e}")))?;
        atomic_write_bytes(&self.app_data_root.join("print-recipes.json"), &bytes)
    }

    // ========================================================================
    // Named-Pipe Agent Helpers
    // ========================================================================

    /// Creates an [`AgentDispatcher`] wired to `self` (`Arc<SpkStorageService>`).
    pub fn make_agent_dispatcher(
        self: &Arc<Self>,
        allow_agent_access: bool,
    ) -> Arc<AgentDispatcher> {
        Arc::new(AgentDispatcher::new(Arc::clone(self), allow_agent_access))
    }

    /// Starts a live Windows Named Pipe `AgentServer` on `pipe_name` (or `default_agent_pipe_name()`).
    pub fn start_agent_server(
        self: &Arc<Self>,
        pipe_name: Option<String>,
        allow_agent_access: bool,
    ) -> Result<(AgentServer, Arc<AgentDispatcher>), SpkError> {
        let dispatcher = self.make_agent_dispatcher(allow_agent_access);
        let pipe = pipe_name.unwrap_or_else(agent_pipe::default_agent_pipe_name);
        let server = AgentServer::start_with_dispatcher(pipe, Arc::clone(&dispatcher))
            .map_err(|e| SpkError::Storage(e.to_string()))?;
        Ok((server, dispatcher))
    }

    pub fn make_mcp_server(pipe_name: Option<String>) -> McpServer {
        let client = match pipe_name {
            Some(p) => AgentPipeClient::new(p),
            None => AgentPipeClient::default(),
        };
        McpServer::new(client)
    }
}

impl StorageService for SpkStorageService {
    fn list_sources(&self) -> Result<Vec<SourceSummary>, SpkError> {
        Ok(self.list_sources_internal()?)
    }

    fn list_collections(&self, source_id: Option<&str>) -> Result<Vec<CollectionNode>, SpkError> {
        Ok(self.list_collections_internal(source_id)?)
    }

    fn query_images(
        &self,
        source_id: Option<&str>,
        collection_id: Option<&str>,
        filter: &FacetFilter,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<ImageRecord>, SpkError> {
        let ext = ExtendedImageQuery::from_facet_filter(filter);
        let (rows, _) = self.query_images_extended(source_id, collection_id, &ext, offset, limit)?;
        Ok(rows)
    }

    fn load_frame_edit(&self, image_id: &str) -> Result<FrameEdit, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        if let Some(db) = db_opt {
            return Ok(db.load_edit_with_revision(&local_id)?.0);
        }
        Ok(self
            .history
            .current_edit(&local_id)?
            .unwrap_or_default())
    }

    fn save_frame_edit(
        &self,
        image_id: &str,
        edit: &FrameEdit,
        history_label: &str,
        origin: &str,
    ) -> Result<(), SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        if let Some(ref db) = db_opt {
            db.save_edit_with_revision(&local_id, edit, None)?;
        }
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        self.history.push_edit(&hkey, edit, history_label, origin)?;
        Ok(())
    }

    fn list_history(&self, image_id: &str) -> Result<Vec<HistoryEntry>, SpkError> {
        let (db_opt, local_id) = self.locate_db_for_image(image_id);
        let hkey = self.history_key_for(db_opt.as_deref(), &local_id);
        let mut entries = self.history.list_entries(&hkey)?;
        for e in &mut entries {
            e.image_id = image_id.to_owned();
        }
        Ok(entries)
    }
}

fn load_json_vec_or_empty<T: serde::de::DeserializeOwned>(path: &Path) -> Vec<T> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|txt| serde_json::from_str::<Vec<T>>(&txt).ok())
        .unwrap_or_default()
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

// ============================================================================
// Comprehensive Unit & Integration Test Suite
// ============================================================================

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::time::Duration;

    use image::{ImageBuffer, ImageFormat, Rgba, RgbaImage};
    use rusqlite::{params, Connection};
    use serde_json::{json, Value};
    use tempfile::TempDir;

    use spk_contracts::model::{
        ClipboardGroup, ConvexQuad, CropState, CubeLutData, FacetFilter, Lut3dRef, LutEncoding,
        MaskCombineOp, MaskGeometry, MaskLayer, MaskMadeOn, MaskPart, MaskStage, RepairItem,
        RepairKind, WatermarkAnchor, WatermarkFill, WatermarkPlacement, WatermarkStage,
        WhiteBalancePreset, MASK_LAYERS_NOT_COPIED_NOTE, SPKLUT_MAGIC,
    };

    use super::*;
    use crate::agent_pipe::{AgentCli, AgentPipeClient};
    use crate::capture_one::read_capture_one_snapshot;
    use crate::catalog_db::{
        CatalogError, ExtendedImageQuery, ImageSortBy, ImportMode, SessionFolderRole,
        COL_ALL_IMAGES, COL_RECENT_IMPORTS, COL_SESSION_CAPTURE, COL_SESSION_SELECTS,
    };
    use crate::lru_cache::CacheTier;
    use crate::migration::{LegacyFrameEntry, LegacyLibraryManifest, MigrationPhase};
    use crate::presets_luts::{
        CubeLutRefusal, CubeParser, EditPresetGroup, LutImportOutcome, SettingsClip,
        WatermarkAdded, WatermarkRefusal,
    };

    fn make_test_service() -> (TempDir, Arc<SpkStorageService>) {
        let tmp = TempDir::new().expect("tempdir");
        let locator = AssetLocator::discover().expect("discover AssetLocator");
        let svc = Arc::new(
            SpkStorageService::new(tmp.path().join("AppData"), locator).expect("init storage"),
        );
        (tmp, svc)
    }

    fn write_sample_png(path: &Path, w: u32, h: u32, transparent: bool) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let img: RgbaImage = ImageBuffer::from_fn(w, h, |x, y| {
            let alpha = if transparent && x < w / 2 { 0 } else { 255 };
            Rgba([(x % 255) as u8, (y % 255) as u8, 180, alpha])
        });
        img.save_with_format(path, ImageFormat::Png).unwrap();
    }

    #[test]
    fn bundled_sqlite_and_256_history_cap_smoke() {
        let conn = rusqlite::Connection::open_in_memory().expect("open bundled sqlite");
        conn.execute_batch("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL);")
            .expect("create table");
        conn.execute("INSERT INTO meta (k, v) VALUES (?1, ?2)", ["schema", "1"])
            .expect("insert");
        let val: String = conn
            .query_row("SELECT v FROM meta WHERE k = 'schema'", [], |r| r.get(0))
            .expect("query");
        assert_eq!(val, "1");

        let svc = StubStorageService::new();
        let edit = FrameEdit::default();
        for i in 0..260 {
            svc.save_frame_edit("img-1", &edit, &format!("Step {i}"), "user")
                .expect("save_frame_edit");
        }
        assert_eq!(svc.list_history("img-1").unwrap().len(), MAX_HISTORY_STEPS);
    }

    #[test]
    fn spkcatalog_and_spksession_crud_import_duplicates_variants_and_facets() {
        let (tmp, svc) = make_test_service();
        let ws = tmp.path();

        // Create 3 sample photos on disk (plus an identical byte duplicate under another folder)
        let photos_dir = ws.join("RollA");
        let dup_dir = ws.join("CardCopy");
        write_sample_png(&photos_dir.join("frame_01.png"), 64, 48, false);
        write_sample_png(&photos_dir.join("frame_02.png"), 80, 60, false);
        write_sample_png(&photos_dir.join("frame_03.png"), 100, 100, false);
        std::fs::create_dir_all(&dup_dir).unwrap();
        std::fs::copy(
            photos_dir.join("frame_01.png"),
            dup_dir.join("frame_01.png"),
        )
        .unwrap();

        // 1. Create `.spkcatalog`, import by reference, verify duplicate detection
        let cat_src = svc
            .create_catalog("StudioRoll", &ws.join("Catalogs"))
            .expect("create_catalog");
        assert_eq!(cat_src.kind, SourceKind::SpektraCatalog);
        assert!(!cat_src.read_only);

        let (imp1, mode1) = svc
            .import_into_source(
                &cat_src.id,
                &[photos_dir.clone()],
                None, // Catalog defaults to Reference
                true,
            )
            .expect("import roll");
        assert_eq!(mode1, ImportMode::Reference);
        assert_eq!(imp1.added, 3);
        assert_eq!(imp1.skipped_duplicates, 0);

        // Re-importing same path AND byte-identical `(file_name, file_size)` copy are both filtered!
        let (imp_dup, _) = svc
            .import_into_source(
                &cat_src.id,
                &[
                    photos_dir.join("frame_01.png"),
                    dup_dir.join("frame_01.png"),
                ],
                Some(ImportMode::Reference),
                true,
            )
            .expect("duplicate import");
        assert_eq!(imp_dup.added, 0);
        assert_eq!(imp_dup.skipped_duplicates, 2);

        // Verify collections (`All Images`, `Recent Imports` + child batch, `Trash`, `Folder`)
        let cols = svc.list_collections(Some(&cat_src.id)).unwrap();
        assert!(cols.iter().any(|c| c.id == COL_ALL_IMAGES && c.count == 3));
        assert!(cols
            .iter()
            .any(|c| c.id == COL_RECENT_IMPORTS && c.count == 3));

        // Create User Album and add 2 images
        let album = svc
            .create_user_collection(Some(&cat_src.id), "Selects 2026", CollectionKind::Album, None)
            .unwrap();
        let added_to_album = svc
            .add_images_to_collection(
                Some(&cat_src.id),
                &album.id,
                &imp1.added_image_ids[0..2],
            )
            .unwrap();
        assert_eq!(added_to_album, 2);

        // 2. Virtual Variants (`F2` New Variant, `F3` Clone Variant, Promote, Delete + LastVariant guard)
        let img0 = &imp1.added_image_ids[0];
        let img1 = &imp1.added_image_ids[1];
        let img2 = &imp1.added_image_ids[2];

        // Refuse deleting the only variant
        let only_vars = svc.list_variants(Some(&cat_src.id), img0).unwrap();
        assert_eq!(only_vars.len(), 1);
        assert!(matches!(
            svc.delete_variant(Some(&cat_src.id), img0, &only_vars[0].variant_id),
            Err(CatalogError::LastVariant)
        ));

        // Customize primary variant on `img0` (`fujifilm_velvia_50`, 5 stars, Red)
        svc.set_rating(&cat_src.id, std::slice::from_ref(img0), Some(5))
            .unwrap();
        svc.set_color_label(
            &cat_src.id,
            std::slice::from_ref(img0),
            Some(ColourLabel::Red),
        )
        .unwrap();
        let mut velvia_edit = FrameEdit::default();
        velvia_edit.film_stock = "fujifilm_velvia_50".to_owned();
        velvia_edit.scan_film = true;
        svc.save_frame_edit_for_source(&cat_src.id, img0, &velvia_edit, "Velvia", "user")
            .unwrap();

        // Clone variant (`F3`) -> inherits `fujifilm_velvia_50`, 5 stars, Red!
        let cloned_var = svc
            .clone_variant(Some(&cat_src.id), img0, None)
            .expect("clone variant");
        assert_eq!(cloned_var.variant_index, 2);
        assert_eq!(cloned_var.variant_count, 2);
        assert_eq!(cloned_var.rating, 5);
        assert_eq!(cloned_var.color_label, ColourLabel::Red);
        assert_eq!(cloned_var.film_stock, "fujifilm_velvia_50");

        // Change cloned variant to B&W (`ilford_hp5_plus_400`, 3 stars, Blue)
        let cloned_cell_id = format!("{img0}#{}", cloned_var.variant_id);
        svc.set_rating(
            &cat_src.id,
            std::slice::from_ref(&cloned_cell_id),
            Some(3),
        )
        .unwrap();
        svc.set_color_label(
            &cat_src.id,
            std::slice::from_ref(&cloned_cell_id),
            Some(ColourLabel::Blue),
        )
        .unwrap();
        let mut bw_edit = FrameEdit::default();
        bw_edit.film_stock = "ilford_hp5_plus_400".to_owned();
        bw_edit.print_stock = "ilford_multigrade_iv_rc".to_owned();
        svc.save_frame_edit_for_source(&cat_src.id, &cloned_cell_id, &bw_edit, "HP5", "user")
            .unwrap();

        // Rate `img1` 4 stars Green
        svc.set_rating(&cat_src.id, std::slice::from_ref(img1), Some(4))
            .unwrap();
        svc.set_color_label(
            &cat_src.id,
            std::slice::from_ref(img1),
            Some(ColourLabel::Green),
        )
        .unwrap();

        // Leave-one-out `MacFacets`: filtering `min_rating = 4` still counts how many have 3, 4, 5 stars!
        let mut q = ExtendedImageQuery {
            min_rating: 4,
            sort_by: ImageSortBy::FileName,
            descending: false,
            ..ExtendedImageQuery::default()
        };
        let (filtered_cells, total_imgs) = svc
            .query_images_extended(Some(&cat_src.id), None, &q, 0, 50)
            .unwrap();
        assert_eq!(total_imgs, 2); // img0 (via primary 5★) and img1 (4★)
        assert_eq!(filtered_cells.len(), 2); // cloned 3★ cell on img0 excluded by min_rating=4!

        let facets = svc.compute_facets(Some(&cat_src.id), None, &q).unwrap();
        assert_eq!(facets.total, 2);
        // Because rating facet is leave-one-out, `ratings[0]` counts `img2` (0★) even while `min_rating=4` is ticked!
        assert_eq!(facets.ratings.get(&0), Some(&1));
        assert_eq!(facets.ratings.get(&4), Some(&1));
        assert_eq!(facets.ratings.get(&5), Some(&1));

        // Promote cloned variant to primary (`1 of 2`), then create a 3rd fresh variant (`F2`) and delete it
        svc.promote_variant(Some(&cat_src.id), img0, &cloned_var.variant_id)
            .unwrap();
        let v_after_promote = svc.list_variants(Some(&cat_src.id), img0).unwrap();
        assert_eq!(v_after_promote[0].variant_id, cloned_var.variant_id);

        let fresh_var = svc.create_new_variant(Some(&cat_src.id), img0).unwrap();
        assert_eq!(fresh_var.variant_count, 3);
        svc.delete_variant(Some(&cat_src.id), img0, &fresh_var.variant_id)
            .unwrap();
        assert_eq!(svc.list_variants(Some(&cat_src.id), img0).unwrap().len(), 2);

        let _ = img2;
        q.min_rating = 0;

        // 3. `.spksession` CRUD: defaults to Copy into `Capture/`, supports moving to `Selects` and `Trash` + Restore
        let sess_src = svc
            .create_session("PortraitShoot", &ws.join("Sessions"))
            .expect("create_session");
        assert_eq!(sess_src.kind, SourceKind::SpektraSession);
        let sess_root = PathBuf::from(&sess_src.path);
        for sub in ["Capture", "Selects", "Output", "Trash"] {
            assert!(sess_root.join(sub).is_dir(), "missing session folder {sub}");
        }

        let (sess_imp, sess_mode) = svc
            .import_into_source(&sess_src.id, &[photos_dir.join("frame_02.png")], None, true)
            .unwrap();
        assert_eq!(sess_mode, ImportMode::Copy);
        assert_eq!(sess_imp.added, 1);
        assert!(sess_root.join("Capture").join("frame_02.png").is_file());

        let sess_img = &sess_imp.added_image_ids[0];
        svc.move_session_images(
            &sess_src.id,
            std::slice::from_ref(sess_img),
            SessionFolderRole::Selects,
        )
        .unwrap();
        assert!(sess_root.join("Selects").join("frame_02.png").is_file());

        let (in_selects, _) = svc
            .query_images_extended(
                Some(&sess_src.id),
                Some(COL_SESSION_SELECTS),
                &ExtendedImageQuery::default(),
                0,
                50,
            )
            .unwrap();
        assert_eq!(in_selects.len(), 1);

        // Move to session Trash, then restore -> goes right back to `Selects/`!
        svc.set_trashed(&sess_src.id, std::slice::from_ref(sess_img), true)
            .unwrap();
        assert!(sess_root.join("Trash").join("frame_02.png").is_file());
        svc.set_trashed(&sess_src.id, std::slice::from_ref(sess_img), false)
            .unwrap();
        assert!(sess_root.join("Selects").join("frame_02.png").is_file());
        let _ = COL_SESSION_CAPTURE;
    }

    #[test]
    fn linked_folder_move_detection_relink_and_legacy_migration() {
        let (tmp, svc) = make_test_service();
        let ws = tmp.path();

        // 1. Linked Folder sync + move preservation (`MAC-LIBRARY-DATA.md` §1)
        let watched_dir = ws.join("LinkedShoot");
        write_sample_png(&watched_dir.join("shot_a.png"), 120, 80, false);
        write_sample_png(&watched_dir.join("shot_b.png"), 90, 90, false);

        let lf_src = svc.link_folder(&watched_dir).expect("link_folder");
        assert_eq!(lf_src.kind, SourceKind::LinkedFolder);
        assert_eq!(lf_src.image_count, 2);

        let imgs = svc
            .query_images(Some(&lf_src.id), None, &FacetFilter::default(), 0, 10)
            .unwrap();
        let shot_a = imgs.iter().find(|r| r.file_name == "shot_a.png").unwrap();
        svc.set_rating(&lf_src.id, std::slice::from_ref(&shot_a.id), Some(5))
            .unwrap();

        // Move `shot_a.png` into a subfolder `Sub/shot_a.png`: sync detects unique `(name, size)` move and preserves 5★ rating & ID!
        let sub_dir = watched_dir.join("Sub");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::rename(watched_dir.join("shot_a.png"), sub_dir.join("shot_a.png")).unwrap();

        let sync_rep = svc.synchronize_source(Some(&lf_src.id)).unwrap();
        assert_eq!(sync_rep.moved, 1);
        let imgs_after = svc
            .query_images(Some(&lf_src.id), None, &FacetFilter::default(), 0, 10)
            .unwrap();
        let moved_a = imgs_after
            .iter()
            .find(|r| r.id == shot_a.id)
            .expect("row ID preserved across move");
        assert_eq!(moved_a.rating, 5);
        assert!(moved_a.path.ends_with("shot_a.png"));

        // 2. Legacy `SpektraLab Library -> .spkcatalog` Migration (`MacLibraryMove` parity)
        let orig_dir = ws.join("LegacyOriginals");
        let f1_path = orig_dir.join("old_1.png");
        let f2_path = orig_dir.join("old_2.png");
        write_sample_png(&f1_path, 50, 50, false);
        write_sample_png(&f2_path, 60, 60, false);
        let f1_bytes_before = std::fs::read(&f1_path).unwrap();

        let mut custom_edit = FrameEdit::default();
        custom_edit.film_stock = "kodak_ektar_100".to_owned();

        let manifest = LegacyLibraryManifest {
            frames: vec![
                LegacyFrameEntry {
                    id: Uuid::new_v4(),
                    file_path: Some(f1_path.clone()),
                    imported_at_ms: 1_700_000_000_000,
                    is_favourite: true,
                    is_demo: false,
                    is_composite: false,
                    copied_in_originals: true,
                    edit: Some(custom_edit),
                },
                LegacyFrameEntry {
                    id: Uuid::new_v4(),
                    file_path: Some(f2_path.clone()),
                    imported_at_ms: 1_700_000_120_000, // 2 minutes later -> 2nd Recent Import batch!
                    is_favourite: false,
                    is_demo: false,
                    is_composite: false,
                    copied_in_originals: false,
                    edit: None,
                },
            ],
            linked_folders: Vec::new(),
        };

        {
            let mut mig = svc.migrator().lock();
            mig.set_destination(ws.join("Migrated Library.spkcatalog"));
            let phase = mig.evaluate(&manifest).clone();
            match phase {
                MigrationPhase::Offered(summary) => {
                    assert_eq!(summary.candidate_pictures, 2);
                    assert_eq!(summary.recent_import_batches, 2);
                    assert_eq!(summary.favourites, 1);
                }
                other => panic!("Expected Offered phase, got {other:?}"),
            }
        }

        let (mig_src, outcome) = svc.run_legacy_migration(&manifest).expect("run migration");
        assert_eq!(outcome.moved, 2);
        assert_eq!(outcome.imports, 2);
        assert_eq!(outcome.favourites, 1);
        assert_eq!(mig_src.image_count, 2);
        assert_eq!(
            std::fs::read(&f1_path).unwrap(),
            f1_bytes_before,
            "Legacy Originals must stay untouched in place"
        );

        // Re-evaluating after migration returns `Idle` (`moved.json` prevents re-prompting!)
        assert_eq!(
            *svc.migrator().lock().evaluate(&manifest),
            MigrationPhase::Idle
        );
    }

    #[test]
    fn capture_one_cocatalogdb_and_cosessiondb_strictly_read_only_snapshot_import() {
        let (tmp, svc) = make_test_service();
        let ws = tmp.path();

        // Build a synthetic Capture One 16.8 `.cocatalog` matching `tools/variant_c1_fixture.py`!
        let c1_photos = ws.join("C1Photos");
        write_sample_png(&c1_photos.join("A.png"), 400, 300, false);
        write_sample_png(&c1_photos.join("B.png"), 400, 300, false);
        write_sample_png(&c1_photos.join("C.png"), 400, 300, false);

        let c1_pkg = ws.join("Synthetic16_8.cocatalog");
        std::fs::create_dir_all(&c1_pkg).unwrap();
        let c1_db_path = c1_pkg.join("Synthetic16_8.cocatalogdb");

        {
            let c = Connection::open(&c1_db_path).unwrap();
            c.execute_batch(
                "CREATE TABLE ZVERSIONINFO (Z_ENT INT, Z_PK INT PRIMARY KEY, ZVERSIONSTRING TEXT);
                 CREATE TABLE ZDOCUMENTCONTENT (Z_ENT INT, Z_PK INT PRIMARY KEY, ZDOCUMENTUUID TEXT, ZROOTCOLLECTION INT);
                 CREATE TABLE ZPATHLOCATION (Z_ENT INT, Z_PK INT PRIMARY KEY, ZWINROOT TEXT, ZMACROOT TEXT, ZRELATIVEPATH TEXT, ZISRELATIVE INT, ZVOLUME TEXT);
                 CREATE TABLE ZIMAGE (Z_ENT INT, Z_PK INT PRIMARY KEY, ZIMAGEUUID TEXT, ZIMAGEFILENAME TEXT, ZDISPLAYNAME TEXT, ZIMAGELOCATION INT, ZISINSIDECATALOG INT, ZISTRASHED INT, ZWIDTH INT, ZHEIGHT INT, ZEXP_DATE REAL, ZCAMERA_MAKE TEXT, ZCAMERA_MODEL TEXT, ZLENS TEXT, ZISO REAL);
                 CREATE TABLE ZVARIANT (Z_ENT INT, Z_PK INT PRIMARY KEY, ZINDEX INT, ZVARIANTUUID TEXT, ZIMAGE INT, ZCOMBINEDSETTINGS INT);
                 CREATE TABLE ZVARIANTLAYER (Z_ENT INT, Z_PK INT PRIMARY KEY, ZVARIANT INT, ZROTATION REAL, ZFLIP INT, ZORIENTATION INT, ZCROPX REAL, ZCROPY REAL, ZCROPWIDTH REAL, ZCROPHEIGHT REAL);
                 CREATE TABLE ZVARIANTMETADATA (Z_ENT INT, Z_PK INT PRIMARY KEY, ZLAYER INT, ZBASIC_RATING INT, ZCOLOR_TAG_INDEX INT);
                 CREATE TABLE ZCOLLECTION (Z_ENT INT, Z_PK INT PRIMARY KEY, ZUUID TEXT, ZNAME TEXT, ZPARENT INT, ZCOLLECTIONINDEX INT, ZFOLDERLOCATION INT, ZALLIMAGESCOLLECTION INT, ZLASTIMPORTSCOLLECTION INT, ZLASTCAPTURESCOLLECTION INT, ZTRASHCOLLECTION INT);
                 CREATE TABLE ZIMAGEINCOLLECTION (Z_ENT INT, Z_PK INT PRIMARY KEY, ZCOLLECTION INT, ZIMAGE INT);

                 INSERT INTO ZVERSIONINFO VALUES (32, 1, '16.8.6.25 Pro Windows');
                 INSERT INTO ZDOCUMENTCONTENT VALUES (34, 1, '22222222-3333-4444-5555-666666666666', 1);",
            )
            .unwrap();

            let win_drive = format!("{}\\", &c1_photos.to_string_lossy()[0..2]);
            let rel = c1_photos.to_string_lossy()[3..].to_owned();
            c.execute(
                "INSERT INTO ZPATHLOCATION VALUES (38, 3, ?1, NULL, ?2, 0, ?1)",
                params![win_drive, rel],
            )
            .unwrap();

            c.execute_batch(
                "INSERT INTO ZIMAGE VALUES
                    (12, 1, 'IMG-A', 'A.png', 'A', 3, 0, 0, 400, 300, 1704757144.0, 'Hasselblad', 'X2D 100C', 'XCD 55V', 64),
                    (12, 2, 'IMG-B', 'B.png', 'B', 3, 0, 0, 400, 300, 1704757148.0, 'Leica', 'M11', 'Summilux 35', 100),
                    (12, 3, 'IMG-C', 'C.png', 'C', 3, 0, 1, 400, 300, 1704757200.0, 'Nikon', 'Z8', '50mm f/1.2', 400);
                 INSERT INTO ZVARIANT VALUES
                    (15, 1, 127, 'VAR-A1', 1, 101),
                    (15, 2, 255, 'VAR-A2', 1, 102),
                    (15, 3, 127, 'VAR-B1', 2, 103),
                    (15, 4, 127, 'VAR-C1', 3, 104);
                 INSERT INTO ZVARIANTLAYER VALUES
                    (20, 101, 1, 1.5, 0, 1, 0.1, 0.1, 0.8, 0.8),
                    (20, 102, 2, 0.0, 1, 6, NULL, NULL, NULL, NULL),
                    (20, 103, 3, 0.0, 0, 1, NULL, NULL, NULL, NULL),
                    (20, 104, 4, 0.0, 0, 1, NULL, NULL, NULL, NULL);
                 INSERT INTO ZVARIANTMETADATA VALUES
                    (13, 101, 101, 0, 0),
                    (13, 102, 102, 4, 7),
                    (13, 103, 103, 3, 2),
                    (13, 104, 104, 2, 1);
                 INSERT INTO ZCOLLECTION VALUES
                    (7, 1, 'COL-ROOT', 'root', NULL, 0, NULL, 2, 3, 4, 5),
                    (40, 2, 'COL-ALL', 'All Images', 1, 1, NULL, NULL, NULL, NULL, NULL),
                    (8, 3, 'COL-RI', 'Recent Imports', 1, 2, NULL, NULL, NULL, NULL, NULL),
                    (8, 4, 'COL-RC', 'Recent Captures', 1, 3, NULL, NULL, NULL, NULL, NULL),
                    (11, 5, 'COL-TRASH', 'Trash', 1, 4, NULL, NULL, NULL, NULL, NULL),
                    (2, 10, 'COL-HERO', 'Hero Selects', NULL, 1, NULL, NULL, NULL, NULL, NULL);
                 INSERT INTO ZIMAGEINCOLLECTION VALUES (47, 1, 10, 1), (47, 2, 10, 2);",
            )
            .unwrap();
        }

        // Backdate `mtime` slightly and record exact bytes, mtime, and package file listing BEFORE opening!
        let fixed_mtime = SystemTime::now() - Duration::from_secs(3600);
        {
            let f = std::fs::File::options().write(true).open(&c1_db_path).unwrap();
            f.set_modified(fixed_mtime).unwrap();
        }
        let bytes_before = std::fs::read(&c1_db_path).unwrap();
        let mtime_before = std::fs::metadata(&c1_db_path).unwrap().modified().unwrap();
        let entries_before: Vec<_> = std::fs::read_dir(&c1_pkg)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();

        // Open Capture One catalog via `SpkStorageService`
        let snap = read_capture_one_snapshot(&c1_pkg).expect("read snapshot");
        assert_eq!(snap.probe.image_count, 2); // IMG-A & IMG-B active; IMG-C trashed!
        assert_eq!(snap.probe.variant_count, 4);
        assert_eq!(
            snap.images[0].variants[0].geometry.crop_rect,
            Some([0.1, 0.1, 0.8, 0.8])
        );
        assert!((snap.images[0].variants[0].geometry.rotation_deg - 1.5).abs() < 1e-5);

        let c1_src = svc.open_capture_one(&c1_pkg).expect("open_capture_one");
        assert_eq!(c1_src.kind, SourceKind::CaptureOneCatalog);
        assert!(c1_src.read_only);
        assert_eq!(c1_src.image_count, 2);

        // Verify 3 cells in All Images (`VAR-A1` 0★, `VAR-A2` 4★ Purple, `VAR-B1` 3★ Orange) + 1 trashed (`IMG-C`)
        let all_cells = svc
            .query_images(Some(&c1_src.id), None, &FacetFilter::default(), 0, 50)
            .unwrap();
        assert_eq!(all_cells.len(), 3);
        let var_a2 = all_cells
            .iter()
            .find(|c| c.id == "IMG-A#VAR-A2")
            .expect("VAR-A2 cell");
        assert_eq!(var_a2.rating, 4);
        assert_eq!(var_a2.color_label, ColourLabel::Purple);

        // Override `VAR-B1` rating locally in mirror -> 5★, then pass `None` (`null`) -> hands back to C1's 3★!
        svc.set_rating(&c1_src.id, &["IMG-B".to_owned()], Some(5))
            .unwrap();
        assert_eq!(
            svc.find_image_record(&c1_src.id, "IMG-B").unwrap().rating,
            5
        );
        svc.set_rating(&c1_src.id, &["IMG-B".to_owned()], None)
            .unwrap();
        assert_eq!(
            svc.find_image_record(&c1_src.id, "IMG-B").unwrap().rating,
            3
        );

        // Refuses mutating Capture One trash or importing into Capture One
        assert!(svc
            .set_trashed(&c1_src.id, &["IMG-B".to_owned()], true)
            .is_err());

        // ASSERT ZERO MUTATION ON CAPTURE ONE PACKAGE (bytes, mtime, no -wal/-shm sidecars created)!
        let bytes_after = std::fs::read(&c1_db_path).unwrap();
        let mtime_after = std::fs::metadata(&c1_db_path).unwrap().modified().unwrap();
        let entries_after: Vec<_> = std::fs::read_dir(&c1_pkg)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(bytes_before, bytes_after, "Capture One DB bytes must be untouched");
        assert_eq!(mtime_before, mtime_after, "Capture One DB mtime must be untouched");
        assert_eq!(
            entries_before, entries_after,
            "Zero -wal/-shm files may be created inside .cocatalog"
        );

        // Also verify Capture One `.cosessiondb` read-only session import (skipping `CaptureOne/` and `Trash/`)
        let c1_sess_dir = ws.join("FashionShoot");
        write_sample_png(&c1_sess_dir.join("Capture").join("look1.png"), 100, 100, false);
        write_sample_png(
            &c1_sess_dir.join("CaptureOne").join("Cache").join("proxy.png"),
            32,
            32,
            false,
        );
        write_sample_png(&c1_sess_dir.join("Trash").join("reject.png"), 100, 100, false);
        let cosess_file = c1_sess_dir.join("FashionShoot.cosessiondb");
        std::fs::write(
            &cosess_file,
            r#"{"uuid":"77777777-8888-4999-aaaa-bbbbbbbbbbbb"}"#,
        )
        .unwrap();
        let sess_summary = svc.open_capture_one(&c1_sess_dir).expect("open cosessiondb");
        assert_eq!(sess_summary.kind, SourceKind::CaptureOneSession);
        assert_eq!(
            sess_summary.image_count, 1,
            "Must index Capture/look1.png while skipping CaptureOne/ and Trash/"
        );
    }

    #[test]
    fn sqlite_256_history_cap_undo_redo_go_to_step_and_clear_history() {
        let (_tmp, svc) = make_test_service();
        let img = "standalone-photo-1";

        // Push 265 distinct edits -> capped at `MAX_HISTORY_STEPS = 256`
        for step in 1..=265 {
            let mut e = FrameEdit::default();
            e.exposure_compensation_ev = (step as f32) * 0.01;
            svc.save_frame_edit(img, &e, &format!("Exposure {step}"), "user")
                .unwrap();
        }
        let entries = svc.list_history(img).unwrap();
        assert_eq!(entries.len(), MAX_HISTORY_STEPS);
        assert_eq!(entries.first().unwrap().id, 10); // seqs 1..=9 trimmed, 10..=265 kept!
        assert_eq!(entries.last().unwrap().id, 265);

        let view = svc.view_history(img).unwrap().unwrap();
        assert!(view.has_earlier_trimmed);
        assert!(view.can_undo);
        assert!(!view.can_redo);

        // Undo twice (265 -> 264 -> 263), then Redo once (263 -> 264)
        let u1 = svc.undo(img).unwrap().unwrap();
        assert_eq!(u1.entry.id, 264);
        let u2 = svc.undo(img).unwrap().unwrap();
        assert_eq!(u2.entry.id, 263);
        assert!((svc.load_frame_edit(img).unwrap().exposure_compensation_ev - 2.63).abs() < 1e-4);

        let r1 = svc.redo(img).unwrap().unwrap();
        assert_eq!(r1.entry.id, 264);

        // `go_to_step(200)` preserves forward Redo steps (201..=265) until a new edit is committed!
        let jumped = svc.go_to_step(img, 200).unwrap();
        assert_eq!(jumped.entry.id, 200);
        assert_eq!(svc.list_history(img).unwrap().len(), MAX_HISTORY_STEPS);
        assert_eq!(svc.view_history(img).unwrap().unwrap().can_redo, true);

        // Now save a new edit at cursor 200 -> truncates 201..=265 and appends 201!
        let mut branch_edit = FrameEdit::default();
        branch_edit.film_stock = "kodak_tri_x_400".to_owned();
        svc.save_frame_edit(img, &branch_edit, "Tri-X", "user")
            .unwrap();
        let after_branch = svc.view_history(img).unwrap().unwrap();
        assert_eq!(after_branch.cursor_id, 201);
        assert_eq!(after_branch.last_id, 201);
        assert!(!after_branch.can_redo);

        // `clear_history` promotes current state to sole `"Original"` entry
        svc.clear_history(img).unwrap();
        let cleared = svc.view_history(img).unwrap().unwrap();
        assert_eq!(cleared.entries.len(), 1);
        assert_eq!(cleared.entries[0].label, "Original");
        assert!(!cleared.can_undo);
        assert!(!cleared.can_redo);
        assert_eq!(svc.load_frame_edit(img).unwrap().film_stock, "kodak_tri_x_400");
    }

    #[test]
    fn settings_clipboard_partial_paste_preserves_geometry_and_masks_plus_presets_luts_watermarks_lru() {
        let (tmp, svc) = make_test_service();
        let ws = tmp.path();

        // 1. `SettingsClipboard`: 19 offered, 14 default, `"Mask layers are not copied."`
        assert_eq!(ClipboardGroup::OFFERED.len(), 19);
        assert_eq!(svc.clipboard().remembered_groups().len(), 14);
        assert_eq!(SettingsClip::MASK_NOTE, MASK_LAYERS_NOT_COPIED_NOTE);

        let mut src_edit = FrameEdit::default();
        src_edit.film_stock = "cinestill_800t".to_owned();
        src_edit.print_stock = "kodak_endura_premier".to_owned();
        src_edit.exposure_compensation_ev = 1.25;
        src_edit.adjustments.contrast = 22.0;
        src_edit.adjustments.lut = Some(Lut3dRef {
            id: "0123456789abcdef0123456789abcdef".to_owned(),
            name: "TealOrange".to_owned(),
            enabled: true,
            intensity: 80.0,
        });
        src_edit.crop = CropState {
            crop_x: 0.2,
            crop_y: 0.2,
            crop_w: 0.5,
            crop_h: 0.5,
            rotation_deg: 12.0,
            ..CropState::default()
        };
        src_edit.decode.white_balance = WhiteBalancePreset::AsShot;
        src_edit.decode.temperature_as_shot = true;
        src_edit.decode.temperature_k = 3200.0; // Source camera's As Shot K
        src_edit.masks.push(MaskLayer {
            id: Uuid::new_v4(),
            name: "Source Sky".to_owned(),
            stage: MaskStage::Scene,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.0,
            made_on: MaskMadeOn::default(),
            parts: vec![MaskPart {
                id: Uuid::new_v4(),
                op: MaskCombineOp::Add,
                inverted: false,
                enabled: true,
                geometry: MaskGeometry::Brush(Vec::new()),
            }],
            scene_exposure_ev: -1.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: Default::default(),
        });
        src_edit.repairs.push(RepairItem {
            id: Uuid::new_v4(),
            enabled: true,
            sensitivity: 50.0,
            kind: RepairKind::Dust {
                center: [0.3, 0.3],
                radius: 0.01,
                source_offset: [0.05, 0.0],
            },
        });
        src_edit.watermarks.push(WatermarkPlacement {
            id: Uuid::new_v4(),
            enabled: true,
            stage: WatermarkStage::Full,
            anchor: WatermarkAnchor::BottomRight,
            offset_x: 0.02,
            offset_y: 0.02,
            scale: 0.15,
            opacity: 0.8,
            fill: WatermarkFill::Text {
                content: "© Studio".to_owned(),
                font_family: "Segoe UI".to_owned(),
                bold: true,
                colour_rgba: [255, 255, 255, 255],
            },
        });

        let target_mask_id = Uuid::new_v4();
        let mut target_edit = FrameEdit::default();
        target_edit.crop = CropState {
            crop_x: 0.05,
            crop_y: 0.10,
            crop_w: 0.90,
            crop_h: 0.80,
            rotation_deg: -3.5,
            ..CropState::default()
        };
        target_edit.print_crop.crop_w = 0.85;
        target_edit.decode.temperature_as_shot = true;
        target_edit.decode.temperature_k = 6500.0; // Target camera's own As Shot K!
        target_edit.masks.push(MaskLayer {
            id: target_mask_id,
            name: "Target Subject".to_owned(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 0.9,
            feather: 0.01,
            made_on: MaskMadeOn::default(),
            parts: Vec::new(),
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: Default::default(),
        });

        // Copy only `FilmAndPaper`, `Light`, and `DecodeTemperature`
        let clip = svc.clipboard().copy_with_groups(
            BTreeSet::from([
                ClipboardGroup::FilmAndPaper,
                ClipboardGroup::Light,
                ClipboardGroup::DecodeTemperature,
            ]),
            src_edit.clone(),
            "DSC0001.ARW",
            Some(1.5),
        );
        assert!(clip.settings.masks.is_empty(), "Clip never holds masks");

        let (pasted, _) = svc.clipboard().paste_onto(&target_edit, None).unwrap();
        assert_eq!(pasted.film_stock, "cinestill_800t");
        assert_eq!(pasted.adjustments.contrast, 22.0);
        // Unselected `FilmExposure` was NOT copied!
        assert_eq!(pasted.exposure_compensation_ev, 0.0);
        // `As Shot` mode preserved target camera's own 6500 K!
        assert_eq!(pasted.decode.temperature_k, 6500.0);
        // Target's `crop`, `print_crop`, and `masks` are 100% untouched!
        assert_eq!(pasted.crop, target_edit.crop);
        assert_eq!(pasted.print_crop, target_edit.print_crop);
        assert_eq!(pasted.masks.len(), 1);
        assert_eq!(pasted.masks[0].id, target_mask_id);

        // 2. Saved `Combinations` (`look-presets.json`: strips LUT & Repair + Undo Delete)
        let full_clip = SettingsClip::new(
            ClipboardGroup::OFFERED.into_iter().collect(),
            src_edit,
            "DSC0001.ARW",
            Some(1.5),
        );
        let comb = svc
            .combinations()
            .save("Night Tungsten", &full_clip)
            .expect("save combination");
        assert!(!comb.clip.groups.contains(&ClipboardGroup::Lut));
        assert!(!comb.clip.groups.contains(&ClipboardGroup::Repair));
        assert!(comb.clip.settings.adjustments.lut.is_none());
        assert!(svc.combinations().delete(comb.id).unwrap());
        assert!(svc.combinations().list().is_empty());
        let restored = svc.combinations().restore_deleted().unwrap().unwrap();
        assert_eq!(restored.id, comb.id);

        // 3. Layer 2 `EditPresets` (`edit-presets.json`: favourites ordering + partial group apply)
        let mut l2 = target_edit.adjustments.clone();
        l2.exposure = 0.75;
        l2.saturation = -35.0;
        let p_a = svc
            .edit_presets()
            .save("Moody Light", BTreeSet::from([EditPresetGroup::Light]), &l2, None)
            .unwrap();
        let p_b = svc
            .edit_presets()
            .save(
                "Muted Colour",
                BTreeSet::from([EditPresetGroup::Colour]),
                &l2,
                None,
            )
            .unwrap();
        svc.edit_presets().toggle_favourite(p_b.id).unwrap();
        let ordered = svc.edit_presets().list_ordered();
        assert_eq!(ordered[0].id, p_b.id, "Starred preset sorts first");
        let applied_l2 = p_a.applied_to(&Default::default());
        assert!((applied_l2.exposure - 0.75).abs() < 1e-6);
        assert!((applied_l2.saturation - 0.0).abs() < 1e-6);

        // 4. `.cube` 3D LUT Parser -> `"SPKLUT01"` roundtrip & self-healing `LutStore`
        let id17 = CubeLutData::identity(17, LutEncoding::DisplayP3).unwrap();
        let cube_txt = format!(
            "# SpektraLab-WinRust Test LUT\nTITLE \"Warm 17\"\nDOMAIN_MIN -0.1 0.0 0.0\nDOMAIN_MAX 1.1 1.0 1.0\nLUT_3D_SIZE 17\n{}",
            CubeParser::format_cube_text(&id17, None)
                .lines()
                .skip(1)
                .collect::<Vec<_>>()
                .join("\n")
        );
        let (parsed_lut, title) =
            CubeParser::parse_bytes(cube_txt.as_bytes(), LutEncoding::DisplayP3)
                .expect("parse .cube");
        assert_eq!(title.as_deref(), Some("Warm 17"));
        assert_eq!(parsed_lut.size, 17);
        assert!((parsed_lut.domain_min[0] - (-0.1)).abs() < 1e-6);

        let spklut_bytes = parsed_lut.to_spklut_bytes();
        assert_eq!(&spklut_bytes[..8], &SPKLUT_MAGIC);
        let roundtrip_lut = CubeLutData::from_spklut_bytes(
            &spklut_bytes,
            LutEncoding::DisplayP3,
            Some(&parsed_lut.id),
        )
        .expect("SPKLUT01 roundtrip");
        assert_eq!(roundtrip_lut, parsed_lut);

        // Rejects 1D LUTs and >65 size
        assert_eq!(
            CubeParser::parse_bytes(b"LUT_1D_SIZE 256\n", LutEncoding::SRgb),
            Err(CubeLutRefusal::NotThreeD)
        );
        assert_eq!(
            CubeParser::parse_bytes(b"LUT_3D_SIZE 66\n", LutEncoding::SRgb),
            Err(CubeLutRefusal::TooLarge)
        );

        // Import into `LutStore`, verify duplicate detection & missing-file self-healing
        let cube_path = ws.join("Warm17.cube");
        std::fs::write(&cube_path, cube_txt.as_bytes()).unwrap();
        let added = match svc.luts().import_cube_file(&cube_path, LutEncoding::DisplayP3) {
            LutImportOutcome::Added(a) => a,
            other => panic!("Expected Added, got {other:?}"),
        };
        assert!(matches!(
            svc.luts().import_cube_file(&cube_path, LutEncoding::DisplayP3),
            LutImportOutcome::Refused(CubeLutRefusal::Duplicate { .. })
        ));
        // Delete `.spklut` behind store's back and reload -> re-importing restores & heals!
        std::fs::remove_file(svc.luts().spklut_path(&added.id)).unwrap();
        let reloaded_luts = LutStore::new(svc.luts().folder());
        assert!(!reloaded_luts.is_present(&added.id));
        assert!(matches!(
            reloaded_luts.import_cube_file(&cube_path, LutEncoding::DisplayP3),
            LutImportOutcome::Restored(_)
        ));
        assert!(reloaded_luts.load_lut_data(&added.id).is_some());

        // 5. `WatermarkStore`: rejects opaque PNG, accepts transparent PNG, deduplicates by SHA-256
        let opaque_png = ws.join("opaque.png");
        let trans_png = ws.join("sig.png");
        write_sample_png(&opaque_png, 120, 60, false);
        write_sample_png(&trans_png, 120, 60, true);

        assert_eq!(
            svc.watermarks().add_file(&opaque_png),
            Err(WatermarkRefusal::AllOpaque)
        );
        let wm_new = match svc.watermarks().add_file(&trans_png).unwrap() {
            WatermarkAdded::New(m) => m,
            other => panic!("Expected New watermark, got {other:?}"),
        };
        assert_eq!(
            svc.watermarks().add_file(&trans_png).unwrap(),
            WatermarkAdded::Existing(wm_new.clone())
        );
        assert!(svc
            .watermarks()
            .bitmap_premultiplied_rgba8(wm_new.id, Some(60))
            .is_some());

        // 6. 3-tier `LruDiskCache`: byte-accurate eviction + pinned protection across tiers
        svc.lru_cache().set_budget_bytes(CacheTier::SpkFullTiles, 1000);
        svc.lru_cache()
            .put_bytes(CacheTier::SpkFullTiles, "tile_1.spkfull", &[1u8; 400])
            .unwrap();
        svc.lru_cache().pin(CacheTier::SpkFullTiles, "tile_1.spkfull");
        svc.lru_cache()
            .put_bytes(CacheTier::SpkFullTiles, "tile_2.spkfull", &[2u8; 400])
            .unwrap();
        // Adding `tile_3` (400 B -> 1200 B > 1000 B) must evict `tile_2` while sparing pinned `tile_1`!
        svc.lru_cache()
            .put_bytes(CacheTier::SpkFullTiles, "tile_3.spkfull", &[3u8; 400])
            .unwrap();
        assert!(
            svc.lru_cache()
                .contains(CacheTier::SpkFullTiles, "tile_1.spkfull"),
            "Pinned entry must never be evicted"
        );
        assert!(
            !svc.lru_cache()
                .contains(CacheTier::SpkFullTiles, "tile_2.spkfull"),
            "Oldest unpinned entry must be evicted"
        );
        assert!(svc
            .lru_cache()
            .contains(CacheTier::SpkFullTiles, "tile_3.spkfull"));
        svc.lru_cache().unpin(CacheTier::SpkFullTiles, "tile_1.spkfull");

        let _ = ConvexQuad::default();
    }

    #[test]
    fn windows_named_pipe_agent_server_cli_and_mcp_all_16_tools_roundtrip() {
        let (tmp, svc) = make_test_service();
        let ws = tmp.path();

        let photos_dir = ws.join("AgentPhotos");
        write_sample_png(&photos_dir.join("neg_01.png"), 96, 64, false);
        write_sample_png(&photos_dir.join("neg_02.png"), 96, 64, false);
        let folder_link_dir = ws.join("AgentLinkedFolder");
        write_sample_png(&folder_link_dir.join("linked_01.png"), 64, 64, false);

        let pipe_name = format!(r"\\.\pipe\SpektraLab-WinRust-Agent-Test-{}", Uuid::new_v4());
        let client = AgentPipeClient::new(&pipe_name).with_timeout(Duration::from_millis(500));

        // 0. Before server starts: offline call returns exit code `1` (`AgentError::Failed`),
        //    while local validation error returns exit code `2` without needing the server!
        let (offline_code, _) = AgentCli::run_with_client(&["list_sources".to_owned()], &client);
        assert_eq!(offline_code, 1, "Offline pipe must exit with code 1");

        let (bad_tool_code, _) = AgentCli::run_with_client(&["no_such_tool".to_owned()], &client);
        assert_eq!(bad_tool_code, 2, "Unknown tool must exit with code 2");

        let (tools_code, tools_out) = AgentCli::run_with_client(&["tools".to_owned()], &client);
        assert_eq!(tools_code, 0);
        let tools_arr: Value = serde_json::from_str(&tools_out).unwrap();
        assert_eq!(tools_arr.as_array().unwrap().len(), 16);

        // Start live Windows Named Pipe server (`allow_agent_access = false` initially!)
        let (server, dispatcher) = svc
            .start_agent_server(Some(pipe_name.clone()), false)
            .expect("start named pipe server");

        // Duplicate server bind on same pipe name must be refused!
        assert!(AgentServer::start_with_dispatcher(pipe_name.clone(), Arc::clone(&dispatcher)).is_err());

        // 1. Gate closed (`allow_agent_access = false`) -> CLI exits `2` (`Refused`)!
        let (gate_code, gate_out) =
            AgentCli::run_with_client(&["list_sources".to_owned()], &client);
        assert_eq!(gate_code, 2);
        assert!(gate_out.contains("Agent access is off"));

        // Enable `allow_agent_access = true` dynamically (zero server restart!)
        dispatcher.set_allow_agent_access(true);

        let call_cli_ok = |tool: &str, args: Value| -> Value {
            let argv = vec![tool.to_owned(), serde_json::to_string(&args).unwrap()];
            let (code, out) = AgentCli::run_with_client(&argv, &client);
            assert_eq!(code, 0, "CLI {tool} failed (code={code}): {out}");
            let v: Value = serde_json::from_str(&out).unwrap();
            assert_eq!(v["ok"], json!(true));
            v["result"].clone()
        };

        // Exercise ALL 16 tools across the live Windows Named Pipe!
        // (1) `list_sources` (empty initially)
        let r_sources0 = call_cli_ok("list_sources", json!({}));
        assert_eq!(r_sources0["sources"].as_array().unwrap().len(), 0);

        // (2) `create_catalog`
        let cat_parent = ws.join("AgentCatalogs");
        std::fs::create_dir_all(&cat_parent).unwrap();
        let r_cat = call_cli_ok(
            "create_catalog",
            json!({ "name": "AgentCat", "folder": cat_parent.to_string_lossy() }),
        );
        let cat_id = r_cat["source"]["id"].as_str().unwrap().to_owned();

        // (3) `create_session`
        let sess_parent = ws.join("AgentSessions");
        std::fs::create_dir_all(&sess_parent).unwrap();
        let r_sess = call_cli_ok(
            "create_session",
            json!({ "name": "AgentSess", "folder": sess_parent.to_string_lossy() }),
        );
        let sess_id = r_sess["source"]["id"].as_str().unwrap().to_owned();
        assert!(!sess_id.is_empty());

        // (4) `open_source` (open linked folder by path, then re-select `cat_id` by id)
        let r_open_folder = call_cli_ok(
            "open_source",
            json!({ "path": folder_link_dir.to_string_lossy() }),
        );
        assert_eq!(r_open_folder["source"]["image_count"], json!(1));
        let r_open_cat = call_cli_ok("open_source", json!({ "id": cat_id }));
        assert_eq!(r_open_cat["source"]["selected"], json!(true));

        // (5) `import_images`
        let r_imp = call_cli_ok(
            "import_images",
            json!({
                "paths": [photos_dir.to_string_lossy()],
                "source": cat_id,
                "mode": "reference"
            }),
        );
        assert_eq!(r_imp["added"], json!(2));

        // (6) `list_collections`
        let r_cols = call_cli_ok("list_collections", json!({ "source": cat_id }));
        assert!(!r_cols["collections"].as_array().unwrap().is_empty());

        // (7) `list_images`
        let r_imgs = call_cli_ok("list_images", json!({ "source": cat_id, "limit": 10 }));
        assert_eq!(r_imgs["total"], json!(2));
        let pic_0 = r_imgs["images"][0]["id"].as_str().unwrap().to_owned();
        let pic_1 = r_imgs["images"][1]["id"].as_str().unwrap().to_owned();

        // (8) `set_rating` & (9) `set_color_label`
        let r_rate = call_cli_ok("set_rating", json!({ "images": [pic_0], "rating": 4 }));
        assert_eq!(r_rate["rated"], json!(1));
        let r_col = call_cli_ok(
            "set_color_label",
            json!({ "images": [pic_0], "color": "green" }),
        );
        assert_eq!(r_col["labelled"], json!(1));

        // Verify filtered `list_images` finds `pic_0`
        let r_filt = call_cli_ok(
            "list_images",
            json!({ "source": cat_id, "min_rating": 4, "color_labels": ["green"] }),
        );
        assert_eq!(r_filt["total"], json!(1));

        // (10) `trash_images` & (11) `restore_images`
        let r_trash = call_cli_ok("trash_images", json!({ "images": [pic_1] }));
        assert_eq!(r_trash["trashed"], json!(1));
        assert_eq!(
            call_cli_ok("list_images", json!({ "source": cat_id }))["total"],
            json!(1)
        );
        let r_restore = call_cli_ok("restore_images", json!({ "images": [pic_1] }));
        assert_eq!(r_restore["restored"], json!(1));
        assert_eq!(
            call_cli_ok("list_images", json!({ "source": cat_id }))["total"],
            json!(2)
        );

        // (12) `list_stocks`
        let r_stocks = call_cli_ok("list_stocks", json!({}));
        assert_eq!(r_stocks["films"].as_array().unwrap().len(), 121);
        assert_eq!(r_stocks["papers"].as_array().unwrap().len(), 9);

        // (13) `get_develop` & (14) `set_develop` (plus pairing refusal -> exit code 2!)
        let r_dev0 = call_cli_ok("get_develop", json!({ "image": pic_0 }));
        assert_eq!(r_dev0["film"], json!("kodak_portra_400"));

        let (bad_pair_code, _) = AgentCli::run_with_client(
            &[
                "set_develop".to_owned(),
                json!({
                    "image": pic_0,
                    "film": "fujifilm_velvia_50",
                    "paper": "kodak_portra_endura"
                })
                .to_string(),
            ],
            &client,
        );
        assert_eq!(
            bad_pair_code, 2,
            "Slide film + print paper pairing must refuse with exit code 2"
        );

        let r_set_dev = call_cli_ok(
            "set_develop",
            json!({
                "image": pic_0,
                "film": "kodak_ektar_100",
                "paper": "kodak_endura_premier",
                "film_exposure_ev": 0.75
            }),
        );
        assert_eq!(r_set_dev["film"], json!("kodak_ektar_100"));
        assert_eq!(r_set_dev["paper"], json!("kodak_endura_premier"));

        // (15) `list_recipes` & (16) `export_images`
        let r_recipes = call_cli_ok("list_recipes", json!({}));
        assert_eq!(r_recipes["recipes"].as_array().unwrap().len(), 5);

        let export_out_dir = ws.join("AgentExports");
        let r_export = call_cli_ok(
            "export_images",
            json!({
                "images": [pic_0],
                "recipe": "PNG · sRGB",
                "folder": export_out_dir.to_string_lossy()
            }),
        );
        assert_eq!(r_export["saved"], json!(1));
        let exported_file = PathBuf::from(
            r_export["pictures"][0]["file"]
                .as_str()
                .expect("exported file path"),
        );
        assert!(exported_file.is_file());

        // Verify MCP JSON-RPC 2.0 server (`initialize`, `notifications/initialized`, `tools/list`, `tools/call`)
        // over simulated stdio stream connected to the live Windows Named Pipe!
        let mcp = SpkStorageService::make_mcp_server(Some(pipe_name.clone()));
        let mcp_input = [
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2025-06-18" }
            })
            .to_string(),
            json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            })
            .to_string(),
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list"
            })
            .to_string(),
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "get_develop",
                    "arguments": { "image": pic_0 }
                }
            })
            .to_string(),
        ]
        .join("\n")
            + "\n";

        let mut mcp_stdout = Vec::new();
        let exit_mcp = mcp.serve_stdio(std::io::Cursor::new(mcp_input.into_bytes()), &mut mcp_stdout);
        assert_eq!(exit_mcp, 0);

        let mcp_lines: Vec<Value> = String::from_utf8(mcp_stdout)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        // 3 replies (`notifications/initialized` produces NO reply!)
        assert_eq!(mcp_lines.len(), 3);
        assert_eq!(mcp_lines[0]["id"], json!(1));
        assert_eq!(mcp_lines[0]["result"]["serverInfo"]["name"], json!("spektralab-winrust"));
        assert_eq!(mcp_lines[1]["id"], json!(2));
        assert_eq!(
            mcp_lines[1]["result"]["tools"].as_array().unwrap().len(),
            16
        );
        assert_eq!(mcp_lines[2]["id"], json!(3));
        assert_eq!(mcp_lines[2]["result"]["isError"], json!(false));
        assert!(mcp_lines[2]["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("kodak_ektar_100"));

        server.stop();
    }

    fn write_jpeg_with_exif(
        path: &Path,
        w: u32,
        h: u32,
        make: &str,
        model: &str,
        lens: &str,
        iso: u16,
        f_tenths: u32,
        shutter_denom: u32,
        focal_mm: u32,
        dt_exif: &str,
    ) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let rgb = ImageBuffer::from_fn(w, h, |x, y| {
            image::Rgb([(x % 255) as u8, (y % 255) as u8, 128u8])
        });
        let mut raw_jpeg = Vec::new();
        image::DynamicImage::ImageRgb8(rgb)
            .write_to(&mut std::io::Cursor::new(&mut raw_jpeg), ImageFormat::Jpeg)
            .unwrap();
        assert_eq!(&raw_jpeg[0..2], &[0xFF, 0xD8]);

        // Build little-endian TIFF header + IFD0 (4 entries @ 8) + ExifIFD (6 entries @ 62) + data pool (@ 140)
        let ifd0_offset: u32 = 8;
        let exif_ifd_offset: u32 = ifd0_offset + 2 + 4 * 12 + 4; // 62
        let pool_start: u32 = exif_ifd_offset + 2 + 6 * 12 + 4; // 140

        let mut pool: Vec<u8> = Vec::new();
        fn push_pool(pool: &mut Vec<u8>, pool_start: u32, bytes: &[u8]) -> u32 {
            if !pool.len().is_multiple_of(2) {
                pool.push(0);
            }
            let off = pool_start + (pool.len() as u32);
            pool.extend_from_slice(bytes);
            off
        }
        fn ascii_entry(pool: &mut Vec<u8>, pool_start: u32, tag: u16, s: &str) -> [u8; 12] {
            let mut nul = s.as_bytes().to_vec();
            nul.push(0);
            let cnt = nul.len() as u32;
            let val_or_off = if nul.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..nul.len()].copy_from_slice(&nul);
                u32::from_le_bytes(inline)
            } else {
                push_pool(pool, pool_start, &nul)
            };
            let mut e = [0u8; 12];
            e[0..2].copy_from_slice(&tag.to_le_bytes());
            e[2..4].copy_from_slice(&2u16.to_le_bytes()); // ASCII
            e[4..8].copy_from_slice(&cnt.to_le_bytes());
            e[8..12].copy_from_slice(&val_or_off.to_le_bytes());
            e
        }
        fn short_entry(tag: u16, v: u16) -> [u8; 12] {
            let mut e = [0u8; 12];
            e[0..2].copy_from_slice(&tag.to_le_bytes());
            e[2..4].copy_from_slice(&3u16.to_le_bytes()); // SHORT
            e[4..8].copy_from_slice(&1u32.to_le_bytes());
            e[8..10].copy_from_slice(&v.to_le_bytes());
            e
        }
        fn long_entry(tag: u16, v: u32) -> [u8; 12] {
            let mut e = [0u8; 12];
            e[0..2].copy_from_slice(&tag.to_le_bytes());
            e[2..4].copy_from_slice(&4u16.to_le_bytes()); // LONG
            e[4..8].copy_from_slice(&1u32.to_le_bytes());
            e[8..12].copy_from_slice(&v.to_le_bytes());
            e
        }
        fn rational_entry(
            pool: &mut Vec<u8>,
            pool_start: u32,
            tag: u16,
            num: u32,
            denom: u32,
        ) -> [u8; 12] {
            let mut r = [0u8; 8];
            r[0..4].copy_from_slice(&num.to_le_bytes());
            r[4..8].copy_from_slice(&denom.to_le_bytes());
            let off = push_pool(pool, pool_start, &r);
            let mut e = [0u8; 12];
            e[0..2].copy_from_slice(&tag.to_le_bytes());
            e[2..4].copy_from_slice(&5u16.to_le_bytes()); // RATIONAL
            e[4..8].copy_from_slice(&1u32.to_le_bytes());
            e[8..12].copy_from_slice(&off.to_le_bytes());
            e
        }

        // IFD0 entries (sorted ascending by tag: 0x010F, 0x0110, 0x0112, 0x8769)
        let ifd0_entries = [
            ascii_entry(&mut pool, pool_start, 0x010F, make),
            ascii_entry(&mut pool, pool_start, 0x0110, model),
            short_entry(0x0112, 1),
            long_entry(0x8769, exif_ifd_offset),
        ];
        // ExifIFD entries (sorted ascending by tag: 0x829A, 0x829D, 0x8827, 0x9003, 0x920A, 0xA434)
        let exif_entries = [
            rational_entry(&mut pool, pool_start, 0x829A, 1, shutter_denom),
            rational_entry(&mut pool, pool_start, 0x829D, f_tenths, 10),
            short_entry(0x8827, iso),
            ascii_entry(&mut pool, pool_start, 0x9003, dt_exif),
            rational_entry(&mut pool, pool_start, 0x920A, focal_mm, 1),
            ascii_entry(&mut pool, pool_start, 0xA434, lens),
        ];

        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II\x2a\x00");
        tiff.extend_from_slice(&ifd0_offset.to_le_bytes());
        tiff.extend_from_slice(&(ifd0_entries.len() as u16).to_le_bytes());
        for e in &ifd0_entries {
            tiff.extend_from_slice(e);
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(tiff.len() as u32, exif_ifd_offset);

        tiff.extend_from_slice(&(exif_entries.len() as u16).to_le_bytes());
        for e in &exif_entries {
            tiff.extend_from_slice(e);
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(tiff.len() as u32, pool_start);
        tiff.extend_from_slice(&pool);

        let mut app1_payload = b"Exif\0\0".to_vec();
        app1_payload.extend_from_slice(&tiff);
        let seg_len = (app1_payload.len() + 2) as u16;

        let mut out_jpeg = Vec::with_capacity(raw_jpeg.len() + app1_payload.len() + 4);
        out_jpeg.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE1]);
        out_jpeg.extend_from_slice(&seg_len.to_be_bytes());
        out_jpeg.extend_from_slice(&app1_payload);
        out_jpeg.extend_from_slice(&raw_jpeg[2..]);
        std::fs::write(path, out_jpeg).unwrap();
    }

    #[test]
    fn real_exif_indexing_multi_faceted_queries_c1_copy_update_and_persistence() {
        let tmp = TempDir::new().unwrap();
        let app_data = tmp.path().join("AppData");
        let locator = AssetLocator::discover().unwrap();
        let ws = tmp.path();

        let exif_dir = ws.join("ExifRoll");
        let jpg_leica = exif_dir.join("L10001.jpg");
        let jpg_fuji = exif_dir.join("DSCF002.jpg");
        write_jpeg_with_exif(
            &jpg_leica,
            160,
            120,
            "Leica",
            "Leica M11",
            "APO-Summicron-M 35 f/2 ASPH.",
            400,
            20, // f/2.0 -> "f/2"
            500,
            35,
            "2025:04:12 09:30:15",
        );
        write_jpeg_with_exif(
            &jpg_fuji,
            200,
            150,
            "FUJIFILM",
            "GFX100 II",
            "GF 55mmF1.7 R WR",
            80,
            28, // f/2.8
            250,
            55,
            "2026:01:08 16:20:00",
        );

        // 1. Direct `extract_image_metadata` verification via `kamadak-exif`
        let meta = crate::catalog_db::extract_image_metadata(&jpg_leica);
        assert_eq!(meta.width, Some(160));
        assert_eq!(meta.height, Some(120));
        assert_eq!(meta.camera_make.as_deref(), Some("Leica"));
        assert_eq!(meta.camera_model.as_deref(), Some("Leica M11"));
        assert_eq!(
            meta.lens_model.as_deref(),
            Some("APO-Summicron-M 35 f/2 ASPH.")
        );
        assert_eq!(meta.iso, Some(400));
        assert_eq!(meta.aperture_label.as_deref(), Some("f/2"));
        assert_eq!(meta.shutter_label.as_deref(), Some("1/500 s"));
        assert_eq!(
            meta.capture_time_iso.as_deref(),
            Some("2025-04-12T09:30:15")
        );
        assert_eq!(meta.format_exposure_strip(), "35 mm · f/2 · 1/500 s · ISO 400");
        assert_eq!(meta.format_histogram_footer(), "ISO 400 · 1/500 s · f/2");

        // 2. Import into `.spkcatalog` and exercise Camera/Lens/ISO/Aperture/Year/Keyword/Search/Sort facets
        let cat_id = {
            let svc = SpkStorageService::new(&app_data, locator.clone()).unwrap();
            let src = svc.create_catalog("ExifCat", &ws.join("Cats")).unwrap();
            let (imp, _) = svc
                .import_into_source(&src.id, &[exif_dir.clone()], Some(ImportMode::Copy), true)
                .unwrap();
            assert_eq!(imp.added, 2);
            let leica_idx = imp
                .stored_paths
                .iter()
                .position(|p| p.file_name().and_then(|s| s.to_str()) == Some("L10001.jpg"))
                .expect("L10001.jpg imported");
            svc.set_keywords(
                &src.id,
                &imp.added_image_ids[leica_idx],
                &["street".to_owned(), "berlin".to_owned()],
            )
            .unwrap();

            let facets = svc
                .compute_facets(Some(&src.id), None, &ExtendedImageQuery::default())
                .unwrap();
            assert_eq!(facets.total, 2);
            assert_eq!(facets.cameras.len(), 2);
            assert_eq!(facets.lenses.len(), 2);
            assert_eq!(facets.isos.len(), 2);
            assert_eq!(facets.apertures.len(), 2);
            assert_eq!(facets.years.len(), 2);
            assert_eq!(facets.keywords.len(), 2);
            assert_eq!(facets.camera_makes.get("Leica M11").map(String::as_str), Some("Leica"));

            // Filter by ISO 400 + Year 2025 + Aperture f/2
            let q_iso = ExtendedImageQuery {
                iso_values: vec![400],
                apertures: vec!["f/2".to_owned()],
                years: vec!["2025".to_owned()],
                keywords: vec!["berlin".to_owned()],
                text: "Summicron".to_owned(),
                ..ExtendedImageQuery::default()
            };
            let (hits, total) = svc
                .query_images_extended(Some(&src.id), None, &q_iso, 0, 10)
                .unwrap();
            assert_eq!(total, 1);
            assert_eq!(hits[0].file_name, "L10001.jpg");

            // Sort by CaptureDate ascending vs descending
            let q_asc = ExtendedImageQuery {
                sort_by: ImageSortBy::CaptureDate,
                descending: false,
                ..ExtendedImageQuery::default()
            };
            let (asc_rows, _) = svc
                .query_images_extended(Some(&src.id), None, &q_asc, 0, 10)
                .unwrap();
            assert_eq!(asc_rows[0].file_name, "L10001.jpg");
            assert_eq!(asc_rows[1].file_name, "DSCF002.jpg");

            let q_desc = ExtendedImageQuery {
                sort_by: ImageSortBy::CaptureDate,
                descending: true,
                ..ExtendedImageQuery::default()
            };
            let (desc_rows, _) = svc
                .query_images_extended(Some(&src.id), None, &q_desc, 0, 10)
                .unwrap();
            assert_eq!(desc_rows[0].file_name, "DSCF002.jpg");

            src.id
        };

        // 3. Re-open `SpkStorageService` from `app_data` and verify `sources.json` persisted!
        let svc2 = SpkStorageService::new(&app_data, locator).unwrap();
        let reopened_sources = svc2.list_sources().unwrap();
        assert_eq!(reopened_sources.len(), 1);
        assert_eq!(reopened_sources[0].id, cat_id);
        assert_eq!(reopened_sources[0].image_count, 2);

        // 4. Capture One *Copy to SpektraLab Catalog…* + *Update from Capture One* conflict handling
        let c1_pkg = ws.join("SyncTest.cocatalog");
        std::fs::create_dir_all(&c1_pkg).unwrap();
        let c1_db = c1_pkg.join("SyncTest.cocatalogdb");
        {
            let c = Connection::open(&c1_db).unwrap();
            c.execute_batch(
                "CREATE TABLE ZDOCUMENTCONTENT (Z_PK INT PRIMARY KEY, ZDOCUMENTUUID TEXT, ZROOTCOLLECTION INT);
                 CREATE TABLE ZPATHLOCATION (Z_PK INT PRIMARY KEY, ZWINROOT TEXT, ZRELATIVEPATH TEXT, ZISRELATIVE INT);
                 CREATE TABLE ZIMAGE (Z_PK INT PRIMARY KEY, ZIMAGEUUID TEXT, ZIMAGEFILENAME TEXT, ZIMAGELOCATION INT, ZISINSIDECATALOG INT, ZISTRASHED INT);
                 CREATE TABLE ZVARIANT (Z_PK INT PRIMARY KEY, ZINDEX INT, ZVARIANTUUID TEXT, ZIMAGE INT, ZCOMBINEDSETTINGS INT);
                 CREATE TABLE ZVARIANTMETADATA (Z_PK INT PRIMARY KEY, ZLAYER INT, ZBASIC_RATING INT, ZCOLOR_TAG_INDEX INT);
                 INSERT INTO ZDOCUMENTCONTENT VALUES (1, '99999999-1111-2222-3333-444444444444', NULL);",
            )
            .unwrap();
            let drive = format!("{}\\", &exif_dir.to_string_lossy()[0..2]);
            let rel = exif_dir.to_string_lossy()[3..].to_owned();
            c.execute(
                "INSERT INTO ZPATHLOCATION VALUES (1, ?1, ?2, 0)",
                params![drive, rel],
            )
            .unwrap();
            c.execute_batch(
                "INSERT INTO ZIMAGE VALUES (1, 'C1-IMG-1', 'L10001.jpg', 1, 0, 0);
                 INSERT INTO ZVARIANT VALUES (1, 0, 'C1-VAR-1', 1, 10);
                 INSERT INTO ZVARIANTMETADATA VALUES (10, 10, 2, 0);",
            )
            .unwrap();
        }

        let (copied_cat, copy_stats) = svc2
            .copy_capture_one_to_spektra_catalog(&c1_pkg, &ws.join("CopiedFromC1.spkcatalog"))
            .unwrap();
        assert!(!copied_cat.read_only);
        assert_eq!(copy_stats.added_images, 1);

        // Locally edit rating in SpektraLab to 5★, then update C1 DB externally to 4★ + add 2nd image!
        svc2.set_rating(&copied_cat.id, &["C1-IMG-1".to_owned()], Some(5))
            .unwrap();
        {
            let c = Connection::open(&c1_db).unwrap();
            c.execute("UPDATE ZVARIANTMETADATA SET ZBASIC_RATING = 4 WHERE ZLAYER = 10", [])
                .unwrap();
            c.execute(
                "INSERT INTO ZIMAGE VALUES (2, 'C1-IMG-2', 'DSCF002.jpg', 1, 0, 0)",
                [],
            )
            .unwrap();
            c.execute("INSERT INTO ZVARIANT VALUES (2, 0, 'C1-VAR-2', 2, 11)", [])
                .unwrap();
            c.execute("INSERT INTO ZVARIANTMETADATA VALUES (11, 11, 3, 4)", [])
                .unwrap();
        }
        let upd_stats = svc2
            .update_source_from_capture_one(Some(&copied_cat.id))
            .unwrap();
        assert_eq!(upd_stats.added_images, 1);
        assert_eq!(upd_stats.conflicts_kept_spektralab, 1);
        // SpektraLab's local 5★ rating won the conflict, while new image `C1-IMG-2` arrived with 3★ Green!
        assert_eq!(
            svc2.find_image_record(&copied_cat.id, "C1-IMG-1")
                .unwrap()
                .rating,
            5
        );
        assert_eq!(
            svc2.find_image_record(&copied_cat.id, "C1-IMG-2")
                .unwrap()
                .color_label,
            ColourLabel::Green
        );
    }
}
