//! `SpektraLabShell` (`MainWindowLayout.swift`, `AppServices.swift`):
//! - Unified single-window Windows 11 studio shell with zero page-push transitions
//! - `SpektraLabShell::bootstrap()` wires Slice 0 `Stub*` services (`StubDarkroomEngine::new()`,
//!   `StubRawIoService::new()`, `StubGradingPipeline::new()`, `StubMaskDetector`, `StubStorageService::new()`)
//! - `SpektraLabShell::with_services(...)` accepts `Arc<dyn ...>` so `@stack-architect` can swap in
//!   production `Spk*` crates in 5 lines during final integration!

mod catalog_pixels;
pub(crate) mod photo_readout;
use catalog_pixels::{CachedThumbnailSource, FileRevision, PageEdit};

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use egui::{CornerRadius, Margin, Stroke};

use spk_contracts::catalog::{load_supporters, OverscanCatalog, StockCatalog, SupporterEntry};
use spk_contracts::gpu_types::{GpuContext, RenderTier};
use spk_contracts::i18n::{I18nStore, Language};
use spk_contracts::model::{
    CollectionKind, CollectionNode, ColourLabel, DoubleExposure, ExportFormat, ExportRecipe,
    FacetFilter, FrameEdit, HalfFramePair, HistoryEntry, ImageRecord, SourceKind, SourceSummary,
    WatermarkStage, MAX_HISTORY_STEPS,
};
use spk_contracts::theme::StudioPalette;
use spk_contracts::traits::{
    ColorSpaceTarget, DarkroomEngine, DecodeRequest, ExportJob, GradingPipeline, MaskDetector,
    RawIoService, StorageService,
};
use spk_contracts::AssetLocator;
use spk_engine::{SpkDarkroomEngine, StubDarkroomEngine};
use spk_grading::{SpkGradingPipeline, SpkMaskDetector, StubGradingPipeline, StubMaskDetector};
use spk_io::{SpkRawIoService, StubRawIoService};
use spk_storage::agent_pipe::{default_agent_pipe_name, AgentDispatcher, AgentServer};
use spk_storage::catalog_db::{browser_page_supported, BrowserCounts, BrowserCursor, BrowserPage, BrowserPageError, BrowserRowKey, ExtendedImageQuery, ImageSortBy, ImportMode, COL_ALL_IMAGES, COL_TRASH};
use spk_storage::{SpkStorageService, StubStorageService};

use crate::canvas::{
    show_zero_copy_gpu_canvas, CanvasProps, CanvasViewportState, GpuCanvasTextures, MaskOverlayMode,
};
use crate::gpu_pipeline::{
    build_crop_quad, build_wire_map_from_edit_for_source, ActiveGpuSessionCache,
    AsyncViewportWorker, ViewportJobRequest,
};
use crate::sample_photo::{
    built_in_demo_photos, evaluate_studio_preview_with_lut, generate_linear_scene_rgb,
    DemoPhotoSpec, EvaluatedFrame,
};
use crate::shortcuts::{collect_shortcut_actions, StudioShortcutAction};
use crate::toolbar::{
    show_bottom_info_strip, show_top_toolbar, BottomInfoProps, SortField, StudioMode, ToolbarEvent,
    TopToolbarProps,
};
use crate::views::crop::{show_inline_crop_inspector, CropAction, CropUiState};
use crate::views::develop::{show_develop_inspector, DevelopUiState};
use crate::views::edit::{show_edit_inspector, EditUiState};
use crate::views::export::{show_export_screen, ExportModeTab, ExportScreenEvent, ExportUiState};
use crate::views::history::{show_edit_history_sheet, HistorySheetAction};
use crate::views::import::{show_import_screen, ImportPlacementMode, ImportScreenEvent, ImportUiState};
use crate::views::library::{
    reconcile_catalog_selection, show_library_migration_cover, show_library_navigator, show_square_cell_library_grid,
    LibraryAction, LibraryMigrationState, LibraryNavTab,
};
use crate::views::light_table::{show_light_table_screen, LightTableUiState};
use crate::views::presets::{
    apply_partial_clipboard, show_preset_and_lut_sheet, ClipboardAndPresetsState, PresetSheetEvent,
};
use crate::views::settings::{show_settings_screen, SettingsState};
use crate::widgets::histogram::{show_histogram_panel, HistogramProps};
use crate::widgets::layers_panel::{
    show_dedicated_layer_page, show_layers_panel, ActiveCanvasTool, MaskToolSettings,
    SelectedLayerRow,
};
use crate::win32_window::apply_dwm_window_theme;
use crate::{
    apply_studio_palette, resolve_effective_appearance, to_color32,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveCover {
    #[default]
    None,
    Migration,
    LightTable,
    Import,
    Export,
    History,
    PresetsAndLuts,
    Settings,
}

/// Per-photograph undo/redo timeline (`<= 256` steps synced with `StorageService`).
#[derive(Clone, Debug, Default)]
pub struct PhotoTimeline {
    pub entries: Vec<HistoryEntry>,
    pub cursor: usize,
}

fn history_timestamp_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|t| t.as_millis().min(i64::MAX as u128) as i64).unwrap_or(0)
}


const CATALOG_PAGE_SIZE: usize = 500;
const CURSOR_CACHE_SIZE: usize = 12;

#[derive(Clone, PartialEq, Eq)]
struct LibraryScope {
    source: String,
    collection: String,
    query: ExtendedImageQuery,
}
type FacetReply = Result<crate::views::library::LibraryFacetsSummary,String>;
struct CatalogPageState {
    scope: LibraryScope,
    page: usize,
    large_source: bool,
    // A durable variant key, never a transient row index or singleton-shaped public ID.
    focus_after_write: Option<BrowserRowKey>,
    total: BrowserCounts,
    keys: Vec<BrowserRowKey>,
    focuses: std::collections::VecDeque<(usize, BrowserRowKey)>,
    dirty: bool,
    next: Option<BrowserCursor>,
    // Bounded bookmarks. Going back farther replays keysets on the worker,
    // without ever building a giant Vec of strings/images in the UI process.
    bookmarks: std::collections::VecDeque<(usize, BrowserCursor)>,
    pending: Option<std::sync::mpsc::Receiver<PageCompletion>>,
    failed: Option<LibraryScope>,
    message: Option<String>,
    facets: Option<(LibraryScope,FacetReply)>,
    facet_job: Option<(LibraryScope,std::sync::mpsc::Receiver<FacetReply>)>,
}
struct PageCompletion {
    scope: LibraryScope,
    page: usize,
    edit_epoch: u64,
    result: Result<(BrowserPage, Vec<PageEdit>), String>,
}
impl CatalogPageState {
    fn bookmark(&mut self, index: usize, cursor: BrowserCursor) {
        self.bookmarks.retain(|(i, _)| *i != index);
        if self.bookmarks.len() == CURSOR_CACHE_SIZE {
            self.bookmarks.pop_front();
        }
        self.bookmarks.push_back((index, cursor));
    }
}
fn sql_sort(sort: SortField) -> ImageSortBy {
    match sort {
        SortField::CaptureDate => ImageSortBy::CaptureDate,
        SortField::ImportDate => ImageSortBy::ImportDate,
        SortField::Name => ImageSortBy::FileName,
        SortField::Rating => ImageSortBy::Rating,
        SortField::FileSize => ImageSortBy::FileSize,
    }
}

pub struct SpektraLabShell {
    pub catalog: StockCatalog,
    pub overscan_catalog: OverscanCatalog,
    pub supporters: Vec<SupporterEntry>,
    pub i18n: I18nStore,
    pub palette: StudioPalette,

    // Injected service trait objects + optional production concrete handles
    pub engine: Arc<dyn DarkroomEngine>,
    pub io: Arc<dyn RawIoService>,
    pub grading: Arc<dyn GradingPipeline>,
    pub detector: Arc<dyn MaskDetector>,
    pub storage: Arc<dyn StorageService>,
    pub concrete_engine: Option<Arc<SpkDarkroomEngine>>,
    pub concrete_io: Option<Arc<SpkRawIoService>>,
    pub concrete_grading: Option<Arc<SpkGradingPipeline>>,
    pub concrete_storage: Option<Arc<SpkStorageService>>,
    pub agent_dispatcher: Option<Arc<AgentDispatcher>>,
    pub agent_server: Option<AgentServer>,
    pub gpu_session: ActiveGpuSessionCache,
    pub async_gpu_worker: AsyncViewportWorker,
    last_adapter_info: Option<wgpu::AdapterInfo>,

    // Persistent Single-Window Studio Layout State
    pub mode: StudioMode,
    pub active_cover: ActiveCover,
    pub left_sidebar_open: bool,
    pub right_browser_open: bool,
    pub full_grid: bool,
    pub crop_active: bool,
    pub compare_split: bool,
    pub compare_full_original: bool,
    pub space_peek_original: bool,
    pub mask_overlay: MaskOverlayMode,
    pub canvas_gamut: ColorSpaceTarget,
    pub sort_field: SortField,
    pub sort_ascending: bool,
    pub browser_cell_size: f32,
    pub browser_search: String,

    // Pinned Scopes & Layers State
    pub histogram_open: bool,
    pub layers_open: bool,
    pub selected_layer: SelectedLayerRow,
    pub active_tool: ActiveCanvasTool,
    pub tool_cfg: MaskToolSettings,

    // Library, Frames & Edits
    pub sources: Vec<SourceSummary>,
    pub active_source_idx: usize,
    pub collections: Vec<CollectionNode>,
    pub active_collection_id: String,
    pub lib_tab: LibraryNavTab,
    pub library_include_subfolders: bool,
    pub facet_filter: FacetFilter,
    pub sidebar_filter_text: String,
    pub demo_specs: Vec<DemoPhotoSpec>,
    source_info: photo_readout::SourceInfoState,
    page_state: Option<CatalogPageState>,
    pub records: Vec<ImageRecord>,
    pub primary_photo_idx: usize,
    pub multi_selected: BTreeSet<usize>,
    pub edits_by_id: HashMap<String, FrameEdit>,
    pub timelines: HashMap<String, PhotoTimeline>,
    // A local image ID alone is not a durable key when two catalogs contain the same frame.
    catalog_source_by_frame: HashMap<String, String>,
    hydrated_histories: BTreeSet<String>,
    operation_error: Option<String>,

    // Sub-Surface & Modal States
    pub develop_ui: DevelopUiState,
    pub edit_ui: EditUiState,
    pub crop_ui: CropUiState,
    pub light_table_ui: LightTableUiState,
    pub import_ui: ImportUiState,
    pub export_ui: ExportUiState,
    pub clipboard_ui: ClipboardAndPresetsState,
    pub migration_ui: LibraryMigrationState,
    pub settings_ui: SettingsState,

    // Cached Procedural Scene + Evaluated Frame + Zero-Copy GPU Canvas Textures + Thumbnails
    pub canvas_vp: CanvasViewportState,
    pub canvas_textures: GpuCanvasTextures,
    pub thumbnail_handles: HashMap<String, egui::TextureHandle>,
    pub thumbnail_rgba_cache: HashMap<String, (u32, u32, Arc<Vec<u8>>)>,
    thumbnail_linear_cache: HashMap<String, CachedThumbnailSource>,
    dirty_thumbnails: BTreeSet<String>,
    pending_history_commit: Option<(String, String, String)>,
    cached_scene_idx: Option<usize>,
    // Changes only for invalidated catalog inputs, never during a slider scrub.
    catalog_scene_epoch: u64,
    catalog_edit_epoch: u64,
    cached_scene_w: u32,
    cached_scene_h: u32,
    cached_composite_stamp: String,
    cached_base_linear_rgb: Arc<Vec<[f32; 3]>>,
    cached_linear_rgb: Arc<Vec<[f32; 3]>>,
    pub evaluated: Option<EvaluatedFrame>,
    frame_dirty: bool,
    dwm_applied: bool,
    applied_lang: Language,
    applied_locale_code: String,
    applied_i18n_revision: u64,
    preferences_path: Option<PathBuf>,
    last_saved_prefs: Option<crate::views::settings::PersistedUiPreferences>,
    applied_zoom: f32,
}

impl SpektraLabShell {
    /// Bootstraps `SpektraLabShell` against `assets/spektralab/` and Slice 0 `Stub*` services
    /// (fast CPU headless mode for deterministic unit tests).
    pub fn bootstrap() -> anyhow::Result<Self> {
        Self::with_services(
            Arc::new(StubDarkroomEngine::new()),
            Arc::new(StubRawIoService::new()),
            Arc::new(StubGradingPipeline::new()),
            Arc::new(StubMaskDetector),
            Arc::new(StubStorageService::new()),
        )
    }

    /// Bootstraps the full production Windows 11 application (`SpkDarkroomEngine`, `SpkRawIoService`,
    /// `SpkGradingPipeline`, `SpkMaskDetector`, `SpkStorageService` in `%LOCALAPPDATA%\SpektraLab-WinRust`,
    /// and the live Windows Named-Pipe `AgentServer`).
    pub fn bootstrap_production() -> anyhow::Result<Self> {
        let base = spk_contracts::identity::data_dir();
        Self::bootstrap_production_in(base, true)
    }

    /// Bootstraps full production GPU/IO/Grading/Storage services rooted in an isolated temporary
    /// folder without binding the global Named Pipe (used by `--capture-screenshots` and integration tests).
    pub fn bootstrap_production_temp() -> anyhow::Result<Self> {
        let tmp_root =
            std::env::temp_dir().join(format!("SpektraLab-WinRust_Studio_{}", uuid::Uuid::new_v4()));
        Self::bootstrap_production_in(tmp_root, false)
    }

    /// Bootstraps all 5 production `Spk*` crates at `storage_root`, optionally starting `AgentServer`.
    pub fn bootstrap_production_in(
        storage_root: impl Into<PathBuf>,
        start_agent_pipe: bool,
    ) -> anyhow::Result<Self> {
        let storage_root_pb: PathBuf = storage_root.into();
        let prefs_path = storage_root_pb.join("ui_settings.json");
        let locator = AssetLocator::discover()?;
        let spk_engine = Arc::new(SpkDarkroomEngine::new(locator.clone())?);
        let spk_io = Arc::new(SpkRawIoService::from_locator(&locator)?);
        let spk_grading = Arc::new(SpkGradingPipeline::new());
        let spk_detector = Arc::new(SpkMaskDetector::new());
        let spk_storage = Arc::new(SpkStorageService::new(&storage_root_pb, locator)?);

        let mut shell = Self::with_services(
            spk_engine.clone(),
            spk_io.clone(),
            spk_grading.clone(),
            spk_detector,
            spk_storage.clone(),
        )?;

        // Restore persisted UI preferences (`ui_settings.json`) or default to `"system"`
        // (auto-following Windows OS user display language via `detect_windows_system_locale()`)!
        if prefs_path.is_file() && shell.settings_ui.load_preferences_from(&prefs_path) {
            let pref_code = shell.settings_ui.locale_preference.clone();
            if !shell.i18n.set_locale_code(&pref_code) {
                shell.i18n.set_locale_code("system");
            }
            shell.palette = match shell.settings_ui.theme {
                spk_contracts::theme::AppearanceTheme::Light => StudioPalette::LIGHT,
                _ => StudioPalette::DARK,
            };
        } else {
            shell.settings_ui.locale_preference = "system".to_owned();
            shell.i18n.set_locale_code("system");
            let _ = shell.settings_ui.save_preferences_to(&prefs_path);
        }
        crate::views::sync_shared_i18n(&shell.i18n);
        shell.last_saved_prefs = Some(shell.settings_ui.to_persisted_preferences());
        shell.preferences_path = Some(prefs_path);

        // Wire live GPU export hook onto `AgentDispatcher` so CLI/MCP `export_images` renders through DX12!
        let dispatcher = Arc::new(AgentDispatcher::new(
            spk_storage.clone(),
            shell.settings_ui.allow_agent_access,
        ));
        {
            let eng_h = spk_engine.clone();
            let io_h = spk_io.clone();
            let grad_h = spk_grading.clone();
            let stor_h = spk_storage.clone();
            let ov_cat = shell.overscan_catalog.clone();
            dispatcher.set_export_hook(Some(Arc::new(move |src_path, recipe, dest_folder| {
                let gpu = GpuContext::new_headless().map_err(|e| e.to_string())?;
                let edit = stor_h
                    .load_frame_edit(&src_path.display().to_string())
                    .unwrap_or_default();
                let dec = io_h
                    .decode_to_gpu(
                        &gpu,
                        &DecodeRequest {
                            path: src_path.to_path_buf(),
                            max_long_edge: None,
                            decode: edit.decode.clone(),
                            prefer_system_wic: false,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                let base_marks: Vec<_> = edit
                    .watermarks
                    .iter()
                    .filter(|w| w.enabled && w.stage == WatermarkStage::Base)
                    .cloned()
                    .collect();
                let pre = grad_h
                    .render_pre_film_passes(
                        &gpu,
                        &dec.linear_prophoto,
                        &edit.repairs,
                        Some(build_crop_quad(&edit.crop)),
                        &base_marks,
                    )
                    .map_err(|e| e.to_string())?;
                let wire_map = build_wire_map_from_edit_for_source(
                    &edit,
                    3400,
                    pre.width,
                    pre.height,
                    Some(&ov_cat),
                );
                let wire_json = serde_json::to_string(&wire_map).map_err(|e| e.to_string())?;
                let sid = eng_h
                    .open_device_frame(&gpu, &pre, &wire_json)
                    .map_err(|e| e.to_string())?;
                let rendered = eng_h.render(&gpu, sid, RenderTier::Full);
                let hdr_curve = if edit.hdr.enable_hdr {
                    eng_h
                        .session_hdr_curve(sid, edit.hdr.peak_stops.clamp(0.5, 4.0))
                        .ok()
                } else {
                    None
                };
                eng_h.release_session(sid);
                let working = rendered.map_err(|e| e.to_string())?;
                let out = io_h
                    .export_frame(
                        &gpu,
                        &ExportJob {
                            source_path: src_path.to_path_buf(),
                            developed_working: working,
                            edit,
                            recipe: recipe.clone(),
                            print_layout: None,
                            destination_folder: dest_folder.to_path_buf(),
                            hdr_curve,
                        },
                    )
                    .map_err(|e| e.to_string())?;
                Ok(out.written_path)
            })));
        }

        if start_agent_pipe {
            if let Ok(srv) =
                AgentServer::start_with_dispatcher(default_agent_pipe_name(), dispatcher.clone())
            {
                shell.agent_server = Some(srv);
            }
        }

        let disp_info = spk_io.display_color();
        shell.settings_ui.adapter_summary = format!(
            "GPU Darkroom · {} (HDR headroom {:.1} EV)",
            if disp_info.hdr_enabled { "scRGB HDR" } else { "WCS ICC SDR" },
            disp_info.headroom_stops
        );
        // Do not preselect fictional camera files (or accidentally import matching physical files).
        shell.import_ui.staged_files.clear();
        shell.import_ui.source_folder.clear();
        shell.concrete_engine = Some(spk_engine);
        shell.concrete_io = Some(spk_io);
        shell.concrete_grading = Some(spk_grading);
        shell.concrete_storage = Some(spk_storage);
        shell.agent_dispatcher = Some(dispatcher);

        // Sync any persisted catalogs/sessions from `%LOCALAPPDATA%\SpektraLab-WinRust` if non-empty
        shell.sync_from_storage_if_populated();
        if shell.catalog_source_by_frame.is_empty() {
            // with_services constructs the bundled demo originals. Restore the real
            // cursor edit for demos that have since been changed, including sample #1.
            let storage = shell.concrete_storage.as_ref().unwrap();
            for r in &shell.records {
                if let Some(edit) = storage.history_store().current_edit(&r.id)? {
                    shell.edits_by_id.insert(r.id.clone(), edit);
                }
            }
        }
        shell.ensure_history_loaded(&shell.active_image_id());
        Ok(shell)
    }

    pub fn set_adapter_info(&mut self, info: wgpu::AdapterInfo) {
        self.settings_ui.adapter_summary =
            format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type);
        self.last_adapter_info = Some(info);
    }

    /// Constructs `SpektraLabShell` with caller-provided `Arc<dyn ...>` trait implementations so
    /// `@stack-architect` can swap in production `Spk*` services in 5 lines!
    pub fn with_services(
        engine: Arc<dyn DarkroomEngine>,
        io: Arc<dyn RawIoService>,
        grading: Arc<dyn GradingPipeline>,
        detector: Arc<dyn MaskDetector>,
        storage: Arc<dyn StorageService>,
    ) -> anyhow::Result<Self> {
        let locator = AssetLocator::discover()?;
        let assets = locator.spektralab_assets_dir();
        let catalog = StockCatalog::load_from_file(&assets.join("StockCatalog.json"))?;
        let overscan_catalog =
            OverscanCatalog::load_from_file(&assets.join("overscan_formats.json"))?;
        let supporters = load_supporters(&assets.join("Supporters.json"))?;
        let i18n = I18nStore::load_from_dir(&assets.join("i18n"), Language::English)?;

        let demo_specs = built_in_demo_photos();
        let mut records = Vec::with_capacity(demo_specs.len());
        let mut edits_by_id = HashMap::new();
        let mut timelines = HashMap::new();

        for (i, sp) in demo_specs.iter().enumerate() {
            records.push(sp.record.clone());
            let mut fe = storage
                .load_frame_edit(&sp.record.id)
                .unwrap_or_default();
            fe.film_stock = sp.record.film_stock.clone();
            if let Some(ps) = &sp.record.paper_stock {
                fe.print_stock = ps.clone();
                fe.scan_film = false;
            } else {
                fe.scan_film = true;
            }
            if i == 0 {
                // Bund signature frame (`DemoLibrary.swift:74-76`): Film Exp +0.3, Y +0.10, M +0.05
                fe.exposure_compensation_ev = 0.3;
                fe.enlarger.y_filter_shift = 0.10;
                fe.enlarger.m_filter_shift = 0.05;
            }
            let init_json = serde_json::to_string(&fe).unwrap_or_default();
            timelines.insert(
                sp.record.id.clone(),
                PhotoTimeline {
                    entries: vec![HistoryEntry {
                        id: 1,
                        image_id: sp.record.id.clone(),
                        timestamp_ms: 0, // Original import time is unavailable for bundled demo frames.
                        label: "Imported Original".to_owned(),
                        origin: "Import".to_owned(),
                        edit_json: init_json,
                    }],
                    cursor: 0,
                },
            );
            edits_by_id.insert(sp.record.id.clone(), fe);
        }

        let sources = vec![
            SourceSummary {
                id: "src-spk-catalog".to_owned(),
                name: "SpektraLab-WinRust Studio.spkcatalog".to_owned(),
                path: r"E:\Photos\SpektraLab-WinRust Studio.spkcatalog".to_owned(),
                kind: SourceKind::SpektraCatalog,
                image_count: 4,
                offline: false,
                read_only: false,
                selected: true,
            },
            SourceSummary {
                id: "src-spk-session".to_owned(),
                name: "Autumn Shoot.spksession".to_owned(),
                path: r"E:\Photos\Autumn Shoot.spksession".to_owned(),
                kind: SourceKind::SpektraSession,
                image_count: 12,
                offline: false,
                read_only: false,
                selected: false,
            },
            SourceSummary {
                id: "src-linked-ssd".to_owned(),
                name: r"SANDISK SSD › DCIM".to_owned(),
                path: r"E:\Photos\RICOH".to_owned(),
                kind: SourceKind::LinkedFolder,
                image_count: 48,
                offline: false,
                read_only: false,
                selected: false,
            },
            SourceSummary {
                id: "src-c1-catalog".to_owned(),
                name: "Capture One Archive.cocatalog".to_owned(),
                path: r"E:\Photos\Archive.cocatalog".to_owned(),
                kind: SourceKind::CaptureOneCatalog,
                image_count: 320,
                offline: false,
                read_only: true,
                selected: false,
            },
        ];

        let collections = vec![
            CollectionNode {
                id: "col-all".to_owned(),
                name: "All Images".to_owned(),
                kind: CollectionKind::AllImages,
                depth: 0,
                count: records.len(),
            },
            CollectionNode {
                id: "col-recent".to_owned(),
                name: "Recent Imports".to_owned(),
                kind: CollectionKind::RecentImports,
                depth: 0,
                count: 4,
            },
            CollectionNode {
                id: "col-recent-1".to_owned(),
                name: "2026-09-28 18:42".to_owned(),
                kind: CollectionKind::RecentImports,
                depth: 1,
                count: 4,
            },
            CollectionNode {
                id: "col-trash".to_owned(),
                name: "Trash".to_owned(),
                kind: CollectionKind::Trash,
                depth: 0,
                count: 0,
            },
            CollectionNode {
                id: "col-favs".to_owned(),
                name: "Favourites 5★".to_owned(),
                kind: CollectionKind::Album,
                depth: 0,
                count: 2,
            },
            CollectionNode {
                id: "col-folder-bund".to_owned(),
                name: "2026-09-28 Bund".to_owned(),
                kind: CollectionKind::Folder,
                depth: 0,
                count: 4,
            },
        ];

        let mut multi_selected = BTreeSet::new();
        multi_selected.insert(0);

        let mut settings_ui = SettingsState::default();
        settings_ui.locale_preference = "en".to_owned();

        Ok(Self {
            catalog,
            overscan_catalog,
            supporters,
            i18n,
            palette: StudioPalette::DARK,
            engine,
            io,
            grading,
            detector,
            storage,
            concrete_engine: None,
            concrete_io: None,
            concrete_grading: None,
            concrete_storage: None,
            agent_dispatcher: None,
            agent_server: None,
            gpu_session: ActiveGpuSessionCache::default(),
            async_gpu_worker: AsyncViewportWorker::new(),
            last_adapter_info: None,
            mode: StudioMode::Develop,
            active_cover: ActiveCover::None,
            left_sidebar_open: true,
            right_browser_open: false,
            full_grid: false,
            crop_active: false,
            compare_split: false,
            compare_full_original: false,
            space_peek_original: false,
            mask_overlay: MaskOverlayMode::Off,
            canvas_gamut: ColorSpaceTarget::DisplayP3,
            sort_field: SortField::CaptureDate,
            sort_ascending: false,
            browser_cell_size: 118.0,
            browser_search: String::new(),
            histogram_open: true,
            layers_open: true,
            selected_layer: SelectedLayerRow::Film,
            active_tool: ActiveCanvasTool::None,
            tool_cfg: MaskToolSettings::default(),
            sources,
            active_source_idx: 0,
            collections,
            active_collection_id: "col-all".to_owned(),
            page_state: None,
            lib_tab: LibraryNavTab::Library,
            library_include_subfolders: false,
            facet_filter: FacetFilter::default(),
            sidebar_filter_text: String::new(),
            demo_specs,
            source_info: Default::default(),
            records,
            primary_photo_idx: 0,
            multi_selected,
            edits_by_id,
            timelines,
            catalog_source_by_frame: HashMap::new(),
            hydrated_histories: BTreeSet::new(),
            operation_error: None,
            develop_ui: DevelopUiState::default(),
            edit_ui: EditUiState::default(),
            crop_ui: CropUiState::default(),
            light_table_ui: LightTableUiState::default(),
            import_ui: ImportUiState::default(),
            export_ui: ExportUiState::default(),
            clipboard_ui: ClipboardAndPresetsState::default(),
            migration_ui: LibraryMigrationState::default(),
            settings_ui,
            canvas_vp: CanvasViewportState::default(),
            canvas_textures: GpuCanvasTextures::default(),
            thumbnail_handles: HashMap::new(),
            thumbnail_rgba_cache: HashMap::new(),
            thumbnail_linear_cache: HashMap::new(),
            dirty_thumbnails: BTreeSet::new(),
            pending_history_commit: None,
            cached_scene_idx: None,
            catalog_scene_epoch: 0,
            catalog_edit_epoch: 0,
            cached_scene_w: 0,
            cached_scene_h: 0,
            cached_composite_stamp: String::new(),
            cached_base_linear_rgb: Arc::new(Vec::new()),
            cached_linear_rgb: Arc::new(Vec::new()),
            evaluated: None,
            frame_dirty: true,
            dwm_applied: false,
            applied_lang: Language::English,
            applied_locale_code: String::new(),
            applied_i18n_revision: 0,
            preferences_path: None,
            last_saved_prefs: None,
            applied_zoom: 1.0,
        })
    }

    pub fn active_image_id(&self) -> String {
        self.records
            .get(self.primary_photo_idx)
            .map(|r| r.id.clone())
            .unwrap_or_else(|| "demo-0061".to_owned())
    }

    pub fn active_edit(&self) -> FrameEdit {
        let id = self.active_image_id();
        self.edits_by_id.get(&id).cloned().unwrap_or_default()
    }

    pub fn mark_dirty(&mut self) {
        self.frame_dirty = true;
    }

    pub fn record_history_step(&mut self, label: &str, origin: &str) {
        self.flush_pending_history_commit();
        let id = self.active_image_id();
        self.commit_history_step_for_id(&id, label, origin);
    }

    fn history_key(&self, id: &str) -> String {
        match self.catalog_source_by_frame.get(id) {
            Some(source) => format!("{source}/{id}"),
            None => id.to_owned(),
        }
    }

    fn history_failure(&mut self, error: impl std::fmt::Display) {
        log::warn!("Edit history: {error}");
        self.operation_error = Some(format!("{}: {error}", self.i18n.tr("Edit History")));
    }

    // Load only a visited frame, never read every frame's snapshots on catalog open.
    fn ensure_history_loaded(&mut self, id: &str) -> bool {
        let Some(storage) = self.concrete_storage.clone() else { return true; };
        let key = self.history_key(id);
        if self.hydrated_histories.contains(&key) { return true; }
        match storage.view_history(&key) {
            Ok(Some(view)) => {
                let Some(cursor) = view.entries.iter().position(|e| e.id == view.cursor_id) else {
                    self.history_failure("History cursor is not in the retained steps.");
                    return false;
                };
                self.timelines.insert(id.into(), PhotoTimeline { entries: view.entries, cursor });
            }
            Ok(None) => {}
            Err(e) => { self.history_failure(e); return false; }
        }
        self.hydrated_histories.insert(key);
        true
    }

    fn commit_history_step_for_id(&mut self, id: &str, label: &str, origin: &str) {
        let Some(edit) = self.edits_by_id.get(id).cloned() else {
            return;
        };
        if let Some(storage) = self.concrete_storage.clone() {
            if !self.ensure_history_loaded(id) { return; }
            let key = self.history_key(id);
            let timeline = self.timelines.get(id);
            // Use the last committed revision, not the already mutated slider value.
            // A newly imported catalog frame without history starts from its catalog edit.
            let prior = timeline.and_then(|tl| tl.entries.get(tl.cursor));
            let before = match prior {
                Some(e) => match serde_json::from_str(&e.edit_json) {
                    Ok(edit) => edit,
                    Err(e) => { self.history_failure(e); return; }
                },
                None => match storage.load_frame_edit(&key) {
                    Ok(edit) => edit,
                    Err(e) => { self.history_failure(e); return; }
                },
            };
            match storage.save_frame_transition(&key, &before, &edit, label, origin) {
                Ok(Some(entry)) => {
                    self.catalog_edit_epoch = self.catalog_edit_epoch.wrapping_add(1);
                    let tl = self.timelines.entry(id.into()).or_default();
                    if tl.entries.len() <= 1 {
                        // First write seeds an Original row in the same SQLite transaction.
                        self.hydrated_histories.remove(&key);
                        self.ensure_history_loaded(id);
                    } else {
                        tl.entries.truncate(tl.cursor + 1);
                        tl.entries.push(entry);
                        let surplus = tl.entries.len().saturating_sub(MAX_HISTORY_STEPS);
                        tl.entries.drain(..surplus);
                        tl.cursor = tl.entries.len() - 1;
                    }
                    self.dirty_thumbnails.insert(id.into());
                    self.frame_dirty = true;
                }
                Ok(None) => {}
                Err(e) => self.history_failure(e),
            }
            return;
        }
        let _ = self.storage.save_frame_edit(id, &edit, label, origin);
        let json = serde_json::to_string(&edit).unwrap_or_default();
        let tl = self.timelines.entry(id.to_owned()).or_default();
        if tl.cursor + 1 < tl.entries.len() {
            tl.entries.truncate(tl.cursor + 1);
        }
        let next_id = tl.entries.last().map_or(1, |entry| entry.id.saturating_add(1));
        tl.entries.push(HistoryEntry {
            id: next_id,
            image_id: id.to_owned(),
            timestamp_ms: history_timestamp_ms(),
            label: label.to_owned(),
            origin: origin.to_owned(),
            edit_json: json,
        });
        if tl.entries.len() > MAX_HISTORY_STEPS {
            let drain = tl.entries.len() - MAX_HISTORY_STEPS;
            tl.entries.drain(0..drain);
        }
        tl.cursor = tl.entries.len().saturating_sub(1);
        self.dirty_thumbnails.insert(id.to_owned());
        self.frame_dirty = true;
    }

    /// Commits any pending interactive drag adjustment once the mouse button is released
    /// (preventing 120 Hz SQLite disk I/O stalls & Undo stack flooding during slider scrubs).
    pub fn flush_pending_history_commit(&mut self) {
        if let Some((id, label, origin)) = self.pending_history_commit.take() {
            self.commit_history_step_for_id(&id, &label, &origin);
        }
    }

    pub fn undo(&mut self) -> bool {
        self.step_history(-1)
    }

    pub fn redo(&mut self) -> bool {
        self.step_history(1)
    }

    fn step_history(&mut self, delta: isize) -> bool {
        self.flush_pending_history_commit();
        let id = self.active_image_id();
        if !self.ensure_history_loaded(&id) { return false; }
        let Some(tl) = self.timelines.get(&id) else { return false; };
        let Some(idx) = tl.cursor.checked_add_signed(delta) else { return false; };
        self.go_to_history_step(idx)
    }

    /// Move the durable cursor without appending a step or deleting the redo tail.
    pub fn go_to_history_step(&mut self, idx: usize) -> bool {
        self.flush_pending_history_commit();
        let id = self.active_image_id();
        if !self.ensure_history_loaded(&id) { return false; }
        let Some(tl) = self.timelines.get(&id) else { return false; };
        let Some(entry) = tl.entries.get(idx) else { return false; };
        if idx == tl.cursor { return false; }
        let edit = if let Some(storage) = &self.concrete_storage {
            match storage.go_to_step(&self.history_key(&id), entry.id) {
                Ok(snapshot) => snapshot.edit,
                Err(e) => { self.history_failure(e); return false; }
            }
        } else {
            match serde_json::from_str(&entry.edit_json) {
                Ok(edit) => edit,
                Err(e) => { self.history_failure(e); return false; }
            }
        };
        self.timelines.get_mut(&id).unwrap().cursor = idx;
        self.catalog_edit_epoch = self.catalog_edit_epoch.wrapping_add(1);
        self.dirty_thumbnails.insert(id.clone());
        self.edits_by_id.insert(id, edit);
        self.frame_dirty = true;
        true
    }

    /// Called only after the History sheet's confirmation. Keep the cursor edit as Original.
    pub fn clear_active_history(&mut self) -> bool {
        self.flush_pending_history_commit();
        let id = self.active_image_id();
        if !self.ensure_history_loaded(&id) { return false; }
        let Some(tl) = self.timelines.get(&id) else { return false; };
        if tl.entries.len() <= 1 { return false; }
        if let Some(storage) = &self.concrete_storage {
            let key = self.history_key(&id);
            if let Err(e) = storage.clear_history(&key) {
                self.history_failure(e);
                return false;
            }
            self.hydrated_histories.remove(&key);
            return self.ensure_history_loaded(&id);
        }
        let mut original = tl.entries[tl.cursor].clone();
        original.label = "Original".into();
        original.origin = "original".into();
        self.timelines.insert(id, PhotoTimeline { entries: vec![original], cursor: 0 });
        true
    }

    pub fn visible_record_indices(&self) -> Vec<usize> {
        if self.page_state.is_some() {
            // The database has already filtered and sorted across the entire scope.
            return if self.catalog_grid_ready() { (0..self.records.len()).collect() } else { Vec::new() };
        }
        let mut idxs: Vec<usize> = self
            .records
            .iter()
            .enumerate()
            .filter(|(_, r)| {
                if self.active_collection_id == "col-trash" {
                    return r.trashed;
                }
                if r.trashed {
                    return false;
                }
                if self.active_collection_id == "col-favs" && r.rating < 5 {
                    return false;
                }
                if r.rating < self.facet_filter.min_rating {
                    return false;
                }
                if !self.facet_filter.color_labels.is_empty()
                    && !self.facet_filter.color_labels.contains(&r.color_label)
                {
                    return false;
                }
                if !self.facet_filter.camera_models.is_empty() {
                    let cam = r.camera_model.as_deref().unwrap_or("");
                    if !self.facet_filter.camera_models.iter().any(|c| c == cam) {
                        return false;
                    }
                }
                if !self.facet_filter.film_stocks.is_empty()
                    && !self.facet_filter.film_stocks.contains(&r.film_stock)
                {
                    return false;
                }
                let q = if !self.browser_search.trim().is_empty() {
                    self.browser_search.trim().to_ascii_lowercase()
                } else {
                    self.facet_filter.text.trim().to_ascii_lowercase()
                };
                if !q.is_empty() && !r.file_name.to_ascii_lowercase().contains(&q) {
                    return false;
                }
                true
            })
            .map(|(i, _)| i)
            .collect();

        // Only one metadata lookup per visible file for this sort, never one per comparator.
        let sizes: HashMap<usize, u64> = if matches!(self.sort_field, SortField::FileSize) {
            idxs.iter().map(|&idx| {
                let rec = &self.records[idx];
                let size = std::fs::metadata(&rec.path).map(|m| m.len()).unwrap_or_else(|_| {
                    self.demo_specs.iter().find(|s| s.record.id == rec.id)
                        .map_or(0, |s| u64::from(s.width) * u64::from(s.height) * 2)
                });
                (idx, size)
            }).collect()
        } else { HashMap::new() };
        idxs.sort_by(|&a, &b| {
            let ra = &self.records[a];
            let rb = &self.records[b];
            let ord = match self.sort_field {
                SortField::Name => ra.file_name.cmp(&rb.file_name),
                SortField::Rating => ra.rating.cmp(&rb.rating),
                SortField::FileSize => sizes[&a].cmp(&sizes[&b]).then_with(|| ra.file_name.cmp(&rb.file_name)),
                SortField::CaptureDate | SortField::ImportDate => {
                    ra.capture_time_iso.cmp(&rb.capture_time_iso)
                }
            };
            if self.sort_ascending {
                ord
            } else {
                ord.reverse()
            }
        });
        idxs
    }

    /// Rebuilds `cached_base_linear_rgb` & composited `cached_linear_rgb` (`HalfFramePair` / `DoubleExposure`).
    fn sync_active_linear_scene(&mut self, p_idx: usize, edit: &FrameEdit) -> (u32, u32, bool) {
        let variant = self
            .demo_specs
            .get(p_idx)
            .map(|s| s.scene_variant)
            .unwrap_or((p_idx % 6) as u8);
        let is_portrait = self
            .records
            .get(p_idx)
            .is_some_and(|r| r.file_name.starts_with('R'));
        let (pw, ph) = if is_portrait {
            (960, 1440)
        } else {
            (1440, 960)
        };

        if self.cached_scene_idx != Some(p_idx)
            || self.cached_scene_w != pw
            || self.cached_scene_h != ph
        {
            self.cached_base_linear_rgb = Arc::new(generate_linear_scene_rgb(pw, ph, variant));
            self.cached_scene_idx = Some(p_idx);
            self.cached_scene_w = pw;
            self.cached_scene_h = ph;
            self.cached_composite_stamp.clear();
            self.frame_dirty = true;
        }

        let is_pair = edit.half_frame.as_ref().is_some_and(|p| p.active);
        let is_double = edit.double_exposure.as_ref().is_some_and(|d| d.active);
        let comp_stamp = if let Some(p) = edit.half_frame.as_ref().filter(|p| p.active) {
            format!(
                "pair:{}:{:.2}:{}",
                p.partner_image_id.as_deref().unwrap_or(""),
                p.divider_mm,
                p.swap_sides
            )
        } else if let Some(d) = edit.double_exposure.as_ref().filter(|d| d.active) {
            format!(
                "dbl:{}:{:.2}:{}:{}:{}:{:?}",
                d.second_image_id.as_deref().unwrap_or(""),
                d.second_ev,
                d.quarter_turns,
                d.flip_h,
                d.flip_v,
                self.tool_cfg.double_solo
            )
        } else {
            "single".to_owned()
        };

        if self.cached_composite_stamp != comp_stamp {
            if is_pair || is_double {
                self.cached_linear_rgb = Arc::new(self.compose_composite_linear_scene(
                    pw,
                    ph,
                    &self.cached_base_linear_rgb,
                    edit,
                ));
            } else {
                self.cached_linear_rgb = Arc::clone(&self.cached_base_linear_rgb);
            }
            self.cached_composite_stamp = comp_stamp;
            self.frame_dirty = true;
        }

        (pw, ph, is_pair || is_double)
    }

    fn compose_composite_linear_scene(
        &self,
        pw: u32,
        ph: u32,
        primary_lin: &[[f32; 3]],
        edit: &FrameEdit,
    ) -> Vec<[f32; 3]> {
        let find_partner_lin = |partner_name: Option<&str>| -> Vec<[f32; 3]> {
            let partner_idx = catalog_pixels::partner_index(&self.records, self.primary_photo_idx, partner_name);
            if let Some(rec) = self.records.get(partner_idx) {
                if !rec.path.is_empty() && Path::new(&rec.path).is_file() {
                    if let Ok(dyn_img) = image::open(&rec.path) {
                        let resized = dyn_img.resize_exact(
                            pw,
                            ph,
                            image::imageops::FilterType::Triangle,
                        );
                        let rgb8 = resized.to_rgb8();
                        return rgb8
                            .pixels()
                            .map(|p| {
                                [
                                    (p[0] as f32 / 255.0).powf(2.2),
                                    (p[1] as f32 / 255.0).powf(2.2),
                                    (p[2] as f32 / 255.0).powf(2.2),
                                ]
                            })
                            .collect();
                    }
                }
            }
            let var = self
                .demo_specs
                .get(partner_idx)
                .map(|s| s.scene_variant)
                .unwrap_or(((partner_idx + 1) % 6) as u8);
            generate_linear_scene_rgb(pw, ph, var)
        };

        if let Some(pair) = edit.half_frame.as_ref().filter(|p| p.active) {
            let partner = find_partner_lin(pair.partner_image_id.as_deref());
            let (left_src, right_src) = if pair.swap_sides {
                (partner.as_slice(), primary_lin)
            } else {
                (primary_lin, partner.as_slice())
            };
            let div_frac = (pair.divider_mm.clamp(0.5, 8.0) / 36.0) * 0.5;
            let mut out = vec![[0.002f32; 3]; (pw * ph) as usize];
            for y in 0..ph {
                for x in 0..pw {
                    let u = (x as f32 + 0.5) / (pw as f32);
                    if (u - 0.5).abs() <= div_frac {
                        continue;
                    }
                    let (src, su) = if u < 0.5 {
                        (left_src, (u / (0.5 - div_frac).max(0.05)).clamp(0.0, 0.9999))
                    } else {
                        (
                            right_src,
                            ((u - (0.5 + div_frac)) / (0.5 - div_frac).max(0.05)).clamp(0.0, 0.9999),
                        )
                    };
                    let sx = (su * (pw as f32)) as u32;
                    out[(y * pw + x) as usize] = src[(y * pw + sx.min(pw - 1)) as usize];
                }
            }
            return out;
        }

        if let Some(dbl) = edit.double_exposure.as_ref().filter(|d| d.active) {
            let partner = find_partner_lin(dbl.second_image_id.as_deref());
            let second_gain = 2.0f32.powf(dbl.second_ev.clamp(-4.0, 4.0));
            let solo = self.tool_cfg.double_solo;
            let mut out = vec![[0.0f32; 3]; (pw * ph) as usize];
            for y in 0..ph {
                for x in 0..pw {
                    let idx = (y * pw + x) as usize;
                    let mut u = (x as f32 + 0.5) / (pw as f32);
                    let mut v = (y as f32 + 0.5) / (ph as f32);
                    if dbl.flip_h {
                        u = 1.0 - u;
                    }
                    if dbl.flip_v {
                        v = 1.0 - v;
                    }
                    let (ru, rv) = match dbl.quarter_turns % 4 {
                        1 => (1.0 - v, u),
                        2 => (1.0 - u, 1.0 - v),
                        3 => (v, 1.0 - u),
                        _ => (u, v),
                    };
                    let sx = ((ru.clamp(0.0, 0.9999)) * (pw as f32)) as u32;
                    let sy = ((rv.clamp(0.0, 0.9999)) * (ph as f32)) as u32;
                    let p1 = primary_lin[idx];
                    let p2 = partner[(sy.min(ph - 1) * pw + sx.min(pw - 1)) as usize];
                    out[idx] = match solo {
                        Some(0) => p1,
                        Some(1) => [p2[0] * second_gain, p2[1] * second_gain, p2[2] * second_gain],
                        _ => [
                            0.55 * p1[0] + 0.55 * p2[0] * second_gain,
                            0.55 * p1[1] + 0.55 * p2[1] * second_gain,
                            0.55 * p1[2] + 0.55 * p2[2] * second_gain,
                        ],
                    };
                }
            }
            return out;
        }

        primary_lin.to_vec()
    }

    /// Evaluates the active photograph and uploads Before/After textures into `wgpu` (`register_native_texture`)
    /// or CPU fallback when running headless tests.
    pub fn ensure_canvas_evaluated(
        &mut self,
        ctx: &egui::Context,
        mut wgpu_target: Option<(&wgpu::Device, &wgpu::Queue, &mut egui_wgpu::Renderer)>,
    ) {
        let p_idx = self.primary_photo_idx.min(self.records.len().saturating_sub(1));
        let edit = self.active_edit();
        let (pw, ph, is_composite) = self.sync_active_linear_scene(p_idx, &edit);

        if self.frame_dirty || self.evaluated.is_none() {
            let sel_mask = match self.selected_layer {
                SelectedLayerRow::Mask(i) => Some(i),
                _ => None,
            };
            let active_lut = edit
                .adjustments
                .lut
                .as_ref()
                .filter(|l| l.enabled)
                .and_then(|l| {
                    self.edit_ui
                        .managed_luts
                        .iter()
                        .find(|(_, d)| d.id == l.id)
                        .map(|(_, d)| d)
                });

            // Production Zero-Copy Direct3D 12 WGSL Pipeline (`SpkDarkroomEngine` + `SpkRawIoService` + `SpkGradingPipeline`)
            let mut gpu_succeeded = false;
            if self.concrete_engine.is_some() {
                if let Some((device, queue, ref mut renderer)) = wgpu_target {
                    let img_id = self.viewport_image_key(is_composite);
                    let rec_path = if is_composite {
                        String::new()
                    } else {
                        self.records
                            .get(p_idx)
                            .map(|r| r.path.clone())
                            .unwrap_or_default()
                    };
                    match self.gpu_session.evaluate_viewport_on_gpu(
                        device,
                        queue,
                        self.last_adapter_info.clone(),
                        &img_id,
                        &rec_path,
                        &self.cached_linear_rgb,
                        pw,
                        ph,
                        &edit,
                        sel_mask,
                        active_lut,
                        self.canvas_gamut,
                        self.settings_ui.preview_long_edge_px,
                        self.settings_ui.prefer_system_wic_raw,
                        self.engine.as_ref(),
                        self.io.as_ref(),
                        self.grading.as_ref(),
                        self.detector.as_ref(),
                        self.concrete_io.as_deref(),
                        self.concrete_grading.as_deref(),
                        Some(&self.overscan_catalog),
                    ) {
                        Ok((after_gpu, before_gpu, ev)) => {
                            self.canvas_textures.bind_native_gpu_handles(
                                device,
                                *renderer,
                                &after_gpu,
                                &before_gpu,
                            );
                            if self.mask_overlay != MaskOverlayMode::Off {
                                self.canvas_textures.update_mask_overlay(
                                    ctx,
                                    ev.width,
                                    ev.height,
                                    &ev.active_mask_u8,
                                    self.mask_overlay,
                                );
                            }
                            self.evaluated = Some(ev);
                            self.frame_dirty = false;
                            gpu_succeeded = true;
                        }
                        Err(err) => {
                            log::error!("Zero-copy GPU viewport evaluation error: {err}");
                        }
                    }
                }
            }

            if !gpu_succeeded {
                let ev = evaluate_studio_preview_with_lut(
                    &self.cached_linear_rgb,
                    pw,
                    ph,
                    &edit,
                    &self.catalog,
                    sel_mask,
                    active_lut,
                );
                self.canvas_textures.upload_frame(
                    ctx,
                    wgpu_target,
                    ev.width,
                    ev.height,
                    &ev.developed_rgba8,
                    &ev.original_rgba8,
                );
                if self.mask_overlay != MaskOverlayMode::Off {
                    self.canvas_textures.update_mask_overlay(
                        ctx,
                        ev.width,
                        ev.height,
                        &ev.active_mask_u8,
                        self.mask_overlay,
                    );
                }
                self.evaluated = Some(ev);
                self.frame_dirty = false;
            } else {
                self.publish_source_geometry(self.gpu_session.source_geometry.clone());
            }
        }
    }

    fn viewport_image_key(&self, is_composite: bool) -> String {
        let mut key = self.active_image_id();
        if self.page_state.is_some() {
            key = format!("catalog:{}:{key}", self.catalog_scene_epoch);
        }
        if is_composite {
            key.push(':');
            key.push_str(&self.cached_composite_stamp);
        }
        key
    }

    /// Non-blocking `"One Door"` viewport pump used by `eframe::App::ui` (`ENGINE-WIRING.md` §3):
    /// 1. Binds any newly completed `Rgba16Float` `GpuImageHandle` from the background `"com.spektralab.engine"`
    ///    thread via zero-copy `register_native_texture` (`< 0.05 ms` renderer lock).
    /// 2. Submits dirty edits asynchronously to the background serial queue — NEVER running synchronous
    ///    `960×640` CPU preview fallback or blocking the Win32 UI message loop!
    fn pump_async_viewport_canvas(
        &mut self,
        ctx: &egui::Context,
        wgpu_state: Option<&egui_wgpu::RenderState>,
    ) {
        let Some(rs) = wgpu_state else {
            self.ensure_canvas_evaluated(ctx, None);
            return;
        };
        if self.concrete_engine.is_none() {
            let mut rend = rs.renderer.write();
            self.ensure_canvas_evaluated(ctx, Some((&rs.device, &rs.queue, &mut rend)));
            return;
        }

        let p_idx = self.primary_photo_idx.min(self.records.len().saturating_sub(1));
        let edit = self.active_edit();
        let prev_scene_idx = self.cached_scene_idx;
        let (pw, ph, is_composite) = self.sync_active_linear_scene(p_idx, &edit);
        if prev_scene_idx != Some(p_idx) {
            self.evaluated = None;
        }

        let active_job_id = self.viewport_image_key(is_composite);

        if let Some(done) = self.async_gpu_worker.take_completed() {
            if done.image_id == active_job_id {
                self.publish_source_geometry(done.source_geometry);
                {
                    let mut rend = rs.renderer.write();
                    self.canvas_textures.bind_native_gpu_handles(
                        &rs.device,
                        &mut rend,
                        &done.after_gpu,
                        &done.before_gpu,
                    );
                }
                if self.mask_overlay != MaskOverlayMode::Off {
                    self.canvas_textures.update_mask_overlay(
                        ctx,
                        done.evaluated.width,
                        done.evaluated.height,
                        &done.evaluated.active_mask_u8,
                        self.mask_overlay,
                    );
                }
                self.evaluated = Some(done.evaluated);
            }
        }

        if self.frame_dirty || (self.evaluated.is_none() && !self.async_gpu_worker.is_busy()) {
            let sel_mask = match self.selected_layer {
                SelectedLayerRow::Mask(i) => Some(i),
                _ => None,
            };
            let active_lut = edit
                .adjustments
                .lut
                .as_ref()
                .filter(|l| l.enabled)
                .and_then(|l| {
                    self.edit_ui
                        .managed_luts
                        .iter()
                        .find(|(_, d)| d.id == l.id)
                        .map(|(_, d)| d.clone())
                });

            let rec_path = if is_composite {
                String::new()
            } else {
                self.records
                    .get(p_idx)
                    .map(|r| r.path.clone())
                    .unwrap_or_default()
            };

            self.async_gpu_worker.submit(ViewportJobRequest {
                device: rs.device.clone(),
                queue: rs.queue.clone(),
                adapter_info: self.last_adapter_info.clone(),
                egui_ctx: ctx.clone(),
                image_id: active_job_id,
                record_path: rec_path,
                fallback_linear_rgb: Arc::clone(&self.cached_linear_rgb),
                fallback_w: pw,
                fallback_h: ph,
                edit,
                selected_mask_idx: sel_mask,
                active_lut,
                canvas_gamut: self.canvas_gamut,
                preview_long_edge: self.settings_ui.preview_long_edge_px,
                prefer_system_wic_raw: self.settings_ui.prefer_system_wic_raw,
                engine: Arc::clone(&self.engine),
                io: Arc::clone(&self.io),
                grading: Arc::clone(&self.grading),
                detector: Arc::clone(&self.detector),
                concrete_io: self.concrete_io.clone(),
                concrete_grading: self.concrete_grading.clone(),
                overscan_catalog: self.overscan_catalog.clone(),
            });
            self.frame_dirty = false;
        }
    }

    /// Lazily generates & refreshes crisp `240×160` (`160×240` portrait) developed thumbnails
    /// from REAL disk files when present (or studio linear scenes for demo specs), invalidating
    /// cleanly whenever a photograph's `FrameEdit` commits!
    pub fn ensure_thumbnails(&mut self, ctx: &egui::Context) {
        self.ensure_thumbnails_budgeted(ctx, usize::MAX);
    }

    fn ensure_thumbnails_budgeted(&mut self, ctx: &egui::Context, max_per_frame: usize) {
        let mut built_this_frame = 0usize;
        let p_idx = self.primary_photo_idx.min(self.records.len().saturating_sub(1));
        let n = self.records.len();
        let order = (p_idx..n).take(1).chain((0..n).filter(|&i| i != p_idx));
        for idx in order {
            let rec = &self.records[idx];
            let needs_build = !self.thumbnail_handles.contains_key(&rec.id)
                || self.dirty_thumbnails.contains(&rec.id);
            if !needs_build {
                continue;
            }
            if built_this_frame >= max_per_frame {
                ctx.request_repaint();
                break;
            }

            let rec_id = rec.id.clone();
            if !self.thumbnail_linear_cache.contains_key(&rec_id) {
                let loaded = self.load_or_generate_thumbnail_linear(idx, &rec.path, &rec.file_name);
                self.thumbnail_linear_cache.insert(rec_id.clone(), loaded);
            }
            let source = &self.thumbnail_linear_cache[&rec_id];
            let (tw, th) = source.size;

            let ed = self.edits_by_id.get(&rec_id).cloned().unwrap_or_else(|| {
                let mut d = FrameEdit::default();
                d.film_stock = rec.film_stock.clone();
                if let Some(ps) = &rec.paper_stock {
                    d.print_stock = ps.clone();
                } else {
                    d.scan_film = true;
                }
                d
            });
            let active_lut = ed
                .adjustments
                .lut
                .as_ref()
                .filter(|l| l.enabled)
                .and_then(|l| {
                    self.edit_ui
                        .managed_luts
                        .iter()
                        .find(|(_, d)| d.id == l.id)
                        .map(|(_, d)| d)
                });
            let ev = evaluate_studio_preview_with_lut(
                &source.linear,
                tw,
                th,
                &ed,
                &self.catalog,
                None,
                active_lut,
            );
            let rgba_arc = Arc::new(ev.developed_rgba8);
            let img = egui::ColorImage::from_rgba_unmultiplied(
                [tw as usize, th as usize],
                &rgba_arc,
            );
            match self.thumbnail_handles.get_mut(&rec_id) {
                Some(h) => h.set(img, egui::TextureOptions::LINEAR),
                None => {
                    let handle = ctx.load_texture(
                        format!("spk_thumb_{rec_id}"),
                        img,
                        egui::TextureOptions::LINEAR,
                    );
                    self.thumbnail_handles.insert(rec_id.clone(), handle);
                }
            }
            self.thumbnail_rgba_cache
                .insert(rec_id.clone(), (tw, th, rgba_arc));
            self.dirty_thumbnails.remove(&rec_id);
            built_this_frame += 1;
        }
    }

    fn load_or_generate_thumbnail_linear(
        &self,
        idx: usize,
        rec_path: &str,
        rec_fname: &str,
    ) -> CachedThumbnailSource {
        let path = Path::new(rec_path);
        let (real_file, revision) = FileRevision::inspect(path);
        if real_file {
            // 1. Fast pure-Rust raster thumbnail decode (`PNG, JPEG, TIFF, WebP, BMP`)
            if let Ok(dyn_img) = image::open(path) {
                let src_w = dyn_img.width().max(1);
                let src_h = dyn_img.height().max(1);
                let (tw, th) = if src_h > src_w {
                    (
                        320u32,
                        ((320.0 * src_h as f32 / src_w as f32).round() as u32).clamp(320, 576),
                    )
                } else {
                    (
                        ((320.0 * src_w as f32 / src_h as f32).round() as u32).clamp(320, 576),
                        320u32,
                    )
                };
                let thumb = dyn_img.resize_exact(tw, th, image::imageops::FilterType::Triangle);
                let rgb8 = thumb.to_rgb8();
                let lin: Vec<[f32; 3]> = rgb8
                    .pixels()
                    .map(|p| {
                        [
                            (p[0] as f32 / 255.0).powf(2.2),
                            (p[1] as f32 / 255.0).powf(2.2),
                            (p[2] as f32 / 255.0).powf(2.2),
                        ]
                    })
                    .collect();
                return CachedThumbnailSource { size: (tw, th), linear: lin, revision, procedural: false };
            }
            // 2. Real Camera RAW file on disk (`NEF, CR3, ARW, DNG, RAF, ...`) via `RawIoService`
            if let Some(gpu) = self
                .gpu_session
                .gpu_ctx
                .clone()
                .or_else(|| GpuContext::new_headless().ok())
            {
                if let Ok(dec) = self.io.decode_to_gpu(
                    &gpu,
                    &DecodeRequest {
                        path: path.to_path_buf(),
                        max_long_edge: Some(540),
                        decode: Default::default(),
                        prefer_system_wic: self.settings_ui.prefer_system_wic_raw,
                    },
                ) {
                    if let Ok(px4) =
                        spk_grading::read_gpu_image_rgba_f32(&gpu, &dec.linear_prophoto)
                    {
                        let tw = dec.linear_prophoto.width.max(1);
                        let th = dec.linear_prophoto.height.max(1);
                        let lin = px4.into_iter().map(|p| [p[0], p[1], p[2]]).collect();
                        return CachedThumbnailSource { size: (tw, th), linear: lin, revision, procedural: false };
                    }
                }
            }
        }

        let variant = self
            .demo_specs
            .get(idx)
            .map(|s| s.scene_variant)
            .unwrap_or((idx % 6) as u8);
        let is_portrait = rec_fname.starts_with('R');
        let (tw, th) = if is_portrait { (320, 480) } else { (480, 320) };
        CachedThumbnailSource { size: (tw, th), linear: generate_linear_scene_rgb(tw, th, variant), revision, procedural: true }
    }

    fn sample_active_cursor_rgb(&self, uv: [f32; 2]) -> Option<[u8; 3]> {
        if let Some(ev) = &self.evaluated {
            if ev.width > 0
                && ev.height > 0
                && ev.developed_rgba8.len() >= (ev.width * ev.height * 4) as usize
            {
                let x = ((uv[0].clamp(0.0, 0.9999)) * (ev.width as f32)) as usize;
                let y = ((uv[1].clamp(0.0, 0.9999)) * (ev.height as f32)) as usize;
                let off = (y * (ev.width as usize) + x) * 4;
                return Some([
                    ev.developed_rgba8[off],
                    ev.developed_rgba8[off + 1],
                    ev.developed_rgba8[off + 2],
                ]);
            }
        }
        let id = self.active_image_id();
        if let Some((tw, th, rgba)) = self.thumbnail_rgba_cache.get(&id) {
            if *tw > 0 && *th > 0 && rgba.len() >= (*tw * *th * 4) as usize {
                let x = ((uv[0].clamp(0.0, 0.9999)) * (*tw as f32)) as usize;
                let y = ((uv[1].clamp(0.0, 0.9999)) * (*th as f32)) as usize;
                let off = (y * (*tw as usize) + x) * 4;
                return Some([rgba[off], rgba[off + 1], rgba[off + 2]]);
            }
        }
        None
    }

    fn apply_picked_white_balance(&mut self, uv: [f32; 2]) {
        let id = self.active_image_id();
        if self.develop_ui.wb_eyedropper_active {
            self.develop_ui.wb_eyedropper_active = false;
            let w = self.cached_scene_w.max(1);
            let h = self.cached_scene_h.max(1);
            let sx = ((uv[0].clamp(0.0, 0.9999)) * (w as f32)) as u32;
            let sy = ((uv[1].clamp(0.0, 0.9999)) * (h as f32)) as u32;
            let px = self
                .cached_linear_rgb
                .get((sy * w + sx) as usize)
                .copied()
                .unwrap_or([0.5, 0.5, 0.5]);
            // Estimate illuminant CCT Kelvin (`2000..=25000 K`) & green-magenta Tint (`-150..=+150`)
            let r = px[0].max(1e-4);
            let g = px[1].max(1e-4);
            let b = px[2].max(1e-4);
            let rb_log = (r / b).ln();
            let cct_k = (5500.0 * (1.0 + 0.42 * rb_log)).clamp(2000.0, 25000.0);
            let g_ratio = (g / (r * b).sqrt().max(1e-4)).ln();
            let tint = (g_ratio * 95.0).clamp(-150.0, 150.0);
            if let Some(ed) = self.edits_by_id.get_mut(&id) {
                ed.decode.temperature_as_shot = false;
                ed.decode.tint_as_shot = false;
                ed.decode.temperature_k = cct_k;
                ed.decode.tint = tint;
            }
            self.record_history_step("White Balance Picker", "Develop");
        } else if self.edit_ui.wb_eyedropper_active {
            self.edit_ui.wb_eyedropper_active = false;
            let rgb_u8 = self.sample_active_cursor_rgb(uv).unwrap_or([128, 128, 128]);
            let picked = [
                rgb_u8[0] as f32 / 255.0,
                rgb_u8[1] as f32 / 255.0,
                rgb_u8[2] as f32 / 255.0,
            ];
            let (temp, tint) = spk_grading::solve_neutral_wb_offset(picked);
            if let Some(ed) = self.edits_by_id.get_mut(&id) {
                ed.adjustments.temperature = temp;
                ed.adjustments.tint = tint;
            }
            self.record_history_step("White Balance Picker", "Edit");
        }
    }

    fn save_settings_if_changed(&mut self) {
        if let Some(path) = self.preferences_path.as_ref() {
            let prefs = self.settings_ui.to_persisted_preferences();
            if self.last_saved_prefs.as_ref() != Some(&prefs) && self.settings_ui.save_preferences_to(path).is_ok() {
                self.last_saved_prefs = Some(prefs);
            }
        }
    }

    /// Processes a list of keyboard shortcut actions (exposed publicly so headless tests can verify
    /// every shortcut deterministically!).
    pub fn apply_shortcut_actions(&mut self, ctx: &egui::Context, actions: &[StudioShortcutAction]) {
        // A cover owns keyboard input. Never edit the hidden photo, selection or
        // history beneath a full-window page. Snapshot the cover so the key batch
        // that dismisses it cannot leak through to the underlying canvas.
        if self.active_cover==ActiveCover::None && (!self.catalog_grid_ready() || (self.page_state.is_some() && self.records.is_empty())) { return; }
        let initial_cover = self.active_cover;
        for &act in actions {
            use StudioShortcutAction as A;
            let cover = if initial_cover != ActiveCover::None { initial_cover } else { self.active_cover };
            if cover != ActiveCover::None {
                if self.active_cover != cover { break; }
                match act {
                    A::Escape | A::ToggleFullscreen => {}
                    A::ConfirmEnter if matches!(cover, ActiveCover::Import | ActiveCover::Export | ActiveCover::Migration) => {}
                    A::ZoomFit if cover == ActiveCover::LightTable => {
                        self.light_table_ui.actual_physical_1to1 = false;
                        self.light_table_ui.zoom_factor = 1.0;
                        continue;
                    }
                    A::Zoom100 if cover == ActiveCover::LightTable => {
                        self.light_table_ui.actual_physical_1to1 = true;
                        continue;
                    }
                    A::ZoomIn | A::ZoomOut if cover == ActiveCover::LightTable => {
                        self.light_table_ui.actual_physical_1to1 = false;
                        let factor = if act == A::ZoomIn { 1.25 } else { 0.8 };
                        self.light_table_ui.zoom_factor = (self.light_table_ui.zoom_factor * factor).clamp(0.5, 6.0);
                        continue;
                    }
                    A::LightTableDragMode | A::LightTableClickMode | A::LightTableToggleLoupe
                    | A::LightTableRotateCw | A::LightTableRotateCcw | A::LightTableToggleRail
                        if cover == ActiveCover::LightTable => {}
                    _ => continue,
                }
            }
            match act {
                StudioShortcutAction::Escape => {
                    if self.active_cover == ActiveCover::Settings { self.save_settings_if_changed(); }
                    if self.active_cover != ActiveCover::None {
                        self.active_cover = ActiveCover::None;
                    } else if self.active_tool != ActiveCanvasTool::None {
                        self.active_tool = ActiveCanvasTool::None;
                    } else if self.crop_active {
                        self.crop_active = false;
                    } else if self.light_table_ui.floating_pick.is_some() {
                        self.light_table_ui.floating_pick = None;
                    }
                }
                StudioShortcutAction::ConfirmEnter => match self.active_cover {
                    ActiveCover::Migration => {
                        self.migration_ui.completed = true;
                        self.active_cover = ActiveCover::None;
                    }
                    ActiveCover::Import => {
                        if self.import_staged_into_studio() { self.active_cover = ActiveCover::None; }
                    }
                    ActiveCover::Export => {
                        self.run_active_export();
                    }
                    _ => {}
                },
                StudioShortcutAction::OpenSettings => self.active_cover = ActiveCover::Settings,
                StudioShortcutAction::OpenImport => self.active_cover = ActiveCover::Import,
                StudioShortcutAction::OpenExport => self.active_cover = ActiveCover::Export,
                StudioShortcutAction::OpenHistory => self.active_cover = ActiveCover::History,
                StudioShortcutAction::OpenLightTable => {
                    self.light_table_ui.ensure_populated(&self.records);
                    self.active_cover = ActiveCover::LightTable;
                }
                StudioShortcutAction::Undo => {
                    self.undo();
                }
                StudioShortcutAction::Redo => {
                    self.redo();
                }
                StudioShortcutAction::CopySettingsInstant => {
                    self.clipboard_ui.copied_edit = Some(self.active_edit());
                }
                StudioShortcutAction::OpenCopySettingsSheet => {
                    self.active_cover = ActiveCover::PresetsAndLuts;
                }
                StudioShortcutAction::PasteSettings => self.paste_to_selection(),
                StudioShortcutAction::ResetSurface => {
                    self.reset_active_surface();
                }
                StudioShortcutAction::SelectAll | StudioShortcutAction::InvertSelection => {
                    let visible = self.visible_record_indices();
                    let mut selected = BTreeSet::new();
                    for idx in &visible {
                        if act == A::SelectAll || !self.multi_selected.contains(idx) {
                            selected.insert(*idx);
                        }
                    }
                    if !selected.contains(&self.primary_photo_idx) {
                        if let Some(&idx) = visible.iter().find(|idx| selected.contains(idx)) {
                            self.primary_photo_idx = idx;
                            self.frame_dirty = true;
                        }
                    }
                    self.multi_selected = selected;
                }
                StudioShortcutAction::SelectNone => self.multi_selected.clear(),
                StudioShortcutAction::ToggleRightBrowser => {
                    self.right_browser_open = !self.right_browser_open;
                }
                StudioShortcutAction::ToggleLeftSidebar => {
                    self.left_sidebar_open = !self.left_sidebar_open;
                }
                StudioShortcutAction::LibraryTab1 => {
                    self.mode = StudioMode::Library;
                    self.lib_tab = LibraryNavTab::Library;
                }
                StudioShortcutAction::LibraryTab2 => {
                    self.mode = StudioMode::Library;
                    self.lib_tab = LibraryNavTab::Filters;
                }
                StudioShortcutAction::LibraryTab3 => {
                    self.mode = StudioMode::Library;
                    self.lib_tab = LibraryNavTab::Info;
                }
                StudioShortcutAction::FocusSearch => {
                    self.full_grid = false;
                    self.left_sidebar_open = true;
                    ctx.data_mut(|d| d.insert_temp(egui::Id::unique("spk_focus_library_search"), true));
                    self.mode = StudioMode::Library;
                    self.lib_tab = LibraryNavTab::Filters;
                }
                StudioShortcutAction::ToggleFullGrid => {
                    self.full_grid = !self.full_grid;
                }
                StudioShortcutAction::ToggleCrop => {
                    self.crop_active = !self.crop_active;
                    if self.crop_active {
                        self.crop_ui.stage =
                            if self.settings_ui.crop_remaps_frame && self.mode != StudioMode::Edit {
                                crate::views::crop::CropTargetStage::BeforeFilm
                            } else {
                                crate::views::crop::CropTargetStage::FinishedPicture
                            };
                    }
                }
                StudioShortcutAction::ToggleCompareSplit => {
                    self.compare_split = !self.compare_split;
                    if self.compare_split {
                        self.compare_full_original = false;
                    }
                }
                StudioShortcutAction::ToggleSpaceOriginal => {
                    if !self.settings_ui.space_hold_mode {
                        self.compare_full_original = !self.compare_full_original;
                    } else {
                        self.space_peek_original = !self.space_peek_original;
                    }
                }
                StudioShortcutAction::NewVariant => self.create_variant(self.primary_photo_idx, false),
                StudioShortcutAction::CloneVariant => self.create_variant(self.primary_photo_idx, true),
                StudioShortcutAction::SetRating(stars) => self.update_metadata(Some(stars.min(5)), None),
                StudioShortcutAction::SetColorRed => self.update_metadata(None, Some(ColourLabel::Red)),
                StudioShortcutAction::SetColorYellow => self.update_metadata(None, Some(ColourLabel::Yellow)),
                StudioShortcutAction::SetColorGreen => self.update_metadata(None, Some(ColourLabel::Green)),
                A::PrevPhoto | A::NextPhoto | A::FirstPhoto | A::LastPhoto => {
                    let rows = self.visible_record_indices();
                    if !rows.is_empty() {
                        let focus = rows.iter().position(|&i| i == self.primary_photo_idx);
                        let last = rows.len() - 1;
                        let pos = match act {
                            A::FirstPhoto => 0,
                            A::LastPhoto => last,
                            A::PrevPhoto => focus.map_or(last, |i| i.saturating_sub(1)),
                            _ => focus.map_or(0, |i| (i + 1).min(last)),
                        };
                        self.primary_photo_idx = rows[pos];
                        self.multi_selected = BTreeSet::from([rows[pos]]);
                        self.frame_dirty = true;
                    }
                }
                StudioShortcutAction::PrevLayer | StudioShortcutAction::NextLayer => {
                    let ed = self.active_edit();
                    let mut rows = vec![SelectedLayerRow::Film];
                    for i in 0..ed.masks.len() {
                        rows.push(SelectedLayerRow::Mask(i));
                    }
                    for i in 0..ed.repairs.len() {
                        rows.push(SelectedLayerRow::Repair(i));
                    }
                    for i in 0..ed.watermarks.len() {
                        rows.push(SelectedLayerRow::Watermark(i));
                    }
                    if let Some(pos) = rows.iter().position(|&r| r == self.selected_layer) {
                        let next_pos = if act == StudioShortcutAction::PrevLayer {
                            pos.saturating_sub(1)
                        } else {
                            (pos + 1).min(rows.len() - 1)
                        };
                        self.selected_layer = rows[next_pos];
                        self.frame_dirty = true;
                    }
                }
                StudioShortcutAction::NudgeWatermark { dx, dy } => {
                    if let SelectedLayerRow::Watermark(w_i) = self.selected_layer {
                        let id = self.active_image_id();
                        if let Some(ed) = self.edits_by_id.get_mut(&id) {
                            if let Some(wm) = ed.watermarks.get_mut(w_i) {
                                wm.offset_x += dx;
                                wm.offset_y += dy;
                                self.frame_dirty = true;
                            }
                        }
                    }
                }
                StudioShortcutAction::ZoomFit => {
                    self.canvas_vp.zoom = 1.0;
                    self.canvas_vp.pan_px = egui::Vec2::ZERO;
                    self.light_table_ui.actual_physical_1to1 = false;
                    self.light_table_ui.zoom_factor = 1.0;
                }
                StudioShortcutAction::Zoom100 => {
                    self.canvas_vp.zoom = self.canvas_vp.fit_to_100_zoom;
                    self.light_table_ui.actual_physical_1to1 = true;
                }
                StudioShortcutAction::ZoomIn => {
                    self.canvas_vp.zoom = (self.canvas_vp.zoom * 1.25).min(self.canvas_vp.fit_to_100_zoom.max(12.0));
                }
                StudioShortcutAction::ZoomOut => {
                    self.canvas_vp.zoom = (self.canvas_vp.zoom / 1.25).max(self.canvas_vp.fit_to_100_zoom.min(0.5));
                }
                StudioShortcutAction::ToggleFullscreen => {
                    let is_fs = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));
                    ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
                }
                StudioShortcutAction::ToggleMaskOverlay => {
                    self.mask_overlay = if self.mask_overlay == MaskOverlayMode::Rubylith {
                        MaskOverlayMode::Off
                    } else {
                        MaskOverlayMode::Rubylith
                    };
                    if let Some(ev) = &self.evaluated {
                        if !ev.active_mask_u8.is_empty() {
                            self.canvas_textures.update_mask_overlay(
                                ctx,
                                ev.width,
                                ev.height,
                                &ev.active_mask_u8,
                                self.mask_overlay,
                            );
                        } else {
                            self.frame_dirty = true;
                        }
                    } else {
                        self.frame_dirty = true;
                    }
                }
                StudioShortcutAction::ToggleMaskAlone => {
                    self.mask_overlay = if self.mask_overlay == MaskOverlayMode::MaskAlone {
                        MaskOverlayMode::Off
                    } else {
                        MaskOverlayMode::MaskAlone
                    };
                    if let Some(ev) = &self.evaluated {
                        if !ev.active_mask_u8.is_empty() {
                            self.canvas_textures.update_mask_overlay(
                                ctx,
                                ev.width,
                                ev.height,
                                &ev.active_mask_u8,
                                self.mask_overlay,
                            );
                        } else {
                            self.frame_dirty = true;
                        }
                    } else {
                        self.frame_dirty = true;
                    }
                }
                StudioShortcutAction::PickBrushTool => {
                    self.active_tool = if self.active_tool == ActiveCanvasTool::Brush {
                        ActiveCanvasTool::None
                    } else {
                        ActiveCanvasTool::Brush
                    };
                }
                StudioShortcutAction::PickEraserTool => {
                    self.active_tool = if self.active_tool == ActiveCanvasTool::Eraser {
                        ActiveCanvasTool::None
                    } else {
                        ActiveCanvasTool::Eraser
                    };
                }
                StudioShortcutAction::BrushSmaller => {
                    self.tool_cfg.brush_radius = (self.tool_cfg.brush_radius * 0.8).clamp(0.002, 0.25);
                }
                StudioShortcutAction::BrushLarger => {
                    self.tool_cfg.brush_radius = (self.tool_cfg.brush_radius * 1.25).clamp(0.002, 0.25);
                }
                StudioShortcutAction::BrushSofter => {
                    self.tool_cfg.brush_hardness = (self.tool_cfg.brush_hardness - 10.0).clamp(0.0, 100.0);
                }
                StudioShortcutAction::BrushHarder => {
                    self.tool_cfg.brush_hardness = (self.tool_cfg.brush_hardness + 10.0).clamp(0.0, 100.0);
                }
                StudioShortcutAction::DeleteSelection => {
                    self.flush_pending_history_commit();
                    let id = self.active_image_id();
                    if let Some(ed) = self.edits_by_id.get_mut(&id) {
                        match self.selected_layer {
                            SelectedLayerRow::Mask(i) if i < ed.masks.len() => {
                                ed.masks.remove(i);
                                self.selected_layer = SelectedLayerRow::Film;
                                self.record_history_step("Delete Layer", "Layers");
                            }
                            SelectedLayerRow::Repair(i) if i < ed.repairs.len() => {
                                ed.repairs.remove(i);
                                self.selected_layer = SelectedLayerRow::Film;
                                self.record_history_step("Delete Layer", "Layers");
                            }
                            SelectedLayerRow::Watermark(i) if i < ed.watermarks.len() => {
                                ed.watermarks.remove(i);
                                self.selected_layer = SelectedLayerRow::Film;
                                self.record_history_step("Delete Layer", "Layers");
                            }
                            _ => {}
                        }
                    }
                }
                StudioShortcutAction::LightTableDragMode => {
                    self.light_table_ui.pointer_mode =
                        crate::views::light_table::LightTablePointerMode::Drag;
                }
                StudioShortcutAction::LightTableClickMode => {
                    self.light_table_ui.pointer_mode =
                        crate::views::light_table::LightTablePointerMode::ClickPickUp;
                }
                StudioShortcutAction::LightTableToggleLoupe => {
                    self.light_table_ui.loupe_active = !self.light_table_ui.loupe_active;
                }
                StudioShortcutAction::LightTableRotateCw => {
                    if let Some(sel) = self.light_table_ui.selected_item {
                        if let Some(it) = self.light_table_ui.model.items.get_mut(sel) {
                            it.rotation_deg = (it.rotation_deg + 15.0).rem_euclid(360.0);
                        }
                    }
                }
                StudioShortcutAction::LightTableRotateCcw => {
                    if let Some(sel) = self.light_table_ui.selected_item {
                        if let Some(it) = self.light_table_ui.model.items.get_mut(sel) {
                            it.rotation_deg = (it.rotation_deg - 15.0).rem_euclid(360.0);
                        }
                    }
                }
                StudioShortcutAction::LightTableToggleRail => {
                    self.light_table_ui.rail_open = !self.light_table_ui.rail_open;
                }
            }
        }
    }

    fn visible_selection(&self) -> Vec<usize> {
        self.visible_record_indices().into_iter().filter(|i| self.multi_selected.contains(i)).collect()
    }

    fn paste_to_selection(&mut self) {
        self.flush_pending_history_commit();
        let Some(src) = self.clipboard_ui.copied_edit.clone() else { return; };
        let mut targets = self.visible_selection();
        if targets.is_empty() && self.mode != StudioMode::Library && !self.records.is_empty() {
            targets.push(self.primary_photo_idx);
        }
        for idx in targets {
            let id = self.records[idx].id.clone();
            if let Some(dst) = self.edits_by_id.get_mut(&id) {
                let before = dst.clone();
                apply_partial_clipboard(&src, dst, &self.clipboard_ui.selected_groups);
                if *dst != before {
                    self.commit_history_step_for_id(&id, "Paste Settings", "Paste");
                }
            }
        }
    }

    fn update_metadata(&mut self, rating: Option<u8>, label: Option<ColourLabel>) {
        let mut persisted: HashMap<String, Vec<(usize, String)>> = HashMap::new();
        let mut applied = Vec::new();
        for idx in self.visible_selection() {
            let id = &self.records[idx].id;
            if let Some(source) = self.catalog_source_by_frame.get(id) {
                persisted.entry(source.clone()).or_default().push((idx, id.clone()));
            } else {
                applied.push(idx); // bundled demo
            }
        }
        if let Some(store) = &self.concrete_storage {
            for (source, batch) in persisted {
                let ids: Vec<_> = batch.iter().map(|(_, id)| id.clone()).collect();
                let result = match (rating, label) {
                    (Some(_), None) => store.set_rating(&source, &ids, rating),
                    (None, Some(_)) => store.set_color_label(&source, &ids, label),
                    _ => return,
                };
                match result {
                    Ok(_) => applied.extend(batch.into_iter().map(|(idx, _)| idx)),
                    Err(e) => self.operation_error = Some(format!("{}: {e}", self.i18n.tr("Library"))),
                }
            }
        }
        if !applied.is_empty() {
            if let Some(p)=self.page_state.as_mut(){p.dirty=true;}
        }
        for idx in applied {
            if let Some(r) = rating { self.records[idx].rating = r; }
            if let Some(c) = label { self.records[idx].color_label = c; }
        }
    }

    fn create_variant(&mut self, base_idx: usize, clone_edit: bool) {
        if self.page_state.is_some() {
            if !self.catalog_grid_ready() { return; }
            let Some(key)=self.page_state.as_ref().and_then(|s|s.keys.get(base_idx)).cloned() else{return;};
            self.flush_pending_history_commit();
            let Some(store)=self.concrete_storage.as_ref() else{return;};
            let result=if clone_edit {
                store.clone_variant(Some(&key.source_id), &key.image_id, Some(&key.variant_id))
            } else {
                store.create_new_variant(Some(&key.source_id), &key.image_id)
            };
            match result {
                Ok(created)=>{
                    let state=self.page_state.as_mut().unwrap();
                    state.focus_after_write=Some(BrowserRowKey { source_id:key.source_id, image_id:created.image_id, variant_id:created.variant_id });
                    state.dirty=true;
                }
                Err(err)=>self.operation_error=Some(format!("{}: {err}",self.i18n.tr("Library"))),
            }
            return;
        }
        let Some(base_rec) = self.records.get(base_idx).cloned() else {
            return;
        };
        let next_var = self
            .records
            .iter()
            .filter(|r| r.path == base_rec.path)
            .map(|r| r.variant_index)
            .max()
            .unwrap_or(1)
            + 1;
        let new_id = format!("{}-v{next_var}", base_rec.id);
        let new_edit = if clone_edit {
            self.edits_by_id
                .get(&base_rec.id)
                .cloned()
                .unwrap_or_else(|| self.default_frame_edit_from_settings())
        } else {
            self.default_frame_edit_from_settings()
        };
        let mut new_rec = base_rec;
        new_rec.id = new_id.clone();
        new_rec.variant_index = next_var;
        new_rec.film_stock = new_edit.film_stock.clone();
        new_rec.paper_stock = if new_edit.applies_film() && !new_edit.scan_film {
            Some(new_edit.print_stock.clone())
        } else {
            None
        };
        self.dirty_thumbnails.insert(new_id.clone());
        self.edits_by_id.insert(new_id, new_edit);
        self.records.insert(base_idx + 1, new_rec);
        self.primary_photo_idx = base_idx + 1;
        self.frame_dirty = true;
    }

    fn default_frame_edit_from_settings(&self) -> FrameEdit {
        let mut fe = FrameEdit::default();
        self.settings_ui.apply_develop_defaults(&mut fe);
        fe
    }

    fn commit_or_defer_edit(
        &mut self,
        ctx: &egui::Context,
        id: String,
        edit: FrameEdit,
        label: &str,
        origin: &str,
    ) {
        if let Some((prev_id, _, _)) = &self.pending_history_commit {
            if prev_id != &id {
                self.flush_pending_history_commit();
            }
        }
        self.dirty_thumbnails.insert(id.clone());
        self.edits_by_id.insert(id.clone(), edit);
        self.frame_dirty = true;
        ctx.request_repaint(); // The viewport pump runs before this input was applied.
        if ctx.input(|i| i.pointer.any_down()) {
            self.pending_history_commit = Some((id, label.to_owned(), origin.to_owned()));
        } else {
            self.flush_pending_history_commit();
            self.record_history_step(label, origin);
        }
    }


    fn desired_catalog_scope(&self) -> Option<LibraryScope> {
        let active = self.page_state.as_ref()?;
        let source = self
            .sources
            .get(self.active_source_idx)
            .map(|s| s.id.clone())
            .unwrap_or_else(|| active.scope.source.clone());
        let mut query = ExtendedImageQuery::from_facet_filter(&self.facet_filter);
        if !self.browser_search.trim().is_empty() {
            query.text = self.browser_search.trim().to_owned();
        }
        query.sort_by = sql_sort(self.sort_field);
        query.descending = !self.sort_ascending;
        let collection = match self.active_collection_id.as_str() {
            "col-all" | "" => COL_ALL_IMAGES.to_owned(),
            "col-trash" => COL_TRASH.to_owned(),
            "col-favs" => {
                query.min_rating = query.min_rating.max(5);
                COL_ALL_IMAGES.to_owned()
            }
            c => c.to_owned(),
        };
        if collection.starts_with("folder:") || collection.starts_with("session:") {
            query.include_subfolders=self.library_include_subfolders;
        }
        Some(LibraryScope {
            source,
            collection,
            query,
        })
    }

    // Called only once per user/query change, never once per paint. The worker
    // performs SQLite filtering/counting and edit hydration outside the UI thread.
    fn start_catalog_page(&mut self, wanted: LibraryScope, index: usize, ctx: &egui::Context) {
        let warm = self.warm_catalog_ids();
        let edit_epoch = self.catalog_edit_epoch;
        let (Some(store), Some(state)) = (self.concrete_storage.clone(), self.page_state.as_mut())
        else {
            return;
        };
        if state.pending.is_some() {
            return;
        }
        if !browser_page_supported(Some(&wanted.collection), &wanted.query) {
            state.failed = Some(wanted);
            state.message=Some("This filter is not available in the paged browser. Clear the filter and try again.".into());
            return;
        }
        let mut start_index = 0;
        let mut start = None;
        if !state.dirty && wanted == state.scope && index > 0 {
            if index == state.page + 1 {
                if let Some(c) = state.next.clone() {
                    start_index = index;
                    start = Some(c);
                } else {
                    return;
                }
            } else if let Some((i, c)) = state
                .bookmarks
                .iter()
                .filter(|(i, _)| *i <= index)
                .max_by_key(|(i, _)| *i)
            {
                start_index = *i;
                start = Some(c.clone());
            }
        }
        if let Some(cursor) = start.clone() {
            state.bookmark(start_index, cursor);
        }
        state.failed = None;
        state.message = None;
        let (tx, rx) = std::sync::mpsc::channel();
        state.pending = Some(rx);
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let mut index_to_load = index;
            let load = (|| -> Result<(BrowserPage, Vec<PageEdit>), String> {
                let mut cursor = start;
                let mut at = start_index;
                loop {
                    let page = match store.browse_page(
                        Some(&wanted.source),
                        Some(&wanted.collection),
                        &wanted.query,
                        cursor.as_ref(),
                        CATALOG_PAGE_SIZE,
                        true,
                    ) {
                        Ok(p) => p,
                        Err(BrowserPageError::StaleCursor) if cursor.is_some() => {
                            // Catalog changed while a page was visible. Never mix revisions.
                            cursor = None;
                            at = 0;
                            index_to_load = 0;
                            continue;
                        }
                        Err(e) => return Err(e.to_string()),
                    };
                    if at >= index_to_load || page.next.is_none() {
                        index_to_load = at;
                        let edits = PageEdit::load(&store, &page.rows, &warm).map_err(|e| e.to_string())?;
                        return Ok((page, edits));
                    }
                    at += 1;
                    cursor = page.next;
                }
            })();
            let _ = tx.send(PageCompletion {
                scope: wanted,
                page: index_to_load,
                edit_epoch,
                result: load,
            });
            ctx.request_repaint();
        });
    }

    fn drive_catalog_page(&mut self, ctx: &egui::Context) {
        // Never let a background metadata refresh commit/overwrite a live drag.
        if self.pending_history_commit.is_some() { return; }
        let Some(wanted) = self.desired_catalog_scope() else {
            return;
        };
        if self
            .page_state
            .as_ref()
            .is_some_and(|p| p.scope.source != wanted.source)
        {
            if let Some(store) = self.concrete_storage.clone() {
                match store.select_source(&wanted.source) {
                    Ok(_) => {
                        self.sync_from_storage_if_populated();
                    }
                    Err(e) => {
                        self.operation_error = Some(e.to_string());
                    }
                }
                return;
            }
        }
        let response = self
            .page_state
            .as_ref()
            .and_then(|s| s.pending.as_ref())
            .map(|rx| rx.try_recv());
        if let Some(result) = response {
            match result {
                Ok(done) => {
                    self.page_state.as_mut().unwrap().pending = None;
                    if done.scope == wanted {
                        if done.edit_epoch != self.catalog_edit_epoch {
                            self.page_state.as_mut().unwrap().dirty = true;
                            self.start_catalog_page(wanted, done.page, ctx);
                            return;
                        }
                        match done.result {
                            Ok((page, edits)) => {
                                self.use_catalog_page(done.scope, done.page, page, edits)
                            }
                            Err(msg) => {
                                let s = self.page_state.as_mut().unwrap();
                                s.failed = Some(wanted.clone());
                                s.message = Some(msg);
                            }
                        }
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    return;
                }
                Err(_) => {
                    let s = self.page_state.as_mut().unwrap();
                    s.pending = None;
                    s.failed = Some(wanted.clone());
                    s.message = Some("Could not load this catalog page.".into());
                }
            }
        }
        let state = self.page_state.as_ref().unwrap();
        if state.failed.as_ref() != Some(&wanted) && (state.scope != wanted || state.dirty) {
            // Rating/label writes invalidate keyset cursors, not the user's page.
            let index = if state.scope == wanted { state.page } else { 0 };
            self.start_catalog_page(wanted, index, ctx);
        }
    }

    fn drive_catalog_facets(&mut self, ctx:&egui::Context) {
        if self.mode!=StudioMode::Library || self.lib_tab!=LibraryNavTab::Filters { return; }
        let Some(wanted)=self.desired_catalog_scope() else{return;};
        let Some(state)=self.page_state.as_mut() else{return;};
        if state.scope!=wanted || state.dirty || state.pending.is_some() {return;}
        if let Some((scope,rx))=&state.facet_job {
            match rx.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty)=>return,
                other=>{
                    let scope=scope.clone();
                    let counts=other.unwrap_or_else(|_|Err("Catalog facet worker stopped".into()));
                    if scope==wanted {
                        if let Err(e)=&counts{self.operation_error=Some(e.clone());}
                        state.facets=Some((scope,counts));
                    }
                    state.facet_job=None;
                }
            }
        }
        if state.facets.as_ref().is_some_and(|(scope,_)|scope==&wanted){return;}
        let Some(store)=self.concrete_storage.clone() else{return;};
        let (tx,rx)=std::sync::mpsc::channel();state.facet_job=Some((wanted.clone(),rx));
        let ctx=ctx.clone();
        std::thread::spawn(move||{
            let result=store.browse_facet_counts(Some(&wanted.source),Some(&wanted.collection),&wanted.query)
                .map(|f|crate::views::library::LibraryFacetsSummary{total_matching:f.total,
                    min_rating_counts:f.min_rating_counts,
                    colour_counts:f.colors.into_iter().enumerate().map(|(i,n)|(spk_storage::catalog_db::index_to_colour(i as i32),n)).collect(),
                    camera_counts:f.cameras,lens_counts:f.lenses,film_counts:f.films})
                .map_err(|e|e.to_string());
            let _=tx.send(result);ctx.request_repaint();
        });
    }

    fn use_catalog_page(
        &mut self,
        scope: LibraryScope,
        index: usize,
        page: BrowserPage,
        edits: Vec<PageEdit>,
    ) {
        self.flush_pending_history_commit();
        let s = self.page_state.as_mut().unwrap();
        let old_primary = s.keys.get(self.primary_photo_idx).cloned();
        let old_selected: std::collections::HashSet<_> = self
            .multi_selected
            .iter()
            .filter_map(|&i| s.keys.get(i).cloned())
            .collect();
        if s.dirty || s.scope != scope { s.facets=None; s.facet_job=None; }
        if s.scope != scope {
            s.focuses.clear();
        } else if s.page != index {
            if let Some(key) = old_primary.clone() {
                s.focuses.retain(|(i, _)| *i != s.page);
                if s.focuses.len() == CURSOR_CACHE_SIZE {
                    s.focuses.pop_front();
                }
                s.focuses.push_back((s.page, key));
            }
        }
        let saved = s
            .focuses
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, k)| k.clone());
        if s.dirty || s.scope != scope || index == 0 {
            s.bookmarks.clear();
        }
        s.scope = scope;
        s.page = index;
        s.next = page.next;
        s.failed = None;
        s.message = None;
        s.dirty = false;
        s.total = page
            .counts
            .expect("count requested for the first page and carried on subsequent pages");
        let old_keys = std::mem::replace(&mut s.keys, page.rows.iter().map(|r| r.key.clone()).collect());
        self.primary_photo_idx = old_primary
            .iter()
            .chain(saved.iter())
            .find_map(|p| s.keys.iter().position(|k| k == p))
            .unwrap_or(0);
        self.multi_selected = s
            .keys
            .iter()
            .enumerate()
            .filter_map(|(i, k)| old_selected.contains(k).then_some(i))
            .collect();
        if let Some(new_key)=s.focus_after_write.take() {
            if let Some(i)=s.keys.iter().position(|k|k==&new_key) {
                self.primary_photo_idx=i;
                self.multi_selected.clear();
            }
        }
        if !s.keys.is_empty() && self.multi_selected.is_empty() {
            self.multi_selected.insert(self.primary_photo_idx);
        }
        self.install_catalog_records(&old_keys, page.rows.into_iter().map(|r| r.record).collect(), edits);
    }

    fn catalog_grid_ready(&self) -> bool {
        let Some(s) = self.page_state.as_ref() else {
            return true;
        };
        !s.dirty
            && s.pending.is_none()
            && self.desired_catalog_scope().as_ref() == Some(&s.scope)
            && s.failed.as_ref() != Some(&s.scope)
    }

    fn catalog_pager_header(&mut self, ui: &mut egui::Ui) -> bool {
        let Some(wanted) = self.desired_catalog_scope() else {
            return true;
        };
        let state = self.page_state.as_ref().unwrap();
        let can_show = self.catalog_grid_ready();
        let failed = state.failed.as_ref() == Some(&wanted);
        let mut action = None;
        let mut reset = false;
        let lang = self.i18n.active_locale_code();
        let zh = lang.starts_with("zh");
        ui.horizontal_wrapped(|ui| {
            if wanted.collection.starts_with("folder:") || wanted.collection.starts_with("session:") {
                ui.checkbox(&mut self.library_include_subfolders, if zh { "\u{5305}\u{542b}\u{5b50}\u{6587}\u{4ef6}\u{5939}" } else { "Include subfolders" });
            }
            if ui
                .add_enabled(
                    can_show && state.page > 0,
                    egui::Button::new(if zh { "上一页" } else { "Previous page" }),
                )
                .clicked()
            {
                action = Some(state.page - 1);
            }
            if ui
                .add_enabled(
                    can_show && state.next.is_some(),
                    egui::Button::new(if zh { "下一页" } else { "Next page" }),
                )
                .clicked()
            {
                action = Some(state.page + 1);
            }
            if can_show {
                let pages = state.total.rows.div_ceil(CATALOG_PAGE_SIZE).max(1);
                ui.label(if zh {
                    format!(
                        "{}/{} 页 · 共 {} 个版本 / {} 张原图",
                        state.page + 1,
                        pages,
                        state.total.rows,
                        state.total.originals
                    )
                } else {
                    format!(
                        "Page {}/{} · {} variants / {} originals",
                        state.page + 1,
                        pages,
                        state.total.rows,
                        state.total.originals
                    )
                });
            } else if failed {
                ui.label(state.message.as_deref().unwrap_or("Unavailable"));
                if ui.button("Reset view").clicked() {
                    reset = true;
                }
            } else {
                ui.spinner();
            }
        });
        ui.small(if zh {
            "选择和批量操作仅限当前页。"
        } else {
            "Selection and batch actions apply to this page only."
        });
        if reset {
            self.browser_search.clear();
            self.facet_filter = FacetFilter::default();
            self.active_collection_id = COL_ALL_IMAGES.to_owned();
            if let Some(s) = self.page_state.as_mut() {
                s.failed = None;
                s.dirty = true;
            }
            ui.ctx().request_repaint();
        }
        if let Some(n) = action {
            self.start_catalog_page(wanted, n, ui.ctx());
            return false;
        }
        can_show
    }
    /// Refresh the current catalog window after an external or app-side change.
    /// An unwritten demo window is left alone when there is no populated source.
    pub fn sync_from_storage_if_populated(&mut self) {
        self.flush_pending_history_commit();
        let Some(stor) = &self.concrete_storage else {
            return;
        };
        let Ok(srcs) = stor.list_sources() else {
            return;
        };
        if srcs.is_empty() {
            return;
        }
        let sel_id = srcs
            .iter()
            .find(|s| s.selected)
            .or_else(|| srcs.first())
            .map(|s| s.id.clone());
        let mut base_query=ExtendedImageQuery::from_facet_filter(&FacetFilter::default());
        base_query.sort_by=sql_sort(self.sort_field);base_query.descending=!self.sort_ascending;
        let Ok(head)=stor.browse_page(sel_id.as_deref(), Some(COL_ALL_IMAGES), &base_query, None, CATALOG_PAGE_SIZE, true) else{return;};
        let total=head.counts.unwrap_or(BrowserCounts{rows:head.rows.len(),originals:head.rows.len()});
        let Some(sid)=sel_id.as_ref() else{return;};
        // Even a one-image or empty *opened* catalog must query real album/trash membership.
        // Only the absence of a registered source above selects the bundled sample library.
        let page_state=Some(CatalogPageState{
            scope:LibraryScope{source:sid.clone(),collection:COL_ALL_IMAGES.to_owned(),query:base_query},
            page:0,large_source:total.rows>CATALOG_PAGE_SIZE,focus_after_write:None,total,keys:head.rows.iter().map(|r|r.key.clone()).collect(),next:head.next,
            bookmarks:Default::default(),focuses:Default::default(),dirty:false,pending:None,failed:None,message:None,facets:None,facet_job:None,
        });
        let edits = match PageEdit::load(stor, &head.rows, &self.warm_catalog_ids()) {
            Ok(edits) => edits,
            Err(e) => { self.operation_error = Some(e.to_string()); return; }
        };
        let recs:Vec<_>=head.rows.into_iter().map(|r|r.record).collect();
        let same_source = self.sources.get(self.active_source_idx).map(|s| s.id.as_str()) == sel_id.as_deref();
        let old_order = self.visible_record_indices();
        let (primary, selected) = reconcile_catalog_selection(
            &self.records, &old_order, self.primary_photo_idx, &self.multi_selected, &recs,
        );
        if let Ok(cols) = stor.list_collections(sel_id.as_deref()) {
            if !cols.is_empty() {
                if !same_source || !cols.iter().any(|c| c.id == self.active_collection_id) {
                    self.active_collection_id = cols[0].id.clone();
                }
                self.collections = cols;
            }
        }
        self.active_source_idx = srcs.iter().position(|s| s.selected).unwrap_or(0);
        self.sources = srcs;
        // An explicit reopen/resync can also change the history timeline externally.
        self.hydrated_histories.clear();
        self.timelines.clear();
        let old_keys = self.page_state.take().map(|p| p.keys).unwrap_or_default();
        self.page_state=page_state;
        self.primary_photo_idx = primary;
        self.multi_selected = selected;
        self.install_catalog_records(&old_keys, recs, edits);
    }

    pub fn import_staged_into_studio(&mut self) -> bool {
        if let Some(stor) = self.concrete_storage.clone() {
            let paths: Vec<_> = self.import_ui.staged_files.iter()
                .filter(|(p, on)| *on && p.is_file()).map(|(p, _)| p.clone()).collect();
            if paths.is_empty() { return false; }
            let sid = match stor.selected_source_id() {
                Some(id) => id,
                None => {
                    let root = stor.app_data_root().join("DefaultCatalog");
                    let legacy = root.join("SpektraLab Studio.spkcatalog");
                    let cat = if legacy.is_dir() {
                        legacy
                    } else {
                        root.join("SpektraLab-WinRust Studio.spkcatalog")
                    };
                    match stor.open_catalog(&cat) {
                        Ok(source) => source.id,
                        Err(e) => { self.operation_error = Some(format!("{}: {e}", self.i18n.tr("Import"))); return false; }
                    }
                }
            };
            let mode = match self.import_ui.mode {
                ImportPlacementMode::ReferenceInPlace => ImportMode::Reference,
                ImportPlacementMode::CopyIntoLibrary => ImportMode::Copy,
            };
            let report = match stor.import_into_source(&sid, &paths, Some(mode), self.import_ui.skip_duplicates) {
                Ok((report, _)) => report,
                Err(e) => { self.operation_error = Some(format!("{}: {e}", self.i18n.tr("Import"))); return false; }
            };
            // Restrict defaults to the catalog's receipt, not a diff against a filtered/capped view.
            let mut edit = self.default_frame_edit_from_settings();
            self.import_ui.apply_import_defaults(&mut edit);
            for id in &report.added_image_ids {
                if let Err(e) = stor.save_frame_edit_for_source(&sid, id, &edit, "Import Defaults", "Import") {
                    self.operation_error = Some(format!("{}: {e}", self.i18n.tr("Import")));
                    break;
                }
            }
            if report.added > 0 {
                self.sync_from_storage_if_populated();
                if let Some(last) = report.added_image_ids.last() {
                    if let Some(idx) = self.records.iter().position(|r| &r.id == last) {
                        self.primary_photo_idx = idx;
                        self.multi_selected = BTreeSet::from([idx]);
                    }
                }
            }
            return true;
        }

        let prev_len = self.records.len();
        crate::views::import::commit_staged_imports(&self.import_ui, &mut self.records);
        let mut seed_fe = self.default_frame_edit_from_settings();
        self.import_ui.apply_import_defaults(&mut seed_fe);
        for rec in self.records.iter_mut().skip(prev_len) {
            rec.film_stock = seed_fe.film_stock.clone();
            rec.paper_stock = if seed_fe.applies_film() && !seed_fe.scan_film {
                Some(seed_fe.print_stock.clone())
            } else {
                None
            };
            self.dirty_thumbnails.insert(rec.id.clone());
            self.edits_by_id.insert(rec.id.clone(), seed_fe.clone());
        }
        self.frame_dirty = true;
        self.records.len() > prev_len
    }

    pub fn run_active_export(&mut self) {
        if let Some(note) = self.export_ui.hdr_heif_refusal_note(&self.active_edit(), &self.i18n) {
            self.export_ui.last_outcome_note = Some(note);
            return;
        }
        let jobs: Vec<(ExportRecipe, Option<spk_contracts::model::PrintLayout>)> =
            if self.export_ui.mode == ExportModeTab::PrintLayout {
                let mut rec = self
                    .export_ui
                    .recipes
                    .get(self.export_ui.active_recipe_idx)
                    .cloned()
                    .unwrap_or_default();
                // PrintSheetComposer supports SDR JPEG & TIFF (`PrintSheetComposer::validate_format`)
                if !matches!(rec.format, ExportFormat::JPEG | ExportFormat::TIFF) {
                    rec.format = ExportFormat::JPEG;
                }
                rec.iso_hdr_heif = false; // Sheet jobs are SDR; do not change the saved photo recipe.
                vec![(rec, Some(self.export_ui.print_layout.clone()))]
            } else {
                self.export_ui
                    .effective_file_recipes()
                    .into_iter()
                    .map(|r| (r, None))
                    .collect()
            };

        if jobs.is_empty() {
            return;
        }

        let p_idx = self.primary_photo_idx.min(self.records.len().saturating_sub(1));
        let (rec_path, stem) = self
            .records
            .get(p_idx)
            .map(|r| {
                let st = Path::new(&r.file_name)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("_DSC0061")
                    .to_owned();
                (r.path.clone(), st)
            })
            .unwrap_or_else(|| (String::new(), "_DSC0061".to_owned()));
        // The empty-path GPU export is explicitly reserved for generated demo pixels.
        // A missing or disconnected catalog original must never export the cached/demo scene.
        let rec_path=if self.concrete_storage.is_some() {
            match self.records.get(p_idx) {
                Some(r) if self.catalog_source_by_frame.contains_key(&r.id)=>{
                    if rec_path.is_empty() || !Path::new(&rec_path).is_file() {
                        self.export_ui.last_outcome_note=Some(format!("{}: {}", self.i18n.tr("Original file unavailable"), r.file_name));
                        return;
                    }
                    rec_path
                }
                Some(_) if self.page_state.is_none()=>String::new(),
                _=>{
                    self.export_ui.last_outcome_note=Some(self.i18n.tr("No photograph selected").to_owned());
                    return;
                }
            }
        } else {rec_path};
        let edit = self.active_edit();

        if self.concrete_engine.is_some() && self.concrete_io.is_some() {
            if let Some(disp) = &self.agent_dispatcher {
                disp.set_export_in_progress(true);
            }
            let fallback_w = self.cached_scene_w.max(640);
            let fallback_h = self.cached_scene_h.max(480);
            let mut outcomes = Vec::with_capacity(jobs.len());
            let mut first_err: Option<String> = None;
            for (rec, print_layout) in &jobs {
                match self.gpu_session.export_full_on_gpu(
                    &rec_path,
                    &stem,
                    &self.cached_linear_rgb,
                    fallback_w,
                    fallback_h,
                    &edit,
                    rec,
                    print_layout.clone(),
                    &self.export_ui.destination_folder,
                    self.settings_ui.prefer_system_wic_raw,
                    self.engine.as_ref(),
                    self.io.as_ref(),
                    self.grading.as_ref(),
                    self.concrete_io.as_deref(),
                    Some(&self.overscan_catalog),
                ) {
                    Ok(outcome) => outcomes.push(outcome),
                    Err(err) => {
                        first_err = Some(err.to_string());
                        break;
                    }
                }
            }
            if let Some(disp) = &self.agent_dispatcher {
                disp.set_export_in_progress(false);
            }
            if let Some(err) = first_err {
                let err_pfx = crate::views::tr_quad(
                    &self.i18n,
                    "Export refused/failed",
                    "Export refused/failed",
                    "导出被拒绝或失败",
                    "匯出被拒絕或失敗",
                    "書き出し失敗",
                );
                self.export_ui.last_outcome_note = Some(format!("{err_pfx}: {err}"));
                return;
            }
            if outcomes.len() == 1 {
                let outcome = &outcomes[0];
                let exp_word = crate::views::tr_quad(
                    &self.i18n,
                    "Exported",
                    "Exported",
                    "已导出",
                    "已匯出",
                    "書き出し完了",
                );
                self.export_ui.last_outcome_note = Some(format!(
                    "✓ {exp_word} {} ({}×{}, {:.1} KB)",
                    outcome.written_path.display(),
                    outcome.width,
                    outcome.height,
                    (outcome.bytes as f64) / 1024.0
                ));
            } else if !outcomes.is_empty() {
                let total_kb: f64 =
                    outcomes.iter().map(|o| o.bytes as f64).sum::<f64>() / 1024.0;
                let n = outcomes.len();
                let dst = self.export_ui.destination_folder.display();
                let msg = crate::views::tr_quad(
                    &self.i18n,
                    "Exported batch summary",
                    &format!("✓ Exported {n} files to {dst} ({total_kb:.1} KB total)"),
                    &format!("✓ 已批量导出 {n} 个文件至 {dst}（共 {total_kb:.1} KB）"),
                    &format!("✓ 已批次匯出 {n} 個檔案至 {dst}（共 {total_kb:.1} KB）"),
                    &format!("✓ {n} 個のファイルを {dst} に書き出しました（計 {total_kb:.1} KB）"),
                );
                self.export_ui.last_outcome_note = Some(msg);
            }
            return;
        }

        let _ = std::fs::create_dir_all(&self.export_ui.destination_folder);
        let mut written_paths = Vec::with_capacity(jobs.len());
        for (rec, _) in &jobs {
            let fname = crate::views::export::preview_export_filename(rec, &stem, &edit);
            let mut out_path = self.export_ui.destination_folder.join(&fname);
            if out_path.exists() {
                let base = Path::new(&fname)
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&stem);
                let ext = rec.format.file_extension();
                for suffix in 2..10_000u32 {
                    let cand = self
                        .export_ui
                        .destination_folder
                        .join(format!("{base}-{suffix}.{ext}"));
                    if !cand.exists() {
                        out_path = cand;
                        break;
                    }
                }
            }
            if let Some(ev) = &self.evaluated {
                if !ev.developed_rgba8.is_empty() {
                    let _ = image::save_buffer(
                        &out_path,
                        &ev.developed_rgba8,
                        ev.width,
                        ev.height,
                        image::ColorType::Rgba8,
                    );
                }
            }
            written_paths.push(out_path);
        }
        if written_paths.len() == 1 {
            let exp_word = crate::views::tr_quad(
                &self.i18n,
                "Exported",
                "Exported",
                "已导出",
                "已匯出",
                "書き出し完了",
            );
            self.export_ui.last_outcome_note =
                Some(format!("✓ {exp_word} {}", written_paths[0].display()));
        } else {
            let n = written_paths.len();
            let dst = self.export_ui.destination_folder.display();
            let msg = crate::views::tr_quad(
                &self.i18n,
                "Exported batch fallback",
                &format!("✓ Exported {n} files to {dst}"),
                &format!("✓ 已批量导出 {n} 个文件至 {dst}"),
                &format!("✓ 已批次匯出 {n} 個檔案至 {dst}"),
                &format!("✓ {n} 個のファイルを {dst} に書き出しました"),
            );
            self.export_ui.last_outcome_note = Some(msg);
        }
    }

    /// Core UI rendering pass shared between live `eframe::App::ui` and headless / offscreen DX12
    /// `--capture-screenshots` runs.
    pub fn render_studio_ui(
        &mut self,
        ui: &mut egui::Ui,
        wgpu_state: Option<&egui_wgpu::RenderState>,
    ) {
        let ctx = ui.ctx().clone();

        // Sync regional CJK/Hangul & `_meta.fonts` fallback order whenever active locale or pack revision changes
        crate::views::sync_shared_i18n(&self.i18n);
        let cur_lang = self.i18n.language();
        let cur_code = self.i18n.active_locale_code();
        let cur_rev = self.i18n.revision();
        if cur_lang != self.applied_lang
            || cur_code != self.applied_locale_code
            || cur_rev != self.applied_i18n_revision
        {
            let desc = self.i18n.active_locale_descriptor();
            crate::configure_windows_fonts_for_locale(&ctx, &desc);
            self.applied_lang = cur_lang;
            self.applied_locale_code = cur_code;
            self.applied_i18n_revision = cur_rev;
        }

        if let Some(ref prefs_path) = self.preferences_path {
            let cur_prefs = self.settings_ui.to_persisted_preferences();
            if self.last_saved_prefs.as_ref() != Some(&cur_prefs) {
                let _ = self.settings_ui.save_preferences_to(prefs_path);
                self.last_saved_prefs = Some(cur_prefs);
            }
        }

        // Sync `InterfaceScale` (`80%` / `100%` / `120%` / `150%`) to live `egui` zoom factor
        let desired_zoom = self.settings_ui.interface_scale.factor();
        if (self.applied_zoom - desired_zoom).abs() > 1e-4 {
            ctx.set_zoom_factor(desired_zoom);
            self.applied_zoom = desired_zoom;
        }

        // Resolve `Dark` / `Light` / `System` (live Windows 11 `AppsUseLightTheme` + `egui` theme)
        let eff_theme = resolve_effective_appearance(&ctx, self.settings_ui.theme);
        let desired_palette = match eff_theme {
            spk_contracts::theme::AppearanceTheme::Light => StudioPalette::LIGHT,
            spk_contracts::theme::AppearanceTheme::Dark
            | spk_contracts::theme::AppearanceTheme::System => StudioPalette::DARK,
        };
        if self.palette != desired_palette {
            self.palette = desired_palette;
            apply_studio_palette(&ctx, &self.palette);
            apply_dwm_window_theme(eff_theme);
        }

        if let Some(disp) = &self.agent_dispatcher {
            disp.set_allow_agent_access(self.settings_ui.allow_agent_access);
        }

        if !self.dwm_applied {
            apply_dwm_window_theme(eff_theme);
            if let Some(rs) = wgpu_state {
                let info = rs.adapter.get_info();
                self.set_adapter_info(info);
            }
            self.dwm_applied = true;
        }

        // Flush any deferred interactive slider/canvas commit once pointer buttons are released
        if !ctx.input(|i| i.pointer.any_down()) {
            self.flush_pending_history_commit();
        }

        self.drive_catalog_page(&ctx);
        self.drive_catalog_facets(&ctx);

        // 1. Evaluate Keyboard Shortcuts (plain keys strictly suppressed while typing!)
        let wm_selected = matches!(self.selected_layer, SelectedLayerRow::Watermark(_));
        let in_lt = self.active_cover == ActiveCover::LightTable;
        let actions = collect_shortcut_actions(&ctx, None, wm_selected, in_lt);
        if !actions.is_empty() {
            self.apply_shortcut_actions(&ctx, &actions);
        }

        // Hold-Space momentary Original peek
        if self.settings_ui.space_hold_mode && !ctx.egui_wants_keyboard_input() {
            self.space_peek_original = ctx.input(|i| i.key_down(egui::Key::Space));
        }

        let thumb_budget = if wgpu_state.is_some() || self.page_state.is_some() { 2 } else { usize::MAX };
        let active_id_now = self.active_image_id();
        if !self.records.is_empty(){self.ensure_history_loaded(&active_id_now);}
        if let Some(error) = self.operation_error.clone() {
            egui::Panel::top("operation_error").show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(error);
                    if ui.small_button("×").clicked() { self.operation_error = None; }
                });
            });
        }
        // Submit/bind the latest main preview before any synchronous thumbnail work.
        self.pump_async_viewport_canvas(&ctx, wgpu_state);
        self.poll_source_info(&ctx);
        let darkroom_gesture = self.active_cover == ActiveCover::None && !self.full_grid
            && self.mode != StudioMode::Library && ctx.input(|i| i.pointer.any_down());
        if !darkroom_gesture {
            if self.active_cover == ActiveCover::LightTable || self.full_grid
                || self.mode == StudioMode::Library || self.right_browser_open
            {
                self.ensure_thumbnails_budgeted(&ctx, thumb_budget);
            } else if !self.thumbnail_rgba_cache.contains_key(&active_id_now)
                || self.dirty_thumbnails.contains(&active_id_now)
            {
                self.ensure_thumbnails_budgeted(&ctx, 1);
            }
        }
        // During a drag keep displaying the last thumbnail (including in the right
        // browser). Dirty IDs coalesce; the pointer-release frame develops the final edit.

        // 2. Full-Window Covers & Sheets (`LightTable`, `Import`, `Export`, `Settings`, `Migration`, `History`, `Presets`)
        //    Rendered cleanly BEFORE `TopToolbar` so full-window covers never suffer dual-toolbar collision!
        if self.active_cover != ActiveCover::None {
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(to_color32(self.palette.background)))
                .show(ui, |ui| match self.active_cover {
                    ActiveCover::Migration => {
                        if show_library_migration_cover(
                            ui,
                            &self.palette,
                            &self.i18n,
                            &mut self.migration_ui,
                        ) {
                            self.active_cover = ActiveCover::None;
                        }
                    }
                    ActiveCover::LightTable => {
                        if show_light_table_screen(
                            ui,
                            &self.palette,
                            &self.i18n,
                            &self.catalog,
                            &self.records,
                            &self.thumbnail_handles,
                            &self.thumbnail_rgba_cache,
                            &mut self.light_table_ui,
                        ) {
                            self.active_cover = ActiveCover::None;
                        }
                    }
                    ActiveCover::Import => {
                        match show_import_screen(ui, &self.palette, &self.i18n, &mut self.import_ui, &self.records) {
                            ImportScreenEvent::Cancel => self.active_cover = ActiveCover::None,
                            ImportScreenEvent::Commit => {
                                if self.import_staged_into_studio() { self.active_cover = ActiveCover::None; }
                            }
                            ImportScreenEvent::None => {}
                        }
                    }
                    ActiveCover::Export => {
                        let edit_snap = self.active_edit();
                        let (nw, nh, stem) = self.active_photo_dimensions_and_stem();
                        let prev_tex = self.canvas_textures.after_texture();
                        match show_export_screen(
                            ui,
                            &self.palette,
                            &self.i18n,
                            &mut self.export_ui,
                            &edit_snap,
                            &stem,
                            nw,
                            nh,
                            prev_tex,
                        ) {
                            ExportScreenEvent::Close => self.active_cover = ActiveCover::None,
                            ExportScreenEvent::RunExport => self.run_active_export(),
                            ExportScreenEvent::None => {}
                        }
                    }
                    ActiveCover::History => {
                        let id = self.active_image_id();
                        let (entries, cur) = self
                            .timelines
                            .get(&id)
                            .map(|t| (t.entries.as_slice(), t.cursor))
                            .unwrap_or_default();
                        match show_edit_history_sheet(
                            ui,
                            &self.palette,
                            &self.i18n,
                            entries,
                            cur,
                        ) {
                            HistorySheetAction::Close => self.active_cover = ActiveCover::None,
                            HistorySheetAction::GoToStep(step_i) => { self.go_to_history_step(step_i); }
                            HistorySheetAction::ClearHistory => { self.clear_active_history(); }
                            HistorySheetAction::None => {}
                        }
                    }
                    ActiveCover::PresetsAndLuts => {
                        let cur_ed = self.active_edit();
                        match show_preset_and_lut_sheet(
                            ui,
                            &self.palette,
                            &self.i18n,
                            &mut self.clipboard_ui,
                            &cur_ed,
                            &mut self.edit_ui.managed_luts,
                        ) {
                            PresetSheetEvent::Close => self.active_cover = ActiveCover::None,
                            PresetSheetEvent::CopyChosenNow => {
                                self.clipboard_ui.copied_edit = Some(cur_ed);
                                self.active_cover = ActiveCover::None;
                            }
                            PresetSheetEvent::ApplyCombination(c_idx) => {
                                if let Some(comb) =
                                    self.clipboard_ui.combinations.get(c_idx).cloned()
                                {
                                    let id = self.active_image_id();
                                    if let Some(dst) = self.edits_by_id.get_mut(&id) {
                                        apply_partial_clipboard(
                                            &comb.snapshot,
                                            dst,
                                            &comb.groups,
                                        );
                                    }
                                    self.record_history_step(&comb.name, "Combination");
                                    self.active_cover = ActiveCover::None;
                                }
                            }
                            PresetSheetEvent::None => {}
                        }
                    }
                    ActiveCover::Settings => {
                        let (close, app_changed) = show_settings_screen(
                            ui,
                            &mut self.palette,
                            &self.i18n,
                            &mut self.settings_ui,
                            &self.supporters,
                            &self.sources,
                            &self.export_ui.recipes,
                        );
                        if app_changed {
                            let resolved =
                                resolve_effective_appearance(&ctx, self.settings_ui.theme);
                            self.palette = match resolved {
                                spk_contracts::theme::AppearanceTheme::Light => {
                                    StudioPalette::LIGHT
                                }
                                _ => StudioPalette::DARK,
                            };
                            apply_studio_palette(&ctx, &self.palette);
                            apply_dwm_window_theme(resolved);
                        }
                        if close {
                            self.save_settings_if_changed();
                            self.active_cover = ActiveCover::None;
                        }
                    }
                    ActiveCover::None => {}
                });
            return;
        }

        let id_cur = self.active_image_id();
        let (can_undo, can_redo) = self
            .timelines
            .get(&id_cur)
            .map(|tl| (tl.cursor > 0, tl.cursor + 1 < tl.entries.len()))
            .unwrap_or((false, false));
        let is_fullscreen = ctx.input(|i| i.viewport().fullscreen.unwrap_or(false));

        // 3. `35 px` `TopToolbar` (Outermost studio top panel)
        let mut tb_events = Vec::new();
        egui::Panel::top("top_toolbar")
            .exact_size(35.0)
            .frame(egui::Frame::NONE.fill(to_color32(self.palette.background)))
            .show_separator_line(false)
            .show(ui, |ui| {
                let prev_mode = self.mode;
                tb_events = show_top_toolbar(
                    ui,
                    &self.palette,
                    &self.i18n,
                    TopToolbarProps {
                        mode: &mut self.mode,
                        sidebar_open: self.left_sidebar_open,
                        full_grid: self.full_grid,
                        light_table_active: self.active_cover == ActiveCover::LightTable,
                        crop_active: self.crop_active,
                        right_browser_open: self.right_browser_open,
                        is_fullscreen,
                        compare_split: self.compare_split,
                        compare_full_original: self.compare_full_original,
                        can_undo,
                        can_redo,
                        has_clipboard: self.clipboard_ui.copied_edit.is_some(),
                        sort_field: &mut self.sort_field,
                        sort_ascending: &mut self.sort_ascending,
                        canvas_gamut: &mut self.canvas_gamut,
                        ui_scale_factor: self.settings_ui.interface_scale.factor(),
                    },
                );
                if self.mode != prev_mode {
                    self.active_cover = ActiveCover::None;
                    if self.mode != StudioMode::Library {
                        self.full_grid = false;
                    }
                }
            });

        self.handle_toolbar_events_with_ctx(Some(&ctx), tb_events);
        if self.active_cover != ActiveCover::None {
            ctx.request_repaint();
            return;
        }

        // 4. Persistent Studio Workspace:
        //    `Panel::left` -> `Panel::right` -> `Panel::bottom` -> `CentralPanel` (ALWAYS last!)
        let mut pending_lib_action: Option<LibraryAction> = None;

        if self.left_sidebar_open && !self.full_grid {
            let left_resp = egui::Panel::left("left_studio_column")
                .resizable(true)
                .default_size(356.0)
                .size_range(268.0..=500.0)
                .show_separator_line(false)
                .frame(
                    egui::Frame::NONE
                        .fill(to_color32(self.palette.background))
                        .inner_margin(Margin::symmetric(10, 8)),
                )
                .show(ui, |ui| {
                    if self.mode == StudioMode::Library {
                        let prim_idx =
                            self.primary_photo_idx.min(self.records.len().saturating_sub(1));
                        let prim = self.records.get(prim_idx).cloned();
                        let requested_scope=self.desired_catalog_scope();
                        pending_lib_action = show_library_navigator(
                            ui,
                            &self.palette,
                            &self.i18n,
                            &self.catalog,
                            &mut self.lib_tab,
                            &mut self.sources,
                            &mut self.active_source_idx,
                            &self.collections,
                            &mut self.active_collection_id,
                            &mut self.facet_filter,
                            &mut self.sidebar_filter_text,
                            prim.as_ref(),
                            prim_idx,
                            self.page_state.is_some(),
                            self.page_state.as_ref().and_then(|s|s.facets.as_ref())
                                .and_then(|(scope,v)| (Some(scope)==requested_scope.as_ref()).then(||v.as_ref().map_err(String::as_str))),
                        );
                    } else {
                        self.show_darkroom_left_column(ui);
                    }
                });
            let lr = left_resp.response.rect;
            ui.painter().line_segment(
                [
                    egui::Pos2::new(lr.right() - 0.5, lr.top()),
                    egui::Pos2::new(lr.right() - 0.5, lr.bottom()),
                ],
                Stroke::new(1.0, to_color32(self.palette.wall)),
            );
        }

        // Right Collapsible Floating Browser (`240..900 px`, rounded solid card, `wall` stroke + shadow)
        if self.right_browser_open && !self.full_grid && self.mode != StudioMode::Library {
            let vis = self.visible_record_indices();
            egui::Panel::right("right_floating_browser")
                .resizable(true)
                .default_size(276.0)
                .size_range(240.0..=900.0)
                .show_separator_line(false)
                .frame(
                    egui::Frame::NONE
                        .fill(to_color32(self.palette.background))
                        .inner_margin(Margin {
                            left: 8,
                            right: 8,
                            top: 6,
                            bottom: 10,
                        }),
                )
                .show(ui, |ui| {
                    egui::Frame::new()
                        .fill(to_color32(self.palette.panel))
                        .corner_radius(CornerRadius::same(10))
                        .stroke(Stroke::new(1.0, to_color32(self.palette.wall)))
                        .shadow(egui::Shadow {
                            offset: [0, 3],
                            blur: 20,
                            spread: 0,
                            color: egui::Color32::from_black_alpha(70),
                        })
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            if !self.catalog_pager_header(ui) { return; }
                            let prev_idx = self.primary_photo_idx;
                            let act = show_square_cell_library_grid(
                                ui,
                                &self.palette,
                                &self.catalog,
                                &self.records,
                                &self.thumbnail_handles,
                                &vis,
                                &mut self.primary_photo_idx,
                                &mut self.multi_selected,
                                &mut self.browser_cell_size,
                                &mut self.browser_search,
                                true, self.page_state.is_some(),
                            );
                            if self.primary_photo_idx != prev_idx {
                                self.frame_dirty = true;
                            }
                            if act.is_some() {
                                pending_lib_action = act;
                            }
                        });
                });
        }

        // `22 px` `BottomInfoStrip` beneath center canvas/grid
        let mut toggle_zoom_100 = false;
        egui::Panel::bottom("bottom_info_strip")
            .exact_size(22.0)
            .frame(egui::Frame::NONE.fill(to_color32(self.palette.panel)))
            .show_separator_line(false)
            .show(ui, |ui| {
                let p_idx = self.primary_photo_idx.min(self.records.len().saturating_sub(1));
                let info = self.selected_photo_readout();
                let ed = self.active_edit();
                let f_short = self
                    .catalog
                    .get(&ed.film_stock)
                    .map(|s| s.short_name.clone())
                    .unwrap_or_else(|| ed.film_stock.clone());
                let p_short = if ed.digital_intermediate {
                    Some(crate::views::tr_quad(
                        &self.i18n,
                        "Cineon DI",
                        "DI",
                        "电影中间片",
                        "電影中間片",
                        "DI",
                    ))
                } else if ed.scan_film {
                    None
                } else {
                    self.catalog
                        .get(&ed.print_stock)
                        .map(|s| s.short_name.clone())
                };
                let in_canvas = !self.full_grid && self.mode != StudioMode::Library;
                let zoom_percent = if in_canvas && info.size.is_some() {
                    Some(self.canvas_vp.display_zoom_pct)
                } else {
                    None
                };
                let is_fit_zoom = (self.canvas_vp.zoom - 1.0).abs() <= 0.015;
                let cursor_rgb = if in_canvas {
                    self.canvas_vp
                        .hovered_uv
                        .and_then(|uv| self.sample_active_cursor_rgb(uv))
                } else {
                    None
                };
                let gpu_busy = self.async_gpu_worker.is_busy();
                let zero_copy_gpu = self.canvas_textures.is_zero_copy_gpu();

                if let Some(rec) = self.records.get(p_idx) {
                    let fname = rec.file_name.clone();
                    let (old_rating, old_label) = (rec.rating, rec.color_label);
                    let (mut rating, mut label) = (old_rating, old_label);
                    let info_out = show_bottom_info_strip(
                        ui,
                        &self.palette,
                        &self.i18n,
                        BottomInfoProps {
                            exif_text: &info.strip,
                            developed: ed.applies_film(),
                            film_short: &f_short,
                            paper_short: p_short.as_deref(),
                            file_name: &fname,
                            rating: &mut rating,
                            color_label: &mut label,
                            batch_progress: None,
                            zoom_percent,
                            is_fit_zoom,
                            cursor_rgb,
                            gpu_busy,
                            zero_copy_gpu,
                        },
                    );
                    toggle_zoom_100 = info_out.toggle_zoom_100;
                    if rating != old_rating { self.update_metadata(Some(rating), None); }
                    if label != old_label { self.update_metadata(None, Some(label)); }
                }
            });
        if toggle_zoom_100 {
            if (self.canvas_vp.zoom - 1.0).abs() <= 0.02 {
                self.canvas_vp.zoom = self.canvas_vp.fit_to_100_zoom;
            } else {
                self.canvas_vp.zoom = 1.0;
                self.canvas_vp.pan_px = egui::Vec2::ZERO;
            }
        }

        // `CentralPanel` (ALWAYS added last in `egui 0.38`!)
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(to_color32(self.palette.background)))
            .show(ui, |ui| {
                if self.full_grid || self.mode == StudioMode::Library {
                    self.canvas_vp.hovered_uv = None;
                    egui::Frame::NONE
                        .inner_margin(Margin::same(12))
                        .show(ui, |ui| {
                            let vis = self.visible_record_indices();
                            if !self.catalog_pager_header(ui) { return; }
                            let prev_idx = self.primary_photo_idx;
                            let act = show_square_cell_library_grid(
                                ui,
                                &self.palette,
                                &self.catalog,
                                &self.records,
                                &self.thumbnail_handles,
                                &vis,
                                &mut self.primary_photo_idx,
                                &mut self.multi_selected,
                                &mut self.browser_cell_size,
                                &mut self.browser_search,
                                false, self.page_state.is_some(),
                            );
                            if self.primary_photo_idx != prev_idx {
                                self.frame_dirty = true;
                            }
                            if act.is_some() {
                                pending_lib_action = act;
                            }
                        });
                } else {
                    let id = self.active_image_id();
                    let canvas_native = self.selected_photo_readout().size.unwrap_or([0, 0]);
                    let mut ed = self.active_edit();
                    let show_orig = self.compare_full_original || self.space_peek_original;
                    let wb_eyedropper_active =
                        self.develop_ui.wb_eyedropper_active || self.edit_ui.wb_eyedropper_active;
                    let outcome = show_zero_copy_gpu_canvas(
                        ui,
                        &self.palette,
                        &self.i18n,
                        CanvasProps {
                            viewport: &mut self.canvas_vp,
                            textures: &self.canvas_textures,
                            edit: &mut ed,
                            native_size: canvas_native,
                            crop_active: self.crop_active,
                            crop_ui: &mut self.crop_ui,
                            compare_split: self.compare_split,
                            show_full_original: show_orig,
                            wb_eyedropper_active,
                            mask_overlay: self.mask_overlay,
                            selected_layer: self.selected_layer,
                            active_tool: self.active_tool,
                            tool_cfg: &self.tool_cfg,
                        },
                    );
                    if outcome.edit_changed {
                        self.commit_or_defer_edit(&ctx, id, ed, "Canvas Edit", "Develop");
                    }
                    if let Some(uv) = outcome.picked_wb_uv {
                        self.apply_picked_white_balance(uv);
                    }
                    if !outcome.dropped_paths.is_empty() {
                        self.import_ui.staged_files.clear();
                        for p in outcome.dropped_paths {
                            self.import_ui.staged_files.push((p, true));
                        }
                        self.import_staged_into_studio();
                        self.primary_photo_idx = self.records.len().saturating_sub(1);
                        self.mode = StudioMode::Develop;
                        self.frame_dirty = true;
                    }
                }
            });

        if let Some(act) = pending_lib_action {
            match act {
                LibraryAction::OpenImport => self.active_cover = ActiveCover::Import,
                LibraryAction::OpenMigrationCover => self.active_cover = ActiveCover::Migration,
                LibraryAction::OpenInDevelop(idx) => {
                    self.primary_photo_idx = idx.min(self.records.len().saturating_sub(1));
                    self.mode = StudioMode::Develop;
                    self.full_grid = false;
                    self.frame_dirty = true;
                }
                LibraryAction::NewVariant(idx) => self.create_variant(idx, false),
                LibraryAction::CloneVariant(idx) => self.create_variant(idx, true),
                LibraryAction::PutOnLightTable => {
                    self.light_table_ui.ensure_populated(&self.records);
                    self.active_cover = ActiveCover::LightTable;
                }
                LibraryAction::BatchDevelopDefaults => {
                    self.flush_pending_history_commit();
                    let targets: Vec<usize> = if self.multi_selected.is_empty() {
                        vec![self.primary_photo_idx]
                    } else {
                        self.multi_selected.iter().copied().collect()
                    };
                    let base_def = self.default_frame_edit_from_settings();
                    for idx in targets {
                        if let Some(rec) = self.records.get_mut(idx) {
                            let rec_id = rec.id.clone();
                            let fe = base_def.clone();
                            rec.film_stock = fe.film_stock.clone();
                            rec.paper_stock = if fe.applies_film() && !fe.scan_film {
                                Some(fe.print_stock.clone())
                            } else {
                                None
                            };
                            self.dirty_thumbnails.insert(rec_id.clone());
                            self.edits_by_id.insert(rec_id.clone(), fe);
                            self.commit_history_step_for_id(
                                &rec_id,
                                "Batch Develop Defaults",
                                "Library",
                            );
                        }
                    }
                    self.frame_dirty = true;
                }
                LibraryAction::OpenSourcePath(p) => {
                    if let Some(stor) = &self.concrete_storage {
                        if stor.open_source_path(&p).is_ok() {
                            self.sync_from_storage_if_populated();
                        }
                    }
                }
                LibraryAction::CreateCatalogPath(p) => {
                    if let Some(stor) = &self.concrete_storage {
                        let parent = p.parent().unwrap_or_else(|| Path::new("."));
                        let name = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("SpektraLab-WinRust Studio");
                        if stor.create_catalog(name, parent).is_ok() {
                            self.sync_from_storage_if_populated();
                        }
                    }
                }
                LibraryAction::CreateSessionPath(p) => {
                    if let Some(stor) = &self.concrete_storage {
                        let parent = p.parent().unwrap_or_else(|| Path::new("."));
                        let name = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("Shoot Session");
                        if stor.create_session(name, parent).is_ok() {
                            self.sync_from_storage_if_populated();
                        }
                    }
                }
            }
        }
    }

    fn show_darkroom_left_column(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let p_idx = self.primary_photo_idx;
        let info = self.selected_photo_readout();
        let [native_w, native_h] = info.size.unwrap_or([0, 0]);
        let is_raw = info.raw;

        let id = self.active_image_id();
        let mut edit = self.active_edit();
        let mut edit_mutated = false;

        // Sync live active-frame context into `MaskToolSettings` for AI masks, Auto-Repair & Watermarks
        self.tool_cfg.active_source_srgb8 = self.thumbnail_rgba_cache.get(&id).cloned();
        if self.cached_scene_w > 0 && self.cached_scene_h > 0 && !self.cached_linear_rgb.is_empty()
        {
            self.tool_cfg.active_linear_rgb = Some((
                self.cached_scene_w,
                self.cached_scene_h,
                Arc::clone(&self.cached_linear_rgb),
            ));
        }
        self.tool_cfg.available_partner_files = self
            .records
            .iter()
            .filter(|r| r.id != id)
            .map(|r| r.file_name.clone())
            .collect();
        self.tool_cfg.watermark_shelf = self.settings_ui.watermark_shelf.clone();
        self.tool_cfg.rubylith_active = self.mask_overlay == MaskOverlayMode::Rubylith;
        self.tool_cfg.toggle_rubylith_requested = false;
        let prev_double_solo = self.tool_cfg.double_solo;

        let (hist_256, hdr_64, hdr_share, latitude) = match &self.evaluated {
            Some(ev) => (
                ev.histogram_256x4.clone(),
                ev.hdr_bins_64.clone(),
                ev.hdr_share,
                ev.latitude.clone(),
            ),
            None => (
                vec![0u32; 1024],
                vec![0u32; 64],
                0.0,
                Default::default(),
            ),
        };

        // Pinned Card 1: `HistogramPanel`
        show_histogram_panel(
            ui,
            &self.palette,
            &self.i18n,
            HistogramProps {
                open: &mut self.histogram_open,
                histogram_256x4: &hist_256,
                hdr_bins_64: &hdr_64,
                hdr_enabled: edit.hdr.enable_hdr,
                hdr_peak_stops: edit.hdr.peak_stops,
                iso: info.iso,
                shutter: &info.shutter,
                aperture: &info.aperture,
            },
        );
        ui.add_space(6.0);

        // Pinned Card 2: `LayersPanel`
        edit_mutated |= show_layers_panel(
            ui,
            &self.palette,
            &self.i18n,
            &mut self.layers_open,
            self.mode == StudioMode::Edit,
            &mut edit,
            &mut self.selected_layer,
            &mut self.active_tool,
            &mut self.tool_cfg,
            self.detector.as_ref(),
        );
        ui.add_space(8.0);

        // Scrolling Surface Below Pinned Cards
        egui::ScrollArea::vertical()
            .id_salt("darkroom_inspector_scroll")
            .show(ui, |ui| {
                if self.crop_active {
                    let (c_chg, c_act) = show_inline_crop_inspector(
                        ui,
                        &self.palette,
                        &self.i18n,
                        &mut edit,
                        &mut self.crop_ui,
                        native_w,
                        native_h,
                        is_raw,
                    );
                    edit_mutated |= c_chg;
                    match c_act {
                        CropAction::CommitDone | CropAction::Cancel => {
                            self.crop_active = false;
                        }
                        CropAction::None => {}
                    }
                } else if matches!(
                    self.selected_layer,
                    SelectedLayerRow::Mask(_)
                        | SelectedLayerRow::Repair(_)
                        | SelectedLayerRow::Watermark(_)
                ) {
                    edit_mutated |= show_dedicated_layer_page(
                        ui,
                        &self.palette,
                        &self.i18n,
                        &mut edit,
                        &mut self.selected_layer,
                        &mut self.active_tool,
                        &mut self.tool_cfg,
                    );
                } else if self.mode == StudioMode::Develop {
                    edit_mutated |= show_develop_inspector(
                        ui,
                        &self.palette,
                        &self.i18n,
                        &self.catalog,
                        &self.overscan_catalog,
                        &mut edit,
                        &mut self.develop_ui,
                        is_raw,
                        &latitude,
                    );
                    if self.develop_ui.open_gate_crop_requested {
                        self.develop_ui.open_gate_crop_requested = false;
                        self.crop_active = true;
                        self.crop_ui.stage = crate::views::crop::CropTargetStage::BeforeFilm;
                    }
                } else {
                    edit_mutated |= show_edit_inspector(
                        ui,
                        &self.palette,
                        &self.i18n,
                        &mut edit,
                        &mut self.edit_ui,
                        &hist_256,
                        hdr_share,
                    );
                }
            });

        if self.tool_cfg.toggle_rubylith_requested {
            self.tool_cfg.toggle_rubylith_requested = false;
            self.apply_shortcut_actions(&ctx, &[StudioShortcutAction::ToggleMaskOverlay]);
        }
        if self.tool_cfg.double_solo != prev_double_solo {
            self.frame_dirty = true;
        }

        if edit_mutated {
            if let Some(rec) = self.records.get_mut(p_idx) {
                rec.film_stock = edit.film_stock.clone();
                rec.paper_stock = if edit.scan_film {
                    None
                } else {
                    Some(edit.print_stock.clone())
                };
            }
            let (label, origin) = if self.mode == StudioMode::Edit {
                ("Layer 2 Adjustment", "Edit")
            } else {
                ("Darkroom Adjustment", "Develop")
            };
            self.commit_or_defer_edit(&ctx, id, edit, label, origin);
        }
    }

    /// Resets the currently active studio surface (`Edit` vs `Develop`) while strictly preserving
    /// `crop`, `print_crop`, `masks`, `repairs`, and `watermarks` (shared by `Ctrl+R` & `More -> Reset`).
    pub fn reset_active_surface(&mut self) {
        self.flush_pending_history_commit();
        let id = self.active_image_id();
        let is_edit = self.mode == StudioMode::Edit;
        let defaults = self.default_frame_edit_from_settings();
        if let Some(ed) = self.edits_by_id.get_mut(&id) {
            if is_edit {
                ed.adjustments = Default::default();
                ed.negative_lens = Default::default();
            } else {
                let keep_adj = ed.adjustments.clone();
                let keep_crop = ed.crop.clone();
                let keep_pcrop = ed.print_crop.clone();
                let keep_masks = ed.masks.clone();
                let keep_rep = ed.repairs.clone();
                let keep_wm = ed.watermarks.clone();
                *ed = FrameEdit {
                    adjustments: keep_adj,
                    crop: keep_crop,
                    print_crop: keep_pcrop,
                    masks: keep_masks,
                    repairs: keep_rep,
                    watermarks: keep_wm,
                    ..defaults
                };
            }
        }
        self.record_history_step(
            "Reset Surface",
            if is_edit { "Edit" } else { "Develop" },
        );
    }

    pub fn handle_toolbar_events(&mut self, events: Vec<ToolbarEvent>) {
        self.handle_toolbar_events_with_ctx(None, events);
    }

    fn handle_toolbar_events_with_ctx(
        &mut self,
        ctx: Option<&egui::Context>,
        events: Vec<ToolbarEvent>,
    ) {
        for ev in events {
            if self.page_state.as_ref().is_some_and(|p|p.large_source) && matches!(ev,ToolbarEvent::MakeHalfFramePair|ToolbarEvent::MakeDoubleExposure) {
                self.operation_error=Some("Composite creation is not available in the paged browser.".into()); continue;
            }
            if (!self.catalog_grid_ready() || (self.page_state.is_some() && self.records.is_empty())) && !matches!(ev,ToolbarEvent::OpenImport|ToolbarEvent::ToggleSidebar|ToolbarEvent::ToggleRightBrowser|ToolbarEvent::ToggleFullscreen|ToolbarEvent::OpenSettings) { continue; }
            match ev {
                ToolbarEvent::ToggleSidebar => self.left_sidebar_open = !self.left_sidebar_open,
                ToolbarEvent::OpenImport => self.active_cover = ActiveCover::Import,
                ToolbarEvent::ToggleFullGrid => self.full_grid = !self.full_grid,
                ToolbarEvent::OpenLightTable => {
                    self.light_table_ui.ensure_populated(&self.records);
                    self.active_cover = ActiveCover::LightTable;
                }
                ToolbarEvent::ToggleCrop => {
                    self.crop_active = !self.crop_active;
                    if self.crop_active {
                        self.crop_ui.stage =
                            if self.settings_ui.crop_remaps_frame && self.mode != StudioMode::Edit {
                                crate::views::crop::CropTargetStage::BeforeFilm
                            } else {
                                crate::views::crop::CropTargetStage::FinishedPicture
                            };
                    }
                }
                ToolbarEvent::MakeHalfFramePair => {
                    let id = self.active_image_id();
                    let partner_default = self
                        .records
                        .iter()
                        .find(|r| r.id != id)
                        .map(|r| r.file_name.clone());
                    if let Some(ed) = self.edits_by_id.get_mut(&id) {
                        ed.double_exposure = None;
                        ed.half_frame = Some(HalfFramePair {
                            active: true,
                            partner_image_id: partner_default,
                            divider_mm: 2.0,
                            swap_sides: false,
                        });
                    }
                    self.mode = StudioMode::Develop;
                    self.record_history_step("Make Half-Frame Pair", "Combine");
                }
                ToolbarEvent::MakeDoubleExposure => {
                    let id = self.active_image_id();
                    let partner_default = self
                        .records
                        .iter()
                        .find(|r| r.id != id)
                        .map(|r| r.file_name.clone());
                    if let Some(ed) = self.edits_by_id.get_mut(&id) {
                        ed.half_frame = None;
                        ed.double_exposure = Some(DoubleExposure {
                            active: true,
                            second_image_id: partner_default,
                            second_ev: 0.0,
                            quarter_turns: 0,
                            flip_h: false,
                            flip_v: false,
                        });
                    }
                    self.mode = StudioMode::Develop;
                    self.record_history_step("Make Double Exposure", "Combine");
                }
                ToolbarEvent::Undo => {
                    self.undo();
                }
                ToolbarEvent::Redo => {
                    self.redo();
                }
                ToolbarEvent::ResetSurface => {
                    self.reset_active_surface();
                }
                ToolbarEvent::OpenCopySettingsSheet => {
                    self.active_cover = ActiveCover::PresetsAndLuts;
                }
                ToolbarEvent::OpenHistorySheet => self.active_cover = ActiveCover::History,
                ToolbarEvent::PasteSettings => self.paste_to_selection(),
                ToolbarEvent::ToggleCompareSplit => {
                    self.compare_split = !self.compare_split;
                    if self.compare_split {
                        self.compare_full_original = false;
                    }
                }
                ToolbarEvent::ToggleCompareFullOriginal => {
                    self.compare_full_original = !self.compare_full_original;
                    if self.compare_full_original {
                        self.compare_split = false;
                    }
                }
                ToolbarEvent::OpenExport => self.active_cover = ActiveCover::Export,
                ToolbarEvent::OpenSettings => self.active_cover = ActiveCover::Settings,
                ToolbarEvent::ToggleFullscreen => {
                    if let Some(c) = ctx {
                        let is_fs = c.input(|i| i.viewport().fullscreen.unwrap_or(false));
                        c.send_viewport_cmd(egui::ViewportCommand::Fullscreen(!is_fs));
                    }
                }
                ToolbarEvent::ToggleRightBrowser => {
                    self.right_browser_open = !self.right_browser_open;
                }
            }
        }
    }

    fn active_photo_dimensions_and_stem(&self) -> (u32, u32, String) {
        let [w,h] = self.selected_photo_readout().size.unwrap_or([0,0]);
        let stem = self.records.get(self.primary_photo_idx)
            .and_then(|r| Path::new(&r.file_name).file_stem()).and_then(|s| s.to_str())
            .unwrap_or_default().to_owned();
        (w, h, stem)
    }
}

impl eframe::App for SpektraLabShell {
    fn on_exit(&mut self) {
        self.flush_pending_history_commit();
        self.save_settings_if_changed();
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        self.render_studio_ui(ui, frame.wgpu_render_state());
    }
}
