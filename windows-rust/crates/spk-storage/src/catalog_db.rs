//! SQLite `.spkcatalog`, `.spksession`, Linked Folders, Virtual Variants, EXIF indexing,
//! and leave-one-out `MacFacets` engine (`CatalogDatabase` & `CatalogRegistry`).
//!
//! Uses bundled `rusqlite` in WAL mode (`PRAGMA journal_mode = WAL`, `PRAGMA synchronous = NORMAL`,
//! `PRAGMA foreign_keys = ON`, `PRAGMA user_version = 3`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::io::BufReader;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use exif::{In, Tag};
use parking_lot::Mutex;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use spk_contracts::model::{
    CollectionKind, CollectionNode, ColourLabel, FacetFilter, FrameEdit, ImageRecord, SourceKind,
    SourceSummary,
};
use spk_contracts::SpkError;

pub const CATALOG_SCHEMA_VERSION: i32 = 3;

/// Supported RAW extensions (`ImportService.swift` 24 RAW + `erf`).
pub const RAW_EXTENSIONS: &[&str] = &[
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "rw2", "orf", "om1", "pef",
    "iiq", "3fr", "fff", "erw", "erf", "srw", "mrw", "dcr", "kdc", "rwl", "mos", "x3f",
];

/// Supported raster extensions (`ImportService.swift` 12 raster).
pub const RASTER_EXTENSIONS: &[&str] = &[
    "jpg", "jpeg", "jpe", "png", "tif", "tiff", "heic", "heif", "hif", "avif", "webp", "bmp",
    "gif",
];

/// Fixed system collection IDs inside every `.spkcatalog` / `.spksession`.
pub const COL_ALL_IMAGES: &str = "fixed:all_images";
pub const COL_RECENT_IMPORTS: &str = "fixed:recent_imports";
pub const COL_RECENT_CAPTURES: &str = "fixed:recent_captures";
pub const COL_TRASH: &str = "fixed:trash";
pub const COL_SESSION_CAPTURE: &str = "session:capture";
pub const COL_SESSION_SELECTS: &str = "session:selects";
pub const COL_SESSION_OUTPUT: &str = "session:output";

#[derive(Debug, thiserror::Error)]
pub enum CatalogError {
    #[error("Catalog uses newer schema {found} (this build supports up to {known})")]
    NewerSchema { found: i32, known: i32 },
    #[error("Capture One's library is read-only and is never modified.")]
    ReadOnly,
    #[error("This is the picture's only variant. Use Move to Trash to remove the picture.")]
    LastVariant,
    #[error("Not found: {0}")]
    NotFound(String),
    #[error("Conflict: edit revision mismatch (expected {expected}, current {current})")]
    Conflict { expected: i64, current: i64 },
    #[error("Invalid argument: {0}")]
    InvalidParam(String),
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

impl From<CatalogError> for SpkError {
    fn from(err: CatalogError) -> Self {
        match err {
            CatalogError::InvalidParam(m) => SpkError::InvalidParam(m),
            other => SpkError::Storage(other.to_string()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageFileKind {
    Raw,
    #[default]
    Raster,
    Pair,
    Other,
}

impl ImageFileKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Raster => "raster",
            Self::Pair => "pair",
            Self::Other => "other",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "raw" => Self::Raw,
            "raster" => Self::Raster,
            "pair" => Self::Pair,
            _ => Self::Other,
        }
    }

    pub fn classify_path(path: &Path) -> Option<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())?;
        if ext == "spektrapair" {
            return Some(Self::Pair);
        }
        if RAW_EXTENSIONS.contains(&ext.as_str()) {
            return Some(Self::Raw);
        }
        if RASTER_EXTENSIONS.contains(&ext.as_str()) {
            return Some(Self::Raster);
        }
        None
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImportMode {
    #[default]
    Reference,
    Copy,
}

impl ImportMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Copy => "copy",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionFolderRole {
    Capture,
    Selects,
    Output,
    Trash,
}

impl SessionFolderRole {
    pub const fn folder_name(self) -> &'static str {
        match self {
            Self::Capture => "Capture",
            Self::Selects => "Selects",
            Self::Output => "Output",
            Self::Trash => "Trash",
        }
    }

    pub const fn collection_id(self) -> &'static str {
        match self {
            Self::Capture => COL_SESSION_CAPTURE,
            Self::Selects => COL_SESSION_SELECTS,
            Self::Output => COL_SESSION_OUTPUT,
            Self::Trash => COL_TRASH,
        }
    }

    pub const fn kind(self) -> CollectionKind {
        match self {
            Self::Capture => CollectionKind::Capture,
            Self::Selects => CollectionKind::Selects,
            Self::Output => CollectionKind::Output,
            Self::Trash => CollectionKind::Trash,
        }
    }
}

/// Extracted EXIF & image header metadata (`kamadak-exif` + `image::image_dimensions`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtractedMetadata {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens_model: Option<String>,
    pub iso: Option<u32>,
    pub aperture_f: Option<f32>,
    pub aperture_label: Option<String>,
    pub shutter_secs: Option<f64>,
    pub shutter_label: Option<String>,
    pub focal_length_mm: Option<f32>,
    pub exposure_bias_ev: Option<f32>,
    pub capture_time_iso: Option<String>,
    pub orientation: Option<u16>,
    pub keywords: Vec<String>,
}

impl ExtractedMetadata {
    /// Formats `"35 mm · f/2.0 · 1/500 s · ISO 400"` for `BottomInfoStrip`.
    pub fn format_exposure_strip(&self) -> String {
        let mut parts = Vec::new();
        if let Some(fl) = self.focal_length_mm {
            if fl > 0.0 {
                if (fl - fl.round()).abs() < 0.05 {
                    parts.push(format!("{:.0} mm", fl));
                } else {
                    parts.push(format!("{:.1} mm", fl));
                }
            }
        }
        if let Some(ref ap) = self.aperture_label {
            parts.push(ap.clone());
        } else if let Some(f) = self.aperture_f {
            parts.push(format!("f/{f:.1}"));
        }
        if let Some(ref sh) = self.shutter_label {
            parts.push(sh.clone());
        }
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        parts.join(" · ")
    }

    /// Formats `"ISO 100 · 1/250 s · f/5.6"` in Capture One histogram footer order.
    pub fn format_histogram_footer(&self) -> String {
        let mut parts = Vec::new();
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        if let Some(ref sh) = self.shutter_label {
            parts.push(sh.clone());
        }
        if let Some(ref ap) = self.aperture_label {
            parts.push(ap.clone());
        } else if let Some(f) = self.aperture_f {
            parts.push(format!("f/{f:.1}"));
        }
        parts.join(" · ")
    }
}

/// Pure-Rust non-pixel EXIF + image dimension extractor (`kamadak-exif` + `image`).
pub fn extract_image_metadata(path: &Path) -> ExtractedMetadata {
    let mut meta = ExtractedMetadata::default();

    if let Ok(file) = File::open(path) {
        let mut buf = BufReader::new(file);
        if let Ok(exif) = exif::Reader::new().read_from_container(&mut buf) {
            let clean_ascii = |tag: Tag| -> Option<String> {
                let field = exif.get_field(tag, In::PRIMARY)?;
                let raw = field.display_value().to_string();
                let trimmed = raw
                    .trim()
                    .trim_matches('"')
                    .trim_matches('\0')
                    .trim()
                    .to_owned();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed)
                }
            };

            meta.camera_make = clean_ascii(Tag::Make);
            meta.camera_model = clean_ascii(Tag::Model);
            meta.lens_model = clean_ascii(Tag::LensModel);

            if let Some(f) = exif
                .get_field(Tag::PhotographicSensitivity, In::PRIMARY)
                .or_else(|| exif.get_field(Tag::StandardOutputSensitivity, In::PRIMARY))
            {
                if let Some(v) = f.value.get_uint(0) {
                    if v > 0 {
                        meta.iso = Some(v);
                    }
                }
            }

            if let Some(f) = exif.get_field(Tag::FNumber, In::PRIMARY) {
                if let exif::Value::Rational(ref r) = f.value {
                    if let Some(rat) = r.first() {
                        if rat.denom != 0 {
                            let val = (rat.num as f32) / (rat.denom as f32);
                            if val > 0.0 && val.is_finite() {
                                meta.aperture_f = Some(val);
                                meta.aperture_label = Some(format_aperture(val));
                            }
                        }
                    }
                }
            }

            if let Some(f) = exif.get_field(Tag::ExposureTime, In::PRIMARY) {
                if let exif::Value::Rational(ref r) = f.value {
                    if let Some(rat) = r.first() {
                        if rat.denom != 0 && rat.num > 0 {
                            let secs = (rat.num as f64) / (rat.denom as f64);
                            meta.shutter_secs = Some(secs);
                            if secs < 1.0 && rat.num == 1 {
                                meta.shutter_label = Some(format!("1/{} s", rat.denom));
                            } else if secs < 1.0 {
                                let denom = (1.0 / secs).round() as u64;
                                meta.shutter_label = Some(format!("1/{denom} s"));
                            } else {
                                meta.shutter_label = Some(format!("{secs:.1} s"));
                            }
                        }
                    }
                }
            }

            if let Some(f) = exif.get_field(Tag::FocalLength, In::PRIMARY) {
                if let exif::Value::Rational(ref r) = f.value {
                    if let Some(rat) = r.first() {
                        if rat.denom != 0 {
                            let fl = (rat.num as f32) / (rat.denom as f32);
                            if fl > 0.0 && fl.is_finite() {
                                meta.focal_length_mm = Some(fl);
                            }
                        }
                    }
                }
            }

            if let Some(f) = exif.get_field(Tag::ExposureBiasValue, In::PRIMARY) {
                if let exif::Value::SRational(ref r) = f.value {
                    if let Some(rat) = r.first() {
                        if rat.denom != 0 {
                            meta.exposure_bias_ev = Some((rat.num as f32) / (rat.denom as f32));
                        }
                    }
                }
            }

            if let Some(f) = exif.get_field(Tag::Orientation, In::PRIMARY) {
                if let Some(o) = f.value.get_uint(0) {
                    if (1..=8).contains(&o) {
                        meta.orientation = Some(o as u16);
                    }
                }
            }

            for dt_tag in [Tag::DateTimeOriginal, Tag::DateTimeDigitized, Tag::DateTime] {
                if let Some(dt_str) = clean_ascii(dt_tag) {
                    if let Some(iso) = normalize_exif_datetime(&dt_str) {
                        meta.capture_time_iso = Some(iso);
                        break;
                    }
                }
            }

            let w = exif
                .get_field(Tag::PixelXDimension, In::PRIMARY)
                .or_else(|| exif.get_field(Tag::ImageWidth, In::PRIMARY))
                .and_then(|f| f.value.get_uint(0));
            let h = exif
                .get_field(Tag::PixelYDimension, In::PRIMARY)
                .or_else(|| exif.get_field(Tag::ImageLength, In::PRIMARY))
                .and_then(|f| f.value.get_uint(0));
            if let (Some(w), Some(h)) = (w, h) {
                if w > 0 && h > 0 {
                    meta.width = Some(w);
                    meta.height = Some(h);
                }
            }
        }
    }

    if meta.width.is_none() || meta.height.is_none() {
        if let Ok((w, h)) = image::image_dimensions(path) {
            if w > 0 && h > 0 {
                meta.width = Some(w);
                meta.height = Some(h);
            }
        }
    }

    meta
}

pub fn format_aperture(f: f32) -> String {
    let rounded1 = (f * 10.0).round() / 10.0;
    if (rounded1 - rounded1.round()).abs() < 1e-4 {
        format!("f/{:.0}", rounded1)
    } else {
        format!("f/{rounded1:.1}")
    }
}

/// Converts EXIF `"2024:10:19 17:45:03"` or `"2024-10-19 17:45:03"` into ISO wall-clock `"2024-10-19T17:45:03"`.
pub fn normalize_exif_datetime(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.len() < 10 {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes.len() >= 19
        && bytes[0..4].iter().all(u8::is_ascii_digit)
        && (bytes[4] == b':' || bytes[4] == b'-')
        && bytes[5..7].iter().all(u8::is_ascii_digit)
        && (bytes[7] == b':' || bytes[7] == b'-')
        && bytes[8..10].iter().all(u8::is_ascii_digit)
    {
        let date_part = format!("{}-{}-{}", &s[0..4], &s[5..7], &s[8..10]);
        let time_sep = bytes[10];
        if (time_sep == b' ' || time_sep == b'T')
            && bytes[11..13].iter().all(u8::is_ascii_digit)
            && bytes[13] == b':'
            && bytes[14..16].iter().all(u8::is_ascii_digit)
            && bytes[16] == b':'
            && bytes[17..19].iter().all(u8::is_ascii_digit)
        {
            return Some(format!("{date_part}T{}", &s[11..19]));
        }
        return Some(date_part);
    }
    None
}

/// Sort fields supported by [`ExtendedImageQuery`] (`WindowToolbar` & `MacImageQuery`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageSortBy {
    #[default]
    CaptureDate,
    ImportDate,
    AddedDate,
    FileName,
    Rating,
    FileSize,
}

#[derive(Debug, thiserror::Error)]
pub enum BrowserPageError {
    #[error("Collection or filter not supported by the bounded browser query")]
    UnsupportedQuery,
    #[error("Catalog/view changed; restart paging")]
    StaleCursor,
    #[error(transparent)]
    Catalog(#[from] CatalogError),
    #[error(transparent)]
    Sqlite(#[from] rusqlite::Error),
}
/// Identity for transient browser selection/cache. Unlike the legacy record ID, it
/// does not change when a sibling variant is created, reordered or removed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct BrowserRowKey {
    pub source_id: String,
    pub image_id: String,
    pub variant_id: String,
}

#[derive(Clone, Debug)]
pub struct BrowserRow {
    pub key: BrowserRowKey,
    /// Public/agent ID deliberately keeps the historical singleton spelling.
    pub record: ImageRecord,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BrowserCounts {
    pub rows: usize,
    pub originals: usize,
}

/// A connection-local continuation, not a durable bookmark. After any catalog
/// mutation/reopen, restart from page one and reselect by BrowserRowKey.
#[derive(Clone, Debug)]
pub struct BrowserCursor {
    instance: Uuid,
    revision: (i64, i64),
    query: ExtendedImageQuery,
    collection: String,
    sort_key: rusqlite::types::Value,
    file_name: String,
    image_id: String,
    position: i64,
    variant_id: String,
    counts: Option<BrowserCounts>,
}

#[derive(Clone, Debug)]
pub struct BrowserPage {
    pub rows: Vec<BrowserRow>,
    pub next: Option<BrowserCursor>,
    /// SQLite opcodes in the page fetch alone; count/IO work is not included.
    pub fetch_vm_steps: i32,
    /// Optional exact cardinalities: first request may opt in; subsequent pages reuse them.
    pub counts: Option<BrowserCounts>,
}

#[derive(Clone,Debug,Default,PartialEq,Eq)]
pub struct BrowserFacetCounts {
    pub total:usize,
    pub min_rating_counts:[usize;6],
    pub colors:[usize;8],
    pub cameras:Vec<(String,usize)>,
    pub lenses:Vec<(String,usize)>,
    pub films:Vec<(String,usize)>,
}

pub const MAX_BROWSER_PAGE_ROWS: usize = 512;

struct BrowserFilterSql {
    predicates: Vec<String>,
    values: Vec<rusqlite::types::Value>,
}
impl BrowserFilterSql {
    fn bind(&mut self, v: impl Into<rusqlite::types::Value>) -> String {
        self.values.push(v.into());
        format!("?{}", self.values.len())
    }
    fn in_list(&mut self, column: &str, values: impl IntoIterator<Item=rusqlite::types::Value>) {
        let params: Vec<_> = values.into_iter().map(|v| self.bind(v)).collect();
        if !params.is_empty() {
            self.predicates.push(format!("{column} IN ({})", params.join(",")));
        }
    }
    fn strings(&mut self, column: &str, values: &[String]) {
        self.in_list(column, values.iter().cloned().map(Into::into));
    }
}

/// Return an explicit capability result instead of silently scanning the library
/// or ignoring a restriction that would broaden the user's selection.
pub fn browser_page_supported(collection: Option<&str>, q: &ExtendedImageQuery) -> bool {
    // Named items are resolved against the selected catalog inside its read transaction.
    // Reject empty dynamic folder selectors; never turn an unknown scope into All Images.
    !matches!(collection, Some("folder:" | "volume:"))
        && q.apertures.is_empty() && q.keywords.is_empty()
}

/// Full multi-faceted filter & sort query (`MacImageQuery` parity, superset of [`FacetFilter`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExtendedImageQuery {
    pub text: String,
    pub min_rating: u8,
    pub ratings: BTreeSet<u8>,
    pub color_labels: Vec<ColourLabel>,
    pub camera_models: Vec<String>,
    pub lens_models: Vec<String>,
    pub iso_values: Vec<u32>,
    pub apertures: Vec<String>,
    pub film_stocks: Vec<String>,
    pub paper_stocks: Vec<String>,
    pub file_kinds: Vec<ImageFileKind>,
    pub captured_from: Option<String>,
    pub captured_to: Option<String>,
    pub years: Vec<String>,
    pub months: Vec<String>,
    pub days: Vec<String>,
    pub keywords: Vec<String>,
    pub developed_only: bool,
    pub include_subfolders: bool,
    pub sort_by: ImageSortBy,
    pub descending: bool,
}

impl ExtendedImageQuery {
    pub fn from_facet_filter(f: &FacetFilter) -> Self {
        Self {
            text: f.text.clone(),
            min_rating: f.min_rating,
            color_labels: f.color_labels.clone(),
            camera_models: f.camera_models.clone(),
            lens_models: f.lens_models.clone(),
            film_stocks: f.film_stocks.clone(),
            include_subfolders: true,
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetCount {
    pub value: String,
    pub count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetU32Count {
    pub value: u32,
    pub count: usize,
}

/// Leave-one-out multi-faceted counts (`MacFacets` in `MacLibraryModels.swift:393-421`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MacFacets {
    pub total: usize,
    pub ratings: BTreeMap<u8, usize>,
    pub color_labels: BTreeMap<String, usize>,
    pub file_kinds: Vec<FacetCount>,
    pub cameras: Vec<FacetCount>,
    pub camera_makes: BTreeMap<String, String>,
    pub lenses: Vec<FacetCount>,
    pub isos: Vec<FacetU32Count>,
    pub apertures: Vec<FacetCount>,
    pub film_stocks: Vec<FacetCount>,
    pub paper_stocks: Vec<FacetCount>,
    pub years: Vec<FacetCount>,
    pub months: Vec<FacetCount>,
    pub days: Vec<FacetCount>,
    pub undated: usize,
    pub keywords: Vec<FacetCount>,
    pub developed: usize,
    pub undescribed: usize,
}

/// Detailed variant descriptor (`MacImageDetail.Variant`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VariantDetail {
    pub variant_id: String,
    pub image_id: String,
    pub position: u32,
    pub variant_index: u32,
    pub variant_count: u32,
    pub rating: u8,
    pub color_label: ColourLabel,
    pub capture_one_rating: Option<u8>,
    pub capture_one_color_label: Option<ColourLabel>,
    pub edit_revision: i64,
    pub has_edit: bool,
    pub film_stock: String,
    pub paper_stock: Option<String>,
    pub from_capture_one: bool,
}

/// Report returned by non-destructive image import (`import_paths`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportReport {
    pub asked: usize,
    pub added: usize,
    pub skipped_duplicates: usize,
    pub skipped_unsupported: usize,
    pub recent_import_collection_id: Option<String>,
    pub added_image_ids: Vec<String>,
    pub stored_paths: Vec<PathBuf>,
}

/// Report returned by Linked/Watched Folder synchronization (`sync_watched_folders`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FolderSyncReport {
    pub online_folders: usize,
    pub offline_folders: usize,
    pub added: usize,
    pub moved: usize,
    pub missing: usize,
    pub restored: usize,
}

/// Watched folder record (`MacWatchedFolder`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchedFolder {
    pub id: String,
    pub path: PathBuf,
    pub recursive: bool,
    pub online: bool,
    pub image_count: usize,
    pub synced_at_ms: Option<i64>,
}

#[derive(Clone, Debug)]
struct CandidateImageRow {
    image_uuid: String,
    file_name: String,
    path: String,
    file_kind: ImageFileKind,
    file_size: u64,
    capture_time_iso: Option<String>,
    imported_at_ms: i64,
    added_at_ms: i64,
    camera_make: Option<String>,
    camera_model: Option<String>,
    lens_model: Option<String>,
    iso: Option<u32>,
    aperture_label: Option<String>,
    trashed: bool,
    offline: bool,
    described: bool,
    variants: Vec<CandidateVariantRow>,
}

#[derive(Clone, Debug)]
struct CandidateVariantRow {
    variant_uuid: String,
    rating: u8,
    color_label: ColourLabel,
    film_stock: String,
    paper_stock: Option<String>,
    has_edit: bool,
    keywords: Vec<String>,
}

/// Normalizes a filesystem path into a canonical case-folded comparison key on Windows.
pub fn normalize_path_key(p: &Path) -> String {
    let raw = p.to_string_lossy().replace('/', "\\");
    let trimmed = raw.trim_end_matches('\\');
    trimmed.to_lowercase()
}

pub fn colour_to_index(c: ColourLabel) -> i32 {
    match c {
        ColourLabel::None => 0,
        ColourLabel::Red => 1,
        ColourLabel::Orange => 2,
        ColourLabel::Yellow => 3,
        ColourLabel::Green => 4,
        ColourLabel::Blue => 5,
        ColourLabel::Pink => 6,
        ColourLabel::Purple => 7,
    }
}

pub fn index_to_colour(idx: i32) -> ColourLabel {
    match idx {
        1 => ColourLabel::Red,
        2 => ColourLabel::Orange,
        3 => ColourLabel::Yellow,
        4 => ColourLabel::Green,
        5 => ColourLabel::Blue,
        6 => ColourLabel::Pink,
        7 => ColourLabel::Purple,
        _ => ColourLabel::None,
    }
}

pub fn name_to_colour(name: &str) -> Option<ColourLabel> {
    match name.trim().to_ascii_lowercase().as_str() {
        "none" | "" => Some(ColourLabel::None),
        "red" => Some(ColourLabel::Red),
        "orange" => Some(ColourLabel::Orange),
        "yellow" => Some(ColourLabel::Yellow),
        "green" => Some(ColourLabel::Green),
        "blue" => Some(ColourLabel::Blue),
        "pink" => Some(ColourLabel::Pink),
        "purple" => Some(ColourLabel::Purple),
        _ => None,
    }
}

pub fn colour_to_name(c: ColourLabel) -> &'static str {
    ColourLabel::NAMES[colour_to_index(c) as usize]
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// Formats Unix milliseconds into `"YYYY-MM-DD HH:MM"` UTC import label or `"YYYY/MM/DD"` date path.
pub fn format_utc_timestamp(ms: i64) -> (String, String, String) {
    let secs = (ms.max(0) / 1000) as u64;
    let days = secs / 86_400;
    let rem = secs % 86_400;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;

    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = (days as i64) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    (
        format!("{year:04}"),
        format!("{m:02}"),
        format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}"),
    )
}

pub fn format_utc_ymd_parts(ms: i64) -> (String, String, String) {
    let (_, _, full) = format_utc_timestamp(ms);
    let date = &full[0..10];
    (
        date[0..4].to_owned(),
        date[5..7].to_owned(),
        date[8..10].to_owned(),
    )
}

/// Collision-safe file destination (`foo.jpg`, `foo-2.jpg`, `foo-3.jpg`, never overwriting!).
pub fn unique_destination_path(folder: &Path, file_name: &str) -> PathBuf {
    let candidate = folder.join(file_name);
    if !candidate.exists() {
        return candidate;
    }
    let p = Path::new(file_name);
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
    for n in 2u32..100_000 {
        let numbered = if ext.is_empty() {
            format!("{stem}-{n}")
        } else {
            format!("{stem}-{n}.{ext}")
        };
        let next = folder.join(numbered);
        if !next.exists() {
            return next;
        }
    }
    folder.join(format!("{stem}-{}", Uuid::new_v4()))
}

/// Default initial `FrameEdit` for a newly imported file (`spektralab_spec.md` §2.10.1:
/// RAW imports enable `lens_correction = true`, `distortion_amount = 100`, `vignette_amount = 0`,
/// `hide_distorted_areas = true`, and `As Shot` WB).
pub fn default_edit_for_file_kind(kind: ImageFileKind) -> FrameEdit {
    let mut edit = FrameEdit::default();
    if kind == ImageFileKind::Raw {
        edit.decode.lens_correction = true;
        edit.decode.distortion_amount = 100.0;
        edit.decode.vignette_amount = 0.0;
        edit.decode.hide_distorted_areas = true;
        edit.decode.temperature_as_shot = true;
        edit.decode.tint_as_shot = true;
    }
    edit
}

/// One SQLite-backed library instance (`.spkcatalog`, `.spksession`, Linked Folder store, or Capture One mirror).
pub struct CatalogDatabase {
    paging_instance: Uuid,
    source_id: String,
    name: String,
    kind: SourceKind,
    root_path: PathBuf,
    db_path: PathBuf,
    read_only: bool,
    conn: Mutex<Connection>,
}

impl std::fmt::Debug for CatalogDatabase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CatalogDatabase")
            .field("source_id", &self.source_id)
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("root_path", &self.root_path)
            .field("db_path", &self.db_path)
            .field("read_only", &self.read_only)
            .finish()
    }
}

impl CatalogDatabase {
    /// Creates or opens a `.spkcatalog` bundle directory (`<folder>/<name>.spkcatalog`).
    pub fn create_or_open_catalog(
        catalog_dir: &Path,
        source_id_override: Option<String>,
    ) -> Result<Self, CatalogError> {
        let dir = if catalog_dir
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("spkcatalog"))
        {
            catalog_dir.to_path_buf()
        } else {
            let mut os = catalog_dir.as_os_str().to_os_string();
            os.push(".spkcatalog");
            PathBuf::from(os)
        };
        std::fs::create_dir_all(dir.join("Originals"))?;
        std::fs::create_dir_all(dir.join("Cache").join("Previews"))?;
        let db_path = dir.join("Library.spkdb");
        let name = dir
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Catalog")
            .to_owned();
        Self::open_internal(
            source_id_override,
            name,
            SourceKind::SpektraCatalog,
            dir,
            db_path,
            false,
        )
    }

    /// Creates or opens a `.spksession` studio directory (`<folder>/<name>/` with `Capture`, `Selects`, `Output`, `Trash`, and `<name>.spksession`).
    pub fn create_or_open_session(
        session_path: &Path,
        source_id_override: Option<String>,
    ) -> Result<Self, CatalogError> {
        let (session_dir, db_path, name) = if session_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("spksession"))
        {
            let dir = session_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            let stem = session_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Session")
                .to_owned();
            (dir, session_path.to_path_buf(), stem)
        } else {
            let dir = session_path.to_path_buf();
            let existing_db = std::fs::read_dir(&dir)
                .ok()
                .and_then(|rd| {
                    rd.flatten().find(|e| {
                        e.path()
                            .extension()
                            .and_then(|x| x.to_str())
                            .is_some_and(|x| x.eq_ignore_ascii_case("spksession"))
                    })
                })
                .map(|e| e.path());
            let stem = existing_db
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .or_else(|| dir.file_name().and_then(|s| s.to_str()))
                .unwrap_or("Session")
                .to_owned();
            let db = existing_db.unwrap_or_else(|| dir.join(format!("{stem}.spksession")));
            (dir, db, stem)
        };

        for sub in ["Capture", "Selects", "Output", "Trash"] {
            std::fs::create_dir_all(session_dir.join(sub))?;
        }
        std::fs::create_dir_all(session_dir.join(".SpektraLab").join("Cache").join("Previews"))?;

        let db = Self::open_internal(
            source_id_override,
            name,
            SourceKind::SpektraSession,
            session_dir,
            db_path,
            false,
        )?;
        db.ensure_session_collections()?;
        Ok(db)
    }

    /// Creates or opens an app-managed backing database for a Linked Folder or Capture One mirror.
    pub fn open_backing_store(
        source_id: String,
        name: String,
        kind: SourceKind,
        user_visible_root: PathBuf,
        backing_db_path: PathBuf,
        read_only: bool,
    ) -> Result<Self, CatalogError> {
        if let Some(parent) = backing_db_path.parent() {
            std::fs::create_dir_all(parent.join("Cache").join("Previews"))?;
        }
        Self::open_internal(
            Some(source_id),
            name,
            kind,
            user_visible_root,
            backing_db_path,
            read_only,
        )
    }

    fn open_internal(
        source_id_override: Option<String>,
        name: String,
        kind: SourceKind,
        root_path: PathBuf,
        db_path: PathBuf,
        read_only: bool,
    ) -> Result<Self, CatalogError> {
        if db_path.exists() {
            let ro = Connection::open_with_flags(
                &db_path,
                OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
            )?;
            let ver: i32 = ro.query_row("PRAGMA user_version;", [], |r| r.get(0))?;
            drop(ro);
            if ver > CATALOG_SCHEMA_VERSION {
                return Err(CatalogError::NewerSchema {
                    found: ver,
                    known: CATALOG_SCHEMA_VERSION,
                });
            }
        } else if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_WRITE
                | OpenFlags::SQLITE_OPEN_CREATE
                | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        conn.busy_timeout(std::time::Duration::from_millis(2000))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA journal_size_limit = 524288;
             PRAGMA wal_autocheckpoint = 128;",
        )?;

        conn.create_scalar_function("spk_fold", 1,
            rusqlite::functions::FunctionFlags::SQLITE_UTF8 | rusqlite::functions::FunctionFlags::SQLITE_DETERMINISTIC,
            |ctx| Ok(ctx.get::<Option<String>>(0)?.unwrap_or_default().to_lowercase()))?;
        Self::init_schema(&conn)?;

        let stored_uuid: Option<String> = conn
            .query_row(
                "SELECT value FROM library_meta WHERE key = 'source_uuid'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        let source_id = match (source_id_override, stored_uuid) {
            (Some(id), _) => {
                conn.execute(
                    "INSERT INTO library_meta (key, value) VALUES ('source_uuid', ?1)
                     ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    params![id],
                )?;
                id
            }
            (None, Some(existing)) => existing,
            (None, None) => {
                let id = Uuid::new_v4().to_string();
                conn.execute(
                    "INSERT INTO library_meta (key, value) VALUES ('source_uuid', ?1)",
                    params![id],
                )?;
                id
            }
        };
        conn.execute(
            "INSERT INTO library_meta (key, value) VALUES ('name', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![name],
        )?;

        Ok(Self {
            paging_instance: Uuid::new_v4(),
            source_id,
            name,
            kind,
            root_path,
            db_path,
            read_only,
            conn: Mutex::new(conn),
        })
    }

    fn init_schema(conn: &Connection) -> Result<(), CatalogError> {
        conn.execute_batch(
            "BEGIN IMMEDIATE;
             CREATE TABLE IF NOT EXISTS library_meta (
                key TEXT PRIMARY KEY NOT NULL,
                value TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS collections (
                id TEXT PRIMARY KEY NOT NULL,
                parent_id TEXT,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                position INTEGER NOT NULL DEFAULT 0,
                origin TEXT NOT NULL DEFAULT 'spektralab',
                editable INTEGER NOT NULL DEFAULT 1,
                folder_path TEXT,
                created_at_ms INTEGER NOT NULL DEFAULT 0
             );
             CREATE TABLE IF NOT EXISTS watched_folders (
                id TEXT PRIMARY KEY NOT NULL,
                path TEXT NOT NULL,
                norm_path TEXT NOT NULL UNIQUE,
                recursive INTEGER NOT NULL DEFAULT 1,
                skip_csv TEXT NOT NULL DEFAULT '',
                online INTEGER NOT NULL DEFAULT 1,
                synced_at_ms INTEGER
             );
             CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY NOT NULL,
                path TEXT NOT NULL,
                norm_path TEXT NOT NULL UNIQUE,
                file_name TEXT NOT NULL,
                file_kind TEXT NOT NULL,
                file_size INTEGER NOT NULL DEFAULT 0,
                width INTEGER,
                height INTEGER,
                capture_time_iso TEXT,
                imported_at_ms INTEGER NOT NULL,
                added_at_ms INTEGER NOT NULL,
                camera_make TEXT,
                camera_model TEXT,
                lens_model TEXT,
                iso INTEGER,
                aperture_f REAL,
                aperture_label TEXT,
                shutter_secs REAL,
                shutter_label TEXT,
                focal_length_mm REAL,
                orientation INTEGER,
                trashed INTEGER NOT NULL DEFAULT 0,
                removed INTEGER NOT NULL DEFAULT 0,
                offline INTEGER NOT NULL DEFAULT 0,
                described INTEGER NOT NULL DEFAULT 1,
                from_capture_one INTEGER NOT NULL DEFAULT 0,
                session_prev_role TEXT,
                c1_orientation INTEGER,
                c1_crop_json TEXT
             );
             CREATE INDEX IF NOT EXISTS idx_images_trashed ON images(trashed, removed);
             CREATE INDEX IF NOT EXISTS idx_images_capture_time ON images(capture_time_iso);
             CREATE INDEX IF NOT EXISTS idx_images_browse_capture ON images(trashed, removed, COALESCE(capture_time_iso,''), file_name, id);
             CREATE INDEX IF NOT EXISTS idx_images_name_size ON images(file_name, file_size);

             CREATE TABLE IF NOT EXISTS variants (
                id TEXT PRIMARY KEY NOT NULL,
                image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                rating INTEGER NOT NULL DEFAULT 0,
                color_tag INTEGER NOT NULL DEFAULT 0,
                local_rating_override INTEGER,
                local_color_override INTEGER,
                c1_rating INTEGER,
                c1_color_tag INTEGER,
                film_stock TEXT NOT NULL DEFAULT 'kodak_portra_400',
                paper_stock TEXT DEFAULT 'kodak_portra_endura',
                edit_json TEXT,
                edit_revision INTEGER NOT NULL DEFAULT 0,
                has_edit INTEGER NOT NULL DEFAULT 0,
                from_capture_one INTEGER NOT NULL DEFAULT 0,
                keywords_json TEXT NOT NULL DEFAULT '[]'
             );
             CREATE INDEX IF NOT EXISTS idx_variants_image_pos ON variants(image_id, position);

             CREATE TABLE IF NOT EXISTS collection_images (
                collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                image_id TEXT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
                added_at_ms INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (collection_id, image_id)
             );
             CREATE INDEX IF NOT EXISTS idx_collection_images_image ON collection_images(image_id);
             PRAGMA user_version = 3;
             COMMIT;",
        )?;

        // Seed fixed collections idempotently.
        let now = now_ms();
        for (id, name, kind, pos) in [
            (COL_ALL_IMAGES, "All Images", "all_images", 1i32),
            (COL_RECENT_IMPORTS, "Recent Imports", "recent_imports", 2),
            (COL_RECENT_CAPTURES, "Recent Captures", "recent_captures", 3),
            (COL_TRASH, "Trash", "trash", 99),
        ] {
            conn.execute(
                "INSERT OR IGNORE INTO collections (id, parent_id, name, kind, position, origin, editable, created_at_ms)
                 VALUES (?1, NULL, ?2, ?3, ?4, 'system', 0, ?5)",
                params![id, name, kind, pos, now],
            )?;
        }
        Ok(())
    }

    fn ensure_session_collections(&self) -> Result<(), CatalogError> {
        let conn = self.conn.lock();
        let now = now_ms();
        for (role, pos) in [
            (SessionFolderRole::Capture, 10i32),
            (SessionFolderRole::Selects, 11),
            (SessionFolderRole::Output, 12),
        ] {
            let folder_path = self.root_path.join(role.folder_name());
            conn.execute(
                "INSERT OR IGNORE INTO collections (id, parent_id, name, kind, position, origin, editable, folder_path, created_at_ms)
                 VALUES (?1, NULL, ?2, ?3, ?4, 'session', 0, ?5, ?6)",
                params![
                    role.collection_id(),
                    role.folder_name(),
                    match role {
                        SessionFolderRole::Capture => "capture",
                        SessionFolderRole::Selects => "selects",
                        SessionFolderRole::Output => "output",
                        SessionFolderRole::Trash => "trash",
                    },
                    pos,
                    folder_path.to_string_lossy().to_string(),
                    now,
                ],
            )?;
        }
        Ok(())
    }

    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn kind(&self) -> SourceKind {
        self.kind
    }

    pub fn root_path(&self) -> &Path {
        &self.root_path
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn accepts_imports(&self) -> bool {
        matches!(
            self.kind,
            SourceKind::SpektraCatalog | SourceKind::SpektraSession
        )
    }

    pub fn default_import_mode(&self) -> ImportMode {
        match self.kind {
            SourceKind::SpektraSession => ImportMode::Copy,
            _ => ImportMode::Reference,
        }
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<(), CatalogError> {
        let conn = self.conn.lock();
        conn.execute(
            "INSERT INTO library_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Result<Option<String>, CatalogError> {
        let conn = self.conn.lock();
        Ok(conn
            .query_row(
                "SELECT value FROM library_meta WHERE key = ?1",
                params![key],
                |r| r.get(0),
            )
            .optional()?)
    }

    pub fn summary(&self, selected: bool) -> Result<SourceSummary, CatalogError> {
        let count = self.active_image_count()?;
        let offline = !self.root_path.exists();
        Ok(SourceSummary {
            id: self.source_id.clone(),
            name: self.name.clone(),
            path: self.root_path.to_string_lossy().to_string(),
            kind: self.kind,
            image_count: count,
            offline,
            read_only: self.read_only,
            selected,
        })
    }

    pub fn active_image_count(&self) -> Result<usize, CatalogError> {
        let conn = self.conn.lock();
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM images WHERE trashed = 0 AND removed = 0",
            [],
            |r| r.get(0),
        )?;
        Ok(n.max(0) as usize)
    }

    /// Returns existing normalized paths and `(file_name, file_size)` pairs (including Trash) for duplicate filtering.
    pub fn existing_file_keys(&self) -> Result<(HashSet<String>, HashSet<(String, u64)>), CatalogError> {
        let conn = self.conn.lock();
        let mut paths = HashSet::new();
        let mut names_sizes = HashSet::new();
        let mut stmt = conn.prepare("SELECT norm_path, file_name, file_size FROM images WHERE removed = 0")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?.max(0) as u64,
            ))
        })?;
        for row in rows {
            let (np, fname, fsize) = row?;
            paths.insert(np);
            if fsize > 0 {
                names_sizes.insert((fname.to_lowercase(), fsize));
            }
        }
        Ok((paths, names_sizes))
    }

    /// Non-destructive image/folder import into a `.spkcatalog` or `.spksession`.
    pub fn import_paths(
        &self,
        paths: &[PathBuf],
        mode_override: Option<ImportMode>,
        exclude_duplicates: bool,
        import_label_override: Option<&str>,
    ) -> Result<ImportReport, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let mode = mode_override.unwrap_or_else(|| self.default_import_mode());
        let mut candidate_files = Vec::new();
        for p in paths {
            if !p.exists() {
                return Err(CatalogError::NotFound(format!(
                    "Nothing is at {}",
                    p.display()
                )));
            }
            if p.is_dir() {
                collect_supported_files(p, true, &["CaptureOne", "Trash"], &mut candidate_files)?;
            } else {
                candidate_files.push(p.clone());
            }
        }

        let mut report = ImportReport {
            asked: candidate_files.len(),
            ..ImportReport::default()
        };
        if candidate_files.is_empty() {
            return Ok(report);
        }

        let (mut known_paths, mut known_name_sizes) = self.existing_file_keys()?;
        let now = now_ms();
        let (yr, mo, import_title_default) = format_utc_timestamp(now);
        let (_, _, dy) = format_utc_ymd_parts(now);
        let import_title = import_label_override.unwrap_or(&import_title_default);

        // Prepare pre-indexed items outside the SQLite write lock.
        struct PreparedImport {
            final_path: PathBuf,
            norm_path: String,
            file_name: String,
            file_kind: ImageFileKind,
            file_size: u64,
            meta: ExtractedMetadata,
            default_edit: FrameEdit,
        }

        let mut prepared = Vec::new();
        for src in candidate_files {
            let Some(file_kind) = ImageFileKind::classify_path(&src) else {
                report.skipped_unsupported += 1;
                continue;
            };
            let file_name = src
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("image")
                .to_owned();
            let file_size = std::fs::metadata(&src).map(|m| m.len()).unwrap_or(0);
            let src_norm = normalize_path_key(&src);

            if known_paths.contains(&src_norm)
                || (exclude_duplicates
                    && file_size > 0
                    && known_name_sizes.contains(&(file_name.to_lowercase(), file_size)))
            {
                report.skipped_duplicates += 1;
                continue;
            }

            let final_path = match mode {
                ImportMode::Reference => src.clone(),
                ImportMode::Copy => {
                    let dest_dir = match self.kind {
                        SourceKind::SpektraSession => self.root_path.join("Capture"),
                        _ => self
                            .root_path
                            .join("Originals")
                            .join(&yr)
                            .join(&mo)
                            .join(&dy),
                    };
                    std::fs::create_dir_all(&dest_dir)?;
                    let dest = unique_destination_path(&dest_dir, &file_name);
                    std::fs::copy(&src, &dest)?;
                    dest
                }
            };
            let final_norm = normalize_path_key(&final_path);
            let final_name = final_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&file_name)
                .to_owned();

            known_paths.insert(src_norm);
            known_paths.insert(final_norm.clone());
            if file_size > 0 {
                known_name_sizes.insert((file_name.to_lowercase(), file_size));
            }

            let meta = extract_image_metadata(&final_path);
            let default_edit = default_edit_for_file_kind(file_kind);
            prepared.push(PreparedImport {
                final_path,
                norm_path: final_norm,
                file_name: final_name,
                file_kind,
                file_size,
                meta,
                default_edit,
            });
        }

        if prepared.is_empty() {
            return Ok(report);
        }

        let import_col_id = format!("import:{}", Uuid::new_v4());
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        tx.execute(
            "INSERT INTO collections (id, parent_id, name, kind, position, origin, editable, created_at_ms)
             VALUES (?1, ?2, ?3, 'album', ?4, 'spektralab', 1, ?5)",
            params![import_col_id, COL_RECENT_IMPORTS, import_title, -(now / 1000) as i32, now],
        )?;

        for item in prepared {
            let img_id = Uuid::new_v4().to_string();
            let var_id = Uuid::new_v4().to_string();
            let edit_json = serde_json::to_string(&item.default_edit)?;
            let paper_opt = if item.default_edit.scan_film || item.default_edit.digital_intermediate
            {
                None
            } else {
                Some(item.default_edit.print_stock.clone())
            };
            let kw_json = serde_json::to_string(&item.meta.keywords)?;

            tx.execute(
                "INSERT INTO images (
                    id, path, norm_path, file_name, file_kind, file_size,
                    width, height, capture_time_iso, imported_at_ms, added_at_ms,
                    camera_make, camera_model, lens_model, iso, aperture_f, aperture_label,
                    shutter_secs, shutter_label, focal_length_mm, orientation,
                    trashed, removed, offline, described, from_capture_one
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11,
                    ?12, ?13, ?14, ?15, ?16, ?17,
                    ?18, ?19, ?20, ?21,
                    0, 0, 0, 1, 0
                 )",
                params![
                    img_id,
                    item.final_path.to_string_lossy().to_string(),
                    item.norm_path,
                    item.file_name,
                    item.file_kind.as_str(),
                    item.file_size as i64,
                    item.meta.width,
                    item.meta.height,
                    item.meta.capture_time_iso,
                    now,
                    now,
                    item.meta.camera_make,
                    item.meta.camera_model,
                    item.meta.lens_model,
                    item.meta.iso,
                    item.meta.aperture_f,
                    item.meta.aperture_label,
                    item.meta.shutter_secs,
                    item.meta.shutter_label,
                    item.meta.focal_length_mm,
                    item.meta.orientation.map(i32::from),
                ],
            )?;

            tx.execute(
                "INSERT INTO variants (
                    id, image_id, position, rating, color_tag,
                    film_stock, paper_stock, edit_json, edit_revision, has_edit,
                    from_capture_one, keywords_json
                 ) VALUES (?1, ?2, 1, 0, 0, ?3, ?4, ?5, 0, 0, 0, ?6)",
                params![
                    var_id,
                    img_id,
                    item.default_edit.film_stock,
                    paper_opt,
                    edit_json,
                    kw_json,
                ],
            )?;

            tx.execute(
                "INSERT OR IGNORE INTO collection_images (collection_id, image_id, added_at_ms)
                 VALUES (?1, ?2, ?3)",
                params![import_col_id, img_id, now],
            )?;

            report.added += 1;
            report.added_image_ids.push(img_id);
            report.stored_paths.push(item.final_path);
        }

        tx.commit()?;
        report.recent_import_collection_id = Some(import_col_id);
        Ok(report)
    }

    /// Registers a folder on disk to keep synchronized by reference (`addFolder`).
    pub fn add_watched_folder(
        &self,
        folder: &Path,
        recursive: bool,
        skip_names: &[&str],
    ) -> Result<WatchedFolder, CatalogError> {
        if self.kind.is_read_only_capture_one() && self.kind == SourceKind::CaptureOneCatalog {
            return Err(CatalogError::ReadOnly);
        }
        let norm = normalize_path_key(folder);
        let skip_csv = skip_names.join(",");
        let id = {
            let conn = self.conn.lock();
            if let Some(existing_id) = conn
                .query_row(
                    "SELECT id FROM watched_folders WHERE norm_path = ?1",
                    params![norm],
                    |r| r.get::<_, String>(0),
                )
                .optional()?
            {
                existing_id
            } else {
                let id = Uuid::new_v4().to_string();
                conn.execute(
                    "INSERT INTO watched_folders (id, path, norm_path, recursive, skip_csv, online)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        id,
                        folder.to_string_lossy().to_string(),
                        norm,
                        i32::from(recursive),
                        skip_csv,
                        i32::from(folder.is_dir()),
                    ],
                )?;
                id
            }
        };
        let _ = self.sync_watched_folders()?;
        let list = self.list_watched_folders()?;
        list.into_iter()
            .find(|w| w.id == id)
            .ok_or_else(|| CatalogError::NotFound(id))
    }

    pub fn remove_watched_folder(&self, folder_id: &str) -> Result<(), CatalogError> {
        let conn = self.conn.lock();
        conn.execute("DELETE FROM watched_folders WHERE id = ?1", params![folder_id])?;
        Ok(())
    }

    pub fn list_watched_folders(&self) -> Result<Vec<WatchedFolder>, CatalogError> {
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, path, norm_path, recursive, online, synced_at_ms FROM watched_folders ORDER BY path ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i32>(3)? != 0,
                r.get::<_, i32>(4)? != 0,
                r.get::<_, Option<i64>>(5)?,
            ))
        })?;
        let mut raw = Vec::new();
        for row in rows {
            raw.push(row?);
        }
        let mut out = Vec::with_capacity(raw.len());
        for (id, path_str, norm_prefix, recursive, online, synced_at_ms) in raw {
            let prefix_slash = format!("{norm_prefix}\\");
            let count: i64 = conn.query_row(
                "SELECT COUNT(*) FROM images WHERE trashed = 0 AND removed = 0
                 AND (norm_path = ?1 OR substr(norm_path, 1, length(?2)) = ?2)",
                params![norm_prefix, prefix_slash],
                |r| r.get(0),
            )?;
            out.push(WatchedFolder {
                id,
                path: PathBuf::from(path_str),
                recursive,
                online,
                image_count: count.max(0) as usize,
                synced_at_ms,
            });
        }
        Ok(out)
    }

    /// Synchronizes all watched folders (`MAC-LIBRARY-DATA.md` §1):
    /// - Offline folders mark their rows `offline = 1` without deleting anything.
    /// - Moved files (unique `(file_name, file_size)` match against a missing row) update `path` in-place,
    ///   preserving ratings, labels, variants, albums, and `FrameEdit`s!
    /// - Gone files mark `removed = 1`, `offline = 1` and come back automatically if restored on disk.
    pub fn sync_watched_folders(&self) -> Result<FolderSyncReport, CatalogError> {
        let folders: Vec<(String, PathBuf, String, bool, String)> = {
            let conn = self.conn.lock();
            let mut stmt = conn.prepare(
                "SELECT id, path, norm_path, recursive, skip_csv FROM watched_folders",
            )?;
            let rows = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    PathBuf::from(r.get::<_, String>(1)?),
                    r.get::<_, String>(2)?,
                    r.get::<_, i32>(3)? != 0,
                    r.get::<_, String>(4)?,
                ))
            })?;
            rows.collect::<Result<Vec<_>, _>>()?
        };

        let mut report = FolderSyncReport::default();
        let now = now_ms();

        for (wf_id, folder_path, norm_prefix, recursive, skip_csv) in folders {
            let prefix_slash = format!("{norm_prefix}\\");
            if !folder_path.is_dir() {
                report.offline_folders += 1;
                let conn = self.conn.lock();
                conn.execute(
                    "UPDATE watched_folders SET online = 0 WHERE id = ?1",
                    params![wf_id],
                )?;
                conn.execute(
                    "UPDATE images SET offline = 1 WHERE substr(norm_path, 1, length(?1)) = ?1",
                    params![prefix_slash],
                )?;
                continue;
            }

            report.online_folders += 1;
            let skips: Vec<&str> = skip_csv
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let mut disk_files = Vec::new();
            collect_supported_files(&folder_path, recursive, &skips, &mut disk_files)?;

            let mut disk_by_norm: HashMap<String, (PathBuf, String, u64)> = HashMap::new();
            for p in disk_files {
                let norm = normalize_path_key(&p);
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image")
                    .to_owned();
                let fsize = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                disk_by_norm.insert(norm, (p, fname, fsize));
            }

            let db_rows: Vec<(String, String, String, u64, bool, bool)> = {
                let conn = self.conn.lock();
                let mut stmt = conn.prepare(
                    "SELECT id, norm_path, file_name, file_size, removed != 0, offline != 0
                     FROM images
                     WHERE substr(norm_path, 1, length(?1)) = ?1",
                )?;
                let rows = stmt.query_map(
                    params![prefix_slash],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, i64>(3)?.max(0) as u64,
                            r.get::<_, bool>(4)?,
                            r.get::<_, bool>(5)?,
                        ))
                    },
                )?;
                rows.collect::<Result<Vec<_>, _>>()?
            };

            let mut gone_rows = Vec::new();
            let mut restored_ids = Vec::new();
            for (img_id, norm_p, fname, fsize, was_removed, was_offline) in db_rows {
                if disk_by_norm.remove(&norm_p).is_some() {
                    if was_removed || was_offline {
                        restored_ids.push(img_id);
                    }
                } else {
                    gone_rows.push((img_id, fname, fsize, was_removed));
                }
            }

            // Remaining entries in `disk_by_norm` are either moved files or brand-new files!
            let mut new_entries: Vec<(String, PathBuf, String, u64)> = disk_by_norm
                .into_iter()
                .map(|(np, (pb, fnm, sz))| (np, pb, fnm, sz))
                .collect();
            new_entries.sort_by(|a, b| a.0.cmp(&b.0));

            let mut moves: Vec<(String, PathBuf, String)> = Vec::new();
            let mut matched_new_indices = HashSet::new();
            let mut matched_gone_ids = HashSet::new();

            for (img_id, g_name, g_size, _) in &gone_rows {
                // Check unique `(file_name, file_size)` match among remaining gone rows and new entries.
                let same_gone_count = gone_rows
                    .iter()
                    .filter(|(_, n, s, _)| n.eq_ignore_ascii_case(g_name) && *s == *g_size)
                    .count();
                if same_gone_count != 1 {
                    continue;
                }
                let matching_new: Vec<usize> = new_entries
                    .iter()
                    .enumerate()
                    .filter(|(idx, (_, _, n, s))| {
                        !matched_new_indices.contains(idx)
                            && n.eq_ignore_ascii_case(g_name)
                            && *s == *g_size
                    })
                    .map(|(idx, _)| idx)
                    .collect();
                if matching_new.len() == 1 {
                    let ni = matching_new[0];
                    matched_new_indices.insert(ni);
                    matched_gone_ids.insert(img_id.clone());
                    moves.push((
                        img_id.clone(),
                        new_entries[ni].1.clone(),
                        new_entries[ni].0.clone(),
                    ));
                }
            }

            let mut truly_new = Vec::new();
            for (idx, (norm_p, path_buf, fname, fsize)) in new_entries.into_iter().enumerate() {
                if !matched_new_indices.contains(&idx) {
                    if let Some(kind) = ImageFileKind::classify_path(&path_buf) {
                        let meta = extract_image_metadata(&path_buf);
                        let edit = default_edit_for_file_kind(kind);
                        truly_new.push((norm_p, path_buf, fname, kind, fsize, meta, edit));
                    }
                }
            }

            let mut conn = self.conn.lock();
            let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
            tx.execute(
                "UPDATE watched_folders SET online = 1, synced_at_ms = ?1 WHERE id = ?2",
                params![now, wf_id],
            )?;

            for img_id in &restored_ids {
                tx.execute(
                    "UPDATE images SET removed = 0, offline = 0 WHERE id = ?1",
                    params![img_id],
                )?;
                report.restored += 1;
            }

            for (img_id, new_path, new_norm) in &moves {
                let new_fname = new_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image")
                    .to_owned();
                tx.execute(
                    "UPDATE images SET path = ?1, norm_path = ?2, file_name = ?3, removed = 0, offline = 0 WHERE id = ?4",
                    params![
                        new_path.to_string_lossy().to_string(),
                        new_norm,
                        new_fname,
                        img_id
                    ],
                )?;
                report.moved += 1;
            }

            for (img_id, _, _, was_removed) in &gone_rows {
                if !matched_gone_ids.contains(img_id) && !was_removed {
                    tx.execute(
                        "UPDATE images SET removed = 1, offline = 1 WHERE id = ?1",
                        params![img_id],
                    )?;
                    report.missing += 1;
                }
            }

            for (norm_p, path_buf, fname, kind, fsize, meta, edit) in truly_new {
                // Skip if already present in DB under another watched folder.
                let already: bool = tx.query_row(
                    "SELECT EXISTS(SELECT 1 FROM images WHERE norm_path = ?1)",
                    params![norm_p],
                    |r| r.get(0),
                )?;
                if already {
                    continue;
                }
                let img_id = Uuid::new_v4().to_string();
                let var_id = Uuid::new_v4().to_string();
                let edit_json = serde_json::to_string(&edit)?;
                let kw_json = serde_json::to_string(&meta.keywords)?;
                tx.execute(
                    "INSERT INTO images (
                        id, path, norm_path, file_name, file_kind, file_size,
                        width, height, capture_time_iso, imported_at_ms, added_at_ms,
                        camera_make, camera_model, lens_model, iso, aperture_f, aperture_label,
                        shutter_secs, shutter_label, focal_length_mm, orientation,
                        trashed, removed, offline, described, from_capture_one
                     ) VALUES (
                        ?1, ?2, ?3, ?4, ?5, ?6,
                        ?7, ?8, ?9, ?10, ?11,
                        ?12, ?13, ?14, ?15, ?16, ?17,
                        ?18, ?19, ?20, ?21,
                        0, 0, 0, 1, 0
                     )",
                    params![
                        img_id,
                        path_buf.to_string_lossy().to_string(),
                        norm_p,
                        fname,
                        kind.as_str(),
                        fsize as i64,
                        meta.width,
                        meta.height,
                        meta.capture_time_iso,
                        now,
                        now,
                        meta.camera_make,
                        meta.camera_model,
                        meta.lens_model,
                        meta.iso,
                        meta.aperture_f,
                        meta.aperture_label,
                        meta.shutter_secs,
                        meta.shutter_label,
                        meta.focal_length_mm,
                        meta.orientation.map(i32::from),
                    ],
                )?;
                tx.execute(
                    "INSERT INTO variants (
                        id, image_id, position, rating, color_tag,
                        film_stock, paper_stock, edit_json, edit_revision, has_edit,
                        from_capture_one, keywords_json
                     ) VALUES (?1, ?2, 1, 0, 0, ?3, ?4, ?5, 0, 0, 0, ?6)",
                    params![
                        var_id,
                        img_id,
                        edit.film_stock,
                        Some(edit.print_stock.clone()),
                        edit_json,
                        kw_json,
                    ],
                )?;
                report.added += 1;
            }

            tx.commit()?;
        }

        Ok(report)
    }

    /// Scans a `.spksession`'s `Capture/`, `Selects/`, `Output/`, and `Trash/` directories (`session.scan`).
    pub fn scan_session(&self) -> Result<FolderSyncReport, CatalogError> {
        if self.kind != SourceKind::SpektraSession {
            return Err(CatalogError::InvalidParam(
                "scan_session is only valid on a SpektraSession".to_owned(),
            ));
        }
        let mut total = FolderSyncReport::default();
        for role in [
            SessionFolderRole::Capture,
            SessionFolderRole::Selects,
            SessionFolderRole::Output,
        ] {
            let folder = self.root_path.join(role.folder_name());
            if folder.is_dir() {
                let imp = self.import_paths(&[folder], Some(ImportMode::Reference), false, None)?;
                total.added += imp.added;
                total.online_folders += 1;
            }
        }
        Ok(total)
    }

    /// Moves session images safely between `Capture`, `Selects`, `Output`, and `Trash` (`session.move`), never overwriting!
    pub fn move_session_images(
        &self,
        image_ids: &[String],
        to_role: SessionFolderRole,
    ) -> Result<usize, CatalogError> {
        if self.kind != SourceKind::SpektraSession {
            return Err(CatalogError::InvalidParam(
                "move_session_images requires a SpektraSession".to_owned(),
            ));
        }
        let dest_dir = self.root_path.join(to_role.folder_name());
        std::fs::create_dir_all(&dest_dir)?;
        let mut moved_count = 0usize;
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;

        for raw_id in image_ids {
            let (img_id, _) = split_image_and_variant(raw_id);
            let row: Option<(String, String, Option<String>)> = tx
                .query_row(
                    "SELECT path, file_name, session_prev_role FROM images WHERE id = ?1",
                    params![img_id],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let Some((cur_path_str, file_name, prev_role)) = row else {
                continue;
            };
            let cur_path = PathBuf::from(&cur_path_str);
            if cur_path.parent() == Some(dest_dir.as_path()) {
                continue;
            }
            let current_role_name = cur_path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("Capture")
                .to_owned();
            let new_path = unique_destination_path(&dest_dir, &file_name);
            if cur_path.exists() {
                std::fs::rename(&cur_path, &new_path)?;
            }
            let new_norm = normalize_path_key(&new_path);
            let new_fname = new_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&file_name)
                .to_owned();
            let trashed_int = i32::from(to_role == SessionFolderRole::Trash);
            let next_prev = if to_role == SessionFolderRole::Trash {
                Some(current_role_name)
            } else {
                prev_role
            };
            tx.execute(
                "UPDATE images SET path = ?1, norm_path = ?2, file_name = ?3, trashed = ?4, session_prev_role = ?5
                 WHERE id = ?6",
                params![
                    new_path.to_string_lossy().to_string(),
                    new_norm,
                    new_fname,
                    trashed_int,
                    next_prev,
                    img_id
                ],
            )?;
            moved_count += 1;
        }
        tx.commit()?;
        Ok(moved_count)
    }

    /// Restores session images from `Trash` back to their previous role folder (`Capture` default).
    pub fn restore_session_images(&self, image_ids: &[String]) -> Result<usize, CatalogError> {
        if self.kind != SourceKind::SpektraSession {
            return self.set_trashed(image_ids, false);
        }
        let mut restored = 0usize;
        for raw_id in image_ids {
            let (img_id, _) = split_image_and_variant(raw_id);
            let prev: Option<String> = {
                let conn = self.conn.lock();
                conn.query_row(
                    "SELECT session_prev_role FROM images WHERE id = ?1",
                    params![img_id],
                    |r| r.get(0),
                )
                .optional()?
                .flatten()
            };
            let role = match prev.as_deref() {
                Some("Selects") => SessionFolderRole::Selects,
                Some("Output") => SessionFolderRole::Output,
                _ => SessionFolderRole::Capture,
            };
            restored += self.move_session_images(std::slice::from_ref(raw_id), role)?;
        }
        Ok(restored)
    }

    /// Relinks moved folder paths (`Locate…` / `location.relink`).
    pub fn relink_folder_prefix(
        &self,
        old_folder: &Path,
        new_folder: &Path,
    ) -> Result<usize, CatalogError> {
        let old_norm = normalize_path_key(old_folder);
        let old_prefix = format!("{old_norm}\\");
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let rows: Vec<(String, String)> = {
            let mut stmt = tx.prepare_cached(
                "SELECT id, path FROM images WHERE norm_path = ?1 OR substr(norm_path, 1, length(?2)) = ?2",
            )?;
            let mapped = stmt.query_map(
                params![old_norm, old_prefix],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut updated = 0usize;
        let old_str_len = old_folder.to_string_lossy().trim_end_matches(['\\', '/']).len();
        {
            let mut upd = tx.prepare_cached(
                "UPDATE images SET path = ?1, norm_path = ?2, offline = ?3, removed = 0 WHERE id = ?4",
            )?;
            for (id, cur_path) in rows {
                let suffix = cur_path
                    .get(old_str_len..)
                    .unwrap_or("")
                    .trim_start_matches(['\\', '/']);
                let rebound = if suffix.is_empty() {
                    new_folder.to_path_buf()
                } else {
                    new_folder.join(suffix)
                };
                let rebound_norm = normalize_path_key(&rebound);
                let offline = !rebound.exists();
                upd.execute(params![
                    rebound.to_string_lossy().to_string(),
                    rebound_norm,
                    i32::from(offline),
                    id
                ])?;
                updated += 1;
            }
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Creates a user collection (`Album`, `Project`, `Group`).
    pub fn create_user_collection(
        &self,
        name: &str,
        kind: CollectionKind,
        parent_id: Option<&str>,
    ) -> Result<CollectionNode, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(CatalogError::InvalidParam(
                "Collection name must not be empty".to_owned(),
            ));
        }
        let kind_str = match kind {
            CollectionKind::Album => "album",
            CollectionKind::Project => "project",
            CollectionKind::Group => "group",
            _ => {
                return Err(CatalogError::InvalidParam(
                    "User collections must be Album, Project, or Group".to_owned(),
                ))
            }
        };
        let id = format!("user:{}", Uuid::new_v4());
        let now = now_ms();
        let conn = self.conn.lock();
        let next_pos: i32 = conn
            .query_row(
                "SELECT COALESCE(MAX(position), 0) + 1 FROM collections WHERE origin = 'spektralab'",
                [],
                |r| r.get(0),
            )
            .unwrap_or(1);
        conn.execute(
            "INSERT INTO collections (id, parent_id, name, kind, position, origin, editable, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5, 'spektralab', 1, ?6)",
            params![id, parent_id, trimmed, kind_str, next_pos, now],
        )?;
        Ok(CollectionNode {
            id,
            name: trimmed.to_owned(),
            kind,
            depth: u32::from(parent_id.is_some()),
            count: 0,
        })
    }

    pub fn rename_user_collection(&self, collection_id: &str, new_name: &str) -> Result<(), CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err(CatalogError::InvalidParam(
                "Collection name must not be empty".to_owned(),
            ));
        }
        let conn = self.conn.lock();
        let editable: Option<i32> = conn
            .query_row(
                "SELECT editable FROM collections WHERE id = ?1",
                params![collection_id],
                |r| r.get(0),
            )
            .optional()?;
        match editable {
            None => return Err(CatalogError::NotFound(collection_id.to_owned())),
            Some(0) => return Err(CatalogError::ReadOnly),
            _ => {}
        }
        conn.execute(
            "UPDATE collections SET name = ?1 WHERE id = ?2",
            params![trimmed, collection_id],
        )?;
        Ok(())
    }

    pub fn delete_user_collection(&self, collection_id: &str) -> Result<(), CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let conn = self.conn.lock();
        let editable: Option<i32> = conn
            .query_row(
                "SELECT editable FROM collections WHERE id = ?1",
                params![collection_id],
                |r| r.get(0),
            )
            .optional()?;
        match editable {
            None => return Err(CatalogError::NotFound(collection_id.to_owned())),
            Some(0) => return Err(CatalogError::ReadOnly),
            _ => {}
        }
        conn.execute("DELETE FROM collections WHERE id = ?1", params![collection_id])?;
        Ok(())
    }

    pub fn add_images_to_collection(
        &self,
        collection_id: &str,
        image_ids: &[String],
    ) -> Result<usize, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let now = now_ms();
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let editable: Option<i32> = tx
            .query_row(
                "SELECT editable FROM collections WHERE id = ?1",
                params![collection_id],
                |r| r.get(0),
            )
            .optional()?;
        match editable {
            None => return Err(CatalogError::NotFound(collection_id.to_owned())),
            Some(0) => return Err(CatalogError::ReadOnly),
            _ => {}
        }
        let mut added = 0usize;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT OR IGNORE INTO collection_images (collection_id, image_id, added_at_ms)
                 VALUES (?1, ?2, ?3)",
            )?;
            for raw_id in image_ids {
                let (img_id, _) = split_image_and_variant(raw_id);
                added += stmt.execute(params![collection_id, img_id, now])?;
            }
        }
        tx.commit()?;
        Ok(added)
    }

    pub fn remove_images_from_collection(
        &self,
        collection_id: &str,
        image_ids: &[String],
    ) -> Result<usize, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut removed = 0usize;
        {
            let mut stmt = tx.prepare_cached(
                "DELETE FROM collection_images WHERE collection_id = ?1 AND image_id = ?2",
            )?;
            for raw_id in image_ids {
                let (img_id, _) = split_image_and_variant(raw_id);
                removed += stmt.execute(params![collection_id, img_id])?;
            }
        }
        tx.commit()?;
        Ok(removed)
    }

    /// Flattened Capture One-style collection hierarchy (`All Images`, `Recent Imports` + batches,
    /// Session `Capture`/`Selects`/`Output`, `Trash`, User `Projects`/`Groups`/`Albums`, and Volume `Folders`).
    pub fn list_collections(&self) -> Result<Vec<CollectionNode>, CatalogError> {
        let conn = self.conn.lock();
        let all_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM images WHERE trashed = 0 AND removed = 0",
            [],
            |r| r.get(0),
        )?;
        let trash_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM images WHERE trashed = 1 AND removed = 0",
            [],
            |r| r.get(0),
        )?;

        #[derive(Clone)]
        struct RawCol {
            id: String,
            parent_id: Option<String>,
            name: String,
            kind: String,
            position: i32,
            folder_path: Option<String>,
        }

        let mut stmt = conn.prepare(
            "SELECT id, parent_id, name, kind, position, folder_path
             FROM collections
             ORDER BY position ASC, name ASC",
        )?;
        let raw_cols: Vec<RawCol> = stmt
            .query_map([], |r| {
                Ok(RawCol {
                    id: r.get(0)?,
                    parent_id: r.get(1)?,
                    name: r.get(2)?,
                    kind: r.get(3)?,
                    position: r.get(4)?,
                    folder_path: r.get(5)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;

        // Preload active image counts for all collections in a single GROUP BY query (eliminating N+1 queries).
        let mut album_counts: HashMap<String, usize> = HashMap::new();
        {
            let mut cstmt = conn.prepare_cached(
                "SELECT ci.collection_id, COUNT(*)
                 FROM collection_images ci
                 JOIN images i ON i.id = ci.image_id
                 WHERE i.trashed = 0 AND i.removed = 0
                 GROUP BY ci.collection_id",
            )?;
            let crows = cstmt.query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?.max(0) as usize))
            })?;
            for cr in crows {
                let (cid, cnt) = cr?;
                album_counts.insert(cid, cnt);
            }
        }
        let count_album = |col_id: &str| -> Result<usize, rusqlite::Error> {
            Ok(album_counts.get(col_id).copied().unwrap_or(0))
        };

        let count_folder_prefix = |folder_str: &str| -> Result<usize, rusqlite::Error> {
            let norm = normalize_path_key(Path::new(folder_str));
            let slash = format!("{norm}\\");
            let c: i64 = conn.query_row(
                "SELECT COUNT(*) FROM images
                 WHERE trashed = 0 AND removed = 0
                 AND (norm_path = ?1 OR substr(norm_path, 1, length(?2)) = ?2)",
                params![norm, slash],
                |r| r.get(0),
            )?;
            Ok(c.max(0) as usize)
        };

        let mut out = Vec::new();

        // 1. All Images
        out.push(CollectionNode {
            id: COL_ALL_IMAGES.to_owned(),
            name: "All Images".to_owned(),
            kind: CollectionKind::AllImages,
            depth: 0,
            count: all_count.max(0) as usize,
        });

        // 2. Recent Imports + child batches
        let import_batches: Vec<&RawCol> = raw_cols
            .iter()
            .filter(|c| c.parent_id.as_deref() == Some(COL_RECENT_IMPORTS))
            .collect();
        let mut ri_total = 0usize;
        let mut ri_children = Vec::with_capacity(import_batches.len());
        for batch in import_batches {
            let cnt = count_album(&batch.id)?;
            ri_total += cnt;
            ri_children.push(CollectionNode {
                id: batch.id.clone(),
                name: batch.name.clone(),
                kind: CollectionKind::Album,
                depth: 1,
                count: cnt,
            });
        }
        out.push(CollectionNode {
            id: COL_RECENT_IMPORTS.to_owned(),
            name: "Recent Imports".to_owned(),
            kind: CollectionKind::RecentImports,
            depth: 0,
            count: ri_total,
        });
        out.extend(ri_children);

        // 3. Session fixed folders (Capture, Selects, Output)
        if self.kind == SourceKind::SpektraSession {
            for role in [
                SessionFolderRole::Capture,
                SessionFolderRole::Selects,
                SessionFolderRole::Output,
            ] {
                let p = self.root_path.join(role.folder_name());
                let cnt = count_folder_prefix(&p.to_string_lossy())?;
                out.push(CollectionNode {
                    id: role.collection_id().to_owned(),
                    name: role.folder_name().to_owned(),
                    kind: role.kind(),
                    depth: 0,
                    count: cnt,
                });
            }
        }

        // 4. Trash
        out.push(CollectionNode {
            id: COL_TRASH.to_owned(),
            name: "Trash".to_owned(),
            kind: CollectionKind::Trash,
            depth: 0,
            count: trash_count.max(0) as usize,
        });

        // 5. User & Capture One collections (Albums, Projects, Groups)
        let user_cols: Vec<&RawCol> = raw_cols
            .iter()
            .filter(|c| {
                !matches!(
                    c.id.as_str(),
                    COL_ALL_IMAGES
                        | COL_RECENT_IMPORTS
                        | COL_RECENT_CAPTURES
                        | COL_TRASH
                        | COL_SESSION_CAPTURE
                        | COL_SESSION_SELECTS
                        | COL_SESSION_OUTPUT
                ) && c.parent_id.as_deref() != Some(COL_RECENT_IMPORTS)
                    && c.kind != "folder"
                    && c.kind != "root"
            })
            .collect();

        fn append_user_subtree(
            parent: Option<&str>,
            depth: u32,
            cols: &[&RawCol],
            count_album: &dyn Fn(&str) -> Result<usize, rusqlite::Error>,
            out: &mut Vec<CollectionNode>,
        ) -> Result<(), rusqlite::Error> {
            let mut matching: Vec<&&RawCol> =
                cols.iter().filter(|c| c.parent_id.as_deref() == parent).collect();
            matching.sort_by(|a, b| a.position.cmp(&b.position).then_with(|| a.name.cmp(&b.name)));
            for c in matching {
                let kind = match c.kind.as_str() {
                    "project" => CollectionKind::Project,
                    "group" => CollectionKind::Group,
                    _ => CollectionKind::Album,
                };
                let cnt = count_album(&c.id)?;
                out.push(CollectionNode {
                    id: c.id.clone(),
                    name: c.name.clone(),
                    kind,
                    depth,
                    count: cnt,
                });
                append_user_subtree(Some(&c.id), depth + 1, cols, count_album, out)?;
            }
            Ok(())
        }
        append_user_subtree(None, 0, &user_cols, &count_album, &mut out)?;

        // 6. Folder hierarchy grouped by volume/directory from active images + explicit folder collections
        let mut dir_counts: BTreeMap<String, (String, usize)> = BTreeMap::new();
        {
            let mut img_stmt =
                conn.prepare("SELECT path FROM images WHERE trashed = 0 AND removed = 0")?;
            let paths = img_stmt.query_map([], |r| r.get::<_, String>(0))?;
            for p_res in paths {
                let p_str = p_res?;
                if let Some(parent) = Path::new(&p_str).parent() {
                    let norm = normalize_path_key(parent);
                    let display = parent.to_string_lossy().to_string();
                    let entry = dir_counts.entry(norm).or_insert((display, 0));
                    entry.1 += 1;
                }
            }
        }
        for fc in raw_cols.iter().filter(|c| c.kind == "folder") {
            if let Some(ref fp) = fc.folder_path {
                let norm = normalize_path_key(Path::new(fp));
                dir_counts.entry(norm).or_insert_with(|| (fp.clone(), 0));
            }
        }

        // Group folder paths under their volume root (`E:\` or `/`).
        let mut by_volume: BTreeMap<String, Vec<(String, String, usize)>> = BTreeMap::new();
        for (norm, (display, own_count)) in dir_counts {
            let vol = extract_volume_label(Path::new(&display));
            by_volume
                .entry(vol)
                .or_default()
                .push((norm, display, own_count));
        }

        for (vol, folders) in by_volume {
            let vol_total: usize = folders.iter().map(|(_, _, c)| *c).sum();
            out.push(CollectionNode {
                id: format!("volume:{vol}"),
                name: vol.clone(),
                kind: CollectionKind::Folder,
                depth: 0,
                count: vol_total,
            });
            for (norm, display, cnt) in folders {
                let leaf_name = Path::new(&display)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| display.clone());
                out.push(CollectionNode {
                    id: format!("folder:{norm}"),
                    name: leaf_name,
                    kind: CollectionKind::Folder,
                    depth: 1,
                    count: cnt,
                });
            }
        }

        Ok(out)
    }

    // ========================================================================
    // Virtual Variants (`F2` New Variant, `F3` Clone Variant, Promote, Delete)
    // ========================================================================

    /// Creates a fresh Virtual Variant (`F2` `New Variant`) on `image_id` with default `FrameEdit`.
    pub fn create_new_variant(&self, image_id: &str) -> Result<VariantDetail, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let (img_id, _) = split_image_and_variant(image_id);
        let conn = self.conn.lock();
        let file_kind_str: String = conn
            .query_row(
                "SELECT file_kind FROM images WHERE id = ?1",
                params![img_id],
                |r| r.get(0),
            )
            .optional()?
            .ok_or_else(|| CatalogError::NotFound(format!("Image '{img_id}' not found")))?;
        let file_kind = ImageFileKind::from_str_lossy(&file_kind_str);
        if file_kind == ImageFileKind::Pair {
            return Err(CatalogError::InvalidParam(
                "Half-frame pairs do not support virtual variants".to_owned(),
            ));
        }
        let next_pos: u32 = conn.query_row(
            "SELECT COALESCE(MAX(position), 0) + 1 FROM variants WHERE image_id = ?1",
            params![img_id],
            |r| r.get(0),
        )?;
        let var_id = Uuid::new_v4().to_string();
        let default_edit = default_edit_for_file_kind(file_kind);
        let edit_json = serde_json::to_string(&default_edit)?;
        conn.execute(
            "INSERT INTO variants (
                id, image_id, position, rating, color_tag,
                film_stock, paper_stock, edit_json, edit_revision, has_edit,
                from_capture_one, keywords_json
             ) VALUES (?1, ?2, ?3, 0, 0, ?4, ?5, ?6, 0, 0, 0, '[]')",
            params![
                var_id,
                img_id,
                next_pos,
                default_edit.film_stock,
                Some(default_edit.print_stock.clone()),
                edit_json
            ],
        )?;
        drop(conn);
        self.list_variants(&img_id)?
            .into_iter()
            .find(|v| v.variant_id == var_id)
            .ok_or_else(|| CatalogError::NotFound(var_id))
    }

    /// Clones an existing Variant (`F3` `Clone Variant`), duplicating its `FrameEdit`, rating, color label, and keywords.
    pub fn clone_variant(
        &self,
        image_id: &str,
        from_variant_id: Option<&str>,
    ) -> Result<VariantDetail, CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let (img_id, inline_var) = split_image_and_variant(image_id);
        let target_var_opt = from_variant_id.or(inline_var);
        let conn = self.conn.lock();

        let src_row: (i32, i32, String, Option<String>, Option<String>, i32, String) =
            match target_var_opt {
                Some(vid) => conn
                    .query_row(
                        "SELECT rating, color_tag, film_stock, paper_stock, edit_json, has_edit, keywords_json
                         FROM variants WHERE image_id = ?1 AND id = ?2",
                        params![img_id, vid],
                        |r| {
                            Ok((
                                r.get(0)?,
                                r.get(1)?,
                                r.get(2)?,
                                r.get(3)?,
                                r.get(4)?,
                                r.get(5)?,
                                r.get(6)?,
                            ))
                        },
                    )
                    .optional()?,
                None => conn
                    .query_row(
                        "SELECT rating, color_tag, film_stock, paper_stock, edit_json, has_edit, keywords_json
                         FROM variants WHERE image_id = ?1 ORDER BY position ASC LIMIT 1",
                        params![img_id],
                        |r| {
                            Ok((
                                r.get(0)?,
                                r.get(1)?,
                                r.get(2)?,
                                r.get(3)?,
                                r.get(4)?,
                                r.get(5)?,
                                r.get(6)?,
                            ))
                        },
                    )
                    .optional()?,
            }
            .ok_or_else(|| CatalogError::NotFound(format!("Variant not found on '{img_id}'")))?;

        let next_pos: u32 = conn.query_row(
            "SELECT COALESCE(MAX(position), 0) + 1 FROM variants WHERE image_id = ?1",
            params![img_id],
            |r| r.get(0),
        )?;
        let var_id = Uuid::new_v4().to_string();
        conn.execute(
            "INSERT INTO variants (
                id, image_id, position, rating, color_tag,
                film_stock, paper_stock, edit_json, edit_revision, has_edit,
                from_capture_one, keywords_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0, ?11)",
            params![
                var_id,
                img_id,
                next_pos,
                src_row.0,
                src_row.1,
                src_row.2,
                src_row.3,
                src_row.4,
                i64::from(src_row.5 != 0),
                src_row.5,
                src_row.6,
            ],
        )?;
        drop(conn);
        self.list_variants(&img_id)?
            .into_iter()
            .find(|v| v.variant_id == var_id)
            .ok_or_else(|| CatalogError::NotFound(var_id))
    }

    /// Promotes `variant_id` to primary (`1 of N`) on `image_id`.
    pub fn promote_variant(&self, image_id: &str, variant_id: &str) -> Result<(), CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let (img_id, _) = split_image_and_variant(image_id);
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let ids: Vec<String> = {
            let mut stmt =
                tx.prepare("SELECT id FROM variants WHERE image_id = ?1 ORDER BY position ASC")?;
            let rows = stmt.query_map(params![img_id], |r| r.get::<_, String>(0))?;
            rows.collect::<Result<Vec<_>, _>>()?
        };
        if !ids.iter().any(|v| v == variant_id) {
            return Err(CatalogError::NotFound(variant_id.to_owned()));
        }
        tx.execute(
            "UPDATE variants SET position = 1 WHERE image_id = ?1 AND id = ?2",
            params![img_id, variant_id],
        )?;
        let mut pos = 2u32;
        for id in ids {
            if id != variant_id {
                tx.execute(
                    "UPDATE variants SET position = ?1 WHERE image_id = ?2 AND id = ?3",
                    params![pos, img_id, id],
                )?;
                pos += 1;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Deletes a non-final virtual variant (`spklib 0.4.0`: refuses `LastVariant` when only 1 remains; never renumbers remaining positions).
    pub fn delete_variant(&self, image_id: &str, variant_id: &str) -> Result<(), CatalogError> {
        if self.read_only {
            return Err(CatalogError::ReadOnly);
        }
        let (img_id, _) = split_image_and_variant(image_id);
        let conn = self.conn.lock();
        let rows: Vec<(String, bool)> = {
            let mut stmt = conn.prepare(
                "SELECT id, from_capture_one != 0 FROM variants WHERE image_id = ?1 ORDER BY position ASC",
            )?;
            let mapped = stmt.query_map(params![img_id], |r| Ok((r.get(0)?, r.get(1)?)))?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };
        let Some(&(_, from_c1)) = rows.iter().find(|(id, _)| id == variant_id) else {
            return Err(CatalogError::NotFound(variant_id.to_owned()));
        };
        if from_c1 {
            return Err(CatalogError::ReadOnly);
        }
        if rows.len() <= 1 {
            return Err(CatalogError::LastVariant);
        }
        conn.execute(
            "DELETE FROM variants WHERE image_id = ?1 AND id = ?2",
            params![img_id, variant_id],
        )?;
        Ok(())
    }

    pub fn list_variants(&self, image_id: &str) -> Result<Vec<VariantDetail>, CatalogError> {
        let (img_id, _) = split_image_and_variant(image_id);
        let conn = self.conn.lock();
        let mut stmt = conn.prepare(
            "SELECT id, position, rating, color_tag, c1_rating, c1_color_tag,
                    edit_revision, has_edit != 0, film_stock, paper_stock, from_capture_one != 0
             FROM variants
             WHERE image_id = ?1
             ORDER BY position ASC",
        )?;
        let raw: Vec<_> = stmt
            .query_map(params![img_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, u32>(1)?,
                    r.get::<_, i32>(2)?.clamp(0, 5) as u8,
                    index_to_colour(r.get::<_, i32>(3)?),
                    r.get::<_, Option<i32>>(4)?.map(|v| v.clamp(0, 5) as u8),
                    r.get::<_, Option<i32>>(5)?.map(index_to_colour),
                    r.get::<_, i64>(6)?,
                    r.get::<_, bool>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, Option<String>>(9)?,
                    r.get::<_, bool>(10)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        let total = raw.len() as u32;
        Ok(raw
            .into_iter()
            .enumerate()
            .map(|(i, row)| VariantDetail {
                variant_id: row.0,
                image_id: img_id.to_owned(),
                position: row.1,
                variant_index: (i as u32) + 1,
                variant_count: total,
                rating: row.2,
                color_label: row.3,
                capture_one_rating: row.4,
                capture_one_color_label: row.5,
                edit_revision: row.6,
                has_edit: row.7,
                film_stock: row.8,
                paper_stock: row.9,
                from_capture_one: row.10,
            })
            .collect())
    }

    // ========================================================================
    // Ratings, Color Tags, Trash, Keywords & FrameEdits
    // ========================================================================

    /// Sets star rating (`0..=5`), or `None` to hand a Capture One mirror picture back to Capture One's own rating!
    pub fn set_rating(
        &self,
        targets: &[String],
        rating: Option<u8>,
    ) -> Result<usize, CatalogError> {
        if let Some(r) = rating {
            if r > 5 {
                return Err(CatalogError::InvalidParam(format!(
                    "Rating must be 0..=5, got {r}"
                )));
            }
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut updated = 0usize;
        for raw_target in targets {
            let (img_id, var_opt) = split_image_and_variant(raw_target);
            let var_id = resolve_variant_id(&tx, img_id, var_opt)?;
            match rating {
                Some(r) => {
                    tx.execute(
                        "UPDATE variants SET rating = ?1, local_rating_override = ?1 WHERE id = ?2",
                        params![i32::from(r), var_id],
                    )?;
                }
                None => {
                    tx.execute(
                        "UPDATE variants
                         SET local_rating_override = NULL,
                             rating = COALESCE(c1_rating, 0)
                         WHERE id = ?1",
                        params![var_id],
                    )?;
                }
            }
            updated += 1;
        }
        tx.commit()?;
        Ok(updated)
    }

    /// Sets colour label (`None..Purple`), or `None` to hand a Capture One mirror picture back to Capture One's own label!
    pub fn set_color_label(
        &self,
        targets: &[String],
        label: Option<ColourLabel>,
    ) -> Result<usize, CatalogError> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut updated = 0usize;
        for raw_target in targets {
            let (img_id, var_opt) = split_image_and_variant(raw_target);
            let var_id = resolve_variant_id(&tx, img_id, var_opt)?;
            match label {
                Some(lbl) => {
                    let idx = colour_to_index(lbl);
                    tx.execute(
                        "UPDATE variants SET color_tag = ?1, local_color_override = ?1 WHERE id = ?2",
                        params![idx, var_id],
                    )?;
                }
                None => {
                    tx.execute(
                        "UPDATE variants
                         SET local_color_override = NULL,
                             color_tag = COALESCE(c1_color_tag, 0)
                         WHERE id = ?1",
                        params![var_id],
                    )?;
                }
            }
            updated += 1;
        }
        tx.commit()?;
        Ok(updated)
    }

    pub fn set_keywords(&self, target: &str, keywords: &[String]) -> Result<(), CatalogError> {
        let (img_id, var_opt) = split_image_and_variant(target);
        let kw_json = serde_json::to_string(keywords)?;
        let conn = self.conn.lock();
        let var_id = resolve_variant_id(&conn, img_id, var_opt)?;
        conn.execute(
            "UPDATE variants SET keywords_json = ?1 WHERE id = ?2",
            params![kw_json, var_id],
        )?;
        Ok(())
    }

    /// Non-destructively flags images in/out of the source's `Trash` collection (never deletes disk files; Capture One sources refuse).
    pub fn set_trashed(&self, image_ids: &[String], trashed: bool) -> Result<usize, CatalogError> {
        if self.kind.is_read_only_capture_one() {
            return Err(CatalogError::ReadOnly);
        }
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let mut count = 0usize;
        for raw_id in image_ids {
            let (img_id, _) = split_image_and_variant(raw_id);
            count += tx.execute(
                "UPDATE images SET trashed = ?1 WHERE id = ?2",
                params![i32::from(trashed), img_id],
            )?;
        }
        tx.commit()?;
        Ok(count)
    }

    pub fn has_image(&self, target: &str) -> Result<bool, CatalogError> {
        let (img_id, _) = split_image_and_variant(target);
        let conn = self.conn.lock();
        let exists: bool = conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM images WHERE id = ?1)",
            params![img_id],
            |r| r.get(0),
        )?;
        Ok(exists)
    }

    /// O(1) indexed lookup of a single `ImageRecord` (`<image_id>` or `<image_id>#<variant_id>`),
    /// including trashed records, without scanning the full catalog.
    pub fn get_image_record(&self, target: &str) -> Result<ImageRecord, CatalogError> {
        let (img_id, var_opt) = split_image_and_variant(target);
        let conn = self.conn.lock();
        let row_opt: Option<(
            String,
            String,
            String,
            Option<String>,
            Option<String>,
            Option<String>,
            bool,
            bool,
        )> = conn
            .query_row(
                "SELECT id, file_name, path, capture_time_iso, camera_model, lens_model,
                        trashed != 0, offline != 0
                 FROM images
                 WHERE id = ?1 AND removed = 0",
                params![img_id],
                |r| {
                    Ok((
                        r.get(0)?,
                        r.get(1)?,
                        r.get(2)?,
                        r.get(3)?,
                        r.get(4)?,
                        r.get(5)?,
                        r.get(6)?,
                        r.get(7)?,
                    ))
                },
            )
            .optional()?;

        let Some((
            image_uuid,
            file_name,
            path,
            capture_time_iso,
            camera_model,
            lens_model,
            trashed,
            db_offline,
        )) = row_opt
        else {
            return Err(CatalogError::NotFound(format!("No picture '{target}'")));
        };

        let mut vstmt = conn.prepare_cached(
            "SELECT id, rating, color_tag, film_stock, paper_stock
             FROM variants
             WHERE image_id = ?1
             ORDER BY position ASC",
        )?;
        let variants: Vec<(String, u8, ColourLabel, String, Option<String>)> = vstmt
            .query_map(params![&image_uuid], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i32>(1)?.clamp(0, 5) as u8,
                    index_to_colour(r.get(2)?),
                    r.get::<_, String>(3)?,
                    r.get::<_, Option<String>>(4)?,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;

        if variants.is_empty() {
            return Err(CatalogError::NotFound(format!("No picture '{target}'")));
        }

        let var_count = variants.len();
        let chosen_idx = match var_opt {
            Some(vid) => variants
                .iter()
                .position(|(id, _, _, _, _)| id == vid)
                .ok_or_else(|| CatalogError::NotFound(format!("No picture '{target}'")))?,
            None => 0,
        };
        let (ref var_uuid, rating, color_label, ref film_stock, ref paper_stock) =
            variants[chosen_idx];
        let record_id = if var_count > 1 {
            format!("{image_uuid}#{var_uuid}")
        } else {
            image_uuid
        };
        let live_offline = db_offline || !Path::new(&path).exists();

        Ok(ImageRecord {
            id: record_id,
            source_id: self.source_id.clone(),
            variant_index: (chosen_idx as u32) + 1,
            file_name,
            path,
            rating,
            color_label,
            capture_time_iso,
            camera_model,
            lens_model,
            trashed,
            offline: live_offline,
            film_stock: film_stock.clone(),
            paper_stock: paper_stock.clone(),
        })
    }

    /// Loads `FrameEdit` + current revision for `image_id` (or `<image_id>#<variant_id>`).
    pub fn load_edit_with_revision(&self, target: &str) -> Result<(FrameEdit, i64), CatalogError> {
        let (img_id, var_opt) = split_image_and_variant(target);
        let conn = self.conn.lock();
        let var_id = resolve_variant_id(&conn, img_id, var_opt)?;
        let (edit_opt, rev): (Option<String>, i64) = conn.query_row(
            "SELECT edit_json, edit_revision FROM variants WHERE id = ?1",
            params![var_id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        match edit_opt {
            Some(json) if !json.is_empty() => Ok((serde_json::from_str(&json)?, rev)),
            _ => Ok((FrameEdit::default(), rev)),
        }
    }

    /// Saves `FrameEdit` onto `target` (`<image_id>` or `<image_id>#<variant_id>`), optionally checking `expected_revision`.
    pub fn save_edit_with_revision(
        &self,
        target: &str,
        edit: &FrameEdit,
        expected_revision: Option<i64>,
    ) -> Result<i64, CatalogError> {
        let (img_id, var_opt) = split_image_and_variant(target);
        let edit_json = serde_json::to_string(edit)?;
        let paper_opt = if !edit.applies_film() || edit.scan_film || edit.digital_intermediate {
            None
        } else {
            Some(edit.print_stock.clone())
        };
        let mut conn = self.conn.lock();
        let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let var_id = resolve_variant_id(&tx, img_id, var_opt)?;
        let current_rev: i64 = tx.query_row(
            "SELECT edit_revision FROM variants WHERE id = ?1",
            params![var_id],
            |r| r.get(0),
        )?;
        if let Some(exp) = expected_revision {
            if exp != current_rev {
                return Err(CatalogError::Conflict {
                    expected: exp,
                    current: current_rev,
                });
            }
        }
        let next_rev = current_rev + 1;
        tx.execute(
            "UPDATE variants
             SET edit_json = ?1,
                 edit_revision = ?2,
                 has_edit = 1,
                 film_stock = ?3,
                 paper_stock = ?4
             WHERE id = ?5",
            params![edit_json, next_rev, edit.film_stock, paper_opt, var_id],
        )?;
        tx.commit()?;
        Ok(next_rev)
    }

    // ========================================================================
    // Multi-Faceted Query & Leave-One-Out `MacFacets`
    // ========================================================================

    fn load_scope_candidates(
        &self,
        collection_id: Option<&str>,
        include_subfolders: bool,
    ) -> Result<Vec<CandidateImageRow>, CatalogError> {
        let col = collection_id.unwrap_or(COL_ALL_IMAGES);
        let conn = self.conn.lock();

        let (only_trashed, album_filter, folder_prefix): (bool, Option<String>, Option<(String, bool)>) =
            match col {
                "" | COL_ALL_IMAGES => (false, None, None),
                COL_TRASH => (true, None, None),
                COL_RECENT_IMPORTS => {
                    // All images belonging to any child import batch under COL_RECENT_IMPORTS
                    (false, Some("__all_recent_imports__".to_owned()), None)
                }
                COL_SESSION_CAPTURE => (
                    false,
                    None,
                    Some((
                        normalize_path_key(&self.root_path.join("Capture")),
                        include_subfolders,
                    )),
                ),
                COL_SESSION_SELECTS => (
                    false,
                    None,
                    Some((
                        normalize_path_key(&self.root_path.join("Selects")),
                        include_subfolders,
                    )),
                ),
                COL_SESSION_OUTPUT => (
                    false,
                    None,
                    Some((
                        normalize_path_key(&self.root_path.join("Output")),
                        include_subfolders,
                    )),
                ),
                other if other.starts_with("folder:") => (
                    false,
                    None,
                    Some((other["folder:".len()..].to_owned(), include_subfolders)),
                ),
                other if other.starts_with("volume:") => {
                    let vol = &other["volume:".len()..];
                    (
                        false,
                        None,
                        Some((vol.trim_end_matches('\\').to_lowercase(), true)),
                    )
                }
                other => {
                    // Verify collection exists
                    let row_opt: Option<(String, Option<String>)> = conn
                        .query_row(
                            "SELECT kind, folder_path FROM collections WHERE id = ?1",
                            params![other],
                            |r| Ok((r.get(0)?, r.get(1)?)),
                        )
                        .optional()?;
                    match row_opt {
                        Some((kind, Some(fp))) if kind == "folder" => (
                            false,
                            None,
                            Some((normalize_path_key(Path::new(&fp)), include_subfolders)),
                        ),
                        Some(_) => (false, Some(other.to_owned()), None),
                        None => {
                            return Err(CatalogError::NotFound(format!(
                                "No collection '{other}' in '{}'",
                                self.name
                            )))
                        }
                    }
                }
            };

        let allowed_album_ids: Option<HashSet<String>> = match album_filter {
            None => None,
            Some(ref key) if key == "__all_recent_imports__" => {
                let mut set = HashSet::new();
                let mut stmt = conn.prepare(
                    "SELECT ci.image_id
                     FROM collection_images ci
                     JOIN collections c ON c.id = ci.collection_id
                     WHERE c.parent_id = ?1",
                )?;
                let rows = stmt.query_map(params![COL_RECENT_IMPORTS], |r| r.get::<_, String>(0))?;
                for r in rows {
                    set.insert(r?);
                }
                Some(set)
            }
            Some(ref col_id) => {
                let mut set = HashSet::new();
                let mut stmt = conn.prepare(
                    "SELECT image_id FROM collection_images WHERE collection_id = ?1",
                )?;
                let rows = stmt.query_map(params![col_id], |r| r.get::<_, String>(0))?;
                for r in rows {
                    set.insert(r?);
                }
                Some(set)
            }
        };

        let mut variants_by_img: HashMap<String, Vec<CandidateVariantRow>> = HashMap::new();
        {
            let mut vstmt = conn.prepare(
                "SELECT id, image_id, rating, color_tag, film_stock, paper_stock, has_edit != 0, keywords_json
                 FROM variants
                 ORDER BY position ASC",
            )?;
            let vrows = vstmt.query_map([], |r| {
                let kw_str: String = r.get(7)?;
                let keywords: Vec<String> = serde_json::from_str(&kw_str).unwrap_or_default();
                Ok((
                    r.get::<_, String>(1)?,
                    CandidateVariantRow {
                        variant_uuid: r.get(0)?,
                        rating: r.get::<_, i32>(2)?.clamp(0, 5) as u8,
                        color_label: index_to_colour(r.get(3)?),
                        film_stock: r.get(4)?,
                        paper_stock: r.get(5)?,
                        has_edit: r.get(6)?,
                        keywords,
                    },
                ))
            })?;
            for vr in vrows {
                let (img_id, v) = vr?;
                variants_by_img.entry(img_id).or_default().push(v);
            }
        }

        let mut istmt = conn.prepare(
            "SELECT id, file_name, path, file_kind, file_size,
                    capture_time_iso, imported_at_ms, added_at_ms,
                    camera_make, camera_model, lens_model, iso, aperture_label,
                    trashed != 0, offline != 0, described != 0
             FROM images
             WHERE trashed = ?1 AND removed = 0",
        )?;
        let irows = istmt.query_map(params![i32::from(only_trashed)], |r| {
            Ok(CandidateImageRow {
                image_uuid: r.get(0)?,
                file_name: r.get(1)?,
                path: r.get(2)?,
                file_kind: ImageFileKind::from_str_lossy(&r.get::<_, String>(3)?),
                file_size: r.get::<_, i64>(4)?.max(0) as u64,
                capture_time_iso: r.get(5)?,
                imported_at_ms: r.get(6)?,
                added_at_ms: r.get(7)?,
                camera_make: r.get(8)?,
                camera_model: r.get(9)?,
                lens_model: r.get(10)?,
                iso: r.get(11)?,
                aperture_label: r.get(12)?,
                trashed: r.get(13)?,
                offline: r.get(14)?,
                described: r.get(15)?,
                variants: Vec::new(),
            })
        })?;

        let mut out = Vec::new();
        for res in irows {
            let mut row = res?;
            if let Some(ref set) = allowed_album_ids {
                if !set.contains(&row.image_uuid) {
                    continue;
                }
            }
            if let Some((ref prefix, recursive)) = folder_prefix {
                let parent_norm = Path::new(&row.path)
                    .parent()
                    .map(normalize_path_key)
                    .unwrap_or_default();
                if recursive {
                    let slash = format!("{prefix}\\");
                    if parent_norm != *prefix && !parent_norm.starts_with(&slash) {
                        continue;
                    }
                } else if parent_norm != *prefix {
                    continue;
                }
            }
            row.variants = variants_by_img.remove(&row.image_uuid).unwrap_or_default();
            out.push(row);
        }
        Ok(out)
    }

    fn browser_predicates(&self, tx: &Connection, scope: &str, q: &ExtendedImageQuery)
        -> Result<BrowserFilterSql, BrowserPageError> {
        use rusqlite::types::Value;
        let trash = scope == COL_TRASH;
        let mut filter = BrowserFilterSql {
            predicates: vec![format!("i.removed=0 AND i.trashed={}", i32::from(trash))],
            values: Vec::new(),
        };
        if q.min_rating > 0 {
            let p = filter.bind(i64::from(q.min_rating));
            filter.predicates.push(format!("v.rating >= {p}"));
        }
        filter.in_list("v.rating", q.ratings.iter().map(|r| Value::Integer(i64::from(*r))));
        filter.in_list("v.color_tag", q.color_labels.iter().map(|c| Value::Integer(i64::from(colour_to_index(*c)))));
        filter.strings("COALESCE(i.camera_model,'Unknown') COLLATE NOCASE", &q.camera_models);
        filter.strings("COALESCE(i.lens_model,'Unknown') COLLATE NOCASE", &q.lens_models);
        filter.strings("v.film_stock COLLATE NOCASE", &q.film_stocks);
        filter.strings("v.paper_stock COLLATE NOCASE", &q.paper_stocks);
        filter.in_list("i.iso", q.iso_values.iter().map(|n| Value::Integer(i64::from(*n))));
        filter.in_list("i.file_kind", q.file_kinds.iter().map(|k| Value::Text(k.as_str().into())));
        filter.strings("substr(i.capture_time_iso,1,4)", &q.years);
        filter.strings("substr(i.capture_time_iso,1,7)", &q.months);
        filter.strings("substr(i.capture_time_iso,1,10)", &q.days);
        for (op, bound) in [(">=", &q.captured_from), ("<", &q.captured_to)] {
            if let Some(bound) = bound {
                let p = filter.bind(bound.clone());
                filter.predicates.push(format!("i.capture_time_iso {op} {p}"));
            }
        }
        if q.developed_only { filter.predicates.push("v.has_edit!=0".into()); }
        if !q.text.trim().is_empty() {
            let p = filter.bind(q.text.trim().to_lowercase());
            // Legacy free text is original-level: a matching sibling keyword or film
            // qualifies the picture. Variant filters still apply to the displayed cell.
            filter.predicates.push(format!("(instr(spk_fold(i.file_name),{p})>0 OR
              instr(spk_fold(i.camera_model),{p})>0 OR instr(spk_fold(i.lens_model),{p})>0 OR
              EXISTS(SELECT 1 FROM variants w WHERE w.image_id=i.id AND
                (instr(spk_fold(w.film_stock),{p})>0 OR EXISTS(
                   SELECT 1 FROM json_each(CASE WHEN json_valid(w.keywords_json)
                     THEN w.keywords_json ELSE '[]' END) j
                   WHERE j.type='text' AND instr(spk_fold(j.value),{p})>0))))"));
        }
        if filter.values.len() > 2048 {
            return Err(CatalogError::InvalidParam("Too many browser filter terms".into()).into());
        }
        let mut folder: Option<(String, bool)> = None;
        match scope {
            COL_ALL_IMAGES | COL_TRASH => {}
            COL_RECENT_IMPORTS => {
                let v = filter.bind(COL_RECENT_IMPORTS.to_owned());
                filter.predicates.push(format!(
                    "i.id IN (SELECT ci.image_id FROM collection_images ci JOIN collections c
                     ON c.id=ci.collection_id WHERE c.parent_id={v})"
                ));
            }
            COL_SESSION_CAPTURE | COL_SESSION_SELECTS | COL_SESSION_OUTPUT => {
                let name = match scope { COL_SESSION_CAPTURE => "Capture", COL_SESSION_SELECTS => "Selects", _ => "Output" };
                folder = Some((normalize_path_key(&self.root_path.join(name)), q.include_subfolders));
            }
            s if s.starts_with("folder:") => {
                folder = Some((normalize_path_key(Path::new(&s[7..])), q.include_subfolders));
            }
            s if s.starts_with("volume:") => {
                folder = Some((normalize_path_key(Path::new(&s[7..])), true));
            }
            id => {
                let stored: Option<(String, Option<String>)> = tx.query_row(
                    "SELECT kind,folder_path FROM collections WHERE id=?1", [id],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                ).optional()?;
                match stored {
                    None => return Err(CatalogError::NotFound(format!("No collection '{id}'")).into()),
                    Some((kind, Some(path))) if kind=="folder" => {
                        folder = Some((normalize_path_key(Path::new(&path)), q.include_subfolders));
                    }
                    Some(_) => {
                        let v = filter.bind(id.to_owned());
                        filter.predicates.push(format!(
                            "i.id IN (SELECT ci.image_id FROM collection_images ci WHERE ci.collection_id={v})"
                        ));
                    }
                }
            }
        }
        if let Some((path, recursive)) = folder {
            if path.is_empty() { return Err(BrowserPageError::UnsupportedQuery); }
            // A directory boundary, not LIKE; '%' and '_' are legal characters in Windows
            // folder names. SQLite length()/substr() both count Unicode codepoints.
            let prefix = filter.bind(format!("{path}\\"));
            filter.predicates.push(format!("substr(i.norm_path,1,length({prefix}))={prefix}"));
            if !recursive {
                filter.predicates.push(format!("instr(substr(i.norm_path,length({prefix})+1),char(92))=0"));
            }
        }

        Ok(filter)
    }

    /// Full-scope leave-one-out counts for the five navigable variant dimensions.
    /// Return grouped values only, never materialize pictures, edits, or thumbnails.
    pub fn browse_facet_counts(&self, collection: Option<&str>, q: &ExtendedImageQuery)
        -> Result<BrowserFacetCounts, BrowserPageError> {
        if !browser_page_supported(collection,q) { return Err(BrowserPageError::UnsupportedQuery); }
        let scope=collection.filter(|s| !s.is_empty()).unwrap_or(COL_ALL_IMAGES);
        let mut conn=self.conn.lock();
        let tx=conn.transaction()?;
        let grouped=|dim: usize, col: &str| -> Result<Vec<(String,usize)>,BrowserPageError> {
            let mut test=q.clone();
            match dim { 0=>{test.min_rating=0; test.ratings.clear()}, 1=>test.color_labels.clear(),
                2=>test.camera_models.clear(), 3=>test.lens_models.clear(), 4=>test.film_stocks.clear(), _=>unreachable!() }
            let f=self.browser_predicates(&tx,scope,&test)?;
            let sql=format!("SELECT CAST({col} AS TEXT),COUNT(*) FROM images i JOIN variants v ON v.image_id=i.id
                WHERE {} GROUP BY {col} ORDER BY COUNT(*) DESC, {col}", f.predicates.join(" AND "));
            let mut stmt=tx.prepare(&sql)?;
            let rows=stmt.query_map(rusqlite::params_from_iter(f.values.iter()),|r| Ok((r.get(0)?,r.get(1)?)))?;
            Ok(rows.collect::<Result<Vec<_>,_>>()?)
        };
        let ratings=grouped(0,"v.rating")?;
        let mut min_rating_counts=[0;6];
        let mut total=0;
        for (rating,count) in ratings {
            let Ok(r)=rating.parse::<u8>() else {continue;};
            for n in &mut min_rating_counts[..=usize::from(r.min(5))] { *n+=count; }
            if r>=q.min_rating && (q.ratings.is_empty() || q.ratings.contains(&r)) { total+=count; }
        }
        let mut colors=[0usize;8];
        for (id,count) in grouped(1,"v.color_tag")? {
            if let Ok(i)=id.parse::<usize>() { if let Some(c)=colors.get_mut(i) {*c=count;} }
        }
        fn with_selected(mut values:Vec<(String,usize)>,selected:&[String])->Vec<(String,usize)>{
            for value in selected { if !values.iter().any(|(v,_)| v==value){values.push((value.clone(),0));} }
            values
        }
        let result=BrowserFacetCounts{total,min_rating_counts,colors,
            cameras:with_selected(grouped(2,"COALESCE(i.camera_model,'Unknown')")?,&q.camera_models),
            lenses:with_selected(grouped(3,"COALESCE(i.lens_model,'Unknown')")?,&q.lens_models),
            films:with_selected(grouped(4,"v.film_stock")?,&q.film_stocks)};
        tx.commit()?;
        Ok(result)
    }

    /// Reads a strictly bounded page of actual variant rows. LIMIT+1 is used only
    /// to detect a next page. No Rust-side catalog-wide candidate list, OFFSET or
    /// long-lived transaction. Exact counts, if requested on the first page,
    /// may scan all matches; text and unindexed sorts may scan/sort within SQLite.
    /// A stale cursor is explicit, never silently interpreted in a different view.
    pub fn browse_page(
        &self, collection: Option<&str>, q: &ExtendedImageQuery, after: Option<&BrowserCursor>,
        limit: usize, count_on_first_page: bool,
    ) -> Result<BrowserPage, BrowserPageError> {
        use rusqlite::{params_from_iter, types::Value};
        if !browser_page_supported(collection, q) { return Err(BrowserPageError::UnsupportedQuery); }
        if !(1..=MAX_BROWSER_PAGE_ROWS).contains(&limit) {
            return Err(CatalogError::InvalidParam(format!("Page size must be 1..={MAX_BROWSER_PAGE_ROWS}")).into());
        }
        let scope = collection.filter(|c| !c.is_empty()).unwrap_or(COL_ALL_IMAGES);
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        // total_changes observes this connection; data_version observes other connections.
        let dv: i64 = tx.query_row("PRAGMA main.data_version", [], |r| r.get(0))?;
        let changes: i64 = tx.query_row("SELECT total_changes()", [], |r| r.get(0))?;
        let revision = (dv, changes);
        if let Some(c) = after {
            if c.instance != self.paging_instance || c.revision != revision || &c.query != q || c.collection != scope {
                return Err(BrowserPageError::StaleCursor);
            }
        }

        let mut filter = self.browser_predicates(&tx, scope, q)?;
        // CROSS JOIN keeps the image major order (and the default capture-date index);
        // variants stay adjacent and in promotion order even when image order descends.
        let from = "FROM images i CROSS JOIN variants v ON v.image_id=i.id";
        let where_sql = filter.predicates.join(" AND ");
        let counts = if let Some(c) = after { c.counts }
        else if count_on_first_page {
            Some(tx.query_row(
                &format!("SELECT count(*), count(DISTINCT i.id) {from} WHERE {where_sql}"),
                params_from_iter(filter.values.iter()), |r| Ok(BrowserCounts { rows:r.get(0)?, originals:r.get(1)? }),
            )?)
        } else { None };
        let sort = match q.sort_by {
            ImageSortBy::CaptureDate => "COALESCE(i.capture_time_iso,'')",
            ImageSortBy::ImportDate => "i.imported_at_ms",
            ImageSortBy::AddedDate => "i.added_at_ms",
            ImageSortBy::FileSize => "i.file_size",
            ImageSortBy::FileName => "spk_fold(i.file_name)",
            ImageSortBy::Rating => "(SELECT v0.rating FROM variants v0 WHERE v0.image_id=i.id ORDER BY v0.position,v0.id LIMIT 1)",
        };
        let dir = if q.descending { "DESC" } else { "ASC" };
        if let Some(c) = after {
            let k = filter.bind(c.sort_key.clone()); let n = filter.bind(c.file_name.clone());
            let i = filter.bind(c.image_id.clone()); let p = filter.bind(c.position);
            let v = filter.bind(c.variant_id.clone());
            let tuple = format!("({sort}, i.file_name, i.id)");
            let bind = format!("({k}, {n}, {i})");
            let op = if q.descending { "<=" } else { ">=" };
            filter.predicates.push(format!("{tuple} {op} {bind} AND ({tuple} != {bind} OR (v.position,v.id)>({p},{v}))"));
        }
        let lim = filter.bind((limit+1) as i64);
        let sql = format!("SELECT i.id,v.id,v.position,i.file_name,i.path,v.rating,v.color_tag,
              i.capture_time_iso,i.camera_model,i.lens_model,i.trashed,i.offline,v.film_stock,v.paper_stock,{sort},
              EXISTS(SELECT 1 FROM variants w WHERE w.image_id=i.id LIMIT 1 OFFSET 1),
              (SELECT count(*) FROM variants w WHERE w.image_id=i.id AND (w.position,w.id)<=(v.position,v.id))
              {from} WHERE {} ORDER BY {sort} {dir},i.file_name {dir},i.id {dir},v.position ASC,v.id ASC
              LIMIT {lim}", filter.predicates.join(" AND "));
        let (mut chunk, fetch_vm_steps) = {
            let mut stmt = tx.prepare(&sql)?;
            let iter = stmt.query_map(params_from_iter(filter.values.iter()), |r| {
                let image_id: String = r.get(0)?; let variant_id: String = r.get(1)?;
                let multiple: bool = r.get(15)?;
                let id = if multiple { format!("{image_id}#{variant_id}") } else { image_id.clone() };
                let key = BrowserRowKey { source_id:self.source_id.clone(), image_id, variant_id };
                let record = ImageRecord {
                    id, source_id:self.source_id.clone(), variant_index:r.get(16)?,file_name:r.get(3)?,path:r.get(4)?,
                    rating:r.get::<_,i32>(5)?.clamp(0,5) as u8,color_label:index_to_colour(r.get(6)?),
                    capture_time_iso:r.get(7)?,camera_model:r.get(8)?,lens_model:r.get(9)?,trashed:r.get(10)?,
                    offline:r.get(11)?,film_stock:r.get(12)?,paper_stock:r.get(13)?,
                };
                Ok((BrowserRow { key, record }, r.get::<_,Value>(14)?, r.get::<_,i64>(2)?))
            })?;
            let chunk = iter.collect::<Result<Vec<_>, _>>()?;
            (chunk, stmt.get_status(rusqlite::StatementStatus::VmStep))
        };
        tx.commit()?; drop(conn);
        let more = chunk.len() > limit; chunk.truncate(limit);
        let next = if more {
            let (row,sort_key,position) = chunk.last().expect("positive page limit");
            Some(BrowserCursor { instance:self.paging_instance,revision,query:q.clone(),collection:scope.to_owned(),sort_key:sort_key.clone(),
                file_name:row.record.file_name.clone(),image_id:row.key.image_id.clone(),position:*position,
                variant_id:row.key.variant_id.clone(), counts })
        } else { None };
        let mut offline = HashMap::new();
        let rows = chunk.into_iter().map(|(mut row,_,_)| {
            if !row.record.offline {
                row.record.offline = *offline.entry(row.record.path.clone()).or_insert_with(|| !Path::new(&row.record.path).exists());
            }
            row
        }).collect();
        Ok(BrowserPage { rows, next, counts, fetch_vm_steps })
    }

    /// Queries paginated variant cells (`ImageRecord`s, 1 per matching variant as in PRD-G `MacImage`)
    /// matching `query`, returning `(records_page, total_matching_images)`.
    pub fn query_images_extended(
        &self,
        collection_id: Option<&str>,
        query: &ExtendedImageQuery,
        offset: usize,
        limit: usize,
    ) -> Result<(Vec<ImageRecord>, usize), CatalogError> {
        let mut candidates =
            self.load_scope_candidates(collection_id, query.include_subfolders)?;
        candidates.retain(|img| matches_query(img, query, None));

        // Sort matching images
        candidates.sort_by(|a, b| {
            let ord = match query.sort_by {
                ImageSortBy::CaptureDate => a
                    .capture_time_iso
                    .as_deref()
                    .unwrap_or("")
                    .cmp(b.capture_time_iso.as_deref().unwrap_or(""))
                    .then_with(|| a.file_name.cmp(&b.file_name)),
                ImageSortBy::ImportDate => a
                    .imported_at_ms
                    .cmp(&b.imported_at_ms)
                    .then_with(|| a.file_name.cmp(&b.file_name)),
                ImageSortBy::AddedDate => a
                    .added_at_ms
                    .cmp(&b.added_at_ms)
                    .then_with(|| a.file_name.cmp(&b.file_name)),
                ImageSortBy::FileName => a
                    .file_name
                    .to_lowercase()
                    .cmp(&b.file_name.to_lowercase()),
                ImageSortBy::Rating => {
                    let ra = a.variants.first().map(|v| v.rating).unwrap_or(0);
                    let rb = b.variants.first().map(|v| v.rating).unwrap_or(0);
                    ra.cmp(&rb).then_with(|| a.file_name.cmp(&b.file_name))
                }
                ImageSortBy::FileSize => a
                    .file_size
                    .cmp(&b.file_size)
                    .then_with(|| a.file_name.cmp(&b.file_name)),
            };
            if query.descending {
                ord.reverse()
            } else {
                ord
            }
        });

        let total_images = candidates.len();
        let mut matching_refs: Vec<(&CandidateImageRow, usize, usize)> =
            Vec::with_capacity(total_images);
        for img in &candidates {
            let var_count = img.variants.len();
            for (idx, var) in img.variants.iter().enumerate() {
                if variant_matches_query(var, query, None) {
                    matching_refs.push((img, idx, var_count));
                }
            }
        }

        if limit == 0 || offset >= matching_refs.len() {
            return Ok((Vec::new(), total_images));
        }
        let end = (offset + limit).min(matching_refs.len());
        let page_slice = &matching_refs[offset..end];

        // Probe Win32 `Path::exists()` ONLY for the paginated slice (and deduplicate across multi-variant images).
        let mut offline_cache: HashMap<&str, bool> = HashMap::with_capacity(page_slice.len());
        let mut page = Vec::with_capacity(page_slice.len());
        for &(img, idx, var_count) in page_slice {
            let var = &img.variants[idx];
            let live_offline = if img.offline {
                true
            } else {
                *offline_cache
                    .entry(img.path.as_str())
                    .or_insert_with(|| !Path::new(&img.path).exists())
            };
            let record_id = if var_count > 1 {
                format!("{}#{}", img.image_uuid, var.variant_uuid)
            } else {
                img.image_uuid.clone()
            };
            page.push(ImageRecord {
                id: record_id,
                source_id: self.source_id.clone(),
                variant_index: (idx as u32) + 1,
                file_name: img.file_name.clone(),
                path: img.path.clone(),
                rating: var.rating,
                color_label: var.color_label,
                capture_time_iso: img.capture_time_iso.clone(),
                camera_model: img.camera_model.clone(),
                lens_model: img.lens_model.clone(),
                trashed: img.trashed,
                offline: live_offline,
                film_stock: var.film_stock.clone(),
                paper_stock: var.paper_stock.clone(),
            });
        }

        Ok((page, total_images))
    }

    /// Computes leave-one-out `MacFacets` counts across `collection_id` for `query`.
    pub fn compute_facets(
        &self,
        collection_id: Option<&str>,
        query: &ExtendedImageQuery,
    ) -> Result<MacFacets, CatalogError> {
        let candidates = self.load_scope_candidates(collection_id, query.include_subfolders)?;
        let mut facets = MacFacets::default();

        // Total matching all filters
        for img in &candidates {
            if matches_query(img, query, None) {
                facets.total += 1;
                if !img.described {
                    facets.undescribed += 1;
                }
            }
        }

        // 1. Ratings (leave out Rating dimension)
        for r in 0..=5u8 {
            let mut cnt = 0usize;
            for img in &candidates {
                if matches_query(img, query, Some(FacetDim::Rating))
                    && img
                        .variants
                        .iter()
                        .any(|v| v.rating == r && variant_matches_query(v, query, Some(FacetDim::Rating)))
                {
                    cnt += 1;
                }
            }
            facets.ratings.insert(r, cnt);
        }

        // 2. Colour Labels (leave out ColourLabel dimension)
        for c in [
            ColourLabel::None,
            ColourLabel::Red,
            ColourLabel::Orange,
            ColourLabel::Yellow,
            ColourLabel::Green,
            ColourLabel::Blue,
            ColourLabel::Pink,
            ColourLabel::Purple,
        ] {
            let mut cnt = 0usize;
            for img in &candidates {
                if matches_query(img, query, Some(FacetDim::Colour))
                    && img.variants.iter().any(|v| {
                        v.color_label == c
                            && variant_matches_query(v, query, Some(FacetDim::Colour))
                    })
                {
                    cnt += 1;
                }
            }
            facets.color_labels.insert(colour_to_name(c).to_owned(), cnt);
        }

        // 3. Camera models & makes
        let mut cam_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Camera)) {
                let model = img
                    .camera_model
                    .clone()
                    .unwrap_or_else(|| "Unknown".to_owned());
                *cam_map.entry(model.clone()).or_insert(0) += 1;
                if let Some(ref mk) = img.camera_make {
                    facets.camera_makes.entry(model).or_insert_with(|| mk.clone());
                }
            }
        }
        facets.cameras = to_sorted_facet_vec(cam_map);

        // 4. Lenses
        let mut lens_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Lens)) {
                let lens = img
                    .lens_model
                    .clone()
                    .unwrap_or_else(|| "Unknown".to_owned());
                *lens_map.entry(lens).or_insert(0) += 1;
            }
        }
        facets.lenses = to_sorted_facet_vec(lens_map);

        // 5. ISO
        let mut iso_map: BTreeMap<u32, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Iso)) {
                if let Some(iso) = img.iso {
                    *iso_map.entry(iso).or_insert(0) += 1;
                }
            }
        }
        facets.isos = iso_map
            .into_iter()
            .map(|(value, count)| FacetU32Count { value, count })
            .collect();

        // 6. Apertures
        let mut ap_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Aperture)) {
                if let Some(ref ap) = img.aperture_label {
                    *ap_map.entry(ap.clone()).or_insert(0) += 1;
                }
            }
        }
        facets.apertures = ap_map
            .into_iter()
            .map(|(value, count)| FacetCount { value, count })
            .collect();

        // 7. Film & Paper stocks
        let mut film_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::FilmStock)) {
                let mut seen = HashSet::new();
                for v in &img.variants {
                    if variant_matches_query(v, query, Some(FacetDim::FilmStock))
                        && seen.insert(v.film_stock.clone())
                    {
                        *film_map.entry(v.film_stock.clone()).or_insert(0) += 1;
                    }
                }
            }
        }
        facets.film_stocks = to_sorted_facet_vec(film_map);

        let mut paper_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::PaperStock)) {
                let mut seen = HashSet::new();
                for v in &img.variants {
                    if let Some(ref ps) = v.paper_stock {
                        if variant_matches_query(v, query, Some(FacetDim::PaperStock))
                            && seen.insert(ps.clone())
                        {
                            *paper_map.entry(ps.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        facets.paper_stocks = to_sorted_facet_vec(paper_map);

        // 8. File kinds
        let mut kind_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::FileKind)) {
                *kind_map
                    .entry(img.file_kind.as_str().to_owned())
                    .or_insert(0) += 1;
            }
        }
        facets.file_kinds = to_sorted_facet_vec(kind_map);

        // 9. Capture Date (Years, Months, Days, Undated)
        let mut yr_map: BTreeMap<String, usize> = BTreeMap::new();
        let mut mo_map: BTreeMap<String, usize> = BTreeMap::new();
        let mut dy_map: BTreeMap<String, usize> = BTreeMap::new();
        let mut undated = 0usize;
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Date)) {
                match img.capture_time_iso.as_deref() {
                    Some(ts) if ts.len() >= 10 => {
                        *yr_map.entry(ts[0..4].to_owned()).or_insert(0) += 1;
                        *mo_map.entry(ts[0..7].to_owned()).or_insert(0) += 1;
                        *dy_map.entry(ts[0..10].to_owned()).or_insert(0) += 1;
                    }
                    _ => undated += 1,
                }
            }
        }
        facets.years = yr_map
            .into_iter()
            .rev()
            .map(|(value, count)| FacetCount { value, count })
            .collect();
        facets.months = mo_map
            .into_iter()
            .rev()
            .map(|(value, count)| FacetCount { value, count })
            .collect();
        facets.days = dy_map
            .into_iter()
            .rev()
            .map(|(value, count)| FacetCount { value, count })
            .collect();
        facets.undated = undated;

        // 10. Keywords & Developed
        let mut kw_map: BTreeMap<String, usize> = BTreeMap::new();
        for img in &candidates {
            if matches_query(img, query, Some(FacetDim::Keyword)) {
                let mut seen = HashSet::new();
                for v in &img.variants {
                    for kw in &v.keywords {
                        if seen.insert(kw.clone()) {
                            *kw_map.entry(kw.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
            if matches_query(img, query, Some(FacetDim::Developed))
                && img.variants.iter().any(|v| v.has_edit)
            {
                facets.developed += 1;
            }
        }
        facets.keywords = to_sorted_facet_vec(kw_map);

        Ok(facets)
    }

    /// Internal batch access to the underlying SQLite connection for Capture One mirror sync & migration.
    pub(crate) fn with_raw_conn<T>(
        &self,
        f: impl FnOnce(&mut Connection) -> Result<T, CatalogError>,
    ) -> Result<T, CatalogError> {
        let mut guard = self.conn.lock();
        f(&mut guard)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FacetDim {
    Rating,
    Colour,
    Camera,
    Lens,
    Iso,
    Aperture,
    FilmStock,
    PaperStock,
    FileKind,
    Date,
    Keyword,
    Developed,
}

fn variant_matches_query(
    v: &CandidateVariantRow,
    q: &ExtendedImageQuery,
    skip: Option<FacetDim>,
) -> bool {
    if skip != Some(FacetDim::Rating) {
        if v.rating < q.min_rating {
            return false;
        }
        if !q.ratings.is_empty() && !q.ratings.contains(&v.rating) {
            return false;
        }
    }
    if skip != Some(FacetDim::Colour)
        && !q.color_labels.is_empty()
        && !q.color_labels.contains(&v.color_label)
    {
        return false;
    }
    if skip != Some(FacetDim::FilmStock)
        && !q.film_stocks.is_empty()
        && !q
            .film_stocks
            .iter()
            .any(|s| s.eq_ignore_ascii_case(&v.film_stock))
    {
        return false;
    }
    if skip != Some(FacetDim::PaperStock) && !q.paper_stocks.is_empty() {
        let Some(ref ps) = v.paper_stock else {
            return false;
        };
        if !q.paper_stocks.iter().any(|s| s.eq_ignore_ascii_case(ps)) {
            return false;
        }
    }
    if skip != Some(FacetDim::Keyword)
        && !q.keywords.is_empty()
        && !q
            .keywords
            .iter()
            .any(|kw| v.keywords.iter().any(|vk| vk.eq_ignore_ascii_case(kw)))
    {
        return false;
    }
    if skip != Some(FacetDim::Developed) && q.developed_only && !v.has_edit {
        return false;
    }
    true
}

fn matches_query(
    img: &CandidateImageRow,
    q: &ExtendedImageQuery,
    skip: Option<FacetDim>,
) -> bool {
    if !q.text.trim().is_empty() {
        let needle = q.text.trim().to_lowercase();
        let in_name = img.file_name.to_lowercase().contains(&needle);
        let in_cam = img
            .camera_model
            .as_deref()
            .is_some_and(|c| c.to_lowercase().contains(&needle));
        let in_lens = img
            .lens_model
            .as_deref()
            .is_some_and(|l| l.to_lowercase().contains(&needle));
        let in_var = img.variants.iter().any(|v| {
            v.film_stock.to_lowercase().contains(&needle)
                || v.keywords.iter().any(|k| k.to_lowercase().contains(&needle))
        });
        if !(in_name || in_cam || in_lens || in_var) {
            return false;
        }
    }

    if skip != Some(FacetDim::Camera) && !q.camera_models.is_empty() {
        let model = img.camera_model.as_deref().unwrap_or("Unknown");
        if !q.camera_models.iter().any(|c| c.eq_ignore_ascii_case(model)) {
            return false;
        }
    }

    if skip != Some(FacetDim::Lens) && !q.lens_models.is_empty() {
        let lens = img.lens_model.as_deref().unwrap_or("Unknown");
        if !q.lens_models.iter().any(|l| l.eq_ignore_ascii_case(lens)) {
            return false;
        }
    }

    if skip != Some(FacetDim::Iso) && !q.iso_values.is_empty() {
        let Some(iso) = img.iso else {
            return false;
        };
        if !q.iso_values.contains(&iso) {
            return false;
        }
    }

    if skip != Some(FacetDim::Aperture) && !q.apertures.is_empty() {
        let Some(ref ap) = img.aperture_label else {
            return false;
        };
        let norm_ap = ap.trim_start_matches("f/");
        if !q.apertures.iter().any(|a| {
            a.eq_ignore_ascii_case(ap) || a.trim_start_matches("f/").eq_ignore_ascii_case(norm_ap)
        }) {
            return false;
        }
    }

    if skip != Some(FacetDim::FileKind)
        && !q.file_kinds.is_empty()
        && !q.file_kinds.contains(&img.file_kind)
    {
        return false;
    }

    if skip != Some(FacetDim::Date) {
        if let Some(ref from) = q.captured_from {
            let Some(ref ts) = img.capture_time_iso else {
                return false;
            };
            if ts.as_str() < from.as_str() {
                return false;
            }
        }
        if let Some(ref to) = q.captured_to {
            let Some(ref ts) = img.capture_time_iso else {
                return false;
            };
            if ts.as_str() >= to.as_str() {
                return false;
            }
        }
        if !q.years.is_empty() {
            let Some(ref ts) = img.capture_time_iso else {
                return false;
            };
            if ts.len() < 4 || !q.years.iter().any(|y| y == &ts[0..4]) {
                return false;
            }
        }
        if !q.months.is_empty() {
            let Some(ref ts) = img.capture_time_iso else {
                return false;
            };
            if ts.len() < 7 || !q.months.iter().any(|m| m == &ts[0..7]) {
                return false;
            }
        }
        if !q.days.is_empty() {
            let Some(ref ts) = img.capture_time_iso else {
                return false;
            };
            if ts.len() < 10 || !q.days.iter().any(|d| d == &ts[0..10]) {
                return false;
            }
        }
    }

    if img.variants.is_empty() {
        return false;
    }
    img.variants.iter().any(|v| variant_matches_query(v, q, skip))
}

fn to_sorted_facet_vec(map: BTreeMap<String, usize>) -> Vec<FacetCount> {
    let mut v: Vec<FacetCount> = map
        .into_iter()
        .map(|(value, count)| FacetCount { value, count })
        .collect();
    v.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.value.cmp(&b.value)));
    v
}

/// Splits `"<image_id>#<variant_id>"` into `(image_id, Some(variant_id))` or `(image_id, None)`.
pub fn split_image_and_variant(raw: &str) -> (&str, Option<&str>) {
    match raw.split_once('#') {
        Some((img, var)) if !var.is_empty() => (img, Some(var)),
        Some((img, _)) => (img, None),
        None => (raw, None),
    }
}

/// Splits `"<source_id>/<image_id>[#<variant_id>]"` into `(Some(source_id), rest)` or `(None, raw)`.
pub fn split_source_and_image(raw: &str) -> (Option<&str>, &str) {
    match raw.split_once('/') {
        Some((src, rest)) if !src.is_empty() && !rest.is_empty() => (Some(src), rest),
        _ => (None, raw),
    }
}

fn resolve_variant_id(
    conn: &Connection,
    image_id: &str,
    variant_opt: Option<&str>,
) -> Result<String, CatalogError> {
    match variant_opt {
        Some(vid) => conn
            .query_row(
                "SELECT id FROM variants WHERE image_id = ?1 AND id = ?2",
                params![image_id, vid],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .ok_or_else(|| CatalogError::NotFound(format!("Variant '{vid}' on '{image_id}'"))),
        None => conn
            .query_row(
                "SELECT id FROM variants WHERE image_id = ?1 ORDER BY position ASC LIMIT 1",
                params![image_id],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .ok_or_else(|| CatalogError::NotFound(format!("No picture '{image_id}'"))),
    }
}

fn extract_volume_label(path: &Path) -> String {
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => return format!("{}\\", p.as_os_str().to_string_lossy()),
            Component::RootDir => return "/".to_owned(),
            _ => break,
        }
    }
    "/".to_owned()
}

pub fn collect_supported_files(
    dir: &Path,
    recursive: bool,
    skip_dir_names: &[&str],
    out: &mut Vec<PathBuf>,
) -> Result<(), std::io::Error> {
    if !dir.is_dir() {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .collect();
    entries.sort();

    for path in entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if fname.to_ascii_lowercase().ends_with(".spkcatalog")
                || fname.to_ascii_lowercase().ends_with(".cocatalog")
                || skip_dir_names
                    .iter()
                    .any(|sk| sk.eq_ignore_ascii_case(fname))
            {
                continue;
            }
            if recursive {
                collect_supported_files(&path, true, skip_dir_names, out)?;
            }
        } else if ImageFileKind::classify_path(&path).is_some() {
            out.push(path);
        }
    }
    Ok(())
}

/// Persisted `sources.json` entry (`CatalogSourcesStore.readRegistry`, `MAC-LIBRARY-DATA.md` §2g).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PersistedSourceEntry {
    pub id: String,
    pub name: String,
    pub kind: SourceKind,
    pub root_path: PathBuf,
    pub db_path: PathBuf,
    pub read_only: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PersistedSourcesManifest {
    pub version: u32,
    pub selected_source_id: Option<String>,
    pub sources: Vec<PersistedSourceEntry>,
}
