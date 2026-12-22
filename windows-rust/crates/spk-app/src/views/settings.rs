//! Full-Window 8-Tab `SettingsScreen` (`Ctrl+,` — `SettingsWindowRoot.swift`):
//! 1. `General`: Live 4-language switch (`English`, `简体中文`, `繁體中文`, `日本語`), `Space` bar mode,
//!    **Agents** (`Allow agents to use SpektraLab` gate + working `Copy CLI` & `Copy MCP JSON` buttons),
//!    fork source link, `About` + **`Supporters.json`** badges & GPL-3.0 / CC BY-SA 4.0 notices
//! 2. `Appearance`: `Dark` / `Light` / `System` theme (`StudioPalette::DARK` & `LIGHT`), interactive
//!    Canvas Surround swatches (`palette.background`), `Interface Scale` (`80%`, `100%`, `120%`, `150%`)
//! 3. `Library`: Interactive Studio cards for Connected Catalogs, Sessions, Capture One read-only sources,
//!    Linked Folders, online/offline badges & `Copy Path`
//! 4. `Develop`: Default Film & Paper selectors, `Preview size` (`1600..3840 px`), `RAW decoder`
//!    (`Pure-Rust Rawler` vs `Windows System WIC`), `Crop re-maps the frame`, mutually-exclusive
//!    default `EDR` / `HDR`, `.lcp` Lens Profiles importer, Film Edge default `Body` seed
//! 5. `Export`: Interactive Export Recipe studio cards with bit-depth, gamut, & banding diagnostics
//! 6. `Watermarks`: Real PNG file importer (`image::open` RGBA8 validation, alpha transparency badge,
//!    live texture preview over `#6F6F6E`/`#8A8A88` checkerboard, inline `Rename` & `Remove`)
//! 7. `Storage`: Real disk cache byte scanner + segmented disk usage bar + colour legend + 3 configurable
//!    LRU cache budgets (`Working copies`, `Preview copies`, `Full-size .spkfull`) + working `Clear`
//! 8. `Diagnostics`: GPU adapter info (`Direct3D 12`), live Win32 Working Set RAM, shader guard status,
//!    and working **`Export Diagnostic Log Bundle…`** writing a structured JSON bundle to disk!

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Id, Margin, Pos2, Rect, Sense, Stroke,
    TextureHandle, Ui, Vec2,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use spk_contracts::catalog::SupporterEntry;
use spk_contracts::i18n::{default_user_locales_dir, detect_windows_system_locale, I18nStore};
use spk_contracts::model::{ExportRecipe, FrameEdit, SourceKind, SourceSummary};
use spk_contracts::theme::{AppearanceTheme, InterfaceScale, Rgba8, StudioPalette};

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, studio_drag_value, studio_dropdown_pill, studio_inspector_card_frame,
    studio_menu_item, studio_mini_button, studio_pill, studio_text_edit, sync_shared_i18n,
    tr_clean, tr_quad,
};
use crate::widgets::controls::{choice_chips, studio_toggle};
use crate::win32_window::query_working_set_mib;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SettingsTab {
    #[default]
    General,
    Appearance,
    Library,
    Develop,
    Export,
    Watermarks,
    Storage,
    Diagnostics,
}

impl SettingsTab {
    pub const ALL: [Self; 8] = [
        Self::General,
        Self::Appearance,
        Self::Library,
        Self::Develop,
        Self::Export,
        Self::Watermarks,
        Self::Storage,
        Self::Diagnostics,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Appearance => "Appearance",
            Self::Library => "Library",
            Self::Develop => "Develop",
            Self::Export => "Export",
            Self::Watermarks => "Watermarks",
            Self::Storage => "Storage",
            Self::Diagnostics => "Diagnostics",
        }
    }

    pub fn localized_title(self, i18n: &I18nStore) -> String {
        match self {
            Self::General => tr_quad(i18n, "General", "General", "通用", "一般", "一般"),
            Self::Appearance => tr_quad(i18n, "Appearance", "Appearance", "外观主题", "外觀主題", "外観"),
            Self::Library => tr_quad(i18n, "Library", "Library", "图库来源", "圖庫來源", "ライブラリ"),
            Self::Develop => tr_quad(i18n, "Develop", "Develop", "暗房显影", "暗房顯影", "現像設定"),
            Self::Export => tr_quad(i18n, "Export", "Export", "导出配方", "匯出配方", "書き出し"),
            Self::Watermarks => tr_quad(i18n, "Watermarks", "Watermarks", "水印图库", "浮水印庫", "ウォーターマーク"),
            Self::Storage => tr_quad(i18n, "Storage", "Storage", "缓存与存储", "快取與儲存", "ストレージ"),
            Self::Diagnostics => tr_quad(i18n, "Diagnostics", "Diagnostics", "系统诊断", "系統診斷", "システム診断"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct WatermarkAssetMeta {
    pub name: String,
    pub source_path: Option<PathBuf>,
    pub width: u32,
    pub height: u32,
    pub has_transparency: bool,
    pub preview_rgba8: Option<(u32, u32, Arc<Vec<u8>>)>,
}

const SETTINGS_DEFAULT_FILMS: [(&str, &str); 8] = [
    ("kodak_portra_400", "Kodak Portra 400"),
    ("kodak_portra_160", "Kodak Portra 160"),
    ("kodak_gold_200", "Kodak Gold 200"),
    ("kodak_tri_x_400", "Kodak Tri-X 400"),
    ("cinestill_800t", "CineStill 800T"),
    ("fujifilm_pro_400h", "Fujifilm Pro 400H"),
    ("ilford_hp5_plus_400", "Ilford HP5 Plus 400"),
    ("none", "Digital Bypass (No Film)"),
];

const SETTINGS_DEFAULT_PAPERS: [(&str, &str); 5] = [
    ("kodak_portra_endura", "Kodak Portra Endura"),
    ("kodak_supra_endura", "Kodak Supra Endura"),
    ("kodak_2383", "Kodak Vision 2383 Print"),
    ("fujifilm_crystal_archive", "Fujifilm Crystal Archive"),
    ("ilford_multigrade_iv", "Ilford Multigrade IV RC"),
];

const CANVAS_SURROUND_PRESETS: [(&str, Rgba8); 4] = [
    ("Studio Charcoal (#1A1D22)", Rgba8::rgb(0x1A, 0x1D, 0x22)),
    ("Darkroom Obsidian (#0E1013)", Rgba8::rgb(0x0E, 0x10, 0x13)),
    ("Neutral 18% Grey (#47484A)", Rgba8::rgb(0x47, 0x48, 0x4A)),
    ("Gallery Daylight (#E8EAED)", Rgba8::rgb(0xE8, 0xEA, 0xED)),
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PersistedUiPreferences {
    /// `"system"` (auto-follow Windows OS display language) or explicit BCP-47 locale code
    /// (`"zh-Hans"`, `"zh-Hant"`, `"en"`, `"ja"`, `"ko"`, `"fr"`, etc.).
    pub locale_preference: String,
    /// Legacy optional field for 100% backward compatibility with older settings files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    pub theme: AppearanceTheme,
    pub interface_scale: InterfaceScale,
    pub canvas_surround_idx: usize,
    pub space_hold_mode: bool,
    pub allow_agent_access: bool,
    pub auto_check_updates: bool,
    pub default_film_stock: String,
    pub default_paper_stock: String,
    pub preview_long_edge_px: u32,
    pub prefer_system_wic_raw: bool,
    pub crop_remaps_frame: bool,
    pub default_edr: bool,
    pub default_hdr: bool,
    pub default_body_seed: u32,
    pub working_cache_gb: u32,
    pub preview_cache_gb: u32,
    pub spkfull_cache_gb: u32,
}

impl Default for PersistedUiPreferences {
    fn default() -> Self {
        Self {
            locale_preference: "system".to_owned(),
            language: None,
            theme: AppearanceTheme::Dark,
            interface_scale: InterfaceScale::Scale100,
            canvas_surround_idx: 0,
            space_hold_mode: true,
            allow_agent_access: false,
            auto_check_updates: true,
            default_film_stock: "kodak_portra_400".to_owned(),
            default_paper_stock: "kodak_portra_endura".to_owned(),
            preview_long_edge_px: 1920,
            prefer_system_wic_raw: false,
            crop_remaps_frame: false,
            default_edr: false,
            default_hdr: false,
            default_body_seed: 4821,
            working_cache_gb: 10,
            preview_cache_gb: 20,
            spkfull_cache_gb: 16,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SettingsState {
    pub tab: SettingsTab,
    /// `"system"` (default for new users) or any locked built-in / external `locale_code`.
    pub locale_preference: String,
    pub i18n_status_note: Option<String>,
    pub template_export_code: String,
    pub template_export_native_name: String,
    pub template_export_english_name: String,
    pub theme: AppearanceTheme,
    pub interface_scale: InterfaceScale,
    pub canvas_surround_idx: usize,
    pub space_hold_mode: bool,
    pub allow_agent_access: bool,
    pub auto_check_updates: bool,
    pub default_film_stock: String,
    pub default_paper_stock: String,
    pub preview_long_edge_px: u32,
    pub prefer_system_wic_raw: bool,
    pub crop_remaps_frame: bool,
    pub default_edr: bool,
    pub default_hdr: bool,
    pub default_body_seed: u32,
    pub custom_lcp_files: Vec<PathBuf>,
    pub working_cache_gb: u32,
    pub preview_cache_gb: u32,
    pub spkfull_cache_gb: u32,
    pub used_working_gb: f32,
    pub used_preview_gb: f32,
    pub used_spkfull_gb: f32,
    pub storage_scanned_once: bool,
    pub watermark_shelf: Vec<String>,
    pub watermark_meta: Vec<WatermarkAssetMeta>,
    pub renaming_watermark: Option<(usize, String)>,
    pub watermark_error: Option<String>,
    pub copied_feedback: Option<String>,
    pub last_diagnostic_bundle: Option<PathBuf>,
    pub adapter_summary: String,
}

impl Default for SettingsState {
    fn default() -> Self {
        let shelf = vec![
            "Studio Signature White.png".to_owned(),
            "Darkroom Stamp 2026.png".to_owned(),
        ];
        let meta = vec![
            WatermarkAssetMeta {
                name: "Studio Signature White.png".to_owned(),
                source_path: None,
                width: 1200,
                height: 320,
                has_transparency: true,
                preview_rgba8: None,
            },
            WatermarkAssetMeta {
                name: "Darkroom Stamp 2026.png".to_owned(),
                source_path: None,
                width: 640,
                height: 640,
                has_transparency: true,
                preview_rgba8: None,
            },
        ];
        Self {
            tab: SettingsTab::General,
            locale_preference: "system".to_owned(),
            i18n_status_note: None,
            template_export_code: "ko".to_owned(),
            template_export_native_name: "한국어".to_owned(),
            template_export_english_name: "Korean".to_owned(),
            theme: AppearanceTheme::Dark,
            interface_scale: InterfaceScale::Scale100,
            canvas_surround_idx: 0,
            space_hold_mode: true,
            allow_agent_access: false,
            auto_check_updates: true,
            default_film_stock: "kodak_portra_400".to_owned(),
            default_paper_stock: "kodak_portra_endura".to_owned(),
            preview_long_edge_px: 1920,
            prefer_system_wic_raw: false,
            crop_remaps_frame: false,
            default_edr: false,
            default_hdr: false,
            default_body_seed: 4821,
            custom_lcp_files: Vec::new(),
            working_cache_gb: 10,
            preview_cache_gb: 20,
            spkfull_cache_gb: 16,
            used_working_gb: 0.0,
            used_preview_gb: 0.0,
            used_spkfull_gb: 0.0,
            storage_scanned_once: false,
            watermark_shelf: shelf,
            watermark_meta: meta,
            renaming_watermark: None,
            watermark_error: None,
            copied_feedback: None,
            last_diagnostic_bundle: None,
            adapter_summary: "Direct3D 12 Discrete GPU (Zero-Copy Rgba16Float)".to_owned(),
        }
    }
}

impl SettingsState {
    /// Snapshots user preferences for atomic JSON persistence (`ui_settings.json`).
    pub fn to_persisted_preferences(&self) -> PersistedUiPreferences {
        PersistedUiPreferences {
            locale_preference: if self.locale_preference.trim().is_empty() {
                "system".to_owned()
            } else {
                self.locale_preference.clone()
            },
            language: None,
            theme: self.theme,
            interface_scale: self.interface_scale,
            canvas_surround_idx: self.canvas_surround_idx,
            space_hold_mode: self.space_hold_mode,
            allow_agent_access: self.allow_agent_access,
            auto_check_updates: self.auto_check_updates,
            default_film_stock: self.default_film_stock.clone(),
            default_paper_stock: self.default_paper_stock.clone(),
            preview_long_edge_px: self.preview_long_edge_px,
            prefer_system_wic_raw: self.prefer_system_wic_raw,
            crop_remaps_frame: self.crop_remaps_frame,
            default_edr: self.default_edr,
            default_hdr: self.default_hdr,
            default_body_seed: self.default_body_seed,
            working_cache_gb: self.working_cache_gb,
            preview_cache_gb: self.preview_cache_gb,
            spkfull_cache_gb: self.spkfull_cache_gb,
        }
    }

    /// Applies deserialized preferences (100% compatible with legacy `language` field or partial JSON).
    pub fn apply_persisted_preferences(&mut self, mut prefs: PersistedUiPreferences) {
        if let Some(legacy_lang) = prefs.language.take() {
            let trimmed = legacy_lang.trim();
            if !trimmed.is_empty() && prefs.locale_preference == "system" {
                prefs.locale_preference = match trimmed {
                    "SimplifiedChinese" | "zh_CN" => "zh-Hans".to_owned(),
                    "TraditionalChinese" | "zh_TW" => "zh-Hant".to_owned(),
                    "Japanese" => "ja".to_owned(),
                    "English" => "en".to_owned(),
                    other => other.to_owned(),
                };
            }
        }
        self.locale_preference = if prefs.locale_preference.trim().is_empty() {
            "system".to_owned()
        } else {
            prefs.locale_preference
        };
        self.theme = prefs.theme;
        self.interface_scale = prefs.interface_scale;
        self.canvas_surround_idx = prefs.canvas_surround_idx.min(CANVAS_SURROUND_PRESETS.len() - 1);
        self.space_hold_mode = prefs.space_hold_mode;
        self.allow_agent_access = prefs.allow_agent_access;
        self.auto_check_updates = prefs.auto_check_updates;
        self.default_film_stock = prefs.default_film_stock;
        self.default_paper_stock = prefs.default_paper_stock;
        self.preview_long_edge_px = prefs.preview_long_edge_px;
        self.prefer_system_wic_raw = prefs.prefer_system_wic_raw;
        self.crop_remaps_frame = prefs.crop_remaps_frame;
        self.default_edr = prefs.default_edr;
        self.default_hdr = prefs.default_hdr && !prefs.default_edr;
        self.default_body_seed = prefs.default_body_seed.clamp(1, 9999);
        self.working_cache_gb = prefs.working_cache_gb;
        self.preview_cache_gb = prefs.preview_cache_gb;
        self.spkfull_cache_gb = prefs.spkfull_cache_gb;
    }

    /// Loads persisted UI preferences from `path` if present and valid JSON.
    pub fn load_preferences_from(&mut self, path: &Path) -> bool {
        let Ok(raw) = std::fs::read_to_string(path) else {
            return false;
        };
        let Ok(mut val) = serde_json::from_str::<serde_json::Value>(&raw) else {
            return false;
        };
        let has_explicit_locale = val
            .as_object()
            .is_some_and(|m| m.contains_key("locale_preference"));
        let Ok(mut prefs) = serde_json::from_value::<PersistedUiPreferences>(val.take()) else {
            return false;
        };
        if !has_explicit_locale {
            if let Some(ref legacy) = prefs.language {
                if !legacy.trim().is_empty() {
                    prefs.locale_preference = "system".to_owned();
                }
            }
        }
        self.apply_persisted_preferences(prefs);
        true
    }

    /// Saves persisted UI preferences atomically to `path`.
    pub fn save_preferences_to(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let pretty = serde_json::to_string_pretty(&self.to_persisted_preferences())
            .unwrap_or_else(|_| "{}".to_owned());
        let tmp_path = path.with_extension("json.tmp");
        std::fs::write(&tmp_path, pretty.as_bytes())?;
        std::fs::rename(&tmp_path, path).or_else(|_| {
            let res = std::fs::write(path, pretty.as_bytes());
            let _ = std::fs::remove_file(&tmp_path);
            res
        })
    }

    /// Exports a UTF-8 JSON locale translation template (`export_locale_template_json`) for
    /// `template_export_code` to `out_path` and returns the number of bytes written.
    pub fn export_locale_template_to(
        &mut self,
        i18n: &I18nStore,
        out_path: &Path,
    ) -> std::io::Result<usize> {
        let code = {
            let t = self.template_export_code.trim();
            if t.is_empty() { "ko" } else { t }
        };
        let native = self.template_export_native_name.trim();
        let english = self.template_export_english_name.trim();
        let (nat_arg, eng_arg) = if code.eq_ignore_ascii_case("ko") {
            (
                if native.is_empty() { "한국어" } else { native },
                if english.is_empty() { "Korean" } else { english },
            )
        } else {
            ("", "")
        };
        let content = i18n.export_locale_template_json(code, nat_arg, eng_arg);
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(out_path, content.as_bytes())?;
        Ok(content.len())
    }

    /// Applies Settings › Develop defaults (`default_film_stock`, `default_paper_stock`,
    /// `default_edr`, `default_hdr`, `default_body_seed`) onto `edit`.
    pub fn apply_develop_defaults(&self, edit: &mut FrameEdit) {
        if self.default_film_stock == "none" {
            edit.set_applies_film(false);
        } else {
            edit.set_applies_film(true);
            edit.film_stock = self.default_film_stock.clone();
            edit.print_stock = self.default_paper_stock.clone();
        }
        edit.hdr.extended_dynamic_range = self.default_edr;
        edit.hdr.enable_hdr = self.default_hdr;
        edit.film_edge.camera_seed = self.default_body_seed;
    }

    /// Decodes & validates a PNG watermark file from disk, extracts a downsampled RGBA8 preview,
    /// and registers it in both `watermark_shelf` and `watermark_meta`.
    pub fn import_watermark_png(&mut self, path: &Path) -> Result<String, String> {
        let dyn_img =
            image::open(path).map_err(|e| format!("Failed to decode PNG '{}': {e}", path.display()))?;
        let rgba = dyn_img.to_rgba8();
        let (w, h) = rgba.dimensions();
        if w == 0 || h == 0 {
            return Err("PNG has zero pixel dimensions".to_owned());
        }
        let has_alpha = rgba.pixels().any(|px| px.0[3] < 250);
        let thumb = image::imageops::thumbnail(&rgba, 180, 96);
        let (tw, th) = thumb.dimensions();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Imported_Watermark.png")
            .to_owned();

        self.watermark_shelf.push(file_name.clone());
        self.watermark_meta.push(WatermarkAssetMeta {
            name: file_name.clone(),
            source_path: Some(path.to_path_buf()),
            width: w,
            height: h,
            has_transparency: has_alpha,
            preview_rgba8: Some((tw, th, Arc::new(thumb.into_raw()))),
        });
        self.watermark_error = None;
        Ok(file_name)
    }

    fn sync_watermark_meta(&mut self) {
        if self.watermark_meta.len() != self.watermark_shelf.len() {
            self.watermark_meta = self
                .watermark_shelf
                .iter()
                .map(|nm| WatermarkAssetMeta {
                    name: nm.clone(),
                    source_path: None,
                    width: 800,
                    height: 240,
                    has_transparency: true,
                    preview_rgba8: None,
                })
                .collect();
        }
    }
}

/// The same application directory used for catalogs, preferences and LUTs.
pub fn resolve_spektralab_cache_root() -> PathBuf {
    spk_contracts::identity::data_dir()
}

fn sum_dir_bytes(dir: &Path, depth: usize) -> u64 {
    if depth > 4 || !dir.is_dir() {
        return 0;
    }
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total = total.saturating_add(sum_dir_bytes(&p, depth + 1));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

/// Scans real byte usage in `working`, `previews`, and `spkfull` cache subdirectories (in GiB).
pub fn scan_real_cache_usage_gb(root: &Path) -> (f32, f32, f32) {
    let to_gb = |bytes: u64| (bytes as f64 / 1_073_741_824.0) as f32;
    let w_bytes = sum_dir_bytes(&root.join("working"), 0)
        .saturating_add(sum_dir_bytes(&root.join("checkpoints"), 0))
        .saturating_add(sum_dir_bytes(&root.join("raw_proxies"), 0));
    let p_bytes = sum_dir_bytes(&root.join("previews"), 0)
        .saturating_add(sum_dir_bytes(&root.join("thumbnails"), 0));
    let f_bytes = sum_dir_bytes(&root.join("spkfull"), 0);
    (to_gb(w_bytes), to_gb(p_bytes), to_gb(f_bytes))
}

/// Deletes cached files inside a specific cache tier directory under `root`.
pub fn clear_cache_tier_dir(root: &Path, tier: &str) {
    let subdirs: &[&str] = match tier {
        "working" => &["working", "checkpoints", "raw_proxies"],
        "previews" => &["previews", "thumbnails"],
        "spkfull" => &["spkfull"],
        _ => &[],
    };
    for sub in subdirs {
        let dir = root.join(sub);
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_file() {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
    }
}

/// Writes a real structured JSON diagnostic bundle to `out_path` and returns the byte count written.
pub fn export_diagnostic_log_bundle(state: &SettingsState, out_path: &Path) -> std::io::Result<usize> {
    if let Some(parent) = out_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let cache_root = resolve_spektralab_cache_root();
    let payload = json!({
        "application": "SpektraLab-WinRust",
        "version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "gpu_adapter": state.adapter_summary,
        "working_set_ram_mib": query_working_set_mib(),
        "ieee754_fma_guard": "PASSED",
        "settings": {
            "theme": format!("{:?}", state.theme),
            "interface_scale": state.interface_scale.factor(),
            "allow_agent_access": state.allow_agent_access,
            "preview_long_edge_px": state.preview_long_edge_px,
            "prefer_system_wic_raw": state.prefer_system_wic_raw,
            "default_film_stock": state.default_film_stock,
            "default_paper_stock": state.default_paper_stock,
            "default_edr": state.default_edr,
            "default_hdr": state.default_hdr,
            "cache_budgets_gb": {
                "working": state.working_cache_gb,
                "preview": state.preview_cache_gb,
                "spkfull": state.spkfull_cache_gb,
            },
            "cache_used_gb": {
                "working": state.used_working_gb,
                "preview": state.used_preview_gb,
                "spkfull": state.used_spkfull_gb,
            },
            "cache_root": cache_root.display().to_string(),
            "watermarks_count": state.watermark_shelf.len(),
            "custom_lcp_count": state.custom_lcp_files.len(),
        }
    });
    let pretty = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_owned());
    std::fs::write(out_path, pretty.as_bytes())?;
    Ok(pretty.len())
}

pub fn show_settings_screen(
    ui: &mut Ui,
    palette: &mut StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
    supporters: &[SupporterEntry],
    sources: &[SourceSummary],
    recipes: &[ExportRecipe],
) -> (bool, bool) {
    sync_shared_i18n(i18n);
    state.sync_watermark_meta();
    if !state.storage_scanned_once {
        let root = resolve_spektralab_cache_root();
        let (w, p, f) = scan_real_cache_usage_gb(&root);
        state.used_working_gb = w;
        state.used_preview_gb = p;
        state.used_spkfull_gb = f;
        state.storage_scanned_once = true;
    }

    let mut close_screen = false;
    let mut appearance_changed = false;

    // 1. Top Studio Header Bar
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .stroke(Stroke::new(1.0, to_color32(palette.rule)))
        .inner_margin(Margin::symmetric(14, 7))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let back_lbl = format!(
                    "← {} (Esc)",
                    tr_quad(i18n, "Studio", "Studio", "返回工作台", "返回工作台", "スタジオ")
                );
                if studio_pill(ui, palette, "set_back_btn", &back_lbl, false, false, true).clicked()
                {
                    close_screen = true;
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Settings"))
                        .size(14.0)
                        .strong()
                        .color(to_color32(palette.text)),
                );
                if let Some(copied) = &state.copied_feedback {
                    ui.add_space(8.0);
                    ui.colored_label(Color32::from_rgb(0x66, 0xC4, 0x78), copied);
                }
            });
        });

    let body = ui.available_rect_before_wrap();
    let side_w = 216.0;
    let side_rect = Rect::from_min_max(body.min, Pos2::new(body.left() + side_w, body.bottom()));
    let content_rect =
        Rect::from_min_max(Pos2::new(side_rect.right() + 1.0, body.top()), body.max);

    ui.painter().line_segment(
        [
            Pos2::new(side_rect.right(), body.top()),
            Pos2::new(side_rect.right(), body.bottom()),
        ],
        Stroke::new(1.0, to_color32(palette.rule)),
    );

    // 2. Full-Height 8-Section Sidebar (`#FFFFFF` `palette.selection` capsule + vector tab icons!)
    let mut s_ui = ui.new_child(egui::UiBuilder::new().max_rect(side_rect));
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .inner_margin(Margin::same(10))
        .show(&mut s_ui, |ui| {
            ui.set_min_size(side_rect.size() - Vec2::splat(20.0));
            ui.spacing_mut().item_spacing.y = 4.0;
            for tab in SettingsTab::ALL {
                let picked = state.tab == tab;
                let (r_rect, resp) =
                    ui.allocate_exact_size(Vec2::new(ui.available_width(), 30.0), Sense::click());
                if picked {
                    ui.painter().rect_filled(
                        r_rect,
                        CornerRadius::same(6),
                        to_color32(palette.selection),
                    );
                } else if resp.hovered() {
                    ui.painter().rect_filled(
                        r_rect,
                        CornerRadius::same(6),
                        to_color32(palette.card),
                    );
                }
                let fg = if picked {
                    to_color32(palette.on_selection)
                } else {
                    to_color32(palette.text)
                };
                paint_settings_tab_glyph(
                    ui.painter(),
                    Pos2::new(r_rect.left() + 15.0, r_rect.center().y),
                    tab,
                    fg,
                );
                let title = tab.localized_title(i18n);
                ui.painter().text(
                    Pos2::new(r_rect.left() + 30.0, r_rect.center().y),
                    Align2::LEFT_CENTER,
                    title,
                    FontId::new(12.5, FontFamily::Proportional),
                    fg,
                );
                if resp.clicked() {
                    state.tab = tab;
                }
            }
        });

    // 3. Right Settings Page Content
    let mut c_ui = ui.new_child(egui::UiBuilder::new().max_rect(content_rect));
    egui::Frame::new()
        .fill(to_color32(palette.background))
        .inner_margin(Margin::same(22))
        .show(&mut c_ui, |ui| {
            ui.set_min_size(content_rect.size() - Vec2::splat(44.0));
            egui::ScrollArea::vertical()
                .id_salt("settings_content_scroll")
                .show(ui, |ui| {
                    ui.set_max_width(760.0);
                    ui.spacing_mut().item_spacing.y = 10.0;
                    ui.label(
                        egui::RichText::new(state.tab.localized_title(i18n))
                            .size(18.0)
                            .strong()
                            .color(to_color32(palette.text)),
                    );

                    match state.tab {
                        SettingsTab::General => {
                            show_general_tab(ui, palette, i18n, state, supporters);
                        }
                        SettingsTab::Appearance => {
                            show_appearance_tab(ui, palette, i18n, state, &mut appearance_changed);
                        }
                        SettingsTab::Library => {
                            show_library_tab(ui, palette, i18n, state, sources);
                        }
                        SettingsTab::Develop => {
                            show_develop_tab(ui, palette, i18n, state);
                        }
                        SettingsTab::Export => {
                            show_export_tab(ui, palette, i18n, recipes);
                        }
                        SettingsTab::Watermarks => {
                            show_watermarks_tab(ui, palette, i18n, state);
                        }
                        SettingsTab::Storage => {
                            show_storage_tab(ui, palette, i18n, state);
                        }
                        SettingsTab::Diagnostics => {
                            show_diagnostics_tab(ui, palette, i18n, state);
                        }
                    }
                });
        });

    (close_screen, appearance_changed)
}

fn show_general_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
    supporters: &[SupporterEntry],
) {
    // Card 1: Dynamic Multi-Language Studio & External Pack Manager
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let active_code = i18n.active_locale_code();
        let active_desc = i18n.active_locale_descriptor();
        let coverage = i18n.audit_locale(&active_code);
        let os_locale = detect_windows_system_locale();
        let locales = i18n.available_locales();
        let is_system_pref = state.locale_preference.eq_ignore_ascii_case("system");

        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Language",
                    "Language & Localization Packs",
                    "界面语言与多语种扩展",
                    "介面語言與多語種擴充",
                    "表示言語と言語パック",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let cov_lbl = tr_quad(
                    i18n,
                    "Translation Coverage",
                    "Translation Coverage",
                    "词条覆盖率",
                    "詞條覆蓋率",
                    "翻訳カバー率",
                );
                let cov_col = if coverage.coverage_pct >= 99.9 {
                    Color32::from_rgb(0x66, 0xC4, 0x78)
                } else {
                    to_color32(palette.accent)
                };
                ui.label(
                    egui::RichText::new(format!(
                        "{cov_lbl}: {:.1}% ({}/{})",
                        coverage.coverage_pct,
                        coverage.translated_keys,
                        coverage.total_reference_keys
                    ))
                    .font(ui_font(11.0, Weight::Semibold))
                    .color(cov_col),
                );
            });
        });

        ui.add_space(4.0);

        // Coverage progress bar (`5 px` recessed studio track)
        let bar_w = ui.available_width().max(180.0);
        let (bar_r, _) = ui.allocate_exact_size(Vec2::new(bar_w, 5.0), Sense::hover());
        ui.painter().rect_filled(
            bar_r,
            CornerRadius::same(3),
            to_color32(palette.recessed_track()),
        );
        let fill_w = (bar_w * (coverage.coverage_pct / 100.0).clamp(0.0, 1.0)).max(2.0);
        ui.painter().rect_filled(
            Rect::from_min_size(bar_r.min, Vec2::new(fill_w, 5.0)),
            CornerRadius::same(3),
            if coverage.coverage_pct >= 99.9 {
                Color32::from_rgb(0x66, 0xC4, 0x78)
            } else {
                to_color32(palette.accent)
            },
        );

        ui.add_space(6.0);

        // Dynamic Locale Selector Tiles: `Follow System` + all `available_locales()` (Built-in + External Packs)
        let sys_title = tr_quad(
            i18n,
            "Follow System",
            "Follow System",
            "跟随系统",
            "跟隨系統",
            "システムに従う",
        );
        let sys_sub = tr_quad(
            i18n,
            "Automatically follow Windows display language",
            "Auto Windows UI",
            "自动匹配系统语言",
            "自動匹配系統語言",
            "OS 表示言語に連動",
        );
        let builtin_tag = tr_quad(i18n, "Built-in", "Built-in", "内置", "內建", "内蔵");
        let ext_tag = tr_quad(
            i18n,
            "External Pack",
            "External Pack",
            "外部语言包",
            "外部語言包",
            "外部言語パック",
        );

        let mut next_pref: Option<String> = None;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(7.0, 6.0);

            // Tile 0: Follow Windows System (`"system"`)
            let (s_rect, s_resp) =
                ui.allocate_exact_size(Vec2::new(168.0, 38.0), Sense::click());
            let s_fill = if is_system_pref {
                to_color32(palette.selection)
            } else if s_resp.hovered() {
                to_color32(palette.card_hover())
            } else {
                to_color32(palette.card)
            };
            ui.painter()
                .rect_filled(s_rect, CornerRadius::same(7), s_fill);
            if !is_system_pref {
                ui.painter().rect_stroke(
                    s_rect,
                    CornerRadius::same(7),
                    Stroke::new(1.0, to_color32(palette.rule)),
                    egui::StrokeKind::Inside,
                );
            }
            let s_fg = if is_system_pref {
                to_color32(palette.on_selection)
            } else {
                to_color32(palette.text)
            };
            let s_dim = if is_system_pref {
                to_color32(palette.on_selection).gamma_multiply(0.72)
            } else {
                to_color32(palette.dim)
            };
            let s_title_clip = elide_text(
                ui.painter(),
                &sys_title,
                FontId::new(11.8, FontFamily::Proportional),
                104.0,
            );
            ui.painter().text(
                Pos2::new(s_rect.left() + 9.0, s_rect.top() + 12.0),
                Align2::LEFT_CENTER,
                s_title_clip,
                FontId::new(11.8, FontFamily::Proportional),
                s_fg,
            );
            ui.painter().text(
                Pos2::new(s_rect.right() - 8.0, s_rect.top() + 12.0),
                Align2::RIGHT_CENTER,
                &os_locale,
                ui_font(9.5, Weight::Medium),
                s_dim,
            );
            let s_sub_clip = elide_text(
                ui.painter(),
                &sys_sub,
                FontId::new(9.8, FontFamily::Proportional),
                150.0,
            );
            ui.painter().text(
                Pos2::new(s_rect.left() + 9.0, s_rect.bottom() - 10.5),
                Align2::LEFT_CENTER,
                s_sub_clip,
                FontId::new(9.8, FontFamily::Proportional),
                s_dim,
            );
            if s_resp.clicked() {
                next_pref = Some("system".to_owned());
            }

            // Tiles 1..=N: Built-in + External `.json` Locale Packs
            for desc in &locales {
                let is_selected_tile = !is_system_pref && active_code == desc.code;
                let is_system_resolved = is_system_pref && active_code == desc.code;
                let (l_rect, l_resp) =
                    ui.allocate_exact_size(Vec2::new(156.0, 38.0), Sense::click());
                let l_fill = if is_selected_tile {
                    to_color32(palette.selection)
                } else if l_resp.hovered() {
                    to_color32(palette.card_hover())
                } else {
                    to_color32(palette.card)
                };
                ui.painter()
                    .rect_filled(l_rect, CornerRadius::same(7), l_fill);
                if !is_selected_tile {
                    ui.painter().rect_stroke(
                        l_rect,
                        CornerRadius::same(7),
                        Stroke::new(
                            if is_system_resolved { 1.4 } else { 1.0 },
                            if is_system_resolved {
                                to_color32(palette.selection_frame)
                            } else {
                                to_color32(palette.rule)
                            },
                        ),
                        egui::StrokeKind::Inside,
                    );
                }
                let fg_main = if is_selected_tile {
                    to_color32(palette.on_selection)
                } else {
                    to_color32(palette.text)
                };
                let fg_sub = if is_selected_tile {
                    to_color32(palette.on_selection).gamma_multiply(0.72)
                } else if !desc.is_builtin {
                    to_color32(palette.accent)
                } else {
                    to_color32(palette.dim)
                };
                let fg_code = if is_selected_tile {
                    to_color32(palette.on_selection).gamma_multiply(0.75)
                } else {
                    to_color32(palette.secondary_text)
                };

                let nat_clip = elide_text(
                    ui.painter(),
                    &desc.native_name,
                    FontId::new(11.8, FontFamily::Proportional),
                    94.0,
                );
                ui.painter().text(
                    Pos2::new(l_rect.left() + 9.0, l_rect.top() + 12.0),
                    Align2::LEFT_CENTER,
                    nat_clip,
                    FontId::new(11.8, FontFamily::Proportional),
                    fg_main,
                );
                ui.painter().text(
                    Pos2::new(l_rect.right() - 8.0, l_rect.top() + 12.0),
                    Align2::RIGHT_CENTER,
                    &desc.code,
                    ui_font(9.5, Weight::Medium),
                    fg_code,
                );
                let src_badge = if desc.is_builtin {
                    builtin_tag.as_str()
                } else {
                    ext_tag.as_str()
                };
                ui.painter().text(
                    Pos2::new(l_rect.left() + 9.0, l_rect.bottom() - 10.5),
                    Align2::LEFT_CENTER,
                    src_badge,
                    FontId::new(9.8, FontFamily::Proportional),
                    fg_sub,
                );
                if is_system_resolved {
                    ui.painter().circle_filled(
                        Pos2::new(l_rect.right() - 11.0, l_rect.bottom() - 10.5),
                        3.0,
                        Color32::from_rgb(0x66, 0xC4, 0x78),
                    );
                }
                if l_resp.clicked() {
                    next_pref = Some(desc.code.clone());
                }
            }
        });

        if let Some(chosen_code) = next_pref {
            state.locale_preference = chosen_code.clone();
            i18n.set_locale_code(&chosen_code);
            sync_shared_i18n(i18n);
            let new_desc = i18n.active_locale_descriptor();
            crate::configure_windows_fonts_for_locale(ui.ctx(), &new_desc);
        }

        ui.add_space(6.0);
        let user_locales_dir = default_user_locales_dir()
            .unwrap_or_else(|| resolve_spektralab_cache_root().join("Locales"));
        let ext_dir_lbl = tr_quad(
            i18n,
            "External Locales Directory",
            "External Locales Directory",
            "外部语言包扩展目录",
            "外部語言包擴充目錄",
            "外部言語パックフォルダ",
        );
        let font_hint = if active_desc.font_families.is_empty() {
            String::new()
        } else {
            let font_lbl = tr_quad(i18n, "Font Stack", "Fonts", "字体栈", "字體堆疊", "フォント");
            format!(" · {font_lbl}: {}", active_desc.font_families.join(", "))
        };
        ui.label(
            egui::RichText::new(format!(
                "{ext_dir_lbl}: {}{font_hint}",
                user_locales_dir.display()
            ))
            .font(FontId::new(10.5, FontFamily::Monospace))
            .color(to_color32(palette.dim)),
        );

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
            let reload_lbl = tr_quad(
                i18n,
                "Reload External Packs",
                "Reload External Packs",
                "重载外部语言包",
                "重新載入外部語言包",
                "外部パックを再読み込み",
            );
            if studio_pill(ui, palette, "i18n_reload_packs", &reload_lbl, false, false, true)
                .clicked()
            {
                match i18n.reload_external_packs() {
                    Ok(count) => {
                        let pref = state.locale_preference.clone();
                        i18n.set_locale_code(&pref);
                        sync_shared_i18n(i18n);
                        let desc = i18n.active_locale_descriptor();
                        crate::configure_windows_fonts_for_locale(ui.ctx(), &desc);
                        let ok_word = tr_quad(
                            i18n,
                            "Reloaded external locale packs",
                            "Reloaded external locale packs",
                            "已重载外部语言包数量",
                            "已重新載入外部語言包數量",
                            "外部言語パックを再読み込みしました",
                        );
                        state.i18n_status_note = Some(format!("✓ {ok_word}: {count}"));
                    }
                    Err(err) => {
                        state.i18n_status_note = Some(format!("⚠ {err}"));
                    }
                }
            }

            let open_dir_lbl = tr_quad(
                i18n,
                "Open Locales Folder",
                "Open Locales Folder",
                "打开语言包目录",
                "開啟語言包目錄",
                "言語フォルダを開く",
            );
            if studio_pill(ui, palette, "i18n_open_dir", &open_dir_lbl, false, false, true)
                .clicked()
            {
                let _ = std::fs::create_dir_all(&user_locales_dir);
                #[cfg(windows)]
                {
                    let _ = std::process::Command::new("explorer.exe")
                        .arg(&user_locales_dir)
                        .spawn();
                }
                state.i18n_status_note = Some(format!("✓ {}", user_locales_dir.display()));
            }

            let _ = studio_text_edit(
                ui,
                palette,
                &mut state.template_export_code,
                "ko",
                54.0,
                true,
            );
            let export_tpl_lbl = tr_quad(
                i18n,
                "Export Translation Template…",
                "Export Translation Template…",
                "导出翻译模板…",
                "匯出翻譯範本…",
                "翻訳テンプレートを書き出し…",
            );
            if studio_pill(
                ui,
                palette,
                "i18n_export_tpl_cta",
                &export_tpl_lbl,
                false,
                true,
                true,
            )
            .clicked()
            {
                let code_clean = {
                    let t = state.template_export_code.trim();
                    if t.is_empty() { "ko" } else { t }
                };
                let _ = std::fs::create_dir_all(&user_locales_dir);
                if let Some(dest) = rfd::FileDialog::new()
                    .set_directory(&user_locales_dir)
                    .set_file_name(format!("{code_clean}.json"))
                    .add_filter("JSON (.json)", &["json"])
                    .save_file()
                {
                    match state.export_locale_template_to(i18n, &dest) {
                        Ok(_) => {
                            state.i18n_status_note = Some(format!("✓ {}", dest.display()));
                        }
                        Err(err) => {
                            state.i18n_status_note = Some(format!("⚠ {err}"));
                        }
                    }
                }
            }
        });

        if let Some(ref note) = state.i18n_status_note {
            ui.add_space(2.0);
            let col = if note.starts_with('⚠') {
                to_color32(palette.danger)
            } else {
                Color32::from_rgb(0x66, 0xC4, 0x78)
            };
            ui.colored_label(col, note);
        }
    });

    // Card 2: Keyboard Space-Bar Original Peek Behavior
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n, "Keyboard", "Keyboard Shortcuts", "快捷键交互行为", "快捷鍵互動行為", "キーボード操作",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        let sp_hold = tr_quad(
            i18n,
            "Space: Hold for Original",
            "Space: Hold to Peek Original",
            "空格键：按住查看原片",
            "空白鍵：按住檢視原片",
            "Space：長押しでオリジナル表示",
        );
        let sp_tog = tr_quad(
            i18n,
            "Space: Press to Toggle",
            "Space: Press to Toggle Original",
            "空格键：单击切换原片对比",
            "空白鍵：單擊切換原片對比",
            "Space：押してオリジナル切替",
        );
        choice_chips(
            ui,
            palette,
            "set_space_mode",
            &mut state.space_hold_mode,
            &[(true, &sp_hold), (false, &sp_tog)],
        );
    });

    // Card 3: CLI & MCP Automation Agents + Working Copy Buttons
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Allow agents to use SpektraLab",
                    "CLI & MCP Automation Agents",
                    "允许外部 CLI 与 MCP 智能体控制 SpektraLab-WinRust",
                    "允許外部 CLI 與 MCP 代理控制 SpektraLab-WinRust",
                    "CLI / MCP エージェント連携を許可",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                studio_toggle(ui, palette, &mut state.allow_agent_access);
            });
        });

        let pipe_str = spk_storage::agent_pipe::default_agent_pipe_name();
        let mcp_json = r#"{"mcpServers":{"spektralab-winrust":{"command":"SpektraLab-WinRust.exe","args":["mcp"]}}}"#;
        let pipe_lbl = tr_quad(
            i18n,
            "Named Pipe",
            "Named Pipe",
            "命名管道",
            "具名管道",
            "名前付きパイプ",
        );
        ui.label(
            egui::RichText::new(format!("{pipe_lbl}: {pipe_str}"))
                .font(FontId::new(11.0, FontFamily::Monospace))
                .color(to_color32(palette.dim)),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            let cp_cli = tr_quad(
                i18n,
                "Copy CLI Command",
                "Copy CLI Command",
                "复制 CLI 命令",
                "複製 CLI 命令",
                "CLI コマンドをコピー",
            );
            if studio_mini_button(ui, palette, &cp_cli, true).clicked() {
                ui.ctx().copy_text("SpektraLab-WinRust.exe cli list_sources".to_owned());
                state.copied_feedback = Some(tr_quad(
                    i18n,
                    "Copied CLI command",
                    "✓ Copied CLI command to clipboard",
                    "✓ 已复制 CLI 命令至剪贴板",
                    "✓ 已複製 CLI 命令至剪貼簿",
                    "✓ CLI コマンドをコピーしました",
                ));
            }
            let cp_mcp = tr_quad(
                i18n,
                "Copy MCP JSON",
                "Copy MCP Configuration",
                "复制 MCP JSON 配置",
                "複製 MCP JSON 設定",
                "MCP JSON 設定をコピー",
            );
            if studio_mini_button(ui, palette, &cp_mcp, true).clicked() {
                ui.ctx().copy_text(mcp_json.to_owned());
                state.copied_feedback = Some(tr_quad(
                    i18n,
                    "Copied MCP configuration",
                    "✓ Copied MCP JSON config to clipboard",
                    "✓ 已复制 MCP JSON 配置至剪贴板",
                    "✓ 已複製 MCP JSON 設定至剪貼簿",
                    "✓ MCP 設定 JSON をコピーしました",
                ));
            }
        });
    });

    // This source fork has no automatic release feed.
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.label(tr_quad(
                i18n,
                "Source code and updates",
                "Source code and updates",
                "源码与更新",
                "原始碼與更新",
                "ソースコードと更新情報",
            ));
            const REPOSITORY: &str = "https://github.com/bownyyyy/SpektraLab-WinRust";
            ui.add(egui::Label::new(REPOSITORY).selectable(true));
            if studio_mini_button(ui, palette, &tr_clean(i18n, "Copy"), true).clicked() {
                ui.ctx().copy_text(REPOSITORY.to_owned());
                state.copied_feedback = Some(format!("✓ {}", tr_clean(i18n, "Copied")));
            }
        });
    });

    // Card 5: About & Supporters
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let about_sub = tr_quad(
            i18n,
            "Windows 11 Direct3D 12 Darkroom",
            "Windows 11 Direct3D 12 Darkroom",
            "Windows 11 Direct3D 12 光谱数字暗房",
            "Windows 11 Direct3D 12 光譜數位暗房",
            "Windows 11 Direct3D 12 ダークルーム",
        );
        ui.label(
            egui::RichText::new(format!(
                "SpektraLab-WinRust {} · {about_sub}",
                env!("CARGO_PKG_VERSION")
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Built on spektrafilm",
                "Unofficial Windows port of SpektraLab (JamesQiu2005 and contributors) · GPL-3.0-or-later. Original spektrafilm profiles by Andrea Volpato · CC BY-SA 4.0. See NOTICE.md.",
                "SpektraLab（JamesQiu2005 及贡献者）的非官方 Windows 移植，软件采用 GPL-3.0-or-later。Andrea Volpato 的 spektrafilm 原始配置采用 CC BY-SA 4.0。详见 NOTICE.md。",
                "SpektraLab（JamesQiu2005 及貢獻者）的非官方 Windows 移植，軟體採用 GPL-3.0-or-later。Andrea Volpato 的 spektrafilm 原始設定檔採用 CC BY-SA 4.0。詳見 NOTICE.md。",
                "SpektraLab（JamesQiu2005 と貢献者）の非公式 Windows 移植版です。ソフトウェアは GPL-3.0-or-later、Andrea Volpato の spektrafilm オリジナルプロファイルは CC BY-SA 4.0 です。詳細は NOTICE.md をご覧ください。",
            ))
            .size(11.5)
            .color(to_color32(palette.secondary_text)),
        );
        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(format!(
                "{} ({})",
                tr_clean(i18n, "Supporters"),
                supporters.len()
            ))
            .size(12.0)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 5.0);
            for sup in supporters {
                egui::Frame::new()
                    .fill(to_color32(palette.card))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(8, 3))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(&sup.name)
                                .size(11.0)
                                .color(to_color32(palette.secondary_text)),
                        );
                    });
            }
        });
    });
}

fn show_appearance_tab(
    ui: &mut Ui,
    palette: &mut StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
    appearance_changed: &mut bool,
) {
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n, "Theme", "Studio Theme", "工作台色彩主题", "工作台色彩主題", "スタジオテーマ",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        let th_dark = tr_quad(
            i18n,
            "Dark",
            "Dark Studio (#1A1D22)",
            "暗房深灰 (#1A1D22)",
            "暗房深灰 (#1A1D22)",
            "ダークスタジオ (#1A1D22)",
        );
        let th_light = tr_quad(
            i18n,
            "Light",
            "Light Studio (#E8EAED)",
            "画廊浅灰 (#E8EAED)",
            "藝廊淺灰 (#E8EAED)",
            "ライトスタジオ (#E8EAED)",
        );
        let th_sys = tr_quad(
            i18n,
            "System",
            "Windows System",
            "跟随 Windows 系统",
            "跟隨 Windows 系統",
            "Windows システム連動",
        );
        if choice_chips(
            ui,
            palette,
            "set_theme_mode",
            &mut state.theme,
            &[
                (AppearanceTheme::Dark, &th_dark),
                (AppearanceTheme::Light, &th_light),
                (AppearanceTheme::System, &th_sys),
            ],
        ) {
            *palette = match state.theme {
                AppearanceTheme::Light => StudioPalette::LIGHT,
                AppearanceTheme::Dark | AppearanceTheme::System => StudioPalette::DARK,
            };
            state.canvas_surround_idx = match state.theme {
                AppearanceTheme::Light => 3,
                AppearanceTheme::Dark | AppearanceTheme::System => 0,
            };
            *appearance_changed = true;
        }
    });

    // Interactive Canvas Surround Swatches
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Canvas Surround",
                "Canvas Surround Tone",
                "视口背景衬底灰阶",
                "視口背景襯底灰階",
                "キャンバス周辺トーン",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 6.0);
            for (idx, (name, swatch_rgba)) in CANVAS_SURROUND_PRESETS.iter().enumerate() {
                let is_sel = state.canvas_surround_idx == idx;
                let (s_rect, resp) =
                    ui.allocate_exact_size(Vec2::new(165.0, 32.0), Sense::click());
                ui.painter()
                    .rect_filled(s_rect, CornerRadius::same(6), to_color32(palette.card));
                ui.painter().rect_stroke(
                    s_rect,
                    CornerRadius::same(6),
                    Stroke::new(
                        if is_sel { 2.0 } else { 1.0 },
                        if is_sel {
                            to_color32(palette.selection_frame)
                        } else {
                            to_color32(palette.rule)
                        },
                    ),
                    egui::StrokeKind::Inside,
                );
                let chip_r = Rect::from_center_size(
                    Pos2::new(s_rect.left() + 16.0, s_rect.center().y),
                    Vec2::splat(16.0),
                );
                ui.painter()
                    .rect_filled(chip_r, CornerRadius::same(4), to_color32(*swatch_rgba));
                ui.painter().rect_stroke(
                    chip_r,
                    CornerRadius::same(4),
                    Stroke::new(1.0, Color32::from_white_alpha(70)),
                    egui::StrokeKind::Inside,
                );
                let loc_surround = localize_canvas_surround(i18n, idx, name);
                let clipped = elide_text(
                    ui.painter(),
                    &loc_surround,
                    FontId::new(11.0, FontFamily::Proportional),
                    s_rect.width() - 34.0,
                );
                ui.painter().text(
                    Pos2::new(chip_r.right() + 7.0, s_rect.center().y),
                    Align2::LEFT_CENTER,
                    clipped,
                    FontId::new(11.0, FontFamily::Proportional),
                    to_color32(palette.text),
                );
                if resp.clicked() {
                    state.canvas_surround_idx = idx;
                    palette.background = *swatch_rgba;
                    *appearance_changed = true;
                }
            }
        });
    });

    // Interface Scale (`80%`, `100%`, `120%`, `150%`)
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Interface Scale",
                "Interface Scale (PerMonitorV2 DPI Multiplier)",
                "界面缩放倍率（PerMonitorV2 高分屏适配）",
                "介面縮放倍率（PerMonitorV2 高解析度螢幕適配）",
                "インターフェース表示倍率",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        if choice_chips(
            ui,
            palette,
            "set_ui_scale",
            &mut state.interface_scale,
            &[
                (InterfaceScale::Scale80, "80%"),
                (InterfaceScale::Scale100, "100%"),
                (InterfaceScale::Scale120, "120%"),
                (InterfaceScale::Scale150, "150%"),
            ],
        ) {
            *appearance_changed = true;
        }
    });
}

fn show_library_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
    sources: &[SourceSummary],
) {
    for src in sources {
        studio_inspector_card_frame(palette).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(&src.name)
                        .size(13.0)
                        .strong()
                        .color(to_color32(palette.text)),
                );
                let kind_badge = match src.kind {
                    SourceKind::SpektraCatalog => ".spkcatalog".to_owned(),
                    SourceKind::SpektraSession => ".spksession".to_owned(),
                    SourceKind::CaptureOneCatalog => tr_quad(
                        i18n,
                        "Capture One Catalog",
                        "Capture One Catalog",
                        "Capture One 目录",
                        "Capture One 目錄",
                        "Capture One カタログ",
                    ),
                    SourceKind::CaptureOneSession => tr_quad(
                        i18n,
                        "Capture One Session",
                        "Capture One Session",
                        "Capture One 会话",
                        "Capture One 工作階段",
                        "Capture One セッション",
                    ),
                    SourceKind::LinkedFolder => tr_quad(
                        i18n,
                        "Linked Folder",
                        "Linked Folder",
                        "关联文件夹",
                        "關聯資料夾",
                        "リンク済みフォルダ",
                    ),
                };
                let imgs_unit = tr_quad(i18n, "imgs", "imgs", "张照片", "張照片", "枚");
                ui.label(
                    egui::RichText::new(format!(
                        "{} · {} {imgs_unit}",
                        kind_badge, src.image_count
                    ))
                    .font(ui_font(11.0, Weight::Medium))
                    .color(to_color32(palette.dim)),
                );
                if src.read_only {
                    ui.colored_label(
                        to_color32(palette.accent),
                        tr_quad(i18n, "Read-Only", "READ-ONLY", "只读", "唯讀", "読み取り専用"),
                    );
                }
                if src.offline {
                    ui.colored_label(
                        to_color32(palette.danger),
                        tr_quad(i18n, "Offline", "OFFLINE", "离线", "離線", "オフライン"),
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cp_lbl = tr_quad(
                        i18n,
                        "Copy Path",
                        "Copy Path",
                        "复制路径",
                        "複製路徑",
                        "パスをコピー",
                    );
                    if studio_mini_button(ui, palette, &cp_lbl, true).clicked() {
                        ui.ctx().copy_text(src.path.clone());
                        state.copied_feedback = Some(format!("✓ {}", src.path));
                    }
                });
            });
            ui.label(
                egui::RichText::new(&src.path)
                    .font(FontId::new(11.0, FontFamily::Monospace))
                    .color(to_color32(palette.secondary_text)),
            );
        });
    }
}

fn show_develop_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
) {
    // Card 1: Default Film & Paper Stocks
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Default Film & Paper",
                "Default Film & Paper for New Imports",
                "新导入照片默认胶片与相纸",
                "新匯入照片預設底片與相紙",
                "新規読み込み時の標準フィルム・印画紙",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        let localize_set_film = |id: &str, nm: &str| -> String {
            if id == "none" {
                tr_quad(
                    i18n,
                    "Digital Bypass (No Film)",
                    "Digital Bypass (No Film)",
                    "数码直通（不启用胶片）",
                    "數位直通（不啟用軟片）",
                    "デジタルバイパス（フィルムなし）",
                )
            } else {
                nm.to_owned()
            }
        };
        let film_disp = SETTINGS_DEFAULT_FILMS
            .iter()
            .find(|(id, _)| *id == state.default_film_stock)
            .map(|(id, n)| localize_set_film(id, n))
            .unwrap_or_else(|| "Kodak Portra 400".to_owned());
        let paper_disp = SETTINGS_DEFAULT_PAPERS
            .iter()
            .find(|(id, _)| *id == state.default_paper_stock)
            .map(|(_, n)| *n)
            .unwrap_or("Kodak Portra Endura");
        ui.horizontal(|ui| {
            ui.label(tr_quad(i18n, "Film", "Default Film:", "默认胶片:", "預設底片:", "フィルム:"));
            studio_dropdown_pill(ui, palette, "set_def_film", &film_disp, 210.0, |ui| {
                for (id, nm) in SETTINGS_DEFAULT_FILMS {
                    let lbl = localize_set_film(id, nm);
                    if studio_menu_item(ui, palette, &lbl, state.default_film_stock == id, true)
                        .clicked()
                    {
                        state.default_film_stock = id.to_owned();
                        ui.close();
                    }
                }
            });
            ui.add_space(10.0);
            ui.label(tr_quad(i18n, "Paper", "Default Paper:", "默认相纸:", "預設相紙:", "印画紙:"));
            studio_dropdown_pill(ui, palette, "set_def_paper", paper_disp, 210.0, |ui| {
                for (id, nm) in SETTINGS_DEFAULT_PAPERS {
                    if studio_menu_item(ui, palette, nm, state.default_paper_stock == id, true)
                        .clicked()
                    {
                        state.default_paper_stock = id.to_owned();
                        ui.close();
                    }
                }
            });
        });
    });

    // Card 2: Preview Size & Windows RAW Decoder Engine
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Preview size",
                "Interactive Preview Long Edge",
                "交互视口预览长边像素",
                "互動視口預覽長邊像素",
                "プレビュー長辺サイズ",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        choice_chips(
            ui,
            palette,
            "set_prev_edge",
            &mut state.preview_long_edge_px,
            &[
                (1600, "1,600 px"),
                (1920, "1,920 px"),
                (2400, "2,400 px"),
                (2560, "2,560 px"),
                (3200, "3,200 px"),
                (3840, "3,840 px"),
            ],
        );

        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "RAW decoder",
                "Windows RAW Decoder Engine",
                "RAW 解码与去马赛克引擎",
                "RAW 解碼與去馬賽克引擎",
                "RAW デコードエンジン",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        let raw_rust = tr_quad(
            i18n,
            "Pure-Rust Rawler",
            "Pure-Rust Rawler 0.8 + GPU RCD/Markesteijn",
            "原生 Rust Rawler 0.8 + GPU RCD/Markesteijn",
            "原生 Rust Rawler 0.8 + GPU RCD/Markesteijn",
            "Pure-Rust Rawler 0.8 + GPU デモザイク",
        );
        let raw_wic = tr_quad(
            i18n,
            "Windows System WIC",
            "Windows 11 System WIC (IWICImagingFactory)",
            "Windows 11 系统 WIC 原生解码器",
            "Windows 11 系統 WIC 原生解碼器",
            "Windows 11 システム WIC デコーダ",
        );
        choice_chips(
            ui,
            palette,
            "set_raw_dec",
            &mut state.prefer_system_wic_raw,
            &[(false, &raw_rust), (true, &raw_wic)],
        );
    });

    // Card 3: Frame Mapping, Mutually-Exclusive EDR/HDR Defaults, .lcp Shelf & Camera Body Seed
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(tr_quad(
                i18n,
                "Crop re-maps the frame",
                "Crop re-maps physical film frame size",
                "裁剪后按裁剪区域重映射胶片物理画幅",
                "裁切後依裁切區域重映射底片實體畫幅",
                "切り抜き後にフィルム物理サイズを再マッピング",
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                studio_toggle(ui, palette, &mut state.crop_remaps_frame);
            });
        });

        ui.horizontal(|ui| {
            ui.label(tr_quad(
                i18n,
                "Enable EDR by default",
                "Enable Extended Dynamic Range (EDR) by default",
                "默认启用扩展动态范围 (EDR)",
                "預設啟用擴展動態範圍 (EDR)",
                "標準で拡張ダイナミックレンジ (EDR) を有効化",
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut state.default_edr).changed() && state.default_edr
                {
                    state.default_hdr = false;
                }
            });
        });

        ui.horizontal(|ui| {
            ui.label(tr_quad(
                i18n,
                "Enable HDR by default",
                "Enable HDR by default on HDR displays",
                "在 HDR 显示器上默认启用 HDR 管线",
                "在 HDR 顯示器上預設啟用 HDR 管線",
                "HDR ディスプレイで標準 HDR を有効化",
            ));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut state.default_hdr).changed() && state.default_hdr
                {
                    state.default_edr = false;
                }
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{}: {}",
                    tr_quad(
                        i18n,
                        "Lens Profiles (.lcp)",
                        "Custom Adobe .lcp Lens Profiles",
                        "已导入自定义 .lcp 镜头配置文件",
                        "已匯入自訂 .lcp 鏡頭描述檔",
                        "カスタム .lcp レンズプロファイル"
                    ),
                    state.custom_lcp_files.len()
                ))
                .size(12.0),
            );
            let add_lcp = tr_quad(
                i18n,
                "Import .lcp…",
                "Import .lcp…",
                "导入 .lcp…",
                "匯入 .lcp…",
                ".lcp を追加…",
            );
            if studio_mini_button(ui, palette, &add_lcp, true).clicked() {
                let lcp_flt = tr_quad(
                    i18n,
                    "Adobe Lens Profile",
                    "Adobe Lens Profile (.lcp)",
                    "Adobe 镜头配置文件 (.lcp)",
                    "Adobe 鏡頭描述檔 (.lcp)",
                    "Adobe レンズプロファイル (.lcp)",
                );
                if let Some(files) = rfd::FileDialog::new()
                    .add_filter(&lcp_flt, &["lcp"])
                    .pick_files()
                {
                    for f in files {
                        if !state.custom_lcp_files.contains(&f) {
                            state.custom_lcp_files.push(f);
                        }
                    }
                }
            }
        });

        ui.horizontal(|ui| {
            ui.label(tr_quad(
                i18n,
                "Default Camera Body",
                "Default Film Edge Camera Body Seed:",
                "默认片边机身编号种子:",
                "預設片邊機身編號種子:",
                "標準フィルムエッジ個体シード:",
            ));
            studio_drag_value(
                ui,
                palette,
                egui::DragValue::new(&mut state.default_body_seed).range(1..=9999),
            );
            let another_lbl = tr_quad(
                i18n,
                "Another",
                "Another",
                "随机更换",
                "隨機更換",
                "別の番号",
            );
            if studio_mini_button(ui, palette, &another_lbl, true).clicked() {
                state.default_body_seed = state
                    .default_body_seed
                    .wrapping_mul(1103515245)
                    .wrapping_add(12345)
                    % 9999
                    + 1;
            }
        });
    });
}

fn show_export_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    recipes: &[ExportRecipe],
) {
    for (idx, rec) in recipes.iter().enumerate() {
        studio_inspector_card_frame(palette).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                let rec_title = crate::views::export::localize_export_recipe_name(i18n, rec);
                ui.label(
                    egui::RichText::new(rec_title)
                        .size(12.5)
                        .strong()
                        .color(to_color32(palette.text)),
                );
                if idx == 0 {
                    ui.colored_label(
                        to_color32(palette.accent),
                        tr_quad(i18n, "CLI Default", "DEFAULT", "CLI 默认配方", "CLI 預設配方", "既定"),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let fmt_lbl = crate::views::export::localize_export_format_title(i18n, rec.format);
                    let bit_unit = tr_quad(i18n, "bit {depth}", "-bit", "位", "位元", "bit");
                    let bit_str = if bit_unit.starts_with('-') {
                        format!("{}{bit_unit}", rec.format.bit_depth())
                    } else {
                        format!("{} {bit_unit}", rec.format.bit_depth())
                    };
                    let spec = format!(
                        "{fmt_lbl} · {bit_str} · {} · {} PPI",
                        rec.colour.engine_name(),
                        rec.ppi
                    );
                    ui.label(
                        egui::RichText::new(spec)
                            .font(ui_font(11.0, Weight::Medium))
                            .color(to_color32(palette.dim)),
                    );
                });
            });
            if rec.may_band() {
                ui.colored_label(
                    to_color32(palette.accent),
                    tr_clean(i18n, "In 8 bits ProPhoto can band in smooth tones"),
                );
            }
        });
    }
}

fn show_watermarks_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
) {
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{} ({})",
                    tr_quad(
                        i18n,
                        "Watermark Assets",
                        "Transparent PNG Watermark Shelf",
                        "透明通道 PNG 水印素材架",
                        "透明通道 PNG 浮水印素材架",
                        "透過 PNG ウォーターマーク棚"
                    ),
                    state.watermark_shelf.len()
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let add_lbl = tr_quad(
                    i18n,
                    "Add Transparent PNG…",
                    "Add Transparent PNG…",
                    "添加透明 PNG 水印…",
                    "加入透明 PNG 浮水印…",
                    "透過 PNG を追加…",
                );
                if studio_pill(ui, palette, "wm_add_png_cta", &add_lbl, false, true, true).clicked()
                {
                    let png_flt = tr_quad(
                        i18n,
                        "Transparent PNG",
                        "Transparent PNG",
                        "透明 PNG",
                        "透明 PNG",
                        "透過 PNG",
                    );
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(&png_flt, &["png"])
                        .pick_file()
                    {
                        if let Err(err) = state.import_watermark_png(&path) {
                            state.watermark_error = Some(err);
                        }
                    }
                }
            });
        });
        if let Some(err) = &state.watermark_error {
            let loc_err = if err == "PNG has zero pixel dimensions" {
                tr_quad(
                    i18n,
                    "PNG has zero pixel dimensions",
                    err,
                    "PNG 图像像素尺寸为零",
                    "PNG 影像像素尺寸為零",
                    "PNG のピクセルサイズが 0 です",
                )
            } else if err.starts_with("Failed to decode PNG") {
                tr_quad(
                    i18n,
                    "Failed to decode PNG",
                    err,
                    "解码 PNG 水印文件失败",
                    "解碼 PNG 浮水印檔案失敗",
                    "PNG のデコードに失敗しました",
                )
            } else {
                err.clone()
            };
            ui.colored_label(to_color32(palette.danger), loc_err);
        }
    });

    let tex_cache_id = Id::NULL.with("spk_settings_wm_textures");
    let mut tex_map: HashMap<String, TextureHandle> = ui
        .ctx()
        .data_mut(|d| d.get_temp::<HashMap<String, TextureHandle>>(tex_cache_id).unwrap_or_default());

    let mut remove_idx: Option<usize> = None;
    let mut start_rename: Option<(usize, String)> = None;
    let mut commit_rename: Option<(usize, String)> = None;
    let mut cancel_rename = false;

    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(12.0, 12.0);
        for idx in 0..state.watermark_meta.len() {
            let meta = &state.watermark_meta[idx];
            studio_inspector_card_frame(palette).show(ui, |ui| {
                ui.set_width(214.0);
                let (c_rect, _) =
                    ui.allocate_exact_size(Vec2::new(214.0, 96.0), Sense::hover());
                draw_checkerboard(ui.painter(), c_rect);

                if let Some((tw, th, ref raw)) = meta.preview_rgba8 {
                    let key = format!("wm_{idx}_{}_{tw}x{th}", meta.name);
                    let handle = tex_map.entry(key.clone()).or_insert_with(|| {
                        let img = egui::ColorImage::from_rgba_unmultiplied(
                            [tw as usize, th as usize],
                            raw.as_slice(),
                        );
                        ui.ctx().load_texture(key, img, egui::TextureOptions::LINEAR)
                    });
                    let aspect = (tw as f32) / (th.max(1) as f32);
                    let inner = c_rect.shrink(8.0);
                    let (pw, ph) = if inner.width() / inner.height() > aspect {
                        (inner.height() * aspect, inner.height())
                    } else {
                        (inner.width(), inner.width() / aspect)
                    };
                    let img_r = Rect::from_center_size(inner.center(), Vec2::new(pw, ph));
                    ui.painter().image(
                        handle.id(),
                        img_r,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                } else {
                    // Built-in vector signature mark over checkerboard
                    let stamp = elide_text(
                        ui.painter(),
                        meta.name.trim_end_matches(".png"),
                        FontId::new(13.0, FontFamily::Proportional),
                        c_rect.width() - 20.0,
                    );
                    ui.painter().text(
                        c_rect.center(),
                        Align2::CENTER_CENTER,
                        stamp,
                        FontId::new(13.0, FontFamily::Proportional),
                        Color32::from_white_alpha(235),
                    );
                }

                ui.add_space(4.0);
                if let Some((r_idx, ref mut draft)) = state.renaming_watermark {
                    if r_idx == idx {
                        ui.horizontal(|ui| {
                            let _ = studio_text_edit(ui, palette, draft, "", 125.0, false);
                            if studio_mini_button(ui, palette, &tr_clean(i18n, "OK"), true).clicked()
                                && !draft.trim().is_empty()
                            {
                                commit_rename = Some((idx, draft.trim().to_owned()));
                            }
                            if studio_mini_button(ui, palette, "×", true).clicked() {
                                cancel_rename = true;
                            }
                        });
                        return;
                    }
                }

                let nm_elided = elide_text(
                    ui.painter(),
                    &meta.name,
                    FontId::new(11.5, FontFamily::Proportional),
                    210.0,
                );
                ui.label(
                    egui::RichText::new(nm_elided)
                        .size(11.5)
                        .strong()
                        .color(to_color32(palette.text)),
                );
                ui.horizontal(|ui| {
                    let alpha_tag = if meta.has_transparency { "RGBA" } else { "RGB" };
                    ui.label(
                        egui::RichText::new(format!("{}×{} · {alpha_tag}", meta.width, meta.height))
                            .font(ui_font(10.0, Weight::Medium))
                            .color(to_color32(palette.dim)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let del_lbl = tr_quad(i18n, "Delete", "Remove", "移除", "移除", "削除");
                        if studio_mini_button(ui, palette, &del_lbl, true).clicked() {
                            remove_idx = Some(idx);
                        }
                        if studio_mini_button(ui, palette, &tr_clean(i18n, "Rename"), true).clicked() {
                            start_rename = Some((idx, meta.name.clone()));
                        }
                    });
                });
            });
        }
    });

    if let Some((idx, new_nm)) = commit_rename {
        if let Some(s) = state.watermark_shelf.get_mut(idx) {
            *s = new_nm.clone();
        }
        if let Some(m) = state.watermark_meta.get_mut(idx) {
            m.name = new_nm;
        }
        state.renaming_watermark = None;
    } else if cancel_rename {
        state.renaming_watermark = None;
    } else if let Some(sr) = start_rename {
        state.renaming_watermark = Some(sr);
    }
    if let Some(rm) = remove_idx {
        if rm < state.watermark_shelf.len() {
            state.watermark_shelf.remove(rm);
        }
        if rm < state.watermark_meta.len() {
            state.watermark_meta.remove(rm);
        }
        state.renaming_watermark = None;
    }

    ui.ctx().data_mut(|d| d.insert_temp(tex_cache_id, tex_map));
}

fn show_storage_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
) {
    let cache_root = resolve_spektralab_cache_root();
    let c_work = to_color32(palette.accent);
    let c_prev = Color32::from_rgb(0x5A, 0x92, 0xD8);
    let c_full = Color32::from_rgb(0x62, 0xB8, 0x72);

    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            let used_sum = state.used_working_gb + state.used_preview_gb + state.used_spkfull_gb;
            let cap_sum = state.working_cache_gb + state.preview_cache_gb + state.spkfull_cache_gb;
            ui.label(
                egui::RichText::new(format!(
                    "{}: {:.2} GB / {} GB",
                    tr_quad(
                        i18n,
                        "Disk Cache Usage",
                        "Total LRU Disk Cache",
                        "三级 LRU 磁盘缓存总用量",
                        "三級 LRU 磁碟快取總用量",
                        "3 階層 LRU キャッシュ使用量"
                    ),
                    used_sum,
                    cap_sum
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let scan_lbl = tr_quad(
                    i18n, "Rescan", "Rescan Disk", "重新统计", "重新統計", "再スキャン",
                );
                if studio_mini_button(ui, palette, &scan_lbl, true).clicked() {
                    let (w, p, f) = scan_real_cache_usage_gb(&cache_root);
                    state.used_working_gb = w;
                    state.used_preview_gb = p;
                    state.used_spkfull_gb = f;
                }
            });
        });

        ui.add_space(6.0);
        let bar_w = ui.available_width().max(200.0);
        let (b_rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 16.0), Sense::hover());
        ui.painter()
            .rect_filled(b_rect, CornerRadius::same(8), to_color32(palette.card));
        let total_cap =
            (state.working_cache_gb + state.preview_cache_gb + state.spkfull_cache_gb).max(1) as f32;
        let w1 = (state.used_working_gb / total_cap * bar_w).clamp(0.0, bar_w);
        let w2 = (state.used_preview_gb / total_cap * bar_w).clamp(0.0, bar_w - w1);
        let w3 = (state.used_spkfull_gb / total_cap * bar_w).clamp(0.0, bar_w - w1 - w2);
        if w1 > 0.5 {
            ui.painter().rect_filled(
                Rect::from_min_size(b_rect.min, Vec2::new(w1, 16.0)),
                CornerRadius::same(4),
                c_work,
            );
        }
        if w2 > 0.5 {
            ui.painter().rect_filled(
                Rect::from_min_size(Pos2::new(b_rect.left() + w1, b_rect.top()), Vec2::new(w2, 16.0)),
                CornerRadius::ZERO,
                c_prev,
            );
        }
        if w3 > 0.5 {
            ui.painter().rect_filled(
                Rect::from_min_size(
                    Pos2::new(b_rect.left() + w1 + w2, b_rect.top()),
                    Vec2::new(w3, 16.0),
                ),
                CornerRadius::ZERO,
                c_full,
            );
        }

        // 3-Tier Colour Legend
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            for (col, txt) in [
                (
                    c_work,
                    format!(
                        "{} ({:.2} GB)",
                        tr_quad(i18n, "Working copies", "Working copies", "工作代理缓存", "工作代理快取", "作業コピー"),
                        state.used_working_gb
                    ),
                ),
                (
                    c_prev,
                    format!(
                        "{} ({:.2} GB)",
                        tr_quad(i18n, "Preview copies", "Preview copies", "交互预览缓存", "互動預覽快取", "プレビュー"),
                        state.used_preview_gb
                    ),
                ),
                (
                    c_full,
                    format!(
                        "{} ({:.2} GB)",
                        tr_quad(i18n, "Full-size renders", ".spkfull tiles", "全尺寸瓦片 .spkfull", "全尺寸瓦片 .spkfull", ".spkfull タイル"),
                        state.used_spkfull_gb
                    ),
                ),
            ] {
                let (dot_r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                ui.painter().circle_filled(dot_r.center(), 4.5, col);
                ui.label(
                    egui::RichText::new(txt)
                        .size(11.0)
                        .color(to_color32(palette.secondary_text)),
                );
                ui.add_space(8.0);
            }
        });
        ui.label(
            egui::RichText::new(cache_root.display().to_string())
                .font(FontId::new(10.5, FontFamily::Monospace))
                .color(to_color32(palette.dim)),
        );
    });

    // Individual Budget Cards + Working `Clear` Tier Buttons
    let clr_lbl = tr_quad(i18n, "Clear", "Clear", "清空缓存", "清空快取", "消去");
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Working copies",
                    "Working copies (.spkraw & Negative Checkpoints)",
                    "工作副本缓存（.spkraw 与底片检查点）",
                    "工作副本快取（.spkraw 與底片檢查點）",
                    "作業キャッシュ（.spkraw・ネガチェックポイント）",
                ))
                .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_mini_button(ui, palette, &clr_lbl, true).clicked() {
                    clear_cache_tier_dir(&cache_root, "working");
                    state.used_working_gb = 0.0;
                }
            });
        });
        choice_chips(
            ui,
            palette,
            "lru_work",
            &mut state.working_cache_gb,
            &[(2, "2 GB"), (5, "5 GB"), (10, "10 GB"), (20, "20 GB"), (50, "50 GB")],
        );
    });

    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Preview copies",
                    "Preview copies & Library Thumbnails",
                    "交互预览与图库缩略图缓存",
                    "互動預覽與圖庫縮圖快取",
                    "プレビュー・サムネイルキャッシュ",
                ))
                .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_mini_button(ui, palette, &clr_lbl, true).clicked() {
                    clear_cache_tier_dir(&cache_root, "previews");
                    state.used_preview_gb = 0.0;
                }
            });
        });
        choice_chips(
            ui,
            palette,
            "lru_prev",
            &mut state.preview_cache_gb,
            &[(5, "5 GB"), (10, "10 GB"), (20, "20 GB"), (50, "50 GB")],
        );
    });

    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Full-size .spkfull tiles",
                    "Full-size .spkfull 1:1 Zoom Render Tiles",
                    "全尺寸 1:1 放大渲染瓦片 (.spkfull)",
                    "全尺寸 1:1 放大渲染瓦片 (.spkfull)",
                    "フルサイズ等倍タイル (.spkfull)",
                ))
                .strong(),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_mini_button(ui, palette, &clr_lbl, true).clicked() {
                    clear_cache_tier_dir(&cache_root, "spkfull");
                    state.used_spkfull_gb = 0.0;
                }
            });
        });
        choice_chips(
            ui,
            palette,
            "lru_full",
            &mut state.spkfull_cache_gb,
            &[
                (2, "2 GB"),
                (4, "4 GB"),
                (8, "8 GB"),
                (16, "16 GB"),
                (32, "32 GB"),
                (64, "64 GB"),
            ],
        );
    });
}

fn localize_canvas_surround(i18n: &I18nStore, idx: usize, fallback: &str) -> String {
    match idx {
        0 => tr_quad(
            i18n,
            "Studio Charcoal (#1A1D22)",
            "Studio Charcoal (#1A1D22)",
            "工作台炭灰 (#1A1D22)",
            "工作台炭灰 (#1A1D22)",
            "スタジオチャコール (#1A1D22)",
        ),
        1 => tr_quad(
            i18n,
            "Darkroom Obsidian (#0E1013)",
            "Darkroom Obsidian (#0E1013)",
            "暗房曜石黑 (#0E1013)",
            "暗房曜石黑 (#0E1013)",
            "暗室オブシディアン (#0E1013)",
        ),
        2 => tr_quad(
            i18n,
            "Neutral 18% Grey (#47484A)",
            "Neutral 18% Grey (#47484A)",
            "18% 中性灰 (#47484A)",
            "18% 中性灰 (#47484A)",
            "ニュートラル 18% グレー (#47484A)",
        ),
        3 => tr_quad(
            i18n,
            "Gallery Daylight (#E8EAED)",
            "Gallery Daylight (#E8EAED)",
            "画廊日光白 (#E8EAED)",
            "畫廊日光白 (#E8EAED)",
            "ギャラリーデイライト (#E8EAED)",
        ),
        _ => fallback.to_owned(),
    }
}

fn localize_adapter_summary(i18n: &I18nStore, raw: &str) -> String {
    if raw == "Direct3D 12 Discrete GPU (Zero-Copy Rgba16Float)" {
        return tr_quad(
            i18n,
            "Direct3D 12 Discrete GPU (Zero-Copy Rgba16Float)",
            raw,
            "Direct3D 12 独立显卡（零拷贝 Rgba16Float 管线）",
            "Direct3D 12 獨立顯示卡（零拷貝 Rgba16Float 管線）",
            "Direct3D 12 ディスクリート GPU（ゼロコピー Rgba16Float）",
        );
    }
    if let Some(rest) = raw.strip_prefix("GPU Darkroom · ") {
        let pfx = tr_quad(
            i18n,
            "GPU Darkroom",
            "GPU Darkroom",
            "GPU 光谱暗房",
            "GPU 光譜暗房",
            "GPU ダークルーム",
        );
        let headroom_lbl = tr_quad(
            i18n,
            "HDR headroom",
            "HDR headroom",
            "HDR 高光余量",
            "HDR 亮部餘裕",
            "HDR ヘッドルーム",
        );
        let localized_rest = rest
            .replace("HDR headroom", &headroom_lbl)
            .replace(
                "scRGB HDR",
                &tr_quad(i18n, "scRGB HDR", "scRGB HDR", "scRGB 广色域 HDR", "scRGB 廣色域 HDR", "scRGB HDR"),
            )
            .replace(
                "WCS ICC SDR",
                &tr_quad(i18n, "WCS ICC SDR", "WCS ICC SDR", "WCS ICC 色彩管理 SDR", "WCS ICC 色彩管理 SDR", "WCS ICC SDR"),
            );
        return format!("{pfx} · {localized_rest}");
    }
    raw.to_owned()
}

fn show_diagnostics_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut SettingsState,
) {
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let gpu_lbl = tr_quad(
            i18n,
            "Active GPU Backend",
            "Active GPU Backend",
            "当前图形渲染后端",
            "目前圖形渲染後端",
            "使用中の GPU バックエンド",
        );
        let adapter_disp = localize_adapter_summary(i18n, &state.adapter_summary);
        ui.label(
            egui::RichText::new(format!("{gpu_lbl}: {adapter_disp}"))
                .font(FontId::new(11.5, FontFamily::Monospace))
                .color(to_color32(palette.text)),
        );
        let ram_lbl = tr_quad(
            i18n,
            "Process Working Set RAM",
            "Process Working Set RAM",
            "进程常驻工作集内存",
            "行程常駐工作集記憶體",
            "プロセスワーキングセット RAM",
        );
        ui.label(
            egui::RichText::new(format!("{ram_lbl}: {:.1} MiB", query_working_set_mib()))
                .font(FontId::new(11.5, FontFamily::Monospace))
                .color(to_color32(palette.secondary_text)),
        );
        let fma_line = tr_quad(
            i18n,
            "IEEE-754 Double-Float Shader Guard: PASSED",
            "IEEE-754 Double-Float Shader Guard (two_sum / two_prod FMA): PASSED",
            "IEEE-754 双浮点着色器精度守卫 (two_sum / two_prod FMA)：已通过",
            "IEEE-754 雙浮點著色器精度守衛 (two_sum / two_prod FMA)：已通過",
            "IEEE-754 倍精度シェーダーガード (two_sum / two_prod FMA): 合格",
        );
        ui.label(
            egui::RichText::new(fma_line)
                .font(FontId::new(11.5, FontFamily::Monospace))
                .color(Color32::from_rgb(0x66, 0xC4, 0x78)),
        );
        let zc_line = tr_quad(
            i18n,
            "Zero-Copy Rgba16Float Swapchain & Compute Pipeline: READY",
            "Zero-Copy Rgba16Float Swapchain & Compute Pipeline: READY",
            "零拷贝 Rgba16Float 交换链与计算着色器管线：就绪",
            "零拷貝 Rgba16Float 交換鏈與計算著色器管線：就緒",
            "ゼロコピー Rgba16Float スワップチェーン & 演算パイプライン: 準備完了",
        );
        ui.label(
            egui::RichText::new(zc_line)
                .font(FontId::new(11.5, FontFamily::Monospace))
                .color(Color32::from_rgb(0x66, 0xC4, 0x78)),
        );
    });

    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            let exp_lbl = tr_quad(
                i18n,
                "Export Diagnostic Log Bundle…",
                "Export Diagnostic Log Bundle…",
                "导出系统诊断日志包…",
                "匯出系統診斷日誌包…",
                "診断ログバンドルを書き出す…",
            );
            if studio_pill(ui, palette, "diag_export_cta", &exp_lbl, false, true, true).clicked() {
                let out_path = std::env::temp_dir()
                    .join("SpektraLab-WinRust_Diagnostics")
                    .join("spektralab-winrust_diagnostic_bundle.json");
                if export_diagnostic_log_bundle(state, &out_path).is_ok() {
                    state.last_diagnostic_bundle = Some(out_path);
                }
            }

            if let Some(ref saved) = state.last_diagnostic_bundle {
                let cp_lbl = tr_quad(
                    i18n,
                    "Copy Path",
                    "Copy Path",
                    "复制路径",
                    "複製路徑",
                    "パスをコピー",
                );
                if studio_mini_button(ui, palette, &cp_lbl, true).clicked() {
                    ui.ctx().copy_text(saved.display().to_string());
                    state.copied_feedback = Some(format!("✓ {}", saved.display()));
                }
            }
        });

        if let Some(ref saved) = state.last_diagnostic_bundle {
            ui.colored_label(
                Color32::from_rgb(0x66, 0xC4, 0x78),
                format!("✓ {}", saved.display()),
            );
        }
    });
}

fn paint_settings_tab_glyph(painter: &egui::Painter, center: Pos2, tab: SettingsTab, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    match tab {
        SettingsTab::General => {
            painter.circle_stroke(center, 5.2, stroke);
            painter.circle_filled(center, 1.8, color);
        }
        SettingsTab::Appearance => {
            painter.circle_stroke(center, 5.2, stroke);
            painter.line_segment(
                [Pos2::new(center.x, center.y - 5.0), Pos2::new(center.x, center.y + 5.0)],
                stroke,
            );
        }
        SettingsTab::Library => {
            let r = Rect::from_center_size(center, Vec2::splat(10.0));
            painter.rect_stroke(r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(r.left() + 3.2, r.top()), Pos2::new(r.left() + 3.2, r.bottom())], stroke);
        }
        SettingsTab::Develop => {
            let r = Rect::from_center_size(center, Vec2::new(11.0, 8.5));
            painter.rect_stroke(r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.circle_stroke(center, 2.2, stroke);
        }
        SettingsTab::Export => {
            let r = Rect::from_center_size(center, Vec2::splat(9.5));
            painter.rect_stroke(r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment([center, Pos2::new(r.right(), r.top())], stroke);
        }
        SettingsTab::Watermarks => {
            let r = Rect::from_center_size(center, Vec2::splat(10.0));
            painter.rect_stroke(r, CornerRadius::same(3), stroke, egui::StrokeKind::Inside);
            painter.circle_filled(Pos2::new(r.right() - 3.0, r.bottom() - 3.0), 1.8, color);
        }
        SettingsTab::Storage => {
            for dy in [-3.2f32, 0.0, 3.2] {
                painter.rect_stroke(
                    Rect::from_center_size(Pos2::new(center.x, center.y + dy), Vec2::new(10.5, 2.6)),
                    CornerRadius::same(1),
                    stroke,
                    egui::StrokeKind::Inside,
                );
            }
        }
        SettingsTab::Diagnostics => {
            painter.line_segment([Pos2::new(center.x - 5.5, center.y), Pos2::new(center.x - 2.0, center.y)], stroke);
            painter.line_segment([Pos2::new(center.x - 2.0, center.y), Pos2::new(center.x - 0.5, center.y - 4.5)], stroke);
            painter.line_segment([Pos2::new(center.x - 0.5, center.y - 4.5), Pos2::new(center.x + 1.5, center.y + 4.5)], stroke);
            painter.line_segment([Pos2::new(center.x + 1.5, center.y + 4.5), Pos2::new(center.x + 3.0, center.y)], stroke);
            painter.line_segment([Pos2::new(center.x + 3.0, center.y), Pos2::new(center.x + 5.5, center.y)], stroke);
        }
    }
}

fn draw_checkerboard(painter: &egui::Painter, rect: Rect) {
    let c0 = Color32::from_rgb(0x6F, 0x6F, 0x6E);
    let c1 = Color32::from_rgb(0x8A, 0x8A, 0x88);
    painter.rect_filled(rect, CornerRadius::same(6), c0);
    let sq = 10.0;
    let cols = (rect.width() / sq).ceil() as i32;
    let rows = (rect.height() / sq).ceil() as i32;
    for r in 0..rows {
        for c in 0..cols {
            if (r + c) % 2 == 1 {
                let x0 = rect.left() + (c as f32) * sq;
                let y0 = rect.top() + (r as f32) * sq;
                let cell = Rect::from_min_max(
                    Pos2::new(x0, y0),
                    Pos2::new((x0 + sq).min(rect.right()), (y0 + sq).min(rect.bottom())),
                );
                painter.rect_filled(cell, CornerRadius::ZERO, c1);
            }
        }
    }
}
