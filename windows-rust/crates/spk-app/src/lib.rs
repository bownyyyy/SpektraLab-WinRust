//! `spk-app` (Worker 5: `@ui-studio`) — Native Windows 11 `eframe` / `egui 0.38` darkroom studio
//! application for `SpektraLab` 2.5.0:
//! - Single-window studio shell (`Library`, `Develop`, `Edit`), `35 px` `TopToolbar`, `22 px`
//!   zero-ellipsis `BottomInfoStrip`, Win32 `DWMWA_USE_IMMERSIVE_DARK_MODE` dark titlebar, and
//!   `%WINDIR%\Fonts` CJK + tabular monospace font stack
//! - `ZeroCopyGpuCanvas` (`egui_wgpu::Renderer::register_native_texture`), physical mm `Light Table`,
//!   `ImportScreen`, `ExportScreen` (`File` + 13-paper `Print Layout`), `EditHistorySheet`,
//!   `PresetAndLutSheet`, 8-tab `SettingsScreen`, full Capture One shortcut table, and automated
//!   `1440x900` Direct3D 12 `--capture-screenshots` renderer.

pub mod canvas;
pub mod gpu_pipeline;
pub mod sample_photo;
pub mod screenshot;
pub mod shell;
pub mod shortcuts;
pub mod toolbar;
pub mod typography;
pub mod views;
pub mod widgets;
pub mod win32_window;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use egui::epaint::text::{Blob, FontTweak, VariationCoords};
use parking_lot::Mutex;
use spk_contracts::i18n::{Language, LocaleDescriptor};
use spk_contracts::theme::{
    resolve_windows_font_fallback_chain, resolve_windows_fonts_for_descriptor, AppearanceTheme,
    Rgba8, StudioPalette,
};

pub use screenshot::{capture_studio_screenshots, capture_studio_screenshots_for_locale};
pub use shell::{ActiveCover, PhotoTimeline, SpektraLabShell};
pub use toolbar::StudioMode;
pub use typography::{ui_font, Weight};
pub use views::develop::DevelopStep;

/// Process-wide cache of raw `%WINDIR%\Fonts` file blobs so multi-weight families and locale
/// switches share immutable font buffers without re-reading multi-megabyte TTC files from disk.
fn load_cached_font_blob(path: &Path) -> Option<Blob> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Option<Blob>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock();
    if let Some(existing) = guard.get(path) {
        return existing.clone();
    }
    let loaded = std::fs::read(path)
        .ok()
        .map(|bytes| Arc::new(bytes) as Blob);
    guard.insert(path.to_path_buf(), loaded.clone());
    loaded
}

/// Safely returns `preferred_index` if `blob` is a TrueType Collection (`ttcf`) with enough faces,
/// otherwise falls back to face `0`.
fn safe_ttc_face_index(blob: &Blob, preferred_index: u32) -> u32 {
    if preferred_index == 0 {
        return 0;
    }
    let bytes = (**blob).as_ref();
    if bytes.len() >= 12 && &bytes[0..4] == b"ttcf" {
        let num_faces = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        if preferred_index < num_faces {
            return preferred_index;
        }
    }
    0
}

/// Preferred TTC face index for regular/medium UI rendering (e.g. `Microsoft YaHei UI` = index 1
/// in `msyh.ttc`, `Microsoft JhengHei UI` = index 1 in `msjh.ttc`, `Yu Gothic UI` = index 1 in
/// `YuGothM.ttc`).
fn preferred_ui_face_index(path: &Path) -> u32 {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match fname.as_str() {
        "msyh.ttc" | "msyhbd.ttc" | "msjh.ttc" | "msjhbd.ttc" | "yugothm.ttc" => 1,
        _ => 0,
    }
}

/// Returns candidate `(filename, preferred_face_index)` entries for the Semibold or Bold variant of
/// the regular font file a fallback key resolved to.
///
/// Keyed by the resolved **file name**, not the logical chain key: built-in locales declare
/// `_meta.fonts` (e.g. zh-Hans → "Microsoft YaHei UI"), which claims `msyh.ttc` under a
/// `custom_pack_font_N` key and dedups the later `msyh_cjk` entry away.
fn heavy_font_candidates(regular_file: &str, is_bold: bool) -> &'static [(&'static str, u32)] {
    match regular_file.to_ascii_lowercase().as_str() {
        "msyh.ttc" | "msyh.ttf" => &[("msyhbd.ttc", 1), ("msyhbd.ttf", 0)],
        "msjh.ttc" | "msjh.ttf" => &[("msjhbd.ttc", 1), ("msjhbd.ttf", 0)],
        // `YuGothB.ttc` packs: [0] Yu Gothic Bold, [1] Yu Gothic UI Bold, [2] Yu Gothic UI Semibold.
        "yugothm.ttc" | "yugothr.ttc" if is_bold => &[("YuGothB.ttc", 1)],
        "yugothm.ttc" | "yugothr.ttc" => &[("YuGothB.ttc", 2), ("YuGothB.ttc", 1)],
        "meiryo.ttc" => &[("meiryob.ttc", 0)],
        "malgun.ttf" => &[("malgunbd.ttf", 0)],
        "segoeui.ttf" if is_bold => &[("segoeuib.ttf", 0)],
        "segoeui.ttf" => &[("seguisb.ttf", 0)],
        _ => &[],
    }
}

/// Loads native Windows 11 multi-weight UI (`SegUIVar.ttf` / static Segoe UI), CJK (`zh-Hans`,
/// `zh-Hant`, `ja`, `ko`), and monospace fonts directly from `%WINDIR%\Fonts` without enabling
/// `eframe`'s `system_fonts` (`parlance@0.1.2`) feature.
pub fn configure_windows_fonts(ctx: &egui::Context) {
    configure_windows_fonts_for_locale_spec(ctx, "zh-Hans", &[]);
}

/// Loads Windows 11 multi-weight UI (`Segoe UI Variable` / `Segoe UI`) + Monospace
/// (`Cascadia Mono` / `Consolas`) + regional CJK UI fallbacks (`Microsoft YaHei UI`,
/// `Microsoft JhengHei UI`, `Yu Gothic UI`, `Malgun Gothic`), prioritizing the active language.
pub fn configure_windows_fonts_for_language(ctx: &egui::Context, lang: Language) {
    configure_windows_fonts_for_locale_spec(ctx, lang.code(), &[]);
}

/// Configures Windows 11 multi-weight UI families, custom `_meta.fonts`, CJK/Hangul UI faces,
/// and Monospace fallback chains from an active [`LocaleDescriptor`].
pub fn configure_windows_fonts_for_locale(ctx: &egui::Context, desc: &LocaleDescriptor) {
    let _ = resolve_windows_fonts_for_descriptor(desc);
    configure_windows_fonts_for_locale_spec(ctx, &desc.code, &desc.font_families);
}

/// Dynamically configures `%WINDIR%\Fonts` multi-weight UI families (`Proportional` = Medium 500,
/// `ui-regular` = 400, `ui-medium` = 500, `ui-semibold` = 600, `ui-bold` = 700), regional CJK UI
/// fallbacks (`msyh.ttc` / `msyhbd.ttc` index 1, etc.), `_meta.fonts` custom families, and
/// `Monospace` for any built-in or external BCP-47 locale.
pub fn configure_windows_fonts_for_locale_spec(
    ctx: &egui::Context,
    locale_code: &str,
    custom_font_families: &[String],
) {
    ctx.set_fonts(build_windows_font_definitions(locale_code, custom_font_families));
}

/// Builds the multi-weight `%WINDIR%\Fonts` [`egui::FontDefinitions`] used by
/// [`configure_windows_fonts_for_locale_spec`].
pub fn build_windows_font_definitions(
    locale_code: &str,
    custom_font_families: &[String],
) -> egui::FontDefinitions {
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".to_owned());
    let fonts_dir = PathBuf::from(windir).join("Fonts");
    let mut fonts = egui::FontDefinitions::default();
    let builtin_prop_tail = fonts
        .families
        .get(&egui::FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();

    // 1. Primary Latin UI font stack:
    //    Prefer Windows 11 `SegUIVar.ttf` (Segoe UI Variable) with explicit `wght` variation coords
    //    (400 Regular, 500 Medium, 600 Semibold, 700 Bold). Fallback to static `segoeui.ttf` /
    //    `seguisb.ttf` / `segoeuib.ttf` if `SegUIVar.ttf` is unavailable.
    let (reg_primary, med_primary, semi_primary, bold_primary) =
        if let Some(var_blob) = load_cached_font_blob(&fonts_dir.join("SegUIVar.ttf")) {
            let make_var = |wght: f32| {
                Arc::new(
                    egui::FontData::from_blob(Arc::clone(&var_blob), 0).tweak(FontTweak {
                        coords: VariationCoords::new([(b"wght", wght)]),
                        ..Default::default()
                    }),
                )
            };
            fonts
                .font_data
                .insert("segoe_ui_regular".to_owned(), make_var(400.0));
            fonts
                .font_data
                .insert("segoe_ui_medium".to_owned(), make_var(500.0));
            fonts
                .font_data
                .insert("segoe_ui_semibold".to_owned(), make_var(600.0));
            fonts
                .font_data
                .insert("segoe_ui_bold".to_owned(), make_var(700.0));
            (
                Some("segoe_ui_regular".to_owned()),
                Some("segoe_ui_medium".to_owned()),
                Some("segoe_ui_semibold".to_owned()),
                Some("segoe_ui_bold".to_owned()),
            )
        } else {
            let reg = load_cached_font_blob(&fonts_dir.join("segoeui.ttf")).map(|blob| {
                fonts.font_data.insert(
                    "segoe_ui_regular".to_owned(),
                    Arc::new(egui::FontData::from_blob(blob, 0)),
                );
                "segoe_ui_regular".to_owned()
            });
            let med = reg.clone();
            let semi = load_cached_font_blob(&fonts_dir.join("seguisb.ttf"))
                .map(|blob| {
                    fonts.font_data.insert(
                        "segoe_ui_semibold".to_owned(),
                        Arc::new(egui::FontData::from_blob(blob, 0)),
                    );
                    "segoe_ui_semibold".to_owned()
                })
                .or_else(|| reg.clone());
            let bold = load_cached_font_blob(&fonts_dir.join("segoeuib.ttf"))
                .map(|blob| {
                    fonts.font_data.insert(
                        "segoe_ui_bold".to_owned(),
                        Arc::new(egui::FontData::from_blob(blob, 0)),
                    );
                    "segoe_ui_bold".to_owned()
                })
                .or_else(|| semi.clone());
            (reg, med, semi, bold)
        };

    // 2. Monospace (`Cascadia Mono` / `Consolas`) for code / log / path / shortcut contexts
    for (key, filename) in [
        ("cascadia_mono", "CascadiaMono.ttf"),
        ("consolas", "consola.ttf"),
    ] {
        if let Some(blob) = load_cached_font_blob(&fonts_dir.join(filename)) {
            fonts
                .font_data
                .insert(key.to_owned(), Arc::new(egui::FontData::from_blob(blob, 0)));
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, key.to_owned());
            break;
        }
    }

    // 3. Dynamic locale + `_meta.fonts` multi-script fallback chains for regular/medium,
    //    semibold, and bold families (`msyh.ttc` index 1 = YaHei UI, `msyhbd.ttc` index 1 = YaHei UI Bold).
    let fallback_chain = resolve_windows_font_fallback_chain(locale_code, custom_font_families);
    let mut reg_cjk_keys: Vec<String> = Vec::new();
    let mut semi_cjk_keys: Vec<String> = Vec::new();
    let mut bold_cjk_keys: Vec<String> = Vec::new();

    for (key, candidates) in fallback_chain {
        let mut resolved_reg: Option<String> = None;
        let mut resolved_file = String::new();
        for cand in &candidates {
            let cand_path = {
                let p = PathBuf::from(cand);
                if p.is_absolute() {
                    p
                } else {
                    fonts_dir.join(cand)
                }
            };
            if let Some(blob) = load_cached_font_blob(&cand_path) {
                let face_idx = safe_ttc_face_index(&blob, preferred_ui_face_index(&cand_path));
                fonts
                    .font_data
                    .insert(key.clone(), Arc::new(egui::FontData::from_blob(blob, face_idx)));
                resolved_reg = Some(key.clone());
                resolved_file = cand_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_owned();
                break;
            }
        }

        let Some(reg_key) = resolved_reg else {
            continue;
        };

        reg_cjk_keys.push(reg_key.clone());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push(reg_key.clone());

        let mut resolve_heavy = |suffix: &str, is_bold: bool| -> String {
            for &(fname, pref_idx) in heavy_font_candidates(&resolved_file, is_bold) {
                if let Some(blob) = load_cached_font_blob(&fonts_dir.join(fname)) {
                    let face_idx = safe_ttc_face_index(&blob, pref_idx);
                    let heavy_key = format!("{key}_{suffix}");
                    fonts.font_data.insert(
                        heavy_key.clone(),
                        Arc::new(egui::FontData::from_blob(blob, face_idx)),
                    );
                    return heavy_key;
                }
            }
            reg_key.clone()
        };

        let semi_key = resolve_heavy("semi", false);
        let bold_key = if heavy_font_candidates(&resolved_file, true)
            == heavy_font_candidates(&resolved_file, false)
        {
            semi_key.clone()
        } else {
            resolve_heavy("bold", true)
        };
        semi_cjk_keys.push(semi_key);
        bold_cjk_keys.push(bold_key);
    }

    // 4. Symbol fallback (`Segoe UI Symbol`) for stars `★`, checkmarks `✓`, arrows `←`/`→`, etc.
    let sym_key = load_cached_font_blob(&fonts_dir.join("seguisym.ttf")).map(|blob| {
        fonts
            .font_data
            .insert("segoe_sym".to_owned(), Arc::new(egui::FontData::from_blob(blob, 0)));
        "segoe_sym".to_owned()
    });
    if let Some(ref sk) = sym_key {
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push(sk.clone());
    }

    // 5. Assemble each UI family: [primary Latin weight] + [locale CJK chain] + [segoe_sym] + [builtin tail]
    let build_ui_chain = |primary: Option<&String>, cjk_keys: &[String]| -> Vec<String> {
        let mut chain = Vec::with_capacity(1 + cjk_keys.len() + 1 + builtin_prop_tail.len());
        if let Some(p) = primary {
            chain.push(p.clone());
        }
        chain.extend(cjk_keys.iter().cloned());
        if let Some(ref sk) = sym_key {
            chain.push(sk.clone());
        }
        for b in &builtin_prop_tail {
            if !chain.contains(b) {
                chain.push(b.clone());
            }
        }
        chain
    };

    let regular_chain = build_ui_chain(reg_primary.as_ref(), &reg_cjk_keys);
    let medium_chain = build_ui_chain(med_primary.as_ref(), &reg_cjk_keys);
    let semibold_chain = build_ui_chain(semi_primary.as_ref(), &semi_cjk_keys);
    let bold_chain = build_ui_chain(bold_primary.as_ref(), &bold_cjk_keys);

    // Default `FontFamily::Proportional` is Medium (500) to match Mac's `Theme.Font.ui` default.
    fonts
        .families
        .insert(egui::FontFamily::Proportional, medium_chain.clone());
    fonts
        .families
        .insert(Weight::Regular.family(), regular_chain);
    fonts
        .families
        .insert(Weight::Medium.family(), medium_chain);
    fonts
        .families
        .insert(Weight::Semibold.family(), semibold_chain);
    fonts
        .families
        .insert(Weight::Bold.family(), bold_chain);

    fonts
}

/// Resolves `AppearanceTheme::System` against the live Windows 11 `AppsUseLightTheme` personalization
/// setting (`egui::Context::system_theme` first, then zero-overhead Win32 `RegGetValueW` fallback).
pub fn resolve_effective_appearance(ctx: &egui::Context, pref: AppearanceTheme) -> AppearanceTheme {
    match pref {
        AppearanceTheme::Dark => AppearanceTheme::Dark,
        AppearanceTheme::Light => AppearanceTheme::Light,
        AppearanceTheme::System => {
            if let Some(sys) = ctx.system_theme() {
                return match sys {
                    egui::Theme::Light => AppearanceTheme::Light,
                    egui::Theme::Dark => AppearanceTheme::Dark,
                };
            }
            #[cfg(windows)]
            {
                if windows_apps_use_light_theme() == Some(true) {
                    return AppearanceTheme::Light;
                }
            }
            AppearanceTheme::Dark
        }
    }
}

#[cfg(windows)]
fn windows_apps_use_light_theme() -> Option<bool> {
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lpsubkey: *const u16,
            lpvalue: *const u16,
            dwflags: u32,
            pdwtype: *mut u32,
            pvdata: *mut u32,
            pcbdata: *mut u32,
        ) -> i32;
    }
    const HKEY_CURRENT_USER_VAL: isize = -2147483647i32 as isize; // 0x80000001
    const RRF_RT_REG_DWORD: u32 = 0x0000_0010;

    let subkey: Vec<u16> = "Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize\0"
        .encode_utf16()
        .collect();
    let value_name: Vec<u16> = "AppsUseLightTheme\0".encode_utf16().collect();
    let mut data: u32 = 0;
    let mut cb: u32 = std::mem::size_of::<u32>() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER_VAL,
            subkey.as_ptr(),
            value_name.as_ptr(),
            RRF_RT_REG_DWORD,
            std::ptr::null_mut(),
            &mut data,
            &mut cb,
        )
    };
    if status == 0 {
        Some(data != 0)
    } else {
        None
    }
}

#[inline]
pub fn to_color32(c: Rgba8) -> egui::Color32 {
    egui::Color32::from_rgba_unmultiplied(c.0[0], c.0[1], c.0[2], c.0[3])
}

/// Applies the exact `SpektraLab` studio palette (`StudioPalette::DARK` or `StudioPalette::LIGHT`) to `egui`.
/// Selection fill ALWAYS uses `#FFFFFF` `palette.selection` (never amber `#E1A95F` accent).
pub fn apply_studio_palette(ctx: &egui::Context, palette: &StudioPalette) {
    let is_light = palette.is_light();
    let theme = if is_light {
        egui::Theme::Light
    } else {
        egui::Theme::Dark
    };
    let mut style = (*ctx.style_of(theme)).clone();
    let mut visuals = if is_light {
        egui::Visuals::light()
    } else {
        egui::Visuals::dark()
    };

    visuals.panel_fill = to_color32(palette.panel);
    visuals.window_fill = to_color32(palette.plot);
    visuals.extreme_bg_color = to_color32(palette.recessed_track());
    visuals.faint_bg_color = to_color32(palette.plot);
    visuals.override_text_color = None;

    // Selection invariant: ALWAYS `#FFFFFF` (`palette.selection`) with `#0F0E0E` (`palette.on_selection`)!
    visuals.selection.bg_fill = to_color32(palette.selection);
    visuals.selection.stroke = egui::Stroke::new(1.0, to_color32(palette.on_selection));

    visuals.window_corner_radius = egui::CornerRadius::same(10);
    visuals.menu_corner_radius = egui::CornerRadius::same(8);
    visuals.window_stroke = egui::Stroke::new(1.0, to_color32(palette.rule));
    visuals.popup_shadow = egui::Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: egui::Color32::from_black_alpha(if is_light { 42 } else { 135 }),
    };

    visuals.widgets.noninteractive.bg_fill = to_color32(palette.plot);
    visuals.widgets.noninteractive.weak_bg_fill = to_color32(palette.plot);
    visuals.widgets.noninteractive.bg_stroke = egui::Stroke::new(1.0, to_color32(palette.rule));
    visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, to_color32(palette.text));
    visuals.widgets.noninteractive.corner_radius = egui::CornerRadius::same(6);

    visuals.widgets.inactive.bg_fill = to_color32(palette.card);
    visuals.widgets.inactive.weak_bg_fill = to_color32(palette.card);
    visuals.widgets.inactive.bg_stroke =
        egui::Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45));
    visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, to_color32(palette.text));
    visuals.widgets.inactive.corner_radius = egui::CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = to_color32(palette.card_hover());
    visuals.widgets.hovered.weak_bg_fill = to_color32(palette.card_hover());
    visuals.widgets.hovered.bg_stroke = egui::Stroke::new(1.0, to_color32(palette.rule));
    visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.0, to_color32(palette.text));
    visuals.widgets.hovered.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.hovered.expansion = 0.0;

    visuals.widgets.open.bg_fill = to_color32(palette.card_hover());
    visuals.widgets.open.weak_bg_fill = to_color32(palette.card_hover());
    visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, to_color32(palette.rule));
    visuals.widgets.open.fg_stroke = egui::Stroke::new(1.0, to_color32(palette.text));
    visuals.widgets.open.corner_radius = egui::CornerRadius::same(6);

    visuals.widgets.active.bg_fill = to_color32(palette.card_active());
    visuals.widgets.active.weak_bg_fill = to_color32(palette.card_active());
    visuals.widgets.active.bg_stroke =
        egui::Stroke::new(1.0, to_color32(palette.selection_frame));
    visuals.widgets.active.fg_stroke = egui::Stroke::new(1.0, to_color32(palette.text));
    visuals.widgets.active.corner_radius = egui::CornerRadius::same(6);
    visuals.widgets.active.expansion = 0.0;

    // Sleek floating macOS/Studio-style thin scrollbars & compact spacing
    style.spacing.button_padding = egui::vec2(10.0, 4.0);
    style.spacing.menu_margin = egui::Margin::same(6);
    style.spacing.scroll.floating = true;
    style.spacing.scroll.bar_width = 6.0;
    style.spacing.scroll.bar_inner_margin = 2.0;
    style.spacing.scroll.bar_outer_margin = 2.0;
    style.visuals = visuals;

    ctx.set_theme(theme);
    ctx.set_style_of(theme, style);
}
