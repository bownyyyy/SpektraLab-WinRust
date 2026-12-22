//! Multi-weight studio typography helpers matching macOS SpektraLab (`Theme.Font.ui`).
//!
//! - Default `FontFamily::Proportional` maps to **Medium** (`wght = 500`), matching SwiftUI's
//!   `Theme.Font.ui(size, weight = .medium)`.
//! - Explicit weight families (`ui-regular` = 400, `ui-medium` = 500, `ui-semibold` = 600,
//!   `ui-bold` = 700) use Windows 11 `SegUIVar.ttf` (`wght` variable axis) with static
//!   `segoeui.ttf` / `seguisb.ttf` / `segoeuib.ttf` fallback, plus weight-matched CJK UI faces
//!   (`msyh.ttc` / `msyhbd.ttc` index 1, `msjh.ttc` / `msjhbd.ttc` index 1, `YuGothM.ttc` /
//!   `YuGothB.ttc`, `malgun.ttf` / `malgunbd.ttf`) and `Segoe UI Symbol`.

use egui::{FontFamily, FontId};

/// Named font family for Regular (`wght = 400`) UI copy.
pub const FAMILY_REGULAR: &str = "ui-regular";
/// Named font family for Medium (`wght = 500`) UI copy (also bound to `FontFamily::Proportional`).
pub const FAMILY_MEDIUM: &str = "ui-medium";
/// Named font family for Semibold (`wght = 600`) labels, headers, values, and selected pills.
pub const FAMILY_SEMIBOLD: &str = "ui-semibold";
/// Named font family for Bold (`wght = 700`) emphasis and page titles.
pub const FAMILY_BOLD: &str = "ui-bold";

/// Studio UI font weight matching `Theme.Font.ui(size, weight)` in macOS SpektraLab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Weight {
    Regular,
    #[default]
    Medium,
    Semibold,
    Bold,
}

impl Weight {
    /// Returns the `egui::FontFamily` registered by [`crate::configure_windows_fonts_for_locale_spec`].
    #[inline]
    pub fn family(self) -> FontFamily {
        match self {
            Self::Regular => FontFamily::Name(FAMILY_REGULAR.into()),
            Self::Medium => FontFamily::Name(FAMILY_MEDIUM.into()),
            Self::Semibold => FontFamily::Name(FAMILY_SEMIBOLD.into()),
            Self::Bold => FontFamily::Name(FAMILY_BOLD.into()),
        }
    }
}

/// Constructs a studio UI [`FontId`] with explicit `size` (logical px) and [`Weight`].
#[inline]
pub fn ui_font(size: f32, w: Weight) -> FontId {
    FontId::new(size, w.family())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::configure_windows_fonts;
    use egui::{Color32, FontData, RawInput};
    use std::path::PathBuf;

    #[test]
    fn verify_seguivar_variation_axes_and_digit_widths() {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".to_owned());
        let var_path = PathBuf::from(&windir).join("Fonts").join("SegUIVar.ttf");
        if var_path.exists() {
            let bytes = std::fs::read(&var_path).expect("read SegUIVar.ttf");
            let fd = FontData::from_owned(bytes);
            let axes = fd.variation_axes();
            println!("SegUIVar.ttf variation axes ({}):", axes.len());
            for ax in &axes {
                println!(
                    "  tag={} name={:?} range={:?} default={} hidden={}",
                    ax.tag, ax.name, ax.range, ax.default, ax.hidden
                );
            }
            let wght = axes
                .iter()
                .find(|a| a.tag.into_bytes() == *b"wght")
                .expect("SegUIVar.ttf should expose wght axis");
            assert!(wght.range.min <= 400.0 && wght.range.max >= 700.0);
        }

        let ctx = egui::Context::default();
        configure_windows_fonts(&ctx);
        let mut out = ctx.run_ui(RawInput::default(), |ui| {
            for (label, weight) in [
                ("Regular(400)", Weight::Regular),
                ("Medium(500)", Weight::Medium),
                ("Semibold(600)", Weight::Semibold),
                ("Bold(700)", Weight::Bold),
            ] {
                let mut widths = Vec::new();
                for d in '0'..='9' {
                    let g = ui.painter().layout_no_wrap(
                        d.to_string(),
                        ui_font(12.0, weight),
                        Color32::WHITE,
                    );
                    widths.push((d, g.size().x));
                }
                let min_w = widths.iter().map(|(_, w)| *w).fold(f32::INFINITY, f32::min);
                let max_w = widths.iter().map(|(_, w)| *w).fold(0.0f32, f32::max);
                println!("{label} @ 12px digit widths (min={min_w:.3}, max={max_w:.3}): {widths:?}");
                assert!(min_w > 0.0, "digits must render with positive width");
            }

            // Also verify 10-digit strings and CJK render non-zero width in every weight family
            for weight in [Weight::Regular, Weight::Medium, Weight::Semibold, Weight::Bold] {
                let g_zh = ui.painter().layout_no_wrap(
                    "胶片曝光 5167 K".to_owned(),
                    ui_font(13.0, weight),
                    Color32::WHITE,
                );
                assert!(g_zh.size().x > 30.0);
                let g_sym = ui.painter().layout_no_wrap(
                    "★✓←→".to_owned(),
                    ui_font(12.0, weight),
                    Color32::WHITE,
                );
                assert!(g_sym.size().x > 10.0);
            }
        });
        out.textures_delta.clear();
    }

    /// Built-in CJK locales declare `_meta.fonts` (zh-Hans → "Microsoft YaHei UI"), which claims
    /// `msyh.ttc` under a `custom_pack_font_N` key. The Semibold/Bold families must still resolve
    /// a heavy CJK face (`msyhbd.ttc` etc.) instead of silently falling back to the regular one.
    #[test]
    fn semibold_family_uses_heavy_cjk_face_for_builtin_locale_meta_fonts() {
        let windir = std::env::var("WINDIR").unwrap_or_else(|_| r"C:\Windows".to_owned());
        let fonts_dir = PathBuf::from(windir).join("Fonts");
        let cases: [(&str, &[&str], &str); 3] = [
            ("zh-Hans", &["Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"], "msyhbd.ttc"),
            ("zh-Hant", &["Microsoft JhengHei UI", "Microsoft JhengHei", "Segoe UI"], "msjhbd.ttc"),
            ("zh-Hans", &[], "msyhbd.ttc"),
        ];
        for (locale, meta_fonts, heavy_file) in cases {
            if !fonts_dir.join(heavy_file).exists() {
                continue;
            }
            let custom: Vec<String> = meta_fonts.iter().map(|s| (*s).to_owned()).collect();
            let defs = crate::build_windows_font_definitions(locale, &custom);
            let regular = &defs.families[&Weight::Medium.family()];
            for w in [Weight::Semibold, Weight::Bold] {
                let heavy = &defs.families[&w.family()];
                let heavy_cjk: Vec<&String> =
                    heavy.iter().filter(|k| k.ends_with("_semi") || k.ends_with("_bold")).collect();
                assert!(
                    !heavy_cjk.is_empty(),
                    "{locale} {meta_fonts:?}: {w:?} chain {heavy:?} has no heavy CJK face (regular chain {regular:?})"
                );
            }
        }
    }
}
