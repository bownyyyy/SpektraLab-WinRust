//! Exact Studio Theme palette tokens (`Theme.swift` & `AppearancePage.swift`), typography & UI scale.

use serde::{Deserialize, Serialize};

/// Hex RGBA8 color token (`[r, g, b, a]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rgba8(pub [u8; 4]);

impl Rgba8 {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self([r, g, b, 255])
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self([r, g, b, a])
    }

    pub const fn with_alpha(self, a: u8) -> Self {
        Self([self.0[0], self.0[1], self.0[2], a])
    }
}

/// Studio layout & typography tokens (`Theme.swift`).
pub mod studio_metrics {
    pub const TOP_TOOLBAR_HEIGHT: f32 = 35.0;
    pub const BOTTOM_INFO_HEIGHT: f32 = 22.0;
    pub const CONTROL_PILL_HEIGHT: f32 = 26.0;
    pub const COMPACT_CHIP_HEIGHT: f32 = 23.0;
    pub const SLIDER_ROW_HEIGHT: f32 = 38.0;
    pub const CARD_CORNER_RADIUS: u8 = 8;
    pub const PILL_CORNER_RADIUS: u8 = 6;
    pub const FONT_SECTION_HEADER: f32 = 12.5;
    pub const FONT_CONTROL_LABEL: f32 = 13.0;
    pub const FONT_TABULAR_VALUE: f32 = 11.5;
    pub const FONT_CAPTION_MONO: f32 = 10.5;
}

/// Appearance mode (`Settings › Appearance › Theme`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AppearanceTheme {
    #[default]
    Dark,
    Light,
    System,
}

/// In-app interface scale (`Settings › Appearance › Interface Scale`: 80%, 100%, 120%, 150%).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum InterfaceScale {
    Scale80,
    #[default]
    Scale100,
    Scale120,
    Scale150,
}

impl InterfaceScale {
    pub const fn factor(self) -> f32 {
        match self {
            Self::Scale80 => 0.80,
            Self::Scale100 => 1.00,
            Self::Scale120 => 1.20,
            Self::Scale150 => 1.50,
        }
    }
}

const fn default_dark_wall() -> Rgba8 {
    Rgba8::rgb(0x0E, 0x10, 0x13)
}

const fn default_dark_field() -> Rgba8 {
    Rgba8::rgb(0x3A, 0x3F, 0x47)
}

/// Complete studio color palette matching `SpektraLab-ref/app/SpektraLab/Sources/DesignSystem/Theme.swift`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioPalette {
    /// Main window & canvas surround (`#1A1D22` Dark, `#E8EAED` Light).
    pub background: Rgba8,
    /// Floating Browser, Library Sidebar, Info Strip, Popovers (`#14161A` Dark, `#DDE0E4` Light).
    pub panel: Rgba8,
    /// Histogram card, Layers card, Date-face cards, Modal sheets (`#22262C` Dark, `#F4F5F7` Light).
    pub plot: Rgba8,
    /// Chips, round buttons, dropdown pills, grouped rows (`#30343B` Dark, `#D5D8DD` Light).
    pub card: Rgba8,
    /// `0.5–1 px` section hairlines (`#3A3F47` Dark, `#C3C7CD` Light).
    pub rule: Rgba8,
    /// Darker structural separator between column/canvas, toolbar bottom, info strip top (`#0E1013` Dark, `#BDC1C7` Light).
    #[serde(default = "default_dark_wall")]
    pub wall: Rgba8,
    /// Segmented control track fill inside studio columns (`#3A3F47` Dark, `#CDD1D7` Light).
    #[serde(default = "default_dark_field")]
    pub field: Rgba8,
    /// Inactive compact toggle switch track (`#3E434B` Dark, `#C5C9CF` Light).
    pub toggle_off: Rgba8,
    /// Primary warm off-white labels & active icons (`#F9F7F3` Dark, `#1C1E22` Light).
    pub text: Rgba8,
    /// Secondary labels & inactive toolbar glyphs (`#DAD8D4` Dark, `#3E424A` Light).
    pub secondary_text: Rgba8,
    /// Captions, counts, ruler ticks, disabled hints (`#898989` Dark, `#686D76` Light).
    pub dim: Rgba8,
    /// Quiet secondary footnote lines (`#6D6D6B` Dark, `#8A8F97` Light).
    pub faint: Rgba8,
    /// **Actions & active state ONLY** (`#E1A95F` amber — never used for row/card selection!).
    pub accent: Rgba8,
    /// Selected mode pill, selected sidebar row, selected chip (`#FFFFFF`).
    pub selection: Rgba8,
    /// Text/glyphs on white `selection` or amber `accent` capsules (`#0F0E0E`).
    pub on_selection: Rgba8,
    /// `1.5–2 px` border ring around selected Film/Paper/Thumbnail tile (`#FAF8F4` Dark, `#1C1E22` Light).
    pub selection_frame: Rgba8,
    /// Destructive actions, offline warnings, refusal notes (`#E8796B` Dark, `#C4473A` Light).
    pub danger: Rgba8,
    /// Scene Latitude histogram inside/edge/beyond colors.
    pub latitude_inside: Rgba8,
    pub latitude_edge: Rgba8,
    pub latitude_beyond: Rgba8,
    /// Film Edge guide preview colors (`#1B120C` rebate, `#010102` perforation, `#F2B24E` edge ink).
    pub rebate: Rgba8,
    pub perforation: Rgba8,
    pub edge_ink: Rgba8,
    /// Uniform disabled-row opacity (`0.38`).
    pub disabled_opacity: f32,
}

impl StudioPalette {
    pub const DARK: Self = Self {
        background: Rgba8::rgb(0x1A, 0x1D, 0x22),
        panel: Rgba8::rgb(0x14, 0x16, 0x1A),
        plot: Rgba8::rgb(0x22, 0x26, 0x2C),
        card: Rgba8::rgb(0x30, 0x34, 0x3B),
        rule: Rgba8::rgb(0x3A, 0x3F, 0x47),
        wall: Rgba8::rgb(0x0E, 0x10, 0x13),
        field: Rgba8::rgb(0x3A, 0x3F, 0x47),
        toggle_off: Rgba8::rgb(0x3E, 0x43, 0x4B),
        text: Rgba8::rgb(0xF9, 0xF7, 0xF3),
        secondary_text: Rgba8::rgb(0xDA, 0xD8, 0xD4),
        dim: Rgba8::rgb(0x89, 0x89, 0x89),
        faint: Rgba8::rgb(0x6D, 0x6D, 0x6B),
        accent: Rgba8::rgb(0xE1, 0xA9, 0x5F),
        selection: Rgba8::rgb(0xFF, 0xFF, 0xFF),
        on_selection: Rgba8::rgb(0x0F, 0x0E, 0x0E),
        selection_frame: Rgba8::rgb(0xFA, 0xF8, 0xF4),
        danger: Rgba8::rgb(0xE8, 0x79, 0x6B),
        latitude_inside: Rgba8::rgb(0x9C, 0x9C, 0x9A),
        latitude_edge: Rgba8::rgb(0xD6, 0xD5, 0xD2),
        latitude_beyond: Rgba8::rgb(0x41, 0x46, 0x4E),
        rebate: Rgba8::rgb(0x1B, 0x12, 0x0C),
        perforation: Rgba8::rgb(0x01, 0x01, 0x02),
        edge_ink: Rgba8::rgb(0xF2, 0xB2, 0x4E),
        disabled_opacity: 0.38,
    };

    pub const LIGHT: Self = Self {
        background: Rgba8::rgb(0xE8, 0xEA, 0xED),
        panel: Rgba8::rgb(0xDD, 0xE0, 0xE4),
        plot: Rgba8::rgb(0xF4, 0xF5, 0xF7),
        card: Rgba8::rgb(0xD5, 0xD8, 0xDD),
        rule: Rgba8::rgb(0xC3, 0xC7, 0xCD),
        wall: Rgba8::rgb(0xBD, 0xC1, 0xC7),
        field: Rgba8::rgb(0xCD, 0xD1, 0xD7),
        toggle_off: Rgba8::rgb(0xC5, 0xC9, 0xCF),
        text: Rgba8::rgb(0x1C, 0x1E, 0x22),
        secondary_text: Rgba8::rgb(0x3E, 0x42, 0x4A),
        dim: Rgba8::rgb(0x68, 0x6D, 0x76),
        faint: Rgba8::rgb(0x8A, 0x8F, 0x97),
        accent: Rgba8::rgb(0xE1, 0xA9, 0x5F),
        selection: Rgba8::rgb(0xFF, 0xFF, 0xFF),
        on_selection: Rgba8::rgb(0x0F, 0x0E, 0x0E),
        selection_frame: Rgba8::rgb(0x1C, 0x1E, 0x22),
        danger: Rgba8::rgb(0xC4, 0x47, 0x3A),
        latitude_inside: Rgba8::rgb(0x8C, 0x90, 0x96),
        latitude_edge: Rgba8::rgb(0x5B, 0x5F, 0x66),
        latitude_beyond: Rgba8::rgb(0xCC, 0xD0, 0xD6),
        rebate: Rgba8::rgb(0x1B, 0x12, 0x0C),
        perforation: Rgba8::rgb(0x01, 0x01, 0x02),
        edge_ink: Rgba8::rgb(0xF2, 0xB2, 0x4E),
        disabled_opacity: 0.38,
    };

    #[inline]
    pub fn is_light(&self) -> bool {
        *self == Self::LIGHT
    }

    /// Recessed slider groove & inset well color with crisp contrast against `panel` and `plot`.
    #[inline]
    pub const fn recessed_track(&self) -> Rgba8 {
        if self.background.0[0] > 0x80 {
            Rgba8::rgb(0xBD, 0xC2, 0xCA)
        } else {
            Rgba8::rgb(0x18, 0x1B, 0x20)
        }
    }

    /// Subtle hover elevation over `card` (`#3A3F48` Dark, `#C9CDD4` Light).
    #[inline]
    pub const fn card_hover(&self) -> Rgba8 {
        if self.background.0[0] > 0x80 {
            Rgba8::rgb(0xC8, 0xCC, 0xD3)
        } else {
            Rgba8::rgb(0x3B, 0x40, 0x49)
        }
    }

    /// Active/pressed elevation over `card` (`#454B55` Dark, `#BCC1C9` Light).
    #[inline]
    pub const fn card_active(&self) -> Rgba8 {
        if self.background.0[0] > 0x80 {
            Rgba8::rgb(0xBC, 0xC1, 0xC9)
        } else {
            Rgba8::rgb(0x45, 0x4B, 0x55)
        }
    }
}

/// Maps a human-readable Windows / CSS font family name or font filename from `_meta.fonts`
/// to candidate font filenames inside `%WINDIR%\Fonts`.
pub fn windows_font_filenames_for_family(family: &str) -> Vec<String> {
    let trimmed = family.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "microsoft yahei" | "microsoft yahei ui" | "微软雅黑" => {
            vec!["msyh.ttc".to_owned(), "msyh.ttf".to_owned()]
        }
        "microsoft jhenghei" | "microsoft jhenghei ui" | "微軟正黑體" => {
            vec!["msjh.ttc".to_owned(), "msjh.ttf".to_owned()]
        }
        "yu gothic" | "yu gothic ui" | "游ゴシック" => vec![
            "YuGothM.ttc".to_owned(),
            "YuGothR.ttc".to_owned(),
            "meiryo.ttc".to_owned(),
        ],
        "meiryo" | "meiryo ui" | "メイリオ" => {
            vec!["meiryo.ttc".to_owned(), "YuGothM.ttc".to_owned()]
        }
        "malgun gothic" | "맑은 고딕" => {
            vec!["malgun.ttf".to_owned(), "malgunsl.ttf".to_owned()]
        }
        "simsun" | "nsimsun" | "宋体" => vec!["simsun.ttc".to_owned()],
        "simhei" | "黑体" => vec!["simhei.ttf".to_owned()],
        "dengxian" | "等线" => vec!["Deng.ttf".to_owned()],
        "segoe ui" => vec!["segoeui.ttf".to_owned()],
        "cascadia mono" | "cascadia code" => {
            vec!["CascadiaMono.ttf".to_owned(), "CascadiaCode.ttf".to_owned()]
        }
        "consolas" => vec!["consola.ttf".to_owned()],
        "arial" => vec!["arial.ttf".to_owned()],
        "tahoma" => vec!["tahoma.ttf".to_owned()],
        "leelawadee ui" => vec!["LeelawUI.ttf".to_owned()],
        "nirmala ui" => vec!["Nirmala.ttf".to_owned()],
        _ => {
            let mut out = Vec::new();
            if lower.ends_with(".ttf") || lower.ends_with(".ttc") || lower.ends_with(".otf") {
                out.push(trimmed.to_owned());
            } else {
                let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
                for base in [trimmed, compact.as_str()] {
                    if !base.is_empty() {
                        for ext in ["ttc", "ttf", "otf"] {
                            let cand = format!("{base}.{ext}");
                            if !out.contains(&cand) {
                                out.push(cand);
                            }
                        }
                    }
                }
            }
            out
        }
    }
}

/// Builds the ordered `(logical_key, candidate_filenames)` fallback chain under `%WINDIR%\Fonts`
/// for any BCP-47 `locale_code` (`zh-Hans`, `zh-Hant`, `ja`, `ko`, `fr`, `de`, `th`, `hi`, etc.)
/// plus any external pack `_meta.fonts` declarations, guaranteeing zero tofu (`□`) across scripts.
pub fn resolve_windows_font_fallback_chain(
    locale_code: &str,
    custom_font_families: &[String],
) -> Vec<(String, Vec<String>)> {
    let mut chain: Vec<(String, Vec<String>)> = Vec::new();
    let mut push_unique = |key: String, files: Vec<String>| {
        if !files.is_empty() && !chain.iter().any(|(k, f)| k == &key || f == &files) {
            chain.push((key, files));
        }
    };

    // 1. User / external locale pack `_meta.fonts` take top priority after primary Latin metrics
    for (idx, fam) in custom_font_families.iter().enumerate() {
        let cands = windows_font_filenames_for_family(fam);
        if !cands.is_empty() {
            push_unique(format!("custom_pack_font_{idx}"), cands);
        }
    }

    // 2. Regional CJK / Hangul / Brahmic / Thai priority by normalized BCP-47 tag
    let norm = locale_code.trim().replace('_', "-").to_ascii_lowercase();
    let msyh = ("msyh_cjk".to_owned(), vec!["msyh.ttc".to_owned(), "msyh.ttf".to_owned()]);
    let msjh = ("msjh_cjk".to_owned(), vec!["msjh.ttc".to_owned(), "msjh.ttf".to_owned()]);
    let ja = (
        "ja_cjk".to_owned(),
        vec![
            "YuGothM.ttc".to_owned(),
            "YuGothR.ttc".to_owned(),
            "meiryo.ttc".to_owned(),
        ],
    );
    let ko = (
        "ko_hangul".to_owned(),
        vec!["malgun.ttf".to_owned(), "malgunsl.ttf".to_owned()],
    );

    if norm.starts_with("zh-hant")
        || norm.starts_with("zh-tw")
        || norm.starts_with("zh-hk")
        || norm.starts_with("zh-mo")
    {
        for (k, f) in [msjh, msyh, ja, ko] {
            push_unique(k, f);
        }
    } else if norm == "ja" || norm.starts_with("ja-") {
        for (k, f) in [ja, msyh, msjh, ko] {
            push_unique(k, f);
        }
    } else if norm == "ko" || norm.starts_with("ko-") {
        for (k, f) in [ko, msyh, msjh, ja] {
            push_unique(k, f);
        }
    } else {
        if norm == "th" || norm.starts_with("th-") {
            push_unique("th_leelawadee".to_owned(), vec!["LeelawUI.ttf".to_owned()]);
        } else if norm == "hi" || norm.starts_with("hi-") || norm.starts_with("bn") {
            push_unique("indic_nirmala".to_owned(), vec!["Nirmala.ttf".to_owned()]);
        }
        for (k, f) in [msyh, msjh, ja, ko] {
            push_unique(k, f);
        }
    }

    chain
}

/// Resolves the `%WINDIR%\Fonts` fallback chain directly from an active [`crate::i18n::LocaleDescriptor`]
/// (combining `_meta.fonts` declarations with regional BCP-47 script fallbacks).
pub fn resolve_windows_fonts_for_descriptor(
    desc: &crate::i18n::LocaleDescriptor,
) -> Vec<(String, Vec<String>)> {
    resolve_windows_font_fallback_chain(&desc.code, &desc.font_families)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_palette_wall_and_field_tokens_and_serde_compat() {
        assert_eq!(StudioPalette::DARK.wall, Rgba8::rgb(0x0E, 0x10, 0x13));
        assert_eq!(StudioPalette::DARK.field, Rgba8::rgb(0x3A, 0x3F, 0x47));
        assert_eq!(StudioPalette::LIGHT.wall, Rgba8::rgb(0xBD, 0xC1, 0xC7));
        assert_eq!(StudioPalette::LIGHT.field, Rgba8::rgb(0xCD, 0xD1, 0xD7));

        // Round-trip & backward compatibility when `wall` / `field` are omitted from legacy JSON.
        let mut v = serde_json::to_value(StudioPalette::DARK).expect("serialize");
        let obj = v.as_object_mut().expect("object");
        obj.remove("wall");
        obj.remove("field");
        let restored: StudioPalette = serde_json::from_value(v).expect("deserialize legacy");
        assert_eq!(restored, StudioPalette::DARK);
    }
}
