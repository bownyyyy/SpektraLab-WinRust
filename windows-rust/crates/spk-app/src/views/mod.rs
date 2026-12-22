//! All 1:1 Studio inspector columns, full-window screens, sheets, and shared Studio UI primitives.

pub mod crop;
pub mod develop;
pub mod edit;
pub mod export;
pub mod history;
pub mod import;
pub mod library;
pub mod light_table;
pub mod presets;
pub mod settings;

use std::sync::OnceLock;

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Painter, Pos2, Rect, Response,
    Sense, Stroke, Ui, Vec2,
};
use spk_contracts::i18n::{I18nStore, Language};
use spk_contracts::theme::StudioPalette;
use spk_contracts::AssetLocator;

use crate::to_color32;
use crate::typography::{ui_font, Weight};

/// Global process-wide fallback `I18nStore` kept in lockstep with the shell's active locale and
/// external locale packs via `I18nStore::sync_from`, allowing legacy sub-view signatures without
/// `&I18nStore` (such as `show_square_cell_library_grid`) to stay 100% live-localized across
/// built-in and 5th+ external languages.
static SHARED_I18N: OnceLock<Option<I18nStore>> = OnceLock::new();

pub(crate) fn sync_shared_i18n(i18n: &I18nStore) {
    if let Some(store) = SHARED_I18N.get_or_init(init_fallback_i18n).as_ref() {
        store.sync_from(i18n);
    }
}

pub(crate) fn shared_i18n() -> Option<&'static I18nStore> {
    SHARED_I18N.get_or_init(init_fallback_i18n).as_ref()
}

fn init_fallback_i18n() -> Option<I18nStore> {
    let locator = AssetLocator::discover().ok()?;
    I18nStore::load_from_dir(&locator.spektralab_assets_dir().join("i18n"), Language::English).ok()
}

/// Strips any Xcode `.xcstrings` disambiguator suffix `" {...}"` (e.g. `"Format {the develop tab}"` -> `"Format"`),
/// while preserving numeric format placeholders like `" {0}"`.
pub(crate) fn strip_xcstrings_note(s: &str) -> String {
    spk_contracts::i18n::strip_xcstrings_note(s).to_owned()
}

/// Translates `key` via `I18nStore` and strips any `.xcstrings` `{comment}` disambiguator suffix.
pub(crate) fn tr_clean(i18n: &I18nStore, key: &str) -> String {
    strip_xcstrings_note(&i18n.tr(key))
}

fn prefer_curated_builtin_cjk<'a>(
    i18n: &I18nStore,
    resolved: String,
    zh_hans: &'a str,
    zh_hant: &'a str,
) -> String {
    let desc = i18n.active_locale_descriptor();
    if !desc.is_builtin {
        return resolved;
    }
    let curated = match i18n.language() {
        Language::SimplifiedChinese => Some(zh_hans),
        Language::TraditionalChinese => Some(zh_hant),
        Language::English | Language::Japanese => None,
    };
    if let Some(cand_raw) = curated {
        let cand = strip_xcstrings_note(cand_raw);
        let has_cjk = cand
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        if has_cjk && (resolved.contains('(') || resolved.contains('/')) {
            let res_alpha = resolved.chars().filter(|c| c.is_ascii_alphabetic()).count();
            let cand_alpha = cand.chars().filter(|c| c.is_ascii_alphabetic()).count();
            if cand_alpha < res_alpha {
                return cand;
            }
        }
    }
    resolved
}

/// Looks up `key` in `I18nStore` (built-in JSON bundles + any mounted 5th+ external `.json` locale
/// packs via `has_translation_in_active`), falling back to idiomatic `en`/`zh-Hans`/`zh-Hant`/`ja`
/// strings only if `key` is absent from the active locale's fallback chain.
pub(crate) fn tr_quad(
    i18n: &I18nStore,
    key: &str,
    en: &str,
    zh_hans: &str,
    zh_hant: &str,
    ja: &str,
) -> String {
    let active_code = i18n.active_locale_code();
    let is_en = active_code.eq_ignore_ascii_case("en")
        || active_code
            .get(..3)
            .is_some_and(|p| p.eq_ignore_ascii_case("en-"));
    if !is_en {
        if i18n.has_translation_in_active(key) {
            let resolved = strip_xcstrings_note(&i18n.tr(key));
            return prefer_curated_builtin_cjk(i18n, resolved, zh_hans, zh_hant);
        }
        let bare = spk_contracts::i18n::strip_xcstrings_note(key);
        if bare != key && i18n.has_translation_in_active(bare) {
            let resolved = strip_xcstrings_note(&i18n.tr(bare));
            return prefer_curated_builtin_cjk(i18n, resolved, zh_hans, zh_hant);
        }
        if Language::from_bcp47(&active_code).is_none() {
            // External 5th+ locale with missing key: resolve through `i18n.tr(key)` (which walks
            // the pack's custom `fallback_chain`, e.g. `fr-CA -> fr -> en`) before falling back to `en`.
            let tr_val = strip_xcstrings_note(&i18n.tr(key));
            let bare_en = strip_xcstrings_note(key);
            if tr_val != bare_en {
                return tr_val;
            }
            return strip_xcstrings_note(en);
        }
    } else {
        if en == key && i18n.has_translation_in_active(key) {
            return strip_xcstrings_note(&i18n.tr(key));
        }
        return strip_xcstrings_note(en);
    }

    match i18n.language() {
        Language::English => strip_xcstrings_note(en),
        Language::SimplifiedChinese => strip_xcstrings_note(zh_hans),
        Language::TraditionalChinese => strip_xcstrings_note(zh_hant),
        Language::Japanese => strip_xcstrings_note(ja),
    }
}

pub(crate) fn tr_shared_quad(
    en_key: &str,
    en: &str,
    zh_hans: &str,
    zh_hant: &str,
    ja: &str,
) -> String {
    if let Some(i18n) = shared_i18n() {
        tr_quad(i18n, en_key, en, zh_hans, zh_hant, ja)
    } else {
        en.to_owned()
    }
}

/// Measures and truncates `text` with `…` so it never overflows `max_width` in any CJK or Latin locale.
pub(crate) fn elide_text(
    painter: &Painter,
    text: &str,
    font_id: FontId,
    max_width: f32,
) -> String {
    if max_width <= 8.0 || text.is_empty() {
        return String::new();
    }
    let full = painter.layout_no_wrap(text.to_owned(), font_id.clone(), Color32::WHITE);
    if full.size().x <= max_width {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut lo = 0usize;
    let mut hi = chars.len();
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        let cand: String = chars[..mid].iter().collect::<String>() + "…";
        let g = painter.layout_no_wrap(cand, font_id.clone(), Color32::WHITE);
        if g.size().x <= max_width {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if lo == 0 {
        "…".to_owned()
    } else {
        chars[..lo].iter().collect::<String>() + "…"
    }
}

/// Studio pill button (`#30343B` `palette.card` neutral, `#FFFFFF` `palette.selection` when `selected`,
/// or `#E1A95F` `palette.accent` ONLY when `primary_cta` is `true` — never amber for row/chip selection).
pub(crate) fn studio_pill(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    label: &str,
    selected: bool,
    primary_cta: bool,
    enabled: bool,
) -> Response {
    let font_id = ui_font(
        11.5,
        if selected || primary_cta {
            Weight::Semibold
        } else {
            Weight::Medium
        },
    );
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id.clone(), Color32::WHITE);
    let sz = Vec2::new((galley.size().x + 18.0).max(28.0), 24.0);
    let (rect, resp) = ui.allocate_exact_size(
        sz,
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let _ = ui.make_persistent_id(id_salt);

    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let (bg, fg, border) = if primary_cta {
        let base = to_color32(palette.accent);
        let fill = if enabled && resp.hovered() {
            Color32::from_rgb(
                base.r().saturating_add(14),
                base.g().saturating_add(14),
                base.b().saturating_add(14),
            )
        } else {
            base
        };
        (fill, to_color32(palette.on_selection), None)
    } else if selected {
        (
            to_color32(palette.selection),
            to_color32(palette.on_selection),
            None,
        )
    } else if enabled && resp.hovered() {
        (
            to_color32(palette.rule),
            to_color32(palette.text),
            Some(to_color32(palette.rule)),
        )
    } else {
        (
            to_color32(palette.card),
            to_color32(palette.secondary_text),
            Some(to_color32(palette.rule).gamma_multiply(0.55)),
        )
    };

    ui.painter()
        .rect_filled(rect, CornerRadius::same(6), bg.gamma_multiply(alpha));
    if let Some(bc) = border {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(6),
            Stroke::new(1.0, bc.gamma_multiply(alpha)),
            egui::StrokeKind::Inside,
        );
    }
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        font_id,
        fg.gamma_multiply(alpha),
    );
    resp
}

/// Compact `21 px` studio action button (replaces raw `ui.small_button`).
pub(crate) fn studio_mini_button(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    enabled: bool,
) -> Response {
    let font_id = FontId::new(11.0, FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id.clone(), Color32::WHITE);
    let sz = Vec2::new((galley.size().x + 14.0).max(24.0), 21.0);
    let (rect, resp) = ui.allocate_exact_size(
        sz,
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let bg = if enabled && resp.hovered() {
        to_color32(palette.rule)
    } else {
        to_color32(palette.card)
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(5), bg.gamma_multiply(alpha));
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.65 * alpha)),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        font_id,
        to_color32(palette.text).gamma_multiply(alpha),
    );
    resp
}

/// Studio checkbox row with optional indeterminate (`−`) state, optional colour swatch dot,
/// and optional right-aligned monospace count pill (replaces raw `ui.checkbox`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn studio_check_row(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    checked: &mut bool,
    indeterminate: bool,
    swatch: Option<Color32>,
    label: &str,
    count_badge: Option<usize>,
    indent: f32,
    enabled: bool,
) -> bool {
    let full_w = ui.available_width().max(120.0);
    let (row_rect, resp) = ui.allocate_exact_size(
        Vec2::new(full_w, 20.5),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let _ = ui.make_persistent_id(id_salt);
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };

    if enabled && resp.hovered() {
        ui.painter().rect_filled(
            row_rect,
            CornerRadius::same(5),
            to_color32(palette.card).gamma_multiply(0.45),
        );
    }

    let box_left = row_rect.left() + 4.0 + indent;
    let box_rect = Rect::from_center_size(
        Pos2::new(box_left + 7.5, row_rect.center().y),
        Vec2::splat(15.0),
    );
    if *checked || indeterminate {
        ui.painter().rect_filled(
            box_rect,
            CornerRadius::same(4),
            to_color32(palette.selection).gamma_multiply(alpha),
        );
        let stroke = Stroke::new(1.8, to_color32(palette.on_selection).gamma_multiply(alpha));
        if indeterminate && !*checked {
            ui.painter().line_segment(
                [
                    Pos2::new(box_rect.left() + 3.5, box_rect.center().y),
                    Pos2::new(box_rect.right() - 3.5, box_rect.center().y),
                ],
                stroke,
            );
        } else {
            let p0 = Pos2::new(box_rect.left() + 3.3, box_rect.center().y + 0.3);
            let p1 = Pos2::new(box_rect.left() + 6.2, box_rect.bottom() - 3.5);
            let p2 = Pos2::new(box_rect.right() - 3.1, box_rect.top() + 3.8);
            ui.painter().line_segment([p0, p1], stroke);
            ui.painter().line_segment([p1, p2], stroke);
        }
    } else {
        ui.painter().rect_filled(
            box_rect,
            CornerRadius::same(4),
            to_color32(palette.card).gamma_multiply(alpha),
        );
        ui.painter().rect_stroke(
            box_rect,
            CornerRadius::same(4),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(alpha)),
            egui::StrokeKind::Inside,
        );
    }

    let mut text_x = box_rect.right() + 8.0;
    if let Some(sw) = swatch {
        ui.painter().circle_filled(
            Pos2::new(text_x + 4.5, row_rect.center().y),
            4.5,
            sw.gamma_multiply(alpha),
        );
        text_x += 14.0;
    }

    let right_reserve = if count_badge.is_some() { 38.0 } else { 6.0 };
    let max_lbl_w = (row_rect.right() - right_reserve - text_x).max(24.0);
    let font_id = FontId::new(12.0, FontFamily::Proportional);
    let clipped = elide_text(ui.painter(), label, font_id.clone(), max_lbl_w);
    ui.painter().text(
        Pos2::new(text_x, row_rect.center().y),
        Align2::LEFT_CENTER,
        clipped,
        font_id,
        to_color32(palette.text).gamma_multiply(alpha),
    );

    if let Some(cnt) = count_badge {
        let cnt_txt = format!("{cnt}");
        let badge_w = (cnt_txt.len() as f32 * 7.0 + 12.0).max(22.0);
        let b_rect = Rect::from_center_size(
            Pos2::new(row_rect.right() - badge_w * 0.5 - 4.0, row_rect.center().y),
            Vec2::new(badge_w, 17.0),
        );
        ui.painter().rect_filled(
            b_rect,
            CornerRadius::same(8),
            to_color32(palette.card).gamma_multiply(alpha),
        );
        ui.painter().text(
            b_rect.center(),
            Align2::CENTER_CENTER,
            cnt_txt,
            ui_font(10.5, Weight::Semibold),
            to_color32(if cnt > 0 { palette.secondary_text } else { palette.dim })
                .gamma_multiply(alpha),
        );
    }

    if enabled && resp.clicked() {
        *checked = !*checked;
        true
    } else {
        false
    }
}

/// Capture One style `#22262C` (`palette.plot`) collapsible inspector card (used by modal sheets & tabs).
pub(crate) fn studio_inspector_card_frame(palette: &StudioPalette) -> egui::Frame {
    egui::Frame::new()
        .fill(to_color32(palette.plot))
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.60)))
        .inner_margin(Margin::symmetric(10, 8))
}

/// Full-width `0.75 px` `palette.rule` hairline separating flat folding sections in Develop/Edit
/// columns (matching macOS `FoldRule` in `Rows.swift`).
pub(crate) fn fold_rule(ui: &mut Ui, palette: &StudioPalette) {
    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 1.0), Sense::hover());
    let y = rect.center().y;
    ui.painter().line_segment(
        [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
        Stroke::new(0.75, to_color32(palette.rule)),
    );
}

/// Recessed darkroom input track fill (`#16191D` Dark Studio, `#E0E3E8` Light Studio).
pub(crate) fn studio_recessed_bg(palette: &StudioPalette) -> Color32 {
    if palette.panel.0[0] < 128 {
        Color32::from_rgb(0x16, 0x19, 0x1D)
    } else {
        Color32::from_rgb(0xE0, 0xE3, 0xE8)
    }
}

/// Framed single-line Studio text input (`TextEdit::singleline(...).frame(false)` inside recessed well).
pub(crate) fn studio_text_edit(
    ui: &mut Ui,
    palette: &StudioPalette,
    text: &mut String,
    hint: &str,
    desired_width: f32,
    monospace: bool,
) -> Response {
    let outer_w = desired_width.max(48.0);
    let inner_w = (outer_w - 14.0).max(24.0);
    let font = if monospace {
        FontId::new(11.0, FontFamily::Monospace)
    } else {
        FontId::new(11.5, FontFamily::Proportional)
    };
    let frame_out = egui::Frame::new()
        .fill(studio_recessed_bg(palette))
        .corner_radius(CornerRadius::same(5))
        .stroke(Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.85)))
        .inner_margin(Margin::symmetric(7, 3))
        .show(ui, |ui| {
            ui.set_max_width(inner_w);
            ui.add(
                egui::TextEdit::singleline(text)
                    .frame(egui::Frame::NONE)
                    .font(font)
                    .hint_text(hint)
                    .desired_width(inner_w),
            )
        });
    if frame_out.inner.has_focus() {
        ui.painter().rect_stroke(
            frame_out.response.rect,
            CornerRadius::same(5),
            Stroke::new(1.2, to_color32(palette.accent)),
            egui::StrokeKind::Inside,
        );
    }
    frame_out.inner
}

/// Framed Studio numeric `DragValue` inside recessed darkroom container (zero raw `egui` button chrome).
pub(crate) fn studio_drag_value(
    ui: &mut Ui,
    palette: &StudioPalette,
    drag: egui::DragValue<'_>,
) -> Response {
    egui::Frame::new()
        .fill(studio_recessed_bg(palette))
        .corner_radius(CornerRadius::same(5))
        .stroke(Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.85)))
        .inner_margin(Margin::symmetric(6, 2))
        .show(ui, |ui| {
            ui.scope(|ui| {
                let vis = ui.visuals_mut();
                vis.widgets.inactive.bg_fill = Color32::TRANSPARENT;
                vis.widgets.hovered.bg_fill = Color32::TRANSPARENT;
                vis.widgets.active.bg_fill = Color32::TRANSPARENT;
                vis.widgets.inactive.bg_stroke = Stroke::NONE;
                vis.widgets.hovered.bg_stroke = Stroke::NONE;
                vis.widgets.active.bg_stroke = Stroke::NONE;
                ui.add(drag)
            })
            .inner
        })
        .inner
}

/// Custom painted Studio popup/context-menu row (`#FFFFFF` `palette.selection` when `selected`,
/// `palette.card` hover, vector checkmark, zero raw `ui.button` / `ui.selectable_label`).
pub(crate) fn studio_menu_item(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    selected: bool,
    enabled: bool,
) -> Response {
    let w = ui.available_width().max(148.0);
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(w, 24.0),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let (bg, fg) = if selected {
        (
            Some(to_color32(palette.selection).gamma_multiply(alpha)),
            to_color32(palette.on_selection).gamma_multiply(alpha),
        )
    } else if enabled && resp.hovered() {
        (
            Some(to_color32(palette.card)),
            to_color32(palette.text),
        )
    } else {
        (None, to_color32(palette.text).gamma_multiply(alpha))
    };
    if let Some(fill) = bg {
        ui.painter().rect_filled(rect, CornerRadius::same(5), fill);
    }
    if selected {
        let s = Stroke::new(1.6, fg);
        let cx = rect.left() + 10.0;
        let cy = rect.center().y;
        ui.painter()
            .line_segment([Pos2::new(cx - 3.2, cy + 0.2), Pos2::new(cx - 0.8, cy + 2.8)], s);
        ui.painter()
            .line_segment([Pos2::new(cx - 0.8, cy + 2.8), Pos2::new(cx + 3.8, cy - 2.6)], s);
    }
    let text_x = if selected {
        rect.left() + 20.0
    } else {
        rect.left() + 10.0
    };
    let font = ui_font(
        11.5,
        if selected {
            Weight::Semibold
        } else {
            Weight::Medium
        },
    );
    let clipped = elide_text(
        ui.painter(),
        label,
        font.clone(),
        (rect.right() - 8.0 - text_x).max(28.0),
    );
    ui.painter()
        .text(Pos2::new(text_x, rect.center().y), Align2::LEFT_CENTER, clipped, font, fg);
    resp
}

/// Studio dropdown selector pill (`#30343B` `palette.card` + vector chevron + `Popup::menu` popover,
/// replacing raw `egui::ComboBox`).
pub(crate) fn studio_dropdown_pill(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + std::fmt::Debug + Copy,
    current_label: &str,
    width: f32,
    menu_contents: impl FnOnce(&mut Ui),
) {
    let w = width.max(76.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 24.0), Sense::click());
    let bg = if resp.hovered() {
        to_color32(palette.rule)
    } else {
        to_color32(palette.card)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.75)),
        egui::StrokeKind::Inside,
    );
    let font = FontId::new(11.5, FontFamily::Proportional);
    let clipped = elide_text(ui.painter(), current_label, font.clone(), (w - 28.0).max(24.0));
    ui.painter().text(
        Pos2::new(rect.left() + 9.0, rect.center().y),
        Align2::LEFT_CENTER,
        clipped,
        font,
        to_color32(palette.text),
    );
    paint_chevron(
        ui.painter(),
        Pos2::new(rect.right() - 10.0, rect.center().y),
        true,
        to_color32(palette.secondary_text),
    );

    let popup_id = ui.make_persistent_id((id_salt, "dd_pop"));
    if resp.clicked() {
        egui::Popup::toggle_id(ui.ctx(), popup_id);
    }
    egui::Popup::menu(&resp).id(popup_id).show(|ui| {
        ui.set_min_width(w.max(168.0));
        ui.spacing_mut().item_spacing.y = 2.0;
        menu_contents(ui);
    });
}

/// Draws a crisp `3×3` interactive anchor/position pad (`66×66 px`, zero raw `selectable_label`s).
/// Returns `Some((col, row))` in `0..3 × 0..3` when clicked.
pub(crate) fn studio_anchor_grid_3x3(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + Copy + std::fmt::Debug,
    active_col: u8,
    active_row: u8,
) -> Option<(u8, u8)> {
    let pad_side = 66.0;
    let (pad_rect, _) = ui.allocate_exact_size(Vec2::splat(pad_side), Sense::hover());
    ui.painter().rect_filled(
        pad_rect,
        CornerRadius::same(8),
        to_color32(palette.card),
    );
    ui.painter().rect_stroke(
        pad_rect,
        CornerRadius::same(8),
        Stroke::new(1.0, to_color32(palette.rule)),
        egui::StrokeKind::Inside,
    );

    // Subtle rule-of-thirds hairlines inside the pad
    let inset = pad_rect.shrink(9.0);
    for k in 0..3 {
        let t = (k as f32) * 0.5;
        let x = inset.left() + inset.width() * t;
        let y = inset.top() + inset.height() * t;
        ui.painter().line_segment(
            [Pos2::new(x, inset.top()), Pos2::new(x, inset.bottom())],
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
        );
        ui.painter().line_segment(
            [Pos2::new(inset.left(), y), Pos2::new(inset.right(), y)],
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
        );
    }

    let mut picked = None;
    let cell_step = inset.width() * 0.5;
    for r in 0..3u8 {
        for c in 0..3u8 {
            let center = Pos2::new(
                inset.left() + (c as f32) * cell_step,
                inset.top() + (r as f32) * cell_step,
            );
            let hit = Rect::from_center_size(center, Vec2::splat(20.0));
            let resp = ui.interact(hit, ui.make_persistent_id((id_salt, c, r)), Sense::click());
            let is_sel = active_col == c && active_row == r;
            if is_sel {
                ui.painter().circle_filled(
                    center,
                    6.5,
                    to_color32(palette.selection),
                );
                ui.painter().circle_filled(
                    center,
                    2.5,
                    to_color32(palette.on_selection),
                );
            } else if resp.hovered() {
                ui.painter()
                    .circle_filled(center, 5.0, to_color32(palette.text));
            } else {
                ui.painter()
                    .circle_filled(center, 3.2, to_color32(palette.dim));
            }
            if resp.clicked() {
                picked = Some((c, r));
            }
        }
    }
    picked
}

/// Draws a crisp `2×2` camera viewfinder corner pad (`"tl"`, `"tr"`, `"bl"`, `"br"`).
pub(crate) fn studio_corner_grid_2x2<'a>(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + Copy + std::fmt::Debug,
    active_corner: &str,
) -> Option<&'static str> {
    let sz = Vec2::new(68.0, 46.0);
    let (rect, _) = ui.allocate_exact_size(sz, Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(7), to_color32(palette.card));
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(7),
        Stroke::new(1.0, to_color32(palette.rule)),
        egui::StrokeKind::Inside,
    );
    let frame_in = rect.shrink2(Vec2::new(11.0, 9.0));
    ui.painter().rect_stroke(
        frame_in,
        CornerRadius::same(2),
        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.55)),
        egui::StrokeKind::Inside,
    );

    let corners: [(&'static str, Pos2); 4] = [
        ("tl", frame_in.left_top()),
        ("tr", frame_in.right_top()),
        ("bl", frame_in.left_bottom()),
        ("br", frame_in.right_bottom()),
    ];
    let mut out = None;
    for (code, pt) in corners {
        let hit = Rect::from_center_size(pt, Vec2::splat(20.0));
        let resp = ui.interact(hit, ui.make_persistent_id((id_salt, code)), Sense::click());
        let is_sel = active_corner == code;
        if is_sel {
            ui.painter().rect_filled(
                Rect::from_center_size(pt, Vec2::new(12.0, 8.0)),
                CornerRadius::same(2),
                to_color32(palette.accent),
            );
        } else {
            ui.painter().circle_filled(
                pt,
                if resp.hovered() { 4.2 } else { 3.0 },
                if resp.hovered() {
                    to_color32(palette.text)
                } else {
                    to_color32(palette.dim)
                },
            );
        }
        if resp.clicked() {
            out = Some(code);
        }
    }
    out
}

/// Paints crisp vector chevron (`open == true` -> down `⌄`, `false` -> right `›`), avoiding font tofu.
pub(crate) fn paint_chevron(painter: &Painter, center: Pos2, open: bool, color: Color32) {
    let stroke = Stroke::new(1.5, color);
    if open {
        painter.line_segment(
            [Pos2::new(center.x - 4.0, center.y - 1.8), Pos2::new(center.x, center.y + 2.2)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(center.x, center.y + 2.2), Pos2::new(center.x + 4.0, center.y - 1.8)],
            stroke,
        );
    } else {
        painter.line_segment(
            [Pos2::new(center.x - 1.8, center.y - 4.0), Pos2::new(center.x + 2.2, center.y)],
            stroke,
        );
        painter.line_segment(
            [Pos2::new(center.x + 2.2, center.y), Pos2::new(center.x - 1.8, center.y + 4.0)],
            stroke,
        );
    }
}

/// Paints crisp vector circular reset arrow (`↺`) without relying on Unicode fallback glyphs.
pub(crate) fn paint_reset_glyph(painter: &Painter, center: Pos2, radius: f32, color: Color32) {
    let stroke = Stroke::new(1.35, color);
    let steps = 14usize;
    let start_deg = 40.0f32;
    let end_deg = 315.0f32;
    let mut prev: Option<Pos2> = None;
    for i in 0..=steps {
        let t = (i as f32) / (steps as f32);
        let a = (start_deg + (end_deg - start_deg) * t).to_radians();
        let pt = Pos2::new(center.x + radius * a.cos(), center.y - radius * a.sin());
        if let Some(p0) = prev {
            painter.line_segment([p0, pt], stroke);
        }
        prev = Some(pt);
    }
    // Arrowhead at `end_deg`
    let tip_a = end_deg.to_radians();
    let tip = Pos2::new(center.x + radius * tip_a.cos(), center.y - radius * tip_a.sin());
    painter.line_segment([tip, Pos2::new(tip.x - 3.2, tip.y - 1.2)], stroke);
    painter.line_segment([tip, Pos2::new(tip.x + 0.6, tip.y - 3.4)], stroke);
}

/// Paints crisp 3-bar drag grip (`≡`) without font tofu.
pub(crate) fn paint_grip_bars(painter: &Painter, center: Pos2, color: Color32) {
    let stroke = Stroke::new(1.3, color);
    for dy in [-3.5f32, 0.0, 3.5] {
        painter.line_segment(
            [
                Pos2::new(center.x - 4.5, center.y + dy),
                Pos2::new(center.x + 4.5, center.y + dy),
            ],
            stroke,
        );
    }
}
