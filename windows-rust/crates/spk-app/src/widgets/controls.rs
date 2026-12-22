//! Core studio widgets: Capture One single-row `studio_slider` (`Alt` `0.25x` fine scrub,
//! double-click reset, seamless GPU gradient mesh, active origin-to-thumb fill, zero-overflow
//! localized label, tabular value box), `segmented_pills` (`#FFFFFF` `palette.selection` pill),
//! `studio_toggle`, `choice_chips`, `strip_split_grip`, `studio_pill_button`, `studio_dropdown_pill`,
//! `studio_menu_item`, colour-label swatches, and crisp anti-aliased vector icon buttons.

use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Mesh, Pos2,
    Rect, Response, Sense, Shape, Stroke, Ui, Vec2,
};
use spk_contracts::model::ColourLabel;
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};

/// Parses a `#RRGGBB` hex string (such as `StockEntry.swatch`) into `Color32`.
pub fn parse_hex_color(hex: &str, fallback: Color32) -> Color32 {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return Color32::from_rgb(r, g, b);
        }
    }
    fallback
}

pub fn colour_label_rgb(label: ColourLabel) -> Option<Color32> {
    match label {
        ColourLabel::None => None,
        ColourLabel::Red => Some(Color32::from_rgb(0xE0, 0x52, 0x47)),
        ColourLabel::Orange => Some(Color32::from_rgb(0xE8, 0x8B, 0x38)),
        ColourLabel::Yellow => Some(Color32::from_rgb(0xE2, 0xC4, 0x44)),
        ColourLabel::Green => Some(Color32::from_rgb(0x56, 0xB8, 0x6A)),
        ColourLabel::Blue => Some(Color32::from_rgb(0x4C, 0x86, 0xE6)),
        ColourLabel::Pink => Some(Color32::from_rgb(0xDE, 0x6A, 0xA8)),
        ColourLabel::Purple => Some(Color32::from_rgb(0x98, 0x6A, 0xE0)),
    }
}

/// Segmented pill switcher using `palette.field` track (matching macOS `SegmentedSwitch`) and
/// `#FFFFFF` `palette.selection` active pill (`#0F0E0E` `palette.on_selection` text).
pub fn segmented_pills<T: Copy + PartialEq>(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    total_width: Option<f32>,
    height: f32,
) -> bool {
    segmented_pills_with_track(
        ui,
        palette,
        id_salt,
        current,
        options,
        total_width,
        height,
        to_color32(palette.field),
    )
}

/// Segmented pill switcher with an explicit track fill color (e.g. `palette.card` for `MacModeSwitch`),
/// drawn flat with no track stroke.
#[allow(clippy::too_many_arguments)]
pub fn segmented_pills_with_track<T: Copy + PartialEq>(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    current: &mut T,
    options: &[(T, &str)],
    total_width: Option<f32>,
    height: f32,
    track_fill: Color32,
) -> bool {
    let avail_w = total_width.unwrap_or_else(|| ui.available_width().max(120.0));
    let (outer_rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, height), Sense::hover());
    let radius = (height * 0.5).round() as u8;
    ui.painter()
        .rect_filled(outer_rect, CornerRadius::same(radius), track_fill);

    let inset = 2.0;
    let inner = outer_rect.shrink(inset);
    let n = options.len().max(1) as f32;
    let seg_w = inner.width() / n;
    let mut changed = false;

    for (idx, &(val, label)) in options.iter().enumerate() {
        let seg_rect = Rect::from_min_size(
            Pos2::new(inner.left() + (idx as f32) * seg_w, inner.top()),
            Vec2::new(seg_w, inner.height()),
        );
        let resp = ui.interact(seg_rect, ui.make_persistent_id((id_salt, idx)), Sense::click());
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let selected = *current == val;
        let pill_r = (inner.height() * 0.5).round() as u8;
        if selected {
            ui.painter().rect_filled(
                seg_rect,
                CornerRadius::same(pill_r),
                to_color32(palette.selection),
            );
        } else if resp.hovered() {
            ui.painter().rect_filled(
                seg_rect,
                CornerRadius::same(pill_r),
                to_color32(palette.card_hover()).gamma_multiply(0.65),
            );
        }
        let fg = if selected {
            to_color32(palette.on_selection)
        } else if resp.hovered() {
            to_color32(palette.text)
        } else {
            to_color32(palette.secondary_text)
        };
        ui.painter().text(
            seg_rect.center(),
            Align2::CENTER_CENTER,
            label,
            ui_font(12.0, if selected { Weight::Semibold } else { Weight::Medium }),
            fg,
        );
        if resp.clicked() && !selected {
            *current = val;
            changed = true;
        }
    }
    changed
}

/// Compact darkroom switch (`#3E434B` off -> `#E1A95F` active action switch).
pub fn studio_toggle(ui: &mut Ui, palette: &StudioPalette, on: &mut bool) -> Response {
    let size = Vec2::new(32.0, 18.0);
    let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    if resp.clicked() {
        *on = !*on;
        resp.mark_changed();
    }
    let anim = ui.ctx().animate_bool_responsive(resp.id, *on);
    let off_c = to_color32(palette.toggle_off);
    let on_c = to_color32(palette.accent);
    let track_c = Color32::from_rgb(
        (off_c.r() as f32 + (on_c.r() as f32 - off_c.r() as f32) * anim) as u8,
        (off_c.g() as f32 + (on_c.g() as f32 - off_c.g() as f32) * anim) as u8,
        (off_c.b() as f32 + (on_c.b() as f32 - off_c.b() as f32) * anim) as u8,
    );
    ui.painter().rect_filled(rect, CornerRadius::same(9), track_c);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(9),
        Stroke::new(1.0, Color32::from_black_alpha(45)),
        egui::StrokeKind::Inside,
    );
    let knob_x = rect.left() + 9.0 + anim * (rect.width() - 18.0);
    ui.painter().circle_filled(
        Pos2::new(knob_x, rect.center().y + 0.8),
        6.8,
        Color32::from_black_alpha(65),
    );
    ui.painter().circle_filled(
        Pos2::new(knob_x, rect.center().y),
        6.8,
        Color32::WHITE,
    );
    resp
}

/// Optional track tint gradient `(left_color, right_color)` for Temperature, Tint, Luminance, etc.
#[derive(Clone, Copy)]
pub struct SliderSpec<'a> {
    pub label: &'a str,
    pub sublabel: Option<&'a str>,
    pub min: f32,
    pub max: f32,
    pub rest: f32,
    pub decimals: usize,
    pub suffix: &'a str,
    pub show_plus: bool,
    pub gradient: Option<(Color32, Color32)>,
    pub enabled: bool,
}

impl<'a> SliderSpec<'a> {
    pub fn new(label: &'a str, min: f32, max: f32, rest: f32) -> Self {
        Self {
            label,
            sublabel: None,
            min,
            max,
            rest,
            decimals: 0,
            suffix: "",
            show_plus: false,
            gradient: None,
            enabled: true,
        }
    }

    pub fn decimals(mut self, d: usize) -> Self {
        self.decimals = d;
        self
    }

    pub fn suffix(mut self, s: &'a str) -> Self {
        self.suffix = s;
        self
    }

    pub fn show_plus(mut self, p: bool) -> Self {
        self.show_plus = p;
        self
    }

    pub fn sublabel(mut self, s: Option<&'a str>) -> Self {
        self.sublabel = s;
        self
    }

    pub fn gradient(mut self, left: Color32, right: Color32) -> Self {
        self.gradient = Some((left, right));
        self
    }

    pub fn enabled(mut self, en: bool) -> Self {
        self.enabled = en;
        self
    }
}

/// Capture One / macOS `ValueSlider` single-row darkroom slider (`[Label] [Flat Track + Pill Thumb] [Value Box]`):
/// - Dynamically sizes label column (~88 px base) so long English or CJK labels NEVER clip or overflow
/// - Flat `3 px` `palette.rule` bar (or seamless GPU vertex-colored gradient mesh), no stroke, no rest-to-thumb fill
/// - `1 × 11 px` rest tick (`palette.secondary_text` at 55% alpha)
/// - `9 × 19 px` white rounded thumb (r3, soft drop shadow, `1.12×` scale while dragging)
/// - Double-click label or track (or right-click value box) resets to `spec.rest`
/// - `Alt`-drag applies `0.25x` fine movement without jump
/// - Clicking the value box opens inline numeric entry (`Enter` commits, `Esc` cancels)
/// - Disabled rows apply uniform `0.38` `palette.disabled_opacity` across the entire row.
pub fn studio_slider(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    value: &mut f32,
    spec: SliderSpec<'_>,
) -> bool {
    let row_h = if spec.sublabel.is_some() { 42.0 } else { 38.0 };
    let full_w = ui.available_width().max(180.0);
    let (row_rect, _) = ui.allocate_exact_size(Vec2::new(full_w, row_h), Sense::hover());

    let alpha_mul = if spec.enabled { 1.0 } else { palette.disabled_opacity };
    let tint = |c: Color32| c.gamma_multiply(alpha_mul);

    let box_w = 75.0;
    let gap = 8.0;
    let base_lbl_w = 88.0f32.min(full_w * 0.32);
    let max_lbl_w = (full_w - box_w - gap * 2.0 - 52.0).max(base_lbl_w);

    // Measure label width so long strings never overflow left of `row_rect.left()`
    let mut lbl_font_sz = 13.0f32;
    let mut lbl_galley = ui.painter().layout_no_wrap(
        spec.label.to_owned(),
        ui_font(lbl_font_sz, Weight::Semibold),
        tint(to_color32(palette.text)),
    );
    if lbl_galley.size().x + 4.0 > max_lbl_w {
        lbl_font_sz = (13.0 * (max_lbl_w - 4.0) / lbl_galley.size().x.max(1.0)).clamp(10.0, 13.0);
        lbl_galley = ui.painter().layout_no_wrap(
            spec.label.to_owned(),
            ui_font(lbl_font_sz, Weight::Semibold),
            tint(to_color32(palette.text)),
        );
    }
    let sub_galley = spec.sublabel.map(|sub| {
        ui.painter().layout_no_wrap(
            sub.to_owned(),
            ui_font(10.5, Weight::Medium),
            tint(to_color32(palette.dim)),
        )
    });
    let sub_w = sub_galley.as_ref().map_or(0.0, |g| g.size().x);
    let needed_lbl_w = lbl_galley.size().x.max(sub_w) + 4.0;
    let label_w = needed_lbl_w.clamp(base_lbl_w, max_lbl_w);

    let label_rect = Rect::from_min_size(row_rect.min, Vec2::new(label_w, row_h));
    let box_rect = Rect::from_min_size(
        Pos2::new(row_rect.right() - box_w, row_rect.center().y - 11.5),
        Vec2::new(box_w, 23.0),
    );
    let track_rect = Rect::from_min_max(
        Pos2::new(label_rect.right() + gap, row_rect.top()),
        Pos2::new(
            (box_rect.left() - gap).max(label_rect.right() + gap + 24.0),
            row_rect.bottom(),
        ),
    );

    // 1. Right-aligned label clipped safely inside `label_rect` (zero overflow, zero ellipsis)
    let lbl_resp = ui.interact(
        label_rect,
        ui.make_persistent_id((id_salt, "lbl")),
        if spec.enabled { Sense::click() } else { Sense::hover() },
    );
    let lbl_painter = ui.painter().with_clip_rect(label_rect.expand2(Vec2::new(1.0, 2.0)));
    if let Some(sub_g) = sub_galley {
        let line_gap = 2.0;
        let total_h = lbl_galley.size().y + line_gap + sub_g.size().y;
        let top_y = row_rect.center().y - total_h * 0.5;
        let gx = (label_rect.right() - lbl_galley.size().x).max(label_rect.left());
        let lbl_h = lbl_galley.size().y;
        lbl_painter.galley(
            Pos2::new(gx, top_y),
            lbl_galley,
            tint(to_color32(palette.text)),
        );
        let sx = (label_rect.right() - sub_g.size().x).max(label_rect.left());
        lbl_painter.galley(
            Pos2::new(sx, top_y + lbl_h + line_gap),
            sub_g,
            tint(to_color32(palette.dim)),
        );
    } else {
        let gx = (label_rect.right() - lbl_galley.size().x).max(label_rect.left());
        lbl_painter.galley(
            Pos2::new(gx, row_rect.center().y - lbl_galley.size().y * 0.5),
            lbl_galley,
            tint(to_color32(palette.text)),
        );
    }

    let mut changed = false;
    if spec.enabled && lbl_resp.double_clicked() {
        *value = spec.rest;
        changed = true;
    }

    // 2. Flat 3 px track & vertical rounded white thumb (`ValueSlider.swift`)
    let bar_y = row_rect.center().y;
    let bar_left = track_rect.left() + 5.0;
    let bar_right = (track_rect.right() - 5.0).max(bar_left + 8.0);
    let span = (spec.max - spec.min).max(1e-6);

    let track_id = ui.make_persistent_id((id_salt, "trk"));
    let trk_resp = ui.interact(
        track_rect,
        track_id,
        if spec.enabled {
            Sense::click_and_drag()
        } else {
            Sense::hover()
        },
    );
    if spec.enabled && (trk_resp.hovered() || trk_resp.dragged()) {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
    }

    if spec.enabled {
        if trk_resp.double_clicked() {
            *value = spec.rest;
            changed = true;
        } else if trk_resp.drag_started() {
            let alt = ui.input(|i| i.modifiers.alt);
            if !alt {
                if let Some(pos) = trk_resp.interact_pointer_pos() {
                    let t = ((pos.x - bar_left) / (bar_right - bar_left)).clamp(0.0, 1.0);
                    *value = (spec.min + t * span).clamp(spec.min, spec.max);
                    changed = true;
                }
            }
        } else if trk_resp.dragged() {
            let alt = ui.input(|i| i.modifiers.alt);
            let scale = if alt { 0.25 } else { 1.0 };
            let dx = trk_resp.drag_delta().x;
            let dv = (dx / (bar_right - bar_left).max(12.0)) * span * scale;
            let mut next = (*value + dv).clamp(spec.min, spec.max);
            if !alt && (next - spec.rest).abs() < span * 0.010 {
                next = spec.rest;
            }
            if (next - *value).abs() > 1e-6 {
                *value = next;
                changed = true;
            }
        } else if trk_resp.clicked() {
            if let Some(pos) = trk_resp.interact_pointer_pos() {
                let t = ((pos.x - bar_left) / (bar_right - bar_left)).clamp(0.0, 1.0);
                *value = (spec.min + t * span).clamp(spec.min, spec.max);
                changed = true;
            }
        }
    }

    let rest_t = ((spec.rest - spec.min) / span).clamp(0.0, 1.0);
    let rest_x = bar_left + rest_t * (bar_right - bar_left);
    let val_t = ((*value - spec.min) / span).clamp(0.0, 1.0);
    let thumb_x = bar_left + val_t * (bar_right - bar_left);

    let bar_rect = Rect::from_min_max(
        Pos2::new(bar_left, bar_y - 1.5),
        Pos2::new(bar_right, bar_y + 1.5),
    );

    if let Some((c_l, c_r)) = spec.gradient {
        // Seamless single-mesh GPU vertex-interpolated gradient track (flat, no stroke)
        let mut mesh = Mesh::default();
        let cl = tint(c_l);
        let cr = tint(c_r);
        mesh.colored_vertex(bar_rect.left_top(), cl);
        mesh.colored_vertex(bar_rect.right_top(), cr);
        mesh.colored_vertex(bar_rect.right_bottom(), cr);
        mesh.colored_vertex(bar_rect.left_bottom(), cl);
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);
        ui.painter().add(Shape::mesh(mesh));
    } else {
        // Flat 3 px `palette.rule` bar, no stroke, no rest-to-thumb fill (`ValueSlider.swift:183`)
        ui.painter().rect_filled(
            bar_rect,
            CornerRadius::ZERO,
            tint(to_color32(palette.rule)),
        );
    }

    // Rest detent tick: 1 px wide × 11 px tall, `palette.secondary_text` at 55% alpha
    ui.painter().rect_filled(
        Rect::from_center_size(Pos2::new(rest_x, bar_y), Vec2::new(1.0, 11.0)),
        CornerRadius::ZERO,
        tint(to_color32(palette.secondary_text).gamma_multiply(0.55)),
    );

    // White rounded thumb (`9 × 19`, r3, soft ~28% black shadow 1 px down, `1.12×` while dragging)
    let thumb_scale = if trk_resp.dragged() { 1.12 } else { 1.0 };
    let thumb_sz = Vec2::new(9.0 * thumb_scale, 19.0 * thumb_scale);
    let thumb_rect = Rect::from_center_size(Pos2::new(thumb_x, bar_y), thumb_sz);
    let thumb_shadow = egui::Shadow {
        offset: [0, 1],
        blur: 3,
        spread: 0,
        color: Color32::from_black_alpha(if spec.enabled { 72 } else { 28 }),
    };
    ui.painter()
        .add(Shape::Rect(thumb_shadow.as_shape(thumb_rect, CornerRadius::same(3))));
    ui.painter().rect_filled(
        thumb_rect,
        CornerRadius::same(3),
        tint(to_color32(palette.selection)),
    );

    // 3. Right-aligned Semibold UI value box (click to type, drag horizontally to scrub, right-click to reset)
    let edit_state_id = ui.make_persistent_id((id_salt, "editing_txt"));
    let editing_txt: Option<String> = ui.data_mut(|d| d.get_temp(edit_state_id));

    if let Some(mut buf) = editing_txt {
        ui.painter().rect_filled(
            box_rect,
            CornerRadius::same(6),
            to_color32(palette.card),
        );
        ui.painter().rect_stroke(
            box_rect,
            CornerRadius::same(6),
            Stroke::new(1.0, to_color32(palette.accent)),
            egui::StrokeKind::Inside,
        );
        let inner_edit = box_rect.shrink2(Vec2::new(7.0, 1.0));
        let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner_edit));
        let te = child.add_sized(
            inner_edit.size(),
            egui::TextEdit::singleline(&mut buf)
                .frame(egui::Frame::NONE)
                .text_color(to_color32(palette.text))
                .font(ui_font(12.0, Weight::Semibold))
                .align(Align2::RIGHT_CENTER),
        );
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
            ui.data_mut(|d| d.remove::<String>(edit_state_id));
            te.surrender_focus();
        } else if te.lost_focus() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let cleaned = buf
                .trim()
                .trim_end_matches(spec.suffix.trim())
                .trim()
                .trim_start_matches('+');
            if let Ok(parsed) = cleaned.parse::<f32>() {
                *value = parsed.clamp(spec.min, spec.max);
                changed = true;
            }
            ui.data_mut(|d| d.remove::<String>(edit_state_id));
            te.surrender_focus();
        } else {
            ui.data_mut(|d| d.insert_temp(edit_state_id, buf));
        }
    } else {
        let box_resp = ui.interact(
            box_rect,
            ui.make_persistent_id((id_salt, "box")),
            if spec.enabled {
                Sense::click_and_drag()
            } else {
                Sense::hover()
            },
        );
        let box_bg = if spec.enabled && box_resp.hovered() {
            to_color32(palette.card_hover())
        } else {
            to_color32(palette.card)
        };
        ui.painter()
            .rect_filled(box_rect, CornerRadius::same(6), tint(box_bg));
        let formatted = format_tabular_value(*value, spec.decimals, spec.suffix, spec.show_plus);
        let is_non_default = (*value - spec.rest).abs() > span * 0.002;
        ui.painter().text(
            Pos2::new(box_rect.right() - 7.0, box_rect.center().y),
            Align2::RIGHT_CENTER,
            formatted,
            ui_font(12.0, Weight::Semibold),
            tint(if is_non_default {
                to_color32(palette.text)
            } else {
                to_color32(palette.secondary_text)
            }),
        );
        if spec.enabled {
            if box_resp.secondary_clicked() || box_resp.double_clicked() {
                *value = spec.rest;
                changed = true;
            } else if box_resp.clicked() {
                let raw_str = format!("{:.*}", spec.decimals, *value);
                ui.data_mut(|d| d.insert_temp(edit_state_id, raw_str));
            } else if box_resp.dragged() {
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                let step = span / 220.0 * if ui.input(|i| i.modifiers.alt) { 0.25 } else { 1.0 };
                *value = (*value + box_resp.drag_delta().x * step).clamp(spec.min, spec.max);
                changed = true;
            }
        }
    }

    changed
}

pub fn format_tabular_value(v: f32, decimals: usize, suffix: &str, show_plus: bool) -> String {
    let clean = if v.abs() < 1e-4 { 0.0 } else { v };
    let sign = if show_plus && clean > 1e-4 { "+" } else { "" };
    format!("{sign}{clean:.*}{suffix}", decimals)
}

/// Draggable horizontal `StripSplit` resize grip under Film & Paper 2D grids (`StockPreviewPanel.swift`).
pub fn strip_split_grip(
    ui: &mut Ui,
    palette: &StudioPalette,
    _id_salt: &str,
    height: &mut f32,
    min_h: f32,
    max_h: f32,
) {
    let full_w = ui.available_width().max(80.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(full_w, 9.0), Sense::drag());
    if resp.hovered() || resp.dragged() {
        ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
    }
    if resp.dragged() {
        *height = (*height + resp.drag_delta().y).clamp(min_h, max_h);
    }
    let pill_c = if resp.hovered() || resp.dragged() {
        to_color32(palette.secondary_text)
    } else {
        to_color32(palette.rule)
    };
    let pill = Rect::from_center_size(rect.center(), Vec2::new(34.0, 3.0));
    ui.painter().rect_filled(pill, CornerRadius::same(2), pill_c);
}

/// Horizontal row of compact choice chips (`#FFFFFF` `palette.selection` when chosen, `#30343B` `palette.card` otherwise).
pub fn choice_chips<T: Copy + PartialEq>(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    current: &mut T,
    items: &[(T, &str)],
) -> bool {
    let mut changed = false;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
        for (idx, &(val, label)) in items.iter().enumerate() {
            let picked = *current == val;
            let chip_font = ui_font(12.0, if picked { Weight::Semibold } else { Weight::Medium });
            let galley = ui.painter().layout_no_wrap(
                label.to_owned(),
                chip_font.clone(),
                Color32::WHITE,
            );
            let sz = Vec2::new(galley.size().x + 16.0, 23.0);
            let (rect, resp) = ui.allocate_exact_size(sz, Sense::click());
            let _ = (id_salt, idx);
            if resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            let bg = if picked {
                to_color32(palette.selection)
            } else if resp.hovered() {
                to_color32(palette.card_hover())
            } else {
                to_color32(palette.card)
            };
            let fg = if picked {
                to_color32(palette.on_selection)
            } else if resp.hovered() {
                to_color32(palette.text)
            } else {
                to_color32(palette.secondary_text)
            };
            ui.painter().rect_filled(rect, CornerRadius::same(6), bg);
            if !picked {
                ui.painter().rect_stroke(
                    rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.35)),
                    egui::StrokeKind::Inside,
                );
            }
            ui.painter().text(
                rect.center(),
                Align2::CENTER_CENTER,
                label,
                chip_font,
                fg,
            );
            if resp.clicked() && !picked {
                *current = val;
                changed = true;
            }
        }
    });
    changed
}

/// Crisp vector-painted circular toolbar icon button (`28x26 px` disc).
pub fn circular_icon_button(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    tooltip: &str,
    active: bool,
    enabled: bool,
    draw_icon: impl FnOnce(&egui::Painter, Rect, Color32),
) -> Response {
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(28.0, 26.0),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let _ = id_salt;
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let bg = if active {
        to_color32(palette.accent)
    } else if enabled && resp.is_pointer_button_down_on() {
        to_color32(palette.card_active())
    } else if enabled && resp.hovered() {
        to_color32(palette.card_hover())
    } else {
        to_color32(palette.card)
    };
    let fg = if active {
        to_color32(palette.on_selection)
    } else {
        to_color32(palette.text)
    };
    ui.painter()
        .circle_filled(rect.center(), 12.5, bg.gamma_multiply(alpha));
    if !active {
        ui.painter().circle_stroke(
            rect.center(),
            12.5,
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45 * alpha)),
        );
    }
    draw_icon(ui.painter(), rect, fg.gamma_multiply(alpha));
    resp.on_hover_text(tooltip)
}

/// Studio rounded icon button (`size`, custom corner radius, `#FFFFFF` selection or `#30343B` card).
#[allow(clippy::too_many_arguments)]
pub fn studio_icon_button(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    tooltip: &str,
    active: bool,
    enabled: bool,
    size: Vec2,
    corner_radius: u8,
    draw_icon: impl FnOnce(&egui::Painter, Rect, Color32),
) -> Response {
    let (rect, resp) = ui.allocate_exact_size(
        size,
        if enabled { Sense::click() } else { Sense::hover() },
    );
    let _ = id_salt;
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let bg = if active {
        to_color32(palette.selection)
    } else if enabled && resp.is_pointer_button_down_on() {
        to_color32(palette.card_active())
    } else if enabled && resp.hovered() {
        to_color32(palette.card_hover())
    } else {
        to_color32(palette.card)
    };
    let fg = if active {
        to_color32(palette.on_selection)
    } else if enabled && resp.hovered() {
        to_color32(palette.text)
    } else {
        to_color32(palette.secondary_text)
    };
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(corner_radius),
        bg.gamma_multiply(alpha),
    );
    if !active {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(corner_radius),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.40 * alpha)),
            egui::StrokeKind::Inside,
        );
    }
    draw_icon(ui.painter(), rect, fg.gamma_multiply(alpha));
    resp.on_hover_text(tooltip)
}

/// Studio capsule text button (eliminates raw native `egui::Button` across toolbars, headers & sheets).
pub fn studio_pill_button(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    label: &str,
    selected: bool,
    accent_action: bool,
    enabled: bool,
    height: f32,
) -> Response {
    let _ = id_salt;
    let font = ui_font(
        11.8,
        if selected || accent_action {
            Weight::Semibold
        } else {
            Weight::Medium
        },
    );
    let galley = ui.painter().layout_no_wrap(label.to_owned(), font.clone(), Color32::WHITE);
    let pad_x = if height <= 23.0 { 12.0 } else { 16.0 };
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new((galley.size().x + pad_x).max(height + 4.0), height),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let radius = (height * 0.5).round() as u8;
    let bg = if accent_action {
        if enabled && resp.hovered() {
            Color32::from_rgb(0xEB, 0xB6, 0x6E)
        } else {
            to_color32(palette.accent)
        }
    } else if selected {
        to_color32(palette.selection)
    } else if enabled && resp.is_pointer_button_down_on() {
        to_color32(palette.card_active())
    } else if enabled && resp.hovered() {
        to_color32(palette.card_hover())
    } else {
        to_color32(palette.card)
    };
    let fg = if accent_action || selected {
        to_color32(palette.on_selection)
    } else {
        to_color32(palette.text)
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(radius), bg.gamma_multiply(alpha));
    if !accent_action && !selected {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(radius),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45 * alpha)),
            egui::StrokeKind::Inside,
        );
    }
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        label,
        font,
        fg.gamma_multiply(alpha),
    );
    resp
}

/// Studio dropdown trigger capsule with vector-painted down chevron (for `egui::Popup::menu(&resp)`).
pub fn studio_dropdown_pill(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    label: &str,
    height: f32,
) -> Response {
    let _ = id_salt;
    let font = FontId::new(11.5, FontFamily::Proportional);
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font.clone(), Color32::WHITE);
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(galley.size().x + 26.0, height),
        Sense::click(),
    );
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let radius = (height * 0.5).round() as u8;
    let bg = if resp.hovered() {
        to_color32(palette.card_hover())
    } else {
        to_color32(palette.card)
    };
    let fg = if resp.hovered() {
        to_color32(palette.text)
    } else {
        to_color32(palette.secondary_text)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(radius), bg);
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(radius),
        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
        egui::StrokeKind::Inside,
    );
    ui.painter().text(
        Pos2::new(rect.left() + 10.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        font,
        fg,
    );
    // Crisp vector chevron
    let cx = rect.right() - 10.0;
    let cy = rect.center().y + 0.5;
    let stroke = Stroke::new(1.3, fg);
    ui.painter().line_segment(
        [Pos2::new(cx - 3.2, cy - 1.6), Pos2::new(cx, cy + 1.8)],
        stroke,
    );
    ui.painter().line_segment(
        [Pos2::new(cx, cy + 1.8), Pos2::new(cx + 3.2, cy - 1.6)],
        stroke,
    );
    resp
}

/// Studio popup menu row with optional checkmark and right-aligned monospace shortcut hint.
pub fn studio_menu_item(
    ui: &mut Ui,
    palette: &StudioPalette,
    label: &str,
    shortcut: Option<&str>,
    selected: bool,
    enabled: bool,
) -> bool {
    let w = ui.available_width().max(180.0);
    let (rect, resp) = ui.allocate_exact_size(
        Vec2::new(w, 25.0),
        if enabled { Sense::click() } else { Sense::hover() },
    );
    if enabled && resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(5),
            to_color32(palette.card_hover()),
        );
    }
    let alpha = if enabled { 1.0 } else { palette.disabled_opacity };
    let fg = to_color32(palette.text).gamma_multiply(alpha);

    if selected {
        let c = Pos2::new(rect.left() + 9.0, rect.center().y);
        let ck = Stroke::new(1.5, to_color32(palette.accent).gamma_multiply(alpha));
        ui.painter()
            .line_segment([Pos2::new(c.x - 3.0, c.y), Pos2::new(c.x - 0.5, c.y + 2.8)], ck);
        ui.painter().line_segment(
            [Pos2::new(c.x - 0.5, c.y + 2.8), Pos2::new(c.x + 4.0, c.y - 3.0)],
            ck,
        );
    }
    ui.painter().text(
        Pos2::new(rect.left() + 20.0, rect.center().y),
        Align2::LEFT_CENTER,
        label,
        FontId::new(12.0, FontFamily::Proportional),
        fg,
    );
    if let Some(sc) = shortcut {
        ui.painter().text(
            Pos2::new(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            sc,
            ui_font(10.5, Weight::Medium),
            to_color32(palette.dim).gamma_multiply(alpha),
        );
    }
    enabled && resp.clicked()
}

/// Studio recessed single-line text field (`palette.recessed_track()` + `1 px` `palette.rule`/`accent` stroke,
/// `.frame(false)` so zero raw `egui::TextEdit` chrome ever leaks).
pub fn studio_text_edit_singleline(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    text: &mut String,
    desired_width: f32,
    height: f32,
) -> Response {
    let w = desired_width.max(48.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, height), Sense::hover());
    let te_id = ui.make_persistent_id((id_salt, "studio_te"));
    let has_focus = ui.ctx().memory(|m| m.has_focus(te_id));
    let stroke_c = if has_focus {
        to_color32(palette.accent)
    } else {
        to_color32(palette.rule)
    };
    ui.painter().rect_filled(
        rect,
        CornerRadius::same(5),
        to_color32(palette.recessed_track()),
    );
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(5),
        Stroke::new(1.0, stroke_c),
        egui::StrokeKind::Inside,
    );
    let inner = rect.shrink2(Vec2::new(6.0, 2.0));
    let mut child = ui.new_child(egui::UiBuilder::new().max_rect(inner));
    child.add_sized(
        inner.size(),
        egui::TextEdit::singleline(text)
            .id(te_id)
            .frame(egui::Frame::NONE)
            .text_color(to_color32(palette.text))
            .font(FontId::new(12.0, FontFamily::Proportional)),
    )
}
