//! `Edit` Inspector Column (`AdjustColumn.swift`, `AdjustSliders.swift`, `HSLPanel.swift`, `LUTTool.swift`):
//! - `EditPresetsSection` + **all 12 reorderable Capture One style collapsible cards (`AdjustLayout`)**
//! - Drag-to-reorder headers (`≡` drag handle) + context-menu `Move Up` / `Move Down` + collapse
//! - Exact Layer 2 ranges & controls + `.lcp` `ca_amount` + optical diffusion & character parameters
//! - Inline collapsible **`Repair (Dust & Scratches)`** and **`Watermarks (Base / Full)`** cards
//!   directly wired to `FrameEdit.repairs` and `FrameEdit.watermarks`.

use egui::{
    Align2, Color32, CornerRadius, Painter, Pos2, Rect, Sense, Stroke, Ui, Vec2,
};
use uuid::Uuid;

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    AdjustLayout, AdjustTool, ChannelMixer, ColourBalanceZone, ColourWheels, CubeLutData,
    Curve5x256, CurveMode, FrameEdit, HslBand, Layer2Params, LensProfileChoice, Lut3dRef,
    LutEncoding, RepairItem, RepairKind, ToneViewMode, WatermarkAnchor, WatermarkFill,
    WatermarkPlacement, WatermarkStage,
};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, fold_rule, paint_chevron, paint_grip_bars, paint_reset_glyph,
    studio_anchor_grid_3x3, studio_check_row, studio_menu_item, studio_mini_button, studio_pill,
    studio_text_edit, sync_shared_i18n, tr_clean, tr_quad,
};
use crate::widgets::colour_wheels::show_colour_wheels;
use crate::widgets::controls::{
    choice_chips, segmented_pills, studio_slider, studio_toggle, SliderSpec,
};
use crate::widgets::curve_editor::{show_curve_editor, CurveEditorProps, CurveEditorTarget};

#[derive(Clone, Debug)]
pub struct SavedEditPreset {
    pub name: String,
    pub params: Layer2Params,
}

#[derive(Clone, Debug)]
pub struct EditUiState {
    pub layout: AdjustLayout,
    pub dragging_tool: Option<AdjustTool>,
    pub tone_view: ToneViewMode,
    pub active_hsl_band: usize,
    pub active_mixer_tab: usize,
    pub active_wheel_zone: ColourBalanceZone,
    pub curve_channel: usize,
    pub curve_mode: CurveMode,
    pub curve_selected_pt: Option<usize>,
    pub wb_eyedropper_active: bool,
    pub lut_encoding: LutEncoding,
    pub managed_luts: Vec<(String, CubeLutData)>,
    pub lut_import_error: Option<String>,
    pub presets: Vec<SavedEditPreset>,
    pub new_preset_name: String,
    pub lens_character_preset: &'static str,
    pub lens_character_amount: f32,
    pub lens_optics_advanced_open: bool,
    pub repair_card_open: bool,
    pub watermark_card_open: bool,
}

impl Default for EditUiState {
    fn default() -> Self {
        let warm_lut = CubeLutData::identity(17, LutEncoding::SRgb).expect("17^3 LUT");
        Self {
            layout: AdjustLayout::default(),
            dragging_tool: None,
            tone_view: ToneViewMode::HighlightsShadows,
            active_hsl_band: 0,
            active_mixer_tab: 0,
            active_wheel_zone: ColourBalanceZone::Highlights,
            curve_channel: 0,
            curve_mode: CurveMode::Point,
            curve_selected_pt: None,
            wb_eyedropper_active: false,
            lut_encoding: LutEncoding::SRgb,
            managed_luts: vec![("Cineon Warm Print 17³".to_owned(), warm_lut)],
            lut_import_error: None,
            presets: vec![
                SavedEditPreset {
                    name: "Crisp Editorial".to_owned(),
                    params: Layer2Params {
                        contrast: 12.0,
                        highlights: -18.0,
                        shadows: 10.0,
                        vibrance: 8.0,
                        ..Layer2Params::default()
                    },
                },
                SavedEditPreset {
                    name: "Soft Matte Portrait".to_owned(),
                    params: Layer2Params {
                        contrast: -10.0,
                        blacks: 8.0,
                        temperature: 6.0,
                        ..Layer2Params::default()
                    },
                },
            ],
            new_preset_name: String::new(),
            lens_character_preset: "off",
            lens_character_amount: 100.0,
            lens_optics_advanced_open: false,
            repair_card_open: false,
            watermark_card_open: false,
        }
    }
}

pub fn show_edit_inspector(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    edit: &mut FrameEdit,
    state: &mut EditUiState,
    histogram_256x4: &[u32],
    hdr_share: f32,
) -> bool {
    sync_shared_i18n(i18n);
    let mut changed = false;

    // 1. `EditPresetsSection` flat folding section (`FoldRule` + `FoldHeader`)
    fold_rule(ui, palette);
    {
        let w = ui.available_width().max(140.0);
        let (p_rect, p_resp) = ui.allocate_exact_size(Vec2::new(w, 31.0), Sense::click());
        if p_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            ui.painter().rect_filled(
                p_rect,
                CornerRadius::same(4),
                to_color32(palette.card).gamma_multiply(0.5),
            );
        }
        if p_resp.clicked() {
            state.layout.presets_open = !state.layout.presets_open;
        }
        paint_chevron(
            ui.painter(),
            Pos2::new(p_rect.left() + 8.0, p_rect.center().y),
            state.layout.presets_open,
            to_color32(palette.dim),
        );
        ui.painter().text(
            Pos2::new(p_rect.left() + 22.0, p_rect.center().y),
            Align2::LEFT_CENTER,
            tr_clean(i18n, "Presets"),
            ui_font(
                12.0,
                if state.layout.presets_open {
                    Weight::Semibold
                } else {
                    Weight::Medium
                },
            ),
            to_color32(if state.layout.presets_open {
                palette.text
            } else {
                palette.secondary_text
            }),
        );

        if state.layout.presets_open {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                for (pi, preset) in state.presets.iter().enumerate() {
                    let disp_name = localize_builtin_edit_preset_name(i18n, &preset.name);
                    if studio_pill(ui, palette, ("ed_preset", pi), &disp_name, false, false, true)
                        .clicked()
                    {
                        edit.adjustments = preset.params.clone();
                        changed = true;
                    }
                }
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let hint = format!("{}…", tr_clean(i18n, "Save Preset"));
                let _ = studio_text_edit(
                    ui,
                    palette,
                    &mut state.new_preset_name,
                    &hint,
                    (ui.available_width() - 68.0).max(96.0),
                    false,
                );
                let can_save = !state.new_preset_name.trim().is_empty();
                if studio_mini_button(ui, palette, &format!("＋ {}", tr_clean(i18n, "Save")), can_save)
                    .clicked()
                {
                    state.presets.push(SavedEditPreset {
                        name: state.new_preset_name.trim().to_owned(),
                        params: edit.adjustments.clone(),
                    });
                    state.new_preset_name.clear();
                }
            });
            ui.add_space(6.0);
        }
    }

    // 2. Normalize persisted order so all 12 tools are always present exactly once
    state.layout.order = AdjustTool::order_from(&state.layout.order);
    let ordered = state.layout.order.clone();
    let mut swap_req: Option<(usize, usize)> = None;

    for (idx, tool) in ordered.iter().copied().enumerate() {
        let is_open = state.layout.open.contains(&tool);
        let modified = is_tool_modified(tool, edit);

        fold_rule(ui, palette);
        {
            let row_w = ui.available_width().max(160.0);
            let (h_rect, h_resp) = ui.allocate_exact_size(Vec2::new(row_w, 31.0), Sense::click());

            if state.dragging_tool == Some(tool) {
                ui.painter().rect_filled(
                    h_rect,
                    CornerRadius::same(4),
                    to_color32(palette.card),
                );
            } else if h_resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                ui.painter().rect_filled(
                    h_rect,
                    CornerRadius::same(4),
                    to_color32(palette.card).gamma_multiply(0.5),
                );
            }

            paint_chevron(
                ui.painter(),
                Pos2::new(h_rect.left() + 8.0, h_rect.center().y),
                is_open,
                to_color32(palette.dim),
            );
            paint_tool_glyph(
                ui.painter(),
                Pos2::new(h_rect.left() + 24.0, h_rect.center().y),
                tool,
                to_color32(if is_open {
                    palette.text
                } else {
                    palette.secondary_text
                }),
            );

            let title = tool_localized_title(tool, i18n);
            let title_font = ui_font(12.0, if is_open { Weight::Semibold } else { Weight::Medium });
            let clipped_title = elide_text(
                ui.painter(),
                &title,
                title_font.clone(),
                (h_rect.width() - 92.0).max(48.0),
            );
            ui.painter().text(
                Pos2::new(h_rect.left() + 38.0, h_rect.center().y),
                Align2::LEFT_CENTER,
                clipped_title,
                title_font,
                to_color32(if is_open {
                    palette.text
                } else {
                    palette.secondary_text
                }),
            );

            if modified {
                ui.painter().circle_filled(
                    Pos2::new(h_rect.right() - 44.0, h_rect.center().y),
                    3.0,
                    to_color32(palette.accent),
                );
            }

            // Reset button when modified
            let rst_rect = Rect::from_center_size(
                Pos2::new(h_rect.right() - 28.0, h_rect.center().y),
                Vec2::splat(20.0),
            );
            let rst_resp = ui.interact(
                rst_rect,
                ui.make_persistent_id(("edit_rst", tool)),
                Sense::click(),
            );
            let rst_clicked = rst_resp.clicked();
            if modified {
                paint_reset_glyph(
                    ui.painter(),
                    rst_rect.center(),
                    4.8,
                    if rst_resp.hovered() {
                        to_color32(palette.text)
                    } else {
                        to_color32(palette.secondary_text)
                    },
                );
                if rst_resp.on_hover_text(tr_clean(i18n, "Reset")).clicked() {
                    reset_tool(tool, edit);
                    changed = true;
                }
            }

            // Right-hand `≡` Drag-to-Reorder grip!
            let grip_rect = Rect::from_center_size(
                Pos2::new(h_rect.right() - 9.0, h_rect.center().y),
                Vec2::new(16.0, 22.0),
            );
            let grip_resp = ui.interact(
                grip_rect,
                ui.make_persistent_id(("edit_grip", tool)),
                Sense::drag(),
            );
            paint_grip_bars(
                ui.painter(),
                grip_rect.center(),
                if grip_resp.hovered() || state.dragging_tool == Some(tool) {
                    to_color32(palette.text)
                } else {
                    to_color32(palette.dim)
                },
            );

            if grip_resp.drag_started() {
                state.dragging_tool = Some(tool);
            }
            if state.dragging_tool == Some(tool) {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
                if let Some(ptr) = ui.input(|i| i.pointer.interact_pos()) {
                    if ptr.y < h_rect.top() - 8.0 && idx > 0 {
                        swap_req = Some((idx, idx - 1));
                    } else if ptr.y > h_rect.bottom() + 8.0 && idx + 1 < ordered.len() {
                        swap_req = Some((idx, idx + 1));
                    }
                }
                if ui.input(|i| i.pointer.any_released()) {
                    state.dragging_tool = None;
                }
            }

            if h_resp.clicked() && !rst_clicked {
                if is_open {
                    state.layout.open.remove(&tool);
                } else {
                    state.layout.open.insert(tool);
                }
            }

            // Context-menu `Move Up` / `Move Down` / `Reset`
            h_resp.context_menu(|ui| {
                ui.set_min_width(156.0);
                if studio_menu_item(ui, palette, &tr_clean(i18n, "Move Up"), false, idx > 0)
                    .clicked()
                {
                    swap_req = Some((idx, idx - 1));
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &tr_clean(i18n, "Move Down"),
                    false,
                    idx + 1 < ordered.len(),
                )
                .clicked()
                {
                    swap_req = Some((idx, idx + 1));
                    ui.close();
                }
                ui.separator();
                if studio_menu_item(ui, palette, &tr_clean(i18n, "Reset"), false, true).clicked() {
                    reset_tool(tool, edit);
                    changed = true;
                    ui.close();
                }
            });

            if state.layout.open.contains(&tool) {
                ui.add_space(4.0);
                changed |= show_tool_body(
                    ui,
                    palette,
                    i18n,
                    tool,
                    edit,
                    state,
                    histogram_256x4,
                    hdr_share,
                );
                ui.add_space(6.0);
            }
        }
    }

    if let Some((a, b)) = swap_req {
        state.layout.order.swap(a, b);
    }

    // 3. Inline Collapsible `Repair (Dust & Scratches)` Section (`FrameEdit.repairs`)
    changed |= show_inline_repair_card(ui, palette, i18n, edit, state);

    // 4. Inline Collapsible `Watermarks (Base / Full)` Section (`FrameEdit.watermarks`)
    changed |= show_inline_watermarks_card(ui, palette, i18n, edit, state);
    fold_rule(ui, palette);
    ui.add_space(6.0);

    changed
}

fn tool_localized_title(tool: AdjustTool, i18n: &I18nStore) -> String {
    match tool {
        AdjustTool::Brightness => {
            format!("{} & {}", tr_clean(i18n, "Brightness"), tr_clean(i18n, "Exposure"))
        }
        AdjustTool::Contrast => tr_clean(i18n, "Contrast"),
        AdjustTool::Tone => tr_clean(i18n, "Tone"),
        AdjustTool::Hsl => "HSL".to_owned(),
        AdjustTool::Channel => tr_clean(i18n, "Channels"),
        AdjustTool::Wheels => tr_clean(i18n, "Colour Wheels"),
        AdjustTool::Vibrance => tr_clean(i18n, "Vibrance"),
        AdjustTool::Saturation => tr_clean(i18n, "Saturation"),
        AdjustTool::Temperature => tr_clean(i18n, "White Balance"),
        AdjustTool::Curve => tr_clean(i18n, "Curve"),
        AdjustTool::Lens => tr_clean(i18n, "Lens {the edit section}"),
        AdjustTool::Lut => tr_clean(i18n, "LUT"),
    }
}

fn paint_tool_glyph(painter: &Painter, c: Pos2, tool: AdjustTool, color: Color32) {
    let s = Stroke::new(1.3, color);
    match tool {
        AdjustTool::Brightness => {
            painter.circle_stroke(c, 3.8, s);
            for k in 0..4 {
                let a = (k as f32) * std::f32::consts::FRAC_PI_4;
                let (sn, cs) = a.sin_cos();
                painter.line_segment(
                    [Pos2::new(c.x + cs * 4.8, c.y + sn * 4.8), Pos2::new(c.x + cs * 6.0, c.y + sn * 6.0)],
                    s,
                );
            }
        }
        AdjustTool::Contrast | AdjustTool::Tone => {
            painter.circle_stroke(c, 4.6, s);
            painter.line_segment([Pos2::new(c.x, c.y - 4.4), Pos2::new(c.x, c.y + 4.4)], s);
        }
        AdjustTool::Hsl | AdjustTool::Wheels => {
            painter.circle_stroke(c, 4.8, s);
            painter.circle_filled(c, 1.8, color);
        }
        AdjustTool::Channel => {
            for dx in [-3.5f32, 0.0, 3.5] {
                painter.line_segment(
                    [Pos2::new(c.x + dx, c.y - 4.5), Pos2::new(c.x + dx, c.y + 4.5)],
                    s,
                );
            }
        }
        AdjustTool::Vibrance | AdjustTool::Saturation => {
            let pts = [
                Pos2::new(c.x, c.y - 5.0),
                Pos2::new(c.x + 4.5, c.y),
                Pos2::new(c.x, c.y + 5.0),
                Pos2::new(c.x - 4.5, c.y),
            ];
            for i in 0..4 {
                painter.line_segment([pts[i], pts[(i + 1) % 4]], s);
            }
        }
        AdjustTool::Temperature => {
            painter.line_segment([Pos2::new(c.x, c.y - 4.8), Pos2::new(c.x, c.y + 3.0)], s);
            painter.circle_filled(Pos2::new(c.x, c.y + 3.6), 2.2, color);
        }
        AdjustTool::Curve => {
            painter.line_segment(
                [Pos2::new(c.x - 4.5, c.y + 4.0), Pos2::new(c.x - 1.0, c.y + 1.5)],
                s,
            );
            painter.line_segment(
                [Pos2::new(c.x - 1.0, c.y + 1.5), Pos2::new(c.x + 1.2, c.y - 1.8)],
                s,
            );
            painter.line_segment(
                [Pos2::new(c.x + 1.2, c.y - 1.8), Pos2::new(c.x + 4.5, c.y - 4.0)],
                s,
            );
        }
        AdjustTool::Lens => {
            painter.circle_stroke(c, 4.8, s);
            painter.circle_stroke(c, 2.2, s);
        }
        AdjustTool::Lut => {
            let r = Rect::from_center_size(c, Vec2::splat(8.8));
            painter.rect_stroke(r, CornerRadius::same(1), s, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(c.x, r.top()), Pos2::new(c.x, r.bottom())], s);
            painter.line_segment([Pos2::new(r.left(), c.y), Pos2::new(r.right(), c.y)], s);
        }
    }
}

fn is_tool_modified(tool: AdjustTool, edit: &FrameEdit) -> bool {
    let a = &edit.adjustments;
    match tool {
        AdjustTool::Brightness => a.exposure.abs() > 1e-4 || a.brightness.abs() > 1e-4,
        AdjustTool::Contrast => a.contrast.abs() > 1e-4,
        AdjustTool::Tone => {
            a.highlights.abs() > 1e-4
                || a.shadows.abs() > 1e-4
                || a.whites.abs() > 1e-4
                || a.blacks.abs() > 1e-4
        }
        AdjustTool::Hsl => a.hsl.iter().any(|b| {
            b.hue.abs() > 1e-4 || b.saturation.abs() > 1e-4 || b.luminance.abs() > 1e-4
        }),
        AdjustTool::Channel => a.channel_mixer != ChannelMixer::default(),
        AdjustTool::Wheels => !a.wheels.is_neutral(),
        AdjustTool::Vibrance => a.vibrance.abs() > 1e-4,
        AdjustTool::Saturation => a.saturation.abs() > 1e-4,
        AdjustTool::Temperature => a.temperature.abs() > 1e-4 || a.tint.abs() > 1e-4,
        AdjustTool::Curve => !a.curve.is_identity(),
        AdjustTool::Lens => {
            edit.decode.lens_correction
                || a.vignette_amount.abs() > 1e-4
                || edit.negative_lens.diffusion_active
                || edit.negative_lens.aberrations_active
                || edit.negative_lens.lens_blur_um > 1e-4
        }
        AdjustTool::Lut => a.lut.as_ref().is_some_and(|l| l.enabled),
    }
}

fn reset_tool(tool: AdjustTool, edit: &mut FrameEdit) {
    let a = &mut edit.adjustments;
    match tool {
        AdjustTool::Brightness => {
            a.exposure = 0.0;
            a.brightness = 0.0;
        }
        AdjustTool::Contrast => a.contrast = 0.0,
        AdjustTool::Tone => {
            a.highlights = 0.0;
            a.shadows = 0.0;
            a.whites = 0.0;
            a.blacks = 0.0;
        }
        AdjustTool::Hsl => a.hsl = [HslBand::default(); 8],
        AdjustTool::Channel => a.channel_mixer = ChannelMixer::default(),
        AdjustTool::Wheels => a.wheels = ColourWheels::default(),
        AdjustTool::Vibrance => a.vibrance = 0.0,
        AdjustTool::Saturation => a.saturation = 0.0,
        AdjustTool::Temperature => {
            a.temperature = 0.0;
            a.tint = 0.0;
        }
        AdjustTool::Curve => a.curve = Curve5x256::default(),
        AdjustTool::Lens => {
            edit.decode.lens_correction = false;
            edit.decode.lens_profile = None;
            edit.decode.distortion_amount = 100.0;
            edit.decode.ca_amount = 100.0;
            edit.decode.vignette_amount = 0.0;
            a.vignette_amount = 0.0;
            a.vignette_midpoint = 50.0;
            edit.negative_lens = Default::default();
        }
        AdjustTool::Lut => a.lut = None,
    }
}

#[allow(clippy::too_many_arguments)]
fn show_tool_body(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    tool: AdjustTool,
    edit: &mut FrameEdit,
    state: &mut EditUiState,
    histogram_256x4: &[u32],
    hdr_share: f32,
) -> bool {
    let mut changed = false;

    match tool {
        AdjustTool::Brightness => {
            changed |= studio_slider(
                ui,
                palette,
                "ed_exposure",
                &mut edit.adjustments.exposure,
                SliderSpec::new(&tr_clean(i18n, "Exposure"), -3.0, 3.0, 0.0)
                    .decimals(2)
                    .suffix(" EV")
                    .show_plus(true),
            );
            changed |= studio_slider(
                ui,
                palette,
                "ed_brightness",
                &mut edit.adjustments.brightness,
                SliderSpec::new(&tr_clean(i18n, "Brightness"), -50.0, 50.0, 0.0).show_plus(true),
            );
        }
        AdjustTool::Contrast => {
            changed |= studio_slider(
                ui,
                palette,
                "ed_contrast",
                &mut edit.adjustments.contrast,
                SliderSpec::new(&tr_clean(i18n, "Contrast"), -50.0, 50.0, 0.0).show_plus(true),
            );
        }
        AdjustTool::Tone => {
            let t_hs = tr_clean(i18n, "Highlights & Shadows");
            let t_wb = tr_clean(i18n, "Whites & Blacks");
            segmented_pills(
                ui,
                palette,
                "tone_view_mode",
                &mut state.tone_view,
                &[
                    (ToneViewMode::HighlightsShadows, &t_hs),
                    (ToneViewMode::WhitesBlacks, &t_wb),
                ],
                None,
                24.0,
            );
            ui.add_space(4.0);
            match state.tone_view {
                ToneViewMode::HighlightsShadows => {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "ed_highlights",
                        &mut edit.adjustments.highlights,
                        SliderSpec::new(&tr_clean(i18n, "Highlights"), -100.0, 100.0, 0.0)
                            .show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "ed_shadows",
                        &mut edit.adjustments.shadows,
                        SliderSpec::new(&tr_clean(i18n, "Shadows"), -100.0, 100.0, 0.0).show_plus(true),
                    );
                }
                ToneViewMode::WhitesBlacks => {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "ed_whites",
                        &mut edit.adjustments.whites,
                        SliderSpec::new(&tr_clean(i18n, "Whites"), -50.0, 50.0, 0.0).show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "ed_blacks",
                        &mut edit.adjustments.blacks,
                        SliderSpec::new(&tr_clean(i18n, "Blacks"), -50.0, 50.0, 0.0).show_plus(true),
                    );
                }
            }
        }
        AdjustTool::Vibrance => {
            changed |= studio_slider(
                ui,
                palette,
                "ed_vibrance",
                &mut edit.adjustments.vibrance,
                SliderSpec::new(&tr_clean(i18n, "Vibrance"), -100.0, 100.0, 0.0).show_plus(true),
            );
        }
        AdjustTool::Saturation => {
            changed |= studio_slider(
                ui,
                palette,
                "ed_saturation",
                &mut edit.adjustments.saturation,
                SliderSpec::new(&tr_clean(i18n, "Saturation"), -100.0, 100.0, 0.0).show_plus(true),
            );
        }
        AdjustTool::Temperature => {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "The finished picture"))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if studio_pill(
                        ui,
                        palette,
                        "ed_wb_eye_pill",
                        "⊕ WB",
                        false,
                        state.wb_eyedropper_active,
                        true,
                    )
                    .on_hover_text(tr_clean(i18n, "Click a neutral grey in the picture"))
                    .clicked()
                    {
                        state.wb_eyedropper_active = !state.wb_eyedropper_active;
                    }
                });
            });
            changed |= studio_slider(
                ui,
                palette,
                "ed_wb_temp",
                &mut edit.adjustments.temperature,
                SliderSpec::new(&tr_clean(i18n, "Temperature"), -100.0, 100.0, 0.0)
                    .show_plus(true)
                    .gradient(
                        Color32::from_rgb(0x4F, 0x7E, 0xC8),
                        Color32::from_rgb(0xD9, 0xA8, 0x4E),
                    ),
            );
            changed |= studio_slider(
                ui,
                palette,
                "ed_wb_tint",
                &mut edit.adjustments.tint,
                SliderSpec::new(&tr_clean(i18n, "Tint"), -100.0, 100.0, 0.0)
                    .show_plus(true)
                    .gradient(
                        Color32::from_rgb(0x4E, 0xA8, 0x5E),
                        Color32::from_rgb(0xC2, 0x58, 0x9C),
                    ),
            );
        }
        AdjustTool::Curve => {
            let hdr_marker = if edit.hdr.enable_hdr {
                Some((0.76, hdr_share))
            } else {
                None
            };
            changed |= show_curve_editor(
                ui,
                palette,
                i18n,
                CurveEditorProps {
                    id_salt: "edit_l2_curve",
                    target: CurveEditorTarget::EditLayer2,
                    curve: &mut edit.adjustments.curve,
                    active_channel: &mut state.curve_channel,
                    mode: &mut state.curve_mode,
                    selected_point: &mut state.curve_selected_pt,
                    latitude: None,
                    histogram_256x4: Some(histogram_256x4),
                    hdr_white_x: hdr_marker,
                },
            );
        }
        AdjustTool::Wheels => {
            changed |= show_colour_wheels(
                ui,
                palette,
                i18n,
                "edit_wheels",
                &mut edit.adjustments.wheels,
                &mut state.active_wheel_zone,
            );
        }
        AdjustTool::Hsl => {
            // 8 Colour Bands (`Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta`)
            let band_swatches: [(&str, Color32); 8] = [
                ("Red", Color32::from_rgb(0xDF, 0x4E, 0x46)),
                ("Orange", Color32::from_rgb(0xE4, 0x8A, 0x3A)),
                ("Yellow", Color32::from_rgb(0xDF, 0xCA, 0x46)),
                ("Green", Color32::from_rgb(0x58, 0xBF, 0x68)),
                ("Aqua", Color32::from_rgb(0x46, 0xBE, 0xC6)),
                ("Blue", Color32::from_rgb(0x4C, 0x7A, 0xE0)),
                ("Purple", Color32::from_rgb(0x8E, 0x5E, 0xDC)),
                ("Magenta", Color32::from_rgb(0xD4, 0x58, 0xA8)),
            ];
            let hsl_band_label = |key: &str| -> String {
                match key {
                    "Red" => tr_quad(i18n, "Red", "Red", "红", "紅", "レッド"),
                    "Orange" => tr_quad(i18n, "Orange", "Orange", "橙", "橙", "オレンジ"),
                    "Yellow" => tr_quad(i18n, "Yellow", "Yellow", "黄", "黃", "イエロー"),
                    "Green" => tr_quad(i18n, "Green", "Green", "绿", "綠", "グリーン"),
                    "Aqua" => tr_quad(i18n, "Aqua", "Aqua", "青", "青", "アクア"),
                    "Blue" => tr_quad(i18n, "Blue", "Blue", "蓝", "藍", "ブルー"),
                    "Purple" => tr_quad(i18n, "Purple", "Purple", "紫", "紫", "パープル"),
                    "Magenta" => tr_quad(i18n, "Magenta", "Magenta", "洋红", "洋紅", "マゼンタ"),
                    _ => tr_clean(i18n, key),
                }
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 5.0;
                for (b_i, &(key, sw_c)) in band_swatches.iter().enumerate() {
                    let picked = state.active_hsl_band == b_i;
                    let b_mod = {
                        let b = edit.adjustments.hsl[b_i];
                        b.hue.abs() > 1e-4 || b.saturation.abs() > 1e-4 || b.luminance.abs() > 1e-4
                    };
                    let (r_sw, resp) =
                        ui.allocate_exact_size(Vec2::new(26.0, 28.0), Sense::click());
                    let disc_c = Pos2::new(r_sw.center().x, r_sw.top() + 12.0);
                    ui.painter().circle_filled(disc_c, 9.5, sw_c);
                    if picked {
                        ui.painter().circle_stroke(
                            disc_c,
                            11.2,
                            Stroke::new(2.0, to_color32(palette.selection)),
                        );
                    }
                    if b_mod {
                        ui.painter().circle_filled(
                            Pos2::new(disc_c.x, r_sw.bottom() - 2.0),
                            2.2,
                            to_color32(palette.accent),
                        );
                    }
                    if resp.on_hover_text(hsl_band_label(key)).clicked() {
                        state.active_hsl_band = b_i;
                    }
                }
            });

            let act_idx = state.active_hsl_band.min(7);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(hsl_band_label(band_swatches[act_idx].0))
                        .size(11.0)
                        .color(to_color32(palette.secondary_text)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let b = edit.adjustments.hsl[act_idx];
                    if (b.hue.abs() > 1e-4 || b.saturation.abs() > 1e-4 || b.luminance.abs() > 1e-4)
                        && studio_mini_button(ui, palette, &tr_clean(i18n, "Reset Channel"), true)
                            .clicked()
                    {
                        edit.adjustments.hsl[act_idx] = HslBand::default();
                        changed = true;
                    }
                });
            });

            let band = &mut edit.adjustments.hsl[act_idx];
            changed |= studio_slider(
                ui,
                palette,
                "hsl_hue",
                &mut band.hue,
                SliderSpec::new(&tr_clean(i18n, "Hue"), -100.0, 100.0, 0.0).show_plus(true),
            );
            changed |= studio_slider(
                ui,
                palette,
                "hsl_sat",
                &mut band.saturation,
                SliderSpec::new(&tr_clean(i18n, "Saturation"), -100.0, 100.0, 0.0).show_plus(true),
            );
            changed |= studio_slider(
                ui,
                palette,
                "hsl_lum",
                &mut band.luminance,
                SliderSpec::new(&tr_clean(i18n, "Luminance"), -100.0, 100.0, 0.0).show_plus(true),
            );
        }
        AdjustTool::Channel => {
            let t_r = tr_clean(i18n, "Red {curve tab}");
            let t_g = tr_clean(i18n, "Green {curve tab}");
            let t_b = tr_clean(i18n, "Blue {curve tab}");
            segmented_pills(
                ui,
                palette,
                "chan_mix_tabs",
                &mut state.active_mixer_tab,
                &[(0, &t_r), (1, &t_g), (2, &t_b)],
                None,
                24.0,
            );
            ui.add_space(4.0);
            let cm = &mut edit.adjustments.channel_mixer;
            match state.active_mixer_tab {
                0 => {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_rr",
                        &mut cm.r_from_r,
                        SliderSpec::new(&t_r, 0.0, 200.0, 100.0).suffix("%"),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_rg",
                        &mut cm.r_from_g,
                        SliderSpec::new(&t_g, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_rb",
                        &mut cm.r_from_b,
                        SliderSpec::new(&t_b, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                }
                1 => {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_gr",
                        &mut cm.g_from_r,
                        SliderSpec::new(&t_r, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_gg",
                        &mut cm.g_from_g,
                        SliderSpec::new(&t_g, 0.0, 200.0, 100.0).suffix("%"),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_gb",
                        &mut cm.g_from_b,
                        SliderSpec::new(&t_b, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                }
                _ => {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_br",
                        &mut cm.b_from_r,
                        SliderSpec::new(&t_r, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_bg",
                        &mut cm.b_from_g,
                        SliderSpec::new(&t_g, -100.0, 100.0, 0.0)
                            .suffix("%")
                            .show_plus(true),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "cm_bb",
                        &mut cm.b_from_b,
                        SliderSpec::new(&t_b, 0.0, 200.0, 100.0).suffix("%"),
                    );
                }
            }
        }
        AdjustTool::Lut => {
            if edit.hdr.enable_hdr {
                ui.colored_label(
                    to_color32(palette.dim),
                    tr_clean(i18n, "Not applied to an HDR picture"),
                );
            }
            ui.horizontal(|ui| {
                let cur_name = edit
                    .adjustments
                    .lut
                    .as_ref()
                    .filter(|l| l.enabled)
                    .map(|l| localize_builtin_edit_preset_name(i18n, &l.name))
                    .unwrap_or_else(|| tr_clean(i18n, "None"));
                let pick_resp =
                    studio_pill(ui, palette, "ed_lut_pick_btn", &format!("{cur_name} ▾"), false, false, true);
                let pop_id = ui.make_persistent_id("ed_lut_pick_pop");
                if pick_resp.clicked() {
                    egui::Popup::toggle_id(ui.ctx(), pop_id);
                }
                egui::Popup::menu(&pick_resp).id(pop_id).show(|ui| {
                    ui.set_min_width(200.0);
                    if studio_menu_item(
                        ui,
                        palette,
                        &tr_clean(i18n, "None"),
                        edit.adjustments.lut.is_none(),
                        true,
                    )
                    .clicked()
                    {
                        edit.adjustments.lut = None;
                        changed = true;
                        ui.close();
                    }
                    for (name, lut_data) in &state.managed_luts {
                        let is_cur = edit
                            .adjustments
                            .lut
                            .as_ref()
                            .is_some_and(|l| l.id == lut_data.id);
                        let disp_name = localize_builtin_edit_preset_name(i18n, name);
                        if studio_menu_item(ui, palette, &disp_name, is_cur, true).clicked() {
                            edit.adjustments.lut = Some(Lut3dRef {
                                id: lut_data.id.clone(),
                                name: name.clone(),
                                enabled: true,
                                intensity: 100.0,
                            });
                            changed = true;
                            ui.close();
                        }
                    }
                });

                if studio_pill(
                    ui,
                    palette,
                    "ed_lut_imp_btn",
                    &tr_clean(i18n, "Import LUT…"),
                    false,
                    false,
                    true,
                )
                .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter(
                            &tr_quad(
                                i18n,
                                "3D LUT (.cube)",
                                "3D LUT (.cube)",
                                "3D 色彩查找表 (.cube)",
                                "3D 色彩查找表 (.cube)",
                                "3D LUT (.cube)",
                            ),
                            &["cube"],
                        )
                        .pick_file()
                    {
                        match crate::views::presets::parse_cube_lut_file(&path, state.lut_encoding)
                        {
                            Ok((title, parsed_lut)) => {
                                state.lut_import_error = None;
                                edit.adjustments.lut = Some(Lut3dRef {
                                    id: parsed_lut.id.clone(),
                                    name: title.clone(),
                                    enabled: true,
                                    intensity: 100.0,
                                });
                                state.managed_luts.push((title, parsed_lut));
                                changed = true;
                            }
                            Err(err) => {
                                state.lut_import_error = Some(err);
                            }
                        }
                    }
                }
            });

            if let Some(ref err) = state.lut_import_error {
                ui.colored_label(
                    to_color32(palette.danger),
                    crate::views::presets::localize_lut_error(i18n, err),
                );
            }

            ui.add_space(4.0);
            choice_chips(
                ui,
                palette,
                "ed_lut_enc",
                &mut state.lut_encoding,
                &[
                    (LutEncoding::SRgb, "sRGB"),
                    (LutEncoding::DisplayP3, "Display P3"),
                    (LutEncoding::Rec709, "Rec. 709"),
                ],
            );

            if let Some(lut_ref) = edit.adjustments.lut.as_mut() {
                changed |= studio_slider(
                    ui,
                    palette,
                    "ed_lut_int",
                    &mut lut_ref.intensity,
                    SliderSpec::new(&tr_clean(i18n, "Intensity"), 0.0, 100.0, 100.0)
                        .suffix("%")
                        .enabled(!edit.hdr.enable_hdr),
                );
            }
        }
        AdjustTool::Lens => {
            // 1. Pre-Film RAW `.lcp` Lens Correction (`selectable_label` active highlight fixed + `ca_amount` added!)
            ui.horizontal(|ui| {
                ui.strong(tr_clean(i18n, "Lens Correction"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if studio_toggle(ui, palette, &mut edit.decode.lens_correction).changed() {
                        changed = true;
                    }
                });
            });
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                let prof_lbl = edit
                    .decode
                    .lens_profile
                    .as_ref()
                    .map(|p| p.name.clone())
                    .unwrap_or_else(|| tr_clean(i18n, "Manufacturer Profile"));
                let lcp_resp = studio_pill(
                    ui,
                    palette,
                    "lens_lcp_pick_btn",
                    &format!("{prof_lbl} ▾"),
                    false,
                    false,
                    true,
                );
                let lcp_pop = ui.make_persistent_id("lens_lcp_pick_pop");
                if lcp_resp.clicked() {
                    egui::Popup::toggle_id(ui.ctx(), lcp_pop);
                }
                egui::Popup::menu(&lcp_resp).id(lcp_pop).show(|ui| {
                    ui.set_min_width(228.0);
                    let is_auto = edit.decode.lens_profile.is_none();
                    if studio_menu_item(
                        ui,
                        palette,
                        &tr_clean(i18n, "Manufacturer Profile"),
                        is_auto,
                        true,
                    )
                    .clicked()
                    {
                        edit.decode.lens_profile = None;
                        changed = true;
                        ui.close();
                    }
                    ui.separator();
                    for (id, make, name) in [
                        ("nikon-z-35-18s", "Nikon", "NIKKOR Z 35mm f/1.8 S"),
                        ("nikon-z-50-18s", "Nikon", "NIKKOR Z 50mm f/1.8 S"),
                        ("ricoh-gr-183", "Ricoh", "GR Lens 18.3mm f/2.8"),
                        ("fuji-xf-33-14", "Fujifilm", "XF 33mm F1.4 R LM WR"),
                    ] {
                        let is_selected = edit
                            .decode
                            .lens_profile
                            .as_ref()
                            .is_some_and(|p| p.id == id);
                        if studio_menu_item(
                            ui,
                            palette,
                            &format!("{make} · {name}"),
                            is_selected,
                            true,
                        )
                        .clicked()
                        {
                            edit.decode.lens_profile = Some(LensProfileChoice {
                                id: id.to_owned(),
                                name: name.to_owned(),
                                make: Some(make.to_owned()),
                            });
                            edit.decode.lens_correction = true;
                            changed = true;
                            ui.close();
                        }
                    }
                });

                if studio_mini_button(ui, palette, &tr_clean(i18n, "Add .lcp…"), true).clicked() {
                    let lcp_filter = tr_quad(
                        i18n,
                        "Adobe Lens Profile",
                        "Adobe Lens Profile",
                        "Adobe 镜头配置文件",
                        "Adobe 鏡頭描述檔",
                        "Adobe レンズプロファイル",
                    );
                    if let Some(p) = rfd::FileDialog::new()
                        .add_filter(&lcp_filter, &["lcp"])
                        .pick_file()
                    {
                        let fallback_lcp = tr_quad(
                            i18n,
                            "Custom LCP",
                            "Custom LCP",
                            "自定义 LCP",
                            "自訂 LCP",
                            "カスタム LCP",
                        );
                        let nm = p
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .map(str::to_owned)
                            .unwrap_or(fallback_lcp);
                        edit.decode.lens_profile = Some(LensProfileChoice {
                            id: p.display().to_string(),
                            name: nm,
                            make: None,
                        });
                        edit.decode.lens_correction = true;
                        changed = true;
                    }
                }
            });

            if edit.decode.lens_correction {
                ui.add_space(3.0);
                if studio_check_row(
                    ui,
                    palette,
                    "lcp_hide_dist",
                    &mut edit.decode.hide_distorted_areas,
                    false,
                    None,
                    &tr_clean(i18n, "Hide Distorted Areas"),
                    None,
                    0.0,
                    true,
                ) {
                    changed = true;
                }
                if studio_check_row(
                    ui,
                    palette,
                    "lcp_ca_en",
                    &mut edit.decode.chromatic_aberration_enabled,
                    false,
                    None,
                    &tr_clean(i18n, "Chromatic Aberration"),
                    None,
                    0.0,
                    true,
                ) {
                    changed = true;
                }
                changed |= studio_slider(
                    ui,
                    palette,
                    "lcp_dist",
                    &mut edit.decode.distortion_amount,
                    SliderSpec::new(&tr_clean(i18n, "Distortion {a lens}"), 0.0, 100.0, 100.0).suffix("%"),
                );
                if edit.decode.chromatic_aberration_enabled {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "lcp_ca_amt",
                        &mut edit.decode.ca_amount,
                        SliderSpec::new(&tr_clean(i18n, "Chromatic Aberration"), 0.0, 100.0, 100.0)
                            .suffix("%"),
                    );
                }
                changed |= studio_slider(
                    ui,
                    palette,
                    "lcp_vig",
                    &mut edit.decode.vignette_amount,
                    SliderSpec::new(&tr_clean(i18n, "Light Falloff"), 0.0, 100.0, 0.0).suffix("%"),
                );
            }

            ui.add_space(5.0);

            // 2. Post-Grade Layer 2 Vignette (`-100..+100`, Midpoint `0..100`)
            ui.strong(tr_clean(i18n, "Vignette"));
            changed |= studio_slider(
                ui,
                palette,
                "l2_vig_amt",
                &mut edit.adjustments.vignette_amount,
                SliderSpec::new(&tr_clean(i18n, "Amount {a lens}"), -100.0, 100.0, 0.0).show_plus(true),
            );
            changed |= studio_slider(
                ui,
                palette,
                "l2_vig_mid",
                &mut edit.adjustments.vignette_midpoint,
                SliderSpec::new(&tr_clean(i18n, "Midpoint"), 0.0, 100.0, 50.0),
            );

            ui.add_space(5.0);

            // 3. Pre-Film Optical Diffusion `Soft Filter` (`Off, Black Mist, White Mist, Glimmer, Bloom` × `1/8..2`)
            ui.strong(tr_clean(i18n, "Soft Filter"));
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                if studio_pill(
                    ui,
                    palette,
                    "sf_off",
                    &tr_clean(i18n, "Off"),
                    !edit.negative_lens.diffusion_active,
                    false,
                    true,
                )
                .clicked()
                {
                    edit.negative_lens.diffusion_active = false;
                    changed = true;
                }
                for (fam_id, lbl) in [
                    ("black_pro_mist", tr_clean(i18n, "Black Mist")),
                    ("pro_mist", tr_clean(i18n, "White Mist")),
                    ("glimmerglass", tr_clean(i18n, "Glimmer")),
                    ("cinebloom", tr_clean(i18n, "Bloom")),
                ] {
                    let picked = edit.negative_lens.diffusion_active
                        && edit.negative_lens.diffusion_family == fam_id;
                    if studio_pill(ui, palette, ("sf_fam", fam_id), &lbl, picked, false, true)
                        .clicked()
                    {
                        edit.negative_lens.diffusion_active = true;
                        edit.negative_lens.diffusion_family = fam_id.to_owned();
                        changed = true;
                    }
                }
            });
            if edit.negative_lens.diffusion_active {
                ui.add_space(3.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    ui.label(
                        egui::RichText::new(format!("{}:", tr_clean(i18n, "Grade")))
                            .size(11.0)
                            .color(to_color32(palette.dim)),
                    );
                    for (st, g_lbl) in [
                        (0.125f32, "1/8"),
                        (0.25, "1/4"),
                        (0.50, "1/2"),
                        (1.00, "1"),
                        (2.00, "2"),
                    ] {
                        let picked = (edit.negative_lens.diffusion_strength - st).abs() < 0.02;
                        if studio_pill(ui, palette, ("sf_grade", g_lbl), g_lbl, picked, false, true)
                            .clicked()
                        {
                            edit.negative_lens.diffusion_strength = st;
                            changed = true;
                        }
                    }
                });
                changed |= studio_slider(
                    ui,
                    palette,
                    "sf_warmth",
                    &mut edit.negative_lens.diffusion_halo_warmth,
                    SliderSpec::new(
                        &tr_quad(i18n, "Halo Warmth", "Halo Warmth", "光晕暖调", "光暈暖調", "ハロー暖かみ"),
                        -1.5,
                        1.5,
                        0.0,
                    )
                    .decimals(2)
                    .show_plus(true),
                );
                changed |= studio_slider(
                    ui,
                    palette,
                    "sf_scale",
                    &mut edit.negative_lens.diffusion_spatial_scale,
                    SliderSpec::new(&tr_clean(i18n, "Size"), 0.25, 4.0, 1.0)
                        .decimals(2)
                        .suffix("×"),
                );
            }

            ui.add_space(5.0);

            // 4. Pre-Film Lens `Character` (`Off, Swirl, Petzval, Vintage, Toy` × `0..100%` + `lens_blur_um`)
            ui.strong(tr_clean(i18n, "Character {a lens}"));
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                for (pid, lbl) in [
                    ("off", tr_clean(i18n, "Off")),
                    ("helios44", tr_clean(i18n, "Swirl {a lens}")),
                    ("petzval", tr_clean(i18n, "Petzval")),
                    ("vintage_soft", tr_clean(i18n, "Vintage {a lens}")),
                    ("plastic", tr_clean(i18n, "Toy {a lens}")),
                ] {
                    if studio_pill(
                        ui,
                        palette,
                        ("lens_char", pid),
                        &lbl,
                        state.lens_character_preset == pid,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        state.lens_character_preset = pid;
                        apply_lens_character_preset(
                            &mut edit.negative_lens,
                            pid,
                            state.lens_character_amount / 100.0,
                        );
                        changed = true;
                    }
                }
            });
            if state.lens_character_preset != "off"
                && studio_slider(
                    ui,
                    palette,
                    "lens_char_amt",
                    &mut state.lens_character_amount,
                    SliderSpec::new(&tr_clean(i18n, "Amount {a lens}"), 0.0, 100.0, 100.0).suffix("%"),
                )
            {
                apply_lens_character_preset(
                    &mut edit.negative_lens,
                    state.lens_character_preset,
                    state.lens_character_amount / 100.0,
                );
                changed = true;
            }
            changed |= studio_slider(
                ui,
                palette,
                "nl_lens_blur_um",
                &mut edit.negative_lens.lens_blur_um,
                SliderSpec::new(
                    &tr_quad(i18n, "Lens Softness", "Lens Blur", "镜头柔焦", "鏡頭柔焦", "レンズソフト"),
                    0.0,
                    200.0,
                    0.0,
                )
                .decimals(1)
                .suffix(" µm"),
            );
        }
    }

    changed
}

fn show_inline_repair_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    edit: &mut FrameEdit,
    state: &mut EditUiState,
) -> bool {
    let mut changed = false;
    fold_rule(ui, palette);
    {
        let w = ui.available_width().max(140.0);
        let (h_rect, h_resp) = ui.allocate_exact_size(Vec2::new(w, 31.0), Sense::click());
        if h_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            ui.painter().rect_filled(
                h_rect,
                CornerRadius::same(4),
                to_color32(palette.card).gamma_multiply(0.5),
            );
        }
        if h_resp.clicked() {
            state.repair_card_open = !state.repair_card_open;
        }
        paint_chevron(
            ui.painter(),
            Pos2::new(h_rect.left() + 8.0, h_rect.center().y),
            state.repair_card_open,
            to_color32(palette.dim),
        );
        let title = format!(
            "{} ({})",
            tr_clean(i18n, "Repair {the layer kind}"),
            edit.repairs.len()
        );
        ui.painter().text(
            Pos2::new(h_rect.left() + 22.0, h_rect.center().y),
            Align2::LEFT_CENTER,
            title,
            ui_font(
                12.0,
                if state.repair_card_open {
                    Weight::Semibold
                } else {
                    Weight::Medium
                },
            ),
            to_color32(if state.repair_card_open {
                palette.text
            } else {
                palette.secondary_text
            }),
        );
        if !edit.repairs.is_empty() {
            ui.painter().circle_filled(
                Pos2::new(h_rect.right() - 8.0, h_rect.center().y),
                3.0,
                to_color32(palette.accent),
            );
        }

        if state.repair_card_open {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                if studio_pill(
                    ui,
                    palette,
                    "ed_add_dust",
                    &format!("＋ {}", tr_clean(i18n, "Dust")),
                    false,
                    false,
                    true,
                )
                .clicked()
                {
                    edit.repairs.push(RepairItem {
                        id: Uuid::new_v4(),
                        enabled: true,
                        sensitivity: 50.0,
                        kind: RepairKind::Dust {
                            center: [0.48, 0.36],
                            radius: 0.006,
                            source_offset: [0.03, 0.0],
                        },
                    });
                    changed = true;
                }
                if studio_pill(
                    ui,
                    palette,
                    "ed_add_scratch",
                    &format!("＋ {}", tr_clean(i18n, "Scratches")),
                    false,
                    false,
                    true,
                )
                .clicked()
                {
                    edit.repairs.push(RepairItem {
                        id: Uuid::new_v4(),
                        enabled: true,
                        sensitivity: 50.0,
                        kind: RepairKind::Scratch {
                            points: vec![[0.42, 0.34], [0.46, 0.42]],
                            width: 0.002,
                            source_offset: [0.02, 0.0],
                        },
                    });
                    changed = true;
                }
            });

            let mut del_idx: Option<usize> = None;
            for (ri, item) in edit.repairs.iter_mut().enumerate() {
                ui.add_space(4.0);
                let kind_lbl = match item.kind {
                    RepairKind::Dust { .. } => format!("{} #{}", tr_clean(i18n, "Dust"), ri + 1),
                    RepairKind::Scratch { .. } => format!("{} #{}", tr_clean(i18n, "Scratches"), ri + 1),
                };
                ui.horizontal(|ui| {
                    if studio_check_row(
                        ui,
                        palette,
                        ("ed_rep_en", ri),
                        &mut item.enabled,
                        false,
                        None,
                        &kind_lbl,
                        None,
                        0.0,
                        true,
                    ) {
                        changed = true;
                    }
                });
                changed |= studio_slider(
                    ui,
                    palette,
                    &format!("ed_rep_sens_{ri}"),
                    &mut item.sensitivity,
                    SliderSpec::new(&tr_clean(i18n, "Sensitivity"), 0.0, 100.0, 50.0),
                );
                match &mut item.kind {
                    RepairKind::Dust { radius, .. } => {
                        changed |= studio_slider(
                            ui,
                            palette,
                            &format!("ed_rep_rad_{ri}"),
                            radius,
                            SliderSpec::new(&tr_clean(i18n, "Size {a brush's}"), 0.001, 0.05, 0.006)
                                .decimals(3),
                        );
                    }
                    RepairKind::Scratch { width, .. } => {
                        changed |= studio_slider(
                            ui,
                            palette,
                            &format!("ed_rep_wid_{ri}"),
                            width,
                            SliderSpec::new(&tr_clean(i18n, "Size {a brush's}"), 0.0005, 0.02, 0.002)
                                .decimals(4),
                        );
                    }
                }
                if studio_mini_button(ui, palette, &tr_clean(i18n, "Delete Repair"), true).clicked() {
                    del_idx = Some(ri);
                }
            }
            if let Some(d) = del_idx {
                edit.repairs.remove(d);
                changed = true;
            }
            ui.add_space(6.0);
        }
    }
    changed
}

fn show_inline_watermarks_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    edit: &mut FrameEdit,
    state: &mut EditUiState,
) -> bool {
    let mut changed = false;
    fold_rule(ui, palette);
    {
        let w = ui.available_width().max(140.0);
        let (h_rect, h_resp) = ui.allocate_exact_size(Vec2::new(w, 31.0), Sense::click());
        if h_resp.hovered() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
            ui.painter().rect_filled(
                h_rect,
                CornerRadius::same(4),
                to_color32(palette.card).gamma_multiply(0.5),
            );
        }
        if h_resp.clicked() {
            state.watermark_card_open = !state.watermark_card_open;
        }
        paint_chevron(
            ui.painter(),
            Pos2::new(h_rect.left() + 8.0, h_rect.center().y),
            state.watermark_card_open,
            to_color32(palette.dim),
        );
        let title = format!("{} ({}/4)", tr_clean(i18n, "Watermarks"), edit.watermarks.len());
        ui.painter().text(
            Pos2::new(h_rect.left() + 22.0, h_rect.center().y),
            Align2::LEFT_CENTER,
            title,
            ui_font(
                12.0,
                if state.watermark_card_open {
                    Weight::Semibold
                } else {
                    Weight::Medium
                },
            ),
            to_color32(if state.watermark_card_open {
                palette.text
            } else {
                palette.secondary_text
            }),
        );
        if !edit.watermarks.is_empty() {
            ui.painter().circle_filled(
                Pos2::new(h_rect.right() - 8.0, h_rect.center().y),
                3.0,
                to_color32(palette.accent),
            );
        }

        if state.watermark_card_open {
            ui.add_space(4.0);
            let can_add = edit.watermarks.len() < 4;
            if studio_pill(
                ui,
                palette,
                "ed_add_wm_btn",
                &format!("＋ {}", tr_clean(i18n, "Add Watermark")),
                false,
                false,
                can_add,
            )
            .clicked()
            {
                edit.watermarks.push(WatermarkPlacement {
                    id: Uuid::new_v4(),
                    enabled: true,
                    stage: WatermarkStage::Full,
                    anchor: WatermarkAnchor::BottomRight,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    scale: 0.14,
                    opacity: 0.85,
                    fill: WatermarkFill::Text {
                        content: spk_contracts::identity::WATERMARK.to_owned(),
                        font_family: "Segoe UI".to_owned(),
                        bold: true,
                        colour_rgba: [255, 255, 255, 255],
                    },
                });
                changed = true;
            }
            if !can_add {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "A photo holds at most 4 watermarks."))
                        .size(10.5)
                        .color(to_color32(palette.dim)),
                );
            }

            let mut del_wm: Option<usize> = None;
            for (wi, wm) in edit.watermarks.iter_mut().enumerate() {
                ui.add_space(6.0);
                let wm_lbl = i18n.tr_fmt("Watermark %@", &[&(wi + 1).to_string()]);
                if studio_check_row(
                    ui,
                    palette,
                    ("ed_wm_en", wi),
                    &mut wm.enabled,
                    false,
                    None,
                    &wm_lbl,
                    None,
                    0.0,
                    true,
                ) {
                    changed = true;
                }

                // Pre-Film `Base` vs Post-Film `Full image` stage pills
                let s_base = tr_quad(i18n, "Base", "Base", "底片前", "底片前", "ベース");
                let s_full = tr_clean(i18n, "Full image");
                segmented_pills(
                    ui,
                    palette,
                    &format!("ed_wm_stage_{wi}"),
                    &mut wm.stage,
                    &[
                        (WatermarkStage::Base, &s_base),
                        (WatermarkStage::Full, &s_full),
                    ],
                    None,
                    23.0,
                );

                ui.add_space(4.0);
                let (ac, ar) = anchor_to_col_row(wm.anchor);
                ui.horizontal(|ui| {
                    if let Some((nc, nr)) =
                        studio_anchor_grid_3x3(ui, palette, ("ed_wm_anc", wi), ac, ar)
                    {
                        wm.anchor = col_row_to_anchor(nc, nr);
                        changed = true;
                    }
                    ui.add_space(6.0);
                    ui.vertical(|ui| {
                        if let WatermarkFill::Text {
                            content,
                            bold,
                            colour_rgba,
                            ..
                        } = &mut wm.fill
                        {
                            if studio_text_edit(
                                ui,
                                palette,
                                content,
                                spk_contracts::identity::WATERMARK,
                                ui.available_width().max(80.0),
                                false,
                            )
                            .changed()
                            {
                                changed = true;
                            }
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                if studio_pill(ui, palette, ("wm_bold", wi), "B", *bold, false, true)
                                    .clicked()
                                {
                                    *bold = !*bold;
                                    changed = true;
                                }
                                for (cname, rgba) in [
                                    (tr_clean(i18n, "White"), [255u8, 255, 255, 255]),
                                    (tr_clean(i18n, "Black"), [20, 20, 22, 255]),
                                ] {
                                    if studio_pill(
                                        ui,
                                        palette,
                                        ("wm_col", wi, cname.as_str()),
                                        &cname,
                                        *colour_rgba == rgba,
                                        false,
                                        true,
                                    )
                                    .clicked()
                                    {
                                        *colour_rgba = rgba;
                                        changed = true;
                                    }
                                }
                            });
                        }
                    });
                });

                let mut scale_pct = (wm.scale * 100.0).clamp(2.0, 50.0);
                if studio_slider(
                    ui,
                    palette,
                    &format!("ed_wm_sz_{wi}"),
                    &mut scale_pct,
                    SliderSpec::new(&tr_clean(i18n, "Size"), 2.0, 50.0, 14.0).suffix("%"),
                ) {
                    wm.scale = scale_pct / 100.0;
                    changed = true;
                }
                let mut op_pct = (wm.opacity * 100.0).clamp(0.0, 100.0);
                if studio_slider(
                    ui,
                    palette,
                    &format!("ed_wm_op_{wi}"),
                    &mut op_pct,
                    SliderSpec::new(&tr_clean(i18n, "Opacity"), 0.0, 100.0, 85.0).suffix("%"),
                ) {
                    wm.opacity = op_pct / 100.0;
                    changed = true;
                }
                if studio_mini_button(ui, palette, &tr_clean(i18n, "Delete Watermark"), true).clicked() {
                    del_wm = Some(wi);
                }
            }
            if let Some(d) = del_wm {
                edit.watermarks.remove(d);
                changed = true;
            }
            ui.add_space(6.0);
        }
    }
    changed
}

fn localize_builtin_edit_preset_name(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "Crisp Editorial" => tr_quad(
            i18n,
            "Crisp Editorial",
            "Crisp Editorial",
            "通透纪实",
            "通透紀實",
            "クリスプ・エディトリアル",
        ),
        "Soft Matte Portrait" => tr_quad(
            i18n,
            "Soft Matte Portrait",
            "Soft Matte Portrait",
            "柔和哑光人像",
            "柔和霧面人像",
            "ソフトマット・ポートレート",
        ),
        "Cineon Warm Print 17³" => tr_quad(
            i18n,
            "Cineon Warm Print 17³",
            "Cineon Warm Print 17³",
            "Cineon 暖调印相 17³",
            "Cineon 暖調印相 17³",
            "Cineon ウォームプリント 17³",
        ),
        other => other.to_owned(),
    }
}

fn anchor_to_col_row(a: WatermarkAnchor) -> (u8, u8) {
    match a {
        WatermarkAnchor::TopLeft => (0, 0),
        WatermarkAnchor::TopCenter => (1, 0),
        WatermarkAnchor::TopRight => (2, 0),
        WatermarkAnchor::MiddleLeft => (0, 1),
        WatermarkAnchor::Center => (1, 1),
        WatermarkAnchor::MiddleRight => (2, 1),
        WatermarkAnchor::BottomLeft => (0, 2),
        WatermarkAnchor::BottomCenter => (1, 2),
        WatermarkAnchor::BottomRight => (2, 2),
    }
}

fn col_row_to_anchor(c: u8, r: u8) -> WatermarkAnchor {
    match (c.min(2), r.min(2)) {
        (0, 0) => WatermarkAnchor::TopLeft,
        (1, 0) => WatermarkAnchor::TopCenter,
        (2, 0) => WatermarkAnchor::TopRight,
        (0, 1) => WatermarkAnchor::MiddleLeft,
        (1, 1) => WatermarkAnchor::Center,
        (2, 1) => WatermarkAnchor::MiddleRight,
        (0, 2) => WatermarkAnchor::BottomLeft,
        (1, 2) => WatermarkAnchor::BottomCenter,
        _ => WatermarkAnchor::BottomRight,
    }
}

fn apply_lens_character_preset(
    nl: &mut spk_contracts::model::NegativeLensSettings,
    preset: &str,
    scale: f32,
) {
    let s = scale.clamp(0.0, 1.0);
    let kept_blur = nl.lens_blur_um;
    *nl = spk_contracts::model::NegativeLensSettings {
        diffusion_active: nl.diffusion_active,
        diffusion_family: nl.diffusion_family.clone(),
        diffusion_strength: nl.diffusion_strength,
        diffusion_spatial_scale: nl.diffusion_spatial_scale,
        diffusion_halo_warmth: nl.diffusion_halo_warmth,
        lens_blur_um: kept_blur,
        ..Default::default()
    };
    match preset {
        "helios44" => {
            nl.aberrations_active = s > 0.0;
            nl.field_curvature_um = 45.0 * s;
            nl.astigmatism_um = 70.0 * s;
            nl.coma_um = 25.0 * s;
            nl.spherical_amount = 0.08 * s;
        }
        "petzval" => {
            nl.aberrations_active = s > 0.0;
            nl.field_curvature_um = 70.0 * s;
            nl.astigmatism_um = 100.0 * s;
            nl.field_exponent = 3.0;
            nl.sharp_radius = 0.3;
        }
        "vintage_soft" => {
            nl.aberrations_active = s > 0.0;
            nl.field_curvature_um = 25.0 * s;
            nl.coma_um = 60.0 * s;
            nl.spherical_amount = 0.20 * s;
            nl.spherical_um = 80.0;
        }
        "plastic" => {
            nl.aberrations_active = s > 0.0;
            nl.field_curvature_um = 35.0 * s;
            nl.spherical_amount = 0.25 * s;
            nl.spherical_um = 120.0;
            nl.lateral_ca_r = 1.5 * s;
            nl.lateral_ca_b = -1.5 * s;
            nl.loca_um = 10.0 * s;
        }
        _ => {
            nl.aberrations_active = false;
        }
    }
}
