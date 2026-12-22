//! Pinned `LayersPanel` + dedicated `MaskPage`, `RepairPage`, and `WatermarkPage` inspectors
//! (`LayersPanel.swift`, `MaskPage.swift`, `RepairPage.swift`, `WatermarkPage.swift`):
//! - 100% custom vector-painted icons & studio capsules (zero rough native `egui::Button` / `menu_button`).
//! - Base `Film` row (`#FFFFFF` `palette.selection` capsule)
//! - Composite rows: `Half-Frame Pair` (`Left Frame` / `Right Frame` + Partner picker + Divider + Swap)
//!   & `Double Exposure` (`Top` / `Bottom` with Solo Eye, Partner picker, Orientation & `Balance 0..100%`)
//! - AI Mask row (`Subject · Background · People` invoking `MaskDetector` on the REAL active frame's
//!   `SourceRendition` + `Person 1..N`)
//! - Drawn Mask Tool row (`Brush B · Linear · Radial | Eraser E` + `Size / Hardness / Flow` studio popover)
//! - Inline Layer `Opacity 0..100%` slider + quick Mask operations (`Rubylith M`, `Invert`, `Duplicate`,
//!   `Clear`) + right-click context menu on every layer row
//! - `RepairPage` wired to real `spk_grading::RepairDetect::find_dust_and_scratches`
//! - `WatermarkPage` with full `3×3` 9-anchor studio matrix + `Text` / `Picture` fill selector.

use std::sync::Arc;
use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Popup, PopupCloseBehavior, Pos2,
    Rect, Sense, Shape, Stroke, Ui, Vec2,
};
use uuid::Uuid;

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    FoundMaskKind, FrameEdit, LinearGradientMask, MaskCombineOp, MaskGeometry, MaskLayer,
    MaskMadeOn, MaskPart, MaskStage, RadialGradientMask, RepairItem, RepairKind, WatermarkAnchor,
    WatermarkFill, WatermarkPlacement, WatermarkStage,
};
use spk_contracts::theme::StudioPalette;
use spk_contracts::traits::{MaskDetector, SourceRendition};
use spk_grading::RepairDetect;

use crate::gpu_pipeline::build_crop_quad;
use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::widgets::controls::{
    choice_chips, studio_dropdown_pill, studio_icon_button, studio_menu_item, studio_pill_button,
    studio_slider, studio_text_edit_singleline, studio_toggle, SliderSpec,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SelectedLayerRow {
    #[default]
    Film,
    PairLeft,
    PairRight,
    DoubleTop,
    DoubleBottom,
    Mask(usize),
    Repair(usize),
    Watermark(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveCanvasTool {
    #[default]
    None,
    Brush,
    Eraser,
    LinearGradient,
    RadialGradient,
    RepairDust,
    RepairScratch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayerIconKind {
    Film,
    HalfLeft,
    HalfRight,
    DoubleTop,
    DoubleBottom,
    Mask,
    Dust,
    Scratch,
    Watermark,
}

#[derive(Clone, Debug)]
pub struct MaskToolSettings {
    pub brush_radius: f32,
    pub brush_hardness: f32,
    pub brush_flow: f32,
    pub repair_dust_radius: f32,
    pub repair_scratch_width: f32,
    pub repair_sensitivity: f32,
    pub repair_show_outlines: bool,
    pub double_solo: Option<u8>, // Some(0) = Top alone, Some(1) = Bottom alone
    /// Real active photograph sRGB RGBA8 rendition populated by `SpektraLabShell` for AI `MaskDetector`.
    pub active_source_srgb8: Option<(u32, u32, Arc<Vec<u8>>)>,
    /// Real active pre-film linear RGB scene populated by `SpektraLabShell` for `RepairDetect`.
    pub active_linear_rgb: Option<(u32, u32, Arc<Vec<[f32; 3]>>)>,
    /// Candidate partner filenames in library for `HalfFramePair` / `DoubleExposure`.
    pub available_partner_files: Vec<String>,
    /// Available watermark image assets from `Settings › Watermarks`.
    pub watermark_shelf: Vec<String>,
    /// Live Rubylith toggle mirror + request flag synced with `SpektraLabShell`.
    pub rubylith_active: bool,
    pub toggle_rubylith_requested: bool,
}

impl Default for MaskToolSettings {
    fn default() -> Self {
        Self {
            brush_radius: 0.035,
            brush_hardness: 50.0,
            brush_flow: 100.0,
            repair_dust_radius: 0.004,
            repair_scratch_width: 0.0015,
            repair_sensitivity: 50.0,
            repair_show_outlines: true,
            double_solo: None,
            active_source_srgb8: None,
            active_linear_rgb: None,
            available_partner_files: Vec::new(),
            watermark_shelf: vec![
                "Studio Signature White.png".to_owned(),
                "Darkroom Stamp 2026.png".to_owned(),
            ],
            rubylith_active: false,
            toggle_rubylith_requested: false,
        }
    }
}

fn build_real_source_rendition(tool_cfg: &MaskToolSettings, edit: &FrameEdit) -> SourceRendition {
    let geom_word = format!(
        "lc={}:{}",
        edit.decode.lens_correction,
        edit.decode
            .lens_profile
            .as_ref()
            .map(|l| l.id.as_str())
            .unwrap_or("")
    );
    if let Some((w, h, rgba)) = &tool_cfg.active_source_srgb8 {
        if *w > 0 && *h > 0 && rgba.len() >= (*w * *h * 4) as usize {
            return SourceRendition {
                frame_id: Uuid::new_v4(),
                width: *w,
                height: *h,
                srgb8_rgba: (**rgba).clone(),
                geometry_word: geom_word,
            };
        }
    }
    if let Some((w, h, lin)) = &tool_cfg.active_linear_rgb {
        let sw = (*w).clamp(1, 256);
        let sh = (*h).clamp(1, 256);
        let mut srgb = vec![0u8; (sw * sh * 4) as usize];
        for y in 0..sh {
            let sy = ((y as u64 * (*h as u64)) / (sh as u64)) as usize;
            for x in 0..sw {
                let sx = ((x as u64 * (*w as u64)) / (sw as u64)) as usize;
                let px = lin
                    .get(sy * (*w as usize) + sx)
                    .copied()
                    .unwrap_or([0.5, 0.5, 0.5]);
                let o = ((y * sw + x) * 4) as usize;
                srgb[o] = (px[0].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                srgb[o + 1] = (px[1].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                srgb[o + 2] = (px[2].clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                srgb[o + 3] = 255;
            }
        }
        return SourceRendition {
            frame_id: Uuid::new_v4(),
            width: sw,
            height: sh,
            srgb8_rgba: srgb,
            geometry_word: geom_word,
        };
    }
    SourceRendition {
        frame_id: Uuid::new_v4(),
        width: 96,
        height: 64,
        srgb8_rgba: vec![160u8; 96 * 64 * 4],
        geometry_word: geom_word,
    }
}

pub fn show_layers_panel(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    open: &mut bool,
    in_edit_mode: bool,
    edit: &mut FrameEdit,
    selected: &mut SelectedLayerRow,
    active_tool: &mut ActiveCanvasTool,
    tool_cfg: &mut MaskToolSettings,
    detector: &dyn MaskDetector,
) -> bool {
    let mut changed = false;
    let full_w = ui.available_width().max(180.0);

    egui::Frame::new()
        .fill(to_color32(palette.plot))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::symmetric(10, 7))
        .show(ui, |ui| {
            ui.set_min_width(full_w - 20.0);

            // 1. Header (`v Layers` + crisp vector `+`, `Repair`, `Watermark`, `−` buttons)
            ui.horizontal(|ui| {
                let title_txt = i18n.tr("Layers");
                let tg = ui.painter().layout_no_wrap(
                    title_txt.clone(),
                    ui_font(12.5, Weight::Semibold),
                    to_color32(palette.text),
                );
                let (h_rect, h_resp) =
                    ui.allocate_exact_size(Vec2::new(tg.size().x + 22.0, 22.0), Sense::click());
                if h_resp.hovered() {
                    ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                }
                draw_small_chevron(
                    ui.painter(),
                    Pos2::new(h_rect.left() + 6.0, h_rect.center().y),
                    *open,
                    to_color32(palette.dim),
                );
                ui.painter().galley(
                    Pos2::new(h_rect.left() + 18.0, h_rect.center().y - tg.size().y * 0.5),
                    tg,
                    to_color32(palette.text),
                );
                if h_resp.clicked() {
                    *open = !*open;
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;

                    // Delete selected non-Film layer (`−`)
                    let can_del = matches!(
                        *selected,
                        SelectedLayerRow::Mask(_)
                            | SelectedLayerRow::Repair(_)
                            | SelectedLayerRow::Watermark(_)
                    );
                    if studio_icon_button(
                        ui,
                        palette,
                        "lyr_btn_del",
                        &i18n.tr("Delete Layer"),
                        false,
                        can_del,
                        Vec2::splat(22.0),
                        11,
                        |p, r, c| {
                            p.line_segment(
                                [
                                    Pos2::new(r.center().x - 4.0, r.center().y),
                                    Pos2::new(r.center().x + 4.0, r.center().y),
                                ],
                                Stroke::new(1.5, c),
                            );
                        },
                    )
                    .clicked()
                    {
                        delete_selected_layer(edit, selected);
                        changed = true;
                    }

                    // New Watermark (`W` stamp icon)
                    let can_wm = edit.watermarks.len() < 4;
                    if studio_icon_button(
                        ui,
                        palette,
                        "lyr_btn_wm",
                        &i18n.tr("Add Watermark"),
                        false,
                        can_wm,
                        Vec2::splat(22.0),
                        11,
                        |p, r, c| draw_layer_type_icon(p, r.center(), c, LayerIconKind::Watermark),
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
                        *selected = SelectedLayerRow::Watermark(edit.watermarks.len() - 1);
                        *open = true;
                        changed = true;
                    }

                    // New Pre-Film Poisson Repair (healing sparkle/cross icon)
                    if studio_icon_button(
                        ui,
                        palette,
                        "lyr_btn_rep",
                        &i18n.tr("New Repair Layer"),
                        false,
                        true,
                        Vec2::splat(22.0),
                        11,
                        |p, r, c| draw_layer_type_icon(p, r.center(), c, LayerIconKind::Dust),
                    )
                    .clicked()
                    {
                        edit.repairs.push(RepairItem {
                            id: Uuid::new_v4(),
                            enabled: true,
                            sensitivity: tool_cfg.repair_sensitivity,
                            kind: RepairKind::Dust {
                                center: [0.45, 0.35],
                                radius: tool_cfg.repair_dust_radius,
                                source_offset: [0.03, 0.0],
                            },
                        });
                        *selected = SelectedLayerRow::Repair(edit.repairs.len() - 1);
                        *active_tool = ActiveCanvasTool::RepairDust;
                        *open = true;
                        changed = true;
                    }

                    // New Mask Layer (`+` — Scene on Develop, Finished on Edit, capped <= 8 per stage)
                    let target_stage = if in_edit_mode {
                        MaskStage::Finished
                    } else {
                        MaskStage::Scene
                    };
                    let stage_count = edit.masks.iter().filter(|m| m.stage == target_stage).count();
                    if studio_icon_button(
                        ui,
                        palette,
                        "lyr_btn_add_mask",
                        &i18n.tr("New Mask Layer"),
                        false,
                        stage_count < MaskLayer::MAX_ACTIVE_PER_STAGE,
                        Vec2::splat(22.0),
                        11,
                        |p, r, c| {
                            let cx = r.center().x;
                            let cy = r.center().y;
                            let s = Stroke::new(1.5, c);
                            p.line_segment([Pos2::new(cx - 4.0, cy), Pos2::new(cx + 4.0, cy)], s);
                            p.line_segment([Pos2::new(cx, cy - 4.0), Pos2::new(cx, cy + 4.0)], s);
                        },
                    )
                    .clicked()
                    {
                        let lens_w = edit
                            .decode
                            .lens_profile
                            .as_ref()
                            .map(|l| l.id.as_str())
                            .unwrap_or("");
                        let idx = edit.masks.len() + 1;
                        edit.masks.push(MaskLayer {
                            id: Uuid::new_v4(),
                            name: format!(
                                "{} {idx}",
                                if target_stage == MaskStage::Scene {
                                    i18n.tr("Scene")
                                } else {
                                    i18n.tr("Finished")
                                }
                            ),
                            stage: target_stage,
                            enabled: true,
                            inverted: false,
                            opacity: 1.0,
                            feather: 0.0,
                            made_on: MaskMadeOn::new(edit.decode.lens_correction, lens_w),
                            parts: Vec::new(),
                            scene_exposure_ev: 0.0,
                            scene_temperature: 0.0,
                            scene_tint: 0.0,
                            finished_adjustments: Default::default(),
                        });
                        *selected = SelectedLayerRow::Mask(edit.masks.len() - 1);
                        *open = true;
                        changed = true;
                    }
                });
            });

            if !*open {
                return;
            }
            ui.add_space(5.0);

            let is_pair = edit.half_frame.as_ref().is_some_and(|p| p.active);
            let is_double = edit.double_exposure.as_ref().is_some_and(|d| d.active);

            // 2. Single-Photograph AI Selection Row (`Subject · Background · People`) & Tool Row
            if !is_pair && !is_double {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 5.0;
                    let col_w = ((ui.available_width() - 10.0) / 3.0).max(52.0);
                    for (kind_idx, lbl) in [
                        (0usize, i18n.tr("Subject")),
                        (1usize, i18n.tr("Background")),
                    ] {
                        let (r_chip, resp) =
                            ui.allocate_exact_size(Vec2::new(col_w, 24.0), Sense::click());
                        if resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        let bg = if resp.hovered() {
                            to_color32(palette.card_hover())
                        } else {
                            to_color32(palette.card)
                        };
                        ui.painter().rect_filled(r_chip, CornerRadius::same(6), bg);
                        ui.painter().rect_stroke(
                            r_chip,
                            CornerRadius::same(6),
                            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.40)),
                            egui::StrokeKind::Inside,
                        );
                        ui.painter().text(
                            r_chip.center(),
                            Align2::CENTER_CENTER,
                            &lbl,
                            FontId::new(11.5, FontFamily::Proportional),
                            to_color32(palette.text),
                        );
                        if resp.clicked() {
                            let src = build_real_source_rendition(tool_cfg, edit);
                            if let Ok(found) = detector.find_subject(&src) {
                                let target_stage = if in_edit_mode {
                                    MaskStage::Finished
                                } else {
                                    MaskStage::Scene
                                };
                                let lens_w = edit
                                    .decode
                                    .lens_profile
                                    .as_ref()
                                    .map(|l| l.id.as_str())
                                    .unwrap_or("");
                                edit.masks.push(MaskLayer {
                                    id: Uuid::new_v4(),
                                    name: lbl.clone(),
                                    stage: target_stage,
                                    enabled: true,
                                    inverted: kind_idx == 1,
                                    opacity: 1.0,
                                    feather: 0.004,
                                    made_on: MaskMadeOn::new(edit.decode.lens_correction, lens_w),
                                    parts: vec![MaskPart {
                                        id: Uuid::new_v4(),
                                        op: MaskCombineOp::Add,
                                        inverted: false,
                                        enabled: true,
                                        geometry: MaskGeometry::Found {
                                            kind: FoundMaskKind::Subject,
                                            detector_revision: found.detector_revision,
                                        },
                                    }],
                                    scene_exposure_ev: 0.0,
                                    scene_temperature: 0.0,
                                    scene_tint: 0.0,
                                    finished_adjustments: Default::default(),
                                });
                                *selected = SelectedLayerRow::Mask(edit.masks.len() - 1);
                                changed = true;
                            }
                        }
                    }

                    // Uniform `People` studio chip (`24 px`, `CornerRadius::same(6)`) + studio popup menu!
                    let people_lbl = i18n.tr("People");
                    let (p_chip, p_resp) =
                        ui.allocate_exact_size(Vec2::new(col_w, 24.0), Sense::click());
                    if p_resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    let p_bg = if p_resp.hovered() {
                        to_color32(palette.card_hover())
                    } else {
                        to_color32(palette.card)
                    };
                    ui.painter().rect_filled(p_chip, CornerRadius::same(6), p_bg);
                    ui.painter().rect_stroke(
                        p_chip,
                        CornerRadius::same(6),
                        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.40)),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        Pos2::new(p_chip.center().x - 4.0, p_chip.center().y),
                        Align2::CENTER_CENTER,
                        &people_lbl,
                        FontId::new(11.5, FontFamily::Proportional),
                        to_color32(palette.text),
                    );
                    // Micro chevron on People chip
                    let cx = p_chip.right() - 8.5;
                    let cy = p_chip.center().y + 0.5;
                    let cs = Stroke::new(1.2, to_color32(palette.secondary_text));
                    ui.painter()
                        .line_segment([Pos2::new(cx - 2.4, cy - 1.2), Pos2::new(cx, cy + 1.4)], cs);
                    ui.painter()
                        .line_segment([Pos2::new(cx, cy + 1.4), Pos2::new(cx + 2.4, cy - 1.2)], cs);

                    Popup::menu(&p_resp)
                        .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                        .show(|ui| {
                            ui.set_min_width(156.0);
                            let src = build_real_source_rendition(tool_cfg, edit);
                            if studio_menu_item(
                                ui,
                                palette,
                                &i18n.tr("All People"),
                                None,
                                false,
                                true,
                            ) {
                                if let Ok(new_idx) = add_ai_people_mask_localized(
                                    edit,
                                    in_edit_mode,
                                    detector,
                                    &src,
                                    None,
                                    i18n,
                                ) {
                                    *selected = SelectedLayerRow::Mask(new_idx);
                                    changed = true;
                                }
                                ui.close();
                            }
                            if let Ok(instances) = detector.find_person_instances(&src) {
                                if !instances.is_empty() {
                                    ui.separator();
                                    for (p_idx, _) in instances.iter().enumerate() {
                                        let lbl = format!("{} {}", i18n.tr("Person"), p_idx + 1);
                                        if studio_menu_item(ui, palette, &lbl, None, false, true) {
                                            if let Ok(new_idx) = add_ai_people_mask_localized(
                                                edit,
                                                in_edit_mode,
                                                detector,
                                                &src,
                                                Some(p_idx),
                                                i18n,
                                            ) {
                                                *selected = SelectedLayerRow::Mask(new_idx);
                                                changed = true;
                                            }
                                            ui.close();
                                        }
                                    }
                                }
                            }
                        });
                });

                ui.add_space(4.0);

                // Drawn Mask Tool Row: pure vector icons (`Brush B`, `Linear`, `Radial`, `Eraser E`) + Rubylith `M` toggle + Brush pill
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let tools = [
                        (ActiveCanvasTool::Brush, format!("{} (B)", i18n.tr("Brush"))),
                        (ActiveCanvasTool::LinearGradient, i18n.tr("Linear Gradient")),
                        (ActiveCanvasTool::RadialGradient, i18n.tr("Radial Gradient")),
                        (ActiveCanvasTool::Eraser, format!("{} (E)", i18n.tr("Eraser"))),
                    ];
                    for (tool, tip) in tools {
                        let active = *active_tool == tool;
                        if studio_icon_button(
                            ui,
                            palette,
                            &format!("lyr_tool_{tool:?}"),
                            &tip,
                            active,
                            true,
                            Vec2::new(26.0, 23.0),
                            5,
                            |p, r, c| draw_drawn_tool_icon(p, r.center(), c, tool),
                        )
                        .clicked()
                        {
                            if active {
                                *active_tool = ActiveCanvasTool::None;
                            } else {
                                *active_tool = tool;
                                ensure_mask_for_drawn_tool(edit, selected, in_edit_mode, tool, i18n);
                                changed = true;
                            }
                        }
                    }

                    // Rubylith Mask Overlay quick toggle (`M`)
                    let rub_resp = studio_icon_button(
                        ui,
                        palette,
                        "lyr_rubylith_toggle",
                        &i18n.tr("Rubylith Overlay"),
                        tool_cfg.rubylith_active,
                        true,
                        Vec2::new(26.0, 23.0),
                        5,
                        |p, r, c| {
                            let dot_c = if tool_cfg.rubylith_active {
                                Color32::from_rgb(0xE1, 0x24, 0x2A)
                            } else {
                                c
                            };
                            p.circle_stroke(r.center(), 5.0, Stroke::new(1.3, dot_c));
                            p.circle_filled(r.center(), 2.6, dot_c);
                        },
                    );
                    if rub_resp.clicked() {
                        tool_cfg.toggle_rubylith_requested = true;
                    }

                    // Dynamic Brush Size / Hardness / Flow studio dropdown pill
                    if matches!(*active_tool, ActiveCanvasTool::Brush | ActiveCanvasTool::Eraser) {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let b_lbl = format!(
                                "{:.1}% · H{:.0}",
                                tool_cfg.brush_radius * 100.0,
                                tool_cfg.brush_hardness
                            );
                            let b_resp =
                                studio_dropdown_pill(ui, palette, "brush_cfg_pill", &b_lbl, 23.0);
                            Popup::menu(&b_resp)
                                .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                                .show(|ui| {
                                    ui.set_min_width(228.0);
                                    let mut sz_pct = tool_cfg.brush_radius * 100.0;
                                    if studio_slider(
                                        ui,
                                        palette,
                                        "brush_sz",
                                        &mut sz_pct,
                                        SliderSpec::new(&i18n.tr("Size"), 0.2, 25.0, 3.5)
                                            .decimals(1)
                                            .suffix("%"),
                                    ) {
                                        tool_cfg.brush_radius = sz_pct / 100.0;
                                    }
                                    studio_slider(
                                        ui,
                                        palette,
                                        "brush_hd",
                                        &mut tool_cfg.brush_hardness,
                                        SliderSpec::new(&i18n.tr("Hardness"), 0.0, 100.0, 50.0)
                                            .suffix("%"),
                                    );
                                    studio_slider(
                                        ui,
                                        palette,
                                        "brush_fl",
                                        &mut tool_cfg.brush_flow,
                                        SliderSpec::new(&i18n.tr("Flow"), 1.0, 100.0, 100.0)
                                            .suffix("%"),
                                    );
                                });
                        });
                    }
                });

                ui.add_space(4.0);
            }

            // 3. Base `Film` Row (`#FFFFFF` `palette.selection` capsule!)
            draw_layer_row_capsule(
                ui,
                palette,
                "lyr_row_film",
                LayerIconKind::Film,
                &i18n.tr("Film"),
                None,
                *selected == SelectedLayerRow::Film,
                None,
                false,
                |_| {
                    *selected = SelectedLayerRow::Film;
                },
                |_| {},
            );

            // 4. Composite Half-Frame Pair or Double Exposure rows + Partner Selector!
            if let Some(pair) = edit.half_frame.as_mut().filter(|p| p.active) {
                ui.add_space(3.0);
                draw_layer_row_capsule(
                    ui,
                    palette,
                    "lyr_row_pair_l",
                    LayerIconKind::HalfLeft,
                    &i18n.tr("Left Frame"),
                    Some("135 ½"),
                    *selected == SelectedLayerRow::PairLeft,
                    None,
                    false,
                    |_| *selected = SelectedLayerRow::PairLeft,
                    |_| {},
                );
                let partner_lbl = pair
                    .partner_image_id
                    .clone()
                    .unwrap_or_else(|| i18n.tr("Partner"));
                draw_layer_row_capsule(
                    ui,
                    palette,
                    "lyr_row_pair_r",
                    LayerIconKind::HalfRight,
                    &i18n.tr("Right Frame"),
                    Some(&partner_lbl),
                    *selected == SelectedLayerRow::PairRight,
                    None,
                    false,
                    |_| *selected = SelectedLayerRow::PairRight,
                    |_| {},
                );
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    if studio_pill_button(
                        ui,
                        palette,
                        "pair_swap_btn",
                        &i18n.tr("Swap Frames"),
                        pair.swap_sides,
                        false,
                        true,
                        22.0,
                    )
                    .clicked()
                    {
                        pair.swap_sides = !pair.swap_sides;
                        changed = true;
                    }
                    if !tool_cfg.available_partner_files.is_empty() {
                        let p_resp = studio_dropdown_pill(
                            ui,
                            palette,
                            "pair_partner_pick",
                            &partner_lbl,
                            22.0,
                        );
                        Popup::menu(&p_resp).show(|ui| {
                            ui.set_min_width(168.0);
                            for fname in &tool_cfg.available_partner_files {
                                let cur = pair.partner_image_id.as_deref() == Some(fname.as_str());
                                if studio_menu_item(ui, palette, fname, None, cur, true) {
                                    pair.partner_image_id = Some(fname.clone());
                                    changed = true;
                                    ui.close();
                                }
                            }
                        });
                    }
                });
                let divider_lbl = crate::views::tr_quad(
                    i18n,
                    "Divider",
                    "Divider",
                    "中缝宽度",
                    "中縫寬度",
                    "仕切り幅",
                );
                changed |= studio_slider(
                    ui,
                    palette,
                    "pair_divider_mm",
                    &mut pair.divider_mm,
                    SliderSpec::new(&divider_lbl, 0.5, 6.0, 2.0)
                        .decimals(1)
                        .suffix(" mm"),
                );
            }

            if let Some(dbl) = edit.double_exposure.as_mut().filter(|d| d.active) {
                ui.add_space(3.0);
                let mut top_share = ((50.0 - dbl.second_ev * 12.5).clamp(0.0, 100.0)).round();
                let bot_share = 100.0 - top_share;
                let top_solo = tool_cfg.double_solo == Some(0);
                let bot_solo = tool_cfg.double_solo == Some(1);

                draw_layer_row_capsule(
                    ui,
                    palette,
                    "lyr_row_dbl_t",
                    LayerIconKind::DoubleTop,
                    &i18n.tr("Top Exposure"),
                    Some(&format!("{top_share:.0}%")),
                    *selected == SelectedLayerRow::DoubleTop,
                    Some(!bot_solo),
                    false,
                    |_| *selected = SelectedLayerRow::DoubleTop,
                    |_| {
                        tool_cfg.double_solo = if top_solo { None } else { Some(0) };
                        changed = true;
                    },
                );
                let sec_lbl = dbl
                    .second_image_id
                    .clone()
                    .unwrap_or_else(|| format!("{bot_share:.0}%"));
                draw_layer_row_capsule(
                    ui,
                    palette,
                    "lyr_row_dbl_b",
                    LayerIconKind::DoubleBottom,
                    &i18n.tr("Bottom Exposure"),
                    Some(&sec_lbl),
                    *selected == SelectedLayerRow::DoubleBottom,
                    Some(!top_solo),
                    false,
                    |_| *selected = SelectedLayerRow::DoubleBottom,
                    |_| {
                        tool_cfg.double_solo = if bot_solo { None } else { Some(1) };
                        changed = true;
                    },
                );
                if !tool_cfg.available_partner_files.is_empty() {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(i18n.tr("Partner"))
                                .size(11.0)
                                .color(to_color32(palette.dim)),
                        );
                        let cur_name = dbl
                            .second_image_id
                            .clone()
                            .unwrap_or_else(|| tool_cfg.available_partner_files[0].clone());
                        let d_resp =
                            studio_dropdown_pill(ui, palette, "dbl_partner_pick", &cur_name, 22.0);
                        Popup::menu(&d_resp).show(|ui| {
                            ui.set_min_width(168.0);
                            for fname in &tool_cfg.available_partner_files {
                                let cur = dbl.second_image_id.as_deref() == Some(fname.as_str());
                                if studio_menu_item(ui, palette, fname, None, cur, true) {
                                    dbl.second_image_id = Some(fname.clone());
                                    changed = true;
                                    ui.close();
                                }
                            }
                        });
                    });
                }
                ui.add_space(2.0);
                if studio_slider(
                    ui,
                    palette,
                    "dbl_balance_share",
                    &mut top_share,
                    SliderSpec::new(&i18n.tr("Balance"), 0.0, 100.0, 50.0)
                        .sublabel(Some(&i18n.tr("Top's share")))
                        .suffix(" %"),
                ) {
                    dbl.second_ev = ((50.0 - top_share) / 12.5).clamp(-4.0, 4.0);
                    changed = true;
                }
            }

            // 5. Mask, Repair & Watermark rows with opacity badge & context menu
            let cur_lens = edit
                .decode
                .lens_profile
                .as_ref()
                .map(|l| l.id.as_str())
                .unwrap_or("");
            let cur_lc = edit.decode.lens_correction;

            let mut mask_toggle: Option<usize> = None;
            let mut mask_ctx_action: Option<(usize, u8)> = None; // 0=invert, 1=dup, 2=clear, 3=del
            for (idx, m) in edit.masks.iter().enumerate() {
                let stage_badge = format!(
                    "{:.0}% · {}",
                    m.opacity * 100.0,
                    match m.stage {
                        MaskStage::Scene => i18n.tr("Scene"),
                        MaskStage::Finished => i18n.tr("Edit"),
                    }
                );
                let mismatch = !m.made_on.matches(cur_lc, cur_lens);
                let display_mask_name = localize_mask_display_name(i18n, &m.name);
                let resp = draw_layer_row_capsule(
                    ui,
                    palette,
                    &format!("lyr_mask_{idx}"),
                    LayerIconKind::Mask,
                    &display_mask_name,
                    Some(&stage_badge),
                    *selected == SelectedLayerRow::Mask(idx),
                    Some(m.enabled),
                    mismatch,
                    |_| *selected = SelectedLayerRow::Mask(idx),
                    |_| mask_toggle = Some(idx),
                );
                resp.context_menu(|ui| {
                    ui.set_min_width(172.0);
                    if studio_menu_item(ui, palette, &i18n.tr("Invert Mask"), None, m.inverted, true)
                    {
                        mask_ctx_action = Some((idx, 0));
                        ui.close();
                    }
                    if studio_menu_item(ui, palette, &i18n.tr("Duplicate Mask"), None, false, true)
                    {
                        mask_ctx_action = Some((idx, 1));
                        ui.close();
                    }
                    if studio_menu_item(ui, palette, &i18n.tr("Clear Mask"), None, false, true) {
                        mask_ctx_action = Some((idx, 2));
                        ui.close();
                    }
                    ui.separator();
                    if studio_menu_item(ui, palette, &i18n.tr("Delete Layer"), None, false, true) {
                        mask_ctx_action = Some((idx, 3));
                        ui.close();
                    }
                });
            }
            if let Some(i) = mask_toggle {
                edit.masks[i].enabled = !edit.masks[i].enabled;
                changed = true;
            }
            if let Some((i, act)) = mask_ctx_action {
                if i < edit.masks.len() {
                    match act {
                        0 => {
                            edit.masks[i].inverted = !edit.masks[i].inverted;
                            changed = true;
                        }
                        1 => {
                            let mut dup = edit.masks[i].clone();
                            dup.id = Uuid::new_v4();
                            let copy_sfx = crate::views::tr_quad(
                                i18n,
                                "Copy {suffix}",
                                "Copy",
                                "副本",
                                "拷貝",
                                "コピー",
                            );
                            dup.name = format!("{} {copy_sfx}", dup.name);
                            edit.masks.push(dup);
                            *selected = SelectedLayerRow::Mask(edit.masks.len() - 1);
                            changed = true;
                        }
                        2 => {
                            edit.masks[i].parts.clear();
                            changed = true;
                        }
                        3 => {
                            edit.masks.remove(i);
                            *selected = SelectedLayerRow::Film;
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }

            let mut rep_toggle: Option<usize> = None;
            for (idx, r) in edit.repairs.iter().enumerate() {
                let (kind_icon, lbl) = match r.kind {
                    RepairKind::Dust { .. } => {
                        (LayerIconKind::Dust, format!("{} {}", i18n.tr("Dust"), idx + 1))
                    }
                    RepairKind::Scratch { .. } => (
                        LayerIconKind::Scratch,
                        format!("{} {}", i18n.tr("Scratch"), idx + 1),
                    ),
                };
                draw_layer_row_capsule(
                    ui,
                    palette,
                    &format!("lyr_rep_{idx}"),
                    kind_icon,
                    &lbl,
                    Some(&i18n.tr("Pre-Film")),
                    *selected == SelectedLayerRow::Repair(idx),
                    Some(r.enabled),
                    false,
                    |_| *selected = SelectedLayerRow::Repair(idx),
                    |_| rep_toggle = Some(idx),
                );
            }
            if let Some(i) = rep_toggle {
                edit.repairs[i].enabled = !edit.repairs[i].enabled;
                changed = true;
            }

            let mut wm_toggle: Option<usize> = None;
            for (idx, w) in edit.watermarks.iter().enumerate() {
                let wm_stage_lbl = match w.stage {
                    WatermarkStage::Base => {
                        crate::views::tr_quad(i18n, "Base", "Base", "底片前", "底片前", "ベース")
                    }
                    WatermarkStage::Full => {
                        crate::views::tr_quad(i18n, "Full", "Full", "成片", "成片", "仕上げ")
                    }
                };
                let badge = format!("{:.0}% · {wm_stage_lbl}", w.opacity * 100.0);
                draw_layer_row_capsule(
                    ui,
                    palette,
                    &format!("lyr_wm_{idx}"),
                    LayerIconKind::Watermark,
                    &format!("{} {}", i18n.tr("Watermark"), idx + 1),
                    Some(&badge),
                    *selected == SelectedLayerRow::Watermark(idx),
                    Some(w.enabled),
                    false,
                    |_| *selected = SelectedLayerRow::Watermark(idx),
                    |_| wm_toggle = Some(idx),
                );
            }
            if let Some(i) = wm_toggle {
                edit.watermarks[i].enabled = !edit.watermarks[i].enabled;
                changed = true;
            }

            // 6. Inline Selected Layer Opacity Slider right inside `LayersPanel`
            match *selected {
                SelectedLayerRow::Mask(idx) if idx < edit.masks.len() => {
                    ui.add_space(4.0);
                    let mut op_pct = edit.masks[idx].opacity * 100.0;
                    if studio_slider(
                        ui,
                        palette,
                        "lyr_inline_mask_op",
                        &mut op_pct,
                        SliderSpec::new(&i18n.tr("Opacity"), 0.0, 100.0, 100.0).suffix("%"),
                    ) {
                        edit.masks[idx].opacity = op_pct / 100.0;
                        changed = true;
                    }
                }
                SelectedLayerRow::Watermark(idx) if idx < edit.watermarks.len() => {
                    ui.add_space(4.0);
                    let mut op_pct = edit.watermarks[idx].opacity * 100.0;
                    if studio_slider(
                        ui,
                        palette,
                        "lyr_inline_wm_op",
                        &mut op_pct,
                        SliderSpec::new(&i18n.tr("Opacity"), 0.0, 100.0, 85.0).suffix("%"),
                    ) {
                        edit.watermarks[idx].opacity = op_pct / 100.0;
                        changed = true;
                    }
                }
                _ => {}
            }
        });

    changed
}

fn delete_selected_layer(edit: &mut FrameEdit, selected: &mut SelectedLayerRow) {
    match *selected {
        SelectedLayerRow::Mask(i) if i < edit.masks.len() => {
            edit.masks.remove(i);
            *selected = SelectedLayerRow::Film;
        }
        SelectedLayerRow::Repair(i) if i < edit.repairs.len() => {
            edit.repairs.remove(i);
            *selected = SelectedLayerRow::Film;
        }
        SelectedLayerRow::Watermark(i) if i < edit.watermarks.len() => {
            edit.watermarks.remove(i);
            *selected = SelectedLayerRow::Film;
        }
        _ => {}
    }
}

fn ensure_mask_for_drawn_tool(
    edit: &mut FrameEdit,
    selected: &mut SelectedLayerRow,
    in_edit_mode: bool,
    tool: ActiveCanvasTool,
    i18n: &I18nStore,
) {
    let target_stage = if in_edit_mode {
        MaskStage::Finished
    } else {
        MaskStage::Scene
    };
    let mask_idx = match *selected {
        SelectedLayerRow::Mask(i) if i < edit.masks.len() => i,
        _ => {
            let lens_w = edit
                .decode
                .lens_profile
                .as_ref()
                .map(|l| l.id.as_str())
                .unwrap_or("");
            let n = edit.masks.len() + 1;
            let mask_word =
                crate::views::tr_quad(i18n, "Mask", "Mask", "蒙版", "遮罩", "マスク");
            edit.masks.push(MaskLayer {
                id: Uuid::new_v4(),
                name: format!("{mask_word} {n}"),
                stage: target_stage,
                enabled: true,
                inverted: false,
                opacity: 1.0,
                feather: 0.0,
                made_on: MaskMadeOn::new(edit.decode.lens_correction, lens_w),
                parts: Vec::new(),
                scene_exposure_ev: 0.0,
                scene_temperature: 0.0,
                scene_tint: 0.0,
                finished_adjustments: Default::default(),
            });
            let idx = edit.masks.len() - 1;
            *selected = SelectedLayerRow::Mask(idx);
            idx
        }
    };

    if tool == ActiveCanvasTool::LinearGradient
        && !edit.masks[mask_idx]
            .parts
            .iter()
            .any(|p| matches!(p.geometry, MaskGeometry::Linear(_)))
    {
        edit.masks[mask_idx].parts.push(MaskPart {
            id: Uuid::new_v4(),
            op: MaskCombineOp::Add,
            inverted: false,
            enabled: true,
            geometry: MaskGeometry::Linear(LinearGradientMask {
                start: [0.5, 0.25],
                end: [0.5, 0.68],
            }),
        });
    } else if tool == ActiveCanvasTool::RadialGradient
        && !edit.masks[mask_idx]
            .parts
            .iter()
            .any(|p| matches!(p.geometry, MaskGeometry::Radial(_)))
    {
        edit.masks[mask_idx].parts.push(MaskPart {
            id: Uuid::new_v4(),
            op: MaskCombineOp::Add,
            inverted: false,
            enabled: true,
            geometry: MaskGeometry::Radial(RadialGradientMask {
                center: [0.5, 0.5],
                radius_x: 0.28,
                radius_y: 0.22,
                angle_deg: 0.0,
                feather: 0.45,
                invert: false,
            }),
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_layer_row_capsule(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    icon: LayerIconKind,
    title: &str,
    right_badge: Option<&str>,
    selected: bool,
    eye_on: Option<bool>,
    geometry_warning: bool,
    on_select: impl FnOnce(&mut Ui),
    on_eye: impl FnOnce(&mut Ui),
) -> egui::Response {
    let w = ui.available_width().max(120.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 26.0), Sense::click());
    if resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    let bg = if selected {
        to_color32(palette.selection)
    } else if resp.hovered() {
        to_color32(palette.card)
    } else {
        Color32::TRANSPARENT
    };
    let fg = if selected {
        to_color32(palette.on_selection)
    } else {
        to_color32(palette.text)
    };
    ui.painter().rect_filled(rect, CornerRadius::same(6), bg);

    let mut cur_x = rect.left() + 8.0;
    if let Some(vis) = eye_on {
        let eye_rect =
            Rect::from_min_size(Pos2::new(rect.left() + 4.0, rect.top() + 3.0), Vec2::splat(20.0));
        let eye_resp = ui.interact(
            eye_rect,
            ui.make_persistent_id((id_salt, "eye")),
            Sense::click(),
        );
        if eye_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        draw_eye_icon(
            ui.painter(),
            eye_rect.center(),
            if vis { fg } else { to_color32(palette.dim) },
            vis,
        );
        if eye_resp.clicked() {
            on_eye(ui);
            return resp;
        }
        cur_x += 18.0;
    }

    draw_layer_type_icon(ui.painter(), Pos2::new(cur_x + 5.0, rect.center().y), fg, icon);
    cur_x += 16.0;

    ui.painter().text(
        Pos2::new(cur_x, rect.center().y),
        Align2::LEFT_CENTER,
        title,
        FontId::new(12.0, FontFamily::Proportional),
        fg,
    );

    if geometry_warning {
        let warn_c = Pos2::new(rect.right() - 72.0, rect.center().y);
        ui.painter().add(Shape::convex_polygon(
            vec![
                Pos2::new(warn_c.x, warn_c.y - 4.5),
                Pos2::new(warn_c.x - 4.8, warn_c.y + 4.0),
                Pos2::new(warn_c.x + 4.8, warn_c.y + 4.0),
            ],
            to_color32(palette.danger),
            Stroke::NONE,
        ));
    }

    if let Some(b) = right_badge {
        ui.painter().text(
            Pos2::new(rect.right() - 8.0, rect.center().y),
            Align2::RIGHT_CENTER,
            b,
            ui_font(10.5, Weight::Medium),
            if selected {
                to_color32(palette.on_selection).gamma_multiply(0.75)
            } else {
                to_color32(palette.dim)
            },
        );
    }

    if resp.clicked() {
        on_select(ui);
    }
    resp
}

// ============================================================================
// Crisp Vector Icons for Layers, Eye Visibility & Mask Drawing Tools
// ============================================================================

fn draw_small_chevron(p: &egui::Painter, center: Pos2, open: bool, c: Color32) {
    let s = Stroke::new(1.4, c);
    if open {
        p.line_segment(
            [
                Pos2::new(center.x - 3.2, center.y - 1.4),
                Pos2::new(center.x, center.y + 1.8),
            ],
            s,
        );
        p.line_segment(
            [
                Pos2::new(center.x, center.y + 1.8),
                Pos2::new(center.x + 3.2, center.y - 1.4),
            ],
            s,
        );
    } else {
        p.line_segment(
            [
                Pos2::new(center.x - 1.4, center.y - 3.2),
                Pos2::new(center.x + 1.8, center.y),
            ],
            s,
        );
        p.line_segment(
            [
                Pos2::new(center.x + 1.8, center.y),
                Pos2::new(center.x - 1.4, center.y + 3.2),
            ],
            s,
        );
    }
}

fn draw_eye_icon(p: &egui::Painter, center: Pos2, c: Color32, visible: bool) {
    let s = Stroke::new(1.2, c);
    // Smooth eye almond contour (upper & lower 7-pt arcs)
    let rx = 5.4f32;
    let ry = 3.0f32;
    let upper: Vec<Pos2> = (0..=6)
        .map(|k| {
            let t = (k as f32 / 6.0) * std::f32::consts::PI;
            Pos2::new(center.x - rx * t.cos(), center.y - ry * t.sin())
        })
        .collect();
    let lower: Vec<Pos2> = (0..=6)
        .map(|k| {
            let t = (k as f32 / 6.0) * std::f32::consts::PI;
            Pos2::new(center.x - rx * t.cos(), center.y + ry * t.sin())
        })
        .collect();
    p.add(Shape::line(upper, s));
    p.add(Shape::line(lower, s));
    if visible {
        p.circle_filled(center, 1.7, c);
    } else {
        p.line_segment(
            [
                Pos2::new(center.x - 4.8, center.y + 3.8),
                Pos2::new(center.x + 4.8, center.y - 3.8),
            ],
            Stroke::new(1.3, c),
        );
    }
}

fn draw_layer_type_icon(p: &egui::Painter, center: Pos2, c: Color32, kind: LayerIconKind) {
    match kind {
        LayerIconKind::Film => {
            let r = Rect::from_center_size(center, Vec2::new(10.0, 8.0));
            p.rect_stroke(
                r,
                CornerRadius::same(1),
                Stroke::new(1.25, c),
                egui::StrokeKind::Inside,
            );
            p.rect_filled(
                r.shrink(2.2),
                CornerRadius::ZERO,
                c.gamma_multiply(0.45),
            );
        }
        LayerIconKind::HalfLeft | LayerIconKind::HalfRight => {
            let r = Rect::from_center_size(center, Vec2::new(10.0, 8.0));
            p.rect_stroke(
                r,
                CornerRadius::same(1),
                Stroke::new(1.2, c),
                egui::StrokeKind::Inside,
            );
            let half = if kind == LayerIconKind::HalfLeft {
                Rect::from_min_max(r.min + Vec2::splat(1.2), Pos2::new(center.x, r.max.y - 1.2))
            } else {
                Rect::from_min_max(Pos2::new(center.x, r.min.y + 1.2), r.max - Vec2::splat(1.2))
            };
            p.rect_filled(half, CornerRadius::ZERO, c);
        }
        LayerIconKind::DoubleTop | LayerIconKind::DoubleBottom => {
            let r1 = Rect::from_center_size(center - Vec2::new(1.2, 1.2), Vec2::new(7.5, 6.0));
            let r2 = Rect::from_center_size(center + Vec2::new(1.2, 1.2), Vec2::new(7.5, 6.0));
            p.rect_stroke(
                r1,
                CornerRadius::same(1),
                Stroke::new(1.1, c),
                egui::StrokeKind::Inside,
            );
            p.rect_stroke(
                r2,
                CornerRadius::same(1),
                Stroke::new(1.1, c),
                egui::StrokeKind::Inside,
            );
        }
        LayerIconKind::Mask => {
            p.circle_stroke(center, 4.4, Stroke::new(1.25, c));
            let semi: Vec<Pos2> = (0..=8)
                .map(|k| {
                    let a = -std::f32::consts::FRAC_PI_2
                        + (k as f32 / 8.0) * std::f32::consts::PI;
                    Pos2::new(center.x + 4.0 * a.cos(), center.y + 4.0 * a.sin())
                })
                .collect();
            p.add(Shape::convex_polygon(semi, c, Stroke::NONE));
        }
        LayerIconKind::Dust => {
            // 45° diagonal healing-bandage / retouch capsule with cross-seams & stipple dots
            let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
            let rot45 = |lx: f32, ly: f32| -> Pos2 {
                Pos2::new(
                    center.x + (lx + ly) * inv_s2,
                    center.y + (-lx + ly) * inv_s2,
                )
            };
            let hl = 3.2f32;
            let hw = 2.15f32;
            let mut outline = Vec::with_capacity(18);
            for k in 0..=6 {
                let a = -std::f32::consts::FRAC_PI_2 + (k as f32 / 6.0) * std::f32::consts::PI;
                outline.push(rot45(hl + hw * a.cos(), hw * a.sin()));
            }
            for k in 0..=6 {
                let a = std::f32::consts::FRAC_PI_2 + (k as f32 / 6.0) * std::f32::consts::PI;
                outline.push(rot45(-hl + hw * a.cos(), hw * a.sin()));
            }
            p.add(Shape::closed_line(outline, Stroke::new(1.25, c)));
            for sx in [-1.45f32, 1.45] {
                p.line_segment(
                    [rot45(sx, -hw + 0.2), rot45(sx, hw - 0.2)],
                    Stroke::new(1.0, c.gamma_multiply(0.8)),
                );
            }
            p.circle_filled(rot45(0.0, -0.65), 0.65, c);
            p.circle_filled(rot45(0.0, 0.65), 0.65, c);
        }
        LayerIconKind::Scratch => {
            p.line_segment(
                [
                    Pos2::new(center.x - 3.8, center.y + 3.8),
                    Pos2::new(center.x + 3.8, center.y - 3.8),
                ],
                Stroke::new(1.6, c),
            );
        }
        LayerIconKind::Watermark => {
            // Crisp vector W inside circle
            p.circle_stroke(center, 5.2, Stroke::new(1.1, c));
            let s = Stroke::new(1.15, c);
            let pts = vec![
                Pos2::new(center.x - 2.8, center.y - 2.0),
                Pos2::new(center.x - 1.4, center.y + 2.2),
                Pos2::new(center.x, center.y - 0.6),
                Pos2::new(center.x + 1.4, center.y + 2.2),
                Pos2::new(center.x + 2.8, center.y - 2.0),
            ];
            p.add(Shape::line(pts, s));
        }
    }
}

fn draw_drawn_tool_icon(p: &egui::Painter, center: Pos2, c: Color32, tool: ActiveCanvasTool) {
    let s = Stroke::new(1.35, c);
    match tool {
        ActiveCanvasTool::Brush => {
            // Angled studio brush handle + soft tip
            p.line_segment(
                [
                    Pos2::new(center.x + 4.2, center.y - 4.2),
                    Pos2::new(center.x - 1.2, center.y + 1.2),
                ],
                Stroke::new(1.8, c),
            );
            p.circle_filled(Pos2::new(center.x - 2.8, center.y + 2.8), 2.1, c);
        }
        ActiveCanvasTool::LinearGradient => {
            // 3 parallel horizontal gradient lines of decreasing thickness
            p.line_segment(
                [
                    Pos2::new(center.x - 4.8, center.y - 3.2),
                    Pos2::new(center.x + 4.8, center.y - 3.2),
                ],
                Stroke::new(1.8, c),
            );
            p.line_segment(
                [Pos2::new(center.x - 4.8, center.y), Pos2::new(center.x + 4.8, center.y)],
                Stroke::new(1.2, c.gamma_multiply(0.75)),
            );
            p.line_segment(
                [
                    Pos2::new(center.x - 4.8, center.y + 3.2),
                    Pos2::new(center.x + 4.8, center.y + 3.2),
                ],
                Stroke::new(0.8, c.gamma_multiply(0.45)),
            );
        }
        ActiveCanvasTool::RadialGradient => {
            p.circle_stroke(center, 5.0, Stroke::new(1.1, c.gamma_multiply(0.65)));
            p.circle_filled(center, 2.3, c);
        }
        ActiveCanvasTool::Eraser => {
            // Tilted studio eraser block
            let pts = vec![
                Pos2::new(center.x - 4.2, center.y + 1.6),
                Pos2::new(center.x + 0.8, center.y - 3.4),
                Pos2::new(center.x + 4.2, center.y),
                Pos2::new(center.x - 0.8, center.y + 5.0),
            ];
            p.add(Shape::closed_line(pts, s));
            p.line_segment(
                [
                    Pos2::new(center.x - 4.6, center.y + 4.8),
                    Pos2::new(center.x + 4.6, center.y + 4.8),
                ],
                Stroke::new(1.0, c),
            );
        }
        _ => {}
    }
}

/// Dedicated inspector page when a `Mask`, `Repair`, or `Watermark` row is selected in `LayersPanel`.
pub fn show_dedicated_layer_page(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    edit: &mut FrameEdit,
    selected: &mut SelectedLayerRow,
    active_tool: &mut ActiveCanvasTool,
    tool_cfg: &mut MaskToolSettings,
) -> bool {
    let mut changed = false;

    match *selected {
        SelectedLayerRow::Mask(idx) if idx < edit.masks.len() => {
            let cur_lens = edit
                .decode
                .lens_profile
                .as_ref()
                .map(|l| l.id.clone())
                .unwrap_or_default();
            let cur_lc = edit.decode.lens_correction;

            let mut dup_req = false;
            let mut clear_req = false;

            {
                let layer = &mut edit.masks[idx];

                ui.horizontal(|ui| {
                    let te_w = (ui.available_width() - 78.0).max(80.0);
                    if studio_text_edit_singleline(
                        ui,
                        palette,
                        ("mask_rename_box", idx),
                        &mut layer.name,
                        te_w,
                        22.0,
                    )
                    .changed()
                    {
                        changed = true;
                    }
                    let back_lbl = format!("← {}", i18n.tr("Film"));
                    if studio_pill_button(
                        ui,
                        palette,
                        "mask_back_film",
                        &back_lbl,
                        false,
                        false,
                        true,
                        22.0,
                    )
                    .clicked()
                    {
                        *selected = SelectedLayerRow::Film;
                        return;
                    }
                });

                if !layer.made_on.matches(cur_lc, &cur_lens) {
                    ui.add_space(3.0);
                    ui.horizontal(|ui| {
                        ui.colored_label(
                            to_color32(palette.danger),
                            format!("⚠ {}", i18n.tr("Lens geometry changed since mask creation.")),
                        );
                        if studio_pill_button(
                            ui,
                            palette,
                            "mask_keep_geom",
                            &i18n.tr("Keep As Is"),
                            false,
                            false,
                            true,
                            21.0,
                        )
                        .clicked()
                        {
                            layer.made_on = MaskMadeOn::new(cur_lc, &cur_lens);
                            changed = true;
                        }
                    });
                }

                ui.add_space(3.0);
                let mut op_pct = layer.opacity * 100.0;
                if studio_slider(
                    ui,
                    palette,
                    "mask_opacity",
                    &mut op_pct,
                    SliderSpec::new(&i18n.tr("Opacity"), 0.0, 100.0, 100.0).suffix("%"),
                ) {
                    layer.opacity = op_pct / 100.0;
                    changed = true;
                }

                let mut fth = layer.feather * 1000.0;
                if studio_slider(
                    ui,
                    palette,
                    "mask_feather",
                    &mut fth,
                    SliderSpec::new(&i18n.tr("Feather"), 0.0, 50.0, 0.0).decimals(1),
                ) {
                    layer.feather = fth / 1000.0;
                    changed = true;
                }

                // Quick Mask Operations Bar (`Invert`, `Duplicate`, `Clear`, `Rubylith`)
                ui.add_space(2.0);
                ui.horizontal(|ui| {
                    ui.label(i18n.tr("Invert Mask"));
                    if studio_toggle(ui, palette, &mut layer.inverted).changed() {
                        changed = true;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if studio_pill_button(
                            ui,
                            palette,
                            "mask_clear_btn",
                            &i18n.tr("Clear Mask"),
                            false,
                            false,
                            !layer.parts.is_empty(),
                            22.0,
                        )
                        .clicked()
                        {
                            clear_req = true;
                        }
                        if studio_pill_button(
                            ui,
                            palette,
                            "mask_dup_btn",
                            &i18n.tr("Duplicate Mask"),
                            false,
                            false,
                            true,
                            22.0,
                        )
                        .clicked()
                        {
                            dup_req = true;
                        }
                    });
                });

                // Mask Parts Boolean Combine list (`Add` / `Subtract` / `Intersect`)
                if !layer.parts.is_empty() {
                    ui.separator();
                    ui.label(
                        egui::RichText::new(i18n.tr("Mask Parts"))
                            .size(11.5)
                            .color(to_color32(palette.dim)),
                    );
                    let add_s = i18n.tr("+ Add");
                    let sub_s = i18n.tr("− Sub");
                    let int_s = i18n.tr("∩ Int");
                    for (p_i, part) in layer.parts.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            let kind_lbl = match &part.geometry {
                                MaskGeometry::Brush(_) => i18n.tr("Brush"),
                                MaskGeometry::Linear(_) => i18n.tr("Linear Gradient"),
                                MaskGeometry::Radial(_) => i18n.tr("Radial Gradient"),
                                MaskGeometry::Found { .. } => crate::views::tr_quad(
                                    i18n,
                                    "AI Mask",
                                    "AI",
                                    "智能选区",
                                    "智慧選取",
                                    "AI",
                                ),
                            };
                            ui.label(format!("{}. {kind_lbl}", p_i + 1));
                            changed |= choice_chips(
                                ui,
                                palette,
                                &format!("part_op_{p_i}"),
                                &mut part.op,
                                &[
                                    (MaskCombineOp::Add, &add_s),
                                    (MaskCombineOp::Subtract, &sub_s),
                                    (MaskCombineOp::Intersect, &int_s),
                                ],
                            );
                        });
                    }
                }

                ui.separator();
                match layer.stage {
                    MaskStage::Scene => {
                        ui.label(
                            egui::RichText::new(i18n.tr("Scene Light Adjustments (CAT16 Pre-Film)"))
                                .size(11.5)
                                .color(to_color32(palette.dim)),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "sc_mask_ev",
                            &mut layer.scene_exposure_ev,
                            SliderSpec::new(&i18n.tr("Exposure"), -4.0, 4.0, 0.0)
                                .decimals(2)
                                .suffix(" EV")
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "sc_mask_tmp",
                            &mut layer.scene_temperature,
                            SliderSpec::new(&i18n.tr("Temperature"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "sc_mask_tnt",
                            &mut layer.scene_tint,
                            SliderSpec::new(&i18n.tr("Tint"), -100.0, 100.0, 0.0).show_plus(true),
                        );
                    }
                    MaskStage::Finished => {
                        ui.label(
                            egui::RichText::new(i18n.tr("Finished Picture Local Adjustments"))
                                .size(11.5)
                                .color(to_color32(palette.dim)),
                        );
                        let adj = &mut layer.finished_adjustments;
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_ev",
                            &mut adj.exposure,
                            SliderSpec::new(&i18n.tr("Exposure"), -3.0, 3.0, 0.0)
                                .decimals(2)
                                .suffix(" EV")
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_ct",
                            &mut adj.contrast,
                            SliderSpec::new(&i18n.tr("Contrast"), -50.0, 50.0, 0.0).show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_br",
                            &mut adj.brightness,
                            SliderSpec::new(&i18n.tr("Brightness"), -50.0, 50.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_hi",
                            &mut adj.highlights,
                            SliderSpec::new(&i18n.tr("Highlights"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_sh",
                            &mut adj.shadows,
                            SliderSpec::new(&i18n.tr("Shadows"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_wh",
                            &mut adj.whites,
                            SliderSpec::new(&i18n.tr("Whites"), -50.0, 50.0, 0.0).show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_bl",
                            &mut adj.blacks,
                            SliderSpec::new(&i18n.tr("Blacks"), -50.0, 50.0, 0.0).show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_tp",
                            &mut adj.temperature,
                            SliderSpec::new(&i18n.tr("Temperature"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_tn",
                            &mut adj.tint,
                            SliderSpec::new(&i18n.tr("Tint"), -100.0, 100.0, 0.0).show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_vb",
                            &mut adj.vibrance,
                            SliderSpec::new(&i18n.tr("Vibrance"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                        changed |= studio_slider(
                            ui,
                            palette,
                            "fm_st",
                            &mut adj.saturation,
                            SliderSpec::new(&i18n.tr("Saturation"), -100.0, 100.0, 0.0)
                                .show_plus(true),
                        );
                    }
                }
            }

            if clear_req {
                edit.masks[idx].parts.clear();
                changed = true;
            }
            if dup_req {
                let mut dup = edit.masks[idx].clone();
                dup.id = Uuid::new_v4();
                let copy_sfx = crate::views::tr_quad(
                    i18n,
                    "Copy {suffix}",
                    "Copy",
                    "副本",
                    "拷貝",
                    "コピー",
                );
                dup.name = format!("{} {copy_sfx}", dup.name);
                edit.masks.push(dup);
                *selected = SelectedLayerRow::Mask(edit.masks.len() - 1);
                changed = true;
            }
        }
        SelectedLayerRow::Repair(idx) if idx < edit.repairs.len() => {
            ui.horizontal(|ui| {
                ui.strong(i18n.tr("Pre-Film Dust & Scratch Repair"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let back_lbl = format!("← {}", i18n.tr("Film"));
                    if studio_pill_button(
                        ui,
                        palette,
                        "rep_back_film",
                        &back_lbl,
                        false,
                        false,
                        true,
                        22.0,
                    )
                    .clicked()
                    {
                        *selected = SelectedLayerRow::Film;
                    }
                });
            });
            ui.add_space(4.0);
            let dust_lbl = i18n.tr("Dust");
            let scr_lbl = i18n.tr("Scratches");
            choice_chips(
                ui,
                palette,
                "repair_tool_pick",
                active_tool,
                &[
                    (ActiveCanvasTool::RepairDust, &dust_lbl),
                    (ActiveCanvasTool::RepairScratch, &scr_lbl),
                ],
            );
            changed |= studio_slider(
                ui,
                palette,
                "rep_sens",
                &mut edit.repairs[idx].sensitivity,
                SliderSpec::new(&i18n.tr("Sensitivity"), 0.0, 100.0, 50.0),
            );
            tool_cfg.repair_sensitivity = edit.repairs[idx].sensitivity;

            let is_scratch_item = matches!(edit.repairs[idx].kind, RepairKind::Scratch { .. })
                || *active_tool == ActiveCanvasTool::RepairScratch;
            if is_scratch_item {
                let mut w_thou = (match &edit.repairs[idx].kind {
                    RepairKind::Scratch { width, .. } => *width,
                    _ => tool_cfg.repair_scratch_width,
                }) * 1000.0;
                if studio_slider(
                    ui,
                    palette,
                    "rep_scratch_sz",
                    &mut w_thou,
                    SliderSpec::new(&i18n.tr("Size"), 0.5, 20.0, 1.5).decimals(1),
                ) {
                    let metric_w = (w_thou / 1000.0).clamp(0.0005, 0.02);
                    tool_cfg.repair_scratch_width = metric_w;
                    if let RepairKind::Scratch { width, .. } = &mut edit.repairs[idx].kind {
                        *width = metric_w;
                    }
                    changed = true;
                }
            } else {
                let mut r_thou = (match &edit.repairs[idx].kind {
                    RepairKind::Dust { radius, .. } => *radius,
                    _ => tool_cfg.repair_dust_radius,
                }) * 1000.0;
                if studio_slider(
                    ui,
                    palette,
                    "rep_sz",
                    &mut r_thou,
                    SliderSpec::new(&i18n.tr("Size"), 1.0, 40.0, 4.0).decimals(1),
                ) {
                    let metric_r = (r_thou / 1000.0).clamp(0.001, 0.04);
                    tool_cfg.repair_dust_radius = metric_r;
                    if let RepairKind::Dust { radius, .. } = &mut edit.repairs[idx].kind {
                        *radius = metric_r;
                    }
                    changed = true;
                }
            }
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                ui.label(i18n.tr("Show Outlines"));
                studio_toggle(ui, palette, &mut tool_cfg.repair_show_outlines);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if studio_pill_button(
                        ui,
                        palette,
                        "rep_find_auto",
                        &i18n.tr("Find Automatically"),
                        false,
                        true,
                        true,
                        23.0,
                    )
                    .clicked()
                    {
                        // Run real morphological `RepairDetect` over active linear scene!
                        let quad = build_crop_quad(&edit.crop);
                        let detected = if let Some((w, h, lin)) = &tool_cfg.active_linear_rgb {
                            let rgba: Vec<[f32; 4]> =
                                lin.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
                            RepairDetect::find_dust_and_scratches(
                                *w,
                                *h,
                                &rgba,
                                tool_cfg.repair_sensitivity,
                                Some(quad),
                            )
                        } else {
                            Vec::new()
                        };
                        if !detected.is_empty() {
                            edit.repairs.extend(detected);
                            *selected = SelectedLayerRow::Repair(edit.repairs.len() - 1);
                            changed = true;
                        }
                    }
                });
            });
        }
        SelectedLayerRow::Watermark(idx) if idx < edit.watermarks.len() => {
            ui.horizontal(|ui| {
                ui.strong(i18n.tr("Watermark Placement"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let back_lbl = format!("← {}", i18n.tr("Film"));
                    if studio_pill_button(
                        ui,
                        palette,
                        "wm_back_film",
                        &back_lbl,
                        false,
                        false,
                        true,
                        22.0,
                    )
                    .clicked()
                    {
                        *selected = SelectedLayerRow::Film;
                    }
                });
            });
            let wm = &mut edit.watermarks[idx];
            ui.add_space(4.0);
            let full_s = i18n.tr("Full image");
            let base_s = i18n.tr("Base (Before Film)");
            changed |= choice_chips(
                ui,
                palette,
                "wm_stage",
                &mut wm.stage,
                &[
                    (WatermarkStage::Full, &full_s),
                    (WatermarkStage::Base, &base_s),
                ],
            );

            // Watermark Fill Mode: `Text` vs `Picture` (shelf + file picker)
            ui.add_space(3.0);
            let mut is_pic = matches!(wm.fill, WatermarkFill::Picture { .. });
            let prev_pic = is_pic;
            let txt_lbl = i18n.tr("Text");
            let pic_lbl = i18n.tr("Picture");
            choice_chips(
                ui,
                palette,
                "wm_fill_kind",
                &mut is_pic,
                &[(false, &txt_lbl), (true, &pic_lbl)],
            );
            if is_pic != prev_pic {
                wm.fill = if is_pic {
                    WatermarkFill::Picture {
                        asset_id: tool_cfg
                            .watermark_shelf
                            .first()
                            .cloned()
                            .unwrap_or_else(|| "Studio Signature White.png".to_owned()),
                    }
                } else {
                    WatermarkFill::Text {
                        content: spk_contracts::identity::WATERMARK.to_owned(),
                        font_family: "Segoe UI".to_owned(),
                        bold: true,
                        colour_rgba: [255, 255, 255, 255],
                    }
                };
                changed = true;
            }

            // Full 3x3 9-Anchor Studio Matrix (`TL, TC, TR, ML, C, MR, BL, BC, BR`)
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(i18n.tr("Anchor"))
                        .size(11.5)
                        .color(to_color32(palette.secondary_text)),
                );
                ui.add_space(8.0);
                let grid_anchors = [
                    [
                        WatermarkAnchor::TopLeft,
                        WatermarkAnchor::TopCenter,
                        WatermarkAnchor::TopRight,
                    ],
                    [
                        WatermarkAnchor::MiddleLeft,
                        WatermarkAnchor::Center,
                        WatermarkAnchor::MiddleRight,
                    ],
                    [
                        WatermarkAnchor::BottomLeft,
                        WatermarkAnchor::BottomCenter,
                        WatermarkAnchor::BottomRight,
                    ],
                ];
                let (m_rect, _) = ui.allocate_exact_size(Vec2::splat(58.0), Sense::hover());
                ui.painter().rect_filled(
                    m_rect,
                    CornerRadius::same(6),
                    to_color32(palette.recessed_track()),
                );
                ui.painter().rect_stroke(
                    m_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.0, to_color32(palette.rule)),
                    egui::StrokeKind::Inside,
                );
                for (r_i, row) in grid_anchors.iter().enumerate() {
                    for (c_i, &anc) in row.iter().enumerate() {
                        let cx = m_rect.left() + 11.0 + (c_i as f32) * 18.0;
                        let cy = m_rect.top() + 11.0 + (r_i as f32) * 18.0;
                        let cell_r = Rect::from_center_size(Pos2::new(cx, cy), Vec2::splat(15.0));
                        let c_resp = ui.interact(
                            cell_r,
                            ui.make_persistent_id(("wm_anc_9", r_i, c_i)),
                            Sense::click(),
                        );
                        if c_resp.hovered() {
                            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                        }
                        let picked = wm.anchor == anc;
                        if picked {
                            ui.painter().rect_filled(
                                cell_r,
                                CornerRadius::same(4),
                                to_color32(palette.selection),
                            );
                            ui.painter().circle_filled(
                                cell_r.center(),
                                2.6,
                                to_color32(palette.on_selection),
                            );
                        } else {
                            ui.painter().circle_filled(
                                cell_r.center(),
                                if c_resp.hovered() { 3.0 } else { 2.0 },
                                if c_resp.hovered() {
                                    to_color32(palette.text)
                                } else {
                                    to_color32(palette.dim)
                                },
                            );
                        }
                        if c_resp.clicked() && !picked {
                            wm.anchor = anc;
                            wm.offset_x = 0.0;
                            wm.offset_y = 0.0;
                            changed = true;
                        }
                    }
                }
            });

            ui.add_space(4.0);
            let mut op = wm.opacity * 100.0;
            if studio_slider(
                ui,
                palette,
                "wm_op",
                &mut op,
                SliderSpec::new(&i18n.tr("Opacity"), 0.0, 100.0, 85.0).suffix("%"),
            ) {
                wm.opacity = op / 100.0;
                changed = true;
            }
            let mut sc = wm.scale * 100.0;
            if studio_slider(
                ui,
                palette,
                "wm_sc",
                &mut sc,
                SliderSpec::new(&i18n.tr("Size"), 2.0, 100.0, 14.0).suffix("%"),
            ) {
                wm.scale = sc / 100.0;
                changed = true;
            }

            match &mut wm.fill {
                WatermarkFill::Text { content, bold, .. } => {
                    ui.horizontal(|ui| {
                        ui.label(format!("{}:", i18n.tr("Text")));
                        let te_w = (ui.available_width() - 36.0).max(80.0);
                        if studio_text_edit_singleline(
                            ui,
                            palette,
                            "wm_text_content_box",
                            content,
                            te_w,
                            22.0,
                        )
                        .changed()
                        {
                            changed = true;
                        }
                        if studio_pill_button(
                            ui,
                            palette,
                            "wm_bold_btn",
                            "B",
                            *bold,
                            false,
                            true,
                            22.0,
                        )
                        .clicked()
                        {
                            *bold = !*bold;
                            changed = true;
                        }
                    });
                }
                WatermarkFill::Picture { asset_id } => {
                    ui.horizontal(|ui| {
                        let cur_asset = asset_id.clone();
                        let p_resp =
                            studio_dropdown_pill(ui, palette, "wm_pic_shelf", &cur_asset, 23.0);
                        Popup::menu(&p_resp).show(|ui| {
                            ui.set_min_width(180.0);
                            for item in &tool_cfg.watermark_shelf {
                                if studio_menu_item(
                                    ui,
                                    palette,
                                    item,
                                    None,
                                    asset_id == item,
                                    true,
                                ) {
                                    *asset_id = item.clone();
                                    changed = true;
                                    ui.close();
                                }
                            }
                        });
                        if studio_pill_button(
                            ui,
                            palette,
                            "wm_pic_browse",
                            &i18n.tr("Choose Image…"),
                            false,
                            false,
                            true,
                            23.0,
                        )
                        .clicked()
                        {
                            if let Some(picked) = rfd::FileDialog::new()
                                .add_filter(
                                    &crate::views::tr_quad(
                                        i18n,
                                        "Watermark Images",
                                        "PNG / WebP / TIFF",
                                        "水印图像 (PNG / WebP / TIFF)",
                                        "浮水印影像 (PNG / WebP / TIFF)",
                                        "透かし画像 (PNG / WebP / TIFF)",
                                    ),
                                    &["png", "webp", "tif", "tiff"],
                                )
                                .pick_file()
                            {
                                *asset_id = picked.display().to_string();
                                changed = true;
                            }
                        }
                    });
                }
            }

            let nudge_hint = crate::views::tr_quad(
                i18n,
                "Arrow = 1 px · Shift+Arrow = 10 px",
                "Arrow = 1 px · Shift+Arrow = 10 px",
                "方向键 = 1 px · Shift+方向键 = 10 px",
                "方向鍵 = 1 px · Shift+方向鍵 = 10 px",
                "矢印 = 1 px · Shift+矢印 = 10 px",
            );
            ui.label(
                egui::RichText::new(format!(
                    "({:+.0} px, {:+.0} px) · {nudge_hint}",
                    wm.offset_x, wm.offset_y
                ))
                .font(ui_font(10.5, Weight::Medium))
                .color(to_color32(palette.dim)),
            );
        }
        _ => {}
    }

    changed
}

fn localize_mask_display_name(i18n: &I18nStore, raw: &str) -> String {
    if let Some(base) = raw.strip_suffix(" Copy") {
        let copy_sfx =
            crate::views::tr_quad(i18n, "Copy {suffix}", "Copy", "副本", "拷貝", "コピー");
        return format!("{} {copy_sfx}", localize_mask_display_name(i18n, base));
    }
    if raw == "People" {
        return crate::views::tr_clean(i18n, "People");
    }
    if raw == "Subject" {
        return crate::views::tr_clean(i18n, "Subject");
    }
    if let Some(num) = raw.strip_prefix("Person ") {
        if num.chars().all(|c| c.is_ascii_digit()) {
            return format!("{} {num}", crate::views::tr_clean(i18n, "Person"));
        }
    }
    if let Some(num) = raw.strip_prefix("Mask ") {
        if num.chars().all(|c| c.is_ascii_digit()) {
            let m = crate::views::tr_quad(i18n, "Mask", "Mask", "蒙版", "遮罩", "マスク");
            return format!("{m} {num}");
        }
    }
    raw.to_owned()
}

fn add_ai_people_mask_localized(
    edit: &mut FrameEdit,
    in_edit_mode: bool,
    detector: &dyn MaskDetector,
    source: &SourceRendition,
    person_instance: Option<usize>,
    i18n: &I18nStore,
) -> Result<usize, spk_contracts::traits::MaskDetectorError> {
    let idx = add_ai_people_mask(edit, in_edit_mode, detector, source, person_instance)?;
    edit.masks[idx].name = localize_mask_display_name(i18n, &edit.masks[idx].name);
    Ok(idx)
}

/// Creates a `MaskLayer` from `MaskDetector` for either `All People` (`person_instance == None`)
/// or an individual person `Person 1..N` (`person_instance == Some(i)`), returning the new layer index.
pub fn add_ai_people_mask(
    edit: &mut FrameEdit,
    in_edit_mode: bool,
    detector: &dyn MaskDetector,
    source: &SourceRendition,
    person_instance: Option<usize>,
) -> Result<usize, spk_contracts::traits::MaskDetectorError> {
    let (name, kind, rev) = match person_instance {
        None => {
            let found = detector.find_all_people(source)?;
            (
                "People".to_owned(),
                FoundMaskKind::AllPeople,
                found.detector_revision,
            )
        }
        Some(inst_idx) => {
            let instances = detector.find_person_instances(source)?;
            let found = instances.get(inst_idx).ok_or_else(|| {
                spk_contracts::traits::MaskDetectorError::Failed(format!(
                    "Person {} out of range ({} found)",
                    inst_idx + 1,
                    instances.len()
                ))
            })?;
            (
                format!("Person {}", inst_idx + 1),
                FoundMaskKind::PersonInstance(inst_idx),
                found.detector_revision.clone(),
            )
        }
    };

    let target_stage = if in_edit_mode {
        MaskStage::Finished
    } else {
        MaskStage::Scene
    };
    let lens_w = edit
        .decode
        .lens_profile
        .as_ref()
        .map(|l| l.id.as_str())
        .unwrap_or("");

    edit.masks.push(MaskLayer {
        id: Uuid::new_v4(),
        name,
        stage: target_stage,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        feather: 0.004,
        made_on: MaskMadeOn::new(edit.decode.lens_correction, lens_w),
        parts: vec![MaskPart {
            id: Uuid::new_v4(),
            op: MaskCombineOp::Add,
            inverted: false,
            enabled: true,
            geometry: MaskGeometry::Found {
                kind,
                detector_revision: rev,
            },
        }],
        scene_exposure_ev: 0.0,
        scene_temperature: 0.0,
        scene_tint: 0.0,
        finished_adjustments: Default::default(),
    });

    Ok(edit.masks.len() - 1)
}
