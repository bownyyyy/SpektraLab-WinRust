//! Dual-Stage `InlineCropInspector` (`CropScreen.swift`, `Geometry.swift`):
//! - Switches between **`The picture, before the film`** (`FrameEdit.crop`) and
//!   **`The finished picture`** (`FrameEdit.print_crop`)
//! - **Strictly NO Auto-Crop button** anywhere (`spektralab_spec.md` §2.7)
//! - Aspect ratio studio pills (`Original`, `Freeform`, `Square`, `16:9`, `5:4`, `7:5`, `4:3`, `3:2`)
//!   + Portrait / Landscape toggle
//! - `Straighten` `-45.0..+45.0°`, RAW `Perspective` (`Vertical` / `Horizontal` / `Aspect`
//!   `-100.0..+100.0` matching `PerspectiveKeystone`) + Capture One Keystone `Guides`
//!   (`Horizontals`, `Verticals`, `Rectangle`) + Homography `Apply`
//! - `Rotate Left` (`90°` CCW), `Rotate Right` (`90°` CW), `Flip Horizontally`, & `Flip Vertically`.

use egui::{Ui, Vec2};
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{CropState, FrameEdit};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    studio_inspector_card_frame, studio_pill, sync_shared_i18n, tr_clean, tr_quad,
};
use crate::widgets::controls::{choice_chips, segmented_pills, studio_slider, SliderSpec};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CropTargetStage {
    #[default]
    BeforeFilm,
    FinishedPicture,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeystoneGuideMode {
    #[default]
    Off,
    Horizontals,
    Verticals,
    Rectangle,
}

#[derive(Clone, Debug)]
pub struct CropUiState {
    pub stage: CropTargetStage,
    pub portrait_aspect: bool,
    pub guide_mode: KeystoneGuideMode,
    /// 4 draggable guide points in normalized `[0, 1]` coordinates for Keystone Homography solving.
    pub guide_points: [[f32; 2]; 4],
    pub active_guide_pt: Option<usize>,
}

impl Default for CropUiState {
    fn default() -> Self {
        Self {
            stage: CropTargetStage::BeforeFilm,
            portrait_aspect: false,
            guide_mode: KeystoneGuideMode::Off,
            guide_points: [[0.22, 0.25], [0.78, 0.25], [0.80, 0.78], [0.20, 0.78]],
            active_guide_pt: None,
        }
    }
}

pub enum CropAction {
    None,
    CommitDone,
    Cancel,
}

pub fn show_inline_crop_inspector(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    edit: &mut FrameEdit,
    state: &mut CropUiState,
    native_w: u32,
    native_h: u32,
    is_raw: bool,
) -> (bool, CropAction) {
    sync_shared_i18n(i18n);
    let mut changed = false;
    let mut action = CropAction::None;

    // 1. Top Flow Bar: Cancel · Reset · Done (C)
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if studio_pill(ui, palette, "crop_cancel", &tr_clean(i18n, "Cancel"), false, false, true).clicked()
        {
            action = CropAction::Cancel;
        }
        if studio_pill(ui, palette, "crop_reset", &tr_clean(i18n, "Reset"), false, false, true).clicked() {
            match state.stage {
                CropTargetStage::BeforeFilm => edit.crop = CropState::default(),
                CropTargetStage::FinishedPicture => edit.print_crop = CropState::default(),
            }
            state.guide_mode = KeystoneGuideMode::Off;
            changed = true;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let done_lbl = format!("{} (C)", tr_clean(i18n, "Done"));
            if studio_pill(ui, palette, "crop_done_cta", &done_lbl, false, true, true).clicked() {
                action = CropAction::CommitDone;
            }
        });
    });

    ui.add_space(6.0);

    // 2. Dual-Stage Switch Card: `The picture, before the film` vs `The finished picture`
    let is_double = edit.double_exposure.as_ref().is_some_and(|d| d.active);
    if is_double && state.stage == CropTargetStage::BeforeFilm {
        state.stage = CropTargetStage::FinishedPicture;
    }

    studio_inspector_card_frame(palette).show(ui, |ui| {
        let s_before = tr_clean(i18n, "The picture, before the film");
        let s_after = tr_clean(i18n, "The finished picture");
        ui.add_enabled_ui(!is_double, |ui| {
            segmented_pills(
                ui,
                palette,
                "crop_dual_stage",
                &mut state.stage,
                &[
                    (CropTargetStage::BeforeFilm, &s_before),
                    (CropTargetStage::FinishedPicture, &s_after),
                ],
                None,
                26.0,
            );
        });

        ui.add_space(5.0);
        let film_gate_mode = state.stage == CropTargetStage::BeforeFilm && edit.film_edge.active;
        if film_gate_mode {
            ui.colored_label(
                to_color32(palette.accent),
                tr_clean(i18n,
                    "Film edge on: place the picture under the film's gate. Straighten and perspective still apply.",
                ),
            );
        }

        let crop_ro: &CropState = match state.stage {
            CropTargetStage::BeforeFilm => &edit.crop,
            CropTargetStage::FinishedPicture => &edit.print_crop,
        };
        let readout = match state.stage {
            CropTargetStage::BeforeFilm if native_w == 0 || native_h == 0 => String::new(),
            CropTargetStage::BeforeFilm => {
                let cw = ((native_w as f32) * crop_ro.crop_w).round().max(64.0) as u32;
                let ch = ((native_h as f32) * crop_ro.crop_h).round().max(64.0) as u32;
                let mp = (cw as f64) * (ch as f64) / 1_000_000.0;
                format!("{cw} × {ch} px · {mp:.1} MP")
            }
            CropTargetStage::FinishedPicture => {
                let area_pct = (crop_ro.crop_w * crop_ro.crop_h * 100.0)
                    .round()
                    .clamp(1.0, 100.0) as i32;
                format!("{area_pct}% · {}", tr_clean(i18n, "The finished picture"))
            }
        };
        ui.label(
            egui::RichText::new(readout)
                .font(ui_font(11.5, Weight::Medium))
                .color(to_color32(palette.secondary_text)),
        );
    });

    ui.add_space(6.0);

    let crop: &mut CropState = match state.stage {
        CropTargetStage::BeforeFilm => &mut edit.crop,
        CropTargetStage::FinishedPicture => &mut edit.print_crop,
    };

    // 3. Aspect Ratio Card + Orientation (Strictly ZERO Auto-Crop button!)
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.strong(tr_clean(i18n, "Aspect ratio"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if studio_pill(
                    ui,
                    palette,
                    "crop_orient_land",
                    &tr_clean(i18n, "Landscape"),
                    !state.portrait_aspect,
                    false,
                    true,
                )
                .clicked()
                {
                    state.portrait_aspect = false;
                    let p = crop.aspect_preset.clone();
                    apply_aspect_preset(crop, &p, state.portrait_aspect, native_w, native_h);
                    changed = true;
                }
                if studio_pill(
                    ui,
                    palette,
                    "crop_orient_port",
                    &tr_clean(i18n, "Portrait"),
                    state.portrait_aspect,
                    false,
                    true,
                )
                .clicked()
                {
                    state.portrait_aspect = true;
                    let p = crop.aspect_preset.clone();
                    apply_aspect_preset(crop, &p, state.portrait_aspect, native_w, native_h);
                    changed = true;
                }
            });
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for (preset, disp) in [
                (
                    "Original",
                    tr_quad(
                        i18n,
                        "Original ratio",
                        "Original",
                        "原始比例",
                        "原始比例",
                        "元の比率",
                    ),
                ),
                (
                    "Freeform",
                    tr_quad(
                        i18n,
                        "Freeform",
                        "Freeform",
                        "自由裁切",
                        "自由裁切",
                        "自由比率",
                    ),
                ),
                (
                    "Square",
                    tr_quad(
                        i18n,
                        "Square {a ratio}",
                        "Square",
                        "1:1 方形",
                        "1:1 方形",
                        "正方形",
                    ),
                ),
                ("16:9", "16:9".to_owned()),
                ("5:4", "5:4".to_owned()),
                ("7:5", "7:5".to_owned()),
                ("4:3", "4:3".to_owned()),
                ("3:2", "3:2".to_owned()),
            ] {
                let picked = crop.aspect_preset == preset;
                if studio_pill(
                    ui,
                    palette,
                    ("crop_ratio", preset),
                    &disp,
                    picked,
                    false,
                    true,
                )
                .clicked()
                {
                    crop.aspect_preset = preset.to_owned();
                    crop.aspect_locked = preset != "Freeform";
                    apply_aspect_preset(crop, preset, state.portrait_aspect, native_w, native_h);
                    changed = true;
                }
            }
        });
    });

    ui.add_space(6.0);

    // 4. Straighten (`-45.0..+45.0°`) + Rotate Left/Right 90° + Flip H/V Card
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.strong(tr_clean(i18n, "Rotate & Flip"));
        ui.add_space(3.0);
        changed |= studio_slider(
            ui,
            palette,
            "crop_straighten",
            &mut crop.rotation_deg,
            SliderSpec::new(&tr_clean(i18n, "Straighten"), -45.0, 45.0, 0.0)
                .decimals(1)
                .suffix("°")
                .show_plus(true),
        );

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            if studio_pill(
                ui,
                palette,
                "crop_rot_ccw",
                &tr_clean(i18n, "Rotate Left"),
                false,
                false,
                true,
            )
            .clicked()
            {
                crop.quarter_turns = (crop.quarter_turns + 1) % 4;
                changed = true;
            }
            if studio_pill(
                ui,
                palette,
                "crop_rot_cw",
                &tr_clean(i18n, "Rotate Right"),
                false,
                false,
                true,
            )
            .clicked()
            {
                crop.quarter_turns = (crop.quarter_turns + 3) % 4;
                changed = true;
            }
            if studio_pill(
                ui,
                palette,
                "crop_flip_h",
                &tr_clean(i18n, "Flip Horizontally"),
                crop.flip_h,
                false,
                true,
            )
            .clicked()
            {
                crop.flip_h = !crop.flip_h;
                changed = true;
            }
            let fv_lbl = tr_quad(
                i18n,
                "Flip Vertically",
                "Flip Vertically",
                "垂直翻转",
                "垂直翻轉",
                "上下反転",
            );
            if studio_pill(
                ui,
                palette,
                "crop_flip_v",
                &fv_lbl,
                crop.flip_v,
                false,
                true,
            )
            .clicked()
            {
                crop.flip_v = !crop.flip_v;
                changed = true;
            }
        });
    });

    // 5. Perspective Keystone (`-100..+100` matching `PerspectiveKeystone`) + Homography `Guides`
    if state.stage == CropTargetStage::BeforeFilm {
        ui.add_space(6.0);
        studio_inspector_card_frame(palette).show(ui, |ui| {
            ui.strong(tr_clean(i18n, "Perspective"));
            if !is_raw {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "RAW files only."))
                        .size(10.5)
                        .color(to_color32(palette.dim)),
                );
            }
            changed |= studio_slider(
                ui,
                palette,
                "crop_k_vert",
                &mut crop.perspective.vertical,
                SliderSpec::new(&tr_clean(i18n, "Vertical {perspective}"), -100.0, 100.0, 0.0)
                    .decimals(0)
                    .show_plus(true)
                    .enabled(is_raw),
            );
            changed |= studio_slider(
                ui,
                palette,
                "crop_k_horz",
                &mut crop.perspective.horizontal,
                SliderSpec::new(&tr_clean(i18n, "Horizontal {perspective}"), -100.0, 100.0, 0.0)
                    .decimals(0)
                    .show_plus(true)
                    .enabled(is_raw),
            );
            changed |= studio_slider(
                ui,
                palette,
                "crop_k_aspect",
                &mut crop.perspective.aspect,
                SliderSpec::new(
                    &tr_quad(
                        i18n,
                        "Aspect {perspective}",
                        "Aspect",
                        "纵横比",
                        "縱橫比",
                        "アスペクト",
                    ),
                    -100.0,
                    100.0,
                    0.0,
                )
                .decimals(0)
                .show_plus(true)
                .enabled(is_raw),
            );

            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Guides"))
                    .size(11.0)
                    .color(to_color32(palette.dim)),
            );
            let g_off = tr_clean(i18n, "Off");
            let g_hor = tr_clean(i18n, "Horizontals {guides}");
            let g_ver = tr_clean(i18n, "Verticals {guides}");
            let g_rec = tr_clean(i18n, "Rectangle {guides}");
            choice_chips(
                ui,
                palette,
                "crop_keystone_guides",
                &mut state.guide_mode,
                &[
                    (KeystoneGuideMode::Off, g_off.as_str()),
                    (KeystoneGuideMode::Horizontals, g_hor.as_str()),
                    (KeystoneGuideMode::Verticals, g_ver.as_str()),
                    (KeystoneGuideMode::Rectangle, g_rec.as_str()),
                ],
            );

            if state.guide_mode != KeystoneGuideMode::Off {
                ui.add_space(4.0);
                if studio_pill(
                    ui,
                    palette,
                    "crop_apply_homography",
                    &tr_clean(i18n, "Apply {the guides}"),
                    false,
                    true,
                    true,
                )
                .clicked()
                {
                    solve_keystone_from_guides(crop, state);
                    state.guide_mode = KeystoneGuideMode::Off;
                    changed = true;
                }
            }
        });
    }

    (changed, action)
}

pub fn solve_keystone_from_guides(crop: &mut CropState, state: &CropUiState) {
    let p = &state.guide_points;
    match state.guide_mode {
        KeystoneGuideMode::Horizontals => {
            let slope_top = (p[1][1] - p[0][1]) / (p[1][0] - p[0][0]).max(0.05);
            let slope_bot = (p[2][1] - p[3][1]) / (p[2][0] - p[3][0]).max(0.05);
            crop.rotation_deg =
                (-0.5 * (slope_top + slope_bot).atan().to_degrees()).clamp(-45.0, 45.0);
            crop.perspective.horizontal = ((slope_top - slope_bot) * 75.0).clamp(-100.0, 100.0);
        }
        KeystoneGuideMode::Verticals => {
            let dx_left = p[3][0] - p[0][0];
            let dx_right = p[2][0] - p[1][0];
            crop.perspective.vertical = ((dx_left - dx_right) * 90.0).clamp(-100.0, 100.0);
        }
        KeystoneGuideMode::Rectangle => {
            let dx_left = p[3][0] - p[0][0];
            let dx_right = p[2][0] - p[1][0];
            let dy_top = p[1][1] - p[0][1];
            crop.perspective.vertical = ((dx_left - dx_right) * 85.0).clamp(-100.0, 100.0);
            crop.rotation_deg =
                (-dy_top.atan2((p[1][0] - p[0][0]).max(0.05)).to_degrees()).clamp(-45.0, 45.0);
        }
        KeystoneGuideMode::Off => {}
    }
}

fn apply_aspect_preset(
    crop: &mut CropState,
    preset: &str,
    portrait: bool,
    native_w: u32,
    native_h: u32,
) {
    if native_w == 0 || native_h == 0 { return; }
    let img_ratio = native_w as f32 / native_h as f32;
    let target_ratio = match preset {
        "Original" => img_ratio,
        "Square" => 1.0,
        "16:9" => 16.0 / 9.0,
        "5:4" => 5.0 / 4.0,
        "7:5" => 7.5 / 5.0,
        "4:3" => 4.0 / 3.0,
        "3:2" => 3.0 / 2.0,
        _ => return,
    };
    let target_ratio = if preset == "7:5" { 7.0 / 5.0 } else { target_ratio };
    let r = if portrait && target_ratio > 1.0 {
        1.0 / target_ratio
    } else if !portrait && target_ratio < 1.0 && preset != "Original" {
        1.0 / target_ratio
    } else {
        target_ratio
    };

    let norm_r = r / img_ratio;
    let (cw, ch) = if norm_r >= 1.0 {
        (0.92, (0.92 / norm_r).clamp(0.1, 0.92))
    } else {
        ((0.92 * norm_r).clamp(0.1, 0.92), 0.92)
    };
    crop.crop_w = cw;
    crop.crop_h = ch;
    crop.crop_x = (1.0 - cw) * 0.5;
    crop.crop_y = (1.0 - ch) * 0.5;
}
