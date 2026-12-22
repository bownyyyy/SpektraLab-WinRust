//! Comprehensive Headless Studio UI, Shortcut, Localization & DX12 Screenshot Test Suite (`crates/spk-app`).

use std::sync::Arc;

use egui::{Event, Key, Modifiers, Pos2, RawInput, Rect, Vec2};
use spk_app::canvas::MaskOverlayMode;
use spk_app::shortcuts::{collect_shortcut_actions, StudioShortcutAction};
use spk_app::views::crop::{
    solve_keystone_from_guides, CropTargetStage, CropUiState, KeystoneGuideMode,
};
use spk_app::views::develop::DevelopStep;
use spk_app::views::export::ExportModeTab;
use spk_app::views::library::LibraryNavTab;
use spk_app::views::presets::apply_partial_clipboard;
use spk_app::views::settings::SettingsTab;
use spk_app::widgets::colour_wheels::{unwarped_hue_deg, warped_ring_angle_deg};
use spk_app::widgets::layers_panel::{ActiveCanvasTool, SelectedLayerRow};
use spk_app::{
    apply_studio_palette, capture_studio_screenshots, configure_windows_fonts, to_color32,
    ActiveCover, SpektraLabShell, StudioMode,
};
use spk_contracts::i18n::Language;
use spk_contracts::model::{
    AdjustTool, ClipboardGroup, ColourLabel, CropState, ExportColour, ExportFormat, ExportRecipe,
    FrameEdit, Layer2Params, LightTableSize, MaskLayer, MaskMadeOn, MaskStage, PrintPaper,
    WatermarkAnchor, WatermarkFill, WatermarkPlacement, WatermarkStage,
};
use spk_contracts::theme::{AppearanceTheme, StudioPalette};
use spk_engine::StubDarkroomEngine;
use spk_grading::{StubGradingPipeline, StubMaskDetector};
use spk_io::StubRawIoService;
use spk_storage::StubStorageService;
use uuid::Uuid;

fn run_headless_frame(ctx: &egui::Context, shell: &mut SpektraLabShell, size: Vec2) -> usize {
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| {
        shell.render_studio_ui(ui, None);
    });
    let prims = ctx.tessellate(out.shapes, out.pixels_per_point);
    out.textures_delta.clear();
    prims
        .iter()
        .map(|p| match &p.primitive {
            egui::epaint::Primitive::Mesh(m) => m.vertices.len(),
            _ => 0,
        })
        .sum()
}

fn eval_key_shortcut(
    key: Key,
    modifiers: Modifiers,
    typing: bool,
    watermark_selected: bool,
    in_light_table: bool,
) -> Vec<StudioShortcutAction> {
    let ctx = egui::Context::default();
    let raw = RawInput {
        events: vec![Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }],
        ..Default::default()
    };
    let mut actions = Vec::new();
    let mut out = ctx.run_ui(raw, |ui| {
        actions = collect_shortcut_actions(ui.ctx(), Some(typing), watermark_selected, in_light_table);
    });
    out.textures_delta.clear();
    actions
}

fn make_test_mask(name: &str, stage: MaskStage) -> MaskLayer {
    MaskLayer {
        id: Uuid::new_v4(),
        name: name.to_owned(),
        stage,
        enabled: true,
        inverted: false,
        opacity: 1.0,
        feather: 0.0,
        made_on: MaskMadeOn::default(),
        parts: Vec::new(),
        scene_exposure_ev: 0.0,
        scene_temperature: 0.0,
        scene_tint: 0.0,
        finished_adjustments: Layer2Params::default(),
    }
}

#[test]
fn shell_with_services_and_studio_palette_invariants() {
    let shell = SpektraLabShell::with_services(
        Arc::new(StubDarkroomEngine::new()),
        Arc::new(StubRawIoService::new()),
        Arc::new(StubGradingPipeline::new()),
        Arc::new(StubMaskDetector),
        Arc::new(StubStorageService::new()),
    )
    .expect("with_services succeeds");

    // Catalog & supporter bundle counts
    assert_eq!(shell.catalog.filming_stocks().count(), 121);
    assert_eq!(shell.catalog.printing_stocks().count(), 9);
    assert_eq!(shell.overscan_catalog.formats.len(), 16);
    assert!(!shell.supporters.is_empty());

    // Selection fill MUST ALWAYS be `#FFFFFF` (`palette.selection`), NEVER `#E1A95F` (`palette.accent`)!
    let ctx = egui::Context::default();
    apply_studio_palette(&ctx, &StudioPalette::DARK);
    let vis = ctx.style_of(egui::Theme::Dark).visuals.clone();
    assert_eq!(vis.selection.bg_fill, egui::Color32::from_rgb(0xFF, 0xFF, 0xFF));
    assert_ne!(vis.selection.bg_fill, to_color32(StudioPalette::DARK.accent));
    assert_eq!(vis.selection.stroke.color, to_color32(StudioPalette::DARK.on_selection));

    apply_studio_palette(&ctx, &StudioPalette::LIGHT);
    let light_vis = ctx.style_of(egui::Theme::Light).visuals.clone();
    assert_eq!(light_vis.panel_fill, to_color32(StudioPalette::LIGHT.panel));
}

#[test]
fn all_four_languages_and_all_surfaces_tessellate_cleanly() {
    let ctx = egui::Context::default();
    configure_windows_fonts(&ctx);
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    apply_studio_palette(&ctx, &shell.palette);

    for lang in Language::ALL {
        shell.i18n.set_language(lang);
        assert_eq!(shell.i18n.language(), lang);

        // 1. Develop: Film & Paper + Format (with Film Edge & Date Back enabled)
        shell.active_cover = ActiveCover::None;
        shell.mode = StudioMode::Develop;
        shell.develop_ui.step = DevelopStep::FilmAndPaper;
        shell.develop_ui.paper_open = true;
        shell.develop_ui.decode_curve_open = true;
        shell.develop_ui.hdr_open = true;
        assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 20);

        let cur_id = shell.active_image_id();
        if let Some(ed) = shell.edits_by_id.get_mut(&cur_id) {
            ed.film_edge.active = true;
            ed.date_back.active = true;
        }
        shell.develop_ui.step = DevelopStep::Format;
        assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 20);

        // 2. Edit: open ALL 12 reorderable sections simultaneously
        shell.mode = StudioMode::Edit;
        for tool in AdjustTool::DEFAULT_ORDER {
            shell.edit_ui.layout.open.insert(tool);
        }
        assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 25);

        // 3. Library: all 3 navigator tabs (`Library`, `Filters`, `Info`)
        shell.mode = StudioMode::Library;
        for nav in [LibraryNavTab::Library, LibraryNavTab::Filters, LibraryNavTab::Info] {
            shell.lib_tab = nav;
            assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 15);
        }

        // 4. Inline Crop Inspector (`BeforeFilm` & `FinishedPicture`) + Right Floating Browser
        shell.mode = StudioMode::Develop;
        shell.crop_active = true;
        shell.right_browser_open = true;
        shell.crop_ui.stage = CropTargetStage::BeforeFilm;
        assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 20);
        shell.crop_ui.stage = CropTargetStage::FinishedPicture;
        assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 20);
        shell.crop_active = false;
        shell.right_browser_open = false;

        // 5. All Full-Window Covers & Sheets (`Migration`, `LightTable`, `Import`, `Export`, `History`, `PresetsAndLuts`, `Settings`)
        for cover in [
            ActiveCover::Migration,
            ActiveCover::LightTable,
            ActiveCover::Import,
            ActiveCover::Export,
            ActiveCover::History,
            ActiveCover::PresetsAndLuts,
            ActiveCover::Settings,
        ] {
            shell.active_cover = cover;
            if cover == ActiveCover::Export {
                shell.export_ui.mode = ExportModeTab::File;
                assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 15);
                shell.export_ui.mode = ExportModeTab::PrintLayout;
                assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 15);
            } else if cover == ActiveCover::Settings {
                for tab in SettingsTab::ALL {
                    shell.settings_ui.tab = tab;
                    assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 10);
                }
            } else {
                assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 10);
            }
        }
    }
}

#[test]
fn plain_key_shortcuts_strictly_suppressed_while_typing() {
    for (key, expected) in [
        (Key::G, StudioShortcutAction::ToggleFullGrid),
        (Key::C, StudioShortcutAction::ToggleCrop),
        (Key::P, StudioShortcutAction::OpenLightTable),
        (Key::Y, StudioShortcutAction::ToggleCompareSplit),
        (Key::Backslash, StudioShortcutAction::ToggleCompareSplit),
        (Key::Space, StudioShortcutAction::ToggleSpaceOriginal),
        (Key::M, StudioShortcutAction::ToggleMaskOverlay),
        (Key::B, StudioShortcutAction::PickBrushTool),
        (Key::E, StudioShortcutAction::PickEraserTool),
        (Key::OpenBracket, StudioShortcutAction::BrushSmaller),
        (Key::CloseBracket, StudioShortcutAction::BrushLarger),
        (Key::Num5, StudioShortcutAction::SetRating(5)),
        (Key::Minus, StudioShortcutAction::SetColorRed),
        (Key::ArrowRight, StudioShortcutAction::NextPhoto),
        (Key::ArrowDown, StudioShortcutAction::NextLayer),
    ] {
        let fired = eval_key_shortcut(key, Modifiers::NONE, false, false, false);
        assert!(
            fired.contains(&expected),
            "Expected {expected:?} for {key:?} when not typing, got {fired:?}"
        );

        let suppressed = eval_key_shortcut(key, Modifiers::NONE, true, false, false);
        assert!(
            suppressed.is_empty(),
            "Plain key {key:?} MUST be suppressed while typing, but produced {suppressed:?}"
        );
    }

    // `Alt+M` (`ToggleMaskAlone`) also suppressed while typing
    assert_eq!(
        eval_key_shortcut(Key::M, Modifiers::ALT, false, false, false),
        vec![StudioShortcutAction::ToggleMaskAlone]
    );
    assert!(eval_key_shortcut(Key::M, Modifiers::ALT, true, false, false).is_empty());

    // `Escape` STILL works while typing so user can surrender focus / dismiss covers!
    assert_eq!(
        eval_key_shortcut(Key::Escape, Modifiers::NONE, true, false, false),
        vec![StudioShortcutAction::Escape]
    );
}

#[test]
fn watermark_arrow_nudge_1px_and_10px_vs_photo_layer_stepping() {
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");

    let id = shell.active_image_id();
    shell
        .edits_by_id
        .get_mut(&id)
        .unwrap()
        .watermarks
        .push(WatermarkPlacement {
            id: Uuid::new_v4(),
            enabled: true,
            stage: WatermarkStage::Full,
            anchor: WatermarkAnchor::BottomRight,
            offset_x: 0.0,
            offset_y: 0.0,
            scale: 0.12,
            opacity: 0.85,
            fill: WatermarkFill::Text {
                content: spk_contracts::identity::WATERMARK.to_owned(),
                font_family: "Segoe UI".to_owned(),
                bold: true,
                colour_rgba: [255, 255, 255, 255],
            },
        });

    // When Film row is selected, Right Arrow steps to the next photo
    shell.selected_layer = SelectedLayerRow::Film;
    let act_film = eval_key_shortcut(Key::ArrowRight, Modifiers::NONE, false, false, false);
    assert_eq!(act_film, vec![StudioShortcutAction::NextPhoto]);
    shell.apply_shortcut_actions(&ctx, &act_film);
    assert_eq!(shell.primary_photo_idx, 1);

    // Step back to photo 0 and select Watermark(0): plain Arrow nudges 1.0 px, Shift+Arrow nudges 10.0 px!
    shell.primary_photo_idx = 0;
    shell.selected_layer = SelectedLayerRow::Watermark(0);

    let nudge_1 = eval_key_shortcut(Key::ArrowRight, Modifiers::NONE, false, true, false);
    assert_eq!(nudge_1, vec![StudioShortcutAction::NudgeWatermark { dx: 1.0, dy: 0.0 }]);
    shell.apply_shortcut_actions(&ctx, &nudge_1);

    let nudge_10 = eval_key_shortcut(Key::ArrowUp, Modifiers::SHIFT, false, true, false);
    assert_eq!(nudge_10, vec![StudioShortcutAction::NudgeWatermark { dx: 0.0, dy: -10.0 }]);
    shell.apply_shortcut_actions(&ctx, &nudge_10);

    let wm = &shell.active_edit().watermarks[0];
    assert!((wm.offset_x - 1.0).abs() < 1e-5);
    assert!((wm.offset_y - (-10.0)).abs() < 1e-5);
    assert_eq!(shell.primary_photo_idx, 0, "Watermark arrow nudge must NOT step photo");
}

#[test]
fn colour_wheels_piecewise_hue_warp_roundtrip() {
    // Capture One piecewise hue warp landmarks:
    // Red 0° -> 0° (right), Green 120° -> 90° (12 o'clock top!), Cyan 180° -> 180° (left), Blue 240° -> 240°
    assert!((warped_ring_angle_deg(0.0) - 0.0).abs() < 1e-4);
    assert!((warped_ring_angle_deg(120.0) - 90.0).abs() < 1e-4);
    assert!((warped_ring_angle_deg(180.0) - 180.0).abs() < 1e-4);
    assert!((warped_ring_angle_deg(240.0) - 240.0).abs() < 1e-4);

    for deg in (0..360).step_by(7) {
        let h = deg as f32;
        let ring = warped_ring_angle_deg(h);
        let back = unwarped_hue_deg(ring);
        assert!(
            (back - h).abs() < 1e-3,
            "Hue warp roundtrip mismatch at {h}°: ring={ring}°, back={back}°"
        );
    }
}

#[test]
fn undo_redo_and_history_jump_preserve_forward_tail() {
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    let id = shell.active_image_id();

    shell.edits_by_id.get_mut(&id).unwrap().exposure_compensation_ev = 1.0;
    shell.record_history_step("Film Exposure +1.0 EV", "Develop");

    shell.edits_by_id.get_mut(&id).unwrap().adjustments.contrast = 25.0;
    shell.record_history_step("Contrast +25", "Edit");

    shell.edits_by_id.get_mut(&id).unwrap().adjustments.saturation = -15.0;
    shell.record_history_step("Saturation -15", "Edit");

    assert_eq!(shell.timelines[&id].entries.len(), 4);
    assert_eq!(shell.timelines[&id].cursor, 3);

    // Undo twice -> cursor at 1 (`+1.0 EV`, contrast `0.0`), forward redo tail STILL has 4 entries!
    shell.apply_shortcut_actions(&ctx, &[StudioShortcutAction::Undo, StudioShortcutAction::Undo]);
    assert_eq!(shell.timelines[&id].cursor, 1);
    assert_eq!(shell.timelines[&id].entries.len(), 4);
    assert!((shell.active_edit().exposure_compensation_ev - 1.0).abs() < 1e-4);
    assert!((shell.active_edit().adjustments.contrast - 0.0).abs() < 1e-4);

    // Redo once -> cursor at 2 (`Contrast +25`)
    shell.apply_shortcut_actions(&ctx, &[StudioShortcutAction::Redo]);
    assert_eq!(shell.timelines[&id].cursor, 2);
    assert!((shell.active_edit().adjustments.contrast - 25.0).abs() < 1e-4);
}

#[test]
fn partial_clipboard_never_overwrites_masks_or_crop() {
    let mut src = FrameEdit::default();
    src.film_stock = "cinestill_800t".to_owned();
    src.exposure_compensation_ev = 1.75;
    src.crop.crop_w = 0.5;
    src.masks.push(make_test_mask("Source Mask", MaskStage::Finished));

    let mut dst = FrameEdit::default();
    dst.film_stock = "kodak_portra_400".to_owned();
    dst.crop.crop_w = 0.88;
    dst.masks
        .push(make_test_mask("Target Preserved Mask", MaskStage::Scene));

    let groups = ClipboardGroup::default_selection();
    apply_partial_clipboard(&src, &mut dst, &groups);

    assert_eq!(dst.film_stock, "cinestill_800t");
    assert!((dst.exposure_compensation_ev - 1.75).abs() < 1e-5);
    assert!((dst.crop.crop_w - 0.88).abs() < 1e-5);
    assert_eq!(dst.masks.len(), 1);
    assert_eq!(dst.masks[0].name, "Target Preserved Mask");
}

#[test]
fn export_recipes_print_papers_and_keystone_solver_invariants() {
    assert_eq!(ExportRecipe::built_in().len(), 5);
    assert_eq!(PrintPaper::ALL.len(), 13);

    let mut r_jpeg_prophoto = ExportRecipe::default();
    r_jpeg_prophoto.format = ExportFormat::JPEG;
    r_jpeg_prophoto.colour = ExportColour::ProPhoto;
    assert_eq!(r_jpeg_prophoto.format.bit_depth(), 8);

    let mut r_tiff_prophoto = ExportRecipe::default();
    r_tiff_prophoto.format = ExportFormat::TIFF;
    r_tiff_prophoto.colour = ExportColour::ProPhoto;
    assert_eq!(r_tiff_prophoto.format.bit_depth(), 16);

    // Converging vertical trapezoid -> non-zero vertical perspective correction
    let mut crop = CropState::default();
    let mut crop_ui = CropUiState {
        guide_mode: KeystoneGuideMode::Rectangle,
        guide_points: [[0.26, 0.20], [0.74, 0.20], [0.82, 0.85], [0.18, 0.85]],
        ..Default::default()
    };
    solve_keystone_from_guides(&mut crop, &crop_ui);
    assert!(
        crop.perspective.vertical.abs() > 1.0,
        "Expected vertical keystone angle, got {}",
        crop.perspective.vertical
    );
    crop_ui.guide_mode = KeystoneGuideMode::Off;
    let _ = crop_ui;
}

#[test]
fn light_table_modes_ratings_labels_and_mask_overlays_work() {
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");

    shell.apply_shortcut_actions(
        &ctx,
        &[
            StudioShortcutAction::SetRating(4),
            StudioShortcutAction::SetColorYellow,
            StudioShortcutAction::ToggleMaskOverlay,
        ],
    );
    assert_eq!(shell.records[0].rating, 4);
    assert_eq!(shell.records[0].color_label, ColourLabel::Yellow);
    assert_eq!(shell.mask_overlay, MaskOverlayMode::Rubylith);

    shell.apply_shortcut_actions(&ctx, &[StudioShortcutAction::ToggleMaskAlone]);
    assert_eq!(shell.mask_overlay, MaskOverlayMode::MaskAlone);

    let r0 = shell.tool_cfg.brush_radius;
    shell.apply_shortcut_actions(
        &ctx,
        &[StudioShortcutAction::PickBrushTool, StudioShortcutAction::BrushLarger],
    );
    assert_eq!(shell.active_tool, ActiveCanvasTool::Brush);
    assert!(shell.tool_cfg.brush_radius > r0);

    shell.light_table_ui.ensure_populated(&shell.records);
    assert_eq!(shell.light_table_ui.model.surface_size, LightTableSize::A4);
    assert_eq!(shell.light_table_ui.pad_dimensions_mm(), (297.0, 210.0));
    shell.light_table_ui.arrange_random(true);
    assert_eq!(shell.light_table_ui.model.items.len(), 6);

    shell.settings_ui.theme = AppearanceTheme::Light;
    assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1280.0, 800.0)) > 10);
    assert_eq!(shell.palette, StudioPalette::LIGHT);
}

#[test]
fn automated_dx12_1440x900_screenshots_render_valid_non_blank_pngs() {
    let tmp = std::env::temp_dir().join(format!("spklab_ui_shots_{}", Uuid::new_v4()));
    let paths = capture_studio_screenshots(&tmp).expect("DX12 screenshot capture succeeds");
    assert_eq!(paths.len(), 5);

    for p in &paths {
        let img = image::open(p).expect("valid PNG").to_rgba8();
        assert_eq!(img.dimensions(), (1440, 900));
        let unique_samples: std::collections::HashSet<[u8; 4]> =
            img.pixels().step_by(97).map(|px| px.0).collect();
        assert!(
            unique_samples.len() > 64,
            "Screenshot {} had unexpectedly low color diversity ({})",
            p.display(),
            unique_samples.len()
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn cube_3d_lut_parser_and_129_resample_and_superwhite_residual() {
    use spk_app::views::presets::{parse_cube_lut_str, sample_cube_lut_trilinear};
    use spk_contracts::model::{CubeLutData, LutEncoding};

    // 1. Parse standard 2^3 `.cube` with TITLE, comments, DOMAIN_MIN, DOMAIN_MAX, and warm tint
    let cube_txt = "\
# Iridas .cube test file
TITLE \"Warm Amber 2x2x2\"
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
LUT_3D_SIZE 2 # inline comment
0.05 0.02 0.00
0.95 0.05 0.00
0.05 0.92 0.00
0.95 0.95 0.00
0.05 0.02 0.85
0.95 0.05 0.85
0.05 0.92 0.85
1.00 0.96 0.88
";
    let (title, lut) =
        parse_cube_lut_str(cube_txt, "Fallback", LutEncoding::SRgb).expect("parse 2^3 .cube");
    assert_eq!(title, "Warm Amber 2x2x2");
    assert_eq!(lut.size, 2);
    assert_eq!(lut.values_rgb.len(), 2 * 2 * 2 * 3);

    // Super-white residual preservation: input `e = [1.35, 1.0, 1.0]` -> `lookup([1,1,1]) + [0.35, 0, 0]`!
    let hi = sample_cube_lut_trilinear(&lut, [1.35, 1.0, 1.0]);
    assert!((hi[0] - 1.35).abs() < 1e-5);
    assert!((hi[1] - 0.96).abs() < 1e-5);
    assert!((hi[2] - 0.88).abs() < 1e-5);

    // 2. Parse large `66^3` (`66..=129`) `.cube` and verify trilinear resample onto `65^3` (`CubeLutData::MAX_SIZE`)
    let mut big = String::from("TITLE \"Large 66 Cube\"\nLUT_3D_SIZE 66\n");
    for b in 0..66 {
        let bf = (b as f32) / 65.0;
        for g in 0..66 {
            let gf = (g as f32) / 65.0;
            for r in 0..66 {
                let rf = (r as f32) / 65.0;
                use std::fmt::Write;
                let _ = writeln!(&mut big, "{rf:.4} {gf:.4} {bf:.4}");
            }
        }
    }
    let (big_title, big_lut) =
        parse_cube_lut_str(&big, "Big", LutEncoding::DisplayP3).expect("parse 66^3 .cube");
    assert_eq!(big_title, "Large 66 Cube");
    assert_eq!(big_lut.size, CubeLutData::MAX_SIZE);
    let mid = sample_cube_lut_trilinear(&big_lut, [0.5, 0.25, 0.75]);
    assert!((mid[0] - 0.5).abs() < 1e-3);
    assert!((mid[1] - 0.25).abs() < 1e-3);
    assert!((mid[2] - 0.75).abs() < 1e-3);
}

#[test]
fn live_preview_evaluates_layer2_hsl_and_3d_lut_and_bypasses_lut_on_hdr() {
    use spk_app::sample_photo::evaluate_studio_preview_with_lut;
    use spk_app::views::presets::parse_cube_lut_str;
    use spk_contracts::model::{Lut3dRef, LutEncoding};

    let shell = SpektraLabShell::bootstrap().expect("bootstrap");
    // Two pixels: saturated Red `[0.75, 0.12, 0.10]` and neutral Grey `[0.25, 0.25, 0.25]`
    let pixels = vec![[0.75f32, 0.12, 0.10], [0.25, 0.25, 0.25]];

    let mut base_edit = FrameEdit::default();
    base_edit.set_applies_film(false);
    let base_ev =
        evaluate_studio_preview_with_lut(&pixels, 2, 1, &base_edit, &shell.catalog, None, None);

    // 1. Layer 2 HSL (`5c`): desaturating & shifting Red band (`hsl[0]`) changes Red pixel while keeping neutral Grey intact!
    let mut hsl_edit = base_edit.clone();
    hsl_edit.adjustments.hsl[0].hue = 85.0;
    hsl_edit.adjustments.hsl[0].saturation = -75.0;
    hsl_edit.adjustments.hsl[0].luminance = -40.0;
    let hsl_ev =
        evaluate_studio_preview_with_lut(&pixels, 2, 1, &hsl_edit, &shell.catalog, None, None);
    assert_ne!(
        &hsl_ev.developed_rgba8[0..3],
        &base_ev.developed_rgba8[0..3],
        "HSL band 0 must visibly grade saturated red pixel"
    );
    assert_eq!(
        &hsl_ev.developed_rgba8[4..7],
        &base_ev.developed_rgba8[4..7],
        "Zero-luma opponent HSL must leave neutral grey untouched"
    );

    // 2. Layer 2 3D LUT (`9`): channel-swapping LUT visibly changes output in SDR, and is bypassed when `Enable HDR` is on!
    let swap_cube = "\
TITLE \"Swap RB\"
LUT_3D_SIZE 2
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
";
    let (_, lut_data) =
        parse_cube_lut_str(swap_cube, "Swap", LutEncoding::SRgb).expect("swap cube");
    let mut lut_edit = base_edit.clone();
    lut_edit.adjustments.lut = Some(Lut3dRef {
        id: lut_data.id.clone(),
        name: "Swap RB".to_owned(),
        enabled: true,
        intensity: 100.0,
    });
    let lut_sdr = evaluate_studio_preview_with_lut(
        &pixels,
        2,
        1,
        &lut_edit,
        &shell.catalog,
        None,
        Some(&lut_data),
    );
    assert!(
        lut_sdr.developed_rgba8[2] > lut_sdr.developed_rgba8[0],
        "Swap RB LUT should flip R into B in SDR"
    );

    lut_edit.hdr.enable_hdr = true;
    let lut_hdr = evaluate_studio_preview_with_lut(
        &pixels,
        2,
        1,
        &lut_edit,
        &shell.catalog,
        None,
        Some(&lut_data),
    );
    assert_eq!(
        &lut_hdr.developed_rgba8[0..3],
        &base_ev.developed_rgba8[0..3],
        "3D LUT must be bypassed when Enable HDR is active"
    );
}

#[test]
fn toolbar_and_shortcut_reset_surface_preserve_crop_masks_repairs_watermarks() {
    use spk_app::toolbar::ToolbarEvent;
    use spk_contracts::model::{RepairItem, RepairKind};

    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    let id = shell.active_image_id();
    {
        let ed = shell.edits_by_id.get_mut(&id).unwrap();
        ed.exposure_compensation_ev = 2.2;
        ed.adjustments.contrast = 30.0;
        ed.negative_lens.diffusion_active = true;
        ed.crop.crop_w = 0.72;
        ed.print_crop.crop_h = 0.81;
        ed.masks.push(make_test_mask("Keep Mask", MaskStage::Scene));
        ed.repairs.push(RepairItem {
            id: Uuid::new_v4(),
            enabled: true,
            sensitivity: 50.0,
            kind: RepairKind::Dust {
                center: [0.5, 0.5],
                radius: 0.004,
                source_offset: [0.02, 0.0],
            },
        });
        ed.watermarks.push(WatermarkPlacement {
            id: Uuid::new_v4(),
            enabled: true,
            stage: WatermarkStage::Full,
            anchor: WatermarkAnchor::BottomLeft,
            offset_x: 4.0,
            offset_y: -4.0,
            scale: 0.1,
            opacity: 0.9,
            fill: WatermarkFill::Text {
                content: "KEEP".to_owned(),
                font_family: "Segoe UI".to_owned(),
                bold: false,
                colour_rgba: [255, 255, 255, 255],
            },
        });
    }

    // 1. Toolbar `ResetSurface` in `Develop` mode resets Develop params while preserving Edit, Crop, Masks, Repairs, Watermarks!
    shell.mode = StudioMode::Develop;
    shell.handle_toolbar_events(vec![ToolbarEvent::ResetSurface]);
    let after_dev = shell.active_edit();
    assert!((after_dev.exposure_compensation_ev - 0.0).abs() < 1e-5);
    assert!((after_dev.adjustments.contrast - 30.0).abs() < 1e-5);
    assert!((after_dev.crop.crop_w - 0.72).abs() < 1e-5);
    assert!((after_dev.print_crop.crop_h - 0.81).abs() < 1e-5);
    assert_eq!(after_dev.masks.len(), 1);
    assert_eq!(after_dev.repairs.len(), 1);
    assert_eq!(after_dev.watermarks.len(), 1);

    // 2. Toolbar `ResetSurface` in `Edit` mode resets BOTH `adjustments` and `negative_lens` while preserving Masks/Crop!
    shell.mode = StudioMode::Edit;
    shell.edits_by_id.get_mut(&id).unwrap().negative_lens.diffusion_active = true;
    shell.handle_toolbar_events(vec![ToolbarEvent::ResetSurface]);
    let after_edit = shell.active_edit();
    assert!((after_edit.adjustments.contrast - 0.0).abs() < 1e-5);
    assert!(!after_edit.negative_lens.diffusion_active);
    assert_eq!(after_edit.masks.len(), 1);
    assert_eq!(after_edit.repairs.len(), 1);
    assert_eq!(after_edit.watermarks.len(), 1);
}

#[test]
fn library_info_selected_index_and_sort_file_size_work() {
    use spk_app::toolbar::SortField;

    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    // Select All Images across sources by putting record 4 (`R0000412.DNG` `4128x6192` = 25.56 MP) into active source
    let active_src_id = shell.sources[shell.active_source_idx].id.clone();
    shell.records[4].source_id = active_src_id;

    shell.sort_field = SortField::FileSize;
    shell.sort_ascending = false;
    let desc = shell.visible_record_indices();
    assert_eq!(
        desc[0], 4,
        "Largest pixel/byte photo (4128x6192 > 6000x4000) should sort first when descending by FileSize"
    );

    // Select photo index 3 (`_DSC0052.NEF`) and verify `LibraryNavTab::Info` renders cleanly with `primary_photo_idx == 3`
    shell.primary_photo_idx = 3;
    shell.mode = StudioMode::Library;
    shell.lib_tab = LibraryNavTab::Info;
    let ctx = egui::Context::default();
    assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 100);
    assert_eq!(shell.primary_photo_idx, 3);
}

#[test]
fn repair_scratch_64_cap_and_ai_people_instances_and_combination_rename() {
    use spk_app::canvas::append_scratch_point;
    use spk_app::views::presets::PresetSheetTab;
    use spk_app::widgets::layers_panel::{add_ai_people_mask, show_dedicated_layer_page};
    use spk_contracts::model::{FoundMaskKind, MaskGeometry, RepairItem, RepairKind};
    use spk_contracts::traits::{
        FoundMaskBitmap, MaskDetector, MaskDetectorError, SourceRendition,
    };

    // 1. Scratch polyline sampling strictly enforces `<= 64` vertices (`RepairItem::MAX_SCRATCH_POINTS`)
    let mut pts = Vec::new();
    for i in 0..100 {
        let u = (i as f32) * 0.01;
        append_scratch_point(&mut pts, [u, u * 0.5]);
    }
    assert_eq!(pts.len(), RepairItem::MAX_SCRATCH_POINTS);

    // 2. `RepairPage` renders Scratch `Size` slider (`0.0005..0.02`, rest `0.0015`)
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    let id = shell.active_image_id();
    shell.edits_by_id.get_mut(&id).unwrap().repairs.push(RepairItem {
        id: Uuid::new_v4(),
        enabled: true,
        sensitivity: 50.0,
        kind: RepairKind::Scratch {
            points: pts,
            width: shell.tool_cfg.repair_scratch_width,
            source_offset: [0.02, 0.0],
        },
    });
    shell.selected_layer = SelectedLayerRow::Repair(0);
    shell.active_tool = ActiveCanvasTool::RepairScratch;
    let mut ed = shell.active_edit();
    let mut out = ctx.run_ui(RawInput::default(), |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            let _ = show_dedicated_layer_page(
                ui,
                &shell.palette,
                &shell.i18n,
                &mut ed,
                &mut shell.selected_layer,
                &mut shell.active_tool,
                &mut shell.tool_cfg,
            );
        });
    });
    out.textures_delta.clear();

    // 3. `PresetAndLutSheet` renders `Darkroom` group & inline `SavedCombination` `Rename`
    shell.active_cover = ActiveCover::PresetsAndLuts;
    shell.clipboard_ui.tab = PresetSheetTab::Combinations;
    shell.clipboard_ui.renaming_combination = Some((0, "Renamed Portra Gold".to_owned()));
    assert!(run_headless_frame(&ctx, &mut shell, Vec2::new(1440.0, 900.0)) > 100);

    // 4. Multi-person `MaskDetector` -> `All People` + `Person 1..N` (`FoundMaskKind::PersonInstance`)
    struct TwoPeopleDetector;
    impl MaskDetector for TwoPeopleDetector {
        fn find_subject(&self, s: &SourceRendition) -> Result<FoundMaskBitmap, MaskDetectorError> {
            Ok(FoundMaskBitmap {
                width: s.width,
                height: s.height,
                alpha_u8: vec![255; (s.width * s.height) as usize],
                detector_revision: "test-v1".to_owned(),
                instance_index: None,
            })
        }
        fn find_all_people(
            &self,
            s: &SourceRendition,
        ) -> Result<FoundMaskBitmap, MaskDetectorError> {
            self.find_subject(s)
        }
        fn find_person_instances(
            &self,
            s: &SourceRendition,
        ) -> Result<Vec<FoundMaskBitmap>, MaskDetectorError> {
            Ok(vec![
                FoundMaskBitmap {
                    width: s.width,
                    height: s.height,
                    alpha_u8: vec![200; (s.width * s.height) as usize],
                    detector_revision: "test-v1".to_owned(),
                    instance_index: Some(0),
                },
                FoundMaskBitmap {
                    width: s.width,
                    height: s.height,
                    alpha_u8: vec![180; (s.width * s.height) as usize],
                    detector_revision: "test-v1".to_owned(),
                    instance_index: Some(1),
                },
            ])
        }
    }

    let src = SourceRendition {
        frame_id: Uuid::new_v4(),
        width: 16,
        height: 16,
        srgb8_rgba: vec![128; 16 * 16 * 4],
        geometry_word: "default".to_owned(),
    };
    let mut mask_ed = FrameEdit::default();
    let idx_all = add_ai_people_mask(&mut mask_ed, false, &TwoPeopleDetector, &src, None)
        .expect("All People");
    let idx_p2 = add_ai_people_mask(&mut mask_ed, false, &TwoPeopleDetector, &src, Some(1))
        .expect("Person 2");
    assert_eq!(mask_ed.masks[idx_all].name, "People");
    assert!(matches!(
        mask_ed.masks[idx_all].parts[0].geometry,
        MaskGeometry::Found {
            kind: FoundMaskKind::AllPeople,
            ..
        }
    ));
    assert_eq!(mask_ed.masks[idx_p2].name, "Person 2");
    assert!(matches!(
        mask_ed.masks[idx_p2].parts[0].geometry,
        MaskGeometry::Found {
            kind: FoundMaskKind::PersonInstance(1),
            ..
        }
    ));
}

#[test]
fn leave_one_out_mac_facets_counts_across_all_five_dimensions() {
    use spk_app::views::library::compute_leave_one_out_facets;
    use spk_contracts::model::{FacetFilter, ImageRecord};

    let records = vec![
        ImageRecord {
            id: "f1".into(),
            source_id: "s".into(),
            variant_index: 1,
            file_name: "_DSC0001.NEF".into(),
            path: "E:/photos/_DSC0001.NEF".into(),
            rating: 5,
            color_label: ColourLabel::Red,
            capture_time_iso: None,
            camera_model: Some("Nikon Zf".into()),
            lens_model: Some("NIKKOR Z 50mm f/1.8 S".into()),
            trashed: false,
            offline: false,
            film_stock: "kodak_portra_400".into(),
            paper_stock: Some("kodak_portra_endura".into()),
        },
        ImageRecord {
            id: "f2".into(),
            source_id: "s".into(),
            variant_index: 1,
            file_name: "_DSC0002.NEF".into(),
            path: "E:/photos/_DSC0002.NEF".into(),
            rating: 5,
            color_label: ColourLabel::Green,
            capture_time_iso: None,
            camera_model: Some("Nikon Zf".into()),
            lens_model: Some("NIKKOR Z 50mm f/1.8 S".into()),
            trashed: false,
            offline: false,
            film_stock: "cinestill_800t".into(),
            paper_stock: Some("kodak_2383".into()),
        },
        ImageRecord {
            id: "f3".into(),
            source_id: "s".into(),
            variant_index: 1,
            file_name: "R0000101.DNG".into(),
            path: "E:/photos/R0000101.DNG".into(),
            rating: 3,
            color_label: ColourLabel::Red,
            capture_time_iso: None,
            camera_model: Some("Leica M11".into()),
            lens_model: Some("Summilux-M 35mm f/1.4".into()),
            trashed: false,
            offline: false,
            film_stock: "kodak_portra_400".into(),
            paper_stock: Some("kodak_portra_endura".into()),
        },
    ];

    // Filter by `min_rating = 5` AND `color_labels = [Red]`
    let filter = FacetFilter {
        text: String::new(),
        min_rating: 5,
        color_labels: vec![ColourLabel::Red],
        camera_models: Vec::new(),
        lens_models: Vec::new(),
        film_stocks: Vec::new(),
    };
    let counts = compute_leave_one_out_facets(&records, "col-all", &filter);

    // Leave-one-out on Colour Label ignores `color_labels` while respecting `min_rating = 5`,
    // so BOTH Red (f1) AND Green (f2) have count = 1!
    let red_cnt = counts
        .colour_counts
        .iter()
        .find(|(c, _)| *c == ColourLabel::Red)
        .map(|(_, n)| *n)
        .unwrap_or(0);
    let green_cnt = counts
        .colour_counts
        .iter()
        .find(|(c, _)| *c == ColourLabel::Green)
        .map(|(_, n)| *n)
        .unwrap_or(0);
    assert_eq!(red_cnt, 1);
    assert_eq!(green_cnt, 1, "Leave-one-out must keep sibling Green count non-zero");

    // Leave-one-out on Rating ignores `min_rating` while respecting `color_labels = [Red]`,
    // so `3★+` includes both f1 (5★ Red) and f3 (3★ Red) -> count = 2!
    assert_eq!(counts.min_rating_counts[3], 2);
    assert_eq!(counts.min_rating_counts[5], 1);
    assert!(!counts.lens_counts.is_empty(), "Lens facet counts must be populated");
}

#[test]
fn wire_schema_140_fields_and_develop_extra_wire_roundtrip() {
    use spk_app::gpu_pipeline::build_wire_map_from_edit_for_source;
    use spk_app::views::develop::PrintChainMode;
    use spk_contracts::wire::{validate_wire_delta, WIRE_SCHEMA_FIELDS};

    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    assert_eq!(WIRE_SCHEMA_FIELDS.len(), 140);

    let mut edit = FrameEdit::default();
    edit.effects.camera_filter = "w12".into();
    edit.digital_intermediate = true;
    edit.digital_intermediate_blue_compensation = true;
    edit.enlarger.contrast_mask_active = true;
    edit.enlarger.contrast_mask_core = 0.65;
    edit.enlarger.contrast_mask_scale = 2.5;
    edit.effects.grain_sublayers_active = true;
    edit.effects.halation_boost_ev = 1.25;
    edit.effects.halation_headroom_ev = 4.0;
    edit.effects.density_curve_gamma = 1.12;
    edit.film_edge.active = true;
    edit.film_edge.edge_text = "KODAK 400".into();
    edit.film_edge.carrier = "glass".into();
    edit.film_edge.falloff = 0.45;
    edit.film_edge.f_number = 5.6;
    edit.date_back.active = true;
    edit.date_back.style = "perfs".into();
    edit.date_back.placement = "rebate".into();
    edit.date_back.inset_x = 0.04;
    edit.date_back.inset_y = 0.03;
    edit.leak.kind = "band".into();
    edit.leak.rate = 0.35;
    edit.leak.front = 0.0;
    edit.decode.temperature_k = 22_500.0;
    edit.decode.ca_amount = 78.0;
    edit.negative_lens.diffusion_active = true;
    edit.negative_lens.diffusion_halo_warmth = 0.40;
    edit.negative_lens.diffusion_spatial_scale = 1.35;
    edit.negative_lens.aberrations_active = true;
    edit.negative_lens.lens_blur_um = 6.5;

    shell.develop_ui.print_chain = PrintChainMode::Print;

    let wire =
        build_wire_map_from_edit_for_source(&edit, 1920, 6000, 4000, Some(&shell.overscan_catalog));

    assert_eq!(
        wire.len(),
        WIRE_SCHEMA_FIELDS.len() + 1,
        "140 WIRE_SCHEMA_FIELDS + product_defaults flag must be present"
    );
    for spec in &WIRE_SCHEMA_FIELDS {
        assert!(wire.contains_key(spec.name), "Missing wire key {}", spec.name);
    }
    validate_wire_delta(&wire, true)
        .expect("validate_wire_delta must pass with zero schema errors");
    assert_eq!(wire["camera_filter"], serde_json::json!("w12"));
    assert_eq!(
        wire["digital_intermediate_blue_compensation"],
        serde_json::json!(true)
    );
    assert_eq!(wire["contrast_mask_active"], serde_json::json!(true));
}

#[test]
fn cross_branch_helpers_apply_defaults_and_effective_recipes() {
    use spk_app::views::export::ExportUiState;
    use spk_app::views::import::ImportUiState;
    use spk_app::views::settings::SettingsState;

    // 1. `SettingsState::apply_develop_defaults`
    let mut settings = SettingsState::default();
    settings.default_film_stock = "cinestill_800t".into();
    settings.default_paper_stock = "kodak_2383".into();
    settings.default_hdr = true;
    settings.default_body_seed = 7712;
    let mut ed1 = FrameEdit::default();
    settings.apply_develop_defaults(&mut ed1);
    assert!(ed1.applies_film());
    assert_eq!(ed1.film_stock, "cinestill_800t");
    assert_eq!(ed1.print_stock, "kodak_2383");
    assert!(ed1.hdr.enable_hdr);
    assert_eq!(ed1.film_edge.camera_seed, 7712);

    settings.default_film_stock = "none".into();
    settings.apply_develop_defaults(&mut ed1);
    assert!(!ed1.applies_film());

    // 2. `ImportUiState::apply_import_defaults`
    let mut imp = ImportUiState::default();
    imp.default_film_stock = "fujifilm_velvia_50".into();
    imp.default_paper_stock = "fujifilm_crystal_archive".into();
    imp.auto_lens_correction = false;
    imp.as_shot_wb = false;
    let mut ed2 = FrameEdit::default();
    imp.apply_import_defaults(&mut ed2);
    assert!(ed2.applies_film());
    assert_eq!(ed2.film_stock, "fujifilm_velvia_50");
    assert!(!ed2.decode.lens_correction);
    assert!(!ed2.decode.temperature_as_shot);

    // 3. `ExportUiState::effective_file_recipes`
    let mut exp = ExportUiState::default();
    exp.checked_recipe_ids.insert(exp.recipes[0].id);
    exp.checked_recipe_ids.insert(exp.recipes[3].id);
    let eff = exp.effective_file_recipes();
    assert_eq!(eff.len(), 3, "Default recipe[1] + recipe[0] + recipe[3]");
    assert_eq!(eff[0].id, exp.recipes[0].id);
    assert_eq!(eff[1].id, exp.recipes[1].id);
    assert_eq!(eff[2].id, exp.recipes[3].id);

    // 4. End-to-end `SpektraLabShell` integration of Settings defaults, Import defaults, and Multi-Recipe Export
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    shell.ensure_canvas_evaluated(&ctx, None);
    shell.settings_ui.default_body_seed = 9182;
    shell.settings_ui.default_edr = true;
    shell.import_ui.default_film_stock = "cinestill_800t".into();
    shell.import_ui.default_paper_stock = "kodak_2383".into();
    shell.import_ui.auto_lens_correction = false;
    shell.import_staged_into_studio();
    let last_rec = shell.records.last().expect("imported record");
    assert_eq!(last_rec.film_stock, "cinestill_800t");
    assert_eq!(last_rec.paper_stock.as_deref(), Some("kodak_2383"));
    let imp_fe = shell.edits_by_id.get(&last_rec.id).expect("imported FrameEdit");
    assert_eq!(imp_fe.film_stock, "cinestill_800t");
    assert_eq!(imp_fe.print_stock, "kodak_2383");
    assert_eq!(imp_fe.film_edge.camera_seed, 9182);
    assert!(imp_fe.hdr.extended_dynamic_range);
    assert!(!imp_fe.decode.lens_correction);

    let tmp_exp = std::env::temp_dir().join(format!("spklab_multirec_{}", Uuid::new_v4()));
    shell.export_ui.destination_folder = tmp_exp.clone();
    shell.export_ui.checked_recipe_ids.clear();
    shell.export_ui.checked_recipe_ids.insert(shell.export_ui.recipes[0].id); // JPEG sRGB
    shell.export_ui.checked_recipe_ids.insert(shell.export_ui.recipes[4].id); // PNG sRGB
    shell.run_active_export();
    assert!(
        shell
            .export_ui
            .last_outcome_note
            .as_deref()
            .unwrap_or_default()
            .contains("2 files"),
        "Expected 2-file batch export outcome note, got {:?}",
        shell.export_ui.last_outcome_note
    );
    let written_count = std::fs::read_dir(&tmp_exp)
        .expect("read export dir")
        .filter_map(|e| e.ok())
        .count();
    assert_eq!(written_count, 2, "Expected 2 exported files on disk");
    let _ = std::fs::remove_dir_all(&tmp_exp);
}

#[test]
fn import_36_formats_export_dimensions_mm_inch_and_history_diff() {
    use spk_app::views::export::compute_export_output_dimensions;
    use spk_app::views::history::summarize_history_step_diff;
    use spk_app::views::import::{
        all_supported_import_exts, commit_staged_imports, ImportTargetCollection, ImportUiState,
    };
    use spk_contracts::model::{
        ExportSize, PrintLayout, PrintMargins, PrintRefusal, PrintSheetPlan, PrintSizeMeasure,
        PrintUnit,
    };
    use std::path::PathBuf;

    // 1. All 36 RAW + Raster extensions supported in `Add Files…`
    let exts = all_supported_import_exts();
    assert_eq!(exts.len(), 36);
    assert!(exts.contains(&"nef") && exts.contains(&"png") && exts.contains(&"tiff"));

    let mut imp = ImportUiState::default();
    imp.target_collection = ImportTargetCollection::SessionSelects;
    imp.default_film_stock = "cinestill_800t".into();
    imp.staged_files = vec![(PathBuf::from(r"E:\Roll\Frame01.png"), true)];
    let mut recs = Vec::new();
    commit_staged_imports(&imp, &mut recs);
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].source_id, "src-spk-session-selects");
    assert_eq!(recs[0].film_stock, "cinestill_800t");

    // 2. Post-crop + Quarter-turn + ExportSize output pixel dimensions
    let mut ed = FrameEdit::default();
    ed.crop.crop_w = 0.5;
    ed.crop.crop_h = 0.5;
    ed.crop.quarter_turns = 1; // swaps 3000×2000 -> 2000×3000
    let mut rec = ExportRecipe::default();
    rec.size = ExportSize::Full;
    let (ow, oh, _) = compute_export_output_dimensions(&rec, &ed, 6000, 4000);
    assert_eq!((ow, oh), (2000, 3000));

    rec.size = ExportSize::Print(PrintSizeMeasure {
        width_mm: Some(4.0 * 25.4),
        height_mm: Some(6.0 * 25.4),
        unit: PrintUnit::Inch,
    });
    rec.ppi = 300;
    let (pw, ph, ppi_opt) = compute_export_output_dimensions(&rec, &ed, 6000, 4000);
    assert_eq!((pw, ph), (1200, 1800));
    assert_eq!(ppi_opt, Some(300));

    // PrintRefusal::NoRoom when margins leave <= 0 mm printable area
    let tight_layout = PrintLayout {
        margins: PrintMargins::all(140.0),
        ..PrintLayout::default()
    };
    let plan = PrintSheetPlan::make(&tight_layout, 2000, 3000, 200.0);
    assert_eq!(plan.refusal, Some(PrintRefusal::NoRoom));

    // 3. History step JSON diff
    let orig_json = serde_json::to_string(&FrameEdit::default()).unwrap();
    let mut next_ed = FrameEdit::default();
    next_ed.exposure_compensation_ev = 1.25;
    next_ed.adjustments.contrast = 18.0;
    let next_json = serde_json::to_string(&next_ed).unwrap();
    let diffs = summarize_history_step_diff(Some(&orig_json), &next_json);
    assert!(diffs.iter().any(|(k, _, a)| k.contains("Film Exposure") && a == "+1.25"));
    assert!(diffs.iter().any(|(k, _, a)| k.contains("Contrast") && a == "18"));
}

#[test]
fn settings_real_png_watermark_import_cache_clear_and_diagnostic_bundle() {
    use image::{ImageBuffer, Rgba};
    use spk_app::views::settings::{
        clear_cache_tier_dir, export_diagnostic_log_bundle, scan_real_cache_usage_gb, SettingsState,
    };

    let tmp = std::env::temp_dir().join(format!("spklab_settings_test_{}", Uuid::new_v4()));
    std::fs::create_dir_all(&tmp).expect("create temp");

    // 1. Transparent RGBA8 PNG Watermark Import
    let wm_path = tmp.join("Signature_Alpha.png");
    let mut wm_img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::new(32, 16);
    for y in 0..16 {
        for x in 0..32 {
            let alpha = if x < 16 { 0 } else { 255 };
            wm_img.put_pixel(x, y, Rgba([255, 255, 255, alpha]));
        }
    }
    wm_img.save(&wm_path).expect("save test PNG");

    let mut st = SettingsState::default();
    let prev_n = st.watermark_shelf.len();
    let imported_name = st.import_watermark_png(&wm_path).expect("import transparent PNG");
    assert_eq!(imported_name, "Signature_Alpha.png");
    assert_eq!(st.watermark_shelf.len(), prev_n + 1);
    let last_meta = st.watermark_meta.last().unwrap();
    assert!(last_meta.has_transparency);
    assert!(last_meta.preview_rgba8.is_some());

    // 2. Real Cache Usage Scan & Clear
    let cache_root = tmp.join("cache_root");
    std::fs::create_dir_all(cache_root.join("working")).unwrap();
    std::fs::write(cache_root.join("working").join("proxy.spkraw"), vec![7u8; 65_536]).unwrap();
    let (w_gb, _, _) = scan_real_cache_usage_gb(&cache_root);
    assert!(w_gb > 0.0);
    clear_cache_tier_dir(&cache_root, "working");
    let (w_after, _, _) = scan_real_cache_usage_gb(&cache_root);
    assert_eq!(w_after, 0.0);

    // 3. Real Diagnostic Log Bundle JSON Export
    let bundle_path = tmp.join("diag").join("bundle.json");
    let bytes = export_diagnostic_log_bundle(&st, &bundle_path).expect("export diagnostic bundle");
    assert!(bytes > 100 && bundle_path.is_file());
    let parsed: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&bundle_path).unwrap()).unwrap();
    assert_eq!(parsed["ieee754_fma_guard"], serde_json::json!("PASSED"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn full_12_surface_dx12_1440x900_studio_screenshots() {
    use spk_app::screenshot::{SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH};
    use spk_app::views::presets::PresetSheetTab;
    use spk_contracts::gpu_types::GpuContext;
    use spk_contracts::model::{
        CurvePoint, PrintUnit, RepairItem, RepairKind,
    };

    let custom_out = std::env::var_os("SPK_ARTIFACT_SCREENSHOT_DIR").map(std::path::PathBuf::from);
    let cleanup_tmp = custom_out.is_none();
    let out_dir = custom_out.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("spklab_12shots_{}", Uuid::new_v4()))
    });
    std::fs::create_dir_all(&out_dir).expect("create screenshot dir");

    let gpu = GpuContext::new_headless().expect("DX12 headless context");
    let device = &gpu.device;
    let queue = &gpu.queue;
    let mut renderer = egui_wgpu::Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8Unorm,
        egui_wgpu::RendererOptions::PREDICTABLE,
    );

    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spk_12_shots_tex"),
        size: wgpu::Extent3d {
            width: SCREENSHOT_WIDTH,
            height: SCREENSHOT_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let bytes_per_row = (SCREENSHOT_WIDTH * 4).div_ceil(256) * 256;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spk_12_shots_readback"),
        size: (bytes_per_row * SCREENSHOT_HEIGHT) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let ctx = egui::Context::default();
    configure_windows_fonts(&ctx);
    let mut shell = SpektraLabShell::bootstrap_production_temp().expect("bootstrap_production_temp");
    shell.set_adapter_info(gpu.adapter_info.clone());
    apply_studio_palette(&ctx, &shell.palette);

    let surfaces = [
        "develop_stocks.png",
        "develop_zh.png",
        "develop_format.png",
        "edit_grading.png",
        "crop_keystone.png",
        "library_grid.png",
        "library_facets_zh.png",
        "import_flow.png",
        "export_file.png",
        "export_zh.png",
        "export_print.png",
        "history_diff.png",
        "presets_clipboard.png",
        "settings_studio.png",
    ];

    for (idx, filename) in surfaces.iter().enumerate() {
        shell.i18n.set_language(Language::English);
        shell.settings_ui.theme = AppearanceTheme::Dark;
        shell.palette = StudioPalette::DARK;
        apply_studio_palette(&ctx, &shell.palette);

        match idx {
            0 => {
                // Develop (en): StockPreviewPanel photographic Film & Paper cards + 3-pill Print Chain
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.crop_active = false;
                shell.right_browser_open = false;
                shell.develop_ui.step = DevelopStep::FilmAndPaper;
                shell.develop_ui.film_open = true;
                shell.develop_ui.paper_open = true;
                shell.develop_ui.decode_open = true;
                shell.develop_ui.enlarger_open = true;
            }
            1 => {
                // Develop (zh-Hans): Simplified Chinese Develop inspector & 3-pill Print Chain
                shell.i18n.set_language(Language::SimplifiedChinese);
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.crop_active = false;
                shell.right_browser_open = false;
                shell.develop_ui.step = DevelopStep::FilmAndPaper;
                shell.develop_ui.film_open = true;
                shell.develop_ui.paper_open = true;
                shell.develop_ui.decode_open = true;
                shell.develop_ui.enlarger_open = true;
            }
            2 => {
                // Develop Format: live Film Edge rebate/sprocket guide + 16 formats + 4 Date-Face cards + 2x2 corner
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.develop_ui.step = DevelopStep::Format;
                let id = shell.active_image_id();
                if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                    ed.film_edge.active = true;
                    ed.date_back.active = true;
                    ed.date_back.style = "lcd".into();
                    ed.date_back.text = "26 12  7".into();
                }
                shell.mark_dirty();
            }
            3 => {
                // Edit: Capture One `#22262C` cards + Colour Wheels + Curve + HSL + inline Repair & Watermarks
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Edit;
                shell.layers_open = false;
                shell.edit_ui.layout.open.clear();
                shell.edit_ui.layout.open.insert(AdjustTool::Wheels);
                shell.edit_ui.layout.open.insert(AdjustTool::Hsl);
                shell.edit_ui.layout.open.insert(AdjustTool::Curve);
                shell.edit_ui.layout.order = AdjustTool::order_from(&[
                    AdjustTool::Wheels,
                    AdjustTool::Hsl,
                    AdjustTool::Curve,
                    AdjustTool::Lens,
                ]);
                let id = shell.active_image_id();
                if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                    ed.adjustments.wheels.highlights.hue_deg = 38.0;
                    ed.adjustments.wheels.highlights.saturation = 34.0;
                    ed.adjustments.wheels.shadows.hue_deg = 215.0;
                    ed.adjustments.wheels.shadows.saturation = 24.0;
                    ed.adjustments.hsl[0].saturation = 22.0;
                    ed.adjustments.curve.point[0].points = vec![
                        CurvePoint { x: 0.0, y: 0.0 },
                        CurvePoint { x: 0.25, y: 0.19 },
                        CurvePoint { x: 0.75, y: 0.83 },
                        CurvePoint { x: 1.0, y: 1.0 },
                    ];
                    if ed.repairs.is_empty() {
                        ed.repairs.push(RepairItem {
                            id: Uuid::new_v4(),
                            enabled: true,
                            sensitivity: 55.0,
                            kind: RepairKind::Dust {
                                center: [0.42, 0.36],
                                radius: 0.008,
                                source_offset: [0.03, 0.0],
                            },
                        });
                    }
                }
                shell.mark_dirty();
            }
            4 => {
                // Inline Dual-Stage Crop & -100..+100 Perspective (`Aspect`) + Right Floating Browser Filmstrip
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.crop_active = true;
                shell.right_browser_open = true;
                shell.crop_ui.stage = CropTargetStage::BeforeFilm;
                shell.crop_ui.guide_mode = KeystoneGuideMode::Rectangle;
            }
            5 => {
                // Library Square-Cell Grid (`Kodachrome 64` unclipped, visible filenames, stars, colour dots)
                shell.crop_active = false;
                shell.right_browser_open = false;
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Library;
                shell.lib_tab = LibraryNavTab::Library;
                shell.records[0].rating = 5;
                shell.records[0].color_label = ColourLabel::Green;
                shell.records[1].rating = 4;
                shell.records[1].color_label = ColourLabel::Yellow;
            }
            6 => {
                // Simplified Chinese live switch + Leave-One-Out MacFacets count badges (all cards unclipped)
                shell.i18n.set_language(Language::SimplifiedChinese);
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Library;
                shell.lib_tab = LibraryNavTab::Filters;
            }
            7 => {
                // Full-Window Import Workflow (`studio_dropdown_pill` + `studio_text_edit` + Contact Cards)
                shell.active_cover = ActiveCover::Import;
            }
            8 => {
                // Full-Window File Export Workflow (all 5 cards 100% unclipped at 1440x900)
                shell.export_ui.mode = ExportModeTab::File;
                shell.active_cover = ActiveCover::Export;
            }
            9 => {
                // Full-Window File Export Workflow in Simplified Chinese (`zh-Hans`)
                shell.i18n.set_language(Language::SimplifiedChinese);
                shell.export_ui.mode = ExportModeTab::File;
                shell.active_cover = ActiveCover::Export;
            }
            10 => {
                // Full-Window Print Layout Workflow (13 sheets, inch conversion, 3x3 anchor pad, fine-art sheet)
                shell.export_ui.mode = ExportModeTab::PrintLayout;
                shell.export_ui.print_layout.unit = PrintUnit::Inch;
                shell.export_ui.print_layout.border_mm = 6.35;
                shell.export_ui.show_print_guides = true;
                shell.active_cover = ActiveCover::Export;
            }
            11 => {
                // Edit History Modal Sheet with multi-step timeline + live Snapshot Diff
                let id = shell.active_image_id();
                if shell.timelines.get(&id).map(|t| t.entries.len()).unwrap_or(0) < 3 {
                    shell.edits_by_id.get_mut(&id).unwrap().exposure_compensation_ev = 0.65;
                    shell.record_history_step("Film Exposure +0.65 EV", "Develop");
                    shell.edits_by_id.get_mut(&id).unwrap().adjustments.contrast = 18.0;
                    shell.edits_by_id.get_mut(&id).unwrap().adjustments.vibrance = 14.0;
                    shell.record_history_step("Contrast & Vibrance Grade", "Edit");
                }
                shell.active_cover = ActiveCover::History;
            }
            12 => {
                // Copy Settings & Presets Modal (2-column unclipped 19 groups + indeterminate `−` parents)
                shell.clipboard_ui.tab = PresetSheetTab::CopySettings;
                shell.clipboard_ui.selected_groups.remove(&ClipboardGroup::DecodeCurve);
                shell.clipboard_ui.selected_groups.remove(&ClipboardGroup::Preflash);
                shell.active_cover = ActiveCover::PresetsAndLuts;
            }
            _ => {
                // 8-Tab Settings Screen (`Develop` tab showcasing `studio_dropdown_pill` + `studio_drag_value`)
                shell.settings_ui.tab = SettingsTab::Develop;
                shell.active_cover = ActiveCover::Settings;
            }
        }

        shell.ensure_canvas_evaluated(&ctx, Some((device, queue, &mut renderer)));
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT],
            pixels_per_point: 1.0,
        };

        let mut final_prims = Vec::new();
        let mut deferred_free = Vec::new();
        for pass in 0..2 {
            shell.ensure_canvas_evaluated(&ctx, Some((device, queue, &mut renderer)));
            let raw_input = RawInput {
                screen_rect: Some(Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(SCREENSHOT_WIDTH as f32, SCREENSHOT_HEIGHT as f32),
                )),
                ..Default::default()
            };
            let mut full_output = ctx.run_ui(raw_input, |ui| {
                shell.render_studio_ui(ui, None);
            });
            for (tid, deltas) in &full_output.textures_delta.set {
                for delta in deltas {
                    renderer.update_texture(device, queue, *tid, delta);
                }
            }
            if pass == 1 {
                final_prims = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
                deferred_free.extend(full_output.textures_delta.free.iter().copied());
            } else {
                for tid in &full_output.textures_delta.free {
                    renderer.free_texture(tid);
                }
            }
            full_output.textures_delta.clear();
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk_12_shots_enc"),
        });
        let user_cmds = renderer.update_buffers(
            device,
            queue,
            &mut encoder,
            &final_prims,
            &screen_desc,
        );
        let bg_c = to_color32(shell.palette.background);
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spk_12_shots_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: (bg_c.r() as f64) / 255.0,
                            g: (bg_c.g() as f64) / 255.0,
                            b: (bg_c.b() as f64) / 255.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut static_pass = rpass.forget_lifetime();
            renderer.render(&mut static_pass, &final_prims, &screen_desc);
        }
        for tid in deferred_free {
            renderer.free_texture(&tid);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SCREENSHOT_HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: SCREENSHOT_WIDTH,
                height: SCREENSHOT_HEIGHT,
                depth_or_array_layers: 1,
            },
        );
        let mut all_cmds = user_cmds;
        all_cmds.push(encoder.finish());
        queue.submit(all_cmds);

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();

        let mapped = slice.get_mapped_range().unwrap();
        let mut rgba = Vec::with_capacity((SCREENSHOT_WIDTH * SCREENSHOT_HEIGHT * 4) as usize);
        for row in 0..SCREENSHOT_HEIGHT {
            let start = (row * bytes_per_row) as usize;
            let end = start + (SCREENSHOT_WIDTH * 4) as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback_buf.unmap();

        let out_file = out_dir.join(filename);
        image::save_buffer(
            &out_file,
            &rgba,
            SCREENSHOT_WIDTH,
            SCREENSHOT_HEIGHT,
            image::ColorType::Rgba8,
        )
        .expect("save screenshot PNG");

        let decoded = image::open(&out_file).expect("valid PNG").to_rgba8();
        assert_eq!(decoded.dimensions(), (1440, 900));
        let unique_samples: std::collections::HashSet<[u8; 4]> =
            decoded.pixels().step_by(97).map(|px| px.0).collect();
        assert!(
            unique_samples.len() > 64,
            "Screenshot {filename} had unexpectedly low color diversity ({})",
            unique_samples.len()
        );
    }

    shell.gpu_session.release(shell.engine.as_ref());
    if cleanup_tmp {
        let _ = std::fs::remove_dir_all(&out_dir);
    }
}

fn collect_painted_texts(shapes: &[egui::epaint::ClippedShape]) -> Vec<String> {
    fn walk_shape(shape: &egui::epaint::Shape, out: &mut Vec<String>) {
        match shape {
            egui::epaint::Shape::Text(ts) => {
                let s = ts.galley.job.text.as_str();
                if !s.is_empty() {
                    out.push(s.to_owned());
                }
            }
            egui::epaint::Shape::Vec(inner) => {
                for child in inner {
                    walk_shape(child, out);
                }
            }
            _ => {}
        }
    }

    let mut texts = Vec::new();
    for clipped in shapes {
        walk_shape(&clipped.shape, &mut texts);
    }
    texts
}

fn run_two_pass_frame_and_assert_bounds(
    ctx: &egui::Context,
    shell: &mut SpektraLabShell,
    surface_label: &str,
) -> Vec<String> {
    let screen_rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0));
    let mut last_texts = Vec::new();
    for pass in 0..2 {
        let raw_input = RawInput {
            screen_rect: Some(screen_rect),
            ..Default::default()
        };
        let mut full_output = ctx.run_ui(raw_input, |ui| {
            shell.render_studio_ui(ui, None);
        });
        if pass == 1 {
            last_texts = collect_painted_texts(&full_output.shapes);
            let prims = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            assert!(
                !prims.is_empty(),
                "{surface_label} produced zero tessellated primitives"
            );
            for prim in &prims {
                assert!(
                    prim.clip_rect.min.x >= -1.0
                        && prim.clip_rect.min.y >= -1.0
                        && prim.clip_rect.max.x <= 1441.0
                        && prim.clip_rect.max.y <= 901.0,
                    "Clip rect overflow on {surface_label}: {:?}",
                    prim.clip_rect
                );
            }
        }
        full_output.textures_delta.clear();
    }
    last_texts
}

#[test]
fn zh_hans_and_zh_hant_full_studio_traversal_8_settings_tabs_and_localized_history_diffs() {
    use spk_app::views::history::{localize_history_label, summarize_history_step_diff_localized};
    use spk_app::views::presets::PresetSheetTab;
    use spk_app::views::settings::SettingsTab;
    use spk_contracts::model::{CurvePoint, HalfFramePair, RepairItem, RepairKind, WatermarkAnchor, WatermarkFill, WatermarkPlacement, WatermarkStage};

    let ctx = egui::Context::default();
    configure_windows_fonts(&ctx);
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    shell.ensure_canvas_evaluated(&ctx, None);
    apply_studio_palette(&ctx, &shell.palette);

    // 1. Audit 100% reference key coverage on both Simplified & Traditional Chinese
    let rep_hans = shell.i18n.audit_locale("zh-Hans");
    let rep_hant = shell.i18n.audit_locale("zh-Hant");
    assert!(
        (rep_hans.coverage_pct - 100.0).abs() < 1e-3 && rep_hans.missing_keys.is_empty(),
        "zh-Hans coverage must be 100%: {rep_hans:?}"
    );
    assert!(
        (rep_hant.coverage_pct - 100.0).abs() < 1e-3 && rep_hant.missing_keys.is_empty(),
        "zh-Hant coverage must be 100%: {rep_hant:?}"
    );

    // 2. Verify localized History labels & ~140-parameter diffs in Chinese (zero snake_case leaks!)
    assert!(shell.i18n.set_locale_code("zh-Hans"));
    let imp_orig_zh = localize_history_label(&shell.i18n, "Imported Original");
    assert!(
        imp_orig_zh.contains("导入") && !imp_orig_zh.contains("Imported"),
        "Unexpected Imported Original zh-Hans label: {imp_orig_zh}"
    );
    let wb_zh = localize_history_label(&shell.i18n, "White Balance Picker");
    assert!(
        wb_zh.contains("白平衡") && !wb_zh.contains("White Balance"),
        "Unexpected White Balance Picker zh-Hans label: {wb_zh}"
    );
    let pair_zh = localize_history_label(&shell.i18n, "Make Half-Frame Pair");
    assert!(
        pair_zh.contains("半格") && !pair_zh.contains("Half-Frame"),
        "Unexpected Make Half-Frame Pair zh-Hans label: {pair_zh}"
    );

    let base_ed = FrameEdit::default();
    let base_json = serde_json::to_string(&base_ed).unwrap();
    let mut mod_ed = FrameEdit::default();
    mod_ed.exposure_compensation_ev = 0.75;
    mod_ed.film_edge.active = true;
    mod_ed.date_back.active = true;
    mod_ed.date_back.inset_x = 5.0;
    mod_ed.effects.halation_boost_ev = 1.5;
    mod_ed.leak.kind = "band".into();
    mod_ed.leak.rate = 0.4;
    mod_ed.crop.rotation_deg = -2.5;
    mod_ed.crop.perspective.vertical = 15.0;
    mod_ed.adjustments.contrast = 20.0;
    mod_ed.adjustments.wheels.highlights.saturation = 25.0;
    mod_ed.adjustments.curve.point[0].points = vec![
        CurvePoint { x: 0.0, y: 0.0 },
        CurvePoint { x: 0.5, y: 0.6 },
        CurvePoint { x: 1.0, y: 1.0 },
    ];
    mod_ed.repairs.push(RepairItem {
        id: Uuid::new_v4(),
        enabled: true,
        sensitivity: 50.0,
        kind: RepairKind::Dust {
            center: [0.4, 0.4],
            radius: 0.01,
            source_offset: [0.02, 0.0],
        },
    });
    mod_ed.watermarks.push(WatermarkPlacement {
        id: Uuid::new_v4(),
        enabled: true,
        stage: WatermarkStage::Full,
        anchor: WatermarkAnchor::BottomRight,
        offset_x: 0.0,
        offset_y: 0.0,
        scale: 0.14,
        opacity: 0.85,
        fill: WatermarkFill::Text {
            content: spk_contracts::identity::WATERMARK.into(),
            font_family: "Segoe UI".into(),
            bold: true,
            colour_rgba: [255, 255, 255, 255],
        },
    });
    mod_ed.half_frame = Some(HalfFramePair {
        active: true,
        partner_image_id: None,
        divider_mm: 2.5,
        swap_sides: false,
    });
    let mod_json = serde_json::to_string(&mod_ed).unwrap();
    let zh_diffs = summarize_history_step_diff_localized(Some(&base_json), &mod_json, &shell.i18n);
    assert!(!zh_diffs.is_empty());
    for (param, before_v, after_v) in &zh_diffs {
        assert!(
            !param.contains('_'),
            "Raw snake_case leaked in zh-Hans history diff key: {param}"
        );
        assert!(
            before_v != "On" && before_v != "Off" && after_v != "On" && after_v != "Off",
            "Unlocalized boolean leaked in zh-Hans history diff: {param}: {before_v} -> {after_v}"
        );
    }

    // Seed active image with rich edits & multi-step timeline so every card/row renders live
    let active_id = shell.active_image_id();
    shell.edits_by_id.insert(active_id.clone(), mod_ed);
    shell.record_history_step("Film Exposure +0.75 EV", "Develop");
    shell.record_history_step("Contrast & Vibrance Grade", "Edit");

    let banned_english_leaks = [
        "Click to toggle Fit",
        "Halation Boost",
        "Halation Headroom",
        "Density Gamma",
        "Side Tint",
        "Inset X",
        "Inset Y",
        "Aperture f/",
        "Studio Charcoal",
        "Active GPU Backend:",
        "Process Working Set RAM:",
        "Named Pipe:",
        "Digital Bypass (No Film)",
        "Windows 11 Direct3D 12 Darkroom",
    ];

    for locale_code in ["zh-Hans", "zh-Hant"] {
        assert!(shell.i18n.set_locale_code(locale_code));
        shell.settings_ui.locale_preference = locale_code.to_owned();
        let mut all_locale_texts: Vec<String> = Vec::new();

        // A. Develop: Film & Paper + Layers + Half-frame Divider
        shell.active_cover = ActiveCover::None;
        shell.mode = StudioMode::Develop;
        shell.crop_active = false;
        shell.layers_open = true;
        shell.develop_ui.step = DevelopStep::FilmAndPaper;
        shell.develop_ui.film_open = true;
        shell.develop_ui.paper_open = true;
        shell.develop_ui.decode_open = true;
        shell.develop_ui.enlarger_open = true;
        shell.develop_ui.enlarger_advanced_open = true;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:develop_stocks"),
        ));

        // B. Develop: Format + Film Edge + Date Back + Advanced Effects + Light Leak
        shell.develop_ui.step = DevelopStep::Format;
        shell.develop_ui.effects_advanced_open = true;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:develop_format"),
        ));

        // C. Inline Crop (`BeforeFilm` & `FinishedPicture` + Right Floating Browser)
        shell.crop_active = true;
        shell.right_browser_open = true;
        shell.crop_ui.stage = CropTargetStage::BeforeFilm;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:crop_before_film"),
        ));
        shell.crop_ui.stage = CropTargetStage::FinishedPicture;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:crop_finished"),
        ));
        shell.crop_active = false;
        shell.right_browser_open = false;

        // D. Edit (`Presets` + `Wheels` + `Hsl` + `Curve` + `Lens` + `Repair` + `Watermarks`)
        shell.mode = StudioMode::Edit;
        shell.edit_ui.layout.presets_open = true;
        shell.edit_ui.repair_card_open = true;
        shell.edit_ui.watermark_card_open = true;
        shell.edit_ui.layout.open = std::collections::BTreeSet::from([
            AdjustTool::Wheels,
            AdjustTool::Hsl,
            AdjustTool::Curve,
            AdjustTool::Lens,
            AdjustTool::Lut,
        ]);
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:edit"),
        ));

        // E. Library (`Library` tree, `Filters` MacFacets, `Info` metadata)
        shell.mode = StudioMode::Library;
        for lib_tab in [
            LibraryNavTab::Library,
            LibraryNavTab::Filters,
            LibraryNavTab::Info,
        ] {
            shell.lib_tab = lib_tab;
            all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
                &ctx,
                &mut shell,
                &format!("{locale_code}:library_{lib_tab:?}"),
            ));
        }

        // F. Full-window covers & modals (`LightTable`, `Import`, `Export` File & Print, `History`, `Presets` x3, `Migration`)
        shell.light_table_ui.ensure_populated(&shell.records);
        shell.active_cover = ActiveCover::LightTable;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:light_table"),
        ));

        shell.active_cover = ActiveCover::Import;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:import"),
        ));

        shell.export_ui.mode = ExportModeTab::File;
        shell.active_cover = ActiveCover::Export;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:export_file"),
        ));

        shell.export_ui.mode = ExportModeTab::PrintLayout;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:export_print"),
        ));

        shell.active_cover = ActiveCover::History;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:history"),
        ));

        shell.active_cover = ActiveCover::PresetsAndLuts;
        for p_tab in [
            PresetSheetTab::CopySettings,
            PresetSheetTab::Combinations,
            PresetSheetTab::ManagedLuts,
        ] {
            shell.clipboard_ui.tab = p_tab;
            all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
                &ctx,
                &mut shell,
                &format!("{locale_code}:presets_{p_tab:?}"),
            ));
        }

        shell.active_cover = ActiveCover::Migration;
        all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
            &ctx,
            &mut shell,
            &format!("{locale_code}:migration"),
        ));

        // G. All 8 `SettingsTab` pages!
        shell.active_cover = ActiveCover::Settings;
        for s_tab in SettingsTab::ALL {
            shell.settings_ui.tab = s_tab;
            all_locale_texts.extend(run_two_pass_frame_and_assert_bounds(
                &ctx,
                &mut shell,
                &format!("{locale_code}:settings_{s_tab:?}"),
            ));
        }

        let joined = all_locale_texts.join("\n");
        for leak in &banned_english_leaks {
            assert!(
                !joined.contains(leak),
                "Leaked hardcoded English '{leak}' in {locale_code} UI!"
            );
        }
        if locale_code == "zh-Hans" {
            assert!(joined.contains("跟随系统"), "Missing '跟随系统' in zh-Hans Settings");
            assert!(joined.contains("重载外部语言包"), "Missing '重载外部语言包' in zh-Hans Settings");
            assert!(joined.contains("导出翻译模板…"), "Missing '导出翻译模板…' in zh-Hans Settings");
        } else {
            assert!(joined.contains("跟隨系統"), "Missing '跟隨系統' in zh-Hant Settings");
            assert!(joined.contains("重新載入外部語言包"), "Missing '重新載入外部語言包' in zh-Hant Settings");
            assert!(joined.contains("匯出翻譯範本…"), "Missing '匯出翻譯範本…' in zh-Hant Settings");
        }
    }
}

#[test]
fn dynamic_5th_external_locale_pack_korean_hot_reload_template_export_and_settings_persistence() {
    use spk_app::views::settings::{SettingsState, SettingsTab};
    use spk_contracts::i18n::I18nStore;
    use spk_contracts::theme::resolve_windows_fonts_for_descriptor;
    use spk_contracts::AssetLocator;

    let tmp_dir = std::env::temp_dir().join(format!("spklab_ext_i18n_{}", Uuid::new_v4()));
    let locales_dir = tmp_dir.join("Locales");
    let storage_dir = tmp_dir.join("Storage");
    std::fs::create_dir_all(&locales_dir).expect("create temp locales dir");

    // 1. Export translation template via `SettingsState::export_locale_template_to`
    let locator = AssetLocator::discover().expect("discover assets");
    let builtin_i18n_dir = locator.spektralab_assets_dir().join("i18n");
    let mut st = SettingsState::default();
    st.template_export_code = "fr".to_owned();
    let tpl_path = tmp_dir.join("fr_template.json");
    let tpl_bytes = {
        let base_store = I18nStore::load_from_dir(&builtin_i18n_dir, Language::English).unwrap();
        st.export_locale_template_to(&base_store, &tpl_path)
            .expect("export template")
    };
    assert!(tpl_bytes > 10_000 && tpl_path.is_file());
    let tpl_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&tpl_path).unwrap()).unwrap();
    assert_eq!(tpl_val["_meta"]["code"], serde_json::json!("fr"));

    // 2. Write a 5th-language external Korean (`ko.json`) pack on disk & verify `load_with_external_dirs` + `reload_external_packs`
    let ko_pack_json = serde_json::json!({
        "_meta": {
            "code": "ko",
            "native_name": "한국어",
            "english_name": "Korean",
            "fallback": ["en"],
            "fonts": ["Malgun Gothic"],
            "rtl": false
        },
        "strings": {
            "Library": "라이브러리",
            "Develop": "현상",
            "Edit": "보정",
            "Export": "내보내기",
            "Import": "가져오기",
            "Language": "표시 언어 및 확장 팩",
            "Follow System": "시스템 설정 따르기",
            "Reload External Packs": "외부 언어 팩 다시 읽기",
            "Open Locales Folder": "언어 폴더 열기",
            "Export Translation Template…": "번역 템플릿 내보내기…",
            "Translation Coverage": "번역 적용률",
            "External Pack": "외부 언어 팩",
            "Built-in": "내장",
            "File Naming": "파일 이름 규칙",
            "Edit History": "편집 기록"
        }
    });
    let ko_file = locales_dir.join("ko.json");
    std::fs::write(&ko_file, serde_json::to_string_pretty(&ko_pack_json).unwrap()).unwrap();

    let ext_store =
        I18nStore::load_with_external_dirs(&builtin_i18n_dir, &[locales_dir.as_path()], "ko")
            .expect("load_with_external_dirs ko");
    assert_eq!(ext_store.active_locale_code(), "ko");
    let ko_desc = ext_store.active_locale_descriptor();
    assert_eq!(ko_desc.native_name, "한국어");
    assert!(!ko_desc.is_builtin);

    // Verify dynamic font fallback chain resolves `malgun.ttf` at priority index 0 for Korean `_meta.fonts`
    let font_chain = resolve_windows_fonts_for_descriptor(&ko_desc);
    assert!(
        font_chain
            .first()
            .is_some_and(|(_, files)| files.iter().any(|f| f.eq_ignore_ascii_case("malgun.ttf"))),
        "Korean locale descriptor must prioritize malgun.ttf first, got {font_chain:?}"
    );

    // 3. Render full `SpektraLabShell` in 5th external language (`ko`) without recompiling!
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().expect("bootstrap");
    shell.ensure_canvas_evaluated(&ctx, None);
    let reg_code = shell
        .i18n
        .register_locale_pack_json("ko", &ko_pack_json.to_string(), Some(ko_file))
        .expect("register ko pack");
    assert_eq!(reg_code, "ko");
    assert!(shell.i18n.set_locale_code("ko"));
    shell.settings_ui.locale_preference = "ko".to_owned();
    assert!(
        shell
            .i18n
            .available_locales()
            .iter()
            .any(|d| d.code == "ko" && d.native_name == "한국어" && !d.is_builtin),
        "available_locales() must include external 'ko' pack"
    );

    // Render Develop toolbar + inspector in Korean
    shell.active_cover = ActiveCover::None;
    shell.mode = StudioMode::Develop;
    let dev_texts = run_two_pass_frame_and_assert_bounds(&ctx, &mut shell, "ko:develop");
    let dev_joined = dev_texts.join("\n");
    assert!(dev_joined.contains("현상"), "Korean 'Develop' ('현상') must render on TopToolbar");
    assert!(dev_joined.contains("보정"), "Korean 'Edit' ('보정') must render on TopToolbar");
    assert!(dev_joined.contains("라이브러리"), "Korean 'Library' ('라이브러리') must render on TopToolbar");

    // Render Settings › General in Korean (`tr_quad` automatically resolves Korean pack via `has_translation_in_active`!)
    shell.active_cover = ActiveCover::Settings;
    shell.settings_ui.tab = SettingsTab::General;
    let set_texts = run_two_pass_frame_and_assert_bounds(&ctx, &mut shell, "ko:settings_general");
    let set_joined = set_texts.join("\n");
    assert!(set_joined.contains("한국어"), "Settings must display external pack native_name '한국어'");
    assert!(
        set_joined.contains("시스템 설정 따르기"),
        "tr_quad must resolve external Korean translation '시스템 설정 따르기'"
    );
    assert!(
        set_joined.contains("외부 언어 팩 다시 읽기"),
        "tr_quad must resolve external Korean translation '외부 언어 팩 다시 읽기'"
    );

    // 4. Verify first-launch `"system"` auto-follow + `ui_settings.json` persistence + legacy JSON compatibility
    {
        let mut prod_shell = SpektraLabShell::bootstrap_production_in(&storage_dir, false)
            .expect("first-launch bootstrap_production_in");
        assert_eq!(prod_shell.settings_ui.locale_preference, "system");
        let prefs_file = storage_dir.join("ui_settings.json");
        assert!(prefs_file.is_file(), "First launch must persist ui_settings.json");
        prod_shell.gpu_session.release(prod_shell.engine.as_ref());

        // Write legacy settings JSON (`{"language": "zh-Hant"}`) and confirm seamless upgrade on reload
        std::fs::write(&prefs_file, r#"{"language": "zh-Hant"}"#).unwrap();
        let mut reloaded = SpektraLabShell::bootstrap_production_in(&storage_dir, false)
            .expect("reload legacy ui_settings.json");
        assert_eq!(reloaded.settings_ui.locale_preference, "zh-Hant");
        assert_eq!(reloaded.i18n.active_locale_code(), "zh-Hant");
        reloaded.gpu_session.release(reloaded.engine.as_ref());
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}



#[test]
fn modal_shortcuts_do_not_mutate_the_hidden_document() {
    use StudioShortcutAction as A;
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().unwrap();
    let id = shell.active_image_id();
    shell.edits_by_id.get_mut(&id).unwrap().masks.push(make_test_mask("Local", MaskStage::Finished));
    shell.selected_layer = SelectedLayerRow::Mask(0);
    shell.record_history_step("Add mask", "Test");
    let before = shell.active_edit().masks.len();
    for cover in [ActiveCover::Import, ActiveCover::Export, ActiveCover::Settings,
                  ActiveCover::Migration, ActiveCover::History, ActiveCover::PresetsAndLuts, ActiveCover::LightTable] {
        shell.active_cover = cover;
        shell.apply_shortcut_actions(&ctx, &[A::DeleteSelection, A::Undo, A::NextPhoto, A::OpenImport]);
        assert_eq!(shell.active_cover, cover);
        assert_eq!(shell.active_image_id(), id);
        assert_eq!(shell.active_edit().masks.len(), before);
    }
    shell.apply_shortcut_actions(&ctx, &[A::Escape, A::DeleteSelection]);
    assert_eq!(shell.active_cover, ActiveCover::None);
    assert_eq!(shell.active_edit().masks.len(), before);
    shell.apply_shortcut_actions(&ctx, &[A::DeleteSelection]);
    assert_eq!(shell.active_edit().masks.len(), before - 1);
    assert!(shell.undo());
    assert_eq!(shell.active_edit().masks.len(), before);
}

#[test]
fn light_table_zoom_is_independent_and_native_zoom_may_be_less_than_fit() {
    use StudioShortcutAction as A;
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().unwrap();
    shell.canvas_vp.fit_to_100_zoom = 0.25;
    shell.apply_shortcut_actions(&ctx, &[A::Zoom100]);
    assert_eq!(shell.canvas_vp.zoom, 0.25);
    shell.active_cover = ActiveCover::LightTable;
    shell.apply_shortcut_actions(&ctx, &[A::ZoomFit, A::ZoomIn]);
    assert_eq!(shell.light_table_ui.zoom_factor, 1.25);
    assert_eq!(shell.canvas_vp.zoom, 0.25);
}

#[test]
fn unsupported_heif_hdr_preflights_the_whole_batch_without_rewriting_recipes() {
    let mut state = spk_app::views::export::ExportUiState::default();
    let mut edit = FrameEdit::default();
    let heif = state.recipes.iter().position(|r| r.format == ExportFormat::HEIF).unwrap();
    state.checked_recipe_ids.insert(state.recipes[heif].id);
    edit.hdr.enable_hdr = true;
    assert!(state.has_unsupported_hdr_heif(&edit));
    state.checked_recipe_ids.clear();
    state.active_recipe_idx = heif;
    assert!(state.has_unsupported_hdr_heif(&edit));
    edit.hdr.enable_hdr = false;
    assert!(!state.has_unsupported_hdr_heif(&edit));
    edit.hdr.enable_hdr = true;
    state.mode = ExportModeTab::PrintLayout;
    assert!(!state.has_unsupported_hdr_heif(&edit));
    assert_eq!(state.recipes[heif].format, ExportFormat::HEIF);
}

#[test]
fn queued_keystrokes_use_their_own_modifiers_in_order() {
    let ctx = egui::Context::default();
    let events = [(Key::Z, Modifiers::CTRL), (Key::E, Modifiers::NONE)]
        .into_iter().map(|(key, modifiers)| Event::Key {
            key, physical_key: Some(key), pressed: true, repeat: false, modifiers,
        }).collect();
    let raw = RawInput { events, ..Default::default() };
    let mut out = ctx.run_ui(raw, |ui| {
        let actual = collect_shortcut_actions(ui.ctx(), Some(false), false, false);
        assert_eq!(actual, [StudioShortcutAction::Undo, StudioShortcutAction::PickEraserTool]);
    });
    out.textures_delta.clear();
}

#[test]
fn focus_search_opens_the_sidebar_and_accepts_text_without_clicking() {
    let ctx = egui::Context::default();
    let mut shell = SpektraLabShell::bootstrap().unwrap();
    shell.left_sidebar_open = false;
    shell.full_grid = true;
    shell.apply_shortcut_actions(&ctx, &[StudioShortcutAction::FocusSearch]);
    let size = Vec2::new(1440.0, 900.0);
    run_headless_frame(&ctx, &mut shell, size);
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, size)),
        events: vec![Event::Text("portra".into())], ..Default::default()
    };
    let mut out = ctx.run_ui(raw, |ui| shell.render_studio_ui(ui, None));
    out.textures_delta.clear();
    assert!(shell.left_sidebar_open && !shell.full_grid);
    assert_eq!(shell.facet_filter.text, "portra");
}

#[test]
fn live_history_ids_advance_after_the_cap_and_times_are_real() {
    let mut shell = SpektraLabShell::bootstrap().unwrap();
    let id = shell.active_image_id();
    let tl = shell.timelines.get_mut(&id).unwrap();
    let seed = tl.entries[0].clone();
    tl.entries = (1..=256).map(|id| { let mut e = seed.clone(); e.id = id; e }).collect();
    tl.cursor = tl.entries.len() - 1;
    let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as i64;
    let earliest = now();
    shell.record_history_step("Edit A", "Test");
    shell.record_history_step("Edit B", "Test");
    let entries = &shell.timelines[&id].entries;
    assert_eq!(entries.len(), 256);
    assert!(entries.windows(2).all(|w| w[1].id > w[0].id));
    assert!((earliest..=now()).contains(&entries.last().unwrap().timestamp_ms));
}
