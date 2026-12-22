//! `35 px` `TopToolbar` & `22 px` `BottomInfoStrip` (`WindowToolbar.swift`, `MacInfoStrip.swift`):
//! - 100% custom vector-painted studio icons & capsules (zero native rough `egui` buttons, zero
//!   Unicode dingbat tofu `□` or `#` fallbacks).
//! - Full `I18nStore` localization across all 4 languages (`en`, `zh-Hans`, `zh-Hant`, `ja`).
//! - Enforces the strict **Zero-Ellipsis Invariant**: segments are measured and dropped whole in
//!   priority order when window width shrinks, never truncated with `"…"`.
//! - `BottomInfoStrip` displays live Zoom `%`, EXIF (`focal · aperture · shutter · ISO`), Film/Paper
//!   & Zero-Copy `GPU 16f` / background `Developing` status, live cursor `RGB + Optical Density D`
//!   tabular readout, centered filename, interactive `0..5★` stars, and colour label swatch.

use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Popup, PopupCloseBehavior, Pos2,
    Rect, Sense, Shape, Stroke, Ui, Vec2,
};
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::ColourLabel;
use spk_contracts::theme::StudioPalette;
use spk_contracts::traits::ColorSpaceTarget;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::widgets::controls::{
    circular_icon_button, colour_label_rgb, studio_dropdown_pill,
    studio_icon_button, studio_menu_item,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StudioMode {
    Library,
    #[default]
    Develop,
    Edit,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SortField {
    #[default]
    CaptureDate,
    ImportDate,
    Name,
    Rating,
    FileSize,
}

impl SortField {
    pub fn label(self) -> &'static str {
        match self {
            Self::CaptureDate => "Date",
            Self::ImportDate => "Imported",
            Self::Name => "Name",
            Self::Rating => "Rating",
            Self::FileSize => "File Size",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolbarEvent {
    ToggleSidebar,
    OpenImport,
    ToggleFullGrid,
    OpenLightTable,
    ToggleCrop,
    MakeHalfFramePair,
    MakeDoubleExposure,
    Undo,
    Redo,
    ResetSurface,
    OpenCopySettingsSheet,
    OpenHistorySheet,
    PasteSettings,
    ToggleCompareSplit,
    ToggleCompareFullOriginal,
    OpenExport,
    OpenSettings,
    ToggleRightBrowser,
    ToggleFullscreen,
}

pub struct TopToolbarProps<'a> {
    pub mode: &'a mut StudioMode,
    pub sidebar_open: bool,
    pub full_grid: bool,
    pub light_table_active: bool,
    pub crop_active: bool,
    pub right_browser_open: bool,
    pub is_fullscreen: bool,
    pub compare_split: bool,
    pub compare_full_original: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub has_clipboard: bool,
    pub sort_field: &'a mut SortField,
    pub sort_ascending: &'a mut bool,
    pub canvas_gamut: &'a mut ColorSpaceTarget,
    pub ui_scale_factor: f32,
}

// WindowToolbar.swift / MacModeSwitch.swift at 7c3196a. Logical Windows points,
// not device pixels: DPI and the user's interface scale are applied by egui.
const WORKSPACE_CENTER_FROM: f32 = 1200.0;
const WORKSPACE_SIZE: Vec2 = Vec2::new(216.0, 30.0);

fn workspace_switch(ui: &mut Ui, palette: &StudioPalette, mode: &mut StudioMode, labels: &[String; 3]) {
    let (bounds, _) = ui.allocate_exact_size(WORKSPACE_SIZE, Sense::hover());
    let track = bounds.shrink2(Vec2::new(0.0, 2.0));
    ui.painter().rect_filled(track, 13, to_color32(palette.card));
    for (i, value) in [StudioMode::Library, StudioMode::Develop, StudioMode::Edit].into_iter().enumerate() {
        let cell = Vec2::new(bounds.width() / 3.0, bounds.height());
        let hit = Rect::from_min_size(bounds.min + Vec2::new(cell.x * i as f32, 0.0), cell);
        let resp = ui.interact(hit, ui.make_persistent_id(("workspace_switch", i)), Sense::click());
        if resp.clicked() { *mode = value; }
        let on = *mode == value;
        resp.widget_info(|| egui::WidgetInfo::selected(egui::Role::Tab, true, on, &labels[i]));
        let face = hit.shrink2(Vec2::new(2.0, 4.0));
        if on || resp.hovered() {
            let ground = if on { palette.selection } else { palette.card_hover() };
            ui.painter().rect_filled(face, 11, to_color32(ground));
        }
        if resp.has_focus() {
            ui.painter().rect_stroke(face, 11, Stroke::new(1.0, to_color32(palette.accent)), egui::StrokeKind::Inside);
        }
        // Each slot retains its full hit area even if a localized word needs smaller type.
        let ink = to_color32(if on { palette.on_selection } else { palette.secondary_text });
        let at = |size| ui.painter().layout_no_wrap(labels[i].clone(), ui_font(size, Weight::Medium), ink);
        let mut label = at(12.0);
        if label.size().x > face.width() {
            label = at((12.0 * face.width() / label.size().x).clamp(9.0, 12.0));
        }
        let pos = face.center() - label.size() * 0.5;
        ui.painter().with_clip_rect(face).galley(pos, label, ink);
        resp.on_hover_cursor(CursorIcon::PointingHand);
    }
}

pub fn show_top_toolbar(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    props: TopToolbarProps<'_>,
) -> Vec<ToolbarEvent> {
    let mut events = Vec::new();
    let full_rect = ui.max_rect();
    ui.painter()
        .rect_filled(full_rect, CornerRadius::ZERO, to_color32(palette.background));

    let win_w = full_rect.width();
    // egui has already converted the viewport to post-interface-zoom logical points.
    let center_mode = win_w >= WORKSPACE_CENTER_FROM;

    let inner = full_rect.shrink2(Vec2::new(12.0, 0.0));
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );

    child.spacing_mut().item_spacing.x = 6.0;

    // ------------------------------------------------------------------------
    // 1. Leading Shared Studio Controls (all 26 px tall, pure vector icons)
    // ------------------------------------------------------------------------

    // [Sidebar Ctrl+T]
    if studio_icon_button(
        &mut child,
        palette,
        "tb_sidebar",
        &format!("{} (Ctrl+T)", i18n.tr("Sidebar")),
        props.sidebar_open,
        true,
        Vec2::new(28.0, 26.0),
        6,
        |p, r, c| draw_icon_sidebar(p, r.center(), c, true, props.sidebar_open),
    )
    .clicked()
    {
        events.push(ToolbarEvent::ToggleSidebar);
    }

    // [+ Import Ctrl+Shift+I]
    if win_w >= 860.0 {
        let imp_txt = i18n.tr("Import");
        let font = FontId::new(11.8, FontFamily::Proportional);
        let galley = child
            .painter()
            .layout_no_wrap(imp_txt.clone(), font.clone(), Color32::WHITE);
        let (i_rect, i_resp) =
            child.allocate_exact_size(Vec2::new(galley.size().x + 30.0, 26.0), Sense::click());
        if i_resp.hovered() {
            child.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let bg = if i_resp.hovered() {
            to_color32(palette.card_hover())
        } else {
            to_color32(palette.card)
        };
        let fg = to_color32(palette.text);
        child
            .painter()
            .rect_filled(i_rect, CornerRadius::same(13), bg);
        child.painter().rect_stroke(
            i_rect,
            CornerRadius::same(13),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
            egui::StrokeKind::Inside,
        );
        draw_icon_import(
            child.painter(),
            Pos2::new(i_rect.left() + 12.0, i_rect.center().y),
            fg,
        );
        child.painter().text(
            Pos2::new(i_rect.left() + 21.0, i_rect.center().y),
            Align2::LEFT_CENTER,
            &imp_txt,
            font,
            fg,
        );
        if i_resp
            .on_hover_text(format!("{}… (Ctrl+Shift+I)", i18n.tr("Import")))
            .clicked()
        {
            events.push(ToolbarEvent::OpenImport);
        }
    }

    // [FullGrid G]
    if studio_icon_button(
        &mut child,
        palette,
        "tb_grid",
        &format!("{} (G)", i18n.tr("Grid")),
        props.full_grid,
        true,
        Vec2::new(28.0, 26.0),
        6,
        |p, r, c| draw_icon_grid(p, r.center(), c),
    )
    .clicked()
    {
        events.push(ToolbarEvent::ToggleFullGrid);
    }

    // [LightTable P] — sprocketed filmstrip lightbox vector icon (never tofu!)
    if studio_icon_button(
        &mut child,
        palette,
        "tb_lt",
        &format!("{} (P / Ctrl+Shift+L)", i18n.tr("Light Table")),
        props.light_table_active,
        true,
        Vec2::new(28.0, 26.0),
        6,
        |p, r, c| draw_icon_light_table(p, r.center(), c),
    )
    .clicked()
    {
        events.push(ToolbarEvent::OpenLightTable);
    }

    // [Crop C] — Capture One overlapping L-corner marks + localized label capsule
    {
        let crop_txt = i18n.tr("Crop");
        let font = ui_font(
            11.8,
            if props.crop_active {
                Weight::Semibold
            } else {
                Weight::Medium
            },
        );
        let galley = child
            .painter()
            .layout_no_wrap(crop_txt.clone(), font.clone(), Color32::WHITE);
        let (c_rect, c_resp) =
            child.allocate_exact_size(Vec2::new(galley.size().x + 32.0, 26.0), Sense::click());
        if c_resp.hovered() {
            child.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let bg = if props.crop_active {
            to_color32(palette.selection)
        } else if c_resp.hovered() {
            to_color32(palette.card_hover())
        } else {
            to_color32(palette.card)
        };
        let fg = if props.crop_active {
            to_color32(palette.on_selection)
        } else {
            to_color32(palette.text)
        };
        child
            .painter()
            .rect_filled(c_rect, CornerRadius::same(13), bg);
        if !props.crop_active {
            child.painter().rect_stroke(
                c_rect,
                CornerRadius::same(13),
                Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
                egui::StrokeKind::Inside,
            );
        }
        draw_icon_crop(
            child.painter(),
            Pos2::new(c_rect.left() + 13.0, c_rect.center().y),
            fg,
        );
        child.painter().text(
            Pos2::new(c_rect.left() + 23.0, c_rect.center().y),
            Align2::LEFT_CENTER,
            &crop_txt,
            font,
            fg,
        );
        if c_resp
            .on_hover_text(format!("{} (C)", i18n.tr("Crop & Geometry")))
            .clicked()
        {
            events.push(ToolbarEvent::ToggleCrop);
        }
    }

    // [Sort pill + Asc/Desc] (dropped whole on narrow windows to preserve zero-ellipsis!)
    if win_w >= 1100.0 {
        let sort_lbl = i18n.tr(props.sort_field.label());
        let sort_resp =
            studio_dropdown_pill(&mut child, palette, "tb_sort_pill", &sort_lbl, 26.0);
        Popup::menu(&sort_resp)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.set_min_width(156.0);
                for sf in [
                    SortField::CaptureDate,
                    SortField::ImportDate,
                    SortField::Name,
                    SortField::Rating,
                    SortField::FileSize,
                ] {
                    if studio_menu_item(
                        ui,
                        palette,
                        &i18n.tr(sf.label()),
                        None,
                        *props.sort_field == sf,
                        true,
                    ) {
                        *props.sort_field = sf;
                        ui.close();
                    }
                }
            });

        let asc = *props.sort_ascending;
        if studio_icon_button(
            &mut child,
            palette,
            "tb_sort_dir",
            &i18n.tr("Sort Direction"),
            false,
            true,
            Vec2::new(26.0, 26.0),
            6,
            |p, r, c| draw_icon_sort_arrow(p, r.center(), c, asc),
        )
        .clicked()
        {
            *props.sort_ascending = !*props.sort_ascending;
        }
    }

    let mode_labels = [i18n.tr("Library"), i18n.tr("Develop"), i18n.tr("Edit")];
    if !center_mode {
        workspace_switch(&mut child, palette, props.mode, &mode_labels);
    }

    // ------------------------------------------------------------------------
    // 2. Trailing Studio Actions + Fullscreen + Right Browser (right-aligned)
    // ------------------------------------------------------------------------
    child.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
        ui.spacing_mut().item_spacing.x = 6.0;

        // Right Floating Browser Toggle (`Ctrl+B`)
        if studio_icon_button(
            ui,
            palette,
            "tb_browser",
            &format!("{} (Ctrl+B)", i18n.tr("Browser")),
            props.right_browser_open,
            true,
            Vec2::new(26.0, 22.0),
            6,
            |p, r, c| draw_icon_sidebar(p, r.center(), c, false, props.right_browser_open),
        )
        .clicked()
        {
            events.push(ToolbarEvent::ToggleRightBrowser);
        }

        // Fullscreen Toggle (`F` / `F11`)
        if studio_icon_button(
            ui,
            palette,
            "tb_fullscreen",
            &format!("{} (F / F11)", i18n.tr("Fullscreen")),
            props.is_fullscreen,
            true,
            Vec2::new(28.0, 26.0),
            6,
            |p, r, c| draw_icon_fullscreen(p, r.center(), c, props.is_fullscreen),
        )
        .clicked()
        {
            events.push(ToolbarEvent::ToggleFullscreen);
        }

        // Primary Accent Export Capsule (`#E1A95F`)
        {
            let exp_txt = i18n.tr("Export");
            let font = ui_font(12.2, Weight::Semibold);
            let galley = ui
                .painter()
                .layout_no_wrap(exp_txt.clone(), font.clone(), Color32::WHITE);
            let exp_w = (galley.size().x + 28.0).max(80.0);
            let (exp_rect, exp_resp) =
                ui.allocate_exact_size(Vec2::new(exp_w, 26.0), Sense::click());
            if exp_resp.hovered() {
                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            }
            let exp_bg = if exp_resp.is_pointer_button_down_on() {
                Color32::from_rgb(0xCF, 0x97, 0x4E)
            } else if exp_resp.hovered() {
                Color32::from_rgb(0xEB, 0xB6, 0x6E)
            } else {
                to_color32(palette.accent)
            };
            ui.painter()
                .rect_filled(exp_rect, CornerRadius::same(13), exp_bg);
            ui.painter().text(
                exp_rect.center(),
                Align2::CENTER_CENTER,
                &exp_txt,
                font,
                to_color32(palette.on_selection),
            );
            if exp_resp
                .on_hover_text(format!("{}… (Ctrl+Shift+D)", i18n.tr("Export")))
                .clicked()
            {
                events.push(ToolbarEvent::OpenExport);
            }
        }

        if *props.mode == StudioMode::Library {
            let cmb_lbl = i18n.tr("Combine");
            let cmb_resp = studio_dropdown_pill(ui, palette, "tb_combine_pill", &cmb_lbl, 26.0);
            Popup::menu(&cmb_resp)
                .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    ui.set_min_width(188.0);
                    if studio_menu_item(
                        ui,
                        palette,
                        &i18n.tr("Half-Frame Pair…"),
                        None,
                        false,
                        true,
                    ) {
                        events.push(ToolbarEvent::MakeHalfFramePair);
                        ui.close();
                    }
                    if studio_menu_item(
                        ui,
                        palette,
                        &i18n.tr("Double Exposure…"),
                        None,
                        false,
                        true,
                    ) {
                        events.push(ToolbarEvent::MakeDoubleExposure);
                        ui.close();
                    }
                });
        } else {
            // Compare (`Y`) circular button — Left-click toggles Split Wipe, Right-click toggles full Original vs Process!
            let cmp_active = props.compare_split || props.compare_full_original;
            let cmp_tip = format!(
                "{} (Y) · {}",
                i18n.tr("Compare Split"),
                i18n.tr("Right-click toggles full Original vs Process")
            );
            let cmp_resp = circular_icon_button(
                ui,
                palette,
                "tb_compare",
                &cmp_tip,
                cmp_active,
                true,
                |p, r, c| {
                    let bx = Rect::from_center_size(r.center(), Vec2::new(12.0, 10.0));
                    p.rect_stroke(
                        bx,
                        CornerRadius::same(2),
                        Stroke::new(1.3, c),
                        egui::StrokeKind::Inside,
                    );
                    let half = Rect::from_min_max(bx.min, Pos2::new(bx.center().x, bx.max.y));
                    p.rect_filled(half, CornerRadius::same(1), c);
                },
            );
            if cmp_resp.clicked() {
                events.push(ToolbarEvent::ToggleCompareSplit);
            }
            if cmp_resp.secondary_clicked() {
                events.push(ToolbarEvent::ToggleCompareFullOriginal);
            }

            // Paste Settings (`Ctrl+V`)
            if circular_icon_button(
                ui,
                palette,
                "tb_paste",
                &format!("{} (Ctrl+V)", i18n.tr("Paste Settings")),
                false,
                props.has_clipboard,
                |p, r, c| {
                    let board = Rect::from_center_size(
                        r.center() + Vec2::new(0.0, 1.0),
                        Vec2::new(9.5, 11.0),
                    );
                    p.rect_stroke(
                        board,
                        CornerRadius::same(1),
                        Stroke::new(1.2, c),
                        egui::StrokeKind::Inside,
                    );
                    let clip = Rect::from_center_size(
                        Pos2::new(r.center().x, board.top()),
                        Vec2::new(5.0, 2.5),
                    );
                    p.rect_filled(clip, CornerRadius::same(1), c);
                },
            )
            .clicked()
            {
                events.push(ToolbarEvent::PasteSettings);
            }
        }

        // More (`⋯`) circular studio disc button + styled studio popup menu
        let more_resp = circular_icon_button(
            ui,
            palette,
            "tb_more_disc",
            &i18n.tr("More Actions"),
            false,
            true,
            |p, r, c| {
                let cy = r.center().y;
                let cx = r.center().x;
                for dx in [-4.2f32, 0.0, 4.2] {
                    p.circle_filled(Pos2::new(cx + dx, cy), 1.35, c);
                }
            },
        );
        Popup::menu(&more_resp)
            .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| {
                ui.set_min_width(248.0);
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Undo"),
                    Some("Ctrl+Z"),
                    false,
                    props.can_undo,
                ) {
                    events.push(ToolbarEvent::Undo);
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Redo"),
                    Some("Ctrl+Shift+Z"),
                    false,
                    props.can_redo,
                ) {
                    events.push(ToolbarEvent::Redo);
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Edit History…"),
                    Some("Ctrl+Alt+H"),
                    false,
                    true,
                ) {
                    events.push(ToolbarEvent::OpenHistorySheet);
                    ui.close();
                }
                ui.separator();
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Copy Settings & Presets…"),
                    Some("Ctrl+Shift+C"),
                    false,
                    true,
                ) {
                    events.push(ToolbarEvent::OpenCopySettingsSheet);
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Reset Active Surface"),
                    Some("Ctrl+R"),
                    false,
                    true,
                ) {
                    events.push(ToolbarEvent::ResetSurface);
                    ui.close();
                }
                ui.separator();
                ui.label(
                    egui::RichText::new(i18n.tr("Canvas Colour Space (GamutProof)"))
                        .size(10.5)
                        .color(to_color32(palette.dim)),
                );
                for target in [
                    ColorSpaceTarget::DisplayP3,
                    ColorSpaceTarget::SRgb,
                    ColorSpaceTarget::AdobeRgb1998,
                ] {
                    if studio_menu_item(
                        ui,
                        palette,
                        target.engine_name(),
                        None,
                        *props.canvas_gamut == target,
                        true,
                    ) {
                        *props.canvas_gamut = target;
                        ui.close();
                    }
                }
                ui.separator();
                if studio_menu_item(
                    ui,
                    palette,
                    &i18n.tr("Settings…"),
                    Some("Ctrl+,"),
                    false,
                    true,
                ) {
                    events.push(ToolbarEvent::OpenSettings);
                    ui.close();
                }
            });

        // Redo (`Ctrl+Shift+Z`) — crisp vector curved arrow
        if circular_icon_button(
            ui,
            palette,
            "tb_redo",
            &format!("{} (Ctrl+Shift+Z)", i18n.tr("Redo")),
            false,
            props.can_redo,
            |p, r, c| draw_icon_undo_redo(p, r.center(), c, true),
        )
        .clicked()
        {
            events.push(ToolbarEvent::Redo);
        }

        // Undo (`Ctrl+Z`) — crisp vector curved arrow
        if circular_icon_button(
            ui,
            palette,
            "tb_undo",
            &format!("{} (Ctrl+Z)", i18n.tr("Undo")),
            false,
            props.can_undo,
            |p, r, c| draw_icon_undo_redo(p, r.center(), c, false),
        )
        .clicked()
        {
            events.push(ToolbarEvent::Undo);
        }
    });

    // ------------------------------------------------------------------------
    // The wide layout centers the switch on the window, not on the remaining space.
    if center_mode {
        let rect = Rect::from_center_size(full_rect.center(), WORKSPACE_SIZE);
        let mut center_ui = ui.new_child(egui::UiBuilder::new().max_rect(rect));
        workspace_switch(&mut center_ui, palette, props.mode, &mode_labels);
    }

    // 1 px `palette.wall` bottom separator line
    ui.painter().line_segment(
        [
            Pos2::new(full_rect.left(), full_rect.bottom() - 0.5),
            Pos2::new(full_rect.right(), full_rect.bottom() - 0.5),
        ],
        Stroke::new(1.0, to_color32(palette.wall)),
    );

    events
}

// ============================================================================
// Crisp Anti-Aliased Studio Vector Icon Painters
// ============================================================================

fn draw_icon_sidebar(p: &egui::Painter, center: Pos2, c: Color32, left_side: bool, filled: bool) {
    let r = Rect::from_center_size(center, Vec2::new(13.0, 10.5));
    p.rect_stroke(
        r,
        CornerRadius::same(2),
        Stroke::new(1.3, c),
        egui::StrokeKind::Inside,
    );
    let sx = if left_side {
        r.left() + 4.4
    } else {
        r.right() - 4.4
    };
    p.line_segment(
        [Pos2::new(sx, r.top() + 0.8), Pos2::new(sx, r.bottom() - 0.8)],
        Stroke::new(1.1, c),
    );
    if filled {
        let col_r = if left_side {
            Rect::from_min_max(r.min + Vec2::splat(1.4), Pos2::new(sx - 0.4, r.max.y - 1.4))
        } else {
            Rect::from_min_max(Pos2::new(sx + 0.4, r.min.y + 1.4), r.max - Vec2::splat(1.4))
        };
        p.rect_filled(col_r, CornerRadius::same(1), c.gamma_multiply(0.55));
    }
}

fn draw_icon_import(p: &egui::Painter, center: Pos2, c: Color32) {
    let s = Stroke::new(1.35, c);
    // Downward arrow into studio tray
    p.line_segment(
        [Pos2::new(center.x, center.y - 4.8), Pos2::new(center.x, center.y + 1.6)],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x - 2.8, center.y - 1.0),
            Pos2::new(center.x, center.y + 1.8),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x + 2.8, center.y - 1.0),
            Pos2::new(center.x, center.y + 1.8),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x - 4.8, center.y + 2.0),
            Pos2::new(center.x - 4.8, center.y + 4.5),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x - 4.8, center.y + 4.5),
            Pos2::new(center.x + 4.8, center.y + 4.5),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x + 4.8, center.y + 4.5),
            Pos2::new(center.x + 4.8, center.y + 2.0),
        ],
        s,
    );
}

fn draw_icon_grid(p: &egui::Painter, center: Pos2, c: Color32) {
    let s = Stroke::new(1.25, c);
    for dy in [-3.1f32, 3.1] {
        for dx in [-3.1f32, 3.1] {
            let cell = Rect::from_center_size(center + Vec2::new(dx, dy), Vec2::splat(4.6));
            p.rect_stroke(cell, CornerRadius::same(1), s, egui::StrokeKind::Inside);
        }
    }
}

fn draw_icon_light_table(p: &egui::Painter, center: Pos2, c: Color32) {
    // 35mm sprocketed filmstrip on lightbox pad
    let outer = Rect::from_center_size(center, Vec2::new(13.5, 10.5));
    p.rect_stroke(
        outer,
        CornerRadius::same(2),
        Stroke::new(1.25, c),
        egui::StrokeKind::Inside,
    );
    let gate = Rect::from_center_size(center, Vec2::new(8.5, 5.2));
    p.rect_filled(gate, CornerRadius::same(1), c.gamma_multiply(0.35));
    for k in [-4.0f32, 0.0, 4.0] {
        p.line_segment(
            [
                Pos2::new(center.x + k - 0.8, outer.top() + 1.7),
                Pos2::new(center.x + k + 0.8, outer.top() + 1.7),
            ],
            Stroke::new(1.1, c),
        );
        p.line_segment(
            [
                Pos2::new(center.x + k - 0.8, outer.bottom() - 1.7),
                Pos2::new(center.x + k + 0.8, outer.bottom() - 1.7),
            ],
            Stroke::new(1.1, c),
        );
    }
}

fn draw_icon_crop(p: &egui::Painter, center: Pos2, c: Color32) {
    let s = Stroke::new(1.4, c);
    // Overlapping Capture One crop L-arms
    p.line_segment(
        [
            Pos2::new(center.x - 3.2, center.y - 5.2),
            Pos2::new(center.x - 3.2, center.y + 3.2),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x - 3.2, center.y + 3.2),
            Pos2::new(center.x + 5.2, center.y + 3.2),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x - 5.2, center.y - 3.2),
            Pos2::new(center.x + 3.2, center.y - 3.2),
        ],
        s,
    );
    p.line_segment(
        [
            Pos2::new(center.x + 3.2, center.y - 3.2),
            Pos2::new(center.x + 3.2, center.y + 5.2),
        ],
        s,
    );
}

fn draw_icon_sort_arrow(p: &egui::Painter, center: Pos2, c: Color32, ascending: bool) {
    let s = Stroke::new(1.4, c);
    p.line_segment(
        [Pos2::new(center.x, center.y - 4.8), Pos2::new(center.x, center.y + 4.8)],
        s,
    );
    if ascending {
        p.line_segment(
            [
                Pos2::new(center.x - 3.2, center.y - 1.5),
                Pos2::new(center.x, center.y - 4.8),
            ],
            s,
        );
        p.line_segment(
            [
                Pos2::new(center.x + 3.2, center.y - 1.5),
                Pos2::new(center.x, center.y - 4.8),
            ],
            s,
        );
    } else {
        p.line_segment(
            [
                Pos2::new(center.x - 3.2, center.y + 1.5),
                Pos2::new(center.x, center.y + 4.8),
            ],
            s,
        );
        p.line_segment(
            [
                Pos2::new(center.x + 3.2, center.y + 1.5),
                Pos2::new(center.x, center.y + 4.8),
            ],
            s,
        );
    }
}

fn draw_icon_undo_redo(p: &egui::Painter, center: Pos2, c: Color32, is_redo: bool) {
    let s = Stroke::new(1.45, c);
    let sign = if is_redo { 1.0f32 } else { -1.0f32 };
    // Smooth 12-segment curved U-turn arrow
    let arc_c = Pos2::new(center.x - sign * 0.6, center.y + 1.2);
    let r = 4.2f32;
    let pts: Vec<Pos2> = (0..=10)
        .map(|k| {
            let t = k as f32 / 10.0;
            // Angle from bottom-opposite around top to tip
            let a_deg = if is_redo {
                215.0 - t * 185.0
            } else {
                -35.0 + t * 185.0
            };
            let rad = a_deg.to_radians();
            Pos2::new(arc_c.x + r * rad.cos(), arc_c.y - r * rad.sin())
        })
        .collect();
    if let Some(&tip) = pts.last() {
        p.add(Shape::line(pts, s));
        p.line_segment([tip, Pos2::new(tip.x - sign * 3.4, tip.y - 1.2)], s);
        p.line_segment([tip, Pos2::new(tip.x - sign * 0.6, tip.y - 3.6)], s);
    }
}

fn draw_icon_fullscreen(p: &egui::Painter, center: Pos2, c: Color32, is_fs: bool) {
    let s = Stroke::new(1.35, c);
    let d = 4.6f32;
    let arm = 2.8f32;
    for (sx, sy) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        if !is_fs {
            let corner = Pos2::new(center.x + sx * d, center.y + sy * d);
            p.line_segment([corner, Pos2::new(corner.x - sx * arm, corner.y)], s);
            p.line_segment([corner, Pos2::new(corner.x, corner.y - sy * arm)], s);
        } else {
            let inner = Pos2::new(center.x + sx * 1.8, center.y + sy * 1.8);
            p.line_segment([inner, Pos2::new(inner.x + sx * arm, inner.y)], s);
            p.line_segment([inner, Pos2::new(inner.x, inner.y + sy * arm)], s);
        }
    }
}

// ============================================================================
// `22 px` Zero-Ellipsis `BottomInfoStrip`
// ============================================================================

pub struct BottomInfoProps<'a> {
    pub exif_text: &'a str,
    pub developed: bool,
    pub film_short: &'a str,
    pub paper_short: Option<&'a str>,
    pub file_name: &'a str,
    pub rating: &'a mut u8,
    pub color_label: &'a mut ColourLabel,
    pub batch_progress: Option<(usize, usize)>,
    pub zoom_percent: Option<f32>,
    pub is_fit_zoom: bool,
    pub cursor_rgb: Option<[u8; 3]>,
    pub gpu_busy: bool,
    pub zero_copy_gpu: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BottomInfoOutcome {
    pub meta_changed: bool,
    pub toggle_zoom_100: bool,
}

/// `22 px` `BottomInfoStrip` (`MacInfoStrip.swift`):
/// Enforces zero-ellipsis by measuring every segment and dropping lower-priority segments whole.
pub fn show_bottom_info_strip(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    props: BottomInfoProps<'_>,
) -> BottomInfoOutcome {
    let mut out = BottomInfoOutcome::default();
    let rect = ui.max_rect();
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, to_color32(palette.panel));
    ui.painter().line_segment(
        [
            Pos2::new(rect.left(), rect.top() + 0.5),
            Pos2::new(rect.right(), rect.top() + 0.5),
        ],
        Stroke::new(1.0, to_color32(palette.wall)),
    );

    let w = rect.width();
    let font_num = ui_font(10.5, Weight::Medium);
    let font_ui = ui_font(11.0, Weight::Medium);
    let cy = rect.center().y;

    let mut left_x = rect.left() + 8.0;

    // 1. Leading Zoom Percentage Pill (`FIT 24%` / `100%`, click toggles Fit <-> 100%)
    if let Some(z_pct) = props.zoom_percent {
        let z_str = if props.is_fit_zoom {
            format!("{} {:.0}%", i18n.tr("Fit").to_uppercase(), z_pct)
        } else {
            format!("{z_pct:.0}%")
        };
        let zg = ui
            .painter()
            .layout_no_wrap(z_str, font_num.clone(), to_color32(palette.text));
        let z_rect = Rect::from_min_size(
            Pos2::new(left_x, cy - 8.0),
            Vec2::new(zg.size().x + 12.0, 16.0),
        );
        let z_resp = ui.interact(
            z_rect,
            ui.make_persistent_id("info_zoom_pill"),
            Sense::click(),
        );
        if z_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let z_bg = if z_resp.hovered() {
            to_color32(palette.card_hover())
        } else {
            to_color32(palette.card)
        };
        ui.painter()
            .rect_filled(z_rect, CornerRadius::same(4), z_bg);
        ui.painter().galley(
            Pos2::new(z_rect.left() + 6.0, cy - zg.size().y * 0.5),
            zg,
            to_color32(palette.text),
        );
        let zoom_tip = crate::views::tr_quad(
            i18n,
            "Click to toggle Fit / 100% (Ctrl+0 / .)",
            "Click to toggle Fit / 100% (Ctrl+0 / .)",
            "点击切换适应窗口 / 100% 视图 (Ctrl+0 / .)",
            "點擊切換適應視窗 / 100% 檢視 (Ctrl+0 / .)",
            "クリックで全体表示 / 100% を切替 (Ctrl+0 / .)",
        );
        if z_resp.on_hover_text(zoom_tip).clicked() {
            out.toggle_zoom_100 = true;
        }
        left_x = z_rect.right() + 10.0;
    }

    // 2. EXIF (`focal · aperture · shutter · ISO`)
    if w >= 720.0 && !props.exif_text.is_empty() {
        let g = ui.painter().layout_no_wrap(
            props.exif_text.to_owned(),
            font_num.clone(),
            to_color32(palette.dim),
        );
        let gw = g.size().x;
        if left_x + gw < rect.right() - 220.0 {
            ui.painter().galley(
                Pos2::new(left_x, cy - g.size().y * 0.5),
                g,
                to_color32(palette.dim),
            );
            left_x += gw + 12.0;
        }
    }

    // 3. Film / Paper + Zero-Copy GPU Status Indicator
    if w >= 520.0 {
        let is_developing = props.gpu_busy || props.batch_progress.is_some();
        let dot_c = if is_developing {
            ui.ctx().request_repaint();
            to_color32(palette.accent)
        } else if props.developed {
            Color32::from_rgb(0x66, 0xC4, 0x78)
        } else {
            to_color32(palette.dim)
        };
        ui.painter()
            .circle_filled(Pos2::new(left_x + 3.5, cy), 3.2, dot_c);
        left_x += 10.0;

        let status_txt = if let Some((done, total)) = props.batch_progress {
            format!("{} {done}/{total}", i18n.tr("Developing"))
        } else if props.gpu_busy {
            format!("{}…", i18n.tr("Developing"))
        } else if !props.developed {
            i18n.tr("No Film Simulation")
        } else if w >= 660.0 {
            if let Some(p) = props.paper_short {
                format!("{} · {} · {p}", i18n.tr("Developed"), props.film_short)
            } else {
                format!("{} · {}", i18n.tr("Developed"), props.film_short)
            }
        } else {
            format!("{} · {}", i18n.tr("Developed"), props.film_short)
        };

        let status_col = if is_developing {
            to_color32(palette.accent)
        } else {
            to_color32(palette.secondary_text)
        };
        let g = ui
            .painter()
            .layout_no_wrap(status_txt, font_ui.clone(), status_col);
        let gw = g.size().x;
        if left_x + gw < rect.right() - 140.0 {
            ui.painter()
                .galley(Pos2::new(left_x, cy - g.size().y * 0.5), g, status_col);
            left_x += gw + 10.0;
        }

        // Zero-Copy `GPU 16f` badge when running native Direct3D 12 `Rgba16Float` viewport
        if props.zero_copy_gpu && !is_developing && w >= 880.0 {
            let gpu_lbl = crate::views::tr_quad(
                i18n,
                "GPU 16f",
                "GPU 16f",
                "GPU 16位浮点",
                "GPU 16位浮點",
                "GPU 16f",
            );
            let gpu_g = ui.painter().layout_no_wrap(
                gpu_lbl,
                ui_font(9.5, Weight::Medium),
                to_color32(palette.dim),
            );
            let b_rect = Rect::from_min_size(
                Pos2::new(left_x, cy - 7.5),
                Vec2::new(gpu_g.size().x + 10.0, 15.0),
            );
            if b_rect.right() < rect.right() - 180.0 {
                ui.painter().rect_filled(
                    b_rect,
                    CornerRadius::same(3),
                    to_color32(palette.recessed_track()),
                );
                ui.painter().galley(
                    Pos2::new(b_rect.left() + 5.0, cy - gpu_g.size().y * 0.5),
                    gpu_g,
                    to_color32(palette.dim),
                );
                let gpu_tip = crate::views::tr_quad(
                    i18n,
                    "Direct3D 12 Zero-Copy Rgba16Float Viewport",
                    "Direct3D 12 Zero-Copy Rgba16Float Viewport",
                    "Direct3D 12 零拷贝 Rgba16Float 16位浮点视口管线",
                    "Direct3D 12 零拷貝 Rgba16Float 16位浮點視口管線",
                    "Direct3D 12 ゼロコピー Rgba16Float ビューポート",
                );
                ui.interact(b_rect, ui.make_persistent_id("info_gpu_16f_badge"), Sense::hover())
                    .on_hover_text(gpu_tip);
                left_x = b_rect.right() + 10.0;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Trailing: Colour Swatch + Interactive 5-Star Rating + Cursor RGB/Density
    // ------------------------------------------------------------------------
    let mut right_x = rect.right() - 10.0;

    // Colour Swatch picker
    let sw_rect = Rect::from_center_size(Pos2::new(right_x - 8.0, cy), Vec2::splat(14.0));
    let sw_resp = ui.interact(
        sw_rect,
        ui.make_persistent_id("info_col_sw"),
        Sense::click(),
    );
    if sw_resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
    }
    if let Some(col) = colour_label_rgb(*props.color_label) {
        ui.painter().circle_filled(sw_rect.center(), 4.5, col);
    } else {
        ui.painter().circle_stroke(
            sw_rect.center(),
            4.5,
            Stroke::new(1.0, to_color32(palette.dim)),
        );
    }
    if sw_resp
        .on_hover_text(format!("{} (- / * / +)", i18n.tr("Cycle Colour Label")))
        .clicked()
    {
        *props.color_label = match *props.color_label {
            ColourLabel::None => ColourLabel::Red,
            ColourLabel::Red => ColourLabel::Orange,
            ColourLabel::Orange => ColourLabel::Yellow,
            ColourLabel::Yellow => ColourLabel::Green,
            ColourLabel::Green => ColourLabel::Blue,
            ColourLabel::Blue => ColourLabel::Pink,
            ColourLabel::Pink => ColourLabel::Purple,
            ColourLabel::Purple => ColourLabel::None,
        };
        out.meta_changed = true;
    }
    right_x -= 22.0;

    // Interactive 5-star rating
    for star in (1..=5u8).rev() {
        let s_rect = Rect::from_center_size(Pos2::new(right_x - 6.0, cy), Vec2::new(12.0, 16.0));
        let s_resp = ui.interact(
            s_rect,
            ui.make_persistent_id(("info_star", star)),
            Sense::click(),
        );
        if s_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        let lit = *props.rating >= star;
        ui.painter().text(
            s_rect.center(),
            Align2::CENTER_CENTER,
            if lit { "★" } else { "·" },
            FontId::new(if lit { 11.0 } else { 13.0 }, FontFamily::Proportional),
            if lit {
                to_color32(palette.text)
            } else {
                to_color32(palette.dim)
            },
        );
        if s_resp.clicked() {
            *props.rating = if *props.rating == star { 0 } else { star };
            out.meta_changed = true;
        }
        right_x -= 12.0;
    }

    // Live Cursor RGB + Optical Density `D` tabular readout (`R 214 G 178 B 146 · D 0.18`)
    if w >= 920.0 {
        if let Some([r, g, b]) = props.cursor_rgb {
            let to_lin = |v: u8| -> f32 {
                let s = (v as f32) / 255.0;
                if s <= 0.04045 {
                    s / 12.92
                } else {
                    ((s + 0.055) / 1.055).powf(2.4)
                }
            };
            let y_lin = (0.2126 * to_lin(r) + 0.7152 * to_lin(g) + 0.0722 * to_lin(b)).max(1e-4);
            let density = (-y_lin.log10()).clamp(0.0, 4.0);
            let rgb_txt = format!("R{r:3} G{g:3} B{b:3} · D{density:4.2}");
            let rg = ui.painter().layout_no_wrap(
                rgb_txt,
                font_num,
                to_color32(palette.secondary_text),
            );
            let needed = rg.size().x + 22.0;
            if right_x - left_x > needed + 110.0 {
                right_x -= 10.0;
                let gx = right_x - rg.size().x;
                ui.painter().galley(
                    Pos2::new(gx, cy - rg.size().y * 0.5),
                    rg,
                    to_color32(palette.secondary_text),
                );
                // Live sampled RGB swatch dot beside readout
                let sw_x = gx - 7.0;
                ui.painter()
                    .circle_filled(Pos2::new(sw_x, cy), 3.6, Color32::from_rgb(r, g, b));
                ui.painter().circle_stroke(
                    Pos2::new(sw_x, cy),
                    3.6,
                    Stroke::new(0.8, Color32::from_white_alpha(90)),
                );
                right_x = sw_x - 10.0;
            }
        }
    }

    // Centered (or non-overlapping) Filename — dropped whole if space is insufficient!
    let name_g =
        ui.painter()
            .layout_no_wrap(props.file_name.to_owned(), font_ui, to_color32(palette.text));
    let nw = name_g.size().x;
    if right_x - left_x >= nw + 12.0 {
        let ideal_x = (rect.center().x - nw * 0.5).clamp(left_x + 6.0, right_x - nw - 6.0);
        ui.painter().galley(
            Pos2::new(ideal_x, cy - name_g.size().y * 0.5),
            name_g,
            to_color32(palette.text),
        );
    }

    out
}
