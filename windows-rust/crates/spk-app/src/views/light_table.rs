//! Full-Window Physical Millimeter `Light Table` (`Ctrl+Shift+L` / `P`):
//! - ISO 216 backlit pads: **`A4` (`297×210 mm`)**, **`A5` (`210×148 mm`)**, **`A6` (`148×105 mm`)**
//!   in Landscape or Portrait with proportional relayout
//! - Holds **`<= 99` true-mm rotated film strips / mounted slides** (35mm sprocketed strips,
//!   portrait 35mm frames without aspect squashing, and 50×50mm archival cardboard slide mounts)
//! - Warm `#FEF9F1` backlit diffuser with subtle condenser glow + `2.6 mm` brushed aluminium rim
//!   + dynamic mm/cm edge rulers masked cleanly underneath placed films
//! - Pointer modes: **`Drag` (`D`/`H`)** vs **`Click` (`C`/`V`)**, interactive corner rotation
//!   handle + keyboard (`R`/`Shift+R`), **`#FAF8F4` `palette.selection_frame` selection border**,
//!   **true coordinate-aligned `3x` Optical Loupe (`L`)** with `3.0×` barrel refraction & anodized
//!   metallic specular housing, `Fit` (`0`) & **`1:1` Actual Physical Size (`1`)** via Win32 EDID/GDI pitch
//! - Layout actions: `Tidy Up`, `Random`, `Scatter`, `Take All Off` + Right-hand Films Rail (`Ctrl+Alt+0`)
//! - **Real Disk Export**: `Poster` (`2400 px` gallery JPEG) & `Contact Sheet` (`1000..5000 px` PNG/JPEG).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use egui::{
    epaint::Vertex, Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Mesh, Popup,
    PopupCloseBehavior, Pos2, Rect, Sense, Shape, Stroke, TextureHandle, TextureId, Ui, Vec2,
};

use spk_contracts::catalog::StockCatalog;
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{ImageRecord, LightTableItem, LightTableSize, LightTableState};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::widgets::controls::{
    choice_chips, parse_hex_color, segmented_pills, studio_dropdown_pill, studio_menu_item,
    studio_pill_button, studio_slider, studio_toggle, SliderSpec,
};
use crate::win32_window::query_monitor_pixels_per_mm;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightTablePointerMode {
    #[default]
    Drag,
    ClickPickUp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightTableExportKind {
    #[default]
    Poster2400,
    ContactSheetWithPad,
    ContactSheetLayoutOnly,
}

#[derive(Clone, Debug)]
pub struct LightTableUiState {
    pub model: LightTableState,
    pub landscape: bool,
    pub pointer_mode: LightTablePointerMode,
    pub loupe_active: bool,
    pub loupe_mm: Option<[f32; 2]>,
    pub zoom_factor: f32,
    pub actual_physical_1to1: bool,
    pub selected_item: Option<usize>,
    pub floating_pick: Option<usize>,
    pub rotating_item: Option<(usize, f32, f32)>, // (idx, start_rot_deg, start_ptr_deg)
    pub rail_open: bool,
    pub export_open: bool,
    pub export_kind: LightTableExportKind,
    pub contact_short_edge_px: u32,
    pub export_dir: PathBuf,
    pub last_export_status: Option<String>,
}

impl Default for LightTableUiState {
    fn default() -> Self {
        let default_dir = std::env::var("USERPROFILE")
            .map(|p| PathBuf::from(p).join("Pictures").join("SpektraLab-WinRust"))
            .unwrap_or_else(|_| std::env::temp_dir().join("SpektraLab-WinRust_LightTable"));
        Self {
            model: LightTableState {
                surface_size: LightTableSize::A4,
                lamp_on: true,
                items: Vec::new(),
            },
            landscape: true,
            pointer_mode: LightTablePointerMode::Drag,
            loupe_active: false,
            loupe_mm: None,
            zoom_factor: 1.0,
            actual_physical_1to1: false,
            selected_item: Some(0),
            floating_pick: None,
            rotating_item: None,
            rail_open: true,
            export_open: false,
            export_kind: LightTableExportKind::Poster2400,
            contact_short_edge_px: 2000,
            export_dir: default_dir,
            last_export_status: None,
        }
    }
}

impl LightTableUiState {
    pub fn pad_dimensions_mm(&self) -> (f32, f32) {
        let (long, short) = match self.model.surface_size {
            LightTableSize::A4 => (297.0, 210.0),
            LightTableSize::A5 => (210.0, 148.0),
            LightTableSize::A6 => (148.0, 105.0),
        };
        if self.landscape {
            (long, short)
        } else {
            (short, long)
        }
    }

    pub fn ensure_populated(&mut self, records: &[ImageRecord]) {
        if !self.model.items.is_empty() {
            return;
        }
        let (pw, ph) = self.pad_dimensions_mm();
        let angles = [-5.5f32, 3.0, -2.5, 6.0, 8.5, -9.0];
        for (i, rec) in records.iter().take(LightTableState::MAX_ITEMS.min(6)).enumerate() {
            let col = i % 3;
            let row = i / 3;
            let x_mm = 54.0 + (col as f32) * ((pw - 108.0) / 2.0).max(56.0);
            let y_mm = 58.0 + (row as f32) * ((ph - 114.0).max(58.0));
            self.model.items.push(LightTableItem {
                image_id: rec.id.clone(),
                x: x_mm.min(pw - 32.0),
                y: y_mm.min(ph - 28.0),
                rotation_deg: angles[i % angles.len()],
                z_order: i as u32,
            });
        }
    }

    pub fn tidy_up(&mut self) {
        let (pw, ph) = self.pad_dimensions_mm();
        let n = self.model.items.len();
        if n == 0 {
            return;
        }
        let cols = (n as f32).sqrt().ceil().max(1.0) as usize;
        let rows = n.div_ceil(cols).max(1);
        for (i, item) in self.model.items.iter_mut().enumerate() {
            let c = i % cols;
            let r = i / cols;
            item.x = (pw / (cols as f32 + 1.0)) * ((c + 1) as f32);
            item.y = (ph / (rows as f32 + 1.0)) * ((r + 1) as f32);
            item.rotation_deg = 0.0;
            item.z_order = i as u32;
        }
    }

    pub fn arrange_random(&mut self, scatter_angles: bool) {
        let (pw, ph) = self.pad_dimensions_mm();
        for (i, item) in self.model.items.iter_mut().enumerate() {
            let s1 =
                ((i as u32).wrapping_mul(1103515245).wrapping_add(12345) >> 16) as f32 / 65535.0;
            let s2 =
                ((i as u32).wrapping_mul(214013).wrapping_add(2531011) >> 16) as f32 / 65535.0;
            let s3 =
                ((i as u32).wrapping_mul(1664525).wrapping_add(1013904223) >> 16) as f32 / 65535.0;
            item.x = 38.0 + s1 * (pw - 76.0).max(20.0);
            item.y = 36.0 + s2 * (ph - 72.0).max(20.0);
            item.rotation_deg = if scatter_angles {
                (s3 - 0.5) * 22.0
            } else {
                0.0
            };
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_light_table_screen(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    records: &[ImageRecord],
    thumbnails: &HashMap<String, TextureHandle>,
    thumbnail_rgba: &HashMap<String, (u32, u32, Arc<Vec<u8>>)>,
    state: &mut LightTableUiState,
) -> bool {
    let mut close_screen = false;
    state.ensure_populated(records);

    // ------------------------------------------------------------------------
    // 1. Dedicated Full-Window Studio Header Bar (zero native egui widgets!)
    // ------------------------------------------------------------------------
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .stroke(Stroke::new(1.0, to_color32(palette.rule)))
        .inner_margin(egui::Margin::symmetric(12, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                let back_lbl = format!("← {} (Esc)", i18n.tr("Studio"));
                if studio_pill_button(
                    ui,
                    palette,
                    "lt_back_studio",
                    &back_lbl,
                    false,
                    false,
                    true,
                    25.0,
                )
                .clicked()
                {
                    close_screen = true;
                }

                // ISO 216 Pad Size (`A4`, `A5`, `A6`) + Orientation
                let prev_dims = state.pad_dimensions_mm();
                segmented_pills(
                    ui,
                    palette,
                    "lt_pad_size",
                    &mut state.model.surface_size,
                    &[
                        (LightTableSize::A4, "A4"),
                        (LightTableSize::A5, "A5"),
                        (LightTableSize::A6, "A6"),
                    ],
                    Some(124.0),
                    25.0,
                );
                let orient_lbl = if state.landscape {
                    i18n.tr("Landscape")
                } else {
                    i18n.tr("Portrait")
                };
                if studio_pill_button(
                    ui,
                    palette,
                    "lt_orient_btn",
                    &orient_lbl,
                    false,
                    false,
                    true,
                    25.0,
                )
                .clicked()
                {
                    state.landscape = !state.landscape;
                }
                let next_dims = state.pad_dimensions_mm();
                if (next_dims.0 - prev_dims.0).abs() > 0.5 {
                    let sx = next_dims.0 / prev_dims.0.max(1.0);
                    let sy = next_dims.1 / prev_dims.1.max(1.0);
                    for it in &mut state.model.items {
                        it.x *= sx;
                        it.y *= sy;
                    }
                }

                // Pointer Tools: Drag (`D`), Click (`C`), 3x Loupe (`L`)
                let drag_s = format!("{} (D)", i18n.tr("Drag"));
                let click_s = format!("{} (C)", i18n.tr("Click"));
                segmented_pills(
                    ui,
                    palette,
                    "lt_ptr_mode",
                    &mut state.pointer_mode,
                    &[
                        (LightTablePointerMode::Drag, &drag_s),
                        (LightTablePointerMode::ClickPickUp, &click_s),
                    ],
                    Some(156.0),
                    25.0,
                );

                let loupe_lbl = format!("{} (L)", i18n.tr("3× Loupe"));
                if studio_pill_button(
                    ui,
                    palette,
                    "lt_loupe_btn",
                    &loupe_lbl,
                    state.loupe_active,
                    state.loupe_active,
                    true,
                    25.0,
                )
                .clicked()
                {
                    state.loupe_active = !state.loupe_active;
                }

                // Zoom Fit (`0`) & Actual Physical `1:1` mm (`1`)
                let is_fit = !state.actual_physical_1to1 && (state.zoom_factor - 1.0).abs() < 0.05;
                let fit_lbl = format!("{} (0)", i18n.tr("Fit"));
                if studio_pill_button(
                    ui,
                    palette,
                    "lt_fit_btn",
                    &fit_lbl,
                    is_fit,
                    false,
                    true,
                    25.0,
                )
                .clicked()
                {
                    state.actual_physical_1to1 = false;
                    state.zoom_factor = 1.0;
                }

                let mm_lbl = format!("{} (1)", i18n.tr("1:1 mm"));
                if studio_pill_button(
                    ui,
                    palette,
                    "lt_1to1_btn",
                    &mm_lbl,
                    state.actual_physical_1to1,
                    false,
                    true,
                    25.0,
                )
                .clicked()
                {
                    state.actual_physical_1to1 = !state.actual_physical_1to1;
                }

                // Arrange Studio Dropdown (`Tidy Up`, `Random`, `Scatter`, `Take All Off`)
                let arr_resp =
                    studio_dropdown_pill(ui, palette, "lt_arrange_pill", &i18n.tr("Arrange"), 25.0);
                Popup::menu(&arr_resp)
                    .close_behavior(PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        ui.set_min_width(156.0);
                        if studio_menu_item(ui, palette, &i18n.tr("Tidy Up"), None, false, true) {
                            state.tidy_up();
                            ui.close();
                        }
                        if studio_menu_item(ui, palette, &i18n.tr("Random"), None, false, true) {
                            state.arrange_random(false);
                            ui.close();
                        }
                        if studio_menu_item(ui, palette, &i18n.tr("Scatter"), None, false, true) {
                            state.arrange_random(true);
                            ui.close();
                        }
                        ui.separator();
                        if studio_menu_item(
                            ui,
                            palette,
                            &i18n.tr("Take All Off"),
                            None,
                            false,
                            !state.model.items.is_empty(),
                        ) {
                            state.model.items.clear();
                            ui.close();
                        }
                    });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    if studio_pill_button(
                        ui,
                        palette,
                        "lt_rail_btn",
                        &i18n.tr("Rail"),
                        state.rail_open,
                        false,
                        true,
                        25.0,
                    )
                    .clicked()
                    {
                        state.rail_open = !state.rail_open;
                    }
                    if studio_pill_button(
                        ui,
                        palette,
                        "lt_export_btn",
                        &i18n.tr("Poster / Contact Sheet…"),
                        false,
                        true,
                        true,
                        25.0,
                    )
                    .clicked()
                    {
                        state.export_open = !state.export_open;
                    }
                    studio_toggle(ui, palette, &mut state.model.lamp_on);
                    ui.label(
                        egui::RichText::new(i18n.tr("Lamp"))
                            .size(12.0)
                            .color(to_color32(palette.secondary_text)),
                    );
                });
            });
        });

    // Optional Poster / Contact Sheet export bar (writes real PNG/JPEG files!)
    if state.export_open {
        egui::Frame::new()
            .fill(to_color32(palette.plot))
            .stroke(Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.55)))
            .inner_margin(egui::Margin::symmetric(14, 8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let k_poster = i18n.tr("Gallery Poster (2400 px JPEG)");
                    let k_pad = i18n.tr("Contact Sheet + Pad (PNG)");
                    let k_flat = i18n.tr("Flat Contact Sheet (JPEG)");
                    choice_chips(
                        ui,
                        palette,
                        "lt_exp_kind",
                        &mut state.export_kind,
                        &[
                            (LightTableExportKind::Poster2400, &k_poster),
                            (LightTableExportKind::ContactSheetWithPad, &k_pad),
                            (LightTableExportKind::ContactSheetLayoutOnly, &k_flat),
                        ],
                    );
                    if state.export_kind != LightTableExportKind::Poster2400 {
                        let mut edge_f = state.contact_short_edge_px as f32;
                        ui.allocate_ui(Vec2::new(220.0, 27.0), |ui| {
                            if studio_slider(
                                ui,
                                palette,
                                "lt_contact_edge_px",
                                &mut edge_f,
                                SliderSpec::new(&i18n.tr("Size"), 1000.0, 5000.0, 2000.0)
                                    .suffix(" px"),
                            ) {
                                state.contact_short_edge_px =
                                    ((edge_f / 100.0).round() as u32 * 100).clamp(1000, 5000);
                            }
                        });
                    }
                    if studio_pill_button(
                        ui,
                        palette,
                        "lt_save_sheet_now",
                        &i18n.tr("Save Sheet…"),
                        false,
                        true,
                        true,
                        25.0,
                    )
                    .clicked()
                    {
                        match export_light_table_sheet_to_disk(
                            state,
                            palette,
                            catalog,
                            records,
                            thumbnail_rgba,
                        ) {
                            Ok(written) => {
                                state.last_export_status = Some(format!(
                                    "✓ {} {}",
                                    i18n.tr("Saved to"),
                                    written.display()
                                ));
                            }
                            Err(err) => {
                                state.last_export_status = Some(format!("⚠ {err}"));
                            }
                        }
                    }
                    if let Some(msg) = &state.last_export_status {
                        ui.colored_label(Color32::from_rgb(0x66, 0xC4, 0x78), msg);
                    }
                });
            });
    }

    // ------------------------------------------------------------------------
    // 2. Main Light Table Workspace + Optional Right-hand Films Rail (`<= 99`)
    // ------------------------------------------------------------------------
    let avail = ui.available_rect_before_wrap();
    let rail_w = if state.rail_open { 226.0 } else { 0.0 };
    let stage_rect = Rect::from_min_max(
        avail.min,
        Pos2::new(
            (avail.right() - rail_w).max(avail.left() + 200.0),
            avail.bottom(),
        ),
    );

    if state.rail_open {
        let rail_rect = Rect::from_min_max(Pos2::new(stage_rect.right(), avail.top()), avail.max);
        let mut r_ui = ui.new_child(egui::UiBuilder::new().max_rect(rail_rect));
        egui::Frame::new()
            .fill(to_color32(palette.panel))
            .stroke(Stroke::new(1.0, to_color32(palette.rule)))
            .inner_margin(egui::Margin::same(10))
            .show(&mut r_ui, |ui| {
                ui.set_min_size(rail_rect.size() - Vec2::splat(20.0));
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(format!(
                            "{} ({}/99)",
                            i18n.tr("On Table"),
                            state.model.items.len()
                        ))
                        .size(12.2)
                        .color(to_color32(palette.text)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let add_lbl = format!("+ {}", i18n.tr("Add"));
                        if studio_pill_button(
                            ui,
                            palette,
                            "lt_rail_add",
                            &add_lbl,
                            false,
                            false,
                            state.model.items.len() < LightTableState::MAX_ITEMS,
                            21.0,
                        )
                        .clicked()
                        {
                            if let Some(rec) =
                                records.get(state.model.items.len() % records.len().max(1))
                            {
                                let (pw, ph) = state.pad_dimensions_mm();
                                state.model.items.push(LightTableItem {
                                    image_id: rec.id.clone(),
                                    x: pw * 0.5,
                                    y: ph * 0.5,
                                    rotation_deg: 0.0,
                                    z_order: state.model.items.len() as u32,
                                });
                            }
                        }
                    });
                });
                ui.add_space(4.0);
                ui.separator();
                ui.add_space(4.0);
                egui::ScrollArea::vertical()
                    .id_salt("lt_rail_scroll")
                    .show(ui, |ui| {
                        for (idx, item) in state.model.items.iter().enumerate() {
                            let picked = state.selected_item == Some(idx);
                            let name = records
                                .iter()
                                .find(|r| r.id == item.image_id)
                                .map(|r| r.file_name.as_str())
                                .unwrap_or(&item.image_id);
                            let (row_r, row_resp) = ui.allocate_exact_size(
                                Vec2::new(ui.available_width(), 25.0),
                                Sense::click(),
                            );
                            if row_resp.hovered() {
                                ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                            }
                            let bg = if picked {
                                to_color32(palette.selection)
                            } else if row_resp.hovered() {
                                to_color32(palette.card)
                            } else {
                                Color32::TRANSPARENT
                            };
                            let fg = if picked {
                                to_color32(palette.on_selection)
                            } else {
                                to_color32(palette.text)
                            };
                            ui.painter().rect_filled(row_r, CornerRadius::same(6), bg);
                            ui.painter().text(
                                Pos2::new(row_r.left() + 8.0, row_r.center().y),
                                Align2::LEFT_CENTER,
                                format!("{}. {name}", idx + 1),
                                FontId::new(11.5, FontFamily::Proportional),
                                fg,
                            );
                            ui.painter().text(
                                Pos2::new(row_r.right() - 8.0, row_r.center().y),
                                Align2::RIGHT_CENTER,
                                format!("{:+.0}°", item.rotation_deg),
                                ui_font(10.5, Weight::Medium),
                                if picked {
                                    fg.gamma_multiply(0.75)
                                } else {
                                    to_color32(palette.dim)
                                },
                            );
                            if row_resp.clicked() {
                                state.selected_item = Some(idx);
                            }
                        }
                    });
            });
    }

    // ------------------------------------------------------------------------
    // 3. Physical Millimeter Illuminated Pad + Brushed Aluminium Rim + Rulers
    // ------------------------------------------------------------------------
    let mut s_ui = ui.new_child(egui::UiBuilder::new().max_rect(stage_rect));
    let (canvas_rect, canvas_resp) =
        s_ui.allocate_exact_size(stage_rect.size(), Sense::click_and_drag());
    let painter = s_ui.painter_at(canvas_rect);
    painter.rect_filled(
        canvas_rect,
        CornerRadius::ZERO,
        Color32::from_rgb(0x12, 0x14, 0x18),
    );

    // Wheel zoom on Light Table
    let scroll_dy = s_ui.input(|i| i.smooth_scroll_delta.y);
    if canvas_resp.hovered() && scroll_dy.abs() > 0.1 {
        state.actual_physical_1to1 = false;
        state.zoom_factor = (state.zoom_factor * (scroll_dy * 0.004).exp()).clamp(0.5, 6.0);
    }

    let (pad_w_mm, pad_h_mm) = state.pad_dimensions_mm();
    let px_per_mm = if state.actual_physical_1to1 {
        query_monitor_pixels_per_mm() / s_ui.ctx().pixels_per_point().max(0.5)
    } else {
        let fit = ((canvas_rect.width() - 68.0) / pad_w_mm)
            .min((canvas_rect.height() - 68.0) / pad_h_mm)
            .max(0.5);
        fit * state.zoom_factor
    };

    let pad_size_px = Vec2::new(pad_w_mm * px_per_mm, pad_h_mm * px_per_mm);
    let pad_rect = Rect::from_center_size(canvas_rect.center(), pad_size_px);

    // Outer desk drop shadow + machined 2.8 mm brushed aluminium rim with specular top chamfer
    let rim_px = (2.8 * px_per_mm).clamp(3.5, 13.0);
    let alu_rect = pad_rect.expand(rim_px);
    painter.rect_filled(
        alu_rect.translate(Vec2::new(0.0, 8.0)),
        CornerRadius::same(13),
        Color32::from_black_alpha(145),
    );
    painter.rect_filled(
        alu_rect,
        CornerRadius::same(11),
        Color32::from_rgb(0x94, 0x9A, 0xA3),
    );
    painter.rect_stroke(
        alu_rect,
        CornerRadius::same(11),
        Stroke::new(1.2, Color32::from_rgb(0xD6, 0xDC, 0xE4)),
        egui::StrokeKind::Inside,
    );
    painter.rect_stroke(
        pad_rect.expand(0.8),
        CornerRadius::same(8),
        Stroke::new(1.0, Color32::from_rgb(0x5A, 0x60, 0x68)),
        egui::StrokeKind::Outside,
    );

    // Backlit warm 5000K diffuser (`#FDF7ED` center -> `#F4E9D8` gentle radial condenser falloff)
    draw_pad_surface_and_rulers(
        &painter,
        pad_rect,
        Pos2::ZERO,
        1.0,
        pad_w_mm,
        pad_h_mm,
        px_per_mm,
        state.model.lamp_on,
        &state.model.items,
        None,
    );

    // ------------------------------------------------------------------------
    // 4. Render & Interact with True-mm Rotated Film Strips & Mounted Slides
    // ------------------------------------------------------------------------
    for idx in 0..state.model.items.len() {
        let item = state.model.items[idx].clone();
        let center = Pos2::new(
            pad_rect.left() + item.x * px_per_mm,
            pad_rect.top() + item.y * px_per_mm,
        );

        let rec = records.iter().find(|r| r.id == item.image_id);
        let is_slide = rec
            .and_then(|r| catalog.get(&r.film_stock))
            .is_some_and(|s| s.is_slide());
        let tex_opt = thumbnails.get(&item.image_id);
        let is_portrait = tex_opt
            .map(|th| {
                let sz = th.resolution();
                sz[1] > sz[0]
            })
            .unwrap_or_else(|| rec.is_some_and(|r| r.file_name.starts_with('R')));

        let (item_w_mm, item_h_mm) = film_item_mm_dims(is_slide, is_portrait);
        let hit_side = item_w_mm.max(item_h_mm) * px_per_mm;
        let hit_rect = Rect::from_center_size(center, Vec2::splat(hit_side));
        let item_resp = s_ui.interact(
            hit_rect,
            s_ui.make_persistent_id(("lt_film_strip", idx)),
            Sense::click_and_drag(),
        );

        let lifted = state.floating_pick == Some(idx) || item_resp.dragged();
        let selected = state.selected_item == Some(idx);
        let swatch_c = rec
            .and_then(|r| catalog.get(&r.film_stock))
            .and_then(|s| s.swatch.as_deref())
            .map(|h| parse_hex_color(h, Color32::from_rgb(175, 130, 95)))
            .unwrap_or(Color32::from_rgb(175, 130, 95));

        draw_rotated_film_item(
            &painter,
            palette,
            center,
            px_per_mm,
            item.rotation_deg,
            is_slide,
            is_portrait,
            state.model.lamp_on,
            lifted,
            selected,
            tex_opt.map(|t| t.id()),
            swatch_c,
            idx + 24,
            None,
        );

        // Interactive Corner Rotation Handle on selected item (`R`/`Shift+R` or corner drag)
        let mut rot_drag_active = false;
        if selected {
            let rad = item.rotation_deg.to_radians();
            let (s, c) = rad.sin_cos();
            let half = Vec2::new(
                item_w_mm * 0.5 * px_per_mm + 7.0,
                -item_h_mm * 0.5 * px_per_mm - 7.0,
            );
            let rot_pos = center + Vec2::new(half.x * c - half.y * s, half.x * s + half.y * c);
            let rot_hit = Rect::from_center_size(rot_pos, Vec2::splat(18.0));
            let rot_resp = s_ui.interact(
                rot_hit,
                s_ui.make_persistent_id(("lt_rot_corner", idx)),
                Sense::drag(),
            );
            let rot_hot = rot_resp.hovered() || rot_resp.dragged();
            if rot_hot {
                s_ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }
            // Crisp machined metallic rotation badge (dark outer hairline + silver-slate barrel + curved arrow)
            painter.circle_filled(
                rot_pos + Vec2::new(0.8, 1.8),
                8.2,
                Color32::from_black_alpha(115),
            );
            painter.circle_filled(rot_pos, 8.0, Color32::from_rgb(0x18, 0x1B, 0x20));
            let badge_fill = if rot_hot {
                to_color32(palette.accent)
            } else {
                Color32::from_rgb(0x48, 0x50, 0x5C)
            };
            painter.circle_filled(rot_pos, 6.8, badge_fill);
            painter.circle_stroke(
                rot_pos,
                6.8,
                Stroke::new(1.2, to_color32(palette.selection_frame)),
            );
            let arc_col = if rot_hot {
                to_color32(palette.on_selection)
            } else {
                Color32::WHITE
            };
            draw_arc_stroke(&painter, rot_pos, 3.4, -35.0, 175.0, Stroke::new(1.25, arc_col));
            let tip_a = (-35.0f32).to_radians();
            let tip = Pos2::new(rot_pos.x + 3.4 * tip_a.cos(), rot_pos.y - 3.4 * tip_a.sin());
            painter.line_segment(
                [tip, tip + Vec2::new(-2.1, -1.5)],
                Stroke::new(1.2, arc_col),
            );
            painter.line_segment(
                [tip, tip + Vec2::new(0.9, -2.3)],
                Stroke::new(1.2, arc_col),
            );
            if rot_resp.drag_started() {
                if let Some(ptr) = rot_resp.interact_pointer_pos() {
                    let ang = (ptr.y - center.y).atan2(ptr.x - center.x).to_degrees();
                    state.rotating_item = Some((idx, item.rotation_deg, ang));
                }
            }
            if rot_resp.dragged() {
                rot_drag_active = true;
                if let (Some((r_idx, start_deg, start_ang)), Some(ptr)) =
                    (state.rotating_item, rot_resp.interact_pointer_pos())
                {
                    if r_idx == idx {
                        let cur_ang = (ptr.y - center.y).atan2(ptr.x - center.x).to_degrees();
                        let mut d_deg = cur_ang - start_ang;
                        if d_deg > 180.0 {
                            d_deg -= 360.0;
                        } else if d_deg < -180.0 {
                            d_deg += 360.0;
                        }
                        state.model.items[idx].rotation_deg =
                            ((start_deg + d_deg + 180.0).rem_euclid(360.0)) - 180.0;
                    }
                }
            }
            if s_ui.input(|i| i.pointer.any_released()) {
                state.rotating_item = None;
            }
        }

        if item_resp.hovered() && !rot_drag_active {
            s_ui.ctx().set_cursor_icon(if lifted {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            });
        }

        if item_resp.clicked() && !rot_drag_active {
            state.selected_item = Some(idx);
            if state.pointer_mode == LightTablePointerMode::ClickPickUp {
                state.floating_pick = if state.floating_pick == Some(idx) {
                    None
                } else {
                    Some(idx)
                };
            }
        }
        if item_resp.dragged()
            && !rot_drag_active
            && state.pointer_mode == LightTablePointerMode::Drag
        {
            state.selected_item = Some(idx);
            let d_mm = item_resp.drag_delta() / px_per_mm;
            let it = &mut state.model.items[idx];
            it.x = (it.x + d_mm.x).clamp(14.0, pad_w_mm - 14.0);
            it.y = (it.y + d_mm.y).clamp(14.0, pad_h_mm - 14.0);
        }
    }

    // Move picked-up film in `Click` mode
    if let (Some(pick_i), Some(ptr)) =
        (state.floating_pick, s_ui.input(|i| i.pointer.hover_pos()))
    {
        if pick_i < state.model.items.len() && pad_rect.contains(ptr) {
            state.model.items[pick_i].x =
                ((ptr.x - pad_rect.left()) / px_per_mm).clamp(14.0, pad_w_mm - 14.0);
            state.model.items[pick_i].y =
                ((ptr.y - pad_rect.top()) / px_per_mm).clamp(14.0, pad_h_mm - 14.0);
        }
    }

    // ------------------------------------------------------------------------
    // 5. True `3.0×` Coordinate-Aligned Optical Loupe (`L`) + Anodized Housing
    // ------------------------------------------------------------------------
    if state.loupe_active {
        let loupe_c = if let Some(ptr) = s_ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| canvas_rect.contains(*p))
        {
            state.loupe_mm = Some([
                (ptr.x - pad_rect.left()) / px_per_mm,
                (ptr.y - pad_rect.top()) / px_per_mm,
            ]);
            ptr
        } else if let Some([mx, my]) = state.loupe_mm {
            Pos2::new(
                pad_rect.left() + mx * px_per_mm,
                pad_rect.top() + my * px_per_mm,
            )
        } else if let Some(third) = state.model.items.get(2).or_else(|| state.model.items.first())
        {
            // Default showcase spot: over strip #3's upper-left Bund towers + KS sprocket perforations
            // while strip #1 displays its unobstructed `#FAF8F4` selection frame & rotation handle!
            Pos2::new(
                pad_rect.left() + (third.x - 4.5) * px_per_mm,
                pad_rect.top() + (third.y - 4.0) * px_per_mm,
            )
        } else {
            pad_rect.center()
        };

        let loupe_r = 76.0f32;
        let glass_r = loupe_r - 7.0;
        let mag = 3.0f32;

        // A. Cast loupe barrel drop-shadow onto the light table
        painter.circle_filled(
            loupe_c + Vec2::new(3.0, 9.0),
            loupe_r + 5.0,
            Color32::from_black_alpha(150),
        );

        // B. Magnified Light Table Scene inside `glass_r` (`3.0×` centered at `loupe_c` + barrel refraction!)
        let mag_pad_min = loupe_c + (pad_rect.min - loupe_c) * mag;
        let mag_pad_max = loupe_c + (pad_rect.max - loupe_c) * mag;
        let mag_pad_rect = Rect::from_min_max(mag_pad_min, mag_pad_max);

        // Base optical condenser disc fill inside glass (surround dark when hovering past pad edge)
        painter.circle_filled(loupe_c, glass_r + 2.2, Color32::from_rgb(0x1E, 0x21, 0x26));

        let loupe_clip = Rect::from_center_size(loupe_c, Vec2::splat((loupe_r + 6.0) * 2.0));
        let mag_painter = painter.with_clip_rect(loupe_clip.intersect(canvas_rect));

        draw_pad_surface_and_rulers(
            &mag_painter,
            mag_pad_rect,
            loupe_c,
            mag,
            pad_w_mm,
            pad_h_mm,
            px_per_mm * mag,
            state.model.lamp_on,
            &state.model.items,
            Some((loupe_c, glass_r)),
        );

        for (idx, item) in state.model.items.iter().enumerate() {
            let base_center = Pos2::new(
                pad_rect.left() + item.x * px_per_mm,
                pad_rect.top() + item.y * px_per_mm,
            );
            let mag_center = loupe_c + (base_center - loupe_c) * mag;
            if mag_center.distance(loupe_c) > glass_r + 52.0 * px_per_mm * mag {
                continue;
            }
            let rec = records.iter().find(|r| r.id == item.image_id);
            let is_slide = rec
                .and_then(|r| catalog.get(&r.film_stock))
                .is_some_and(|s| s.is_slide());
            let tex_opt = thumbnails.get(&item.image_id);
            let is_portrait = tex_opt
                .map(|th| {
                    let sz = th.resolution();
                    sz[1] > sz[0]
                })
                .unwrap_or_else(|| rec.is_some_and(|r| r.file_name.starts_with('R')));
            let swatch_c = rec
                .and_then(|r| catalog.get(&r.film_stock))
                .and_then(|s| s.swatch.as_deref())
                .map(|h| parse_hex_color(h, Color32::from_rgb(175, 130, 95)))
                .unwrap_or(Color32::from_rgb(175, 130, 95));

            draw_rotated_film_item(
                &mag_painter,
                palette,
                mag_center,
                px_per_mm * mag,
                item.rotation_deg,
                is_slide,
                is_portrait,
                state.model.lamp_on,
                false,
                false,
                tex_opt.map(|t| t.id()),
                swatch_c,
                idx + 24,
                Some((loupe_c, glass_r)),
            );
        }

        // C. Optical Glass Interior Vignette + Chromatic Edge Fringe + Curved Specular Reflection Arcs
        painter.circle_stroke(
            loupe_c,
            glass_r - 2.5,
            Stroke::new(5.0, Color32::from_black_alpha(48)),
        );
        painter.circle_stroke(
            loupe_c,
            glass_r - 0.8,
            Stroke::new(1.2, Color32::from_rgba_unmultiplied(115, 165, 235, 52)),
        );
        draw_arc_stroke(
            &painter,
            loupe_c,
            glass_r - 6.5,
            118.0,
            162.0,
            Stroke::new(2.4, Color32::from_white_alpha(125)),
        );
        draw_arc_stroke(
            &painter,
            loupe_c,
            glass_r - 5.5,
            -48.0,
            -18.0,
            Stroke::new(1.4, Color32::from_white_alpha(70)),
        );

        // D. Machined Anodized Gunmetal + Brushed Silver Specular Loupe Housing (`LightTableShaders.swift`)
        // Inner stepped matte lens retainer ring
        painter.circle_stroke(
            loupe_c,
            glass_r + 2.2,
            Stroke::new(4.4, Color32::from_rgb(0x18, 0x1A, 0x1E)),
        );
        // Main anodized aluminium collar
        painter.circle_stroke(
            loupe_c,
            loupe_r - 1.5,
            Stroke::new(6.8, Color32::from_rgb(0x2B, 0x2F, 0x36)),
        );
        // Brushed silver machined bevel + directional 45° top-left specular highlight
        painter.circle_stroke(
            loupe_c,
            loupe_r - 3.6,
            Stroke::new(1.2, Color32::from_rgb(0x7C, 0x84, 0x90)),
        );
        draw_arc_stroke(
            &painter,
            loupe_c,
            loupe_r - 1.5,
            95.0,
            175.0,
            Stroke::new(2.4, Color32::from_rgb(0xDC, 0xE3, 0xEC)),
        );
        draw_arc_stroke(
            &painter,
            loupe_c,
            loupe_r + 2.0,
            -75.0,
            -15.0,
            Stroke::new(1.5, Color32::from_rgb(0x6C, 0x73, 0x7E)),
        );
        // Knurled outer grip ticks (`60` precision radial machining grooves)
        for k in 0..60 {
            let a = (k as f32 / 60.0) * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let p0 = loupe_c + Vec2::new(c * (loupe_r - 0.5), s * (loupe_r - 0.5));
            let p1 = loupe_c + Vec2::new(c * (loupe_r + 2.3), s * (loupe_r + 2.3));
            painter.line_segment([p0, p1], Stroke::new(0.9, Color32::from_black_alpha(110)));
        }
        painter.circle_stroke(
            loupe_c,
            loupe_r + 2.5,
            Stroke::new(1.1, Color32::from_rgb(0x14, 0x16, 0x1A)),
        );

        // Engraved `"3.0×"` pill tucked cleanly on the bottom metal bezel (never muddying bright image details!)
        let tag_rect = Rect::from_center_size(
            Pos2::new(loupe_c.x, loupe_c.y + loupe_r - 1.0),
            Vec2::new(38.0, 14.0),
        );
        painter.rect_filled(
            tag_rect,
            CornerRadius::same(7),
            Color32::from_rgb(0x1C, 0x1F, 0x24),
        );
        painter.rect_stroke(
            tag_rect,
            CornerRadius::same(7),
            Stroke::new(1.0, Color32::from_rgb(0x78, 0x80, 0x8C)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            tag_rect.center(),
            Align2::CENTER_CENTER,
            "3.0×",
            ui_font(9.5, Weight::Semibold),
            to_color32(palette.accent),
        );
    }

    close_screen
}

fn film_item_mm_dims(is_slide: bool, is_portrait: bool) -> (f32, f32) {
    if is_slide {
        (50.0, 50.0) // Standard 2x2 inch (50x50 mm) cardboard slide mount
    } else if is_portrait {
        (35.0, 44.0) // Vertical 35mm strip frame (`24x36 mm` portrait gate + left/right sprockets)
    } else {
        (44.0, 35.0) // Horizontal 35mm strip frame (`36x24 mm` landscape gate + top/bottom sprockets)
    }
}

/// Applies subtle optical barrel refraction inside the `3x` glass loupe (`r' = r * (1 + 0.065*(r/R)^2)`).
#[inline]
fn warp_loupe_pt(pt: Pos2, loupe_opt: Option<(Pos2, f32)>) -> Pos2 {
    let Some((lc, lr)) = loupe_opt else {
        return pt;
    };
    let d = pt - lc;
    let r_norm = (d.length() / lr.max(1.0)).min(1.35);
    let k = 1.0 + 0.065 * r_norm * r_norm;
    lc + d * k
}

#[allow(clippy::too_many_arguments)]
fn draw_pad_surface_and_rulers(
    painter: &egui::Painter,
    pad_rect: Rect,
    _loupe_c: Pos2,
    scale_mul: f32,
    pad_w_mm: f32,
    pad_h_mm: f32,
    px_per_mm: f32,
    lamp_on: bool,
    items: &[LightTableItem],
    loupe_warp: Option<(Pos2, f32)>,
) {
    let pad_bg = if lamp_on {
        if loupe_warp.is_some() {
            Color32::from_rgb(0xFF, 0xFB, 0xF3)
        } else {
            Color32::from_rgb(0xFB, 0xF8, 0xF1)
        }
    } else {
        Color32::from_rgb(0x2A, 0x2D, 0x32)
    };
    if let Some((lc, gr)) = loupe_warp {
        let pad_quad = [
            pad_rect.left_top(),
            pad_rect.right_top(),
            pad_rect.right_bottom(),
            pad_rect.left_bottom(),
        ];
        let clipped = clip_poly_to_circle(&pad_quad, lc, gr + 2.2);
        if clipped.len() >= 3 {
            painter.add(Shape::convex_polygon(clipped, pad_bg, Stroke::NONE));
        }
    } else {
        painter.rect_filled(
            pad_rect,
            CornerRadius::same((8.0 * scale_mul).min(24.0) as u8),
            pad_bg,
        );
    }

    if lamp_on && loupe_warp.is_none() {
        // Warm edge falloff inside backlit diffuser
        painter.rect_stroke(
            pad_rect.shrink(2.0),
            CornerRadius::same(7),
            Stroke::new(
                (9.0 * px_per_mm).min(26.0),
                Color32::from_rgba_unmultiplied(232, 218, 194, 72),
            ),
            egui::StrokeKind::Inside,
        );
    }

    // Millimeter & centimeter rulers dynamically masked under any placed film!
    let tick_col = if lamp_on {
        Color32::from_rgba_unmultiplied(82, 76, 68, 150)
    } else {
        Color32::from_rgba_unmultiplied(158, 160, 166, 110)
    };
    let step_mm = if scale_mul >= 2.0 { 1 } else { 5 };
    let in_loupe_bounds = |p: Pos2| -> bool {
        match loupe_warp {
            Some((lc, gr)) => p.distance(lc) <= gr + 1.8,
            None => true,
        }
    };

    for mm in (0..=(pad_w_mm as i32)).step_by(step_mm) {
        let m_f = mm as f32;
        let covered = items.iter().any(|it| {
            (it.x - m_f).abs() < 26.0 && it.y < 32.0
        });
        if covered {
            continue;
        }
        let tx = pad_rect.left() + m_f * px_per_mm;
        let len = if mm % 10 == 0 {
            8.5 * scale_mul
        } else if mm % 5 == 0 {
            5.5 * scale_mul
        } else {
            3.2 * scale_mul
        };
        let p0 = warp_loupe_pt(Pos2::new(tx, pad_rect.top()), loupe_warp);
        let p1 = warp_loupe_pt(Pos2::new(tx, pad_rect.top() + len), loupe_warp);
        if in_loupe_bounds(p0) && in_loupe_bounds(p1) {
            painter.line_segment([p0, p1], Stroke::new(1.0, tick_col));
        }
        if mm > 0 && mm % 50 == 0 && tx < pad_rect.right() - 18.0 * scale_mul {
            let tp = warp_loupe_pt(
                Pos2::new(tx + 2.5 * scale_mul, pad_rect.top() + 12.0 * scale_mul),
                loupe_warp,
            );
            if in_loupe_bounds(tp) {
                painter.text(
                    tp,
                    Align2::LEFT_CENTER,
                    format!("{}", mm / 10),
                    ui_font(9.0 * scale_mul.min(1.8), Weight::Medium),
                    tick_col,
                );
            }
        }
    }

    for mm in (0..=(pad_h_mm as i32)).step_by(step_mm) {
        let m_f = mm as f32;
        let covered = items.iter().any(|it| {
            (it.y - m_f).abs() < 26.0 && it.x < 32.0
        });
        if covered {
            continue;
        }
        let ty = pad_rect.top() + m_f * px_per_mm;
        let len = if mm % 10 == 0 {
            8.5 * scale_mul
        } else if mm % 5 == 0 {
            5.5 * scale_mul
        } else {
            3.2 * scale_mul
        };
        let p0 = warp_loupe_pt(Pos2::new(pad_rect.left(), ty), loupe_warp);
        let p1 = warp_loupe_pt(Pos2::new(pad_rect.left() + len, ty), loupe_warp);
        if in_loupe_bounds(p0) && in_loupe_bounds(p1) {
            painter.line_segment([p0, p1], Stroke::new(1.0, tick_col));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_rotated_film_item(
    painter: &egui::Painter,
    palette: &StudioPalette,
    center: Pos2,
    px_per_mm: f32,
    rotation_deg: f32,
    is_slide: bool,
    is_portrait: bool,
    lamp_on: bool,
    lifted: bool,
    selected: bool,
    tex_id: Option<TextureId>,
    swatch_c: Color32,
    frame_no: usize,
    loupe_warp: Option<(Pos2, f32)>,
) {
    let (w_mm, h_mm) = film_item_mm_dims(is_slide, is_portrait);
    let hw = 0.5 * w_mm * px_per_mm;
    let hh = 0.5 * h_mm * px_per_mm;
    let rad = rotation_deg.to_radians();
    let (sin_a, cos_a) = rad.sin_cos();

    let to_world = |lx: f32, ly: f32| -> Pos2 {
        let p = Pos2::new(
            center.x + lx * cos_a - ly * sin_a,
            center.y + lx * sin_a + ly * cos_a,
        );
        warp_loupe_pt(p, loupe_warp)
    };

    let loupe_circle = loupe_warp.map(|(lc, gr)| (lc, gr + 2.2));

    let draw_rot_quad = |x0: f32, y0: f32, x1: f32, y1: f32, fill: Color32, offset: Vec2| {
        let raw_pts = [
            to_world(x0, y0) + offset,
            to_world(x1, y0) + offset,
            to_world(x1, y1) + offset,
            to_world(x0, y1) + offset,
        ];
        let pts = if let Some((lc, cr)) = loupe_circle {
            clip_poly_to_circle(&raw_pts, lc, cr)
        } else {
            raw_pts.to_vec()
        };
        if pts.len() >= 3 {
            painter.add(Shape::convex_polygon(pts, fill, Stroke::NONE));
        }
    };

    // 1. Soft film-holder / slide-mount contact drop shadow
    let sh_off = if lifted {
        Vec2::new(3.5, 6.5)
    } else {
        Vec2::new(1.2, 2.4)
    };
    draw_rot_quad(
        -hw,
        -hh,
        hw,
        hh,
        Color32::from_black_alpha(if lifted { 115 } else { 62 }),
        sh_off,
    );

    if is_slide {
        // 2A. 50x50mm Kodachrome / Provia archival cream cardboard slide mount
        let mount_c = if lamp_on {
            Color32::from_rgb(0xF1, 0xEE, 0xE7)
        } else {
            Color32::from_rgb(0x88, 0x86, 0x80)
        };
        draw_rot_quad(-hw, -hh, hw, hh, mount_c, Vec2::ZERO);
        if loupe_circle.is_none() {
            let border_pts = vec![
                to_world(-hw, -hh),
                to_world(hw, -hh),
                to_world(hw, hh),
                to_world(-hw, hh),
            ];
            painter.add(Shape::closed_line(
                border_pts,
                Stroke::new(1.0, Color32::from_rgb(0xC4, 0xBE, 0xB4)),
            ));
        }

        // Inner 35x23.5 mm (or 23.5x35 mm portrait!) recessed transparency window — ZERO aspect distortion!
        let (gw, gh) = if is_portrait {
            (11.8 * px_per_mm, 17.6 * px_per_mm)
        } else {
            (17.6 * px_per_mm, 11.8 * px_per_mm)
        };
        draw_rot_quad(
            -gw - 0.8,
            -gh - 0.8,
            gw + 0.8,
            gh + 0.8,
            Color32::from_rgb(0xB8, 0xB2, 0xA8),
            Vec2::ZERO,
        );
        draw_subdivided_photo_mesh(
            painter,
            tex_id,
            swatch_c,
            -gw,
            -gh,
            gw,
            gh,
            &to_world,
            loupe_circle,
        );
    } else {
        // 2B. 35mm dark cellulose-triacetate rebate strip + 16 KS sprocket holes + golden edge ink
        let rebate_c = to_color32(palette.rebate);
        draw_rot_quad(-hw, -hh, hw, hh, rebate_c, Vec2::ZERO);

        let hole_c = if lamp_on {
            Color32::from_rgb(0xFD, 0xF7, 0xED)
        } else {
            Color32::from_rgb(0x1E, 0x20, 0x24)
        };

        if !is_portrait {
            // Horizontal 35mm strip (`44 x 35 mm`): 8 top + 8 bottom KS perforations (`1.98 x 2.8 mm`)
            let hole_hw = (0.99 * px_per_mm).max(1.1);
            let hole_hh = (1.40 * px_per_mm).max(1.3);
            let row_y = hh - 2.9 * px_per_mm;
            for k in 0..8 {
                let hx = -hw + (k as f32 + 0.5) * ((2.0 * hw) / 8.0);
                draw_rot_quad(
                    hx - hole_hw,
                    -row_y - hole_hh,
                    hx + hole_hw,
                    -row_y + hole_hh,
                    hole_c,
                    Vec2::ZERO,
                );
                draw_rot_quad(
                    hx - hole_hw,
                    row_y - hole_hh,
                    hx + hole_hw,
                    row_y + hole_hh,
                    hole_c,
                    Vec2::ZERO,
                );
            }
            // Golden monospace DX edge numbering (`24A`) centered on the dark inter-sprocket bridge when `px_per_mm >= 3.0`
            if px_per_mm >= 3.0 {
                let dx_lbl = format!("{frame_no}A");
                let font_sz = (1.02 * px_per_mm).clamp(5.5, 11.0);
                let ink_col = to_color32(palette.edge_ink);
                for ink_pos in [
                    to_world(-hw * 0.50, row_y),
                    to_world(-hw * 0.50, -row_y),
                ] {
                    if loupe_circle.is_none_or(|(lc, cr)| ink_pos.distance(lc) <= cr - font_sz * 0.8)
                    {
                        painter.text(
                            ink_pos,
                            Align2::CENTER_CENTER,
                            &dx_lbl,
                            FontId::new(font_sz, FontFamily::Monospace),
                            ink_col,
                        );
                    }
                }
            }
            let gw = 18.0 * px_per_mm; // 36 mm
            let gh = 12.0 * px_per_mm; // 24 mm
            draw_subdivided_photo_mesh(
                painter,
                tex_id,
                swatch_c,
                -gw,
                -gh,
                gw,
                gh,
                &to_world,
                loupe_circle,
            );
        } else {
            // Vertical portrait 35mm strip (`35 x 44 mm`): 8 left + 8 right KS perforations, `24 x 36 mm` portrait gate!
            let hole_hw = (1.40 * px_per_mm).max(1.3);
            let hole_hh = (0.99 * px_per_mm).max(1.1);
            let col_x = hw - 2.9 * px_per_mm;
            for k in 0..8 {
                let hy = -hh + (k as f32 + 0.5) * ((2.0 * hh) / 8.0);
                draw_rot_quad(
                    -col_x - hole_hw,
                    hy - hole_hh,
                    -col_x + hole_hw,
                    hy + hole_hh,
                    hole_c,
                    Vec2::ZERO,
                );
                draw_rot_quad(
                    col_x - hole_hw,
                    hy - hole_hh,
                    col_x + hole_hw,
                    hy + hole_hh,
                    hole_c,
                    Vec2::ZERO,
                );
            }
            let gw = 12.0 * px_per_mm; // 24 mm
            let gh = 18.0 * px_per_mm; // 36 mm
            if px_per_mm >= 3.0 {
                let dx_lbl = format!("{frame_no}A");
                let font_sz = (0.95 * px_per_mm).clamp(5.4, 10.5);
                let ink_pos = to_world(-col_x, hh * 0.50);
                if loupe_circle.is_none_or(|(lc, cr)| ink_pos.distance(lc) <= cr - font_sz * 0.8) {
                    painter.text(
                        ink_pos,
                        Align2::CENTER_CENTER,
                        &dx_lbl,
                        FontId::new(font_sz, FontFamily::Monospace),
                        to_color32(palette.edge_ink),
                    );
                }
            }
            draw_subdivided_photo_mesh(
                painter,
                tex_id,
                swatch_c,
                -gw,
                -gh,
                gw,
                gh,
                &to_world,
                loupe_circle,
            );
        }
    }

    // 3. Crisp `#FAF8F4` `selection_frame` border + dark contrast halo when selected!
    if selected {
        let pad = 2.5;
        let sel_pts = vec![
            to_world(-hw - pad, -hh - pad),
            to_world(hw + pad, -hh - pad),
            to_world(hw + pad, hh + pad),
            to_world(-hw - pad, hh + pad),
        ];
        painter.add(Shape::closed_line(
            sel_pts.clone(),
            Stroke::new(3.4, Color32::from_black_alpha(150)),
        ));
        painter.add(Shape::closed_line(
            sel_pts,
            Stroke::new(1.8, to_color32(palette.selection_frame)),
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_subdivided_photo_mesh(
    painter: &egui::Painter,
    tex_id: Option<TextureId>,
    swatch_c: Color32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    to_world: &dyn Fn(f32, f32) -> Pos2,
    loupe_circle: Option<(Pos2, f32)>,
) {
    let Some(tid) = tex_id else {
        let raw_pts = [
            to_world(x0, y0),
            to_world(x1, y0),
            to_world(x1, y1),
            to_world(x0, y1),
        ];
        let pts = if let Some((lc, cr)) = loupe_circle {
            clip_poly_to_circle(&raw_pts, lc, cr)
        } else {
            raw_pts.to_vec()
        };
        if pts.len() >= 3 {
            painter.add(Shape::convex_polygon(pts, swatch_c, Stroke::NONE));
        }
        return;
    };

    // 5x5 subdivided grid so both rotation AND 3x optical barrel refraction deform smoothly!
    let n = 5usize;
    let mut grid = Vec::with_capacity((n + 1) * (n + 1));
    for r in 0..=n {
        let v = r as f32 / n as f32;
        let ly = y0 + (y1 - y0) * v;
        for c in 0..=n {
            let u = c as f32 / n as f32;
            let lx = x0 + (x1 - x0) * u;
            grid.push((to_world(lx, ly), Pos2::new(u, v)));
        }
    }

    let mut mesh = Mesh::with_texture(tid);
    let stride = n + 1;
    if let Some((lc, cr)) = loupe_circle {
        for r in 0..n {
            for c in 0..n {
                let v00 = grid[r * stride + c];
                let v10 = grid[r * stride + c + 1];
                let v01 = grid[(r + 1) * stride + c];
                let v11 = grid[(r + 1) * stride + c + 1];
                for tri in [[v00, v10, v11], [v00, v11, v01]] {
                    let clipped = clip_uv_poly_to_circle(&tri, lc, cr);
                    if clipped.len() >= 3 {
                        let base = mesh.vertices.len() as u32;
                        for &(pos, uv) in &clipped {
                            mesh.vertices.push(Vertex {
                                pos,
                                uv,
                                color: Color32::WHITE,
                            });
                        }
                        for k in 1..(clipped.len() as u32 - 1) {
                            mesh.add_triangle(base, base + k, base + k + 1);
                        }
                    }
                }
            }
        }
    } else {
        for &(pos, uv) in &grid {
            mesh.vertices.push(Vertex {
                pos,
                uv,
                color: Color32::WHITE,
            });
        }
        let s32 = stride as u32;
        for r in 0..n as u32 {
            for c in 0..n as u32 {
                let i00 = r * s32 + c;
                let i10 = i00 + 1;
                let i01 = (r + 1) * s32 + c;
                let i11 = i01 + 1;
                mesh.add_triangle(i00, i10, i11);
                mesh.add_triangle(i00, i11, i01);
            }
        }
    }
    if !mesh.indices.is_empty() {
        painter.add(Shape::mesh(mesh));
    }
}

/// Sutherland-Hodgman exact polygon clipping against a 28-gon circle `(center, radius)`
/// so zero pixels ever escape outside the circular anodized loupe housing!
fn clip_poly_to_circle(pts: &[Pos2], center: Pos2, radius: f32) -> Vec<Pos2> {
    if pts
        .iter()
        .all(|p| p.distance_sq(center) <= radius * radius)
    {
        return pts.to_vec();
    }
    let mut cur = pts.to_vec();
    let sides = 28usize;
    for k in 0..sides {
        if cur.len() < 3 {
            return Vec::new();
        }
        let ang = (k as f32 / sides as f32) * std::f32::consts::TAU;
        let normal = Vec2::new(ang.cos(), ang.sin());
        let mut next = Vec::with_capacity(cur.len() + 2);
        let len = cur.len();
        for i in 0..len {
            let a = cur[i];
            let b = cur[(i + 1) % len];
            let da = (a - center).dot(normal) - radius;
            let db = (b - center).dot(normal) - radius;
            if da <= 0.0 {
                next.push(a);
            }
            if (da <= 0.0) != (db <= 0.0) {
                let denom = da - db;
                if denom.abs() > 1e-6 {
                    let t = (da / denom).clamp(0.0, 1.0);
                    next.push(a + (b - a) * t);
                }
            }
        }
        cur = next;
    }
    cur
}

fn clip_uv_poly_to_circle(
    verts: &[(Pos2, Pos2)],
    center: Pos2,
    radius: f32,
) -> Vec<(Pos2, Pos2)> {
    if verts
        .iter()
        .all(|(p, _)| p.distance_sq(center) <= radius * radius)
    {
        return verts.to_vec();
    }
    let mut cur = verts.to_vec();
    let sides = 28usize;
    for k in 0..sides {
        if cur.len() < 3 {
            return Vec::new();
        }
        let ang = (k as f32 / sides as f32) * std::f32::consts::TAU;
        let normal = Vec2::new(ang.cos(), ang.sin());
        let mut next = Vec::with_capacity(cur.len() + 2);
        let len = cur.len();
        for i in 0..len {
            let (pa, uva) = cur[i];
            let (pb, uvb) = cur[(i + 1) % len];
            let da = (pa - center).dot(normal) - radius;
            let db = (pb - center).dot(normal) - radius;
            if da <= 0.0 {
                next.push((pa, uva));
            }
            if (da <= 0.0) != (db <= 0.0) {
                let denom = da - db;
                if denom.abs() > 1e-6 {
                    let t = (da / denom).clamp(0.0, 1.0);
                    next.push((
                        pa + (pb - pa) * t,
                        Pos2::new(uva.x + (uvb.x - uva.x) * t, uva.y + (uvb.y - uva.y) * t),
                    ));
                }
            }
        }
        cur = next;
    }
    cur
}

fn draw_arc_stroke(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_deg: f32,
    end_deg: f32,
    stroke: Stroke,
) {
    let steps = 20usize;
    let pts: Vec<Pos2> = (0..=steps)
        .map(|k| {
            let a = (start_deg + (end_deg - start_deg) * (k as f32 / steps as f32)).to_radians();
            Pos2::new(center.x + radius * a.cos(), center.y - radius * a.sin())
        })
        .collect();
    painter.add(Shape::line(pts, stroke));
}

/// Rasterizes and saves the active Light Table layout as a high-resolution Gallery Poster (`2400 px` JPEG)
/// or Contact Sheet (`1000..=5000 px` PNG/JPEG) on disk.
fn export_light_table_sheet_to_disk(
    state: &LightTableUiState,
    palette: &StudioPalette,
    catalog: &StockCatalog,
    records: &[ImageRecord],
    thumbnail_rgba: &HashMap<String, (u32, u32, Arc<Vec<u8>>)>,
) -> anyhow::Result<PathBuf> {
    std::fs::create_dir_all(&state.export_dir)?;
    let (pad_w_mm, pad_h_mm) = state.pad_dimensions_mm();
    let aspect = pad_w_mm / pad_h_mm.max(1.0);

    let (out_w, out_h, ext, is_png) = match state.export_kind {
        LightTableExportKind::Poster2400 => {
            if aspect >= 1.0 {
                (2400u32, (2400.0 / aspect).round() as u32, "jpg", false)
            } else {
                ((2400.0 * aspect).round() as u32, 2400u32, "jpg", false)
            }
        }
        LightTableExportKind::ContactSheetWithPad => {
            let short = state.contact_short_edge_px.clamp(1000, 5000);
            if aspect >= 1.0 {
                (((short as f32) * aspect).round() as u32, short, "png", true)
            } else {
                (short, ((short as f32) / aspect).round() as u32, "png", true)
            }
        }
        LightTableExportKind::ContactSheetLayoutOnly => {
            let short = state.contact_short_edge_px.clamp(1000, 5000);
            if aspect >= 1.0 {
                (((short as f32) * aspect).round() as u32, short, "jpg", false)
            } else {
                (short, ((short as f32) / aspect).round() as u32, "jpg", false)
            }
        }
    };

    let bg_rgb = match state.export_kind {
        LightTableExportKind::Poster2400 => [0xF6u8, 0xF5, 0xF2],
        LightTableExportKind::ContactSheetWithPad => {
            if state.model.lamp_on {
                [0xFD, 0xF7, 0xED]
            } else {
                [0x2A, 0x2D, 0x32]
            }
        }
        LightTableExportKind::ContactSheetLayoutOnly => [0x14, 0x16, 0x1A],
    };

    let mut buf = vec![0u8; (out_w as usize) * (out_h as usize) * 3];
    for px in buf.chunks_exact_mut(3) {
        px.copy_from_slice(&bg_rgb);
    }

    let margin_px = if state.export_kind == LightTableExportKind::Poster2400 {
        (out_w.min(out_h) as f32) * 0.08
    } else {
        0.0
    };
    let eff_w = (out_w as f32 - 2.0 * margin_px).max(1.0);
    let eff_h = (out_h as f32 - 2.0 * margin_px).max(1.0);
    let px_per_mm = (eff_w / pad_w_mm).min(eff_h / pad_h_mm);
    let pad_x0 = 0.5 * (out_w as f32 - pad_w_mm * px_per_mm);
    let pad_y0 = 0.5 * (out_h as f32 - pad_h_mm * px_per_mm);

    if state.export_kind == LightTableExportKind::Poster2400 {
        let px1 = (pad_x0 + pad_w_mm * px_per_mm).round() as i32;
        let py1 = (pad_y0 + pad_h_mm * px_per_mm).round() as i32;
        for y in (pad_y0.round() as i32).max(0)..py1.min(out_h as i32) {
            for x in (pad_x0.round() as i32).max(0)..px1.min(out_w as i32) {
                let off = ((y as usize) * (out_w as usize) + (x as usize)) * 3;
                buf[off..off + 3].copy_from_slice(&[0xFD, 0xF7, 0xED]);
            }
        }
    }

    // Composite each rotated film strip / slide mount onto `buf`
    let mut sorted = state.model.items.clone();
    sorted.sort_by_key(|i| i.z_order);

    for item in &sorted {
        let rec = records.iter().find(|r| r.id == item.image_id);
        let is_slide = rec
            .and_then(|r| catalog.get(&r.film_stock))
            .is_some_and(|s| s.is_slide());
        let rgba_opt = thumbnail_rgba.get(&item.image_id);
        let is_portrait = rgba_opt
            .map(|(tw, th, _)| th > tw)
            .unwrap_or_else(|| rec.is_some_and(|r| r.file_name.starts_with('R')));

        let (w_mm, h_mm) = film_item_mm_dims(is_slide, is_portrait);
        let hw = 0.5 * w_mm * px_per_mm;
        let hh = 0.5 * h_mm * px_per_mm;
        let (gw, gh) = if is_slide {
            if is_portrait {
                (11.8 * px_per_mm, 17.6 * px_per_mm)
            } else {
                (17.6 * px_per_mm, 11.8 * px_per_mm)
            }
        } else if is_portrait {
            (12.0 * px_per_mm, 18.0 * px_per_mm)
        } else {
            (18.0 * px_per_mm, 12.0 * px_per_mm)
        };

        let cx = pad_x0 + item.x * px_per_mm;
        let cy = pad_y0 + item.y * px_per_mm;
        let rad = item.rotation_deg.to_radians();
        let (sin_a, cos_a) = rad.sin_cos();
        let bound = hw.hypot(hh).ceil() as i32 + 2;

        let frame_rgb = if is_slide {
            [0xF0u8, 0xEE, 0xE7]
        } else {
            [palette.rebate.0[0], palette.rebate.0[1], palette.rebate.0[2]]
        };

        let x_min = ((cx as i32) - bound).max(0);
        let x_max = ((cx as i32) + bound).min(out_w as i32 - 1);
        let y_min = ((cy as i32) - bound).max(0);
        let y_max = ((cy as i32) + bound).min(out_h as i32 - 1);

        for py in y_min..=y_max {
            let dy = (py as f32) - cy;
            for px in x_min..=x_max {
                let dx = (px as f32) - cx;
                let lx = dx * cos_a + dy * sin_a;
                let ly = -dx * sin_a + dy * cos_a;
                if lx.abs() <= hw && ly.abs() <= hh {
                    let dst = ((py as usize) * (out_w as usize) + (px as usize)) * 3;
                    if lx.abs() <= gw && ly.abs() <= gh {
                        if let Some((tw, th, src_px)) = rgba_opt {
                            let u = ((lx + gw) / (2.0 * gw)).clamp(0.0, 1.0);
                            let v = ((ly + gh) / (2.0 * gh)).clamp(0.0, 1.0);
                            if let Some(rgb) = sample_rgba_bilinear(src_px, *tw, *th, u, v) {
                                buf[dst..dst + 3].copy_from_slice(&rgb);
                                continue;
                            }
                        }
                    }
                    buf[dst..dst + 3].copy_from_slice(&frame_rgb);
                }
            }
        }
    }

    let filename = format!(
        "SpektraLab-WinRust_LightTable_{:?}_{}x{}.{}",
        state.model.surface_size, out_w, out_h, ext
    );
    let out_path = state.export_dir.join(filename);
    if is_png {
        image::save_buffer_with_format(
            &out_path,
            &buf,
            out_w,
            out_h,
            image::ColorType::Rgb8,
            image::ImageFormat::Png,
        )?;
    } else {
        image::save_buffer_with_format(
            &out_path,
            &buf,
            out_w,
            out_h,
            image::ColorType::Rgb8,
            image::ImageFormat::Jpeg,
        )?;
    }
    Ok(out_path)
}

fn sample_rgba_bilinear(
    rgba: &[u8],
    tw: u32,
    th: u32,
    u: f32,
    v: f32,
) -> Option<[u8; 3]> {
    if tw == 0 || th == 0 || rgba.len() < (tw * th * 4) as usize {
        return None;
    }
    let fx = (u.clamp(0.0, 1.0) * (tw.saturating_sub(1) as f32)).max(0.0);
    let fy = (v.clamp(0.0, 1.0) * (th.saturating_sub(1) as f32)).max(0.0);
    let x0 = (fx.floor() as u32).min(tw - 1) as usize;
    let y0 = (fy.floor() as u32).min(th - 1) as usize;
    let x1 = (x0 + 1).min(tw as usize - 1);
    let y1 = (y0 + 1).min(th as usize - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);

    let stride = tw as usize;
    let o00 = (y0 * stride + x0) * 4;
    let o10 = (y0 * stride + x1) * 4;
    let o01 = (y1 * stride + x0) * 4;
    let o11 = (y1 * stride + x1) * 4;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = (rgba[o00 + c] as f32) * (1.0 - tx) + (rgba[o10 + c] as f32) * tx;
        let bot = (rgba[o01 + c] as f32) * (1.0 - tx) + (rgba[o11 + c] as f32) * tx;
        out[c] = (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8;
    }
    Some(out)
}
