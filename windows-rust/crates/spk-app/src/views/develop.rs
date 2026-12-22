//! `Develop` Inspector Column (`PadDevelopPage.swift`, `DevelopWorkspace.swift`,
//! `StockPreviewPanel.swift`, `DecodeSection.swift`, `FilmEdgeColumn.swift`):
//! - **`Film & Paper` · `Format`** 2-pill step switch
//! - Maker-grouped 2D vertical-scrolling **`StockPreviewPanel` Film Grid** (121 stocks) &
//!   **Paper Grid** (9 print stocks grouped by maker + `Minilab / Optical / Cineon DI / Scan`
//!   print-chain switcher) with real photographic preview thumbnails & `StripSplit` height grips
//! - **`Decode`** (`Film Exposure -8..+8 EV` + 7-mode Meter pill, Wratten `Camera Filter w8..w58`,
//!   RAW `WhiteBalancePreset` + `Temp 2000..25000K` / `Tint -150..+150` + WB Eyedropper,
//!   `RawExposureTreatment`, `Scene Latitude / Scene Placement` [`scene_latitude_*`], 5-ch Stop
//!   `Decode Curve` with `LatitudeReply` backdrop, `Enlarger` [Brightness, Yellow, Magenta,
//!   Pre-flash, Multigrade `00..5`, Dichroic C/M/Y Neutral + Illuminant + Unsharp `Contrast Mask`],
//!   `Scanner` [`scanner_*`], `HDR` [`EDR`, `Enable HDR`, `Peak 0.5..4.0 EV`])
//! - **`Format`** (`HalfFramePair` / `DoubleExposure` / `FilmSizeSection` [`8mm..8x10` + `Custom`]
//!   + `FilmEdgeColumn` [live rebate guide, 16 formats, `Strip`/`Filed`, 6 gates, `ks65`/Holes,
//!   `edge_text`, `carrier`, `falloff`, `f_number`, Fog, Leaks, Body/Frame/Advance] + `Date Back`
//!   [4 visual Date-Face cards `LCD, Dots, Data, Perfs`, Date/Data text inputs, Placement, `2×2`
//!   Corner pad, Size, Brightness, `Inset X/Y`] + `Effects` [`grain_sublayers_active`, Halation
//!   Boost/Headroom, `density_curve_gamma`] + `Light Leak` [`rate`, `front`, `edge`]).

use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Pos2, Rect, Sense, Stroke,
    TextureHandle, Ui, Vec2,
};

use spk_contracts::catalog::{OverscanCatalog, StockCatalog, StockEntry};
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    AutoExposureMethod, CurveMode, FrameEdit, RawExposureTreatment, WhiteBalancePreset,
};
use spk_contracts::theme::StudioPalette;
use spk_contracts::traits::LatitudeReply;

use crate::sample_photo::{evaluate_studio_preview, generate_linear_scene_rgb};
use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, fold_rule, paint_chevron, paint_reset_glyph, studio_check_row,
    studio_corner_grid_2x2, studio_drag_value, studio_menu_item, studio_mini_button,
    studio_pill, studio_text_edit, sync_shared_i18n, tr_clean, tr_quad,
};
use crate::widgets::controls::{
    choice_chips, parse_hex_color, segmented_pills, strip_split_grip, studio_slider, studio_toggle,
    SliderSpec,
};
use crate::widgets::curve_editor::{show_curve_editor, CurveEditorProps, CurveEditorTarget};

const STOCK_THUMB_W: u32 = 68;
const STOCK_THUMB_H: u32 = 38;

static STOCK_BASE_SCENE: OnceLock<Vec<[f32; 3]>> = OnceLock::new();

fn base_stock_thumb_scene() -> &'static [[f32; 3]] {
    STOCK_BASE_SCENE
        .get_or_init(|| generate_linear_scene_rgb(STOCK_THUMB_W, STOCK_THUMB_H, 0))
        .as_slice()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DevelopStep {
    #[default]
    FilmAndPaper,
    Format,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FilmShelfFilter {
    #[default]
    All,
    Favourites,
    ColourNegative,
    Slide,
    CineNegative,
    BwNegative,
}

impl FilmShelfFilter {
    pub fn label_localized(self, i18n: &I18nStore) -> String {
        match self {
            Self::All => tr_clean(i18n, "All"),
            Self::Favourites => tr_clean(i18n, "Favourites"),
            Self::ColourNegative => tr_clean(i18n, "colour negative"),
            Self::Slide => tr_clean(i18n, "SLIDE"),
            Self::CineNegative => tr_clean(i18n, "cine negative"),
            Self::BwNegative => tr_clean(i18n, "b&w negative"),
        }
    }

    pub fn matches(self, stock: &StockEntry, favs: &BTreeSet<String>) -> bool {
        match self {
            Self::All => true,
            Self::Favourites => favs.contains(&stock.id),
            Self::ColourNegative => stock.kind == "colour negative",
            Self::Slide => stock.is_slide(),
            Self::CineNegative => stock.is_cine(),
            Self::BwNegative => stock.is_monochrome(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FormatGroupFilter {
    #[default]
    All,
    F135,
    F120,
    Wide,
    Cine,
}

/// Stage 1B print / output chain mode (`Print` / `Cineon DI` / `Direct Scan`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrintChainMode {
    #[default]
    Print,
    CineonDi,
    DirectScan,
}

#[derive(Clone, Default)]
struct StockThumbCache(HashMap<String, TextureHandle>);

impl std::fmt::Debug for StockThumbCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StockThumbCache").field(&self.0.len()).finish()
    }
}

impl std::ops::Deref for StockThumbCache {
    type Target = HashMap<String, TextureHandle>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for StockThumbCache {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Debug)]
pub struct DevelopUiState {
    pub step: DevelopStep,
    pub film_open: bool,
    pub paper_open: bool,
    pub decode_open: bool,
    pub enlarger_open: bool,
    pub hdr_open: bool,
    pub film_grid_height: f32,
    pub paper_grid_height: f32,
    pub film_filter: FilmShelfFilter,
    pub film_search: String,
    pub favourites: BTreeSet<String>,
    pub decode_curve_open: bool,
    pub decode_curve_channel: usize,
    pub decode_curve_mode: CurveMode,
    pub decode_curve_selected_pt: Option<usize>,
    pub wb_eyedropper_active: bool,
    pub multigrade_grade: &'static str,
    pub custom_size_enabled: bool,
    pub custom_size_short_side: bool,
    pub custom_size_mm: f32,
    pub format_group: FormatGroupFilter,
    pub date_data_simultaneous: bool,
    pub open_gate_crop_requested: bool,
    pub print_chain: PrintChainMode,
    pub latitude_open: bool,
    pub enlarger_advanced_open: bool,
    pub effects_advanced_open: bool,
    stock_thumbs: StockThumbCache,
}

impl Default for DevelopUiState {
    fn default() -> Self {
        Self {
            step: DevelopStep::FilmAndPaper,
            film_open: true,
            paper_open: false,
            decode_open: true,
            enlarger_open: true,
            hdr_open: false,
            film_grid_height: 162.0,
            paper_grid_height: 136.0,
            film_filter: FilmShelfFilter::All,
            film_search: String::new(),
            favourites: BTreeSet::from([
                "kodak_portra_400".to_owned(),
                "cinestill_800t".to_owned(),
                "fujifilm_provia_100f".to_owned(),
                "ilford_hp5_plus_400".to_owned(),
            ]),
            decode_curve_open: false,
            decode_curve_channel: 0,
            decode_curve_mode: CurveMode::Point,
            decode_curve_selected_pt: None,
            wb_eyedropper_active: false,
            multigrade_grade: "2",
            custom_size_enabled: false,
            custom_size_short_side: false,
            custom_size_mm: 35.0,
            format_group: FormatGroupFilter::All,
            date_data_simultaneous: false,
            open_gate_crop_requested: false,
            print_chain: PrintChainMode::Print,
            latitude_open: false,
            enlarger_advanced_open: false,
            effects_advanced_open: false,
            stock_thumbs: StockThumbCache::default(),
        }
    }
}

impl DevelopUiState {

    fn ensure_stock_thumb(
        &mut self,
        ctx: &egui::Context,
        catalog: &StockCatalog,
        key: &str,
        film_id: &str,
        paper_id: &str,
        scan_film: bool,
        di: bool,
        budget: &mut usize,
    ) -> Option<&TextureHandle> {
        if !self.stock_thumbs.contains_key(key) && *budget > 0 {
            *budget -= 1;
            let mut fe = FrameEdit::default();
            fe.film_stock = film_id.to_owned();
            fe.print_stock = paper_id.to_owned();
            fe.scan_film = scan_film;
            fe.digital_intermediate = di;
            let mut ev = evaluate_studio_preview(
                base_stock_thumb_scene(),
                STOCK_THUMB_W,
                STOCK_THUMB_H,
                &fe,
                catalog,
                None,
            );
            // Infuse subtle stock swatch tint so all 121 stocks display distinct nuanced colour signatures
            if let Some(sw_hex) = catalog
                .get(if scan_film || key.starts_with("film:") {
                    film_id
                } else {
                    paper_id
                })
                .and_then(|s| s.swatch.as_deref())
            {
                let sw = parse_hex_color(sw_hex, Color32::from_rgb(128, 128, 128));
                let is_bw = catalog.get(film_id).is_some_and(|s| s.is_monochrome());
                if !is_bw {
                    let tr = (sw.r() as f32) / 255.0;
                    let tg = (sw.g() as f32) / 255.0;
                    let tb = (sw.b() as f32) / 255.0;
                    for px in ev.developed_rgba8.chunks_exact_mut(4) {
                        let lum = (0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32) / 255.0;
                        let w = 0.22 * (1.0 - (lum - 0.5).abs() * 1.4).clamp(0.0, 1.0);
                        px[0] = ((px[0] as f32 * (1.0 - w)) + (tr * 255.0 * w)).clamp(0.0, 255.0) as u8;
                        px[1] = ((px[1] as f32 * (1.0 - w)) + (tg * 255.0 * w)).clamp(0.0, 255.0) as u8;
                        px[2] = ((px[2] as f32 * (1.0 - w)) + (tb * 255.0 * w)).clamp(0.0, 255.0) as u8;
                    }
                }
            }
            let img = egui::ColorImage::from_rgba_unmultiplied(
                [STOCK_THUMB_W as usize, STOCK_THUMB_H as usize],
                &ev.developed_rgba8,
            );
            let handle = ctx.load_texture(
                format!("spk_stock_card_{key}"),
                img,
                egui::TextureOptions::LINEAR,
            );
            self.stock_thumbs.insert(key.to_owned(), handle);
        }
        self.stock_thumbs.get(key)
    }
}

pub fn show_develop_inspector(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    overscan: &OverscanCatalog,
    edit: &mut FrameEdit,
    state: &mut DevelopUiState,
    is_raw: bool,
    latitude: &LatitudeReply,
) -> bool {
    sync_shared_i18n(i18n);
    let mut changed = false;

    // Sync `state.print_chain` with `FrameEdit` flags if modified externally (e.g. Undo/Preset/Agent)
    if edit.digital_intermediate {
        state.print_chain = PrintChainMode::CineonDi;
    } else if edit.scan_film {
        state.print_chain = PrintChainMode::DirectScan;
    } else if matches!(
        state.print_chain,
        PrintChainMode::CineonDi | PrintChainMode::DirectScan
    ) {
        state.print_chain = PrintChainMode::Print;
    }

    // 1. 2-Pill Step Switch (`Film & Paper` · `Format`)
    let fp_lbl = tr_clean(i18n, "Film & Paper");
    let fm_lbl = tr_clean(i18n, "Format {the develop tab}");
    segmented_pills(
        ui,
        palette,
        "dev_step_pills",
        &mut state.step,
        &[
            (DevelopStep::FilmAndPaper, &fp_lbl),
            (DevelopStep::Format, &fm_lbl),
        ],
        None,
        28.0,
    );
    ui.add_space(6.0);

    // `FilmOffNotice` banner whenever `Apply Film Emulation` is turned off
    if !edit.applies_film() {
        egui::Frame::new()
            .fill(to_color32(palette.card))
            .corner_radius(CornerRadius::same(7))
            .inner_margin(Margin::symmetric(10, 8))
            .show(ui, |ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n,
                        "Film simulation is off. These need a film: they come back as you left them.",
                    ))
                    .size(11.5)
                    .color(to_color32(palette.secondary_text)),
                );
            });
        ui.add_space(6.0);
    }

    match state.step {
        DevelopStep::FilmAndPaper => {
            changed |= show_film_and_paper_step(
                ui, palette, i18n, catalog, edit, state, is_raw, latitude,
            );
        }
        DevelopStep::Format => {
            changed |= show_format_step(ui, palette, i18n, overscan, edit, state);
        }
    }

    // Master `Apply Film Emulation` switch & `StatusFoot` at bottom of Develop inspector
    ui.add_space(4.0);
    fold_rule(ui, palette);
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Apply Film Emulation"))
                .font(ui_font(12.5, Weight::Medium))
                .color(to_color32(palette.text)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let mut applies = edit.applies_film();
            if studio_toggle(ui, palette, &mut applies).changed() {
                edit.set_applies_film(applies);
                changed = true;
            }
        });
    });

    let status_line = if edit.applies_film() {
        let f_short = catalog
            .get(&edit.film_stock)
            .map(|s| s.short_name.as_str())
            .unwrap_or(&edit.film_stock);
        let p_short = if edit.digital_intermediate {
            tr_clean(i18n, "Digital Intermediate")
        } else if edit.scan_film
            || catalog.get(&edit.film_stock).is_some_and(|s| s.is_slide())
        {
            tr_clean(i18n, "Scanned")
        } else {
            catalog
                .get(&edit.print_stock)
                .map(|s| s.short_name.clone())
                .unwrap_or_else(|| edit.print_stock.clone())
        };
        format!("● {f_short} → {p_short}")
    } else {
        format!("○ {}", tr_clean(i18n, "Film emulation off"))
    };
    ui.label(
        egui::RichText::new(status_line)
            .font(ui_font(11.0, Weight::Medium))
            .color(to_color32(palette.dim)),
    );
    ui.add_space(6.0);

    changed
}

fn draw_collapsible_card_header(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    open: &mut bool,
    title: &str,
    right_summary: Option<&str>,
    modified: bool,
) {
    let w = ui.available_width().max(140.0);
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, 31.0), Sense::click());
    let _ = ui.make_persistent_id(id_salt);
    if resp.hovered() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        ui.painter().rect_filled(
            rect,
            CornerRadius::same(4),
            to_color32(palette.card).gamma_multiply(0.5),
        );
    }
    if resp.clicked() {
        *open = !*open;
    }
    paint_chevron(
        ui.painter(),
        Pos2::new(rect.left() + 8.0, rect.center().y),
        *open,
        to_color32(palette.dim),
    );
    ui.painter().text(
        Pos2::new(rect.left() + 22.0, rect.center().y),
        Align2::LEFT_CENTER,
        title,
        ui_font(12.0, if *open { Weight::Semibold } else { Weight::Medium }),
        to_color32(if *open {
            palette.text
        } else {
            palette.secondary_text
        }),
    );
    if modified {
        ui.painter().circle_filled(
            Pos2::new(rect.right() - 8.0, rect.center().y),
            3.0,
            to_color32(palette.accent),
        );
    } else if let Some(sum) = right_summary {
        let font = ui_font(11.0, Weight::Medium);
        let clipped = elide_text(ui.painter(), sum, font.clone(), (w * 0.52).max(60.0));
        ui.painter().text(
            Pos2::new(rect.right() - 6.0, rect.center().y),
            Align2::RIGHT_CENTER,
            clipped,
            font,
            to_color32(palette.dim),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn show_film_and_paper_step(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    edit: &mut FrameEdit,
    state: &mut DevelopUiState,
    is_raw: bool,
    latitude: &LatitudeReply,
) -> bool {
    let mut changed = false;
    let mut thumb_budget = 28usize;

    // ========================================================================
    // A. `StockPreviewPanel` Maker-Grouped 2D Film Grid (121 stocks) + `StripSplit`
    // ========================================================================
    fold_rule(ui, palette);
    {
        let hdr_w = ui.available_width().max(160.0);
        let (hdr_bg_rect, _) = ui.allocate_exact_size(Vec2::new(hdr_w, 31.0), Sense::hover());
        if ui.rect_contains_pointer(hdr_bg_rect) {
            ui.painter().rect_filled(
                hdr_bg_rect,
                CornerRadius::same(4),
                to_color32(palette.card).gamma_multiply(0.5),
            );
        }
        let mut hdr_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(hdr_bg_rect)
                .layout(egui::Layout::left_to_right(egui::Align::Center)),
        );
        let (h_rect, h_resp) = hdr_ui.allocate_exact_size(Vec2::new(82.0, 31.0), Sense::click());
        if h_resp.hovered() {
            hdr_ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
        }
        if h_resp.clicked() {
            state.film_open = !state.film_open;
        }
        paint_chevron(
            hdr_ui.painter(),
            Pos2::new(h_rect.left() + 8.0, h_rect.center().y),
            state.film_open,
            to_color32(palette.dim),
        );
        hdr_ui.painter().text(
            Pos2::new(h_rect.left() + 22.0, h_rect.center().y),
            Align2::LEFT_CENTER,
            tr_clean(i18n, "Film"),
            ui_font(
                12.0,
                if state.film_open {
                    Weight::Semibold
                } else {
                    Weight::Medium
                },
            ),
            to_color32(if state.film_open {
                palette.text
            } else {
                palette.secondary_text
            }),
        );

        hdr_ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            let flt_lbl = format!("{} ▾", state.film_filter.label_localized(i18n));
            let flt_resp = studio_mini_button(ui, palette, &flt_lbl, true);
            let flt_pop = ui.make_persistent_id("film_shelf_filter_pop");
            if flt_resp.clicked() {
                egui::Popup::toggle_id(ui.ctx(), flt_pop);
            }
            egui::Popup::menu(&flt_resp).id(flt_pop).show(|ui| {
                ui.set_min_width(148.0);
                for f in [
                    FilmShelfFilter::All,
                    FilmShelfFilter::Favourites,
                    FilmShelfFilter::ColourNegative,
                    FilmShelfFilter::Slide,
                    FilmShelfFilter::CineNegative,
                    FilmShelfFilter::BwNegative,
                ] {
                    if studio_menu_item(
                        ui,
                        palette,
                        &f.label_localized(i18n),
                        state.film_filter == f,
                        true,
                    )
                    .clicked()
                    {
                        state.film_filter = f;
                        ui.close();
                    }
                }
            });

            let search_hint = format!("{}…", tr_clean(i18n, "Search"));
            let _ = studio_text_edit(
                ui,
                palette,
                &mut state.film_search,
                &search_hint,
                96.0,
                false,
            );
        });
    }

    if state.film_open {
            ui.add_space(4.0);
            let q = state.film_search.trim().to_ascii_lowercase();
            let makers = ["Kodak", "Fujifilm", "Ilford", "CineStill", "Other"];

            egui::ScrollArea::vertical()
                .id_salt("film_2d_grid_scroll")
                .max_height(state.film_grid_height)
                .show(ui, |ui| {
                    let avail_w = ui.available_width().max(180.0);
                    let cols = ((avail_w / 96.0).floor() as usize).clamp(3, 4);
                    let gap = 6.0;
                    let card_w = (avail_w - gap * ((cols - 1) as f32)) / (cols as f32);
                    let card_h = 68.0;

                    for maker in makers {
                        let group: Vec<&StockEntry> = catalog
                            .filming_stocks()
                            .filter(|s| state.film_filter.matches(s, &state.favourites))
                            .filter(|s| {
                                q.is_empty()
                                    || s.name.to_ascii_lowercase().contains(&q)
                                    || s.short_name.to_ascii_lowercase().contains(&q)
                                    || s.id.to_ascii_lowercase().contains(&q)
                            })
                            .filter(|s| stock_maker(&s.name) == maker)
                            .collect();

                        if group.is_empty() {
                            continue;
                        }

                        let maker_lbl = if maker == "Other" {
                            tr_quad(i18n, "Other", "Other", "其他", "其他", "その他")
                        } else {
                            maker.to_owned()
                        };
                        ui.label(
                            egui::RichText::new(format!("{maker_lbl} ({})", group.len()))
                                .font(ui_font(10.5, Weight::Semibold))
                                .color(to_color32(palette.dim)),
                        );

                        for chunk in group.chunks(cols) {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::splat(gap);
                                for stock in chunk {
                                    let picked = edit.film_stock == stock.id;
                                    let (c_rect, resp) = ui.allocate_exact_size(
                                        Vec2::new(card_w, card_h),
                                        Sense::click(),
                                    );
                                    let sw_c = stock
                                        .swatch
                                        .as_deref()
                                        .map(|h| parse_hex_color(h, Color32::from_rgb(130, 110, 95)))
                                        .unwrap_or(Color32::from_rgb(130, 110, 95));

                                    ui.painter().rect_filled(
                                        c_rect,
                                        CornerRadius::same(7),
                                        to_color32(palette.panel),
                                    );

                                    // Photographic `StockPreviewPanel` upper thumbnail
                                    let pic_h = 38.0;
                                    let pic_rect = Rect::from_min_size(
                                        c_rect.min + Vec2::splat(2.0),
                                        Vec2::new(card_w - 4.0, pic_h),
                                    );
                                    if ui.is_rect_visible(c_rect) {
                                        let rec_paper = catalog
                                            .default_print_for_film(&stock.id)
                                            .unwrap_or("kodak_portra_endura");
                                        let thumb_key = format!("film:{}", stock.id);
                                        let ctx_clone = ui.ctx().clone();
                                        if let Some(th) = state.ensure_stock_thumb(
                                            &ctx_clone,
                                            catalog,
                                            &thumb_key,
                                            &stock.id,
                                            rec_paper,
                                            stock.is_slide(),
                                            false,
                                            &mut thumb_budget,
                                        ) {
                                            ui.painter().image(
                                                th.id(),
                                                pic_rect,
                                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        } else {
                                            ui.painter().rect_filled(
                                                pic_rect,
                                                CornerRadius::same(5),
                                                sw_c.gamma_multiply(0.55),
                                            );
                                        }
                                    }

                                    // Swatch capsule bar along seam
                                    let bar = Rect::from_min_size(
                                        Pos2::new(c_rect.left() + 6.0, pic_rect.bottom() - 2.5),
                                        Vec2::new((card_w * 0.42).clamp(16.0, 30.0), 3.0),
                                    );
                                    ui.painter().rect_filled(bar, CornerRadius::same(2), sw_c);

                                    // Short name & ISO footer
                                    let name_font = ui_font(
                                        10.0,
                                        if picked { Weight::Semibold } else { Weight::Medium },
                                    );
                                    let clipped_nm = elide_text(
                                        ui.painter(),
                                        &stock.short_name,
                                        name_font.clone(),
                                        (card_w - 10.0).max(24.0),
                                    );
                                    ui.painter().text(
                                        Pos2::new(c_rect.left() + 6.0, pic_rect.bottom() + 9.0),
                                        Align2::LEFT_CENTER,
                                        clipped_nm,
                                        name_font,
                                        to_color32(if picked {
                                            palette.text
                                        } else {
                                            palette.secondary_text
                                        }),
                                    );
                                    if let Some(iso) = stock.iso {
                                        ui.painter().text(
                                            Pos2::new(c_rect.left() + 6.0, pic_rect.bottom() + 21.0),
                                            Align2::LEFT_CENTER,
                                            format!("ISO {iso}"),
                                            ui_font(9.0, Weight::Medium),
                                            to_color32(palette.dim),
                                        );
                                    }

                                    let is_fav = state.favourites.contains(&stock.id);
                                    if is_fav {
                                        ui.painter().text(
                                            Pos2::new(c_rect.right() - 5.0, c_rect.bottom() - 7.0),
                                            Align2::RIGHT_CENTER,
                                            "♥",
                                            FontId::new(9.5, FontFamily::Proportional),
                                            to_color32(palette.accent),
                                        );
                                    }

                                    if picked {
                                        ui.painter().rect_stroke(
                                            c_rect,
                                            CornerRadius::same(7),
                                            Stroke::new(1.8, to_color32(palette.selection_frame)),
                                            egui::StrokeKind::Inside,
                                        );
                                    } else {
                                        ui.painter().rect_stroke(
                                            c_rect,
                                            CornerRadius::same(7),
                                            Stroke::new(
                                                1.0,
                                                to_color32(palette.rule).gamma_multiply(0.55),
                                            ),
                                            egui::StrokeKind::Inside,
                                        );
                                    }

                                    let clicked = resp.clicked();
                                    let right_clicked = resp.secondary_clicked();
                                    resp.on_hover_text(&stock.name);

                                    if clicked {
                                        edit.film_stock = stock.id.clone();
                                        if let Some(rec_print) =
                                            catalog.default_print_for_film(&stock.id)
                                        {
                                            edit.print_stock = rec_print.to_owned();
                                            edit.scan_film = false;
                                        } else {
                                            edit.scan_film = true;
                                            edit.digital_intermediate = false;
                                        }
                                        changed = true;
                                    }
                                    if right_clicked {
                                        if is_fav {
                                            state.favourites.remove(&stock.id);
                                        } else {
                                            state.favourites.insert(stock.id.clone());
                                        }
                                    }
                                }
                            });
                        }
                        ui.add_space(4.0);
                    }
                });

        strip_split_grip(
            ui,
            palette,
            "film_strip_split",
            &mut state.film_grid_height,
            88.0,
            340.0,
        );
        ui.add_space(4.0);
    }

    // ========================================================================
    // B. Print Chain (`Minilab / Optical / Cineon DI / Scan`) & 9 Maker-Grouped Papers
    // ========================================================================
    let active_film = catalog.get(&edit.film_stock);
    let film_is_slide = active_film.is_some_and(|s| s.is_slide());
    let film_is_bw = active_film.is_some_and(|s| s.is_monochrome());
    let target_print = active_film.and_then(|s| s.target_print.as_deref());

    let cur_med = if film_is_slide {
        tr_clean(i18n, "Scanned")
    } else if edit.digital_intermediate {
        tr_clean(i18n, "Digital Intermediate")
    } else if edit.scan_film {
        tr_clean(i18n, "No Paper")
    } else {
        catalog
            .get(&edit.print_stock)
            .map(|s| s.short_name.clone())
            .unwrap_or_else(|| edit.print_stock.clone())
    };

    fold_rule(ui, palette);
    draw_collapsible_card_header(
        ui,
        palette,
        "dev_paper_hdr",
        &mut state.paper_open,
        &tr_clean(i18n, "Paper"),
        Some(&cur_med),
        false,
    );

    if state.paper_open {
            state.print_chain = if edit.digital_intermediate {
                PrintChainMode::CineonDi
            } else if edit.scan_film {
                PrintChainMode::DirectScan
            } else {
                PrintChainMode::Print
            };
            ui.add_space(4.0);
            if film_is_slide {
                ui.label(
                    egui::RichText::new(tr_clean(
                        i18n,
                        "A slide is the picture itself: it is scanned, not printed.",
                    ))
                    .size(11.5)
                    .color(to_color32(palette.dim)),
                );
            } else {
                // Truthful 3-Mode Print Chain Switcher (`Print` / `Cineon DI` / `Scan`)
                let lbl_prt = tr_quad(i18n, "Print", "Print", "相纸印相", "相紙印相", "印画紙プリント");
                let lbl_di = tr_quad(
                    i18n,
                    "Cineon DI",
                    "Cineon DI",
                    "中间片 DI",
                    "中間片 DI",
                    "Cineon DI",
                );
                let lbl_scan = tr_clean(i18n, "Scan");
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    let chains = [
                        (PrintChainMode::Print, lbl_prt.as_str(), true),
                        (PrintChainMode::CineonDi, lbl_di.as_str(), !film_is_bw),
                        (PrintChainMode::DirectScan, lbl_scan.as_str(), true),
                    ];
                    for (mode, lbl, en) in chains {
                        if studio_pill(
                            ui,
                            palette,
                            ("prt_chain", format!("{mode:?}")),
                            lbl,
                            state.print_chain == mode,
                            false,
                            en,
                        )
                        .clicked()
                        {
                            state.print_chain = mode;
                            match mode {
                                PrintChainMode::Print => {
                                    edit.digital_intermediate = false;
                                    edit.scan_film = false;
                                }
                                PrintChainMode::CineonDi => {
                                    edit.digital_intermediate = true;
                                    edit.scan_film = false;
                                }
                                PrintChainMode::DirectScan => {
                                    edit.digital_intermediate = false;
                                    edit.scan_film = true;
                                }
                            }
                            changed = true;
                        }
                    }
                });

                if edit.digital_intermediate {
                    ui.add_space(4.0);
                    let di_blue_lbl = tr_quad(
                        i18n,
                        "DI Blue Compensation",
                        "Cineon Blue Layer Compensation",
                        "Cineon 蓝层密度补偿",
                        "Cineon 藍層密度補償",
                        "Cineon ブルーレイヤー補正",
                    );
                    if studio_check_row(
                        ui,
                        palette,
                        "di_blue_comp_chk",
                        &mut edit.digital_intermediate_blue_compensation,
                        false,
                        None,
                        &di_blue_lbl,
                        None,
                        0.0,
                        true,
                    ) {
                        changed = true;
                    }
                } else if !edit.scan_film {
                    ui.add_space(4.0);
                    egui::ScrollArea::vertical()
                        .id_salt("paper_2d_grid_scroll")
                        .max_height(state.paper_grid_height)
                        .show(ui, |ui| {
                            let avail_w = ui.available_width().max(180.0);
                            let cols = 2usize;
                            let gap = 6.0;
                            let card_w = (avail_w - gap) / 2.0;

                            for maker in ["Kodak", "Fujifilm", "Ilford"] {
                                let group: Vec<&StockEntry> = catalog
                                    .printing_stocks()
                                    .filter(|p| stock_maker(&p.name) == maker)
                                    .collect();
                                if group.is_empty() {
                                    continue;
                                }
                                ui.label(
                                    egui::RichText::new(format!("{maker} ({})", group.len()))
                                        .font(ui_font(10.5, Weight::Semibold))
                                        .color(to_color32(palette.dim)),
                                );
                                for pair in group.chunks(cols) {
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = gap;
                                        for p in pair {
                                            let why_not =
                                                catalog.why_not_printed(&edit.film_stock, &p.id);
                                            let compatible = why_not.is_none();
                                            let picked = !edit.scan_film
                                                && !edit.digital_intermediate
                                                && edit.print_stock == p.id;
                                            let is_rec = target_print == Some(p.id.as_str());
                                            let sw_c = p
                                                .swatch
                                                .as_deref()
                                                .map(|h| {
                                                    parse_hex_color(
                                                        h,
                                                        Color32::from_rgb(220, 215, 206),
                                                    )
                                                })
                                                .unwrap_or(Color32::from_rgb(220, 215, 206));

                                            let thumb_id = if ui.is_rect_visible(ui.min_rect()) {
                                                let key =
                                                    format!("paper:{}:{}", edit.film_stock, p.id);
                                                let ctx_c = ui.ctx().clone();
                                                state
                                                    .ensure_stock_thumb(
                                                        &ctx_c,
                                                        catalog,
                                                        &key,
                                                        &edit.film_stock,
                                                        &p.id,
                                                        false,
                                                        false,
                                                        &mut thumb_budget,
                                                    )
                                                    .map(|t| t.id())
                                            } else {
                                                None
                                            };

                                            let kind_loc = tr_clean(i18n, &p.kind);
                                            let resp = draw_paper_card(
                                                ui,
                                                palette,
                                                card_w,
                                                &p.short_name,
                                                &kind_loc,
                                                sw_c,
                                                thumb_id,
                                                picked,
                                                compatible,
                                                is_rec,
                                            );
                                            if let Some(reason) = why_not {
                                                resp.on_hover_text(tr_clean(i18n, reason));
                                            } else if resp.clicked() {
                                                edit.print_stock = p.id.clone();
                                                edit.scan_film = false;
                                                edit.digital_intermediate = false;
                                                changed = true;
                                            }
                                        }
                                    });
                                }
                                ui.add_space(4.0);
                            }
                        });

                    strip_split_grip(
                        ui,
                        palette,
                        "paper_strip_split",
                        &mut state.paper_grid_height,
                        84.0,
                        280.0,
                    );
                }
            }
            ui.add_space(6.0);
        }

    // ========================================================================
    // C. `Decode` Section (`Exposure` + Meter, Camera Filter, RAW WB `2000..25000K` + Presets,
    //    `Scene Latitude`, `Decode Curve`)
    // ========================================================================
    fold_rule(ui, palette);
    draw_collapsible_card_header(
        ui,
        palette,
        "dev_decode_hdr",
        &mut state.decode_open,
        &tr_clean(i18n, "Decode"),
        None,
        edit.exposure_compensation_ev.abs() > 1e-4
            || !edit.decode.temperature_as_shot
            || !edit.decode.decode_curve.is_identity(),
    );

    if state.decode_open {
            ui.add_space(4.0);

            // 1. Film Exposure (`-8..+8 EV`) + Localized 7-Mode Auto-Exposure Meter Pill
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Exposure"))
                        .size(11.0)
                        .color(to_color32(palette.secondary_text)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let meter_name = if !edit.auto_exposure {
                        tr_clean(i18n, "Meter off")
                    } else {
                        auto_exposure_label(i18n, edit.auto_exposure_method)
                    };
                    let btn_txt = format!("{}: {meter_name} ▾", tr_clean(i18n, "Meter"));
                    let m_resp = studio_mini_button(ui, palette, &btn_txt, true);
                    let m_pop = ui.make_persistent_id("dev_meter_pop");
                    if m_resp.clicked() {
                        egui::Popup::toggle_id(ui.ctx(), m_pop);
                    }
                    egui::Popup::menu(&m_resp).id(m_pop).show(|ui| {
                        ui.set_min_width(176.0);
                        for m in [
                            AutoExposureMethod::Balanced,
                            AutoExposureMethod::Center,
                            AutoExposureMethod::ProtectHighlights,
                            AutoExposureMethod::ProtectShadows,
                            AutoExposureMethod::CenterWeighted,
                            AutoExposureMethod::Average,
                            AutoExposureMethod::Median,
                        ] {
                            let lbl = auto_exposure_label(i18n, m);
                            if studio_menu_item(
                                ui,
                                palette,
                                &lbl,
                                edit.auto_exposure && edit.auto_exposure_method == m,
                                true,
                            )
                            .clicked()
                            {
                                edit.auto_exposure = true;
                                edit.auto_exposure_method = m;
                                changed = true;
                                ui.close();
                            }
                        }
                        ui.separator();
                        if studio_menu_item(
                            ui,
                            palette,
                            &tr_clean(i18n, "Meter off"),
                            !edit.auto_exposure,
                            true,
                        )
                        .clicked()
                        {
                            edit.auto_exposure = false;
                            changed = true;
                            ui.close();
                        }
                    });
                });
            });

            changed |= studio_slider(
                ui,
                palette,
                "dev_film_exp",
                &mut edit.exposure_compensation_ev,
                SliderSpec::new(&tr_clean(i18n, "Film Exposure"), -8.0, 8.0, 0.0)
                    .decimals(1)
                    .suffix(" EV")
                    .show_plus(true),
            );

            // Wratten Optical Camera Filter (`camera_filter`: `""`, `w8..w58`, `WIRE_SCHEMA_FIELDS` #98)
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let cf_title = tr_quad(
                    i18n,
                    "Camera Filter",
                    "Lens Filter",
                    "镜头滤色镜",
                    "鏡頭濾色鏡",
                    "レンズフィルター",
                );
                ui.label(
                    egui::RichText::new(cf_title)
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cur_cf = camera_filter_label(i18n, &edit.effects.camera_filter);
                    let cf_resp =
                        studio_mini_button(ui, palette, &format!("{cur_cf} ▾"), true);
                    let cf_pop = ui.make_persistent_id("dev_cam_filter_pop");
                    if cf_resp.clicked() {
                        egui::Popup::toggle_id(ui.ctx(), cf_pop);
                    }
                    egui::Popup::menu(&cf_resp).id(cf_pop).show(|ui| {
                        ui.set_min_width(172.0);
                        for code in ["", "w8", "w11", "w12", "w15", "w21", "w25", "w47", "w58"] {
                            let lbl = camera_filter_label(i18n, code);
                            if studio_menu_item(
                                ui,
                                palette,
                                &lbl,
                                edit.effects.camera_filter == code,
                                true,
                            )
                            .clicked()
                            {
                                edit.effects.camera_filter = code.to_owned();
                                changed = true;
                                ui.close();
                            }
                        }
                    });
                });
            });

            ui.add_space(6.0);

            // 2. RAW White Balance (`WhiteBalancePreset` + `2000..25000 K` + `Tint -150..+150` + Eyedropper)
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "White Balance"))
                        .size(11.0)
                        .color(to_color32(palette.secondary_text)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;

                    // Reset WB icon button
                    let (rst_r, rst_resp) =
                        ui.allocate_exact_size(Vec2::splat(21.0), Sense::click());
                    paint_reset_glyph(
                        ui.painter(),
                        rst_r.center(),
                        5.2,
                        if rst_resp.hovered() {
                            to_color32(palette.text)
                        } else {
                            to_color32(palette.secondary_text)
                        },
                    );
                    if rst_resp.on_hover_text(tr_clean(i18n, "Reset")).clicked() {
                        edit.decode.white_balance = WhiteBalancePreset::AsShot;
                        edit.decode.temperature_k = 5500.0;
                        edit.decode.tint = 0.0;
                        edit.decode.temperature_as_shot = true;
                        edit.decode.tint_as_shot = true;
                        changed = true;
                    }

                    // WB Eyedropper
                    let wb_eye_lbl = format!(
                        "⊕ {}",
                        tr_quad(i18n, "Eyedropper", "WB", "吸管", "吸管", "スポイト")
                    );
                    if studio_pill(
                        ui,
                        palette,
                        "dev_wb_eye",
                        &wb_eye_lbl,
                        false,
                        state.wb_eyedropper_active,
                        is_raw,
                    )
                    .on_hover_text(tr_clean(i18n, "Click a neutral grey in the picture"))
                    .clicked()
                    {
                        state.wb_eyedropper_active = !state.wb_eyedropper_active;
                    }

                    // `WhiteBalancePreset` menu (`As Shot`, `Daylight`, `Cloudy`, `Shade`, `Tungsten`, `Fluorescent`, `Flash`, `Custom`)
                    let wb_lbl =
                        format!("{} ▾", wb_preset_label(i18n, edit.decode.white_balance));
                    let wb_resp = studio_mini_button(ui, palette, &wb_lbl, is_raw);
                    let wb_pop = ui.make_persistent_id("dev_wb_preset_pop");
                    if wb_resp.clicked() {
                        egui::Popup::toggle_id(ui.ctx(), wb_pop);
                    }
                    egui::Popup::menu(&wb_resp).id(wb_pop).show(|ui| {
                        ui.set_min_width(150.0);
                        for (preset, k_val, t_val) in [
                            (WhiteBalancePreset::AsShot, 5500.0f32, 0.0f32),
                            (WhiteBalancePreset::Daylight, 5500.0, 4.0),
                            (WhiteBalancePreset::Cloudy, 6500.0, 8.0),
                            (WhiteBalancePreset::Shade, 7500.0, 12.0),
                            (WhiteBalancePreset::Tungsten, 3200.0, -4.0),
                            (WhiteBalancePreset::Fluorescent, 4000.0, 18.0),
                            (WhiteBalancePreset::Flash, 5600.0, 6.0),
                            (WhiteBalancePreset::Custom, edit.decode.temperature_k, edit.decode.tint),
                        ] {
                            let lbl = wb_preset_label(i18n, preset);
                            if studio_menu_item(
                                ui,
                                palette,
                                &lbl,
                                edit.decode.white_balance == preset,
                                true,
                            )
                            .clicked()
                            {
                                edit.decode.white_balance = preset;
                                let as_shot = preset == WhiteBalancePreset::AsShot;
                                edit.decode.temperature_as_shot = as_shot;
                                edit.decode.tint_as_shot = as_shot;
                                edit.decode.temperature_k = k_val;
                                edit.decode.tint = t_val;
                                changed = true;
                                ui.close();
                            }
                        }
                    });
                });
            });

            let as_shot_txt = tr_clean(i18n, "As Shot");
            let temp_sub = if edit.decode.temperature_as_shot {
                Some(as_shot_txt.as_str())
            } else {
                None
            };
            // Exact model range `2000.0..=25000.0 K` (`DecodeSettings.temperature_k`)
            if studio_slider(
                ui,
                palette,
                "dev_raw_temp",
                &mut edit.decode.temperature_k,
                SliderSpec::new(&tr_clean(i18n, "Temperature"), 2000.0, 25000.0, 5500.0)
                    .sublabel(temp_sub)
                    .suffix(" K")
                    .gradient(
                        Color32::from_rgb(0x4F, 0x7E, 0xC8),
                        Color32::from_rgb(0xD9, 0xA8, 0x4E),
                    )
                    .enabled(is_raw),
            ) {
                edit.decode.temperature_as_shot = false;
                edit.decode.white_balance = WhiteBalancePreset::Custom;
                changed = true;
            }

            let tint_sub = if edit.decode.tint_as_shot {
                Some(as_shot_txt.as_str())
            } else {
                None
            };
            if studio_slider(
                ui,
                palette,
                "dev_raw_tint",
                &mut edit.decode.tint,
                SliderSpec::new(&tr_clean(i18n, "Tint"), -150.0, 150.0, 0.0)
                    .sublabel(tint_sub)
                    .show_plus(true)
                    .gradient(
                        Color32::from_rgb(0x4E, 0xA8, 0x5E),
                        Color32::from_rgb(0xC2, 0x58, 0x9C),
                    )
                    .enabled(is_raw),
            ) {
                edit.decode.tint_as_shot = false;
                edit.decode.white_balance = WhiteBalancePreset::Custom;
                changed = true;
            }

            // `RawExposureTreatment` selector
            ui.add_space(2.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Source exposure"))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                let l_plus = tr_quad(i18n, "Ref +1 EV", "Ref +1 EV", "基准 +1 EV", "基準 +1 EV", "基準 +1 EV");
                let l_ref = tr_quad(i18n, "Source Ref", "Source Ref", "原片基准", "原片基準", "原画基準");
                let l_leg = tr_quad(i18n, "Legacy", "Legacy", "旧版", "舊版", "レガシー");
                changed |= choice_chips(
                    ui,
                    palette,
                    "raw_exp_treat",
                    &mut edit.decode.raw_exposure_treatment,
                    &[
                        (RawExposureTreatment::SourceReferencePlusOne, l_plus.as_str()),
                        (RawExposureTreatment::SourceReference, l_ref.as_str()),
                        (RawExposureTreatment::Legacy, l_leg.as_str()),
                    ],
                );
            });

            ui.add_space(6.0);

            // 3. Live Read-Only `LatitudeReply` Dynamic-Range Meter (`Scene Placement`)
            let stops_held = (latitude.medium_high_ev - latitude.medium_low_ev).max(0.0);
            let lat_sum = format!("{stops_held:.1} EV");
            draw_collapsible_card_header(
                ui,
                palette,
                "dev_scene_lat_hdr",
                &mut state.latitude_open,
                &tr_clean(i18n, "Scene Placement"),
                Some(&lat_sum),
                false,
            );
            if state.latitude_open {
                let meter_w = ui.available_width().max(140.0);
                let (m_rect, _) = ui.allocate_exact_size(Vec2::new(meter_w, 26.0), Sense::hover());
                ui.painter()
                    .rect_filled(m_rect, CornerRadius::same(5), to_color32(palette.panel));
                let bins = &latitude.bins_256;
                if !bins.is_empty() {
                    let peak = bins.iter().copied().fold(1e-5f32, f32::max);
                    let n = bins.len();
                    let col_w = (m_rect.width() - 6.0) / (n as f32);
                    for (bi, &bv) in bins.iter().enumerate() {
                        let h = ((bv / peak).clamp(0.0, 1.0)) * (m_rect.height() - 6.0);
                        if h < 0.6 {
                            continue;
                        }
                        let ev_pos = -8.0 + (bi as f32 / (n.saturating_sub(1).max(1) as f32)) * 16.0;
                        let col = if ev_pos >= latitude.medium_low_ev && ev_pos <= latitude.medium_high_ev {
                            to_color32(palette.latitude_inside)
                        } else if (ev_pos - latitude.medium_low_ev).abs() < 1.2
                            || (ev_pos - latitude.medium_high_ev).abs() < 1.2
                        {
                            to_color32(palette.latitude_edge)
                        } else {
                            to_color32(palette.latitude_beyond)
                        };
                        let x0 = m_rect.left() + 3.0 + (bi as f32) * col_w;
                        ui.painter().rect_filled(
                            Rect::from_min_max(
                                Pos2::new(x0, m_rect.bottom() - 3.0 - h),
                                Pos2::new(x0 + col_w.max(1.0), m_rect.bottom() - 3.0),
                            ),
                            CornerRadius::ZERO,
                            col,
                        );
                    }
                }
                let win_txt = format!(
                    "{:+.1} .. {:+.1} EV  ({stops_held:.1} EV)",
                    latitude.medium_low_ev, latitude.medium_high_ev
                );
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_clean(i18n, "Latitude"))
                            .size(11.0)
                            .color(to_color32(palette.dim)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            egui::RichText::new(win_txt)
                                .font(ui_font(10.5, Weight::Medium))
                                .color(to_color32(palette.secondary_text)),
                        );
                    });
                });
            }

            ui.add_space(4.0);

            // 4. 5-Channel Stop `Decode Curve` with `LatitudeReply` Scene Latitude backdrop!
            draw_collapsible_card_header(
                ui,
                palette,
                "dev_dec_curve_hdr",
                &mut state.decode_curve_open,
                &tr_clean(i18n, "Decode Curve"),
                None,
                !edit.decode.decode_curve.is_identity(),
            );
            if state.decode_curve_open {
                changed |= show_curve_editor(
                    ui,
                    palette,
                    i18n,
                    CurveEditorProps {
                        id_salt: "decode_scene_curve",
                        target: CurveEditorTarget::DecodeScene,
                        curve: &mut edit.decode.decode_curve,
                        active_channel: &mut state.decode_curve_channel,
                        mode: &mut state.decode_curve_mode,
                        selected_point: &mut state.decode_curve_selected_pt,
                        latitude: Some(latitude),
                        histogram_256x4: None,
                        hdr_white_x: None,
                    },
                );
            }
            ui.add_space(6.0);
        }

    // ========================================================================
    // D. `Enlarger` Section (Brightness, Yellow, Magenta, Pre-flash, Multigrade `00..5`,
    //    Dichroic Neutral C/M/Y + Illuminant + Unsharp `Contrast Mask`)
    // ========================================================================
    fold_rule(ui, palette);
    let enl_mod = (edit.enlarger.print_exposure - 1.0).abs() > 1e-3
        || edit.enlarger.y_filter_shift.abs() > 1e-3
        || edit.enlarger.m_filter_shift.abs() > 1e-3
        || edit.enlarger.preflash_exposure > 1e-4
        || edit.enlarger.contrast_mask_active;
    draw_collapsible_card_header(
        ui,
        palette,
        "dev_enl_hdr",
        &mut state.enlarger_open,
        &tr_clean(i18n, "Enlarger"),
        None,
        enl_mod,
    );

    if state.enlarger_open {
            ui.add_space(4.0);
            let enlarger_enabled =
                edit.applies_film() && !film_is_slide && !edit.scan_film && !edit.digital_intermediate;

            let mut bright_stops = edit.enlarger.print_exposure.max(0.05).log2().clamp(-3.0, 3.0);
            if studio_slider(
                ui,
                palette,
                "enl_bright",
                &mut bright_stops,
                SliderSpec::new(&tr_clean(i18n, "Brightness"), -3.0, 3.0, 0.0)
                    .decimals(2)
                    .show_plus(true)
                    .enabled(enlarger_enabled),
            ) {
                edit.enlarger.print_exposure = 2.0f32.powf(bright_stops);
                changed = true;
            }
            changed |= studio_slider(
                ui,
                palette,
                "enl_yellow",
                &mut edit.enlarger.y_filter_shift,
                SliderSpec::new(&tr_clean(i18n, "Yellow"), -1.0, 1.0, 0.0)
                    .decimals(2)
                    .show_plus(true)
                    .gradient(
                        Color32::from_rgb(0xD8, 0xBE, 0x4A),
                        Color32::from_rgb(0x4A, 0x74, 0xD2),
                    )
                    .enabled(enlarger_enabled),
            );
            changed |= studio_slider(
                ui,
                palette,
                "enl_magenta",
                &mut edit.enlarger.m_filter_shift,
                SliderSpec::new(&tr_clean(i18n, "Magenta"), -1.0, 1.0, 0.0)
                    .decimals(2)
                    .show_plus(true)
                    .gradient(
                        Color32::from_rgb(0xC6, 0x56, 0x9C),
                        Color32::from_rgb(0x52, 0xB2, 0x6A),
                    )
                    .enabled(enlarger_enabled),
            );
            let mut pf_ui = (edit.enlarger.preflash_exposure / 0.20).clamp(0.0, 1.0);
            if studio_slider(
                ui,
                palette,
                "enl_preflash",
                &mut pf_ui,
                SliderSpec::new(&tr_clean(i18n, "Pre-flash"), 0.0, 1.0, 0.0)
                    .decimals(2)
                    .enabled(enlarger_enabled),
            ) {
                edit.enlarger.preflash_exposure = pf_ui * 0.20;
                changed = true;
            }

            // Ilford Multigrade `00..5` contrast grade studio pills (`paper_grades.json` exact CC & speed!)
            if edit.print_stock == "ilford_multigrade_iv_rc" || film_is_bw {
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    ui.label(
                        egui::RichText::new(tr_clean(i18n, "Grade"))
                            .size(11.0)
                            .color(to_color32(palette.dim)),
                    );
                    for (g_name, m_cc, y_cc, speed) in [
                        ("00", 0.0f32, 199.0f32, 0.5323f32),
                        ("0", 0.0, 137.9, 0.6642),
                        ("1", 0.0, 99.8, 0.8257),
                        ("2", 0.0, 68.0, 1.0000),
                        ("3", 0.0, 34.1, 1.1590),
                        ("4", 39.1, 0.0, 1.3340),
                        ("5", 151.7, 0.0, 1.3507),
                    ] {
                        if studio_pill(
                            ui,
                            palette,
                            ("mg_grade", g_name),
                            g_name,
                            state.multigrade_grade == g_name,
                            false,
                            enlarger_enabled,
                        )
                        .clicked()
                        {
                            state.multigrade_grade = g_name;
                            edit.enlarger.m_filter_neutral = m_cc;
                            edit.enlarger.y_filter_neutral = y_cc;
                            edit.enlarger.print_exposure = speed;
                            changed = true;
                        }
                    }
                });
            }

            // Advanced Dichroic C/M/Y Neutral Filtration + Illuminant + Unsharp Contrast Mask
            ui.add_space(4.0);
            draw_collapsible_card_header(
                ui,
                palette,
                "dev_enl_adv_hdr",
                &mut state.enlarger_advanced_open,
                &tr_clean(i18n, "Advanced"),
                Some(&edit.enlarger.illuminant.clone()),
                edit.enlarger.contrast_mask_active || edit.enlarger.c_filter_neutral > 0.0,
            );
            if state.enlarger_advanced_open {
                changed |= studio_slider(
                    ui,
                    palette,
                    "enl_c_cc",
                    &mut edit.enlarger.c_filter_neutral,
                    SliderSpec::new(
                        &tr_quad(i18n, "Cyan CC", "Cyan CC", "青滤片 CC", "青濾片 CC", "シアン CC"),
                        0.0,
                        200.0,
                        0.0,
                    )
                    .enabled(enlarger_enabled),
                );
                changed |= studio_slider(
                    ui,
                    palette,
                    "enl_m_cc",
                    &mut edit.enlarger.m_filter_neutral,
                    SliderSpec::new(
                        &tr_quad(i18n, "Magenta CC", "Magenta CC", "品红 CC", "洋紅 CC", "マゼンタ CC"),
                        0.0,
                        200.0,
                        65.0,
                    )
                    .enabled(enlarger_enabled),
                );
                changed |= studio_slider(
                    ui,
                    palette,
                    "enl_y_cc",
                    &mut edit.enlarger.y_filter_neutral,
                    SliderSpec::new(
                        &tr_quad(i18n, "Yellow CC", "Yellow CC", "黄滤片 CC", "黃濾片 CC", "イエロー CC"),
                        0.0,
                        200.0,
                        55.0,
                    )
                    .enabled(enlarger_enabled),
                );
                changed |= studio_slider(
                    ui,
                    palette,
                    "enl_shift_scale",
                    &mut edit.enlarger.filter_shift_scale,
                    SliderSpec::new(
                        &tr_quad(i18n, "Filter Scale", "Filter Scale", "滤片倍率", "濾片倍率", "フィルター倍率"),
                        1.0,
                        60.0,
                        60.0,
                    )
                    .enabled(enlarger_enabled),
                );
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                    for illum in ["TH-KG3", "D50", "D55", "D65"] {
                        if studio_pill(
                            ui,
                            palette,
                            ("enl_illum", illum),
                            illum,
                            edit.enlarger.illuminant == illum,
                            false,
                            enlarger_enabled,
                        )
                        .clicked()
                        {
                            edit.enlarger.illuminant = illum.to_owned();
                            changed = true;
                        }
                    }
                });

                ui.add_space(4.0);
                let cm_lbl = tr_quad(
                    i18n,
                    "Contrast Mask",
                    "Unsharp Contrast Mask",
                    "暗房反差蒙版（结构）",
                    "暗房反差遮罩（結構）",
                    "コントラストマスク",
                );
                if studio_check_row(
                    ui,
                    palette,
                    "enl_cm_active",
                    &mut edit.enlarger.contrast_mask_active,
                    false,
                    None,
                    &cm_lbl,
                    None,
                    0.0,
                    enlarger_enabled,
                ) {
                    changed = true;
                }
                if edit.enlarger.contrast_mask_active {
                    changed |= studio_slider(
                        ui,
                        palette,
                        "enl_cm_hi",
                        &mut edit.enlarger.contrast_mask_highlights,
                        SliderSpec::new(&tr_clean(i18n, "Highlights"), 0.0, 3.0, 0.0)
                            .decimals(2)
                            .enabled(enlarger_enabled),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "enl_cm_sh",
                        &mut edit.enlarger.contrast_mask_shadows,
                        SliderSpec::new(&tr_clean(i18n, "Shadows"), 0.0, 3.0, 0.0)
                            .decimals(2)
                            .enabled(enlarger_enabled),
                    );
                    let core_lbl = tr_quad(i18n, "Core", "Core", "核心阈值", "核心閾值", "コア");
                    changed |= studio_slider(
                        ui,
                        palette,
                        "enl_cm_core",
                        &mut edit.enlarger.contrast_mask_core,
                        SliderSpec::new(&core_lbl, 0.0, 3.0, 1.0)
                            .decimals(2)
                            .enabled(enlarger_enabled),
                    );
                    changed |= studio_slider(
                        ui,
                        palette,
                        "enl_cm_scale",
                        &mut edit.enlarger.contrast_mask_scale,
                        SliderSpec::new(&tr_clean(i18n, "Size"), 0.002, 0.12, 0.03)
                            .decimals(3)
                            .enabled(enlarger_enabled),
                    );
                }
            }
            ui.add_space(6.0);
        }

    // ========================================================================
    // E. `High Dynamic Range` Section (`EDR`, `Enable HDR`, `Peak 0.5..4.0 EV`)
    // ========================================================================
    fold_rule(ui, palette);
    draw_collapsible_card_header(
        ui,
        palette,
        "dev_hdr_hdr",
        &mut state.hdr_open,
        &tr_clean(i18n, "High Dynamic Range"),
        None,
        edit.hdr.enable_hdr || edit.hdr.extended_dynamic_range,
    );
    if state.hdr_open {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(tr_clean(i18n, "Extended Dynamic Range (EDR)"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.hdr.extended_dynamic_range).changed() {
                    if edit.hdr.extended_dynamic_range {
                        edit.hdr.enable_hdr = false;
                    }
                    changed = true;
                }
            });
        });
        ui.horizontal(|ui| {
            ui.label(tr_clean(i18n, "Enable HDR"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.hdr.enable_hdr).changed() {
                    if edit.hdr.enable_hdr {
                        edit.hdr.extended_dynamic_range = false;
                    }
                    changed = true;
                }
            });
        });
        changed |= studio_slider(
            ui,
            palette,
            "hdr_peak_ev",
            &mut edit.hdr.peak_stops,
            SliderSpec::new(&tr_clean(i18n, "HDR Peak Brightness"), 0.5, 4.0, 2.0)
                .decimals(1)
                .suffix(" EV")
                .enabled(edit.hdr.enable_hdr),
        );
        ui.add_space(6.0);
    }

    changed
}

fn show_format_step(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    overscan: &OverscanCatalog,
    edit: &mut FrameEdit,
    state: &mut DevelopUiState,
) -> bool {
    let mut changed = false;

    // 1. Composite Piece OR Physical Film Size (`8mm..8x10` + `Custom`)
    fold_rule(ui, palette);
    ui.add_space(4.0);
    {
        if let Some(pair) = edit.half_frame.as_mut().filter(|p| p.active) {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Half-Frame Pair"))
                        .font(ui_font(12.5, Weight::Semibold))
                        .color(to_color32(palette.text)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if studio_mini_button(ui, palette, &tr_clean(i18n, "Swap the Two Frames"), true)
                        .clicked()
                    {
                        pair.swap_sides = !pair.swap_sides;
                        changed = true;
                    }
                });
            });
            changed |= studio_slider(
                ui,
                palette,
                "pair_div_mm",
                &mut pair.divider_mm,
                SliderSpec::new(&tr_clean(i18n, "Spacing"), 0.5, 6.0, 2.0)
                    .decimals(1)
                    .suffix(" mm"),
            );
        } else if let Some(dbl) = edit.double_exposure.as_mut().filter(|d| d.active) {
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Double Exposure"))
                    .font(ui_font(12.5, Weight::Semibold))
                    .color(to_color32(palette.text)),
            );
            changed |= studio_slider(
                ui,
                palette,
                "dbl_ev_bal",
                &mut dbl.second_ev,
                SliderSpec::new(&tr_clean(i18n, "Balance"), -4.0, 4.0, 0.0)
                    .decimals(1)
                    .suffix(" EV")
                    .show_plus(true),
            );
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                if studio_pill(ui, palette, "dbl_rot90", &tr_clean(i18n, "Turn 90°"), false, false, true)
                    .clicked()
                {
                    dbl.quarter_turns = (dbl.quarter_turns + 1) % 4;
                    changed = true;
                }
                if studio_pill(
                    ui,
                    palette,
                    "dbl_fliph",
                    &tr_clean(i18n, "Flip Horizontally"),
                    dbl.flip_h,
                    false,
                    true,
                )
                .clicked()
                {
                    dbl.flip_h = !dbl.flip_h;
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
                if studio_pill(ui, palette, "dbl_flipv", &fv_lbl, dbl.flip_v, false, true).clicked()
                {
                    dbl.flip_v = !dbl.flip_v;
                    changed = true;
                }
            });
        } else {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Format {of film}"))
                        .font(ui_font(12.5, Weight::Semibold))
                        .color(to_color32(palette.text)),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if studio_pill(
                        ui,
                        palette,
                        "fmt_custom_pill",
                        &tr_clean(i18n, "Custom {film size}"),
                        state.custom_size_enabled,
                        false,
                        !edit.film_edge.active,
                    )
                    .clicked()
                    {
                        state.custom_size_enabled = !state.custom_size_enabled;
                    }
                });
            });
            ui.add_space(4.0);

            let size_cards: &[(&str, f32)] = &[
                ("8mm", 4.9),
                ("110", 17.0),
                ("APS", 30.2),
                ("135", 36.0),
                ("120", 69.5),
                ("4×5", 120.0),
                ("5×7", 170.0),
                ("8×10", 245.0),
            ];
            let sz_en = !edit.film_edge.active && !state.custom_size_enabled;
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                for &(name, mm) in size_cards {
                    let picked = edit.effects.film_frame == name;
                    if studio_pill(ui, palette, ("sz_card", name), name, picked, false, sz_en)
                        .clicked()
                    {
                        edit.effects.film_frame = name.to_owned();
                        edit.effects.film_format_mm = mm;
                        changed = true;
                    }
                }
            });

            if state.custom_size_enabled && !edit.film_edge.active {
                ui.add_space(4.0);
                let l_long = tr_clean(i18n, "Long");
                let l_short = tr_clean(i18n, "Short");
                choice_chips(
                    ui,
                    palette,
                    "cust_ref_side",
                    &mut state.custom_size_short_side,
                    &[(false, l_long.as_str()), (true, l_short.as_str())],
                );
                if studio_slider(
                    ui,
                    palette,
                    "cust_mm_val",
                    &mut state.custom_size_mm,
                    SliderSpec::new(&tr_clean(i18n, "Side Length"), 3.0, 300.0, 36.0)
                        .decimals(1)
                        .suffix(" mm"),
                ) {
                    edit.effects.film_format_mm = if state.custom_size_short_side {
                        (state.custom_size_mm * 1.5).clamp(3.0, 300.0)
                    } else {
                        state.custom_size_mm.clamp(3.0, 300.0)
                    };
                    changed = true;
                }
            }
        }
    }

    ui.add_space(6.0);

    // 2. `Film Edge` (`16` formats, Live Rebate Guide, `Strip`/`Filed`, `6` gates, `ks65`/Holes,
    //    `edge_text`, `carrier`, `falloff`, `f_number`, Fog, Leaks, Body/Frame/Advance)
    fold_rule(ui, palette);
    ui.add_space(4.0);
    {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Film Edge"))
                    .font(ui_font(12.5, Weight::Semibold))
                    .color(to_color32(palette.text)),
            );
            if edit.film_edge.active
                && studio_mini_button(ui, palette, &tr_clean(i18n, "Adjust Framing"), true).clicked()
            {
                state.open_gate_crop_requested = true;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.film_edge.active).changed() {
                    changed = true;
                }
            });
        });

        if edit.film_edge.active {
            ui.add_space(5.0);
            // Live Film Edge Rebate & Sprocket Guide (`palette.rebate`, `palette.perforation`, `palette.edge_ink`)
            draw_film_edge_guide_strip(ui, palette, &edit.film_edge);
            ui.add_space(5.0);

            let g_all = tr_clean(i18n, "All {formats}");
            let g_wide = tr_clean(i18n, "Wide {formats}");
            let g_cine = tr_clean(i18n, "Cine");
            choice_chips(
                ui,
                palette,
                "fe_grp_filter",
                &mut state.format_group,
                &[
                    (FormatGroupFilter::All, g_all.as_str()),
                    (FormatGroupFilter::F135, "135"),
                    (FormatGroupFilter::F120, "120"),
                    (FormatGroupFilter::Wide, g_wide.as_str()),
                    (FormatGroupFilter::Cine, g_cine.as_str()),
                ],
            );

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                for fmt in &overscan.formats {
                    let grp_ok = match state.format_group {
                        FormatGroupFilter::All => true,
                        FormatGroupFilter::F135 => fmt.name == "135" || fmt.name == "135_half",
                        FormatGroupFilter::F120 => {
                            fmt.name.starts_with("120_")
                                && fmt.name != "120_6x12"
                                && fmt.name != "120_6x17"
                        }
                        FormatGroupFilter::Wide => matches!(
                            fmt.name.as_str(),
                            "135_xpan" | "135_sprocket" | "120_6x12" | "120_6x17"
                        ),
                        FormatGroupFilter::Cine => fmt.cine.is_some(),
                    };
                    if !grp_ok {
                        continue;
                    }
                    let picked = edit.film_edge.format == fmt.name;
                    let disp = overscan_format_display_label(i18n, &fmt.name);
                    if studio_pill(
                        ui,
                        palette,
                        ("fe_fmt", fmt.name.as_str()),
                        &disp,
                        picked,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        edit.film_edge.format = fmt.name.clone();
                        changed = true;
                    }
                }
            });

            // View (`Strip` vs `Filed`) & Holes (`White` vs `Black`)
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                ui.label(
                    egui::RichText::new(format!("{}:", tr_clean(i18n, "View")))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                for (m, lbl) in [
                    ("strip", tr_clean(i18n, "Strip")),
                    ("filed", tr_clean(i18n, "Filed")),
                ] {
                    if studio_pill(
                        ui,
                        palette,
                        ("fe_mode", m),
                        &lbl,
                        edit.film_edge.mode == m,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        edit.film_edge.mode = m.to_owned();
                        changed = true;
                    }
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(format!("{}:", tr_clean(i18n, "Holes")))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                for (h, lbl) in [
                    ("white", tr_clean(i18n, "White")),
                    ("black", tr_clean(i18n, "Black")),
                ] {
                    if studio_pill(
                        ui,
                        palette,
                        ("fe_holes", h),
                        &lbl,
                        edit.film_edge.holes == h,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        edit.film_edge.holes = h.to_owned();
                        changed = true;
                    }
                }
            });

            if edit.film_edge.format.starts_with("120_") {
                let mut ks65 = edit.film_edge.perforation == "ks65";
                let ks_lbl = format!("{} (65mm ks65)", tr_clean(i18n, "Perforations"));
                if studio_check_row(
                    ui,
                    palette,
                    "fe_ks65_chk",
                    &mut ks65,
                    false,
                    None,
                    &ks_lbl,
                    None,
                    0.0,
                    true,
                ) {
                    edit.film_edge.perforation = if ks65 {
                        "ks65".to_owned()
                    } else {
                        "none".to_owned()
                    };
                    changed = true;
                }
            }

            // 6 Gates (`auto, square, rounded, eared, kicked, shouldered`)
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                ui.label(
                    egui::RichText::new(format!("{}:", tr_clean(i18n, "Gate")))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                for (g, lbl) in [
                    ("auto", tr_clean(i18n, "Auto")),
                    ("square", tr_clean(i18n, "Square")),
                    ("rounded", tr_clean(i18n, "Rounded")),
                    ("eared", tr_clean(i18n, "Eared")),
                    ("kicked", tr_clean(i18n, "Kicked")),
                    ("shouldered", tr_clean(i18n, "Shouldered")),
                ] {
                    if studio_pill(
                        ui,
                        palette,
                        ("fe_gate", g),
                        &lbl,
                        edit.film_edge.gate == g,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        edit.film_edge.gate = g.to_owned();
                        changed = true;
                    }
                }
            });

            // Carrier (`none`, `glass`, `filed`) & Edge Print custom text (`edge_text`)
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Edge Print"))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                if studio_text_edit(
                    ui,
                    palette,
                    &mut edit.film_edge.edge_text,
                    "KODAK 400TX…",
                    ui.available_width().max(80.0),
                    true,
                )
                .changed()
                {
                    changed = true;
                }
            });

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                let car_lbl = tr_quad(i18n, "Carrier", "Carrier:", "片夹：", "片夾：", "キャリア:");
                ui.label(
                    egui::RichText::new(car_lbl)
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                for (c_id, c_nm) in [
                    ("none", tr_clean(i18n, "None")),
                    ("glass", tr_quad(i18n, "Glass", "Glass", "玻璃压片", "玻璃壓片", "ガラス")),
                    ("filed", tr_clean(i18n, "Filed")),
                ] {
                    if studio_pill(
                        ui,
                        palette,
                        ("fe_carrier", c_id),
                        &c_nm,
                        edit.film_edge.carrier == c_id,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        edit.film_edge.carrier = c_id.to_owned();
                        changed = true;
                    }
                }
            });

            changed |= studio_slider(
                ui,
                palette,
                "fe_fog",
                &mut edit.film_edge.fog,
                SliderSpec::new(&tr_clean(i18n, "Edge fog"), 0.0, 4.0, 1.0).decimals(1),
            );
            changed |= studio_slider(
                ui,
                palette,
                "fe_leaks",
                &mut edit.film_edge.leaks,
                SliderSpec::new(&tr_clean(i18n, "Spool leaks"), 0.0, 4.0, 0.0).decimals(1),
            );
            changed |= studio_slider(
                ui,
                palette,
                "fe_falloff",
                &mut edit.film_edge.falloff,
                SliderSpec::new(&tr_clean(i18n, "Light Falloff"), 0.0, 1.5, 0.0).decimals(2),
            );
            let ap_lbl = tr_quad(
                i18n,
                "Aperture f/",
                "Aperture f/",
                "光圈 f/",
                "光圈 f/",
                "絞り f/",
            );
            changed |= studio_slider(
                ui,
                palette,
                "fe_fnum",
                &mut edit.film_edge.f_number,
                SliderSpec::new(&ap_lbl, 0.0, 64.0, 0.0).decimals(1),
            );

            // Body seed, Frame no. (`Auto 0` / `1..99`), Advance seed
            ui.add_space(2.0);
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(5.0, 4.0);
                let body_s = i18n.tr_fmt(
                    "Body No. %@",
                    &[&(edit.film_edge.camera_seed % 10000).to_string()],
                );
                ui.label(
                    egui::RichText::new(body_s)
                        .font(ui_font(11.0, Weight::Medium))
                        .color(to_color32(palette.secondary_text)),
                );
                if studio_mini_button(ui, palette, &tr_clean(i18n, "Another"), true).clicked() {
                    edit.film_edge.camera_seed = edit
                        .film_edge
                        .camera_seed
                        .wrapping_mul(1664525)
                        .wrapping_add(1013904223)
                        % 9999
                        + 1;
                    changed = true;
                }
                ui.label(
                    egui::RichText::new(format!("{}:", tr_clean(i18n, "Frame no.")))
                        .size(11.0)
                        .color(to_color32(palette.dim)),
                );
                let mut fn_i = edit.film_edge.frame_number as i32;
                if studio_drag_value(
                    ui,
                    palette,
                    egui::DragValue::new(&mut fn_i).range(0..=99).prefix("#"),
                )
                .changed()
                {
                    edit.film_edge.frame_number = fn_i.clamp(0, 99) as u32;
                    changed = true;
                }
                if studio_mini_button(ui, palette, &tr_clean(i18n, "Advance"), true).clicked() {
                    edit.film_edge.frame_seed = edit.film_edge.frame_seed.wrapping_add(1);
                    changed = true;
                }
            });
        }
    }

    ui.add_space(6.0);

    // 3. `Date Back` (`4` Visual Date-Face Cards `LCD, Dots, Data, Perfs`, Date/Data Text Inputs,
    //    `Placement`, `2×2` Corner Pad, `Size`, `Brightness`, `Inset X/Y`)
    fold_rule(ui, palette);
    ui.add_space(4.0);
    {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Date Back"))
                    .font(ui_font(12.5, Weight::Semibold))
                    .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.date_back.active).changed() {
                    if edit.date_back.active && edit.date_back.text.trim().is_empty() {
                        edit.date_back.text = "'26  9 28".to_owned();
                    }
                    if edit.date_back.active && edit.date_back.data_text.trim().is_empty() {
                        edit.date_back.data_text = "1/250  f5.6  ISO400".to_owned();
                    }
                    changed = true;
                }
            });
        });

        if edit.date_back.active {
            ui.add_space(5.0);

            // 4 Visual Date-Face Cards (`LCD`, `Dots`, `Data`, `Perfs`)
            let avail_w = ui.available_width().max(180.0);
            let gap = 5.0;
            let cw = (avail_w - gap * 3.0) / 4.0;
            let faces = [
                ("lcd", "LCD", "'26 09 28"),
                ("dots", &tr_clean(i18n, "Dots"), "26·09·28"),
                ("data", &tr_clean(i18n, "Data"), "250  5.6"),
                ("perfs", &tr_clean(i18n, "Perforation Data"), "▪1/250▪"),
            ];
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (fid, title, sample) in faces {
                    let picked = if fid == "perfs" {
                        edit.date_back.data_placement == "perfs"
                    } else {
                        edit.date_back.style == fid && edit.date_back.data_placement != "perfs"
                    };
                    let (f_rect, f_resp) =
                        ui.allocate_exact_size(Vec2::new(cw, 44.0), Sense::click());
                    ui.painter().rect_filled(
                        f_rect,
                        CornerRadius::same(6),
                        to_color32(palette.panel),
                    );
                    ui.painter().rect_stroke(
                        f_rect,
                        CornerRadius::same(6),
                        Stroke::new(
                            if picked { 1.6 } else { 1.0 },
                            if picked {
                                to_color32(palette.selection_frame)
                            } else {
                                to_color32(palette.rule)
                            },
                        ),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().text(
                        Pos2::new(f_rect.center().x, f_rect.top() + 14.0),
                        Align2::CENTER_CENTER,
                        sample,
                        FontId::new(9.5, FontFamily::Monospace),
                        Color32::from_rgb(0xF6, 0x7E, 0x28),
                    );
                    let t_font = FontId::new(9.5, FontFamily::Proportional);
                    let clipped_t = elide_text(ui.painter(), title, t_font.clone(), cw - 6.0);
                    ui.painter().text(
                        Pos2::new(f_rect.center().x, f_rect.bottom() - 10.0),
                        Align2::CENTER_CENTER,
                        clipped_t,
                        t_font,
                        to_color32(palette.secondary_text),
                    );
                    if f_resp.clicked() {
                        if fid == "perfs" {
                            edit.date_back.style = "data".to_owned();
                            edit.date_back.data_placement = "perfs".to_owned();
                        } else {
                            edit.date_back.style = fid.to_owned();
                            edit.date_back.data_placement = "gap".to_owned();
                        }
                        changed = true;
                    }
                }
            });

            // Date & Shooting Data Text Inputs (fixes empty-string date imprint defect!)
            ui.add_space(5.0);
            ui.horizontal(|ui| {
                ui.add_sized(
                    [58.0, 22.0],
                    egui::Label::new(
                        egui::RichText::new(tr_clean(i18n, "Date"))
                            .size(11.0)
                            .color(to_color32(palette.dim)),
                    ),
                );
                if studio_text_edit(
                    ui,
                    palette,
                    &mut edit.date_back.text,
                    "'26  9 28",
                    ui.available_width().max(80.0),
                    true,
                )
                .changed()
                {
                    changed = true;
                }
            });

            if edit.date_back.style == "data"
                || edit.date_back.data_placement == "perfs"
                || state.date_data_simultaneous
            {
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [58.0, 22.0],
                        egui::Label::new(
                            egui::RichText::new(tr_clean(i18n, "Data"))
                                .size(11.0)
                                .color(to_color32(palette.dim)),
                        ),
                    );
                    if studio_text_edit(
                        ui,
                        palette,
                        &mut edit.date_back.data_text,
                        "1/250  f5.6",
                        ui.available_width().max(80.0),
                        true,
                    )
                    .changed()
                    {
                        changed = true;
                    }
                });
            }

            let sim_lbl = tr_quad(
                i18n,
                "Date + Data Together",
                "Print Date & Between-Frame Data Together",
                "同时印上画面日期与片间数据",
                "同時印上畫面日期與片間數據",
                "日付とコマ間データを同時印字",
            );
            let _ = studio_check_row(
                ui,
                palette,
                "db_sim_date_data",
                &mut state.date_data_simultaneous,
                false,
                None,
                &sim_lbl,
                None,
                0.0,
                true,
            );

            // Placement (`Frame` vs `Rebate`) + `2×2` Corner Pad
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if let Some(new_c) =
                    studio_corner_grid_2x2(ui, palette, "db_corner_2x2", &edit.date_back.corner)
                {
                    edit.date_back.corner = new_c.to_owned();
                    changed = true;
                }
                ui.add_space(6.0);
                ui.vertical(|ui| {
                    ui.label(
                        egui::RichText::new(tr_clean(i18n, "Place"))
                            .size(10.5)
                            .color(to_color32(palette.dim)),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        for (pl, lbl) in [
                            ("frame", tr_clean(i18n, "Frame")),
                            ("rebate", tr_clean(i18n, "Edge")),
                        ] {
                            if studio_pill(
                                ui,
                                palette,
                                ("db_place", pl),
                                &lbl,
                                edit.date_back.placement == pl,
                                false,
                                true,
                            )
                            .clicked()
                            {
                                edit.date_back.placement = pl.to_owned();
                                changed = true;
                            }
                        }
                    });
                });
            });

            changed |= studio_slider(
                ui,
                palette,
                "db_size",
                &mut edit.date_back.size,
                SliderSpec::new(&tr_clean(i18n, "Size"), 0.4, 3.0, 1.0)
                    .decimals(1)
                    .suffix("×"),
            );
            let mut bright_mult = 2.0f32.powf(edit.date_back.exposure_ev - 5.5).clamp(1.0, 3.0);
            if studio_slider(
                ui,
                palette,
                "db_bright",
                &mut bright_mult,
                SliderSpec::new(&tr_clean(i18n, "Brightness"), 1.0, 3.0, 1.0)
                    .decimals(1)
                    .suffix("×"),
            ) {
                edit.date_back.exposure_ev = 5.5 + bright_mult.log2();
                changed = true;
            }
            let inset_x_lbl =
                tr_quad(i18n, "Inset X", "Inset X", "水平内距 X", "水平內距 X", "X 余白");
            let inset_y_lbl =
                tr_quad(i18n, "Inset Y", "Inset Y", "垂直内距 Y", "垂直內距 Y", "Y 余白");
            changed |= studio_slider(
                ui,
                palette,
                "db_inset_x",
                &mut edit.date_back.inset_x,
                SliderSpec::new(&inset_x_lbl, 0.0, 30.0, 3.0)
                    .decimals(1)
                    .suffix("%"),
            );
            changed |= studio_slider(
                ui,
                palette,
                "db_inset_y",
                &mut edit.date_back.inset_y,
                SliderSpec::new(&inset_y_lbl, 0.0, 30.0, 2.4)
                    .decimals(1)
                    .suffix("%"),
            );
        }
    }

    ui.add_space(6.0);

    // 4. `Effects` Section (`antihalation_removed`, `grain_sublayers_active`, Grain, Halation, Glare, Couplers, Advanced)
    fold_rule(ui, palette);
    ui.add_space(4.0);
    {
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Effects"))
                .font(ui_font(12.5, Weight::Semibold))
                .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label(tr_clean(i18n, "Remove anti-halation layer"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.effects.antihalation_removed).changed() {
                    changed = true;
                }
            });
        });

        ui.horizontal(|ui| {
            ui.label(tr_clean(i18n, "Grain sub-layers"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edit.effects.grain_sublayers_active).changed() {
                    changed = true;
                }
            });
        });

        if studio_slider(
            ui,
            palette,
            "fx_grain",
            &mut edit.effects.grain_amount,
            SliderSpec::new(&tr_clean(i18n, "Grain"), 0.0, 2.0, 1.0)
                .decimals(2)
                .suffix("×"),
        ) {
            edit.effects.grain_active = edit.effects.grain_amount > 1e-4;
            changed = true;
        }
        changed |= studio_slider(
            ui,
            palette,
            "fx_grain_soft",
            &mut edit.effects.grain_softness_um,
            SliderSpec::new(&tr_clean(i18n, "Grain Softness"), 0.0, 16.0, 0.0)
                .decimals(1)
                .suffix(" µm")
                .enabled(edit.effects.grain_amount > 1e-4),
        );
        if studio_slider(
            ui,
            palette,
            "fx_hal",
            &mut edit.effects.halation_amount,
            SliderSpec::new(&tr_clean(i18n, "Halation"), 0.0, 4.0, 1.0)
                .decimals(2)
                .suffix("×"),
        ) {
            edit.effects.halation_active = edit.effects.halation_amount > 1e-4;
            changed = true;
        }
        changed |= studio_slider(
            ui,
            palette,
            "fx_scat",
            &mut edit.effects.halation_scatter_amount,
            SliderSpec::new(&tr_clean(i18n, "Scatter"), 0.0, 1.0, 1.0).decimals(2),
        );
        if studio_slider(
            ui,
            palette,
            "fx_glare",
            &mut edit.enlarger.glare_amount,
            SliderSpec::new(&tr_clean(i18n, "Glare"), 0.0, 30.0, 1.0)
                .decimals(1)
                .suffix("×")
                .enabled(!edit.scan_film && !edit.digital_intermediate),
        ) {
            edit.enlarger.glare_active = edit.enlarger.glare_amount > 1e-4;
            changed = true;
        }
        if studio_slider(
            ui,
            palette,
            "fx_couplers",
            &mut edit.effects.dir_couplers_amount,
            SliderSpec::new(&tr_clean(i18n, "Couplers"), 0.0, 4.0, 1.0)
                .decimals(2)
                .suffix("×"),
        ) {
            edit.effects.dir_couplers_active = edit.effects.dir_couplers_amount > 1e-4;
            changed = true;
        }

        draw_collapsible_card_header(
            ui,
            palette,
            "fx_adv_emulsion_hdr",
            &mut state.effects_advanced_open,
            &tr_clean(i18n, "Advanced"),
            None,
            (edit.effects.density_curve_gamma - 1.0).abs() > 1e-3
                || edit.effects.halation_boost_ev > 1e-3,
        );
        if state.effects_advanced_open {
            let hal_boost_lbl = tr_quad(
                i18n,
                "Halation Boost",
                "Halation Boost",
                "光晕增益",
                "光暈增益",
                "ハレーションブースト",
            );
            let hal_head_lbl = tr_quad(
                i18n,
                "Halation Headroom",
                "Halation Headroom",
                "光晕宽容度",
                "光暈寬容度",
                "ハレーションヘッドルーム",
            );
            let dens_gamma_lbl = tr_quad(
                i18n,
                "Density Gamma",
                "Density Gamma",
                "密度伽马",
                "密度伽瑪",
                "濃度ガンマ",
            );
            changed |= studio_slider(
                ui,
                palette,
                "fx_hal_boost",
                &mut edit.effects.halation_boost_ev,
                SliderSpec::new(&hal_boost_lbl, 0.0, 8.0, 0.0)
                    .decimals(1)
                    .suffix(" EV"),
            );
            changed |= studio_slider(
                ui,
                palette,
                "fx_hal_head",
                &mut edit.effects.halation_headroom_ev,
                SliderSpec::new(&hal_head_lbl, 0.0, 8.0, 4.0)
                    .decimals(1)
                    .suffix(" EV"),
            );
            changed |= studio_slider(
                ui,
                palette,
                "fx_dens_gamma",
                &mut edit.effects.density_curve_gamma,
                SliderSpec::new(&dens_gamma_lbl, 0.2, 4.0, 1.0).decimals(2),
            );
        }
    }

    ui.add_space(6.0);

    // 5. `LeakSection` (`Light Leak` + `Shuffle` + `Strength`, `Rate`, `Front` + `Edge Burn`)
    fold_rule(ui, palette);
    ui.add_space(4.0);
    {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Light Leak"))
                    .font(ui_font(12.5, Weight::Semibold))
                    .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_mini_button(ui, palette, &tr_clean(i18n, "Shuffle {a light leak}"), true)
                    .clicked()
                {
                    edit.leak.seed = edit.leak.seed.wrapping_add(31337);
                    changed = true;
                }
            });
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for (k, lbl) in [
                ("off", tr_clean(i18n, "Off")),
                ("auto", tr_clean(i18n, "Camera's Own {a light leak}")),
                ("band", tr_clean(i18n, "Band {a light leak}")),
                ("wash", tr_clean(i18n, "Wash {a light leak}")),
                ("spot", tr_clean(i18n, "Spot {a light leak}")),
            ] {
                if studio_pill(
                    ui,
                    palette,
                    ("lk_kind", k),
                    &lbl,
                    edit.leak.kind == k,
                    false,
                    true,
                )
                .clicked()
                {
                    edit.leak.kind = k.to_owned();
                    changed = true;
                }
            }
        });
        if edit.leak.kind != "off" {
            let spread_lbl =
                tr_quad(i18n, "Spread", "Spread", "扩散范围", "擴散範圍", "広がり");
            let side_tint_lbl = tr_quad(
                i18n,
                "Side Tint",
                "Side Tint",
                "前后色调",
                "前後色調",
                "表裏の色味",
            );
            changed |= studio_slider(
                ui,
                palette,
                "lk_strength",
                &mut edit.leak.amount,
                SliderSpec::new(&tr_clean(i18n, "Strength {a light leak}"), 0.0, 4.0, 1.0).decimals(2),
            );
            changed |= studio_slider(
                ui,
                palette,
                "lk_rate",
                &mut edit.leak.rate,
                SliderSpec::new(&spread_lbl, 0.0, 1.0, 1.0).decimals(2),
            );
            changed |= studio_slider(
                ui,
                palette,
                "lk_front",
                &mut edit.leak.front,
                SliderSpec::new(&side_tint_lbl, -1.0, 1.0, -1.0)
                    .decimals(2)
                    .show_plus(true),
            );
        }

        ui.add_space(4.0);
        let mut edge_burn_on = edit.leak.edge > 1e-4;
        ui.horizontal(|ui| {
            ui.label(tr_clean(i18n, "Edge Burn {a light leak}"));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_toggle(ui, palette, &mut edge_burn_on).changed() {
                    edit.leak.edge = if edge_burn_on { 1.0 } else { 0.0 };
                    changed = true;
                }
            });
        });
        if edge_burn_on {
            changed |= studio_slider(
                ui,
                palette,
                "lk_edge_burn",
                &mut edit.leak.edge,
                SliderSpec::new(&tr_clean(i18n, "Strength {a light leak}"), 0.0, 4.0, 1.0).decimals(2),
            );
        }
    }

    changed
}

fn draw_film_edge_guide_strip(
    ui: &mut Ui,
    palette: &StudioPalette,
    fe: &spk_contracts::model::FilmEdgeSettings,
) {
    let w = ui.available_width().max(160.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 34.0), Sense::hover());
    ui.painter()
        .rect_filled(rect, CornerRadius::same(6), to_color32(palette.rebate));
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(6),
        Stroke::new(1.0, to_color32(palette.rule)),
        egui::StrokeKind::Inside,
    );

    let hole_c = if fe.holes == "black" {
        to_color32(palette.perforation)
    } else {
        Color32::from_rgb(0xF2, 0xF0, 0xEA)
    };
    let has_perfs = !fe.format.starts_with("120_") || fe.perforation == "ks65";
    if has_perfs {
        let step = 18.0f32;
        let mut x = rect.left() + 8.0;
        while x + 8.0 < rect.right() {
            for y in [rect.top() + 3.0, rect.bottom() - 7.5] {
                ui.painter().rect_filled(
                    Rect::from_min_size(Pos2::new(x, y), Vec2::new(7.5, 4.5)),
                    CornerRadius::same(1),
                    hole_c,
                );
            }
            x += step;
        }
    }

    let ink = if fe.edge_text.trim().is_empty() {
        format!(
            "SPEKTRA {}  ▶ {}A",
            fe.format.to_uppercase(),
            if fe.frame_number == 0 { 24 } else { fe.frame_number }
        )
    } else {
        fe.edge_text.clone()
    };
    ui.painter().text(
        rect.center(),
        Align2::CENTER_CENTER,
        ink,
        FontId::new(9.5, FontFamily::Monospace),
        to_color32(palette.edge_ink),
    );
}

fn overscan_format_display_label(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "135" => "135".to_owned(),
        "135_half" => format!("135 {}", tr_clean(i18n, "Half")),
        "135_xpan" => "XPAN 24×65".to_owned(),
        "135_sprocket" => tr_clean(i18n, "135 Full Width"),
        "120_645" => "645".to_owned(),
        "120_6x6" => "6×6".to_owned(),
        "120_6x7" => "6×7".to_owned(),
        "120_6x8" => "6×8".to_owned(),
        "120_6x9" => "6×9".to_owned(),
        "120_6x12" => "6×12".to_owned(),
        "120_6x17" => "6×17".to_owned(),
        "8_super" => "Super 8".to_owned(),
        "16_super" => "Super 16".to_owned(),
        "35_4perf" => format!(
            "35mm {}",
            tr_quad(i18n, "4-perf", "4-perf", "四齿孔", "四齒孔", "4パーフ")
        ),
        "65_5perf" => format!(
            "65mm {}",
            tr_quad(i18n, "5-perf", "5-perf", "五齿孔", "五齒孔", "5パーフ")
        ),
        "65_15perf" => format!("65mm {}", tr_clean(i18n, "15-perf")),
        other => other.to_owned(),
    }
}

fn auto_exposure_label(i18n: &I18nStore, m: AutoExposureMethod) -> String {
    match m {
        AutoExposureMethod::Balanced => tr_clean(i18n, "balanced"),
        AutoExposureMethod::Center => tr_clean(i18n, "center"),
        AutoExposureMethod::ProtectHighlights => tr_clean(i18n, "protect highlights"),
        AutoExposureMethod::ProtectShadows => tr_clean(i18n, "protect shadows"),
        AutoExposureMethod::CenterWeighted => tr_clean(i18n, "center-weighted (legacy)"),
        AutoExposureMethod::Average => tr_quad(i18n, "Average", "Average", "平均测光", "平均測光", "平均測光"),
        AutoExposureMethod::Median => tr_quad(i18n, "Median", "Median", "中值测光", "中值測光", "中央値"),
    }
}

fn wb_preset_label(i18n: &I18nStore, p: WhiteBalancePreset) -> String {
    match p {
        WhiteBalancePreset::AsShot => tr_clean(i18n, "As Shot"),
        WhiteBalancePreset::Daylight => tr_clean(i18n, "Daylight"),
        WhiteBalancePreset::Cloudy => tr_clean(i18n, "Cloudy"),
        WhiteBalancePreset::Shade => tr_clean(i18n, "Shade"),
        WhiteBalancePreset::Tungsten => tr_clean(i18n, "Tungsten"),
        WhiteBalancePreset::Fluorescent => tr_clean(i18n, "Fluorescent"),
        WhiteBalancePreset::Flash => tr_quad(i18n, "Flash", "Flash", "闪光灯", "閃光燈", "フラッシュ"),
        WhiteBalancePreset::Custom => tr_clean(i18n, "Custom"),
    }
}

fn camera_filter_label(i18n: &I18nStore, code: &str) -> String {
    match code {
        "" => tr_clean(i18n, "None"),
        "w8" => format!("W8 · {}", tr_clean(i18n, "Yellow")),
        "w11" => format!(
            "W11 · {}",
            tr_quad(i18n, "Yellow-Green", "Yellow-Green", "黄绿", "黃綠", "黄緑")
        ),
        "w12" => format!(
            "W12 · {}",
            tr_quad(i18n, "Deep Yellow", "Deep Yellow", "深黄", "深黃", "濃黄")
        ),
        "w15" => format!("W15 · {}", tr_clean(i18n, "Orange")),
        "w21" => format!(
            "W21 · {}",
            tr_quad(i18n, "Deep Orange", "Deep Orange", "深橙", "深橙", "濃オレンジ")
        ),
        "w25" => format!("W25 · {}", tr_clean(i18n, "Red")),
        "w47" => format!("W47 · {}", tr_clean(i18n, "Blue")),
        "w58" => format!("W58 · {}", tr_clean(i18n, "Green")),
        other => other.to_owned(),
    }
}

fn stock_maker(full_name: &str) -> &'static str {
    if full_name.starts_with("Kodak") {
        "Kodak"
    } else if full_name.starts_with("Fujifilm") {
        "Fujifilm"
    } else if full_name.starts_with("Ilford") {
        "Ilford"
    } else if full_name.starts_with("CineStill") {
        "CineStill"
    } else {
        "Other"
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_paper_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    width: f32,
    title: &str,
    sub: &str,
    swatch: Color32,
    thumb_id: Option<egui::TextureId>,
    picked: bool,
    compatible: bool,
    recommended: bool,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 46.0), Sense::click());
    let alpha = if compatible { 1.0 } else { palette.disabled_opacity };
    let bg = if picked {
        to_color32(palette.card)
    } else {
        to_color32(palette.panel)
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(7), bg.gamma_multiply(alpha));

    // Left photographic miniature preview (`StockPreviewPanel`)
    let pic_r = Rect::from_min_size(
        Pos2::new(rect.left() + 4.0, rect.top() + 4.0),
        Vec2::new(40.0, rect.height() - 8.0),
    );
    if let Some(tid) = thumb_id {
        ui.painter().image(
            tid,
            pic_r,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::from_white_alpha((255.0 * alpha) as u8),
        );
    } else {
        ui.painter()
            .rect_filled(pic_r, CornerRadius::same(4), swatch.gamma_multiply(alpha * 0.65));
    }

    let text_x = pic_r.right() + 7.0;
    let max_tw = (rect.right() - text_x - if recommended { 14.0 } else { 5.0 }).max(24.0);
    let t_font = ui_font(10.5, if picked { Weight::Semibold } else { Weight::Medium });
    let s_font = FontId::new(9.0, FontFamily::Proportional);
    let t_clip = elide_text(ui.painter(), title, t_font.clone(), max_tw);
    let s_clip = elide_text(ui.painter(), sub, s_font.clone(), max_tw);

    ui.painter().text(
        Pos2::new(text_x, rect.center().y - 6.0),
        Align2::LEFT_CENTER,
        t_clip,
        t_font,
        to_color32(if picked {
            palette.text
        } else {
            palette.secondary_text
        })
        .gamma_multiply(alpha),
    );
    ui.painter().text(
        Pos2::new(text_x, rect.center().y + 7.0),
        Align2::LEFT_CENTER,
        s_clip,
        s_font,
        to_color32(palette.dim).gamma_multiply(alpha),
    );

    if recommended {
        ui.painter().circle_filled(
            Pos2::new(rect.right() - 8.0, rect.top() + 8.0),
            3.2,
            to_color32(palette.accent),
        );
    }

    if picked {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(7),
            Stroke::new(1.6, to_color32(palette.selection_frame)),
            egui::StrokeKind::Inside,
        );
    } else {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(7),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(alpha * 0.65)),
            egui::StrokeKind::Inside,
        );
    }

    resp
}
