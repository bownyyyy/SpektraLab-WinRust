//! `Library` Mode (`MacLibrarySidebar.swift`, `MacLibraryGrid.swift`, `MacLibraryMovePage.swift`):
//! - 3-Tab Left Navigator (`Library Ctrl+1`, `Facet Filters Ctrl+2`, `Metadata Info Ctrl+3`)
//! - Supports `.spkcatalog`, `.spksession` (`Capture / Selects / Output / Trash`), `Linked Folder`,
//!   and strictly read-only `Capture One` (`.cocatalog` / `.cosessiondb` with `READ-ONLY` badge)
//! - Real leave-one-out `MacFacets` (`compute_leave_one_out_facets`) with live count badges across
//!   Rating, Colour Label, Camera, Lens, and Film Stock
//! - `SquareCellLibraryGrid` (`G`) & right `FloatingBrowser` with always-visible filename, `1–5★`
//!   stars, colour label dots, virtual variant badges (`1/2`), developed status, `2 px` `#FAF8F4`
//!   `selection_frame` ring, `Ctrl`/`Shift` visual-order multi-select, and localized context menu
//! - `LibraryMigrationCover` (`MacLibraryMovePage` parity: `Esc` = *Not Now*, `Enter` = *Move*).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Painter, Pos2, Rect, Sense, Stroke,
    TextureHandle, Ui, Vec2,
};

use spk_contracts::catalog::StockCatalog;
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    CollectionKind, CollectionNode, ColourLabel, FacetFilter, ImageRecord, SourceKind,
    SourceSummary,
};
use spk_contracts::theme::StudioPalette;

use crate::sample_photo::built_in_demo_photos;
use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, paint_chevron, studio_check_row, studio_inspector_card_frame, studio_menu_item,
    studio_mini_button, studio_pill, studio_text_edit, sync_shared_i18n, tr_clean, tr_quad,
    tr_shared_quad,
};
use crate::widgets::controls::{colour_label_rgb, parse_hex_color, segmented_pills};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LibraryNavTab {
    #[default]
    Library,
    Filters,
    Info,
}

#[derive(Clone, Debug)]
pub struct LibraryMigrationState {
    pub destination_path: String,
    pub picture_count: usize,
    pub import_batches: usize,
    pub favourites_count: usize,
    pub linked_folders: usize,
    pub completed: bool,
}

impl Default for LibraryMigrationState {
    fn default() -> Self {
        Self {
            destination_path: r"E:\Photos\SpektraLab-WinRust Library.spkcatalog".to_owned(),
            picture_count: 6,
            import_batches: 2,
            favourites_count: 2,
            linked_folders: 1,
            completed: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LibraryAction {
    OpenImport,
    OpenMigrationCover,
    OpenInDevelop(usize),
    NewVariant(usize),
    CloneVariant(usize),
    PutOnLightTable,
    BatchDevelopDefaults,
    OpenSourcePath(std::path::PathBuf),
    CreateCatalogPath(std::path::PathBuf),
    CreateSessionPath(std::path::PathBuf),
}

/// Resolve a refreshed catalog by identity, never by a stale row number.
/// The reference browser keeps the focus if possible, then prefers its next
/// surviving neighbour in the previous browsing order, then its predecessor.
/// Distinct sources may contain identical image IDs, e.g. a copied catalog.
pub(crate) fn reconcile_catalog_selection(
    previous: &[ImageRecord],
    browsing_order: &[usize],
    primary: usize,
    selected: &BTreeSet<usize>,
    next: &[ImageRecord],
) -> (usize, BTreeSet<usize>) {
    if next.is_empty() { return (0, BTreeSet::new()); }
    let by_key: HashMap<(&str, &str), usize> = next.iter().enumerate()
        .map(|(idx, r)| ((r.source_id.as_str(), r.id.as_str()), idx)).collect();
    let resolve = |idx: usize| {
        previous.get(idx).and_then(|r| by_key.get(&(r.source_id.as_str(), r.id.as_str()))).copied()
    };
    let mut kept: BTreeSet<usize> = selected.iter().filter_map(|&idx| resolve(idx)).collect();
    let focus = resolve(primary).or_else(|| {
        let pos = browsing_order.iter().position(|&idx| idx == primary)?;
        browsing_order[pos+1..].iter().chain(browsing_order[..pos].iter().rev())
            .find_map(|&idx| resolve(idx))
    }).or_else(|| kept.first().copied()).unwrap_or(0);
    // Retain explicit deselection on a surviving primary; a new source or a
    // deleted, selected primary gets an actual focus rather than a stale mark.
    if (kept.is_empty() && resolve(primary).is_none()) || selected.contains(&primary) {
        kept.insert(focus);
    }
    (focus, kept)
}

/// Leave-one-out (`MacFacets`) counts computed across the active collection's `ImageRecord`s.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibraryFacetsSummary {
    pub total_matching: usize,
    /// Leave-one-out count for `min_rating == r` (`r` in `0..=5`, where `0` = all matching other dims).
    pub min_rating_counts: [usize; 6],
    /// Leave-one-out exact count per `ColourLabel`.
    pub colour_counts: Vec<(ColourLabel, usize)>,
    /// Leave-one-out count per camera model.
    pub camera_counts: Vec<(String, usize)>,
    /// Leave-one-out count per lens model.
    pub lens_counts: Vec<(String, usize)>,
    /// Leave-one-out count per film stock id.
    pub film_counts: Vec<(String, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IgnoredFacetDim {
    None,
    Rating,
    Colour,
    Camera,
    Lens,
    Film,
}

fn record_in_collection(rec: &ImageRecord, active_collection_id: &str) -> bool {
    if active_collection_id == "col-trash" || active_collection_id == "fixed:trash" {
        return rec.trashed;
    }
    if rec.trashed {
        return false;
    }
    if active_collection_id == "col-favs" && rec.rating < 5 {
        return false;
    }
    if active_collection_id == "session:selects" && rec.rating < 4 {
        return false;
    }
    if active_collection_id == "session:output" {
        return rec.file_name.ends_with(".JPG")
            || rec.file_name.ends_with(".jpg")
            || rec.file_name.ends_with(".TIF")
            || rec.file_name.ends_with(".tif");
    }
    true
}

fn record_matches_except(
    rec: &ImageRecord,
    active_collection_id: &str,
    facet: &FacetFilter,
    ignore: IgnoredFacetDim,
) -> bool {
    if !record_in_collection(rec, active_collection_id) {
        return false;
    }
    let q = facet.text.trim().to_ascii_lowercase();
    if !q.is_empty() {
        let cam = rec.camera_model.as_deref().unwrap_or("").to_ascii_lowercase();
        let lens = rec.lens_model.as_deref().unwrap_or("").to_ascii_lowercase();
        if !rec.file_name.to_ascii_lowercase().contains(&q)
            && !cam.contains(&q)
            && !lens.contains(&q)
        {
            return false;
        }
    }
    if ignore != IgnoredFacetDim::Rating && rec.rating < facet.min_rating {
        return false;
    }
    if ignore != IgnoredFacetDim::Colour
        && !facet.color_labels.is_empty()
        && !facet.color_labels.contains(&rec.color_label)
    {
        return false;
    }
    if ignore != IgnoredFacetDim::Camera && !facet.camera_models.is_empty() {
        let cam = rec.camera_model.as_deref().unwrap_or("Unknown");
        if !facet.camera_models.iter().any(|c| c == cam) {
            return false;
        }
    }
    if ignore != IgnoredFacetDim::Lens && !facet.lens_models.is_empty() {
        let lens = rec.lens_model.as_deref().unwrap_or("—");
        if !facet.lens_models.iter().any(|l| l == lens) {
            return false;
        }
    }
    if ignore != IgnoredFacetDim::Film
        && !facet.film_stocks.is_empty()
        && !facet.film_stocks.contains(&rec.film_stock)
    {
        return false;
    }
    true
}

/// Computes leave-one-out `MacFacets` counts over `records` (`MacLibraryModels.swift:393-421`).
pub fn compute_leave_one_out_facets(
    records: &[ImageRecord],
    active_collection_id: &str,
    facet: &FacetFilter,
) -> LibraryFacetsSummary {
    let mut out = LibraryFacetsSummary::default();

    for rec in records {
        if record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::None) {
            out.total_matching += 1;
        }
    }

    // 1. Leave-one-out Rating (`Any`, `1★+`..`5★+`)
    for r in 0..=5u8 {
        let cnt = records
            .iter()
            .filter(|rec| {
                record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::Rating)
                    && rec.rating >= r
            })
            .count();
        out.min_rating_counts[r as usize] = cnt;
    }

    // 2. Leave-one-out Colour Labels
    for cl in [
        ColourLabel::None,
        ColourLabel::Red,
        ColourLabel::Orange,
        ColourLabel::Yellow,
        ColourLabel::Green,
        ColourLabel::Blue,
        ColourLabel::Pink,
        ColourLabel::Purple,
    ] {
        let cnt = records
            .iter()
            .filter(|rec| {
                record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::Colour)
                    && rec.color_label == cl
            })
            .count();
        out.colour_counts.push((cl, cnt));
    }

    // 3. Leave-one-out Cameras (including any currently ticked cameras with 0 matches so user can untick)
    let mut cam_map: BTreeMap<String, usize> = BTreeMap::new();
    for chosen in &facet.camera_models {
        cam_map.entry(chosen.clone()).or_insert(0);
    }
    for rec in records {
        let cam = rec
            .camera_model
            .clone()
            .unwrap_or_else(|| "Unknown".to_owned());
        cam_map.entry(cam.clone()).or_insert(0);
        if record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::Camera) {
            *cam_map.entry(cam).or_insert(0) += 1;
        }
    }
    out.camera_counts = sort_facet_map(cam_map);

    // 4. Leave-one-out Lenses
    let mut lens_map: BTreeMap<String, usize> = BTreeMap::new();
    for chosen in &facet.lens_models {
        lens_map.entry(chosen.clone()).or_insert(0);
    }
    for rec in records {
        if let Some(ref lens) = rec.lens_model {
            lens_map.entry(lens.clone()).or_insert(0);
            if record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::Lens) {
                *lens_map.entry(lens.clone()).or_insert(0) += 1;
            }
        }
    }
    out.lens_counts = sort_facet_map(lens_map);

    // 5. Leave-one-out Film Stocks
    let mut film_map: BTreeMap<String, usize> = BTreeMap::new();
    for chosen in &facet.film_stocks {
        film_map.entry(chosen.clone()).or_insert(0);
    }
    for rec in records {
        film_map.entry(rec.film_stock.clone()).or_insert(0);
        if record_matches_except(rec, active_collection_id, facet, IgnoredFacetDim::Film) {
            *film_map.entry(rec.film_stock.clone()).or_insert(0) += 1;
        }
    }
    out.film_counts = sort_facet_map(film_map);

    out
}

fn sort_facet_map(map: BTreeMap<String, usize>) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = map.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v
}

fn cached_records_for_facets(ctx: &egui::Context) -> Arc<Vec<ImageRecord>> {
    let key = egui::Id::NULL.with("spk_lib_records_snapshot");
    if let Some(arc) = ctx.data_mut(|d| d.get_temp::<Arc<Vec<ImageRecord>>>(key)) {
        if !arc.is_empty() {
            return arc;
        }
    }
    Arc::new(
        built_in_demo_photos()
            .into_iter()
            .map(|d| d.record)
            .collect(),
    )
}

fn colour_label_localized(i18n: &I18nStore, cl: ColourLabel) -> String {
    match cl {
        ColourLabel::None => tr_clean(i18n, "None"),
        ColourLabel::Red => tr_clean(i18n, "Red"),
        ColourLabel::Orange => tr_clean(i18n, "Orange"),
        ColourLabel::Yellow => tr_clean(i18n, "Yellow"),
        ColourLabel::Green => tr_clean(i18n, "Green"),
        ColourLabel::Blue => tr_clean(i18n, "Blue"),
        ColourLabel::Pink => tr_clean(i18n, "Pink"),
        ColourLabel::Purple => tr_clean(i18n, "Purple"),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_library_navigator(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    tab: &mut LibraryNavTab,
    sources: &mut Vec<SourceSummary>,
    active_source_idx: &mut usize,
    collections: &[CollectionNode],
    active_collection_id: &mut String,
    facet: &mut FacetFilter,
    sidebar_filter_text: &mut String,
    primary_photo: Option<&ImageRecord>,
    primary_idx: usize,
    paged: bool,
    scope_facets: Option<Result<&LibraryFacetsSummary,&str>>,
) -> Option<LibraryAction> {
    sync_shared_i18n(i18n);
    let mut action = None;

    // 1. 3-Tab Navigator Bar (`Library Ctrl+1` · `Filters Ctrl+2` · `Info Ctrl+3`)
    ui.add_space(4.0);
    let t_lib = tr_clean(i18n, "Library");
    let t_flt = tr_clean(i18n, "Filters");
    let t_inf = tr_clean(i18n, "Info");
    segmented_pills(
        ui,
        palette,
        "lib_nav_tabs",
        tab,
        &[
            (LibraryNavTab::Library, &t_lib),
            (LibraryNavTab::Filters, &t_flt),
            (LibraryNavTab::Info, &t_inf),
        ],
        None,
        26.0,
    );
    ui.add_space(6.0);

    let filter_lower = sidebar_filter_text.trim().to_ascii_lowercase();
    let records_snap = cached_records_for_facets(ui.ctx());

    egui::ScrollArea::vertical()
        .id_salt("lib_nav_scroll")
        .max_height((ui.available_height() - 38.0).max(120.0))
        .show(ui, |ui| match *tab {
            LibraryNavTab::Library => {
                show_library_tree_tab(
                    ui,
                    palette,
                    i18n,
                    sources,
                    active_source_idx,
                    collections,
                    active_collection_id,
                    &filter_lower,
                    &records_snap,
                );
            }
            LibraryNavTab::Filters => {
                if let Some(Ok(summary))=scope_facets {
                    show_facets_filter_tab(ui,palette,i18n,catalog,facet,summary);
                } else if let Some(Err(message))=scope_facets {
                    ui.label(message);
                } else if paged {
                    ui.label(tr_clean(i18n,"Filters"));
                    ui.spinner();
                } else {
                    let summary=compute_leave_one_out_facets(&records_snap,active_collection_id,facet);
                    show_facets_filter_tab(ui,palette,i18n,catalog,facet,&summary);
                }
            }
            LibraryNavTab::Info => {
                if let Some(act) =
                    show_info_metadata_tab(ui, palette, i18n, catalog, primary_photo, primary_idx)
                {
                    action = Some(act);
                }
            }
        });

    // Bottom `+` Menu & Instant Row Filter Bar (`MAC-LIBRARY-UI.md` §4: 30px bar)
    ui.add_space(4.0);
    ui.painter().line_segment(
        [
            Pos2::new(ui.min_rect().left(), ui.cursor().top()),
            Pos2::new(ui.max_rect().right(), ui.cursor().top()),
        ],
        Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.75)),
    );
    ui.add_space(4.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let plus_resp = studio_pill(ui, palette, "lib_plus_menu_btn", "＋", false, false, true);
        let popup_id = ui.make_persistent_id("lib_plus_popup");
        if plus_resp.clicked() {
            egui::Popup::toggle_id(ui.ctx(), popup_id);
        }
        egui::Popup::menu(&plus_resp)
            .id(popup_id)
            .show(|ui| {
                ui.set_min_width(236.0);
                let lbl_imp = format!("{}… (Ctrl+Shift+I)", tr_clean(i18n, "Import Images"));
                if studio_menu_item(ui, palette, &lbl_imp, false, true).clicked() {
                    action = Some(LibraryAction::OpenImport);
                    ui.close();
                }
                let lbl_new_cat = format!("{} (.spkcatalog)", tr_clean(i18n, "New Catalog…"));
                if studio_menu_item(ui, palette, &lbl_new_cat, false, true).clicked() {
                    if let Some(dest) = rfd::FileDialog::new()
                        .set_file_name("Studio.spkcatalog")
                        .save_file()
                    {
                        action = Some(LibraryAction::CreateCatalogPath(dest));
                    }
                    ui.close();
                }
                let lbl_new_ses = tr_quad(
                    i18n,
                    "New Studio Session (.spksession)…",
                    "New Studio Session (.spksession)…",
                    "新建工作室会话 (.spksession)…",
                    "新增工作室工作階段 (.spksession)…",
                    "新規スタジオセッション (.spksession)…",
                );
                if studio_menu_item(ui, palette, &lbl_new_ses, false, true).clicked() {
                    if let Some(dest) = rfd::FileDialog::new()
                        .set_file_name("Shoot Session")
                        .save_file()
                    {
                        action = Some(LibraryAction::CreateSessionPath(dest));
                    }
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &tr_clean(i18n, "Open Catalog or Folder…"),
                    false,
                    true,
                )
                .clicked()
                {
                    let flt_cat = tr_quad(
                        i18n,
                        "Catalogs & Sessions",
                        "Catalogs & Sessions",
                        "图库目录与拍摄会话",
                        "圖庫目錄與拍攝工作階段",
                        "カタログとセッション",
                    );
                    if let Some(picked) = rfd::FileDialog::new()
                        .add_filter(
                            &flt_cat,
                            &[
                                "spkcatalog",
                                "spksession",
                                "cocatalog",
                                "cocatalogdb",
                                "cosessiondb",
                            ],
                        )
                        .pick_file()
                    {
                        action = Some(LibraryAction::OpenSourcePath(picked));
                    }
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &format!("{}…", tr_clean(i18n, "Link a Folder")),
                    false,
                    true,
                )
                .clicked()
                {
                    if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                        action = Some(LibraryAction::OpenSourcePath(folder));
                    }
                    ui.close();
                }
                if studio_menu_item(
                    ui,
                    palette,
                    &tr_clean(i18n, "Develop with Defaults…"),
                    false,
                    true,
                )
                .clicked()
                {
                    action = Some(LibraryAction::BatchDevelopDefaults);
                    ui.close();
                }
                ui.separator();
                if studio_menu_item(
                    ui,
                    palette,
                    &tr_clean(i18n, "Move into a Catalog…"),
                    false,
                    true,
                )
                .clicked()
                {
                    action = Some(LibraryAction::OpenMigrationCover);
                    ui.close();
                }
            });

        let hint = format!("{}…", tr_clean(i18n, "Filter"));
        let _ = studio_text_edit(
            ui,
            palette,
            sidebar_filter_text,
            &hint,
            ui.available_width().max(80.0),
            false,
        );
    });

    action
}

#[allow(clippy::too_many_arguments)]
fn show_library_tree_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    sources: &mut [SourceSummary],
    active_source_idx: &mut usize,
    collections: &[CollectionNode],
    active_collection_id: &mut String,
    filter_lower: &str,
    records: &[ImageRecord],
) {
    let cur_idx = (*active_source_idx).min(sources.len().saturating_sub(1));
    let cur_kind = sources
        .get(cur_idx)
        .map(|s| s.kind)
        .unwrap_or(SourceKind::SpektraCatalog);
    let cur_name = sources
        .get(cur_idx)
        .map(|s| s.name.clone())
        .unwrap_or_else(|| tr_clean(i18n, "SpektraLab Catalog"));
    let is_c1_ro = sources
        .get(cur_idx)
        .is_some_and(|s| s.kind.is_read_only_capture_one() || s.read_only);

    // Studio Source Switcher Card (replaces unstyled native `egui::ComboBox`)
    let full_w = ui.available_width().max(140.0);
    let (src_rect, src_resp) = ui.allocate_exact_size(Vec2::new(full_w, 30.0), Sense::click());
    let src_bg = if src_resp.hovered() {
        to_color32(palette.rule)
    } else {
        to_color32(palette.card)
    };
    ui.painter()
        .rect_filled(src_rect, CornerRadius::same(7), src_bg);
    ui.painter().rect_stroke(
        src_rect,
        CornerRadius::same(7),
        Stroke::new(1.0, to_color32(palette.rule)),
        egui::StrokeKind::Inside,
    );

    paint_source_kind_icon(
        ui.painter(),
        Pos2::new(src_rect.left() + 13.0, src_rect.center().y),
        cur_kind,
        to_color32(palette.accent),
    );

    let ro_reserve = if is_c1_ro { 74.0 } else { 22.0 };
    let name_font = FontId::new(12.0, FontFamily::Proportional);
    let clipped_src = elide_text(
        ui.painter(),
        &cur_name,
        name_font.clone(),
        (src_rect.width() - 28.0 - ro_reserve).max(40.0),
    );
    ui.painter().text(
        Pos2::new(src_rect.left() + 26.0, src_rect.center().y),
        Align2::LEFT_CENTER,
        clipped_src,
        name_font,
        to_color32(palette.text),
    );

    if is_c1_ro {
        let ro_txt = tr_quad(i18n, "Read-Only", "READ-ONLY", "只读", "唯讀", "読取専用");
        let b_rect = Rect::from_center_size(
            Pos2::new(src_rect.right() - 48.0, src_rect.center().y),
            Vec2::new(56.0, 18.0),
        );
        ui.painter()
            .rect_filled(b_rect, CornerRadius::same(4), to_color32(palette.panel));
        ui.painter().text(
            b_rect.center(),
            Align2::CENTER_CENTER,
            ro_txt,
            ui_font(9.5, Weight::Semibold),
            to_color32(palette.accent),
        );
    }
    paint_chevron(
        ui.painter(),
        Pos2::new(src_rect.right() - 11.0, src_rect.center().y),
        true,
        to_color32(palette.secondary_text),
    );

    let src_popup_id = ui.make_persistent_id("lib_source_picker_popup");
    if src_resp.clicked() {
        egui::Popup::toggle_id(ui.ctx(), src_popup_id);
    }
    egui::Popup::menu(&src_resp)
        .id(src_popup_id)
        .show(|ui| {
            ui.set_min_width(full_w.max(240.0));
            for i in 0..sources.len() {
                let kind_tag = match sources[i].kind {
                    SourceKind::SpektraCatalog => ".spkcatalog",
                    SourceKind::SpektraSession => ".spksession",
                    SourceKind::LinkedFolder => &tr_clean(i18n, "Folder"),
                    SourceKind::CaptureOneCatalog | SourceKind::CaptureOneSession => "Capture One",
                };
                let row_lbl = format!(
                    "{}  ({kind_tag} · {})",
                    sources[i].name, sources[i].image_count
                );
                if studio_menu_item(ui, palette, &row_lbl, i == cur_idx, true).clicked() {
                    *active_source_idx = i;
                    let new_kind = sources[i].kind;
                    for (k, s) in sources.iter_mut().enumerate() {
                        s.selected = k == i;
                    }
                    *active_collection_id = match new_kind {
                        SourceKind::SpektraSession | SourceKind::CaptureOneSession => {
                            "session:capture".to_owned()
                        }
                        _ => "col-all".to_owned(),
                    };
                    ui.close();
                }
            }
        });

    if is_c1_ro {
        ui.add_space(4.0);
        ui.label(
            egui::RichText::new(tr_clean(i18n,
                "Capture One's catalog is never written: this one's previews are kept in SpektraLab's own library for it.",
            ))
            .size(10.5)
            .color(to_color32(palette.dim)),
        );
    }

    let is_session = matches!(
        cur_kind,
        SourceKind::SpektraSession | SourceKind::CaptureOneSession
    );
    let non_trashed_cnt = records.iter().filter(|r| !r.trashed).count();
    let trashed_cnt = records.iter().filter(|r| r.trashed).count();
    let selects_cnt = records.iter().filter(|r| !r.trashed && r.rating >= 4).count();

    // Synthesize Session Folders (`Capture / Selects / Output / Trash`) when viewing a `.spksession`
    // whose `collections` slice came from the catalog default bootstrap.
    let session_nodes: Vec<CollectionNode>;
    let effective_nodes: &[CollectionNode] = if is_session
        && !collections
            .iter()
            .any(|n| matches!(n.kind, CollectionKind::Capture | CollectionKind::Selects))
    {
        session_nodes = vec![
            CollectionNode {
                id: "col-all".to_owned(),
                name: tr_clean(i18n, "All Images"),
                kind: CollectionKind::AllImages,
                depth: 0,
                count: non_trashed_cnt,
            },
            CollectionNode {
                id: "session:capture".to_owned(),
                name: tr_clean(i18n, "Capture"),
                kind: CollectionKind::Capture,
                depth: 0,
                count: non_trashed_cnt,
            },
            CollectionNode {
                id: "session:selects".to_owned(),
                name: tr_quad(i18n, "Selects", "Selects", "精选", "精選", "セレクト"),
                kind: CollectionKind::Selects,
                depth: 0,
                count: selects_cnt,
            },
            CollectionNode {
                id: "session:output".to_owned(),
                name: tr_clean(i18n, "Output"),
                kind: CollectionKind::Output,
                depth: 0,
                count: 0,
            },
            CollectionNode {
                id: "col-trash".to_owned(),
                name: tr_clean(i18n, "Trash"),
                kind: CollectionKind::Trash,
                depth: 0,
                count: trashed_cnt,
            },
        ];
        &session_nodes
    } else {
        collections
    };

    ui.add_space(8.0);
    let top_header = if is_session {
        tr_quad(
            i18n,
            "Session Folders",
            "SESSION FOLDERS",
            "会话文件夹",
            "工作階段資料夾",
            "セッションフォルダ",
        )
    } else {
        tr_clean(i18n, "Catalog Collections").to_uppercase()
    };
    ui.label(
        egui::RichText::new(top_header)
            .font(ui_font(10.5, Weight::Semibold))
            .color(to_color32(palette.dim)),
    );
    ui.add_space(2.0);

    let mut shown_user_sec = false;
    let mut shown_folder_sec = false;

    for node in effective_nodes {
        let disp_name = localize_collection_node_name(i18n, node);
        if !filter_lower.is_empty()
            && !disp_name.to_ascii_lowercase().contains(filter_lower)
            && !node.name.to_ascii_lowercase().contains(filter_lower)
        {
            continue;
        }
        if matches!(
            node.kind,
            CollectionKind::Album | CollectionKind::Project | CollectionKind::Group
        ) && node.depth == 0
            && !shown_user_sec
        {
            shown_user_sec = true;
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(tr_clean(i18n, "User Collections").to_uppercase())
                    .font(ui_font(10.5, Weight::Semibold))
                    .color(to_color32(palette.dim)),
            );
            ui.add_space(2.0);
        } else if node.kind == CollectionKind::Folder && node.depth == 0 && !shown_folder_sec {
            shown_folder_sec = true;
            ui.add_space(6.0);
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Folders").to_uppercase())
                    .font(ui_font(10.5, Weight::Semibold))
                    .color(to_color32(palette.dim)),
            );
            ui.add_space(2.0);
        }

        let selected = *active_collection_id == node.id;
        if draw_collection_tree_row(
            ui,
            palette,
            &node.id,
            &disp_name,
            node.kind,
            node.depth,
            node.count,
            selected,
            true,
        ) {
            *active_collection_id = node.id.clone();
        }
    }

    // Linked Folders section (`Capture/Selects/Output/Trash + Linked Folders`)
    let linked_indices: Vec<usize> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind == SourceKind::LinkedFolder)
        .map(|(i, _)| i)
        .collect();
    if !linked_indices.is_empty() {
        ui.add_space(8.0);
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Linked folders").to_uppercase())
                .font(ui_font(10.5, Weight::Semibold))
                .color(to_color32(palette.dim)),
        );
        ui.add_space(2.0);
        for li in linked_indices {
            let l_name = sources[li].name.clone();
            if !filter_lower.is_empty() && !l_name.to_ascii_lowercase().contains(filter_lower) {
                continue;
            }
            let is_active_linked = *active_source_idx == li;
            let online = !sources[li].offline;
            let cnt = sources[li].image_count;
            if draw_collection_tree_row(
                ui,
                palette,
                &format!("linked_src_{li}"),
                &l_name,
                CollectionKind::Folder,
                0,
                cnt,
                is_active_linked,
                online,
            ) {
                *active_source_idx = li;
                for (k, s) in sources.iter_mut().enumerate() {
                    s.selected = k == li;
                }
                *active_collection_id = "col-all".to_owned();
            }
        }
    }
}

fn localize_collection_node_name(i18n: &I18nStore, node: &CollectionNode) -> String {
    match node.kind {
        CollectionKind::AllImages if node.name == "All Images" => tr_quad(
            i18n,
            "All Images",
            "All Images",
            "全部照片",
            "全部照片",
            "すべての画像",
        ),
        CollectionKind::RecentImports if node.name == "Recent Imports" => tr_quad(
            i18n,
            "Recent Imports",
            "Recent Imports",
            "最近导入",
            "最近匯入",
            "最近の読み込み",
        ),
        CollectionKind::Trash if node.name == "Trash" => {
            tr_quad(i18n, "Trash", "Trash", "废纸篓", "資源回收筒", "ゴミ箱")
        }
        CollectionKind::Capture if node.name == "Capture" => tr_quad(
            i18n,
            "Capture",
            "Capture",
            "拍摄目录",
            "拍攝目錄",
            "キャプチャ",
        ),
        CollectionKind::Selects if node.name == "Selects" => {
            tr_quad(i18n, "Selects", "Selects", "精选目录", "精選目錄", "セレクト")
        }
        CollectionKind::Output if node.name == "Output" => {
            tr_quad(i18n, "Output", "Output", "输出目录", "輸出目錄", "出力")
        }
        CollectionKind::Album if node.name == "Favourites 5★" => tr_quad(
            i18n,
            "Favourites 5★",
            "Favourites 5★",
            "精选五星 5★",
            "精選五星 5★",
            "お気に入り 5★",
        ),
        _ => node.name.clone(),
    }
}

fn localize_camera_model_display(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "Unknown" => tr_quad(i18n, "Unknown", "Unknown", "未知", "未知", "不明"),
        "Imported RAW" => tr_quad(
            i18n,
            "Imported RAW",
            "Imported RAW",
            "已导入 RAW",
            "已匯入 RAW",
            "読み込み済み RAW",
        ),
        "Imported Raster" => tr_quad(
            i18n,
            "Imported Raster",
            "Imported Raster",
            "已导入位图",
            "已匯入點陣圖",
            "読み込み済みラスター",
        ),
        other => other.to_owned(),
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_collection_tree_row(
    ui: &mut Ui,
    palette: &StudioPalette,
    id_salt: &str,
    name: &str,
    kind: CollectionKind,
    depth: u32,
    count: usize,
    selected: bool,
    online: bool,
) -> bool {
    let indent = (depth as f32) * 14.0;
    let w = ui.available_width().max(120.0);
    let (r_rect, resp) = ui.allocate_exact_size(Vec2::new(w, 25.0), Sense::click());
    let _ = ui.make_persistent_id(("tree_row", id_salt));

    if selected {
        ui.painter().rect_filled(
            r_rect.shrink2(Vec2::new(1.0, 0.5)),
            CornerRadius::same(6),
            to_color32(palette.selection),
        );
    } else if resp.hovered() {
        ui.painter().rect_filled(
            r_rect.shrink2(Vec2::new(1.0, 0.5)),
            CornerRadius::same(6),
            to_color32(palette.card),
        );
    }

    let fg = if selected {
        to_color32(palette.on_selection)
    } else {
        to_color32(palette.text)
    };

    let icon_c = Pos2::new(r_rect.left() + 12.0 + indent, r_rect.center().y);
    paint_collection_icon(
        ui.painter(),
        icon_c,
        kind,
        if selected {
            to_color32(palette.on_selection)
        } else {
            to_color32(palette.secondary_text)
        },
    );

    // Online/offline dot for linked folders
    let right_pad = if !online { 44.0 } else { 34.0 };
    let font_id = ui_font(12.0, if selected { Weight::Semibold } else { Weight::Medium });
    let max_text_w = (r_rect.width() - (24.0 + indent) - right_pad).max(32.0);
    let clipped = elide_text(ui.painter(), name, font_id.clone(), max_text_w);
    ui.painter().text(
        Pos2::new(r_rect.left() + 24.0 + indent, r_rect.center().y),
        Align2::LEFT_CENTER,
        clipped,
        font_id,
        fg,
    );

    if !online {
        ui.painter().circle_filled(
            Pos2::new(r_rect.right() - 34.0, r_rect.center().y),
            3.2,
            to_color32(palette.danger),
        );
    }

    ui.painter().text(
        Pos2::new(r_rect.right() - 8.0, r_rect.center().y),
        Align2::RIGHT_CENTER,
        format!("{count}"),
        ui_font(11.0, Weight::Semibold),
        if selected {
            to_color32(palette.on_selection).gamma_multiply(0.75)
        } else {
            to_color32(palette.dim)
        },
    );

    resp.clicked()
}

fn paint_source_kind_icon(painter: &Painter, c: Pos2, kind: SourceKind, color: Color32) {
    let stroke = Stroke::new(1.4, color);
    match kind {
        SourceKind::SpektraCatalog | SourceKind::CaptureOneCatalog => {
            let r = Rect::from_center_size(c, Vec2::new(10.0, 12.0));
            painter.rect_stroke(r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(r.left() + 3.0, r.top()), Pos2::new(r.left() + 3.0, r.bottom())],
                stroke,
            );
        }
        SourceKind::SpektraSession | SourceKind::CaptureOneSession => {
            painter.circle_stroke(c, 5.2, stroke);
            painter.circle_filled(c, 2.0, color);
        }
        SourceKind::LinkedFolder => {
            let r = Rect::from_center_size(Pos2::new(c.x, c.y + 1.0), Vec2::new(11.0, 8.5));
            painter.rect_stroke(r, CornerRadius::same(2), stroke, egui::StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(r.left() + 1.0, r.top() - 2.0), Pos2::new(r.left() + 5.0, r.top() - 2.0)],
                stroke,
            );
        }
    }
}

fn paint_collection_icon(painter: &Painter, c: Pos2, kind: CollectionKind, color: Color32) {
    let s = Stroke::new(1.3, color);
    match kind {
        CollectionKind::AllImages => {
            let r = Rect::from_center_size(c, Vec2::splat(9.0));
            painter.rect_stroke(r, CornerRadius::same(1), s, egui::StrokeKind::Inside);
            painter.line_segment([Pos2::new(c.x, r.top()), Pos2::new(c.x, r.bottom())], s);
            painter.line_segment([Pos2::new(r.left(), c.y), Pos2::new(r.right(), c.y)], s);
        }
        CollectionKind::RecentImports => {
            painter.circle_stroke(c, 4.6, s);
            painter.line_segment([c, Pos2::new(c.x, c.y - 2.8)], s);
            painter.line_segment([c, Pos2::new(c.x + 2.4, c.y + 1.0)], s);
        }
        CollectionKind::Capture => {
            painter.circle_stroke(c, 4.6, s);
            painter.circle_filled(c, 1.8, color);
        }
        CollectionKind::Selects | CollectionKind::Album => {
            painter.text(
                c,
                Align2::CENTER_CENTER,
                "★",
                FontId::new(10.5, FontFamily::Proportional),
                color,
            );
        }
        CollectionKind::Output => {
            let r = Rect::from_center_size(c, Vec2::splat(8.5));
            painter.rect_stroke(r, CornerRadius::same(2), s, egui::StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(c.x - 1.5, c.y + 1.5), Pos2::new(c.x + 2.2, c.y - 2.2)],
                s,
            );
        }
        CollectionKind::Trash => {
            let r = Rect::from_center_size(Pos2::new(c.x, c.y + 1.0), Vec2::new(7.5, 8.0));
            painter.rect_stroke(r, CornerRadius::same(1), s, egui::StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(c.x - 5.0, r.top() - 1.5), Pos2::new(c.x + 5.0, r.top() - 1.5)],
                s,
            );
        }
        CollectionKind::Folder | CollectionKind::Project | CollectionKind::Group => {
            let r = Rect::from_center_size(Pos2::new(c.x, c.y + 0.8), Vec2::new(10.0, 7.5));
            painter.rect_stroke(r, CornerRadius::same(1), s, egui::StrokeKind::Inside);
            painter.line_segment(
                [Pos2::new(r.left() + 1.0, r.top() - 1.8), Pos2::new(r.left() + 4.5, r.top() - 1.8)],
                s,
            );
        }
    }
}

fn show_facets_filter_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    facet: &mut FacetFilter,
    summary: &LibraryFacetsSummary,
) {

    ui.horizontal(|ui| {
        ui.strong(tr_clean(i18n, "Filters"));
        ui.label(
            egui::RichText::new(format!("({})", summary.total_matching))
                .font(ui_font(11.0, Weight::Semibold))
                .color(to_color32(palette.dim)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let active = facet.min_rating > 0
                || !facet.color_labels.is_empty()
                || !facet.camera_models.is_empty()
                || !facet.lens_models.is_empty()
                || !facet.film_stocks.is_empty()
                || !facet.text.is_empty();
            if active
                && studio_mini_button(ui, palette, &tr_clean(i18n, "Clear Filters"), true).clicked()
            {
                *facet = FacetFilter::default();
            }
        });
    });

    ui.add_space(4.0);
    let search_hint = format!("{}…", tr_clean(i18n, "Search"));
    let search = studio_text_edit(
        ui,
        palette,
        &mut facet.text,
        &search_hint,
        ui.available_width().max(120.0),
        false,
    );
    if ui.ctx().data_mut(|d| d.remove_temp::<bool>(egui::Id::unique("spk_focus_library_search"))).unwrap_or(false) {
        search.request_focus();
    }


    let facet_card = |palette: &StudioPalette| {
        studio_inspector_card_frame(palette).inner_margin(Margin::symmetric(9, 5))
    };

    // 1. Rating (`All` + `1★+`..`5★+` with leave-one-out counts)
    ui.add_space(4.0);
    facet_card(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Rating").to_uppercase())
                .size(10.0)
                .color(to_color32(palette.dim)),
        );
        ui.add_space(2.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
            for r in 0..=5u8 {
                let cnt = summary.min_rating_counts[r as usize];
                let lbl = if r == 0 {
                    format!("{}·{cnt}", tr_clean(i18n, "All"))
                } else {
                    format!("{r}★+·{cnt}")
                };
                if studio_pill(
                    ui,
                    palette,
                    ("facet_rate", r),
                    &lbl,
                    facet.min_rating == r,
                    false,
                    true,
                )
                .clicked()
                {
                    facet.min_rating = r;
                }
            }
        });
    });

    // 2. Colour Label (coloured dot chips + leave-one-out count badges)
    ui.add_space(4.0);
    facet_card(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Colour Label").to_uppercase())
                .size(10.0)
                .color(to_color32(palette.dim)),
        );
        ui.add_space(2.0);
        for (cl, cnt) in &summary.colour_counts {
            if *cnt == 0 && !facet.color_labels.contains(cl) {
                continue;
            }
            let mut ticked = facet.color_labels.contains(cl);
            let sw = colour_label_rgb(*cl).unwrap_or(to_color32(palette.rule));
            let name = colour_label_localized(i18n, *cl);
            if studio_check_row(
                ui,
                palette,
                ("facet_col", format!("{cl:?}")),
                &mut ticked,
                false,
                Some(sw),
                &name,
                Some(*cnt),
                0.0,
                true,
            ) {
                if ticked {
                    facet.color_labels.push(*cl);
                } else {
                    facet.color_labels.retain(|c| c != cl);
                }
            }
        }
    });

    // 3. Camera Models (dynamic leave-one-out counts)
    ui.add_space(4.0);
    facet_card(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Camera").to_uppercase())
                .size(10.0)
                .color(to_color32(palette.dim)),
        );
        ui.add_space(2.0);
        for (cam, cnt) in &summary.camera_counts {
            let mut ticked = facet.camera_models.iter().any(|c| c == cam);
            let cam_disp = localize_camera_model_display(i18n, cam);
            if studio_check_row(
                ui,
                palette,
                ("facet_cam", cam.as_str()),
                &mut ticked,
                false,
                None,
                &cam_disp,
                Some(*cnt),
                0.0,
                true,
            ) {
                if ticked {
                    facet.camera_models.push(cam.clone());
                } else {
                    facet.camera_models.retain(|c| c != cam);
                }
            }
        }
    });

    // 4. Lenses (dynamic leave-one-out counts over `facet.lens_models`)
    if !summary.lens_counts.is_empty() {
        ui.add_space(4.0);
        facet_card(palette).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                egui::RichText::new(tr_clean(i18n, "Lens").to_uppercase())
                    .size(10.0)
                    .color(to_color32(palette.dim)),
            );
            ui.add_space(2.0);
            for (lens, cnt) in &summary.lens_counts {
                let mut ticked = facet.lens_models.iter().any(|l| l == lens);
                if studio_check_row(
                    ui,
                    palette,
                    ("facet_lens", lens.as_str()),
                    &mut ticked,
                    false,
                    None,
                    lens,
                    Some(*cnt),
                    0.0,
                    true,
                ) {
                    if ticked {
                        facet.lens_models.push(lens.clone());
                    } else {
                        facet.lens_models.retain(|l| l != lens);
                    }
                }
            }
        });
    }

    // 5. Film Stocks (swatch dot + short name + leave-one-out count)
    ui.add_space(4.0);
    facet_card(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Film").to_uppercase())
                .size(10.0)
                .color(to_color32(palette.dim)),
        );
        ui.add_space(2.0);
        for (stock_id, cnt) in &summary.film_counts {
            let entry = catalog.get(stock_id);
            let name = entry
                .map(|s| s.short_name.as_str())
                .unwrap_or(stock_id.as_str());
            let sw = entry
                .and_then(|s| s.swatch.as_deref())
                .map(|h| parse_hex_color(h, Color32::from_rgb(130, 110, 95)));
            let mut ticked = facet.film_stocks.iter().any(|f| f == stock_id);
            if studio_check_row(
                ui,
                palette,
                ("facet_film", stock_id.as_str()),
                &mut ticked,
                false,
                sw,
                name,
                Some(*cnt),
                0.0,
                true,
            ) {
                if ticked {
                    facet.film_stocks.push(stock_id.clone());
                } else {
                    facet.film_stocks.retain(|f| f != stock_id);
                }
            }
        }
    });
}

fn show_info_metadata_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    catalog: &StockCatalog,
    primary_photo: Option<&ImageRecord>,
    primary_idx: usize,
) -> Option<LibraryAction> {
    let mut action = None;
    let Some(rec) = primary_photo else {
        ui.label(
            egui::RichText::new(tr_clean(i18n, "No image selected"))
                .color(to_color32(palette.dim)),
        );
        return None;
    };

    studio_inspector_card_frame(palette).show(ui, |ui| {
        let info_row = |ui: &mut Ui, k: &str, v: &str| {
            ui.horizontal(|ui| {
                ui.add_sized(
                    [82.0, 19.0],
                    egui::Label::new(
                        egui::RichText::new(k)
                            .size(11.0)
                            .color(to_color32(palette.dim)),
                    ),
                );
                let avail = ui.available_width().max(60.0);
                let font = FontId::new(11.5, FontFamily::Proportional);
                let clipped = elide_text(ui.painter(), v, font.clone(), avail);
                ui.label(
                    egui::RichText::new(clipped)
                        .font(font)
                        .color(to_color32(palette.text)),
                )
                .on_hover_text(v);
            });
        };

        info_row(ui, &tr_clean(i18n, "File name"), &rec.file_name);
        info_row(
            ui,
            &tr_clean(i18n, "Taken"),
            rec.capture_time_iso.as_deref().unwrap_or("2026-09-28"),
        );
        let cam_val = rec
            .camera_model
            .as_deref()
            .map(|c| localize_camera_model_display(i18n, c))
            .unwrap_or_else(|| localize_camera_model_display(i18n, "Unknown"));
        info_row(ui, &tr_clean(i18n, "Camera"), &cam_val);
        info_row(ui, &tr_clean(i18n, "Lens"), rec.lens_model.as_deref().unwrap_or("—"));
        info_row(ui, &tr_clean(i18n, "Variant"), &format!("#{}", rec.variant_index));

        let stars = if rec.rating > 0 {
            "★".repeat(rec.rating.min(5) as usize)
        } else {
            tr_clean(i18n, "No Rating")
        };
        info_row(ui, &tr_clean(i18n, "Rating"), &stars);
        info_row(
            ui,
            &tr_clean(i18n, "Colour Label"),
            &colour_label_localized(i18n, rec.color_label),
        );

        let film_name = catalog
            .get(&rec.film_stock)
            .map(|s| s.name.as_str())
            .unwrap_or(&rec.film_stock);
        info_row(ui, &tr_clean(i18n, "Film"), film_name);

        let paper_name = rec
            .paper_stock
            .as_deref()
            .and_then(|pid| catalog.get(pid).map(|s| s.name.clone()))
            .unwrap_or_else(|| tr_clean(i18n, "Scanned"));
        info_row(ui, &tr_clean(i18n, "Paper"), &paper_name);

        info_row(ui, &tr_clean(i18n, "Where"), &rec.path);
        let orig_txt = if rec.offline {
            tr_clean(i18n, "Original missing")
        } else {
            tr_clean(i18n, "Connected")
        };
        info_row(ui, &tr_clean(i18n, "Original {the file}"), &orig_txt);

        ui.add_space(8.0);
        if studio_pill(
            ui,
            palette,
            "info_open_dev_cta",
            &tr_clean(i18n, "Open in Develop"),
            false,
            true,
            true,
        )
        .clicked()
        {
            action = Some(LibraryAction::OpenInDevelop(primary_idx));
        }
    });

    action
}

/// Square-cell thumbnail grid (`MacLibraryGrid.swift`) used in both full Library view and the
/// right-hand collapsible `FloatingBrowser`.
#[allow(clippy::too_many_arguments)]
pub fn show_square_cell_library_grid(
    ui: &mut Ui,
    palette: &StudioPalette,
    catalog: &StockCatalog,
    records: &[ImageRecord],
    thumbnails: &HashMap<String, TextureHandle>,
    visible_indices: &[usize],
    primary_idx: &mut usize,
    multi_selected: &mut BTreeSet<usize>,
    cell_size: &mut f32,
    search_query: &mut String,
    compact_header: bool,
    paged: bool,
) -> Option<LibraryAction> {
    let mut action = None;

    // Publish live `records` snapshot into `egui::Context` so `Filters` (`MacFacets`) stays 100% synced
    let snap_key = egui::Id::NULL.with("spk_lib_records_snapshot");
    let need_refresh = ui.ctx().data_mut(|d| {
        d.get_temp::<Arc<Vec<ImageRecord>>>(snap_key)
            .map(|old| old.as_slice() != records)
            .unwrap_or(true)
    });
    if need_refresh {
        ui.ctx()
            .data_mut(|d| d.insert_temp(snap_key, Arc::new(records.to_vec())));
    }

    // Count sibling variants sharing the same original file path (`1/2`, `2/2` virtual variant badge!)
    let mut path_variant_totals: HashMap<&str, u32> = HashMap::new();
    for r in records {
        *path_variant_totals.entry(r.path.as_str()).or_insert(0) += 1;
    }

    let vis_sel_count = visible_indices
        .iter()
        .filter(|&&idx| multi_selected.contains(&idx))
        .count();

    let count_str = if paged {
        let selected=tr_shared_quad("selected","selected","\u{5df2}\u{9009}","\u{5df2}\u{9078}","\u{9078}\u{629e}\u{4e2d}");
        format!("{vis_sel_count} {selected}")
    } else if let Some(i18n) = crate::views::shared_i18n() {
        let imgs = i18n.tr_fmt("%@ images", &[&visible_indices.len().to_string()]);
        let sels = i18n.tr_fmt("%@ selected", &[&vis_sel_count.to_string()]);
        format!("{imgs} · {sels}")
    } else {
        format!("{} images · {vis_sel_count} selected", visible_indices.len())
    };

    // Slim Studio Browser Header (count, custom zoom scrubber, localized search)
    let search_hint = tr_shared_quad("Search", "Search…", "搜索…", "搜尋…", "検索…");
    if compact_header {
        ui.horizontal(|ui| {
            let max_c = (ui.available_width() - 88.0).max(60.0);
            let c_font = ui_font(12.0, Weight::Semibold);
            let c_elided = elide_text(ui.painter(), &count_str, c_font.clone(), max_c);
            ui.label(
                egui::RichText::new(c_elided)
                    .font(c_font)
                    .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                draw_compact_cell_zoom_scrubber(ui, palette, cell_size);
            });
        });
        ui.add_space(3.0);
        let _ = studio_text_edit(
            ui,
            palette,
            search_query,
            &search_hint,
            ui.available_width(),
            false,
        );
    } else {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(count_str)
                    .font(ui_font(12.5, Weight::Semibold))
                    .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let _ = studio_text_edit(ui, palette, search_query, &search_hint, 160.0, false);
                draw_compact_cell_zoom_scrubber(ui, palette, cell_size);
            });
        });
    }
    ui.add_space(6.0);

    if visible_indices.is_empty() {
        ui.add_space(28.0);
        ui.vertical_centered(|ui| {
            let empty_msg = tr_shared_quad(
                "No image matches the filters.",
                "No image matches the filters.",
                "没有符合过滤器的图像。",
                "沒有符合過濾器的影像。",
                "フィルタに一致する画像がありません。",
            );
            ui.label(
                egui::RichText::new(empty_msg)
                    .size(12.5)
                    .color(to_color32(palette.dim)),
            );
        });
        return None;
    }

    let avail_w = ui.available_width().max(120.0);
    let side = (*cell_size).clamp(72.0, 220.0);
    let gutter = 8.0;
    let cols = ((avail_w + gutter) / (side + gutter)).floor().max(1.0) as usize;
    let actual_side =
        ((avail_w - gutter * ((cols - 1) as f32)) / (cols as f32)).clamp(68.0, 240.0);
    let footer_h = 34.0;

    egui::ScrollArea::vertical()
        .id_salt(("lib_grid_scroll", compact_header, paged.then(||records.first().map(|r|r.id.as_str()))))
        .show_rows(ui, actual_side + footer_h, visible_indices.len().div_ceil(cols), |ui, rows| {
            // Counterpart of MacLibraryGrid's LazyVStack: don't shape or paint off-screen tiles.
            for row_slice in visible_indices.chunks(cols).skip(rows.start).take(rows.len()) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::splat(gutter);
                    for &rec_idx in row_slice {
                        let Some(rec) = records.get(rec_idx) else {
                            continue;
                        };
                        let is_primary = *primary_idx == rec_idx;
                        let is_sel = multi_selected.contains(&rec_idx);
                        let is_focused_among_several = is_sel && is_primary && multi_selected.len() > 1;

                        let (tile_rect, resp) = ui.allocate_exact_size(
                            Vec2::new(actual_side, actual_side + footer_h),
                            Sense::click(),
                        );
                        let sq_rect = Rect::from_min_size(tile_rect.min, Vec2::splat(actual_side));

                        if is_sel {
                            ui.painter().rect_filled(
                                tile_rect,
                                CornerRadius::same(6),
                                to_color32(palette.card),
                            );
                            ui.painter().rect_stroke(
                                tile_rect,
                                CornerRadius::same(6),
                                Stroke::new(
                                    if is_focused_among_several { 2.0 } else { 1.5 },
                                    to_color32(palette.selection_frame),
                                ),
                                egui::StrokeKind::Inside,
                            );
                        }

                        // Fitted thumbnail inside 6px inset using REAL texture aspect ratio when loaded!
                        let pic_in = sq_rect.shrink(6.0);
                        let th_opt = thumbnails.get(&rec.id);
                        let aspect = if let Some(th) = th_opt {
                            let sz = th.resolution_vec2();
                            (sz.x / sz.y.max(1.0)).clamp(0.25, 4.0)
                        } else if rec.file_name.starts_with('R') {
                            2.0 / 3.0
                        } else {
                            3.0 / 2.0
                        };
                        let (pw, ph) = if aspect >= 1.0 {
                            (pic_in.width(), pic_in.width() / aspect)
                        } else {
                            (pic_in.height() * aspect, pic_in.height())
                        };
                        let photo_rect =
                            Rect::from_center_size(pic_in.center(), Vec2::new(pw, ph));

                        let stock_entry = catalog.get(&rec.film_stock);
                        let stock_c = stock_entry
                            .and_then(|s| s.swatch.as_deref())
                            .map(|h| parse_hex_color(h, Color32::from_rgb(120, 110, 95)))
                            .unwrap_or(Color32::from_rgb(120, 110, 95));

                        if let Some(th) = th_opt {
                            ui.painter().image(
                                th.id(),
                                photo_rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                            ui.painter().rect_stroke(
                                photo_rect,
                                CornerRadius::same(2),
                                Stroke::new(1.0, Color32::from_white_alpha(28)),
                                egui::StrokeKind::Inside,
                            );
                        } else {
                            // Smooth darkroom film-carrier placeholder while async thumbnail develops
                            ui.painter().rect_filled(
                                photo_rect,
                                CornerRadius::same(3),
                                stock_c.gamma_multiply(0.32),
                            );
                            ui.painter().rect_stroke(
                                photo_rect,
                                CornerRadius::same(3),
                                Stroke::new(1.0, stock_c.gamma_multiply(0.65)),
                                egui::StrokeKind::Inside,
                            );
                            let dev_lbl = tr_shared_quad(
                                "Developing…",
                                "Developing…",
                                "冲洗中…",
                                "沖洗中…",
                                "現像中…",
                            );
                            ui.painter().text(
                                photo_rect.center(),
                                Align2::CENTER_CENTER,
                                dev_lbl,
                                FontId::new(9.5, FontFamily::Proportional),
                                to_color32(palette.secondary_text),
                            );
                        }

                        // Virtual Variant badge (`1/2`, `2/2` when sibling variants exist, or `#2`)
                        let sibling_total = path_variant_totals
                            .get(rec.path.as_str())
                            .copied()
                            .unwrap_or(1);
                        if sibling_total > 1 || rec.variant_index > 1 {
                            let badge_txt = if sibling_total > 1 && !paged {
                                format!("{}/{sibling_total}", rec.variant_index)
                            } else {
                                format!("#{}", rec.variant_index)
                            };
                            let vb_w = (badge_txt.len() as f32 * 6.2 + 10.0).max(22.0);
                            let vb = Rect::from_min_size(
                                Pos2::new(photo_rect.right() - vb_w - 4.0, photo_rect.top() + 4.0),
                                Vec2::new(vb_w, 15.0),
                            );
                            ui.painter().rect_filled(
                                vb,
                                CornerRadius::same(4),
                                Color32::from_black_alpha(195),
                            );
                            ui.painter().text(
                                vb.center(),
                                Align2::CENTER_CENTER,
                                badge_txt,
                                ui_font(9.5, Weight::Semibold),
                                Color32::WHITE,
                            );
                        }

                        // Offline badge if original file is disconnected
                        if rec.offline {
                            let ob = Rect::from_min_size(
                                Pos2::new(photo_rect.left() + 4.0, photo_rect.top() + 4.0),
                                Vec2::new(18.0, 15.0),
                            );
                            ui.painter().rect_filled(
                                ob,
                                CornerRadius::same(4),
                                to_color32(palette.danger),
                            );
                            ui.painter().text(
                                ob.center(),
                                Align2::CENTER_CENTER,
                                "!",
                                ui_font(10.0, Weight::Bold),
                                Color32::WHITE,
                            );
                        }

                        // Footer Row 1: Developed dot + ALWAYS-VISIBLE elided Filename + Colour Label dot
                        let row1_y = sq_rect.bottom() + 9.0;
                        ui.painter().circle_filled(
                            Pos2::new(tile_rect.left() + 10.0, row1_y),
                            2.8,
                            Color32::from_rgb(0x66, 0xC4, 0x78),
                        );

                        let has_cl = colour_label_rgb(rec.color_label);
                        let fn_max_w =
                            (actual_side - 22.0 - if has_cl.is_some() { 14.0 } else { 4.0 })
                                .max(24.0);
                        let fn_font = FontId::new(10.5, FontFamily::Proportional);
                        let clipped_fn =
                            elide_text(ui.painter(), &rec.file_name, fn_font.clone(), fn_max_w);
                        ui.painter().text(
                            Pos2::new(tile_rect.left() + 18.0, row1_y),
                            Align2::LEFT_CENTER,
                            clipped_fn,
                            fn_font,
                            if is_sel {
                                to_color32(palette.text)
                            } else {
                                to_color32(palette.secondary_text)
                            },
                        );
                        if let Some(cl_c) = has_cl {
                            ui.painter().circle_filled(
                                Pos2::new(tile_rect.right() - 10.0, row1_y),
                                4.0,
                                cl_c,
                            );
                        }

                        // Footer Row 2: 1–5★ Rating Stars + Film Stock Short Badge
                        let row2_y = sq_rect.bottom() + 23.0;
                        let stars_txt = if rec.rating > 0 {
                            "★".repeat(rec.rating.min(5) as usize)
                        } else if resp.hovered() {
                            "☆☆☆☆☆".to_owned()
                        } else {
                            "·".to_owned()
                        };
                        let star_font = FontId::new(8.5, FontFamily::Proportional);
                        ui.painter().text(
                            Pos2::new(tile_rect.left() + 6.5, row2_y),
                            Align2::LEFT_CENTER,
                            &stars_txt,
                            star_font.clone(),
                            if rec.rating > 0 {
                                to_color32(palette.accent)
                            } else {
                                to_color32(palette.dim)
                            },
                        );

                        if actual_side >= 104.0 {
                            let stars_w = ui
                                .painter()
                                .layout_no_wrap(stars_txt.clone(), star_font, Color32::WHITE)
                                .size()
                                .x;
                            let stock_short = stock_entry
                                .map(|s| s.short_name.as_str())
                                .unwrap_or(&rec.film_stock);
                            let st_font = FontId::new(8.8, FontFamily::Proportional);
                            let clipped_st = elide_text(
                                ui.painter(),
                                stock_short,
                                st_font.clone(),
                                (actual_side - stars_w - 15.0).max(24.0),
                            );
                            ui.painter().text(
                                Pos2::new(tile_rect.right() - 6.5, row2_y),
                                Align2::RIGHT_CENTER,
                                clipped_st,
                                st_font,
                                to_color32(palette.dim),
                            );
                        }

                        // Click / Double-Click / Visual-Order Shift & Ctrl Multi-Select
                        if resp.double_clicked() {
                            *primary_idx = rec_idx;
                            multi_selected.clear();
                            multi_selected.insert(rec_idx);
                            action = Some(LibraryAction::OpenInDevelop(rec_idx));
                        } else if resp.clicked() {
                            let mods = ui.input(|i| i.modifiers);
                            if mods.ctrl || mods.command {
                                if multi_selected.contains(&rec_idx) {
                                    multi_selected.remove(&rec_idx);
                                    if *primary_idx == rec_idx {
                                        if let Some(&first) = multi_selected.iter().next() {
                                            *primary_idx = first;
                                        }
                                    }
                                } else {
                                    multi_selected.insert(rec_idx);
                                    *primary_idx = rec_idx;
                                }
                            } else if mods.shift {
                                let p_pos = visible_indices
                                    .iter()
                                    .position(|&x| x == *primary_idx);
                                let c_pos =
                                    visible_indices.iter().position(|&x| x == rec_idx);
                                if let (Some(a), Some(b)) = (p_pos, c_pos) {
                                    for &vis_i in &visible_indices[a.min(b)..=a.max(b)] {
                                        multi_selected.insert(vis_i);
                                    }
                                } else {
                                    multi_selected.insert(rec_idx);
                                }
                                *primary_idx = rec_idx;
                            } else {
                                multi_selected.clear();
                                multi_selected.insert(rec_idx);
                                *primary_idx = rec_idx;
                            }
                        }

                        resp.context_menu(|ui| {
                            let t_open = tr_shared_quad(
                                "Open in Develop",
                                "Open in Develop",
                                "在冲洗中打开",
                                "在沖洗中打開",
                                "現像で開く",
                            );
                            let t_new_v = tr_shared_quad(
                                "New Variant",
                                "New Variant",
                                "新建变体",
                                "新增變體",
                                "新規バリアント",
                            );
                            let t_clone_v = tr_shared_quad(
                                "Clone Variant",
                                "Clone Variant",
                                "克隆变体",
                                "複製變體",
                                "バリアントを複製",
                            );
                            let t_lt = tr_shared_quad(
                                "Put on Light Table",
                                "Put on Light Table",
                                "放到观片台上",
                                "放到觀片台上",
                                "ライトテーブルに置く",
                            );
                            if studio_menu_item(ui, palette, &t_open, false, true).clicked() {
                                action = Some(LibraryAction::OpenInDevelop(rec_idx));
                                ui.close();
                            }
                            if studio_menu_item(
                                ui,
                                palette,
                                &format!("{t_new_v} (F2)"),
                                false,
                                true,
                            )
                            .clicked()
                            {
                                action = Some(LibraryAction::NewVariant(rec_idx));
                                ui.close();
                            }
                            if studio_menu_item(
                                ui,
                                palette,
                                &format!("{t_clone_v} (F3)"),
                                false,
                                true,
                            )
                            .clicked()
                            {
                                action = Some(LibraryAction::CloneVariant(rec_idx));
                                ui.close();
                            }
                            if studio_menu_item(ui, palette, &format!("{t_lt} (P)"), false, true)
                                .clicked()
                            {
                                action = Some(LibraryAction::PutOnLightTable);
                                ui.close();
                            }
                        });
                    }
                });
            }
        });

    action
}

fn draw_compact_cell_zoom_scrubber(ui: &mut Ui, palette: &StudioPalette, cell_size: &mut f32) {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(82.0, 20.0), Sense::click_and_drag());
    let bar_l = rect.left() + 8.0;
    let bar_r = rect.right() - 8.0;
    let bar_y = rect.center().y;
    ui.painter().rect_filled(
        Rect::from_min_max(Pos2::new(bar_l, bar_y - 1.5), Pos2::new(bar_r, bar_y + 1.5)),
        CornerRadius::same(1),
        to_color32(palette.rule),
    );
    if resp.clicked() || resp.dragged() {
        if let Some(pos) = resp.interact_pointer_pos() {
            let t = ((pos.x - bar_l) / (bar_r - bar_l)).clamp(0.0, 1.0);
            *cell_size = 72.0 + t * (220.0 - 72.0);
        }
    }
    let t = ((*cell_size - 72.0) / (220.0 - 72.0)).clamp(0.0, 1.0);
    let tx = bar_l + t * (bar_r - bar_l);
    ui.painter().circle_filled(
        Pos2::new(tx, bar_y),
        5.5,
        to_color32(palette.selection),
    );
}

/// Full-window Legacy Library -> `.spkcatalog` Migration Cover (`MacLibraryMovePage.swift`).
pub fn show_library_migration_cover(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut LibraryMigrationState,
) -> bool {
    sync_shared_i18n(i18n);
    let mut close_cover = false;

    ui.vertical_centered(|ui| {
        ui.add_space(32.0);
        ui.heading(
            egui::RichText::new(tr_clean(i18n, "The SpektraLab Library Becomes a Catalog"))
                .size(19.0)
                .color(to_color32(palette.text)),
        );
        ui.add_space(16.0);

        egui::Frame::new()
            .fill(to_color32(palette.plot))
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0, to_color32(palette.rule)))
            .inner_margin(Margin::same(24))
            .show(ui, |ui| {
                ui.set_max_width(640.0);
                ui.label(
                    egui::RichText::new(tr_clean(i18n,
                        "From now on your library is a SpektraLab catalog, a .spkcatalog you place where you like, as a Capture One catalog is. You can have several, and the one you used last opens.",
                    ))
                    .size(13.0)
                    .color(to_color32(palette.secondary_text)),
                );
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(tr_clean(i18n,
                        "No picture is moved, copied or deleted: the catalog reads each one where it is. Your edits and developed pictures stay as they are.",
                    ))
                    .size(12.0)
                    .color(to_color32(palette.dim)),
                );

                ui.add_space(16.0);
                egui::Frame::new()
                    .fill(to_color32(palette.panel))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(14))
                    .show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(tr_clean(i18n, "What goes into it").to_uppercase())
                                .size(10.5)
                                .color(to_color32(palette.dim)),
                        );
                        ui.add_space(6.0);
                        let batches_str = i18n.tr_fmt(
                            "%@ Recent Imports, each with its own time",
                            &[&state.import_batches.to_string()],
                        );
                        let favs_str =
                            i18n.tr_fmt("%@ frames", &[&state.favourites_count.to_string()]);
                        let linked_str = i18n.tr_fmt(
                            "%@ kept in step by the catalog",
                            &[&state.linked_folders.to_string()],
                        );
                        for (k, v) in [
                            (tr_clean(i18n, "Pictures"), format!("{}", state.picture_count)),
                            (tr_clean(i18n, "Recent Imports"), batches_str),
                            (tr_clean(i18n, "Favourites"), favs_str),
                            (tr_clean(i18n, "Linked folders"), linked_str),
                        ] {
                            ui.horizontal(|ui| {
                                ui.add_sized(
                                    [136.0, 20.0],
                                    egui::Label::new(
                                        egui::RichText::new(k).color(to_color32(palette.dim)),
                                    ),
                                );
                                ui.label(
                                    egui::RichText::new(v)
                                        .font(ui_font(12.0, Weight::Semibold))
                                        .color(to_color32(palette.text)),
                                );
                            });
                        }
                    });

                ui.add_space(16.0);
                ui.label(
                    egui::RichText::new(tr_clean(i18n, "Where it is kept").to_uppercase())
                        .size(10.5)
                        .color(to_color32(palette.dim)),
                );
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    let _ = studio_text_edit(
                        ui,
                        palette,
                        &mut state.destination_path,
                        "",
                        (ui.available_width() - 96.0).max(260.0),
                        true,
                    );
                    if studio_pill(
                        ui,
                        palette,
                        "mig_change_dest",
                        &tr_clean(i18n, "Change…"),
                        false,
                        false,
                        true,
                    )
                    .clicked()
                    {
                        if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                            state.destination_path = folder
                                .join("SpektraLab-WinRust Library.spkcatalog")
                                .display()
                                .to_string();
                        }
                    }
                });

                ui.add_space(20.0);
                ui.horizontal(|ui| {
                    if state.completed {
                        let done_msg = i18n.tr_fmt(
                            "%@ pictures are in the catalog.",
                            &[&state.picture_count.to_string()],
                        );
                        ui.colored_label(
                            Color32::from_rgb(0x66, 0xC4, 0x78),
                            format!("✓ {done_msg}"),
                        );
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if state.completed {
                            let show_lbl =
                                format!("{} (Enter)", tr_clean(i18n, "Show the Catalog"));
                            if studio_pill(
                                ui,
                                palette,
                                "mig_show_cat",
                                &show_lbl,
                                false,
                                true,
                                true,
                            )
                            .clicked()
                            {
                                close_cover = true;
                            }
                        } else {
                            let go_lbl =
                                format!("{} (Enter)", tr_clean(i18n, "Move into the Catalog"));
                            if studio_pill(
                                ui,
                                palette,
                                "mig_move_go",
                                &go_lbl,
                                false,
                                true,
                                true,
                            )
                            .clicked()
                            {
                                state.completed = true;
                            }
                            let skip_lbl = format!("{} (Esc)", tr_clean(i18n, "Not Now"));
                            if studio_pill(
                                ui,
                                palette,
                                "mig_not_now",
                                &skip_lbl,
                                false,
                                false,
                                true,
                            )
                            .clicked()
                            {
                                close_cover = true;
                            }
                        }
                    });
                });
            });
    });

    close_cover
}
