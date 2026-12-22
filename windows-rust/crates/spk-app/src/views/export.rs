//! Full-Window `ExportScreen` (`Ctrl+Shift+D` — `MacExportPage.swift`, `ExportRecipe.swift`,
//! `SizePage.swift`, `ExportNaming.swift`, `MacPrintLayout.swift`):
//! - **`File` Mode** vs **`Print Layout` Mode** switch
//! - **File Mode**:
//!   - Multi-recipe batch tick list (**5 built-in fixed-UUID recipes** + `+ New` / inline `Rename`
//!     / `Delete` for custom recipes)
//!   - `JPEG` (8-bit, `Quality 1..100` def `95`, ISO 21496-1 / Adobe `hdrgm` / Apple HDR Gain Map
//!     when `Enable HDR` is on), `HEIF` (8-bit), `PNG` (8-bit lossless), `TIFF 16-bit` (`.tif`)
//!   - All 4 Colour Spaces (`sRGB`, `Adobe RGB`, `Display P3`, `ProPhoto` with localized non-blocking
//!     `may_band()` warning *"In 8 bits ProPhoto can band in smooth tones"*)
//!   - `SizePage` **all 6 modes** (`Full`, `Megapixels 0.5..100 MP`, `Long edge`, `Short edge`,
//!     `Print size` with `Width × Height` in `mm/cm/in` + `Resolution 72..1200 PPI`, `Preview`) +
//!     Output Sharpening (`None`, `Screen`, `Matte Paper`, `Glossy Paper`)
//!   - **4 toggleable & reorderable `ExportNaming` tokens** (`Original Name`, `Film`, `Paper`, `Date`
//!     + `_`/`-`/`Space` + live filename preview)
//! - **`Print Layout` Mode**:
//!   - 3 built-in `PrintRecipe` presets (`A4`, `Letter`, `8 × 10 in` + `+ New` / `Rename` / `Delete`)
//!     + **all 13 `PrintPaper` sizes** (`A5..Custom`)
//!   - `Orientation` (`Auto`, `Portrait`, `Landscape`), `Margins` (`T/L/B/R` live-converted across
//!     `mm / cm / in` + `Link Equal` toggle), **`Photo border`** (`0..50 mm` converted in `mm/cm/in`),
//!     `Placement` (`Fit`/`Fill`), **`3×3` `studio_anchor_grid_3x3` Position pad**, `Resolution 72..1200 PPI`,
//!     `Guides` toggle, live `PrintSheetPlan` preview, and localized `PrintRefusal` warning banner!

use std::collections::BTreeSet;
use std::path::PathBuf;

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Pos2, Rect, Sense, Stroke,
    TextureId, Ui, Vec2,
};
use uuid::Uuid;

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    ExportColour, ExportDestination, ExportFormat, ExportRecipe, ExportSize, FrameEdit,
    NamingChip, NamingSeparator, PrintLayout, PrintOrientation, PrintPaper, PrintPlacement,
    PrintPosition, PrintRecipe, PrintRefusal, PrintSheetPlan, PrintSizeMeasure, PrintUnit,
};
use spk_contracts::theme::StudioPalette;
use spk_io::{plan_export_size, BANDING_WARNING_PROPHOTO_8BIT};

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, studio_anchor_grid_3x3, studio_check_row, studio_drag_value,
    studio_inspector_card_frame, studio_mini_button, studio_pill, studio_text_edit,
    sync_shared_i18n, tr_clean, tr_quad,
};
use crate::widgets::controls::{
    choice_chips, segmented_pills, studio_slider, studio_toggle, SliderSpec,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportModeTab {
    #[default]
    File,
    PrintLayout,
}

#[derive(Clone, Debug)]
pub struct ExportUiState {
    pub mode: ExportModeTab,
    pub recipes: Vec<ExportRecipe>,
    pub active_recipe_idx: usize,
    pub checked_recipe_ids: BTreeSet<Uuid>,
    pub renaming_recipe: Option<(usize, String)>,
    pub print_recipes: Vec<PrintRecipe>,
    pub active_print_recipe_idx: usize,
    pub renaming_print_recipe: Option<(usize, String)>,
    pub print_layout: PrintLayout,
    pub show_print_guides: bool,
    pub destination_folder: PathBuf,
    pub long_edge_px: u32,
    pub short_edge_px: u32,
    pub megapixels_target: f64,
    pub print_measure: PrintSizeMeasure,
    pub last_outcome_note: Option<String>,
}

impl Default for ExportUiState {
    fn default() -> Self {
        let built_in = ExportRecipe::built_in().to_vec();
        let mut checked = BTreeSet::new();
        checked.insert(built_in[1].id);
        let print_built = PrintRecipe::built_in().to_vec();
        let default_layout = print_built[0].layout.clone();
        Self {
            mode: ExportModeTab::File,
            recipes: built_in,
            active_recipe_idx: 1, // `JPEG · Display P3` studio default
            checked_recipe_ids: checked,
            renaming_recipe: None,
            print_recipes: print_built,
            active_print_recipe_idx: 0,
            renaming_print_recipe: None,
            print_layout: default_layout,
            show_print_guides: true,
            destination_folder: std::env::temp_dir().join("SpektraLab-WinRust_Export"),
            long_edge_px: 2048,
            short_edge_px: 1080,
            megapixels_target: 12.0,
            print_measure: PrintSizeMeasure::default(),
            last_outcome_note: None,
        }
    }
}

/// A process-wide in-memory WIC probe. Do not initialize COM or try an encoder
/// on egui's paint thread; shell preflight also fails closed while checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsoHeifEncoderState { Checking, Available, Unavailable }

fn iso_heif_encoder_state() -> IsoHeifEncoderState {
    use std::sync::{Once, atomic::{AtomicU8, Ordering}};
    static START: Once = Once::new();
    static STATE: AtomicU8 = AtomicU8::new(0);
    START.call_once(|| {
        let spawn = std::thread::Builder::new().name("iso-heif-probe".into()).spawn(|| {
            let value = match spk_io::export::probe_iso_heif_gain_map_encoder() {
                Ok(()) => 1,
                Err(err) => { log::info!("ISO HEIF gain-map probe unavailable: {err}"); 2 }
            };
            STATE.store(value, Ordering::Release);
        });
        if spawn.is_err() { STATE.store(2, Ordering::Release); }
    });
    match STATE.load(Ordering::Acquire) {
        1 => IsoHeifEncoderState::Available,
        2 => IsoHeifEncoderState::Unavailable,
        _ => IsoHeifEncoderState::Checking,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HdrHeifRefusal { ChooseIso, NeedHdr, NeedFilm, Checking, NoEncoder, WrongFormat }

impl HdrHeifRefusal {
    fn message(self, i18n: &I18nStore) -> String {
        match self {
            Self::ChooseIso => tr_quad(i18n, "Choose ISO-only HEIF", "For HDR, choose ISO gain map (not Apple Camera), use JPEG, or turn HDR off for standard HEIF.",
                "要导出 HDR，请选择 ISO 增益图（非 Apple Camera）或 JPEG；标准 HEIF 请关闭 HDR。",
                "如需 HDR，請選擇 ISO 增益圖（非 Apple Camera）或 JPEG；標準 HEIF 請關閉 HDR。",
                "HDR は ISO ゲインマップ（Apple Camera とは異なります）または JPEG を選択。標準 HEIF は HDR をオフにします。"),
            Self::NeedHdr => tr_quad(i18n, "ISO HEIF needs HDR", "Enable HDR in Develop for ISO HEIF, or select Standard HEIF for SDR.",
                "请在显影中启用 HDR；要导出 SDR，请选择标准 HEIF。", "請在顯影中開啟 HDR；如要輸出 SDR，請選擇標準 HEIF。", "ISO HEIF は現像で HDR をオンにしてください。SDR は標準 HEIF を選択。"),
            Self::NeedFilm => tr_quad(i18n, "ISO HEIF needs film", "ISO HDR HEIF needs a film HDR rendition. Enable film, or turn HDR off and choose Standard HEIF.",
                "ISO HDR HEIF 需要胶片 HDR 渲染。请启用胶片，或关闭 HDR 并选择标准 HEIF。", "ISO HDR HEIF 需要底片 HDR 算繪。請啟用底片，或關閉 HDR 並選擇標準 HEIF。", "ISO HDR HEIF にはフィルム HDR が必要です。フィルムを有効にするか、HDR をオフにして標準 HEIF を選択。"),
            Self::Checking => tr_quad(i18n, "HEIF gain-map probe", "Checking the Windows HEIF gain-map encoder…",
                "正在检查 Windows HEIF 增益图编码器…", "正在檢查 Windows HEIF 增益圖編碼器…", "Windows HEIF ゲインマップエンコーダーを確認中…"),
            Self::NoEncoder => tr_quad(i18n, "HEIF gain-map encoder unavailable", "No compatible Windows HEIF gain-map encoder. Use JPEG for HDR, or Standard HEIF with HDR off.",
                "Windows 没有兼容的 HEIF 增益图编码器。HDR 请改用 JPEG，或关闭 HDR 导出标准 HEIF。",
                "Windows 沒有相容的 HEIF 增益圖編碼器。HDR 請改用 JPEG，或關閉 HDR 輸出標準 HEIF。",
                "互換 HEIF エンコーダーがありません。HDR は JPEG、SDR は HDR をオフにして標準 HEIF を選択。"),
            Self::WrongFormat => tr_quad(i18n, "ISO-only HEIF format mismatch", "This recipe requests an ISO HEIF gain map. Select HEIF or reselect another output format.",
                "配方指定了 ISO HEIF 增益图。请选择 HEIF，或重新选择其他输出格式。", "配方指定了 ISO HEIF 增益圖。請選擇 HEIF，或重新選擇其他輸出格式。", "このレシピは ISO HEIF を指定しています。HEIF または別の出力形式を選び直してください。"),
        }
    }
}

fn recipe_hdr_heif_refusal(r: &ExportRecipe, edit: &FrameEdit, probe: impl FnOnce() -> IsoHeifEncoderState) -> Option<HdrHeifRefusal> {
    if r.format != ExportFormat::HEIF { return r.iso_hdr_heif.then_some(HdrHeifRefusal::WrongFormat); }
    if !r.iso_hdr_heif { return edit.hdr.enable_hdr.then_some(HdrHeifRefusal::ChooseIso); }
    if !edit.hdr.enable_hdr { return Some(HdrHeifRefusal::NeedHdr); }
    if !edit.applies_film() { return Some(HdrHeifRefusal::NeedFilm); }
    match probe() {
        IsoHeifEncoderState::Available => None,
        IsoHeifEncoderState::Checking => Some(HdrHeifRefusal::Checking),
        IsoHeifEncoderState::Unavailable => Some(HdrHeifRefusal::NoEncoder),
    }
}

impl ExportUiState {
    fn first_heif_refusal(&self, edit: &FrameEdit, probe: impl Fn() -> IsoHeifEncoderState) -> Option<HdrHeifRefusal> {
        if self.mode != ExportModeTab::File { return None; }
        let mut checked = false;
        for r in &self.recipes {
            if self.checked_recipe_ids.contains(&r.id) {
                checked = true;
                if let Some(reason) = recipe_hdr_heif_refusal(r, edit, &probe) { return Some(reason); }
            }
        }
        if checked { None } else { self.recipes.get(self.active_recipe_idx).and_then(|r| recipe_hdr_heif_refusal(r, edit, probe)) }
    }

    pub fn hdr_heif_refusal_for(&self, edit: &FrameEdit, encoder: IsoHeifEncoderState) -> Option<HdrHeifRefusal> {
        self.first_heif_refusal(edit, || encoder)
    }

    pub fn has_unsupported_hdr_heif(&self, edit: &FrameEdit) -> bool {
        self.first_heif_refusal(edit, iso_heif_encoder_state).is_some()
    }

    pub(crate) fn hdr_heif_refusal_note(&self, edit: &FrameEdit, i18n: &I18nStore) -> Option<String> {
        self.first_heif_refusal(edit, iso_heif_encoder_state).map(|r| r.message(i18n))
    }

    /// Returns all checked file export recipes in display order, falling back to the active recipe.
    pub fn effective_file_recipes(&self) -> Vec<ExportRecipe> {
        let picked: Vec<ExportRecipe> = self
            .recipes
            .iter()
            .filter(|r| self.checked_recipe_ids.contains(&r.id))
            .cloned()
            .collect();
        if picked.is_empty() {
            self.recipes
                .get(self.active_recipe_idx)
                .cloned()
                .into_iter()
                .collect()
        } else {
            picked
        }
    }
}

pub enum ExportScreenEvent {
    None,
    Close,
    RunExport,
}

/// Computes post-crop pixel dimensions `(crop_w_px, crop_h_px)` after applying both `edit.crop`
/// (pre-film) and `edit.print_crop` (finished picture) including `90°` quarter turns.
pub fn compute_cropped_source_dimensions(
    edit: &FrameEdit,
    native_w: u32,
    native_h: u32,
) -> (u32, u32) {
    if native_w == 0 || native_h == 0 { return (0, 0); }
    let mut w = (native_w as f64) * (edit.crop.crop_w.clamp(0.05, 1.0) as f64);
    let mut h = (native_h.max(1) as f64) * (edit.crop.crop_h.clamp(0.05, 1.0) as f64);
    if edit.crop.quarter_turns % 2 == 1 {
        std::mem::swap(&mut w, &mut h);
    }
    w *= edit.print_crop.crop_w.clamp(0.05, 1.0) as f64;
    h *= edit.print_crop.crop_h.clamp(0.05, 1.0) as f64;
    if edit.print_crop.quarter_turns % 2 == 1 {
        std::mem::swap(&mut w, &mut h);
    }
    (w.round().max(1.0) as u32, h.round().max(1.0) as u32)
}

/// Computes authoritative `(out_width_px, out_height_px, effective_ppi)` for `recipe` and `edit`.
pub fn compute_export_output_dimensions(
    recipe: &ExportRecipe,
    edit: &FrameEdit,
    native_w: u32,
    native_h: u32,
) -> (u32, u32, Option<u32>) {
    let (cw, ch) = compute_cropped_source_dimensions(edit, native_w, native_h);
    if cw == 0 || ch == 0 {return (0, 0, recipe.resolution_in_effect());}
    match plan_export_size(recipe, cw, ch, None, None) {
        Ok(plan) => (plan.width, plan.height, plan.tagged_ppi),
        Err(_) => (cw, ch, recipe.resolution_in_effect()),
    }
}

fn is_builtin_recipe_id(id: Uuid) -> bool {
    ExportRecipe::built_in().iter().any(|r| r.id == id)
}

fn is_builtin_print_recipe_id(id: Uuid) -> bool {
    PrintRecipe::built_in().iter().any(|r| r.id == id)
}

fn unit_suffix_and_decimals(unit: PrintUnit) -> (&'static str, usize) {
    match unit {
        PrintUnit::Mm => (" mm", 1),
        PrintUnit::Cm => (" cm", 2),
        PrintUnit::Inch => (" in", 2),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn show_export_screen(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ExportUiState,
    edit: &FrameEdit,
    file_stem: &str,
    native_w: u32,
    native_h: u32,
    preview_tex: Option<(TextureId, Vec2)>,
) -> ExportScreenEvent {
    sync_shared_i18n(i18n);
    let mut ev = ExportScreenEvent::None;

    if state.active_recipe_idx >= state.recipes.len() {
        state.active_recipe_idx = 0;
    }
    if state.checked_recipe_ids.is_empty() {
        if let Some(first) = state.recipes.get(state.active_recipe_idx) {
            state.checked_recipe_ids.insert(first.id);
        }
    }

    // 1. Top Studio Bar (`← Studio`, `File Export | Print Layout`, primary `#E1A95F` Export CTA)
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .stroke(Stroke::new(1.0, to_color32(palette.rule)))
        .inner_margin(Margin::symmetric(12, 6))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let back_lbl = format!(
                    "← {} (Esc)",
                    tr_quad(i18n, "Studio", "Studio", "返回工作台", "返回工作台", "スタジオ")
                );
                if studio_pill(ui, palette, "exp_back_btn", &back_lbl, false, false, true).clicked()
                {
                    ev = ExportScreenEvent::Close;
                }
                ui.add_space(4.0);

                let file_tab_lbl = tr_quad(
                    i18n,
                    "File Export",
                    "File Export",
                    "文件导出",
                    "檔案匯出",
                    "ファイル書き出し",
                );
                let print_tab_lbl = tr_quad(
                    i18n,
                    "Print Layout",
                    "Print Layout",
                    "暗房印相排版",
                    "暗房印相排版",
                    "プリントレイアウト",
                );
                segmented_pills(
                    ui,
                    palette,
                    "exp_top_mode",
                    &mut state.mode,
                    &[
                        (ExportModeTab::File, &file_tab_lbl),
                        (ExportModeTab::PrintLayout, &print_tab_lbl),
                    ],
                    Some(244.0),
                    26.0,
                );

                let refusal_reason = state.first_heif_refusal(edit, iso_heif_encoder_state);
                if refusal_reason == Some(HdrHeifRefusal::Checking) {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(120));
                }
                let refusal = refusal_reason.map(|r| r.message(i18n));
                if let Some(note) = refusal.as_ref().or(state.last_outcome_note.as_ref()) {
                    let max_n = (ui.available_width() - 185.0).max(60.0);
                    let clipped = elide_text(
                        ui.painter(),
                        note,
                        FontId::new(11.5, FontFamily::Proportional),
                        max_n,
                    );
                    let colour = if refusal.is_some() { to_color32(palette.accent) } else { to_color32(palette.text) };
                    ui.colored_label(colour, clipped).on_hover_text(note);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let batch_n = state.checked_recipe_ids.len().max(1);
                    let exp_word = tr_clean(i18n, "Export");
                    let cta_lbl = if state.mode == ExportModeTab::File && batch_n > 1 {
                        format!("{exp_word} ({batch_n})")
                    } else {
                        exp_word
                    };

                    let can_export = match state.mode {
                        ExportModeTab::File => refusal.is_none(),
                        ExportModeTab::PrintLayout => {
                            let (cw, ch) = compute_cropped_source_dimensions(edit, native_w, native_h);
                            cw > 0 && ch > 0 && PrintSheetPlan::make(&state.print_layout, cw, ch, 200.0)
                                .refusal
                                .is_none()
                        }
                    };
                    if studio_pill(
                        ui,
                        palette,
                        "exp_run_cta",
                        &cta_lbl,
                        false,
                        true,
                        can_export,
                    )
                    .clicked()
                    {
                        ev = ExportScreenEvent::RunExport;
                    }
                });
            });
        });

    // 2. Left Controls Column (`408 px`) + Right Live `GamutProof` / `PrintSheetPlan` Preview
    let body_rect = ui.available_rect_before_wrap();
    let left_w = 408.0f32.min(body_rect.width() * 0.46);
    let left_rect = Rect::from_min_max(
        body_rect.min,
        Pos2::new(body_rect.left() + left_w, body_rect.bottom()),
    );
    let right_rect = Rect::from_min_max(
        Pos2::new(left_rect.right() + 1.0, body_rect.top()),
        body_rect.max,
    );

    ui.painter().line_segment(
        [
            Pos2::new(left_rect.right(), body_rect.top()),
            Pos2::new(left_rect.right(), body_rect.bottom()),
        ],
        Stroke::new(1.0, to_color32(palette.rule)),
    );

    let mut l_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect));
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .inner_margin(Margin::symmetric(12, 8))
        .show(&mut l_ui, |ui| {
            ui.set_min_size(left_rect.size() - Vec2::new(24.0, 16.0));
            egui::ScrollArea::vertical()
                .id_salt("exp_left_scroll")
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 6.0;
                    match state.mode {
                        ExportModeTab::File => {
                            show_file_export_controls(
                                ui, palette, i18n, state, edit, file_stem, native_w, native_h,
                            );
                        }
                        ExportModeTab::PrintLayout => {
                            show_print_layout_controls(ui, palette, i18n, state);
                        }
                    }
                });
        });

    let mut r_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect));
    show_export_right_preview(
        &mut r_ui,
        palette,
        i18n,
        state,
        edit,
        native_w,
        native_h,
        preview_tex,
    );

    ev
}

#[allow(clippy::too_many_arguments)]
fn show_file_export_controls(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ExportUiState,
    edit: &FrameEdit,
    file_stem: &str,
    native_w: u32,
    native_h: u32,
) {
    // 1. Multi-Recipe Batch Check List + Active Selection + Custom Recipe Rename / Delete
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Recipes",
                    "Export Recipes",
                    "导出配方列表",
                    "匯出配方清單",
                    "書き出しレシピ",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "({} {})",
                    state.checked_recipe_ids.len(),
                    tr_quad(i18n, "ticked", "checked", "已勾选", "已勾選", "選択中")
                ))
                .font(ui_font(11.0, Weight::Semibold))
                .color(to_color32(palette.dim)),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let new_lbl = format!(
                    "＋ {}",
                    tr_quad(i18n, "New Recipe", "New", "新建配方", "新增配方", "新規")
                );
                if studio_mini_button(ui, palette, &new_lbl, true).clicked() {
                    let mut cloned = state.recipes[state.active_recipe_idx].clone();
                    cloned.id = Uuid::new_v4();
                    let custom_num = state
                        .recipes
                        .iter()
                        .filter(|r| !is_builtin_recipe_id(r.id))
                        .count()
                        + 1;
                    let custom_pfx = tr_quad(
                        i18n,
                        "Studio Custom",
                        "Studio Custom",
                        "自定义配方",
                        "自訂配方",
                        "カスタムレシピ",
                    );
                    cloned.title = Some(format!("{custom_pfx} {custom_num}"));
                    state.checked_recipe_ids.insert(cloned.id);
                    state.recipes.push(cloned);
                    state.active_recipe_idx = state.recipes.len() - 1;
                }
            });
        });

        ui.add_space(4.0);
        let mut delete_idx: Option<usize> = None;
        let mut start_rename: Option<(usize, String)> = None;
        let mut commit_rename: Option<(usize, String)> = None;
        let mut cancel_rename = false;

        for idx in 0..state.recipes.len() {
            let rec_id = state.recipes[idx].id;
            let rec_name = localize_export_recipe_name(i18n, &state.recipes[idx]);
            let is_active = state.active_recipe_idx == idx;
            let is_builtin = is_builtin_recipe_id(rec_id);

            if let Some((r_idx, ref mut draft)) = state.renaming_recipe {
                if r_idx == idx {
                    ui.horizontal(|ui| {
                        let te = studio_text_edit(ui, palette, draft, "", 185.0, false);
                        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                        let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                        if (studio_mini_button(ui, palette, &tr_clean(i18n, "OK"), true).clicked() || enter)
                            && !draft.trim().is_empty()
                        {
                            let trimmed: String = draft
                                .trim()
                                .chars()
                                .take(ExportRecipe::LONGEST_TITLE)
                                .collect();
                            commit_rename = Some((idx, trimmed));
                            te.surrender_focus();
                        } else if studio_mini_button(ui, palette, &tr_clean(i18n, "Cancel"), true)
                            .clicked()
                            || esc
                        {
                            cancel_rename = true;
                            te.surrender_focus();
                        }
                    });
                    continue;
                }
            }

            let row_w = ui.available_width().max(180.0);
            let (r_rect, resp) = ui.allocate_exact_size(Vec2::new(row_w, 23.0), Sense::click());
            let chk_hit = Rect::from_min_size(r_rect.min, Vec2::new(26.0, 23.0));
            let chk_resp = ui.interact(
                chk_hit,
                ui.make_persistent_id(("exp_rec_chk", rec_id)),
                Sense::click(),
            );

            if is_active {
                ui.painter()
                    .rect_filled(r_rect, CornerRadius::same(6), to_color32(palette.card));
                ui.painter().rect_stroke(
                    r_rect,
                    CornerRadius::same(6),
                    Stroke::new(1.5, to_color32(palette.selection_frame)),
                    egui::StrokeKind::Inside,
                );
            } else if resp.hovered() {
                ui.painter().rect_filled(
                    r_rect,
                    CornerRadius::same(6),
                    to_color32(palette.card).gamma_multiply(0.55),
                );
            }

            let mut checked = state.checked_recipe_ids.contains(&rec_id);
            if chk_resp.clicked() {
                if checked && state.checked_recipe_ids.len() > 1 {
                    state.checked_recipe_ids.remove(&rec_id);
                    checked = false;
                } else if !checked {
                    state.checked_recipe_ids.insert(rec_id);
                    checked = true;
                }
            } else if resp.clicked() {
                state.active_recipe_idx = idx;
            }

            // Custom vector check box
            let box_r = Rect::from_center_size(
                Pos2::new(r_rect.left() + 13.0, r_rect.center().y),
                Vec2::splat(14.0),
            );
            if checked {
                ui.painter().rect_filled(
                    box_r,
                    CornerRadius::same(3),
                    to_color32(palette.selection),
                );
                let st = Stroke::new(1.7, to_color32(palette.on_selection));
                ui.painter().line_segment(
                    [
                        Pos2::new(box_r.left() + 3.0, box_r.center().y + 0.2),
                        Pos2::new(box_r.left() + 5.8, box_r.bottom() - 3.2),
                    ],
                    st,
                );
                ui.painter().line_segment(
                    [
                        Pos2::new(box_r.left() + 5.8, box_r.bottom() - 3.2),
                        Pos2::new(box_r.right() - 2.8, box_r.top() + 3.4),
                    ],
                    st,
                );
            } else {
                ui.painter().rect_stroke(
                    box_r,
                    CornerRadius::same(3),
                    Stroke::new(1.0, to_color32(palette.rule)),
                    egui::StrokeKind::Inside,
                );
            }

            let fmt_summary = format!(
                "{} · {}",
                state.recipes[idx].format.file_extension().to_ascii_uppercase(),
                localize_bit_depth(i18n, state.recipes[idx].format.bit_depth())
            );
            let max_nm_w = (r_rect.width() - 96.0).max(56.0);
            let nm_clipped = elide_text(
                ui.painter(),
                &rec_name,
                FontId::new(12.0, FontFamily::Proportional),
                max_nm_w,
            );
            ui.painter().text(
                Pos2::new(box_r.right() + 8.0, r_rect.center().y),
                Align2::LEFT_CENTER,
                nm_clipped,
                FontId::new(12.0, FontFamily::Proportional),
                to_color32(palette.text),
            );
            ui.painter().text(
                Pos2::new(r_rect.right() - 8.0, r_rect.center().y),
                Align2::RIGHT_CENTER,
                fmt_summary,
                ui_font(10.5, Weight::Medium),
                if is_active {
                    to_color32(palette.accent)
                } else {
                    to_color32(palette.dim)
                },
            );

            if is_active && !is_builtin {
                ui.horizontal(|ui| {
                    ui.add_space(26.0);
                    let ren_lbl = tr_clean(i18n, "Rename");
                    if studio_mini_button(ui, palette, &ren_lbl, true).clicked() {
                        start_rename = Some((idx, rec_name.clone()));
                    }
                    let del_lbl = tr_quad(i18n, "Delete", "Delete", "删除", "刪除", "削除");
                    if studio_mini_button(ui, palette, &del_lbl, true).clicked() {
                        delete_idx = Some(idx);
                    }
                });
            }
        }

        if let Some((idx, new_title)) = commit_rename {
            if let Some(r) = state.recipes.get_mut(idx) {
                r.title = Some(new_title);
            }
            state.renaming_recipe = None;
        } else if cancel_rename {
            state.renaming_recipe = None;
        } else if let Some(sr) = start_rename {
            state.renaming_recipe = Some(sr);
        }
        if let Some(d_idx) = delete_idx {
            let removed = state.recipes.remove(d_idx);
            state.checked_recipe_ids.remove(&removed.id);
            if state.active_recipe_idx >= state.recipes.len() {
                state.active_recipe_idx = state.recipes.len().saturating_sub(1);
            }
            if state.checked_recipe_ids.is_empty() {
                state
                    .checked_recipe_ids
                    .insert(state.recipes[state.active_recipe_idx].id);
            }
        }
    });

    let (cropped_w, cropped_h) = compute_cropped_source_dimensions(edit, native_w, native_h);

    // 2. Format (`JPEG`, `HEIF`, `PNG`, `TIFF 16-bit`), Quality & Colour Space Card
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let recipe = &mut state.recipes[state.active_recipe_idx];
        ui.label(
            egui::RichText::new(tr_clean(i18n, "Format"))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for fmt in ExportFormat::ALL {
                let fmt_lbl = localize_export_format_title(i18n, fmt);
                if studio_pill(
                    ui,
                    palette,
                    ("exp_fmt_pill", fmt.title()),
                    &fmt_lbl,
                    recipe.format == fmt,
                    false,
                    true,
                )
                .clicked()
                {
                    recipe.format = fmt;
                    if fmt != ExportFormat::HEIF { recipe.iso_hdr_heif = false; }
                }
            }
        });

        if recipe.format.takes_quality() {
            let mut q_f = recipe.quality as f32;
            if studio_slider(
                ui,
                palette,
                "exp_quality",
                &mut q_f,
                SliderSpec::new(&tr_clean(i18n, "Quality"), 1.0, 100.0, 95.0),
            ) {
                recipe.quality = q_f.round().clamp(1.0, 100.0) as u8;
            }
        } else {
            let bit_lbl = localize_bit_depth(i18n, recipe.format.bit_depth());
            let lossless_note = format!(
                "{bit_lbl} {} (.{})",
                tr_quad(i18n, "lossless", "lossless", "无损编码", "無損編碼", "ロスレス"),
                recipe.format.file_extension()
            );
            ui.label(
                egui::RichText::new(lossless_note)
                    .size(11.0)
                    .color(to_color32(palette.dim)),
            );
        }

        if recipe.format == ExportFormat::HEIF && (edit.hdr.enable_hdr || recipe.iso_hdr_heif) {
            let encoder = iso_heif_encoder_state();
            if encoder == IsoHeifEncoderState::Checking {
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(120));
            }
            let standard = tr_quad(i18n, "Standard HEIF", "Standard HEIF", "标准 HEIF", "標準 HEIF", "標準 HEIF");
            let iso = tr_quad(i18n, "ISO HEIF only", "ISO gain map", "ISO 增益图", "ISO 增益圖", "ISO ゲインマップ");
            ui.horizontal_wrapped(|ui| {
                if studio_pill(ui, palette, "heif_standard", &standard, !recipe.iso_hdr_heif, false, true).clicked() {
                    recipe.iso_hdr_heif = false;
                }
                let enabled = encoder == IsoHeifEncoderState::Available && edit.hdr.enable_hdr && edit.applies_film();
                if studio_pill(ui, palette, "heif_iso_only", &iso, recipe.iso_hdr_heif, false, enabled).clicked() {
                    recipe.iso_hdr_heif = true;
                }
            });
            let opt_in_help = tr_quad(i18n, "ISO-only HEIF details",
                "ISO 21496-1 gain map only; not the Apple Camera HDR layout. A usable film HDR gain map is required; export will not fall back to SDR.",
                "仅写入 ISO 21496-1 增益图，不是 Apple Camera HDR 格式。须有可用的胶片 HDR 增益图，不会降级为 SDR。",
                "僅寫入 ISO 21496-1 增益圖，並非 Apple Camera HDR 格式。須有可用的底片 HDR 增益圖，不會降級為 SDR。",
                "ISO 21496-1 ゲインマップのみ。Apple Camera HDR 形式ではありません。有効なフィルム HDR が必要で、SDR には変換しません。");
            let reason = if !edit.hdr.enable_hdr { Some(HdrHeifRefusal::NeedHdr) }
                else if !edit.applies_film() { Some(HdrHeifRefusal::NeedFilm) }
                else { match encoder {
                    IsoHeifEncoderState::Unavailable => Some(HdrHeifRefusal::NoEncoder),
                    IsoHeifEncoderState::Checking => Some(HdrHeifRefusal::Checking),
                    IsoHeifEncoderState::Available if !recipe.iso_hdr_heif => Some(HdrHeifRefusal::ChooseIso),
                    _ => None,
                } };
            let note = reason.map(|r| r.message(i18n)).unwrap_or(opt_in_help);
            ui.colored_label(to_color32(palette.accent), note);
        } else if edit.hdr.enable_hdr && recipe.format == ExportFormat::JPEG {
            let note = tr_quad(i18n, "JPEG HDR capability",
                "JPEG supports HDR gain maps when a film HDR rendition is available.",
                "有胶片 HDR 渲染结果时，JPEG 支持写入 HDR 增益图。",
                "有底片 HDR 算繪結果時，JPEG 支援寫入 HDR 增益圖。",
                "フィルムの HDR レンダリング結果があれば、JPEG に HDR ゲインマップを書き込めます。");
            ui.colored_label(to_color32(palette.accent), note);
        }

        ui.add_space(6.0);
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Colour Space",
                "Colour Space",
                "色彩空间",
                "色彩空間",
                "カラースペース",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for col in ExportColour::ALL {
                if studio_pill(
                    ui,
                    palette,
                    ("exp_col_pill", col.raw_name()),
                    col.raw_name(),
                    recipe.colour == col,
                    false,
                    true,
                )
                .clicked()
                {
                    recipe.colour = col;
                }
            }
        });
        if recipe.may_band() {
            ui.colored_label(
                to_color32(palette.accent),
                tr_clean(i18n, BANDING_WARNING_PROPHOTO_8BIT),
            );
        }
    });

    // 3. `SizePage` 6 Modes + Output Sharpening Card
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let mut long_edge_mem = state.long_edge_px;
        let mut short_edge_mem = state.short_edge_px;
        let mut mp_mem = state.megapixels_target;
        let mut print_m_mem = state.print_measure;
        let recipe = &mut state.recipes[state.active_recipe_idx];

        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Size & Resolution",
                "Size & Resolution",
                "输出尺寸与分辨率",
                "輸出尺寸與解析度",
                "サイズと解像度",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);

        let cur_size_tag = match recipe.size {
            ExportSize::Full => 0,
            ExportSize::Megapixels(_) => 1,
            ExportSize::LongEdge(_) => 2,
            ExportSize::ShortEdge(_) => 3,
            ExportSize::Print(_) => 4,
            ExportSize::Preview => 5,
        };
        let mut next_tag = cur_size_tag;
        let lbl_full = tr_quad(i18n, "Full size", "Full size", "原始全尺寸", "原始全尺寸", "フルサイズ");
        let lbl_mp = tr_quad(i18n, "Megapixels", "Megapixels", "百万像素", "百萬像素", "メガピクセル");
        let lbl_long = tr_quad(i18n, "Long edge", "Long edge", "长边像素", "長邊像素", "長辺");
        let lbl_short = tr_quad(i18n, "Short edge", "Short edge", "短边像素", "短邊像素", "短辺");
        let lbl_print = tr_quad(i18n, "Print size", "Print size", "打印物理尺寸", "列印實體尺寸", "プリントサイズ");
        let lbl_prev = tr_quad(i18n, "Preview", "Preview", "快速预览尺寸", "快速預覽尺寸", "プレビュー");
        choice_chips(
            ui,
            palette,
            "exp_size_mode",
            &mut next_tag,
            &[
                (0, &lbl_full),
                (1, &lbl_mp),
                (2, &lbl_long),
                (3, &lbl_short),
                (4, &lbl_print),
                (5, &lbl_prev),
            ],
        );
        if next_tag != cur_size_tag {
            recipe.size = match next_tag {
                0 => ExportSize::Full,
                1 => ExportSize::Megapixels(mp_mem),
                2 => ExportSize::LongEdge(long_edge_mem),
                3 => ExportSize::ShortEdge(short_edge_mem),
                4 => ExportSize::Print(print_m_mem),
                _ => ExportSize::Preview,
            };
        }

        ui.add_space(4.0);
        match &mut recipe.size {
            ExportSize::Megapixels(mp) => {
                let mut mp_f = (*mp).clamp(0.5, 100.0) as f32;
                if studio_slider(
                    ui,
                    palette,
                    "sz_mp_slider",
                    &mut mp_f,
                    SliderSpec::new(&lbl_mp, 0.5, 100.0, 12.0)
                        .decimals(1)
                        .suffix(" MP"),
                ) {
                    *mp = (mp_f as f64 * 10.0).round() / 10.0;
                    mp_mem = *mp;
                }
            }
            ExportSize::LongEdge(px) => {
                let max_e = if cropped_w == 0 { (*px).max(64) } else { cropped_w.max(cropped_h).max(64) };
                let mut v = (*px).min(max_e) as f32;
                if studio_slider(
                    ui,
                    palette,
                    "sz_long_e",
                    &mut v,
                    SliderSpec::new(&lbl_long, 16.0, max_e as f32, 2048.0).suffix(" px"),
                ) {
                    *px = v.round() as u32;
                    long_edge_mem = *px;
                }
            }
            ExportSize::ShortEdge(px) => {
                let max_s = if cropped_h == 0 { (*px).max(64) } else { cropped_w.min(cropped_h).max(64) };
                let mut v = (*px).min(max_s) as f32;
                if studio_slider(
                    ui,
                    palette,
                    "sz_short_e",
                    &mut v,
                    SliderSpec::new(&lbl_short, 16.0, max_s as f32, 1080.0).suffix(" px"),
                ) {
                    *px = v.round() as u32;
                    short_edge_mem = *px;
                }
            }
            ExportSize::Print(measure) => {
                let unit_mm = measure.unit.millimetres();
                let (sfx, dec) = unit_suffix_and_decimals(measure.unit);
                ui.horizontal(|ui| {
                    let w_lbl = tr_quad(i18n, "Width", "W:", "宽:", "寬:", "幅:");
                    let h_lbl = tr_quad(i18n, "Height", "H:", "高:", "高:", "高:");
                    ui.label(egui::RichText::new(w_lbl).size(11.5));
                    let mut w_u = measure.width_mm.unwrap_or(254.0) / unit_mm;
                    if studio_drag_value(
                        ui,
                        palette,
                        egui::DragValue::new(&mut w_u)
                            .range(10.0 / unit_mm..=2500.0 / unit_mm)
                            .speed(0.1)
                            .fixed_decimals(dec)
                            .suffix(sfx),
                    )
                    .changed()
                    {
                        measure.width_mm = Some((w_u * unit_mm).clamp(10.0, 2500.0));
                    }
                    ui.label(egui::RichText::new(h_lbl).size(11.5));
                    let mut h_u = measure.height_mm.unwrap_or(203.2) / unit_mm;
                    if studio_drag_value(
                        ui,
                        palette,
                        egui::DragValue::new(&mut h_u)
                            .range(10.0 / unit_mm..=2500.0 / unit_mm)
                            .speed(0.1)
                            .fixed_decimals(dec)
                            .suffix(sfx),
                    )
                    .changed()
                    {
                        measure.height_mm = Some((h_u * unit_mm).clamp(10.0, 2500.0));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let in_lbl = tr_quad(i18n, "in {unit}", "in", "英寸", "英吋", "in");
                        choice_chips(
                            ui,
                            palette,
                            "exp_prt_sz_unit",
                            &mut measure.unit,
                            &[
                                (PrintUnit::Mm, "mm"),
                                (PrintUnit::Cm, "cm"),
                                (PrintUnit::Inch, &in_lbl),
                            ],
                        );
                    });
                });
                print_m_mem = *measure;

                let mut ppi_f = recipe.ppi as f32;
                let res_lbl = tr_quad(i18n, "Resolution", "Resolution", "分辨率", "解析度", "解像度");
                if studio_slider(
                    ui,
                    palette,
                    "sz_ppi",
                    &mut ppi_f,
                    SliderSpec::new(&res_lbl, 72.0, 1200.0, 300.0).suffix(" PPI"),
                ) {
                    recipe.ppi = ppi_f.round() as u32;
                }
            }
            _ => {
                if recipe.tags_resolution {
                    let mut ppi_f = recipe.ppi as f32;
                    let res_lbl =
                        tr_quad(i18n, "Resolution", "Resolution", "分辨率", "解析度", "解像度");
                    if studio_slider(
                        ui,
                        palette,
                        "sz_tag_ppi",
                        &mut ppi_f,
                        SliderSpec::new(&res_lbl, 72.0, 1200.0, 300.0).suffix(" PPI"),
                    ) {
                        recipe.ppi = ppi_f.round() as u32;
                    }
                }
            }
        }
        state.long_edge_px = long_edge_mem;
        state.short_edge_px = short_edge_mem;
        state.megapixels_target = mp_mem;
        state.print_measure = print_m_mem;
    });

    // 4. 4-Chip `ExportNaming` (Toggle & Reorder + Separator + Live Filename Preview)
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let recipe = &mut state.recipes[state.active_recipe_idx];
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "File Naming",
                "File Naming Tokens",
                "文件命名令牌",
                "檔案命名權杖",
                "ファイル命名トークン",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);

        let token_defs = [
            (
                NamingChip::OriginalName,
                tr_quad(i18n, "Original Name", "Original Name", "原文件名", "原檔名", "元の名前"),
            ),
            (
                NamingChip::Film,
                tr_quad(i18n, "Film", "Film", "胶片型号", "底片型號", "フィルム"),
            ),
            (
                NamingChip::Paper,
                tr_quad(i18n, "Paper", "Paper", "相纸/印相", "相紙/印相", "印画紙"),
            ),
            (
                NamingChip::Date,
                tr_quad(i18n, "Date", "Date", "拍摄日期", "拍攝日期", "撮影日"),
            ),
        ];

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for (chip, lbl) in &token_defs {
                let pos_opt = recipe.naming.chosen.iter().position(|c| c == chip);
                let pill_txt = match pos_opt {
                    Some(pos) => format!("{}. {lbl}", pos + 1),
                    None => lbl.clone(),
                };
                if studio_pill(
                    ui,
                    palette,
                    ("exp_name_tok", lbl.as_str()),
                    &pill_txt,
                    pos_opt.is_some(),
                    false,
                    true,
                )
                .clicked()
                {
                    if let Some(pos) = pos_opt {
                        if recipe.naming.chosen.len() > 1 {
                            recipe.naming.chosen.remove(pos);
                        }
                    } else {
                        recipe.naming.chosen.push(*chip);
                    }
                }
            }
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Separator",
                    "Separator:",
                    "连接符:",
                    "連接符:",
                    "区切り:",
                ))
                .size(11.5)
                .color(to_color32(palette.secondary_text)),
            );
            let sp_lbl = tr_quad(i18n, "Space", "Space", "空格", "空格", "空白");
            choice_chips(
                ui,
                palette,
                "exp_nam_sep",
                &mut recipe.naming.separator,
                &[
                    (NamingSeparator::Underscore, "_"),
                    (NamingSeparator::Hyphen, "-"),
                    (NamingSeparator::Space, &sp_lbl),
                ],
            );
        });

        let sample_name = preview_export_filename(recipe, file_stem, edit);
        egui::Frame::new()
            .fill(to_color32(palette.card))
            .corner_radius(CornerRadius::same(5))
            .inner_margin(Margin::symmetric(8, 5))
            .show(ui, |ui| {
                let max_w = ui.available_width().max(80.0);
                let clipped = elide_text(
                    ui.painter(),
                    &sample_name,
                    FontId::new(11.0, FontFamily::Monospace),
                    max_w,
                );
                ui.label(
                    egui::RichText::new(clipped)
                        .font(FontId::new(11.0, FontFamily::Monospace))
                        .color(to_color32(palette.text)),
                );
            });
    });

    // 5. Destination & PPI Resolution Metadata Card
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let mut dest_folder = state.destination_folder.clone();
        let recipe = &mut state.recipes[state.active_recipe_idx];

        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Destination",
                "Destination",
                "导出位置",
                "匯出位置",
                "保存先",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(3.0);
        let d_files = tr_quad(
            i18n,
            "Files (Folder)",
            "Files (Folder)",
            "本地文件夹",
            "本機資料夾",
            "ローカルフォルダ",
        );
        let d_share = tr_quad(
            i18n,
            "Share / Reveal",
            "Reveal in Explorer",
            "导出后在资源管理器显示",
            "匯出後在檔案總管顯示",
            "書き出し後に表示",
        );
        choice_chips(
            ui,
            palette,
            "exp_dest",
            &mut recipe.destination,
            &[
                (ExportDestination::Files, &d_files),
                (ExportDestination::Share, &d_share),
            ],
        );

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let mut p_txt = dest_folder.display().to_string();
            let te_w = (ui.available_width() - 78.0).max(90.0);
            if studio_text_edit(ui, palette, &mut p_txt, "", te_w, true).changed() {
                dest_folder = PathBuf::from(p_txt);
            }
            let ch_lbl = tr_quad(i18n, "Choose…", "Choose…", "浏览…", "瀏覽…", "選択…");
            if studio_mini_button(ui, palette, &ch_lbl, true).clicked() {
                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                    dest_folder = dir;
                }
            }
        });

        let tag_lbl = tr_quad(
            i18n,
            "Tag Print Resolution",
            "Tag PPI Resolution Metadata",
            "写入 PPI 分辨率元数据",
            "寫入 PPI 解析度中繼資料",
            "PPI 解像度メタデータを記録",
        );
        studio_check_row(
            ui,
            palette,
            "exp_tag_res_meta",
            &mut recipe.tags_resolution,
            false,
            None,
            &tag_lbl,
            None,
            0.0,
            true,
        );
        state.destination_folder = dest_folder;
    });
}

fn show_print_layout_controls(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ExportUiState,
) {
    if state.active_print_recipe_idx >= state.print_recipes.len() {
        state.active_print_recipe_idx = 0;
    }

    // 1. Print Sheet Recipes (`A4`, `Letter`, `8 × 10 in` + `+ New` / `Rename` / `Delete`)
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Print Recipe",
                    "Print Sheet Presets",
                    "印相纸张预设",
                    "印相紙張預設",
                    "プリントシートプリセット",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let new_lbl = format!(
                    "＋ {}",
                    tr_quad(i18n, "New", "New", "新建", "新增", "新規")
                );
                if studio_mini_button(ui, palette, &new_lbl, true).clicked() {
                    let idx = state.print_recipes.len() + 1;
                    let sheet_pfx =
                        tr_quad(i18n, "Sheet", "Sheet", "印相版式", "印相版式", "シート");
                    state.print_recipes.push(PrintRecipe {
                        id: Uuid::new_v4(),
                        name: format!("{sheet_pfx} {idx}"),
                        layout: state.print_layout.clone(),
                    });
                    state.active_print_recipe_idx = state.print_recipes.len() - 1;
                }
            });
        });

        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for i in 0..state.print_recipes.len() {
                let nm = localize_print_recipe_name(i18n, &state.print_recipes[i].name);
                if studio_pill(
                    ui,
                    palette,
                    ("prt_rec_pill", state.print_recipes[i].id),
                    &nm,
                    state.active_print_recipe_idx == i,
                    false,
                    true,
                )
                .clicked()
                {
                    state.active_print_recipe_idx = i;
                    state.print_layout = state.print_recipes[i].layout.clone();
                }
            }
        });

        let active_prt_id = state.print_recipes[state.active_print_recipe_idx].id;
        if !is_builtin_print_recipe_id(active_prt_id) {
            ui.add_space(4.0);
            if let Some((r_i, ref mut draft)) = state.renaming_print_recipe {
                if r_i == state.active_print_recipe_idx {
                    let mut done_name: Option<String> = None;
                    let mut cancel = false;
                    ui.horizontal(|ui| {
                        let _ = studio_text_edit(ui, palette, draft, "", 165.0, false);
                        if studio_mini_button(ui, palette, &tr_clean(i18n, "OK"), true).clicked()
                            && !draft.trim().is_empty()
                        {
                            done_name = Some(draft.trim().to_owned());
                        }
                        if studio_mini_button(ui, palette, &tr_clean(i18n, "Cancel"), true).clicked() {
                            cancel = true;
                        }
                    });
                    if let Some(nm) = done_name {
                        state.print_recipes[state.active_print_recipe_idx].name = nm;
                        state.renaming_print_recipe = None;
                    } else if cancel {
                        state.renaming_print_recipe = None;
                    }
                }
            } else {
                ui.horizontal(|ui| {
                    if studio_mini_button(ui, palette, &tr_clean(i18n, "Rename"), true).clicked() {
                        let cur_nm = state.print_recipes[state.active_print_recipe_idx]
                            .name
                            .clone();
                        state.renaming_print_recipe = Some((state.active_print_recipe_idx, cur_nm));
                    }
                    let del_lbl = tr_quad(i18n, "Delete", "Delete", "删除", "刪除", "削除");
                    if studio_mini_button(ui, palette, &del_lbl, true).clicked() {
                        state.print_recipes.remove(state.active_print_recipe_idx);
                        state.active_print_recipe_idx =
                            state.active_print_recipe_idx.min(state.print_recipes.len() - 1);
                        state.print_layout =
                            state.print_recipes[state.active_print_recipe_idx].layout.clone();
                    }
                });
            }
        }
    });

    // 2. All 13 `PrintPaper` Sizes + Custom Sheet Dimensions (in active `PrintUnit`) + Orientation
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Paper Size",
                "Paper Size (13 Darkroom Sheets)",
                "纸张规格（13 种标准画幅）",
                "紙張規格（13 種標準畫幅）",
                "用紙サイズ（全 13 規格）",
            ))
            .size(12.5)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
            for paper in PrintPaper::ALL {
                let lbl = localize_print_paper(i18n, paper);
                if studio_pill(
                    ui,
                    palette,
                    ("prt_paper_pill", format!("{paper:?}")),
                    &lbl,
                    state.print_layout.paper == paper,
                    false,
                    true,
                )
                .clicked()
                {
                    state.print_layout.paper = paper;
                }
            }
        });

        if state.print_layout.paper == PrintPaper::Custom {
            ui.add_space(4.0);
            let unit_mm = state.print_layout.unit.millimetres();
            let (sfx, dec) = unit_suffix_and_decimals(state.print_layout.unit);
            ui.horizontal(|ui| {
                let w_lbl = tr_quad(i18n, "Width", "W:", "宽:", "寬:", "幅:");
                let h_lbl = tr_quad(i18n, "Height", "H:", "高:", "高:", "高:");
                ui.label(egui::RichText::new(w_lbl).size(11.5));
                let mut cw = state.print_layout.custom_width_mm / unit_mm;
                if studio_drag_value(
                    ui,
                    palette,
                    egui::DragValue::new(&mut cw)
                        .range(20.0 / unit_mm..=1500.0 / unit_mm)
                        .speed(0.2)
                        .fixed_decimals(dec)
                        .suffix(sfx),
                )
                .changed()
                {
                    state.print_layout.custom_width_mm = (cw * unit_mm).clamp(20.0, 1500.0);
                }
                ui.label(egui::RichText::new(h_lbl).size(11.5));
                let mut ch = state.print_layout.custom_height_mm / unit_mm;
                if studio_drag_value(
                    ui,
                    palette,
                    egui::DragValue::new(&mut ch)
                        .range(20.0 / unit_mm..=1500.0 / unit_mm)
                        .speed(0.2)
                        .fixed_decimals(dec)
                        .suffix(sfx),
                )
                .changed()
                {
                    state.print_layout.custom_height_mm = (ch * unit_mm).clamp(20.0, 1500.0);
                }
            });
        }

        ui.add_space(6.0);
        let o_auto = tr_quad(i18n, "Auto", "Auto", "自动方向", "自動方向", "自動");
        let o_port = tr_quad(i18n, "Portrait", "Portrait", "纵向", "縱向", "縦向き");
        let o_land = tr_quad(i18n, "Landscape", "Landscape", "横向", "橫向", "横向き");
        choice_chips(
            ui,
            palette,
            "prt_orient",
            &mut state.print_layout.orientation,
            &[
                (PrintOrientation::Auto, &o_auto),
                (PrintOrientation::Portrait, &o_port),
                (PrintOrientation::Landscape, &o_land),
            ],
        );
    });

    // 3. Margins & Photo Border — LIVE-CONVERTED across `mm`, `cm`, and `in` (`PrintUnit`)!
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n, "Margins", "Margins & Border", "页边距与白边", "頁邊距與白邊", "余白とフチ",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let in_lbl = tr_quad(i18n, "in {unit}", "in", "英寸", "英吋", "in");
                choice_chips(
                    ui,
                    palette,
                    "prt_unit",
                    &mut state.print_layout.unit,
                    &[
                        (PrintUnit::Mm, "mm"),
                        (PrintUnit::Cm, "cm"),
                        (PrintUnit::Inch, &in_lbl),
                    ],
                );
            });
        });

        let link_lbl = tr_quad(
            i18n,
            "Link Equal",
            "Link Four Margins Equal",
            "四边等宽联动",
            "四邊等寬聯動",
            "上下左右の余白を連動",
        );
        if studio_check_row(
            ui,
            palette,
            "prt_link_margins",
            &mut state.print_layout.linked,
            false,
            None,
            &link_lbl,
            None,
            0.0,
            true,
        ) && state.print_layout.linked
        {
            let m = state.print_layout.margins.top;
            state.print_layout.margins.left = m;
            state.print_layout.margins.bottom = m;
            state.print_layout.margins.right = m;
        }

        let unit_mm = state.print_layout.unit.millimetres();
        let (sfx, dec) = unit_suffix_and_decimals(state.print_layout.unit);
        let max_margin_u = (100.0 / unit_mm) as f32;
        let def_margin_u = (PrintLayout::DEFAULT_MARGIN_MM / unit_mm) as f32;

        let top_lbl = if state.print_layout.linked {
            tr_quad(i18n, "All Margins", "All Margins", "四边页边距", "四邊頁邊距", "全余白")
        } else {
            tr_quad(i18n, "Top", "Top", "上边距", "上邊距", "上")
        };
        let mut top_u = (state.print_layout.margins.top / unit_mm) as f32;
        if studio_slider(
            ui,
            palette,
            &format!("prt_m_top_{:?}", state.print_layout.unit),
            &mut top_u,
            SliderSpec::new(&top_lbl, 0.0, max_margin_u, def_margin_u)
                .decimals(dec)
                .suffix(sfx),
        ) {
            let mm_val = ((top_u as f64) * unit_mm).clamp(0.0, 1000.0);
            state.print_layout.margins.top = mm_val;
            if state.print_layout.linked {
                state.print_layout.margins.left = mm_val;
                state.print_layout.margins.bottom = mm_val;
                state.print_layout.margins.right = mm_val;
            }
        }

        if !state.print_layout.linked {
            let l_lbl = tr_quad(i18n, "Left", "Left", "左边距", "左邊距", "左");
            let b_lbl = tr_quad(i18n, "Bottom", "Bottom", "下边距", "下邊距", "下");
            let r_lbl = tr_quad(i18n, "Right", "Right", "右边距", "右邊距", "右");
            for (id, name, slot) in [
                ("prt_m_left", l_lbl.as_str(), &mut state.print_layout.margins.left),
                ("prt_m_bot", b_lbl.as_str(), &mut state.print_layout.margins.bottom),
                ("prt_m_right", r_lbl.as_str(), &mut state.print_layout.margins.right),
            ] {
                let mut v_u = (*slot / unit_mm) as f32;
                if studio_slider(
                    ui,
                    palette,
                    &format!("{id}_{:?}", state.print_layout.unit),
                    &mut v_u,
                    SliderSpec::new(name, 0.0, max_margin_u, def_margin_u)
                        .decimals(dec)
                        .suffix(sfx),
                ) {
                    *slot = ((v_u as f64) * unit_mm).clamp(0.0, 1000.0);
                }
            }
        }

        let border_lbl = tr_quad(
            i18n,
            "Photo border",
            "Photo border",
            "照片内白边",
            "照片內白邊",
            "写真の内フチ",
        );
        let max_border_u = (50.0 / unit_mm) as f32;
        let mut border_u = (state.print_layout.border_mm / unit_mm) as f32;
        if studio_slider(
            ui,
            palette,
            &format!("prt_border_{:?}", state.print_layout.unit),
            &mut border_u,
            SliderSpec::new(&border_lbl, 0.0, max_border_u, 0.0)
                .decimals(dec)
                .suffix(sfx),
        ) {
            let raw_mm = ((border_u as f64) * unit_mm).clamp(0.0, 50.0);
            state.print_layout.border_mm = if state.print_layout.unit == PrintUnit::Mm {
                (raw_mm * 2.0).round() * 0.5
            } else {
                raw_mm
            };
        }
    });

    // 4. Placement (`Fit` / `Fill`), Crisp `3×3` Anchor Pad, `Resolution 72..1200 PPI`, & `Guides`
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Placement",
                    "Placement & Alignment",
                    "画面铺放与九宫格对齐",
                    "畫面鋪放與九宮格對齊",
                    "配置と 3×3 アライメント",
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let p_fit = tr_quad(i18n, "Fit", "Fit", "完整适应", "完整適應", "フィット");
                let p_fill = tr_quad(i18n, "Fill", "Fill", "铺满裁切", "鋪滿裁切", "フィル");
                choice_chips(
                    ui,
                    palette,
                    "prt_place",
                    &mut state.print_layout.placement,
                    &[(PrintPlacement::Fit, &p_fit), (PrintPlacement::Fill, &p_fill)],
                );
            });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if let Some((col, row)) = studio_anchor_grid_3x3(
                ui,
                palette,
                "prt_pos_3x3",
                state.print_layout.position.column,
                state.print_layout.position.row,
            ) {
                state.print_layout.position = PrintPosition { column: col, row };
            }
            ui.add_space(12.0);
            ui.vertical(|ui| {
                ui.label(
                    egui::RichText::new(tr_quad(
                        i18n,
                        "Alignment Anchor",
                        "Sheet Alignment Anchor",
                        "纸面锚点位置",
                        "紙面錨點位置",
                        "シート配置アンカー",
                    ))
                    .size(11.5)
                    .color(to_color32(palette.secondary_text)),
                );
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_quad(
                            i18n,
                            "Show Guides",
                            "Show Margin & Border Guides",
                            "显示出血与边距辅助线",
                            "顯示出血與邊距輔助線",
                            "余白ガイドを表示",
                        ))
                        .size(11.5)
                        .color(to_color32(palette.text)),
                    );
                    studio_toggle(ui, palette, &mut state.show_print_guides);
                });
            });
        });

        ui.add_space(4.0);
        let mut ppi_f = state.print_layout.ppi as f32;
        let res_lbl = tr_quad(i18n, "Resolution", "Resolution", "打印分辨率", "列印解析度", "解像度");
        if studio_slider(
            ui,
            palette,
            "prt_ppi",
            &mut ppi_f,
            SliderSpec::new(&res_lbl, 72.0, 1200.0, 300.0).suffix(" PPI"),
        ) {
            state.print_layout.ppi = ppi_f.round() as u32;
        }
    });

    // Keep active print preset synced when edited
    if let Some(pr) = state.print_recipes.get_mut(state.active_print_recipe_idx) {
        pr.layout = state.print_layout.clone();
    }
}

#[allow(clippy::too_many_arguments)]
fn show_export_right_preview(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &ExportUiState,
    edit: &FrameEdit,
    native_w: u32,
    native_h: u32,
    preview_tex: Option<(TextureId, Vec2)>,
) {
    let rect = ui.max_rect();
    ui.painter()
        .rect_filled(rect, CornerRadius::ZERO, to_color32(palette.background));

    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 28.0, rect.top() + 24.0),
        Pos2::new(rect.right() - 28.0, rect.bottom() - 40.0),
    );

    match state.mode {
        ExportModeTab::File => {
            let recipe = &state.recipes[state.active_recipe_idx];
            let (out_w, out_h, eff_ppi) =
                compute_export_output_dimensions(recipe, edit, native_w, native_h);

            if let Some((tid, sz)) = preview_tex {
                let aspect = if out_w > 0 && out_h > 0 {
                    (out_w as f32) / (out_h as f32)
                } else {
                    (sz.x / sz.y.max(1.0)).max(0.1)
                };
                let (pw, ph) = if inner.width() / inner.height().max(1.0) > aspect {
                    (inner.height() * aspect, inner.height())
                } else {
                    (inner.width(), inner.width() / aspect)
                };
                let p_rect = Rect::from_center_size(inner.center(), Vec2::new(pw, ph));
                ui.painter().rect_filled(
                    p_rect.translate(Vec2::new(0.0, 5.0)),
                    CornerRadius::same(2),
                    Color32::from_black_alpha(120),
                );
                ui.painter().image(
                    tid,
                    p_rect,
                    Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                    Color32::WHITE,
                );
            }

            // Accurate post-crop & post-resize pixel dimensions + estimated file size!
            let total_px = (out_w as f64) * (out_h as f64);
            let est_mb = match recipe.format {
                ExportFormat::TIFF => (total_px * 6.0) / 1_048_576.0,
                ExportFormat::PNG => (total_px * 2.2) / 1_048_576.0,
                _ => (total_px * 0.35 * (recipe.quality as f64 / 95.0)) / 1_048_576.0,
            };
            let ppi_tag = eff_ppi
                .map(|p| format!(" @ {p} PPI"))
                .unwrap_or_default();
            let hdr_tag = if edit.hdr.enable_hdr && recipe.format == ExportFormat::JPEG {
                format!(" · {}", tr_quad(i18n, "JPEG HDR supported",
                    "HDR capable", "支持 HDR", "支援 HDR", "HDR 対応"))
            } else {
                String::new()
            };
            let bit_lbl = localize_bit_depth(i18n, recipe.format.bit_depth());
            let badge = format!(
                "{} · {bit_lbl} · {} × {} px{} · ~{:.2} MB{}",
                recipe.colour.engine_name(),
                out_w,
                out_h,
                ppi_tag,
                est_mb,
                hdr_tag
            );
            if out_w > 0 && out_h > 0 { draw_preview_footer_pill(ui.painter(), palette, rect, &badge); }
        }
        ExportModeTab::PrintLayout => {
            let (crop_w, crop_h) = compute_cropped_source_dimensions(edit, native_w, native_h);
            if crop_w == 0 || crop_h == 0 { return; }
            let plan = PrintSheetPlan::make(&state.print_layout, crop_w, crop_h, 200.0);
            let s_aspect =
                (plan.sheet_width_px.max(1) as f32) / (plan.sheet_height_px.max(1) as f32);
            let (sw, sh) = if inner.width() / inner.height().max(1.0) > s_aspect {
                (inner.height() * s_aspect, inner.height())
            } else {
                (inner.width(), inner.width() / s_aspect)
            };
            let sheet_rect = Rect::from_center_size(inner.center(), Vec2::new(sw, sh));
            ui.painter().rect_filled(
                sheet_rect.translate(Vec2::new(0.0, 7.0)),
                CornerRadius::same(2),
                Color32::from_black_alpha(125),
            );
            ui.painter().rect_filled(
                sheet_rect,
                CornerRadius::same(2),
                Color32::from_rgb(0xFA, 0xF8, 0xF4),
            );

            let sx = sw / (plan.sheet_width_px.max(1) as f32);
            let sy = sh / (plan.sheet_height_px.max(1) as f32);
            let map_box = |b: spk_contracts::model::SheetBoxPx| -> Rect {
                Rect::from_min_max(
                    Pos2::new(
                        sheet_rect.left() + (b.min_x as f32) * sx,
                        sheet_rect.top() + (b.min_y as f32) * sy,
                    ),
                    Pos2::new(
                        sheet_rect.left() + (b.max_x as f32) * sx,
                        sheet_rect.top() + (b.max_y as f32) * sy,
                    ),
                )
            };

            let pic_r = map_box(plan.picture);
            if let Some((tid, _)) = preview_tex {
                if !plan.picture.is_empty() && plan.refusal.is_none() {
                    ui.painter().image(
                        tid,
                        pic_r,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }
            }

            if state.show_print_guides {
                let cell_r = map_box(plan.cell);
                let area_r = map_box(plan.area);
                if cell_r.width() > 2.0 && cell_r.height() > 2.0 {
                    ui.painter().rect_stroke(
                        cell_r,
                        CornerRadius::ZERO,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(65, 128, 212, 165)),
                        egui::StrokeKind::Inside,
                    );
                }
                if state.print_layout.border_mm > 0.0
                    && area_r.width() > 2.0
                    && area_r.height() > 2.0
                {
                    ui.painter().rect_stroke(
                        area_r,
                        CornerRadius::ZERO,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(218, 145, 58, 175)),
                        egui::StrokeKind::Inside,
                    );
                }
            }

            // Prominent localized `PrintRefusal` warning banner if margins/PPI exceed limits!
            if let Some(refusal) = &plan.refusal {
                let msg = match refusal {
                    PrintRefusal::NoRoom => tr_quad(
                        i18n,
                        "Margins and photo border leave no room on the sheet.",
                        "Margins and photo border leave no room for the photograph.",
                        "页边距与内白边过大，纸面已无可用印相区域。",
                        "頁邊距與內白邊過大，紙面已無可用印相區域。",
                        "余白と内フチが大きすぎるため、印画領域がありません。",
                    ),
                    PrintRefusal::NoPicture => tr_quad(
                        i18n,
                        "No photograph available to place on sheet.",
                        "No photograph available to place on sheet.",
                        "当前没有可排版的照片图像。",
                        "目前沒有可排版的照片影像。",
                        "配置可能な写真がありません。",
                    ),
                    PrintRefusal::TooLarge { megapixels, limit }
                    | PrintRefusal::FillTooLarge { megapixels, limit } => format!(
                        "{} ({megapixels:.1} MP > {limit:.0} MP)",
                        tr_quad(
                            i18n,
                            "Sheet resolution exceeds maximum megapixel limit",
                            "Sheet resolution exceeds maximum megapixel limit",
                            "纸张像素超出渲染上限，请降低 PPI 或纸张尺寸",
                            "紙張像素超出渲染上限，請降低 PPI 或紙張尺寸",
                            "シート解像度が上限を超えています"
                        )
                    ),
                };
                let b_w = (rect.width() - 64.0).clamp(200.0, 560.0);
                let b_rect = Rect::from_center_size(
                    Pos2::new(rect.center().x, rect.top() + 34.0),
                    Vec2::new(b_w, 30.0),
                );
                ui.painter().rect_filled(
                    b_rect,
                    CornerRadius::same(7),
                    Color32::from_rgba_unmultiplied(48, 28, 18, 232),
                );
                ui.painter().rect_stroke(
                    b_rect,
                    CornerRadius::same(7),
                    Stroke::new(1.0, to_color32(palette.accent)),
                    egui::StrokeKind::Inside,
                );
                let clipped = elide_text(
                    ui.painter(),
                    &msg,
                    FontId::new(11.5, FontFamily::Proportional),
                    b_w - 20.0,
                );
                ui.painter().text(
                    b_rect.center(),
                    Align2::CENTER_CENTER,
                    clipped,
                    FontId::new(11.5, FontFamily::Proportional),
                    to_color32(palette.accent),
                );
            }

            let (pw_mm, ph_mm) = plan.layout.paper_mm();
            let (sheet_w_mm, sheet_h_mm) = if plan.landscape {
                (pw_mm.max(ph_mm), pw_mm.min(ph_mm))
            } else {
                (pw_mm.min(ph_mm), pw_mm.max(ph_mm))
            };
            let unit_mm = plan.layout.unit.millimetres();
            let (sfx, dec) = unit_suffix_and_decimals(plan.layout.unit);
            let orient_lbl = if plan.landscape {
                tr_quad(i18n, "Landscape", "Landscape", "横向", "橫向", "横")
            } else {
                tr_quad(i18n, "Portrait", "Portrait", "纵向", "縱向", "縦")
            };
            let paper_lbl = localize_print_paper(i18n, plan.layout.paper);
            let info = format!(
                "{paper_lbl} ({orient_lbl}) · {:.*}{} × {:.*}{} · {} × {} px @ {} PPI",
                dec,
                sheet_w_mm / unit_mm,
                sfx.trim_end(),
                dec,
                sheet_h_mm / unit_mm,
                sfx,
                plan.sheet_width_px,
                plan.sheet_height_px,
                plan.layout.ppi
            );
            draw_preview_footer_pill(ui.painter(), palette, rect, &info);
        }
    }
}

pub fn localize_export_format_title(i18n: &I18nStore, fmt: ExportFormat) -> String {
    match fmt {
        ExportFormat::JPEG => "JPEG".to_owned(),
        ExportFormat::HEIF => "HEIF".to_owned(),
        ExportFormat::PNG => "PNG".to_owned(),
        ExportFormat::TIFF => tr_quad(
            i18n,
            "TIFF 16-bit",
            "TIFF 16-bit",
            "TIFF 16位",
            "TIFF 16位元",
            "TIFF 16ビット",
        ),
    }
}

fn localize_bit_depth(i18n: &I18nStore, bits: u8) -> String {
    let unit = tr_quad(i18n, "bit {depth}", "-bit", "位", "位元", "bit");
    if unit.starts_with('-') {
        format!("{bits}{unit}")
    } else {
        format!("{bits} {unit}")
    }
}

pub fn localize_export_recipe_name(i18n: &I18nStore, rec: &ExportRecipe) -> String {
    if let Some(ref title) = rec.title {
        if let Some(num) = title.strip_prefix("Studio Custom ") {
            let pfx = tr_quad(
                i18n,
                "Studio Custom",
                "Studio Custom",
                "自定义配方",
                "自訂配方",
                "カスタムレシピ",
            );
            return format!("{pfx} {num}");
        }
        return title.clone();
    }
    format!(
        "{} · {}",
        localize_export_format_title(i18n, rec.format),
        rec.colour.raw_name()
    )
}

fn localize_print_recipe_name(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "Letter" => tr_quad(i18n, "Letter", "Letter", "美标信纸", "美標信紙", "レター"),
        "8 × 10 in" => tr_quad(
            i18n,
            "8 × 10 in",
            "8 × 10 in",
            "8 × 10 英寸",
            "8 × 10 英吋",
            "8 × 10 in",
        ),
        _ => {
            if let Some(num) = raw.strip_prefix("Sheet ") {
                let pfx = tr_quad(i18n, "Sheet", "Sheet", "印相版式", "印相版式", "シート");
                format!("{pfx} {num}")
            } else {
                raw.to_owned()
            }
        }
    }
}

pub fn localize_print_paper(i18n: &I18nStore, paper: PrintPaper) -> String {
    match paper {
        PrintPaper::A5 => "A5".to_owned(),
        PrintPaper::A4 => "A4".to_owned(),
        PrintPaper::A3 => "A3".to_owned(),
        PrintPaper::A3Plus => "A3+".to_owned(),
        PrintPaper::Letter => tr_quad(i18n, "Letter", "Letter", "美标信纸", "美標信紙", "レター"),
        PrintPaper::Legal => tr_quad(i18n, "Legal", "Legal", "美标法律纸", "美標法律紙", "リーガル"),
        PrintPaper::Tabloid => tr_quad(i18n, "Tabloid", "Tabloid", "小报对开", "小報對開", "タブロイド"),
        PrintPaper::In4x6 => tr_quad(i18n, "4×6 in", "4×6 in", "4×6 英寸", "4×6 英吋", "4×6 in"),
        PrintPaper::In5x7 => tr_quad(i18n, "5×7 in", "5×7 in", "5×7 英寸", "5×7 英吋", "5×7 in"),
        PrintPaper::In8x10 => tr_quad(i18n, "8×10 in", "8×10 in", "8×10 英寸", "8×10 英吋", "8×10 in"),
        PrintPaper::In11x14 => tr_quad(i18n, "11×14 in", "11×14 in", "11×14 英寸", "11×14 英吋", "11×14 in"),
        PrintPaper::In13x19 => tr_quad(i18n, "13×19 in", "13×19 in", "13×19 英寸", "13×19 英吋", "13×19 in"),
        PrintPaper::Custom => tr_quad(i18n, "Custom", "Custom", "自定义尺寸", "自訂尺寸", "カスタム"),
    }
}

fn draw_preview_footer_pill(
    painter: &egui::Painter,
    palette: &StudioPalette,
    container: Rect,
    text: &str,
) {
    let font = ui_font(11.0, Weight::Medium);
    let max_w = (container.width() - 40.0).max(120.0);
    let clipped = elide_text(painter, text, font.clone(), max_w - 24.0);
    let galley = painter.layout_no_wrap(clipped.clone(), font.clone(), Color32::WHITE);
    let pill_r = Rect::from_center_size(
        Pos2::new(container.center().x, container.bottom() - 18.0),
        Vec2::new(galley.size().x + 22.0, 24.0),
    );
    painter.rect_filled(
        pill_r,
        CornerRadius::same(12),
        to_color32(palette.panel).gamma_multiply(0.92),
    );
    painter.rect_stroke(
        pill_r,
        CornerRadius::same(12),
        Stroke::new(1.0, to_color32(palette.rule)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        pill_r.center(),
        Align2::CENTER_CENTER,
        clipped,
        font,
        to_color32(palette.secondary_text),
    );
}

pub fn preview_export_filename(
    recipe: &ExportRecipe,
    file_stem: &str,
    edit: &FrameEdit,
) -> String {
    let sep = recipe.naming.separator.as_str();
    let mut parts = Vec::new();
    for chip in &recipe.naming.chosen {
        match chip {
            NamingChip::OriginalName => parts.push(file_stem.to_owned()),
            NamingChip::Film => parts.push(edit.film_stock.clone()),
            NamingChip::Paper => {
                if edit.digital_intermediate {
                    parts.push("DI".to_owned());
                } else {
                    parts.push(edit.print_stock.clone());
                }
            }
            NamingChip::Date => parts.push("2026-09-28".to_owned()),
        }
    }
    if parts.is_empty() {
        parts.push(file_stem.to_owned());
    }
    format!("{}.{}", parts.join(sep), recipe.format.file_extension())
}
