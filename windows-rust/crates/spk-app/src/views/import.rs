//! Full-Window `ImportScreen` (`Ctrl+Shift+I` — `ImportService.swift`, `MacImportFlow.swift`):
//! - Covers all **24 RAW** (`dng, cr2, cr3, nef, arw, raf, rw2, orf`, etc.) + **12 Raster** extensions
//! - `Copy into Catalog / Capture` vs `Reference in Place` mode + Target Collection (`All Images`,
//!   `Session · Capture`, `Session · Selects`, `Album`)
//! - Default Develop Film & Paper presets + Duplicate filter + automatic RAW optical defaults
//!   (`lensCorrection = true`, `As Shot` WB)
//! - File & recursive Folder native Win32 pickers + visual darkroom contact-card candidate grid.

use std::path::{Path, PathBuf};

use egui::{
    Align2, Color32, CornerRadius, FontFamily, FontId, Margin, Pos2, Rect, Sense, Stroke, Ui, Vec2,
};

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{ColourLabel, FrameEdit, ImageRecord};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, studio_dropdown_pill, studio_inspector_card_frame, studio_menu_item,
    studio_mini_button, studio_pill, studio_text_edit, sync_shared_i18n, tr_quad,
};
use crate::widgets::controls::{choice_chips, segmented_pills, studio_toggle};

pub const SUPPORTED_RAW_EXTS: [&str; 24] = [
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "rw2", "orf", "om1", "pef",
    "iiq", "3fr", "fff", "erw", "srw", "mrw", "dcr", "kdc", "rwl", "mos", "x3f",
];

pub const SUPPORTED_RASTER_EXTS: [&str; 12] = [
    "jpg", "jpeg", "jpe", "png", "tif", "tiff", "heic", "heif", "hif", "avif", "webp", "bmp",
];

/// Returns all 36 supported RAW + Raster extensions (`24 RAW + 12 Raster`) for file pickers & scanners.
pub fn all_supported_import_exts() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(SUPPORTED_RAW_EXTS.len() + SUPPORTED_RASTER_EXTS.len());
    out.extend_from_slice(&SUPPORTED_RAW_EXTS);
    out.extend_from_slice(&SUPPORTED_RASTER_EXTS);
    out
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImportPlacementMode {
    #[default]
    ReferenceInPlace,
    CopyIntoLibrary,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImportTargetCollection {
    #[default]
    AllImages,
    SessionCapture,
    SessionSelects,
    Album,
}

const IMPORT_FILM_PRESETS: [(&str, &str); 10] = [
    ("kodak_portra_400", "Kodak Portra 400"),
    ("kodak_portra_160", "Kodak Portra 160"),
    ("kodak_gold_200", "Kodak Gold 200"),
    ("kodak_ektar_100", "Kodak Ektar 100"),
    ("kodak_tri_x_400", "Kodak Tri-X 400"),
    ("cinestill_800t", "CineStill 800T"),
    ("fujifilm_pro_400h", "Fujifilm Pro 400H"),
    ("fujifilm_velvia_50", "Fujifilm Velvia 50"),
    ("ilford_hp5_plus_400", "Ilford HP5 Plus 400"),
    ("none", "Digital Bypass (No Film)"),
];

const IMPORT_PAPER_PRESETS: [(&str, &str); 5] = [
    ("kodak_portra_endura", "Kodak Portra Endura"),
    ("kodak_supra_endura", "Kodak Supra Endura"),
    ("kodak_2383", "Kodak Vision 2383 Print"),
    ("fujifilm_crystal_archive", "Fujifilm Crystal Archive"),
    ("ilford_multigrade_iv", "Ilford Multigrade IV RC"),
];

#[derive(Clone, Debug)]
pub struct ImportUiState {
    pub source_folder: String,
    pub mode: ImportPlacementMode,
    pub skip_duplicates: bool,
    pub auto_lens_correction: bool,
    pub as_shot_wb: bool,
    pub include_subfolders: bool,
    pub target_collection: ImportTargetCollection,
    pub target_album_name: String,
    pub default_film_stock: String,
    pub default_paper_stock: String,
    pub candidate_filter: String,
    pub hide_duplicates: bool,
    pub staged_files: Vec<(PathBuf, bool)>,
}

impl Default for ImportUiState {
    fn default() -> Self {
        Self {
            source_folder: r"E:\DCIM\100NIKON".to_owned(),
            mode: ImportPlacementMode::ReferenceInPlace,
            skip_duplicates: true,
            auto_lens_correction: true,
            as_shot_wb: true,
            include_subfolders: true,
            target_collection: ImportTargetCollection::AllImages,
            target_album_name: "Roll 01".to_owned(),
            default_film_stock: "kodak_portra_400".to_owned(),
            default_paper_stock: "kodak_portra_endura".to_owned(),
            candidate_filter: String::new(),
            hide_duplicates: false,
            staged_files: vec![
                (PathBuf::from(r"E:\DCIM\100NIKON\_DSC0201.NEF"), true),
                (PathBuf::from(r"E:\DCIM\100NIKON\_DSC0204.NEF"), true),
                (PathBuf::from(r"E:\DCIM\100NIKON\_DSC0209.DNG"), true),
            ],
        }
    }
}

impl ImportUiState {
    /// Applies the import workflow's configured film/paper stocks and optical defaults onto `edit`.
    pub fn apply_import_defaults(&self, edit: &mut FrameEdit) {
        if self.default_film_stock == "none" {
            edit.set_applies_film(false);
        } else {
            edit.set_applies_film(true);
            edit.film_stock = self.default_film_stock.clone();
            edit.print_stock = self.default_paper_stock.clone();
        }
        edit.decode.lens_correction = self.auto_lens_correction;
        edit.decode.temperature_as_shot = self.as_shot_wb;
        edit.decode.tint_as_shot = self.as_shot_wb;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImportScreenEvent { None, Cancel, Commit }

pub fn show_import_screen(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ImportUiState,
    records: &[ImageRecord],
) -> ImportScreenEvent {
    sync_shared_i18n(i18n);
    let mut event = ImportScreenEvent::None;

    let mut duplicate_count = 0usize;
    let mut ready_count = 0usize;
    for (p, on) in &state.staged_files {
        let is_dup = state.skip_duplicates && is_record_duplicate(p, records);
        if is_dup {
            duplicate_count += 1;
        } else if *on {
            ready_count += 1;
        }
    }

    // 1. Top Studio Header Bar
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .stroke(Stroke::new(1.0, to_color32(palette.rule)))
        .inner_margin(Margin::symmetric(14, 7))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                let back_lbl = format!(
                    "← {} (Esc)",
                    tr_quad(i18n, "Cancel", "Cancel", "取消", "取消", "キャンセル")
                );
                if studio_pill(ui, palette, "imp_cancel_btn", &back_lbl, false, false, true)
                    .clicked()
                {
                    event = ImportScreenEvent::Cancel;
                }
                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new(tr_quad(
                        i18n,
                        "Import Photographs",
                        "Import Photographs",
                        "导入照片",
                        "匯入照片",
                        "写真を読み込む",
                    ))
                    .size(14.0)
                    .strong()
                    .color(to_color32(palette.text)),
                );
                let fmt_badge = format!(
                    "{} RAW · {} {}",
                    SUPPORTED_RAW_EXTS.len(),
                    SUPPORTED_RASTER_EXTS.len(),
                    tr_quad(i18n, "Raster", "Raster", "光栅格式", "點陣格式", "ラスター")
                );
                ui.label(
                    egui::RichText::new(fmt_badge)
                        .font(ui_font(11.0, Weight::Semibold))
                        .color(to_color32(palette.dim)),
                );
                if duplicate_count > 0 {
                    ui.label(
                        egui::RichText::new(format!(
                            "· {duplicate_count} {}",
                            tr_quad(
                                i18n,
                                "duplicates skipped",
                                "duplicates skipped",
                                "张重复已跳过",
                                "張重複已略過",
                                "件の重複をスキップ"
                            )
                        ))
                        .size(11.5)
                        .color(to_color32(palette.accent)),
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let cta_lbl = format!(
                        "{} ({ready_count})",
                        tr_quad(i18n, "Import", "Import", "导入", "匯入", "読み込む")
                    );
                    if studio_pill(
                        ui,
                        palette,
                        "imp_commit_cta",
                        &cta_lbl,
                        false,
                        true,
                        ready_count > 0,
                    )
                    .clicked()
                    {
                        event = ImportScreenEvent::Commit;
                    }
                });
            });
        });

    // 2. Two-Column Split (`396 px` Left Inspector Column | Right Candidate Contact Grid)
    let body_rect = ui.available_rect_before_wrap();
    let left_w = 396.0f32.min(body_rect.width() * 0.45);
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

    // Left Column: Source, Destination Collection, & Develop Optical Defaults
    let mut l_ui = ui.new_child(egui::UiBuilder::new().max_rect(left_rect));
    egui::Frame::new()
        .fill(to_color32(palette.panel))
        .inner_margin(Margin::same(12))
        .show(&mut l_ui, |ui| {
            ui.set_min_size(left_rect.size() - Vec2::splat(24.0));
            egui::ScrollArea::vertical()
                .id_salt("imp_left_scroll")
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;

                    // Card A: Source & Folder Scanner
                    studio_inspector_card_frame(palette).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            egui::RichText::new(tr_quad(
                                i18n,
                                "Source",
                                "Source & Folder Scanner",
                                "导入来源与目录扫描",
                                "匯入來源與目錄掃描",
                                "読み込み元とフォルダスキャン",
                            ))
                            .size(12.5)
                            .strong()
                            .color(to_color32(palette.text)),
                        );
                        ui.add_space(4.0);
                        let _ = studio_text_edit(
                            ui,
                            palette,
                            &mut state.source_folder,
                            r"E:\DCIM\100NIKON",
                            ui.available_width(),
                            true,
                        );
                        ui.add_space(4.0);
                        ui.horizontal_wrapped(|ui| {
                            let add_lbl = tr_quad(
                                i18n,
                                "Add Files…",
                                "Add Files…",
                                "添加照片…",
                                "加入檔案…",
                                "ファイルを追加…",
                            );
                            if studio_pill(ui, palette, "imp_add_files", &add_lbl, false, false, true)
                                .clicked()
                            {
                                let all_exts = all_supported_import_exts();
                                let flt_all = tr_quad(
                                    i18n,
                                    "All Photographs (RAW & Raster)",
                                    "All Photographs (RAW & Raster)",
                                    "全部支持照片 (RAW 与位图)",
                                    "全部支援照片 (RAW 與點陣圖)",
                                    "すべての写真 (RAW / ラスター)",
                                );
                                let flt_raw = tr_quad(
                                    i18n,
                                    "Camera RAW (24 formats)",
                                    "Camera RAW (24 formats)",
                                    "相机原始格式 RAW (24 种格式)",
                                    "相機原始格式 RAW (24 種格式)",
                                    "カメラ RAW (24 形式)",
                                );
                                let flt_ras = tr_quad(
                                    i18n,
                                    "Raster Images (12 formats)",
                                    "Raster Images (12 formats)",
                                    "光栅位图格式 (12 种格式)",
                                    "點陣影像格式 (12 種格式)",
                                    "ラスター画像 (12 形式)",
                                );
                                if let Some(files) = rfd::FileDialog::new()
                                    .add_filter(&flt_all, &all_exts)
                                    .add_filter(&flt_raw, &SUPPORTED_RAW_EXTS)
                                    .add_filter(&flt_ras, &SUPPORTED_RASTER_EXTS)
                                    .pick_files()
                                {
                                    for f in files {
                                        push_unique_staged(&mut state.staged_files, f);
                                    }
                                }
                            }
                            let scan_lbl = tr_quad(
                                i18n,
                                "Scan Folder…",
                                "Scan Folder…",
                                "扫描文件夹…",
                                "掃描資料夾…",
                                "フォルダをスキャン…",
                            );
                            if studio_pill(
                                ui,
                                palette,
                                "imp_scan_folder",
                                &scan_lbl,
                                false,
                                false,
                                true,
                            )
                            .clicked()
                            {
                                if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                    state.source_folder = dir.display().to_string();
                                    state.staged_files.clear();
                                    scan_folder_into_staged(
                                        &dir,
                                        state.include_subfolders,
                                        0,
                                        &mut state.staged_files,
                                    );
                                }
                            }
                            let rescan_lbl = tr_quad(
                                i18n,
                                "Rescan",
                                "Rescan",
                                "重新扫描",
                                "重新掃描",
                                "再スキャン",
                            );
                            let src_path = PathBuf::from(state.source_folder.trim());
                            if studio_mini_button(ui, palette, &rescan_lbl, src_path.is_dir())
                                .clicked()
                            {
                                state.staged_files.clear();
                                scan_folder_into_staged(
                                    &src_path,
                                    state.include_subfolders,
                                    0,
                                    &mut state.staged_files,
                                );
                            }
                        });

                        ui.add_space(4.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(tr_quad(
                                    i18n,
                                    "Include Subfolders",
                                    "Include Subfolders",
                                    "包含子文件夹",
                                    "包含子資料夾",
                                    "サブフォルダを含める",
                                ))
                                .size(12.0)
                                .color(to_color32(palette.text)),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    studio_toggle(ui, palette, &mut state.include_subfolders);
                                },
                            );
                        });
                    });

                    // Card B: Destination & Target Collection (`Import To`)
                    studio_inspector_card_frame(palette).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            egui::RichText::new(tr_quad(
                                i18n,
                                "Import To",
                                "Destination & Collection",
                                "导入位置与目标集合",
                                "匯入位置與目標集合",
                                "保存先とコレクション",
                            ))
                            .size(12.5)
                            .strong()
                            .color(to_color32(palette.text)),
                        );
                        ui.add_space(4.0);

                        let ref_lbl = tr_quad(
                            i18n,
                            "Reference in Place",
                            "Reference in Place",
                            "原位引用",
                            "原位參照",
                            "元の場所を参照",
                        );
                        let copy_lbl = tr_quad(
                            i18n,
                            "Copy into Catalog",
                            "Copy into Catalog / Capture",
                            "拷贝至图库目录",
                            "拷貝至圖庫目錄",
                            "カタログへコピー",
                        );
                        segmented_pills(
                            ui,
                            palette,
                            "imp_place_mode",
                            &mut state.mode,
                            &[
                                (ImportPlacementMode::ReferenceInPlace, &ref_lbl),
                                (ImportPlacementMode::CopyIntoLibrary, &copy_lbl),
                            ],
                            None,
                            25.0,
                        );

                        ui.add_space(6.0);
                        ui.label(
                            egui::RichText::new(tr_quad(
                                i18n,
                                "Target Collection",
                                "Target Collection",
                                "目标相册 / 会话集合",
                                "目標相簿 / 工作階段集合",
                                "ターゲットコレクション",
                            ))
                            .size(11.5)
                            .color(to_color32(palette.secondary_text)),
                        );
                        let col_all = tr_quad(
                            i18n,
                            "All Images",
                            "All Images",
                            "全部照片",
                            "全部影像",
                            "すべての画像",
                        );
                        let col_cap = tr_quad(
                            i18n,
                            "Capture",
                            "Capture",
                            "拍摄目录",
                            "拍攝目錄",
                            "キャプチャ",
                        );
                        let col_sel = tr_quad(
                            i18n,
                            "Selects",
                            "Selects",
                            "精选目录",
                            "精選目錄",
                            "セレクト",
                        );
                        let col_alb = tr_quad(
                            i18n,
                            "Album",
                            "Album",
                            "新建相册",
                            "新建相簿",
                            "アルバム",
                        );
                        choice_chips(
                            ui,
                            palette,
                            "imp_target_col",
                            &mut state.target_collection,
                            &[
                                (ImportTargetCollection::AllImages, &col_all),
                                (ImportTargetCollection::SessionCapture, &col_cap),
                                (ImportTargetCollection::SessionSelects, &col_sel),
                                (ImportTargetCollection::Album, &col_alb),
                            ],
                        );
                        if state.target_collection == ImportTargetCollection::Album {
                            ui.add_space(4.0);
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(tr_quad(
                                        i18n,
                                        "Album Name",
                                        "Album Name",
                                        "相册名称",
                                        "相簿名稱",
                                        "アルバム名",
                                    ))
                                    .size(11.5)
                                    .color(to_color32(palette.secondary_text)),
                                );
                                let _ = studio_text_edit(
                                    ui,
                                    palette,
                                    &mut state.target_album_name,
                                    "Roll 01",
                                    ui.available_width().max(90.0),
                                    false,
                                );
                            });
                        }
                    });

                    // Card C: Develop Preset & Optical Defaults
                    studio_inspector_card_frame(palette).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(
                            egui::RichText::new(tr_quad(
                                i18n,
                                "Develop the import with",
                                "Develop & Optical Defaults",
                                "暗房预设与光学默认项",
                                "暗房預設與光學預設項",
                                "現像プリセットと光学初期設定",
                            ))
                            .size(12.5)
                            .strong()
                            .color(to_color32(palette.text)),
                        );
                        ui.add_space(4.0);

                        let localize_film_opt = |id: &str, raw_lbl: &str| -> String {
                            if id == "none" {
                                tr_quad(
                                    i18n,
                                    "Digital Bypass (No Film)",
                                    "Digital Bypass (No Film)",
                                    "数码直通（不启用胶片）",
                                    "數位直通（不啟用軟片）",
                                    "デジタルバイパス（フィルムなし）",
                                )
                            } else {
                                raw_lbl.to_owned()
                            }
                        };
                        let film_disp = IMPORT_FILM_PRESETS
                            .iter()
                            .find(|(id, _)| *id == state.default_film_stock)
                            .map(|(id, n)| localize_film_opt(id, n))
                            .unwrap_or_else(|| "Kodak Portra 400".to_owned());
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(tr_quad(
                                    i18n, "Film", "Film", "胶片", "底片", "フィルム",
                                ))
                                .size(12.0)
                                .color(to_color32(palette.secondary_text)),
                            );
                            let dd_w = (ui.available_width() - 4.0).max(120.0);
                            studio_dropdown_pill(
                                ui,
                                palette,
                                "imp_def_film",
                                &film_disp,
                                dd_w,
                                |ui| {
                                    for (id, label) in IMPORT_FILM_PRESETS {
                                        let item_lbl = localize_film_opt(id, label);
                                        if studio_menu_item(
                                            ui,
                                            palette,
                                            &item_lbl,
                                            state.default_film_stock == id,
                                            true,
                                        )
                                        .clicked()
                                        {
                                            state.default_film_stock = id.to_owned();
                                            ui.close();
                                        }
                                    }
                                },
                            );
                        });

                        if state.default_film_stock != "none" {
                            let paper_disp = IMPORT_PAPER_PRESETS
                                .iter()
                                .find(|(id, _)| *id == state.default_paper_stock)
                                .map(|(_, n)| *n)
                                .unwrap_or("Kodak Portra Endura");
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(tr_quad(
                                        i18n, "Paper", "Paper", "相纸", "相紙", "印画紙",
                                    ))
                                    .size(12.0)
                                    .color(to_color32(palette.secondary_text)),
                                );
                                let dd_w = (ui.available_width() - 4.0).max(120.0);
                                studio_dropdown_pill(
                                    ui,
                                    palette,
                                    "imp_def_paper",
                                    paper_disp,
                                    dd_w,
                                    |ui| {
                                        for (id, label) in IMPORT_PAPER_PRESETS {
                                            if studio_menu_item(
                                                ui,
                                                palette,
                                                label,
                                                state.default_paper_stock == id,
                                                true,
                                            )
                                            .clicked()
                                            {
                                                state.default_paper_stock = id.to_owned();
                                                ui.close();
                                            }
                                        }
                                    },
                                );
                            });
                        }

                        ui.add_space(6.0);
                        for (lbl, flag) in [
                            (
                                tr_quad(
                                    i18n,
                                    "Exclude Duplicates",
                                    "Exclude suspected duplicates",
                                    "自动排除重复照片",
                                    "自動排除重複照片",
                                    "重複する写真を除外",
                                ),
                                &mut state.skip_duplicates,
                            ),
                            (
                                tr_quad(
                                    i18n,
                                    "Lens Correction",
                                    "Auto RAW Lens Correction (.lcp)",
                                    "自动开启 RAW 镜头校正 (.lcp)",
                                    "自動開啟 RAW 鏡頭校正 (.lcp)",
                                    "RAW レンズ補正を自動有効化 (.lcp)",
                                ),
                                &mut state.auto_lens_correction,
                            ),
                            (
                                tr_quad(
                                    i18n,
                                    "As Shot",
                                    "Camera As-Shot White Balance",
                                    "使用相机拍摄白平衡",
                                    "使用相機拍攝白平衡",
                                    "撮影時のホワイトバランスを使用",
                                ),
                                &mut state.as_shot_wb,
                            ),
                        ] {
                            ui.horizontal(|ui| {
                                let w = (ui.available_width() - 46.0).max(80.0);
                                let clipped = elide_text(
                                    ui.painter(),
                                    &lbl,
                                    FontId::new(12.0, FontFamily::Proportional),
                                    w,
                                );
                                ui.label(
                                    egui::RichText::new(clipped)
                                        .size(12.0)
                                        .color(to_color32(palette.text)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        studio_toggle(ui, palette, flag);
                                    },
                                );
                            });
                        }
                    });
                });
        });

    // Right Column: Visual Candidate Contact Cards + Deduplication Badges
    let mut r_ui = ui.new_child(egui::UiBuilder::new().max_rect(right_rect));
    egui::Frame::new()
        .fill(to_color32(palette.background))
        .inner_margin(Margin::same(14))
        .show(&mut r_ui, |ui| {
            ui.set_min_size(right_rect.size() - Vec2::splat(28.0));

            // Candidate Toolbar
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{} ({})",
                        tr_quad(
                            i18n,
                            "Candidates",
                            "Staged Candidates",
                            "待导入候选照片",
                            "待匯入候選照片",
                            "読み込み候補",
                        ),
                        state.staged_files.len()
                    ))
                    .size(13.0)
                    .strong()
                    .color(to_color32(palette.text)),
                );

                ui.add_space(6.0);
                let hint = tr_quad(
                    i18n,
                    "Filter",
                    "Filter filename…",
                    "筛选文件名…",
                    "篩選檔名…",
                    "ファイル名で絞り込み…",
                );
                let _ = studio_text_edit(
                    ui,
                    palette,
                    &mut state.candidate_filter,
                    &hint,
                    168.0,
                    false,
                );

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let none_lbl = tr_quad(
                        i18n,
                        "Select None",
                        "Select None",
                        "全不选",
                        "全不選",
                        "選択解除",
                    );
                    if studio_mini_button(ui, palette, &none_lbl, !state.staged_files.is_empty())
                        .clicked()
                    {
                        for (_, on) in &mut state.staged_files {
                            *on = false;
                        }
                    }
                    let all_lbl = tr_quad(
                        i18n,
                        "Select All",
                        "Select All",
                        "全选新照片",
                        "全選新照片",
                        "すべて選択",
                    );
                    if studio_mini_button(ui, palette, &all_lbl, !state.staged_files.is_empty())
                        .clicked()
                    {
                        for (p, on) in &mut state.staged_files {
                            let dup = state.skip_duplicates && is_record_duplicate(p, records);
                            *on = !dup;
                        }
                    }
                    let hide_dup_lbl = tr_quad(
                        i18n,
                        "Hide Duplicates",
                        "Hide Duplicates",
                        "隐藏重复项",
                        "隱藏重複項",
                        "重複を隠す",
                    );
                    if studio_pill(
                        ui,
                        palette,
                        "imp_hide_dups",
                        &hide_dup_lbl,
                        state.hide_duplicates,
                        false,
                        duplicate_count > 0 || state.hide_duplicates,
                    )
                    .clicked()
                    {
                        state.hide_duplicates = !state.hide_duplicates;
                    }
                });
            });

            ui.add_space(8.0);

            let needle = state.candidate_filter.trim().to_ascii_lowercase();
            let visible_indices: Vec<usize> = state
                .staged_files
                .iter()
                .enumerate()
                .filter(|(_, (p, _))| {
                    let is_dup = state.skip_duplicates && is_record_duplicate(p, records);
                    if state.hide_duplicates && is_dup {
                        return false;
                    }
                    if needle.is_empty() {
                        return true;
                    }
                    p.display()
                        .to_string()
                        .to_ascii_lowercase()
                        .contains(&needle)
                })
                .map(|(idx, _)| idx)
                .collect();

            if visible_indices.is_empty() {
                let empty_rect = ui.available_rect_before_wrap();
                ui.painter().text(
                    empty_rect.center(),
                    Align2::CENTER_CENTER,
                    tr_quad(
                        i18n,
                        "No Photographs Found",
                        "No matching photographs staged for import.",
                        "当前没有匹配的待导入照片。",
                        "目前沒有符合的待匯入照片。",
                        "一致する読み込み候補の写真がありません。",
                    ),
                    FontId::new(13.0, FontFamily::Proportional),
                    to_color32(palette.dim),
                );
            } else {
                egui::ScrollArea::vertical()
                    .id_salt("imp_cand_grid_scroll")
                    .show(ui, |ui| {
                        let avail_w = ui.available_width().max(240.0);
                        let cols = ((avail_w / 235.0).floor() as usize).clamp(1, 4);
                        let gap = 10.0;
                        let card_w = ((avail_w - gap * ((cols - 1) as f32)) / (cols as f32)).max(180.0);
                        let card_h = 136.0;

                        for chunk in visible_indices.chunks(cols) {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = gap;
                                for &idx in chunk {
                                    let (ref path, ref mut ticked) = state.staged_files[idx];
                                    let is_dup =
                                        state.skip_duplicates && is_record_duplicate(path, records);
                                    draw_candidate_contact_card(
                                        ui,
                                        palette,
                                        i18n,
                                        idx,
                                        path,
                                        ticked,
                                        is_dup,
                                        Vec2::new(card_w, card_h),
                                    );
                                }
                            });
                            ui.add_space(gap);
                        }
                    });
            }
        });

    event
}

#[allow(clippy::too_many_arguments)]
fn draw_candidate_contact_card(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    idx: usize,
    path: &Path,
    ticked: &mut bool,
    is_dup: bool,
    size: Vec2,
) {
    let (rect, resp) = ui.allocate_exact_size(
        size,
        if is_dup { Sense::hover() } else { Sense::click() },
    );
    let _ = ui.make_persistent_id(("imp_cand_card", idx));
    if !is_dup && resp.clicked() {
        *ticked = !*ticked;
    }

    let active = *ticked && !is_dup;
    let alpha = if is_dup { 0.52 } else { 1.0 };
    let bg = if active {
        to_color32(palette.card)
    } else if !is_dup && resp.hovered() {
        to_color32(palette.plot).gamma_multiply(1.15)
    } else {
        to_color32(palette.plot)
    };
    ui.painter()
        .rect_filled(rect, CornerRadius::same(8), bg.gamma_multiply(alpha));

    if active {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(2.0, to_color32(palette.selection_frame)),
            egui::StrokeKind::Inside,
        );
    } else {
        ui.painter().rect_stroke(
            rect,
            CornerRadius::same(8),
            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.65 * alpha)),
            egui::StrokeKind::Inside,
        );
    }

    // Top preview frame (`82 px` tall darkroom contact preview)
    let thumb_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
        Pos2::new(rect.right() - 8.0, rect.top() + 88.0),
    );
    paint_procedural_film_preview(ui.painter(), thumb_rect, path, alpha);

    // Format pill (`NEF · RAW` or `PNG · RASTER`)
    let ext_upper = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("RAW")
        .to_ascii_uppercase();
    let is_raw = SUPPORTED_RAW_EXTS
        .iter()
        .any(|e| e.eq_ignore_ascii_case(&ext_upper));
    let badge_txt = if is_raw {
        format!("{ext_upper} · RAW")
    } else {
        ext_upper
    };
    let badge_w = (badge_txt.len() as f32 * 6.5 + 12.0).max(38.0);
    let badge_rect = Rect::from_min_size(
        Pos2::new(thumb_rect.left() + 6.0, thumb_rect.top() + 6.0),
        Vec2::new(badge_w, 17.0),
    );
    ui.painter().rect_filled(
        badge_rect,
        CornerRadius::same(4),
        Color32::from_black_alpha((175.0 * alpha) as u8),
    );
    ui.painter().text(
        badge_rect.center(),
        Align2::CENTER_CENTER,
        badge_txt,
        ui_font(10.0, Weight::Semibold),
        if is_raw {
            to_color32(palette.accent).gamma_multiply(alpha)
        } else {
            Color32::WHITE.gamma_multiply(alpha)
        },
    );

    // Top-right selection check circle OR Duplicate pill
    if is_dup {
        let dup_lbl = tr_quad(
            i18n,
            "Already in Library",
            "Already in Library",
            "已在图库中",
            "已在圖庫中",
            "ライブラリ登録済",
        );
        let dw = (dup_lbl.chars().count() as f32 * 10.5 + 14.0).min(thumb_rect.width() - 56.0);
        let d_rect = Rect::from_min_size(
            Pos2::new(thumb_rect.right() - dw - 6.0, thumb_rect.top() + 6.0),
            Vec2::new(dw, 18.0),
        );
        ui.painter().rect_filled(
            d_rect,
            CornerRadius::same(4),
            Color32::from_black_alpha(195),
        );
        ui.painter().text(
            d_rect.center(),
            Align2::CENTER_CENTER,
            dup_lbl,
            FontId::new(10.0, FontFamily::Proportional),
            to_color32(palette.accent),
        );
    } else {
        let chk_center = Pos2::new(thumb_rect.right() - 14.0, thumb_rect.top() + 14.0);
        if active {
            ui.painter()
                .circle_filled(chk_center, 8.5, to_color32(palette.selection));
            let s = Stroke::new(1.8, to_color32(palette.on_selection));
            ui.painter().line_segment(
                [
                    Pos2::new(chk_center.x - 3.8, chk_center.y + 0.2),
                    Pos2::new(chk_center.x - 1.0, chk_center.y + 3.2),
                ],
                s,
            );
            ui.painter().line_segment(
                [
                    Pos2::new(chk_center.x - 1.0, chk_center.y + 3.2),
                    Pos2::new(chk_center.x + 4.2, chk_center.y - 3.0),
                ],
                s,
            );
        } else {
            ui.painter()
                .circle_filled(chk_center, 8.5, Color32::from_black_alpha(140));
            ui.painter().circle_stroke(
                chk_center,
                8.5,
                Stroke::new(1.2, Color32::from_white_alpha(170)),
            );
        }
    }

    // Bottom filename + parent directory subtitle (NEVER truncated roughly; glyph-elided cleanly!)
    let fallback_photo =
        tr_quad(i18n, "Photograph", "Photograph", "照片", "照片", "写真");
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&fallback_photo);
    let dir_str = path
        .parent()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    let text_max_w = (rect.width() - 18.0).max(40.0);
    let f_font = FontId::new(11.5, FontFamily::Proportional);
    let d_font = FontId::new(10.0, FontFamily::Monospace);
    let fname_elided = elide_text(ui.painter(), fname, f_font.clone(), text_max_w);
    let dir_elided = elide_text(ui.painter(), &dir_str, d_font.clone(), text_max_w);

    ui.painter().text(
        Pos2::new(rect.left() + 9.0, thumb_rect.bottom() + 13.0),
        Align2::LEFT_CENTER,
        fname_elided,
        f_font,
        to_color32(palette.text).gamma_multiply(alpha),
    );
    ui.painter().text(
        Pos2::new(rect.left() + 9.0, thumb_rect.bottom() + 30.0),
        Align2::LEFT_CENTER,
        dir_elided,
        d_font,
        to_color32(palette.dim).gamma_multiply(alpha),
    );
}

fn paint_procedural_film_preview(painter: &egui::Painter, rect: Rect, path: &Path, alpha: f32) {
    let mut hash: u32 = 2166136261;
    for b in path.to_string_lossy().bytes() {
        hash = (hash ^ (b as u32)).wrapping_mul(16777619);
    }
    let palette_pairs: [([u8; 3], [u8; 3]); 6] = [
        ([0x2B, 0x3C, 0x52], [0xC9, 0x8A, 0x55]),
        ([0x1E, 0x3A, 0x3A], [0x78, 0xA8, 0x90]),
        ([0x3A, 0x28, 0x3D], [0xD4, 0x7A, 0x6A]),
        ([0x29, 0x33, 0x26], [0xB9, 0xA4, 0x6B]),
        ([0x26, 0x2A, 0x34], [0x8E, 0x9B, 0xAE]),
        ([0x3D, 0x2D, 0x22], [0xE0, 0xA9, 0x6D]),
    ];
    let (sky, glow) = palette_pairs[(hash as usize) % palette_pairs.len()];

    // Rebate surround
    painter.rect_filled(
        rect,
        CornerRadius::same(5),
        Color32::from_rgb(0x13, 0x14, 0x17).gamma_multiply(alpha),
    );
    let inner = rect.shrink2(Vec2::new(6.0, 8.0));
    let bands = 6usize;
    for i in 0..bands {
        let t0 = (i as f32) / (bands as f32);
        let t1 = ((i + 1) as f32) / (bands as f32);
        let mix = (i as f32) / ((bands - 1) as f32);
        let c = Color32::from_rgb(
            (sky[0] as f32 + (glow[0] as f32 - sky[0] as f32) * mix) as u8,
            (sky[1] as f32 + (glow[1] as f32 - sky[1] as f32) * mix) as u8,
            (sky[2] as f32 + (glow[2] as f32 - sky[2] as f32) * mix) as u8,
        )
        .gamma_multiply(alpha);
        painter.rect_filled(
            Rect::from_min_max(
                Pos2::new(inner.left(), inner.top() + inner.height() * t0),
                Pos2::new(inner.right(), inner.top() + inner.height() * t1 + 0.5),
            ),
            CornerRadius::ZERO,
            c,
        );
    }

    // Subtle film sprocket ticks along top & bottom rebate
    let holes = ((rect.width() / 18.0).floor() as usize).clamp(4, 16);
    let step = (rect.width() - 16.0) / (holes as f32);
    for h in 0..holes {
        let x = rect.left() + 10.0 + (h as f32) * step;
        for y in [rect.top() + 3.0, rect.bottom() - 5.5] {
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(x, y), Vec2::new(5.5, 2.5)),
                CornerRadius::same(1),
                Color32::from_white_alpha((42.0 * alpha) as u8),
            );
        }
    }
}

fn is_record_duplicate(path: &Path, records: &[ImageRecord]) -> bool {
    let disp = path.display().to_string();
    let cand_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    records.iter().any(|r| {
        r.path.eq_ignore_ascii_case(&disp)
            || (!cand_name.is_empty() && r.file_name.eq_ignore_ascii_case(cand_name))
    })
}

fn push_unique_staged(staged: &mut Vec<(PathBuf, bool)>, path: PathBuf) {
    let p_str = path.display().to_string();
    if !staged
        .iter()
        .any(|(existing, _)| existing.display().to_string().eq_ignore_ascii_case(&p_str))
    {
        staged.push((path, true));
    }
}

pub fn commit_staged_imports(state: &ImportUiState, records: &mut Vec<ImageRecord>) {
    let source_tag = match state.target_collection {
        ImportTargetCollection::AllImages => "src-spk-catalog".to_owned(),
        ImportTargetCollection::SessionCapture => "src-spk-session-capture".to_owned(),
        ImportTargetCollection::SessionSelects => "src-spk-session-selects".to_owned(),
        ImportTargetCollection::Album => {
            let trimmed = state.target_album_name.trim();
            if trimmed.is_empty() {
                "src-spk-catalog".to_owned()
            } else {
                format!("src-spk-album-{trimmed}")
            }
        }
    };

    for (path, on) in &state.staged_files {
        if !*on {
            continue;
        }
        if state.skip_duplicates && is_record_duplicate(path, records) {
            continue;
        }
        let p_str = path.display().to_string();
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("Imported.DNG")
            .to_owned();
        let is_raw = path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| SUPPORTED_RAW_EXTS.iter().any(|r| r.eq_ignore_ascii_case(ext)));
        let paper = if state.default_film_stock == "none" {
            None
        } else {
            Some(state.default_paper_stock.clone())
        };
        records.push(ImageRecord {
            id: format!("imp-{}", records.len() + 1),
            source_id: source_tag.clone(),
            variant_index: 1,
            file_name: fname,
            path: p_str,
            rating: 0,
            color_label: ColourLabel::None,
            capture_time_iso: Some("2026-10-01T12:00:00Z".to_owned()),
            camera_model: Some(
                if is_raw {
                    "Imported RAW"
                } else {
                    "Imported Raster"
                }
                .to_owned(),
            ),
            lens_model: None,
            trashed: false,
            offline: false,
            film_stock: state.default_film_stock.clone(),
            paper_stock: paper,
        });
    }
}

fn scan_folder_into_staged(
    dir: &Path,
    recursive: bool,
    depth: usize,
    out: &mut Vec<(PathBuf, bool)>,
) {
    if depth > 6 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut subdirs = Vec::new();
    let mut files = Vec::new();
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            if recursive {
                subdirs.push(p);
            }
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            let low = ext.to_ascii_lowercase();
            if SUPPORTED_RAW_EXTS.contains(&low.as_str())
                || SUPPORTED_RASTER_EXTS.contains(&low.as_str())
            {
                files.push(p);
            }
        }
    }
    files.sort();
    subdirs.sort();
    for f in files {
        push_unique_staged(out, f);
    }
    for sub in subdirs {
        scan_folder_into_staged(&sub, recursive, depth + 1, out);
    }
}
