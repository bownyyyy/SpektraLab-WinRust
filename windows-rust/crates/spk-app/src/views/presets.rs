//! `PresetAndLutSheet` (`Ctrl+Shift+C` — `SettingsClipboard.swift`, `PresetSheet.swift`):
//! - Tab 1: **`Copy Settings`** (`SettingsGroupPicker` over all 19 `ClipboardGroup::OFFERED` groups,
//!   real tri-state indeterminate `−` checkboxes on `Decode` & `Darkroom` parent groups, and the
//!   localized mandatory note **`"Mask layers are not copied."`**)
//! - Tab 2: **`Saved Combinations`** (multi-group Film+Paper+Settings recipes + Filter + Rename/Delete/Undo)
//! - Tab 3: **`Managed .cube LUTs`** (`CubeLutData` `"SPKLUT01"` shelf with `sRGB / Display P3 / Rec.709`
//!   input encoding selector + validation error banner)
//! - Includes `apply_partial_clipboard(...)` so `Ctrl+C` / `Ctrl+V` copies & pastes ONLY the ticked
//!   groups while strictly leaving target `masks` and `crop` geometry untouched!

use std::collections::BTreeSet;

use egui::{Color32, CornerRadius, FontFamily, FontId, Margin, Sense, Stroke, Ui, Vec2};

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    ClipboardGroup, CubeLutData, FrameEdit, LutEncoding, MASK_LAYERS_NOT_COPIED_NOTE,
};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, studio_check_row, studio_inspector_card_frame, studio_mini_button, studio_pill,
    studio_text_edit, sync_shared_i18n, tr_clean, tr_quad,
};
use crate::widgets::controls::{choice_chips, segmented_pills};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PresetSheetTab {
    #[default]
    CopySettings,
    Combinations,
    ManagedLuts,
}

#[derive(Clone, Debug)]
pub struct SavedCombination {
    pub name: String,
    pub snapshot: FrameEdit,
    pub groups: BTreeSet<ClipboardGroup>,
}

#[derive(Clone, Debug)]
pub struct ClipboardAndPresetsState {
    pub tab: PresetSheetTab,
    pub selected_groups: BTreeSet<ClipboardGroup>,
    pub copied_edit: Option<FrameEdit>,
    pub combinations: Vec<SavedCombination>,
    pub new_combination_name: String,
    pub combination_filter: String,
    pub deleted_combination_undo: Option<SavedCombination>,
    pub renaming_combination: Option<(usize, String)>,
    pub lut_import_encoding: LutEncoding,
    pub last_lut_error: Option<String>,
}

impl Default for ClipboardAndPresetsState {
    fn default() -> Self {
        let mut c1 = FrameEdit::default();
        c1.film_stock = "kodak_portra_400".to_owned();
        c1.print_stock = "kodak_portra_endura".to_owned();
        c1.exposure_compensation_ev = 0.3;

        let mut c2 = FrameEdit::default();
        c2.film_stock = "cinestill_800t".to_owned();
        c2.print_stock = "kodak_2383".to_owned();
        c2.effects.antihalation_removed = true;

        Self {
            tab: PresetSheetTab::CopySettings,
            selected_groups: ClipboardGroup::default_selection(),
            copied_edit: None,
            combinations: vec![
                SavedCombination {
                    name: "Portra 400 +0.3 Warm".to_owned(),
                    snapshot: c1,
                    groups: ClipboardGroup::default_selection(),
                },
                SavedCombination {
                    name: "CineStill 800T Night Neon".to_owned(),
                    snapshot: c2,
                    groups: ClipboardGroup::default_selection(),
                },
            ],
            new_combination_name: String::new(),
            combination_filter: String::new(),
            deleted_combination_undo: None,
            renaming_combination: None,
            lut_import_encoding: LutEncoding::SRgb,
            last_lut_error: None,
        }
    }
}

pub enum PresetSheetEvent {
    None,
    Close,
    CopyChosenNow,
    ApplyCombination(usize),
}

pub fn show_preset_and_lut_sheet(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ClipboardAndPresetsState,
    current_edit: &FrameEdit,
    managed_luts: &mut Vec<(String, CubeLutData)>,
) -> PresetSheetEvent {
    sync_shared_i18n(i18n);
    let mut ev = PresetSheetEvent::None;

    ui.vertical_centered(|ui| {
        ui.add_space(16.0);
        let modal_w = (ui.available_width() - 36.0).clamp(540.0, 790.0);
        egui::Frame::new()
            .fill(to_color32(palette.panel))
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0, to_color32(palette.rule)))
            .inner_margin(Margin::same(18))
            .show(ui, |ui| {
                ui.set_max_width(modal_w);

                // Top Tab Switcher + `Close (Esc)` Pill
                ui.horizontal(|ui| {
                    let t_copy = tr_quad(
                        i18n,
                        "Copy Settings",
                        "Copy Settings",
                        "拷贝设置组",
                        "拷貝設定組",
                        "設定をコピー",
                    );
                    let t_comb = tr_quad(
                        i18n,
                        "Combinations",
                        "Combinations",
                        "暗房预设组合",
                        "暗房預設組合",
                        "プリセット組み合わせ",
                    );
                    let t_luts = tr_quad(
                        i18n,
                        "Managed LUTs",
                        "Managed .cube LUTs",
                        "3D LUT 库",
                        "3D LUT 庫",
                        "管理 3D LUT",
                    );
                    segmented_pills(
                        ui,
                        palette,
                        "preset_sheet_tabs",
                        &mut state.tab,
                        &[
                            (PresetSheetTab::CopySettings, &t_copy),
                            (PresetSheetTab::Combinations, &t_comb),
                            (PresetSheetTab::ManagedLuts, &t_luts),
                        ],
                        Some(430.0f32.min(modal_w - 110.0)),
                        26.0,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let close_lbl = format!(
                            "{} (Esc)",
                            tr_quad(i18n, "Close", "Close", "关闭", "關閉", "閉じる")
                        );
                        if studio_pill(
                            ui,
                            palette,
                            "preset_close_btn",
                            &close_lbl,
                            false,
                            false,
                            true,
                        )
                        .clicked()
                        {
                            ev = PresetSheetEvent::Close;
                        }
                    });
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(6.0);

                match state.tab {
                    PresetSheetTab::CopySettings => {
                        show_copy_settings_tab(ui, palette, i18n, state, &mut ev);
                    }
                    PresetSheetTab::Combinations => {
                        show_combinations_tab(ui, palette, i18n, state, current_edit, &mut ev);
                    }
                    PresetSheetTab::ManagedLuts => {
                        show_managed_luts_tab(ui, palette, i18n, state, managed_luts);
                    }
                }
            });
    });

    ev
}

fn show_copy_settings_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ClipboardAndPresetsState,
    ev: &mut PresetSheetEvent,
) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(tr_quad(
                i18n,
                "Choose Settings Groups to Copy",
                "Choose Settings Groups to Copy",
                "选择要拷贝与粘贴的参数分组",
                "選擇要拷貝與貼上的參數分組",
                "コピー・ペーストする設定グループを選択",
            ))
            .size(13.0)
            .strong()
            .color(to_color32(palette.text)),
        );
        ui.label(
            egui::RichText::new(format!(
                "{} / {}",
                state.selected_groups.len(),
                ClipboardGroup::OFFERED.len()
            ))
            .font(ui_font(11.0, Weight::Semibold))
            .color(to_color32(palette.dim)),
        );

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let def_lbl = tr_quad(i18n, "Default", "Default", "默认勾选", "預設勾選", "標準");
            if studio_mini_button(ui, palette, &def_lbl, true).clicked() {
                state.selected_groups = ClipboardGroup::default_selection();
            }
            let all_lbl = tr_quad(i18n, "All", "All", "全选", "全選", "すべて");
            if studio_mini_button(ui, palette, &all_lbl, true).clicked() {
                state.selected_groups = ClipboardGroup::OFFERED.into_iter().collect();
            }
            let none_lbl = tr_quad(i18n, "None", "None", "全不选", "全不選", "解除");
            if studio_mini_button(ui, palette, &none_lbl, true).clicked() {
                state.selected_groups.clear();
            }
        });
    });

    ui.add_space(6.0);
    let max_scroll_h = (ui.available_height() - 96.0).max(360.0);
    egui::ScrollArea::vertical()
        .id_salt("copy_groups_scroll")
        .max_height(max_scroll_h)
        .show(ui, |ui| {
            ui.columns(2, |cols| {
                // Left Column: Film, Decode (Tri-State!) & Physical Format
                studio_inspector_card_frame(palette).show(&mut cols[0], |ui| {
                    ui.set_min_width(ui.available_width());
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::FilmAndPaper,
                        &tr_quad(
                            i18n,
                            "Film & Paper",
                            "Film & Paper",
                            "胶片与相纸",
                            "底片與相紙",
                            "フィルムと印画紙",
                        ),
                        0.0,
                    );

                    // Tri-State `Decode` parent over 4 sub-groups!
                    let decode_subs = [
                        ClipboardGroup::FilmExposure,
                        ClipboardGroup::DecodeTemperature,
                        ClipboardGroup::DecodeTint,
                        ClipboardGroup::DecodeCurve,
                    ];
                    let dec_selected_n = decode_subs
                        .iter()
                        .filter(|g| state.selected_groups.contains(g))
                        .count();
                    let all_dec = dec_selected_n == decode_subs.len();
                    let indet_dec = dec_selected_n > 0 && !all_dec;
                    let mut dec_tick = all_dec;
                    let dec_parent_lbl =
                        tr_quad(i18n, "Decode", "Decode", "RAW 解码", "RAW 解碼", "RAW デコード");
                    if studio_check_row(
                        ui,
                        palette,
                        "grp_parent_decode",
                        &mut dec_tick,
                        indet_dec,
                        None,
                        &dec_parent_lbl,
                        Some(dec_selected_n),
                        0.0,
                        true,
                    ) {
                        let target_on = !all_dec;
                        for g in decode_subs {
                            if target_on {
                                state.selected_groups.insert(g);
                            } else {
                                state.selected_groups.remove(&g);
                            }
                        }
                    }
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::FilmExposure,
                        &tr_quad(
                            i18n,
                            "Film Exposure",
                            "Film Exposure",
                            "胶片曝光",
                            "底片曝光",
                            "フィルム露出",
                        ),
                        16.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::DecodeTemperature,
                        &tr_quad(
                            i18n,
                            "Decode Temperature",
                            "Decode Temperature",
                            "解码色温",
                            "解碼色溫",
                            "デコード色温度",
                        ),
                        16.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::DecodeTint,
                        &tr_quad(
                            i18n,
                            "Decode Tint",
                            "Decode Tint",
                            "解码色调",
                            "解碼色調",
                            "デコード色かぶり",
                        ),
                        16.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::DecodeCurve,
                        &tr_quad(
                            i18n,
                            "Decode Curve",
                            "Decode Curve",
                            "解码曲线",
                            "解碼曲線",
                            "デコードカーブ",
                        ),
                        16.0,
                    );

                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::Format,
                        &tr_quad(
                            i18n,
                            "Format",
                            "Format & Film Effects",
                            "画幅与颗粒光晕",
                            "畫幅與顆粒光暈",
                            "フォーマットと効果",
                        ),
                        0.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::FilmEdgeAndDateBack,
                        &tr_quad(
                            i18n,
                            "Film Edge & Date Back",
                            "Film Edge & Date Back",
                            "片边超扫与日期背",
                            "片邊超掃與日期背",
                            "フィルムエッジ・日付",
                        ),
                        0.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::Hdr,
                        &tr_quad(
                            i18n,
                            "HDR",
                            "HDR & Peak Brightness",
                            "HDR 与峰值亮度",
                            "HDR 與峰值亮度",
                            "HDR・ピーク輝度",
                        ),
                        0.0,
                    );
                });

                // Right Column: Darkroom (Tri-State!) + Edit, Optics & Placements
                cols[1].spacing_mut().item_spacing.y = 6.0;
                studio_inspector_card_frame(palette).show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
                    let darkroom_subs = [
                        ClipboardGroup::Enlarger,
                        ClipboardGroup::Couplers,
                        ClipboardGroup::Preflash,
                    ];
                    let dr_selected_n = darkroom_subs
                        .iter()
                        .filter(|g| state.selected_groups.contains(g))
                        .count();
                    let all_dr = dr_selected_n == darkroom_subs.len();
                    let indet_dr = dr_selected_n > 0 && !all_dr;
                    let mut dr_tick = all_dr;
                    let dr_parent_lbl =
                        tr_quad(i18n, "Darkroom", "Darkroom", "暗房印相", "暗房印相", "暗室プリント");
                    if studio_check_row(
                        ui,
                        palette,
                        "grp_parent_darkroom",
                        &mut dr_tick,
                        indet_dr,
                        None,
                        &dr_parent_lbl,
                        Some(dr_selected_n),
                        0.0,
                        true,
                    ) {
                        let target_on = !all_dr;
                        for g in darkroom_subs {
                            if target_on {
                                state.selected_groups.insert(g);
                            } else {
                                state.selected_groups.remove(&g);
                            }
                        }
                    }
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::Enlarger,
                        &tr_quad(
                            i18n,
                            "Enlarger & Glare",
                            "Enlarger & Glare",
                            "放大机与杂散光",
                            "放大機與雜散光",
                            "引き伸ばし機",
                        ),
                        16.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::Couplers,
                        &tr_quad(
                            i18n,
                            "DIR Couplers",
                            "DIR Couplers",
                            "DIR 偶合剂",
                            "DIR 偶合劑",
                            "DIR カプラー",
                        ),
                        16.0,
                    );
                    group_check_row(
                        ui,
                        palette,
                        &mut state.selected_groups,
                        ClipboardGroup::Preflash,
                        &tr_quad(i18n, "Pre-flash", "Pre-flash", "相纸预闪", "相紙預閃", "プレフラッシュ"),
                        16.0,
                    );
                });

                studio_inspector_card_frame(palette).show(&mut cols[1], |ui| {
                    ui.set_min_width(ui.available_width());
                    for (grp, lbl) in [
                        (
                            ClipboardGroup::Light,
                            tr_quad(i18n, "Light", "Edit · Light & Tone", "精修 · 光效影调", "精修 · 光效影調", "調整 · ライト"),
                        ),
                        (
                            ClipboardGroup::Curve,
                            tr_quad(i18n, "Curve", "Edit · Curve", "精修 · 曲线", "精修 · 曲線", "調整 · カーブ"),
                        ),
                        (
                            ClipboardGroup::Colour,
                            tr_quad(i18n, "Colour", "Edit · Colour", "精修 · 色彩", "精修 · 色彩", "調整 · カラー"),
                        ),
                        (
                            ClipboardGroup::Lut,
                            tr_quad(i18n, "3D LUT", "Edit · 3D LUT", "精修 · 3D LUT", "精修 · 3D LUT", "調整 · 3D LUT"),
                        ),
                        (
                            ClipboardGroup::Lens,
                            tr_quad(i18n, "Lens", "Lens · Character", "镜头 · 柔光散景", "鏡頭 · 柔光散景", "レンズ · 光学特性"),
                        ),
                        (
                            ClipboardGroup::LensCorrection,
                            tr_quad(i18n, "Lens Correction", "Lens Correction (.lcp)", "RAW 镜头校正 (.lcp)", "RAW 鏡頭校正 (.lcp)", "レンズ補正 (.lcp)"),
                        ),
                        (
                            ClipboardGroup::Watermark,
                            tr_quad(i18n, "Watermarks", "Watermarks", "水印排版", "浮水印排版", "ウォーターマーク"),
                        ),
                        (
                            ClipboardGroup::Repair,
                            tr_quad(i18n, "Repair", "Repair", "瑕疵修复", "瑕疵修復", "ゴミ・キズ修復"),
                        ),
                    ] {
                        group_check_row(ui, palette, &mut state.selected_groups, grp, &lbl, 0.0);
                    }
                });
            });
        });

    ui.add_space(6.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        // Mandatory localized note from `SettingsClipboard.swift` ("Mask layers are not copied.")!
        ui.label(
            egui::RichText::new(tr_clean(i18n, MASK_LAYERS_NOT_COPIED_NOTE))
                .size(12.0)
                .color(to_color32(palette.secondary_text)),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let cta_lbl = tr_quad(
                i18n,
                "Copy Settings",
                "Copy Settings",
                "拷贝所选设置",
                "拷貝所選設定",
                "選択した設定をコピー",
            );
            if studio_pill(
                ui,
                palette,
                "preset_copy_cta",
                &cta_lbl,
                false,
                true,
                !state.selected_groups.is_empty(),
            )
            .clicked()
            {
                *ev = PresetSheetEvent::CopyChosenNow;
            }
        });
    });
}

fn show_combinations_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ClipboardAndPresetsState,
    current_edit: &FrameEdit,
    ev: &mut PresetSheetEvent,
) {
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.horizontal(|ui| {
            let hint = tr_quad(
                i18n,
                "New combination name…",
                "New combination name…",
                "输入新预设组合名称…",
                "輸入新預設組合名稱…",
                "新しいプリセット名を入力…",
            );
            let te_w = (ui.available_width() - 185.0).max(140.0);
            let _ = studio_text_edit(
                ui,
                palette,
                &mut state.new_combination_name,
                &hint,
                te_w,
                false,
            );
            let save_lbl = tr_quad(
                i18n,
                "Save Combination…",
                "Save Preset",
                "保存当前组合",
                "儲存目前組合",
                "組み合わせを保存",
            );
            let can_save = !state.new_combination_name.trim().is_empty()
                && !state.selected_groups.is_empty();
            if studio_pill(ui, palette, "comb_save_btn", &save_lbl, false, true, can_save).clicked()
            {
                state.combinations.push(SavedCombination {
                    name: state.new_combination_name.trim().to_owned(),
                    snapshot: current_edit.clone(),
                    groups: state.selected_groups.clone(),
                });
                state.new_combination_name.clear();
            }
            if let Some(undo_c) = state.deleted_combination_undo.clone() {
                let undo_lbl = tr_quad(
                    i18n,
                    "Undo Delete",
                    "Undo",
                    "撤销删除",
                    "復原刪除",
                    "元に戻す",
                );
                if studio_mini_button(ui, palette, &undo_lbl, true).clicked() {
                    state.combinations.push(undo_c);
                    state.deleted_combination_undo = None;
                }
            }
        });
    });

    ui.add_space(6.0);
    let mut del_idx: Option<usize> = None;
    let mut commit_rename: Option<(usize, String)> = None;
    let mut cancel_rename = false;
    let mut start_rename: Option<(usize, String)> = None;

    egui::ScrollArea::vertical()
        .id_salt("comb_list_scroll")
        .max_height(330.0)
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 6.0;
            for (idx, comb) in state.combinations.iter().enumerate() {
                studio_inspector_card_frame(palette).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if let Some((r_idx, ref mut draft)) = state.renaming_combination {
                            if r_idx == idx {
                                let te = studio_text_edit(ui, palette, draft, "", 210.0, false);
                                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                                let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                                if (studio_mini_button(ui, palette, &tr_clean(i18n, "OK"), true).clicked()
                                    || enter)
                                    && !draft.trim().is_empty()
                                {
                                    commit_rename = Some((idx, draft.trim().to_owned()));
                                    te.surrender_focus();
                                } else if studio_mini_button(ui, palette, &tr_clean(i18n, "Cancel"), true)
                                    .clicked()
                                    || esc
                                {
                                    cancel_rename = true;
                                    te.surrender_focus();
                                }
                                return;
                            }
                        }

                        ui.vertical(|ui| {
                            let disp_comb = localize_builtin_combination_name(i18n, &comb.name);
                            ui.label(
                                egui::RichText::new(disp_comb)
                                    .size(12.5)
                                    .strong()
                                    .color(to_color32(palette.text)),
                            );
                            let paper_or_di = if comb.snapshot.digital_intermediate {
                                tr_quad(
                                    i18n,
                                    "Cineon DI",
                                    "Cineon DI",
                                    "电影中间片",
                                    "電影中間片",
                                    "Cineon DI",
                                )
                            } else {
                                comb.snapshot.print_stock.clone()
                            };
                            let sub = format!(
                                "{} · {} · {} {}",
                                comb.snapshot.film_stock,
                                paper_or_di,
                                comb.groups.len(),
                                tr_quad(i18n, "groups", "groups", "个分组", "個分組", "グループ")
                            );
                            ui.label(
                                egui::RichText::new(sub)
                                    .font(ui_font(10.5, Weight::Medium))
                                    .color(to_color32(palette.dim)),
                            );
                        });

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let del_lbl =
                                tr_quad(i18n, "Delete", "Delete", "删除", "刪除", "削除");
                            if studio_mini_button(ui, palette, &del_lbl, true).clicked() {
                                del_idx = Some(idx);
                            }
                            if studio_mini_button(ui, palette, &tr_clean(i18n, "Rename"), true).clicked() {
                                start_rename = Some((idx, comb.name.clone()));
                            }
                            let app_lbl =
                                tr_quad(i18n, "Apply", "Apply", "应用", "套用", "適用");
                            if studio_pill(
                                ui,
                                palette,
                                ("comb_apply", idx),
                                &app_lbl,
                                false,
                                true,
                                true,
                            )
                            .clicked()
                            {
                                *ev = PresetSheetEvent::ApplyCombination(idx);
                            }
                        });
                    });
                });
            }
        });

    if let Some((idx, new_name)) = commit_rename {
        if let Some(c) = state.combinations.get_mut(idx) {
            c.name = new_name;
        }
        state.renaming_combination = None;
    } else if cancel_rename {
        state.renaming_combination = None;
    } else if let Some(sr) = start_rename {
        state.renaming_combination = Some(sr);
    }
    if let Some(d) = del_idx {
        if state
            .renaming_combination
            .as_ref()
            .is_some_and(|(ri, _)| *ri == d)
        {
            state.renaming_combination = None;
        }
        state.deleted_combination_undo = Some(state.combinations.remove(d));
    }
}

fn show_managed_luts_tab(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    state: &mut ClipboardAndPresetsState,
    managed_luts: &mut Vec<(String, CubeLutData)>,
) {
    studio_inspector_card_frame(palette).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(format!(
                    "{} ({})",
                    tr_quad(
                        i18n,
                        "Managed .cube LUTs",
                        "Managed .cube 3D LUTs",
                        "已托管 .cube 3D LUT",
                        "已託管 .cube 3D LUT",
                        "管理済み .cube 3D LUT",
                    ),
                    managed_luts.len()
                ))
                .size(12.5)
                .strong()
                .color(to_color32(palette.text)),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let imp_lbl = tr_quad(
                    i18n,
                    "Import .cube…",
                    "Import .cube…",
                    "导入 .cube…",
                    "匯入 .cube…",
                    ".cube を読み込む…",
                );
                if studio_pill(ui, palette, "lut_import_btn", &imp_lbl, false, true, true).clicked()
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
                        match parse_cube_lut_file(&path, state.lut_import_encoding) {
                            Ok((title, parsed_lut)) => {
                                state.last_lut_error = None;
                                managed_luts.push((title, parsed_lut));
                            }
                            Err(err) => {
                                state.last_lut_error = Some(err);
                            }
                        }
                    }
                }
            });
        });

        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "Input Colour Encoding",
                    "LUT Input Encoding:",
                    "导入输入色彩空间:",
                    "匯入輸入色彩空間:",
                    "LUT 入力エンコーディング:",
                ))
                .size(11.5)
                .color(to_color32(palette.secondary_text)),
            );
            choice_chips(
                ui,
                palette,
                "lut_imp_enc",
                &mut state.lut_import_encoding,
                &[
                    (LutEncoding::SRgb, "sRGB"),
                    (LutEncoding::DisplayP3, "Display P3"),
                    (LutEncoding::Rec709, "Rec.709"),
                ],
            );
        });

        if let Some(err) = &state.last_lut_error {
            ui.add_space(4.0);
            ui.colored_label(to_color32(palette.accent), localize_lut_error(i18n, err));
        }
    });

    ui.add_space(6.0);
    if managed_luts.is_empty() {
        studio_inspector_card_frame(palette).show(ui, |ui| {
            ui.label(
                egui::RichText::new(tr_quad(
                    i18n,
                    "No LUTs imported yet.",
                    "No .cube 3D LUTs imported yet. Supports 2³..129³ Iridas/Adobe .cube tables.",
                    "尚未导入任何 .cube 3D LUT（支持 2³ 至 129³ 规格，自动重采样至 SPKLUT01）。",
                    "尚未匯入任何 .cube 3D LUT（支援 2³ 至 129³ 規格，自動重取樣至 SPKLUT01）。",
                    ".cube 3D LUT はまだ登録されていません（2³〜129³ 対応）。",
                ))
                .size(11.5)
                .color(to_color32(palette.dim)),
            );
        });
    } else {
        let mut remove_lut: Option<usize> = None;
        egui::ScrollArea::vertical()
            .id_salt("managed_luts_scroll")
            .max_height(310.0)
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 5.0;
                for (idx, (name, data)) in managed_luts.iter().enumerate() {
                    studio_inspector_card_frame(palette).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            // 3D LUT swatch cube icon
                            let (sw_r, _) =
                                ui.allocate_exact_size(Vec2::splat(24.0), Sense::hover());
                            let sample_hi = sample_cube_lut_trilinear(data, [0.85, 0.55, 0.35]);
                            let sw_c = Color32::from_rgb(
                                (sample_hi[0].clamp(0.0, 1.0) * 255.0) as u8,
                                (sample_hi[1].clamp(0.0, 1.0) * 255.0) as u8,
                                (sample_hi[2].clamp(0.0, 1.0) * 255.0) as u8,
                            );
                            ui.painter()
                                .rect_filled(sw_r, CornerRadius::same(5), sw_c);
                            ui.painter().rect_stroke(
                                sw_r,
                                CornerRadius::same(5),
                                Stroke::new(1.0, to_color32(palette.rule)),
                                egui::StrokeKind::Inside,
                            );

                            ui.vertical(|ui| {
                                let loc_lut_name = localize_builtin_combination_name(i18n, name);
                                let nm_clipped = elide_text(
                                    ui.painter(),
                                    &loc_lut_name,
                                    FontId::new(12.0, FontFamily::Proportional),
                                    280.0,
                                );
                                ui.label(
                                    egui::RichText::new(nm_clipped)
                                        .size(12.0)
                                        .strong()
                                        .color(to_color32(palette.text)),
                                );
                                let id_short = &data.id[..data.id.len().min(10)];
                                let enc_lbl = match data.encoding {
                                    LutEncoding::SRgb => "sRGB",
                                    LutEncoding::DisplayP3 => "Display P3",
                                    LutEncoding::Rec709 => "Rec.709",
                                };
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}³ · {enc_lbl} · [{:.1}..{:.1}] · sha:{id_short}",
                                        data.size,
                                        data.domain_min[0],
                                        data.domain_max[0]
                                    ))
                                    .font(ui_font(10.5, Weight::Medium))
                                    .color(to_color32(palette.dim)),
                                );
                            });

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let rm_lbl = tr_quad(
                                        i18n, "Remove", "Remove", "移除", "移除", "削除",
                                    );
                                    if studio_mini_button(ui, palette, &rm_lbl, true).clicked() {
                                        remove_lut = Some(idx);
                                    }
                                },
                            );
                        });
                    });
                }
            });
        if let Some(r) = remove_lut {
            managed_luts.remove(r);
        }
    }
}

fn group_check_row(
    ui: &mut Ui,
    palette: &StudioPalette,
    set: &mut BTreeSet<ClipboardGroup>,
    grp: ClipboardGroup,
    label: &str,
    indent: f32,
) {
    let mut on = set.contains(&grp);
    if studio_check_row(
        ui,
        palette,
        ("clip_grp_row", grp),
        &mut on,
        false,
        None,
        label,
        None,
        indent,
        true,
    ) {
        if on {
            set.insert(grp);
        } else {
            set.remove(&grp);
        }
    }
}

/// Applies `src` onto `dst` for ONLY the selected `ClipboardGroup`s, strictly preserving `dst.masks`
/// and `dst.crop` / `dst.print_crop` (`"Mask layers are not copied."`).
pub fn apply_partial_clipboard(
    src: &FrameEdit,
    dst: &mut FrameEdit,
    groups: &BTreeSet<ClipboardGroup>,
) {
    if groups.contains(&ClipboardGroup::FilmAndPaper) {
        dst.film_simulation_enabled = src.film_simulation_enabled;
        dst.film_off_saved = src.film_off_saved;
        dst.film_stock = src.film_stock.clone();
        dst.print_stock = src.print_stock.clone();
        dst.scan_film = src.scan_film;
        dst.digital_intermediate = src.digital_intermediate;
    }
    if groups.contains(&ClipboardGroup::FilmExposure) {
        dst.auto_exposure = src.auto_exposure;
        dst.auto_exposure_method = src.auto_exposure_method;
        dst.exposure_compensation_ev = src.exposure_compensation_ev;
    }
    if groups.contains(&ClipboardGroup::DecodeTemperature) {
        dst.decode.temperature_as_shot = src.decode.temperature_as_shot;
        dst.decode.temperature_k = src.decode.temperature_k;
    }
    if groups.contains(&ClipboardGroup::DecodeTint) {
        dst.decode.tint_as_shot = src.decode.tint_as_shot;
        dst.decode.tint = src.decode.tint;
    }
    if groups.contains(&ClipboardGroup::DecodeCurve) {
        dst.decode.decode_curve = src.decode.decode_curve.clone();
    }
    if groups.contains(&ClipboardGroup::Format) {
        dst.effects.film_frame = src.effects.film_frame.clone();
        dst.effects.film_format_mm = src.effects.film_format_mm;
        dst.effects.antihalation_removed = src.effects.antihalation_removed;
        dst.effects.grain_active = src.effects.grain_active;
        dst.effects.grain_amount = src.effects.grain_amount;
        dst.effects.grain_softness_um = src.effects.grain_softness_um;
        dst.effects.halation_amount = src.effects.halation_amount;
        dst.effects.halation_scatter_amount = src.effects.halation_scatter_amount;
        dst.leak = src.leak.clone();
    }
    if groups.contains(&ClipboardGroup::FilmEdgeAndDateBack) {
        dst.film_edge = src.film_edge.clone();
        dst.date_back = src.date_back.clone();
    }
    if groups.contains(&ClipboardGroup::Hdr) {
        dst.hdr = src.hdr.clone();
    }
    if groups.contains(&ClipboardGroup::Enlarger) {
        dst.enlarger.print_exposure = src.enlarger.print_exposure;
        dst.enlarger.y_filter_shift = src.enlarger.y_filter_shift;
        dst.enlarger.m_filter_shift = src.enlarger.m_filter_shift;
        dst.enlarger.glare_amount = src.enlarger.glare_amount;
    }
    if groups.contains(&ClipboardGroup::Couplers) {
        dst.effects.dir_couplers_amount = src.effects.dir_couplers_amount;
    }
    if groups.contains(&ClipboardGroup::Preflash) {
        dst.enlarger.preflash_exposure = src.enlarger.preflash_exposure;
    }
    if groups.contains(&ClipboardGroup::Light) {
        dst.adjustments.exposure = src.adjustments.exposure;
        dst.adjustments.contrast = src.adjustments.contrast;
        dst.adjustments.brightness = src.adjustments.brightness;
        dst.adjustments.highlights = src.adjustments.highlights;
        dst.adjustments.shadows = src.adjustments.shadows;
        dst.adjustments.whites = src.adjustments.whites;
        dst.adjustments.blacks = src.adjustments.blacks;
        dst.adjustments.vignette_amount = src.adjustments.vignette_amount;
        dst.adjustments.vignette_midpoint = src.adjustments.vignette_midpoint;
    }
    if groups.contains(&ClipboardGroup::Curve) {
        dst.adjustments.curve = src.adjustments.curve.clone();
    }
    if groups.contains(&ClipboardGroup::Colour) {
        dst.adjustments.temperature = src.adjustments.temperature;
        dst.adjustments.tint = src.adjustments.tint;
        dst.adjustments.vibrance = src.adjustments.vibrance;
        dst.adjustments.saturation = src.adjustments.saturation;
        dst.adjustments.wheels = src.adjustments.wheels;
        dst.adjustments.hsl = src.adjustments.hsl;
        dst.adjustments.channel_mixer = src.adjustments.channel_mixer;
    }
    if groups.contains(&ClipboardGroup::Lut) {
        dst.adjustments.lut = src.adjustments.lut.clone();
    }
    if groups.contains(&ClipboardGroup::Lens) {
        dst.negative_lens = src.negative_lens.clone();
    }
    if groups.contains(&ClipboardGroup::LensCorrection) {
        dst.decode.lens_correction = src.decode.lens_correction;
        dst.decode.lens_profile = src.decode.lens_profile.clone();
        dst.decode.distortion_amount = src.decode.distortion_amount;
        dst.decode.vignette_amount = src.decode.vignette_amount;
        dst.decode.ca_amount = src.decode.ca_amount;
    }
    if groups.contains(&ClipboardGroup::Watermark) {
        dst.watermarks = src.watermarks.clone();
    }
    if groups.contains(&ClipboardGroup::Repair) {
        dst.repairs = src.repairs.clone();
    }
    // `dst.masks`, `dst.crop`, and `dst.print_crop` are NEVER overwritten ("Mask layers are not copied.")!
}

fn localize_builtin_combination_name(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "Portra 400 +0.3 Warm" => tr_quad(
            i18n,
            "Portra 400 +0.3 Warm",
            "Portra 400 +0.3 Warm",
            "Portra 400 +0.3 暖调日系",
            "Portra 400 +0.3 暖調日系",
            "Portra 400 +0.3 ウォーム",
        ),
        "CineStill 800T Night Neon" => tr_quad(
            i18n,
            "CineStill 800T Night Neon",
            "CineStill 800T Night Neon",
            "CineStill 800T 霓虹夜景",
            "CineStill 800T 霓虹夜景",
            "CineStill 800T ナイトネオン",
        ),
        "Cineon Warm Print 17³" => tr_quad(
            i18n,
            "Cineon Warm Print 17³",
            "Cineon Warm Print 17³",
            "Cineon 暖调印相 17³",
            "Cineon 暖調印相 17³",
            "Cineon ウォームプリント 17³",
        ),
        "Imported LUT" => tr_quad(
            i18n,
            "Imported LUT",
            "Imported LUT",
            "导入的 LUT",
            "匯入的 LUT",
            "読み込み済み LUT",
        ),
        other => other.to_owned(),
    }
}

/// Localizes `.cube` 3D LUT parser validation errors for user-facing studio banners.
pub fn localize_lut_error(i18n: &I18nStore, err: &str) -> String {
    if err == "Missing LUT_3D_SIZE header" {
        return tr_quad(
            i18n,
            "Missing LUT_3D_SIZE header",
            "Missing LUT_3D_SIZE header",
            "缺少 LUT_3D_SIZE 尺寸声明头",
            "缺少 LUT_3D_SIZE 尺寸宣告標頭",
            "LUT_3D_SIZE ヘッダーがありません",
        );
    }
    if err == "Invalid CubeLutData domain or non-finite entries" {
        return tr_quad(
            i18n,
            "Invalid CubeLutData domain or non-finite entries",
            "Invalid CubeLutData domain or non-finite entries",
            "LUT 定义域无效或包含非法数值",
            "LUT 定義域無效或包含非法數值",
            "LUT の定義域または数値が無効です",
        );
    }
    if let Some(rest) = err.strip_prefix("Failed reading .cube: ") {
        let pfx = tr_quad(
            i18n,
            "Failed reading .cube",
            "Failed reading .cube",
            "读取 .cube 文件失败",
            "讀取 .cube 檔案失敗",
            ".cube の読み込みに失敗",
        );
        return format!("{pfx}: {rest}");
    }
    if err.contains("1D .cube LUTs are not supported") {
        return tr_quad(
            i18n,
            "1D .cube LUTs are not supported",
            err,
            "不支持一维 (1D) .cube 查找表，请导入 3D LUT",
            "不支援一維 (1D) .cube 查找表，請匯入 3D LUT",
            "1D .cube LUT には対応していません",
        );
    }
    if err.contains("out of supported range 2..=129") {
        return tr_quad(
            i18n,
            "LUT_3D_SIZE out of supported range 2..=129",
            err,
            "LUT_3D_SIZE 超出支持范围 (2..=129)",
            "LUT_3D_SIZE 超出支援範圍 (2..=129)",
            "LUT_3D_SIZE が対応範囲 (2..=129) 外です",
        );
    }
    if err.contains("Expected ") && err.contains(" LUT values for ") {
        return tr_quad(
            i18n,
            "Unexpected LUT entry count",
            err,
            "LUT 数据行数量与 LUT_3D_SIZE 立方尺寸不匹配",
            "LUT 資料行數量與 LUT_3D_SIZE 立方尺寸不符",
            "LUT データ行数が LUT_3D_SIZE と一致しません",
        );
    }
    if err.starts_with("Line ") {
        let pfx = tr_quad(
            i18n,
            "Invalid .cube syntax",
            "Invalid .cube syntax",
            ".cube 格式解析错误",
            ".cube 格式解析錯誤",
            ".cube 構文エラー",
        );
        return format!("{pfx} ({err})");
    }
    err.to_owned()
}

/// Parses an Adobe/Iridas `.cube` 3D LUT file from disk (`LUT_3D_SIZE 2..=129`).
pub fn parse_cube_lut_file(
    path: &std::path::Path,
    encoding: LutEncoding,
) -> Result<(String, CubeLutData), String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Failed reading .cube: {e}"))?;
    let fallback = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Imported LUT");
    parse_cube_lut_str(&raw, fallback, encoding)
}

/// Parses `.cube` text (`TITLE`, `LUT_3D_SIZE 2..=129`, `DOMAIN_MIN`, `DOMAIN_MAX`, `#` comments,
/// and `N^3` red-fastest RGB triples) into `(title, CubeLutData)`. Grids in `66..=129` are
/// trilinearly resampled onto `CubeLutData::MAX_SIZE` (`65^3`).
pub fn parse_cube_lut_str(
    contents: &str,
    fallback_title: &str,
    encoding: LutEncoding,
) -> Result<(String, CubeLutData), String> {
    let mut title: Option<String> = None;
    let mut lut_size: Option<usize> = None;
    let mut domain_min = [0.0f32, 0.0, 0.0];
    let mut domain_max = [1.0f32, 1.0, 1.0];
    let mut raw_values: Vec<f32> = Vec::new();

    for (line_no, raw_line) in contents.lines().enumerate() {
        let stripped = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        }
        .trim();
        if stripped.is_empty() {
            continue;
        }

        let upper = stripped.to_ascii_uppercase();
        if upper.starts_with("TITLE") {
            let rest = stripped[5..].trim().trim_matches('"').trim();
            if !rest.is_empty() {
                title = Some(rest.to_owned());
            }
            continue;
        }
        if upper.starts_with("LUT_1D_SIZE") {
            return Err(format!("Line {}: 1D .cube LUTs are not supported", line_no + 1));
        }
        if upper.starts_with("LUT_3D_INPUT_RANGE") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() == 2 && nums[1] > nums[0] {
                domain_min = [nums[0]; 3];
                domain_max = [nums[1]; 3];
            }
            continue;
        }
        if upper.starts_with("LUT_3D_SIZE") {
            let n: usize = stripped
                .split_whitespace()
                .nth(1)
                .ok_or_else(|| format!("Line {}: missing LUT_3D_SIZE value", line_no + 1))?
                .parse()
                .map_err(|_| format!("Line {}: invalid LUT_3D_SIZE integer", line_no + 1))?;
            if !(2..=129).contains(&n) {
                return Err(format!(
                    "Line {}: LUT_3D_SIZE {n} out of supported range 2..=129",
                    line_no + 1
                ));
            }
            lut_size = Some(n);
            raw_values.reserve(n * n * n * 3);
            continue;
        }
        if upper.starts_with("DOMAIN_MIN") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() != 3 {
                return Err(format!("Line {}: invalid DOMAIN_MIN", line_no + 1));
            }
            domain_min = [nums[0], nums[1], nums[2]];
            continue;
        }
        if upper.starts_with("DOMAIN_MAX") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() != 3 {
                return Err(format!("Line {}: invalid DOMAIN_MAX", line_no + 1));
            }
            domain_max = [nums[0], nums[1], nums[2]];
            continue;
        }

        let mut parts = stripped.split_whitespace();
        let (Some(rs), Some(gs), Some(bs), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(format!("Line {}: expected RGB float triple", line_no + 1));
        };
        let r: f32 = rs
            .parse()
            .map_err(|_| format!("Line {}: invalid float '{rs}'", line_no + 1))?;
        let g: f32 = gs
            .parse()
            .map_err(|_| format!("Line {}: invalid float '{gs}'", line_no + 1))?;
        let b: f32 = bs
            .parse()
            .map_err(|_| format!("Line {}: invalid float '{bs}'", line_no + 1))?;
        raw_values.extend_from_slice(&[r, g, b]);
    }

    let n = lut_size.ok_or_else(|| "Missing LUT_3D_SIZE header".to_owned())?;
    let expected = n * n * n * 3;
    if raw_values.len() != expected {
        return Err(format!(
            "Expected {} LUT values for {n}^3 cube, got {}",
            expected,
            raw_values.len()
        ));
    }

    let (final_n, final_vals) = if n <= CubeLutData::MAX_SIZE as usize {
        (n as u32, raw_values)
    } else {
        let dst_n = CubeLutData::MAX_SIZE as usize;
        let top_dst = (dst_n - 1) as f32;
        let mut resampled = Vec::with_capacity(dst_n * dst_n * dst_n * 3);
        for bi in 0..dst_n {
            let bz = (bi as f32) / top_dst;
            for gi in 0..dst_n {
                let gy = (gi as f32) / top_dst;
                for ri in 0..dst_n {
                    let rx = (ri as f32) / top_dst;
                    let rgb = trilinear_raw_grid(&raw_values, n, [rx, gy, bz]);
                    resampled.extend_from_slice(&rgb);
                }
            }
        }
        (CubeLutData::MAX_SIZE, resampled)
    };

    let data = CubeLutData::new(final_n, domain_min, domain_max, encoding, final_vals)
        .ok_or_else(|| "Invalid CubeLutData domain or non-finite entries".to_owned())?;
    let resolved_title = title.unwrap_or_else(|| fallback_title.to_owned());
    Ok((resolved_title, data))
}

#[inline]
fn trilinear_raw_grid(values: &[f32], n: usize, uvw: [f32; 3]) -> [f32; 3] {
    let top = (n.saturating_sub(1)) as f32;
    let fx = (uvw[0].clamp(0.0, 1.0)) * top;
    let fy = (uvw[1].clamp(0.0, 1.0)) * top;
    let fz = (uvw[2].clamp(0.0, 1.0)) * top;
    let x0 = (fx.floor() as usize).min(n - 1);
    let y0 = (fy.floor() as usize).min(n - 1);
    let z0 = (fz.floor() as usize).min(n - 1);
    let x1 = (x0 + 1).min(n - 1);
    let y1 = (y0 + 1).min(n - 1);
    let z1 = (z0 + 1).min(n - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let tz = fz - (z0 as f32);

    let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
        let base = 3 * (r + n * (g + n * b));
        [values[base], values[base + 1], values[base + 2]]
    };
    let c000 = at(x0, y0, z0);
    let c100 = at(x1, y0, z0);
    let c010 = at(x0, y1, z0);
    let c110 = at(x1, y1, z0);
    let c001 = at(x0, y0, z1);
    let c101 = at(x1, y0, z1);
    let c011 = at(x0, y1, z1);
    let c111 = at(x1, y1, z1);

    let mut out = [0.0f32; 3];
    for ch in 0..3 {
        let c00 = c000[ch] + (c100[ch] - c000[ch]) * tx;
        let c10 = c010[ch] + (c110[ch] - c010[ch]) * tx;
        let c01 = c001[ch] + (c101[ch] - c001[ch]) * tx;
        let c11 = c011[ch] + (c111[ch] - c011[ch]) * tx;
        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        out[ch] = c0 + (c1 - c0) * tz;
    }
    out
}

/// Evaluates `lut` with trilinear interpolation in `[domain_min, domain_max]` while preserving
/// out-of-domain super-white / sub-black residual `lookup(clamp(e)) + (e - clamp(e))` (`Layer2LUT.swift`).
pub fn sample_cube_lut_trilinear(lut: &CubeLutData, e: [f32; 3]) -> [f32; 3] {
    let mut k = [0.0f32; 3];
    let mut uvw = [0.0f32; 3];
    for ch in 0..3 {
        let mn = lut.domain_min[ch];
        let mx = lut.domain_max[ch];
        k[ch] = e[ch].clamp(mn, mx);
        uvw[ch] = ((k[ch] - mn) / (mx - mn).max(1e-6)).clamp(0.0, 1.0);
    }
    let looked = trilinear_raw_grid(&lut.values_rgb, lut.size as usize, uvw);
    [
        looked[0] + (e[0] - k[0]),
        looked[1] + (e[1] - k[1]),
        looked[2] + (e[2] - k[2]),
    ]
}
