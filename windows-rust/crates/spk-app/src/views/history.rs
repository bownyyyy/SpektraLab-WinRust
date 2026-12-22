//! `EditHistorySheet` (`Ctrl+Alt+H` — `SQLiteEditHistoryStore.swift`, `MacHistoryPage.swift`):
//! - Displays up to `MAX_HISTORY_STEPS = 256` persistent edit history steps per photograph
//! - Studio timeline rows (`#FFFFFF` `palette.selection` inspection highlight, amber active-cursor
//!   node, dimmed Redo tail badges, tabular timestamp, localized origin & label)
//! - Live **Step Snapshot Diff & Parameter Comparison** (`Δ vs Previous` | `Δ vs Original`)
//!   comparing `FrameEdit` JSON fields (`Film`, `Paper`, `Exposure`, `WB`, `Enlarger`, `Film Edge`,
//!   `Date Back`, `Tone`, `Curve`, `HSL`, `3D LUT`, `Crop`, `Masks`, `Repairs`, `Watermarks`)
//! - **`Go to This Step`** preserves the forward Redo tail until the next new edit!
//! - Two-step safe **`Clear History…`** promotes the current state to `Original`.

use egui::{
    Align2, CornerRadius, FontFamily, FontId, Id, Margin, Pos2, Sense, Stroke, Ui, Vec2,
};
use serde_json::Value;

use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{FrameEdit, HistoryEntry, MAX_HISTORY_STEPS};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::{
    elide_text, studio_inspector_card_frame, studio_mini_button, studio_pill, sync_shared_i18n,
    tr_quad,
};
use crate::widgets::controls::segmented_pills;

pub enum HistorySheetAction {
    None,
    Close,
    GoToStep(usize),
    ClearHistory,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DiffBaselineMode {
    #[default]
    PreviousStep,
    OriginalState,
}

/// Computes human-readable `(parameter_key, before_value, after_value)` parameter diffs between two
/// serialized `FrameEdit` JSON snapshots (`prev_json == None` compares against `FrameEdit::default()`).
pub fn summarize_history_step_diff(
    prev_json: Option<&str>,
    cur_json: &str,
) -> Vec<(String, String, String)> {
    let cur_edit: FrameEdit = serde_json::from_str(cur_json).unwrap_or_default();
    let prev_edit: FrameEdit = prev_json
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    let Ok(cur_val) = serde_json::to_value(&cur_edit) else {
        return Vec::new();
    };
    let Ok(prev_val) = serde_json::to_value(&prev_edit) else {
        return Vec::new();
    };

    let mut diffs = Vec::new();
    collect_json_diffs("", &prev_val, &cur_val, None, &mut diffs);
    diffs
}

/// Computes localized `(parameter_key, before_value, after_value)` parameter diffs using `i18n`
/// so all ~140 `FrameEdit` fields and leaf values display idiomatic Chinese / Japanese / external locale strings.
pub fn summarize_history_step_diff_localized(
    prev_json: Option<&str>,
    cur_json: &str,
    i18n: &I18nStore,
) -> Vec<(String, String, String)> {
    let cur_edit: FrameEdit = serde_json::from_str(cur_json).unwrap_or_default();
    let prev_edit: FrameEdit = prev_json
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();

    let Ok(cur_val) = serde_json::to_value(&cur_edit) else {
        return Vec::new();
    };
    let Ok(prev_val) = serde_json::to_value(&prev_edit) else {
        return Vec::new();
    };

    let mut diffs = Vec::new();
    collect_json_diffs("", &prev_val, &cur_val, Some(i18n), &mut diffs);
    diffs
}

fn collect_json_diffs(
    prefix: &str,
    a: &Value,
    b: &Value,
    i18n: Option<&I18nStore>,
    out: &mut Vec<(String, String, String)>,
) {
    if out.len() >= 48 || a == b {
        return;
    }
    let key_lbl = || match i18n {
        Some(st) => pretty_field_path_localized(st, prefix),
        None => pretty_field_path(prefix),
    };
    match (a, b) {
        (Value::Object(ma), Value::Object(mb)) => {
            for (k, vb) in mb {
                let path = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                if let Some(va) = ma.get(k) {
                    collect_json_diffs(&path, va, vb, i18n, out);
                } else {
                    let lbl = match i18n {
                        Some(st) => pretty_field_path_localized(st, &path),
                        None => pretty_field_path(&path),
                    };
                    out.push((lbl, "—".to_owned(), format_leaf_value(vb, i18n)));
                }
            }
        }
        (Value::Number(na), Value::Number(nb)) => {
            let fa = na.as_f64().unwrap_or(0.0);
            let fb = nb.as_f64().unwrap_or(0.0);
            if (fa - fb).abs() > 1e-4 {
                out.push((key_lbl(), format_number(fa), format_number(fb)));
            }
        }
        (Value::Array(aa), Value::Array(ab)) => {
            if prefix.ends_with("curve.point") || prefix.ends_with("curve.parametric") {
                let (ch_s, mod_s) = match i18n {
                    Some(st) => (
                        format!(
                            "{} {}",
                            aa.len(),
                            tr_quad(st, "channels", "ch", "通道", "色版", "ch")
                        ),
                        tr_quad(st, "Modified", "Modified", "已修改", "已修改", "変更あり"),
                    ),
                    None => (format!("{} ch", aa.len()), "Modified".to_owned()),
                };
                out.push((key_lbl(), ch_s, mod_s));
            } else if aa.len() != ab.len() {
                let (a_s, b_s) = match i18n {
                    Some(st) => {
                        let it = tr_quad(st, "items", "items", "项", "項", "件");
                        (format!("{} {it}", aa.len()), format!("{} {it}", ab.len()))
                    }
                    None => (format!("{} items", aa.len()), format!("{} items", ab.len())),
                };
                out.push((key_lbl(), a_s, b_s));
            } else {
                let (prev_s, upd_s) = match i18n {
                    Some(st) => (
                        tr_quad(st, "Previous", "Previous", "修改前", "修改前", "変更前"),
                        tr_quad(st, "Updated", "Updated", "已更新", "已更新", "更新済み"),
                    ),
                    None => ("Previous".to_owned(), "Updated".to_owned()),
                };
                out.push((key_lbl(), prev_s, upd_s));
            }
        }
        _ => {
            out.push((
                key_lbl(),
                format_leaf_value(a, i18n),
                format_leaf_value(b, i18n),
            ));
        }
    }
}

fn format_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-4 {
        format!("{:.0}", v)
    } else {
        format!("{v:+.2}")
    }
}

fn format_leaf_value(v: &Value, i18n: Option<&I18nStore>) -> String {
    match v {
        Value::Null => match i18n {
            Some(st) => tr_quad(st, "None", "None", "无", "無", "なし"),
            None => "None".to_owned(),
        },
        Value::Bool(b) => match (i18n, *b) {
            (Some(st), true) => tr_quad(st, "On", "On", "开启", "開啟", "オン"),
            (Some(st), false) => tr_quad(st, "Off", "Off", "关闭", "關閉", "オフ"),
            (None, true) => "On".to_owned(),
            (None, false) => "Off".to_owned(),
        },
        Value::Number(n) => format_number(n.as_f64().unwrap_or(0.0)),
        Value::String(s) => {
            if s.is_empty() {
                match i18n {
                    Some(st) => tr_quad(st, "None", "None", "无", "無", "なし"),
                    None => "\"\"".to_owned(),
                }
            } else if let Some(st) = i18n {
                let loc = localize_enum_value_token(st, s);
                if loc.chars().count() > 24 {
                    format!("{}…", loc.chars().take(22).collect::<String>())
                } else {
                    loc
                }
            } else if s.len() > 24 {
                format!("{}…", &s.chars().take(22).collect::<String>())
            } else {
                s.clone()
            }
        }
        Value::Array(arr) => format!("[{}]", arr.len()),
        Value::Object(_) => "{…}".to_owned(),
    }
}

fn localize_enum_value_token(i18n: &I18nStore, s: &str) -> String {
    match s {
        "As Shot" => tr_quad(i18n, "As Shot", "As Shot", "拍摄白平衡", "拍攝白平衡", "撮影時の設定"),
        "Daylight" => tr_quad(i18n, "Daylight", "Daylight", "日光", "日光", "太陽光"),
        "Cloudy" => tr_quad(i18n, "Cloudy", "Cloudy", "阴天", "陰天", "曇天"),
        "Shade" => tr_quad(i18n, "Shade", "Shade", "阴影", "陰影", "日陰"),
        "Tungsten" => tr_quad(i18n, "Tungsten", "Tungsten", "钨丝灯", "鎢絲燈", "タングステン"),
        "Fluorescent" => tr_quad(i18n, "Fluorescent", "Fluorescent", "荧光灯", "螢光燈", "蛍光灯"),
        "Flash" => tr_quad(i18n, "Flash", "Flash", "闪光灯", "閃光燈", "フラッシュ"),
        "Custom" => tr_quad(i18n, "Custom", "Custom", "自定义", "自訂", "カスタム"),
        "Original" => tr_quad(i18n, "Original ratio", "Original", "原始比例", "原始比例", "元の比率"),
        "Freeform" => tr_quad(i18n, "Freeform", "Freeform", "自由裁切", "自由裁切", "自由比率"),
        "Square" => tr_quad(i18n, "Square {a ratio}", "Square", "1:1 方形", "1:1 方形", "正方形"),
        "off" => tr_quad(i18n, "Off", "Off", "关闭", "關閉", "オフ"),
        "none" => tr_quad(i18n, "None", "None", "无", "無", "なし"),
        "auto" => tr_quad(i18n, "Auto", "Auto", "自动", "自動", "自動"),
        "strip" => tr_quad(i18n, "Strip", "Strip", "胶片条", "軟片條", "ストリップ"),
        "cut" => tr_quad(i18n, "Cut", "Cut", "单张裁片", "單張裁片", "カット"),
        "white" => tr_quad(i18n, "White", "White", "白底", "白底", "白"),
        "black" => tr_quad(i18n, "Black", "Black", "黑底", "黑底", "黒"),
        "glass" => tr_quad(i18n, "Glass Carrier", "Glass", "有玻璃片夹", "有玻璃片夾", "ガラスキャリア"),
        "glassless" => tr_quad(i18n, "Glassless Carrier", "Glassless", "无玻璃片夹", "無玻璃片夾", "ガラスレス"),
        "frame" => tr_quad(i18n, "Frame", "Frame", "画面内", "畫面內", "フレーム内"),
        "rebate" => tr_quad(i18n, "Rebate", "Rebate", "片边空白", "片邊空白", "リベート"),
        "lcd" => "LCD".to_owned(),
        "led" => "LED".to_owned(),
        "dot" => tr_quad(i18n, "Dot Matrix", "Dot Matrix", "点阵", "點陣", "ドット"),
        "perfs" => tr_quad(i18n, "Perforation", "Perfs", "齿孔打码", "齒孔打碼", "パーフ"),
        "band" => tr_quad(i18n, "Band {a light leak}", "Band", "条带漏光", "條帶漏光", "バンド"),
        "wash" => tr_quad(i18n, "Wash {a light leak}", "Wash", "漫射漏光", "漫射漏光", "ウォッシュ"),
        "spot" => tr_quad(i18n, "Spot {a light leak}", "Spot", "光斑漏光", "光斑漏光", "スポット"),
        "balanced" => tr_quad(i18n, "balanced", "Balanced", "均衡测光", "均衡測光", "バランス"),
        "center" => tr_quad(i18n, "center", "Center", "中央重点", "中央重點", "中央部"),
        "center_weighted" => tr_quad(i18n, "center-weighted (legacy)", "Center-Weighted", "中央偏重", "中央偏重", "中央重点"),
        "protect_highlights" => tr_quad(i18n, "protect highlights", "Protect Highlights", "高光保护", "高光保護", "ハイライト保護"),
        "protect_shadows" => tr_quad(i18n, "protect shadows", "Protect Shadows", "阴影保护", "陰影保護", "シャドウ保護"),
        "average" => tr_quad(i18n, "Average", "Average", "平均测光", "平均測光", "平均測光"),
        "median" => tr_quad(i18n, "Median", "Median", "中值测光", "中值測光", "中央値"),
        other => other.to_owned(),
    }
}

fn pretty_field_path_localized(i18n: &I18nStore, raw: &str) -> String {
    let q = |en: &str, zhs: &str, zht: &str, ja: &str| tr_quad(i18n, en, en, zhs, zht, ja);
    match raw {
        "film_stock" => q("Film Stock", "胶片型号", "軟片型號", "フィルム銘柄"),
        "print_stock" => q("Paper Stock", "相纸型号", "相紙型號", "印画紙銘柄"),
        "film_simulation_enabled" => q("Film Simulation", "胶片模拟开关", "軟片模擬開關", "フィルムシミュレーション"),
        "film_off_saved" | "film_off_saved.filmEdgeActive" | "film_off_saved.dateBackActive" => {
            q("Saved Film State", "胶片暂存状态", "軟片暫存狀態", "フィルム退避状態")
        }
        "digital_intermediate" => q("Cineon DI", "电影中间片 DI", "電影中間片 DI", "Cineon DI"),
        "digital_intermediate_blue_compensation" => {
            q("DI Blue Compensation", "中间片蓝层密度补偿", "中間片藍層密度補償", "Cineon ブルーレイヤー補正")
        }
        "scan_film" => q("Scanner Chain", "胶片直扫链路", "軟片直掃鏈路", "スキャナー直結"),
        "auto_exposure" => q("Auto Exposure", "自动曝光", "自動曝光", "自動露出"),
        "auto_exposure_method" => q("Metering Mode", "测光模式", "測光模式", "測光モード"),
        "exposure_compensation_ev" => q("Film Exposure (EV)", "胶片曝光补偿 (EV)", "軟片曝光補償 (EV)", "フィルム露出補正 (EV)"),
        // Decode
        "decode.white_balance" => q("Decode · White Balance", "解码 · 白平衡预设", "解碼 · 白平衡預設", "デコード · ホワイトバランス"),
        "decode.temperature_as_shot" => q("Decode · As-Shot Temp", "解码 · 拍摄色温开关", "解碼 · 拍攝色溫開關", "デコード · 撮影時色温度"),
        "decode.temperature_k" => q("Decode Temp (K)", "解码 · 色温 (K)", "解碼 · 色溫 (K)", "デコード · 色温度 (K)"),
        "decode.tint_as_shot" => q("Decode · As-Shot Tint", "解码 · 拍摄色调开关", "解碼 · 拍攝色調開關", "デコード · 撮影時色かぶり"),
        "decode.tint" => q("Decode Tint", "解码 · 色调偏移", "解碼 · 色調偏移", "デコード · 色かぶり補正"),
        "decode.raw_exposure_treatment" => q("Decode · RAW Baseline", "解码 · RAW 曝光基准", "解碼 · RAW 曝光基準", "デコード · RAW 基準露出"),
        "decode.lens_correction" => q("Decode · Lens Correction", "解码 · 镜头光学修正", "解碼 · 鏡頭光學修正", "デコード · レンズ補正"),
        "decode.lens_profile" | "decode.lens_profile.id" | "decode.lens_profile.name" | "decode.lens_profile.make" => {
            q("Decode · Lens Profile", "解码 · 镜头配置文件", "解碼 · 鏡頭描述檔", "デコード · レンズプロファイル")
        }
        "decode.hide_distorted_areas" => q("Decode · Hide Distorted Areas", "解码 · 裁切畸变边缘", "解碼 · 裁切變形邊緣", "デコード · 歪み領域を隠す"),
        "decode.chromatic_aberration_enabled" => q("Decode · Chromatic Aberration", "解码 · 色差修正开关", "解碼 · 色差修正開關", "デコード · 色収差補正"),
        "decode.distortion_amount" => q("Decode · Distortion", "解码 · 畸变修正强度", "解碼 · 變形修正強度", "デコード · 歪曲補正量"),
        "decode.ca_amount" => q("Decode · Lateral CA", "解码 · 横向色差强度", "解碼 · 橫向色差強度", "デコード · 倍率色収差量"),
        "decode.vignette_amount" => q("Decode · Lens Vignette", "解码 · 镜头暗角补偿", "解碼 · 鏡頭暗角補償", "デコード · 周辺光量補正"),
        "decode.decode_curve.point" | "decode.decode_curve.parametric" => {
            q("Decode · Scene Curve", "解码 · 底片前曲线", "解碼 · 底片前曲線", "デコード · シーンカーブ")
        }
        // Enlarger
        "enlarger.print_exposure" => q("Enlarger Exposure", "放大机 · 印相曝光", "放大機 · 印相曝光", "引き伸ばし露光"),
        "enlarger.y_filter_shift" => q("Yellow Filter (Y)", "放大机 · 黄色滤片 (Y)", "放大機 · 黃色濾片 (Y)", "イエローフィルター (Y)"),
        "enlarger.m_filter_shift" => q("Magenta Filter (M)", "放大机 · 品红滤片 (M)", "放大機 · 洋紅濾片 (M)", "マゼンタフィルター (M)"),
        "enlarger.c_filter_neutral" | "enlarger.m_filter_neutral" | "enlarger.y_filter_neutral" | "enlarger.filter_shift_scale" => {
            q("Enlarger · Dichroic Head", "放大机 · 滤色头基准", "放大機 · 濾色頭基準", "ダイクロイックヘッド基準")
        }
        "enlarger.preflash_exposure" => q("Pre-flash", "放大机 · 相纸预闪曝光", "放大機 · 相紙預閃曝光", "プレフラッシュ露光"),
        "enlarger.illuminant" => q("Enlarger · Illuminant", "放大机 · 灯头光源", "放大機 · 燈頭光源", "引き伸ばし光源"),
        "enlarger.glare_active" | "enlarger.glare_amount" => q("Enlarger · Glare", "放大机 · 镜头眩光", "放大機 · 鏡頭眩光", "引き伸ばしグレア"),
        "enlarger.contrast_mask_active" => q("Contrast Mask", "放大机 · 反差蒙版开关", "放大機 · 反差遮罩開關", "コントラストマスク"),
        "enlarger.contrast_mask_highlights" => q("Contrast Mask · Highlights", "放大机 · 反差蒙版高光", "放大機 · 反差遮罩亮部", "コントラストマスク · ハイライト"),
        "enlarger.contrast_mask_shadows" => q("Contrast Mask · Shadows", "放大机 · 反差蒙版阴影", "放大機 · 反差遮罩陰影", "コントラストマスク · シャドウ"),
        "enlarger.contrast_mask_core" => q("Contrast Mask · Core", "放大机 · 反差蒙版核心阈值", "放大機 · 反差遮罩核心閾值", "コントラストマスク · コア"),
        "enlarger.contrast_mask_scale" => q("Contrast Mask · Size", "放大机 · 反差蒙版半径", "放大機 · 反差遮罩半徑", "コントラストマスク · サイズ"),
        // Effects & Format
        "effects.film_frame" => q("Film Format", "画幅与质感 · 画幅规格", "片幅與質感 · 片幅規格", "フィルム判型"),
        "effects.film_format_mm" => q("Film Gauge (mm)", "画幅与质感 · 底片宽度 (mm)", "片幅與質感 · 底片寬度 (mm)", "フィルム幅 (mm)"),
        "effects.grain_active" => q("Grain Enabled", "画幅与质感 · 银盐颗粒开关", "片幅與質感 · 銀鹽顆粒開關", "粒子有効"),
        "effects.grain_sublayers_active" => q("Grain Sub-layers", "画幅与质感 · 多层乳剂颗粒", "片幅與質感 · 多層乳劑顆粒", "粒子サブレイヤー"),
        "effects.grain_amount" => q("Grain", "画幅与质感 · 颗粒强度", "片幅與質感 · 顆粒強度", "粒子量"),
        "effects.grain_softness_um" => q("Grain Softness", "画幅与质感 · 颗粒柔和度 (µm)", "片幅與質感 · 顆粒柔和度 (µm)", "粒子の柔らかさ"),
        "effects.grain_seed" => q("Grain Seed", "画幅与质感 · 颗粒随机种子", "片幅與質感 · 顆粒隨機種子", "粒子シード"),
        "effects.halation_active" => q("Halation Enabled", "画幅与质感 · 光晕开关", "片幅與質感 · 光暈開關", "ハレーション有効"),
        "effects.halation_amount" => q("Halation", "画幅与质感 · 光晕强度", "片幅與質感 · 光暈強度", "ハレーション量"),
        "effects.halation_scatter_amount" => q("Halation Scatter", "画幅与质感 · 光晕散射", "片幅與質感 · 光暈散射", "ハレーション拡散"),
        "effects.halation_boost_ev" => q("Halation Boost", "画幅与质感 · 光晕增益 (EV)", "片幅與質感 · 光暈增益 (EV)", "ハレーションブースト"),
        "effects.halation_headroom_ev" => q("Halation Headroom", "画幅与质感 · 光晕宽容度 (EV)", "片幅與質感 · 光暈寬容度 (EV)", "ハレーションヘッドルーム"),
        "effects.antihalation_removed" => q("Remove Anti-Halation", "画幅与质感 · 移除防光晕层", "片幅與質感 · 移除防光暈層", "ハレーション防止層除去"),
        "effects.dir_couplers_active" | "effects.dir_couplers_amount" => q("DIR Couplers", "画幅与质感 · DIR 邻接效应", "片幅與質感 · DIR 鄰接效應", "DIR カプラー"),
        "effects.density_curve_gamma" => q("Density Gamma", "画幅与质感 · 密度伽马", "片幅與質感 · 密度伽瑪", "濃度ガンマ"),
        "effects.camera_filter" => q("B&W Camera Filter", "画幅与质感 · 黑白滤镜", "片幅與質感 · 黑白濾鏡", "モノクロフィルター"),
        // Film Edge
        "film_edge.active" => q("Film Edge", "胶片边 · 启用片边", "軟片邊 · 啟用片邊", "フィルムエッジ"),
        "film_edge.format" => q("Film Edge Format", "胶片边 · 片幅制式", "軟片邊 · 片幅制式", "フィルムエッジ判型"),
        "film_edge.mode" => q("Film Edge Mode", "胶片边 · 边缘模式", "軟片邊 · 邊緣模式", "フィルムエッジモード"),
        "film_edge.camera_seed" => q("Body Seed", "胶片边 · 机身编号种子", "軟片邊 · 機身編號種子", "ボディ番号シード"),
        "film_edge.frame_seed" => q("Frame Seed", "胶片边 · 帧随机种子", "軟片邊 · 幀隨機種子", "コマシード"),
        "film_edge.fog" => q("Base Fog", "胶片边 · 片基灰雾", "軟片邊 · 片基灰霧", "ベースカブリ"),
        "film_edge.leaks" => q("Edge Leaks", "胶片边 · 边缘漏光", "軟片邊 · 邊緣漏光", "エッジ光漏れ"),
        "film_edge.edge_text" => q("Edge Ink Text", "胶片边 · 片边喷码", "軟片邊 · 片邊噴碼", "エッジ印字"),
        "film_edge.f_number" => q("Aperture f/", "胶片边 · 光圈 f/", "軟片邊 · 光圈 f/", "絞り f/"),
        "film_edge.gate" => q("Film Gate", "胶片边 · 片门形态", "軟片邊 · 片門形態", "フィルムゲート"),
        "film_edge.holes" => q("Perforation Backing", "胶片边 · 齿孔底色", "軟片邊 · 齒孔底色", "パーフォレーション背景"),
        "film_edge.frame_number" => q("Frame Number", "胶片边 · 帧序号", "軟片邊 · 幀序號", "コマ番号"),
        "film_edge.carrier" => q("Negative Carrier", "胶片边 · 负片夹", "軟片邊 · 負片夾", "ネガキャリア"),
        "film_edge.pair" => q("Paired Gate", "胶片边 · 双联片门", "軟片邊 · 雙聯片門", "ペアゲート"),
        "film_edge.perforation" => q("Perforations", "胶片边 · 齿孔规格", "軟片邊 · 齒孔規格", "パーフォレーション"),
        "film_edge.falloff" => q("Edge Light Falloff", "胶片边 · 边缘暗角", "軟片邊 · 邊緣暗角", "周辺減光"),
        // Date Back
        "date_back.active" => q("Date Back", "日期背印 · 启用背印", "日期機背 · 啟用機背", "デートバック"),
        "date_back.text" | "date_back.text_b" | "date_back.data_text" => q("Imprint Text", "日期背印 · 印字内容", "日期機背 · 印字內容", "印字テキスト"),
        "date_back.placement" | "date_back.data_placement" | "date_back.data_leader" => q("Imprint Placement", "日期背印 · 印字位置", "日期機背 · 印字位置", "印字位置"),
        "date_back.exposure_ev" => q("Imprint Brightness", "日期背印 · 发光亮度", "日期機背 · 發光亮度", "印字輝度"),
        "date_back.style" => q("Date Face", "日期背印 · 字模样式", "日期機背 · 字模樣式", "デート書体"),
        "date_back.size" => q("Imprint Size", "日期背印 · 字号大小", "日期機背 · 字級大小", "印字サイズ"),
        "date_back.corner" => q("Imprint Corner", "日期背印 · 四角定位", "日期機背 · 四角定位", "印字コーナー"),
        "date_back.inset_x" => q("Inset X", "日期背印 · 水平内距 X", "日期機背 · 水平內距 X", "デート X 余白"),
        "date_back.inset_y" => q("Inset Y", "日期背印 · 垂直内距 Y", "日期機背 · 垂直內距 Y", "デート Y 余白"),
        // Light Leak
        "leak.kind" => q("Light Leak", "漏光 · 漏光类型", "漏光 · 漏光類型", "ライトリーク種類"),
        "leak.amount" => q("Leak Strength", "漏光 · 漏光强度", "漏光 · 漏光強度", "ライトリーク強さ"),
        "leak.rate" => q("Spread", "漏光 · 扩散范围", "漏光 · 擴散範圍", "広がり"),
        "leak.front" => q("Side Tint", "漏光 · 前后色调", "漏光 · 前後色調", "表裏の色味"),
        "leak.edge" => q("Edge Burn", "漏光 · 边缘烧灼", "漏光 · 邊緣燒灼", "エッジバーン"),
        "leak.seed" => q("Leak Seed", "漏光 · 随机种子", "漏光 · 隨機種子", "ライトリークシード"),
        // Negative Lens Optics & Diffusion
        "negative_lens.diffusion_active" => q("Lens Diffusion", "镜头质感 · 柔焦滤镜开关", "鏡頭質感 · 柔焦濾鏡開關", "ディフュージョン有効"),
        "negative_lens.diffusion_family" => q("Diffusion Filter", "镜头质感 · 柔焦型号", "鏡頭質感 · 柔焦型號", "ディフュージョン種別"),
        "negative_lens.diffusion_strength" => q("Diffusion Strength", "镜头质感 · 柔焦强度", "鏡頭質感 · 柔焦強度", "ディフュージョン強さ"),
        "negative_lens.diffusion_spatial_scale" => q("Diffusion Scale", "镜头质感 · 柔焦空间尺度", "鏡頭質感 · 柔焦空間尺度", "ディフュージョンスケール"),
        "negative_lens.diffusion_halo_warmth" => q("Halo Warmth", "镜头质感 · 光晕暖度", "鏡頭質感 · 光暈暖度", "ハロー暖かさ"),
        "negative_lens.aberrations_active" => q("Optical Character", "镜头质感 · 光学像差开关", "鏡頭質感 · 光學像差開關", "光学収差有効"),
        "negative_lens.lens_blur_um" => q("Lens Softness (µm)", "镜头质感 · 光学弥散 (µm)", "鏡頭質感 · 光學彌散 (µm)", "レンズソフト (µm)"),
        "negative_lens.field_curvature_um" => q("Field Curvature", "镜头质感 · 场曲 (µm)", "鏡頭質感 · 場曲 (µm)", "像面湾曲"),
        "negative_lens.astigmatism_um" => q("Astigmatism", "镜头质感 · 像散 (µm)", "鏡頭質感 · 像散 (µm)", "非点収差"),
        "negative_lens.coma_um" => q("Coma", "镜头质感 · 彗差 (µm)", "鏡頭質感 · 彗差 (µm)", "コマ収差"),
        "negative_lens.spherical_amount" | "negative_lens.spherical_um" => q("Spherical Aberration", "镜头质感 · 球差", "鏡頭質感 · 球差", "球面収差"),
        "negative_lens.lateral_ca_r" | "negative_lens.lateral_ca_b" => q("Lateral CA", "镜头质感 · 横向色差", "鏡頭質感 · 橫向色差", "倍率色収差"),
        "negative_lens.loca_um" | "negative_lens.loca_sign" | "negative_lens.loca_highlight_gate" => q("Axial LoCA", "镜头质感 · 轴向色差", "鏡頭質感 · 軸向色差", "軸上色収差"),
        // HDR
        "hdr.extended_dynamic_range" => q("Extended Dynamic Range", "HDR · 扩展动态范围 (EDR)", "HDR · 擴展動態範圍 (EDR)", "拡張ダイナミックレンジ"),
        "hdr.enable_hdr" => q("Enable HDR", "HDR · 启用 HDR 高光", "HDR · 啟用 HDR 亮部", "HDR 有効"),
        "hdr.peak_stops" => q("HDR Peak (EV)", "HDR · 峰值余量 (EV)", "HDR · 峰值餘裕 (EV)", "HDR ピーク (EV)"),
        // Adjustments (Layer 2)
        "adjustments.enabled" => q("Edit · Enabled", "精修 · 总开关", "精修 · 總開關", "調整 · 有効"),
        "adjustments.exposure" => q("Edit · Exposure", "精修 · 曝光", "精修 · 曝光", "調整 · 露光量"),
        "adjustments.contrast" => q("Edit · Contrast", "精修 · 对比度", "精修 · 對比度", "調整 · コントラスト"),
        "adjustments.brightness" => q("Edit · Brightness", "精修 · 亮度", "精修 · 亮度", "調整 · 明るさ"),
        "adjustments.highlights" => q("Edit · Highlights", "精修 · 高光", "精修 · 亮部", "調整 · ハイライト"),
        "adjustments.shadows" => q("Edit · Shadows", "精修 · 阴影", "精修 · 陰影", "調整 · シャドウ"),
        "adjustments.whites" => q("Edit · Whites", "精修 · 白色色阶", "精修 · 白色色階", "調整 · 白レベル"),
        "adjustments.blacks" => q("Edit · Blacks", "精修 · 黑色色阶", "精修 · 黑色色階", "調整 · 黒レベル"),
        "adjustments.vibrance" => q("Edit · Vibrance", "精修 · 自然饱和度", "精修 · 自然飽和度", "調整 · 自然な彩度"),
        "adjustments.saturation" => q("Edit · Saturation", "精修 · 饱和度", "精修 · 飽和度", "調整 · 彩度"),
        "adjustments.temperature" => q("Edit · WB Temp", "精修 · 色温偏移", "精修 · 色溫偏移", "調整 · 色温度"),
        "adjustments.tint" => q("Edit · WB Tint", "精修 · 色调偏移", "精修 · 色調偏移", "調整 · 色かぶり"),
        "adjustments.vignette_amount" => q("Edit · Vignette", "精修 · 成片暗角", "精修 · 成片暗角", "調整 · 周辺減光"),
        "adjustments.vignette_midpoint" => q("Edit · Vignette Midpoint", "精修 · 暗角中点", "精修 · 暗角中點", "調整 · 周辺減光中心点"),
        "adjustments.curve.point" => q("Edit · Point Curve", "精修 · 点曲线", "精修 · 點曲線", "調整 · ポイントカーブ"),
        "adjustments.curve.parametric" => q("Edit · Parametric Curve", "精修 · 参数曲线", "精修 · 參數曲線", "調整 · パラメトリックカーブ"),
        "adjustments.hsl" => q("Edit · HSL Bands", "精修 · HSL 八色混色", "精修 · HSL 八色混色", "調整 · HSL カラー"),
        "adjustments.lut" | "adjustments.lut.id" | "adjustments.lut.name" => q("Edit · 3D LUT", "精修 · 3D LUT 色彩查找表", "精修 · 3D LUT 色彩查找表", "調整 · 3D LUT"),
        "adjustments.lut.enabled" => q("Edit · LUT Enabled", "精修 · 3D LUT 开关", "精修 · 3D LUT 開關", "調整 · LUT 有効"),
        "adjustments.lut.intensity" => q("Edit · LUT Intensity", "精修 · 3D LUT 强度", "精修 · 3D LUT 強度", "調整 · LUT 強さ"),
        // Layers & Composites
        "masks" => q("Mask Layers", "局部蒙版图层", "局部遮罩圖層", "マスクレイヤー"),
        "repairs" => q("Dust & Scratch Repairs", "灰尘与划痕修复", "灰塵與刮痕修復", "ダスト・傷修復"),
        "watermarks" => q("Watermarks", "水印图层", "浮水印圖層", "透かし"),
        "half_frame" | "half_frame.active" | "half_frame.partner_image_id" | "half_frame.divider_mm" | "half_frame.swap_sides" => {
            q("Half-Frame Pair", "半格双联合成", "半格雙聯合成", "ハーフフレームペア")
        }
        "double_exposure" | "double_exposure.active" | "double_exposure.second_image_id" | "double_exposure.second_ev" | "double_exposure.quarter_turns" | "double_exposure.flip_h" | "double_exposure.flip_v" => {
            q("Double Exposure", "双重曝光合成", "雙重曝光合成", "多重露光")
        }
        _ => {
            if let Some(sub) = raw.strip_prefix("crop.") {
                let prefix_s = q("Crop", "底片前裁剪", "底片前裁切", "切り抜き");
                format!("{prefix_s} · {}", localize_crop_subpath(i18n, sub))
            } else if let Some(sub) = raw.strip_prefix("print_crop.") {
                let prefix_s = q("Print Crop", "成片裁剪", "成片裁切", "仕上げ切り抜き");
                format!("{prefix_s} · {}", localize_crop_subpath(i18n, sub))
            } else if let Some(sub) = raw.strip_prefix("adjustments.wheels.") {
                let prefix_s = q("Edit · Colour Wheels", "精修 · 色彩平衡色轮", "精修 · 色彩平衡色輪", "調整 · カラーホイール");
                format!("{prefix_s} ({})", localize_wheel_subpath(i18n, sub))
            } else if let Some(sub) = raw.strip_prefix("adjustments.channel_mixer.") {
                let prefix_s = q("Edit · Channel Mixer", "精修 · 通道混合器", "精修 · 色版混合器", "調整 · チャンネルミキサー");
                format!("{prefix_s} ({})", sub.replace('_', "→").to_uppercase())
            } else if raw.starts_with("negative_lens.") {
                q("Lens Character", "镜头质感 · 柔焦高阶参数", "鏡頭質感 · 柔焦進階參數", "レンズキャラクター")
            } else {
                q("Parameter", "参数项", "參數項", "パラメータ")
            }
        }
    }
}

fn localize_crop_subpath(i18n: &I18nStore, sub: &str) -> String {
    let q = |en: &str, zhs: &str, zht: &str, ja: &str| tr_quad(i18n, en, en, zhs, zht, ja);
    match sub {
        "crop_x" => q("Offset X", "水平偏移 X", "水平偏移 X", "X 位置"),
        "crop_y" => q("Offset Y", "垂直偏移 Y", "垂直偏移 Y", "Y 位置"),
        "crop_w" => q("Width", "裁切宽度", "裁切寬度", "幅"),
        "crop_h" => q("Height", "裁切高度", "裁切高度", "高さ"),
        "rotation_deg" => q("Straighten (°)", "水平校正角度 (°)", "水平校正角度 (°)", "角度補正 (°)"),
        "quarter_turns" => q("90° Turns", "90° 旋转", "90° 旋轉", "90° 回転"),
        "flip_h" => q("Flip Horizontally", "水平翻转", "水平翻轉", "左右反転"),
        "flip_v" => q("Flip Vertically", "垂直翻转", "垂直翻轉", "上下反転"),
        "aspect_preset" => q("Aspect Ratio", "长宽比例", "長寬比例", "アスペクト比"),
        "aspect_locked" => q("Lock Aspect", "锁定比例", "鎖定比例", "比率ロック"),
        "perspective.vertical" => q("Vertical Keystone", "垂直透视校正", "垂直透視校正", "垂直パース"),
        "perspective.horizontal" => q("Horizontal Keystone", "水平透视校正", "水平透視校正", "水平パース"),
        "perspective.aspect" => q("Aspect Keystone", "纵横比透视", "縱橫比透視", "アスペクトパース"),
        _ => q("Geometry", "几何变换", "幾何變換", "ジオメトリ"),
    }
}

fn localize_wheel_subpath(i18n: &I18nStore, sub: &str) -> String {
    let q = |en: &str, zhs: &str, zht: &str, ja: &str| tr_quad(i18n, en, en, zhs, zht, ja);
    let (zone, prop) = sub.split_once('.').unwrap_or((sub, ""));
    let z_lbl = match zone {
        "master" => q("Master", "全局", "全域", "マスター"),
        "shadows" => q("Shadows", "阴影", "陰影", "シャドウ"),
        "midtones" => q("Midtones", "中间调", "中間調", "ミッドトーン"),
        "highlights" => q("Highlights", "高光", "亮部", "ハイライト"),
        _ => q("Balance", "平衡", "平衡", "バランス"),
    };
    let p_lbl = match prop {
        "hue_deg" => q("Hue", "色相", "色相", "色相"),
        "saturation" => q("Chroma", "饱和度", "彩度", "彩度"),
        "luma" => q("Luma", "明度", "明度", "輝度"),
        _ => String::new(),
    };
    if p_lbl.is_empty() {
        z_lbl
    } else {
        format!("{z_lbl}·{p_lbl}")
    }
}

fn pretty_field_path(raw: &str) -> String {
    match raw {
        "film_stock" => "Film Stock".to_owned(),
        "print_stock" => "Paper Stock".to_owned(),
        "film_simulation_enabled" => "Film Simulation".to_owned(),
        "digital_intermediate" => "Cineon DI".to_owned(),
        "scan_film" => "Scanner Chain".to_owned(),
        "exposure_compensation_ev" => "Film Exposure (EV)".to_owned(),
        "decode.temperature_k" => "Decode Temp (K)".to_owned(),
        "decode.tint" => "Decode Tint".to_owned(),
        "enlarger.print_exposure" => "Enlarger Exposure".to_owned(),
        "enlarger.y_filter_shift" => "Yellow Filter (Y)".to_owned(),
        "enlarger.m_filter_shift" => "Magenta Filter (M)".to_owned(),
        "enlarger.preflash_exposure" => "Pre-flash".to_owned(),
        "film_edge.active" => "Film Edge".to_owned(),
        "film_edge.format" => "Film Edge Format".to_owned(),
        "date_back.active" => "Date Back".to_owned(),
        "date_back.style" => "Date Face".to_owned(),
        "date_back.text" => "Imprint Text".to_owned(),
        "hdr.enable_hdr" => "Enable HDR".to_owned(),
        "hdr.peak_stops" => "HDR Peak (EV)".to_owned(),
        "adjustments.exposure" => "Edit · Exposure".to_owned(),
        "adjustments.contrast" => "Edit · Contrast".to_owned(),
        "adjustments.brightness" => "Edit · Brightness".to_owned(),
        "adjustments.highlights" => "Edit · Highlights".to_owned(),
        "adjustments.shadows" => "Edit · Shadows".to_owned(),
        "adjustments.whites" => "Edit · Whites".to_owned(),
        "adjustments.blacks" => "Edit · Blacks".to_owned(),
        "adjustments.vibrance" => "Edit · Vibrance".to_owned(),
        "adjustments.saturation" => "Edit · Saturation".to_owned(),
        "adjustments.temperature" => "Edit · WB Temp".to_owned(),
        "adjustments.tint" => "Edit · WB Tint".to_owned(),
        _ => raw.replace('_', " "),
    }
}

pub fn show_edit_history_sheet(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    entries: &[HistoryEntry],
    cursor_idx: usize,
) -> HistorySheetAction {
    sync_shared_i18n(i18n);
    let mut action = HistorySheetAction::None;

    // A confirmation and inspected row belong to one frame, not the next frame's sheet.
    let sheet = ui.scope_id().with(entries.first().map(|e| e.image_id.as_str()));
    let inspected_id = sheet.with("spk_history_inspected_idx");
    let confirm_clear_id = sheet.with("spk_history_confirm_clear");
    let diff_mode_id = Id::NULL.with("spk_history_diff_mode");

    let safe_cursor = cursor_idx.min(entries.len().saturating_sub(1));
    let mut inspected_idx: usize = ui
        .ctx()
        .data_mut(|d| *d.get_temp_mut_or(inspected_id, safe_cursor));
    if inspected_idx >= entries.len() {
        inspected_idx = safe_cursor;
    }
    let mut confirm_clear: bool = ui
        .ctx()
        .data_mut(|d| *d.get_temp_mut_or(confirm_clear_id, false));
    let mut diff_mode: DiffBaselineMode = ui
        .ctx()
        .data_mut(|d| *d.get_temp_mut_or(diff_mode_id, DiffBaselineMode::PreviousStep));

    ui.vertical_centered(|ui| {
        ui.add_space(18.0);
        let sheet_w = (ui.available_width() - 36.0).clamp(520.0, 820.0);
        egui::Frame::new()
            .fill(to_color32(palette.panel))
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0, to_color32(palette.rule)))
            .inner_margin(Margin::same(18))
            .show(ui, |ui| {
                ui.set_max_width(sheet_w);

                // Top Modal Header
                ui.horizontal(|ui| {
                    ui.label(
                        egui::RichText::new(tr_quad(
                            i18n,
                            "Edit History",
                            "Edit History",
                            "编辑历史记录",
                            "編輯歷史記錄",
                            "編集履歴",
                        ))
                        .size(16.0)
                        .strong()
                        .color(to_color32(palette.text)),
                    );
                    let steps_badge = format!(
                        "{} / {MAX_HISTORY_STEPS} {}",
                        entries.len(),
                        tr_quad(i18n, "steps", "steps", "步", "步", "ステップ")
                    );
                    ui.label(
                        egui::RichText::new(steps_badge)
                            .font(ui_font(11.0, Weight::Semibold))
                            .color(to_color32(palette.dim)),
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let close_lbl = format!(
                            "{} (Esc)",
                            tr_quad(i18n, "Close", "Close", "关闭", "關閉", "閉じる")
                        );
                        if studio_pill(
                            ui,
                            palette,
                            "hist_close_btn",
                            &close_lbl,
                            false,
                            false,
                            true,
                        )
                        .clicked()
                        {
                            confirm_clear = false;
                            action = HistorySheetAction::Close;
                        }

                        if confirm_clear {
                            let cancel_lbl =
                                tr_quad(i18n, "Cancel", "Cancel", "取消", "取消", "キャンセル");
                            if studio_mini_button(ui, palette, &cancel_lbl, true).clicked() {
                                confirm_clear = false;
                            }
                            let confirm_lbl = tr_quad(
                                i18n,
                                "Confirm Clear",
                                "Confirm Clear",
                                "确认清空历史",
                                "確認清空歷史",
                                "履歴を消去する",
                            );
                            if studio_pill(
                                ui,
                                palette,
                                "hist_confirm_clear",
                                &confirm_lbl,
                                false,
                                true,
                                true,
                            )
                            .clicked()
                            {
                                confirm_clear = false;
                                action = HistorySheetAction::ClearHistory;
                            }
                        } else {
                            let clear_lbl = tr_quad(
                                i18n,
                                "Clear History…",
                                "Clear History…",
                                "清除历史记录…",
                                "清除歷史記錄…",
                                "履歴を消去…",
                            );
                            if studio_mini_button(ui, palette, &clear_lbl, entries.len() > 1)
                                .clicked()
                            {
                                confirm_clear = true;
                            }
                        }
                    });
                });

                ui.add_space(8.0);
                ui.separator();
                ui.add_space(8.0);

                if entries.is_empty() {
                    studio_inspector_card_frame(palette).show(ui, |ui| {
                        ui.label(
                            egui::RichText::new(tr_quad(
                                i18n,
                                "Original {the history}",
                                "Original (No edits recorded yet)",
                                "原片状态（尚未记录任何编辑步骤）",
                                "原片狀態（尚未記錄任何編輯步驟）",
                                "オリジナル（編集履歴はまだありません）",
                            ))
                            .size(12.5)
                            .color(to_color32(palette.secondary_text)),
                        );
                    });
                } else {
                    ui.columns(2, |cols| {
                        // Left Column: Timeline Steps List (Newest at Top)
                        studio_inspector_card_frame(palette).show(&mut cols[0], |ui| {
                            ui.horizontal(|ui| {
                                ui.label(
                                    egui::RichText::new(tr_quad(
                                        i18n,
                                        "Timeline",
                                        "Timeline Steps",
                                        "步骤时间线",
                                        "步驟時間軸",
                                        "タイムライン",
                                    ))
                                    .size(12.0)
                                    .strong()
                                    .color(to_color32(palette.text)),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let hint = tr_quad(
                                            i18n,
                                            "Double-click to jump",
                                            "Click to compare · Double-click to jump",
                                            "单击对比 · 双击回滚",
                                            "單擊對比 · 雙擊回滾",
                                            "クリックで比較・ダブルクリックで移動",
                                        );
                                        ui.label(
                                            egui::RichText::new(hint)
                                                .size(10.5)
                                                .color(to_color32(palette.dim)),
                                        );
                                    },
                                );
                            });
                            ui.add_space(4.0);

                            egui::ScrollArea::vertical()
                                .id_salt("history_sheet_scroll")
                                .max_height(390.0)
                                .show(ui, |ui| {
                                    ui.spacing_mut().item_spacing.y = 3.0;
                                    for (idx, entry) in entries.iter().enumerate().rev() {
                                        let is_cur = idx == safe_cursor;
                                        let is_inspected = idx == inspected_idx;
                                        let is_redo_tail = idx > safe_cursor;
                                        let alpha = if is_redo_tail && !is_inspected {
                                            0.52
                                        } else {
                                            1.0
                                        };

                                        let row_w = ui.available_width().max(180.0);
                                        let (r_rect, resp) = ui.allocate_exact_size(
                                            Vec2::new(row_w, 28.0),
                                            Sense::click(),
                                        );
                                        if is_inspected {
                                            ui.painter().rect_filled(
                                                r_rect,
                                                CornerRadius::same(6),
                                                to_color32(palette.selection),
                                            );
                                        } else if resp.hovered() {
                                            ui.painter().rect_filled(
                                                r_rect,
                                                CornerRadius::same(6),
                                                to_color32(palette.card),
                                            );
                                        }

                                        let fg_main = if is_inspected {
                                            to_color32(palette.on_selection)
                                        } else {
                                            to_color32(palette.text).gamma_multiply(alpha)
                                        };
                                        let fg_sub = if is_inspected {
                                            to_color32(palette.on_selection).gamma_multiply(0.75)
                                        } else {
                                            to_color32(palette.dim).gamma_multiply(alpha)
                                        };

                                        // Active cursor amber dot vs normal timeline dot
                                        let dot_pos =
                                            Pos2::new(r_rect.left() + 10.0, r_rect.center().y);
                                        if is_cur {
                                            ui.painter().circle_filled(
                                                dot_pos,
                                                4.5,
                                                to_color32(palette.accent),
                                            );
                                        } else {
                                            ui.painter().circle_stroke(
                                                dot_pos,
                                                3.2,
                                                Stroke::new(1.1, fg_sub),
                                            );
                                        }

                                        // Tabular HH:MM:SS
                                        let secs = (entry.timestamp_ms / 1000).rem_euclid(86400);
                                        let hh = secs / 3600;
                                        let mm = (secs % 3600) / 60;
                                        let ss = secs % 60;
                                        ui.painter().text(
                                            Pos2::new(r_rect.left() + 20.0, r_rect.center().y),
                                            Align2::LEFT_CENTER,
                                            if entry.timestamp_ms > 0 { format!("{hh:02}:{mm:02}:{ss:02}Z") } else { "--:--:--".to_owned() },
                                            ui_font(10.5, Weight::Medium),
                                            fg_sub,
                                        );

                                        // Right-aligned origin badge + optional REDO pill
                                        let origin_lbl = localize_origin(i18n, &entry.origin);
                                        let right_badge = if is_redo_tail {
                                            format!(
                                                "{origin_lbl} · {}",
                                                tr_quad(
                                                    i18n, "Redo", "REDO", "重做尾链", "重做尾鏈",
                                                    "やり直し"
                                                )
                                            )
                                        } else if is_cur {
                                            format!(
                                                "{origin_lbl} · {}",
                                                tr_quad(
                                                    i18n, "Current", "ACTIVE", "当前", "目前",
                                                    "現在"
                                                )
                                            )
                                        } else {
                                            origin_lbl
                                        };
                                        ui.painter().text(
                                            Pos2::new(r_rect.right() - 8.0, r_rect.center().y),
                                            Align2::RIGHT_CENTER,
                                            &right_badge,
                                            ui_font(10.0, Weight::Medium),
                                            if is_cur && !is_inspected {
                                                to_color32(palette.accent)
                                            } else {
                                                fg_sub
                                            },
                                        );

                                        // Step label (localized for Original / Paste / Reset)
                                        let step_lbl = localize_history_label(i18n, &entry.label);
                                        let max_lbl_w = (r_rect.width()
                                            - 82.0
                                            - (right_badge.chars().count() as f32 * 6.8))
                                            .max(48.0);
                                        let clipped_lbl = elide_text(
                                            ui.painter(),
                                            &step_lbl,
                                            FontId::new(12.0, FontFamily::Proportional),
                                            max_lbl_w,
                                        );
                                        ui.painter().text(
                                            Pos2::new(r_rect.left() + 74.0, r_rect.center().y),
                                            Align2::LEFT_CENTER,
                                            clipped_lbl,
                                            FontId::new(12.0, FontFamily::Proportional),
                                            fg_main,
                                        );

                                        if resp.double_clicked() {
                                            inspected_idx = idx;
                                            action = HistorySheetAction::GoToStep(idx);
                                        } else if resp.clicked() {
                                            inspected_idx = idx;
                                        }
                                    }
                                });
                        });

                        // Right Column: Live Step Snapshot Comparison & Rollback Action
                        studio_inspector_card_frame(palette).show(&mut cols[1], |ui| {
                            let target = &entries[inspected_idx];
                            ui.horizontal(|ui| {
                                let title = format!(
                                    "#{} · {}",
                                    inspected_idx + 1,
                                    localize_history_label(i18n, &target.label)
                                );
                                let clipped = elide_text(
                                    ui.painter(),
                                    &title,
                                    FontId::new(12.5, FontFamily::Proportional),
                                    (ui.available_width() - 125.0).max(80.0),
                                );
                                ui.label(
                                    egui::RichText::new(clipped)
                                        .size(12.5)
                                        .strong()
                                        .color(to_color32(palette.text)),
                                );

                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let jump_lbl = tr_quad(
                                            i18n,
                                            "Go to This Step",
                                            "Go to This Step",
                                            "回滚到此步骤",
                                            "回滾到此步驟",
                                            "このステップへ移動",
                                        );
                                        if studio_pill(
                                            ui,
                                            palette,
                                            "hist_jump_cta",
                                            &jump_lbl,
                                            false,
                                            inspected_idx != safe_cursor,
                                            inspected_idx != safe_cursor,
                                        )
                                        .clicked()
                                        {
                                            action = HistorySheetAction::GoToStep(inspected_idx);
                                        }
                                    },
                                );
                            });

                            ui.add_space(4.0);
                            let prev_lbl = tr_quad(
                                i18n,
                                "vs Previous Step",
                                "Δ vs Previous Step",
                                "对比上一步",
                                "對比上一步",
                                "直前ステップとの差分",
                            );
                            let orig_lbl = tr_quad(
                                i18n,
                                "vs Original",
                                "Δ vs Original",
                                "对比初始原片",
                                "對比初始原片",
                                "オリジナルとの差分",
                            );
                            segmented_pills(
                                ui,
                                palette,
                                "hist_diff_mode",
                                &mut diff_mode,
                                &[
                                    (DiffBaselineMode::PreviousStep, &prev_lbl),
                                    (DiffBaselineMode::OriginalState, &orig_lbl),
                                ],
                                None,
                                24.0,
                            );

                            ui.add_space(6.0);
                            let baseline_json = match diff_mode {
                                DiffBaselineMode::PreviousStep => {
                                    if inspected_idx > 0 {
                                        Some(entries[inspected_idx - 1].edit_json.as_str())
                                    } else {
                                        Some(entries[0].edit_json.as_str())
                                    }
                                }
                                DiffBaselineMode::OriginalState => {
                                    Some(entries[0].edit_json.as_str())
                                }
                            };
                            let diffs = summarize_history_step_diff_localized(
                                baseline_json,
                                &target.edit_json,
                                i18n,
                            );

                            egui::ScrollArea::vertical()
                                .id_salt("history_diff_scroll")
                                .max_height(336.0)
                                .show(ui, |ui| {
                                    if diffs.is_empty() {
                                        ui.add_space(12.0);
                                        ui.label(
                                            egui::RichText::new(tr_quad(
                                                i18n,
                                                "No parameter differences",
                                                "Identical to baseline snapshot (no parameter delta).",
                                                "与基准快照参数一致（无参数差异）。",
                                                "與基準快照參數一致（無參數差異）。",
                                                "基準スナップショットと同一です（差分なし）。",
                                            ))
                                            .size(11.5)
                                            .color(to_color32(palette.dim)),
                                        );
                                    } else {
                                        ui.spacing_mut().item_spacing.y = 4.0;
                                        for (param, before_v, after_v) in diffs {
                                            let row_w = ui.available_width().max(160.0);
                                            let (d_rect, _) = ui.allocate_exact_size(
                                                Vec2::new(row_w, 24.0),
                                                Sense::hover(),
                                            );
                                            ui.painter().rect_filled(
                                                d_rect,
                                                CornerRadius::same(5),
                                                to_color32(palette.card).gamma_multiply(0.65),
                                            );
                                            let key_max = (d_rect.width() * 0.46).max(60.0);
                                            let k_txt = elide_text(
                                                ui.painter(),
                                                &param,
                                                FontId::new(11.0, FontFamily::Proportional),
                                                key_max,
                                            );
                                            ui.painter().text(
                                                Pos2::new(
                                                    d_rect.left() + 8.0,
                                                    d_rect.center().y,
                                                ),
                                                Align2::LEFT_CENTER,
                                                k_txt,
                                                FontId::new(11.0, FontFamily::Proportional),
                                                to_color32(palette.secondary_text),
                                            );
                                            let delta_str = format!("{before_v} → {after_v}");
                                            let val_max = (d_rect.width() * 0.50).max(60.0);
                                            let delta_font = ui_font(10.5, Weight::Medium);
                                            let v_txt = elide_text(
                                                ui.painter(),
                                                &delta_str,
                                                delta_font.clone(),
                                                val_max,
                                            );
                                            ui.painter().text(
                                                Pos2::new(
                                                    d_rect.right() - 8.0,
                                                    d_rect.center().y,
                                                ),
                                                Align2::RIGHT_CENTER,
                                                v_txt,
                                                delta_font,
                                                to_color32(palette.accent),
                                            );
                                        }
                                    }
                                });
                        });
                    });
                }
            });
    });

    ui.ctx().data_mut(|d| {
        d.insert_temp(inspected_id, inspected_idx);
        d.insert_temp(confirm_clear_id, confirm_clear);
        d.insert_temp(diff_mode_id, diff_mode);
    });

    action
}

fn localize_origin(i18n: &I18nStore, raw: &str) -> String {
    match raw.to_ascii_lowercase().as_str() {
        "develop" => tr_quad(i18n, "Develop", "Develop", "显影", "顯影", "現像"),
        "edit" => tr_quad(i18n, "Edit", "Edit", "精修", "精修", "調整"),
        "paste" => tr_quad(i18n, "Paste", "Paste", "粘贴", "貼上", "ペースト"),
        "agent" => tr_quad(i18n, "Agent", "Agent", "智能体", "代理", "エージェント"),
        "crop" => tr_quad(i18n, "Crop", "Crop", "裁剪", "裁切", "切り抜き"),
        "import" => tr_quad(i18n, "Import", "Import", "导入", "匯入", "読み込み"),
        "combine" | "combination" => {
            tr_quad(i18n, "Combination", "Preset", "预设组合", "預設組合", "プリセット")
        }
        "library" => tr_quad(i18n, "Library", "Library", "图库", "圖庫", "ライブラリ"),
        "user" => tr_quad(i18n, "User", "User", "手动", "手動", "ユーザー"),
        _ => tr_quad(i18n, "Studio", "Studio", "工作台", "工作台", "スタジオ"),
    }
}

pub fn localize_history_label(i18n: &I18nStore, raw: &str) -> String {
    match raw {
        "Original" => tr_quad(
            i18n,
            "Original {the history}",
            "Original",
            "初始状态",
            "初始狀態",
            "オリジナル",
        ),
        "Imported Original" => tr_quad(
            i18n,
            "Imported Original",
            "Imported Original",
            "导入原片",
            "匯入原片",
            "読み込み時のオリジナル",
        ),
        "Original (History Cleared)" => tr_quad(
            i18n,
            "Original (History Cleared)",
            "Original (History Cleared)",
            "初始状态（已清空历史）",
            "初始狀態（已清空歷史）",
            "オリジナル（履歴消去後）",
        ),
        "White Balance Picker" => tr_quad(
            i18n,
            "White Balance Picker",
            "White Balance Picker",
            "白平衡吸管取样",
            "白平衡滴管取樣",
            "ホワイトバランススポイト",
        ),
        "Paste Settings" => tr_quad(
            i18n,
            "Paste Settings",
            "Paste Settings",
            "粘贴设置",
            "貼上設定",
            "設定をペースト",
        ),
        "Import Defaults" => tr_quad(
            i18n,
            "Import Defaults",
            "Import Defaults",
            "应用导入默认参数",
            "套用匯入預設參數",
            "読み込みデフォルトを適用",
        ),
        "Canvas Edit" => tr_quad(
            i18n,
            "Canvas Edit",
            "Canvas Edit",
            "画布交互调整",
            "畫布互動調整",
            "キャンバス編集",
        ),
        "Batch Develop Defaults" => tr_quad(
            i18n,
            "Batch Develop Defaults",
            "Batch Develop Defaults",
            "批量应用默认冲洗参数",
            "批次套用預設沖洗參數",
            "現像デフォルトを一括適用",
        ),
        "Layer 2 Adjustment" => tr_quad(
            i18n,
            "Layer 2 Adjustment",
            "Layer 2 Adjustment",
            "二级精修调整",
            "二級精修調整",
            "調整レイヤー変更",
        ),
        "Darkroom Adjustment" => tr_quad(
            i18n,
            "Darkroom Adjustment",
            "Darkroom Adjustment",
            "暗房显影调整",
            "暗房顯影調整",
            "暗室現像調整",
        ),
        "Reset Surface" => tr_quad(
            i18n,
            "Reset Surface",
            "Reset Surface",
            "重置当前面板",
            "重設目前面板",
            "現在のパネルをリセット",
        ),
        "Make Half-Frame Pair" => tr_quad(
            i18n,
            "Make Half-Frame Pair",
            "Make Half-Frame Pair",
            "合成半格双联",
            "合成半格雙聯",
            "ハーフフレームペア作成",
        ),
        "Make Double Exposure" => tr_quad(
            i18n,
            "Make Double Exposure",
            "Make Double Exposure",
            "合成双重曝光",
            "合成雙重曝光",
            "多重露光を作成",
        ),
        "Contrast & Vibrance Grade" => tr_quad(
            i18n,
            "Contrast & Vibrance Grade",
            "Contrast & Vibrance Grade",
            "对比度与自然饱和度精修",
            "對比度與自然飽和度精修",
            "コントラストと自然な彩度調整",
        ),
        "Initial Portra Grade" => tr_quad(
            i18n,
            "Initial Portra Grade",
            "Initial Portra Grade",
            "初始 Portra 调色",
            "初始 Portra 調色",
            "初期 Portra グレーディング",
        ),
        _ => {
            if let Some(rest) = raw.strip_prefix("Film Exposure ") {
                let pfx = tr_quad(
                    i18n,
                    "Film Exposure",
                    "Film Exposure",
                    "胶片曝光",
                    "軟片曝光",
                    "フィルム露出",
                );
                return format!("{pfx} {rest}");
            }
            let tr = i18n.tr(raw);
            if tr != raw {
                crate::views::strip_xcstrings_note(&tr)
            } else {
                raw.to_owned()
            }
        }
    }
}
