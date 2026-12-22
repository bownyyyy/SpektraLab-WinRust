//! Atomic `ExportWriter`, `SizePage` (all 6 modes, never upscaling), 4-chip `ExportNaming`,
//! ISO 21496-1 + Adobe `hdrgm` XMP + Apple MPF UltraHDR gain-map muxing (`img-parts`),
//! sanitized EXIF + ICC embedding (`sRGB`, `Display P3`, `Adobe RGB (1998)`, `ProPhoto RGB`),
//! and Win11 WIC HEIF (`.heic`) encoder with clean fallback refusal.

use std::collections::HashMap;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use half::f16;
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::codecs::tiff::TiffEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, ImageBuffer, ImageDecoder, ImageEncoder, Luma, Rgb, Rgba};
use img_parts::jpeg::{markers, Jpeg, JpegSegment};
use img_parts::png::{Png, PngChunk};
use img_parts::{Bytes as ImgBytes, ImageEXIF, ImageICC};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use spk_contracts::catalog::StockCatalog;
use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{
    CropState, CubeLutData, ExportColour, ExportFormat, ExportNaming, ExportRecipe, ExportSize,
    FoundMaskKind, FrameEdit, Layer2Params, Lut3dRef, LutEncoding, MaskCombineOp, MaskGeometry,
    MaskLayer, MaskStage, NamingChip, NamingSeparator, PrintSizeMeasure, PrintUnit,
    WatermarkAnchor, WatermarkFill, WatermarkPlacement, WatermarkStage,
};
use spk_contracts::traits::{
    ColorSpaceTarget, ExportJob, ExportOutcome, FoundMaskBitmap, HdrSessionCurve,
};
use spk_contracts::{AssetLocator, SpkError};

use crate::color_chain::{CineonView, ColourSetupCache, OutputTransformer};
use crate::print_sheet::{PrintSheetComposer, DEFAULT_PRINT_SHEET_LIMIT_MP};
use crate::raw_decode::{
    path_to_wide_nul, readback_rgba16f_bytes, upload_rgba16f_bytes, ExifMetadata,
};

mod heif_gain_map;
pub use heif_gain_map::{export_verified_iso_gain_map_heif, probe_iso_heif_gain_map_encoder, IsoHeifGainMap};

pub const SMALLEST_EXPORT_EDGE: u32 = 16;
pub const BANDING_WARNING_PROPHOTO_8BIT: &str = "In 8 bits ProPhoto can band in smooth tones";

const XMP_APP1_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO_21496_APP2_PREFIX: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const MPF_APP2_PREFIX: &[u8] = b"MPF\0";
const HDRGM_NAMESPACE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";

// ============================================================================
// 1. `SizePage` Pixel Sizing & Effective PPI (`SizePage.swift` + `ExportRecipe.swift`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportPlanSize {
    pub width: u32,
    pub height: u32,
    /// Effective PPI written into file metadata (`None` when resolution tagging is off).
    pub tagged_ppi: Option<u32>,
}

/// Computes exact output dimensions `(width, height)` and `tagged_ppi` for any of the 6 [`ExportSize`]
/// modes, **never enlarging past `(orig_w, orig_h)`** (`SizePage.swift` / `PrintMeasure`).
pub fn plan_export_size(
    recipe: &ExportRecipe,
    orig_w: u32,
    orig_h: u32,
    preview_size: Option<(u32, u32)>,
    cap_megapixels: Option<f64>,
) -> Result<ExportPlanSize, SpkError> {
    if orig_w == 0 || orig_h == 0 {
        return Err(SpkError::InvalidParam("Cannot size an empty 0x0 source frame".into()));
    }

    let (cap_w, cap_h) = match cap_megapixels {
        Some(mp) if mp > 0.0 => scale_to_megapixels(orig_w, orig_h, mp),
        _ => (orig_w, orig_h),
    };

    let ppi = recipe.ppi.clamp(72, 1200);

    let (out_w, out_h) = match recipe.size {
        ExportSize::Full => (cap_w, cap_h),
        ExportSize::Megapixels(mp) => scale_to_megapixels(cap_w, cap_h, mp.max(0.01)),
        ExportSize::LongEdge(edge) => {
            let held = edge.max(SMALLEST_EXPORT_EDGE).min(cap_w.max(cap_h));
            scale_to_long_edge(cap_w, cap_h, held)
        }
        ExportSize::ShortEdge(edge) => {
            let held = edge.max(SMALLEST_EXPORT_EDGE).min(cap_w.min(cap_h));
            scale_to_short_edge(cap_w, cap_h, held)
        }
        ExportSize::Preview => preview_size.unwrap_or_else(|| scale_to_long_edge(cap_w, cap_h, 1920)),
        ExportSize::Print(measure) => {
            if measure.is_empty() {
                return Err(SpkError::InvalidParam(
                    "Give the print a width, a height or both.".into(),
                ));
            }
            compute_print_target_pixels(cap_w, cap_h, &measure, ppi)?
        }
    };

    let tagged_ppi = match recipe.size {
        ExportSize::Print(measure) => Some(compute_print_effective_ppi(out_w, out_h, &measure, ppi)),
        _ if recipe.tags_resolution => Some(ppi),
        _ => None,
    };

    Ok(ExportPlanSize {
        width: out_w.max(1),
        height: out_h.max(1),
        tagged_ppi,
    })
}

pub fn scale_to_megapixels(w: u32, h: u32, target_mp: f64) -> (u32, u32) {
    let cur_px = (w as f64) * (h as f64);
    let max_px = target_mp * 1_000_000.0;
    if cur_px <= max_px || max_px <= 0.0 {
        return (w, h);
    }
    let k = (max_px / cur_px).sqrt();
    let nw = ((w as f64) * k).round().max(1.0) as u32;
    let nh = ((h as f64) * k).round().max(1.0) as u32;
    (nw.min(w), nh.min(h))
}

pub fn scale_to_long_edge(w: u32, h: u32, target_long: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= target_long || long == 0 {
        return (w, h);
    }
    let k = (target_long as f64) / (long as f64);
    let nw = ((w as f64) * k).round().max(1.0) as u32;
    let nh = ((h as f64) * k).round().max(1.0) as u32;
    (nw.min(w), nh.min(h))
}

pub fn scale_to_short_edge(w: u32, h: u32, target_short: u32) -> (u32, u32) {
    let short = w.min(h);
    if short <= target_short || short == 0 {
        return (w, h);
    }
    let k = (target_short as f64) / (short as f64);
    let nw = ((w as f64) * k).round().max(1.0) as u32;
    let nh = ((h as f64) * k).round().max(1.0) as u32;
    (nw.min(w), nh.min(h))
}

fn mm_to_px_positive(mm: f64, ppi: u32) -> u32 {
    ((mm.clamp(1.0, 10_000.0) * (ppi as f64)) / 25.4)
        .round()
        .max(1.0) as u32
}

/// Exact port of `PrintMeasure.target` (`ExportRecipe.swift:661-689`).
pub fn compute_print_target_pixels(
    pic_w: u32,
    pic_h: u32,
    box_m: &PrintSizeMeasure,
    ppi: u32,
) -> Result<(u32, u32), SpkError> {
    let landscape = pic_w >= pic_h;
    let long_pic = pic_w.max(pic_h).max(1);
    let short_pic = pic_w.min(pic_h).max(1);

    enum Constraint {
        Long(u32),
        Short(u32),
    }

    let constraint = match (
        box_m.width_mm.filter(|v| v.is_finite() && *v > 0.0),
        box_m.height_mm.filter(|v| v.is_finite() && *v > 0.0),
    ) {
        (None, None) => {
            return Err(SpkError::InvalidParam(
                "Give the print a width, a height or both.".into(),
            ))
        }
        (Some(w_mm), None) => {
            let px = mm_to_px_positive(w_mm, ppi);
            if landscape {
                Constraint::Long(px)
            } else {
                Constraint::Short(px)
            }
        }
        (None, Some(h_mm)) => {
            let px = mm_to_px_positive(h_mm, ppi);
            if landscape {
                Constraint::Short(px)
            } else {
                Constraint::Long(px)
            }
        }
        (Some(a_mm), Some(b_mm)) => {
            let long_px = mm_to_px_positive(a_mm.max(b_mm), ppi);
            let short_px = mm_to_px_positive(a_mm.min(b_mm), ppi);
            let by_long = (long_px as f64) / (long_pic as f64);
            let by_short = (short_px as f64) / (short_pic as f64);
            if by_long <= by_short {
                Constraint::Long(long_px)
            } else {
                Constraint::Short(short_px)
            }
        }
    };

    match constraint {
        Constraint::Long(l) => {
            let least = (((SMALLEST_EXPORT_EDGE as f64) * (long_pic as f64) / (short_pic as f64))
                .ceil() as u32)
                .max(SMALLEST_EXPORT_EDGE);
            Ok(scale_to_long_edge(pic_w, pic_h, l.max(least)))
        }
        Constraint::Short(s) => Ok(scale_to_short_edge(pic_w, pic_h, s.max(SMALLEST_EXPORT_EDGE))),
    }
}

/// Exact port of `PrintMeasure.tag` (`ExportRecipe.swift:702-711`).
pub fn compute_print_effective_ppi(
    out_w: u32,
    out_h: u32,
    box_m: &PrintSizeMeasure,
    asked_ppi: u32,
) -> u32 {
    let w_opt = box_m.width_mm.filter(|v| v.is_finite() && *v > 0.0);
    let h_opt = box_m.height_mm.filter(|v| v.is_finite() && *v > 0.0);
    let (side_w, side_h) = match (w_opt, h_opt) {
        (Some(a), Some(b)) => {
            if out_w >= out_h {
                (Some(a.max(b)), Some(a.min(b)))
            } else {
                (Some(a.min(b)), Some(a.max(b)))
            }
        }
        other => other,
    };

    let mut pairs = Vec::with_capacity(2);
    if let Some(mm) = side_w {
        pairs.push((out_w, mm));
    }
    if let Some(mm) = side_h {
        pairs.push((out_h, mm));
    }
    if pairs.is_empty() {
        return asked_ppi;
    }

    let fits = pairs
        .iter()
        .all(|&(px, mm)| (px as i64) <= (mm_to_px_positive(mm, asked_ppi) as i64) + 1);
    let meets = pairs
        .iter()
        .any(|&(px, mm)| (px as i64) >= (mm_to_px_positive(mm, asked_ppi) as i64) - 1);
    if fits && meets {
        return asked_ppi;
    }

    let needed = pairs
        .iter()
        .map(|&(px, mm)| (px as f64) * 25.4 / mm)
        .fold(0.0f64, f64::max);
    ((needed - 1e-9).ceil() as u32).max(1)
}

/// Formats a millimetre measure in `unit` (`cm` or `in`) with at most 2 decimals and no trailing zeros (`PrintMeasure.text`).
pub fn format_print_measure(mm: f64, unit: PrintUnit) -> String {
    let v = mm / unit.millimetres();
    let mut s = format!("{v:.2}");
    while s.contains('.') && s.ends_with('0') {
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

// ============================================================================
// 2. 4-Chip `ExportNaming` & Collision Avoidance (`ExportNaming.swift`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamingContext {
    pub original_name: String,
    pub film_stock_token: String,
    pub paper_stock_token: String,
    pub date_ymd: String,
    /// Virtual variant index (`>= 2` appends `-2`, `-3`, ...; `None` or `Some(1)` appends nothing).
    pub variant_index: Option<u32>,
}

/// Interactive 4-chip naming state (`order` of all 4 chips + `chosen` active chips, never empty).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NamingChipBoard {
    pub order: [NamingChip; 4],
    pub chosen: Vec<NamingChip>,
    pub separator: NamingSeparator,
}

impl Default for NamingChipBoard {
    fn default() -> Self {
        Self {
            order: [
                NamingChip::OriginalName,
                NamingChip::Film,
                NamingChip::Paper,
                NamingChip::Date,
            ],
            chosen: vec![NamingChip::OriginalName],
            separator: NamingSeparator::Underscore,
        }
    }
}

impl NamingChipBoard {
    pub fn from_export_naming(naming: &ExportNaming) -> Self {
        let all = [
            NamingChip::OriginalName,
            NamingChip::Film,
            NamingChip::Paper,
            NamingChip::Date,
        ];
        let mut order_vec = Vec::with_capacity(4);
        for &c in &naming.chosen {
            if !order_vec.contains(&c) {
                order_vec.push(c);
            }
        }
        for c in all {
            if !order_vec.contains(&c) {
                order_vec.push(c);
            }
        }
        let chosen = if naming.chosen.is_empty() {
            vec![NamingChip::OriginalName]
        } else {
            order_vec
                .iter()
                .copied()
                .filter(|c| naming.chosen.contains(c))
                .collect()
        };
        Self {
            order: [order_vec[0], order_vec[1], order_vec[2], order_vec[3]],
            chosen,
            separator: naming.separator,
        }
    }

    pub fn to_export_naming(&self) -> ExportNaming {
        ExportNaming {
            chosen: self
                .order
                .iter()
                .copied()
                .filter(|c| self.chosen.contains(c))
                .collect(),
            separator: self.separator,
        }
    }

    pub fn is_on(&self, chip: NamingChip) -> bool {
        self.chosen.contains(&chip)
    }

    /// Toggles `chip`; refuses to turn off the last active chip (`ExportRecipe.swift:398-405`).
    pub fn toggle(&mut self, chip: NamingChip) {
        if self.chosen.contains(&chip) {
            if self.chosen.len() <= 1 {
                return;
            }
            self.chosen.retain(|&c| c != chip);
        } else {
            let mut next = Vec::with_capacity(4);
            for &c in &self.order {
                if self.chosen.contains(&c) || c == chip {
                    next.push(c);
                }
            }
            self.chosen = next;
        }
    }

    /// Drags `moving` onto `before` (`ExportRecipe.swift:408-413`).
    pub fn move_before(&mut self, moving: NamingChip, before: NamingChip) {
        if moving == before {
            return;
        }
        let Some(from) = self.order.iter().position(|&c| c == moving) else { return };
        let Some(to) = self.order.iter().position(|&c| c == before) else { return };
        let mut v = self.order.to_vec();
        v.remove(from);
        let insert_idx = if from < to { to - 1 } else { to };
        v.insert(insert_idx, moving);
        self.order = [v[0], v[1], v[2], v[3]];
        self.chosen = self
            .order
            .iter()
            .copied()
            .filter(|c| self.chosen.contains(c))
            .collect();
    }

    pub fn shift(&mut self, chip: NamingChip, step: isize) {
        let Some(from) = self.order.iter().position(|&c| c == chip) else { return };
        let to = (from as isize) + step;
        if !(0..4).contains(&to) {
            return;
        }
        self.order.swap(from, to as usize);
        self.chosen = self
            .order
            .iter()
            .copied()
            .filter(|c| self.chosen.contains(c))
            .collect();
    }
}

/// Strips leading maker (`Kodak`, `Fujifilm`, `Fuji`, `Ilford`) and optional `Professional`,
/// joining words with `_` (`"Kodak Portra 400"` -> `"Portra_400"`, `ExportRecipe.swift:448-451`).
pub fn stock_naming_token(display_name: &str) -> String {
    let trimmed = display_name.trim();
    let mut rest = trimmed;
    for maker in ["Kodak ", "Fujifilm ", "Fuji ", "Ilford "] {
        if let Some(after) = rest.strip_prefix(maker) {
            rest = after.trim_start();
            if let Some(after_prof) = rest.strip_prefix("Professional ") {
                rest = after_prof.trim_start();
            }
            break;
        }
    }
    rest.split_whitespace().collect::<Vec<_>>().join("_")
}

/// Builds a [`NamingContext`] from source path, `FrameEdit`, optional `StockCatalog`, and EXIF capture date.
pub fn build_naming_context(
    source_path: &Path,
    edit: &FrameEdit,
    catalog: Option<&StockCatalog>,
    exif: &ExifMetadata,
    variant_index: Option<u32>,
) -> NamingContext {
    let original_name = source_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Untitled")
        .to_owned();

    let (film_token, paper_token) = if !edit.applies_film() {
        (String::new(), String::new())
    } else {
        let film_entry = catalog.and_then(|c| c.get(&edit.film_stock));
        let film_name = film_entry
            .map(|s| stock_naming_token(&s.name))
            .unwrap_or_else(|| edit.film_stock.clone());
        let is_positive = film_entry.is_some_and(|s| s.is_slide());

        let paper_name = if edit.scan_film || is_positive {
            String::new()
        } else if edit.digital_intermediate {
            "Digital_Intermediate".to_owned()
        } else {
            catalog
                .and_then(|c| c.get(&edit.print_stock))
                .map(|s| stock_naming_token(&s.name))
                .unwrap_or_else(|| edit.print_stock.clone())
        };
        (film_name, paper_name)
    };

    let date_ymd = exif
        .capture_date_ymd()
        .unwrap_or_else(current_utc_date_ymd);

    NamingContext {
        original_name,
        film_stock_token: film_token,
        paper_stock_token: paper_token,
        date_ymd,
        variant_index,
    }
}

fn current_utc_date_ymd() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    // Civil-from-days (Howard Hinnant algorithm)
    let z = secs.div_euclid(86_400) + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u32;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}")
}

/// Formats the sanitized filename stem (without extension) from `ExportNaming` + `NamingContext`.
pub fn format_export_stem(naming: &ExportNaming, ctx: &NamingContext) -> String {
    let active = if naming.chosen.is_empty() {
        vec![NamingChip::OriginalName]
    } else {
        naming.chosen.clone()
    };

    let mut parts = Vec::with_capacity(active.len());
    for chip in active {
        let piece = match chip {
            NamingChip::OriginalName => ctx.original_name.as_str(),
            NamingChip::Film => ctx.film_stock_token.as_str(),
            NamingChip::Paper => ctx.paper_stock_token.as_str(),
            NamingChip::Date => ctx.date_ymd.as_str(),
        };
        if !piece.trim().is_empty() {
            parts.push(piece.trim());
        }
    }

    let joined = parts.join(naming.separator.as_str());
    let mut name = if joined.is_empty() {
        ctx.original_name.clone()
    } else {
        joined
    };
    if let Some(v) = ctx.variant_index {
        if v > 1 {
            name.push_str(&format!("-{v}"));
        }
    }

    // Sanitize illegal Windows/POSIX filename characters (`ExportRecipe.swift:442-443` + Win32)
    name.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            _ => c,
        })
        .collect::<String>()
        .trim_end_matches(['.', ' '])
        .to_owned()
}

/// Formats `<stem>[_preview].<ext>` and resolves disk collisions with `-2`, `-3`, ... suffixes.
pub fn resolve_export_destination_path(
    folder: &Path,
    recipe: &ExportRecipe,
    ctx: &NamingContext,
    format_override: Option<ExportFormat>,
) -> PathBuf {
    let mut stem = format_export_stem(&recipe.naming, ctx);
    if stem.is_empty() {
        stem = "Export".to_owned();
    }
    if matches!(recipe.size, ExportSize::Preview) {
        stem.push_str("_preview");
    }
    let ext = format_override.unwrap_or(recipe.format).file_extension();
    let candidate = folder.join(format!("{stem}.{ext}"));
    if !candidate.exists() {
        return candidate;
    }
    for suffix in 2..100_000u32 {
        let next = folder.join(format!("{stem}-{suffix}.{ext}"));
        if !next.exists() {
            return next;
        }
    }
    folder.join(format!("{stem}-{}.{ext}", Uuid::new_v4()))
}

// ============================================================================
// 3. Layer 2 Export Grading (`Layer2Export.swift`), Local Masks, 3D LUT, `print_crop` & Watermarks
// ============================================================================

/// Optional pre-detected subject/person bitmaps for `MaskGeometry::Found` during export.
#[derive(Clone, Debug, Default)]
pub struct ExportFoundMaskSet {
    pub subject: Option<FoundMaskBitmap>,
    pub all_people: Option<FoundMaskBitmap>,
    pub person_instances: Vec<FoundMaskBitmap>,
}

impl ExportFoundMaskSet {
    pub fn resolve(&self, kind: FoundMaskKind) -> Option<&FoundMaskBitmap> {
        match kind {
            FoundMaskKind::Subject => self.subject.as_ref(),
            FoundMaskKind::AllPeople => self.all_people.as_ref(),
            FoundMaskKind::PersonInstance(i) => self.person_instances.get(i),
        }
    }
}

/// Runtime LUT, Watermark, Found-Mask, and CineonView resources passed from `SpkRawIoService` into export.
#[derive(Default)]
pub struct ExportResourceContext<'a> {
    pub cineon_view: Option<&'a CineonView>,
    pub luts_by_id: Option<&'a HashMap<String, CubeLutData>>,
    pub luts_dir: Option<&'a Path>,
    pub watermarks_by_id: Option<&'a HashMap<String, (u32, u32, Vec<u8>)>>,
    pub watermarks_dir: Option<&'a Path>,
    pub found_masks: Option<&'a ExportFoundMaskSet>,
}

pub fn is_layer2_neutral(l2: &Layer2Params) -> bool {
    if !l2.enabled {
        return true;
    }
    is_layer2_sliders_neutral(l2)
        && l2
            .lut
            .as_ref()
            .is_none_or(|r| !r.enabled || r.intensity.abs() < 1e-5)
}

pub fn is_layer2_sliders_neutral(l2: &Layer2Params) -> bool {
    l2.temperature.abs() < 1e-5
        && l2.tint.abs() < 1e-5
        && l2.exposure.abs() < 1e-5
        && l2.contrast.abs() < 1e-5
        && l2.brightness.abs() < 1e-5
        && l2.highlights.abs() < 1e-5
        && l2.shadows.abs() < 1e-5
        && l2.whites.abs() < 1e-5
        && l2.blacks.abs() < 1e-5
        && l2.vibrance.abs() < 1e-5
        && l2.saturation.abs() < 1e-5
        && l2.vignette_amount.abs() < 1e-5
        && l2.hsl.iter().all(|b| {
            b.hue.abs() < 1e-5 && b.saturation.abs() < 1e-5 && b.luminance.abs() < 1e-5
        })
        && (l2.channel_mixer.r_from_r - 100.0).abs() < 1e-5
        && l2.channel_mixer.r_from_g.abs() < 1e-5
        && l2.channel_mixer.r_from_b.abs() < 1e-5
        && l2.channel_mixer.g_from_r.abs() < 1e-5
        && (l2.channel_mixer.g_from_g - 100.0).abs() < 1e-5
        && l2.channel_mixer.g_from_b.abs() < 1e-5
        && l2.channel_mixer.b_from_r.abs() < 1e-5
        && l2.channel_mixer.b_from_g.abs() < 1e-5
        && (l2.channel_mixer.b_from_b - 100.0).abs() < 1e-5
        && l2.wheels.is_neutral()
        && l2.curve.is_identity()
}

pub fn is_crop_identity(c: &CropState) -> bool {
    c.crop_x.abs() < 1e-5
        && c.crop_y.abs() < 1e-5
        && (c.crop_w - 1.0).abs() < 1e-5
        && (c.crop_h - 1.0).abs() < 1e-5
        && c.rotation_deg.abs() < 1e-5
        && (c.quarter_turns % 4) == 0
        && !c.flip_h
        && !c.flip_v
}

#[inline]
fn l2_luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

#[inline]
fn l2_tone_pos(l: f32, mid_grey: f32) -> f32 {
    let mut m = mid_grey.clamp(0.0, 1.0);
    if m <= 0.0 || m >= 1.0 {
        m = 0.5;
    }
    if l <= m {
        0.5 * l / m
    } else {
        0.5 + 0.5 * (l - m) / (1.0 - m)
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct ExportLutPrecomp {
    convert: u32,
    curve: u32,
    n: usize,
    in_r: [f32; 3],
    in_g: [f32; 3],
    in_b: [f32; 3],
    out_r: [f32; 3],
    out_g: [f32; 3],
    out_b: [f32; 3],
    dmin: [f32; 3],
    dmax: [f32; 3],
    scale: [f32; 3],
    intensity: f32,
}

impl ExportLutPrecomp {
    fn from_lut(lut: &CubeLutData, intensity_0_to_1: f32) -> Self {
        let primaries_to_xyz = |r: [f64; 2], g: [f64; 2], b: [f64; 2], w: [f64; 2]| -> [[f64; 3]; 3] {
            let xyz = |c: [f64; 2]| [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]];
            let cr = xyz(r);
            let cg = xyz(g);
            let cb = xyz(b);
            let cw = xyz(w);
            let m = [
                [cr[0], cg[0], cb[0]],
                [cr[1], cg[1], cb[1]],
                [cr[2], cg[2], cb[2]],
            ];
            let inv = crate::raw_decode::mat3_inv(&m).unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
            let s = crate::raw_decode::mat3_vec(&inv, cw);
            [
                [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
                [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
                [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
            ]
        };
        let d65 = [0.3127, 0.3290];
        let p3 = primaries_to_xyz([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], d65);
        let rec709 = primaries_to_xyz([0.640, 0.330], [0.300, 0.600], [0.150, 0.060], d65);
        let inv_p3 = crate::raw_decode::mat3_inv(&p3).unwrap();
        let inv_rec709 = crate::raw_decode::mat3_inv(&rec709).unwrap();

        let (convert, curve, into, back) = match lut.encoding {
            LutEncoding::DisplayP3 => (
                0u32,
                0u32,
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ),
            LutEncoding::SRgb => (
                1u32,
                0u32,
                crate::raw_decode::mat3_mul(&inv_rec709, &p3),
                crate::raw_decode::mat3_mul(&inv_p3, &rec709),
            ),
            LutEncoding::Rec709 => (
                1u32,
                1u32,
                crate::raw_decode::mat3_mul(&inv_rec709, &p3),
                crate::raw_decode::mat3_mul(&inv_p3, &rec709),
            ),
        };
        let top = (lut.size.saturating_sub(1)) as f32;
        let dmin = lut.domain_min;
        let dmax = lut.domain_max;
        Self {
            convert,
            curve,
            n: lut.size as usize,
            in_r: [into[0][0] as f32, into[0][1] as f32, into[0][2] as f32],
            in_g: [into[1][0] as f32, into[1][1] as f32, into[1][2] as f32],
            in_b: [into[2][0] as f32, into[2][1] as f32, into[2][2] as f32],
            out_r: [back[0][0] as f32, back[0][1] as f32, back[0][2] as f32],
            out_g: [back[1][0] as f32, back[1][1] as f32, back[1][2] as f32],
            out_b: [back[2][0] as f32, back[2][1] as f32, back[2][2] as f32],
            dmin,
            dmax,
            scale: [
                top / (dmax[0] - dmin[0]),
                top / (dmax[1] - dmin[1]),
                top / (dmax[2] - dmin[2]),
            ],
            intensity: intensity_0_to_1.clamp(0.0, 1.0),
        }
    }

    /// Exact `l2_lut_apply` (`layer2_export.wgsl` & `Layer2LUT.swift:116-135`), preserving Display P3 <-> sRGB/Rec.709
    /// gamut conversion, sign-preserving transfer, `[domain_min, domain_max]` trilinear lookup, and out-of-domain residual.
    #[inline]
    fn eval(&self, c_in: [f32; 3], lut: &CubeLutData) -> [f32; 3] {
        let c = [
            if c_in[0].is_nan() { 0.0 } else { c_in[0] },
            if c_in[1].is_nan() { 0.0 } else { c_in[1] },
            if c_in[2].is_nan() { 0.0 } else { c_in[2] },
        ];
        let decode = |v: f32, curve: u32| -> f32 {
            let a = v.abs();
            let s = if v < 0.0 { -1.0 } else { 1.0 };
            let l = if curve == 1 {
                if a <= 0.0 { 0.0 } else { a.powf(2.4) }
            } else if a <= 0.04045 {
                a / 12.92
            } else {
                ((a + 0.055) / 1.055).powf(2.4)
            };
            s * l
        };
        let encode = |l: f32, curve: u32| -> f32 {
            let a = l.abs();
            let s = if l < 0.0 { -1.0 } else { 1.0 };
            let v = if curve == 1 {
                if a <= 0.0 { 0.0 } else { a.powf(1.0 / 2.4) }
            } else if a <= 0.0031308 {
                a * 12.92
            } else {
                1.055 * a.powf(1.0 / 2.4) - 0.055
            };
            s * v
        };
        let dot3 = |r: [f32; 3], v: [f32; 3]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];

        let mut e = c;
        if self.convert != 0 {
            let lin = [decode(c[0], 0), decode(c[1], 0), decode(c[2], 0)];
            let t = [dot3(self.in_r, lin), dot3(self.in_g, lin), dot3(self.in_b, lin)];
            e = [encode(t[0], self.curve), encode(t[1], self.curve), encode(t[2], self.curve)];
        }
        let k = [
            e[0].clamp(self.dmin[0], self.dmax[0]),
            e[1].clamp(self.dmin[1], self.dmax[1]),
            e[2].clamp(self.dmin[2], self.dmax[2]),
        ];
        let n = self.n;
        let top = (n - 1) as f32;
        let p = [
            ((k[0] - self.dmin[0]) * self.scale[0]).clamp(0.0, top),
            ((k[1] - self.dmin[1]) * self.scale[1]).clamp(0.0, top),
            ((k[2] - self.dmin[2]) * self.scale[2]).clamp(0.0, top),
        ];
        let i0 = [
            (p[0].floor() as usize).min(n.saturating_sub(2)),
            (p[1].floor() as usize).min(n.saturating_sub(2)),
            (p[2].floor() as usize).min(n.saturating_sub(2)),
        ];
        let f = [p[0] - i0[0] as f32, p[1] - i0[1] as f32, p[2] - i0[2] as f32];
        let i1 = [i0[0] + 1, i0[1] + 1, i0[2] + 1];
        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let idx = 3 * (r + n * (g + n * b));
            [lut.values_rgb[idx], lut.values_rgb[idx + 1], lut.values_rgb[idx + 2]]
        };
        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        };
        let x00 = lerp3(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), f[0]);
        let x10 = lerp3(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), f[0]);
        let x01 = lerp3(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), f[0]);
        let x11 = lerp3(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f[0]);
        let looked = lerp3(lerp3(x00, x10, f[1]), lerp3(x01, x11, f[1]), f[2]);
        let mut o = [
            looked[0] + (e[0] - k[0]),
            looked[1] + (e[1] - k[1]),
            looked[2] + (e[2] - k[2]),
        ];
        if self.convert != 0 {
            let lin = [decode(o[0], self.curve), decode(o[1], self.curve), decode(o[2], self.curve)];
            let t = [dot3(self.out_r, lin), dot3(self.out_g, lin), dot3(self.out_b, lin)];
            o = [encode(t[0], 0), encode(t[1], 0), encode(t[2], 0)];
        }
        let w = self.intensity;
        if w >= 1.0 {
            o
        } else {
            [c[0] + (o[0] - c[0]) * w, c[1] + (o[1] - c[1]) * w, c[2] + (o[2] - c[2]) * w]
        }
    }
}

fn load_spklut_from_dir(dir: &Path, id: &str) -> Option<CubeLutData> {
    let spk_path = dir.join(format!("{id}.spklut"));
    let raw = std::fs::read(&spk_path).ok()?;
    let mut encoding = LutEncoding::SRgb;
    if let Ok(idx_bytes) = std::fs::read(dir.join("index.json")) {
        if let Ok(serde_json::Value::Object(top)) = serde_json::from_slice(&idx_bytes) {
            if let Some(serde_json::Value::Array(list)) = top.get("luts") {
                for entry in list {
                    if entry.get("id").and_then(serde_json::Value::as_str) == Some(id) {
                        if let Some(enc_val) = entry.get("encoding") {
                            if let Ok(parsed_enc) = serde_json::from_value::<LutEncoding>(enc_val.clone()) {
                                encoding = parsed_enc;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }
    CubeLutData::from_spklut_bytes(&raw, encoding, Some(id))
}

fn parse_cube_file_for_export(path: &Path) -> Option<CubeLutData> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut size: Option<usize> = None;
    let mut dmin = [0.0f32; 3];
    let mut dmax = [1.0f32; 3];
    let mut vals = Vec::new();
    for raw_line in text.lines() {
        let stripped = match raw_line.find('#') {
            Some(pos) => &raw_line[..pos],
            None => raw_line,
        }
        .trim();
        if stripped.is_empty() {
            continue;
        }
        let up = stripped.to_ascii_uppercase();
        if up.starts_with("TITLE") {
            continue;
        }
        if up.starts_with("LUT_1D_SIZE") {
            return None;
        }
        if up.starts_with("LUT_3D_INPUT_RANGE") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() == 2 && nums[1] > nums[0] {
                dmin = [nums[0]; 3];
                dmax = [nums[1]; 3];
            }
            continue;
        }
        if up.starts_with("LUT_3D_SIZE") {
            let n: usize = stripped.split_whitespace().nth(1)?.parse().ok()?;
            if !(2..=129).contains(&n) {
                return None;
            }
            size = Some(n);
            vals.reserve(n * n * n * 3);
            continue;
        }
        if up.starts_with("DOMAIN_MIN") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() == 3 {
                dmin = [nums[0], nums[1], nums[2]];
            }
            continue;
        }
        if up.starts_with("DOMAIN_MAX") {
            let nums: Vec<f32> = stripped
                .split_whitespace()
                .skip(1)
                .filter_map(|t| t.parse::<f32>().ok())
                .collect();
            if nums.len() == 3 {
                dmax = [nums[0], nums[1], nums[2]];
            }
            continue;
        }
        let mut parts = stripped.split_whitespace();
        if let (Some(rs), Some(gs), Some(bs), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        {
            vals.push(rs.parse::<f32>().ok()?);
            vals.push(gs.parse::<f32>().ok()?);
            vals.push(bs.parse::<f32>().ok()?);
        }
    }
    let n = size?;
    if vals.len() != n * n * n * 3 {
        return None;
    }
    let (final_n, final_vals) = if n <= CubeLutData::MAX_SIZE as usize {
        (n as u32, vals)
    } else {
        let dst_n = CubeLutData::MAX_SIZE as usize;
        let top_dst = (dst_n - 1) as f32;
        let top_src = (n - 1) as f32;
        let mut resampled = Vec::with_capacity(dst_n * dst_n * dst_n * 3);
        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let base = 3 * (r + n * (g + n * b));
            [vals[base], vals[base + 1], vals[base + 2]]
        };
        for bi in 0..dst_n {
            let fz = (bi as f32 / top_dst) * top_src;
            let z0 = (fz.floor() as usize).min(n - 1);
            let z1 = (z0 + 1).min(n - 1);
            let tz = fz - z0 as f32;
            for gi in 0..dst_n {
                let fy = (gi as f32 / top_dst) * top_src;
                let y0 = (fy.floor() as usize).min(n - 1);
                let y1 = (y0 + 1).min(n - 1);
                let ty = fy - y0 as f32;
                for ri in 0..dst_n {
                    let fx = (ri as f32 / top_dst) * top_src;
                    let x0 = (fx.floor() as usize).min(n - 1);
                    let x1 = (x0 + 1).min(n - 1);
                    let tx = fx - x0 as f32;
                    let c000 = at(x0, y0, z0);
                    let c100 = at(x1, y0, z0);
                    let c010 = at(x0, y1, z0);
                    let c110 = at(x1, y1, z0);
                    let c001 = at(x0, y0, z1);
                    let c101 = at(x1, y0, z1);
                    let c011 = at(x0, y1, z1);
                    let c111 = at(x1, y1, z1);
                    for ch in 0..3 {
                        let c00 = c000[ch] + (c100[ch] - c000[ch]) * tx;
                        let c10 = c010[ch] + (c110[ch] - c010[ch]) * tx;
                        let c01 = c001[ch] + (c101[ch] - c001[ch]) * tx;
                        let c11 = c011[ch] + (c111[ch] - c011[ch]) * tx;
                        let c0 = c00 + (c10 - c00) * ty;
                        let c1 = c01 + (c11 - c01) * ty;
                        resampled.push(c0 + (c1 - c0) * tz);
                    }
                }
            }
        }
        (CubeLutData::MAX_SIZE, resampled)
    };
    CubeLutData::new(final_n, dmin, dmax, LutEncoding::SRgb, final_vals)
}

pub fn resolve_export_cube_lut(
    lref: &Lut3dRef,
    ctx: &ExportResourceContext<'_>,
) -> Option<CubeLutData> {
    if !lref.enabled || lref.intensity <= 1e-5 {
        return None;
    }
    if let Some(hit) = ctx.luts_by_id.and_then(|m| m.get(&lref.id).cloned()) {
        return Some(hit);
    }
    if let Some(dir) = ctx.luts_dir {
        if let Some(hit) = load_spklut_from_dir(dir, &lref.id) {
            return Some(hit);
        }
    }
    if let Ok(local_appdata) = std::env::var("LOCALAPPDATA") {
        let default_dir = spk_contracts::identity::data_dir_under(Path::new(&local_appdata)).join("LUTs");
        if let Some(hit) = load_spklut_from_dir(&default_dir, &lref.id) {
            return Some(hit);
        }
    }
    for candidate_str in [lref.id.as_str(), lref.name.as_str()] {
        let p = Path::new(candidate_str);
        if p.is_file() {
            if let Ok(raw) = std::fs::read(p) {
                if let Some(lut) = CubeLutData::from_spklut_bytes(&raw, LutEncoding::SRgb, None) {
                    return Some(lut);
                }
            }
            if let Some(lut) = parse_cube_file_for_export(p) {
                return Some(lut);
            }
        }
    }
    None
}

#[inline]
fn export_canonical_plane_size(src_w: u32, src_h: u32) -> (u32, u32) {
    const MAX_MASK_EDGE: u32 = 4096;
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    let long = sw.max(sh);
    if long <= MAX_MASK_EDGE {
        return (sw, sh);
    }
    let scale = (MAX_MASK_EDGE as f64) / (long as f64);
    if sw >= sh {
        (MAX_MASK_EDGE, ((sh as f64 * scale).round() as u32).max(1))
    } else {
        (((sw as f64 * scale).round() as u32).max(1), MAX_MASK_EDGE)
    }
}

#[inline]
fn sample_export_mask_u16_bilinear(plane: &[u16], w: u32, h: u32, s: f32, t: f32) -> f32 {
    if w == 0 || h == 0 || plane.len() < (w as usize) * (h as usize) {
        return 0.0;
    }
    let wf = w as f32;
    let hf = h as f32;
    let x = (s * wf - 0.5).clamp(0.0, wf - 1.0);
    let y = (t * hf - 0.5).clamp(0.0, hf - 1.0);
    let x0f = x.floor();
    let y0f = y.floor();
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = x0f as usize;
    let y0 = y0f as usize;
    let wu = w as usize;
    let x1 = (x0 + 1).min(wu - 1);
    let y1 = (y0 + 1).min((h as usize) - 1);
    let a = plane[y0 * wu + x0] as f32;
    let b = plane[y0 * wu + x1] as f32;
    let c = plane[y1 * wu + x0] as f32;
    let d = plane[y1 * wu + x1] as f32;
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    (top + (bot - top) * ty) * (1.0 / 65535.0)
}

/// Maps pixel `(ox, oy)` on the cropped/downsized picture `(pic_w, pic_h)` back to normalized
/// `[0, 1]` coordinates `(s, t)` on the uncut source `(uncut_w, uncut_h)` so canonical `MaskStage::Finished`
/// planes align identically under any `print_crop` or export downsize!
#[inline]
fn map_export_pixel_to_uncut_uv(
    ox: u32,
    oy: u32,
    pic_w: u32,
    pic_h: u32,
    uncut_w: u32,
    uncut_h: u32,
    print_crop: &CropState,
) -> (f32, f32) {
    let u_pic = ((ox as f32) + 0.5) / (pic_w.max(1) as f32);
    let v_pic = ((oy as f32) + 0.5) / (pic_h.max(1) as f32);
    if is_crop_identity(print_crop) {
        return (u_pic, v_pic);
    }

    let sw = uncut_w.max(1);
    let sh = uncut_h.max(1);
    let cx = print_crop.crop_x.clamp(0.0, 0.99);
    let cy = print_crop.crop_y.clamp(0.0, 0.99);
    let rw = print_crop.crop_w.clamp(0.01, 1.0 - cx);
    let rh = print_crop.crop_h.clamp(0.01, 1.0 - cy);
    let x0 = ((cx * (sw as f32)).round() as u32).min(sw - 1);
    let y0 = ((cy * (sh as f32)).round() as u32).min(sh - 1);
    let bw = ((rw * (sw as f32)).round() as u32).clamp(1, sw - x0) as f32;
    let bh = ((rh * (sh as f32)).round() as u32).clamp(1, sh - y0) as f32;

    let qt = print_crop.quarter_turns % 4;
    let out_w_full = if qt % 2 == 1 { bh } else { bw };
    let out_h_full = if qt % 2 == 1 { bw } else { bh };
    let qx = u_pic * out_w_full - 0.5;
    let qy = v_pic * out_h_full - 0.5;

    let (mut bx, mut by) = match qt {
        1 => (bw - 1.0 - qy, qx),
        2 => (bw - 1.0 - qx, bh - 1.0 - qy),
        3 => (qy, bh - 1.0 - qx),
        _ => (qx, qy),
    };
    if print_crop.flip_h {
        bx = bw - 1.0 - bx;
    }
    if print_crop.flip_v {
        by = bh - 1.0 - by;
    }
    let ux = (x0 as f32) + bx + 0.5;
    let uy = (y0 as f32) + by + 0.5;
    let (fx, fy) = if print_crop.rotation_deg.abs() > 1e-4 {
        let rad = -print_crop.rotation_deg.to_radians();
        let (sin_r, cos_r) = rad.sin_cos();
        let center_x = (x0 as f32) + 0.5 * bw;
        let center_y = (y0 as f32) + 0.5 * bh;
        let dx = ux - center_x;
        let dy = uy - center_y;
        (center_x + dx * cos_r - dy * sin_r, center_y + dx * sin_r + dy * cos_r)
    } else {
        (ux, uy)
    };
    (
        (fx / (sw as f32)).clamp(0.0, 1.0),
        (fy / (sh as f32)).clamp(0.0, 1.0),
    )
}

/// Deterministic zero-DLL subject & person saliency fallback for `MaskGeometry::Found` on uncut ROMM ProPhoto pixels.
fn detect_export_found_masks_fallback(
    gpu: &GpuContext,
    transformer: &OutputTransformer,
    setups: &ColourSetupCache,
    uncut_prophoto: &GpuImageHandle,
) -> ExportFoundMaskSet {
    let Ok(to_srgb) = setups.output_transform_setup("ProPhoto RGB", "sRGB", false) else {
        return ExportFoundMaskSet::default();
    };
    let Ok(srgb_rgba) = transformer.transform_to_u8_rgba(gpu, uncut_prophoto, &to_srgb) else {
        return ExportFoundMaskSet::default();
    };
    let sw = uncut_prophoto.width as usize;
    let sh = uncut_prophoto.height as usize;
    if sw == 0 || sh == 0 || srgb_rgba.len() < sw * sh * 4 {
        return ExportFoundMaskSet::default();
    }
    let max_a = 256usize;
    let long = sw.max(sh);
    let (aw, ah) = if long <= max_a {
        (sw, sh)
    } else if sw >= sh {
        (max_a, ((sh * max_a + sw / 2) / sw).max(1))
    } else {
        (((sw * max_a + sh / 2) / sh).max(1), max_a)
    };

    let srgb_lin = |u: u8| -> f32 {
        let v = (u as f32) / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let mut lab = vec![[0.0f32; 3]; aw * ah];
    let mut rgb_n = vec![[0.0f32; 3]; aw * ah];
    for ay in 0..ah {
        let y0 = (ay * sh) / ah;
        let y1 = (((ay + 1) * sh) / ah).max(y0 + 1).min(sh);
        for ax in 0..aw {
            let x0 = (ax * sw) / aw;
            let x1 = (((ax + 1) * sw) / aw).max(x0 + 1).min(sw);
            let (mut sr, mut sg, mut sb, mut cnt) = (0u32, 0u32, 0u32, 0u32);
            for y in y0..y1 {
                for x in x0..x1 {
                    let off = (y * sw + x) * 4;
                    sr += srgb_rgba[off] as u32;
                    sg += srgb_rgba[off + 1] as u32;
                    sb += srgb_rgba[off + 2] as u32;
                    cnt += 1;
                }
            }
            let r8 = ((sr + cnt / 2) / cnt.max(1)) as u8;
            let g8 = ((sg + cnt / 2) / cnt.max(1)) as u8;
            let b8 = ((sb + cnt / 2) / cnt.max(1)) as u8;
            rgb_n[ay * aw + ax] = [r8 as f32 / 255.0, g8 as f32 / 255.0, b8 as f32 / 255.0];
            let r = srgb_lin(r8);
            let g = srgb_lin(g8);
            let b = srgb_lin(b8);
            let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
            let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
            let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
            let f = |t: f32| if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 };
            let (fx, fy, fz) = (f(x), f(y), f(z));
            lab[ay * aw + ax] = [(116.0 * fy - 16.0).max(0.0), 500.0 * (fx - fy), 200.0 * (fy - fz)];
        }
    }

    let border = (aw.min(ah) / 12).max(1);
    let mut border_pts = Vec::new();
    for y in 0..ah {
        for x in 0..aw {
            if x < border || x + border >= aw || y < border || y + border >= ah {
                border_pts.push(lab[y * aw + x]);
            }
        }
    }
    if border_pts.is_empty() {
        border_pts.push(lab[0]);
    }
    let k_clusters = 4usize.min(border_pts.len());
    let mut centers: Vec<[f32; 3]> = (0..k_clusters)
        .map(|i| border_pts[(i * (border_pts.len() - 1)) / k_clusters.saturating_sub(1).max(1)])
        .collect();
    for _ in 0..5 {
        let mut sums = vec![[0.0f32; 3]; k_clusters];
        let mut counts = vec![0u32; k_clusters];
        for pt in &border_pts {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let d = (pt[0] - c[0]).powi(2) + (pt[1] - c[1]).powi(2) + (pt[2] - c[2]).powi(2);
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            for ch in 0..3 {
                sums[best][ch] += pt[ch];
            }
            counts[best] += 1;
        }
        for ci in 0..k_clusters {
            if counts[ci] > 0 {
                let inv = 1.0 / (counts[ci] as f32);
                centers[ci] = [sums[ci][0] * inv, sums[ci][1] * inv, sums[ci][2] * inv];
            }
        }
    }

    let mut sal = vec![0.0f32; aw * ah];
    let mut max_bg = 0.0f32;
    for (i, p) in lab.iter().enumerate() {
        let mut best_d = f32::INFINITY;
        for c in &centers {
            let d = ((p[0] - c[0]).powi(2) + ((p[1] - c[1]) * 1.35).powi(2) + ((p[2] - c[2]) * 1.35).powi(2)).sqrt();
            if d < best_d {
                best_d = d;
            }
        }
        sal[i] = best_d;
        if best_d > max_bg {
            max_bg = best_d;
        }
    }
    if max_bg <= 1.5 {
        return ExportFoundMaskSet::default();
    }
    for y in 0..ah {
        let ny = ((y as f32 + 0.5) / (ah as f32) - 0.5) * 2.0;
        for x in 0..aw {
            let nx = ((x as f32 + 0.5) / (aw as f32) - 0.5) * 2.0;
            let prior = (1.0 - 0.28 * (nx * nx + ny * ny) * 0.5).clamp(0.45, 1.0);
            sal[y * aw + x] = ((sal[y * aw + x] / max_bg) * prior).clamp(0.0, 1.0);
        }
    }
    let mean_sal = sal.iter().sum::<f32>() / (sal.len().max(1) as f32);
    let thr = (mean_sal * 1.15).clamp(0.25, 0.75);
    let subj_u8: Vec<u8> = sal
        .iter()
        .map(|&v| (smoothstep(thr - 0.12, thr + 0.12, v) * 255.0).round() as u8)
        .collect();
    let people_u8: Vec<u8> = sal
        .iter()
        .zip(rgb_n.iter())
        .zip(lab.iter())
        .map(|((&s, rgb), l)| {
            let skin_like = l[0] > 20.0 && l[1] > 2.0 && l[2] > 4.0 && rgb[0] > rgb[2];
            let p = if skin_like { (s * 1.25).min(1.0) } else { s * 0.7 };
            (smoothstep(thr - 0.10, thr + 0.15, p) * 255.0).round() as u8
        })
        .collect();

    let subject_bmp = FoundMaskBitmap {
        width: aw as u32,
        height: ah as u32,
        alpha_u8: subj_u8,
        detector_revision: "spk-saliency-v1".into(),
        instance_index: None,
    };
    let people_bmp = FoundMaskBitmap {
        width: aw as u32,
        height: ah as u32,
        alpha_u8: people_u8.clone(),
        detector_revision: "spk-saliency-v1".into(),
        instance_index: None,
    };
    let inst0 = FoundMaskBitmap {
        width: aw as u32,
        height: ah as u32,
        alpha_u8: people_u8,
        detector_revision: "spk-saliency-v1".into(),
        instance_index: Some(0),
    };
    ExportFoundMaskSet {
        subject: Some(subject_bmp),
        all_people: Some(people_bmp),
        person_instances: vec![inst0],
    }
}

/// Exact canonical 16-bit local-mask baker (`MaskBaker.swift` / `mask_baker.wgsl` parity) for export.
fn bake_export_mask_u16(
    layer: &MaskLayer,
    plane_w: u32,
    plane_h: u32,
    found_set: Option<&ExportFoundMaskSet>,
) -> Vec<u16> {
    let pw = plane_w.max(1);
    let ph = plane_h.max(1);
    let n_pixels = (pw as usize) * (ph as usize);
    let enabled_parts: Vec<_> = layer.parts.iter().filter(|p| p.enabled).collect();
    if enabled_parts.is_empty() {
        return vec![if layer.inverted { 65535u16 } else { 0u16 }; n_pixels];
    }

    let long_edge = pw.max(ph).max(1) as f32;
    let ax = (pw as f32) / long_edge;
    let ay = (ph as f32) / long_edge;
    let kx = (pw as f32) / ax.max(1e-6);
    let ky = (ph as f32) / ay.max(1e-6);
    let pw_u = pw as usize;

    let s01 = |t: f32| t * t * (3.0 - 2.0 * t);
    let smooth_edges = |e0: f32, e1: f32, x: f32| -> f32 {
        if e0 == e1 {
            if x < e0 { 0.0 } else { 1.0 }
        } else {
            s01(((x - e0) / (e1 - e0)).clamp(0.0, 1.0))
        }
    };

    let mut accum_m = vec![0.0f32; n_pixels];
    let mut part_cov = vec![0.0f32; n_pixels];

    for part in enabled_parts {
        part_cov.fill(0.0);
        let mut intrinsic_invert_handled = false;
        match &part.geometry {
            MaskGeometry::Linear(g) => {
                intrinsic_invert_handled = true;
                let a = [g.start[0] * ax, g.start[1] * ay];
                let d = [g.end[0] * ax - a[0], g.end[1] * ay - a[1]];
                let l2 = d[0] * d[0] + d[1] * d[1];
                for gy in 0..ph {
                    let py = ((gy as f32) + 0.5) / (ph as f32) * ay;
                    for gx in 0..pw {
                        let px = ((gx as f32) + 0.5) / (pw as f32) * ax;
                        let mut v = if l2 > 0.0 {
                            let dot = (px - a[0]) * d[0] + (py - a[1]) * d[1];
                            1.0 - s01((dot / l2).clamp(0.0, 1.0))
                        } else {
                            0.0
                        };
                        if part.inverted {
                            v = 1.0 - v;
                        }
                        part_cov[(gy as usize) * pw_u + (gx as usize)] = v;
                    }
                }
            }
            MaskGeometry::Radial(g) => {
                intrinsic_invert_handled = true;
                let theta = (g.angle_deg as f64) * std::f64::consts::PI / 180.0;
                let cos_a = theta.cos() as f32;
                let sin_a = theta.sin() as f32;
                let cx = g.center[0] * ax;
                let cy = g.center[1] * ay;
                let rx = g.radius_x.max(1e-9);
                let ry = g.radius_y.max(1e-9);
                let inner = 1.0 - g.feather.clamp(0.0, 1.0);
                let comb_invert = g.invert ^ part.inverted;
                for gy in 0..ph {
                    let qy = ((gy as f32) + 0.5) / (ph as f32) * ay - cy;
                    for gx in 0..pw {
                        let qx = ((gx as f32) + 0.5) / (pw as f32) * ax - cx;
                        let u_r = qx * cos_a + qy * sin_a;
                        let v_r = -qx * sin_a + qy * cos_a;
                        let dist = ((u_r / rx) * (u_r / rx) + (v_r / ry) * (v_r / ry)).sqrt();
                        let mut v = 1.0 - smooth_edges(inner, 1.0, dist);
                        if comb_invert {
                            v = 1.0 - v;
                        }
                        part_cov[(gy as usize) * pw_u + (gx as usize)] = v;
                    }
                }
            }
            MaskGeometry::Brush(strokes) => {
                for stroke in strokes {
                    if stroke.points.is_empty() {
                        continue;
                    }
                    let r_metric = stroke.radius.max(1e-4);
                    let step = (0.1 * r_metric).max(1e-4);
                    let mut dabs = Vec::with_capacity(stroke.points.len() * 4 + 1);
                    let p0 = [stroke.points[0][0] * ax, stroke.points[0][1] * ay];
                    dabs.push(p0);
                    let mut prev = p0;
                    let mut dist_to_next = step;
                    for pt in &stroke.points[1..] {
                        let cur = [pt[0] * ax, pt[1] * ay];
                        let dx = cur[0] - prev[0];
                        let dy = cur[1] - prev[1];
                        let mut seg_len = (dx * dx + dy * dy).sqrt();
                        if seg_len <= 1e-8 {
                            continue;
                        }
                        let ux = dx / seg_len;
                        let uy = dy / seg_len;
                        let mut cursor = prev;
                        while seg_len >= dist_to_next {
                            cursor = [cursor[0] + ux * dist_to_next, cursor[1] + uy * dist_to_next];
                            dabs.push(cursor);
                            seg_len -= dist_to_next;
                            dist_to_next = step;
                        }
                        dist_to_next -= seg_len;
                        prev = cur;
                    }

                    let f_clamped = stroke.flow.clamp(0.0, 1.0);
                    let alpha0 = if f_clamped <= 0.0 {
                        0.0
                    } else if f_clamped >= 1.0 {
                        1.0
                    } else {
                        1.0 - (1.0 - f_clamped as f64).powf(1.0 / 20.0) as f32
                    };
                    if alpha0 <= 0.0 {
                        continue;
                    }
                    let radius_px = (r_metric * long_edge).max(0.5);
                    let r_lim = radius_px + 0.5;
                    let hardness = (1.0 - stroke.feather.clamp(0.0, 1.0)).clamp(0.0, 1.0);

                    for c in &dabs {
                        let cx = c[0] * kx;
                        let cy = c[1] * ky;
                        let x0 = ((cx - r_lim).floor().max(0.0) as u32).min(pw - 1);
                        let y0 = ((cy - r_lim).floor().max(0.0) as u32).min(ph - 1);
                        let x1 = ((cx + r_lim + 1.0).ceil().max(1.0) as u32).min(pw);
                        let y1 = ((cy + r_lim + 1.0).ceil().max(1.0) as u32).min(ph);
                        for py in y0..y1 {
                            let dy = (py as f32) + 0.5 - cy;
                            if dy.abs() > r_lim {
                                continue;
                            }
                            let row_off = (py as usize) * pw_u;
                            for px in x0..x1 {
                                let dx = (px as f32) + 0.5 - cx;
                                if dx.abs() > r_lim {
                                    continue;
                                }
                                let rho = (dx * dx + dy * dy).sqrt() / radius_px;
                                if rho >= 1.0 && hardness < 1.0 {
                                    continue;
                                }
                                let a = alpha0 * (1.0 - smooth_edges(hardness, 1.0, rho));
                                if a <= 0.0 {
                                    continue;
                                }
                                let slot = &mut part_cov[row_off + (px as usize)];
                                let cur_v = slot.clamp(0.0, 1.0);
                                *slot = if stroke.erase {
                                    cur_v * (1.0 - a)
                                } else {
                                    cur_v + a * (1.0 - cur_v)
                                };
                            }
                        }
                    }
                }
            }
            MaskGeometry::Found { kind, .. } => {
                intrinsic_invert_handled = true;
                if let Some(pic) = found_set.and_then(|fs| fs.resolve(*kind)) {
                    if pic.width > 0
                        && pic.height > 0
                        && pic.alpha_u8.len() >= (pic.width as usize) * (pic.height as usize)
                    {
                        let sw = pic.width as f32;
                        let sh = pic.height as f32;
                        let sw_u = pic.width as usize;
                        let sh_u = pic.height as usize;
                        for gy in 0..ph {
                            let t = ((gy as f32) + 0.5) / (ph as f32);
                            let y = (t * sh - 0.5).clamp(0.0, sh - 1.0);
                            let y0 = y.floor() as usize;
                            let y1 = (y0 + 1).min(sh_u - 1);
                            let ty = y - (y0 as f32);
                            for gx in 0..pw {
                                let s = ((gx as f32) + 0.5) / (pw as f32);
                                let x = (s * sw - 0.5).clamp(0.0, sw - 1.0);
                                let x0 = x.floor() as usize;
                                let x1 = (x0 + 1).min(sw_u - 1);
                                let tx = x - (x0 as f32);
                                let a = pic.alpha_u8[y0 * sw_u + x0] as f32;
                                let b = pic.alpha_u8[y0 * sw_u + x1] as f32;
                                let c = pic.alpha_u8[y1 * sw_u + x0] as f32;
                                let d = pic.alpha_u8[y1 * sw_u + x1] as f32;
                                let top = a + (b - a) * tx;
                                let bot = c + (d - c) * tx;
                                let mut v = (top + (bot - top) * ty) * (1.0 / 255.0);
                                if part.inverted {
                                    v = 1.0 - v;
                                }
                                part_cov[(gy as usize) * pw_u + (gx as usize)] = v;
                            }
                        }
                    } else if part.inverted {
                        part_cov.fill(1.0);
                    }
                } else if part.inverted {
                    part_cov.fill(1.0);
                }
            }
        }

        let fold_invert = part.inverted && !intrinsic_invert_handled;
        for (acc, &raw_k) in accum_m.iter_mut().zip(part_cov.iter()) {
            let a = *acc;
            let mut k = raw_k.clamp(0.0, 1.0);
            if fold_invert {
                k = 1.0 - k;
            }
            let v = match part.op {
                MaskCombineOp::Add => a + k - a * k,
                MaskCombineOp::Subtract => a * (1.0 - k),
                MaskCombineOp::Intersect => a * k,
            };
            *acc = v.clamp(0.0, 1.0);
        }
    }

    let metric_sigma = if layer.feather <= 0.0 {
        0.0
    } else if layer.feather <= 1.0 {
        layer.feather
    } else {
        (layer.feather / 100.0) * 0.05
    };
    let sigma_px = metric_sigma * long_edge;
    if sigma_px > 1e-3 {
        let radius = (3.0 * sigma_px)
            .ceil()
            .min(long_edge)
            .min(256.0)
            .max(1.0) as isize;
        let k_exp = -0.5 / (sigma_px * sigma_px).max(1e-8);
        let weights: Vec<f32> = (-radius..=radius)
            .map(|o| (k_exp * ((o * o) as f32)).exp())
            .collect();
        let inv_wsum = 1.0 / weights.iter().sum::<f32>().max(1e-12);

        let w_isize = pw as isize;
        for y in 0..ph as usize {
            let row = &accum_m[y * pw_u..(y + 1) * pw_u];
            let dst = &mut part_cov[y * pw_u..(y + 1) * pw_u];
            for x in 0..pw_u {
                let mut sum = 0.0f32;
                for (wi, o) in (-radius..=radius).enumerate() {
                    let sx = ((x as isize) + o).clamp(0, w_isize - 1) as usize;
                    sum += weights[wi] * row[sx];
                }
                dst[x] = sum * inv_wsum;
            }
        }
        let h_isize = ph as isize;
        for y in 0..ph as usize {
            for x in 0..pw_u {
                let mut sum = 0.0f32;
                for (wi, o) in (-radius..=radius).enumerate() {
                    let sy = ((y as isize) + o).clamp(0, h_isize - 1) as usize;
                    sum += weights[wi] * part_cov[sy * pw_u + x];
                }
                accum_m[y * pw_u + x] = sum * inv_wsum;
            }
        }
    }

    accum_m
        .into_iter()
        .map(|raw| {
            let mut v = raw.clamp(0.0, 1.0);
            if layer.inverted {
                v = 1.0 - v;
            }
            (v * 65535.0 + 0.5).floor().clamp(0.0, 65535.0) as u16
        })
        .collect()
}

struct BakedExportLocalLayer {
    plane_u16: Vec<u16>,
    plane_w: u32,
    plane_h: u32,
    opacity: f32,
    d0: [f32; 4],
    d1: [f32; 4],
    d2: [f32; 3],
}

/// Evaluates exact `layer2_export.wgsl` (`l2_local_block` + `l2_tone` + `HSL` + `ChannelMixer`
/// + `ColourWheels` + `5x256 Curves` + `Vignette` + `.cube` 3D LUT) in Display P3 16-bit space.
#[allow(clippy::too_many_arguments)]
fn apply_layer2_in_display_p3(
    pixels: &mut [[f32; 4]],
    width: u32,
    height: u32,
    uncut_w: u32,
    uncut_h: u32,
    print_crop: &CropState,
    raw_l2: &Layer2Params,
    local_layers: &[BakedExportLocalLayer],
    active_lut: Option<(&CubeLutData, f32)>,
) {
    let l2 = raw_l2.clamped();
    if !l2.enabled {
        return;
    }

    let base_wb = l2.wb_gain();
    let base_exp_gain = if l2.exposure == 0.0 {
        1.0
    } else {
        (2.0f64.powf(l2.exposure as f64)) as f32
    };
    let base_contrast = l2.contrast / 100.0;
    let base_brightness = l2.brightness / 100.0;
    let base_shadows = l2.shadows / 100.0;
    let base_highlights = l2.highlights / 100.0;
    let base_black_pt = l2.shader_black_point();
    let base_white_pt = l2.shader_white_point();
    let base_sat = 1.0 + l2.saturation / 100.0;
    let base_vib = l2.vibrance / 100.0;
    let mid_grey = Layer2Params::DISPLAY_MID_GREY;

    let base0 = [l2.exposure, l2.contrast, l2.brightness, l2.highlights];
    let base1 = [l2.shadows, -l2.blacks, l2.whites, l2.saturation];
    let base2 = [l2.vibrance, l2.temperature, l2.tint];

    let hsl_active = l2
        .hsl
        .iter()
        .any(|b| b.hue.abs() > 1e-5 || b.saturation.abs() > 1e-5 || b.luminance.abs() > 1e-5);
    let hue_k = (30.0 * std::f64::consts::PI / 180.0 / 100.0) as f32;
    let hsl_hue: [f32; 8] = std::array::from_fn(|i| l2.hsl[i].hue * hue_k);
    let hsl_sat: [f32; 8] = std::array::from_fn(|i| l2.hsl[i].saturation * 0.01);
    let hsl_lum: [f32; 8] = std::array::from_fn(|i| l2.hsl[i].luminance * 0.01);

    let cm = l2.channel_mixer;
    let mixer_active = (cm.r_from_r - 100.0).abs() > 1e-5
        || cm.r_from_g.abs() > 1e-5
        || cm.r_from_b.abs() > 1e-5
        || cm.g_from_r.abs() > 1e-5
        || (cm.g_from_g - 100.0).abs() > 1e-5
        || cm.g_from_b.abs() > 1e-5
        || cm.b_from_r.abs() > 1e-5
        || cm.b_from_g.abs() > 1e-5
        || (cm.b_from_b - 100.0).abs() > 1e-5;
    let mix_r = [cm.r_from_r * 0.01, cm.r_from_g * 0.01, cm.r_from_b * 0.01];
    let mix_g = [cm.g_from_r * 0.01, cm.g_from_g * 0.01, cm.g_from_b * 0.01];
    let mix_b = [cm.b_from_r * 0.01, cm.b_from_g * 0.01, cm.b_from_b * 0.01];

    let wheel_vec = |w: spk_contracts::model::ColourWheelValue| -> ([f32; 3], f32) {
        let rgb = if w.saturation.abs() < 1e-6 {
            [0.0, 0.0, 0.0]
        } else {
            let h = (w.hue_deg as f64) * std::f64::consts::PI / 180.0;
            let two_pi_3 = 2.0 * std::f64::consts::PI / 3.0;
            let s = (w.saturation.clamp(0.0, 100.0) / 100.0) * 0.25;
            [
                (h.cos() as f32) * s,
                ((h - two_pi_3).cos() as f32) * s,
                ((h + two_pi_3).cos() as f32) * s,
            ]
        };
        (rgb, (w.luma.clamp(-100.0, 100.0) / 100.0) * 0.25)
    };
    let (cb_m, lum_m) = wheel_vec(l2.wheels.master);
    let (cb_s, lum_s) = wheel_vec(l2.wheels.shadows);
    let (cb_mid, lum_mid) = wheel_vec(l2.wheels.midtones);
    let (cb_h, lum_h) = wheel_vec(l2.wheels.highlights);
    let wheels_active = cb_m.iter().any(|&v| v != 0.0)
        || cb_s.iter().any(|&v| v != 0.0)
        || cb_mid.iter().any(|&v| v != 0.0)
        || cb_h.iter().any(|&v| v != 0.0)
        || lum_m != 0.0
        || lum_s != 0.0
        || lum_mid != 0.0
        || lum_h != 0.0;

    let curves_active = !l2.curve.is_identity();
    let curve_lut = l2.curve.bake_table();
    let eval_curve = |x: f32, row: usize| -> f32 {
        let v = x.clamp(0.0, 1.0) * 255.0;
        let i0 = (v as usize).min(254);
        let f = v - (i0 as f32);
        curve_lut[row][i0] + (curve_lut[row][i0 + 1] - curve_lut[row][i0]) * f
    };

    let vig_amt = l2.vignette_amount / 100.0;
    let vig_mid = (l2.vignette_midpoint / 100.0).clamp(0.0, 1.0);
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;
    let lut_precomp = active_lut.map(|(lut, inten)| (ExportLutPrecomp::from_lut(lut, inten), lut));

    pixels
        .par_chunks_mut(width as usize)
        .enumerate()
        .for_each(|(y, row)| {
            let uv_y = ((y as f32) + 0.5) / h_f;
            for (x, px) in row.iter_mut().enumerate() {
                let uv_x = ((x as f32) + 0.5) / w_f;
                // Quantize input to 16-bit Display P3 page precision (`Layer2Export.swift:221`)
                let mut c = [
                    (px[0].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                    (px[1].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                    (px[2].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                ];

                // 0. Local Finished Masks (`l2_local_block`, up to 8 `uint16` planes)
                let mut wb = base_wb;
                let mut exp_gain = base_exp_gain;
                let mut contrast = base_contrast;
                let mut brightness = base_brightness;
                let mut shadows = base_shadows;
                let mut highlights = base_highlights;
                let mut black_pt = base_black_pt;
                let mut white_pt = base_white_pt;
                let mut sat = base_sat;
                let mut vib = base_vib;

                if !local_layers.is_empty() {
                    let (s_src, t_src) = map_export_pixel_to_uncut_uv(
                        x as u32,
                        y as u32,
                        width,
                        height,
                        uncut_w,
                        uncut_h,
                        print_crop,
                    );
                    let mut acc0 = [0.0f32; 4];
                    let mut acc1 = [0.0f32; 4];
                    let mut acc2 = [0.0f32; 3];
                    for layer in local_layers.iter().take(MaskLayer::MAX_ACTIVE_PER_STAGE) {
                        let m = sample_export_mask_u16_bilinear(
                            &layer.plane_u16,
                            layer.plane_w,
                            layer.plane_h,
                            s_src,
                            t_src,
                        );
                        let k = layer.opacity * m;
                        if k != 0.0 {
                            for i in 0..4 {
                                acc0[i] += k * layer.d0[i];
                                acc1[i] += k * layer.d1[i];
                            }
                            for i in 0..3 {
                                acc2[i] += k * layer.d2[i];
                            }
                        }
                    }
                    if acc0[0] != 0.0 {
                        exp_gain = 2.0f32.powf(base0[0] + acc0[0]);
                    }
                    if acc0[1] != 0.0 {
                        contrast = (base0[1] + acc0[1]) / 100.0;
                    }
                    if acc0[2] != 0.0 {
                        brightness = (base0[2] + acc0[2]) / 100.0;
                    }
                    if acc0[3] != 0.0 {
                        highlights = (base0[3] + acc0[3]) / 100.0;
                    }
                    if acc1[0] != 0.0 {
                        shadows = (base1[0] + acc1[0]) / 100.0;
                    }
                    if acc1[1] != 0.0 {
                        black_pt = (base1[1] + acc1[1]) / 100.0;
                    }
                    if acc1[2] != 0.0 {
                        white_pt = (base1[2] + acc1[2]) / 100.0;
                    }
                    if acc1[3] != 0.0 {
                        sat = 1.0 + (base1[3] + acc1[3]) / 100.0;
                    }
                    if acc2[0] != 0.0 {
                        vib = (base2[0] + acc2[0]) / 100.0;
                    }
                    if acc2[1] != 0.0 || acc2[2] != 0.0 {
                        let tt = (base2[1] + acc2[1]) / 100.0;
                        let g = (base2[2] + acc2[2]) / 100.0;
                        wb = [1.0 + 0.18 * tt, 1.0 - 0.12 * g, 1.0 - 0.18 * tt];
                    }
                }

                // 1. WB
                c[0] *= wb[0];
                c[1] *= wb[1];
                c[2] *= wb[2];

                // 2. Exposure / Contrast / Brightness
                if exp_gain != 1.0 {
                    for ch in &mut c {
                        let lin = if *ch <= 0.0 { 0.0 } else { ch.powf(2.2) * exp_gain };
                        *ch = if lin <= 0.0 { 0.0 } else { lin.powf(1.0 / 2.2) };
                    }
                }
                if contrast != 0.0 {
                    let k = 1.0 + contrast * 1.2;
                    for ch in &mut c {
                        *ch = (*ch - mid_grey) * k + mid_grey;
                    }
                }
                if brightness != 0.0 {
                    let p = 1.0 / (1.0 + brightness * 0.8);
                    for ch in &mut c {
                        *ch = if *ch <= 0.0 { 0.0 } else { ch.powf(p) };
                    }
                }

                // 3. Shadows & Highlights (unclamped `l2_tone_pos`, matching `layer2_export.wgsl`)
                let mut l = l2_tone_pos(l2_luma(c), mid_grey);
                if shadows != 0.0 {
                    let ws = (1.0 - l) * (1.0 - l);
                    for ch in &mut c {
                        *ch += shadows * 0.25 * ws * (1.0 - *ch);
                    }
                }
                if highlights != 0.0 {
                    let wh = l * l;
                    for ch in &mut c {
                        let span = if highlights > 0.0 { 1.0 - *ch } else { *ch };
                        *ch += highlights * 0.25 * wh * span;
                    }
                }

                // 4. Black & White Point
                let denom = (1.0 - black_pt - white_pt).max(0.05);
                for ch in &mut c {
                    *ch = (*ch - black_pt) / denom;
                }

                // 5. Saturation FIRST
                l = l2_luma(c);
                if sat != 1.0 {
                    for ch in &mut c {
                        *ch = l + (*ch - l) * sat;
                    }
                }

                // 5b-5d. Vibrance, HSL, Channel Mixer
                let mut moved = false;
                if vib != 0.0 {
                    let mx = c[0].max(c[1]).max(c[2]);
                    let mn = c[0].min(c[1]).min(c[2]);
                    let cur_s = if mx > 1e-4 { ((mx - mn) / mx).clamp(0.0, 1.0) } else { 0.0 };
                    let lum = l2_luma(c);
                    let factor = (1.0 + vib * (1.0 - cur_s)).max(0.0);
                    for ch in &mut c {
                        *ch = lum + (*ch - lum) * factor;
                    }
                    moved = true;
                }
                if hsl_active {
                    let lum = l2_luma(c);
                    let d = [c[0] - lum, c[1] - lum, c[2] - lum];
                    let px_c = d[0] - 0.5 * (d[1] + d[2]);
                    let py_c = 0.8660254 * (d[1] - d[2]);
                    let chroma = (px_c * px_c + py_c * py_c).sqrt();
                    if chroma >= 1e-6 {
                        let mut h_deg = py_c.atan2(px_c) * 57.29577951;
                        if h_deg < 0.0 {
                            h_deg += 360.0;
                        }
                        const CENTRES: [f32; 9] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0, 360.0];
                        let mut idx = 0usize;
                        while idx < 7 && h_deg >= CENTRES[idx + 1] {
                            idx += 1;
                        }
                        let j = (idx + 1) % 8;
                        let mut t = ((h_deg - CENTRES[idx]) / (CENTRES[idx + 1] - CENTRES[idx])).clamp(0.0, 1.0);
                        t = t * t * (3.0 - 2.0 * t);
                        let turn = hsl_hue[idx] + (hsl_hue[j] - hsl_hue[idx]) * t;
                        let sc = (1.0 + hsl_sat[idx] + (hsl_sat[j] - hsl_sat[idx]) * t).max(0.0);
                        let lift = hsl_lum[idx] + (hsl_lum[j] - hsl_lum[idx]) * t;
                        let (sn, cs) = turn.sin_cos();
                        let qx = (px_c * cs - py_c * sn) * sc;
                        let qy = (px_c * sn + py_c * cs) * sc;
                        let q_gb = qy / 0.8660254;
                        let s_gb = -2.0 * 0.2126 * qx - (0.7152 - 0.0722) * q_gb;
                        let lift_gain = 1.0 + 0.5 * lift * smoothstep(0.0, 0.2, chroma);
                        c = [
                            (lum + qx + 0.5 * s_gb) * lift_gain,
                            (lum + 0.5 * (s_gb + q_gb)) * lift_gain,
                            (lum + 0.5 * (s_gb - q_gb)) * lift_gain,
                        ];
                    }
                    moved = true;
                }
                if mixer_active {
                    c = [
                        mix_r[0] * c[0] + mix_r[1] * c[1] + mix_r[2] * c[2],
                        mix_g[0] * c[0] + mix_g[1] * c[1] + mix_g[2] * c[2],
                        mix_b[0] * c[0] + mix_b[1] * c[1] + mix_b[2] * c[2],
                    ];
                    moved = true;
                }
                if moved {
                    l = l2_luma(c);
                }

                // 6. Colour Wheels
                if wheels_active {
                    let ls = l2_tone_pos(l, mid_grey).clamp(0.0, 1.0);
                    let ws = (1.0 - ls) * (1.0 - ls);
                    let wh = ls * ls;
                    let wm = (1.0 - ws - wh).max(0.0);
                    for k in 0..3 {
                        c[k] += cb_m[k] + cb_s[k] * ws + cb_mid[k] * wm + cb_h[k] * wh;
                    }
                    let l_scale = 1.0 + lum_m + lum_s * ws + lum_mid * wm + lum_h * wh;
                    for ch in &mut c {
                        *ch *= l_scale;
                    }
                }

                // 7. Curves (Luma -> RGB -> R, G, B)
                if curves_active {
                    for ch in &mut c {
                        *ch = ch.clamp(0.0, 1.0);
                    }
                    let ly = l2_luma(c);
                    let ly2 = eval_curve(ly, 1);
                    let ratio = if ly > 1e-4 { ly2 / ly } else { 1.0 };
                    for ch in &mut c {
                        *ch = (*ch * ratio).clamp(0.0, 1.0);
                    }
                    c = [eval_curve(c[0], 0), eval_curve(c[1], 0), eval_curve(c[2], 0)];
                    c = [eval_curve(c[0], 2), eval_curve(c[1], 3), eval_curve(c[2], 4)];
                }

                // 8. Vignette
                if vig_amt != 0.0 {
                    let dx = (uv_x - 0.5) * 2.0;
                    let dy = (uv_y - 0.5) * 2.0;
                    let d = dx.hypot(dy);
                    let fall = smoothstep(vig_mid * 1.2, 1.5, d);
                    let g = 1.0 + vig_amt * fall * 0.9;
                    for ch in &mut c {
                        *ch *= g;
                    }
                }

                // 9. `.cube` 3D LUT (`l2_lut_apply`: Display P3 <-> sRGB/Rec.709, trilinear, out-of-domain residual)
                if let Some((ref precomp, lut_data)) = lut_precomp {
                    c = precomp.eval(c, lut_data);
                }

                px[0] = c[0];
                px[1] = c[1];
                px[2] = c[2];
            }
        });
}

fn crop_and_resize_rgba_f32(
    src: &[[f32; 4]],
    src_w: u32,
    src_h: u32,
    print_crop: &CropState,
    target_size: Option<(u32, u32)>,
) -> (Vec<[f32; 4]>, u32, u32) {
    // 1. Apply finished-picture `print_crop` if active
    let (cropped, cw, ch) = if is_crop_identity(print_crop) {
        (src.to_vec(), src_w, src_h)
    } else {
        let cx = print_crop.crop_x.clamp(0.0, 0.99);
        let cy = print_crop.crop_y.clamp(0.0, 0.99);
        let rw = print_crop.crop_w.clamp(0.01, 1.0 - cx);
        let rh = print_crop.crop_h.clamp(0.01, 1.0 - cy);
        let x0 = ((cx * (src_w as f32)).round() as u32).min(src_w - 1);
        let y0 = ((cy * (src_h as f32)).round() as u32).min(src_h - 1);
        let bw = ((rw * (src_w as f32)).round() as u32).clamp(1, src_w - x0);
        let bh = ((rh * (src_h as f32)).round() as u32).clamp(1, src_h - y0);

        let qt = print_crop.quarter_turns % 4;
        let out_w = if qt % 2 == 1 { bh } else { bw };
        let out_h = if qt % 2 == 1 { bw } else { bh };
        let mut cut = vec![[0.0f32; 4]; (out_w * out_h) as usize];

        let rad = -print_crop.rotation_deg.to_radians();
        let (sin_r, cos_r) = rad.sin_cos();
        let center_x = (x0 as f32) + 0.5 * (bw as f32);
        let center_y = (y0 as f32) + 0.5 * (bh as f32);

        for oy in 0..out_h {
            for ox in 0..out_w {
                let (mut bx, mut by) = match qt {
                    1 => (bw - 1 - oy, ox),
                    2 => (bw - 1 - ox, bh - 1 - oy),
                    3 => (oy, bh - 1 - ox),
                    _ => (ox, oy),
                };
                if print_crop.flip_h {
                    bx = bw - 1 - bx;
                }
                if print_crop.flip_v {
                    by = bh - 1 - by;
                }
                let ux = (x0 + bx) as f32 + 0.5;
                let uy = (y0 + by) as f32 + 0.5;
                let (fx, fy) = if print_crop.rotation_deg.abs() > 1e-4 {
                    let dx = ux - center_x;
                    let dy = uy - center_y;
                    (center_x + dx * cos_r - dy * sin_r, center_y + dx * sin_r + dy * cos_r)
                } else {
                    (ux, uy)
                };
                let sx = (fx - 0.5).clamp(0.0, (src_w - 1) as f32);
                let sy = (fy - 0.5).clamp(0.0, (src_h - 1) as f32);
                let ix0 = sx.floor() as u32;
                let iy0 = sy.floor() as u32;
                let ix1 = (ix0 + 1).min(src_w - 1);
                let iy1 = (iy0 + 1).min(src_h - 1);
                let tx = sx - (ix0 as f32);
                let ty = sy - (iy0 as f32);
                let p00 = src[(iy0 * src_w + ix0) as usize];
                let p10 = src[(iy0 * src_w + ix1) as usize];
                let p01 = src[(iy1 * src_w + ix0) as usize];
                let p11 = src[(iy1 * src_w + ix1) as usize];
                let mut out_px = [0.0f32; 4];
                for c in 0..4 {
                    let top = p00[c] + (p10[c] - p00[c]) * tx;
                    let bot = p01[c] + (p11[c] - p01[c]) * tx;
                    out_px[c] = top + (bot - top) * ty;
                }
                cut[(oy * out_w + ox) as usize] = out_px;
            }
        }
        (cut, out_w, out_h)
    };

    // 2. Resize to `target_size` if smaller than `(cw, ch)` (never upscaling!)
    let Some((tw, th)) = target_size else {
        return (cropped, cw, ch);
    };
    let eff_w = tw.min(cw).max(1);
    let eff_h = th.min(ch).max(1);
    if eff_w == cw && eff_h == ch {
        return (cropped, cw, ch);
    }

    // Area-weighted downsample
    let mut resized = vec![[0.0f32; 4]; (eff_w * eff_h) as usize];
    resized
        .par_chunks_mut(eff_w as usize)
        .enumerate()
        .for_each(|(oy, row)| {
            let sy0 = (oy as f32) * (ch as f32) / (eff_h as f32);
            let sy1 = ((oy + 1) as f32) * (ch as f32) / (eff_h as f32);
            let iy0 = sy0.floor() as u32;
            let iy1 = (sy1.ceil() as u32).min(ch);
            for (ox, slot) in row.iter_mut().enumerate() {
                let sx0 = (ox as f32) * (cw as f32) / (eff_w as f32);
                let sx1 = ((ox + 1) as f32) * (cw as f32) / (eff_w as f32);
                let ix0 = sx0.floor() as u32;
                let ix1 = (sx1.ceil() as u32).min(cw);
                let mut acc = [0.0f32; 4];
                let mut wt = 0.0f32;
                for sy in iy0..iy1 {
                    let wy = ((sy + 1) as f32).min(sy1) - (sy as f32).max(sy0);
                    for sx in ix0..ix1 {
                        let wx = ((sx + 1) as f32).min(sx1) - (sx as f32).max(sx0);
                        let w = (wx * wy).max(1e-6);
                        let p = cropped[(sy * cw + sx) as usize];
                        for k in 0..4 {
                            acc[k] += p[k] * w;
                        }
                        wt += w;
                    }
                }
                let inv = 1.0 / wt.max(1e-6);
                *slot = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
            }
        });
    (resized, eff_w, eff_h)
}

fn resolve_export_watermark_origin(
    anchor: WatermarkAnchor,
    offset_x: f32,
    offset_y: f32,
    canvas_w: u32,
    canvas_h: u32,
    mark_w: u32,
    mark_h: u32,
) -> (i32, i32) {
    let cw = canvas_w as f32;
    let ch = canvas_h as f32;
    let mw = mark_w as f32;
    let mh = mark_h as f32;
    let margin = (cw.min(ch) * 0.03).round();

    let base_x = match anchor {
        WatermarkAnchor::TopLeft | WatermarkAnchor::MiddleLeft | WatermarkAnchor::BottomLeft => margin,
        WatermarkAnchor::TopCenter | WatermarkAnchor::Center | WatermarkAnchor::BottomCenter => 0.5 * (cw - mw),
        WatermarkAnchor::TopRight | WatermarkAnchor::MiddleRight | WatermarkAnchor::BottomRight => cw - mw - margin,
    };
    let base_y = match anchor {
        WatermarkAnchor::TopLeft | WatermarkAnchor::TopCenter | WatermarkAnchor::TopRight => margin,
        WatermarkAnchor::MiddleLeft | WatermarkAnchor::Center | WatermarkAnchor::MiddleRight => 0.5 * (ch - mh),
        WatermarkAnchor::BottomLeft | WatermarkAnchor::BottomCenter | WatermarkAnchor::BottomRight => ch - mh - margin,
    };
    let dx = if offset_x.abs() <= 1.5 { offset_x * cw } else { offset_x };
    let dy = if offset_y.abs() <= 1.5 { offset_y * ch } else { offset_y };
    ((base_x + dx).round() as i32, (base_y + dy).round() as i32)
}

fn export_glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '@' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110],
        '©' => [0b01110, 0b10001, 0b10110, 0b10100, 0b10110, 0b10001, 0b01110],
        ' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10101, 0b10101, 0b10101, 0b10001, 0b11111],
    }
}

fn load_system_watermark_fonts() -> &'static (Option<ab_glyph::FontArc>, Option<ab_glyph::FontArc>, Option<ab_glyph::FontArc>) {
    static FONTS: std::sync::OnceLock<(Option<ab_glyph::FontArc>, Option<ab_glyph::FontArc>, Option<ab_glyph::FontArc>)> =
        std::sync::OnceLock::new();
    FONTS.get_or_init(|| {
        let windir = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
            .join("Fonts");
        let try_load = |names: &[&str]| -> Option<ab_glyph::FontArc> {
            for n in names {
                if let Ok(bytes) = std::fs::read(windir.join(n)) {
                    if let Ok(font) = ab_glyph::FontArc::try_from_vec(bytes) {
                        return Some(font);
                    }
                }
            }
            None
        };
        let regular = try_load(&["segoeui.ttf", "arial.ttf", "calibri.ttf"]);
        let bold = try_load(&["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]);
        let cjk = try_load(&["simhei.ttf", "msyh.ttc", "simsun.ttc"]);
        (regular, bold, cjk)
    })
}

fn rasterize_export_text_watermark(
    content: &str,
    bold: bool,
    colour_rgba: [u8; 4],
    target_height_px: u32,
) -> Option<(u32, u32, Vec<u8>)> {
    let trimmed: String = content.chars().take(128).collect();
    if trimmed.trim().is_empty() {
        return None;
    }

    // Try high-precision `ab_glyph` outline rasterization from `%WINDIR%\Fonts` first
    let (reg_f, bold_f, cjk_f) = load_system_watermark_fonts();
    let primary_opt = if bold { bold_f.as_ref().or(reg_f.as_ref()) } else { reg_f.as_ref() };
    if let Some(primary) = primary_opt {
        use ab_glyph::{Font, PxScale, ScaleFont};
        let px_scale = PxScale::from((target_height_px.max(8) as f32) * 1.18);
        let scaled_prim = primary.as_scaled(px_scale);
        let scaled_cjk = cjk_f.as_ref().map(|f| f.as_scaled(px_scale));

        let mut pen_x = 0.0f32;
        let ascent = scaled_prim.ascent();
        let mut positioned: Vec<(ab_glyph::OutlinedGlyph, bool)> = Vec::new();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for ch in trimmed.chars() {
            let gid_p = primary.glyph_id(ch);
            let use_cjk = gid_p.0 == 0 && scaled_cjk.is_some();
            if use_cjk {
                let sc = scaled_cjk.as_ref().unwrap();
                let mut g = sc.scaled_glyph(ch);
                g.position = ab_glyph::point(pen_x, ascent);
                let adv = sc.h_advance(g.id);
                if let Some(og) = sc.outline_glyph(g) {
                    let bb = og.px_bounds();
                    min_x = min_x.min(bb.min.x);
                    min_y = min_y.min(bb.min.y);
                    max_x = max_x.max(bb.max.x);
                    max_y = max_y.max(bb.max.y);
                    positioned.push((og, bold));
                }
                pen_x += adv.max(px_scale.x * 0.25);
            } else {
                let mut g = scaled_prim.scaled_glyph(ch);
                g.position = ab_glyph::point(pen_x, ascent);
                let adv = scaled_prim.h_advance(g.id);
                if let Some(og) = scaled_prim.outline_glyph(g) {
                    let bb = og.px_bounds();
                    min_x = min_x.min(bb.min.x);
                    min_y = min_y.min(bb.min.y);
                    max_x = max_x.max(bb.max.x);
                    max_y = max_y.max(bb.max.y);
                    positioned.push((og, bold && bold_f.is_none()));
                }
                pen_x += adv.max(px_scale.x * 0.22);
            }
        }

        if !positioned.is_empty() && min_x <= max_x && min_y <= max_y {
            let pad = 2i32;
            let ox0 = min_x.floor() as i32 - pad;
            let oy0 = min_y.floor() as i32 - pad;
            let bw = ((max_x.ceil() as i32 + pad) - ox0).max(1) as u32;
            let bh = ((max_y.ceil() as i32 + pad) - oy0).max(1) as u32;
            let mut alpha_plane = vec![0.0f32; (bw as usize) * (bh as usize)];
            for (og, synth_bold) in positioned {
                let bb = og.px_bounds();
                let gx0 = bb.min.x.floor() as i32 - ox0;
                let gy0 = bb.min.y.floor() as i32 - oy0;
                og.draw(|gx, gy, cov| {
                    let cov_c = cov.clamp(0.0, 1.0);
                    if cov_c <= 0.0 {
                        return;
                    }
                    let px = gx0 + (gx as i32);
                    let py = gy0 + (gy as i32);
                    if px >= 0 && (px as u32) < bw && py >= 0 && (py as u32) < bh {
                        let idx = (py as usize) * (bw as usize) + (px as usize);
                        alpha_plane[idx] = alpha_plane[idx].max(cov_c);
                        if synth_bold && (px + 1) < (bw as i32) {
                            alpha_plane[idx + 1] = alpha_plane[idx + 1].max(cov_c * 0.85);
                        }
                    }
                });
            }
            let base_a = (colour_rgba[3] as f32) / 255.0;
            let mut rgba8 = vec![0u8; (bw as usize) * (bh as usize) * 4];
            for (i, &cov) in alpha_plane.iter().enumerate() {
                let a = (cov * base_a * 255.0).round().clamp(0.0, 255.0) as u8;
                if a > 0 {
                    rgba8[i * 4] = colour_rgba[0];
                    rgba8[i * 4 + 1] = colour_rgba[1];
                    rgba8[i * 4 + 2] = colour_rgba[2];
                    rgba8[i * 4 + 3] = a;
                }
            }
            return Some((bw, bh, rgba8));
        }
    }

    // Headless fallback: crisp 5x7 scalable bitmap glyph generator
    let chars: Vec<char> = trimmed.chars().collect();
    let cell_scale = (target_height_px.max(7) / 7).max(1);
    let adv_cols = if bold { 7u32 } else { 6u32 };
    let w = (chars.len() as u32) * adv_cols * cell_scale;
    let h = 7 * cell_scale;
    let mut rgba8 = vec![0u8; (w as usize) * (h as usize) * 4];
    let stroke_w = if bold { (cell_scale + 1).max(2) } else { cell_scale };
    for (ci, &ch) in chars.iter().enumerate() {
        let rows = export_glyph_5x7(ch);
        let x_base = (ci as u32) * adv_cols * cell_scale;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if ((bits >> (4 - rx)) & 1) == 0 {
                    continue;
                }
                for dy in 0..cell_scale {
                    for dx in 0..stroke_w {
                        let px = (x_base + rx * cell_scale + dx).min(w - 1);
                        let py = ((ry as u32) * cell_scale + dy).min(h - 1);
                        let off = ((py * w + px) as usize) * 4;
                        rgba8[off] = colour_rgba[0];
                        rgba8[off + 1] = colour_rgba[1];
                        rgba8[off + 2] = colour_rgba[2];
                        rgba8[off + 3] = colour_rgba[3];
                    }
                }
            }
        }
    }
    Some((w, h, rgba8))
}

fn resize_watermark_rgba8_bilinear(
    src_rgba8: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    if src_w == dw && src_h == dh {
        return src_rgba8.to_vec();
    }
    let sw = src_w as f32;
    let sh = src_h as f32;
    let sw_u = src_w as usize;
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 4];
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) / (dh as f32) * sh - 0.5).clamp(0.0, (src_h.saturating_sub(1)) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min((src_h as usize).saturating_sub(1));
        let fy = sy - (y0 as f32);
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) / (dw as f32) * sw - 0.5).clamp(0.0, (src_w.saturating_sub(1)) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw_u.saturating_sub(1));
            let fx = sx - (x0 as f32);
            let p00 = &src_rgba8[(y0 * sw_u + x0) * 4..(y0 * sw_u + x0) * 4 + 4];
            let p10 = &src_rgba8[(y0 * sw_u + x1) * 4..(y0 * sw_u + x1) * 4 + 4];
            let p01 = &src_rgba8[(y1 * sw_u + x0) * 4..(y1 * sw_u + x0) * 4 + 4];
            let p11 = &src_rgba8[(y1 * sw_u + x1) * 4..(y1 * sw_u + x1) * 4 + 4];
            let dst_off = ((y * dw + x) as usize) * 4;
            for c in 0..4 {
                let top = (p00[c] as f32) + ((p10[c] as f32) - (p00[c] as f32)) * fx;
                let bot = (p01[c] as f32) + ((p11[c] as f32) - (p01[c] as f32)) * fx;
                out[dst_off + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

fn resolve_export_watermark_bitmap(
    placement: &WatermarkPlacement,
    canvas_w: u32,
    canvas_h: u32,
    ctx: &ExportResourceContext<'_>,
) -> Option<(u32, u32, Vec<u8>)> {
    let scale = if placement.scale <= 0.0 {
        0.12
    } else if placement.scale > 2.0 {
        (placement.scale / 100.0).clamp(0.01, 1.0)
    } else {
        placement.scale.clamp(0.01, 1.0)
    };
    let short_edge = canvas_w.min(canvas_h).max(1) as f32;

    match &placement.fill {
        WatermarkFill::Text {
            content,
            bold,
            colour_rgba,
            ..
        } => {
            let target_h = (short_edge * scale * 0.35).round().max(8.0) as u32;
            rasterize_export_text_watermark(content, *bold, *colour_rgba, target_h)
        }
        WatermarkFill::Picture { asset_id } => {
            let load_from_path = |p: &Path| -> Option<(u32, u32, Vec<u8>)> {
                let img = image::open(p).ok()?.to_rgba8();
                Some((img.width(), img.height(), img.into_raw()))
            };
            let (rw, rh, r_rgba) = if let Some(hit) = ctx
                .watermarks_by_id
                .and_then(|m| m.get(asset_id).cloned())
            {
                hit
            } else if let Some(dir) = ctx.watermarks_dir {
                let p = dir.join(format!("{asset_id}.png"));
                if p.is_file() {
                    load_from_path(&p)?
                } else if Path::new(asset_id).is_file() {
                    load_from_path(Path::new(asset_id))?
                } else {
                    return None;
                }
            } else if Path::new(asset_id).is_file() {
                load_from_path(Path::new(asset_id))?
            } else if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
                let p = spk_contracts::identity::data_dir_under(Path::new(&local_app))
                    .join("Watermarks")
                    .join(format!("{asset_id}.png"));
                if p.is_file() {
                    load_from_path(&p)?
                } else {
                    return None;
                }
            } else {
                return None;
            };
            if rw == 0 || rh == 0 {
                return None;
            }
            let target_long = (canvas_w.max(canvas_h) as f32 * scale).round().max(1.0);
            let ratio = target_long / (rw.max(rh) as f32);
            let dw = ((rw as f32 * ratio).round() as u32).max(1);
            let dh = ((rh as f32 * ratio).round() as u32).max(1);
            let resized = resize_watermark_rgba8_bilinear(&r_rgba, rw, rh, dw, dh);
            Some((dw, dh, resized))
        }
    }
}

/// Composites enabled `WatermarkStage::Full` watermarks directly onto Display P3 `pixels` (`WatermarkComposite.swift`)
/// and returns the exact per-pixel HDR hold suppression alpha `1 - prod(1 - a)` (`0.0` unmarked, `1.0` opaque mark).
fn composite_full_watermarks_in_display_p3(
    pixels: &mut [[f32; 4]],
    width: u32,
    height: u32,
    marks: &[WatermarkPlacement],
    ctx: &ExportResourceContext<'_>,
) -> Option<Vec<f32>> {
    const SRGB_D65_TO_DISPLAY_P3: [[f32; 3]; 3] = [
        [0.8224621, 0.1775380, 0.0000000],
        [0.0331941, 0.9668058, 0.0000000],
        [0.0170827, 0.0723974, 0.9105199],
    ];
    let active: Vec<&WatermarkPlacement> = marks
        .iter()
        .filter(|m| m.enabled && m.stage == WatermarkStage::Full && m.opacity > 1e-4)
        .collect();
    if active.is_empty() || width == 0 || height == 0 {
        return None;
    }

    let n = (width as usize) * (height as usize);
    let mut hold_one_minus_a = vec![1.0f32; n];
    let mut stamped_any = false;

    for mark in active {
        let Some((bw, bh, rgba8)) = resolve_export_watermark_bitmap(mark, width, height, ctx) else {
            continue;
        };
        let (ox, oy) = resolve_export_watermark_origin(
            mark.anchor,
            mark.offset_x,
            mark.offset_y,
            width,
            height,
            bw,
            bh,
        );
        let op = mark.opacity.clamp(0.0, 1.0);

        for my in 0..bh as i32 {
            let py = oy + my;
            if py < 0 || py >= height as i32 {
                continue;
            }
            for mx in 0..bw as i32 {
                let px = ox + mx;
                if px < 0 || px >= width as i32 {
                    continue;
                }
                let m_off = ((my as usize) * (bw as usize) + (mx as usize)) * 4;
                let a = (rgba8[m_off + 3] as f32 / 255.0) * op;
                if a <= 0.0 {
                    continue;
                }
                let srgb_lin = [
                    srgb_eotf((rgba8[m_off] as f64) / 255.0) as f32,
                    srgb_eotf((rgba8[m_off + 1] as f64) / 255.0) as f32,
                    srgb_eotf((rgba8[m_off + 2] as f64) / 255.0) as f32,
                ];
                let p3_lin = [
                    SRGB_D65_TO_DISPLAY_P3[0][0] * srgb_lin[0] + SRGB_D65_TO_DISPLAY_P3[0][1] * srgb_lin[1],
                    SRGB_D65_TO_DISPLAY_P3[1][0] * srgb_lin[0] + SRGB_D65_TO_DISPLAY_P3[1][1] * srgb_lin[1],
                    SRGB_D65_TO_DISPLAY_P3[2][0] * srgb_lin[0]
                        + SRGB_D65_TO_DISPLAY_P3[2][1] * srgb_lin[1]
                        + SRGB_D65_TO_DISPLAY_P3[2][2] * srgb_lin[2],
                ];
                let p3_enc = [
                    srgb_oetf(p3_lin[0].max(0.0) as f64) as f32,
                    srgb_oetf(p3_lin[1].max(0.0) as f64) as f32,
                    srgb_oetf(p3_lin[2].max(0.0) as f64) as f32,
                ];
                let idx = (py as usize) * (width as usize) + (px as usize);
                let dst = &mut pixels[idx];
                dst[0] = dst[0] * (1.0 - a) + p3_enc[0] * a;
                dst[1] = dst[1] * (1.0 - a) + p3_enc[1] * a;
                dst[2] = dst[2] * (1.0 - a) + p3_enc[2] * a;
                hold_one_minus_a[idx] *= 1.0 - a;
                stamped_any = true;
            }
        }
    }

    if !stamped_any {
        return None;
    }
    Some(
        hold_one_minus_a
            .into_iter()
            .map(|h| (1.0 - h).clamp(0.0, 1.0))
            .collect(),
    )
}

// ============================================================================
// 4. Grain-Aware HDR Gain Map + ISO 21496-1 / Adobe `hdrgm` / Apple MPF (`HDRUltraHDR.swift`)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub struct UltraHdrDeclaration {
    pub gain_map_min: String,
    pub gain_map_max: String,
    pub gamma: String,
    pub offset_sdr: String,
    pub offset_hdr: String,
    pub capacity_min: String,
    pub capacity_max: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UltraHdrReadback {
    pub primary_version: Option<String>,
    pub directory_semantics: Vec<String>,
    pub map_length_said: Option<usize>,
    pub mpf_primary_size: usize,
    pub mpf_map_size: usize,
    pub mpf_map_start: usize,
    pub file_bytes: usize,
    pub map_version: Option<String>,
    pub map_fields: HashMap<String, String>,
    pub base_rendition_is_hdr: Option<String>,
    pub iso_21496_flags: Option<u8>,
}

impl UltraHdrReadback {
    pub fn is_consistent(&self) -> bool {
        self.directory_semantics == ["Primary", "GainMap"]
            && self.map_length_said == Some(self.mpf_map_size)
            && self.mpf_primary_size == self.mpf_map_start
            && self.mpf_map_start + self.mpf_map_size == self.file_bytes
            && self.iso_21496_flags == Some(0x40)
    }
}

#[inline]
fn srgb_oetf(v: f64) -> f64 {
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn srgb_eotf(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact ternary-searched `isoGamma` fitting ISO `code^(1/Gamma)` to Apple camera EOTF (`HDRContainer.swift:140-152`).
pub fn fit_apple_camera_iso_gamma(headroom_linear: f64) -> f64 {
    let h = headroom_linear.max(1.0001);
    let top = h.log2();
    let truth: [f64; 256] = std::array::from_fn(|c| {
        (1.0 + (h - 1.0) * srgb_eotf((c as f64) / 255.0)).log2()
    });
    let worst = |inv_gamma: f64| -> f64 {
        (0..=255usize)
            .map(|c| (top * ((c as f64) / 255.0).powf(inv_gamma) - truth[c]).abs())
            .fold(0.0f64, f64::max)
    };
    let mut lo = 0.5f64;
    let mut hi = 3.0f64;
    for _ in 0..100 {
        let a = lo + (hi - lo) / 3.0;
        let b = hi - (hi - lo) / 3.0;
        if worst(a) < worst(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    1.0 / (0.5 * (lo + hi))
}

/// Computes full-resolution 8-bit Apple-coded HDR gain-map codes + `UltraHdrDeclaration`
/// from 16-bit Display P3 pixels and `HdrSessionCurve` (`HDRRendition.swift` + `HDRContainer.swift`).
pub fn compute_hdr_gain_map_codes(
    p3_rgba16: &[u16],
    width: u32,
    height: u32,
    curve: &HdrSessionCurve,
    watermark_hold_alpha: Option<&[f32]>,
) -> Result<(Vec<u8>, f64, UltraHdrDeclaration), SpkError> {
    compute_hdr_codes_for_layout(p3_rgba16, width, height, curve, watermark_hold_alpha, true)
}

fn compute_hdr_codes_for_layout(
    p3_rgba16: &[u16],
    width: u32,
    height: u32,
    curve: &HdrSessionCurve,
    watermark_hold_alpha: Option<&[f32]>,
    apple_coding: bool,
) -> Result<(Vec<u8>, f64, UltraHdrDeclaration), SpkError> {
    let w = width as usize;
    let h = height as usize;
    if p3_rgba16.len() != w * h * 4 || w == 0 || h == 0 {
        return Err(SpkError::InvalidParam("Invalid Display P3 buffer for HDR gain map".into()));
    }
    if curve.ks_256.len() < 256 || curve.slope_256.len() < 256 {
        return Err(SpkError::InvalidParam(
            "HdrSessionCurve requires 256-entry ks_256 and slope_256 tables".into(),
        ));
    }

    let iso_top_stops = curve.top_log2.max(0.01) as f64;
    // Apple MakerApple headroom caps at 3.0 stops (`HDRContainer.swift:102, 120`)
    let apple_stops = if apple_coding { iso_top_stops.min(3.0) } else { iso_top_stops };
    let apple_headroom = 2.0f64.powf(apple_stops).max(1.0001);
    let iso_gamma = if apple_coding { fit_apple_camera_iso_gamma(apple_headroom) } else { 1.0 };

    // 1. Compute `own = log2(max(Y_P3, 1e-30))` (`HDRRendition.swift:52-56`)
    let mut own_l2y = vec![0.0f32; w * h];
    own_l2y
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, slot)| {
            let r = srgb_eotf((p3_rgba16[i * 4] as f64) / 65535.0);
            let g = srgb_eotf((p3_rgba16[i * 4 + 1] as f64) / 65535.0);
            let b = srgb_eotf((p3_rgba16[i * 4 + 2] as f64) / 65535.0);
            let y = (0.2289746 * r + 0.6917385 * g + 0.0792869 * b).max(1e-30);
            *slot = y.log2() as f32;
        });

    // 2. Separable 1D Gaussian blur (`sigma = 2 * grain_sigma_px`) (`hg_rows` + column pass)
    let sigma = ((curve.grain_sigma_px as f64) * 2.0).clamp(0.5, 24.0);
    let radius = (sigma * 3.0).ceil() as isize;
    let mut wts: Vec<f32> = (0..=radius as usize)
        .map(|j| (-((j * j) as f64) / (2.0 * sigma * sigma)).exp() as f32)
        .collect();
    let sum = wts[0] + 2.0 * wts[1..].iter().sum::<f32>();
    for w_val in &mut wts {
        *w_val /= sum.max(1e-6);
    }

    let mut row_blur = vec![0.0f32; w * h];
    row_blur
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &own_l2y[y * w..(y + 1) * w];
            for x in 0..w {
                let mut acc = 0.0f32;
                for j in -radius..=radius {
                    let sx = (x as isize + j).clamp(0, (w as isize) - 1) as usize;
                    acc += wts[j.unsigned_abs()] * src_row[sx];
                }
                dst_row[x] = acc;
            }
        });

    // Build 256-entry ISO code -> Apple camera code LUT (`AppleHDRGainMapDeclaration.table`)
    let apple_lut: [u8; 256] = std::array::from_fn(|c| {
        if !apple_coding { return c as u8; } // ISO-only: log2 gain is linear in the code.
        let gain = (2.0f64.powf((c as f64) / 255.0 * iso_top_stops)).min(apple_headroom);
        let norm = ((gain - 1.0) / (apple_headroom - 1.0)).clamp(0.0, 1.0);
        (srgb_oetf(norm) * 255.0).round().clamp(0.0, 255.0) as u8
    });

    let lo = curve.lo_log2;
    let hi = (curve.hi_log2).max(lo + 1e-4);
    let top = curve.top_log2.max(1e-4);
    let tau = curve.tau.max(0.0);
    let kappa = curve.kappa;
    let rho_max = curve.rho_max.max(0.0);

    let mut codes = vec![0u8; w * h];
    codes
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, dst_row)| {
            for x in 0..w {
                let mut local_l = 0.0f32;
                for j in -radius..=radius {
                    let sy = (y as isize + j).clamp(0, (h as isize) - 1) as usize;
                    local_l += wts[j.unsigned_abs()] * row_blur[sy * w + x];
                }
                let own = own_l2y[y * w + x];
                let clamped_l = own - (own - local_l).clamp(-tau, tau);
                let u = ((clamped_l - lo) / (hi - lo)).clamp(0.0, 1.0) * 255.0;
                let i0 = (u.floor() as usize).min(254);
                let f = u - (i0 as f32);
                let g = curve.ks_256[i0] + (curve.ks_256[i0 + 1] - curve.ks_256[i0]) * f;
                let sl = curve.slope_256[i0] + (curve.slope_256[i0 + 1] - curve.slope_256[i0]) * f;
                let rho = sl.clamp(0.0, rho_max);
                let mut log2_gain = (g + kappa * rho * (own - clamped_l)).clamp(0.0, top);

                if let Some(hold) = watermark_hold_alpha {
                    let a = hold[y * w + x].clamp(0.0, 1.0);
                    log2_gain *= 1.0 - a;
                }

                let iso_code = ((log2_gain / top).clamp(0.0, 1.0) * 255.0).round() as usize;
                dst_row[x] = apple_lut[iso_code.min(255)];
            }
        });

    let top_str = format!("{:.6}", apple_headroom.max(1.0).log2());
    let zero_str = "0.000000".to_owned();
    let decl = UltraHdrDeclaration {
        gain_map_min: zero_str.clone(),
        gain_map_max: top_str.clone(),
        gamma: format!("{iso_gamma:.6}"),
        offset_sdr: zero_str.clone(),
        offset_hdr: zero_str,
        capacity_min: "0.000000".to_owned(),
        capacity_max: top_str,
    };

    Ok((codes, apple_headroom, decl))
}

fn build_xmp_segment_bytes(rdf_descriptions: &str) -> Result<ImgBytes, SpkError> {
    let packet = format!(
        "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">{rdf_descriptions}</rdf:RDF></x:xmpmeta>"
    );
    let mut payload = Vec::with_capacity(XMP_APP1_PREFIX.len() + packet.len());
    payload.extend_from_slice(XMP_APP1_PREFIX);
    payload.extend_from_slice(packet.as_bytes());
    if payload.len() + 2 > 0xFFFF {
        return Err(SpkError::Io("XMP APP1 packet exceeds 64 KB JPEG segment limit".into()));
    }
    Ok(ImgBytes::from(payload))
}

fn build_iso_21496_app2_payload(apple_headroom: f64, iso_gamma: f64) -> ImgBytes {
    // ISO/TS 21496-1 minimal version 0 single-channel binary payload (`urn:iso:std:iso:ts:21496:-1\0`)
    let top_stops = apple_headroom.max(1.0).log2();
    let frac_u32 = |v: f64| -> (i32, u32) {
        let denom = 1_000_000u32;
        let num = (v * (denom as f64)).round() as i32;
        (num, denom)
    };
    let ufrac_u32 = |v: f64| -> (u32, u32) {
        let denom = 1_000_000u32;
        let num = (v.max(0.0) * (denom as f64)).round() as u32;
        (num, denom)
    };

    let mut out = Vec::with_capacity(96);
    out.extend_from_slice(ISO_21496_APP2_PREFIX);
    out.extend_from_slice(&0u16.to_be_bytes()); // minimum_version = 0
    out.extend_from_slice(&0u16.to_be_bytes()); // writer_version = 0
    out.push(0x40); // flags: is_multichannel=0 (bit 7), use_base_colour_space=1 (bit 6 -> 0x40)
    // baseline_hdr_headroom = 0 / 1
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    // alternate_hdr_headroom = top_stops
    let (ah_n, ah_d) = ufrac_u32(top_stops);
    out.extend_from_slice(&ah_n.to_be_bytes());
    out.extend_from_slice(&ah_d.to_be_bytes());
    // gain_map_min = 0 / 1
    out.extend_from_slice(&0i32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    // gain_map_max = top_stops
    let (gm_n, gm_d) = frac_u32(top_stops);
    out.extend_from_slice(&gm_n.to_be_bytes());
    out.extend_from_slice(&gm_d.to_be_bytes());
    // gamma = iso_gamma
    let (ga_n, ga_d) = ufrac_u32(iso_gamma);
    out.extend_from_slice(&ga_n.to_be_bytes());
    out.extend_from_slice(&ga_d.to_be_bytes());
    // base_offset = 0 / 1, alternate_offset = 0 / 1
    out.extend_from_slice(&0i32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());
    out.extend_from_slice(&0i32.to_be_bytes());
    out.extend_from_slice(&1u32.to_be_bytes());

    ImgBytes::from(out)
}

fn build_mpf_app2_contents(primary_size: u32, map_size: u32, map_offset_from_tiff: u32) -> ImgBytes {
    // CIPA DC-007 big-endian MPF Index IFD with 3 tags: MPFVersion (0xB000), NumberOfImages (0xB001 = 2), MPEntry (0xB002 = 32B)
    let mut b = Vec::with_capacity(90);
    b.extend_from_slice(MPF_APP2_PREFIX);
    // TIFF Header (offset 0 of MP Header): "MM\0*" + IFD0 offset = 8
    b.extend_from_slice(b"MM\0*");
    b.extend_from_slice(&8u32.to_be_bytes());
    // IFD0 at offset 8: 3 entries (2 + 3*12 + 4 = 42 bytes -> ends at offset 50)
    b.extend_from_slice(&3u16.to_be_bytes());
    // Tag 1: 0xB000 MPFVersion, UNDEFINED(7), count 4, inline "0100"
    b.extend_from_slice(&0xB000u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&4u32.to_be_bytes());
    b.extend_from_slice(b"0100");
    // Tag 2: 0xB001 NumberOfImages, LONG(4), count 1, value 2
    b.extend_from_slice(&0xB001u16.to_be_bytes());
    b.extend_from_slice(&4u16.to_be_bytes());
    b.extend_from_slice(&1u32.to_be_bytes());
    b.extend_from_slice(&2u32.to_be_bytes());
    // Tag 3: 0xB002 MPEntry, UNDEFINED(7), count 32, offset 50
    b.extend_from_slice(&0xB002u16.to_be_bytes());
    b.extend_from_slice(&7u16.to_be_bytes());
    b.extend_from_slice(&32u32.to_be_bytes());
    b.extend_from_slice(&50u32.to_be_bytes());
    // Next IFD offset = 0
    b.extend_from_slice(&0u32.to_be_bytes());

    // Entry 0 (offset 50): Primary Baseline JPEG (attr 0x00030000, size, offset 0, dep 0)
    b.extend_from_slice(&0x0003_0000u32.to_be_bytes());
    b.extend_from_slice(&primary_size.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());

    // Entry 1 (offset 66): Secondary GainMap JPEG (attr 0x00000000, size, offset from TIFF header, dep 0)
    b.extend_from_slice(&0x0000_0000u32.to_be_bytes());
    b.extend_from_slice(&map_size.to_be_bytes());
    b.extend_from_slice(&map_offset_from_tiff.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());

    ImgBytes::from(b)
}

/// Muxes an already-encoded primary JPEG (`img-parts` ICC/EXIF already attached) with a full-resolution
/// 8-bit GainMap JPEG carrying ISO 21496-1 + Adobe `hdrgm` XMP + Apple `HDRGainMap` + CIPA DC-007 `MPF`.
pub fn mux_ultrahdr_jpeg(
    primary_jpeg_bytes: &[u8],
    gain_codes: &[u8],
    width: u32,
    height: u32,
    apple_headroom: f64,
    decl: &UltraHdrDeclaration,
) -> Result<Vec<u8>, SpkError> {
    // 1. Encode 8-bit grayscale secondary GainMap JPEG
    let gray_img = ImageBuffer::<Luma<u8>, &[u8]>::from_raw(width, height, gain_codes)
        .ok_or_else(|| SpkError::InvalidParam("Invalid gain-map code dimensions".into()))?;
    let mut raw_map_jpeg = Vec::with_capacity((width as usize) * (height as usize) / 2);
    {
        let enc = JpegEncoder::new_with_quality(&mut raw_map_jpeg, 90);
        enc.write_image(gray_img.as_raw(), width, height, ExtendedColorType::L8)
            .map_err(|e| SpkError::Io(format!("Gain-map JPEG encode failed: {e}")))?;
    }

    let iso_gamma: f64 = decl.gamma.parse().unwrap_or(1.0);
    let map_rdf = format!(
        "<rdf:Description rdf:about=\"\" xmlns:hdrgm=\"{HDRGM_NAMESPACE}\" \
         xmlns:HDRGainMap=\"http://ns.apple.com/HDRGainMap/1.0/\" \
         HDRGainMap:HDRGainMapVersion=\"131072\" \
         HDRGainMap:HDRGainMapHeadroom=\"{apple_headroom:.6}\" \
         hdrgm:Version=\"1.0\" \
         hdrgm:GainMapMin=\"{}\" \
         hdrgm:GainMapMax=\"{}\" \
         hdrgm:Gamma=\"{}\" \
         hdrgm:OffsetSDR=\"{}\" \
         hdrgm:OffsetHDR=\"{}\" \
         hdrgm:HDRCapacityMin=\"{}\" \
         hdrgm:HDRCapacityMax=\"{}\" \
         hdrgm:BaseRenditionIsHDR=\"False\"/>",
        decl.gain_map_min,
        decl.gain_map_max,
        decl.gamma,
        decl.offset_sdr,
        decl.offset_hdr,
        decl.capacity_min,
        decl.capacity_max,
    );

    let mut map_jpeg = Jpeg::from_bytes(ImgBytes::from(raw_map_jpeg))
        .map_err(|e| SpkError::Io(format!("Gain-map JPEG parse failed: {e}")))?;
    let map_insert_pos = map_jpeg
        .segments()
        .iter()
        .position(|s| s.marker() != markers::APP0 && s.marker() != markers::APP1)
        .unwrap_or(1)
        .min(map_jpeg.segments().len().saturating_sub(1));
    map_jpeg.segments_mut().insert(
        map_insert_pos,
        JpegSegment::new_with_contents(markers::APP1, build_xmp_segment_bytes(&map_rdf)?),
    );
    map_jpeg.segments_mut().insert(
        map_insert_pos + 1,
        JpegSegment::new_with_contents(
            markers::APP2,
            build_iso_21496_app2_payload(apple_headroom, iso_gamma),
        ),
    );
    let map_final_bytes = map_jpeg.encoder().bytes();
    let map_len = map_final_bytes.len();

    // 2. Build primary XMP (`hdrgm:Version="1.0"` + GContainer Directory with exact `Item:Length`) + MPF APP2
    let primary_rdf = format!(
        "<rdf:Description rdf:about=\"\" \
         xmlns:Container=\"http://ns.google.com/photos/1.0/container/\" \
         xmlns:Item=\"http://ns.google.com/photos/1.0/container/item/\" \
         xmlns:hdrgm=\"{HDRGM_NAMESPACE}\" hdrgm:Version=\"1.0\">\
         <Container:Directory><rdf:Seq>\
         <rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"Primary\" Item:Mime=\"image/jpeg\"/></rdf:li>\
         <rdf:li rdf:parseType=\"Resource\"><Container:Item Item:Semantic=\"GainMap\" Item:Mime=\"image/jpeg\" Item:Length=\"{map_len}\"/></rdf:li>\
         </rdf:Seq></Container:Directory></rdf:Description>"
    );

    let mut prim_jpeg = Jpeg::from_bytes(ImgBytes::copy_from_slice(primary_jpeg_bytes))
        .map_err(|e| SpkError::Io(format!("Primary JPEG parse failed: {e}")))?;

    let insert_idx = prim_jpeg
        .segments()
        .iter()
        .position(|s| s.marker() != markers::APP0 && s.marker() != markers::APP1)
        .unwrap_or(1)
        .min(prim_jpeg.segments().len().saturating_sub(1));

    prim_jpeg.segments_mut().insert(
        insert_idx,
        JpegSegment::new_with_contents(markers::APP1, build_xmp_segment_bytes(&primary_rdf)?),
    );

    let mpf_idx = insert_idx + 1;
    // Insert placeholder MPF segment first so `prim_jpeg.len()` gives exact total primary byte length!
    prim_jpeg.segments_mut().insert(
        mpf_idx,
        JpegSegment::new_with_contents(markers::APP2, build_mpf_app2_contents(0, map_len as u32, 0)),
    );

    let primary_total_len = prim_jpeg.len();
    // Compute exact offset of MPF TIFF header from byte 0 (`2` for SOI + sum of preceding segment lengths + `8` for `FF E2 len MPF\0`)
    let bytes_before_mpf_seg: usize = 2 + prim_jpeg.segments()[..mpf_idx]
        .iter()
        .map(JpegSegment::len_with_entropy)
        .sum::<usize>();
    let mpf_tiff_offset = bytes_before_mpf_seg + 8;
    let map_offset_from_tiff = primary_total_len
        .checked_sub(mpf_tiff_offset)
        .ok_or_else(|| SpkError::Io("Invalid MPF offset calculation".into()))?;

    prim_jpeg.segments_mut()[mpf_idx] = JpegSegment::new_with_contents(
        markers::APP2,
        build_mpf_app2_contents(
            primary_total_len as u32,
            map_len as u32,
            map_offset_from_tiff as u32,
        ),
    );

    let prim_final_bytes = prim_jpeg.encoder().bytes();
    let mut combined = Vec::with_capacity(prim_final_bytes.len() + map_final_bytes.len());
    combined.extend_from_slice(&prim_final_bytes);
    combined.extend_from_slice(&map_final_bytes);
    Ok(combined)
}

/// Parses and validates an UltraHDR JPEG on disk (`HDRUltraHDR.read` & `HDRUltraHDR.says` parity).
pub fn read_ultrahdr_jpeg(data: &[u8]) -> Result<UltraHdrReadback, SpkError> {
    let parse_jpeg_head = |buf: &[u8], start: usize, end: usize| -> Result<Vec<(u8, usize, usize)>, SpkError> {
        if end.saturating_sub(start) <= 4 || buf.get(start) != Some(&0xFF) || buf.get(start + 1) != Some(&0xD8) {
            return Err(SpkError::Io(format!("Missing JPEG SOI at offset {start}")));
        }
        let mut i = start + 2;
        let mut segs = Vec::new();
        loop {
            if i + 4 > end || buf[i] != 0xFF {
                return Err(SpkError::Io(format!("Invalid JPEG marker at {i}")));
            }
            let m = buf[i + 1];
            if m == 0xDA {
                return Ok(segs);
            }
            if m == 0xFF || m == 0xD8 || m == 0xD9 || m == 0x01 || (0xD0..=0xD7).contains(&m) {
                return Err(SpkError::Io(format!("Unexpected standalone marker 0x{m:02X} before SOS")));
            }
            let seg_len = ((buf[i + 2] as usize) << 8) | (buf[i + 3] as usize);
            if seg_len < 2 || i + 2 + seg_len > end {
                return Err(SpkError::Io("Truncated JPEG marker segment".into()));
            }
            segs.push((m, i, 2 + seg_len));
            i += 2 + seg_len;
        }
    };

    let primary_segs = parse_jpeg_head(data, 0, data.len())?;

    // Find MPF APP2
    let mpf_seg = primary_segs
        .iter()
        .find(|&&(m, at, cnt)| m == 0xE2 && cnt >= 16 && data.get(at + 4..at + 8) == Some(MPF_APP2_PREFIX))
        .copied()
        .ok_or_else(|| SpkError::Io("Missing CIPA DC-007 MPF segment in UltraHDR JPEG".into()))?;

    let tiff_start = mpf_seg.1 + 8;
    let mpf_end = mpf_seg.1 + mpf_seg.2;
    let be = match data.get(tiff_start..tiff_start + 4) {
        Some(b"MM\0*") => true,
        Some(b"II*\0") => false,
        _ => return Err(SpkError::Io("Invalid MPF TIFF header".into())),
    };
    let u16_mpf = |o: usize| -> Result<u16, SpkError> {
        let s: [u8; 2] = data
            .get(o..o + 2)
            .filter(|_| o + 2 <= mpf_end)
            .and_then(|x| x.try_into().ok())
            .ok_or_else(|| SpkError::Io("MPF out of bounds".into()))?;
        Ok(if be { u16::from_be_bytes(s) } else { u16::from_le_bytes(s) })
    };
    let u32_mpf = |o: usize| -> Result<u32, SpkError> {
        let s: [u8; 4] = data
            .get(o..o + 4)
            .filter(|_| o + 4 <= mpf_end)
            .and_then(|x| x.try_into().ok())
            .ok_or_else(|| SpkError::Io("MPF out of bounds".into()))?;
        Ok(if be { u32::from_be_bytes(s) } else { u32::from_le_bytes(s) })
    };

    let ifd = tiff_start + (u32_mpf(tiff_start + 4)? as usize);
    let tag_count = u16_mpf(ifd)? as usize;
    let mut num_images = 0u32;
    let mut mp_entry_off = None;
    for k in 0..tag_count {
        let e = ifd + 2 + 12 * k;
        let tag = u16_mpf(e)?;
        let cnt = u32_mpf(e + 4)?;
        let val = u32_mpf(e + 8)?;
        if tag == 0xB001 {
            num_images = val;
        } else if tag == 0xB002 && cnt == 32 {
            mp_entry_off = Some(tiff_start + (val as usize));
        }
    }
    let entry_base = mp_entry_off
        .filter(|_| num_images == 2)
        .ok_or_else(|| SpkError::Io("MPF does not declare 2 images".into()))?;

    let mpf_primary_size = u32_mpf(entry_base + 4)? as usize;
    let mpf_map_size = u32_mpf(entry_base + 16 + 4)? as usize;
    let mpf_map_rel = u32_mpf(entry_base + 16 + 8)? as usize;
    let mpf_map_start = tiff_start + mpf_map_rel;

    if mpf_map_start > data.len() {
        return Err(SpkError::Io("MPF gain-map offset exceeds file size".into()));
    }
    let map_segs = parse_jpeg_head(data, mpf_map_start, data.len())?;

    let extract_xmp = |segs: &[(u8, usize, usize)]| -> String {
        for &(m, at, cnt) in segs {
            if m == 0xE1 && cnt > 4 + XMP_APP1_PREFIX.len() {
                let body = &data[at + 4..at + cnt];
                if let Some(xml) = body.strip_prefix(XMP_APP1_PREFIX) {
                    return String::from_utf8_lossy(xml).into_owned();
                }
            }
        }
        String::new()
    };

    let prim_xmp = extract_xmp(&primary_segs);
    let map_xmp = extract_xmp(&map_segs);

    // Extract & validate ISO 21496-1 binary APP2 segment in gain-map JPEG
    let mut iso_21496_flags: Option<u8> = None;
    for &(m, at, cnt) in &map_segs {
        if m == 0xE2 && cnt > 4 + ISO_21496_APP2_PREFIX.len() {
            let body = &data[at + 4..at + cnt];
            if let Some(payload) = body.strip_prefix(ISO_21496_APP2_PREFIX) {
                if payload.len() < 5 {
                    return Err(SpkError::Io("Truncated ISO 21496-1 header".into()));
                }
                let flags = payload[4];
                let ch_count = if (flags & 0x80) != 0 { 3usize } else { 1usize };
                let expected_payload_len = 5 + 16 + ch_count * 40;
                if payload.len() < expected_payload_len {
                    return Err(SpkError::Io(format!(
                        "Truncated ISO 21496-1 payload: {} bytes < expected {} for flags 0x{flags:02X}",
                        payload.len(),
                        expected_payload_len
                    )));
                }
                iso_21496_flags = Some(flags);
                break;
            }
        }
    }

    let extract_attr = |xml: &str, attr_name: &str| -> Option<String> {
        let needle = format!("{attr_name}=\"");
        let start = xml.find(&needle)? + needle.len();
        let end = xml[start..].find('"')? + start;
        Some(xml[start..end].to_owned())
    };

    let mut directory_semantics = Vec::new();
    let mut search_from = 0usize;
    while let Some(pos) = prim_xmp[search_from..].find("Item:Semantic=\"") {
        let v_start = search_from + pos + "Item:Semantic=\"".len();
        if let Some(v_len) = prim_xmp[v_start..].find('"') {
            directory_semantics.push(prim_xmp[v_start..v_start + v_len].to_owned());
            search_from = v_start + v_len + 1;
        } else {
            break;
        }
    }

    let map_length_said = prim_xmp
        .find("Item:Semantic=\"GainMap\"")
        .and_then(|pos| extract_attr(&prim_xmp[pos..], "Item:Length"))
        .and_then(|s| s.parse::<usize>().ok());

    let mut map_fields = HashMap::new();
    for key in [
        "GainMapMin",
        "GainMapMax",
        "Gamma",
        "OffsetSDR",
        "OffsetHDR",
        "HDRCapacityMin",
        "HDRCapacityMax",
    ] {
        if let Some(val) = extract_attr(&map_xmp, &format!("hdrgm:{key}")) {
            map_fields.insert(key.to_owned(), val);
        }
    }

    Ok(UltraHdrReadback {
        primary_version: extract_attr(&prim_xmp, "hdrgm:Version"),
        directory_semantics,
        map_length_said,
        mpf_primary_size,
        mpf_map_size,
        mpf_map_start,
        file_bytes: data.len(),
        map_version: extract_attr(&map_xmp, "hdrgm:Version"),
        map_fields,
        base_rendition_is_hdr: extract_attr(&map_xmp, "hdrgm:BaseRenditionIsHDR"),
        iso_21496_flags,
    })
}

// ============================================================================
// 5. ICC Profile Loader + Sanitized EXIF Serializer + Container Writers
// ============================================================================

/// Loads the exact export ICC profile bytes for any of the 4 [`ExportColour`] spaces from
/// untouched `src/spektrafilm/data/icc/saucecontrol/` (`sRGB-v4.icc`, `DisplayP3Compat-v4.icc`,
/// `AdobeCompat-v4.icc`, `ProPhoto-v4.icc`).
pub fn load_export_icc_profile(colour: ExportColour) -> Result<Vec<u8>, SpkError> {
    let loc = AssetLocator::discover()?;
    let sc = loc.upstream_data_dir().join("icc").join("saucecontrol");
    let filename = match colour {
        ExportColour::SRgb => "sRGB-v4.icc",
        ExportColour::DisplayP3 => "DisplayP3Compat-v4.icc",
        ExportColour::AdobeRgb => "AdobeCompat-v4.icc",
        ExportColour::ProPhoto => "ProPhoto-v4.icc",
    };
    let path = sc.join(filename);
    std::fs::read(&path)
        .map_err(|e| SpkError::Asset(format!("Missing ICC profile '{}': {e}", path.display())))
}

/// Builds a clean, standards-compliant little-endian TIFF/EXIF block carrying `Orientation = 1`,
/// `Software = "SpektraLab"`, optional `XResolution`/`YResolution`/`ResolutionUnit = 2` (`PPI`),
/// and sanitized source camera/exposure tags (`Make`, `Model`, `DateTimeOriginal`, `ISO`,
/// `ExposureTime`, `FNumber`, `FocalLength`, `LensModel` — never `MakerNote`).
pub fn build_sanitized_exif_tiff_bytes(exif: &ExifMetadata, ppi: Option<u32>) -> Vec<u8> {
    struct IfdField {
        tag: u16,
        ty: u16,
        count: u32,
        data: Vec<u8>,
    }

    let ascii_field = |tag: u16, s: &str| -> IfdField {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        IfdField {
            tag,
            ty: 2,
            count: bytes.len() as u32,
            data: bytes,
        }
    };
    let short_field = |tag: u16, val: u16| -> IfdField {
        IfdField {
            tag,
            ty: 3,
            count: 1,
            data: val.to_le_bytes().to_vec(),
        }
    };
    let rational_field = |tag: u16, num: u32, denom: u32| -> IfdField {
        let mut d = Vec::with_capacity(8);
        d.extend_from_slice(&num.to_le_bytes());
        d.extend_from_slice(&denom.to_le_bytes());
        IfdField {
            tag,
            ty: 5,
            count: 1,
            data: d,
        }
    };

    let mut ifd0: Vec<IfdField> = Vec::new();
    if let Some(ref make) = exif.camera_make {
        if !make.is_empty() {
            ifd0.push(ascii_field(0x010F, make));
        }
    }
    if let Some(ref model) = exif.camera_model {
        if !model.is_empty() {
            ifd0.push(ascii_field(0x0110, model));
        }
    }
    ifd0.push(short_field(0x0112, 1)); // Orientation = 1 (upright)
    if let Some(res_ppi) = ppi {
        ifd0.push(rational_field(0x011A, res_ppi, 1)); // XResolution
        ifd0.push(rational_field(0x011B, res_ppi, 1)); // YResolution
        ifd0.push(short_field(0x0128, 2)); // ResolutionUnit = 2 (inches)
    }
    ifd0.push(ascii_field(0x0131, spk_contracts::identity::NAME)); // Software

    let mut sub_exif: Vec<IfdField> = Vec::new();
    if let Some(secs) = exif.shutter_seconds {
        if secs > 0.0 && secs.is_finite() {
            let (n, d) = if secs >= 1.0 {
                (((secs * 1000.0).round() as u32).max(1), 1000u32)
            } else {
                (1u32, ((1.0 / secs).round() as u32).max(1))
            };
            sub_exif.push(rational_field(0x829A, n, d));
        }
    }
    if let Some(fnum) = exif.aperture_f {
        if fnum > 0.0 && fnum.is_finite() {
            sub_exif.push(rational_field(0x829D, ((fnum * 100.0).round() as u32).max(1), 100));
        }
    }
    if let Some(iso) = exif.iso {
        sub_exif.push(short_field(0x8827, iso.min(65535) as u16));
    }
    if let Some(ref dt) = exif.capture_date {
        if !dt.is_empty() {
            sub_exif.push(ascii_field(0x9003, dt));
        }
    }
    if let Some(fl) = exif.focal_length_mm {
        if fl > 0.0 && fl.is_finite() {
            sub_exif.push(rational_field(0x920A, ((fl * 100.0).round() as u32).max(1), 100));
        }
    }
    if let Some(ref lens) = exif.lens_model {
        if !lens.is_empty() {
            sub_exif.push(ascii_field(0xA434, lens));
        }
    }

    let has_sub = !sub_exif.is_empty();
    if has_sub {
        ifd0.push(IfdField {
            tag: 0x8769, // ExifIFDPointer placeholder
            ty: 4,
            count: 1,
            data: vec![0; 4],
        });
    }
    ifd0.sort_by_key(|f| f.tag);
    sub_exif.sort_by_key(|f| f.tag);

    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(b"II*\0");
    out.extend_from_slice(&8u32.to_le_bytes());

    let ifd0_start = 8usize;
    let ifd0_table_end = ifd0_start + 2 + ifd0.len() * 12 + 4;
    out.resize(ifd0_table_end, 0u8);
    out[ifd0_start..ifd0_start + 2].copy_from_slice(&(ifd0.len() as u16).to_le_bytes());

    let mut exif_ptr_slot = None;
    for (i, f) in ifd0.iter().enumerate() {
        let pos = ifd0_start + 2 + i * 12;
        out[pos..pos + 2].copy_from_slice(&f.tag.to_le_bytes());
        out[pos + 2..pos + 4].copy_from_slice(&f.ty.to_le_bytes());
        out[pos + 4..pos + 8].copy_from_slice(&f.count.to_le_bytes());
        if f.tag == 0x8769 {
            exif_ptr_slot = Some(pos + 8);
        } else if f.data.len() <= 4 {
            out[pos + 8..pos + 8 + f.data.len()].copy_from_slice(&f.data);
        } else {
            if out.len() % 2 == 1 {
                out.push(0);
            }
            let data_off = out.len() as u32;
            out[pos + 8..pos + 12].copy_from_slice(&data_off.to_le_bytes());
            out.extend_from_slice(&f.data);
        }
    }

    if let Some(ptr_pos) = exif_ptr_slot {
        if out.len() % 2 == 1 {
            out.push(0);
        }
        let sub_start = out.len();
        out[ptr_pos..ptr_pos + 4].copy_from_slice(&(sub_start as u32).to_le_bytes());
        let sub_end = sub_start + 2 + sub_exif.len() * 12 + 4;
        out.resize(sub_end, 0u8);
        out[sub_start..sub_start + 2].copy_from_slice(&(sub_exif.len() as u16).to_le_bytes());
        for (i, f) in sub_exif.iter().enumerate() {
            let pos = sub_start + 2 + i * 12;
            out[pos..pos + 2].copy_from_slice(&f.tag.to_le_bytes());
            out[pos + 2..pos + 4].copy_from_slice(&f.ty.to_le_bytes());
            out[pos + 4..pos + 8].copy_from_slice(&f.count.to_le_bytes());
            if f.data.len() <= 4 {
                out[pos + 8..pos + 8 + f.data.len()].copy_from_slice(&f.data);
            } else {
                if out.len() % 2 == 1 {
                    out.push(0);
                }
                let data_off = out.len() as u32;
                out[pos + 8..pos + 12].copy_from_slice(&data_off.to_le_bytes());
                out.extend_from_slice(&f.data);
            }
        }
    }

    out
}

fn rgba8_to_rgb8(rgba8: &[u8]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((rgba8.len() / 4) * 3);
    for chunk in rgba8.chunks_exact(4) {
        rgb.extend_from_slice(&chunk[0..3]);
    }
    rgb
}

fn rgba16_to_rgb16(rgba16: &[u16]) -> Vec<u16> {
    let mut rgb = Vec::with_capacity((rgba16.len() / 4) * 3);
    for chunk in rgba16.chunks_exact(4) {
        rgb.extend_from_slice(&chunk[0..3]);
    }
    rgb
}

fn encode_jpeg_with_metadata(
    rgba8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    icc: &[u8],
    exif_tiff: &[u8],
    ppi: Option<u32>,
) -> Result<Vec<u8>, SpkError> {
    let rgb8 = rgba8_to_rgb8(rgba8);
    let mut raw_jpeg = Vec::with_capacity(rgb8.len() / 3);
    {
        let enc = JpegEncoder::new_with_quality(&mut raw_jpeg, quality.clamp(1, 100));
        enc.write_image(&rgb8, width, height, ExtendedColorType::Rgb8)
            .map_err(|e| SpkError::Io(format!("JPEG encode failed: {e}")))?;
    }

    let mut jpeg = Jpeg::from_bytes(ImgBytes::from(raw_jpeg))
        .map_err(|e| SpkError::Io(format!("img-parts JPEG parse failed: {e}")))?;
    jpeg.set_icc_profile(Some(ImgBytes::copy_from_slice(icc)));
    jpeg.set_exif(Some(ImgBytes::copy_from_slice(exif_tiff)));

    if let Some(res_ppi) = ppi {
        let dpi_u16 = res_ppi.clamp(1, 65535) as u16;
        // Update or insert JFIF APP0 density (`units = 1` = dots per inch)
        let mut jfif = Vec::with_capacity(14);
        jfif.extend_from_slice(b"JFIF\0");
        jfif.extend_from_slice(&[1, 1, 1]); // v1.01, units = 1 (inch)
        jfif.extend_from_slice(&dpi_u16.to_be_bytes());
        jfif.extend_from_slice(&dpi_u16.to_be_bytes());
        jfif.extend_from_slice(&[0, 0]);
        jpeg.remove_segments_by_marker(markers::APP0);
        jpeg.segments_mut()
            .insert(0, JpegSegment::new_with_contents(markers::APP0, ImgBytes::from(jfif)));
    }

    Ok(jpeg.encoder().bytes().to_vec())
}

fn encode_png_with_metadata(
    rgba8: &[u8],
    width: u32,
    height: u32,
    icc: &[u8],
    exif_tiff: &[u8],
    ppi: Option<u32>,
) -> Result<Vec<u8>, SpkError> {
    let rgb8 = rgba8_to_rgb8(rgba8);
    let mut raw_png = Vec::with_capacity(rgb8.len());
    {
        let enc = PngEncoder::new(&mut raw_png);
        enc.write_image(&rgb8, width, height, ExtendedColorType::Rgb8)
            .map_err(|e| SpkError::Io(format!("PNG encode failed: {e}")))?;
    }

    let mut png = Png::from_bytes(ImgBytes::from(raw_png))
        .map_err(|e| SpkError::Io(format!("img-parts PNG parse failed: {e}")))?;
    png.set_icc_profile(Some(ImgBytes::copy_from_slice(icc)));
    png.set_exif(Some(ImgBytes::copy_from_slice(exif_tiff)));

    if let Some(res_ppi) = ppi {
        // PNG `pHYs` chunk: 4-byte X px/meter, 4-byte Y px/meter, 1-byte unit (`1 = meter`)
        let ppm = (((res_ppi as f64) / 0.0254).round() as u32).max(1);
        let mut phys = Vec::with_capacity(9);
        phys.extend_from_slice(&ppm.to_be_bytes());
        phys.extend_from_slice(&ppm.to_be_bytes());
        phys.push(1u8);
        png.chunks_mut().retain(|c| c.kind() != *b"pHYs");
        let idat_pos = png
            .chunks()
            .iter()
            .position(|c| c.kind() == *b"IDAT")
            .unwrap_or(1);
        png.chunks_mut()
            .insert(idat_pos, PngChunk::new(*b"pHYs", ImgBytes::from(phys)));
    }

    Ok(png.encoder().bytes().to_vec())
}

fn encode_tiff16_with_metadata(
    rgba16: &[u16],
    width: u32,
    height: u32,
    icc: &[u8],
    exif: &ExifMetadata,
    ppi: Option<u32>,
) -> Result<Vec<u8>, SpkError> {
    let rgb16 = rgba16_to_rgb16(rgba16);
    let mut cursor = Cursor::new(Vec::with_capacity(rgb16.len() * 2 + icc.len() + 1024));
    {
        let mut enc = TiffEncoder::new(&mut cursor);
        enc.set_icc_profile(icc.to_vec())
            .map_err(|e| SpkError::Io(format!("TIFF ICC set failed: {e}")))?;
        enc.write_image(bytemuck::cast_slice(&rgb16), width, height, ExtendedColorType::Rgb16)
            .map_err(|e| SpkError::Io(format!("TIFF 16-bit encode failed: {e}")))?;
    }
    let mut tiff_bytes = cursor.into_inner();
    inject_tiff_ifd0_tags(&mut tiff_bytes, exif, ppi);
    Ok(tiff_bytes)
}

/// Appends sorted `Make`, `Model`, `Orientation = 1`, `Software = "SpektraLab"`, optional
/// `XResolution`/`YResolution`/`ResolutionUnit`, and `ExifIFDPointer` (`0x8769`) sub-IFD tags
/// into a standard little-endian single-IFD TIFF without disturbing pixel strips or `0x8773` ICC!
fn inject_tiff_ifd0_tags(tiff: &mut Vec<u8>, exif: &ExifMetadata, ppi: Option<u32>) {
    if tiff.len() < 16 || &tiff[0..4] != b"II*\0" {
        return;
    }
    let ifd0_off = u32::from_le_bytes(tiff[4..8].try_into().unwrap()) as usize;
    if ifd0_off + 2 > tiff.len() {
        return;
    }
    let entry_count = u16::from_le_bytes(tiff[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
    if entry_count == 0 || ifd0_off + 2 + entry_count * 12 + 4 > tiff.len() {
        return;
    }

    let mut entries: HashMap<u16, [u8; 12]> = HashMap::with_capacity(entry_count + 8);
    for i in 0..entry_count {
        let p = ifd0_off + 2 + i * 12;
        let raw: [u8; 12] = tiff[p..p + 12].try_into().unwrap();
        let tag = u16::from_le_bytes([raw[0], raw[1]]);
        entries.insert(tag, raw);
    }

    let make_short = |tag: u16, v: u16| -> [u8; 12] {
        let mut e = [0u8; 12];
        e[0..2].copy_from_slice(&tag.to_le_bytes());
        e[2..4].copy_from_slice(&3u16.to_le_bytes());
        e[4..8].copy_from_slice(&1u32.to_le_bytes());
        e[8..10].copy_from_slice(&v.to_le_bytes());
        e
    };
    let append_ascii = |buf: &mut Vec<u8>, tag: u16, s: &str| -> [u8; 12] {
        let mut bytes = s.as_bytes().to_vec();
        bytes.push(0);
        let mut e = [0u8; 12];
        e[0..2].copy_from_slice(&tag.to_le_bytes());
        e[2..4].copy_from_slice(&2u16.to_le_bytes());
        e[4..8].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        if bytes.len() <= 4 {
            e[8..8 + bytes.len()].copy_from_slice(&bytes);
        } else {
            if buf.len() % 2 == 1 {
                buf.push(0);
            }
            let off = buf.len() as u32;
            e[8..12].copy_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(&bytes);
        }
        e
    };
    let append_rational = |buf: &mut Vec<u8>, tag: u16, num: u32, denom: u32| -> [u8; 12] {
        if buf.len() % 2 == 1 {
            buf.push(0);
        }
        let off = buf.len() as u32;
        buf.extend_from_slice(&num.to_le_bytes());
        buf.extend_from_slice(&denom.to_le_bytes());
        let mut e = [0u8; 12];
        e[0..2].copy_from_slice(&tag.to_le_bytes());
        e[2..4].copy_from_slice(&5u16.to_le_bytes());
        e[4..8].copy_from_slice(&1u32.to_le_bytes());
        e[8..12].copy_from_slice(&off.to_le_bytes());
        e
    };

    if let Some(ref make) = exif.camera_make {
        if !make.is_empty() {
            entries.insert(0x010F, append_ascii(tiff, 0x010F, make));
        }
    }
    if let Some(ref model) = exif.camera_model {
        if !model.is_empty() {
            entries.insert(0x0110, append_ascii(tiff, 0x0110, model));
        }
    }
    entries.insert(0x0112, make_short(0x0112, 1)); // Orientation = 1
    entries.insert(0x0131, append_ascii(tiff, 0x0131, spk_contracts::identity::NAME));

    if let Some(res_ppi) = ppi {
        entries.insert(0x011A, append_rational(tiff, 0x011A, res_ppi, 1));
        entries.insert(0x011B, append_rational(tiff, 0x011B, res_ppi, 1));
        entries.insert(0x0128, make_short(0x0128, 2)); // ResolutionUnit = inch
    } else {
        entries.remove(&0x011A);
        entries.remove(&0x011B);
        entries.remove(&0x0128);
    }

    // Build sanitized Exif Sub-IFD (`0x8769`) if camera exposure tags are present
    let mut sub_entries: Vec<(u16, [u8; 12])> = Vec::new();
    if let Some(secs) = exif.shutter_seconds.filter(|s| *s > 0.0 && s.is_finite()) {
        let (n, d) = if secs >= 1.0 {
            (((secs * 1000.0).round() as u32).max(1), 1000u32)
        } else {
            (1u32, ((1.0 / secs).round() as u32).max(1))
        };
        sub_entries.push((0x829A, append_rational(tiff, 0x829A, n, d)));
    }
    if let Some(fnum) = exif.aperture_f.filter(|f| *f > 0.0 && f.is_finite()) {
        sub_entries.push((
            0x829D,
            append_rational(tiff, 0x829D, ((fnum * 100.0).round() as u32).max(1), 100),
        ));
    }
    if let Some(iso) = exif.iso {
        sub_entries.push((0x8827, make_short(0x8827, iso.min(65535) as u16)));
    }
    if let Some(ref dt) = exif.capture_date.as_ref().filter(|s| !s.is_empty()) {
        sub_entries.push((0x9003, append_ascii(tiff, 0x9003, dt)));
    }
    if let Some(fl) = exif.focal_length_mm.filter(|f| *f > 0.0 && f.is_finite()) {
        sub_entries.push((
            0x920A,
            append_rational(tiff, 0x920A, ((fl * 100.0).round() as u32).max(1), 100),
        ));
    }
    if let Some(ref lens) = exif.lens_model.as_ref().filter(|s| !s.is_empty()) {
        sub_entries.push((0xA434, append_ascii(tiff, 0xA434, lens)));
    }
    if !sub_entries.is_empty() {
        sub_entries.sort_by_key(|&(t, _)| t);
        if tiff.len() % 2 == 1 {
            tiff.push(0);
        }
        let sub_ifd_off = tiff.len() as u32;
        tiff.extend_from_slice(&(sub_entries.len() as u16).to_le_bytes());
        for (_, raw) in sub_entries {
            tiff.extend_from_slice(&raw);
        }
        tiff.extend_from_slice(&0u32.to_le_bytes());

        let mut ptr_e = [0u8; 12];
        ptr_e[0..2].copy_from_slice(&0x8769u16.to_le_bytes());
        ptr_e[2..4].copy_from_slice(&4u16.to_le_bytes());
        ptr_e[4..8].copy_from_slice(&1u32.to_le_bytes());
        ptr_e[8..12].copy_from_slice(&sub_ifd_off.to_le_bytes());
        entries.insert(0x8769, ptr_e);
    }

    let mut sorted: Vec<(u16, [u8; 12])> = entries.into_iter().collect();
    sorted.sort_by_key(|&(t, _)| t);

    if tiff.len() % 2 == 1 {
        tiff.push(0);
    }
    let new_ifd0 = tiff.len() as u32;
    tiff.extend_from_slice(&(sorted.len() as u16).to_le_bytes());
    for (_, raw) in sorted {
        tiff.extend_from_slice(&raw);
    }
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    tiff[4..8].copy_from_slice(&new_ifd0.to_le_bytes());
}

// Both S_OK and S_FALSE must be balanced. A caller running an STA is already
// initialized and must not have its apartment uninitialized by this routine.
struct WicExportApartment(bool);

impl WicExportApartment {
    fn enter() -> Result<Self, SpkError> {
        use windows::Win32::Foundation::RPC_E_CHANGED_MODE;
        use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};
        let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
        if hr == RPC_E_CHANGED_MODE {
            return Ok(Self(false));
        }
        hr.ok().map_err(|e| SpkError::Io(format!("WIC COM initialization failed: {e}")))?;
        Ok(Self(true))
    }
}

impl Drop for WicExportApartment {
    fn drop(&mut self) {
        if self.0 {
            unsafe { windows::Win32::System::Com::CoUninitialize() };
        }
    }
}

/// Encodes an 8-bit `.heic` file via Windows 11 WIC `CLSID_WICHeifEncoder` (`GUID_ContainerFormatHeif`).
/// Fails cleanly with a descriptive error when the OS HEIF Image Extensions codec is not installed —
/// never writing another container under a `.heic` extension (`ExportWriter.swift:12-15`).
pub fn encode_heif_via_wic_to_file(
    partial_path: &Path,
    rgba8: &[u8],
    width: u32,
    height: u32,
    quality: u8,
    icc: &[u8],
    ppi: Option<u32>,
) -> Result<(), SpkError> {
    encode_heif_wic_frame(partial_path, rgba8, width, height, quality, icc, ppi, None)
}

fn encode_heif_wic_frame(
    partial_path: &Path, rgba8: &[u8], width: u32, height: u32, quality: u8,
    icc: &[u8], ppi: Option<u32>, gain: Option<&IsoHeifGainMap<'_>>,
) -> Result<(), SpkError> {
    let wide = path_to_wide_nul(partial_path);
    unsafe {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::GENERIC_WRITE;
        use windows::Win32::Graphics::Imaging::{
            CLSID_WICImagingFactory, GUID_ContainerFormatHeif, GUID_WICPixelFormat24bppBGR,
            GUID_WICPixelFormat32bppRGBA, IWICBitmapFrameEncode, IWICImagingFactory,
            WICBitmapEncoderNoCache,
        };
        use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
        use windows::Win32::System::Com::StructuredStorage::{IPropertyBag2, PROPBAG2};
        use windows::Win32::System::Variant::{VARIANT, VT_R4};

        let _com = WicExportApartment::enter()?;
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| SpkError::Io(format!("WIC factory creation failed: {e}")))?;

        let encoder = factory
            .CreateEncoder(&GUID_ContainerFormatHeif, std::ptr::null())
            .map_err(|e| {
                SpkError::Io(format!(
                    "This Windows system has no HEIF WIC encoder installed (install Microsoft HEIF/HEVC Image Extensions): {e}"
                ))
            })?;

        let stream = factory
            .CreateStream()
            .map_err(|e| SpkError::Io(format!("WIC CreateStream failed: {e}")))?;
        stream
            .InitializeFromFilename(PCWSTR(wide.as_ptr()), GENERIC_WRITE.0)
            .map_err(|e| SpkError::Io(format!("WIC stream open failed: {e}")))?;

        encoder
            .Initialize(&stream, WICBitmapEncoderNoCache)
            .map_err(|e| SpkError::Io(format!("WIC HEIF encoder Initialize failed: {e}")))?;

        let mut frame: Option<IWICBitmapFrameEncode> = None;
        let mut options: Option<IPropertyBag2> = None;
        encoder.CreateNewFrame(&mut frame, &mut options).map_err(|e| {
            SpkError::Io(format!("WIC could not create a HEIF frame (check HEVC encoder availability): {e}"))
        })?;
        let frame = frame.ok_or_else(|| SpkError::Io("WIC HEIF returned no frame".into()))?;
        let options = options.ok_or_else(|| SpkError::Io("WIC HEIF exposes no encoding options".into()))?;
        // WIC's documented HEIF ImageQuality is a VT_R4 fraction, not a percentage.
        let mut name: Vec<u16> = "ImageQuality".encode_utf16().chain(Some(0)).collect();
        let property = PROPBAG2 {
            pstrName: windows::core::PWSTR(name.as_mut_ptr()),
            vt: VT_R4,
            ..Default::default()
        };
        let value = VARIANT::from(f32::from(quality.clamp(1, 100)) / 100.0);
        options.Write(1, &property, &value)
            .map_err(|e| SpkError::Io(format!("HEIF encoder rejected ImageQuality: {e}")))?;
        frame.Initialize(&options)
            .map_err(|e| SpkError::Io(format!("WIC HEIF frame Initialize failed: {e}")))?;
        frame
            .SetSize(width, height)
            .map_err(|e| SpkError::Io(format!("WIC HEIF SetSize failed: {e}")))?;

        if let Some(res_ppi) = ppi {
            frame.SetResolution(res_ppi as f64, res_ppi as f64)
                .map_err(|e| SpkError::Io(format!("WIC HEIF rejected print resolution: {e}")))?;
        }

        if let Ok(color_ctx) = factory.CreateColorContext() {
            if color_ctx.InitializeFromMemory(icc).is_ok() {
                let _ = frame.SetColorContexts(&[Some(color_ctx)]);
            }
        }

        let mut pix_fmt = GUID_WICPixelFormat24bppBGR;
        frame.SetPixelFormat(&mut pix_fmt)
            .map_err(|e| SpkError::Io(format!("WIC HEIF SetPixelFormat failed: {e}")))?;

        let src_bitmap = factory
            .CreateBitmapFromMemory(
                width,
                height,
                &GUID_WICPixelFormat32bppRGBA,
                width * 4,
                rgba8,
            )
            .map_err(|e| SpkError::Io(format!("WIC HEIF CreateBitmapFromMemory failed: {e}")))?;

        frame
            .WriteSource(&src_bitmap, std::ptr::null())
            .map_err(|e| SpkError::Io(format!("WIC HEIF WriteSource failed: {e}")))?;
        if let Some(map) = gain {
            heif_gain_map::attach(&factory, &frame, map)?;
        }
        frame
            .Commit()
            .map_err(|e| SpkError::Io(format!("WIC HEIF frame Commit failed: {e}")))?;
        encoder
            .Commit()
            .map_err(|e| SpkError::Io(format!("WIC HEIF encoder Commit failed: {e}")))?;
        Ok(())
    }
}

// ============================================================================
// 6. Read-Back Verification & Atomic `export_frame` Execution (`ExportWriter.swift`)
// ============================================================================

/// WIC auto-detects by content. Verify the actual container (a matching-size PNG
/// renamed to .heic is not a HEIF), the requested print density, and decodability.
fn verify_heif_partial(path: &Path, width: u32, height: u32, ppi: Option<u32>) -> Result<(), SpkError> {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::GENERIC_READ;
    use windows::Win32::Graphics::Imaging::{
        CLSID_WICImagingFactory, GUID_ContainerFormatHeif, GUID_WICPixelFormat32bppRGBA,
        IWICImagingFactory, WICConvertBitmapSource, WICDecodeMetadataCacheOnDemand, WICRect,
    };
    use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
    let _com = WicExportApartment::enter()?;
    let fail = |e: windows::core::Error| SpkError::Io(format!("HEIF read-back failed: {e}"));
    let wide = path_to_wide_nul(path);
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER).map_err(fail)?;
        let decoder = factory.CreateDecoderFromFilename(PCWSTR(wide.as_ptr()), None, GENERIC_READ,
                                                       WICDecodeMetadataCacheOnDemand).map_err(fail)?;
        if decoder.GetContainerFormat().map_err(fail)? != GUID_ContainerFormatHeif {
            return Err(SpkError::Io("HEIF read-back found a different container".into()));
        }
        let frame = decoder.GetFrame(0).map_err(fail)?;
        let (mut w, mut h) = (0, 0);
        frame.GetSize(&mut w, &mut h).map_err(fail)?;
        if (w, h) != (width, height) || w == 0 || h == 0 || h > i32::MAX as u32 {
            return Err(SpkError::Io(format!("HEIF read-back dimensions {w}x{h} != expected {width}x{height}")));
        }
        if let Some(ppi) = ppi {
            let (mut x, mut y) = (0.0, 0.0);
            frame.GetResolution(&mut x, &mut y).map_err(fail)?;
            if x.round() != f64::from(ppi) || y.round() != f64::from(ppi) {
                return Err(SpkError::Io(format!("HEIF print resolution {x}x{y} != {ppi} PPI")));
            }
        }
        // Decode every row, without allocating a second full-sized 16-bit image.
        let bitmap = WICConvertBitmapSource(&GUID_WICPixelFormat32bppRGBA, &frame).map_err(fail)?;
        let stride = w.checked_mul(4).ok_or_else(|| SpkError::Io("HEIF row size overflow".into()))?;
        let rows = (1048576 / stride).clamp(1, h);
        let mut buf = vec![0u8; stride as usize * rows as usize];
        for y in (0..h).step_by(rows as usize) {
            let lines = (h - y).min(rows);
            let rect = WICRect { X: 0, Y: y as i32, Width: w as i32, Height: lines as i32 };
            bitmap.CopyPixels(&rect, stride, &mut buf[..stride as usize * lines as usize]).map_err(fail)?;
        }
    }
    Ok(())
}

fn verify_exif_print_ppi(bytes: &[u8], ppi: u32) -> Result<(), SpkError> {
    let exif = exif::Reader::new().read_from_container(&mut Cursor::new(bytes))
        .map_err(|e| SpkError::Io(format!("Missing print-resolution EXIF: {e}")))?;
    let unit = exif.get_field(exif::Tag::ResolutionUnit, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0));
    let has_ppi = |tag| {
        exif.get_field(tag, exif::In::PRIMARY).is_some_and(|field| {
            matches!(&field.value, exif::Value::Rational(v) if v.first().is_some_and(|r|
                r.denom != 0 && r.to_f64().round() == f64::from(ppi)))
        })
    };
    if unit != Some(2) || !has_ppi(exif::Tag::XResolution) || !has_ppi(exif::Tag::YResolution) {
        return Err(SpkError::Io(format!("Written export is not tagged at {ppi} PPI on both axes")));
    }
    Ok(())
}

/// Verifies a written partial export file on disk before moving it into place (`ExportWriter.readBack`).
pub fn verify_written_export_file(
    partial_path: &Path,
    expected_format: ExportFormat,
    expected_w: u32,
    expected_h: u32,
    expected_ppi: Option<u32>,
    expected_ultrahdr: Option<&UltraHdrDeclaration>,
) -> Result<u64, SpkError> {
    if expected_format == ExportFormat::HEIF {
        if expected_ultrahdr.is_some() {
            return Err(SpkError::Io("HEIF HDR gain-map read-back is not implemented".into()));
        }
        verify_heif_partial(partial_path, expected_w, expected_h, expected_ppi)?;
        return Ok(std::fs::metadata(partial_path)?.len());
    }
    let bytes = ImgBytes::from(std::fs::read(partial_path)?);
    if bytes.is_empty() {
        return Err(SpkError::Io("Written export file is 0 bytes".into()));
    }

    match expected_format {
        ExportFormat::JPEG => {
            if let Some(ppi) = expected_ppi {
                verify_exif_print_ppi(&bytes, ppi)?;
            }
            if bytes.len() < 4 || &bytes[0..2] != b"\xFF\xD8" {
                return Err(SpkError::Io("Written JPEG lacks SOI marker".into()));
            }
            let dec = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&bytes))
                .map_err(|e| SpkError::Io(format!("Written JPEG failed read-back decode: {e}")))?;
            let (w, h) = dec.dimensions();
            if w != expected_w || h != expected_h {
                return Err(SpkError::Io(format!(
                    "JPEG read-back dimensions {w}x{h} != expected {expected_w}x{expected_h}"
                )));
            }
            let icc = crate::raw_decode::extract_raster_icc_bytes(&bytes);
            if icc.is_none() {
                return Err(SpkError::Io("Written JPEG is missing embedded ICC profile".into()));
            }
            if let Some(decl) = expected_ultrahdr {
                let read = read_ultrahdr_jpeg(&bytes)?;
                if !read.is_consistent()
                    || read.primary_version.as_deref() != Some("1.0")
                    || read.map_version.as_deref() != Some("1.0")
                    || read.base_rendition_is_hdr.as_deref() != Some("False")
                    || read.map_fields.get("GainMapMax").map(String::as_str)
                        != Some(decl.gain_map_max.as_str())
                    || read.map_fields.get("Gamma").map(String::as_str) != Some(decl.gamma.as_str())
                {
                    return Err(SpkError::Io(
                        "UltraHDR JPEG read-back failed MPF/hdrgm consistency check".into(),
                    ));
                }
            }
        }
        ExportFormat::PNG => {
            if bytes.len() < 8 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
                return Err(SpkError::Io("Written PNG lacks PNG signature".into()));
            }
            let dec = image::codecs::png::PngDecoder::new(Cursor::new(&bytes))
                .map_err(|e| SpkError::Io(format!("Written PNG failed read-back decode: {e}")))?;
            let (w, h) = dec.dimensions();
            if w != expected_w || h != expected_h {
                return Err(SpkError::Io(format!(
                    "PNG read-back dimensions {w}x{h} != expected {expected_w}x{expected_h}"
                )));
            }
            if dec.color_type() != image::ColorType::Rgb8 {
                return Err(SpkError::Io("Written PNG is not 8-bit RGB".into()));
            }
            if let Some(ppi) = expected_ppi {
                let png = Png::from_bytes(bytes.clone()).map_err(|e| SpkError::Io(e.to_string()))?;
                let phys = png.chunk_by_type(*b"pHYs").map(|c| c.contents().as_ref());
                let ppm = (f64::from(ppi) / 0.0254).round() as u32;
                let xy = ppm.to_be_bytes();
                if !matches!(phys, Some(d) if d.len() == 9 && d[..4] == xy && d[4..8] == xy && d[8] == 1) {
                    return Err(SpkError::Io(format!("PNG is not tagged at {ppi} PPI on both axes")));
                }
            }
            if crate::raw_decode::extract_raster_icc_bytes(&bytes).is_none() {
                return Err(SpkError::Io("Written PNG is missing embedded iCCP profile".into()));
            }
        }
        ExportFormat::TIFF => {
            let mut dec = image::codecs::tiff::TiffDecoder::new(Cursor::new(&bytes))
                .map_err(|e| SpkError::Io(format!("Written TIFF failed read-back decode: {e}")))?;
            let (w, h) = dec.dimensions();
            if w != expected_w || h != expected_h {
                return Err(SpkError::Io(format!(
                    "TIFF read-back dimensions {w}x{h} != expected {expected_w}x{expected_h}"
                )));
            }
            if !matches!(dec.color_type(), image::ColorType::Rgb16 | image::ColorType::Rgba16) {
                return Err(SpkError::Io(
                    "Written TIFF did not preserve 16-bit per channel depth".into(),
                ));
            }
            if dec.icc_profile().ok().flatten().is_none() {
                return Err(SpkError::Io("Written TIFF is missing embedded 0x8773 ICC profile".into()));
            }
            if let Some(ppi) = expected_ppi {
                let exif_check = ExifMetadata::read_from_exif_bytes(&bytes);
                if exif_check.orientation != 1 {
                    return Err(SpkError::Io(format!(
                        "TIFF read-back Orientation {} != 1",
                        exif_check.orientation
                    )));
                }
                verify_exif_print_ppi(&bytes, ppi)?;
            }
        }
        ExportFormat::HEIF => unreachable!("handled before reading the file into memory"),
    }

    Ok(bytes.len() as u64)
}

fn export_colour_to_target(c: ExportColour) -> ColorSpaceTarget {
    match c {
        ExportColour::SRgb => ColorSpaceTarget::SRgb,
        ExportColour::AdobeRgb => ColorSpaceTarget::AdobeRgb1998,
        ExportColour::DisplayP3 => ColorSpaceTarget::DisplayP3,
        ExportColour::ProPhoto => ColorSpaceTarget::ProPhotoRgb,
    }
}

/// Executes a complete atomic [`ExportJob`] (including `CineonView` for DI, `SizePage`, `Layer2Export`
/// with up to 8 `MaskStage::Finished` `uint16` masks + `.cube` 3D LUT, `WatermarkStage::Full` compositing
/// + `(1 - alpha)` HDR hold plane, `PrintSheetComposer`, ICC/EXIF/PPI muxing, UltraHDR gain map,
/// read-back verification, and `MoveFileExW` commit).
pub fn execute_export_job(
    gpu: &GpuContext,
    transformer: &OutputTransformer,
    setups: &ColourSetupCache,
    catalog: Option<&StockCatalog>,
    job: &ExportJob,
) -> Result<ExportOutcome, SpkError> {
    let default_ctx = ExportResourceContext::default();
    execute_export_job_with_context(gpu, transformer, setups, catalog, &default_ctx, job)
}

pub fn execute_export_job_with_context<'a>(
    gpu: &GpuContext,
    transformer: &OutputTransformer,
    setups: &ColourSetupCache,
    catalog: Option<&StockCatalog>,
    ctx: &ExportResourceContext<'a>,
    job: &ExportJob,
) -> Result<ExportOutcome, SpkError> {
    if job.developed_working.width == 0 || job.developed_working.height == 0 {
        return Err(SpkError::InvalidParam("Cannot export empty 0x0 working image".into()));
    }
    if job.print_layout.is_some() {
        PrintSheetComposer::validate_format(job.recipe.format)?;
    }

    let iso_heif = job.recipe.iso_hdr_heif;
    if iso_heif {
        if job.recipe.format != ExportFormat::HEIF || job.print_layout.is_some() {
            return Err(SpkError::InvalidParam("ISO HDR HEIF requires HEIF photo export, not a print sheet or another format.".into()));
        }
        if !job.edit.hdr.enable_hdr || !job.edit.applies_film() {
            return Err(SpkError::InvalidParam("ISO HDR HEIF requires Enable HDR and an active film rendition; select standard HEIF for SDR.".into()));
        }
        let ok = job.hdr_curve.as_ref().is_some_and(|c| {
            (0.01..=32.0).contains(&c.top_log2) && c.top_log2 > 0.01 &&
            [c.lo_log2,c.hi_log2,c.kappa,c.rho_max,c.tau,c.grain_sigma_px].iter().all(|x|x.is_finite()) &&
            [&c.ks_256,&c.slope_256].iter().all(|v|v.len() >= 256 && v[..256].iter().all(|x|x.is_finite()))
        });
        if !ok {
            return Err(SpkError::InvalidParam("ISO HDR HEIF requires a valid nonzero HDR session curve; no SDR fallback.".into()));
        }
        probe_iso_heif_gain_map_encoder()?;
    }

    // The default recipe requires Apple's dual declaration. The separately named ISO-only
    // API is not a substitute. Reject this layout before any transformation or file creation.
    if !iso_heif && job.recipe.format == ExportFormat::HEIF
        && (job.edit.hdr.enable_hdr || job.hdr_curve.as_ref().is_some_and(|c| c.top_log2 > 0.01 && !c.ks_256.is_empty()))
    {
        return Err(SpkError::InvalidParam(
            "HDR HEIF export is unavailable on Windows. Use JPEG for an HDR gain map, or disable HDR to export SDR HEIF.".into(),
        ));
    }
    std::fs::create_dir_all(&job.destination_folder)?;
    let exif_meta = ExifMetadata::read_from_path(&job.source_path);
    let naming_ctx = build_naming_context(&job.source_path, &job.edit, catalog, &exif_meta, None);

    // 0. Digital Intermediate (`DIView-Cineon-to-ProPhoto.cube.zst`): convert 10-bit Cineon Log -> ProPhoto ROMM
    let working_uncut: GpuImageHandle = if job.edit.applies_film()
        && job.edit.digital_intermediate
        && !job.developed_working.stamp.contains("cineon_view")
    {
        if let Some(cv) = ctx.cineon_view {
            cv.apply_view(gpu, &job.developed_working)?
        } else if let Ok(cv_lazy) = CineonView::load_default() {
            cv_lazy.apply_view(gpu, &job.developed_working)?
        } else {
            job.developed_working.clone()
        }
    } else {
        job.developed_working.clone()
    };

    let uncut_w = working_uncut.width;
    let uncut_h = working_uncut.height;
    let crop_active = !is_crop_identity(&job.edit.print_crop);

    // Determine post-crop full dimensions
    let (post_crop_w, post_crop_h) = if !crop_active {
        (uncut_w, uncut_h)
    } else {
        let cx = job.edit.print_crop.crop_x.clamp(0.0, 0.99);
        let cy = job.edit.print_crop.crop_y.clamp(0.0, 0.99);
        let rw = job.edit.print_crop.crop_w.clamp(0.01, 1.0 - cx);
        let rh = job.edit.print_crop.crop_h.clamp(0.01, 1.0 - cy);
        let bw = ((rw * (uncut_w as f32)).round() as u32).max(1);
        let bh = ((rh * (uncut_h as f32)).round() as u32).max(1);
        if (job.edit.print_crop.quarter_turns % 2) == 1 {
            (bh, bw)
        } else {
            (bw, bh)
        }
    };

    // Determine target picture dimensions & optional PrintSheetPlan
    let (sheet_plan, pic_target_w, pic_target_h, tagged_ppi) = if let Some(ref layout) = job.print_layout {
        let (plan, rw, rh) = PrintSheetComposer::target_render_dimensions(
            layout,
            post_crop_w,
            post_crop_h,
            DEFAULT_PRINT_SHEET_LIMIT_MP,
        )?;
        let ppi = plan.layout.ppi;
        (Some(plan), rw, rh, Some(ppi))
    } else {
        let sized = plan_export_size(&job.recipe, post_crop_w, post_crop_h, None, None)?;
        (None, sized.width, sized.height, sized.tagged_ppi)
    };

    // Default JPEG gain map or explicitly requested ISO-only HEIF; print sheets stay SDR.
    let hdr_active = sheet_plan.is_none()
        && (job.recipe.format == ExportFormat::JPEG || iso_heif)
        && job
            .hdr_curve
            .as_ref()
            .is_some_and(|c| c.top_log2 > 0.01 && (job.edit.hdr.enable_hdr || !c.ks_256.is_empty()));

    // Resolve `.cube` 3D LUT (bypassed when `hdr_active`, matching `Layer2Kernel` & `Layer2LUT.swift`)
    let resolved_lut: Option<(CubeLutData, f32)> = if job.edit.adjustments.enabled && (!hdr_active || iso_heif) {
        job.edit
            .adjustments
            .lut
            .as_ref()
            .and_then(|lref| {
                let data = resolve_export_cube_lut(lref, ctx)?;
                let inten = (lref.intensity / 100.0).clamp(0.0, 1.0);
                (inten > 0.0).then_some((data, inten))
            })
    } else {
        None
    };

    // Bake up to 8 active `MaskStage::Finished` local masks onto canonical `uint16` planes
    let baked_locals: Vec<BakedExportLocalLayer> = if job.edit.adjustments.enabled {
        let candidate_layers: Vec<&MaskLayer> = job
            .edit
            .masks
            .iter()
            .filter(|m| {
                m.enabled
                    && m.stage == MaskStage::Finished
                    && m.opacity > 0.0
                    && m.finished_adjustments.enabled
            })
            .collect();

        if candidate_layers.is_empty() {
            Vec::new()
        } else {
            let needs_found = candidate_layers.iter().any(|m| {
                m.parts
                    .iter()
                    .any(|p| p.enabled && matches!(p.geometry, MaskGeometry::Found { .. }))
            });
            let lazy_found = if needs_found && ctx.found_masks.is_none() {
                Some(detect_export_found_masks_fallback(
                    gpu,
                    transformer,
                    setups,
                    &working_uncut,
                ))
            } else {
                None
            };
            let found_ref = ctx.found_masks.or(lazy_found.as_ref());
            let (canon_w, canon_h) = export_canonical_plane_size(uncut_w, uncut_h);

            let mut out_layers = Vec::with_capacity(MaskLayer::MAX_ACTIVE_PER_STAGE);
            for m in candidate_layers {
                let d = m.finished_adjustments.clamped();
                let d0 = [d.exposure, d.contrast, d.brightness, d.highlights];
                let d1 = [d.shadows, -d.blacks, d.whites, d.saturation];
                let d2 = [d.vibrance, d.temperature, d.tint];
                let all_zero = d0.iter().all(|&v| v.abs() < 1e-6)
                    && d1.iter().all(|&v| v.abs() < 1e-6)
                    && d2.iter().all(|&v| v.abs() < 1e-6);
                if all_zero {
                    continue;
                }
                let plane_u16 = bake_export_mask_u16(m, canon_w, canon_h, found_ref);
                out_layers.push(BakedExportLocalLayer {
                    plane_u16,
                    plane_w: canon_w,
                    plane_h: canon_h,
                    opacity: m.opacity.clamp(0.0, 1.0),
                    d0,
                    d1,
                    d2,
                });
                if out_layers.len() >= MaskLayer::MAX_ACTIVE_PER_STAGE {
                    break;
                }
            }
            out_layers
        }
    } else {
        Vec::new()
    };

    let has_full_watermarks = job
        .edit
        .watermarks
        .iter()
        .any(|w| w.enabled && w.stage == WatermarkStage::Full && w.opacity > 1e-4);
    let l2_active = job.edit.adjustments.enabled
        && (!is_layer2_sliders_neutral(&job.edit.adjustments)
            || !baked_locals.is_empty()
            || resolved_lut.is_some());
    let needs_p3_stage = l2_active || has_full_watermarks;

    let needs_geom = crop_active || pic_target_w != uncut_w || pic_target_h != uncut_h;

    let working_for_transform: GpuImageHandle = if needs_geom {
        let raw_bytes = readback_rgba16f_bytes(gpu, &working_uncut)?;
        let raw_u16: &[u16] = bytemuck::cast_slice(&raw_bytes);
        let mut src_f32 = Vec::with_capacity((raw_u16.len() / 4) as usize);
        for chunk in raw_u16.chunks_exact(4) {
            src_f32.push([
                f16::from_bits(chunk[0]).to_f32(),
                f16::from_bits(chunk[1]).to_f32(),
                f16::from_bits(chunk[2]).to_f32(),
                f16::from_bits(chunk[3]).to_f32(),
            ]);
        }
        let (cut, cw, ch) = crop_and_resize_rgba_f32(
            &src_f32,
            uncut_w,
            uncut_h,
            &job.edit.print_crop,
            Some((pic_target_w, pic_target_h)),
        );
        let mut half_u16 = vec![0u16; (cw as usize) * (ch as usize) * 4];
        half_u16
            .par_chunks_exact_mut(4)
            .zip(cut.par_iter())
            .for_each(|(dst, px)| {
                dst[0] = f16::from_f32(px[0]).to_bits();
                dst[1] = f16::from_f32(px[1]).to_bits();
                dst[2] = f16::from_f32(px[2]).to_bits();
                dst[3] = f16::from_f32(px[3]).to_bits();
            });
        upload_rgba16f_bytes(
            gpu,
            bytemuck::cast_slice(&half_u16),
            cw,
            ch,
            "export-cropped-working",
        )?
    } else {
        working_uncut.clone()
    };

    let pic_w = working_for_transform.width;
    let pic_h = working_for_transform.height;
    let target_space = export_colour_to_target(job.recipe.colour);
    let wants_16bit = job.recipe.format.bit_depth() == 16;

    // 2. Transform (`ProPhoto -> Display P3 -> Layer 2 (+ Local Masks + 3D LUT) -> Full Watermarks -> target`
    //    when `needs_p3_stage`, else `ProPhoto -> target`).
    let (pic_u8, pic_u16, p3_for_hdr, watermark_hold_alpha): (
        Option<Vec<u8>>,
        Option<Vec<u16>>,
        Option<Vec<u16>>,
        Option<Vec<f32>>,
    ) = if needs_p3_stage {
        let to_p3 = setups.output_transform_setup("ProPhoto RGB", "Display P3", false)?;
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-export-to-p3"),
        });
        let p3_tex = transformer.encode_to_texture(gpu, &mut enc, &working_for_transform, &to_p3, "p3")?;
        gpu.queue.submit(Some(enc.finish()));

        let p3_bytes = readback_rgba16f_bytes(gpu, &p3_tex)?;
        let p3_u16_bits: &[u16] = bytemuck::cast_slice(&p3_bytes);
        let mut p3_f32: Vec<[f32; 4]> = p3_u16_bits
            .chunks_exact(4)
            .map(|c| {
                [
                    f16::from_bits(c[0]).to_f32(),
                    f16::from_bits(c[1]).to_f32(),
                    f16::from_bits(c[2]).to_f32(),
                    1.0,
                ]
            })
            .collect();

        if l2_active {
            let lut_arg = resolved_lut.as_ref().map(|(d, i)| (d, *i));
            apply_layer2_in_display_p3(
                &mut p3_f32,
                pic_w,
                pic_h,
                uncut_w,
                uncut_h,
                &job.edit.print_crop,
                &job.edit.adjustments,
                &baked_locals,
                lut_arg,
            );
        }

        let wm_hold = if has_full_watermarks {
            composite_full_watermarks_in_display_p3(
                &mut p3_f32,
                pic_w,
                pic_h,
                &job.edit.watermarks,
                ctx,
            )
        } else {
            None
        };

        let p3_hdr_u16 = if hdr_active {
            Some(
                p3_f32
                    .iter()
                    .flat_map(|px| {
                        [
                            (px[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (px[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (px[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            65535u16,
                        ]
                    })
                    .collect::<Vec<u16>>(),
            )
        } else {
            None
        };

        if target_space == ColorSpaceTarget::DisplayP3 {
            if wants_16bit {
                let u16_out: Vec<u16> = p3_f32
                    .iter()
                    .flat_map(|px| {
                        [
                            (px[0].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (px[1].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            (px[2].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16,
                            65535u16,
                        ]
                    })
                    .collect();
                (None, Some(u16_out), p3_hdr_u16, wm_hold)
            } else {
                let u8_out: Vec<u8> = p3_f32
                    .iter()
                    .flat_map(|px| {
                        [
                            (px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            (px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                            255u8,
                        ]
                    })
                    .collect();
                (Some(u8_out), None, p3_hdr_u16, wm_hold)
            }
        } else {
            // Upload graded+watermarked Display P3 texture and run `Display P3 -> target_space` on GPU
            let mut half_u16 = vec![0u16; (pic_w as usize) * (pic_h as usize) * 4];
            for (dst, px) in half_u16.chunks_exact_mut(4).zip(p3_f32.iter()) {
                dst[0] = f16::from_f32(px[0]).to_bits();
                dst[1] = f16::from_f32(px[1]).to_bits();
                dst[2] = f16::from_f32(px[2]).to_bits();
                dst[3] = f16::ONE.to_bits();
            }
            let graded_p3_gpu = upload_rgba16f_bytes(
                gpu,
                bytemuck::cast_slice(&half_u16),
                pic_w,
                pic_h,
                "export-graded-p3",
            )?;
            let to_file = setups.output_transform_setup("Display P3", target_space.engine_name(), false)?;
            if wants_16bit {
                let u16_out = transformer.transform_to_u16_rgba(gpu, &graded_p3_gpu, &to_file)?;
                (None, Some(u16_out), p3_hdr_u16, wm_hold)
            } else {
                let u8_out = transformer.transform_to_u8_rgba(gpu, &graded_p3_gpu, &to_file)?;
                (Some(u8_out), None, p3_hdr_u16, wm_hold)
            }
        }
    } else {
        let to_file = setups.output_transform_setup("ProPhoto RGB", target_space.engine_name(), false)?;
        let p3_hdr_u16 = if hdr_active {
            let to_p3 = setups.output_transform_setup("ProPhoto RGB", "Display P3", false)?;
            Some(transformer.transform_to_u16_rgba(gpu, &working_for_transform, &to_p3)?)
        } else {
            None
        };
        if wants_16bit {
            let u16_out = transformer.transform_to_u16_rgba(gpu, &working_for_transform, &to_file)?;
            (None, Some(u16_out), p3_hdr_u16, None)
        } else {
            let u8_out = transformer.transform_to_u8_rgba(gpu, &working_for_transform, &to_file)?;
            (Some(u8_out), None, p3_hdr_u16, None)
        }
    };

    // 3. Apply `PrintSheetComposer` when `print_layout` is active
    let (final_u8, final_u16, final_w, final_h) = if let Some(ref plan) = sheet_plan {
        if wants_16bit {
            let sheet16 = PrintSheetComposer::compose_rgba16(
                pic_u16.as_deref().unwrap(),
                pic_w,
                pic_h,
                plan,
            )?;
            (None, Some(sheet16), plan.sheet_width_px, plan.sheet_height_px)
        } else {
            let sheet8 = PrintSheetComposer::compose_rgba8(
                pic_u8.as_deref().unwrap(),
                pic_w,
                pic_h,
                plan,
            )?;
            (Some(sheet8), None, plan.sheet_width_px, plan.sheet_height_px)
        }
    } else {
        (pic_u8, pic_u16, pic_w, pic_h)
    };

    // 4. Resolve a candidate export name and a private same-directory staging path.
    let final_path = resolve_export_destination_path(
        &job.destination_folder,
        &job.recipe,
        &naming_ctx,
        None,
    );
    // Independent of the output file name (including long or non-ASCII stems).
    let partial_path = job.destination_folder.join(format!(".partial-{}", Uuid::new_v4()));

    let icc_bytes = load_export_icc_profile(job.recipe.colour)?;
    let exif_tiff = build_sanitized_exif_tiff_bytes(&exif_meta, tagged_ppi);

    let mut expected_ultrahdr: Option<UltraHdrDeclaration> = None;

    let write_res: Result<(), SpkError> = (|| {
        match job.recipe.format {
            ExportFormat::JPEG => {
                let base_jpeg = encode_jpeg_with_metadata(
                    final_u8.as_deref().unwrap(),
                    final_w,
                    final_h,
                    job.recipe.quality,
                    &icc_bytes,
                    &exif_tiff,
                    tagged_ppi,
                )?;
                let out_bytes = if let (true, Some(curve), Some(p3_16)) =
                    (hdr_active, job.hdr_curve.as_ref(), p3_for_hdr.as_deref())
                {
                    let (codes, apple_h, decl) = compute_hdr_gain_map_codes(
                        p3_16,
                        final_w,
                        final_h,
                        curve,
                        watermark_hold_alpha.as_deref(),
                    )?;
                    let muxed = mux_ultrahdr_jpeg(&base_jpeg, &codes, final_w, final_h, apple_h, &decl)?;
                    expected_ultrahdr = Some(decl);
                    muxed
                } else {
                    base_jpeg
                };
                write_and_sync_file(&partial_path, &out_bytes)
            }
            ExportFormat::PNG => {
                let png_bytes = encode_png_with_metadata(
                    final_u8.as_deref().unwrap(),
                    final_w,
                    final_h,
                    &icc_bytes,
                    &exif_tiff,
                    tagged_ppi,
                )?;
                write_and_sync_file(&partial_path, &png_bytes)
            }
            ExportFormat::TIFF => {
                let tiff_bytes = encode_tiff16_with_metadata(
                    final_u16.as_deref().unwrap(),
                    final_w,
                    final_h,
                    &icc_bytes,
                    &exif_meta,
                    tagged_ppi,
                )?;
                write_and_sync_file(&partial_path, &tiff_bytes)
            }
            ExportFormat::HEIF if iso_heif => {
                let curve = job.hdr_curve.as_ref().ok_or_else(|| SpkError::InvalidParam("Missing ISO HDR curve".into()))?;
                let p3 = p3_for_hdr.as_deref().ok_or_else(|| SpkError::InvalidParam("Missing ISO HDR source plane".into()))?;
                let (codes, headroom, _) = compute_hdr_codes_for_layout(
                    p3, final_w, final_h, curve, watermark_hold_alpha.as_deref(), false)?;
                if codes.iter().all(|&c| c == 0) {
                    return Err(SpkError::InvalidParam("ISO HDR HEIF: the image has no positive gain; no SDR fallback.".into()));
                }
                let map = IsoHeifGainMap { width: final_w, height: final_h, codes: &codes, headroom, gamma: 1.0 };
                encode_heif_wic_frame(&partial_path, final_u8.as_deref().unwrap(),
                                      final_w, final_h, job.recipe.quality, &icc_bytes, tagged_ppi, Some(&map))?;
                heif_gain_map::verify_map(&partial_path, &map)?;
                heif_gain_map::verify_sdr_control(&partial_path,final_u8.as_deref().unwrap(),final_w,final_h,
                                                  job.recipe.quality,&icc_bytes,tagged_ppi)
            }
            ExportFormat::HEIF => encode_heif_via_wic_to_file(
                &partial_path,
                final_u8.as_deref().unwrap(),
                final_w,
                final_h,
                job.recipe.quality,
                &icc_bytes,
                tagged_ppi,
            ),
        }
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&partial_path);
        return Err(err);
    }

    // 5. Read-back verification BEFORE atomic rename!
    let verified_bytes = match verify_written_export_file(
        &partial_path,
        job.recipe.format,
        final_w,
        final_h,
        tagged_ppi,
        expected_ultrahdr.as_ref(),
    ) {
        Ok(b) => b,
        Err(err) => {
            let _ = std::fs::remove_file(&partial_path);
            return Err(err);
        }
    };

    // Commit must not replace a file created while we were encoding or verifying the image.
    let final_path = match publish_verified_export(&partial_path, final_path, || {
        resolve_export_destination_path(&job.destination_folder, &job.recipe, &naming_ctx, None)
    }) {
        Ok(path) => path,
        Err(err) => {
            let _ = std::fs::remove_file(&partial_path);
            return Err(err);
        }
    };

    // Unused-import guard for `Rgb`/`Rgba`/`FilterType`
    let _ = (
        std::marker::PhantomData::<Rgb<u8>>,
        std::marker::PhantomData::<Rgba<u8>>,
        FilterType::Lanczos3,
    );

    Ok(ExportOutcome {
        written_path: final_path,
        width: final_w,
        height: final_h,
        bytes: verified_bytes,
    })
}

/// Publish an already verified, same-directory temporary file, never overwriting a sibling.
fn publish_verified_export(
    partial: &Path,
    mut destination: PathBuf,
    mut alternative: impl FnMut() -> PathBuf,
) -> Result<PathBuf, SpkError> {
    use windows::core::{HRESULT, PCWSTR};
    use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS};
    use windows::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};
    let src = path_to_wide_nul(partial);
    for _ in 0..64 {
        let dst = path_to_wide_nul(&destination);
        // No REPLACE_EXISTING and no COPY_ALLOWED: this is a single-volume, no-clobber move.
        let result = unsafe {
            MoveFileExW(PCWSTR(src.as_ptr()), PCWSTR(dst.as_ptr()), MOVEFILE_WRITE_THROUGH)
        };
        match result {
            Ok(()) => return Ok(destination),
            Err(e) if e.code() == HRESULT::from_win32(ERROR_ALREADY_EXISTS.0)
                || e.code() == HRESULT::from_win32(ERROR_FILE_EXISTS.0) => {
                destination = alternative();
            }
            Err(e) => return Err(SpkError::Io(format!("Cannot publish '{}': {e}", destination.display()))),
        }
    }
    Err(SpkError::Io("Concurrent exports repeatedly claimed the destination; retry export.".into()))
}

#[cfg(test)]
mod export_parity_tests {
    use super::*;

    fn pixels() -> Vec<u8> {
        let mut state = 123456789u32;
        (0..256 * 256).flat_map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let [r, g, b, _] = state.to_le_bytes();
            [r, g, b, 255]
        }).collect()
    }

    #[test]
    fn print_density_is_verified_from_exported_files() {
        let dir = tempfile::tempdir().unwrap();
        let icc = load_export_icc_profile(ExportColour::SRgb).unwrap();
        let exif = ExifMetadata::default();
        for written_ppi in [None, Some(300)] {
            let tags = build_sanitized_exif_tiff_bytes(&exif, written_ppi);
            for (format, bytes) in [
                (ExportFormat::JPEG, encode_jpeg_with_metadata(&[128; 64], 4, 4, 92, &icc, &tags, written_ppi).unwrap()),
                (ExportFormat::PNG, encode_png_with_metadata(&[128; 64], 4, 4, &icc, &tags, written_ppi).unwrap()),
                (ExportFormat::TIFF, encode_tiff16_with_metadata(&[32768; 64], 4, 4, &icc, &exif, written_ppi).unwrap()),
            ] {
                let path = dir.path().join("fixture.partial");
                std::fs::write(&path, bytes).unwrap();
                verify_written_export_file(&path, format, 4, 4, written_ppi, None).unwrap();
                let wrong = Some(if written_ppi.is_some() { 301 } else { 300 });
                assert!(verify_written_export_file(&path, format, 4, 4, wrong, None).is_err(), "{format:?}");
            }
        }
    }

    #[test]
    fn heif_rejects_other_decodable_containers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("renamed.heic");
        image::save_buffer_with_format(&path, &[128; 16], 2, 2, image::ColorType::Rgba8,
                                       image::ImageFormat::Png).unwrap();
        let err = verify_written_export_file(&path, ExportFormat::HEIF, 2, 2, None, None).unwrap_err();
        assert!(err.to_string().contains("different container"), "{err}");
    }

    #[test]
    #[ignore = "requires the optional Windows HEIF + HEVC encoder; exercise explicitly on capable hosts"]
    fn installed_heif_codec_really_honours_quality() {
        let dir = tempfile::tempdir().unwrap();
        let icc = load_export_icc_profile(ExportColour::SRgb).unwrap();
        let pixels = pixels();
        let encode = |quality: u8| {
            let path = dir.path().join(format!("q{quality}.heic"));
            encode_heif_via_wic_to_file(&path, &pixels, 256, 256, quality, &icc, None).unwrap();
            verify_written_export_file(&path, ExportFormat::HEIF, 256, 256, None, None).unwrap();
            let (decoded, w, h, _) = crate::raw_decode::decode_wic_rgba16_cpu(&path).unwrap();
            assert_eq!((w, h), (256, 256));
            let mse = pixels.chunks_exact(4).zip(decoded.chunks_exact(4)).map(|(p, d)|
                (0..3).map(|i| (f64::from(p[i]) - f64::from(d[i]) / 257.0).powi(2)).sum::<f64>()
            ).sum::<f64>() / (256.0 * 256.0 * 3.0);
            (std::fs::metadata(path).unwrap().len(), mse)
        };
        let (low_size, low_error) = encode(5);
        let (high_size, high_error) = encode(95);
        eprintln!("HEIF Q5 {low_size} bytes, MSE {low_error:.2}; Q95 {high_size} bytes, MSE {high_error:.2}");
        assert!(high_size > low_size && high_error < low_error);
    }
}

#[cfg(test)]
mod publish_tests {
    use super::*;

    #[test]
    fn a_late_collision_never_replaces_an_existing_export() {
        let dir = tempfile::tempdir().unwrap();
        let partial = dir.path().join("encoded.partial");
        let first = dir.path().join("photo.jpg");
        let second = dir.path().join("photo-2.jpg");
        std::fs::write(&partial, b"new").unwrap();
        std::fs::write(&first, b"existing").unwrap();
        assert_eq!(publish_verified_export(&partial, first.clone(), || second.clone()).unwrap(), second);
        assert_eq!(std::fs::read(first).unwrap(), b"existing");
        assert_eq!(std::fs::read(second).unwrap(), b"new");
        assert!(!partial.exists());
    }
}

fn write_and_sync_file(path: &Path, bytes: &[u8]) -> Result<(), SpkError> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    Ok(())
}
