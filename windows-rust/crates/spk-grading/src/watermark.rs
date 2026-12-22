//! Pre-film `WatermarkBase` (linear ProPhoto `+3.0 EV` / `+4.5 EV` DI white) and post-grade
//! `WatermarkComposite` (`Full` watermarks outputting `(1 - alpha)` HDR hold plane & gain-code
//! unboost, `WatermarkBase.swift` + `WatermarkComposite.swift`).

use std::collections::HashMap;
use std::path::Path;

use parking_lot::Mutex;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{
    WatermarkAnchor, WatermarkFill, WatermarkPlacement, WatermarkStage,
};
use spk_contracts::SpkError;

use crate::repair::{read_gpu_image_rgba_f32, upload_rgba16f_gpu_image};

/// Straight-alpha sRGB8 bitmap rasterized for a watermark asset or text label.
#[derive(Clone, Debug)]
pub struct WatermarkBitmap {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// Output of `WatermarkRenderer::composite_full` (`WatermarkComposite.swift`), pairing the
/// composited image with the tight `(1 - alpha)` hold plane consumed by `HdrRenditionEngine`.
#[derive(Clone, Debug)]
pub struct WatermarkCompositeOutput {
    pub image: GpuImageHandle,
    /// Tight `width * height` plane of `(1 - alpha)` (`1.0` where unmarked, `0.0` under opaque mark).
    pub hold_one_minus_alpha: Vec<f32>,
    pub has_marks: bool,
}

/// Bradford D65 linear sRGB -> D50 linear ProPhoto RGB 3x3 (`WatermarkBase.swift`).
const SRGB_D65_TO_PROPHOTO_D50: [[f32; 3]; 3] = [
    [0.5292800, 0.3301750, 0.1405450],
    [0.0983740, 0.8734610, 0.0281650],
    [0.0168830, 0.1176720, 0.8654450],
];

/// D65 linear sRGB -> D65 linear Display P3 3x3 (`WatermarkComposite.swift`).
const SRGB_D65_TO_DISPLAY_P3: [[f32; 3]; 3] = [
    [0.8224621, 0.1775380, 0.0000000],
    [0.0331941, 0.9668058, 0.0000000],
    [0.0170827, 0.0723974, 0.9105199],
];

#[inline]
fn srgb_u8_to_linear(u: u8) -> f32 {
    let v = (u as f32) * (1.0 / 255.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(v: f32) -> f32 {
    let c = v.max(0.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Computes top-left pixel placement `(dst_x, dst_y)` for a scaled `(mark_w, mark_h)` stamp on `(canvas_w, canvas_h)`.
pub fn resolve_anchor_origin(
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
        WatermarkAnchor::TopLeft | WatermarkAnchor::MiddleLeft | WatermarkAnchor::BottomLeft => {
            margin
        }
        WatermarkAnchor::TopCenter | WatermarkAnchor::Center | WatermarkAnchor::BottomCenter => {
            0.5 * (cw - mw)
        }
        WatermarkAnchor::TopRight | WatermarkAnchor::MiddleRight | WatermarkAnchor::BottomRight => {
            cw - mw - margin
        }
    };
    let base_y = match anchor {
        WatermarkAnchor::TopLeft | WatermarkAnchor::TopCenter | WatermarkAnchor::TopRight => margin,
        WatermarkAnchor::MiddleLeft | WatermarkAnchor::Center | WatermarkAnchor::MiddleRight => {
            0.5 * (ch - mh)
        }
        WatermarkAnchor::BottomLeft
        | WatermarkAnchor::BottomCenter
        | WatermarkAnchor::BottomRight => ch - mh - margin,
    };

    // Normalized `offset_x`, `offset_y` (`-1..+1` of canvas dimension, or pixel offset if `|off| > 1.5`)
    let dx = if offset_x.abs() <= 1.5 {
        offset_x * cw
    } else {
        offset_x
    };
    let dy = if offset_y.abs() <= 1.5 {
        offset_y * ch
    } else {
        offset_y
    };
    ((base_x + dx).round() as i32, (base_y + dy).round() as i32)
}

/// Attenuates ISO 21496-1 8-bit gain-map codes (`0..=255`) under `Full` watermarks using the
/// `(1 - alpha)` hold plane (`WatermarkComposite.swift` unboost: `code' = round(code * hold)`).
pub fn unboost_hdr_gain_codes(codes_u8: &mut [u8], hold_one_minus_alpha: &[f32]) {
    for (c, &hold) in codes_u8.iter_mut().zip(hold_one_minus_alpha.iter()) {
        let h = hold.clamp(0.0, 1.0);
        if h < 1.0 {
            *c = ((*c as f32) * h).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Zero-DLL built-in 5x7 crisp scalable bitmap glyph generator for `WatermarkFill::Text`.
fn glyph_5x7(ch: char) -> [u8; 7] {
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
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        '\'' => [0b00100, 0b00100, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00000, 0b00100],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '@' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110],
        '©' => [0b01110, 0b10001, 0b10110, 0b10100, 0b10110, 0b10001, 0b01110],
        ' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b10101, 0b10101, 0b10101, 0b10001, 0b11111],
    }
}

fn rasterize_text_watermark(
    content: &str,
    bold: bool,
    colour_rgba: [u8; 4],
    target_height_px: u32,
) -> Option<WatermarkBitmap> {
    let chars: Vec<char> = content.chars().take(128).collect();
    if chars.is_empty() {
        return None;
    }
    let cell_scale = (target_height_px.max(7) / 7).max(1);
    let advance_cols = if bold { 7u32 } else { 6u32 };
    let w = (chars.len() as u32) * advance_cols * cell_scale;
    let h = 7 * cell_scale;
    if w == 0 || h == 0 {
        return None;
    }
    let mut rgba8 = vec![0u8; (w as usize) * (h as usize) * 4];
    let stroke_w = if bold {
        (cell_scale + 1).max(2)
    } else {
        cell_scale
    };

    for (ci, &ch) in chars.iter().enumerate() {
        let rows = glyph_5x7(ch);
        let x_base = (ci as u32) * advance_cols * cell_scale;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if ((bits >> (4 - rx)) & 1) == 0 {
                    continue;
                }
                let px0 = x_base + rx * cell_scale;
                let py0 = (ry as u32) * cell_scale;
                for dy in 0..cell_scale {
                    for dx in 0..stroke_w {
                        let px = (px0 + dx).min(w - 1);
                        let py = (py0 + dy).min(h - 1);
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

    // Light 3x3 alpha anti-aliasing pass when upscaled
    if cell_scale >= 2 {
        let copy = rgba8.clone();
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut asum = 0u32;
                let mut wsum = 0u32;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let wt = if dx == 0 && dy == 0 { 4 } else { 1 };
                        asum += (copy[(ny * (w as usize) + nx) * 4 + 3] as u32) * wt;
                        wsum += wt;
                    }
                }
                let a = (asum / wsum) as u8;
                let off = (y * (w as usize) + x) * 4;
                if a > 0 && rgba8[off + 3] == 0 {
                    rgba8[off] = colour_rgba[0];
                    rgba8[off + 1] = colour_rgba[1];
                    rgba8[off + 2] = colour_rgba[2];
                }
                rgba8[off + 3] = a;
            }
        }
    }

    Some(WatermarkBitmap {
        width: w,
        height: h,
        rgba8,
    })
}

fn resize_bitmap_bilinear(src: &WatermarkBitmap, dst_w: u32, dst_h: u32) -> WatermarkBitmap {
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    if src.width == dw && src.height == dh {
        return src.clone();
    }
    let sw = src.width as f32;
    let sh = src.height as f32;
    let mut out = vec![0u8; (dw as usize) * (dh as usize) * 4];
    for y in 0..dh {
        let sy_clamped = ((y as f32 + 0.5) / (dh as f32) * sh - 0.5)
            .clamp(0.0, (src.height.saturating_sub(1)) as f32);
        let y0 = sy_clamped.floor() as usize;
        let y1 = (y0 + 1).min(src.height as usize - 1);
        let fy = sy_clamped - (y0 as f32);
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) / (dw as f32) * sw - 0.5).clamp(0.0, (src.width - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src.width as usize - 1);
            let fx = sx - (x0 as f32);

            let sw_u = src.width as usize;
            let p00 = &src.rgba8[(y0 * sw_u + x0) * 4..(y0 * sw_u + x0) * 4 + 4];
            let p10 = &src.rgba8[(y0 * sw_u + x1) * 4..(y0 * sw_u + x1) * 4 + 4];
            let p01 = &src.rgba8[(y1 * sw_u + x0) * 4..(y1 * sw_u + x0) * 4 + 4];
            let p11 = &src.rgba8[(y1 * sw_u + x1) * 4..(y1 * sw_u + x1) * 4 + 4];

            let dst_off = ((y * dw + x) as usize) * 4;
            for c in 0..4 {
                let top = (p00[c] as f32) + ((p10[c] as f32) - (p00[c] as f32)) * fx;
                let bot = (p01[c] as f32) + ((p11[c] as f32) - (p01[c] as f32)) * fx;
                out[dst_off + c] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    WatermarkBitmap {
        width: dw,
        height: dh,
        rgba8: out,
    }
}

/// Dual-stage `WatermarkRenderer` implementing `WatermarkBase` (pre-film linear ProPhoto)
/// and `WatermarkComposite` (post-grade Display P3 + `(1 - alpha)` HDR hold plane).
#[derive(Debug, Default)]
pub struct WatermarkRenderer {
    assets: Mutex<HashMap<String, WatermarkBitmap>>,
}

impl WatermarkRenderer {
    /// Pre-film paper print watermark white EV (`+3.0 EV` above `0.184` middle grey, `WatermarkBase.swift:89`).
    pub const PRINT_WHITE_EV: f32 = 3.0;
    /// Pre-film Digital Intermediate watermark white EV (`+4.5 EV`, `WatermarkBase.swift`).
    pub const DI_WHITE_EV: f32 = 4.5;
    /// Exact scene middle grey `0.184` (`WatermarkBase.swift:89`: `0.184 * 2^(whiteEV - exposureEV)`).
    pub const LINEAR_MIDDLE_GREY: f32 = 0.184;

    pub fn new() -> Self {
        Self {
            assets: Mutex::new(HashMap::new()),
        }
    }

    /// Registers a decoded RGBA8 picture watermark asset by `asset_id`.
    pub fn register_picture_rgba8(
        &self,
        asset_id: impl Into<String>,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> Result<(), SpkError> {
        if width == 0 || height == 0 || rgba8.len() < (width as usize) * (height as usize) * 4 {
            return Err(SpkError::InvalidParam("invalid watermark RGBA8 dimensions".into()));
        }
        self.assets.lock().insert(
            asset_id.into(),
            WatermarkBitmap {
                width,
                height,
                rgba8,
            },
        );
        Ok(())
    }

    /// Registers an encoded PNG/JPEG/TIFF byte slice as a picture watermark asset.
    pub fn register_picture_encoded(
        &self,
        asset_id: impl Into<String>,
        encoded_bytes: &[u8],
    ) -> Result<(), SpkError> {
        let dyn_img = image::load_from_memory(encoded_bytes)
            .map_err(|e| SpkError::Io(format!("watermark decode failed: {e}")))?;
        let rgba = dyn_img.to_rgba8();
        self.register_picture_rgba8(asset_id, rgba.width(), rgba.height(), rgba.into_raw())
    }

    fn resolve_mark_bitmap(
        &self,
        placement: &WatermarkPlacement,
        canvas_w: u32,
        canvas_h: u32,
    ) -> Option<WatermarkBitmap> {
        let scale = if placement.scale <= 0.0 {
            0.12
        } else if placement.scale > 2.0 {
            // Handle 1..100 UI percentage scale smoothly alongside 0..1 fraction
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
                let target_h = (short_edge * scale * 0.35).round().max(7.0) as u32;
                rasterize_text_watermark(content, *bold, *colour_rgba, target_h)
            }
            WatermarkFill::Picture { asset_id } => {
                let raw = if let Some(b) = self.assets.lock().get(asset_id).cloned() {
                    b
                } else if Path::new(asset_id).exists() {
                    let img = image::open(asset_id).ok()?.to_rgba8();
                    WatermarkBitmap {
                        width: img.width(),
                        height: img.height(),
                        rgba8: img.into_raw(),
                    }
                } else {
                    return None;
                };
                let target_long = (canvas_w.max(canvas_h) as f32 * scale).round().max(1.0);
                let src_long = raw.width.max(raw.height).max(1) as f32;
                let ratio = target_long / src_long;
                let dw = ((raw.width as f32 * ratio).round() as u32).max(1);
                let dh = ((raw.height as f32 * ratio).round() as u32).max(1);
                Some(resize_bitmap_bilinear(&raw, dw, dh))
            }
        }
    }

    /// Pre-film `WatermarkBase`: composites enabled `WatermarkStage::Base` marks onto linear
    /// ProPhoto `Rgba16Float` using `peak = 0.18 * 2^(white_ev - film_exposure_ev)` (`WatermarkBase.swift`).
    pub fn render_base_marks(
        &self,
        gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        placements: &[WatermarkPlacement],
        film_exposure_ev: f32,
        digital_intermediate: bool,
    ) -> Result<GpuImageHandle, SpkError> {
        let active: Vec<&WatermarkPlacement> = placements
            .iter()
            .filter(|p| p.enabled && p.stage == WatermarkStage::Base && p.opacity > 0.0)
            .collect();
        if active.is_empty() {
            return Ok(raw_linear.clone());
        }

        let w = raw_linear.width;
        let h = raw_linear.height;
        let mut pixels = read_gpu_image_rgba_f32(gpu, raw_linear)?;

        let white_ev = if digital_intermediate {
            Self::DI_WHITE_EV
        } else {
            Self::PRINT_WHITE_EV
        };
        let peak_linear = Self::LINEAR_MIDDLE_GREY * 2.0f32.powf(white_ev - film_exposure_ev);
        let mut stamped_any = false;

        for mark in active {
            let Some(bmp) = self.resolve_mark_bitmap(mark, w, h) else {
                continue;
            };
            let (ox, oy) = resolve_anchor_origin(
                mark.anchor,
                mark.offset_x,
                mark.offset_y,
                w,
                h,
                bmp.width,
                bmp.height,
            );
            let op = mark.opacity.clamp(0.0, 1.0);
            for my in 0..bmp.height as i32 {
                let py = oy + my;
                if py < 0 || py >= h as i32 {
                    continue;
                }
                for mx in 0..bmp.width as i32 {
                    let px = ox + mx;
                    if px < 0 || px >= w as i32 {
                        continue;
                    }
                    let m_off = ((my as usize) * (bmp.width as usize) + (mx as usize)) * 4;
                    let a = (bmp.rgba8[m_off + 3] as f32 / 255.0) * op;
                    if a <= 0.0 {
                        continue;
                    }
                    let srgb_lin = [
                        srgb_u8_to_linear(bmp.rgba8[m_off]),
                        srgb_u8_to_linear(bmp.rgba8[m_off + 1]),
                        srgb_u8_to_linear(bmp.rgba8[m_off + 2]),
                    ];
                    let pro_lin = mul3(&SRGB_D65_TO_PROPHOTO_D50, srgb_lin);
                    let dst = &mut pixels[(py as usize) * (w as usize) + (px as usize)];
                    dst[0] = dst[0] * (1.0 - a) + pro_lin[0] * peak_linear * a;
                    dst[1] = dst[1] * (1.0 - a) + pro_lin[1] * peak_linear * a;
                    dst[2] = dst[2] * (1.0 - a) + pro_lin[2] * peak_linear * a;
                    stamped_any = true;
                }
            }
        }

        if !stamped_any {
            return Ok(raw_linear.clone());
        }
        Ok(upload_rgba16f_gpu_image(
            gpu,
            w,
            h,
            &pixels,
            format!("{}-wmbase", raw_linear.stamp),
        ))
    }

    /// Post-grade `WatermarkComposite`: composites enabled `WatermarkStage::Full` marks in
    /// Display P3 (encoded) and produces the exact `(1 - alpha)` HDR hold plane (`WatermarkComposite.swift`).
    pub fn composite_full_marks(
        &self,
        gpu: &GpuContext,
        graded_p3: &GpuImageHandle,
        placements: &[WatermarkPlacement],
    ) -> Result<WatermarkCompositeOutput, SpkError> {
        let w = graded_p3.width;
        let h = graded_p3.height;
        let n = (w as usize) * (h as usize);
        let active: Vec<&WatermarkPlacement> = placements
            .iter()
            .filter(|p| p.enabled && p.stage == WatermarkStage::Full && p.opacity > 0.0)
            .collect();

        if active.is_empty() {
            return Ok(WatermarkCompositeOutput {
                image: graded_p3.clone(),
                hold_one_minus_alpha: vec![1.0f32; n],
                has_marks: false,
            });
        }

        let mut pixels = read_gpu_image_rgba_f32(gpu, graded_p3)?;
        let mut hold = vec![1.0f32; n];
        let mut has_marks = false;

        for mark in active {
            let Some(bmp) = self.resolve_mark_bitmap(mark, w, h) else {
                continue;
            };
            let (ox, oy) = resolve_anchor_origin(
                mark.anchor,
                mark.offset_x,
                mark.offset_y,
                w,
                h,
                bmp.width,
                bmp.height,
            );
            let op = mark.opacity.clamp(0.0, 1.0);

            for my in 0..bmp.height as i32 {
                let py = oy + my;
                if py < 0 || py >= h as i32 {
                    continue;
                }
                for mx in 0..bmp.width as i32 {
                    let px = ox + mx;
                    if px < 0 || px >= w as i32 {
                        continue;
                    }
                    let m_off = ((my as usize) * (bmp.width as usize) + (mx as usize)) * 4;
                    let a = (bmp.rgba8[m_off + 3] as f32 / 255.0) * op;
                    if a <= 0.0 {
                        continue;
                    }
                    let srgb_lin = [
                        srgb_u8_to_linear(bmp.rgba8[m_off]),
                        srgb_u8_to_linear(bmp.rgba8[m_off + 1]),
                        srgb_u8_to_linear(bmp.rgba8[m_off + 2]),
                    ];
                    let p3_lin = mul3(&SRGB_D65_TO_DISPLAY_P3, srgb_lin);
                    let p3_enc = [
                        linear_to_srgb(p3_lin[0]),
                        linear_to_srgb(p3_lin[1]),
                        linear_to_srgb(p3_lin[2]),
                    ];
                    let idx = (py as usize) * (w as usize) + (px as usize);
                    let dst = &mut pixels[idx];
                    dst[0] = dst[0] * (1.0 - a) + p3_enc[0] * a;
                    dst[1] = dst[1] * (1.0 - a) + p3_enc[1] * a;
                    dst[2] = dst[2] * (1.0 - a) + p3_enc[2] * a;
                    // Accumulate `(1 - alpha)` attenuation factor across stacked Full marks
                    hold[idx] *= 1.0 - a;
                    has_marks = true;
                }
            }
        }

        if !has_marks {
            return Ok(WatermarkCompositeOutput {
                image: graded_p3.clone(),
                hold_one_minus_alpha: hold,
                has_marks: false,
            });
        }

        let image = upload_rgba16f_gpu_image(
            gpu,
            w,
            h,
            &pixels,
            format!("{}-wmfull", graded_p3.stamp),
        );
        Ok(WatermarkCompositeOutput {
            image,
            hold_one_minus_alpha: hold,
            has_marks: true,
        })
    }
}
