//! Zero-DLL pure-Rust subject and person-instance detector (`SpkMaskDetector`) over
//! `SourceRendition` (`<= 4096 px` sRGB8), replacing Apple Vision (`SubjectFinder.swift`)
//! with deterministic multi-scale CIE `L*a*b*` / opponent center-surround saliency,
//! border-background K-means modeling, skin/torso connected-component instance segmentation,
//! `personOverlap = 0.25` phantom filtering, and edge-guided joint-bilateral upsampling.

use std::collections::VecDeque;

use parking_lot::Mutex;
use uuid::Uuid;

use spk_contracts::traits::{
    FoundMaskBitmap, MaskDetector, MaskDetectorError, SourceRendition,
};

/// Production pure-Rust [`MaskDetector`] implementation with zero external `.dll` dependencies.
#[derive(Debug)]
pub struct SpkMaskDetector {
    available: bool,
    active_frame_id: Mutex<Option<Uuid>>,
}

impl Default for SpkMaskDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl SpkMaskDetector {
    pub const DETECTOR_REVISION: &'static str = "spk-saliency-v1";
    pub const MAX_SOURCE_EDGE: u32 = 4096;
    pub const ANALYSIS_MAX_EDGE: u32 = 256;
    /// Minimum overlap ratio with `find_all_people` required to retain a person instance
    /// (`SubjectFinder.swift`: `personOverlap = 0.25`).
    pub const PERSON_OVERLAP_MIN: f32 = 0.25;
    pub const MAX_PERSON_INSTANCES: usize = 8;

    pub fn new() -> Self {
        Self {
            available: true,
            active_frame_id: Mutex::new(None),
        }
    }

    pub fn unavailable() -> Self {
        Self {
            available: false,
            active_frame_id: Mutex::new(None),
        }
    }

    /// Pins the currently focused `frame_id`; superseded `SourceRendition`s return
    /// [`MaskDetectorError::Dropped`] (`SubjectFinder.swift` frame focus cancellation).
    pub fn set_active_frame(&self, frame_id: Option<Uuid>) {
        *self.active_frame_id.lock() = frame_id;
    }

    fn validate_source(&self, source: &SourceRendition) -> Result<(), MaskDetectorError> {
        if !self.available {
            return Err(MaskDetectorError::Unavailable);
        }
        if let Some(active) = *self.active_frame_id.lock() {
            if active != source.frame_id {
                return Err(MaskDetectorError::Dropped);
            }
        }
        if source.width == 0 || source.height == 0 {
            return Err(MaskDetectorError::Failed(
                "source dimensions must be non-zero".into(),
            ));
        }
        if source.width > Self::MAX_SOURCE_EDGE || source.height > Self::MAX_SOURCE_EDGE {
            return Err(MaskDetectorError::Failed(format!(
                "source {}x{} exceeds canonical 4096 px limit",
                source.width, source.height
            )));
        }
        let expected = (source.width as usize)
            .saturating_mul(source.height as usize)
            .saturating_mul(4);
        if source.srgb8_rgba.len() < expected {
            return Err(MaskDetectorError::Failed(format!(
                "srgb8_rgba buffer too short ({} < {})",
                source.srgb8_rgba.len(),
                expected
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct LabPixel {
    l: f32,
    a: f32,
    b: f32,
    r_srgb: f32,
    g_srgb: f32,
    b_srgb: f32,
}

struct AnalysisGrid {
    w: usize,
    h: usize,
    pixels: Vec<LabPixel>,
    bg_dist: Vec<f32>,
    saliency: Vec<f32>,
}

#[inline]
fn srgb_u8_to_lin(u: u8) -> f32 {
    let v = (u as f32) * (1.0 / 255.0);
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn rgb_to_lab(r8: u8, g8: u8, b8: u8) -> LabPixel {
    let r = srgb_u8_to_lin(r8);
    let g = srgb_u8_to_lin(g8);
    let b = srgb_u8_to_lin(b8);
    // Linear sRGB (D65) -> XYZ normalized by D65 white (0.95047, 1.0, 1.08883)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let f = |t: f32| -> f32 {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    LabPixel {
        l: (116.0 * fy - 16.0).max(0.0),
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
        r_srgb: (r8 as f32) * (1.0 / 255.0),
        g_srgb: (g8 as f32) * (1.0 / 255.0),
        b_srgb: (b8 as f32) * (1.0 / 255.0),
    }
}

fn build_analysis_grid(source: &SourceRendition) -> AnalysisGrid {
    let sw = source.width as usize;
    let sh = source.height as usize;
    let long = sw.max(sh);
    let max_a = SpkMaskDetector::ANALYSIS_MAX_EDGE as usize;
    let (aw, ah) = if long <= max_a {
        (sw, sh)
    } else if sw >= sh {
        (max_a, ((sh * max_a + sw / 2) / sw).max(1))
    } else {
        (((sw * max_a + sh / 2) / sh).max(1), max_a)
    };

    let mut pixels = vec![LabPixel::default(); aw * ah];
    for ay in 0..ah {
        let y0 = (ay * sh) / ah;
        let y1 = (((ay + 1) * sh) / ah).max(y0 + 1).min(sh);
        for ax in 0..aw {
            let x0 = (ax * sw) / aw;
            let x1 = (((ax + 1) * sw) / aw).max(x0 + 1).min(sw);
            let mut sr = 0u32;
            let mut sg = 0u32;
            let mut sb = 0u32;
            let mut cnt = 0u32;
            for y in y0..y1 {
                let row = y * sw * 4;
                for x in x0..x1 {
                    let off = row + x * 4;
                    sr += source.srgb8_rgba[off] as u32;
                    sg += source.srgb8_rgba[off + 1] as u32;
                    sb += source.srgb8_rgba[off + 2] as u32;
                    cnt += 1;
                }
            }
            let r8 = ((sr + cnt / 2) / cnt.max(1)) as u8;
            let g8 = ((sg + cnt / 2) / cnt.max(1)) as u8;
            let b8 = ((sb + cnt / 2) / cnt.max(1)) as u8;
            pixels[ay * aw + ax] = rgb_to_lab(r8, g8, b8);
        }
    }

    // 1. Border-strip background K-means model (K = 4 clusters)
    let border = (aw.min(ah) / 12).max(1);
    let mut border_pts = Vec::new();
    for y in 0..ah {
        for x in 0..aw {
            if x < border || x + border >= aw || y < border || y + border >= ah {
                let p = pixels[y * aw + x];
                border_pts.push([p.l, p.a, p.b]);
            }
        }
    }
    if border_pts.is_empty() {
        let p = pixels[0];
        border_pts.push([p.l, p.a, p.b]);
    }

    let k = 4usize.min(border_pts.len());
    let mut centers = Vec::with_capacity(k);
    for i in 0..k {
        let idx = (i * (border_pts.len() - 1)) / k.saturating_sub(1).max(1);
        centers.push(border_pts[idx]);
    }
    for _iter in 0..6 {
        let mut sums = vec![[0.0f32; 3]; k];
        let mut counts = vec![0u32; k];
        for pt in &border_pts {
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let dl = pt[0] - c[0];
                let da = pt[1] - c[1];
                let db = pt[2] - c[2];
                let d = dl * dl + da * da + db * db;
                if d < best_d {
                    best_d = d;
                    best = ci;
                }
            }
            sums[best][0] += pt[0];
            sums[best][1] += pt[1];
            sums[best][2] += pt[2];
            counts[best] += 1;
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                let inv = 1.0 / (counts[ci] as f32);
                centers[ci] = [sums[ci][0] * inv, sums[ci][1] * inv, sums[ci][2] * inv];
            }
        }
    }

    let mut bg_dist = vec![0.0f32; aw * ah];
    let mut max_bg = 0.0f32;
    for (i, p) in pixels.iter().enumerate() {
        let mut best_d = f32::INFINITY;
        for c in &centers {
            let dl = p.l - c[0];
            let da = (p.a - c[1]) * 1.35;
            let db = (p.b - c[2]) * 1.35;
            let d = (dl * dl + da * da + db * db).sqrt();
            if d < best_d {
                best_d = d;
            }
        }
        bg_dist[i] = best_d;
        if best_d > max_bg {
            max_bg = best_d;
        }
    }

    // 2. Multi-scale integral-image center-surround DoG contrast in CIE Lab
    let stride = aw + 1;
    let mut ii_l = vec![0.0f64; (aw + 1) * (ah + 1)];
    let mut ii_a = vec![0.0f64; (aw + 1) * (ah + 1)];
    let mut ii_b = vec![0.0f64; (aw + 1) * (ah + 1)];
    for y in 0..ah {
        let mut rl = 0.0f64;
        let mut ra = 0.0f64;
        let mut rb = 0.0f64;
        for x in 0..aw {
            let p = pixels[y * aw + x];
            rl += p.l as f64;
            ra += p.a as f64;
            rb += p.b as f64;
            let idx = (y + 1) * stride + (x + 1);
            let above = y * stride + (x + 1);
            ii_l[idx] = ii_l[above] + rl;
            ii_a[idx] = ii_a[above] + ra;
            ii_b[idx] = ii_b[above] + rb;
        }
    }

    let box_mean = |x: usize, y: usize, r: usize| -> [f32; 3] {
        let x0 = x.saturating_sub(r);
        let y0 = y.saturating_sub(r);
        let x1 = (x + r + 1).min(aw);
        let y1 = (y + r + 1).min(ah);
        let area = ((x1 - x0) * (y1 - y0)).max(1) as f64;
        let eval = |ii: &[f64]| -> f32 {
            let s = ii[y1 * stride + x1] + ii[y0 * stride + x0]
                - ii[y0 * stride + x1]
                - ii[y1 * stride + x0];
            (s / area) as f32
        };
        [eval(&ii_l), eval(&ii_a), eval(&ii_b)]
    };

    let min_dim = aw.min(ah).max(1);
    let r1 = (min_dim / 16).max(1);
    let r2 = (min_dim / 8).max(2);
    let r3 = (min_dim / 4).max(4);
    let mut cs_contrast = vec![0.0f32; aw * ah];
    let mut max_cs = 0.0f32;
    for y in 0..ah {
        for x in 0..aw {
            let inner = box_mean(x, y, (r1 / 2).max(0));
            let mut acc = 0.0f32;
            for &r_out in &[r1, r2, r3] {
                let outer = box_mean(x, y, r_out);
                let dl = inner[0] - outer[0];
                let da = (inner[1] - outer[1]) * 1.25;
                let db = (inner[2] - outer[2]) * 1.25;
                acc += (dl * dl + da * da + db * db).sqrt();
            }
            let c = acc / 3.0;
            cs_contrast[y * aw + x] = c;
            if c > max_cs {
                max_cs = c;
            }
        }
    }

    let mut saliency = vec![0.0f32; aw * ah];
    // Uniform frame guard: no salient foreground exists on an identical flat surface.
    if max_bg > 1.5 || max_cs > 1.0 {
        let inv_bg = if max_bg > 1e-5 { 1.0 / max_bg } else { 0.0 };
        let inv_cs = if max_cs > 1e-5 { 1.0 / max_cs } else { 0.0 };
        for y in 0..ah {
            let ny = ((y as f32 + 0.5) / (ah as f32) - 0.5) * 2.0;
            for x in 0..aw {
                let nx = ((x as f32 + 0.5) / (aw as f32) - 0.5) * 2.0;
                let r2_pos = (nx * nx + ny * ny) * 0.5;
                let spatial_prior = (1.0 - 0.28 * r2_pos).clamp(0.45, 1.0);
                let idx = y * aw + x;
                let raw = 0.62 * (bg_dist[idx] * inv_bg) + 0.38 * (cs_contrast[idx] * inv_cs);
                saliency[idx] = (raw * spatial_prior).clamp(0.0, 1.0);
            }
        }
    }

    AnalysisGrid {
        w: aw,
        h: ah,
        pixels,
        bg_dist,
        saliency,
    }
}

fn otsu_threshold_01(values: &[f32]) -> f32 {
    let mut hist = [0u32; 256];
    let mut total = 0u32;
    for &v in values {
        let b = (v.clamp(0.0, 1.0) * 255.0).round() as usize;
        hist[b.min(255)] += 1;
        total += 1;
    }
    if total == 0 {
        return 0.5;
    }
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * (c as f64);
    }
    let mut sum_bg = 0.0f64;
    let mut w_bg = 0u32;
    let mut max_var = -1.0f64;
    let mut best_t = 128usize;
    for (t, &c) in hist.iter().enumerate() {
        w_bg += c;
        if w_bg == 0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0 {
            break;
        }
        sum_bg += (t as f64) * (c as f64);
        let m_bg = sum_bg / (w_bg as f64);
        let m_fg = (sum_all - sum_bg) / (w_fg as f64);
        let diff = m_bg - m_fg;
        let between = (w_bg as f64) * (w_fg as f64) * diff * diff;
        if between > max_var {
            max_var = between;
            best_t = t;
        }
    }
    ((best_t as f32) / 255.0).clamp(0.22, 0.78)
}

fn fill_interior_holes(mask: &mut [bool], w: usize, h: usize) {
    let mut outside = vec![false; w * h];
    let mut q = VecDeque::new();
    for x in 0..w {
        for &y in &[0usize, h.saturating_sub(1)] {
            let idx = y * w + x;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..h {
        for &x in &[0usize, w.saturating_sub(1)] {
            let idx = y * w + x;
            if !mask[idx] && !outside[idx] {
                outside[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = q.pop_front() {
        let neighbors = [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ];
        for (nx, ny) in neighbors {
            if nx < w && ny < h {
                let nidx = ny * w + nx;
                if !mask[nidx] && !outside[nidx] {
                    outside[nidx] = true;
                    q.push_back((nx, ny));
                }
            }
        }
    }
    for i in 0..mask.len() {
        if !outside[i] {
            mask[i] = true;
        }
    }
}

/// Edge-guided joint-bilateral upsampling from `(aw, ah)` soft mask to `(sw, sh)` `u8` alpha.
fn joint_bilateral_upsample(
    grid: &AnalysisGrid,
    soft_mask: &[f32],
    source: &SourceRendition,
) -> Vec<u8> {
    let sw = source.width as usize;
    let sh = source.height as usize;
    let aw = grid.w;
    let ah = grid.h;
    if sw == aw && sh == ah {
        return soft_mask
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
    }

    let mut out = vec![0u8; sw * sh];
    let inv_sigma2 = 1.0 / (2.0 * 0.08 * 0.08);
    let aw_f = aw as f32;
    let ah_f = ah as f32;
    let sw_f = sw as f32;
    let sh_f = sh as f32;

    for y in 0..sh {
        let gy = ((y as f32 + 0.5) / sh_f * ah_f - 0.5).clamp(0.0, (ah - 1) as f32);
        let y0 = gy.floor() as usize;
        let y1 = (y0 + 1).min(ah - 1);
        let fy = gy - (y0 as f32);
        let row_src = y * sw * 4;
        let row_out = y * sw;

        for x in 0..sw {
            let gx = ((x as f32 + 0.5) / sw_f * aw_f - 0.5).clamp(0.0, (aw - 1) as f32);
            let x0 = gx.floor() as usize;
            let x1 = (x0 + 1).min(aw - 1);
            let fx = gx - (x0 as f32);

            let m00 = soft_mask[y0 * aw + x0];
            let m10 = soft_mask[y0 * aw + x1];
            let m01 = soft_mask[y1 * aw + x0];
            let m11 = soft_mask[y1 * aw + x1];
            // Fast uniform region skip
            if (m00 - m10).abs() < 1e-4 && (m00 - m01).abs() < 1e-4 && (m00 - m11).abs() < 1e-4 {
                out[row_out + x] = (m00.clamp(0.0, 1.0) * 255.0).round() as u8;
                continue;
            }

            let off = row_src + x * 4;
            let sr = (source.srgb8_rgba[off] as f32) * (1.0 / 255.0);
            let sg = (source.srgb8_rgba[off + 1] as f32) * (1.0 / 255.0);
            let sb = (source.srgb8_rgba[off + 2] as f32) * (1.0 / 255.0);

            let taps = [
                (y0 * aw + x0, (1.0 - fx) * (1.0 - fy), m00),
                (y0 * aw + x1, fx * (1.0 - fy), m10),
                (y1 * aw + x0, (1.0 - fx) * fy, m01),
                (y1 * aw + x1, fx * fy, m11),
            ];
            let mut w_sum = 0.0f32;
            let mut m_sum = 0.0f32;
            for &(idx, w_sp, mv) in &taps {
                let gp = grid.pixels[idx];
                let dr = sr - gp.r_srgb;
                let dg = sg - gp.g_srgb;
                let db = sb - gp.b_srgb;
                let w_col = (-(dr * dr + dg * dg + db * db) * inv_sigma2).exp();
                let w = w_sp * (w_col + 1e-3);
                w_sum += w;
                m_sum += w * mv;
            }
            let v = (m_sum / w_sum.max(1e-8)).clamp(0.0, 1.0);
            out[row_out + x] = (v * 255.0).round() as u8;
        }
    }
    out
}

fn soften_binary_mask(binary: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut soft = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0f32;
            let mut wsum = 0.0f32;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    let wt = if dx == 0 && dy == 0 {
                        4.0
                    } else if dx == 0 || dy == 0 {
                        2.0
                    } else {
                        1.0
                    };
                    if binary[ny * w + nx] {
                        sum += wt;
                    }
                    wsum += wt;
                }
            }
            soft[y * w + x] = sum / wsum;
        }
    }
    soft
}

#[inline]
fn skin_likelihood(p: &LabPixel) -> f32 {
    // 1. ITU-R BT.601 YCbCr skin locus around (Cb = 105, Cr = 152)
    let r = p.r_srgb * 255.0;
    let g = p.g_srgb * 255.0;
    let b = p.b_srgb * 255.0;
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    if !(18.0..=248.0).contains(&y) {
        return 0.0;
    }
    let cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b;
    let d_cb = (cb - 106.0) / 18.0;
    let d_cr = (cr - 150.0) / 16.0;
    let ycbcr_score = (-0.5 * (d_cb * d_cb + d_cr * d_cr)).exp();

    // 2. CIE Lab warm human skin chroma gate (covers fair to deep skin tones)
    if p.a < 2.5 || p.b < 3.5 || p.l < 14.0 || p.l > 95.0 {
        return 0.0;
    }
    let chroma = (p.a * p.a + p.b * p.b).sqrt();
    if !(5.0..=58.0).contains(&chroma) {
        return 0.0;
    }
    let hue_ratio = p.b / p.a.max(1e-3);
    if !(0.45..=2.6).contains(&hue_ratio) {
        return 0.0;
    }
    ycbcr_score.clamp(0.0, 1.0)
}

impl MaskDetector for SpkMaskDetector {
    fn find_subject(&self, source: &SourceRendition) -> Result<FoundMaskBitmap, MaskDetectorError> {
        self.validate_source(source)?;
        let grid = build_analysis_grid(source);
        let aw = grid.w;
        let ah = grid.h;
        let max_s = grid.saliency.iter().copied().fold(0.0f32, f32::max);
        if max_s < 1e-3 {
            return Ok(FoundMaskBitmap {
                width: source.width,
                height: source.height,
                alpha_u8: vec![0u8; (source.width as usize) * (source.height as usize)],
                detector_revision: Self::DETECTOR_REVISION.to_owned(),
                instance_index: None,
            });
        }

        let thresh = otsu_threshold_01(&grid.saliency);
        let raw_fg: Vec<bool> = grid.saliency.iter().map(|&s| s >= thresh).collect();

        // Score 8-connected components by integrated saliency and border detachment.
        let mut visited = vec![false; aw * ah];
        let mut comps: Vec<(f32, Vec<usize>)> = Vec::new();
        let mut q = VecDeque::new();
        for y in 0..ah {
            for x in 0..aw {
                let root = y * aw + x;
                if !raw_fg[root] || visited[root] {
                    continue;
                }
                visited[root] = true;
                q.push_back((x, y));
                let mut members = Vec::new();
                let mut sal_sum = 0.0f32;
                let mut border_cnt = 0usize;
                while let Some((cx, cy)) = q.pop_front() {
                    let idx = cy * aw + cx;
                    members.push(idx);
                    sal_sum += grid.saliency[idx];
                    if cx == 0 || cy == 0 || cx + 1 == aw || cy + 1 == ah {
                        border_cnt += 1;
                    }
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as i32 + dx;
                            let ny = cy as i32 + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < aw && (ny as usize) < ah {
                                let nidx = (ny as usize) * aw + (nx as usize);
                                if raw_fg[nidx] && !visited[nidx] {
                                    visited[nidx] = true;
                                    q.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }
                let border_frac = (border_cnt as f32) / (members.len().max(1) as f32);
                let score = sal_sum * (1.0 - 0.70 * border_frac.clamp(0.0, 1.0));
                comps.push((score, members));
            }
        }

        let best_score = comps.iter().map(|c| c.0).fold(0.0f32, f32::max);
        let mut subject_bin = vec![false; aw * ah];
        if best_score > 0.0 {
            for (score, members) in &comps {
                if *score >= best_score * 0.25 {
                    for &idx in members {
                        subject_bin[idx] = true;
                    }
                }
            }
            fill_interior_holes(&mut subject_bin, aw, ah);
        }

        let soft = soften_binary_mask(&subject_bin, aw, ah);
        let alpha_u8 = joint_bilateral_upsample(&grid, &soft, source);
        Ok(FoundMaskBitmap {
            width: source.width,
            height: source.height,
            alpha_u8,
            detector_revision: Self::DETECTOR_REVISION.to_owned(),
            instance_index: None,
        })
    }

    fn find_all_people(
        &self,
        source: &SourceRendition,
    ) -> Result<FoundMaskBitmap, MaskDetectorError> {
        let instances = self.find_person_instances(source)?;
        let n = (source.width as usize) * (source.height as usize);
        let mut union_alpha = vec![0u8; n];
        for inst in &instances {
            for (dst, &src) in union_alpha.iter_mut().zip(inst.alpha_u8.iter()) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
        Ok(FoundMaskBitmap {
            width: source.width,
            height: source.height,
            alpha_u8: union_alpha,
            detector_revision: Self::DETECTOR_REVISION.to_owned(),
            instance_index: None,
        })
    }

    fn find_person_instances(
        &self,
        source: &SourceRendition,
    ) -> Result<Vec<FoundMaskBitmap>, MaskDetectorError> {
        self.validate_source(source)?;
        let grid = build_analysis_grid(source);
        let aw = grid.w;
        let ah = grid.h;
        let total = aw * ah;

        let max_bg = grid.bg_dist.iter().copied().fold(0.0f32, f32::max);
        if max_bg < 2.0 {
            return Ok(Vec::new());
        }
        let bg_thresh = (otsu_threshold_01(
            &grid
                .bg_dist
                .iter()
                .map(|&d| (d / max_bg.max(1e-5)).clamp(0.0, 1.0))
                .collect::<Vec<_>>(),
        ) * max_bg)
            .max(4.0);

        let skin_prob: Vec<f32> = grid
            .pixels
            .iter()
            .zip(grid.bg_dist.iter())
            .map(|(p, &bg)| {
                if bg >= bg_thresh * 0.65 {
                    skin_likelihood(p)
                } else {
                    0.0
                }
            })
            .collect();

        // Extract connected skin seeds (face/head/hand clusters)
        let min_seed_px = (total / 400).max(2);
        let mut visited = vec![false; total];
        let mut seeds: Vec<(usize, usize, usize, usize, Vec<usize>)> = Vec::new();
        let mut q = VecDeque::new();

        for y in 0..ah {
            for x in 0..aw {
                let root = y * aw + x;
                if visited[root] || skin_prob[root] < 0.38 {
                    continue;
                }
                visited[root] = true;
                q.push_back((x, y));
                let mut members = Vec::new();
                let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
                let mut border_cnt = 0usize;
                while let Some((cx, cy)) = q.pop_front() {
                    let idx = cy * aw + cx;
                    members.push(idx);
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx);
                    y1 = y1.max(cy);
                    if cx == 0 || cy == 0 || cx + 1 == aw || cy + 1 == ah {
                        border_cnt += 1;
                    }
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = cx as i32 + dx;
                            let ny = cy as i32 + dy;
                            if nx >= 0 && ny >= 0 && (nx as usize) < aw && (ny as usize) < ah {
                                let nidx = (ny as usize) * aw + (nx as usize);
                                if !visited[nidx] && skin_prob[nidx] >= 0.30 {
                                    visited[nidx] = true;
                                    q.push_back((nx as usize, ny as usize));
                                }
                            }
                        }
                    }
                }
                let border_frac = (border_cnt as f32) / (members.len() as f32);
                // Reject warm background walls that hug frame borders
                if members.len() >= min_seed_px && border_frac < 0.35 {
                    seeds.push((x0, y0, x1, y1, members));
                }
            }
        }

        // Sort seeds top-to-bottom so head seeds grow downward into torso/hands cleanly
        seeds.sort_by_key(|s| (s.1, s.0));

        let mut claimed = vec![false; total];
        let mut raw_instances: Vec<(usize, Vec<bool>)> = Vec::new();

        for (sx0, sy0, sx1, sy1, seed_members) in seeds {
            let unowned = seed_members.iter().filter(|&&i| !claimed[i]).count();
            if unowned * 2 < seed_members.len() {
                continue;
            }
            let sw_box = (sx1 - sx0 + 1).max(2);
            let sh_box = (sy1 - sy0 + 1).max(2);
            let cx = (sx0 + sx1) / 2;
            // Anthropometric hair + shoulder/torso spatial corridor around head seed
            let gx0 = cx.saturating_sub(sw_box * 5 / 2);
            let gx1 = (cx + sw_box * 5 / 2).min(aw - 1);
            let gy0 = sy0.saturating_sub(sh_box * 3 / 2);
            let gy1 = (sy1 + sh_box * 6).min(ah - 1);

            let mut inst_mask = vec![false; total];
            let mut bfs = VecDeque::new();
            for &idx in &seed_members {
                if !claimed[idx] {
                    inst_mask[idx] = true;
                    bfs.push_back((idx % aw, idx / aw));
                }
            }
            while let Some((px, py)) = bfs.pop_front() {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = px as i32 + dx;
                        let ny = py as i32 + dy;
                        if nx < gx0 as i32
                            || nx > gx1 as i32
                            || ny < gy0 as i32
                            || ny > gy1 as i32
                        {
                            continue;
                        }
                        let ux = nx as usize;
                        let uy = ny as usize;
                        let nidx = uy * aw + ux;
                        if inst_mask[nidx] || claimed[nidx] {
                            continue;
                        }
                        if grid.bg_dist[nidx] >= bg_thresh * 0.78 || skin_prob[nidx] >= 0.25 {
                            inst_mask[nidx] = true;
                            bfs.push_back((ux, uy));
                        }
                    }
                }
            }
            fill_interior_holes(&mut inst_mask, aw, ah);
            let area = inst_mask.iter().filter(|&&b| b).count();
            if area * 250 < total {
                continue;
            }
            for (i, &b) in inst_mask.iter().enumerate() {
                if b {
                    claimed[i] = true;
                }
            }
            raw_instances.push((cx, inst_mask));
            if raw_instances.len() >= Self::MAX_PERSON_INSTANCES {
                break;
            }
        }

        // Order instances consistently left-to-right and apply `personOverlap = 0.25` filter
        raw_instances.sort_by_key(|(cx, _)| *cx);
        let mut all_people_union = vec![false; total];
        for (_, m) in &raw_instances {
            for (u, &v) in all_people_union.iter_mut().zip(m.iter()) {
                *u |= v;
            }
        }

        let mut results = Vec::new();
        for (_, inst_bin) in raw_instances {
            let inst_area = inst_bin.iter().filter(|&&b| b).count();
            let overlap = inst_bin
                .iter()
                .zip(all_people_union.iter())
                .filter(|&(&a, &b)| a && b)
                .count();
            if inst_area == 0
                || (overlap as f32) / (inst_area as f32) < Self::PERSON_OVERLAP_MIN
            {
                continue;
            }
            let idx = results.len();
            let soft = soften_binary_mask(&inst_bin, aw, ah);
            let alpha_u8 = joint_bilateral_upsample(&grid, &soft, source);
            results.push(FoundMaskBitmap {
                width: source.width,
                height: source.height,
                alpha_u8,
                detector_revision: Self::DETECTOR_REVISION.to_owned(),
                instance_index: Some(idx),
            });
        }
        Ok(results)
    }
}
