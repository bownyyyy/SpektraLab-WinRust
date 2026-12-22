//! Canonical 16-bit GPU `MaskBaker`, incremental `MaskLive` brush compositor, and Display P3
//! Rubylith (`M`) / Mask-Alone (`Alt+M`) viewport overlay (`MaskBaker.swift`, `MaskLive.swift`,
//! `MaskOverlay.swift`).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use uuid::Uuid;
use wgpu::util::DeviceExt;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{
    BrushStroke, FoundMaskKind, LinearGradientMask, MaskCombineOp, MaskGeometry, MaskLayer,
    MaskStage, RadialGradientMask,
};
use spk_contracts::traits::{BakedMaskGpu, FoundMaskBitmap, SceneMaskPlane};
use spk_contracts::SpkError;

use crate::layer2::{CachedMaskPlaneGpu, MaskPlaneRegistry};

const MASK_BAKER_WGSL: &str = include_str!("shaders/mask_baker.wgsl");
const MASK_LIVE_WGSL: &str = include_str!("shaders/mask_live.wgsl");

/// RFC-052 §4.2 boolean folding family (`MaskBaker.swift:44`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BooleanFoldFamily {
    /// Product forms: `a + k - a*k`, `a * (1 - k)`, `a * k`.
    #[default]
    Products,
    /// Gate-10 max/min forms: `max(a, k)`, `max(a - k, 0)`, `min(a, k)`.
    MaxMin,
}

/// Mask viewport overlay mode (`M` = Rubylith, `Alt+M` = Mask Alone grayscale).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskOverlayMode {
    /// Display P3 Rubylith (`sRGB(255, 59, 48)` converted to Display P3 at `alpha = 0.5 * m`).
    #[default]
    Rubylith,
    /// sRGB-encoded grayscale mask coverage (`m -> sRGB(m, m, m)`).
    MaskAlone,
}

/// Display P3 Rubylith red (`sRGB #FF3B30` mapped to Display P3 + `0.5` alpha).
pub fn rubylith_display_p3_rgba() -> [f32; 4] {
    fn srgb_to_lin(v: f64) -> f64 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }
    fn lin_to_srgb(v: f64) -> f64 {
        let c = v.max(0.0);
        if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }
    let r = srgb_to_lin(1.0);
    let g = srgb_to_lin(59.0 / 255.0);
    let b = srgb_to_lin(48.0 / 255.0);
    // Exact D65 linear sRGB -> linear Display P3 3x3
    let p3_r = 0.8224621 * r + 0.1775380 * g;
    let p3_g = 0.0331941 * r + 0.9668058 * g;
    let p3_b = 0.0170827 * r + 0.0723974 * g + 0.9105199 * b;
    [
        lin_to_srgb(p3_r) as f32,
        lin_to_srgb(p3_g) as f32,
        lin_to_srgb(p3_b) as f32,
        0.5,
    ]
}

/// Metric aspect scale `(ax, ay)` where long edge = `1.0` and short edge = `short / long`
/// (`MaskBaker.swift:10-12`), ensuring brush circles and Gaussian feather remain isotropic.
#[inline]
pub fn metric_axes(width: u32, height: u32) -> (f32, f32) {
    let m = width.max(height).max(1) as f32;
    (width as f32 / m, height as f32 / m)
}

/// Canonical plane size (`MaskBaker.swift:3-6`, `maxLongEdge = 4096`).
#[inline]
pub fn canonical_plane_size(source_width: u32, source_height: u32) -> (u32, u32) {
    let sw = source_width.max(1);
    let sh = source_height.max(1);
    let long = sw.max(sh);
    if long <= MaskBaker::MAX_LONG_EDGE {
        return (sw, sh);
    }
    let scale = (MaskBaker::MAX_LONG_EDGE as f64) / (long as f64);
    if sw >= sh {
        (
            MaskBaker::MAX_LONG_EDGE,
            ((sh as f64 * scale).round() as u32).max(1),
        )
    } else {
        (
            ((sw as f64 * scale).round() as u32).max(1),
            MaskBaker::MAX_LONG_EDGE,
        )
    }
}

/// Per-dab peak opacity `alpha0 = 1 - (1 - F)^(1/20)` (`MaskBaker.swift:15`).
#[inline]
pub fn brush_dab_alpha0(flow: f32) -> f32 {
    let f = flow.clamp(0.0, 1.0);
    if f <= 0.0 {
        0.0
    } else if f >= 1.0 {
        1.0
    } else {
        1.0 - (1.0 - f as f64).powf(1.0 / 20.0) as f32
    }
}

/// Generates dab centres along a normalized `[0, 1]` polyline spaced every `0.1 * radius` in
/// metric source coordinates (`MaskBaker.swift:14-15`). Returns `(dabs_in_metric, residual_carry)`.
pub fn generate_stroke_dabs_metric(
    points: &[[f32; 2]],
    radius_metric: f32,
    ax: f32,
    ay: f32,
) -> Vec<[f32; 2]> {
    if points.is_empty() {
        return Vec::new();
    }
    let step = (0.1 * radius_metric.max(1e-4)).max(1e-4);
    let mut out = Vec::with_capacity(points.len() * 4 + 1);
    let p0 = [points[0][0] * ax, points[0][1] * ay];
    out.push(p0);
    let mut prev = p0;
    let mut dist_to_next = step;

    for pt in &points[1..] {
        let cur = [pt[0] * ax, pt[1] * ay];
        let mut seg_dx = cur[0] - prev[0];
        let mut seg_dy = cur[1] - prev[1];
        let mut seg_len = (seg_dx * seg_dx + seg_dy * seg_dy).sqrt();
        if seg_len <= 1e-8 {
            continue;
        }
        let ux = seg_dx / seg_len;
        let uy = seg_dy / seg_len;
        let mut cursor = prev;
        while seg_len >= dist_to_next {
            cursor = [cursor[0] + ux * dist_to_next, cursor[1] + uy * dist_to_next];
            out.push(cursor);
            seg_len -= dist_to_next;
            dist_to_next = step;
        }
        dist_to_next -= seg_len;
        let _ = (seg_dx, seg_dy);
        seg_dx = 0.0;
        seg_dy = 0.0;
        let _ = (seg_dx, seg_dy);
        prev = cur;
    }
    out
}

/// Bilinearly samples a quantized `uint16` canonical mask plane at normalized `[0, 1]` coordinates `(s, t)`,
/// matching `l2_mask_sample` (`layer2_grading.wgsl:313-333`) bit-for-bit.
#[inline]
pub fn sample_mask_u16_bilinear(plane_u16: &[u16], width: u32, height: u32, s: f32, t: f32) -> f32 {
    if width == 0 || height == 0 || plane_u16.len() < (width as usize) * (height as usize) {
        return 0.0;
    }
    let wf = width as f32;
    let hf = height as f32;
    let x = (s * wf - 0.5).clamp(0.0, wf - 1.0);
    let y = (t * hf - 0.5).clamp(0.0, hf - 1.0);
    let x0f = x.floor();
    let y0f = y.floor();
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = x0f as usize;
    let y0 = y0f as usize;
    let w_usize = width as usize;
    let x1 = (x0 + 1).min(w_usize - 1);
    let y1 = (y0 + 1).min((height as usize) - 1);
    let a = plane_u16[y0 * w_usize + x0] as f32;
    let b = plane_u16[y0 * w_usize + x1] as f32;
    let c = plane_u16[y1 * w_usize + x0] as f32;
    let d = plane_u16[y1 * w_usize + x1] as f32;
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    (top + (bot - top) * ty) * (1.0 / 65535.0)
}

/// Exact CPU reference implementation of `MaskBaker::bake_layer_with_family` (`mask_baker.wgsl`),
/// producing the canonical `uint16` mask plane (`0..=65535`) with metric `(ax, ay)` aspect scaling,
/// `0.1 * r` Hermite brush dabs, `s01` linear gradients, `smooth_edges` radial gradients,
/// `Found` mask bilinear upsampling, `BooleanFoldFamily`, separable Gaussian feather, and `layer.inverted`.
pub fn bake_mask_layer_u16_cpu(
    layer: &MaskLayer,
    plane_w: u32,
    plane_h: u32,
    found_set: Option<&FoundMaskSet>,
    family: BooleanFoldFamily,
) -> Vec<u16> {
    let pw = plane_w.max(1);
    let ph = plane_h.max(1);
    let n_pixels = (pw as usize) * (ph as usize);
    let enabled_parts: Vec<_> = layer.parts.iter().filter(|p| p.enabled).collect();
    if enabled_parts.is_empty() {
        return vec![if layer.inverted { 65535u16 } else { 0u16 }; n_pixels];
    }

    let (ax, ay) = metric_axes(pw, ph);
    let kx = (pw as f32) / ax.max(1e-6);
    let ky = (ph as f32) / ay.max(1e-6);
    let long_edge_px = pw.max(ph) as f32;
    let pw_usize = pw as usize;

    let s01 = |t: f32| -> f32 { t * t * (3.0 - 2.0 * t) };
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
                        part_cov[(gy as usize) * pw_usize + (gx as usize)] = v;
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
                        part_cov[(gy as usize) * pw_usize + (gx as usize)] = v;
                    }
                }
            }
            MaskGeometry::Brush(strokes) => {
                for stroke in strokes {
                    let r_metric = stroke.radius.max(1e-4);
                    let dabs = generate_stroke_dabs_metric(&stroke.points, r_metric, ax, ay);
                    if dabs.is_empty() {
                        continue;
                    }
                    let radius_px = (r_metric * long_edge_px).max(0.5);
                    let r_lim = radius_px + 0.5;
                    let hardness = (1.0 - stroke.feather.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let alpha0 = brush_dab_alpha0(stroke.flow);
                    if alpha0 <= 0.0 {
                        continue;
                    }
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
                            let row_off = (py as usize) * pw_usize;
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
                                part_cov[(gy as usize) * pw_usize + (gx as usize)] = v;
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
            let v = match (family, part.op) {
                (BooleanFoldFamily::Products, MaskCombineOp::Add) => a + k - a * k,
                (BooleanFoldFamily::Products, MaskCombineOp::Subtract) => a * (1.0 - k),
                (BooleanFoldFamily::Products, MaskCombineOp::Intersect) => a * k,
                (BooleanFoldFamily::MaxMin, MaskCombineOp::Add) => a.max(k),
                (BooleanFoldFamily::MaxMin, MaskCombineOp::Subtract) => (a - k).max(0.0),
                (BooleanFoldFamily::MaxMin, MaskCombineOp::Intersect) => a.min(k),
            };
            *acc = v.clamp(0.0, 1.0);
        }
    }

    // Separable metric Gaussian feather (`MaskBaker.swift:249`)
    let metric_sigma = if layer.feather <= 0.0 {
        0.0
    } else if layer.feather <= 1.0 {
        layer.feather
    } else {
        (layer.feather / 100.0) * 0.05
    };
    let sigma_px = metric_sigma * long_edge_px;
    if sigma_px > 1e-3 {
        let radius = (3.0 * sigma_px)
            .ceil()
            .min(long_edge_px)
            .min(256.0)
            .max(1.0) as isize;
        let k_exp = -0.5 / (sigma_px * sigma_px).max(1e-8);
        let weights: Vec<f32> = (-radius..=radius)
            .map(|o| (k_exp * ((o * o) as f32)).exp())
            .collect();
        let wsum: f32 = weights.iter().sum::<f32>().max(1e-12);
        let inv_wsum = 1.0 / wsum;

        // Horizontal pass: `accum_m -> part_cov`
        let w_isize = pw as isize;
        for y in 0..ph as usize {
            let row = &accum_m[y * pw_usize..(y + 1) * pw_usize];
            let dst = &mut part_cov[y * pw_usize..(y + 1) * pw_usize];
            for x in 0..pw_usize {
                let mut sum = 0.0f32;
                for (wi, o) in (-radius..=radius).enumerate() {
                    let sx = ((x as isize) + o).clamp(0, w_isize - 1) as usize;
                    sum += weights[wi] * row[sx];
                }
                dst[x] = sum * inv_wsum;
            }
        }
        // Vertical pass: `part_cov -> accum_m`
        let h_isize = ph as isize;
        for y in 0..ph as usize {
            for x in 0..pw_usize {
                let mut sum = 0.0f32;
                for (wi, o) in (-radius..=radius).enumerate() {
                    let sy = ((y as isize) + o).clamp(0, h_isize - 1) as usize;
                    sum += weights[wi] * part_cov[sy * pw_usize + x];
                }
                accum_m[y * pw_usize + x] = sum * inv_wsum;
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

/// Lookup set of found masks handed to [`MaskBaker`] for `MaskGeometry::Found` parts.
#[derive(Clone, Debug, Default)]
pub struct FoundMaskSet {
    pub subject: Option<FoundMaskBitmap>,
    pub all_people: Option<FoundMaskBitmap>,
    pub person_instances: Vec<FoundMaskBitmap>,
}

impl FoundMaskSet {
    pub fn resolve(&self, kind: FoundMaskKind) -> Option<&FoundMaskBitmap> {
        match kind {
            FoundMaskKind::Subject => self.subject.as_ref(),
            FoundMaskKind::AllPeople => self.all_people.as_ref(),
            FoundMaskKind::PersonInstance(idx) => self
                .person_instances
                .iter()
                .find(|m| m.instance_index == Some(idx))
                .or_else(|| self.person_instances.get(idx)),
        }
    }
}

/// Immutable baked canonical `uint16` mask plane + GPU texture/buffer handles.
#[derive(Clone, Debug)]
pub struct BakedPlane {
    pub width: u32,
    pub height: u32,
    pub stamp: String,
    pub mask_u16: Vec<u16>,
    pub packed_gpu_buffer: Arc<wgpu::Buffer>,
    pub texture_handle: GpuImageHandle,
}

impl BakedPlane {
    /// Converts this baked plane into a Layer 2 [`BakedMaskGpu`] for `render_layer2_viewport`.
    pub fn to_layer2_gpu(&self, layer: &MaskLayer) -> BakedMaskGpu {
        BakedMaskGpu {
            mask_texture: self.texture_handle.clone(),
            opacity: layer.opacity.clamp(0.0, 1.0),
            deltas: layer.finished_adjustments.clone(),
        }
    }

    /// Converts this baked plane into a Layer 1 [`SceneMaskPlane`] (`spk_set_scene_layers`).
    pub fn to_scene_mask_plane(&self, layer: &MaskLayer) -> SceneMaskPlane {
        SceneMaskPlane {
            width: self.width,
            height: self.height,
            mask_u16: self.mask_u16.clone(),
            exposure_ev: layer.scene_exposure_ev,
            temperature: layer.scene_temperature,
            tint: layer.scene_tint,
            opacity: layer.opacity.clamp(0.0, 1.0),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LinearGradUniformsGpu {
    w: u32,
    h: u32,
    invert: u32,
    _pad: u32,
    ax: f32,
    ay: f32,
    _pad0: f32,
    _pad1: f32,
    ab: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RadialGradUniformsGpu {
    w: u32,
    h: u32,
    invert: u32,
    _pad: u32,
    ax: f32,
    ay: f32,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    cos_a: f32,
    sin_a: f32,
    feather: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct BrushBatchUniformsGpu {
    plane_w: u32,
    plane_h: u32,
    bbox_x0: u32,
    bbox_y0: u32,
    bbox_w: u32,
    bbox_h: u32,
    dab_count: u32,
    erase: u32,
    kx: f32,
    ky: f32,
    radius_px: f32,
    hardness: f32,
    alpha0: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FoundMaskUniformsGpu {
    plane_w: u32,
    plane_h: u32,
    src_w: u32,
    src_h: u32,
    invert: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FoldUniformsGpu {
    count: u32,
    op: u32,
    family: u32,
    part_invert: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct FeatherUniformsGpu {
    w: u32,
    h: u32,
    vertical: u32,
    radius: u32,
    sigma: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct QuantizeUniformsGpu {
    total_pixels: u32,
    layer_invert: u32,
    _p0: u32,
    _p1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OverlayUniformsGpu {
    out_w: u32,
    out_h: u32,
    plane_w: u32,
    plane_h: u32,
    mode: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    rubylith_p3_alpha: [f32; 4],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckpointKey {
    part_id: Uuid,
    plane_w: u32,
    plane_h: u32,
    stroke_count: usize,
    strokes_hash: u64,
}

struct BakerPipelines {
    p_linear: wgpu::ComputePipeline,
    p_radial: wgpu::ComputePipeline,
    p_brush: wgpu::ComputePipeline,
    p_found: wgpu::ComputePipeline,
    p_fold: wgpu::ComputePipeline,
    p_feather: wgpu::ComputePipeline,
    p_quantize: wgpu::ComputePipeline,
    p_overlay: wgpu::ComputePipeline,
}

/// GPU canonical 16-bit `MaskBaker` with 32-stroke brush checkpointing and plane stamp caching.
pub struct MaskBaker {
    pipes: Mutex<Option<BakerPipelines>>,
    plane_cache: Mutex<HashMap<String, BakedPlane>>,
    brush_checkpoints: Mutex<HashMap<CheckpointKey, Vec<f32>>>,
    pub registry: Arc<MaskPlaneRegistry>,
}

impl std::fmt::Debug for MaskBaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskBaker").finish()
    }
}

impl Default for MaskBaker {
    fn default() -> Self {
        Self::new(Arc::new(MaskPlaneRegistry::default()))
    }
}

impl MaskBaker {
    pub const MAX_LONG_EDGE: u32 = 4096;
    pub const CHECKPOINT_EVERY: usize = 32;
    pub const MAX_CACHED_PLANES: usize = 32;
    pub const MAX_DAB_BATCH: usize = 4096;

    pub fn new(registry: Arc<MaskPlaneRegistry>) -> Self {
        Self {
            pipes: Mutex::new(None),
            plane_cache: Mutex::new(HashMap::new()),
            brush_checkpoints: Mutex::new(HashMap::new()),
            registry,
        }
    }

    pub fn clear_caches(&self) {
        self.plane_cache.lock().clear();
        self.brush_checkpoints.lock().clear();
    }

    fn ensure_pipelines(&self, device: &wgpu::Device) {
        let mut guard = self.pipes.lock();
        if guard.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-mask-baker-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MASK_BAKER_WGSL.into()),
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        *guard = Some(BakerPipelines {
            p_linear: mk("mask_linear_grad"),
            p_radial: mk("mask_radial_grad"),
            p_brush: mk("mask_brush_dabs"),
            p_found: mk("mask_found"),
            p_fold: mk("mask_boolean_fold"),
            p_feather: mk("mask_gaussian_feather_1d"),
            p_quantize: mk("mask_quantize_u16"),
            p_overlay: mk("mask_overlay_rubylith"),
        });
    }

    /// Computes a deterministic content stamp (`MaskBaker.planeKey`) over a layer's mask geometry.
    pub fn plane_stamp(
        layer: &MaskLayer,
        plane_w: u32,
        plane_h: u32,
        family: BooleanFoldFamily,
        found_set: &FoundMaskSet,
    ) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"SPKMASK1");
        hasher.update(plane_w.to_le_bytes());
        hasher.update(plane_h.to_le_bytes());
        hasher.update([u8::from(layer.inverted), family as u8]);
        hasher.update(layer.feather.to_bits().to_le_bytes());
        for part in layer.parts.iter().filter(|p| p.enabled) {
            let op_code = match part.op {
                MaskCombineOp::Add => 0u8,
                MaskCombineOp::Subtract => 1u8,
                MaskCombineOp::Intersect => 2u8,
            };
            hasher.update([op_code, u8::from(part.inverted)]);
            match &part.geometry {
                MaskGeometry::Linear(LinearGradientMask { start, end }) => {
                    hasher.update(b"L");
                    for v in [start[0], start[1], end[0], end[1]] {
                        hasher.update(v.to_bits().to_le_bytes());
                    }
                }
                MaskGeometry::Radial(RadialGradientMask {
                    center,
                    radius_x,
                    radius_y,
                    angle_deg,
                    feather,
                    invert,
                }) => {
                    hasher.update(b"R");
                    for v in [center[0], center[1], *radius_x, *radius_y, *angle_deg, *feather] {
                        hasher.update(v.to_bits().to_le_bytes());
                    }
                    hasher.update([u8::from(*invert)]);
                }
                MaskGeometry::Brush(strokes) => {
                    hasher.update(b"B");
                    hasher.update((strokes.len() as u64).to_le_bytes());
                    for s in strokes {
                        hasher.update(s.radius.to_bits().to_le_bytes());
                        hasher.update(s.feather.to_bits().to_le_bytes());
                        hasher.update(s.flow.to_bits().to_le_bytes());
                        hasher.update([u8::from(s.erase)]);
                        hasher.update((s.points.len() as u64).to_le_bytes());
                        for p in &s.points {
                            hasher.update(p[0].to_bits().to_le_bytes());
                            hasher.update(p[1].to_bits().to_le_bytes());
                        }
                    }
                }
                MaskGeometry::Found {
                    kind,
                    detector_revision,
                } => {
                    hasher.update(b"F");
                    hasher.update(detector_revision.as_bytes());
                    let tag = match kind {
                        FoundMaskKind::Subject => 0u32,
                        FoundMaskKind::AllPeople => 1u32,
                        FoundMaskKind::PersonInstance(i) => 2u32 + (*i as u32),
                    };
                    hasher.update(tag.to_le_bytes());
                    if let Some(pic) = found_set.resolve(*kind) {
                        hasher.update(pic.width.to_le_bytes());
                        hasher.update(pic.height.to_le_bytes());
                        hasher.update(&pic.alpha_u8);
                    }
                }
            }
        }
        let digest = hasher.finalize();
        let mut s = String::with_capacity(32);
        for b in &digest[..16] {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    fn hash_strokes(strokes: &[BrushStroke]) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        strokes.len().hash(&mut h);
        for s in strokes {
            s.radius.to_bits().hash(&mut h);
            s.feather.to_bits().hash(&mut h);
            s.flow.to_bits().hash(&mut h);
            s.erase.hash(&mut h);
            s.points.len().hash(&mut h);
            for p in &s.points {
                p[0].to_bits().hash(&mut h);
                p[1].to_bits().hash(&mut h);
            }
        }
        h.finish()
    }

    /// Bakes a [`MaskLayer`] on the GPU into its canonical `<= 4096 px` 16-bit mask plane.
    pub fn bake_layer(
        &self,
        gpu: &GpuContext,
        layer: &MaskLayer,
        source_width: u32,
        source_height: u32,
        found_set: &FoundMaskSet,
        family: BooleanFoldFamily,
    ) -> Result<BakedPlane, SpkError> {
        let (plane_w, plane_h) = canonical_plane_size(source_width, source_height);
        let stamp = Self::plane_stamp(layer, plane_w, plane_h, family, found_set);
        if let Some(cached) = self.plane_cache.lock().get(&stamp).cloned() {
            return Ok(cached);
        }

        // Pre-validate Found parts so missing assets fail explicitly (`MaskBaker.Failure.missingFound`).
        for part in layer.parts.iter().filter(|p| p.enabled) {
            if let MaskGeometry::Found { kind, .. } = &part.geometry {
                let pic = found_set.resolve(*kind).ok_or_else(|| {
                    SpkError::Asset(format!(
                        "missing found mask {:?} for layer \"{}\" ({})",
                        kind, layer.name, layer.id
                    ))
                })?;
                if pic.width == 0
                    || pic.height == 0
                    || pic.alpha_u8.len() < (pic.width as usize) * (pic.height as usize)
                {
                    return Err(SpkError::InvalidParam(format!(
                        "invalid found mask dimensions {}x{} for layer \"{}\"",
                        pic.width, pic.height, layer.name
                    )));
                }
            }
        }

        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let n_pixels = (plane_w as usize) * (plane_h as usize);
        let float_bytes = (n_pixels * 4) as u64;
        let u32_words = ((n_pixels + 1) / 2) as u32;
        let packed_bytes = (u32_words as u64).max(1) * 4;
        let (ax, ay) = metric_axes(plane_w, plane_h);
        let kx = (plane_w as f32) / ax.max(1e-6);
        let ky = (plane_h as f32) / ay.max(1e-6);

        let part_cov_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-mask-part-cov"),
            size: float_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let enabled_parts: Vec<_> = layer.parts.iter().filter(|p| p.enabled).collect();
        // `MaskBaker.swift:22, 196`: fold always starts from `m = 0.0` (`b.fill(buffer: m, ..., value: 0)`).
        let accum_init = vec![0.0f32; n_pixels];
        let accum_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-mask-accum"),
                contents: bytemuck::cast_slice(&accum_init),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            });

        let packed_out_buf = Arc::new(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-mask-packed-u16"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        }));

        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-mask-bake-enc"),
            });

        let wg_x = plane_w.div_ceil(16);
        let wg_y = plane_h.div_ceil(16);
        let wg_1d = (n_pixels as u32).div_ceil(256);

        for part in &enabled_parts {
            let mut part_intrinsic_invert_handled = false;
            match &part.geometry {
                MaskGeometry::Linear(g) => {
                    let u = LinearGradUniformsGpu {
                        w: plane_w,
                        h: plane_h,
                        invert: u32::from(part.inverted),
                        _pad: 0,
                        ax,
                        ay,
                        _pad0: 0.0,
                        _pad1: 0.0,
                        ab: [
                            g.start[0] * ax,
                            g.start[1] * ay,
                            g.end[0] * ax,
                            g.end[1] * ay,
                        ],
                    };
                    part_intrinsic_invert_handled = true;
                    let u_buf =
                        gpu.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("spk-mask-lin-u"),
                                contents: bytemuck::bytes_of(&u),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("spk-mask-lin-bg"),
                        layout: &pipes.p_linear.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: part_cov_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: u_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mask_linear_grad"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.p_linear);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                MaskGeometry::Radial(g) => {
                    let theta = (g.angle_deg as f64) * std::f64::consts::PI / 180.0;
                    let comb_invert = g.invert ^ part.inverted;
                    part_intrinsic_invert_handled = true;
                    let u = RadialGradUniformsGpu {
                        w: plane_w,
                        h: plane_h,
                        invert: u32::from(comb_invert),
                        _pad: 0,
                        ax,
                        ay,
                        cx: g.center[0] * ax,
                        cy: g.center[1] * ay,
                        rx: g.radius_x.max(1e-9),
                        ry: g.radius_y.max(1e-9),
                        cos_a: theta.cos() as f32,
                        sin_a: theta.sin() as f32,
                        feather: g.feather.clamp(0.0, 1.0),
                        _p0: 0.0,
                        _p1: 0.0,
                        _p2: 0.0,
                    };
                    let u_buf =
                        gpu.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("spk-mask-rad-u"),
                                contents: bytemuck::bytes_of(&u),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("spk-mask-rad-bg"),
                        layout: &pipes.p_radial.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: part_cov_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: u_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mask_radial_grad"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.p_radial);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                MaskGeometry::Found { kind, .. } => {
                    let pic = found_set.resolve(*kind).expect("pre-validated");
                    part_intrinsic_invert_handled = true;
                    let mut padded = pic.alpha_u8.clone();
                    while padded.len() % 4 != 0 {
                        padded.push(0);
                    }
                    let src_buf =
                        gpu.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("spk-mask-found-src"),
                                contents: &padded,
                                usage: wgpu::BufferUsages::STORAGE,
                            });
                    let u = FoundMaskUniformsGpu {
                        plane_w,
                        plane_h,
                        src_w: pic.width,
                        src_h: pic.height,
                        invert: u32::from(part.inverted),
                        _p0: 0,
                        _p1: 0,
                        _p2: 0,
                    };
                    let u_buf =
                        gpu.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("spk-mask-found-u"),
                                contents: bytemuck::bytes_of(&u),
                                usage: wgpu::BufferUsages::UNIFORM,
                            });
                    let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("spk-mask-found-bg"),
                        layout: &pipes.p_found.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry {
                                binding: 0,
                                resource: part_cov_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 5,
                                resource: u_buf.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 6,
                                resource: src_buf.as_entire_binding(),
                            },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("mask_found"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.p_found);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups(wg_x, wg_y, 1);
                }
                MaskGeometry::Brush(strokes) => {
                    // Check 32-stroke checkpoint cache (`MaskBaker.checkpointEvery = 32`).
                    let mut start_stroke = 0usize;
                    let ckpt_len = (strokes.len() / Self::CHECKPOINT_EVERY) * Self::CHECKPOINT_EVERY;
                    let mut seeded_from_ckpt = false;
                    if ckpt_len >= Self::CHECKPOINT_EVERY {
                        let ck_key = CheckpointKey {
                            part_id: part.id,
                            plane_w,
                            plane_h,
                            stroke_count: ckpt_len,
                            strokes_hash: Self::hash_strokes(&strokes[..ckpt_len]),
                        };
                        if let Some(ckpt_plane) = self.brush_checkpoints.lock().get(&ck_key) {
                            let seed_buf = gpu.device.create_buffer_init(
                                &wgpu::util::BufferInitDescriptor {
                                    label: Some("spk-brush-ckpt-seed"),
                                    contents: bytemuck::cast_slice(ckpt_plane),
                                    usage: wgpu::BufferUsages::COPY_SRC,
                                },
                            );
                            encoder.copy_buffer_to_buffer(&seed_buf, 0, &part_cov_buf, 0, float_bytes);
                            start_stroke = ckpt_len;
                            seeded_from_ckpt = true;
                        }
                    }
                    if !seeded_from_ckpt {
                        encoder.clear_buffer(&part_cov_buf, 0, None);
                    }

                    let long_edge_px = plane_w.max(plane_h) as f32;
                    for (s_idx, stroke) in strokes[start_stroke..].iter().enumerate() {
                        let abs_idx = start_stroke + s_idx;
                        let r_metric = stroke.radius.max(1e-4);
                        let dabs = generate_stroke_dabs_metric(&stroke.points, r_metric, ax, ay);
                        if !dabs.is_empty() {
                            let radius_px = (r_metric * long_edge_px).max(0.5);
                            let hardness = (1.0 - stroke.feather.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                            let alpha0 = brush_dab_alpha0(stroke.flow);

                            for chunk in dabs.chunks(Self::MAX_DAB_BATCH) {
                                let mut min_x = f32::INFINITY;
                                let mut min_y = f32::INFINITY;
                                let mut max_x = f32::NEG_INFINITY;
                                let mut max_y = f32::NEG_INFINITY;
                                for c in chunk {
                                    let cx = c[0] * kx;
                                    let cy = c[1] * ky;
                                    min_x = min_x.min(cx - radius_px - 2.0);
                                    min_y = min_y.min(cy - radius_px - 2.0);
                                    max_x = max_x.max(cx + radius_px + 2.0);
                                    max_y = max_y.max(cy + radius_px + 2.0);
                                }
                                let x0 = (min_x.floor().max(0.0) as u32).min(plane_w - 1);
                                let y0 = (min_y.floor().max(0.0) as u32).min(plane_h - 1);
                                let x1 = (max_x.ceil().max(1.0) as u32).min(plane_w);
                                let y1 = (max_y.ceil().max(1.0) as u32).min(plane_h);
                                if x1 <= x0 || y1 <= y0 {
                                    continue;
                                }
                                let bw = x1 - x0;
                                let bh = y1 - y0;
                                let u = BrushBatchUniformsGpu {
                                    plane_w,
                                    plane_h,
                                    bbox_x0: x0,
                                    bbox_y0: y0,
                                    bbox_w: bw,
                                    bbox_h: bh,
                                    dab_count: chunk.len() as u32,
                                    erase: u32::from(stroke.erase),
                                    kx,
                                    ky,
                                    radius_px,
                                    hardness,
                                    alpha0,
                                    _p0: 0.0,
                                    _p1: 0.0,
                                    _p2: 0.0,
                                };
                                let u_buf = gpu.device.create_buffer_init(
                                    &wgpu::util::BufferInitDescriptor {
                                        label: Some("spk-brush-u"),
                                        contents: bytemuck::bytes_of(&u),
                                        usage: wgpu::BufferUsages::UNIFORM,
                                    },
                                );
                                let dab_buf = gpu.device.create_buffer_init(
                                    &wgpu::util::BufferInitDescriptor {
                                        label: Some("spk-brush-dabs"),
                                        contents: bytemuck::cast_slice(chunk),
                                        usage: wgpu::BufferUsages::STORAGE,
                                    },
                                );
                                let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: Some("spk-brush-bg"),
                                    layout: &pipes.p_brush.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry {
                                            binding: 0,
                                            resource: part_cov_buf.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 3,
                                            resource: u_buf.as_entire_binding(),
                                        },
                                        wgpu::BindGroupEntry {
                                            binding: 4,
                                            resource: dab_buf.as_entire_binding(),
                                        },
                                    ],
                                });
                                let mut pass =
                                    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                                        label: Some("mask_brush_dabs"),
                                        timestamp_writes: None,
                                    });
                                pass.set_pipeline(&pipes.p_brush);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(bw.div_ceil(16), bh.div_ceil(16), 1);
                            }
                        }

                        // Save checkpoint on multiples of 32 strokes when baking long lists.
                        let done_count = abs_idx + 1;
                        if done_count == ckpt_len && ckpt_len >= Self::CHECKPOINT_EVERY && !seeded_from_ckpt {
                            // Capture checkpoint asynchronously after submit if desired; here we evaluate
                            // a lightweight CPU mirror only when stroke list crosses a 32-stroke boundary.
                            let ck_key = CheckpointKey {
                                part_id: part.id,
                                plane_w,
                                plane_h,
                                stroke_count: ckpt_len,
                                strokes_hash: Self::hash_strokes(&strokes[..ckpt_len]),
                            };
                            if !self.brush_checkpoints.lock().contains_key(&ck_key) {
                                let ckpt_readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                                    label: Some("spk-brush-ckpt-rb"),
                                    size: float_bytes,
                                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                                    mapped_at_creation: false,
                                });
                                let mut sub_enc =
                                    std::mem::replace(
                                        &mut encoder,
                                        gpu.device.create_command_encoder(
                                            &wgpu::CommandEncoderDescriptor {
                                                label: Some("spk-mask-bake-enc-cont"),
                                            },
                                        ),
                                    );
                                sub_enc.copy_buffer_to_buffer(
                                    &part_cov_buf,
                                    0,
                                    &ckpt_readback,
                                    0,
                                    float_bytes,
                                );
                                gpu.queue.submit(std::iter::once(sub_enc.finish()));
                                let slice = ckpt_readback.slice(..);
                                slice.map_async(wgpu::MapMode::Read, |_| {});
                                let _ = gpu.device.poll(wgpu::PollType::Wait {
                                    submission_index: None,
                                    timeout: None,
                                });
                                if let Ok(mapped) = slice.get_mapped_range() {
                                    let floats: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
                                    drop(mapped);
                                    ckpt_readback.unmap();
                                    let mut map = self.brush_checkpoints.lock();
                                    if map.len() >= 16 {
                                        map.clear();
                                    }
                                    map.insert(ck_key, floats);
                                }
                            }
                        }
                    }
                }
            }

            // Boolean fold into `accum_buf`
            let op_code = match part.op {
                MaskCombineOp::Add => 0u32,
                MaskCombineOp::Subtract => 1u32,
                MaskCombineOp::Intersect => 2u32,
            };
            let fold_u = FoldUniformsGpu {
                count: n_pixels as u32,
                op: op_code,
                family: match family {
                    BooleanFoldFamily::Products => 0,
                    BooleanFoldFamily::MaxMin => 1,
                },
                part_invert: u32::from(part.inverted && !part_intrinsic_invert_handled),
            };
            let fold_ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-mask-fold-u"),
                    contents: bytemuck::bytes_of(&fold_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let fold_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-mask-fold-bg"),
                layout: &pipes.p_fold.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: part_cov_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: accum_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: fold_ubuf.as_entire_binding(),
                    },
                ],
            });
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mask_boolean_fold"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_fold);
            pass.set_bind_group(0, &fold_bg, &[]);
            pass.dispatch_workgroups(wg_1d, 1, 1);
        }

        // Separable metric Gaussian feather (`MaskBaker.swift:249`: `sigma = feather * max(w, h)`).
        // If `feather > 1.0`, treat as 0..100 UI percentage (`feather / 100 * 0.05`).
        let metric_sigma = if layer.feather <= 0.0 {
            0.0
        } else if layer.feather <= 1.0 {
            layer.feather
        } else {
            (layer.feather / 100.0) * 0.05
        };
        let sigma_px = metric_sigma * (plane_w.max(plane_h) as f32);
        if sigma_px > 1e-3 {
            let radius = (3.0 * sigma_px)
                .ceil()
                .min(plane_w.max(plane_h) as f32)
                .min(256.0) as u32;
            for (src, dst, vertical) in [
                (&accum_buf, &part_cov_buf, 0u32),
                (&part_cov_buf, &accum_buf, 1u32),
            ] {
                let fu = FeatherUniformsGpu {
                    w: plane_w,
                    h: plane_h,
                    vertical,
                    radius: radius.max(1),
                    sigma: sigma_px,
                    _p0: 0.0,
                    _p1: 0.0,
                    _p2: 0.0,
                };
                let fu_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-mask-feather-u"),
                        contents: bytemuck::bytes_of(&fu),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let f_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spk-mask-feather-bg"),
                    layout: &pipes.p_feather.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 9,
                            resource: src.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 10,
                            resource: dst.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 11,
                            resource: fu_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("mask_gaussian_feather_1d"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_feather);
                pass.set_bind_group(0, &f_bg, &[]);
                pass.dispatch_workgroups(wg_x, wg_y, 1);
            }
        }

        // Layer invert + 16-bit unorm quantization (`mask_quantize_u16`).
        let qu = QuantizeUniformsGpu {
            total_pixels: n_pixels as u32,
            layer_invert: u32::from(layer.inverted),
            _p0: 0,
            _p1: 0,
        };
        let qu_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-mask-quant-u"),
                contents: bytemuck::bytes_of(&qu),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let q_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-mask-quant-bg"),
            layout: &pipes.p_quantize.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: accum_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: packed_out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: qu_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mask_quantize_u16"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_quantize);
            pass.set_bind_group(0, &q_bg, &[]);
            pass.dispatch_workgroups(u32_words.div_ceil(256), 1, 1);
        }

        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-mask-packed-rb"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&packed_out_buf, 0, &readback, 0, packed_bytes);
        gpu.queue.submit(std::iter::once(encoder.finish()));

        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("mask bake poll failed: {e}")))?;

        let words: Vec<u32> = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| SpkError::Gpu(format!("mask bake map failed: {e}")))?;
            bytemuck::cast_slice(&mapped).to_vec()
        };
        readback.unmap();

        let mut mask_u16 = Vec::with_capacity(n_pixels);
        for (wi, &w) in words.iter().enumerate() {
            let i0 = wi * 2;
            if i0 < n_pixels {
                mask_u16.push((w & 0xFFFF) as u16);
            }
            if i0 + 1 < n_pixels {
                mask_u16.push(((w >> 16) & 0xFFFF) as u16);
            }
        }

        // Upload canonical `R16Uint` texture handle so callers using `GpuImageHandle` also have
        // a valid GPU texture while `MaskPlaneRegistry` supplies zero-copy buffer access!
        let bpr_unpadded = plane_w * 2;
        let bpr_aligned = bpr_unpadded.div_ceil(256) * 256;
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-baked-mask-r16uint"),
            size: wgpu::Extent3d {
                width: plane_w,
                height: plane_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut padded_rows = vec![0u8; (bpr_aligned * plane_h) as usize];
        let raw_bytes: &[u8] = bytemuck::cast_slice(&mask_u16);
        for y in 0..plane_h as usize {
            let src_off = y * (bpr_unpadded as usize);
            let dst_off = y * (bpr_aligned as usize);
            padded_rows[dst_off..dst_off + (bpr_unpadded as usize)]
                .copy_from_slice(&raw_bytes[src_off..src_off + (bpr_unpadded as usize)]);
        }
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &padded_rows,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr_aligned),
                rows_per_image: Some(plane_h),
            },
            wgpu::Extent3d {
                width: plane_w,
                height: plane_h,
                depth_or_array_layers: 1,
            },
        );
        let handle = GpuImageHandle::from_texture(
            tex,
            plane_w,
            plane_h,
            wgpu::TextureFormat::R16Uint,
            stamp.clone(),
        );

        self.registry.insert(
            stamp.clone(),
            CachedMaskPlaneGpu {
                buffer: packed_out_buf.clone(),
                width: plane_w,
                height: plane_h,
                u32_words,
            },
        );

        let baked = BakedPlane {
            width: plane_w,
            height: plane_h,
            stamp: stamp.clone(),
            mask_u16,
            packed_gpu_buffer: packed_out_buf,
            texture_handle: handle,
        };
        let mut cache = self.plane_cache.lock();
        if cache.len() >= Self::MAX_CACHED_PLANES {
            cache.clear();
        }
        cache.insert(stamp, baked.clone());
        Ok(baked)
    }

    /// Bakes all active layers for a given [`MaskStage`] (capped at `MaskLayer::MAX_ACTIVE_PER_STAGE = 8`).
    pub fn bake_stage_layers(
        &self,
        gpu: &GpuContext,
        layers: &[MaskLayer],
        stage: MaskStage,
        source_width: u32,
        source_height: u32,
        found_set: &FoundMaskSet,
    ) -> Result<Vec<(MaskLayer, BakedPlane)>, SpkError> {
        let mut out = Vec::new();
        for layer in layers
            .iter()
            .filter(|l| l.enabled && l.stage == stage && l.opacity > 0.0)
            .take(MaskLayer::MAX_ACTIVE_PER_STAGE)
        {
            let plane = self.bake_layer(
                gpu,
                layer,
                source_width,
                source_height,
                found_set,
                BooleanFoldFamily::Products,
            )?;
            out.push((layer.clone(), plane));
        }
        Ok(out)
    }

    /// Renders the Display P3 Rubylith (`M`) or sRGB Mask-Alone (`Alt+M`) viewport overlay
    /// using an optional `3x3` projective homography `uv_to_s` (`MaskOverlay.swift`).
    pub fn render_overlay(
        &self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        base_viewport: &GpuImageHandle,
        plane: &BakedPlane,
        mode: MaskOverlayMode,
        uv_to_s_3x3: Option<[[f32; 3]; 3]>,
    ) -> Result<GpuImageHandle, SpkError> {
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let m = uv_to_s_3x3.unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let u = OverlayUniformsGpu {
            out_w: base_viewport.width,
            out_h: base_viewport.height,
            plane_w: plane.width,
            plane_h: plane.height,
            mode: match mode {
                MaskOverlayMode::Rubylith => 0,
                MaskOverlayMode::MaskAlone => 1,
            },
            _p0: 0,
            _p1: 0,
            _p2: 0,
            m0: [m[0][0], m[0][1], m[0][2], 0.0],
            m1: [m[1][0], m[1][1], m[1][2], 0.0],
            m2: [m[2][0], m[2][1], m[2][2], 0.0],
            rubylith_p3_alpha: rubylith_display_p3_rgba(),
        };
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-mask-ov-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-mask-overlay-out"),
            size: wgpu::Extent3d {
                width: base_viewport.width,
                height: base_viewport.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let empty_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-mask-ov-bg0"),
            layout: &pipes.p_overlay.get_bind_group_layout(0),
            entries: &[],
        });
        let bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-mask-ov-bg1"),
            layout: &pipes.p_overlay.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&base_viewport.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: plane.packed_gpu_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mask_overlay_rubylith"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_overlay);
            pass.set_bind_group(0, &empty_bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            pass.dispatch_workgroups(
                base_viewport.width.div_ceil(16),
                base_viewport.height.div_ceil(16),
                1,
            );
        }

        Ok(GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: base_viewport.width,
            height: base_viewport.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}-ov-{:?}", plane.stamp, mode),
        })
    }
}

// ============================================================================
// Incremental Live Brush Compositor (`MaskLive.swift`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LiveStrokeUniformsGpu {
    px_to_s_r0: [f32; 4],
    px_to_s_r1: [f32; 4],
    px_to_s_r2: [f32; 4],
    view_w: u32,
    view_h: u32,
    plane_w: u32,
    plane_h: u32,
    bbox_x0: u32,
    bbox_y0: u32,
    bbox_w: u32,
    bbox_h: u32,
    dab_count: u32,
    op: u32,
    alone: u32,
    has_plane: u32,
    kx: f32,
    ky: f32,
    radius_texels: f32,
    hardness: f32,
    alpha0: f32,
    feather_sigma_px: f32,
    feather_radius: u32,
    feather_vertical: u32,
    rubylith_p3_alpha: [f32; 4],
}

struct LivePipelines {
    p_dab: wgpu::ComputePipeline,
    p_feather: wgpu::ComputePipeline,
    p_compose: wgpu::ComputePipeline,
}

struct ActiveLiveSession {
    view_w: u32,
    view_h: u32,
    plane_w: u32,
    plane_h: u32,
    coverage_buf: wgpu::Buffer,
    scratch_buf: wgpu::Buffer,
    feathered_buf: wgpu::Buffer,
    dummy_plane_buf: wgpu::Buffer,
    last_point_metric: Option<[f32; 2]>,
    dist_to_next: f32,
    radius_metric: f32,
    hardness: f32,
    alpha0: f32,
    op_code: u32,
}

/// Low-latency GPU live brush accumulator (`MaskLive.swift`) that incrementally evaluates new
/// `0.1r` dabs into a view-sized coverage buffer without re-baking the full mask layer per drag event.
pub struct MaskLive {
    pipes: Mutex<Option<LivePipelines>>,
    session: Mutex<Option<ActiveLiveSession>>,
}

impl std::fmt::Debug for MaskLive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaskLive").finish()
    }
}

impl Default for MaskLive {
    fn default() -> Self {
        Self::new()
    }
}

impl MaskLive {
    pub fn new() -> Self {
        Self {
            pipes: Mutex::new(None),
            session: Mutex::new(None),
        }
    }

    fn ensure_pipelines(&self, device: &wgpu::Device) {
        let mut guard = self.pipes.lock();
        if guard.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-mask-live-wgsl"),
            source: wgpu::ShaderSource::Wgsl(MASK_LIVE_WGSL.into()),
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        *guard = Some(LivePipelines {
            p_dab: mk("live_brush_dab"),
            p_feather: mk("live_feather_1d"),
            p_compose: mk("live_compose"),
        });
    }

    /// Starts an interactive brush drag session over `(view_w, view_h)` (`layer_inverted = false`).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_stroke(
        &self,
        gpu: &GpuContext,
        view_w: u32,
        view_h: u32,
        source_width: u32,
        source_height: u32,
        radius_metric: f32,
        feather: f32,
        flow: f32,
        combine_op: MaskCombineOp,
        erase: bool,
    ) {
        self.begin_stroke_with_layer_invert(
            gpu,
            view_w,
            view_h,
            source_width,
            source_height,
            radius_metric,
            feather,
            flow,
            combine_op,
            erase,
            false,
        );
    }

    /// Starts an interactive brush drag session honoring `layer_inverted` (`MaskLive.swift:161-170`:
    /// `add => inverted ? 1 : 0`, `subtract => inverted ? 0 : 1`, `intersect => inverted ? 3 : 2`
    /// where `op == 3` evaluates `1 - (1 - m) * c` in `mask_live.wgsl`).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_stroke_with_layer_invert(
        &self,
        gpu: &GpuContext,
        view_w: u32,
        view_h: u32,
        source_width: u32,
        source_height: u32,
        radius_metric: f32,
        feather: f32,
        flow: f32,
        combine_op: MaskCombineOp,
        erase: bool,
        layer_inverted: bool,
    ) {
        self.ensure_pipelines(&gpu.device);
        let (plane_w, plane_h) = canonical_plane_size(source_width, source_height);
        let bytes = ((view_w as u64) * (view_h as u64) * 4).max(4);
        let coverage_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-live-coverage"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scratch_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-live-scratch"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let feathered_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-live-feathered"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_plane_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-live-dummy-plane"),
                contents: &[0u8; 16],
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-live-clear"),
            });
        enc.clear_buffer(&coverage_buf, 0, None);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let op_code = if erase {
            if layer_inverted { 0 } else { 1 }
        } else {
            match combine_op {
                MaskCombineOp::Add => if layer_inverted { 1 } else { 0 },
                MaskCombineOp::Subtract => if layer_inverted { 0 } else { 1 },
                MaskCombineOp::Intersect => if layer_inverted { 3 } else { 2 },
            }
        };

        *self.session.lock() = Some(ActiveLiveSession {
            view_w,
            view_h,
            plane_w,
            plane_h,
            coverage_buf,
            scratch_buf,
            feathered_buf,
            dummy_plane_buf,
            last_point_metric: None,
            dist_to_next: 0.0,
            radius_metric: radius_metric.max(1e-4),
            hardness: (1.0 - feather.clamp(0.0, 1.0)).clamp(0.0, 1.0),
            alpha0: brush_dab_alpha0(flow),
            op_code,
        });
    }

    /// Appends normalized `[0, 1]` source points, dispatches only the newly generated `0.1r` dabs,
    /// and composites the live Rubylith / Mask-Alone preview onto `base_viewport`.
    pub fn append_points_and_compose(
        &self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        base_viewport: &GpuImageHandle,
        pre_stroke_plane: Option<&BakedPlane>,
        new_points_s: &[[f32; 2]],
        mode: MaskOverlayMode,
        feather_sigma_px: f32,
        px_to_s_3x3: Option<[[f32; 3]; 3]>,
    ) -> Result<GpuImageHandle, SpkError> {
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");
        let mut sess_guard = self.session.lock();
        let sess = sess_guard
            .as_mut()
            .ok_or_else(|| SpkError::Other("MaskLive::begin_stroke not called".into()))?;

        let (ax, ay) = metric_axes(sess.plane_w, sess.plane_h);
        let kx = (sess.plane_w as f32) / ax.max(1e-6);
        let ky = (sess.plane_h as f32) / ay.max(1e-6);
        let step = (0.1_f32 * sess.radius_metric).max(1e-4);

        let mut emitted = Vec::new();
        for pt in new_points_s {
            let cur = [pt[0] * ax, pt[1] * ay];
            match sess.last_point_metric {
                None => {
                    emitted.push(cur);
                    sess.last_point_metric = Some(cur);
                    sess.dist_to_next = step;
                }
                Some(prev) => {
                    let dx = cur[0] - prev[0];
                    let dy = cur[1] - prev[1];
                    let mut seg_len = (dx * dx + dy * dy).sqrt();
                    if seg_len > 1e-8 {
                        let ux = dx / seg_len;
                        let uy = dy / seg_len;
                        let mut cursor = prev;
                        while seg_len >= sess.dist_to_next {
                            cursor = [
                                cursor[0] + ux * sess.dist_to_next,
                                cursor[1] + uy * sess.dist_to_next,
                            ];
                            emitted.push(cursor);
                            seg_len -= sess.dist_to_next;
                            sess.dist_to_next = step;
                        }
                        sess.dist_to_next -= seg_len;
                        sess.last_point_metric = Some(cur);
                    }
                }
            }
        }

        let default_px_to_s = [
            [1.0 / (sess.view_w.max(1) as f32), 0.0, 0.0],
            [0.0, 1.0 / (sess.view_h.max(1) as f32), 0.0],
            [0.0, 0.0, 1.0],
        ];
        let m = px_to_s_3x3.unwrap_or(default_px_to_s);
        let radius_texels = (sess.radius_metric * (sess.plane_w.max(sess.plane_h) as f32)).max(0.5);
        let feather_radius = if feather_sigma_px > 1e-3 {
            (3.0 * feather_sigma_px).ceil().min(128.0) as u32
        } else {
            0
        };

        let make_u =
            |dab_count: u32, vert: u32, bx0: u32, by0: u32, bw: u32, bh: u32| LiveStrokeUniformsGpu {
                px_to_s_r0: [m[0][0], m[0][1], m[0][2], 0.0],
                px_to_s_r1: [m[1][0], m[1][1], m[1][2], 0.0],
                px_to_s_r2: [m[2][0], m[2][1], m[2][2], 0.0],
                view_w: sess.view_w,
                view_h: sess.view_h,
                plane_w: pre_stroke_plane.map(|p| p.width).unwrap_or(sess.plane_w),
                plane_h: pre_stroke_plane.map(|p| p.height).unwrap_or(sess.plane_h),
                bbox_x0: bx0,
                bbox_y0: by0,
                bbox_w: bw,
                bbox_h: bh,
                dab_count,
                op: sess.op_code,
                alone: u32::from(mode == MaskOverlayMode::MaskAlone),
                has_plane: u32::from(pre_stroke_plane.is_some()),
                kx,
                ky,
                radius_texels,
                hardness: sess.hardness,
                alpha0: sess.alpha0,
                feather_sigma_px,
                feather_radius,
                feather_vertical: vert,
                rubylith_p3_alpha: rubylith_display_p3_rgba(),
            };

        if !emitted.is_empty() {
            // Compute tight view-space bounding box of newly emitted dabs via `inv(px_to_s_3x3)`
            let m64 = [
                [m[0][0] as f64, m[0][1] as f64, m[0][2] as f64],
                [m[1][0] as f64, m[1][1] as f64, m[1][2] as f64],
                [m[2][0] as f64, m[2][1] as f64, m[2][2] as f64],
            ];
            let c00 = m64[1][1] * m64[2][2] - m64[1][2] * m64[2][1];
            let c01 = -(m64[1][0] * m64[2][2] - m64[1][2] * m64[2][0]);
            let c02 = m64[1][0] * m64[2][1] - m64[1][1] * m64[2][0];
            let det = m64[0][0] * c00 + m64[0][1] * c01 + m64[0][2] * c02;

            let (bx0, by0, bw, bh) = if det.abs() > 1e-15 && sess.view_w > 0 && sess.view_h > 0 {
                let inv = crate::layer2::inv3x3(m64);
                let proj_s_to_px = |sx: f64, sy: f64| -> Option<(f32, f32)> {
                    let w = inv[2][0] * sx + inv[2][1] * sy + inv[2][2];
                    if !w.is_finite() || w.abs() <= 1e-12 {
                        return None;
                    }
                    let px = (inv[0][0] * sx + inv[0][1] * sy + inv[0][2]) / w;
                    let py = (inv[1][0] * sx + inv[1][1] * sy + inv[1][2]) / w;
                    (px.is_finite() && py.is_finite()).then_some((px as f32, py as f32))
                };
                let r_reach_s_x = ((radius_texels + 3.0) / (sess.plane_w.max(1) as f32)) as f64;
                let r_reach_s_y = ((radius_texels + 3.0) / (sess.plane_h.max(1) as f32)) as f64;
                let mut min_px = f32::INFINITY;
                let mut min_py = f32::INFINITY;
                let mut max_px = f32::NEG_INFINITY;
                let mut max_py = f32::NEG_INFINITY;
                let mut ok_all = true;
                for dab in &emitted {
                    let csx = (dab[0] / ax.max(1e-6)) as f64;
                    let csy = (dab[1] / ay.max(1e-6)) as f64;
                    for &(ox, oy) in &[
                        (-r_reach_s_x, -r_reach_s_y),
                        (r_reach_s_x, -r_reach_s_y),
                        (-r_reach_s_x, r_reach_s_y),
                        (r_reach_s_x, r_reach_s_y),
                    ] {
                        if let Some((vx, vy)) = proj_s_to_px(csx + ox, csy + oy) {
                            min_px = min_px.min(vx - 2.0);
                            min_py = min_py.min(vy - 2.0);
                            max_px = max_px.max(vx + 2.0);
                            max_py = max_py.max(vy + 2.0);
                        } else {
                            ok_all = false;
                        }
                    }
                }
                if ok_all && min_px <= max_px && min_py <= max_py {
                    let x0 = (min_px.floor().max(0.0) as u32).min(sess.view_w - 1);
                    let y0 = (min_py.floor().max(0.0) as u32).min(sess.view_h - 1);
                    let x1 = (max_px.ceil().max(1.0) as u32).min(sess.view_w);
                    let y1 = (max_py.ceil().max(1.0) as u32).min(sess.view_h);
                    if x1 > x0 && y1 > y0 {
                        (x0, y0, x1 - x0, y1 - y0)
                    } else {
                        (0, 0, 0, 0)
                    }
                } else {
                    (0, 0, sess.view_w, sess.view_h)
                }
            } else {
                (0, 0, sess.view_w, sess.view_h)
            };

            if bw > 0 && bh > 0 {
                let u = make_u(emitted.len() as u32, 0, bx0, by0, bw, bh);
                let u_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-live-dab-u"),
                        contents: bytemuck::bytes_of(&u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
                let dab_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-live-dabs"),
                        contents: bytemuck::cast_slice(&emitted),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spk-live-dab-bg"),
                    layout: &pipes.p_dab.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: dab_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: sess.coverage_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("live_brush_dab"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_dab);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(bw.div_ceil(16), bh.div_ceil(16), 1);
            }
        }

        if feather_radius > 0 {
            for vert in [0u32, 1u32] {
                let u = make_u(0, vert, 0, 0, sess.view_w, sess.view_h);
                let u_buf =
                    gpu.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("spk-live-feather-u"),
                            contents: bytemuck::bytes_of(&u),
                            usage: wgpu::BufferUsages::UNIFORM,
                        });
                // Horizontal pass reads pristine `coverage_buf` -> `scratch_buf`;
                // Vertical pass reads `scratch_buf` -> `feathered_buf` (NEVER mutating `coverage_buf` in-place!).
                let binding2_buf = if vert == 0 {
                    &sess.coverage_buf
                } else {
                    &sess.feathered_buf
                };
                let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spk-live-feather-bg"),
                    layout: &pipes.p_feather.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: binding2_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: sess.scratch_buf.as_entire_binding(),
                        },
                    ],
                });
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("live_feather_1d"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_feather);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(sess.view_w.div_ceil(16), sess.view_h.div_ceil(16), 1);
            }
        }

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-live-out"),
            size: wgpu::Extent3d {
                width: sess.view_w,
                height: sess.view_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let u_comp = make_u(0, 0, 0, 0, sess.view_w, sess.view_h);
        let u_comp_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-live-comp-u"),
                contents: bytemuck::bytes_of(&u_comp),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let plane_binding = match pre_stroke_plane {
            Some(p) => p.packed_gpu_buffer.as_entire_binding(),
            None => sess.dummy_plane_buf.as_entire_binding(),
        };
        let compose_cov_buf = if feather_radius > 0 {
            &sess.feathered_buf
        } else {
            &sess.coverage_buf
        };
        let comp_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-live-comp-bg"),
            layout: &pipes.p_compose.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_comp_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: compose_cov_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: plane_binding,
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&base_viewport.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
            ],
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("live_compose"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_compose);
            pass.set_bind_group(0, &comp_bg, &[]);
            pass.dispatch_workgroups(sess.view_w.div_ceil(16), sess.view_h.div_ceil(16), 1);
        }

        Ok(GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: sess.view_w,
            height: sess.view_h,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: "live-mask-overlay".to_owned(),
        })
    }

    pub fn end_stroke(&self) {
        *self.session.lock() = None;
    }
}
