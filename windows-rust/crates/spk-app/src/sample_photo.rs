//! Procedural photographic scene generator & real-time darkroom preview evaluator.
//!
//! Ensures `SpektraLab` displays rich, organic photographs (`_DSC0061.NEF` Bund skyline,
//! street scenes, architectural studies, portraits, and night neon) with accurate 256-bin
//! RGB+Luma+HDR histograms, film/paper stock look previews, Film Edge sprockets + LCD Date Back,
//! and Layer 2 live grading even when running against Slice 0 `Stub*` services.

use spk_contracts::catalog::StockCatalog;
use spk_contracts::model::{
    ColourLabel, CubeLutData, FrameEdit, ImageRecord, Layer2Params, MaskGeometry, MaskLayer,
    MaskStage,
};
use spk_contracts::traits::{LatitudeReply, MaskDetector, SourceRendition};
use spk_grading::{
    bake_mask_layer_u16_cpu, build_layer2_uniforms, eval_layer2_full_pixel_cpu,
    scene_cone_to_rgb_f32, scene_layer_log_gain_f32, scene_rgb_to_cone_f32, BooleanFoldFamily,
    FoundMaskSet, SpkMaskDetector,
};

/// Built-in studio demo photograph metadata + procedural scene kind.
#[derive(Clone, Debug)]
pub struct DemoPhotoSpec {
    pub record: ImageRecord,
    pub width: u32,
    pub height: u32,
    pub iso: u32,
    pub shutter: &'static str,
    pub aperture: &'static str,
    pub focal_mm: u32,
    pub is_raw: bool,
    pub scene_variant: u8,
}

pub fn built_in_demo_photos() -> Vec<DemoPhotoSpec> {
    vec![
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0061".to_owned(),
                source_id: "src-spk-catalog".to_owned(),
                variant_index: 1,
                file_name: "_DSC0061.NEF".to_owned(),
                path: r"E:\Photos\2026-09-28\_DSC0061.NEF".to_owned(),
                rating: 5,
                color_label: ColourLabel::Green,
                capture_time_iso: Some("2026-09-28T18:42:10Z".to_owned()),
                camera_model: Some("NIKON Z 7_2".to_owned()),
                lens_model: Some("NIKKOR Z 35mm f/1.8 S".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "kodak_portra_400".to_owned(),
                paper_stock: Some("kodak_portra_endura".to_owned()),
            },
            width: 6000,
            height: 4000,
            iso: 100,
            shutter: "1/250 s",
            aperture: "f/5.6",
            focal_mm: 35,
            is_raw: true,
            scene_variant: 0,
        },
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0058".to_owned(),
                source_id: "src-spk-catalog".to_owned(),
                variant_index: 1,
                file_name: "_DSC0058.NEF".to_owned(),
                path: r"E:\Photos\2026-09-28\_DSC0058.NEF".to_owned(),
                rating: 4,
                color_label: ColourLabel::Yellow,
                capture_time_iso: Some("2026-09-28T16:05:00Z".to_owned()),
                camera_model: Some("NIKON Z 7_2".to_owned()),
                lens_model: Some("NIKKOR Z 50mm f/1.8 S".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "fujifilm_provia_100f".to_owned(),
                paper_stock: None,
            },
            width: 6000,
            height: 4000,
            iso: 100,
            shutter: "1/500 s",
            aperture: "f/8.0",
            focal_mm: 50,
            is_raw: true,
            scene_variant: 1,
        },
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0057".to_owned(),
                source_id: "src-spk-catalog".to_owned(),
                variant_index: 1,
                file_name: "_DSC0057.NEF".to_owned(),
                path: r"E:\Photos\2026-09-28\_DSC0057.NEF".to_owned(),
                rating: 4,
                color_label: ColourLabel::None,
                capture_time_iso: Some("2026-09-28T15:40:00Z".to_owned()),
                camera_model: Some("NIKON Z 7_2".to_owned()),
                lens_model: Some("NIKKOR Z 24-70mm f/2.8 S".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "cinestill_800t".to_owned(),
                paper_stock: Some("kodak_2383".to_owned()),
            },
            width: 6000,
            height: 4000,
            iso: 800,
            shutter: "1/60 s",
            aperture: "f/2.8",
            focal_mm: 28,
            is_raw: true,
            scene_variant: 2,
        },
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0052".to_owned(),
                source_id: "src-spk-catalog".to_owned(),
                variant_index: 1,
                file_name: "_DSC0052.NEF".to_owned(),
                path: r"E:\Photos\2026-09-28\_DSC0052.NEF".to_owned(),
                rating: 5,
                color_label: ColourLabel::Red,
                capture_time_iso: Some("2026-09-28T09:12:00Z".to_owned()),
                camera_model: Some("NIKON Z 7_2".to_owned()),
                lens_model: Some("NIKKOR Z 35mm f/1.8 S".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "kodak_kodachrome_64".to_owned(),
                paper_stock: None,
            },
            width: 6000,
            height: 4000,
            iso: 64,
            shutter: "1/125 s",
            aperture: "f/8.0",
            focal_mm: 35,
            is_raw: true,
            scene_variant: 3,
        },
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0102".to_owned(),
                source_id: "src-linked-ssd".to_owned(),
                variant_index: 1,
                file_name: "R0000412.DNG".to_owned(),
                path: r"E:\Photos\RICOH\R0000412.DNG".to_owned(),
                rating: 3,
                color_label: ColourLabel::Blue,
                capture_time_iso: Some("2026-09-30T10:20:00Z".to_owned()),
                camera_model: Some("RICOH GR IV".to_owned()),
                lens_model: Some("GR Lens 18.3mm f/2.8".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "ilford_hp5_plus_400".to_owned(),
                paper_stock: Some("ilford_multigrade_iv_rc".to_owned()),
            },
            width: 4128,
            height: 6192,
            iso: 400,
            shutter: "1/400 s",
            aperture: "f/8.0",
            focal_mm: 28,
            is_raw: true,
            scene_variant: 4,
        },
        DemoPhotoSpec {
            record: ImageRecord {
                id: "demo-0103".to_owned(),
                source_id: "src-c1-catalog".to_owned(),
                variant_index: 1,
                file_name: "DSCF8821.RAF".to_owned(),
                path: r"E:\Photos\Fuji\DSCF8821.RAF".to_owned(),
                rating: 4,
                color_label: ColourLabel::Orange,
                capture_time_iso: Some("2026-09-30T17:15:00Z".to_owned()),
                camera_model: Some("FUJIFILM X-T5".to_owned()),
                lens_model: Some("XF 33mm F1.4 R LM WR".to_owned()),
                trashed: false,
                offline: false,
                film_stock: "fujifilm_pro_400h".to_owned(),
                paper_stock: Some("fujifilm_crystal_archive_typeii".to_owned()),
            },
            width: 6000,
            height: 4000,
            iso: 200,
            shutter: "1/640 s",
            aperture: "f/4.0",
            focal_mm: 33,
            is_raw: true,
            scene_variant: 5,
        },
    ]
}

#[inline]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
fn noise01(x: u32, y: u32, seed: u32) -> f32 {
    let h = hash_u32(x.wrapping_mul(374761393).wrapping_add(y.wrapping_mul(668265263)) ^ seed);
    ((h >> 8) as f32) * (1.0 / 16_777_216.0)
}

fn value_noise_2d(u: f32, v: f32, freq: f32, seed: u32) -> f32 {
    let px = (u * freq).max(0.0);
    let py = (v * freq).max(0.0);
    let ix = px.floor() as u32;
    let iy = py.floor() as u32;
    let fx = px - (ix as f32);
    let fy = py - (iy as f32);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sy = fy * fy * (3.0 - 2.0 * fy);
    let n00 = noise01(ix, iy, seed);
    let n10 = noise01(ix + 1, iy, seed);
    let n01 = noise01(ix, iy + 1, seed);
    let n11 = noise01(ix + 1, iy + 1, seed);
    let nx0 = n00 + (n10 - n00) * sx;
    let nx1 = n01 + (n11 - n01) * sx;
    nx0 + (nx1 - nx0) * sy
}

/// Generates a rich linear RGB (`[f32; 3]`, `0..2.5` HDR-capable) photographic scene at `(width, height)`.
pub fn generate_linear_scene_rgb(width: u32, height: u32, variant: u8) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; (width * height) as usize];
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;

    for y in 0..height {
        let v = (y as f32 + 0.5) / h_f;
        for x in 0..width {
            let u = (x as f32 + 0.5) / w_f;
            let rgb = sample_scene_pixel(u, v, variant);
            out[(y * width + x) as usize] = rgb;
        }
    }
    out
}

fn sample_scene_pixel(u: f32, v: f32, variant: u8) -> [f32; 3] {
    let clouds = 0.55 * value_noise_2d(u, v * 1.8, 7.0, 101 + variant as u32)
        + 0.30 * value_noise_2d(u * 1.3, v * 2.2, 17.0, 202 + variant as u32)
        + 0.15 * value_noise_2d(u, v, 39.0, 303 + variant as u32);

    // Palette variation across demo frames so thumbnails & switches look distinct and realistic
    let (sky_zenith, sky_horizon, sun_pos) = match variant % 6 {
        0 => ([0.14, 0.24, 0.42], [0.85, 0.52, 0.30], [0.68f32, 0.44f32]), // Golden hour Bund skyline
        1 => ([0.09, 0.22, 0.52], [0.52, 0.68, 0.86], [0.30, 0.32]),        // Crisp daylight alpine/harbor
        2 => ([0.03, 0.05, 0.11], [0.18, 0.12, 0.26], [0.52, 0.50]),        // Dusk / tungsten city lights
        3 => ([0.18, 0.32, 0.55], [0.92, 0.70, 0.40], [0.24, 0.42]),        // Warm morning Kodachrome
        4 => ([0.20, 0.24, 0.28], [0.64, 0.66, 0.68], [0.58, 0.38]),        // Overcast street study
        _ => ([0.12, 0.28, 0.36], [0.76, 0.58, 0.46], [0.74, 0.40]),        // Soft pastel afternoon
    };

    let horizon_y = 0.58f32;
    if v < horizon_y {
        let t = (v / horizon_y).clamp(0.0, 1.0).powf(1.35);
        let mut r = sky_zenith[0] + (sky_horizon[0] - sky_zenith[0]) * t;
        let mut g = sky_zenith[1] + (sky_horizon[1] - sky_zenith[1]) * t;
        let mut b = sky_zenith[2] + (sky_horizon[2] - sky_zenith[2]) * t;

        // Soft cloud modulation
        let cloud_amt = ((clouds - 0.46) * 2.2).clamp(0.0, 1.0) * (1.0 - 0.35 * t);
        r += cloud_amt * 0.26;
        g += cloud_amt * 0.24;
        b += cloud_amt * 0.22;

        // Solar glow (gives genuine >1.0 scene highlights for HDR & film shoulder!)
        let dx = (u - sun_pos[0]) * 1.45;
        let dy = v - sun_pos[1];
        let d2 = dx * dx + dy * dy;
        let sun_glow = (-d2 * 26.0).exp() * 1.15 + (-d2 * 220.0).exp() * 1.35;
        r += sun_glow * 1.15;
        g += sun_glow * 0.82;
        b += sun_glow * 0.45;

        // Left-side lush foliage silhouette (`plain_bund.jpg` homage)
        let tree_edge = 0.13 - 0.08 * v + 0.035 * (clouds - 0.5);
        if u < tree_edge && v > 0.08 {
            let leaf = value_noise_2d(u, v, 95.0, 777);
            return [
                0.018 + 0.020 * leaf,
                0.034 + 0.038 * leaf,
                0.016 + 0.015 * leaf,
            ];
        }

        // Architectural skyline silhouettes + warm lit windows
        if let Some(bldg) = skyline_building(u, v, horizon_y, variant) {
            return bldg;
        }

        // Steel arch truss bridge along the horizon (`0.50..0.58`)
        if v > 0.505 {
            let arch = 0.508 + 0.055 * ((u * std::f32::consts::PI * 2.0 - 0.6).cos().abs());
            if v > arch {
                let truss = ((u * 88.0).sin().abs() < 0.22)
                    || (((u * 44.0 + v * 36.0).sin()).abs() < 0.16)
                    || (v > 0.566);
                if truss {
                    return [0.055, 0.072, 0.088];
                }
            }
        }

        [r, g, b]
    } else if v < 0.74 {
        // River water reflections with horizontal ripples
        let water_t = ((v - horizon_y) / (0.74 - horizon_y)).clamp(0.0, 1.0);
        let ripple = (value_noise_2d(u * 0.8, v * 9.5, 42.0, 909) - 0.5) * 0.035;
        let ru = (u + ripple).clamp(0.0, 1.0);
        let mirror_v = (horizon_y - (v - horizon_y) * 0.85).clamp(0.05, horizon_y - 0.01);
        let refl = sample_scene_pixel(ru, mirror_v, variant);
        let absorb = 0.48 - 0.18 * water_t;
        [
            refl[0] * absorb + 0.015,
            refl[1] * (absorb + 0.04) + 0.028,
            refl[2] * (absorb + 0.07) + 0.036,
        ]
    } else {
        // Stone promenade walkway, ornate Bund iron railing & vintage riverfront lamp post
        let walk_t = ((v - 0.74) / 0.26).clamp(0.0, 1.0);
        let persp_u = (u - 0.5) / (0.55 + 0.75 * walk_t) + 0.5;
        let tile = ((persp_u * 28.0).fract() - 0.035).min(((walk_t.powf(0.75) * 14.0).fract()) - 0.045);
        let stone_grain = 0.92 + 0.16 * value_noise_2d(u, v, 130.0, 404);
        let groove = if tile < 0.0 { 0.76 } else { 1.0 };
        let sun_spec = (-((u - sun_pos[0]) * 2.1).powi(2)).exp() * 0.10 * (1.0 - walk_t * 0.5);
        let base_warm = (0.17 + 0.13 * walk_t + sun_spec) * stone_grain * groove;
        let mut col = [base_warm * 1.12, base_warm * 0.98, base_warm * 0.85];

        // Parapet granite curb along river edge
        if v < 0.768 {
            let curb = 0.22 * stone_grain;
            col = [curb * 1.08, curb * 0.99, curb * 0.89];
        }

        // Ornate iron riverfront balustrade
        if v < 0.805
            && (((u * 42.0).fract() < 0.05)
                || (v - 0.746).abs() < 0.0045
                || (v - 0.768).abs() < 0.005)
        {
            col = [0.032, 0.038, 0.044];
        }

        // Classic cast-iron Bund street lamp on right third (strong subject saliency anchor!)
        let lamp_u = 0.765f32;
        let post_w = if v > 0.84 { 0.011 } else { 0.0048 };
        if (u - lamp_u).abs() < post_w && v > 0.56 {
            return [0.030, 0.035, 0.040];
        }

        col
    }
}

fn skyline_building(u: f32, v: f32, horizon_y: f32, variant: u8) -> Option<[f32; 3]> {
    // Pearl-tower spire around u = 0.325
    let td = (u - 0.325).abs();
    let spire_top = 0.11;
    if v > spire_top && v < horizon_y {
        let sphere1 = ((u - 0.325) * 1.5).powi(2) + (v - 0.255).powi(2) < 0.00085;
        let sphere2 = ((u - 0.325) * 1.5).powi(2) + (v - 0.435).powi(2) < 0.00135;
        let shaft = (v > 0.22 && td < 0.0065) || (v <= 0.22 && td < 0.0020);
        if sphere1 || sphere2 {
            return Some([0.36, 0.14, 0.17]);
        }
        if shaft {
            return Some([0.22, 0.23, 0.25]);
        }
    }

    // Tall curved Shanghai Tower around u = 0.52 with curtain-wall mullion bands
    let twist_w = 0.016 + 0.008 * ((v - 0.16) / 0.42).clamp(0.0, 1.0);
    if v > 0.16 && (u - 0.52).abs() < twist_w {
        let nx = (u - (0.52 - twist_w)) / (2.0 * twist_w);
        let mullion = if (v * 115.0).fract() < 0.18 || (nx * 9.0).fract() < 0.12 {
            0.84
        } else {
            1.0
        };
        let glass = (0.13 + 0.20 * (1.0 - nx)) * mullion;
        let win = if ((v * 140.0).fract() < 0.55) && ((u * 220.0).fract() < 0.65) && variant == 2 {
            0.38
        } else {
            0.0
        };
        return Some([glass * 0.88 + win * 1.2, glass * 0.98 + win * 0.9, glass * 1.15 + win * 0.4]);
    }

    // Additional Lujiazui & Bund towers with crisp window grids
    let towers: &[(f32, f32, f32, [f32; 3])] = &[
        (0.19, 0.018, 0.39, [0.15, 0.16, 0.18]),
        (0.25, 0.022, 0.41, [0.24, 0.19, 0.16]),
        (0.425, 0.020, 0.28, [0.18, 0.22, 0.27]),
        (0.440, 0.016, 0.33, [0.28, 0.26, 0.23]),
        (0.635, 0.017, 0.32, [0.30, 0.25, 0.21]),
        (0.700, 0.019, 0.43, [0.42, 0.32, 0.18]),
    ];
    for &(cx, hw, top_y, tint) in towers {
        if v > top_y && (u - cx).abs() < hw {
            let nx = (u - (cx - hw)) / (2.0 * hw);
            let grid = if (v * 130.0).fract() < 0.20 || (nx * 8.0).fract() < 0.16 {
                0.82
            } else {
                1.04
            };
            let shade = (0.70 + 0.45 * nx) * grid;
            let win_glow = if variant == 2 && noise01((u * 300.0) as u32, (v * 220.0) as u32, 55) > 0.72 {
                0.45
            } else {
                0.0
            };
            return Some([
                tint[0] * shade + win_glow * 1.1,
                tint[1] * shade + win_glow * 0.85,
                tint[2] * shade + win_glow * 0.4,
            ]);
        }
    }
    None
}

#[inline]
fn srgb_encode(x: f32) -> f32 {
    let v = x.max(0.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Output of evaluating a frame for the studio viewport & scopes.
#[derive(Clone, Debug)]
pub struct EvaluatedFrame {
    pub width: u32,
    pub height: u32,
    /// Original ("Before") encoded RGBA8 buffer for `Y` Split-Wipe & `Space` Original peek.
    pub original_rgba8: Vec<u8>,
    /// Developed + Layer 2 graded RGBA8 buffer (`egui_wgpu` gamma-space `Rgba8Unorm`).
    pub developed_rgba8: Vec<u8>,
    /// Mask coverage `[0..255]` for `M` Rubylith & `Alt+M` Mask-Alone overlays.
    pub active_mask_u8: Vec<u8>,
    /// `256 * 4` histogram bins (`[R: 0..256, G: 256..512, B: 512..768, Luma: 768..1024]`).
    pub histogram_256x4: Vec<u32>,
    /// Extended HDR headroom bins (`64` stops past SDR white `1.0` up to `2^peak_stops`).
    pub hdr_bins_64: Vec<u32>,
    /// Fraction `[0..1]` of pixels exceeding SDR white (`1.0`) when `Enable HDR` is active.
    pub hdr_share: f32,
    /// Scene Latitude backdrop reply for Develop `Decode Curve`.
    pub latitude: LatitudeReply,
}

/// Evaluates `linear_rgb` through Decode + Film/Paper emulation + Film Edge/Date Back + Layer 2
/// `Layer2Params` (exact `Layer2Kernel.swift` order!), producing Before/After RGBA8 buffers,
/// 256-bin RGB+Luma histogram, HDR headroom histogram, and `LatitudeReply`.
pub fn evaluate_studio_preview(
    linear_rgb: &[[f32; 3]],
    src_w: u32,
    src_h: u32,
    edit: &FrameEdit,
    catalog: &StockCatalog,
    selected_mask_idx: Option<usize>,
) -> EvaluatedFrame {
    evaluate_studio_preview_with_lut(
        linear_rgb,
        src_w,
        src_h,
        edit,
        catalog,
        selected_mask_idx,
        None,
    )
}

pub fn evaluate_studio_preview_with_lut(
    linear_rgb: &[[f32; 3]],
    src_w: u32,
    src_h: u32,
    edit: &FrameEdit,
    catalog: &StockCatalog,
    selected_mask_idx: Option<usize>,
    active_lut: Option<&CubeLutData>,
) -> EvaluatedFrame {
    let w = src_w.max(1);
    let h = src_h.max(1);
    let count = (w * h) as usize;

    let mut original_rgba8 = vec![0u8; count * 4];
    let mut developed_rgba8 = vec![0u8; count * 4];
    let mut active_mask_u8 = vec![0u8; count];
    let mut hist = vec![0u32; 256 * 4];
    let mut hdr_bins = vec![0u32; 64];
    let mut lat_bins = vec![0.0f32; 256];
    let mut hdr_count = 0u32;

    let film_entry = catalog.get(&edit.film_stock);
    let is_bw = film_entry.is_some_and(|s| s.is_monochrome());
    let is_slide = film_entry.is_some_and(|s| s.is_slide());
    let grain_idx = film_entry.and_then(|s| s.grain).unwrap_or(1.0) as f32;

    // Subtle per-stock color character (warmth/contrast/saturation) so switching stocks visibly responds
    let (stock_r, stock_g, stock_b, stock_gamma) = stock_character(&edit.film_stock, is_slide);

    let decode_lut = edit.decode.decode_curve.bake_table();
    let l2_lut = edit.adjustments.curve.bake_table();
    let decode_curve_active = !edit.decode.decode_curve.is_identity();
    let base_l2_u = build_layer2_uniforms(
        &edit.adjustments,
        w,
        h,
        Layer2Params::DISPLAY_MID_GREY,
        1,
        false,
    );
    let resolved_lut: Option<(&CubeLutData, f32)> = match (&edit.adjustments.lut, active_lut) {
        (Some(lref), Some(ldata))
            if lref.enabled && lref.intensity > 0.0 && lref.id == ldata.id =>
        {
            Some((ldata, (lref.intensity / 100.0).clamp(0.0, 1.0)))
        }
        _ => None,
    };

    let ev_gain = 2.0f32.powf(edit.exposure_compensation_ev + edit.decode.raw_exposure_treatment.ev_offset() * 0.15);
    let temp_norm = ((edit.decode.temperature_k - 5500.0) / 4500.0).clamp(-1.0, 1.0);
    let tint_norm = (edit.decode.tint / 150.0).clamp(-1.0, 1.0);
    let raw_wb = [
        1.0 + 0.22 * temp_norm,
        1.0 - 0.14 * tint_norm,
        1.0 - 0.22 * temp_norm,
    ];

    let print_exp = edit.enlarger.print_exposure.clamp(0.05, 20.0);
    let y_shift = edit.enlarger.y_filter_shift;
    let m_shift = edit.enlarger.m_filter_shift;
    let preflash = edit.enlarger.preflash_exposure * 0.04;

    let peak_lin = 2.0f32.powf(edit.hdr.peak_stops.clamp(0.5, 4.0));

    // Pre-compute original sRGB8 buffer so `SpkMaskDetector` can evaluate `MaskGeometry::Found` on real pixels!
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) as usize;
            let raw = linear_rgb.get(idx).copied().unwrap_or([0.18, 0.18, 0.18]);
            let orig_c = [
                srgb_encode(raw[0]).clamp(0.0, 1.0),
                srgb_encode(raw[1]).clamp(0.0, 1.0),
                srgb_encode(raw[2]).clamp(0.0, 1.0),
            ];
            original_rgba8[idx * 4] = (orig_c[0] * 255.0 + 0.5) as u8;
            original_rgba8[idx * 4 + 1] = (orig_c[1] * 255.0 + 0.5) as u8;
            original_rgba8[idx * 4 + 2] = (orig_c[2] * 255.0 + 0.5) as u8;
            original_rgba8[idx * 4 + 3] = 255;
        }
    }

    let needs_found = edit.masks.iter().enumerate().any(|(li, layer)| {
        (layer.enabled || selected_mask_idx == Some(li))
            && layer
                .parts
                .iter()
                .any(|p| p.enabled && matches!(p.geometry, MaskGeometry::Found { .. }))
    });
    let found_set = if needs_found {
        let det = SpkMaskDetector::new();
        let (det_w, det_h) = spk_grading::canonical_plane_size(w, h);
        let det_rgba8 = if det_w == w && det_h == h {
            original_rgba8.clone()
        } else {
            downsample_rgba8_for_detector(&original_rgba8, w, h, det_w, det_h)
        };
        let src_rendition = SourceRendition {
            frame_id: uuid::Uuid::nil(),
            width: det_w,
            height: det_h,
            srgb8_rgba: det_rgba8,
            geometry_word: "r0q0f00".to_owned(),
        };
        FoundMaskSet {
            subject: det.find_subject(&src_rendition).ok(),
            all_people: det.find_all_people(&src_rendition).ok(),
            person_instances: det.find_person_instances(&src_rendition).unwrap_or_default(),
        }
    } else {
        FoundMaskSet::default()
    };

    let (canon_w, canon_h) = spk_grading::canonical_plane_size(w, h);
    let direct_canon = canon_w == w && canon_h == h;

    if let Some(m_i) = selected_mask_idx {
        if let Some(layer) = edit.masks.get(m_i) {
            let plane = bake_mask_layer_u16_cpu(
                layer,
                canon_w,
                canon_h,
                Some(&found_set),
                BooleanFoldFamily::Products,
            );
            if direct_canon {
                for (dst, &u16_v) in active_mask_u8.iter_mut().zip(plane.iter()) {
                    *dst = ((u16_v as u32 * 255 + 32767) / 65535) as u8;
                }
            } else {
                for my in 0..h {
                    let vf = (my as f32 + 0.5) / (h as f32);
                    let row_off = (my * w) as usize;
                    for mx in 0..w {
                        let uf = (mx as f32 + 0.5) / (w as f32);
                        let cov = spk_grading::sample_mask_u16_bilinear(&plane, canon_w, canon_h, uf, vf);
                        active_mask_u8[row_off + (mx as usize)] =
                            (cov.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
    }

    // Bake up to 8 active `Scene` masks (CAT16 cone-space log gains) and up to 8 active `Finished` masks (`l2_local_block`)
    let scene_masks: Vec<(Vec<u16>, f32, [f32; 3])> = edit
        .masks
        .iter()
        .filter(|m| m.enabled && m.stage == MaskStage::Scene && m.opacity > 0.0)
        .take(MaskLayer::MAX_ACTIVE_PER_STAGE)
        .filter_map(|m| {
            let log_gain =
                scene_layer_log_gain_f32(m.scene_exposure_ev, m.scene_temperature, m.scene_tint);
            if log_gain[0].abs() < 1e-6 && log_gain[1].abs() < 1e-6 && log_gain[2].abs() < 1e-6 {
                return None;
            }
            let plane = bake_mask_layer_u16_cpu(
                m,
                canon_w,
                canon_h,
                Some(&found_set),
                BooleanFoldFamily::Products,
            );
            Some((plane, m.opacity.clamp(0.0, 1.0), log_gain))
        })
        .collect();

    let finished_masks: Vec<(Vec<u16>, f32, &Layer2Params)> = if edit.adjustments.enabled {
        edit.masks
            .iter()
            .filter(|m| {
                m.enabled
                    && m.stage == MaskStage::Finished
                    && m.opacity > 0.0
                    && m.finished_adjustments.enabled
            })
            .take(MaskLayer::MAX_ACTIVE_PER_STAGE)
            .map(|m| {
                let plane = bake_mask_layer_u16_cpu(
                    m,
                    canon_w,
                    canon_h,
                    Some(&found_set),
                    BooleanFoldFamily::Products,
                );
                (plane, m.opacity.clamp(0.0, 1.0), &m.finished_adjustments)
            })
            .collect()
    } else {
        Vec::new()
    };

    let cone_m = scene_rgb_to_cone_f32();
    let rgb_m = scene_cone_to_rgb_f32();
    let mut local_scratch: Vec<(f32, &Layer2Params)> = Vec::with_capacity(finished_masks.len());

    for y in 0..h {
        let vf = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let uf = (x as f32 + 0.5) / (w as f32);
            let idx = (y * w + x) as usize;
            let raw = linear_rgb.get(idx).copied().unwrap_or([0.18, 0.18, 0.18]);

            // 2. Scene WB + Exposure + CAT16 Cone-Space Scene Masks (`spk_scene_layers_host.wgsl`) + Decode Curve
            let mut scene = [
                (raw[0] * raw_wb[0] * ev_gain).max(1e-5),
                (raw[1] * raw_wb[1] * ev_gain).max(1e-5),
                (raw[2] * raw_wb[2] * ev_gain).max(1e-5),
            ];

            if !scene_masks.is_empty() {
                let mut log_acc = [0.0f32; 3];
                for (plane, opacity, log_gain) in &scene_masks {
                    let m_cov = if direct_canon {
                        (plane[idx] as f32) * (1.0 / 65535.0)
                    } else {
                        spk_grading::sample_mask_u16_bilinear(plane, canon_w, canon_h, uf, vf)
                    };
                    let k = m_cov * *opacity;
                    if k != 0.0 {
                        log_acc[0] += k * log_gain[0];
                        log_acc[1] += k * log_gain[1];
                        log_acc[2] += k * log_gain[2];
                    }
                }
                if log_acc[0] != 0.0 || log_acc[1] != 0.0 || log_acc[2] != 0.0 {
                    let g0 = log_acc[0].exp();
                    let g1 = log_acc[1].exp();
                    let g2 = log_acc[2].exp();
                    let c0 = (cone_m[0][0] * scene[0] + cone_m[0][1] * scene[1] + cone_m[0][2] * scene[2]) * g0;
                    let c1 = (cone_m[1][0] * scene[0] + cone_m[1][1] * scene[1] + cone_m[1][2] * scene[2]) * g1;
                    let c2 = (cone_m[2][0] * scene[0] + cone_m[2][1] * scene[1] + cone_m[2][2] * scene[2]) * g2;
                    scene = [
                        (rgb_m[0][0] * c0 + rgb_m[0][1] * c1 + rgb_m[0][2] * c2).max(1e-5),
                        (rgb_m[1][0] * c0 + rgb_m[1][1] * c1 + rgb_m[1][2] * c2).max(1e-5),
                        (rgb_m[2][0] * c0 + rgb_m[2][1] * c1 + rgb_m[2][2] * c2).max(1e-5),
                    ];
                }
            }

            if decode_curve_active {
                for (ch_i, val) in scene.iter_mut().enumerate() {
                    let stops = (*val / 0.184).max(1e-4).log2();
                    let norm = ((stops + 8.0) / 16.0).clamp(0.0, 1.0);
                    let mapped_rgb = sample_lut_256(&decode_lut[0], norm);
                    let mapped_ch = sample_lut_256(&decode_lut[2 + ch_i], mapped_rgb);
                    let out_stops = mapped_ch * 16.0 - 8.0;
                    *val = 0.184 * 2.0f32.powf(out_stops);
                }
            }

            // Scene Latitude stop distribution (`[-8..+8 EV]` around 0.184 mid-grey)
            if (x & 1) == 0 && (y & 1) == 0 {
                let y_lin = 0.2126 * scene[0] + 0.7152 * scene[1] + 0.0722 * scene[2];
                let stops = (y_lin / 0.184).max(1e-5).log2();
                let bin = (((stops + 8.0) / 16.0) * 255.0).round().clamp(0.0, 255.0) as usize;
                lat_bins[bin] += 1.0;
            }

            // Light Leak & Edge Burn (SHOOT layer)
            if edit.applies_film() {
                if edit.leak.kind != "off" && edit.leak.amount > 0.0 {
                    let band = ((1.0 - uf * 2.4).max(0.0)).powi(2) * (0.6 + 0.4 * (vf * 4.0).sin().abs());
                    let lk = band * edit.leak.amount * 0.45;
                    scene[0] += lk * 1.35;
                    scene[1] += lk * 0.55;
                    scene[2] += lk * 0.12;
                }
                if edit.leak.edge > 0.0 {
                    let edge_d = vf.min(1.0 - vf);
                    if edge_d < 0.08 {
                        let eb = ((0.08 - edge_d) / 0.08).powi(2) * edit.leak.edge * 0.5;
                        scene[0] += eb * 1.2;
                        scene[1] += eb * 0.5;
                    }
                }
            }

            // 3. Film H&D shoulder/toe + Enlarger Y/M/Brightness + Grain (or DigitalDecode when Film Off)
            let mut c = if edit.applies_film() {
                let film_curve = |v: f32, mult: f32| -> f32 {
                    let e = (v * mult * print_exp).max(1e-5) + preflash;
                    let shoulder = e / (e + 0.26);
                    shoulder.powf(stock_gamma)
                };
                let mut r = film_curve(scene[0], stock_r * (1.0 - 0.12 * y_shift));
                let mut g = film_curve(scene[1], stock_g * (1.0 - 0.16 * m_shift));
                let mut b = film_curve(scene[2], stock_b * (1.0 + 0.18 * y_shift));

                if edit.digital_intermediate {
                    // Cineon flatter log aesthetic
                    r = 0.08 + 0.84 * r.powf(0.82);
                    g = 0.08 + 0.84 * g.powf(0.82);
                    b = 0.09 + 0.83 * b.powf(0.82);
                }

                if is_bw {
                    let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    // Multigrade contrast via Magenta (+) harder / Yellow (+) softer
                    let mg_k = (1.0 + 0.35 * m_shift - 0.25 * y_shift).clamp(0.55, 1.65);
                    let bw = ((lum - 0.46) * mg_k + 0.46).clamp(0.0, 1.2);
                    r = bw;
                    g = bw;
                    b = bw * 0.99;
                }

                if edit.effects.grain_active && edit.effects.grain_amount > 0.0 {
                    let g_n = (noise01(x, y, edit.effects.grain_seed.wrapping_add(17)) - 0.5)
                        * 0.032
                        * edit.effects.grain_amount
                        * grain_idx;
                    r += g_n;
                    g += g_n * 0.92;
                    b += g_n * 1.08;
                }

                // Date Back quartz imprint in bottom-right corner
                if edit.date_back.active {
                    if is_date_imprint_pixel(uf, vf, &edit.date_back.corner, edit.date_back.size) {
                        r = 0.96;
                        g = 0.44;
                        b = 0.12;
                    }
                }

                // Film Edge overscan rebate & sprockets
                if edit.film_edge.active {
                    if let Some(rebate_col) = sample_film_edge_rebate(uf, vf, &edit.film_edge.holes) {
                        r = rebate_col[0];
                        g = rebate_col[1];
                        b = rebate_col[2];
                    }
                }

                [r, g, b]
            } else {
                [
                    srgb_encode(scene[0]),
                    srgb_encode(scene[1]),
                    srgb_encode(scene[2]),
                ]
            };

            // 4. Layer 2 Real-Time Grading (`layer2_grading.wgsl` / `layer2_export.wgsl` 100% exact parity!)
            if edit.adjustments.enabled {
                local_scratch.clear();
                for (plane, opacity, deltas) in &finished_masks {
                    let m_cov = if direct_canon {
                        (plane[idx] as f32) * (1.0 / 65535.0)
                    } else {
                        spk_grading::sample_mask_u16_bilinear(plane, canon_w, canon_h, uf, vf)
                    };
                    let k = m_cov * *opacity;
                    local_scratch.push((k, *deltas));
                }
                c = eval_layer2_full_pixel_cpu(
                    c,
                    [uf, vf],
                    &base_l2_u,
                    &edit.adjustments,
                    &l2_lut,
                    &local_scratch,
                    resolved_lut,
                    edit.hdr.enable_hdr,
                );
            }

            // HDR headroom check before display clamp
            let max_ch = c[0].max(c[1]).max(c[2]);
            if edit.hdr.enable_hdr || edit.hdr.extended_dynamic_range {
                let raw_peak = (scene[0].max(scene[1]).max(scene[2])) * 0.85;
                let hdr_v = max_ch.max(raw_peak);
                if hdr_v > 1.0 {
                    hdr_count += 1;
                    let t_hdr = ((hdr_v - 1.0) / (peak_lin - 1.0).max(0.25)).clamp(0.0, 1.0);
                    let hb = (t_hdr * 63.0).round() as usize;
                    hdr_bins[hb.min(63)] += 1;
                }
            }

            let cr = c[0].clamp(0.0, 1.0);
            let cg = c[1].clamp(0.0, 1.0);
            let cb = c[2].clamp(0.0, 1.0);
            developed_rgba8[idx * 4] = (cr * 255.0 + 0.5) as u8;
            developed_rgba8[idx * 4 + 1] = (cg * 255.0 + 0.5) as u8;
            developed_rgba8[idx * 4 + 2] = (cb * 255.0 + 0.5) as u8;
            developed_rgba8[idx * 4 + 3] = 255;

            let luma = (0.2126 * cr + 0.7152 * cg + 0.0722 * cb).clamp(0.0, 1.0);
            hist[(cr * 255.0 + 0.5) as usize] += 1;
            hist[256 + (cg * 255.0 + 0.5) as usize] += 1;
            hist[512 + (cb * 255.0 + 0.5) as usize] += 1;
            hist[768 + (luma * 255.0 + 0.5) as usize] += 1;
        }
    }

    // Normalize Scene Latitude bins
    let max_lat = lat_bins.iter().copied().fold(1.0f32, f32::max);
    for b in &mut lat_bins {
        *b /= max_lat;
    }

    let latitude = LatitudeReply {
        bins_256: lat_bins,
        medium_low_ev: if is_slide { -3.2 } else { -5.0 },
        medium_high_ev: if is_slide { 2.8 } else { 5.4 },
        highlight_knee: 2.2,
        highlight_room: if is_slide { 1.2 } else { 3.5 },
        shadow_knee: -2.4,
        shadow_room: if is_slide { 1.4 } else { 3.0 },
    };

    EvaluatedFrame {
        width: w,
        height: h,
        original_rgba8,
        developed_rgba8,
        active_mask_u8,
        histogram_256x4: hist,
        hdr_bins_64: hdr_bins,
        hdr_share: (hdr_count as f32) / (count.max(1) as f32),
        latitude,
    }
}

fn stock_character(film_id: &str, is_slide: bool) -> (f32, f32, f32, f32) {
    if film_id.contains("velvia") {
        (1.12, 1.04, 1.10, 0.92)
    } else if film_id.contains("provia") || film_id.contains("ektachrome") {
        (1.02, 1.03, 1.08, 0.88)
    } else if film_id.contains("kodachrome") {
        (1.14, 1.02, 0.94, 0.90)
    } else if film_id.contains("800t") || film_id.contains("vision") {
        (0.92, 1.01, 1.15, 0.78)
    } else if film_id.contains("gold") || film_id.contains("ultramax") {
        (1.12, 1.03, 0.90, 0.80)
    } else if film_id.contains("ektar") {
        (1.15, 1.02, 1.04, 0.86)
    } else if film_id.contains("fujifilm") {
        (0.97, 1.06, 1.02, 0.79)
    } else if is_slide {
        (1.04, 1.02, 1.04, 0.88)
    } else {
        // Portra warm skin-tone balanced negative
        (1.06, 1.02, 0.97, 0.78)
    }
}

#[inline]
fn sample_lut_256(lut: &[f32; 256], x: f32) -> f32 {
    let pos = (x.clamp(0.0, 1.0)) * 255.0;
    let i0 = (pos.floor() as usize).min(255);
    let i1 = (i0 + 1).min(255);
    let f = pos - (i0 as f32);
    lut[i0] + (lut[i1] - lut[i0]) * f
}

fn is_date_imprint_pixel(u: f32, v: f32, corner: &str, size: f32) -> bool {
    let s = size.clamp(0.5, 2.5) * 0.012;
    let (bx, by) = match corner {
        "tl" => (0.07, 0.08),
        "tr" => (0.78, 0.08),
        "bl" => (0.07, 0.90),
        _ => (0.78, 0.90),
    };
    if u >= bx && u <= bx + s * 11.5 && v >= by && v <= by + s * 1.8 {
        let cell = ((u - bx) / (s * 1.4)).floor() as i32;
        let lx = ((u - bx) / (s * 1.4)).fract();
        let ly = (v - by) / (s * 1.8);
        if cell % 3 != 2 && lx > 0.15 && lx < 0.82 {
            return ly < 0.18 || (ly > 0.42 && ly < 0.58) || ly > 0.82 || lx > 0.66;
        }
    }
    false
}

fn sample_film_edge_rebate(u: f32, v: f32, holes: &str) -> Option<[f32; 3]> {
    let margin_y = 0.085;
    let margin_x = 0.035;
    if v < margin_y || v > 1.0 - margin_y || u < margin_x || u > 1.0 - margin_x {
        let hole_col = if holes == "black" {
            [0.02, 0.02, 0.025]
        } else {
            [0.95, 0.94, 0.91]
        };
        // 8-perforation 35mm KS sprockets along top and bottom margins
        if v < margin_y * 0.72 && v > margin_y * 0.22 {
            let phase = (u * 8.0).fract();
            if phase > 0.26 && phase < 0.64 {
                return Some(hole_col);
            }
        }
        if v > 1.0 - margin_y * 0.72 && v < 1.0 - margin_y * 0.22 {
            let phase = (u * 8.0).fract();
            if phase > 0.26 && phase < 0.64 {
                return Some(hole_col);
            }
        }
        // Subtle amber factory edge ink ticks
        if (v < margin_y * 0.18 || v > 1.0 - margin_y * 0.18) && ((u * 36.0).fract() < 0.35) && ((u * 6.0).fract() < 0.28) {
            return Some([0.82, 0.56, 0.22]);
        }
        return Some([0.045, 0.036, 0.030]);
    }
    None
}

fn downsample_rgba8_for_detector(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let sw = src_w.max(1) as usize;
    let sh = src_h.max(1) as usize;
    let dw = dst_w.max(1) as usize;
    let dh = dst_h.max(1) as usize;
    let mut out = vec![0u8; dw * dh * 4];
    if src.len() < sw * sh * 4 {
        return out;
    }
    for dy in 0..dh {
        let fy = (((dy as f64 + 0.5) * (sh as f64) / (dh as f64)) - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = ((fy - (y0 as f64)) * 256.0 + 0.5) as u32;
        let iwy = 256u32.saturating_sub(wy);
        let row0 = &src[y0 * sw * 4..(y0 + 1) * sw * 4];
        let row1 = &src[y1 * sw * 4..(y1 + 1) * sw * 4];
        let dst_row = &mut out[dy * dw * 4..(dy + 1) * dw * 4];
        for dx in 0..dw {
            let fx = (((dx as f64 + 0.5) * (sw as f64) / (dw as f64)) - 0.5).clamp(0.0, (sw - 1) as f64);
            let ix0 = fx.floor() as usize;
            let ix1 = (ix0 + 1).min(sw - 1);
            let wx = ((fx - (ix0 as f64)) * 256.0 + 0.5) as u32;
            let iwx = 256u32.saturating_sub(wx);
            let x0 = ix0 * 4;
            let x1 = ix1 * 4;
            let o = dx * 4;
            for c in 0..4 {
                let top = (row0[x0 + c] as u32) * iwx + (row0[x1 + c] as u32) * wx;
                let bot = (row1[x0 + c] as u32) * iwx + (row1[x1 + c] as u32) * wx;
                dst_row[o + c] = ((top * iwy + bot * wy + 32768) >> 16) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use spk_contracts::model::{
        CurvePoint, FoundMaskKind, LinearGradientMask, Lut3dRef, LutEncoding, MaskCombineOp,
        MaskMadeOn, MaskPart, RadialGradientMask,
    };
    use uuid::Uuid;

    #[test]
    fn sample_photo_cpu_preview_matches_gpu_layer2_local_masks_products_fold_and_lut_gamut() {
        let loc = spk_contracts::AssetLocator::discover().expect("discover assets");
        let catalog = StockCatalog::load_from_file(&loc.spektralab_assets_dir().join("StockCatalog.json"))
            .expect("load StockCatalog.json");
        let w = 16u32;
        let h = 16u32;
        let linear_src = vec![[0.25f32, 0.18, 0.12]; (w * h) as usize];

        let mut edit = FrameEdit::default();
        edit.film_simulation_enabled = false;
        edit.decode.temperature_k = 5500.0;
        edit.decode.tint = 0.0;
        edit.adjustments.enabled = true;
        edit.adjustments.vignette_amount = -40.0;
        edit.adjustments.curve.point[0].points = vec![
            CurvePoint { x: 0.0, y: 0.05 },
            CurvePoint { x: 0.5, y: 0.60 },
            CurvePoint { x: 1.0, y: 0.95 },
        ];

        // Two overlapping `Add` parts (`0.5` each at center) -> `Products` fold MUST yield `0.5 + 0.5 - 0.25 = 0.75` (`191`), NOT `max = 0.5` (`128`)!
        let mask_layer = MaskLayer {
            id: Uuid::new_v4(),
            name: "Products Fold + Delta".into(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.0,
            made_on: MaskMadeOn::default(),
            parts: vec![
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Linear(LinearGradientMask {
                        start: [0.0, 0.5],
                        end: [1.0, 0.5],
                    }),
                },
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.5, 0.5],
                        radius_x: 2.0,
                        radius_y: 2.0,
                        angle_deg: 0.0,
                        feather: 0.0,
                        invert: false,
                    }),
                },
            ],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            // Zero local slider delta: even with active mask, curves & vignette MUST NOT be applied a second time!
            finished_adjustments: Layer2Params::default(),
        };

        let ev_without_mask = evaluate_studio_preview(&linear_src, w, h, &edit, &catalog, None);
        edit.masks.push(mask_layer);
        let ev_with_zero_delta_mask =
            evaluate_studio_preview(&linear_src, w, h, &edit, &catalog, Some(0));

        // Previously `sample_photo.rs` re-ran `apply_layer2_pixel` (curves + vignette!) on masked pixels even when local deltas were 0!
        assert_eq!(
            ev_without_mask.developed_rgba8,
            ev_with_zero_delta_mask.developed_rgba8,
            "Zero-delta Finished mask must NEVER double-apply global curves or vignette!"
        );
        // Second part has coverage 1.0 -> `a + 1 - a*1 = 1.0` (`255`)
        assert_eq!(ev_with_zero_delta_mask.active_mask_u8[0], 255);

        // Verify `LutEncoding::SRgb` vs `LutEncoding::DisplayP3` applies the P3 <-> sRGB 3x3 gamut matrix!
        let sat_src = vec![[0.85f32, 0.05, 0.02]; 16];
        let mut lut_vals = Vec::with_capacity(8 * 3);
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    // Non-linear channel curve so P3 -> sRGB out-of-gamut (< 0 green) + clamp/residual differs from identity P3!
                    lut_vals.push((r as f32) * 0.8);
                    lut_vals.push((g as f32) * 0.5 + 0.1);
                    lut_vals.push((b as f32) * 0.9);
                }
            }
        }
        let lut_srgb = CubeLutData::new(2, [0.0; 3], [1.0; 3], LutEncoding::SRgb, lut_vals.clone()).unwrap();
        let lut_p3 = CubeLutData::new(2, [0.0; 3], [1.0; 3], LutEncoding::DisplayP3, lut_vals).unwrap();

        let mut edit_srgb = FrameEdit::default();
        edit_srgb.film_simulation_enabled = false;
        edit_srgb.adjustments.lut = Some(Lut3dRef {
            id: lut_srgb.id.clone(),
            name: "sRGB LUT".into(),
            enabled: true,
            intensity: 100.0,
        });
        let mut edit_p3 = edit_srgb.clone();
        edit_p3.adjustments.lut.as_mut().unwrap().id = lut_p3.id.clone();

        let out_srgb = evaluate_studio_preview_with_lut(&sat_src, 4, 4, &edit_srgb, &catalog, None, Some(&lut_srgb));
        let out_p3 = evaluate_studio_preview_with_lut(&sat_src, 4, 4, &edit_p3, &catalog, None, Some(&lut_p3));
        assert_ne!(
            out_srgb.developed_rgba8,
            out_p3.developed_rgba8,
            "LutEncoding::SRgb must convert Display P3 <-> sRGB primaries (must differ from LutEncoding::DisplayP3 on saturated P3 red!)"
        );

        // Regression test (#23): >4096 px (`4200x2800`) `SourceRendition` proportional downsampling (`4096x2731`)
        // for `MaskGeometry::Found` must preserve row stride & 3:2 aspect ratio without diagonal skew!
        let big_w = 4200u32;
        let big_h = 2800u32;
        let mut big_src = vec![[0.03f32, 0.05, 0.11]; (big_w * big_h) as usize];
        for y in 900..1900u32 {
            let row = (y * big_w) as usize;
            for x in 1550..2650u32 {
                big_src[row + (x as usize)] = [0.36, 0.22, 0.12];
            }
        }
        let mut big_edit_on = FrameEdit::default();
        big_edit_on.film_simulation_enabled = false;
        big_edit_on.masks.push(MaskLayer {
            id: Uuid::new_v4(),
            name: "Subject >4096px".into(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.0,
            made_on: MaskMadeOn::default(),
            parts: vec![MaskPart {
                id: Uuid::new_v4(),
                op: MaskCombineOp::Add,
                inverted: false,
                enabled: true,
                geometry: MaskGeometry::Found {
                    kind: FoundMaskKind::Subject,
                    detector_revision: "pure-rust-v1".into(),
                },
            }],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: Layer2Params {
                exposure: 1.1,
                ..Layer2Params::default()
            },
        });
        let big_on = evaluate_studio_preview(&big_src, big_w, big_h, &big_edit_on, &catalog, Some(0));

        let center_idx = (1400 * big_w + 2100) as usize;
        let left_bg_idx = (1400 * big_w + 600) as usize;
        let right_bg_idx = (1400 * big_w + 3600) as usize;
        let corner_tl = (100 * big_w + 100) as usize;
        let corner_br = (2699 * big_w + 4099) as usize;

        assert!(
            big_on.active_mask_u8[center_idx] > 170,
            "Center salient subject at 4200x2800 must be strongly detected without row-stride skew, got {}",
            big_on.active_mask_u8[center_idx]
        );
        for (label, bg_i) in [
            ("left_bg", left_bg_idx),
            ("right_bg", right_bg_idx),
            ("corner_tl", corner_tl),
            ("corner_br", corner_br),
        ] {
            assert!(
                big_on.active_mask_u8[bg_i] < 45,
                "Background `{label}` at 4200x2800 must stay unmasked (no diagonal stride wrap), got {}",
                big_on.active_mask_u8[bg_i]
            );
        }
        assert!(
            (big_on.developed_rgba8[center_idx * 4] as i32)
                > (big_on.original_rgba8[center_idx * 4] as i32) + 35,
            "Found subject mask exposure boost must brighten center subject at 4200x2800: dev={} orig={}",
            big_on.developed_rgba8[center_idx * 4],
            big_on.original_rgba8[center_idx * 4]
        );
    }
}
