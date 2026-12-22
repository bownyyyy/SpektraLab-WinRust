//! Real-time Layer 2 GPU grading (`Layer2Kernel`), 8x `uint16` local finished masks (`Layer2Local`),
//! managed `.cube` 3D LUT step (`Layer2LUT`), and single-pass fused export (`Layer2Export`).

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use wgpu::CommandEncoder;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{
    ChannelMixer, ColourWheelValue, CubeLutData, Layer2Params, LutEncoding,
};
use spk_contracts::traits::{BakedMaskGpu, OutputTransformSetup};
use spk_contracts::SpkError;

pub const LAYER2_GRADING_WGSL: &str = include_str!("shaders/layer2_grading.wgsl");
pub const LAYER2_EXPORT_WGSL: &str = include_str!("shaders/layer2_export.wgsl");

const MASK_TEX_PACK_WGSL: &str = r#"
struct PackMeta {
    width: u32,
    height: u32,
    scale_to_u16: f32,
    _pad: u32,
};

@group(0) @binding(0) var src_f: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u_pk: PackMeta;
@group(0) @binding(2) var<storage, read_write> dst_packed: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn pack_float_tex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u_pk.width * u_pk.height;
    let word_idx = gid.x;
    let i0 = word_idx * 2u;
    if (i0 >= total) {
        return;
    }
    let c0 = vec2<i32>(i32(i0 % u_pk.width), i32(i0 / u_pk.width));
    let v0 = clamp(textureLoad(src_f, c0, 0).r, 0.0, 1.0);
    let q0 = u32(round(v0 * 65535.0)) & 0xFFFFu;
    var q1: u32 = 0u;
    let i1 = i0 + 1u;
    if (i1 < total) {
        let c1 = vec2<i32>(i32(i1 % u_pk.width), i32(i1 / u_pk.width));
        let v1 = clamp(textureLoad(src_f, c1, 0).r, 0.0, 1.0);
        q1 = u32(round(v1 * 65535.0)) & 0xFFFFu;
    }
    dst_packed[word_idx] = q0 | (q1 << 16u);
}
"#;

const MASK_UINT_TEX_PACK_WGSL: &str = r#"
struct PackUintMeta {
    width: u32,
    height: u32,
    is_8bit: u32,
    _pad: u32,
};

@group(0) @binding(0) var src_u: texture_2d<u32>;
@group(0) @binding(1) var<uniform> u_pk: PackUintMeta;
@group(0) @binding(2) var<storage, read_write> dst_packed: array<u32>;

@compute @workgroup_size(256, 1, 1)
fn pack_uint_tex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = u_pk.width * u_pk.height;
    let word_idx = gid.x;
    let i0 = word_idx * 2u;
    if (i0 >= total) {
        return;
    }
    let c0 = vec2<i32>(i32(i0 % u_pk.width), i32(i0 / u_pk.width));
    var r0 = textureLoad(src_u, c0, 0).r;
    if (u_pk.is_8bit != 0u) {
        r0 = min(r0, 255u) * 257u;
    } else {
        r0 = min(r0, 65535u);
    }
    var r1: u32 = 0u;
    let i1 = i0 + 1u;
    if (i1 < total) {
        let c1 = vec2<i32>(i32(i1 % u_pk.width), i32(i1 / u_pk.width));
        r1 = textureLoad(src_u, c1, 0).r;
        if (u_pk.is_8bit != 0u) {
            r1 = min(r1, 255u) * 257u;
        } else {
            r1 = min(r1, 65535u);
        }
    }
    dst_packed[word_idx] = (r0 & 0xFFFFu) | ((r1 & 0xFFFFu) << 16u);
}
"#;

/// Exact GPU uniform block mirroring `struct Layer2Uniforms` in `layer2_grading.wgsl` (`304` bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Layer2UniformsGpu {
    pub wb_exp: [f32; 4],
    pub cb_master_con: [f32; 4],
    pub cb_shad_bri: [f32; 4],
    pub cb_mid_sat: [f32; 4],
    pub cb_high_hi: [f32; 4],
    pub cb_lum: [f32; 4],
    pub tone_pts: [f32; 4],
    pub vig_mid_vib: [f32; 4],
    pub flags: [u32; 4],
    pub dims: [u32; 4],
    pub hsl_hue0: [f32; 4],
    pub hsl_hue1: [f32; 4],
    pub hsl_sat0: [f32; 4],
    pub hsl_sat1: [f32; 4],
    pub hsl_lum0: [f32; 4],
    pub hsl_lum1: [f32; 4],
    pub mix_r: [f32; 4],
    pub mix_g: [f32; 4],
    pub mix_b: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct L2LocalLayerGpu {
    pub d0: [f32; 4],
    pub d1: [f32; 4],
    pub d2: [f32; 4],
    pub meta: [u32; 4],
}

/// Exact 624-byte `Layer2LocalBlock` uniform mirroring `Layer2Local.swift:171`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Layer2LocalBlockGpu {
    pub m0: [f32; 4],
    pub m1: [f32; 4],
    pub m2: [f32; 4],
    pub base0: [f32; 4],
    pub base1: [f32; 4],
    pub base2: [f32; 4],
    pub header: [u32; 4],
    pub layers: [L2LocalLayerGpu; 8],
}

impl Default for Layer2LocalBlockGpu {
    fn default() -> Self {
        let mut s = Self::zeroed();
        s.m0 = [1.0, 0.0, 0.0, 0.0];
        s.m1 = [0.0, 1.0, 0.0, 0.0];
        s.m2 = [0.0, 0.0, 1.0, 0.0];
        s
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Layer2LutUniformsGpu {
    pub in_r: [f32; 4],
    pub in_g: [f32; 4],
    pub in_b: [f32; 4],
    pub out_r: [f32; 4],
    pub out_g: [f32; 4],
    pub out_b: [f32; 4],
    pub dmin: [f32; 4],
    pub dmax: [f32; 4],
    pub scale: [f32; 4],
    pub meta: [u32; 4],
    pub intensity_v: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct OutputTransformUniformsGpu {
    pub m_r0: [f32; 4],
    pub m_r1: [f32; 4],
    pub m_r2: [f32; 4],
    pub m2x_r0: [f32; 4],
    pub m2x_r1: [f32; 4],
    pub m2x_r2: [f32; 4],
    pub m2r_r0: [f32; 4],
    pub m2r_r1: [f32; 4],
    pub m2r_r2: [f32; 4],
    pub k0: [f32; 4],
    pub k1: [f32; 4],
    pub k2: [f32; 4],
    pub k3: [f32; 4],
    pub k4: [f32; 4],
    pub k5: [f32; 4],
    pub modes: [u32; 4],
    pub grid: [u32; 4],
}

impl OutputTransformUniformsGpu {
    pub fn from_setup(setup: &OutputTransformSetup, width: u32, direct: bool) -> Self {
        let m = &setup.matrix_3x3;
        let x = &setup.cam16_m2x;
        let r = &setup.cam16_m2r;
        let k = &setup.cam16_k;
        Self {
            m_r0: [m[0], m[1], m[2], 0.0],
            m_r1: [m[3], m[4], m[5], 0.0],
            m_r2: [m[6], m[7], m[8], 0.0],
            m2x_r0: [x[0], x[1], x[2], 0.0],
            m2x_r1: [x[3], x[4], x[5], 0.0],
            m2x_r2: [x[6], x[7], x[8], 0.0],
            m2r_r0: [r[0], r[1], r[2], 0.0],
            m2r_r1: [r[3], r[4], r[5], 0.0],
            m2r_r2: [r[6], r[7], r[8], 0.0],
            k0: [k[0], k[1], k[2], k[3]],
            k1: [k[4], k[5], k[6], k[7]],
            k2: [k[8], k[9], k[10], k[11]],
            k3: [k[12], k[13], k[14], k[15]],
            k4: [k[16], k[17], k[18], k[19]],
            k5: [k[20], k[21], 0.0, 0.0],
            modes: [
                setup.source_cctf_mode,
                setup.target_cctf_mode,
                u32::from(setup.cam16_active),
                u32::from(setup.cam16_lightness),
            ],
            grid: [setup.cmax_rows, setup.cmax_cols, width, u32::from(direct)],
        }
    }

    pub fn identity(cctf_mode: u32, width: u32, direct: bool) -> Self {
        Self {
            m_r0: [1.0, 0.0, 0.0, 0.0],
            m_r1: [0.0, 1.0, 0.0, 0.0],
            m_r2: [0.0, 0.0, 1.0, 0.0],
            m2x_r0: [1.0, 0.0, 0.0, 0.0],
            m2x_r1: [0.0, 1.0, 0.0, 0.0],
            m2x_r2: [0.0, 0.0, 1.0, 0.0],
            m2r_r0: [1.0, 0.0, 0.0, 0.0],
            m2r_r1: [0.0, 1.0, 0.0, 0.0],
            m2r_r2: [0.0, 0.0, 1.0, 0.0],
            k0: [0.0; 4],
            k1: [0.0; 4],
            k2: [0.0; 4],
            k3: [0.0; 4],
            k4: [0.0; 4],
            k5: [0.0; 4],
            modes: [cctf_mode, cctf_mode, 0, 0],
            grid: [0, 0, width, u32::from(direct)],
        }
    }
}

#[inline]
fn wheel_rgb_offset(z: ColourWheelValue) -> [f32; 3] {
    if z.saturation.abs() < 1e-6 {
        return [0.0, 0.0, 0.0];
    }
    let h = (z.hue_deg as f64) * std::f64::consts::PI / 180.0;
    let two_pi_3 = 2.0 * std::f64::consts::PI / 3.0;
    let s = (z.saturation.clamp(0.0, 100.0) / 100.0) * 0.25;
    [
        (h.cos() as f32) * s,
        ((h - two_pi_3).cos() as f32) * s,
        ((h + two_pi_3).cos() as f32) * s,
    ]
}

#[inline]
fn wheel_luma_offset(z: ColourWheelValue) -> f32 {
    (z.luma.clamp(-100.0, 100.0) / 100.0) * 0.25
}

#[inline]
fn is_mixer_neutral(m: &ChannelMixer) -> bool {
    (m.r_from_r - 100.0).abs() < 1e-5
        && m.r_from_g.abs() < 1e-5
        && m.r_from_b.abs() < 1e-5
        && m.g_from_r.abs() < 1e-5
        && (m.g_from_g - 100.0).abs() < 1e-5
        && m.g_from_b.abs() < 1e-5
        && m.b_from_r.abs() < 1e-5
        && m.b_from_g.abs() < 1e-5
        && (m.b_from_b - 100.0).abs() < 1e-5
}

#[inline]
pub fn is_hsl_neutral(edit: &Layer2Params) -> bool {
    edit.hsl.iter().all(|b| {
        b.hue.abs() < 1e-5 && b.saturation.abs() < 1e-5 && b.luminance.abs() < 1e-5
    })
}

/// Builds the exact GPU uniform block for [`Layer2Params`] (`Adjustments.swift:700-734`).
pub fn build_layer2_uniforms(
    raw_edit: &Layer2Params,
    width: u32,
    height: u32,
    mid_grey: f32,
    hist_stride: u32,
    write_hist: bool,
) -> Layer2UniformsGpu {
    let e = raw_edit.clamped();
    let wb = e.wb_gain();
    let exp_gain = if e.exposure == 0.0 {
        1.0
    } else {
        (2.0f64.powf(e.exposure as f64)) as f32
    };
    let cb_m = wheel_rgb_offset(e.wheels.master);
    let cb_s = wheel_rgb_offset(e.wheels.shadows);
    let cb_mid = wheel_rgb_offset(e.wheels.midtones);
    let cb_h = wheel_rgb_offset(e.wheels.highlights);
    let cb_lum = [
        wheel_luma_offset(e.wheels.master),
        wheel_luma_offset(e.wheels.shadows),
        wheel_luma_offset(e.wheels.midtones),
        wheel_luma_offset(e.wheels.highlights),
    ];

    let hsl_active = !is_hsl_neutral(&e);
    let mixer_active = !is_mixer_neutral(&e.channel_mixer);
    let curves_active = !e.curve.is_identity();

    let hue_k = (30.0 * std::f64::consts::PI / 180.0 / 100.0) as f32;
    let mut hsl_hue0 = [0.0f32; 4];
    let mut hsl_hue1 = [0.0f32; 4];
    let mut hsl_sat0 = [0.0f32; 4];
    let mut hsl_sat1 = [0.0f32; 4];
    let mut hsl_lum0 = [0.0f32; 4];
    let mut hsl_lum1 = [0.0f32; 4];
    if hsl_active {
        for i in 0..4 {
            hsl_hue0[i] = e.hsl[i].hue * hue_k;
            hsl_sat0[i] = e.hsl[i].saturation * 0.01;
            hsl_lum0[i] = e.hsl[i].luminance * 0.01;
            hsl_hue1[i] = e.hsl[i + 4].hue * hue_k;
            hsl_sat1[i] = e.hsl[i + 4].saturation * 0.01;
            hsl_lum1[i] = e.hsl[i + 4].luminance * 0.01;
        }
    }

    let (mix_r, mix_g, mix_b) = if mixer_active {
        let m = e.channel_mixer;
        (
            [m.r_from_r * 0.01, m.r_from_g * 0.01, m.r_from_b * 0.01, 0.0],
            [m.g_from_r * 0.01, m.g_from_g * 0.01, m.g_from_b * 0.01, 0.0],
            [m.b_from_r * 0.01, m.b_from_g * 0.01, m.b_from_b * 0.01, 0.0],
        )
    } else {
        (
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        )
    };

    Layer2UniformsGpu {
        wb_exp: [wb[0], wb[1], wb[2], exp_gain],
        cb_master_con: [cb_m[0], cb_m[1], cb_m[2], e.contrast / 100.0],
        cb_shad_bri: [cb_s[0], cb_s[1], cb_s[2], e.brightness / 100.0],
        cb_mid_sat: [cb_mid[0], cb_mid[1], cb_mid[2], 1.0 + e.saturation / 100.0],
        cb_high_hi: [cb_h[0], cb_h[1], cb_h[2], e.highlights / 100.0],
        cb_lum,
        tone_pts: [
            e.shadows / 100.0,
            e.shader_black_point(),
            e.shader_white_point(),
            e.vignette_amount / 100.0,
        ],
        vig_mid_vib: [
            e.vignette_midpoint / 100.0,
            mid_grey,
            e.vibrance / 100.0,
            0.0,
        ],
        flags: [
            u32::from(curves_active),
            u32::from(e.enabled),
            u32::from(hsl_active),
            u32::from(mixer_active),
        ],
        dims: [width, height, hist_stride.max(1), u32::from(write_hist)],
        hsl_hue0,
        hsl_hue1,
        hsl_sat0,
        hsl_sat1,
        hsl_lum0,
        hsl_lum1,
        mix_r,
        mix_g,
        mix_b,
    }
}

/// Computes `RGB -> XYZ` 3x3 row-major matrix in `f64` from chromaticities (`Layer2LUT.swift:60-72`).
fn primaries_to_xyz(r: [f64; 2], g: [f64; 2], b: [f64; 2], w: [f64; 2]) -> [[f64; 3]; 3] {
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
    let inv = inv3x3(m);
    let s = mat3_vec(inv, cw);
    [
        [m[0][0] * s[0], m[0][1] * s[1], m[0][2] * s[2]],
        [m[1][0] * s[0], m[1][1] * s[1], m[1][2] * s[2]],
        [m[2][0] * s[0], m[2][1] * s[1], m[2][2] * s[2]],
    ]
}

pub(crate) fn inv3x3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = if det.abs() > 1e-18 { 1.0 / det } else { 0.0 };
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

pub(crate) fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

pub(crate) fn mat3_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Builds `Layer2LutUniformsGpu` for `CubeLutData` (`Layer2LUT.swift:83-102`).
pub fn build_layer2_lut_uniforms(lut: &CubeLutData, intensity_0_to_1: f32) -> Layer2LutUniformsGpu {
    let d65 = [0.3127, 0.3290];
    let p3 = primaries_to_xyz([0.680, 0.320], [0.265, 0.690], [0.150, 0.060], d65);
    let rec709 = primaries_to_xyz([0.640, 0.330], [0.300, 0.600], [0.150, 0.060], d65);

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
            mat3_mul(inv3x3(rec709), p3),
            mat3_mul(inv3x3(p3), rec709),
        ),
        LutEncoding::Rec709 => (
            1u32,
            1u32,
            mat3_mul(inv3x3(rec709), p3),
            mat3_mul(inv3x3(p3), rec709),
        ),
    };

    let top = (lut.size.saturating_sub(1)) as f32;
    let dmin = lut.domain_min;
    let dmax = lut.domain_max;
    Layer2LutUniformsGpu {
        in_r: [into[0][0] as f32, into[0][1] as f32, into[0][2] as f32, 0.0],
        in_g: [into[1][0] as f32, into[1][1] as f32, into[1][2] as f32, 0.0],
        in_b: [into[2][0] as f32, into[2][1] as f32, into[2][2] as f32, 0.0],
        out_r: [back[0][0] as f32, back[0][1] as f32, back[0][2] as f32, 0.0],
        out_g: [back[1][0] as f32, back[1][1] as f32, back[1][2] as f32, 0.0],
        out_b: [back[2][0] as f32, back[2][1] as f32, back[2][2] as f32, 0.0],
        dmin: [dmin[0], dmin[1], dmin[2], 0.0],
        dmax: [dmax[0], dmax[1], dmax[2], 0.0],
        scale: [
            top / (dmax[0] - dmin[0]),
            top / (dmax[1] - dmin[1]),
            top / (dmax[2] - dmin[2]),
            0.0,
        ],
        meta: [lut.size, convert, curve, 0],
        intensity_v: [intensity_0_to_1.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
    }
}

/// Exact CPU reference evaluator of `l2Apply` (`Layer2Kernel.swift:121-267`) for golden parity tests
/// and neutral eyedropper WB solving.
pub fn eval_layer2_pixel_cpu(c_in: [f32; 3], uv: [f32; 2], edit: &Layer2Params) -> [f32; 3] {
    if !edit.enabled {
        return c_in;
    }
    let u = build_layer2_uniforms(edit, 1, 1, Layer2Params::DISPLAY_MID_GREY, 1, false);
    let curves = edit.curve.bake_table();
    eval_layer2_with_uniforms_cpu(c_in, uv, &u, &curves)
}

pub fn eval_layer2_with_uniforms_cpu(
    c_in: [f32; 3],
    uv: [f32; 2],
    u: &Layer2UniformsGpu,
    curves: &[[f32; 256]; 5],
) -> [f32; 3] {
    if u.flags[1] == 0 {
        return c_in;
    }
    let spow = |x: f32, p: f32| -> f32 {
        if x <= 0.0 {
            0.0
        } else {
            x.powf(p)
        }
    };
    let luma = |c: [f32; 3]| -> f32 { 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] };
    let tone_pos = |l: f32, mid: f32| -> f32 {
        let mut m = mid.clamp(0.0, 1.0);
        if m <= 0.0 || m >= 1.0 {
            m = 0.5;
        }
        if l <= m {
            0.5 * l / m
        } else {
            0.5 + 0.5 * (l - m) / (1.0 - m)
        }
    };
    let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
        let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };

    let mid_grey = u.vig_mid_vib[1];
    let mut c = [
        c_in[0] * u.wb_exp[0],
        c_in[1] * u.wb_exp[1],
        c_in[2] * u.wb_exp[2],
    ];

    let exp_gain = u.wb_exp[3];
    if exp_gain != 1.0 {
        for ch in &mut c {
            let lin = spow((*ch).max(0.0), 2.2) * exp_gain;
            *ch = spow(lin, 1.0 / 2.2);
        }
    }
    let contrast = u.cb_master_con[3];
    if contrast != 0.0 {
        let k = 1.0 + contrast * 1.2;
        for ch in &mut c {
            *ch = (*ch - mid_grey) * k + mid_grey;
        }
    }
    let brightness = u.cb_shad_bri[3];
    if brightness != 0.0 {
        let p = 1.0 / (1.0 + brightness * 0.8);
        for ch in &mut c {
            *ch = spow((*ch).max(0.0), p);
        }
    }

    let mut l = tone_pos(luma(c), mid_grey);
    let shadows = u.tone_pts[0];
    if shadows != 0.0 {
        let w = (1.0 - l) * (1.0 - l);
        for ch in &mut c {
            *ch += shadows * 0.25 * w * (1.0 - *ch);
        }
    }
    let highlights = u.cb_high_hi[3];
    if highlights != 0.0 {
        let w = l * l;
        for ch in &mut c {
            let span = if highlights > 0.0 { 1.0 - *ch } else { *ch };
            *ch += highlights * 0.25 * w * span;
        }
    }

    let bp = u.tone_pts[1];
    let wp = u.tone_pts[2];
    let denom = (1.0 - bp - wp).max(0.05);
    for ch in &mut c {
        *ch = (*ch - bp) / denom;
    }

    // 5. Saturation FIRST
    l = luma(c);
    let sat = u.cb_mid_sat[3];
    if sat != 1.0 {
        for ch in &mut c {
            *ch = l + (*ch - l) * sat;
        }
    }

    // 5b. Vibrance SECOND
    let mut moved = false;
    let vib = u.vig_mid_vib[2];
    if vib != 0.0 {
        let mx = c[0].max(c[1]).max(c[2]);
        let mn = c[0].min(c[1]).min(c[2]);
        let psat = if mx > 1e-4 {
            ((mx - mn) / mx).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lv = luma(c);
        let k = (1.0 + vib * (1.0 - psat)).max(0.0);
        for ch in &mut c {
            *ch = lv + (*ch - lv) * k;
        }
        moved = true;
    }

    // 5c. Opponent HSL
    if u.flags[2] != 0 {
        let lh = luma(c);
        let d = [c[0] - lh, c[1] - lh, c[2] - lh];
        let px = d[0] - 0.5 * (d[1] + d[2]);
        let py = 0.8660254 * (d[1] - d[2]);
        let chroma = (px * px + py * py).sqrt();
        if chroma >= 1e-6 {
            let mut h = py.atan2(px) * 57.29577951;
            if h < 0.0 {
                h += 360.0;
            }
            let centres = [0.0f32, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0, 360.0];
            let hue = [
                u.hsl_hue0[0], u.hsl_hue0[1], u.hsl_hue0[2], u.hsl_hue0[3],
                u.hsl_hue1[0], u.hsl_hue1[1], u.hsl_hue1[2], u.hsl_hue1[3],
            ];
            let hs = [
                u.hsl_sat0[0], u.hsl_sat0[1], u.hsl_sat0[2], u.hsl_sat0[3],
                u.hsl_sat1[0], u.hsl_sat1[1], u.hsl_sat1[2], u.hsl_sat1[3],
            ];
            let hl = [
                u.hsl_lum0[0], u.hsl_lum0[1], u.hsl_lum0[2], u.hsl_lum0[3],
                u.hsl_lum1[0], u.hsl_lum1[1], u.hsl_lum1[2], u.hsl_lum1[3],
            ];
            let mut idx = 0usize;
            while idx < 7 && h >= centres[idx + 1] {
                idx += 1;
            }
            let j = (idx + 1) % 8;
            let mut t = ((h - centres[idx]) / (centres[idx + 1] - centres[idx])).clamp(0.0, 1.0);
            t = t * t * (3.0 - 2.0 * t);
            let turn = hue[idx] + (hue[j] - hue[idx]) * t;
            let scale = (1.0 + hs[idx] + (hs[j] - hs[idx]) * t).max(0.0);
            let lift = hl[idx] + (hl[j] - hl[idx]) * t;
            let (sn, cs) = turn.sin_cos();
            let qx = (px * cs - py * sn) * scale;
            let qy = (px * sn + py * cs) * scale;
            let q = qy / 0.8660254;
            let s = -2.0 * 0.2126 * qx - (0.7152 - 0.0722) * q;
            let l_factor = 1.0 + 0.5 * lift * smoothstep(0.0, 0.2, chroma);
            c = [
                (lh + qx + 0.5 * s) * l_factor,
                (lh + 0.5 * (s + q)) * l_factor,
                (lh + 0.5 * (s - q)) * l_factor,
            ];
        }
        moved = true;
    }

    // 5d. Channel Mixer
    if u.flags[3] != 0 {
        let nr = u.mix_r[0] * c[0] + u.mix_r[1] * c[1] + u.mix_r[2] * c[2];
        let ng = u.mix_g[0] * c[0] + u.mix_g[1] * c[1] + u.mix_g[2] * c[2];
        let nb = u.mix_b[0] * c[0] + u.mix_b[1] * c[1] + u.mix_b[2] * c[2];
        c = [nr, ng, nb];
        moved = true;
    }
    if moved {
        l = luma(c);
    }

    // 6. Colour Balance
    let has_cb = u.cb_master_con[..3].iter().any(|&v| v != 0.0)
        || u.cb_shad_bri[..3].iter().any(|&v| v != 0.0)
        || u.cb_mid_sat[..3].iter().any(|&v| v != 0.0)
        || u.cb_high_hi[..3].iter().any(|&v| v != 0.0)
        || u.cb_lum.iter().any(|&v| v != 0.0);
    if has_cb {
        let ls = tone_pos(l, mid_grey).clamp(0.0, 1.0);
        let ws = (1.0 - ls) * (1.0 - ls);
        let wh = ls * ls;
        let wm = (1.0 - ws - wh).max(0.0);
        let lum_gain =
            1.0 + u.cb_lum[0] + u.cb_lum[1] * ws + u.cb_lum[2] * wm + u.cb_lum[3] * wh;
        for ch in 0..3 {
            c[ch] += u.cb_master_con[ch]
                + u.cb_shad_bri[ch] * ws
                + u.cb_mid_sat[ch] * wm
                + u.cb_high_hi[ch] * wh;
            c[ch] *= lum_gain;
        }
    }

    // 7. Curves
    if u.flags[0] != 0 {
        let sample = |row: usize, x: f32| -> f32 {
            let v = x.clamp(0.0, 1.0) * 255.0;
            let i = (v as usize).min(254);
            let f = v - (i as f32);
            curves[row][i] + (curves[row][i + 1] - curves[row][i]) * f
        };
        for ch in &mut c {
            *ch = ch.clamp(0.0, 1.0);
        }
        let ly = luma(c);
        let ly2 = sample(1, ly);
        let ratio = if ly > 1e-4 { ly2 / ly } else { 1.0 };
        for ch in &mut c {
            *ch = (*ch * ratio).clamp(0.0, 1.0);
        }
        c = [sample(0, c[0]), sample(0, c[1]), sample(0, c[2])];
        c = [sample(2, c[0]), sample(3, c[1]), sample(4, c[2])];
    }

    // 8. Vignette
    let vig_amt = u.tone_pts[3];
    if vig_amt != 0.0 {
        let dx = (uv[0] - 0.5) * 2.0;
        let dy = (uv[1] - 0.5) * 2.0;
        let d = (dx * dx + dy * dy).sqrt();
        let fall = smoothstep(u.vig_mid_vib[0].clamp(0.0, 1.0) * 1.2, 1.5, d);
        let scale = 1.0 + vig_amt * fall * 0.9;
        for ch in &mut c {
            *ch *= scale;
        }
    }
    c
}

/// CPU reference evaluator of `l2LutApply` (`Layer2LUT.swift:116-135`), preserving out-of-domain residual.
pub fn eval_layer2_lut_cpu(c_in: [f32; 3], lut: &CubeLutData, intensity_0_to_1: f32) -> [f32; 3] {
    let u = build_layer2_lut_uniforms(lut, intensity_0_to_1);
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
    let dot3 = |r: [f32; 4], v: [f32; 3]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];

    let mut e = c;
    let convert = u.meta[1];
    let curve = u.meta[2];
    let n = u.meta[0] as usize;
    if convert != 0 {
        let lin = [decode(c[0], 0), decode(c[1], 0), decode(c[2], 0)];
        let t = [dot3(u.in_r, lin), dot3(u.in_g, lin), dot3(u.in_b, lin)];
        e = [encode(t[0], curve), encode(t[1], curve), encode(t[2], curve)];
    }

    let k = [
        e[0].clamp(u.dmin[0], u.dmax[0]),
        e[1].clamp(u.dmin[1], u.dmax[1]),
        e[2].clamp(u.dmin[2], u.dmax[2]),
    ];
    let top = (n - 1) as f32;
    let p = [
        ((k[0] - u.dmin[0]) * u.scale[0]).clamp(0.0, top),
        ((k[1] - u.dmin[1]) * u.scale[1]).clamp(0.0, top),
        ((k[2] - u.dmin[2]) * u.scale[2]).clamp(0.0, top),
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
    if convert != 0 {
        let lin = [decode(o[0], curve), decode(o[1], curve), decode(o[2], curve)];
        let t = [dot3(u.out_r, lin), dot3(u.out_g, lin), dot3(u.out_b, lin)];
        o = [encode(t[0], 0), encode(t[1], 0), encode(t[2], 0)];
    }
    let w = u.intensity_v[0];
    if w >= 1.0 {
        o
    } else {
        [c[0] + (o[0] - c[0]) * w, c[1] + (o[1] - c[1]) * w, c[2] + (o[2] - c[2]) * w]
    }
}

/// Evaluates `l2_local_block` (`layer2_grading.wgsl:335-378` & `layer2_export.wgsl`) on the CPU,
/// accumulating up to 8 active local mask slider deltas (`k = mask_norm * opacity`) onto `base_u`.
pub fn eval_layer2_local_uniforms_cpu(
    base_u: &Layer2UniformsGpu,
    base_edit: &Layer2Params,
    local_weights_and_deltas: &[(f32, &Layer2Params)],
) -> Layer2UniformsGpu {
    let mut v = *base_u;
    if v.flags[1] == 0 || local_weights_and_deltas.is_empty() {
        return v;
    }

    let e = base_edit.clamped();
    let base0 = [e.exposure, e.contrast, e.brightness, e.highlights];
    let base1 = [e.shadows, -e.blacks, e.whites, e.saturation];
    let base2 = [e.vibrance, e.temperature, e.tint];

    let mut acc0 = [0.0f32; 4];
    let mut acc1 = [0.0f32; 4];
    let mut acc2 = [0.0f32; 3];

    let mut used = 0usize;
    for &(k, raw_delta) in local_weights_and_deltas {
        if !raw_delta.enabled {
            continue;
        }
        let d = raw_delta.clamped();
        let d0 = [d.exposure, d.contrast, d.brightness, d.highlights];
        let d1 = [d.shadows, -d.blacks, d.whites, d.saturation];
        let d2 = [d.vibrance, d.temperature, d.tint];
        let all_zero = d0.iter().all(|&x| x.abs() < 1e-6)
            && d1.iter().all(|&x| x.abs() < 1e-6)
            && d2.iter().all(|&x| x.abs() < 1e-6);
        if all_zero {
            continue;
        }
        used += 1;
        if k != 0.0 {
            for i in 0..4 {
                acc0[i] += k * d0[i];
                acc1[i] += k * d1[i];
            }
            for i in 0..3 {
                acc2[i] += k * d2[i];
            }
        }
        if used >= 8 {
            break;
        }
    }

    if acc0[0] != 0.0 {
        v.wb_exp[3] = 2.0f32.powf(base0[0] + acc0[0]);
    }
    if acc0[1] != 0.0 {
        v.cb_master_con[3] = (base0[1] + acc0[1]) / 100.0;
    }
    if acc0[2] != 0.0 {
        v.cb_shad_bri[3] = (base0[2] + acc0[2]) / 100.0;
    }
    if acc0[3] != 0.0 {
        v.cb_high_hi[3] = (base0[3] + acc0[3]) / 100.0;
    }
    if acc1[0] != 0.0 {
        v.tone_pts[0] = (base1[0] + acc1[0]) / 100.0;
    }
    if acc1[1] != 0.0 {
        v.tone_pts[1] = (base1[1] + acc1[1]) / 100.0;
    }
    if acc1[2] != 0.0 {
        v.tone_pts[2] = (base1[2] + acc1[2]) / 100.0;
    }
    if acc1[3] != 0.0 {
        v.cb_mid_sat[3] = 1.0 + (base1[3] + acc1[3]) / 100.0;
    }
    if acc2[0] != 0.0 {
        v.vig_mid_vib[2] = (base2[0] + acc2[0]) / 100.0;
    }
    if acc2[1] != 0.0 || acc2[2] != 0.0 {
        let tt = (base2[1] + acc2[1]) / 100.0;
        let g = (base2[2] + acc2[2]) / 100.0;
        v.wb_exp = [1.0 + 0.18 * tt, 1.0 - 0.12 * g, 1.0 - 0.18 * tt, v.wb_exp[3]];
    }
    v
}

/// Evaluates the complete Layer 2 pipeline (`l2_local_block` -> `l2_tone` -> `HSL` -> `ChannelMixer`
/// -> `ColourWheels` -> `5x256 Curves` -> `Vignette` -> optional `.cube` 3D LUT with Display P3 <-> sRGB/Rec.709
/// conversion and super-white residual, bypassed when `hdr_active` is true) identically to `layer2_grading.wgsl`.
#[allow(clippy::too_many_arguments)]
pub fn eval_layer2_full_pixel_cpu(
    c_in: [f32; 3],
    uv: [f32; 2],
    base_u: &Layer2UniformsGpu,
    base_edit: &Layer2Params,
    curves: &[[f32; 256]; 5],
    local_weights_and_deltas: &[(f32, &Layer2Params)],
    active_lut: Option<(&CubeLutData, f32)>,
    hdr_active: bool,
) -> [f32; 3] {
    if base_u.flags[1] == 0 {
        return c_in;
    }
    let u = if local_weights_and_deltas.is_empty() {
        *base_u
    } else {
        eval_layer2_local_uniforms_cpu(base_u, base_edit, local_weights_and_deltas)
    };
    let mut out = eval_layer2_with_uniforms_cpu(c_in, uv, &u, curves);
    if !hdr_active {
        if let Some((lut, intensity_0_to_1)) = active_lut {
            if intensity_0_to_1 > 0.0 {
                out = eval_layer2_lut_cpu(out, lut, intensity_0_to_1);
            }
        }
    }
    out
}

/// Solves `(temperature, tint)` in `-100..=+100` so that the clicked Display P3 RGB becomes neutral (`R = G = B`).
pub fn solve_neutral_wb_offset(picked_p3_rgb: [f32; 3]) -> (f32, f32) {
    let r = picked_p3_rgb[0].max(1e-4);
    let g = picked_p3_rgb[1].max(1e-4);
    let b = picked_p3_rgb[2].max(1e-4);
    // Solve (1 + 0.18 * t) * r = (1 - 0.18 * t) * b  =>  t = (b - r) / (0.18 * (r + b))
    let t = ((b - r) / (0.18 * (r + b))).clamp(-1.0, 1.0);
    let neutral_rb = r * (1.0 + 0.18 * t);
    // Solve (1 - 0.12 * g_off) * g = neutral_rb  =>  g_off = (1 - neutral_rb / g) / 0.12
    let g_off = ((1.0 - neutral_rb / g) / 0.12).clamp(-1.0, 1.0);
    (t * 100.0, g_off * 100.0)
}

/// Packed `uint16` GPU buffer registry shared between `MaskBaker`, `Layer2Kernel`, and `SceneLayerHost`.
#[derive(Clone, Debug)]
pub struct CachedMaskPlaneGpu {
    pub buffer: Arc<wgpu::Buffer>,
    pub width: u32,
    pub height: u32,
    pub u32_words: u32,
}

#[derive(Debug, Default)]
pub struct MaskPlaneRegistry {
    planes: Mutex<HashMap<String, (CachedMaskPlaneGpu, u64)>>,
    tick: Mutex<u64>,
}

impl MaskPlaneRegistry {
    pub const MAX_CACHED: usize = 32;

    pub fn get(&self, stamp: &str) -> Option<CachedMaskPlaneGpu> {
        let mut t = self.tick.lock();
        *t += 1;
        let now = *t;
        let mut map = self.planes.lock();
        if let Some(entry) = map.get_mut(stamp) {
            entry.1 = now;
            return Some(entry.0.clone());
        }
        None
    }

    pub fn insert(&self, stamp: String, plane: CachedMaskPlaneGpu) {
        if stamp.is_empty() {
            return;
        }
        let mut t = self.tick.lock();
        *t += 1;
        let now = *t;
        let mut map = self.planes.lock();
        map.insert(stamp, (plane, now));
        while map.len() > Self::MAX_CACHED {
            if let Some(oldest_key) = map
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| k.clone())
            {
                map.remove(&oldest_key);
            } else {
                break;
            }
        }
    }

    pub fn clear(&self) {
        self.planes.lock().clear();
    }
}

/// Diagnostic counters mirroring `Layer2LUT.Counts` (`Layer2LUT.swift:139`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LutDispatchCounts {
    pub lut_variants_compiled: u32,
    pub lut_tables_uploaded: u32,
    pub lut_passes_bound: u32,
}

struct LutGpuEntry {
    buffer: Arc<wgpu::Buffer>,
    last_used: u64,
}

struct PooledViewportTex {
    texture: Arc<wgpu::Texture>,
    view: Arc<wgpu::TextureView>,
    width: u32,
    height: u32,
}

struct Layer2Pipelines {
    bgl_main: wgpu::BindGroupLayout,
    bgl_lut: wgpu::BindGroupLayout,
    shader: wgpu::ShaderModule,
    p_global: wgpu::ComputePipeline,
    p_local: wgpu::ComputePipeline,
    p_global_lut: Option<wgpu::ComputePipeline>,
    p_local_lut: Option<wgpu::ComputePipeline>,

    // Export pipelines
    export_bgl_main: wgpu::BindGroupLayout,
    export_shader: wgpu::ShaderModule,
    p_exp_16: wgpu::ComputePipeline,
    p_exp_8: wgpu::ComputePipeline,
    p_exp_16_local: wgpu::ComputePipeline,
    p_exp_8_local: wgpu::ComputePipeline,
    p_exp_16_lut: Option<wgpu::ComputePipeline>,
    p_exp_8_lut: Option<wgpu::ComputePipeline>,
    p_exp_16_local_lut: Option<wgpu::ComputePipeline>,
    p_exp_8_local_lut: Option<wgpu::ComputePipeline>,

    // Arbitrary GpuImageHandle -> packed uint16 mask converters
    pack_float_bgl: wgpu::BindGroupLayout,
    pack_float_pipe: wgpu::ComputePipeline,
    pack_uint_bgl: wgpu::BindGroupLayout,
    pack_uint_pipe: wgpu::ComputePipeline,

    // Reusable dynamic buffers for zero-allocation QHD scrubbing
    uniform_buf: wgpu::Buffer,
    curves_buf: wgpu::Buffer,
    local_buf: wgpu::Buffer,
    lut_uniform_buf: wgpu::Buffer,
    hist_buf: wgpu::Buffer,
    hist_readback_buf: wgpu::Buffer,
    dummy_mask_buf: wgpu::Buffer,
    atlas_buf: Option<(wgpu::Buffer, u64)>,
    pool: Vec<PooledViewportTex>,
    lut_cache: HashMap<String, LutGpuEntry>,
    lut_tick: u64,
    lut_counts: LutDispatchCounts,
}

/// Production Layer 2 GPU kernel, local-mask compositor, 3D LUT engine, and fused exporter.
pub struct Layer2Kernel {
    state: Mutex<Option<Layer2Pipelines>>,
    pub mask_registry: Arc<MaskPlaneRegistry>,
}

impl std::fmt::Debug for Layer2Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layer2Kernel").finish()
    }
}

impl Default for Layer2Kernel {
    fn default() -> Self {
        Self::new(Arc::new(MaskPlaneRegistry::default()))
    }
}

impl Layer2Kernel {
    pub const MAX_LUT_CACHE: usize = 16;

    pub fn new(mask_registry: Arc<MaskPlaneRegistry>) -> Self {
        Self {
            state: Mutex::new(None),
            mask_registry,
        }
    }

    pub fn lut_counts(&self) -> LutDispatchCounts {
        self.state
            .lock()
            .as_ref()
            .map(|s| s.lut_counts)
            .unwrap_or_default()
    }

    pub fn trim_caches(&self) {
        self.mask_registry.clear();
        if let Some(st) = self.state.lock().as_mut() {
            st.lut_cache.clear();
            st.pool.retain(|p| Arc::strong_count(&p.texture) > 1);
            st.atlas_buf = None;
        }
    }

    fn init_pipelines(device: &wgpu::Device) -> Layer2Pipelines {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-layer2-grading-wgsl"),
            source: wgpu::ShaderSource::Wgsl(LAYER2_GRADING_WGSL.into()),
        });

        let bgl_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-layer2-bgl-main"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let bgl_lut = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-layer2-bgl-lut"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl_no_lut = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-layer2-pl-nolut"),
            bind_group_layouts: &[Some(&bgl_main)],
            immediate_size: 0,
        });

        let p_global = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-layer2-global"),
            layout: Some(&pl_no_lut),
            module: &shader,
            entry_point: Some("spk_layer2"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_local = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-layer2-local"),
            layout: Some(&pl_no_lut),
            module: &shader,
            entry_point: Some("spk_layer2_local"),
            compilation_options: Default::default(),
            cache: None,
        });

        // Export layout & pipelines
        let export_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-layer2-export-wgsl"),
            source: wgpu::ShaderSource::Wgsl(LAYER2_EXPORT_WGSL.into()),
        });
        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_ro_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let export_bgl_main = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-layer2-export-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1),
                storage_ro_entry(2),
                uniform_entry(3),
                storage_ro_entry(4),
                uniform_entry(5),
                storage_ro_entry(6),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                uniform_entry(8),
                storage_ro_entry(9),
            ],
        });
        let exp_pl_no_lut = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-layer2-exp-pl-nolut"),
            bind_group_layouts: &[Some(&export_bgl_main)],
            immediate_size: 0,
        });
        let mk_exp = |ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&exp_pl_no_lut),
                module: &export_shader,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let p_exp_16 = mk_exp("spkLayer2Out");
        let p_exp_8 = mk_exp("spkLayer2Out8");
        let p_exp_16_local = mk_exp("spkLayer2OutLocal");
        let p_exp_8_local = mk_exp("spkLayer2Out8Local");

        // Mask texture -> packed u16 converters
        let pack_float_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-mask-pack-float"),
            source: wgpu::ShaderSource::Wgsl(MASK_TEX_PACK_WGSL.into()),
        });
        let pack_float_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-mask-pack-float-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pack_float_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-mask-pack-float-pl"),
            bind_group_layouts: &[Some(&pack_float_bgl)],
            immediate_size: 0,
        });
        let pack_float_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-mask-pack-float-pipe"),
            layout: Some(&pack_float_pl),
            module: &pack_float_shader,
            entry_point: Some("pack_float_tex"),
            compilation_options: Default::default(),
            cache: None,
        });

        let pack_uint_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-mask-pack-uint"),
            source: wgpu::ShaderSource::Wgsl(MASK_UINT_TEX_PACK_WGSL.into()),
        });
        let pack_uint_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-mask-pack-uint-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                uniform_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pack_uint_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-mask-pack-uint-pl"),
            bind_group_layouts: &[Some(&pack_uint_bgl)],
            immediate_size: 0,
        });
        let pack_uint_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-mask-pack-uint-pipe"),
            layout: Some(&pack_uint_pl),
            module: &pack_uint_shader,
            entry_point: Some("pack_uint_tex"),
            compilation_options: Default::default(),
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-uniform"),
            size: std::mem::size_of::<Layer2UniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let curves_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-curves"),
            size: (5 * 256 * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let local_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-local"),
            size: std::mem::size_of::<Layer2LocalBlockGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-lut-uniform"),
            size: std::mem::size_of::<Layer2LutUniformsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-hist"),
            size: 1024 * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let hist_readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-hist-readback"),
            size: 1024 * 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_mask_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-l2-dummy-mask"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Layer2Pipelines {
            bgl_main,
            bgl_lut,
            shader,
            p_global,
            p_local,
            p_global_lut: None,
            p_local_lut: None,
            export_bgl_main,
            export_shader,
            p_exp_16,
            p_exp_8,
            p_exp_16_local,
            p_exp_8_local,
            p_exp_16_lut: None,
            p_exp_8_lut: None,
            p_exp_16_local_lut: None,
            p_exp_8_local_lut: None,
            pack_float_bgl,
            pack_float_pipe,
            pack_uint_bgl,
            pack_uint_pipe,
            uniform_buf,
            curves_buf,
            local_buf,
            lut_uniform_buf,
            hist_buf,
            hist_readback_buf,
            dummy_mask_buf,
            atlas_buf: None,
            pool: Vec::new(),
            lut_cache: HashMap::new(),
            lut_tick: 0,
            lut_counts: LutDispatchCounts::default(),
        }
    }

    fn ensure_lut_viewport_pipelines(st: &mut Layer2Pipelines, device: &wgpu::Device) {
        if st.p_global_lut.is_some() && st.p_local_lut.is_some() {
            return;
        }
        let pl_lut = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-layer2-pl-lut"),
            bind_group_layouts: &[Some(&st.bgl_main), Some(&st.bgl_lut)],
            immediate_size: 0,
        });
        st.p_global_lut = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-layer2-global-lut"),
            layout: Some(&pl_lut),
            module: &st.shader,
            entry_point: Some("spk_layer2_lut"),
            compilation_options: Default::default(),
            cache: None,
        }));
        st.p_local_lut = Some(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk-layer2-local-lut"),
            layout: Some(&pl_lut),
            module: &st.shader,
            entry_point: Some("spk_layer2_local_lut"),
            compilation_options: Default::default(),
            cache: None,
        }));
        st.lut_counts.lut_variants_compiled += 1;
    }

    fn ensure_lut_export_pipelines(st: &mut Layer2Pipelines, device: &wgpu::Device) {
        if st.p_exp_16_lut.is_some() {
            return;
        }
        let pl_lut = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-layer2-exp-pl-lut"),
            bind_group_layouts: &[Some(&st.export_bgl_main), Some(&st.bgl_lut)],
            immediate_size: 0,
        });
        let mk = |ep: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(ep),
                layout: Some(&pl_lut),
                module: &st.export_shader,
                entry_point: Some(ep),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        st.p_exp_16_lut = Some(mk("spkLayer2OutLut"));
        st.p_exp_8_lut = Some(mk("spkLayer2Out8Lut"));
        st.p_exp_16_local_lut = Some(mk("spkLayer2OutLocalLut"));
        st.p_exp_8_local_lut = Some(mk("spkLayer2Out8LocalLut"));
        st.lut_counts.lut_variants_compiled += 1;
    }

    fn resolve_lut_pass(
        st: &mut Layer2Pipelines,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        edit: &Layer2Params,
        active_lut: Option<&CubeLutData>,
        hdr_active: bool,
    ) -> Option<Arc<wgpu::Buffer>> {
        if !edit.enabled || hdr_active {
            return None;
        }
        let lut = active_lut?;
        let intensity = match &edit.lut {
            Some(lref) => {
                if !lref.enabled || lref.intensity <= 0.0 {
                    return None;
                }
                (lref.intensity / 100.0).clamp(0.0, 1.0)
            }
            None => 1.0,
        };

        st.lut_tick += 1;
        let now = st.lut_tick;
        let table_buf = if let Some(existing) = st.lut_cache.get_mut(&lut.id) {
            existing.last_used = now;
            existing.buffer.clone()
        } else {
            let bytes: &[u8] = bytemuck::cast_slice(lut.values_rgb.as_slice());
            let buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-l2-lut-table"),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buf, 0, bytes);
            let arc = Arc::new(buf);
            st.lut_cache.insert(
                lut.id.clone(),
                LutGpuEntry {
                    buffer: arc.clone(),
                    last_used: now,
                },
            );
            st.lut_counts.lut_tables_uploaded += 1;
            while st.lut_cache.len() > Self::MAX_LUT_CACHE {
                if let Some(oldest) = st
                    .lut_cache
                    .iter()
                    .min_by_key(|(_, v)| v.last_used)
                    .map(|(k, _)| k.clone())
                {
                    st.lut_cache.remove(&oldest);
                } else {
                    break;
                }
            }
            arc
        };

        let lu = build_layer2_lut_uniforms(lut, intensity);
        queue.write_buffer(&st.lut_uniform_buf, 0, bytemuck::bytes_of(&lu));
        st.lut_counts.lut_passes_bound += 1;
        Some(table_buf)
    }

    fn prepare_local_masks(
        &self,
        st: &mut Layer2Pipelines,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        surface_to_source_3x3: [f32; 9],
    ) -> (bool, Layer2LocalBlockGpu) {
        let mut block = Layer2LocalBlockGpu::default();
        block.m0 = [
            surface_to_source_3x3[0],
            surface_to_source_3x3[1],
            surface_to_source_3x3[2],
            0.0,
        ];
        block.m1 = [
            surface_to_source_3x3[3],
            surface_to_source_3x3[4],
            surface_to_source_3x3[5],
            0.0,
        ];
        block.m2 = [
            surface_to_source_3x3[6],
            surface_to_source_3x3[7],
            surface_to_source_3x3[8],
            0.0,
        ];

        let e = edit.clamped();
        block.base0 = [e.exposure, e.contrast, e.brightness, e.highlights];
        block.base1 = [e.shadows, -e.blacks, e.whites, e.saturation];
        block.base2 = [e.vibrance, e.temperature, e.tint, 0.0];

        if !e.enabled || local_masks.is_empty() {
            return (false, block);
        }

        let mut resolved: Vec<(L2LocalLayerGpu, CachedMaskPlaneGpu)> = Vec::new();
        let mut total_u32_words = 0u32;

        for m in local_masks.iter().take(8) {
            let cov = m.opacity.clamp(0.0, 1.0);
            if cov <= 0.0 || !m.deltas.enabled || m.mask_texture.width == 0 || m.mask_texture.height == 0 {
                continue;
            }
            let d = m.deltas.clamped();
            let d0 = [d.exposure, d.contrast, d.brightness, d.highlights];
            let d1 = [d.shadows, -d.blacks, d.whites, d.saturation];
            let d2 = [d.vibrance, d.temperature, d.tint, cov];
            let all_zero = d0.iter().all(|&v| v.abs() < 1e-6)
                && d1.iter().all(|&v| v.abs() < 1e-6)
                && d2[..3].iter().all(|&v| v.abs() < 1e-6);
            if all_zero {
                continue;
            }

            let plane = self.ensure_packed_mask_plane(st, gpu, enc, &m.mask_texture);
            let offset_u16 = total_u32_words * 2;
            total_u32_words = total_u32_words.saturating_add(plane.u32_words);

            let layer_gpu = L2LocalLayerGpu {
                d0,
                d1,
                d2,
                meta: [plane.width, plane.height, offset_u16, 1],
            };
            resolved.push((layer_gpu, plane));
        }

        if resolved.is_empty() || total_u32_words == 0 {
            return (false, block);
        }

        let needed_bytes = (total_u32_words as u64) * 4;
        let recreate = st
            .atlas_buf
            .as_ref()
            .is_none_or(|(_, cap)| *cap < needed_bytes);
        if recreate {
            let cap = needed_bytes.next_power_of_two().max(4096);
            let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-l2-mask-atlas"),
                size: cap,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            st.atlas_buf = Some((buf, cap));
        }
        let atlas = &st.atlas_buf.as_ref().unwrap().0;

        block.header[0] = resolved.len() as u32;
        for (idx, (layer_gpu, plane)) in resolved.into_iter().enumerate() {
            let dst_offset_bytes = (layer_gpu.meta[2] / 2) as u64 * 4;
            enc.copy_buffer_to_buffer(
                &plane.buffer,
                0,
                atlas,
                dst_offset_bytes,
                (plane.u32_words as u64) * 4,
            );
            block.layers[idx] = layer_gpu;
        }

        (true, block)
    }

    fn ensure_packed_mask_plane(
        &self,
        st: &Layer2Pipelines,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        tex_handle: &GpuImageHandle,
    ) -> CachedMaskPlaneGpu {
        if !tex_handle.stamp.is_empty() {
            if let Some(cached) = self.mask_registry.get(&tex_handle.stamp) {
                if cached.width == tex_handle.width && cached.height == tex_handle.height {
                    return cached;
                }
            }
        }

        let w = tex_handle.width;
        let h = tex_handle.height;
        let u32_words = (w * h).div_ceil(2).max(1);
        let packed_buf = Arc::new(gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-packed-mask-u16"),
            size: (u32_words as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));

        let is_uint = matches!(
            tex_handle.format.sample_type(None, None),
            Some(wgpu::TextureSampleType::Uint)
        );
        if is_uint {
            let is_8bit = matches!(
                tex_handle.format,
                wgpu::TextureFormat::R8Uint | wgpu::TextureFormat::Rgba8Uint
            );
            let meta_words: [u32; 4] = [w, h, u32::from(is_8bit), 0];
            let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-pack-uint-meta"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue
                .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_words));
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-pack-uint-bg"),
                layout: &st.pack_uint_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&tex_handle.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: packed_buf.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-pack-uint-mask"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&st.pack_uint_pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(u32_words.div_ceil(256), 1, 1);
        } else {
            let meta_words: [u32; 4] = [w, h, 65535.0f32.to_bits(), 0];
            let meta_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-pack-float-meta"),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue
                .write_buffer(&meta_buf, 0, bytemuck::cast_slice(&meta_words));
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-pack-float-bg"),
                layout: &st.pack_float_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&tex_handle.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: packed_buf.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-pack-float-mask"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&st.pack_float_pipe);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(u32_words.div_ceil(256), 1, 1);
        }

        let out = CachedMaskPlaneGpu {
            buffer: packed_buf,
            width: w,
            height: h,
            u32_words,
        };
        if !tex_handle.stamp.is_empty() {
            self.mask_registry
                .insert(tex_handle.stamp.clone(), out.clone());
        }
        out
    }

    fn acquire_viewport_output(
        st: &mut Layer2Pipelines,
        device: &wgpu::Device,
        width: u32,
        height: u32,
        stamp: String,
    ) -> GpuImageHandle {
        if let Some(slot) = st.pool.iter().find(|p| {
            p.width == width
                && p.height == height
                && Arc::strong_count(&p.texture) == 1
                && Arc::strong_count(&p.view) == 1
        }) {
            return GpuImageHandle {
                texture: slot.texture.clone(),
                view: slot.view.clone(),
                width,
                height,
                format: wgpu::TextureFormat::Rgba16Float,
                stamp,
            };
        }

        let texture = Arc::new(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-layer2-viewport-out"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        }));
        let view = Arc::new(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        if st.pool.len() >= 6 {
            st.pool.retain(|p| Arc::strong_count(&p.texture) > 1);
        }
        st.pool.push(PooledViewportTex {
            texture: texture.clone(),
            view: view.clone(),
            width,
            height,
        });
        GpuImageHandle {
            texture,
            view,
            width,
            height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp,
        }
    }

    /// Encodes Layer 2 grading (+ up to 8 `uint16` local masks + optional `.cube` 3D LUT + optional
    /// subsampled atomic 256x4 histogram) onto `enc`, returning the graded Display P3 `Rgba16Float` image.
    pub fn encode_layer2_pass(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        display_p3_input: &GpuImageHandle,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr_active: bool,
        write_sdr_hist: bool,
    ) -> Result<GpuImageHandle, SpkError> {
        let w = display_p3_input.width;
        let h = display_p3_input.height;
        if w == 0 || h == 0 {
            return Err(SpkError::InvalidParam(
                "display_p3_input has zero dimensions".into(),
            ));
        }

        let mut guard = self.state.lock();
        if guard.is_none() {
            *guard = Some(Self::init_pipelines(&gpu.device));
        }
        let st = guard.as_mut().unwrap();

        let hist_stride = if w.max(h) >= 1920 {
            4
        } else if w.max(h) >= 1280 {
            2
        } else {
            1
        };
        let u = build_layer2_uniforms(
            edit,
            w,
            h,
            Layer2Params::DISPLAY_MID_GREY,
            hist_stride,
            write_sdr_hist,
        );
        gpu.queue
            .write_buffer(&st.uniform_buf, 0, bytemuck::bytes_of(&u));

        if u.flags[0] != 0 {
            let baked = edit.curve.bake_table();
            gpu.queue
                .write_buffer(&st.curves_buf, 0, bytemuck::cast_slice(&baked));
        }

        let identity_m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (has_local, local_block) =
            self.prepare_local_masks(st, gpu, enc, edit, local_masks, identity_m);
        if has_local {
            gpu.queue
                .write_buffer(&st.local_buf, 0, bytemuck::bytes_of(&local_block));
        }

        let lut_buf =
            Self::resolve_lut_pass(st, &gpu.device, &gpu.queue, edit, active_lut, hdr_active);
        if lut_buf.is_some() {
            Self::ensure_lut_viewport_pipelines(st, &gpu.device);
        }

        if write_sdr_hist {
            enc.clear_buffer(&st.hist_buf, 0, None);
        }

        let out_stamp = format!("{}:l2", display_p3_input.stamp);
        let out_img = Self::acquire_viewport_output(st, &gpu.device, w, h, out_stamp);

        let mask_binding = if has_local {
            st.atlas_buf.as_ref().unwrap().0.as_entire_binding()
        } else {
            st.dummy_mask_buf.as_entire_binding()
        };

        let bg_main = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-l2-bg-main"),
            layout: &st.bgl_main,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&display_p3_input.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out_img.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: st.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: st.curves_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: st.hist_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: st.local_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: mask_binding,
                },
            ],
        });

        let bg_lut = lut_buf.as_ref().map(|tb| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-l2-bg-lut"),
                layout: &st.bgl_lut,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: st.lut_uniform_buf.as_entire_binding(),
                    },
                ],
            })
        });

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-layer2-compute-pass"),
                timestamp_writes: None,
            });
            match (has_local, bg_lut.as_ref()) {
                (false, None) => {
                    cpass.set_pipeline(&st.p_global);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (true, None) => {
                    cpass.set_pipeline(&st.p_local);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (false, Some(lut_bg)) => {
                    cpass.set_pipeline(st.p_global_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lut_bg, &[]);
                }
                (true, Some(lut_bg)) => {
                    cpass.set_pipeline(st.p_local_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lut_bg, &[]);
                }
            }
            cpass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        if write_sdr_hist {
            enc.copy_buffer_to_buffer(&st.hist_buf, 0, &st.hist_readback_buf, 0, 1024 * 4);
        }

        Ok(out_img)
    }

    /// Submits `enc` (replacing it with a fresh `CommandEncoder` for downstream UI passes) and
    /// reads back the 4 KB `256x4` atomic histogram buffer.
    pub fn flush_and_read_sdr_histogram(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
    ) -> Result<Vec<u32>, SpkError> {
        let finished = std::mem::replace(
            enc,
            gpu.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk-post-layer2-encoder"),
                }),
        )
        .finish();
        let sub_idx = gpu.queue.submit(Some(finished));

        let guard = self.state.lock();
        let st = guard
            .as_ref()
            .ok_or_else(|| SpkError::Gpu("Layer2Kernel not initialized".into()))?;
        let slice = st.hist_readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(sub_idx),
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("histogram poll failed: {e}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| SpkError::Gpu(format!("histogram get_mapped_range failed: {e}")))?;
        let bins: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        st.hist_readback_buf.unmap();
        Ok(bins)
    }

    /// Fused single-pass export (`Layer2Export.swift`: `ProPhoto -> Display P3 -> Layer2 (+ Local + LUT) -> Target`)
    /// returning tightly packed 16-bit RGBA (`Vec<u16>`, `4 * w * h`) or 8-bit RGBA (`Vec<u8>`, `4 * w * h`).
    pub fn render_export_16(
        &self,
        gpu: &GpuContext,
        working_prophoto: &GpuImageHandle,
        to_page: Option<&OutputTransformSetup>,
        to_file: Option<&OutputTransformSetup>,
        direct_display_p3: bool,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr_active: bool,
    ) -> Result<Vec<u16>, SpkError> {
        let words = self.run_export_words(
            gpu,
            working_prophoto,
            to_page,
            to_file,
            direct_display_p3,
            edit,
            local_masks,
            active_lut,
            hdr_active,
            true,
        )?;
        let mut out = Vec::with_capacity(words.len() * 2);
        for w in words {
            out.push((w & 0xFFFF) as u16);
            out.push((w >> 16) as u16);
        }
        Ok(out)
    }

    pub fn render_export_8(
        &self,
        gpu: &GpuContext,
        working_prophoto: &GpuImageHandle,
        to_page: Option<&OutputTransformSetup>,
        to_file: Option<&OutputTransformSetup>,
        direct_display_p3: bool,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr_active: bool,
    ) -> Result<Vec<u8>, SpkError> {
        let words = self.run_export_words(
            gpu,
            working_prophoto,
            to_page,
            to_file,
            direct_display_p3,
            edit,
            local_masks,
            active_lut,
            hdr_active,
            false,
        )?;
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_export_words(
        &self,
        gpu: &GpuContext,
        working_prophoto: &GpuImageHandle,
        to_page: Option<&OutputTransformSetup>,
        to_file: Option<&OutputTransformSetup>,
        direct_display_p3: bool,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr_active: bool,
        sixteen_bit: bool,
    ) -> Result<Vec<u32>, SpkError> {
        let w = working_prophoto.width;
        let h = working_prophoto.height;
        if w == 0 || h == 0 {
            return Err(SpkError::InvalidParam("empty export texture".into()));
        }

        let mut guard = self.state.lock();
        if guard.is_none() {
            *guard = Some(Self::init_pipelines(&gpu.device));
        }
        let st = guard.as_mut().unwrap();

        let page_u = match to_page {
            Some(s) => OutputTransformUniformsGpu::from_setup(s, w, direct_display_p3),
            None => OutputTransformUniformsGpu::identity(0, w, direct_display_p3),
        };
        let file_u = match to_file {
            Some(s) => OutputTransformUniformsGpu::from_setup(s, w, direct_display_p3),
            None => OutputTransformUniformsGpu::identity(0, w, direct_display_p3),
        };

        let mk_uniform = |label: &str, bytes: &[u8]| -> wgpu::Buffer {
            let b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(&b, 0, bytes);
            b
        };
        let mk_cmax = |label: &str, setup: Option<&OutputTransformSetup>| -> wgpu::Buffer {
            let data: &[f32] = setup
                .filter(|s| !s.cmax_table.is_empty())
                .map(|s| s.cmax_table.as_slice())
                .unwrap_or(&[1.0f32; 4]);
            let bytes = bytemuck::cast_slice(data);
            let b = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: bytes.len() as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            gpu.queue.write_buffer(&b, 0, bytes);
            b
        };

        let page_ubuf = mk_uniform("spk-exp-page-u", bytemuck::bytes_of(&page_u));
        let file_ubuf = mk_uniform("spk-exp-file-u", bytemuck::bytes_of(&file_u));
        let page_cmax = mk_cmax("spk-exp-page-cmax", to_page);
        let file_cmax = mk_cmax("spk-exp-file-cmax", to_file);

        let u_l2 = build_layer2_uniforms(edit, w, h, Layer2Params::DISPLAY_MID_GREY, 1, false);
        gpu.queue
            .write_buffer(&st.uniform_buf, 0, bytemuck::bytes_of(&u_l2));
        let baked_curves = edit.curve.bake_table();
        gpu.queue
            .write_buffer(&st.curves_buf, 0, bytemuck::cast_slice(&baked_curves));

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-layer2-export-enc"),
            });

        let identity_m = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let (has_local, local_block) =
            self.prepare_local_masks(st, gpu, &mut enc, edit, local_masks, identity_m);
        gpu.queue
            .write_buffer(&st.local_buf, 0, bytemuck::bytes_of(&local_block));

        let lut_buf =
            Self::resolve_lut_pass(st, &gpu.device, &gpu.queue, edit, active_lut, hdr_active);
        if lut_buf.is_some() {
            Self::ensure_lut_export_pipelines(st, &gpu.device);
        }

        let word_count = if sixteen_bit {
            (w as usize) * (h as usize) * 2
        } else {
            (w as usize) * (h as usize)
        };
        let byte_size = (word_count * 4) as u64;
        let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-exp-out"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-exp-readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mask_binding = if has_local {
            st.atlas_buf.as_ref().unwrap().0.as_entire_binding()
        } else {
            st.dummy_mask_buf.as_entire_binding()
        };

        let bg_main = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-exp-bg-main"),
            layout: &st.export_bgl_main,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&working_prophoto.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: page_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: page_cmax.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: file_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: file_cmax.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: st.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: st.curves_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: out_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: st.local_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: mask_binding,
                },
            ],
        });

        let bg_lut = lut_buf.as_ref().map(|tb| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-exp-bg-lut"),
                layout: &st.bgl_lut,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: tb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: st.lut_uniform_buf.as_entire_binding(),
                    },
                ],
            })
        });

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-layer2-export-pass"),
                timestamp_writes: None,
            });
            match (sixteen_bit, has_local, bg_lut.as_ref()) {
                (true, false, None) => {
                    cpass.set_pipeline(&st.p_exp_16);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (false, false, None) => {
                    cpass.set_pipeline(&st.p_exp_8);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (true, true, None) => {
                    cpass.set_pipeline(&st.p_exp_16_local);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (false, true, None) => {
                    cpass.set_pipeline(&st.p_exp_8_local);
                    cpass.set_bind_group(0, &bg_main, &[]);
                }
                (true, false, Some(lbg)) => {
                    cpass.set_pipeline(st.p_exp_16_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lbg, &[]);
                }
                (false, false, Some(lbg)) => {
                    cpass.set_pipeline(st.p_exp_8_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lbg, &[]);
                }
                (true, true, Some(lbg)) => {
                    cpass.set_pipeline(st.p_exp_16_local_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lbg, &[]);
                }
                (false, true, Some(lbg)) => {
                    cpass.set_pipeline(st.p_exp_8_local_lut.as_ref().unwrap());
                    cpass.set_bind_group(0, &bg_main, &[]);
                    cpass.set_bind_group(1, lbg, &[]);
                }
            }
            cpass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }

        enc.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, byte_size);
        gpu.queue.submit(Some(enc.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| SpkError::Gpu(format!("export map recv failed: {e}")))?
            .map_err(|e| SpkError::Gpu(format!("export map_async failed: {e}")))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| SpkError::Gpu(format!("export get_mapped_range failed: {e}")))?;
        let words: Vec<u32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        Ok(words)
    }
}
