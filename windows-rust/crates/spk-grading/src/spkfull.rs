//! `SPKFULL1` `.spkfull` `256x256` mip0/mip1 16-bit ProPhoto tile writer/streamer (`FullRender.swift`)
//! and GPU-accelerated `FullDetail` viewport zoom renderer (`FullDetail.swift`) with full
//! CAM16-UCS `OutputTransformSetup` parity, startup disk budget indexing, and RAM tile LRU caching.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::UNIX_EPOCH;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu::util::DeviceExt;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{CubeLutData, Layer2Params};
use spk_contracts::traits::{BakedMaskGpu, OutputTransformSetup};
use spk_contracts::SpkError;

use crate::layer2::Layer2Kernel;

pub const SPKFULL_MAGIC: &[u8; 8] = b"SPKFULL1";
pub const SPKFULL_VERSION: &str = "full.1";
pub const SPKFULL_DATA_START: u64 = 4096;
pub const SPKFULL_TILE: u32 = 256;
pub const SPKFULL_SUFFIX: &str = ".spkfull";

/// Maximum `256x256` `u16x4` (`512 KiB`) tiles held in RAM (`256 * 512 KiB = 128 MiB` max).
const MAX_RAM_TILES: usize = 256;

const FULLDETAIL_ZOOM_OT_WGSL: &str = r#"
struct ZoomOtUniforms {
    matrix: array<f32, 9>,
    cam16_m2x: array<f32, 9>,
    cam16_m2r: array<f32, 9>,
    cam16_k: array<f32, 22>,
    source_cctf_mode: u32,
    target_cctf_mode: u32,
    cam16_active: u32,
    cam16_lightness: u32,
    cmax_nl: u32,
    cmax_nh: u32,
    reg_w: u32,
    reg_h: u32,
    dst_w: u32,
    dst_h: u32,
    reg_sx0: f32,
    reg_sy0: f32,
    crop_x0_px: f32,
    crop_y0_px: f32,
    crop_w_px: f32,
    crop_h_px: f32,
    level_w_max: f32,
    level_h_max: f32,
};

@group(0) @binding(0) var<storage, read> src_packed: array<u32>;
@group(0) @binding(1) var<storage, read> u: ZoomOtUniforms;
@group(0) @binding(2) var<storage, read> cmax: array<f32>;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;

fn spow(v: f32, p: f32) -> f32 {
    var s = 0.0;
    if (v < 0.0) {
        s = -1.0;
    } else if (v > 0.0) {
        s = 1.0;
    }
    return s * pow(abs(v), p);
}

// 0 sRGB / Display P3, 1 ProPhoto RGB, 2 Adobe RGB (1998), 3 BT.709/BT.2020, 4 identity.
fn cctf_decode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            if (0.040449936 >= v) {
                return v / 12.92;
            }
            return spow((v + 0.055) / 1.055, 2.4);
        }
        case 1u: {
            if (v < 16.0 * (1.0 / 512.0)) {
                return v / 16.0;
            }
            return spow(v, 1.8);
        }
        case 2u: {
            return spow(v, 563.0 / 256.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            let bp = alpha * pow(beta, 0.45) - (alpha - 1.0);
            if (bp > v) {
                return v / 4.5;
            }
            return spow((v + (alpha - 1.0)) / alpha, 1.0 / 0.45);
        }
        default: {
            return v;
        }
    }
}

fn cctf_encode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            if (v <= 0.0031308) {
                return 12.92 * v;
            }
            return 1.055 * spow(v, 1.0 / 2.4) - 0.055;
        }
        case 1u: {
            if (v < 1.0 / 512.0) {
                return v * 16.0;
            }
            return spow(v, 1.0 / 1.8);
        }
        case 2u: {
            return spow(v, 256.0 / 563.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            if (beta > v) {
                return v * 4.5;
            }
            return alpha * spow(v, 0.45) - (alpha - 1.0);
        }
        default: {
            return v;
        }
    }
}

fn cam16ucs_into(rgb: vec3<f32>) -> vec3<f32> {
    let nl = u.cmax_nl;
    let nh = u.cmax_nh;
    let lc_active = u.cam16_lightness;

    let f_l = u.cam16_k[0];
    let n_bb = u.cam16_k[1];
    let n_cb = u.cam16_k[2];
    let n_ = u.cam16_k[3];
    let z = u.cam16_k[4];
    let a_w = u.cam16_k[5];
    let c_ = u.cam16_k[6];
    let n_c = u.cam16_k[7];

    let l_grid0 = u.cam16_k[8];
    let l_grid1 = u.cam16_k[9];
    let h_grid0 = u.cam16_k[10];
    let h_step = u.cam16_k[11];

    let threshold = u.cam16_k[12];
    let limit = u.cam16_k[13];
    let power_ = u.cam16_k[14];

    let lc_threshold = u.cam16_k[15];
    let lc_limit = u.cam16_k[16];
    let lc_power = u.cam16_k[17];
    let l_white = u.cam16_k[18];

    let d0 = u.cam16_k[19];
    let d1 = u.cam16_k[20];
    let d2 = u.cam16_k[21];

    let e_c = pow(1.64 - pow(0.29, n_), 0.73);
    let inv_fl4 = pow(f_l, 0.25);

    let r = rgb.x;
    let g = rgb.y;
    let b_ = rgb.z;

    let x_ = (u.cam16_m2x[0] * r + u.cam16_m2x[1] * g + u.cam16_m2x[2] * b_) * 100.0;
    let y_ = (u.cam16_m2x[3] * r + u.cam16_m2x[4] * g + u.cam16_m2x[5] * b_) * 100.0;
    let z_ = (u.cam16_m2x[6] * r + u.cam16_m2x[7] * g + u.cam16_m2x[8] * b_) * 100.0;

    let cap_r = 0.401288 * x_ + 0.650173 * y_ - 0.051461 * z_;
    let cap_g = -0.250268 * x_ + 1.204414 * y_ + 0.045854 * z_;
    let cap_b = -0.002079 * x_ + 0.048952 * y_ + 0.953127 * z_;

    let rc = d0 * cap_r;
    let gc = d1 * cap_g;
    let bc = d2 * cap_b;

    let sr = select(-1.0, 1.0, rc >= 0.0);
    let sg = select(-1.0, 1.0, gc >= 0.0);
    let sb = select(-1.0, 1.0, bc >= 0.0);

    let fr = pow(f_l * abs(rc) / 100.0, 0.42);
    let fg = pow(f_l * abs(gc) / 100.0, 0.42);
    let fb = pow(f_l * abs(bc) / 100.0, 0.42);

    let ra = 400.0 * sr * fr / (27.13 + fr) + 0.1;
    let ga = 400.0 * sg * fg / (27.13 + fg) + 0.1;
    let ba = 400.0 * sb * fb / (27.13 + fb) + 0.1;

    let a = ra - 12.0 * ga / 11.0 + ba / 11.0;
    let bb = (ra + ga - 2.0 * ba) / 9.0;
    let hrad = atan2(bb, a);
    let e_t = 0.25 * (cos(hrad + 2.0) + 3.8);

    let cap_a = (2.0 * ra + ga + ba / 20.0 - 0.305) * n_bb;
    let a_ratio = cap_a / a_w;
    let sj = select(-1.0, 1.0, a_ratio >= 0.0);
    let cap_j = 100.0 * sj * pow(abs(a_ratio), c_ * z);

    let den = ra + ga + 21.0 * ba / 20.0;
    var t = 0.0;
    if (den != 0.0) {
        t = (50000.0 / 13.0 * n_c * n_cb * e_t * sqrt(a * a + bb * bb)) / den;
    }
    let sq = sqrt(abs(cap_j) / 100.0);
    let cap_c = select(0.0, pow(t, 0.9) * sq * e_c, t > 0.0);
    let cap_m = cap_c * inv_fl4;

    let mp = (1.0 / 0.0228) * log(1.0 + 0.0228 * cap_m);
    var jp = 1.7 * cap_j / (1.0 + 0.007 * cap_j);

    if (lc_active != 0u) {
        var ln = jp / l_white;
        if (ln > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln - lc_threshold) / lsc;
            let ly = lx / pow(1.0 + pow(lx, lc_power), 1.0 / lc_power);
            ln = lc_threshold + lsc * ly;
        }
        jp = ln * l_white;
    }

    let lc = clamp(jp, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(nl - 1u);
    let l0 = clamp(i32(floor(li)), 0, i32(nl) - 2);
    let lf = li - f32(l0);

    let hi_ = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_);
    let nhi = i32(nh);
    let h0 = ((i32(hfl) % nhi) + nhi) % nhi;
    let h1 = (h0 + 1) % nhi;
    let hf = hi_ - hfl;

    let c00 = cmax[u32(l0 * nhi + h0)];
    let c01 = cmax[u32(l0 * nhi + h1)];
    let c10 = cmax[u32((l0 + 1) * nhi + h0)];
    let c11 = cmax[u32((l0 + 1) * nhi + h1)];
    let cmax_val = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe_c = max(cmax_val, 1e-9);

    var d = mp / safe_c;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / pow(1.0 + pow(xk, power_), 1.0 / power_);
        d = threshold + sc * yk;
    }
    let mp_new = d * safe_c;

    let m_new = (exp(mp_new * 0.0228) - 1.0) / 0.0228;
    let j_new = jp / (1.7 - 0.007 * jp);
    let c_new = m_new / inv_fl4;

    let sj2 = select(-1.0, 1.0, j_new >= 0.0);
    let a2_ach = a_w * sj2 * pow(abs(j_new) / 100.0, 1.0 / (c_ * z));
    let sq2 = sqrt(abs(j_new) / 100.0);
    var t2 = 0.0;
    if (sq2 > 0.0 && c_new > 0.0) {
        t2 = pow(c_new / (sq2 * e_c), 1.0 / 0.9);
    }

    let ca = cos(hrad);
    let sa = sin(hrad);
    let p2 = a2_ach / n_bb + 0.305;
    let p3 = 21.0 / 20.0;

    var a2 = 0.0;
    var b2 = 0.0;
    if (t2 != 0.0) {
        let p1 = ((50000.0 / 13.0) * n_c * n_cb * e_t) / t2;
        if (abs(sa) >= abs(ca)) {
            let p4 = p1 / sa;
            b2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p4 + (2.0 + p3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
            a2 = b2 * (ca / sa);
        } else {
            let p5 = p1 / ca;
            a2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p5 + (2.0 + p3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * (sa / ca));
            b2 = a2 * (sa / ca);
        }
    }

    let ra2 = (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0;
    let ga2 = (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0;
    let ba2 = (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0;

    let vm_r = ra2 - 0.1;
    let sv_r = select(-1.0, 1.0, vm_r >= 0.0);
    let base_r = select(0.0, (27.13 * abs(vm_r)) / (400.0 - abs(vm_r)), abs(vm_r) < 400.0);
    let rf = (100.0 / f_l) * sv_r * pow(base_r, 1.0 / 0.42) / d0;

    let vm_g = ga2 - 0.1;
    let sv_g = select(-1.0, 1.0, vm_g >= 0.0);
    let base_g = select(0.0, (27.13 * abs(vm_g)) / (400.0 - abs(vm_g)), abs(vm_g) < 400.0);
    let gf = (100.0 / f_l) * sv_g * pow(base_g, 1.0 / 0.42) / d1;

    let vm_b = ba2 - 0.1;
    let sv_b = select(-1.0, 1.0, vm_b >= 0.0);
    let base_b = select(0.0, (27.13 * abs(vm_b)) / (400.0 - abs(vm_b)), abs(vm_b) < 400.0);
    let bf = (100.0 / f_l) * sv_b * pow(base_b, 1.0 / 0.42) / d2;

    let xn = (1.86206786 * rf - 1.01125463 * gf + 0.14918677 * bf) / 100.0;
    let yn = (0.38752654 * rf + 0.62144744 * gf - 0.00897398 * bf) / 100.0;
    let zn = (-0.01584150 * rf - 0.03412294 * gf + 1.04996444 * bf) / 100.0;

    return vec3<f32>(
        u.cam16_m2r[0] * xn + u.cam16_m2r[1] * yn + u.cam16_m2r[2] * zn,
        u.cam16_m2r[3] * xn + u.cam16_m2r[4] * yn + u.cam16_m2r[5] * zn,
        u.cam16_m2r[6] * xn + u.cam16_m2r[7] * yn + u.cam16_m2r[8] * zn
    );
}

fn spk_transformed(c: vec3<f32>) -> vec3<f32> {
    let v = vec3<f32>(
        cctf_decode_mode(c.r, u.source_cctf_mode),
        cctf_decode_mode(c.g, u.source_cctf_mode),
        cctf_decode_mode(c.b, u.source_cctf_mode)
    );
    var lin = vec3<f32>(
        u.matrix[0] * v.x + u.matrix[1] * v.y + u.matrix[2] * v.z,
        u.matrix[3] * v.x + u.matrix[4] * v.y + u.matrix[5] * v.z,
        u.matrix[6] * v.x + u.matrix[7] * v.y + u.matrix[8] * v.z
    );
    if (u.cam16_active != 0u) {
        lin = cam16ucs_into(lin);
    }
    return vec3<f32>(
        cctf_encode_mode(lin.x, u.target_cctf_mode),
        cctf_encode_mode(lin.y, u.target_cctf_mode),
        cctf_encode_mode(lin.z, u.target_cctf_mode)
    );
}

fn load_u16_rgba(xx: u32, yy: u32) -> vec4<f32> {
    let idx2 = (yy * u.reg_w + xx) * 2u;
    let w0 = src_packed[idx2];
    let w1 = src_packed[idx2 + 1u];
    return vec4<f32>(
        f32(w0 & 0xFFFFu) / 65535.0,
        f32(w0 >> 16u) / 65535.0,
        f32(w1 & 0xFFFFu) / 65535.0,
        f32(w1 >> 16u) / 65535.0
    );
}

@compute @workgroup_size(16, 16, 1)
fn spk_fulldetail_ot_resample(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) {
        return;
    }
    let fx_lvl = clamp(
        u.crop_x0_px + (f32(gid.x) + 0.5) / f32(u.dst_w) * u.crop_w_px - 0.5,
        0.0,
        u.level_w_max
    );
    let fy_lvl = clamp(
        u.crop_y0_px + (f32(gid.y) + 0.5) / f32(u.dst_h) * u.crop_h_px - 0.5,
        0.0,
        u.level_h_max
    );
    let fx_reg = clamp(fx_lvl - u.reg_sx0, 0.0, f32(u.reg_w - 1u));
    let fy_reg = clamp(fy_lvl - u.reg_sy0, 0.0, f32(u.reg_h - 1u));

    let x0 = u32(floor(fx_reg));
    let x1 = min(x0 + 1u, u.reg_w - 1u);
    let wx = fx_reg - f32(x0);
    let y0 = u32(floor(fy_reg));
    let y1 = min(y0 + 1u, u.reg_h - 1u);
    let wy = fy_reg - f32(y0);

    let p00 = load_u16_rgba(x0, y0);
    let p10 = load_u16_rgba(x1, y0);
    let p01 = load_u16_rgba(x0, y1);
    let p11 = load_u16_rgba(x1, y1);
    let top = p00 + (p10 - p00) * wx;
    let bot = p01 + (p11 - p01) * wx;
    let enc_pro = top + (bot - top) * wy;

    let e = spk_transformed(enc_pro.rgb);
    let clean = vec3<f32>(
        select(0.0, e.x, e.x == e.x),
        select(0.0, e.y, e.y == e.y),
        select(0.0, e.z, e.z == e.z)
    );
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(clean, enc_pro.a));
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ZoomOtUniforms {
    matrix: [f32; 9],
    cam16_m2x: [f32; 9],
    cam16_m2r: [f32; 9],
    cam16_k: [f32; 22],
    source_cctf_mode: u32,
    target_cctf_mode: u32,
    cam16_active: u32,
    cam16_lightness: u32,
    cmax_nl: u32,
    cmax_nh: u32,
    reg_w: u32,
    reg_h: u32,
    dst_w: u32,
    dst_h: u32,
    reg_sx0: f32,
    reg_sy0: f32,
    crop_x0_px: f32,
    crop_y0_px: f32,
    crop_w_px: f32,
    crop_h_px: f32,
    level_w_max: f32,
    level_h_max: f32,
}

struct CompiledZoomOt {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    dummy_cmax_buf: wgpu::Buffer,
}

/// JSON header stored inside the 4,096-byte `SPKFULL1` preamble (`FullRender.Header`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpkFullHeader {
    pub width: u32,
    pub height: u32,
    pub tile: u32,
    pub stamp: String,
    pub turns_after: u8,
}

impl SpkFullHeader {
    pub fn level_size(&self, level: u32) -> (u32, u32) {
        if level == 0 {
            (self.width, self.height)
        } else {
            ((self.width + 1) / 2, (self.height + 1) / 2)
        }
    }

    pub fn tiles_across(&self, level: u32) -> u32 {
        let (w, _) = self.level_size(level);
        w.div_ceil(self.tile.max(1))
    }

    pub fn tiles_down(&self, level: u32) -> u32 {
        let (_, h) = self.level_size(level);
        h.div_ceil(self.tile.max(1))
    }

    pub fn tile_bytes(&self) -> u64 {
        (self.tile as u64) * (self.tile as u64) * 8
    }

    pub fn tile_offset(&self, level: u32, tx: u32, ty: u32) -> u64 {
        let tb = self.tile_bytes();
        let base = if level == 0 {
            0
        } else {
            (self.tiles_across(0) as u64) * (self.tiles_down(0) as u64) * tb
        };
        SPKFULL_DATA_START
            + base
            + ((ty as u64) * (self.tiles_across(level) as u64) + (tx as u64)) * tb
    }

    pub fn expected_file_bytes(&self) -> u64 {
        self.tile_offset(1, 0, self.tiles_down(1))
    }

    pub fn finished_size(&self) -> (u32, u32) {
        if self.turns_after % 2 == 0 {
            (self.width, self.height)
        } else {
            (self.height, self.width)
        }
    }
}

/// FNV-1a file naming convention `<frame_uuid>-<16_hex>.spkfull` (`FullRender.swift:80-87`).
pub fn spkfull_file_name(frame_id: Uuid, stamp: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in format!("{SPKFULL_VERSION}|{stamp}").as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{frame_id}-{h:016x}{SPKFULL_SUFFIX}")
}

/// Extracted rectangular region from `.spkfull` at mip0 (`level = 0`) or mip1 (`level = 1`).
#[derive(Clone, Debug)]
pub struct SpkFullRegion {
    pub level: u32,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Tight `width * height * 4` 16-bit encoded ProPhoto RGB pixels (`0..=65535`).
    pub rgba_u16: Vec<u16>,
}

#[derive(Clone, Debug)]
struct CacheRecord {
    path: PathBuf,
    bytes: u64,
    last_used: u64,
    pinned: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct RamTileKey {
    path: PathBuf,
    stamp: String,
    level: u32,
    tx: u32,
    ty: u32,
}

struct RamTileEntry {
    last_used: u64,
    pixels: Arc<Vec<u16>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ZoomBaseCacheKey {
    dev_key: usize,
    path: PathBuf,
    stamp: String,
    level: u32,
    crop_bits: [u32; 4],
    viewport_w: u32,
    viewport_h: u32,
    ot_hash: u128,
}

fn fingerprint_output_transform(ot: &OutputTransformSetup) -> u128 {
    #[inline]
    fn mix_u32(h1: &mut u64, h2: &mut u64, v: u32) {
        *h1 = (*h1 ^ (v as u64)).wrapping_mul(0x0000_0100_0000_01b3);
        *h2 = (*h2 ^ (v.rotate_left(13) as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &v in &ot.matrix_3x3 {
        mix_u32(&mut h1, &mut h2, v.to_bits());
    }
    mix_u32(&mut h1, &mut h2, ot.source_cctf_mode);
    mix_u32(&mut h1, &mut h2, ot.target_cctf_mode);
    mix_u32(&mut h1, &mut h2, u32::from(ot.cam16_active));
    if ot.cam16_active {
        mix_u32(&mut h1, &mut h2, u32::from(ot.cam16_lightness));
        mix_u32(&mut h1, &mut h2, ot.cmax_rows);
        mix_u32(&mut h1, &mut h2, ot.cmax_cols);
        for &v in &ot.cam16_m2x {
            mix_u32(&mut h1, &mut h2, v.to_bits());
        }
        for &v in &ot.cam16_m2r {
            mix_u32(&mut h1, &mut h2, v.to_bits());
        }
        for &v in &ot.cam16_k {
            mix_u32(&mut h1, &mut h2, v.to_bits());
        }
        let cmax_bytes: &[u8] = bytemuck::cast_slice(&ot.cmax_table);
        let mut i = 0usize;
        while i + 8 <= cmax_bytes.len() {
            let w = u64::from_le_bytes(cmax_bytes[i..i + 8].try_into().unwrap());
            h1 = (h1 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
            h2 = (h2 ^ w.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            i += 8;
        }
        while i < cmax_bytes.len() {
            mix_u32(&mut h1, &mut h2, cmax_bytes[i] as u32);
            i += 1;
        }
    }
    ((h1 as u128) << 64) | (h2 as u128)
}

/// Disk-backed `.spkfull` (`SPKFULL1`) `256x256` mip0/mip1 tile cache + `FullDetail` zoom streamer.
pub struct SpkFullTileCache {
    cache_dir: PathBuf,
    byte_limit: u64,
    entries: Mutex<HashMap<PathBuf, CacheRecord>>,
    headers: Mutex<HashMap<PathBuf, (u64, SpkFullHeader)>>,
    ram_tiles: Mutex<HashMap<RamTileKey, RamTileEntry>>,
    compiled_zoom_ot: Mutex<Option<(usize, Arc<CompiledZoomOt>)>>,
    cached_cmax_buf: Mutex<Option<(usize, u128, Arc<wgpu::Buffer>)>>,
    cached_zoom_p3: Mutex<Option<(ZoomBaseCacheKey, GpuImageHandle)>>,
    tick: AtomicU64,
    ram_tile_hits: AtomicU64,
    disk_tile_reads: AtomicU64,
}

impl std::fmt::Debug for SpkFullTileCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpkFullTileCache")
            .field("cache_dir", &self.cache_dir)
            .field("byte_limit", &self.byte_limit)
            .field("tracked_files", &self.entries.lock().len())
            .finish()
    }
}

impl SpkFullTileCache {
    pub fn new(cache_dir: impl Into<PathBuf>, byte_limit: u64) -> Self {
        let cache_dir = cache_dir.into();
        let cache = Self {
            cache_dir,
            byte_limit,
            entries: Mutex::new(HashMap::new()),
            headers: Mutex::new(HashMap::new()),
            ram_tiles: Mutex::new(HashMap::new()),
            compiled_zoom_ot: Mutex::new(None),
            cached_cmax_buf: Mutex::new(None),
            cached_zoom_p3: Mutex::new(None),
            tick: AtomicU64::new(0),
            ram_tile_hits: AtomicU64::new(0),
            disk_tile_reads: AtomicU64::new(0),
        };
        cache.scan_existing_dir();
        cache
    }

    fn scan_existing_dir(&self) {
        let Ok(read_dir) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let mut discovered: Vec<(u128, PathBuf, u64)> = Vec::new();
        for entry in read_dir.flatten() {
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.ends_with(".partial") {
                let _ = fs::remove_file(&path);
                continue;
            }
            if !name.ends_with(SPKFULL_SUFFIX) {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if !meta.is_file() {
                continue;
            }
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            discovered.push((mtime, path, meta.len()));
        }
        discovered.sort_by_key(|(mtime, _, _)| *mtime);
        {
            let mut map = self.entries.lock();
            for (_, path, bytes) in discovered {
                let now = self.next_tick();
                map.insert(
                    path.clone(),
                    CacheRecord {
                        path,
                        bytes,
                        last_used: now,
                        pinned: false,
                    },
                );
            }
        }
        self.evict_to_budget();
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    pub fn tracked_bytes(&self) -> u64 {
        self.entries.lock().values().map(|r| r.bytes).sum()
    }

    pub fn ram_tile_hits(&self) -> u64 {
        self.ram_tile_hits.load(Ordering::Relaxed)
    }

    pub fn disk_tile_reads(&self) -> u64 {
        self.disk_tile_reads.load(Ordering::Relaxed)
    }

    pub fn trim_ram_cache(&self) {
        self.ram_tiles.lock().clear();
        *self.cached_zoom_p3.lock() = None;
    }

    pub fn path_for(&self, frame_id: Uuid, stamp: &str) -> PathBuf {
        self.cache_dir.join(spkfull_file_name(frame_id, stamp))
    }

    pub fn set_pinned(&self, path: &Path, pinned: bool) {
        if let Some(rec) = self.entries.lock().get_mut(path) {
            rec.pinned = pinned;
        }
    }

    fn invalidate_path_caches(&self, path: &Path) {
        self.headers.lock().remove(path);
        self.ram_tiles.lock().retain(|k, _| k.path != path);
        let mut z = self.cached_zoom_p3.lock();
        if z.as_ref().is_some_and(|(k, _)| k.path == path) {
            *z = None;
        }
    }

    fn touch(&self, path: &Path, bytes: u64) {
        let now = self.next_tick();
        {
            let mut map = self.entries.lock();
            let entry = map.entry(path.to_path_buf()).or_insert(CacheRecord {
                path: path.to_path_buf(),
                bytes,
                last_used: now,
                pinned: false,
            });
            entry.bytes = bytes;
            entry.last_used = now;
        }
        self.evict_to_budget();
    }

    /// Evicts oldest unpinned `.spkfull` files when total bytes exceed `byte_limit` (`FullRender.swift:26-28`).
    pub fn evict_to_budget(&self) -> u64 {
        let mut evicted_paths = Vec::new();
        let freed = {
            let mut map = self.entries.lock();
            let mut total: u64 = map.values().map(|r| r.bytes).sum();
            let mut freed = 0u64;
            while total > self.byte_limit {
                let victim = map
                    .values()
                    .filter(|r| !r.pinned)
                    .min_by_key(|r| r.last_used)
                    .map(|r| r.path.clone());
                let Some(vpath) = victim else {
                    break;
                };
                if let Some(removed) = map.remove(&vpath) {
                    let _ = fs::remove_file(&removed.path);
                    total = total.saturating_sub(removed.bytes);
                    freed += removed.bytes;
                    evicted_paths.push(removed.path);
                }
            }
            freed
        };
        for p in &evicted_paths {
            self.invalidate_path_caches(p);
        }
        freed
    }

    /// Writes `rgba_u16` (`row_stride_px` pixels per row) into an atomic `.partial` file and
    /// renames to `dest_path`, generating both `level = 0` (`width x height`) and `level = 1`
    /// (`(width+1)/2 x (height+1)/2`) `256x256` tiles (`FullRender.write`).
    #[allow(clippy::too_many_arguments)]
    pub fn write_spkfull(
        &self,
        dest_path: &Path,
        rgba_u16: &[u16],
        row_stride_px: u32,
        width: u32,
        height: u32,
        stamp: &str,
        turns_after: u8,
        cancelled: impl Fn() -> bool,
    ) -> Result<u64, SpkError> {
        if width == 0 || height == 0 || row_stride_px < width {
            return Err(SpkError::InvalidParam("invalid spkfull dimensions".into()));
        }
        let needed =
            ((height - 1) as usize) * (row_stride_px as usize) * 4 + (width as usize) * 4;
        if rgba_u16.len() < needed {
            return Err(SpkError::InvalidParam(
                "rgba_u16 buffer shorter than row_stride * height".into(),
            ));
        }
        if let Some(parent) = dest_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| SpkError::Io(format!("create_dir_all failed: {e}")))?;
        }

        let header = SpkFullHeader {
            width,
            height,
            tile: SPKFULL_TILE,
            stamp: stamp.to_owned(),
            turns_after,
        };
        let json_bytes = serde_json::to_vec(&header)
            .map_err(|e| SpkError::Other(format!("spkfull header serialize: {e}")))?;
        if 12 + json_bytes.len() > SPKFULL_DATA_START as usize {
            return Err(SpkError::InvalidParam(
                "spkfull header exceeds 4096 bytes".into(),
            ));
        }

        let mut head_block = vec![0u8; SPKFULL_DATA_START as usize];
        head_block[..8].copy_from_slice(SPKFULL_MAGIC);
        head_block[8..12].copy_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        head_block[12..12 + json_bytes.len()].copy_from_slice(&json_bytes);

        // Parallel `rayon` 2x2 box/bilinear half-size downsample (`level = 1`)
        let (hw, hh) = header.level_size(1);
        let mut half_u16 = vec![0u16; (hw as usize) * (hh as usize) * 4];
        half_u16
            .par_chunks_mut((hw as usize) * 4)
            .enumerate()
            .for_each(|(hy, dst_row)| {
                let y0 = (hy * 2).min(height as usize - 1);
                let y1 = (hy * 2 + 1).min(height as usize - 1);
                let r0 = y0 * (row_stride_px as usize) * 4;
                let r1 = y1 * (row_stride_px as usize) * 4;
                for hx in 0..hw as usize {
                    let x0 = (hx * 2).min(width as usize - 1) * 4;
                    let x1 = (hx * 2 + 1).min(width as usize - 1) * 4;
                    for c in 0..4 {
                        let s = (rgba_u16[r0 + x0 + c] as u32)
                            + (rgba_u16[r0 + x1 + c] as u32)
                            + (rgba_u16[r1 + x0 + c] as u32)
                            + (rgba_u16[r1 + x1 + c] as u32);
                        dst_row[hx * 4 + c] = ((s + 2) >> 2) as u16;
                    }
                }
            });

        if cancelled() {
            return Err(SpkError::Cancelled);
        }

        let partial_path =
            dest_path.with_extension(format!("spkfull.{}.partial", Uuid::new_v4().simple()));
        let write_res = (|| -> Result<u64, SpkError> {
            let mut file = File::create(&partial_path)
                .map_err(|e| SpkError::Io(format!("create partial spkfull: {e}")))?;
            file.write_all(&head_block)
                .map_err(|e| SpkError::Io(format!("write spkfull header: {e}")))?;

            let tile = SPKFULL_TILE as usize;
            let mut tile_buf = vec![0u16; tile * tile * 4];

            // Level 0 tiles (`256x256`, zero-padded at right/bottom edges)
            let nx0 = header.tiles_across(0) as usize;
            let ny0 = header.tiles_down(0) as usize;
            for ty in 0..ny0 {
                if cancelled() {
                    return Err(SpkError::Cancelled);
                }
                for tx in 0..nx0 {
                    tile_buf.fill(0);
                    let x0 = tx * tile;
                    let y0 = ty * tile;
                    let cw = (width as usize - x0).min(tile);
                    let ch = (height as usize - y0).min(tile);
                    for row in 0..ch {
                        let src_off = ((y0 + row) * (row_stride_px as usize) + x0) * 4;
                        let dst_off = row * tile * 4;
                        tile_buf[dst_off..dst_off + cw * 4]
                            .copy_from_slice(&rgba_u16[src_off..src_off + cw * 4]);
                    }
                    file.write_all(bytemuck::cast_slice(&tile_buf))
                        .map_err(|e| SpkError::Io(format!("write spkfull mip0 tile: {e}")))?;
                }
            }

            // Level 1 tiles (`256x256` over `(hw, hh)`)
            let nx1 = header.tiles_across(1) as usize;
            let ny1 = header.tiles_down(1) as usize;
            for ty in 0..ny1 {
                if cancelled() {
                    return Err(SpkError::Cancelled);
                }
                for tx in 0..nx1 {
                    tile_buf.fill(0);
                    let x0 = tx * tile;
                    let y0 = ty * tile;
                    let cw = (hw as usize - x0).min(tile);
                    let ch = (hh as usize - y0).min(tile);
                    for row in 0..ch {
                        let src_off = ((y0 + row) * (hw as usize) + x0) * 4;
                        let dst_off = row * tile * 4;
                        tile_buf[dst_off..dst_off + cw * 4]
                            .copy_from_slice(&half_u16[src_off..src_off + cw * 4]);
                    }
                    file.write_all(bytemuck::cast_slice(&tile_buf))
                        .map_err(|e| SpkError::Io(format!("write spkfull mip1 tile: {e}")))?;
                }
            }

            file.flush()
                .map_err(|e| SpkError::Io(format!("flush spkfull: {e}")))?;
            Ok(header.expected_file_bytes())
        })();

        match write_res {
            Ok(bytes) => {
                self.invalidate_path_caches(dest_path);
                fs::rename(&partial_path, dest_path).map_err(|e| {
                    let _ = fs::remove_file(&partial_path);
                    SpkError::Io(format!("atomic rename spkfull failed: {e}"))
                })?;
                self.headers
                    .lock()
                    .insert(dest_path.to_path_buf(), (bytes, header));
                self.touch(dest_path, bytes);
                Ok(bytes)
            }
            Err(err) => {
                let _ = fs::remove_file(&partial_path);
                Err(err)
            }
        }
    }

    /// Reads and validates the 4,096-byte `SPKFULL1` header from `path` (memoized in RAM).
    pub fn read_header(&self, path: &Path) -> Result<SpkFullHeader, SpkError> {
        if let Some((bytes, hdr)) = self.headers.lock().get(path).cloned() {
            if path.is_file() {
                self.touch(path, bytes);
                return Ok(hdr);
            }
            self.invalidate_path_caches(path);
        }

        let mut file =
            File::open(path).map_err(|e| SpkError::Io(format!("open spkfull: {e}")))?;
        let file_len = file
            .metadata()
            .map_err(|e| SpkError::Io(format!("stat spkfull: {e}")))?
            .len();
        if file_len < SPKFULL_DATA_START {
            return Err(SpkError::Io("spkfull truncated (< 4096 B)".into()));
        }
        let mut head = [0u8; SPKFULL_DATA_START as usize];
        file.read_exact(&mut head)
            .map_err(|e| SpkError::Io(format!("read spkfull header: {e}")))?;
        if &head[..8] != SPKFULL_MAGIC {
            return Err(SpkError::Io("invalid SPKFULL1 magic".into()));
        }
        let json_len = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        if 12 + json_len > head.len() {
            return Err(SpkError::Io("corrupt SPKFULL1 header length".into()));
        }
        let header: SpkFullHeader = serde_json::from_slice(&head[12..12 + json_len])
            .map_err(|e| SpkError::Io(format!("parse SPKFULL1 JSON header: {e}")))?;
        if file_len < header.expected_file_bytes() {
            return Err(SpkError::Io(
                "spkfull file shorter than expected tile payload".into(),
            ));
        }
        self.headers
            .lock()
            .insert(path.to_path_buf(), (file_len, header.clone()));
        self.touch(path, file_len);
        Ok(header)
    }

    fn stream_region_with_header(
        &self,
        path: &Path,
        header: &SpkFullHeader,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<SpkFullRegion, SpkError> {
        let lvl = level.min(1);
        let (lw, lh) = header.level_size(lvl);
        let x0 = x.min(lw.saturating_sub(1));
        let y0 = y.min(lh.saturating_sub(1));
        let rw = width.min(lw.saturating_sub(x0)).max(1);
        let rh = height.min(lh.saturating_sub(y0)).max(1);

        let tile = header.tile;
        let tx0 = x0 / tile;
        let ty0 = y0 / tile;
        let tx1 = (x0 + rw - 1) / tile;
        let ty1 = (y0 + rh - 1) / tile;

        let tile_u16_len = (header.tile_bytes() / 2) as usize;
        let mut lazy_file: Option<File> = None;
        let mut out = vec![0u16; (rw as usize) * (rh as usize) * 4];

        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let tkey = RamTileKey {
                    path: path.to_path_buf(),
                    stamp: header.stamp.clone(),
                    level: lvl,
                    tx,
                    ty,
                };

                let tile_arc = {
                    let mut guard = self.ram_tiles.lock();
                    if let Some(hit) = guard.get_mut(&tkey) {
                        hit.last_used = self.next_tick();
                        self.ram_tile_hits.fetch_add(1, Ordering::Relaxed);
                        Some(Arc::clone(&hit.pixels))
                    } else {
                        None
                    }
                };

                let tile_pixels = match tile_arc {
                    Some(cached) => cached,
                    None => {
                        if lazy_file.is_none() {
                            lazy_file = Some(File::open(path).map_err(|e| {
                                SpkError::Io(format!("open spkfull region: {e}"))
                            })?);
                        }
                        let file = lazy_file.as_mut().expect("opened");
                        let offset = header.tile_offset(lvl, tx, ty);
                        file.seek(SeekFrom::Start(offset))
                            .map_err(|e| SpkError::Io(format!("seek spkfull tile: {e}")))?;
                        let mut tile_u16_vec = vec![0u16; tile_u16_len];
                        file.read_exact(bytemuck::cast_slice_mut(&mut tile_u16_vec))
                            .map_err(|e| SpkError::Io(format!("read spkfull tile: {e}")))?;
                        self.disk_tile_reads.fetch_add(1, Ordering::Relaxed);

                        let arc_px = Arc::new(tile_u16_vec);
                        let now = self.next_tick();
                        let mut guard = self.ram_tiles.lock();
                        if guard.len() >= MAX_RAM_TILES {
                            if let Some(victim) = guard
                                .iter()
                                .min_by_key(|(_, v)| v.last_used)
                                .map(|(k, _)| k.clone())
                            {
                                guard.remove(&victim);
                            }
                        }
                        guard.insert(
                            tkey,
                            RamTileEntry {
                                last_used: now,
                                pixels: Arc::clone(&arc_px),
                            },
                        );
                        arc_px
                    }
                };

                let tile_px0 = tx * tile;
                let tile_py0 = ty * tile;
                let ix0 = x0.max(tile_px0);
                let iy0 = y0.max(tile_py0);
                let ix1 = (x0 + rw).min(tile_px0 + tile);
                let iy1 = (y0 + rh).min(tile_py0 + tile);
                if ix1 <= ix0 || iy1 <= iy0 {
                    continue;
                }
                let copy_w = (ix1 - ix0) as usize;
                for py in iy0..iy1 {
                    let t_row = (py - tile_py0) as usize;
                    let t_col = (ix0 - tile_px0) as usize;
                    let d_row = (py - y0) as usize;
                    let d_col = (ix0 - x0) as usize;
                    let src_off = (t_row * (tile as usize) + t_col) * 4;
                    let dst_off = (d_row * (rw as usize) + d_col) * 4;
                    out[dst_off..dst_off + copy_w * 4]
                        .copy_from_slice(&tile_pixels[src_off..src_off + copy_w * 4]);
                }
            }
        }

        Ok(SpkFullRegion {
            level: lvl,
            x: x0,
            y: y0,
            width: rw,
            height: rh,
            rgba_u16: out,
        })
    }

    /// Streams ONLY the intersecting `256x256` tiles for `(x, y, width, height)` at `level` (`0` or `1`)
    /// from the RAM tile LRU or disk (`FullRender.Reader.region`).
    pub fn stream_region(
        &self,
        path: &Path,
        level: u32,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<SpkFullRegion, SpkError> {
        let header = self.read_header(path)?;
        self.stream_region_with_header(path, &header, level, x, y, width, height)
    }

    fn zoom_ot_pipeline(&self, gpu: &GpuContext) -> Arc<CompiledZoomOt> {
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.compiled_zoom_ot.lock();
        if let Some((k, p)) = guard.as_ref() {
            if *k == dev_key {
                return Arc::clone(p);
            }
        }

        let module = gpu
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("spk-fulldetail-zoom-ot-wgsl"),
                source: wgpu::ShaderSource::Wgsl(FULLDETAIL_ZOOM_OT_WGSL.into()),
            });

        let bgl = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("spk-fulldetail-zoom-ot-bgl"),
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
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                ],
            });

        let pl = gpu
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("spk-fulldetail-zoom-ot-pl"),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });

        let pipeline = gpu
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("spk_fulldetail_ot_resample"),
                layout: Some(&pl),
                module: &module,
                entry_point: Some("spk_fulldetail_ot_resample"),
                compilation_options: Default::default(),
                cache: None,
            });

        let dummy_cmax_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-fulldetail-dummy-cmax"),
                contents: bytemuck::cast_slice(&[1.0f32; 4]),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let compiled = Arc::new(CompiledZoomOt {
            bgl,
            pipeline,
            dummy_cmax_buf,
        });
        *guard = Some((dev_key, Arc::clone(&compiled)));
        compiled
    }

    fn cmax_buffer_for(
        &self,
        gpu: &GpuContext,
        pipes: &CompiledZoomOt,
        ot: &OutputTransformSetup,
        ot_hash: u128,
    ) -> Result<Option<Arc<wgpu::Buffer>>, SpkError> {
        if !ot.cam16_active {
            let _ = pipes;
            return Ok(None);
        }
        let expected = (ot.cmax_rows as usize) * (ot.cmax_cols as usize);
        if expected == 0 || ot.cmax_table.len() != expected {
            return Err(SpkError::InvalidParam(format!(
                "OutputTransformSetup cmax_table len {} != {}x{}",
                ot.cmax_table.len(),
                ot.cmax_rows,
                ot.cmax_cols
            )));
        }
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.cached_cmax_buf.lock();
        if let Some((k, h, buf)) = guard.as_ref() {
            if *k == dev_key && *h == ot_hash {
                return Ok(Some(Arc::clone(buf)));
            }
        }
        let buf = Arc::new(gpu.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("spk-fulldetail-cmax"),
                contents: bytemuck::cast_slice(&ot.cmax_table),
                usage: wgpu::BufferUsages::STORAGE,
            },
        ));
        *guard = Some((dev_key, ot_hash, Arc::clone(&buf)));
        Ok(Some(buf))
    }

    /// `FullDetail` zoomed viewport renderer (`FullDetail.swift`): automatically picks `mip0`
    /// (`zoom >= 0.5`) or `mip1` (`zoom < 0.5`), streams only the visible source tiles for
    /// `norm_crop_rect = [x0, y0, w, h]`, executes the full GPU `OutputTransformSetup`
    /// (including CAM16-UCS gamut compression & `cmax_table`) + sub-pixel bilinear resampling,
    /// caches the ungraded Display P3 viewport texture so Layer-2 slider scrubbing skips tile I/O
    /// and OutputTransform completely, and runs `Layer2Kernel` on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn render_zoomed_viewport(
        &self,
        gpu: &GpuContext,
        layer2: &Layer2Kernel,
        spkfull_path: &Path,
        norm_crop_rect: [f32; 4],
        viewport_w: u32,
        viewport_h: u32,
        p3_transform: Option<&OutputTransformSetup>,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
    ) -> Result<GpuImageHandle, SpkError> {
        let header = self.read_header(spkfull_path)?;
        let rx0 = norm_crop_rect[0].clamp(0.0, 1.0);
        let ry0 = norm_crop_rect[1].clamp(0.0, 1.0);
        let rw_norm = norm_crop_rect[2].clamp(1e-4, 1.0 - rx0);
        let rh_norm = norm_crop_rect[3].clamp(1e-4, 1.0 - ry0);

        let vw = viewport_w.max(1);
        let vh = viewport_h.max(1);
        let full_span_w = rw_norm * (header.width as f32);
        // Use mip1 half-res when viewport pixels are smaller than half of full-res (`FullRender.swift:17-19`)
        let level = if (vw as f32) < 0.5 * full_span_w && header.width >= 512 {
            1
        } else {
            0
        };

        let default_ot = OutputTransformSetup {
            // Bradford D50 linear ProPhoto -> D65 linear Display P3
            matrix_3x3: [
                1.6418037, -0.5177203, -0.1240834, -0.2051844, 1.2462898, -0.0411054, -0.0117031,
                -0.0888565, 1.1005596,
            ],
            cam16_m2x: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam16_m2r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam16_k: [0.0; 22],
            source_cctf_mode: 1, // ProPhoto RGB (ROMM 1/512 breakpoint + gamma 1.8)
            target_cctf_mode: 0, // Display P3 / sRGB transfer
            cam16_active: false,
            cam16_lightness: false,
            cmax_rows: 0,
            cmax_cols: 0,
            cmax_table: Vec::new(),
        };
        let ot = p3_transform.unwrap_or(&default_ot);
        let ot_hash = fingerprint_output_transform(ot);
        let dev_key = Arc::as_ptr(&gpu.device) as usize;

        let base_key = ZoomBaseCacheKey {
            dev_key,
            path: spkfull_path.to_path_buf(),
            stamp: header.stamp.clone(),
            level,
            crop_bits: [
                rx0.to_bits(),
                ry0.to_bits(),
                rw_norm.to_bits(),
                rh_norm.to_bits(),
            ],
            viewport_w: vw,
            viewport_h: vh,
            ot_hash,
        };

        let cached_base = {
            let guard = self.cached_zoom_p3.lock();
            guard
                .as_ref()
                .filter(|(k, _)| *k == base_key)
                .map(|(_, h)| h.clone())
        };

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-fulldetail-zoom-enc"),
            });

        let base_p3_handle = match cached_base {
            Some(hit) => hit,
            None => {
                let (lw, lh) = header.level_size(level);
                let lw_f = lw as f32;
                let lh_f = lh as f32;
                let crop_x0_px = rx0 * lw_f;
                let crop_y0_px = ry0 * lh_f;
                let crop_w_px = rw_norm * lw_f;
                let crop_h_px = rh_norm * lh_f;

                let sx0 = ((crop_x0_px - 0.5).max(0.0).floor() as u32).min(lw - 1);
                let sy0 = ((crop_y0_px - 0.5).max(0.0).floor() as u32).min(lh - 1);
                let sx1 = ((crop_x0_px + crop_w_px + 1.0).ceil() as u32)
                    .min(lw)
                    .max(sx0 + 1);
                let sy1 = ((crop_y0_px + crop_h_px + 1.0).ceil() as u32)
                    .min(lh)
                    .max(sy0 + 1);
                let sw = sx1 - sx0;
                let sh = sy1 - sy0;

                let region =
                    self.stream_region_with_header(spkfull_path, &header, level, sx0, sy0, sw, sh)?;
                let pipes = self.zoom_ot_pipeline(gpu);
                let cmax_arc = self.cmax_buffer_for(gpu, &pipes, ot, ot_hash)?;

                let src_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-fulldetail-region-u16"),
                        contents: bytemuck::cast_slice(&region.rgba_u16),
                        usage: wgpu::BufferUsages::STORAGE,
                    });

                let uniforms = ZoomOtUniforms {
                    matrix: ot.matrix_3x3,
                    cam16_m2x: ot.cam16_m2x,
                    cam16_m2r: ot.cam16_m2r,
                    cam16_k: ot.cam16_k,
                    source_cctf_mode: ot.source_cctf_mode,
                    target_cctf_mode: ot.target_cctf_mode,
                    cam16_active: u32::from(ot.cam16_active),
                    cam16_lightness: u32::from(ot.cam16_lightness),
                    cmax_nl: ot.cmax_rows.max(2),
                    cmax_nh: ot.cmax_cols.max(2),
                    reg_w: region.width,
                    reg_h: region.height,
                    dst_w: vw,
                    dst_h: vh,
                    reg_sx0: region.x as f32,
                    reg_sy0: region.y as f32,
                    crop_x0_px,
                    crop_y0_px,
                    crop_w_px,
                    crop_h_px,
                    level_w_max: (lw.saturating_sub(1)) as f32,
                    level_h_max: (lh.saturating_sub(1)) as f32,
                };
                let u_buf = gpu
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-fulldetail-ot-u"),
                        contents: bytemuck::bytes_of(&uniforms),
                        usage: wgpu::BufferUsages::STORAGE,
                    });

                let dst_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("spk-fulldetail-base-p3"),
                    size: wgpu::Extent3d {
                        width: vw,
                        height: vh,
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
                });
                let dst_view = dst_tex.create_view(&wgpu::TextureViewDescriptor::default());

                let cmax_ref: &wgpu::Buffer = match cmax_arc.as_deref() {
                    Some(b) => b,
                    None => &pipes.dummy_cmax_buf,
                };

                let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spk-fulldetail-ot-bg"),
                    layout: &pipes.bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: src_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: cmax_ref.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&dst_view),
                        },
                    ],
                });

                {
                    let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("spk_fulldetail_ot_resample"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&pipes.pipeline);
                    cpass.set_bind_group(0, &bg, &[]);
                    cpass.dispatch_workgroups(vw.div_ceil(16), vh.div_ceil(16), 1);
                }

                let built = GpuImageHandle {
                    texture: Arc::new(dst_tex),
                    view: Arc::new(dst_view),
                    width: vw,
                    height: vh,
                    format: wgpu::TextureFormat::Rgba16Float,
                    stamp: format!(
                        "{}-zoom-l{}-{:08x}-{:08x}",
                        header.stamp,
                        level,
                        rx0.to_bits(),
                        ry0.to_bits()
                    ),
                };
                *self.cached_zoom_p3.lock() = Some((base_key, built.clone()));
                built
            }
        };

        let out_img = layer2.encode_layer2_pass(
            gpu,
            &mut enc,
            &base_p3_handle,
            edit,
            local_masks,
            active_lut,
            false,
            false,
        )?;
        gpu.queue.submit(std::iter::once(enc.finish()));
        Ok(out_img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layer2::MaskPlaneRegistry;
    use crate::repair::read_gpu_image_rgba_f32;

    #[test]
    fn startup_scan_sweeps_partials_and_enforces_disk_budget() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stale_partial = dir.path().join("orphan.spkfull.1234.partial");
        fs::write(&stale_partial, b"interrupted").expect("write partial");

        // Pre-populate two valid `.spkfull` files using an unlimited writer instance.
        let writer = SpkFullTileCache::new(dir.path(), u64::MAX);
        let px = vec![32768u16; 64 * 64 * 4];
        let p1 = writer.path_for(Uuid::from_u128(1), "stamp-a");
        let b1 = writer
            .write_spkfull(&p1, &px, 64, 64, 64, "stamp-a", 0, || false)
            .expect("write p1");
        std::thread::sleep(std::time::Duration::from_millis(15));
        let p2 = writer.path_for(Uuid::from_u128(2), "stamp-b");
        let b2 = writer
            .write_spkfull(&p2, &px, 64, 64, 64, "stamp-b", 0, || false)
            .expect("write p2");
        assert!(b1 > 0 && b2 > 0);
        drop(writer);

        // Re-open with budget allowing ONLY one `.spkfull` file:
        let reopened = SpkFullTileCache::new(dir.path(), b2 + 1024);
        assert!(
            !stale_partial.exists(),
            "startup scan must remove orphan .partial files"
        );
        assert!(
            !p1.exists() && p2.exists(),
            "startup scan must index existing .spkfull files and evict oldest to budget"
        );
        assert_eq!(reopened.tracked_bytes(), b2);
    }

    #[test]
    fn ram_tile_cache_and_zoomed_layer2_scrub_avoid_redundant_disk_reads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let cache = SpkFullTileCache::new(dir.path(), 256 * 1024 * 1024);
        let w = 320u32;
        let h = 320u32;
        let mut px = vec![0u16; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            // Vivid saturated ProPhoto RGB color to exercise OutputTransform + Layer 2
            px[i * 4] = 62000;
            px[i * 4 + 1] = 4000;
            px[i * 4 + 2] = 58000;
            px[i * 4 + 3] = 65535;
        }
        let path = cache.path_for(Uuid::from_u128(42), "zoom-test");
        cache
            .write_spkfull(&path, &px, w, w, h, "zoom-test", 0, || false)
            .expect("write spkfull");

        // First `stream_region` reads intersecting tiles from disk; second hits RAM tile LRU!
        let _r1 = cache
            .stream_region(&path, 0, 10, 10, 300, 300)
            .expect("r1");
        let reads_after_first = cache.disk_tile_reads();
        assert_eq!(reads_after_first, 4);
        let _r2 = cache
            .stream_region(&path, 0, 20, 20, 280, 280)
            .expect("r2");
        assert_eq!(
            cache.disk_tile_reads(),
            reads_after_first,
            "second stream_region must hit RAM tile LRU with zero disk reads"
        );
        assert!(cache.ram_tile_hits() >= 4);

        // Verify GPU `render_zoomed_viewport` caches `base_p3_handle` across Layer-2 scrubs
        // AND honors `cam16_active` gamut compression when enabled!
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let l2 = Layer2Kernel::new(Arc::new(MaskPlaneRegistry::default()));
        let mut params = Layer2Params::default();

        let h_default = cache
            .render_zoomed_viewport(
                &gpu,
                &l2,
                &path,
                [0.1, 0.1, 0.5, 0.5],
                128,
                128,
                None,
                &params,
                &[],
                None,
            )
            .expect("zoom render 1");
        let hits_before_scrub = cache.ram_tile_hits();
        params.exposure = 0.75;
        let h_scrub = cache
            .render_zoomed_viewport(
                &gpu,
                &l2,
                &path,
                [0.1, 0.1, 0.5, 0.5],
                128,
                128,
                None,
                &params,
                &[],
                None,
            )
            .expect("zoom scrub");
        assert_eq!(
            cache.ram_tile_hits(),
            hits_before_scrub,
            "Layer-2 scrub at fixed zoom/pan must reuse cached_zoom_p3 without re-streaming tiles"
        );

        let p0 = read_gpu_image_rgba_f32(&gpu, &h_default).expect("read p0");
        let p1 = read_gpu_image_rgba_f32(&gpu, &h_scrub).expect("read p1");
        assert!(
            (p0[0][0] - p1[0][0]).abs() > 1e-3,
            "Layer-2 exposure scrub must update output pixels"
        );

        // Also verify `OutputTransformSetup` with `cam16_active = true` executes GPU CAM16-UCS
        // gamut compression rather than bypassing `cmax_table`!
        let cam16_ot = OutputTransformSetup {
            matrix_3x3: [
                1.6418037, -0.5177203, -0.1240834, -0.2051844, 1.2462898, -0.0411054, -0.0117031,
                -0.0888565, 1.1005596,
            ],
            cam16_m2x: [
                0.48657095, 0.2656677, 0.19821729, 0.22897457, 0.6917385, 0.07928691, 0.0,
                0.04511338, 1.0439444,
            ],
            cam16_m2r: [
                2.493497, -0.9313836, -0.40271077, -0.829489, 1.7626641, 0.023624686, 0.03584583,
                -0.07617239, 0.9568845,
            ],
            cam16_k: [
                0.828, 1.0003, 1.0003, 0.2, 1.927, 29.98, 0.69, 1.0, 0.0, 100.0,
                -std::f32::consts::PI, 0.008726646, 0.8, 1.15, 1.2, 0.85, 1.0, 1.2, 100.0, 1.0,
                1.0, 1.0,
            ],
            source_cctf_mode: 1,
            target_cctf_mode: 0,
            cam16_active: true,
            cam16_lightness: false,
            cmax_rows: 16,
            cmax_cols: 32,
            // Tight cusp cap (`12.0`) compresses extreme ProPhoto magenta chroma noticeably vs unguarded matrix
            cmax_table: vec![12.0f32; 16 * 32],
        };
        let neutral_l2 = Layer2Params::default();
        let h_cam16 = cache
            .render_zoomed_viewport(
                &gpu,
                &l2,
                &path,
                [0.1, 0.1, 0.5, 0.5],
                64,
                64,
                Some(&cam16_ot),
                &neutral_l2,
                &[],
                None,
            )
            .expect("zoom cam16");
        let p_cam16 = read_gpu_image_rgba_f32(&gpu, &h_cam16).expect("read p_cam16");
        assert!(
            (p_cam16[0][1] - p0[0][1]).abs() > 1e-3,
            "CAM16 gamut compression in render_zoomed_viewport must compress out-of-gamut ProPhoto chroma"
        );
    }
}
