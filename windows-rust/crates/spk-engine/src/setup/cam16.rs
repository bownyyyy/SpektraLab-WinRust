//! CAM16-UCS setup, `SPKCAM16BAKE` `.cam16` binary cusp loader (`64x720`), `rayon` parallel bisection fallback,
//! and `OutputTransformSetup` (`spk_output_transform`).
//! Exact 1:1 port of `cam16.hpp`, `cam16.cpp`, and `cam16_bake.hpp`.

use std::path::Path;
use rayon::prelude::*;
use spk_contracts::traits::OutputTransformSetup;
use spk_contracts::SpkError;

use super::colour::{cctf_mode_for, Colour};
use super::numeric::{fnv1a64, spow, Mat3};

pub const CAM16_LA: f64 = 64.0;
pub const CAM16_YB: f64 = 20.0;
pub const CAM16_F: f64 = 1.0;
pub const CAM16_C: f64 = 0.69;
pub const CAM16_NC: f64 = 1.0;

pub const CMAX_NL: usize = 64;
pub const CMAX_NH: usize = 720;
pub const CMAX_NBISECT: usize = 18;

const M16: [f64; 9] = [
    0.401288, 0.650173, -0.051461,
    -0.250268, 1.204414, 0.045854,
    -0.002079, 0.048952, 0.953127,
];

#[derive(Clone, Debug)]
pub struct GamutCompressSpec {
    pub active: bool,
    pub algorithm: String,
    pub lightness_compression_active: bool,
    pub two_sided_lightness_knee: bool,
    pub knee: [f64; 3],
    pub lightness_compression: [f64; 3],
}

impl GamutCompressSpec {
    /// Upstream `InputGamutCompressSpec` default (`algorithm="xy"`, `knee=[0.0, 1.0, 6.0]`).
    pub fn input_default() -> Self {
        Self {
            active: true,
            algorithm: "xy".to_owned(),
            lightness_compression_active: false,
            two_sided_lightness_knee: false,
            knee: [0.0, 1.0, 6.0],
            lightness_compression: [0.7, 1.0, 2.2],
        }
    }

    /// Upstream `OutputGamutCompressSpec` default (`cam16ucs`, `knee=[0.0, 1.0, 6.0]`, `lightness=[0.7, 1.0, 2.2]`).
    pub fn output_default() -> Self {
        Self {
            active: true,
            algorithm: "cam16ucs".to_owned(),
            lightness_compression_active: true,
            two_sided_lightness_knee: false,
            knee: [0.0, 1.0, 6.0],
            lightness_compression: [0.7, 1.0, 2.2],
        }
    }

    /// Upstream `ac16d86` `.npz` snapshot `OutputGamutCompressSpec` (`oklch` + two-sided `lightness_knee`).
    pub fn oklch_npz_baseline() -> Self {
        Self {
            active: true,
            algorithm: "oklch".to_owned(),
            lightness_compression_active: true,
            two_sided_lightness_knee: true,
            knee: [0.0, 1.0, 6.0],
            lightness_compression: [0.7, 1.0, 2.2],
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Cam16Setup {
    pub n: f64,
    pub f_l: f64,
    pub n_bb: f64,
    pub n_cb: f64,
    pub z: f64,
    pub a_w: f64,
    pub c: f64,
    pub n_c: f64,
    pub d_rgb: [f64; 3],
    pub m_to_xyz: Mat3,
    pub m_to_rgb: Mat3,
    pub white_jp: f64,
    pub l_grid: Vec<f64>,      // 64
    pub h_grid: Vec<f64>,      // 720
    pub c_max_table: Vec<f64>, // 64 * 720
}

impl Cam16Setup {
    pub fn c_max_f32(&self) -> Vec<f32> {
        self.c_max_table.iter().map(|&v| v as f32).collect()
    }

    pub fn kernel_constants(&self, og: &GamutCompressSpec) -> [f32; 22] {
        let k = [
            self.f_l,
            self.n_bb,
            self.n_cb,
            self.n,
            self.z,
            self.a_w,
            self.c,
            self.n_c,
            self.l_grid[0],
            self.l_grid[self.l_grid.len() - 1],
            self.h_grid[0],
            self.h_grid[1] - self.h_grid[0],
            og.knee[0],
            og.knee[1],
            og.knee[2],
            if og.lightness_compression_active {
                og.lightness_compression[0]
            } else {
                0.0
            },
            if og.lightness_compression_active {
                og.lightness_compression[1]
            } else {
                1.0
            },
            if og.lightness_compression_active {
                og.lightness_compression[2]
            } else {
                1.0
            },
            self.white_jp,
            self.d_rgb[0],
            self.d_rgb[1],
            self.d_rgb[2],
        ];
        k.map(|v| v as f32)
    }
}

pub fn reinhard_knee(d: f64, threshold: f64, limit: f64, power: f64) -> f64 {
    if !(d > threshold) {
        return d;
    }
    let scale = limit - threshold;
    let x = (d - threshold) / scale;
    let y = x / (1.0 + x.powf(power)).powf(1.0 / power);
    threshold + scale * y
}

fn mat_apply(m: &[f64; 9], x: [f64; 3]) -> [f64; 3] {
    [
        m[0] * x[0] + m[1] * x[1] + m[2] * x[2],
        m[3] * x[0] + m[4] * x[1] + m[5] * x[2],
        m[6] * x[0] + m[7] * x[1] + m[8] * x[2],
    ]
}

fn viewing_conditions(y_b: f64, y_w: f64, l_a: f64) -> (f64, f64, f64, f64, f64) {
    let n = y_b / y_w;
    let k = 1.0 / (5.0 * l_a + 1.0);
    let k4 = k * k * k * k;
    let f_l = 0.2 * k4 * (5.0 * l_a) + 0.1 * (1.0 - k4) * (1.0 - k4) * (5.0 * l_a).cbrt();
    let n_bb = 0.725 * (1.0 / n).powf(0.2);
    let z = 1.48 + n.sqrt();
    (n, f_l, n_bb, n_bb, z)
}

fn degree_of_adaptation(f: f64, l_a: f64) -> f64 {
    f * (1.0 - (1.0 / 3.6) * ((-l_a - 42.0) / 92.0).exp())
}

pub fn cam16_setup(xyz_w_in: [f64; 3], l_a: f64, y_b: f64, out: &mut Cam16Setup) {
    let xyz_w = [xyz_w_in[0] * 100.0, xyz_w_in[1] * 100.0, xyz_w_in[2] * 100.0];
    let y_w = xyz_w[1];
    let (n, f_l, n_bb, n_cb, z) = viewing_conditions(y_b, y_w, l_a);
    out.n = n;
    out.f_l = f_l;
    out.n_bb = n_bb;
    out.n_cb = n_cb;
    out.z = z;
    let d = degree_of_adaptation(CAM16_F, l_a).clamp(0.0, 1.0);

    let rgb_w = mat_apply(&M16, xyz_w);
    let mut rgb_aw = [0.0; 3];
    for i in 0..3 {
        out.d_rgb[i] = d * y_w / rgb_w[i] + 1.0 - d;
        let rgb_wc = out.d_rgb[i] * rgb_w[i];
        let f = (out.f_l * rgb_wc.abs() / 100.0).powf(0.42);
        let sign = if rgb_wc < 0.0 {
            -1.0
        } else if rgb_wc > 0.0 {
            1.0
        } else {
            0.0
        };
        rgb_aw[i] = 400.0 * sign * f / (27.13 + f) + 0.1;
    }
    out.a_w = (2.0 * rgb_aw[0] + rgb_aw[1] + (1.0 / 20.0) * rgb_aw[2] - 0.305) * out.n_bb;
    out.c = CAM16_C;
    out.n_c = CAM16_NC;
}

pub fn xyz_to_cam16ucs(st: &Cam16Setup, xyz_in: [f64; 3]) -> [f64; 3] {
    let xyz = [xyz_in[0] * 100.0, xyz_in[1] * 100.0, xyz_in[2] * 100.0];
    let rgb = mat_apply(&M16, xyz);
    let mut rgb_a = [0.0; 3];
    for i in 0..3 {
        let rc = st.d_rgb[i] * rgb[i];
        let sign = if rc < 0.0 {
            -1.0
        } else if rc > 0.0 {
            1.0
        } else {
            0.0
        };
        let f = (st.f_l * rc.abs() / 100.0).powf(0.42);
        rgb_a[i] = 400.0 * sign * f / (27.13 + f) + 0.1;
    }
    let a = rgb_a[0] - 12.0 * rgb_a[1] / 11.0 + rgb_a[2] / 11.0;
    let b = (rgb_a[0] + rgb_a[1] - 2.0 * rgb_a[2]) / 9.0;
    let h = b.atan2(a);
    let e_t = 0.25 * ((h + 2.0).cos() + 3.8);

    let a_resp = (2.0 * rgb_a[0] + rgb_a[1] + rgb_a[2] / 20.0 - 0.305) * st.n_bb;
    let j = 100.0 * spow(a_resp / st.a_w, st.c * st.z);

    let den = rgb_a[0] + rgb_a[1] + 21.0 * rgb_a[2] / 20.0;
    let t = if den != 0.0 {
        (50000.0 / 13.0 * st.n_c * st.n_cb * e_t * (a * a + b * b).sqrt()) / den
    } else {
        0.0
    };
    let e_c = (1.64 - 0.29_f64.powf(st.n)).powf(0.73);
    let c_val = if t > 0.0 {
        t.powf(0.9) * (j.abs() / 100.0).sqrt() * e_c
    } else {
        0.0
    };
    let m = c_val * st.f_l.powf(0.25);
    let mp = (1.0 / 0.0228) * (1.0 + 0.0228 * m).ln();
    [1.7 * j / (1.0 + 0.007 * j), mp * h.cos(), mp * h.sin()]
}

fn cam16_inverse_hoisted(
    st: &Cam16Setup,
    jab: [f64; 3],
    m16_inv: &[f64; 9],
    fl_quarter: f64,
    e_c: f64,
    a_resp: f64,
    sq: f64,
) -> [f64; 3] {
    let mp = jab[1].hypot(jab[2]);
    let h = jab[2].atan2(jab[1]);
    let m = ((mp * 0.0228).exp() - 1.0) / 0.0228;
    let c_val = m / fl_quarter;
    let t = if sq > 0.0 && c_val > 0.0 {
        (c_val / (sq * e_c)).powf(1.0 / 0.9)
    } else {
        0.0
    };
    let e_t = 0.25 * ((h + 2.0).cos() + 3.8);
    let (sa, ca) = h.sin_cos();
    let p2 = a_resp / st.n_bb + 0.305;
    const P3: f64 = 21.0 / 20.0;
    let (a2, b2) = if t == 0.0 {
        (0.0, 0.0)
    } else {
        let p1 = ((50000.0 / 13.0) * st.n_c * st.n_cb * e_t) / t;
        if sa.abs() >= ca.abs() {
            let p4 = p1 / sa;
            let b2_v = (p2 * (2.0 + P3) * (460.0 / 1403.0))
                / (p4 + (2.0 + P3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0)
                    + P3 * (6300.0 / 1403.0));
            (b2_v * (ca / sa), b2_v)
        } else {
            let p5 = p1 / ca;
            let a2_v = (p2 * (2.0 + P3) * (460.0 / 1403.0))
                / (p5 + (2.0 + P3) * (220.0 / 1403.0)
                    - ((27.0 / 1403.0) - P3 * (6300.0 / 1403.0)) * (sa / ca));
            (a2_v, a2_v * (sa / ca))
        }
    };

    let rgb_a = [
        (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0,
        (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0,
        (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0,
    ];
    let mut rgb_c = [0.0; 3];
    for i in 0..3 {
        let vm = rgb_a[i] - 0.1;
        let sign = if vm < 0.0 {
            -1.0
        } else if vm > 0.0 {
            1.0
        } else {
            0.0
        };
        let base = (27.13 * vm.abs()) / (400.0 - vm.abs());
        rgb_c[i] = (100.0 / st.f_l) * sign * spow(base, 1.0 / 0.42) / st.d_rgb[i];
    }
    let xyz = mat_apply(m16_inv, rgb_c);
    [xyz[0] / 100.0, xyz[1] / 100.0, xyz[2] / 100.0]
}

/// Builds exact `cam16_bake.hpp::prefix` byte header for `SPKCAM16BAKE` v1.
fn cam16_bake_prefix(cs_name: &str, st: &Cam16Setup) -> Vec<u8> {
    let mut b = Vec::with_capacity(6400);
    b.extend_from_slice(b"SPKCAM16BAKE");
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&(cs_name.len() as u64).to_le_bytes());
    b.extend_from_slice(cs_name.as_bytes());
    for v in [
        st.n,
        st.f_l,
        st.n_bb,
        st.n_cb,
        st.z,
        st.a_w,
        st.c,
        st.n_c,
        st.white_jp,
        CAM16_LA,
        CAM16_YB,
        CAM16_F,
        CAM16_C,
        CAM16_NC,
        150.0,
        1e-6,
    ] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in st.d_rgb {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in st.m_to_xyz.to_row_major() {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in st.m_to_rgb.to_row_major() {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b.extend_from_slice(&(CMAX_NL as u64).to_le_bytes());
    b.extend_from_slice(&(CMAX_NH as u64).to_le_bytes());
    b.extend_from_slice(&(CMAX_NBISECT as u64).to_le_bytes());
    for &v in &st.l_grid {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &st.h_grid {
        b.extend_from_slice(&v.to_le_bytes());
    }
    b
}

/// Reads pre-baked `SPKCAM16BAKE` (`assets/spektralab/luts/cam16/%016llx.cam16`) matching `cam16_bake.hpp`.
fn try_read_baked_cam16(baked_dir: &Path, cs_name: &str, st: &Cam16Setup) -> Option<Vec<f64>> {
    let hash = fnv1a64(cs_name.as_bytes());
    let path = baked_dir.join(format!("{hash:016x}.cam16"));
    let bytes = std::fs::read(&path).ok()?;
    let expected_prefix = cam16_bake_prefix(cs_name, st);
    let count = CMAX_NL * CMAX_NH;
    let payload_bytes = count * 8;
    let want_len = expected_prefix.len() + 8 + payload_bytes;
    if bytes.len() != want_len || &bytes[..expected_prefix.len()] != expected_prefix.as_slice() {
        return None;
    }
    let csum_off = expected_prefix.len();
    let checksum = u64::from_le_bytes(bytes[csum_off..csum_off + 8].try_into().ok()?);
    let table_slice = &bytes[csum_off + 8..];
    if checksum != fnv1a64(table_slice) {
        return None;
    }
    let mut table = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * 8;
        let v = f64::from_le_bytes(table_slice[off..off + 8].try_into().ok()?);
        if !v.is_finite() || !(0.0..=150.0).contains(&v) {
            return None;
        }
        table.push(v);
    }
    Some(table)
}

pub fn cam16_setup_for(
    colour: &Colour,
    cs_name: &str,
    baked_dir: Option<&Path>,
) -> Result<Cam16Setup, SpkError> {
    let space = colour.colourspace(cs_name)?;
    let white = space.whitepoint;
    let xyz_w = Colour::xy_to_xyz(white);

    let mut out = Cam16Setup::default();
    cam16_setup(xyz_w, CAM16_LA, CAM16_YB, &mut out);
    out.m_to_xyz = colour.matrix_rgb_to_xyz(cs_name, Some(white), "CAT02")?;
    out.m_to_rgb = colour.matrix_xyz_to_rgb(cs_name, Some(white), "CAT02")?;

    let jab_w = xyz_to_cam16ucs(&out, xyz_w);
    out.white_jp = jab_w[0];

    out.l_grid = (0..CMAX_NL)
        .map(|i| 1.0 + (110.0 - 1.0) * (i as f64) / ((CMAX_NL - 1) as f64))
        .collect();
    let pi = 3.14159265358979323846;
    out.h_grid = (0..CMAX_NH)
        .map(|i| -pi + 2.0 * pi * (i as f64) / (CMAX_NH as f64))
        .collect();

    if let Some(dir) = baked_dir {
        if let Some(table) = try_read_baked_cam16(dir, cs_name, &out) {
            out.c_max_table = table;
            return Ok(out);
        }
    }

    let m16_inv = Mat3::from_row_major_slice(&M16)
        .inverse()
        .expect("M16 invertible")
        .to_row_major();
    let fl_quarter = out.f_l.powf(0.25);
    let e_c = (1.64 - 0.29_f64.powf(out.n)).powf(0.73);

    let rows: Vec<Vec<f64>> = (0..CMAX_NL)
        .into_par_iter()
        .map(|li| {
            let l_val = out.l_grid[li];
            let j = l_val / (1.7 - 0.007 * l_val);
            let a_resp = out.a_w * spow(j / 100.0, 1.0 / (out.c * out.z));
            let sq = (j.abs() / 100.0).sqrt();
            let mut row = vec![0.0; CMAX_NH];
            for hi in 0..CMAX_NH {
                let hue = out.h_grid[hi];
                let (sinh, cosh) = hue.sin_cos();
                let mut lo = 0.0;
                let mut hi_b = 150.0;
                for _ in 0..CMAX_NBISECT {
                    let mid = 0.5 * (lo + hi_b);
                    let jab = [l_val, mid * cosh, mid * sinh];
                    let xyz = cam16_inverse_hoisted(&out, jab, &m16_inv, fl_quarter, e_c, a_resp, sq);
                    let rgb = out.m_to_rgb.apply(xyz);
                    let in_gamut = rgb[0] >= -1e-6
                        && rgb[0] <= 1.0 + 1e-6
                        && rgb[1] >= -1e-6
                        && rgb[1] <= 1.0 + 1e-6
                        && rgb[2] >= -1e-6
                        && rgb[2] <= 1.0 + 1e-6;
                    if in_gamut {
                        lo = mid;
                    } else {
                        hi_b = mid;
                    }
                }
                row[hi] = lo;
            }
            row
        })
        .collect();

    let mut table = Vec::with_capacity(CMAX_NL * CMAX_NH);
    for r in rows {
        table.extend_from_slice(&r);
    }
    out.c_max_table = table;
    Ok(out)
}

/// Builds `OutputTransformSetup` (`engine.cpp::spk_output_transform`).
pub fn build_output_transform_setup(
    colour: &Colour,
    src_cs: &str,
    dst_cs: &str,
    cam16: &Cam16Setup,
    lightness_active: bool,
) -> Result<OutputTransformSetup, SpkError> {
    let src_space = colour.colourspace(src_cs)?;
    let dst_space = colour.colourspace(dst_cs)?;
    let src_mode = cctf_mode_for(src_cs)
        .ok_or_else(|| SpkError::InvalidParam(format!("no transfer function baked for '{src_cs}'")))?;
    let dst_mode = cctf_mode_for(dst_cs)
        .ok_or_else(|| SpkError::InvalidParam(format!("no transfer function baked for '{dst_cs}'")))?;
    if src_space.whitepoint[1] == 0.0 || dst_space.whitepoint[1] == 0.0 {
        return Err(SpkError::InvalidParam("colourspace missing whitepoint".into()));
    }

    let mut og = GamutCompressSpec::output_default();
    og.lightness_compression_active = lightness_active;

    let matrix = colour.matrix_rgb_to_rgb(src_cs, dst_cs, "CAT02")?;
    Ok(OutputTransformSetup {
        matrix_3x3: matrix.to_row_major_f32(),
        cam16_m2x: cam16.m_to_xyz.to_row_major_f32(),
        cam16_m2r: cam16.m_to_rgb.to_row_major_f32(),
        cam16_k: cam16.kernel_constants(&og),
        source_cctf_mode: src_mode,
        target_cctf_mode: dst_mode,
        cam16_active: og.algorithm == "cam16ucs",
        cam16_lightness: og.lightness_compression_active,
        cmax_rows: cam16.l_grid.len() as u32,
        cmax_cols: cam16.h_grid.len() as u32,
        cmax_table: cam16.c_max_f32(),
    })
}

/// OkLch output gamut compression setup (`gamut_compression.py::compress_rgb_oklch_chroma`).
#[derive(Clone, Debug, Default)]
pub struct OklchSetup {
    pub m_to_xyz: Mat3,
    pub m_to_rgb: Mat3,
    pub ok_m1_inv: Mat3,
    pub ok_m2_inv: Mat3,
    pub l_grid: Vec<f64>,      // 64 in [0.02, 1.0]
    pub h_grid: Vec<f64>,      // 720 in [-pi, pi)
    pub c_max_table: Vec<f64>, // 64 * 720
}

impl OklchSetup {
    pub fn c_max_f32(&self) -> Vec<f32> {
        self.c_max_table.iter().map(|&v| v as f32).collect()
    }
}

pub fn oklch_setup_for(colour: &Colour, cs_name: &str) -> Result<OklchSetup, SpkError> {
    const OK_M1: [f64; 9] = [
        0.8189330101, 0.3618667424, -0.1288597137,
        0.0329845436, 0.9293118715, 0.0361456387,
        0.0482003018, 0.2643662691, 0.6338517070,
    ];
    const OK_M2: [f64; 9] = [
        0.2104542553, 0.7936177850, -0.0040720468,
        1.9779984951, -2.4285922050, 0.4505937099,
        0.0259040371, 0.7827717662, -0.8086757660,
    ];
    let ok_m1_inv = Mat3::from_row_major_slice(&OK_M1)
        .inverse()
        .expect("OK_M1 invertible");
    let ok_m2_inv = Mat3::from_row_major_slice(&OK_M2)
        .inverse()
        .expect("OK_M2 invertible");

    let space = colour.colourspace(cs_name)?;
    let white = space.whitepoint;
    let m_to_xyz = colour.matrix_rgb_to_xyz(cs_name, Some(white), "CAT02")?;
    let m_to_rgb = colour.matrix_xyz_to_rgb(cs_name, Some(white), "CAT02")?;

    let l_grid: Vec<f64> = (0..CMAX_NL)
        .map(|i| 0.02 + (1.0 - 0.02) * (i as f64) / ((CMAX_NL - 1) as f64))
        .collect();
    let pi = 3.14159265358979323846;
    let h_grid: Vec<f64> = (0..CMAX_NH)
        .map(|i| -pi + 2.0 * pi * (i as f64) / (CMAX_NH as f64))
        .collect();

    let rows: Vec<Vec<f64>> = (0..CMAX_NL)
        .into_par_iter()
        .map(|li| {
            let l_val = l_grid[li];
            let mut row = vec![0.0; CMAX_NH];
            for hi in 0..CMAX_NH {
                let hue = h_grid[hi];
                let (sinh, cosh) = hue.sin_cos();
                let mut lo = 0.0;
                let mut hi_b = 0.5;
                for _ in 0..CMAX_NBISECT {
                    let mid = 0.5 * (lo + hi_b);
                    let lab = [l_val, mid * cosh, mid * sinh];
                    let lms_cbrt = ok_m2_inv.apply(lab);
                    let lms = [lms_cbrt[0].powi(3), lms_cbrt[1].powi(3), lms_cbrt[2].powi(3)];
                    let xyz = ok_m1_inv.apply(lms);
                    let rgb = m_to_rgb.apply(xyz);
                    let in_gamut = rgb[0] >= -1e-6
                        && rgb[0] <= 1.0 + 1e-6
                        && rgb[1] >= -1e-6
                        && rgb[1] <= 1.0 + 1e-6
                        && rgb[2] >= -1e-6
                        && rgb[2] <= 1.0 + 1e-6;
                    if in_gamut {
                        lo = mid;
                    } else {
                        hi_b = mid;
                    }
                }
                row[hi] = lo;
            }
            row
        })
        .collect();

    let mut c_max_table = Vec::with_capacity(CMAX_NL * CMAX_NH);
    for r in rows {
        c_max_table.extend_from_slice(&r);
    }

    Ok(OklchSetup {
        m_to_xyz,
        m_to_rgb,
        ok_m1_inv,
        ok_m2_inv,
        l_grid,
        h_grid,
        c_max_table,
    })
}
