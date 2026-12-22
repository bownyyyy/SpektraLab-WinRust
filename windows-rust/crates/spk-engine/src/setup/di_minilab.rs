//! Digital Intermediate (`DiConstants`), `65^3` Minilab LUT catalog (`.lut3d.zst` via `ruzstd`),
//! `33^3` baked Display P3 stock-preview LUTs (`PrintLutLibrary`), Oklab `NegativeHue`, and `ScanHdrModel`.
//! Exact 1:1 port of `digital_intermediate.cpp`, `minilab.cpp`, `print_lut.cpp`, `negative_hue.cpp`, and `scan_hdr.cpp`.

use std::collections::HashMap;
use std::io::Read;
use serde_json::Value;
use spk_contracts::blob::SpkrBlob;
use spk_contracts::{AssetLocator, SpkError};

use super::colour::Colour;
use super::curves::{
    density_curves_before_dir_couplers, dir_couplers_matrix, InterpTables,
};
use super::hanatos::tri2quad;
use super::numeric::{fnv1a64, interp_clamped, Mat3, NUM_WAVELENGTHS};
use super::params::Params;
use super::printing::{lut2d_cubic_host, MIDGRAY};
use super::spectral::{illuminant_to_xy, standard_illuminant, SpectralConstants};

pub const DI_CINEON_WHITE: f64 = 685.0;
pub const DI_CINEON_BLACK: f64 = 95.0;
pub const DI_CINEON_PER_DECADE: f64 = 300.0;
pub const DI_CINEON_MAX: f64 = 1023.0;
pub const DI_CINEON_NEGATIVE_GAMMA: f64 = 0.002 * DI_CINEON_PER_DECADE;
pub const DI_CINEON_NEG_GAMMA: f64 = DI_CINEON_NEGATIVE_GAMMA;
pub const DI_BLUE_HUE_CENTRE: f64 = 280.0;
pub const DI_BLUE_HUE_HALF_WIDTH: f64 = 55.0;
pub const DI_BLUE_CHROMA_LO: f64 = 0.02;
pub const DI_BLUE_CHROMA_HI: f64 = 0.08;
pub const MINILAB_TOE_DENSITY_LO: f64 = 0.09;
pub const MINILAB_TOE_DENSITY_HI: f64 = 0.24;

#[inline]
pub fn di_cineon_black_offset() -> f64 {
    10.0_f64.powf((DI_CINEON_BLACK - DI_CINEON_WHITE) / DI_CINEON_PER_DECADE)
}

const POINTER_GAMUT: [[f64; 2]; 32] = [
    [0.6590, 0.3160], [0.6340, 0.3510], [0.5940, 0.3910], [0.5570, 0.4270], [0.5230, 0.4620],
    [0.4820, 0.4910], [0.4440, 0.5150], [0.4090, 0.5460], [0.3710, 0.5580], [0.3320, 0.5730],
    [0.2880, 0.5840], [0.2420, 0.5760], [0.2020, 0.5300], [0.1770, 0.4540], [0.1510, 0.3890],
    [0.1510, 0.3300], [0.1620, 0.2950], [0.1570, 0.2660], [0.1590, 0.2450], [0.1420, 0.2140],
    [0.1410, 0.1950], [0.1290, 0.1680], [0.1380, 0.1410], [0.1450, 0.1290], [0.1450, 0.1060],
    [0.1610, 0.0940], [0.1880, 0.0840], [0.2520, 0.1040], [0.3240, 0.1270], [0.3930, 0.1650],
    [0.4510, 0.1990], [0.5080, 0.2260],
];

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
const OK_M1_INV: [f64; 9] = [
    1.2270138511, -0.5577999807, 0.2812561490,
    -0.0405801784, 1.1122568696, -0.0716766787,
    -0.0763812845, -0.4214819784, 1.5861632204,
];
const OK_M2_INV: [f64; 9] = [
    1.0, 0.3963377774, 0.2158037573,
    1.0, -0.1055613458, -0.0638541728,
    1.0, -0.0894841775, -1.2914855480,
];

fn mul3(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn oklab_from_xyz(xyz: [f64; 3]) -> [f64; 3] {
    let mut lms = mul3(&OK_M1, xyz);
    for v in &mut lms {
        *v = v.max(0.0).cbrt();
    }
    mul3(&OK_M2, lms)
}

fn xyz_from_oklab(lab: [f64; 3]) -> [f64; 3] {
    let mut l = mul3(&OK_M2_INV, lab);
    for v in &mut l {
        *v = (*v) * (*v) * (*v);
    }
    mul3(&OK_M1_INV, l)
}

fn oklab_with_lms(to_lms: &[f64; 9], rgb: [f64; 3]) -> [f64; 3] {
    let mut lms = mul3(to_lms, rgb);
    for v in &mut lms {
        *v = v.max(0.0).cbrt();
    }
    mul3(&OK_M2, lms)
}

fn wrap180(d: f64) -> f64 {
    let mut m = (d + 180.0) % 360.0;
    if m < 0.0 {
        m += 360.0;
    }
    m - 180.0
}

pub fn di_inside_pointer(x: f64, y: f64) -> bool {
    let mut inside = false;
    let mut j = 31usize;
    for i in 0..32 {
        let (xi, yi) = (POINTER_GAMUT[i][0], POINTER_GAMUT[i][1]);
        let (xj, yj) = (POINTER_GAMUT[j][0], POINTER_GAMUT[j][1]);
        if ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn blue_weight(h_deg: f64, chroma: f64) -> f64 {
    let d = wrap180(h_deg - DI_BLUE_HUE_CENTRE);
    if d.abs() >= DI_BLUE_HUE_HALF_WIDTH {
        return 0.0;
    }
    let w = 0.5 * (1.0 + (std::f64::consts::PI * d / DI_BLUE_HUE_HALF_WIDTH).cos());
    let g = ((chroma - DI_BLUE_CHROMA_LO) / (DI_BLUE_CHROMA_HI - DI_BLUE_CHROMA_LO)).clamp(0.0, 1.0);
    w * g * g * (3.0 - 2.0 * g)
}

pub struct FilmHost<'a> {
    tc_lut: &'a [f64],
    side: usize,
    tc_b: Mat3,
    dir: [f64; 9],
    dir_on: bool,
    xs_by_ch: [Vec<f64>; 3],
    norm_by_ch: [Vec<f64>; 3],
    dir_by_ch: [Vec<f64>; 3],
}

impl<'a> FilmHost<'a> {
    pub fn new(params: &'a Params, tc_lut: &'a [f64], side: usize, tc_b: Mat3) -> Self {
        let film = &params.film;
        let k = film.data.n_exposure;
        let dir_on = params.film_render.dir_couplers.active;
        let dir = if dir_on {
            dir_couplers_matrix(&params.film_render.dir_couplers)
        } else {
            [0.0; 9]
        };
        let curves0 = if dir_on {
            density_curves_before_dir_couplers(
                &film.normalized_curves,
                &film.data.log_exposure,
                &dir,
                film.info.is_positive(),
            )
        } else {
            Vec::new()
        };
        let mut xs_by_ch: [Vec<f64>; 3] = Default::default();
        let mut norm_by_ch: [Vec<f64>; 3] = Default::default();
        let mut dir_by_ch: [Vec<f64>; 3] = Default::default();
        for c in 0..3 {
            xs_by_ch[c] = (0..k)
                .map(|i| film.data.log_exposure[i] / params.film_render.density_curve_gamma)
                .collect();
            norm_by_ch[c] = (0..k).map(|i| film.normalized_curves[3 * i + c]).collect();
            if dir_on {
                dir_by_ch[c] = (0..k).map(|i| curves0[3 * i + c]).collect();
            }
        }
        Self {
            tc_lut,
            side,
            tc_b,
            dir,
            dir_on,
            xs_by_ch,
            norm_by_ch,
            dir_by_ch,
        }
    }

    pub fn raw(&self, rgb: [f64; 3]) -> [f64; 3] {
        let xyz = self.tc_b.apply(rgb);
        let b = xyz[0] + xyz[1] + xyz[2];
        let denom = b.max(1e-10);
        let xy = [xyz[0] / denom, xyz[1] / denom];
        let tc = tri2quad(xy);
        let mut out = lut2d_cubic_host(self.tc_lut, self.side, tc);
        for v in &mut out {
            *v *= b;
        }
        out
    }

    pub fn develop(&self, raw: [f64; 3]) -> [f64; 3] {
        let mut lr = [0.0; 3];
        let mut c0 = [0.0; 3];
        for c in 0..3 {
            lr[c] = (raw[c].max(0.0) + 1e-10).log10();
            c0[c] = interp_clamped(&self.xs_by_ch[c], &self.norm_by_ch[c], lr[c]);
        }
        if !self.dir_on {
            return c0;
        }
        let mut cmy = [0.0; 3];
        for j in 0..3 {
            let corr = c0[0] * self.dir[j] + c0[1] * self.dir[3 + j] + c0[2] * self.dir[6 + j];
            cmy[j] = interp_clamped(&self.xs_by_ch[j], &self.dir_by_ch[j], lr[j] - corr);
        }
        cmy
    }
}

pub fn film_host_develop(
    params: &Params,
    tc_lut: &[f64],
    side: usize,
    tc_b: Mat3,
    rgb: &[f64],
    n: usize,
) -> Vec<f64> {
    let host = FilmHost::new(params, tc_lut, side, tc_b);
    let mut cmy = vec![0.0; n * 3];
    for i in 0..n {
        let r = host.raw([rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]]);
        let d = host.develop(r);
        cmy[3 * i] = d[0];
        cmy[3 * i + 1] = d[1];
        cmy[3 * i + 2] = d[2];
    }
    cmy
}

#[derive(Clone, Debug, Default)]
pub struct DiConstants {
    pub paper: String,
    pub chd: Vec<f64>,
    pub ixs: Vec<f64>,
    pub curve: InterpTables,
    pub matrix: [f64; 9], // x @ M convention
    pub matrix_fit_rms: f64,
    pub positive_floor: f64,
    pub gamma_green: f64,
    pub density_green_mid: f64,
    pub blue_delta_deg: f64,
    pub blue_kappa: f64,
    pub to_lms: [f64; 9],
    pub from_lms: [f64; 9],
}

fn read_log_t(k: &DiConstants, cmy: [f64; 3]) -> [f64; 3] {
    let mut acc = [0.0; 3];
    for l in 0..NUM_WAVELENGTHS {
        let d = cmy[0] * k.chd[3 * l] + cmy[1] * k.chd[3 * l + 1] + cmy[2] * k.chd[3 * l + 2];
        let t = 10.0_f64.powf(-d);
        for c in 0..3 {
            acc[c] += t * k.ixs[3 * l + c];
        }
    }
    [
        (acc[0].max(0.0) + 1e-10).log10(),
        (acc[1].max(0.0) + 1e-10).log10(),
        (acc[2].max(0.0) + 1e-10).log10(),
    ]
}

fn di_linear(k: &DiConstants, log_t: [f64; 3]) -> [f64; 3] {
    let mut pos = [0.0; 3];
    for c in 0..3 {
        let xs: Vec<f64> = (0..k.curve.k).map(|i| k.curve.x[3 * i + c]).collect();
        let ys: Vec<f64> = (0..k.curve.k).map(|i| k.curve.y[3 * i + c]).collect();
        pos[c] = 10.0_f64.powf(interp_clamped(&xs, &ys, log_t[c])) - k.positive_floor;
    }
    [
        pos[0] * k.matrix[0] + pos[1] * k.matrix[3] + pos[2] * k.matrix[6],
        pos[0] * k.matrix[1] + pos[1] * k.matrix[4] + pos[2] * k.matrix[7],
        pos[0] * k.matrix[2] + pos[1] * k.matrix[5] + pos[2] * k.matrix[8],
    ]
}

pub fn di_constants(
    colour: &Colour,
    blob: &SpkrBlob,
    params: &Params,
    tc_lut: &[f64],
    side: usize,
    tc_b: Mat3,
    film_sensitivity: &[f64],
    log_positive_only: bool,
) -> Result<DiConstants, SpkError> {
    let film = &params.film;
    let paper = &params.di_paper;
    let mut out = DiConstants {
        paper: paper.info.stock.clone(),
        matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        blue_kappa: 1.0,
        to_lms: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        from_lms: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ..DiConstants::default()
    };

    let lamp = standard_illuminant(colour, blob, &paper.info.reference_illuminant)?;
    out.chd = vec![0.0; NUM_WAVELENGTHS * 3];
    out.ixs = vec![0.0; NUM_WAVELENGTHS * 3];
    let mut colsum = [0.0; 3];
    for l in 0..NUM_WAVELENGTHS {
        let mut valid = film.data.base_density[l].is_finite();
        for c in 0..3 {
            valid = valid && film.data.channel_density[3 * l + c].is_finite();
        }
        if !valid {
            continue;
        }
        for c in 0..3 {
            out.chd[3 * l + c] = film.data.channel_density[3 * l + c];
            let s = 10.0_f64.powf(paper.data.log_sensitivity[3 * l + c]);
            let w = if s.is_finite() { s * lamp[l] } else { 0.0 };
            out.ixs[3 * l + c] = w;
            colsum[c] += w;
        }
    }
    if colsum.iter().any(|&v| !(v > 0.0)) {
        return Err(SpkError::InvalidParam(format!(
            "digital intermediate: paper '{}' has no sensitivity where '{}' is defined",
            paper.info.stock, film.info.stock
        )));
    }
    for l in 0..NUM_WAVELENGTHS {
        for c in 0..3 {
            out.ixs[3 * l + c] /= colsum[c];
        }
    }

    let host = FilmHost::new(params, tc_lut, side, tc_b);
    let lo = -14.0_f64;
    let hi = 14.0_f64;
    let step = 0.05_f64;
    let n = ((hi - lo) / step).round() as usize + 1;
    let mut stops = vec![0.0; n];
    let mut dens = vec![0.0; n * 3];
    for i in 0..n {
        stops[i] = lo + step * (i as f64);
        let g = MIDGRAY * 2.0_f64.powf(stops[i]);
        let r = host.raw([g, g, g]);
        let cmy = host.develop(r);
        let lt = read_log_t(&out, cmy);
        for c in 0..3 {
            dens[3 * i + c] = -lt[c];
        }
    }

    {
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;
        let mut m = 0.0;
        for i in 0..n {
            if stops[i] < -2.0 - 1e-9 || stops[i] > 2.0 + 1e-9 {
                continue;
            }
            let xv = stops[i] * 2.0_f64.log10();
            let yv = dens[3 * i + 1];
            sx += xv;
            sy += yv;
            sxx += xv * xv;
            sxy += xv * yv;
            m += 1.0;
        }
        out.gamma_green = (m * sxy - sx * sy) / (m * sxx - sx * sx);
        out.density_green_mid = dens[3 * ((-lo / step).round() as usize) + 1];
    }
    if !(out.gamma_green > 0.05) {
        return Err(SpkError::InvalidParam(format!(
            "digital intermediate: '{}' has no usable neutral contrast",
            film.info.stock
        )));
    }

    out.curve.k = n;
    out.curve.x = vec![0.0; n * 3];
    out.curve.y = vec![0.0; n * 3];
    out.curve.inv = vec![0.0; (n - 1) * 3];
    for r in 0..n {
        let i = n - 1 - r;
        let y = MIDGRAY.log10() + (dens[3 * i + 1] - out.density_green_mid) / DI_CINEON_NEGATIVE_GAMMA;
        for c in 0..3 {
            let mut xv = -dens[3 * i + c];
            if r > 0 {
                xv = xv.max(out.curve.x[3 * (r - 1) + c] + 1e-9);
            }
            out.curve.x[3 * r + c] = xv;
            out.curve.y[3 * r + c] = y;
        }
    }
    for r in 0..(n - 1) {
        for c in 0..3 {
            let dx = out.curve.x[3 * (r + 1) + c] - out.curve.x[3 * r + c];
            out.curve.inv[3 * r + c] = if dx != 0.0 { 1.0 / dx } else { 0.0 };
        }
    }
    out.positive_floor = 10.0_f64.powf(out.curve.y[3 * (n - 1) + 1]);

    if log_positive_only {
        return Ok(out);
    }

    let (spectra, dims, _) = blob.get_f64("hanatos/spectra_lut")?;
    let weights = film_sensitivity;
    let ref_ill = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
    let cmfs = colour.cmfs_1931_2deg();
    let mut e_white = [0.0; 3];
    let mut x_white = [0.0; 3];
    for l in 0..NUM_WAVELENGTHS {
        for c in 0..3 {
            e_white[c] += ref_ill[l] * weights[3 * l + c];
            x_white[c] += ref_ill[l] * cmfs[3 * l + c];
        }
    }
    let ref_xy = Colour::xyz_to_xy(x_white);
    let xyz_to_work = colour.matrix_xyz_to_rgb(&params.io.output_color_space, Some(ref_xy), "CAT02")?;

    let mut g_mat = [[0.0; 3]; 3];
    let mut b_mat = [[0.0; 3]; 3];
    let mut used = 0usize;
    let cells = (dims[0] as usize) * (dims[1] as usize);
    for cell in 0..cells {
        let sp = &spectra[cell * NUM_WAVELENGTHS..(cell + 1) * NUM_WAVELENGTHS];
        let mut e = [0.0; 3];
        let mut x_xyz = [0.0; 3];
        for l in 0..NUM_WAVELENGTHS {
            for c in 0..3 {
                e[c] += sp[l] * weights[3 * l + c];
                x_xyz[c] += sp[l] * cmfs[3 * l + c];
            }
        }
        let sum = x_xyz[0] + x_xyz[1] + x_xyz[2];
        if !(x_xyz[1] > 1e-9) || !(sum > 0.0) || !(e[0] > 0.0 && e[1] > 0.0 && e[2] > 0.0) {
            continue;
        }
        if !di_inside_pointer(x_xyz[0] / sum, x_xyz[1] / sum) {
            continue;
        }
        let mut en = [0.0; 3];
        let mut xn = [0.0; 3];
        for c in 0..3 {
            en[c] = e[c] / e_white[c] / (x_xyz[1] / x_white[1]);
            xn[c] = x_xyz[c] / x_xyz[1];
        }
        let r = xyz_to_work.apply(xn);
        for a in 0..3 {
            for b in 0..3 {
                g_mat[a][b] += en[a] * en[b];
                b_mat[a][b] += en[a] * r[b];
            }
        }
        used += 1;
    }
    if used < 100 {
        return Err(SpkError::InvalidParam(
            "digital intermediate: too few spectra to fit colour step".into(),
        ));
    }
    let gi = Mat3 { m: g_mat }
        .inverse()
        .ok_or_else(|| SpkError::Other("DI G matrix singular".into()))?;
    let gi1 = gi.apply([1.0, 1.0, 1.0]);
    let denom = gi1[0] + gi1[1] + gi1[2];
    let mut m_fit = [[0.0; 3]; 3];
    for j in 0..3 {
        let b_col = [b_mat[0][j], b_mat[1][j], b_mat[2][j]];
        let m0 = gi.apply(b_col);
        let lam = (1.0 - (m0[0] + m0[1] + m0[2])) / denom;
        for i in 0..3 {
            m_fit[j][i] = m0[i] + lam * gi1[i];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            out.matrix[3 * i + j] = m_fit[j][i];
        }
    }

    let d65 = standard_illuminant(colour, blob, "D65")?;
    let d65_xy = illuminant_to_xy(colour, &d65);
    let work_to_xyz65 = colour.matrix_rgb_to_xyz(&params.io.output_color_space, Some(d65_xy), "CAT02")?;
    let lms = Mat3::from_row_major_slice(&OK_M1).mul_mat(&work_to_xyz65);
    out.to_lms = lms.to_row_major();
    out.from_lms = lms
        .inverse()
        .unwrap_or_else(Mat3::identity)
        .to_row_major();

    let work_to_input =
        colour.matrix_rgb_to_rgb(&params.io.output_color_space, &params.io.input_color_space, "CAT02")?;
    let lms_to_work = Mat3::from_row_major_slice(&out.from_lms);
    let mut sw = 0.0;
    let mut sdh = 0.0;
    let mut slogc = 0.0;
    for l_val in [0.50, 0.62, 0.74] {
        for c_val in [0.06, 0.10, 0.14, 0.18] {
            let mut h = DI_BLUE_HUE_CENTRE - DI_BLUE_HUE_HALF_WIDTH - 20.0;
            while h <= DI_BLUE_HUE_CENTRE + DI_BLUE_HUE_HALF_WIDTH + 20.0 + 1e-9 {
                let rad = h.to_radians();
                let lab = [l_val, c_val * rad.cos(), c_val * rad.sin()];
                let l_ = mul3(&OK_M2_INV, lab);
                let lms_v = [l_[0].powi(3), l_[1].powi(3), l_[2].powi(3)];
                let work = lms_to_work.apply(lms_v);
                let inp = work_to_input.apply(work);
                if inp[0] > 0.0 && inp[1] > 0.0 && inp[2] > 0.0 {
                    let raw = host.raw(inp);
                    let cmy = host.develop(raw);
                    let lt = read_log_t(&out, cmy);
                    let lin = di_linear(&out, lt);
                    let lab_in = oklab_with_lms(&out.to_lms, work);
                    let lab_out = oklab_with_lms(&out.to_lms, lin);
                    let c_in = lab_in[1].hypot(lab_in[2]);
                    let c_out = lab_out[1].hypot(lab_out[2]);
                    let h_in = lab_in[2].atan2(lab_in[1]).to_degrees();
                    let h_out = lab_out[2].atan2(lab_out[1]).to_degrees();
                    let w = blue_weight(h_out, c_out) * c_out;
                    if w > 0.0 && c_in > 0.0 {
                        sw += w;
                        sdh += w * wrap180(h_in - h_out);
                        slogc += w * (c_in / c_out).ln();
                    }
                }
                h += 7.5;
            }
        }
    }
    if sw > 0.0 {
        out.blue_delta_deg = (sdh / sw).clamp(-30.0, 30.0);
        out.blue_kappa = (slogc / sw).exp().clamp(0.5, 1.5);
    }

    Ok(out)
}

pub fn di_live_offsets(params: &Params) -> [f64; 3] {
    let k = -(params.enlarger.print_exposure.max(1e-6).log10());
    let stop = 2.0_f64.log10();
    let cc = params.enlarger.filter_shift_scale;
    [
        k,
        k + params.enlarger.m_filter_shift * cc * 0.03 * stop,
        k + params.enlarger.y_filter_shift * cc * 0.05 * stop,
    ]
}

// ---------------------------------------------------------------------------
// Minilab 65^3 LUTs (`.lut3d.zst`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct MinilabTable {
    pub side: u32,
    pub lo: [f32; 3],
    pub inv_span: [f32; 3],
    pub values: Vec<f32>, // 65 * 65 * 65 * 3
}

impl MinilabTable {
    pub fn is_valid(&self) -> bool {
        self.side == 65 && !self.values.is_empty()
    }
}

#[derive(Clone, Debug)]
pub struct MinilabCatalog {
    index: Value,
}

fn fnv_hex(bytes: &[u8]) -> String {
    format!("{:016x}", fnv1a64(bytes))
}

fn profile_hash_matches(stock: &str, raw: &[u8], expected_hex: &str) -> bool {
    if fnv_hex(raw) == expected_hex {
        return true;
    }
    // Git autocrlf normalization fallback on Windows + equivalent upstream profile hash pin:
    let mut lf = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\r' && i + 1 < raw.len() && raw[i + 1] == b'\n' {
            lf.push(b'\n');
            i += 2;
        } else {
            lf.push(raw[i]);
            i += 1;
        }
    }
    let lf_hex = fnv_hex(&lf);
    lf_hex == expected_hex
        || super::edr_tables::matches_equivalent_upstream_profile_hash(stock, &lf_hex, expected_hex)
}

impl MinilabCatalog {
    pub fn open(locator: &AssetLocator) -> Result<Self, SpkError> {
        let idx_path = locator
            .spektralab_assets_dir()
            .join("luts")
            .join("minilab")
            .join("index.json");
        if !idx_path.is_file() {
            return Ok(Self {
                index: Value::Null,
            });
        }
        let txt = std::fs::read_to_string(&idx_path)?;
        let index: Value = serde_json::from_str(&txt)
            .map_err(|e| SpkError::Asset(format!("minilab/index.json: {e}")))?;
        Ok(Self { index })
    }

    pub fn load(
        &self,
        locator: &AssetLocator,
        film: &str,
        paper: &str,
        space: &str,
    ) -> Result<Option<MinilabTable>, SpkError> {
        let Some(pairs) = self.index.get("pairs").and_then(Value::as_object) else {
            return Ok(None);
        };
        let key = format!("{film}|{paper}");
        let Some(pair) = pairs.get(&key) else {
            return Ok(None);
        };
        let space_key = if space == "sRGB" { "sRGB" } else { "ProPhoto RGB" };
        let Some(entry) = pair.get(space_key) else {
            return Ok(None);
        };
        let file_name = entry
            .get("file")
            .and_then(Value::as_str)
            .ok_or_else(|| SpkError::Asset("minilab entry missing 'file'".into()))?;
        if entry.get("side").and_then(Value::as_u64) != Some(65) {
            return Err(SpkError::Asset("minilab side != 65".into()));
        }

        for (stock, h_key, b_key) in [
            (film, "film_hash", "film_base_hash"),
            (paper, "paper_hash", "paper_base_hash"),
        ] {
            if let Some(want_hash) = entry.get(h_key).and_then(Value::as_str) {
                let p_path = locator
                    .resolve_stock_profile_json(stock)
                    .ok_or_else(|| SpkError::Asset(format!("minilab profile '{stock}' missing")))?;
                let raw = std::fs::read(&p_path)?;
                if !profile_hash_matches(stock, &raw, want_hash) {
                    return Err(SpkError::Asset(format!(
                        "minilab profile identity changed for '{stock}'"
                    )));
                }
                if let Some(want_base) = entry.get(b_key).and_then(Value::as_str) {
                    let prof_json: Value = serde_json::from_slice(&raw)
                        .map_err(|e| SpkError::Asset(format!("minilab base parse: {e}")))?;
                    let base = prof_json
                        .get("derived_from")
                        .and_then(Value::as_str)
                        .ok_or_else(|| SpkError::Asset("minilab expected derived_from".into()))?;
                    let b_path = locator
                        .resolve_stock_profile_json(base)
                        .ok_or_else(|| SpkError::Asset(format!("minilab base '{base}' missing")))?;
                    let b_raw = std::fs::read(&b_path)?;
                    if !profile_hash_matches(base, &b_raw, want_base) {
                        return Err(SpkError::Asset(format!(
                            "minilab base profile identity changed for '{base}'"
                        )));
                    }
                }
            }
        }

        let dir = locator.spektralab_assets_dir().join("luts").join("minilab");
        let raw_path = dir.join(file_name);
        let zst_path = dir.join(format!("{file_name}.zst"));
        let bytes = if raw_path.is_file() {
            std::fs::read(&raw_path)?
        } else if zst_path.is_file() {
            let compressed = std::fs::read(&zst_path)?;
            let mut cursor = std::io::Cursor::new(&compressed);
            let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut cursor)
                .map_err(|e| SpkError::Asset(format!("minilab zstd init '{file_name}': {e}")))?;
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .map_err(|e| SpkError::Asset(format!("minilab zstd decode '{file_name}': {e}")))?;
            out
        } else {
            return Err(SpkError::Asset(format!("minilab LUT '{file_name}' missing")));
        };

        let expected = 28 + 65usize * 65 * 65 * 3 * 4;
        if bytes.len() != expected {
            return Err(SpkError::Asset(format!(
                "minilab '{file_name}' size {} != {expected}",
                bytes.len()
            )));
        }
        if let Some(want_lut_hash) = entry.get("hash").and_then(Value::as_str) {
            if fnv_hex(&bytes) != want_lut_hash {
                return Err(SpkError::Asset(format!(
                    "minilab '{file_name}' hash mismatch"
                )));
            }
        }

        let side = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        for c in 0..3 {
            lo[c] = f32::from_le_bytes(bytes[4 + 4 * c..8 + 4 * c].try_into().unwrap());
            hi[c] = f32::from_le_bytes(bytes[16 + 4 * c..20 + 4 * c].try_into().unwrap());
        }
        let inv_span = [
            1.0 / (hi[0] - lo[0]),
            1.0 / (hi[1] - lo[1]),
            1.0 / (hi[2] - lo[2]),
        ];
        let count = 65usize * 65 * 65 * 3;
        let mut values = Vec::with_capacity(count);
        for i in 0..count {
            let off = 28 + i * 4;
            values.push(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()));
        }
        Ok(Some(MinilabTable {
            side,
            lo,
            inv_span,
            values,
        }))
    }
}

// ---------------------------------------------------------------------------
// 33^3 Display P3 Stock-Preview LUTs (`print_lut.cpp`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PrintLut {
    pub stock: String,
    pub paired_film: String,
    pub declared_pairing: bool,
    pub size: u32,
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    pub inv_span: [f32; 3],
    pub table: Vec<f32>, // 33 * 33 * 33 * 3
}

#[derive(Clone, Debug)]
struct PrintLutMeta {
    paired_film: String,
    declared_pairing: bool,
    size: u32,
}

#[derive(Clone, Debug, Default)]
pub struct PrintLutLibrary {
    index: HashMap<String, PrintLutMeta>,
}

impl PrintLutLibrary {
    pub fn open(locator: &AssetLocator) -> Result<Self, SpkError> {
        let p = locator.spektralab_assets_dir().join("print_luts.json");
        if !p.is_file() {
            return Ok(Self::default());
        }
        let txt = std::fs::read_to_string(&p)?;
        let root: Value =
            serde_json::from_str(&txt).map_err(|e| SpkError::Asset(format!("print_luts.json: {e}")))?;
        let obj = root
            .as_object()
            .ok_or_else(|| SpkError::Asset("print_luts.json expected object".into()))?;
        let mut index = HashMap::new();
        for (k, v) in obj {
            let size = v.get("lut_size").and_then(Value::as_u64).unwrap_or(0) as u32;
            let paired_film = v
                .get("paired_film")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let declared_pairing = v
                .get("declared_pairing")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if size > 1 && !paired_film.is_empty() {
                index.insert(
                    k.clone(),
                    PrintLutMeta {
                        paired_film,
                        declared_pairing,
                        size,
                    },
                );
            }
        }
        Ok(Self { index })
    }

    pub fn load(&self, blob: &SpkrBlob, stock: &str) -> Result<PrintLut, SpkError> {
        let meta = self.index.get(stock).ok_or_else(|| {
            SpkError::InvalidParam(format!(
                "no shipped print-preview LUT for print stock '{stock}'"
            ))
        })?;
        let s = meta.size;
        let (table, dims, ndim) = blob.get_f32(&format!("print_lut/{stock}"))?;
        if ndim != 4 || dims[0] != s || dims[1] != s || dims[2] != s || dims[3] != 3 {
            return Err(SpkError::Asset(format!("print_lut/{stock}: unexpected shape")));
        }
        let (axes, adims, andim) = blob.get_f64(&format!("print_lut_axes/{stock}"))?;
        if andim != 2 || adims[0] != 3 || adims[1] != s {
            return Err(SpkError::Asset(format!(
                "print_lut_axes/{stock}: unexpected shape"
            )));
        }
        let mut lo = [0.0f32; 3];
        let mut hi = [0.0f32; 3];
        let mut inv_span = [0.0f32; 3];
        for c in 0..3 {
            let l = axes[c * (s as usize)];
            let h = axes[c * (s as usize) + (s as usize - 1)];
            if !(h > l) {
                return Err(SpkError::Asset(format!(
                    "print_lut_axes/{stock}: non-increasing axis"
                )));
            }
            lo[c] = l as f32;
            hi[c] = h as f32;
            inv_span[c] = (1.0 / (h - l)) as f32;
        }
        Ok(PrintLut {
            stock: stock.to_owned(),
            paired_film: meta.paired_film.clone(),
            declared_pairing: meta.declared_pairing,
            size: s,
            lo,
            hi,
            inv_span,
            table,
        })
    }
}

// ---------------------------------------------------------------------------
// Oklab NegativeHue (`negative_hue.cpp`)
// ---------------------------------------------------------------------------

pub const NEG_HUE_CHROMA_LO: f64 = 0.005;
pub const NEG_HUE_CHROMA_HI: f64 = 0.020;
pub const NEG_HUE_UNRELIABILITY: f64 = 0.5;
pub const NEG_HUE_WEIGHT_FLOOR: f64 = 0.02;
pub const NEG_HUE_GAMUT_KNEE: f64 = 0.85;
pub const NEG_HUE_GAMUT_HUES: u32 = 120;
pub const NEG_HUE_GAMUT_LEVELS: u32 = 48;
pub const NEG_HUE_MAP_SIDE: u32 = 160;
pub const NEG_HUE_LAYER_SAMPLES: u32 = 1024;
pub const NEG_HUE_LIGHTNESS: f64 = 0.5687;

#[derive(Clone, Debug, Default)]
pub struct NegativeHue {
    pub inverse: InterpTables,
    pub unreliability: Vec<f64>,
    pub layers: Vec<f64>, // (1024 * 3 * 2)
    pub layer_lo: [f64; 3],
    pub layer_scale: [f64; 3],
    pub gamma_ref: [f64; 3],
    pub neutral: [f64; 3],
    pub map: Vec<f64>, // (160 * 160 * 2)
    pub scan_to_d65: [f64; 9],
    pub d65_to_scan: [f64; 9],
    pub gamut: Vec<f64>, // (48 * 120)
    pub gamut_l_lo: f64,
    pub gamut_l_hi: f64,
}

fn read_knots_nh(k: &NegativeHue, c: usize, density: f64) -> (f64, f64) {
    let n = k.inverse.k;
    let x_at = |i: usize| k.inverse.x[3 * i + c];
    let y_at = |i: usize| k.inverse.y[3 * i + c];
    let u_at = |i: usize| k.unreliability[3 * i + c];
    if !(density > x_at(0)) {
        return (y_at(0), u_at(0));
    }
    if density >= x_at(n - 1) {
        return (y_at(n - 1), u_at(n - 1));
    }
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if x_at(mid) <= density {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let low = lo - 1;
    let t = (density - x_at(low)) * k.inverse.inv[3 * low + c];
    (
        y_at(low) + t * (y_at(low + 1) - y_at(low)),
        u_at(low) + t * (u_at(low + 1) - u_at(low)),
    )
}

fn read_layer_nh(k: &NegativeHue, c: usize, density: f64) -> (f64, f64) {
    let n = NEG_HUE_LAYER_SAMPLES as usize;
    let f = ((density - k.layer_lo[c]) * k.layer_scale[c]).clamp(0.0, (n - 1) as f64);
    let j = (f as usize).min(n - 2);
    let t = f - (j as f64);
    let idx0 = (j * 3 + c) * 2;
    let idx1 = ((j + 1) * 3 + c) * 2;
    (
        k.layers[idx0] + t * (k.layers[idx1] - k.layers[idx0]),
        k.layers[idx0 + 1] + t * (k.layers[idx1 + 1] - k.layers[idx0 + 1]),
    )
}

fn scan_xyz_host(k: &SpectralConstants, cmy: [f64; 3]) -> [f64; 3] {
    const LOG2_OF_10: f64 = 3.321928094887362;
    let mut xyz = [0.0; 3];
    for l in 0..NUM_WAVELENGTHS {
        let d = k.base_density[l]
            + cmy[0] * k.channel_density[3 * l]
            + cmy[1] * k.channel_density[3 * l + 1]
            + cmy[2] * k.channel_density[3 * l + 2];
        let t = (-d * LOG2_OF_10).exp2();
        for c in 0..3 {
            xyz[c] += t * k.illum_x_sens[3 * l + c];
        }
    }
    xyz
}

pub fn negative_hue_constants(
    colour: &Colour,
    blob: &SpkrBlob,
    params: &Params,
    tc_lut: &[f64],
    tc_lut_side: usize,
    tc_b: Mat3,
    scan: &SpectralConstants,
    scan_illuminant_xy: [f64; 2],
    paper_curves: &[f64],
) -> Result<NegativeHue, SpkError> {
    let film = &params.film;
    let k = film.data.n_exposure;
    if k < 8 || film.normalized_curves.len() < k * 3 {
        return Err(SpkError::InvalidParam(format!(
            "negative hue: film '{}' has no usable density curves",
            film.info.stock
        )));
    }

    let mut out = NegativeHue {
        inverse: InterpTables {
            k,
            x: vec![0.0; k * 3],
            y: vec![0.0; k * 3],
            inv: vec![0.0; (k - 1) * 3],
        },
        unreliability: vec![0.0; k * 3],
        layer_scale: [1.0; 3],
        gamma_ref: [1.0; 3],
        neutral: [1.0; 3],
        gamut_l_hi: 1.0,
        ..NegativeHue::default()
    };

    let gamma = params.film_render.density_curve_gamma;
    let w = (k / 64).max(2);
    for c in 0..3 {
        let mut d = vec![0.0; k];
        let mut x = vec![0.0; k];
        let mut slope = vec![0.0; k];
        for i in 0..k {
            x[i] = film.data.log_exposure[i] / gamma;
            let mut v = film.normalized_curves[3 * i + c];
            if !v.is_finite() {
                v = if i > 0 { d[i - 1] } else { 0.0 };
            }
            d[i] = if i > 0 { v.max(d[i - 1] + 1e-7) } else { v };
        }
        let mut peak = 0.0_f64;
        for i in 0..k {
            let a = i.saturating_sub(w);
            let b = (i + w).min(k - 1);
            slope[i] = (d[b] - d[a]) / (x[b] - x[a]).max(1e-12);
            peak = peak.max(slope[i]);
        }
        let mut straight: Vec<f64> = slope.iter().copied().filter(|&s| s >= 0.5 * peak).collect();
        straight.sort_by(|a, b| a.total_cmp(b));
        let ref_slope = if straight.is_empty() {
            1.0
        } else {
            straight[straight.len() / 2]
        };
        out.gamma_ref[c] = ref_slope;
        for i in 0..k {
            out.inverse.x[3 * i + c] = d[i];
            out.inverse.y[3 * i + c] = x[i];
            out.unreliability[3 * i + c] =
                (ref_slope / slope[i].max(ref_slope / 101.0) - 1.0).clamp(0.0, 100.0);
        }
        for i in 0..(k - 1) {
            out.inverse.inv[3 * i + c] = 1.0 / (d[i + 1] - d[i]);
        }
    }

    let n_ls = NEG_HUE_LAYER_SAMPLES as usize;
    out.layers = vec![0.0; n_ls * 3 * 2];
    for c in 0..3 {
        let d0 = out.inverse.x[c];
        let d1 = out.inverse.x[3 * (k - 1) + c];
        out.layer_lo[c] = d0;
        out.layer_scale[c] = ((n_ls - 1) as f64) / (d1 - d0).max(1e-9);
        for j in 0..n_ls {
            let density = d0 + (d1 - d0) * (j as f64) / ((n_ls - 1) as f64);
            let (le, u) = read_knots_nh(&out, c, density);
            out.layers[(j * 3 + c) * 2] = le;
            out.layers[(j * 3 + c) * 2 + 1] = u;
        }
    }

    let d65 = standard_illuminant(colour, blob, "D65")?;
    let d65_xy = illuminant_to_xy(colour, &d65);
    let in_to_xyz = colour.matrix_rgb_to_xyz(&params.io.input_color_space, Some(d65_xy), "CAT02")?;
    let xyz_to_in = in_to_xyz.inverse().unwrap_or_else(Mat3::identity);

    const NH: usize = 180;
    const NC: usize = 56;
    const DC: f64 = 0.0075;
    let n_pts = NH * NC + 1;
    let mut rgb = vec![0.0; n_pts * 3];
    let mut ab = vec![0.0; n_pts * 2];
    let mut valid = vec![false; n_pts];
    let idx_fn = |ih: usize, ic: usize| -> usize {
        if ic == 0 {
            0
        } else {
            1 + (ic - 1) * NH + (ih % NH)
        }
    };
    for ic in 0..=NC {
        let max_ih = if ic == 0 { 1 } else { NH };
        for ih in 0..max_ih {
            let i = idx_fn(ih, ic);
            let h = (ih as f64) * 2.0 * std::f64::consts::PI / (NH as f64);
            let c_val = DC * (ic as f64);
            let lab = [NEG_HUE_LIGHTNESS, c_val * h.cos(), c_val * h.sin()];
            let xyz = xyz_from_oklab(lab);
            let sum = xyz[0] + xyz[1] + xyz[2];
            valid[i] = xyz[0] > 0.0 && xyz[1] > 1e-6 && xyz[2] > 0.0 && sum > 0.0;
            if valid[i] {
                let r = xyz_to_in.apply(xyz);
                rgb[3 * i] = r[0];
                rgb[3 * i + 1] = r[1];
                rgb[3 * i + 2] = r[2];
            } else {
                rgb[3 * i] = 0.184;
                rgb[3 * i + 1] = 0.184;
                rgb[3 * i + 2] = 0.184;
            }
            ab[2 * i] = lab[1];
            ab[2 * i + 1] = lab[2];
        }
    }

    let cmy = film_host_develop(params, tc_lut, tc_lut_side, tc_b, &rgb, n_pts);
    let mut ec = vec![0.0; n_pts * 2];
    for i in 0..n_pts {
        let mut e = [0.0; 3];
        for c in 0..3 {
            let (le, _) = read_layer_nh(&out, c, cmy[3 * i + c]);
            e[c] = 10.0_f64.powf(le);
        }
        if i == 0 {
            out.neutral = e;
        }
        let mut sum = 0.0;
        for c in 0..3 {
            e[c] /= out.neutral[c];
            sum += e[c];
        }
        if !(sum > 0.0) || !sum.is_finite() {
            valid[i] = false;
            continue;
        }
        ec[2 * i] = e[0] / sum;
        ec[2 * i + 1] = e[1] / sum;
    }

    let s = NEG_HUE_MAP_SIDE as usize;
    out.map = vec![0.0; s * s * 2];
    let mut best = vec![-1.0_f64; s * s];
    let s_m1 = (s - 1) as f64;
    let mut raster = |ia: usize, ib: usize, ic: usize| {
        if !valid[ia] || !valid[ib] || !valid[ic] {
            return;
        }
        let (ax, ay) = (ec[2 * ia] * s_m1, ec[2 * ia + 1] * s_m1);
        let (bx, by) = (ec[2 * ib] * s_m1, ec[2 * ib + 1] * s_m1);
        let (cx, cy) = (ec[2 * ic] * s_m1, ec[2 * ic + 1] * s_m1);
        let det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
        if det.abs() < 1e-14 {
            return;
        }
        let x0 = (ax.min(bx).min(cx) - 1e-9).ceil().max(0.0) as isize;
        let x1 = (ax.max(bx).max(cx) + 1e-9).floor().min(s_m1) as isize;
        let y0 = (ay.min(by).min(cy) - 1e-9).ceil().max(0.0) as isize;
        let y1 = (ay.max(by).max(cy) + 1e-9).floor().min(s_m1) as isize;
        for x in x0..=x1 {
            for y in y0..=y1 {
                let xf = x as f64;
                let yf = y as f64;
                let u = ((xf - ax) * (cy - ay) - (cx - ax) * (yf - ay)) / det;
                let v = ((bx - ax) * (yf - ay) - (xf - ax) * (by - ay)) / det;
                if u < -1e-7 || v < -1e-7 || u + v > 1.0 + 1e-7 {
                    continue;
                }
                let a = ab[2 * ia] + u * (ab[2 * ib] - ab[2 * ia]) + v * (ab[2 * ic] - ab[2 * ia]);
                let b = ab[2 * ia + 1]
                    + u * (ab[2 * ib + 1] - ab[2 * ia + 1])
                    + v * (ab[2 * ic + 1] - ab[2 * ia + 1]);
                let chroma = a.hypot(b);
                let cell = (x as usize) * s + (y as usize);
                if best[cell] >= 0.0 && best[cell] <= chroma {
                    continue;
                }
                best[cell] = chroma;
                out.map[2 * cell] = a;
                out.map[2 * cell + 1] = b;
            }
        }
    };

    for ic in 0..NC {
        for ih in 0..NH {
            let p00 = idx_fn(ih, ic);
            let p01 = idx_fn(ih + 1, ic);
            let p10 = idx_fn(ih, ic + 1);
            let p11 = idx_fn(ih + 1, ic + 1);
            if ic == 0 {
                raster(p00, p10, p11);
            } else {
                raster(p00, p10, p11);
                raster(p00, p11, p01);
            }
        }
    }

    let mut frontier: Vec<usize> = (0..(s * s)).filter(|&c| best[c] >= 0.0).collect();
    let mut next = Vec::new();
    while !frontier.is_empty() {
        next.clear();
        for &c in &frontier {
            let x = (c / s) as isize;
            let y = (c % s) as isize;
            for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                if nx < 0 || ny < 0 || nx >= (s as isize) || ny >= (s as isize) {
                    continue;
                }
                let m = (nx as usize) * s + (ny as usize);
                if best[m] >= 0.0 {
                    continue;
                }
                best[m] = best[c];
                out.map[2 * m] = out.map[2 * c];
                out.map[2 * m + 1] = out.map[2 * c + 1];
                next.push(m);
            }
        }
        std::mem::swap(&mut frontier, &mut next);
    }

    let k_paper = paper_curves.len() / 3;
    let mut lo = [1e30_f64; 3];
    let mut hi = [-1e30_f64; 3];
    for i in 0..k_paper {
        for c in 0..3 {
            let v = paper_curves[3 * i + c];
            if v.is_finite() {
                lo[c] = lo[c].min(v);
                hi[c] = hi[c].max(v);
            }
        }
    }

    let cat = colour.matrix_chromatic_adaptation(scan_illuminant_xy, d65_xy, "CAT02")?;
    out.scan_to_d65 = cat.to_row_major();
    out.d65_to_scan = cat.inverse().unwrap_or_else(Mat3::identity).to_row_major();

    let nh = NEG_HUE_GAMUT_HUES as usize;
    let nl = NEG_HUE_GAMUT_LEVELS as usize;
    let to65 = Mat3::from_row_major_slice(&out.scan_to_d65);
    let lab_of = |cmy_v: [f64; 3]| -> [f64; 3] {
        let xyz = scan_xyz_host(scan, cmy_v);
        let x65 = to65.apply(xyz);
        oklab_from_xyz(x65)
    };
    let lab_white = lab_of(lo);
    let lab_black = lab_of(hi);
    out.gamut_l_lo = lab_black[0];
    out.gamut_l_hi = lab_white[0];
    let l_span = (out.gamut_l_hi - out.gamut_l_lo).max(1e-6);
    out.gamut = vec![-1.0; nl * nh];

    const S_FACE: usize = 40;
    let mut face = vec![[0.0; 3]; (S_FACE + 1) * (S_FACE + 1)];
    for axis in 0..3 {
        for end in 0..2 {
            let a1 = (axis + 1) % 3;
            let a2 = (axis + 2) % 3;
            for i in 0..=S_FACE {
                for j in 0..=S_FACE {
                    let mut cmy_v = [0.0; 3];
                    cmy_v[axis] = if end == 1 { hi[axis] } else { lo[axis] };
                    cmy_v[a1] = lo[a1] + (hi[a1] - lo[a1]) * (i as f64) / (S_FACE as f64);
                    cmy_v[a2] = lo[a2] + (hi[a2] - lo[a2]) * (j as f64) / (S_FACE as f64);
                    let lab = lab_of(cmy_v);
                    face[i * (S_FACE + 1) + j] = [
                        lab[0],
                        lab[1].hypot(lab[2]),
                        lab[2].atan2(lab[1]).to_degrees(),
                    ];
                }
            }
            let mut raster_face = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
                if a[1] < 1e-4 || b[1] < 1e-4 || c[1] < 1e-4 {
                    return;
                }
                let h0 = a[2];
                let h1 = h0 + wrap180(b[2] - h0);
                let h2 = h0 + wrap180(c[2] - h0);
                let hmin = h0.min(h1).min(h2);
                let hmax = h0.max(h1).max(h2);
                if hmax - hmin > 90.0 {
                    return;
                }
                let step_h = 360.0 / (nh as f64);
                let lmin = a[0].min(b[0]).min(c[0]);
                let lmax = a[0].max(b[0]).max(c[0]);
                let ih0 = (hmin / step_h - 1e-9).ceil() as isize;
                let ih1 = (hmax / step_h + 1e-9).floor() as isize;
                let il0 = ((lmin - out.gamut_l_lo) / l_span * ((nl - 1) as f64) - 1e-9)
                    .ceil()
                    .max(0.0) as usize;
                let il1 = ((lmax - out.gamut_l_lo) / l_span * ((nl - 1) as f64) + 1e-9)
                    .floor()
                    .clamp(0.0, (nl - 1) as f64) as usize;
                let det = (h1 - h0) * (c[0] - a[0]) - (h2 - h0) * (b[0] - a[0]);
                if det.abs() < 1e-12 {
                    return;
                }
                for ih in ih0..=ih1 {
                    for il in il0..=il1 {
                        let h = (ih as f64) * step_h;
                        let l_v = out.gamut_l_lo + l_span * (il as f64) / ((nl - 1) as f64);
                        let u = ((h - h0) * (c[0] - a[0]) - (h2 - h0) * (l_v - a[0])) / det;
                        let v = ((h1 - h0) * (l_v - a[0]) - (h - h0) * (b[0] - a[0])) / det;
                        if u < -1e-6 || v < -1e-6 || u + v > 1.0 + 1e-6 {
                            continue;
                        }
                        let chroma = a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]);
                        let col = ih.rem_euclid(nh as isize) as usize;
                        let cell = &mut out.gamut[il * nh + col];
                        *cell = cell.max(chroma);
                    }
                }
            };
            for i in 0..S_FACE {
                for j in 0..S_FACE {
                    let p00 = face[i * (S_FACE + 1) + j];
                    let p01 = face[i * (S_FACE + 1) + j + 1];
                    let p10 = face[(i + 1) * (S_FACE + 1) + j];
                    let p11 = face[(i + 1) * (S_FACE + 1) + j + 1];
                    raster_face(p00, p10, p01);
                    raster_face(p11, p01, p10);
                }
            }
        }
    }

    for ih in 0..nh {
        let mut col: Vec<f64> = (0..nl).map(|il| out.gamut[il * nh + ih]).collect();
        col[0] = 0.0;
        col[nl - 1] = 0.0;
        let mut prev = 0usize;
        for il in 1..nl {
            if col[il] < 0.0 {
                continue;
            }
            for m in (prev + 1)..il {
                col[m] = col[prev] + (col[il] - col[prev]) * ((m - prev) as f64) / ((il - prev) as f64);
            }
            prev = il;
        }
        for il in 0..nl {
            out.gamut[il * nh + ih] = col[il];
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Slide HDR Scan (`scan_hdr.cpp`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ScanHdrModel {
    pub active: bool,
    pub stretch: bool,
    pub headroom: f64,
    pub output_scale: f64,
    pub y_white: f64,
    pub y_target: f64,
    pub y_reached: f64,
    pub tint: f64,
    pub lift: [f64; 3],
    pub knee: [f64; 3],
    pub delta: [f64; 3],
    pub shifted_ok: [bool; 3],
    pub density_at_knee: [f64; 3],
    pub density_min: [f64; 3],
    pub hdr_min: [f64; 3],
    pub develop: Vec<f64>,
}

impl ScanHdrModel {
    pub const KAPPA: f64 = 0.5;
    pub const PAGE_WHITE: f64 = 1.0;

    pub fn scan_table_f32(&self) -> [f32; 6] {
        let mut out = [0.0f32; 6];
        for c in 0..3 {
            let dk = self.density_at_knee[c];
            out[2 * c] = dk as f32;
            out[2 * c + 1] = ((dk - self.hdr_min[c]) / (dk - self.density_min[c])) as f32;
        }
        out
    }
}

fn np_gradient(d: &[f64], x: &[f64]) -> Vec<f64> {
    let k = d.len();
    let mut g = vec![0.0; k];
    if k < 2 {
        return g;
    }
    g[0] = (d[1] - d[0]) / (x[1] - x[0]);
    g[k - 1] = (d[k - 1] - d[k - 2]) / (x[k - 1] - x[k - 2]);
    for i in 1..(k - 1) {
        let hd = x[i] - x[i - 1];
        let hs = x[i + 1] - x[i];
        let a = -hs / (hd * (hd + hs));
        let b = (hs - hd) / (hd * hs);
        let c = hd / (hs * (hd + hs));
        g[i] = a * d[i - 1] + b * d[i] + c * d[i + 1];
    }
    g
}

pub fn build_scan_hdr(
    log_exposure: &[f64],
    curves: &[f64],
    scan_spec: &SpectralConstants,
    stretch: bool,
    headroom_in: f64,
    output_scale: f64,
) -> Result<ScanHdrModel, SpkError> {
    let k = log_exposure.len();
    if k < 8 || curves.len() != k * 3 {
        return Err(SpkError::InvalidParam("scan_hdr: invalid curves".into()));
    }
    let mut model = ScanHdrModel {
        active: true,
        stretch,
        headroom: headroom_in,
        output_scale,
        ..ScanHdrModel::default()
    };

    let mut base = [curves[0], curves[1], curves[2]];
    for i in 0..k {
        for c in 0..3 {
            base[c] = base[c].min(curves[3 * i + c]);
        }
    }
    let white = scan_xyz_host(scan_spec, base);
    model.y_white = white[1];
    if !(white[0] > 0.0 && white[1] > 0.0 && white[2] > 0.0) {
        return Err(SpkError::InvalidParam("scan_hdr: clear base scans black".into()));
    }
    if model.stretch {
        model.headroom = ScanHdrModel::PAGE_WHITE / model.y_white;
    }
    model.y_target = model.headroom * model.y_white;
    if !(model.headroom > 1.0) {
        model.active = false;
        return Ok(model);
    }

    let goal = [
        (model.headroom * white[0]).ln(),
        (model.headroom * white[1]).ln(),
        (model.headroom * white[2]).ln(),
    ];
    let residual = |l_vec: [f64; 3]| -> ([f64; 3], f64) {
        let cmy = [base[0] - l_vec[0], base[1] - l_vec[1], base[2] - l_vec[2]];
        let xyz = scan_xyz_host(scan_spec, cmy);
        let f = [
            xyz[0].max(1e-30).ln() - goal[0],
            xyz[1].max(1e-30).ln() - goal[1],
            xyz[2].max(1e-30).ln() - goal[2],
        ];
        let worst = f[0].abs().max(f[1].abs()).max(f[2].abs());
        (f, worst)
    };

    let mut l_vec = [model.headroom.log10(); 3];
    let (mut f, mut worst) = residual(l_vec);
    for _ in 0..60 {
        if worst <= 1e-12 {
            break;
        }
        let mut j_mat = Mat3::zero();
        let h = 1e-6;
        for j in 0..3 {
            let mut lh = l_vec;
            lh[j] += h;
            let (fh, _) = residual(lh);
            for i in 0..3 {
                j_mat.m[i][j] = (fh[i] - f[i]) / h;
            }
        }
        let Some(inv) = j_mat.inverse() else {
            break;
        };
        let step_v = inv.apply([-f[0], -f[1], -f[2]]);
        let mut scale = 1.0;
        let mut improved = false;
        for _ in 0..30 {
            let next = [
                l_vec[0] + scale * step_v[0],
                l_vec[1] + scale * step_v[1],
                l_vec[2] + scale * step_v[2],
            ];
            let (fn_v, w) = residual(next);
            if w < worst {
                l_vec = next;
                f = fn_v;
                worst = w;
                improved = true;
                break;
            }
            scale *= 0.5;
        }
        if !improved {
            break;
        }
    }
    if !(worst < 1e-6) || !(l_vec[0] > 0.0 && l_vec[1] > 0.0 && l_vec[2] > 0.0) {
        return Err(SpkError::InvalidParam(
            "scan_hdr: clear base cannot be lifted without tint".into(),
        ));
    }
    model.lift = l_vec;
    model.tint = worst;
    model.y_reached = scan_xyz_host(
        scan_spec,
        [base[0] - l_vec[0], base[1] - l_vec[1], base[2] - l_vec[2]],
    )[1];

    const ONE_STOP: f64 = 0.30102999566398120;
    model.develop = vec![0.0; k * 3];
    for c in 0..3 {
        let d: Vec<f64> = (0..k).map(|i| curves[3 * i + c]).collect();
        let nd: Vec<f64> = d.iter().map(|&v| -v).collect();
        let raw = np_gradient(&d, log_exposure);
        let mut slope = vec![0.0; k];
        for i in 0..k {
            let mut s = 0.0;
            for j in -2isize..=2 {
                let at = ((i as isize) + j).clamp(0, (k - 1) as isize) as usize;
                s += raw[at].abs();
            }
            slope[i] = s / 5.0;
        }
        let sm = interp_clamped(log_exposure, &slope, 0.0);
        let ik = (0..k)
            .find(|&j| log_exposure[j] > 0.0 && slope[j] <= ScanHdrModel::KAPPA * sm)
            .ok_or_else(|| SpkError::InvalidParam("scan_hdr: no knee past mid-grey".into()))?;
        let (s0, s1) = (slope[ik - 1], slope[ik]);
        let xk = if s0 != s1 {
            log_exposure[ik - 1]
                + (log_exposure[ik] - log_exposure[ik - 1]) * (s0 - ScanHdrModel::KAPPA * sm) / (s0 - s1)
        } else {
            log_exposure[ik]
        };
        let dk = interp_clamped(log_exposure, &d, xk);
        let lift = model.lift[c];
        let dmax = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let target = dk + lift;
        let xt = interp_clamped(&nd, log_exposure, -target.min(dmax));
        let delta = xk - xt;
        model.knee[c] = xk;
        model.delta[c] = delta;
        model.shifted_ok[c] = target <= dmax;
        model.density_at_knee[c] = dk;

        let mut hdr = vec![0.0; k];
        for j in 0..k {
            let t_raw = ((log_exposure[j] - xk) / ONE_STOP).clamp(0.0, 1.0);
            let t = t_raw * t_raw * (3.0 - 2.0 * t_raw);
            if t == 0.0 {
                hdr[j] = d[j];
            } else {
                let moved = interp_clamped(log_exposure, &d, log_exposure[j] - delta) - lift;
                hdr[j] = (1.0 - t) * d[j] + t * moved;
            }
        }
        let dmin = d.iter().copied().fold(f64::INFINITY, f64::min);
        let hmin = hdr.iter().copied().fold(f64::INFINITY, f64::min);
        model.density_min[c] = dmin;
        model.hdr_min[c] = hmin;
        let squeeze = (dk - dmin) / (dk - hmin);
        for j in 0..k {
            let v = hdr[j];
            model.develop[3 * j + c] = if v < dk { dk - (dk - v) * squeeze } else { v };
        }
    }

    Ok(model)
}
