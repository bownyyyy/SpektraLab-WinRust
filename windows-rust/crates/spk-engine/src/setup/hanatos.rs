//! Hanatos 2025 spectral upsampling (`192x192` `tc_lut` contraction, `erf4`/`logiflex8` windows,
//! `poly4` surface correction, CIE `xy` spectral locus Reinhard compression, and `tc_b_matrix`).
//! Exact 1:1 port of `hanatos.cpp`.

use rayon::prelude::*;
use spk_contracts::blob::SpkrBlob;
use spk_contracts::SpkError;

use super::cam16::{reinhard_knee, GamutCompressSpec};
use super::colour::Colour;
use super::numeric::{erf, gaussian_kernel_1d, Mat3, NUM_WAVELENGTHS};
use super::profile::Profile;
use super::spectral::{
    band_pass_filter, illuminant_to_xy, standard_illuminant, CAMERA_FILTERS,
};

const SQRT2: f64 = 1.41421356237309504880;
const SQRT2_PI: f64 = 2.50662827463100050242;
const MAX_CORRECTION_STOPS: f64 = 2.0;

fn clip01(v: f64) -> f64 {
    v.clamp(0.0, 1.0)
}

fn hanika_sigmoid(z: f64, max_val: f64) -> f64 {
    z / (1.0 + (z / max_val) * (z / max_val)).sqrt()
}

fn poly2d_deg4(x: f64, y: f64, p: &[f64]) -> f64 {
    let x2 = x * x;
    let y2 = y * y;
    let xy = x * y;
    let x3 = x2 * x;
    let y3 = y2 * y;
    p[1] * x
        + p[2] * y
        + p[3] * x2
        + p[4] * y2
        + p[5] * xy
        + p[6] * x3
        + p[7] * y3
        + p[8] * (x2 * y)
        + p[9] * (x * y2)
        + p[10] * (x2 * x2)
        + p[11] * (y2 * y2)
        + p[12] * (x3 * y)
        + p[13] * (x2 * y2)
        + p[14] * (x * y3)
}

fn locked_logistic_rising(x: f64, mu: f64, sigma: f64, nu_in: f64) -> f64 {
    let nu = nu_in.max(1e-5);
    let s = 1.0 / (sigma * SQRT2_PI);
    let k = (2.0 * nu * s) / (1.0 - 2.0_f64.powf(-nu));
    let exponent = (-k * (x - mu)).clamp(-500.0, 500.0);
    let nu_log2 = nu * std::f64::consts::LN_2;
    let log_q = if nu_log2 > 50.0 {
        nu_log2 + (-(-nu_log2).exp()).ln_1p()
    } else {
        nu_log2.exp_m1().ln()
    };
    let t = log_q + exponent;
    let log_denom = if t > 0.0 {
        t + (-t).exp().ln_1p()
    } else {
        t.exp().ln_1p()
    };
    (-(1.0 / nu) * log_denom).exp()
}

fn spectral_bandpass_window(wl: &[f64], params: &[f64]) -> Vec<f64> {
    let n = wl.len();
    let mut out = vec![1.0; n * 3];
    if params.len() == 4 {
        let (c_uv, s_uv, c_ir, s_ir) = (params[0], params[1], params[2], params[3]);
        for i in 0..n {
            let edge_uv = 0.5 * (1.0 + erf((wl[i] - c_uv) / (s_uv * SQRT2)));
            let edge_ir = 0.5 * (1.0 - erf((wl[i] - c_ir) / (s_ir * SQRT2)));
            let common = edge_uv * edge_ir;
            for c in 0..3 {
                out[3 * i + c] = common;
            }
        }
    } else if params.len() == 8 {
        let (c_uv_base, sigma_uv) = (params[0], params[1]);
        let (c_ir_base, sigma_ir) = (params[2], params[3]);
        let (c_uv_b, c_ir_r) = (params[4], params[5]);
        let (nu_uv, nu_ir) = (params[6], params[7]);
        let cuv = [c_uv_base, c_uv_base, c_uv_b];
        let cir = [c_ir_r, c_ir_base, c_ir_base];
        for i in 0..n {
            for c in 0..3 {
                let e_uv = locked_logistic_rising(wl[i], cuv[c], sigma_uv, nu_uv);
                let e_ir = 1.0 - locked_logistic_rising(wl[i], cir[c], sigma_ir, nu_ir);
                out[3 * i + c] = e_uv * e_ir;
            }
        }
    }
    out
}

fn ray_polygon_distance(origin: [f64; 2], dir: [f64; 2], polygon: &[f64]) -> f64 {
    let n_edges = polygon.len() / 2 - 1;
    let mut t_min = f64::INFINITY;
    for k in 0..n_edges {
        let (ax, ay) = (polygon[2 * k], polygon[2 * k + 1]);
        let (ex, ey) = (polygon[2 * (k + 1)] - ax, polygon[2 * (k + 1) + 1] - ay);
        let denom = dir[0] * ey - dir[1] * ex;
        if denom.abs() <= 1e-12 {
            continue;
        }
        let (ox, oy) = (origin[0] - ax, origin[1] - ay);
        let t = (-ox * ey + oy * ex) / denom;
        let s = (-ox * dir[1] + oy * dir[0]) / denom;
        if t > 1e-9 && (0.0..=1.0).contains(&s) && t < t_min {
            t_min = t;
        }
    }
    t_min
}

fn bilinear_nearest(lut: &[f64], h: usize, w: usize, channel: usize, ci_in: f64, cj_in: f64) -> f64 {
    let ci = ci_in.clamp(0.0, (h - 1) as f64);
    let cj = cj_in.clamp(0.0, (w - 1) as f64);
    let i0 = ci.floor() as usize;
    let j0 = cj.floor() as usize;
    let i1 = (i0 + 1).min(h - 1);
    let j1 = (j0 + 1).min(w - 1);
    let ti = ci - (i0 as f64);
    let tj = cj - (j0 as f64);
    let v00 = lut[3 * (i0 * w + j0) + channel];
    let v01 = lut[3 * (i0 * w + j1) + channel];
    let v10 = lut[3 * (i1 * w + j0) + channel];
    let v11 = lut[3 * (i1 * w + j1) + channel];
    v00 * (1.0 - ti) * (1.0 - tj)
        + v01 * (1.0 - ti) * tj
        + v10 * ti * (1.0 - tj)
        + v11 * ti * tj
}

pub fn tri2quad(tc: [f64; 2]) -> [f64; 2] {
    let one_minus_x = 1.0 - tc[0];
    [
        clip01(one_minus_x * one_minus_x),
        clip01(tc[1] / one_minus_x.max(1e-10)),
    ]
}

pub fn quad2tri(xy: [f64; 2]) -> [f64; 2] {
    let s = xy[0].sqrt();
    [1.0 - s, xy[1] * s]
}

pub fn spectral_locus_xy(colour: &Colour) -> Vec<f64> {
    const N: usize = 65;
    let cmfs = colour.cmfs_1931_2deg();
    let mut out = vec![0.0; (N + 1) * 2];
    for i in 0..N {
        let (x, y, z) = (cmfs[3 * i], cmfs[3 * i + 1], cmfs[3 * i + 2]);
        let total = (x + y + z).max(1e-12);
        out[2 * i] = x / total;
        out[2 * i + 1] = y / total;
    }
    out[2 * N] = out[0];
    out[2 * N + 1] = out[1];
    out
}

pub fn compress_xy_radial(
    xy: [f64; 2],
    white_xy: [f64; 2],
    locus: &[f64],
    threshold: f64,
    limit: f64,
    power: f64,
) -> [f64; 2] {
    let dx = xy[0] - white_xy[0];
    let dy = xy[1] - white_xy[1];
    let dist = dx.hypot(dy);
    if dist < 1e-9 {
        return xy;
    }
    let safe = dist.max(1e-12);
    let dir = [dx / safe, dy / safe];
    let boundary = ray_polygon_distance(white_xy, dir, locus);
    let d_norm = dist / boundary.max(1e-12);
    let d = reinhard_knee(d_norm, threshold, limit, power);
    [white_xy[0] + dir[0] * (d * boundary), white_xy[1] + dir[1] * (d * boundary)]
}

/// Computes `(81, 3)` linear film sensitivity with optional Wratten `camera_filter` and UV/IR bandpass (`hanatos.cpp::film_sensitivity`).
pub fn film_sensitivity(
    colour: &Colour,
    blob: &SpkrBlob,
    film: &Profile,
    camera_filter: &str,
    filter_uv: [f64; 3],
    filter_ir: [f64; 3],
) -> Result<Vec<f64>, SpkError> {
    let n = NUM_WAVELENGTHS;
    let mut out = vec![0.0; n * 3];
    for i in 0..(n * 3) {
        let ls = film.data.log_sensitivity[i];
        let v = 10.0_f64.powf(ls);
        out[i] = if v.is_finite() { v } else { 0.0 };
    }

    for f in &CAMERA_FILTERS {
        if camera_filter != f.name {
            continue;
        }
        let light = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            num += out[3 * i + 1] * f.t[i] * light[i];
            den += out[3 * i + 1] * light[i];
        }
        let factor = if den > 0.0 && num > 0.0 { num / den } else { 1.0 };
        for i in 0..n {
            for c in 0..3 {
                out[3 * i + c] *= f.t[i] / factor;
            }
        }
    }

    if !(filter_uv[0] > 0.0 || filter_ir[0] > 0.0) {
        return Ok(out);
    }

    let illuminant = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
    let bp = band_pass_filter(colour.wavelengths(), filter_uv, filter_ir);
    let mut num = [0.0; 3];
    let mut den = [0.0; 3];
    for i in 0..n {
        for c in 0..3 {
            num[c] += out[3 * i + c] * bp[i] * illuminant[i];
            den[c] += out[3 * i + c] * illuminant[i];
        }
    }
    for i in 0..n {
        for c in 0..3 {
            out[3 * i + c] *= bp[i] / (num[c] / den[c]);
        }
    }
    Ok(out)
}

pub fn tc_b_matrix(
    colour: &Colour,
    blob: &SpkrBlob,
    color_space: &str,
    reference_illuminant: &str,
) -> Result<Mat3, SpkError> {
    let sd = standard_illuminant(colour, blob, reference_illuminant)?;
    let xy = illuminant_to_xy(colour, &sd);
    colour.matrix_rgb_to_xyz(color_space, Some(xy), "CAT16")
}

#[derive(Clone, Debug)]
pub struct HanatosSettings {
    pub apply_adaptation_window: bool,
    pub apply_adaptation_surface: bool,
    pub spectral_gaussian_blur: f64,
}

impl Default for HanatosSettings {
    fn default() -> Self {
        Self {
            apply_adaptation_window: true,
            apply_adaptation_surface: false,
            spectral_gaussian_blur: 0.0,
        }
    }
}

/// Builds per-film `(192, 192, 3)` `tc_lut` (`hanatos.cpp::build_tc_lut`).
pub fn build_tc_lut(
    colour: &Colour,
    blob: &SpkrBlob,
    film: &Profile,
    settings: &HanatosSettings,
    compress: &GamutCompressSpec,
    sensitivity: &[f64],
) -> Result<(Vec<f64>, usize), SpkError> {
    let (mut spectra, dims, ndim) = blob.get_f64("hanatos/spectra_lut")?;
    let side = dims[0] as usize;
    if ndim != 3 || dims[0] != dims[1] || (dims[2] as usize) != NUM_WAVELENGTHS {
        return Err(SpkError::Asset("hanatos/spectra_lut has wrong shape".into()));
    }
    let n_lambda = NUM_WAVELENGTHS;

    if settings.spectral_gaussian_blur > 0.0 {
        let (radius, kernel) = gaussian_kernel_1d(settings.spectral_gaussian_blur, 4.0);
        if radius > 0 {
            let mut blurred = vec![0.0; spectra.len()];
            let n = n_lambda as isize;
            let r = radius as isize;
            for cell in 0..(side * side) {
                let src = &spectra[cell * n_lambda..(cell + 1) * n_lambda];
                let dst = &mut blurred[cell * n_lambda..(cell + 1) * n_lambda];
                for i in 0..n {
                    let mut acc = 0.0;
                    for k in -r..=r {
                        let mut j = i + k;
                        if j < 0 {
                            j = -j - 1;
                        }
                        if j >= n {
                            j = 2 * n - 1 - j;
                        }
                        if j < 0 {
                            j = 0;
                        }
                        acc += src[j as usize] * kernel[(k + r) as usize];
                    }
                    dst[i as usize] = acc;
                }
            }
            spectra = blurred;
        }
    }

    let mut weights = sensitivity.to_vec();
    if settings.apply_adaptation_window && !film.data.adaptation_window_params.is_empty() {
        let window = spectral_bandpass_window(colour.wavelengths(), &film.data.adaptation_window_params);
        let illuminant = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
        let mut num = [0.0; 3];
        let mut den = [0.0; 3];
        for l in 0..n_lambda {
            for c in 0..3 {
                num[c] += sensitivity[3 * l + c] * illuminant[l] * window[3 * l + c];
                den[c] += sensitivity[3 * l + c] * illuminant[l];
            }
        }
        for l in 0..n_lambda {
            for c in 0..3 {
                weights[3 * l + c] = sensitivity[3 * l + c] * (window[3 * l + c] / (num[c] / den[c]));
            }
        }
    }

    let mut out = vec![0.0; side * side * 3];
    out.par_chunks_mut(side * 3)
        .enumerate()
        .for_each(|(row_i, row_dst)| {
            for j in 0..side {
                let cell = row_i * side + j;
                let sp = &spectra[cell * n_lambda..(cell + 1) * n_lambda];
                let mut acc = [0.0; 3];
                for l in 0..n_lambda {
                    let s_val = sp[l];
                    acc[0] += s_val * weights[3 * l];
                    acc[1] += s_val * weights[3 * l + 1];
                    acc[2] += s_val * weights[3 * l + 2];
                }
                row_dst[3 * j] = acc[0];
                row_dst[3 * j + 1] = acc[1];
                row_dst[3 * j + 2] = acc[2];
            }
        });

    if settings.apply_adaptation_surface && film.data.adaptation_surface_rows == 3 {
        let sd = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
        let illu_xy = illuminant_to_xy(colour, &sd);
        let centre = tri2quad(illu_xy);
        let stride = film.data.adaptation_surface_cols;
        for i in 0..side {
            for j in 0..side {
                let tc0 = (i as f64) / ((side - 1) as f64);
                let tc1 = (j as f64) / ((side - 1) as f64);
                for c in 0..3 {
                    let p_slice = &film.data.adaptation_surface_params[c * stride..(c + 1) * stride];
                    let raw = poly2d_deg4(tc0 - centre[0], tc1 - centre[1], p_slice);
                    let correction = hanika_sigmoid(raw, MAX_CORRECTION_STOPS);
                    out[3 * (i * side + j) + c] *= 2.0_f64.powf(correction);
                }
            }
        }
    }

    if !compress.active {
        return Ok((out, side));
    }

    let sd = standard_illuminant(colour, blob, &film.info.reference_illuminant)?;
    let ref_xy = illuminant_to_xy(colour, &sd);
    let locus = spectral_locus_xy(colour);

    let mut remapped = vec![0.0; out.len()];
    let denom = (side - 1) as f64;
    remapped
        .par_chunks_mut(side * 3)
        .enumerate()
        .for_each(|(i, row_dst)| {
            for j in 0..side {
                let tc = [(i as f64) / denom, (j as f64) / denom];
                let xy = quad2tri(tc);
                let compressed = compress_xy_radial(
                    xy,
                    ref_xy,
                    &locus,
                    compress.knee[0],
                    compress.knee[1],
                    compress.knee[2],
                );
                let tc2 = tri2quad(compressed);
                let ci = tc2[0] * denom;
                let cj = tc2[1] * denom;
                for c in 0..3 {
                    row_dst[3 * j + c] = bilinear_nearest(&out, side, side, c, ci, cj);
                }
            }
        });
    Ok((remapped, side))
}
