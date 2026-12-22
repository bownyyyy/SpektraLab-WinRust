//! H&D density curves, `InterpTables`, `3x3` DIR coupler inhibition matrix, pre-coupler `D_0` inversion,
//! and `s023` coupled-gamma / Gumbel print curve morphing.
//! Exact 1:1 port of `curves.hpp` & `curves.cpp`.

use spk_contracts::SpkError;

use super::numeric::{brent, erfc, interp_clamped, nanmax};
use super::profile::DensityCurvesModel;

#[derive(Clone, Debug, Default)]
pub struct InterpTables {
    pub k: usize,
    pub x: Vec<f64>,   // k * 3
    pub y: Vec<f64>,   // k * 3 (or k * 3 * 3 when 9 columns)
    pub inv: Vec<f64>, // (k - 1) * 3
}

impl InterpTables {
    pub fn x_f32(&self) -> Vec<f32> {
        self.x.iter().map(|&v| v as f32).collect()
    }
    pub fn y_f32(&self) -> Vec<f32> {
        self.y.iter().map(|&v| if v.is_finite() { v as f32 } else { 0.0 }).collect()
    }
    pub fn inv_f32(&self) -> Vec<f32> {
        self.inv.iter().map(|&v| v as f32).collect()
    }
}

pub fn build_interp_tables(log_exposure: &[f64], gamma: [f64; 3], curves: &[f64]) -> InterpTables {
    let k = log_exposure.len();
    let mut x = vec![0.0; k * 3];
    for i in 0..k {
        for c in 0..3 {
            x[3 * i + c] = log_exposure[i] / gamma[c];
        }
    }
    let mut inv = vec![0.0; (k.saturating_sub(1)) * 3];
    for i in 0..k.saturating_sub(1) {
        for c in 0..3 {
            let dx = x[3 * (i + 1) + c] - x[3 * i + c];
            inv[3 * i + c] = if dx != 0.0 { 1.0 / dx } else { 0.0 };
        }
    }
    InterpTables {
        k,
        x,
        y: curves.to_vec(),
        inv,
    }
}

#[derive(Clone, Debug)]
pub struct DirCouplersParams {
    pub active: bool,
    pub amount: f64,
    pub inhibition_samelayer: f64,
    pub inhibition_interlayer: f64,
    pub gamma_samelayer_rgb: [f64; 3],
    pub gamma_interlayer_r_to_gb: [f64; 2],
    pub gamma_interlayer_g_to_rb: [f64; 2],
    pub gamma_interlayer_b_to_rg: [f64; 2],
    pub diffusion_size_um: f64,
    pub diffusion_tail_um: f64,
    pub diffusion_tail_weight: f64,
}

impl Default for DirCouplersParams {
    fn default() -> Self {
        Self {
            active: true,
            amount: 1.0,
            inhibition_samelayer: 1.0,
            inhibition_interlayer: 1.0,
            gamma_samelayer_rgb: [0.336, 0.319, 0.273],
            gamma_interlayer_r_to_gb: [0.353, 0.302],
            gamma_interlayer_g_to_rb: [0.154, 0.353],
            gamma_interlayer_b_to_rg: [0.168, 0.226],
            diffusion_size_um: 20.0,
            diffusion_tail_um: 200.0,
            diffusion_tail_weight: 0.06,
        }
    }
}

pub fn dir_couplers_matrix(p: &DirCouplersParams) -> [f64; 9] {
    let mut out = [0.0; 9];
    for i in 0..3 {
        out[3 * i + i] = p.gamma_samelayer_rgb[i] * p.inhibition_samelayer;
    }
    let inter = [
        0.0,
        p.gamma_interlayer_r_to_gb[0],
        p.gamma_interlayer_r_to_gb[1],
        p.gamma_interlayer_g_to_rb[0],
        0.0,
        p.gamma_interlayer_g_to_rb[1],
        p.gamma_interlayer_b_to_rg[0],
        p.gamma_interlayer_b_to_rg[1],
        0.0,
    ];
    for i in 0..9 {
        out[i] += inter[i] * p.inhibition_interlayer;
        out[i] *= p.amount;
    }
    out
}

pub fn density_curves_before_dir_couplers(
    curves: &[f64],
    log_exposure: &[f64],
    matrix: &[f64; 9],
    positive: bool,
) -> Vec<f64> {
    let k = log_exposure.len();
    let mut silver = vec![0.0; k * 3];
    let dmax = [
        nanmax(curves, 0, k, 3),
        nanmax(curves, 1, k, 3),
        nanmax(curves, 2, k, 3),
    ];
    for i in 0..k {
        for c in 0..3 {
            silver[3 * i + c] = if positive {
                dmax[c] - curves[3 * i + c]
            } else {
                curves[3 * i + c]
            };
        }
    }

    let mut le0 = vec![0.0; k * 3];
    for i in 0..k {
        for m in 0..3 {
            let mut amount = 0.0;
            for kk in 0..3 {
                amount += silver[3 * i + kk] * matrix[3 * kk + m];
            }
            le0[3 * i + m] = log_exposure[i] - amount;
        }
    }

    let mut out = vec![0.0; k * 3];
    let mut xs = vec![0.0; k];
    let mut ys = vec![0.0; k];
    for c in 0..3 {
        for i in 0..k {
            xs[i] = le0[3 * i + c];
            ys[i] = if positive { -curves[3 * i + c] } else { curves[3 * i + c] };
        }
        for i in 0..k {
            let v = interp_clamped(&xs, &ys, log_exposure[i]);
            out[3 * i + c] = if positive { -v } else { v };
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct PrintCurvesMorphParams {
    pub active: bool,
    pub gamma_factor: f64,
    pub gamma_factor_fast: f64,
    pub gamma_factor_slow: f64,
    pub gamma_factor_red: f64,
    pub gamma_factor_green: f64,
    pub gamma_factor_blue: f64,
    pub developer_exhaustion: f64,
}

impl Default for PrintCurvesMorphParams {
    fn default() -> Self {
        Self {
            active: false,
            gamma_factor: 1.0,
            gamma_factor_fast: 1.0,
            gamma_factor_slow: 1.0,
            gamma_factor_red: 1.0,
            gamma_factor_green: 1.0,
            gamma_factor_blue: 1.0,
            developer_exhaustion: 0.0,
        }
    }
}

fn norm_cdf(z: f64) -> f64 {
    0.5 * erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
}

fn gumbel_matched_cdf(z: f64) -> f64 {
    let gumbel_loc = -(std::f64::consts::LN_2.ln());
    let gumbel_width = 0.5 * std::f64::consts::LN_2 * (2.0 * std::f64::consts::PI).sqrt();
    (-(-(z / gumbel_width + gumbel_loc)).exp()).exp()
}

fn layer_cdf(z: f64, positive: bool, gumbel_mix: f64) -> f64 {
    let sz = if positive { -z } else { z };
    let mut cdf = norm_cdf(sz);
    if gumbel_mix > 0.0 {
        cdf = (1.0 - gumbel_mix) * cdf + gumbel_mix * gumbel_matched_cdf(sz);
    }
    cdf
}

fn evaluate_channel_density(
    x: &[f64],
    centers: &[f64],
    amplitudes: &[f64],
    sigmas: &[f64],
    positive: bool,
    gumbel_mix: Option<&[f64]>,
    out: &mut [f64],
    col: usize,
    stride: usize,
) {
    for i in 0..x.len() {
        out[i * stride + col] = 0.0;
    }
    for l in 0..centers.len() {
        let mix = gumbel_mix.map_or(0.0, |m| m[l]);
        for i in 0..x.len() {
            let z = (x[i] - centers[l]) / sigmas[l];
            out[i * stride + col] += amplitudes[l] * layer_cdf(z, positive, mix);
        }
    }
}

pub fn print_curves_morph(
    log_exposure: &[f64],
    model: &DensityCurvesModel,
    morph: &PrintCurvesMorphParams,
    positive: bool,
) -> Result<Vec<f64>, SpkError> {
    let nx = log_exposure.len();
    let nc = model.n_channels;
    let nl = model.n_layers;
    if nc == 0 || nl == 0 {
        return Err(SpkError::InvalidParam(
            "print profile carries no fitted density_curves_model".into(),
        ));
    }
    let mut out = vec![0.0; nx * nc];

    if !morph.active {
        for c in 0..nc {
            evaluate_channel_density(
                log_exposure,
                &model.centers[c * nl..(c + 1) * nl],
                &model.amplitudes[c * nl..(c + 1) * nl],
                &model.sigmas[c * nl..(c + 1) * nl],
                positive,
                None,
                &mut out,
                c,
                nc,
            );
        }
        return Ok(out);
    }

    let gammas = [
        morph.gamma_factor,
        morph.gamma_factor_fast,
        morph.gamma_factor_slow,
        morph.gamma_factor_red,
        morph.gamma_factor_green,
        morph.gamma_factor_blue,
    ];
    if gammas.iter().any(|&g| !(g > 0.0)) {
        return Err(SpkError::InvalidParam(
            "every print-curve gamma factor must be strictly positive".into(),
        ));
    }

    const SIGMA_FLOOR: f64 = 0.05;
    for c in 0..nc {
        let mut centers = model.centers[c * nl..(c + 1) * nl].to_vec();
        let amplitudes = &model.amplitudes[c * nl..(c + 1) * nl];
        let mut sigmas = model.sigmas[c * nl..(c + 1) * nl].to_vec();

        let mut order: Vec<usize> = (0..nl).collect();
        order.sort_by(|&a, &b| centers[a].total_cmp(&centers[b]));
        let i_fast = order[0];
        let i_mid = order[nl / 2];
        let i_slow = order[nl - 1];

        let ch_gamma = match c {
            0 => morph.gamma_factor_red,
            1 => morph.gamma_factor_green,
            _ => morph.gamma_factor_blue,
        };
        let g_fast = morph.gamma_factor * ch_gamma * morph.gamma_factor_fast;
        let g_mid = morph.gamma_factor * ch_gamma * morph.gamma_factor_slow;
        let g_slow = g_mid;

        for (idx, g) in [(i_fast, g_fast), (i_mid, g_mid), (i_slow, g_slow)] {
            sigmas[idx] = (sigmas[idx] / g).max(SIGMA_FLOOR);
            centers[idx] /= g;
        }

        let mix = vec![morph.developer_exhaustion; nl];
        let mut offset = 0.0;
        if morph.developer_exhaustion != 0.0 {
            let zero = [0.0];
            let mut target = [0.0];
            let none = vec![0.0; nl];
            evaluate_channel_density(&zero, &centers, amplitudes, &sigmas, positive, Some(&none), &mut target, 0, 1);
            let residual = |shift: f64| -> f64 {
                let shifted: Vec<f64> = centers.iter().map(|&cv| cv + shift).collect();
                let mut d0 = [0.0];
                evaluate_channel_density(&zero, &shifted, amplitudes, &sigmas, positive, Some(&mix), &mut d0, 0, 1);
                d0[0] - target[0]
            };
            let r0 = residual(0.0);
            if r0.abs() > 1e-12 {
                let mut lo = -0.25;
                let mut hi = 0.25;
                for _ in 0..12 {
                    let r_lo = residual(lo);
                    let r_hi = residual(hi);
                    if r_lo == 0.0 {
                        offset = lo;
                        break;
                    }
                    if r_hi == 0.0 {
                        offset = hi;
                        break;
                    }
                    if r_lo * r_hi < 0.0 {
                        offset = brent(lo, hi, r_lo, r_hi, residual, 1e-10);
                        break;
                    }
                    lo *= 2.0;
                    hi *= 2.0;
                }
            }
        }
        for cv in &mut centers {
            *cv += offset;
        }
        evaluate_channel_density(
            log_exposure,
            &centers,
            amplitudes,
            &sigmas,
            positive,
            Some(&mix),
            &mut out,
            c,
            nc,
        );
    }

    Ok(out)
}
