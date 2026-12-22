//! Optical darkroom enlarger setup (`0.184` sRGB midgray probe, preflash offset, B&W scanner gain,
//! neutral print filter database loader, and `paper_grades.json` Ilford Multigrade `00..5`).
//! Exact 1:1 port of `printing.hpp` & `printing.cpp`.

use serde_json::{Map, Value};
use spk_contracts::blob::SpkrBlob;
use spk_contracts::{AssetLocator, SpkError};

use super::colour::Colour;
use super::hanatos::{tc_b_matrix, tri2quad};
use super::numeric::{interp_clamped, nanmax, nanmean, NUM_WAVELENGTHS};
use super::params::Params;
use super::spectral::{
    color_enlarger, custom_dichroic_filters, prepare_spectral_constants, standard_illuminant,
    SpectralConstants,
};

pub const MIDGRAY: f64 = 0.184;
pub const MIDGRAY_PROBE_COLOUR_SPACE: &str = "sRGB";

fn density_to_light(density: &[f64], light: &[f64]) -> Vec<f64> {
    density
        .iter()
        .zip(light.iter())
        .map(|(&d, &l)| {
            let t = 10.0_f64.powf(-d) * l;
            if t.is_finite() { t } else { 0.0 }
        })
        .collect()
}

fn mitchell(t: f64) -> f64 {
    const B: f64 = 1.0 / 3.0;
    const C: f64 = 1.0 / 3.0;
    let x = t.abs();
    if x < 1.0 {
        (1.0 / 6.0)
            * ((12.0 - 9.0 * B - 6.0 * C) * x * x * x
                + (-18.0 + 12.0 * B + 6.0 * C) * x * x
                + (6.0 - 2.0 * B))
    } else if x < 2.0 {
        (1.0 / 6.0)
            * ((-B - 6.0 * C) * x * x * x
                + (6.0 * B + 30.0 * C) * x * x
                + (-12.0 * B - 48.0 * C) * x
                + (8.0 * B + 24.0 * C))
    } else {
        0.0
    }
}

fn safe_index(idx: isize, l: isize) -> usize {
    if idx < 0 {
        (-idx) as usize
    } else if idx >= l {
        (2 * (l - 1) - idx) as usize
    } else {
        idx as usize
    }
}

fn base_frac(mut coord: f64, l: isize) -> (isize, f64) {
    let upper = (l - 1) as f64;
    if coord <= 0.0 {
        coord = 0.0;
    }
    if coord >= upper {
        return (l - 2, 1.0);
    }
    let base = coord.floor() as isize;
    (base, coord - (base as f64))
}

pub fn lut2d_cubic_host(lut: &[f64], l_usize: usize, tc: [f64; 2]) -> [f64; 3] {
    let l = l_usize as isize;
    let scale = (l_usize - 1) as f64;
    let (xb, xf) = base_frac(tc[0] * scale, l);
    let (yb, yf) = base_frac(tc[1] * scale, l);
    let wx = [
        mitchell(xf + 1.0),
        mitchell(xf),
        mitchell(xf - 1.0),
        mitchell(xf - 2.0),
    ];
    let wy = [
        mitchell(yf + 1.0),
        mitchell(yf),
        mitchell(yf - 1.0),
        mitchell(yf - 2.0),
    ];
    let mut acc = [0.0; 3];
    let mut wsum = 0.0;
    for a in 0..4 {
        let xi = safe_index(xb - 1 + (a as isize), l);
        for b in 0..4 {
            let yj = safe_index(yb - 1 + (b as isize), l);
            let wgt = wx[a] * wy[b];
            wsum += wgt;
            let o = 3 * (xi * l_usize + yj);
            for c in 0..3 {
                acc[c] += wgt * lut[o + c];
            }
        }
    }
    if wsum != 0.0 {
        [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
    } else {
        acc
    }
}

#[derive(Clone, Debug, Default)]
pub struct PrintConstants {
    pub paper_sensitivity: Vec<f64>, // 81 * 3
    pub print_illuminant: Vec<f64>,  // 81
    pub spectral: SpectralConstants,
    pub density_spectral_midgray: Vec<f64>,
    pub density_spectral_midgray_comp: Vec<f64>,
    pub has_comp: bool,
    pub gain: [f64; 3],
    pub offset: [f64; 3],
    pub log_raw_black: [f64; 3],
    pub log_raw_white: [f64; 3],
}

pub fn print_constants(
    colour: &Colour,
    blob: &SpkrBlob,
    params: &Params,
    tc_lut: &[f64],
    tc_lut_side: usize,
) -> Result<PrintConstants, SpkError> {
    let film = &params.film;
    let print = &params.print;

    let tc_b = tc_b_matrix(colour, blob, MIDGRAY_PROBE_COLOUR_SPACE, &film.info.reference_illuminant)?;

    let mut paper_sensitivity = vec![0.0; NUM_WAVELENGTHS * 3];
    for i in 0..paper_sensitivity.len() {
        let v = 10.0_f64.powf(print.data.log_sensitivity[i]);
        paper_sensitivity[i] = if v.is_finite() { v } else { 0.0 };
    }

    let light = standard_illuminant(colour, blob, &params.enlarger.illuminant)?;
    let dichroics = custom_dichroic_filters(colour.wavelengths());
    let cc = [
        params.enlarger.c_filter_neutral,
        params.enlarger.m_filter_neutral + params.enlarger.m_filter_shift * params.enlarger.filter_shift_scale,
        params.enlarger.y_filter_neutral + params.enlarger.y_filter_shift * params.enlarger.filter_shift_scale,
    ];
    let print_illuminant = color_enlarger(&light, &dichroics, cc);

    let spectral = prepare_spectral_constants(
        &film.data.channel_density,
        &film.data.base_density,
        &print_illuminant,
        &paper_sensitivity,
        1.0,
    );

    let density_spectral_for = |grey: f64| -> Vec<f64> {
        let xyz = tc_b.apply([grey, grey, grey]);
        let b = xyz[0] + xyz[1] + xyz[2];
        let denom = b.max(1e-10);
        let xy = [xyz[0] / denom, xyz[1] / denom];
        let tc = tri2quad(xy);
        let mut raw = lut2d_cubic_host(tc_lut, tc_lut_side, tc);
        let b_safe = if b.is_finite() { b } else { 0.0 };
        for rv in &mut raw {
            *rv *= b_safe;
        }
        let k = film.data.n_exposure;
        let mut density_cmy = [0.0; 3];
        let mut xs = vec![0.0; k];
        let mut ys = vec![0.0; k];
        for c in 0..3 {
            for i in 0..k {
                xs[i] = film.data.log_exposure[i] / params.film_render.density_curve_gamma;
                ys[i] = film.data.density_curves[3 * i + c];
            }
            density_cmy[c] = interp_clamped(&xs, &ys, (raw[c] + 1e-10).log10());
        }
        let mut dst = vec![0.0; NUM_WAVELENGTHS];
        for l in 0..NUM_WAVELENGTHS {
            let mut d = film.data.base_density[l];
            for c in 0..3 {
                d += density_cmy[c] * film.data.channel_density[3 * l + c];
            }
            dst[l] = d;
        }
        dst
    };

    let exposure_factor = |density_spectral: &[f64]| -> [f64; 3] {
        let lightm = density_to_light(density_spectral, &print_illuminant);
        let mut raw = [0.0; 3];
        for l in 0..NUM_WAVELENGTHS {
            for c in 0..3 {
                raw[c] += lightm[l] * paper_sensitivity[3 * l + c];
            }
        }
        let log_sum = raw[0].max(1e-10).ln() + raw[1].max(1e-10).ln() + raw[2].max(1e-10).ln();
        let geomean = (log_sum / 3.0).exp();
        [1.0 / geomean; 3]
    };

    let density_spectral_midgray = density_spectral_for(MIDGRAY);
    let factor_midgray = exposure_factor(&density_spectral_midgray);

    let has_comp = params.enlarger.print_exposure_compensation;
    let (density_spectral_midgray_comp, factor_comp) = if has_comp {
        let d_comp = density_spectral_for(MIDGRAY * 2.0_f64.powf(params.camera.exposure_compensation_ev));
        let f_comp = exposure_factor(&d_comp);
        (d_comp, f_comp)
    } else {
        (Vec::new(), [1.0; 3])
    };

    let mut gain = [1.0; 3];
    for c in 0..3 {
        gain[c] = if params.enlarger.print_exposure_compensation && !params.enlarger.normalize_print_exposure {
            factor_comp[c] / factor_midgray[c]
        } else if params.enlarger.normalize_print_exposure && params.enlarger.print_exposure_compensation {
            factor_comp[c]
        } else if params.enlarger.normalize_print_exposure {
            factor_midgray[c]
        } else {
            1.0
        };
    }

    let mut offset = [0.0; 3];
    if params.enlarger.preflash_exposure > 0.0 {
        let pre_cc = [
            params.enlarger.c_filter_neutral,
            params.enlarger.m_filter_neutral + params.enlarger.preflash_m_filter_shift,
            params.enlarger.y_filter_neutral + params.enlarger.preflash_y_filter_shift,
        ];
        let preflash_illuminant = color_enlarger(&light, &dichroics, pre_cc);
        let lightm = density_to_light(&film.data.base_density, &preflash_illuminant);
        for l in 0..NUM_WAVELENGTHS {
            for c in 0..3 {
                offset[c] += lightm[l] * paper_sensitivity[3 * l + c];
            }
        }
        for ov in &mut offset {
            *ov *= params.enlarger.preflash_exposure;
        }
    }

    let film_cmy_to_print_log_raw = |cmy: [f64; 3]| -> [f64; 3] {
        let mut acc = [0.0; 3];
        for l in 0..NUM_WAVELENGTHS {
            let mut d = spectral.base_density[l];
            for c in 0..3 {
                d += cmy[c] * spectral.channel_density[3 * l + c];
            }
            let t = (-d * 3.321928094887362).exp2();
            for c in 0..3 {
                acc[c] += t * spectral.illum_x_sens[3 * l + c];
            }
        }
        let mut dst = [0.0; 3];
        for c in 0..3 {
            dst[c] = ((acc[c] * gain[c] + offset[c]).max(0.0) + 1e-10).log10();
        }
        dst
    };

    let film_black = [
        -params.film_render.grain.density_min[0],
        -params.film_render.grain.density_min[1],
        -params.film_render.grain.density_min[2],
    ];
    let film_white = [
        nanmax(&film.data.density_curves, 0, film.data.n_exposure, 3),
        nanmax(&film.data.density_curves, 1, film.data.n_exposure, 3),
        nanmax(&film.data.density_curves, 2, film.data.n_exposure, 3),
    ];
    let log_raw_black = film_cmy_to_print_log_raw(film_black);
    let log_raw_white = film_cmy_to_print_log_raw(film_white);

    Ok(PrintConstants {
        paper_sensitivity,
        print_illuminant,
        spectral,
        density_spectral_midgray,
        density_spectral_midgray_comp,
        has_comp,
        gain,
        offset,
        log_raw_black,
        log_raw_white,
    })
}

pub fn print_exposure_bw_gain(
    params: &Params,
    y_black: f64,
    y_white: f64,
    black_level: f64,
    white_level: f64,
) -> f64 {
    if !(params.scanner.black_correction || params.scanner.white_correction) {
        return 1.0;
    }
    if params.io.scan_film || params.print.info.is_positive() {
        return 1.0;
    }
    let mut white = white_level;
    let mut black = black_level;
    if params.scanner.black_correction && !params.scanner.white_correction {
        white = y_white;
    }
    if params.scanner.white_correction && !params.scanner.black_correction {
        black = y_black;
    }
    let m = (white - black) / (y_white - y_black + 1e-10);
    let q = black - m * y_black;
    let midgray_corrected = (MIDGRAY - q) / m;

    let density_midgray = -MIDGRAY.log10();
    let density_corrected = -midgray_corrected.max(1e-10).log10();
    let k = params.print.data.n_exposure;
    let mut curve_av = vec![0.0; k];
    for i in 0..k {
        curve_av[i] = nanmean(&params.print.data.density_curves, 3 * i, 3, 1);
    }
    let dmin_av = nanmean(
        &params.print.data.base_density,
        0,
        params.print.data.base_density.len(),
        1,
    );
    let le_corrected = interp_clamped(&curve_av, &params.print.data.log_exposure, density_corrected - dmin_av);
    let le_midgray = interp_clamped(&curve_av, &params.print.data.log_exposure, density_midgray - dmin_av);
    10.0_f64.powf(le_corrected - le_midgray)
}

/// Loads `neutral_print_filters.json` and merges `neutral_print_filters_colour.json` without replacing upstream entries (`engine.cpp:622-655`).
pub fn load_neutral_print_filters(locator: &AssetLocator) -> Result<Value, SpkError> {
    let base_path = locator
        .upstream_data_dir()
        .join("filters")
        .join("neutral_print_filters.json");
    let mut merged: Map<String, Value> = if base_path.is_file() {
        let txt = std::fs::read_to_string(&base_path)?;
        serde_json::from_str(&txt)
            .map_err(|e| SpkError::Asset(format!("neutral_print_filters.json: {e}")))?
    } else {
        Map::new()
    };

    for extra_file in [
        "neutral_print_filters_colour.json",
        "neutral_print_filters_product.json",
    ] {
        let ext_path = locator.spektralab_assets_dir().join(extra_file);
        if ext_path.is_file() {
            let txt = std::fs::read_to_string(&ext_path)?;
            let ext: Map<String, Value> = serde_json::from_str(&txt)
                .map_err(|e| SpkError::Asset(format!("{extra_file}: {e}")))?;
            for (paper, by_ill) in ext {
                let paper_entry = merged
                    .entry(paper)
                    .or_insert_with(|| Value::Object(Map::new()));
                if let (Some(dst_paper), Some(src_ills)) =
                    (paper_entry.as_object_mut(), by_ill.as_object())
                {
                    for (ill, rows) in src_ills {
                        let ill_entry = dst_paper
                            .entry(ill.clone())
                            .or_insert_with(|| Value::Object(Map::new()));
                        if let (Some(dst_ill), Some(src_rows)) =
                            (ill_entry.as_object_mut(), rows.as_object())
                        {
                            for (film, row) in src_rows {
                                if !dst_ill.contains_key(film) {
                                    dst_ill.insert(film.clone(), row.clone());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(Value::Object(merged))
}

/// Loads `paper_grades.json` (Ilford Multigrade IV RC grades `00..5`) and `neutral_print_filters_product.json`.
pub fn load_paper_grades(locator: &AssetLocator) -> Result<Value, SpkError> {
    let p = locator.spektralab_assets_dir().join("paper_grades.json");
    if !p.is_file() {
        return Ok(Value::Object(Map::new()));
    }
    let txt = std::fs::read_to_string(&p)?;
    serde_json::from_str(&txt).map_err(|e| SpkError::Asset(format!("paper_grades.json: {e}")))
}
