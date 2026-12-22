//! Spectral illuminants (`D50`, `D55`, `D65`, `T`/`Incandescent`, `K75P`/`Kinoton 75P`, `TH-KG3`, `BB<K>`),
//! Kodak CC dichroic filters, enlarger light source, 81-band `SpectralConstants`,
//! and 8 Kodak Wratten B&W contrast filters (`camera_filters.hpp`).
//! Exact 1:1 port of `spectral.cpp` & `camera_filters.hpp`.

use spk_contracts::blob::SpkrBlob;
use spk_contracts::SpkError;

use super::colour::Colour;
use super::numeric::{erf, NUM_WAVELENGTHS};

fn sigmoid_erf(x: f64, center: f64, width: f64) -> f64 {
    erf((x - center) / width) * 0.5 + 0.5
}

/// Exact port of `spectral.cpp::standard_illuminant` (mean-normalized so mean over 81 bands = 1.0).
pub fn standard_illuminant(
    colour: &Colour,
    blob: &SpkrBlob,
    kind: &str,
) -> Result<Vec<f64>, SpkError> {
    let wl = colour.wavelengths();
    let mut out = if let Some(rest) = kind.strip_prefix("BB") {
        let temp: f64 = rest
            .parse()
            .map_err(|_| SpkError::InvalidParam(format!("invalid blackbody illuminant '{kind}'")))?;
        wl.iter()
            .map(|&nm| Colour::blackbody_spectral_radiance(nm * 1e-9, temp))
            .collect::<Vec<_>>()
    } else if kind == "T" {
        colour.illuminant_values("Incandescent")?
    } else if kind == "K75P" {
        colour.illuminant_values("Kinoton 75P")?
    } else if kind == "TH-KG3" || kind == "TH-KG3-L" {
        let mut v: Vec<f64> = wl
            .iter()
            .map(|&nm| Colour::blackbody_spectral_radiance(nm * 1e-9, 3400.0))
            .collect();
        let (kg3, _, _) = blob.get_f64("filters/kg3")?;
        for i in 0..v.len() {
            v[i] *= kg3[i];
        }
        if kind == "TH-KG3-L" {
            let (lens, _, _) = blob.get_f64("filters/lens_canon")?;
            for i in 0..v.len() {
                v[i] *= lens[i];
            }
        }
        v
    } else {
        colour.illuminant_values(kind)?
    };

    let sum: f64 = out.iter().sum();
    let norm = sum / (out.len() as f64);
    if norm > 0.0 {
        for v in &mut out {
            *v /= norm;
        }
    }
    Ok(out)
}

pub fn illuminant_to_xy(colour: &Colour, illuminant: &[f64]) -> [f64; 2] {
    let cmfs = colour.cmfs_1931_2deg();
    let mut xyz = [0.0; 3];
    for i in 0..illuminant.len() {
        for c in 0..3 {
            xyz[c] += illuminant[i] * cmfs[3 * i + c];
        }
    }
    let total = xyz[0] + xyz[1] + xyz[2];
    [xyz[0] / total, xyz[1] / total]
}

/// Exact port of `spectral.cpp::custom_dichroic_filters` (`(81, 3)` in `[C, M, Y]` column order).
pub fn custom_dichroic_filters(wl: &[f64]) -> Vec<f64> {
    const EDGES: [f64; 4] = [516.0, 500.0, 610.0, 607.0];
    const TRANS: [f64; 4] = [12.0, 8.0, 8.0, 8.0];
    let mut out = vec![0.0; wl.len() * 3];
    for (i, &w) in wl.iter().enumerate() {
        let y = erf((w - EDGES[0]) / TRANS[0]);
        let m = if w <= 550.0 {
            -erf((w - EDGES[1]) / TRANS[1])
        } else {
            erf((w - EDGES[2]) / TRANS[2])
        };
        let c = -erf((w - EDGES[3]) / TRANS[3]);
        out[3 * i] = c / 2.0 + 0.5;
        out[3 * i + 1] = m / 2.0 + 0.5;
        out[3 * i + 2] = y / 2.0 + 0.5;
    }
    out
}

/// Exact port of `spectral.cpp::color_enlarger` (`cc = [C, M, Y]` in Kodak CC units).
pub fn color_enlarger(light: &[f64], dichroics: &[f64], cc: [f64; 3]) -> Vec<f64> {
    let trans = [
        10.0_f64.powf(-(cc[0] / 100.0)),
        10.0_f64.powf(-(cc[1] / 100.0)),
        10.0_f64.powf(-(cc[2] / 100.0)),
    ];
    let mut out = vec![0.0; light.len()];
    for i in 0..light.len() {
        let mut total = 1.0;
        for k in 0..3 {
            let dimmed = 1.0 - (1.0 - dichroics[3 * i + k]) * (1.0 - trans[k]);
            total *= dimmed;
        }
        out[i] = light[i] * total;
    }
    out
}

pub fn band_pass_filter(wl: &[f64], uv: [f64; 3], ir: [f64; 3]) -> Vec<f64> {
    let amp_uv = uv[0].clamp(0.0, 1.0);
    let amp_ir = ir[0].clamp(0.0, 1.0);
    wl.iter()
        .map(|&w| {
            let f_uv = 1.0 - amp_uv + amp_uv * sigmoid_erf(w, uv[1], uv[2]);
            let f_ir = 1.0 - amp_ir + amp_ir * sigmoid_erf(w, ir[1], -ir[2]);
            f_uv * f_ir
        })
        .collect()
}

#[derive(Clone, Debug, Default)]
pub struct SpectralConstants {
    pub channel_density: Vec<f64>, // (81, 3)
    pub base_density: Vec<f64>,    // (81)
    pub illum_x_sens: Vec<f64>,    // (81, 3)
}

impl SpectralConstants {
    /// Packs into GPU layout: `channel_density (243 f32) || base_density (81 f32) || illum_x_sens (243 f32)` = `567` floats (`spk_spectral_epilogue`).
    pub fn to_gpu_f32(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(NUM_WAVELENGTHS * 7);
        for &v in &self.channel_density {
            out.push(v as f32);
        }
        for &v in &self.base_density {
            out.push(v as f32);
        }
        for &v in &self.illum_x_sens {
            out.push(v as f32);
        }
        out
    }
}

/// Exact port of `spectral.cpp::prepare_spectral_constants`.
pub fn prepare_spectral_constants(
    channel_density: &[f64],
    base_density: &[f64],
    illuminant: &[f64],
    sensitivity: &[f64],
    normalization: f64,
) -> SpectralConstants {
    let n = base_density.len();
    let mut ch = channel_density.to_vec();
    let mut bd = base_density.to_vec();
    let mut ixs = vec![0.0; n * 3];
    for l in 0..n {
        for c in 0..3 {
            ixs[3 * l + c] = illuminant[l] * sensitivity[3 * l + c] / normalization;
        }
    }
    for l in 0..n {
        let mut invalid = !bd[l].is_finite();
        for c in 0..3 {
            if invalid {
                break;
            }
            invalid = !ch[3 * l + c].is_finite() || !ixs[3 * l + c].is_finite();
        }
        if invalid {
            bd[l] = 0.0;
            for c in 0..3 {
                ch[3 * l + c] = 0.0;
                ixs[3 * l + c] = 0.0;
            }
        }
    }
    SpectralConstants {
        channel_density: ch,
        base_density: bd,
        illum_x_sens: ixs,
    }
}

pub struct CameraFilter {
    pub name: &'static str,
    pub t: [f64; 81],
}

/// Verbatim Kodak B-3 Wratten filter tables from `camera_filters.hpp`.
pub const CAMERA_FILTERS: [CameraFilter; 8] = [
    CameraFilter {
        name: "w8",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0013, 0.0025, 0.0287, 0.055, 0.1225, 0.19, 0.3, 0.41, 0.5225, 0.635, 0.7075, 0.78, 0.8105,
            0.841, 0.853, 0.865, 0.871, 0.877, 0.8805, 0.884, 0.886, 0.888, 0.89, 0.892, 0.8935, 0.895, 0.897,
            0.899, 0.9, 0.901, 0.902, 0.903, 0.904, 0.905, 0.906, 0.907, 0.908, 0.909, 0.91, 0.911, 0.911,
            0.911, 0.9115, 0.912, 0.9125, 0.913, 0.9135, 0.914, 0.9145, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915,
            0.915, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915, 0.915,
        ],
    },
    CameraFilter {
        name: "w11",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0008, 0.0016, 0.0022, 0.0029, 0.0042, 0.0056, 0.0094,
            0.0132, 0.0266, 0.04, 0.08, 0.12, 0.19, 0.26, 0.3485, 0.437, 0.4935, 0.55, 0.575, 0.6, 0.601,
            0.602, 0.59, 0.578, 0.56, 0.542, 0.521, 0.5, 0.47, 0.44, 0.4145, 0.389, 0.36, 0.331, 0.3035,
            0.276, 0.2515, 0.227, 0.2085, 0.19, 0.1695, 0.149, 0.1315, 0.114, 0.1025, 0.091, 0.0858, 0.0805, 0.0777,
            0.075, 0.0727, 0.0705, 0.0678, 0.065, 0.063, 0.061, 0.0615, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062,
            0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062, 0.062,
        ],
    },
    CameraFilter {
        name: "w12",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0075, 0.015, 0.094, 0.173, 0.3615,
            0.55, 0.664, 0.778, 0.819, 0.86, 0.872, 0.884, 0.889, 0.894, 0.8955, 0.897, 0.899, 0.901, 0.902,
            0.903, 0.9035, 0.904, 0.9045, 0.905, 0.906, 0.907, 0.9075, 0.908, 0.9085, 0.909, 0.9095, 0.91, 0.9105,
            0.911, 0.9115, 0.912, 0.912, 0.912, 0.912, 0.912, 0.9125, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913,
            0.913, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913, 0.913,
        ],
    },
    CameraFilter {
        name: "w15",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.005, 0.01, 0.102,
            0.194, 0.378, 0.562, 0.669, 0.776, 0.816, 0.856, 0.869, 0.882, 0.8875, 0.893, 0.8955, 0.898, 0.8995,
            0.901, 0.9025, 0.904, 0.9045, 0.905, 0.9055, 0.906, 0.9065, 0.907, 0.908, 0.909, 0.9095, 0.91, 0.9105,
            0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911,
            0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911, 0.911,
        ],
    },
    CameraFilter {
        name: "w21",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0125, 0.025, 0.1575, 0.29, 0.47, 0.65, 0.728, 0.806, 0.83, 0.854, 0.8635,
            0.873, 0.877, 0.881, 0.884, 0.887, 0.8885, 0.89, 0.8925, 0.895, 0.897, 0.899, 0.9005, 0.902, 0.903,
            0.904, 0.9045, 0.905, 0.905, 0.905, 0.9055, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906,
            0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906, 0.906,
        ],
    },
    CameraFilter {
        name: "w25",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.063,
            0.126, 0.313, 0.5, 0.625, 0.75, 0.788, 0.826, 0.8405, 0.855, 0.861, 0.867, 0.8715, 0.876, 0.879,
            0.882, 0.8835, 0.885, 0.8875, 0.89, 0.8915, 0.893, 0.894, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895,
            0.895, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895, 0.895,
        ],
    },
    CameraFilter {
        name: "w47",
        t: [
            0.0, 0.0, 0.0, 0.0365, 0.097, 0.1575, 0.218, 0.298, 0.378, 0.428, 0.478, 0.4905, 0.503, 0.4925,
            0.482, 0.455, 0.428, 0.3925, 0.357, 0.314, 0.271, 0.2265, 0.182, 0.142, 0.102, 0.0725, 0.043, 0.0275,
            0.012, 0.006, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ],
    },
    CameraFilter {
        name: "w58",
        t: [
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0011, 0.0023, 0.008, 0.0138, 0.0314, 0.049, 0.113, 0.177, 0.2825, 0.388, 0.455,
            0.522, 0.529, 0.536, 0.506, 0.476, 0.43, 0.384, 0.331, 0.278, 0.226, 0.174, 0.132, 0.09, 0.0625,
            0.035, 0.025, 0.015, 0.0095, 0.0041, 0.0021, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0027, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053,
            0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053, 0.0053,
        ],
    },
];
