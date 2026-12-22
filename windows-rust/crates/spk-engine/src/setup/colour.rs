//! Spectral colour spaces, CIE 1931 2-deg CMFs, illuminants, Planckian blackbody radiance,
//! Von Kries chromatic adaptation (`CAT02`, `CAT16`, `Bradford`), and CCTF transfer functions.
//! Exact 1:1 port of `colour.cpp` & `colour.hpp`.

use std::collections::HashMap;
use spk_contracts::blob::SpkrBlob;
use spk_contracts::SpkError;

use super::numeric::{spow, Mat3, NUM_WAVELENGTHS};

#[derive(Clone, Debug, Default)]
pub struct Colourspace {
    pub name: String,
    pub primaries: Vec<f64>,
    pub whitepoint: [f64; 2],
    pub rgb_to_xyz: Mat3,
    pub xyz_to_rgb: Mat3,
}

#[derive(Clone, Debug)]
pub struct Colour {
    wavelengths: Vec<f64>,
    cmfs: Vec<f64>,     // (81, 3) row-major
    cmfs_lms: Vec<f64>, // (81, 3)
    matrix16: Vec<f64>, // (3, 3)
    mallett: Vec<f64>,  // (81, 3)
    illuminants: HashMap<String, Vec<f64>>,
    cats: HashMap<String, Mat3>,
    colourspaces: HashMap<String, Colourspace>,
}

fn allclose2(a: [f64; 2], b: [f64; 2]) -> bool {
    for i in 0..2 {
        if (a[i] - b[i]).abs() > 1e-8 + 1e-5 * b[i].abs() {
            return false;
        }
    }
    true
}

impl Colour {
    pub fn from_blob(blob: &SpkrBlob) -> Result<Self, SpkError> {
        let (wavelengths, _, _) = blob.get_f64("spectral/wavelengths")?;
        if wavelengths.len() != NUM_WAVELENGTHS {
            return Err(SpkError::Asset(format!(
                "expected {NUM_WAVELENGTHS} wavelengths, got {}",
                wavelengths.len()
            )));
        }
        let (cmfs, _, _) = blob.get_f64("colour/cmfs_1931_2deg")?;
        let (cmfs_lms, _, _) = blob.get_f64("colour/cmfs_lms")?;
        let (matrix16, _, _) = blob.get_f64("colour/matrix_16")?;
        let (mallett, _, _) = blob.get_f64("colour/mallett_srgb_basis")?;

        let mut illuminants = HashMap::new();
        let mut cats = HashMap::new();
        let mut colourspaces: HashMap<String, Colourspace> = HashMap::new();

        for entry in blob.entries() {
            let key = entry.name.as_str();
            if key.starts_with("colour/sd_illuminant/") || key.starts_with("colour/sd_light_source/") {
                let (v, _, _) = blob.get_f64(key)?;
                if let Some(pos) = key.rfind('/') {
                    illuminants.insert(key[pos + 1..].to_owned(), v);
                }
            } else if let Some(cat_name) = key.strip_prefix("colour/cat/") {
                let (v, _, _) = blob.get_f64(key)?;
                if v.len() != 9 {
                    return Err(SpkError::Asset(format!("{key}: expected 3x3")));
                }
                cats.insert(cat_name.to_owned(), Mat3::from_row_major_slice(&v));
            } else if let Some(rest) = key.strip_prefix("colour/cs/") {
                if let Some(last) = rest.rfind('/') {
                    let cs_name = &rest[..last];
                    let field = &rest[last + 1..];
                    let (v, _, _) = blob.get_f64(key)?;
                    let cs = colourspaces.entry(cs_name.to_owned()).or_insert_with(|| Colourspace {
                        name: cs_name.to_owned(),
                        ..Colourspace::default()
                    });
                    match field {
                        "primaries" => cs.primaries = v,
                        "whitepoint" => cs.whitepoint = [v[0], v[1]],
                        "matrix_RGB_to_XYZ" => cs.rgb_to_xyz = Mat3::from_row_major_slice(&v),
                        "matrix_XYZ_to_RGB" => cs.xyz_to_rgb = Mat3::from_row_major_slice(&v),
                        _ => {}
                    }
                }
            }
        }

        if colourspaces.is_empty() || illuminants.is_empty() || cats.is_empty() {
            return Err(SpkError::Asset(
                "the resource blob carries no colourspaces, illuminants or adaptation transforms".into(),
            ));
        }

        Ok(Self {
            wavelengths,
            cmfs,
            cmfs_lms,
            matrix16,
            mallett,
            illuminants,
            cats,
            colourspaces,
        })
    }

    pub fn wavelengths(&self) -> &[f64] {
        &self.wavelengths
    }

    pub fn cmfs_1931_2deg(&self) -> &[f64] {
        &self.cmfs
    }

    pub fn cmfs_lms(&self) -> &[f64] {
        &self.cmfs_lms
    }

    pub fn matrix_16(&self) -> &[f64] {
        &self.matrix16
    }

    pub fn mallett_srgb_basis(&self) -> &[f64] {
        &self.mallett
    }

    pub fn illuminant_values(&self, name: &str) -> Result<Vec<f64>, SpkError> {
        self.illuminants
            .get(name)
            .cloned()
            .ok_or_else(|| SpkError::InvalidParam(format!("no baked illuminant '{name}'")))
    }

    pub fn colourspace(&self, name: &str) -> Result<&Colourspace, SpkError> {
        self.colourspaces
            .get(name)
            .ok_or_else(|| SpkError::InvalidParam(format!("no baked colourspace '{name}'")))
    }

    pub fn has_colourspace(&self, name: &str) -> bool {
        self.colourspaces.contains_key(name)
    }

    pub fn cat_matrix(&self, name: &str) -> Result<Mat3, SpkError> {
        self.cats
            .get(name)
            .copied()
            .ok_or_else(|| SpkError::InvalidParam(format!("no baked chromatic adaptation transform '{name}'")))
    }

    pub fn xy_to_xyz(xy: [f64; 2]) -> [f64; 3] {
        [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]]
    }

    pub fn xyz_to_xy(xyz: [f64; 3]) -> [f64; 2] {
        let s = xyz[0] + xyz[1] + xyz[2];
        [xyz[0] / s, xyz[1] / s]
    }

    pub fn blackbody_spectral_radiance(lam_m: f64, temperature_k: f64) -> f64 {
        const C1: f64 = 3.741771e-16;
        const C2: f64 = 1.4388e-2;
        const PI: f64 = 3.14159265358979323846;
        let denom = (C2 / (lam_m * temperature_k)).exp_m1();
        if denom == 0.0 || !denom.is_finite() {
            0.0
        } else {
            ((C1 * lam_m.powi(-5)) / PI) / denom
        }
    }

    pub fn matrix_chromatic_adaptation(
        &self,
        xy_source: [f64; 2],
        xy_target: [f64; 2],
        transform: &str,
    ) -> Result<Mat3, SpkError> {
        let m = self.cat_matrix(transform)?;
        let ws_xyz = Self::xy_to_xyz(xy_source);
        let wt_xyz = Self::xy_to_xyz(xy_target);
        let ws = m.apply(ws_xyz);
        let wt = m.apply(wt_xyz);
        let m_inv = m
            .inverse()
            .ok_or_else(|| SpkError::Other(format!("singular CAT '{transform}'")))?;
        Ok(m_inv
            .mul_mat(&Mat3::diag([wt[0] / ws[0], wt[1] / ws[1], wt[2] / ws[2]]))
            .mul_mat(&m))
    }

    pub fn matrix_rgb_to_xyz(
        &self,
        cs_name: &str,
        illuminant_xy: Option<[f64; 2]>,
        cat: &str,
    ) -> Result<Mat3, SpkError> {
        let cs = self.colourspace(cs_name)?;
        let mut out = cs.rgb_to_xyz;
        if let Some(ill_xy) = illuminant_xy {
            if !allclose2(ill_xy, cs.whitepoint) {
                let adapt = self.matrix_chromatic_adaptation(cs.whitepoint, ill_xy, cat)?;
                out = adapt.mul_mat(&out);
            }
        }
        Ok(out)
    }

    pub fn matrix_xyz_to_rgb(
        &self,
        cs_name: &str,
        illuminant_xy: Option<[f64; 2]>,
        cat: &str,
    ) -> Result<Mat3, SpkError> {
        let cs = self.colourspace(cs_name)?;
        let mut out = cs.xyz_to_rgb;
        if let Some(ill_xy) = illuminant_xy {
            if !allclose2(ill_xy, cs.whitepoint) {
                let adapt = self.matrix_chromatic_adaptation(ill_xy, cs.whitepoint, cat)?;
                out = out.mul_mat(&adapt);
            }
        }
        Ok(out)
    }

    pub fn matrix_rgb_to_rgb(
        &self,
        src_name: &str,
        dst_name: &str,
        cat: &str,
    ) -> Result<Mat3, SpkError> {
        let src = self.colourspace(src_name)?;
        let dst = self.colourspace(dst_name)?;
        let mut out = src.rgb_to_xyz;
        if !cat.is_empty() && !allclose2(src.whitepoint, dst.whitepoint) {
            let adapt = self.matrix_chromatic_adaptation(src.whitepoint, dst.whitepoint, cat)?;
            out = adapt.mul_mat(&out);
        }
        Ok(dst.xyz_to_rgb.mul_mat(&out))
    }

    pub fn known_cctf(&self, cs: &str) -> bool {
        cctf_mode_for(cs).is_some()
    }

    pub fn cctf_decode(&self, v: f64, cs: &str) -> f64 {
        match cctf_mode_for(cs) {
            Some(0) => srgb_decode(v),
            Some(1) => prophoto_decode(v),
            Some(2) => adobe_decode(v),
            Some(3) => bt_decode(v),
            _ => v,
        }
    }

    pub fn cctf_encode(&self, v: f64, cs: &str) -> f64 {
        match cctf_mode_for(cs) {
            Some(0) => srgb_encode(v),
            Some(1) => prophoto_encode(v),
            Some(2) => adobe_encode(v),
            Some(3) => bt_encode(v),
            _ => v,
        }
    }
}

const SRGB_LINEAR_MAX: f64 = 0.0031308;
const SRGB_ENCODED_MAX: f64 = SRGB_LINEAR_MAX * 12.92;
const ADOBE_GAMMA: f64 = 563.0 / 256.0;
const BT_ALPHA: f64 = 1.099;
const BT_BETA: f64 = 0.018;

pub fn srgb_decode(v: f64) -> f64 {
    if SRGB_ENCODED_MAX >= v {
        v / 12.92
    } else {
        spow((v + 0.055) / 1.055, 2.4)
    }
}

pub fn srgb_encode(v: f64) -> f64 {
    if v <= SRGB_LINEAR_MAX {
        v * 12.92
    } else {
        1.055 * spow(v, 1.0 / 2.4) - 0.055
    }
}

pub fn prophoto_decode(v: f64) -> f64 {
    if v < 16.0 * (1.0 / 512.0) {
        v / 16.0
    } else {
        v.powf(1.8)
    }
}

pub fn prophoto_encode(v: f64) -> f64 {
    if v < 1.0 / 512.0 {
        v * 16.0
    } else {
        v.powf(1.0 / 1.8)
    }
}

pub fn adobe_decode(v: f64) -> f64 {
    v.powf(ADOBE_GAMMA)
}

pub fn adobe_encode(v: f64) -> f64 {
    v.powf(1.0 / ADOBE_GAMMA)
}

pub fn bt_encode(v: f64) -> f64 {
    if BT_BETA > v {
        v * 4.5
    } else {
        BT_ALPHA * spow(v, 0.45) - (BT_ALPHA - 1.0)
    }
}

pub fn bt_decode(v: f64) -> f64 {
    let bp = BT_ALPHA * BT_BETA.powf(0.45) - (BT_ALPHA - 1.0);
    if bp > v {
        v / 4.5
    } else {
        spow((v + (BT_ALPHA - 1.0)) / BT_ALPHA, 1.0 / 0.45)
    }
}

/// Exact CCTF mode IDs matching `spk_common.h` (`0 = sRGB/P3`, `1 = ProPhoto`, `2 = Adobe RGB (1998)`, `3 = BT.709/2020`, `4 = Linear ACES`).
pub fn cctf_mode_for(cs: &str) -> Option<u32> {
    match cs {
        "sRGB" | "Display P3" => Some(0),
        "ProPhoto RGB" | "ROMM RGB" => Some(1),
        "Adobe RGB (1998)" => Some(2),
        "ITU-R BT.709" | "ITU-R BT.2020" => Some(3),
        "ACEScg" | "ACES2065-1" => Some(4),
        _ => None,
    }
}
