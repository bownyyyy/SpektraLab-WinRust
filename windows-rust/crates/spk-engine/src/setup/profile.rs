//! Film and Print stock profile loader (all 130 stocks across `assets/spektralab/profiles` and
//! `src/spektrafilm/data/profiles`, including `"derived_from"` aliases, Hanatos window/surface params,
//! `density_curves_model`, and `edr_tone_map`).
//! Exact 1:1 port of `profile.hpp` & `profile.cpp`.

use serde_json::Value;
use spk_contracts::{AssetLocator, SpkError};

use super::numeric::{nanmax, nanmin, NUM_WAVELENGTHS};

#[derive(Clone, Debug, Default)]
pub struct DensityCurvesModel {
    pub model_type: String,
    pub n_channels: usize,
    pub n_layers: usize,
    pub centers: Vec<f64>,
    pub amplitudes: Vec<f64>,
    pub sigmas: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct EdrToneMap {
    pub version: i32,
    pub domain_log2_y: [f64; 2],
    pub toe_y: f64,
    pub shoulder_y: f64,
    pub target_log2_y: Vec<f64>,
}

impl Default for EdrToneMap {
    fn default() -> Self {
        Self {
            version: 0,
            domain_log2_y: [-12.0, 0.0],
            toe_y: 0.0,
            shoulder_y: 1.0,
            target_log2_y: Vec::new(),
        }
    }
}

impl EdrToneMap {
    pub fn valid(&self) -> bool {
        self.version == 1 && self.target_log2_y.len() >= 2
    }
}

#[derive(Clone, Debug)]
pub struct ProfileInfo {
    pub stock: String,
    pub base_stock: String,
    pub name: String,
    pub profile_type: String, // "negative" | "positive"
    pub support: String,      // "film" | "paper"
    pub stage: String,        // "filming" | "printing"
    pub use_kind: String,     // "still" | "cine"
    pub antihalation: String, // "strong" | "weak" | "no"
    pub target_print: String,
    pub channel_model: String,
    pub densitometer: String,
    pub log_sensitivity_density_over_min: f64,
    pub reference_illuminant: String,
    pub viewing_illuminant: String,
}

impl Default for ProfileInfo {
    fn default() -> Self {
        Self {
            stock: String::new(),
            base_stock: String::new(),
            name: String::new(),
            profile_type: "negative".to_owned(),
            support: "film".to_owned(),
            stage: "filming".to_owned(),
            use_kind: "still".to_owned(),
            antihalation: "weak".to_owned(),
            target_print: String::new(),
            channel_model: "color".to_owned(),
            densitometer: "status_M".to_owned(),
            log_sensitivity_density_over_min: 0.2,
            reference_illuminant: "D55".to_owned(),
            viewing_illuminant: "D50".to_owned(),
        }
    }
}

impl ProfileInfo {
    pub fn is_positive(&self) -> bool {
        self.profile_type == "positive"
    }

    pub fn lookup_stock(&self) -> &str {
        if self.base_stock.is_empty() {
            &self.stock
        } else {
            &self.base_stock
        }
    }

    pub fn is_monochrome(&self) -> bool {
        self.channel_model == "bw" || self.channel_model == "monochrome"
    }
}

#[derive(Clone, Debug, Default)]
pub struct ProfileData {
    pub wavelengths: Vec<f64>,               // 81
    pub log_sensitivity: Vec<f64>,           // 81 * 3
    pub channel_density: Vec<f64>,           // 81 * 3
    pub base_density: Vec<f64>,              // 81
    pub midscale_neutral_density: Vec<f64>,  // 81 (optional)
    pub log_exposure: Vec<f64>,              // n_exposure
    pub n_exposure: usize,
    pub density_curves: Vec<f64>,            // n_exposure * 3
    pub density_curves_layers: Vec<f64>,     // n_exposure * 3 * 3 (optional)
    pub adaptation_window_params: Vec<f64>,  // 4 (erf4) or 8 (logiflex8)
    pub adaptation_surface_params: Vec<f64>, // rows * cols (3 * 15)
    pub adaptation_surface_rows: usize,
    pub adaptation_surface_cols: usize,
    pub model: DensityCurvesModel,
    pub edr_tone_map: EdrToneMap,
}

#[derive(Clone, Debug, Default)]
pub struct Profile {
    pub info: ProfileInfo,
    pub data: ProfileData,
    /// `density_curves - nanmin(density_curves, axis=0)` (`profile.cpp:168-174`).
    pub normalized_curves: Vec<f64>,
    pub density_min: [f64; 3],
    pub density_max: [f64; 3],
    pub raw_bytes: Vec<u8>,
}

fn valid_stock_name(stock: &str) -> Result<(), SpkError> {
    if stock.is_empty() || stock.len() > 96 {
        return Err(SpkError::InvalidParam("bad stock name".into()));
    }
    if !stock
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
    {
        return Err(SpkError::InvalidParam(format!("bad stock name '{stock}'")));
    }
    Ok(())
}

fn json_num_or_nan(v: &Value) -> f64 {
    if v.is_null() {
        f64::NAN
    } else if let Some(f) = v.as_f64() {
        f
    } else if let Some(s) = v.as_str() {
        match s {
            "NaN" | "nan" => f64::NAN,
            "Infinity" | "inf" => f64::INFINITY,
            "-Infinity" | "-inf" => f64::NEG_INFINITY,
            _ => s.parse::<f64>().unwrap_or(f64::NAN),
        }
    } else {
        f64::NAN
    }
}

fn want_vec(parent: &Value, key: &str, expect: usize) -> Result<Vec<f64>, SpkError> {
    let arr = parent
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| SpkError::Asset(format!("{key}: expected a list of numbers")))?;
    if expect > 0 && arr.len() != expect {
        return Err(SpkError::Asset(format!(
            "{key}: expected {expect} values, got {}",
            arr.len()
        )));
    }
    Ok(arr.iter().map(json_num_or_nan).collect())
}

fn want_mat(parent: &Value, key: &str, rows: usize, cols: usize) -> Result<(Vec<f64>, usize, usize), SpkError> {
    let arr = parent
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| SpkError::Asset(format!("{key}: expected a 2-D list of numbers")))?;
    let r = arr.len();
    let c = arr.first().and_then(Value::as_array).map_or(0, Vec::len);
    if (rows > 0 && r != rows) || (cols > 0 && c != cols) {
        return Err(SpkError::Asset(format!(
            "{key}: expected ({rows}, {cols}), got ({r}, {c})"
        )));
    }
    let mut out = Vec::with_capacity(r * c);
    for row in arr {
        let row_arr = row
            .as_array()
            .ok_or_else(|| SpkError::Asset(format!("{key}: row is not a list")))?;
        if row_arr.len() != c {
            return Err(SpkError::Asset(format!("{key}: ragged rows")));
        }
        for v in row_arr {
            out.push(json_num_or_nan(v));
        }
    }
    Ok((out, r, c))
}

fn want_3d(parent: &Value, key: &str, d0: usize, d1: usize, d2: usize) -> Result<Vec<f64>, SpkError> {
    let a0 = parent
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| SpkError::Asset(format!("{key}: expected a 3-D list")))?;
    if a0.len() != d0 {
        return Err(SpkError::Asset(format!("{key}: expected dim0={d0}, got {}", a0.len())));
    }
    let mut out = Vec::with_capacity(d0 * d1 * d2);
    for r0 in a0 {
        let a1 = r0
            .as_array()
            .ok_or_else(|| SpkError::Asset(format!("{key}: expected 3-D list")))?;
        if a1.len() != d1 {
            return Err(SpkError::Asset(format!("{key}: expected dim1={d1}")));
        }
        for r1 in a1 {
            let a2 = r1
                .as_array()
                .ok_or_else(|| SpkError::Asset(format!("{key}: expected 3-D list")))?;
            if a2.len() != d2 {
                return Err(SpkError::Asset(format!("{key}: expected dim2={d2}")));
            }
            for v in a2 {
                out.push(json_num_or_nan(v));
            }
        }
    }
    Ok(out)
}

fn str_or(j: &Value, key: &str, fallback: &str) -> String {
    j.get(key)
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .to_owned()
}

fn override_info(in_obj: &Value, info: &mut ProfileInfo) {
    if !in_obj.is_object() {
        return;
    }
    let take = |key: &str, slot: &mut String| {
        if let Some(s) = in_obj.get(key).and_then(Value::as_str) {
            *slot = s.to_owned();
        }
    };
    take("name", &mut info.name);
    take("type", &mut info.profile_type);
    take("support", &mut info.support);
    take("stage", &mut info.stage);
    take("use", &mut info.use_kind);
    take("antihalation", &mut info.antihalation);
    take("target_print", &mut info.target_print);
    take("channel_model", &mut info.channel_model);
    take("densitometer", &mut info.densitometer);
    take("reference_illuminant", &mut info.reference_illuminant);
    take("viewing_illuminant", &mut info.viewing_illuminant);
    if let Some(v) = in_obj
        .get("log_sensitivity_density_over_min")
        .and_then(Value::as_f64)
    {
        info.log_sensitivity_density_over_min = v;
    }
}

impl Profile {
    pub fn from_json(root: &Value, raw_bytes: Vec<u8>) -> Result<Self, SpkError> {
        let in_obj = root
            .get("info")
            .filter(|v| v.is_object())
            .ok_or_else(|| SpkError::Asset("profile has no 'info' object".into()))?;

        let stock = str_or(in_obj, "stock", "");
        let info = ProfileInfo {
            name: str_or(in_obj, "name", &stock),
            profile_type: str_or(in_obj, "type", "negative"),
            support: str_or(in_obj, "support", "film"),
            stage: str_or(in_obj, "stage", "filming"),
            use_kind: str_or(in_obj, "use", "still"),
            antihalation: str_or(in_obj, "antihalation", "weak"),
            target_print: str_or(in_obj, "target_print", ""),
            channel_model: str_or(in_obj, "channel_model", "color"),
            densitometer: str_or(in_obj, "densitometer", "status_M"),
            log_sensitivity_density_over_min: in_obj
                .get("log_sensitivity_density_over_min")
                .and_then(Value::as_f64)
                .unwrap_or(0.2),
            reference_illuminant: str_or(in_obj, "reference_illuminant", "D55"),
            viewing_illuminant: str_or(in_obj, "viewing_illuminant", "D50"),
            stock,
            base_stock: String::new(),
        };

        if info.profile_type != "negative" && info.profile_type != "positive" {
            return Err(SpkError::Asset(format!(
                "profile '{}': type is '{}', expected negative or positive",
                info.stock, info.profile_type
            )));
        }

        let d = root
            .get("data")
            .filter(|v| v.is_object())
            .ok_or_else(|| SpkError::Asset(format!("profile '{}' has no 'data' object", info.stock)))?;

        let wavelengths = want_vec(d, "wavelengths", NUM_WAVELENGTHS)?;
        let (log_sensitivity, _, _) = want_mat(d, "log_sensitivity", NUM_WAVELENGTHS, 3)?;
        let (channel_density, _, _) = want_mat(d, "channel_density", NUM_WAVELENGTHS, 3)?;
        let base_density = want_vec(d, "base_density", NUM_WAVELENGTHS)?;
        let midscale_neutral_density = if d.get("midscale_neutral_density").is_some() {
            want_vec(d, "midscale_neutral_density", NUM_WAVELENGTHS)?
        } else {
            Vec::new()
        };

        let log_exposure = want_vec(d, "log_exposure", 0)?;
        let n_exposure = log_exposure.len();
        if n_exposure < 2 {
            return Err(SpkError::Asset(format!(
                "profile '{}': log_exposure needs at least two points",
                info.stock
            )));
        }
        let (density_curves, _, _) = want_mat(d, "density_curves", n_exposure, 3)?;
        let density_curves_layers = if d.get("density_curves_layers").is_some() {
            want_3d(d, "density_curves_layers", n_exposure, 3, 3)?
        } else {
            Vec::new()
        };

        let adaptation_window_params = if d.get("hanatos2025_adaptation_window_params").is_some() {
            want_vec(d, "hanatos2025_adaptation_window_params", 0)?
        } else {
            Vec::new()
        };
        if !adaptation_window_params.is_empty()
            && adaptation_window_params.len() != 4
            && adaptation_window_params.len() != 8
        {
            return Err(SpkError::Asset(format!(
                "profile '{}': spectral bandpass window has {} params; expected 4 or 8",
                info.stock,
                adaptation_window_params.len()
            )));
        }

        let (adaptation_surface_params, adaptation_surface_rows, adaptation_surface_cols) =
            if d.get("hanatos2025_adaptation_surface_params").is_some() {
                want_mat(d, "hanatos2025_adaptation_surface_params", 0, 0)?
            } else {
                (Vec::new(), 0, 0)
            };

        let mut model = DensityCurvesModel::default();
        if let Some(m) = d.get("density_curves_model").filter(|v| v.is_object()) {
            model.model_type = str_or(m, "model_type", "cdfs");
            let (centers, r, c) = want_mat(m, "centers", 0, 0)?;
            let (amplitudes, _, _) = want_mat(m, "amplitudes", r, c)?;
            let (sigmas, _, _) = want_mat(m, "sigmas", r, c)?;
            model.n_channels = r;
            model.n_layers = c;
            model.centers = centers;
            model.amplitudes = amplitudes;
            model.sigmas = sigmas;
        }

        let mut edr_tone_map = EdrToneMap::default();
        if let Some(edr) = d.get("edr_tone_map").filter(|v| v.is_object()) {
            edr_tone_map.version = edr.get("version").and_then(Value::as_i64).unwrap_or(0) as i32;
            let dom = want_vec(edr, "domain_log2_y", 2)?;
            edr_tone_map.domain_log2_y = [dom[0], dom[1]];
            edr_tone_map.toe_y = edr.get("toe_y").and_then(Value::as_f64).unwrap_or(0.0);
            edr_tone_map.shoulder_y = edr.get("shoulder_y").and_then(Value::as_f64).unwrap_or(1.0);
            edr_tone_map.target_log2_y = want_vec(edr, "target_log2_y", 0)?;
        }

        let mut normalized_curves = vec![0.0; density_curves.len()];
        let mut density_min = [0.0; 3];
        let mut density_max = [0.0; 3];
        for c in 0..3 {
            density_min[c] = nanmin(&density_curves, c, n_exposure, 3);
            for k in 0..n_exposure {
                normalized_curves[3 * k + c] = density_curves[3 * k + c] - density_min[c];
            }
            density_max[c] = nanmax(&normalized_curves, c, n_exposure, 3);
        }

        Ok(Self {
            info,
            data: ProfileData {
                wavelengths,
                log_sensitivity,
                channel_density,
                base_density,
                midscale_neutral_density,
                log_exposure,
                n_exposure,
                density_curves,
                density_curves_layers,
                adaptation_window_params,
                adaptation_surface_params,
                adaptation_surface_rows,
                adaptation_surface_cols,
                model,
                edr_tone_map,
            },
            normalized_curves,
            density_min,
            density_max,
            raw_bytes,
        })
    }
}

pub fn load_profile(locator: &AssetLocator, stock: &str) -> Result<Profile, SpkError> {
    valid_stock_name(stock)?;
    let path = locator
        .resolve_stock_profile_json(stock)
        .ok_or_else(|| SpkError::Asset(format!("no profile '{stock}' on disk")))?;
    let raw_bytes = std::fs::read(&path)?;
    let text = std::str::from_utf8(&raw_bytes)
        .map_err(|e| SpkError::Asset(format!("profile '{stock}' UTF-8 error: {e}")))?;
    let root: Value = serde_json::from_str(text)
        .map_err(|e| SpkError::Asset(format!("profile '{stock}' JSON error: {e}")))?;

    if let Some(base_stock) = root.get("derived_from").and_then(Value::as_str) {
        valid_stock_name(base_stock)?;
        let base_path = locator
            .resolve_stock_profile_json(base_stock)
            .ok_or_else(|| SpkError::Asset(format!("base profile '{base_stock}' for '{stock}' not found")))?;
        let base_bytes = std::fs::read(&base_path)?;
        let base_text = std::str::from_utf8(&base_bytes)
            .map_err(|e| SpkError::Asset(format!("base profile '{base_stock}' UTF-8 error: {e}")))?;
        let base_root: Value = serde_json::from_str(base_text)
            .map_err(|e| SpkError::Asset(format!("base profile '{base_stock}' JSON error: {e}")))?;
        if base_root.get("derived_from").and_then(Value::as_str).is_some() {
            return Err(SpkError::Asset(format!(
                "profile '{stock}' is derived from '{base_stock}', itself an alias"
            )));
        }
        let mut out = Profile::from_json(&base_root, base_bytes)?;
        if let Some(in_obj) = root.get("info") {
            override_info(in_obj, &mut out.info);
        }
        if let Some(ov_obj) = root.get("override_info") {
            override_info(ov_obj, &mut out.info);
        }
        out.info.stock = stock.to_owned();
        out.info.base_stock = base_stock.to_owned();
        if !out.data.edr_tone_map.valid() {
            if let Some(edr) = super::edr_tables::fallback_edr_tone_map(out.info.lookup_stock()) {
                out.data.edr_tone_map = edr;
            }
        }
        return Ok(out);
    }

    let mut out = Profile::from_json(&root, raw_bytes)?;
    if out.info.stock.is_empty() {
        out.info.stock = stock.to_owned();
    }
    if !out.data.edr_tone_map.valid() {
        if let Some(edr) = super::edr_tables::fallback_edr_tone_map(out.info.lookup_stock()) {
            out.data.edr_tone_map = edr;
        }
    }
    Ok(out)
}
