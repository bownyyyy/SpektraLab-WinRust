//! Complete 140-field `Params` tree, `init_params`, `apply_wire_delta`, `apply_product_defaults`,
//! `apply_halation_preset`, and `digest` (`params.hpp` & `params.cpp`).

use serde_json::{Map, Value};
use spk_contracts::wire::{find_wire_field, WireFieldType};
use spk_contracts::{AssetLocator, SpkError};

use super::cam16::GamutCompressSpec;
use super::curves::{DirCouplersParams, PrintCurvesMorphParams};
use super::diffusion::{
    DiffusionFilterParams, HalationParams, LensAberrationsParams, BACK_REFLECTION_STRENGTH,
};
use super::hanatos::HanatosSettings;
use super::latitude_hdr::SceneLatitudeParams;
use super::profile::{load_profile, Profile};

#[derive(Clone, Debug)]
pub struct CameraParams {
    pub exposure_compensation_ev: f64,
    pub auto_exposure: bool,
    pub auto_exposure_method: String,
    pub lens_blur_um: f64,
    pub film_format_mm: f64,
    pub filter: String,
    pub filter_uv: [f64; 3],
    pub filter_ir: [f64; 3],
    pub scene_curve: String,
    pub scene_layers: String,
    pub scene_latitude: SceneLatitudeParams,
    pub diffusion_filter: DiffusionFilterParams,
    pub lens_aberrations: LensAberrationsParams,
}

impl Default for CameraParams {
    fn default() -> Self {
        Self {
            exposure_compensation_ev: 0.0,
            auto_exposure: true,
            auto_exposure_method: "center_weighted".to_owned(),
            lens_blur_um: 0.0,
            film_format_mm: 35.0,
            filter: String::new(),
            filter_uv: [0.0, 410.0, 8.0],
            filter_ir: [0.0, 675.0, 15.0],
            scene_curve: String::new(),
            scene_layers: String::new(),
            scene_latitude: SceneLatitudeParams::default(),
            diffusion_filter: DiffusionFilterParams::default(),
            lens_aberrations: LensAberrationsParams::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct EnlargerParams {
    pub illuminant: String,
    pub print_exposure: f64,
    pub print_exposure_compensation: bool,
    pub normalize_print_exposure: bool,
    pub y_filter_shift: f64,
    pub m_filter_shift: f64,
    pub filter_shift_scale: f64,
    pub y_filter_neutral: f64,
    pub m_filter_neutral: f64,
    pub c_filter_neutral: f64,
    pub lens_blur: f64,
    pub diffusion_filter: DiffusionFilterParams,
    pub preflash_exposure: f64,
    pub preflash_y_filter_shift: f64,
    pub preflash_m_filter_shift: f64,
}

impl Default for EnlargerParams {
    fn default() -> Self {
        Self {
            illuminant: "TH-KG3".to_owned(),
            print_exposure: 1.0,
            print_exposure_compensation: true,
            normalize_print_exposure: true,
            y_filter_shift: 0.0,
            m_filter_shift: 0.0,
            filter_shift_scale: 1.0,
            y_filter_neutral: 55.0,
            m_filter_neutral: 65.0,
            c_filter_neutral: 0.0,
            lens_blur: 0.0,
            diffusion_filter: DiffusionFilterParams::default(),
            preflash_exposure: 0.0,
            preflash_y_filter_shift: 0.0,
            preflash_m_filter_shift: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScannerParams {
    pub lens_blur: f64,
    pub white_correction: bool,
    pub black_correction: bool,
    pub white_level: f64,
    pub black_level: f64,
    pub unsharp_mask: [f64; 2],
}

impl Default for ScannerParams {
    fn default() -> Self {
        Self {
            lens_blur: 0.0,
            white_correction: false,
            black_correction: false,
            white_level: 0.98,
            black_level: 0.01,
            unsharp_mask: [0.7, 0.7],
        }
    }
}

#[derive(Clone, Debug)]
pub struct GrainParams {
    pub active: bool,
    pub sublayers_active: bool,
    pub amount: f64,
    pub softness_um: f64,
    pub particle_area_um2: f64,
    pub particle_scale: [f64; 3],
    pub particle_scale_layers: [f64; 3],
    pub density_min: [f64; 3],
    pub uniformity: [f64; 3],
    pub blur: f64,
    pub blur_dye_clouds_um: f64,
    pub micro_structure: [f64; 2],
    pub n_sub_layers: usize,
}

impl Default for GrainParams {
    fn default() -> Self {
        Self {
            active: true,
            sublayers_active: true,
            amount: 1.0,
            softness_um: 0.0,
            particle_area_um2: 0.2,
            particle_scale: [1.6, 1.6, 3.2],
            particle_scale_layers: [2.0, 1.0, 0.5],
            density_min: [0.03, 0.03, 0.03],
            uniformity: [0.97, 0.99, 0.97],
            blur: 0.65,
            blur_dye_clouds_um: 1.0,
            micro_structure: [0.2, 30.0],
            n_sub_layers: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct GlareParams {
    pub active: bool,
    pub amount: f64,
    pub percent: f64,
    pub roughness: f64,
    pub blur: f64,
}

impl Default for GlareParams {
    fn default() -> Self {
        Self {
            active: true,
            amount: 1.0,
            percent: 0.03,
            roughness: 0.7,
            blur: 0.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OverscanParams {
    pub active: bool,
    pub format: String,
    pub mode: String,
    pub camera_seed: i32,
    pub frame_seed: i32,
    pub frame_number: i32,
    pub fog: f64,
    pub leaks: f64,
    pub edge_text: String,
    pub f_number: f64,
    pub gate: String,
    pub holes: String,
    pub carrier: String,
    pub perforation: String,
    pub falloff: f64,
    pub pair: bool,
}

impl Default for OverscanParams {
    fn default() -> Self {
        Self {
            active: false,
            format: "135".to_owned(),
            mode: "strip".to_owned(),
            camera_seed: 1,
            frame_seed: 1,
            frame_number: 0,
            fog: 1.0,
            leaks: 0.0,
            edge_text: String::new(),
            f_number: 0.0,
            gate: "auto".to_owned(),
            holes: "white".to_owned(),
            carrier: "none".to_owned(),
            perforation: "none".to_owned(),
            falloff: 0.0,
            pair: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DateImprintParams {
    pub active: bool,
    pub text: String,
    pub text_b: String,
    pub data_text: String,
    pub data_placement: String,
    pub data_leader: String,
    pub placement: String,
    pub exposure_ev: f64,
    pub style: String,
    pub size: f64,
    pub corner: String,
    pub inset_x: f64,
    pub inset_y: f64,
}

impl Default for DateImprintParams {
    fn default() -> Self {
        Self {
            active: false,
            text: String::new(),
            text_b: String::new(),
            data_text: String::new(),
            data_placement: "gap".to_owned(),
            data_leader: String::new(),
            placement: "frame".to_owned(),
            exposure_ev: 5.5,
            style: "lcd".to_owned(),
            size: 1.0,
            corner: "br".to_owned(),
            inset_x: 3.0,
            inset_y: 2.4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LeakParams {
    pub kind: String,
    pub amount: f64,
    pub rate: f64,
    pub front: f64,
    pub seed: i32,
    pub edge: f64,
}

impl Default for LeakParams {
    fn default() -> Self {
        Self {
            kind: "off".to_owned(),
            amount: 1.0,
            rate: 1.0,
            front: -1.0,
            seed: 0,
            edge: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FilmRenderingParams {
    pub density_curve_gamma: f64,
    pub grain: GrainParams,
    pub halation: HalationParams,
    pub dir_couplers: DirCouplersParams,
    pub glare: GlareParams,
    pub overscan: OverscanParams,
    pub date_imprint: DateImprintParams,
    pub leak: LeakParams,
}

impl Default for FilmRenderingParams {
    fn default() -> Self {
        Self {
            density_curve_gamma: 1.0,
            grain: GrainParams::default(),
            halation: HalationParams::default(),
            dir_couplers: DirCouplersParams::default(),
            glare: GlareParams::default(),
            overscan: OverscanParams::default(),
            date_imprint: DateImprintParams::default(),
            leak: LeakParams::default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContrastMaskParams {
    pub active: bool,
    pub highlights: f64,
    pub shadows: f64,
    pub core: f64,
    pub scale: f64,
    pub scheme: String,
}

impl Default for ContrastMaskParams {
    fn default() -> Self {
        Self {
            active: false,
            highlights: 0.0,
            shadows: 0.0,
            core: 1.0,
            scale: 0.03,
            scheme: "gaussian".to_owned(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct PrintRenderingParams {
    pub glare: GlareParams,
    pub density_curves_morph: PrintCurvesMorphParams,
    pub contrast_mask: ContrastMaskParams,
    pub edr_enabled: bool,
}

#[derive(Clone, Debug)]
pub struct GeometryParams {
    pub crop_x: f64,
    pub crop_y: f64,
    pub crop_w: f64,
    pub crop_h: f64,
    pub rotation_deg: f64,
    pub quarter_turns: i32,
    pub flip_h: bool,
    pub flip_v: bool,
}

impl Default for GeometryParams {
    fn default() -> Self {
        Self {
            crop_x: 0.0,
            crop_y: 0.0,
            crop_w: 1.0,
            crop_h: 1.0,
            rotation_deg: 0.0,
            quarter_turns: 0,
            flip_h: false,
            flip_v: false,
        }
    }
}

impl GeometryParams {
    pub fn is_identity(&self) -> bool {
        self.crop_x == 0.0
            && self.crop_y == 0.0
            && self.crop_w == 1.0
            && self.crop_h == 1.0
            && self.rotation_deg == 0.0
            && self.quarter_turns == 0
            && !self.flip_h
            && !self.flip_v
    }
}

#[derive(Clone, Debug)]
pub struct IOParams {
    pub input_color_space: String,
    pub input_cctf_decoding: bool,
    pub output_color_space: String,
    pub output_cctf_encoding: bool,
    pub input_gamut_compress: GamutCompressSpec,
    pub output_gamut_compress: GamutCompressSpec,
    pub geometry: GeometryParams,
    pub preview_long_edge: i32,
    pub scan_film: bool,
    pub digital_intermediate: bool,
    pub digital_intermediate_blue_compensation: bool,
    pub scan_hdr_headroom: f64,
    pub scan_hdr_stretch: bool,
    pub scan_hdr_output_scale: f64,
}

impl Default for IOParams {
    fn default() -> Self {
        Self {
            input_color_space: "ProPhoto RGB".to_owned(),
            input_cctf_decoding: false,
            output_color_space: "ProPhoto RGB".to_owned(),
            output_cctf_encoding: true,
            input_gamut_compress: GamutCompressSpec::input_default(),
            output_gamut_compress: GamutCompressSpec::output_default(),
            geometry: GeometryParams::default(),
            preview_long_edge: 1600,
            scan_film: false,
            digital_intermediate: false,
            digital_intermediate_blue_compensation: false,
            scan_hdr_headroom: 0.0,
            scan_hdr_stretch: false,
            scan_hdr_output_scale: 1.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct DebugParams {
    pub deactivate_spatial_effects: bool,
    pub deactivate_stochastic_effects: bool,
    pub lut_mode: bool,
    /// When `true` (or `SPK_V2_REFERENCE_OPTICAL` is set), bypasses v2 `minilab` and `negative_hue`
    /// to match the upstream open-source `spektrafilm` optical model (used for `.npz` baselines).
    pub reference_optical: bool,
}

#[derive(Clone, Debug)]
pub struct SettingsParams {
    pub hanatos: HanatosSettings,
    pub preview_mode: bool,
    pub neutral_print_filters_from_database: bool,
    pub striped: bool,
    pub strip_rows: i32,
    pub strip_budget_bytes: i32,
    pub film_seed: i32,
}

impl Default for SettingsParams {
    fn default() -> Self {
        Self {
            hanatos: HanatosSettings::default(),
            preview_mode: false,
            neutral_print_filters_from_database: true,
            striped: false,
            strip_rows: 0,
            strip_budget_bytes: 0,
            film_seed: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Params {
    pub film_stock: String,
    pub print_stock: String,
    pub film: Profile,
    pub print: Profile,
    pub di_paper: Profile,
    pub film_render: FilmRenderingParams,
    pub print_render: PrintRenderingParams,
    pub camera: CameraParams,
    pub enlarger: EnlargerParams,
    pub scanner: ScannerParams,
    pub io: IOParams,
    pub debug: DebugParams,
    pub settings: SettingsParams,
}

pub fn apply_halation_preset(p: &mut Params) {
    if p.film.info.support != "film" {
        return;
    }
    let defaults = HalationParams::default();
    p.film_render.halation.halation_strength = defaults.halation_strength;
    p.film_render.halation.halation_first_sigma_um = defaults.halation_first_sigma_um;
    p.film_render.halation.back_reflection = false;

    let use_k = p.film.info.use_kind.as_str();
    let ah = if p.film_render.halation.antihalation_removed {
        "no"
    } else {
        p.film.info.antihalation.as_str()
    };
    let sigma = if use_k == "cine" { 50.0 } else { 65.0 };
    let strength = match ah {
        "strong" => [0.015, 0.005, 0.0],
        "weak" => [0.08, 0.02, 0.0],
        "no" => BACK_REFLECTION_STRENGTH,
        _ => return,
    };
    if use_k != "still" && use_k != "cine" {
        return;
    }
    p.film_render.halation.halation_first_sigma_um = [sigma, sigma, sigma];
    p.film_render.halation.halation_strength = strength;
    p.film_render.halation.back_reflection = ah == "no";
}

fn apply_film_specifics(p: &mut Params) {
    let dc = &mut p.film_render.dir_couplers;
    if p.film.info.is_positive() {
        dc.gamma_samelayer_rgb = [0.12, 0.08, 0.06];
        dc.gamma_interlayer_r_to_gb = [0.12, 0.06];
        dc.gamma_interlayer_g_to_rb = [0.08, 0.06];
        dc.gamma_interlayer_b_to_rg = [0.06, 0.06];
    } else {
        dc.gamma_samelayer_rgb = [0.336, 0.319, 0.273];
        dc.gamma_interlayer_r_to_gb = [0.353, 0.302];
        dc.gamma_interlayer_g_to_rb = [0.154, 0.353];
        dc.gamma_interlayer_b_to_rg = [0.168, 0.226];
    }
    let stock = p.film.info.stock.clone();
    if stock == "fujifilm_velvia_100" {
        dc.gamma_samelayer_rgb = [0.108, 0.072, 0.054];
        dc.gamma_interlayer_r_to_gb = [0.108, 0.054];
        dc.gamma_interlayer_g_to_rb = [0.072, 0.054];
        dc.gamma_interlayer_b_to_rg = [0.054, 0.054];
    } else if stock == "fujifilm_provia_100f" {
        dc.gamma_samelayer_rgb = [0.156, 0.104, 0.078];
        dc.gamma_interlayer_r_to_gb = [0.156, 0.078];
        dc.gamma_interlayer_g_to_rb = [0.104, 0.078];
        dc.gamma_interlayer_b_to_rg = [0.078, 0.078];
    }
    apply_halation_preset(p);
}

pub fn apply_product_defaults(p: &mut Params, product_defaults: bool) {
    if product_defaults {
        p.enlarger.print_exposure_compensation = false;
    }
}

pub fn digest(p: &mut Params, neutral_filters: &Value) {
    if p.settings.neutral_print_filters_from_database {
        if let Some(by_film) = neutral_filters
            .get(&p.print.info.stock)
            .and_then(|v| v.get(&p.enlarger.illuminant))
        {
            let row = by_film
                .get(&p.film.info.stock)
                .filter(|v| v.is_array())
                .or_else(|| {
                    if p.film.info.base_stock.is_empty() {
                        None
                    } else {
                        by_film.get(&p.film.info.base_stock).filter(|v| v.is_array())
                    }
                });
            if let Some(arr) = row.and_then(Value::as_array) {
                if arr.len() == 3 {
                    p.enlarger.c_filter_neutral = arr[0].as_f64().unwrap_or(0.0);
                    p.enlarger.m_filter_neutral = arr[1].as_f64().unwrap_or(65.0);
                    p.enlarger.y_filter_neutral = arr[2].as_f64().unwrap_or(55.0);
                }
            }
        }
    }

    if p.settings.preview_mode {
        p.enlarger.lens_blur = 0.0;
        p.film_render.dir_couplers.diffusion_size_um = 0.0;
        p.film_render.grain.active = false;
        p.film_render.grain.particle_area_um2 = 0.0;
        p.film_render.grain.blur = 0.0;
        p.print_render.glare.blur = 0.0;
        p.camera.lens_blur_um = 0.0;
        p.scanner.lens_blur = 0.0;
        p.scanner.unsharp_mask = [0.0, 0.0];
    }

    apply_film_specifics(p);

    if p.debug.lut_mode {
        p.debug.deactivate_spatial_effects = true;
        p.debug.deactivate_stochastic_effects = true;
        p.camera.auto_exposure = false;
        p.camera.exposure_compensation_ev = 0.0;
        p.camera.scene_latitude.active = false;
        p.camera.scene_latitude.b_active = false;
        p.camera.scene_latitude.split = 0.0;
        p.camera.scene_layers.clear();
        p.enlarger.print_exposure_compensation = false;
        p.enlarger.print_exposure = 1.0;
        p.film_render.halation.boost_ev = 0.0;
        p.film_render.halation.headroom_ev = 0.0;
        p.film_render.overscan.active = false;
        p.film_render.date_imprint.active = false;
        p.film_render.leak.kind = "off".to_owned();
        p.film_render.leak.edge = 0.0;
        p.print_render.contrast_mask.active = false;
        p.scanner.white_correction = false;
        p.scanner.black_correction = false;
        p.scanner.unsharp_mask = [0.0, 0.0];
    }

    if p.debug.deactivate_spatial_effects {
        p.film_render.halation.active = false;
        p.film_render.halation.scatter_core_um = [0.0, 0.0, 0.0];
        p.film_render.halation.scatter_tail_um = [0.0, 0.0, 0.0];
        p.film_render.halation.halation_first_sigma_um = [0.0, 0.0, 0.0];
        p.film_render.dir_couplers.diffusion_size_um = 0.0;
        p.film_render.grain.blur = 0.0;
        p.film_render.grain.softness_um = 0.0;
        p.film_render.grain.blur_dye_clouds_um = 0.0;
        p.film_render.grain.micro_structure[0] = 0.0;
        p.print_render.glare.blur = 0.0;
        p.print_render.contrast_mask.active = false;
        p.camera.lens_blur_um = 0.0;
        p.enlarger.lens_blur = 0.0;
        p.enlarger.diffusion_filter.active = false;
        p.camera.diffusion_filter.active = false;
        p.camera.lens_aberrations.active = false;
        p.scanner.lens_blur = 0.0;
        p.scanner.unsharp_mask = [0.0, 0.0];
    }

    if p.debug.deactivate_stochastic_effects {
        p.film_render.grain.active = false;
        p.print_render.glare.active = false;
    }
}

pub fn init_params(
    locator: &AssetLocator,
    film_stock: &str,
    print_stock: &str,
    neutral_filters: &Value,
) -> Result<Params, SpkError> {
    let film = load_profile(locator, film_stock)?;
    let print = load_profile(locator, print_stock)?;
    let di_paper_id = if film.info.target_print.is_empty() {
        print_stock
    } else {
        film.info.target_print.as_str()
    };
    let di_paper = load_profile(locator, di_paper_id)?;

    let mut out = Params {
        film_stock: if film.info.stock.is_empty() {
            film_stock.to_owned()
        } else {
            film.info.stock.clone()
        },
        print_stock: if print.info.stock.is_empty() {
            print_stock.to_owned()
        } else {
            print.info.stock.clone()
        },
        film,
        print,
        di_paper,
        ..Params::default()
    };
    digest(&mut out, neutral_filters);
    Ok(out)
}

pub fn apply_wire_delta(p: &mut Params, delta: &Map<String, Value>) {
    let mut touched_neutral_filter = false;
    for (k, v) in delta {
        if k == "product_defaults" || k == "film_stock" || k == "print_stock" {
            continue;
        }
        if k == "c_filter_neutral" || k == "m_filter_neutral" || k == "y_filter_neutral" {
            touched_neutral_filter = true;
        }
        let Some(spec) = find_wire_field(k) else {
            continue;
        };
        match spec.field_type {
            WireFieldType::Float => {
                if let Some(f) = v.as_f64() {
                    set_float_path(p, spec.path, f);
                }
            }
            WireFieldType::Bool => {
                if let Some(b) = v.as_bool() {
                    set_bool_path(p, spec.path, b);
                }
            }
            WireFieldType::Str => {
                if let Some(s) = v.as_str() {
                    set_str_path(p, spec.path, s);
                }
            }
            WireFieldType::Int => {
                if let Some(i) = v.as_i64().or_else(|| v.as_f64().map(|n| n as i64)) {
                    set_int_path(p, spec.path, i as i32);
                }
            }
        }
    }
    // Keep database neutral print filters active when the wire payload carries the untouched
    // schema sentinel defaults `(0, 65, 55)` (`default_wire_payload`), while honouring explicit
    // overrides such as Ilford Multigrade `00..5` grade presets (`paper_grades.json`).
    if touched_neutral_filter {
        let is_schema_default = (p.enlarger.c_filter_neutral - 0.0).abs() < 1e-9
            && (p.enlarger.m_filter_neutral - 65.0).abs() < 1e-9
            && (p.enlarger.y_filter_neutral - 55.0).abs() < 1e-9;
        p.settings.neutral_print_filters_from_database = is_schema_default;
    }
}

fn set_float_path(p: &mut Params, path: &str, v: f64) {
    match path {
        "camera.exposure_compensation_ev" => p.camera.exposure_compensation_ev = v,
        "camera.film_format_mm" => p.camera.film_format_mm = v,
        "camera.lens_blur_um" => p.camera.lens_blur_um = v,
        "film_render.halation.halation_amount" => p.film_render.halation.halation_amount = v,
        "film_render.halation.boost_ev" => p.film_render.halation.boost_ev = v,
        "film_render.halation.headroom_ev" => p.film_render.halation.headroom_ev = v,
        "film_render.dir_couplers.amount" => p.film_render.dir_couplers.amount = v,
        "film_render.density_curve_gamma" => p.film_render.density_curve_gamma = v,
        "io.geometry.crop_x" => p.io.geometry.crop_x = v,
        "io.geometry.crop_y" => p.io.geometry.crop_y = v,
        "io.geometry.crop_w" => p.io.geometry.crop_w = v,
        "io.geometry.crop_h" => p.io.geometry.crop_h = v,
        "io.geometry.rotation_deg" => p.io.geometry.rotation_deg = v,
        "enlarger.print_exposure" => p.enlarger.print_exposure = v,
        "enlarger.m_filter_shift" => p.enlarger.m_filter_shift = v,
        "enlarger.y_filter_shift" => p.enlarger.y_filter_shift = v,
        "enlarger.filter_shift_scale" => p.enlarger.filter_shift_scale = v,
        "enlarger.c_filter_neutral" => p.enlarger.c_filter_neutral = v,
        "enlarger.m_filter_neutral" => p.enlarger.m_filter_neutral = v,
        "enlarger.y_filter_neutral" => p.enlarger.y_filter_neutral = v,
        "enlarger.preflash_exposure" => p.enlarger.preflash_exposure = v,
        "scanner.lens_blur" => p.scanner.lens_blur = v,
        "print_render.contrast_mask.highlights" => p.print_render.contrast_mask.highlights = v,
        "print_render.contrast_mask.shadows" => p.print_render.contrast_mask.shadows = v,
        "print_render.contrast_mask.core" => p.print_render.contrast_mask.core = v,
        "print_render.contrast_mask.scale" => p.print_render.contrast_mask.scale = v,
        "camera.scene_latitude.highlight_knee" => p.camera.scene_latitude.highlight_knee = v,
        "camera.scene_latitude.highlight_room" => p.camera.scene_latitude.highlight_room = v,
        "camera.scene_latitude.shadow_knee" => p.camera.scene_latitude.shadow_knee = v,
        "camera.scene_latitude.shadow_room" => p.camera.scene_latitude.shadow_room = v,
        "camera.scene_latitude.rolloff" => p.camera.scene_latitude.rolloff = v,
        "camera.scene_latitude.max_lift" => p.camera.scene_latitude.max_lift = v,
        "camera.scene_latitude.split" => p.camera.scene_latitude.split = v,
        "camera.scene_latitude.b_highlight_knee" => p.camera.scene_latitude.b_highlight_knee = v,
        "camera.scene_latitude.b_highlight_room" => p.camera.scene_latitude.b_highlight_room = v,
        "camera.scene_latitude.b_shadow_knee" => p.camera.scene_latitude.b_shadow_knee = v,
        "camera.scene_latitude.b_shadow_room" => p.camera.scene_latitude.b_shadow_room = v,
        "film_render.halation.scatter_amount" => p.film_render.halation.scatter_amount = v,
        "film_render.grain.softness_um" => p.film_render.grain.softness_um = v,
        "film_render.grain.amount" => p.film_render.grain.amount = v,
        "film_render.overscan.fog" => p.film_render.overscan.fog = v,
        "film_render.overscan.leaks" => p.film_render.overscan.leaks = v,
        "film_render.overscan.f_number" => p.film_render.overscan.f_number = v,
        "film_render.date_imprint.exposure_ev" => p.film_render.date_imprint.exposure_ev = v,
        "film_render.date_imprint.size" => p.film_render.date_imprint.size = v,
        "film_render.date_imprint.inset_x" => p.film_render.date_imprint.inset_x = v,
        "film_render.date_imprint.inset_y" => p.film_render.date_imprint.inset_y = v,
        "print_render.glare.amount" => p.print_render.glare.amount = v,
        "io.scan_hdr_headroom" => p.io.scan_hdr_headroom = v,
        "io.scan_hdr_output_scale" => p.io.scan_hdr_output_scale = v,
        "camera.diffusion_filter.strength" => p.camera.diffusion_filter.strength = v,
        "camera.diffusion_filter.spatial_scale" => p.camera.diffusion_filter.spatial_scale = v,
        "camera.diffusion_filter.halo_warmth" => p.camera.diffusion_filter.halo_warmth = v,
        "camera.diffusion_filter.core_intensity" => p.camera.diffusion_filter.core_intensity = v,
        "camera.diffusion_filter.core_size" => p.camera.diffusion_filter.core_size = v,
        "camera.diffusion_filter.halo_intensity" => p.camera.diffusion_filter.halo_intensity = v,
        "camera.diffusion_filter.halo_size" => p.camera.diffusion_filter.halo_size = v,
        "camera.diffusion_filter.bloom_intensity" => p.camera.diffusion_filter.bloom_intensity = v,
        "camera.diffusion_filter.bloom_size" => p.camera.diffusion_filter.bloom_size = v,
        "camera.lens_aberrations.field_curvature_um" => p.camera.lens_aberrations.field_curvature_um = v,
        "camera.lens_aberrations.astigmatism_um" => p.camera.lens_aberrations.astigmatism_um = v,
        "camera.lens_aberrations.field_exponent" => p.camera.lens_aberrations.field_exponent = v,
        "camera.lens_aberrations.sharp_radius" => p.camera.lens_aberrations.sharp_radius = v,
        "camera.lens_aberrations.coma_um" => p.camera.lens_aberrations.coma_um = v,
        "camera.lens_aberrations.spherical_amount" => p.camera.lens_aberrations.spherical_amount = v,
        "camera.lens_aberrations.spherical_um" => p.camera.lens_aberrations.spherical_um = v,
        "camera.lens_aberrations.lateral_ca_r" => p.camera.lens_aberrations.lateral_ca_r = v,
        "camera.lens_aberrations.lateral_ca_b" => p.camera.lens_aberrations.lateral_ca_b = v,
        "camera.lens_aberrations.loca_um" => p.camera.lens_aberrations.loca_um = v,
        "camera.lens_aberrations.loca_highlight_gate" => p.camera.lens_aberrations.loca_highlight_gate = v,
        "film_render.leak.amount" => p.film_render.leak.amount = v,
        "film_render.leak.rate" => p.film_render.leak.rate = v,
        "film_render.leak.front" => p.film_render.leak.front = v,
        "film_render.leak.edge" => p.film_render.leak.edge = v,
        "film_render.overscan.falloff" => p.film_render.overscan.falloff = v,
        _ => {}
    }
}

fn set_bool_path(p: &mut Params, path: &str, v: bool) {
    match path {
        "camera.auto_exposure" => p.camera.auto_exposure = v,
        "film_render.halation.active" => p.film_render.halation.active = v,
        "film_render.halation.antihalation_removed" => p.film_render.halation.antihalation_removed = v,
        "film_render.grain.active" => p.film_render.grain.active = v,
        "film_render.grain.sublayers_active" => p.film_render.grain.sublayers_active = v,
        "film_render.dir_couplers.active" => p.film_render.dir_couplers.active = v,
        "io.input_cctf_decoding" => p.io.input_cctf_decoding = v,
        "io.geometry.flip_h" => p.io.geometry.flip_h = v,
        "io.geometry.flip_v" => p.io.geometry.flip_v = v,
        "print_render.glare.active" => p.print_render.glare.active = v,
        "print_render.edr_enabled" => p.print_render.edr_enabled = v,
        "scanner.white_correction" => p.scanner.white_correction = v,
        "scanner.black_correction" => p.scanner.black_correction = v,
        "io.output_cctf_encoding" => p.io.output_cctf_encoding = v,
        "io.scan_film" => p.io.scan_film = v,
        "io.scan_hdr_stretch" => p.io.scan_hdr_stretch = v,
        "io.digital_intermediate" => p.io.digital_intermediate = v,
        "io.digital_intermediate_blue_compensation" => p.io.digital_intermediate_blue_compensation = v,
        "settings.striped" => p.settings.striped = v,
        "print_render.contrast_mask.active" => p.print_render.contrast_mask.active = v,
        "camera.scene_latitude.active" => p.camera.scene_latitude.active = v,
        "camera.scene_latitude.b_active" => p.camera.scene_latitude.b_active = v,
        "film_render.overscan.active" => p.film_render.overscan.active = v,
        "film_render.overscan.pair" => p.film_render.overscan.pair = v,
        "film_render.date_imprint.active" => p.film_render.date_imprint.active = v,
        "camera.diffusion_filter.active" => p.camera.diffusion_filter.active = v,
        "camera.lens_aberrations.active" => p.camera.lens_aberrations.active = v,
        _ => {}
    }
}

fn set_str_path(p: &mut Params, path: &str, v: &str) {
    let s = v.to_owned();
    match path {
        "film.info.stock" => p.film_stock = s,
        "print.info.stock" => p.print_stock = s,
        "io.input_color_space" => p.io.input_color_space = s,
        "enlarger.illuminant" => p.enlarger.illuminant = s,
        "io.output_color_space" => p.io.output_color_space = s,
        "camera.auto_exposure_method" => p.camera.auto_exposure_method = s,
        "camera.filter" => p.camera.filter = s,
        "camera.scene_curve" => p.camera.scene_curve = s,
        "camera.scene_layers" => p.camera.scene_layers = s,
        "camera.scene_latitude.norm" => p.camera.scene_latitude.norm = s,
        "print_render.contrast_mask.scheme" => p.print_render.contrast_mask.scheme = s,
        "film_render.overscan.format" => p.film_render.overscan.format = s,
        "film_render.overscan.mode" => p.film_render.overscan.mode = s,
        "film_render.overscan.edge_text" => p.film_render.overscan.edge_text = s,
        "film_render.date_imprint.text" => p.film_render.date_imprint.text = s,
        "film_render.date_imprint.text_b" => p.film_render.date_imprint.text_b = s,
        "film_render.date_imprint.data_text" => p.film_render.date_imprint.data_text = s,
        "film_render.date_imprint.placement" => p.film_render.date_imprint.placement = s,
        "film_render.date_imprint.style" => p.film_render.date_imprint.style = s,
        "film_render.date_imprint.corner" => p.film_render.date_imprint.corner = s,
        "film_render.overscan.gate" => p.film_render.overscan.gate = s,
        "film_render.overscan.holes" => p.film_render.overscan.holes = s,
        "film_render.overscan.carrier" => p.film_render.overscan.carrier = s,
        "camera.diffusion_filter.filter_family" => p.camera.diffusion_filter.filter_family = s,
        "camera.lens_aberrations.loca_sign" => p.camera.lens_aberrations.loca_sign = s,
        "film_render.leak.kind" => p.film_render.leak.kind = s,
        "film_render.date_imprint.data_placement" => p.film_render.date_imprint.data_placement = s,
        "film_render.date_imprint.data_leader" => p.film_render.date_imprint.data_leader = s,
        "film_render.overscan.perforation" => p.film_render.overscan.perforation = s,
        _ => {}
    }
}

fn set_int_path(p: &mut Params, path: &str, v: i32) {
    match path {
        "io.geometry.quarter_turns" => p.io.geometry.quarter_turns = v,
        "io.preview_long_edge" => p.io.preview_long_edge = v,
        "settings.strip_rows" => p.settings.strip_rows = v,
        "settings.strip_budget_bytes" => p.settings.strip_budget_bytes = v,
        "film_render.overscan.camera_seed" => p.film_render.overscan.camera_seed = v,
        "film_render.overscan.frame_seed" => p.film_render.overscan.frame_seed = v,
        "film_render.overscan.frame_number" => p.film_render.overscan.frame_number = v,
        "settings.film_seed" => p.settings.film_seed = v,
        "film_render.leak.seed" => p.film_render.leak.seed = v,
        _ => {}
    }
}
