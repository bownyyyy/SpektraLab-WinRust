//! Complete 140-field engine wire schema (`engine/src/core/params.cpp::kFields[]`),
//! delta validation, `"product_defaults": true` open payload, and negative-cache invalidation logic.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::gpu_types::InvalidationKind;
use crate::SpkError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireFieldType {
    Float,
    Bool,
    Str,
    Int,
}

impl WireFieldType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Bool => "bool",
            Self::Str => "str",
            Self::Int => "int",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireStage {
    Shoot,
    Print,
}

impl WireStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shoot => "shoot",
            Self::Print => "print",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DefaultVal {
    Float(f64),
    Bool(bool),
    Str(&'static str),
    Int(i64),
}

impl DefaultVal {
    pub fn to_json(self) -> Value {
        match self {
            Self::Float(v) => Value::from(v),
            Self::Bool(v) => Value::from(v),
            Self::Str(v) => Value::from(v),
            Self::Int(v) => Value::from(v),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WireFieldSpec {
    pub name: &'static str,
    pub path: &'static str,
    pub field_type: WireFieldType,
    pub stage: WireStage,
    pub range: Option<(f64, f64)>,
    pub live_mutable: bool,
    pub default: DefaultVal,
}

const F: WireFieldType = WireFieldType::Float;
const B: WireFieldType = WireFieldType::Bool;
const S: WireFieldType = WireFieldType::Str;
const I: WireFieldType = WireFieldType::Int;
const SHOOT: WireStage = WireStage::Shoot;
const PRINT: WireStage = WireStage::Print;

/// Verbatim 140-entry `kFields[]` wire schema in exact `params.cpp` order.
pub const WIRE_SCHEMA_FIELDS: [WireFieldSpec; 140] = [
    WireFieldSpec { name: "film_stock", path: "film.info.stock", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("kodak_portra_400") },
    WireFieldSpec { name: "print_stock", path: "print.info.stock", field_type: S, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Str("kodak_portra_endura") },
    WireFieldSpec { name: "exposure_compensation_ev", path: "camera.exposure_compensation_ev", field_type: F, stage: SHOOT, range: Some((-8.0, 8.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "auto_exposure", path: "camera.auto_exposure", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "auto_exposure_method", path: "camera.auto_exposure_method", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("center_weighted") },
    WireFieldSpec { name: "film_format_mm", path: "camera.film_format_mm", field_type: F, stage: SHOOT, range: Some((3.0, 300.0)), live_mutable: false, default: DefaultVal::Float(35.0) },
    WireFieldSpec { name: "lens_blur_um", path: "camera.lens_blur_um", field_type: F, stage: SHOOT, range: Some((0.0, 200.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "halation_active", path: "film_render.halation.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "halation_amount", path: "film_render.halation.halation_amount", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "halation_boost_ev", path: "film_render.halation.boost_ev", field_type: F, stage: SHOOT, range: Some((0.0, 8.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "grain_active", path: "film_render.grain.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "grain_sublayers_active", path: "film_render.grain.sublayers_active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "dir_couplers_active", path: "film_render.dir_couplers.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "dir_couplers_amount", path: "film_render.dir_couplers.amount", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "density_curve_gamma", path: "film_render.density_curve_gamma", field_type: F, stage: SHOOT, range: Some((0.2, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "input_color_space", path: "io.input_color_space", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("ProPhoto RGB") },
    WireFieldSpec { name: "input_cctf_decoding", path: "io.input_cctf_decoding", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "geometry_crop_x", path: "io.geometry.crop_x", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "geometry_crop_y", path: "io.geometry.crop_y", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "geometry_crop_w", path: "io.geometry.crop_w", field_type: F, stage: SHOOT, range: Some((1e-4, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "geometry_crop_h", path: "io.geometry.crop_h", field_type: F, stage: SHOOT, range: Some((1e-4, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "geometry_rotation_deg", path: "io.geometry.rotation_deg", field_type: F, stage: SHOOT, range: Some((-45.0, 45.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "geometry_quarter_turns", path: "io.geometry.quarter_turns", field_type: I, stage: SHOOT, range: Some((0.0, 3.0)), live_mutable: false, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "geometry_flip_h", path: "io.geometry.flip_h", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "geometry_flip_v", path: "io.geometry.flip_v", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "print_exposure", path: "enlarger.print_exposure", field_type: F, stage: PRINT, range: Some((0.05, 20.0)), live_mutable: true, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "m_filter_shift", path: "enlarger.m_filter_shift", field_type: F, stage: PRINT, range: Some((-1.0, 1.0)), live_mutable: true, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "y_filter_shift", path: "enlarger.y_filter_shift", field_type: F, stage: PRINT, range: Some((-1.0, 1.0)), live_mutable: true, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "c_filter_neutral", path: "enlarger.c_filter_neutral", field_type: F, stage: PRINT, range: Some((0.0, 200.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "m_filter_neutral", path: "enlarger.m_filter_neutral", field_type: F, stage: PRINT, range: Some((0.0, 200.0)), live_mutable: false, default: DefaultVal::Float(65.0) },
    WireFieldSpec { name: "y_filter_neutral", path: "enlarger.y_filter_neutral", field_type: F, stage: PRINT, range: Some((0.0, 200.0)), live_mutable: false, default: DefaultVal::Float(55.0) },
    WireFieldSpec { name: "preflash_exposure", path: "enlarger.preflash_exposure", field_type: F, stage: PRINT, range: Some((0.0, 1.0)), live_mutable: true, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "enlarger_illuminant", path: "enlarger.illuminant", field_type: S, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Str("TH-KG3") },
    WireFieldSpec { name: "glare_active", path: "print_render.glare.active", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "scanner_white_correction", path: "scanner.white_correction", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "scanner_black_correction", path: "scanner.black_correction", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "scanner_lens_blur", path: "scanner.lens_blur", field_type: F, stage: PRINT, range: Some((0.0, 20.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "output_color_space", path: "io.output_color_space", field_type: S, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Str("ProPhoto RGB") },
    WireFieldSpec { name: "output_cctf_encoding", path: "io.output_cctf_encoding", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(true) },
    WireFieldSpec { name: "scan_film", path: "io.scan_film", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "extended_dynamic_range", path: "print_render.edr_enabled", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "striped", path: "settings.striped", field_type: B, stage: PRINT, range: None, live_mutable: true, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "strip_rows", path: "settings.strip_rows", field_type: I, stage: PRINT, range: Some((0.0, 16384.0)), live_mutable: true, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "strip_budget_bytes", path: "settings.strip_budget_bytes", field_type: I, stage: PRINT, range: Some((0.0, 8e9)), live_mutable: true, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "contrast_mask_active", path: "print_render.contrast_mask.active", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "contrast_mask_highlights", path: "print_render.contrast_mask.highlights", field_type: F, stage: PRINT, range: Some((0.0, 3.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "contrast_mask_shadows", path: "print_render.contrast_mask.shadows", field_type: F, stage: PRINT, range: Some((0.0, 3.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "contrast_mask_core", path: "print_render.contrast_mask.core", field_type: F, stage: PRINT, range: Some((0.0, 3.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "contrast_mask_scale", path: "print_render.contrast_mask.scale", field_type: F, stage: PRINT, range: Some((0.002, 0.12)), live_mutable: false, default: DefaultVal::Float(0.03) },
    WireFieldSpec { name: "contrast_mask_scheme", path: "print_render.contrast_mask.scheme", field_type: S, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Str("gaussian") },
    WireFieldSpec { name: "scene_latitude_active", path: "camera.scene_latitude.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "scene_latitude_norm", path: "camera.scene_latitude.norm", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("power") },
    WireFieldSpec { name: "scene_latitude_highlight_knee", path: "camera.scene_latitude.highlight_knee", field_type: F, stage: SHOOT, range: Some((-24.0, 24.0)), live_mutable: false, default: DefaultVal::Float(2.0) },
    WireFieldSpec { name: "scene_latitude_highlight_room", path: "camera.scene_latitude.highlight_room", field_type: F, stage: SHOOT, range: Some((0.0, 24.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scene_latitude_shadow_knee", path: "camera.scene_latitude.shadow_knee", field_type: F, stage: SHOOT, range: Some((-24.0, 24.0)), live_mutable: false, default: DefaultVal::Float(-2.0) },
    WireFieldSpec { name: "scene_latitude_shadow_room", path: "camera.scene_latitude.shadow_room", field_type: F, stage: SHOOT, range: Some((0.0, 24.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scene_latitude_rolloff", path: "camera.scene_latitude.rolloff", field_type: F, stage: SHOOT, range: Some((1.0, 4.0)), live_mutable: false, default: DefaultVal::Float(2.0) },
    WireFieldSpec { name: "scene_latitude_max_lift", path: "camera.scene_latitude.max_lift", field_type: F, stage: SHOOT, range: Some((0.25, 12.0)), live_mutable: false, default: DefaultVal::Float(4.0) },
    WireFieldSpec { name: "halation_scatter_amount", path: "film_render.halation.scatter_amount", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "grain_softness_um", path: "film_render.grain.softness_um", field_type: F, stage: SHOOT, range: Some((0.0, 16.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "grain_amount", path: "film_render.grain.amount", field_type: F, stage: SHOOT, range: Some((0.0, 2.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "glare_amount", path: "print_render.glare.amount", field_type: F, stage: PRINT, range: Some((0.0, 30.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "digital_intermediate", path: "io.digital_intermediate", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "digital_intermediate_blue_compensation", path: "io.digital_intermediate_blue_compensation", field_type: B, stage: PRINT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "overscan_active", path: "film_render.overscan.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "overscan_format", path: "film_render.overscan.format", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("135") },
    WireFieldSpec { name: "overscan_mode", path: "film_render.overscan.mode", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("strip") },
    WireFieldSpec { name: "overscan_camera_seed", path: "film_render.overscan.camera_seed", field_type: I, stage: SHOOT, range: Some((0.0, 2147483647.0)), live_mutable: false, default: DefaultVal::Int(1) },
    WireFieldSpec { name: "overscan_frame_seed", path: "film_render.overscan.frame_seed", field_type: I, stage: SHOOT, range: Some((0.0, 2147483647.0)), live_mutable: false, default: DefaultVal::Int(1) },
    WireFieldSpec { name: "overscan_fog", path: "film_render.overscan.fog", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "overscan_leaks", path: "film_render.overscan.leaks", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "overscan_edge_text", path: "film_render.overscan.edge_text", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "overscan_f_number", path: "film_render.overscan.f_number", field_type: F, stage: SHOOT, range: Some((0.0, 64.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "overscan_gate", path: "film_render.overscan.gate", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("auto") },
    WireFieldSpec { name: "overscan_holes", path: "film_render.overscan.holes", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("white") },
    WireFieldSpec { name: "date_imprint_active", path: "film_render.date_imprint.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "date_imprint_text", path: "film_render.date_imprint.text", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "date_imprint_placement", path: "film_render.date_imprint.placement", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("frame") },
    WireFieldSpec { name: "date_imprint_ev", path: "film_render.date_imprint.exposure_ev", field_type: F, stage: SHOOT, range: Some((-2.0, 8.0)), live_mutable: false, default: DefaultVal::Float(5.5) },
    WireFieldSpec { name: "date_imprint_style", path: "film_render.date_imprint.style", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("lcd") },
    WireFieldSpec { name: "date_imprint_size", path: "film_render.date_imprint.size", field_type: F, stage: SHOOT, range: Some((0.4, 3.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "date_imprint_corner", path: "film_render.date_imprint.corner", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("br") },
    WireFieldSpec { name: "date_imprint_inset_x", path: "film_render.date_imprint.inset_x", field_type: F, stage: SHOOT, range: Some((0.0, 30.0)), live_mutable: false, default: DefaultVal::Float(3.0) },
    WireFieldSpec { name: "date_imprint_inset_y", path: "film_render.date_imprint.inset_y", field_type: F, stage: SHOOT, range: Some((0.0, 30.0)), live_mutable: false, default: DefaultVal::Float(2.4) },
    WireFieldSpec { name: "antihalation_removed", path: "film_render.halation.antihalation_removed", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "overscan_frame_number", path: "film_render.overscan.frame_number", field_type: I, stage: SHOOT, range: Some((0.0, 99.0)), live_mutable: false, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "overscan_carrier", path: "film_render.overscan.carrier", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("none") },
    WireFieldSpec { name: "overscan_pair", path: "film_render.overscan.pair", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "date_imprint_text_b", path: "film_render.date_imprint.text_b", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "date_imprint_data_text", path: "film_render.date_imprint.data_text", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "scene_latitude_split", path: "camera.scene_latitude.split", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scene_latitude_b_active", path: "camera.scene_latitude.b_active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "scene_latitude_b_highlight_knee", path: "camera.scene_latitude.b_highlight_knee", field_type: F, stage: SHOOT, range: Some((-24.0, 24.0)), live_mutable: false, default: DefaultVal::Float(2.0) },
    WireFieldSpec { name: "scene_latitude_b_highlight_room", path: "camera.scene_latitude.b_highlight_room", field_type: F, stage: SHOOT, range: Some((0.0, 24.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scene_latitude_b_shadow_knee", path: "camera.scene_latitude.b_shadow_knee", field_type: F, stage: SHOOT, range: Some((-24.0, 24.0)), live_mutable: false, default: DefaultVal::Float(-2.0) },
    WireFieldSpec { name: "scene_latitude_b_shadow_room", path: "camera.scene_latitude.b_shadow_room", field_type: F, stage: SHOOT, range: Some((0.0, 24.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "filter_shift_scale", path: "enlarger.filter_shift_scale", field_type: F, stage: PRINT, range: Some((1.0, 60.0)), live_mutable: true, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "camera_filter", path: "camera.filter", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "halation_headroom_ev", path: "film_render.halation.headroom_ev", field_type: F, stage: SHOOT, range: Some((0.0, 8.0)), live_mutable: false, default: DefaultVal::Float(4.0) },
    WireFieldSpec { name: "scene_curve", path: "camera.scene_curve", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "scan_hdr_headroom", path: "io.scan_hdr_headroom", field_type: F, stage: SHOOT, range: Some((0.0, 16.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scan_hdr_stretch", path: "io.scan_hdr_stretch", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "scan_hdr_output_scale", path: "io.scan_hdr_output_scale", field_type: F, stage: PRINT, range: Some((0.0625, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "grain_seed", path: "settings.film_seed", field_type: I, stage: SHOOT, range: Some((0.0, 2147483647.0)), live_mutable: false, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "diffusion_filter_active", path: "camera.diffusion_filter.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "diffusion_filter_family", path: "camera.diffusion_filter.filter_family", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("black_pro_mist") },
    WireFieldSpec { name: "diffusion_filter_strength", path: "camera.diffusion_filter.strength", field_type: F, stage: SHOOT, range: Some((0.0, 2.0)), live_mutable: false, default: DefaultVal::Float(0.5) },
    WireFieldSpec { name: "diffusion_filter_spatial_scale", path: "camera.diffusion_filter.spatial_scale", field_type: F, stage: SHOOT, range: Some((0.25, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_halo_warmth", path: "camera.diffusion_filter.halo_warmth", field_type: F, stage: SHOOT, range: Some((-1.5, 1.5)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "diffusion_filter_core_intensity", path: "camera.diffusion_filter.core_intensity", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_core_size", path: "camera.diffusion_filter.core_size", field_type: F, stage: SHOOT, range: Some((0.25, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_halo_intensity", path: "camera.diffusion_filter.halo_intensity", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_halo_size", path: "camera.diffusion_filter.halo_size", field_type: F, stage: SHOOT, range: Some((0.25, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_bloom_intensity", path: "camera.diffusion_filter.bloom_intensity", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "diffusion_filter_bloom_size", path: "camera.diffusion_filter.bloom_size", field_type: F, stage: SHOOT, range: Some((0.25, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "lens_aberrations_active", path: "camera.lens_aberrations.active", field_type: B, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Bool(false) },
    WireFieldSpec { name: "lens_field_curvature_um", path: "camera.lens_aberrations.field_curvature_um", field_type: F, stage: SHOOT, range: Some((0.0, 120.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_astigmatism_um", path: "camera.lens_aberrations.astigmatism_um", field_type: F, stage: SHOOT, range: Some((-120.0, 120.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_field_exponent", path: "camera.lens_aberrations.field_exponent", field_type: F, stage: SHOOT, range: Some((1.0, 4.0)), live_mutable: false, default: DefaultVal::Float(2.0) },
    WireFieldSpec { name: "lens_sharp_radius", path: "camera.lens_aberrations.sharp_radius", field_type: F, stage: SHOOT, range: Some((0.0, 0.8)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_coma_um", path: "camera.lens_aberrations.coma_um", field_type: F, stage: SHOOT, range: Some((-150.0, 150.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_spherical_amount", path: "camera.lens_aberrations.spherical_amount", field_type: F, stage: SHOOT, range: Some((0.0, 0.6)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_spherical_um", path: "camera.lens_aberrations.spherical_um", field_type: F, stage: SHOOT, range: Some((10.0, 400.0)), live_mutable: false, default: DefaultVal::Float(60.0) },
    WireFieldSpec { name: "lens_lateral_ca_r", path: "camera.lens_aberrations.lateral_ca_r", field_type: F, stage: SHOOT, range: Some((-3.0, 3.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_lateral_ca_b", path: "camera.lens_aberrations.lateral_ca_b", field_type: F, stage: SHOOT, range: Some((-3.0, 3.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_loca_um", path: "camera.lens_aberrations.loca_um", field_type: F, stage: SHOOT, range: Some((0.0, 30.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "lens_loca_sign", path: "camera.lens_aberrations.loca_sign", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("purple") },
    WireFieldSpec { name: "lens_loca_highlight_gate", path: "camera.lens_aberrations.loca_highlight_gate", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "leak_kind", path: "film_render.leak.kind", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("off") },
    WireFieldSpec { name: "leak_amount", path: "film_render.leak.amount", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "leak_rate", path: "film_render.leak.rate", field_type: F, stage: SHOOT, range: Some((0.0, 1.0)), live_mutable: false, default: DefaultVal::Float(1.0) },
    WireFieldSpec { name: "leak_front", path: "film_render.leak.front", field_type: F, stage: SHOOT, range: Some((-1.0, 1.0)), live_mutable: false, default: DefaultVal::Float(-1.0) },
    WireFieldSpec { name: "date_imprint_data_placement", path: "film_render.date_imprint.data_placement", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("gap") },
    WireFieldSpec { name: "date_imprint_data_leader", path: "film_render.date_imprint.data_leader", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "overscan_perforation", path: "film_render.overscan.perforation", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("none") },
    WireFieldSpec { name: "overscan_falloff", path: "film_render.overscan.falloff", field_type: F, stage: SHOOT, range: Some((0.0, 1.5)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "scene_layers", path: "camera.scene_layers", field_type: S, stage: SHOOT, range: None, live_mutable: false, default: DefaultVal::Str("") },
    WireFieldSpec { name: "leak_seed", path: "film_render.leak.seed", field_type: I, stage: SHOOT, range: Some((0.0, 2147483647.0)), live_mutable: false, default: DefaultVal::Int(0) },
    WireFieldSpec { name: "leak_edge", path: "film_render.leak.edge", field_type: F, stage: SHOOT, range: Some((0.0, 4.0)), live_mutable: false, default: DefaultVal::Float(0.0) },
    WireFieldSpec { name: "preview_long_edge", path: "io.preview_long_edge", field_type: I, stage: PRINT, range: Some((800.0, 8192.0)), live_mutable: false, default: DefaultVal::Int(1600) },
];

pub fn find_wire_field(name: &str) -> Option<&'static WireFieldSpec> {
    WIRE_SCHEMA_FIELDS.iter().find(|f| f.name == name)
}

/// Emits the JSON schema object matching `spk_params_schema` (`transport_schema()` in `params.cpp`).
pub fn transport_schema_json() -> Value {
    let fields: Vec<Value> = WIRE_SCHEMA_FIELDS
        .iter()
        .map(|f| {
            let mut m = Map::new();
            m.insert("name".into(), Value::from(f.name));
            m.insert("path".into(), Value::from(f.path));
            m.insert("type".into(), Value::from(f.field_type.as_str()));
            m.insert("layer".into(), Value::from(f.stage.as_str()));
            m.insert("default".into(), f.default.to_json());
            m.insert("live".into(), Value::from(f.live_mutable));
            if let Some((lo, hi)) = f.range {
                m.insert("range".into(), Value::Array(vec![Value::from(lo), Value::from(hi)]));
            }
            Value::Object(m)
        })
        .collect();
    serde_json::json!({
        "schema_version": 1,
        "fields": fields,
    })
}

/// Builds a default full-wire JSON object, optionally setting `"product_defaults": true`
/// (which disables `enlarger.print_exposure_compensation` on open, per `ENGINE-WIRING.md` §4.3).
pub fn default_wire_payload(product_defaults: bool) -> Map<String, Value> {
    let mut out = Map::with_capacity(WIRE_SCHEMA_FIELDS.len() + 1);
    if product_defaults {
        out.insert("product_defaults".into(), Value::Bool(true));
    }
    for f in &WIRE_SCHEMA_FIELDS {
        out.insert(f.name.into(), f.default.to_json());
    }
    if product_defaults {
        out.insert("filter_shift_scale".into(), Value::from(60.0));
        out.insert("preview_long_edge".into(), Value::from(1920));
    }
    out
}

/// Validates an open payload or `params_delta` JSON map against `WIRE_SCHEMA_FIELDS` (`params.cpp::validate_delta`).
pub fn validate_wire_delta(delta: &Map<String, Value>, allow_product_defaults: bool) -> Result<(), SpkError> {
    for (k, v) in delta {
        if allow_product_defaults && k == "product_defaults" {
            if !v.is_boolean() {
                return Err(SpkError::InvalidParam("'product_defaults' expects bool".into()));
            }
            continue;
        }
        let f = find_wire_field(k)
            .ok_or_else(|| SpkError::InvalidParam(format!("unknown parameter '{k}'")))?;
        let type_ok = match f.field_type {
            WireFieldType::Float => v.is_number(),
            WireFieldType::Int => v.as_f64().is_some_and(|n| n.fract() == 0.0) || v.is_i64() || v.is_u64(),
            WireFieldType::Bool => v.is_boolean(),
            WireFieldType::Str => v.is_string(),
        };
        if !type_ok {
            return Err(SpkError::InvalidParam(format!(
                "'{k}' expects {}",
                f.field_type.as_str()
            )));
        }

        if let Some(s) = v.as_str() {
            validate_enum_string(k, s)?;
        }

        if let Some((lo, hi)) = f.range {
            let num = v
                .as_f64()
                .ok_or_else(|| SpkError::InvalidParam(format!("'{k}' is not finite number")))?;
            if !(num >= lo && num <= hi) {
                return Err(SpkError::InvalidParam(format!(
                    "'{k}'={num} is outside [{lo}, {hi}]"
                )));
            }
        }
    }
    Ok(())
}

fn validate_enum_string(field: &str, val: &str) -> Result<(), SpkError> {
    let allowed: Option<&[&str]> = match field {
        "auto_exposure_method" => Some(&[
            "balanced",
            "center",
            "protect_highlights",
            "protect_shadows",
            "center_weighted",
            "average",
            "median",
        ]),
        "camera_filter" => Some(&["", "w8", "w11", "w12", "w15", "w21", "w25", "w47", "w58"]),
        "contrast_mask_scheme" => Some(&["gaussian"]),
        "scene_latitude_norm" => Some(&["power", "y", "max"]),
        "diffusion_filter_family" => {
            Some(&["black_pro_mist", "pro_mist", "glimmerglass", "cinebloom"])
        }
        "lens_loca_sign" => Some(&["purple", "green"]),
        "leak_kind" => Some(&["off", "auto", "band", "wash", "spot"]),
        "date_imprint_data_placement" => Some(&["gap", "perfs"]),
        "overscan_perforation" => Some(&["none", "ks65"]),
        "scene_curve" => {
            parse_scene_curve_csv(val)?;
            return Ok(());
        }
        _ => None,
    };

    if let Some(list) = allowed {
        if !list.contains(&val) {
            return Err(SpkError::InvalidParam(format!(
                "'{field}' = '{val}' is not one of {list:?}"
            )));
        }
    }
    Ok(())
}

/// Validates and parses `scene_curve` CSV (`5n` floats in `0..=1`, `n >= 2`, or empty `""` for off).
pub fn parse_scene_curve_csv(text: &str) -> Result<Vec<f32>, SpkError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in text.split(',') {
        let v: f64 = part
            .parse()
            .map_err(|_| SpkError::InvalidParam("'scene_curve' must be comma-separated numbers in 0..1".into()))?;
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(SpkError::InvalidParam(
                "'scene_curve' must be comma-separated numbers in 0..1".into(),
            ));
        }
        out.push(v as f32);
    }
    if out.len() % 5 != 0 || out.len() / 5 < 2 {
        return Err(SpkError::InvalidParam(
            "'scene_curve' must hold five rows of at least two samples (rgb, luma, r, g, b)".into(),
        ));
    }
    Ok(out)
}

/// Computes the minimal JSON delta from `previous` applied wire state to `next` wire state (`ENGINE-WIRING.md` §4.1).
pub fn compute_wire_delta(previous: &Map<String, Value>, next: &Map<String, Value>) -> Map<String, Value> {
    let mut delta = Map::new();
    for (k, next_val) in next {
        if k == "product_defaults" {
            continue;
        }
        if previous.get(k) != Some(next_val) {
            delta.insert(k.clone(), next_val.clone());
        }
    }
    delta
}

/// Determines the exact negative/setup cache invalidation caused by `delta` (`params.cpp::delta_touches_shoot` & `is_live`).
pub fn classify_wire_delta(delta: &Map<String, Value>) -> InvalidationKind {
    let mut any_shoot = false;
    let mut any_non_live = false;
    let mut touches_preview_edge = false;

    for k in delta.keys() {
        if let Some(f) = find_wire_field(k) {
            if f.stage == WireStage::Shoot {
                any_shoot = true;
            }
            if !f.live_mutable {
                any_non_live = true;
            }
            if f.name == "preview_long_edge" {
                touches_preview_edge = true;
            }
        }
    }

    if any_shoot {
        InvalidationKind::ShootFullRebuild
    } else if touches_preview_edge && delta.len() == 1 {
        InvalidationKind::DropLiveTierOnly
    } else if any_non_live {
        InvalidationKind::ReprintOnly
    } else {
        InvalidationKind::LiveMutableReprint
    }
}
