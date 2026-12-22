//! Complete domain models for `SpektraLab-WinRust` 2.5.0:
//! - `FrameEdit` (Decode, Film/Print darkroom settings, Layer 2 `Layer2Params` & `Curve5x256`,
//!   local `MaskLayer`s, pre-film `RepairItem`s + `ConvexQuad`, `WatermarkPlacement`s,
//!   `HalfFramePair`, `DoubleExposure`, `CropState`)
//! - `ExportRecipe` (5 built-in fixed UUIDs, 6 `ExportSize` modes, `ExportNaming` chips)
//! - `PrintLayout`, `PrintSheetPlan` (1:1 edge-rounding math), and `PrintRecipe` (3 built-in UUIDs)
//! - `ClipboardGroup` (`SettingsClipboard.swift` offered/default selection & mask note)
//! - Library/Catalog/Session/Capture One models (`SourceSummary`, `CollectionNode`, `ImageRecord`,
//!   `FacetFilter`, `HistoryEntry` 256-step cap, `LightTableState`)
//! - All 16 `AgentTool` schemas & strict argument validator (`AgentTools.swift`, exit codes `2` vs `1`)

use std::collections::BTreeSet;
use std::sync::Arc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

// ============================================================================
// 1. Decode, Darkroom (Layer 1) & Geometry Models
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WhiteBalancePreset {
    #[default]
    #[serde(rename = "As Shot")]
    AsShot,
    Daylight,
    Cloudy,
    Shade,
    Tungsten,
    Fluorescent,
    Flash,
    Custom,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LensProfileChoice {
    pub id: String,
    pub name: String,
    pub make: Option<String>,
}

/// RAW baseline exposure reference (`FrameEdit.swift:184, 217`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RawExposureTreatment {
    Legacy,
    SourceReference,
    #[default]
    SourceReferencePlusOne,
}

impl RawExposureTreatment {
    pub const fn ev_offset(self) -> f32 {
        match self {
            Self::SourceReferencePlusOne => 1.0,
            Self::Legacy | Self::SourceReference => 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodeSettings {
    pub white_balance: WhiteBalancePreset,
    pub temperature_as_shot: bool,
    /// Colour temperature in Kelvin (`2000..=25000`, default `5500`).
    pub temperature_k: f32,
    pub tint_as_shot: bool,
    /// Green–magenta tint (`-150..=+150`, default `0`).
    pub tint: f32,
    pub raw_exposure_treatment: RawExposureTreatment,
    pub lens_correction: bool,
    pub lens_profile: Option<LensProfileChoice>,
    pub hide_distorted_areas: bool,
    pub chromatic_aberration_enabled: bool,
    /// Distortion correction percentage (`0..=100`, default `100`, `FrameEdit.swift:205,207`).
    pub distortion_amount: f32,
    /// Lateral CA correction percentage (`0..=100`, default `100`).
    pub ca_amount: f32,
    /// Lens light falloff / vignette compensation (`0..=100`, default `0`, `FrameEdit.swift:206,207`).
    pub vignette_amount: f32,
    /// Pre-film decode tone curve (`RGB, Luma, R, G, B`).
    pub decode_curve: Curve5x256,
}

impl Default for DecodeSettings {
    fn default() -> Self {
        Self {
            white_balance: WhiteBalancePreset::AsShot,
            temperature_as_shot: true,
            temperature_k: 5500.0,
            tint_as_shot: true,
            tint: 0.0,
            raw_exposure_treatment: RawExposureTreatment::SourceReferencePlusOne,
            lens_correction: false,
            lens_profile: None,
            hide_distorted_areas: true,
            chromatic_aberration_enabled: true,
            distortion_amount: 100.0,
            ca_amount: 100.0,
            vignette_amount: 0.0,
            decode_curve: Curve5x256::default(),
        }
    }
}

impl DecodeSettings {
    pub fn clamped_lens_amounts(&self) -> (f32, f32) {
        (
            self.distortion_amount.clamp(0.0, 100.0),
            self.vignette_amount.clamp(0.0, 100.0),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoExposureMethod {
    Balanced,
    Center,
    ProtectHighlights,
    ProtectShadows,
    #[default]
    CenterWeighted,
    Average,
    Median,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnlargerSettings {
    /// Optical print exposure multiplier (`0.05..=20.0`, default `1.0`).
    pub print_exposure: f32,
    /// Yellow dichroic filter shift (`-1.0..=1.0` scaled by `filter_shift_scale`).
    pub y_filter_shift: f32,
    /// Magenta dichroic filter shift (`-1.0..=1.0` scaled by `filter_shift_scale`).
    pub m_filter_shift: f32,
    pub c_filter_neutral: f32,
    pub m_filter_neutral: f32,
    pub y_filter_neutral: f32,
    pub filter_shift_scale: f32,
    /// Paper pre-flash exposure (`0.0..=1.0`).
    pub preflash_exposure: f32,
    pub illuminant: String,
    pub glare_active: bool,
    pub glare_amount: f32,
    pub contrast_mask_active: bool,
    pub contrast_mask_highlights: f32,
    pub contrast_mask_shadows: f32,
    pub contrast_mask_core: f32,
    pub contrast_mask_scale: f32,
}

impl Default for EnlargerSettings {
    fn default() -> Self {
        Self {
            print_exposure: 1.0,
            y_filter_shift: 0.0,
            m_filter_shift: 0.0,
            c_filter_neutral: 0.0,
            m_filter_neutral: 65.0,
            y_filter_neutral: 55.0,
            filter_shift_scale: 60.0,
            preflash_exposure: 0.0,
            illuminant: "TH-KG3".to_owned(),
            glare_active: true,
            glare_amount: 1.0,
            contrast_mask_active: false,
            contrast_mask_highlights: 0.0,
            contrast_mask_shadows: 0.0,
            contrast_mask_core: 1.0,
            contrast_mask_scale: 0.03,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmEffectsSettings {
    pub film_frame: String,
    pub film_format_mm: f32,
    pub grain_active: bool,
    pub grain_sublayers_active: bool,
    pub grain_amount: f32,
    pub grain_softness_um: f32,
    pub grain_seed: u32,
    pub halation_active: bool,
    pub halation_amount: f32,
    pub halation_scatter_amount: f32,
    pub halation_boost_ev: f32,
    pub halation_headroom_ev: f32,
    pub antihalation_removed: bool,
    pub dir_couplers_active: bool,
    pub dir_couplers_amount: f32,
    pub density_curve_gamma: f32,
    pub camera_filter: String,
}

impl Default for FilmEffectsSettings {
    fn default() -> Self {
        Self {
            film_frame: "135".to_owned(),
            film_format_mm: 35.0,
            grain_active: true,
            grain_sublayers_active: true,
            grain_amount: 1.0,
            grain_softness_um: 0.0,
            grain_seed: 0,
            halation_active: true,
            halation_amount: 1.0,
            halation_scatter_amount: 1.0,
            halation_boost_ev: 0.0,
            halation_headroom_ev: 4.0,
            antihalation_removed: false,
            dir_couplers_active: true,
            dir_couplers_amount: 1.0,
            density_curve_gamma: 1.0,
            camera_filter: String::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmEdgeSettings {
    pub active: bool,
    pub format: String,
    pub mode: String,
    pub camera_seed: u32,
    pub frame_seed: u32,
    pub fog: f32,
    pub leaks: f32,
    pub edge_text: String,
    pub f_number: f32,
    pub gate: String,
    pub holes: String,
    pub frame_number: u32,
    pub carrier: String,
    pub pair: bool,
    pub perforation: String,
    pub falloff: f32,
}

impl Default for FilmEdgeSettings {
    fn default() -> Self {
        Self {
            active: false,
            format: "135".to_owned(),
            mode: "strip".to_owned(),
            camera_seed: 1,
            frame_seed: 1,
            fog: 1.0,
            leaks: 0.0,
            edge_text: String::new(),
            f_number: 0.0,
            gate: "auto".to_owned(),
            holes: "white".to_owned(),
            frame_number: 0,
            carrier: "none".to_owned(),
            pair: false,
            perforation: "none".to_owned(),
            falloff: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DateBackSettings {
    pub active: bool,
    pub text: String,
    pub text_b: String,
    pub data_text: String,
    pub data_placement: String,
    pub data_leader: String,
    pub placement: String,
    pub exposure_ev: f32,
    pub style: String,
    pub size: f32,
    pub corner: String,
    pub inset_x: f32,
    pub inset_y: f32,
}

impl Default for DateBackSettings {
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeakSettings {
    pub kind: String,
    pub amount: f32,
    pub rate: f32,
    pub front: f32,
    pub edge: f32,
    pub seed: u32,
}

impl Default for LeakSettings {
    fn default() -> Self {
        Self {
            kind: "off".to_owned(),
            amount: 1.0,
            rate: 1.0,
            front: -1.0,
            edge: 0.0,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NegativeLensSettings {
    pub diffusion_active: bool,
    pub diffusion_family: String,
    pub diffusion_strength: f32,
    pub diffusion_spatial_scale: f32,
    pub diffusion_halo_warmth: f32,
    pub diffusion_core_intensity: f32,
    pub diffusion_core_size: f32,
    pub diffusion_halo_intensity: f32,
    pub diffusion_halo_size: f32,
    pub diffusion_bloom_intensity: f32,
    pub diffusion_bloom_size: f32,
    pub aberrations_active: bool,
    pub lens_blur_um: f32,
    pub field_curvature_um: f32,
    pub astigmatism_um: f32,
    pub field_exponent: f32,
    pub sharp_radius: f32,
    pub coma_um: f32,
    pub spherical_amount: f32,
    pub spherical_um: f32,
    pub lateral_ca_r: f32,
    pub lateral_ca_b: f32,
    pub loca_um: f32,
    pub loca_sign: String,
    pub loca_highlight_gate: f32,
}

impl Default for NegativeLensSettings {
    fn default() -> Self {
        Self {
            diffusion_active: false,
            diffusion_family: "black_pro_mist".to_owned(),
            diffusion_strength: 0.5,
            diffusion_spatial_scale: 1.0,
            diffusion_halo_warmth: 0.0,
            diffusion_core_intensity: 1.0,
            diffusion_core_size: 1.0,
            diffusion_halo_intensity: 1.0,
            diffusion_halo_size: 1.0,
            diffusion_bloom_intensity: 1.0,
            diffusion_bloom_size: 1.0,
            aberrations_active: false,
            lens_blur_um: 0.0,
            field_curvature_um: 0.0,
            astigmatism_um: 0.0,
            field_exponent: 2.0,
            sharp_radius: 0.0,
            coma_um: 0.0,
            spherical_amount: 0.0,
            spherical_um: 60.0,
            lateral_ca_r: 0.0,
            lateral_ca_b: 0.0,
            loca_um: 0.0,
            loca_sign: "purple".to_owned(),
            loca_highlight_gate: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HdrSettings {
    pub extended_dynamic_range: bool,
    pub enable_hdr: bool,
    /// Peak stops (`0.5..=4.0`, default `2.0`).
    pub peak_stops: f32,
}

impl Default for HdrSettings {
    fn default() -> Self {
        Self {
            extended_dynamic_range: false,
            enable_hdr: false,
            peak_stops: 2.0,
        }
    }
}

// ============================================================================
// 2. Layer 2 (`Edit` / `Adjustments`) Exact Ranges & Curve5x256
// ============================================================================

/// Parametric 4-zone curve (`Shadows`, `Darks`, `Lights`, `Highlights` in `-100..=+100`,
/// 3 split points in `0..=100` with minimum gap `0.05` in normalized `[0, 1]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParametricCurve {
    pub shadows: f32,
    pub darks: f32,
    pub lights: f32,
    pub highlights: f32,
    /// Split points in `[0.0, 100.0]`, defaults `[25.0, 50.0, 75.0]`.
    pub splits: [f32; 3],
}

impl Default for ParametricCurve {
    fn default() -> Self {
        Self {
            shadows: 0.0,
            darks: 0.0,
            lights: 0.0,
            highlights: 0.0,
            splits: [25.0, 50.0, 75.0],
        }
    }
}

impl ParametricCurve {
    pub const SPLIT_GAP: f32 = 0.05;

    pub fn is_identity(&self) -> bool {
        self.shadows.abs() < 1e-5
            && self.darks.abs() < 1e-5
            && self.lights.abs() < 1e-5
            && self.highlights.abs() < 1e-5
    }

    pub fn clamped_splits(&self) -> [f32; 3] {
        let gap = Self::SPLIT_GAP;
        let s0 = (self.splits[0] / 100.0).clamp(gap, 1.0 - 3.0 * gap);
        let s1 = (self.splits[1] / 100.0).clamp(s0 + gap, 1.0 - 2.0 * gap);
        let s2 = (self.splits[2] / 100.0).clamp(s1 + gap, 1.0 - gap);
        [s0, s1, s2]
    }

    /// Builds the exact 9-point monotonically non-decreasing [`PointCurve`] (`CurveMath.swift:344-368`).
    pub fn to_point_curve(&self) -> PointCurve {
        let [s0, s1, s2] = self.clamped_splits();
        let s = [0.0f64, s0 as f64, s1 as f64, s2 as f64, 1.0];
        let amounts = [
            self.shadows.clamp(-100.0, 100.0) as f64,
            self.darks.clamp(-100.0, 100.0) as f64,
            self.lights.clamp(-100.0, 100.0) as f64,
            self.highlights.clamp(-100.0, 100.0) as f64,
        ];
        let mut offsets = [0.0f64; 4];
        for r in 0..4 {
            offsets[r] = (amounts[r] / 100.0) * (s[r + 1] - s[r]) * 0.5;
        }
        let mut raw_pts: Vec<(f64, f64)> = Vec::with_capacity(9);
        raw_pts.push((0.0, 0.0));
        for r in 0..4 {
            let mid = 0.5 * (s[r] + s[r + 1]);
            raw_pts.push((mid, mid + offsets[r]));
            if r < 3 {
                raw_pts.push((s[r + 1], s[r + 1] + 0.5 * (offsets[r] + offsets[r + 1])));
            }
        }
        raw_pts.push((1.0, 1.0));

        let mut out = Vec::with_capacity(raw_pts.len());
        let mut floor = 0.0f64;
        let last_idx = raw_pts.len() - 1;
        for (i, &(px, py)) in raw_pts.iter().enumerate() {
            let mut y = py.clamp(0.0, 1.0);
            if i == last_idx {
                y = 1.0;
            }
            y = y.max(floor);
            floor = y;
            out.push(CurvePoint {
                x: px as f32,
                y: y as f32,
            });
        }
        PointCurve {
            points: out,
            ends_in_x: false,
        }
    }

    /// Evaluates the exact 9-point monotone cubic parametric curve in `[0, 1]` (`CurveMath.swift:371-373`).
    pub fn eval(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        if self.is_identity() {
            x
        } else {
            self.to_point_curve().eval(x)
        }
    }
}

/// Control point `(x, y)` in `[0.0, 1.0]`. Unbounded point count; `ends_in_x: true` allows both
/// endpoints to move freely in X and Y (clamped flat outside first/last point X).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurvePoint {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PointCurve {
    pub points: Vec<CurvePoint>,
    pub ends_in_x: bool,
}

impl Default for PointCurve {
    fn default() -> Self {
        Self {
            points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
            ends_in_x: true,
        }
    }
}

impl PointCurve {
    pub fn is_identity(&self) -> bool {
        self.points.len() == 2
            && (self.points[0].x - 0.0).abs() < 1e-5
            && (self.points[0].y - 0.0).abs() < 1e-5
            && (self.points[1].x - 1.0).abs() < 1e-5
            && (self.points[1].y - 1.0).abs() < 1e-5
    }

    /// Exact Fritsch–Carlson monotone cubic evaluation (`CurveMath.swift:151-182`).
    pub fn eval(&self, x: f32) -> f32 {
        let x = x.clamp(0.0, 1.0);
        if self.points.len() < 2 {
            return x;
        }
        let mut pts = self.points.clone();
        pts.sort_by(|a, b| a.x.total_cmp(&b.x));
        for p in &mut pts {
            p.x = p.x.clamp(0.0, 1.0);
            p.y = p.y.clamp(0.0, 1.0);
        }
        let n = pts.len();
        if x <= pts[0].x {
            return pts[0].y;
        }
        if x >= pts[n - 1].x {
            return pts[n - 1].y;
        }

        let mut d = vec![0.0f32; n - 1];
        for i in 0..(n - 1) {
            let dx = (pts[i + 1].x - pts[i].x).max(1e-6);
            d[i] = (pts[i + 1].y - pts[i].y) / dx;
        }

        let mut m = vec![0.0f32; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..(n - 1) {
            m[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                0.5 * (d[i - 1] + d[i])
            };
        }
        for i in 0..(n - 1) {
            if d[i] != 0.0 {
                let a = m[i] / d[i];
                let b = m[i + 1] / d[i];
                let s = a * a + b * b;
                if s > 9.0 {
                    let tau = 3.0 / s.sqrt();
                    m[i] = tau * a * d[i];
                    m[i + 1] = tau * b * d[i];
                }
            }
        }

        let mut seg = 0usize;
        while seg < n - 2 && x > pts[seg + 1].x {
            seg += 1;
        }
        let h = (pts[seg + 1].x - pts[seg].x).max(1e-6);
        let t = (x - pts[seg].x) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        (h00 * pts[seg].y + h10 * h * m[seg] + h01 * pts[seg + 1].y + h11 * h * m[seg + 1]).clamp(0.0, 1.0)
    }
}

/// 5-channel curve (`rgb = 0, luma = 1, r = 2, g = 3, b = 4`), composing `point(parametric(x))`
/// into `5 × 256` `f32` LUT samples for GPU upload (`Layer2Kernel.swift`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Curve5x256 {
    /// Parametric curve (applies to RGB/Luma master channels; per-channel entries default to identity).
    pub parametric: [ParametricCurve; 5],
    /// Monotone cubic Hermite point curves for `[RGB, Luma, R, G, B]`.
    pub point: [PointCurve; 5],
}

impl Curve5x256 {
    pub fn is_identity(&self) -> bool {
        self.parametric.iter().all(ParametricCurve::is_identity)
            && self.point.iter().all(PointCurve::is_identity)
    }

    /// Bakes all 5 channels (`[RGB, Luma, R, G, B]`) into `[[f32; 256]; 5]` via `point(parametric(i / 255.0))`.
    pub fn bake_table(&self) -> [[f32; 256]; 5] {
        let mut out = [[0.0f32; 256]; 5];
        for ch in 0..5 {
            for (i, slot) in out[ch].iter_mut().enumerate() {
                let x = (i as f32) / 255.0;
                let after_param = self.parametric[ch].eval(x);
                *slot = self.point[ch].eval(after_param);
            }
        }
        out
    }

    /// Encodes `5 × 256` curve into the engine's `scene_curve` CSV wire string (or `""` if identity).
    pub fn to_scene_curve_csv(&self) -> String {
        if self.is_identity() {
            return String::new();
        }
        let table = self.bake_table();
        let mut parts = Vec::with_capacity(5 * 256);
        for row in &table {
            for &v in row {
                parts.push(format!("{:.5}", v.clamp(0.0, 1.0)));
            }
        }
        parts.join(",")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HslBand {
    /// Hue shift in `-100.0..=+100.0` (`±100 = ±30°` in shader).
    pub hue: f32,
    /// Saturation shift in `-100.0..=+100.0`.
    pub saturation: f32,
    /// Luminance shift in `-100.0..=+100.0`.
    pub luminance: f32,
}

impl HslBand {
    pub fn clamped(self) -> Self {
        Self {
            hue: self.hue.clamp(-100.0, 100.0),
            saturation: self.saturation.clamp(-100.0, 100.0),
            luminance: self.luminance.clamp(-100.0, 100.0),
        }
    }
}

/// Channel mixer (`self 0..=200%` resting at `100%`, `cross -100..=+100%` resting at `0%`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelMixer {
    pub r_from_r: f32,
    pub r_from_g: f32,
    pub r_from_b: f32,
    pub g_from_r: f32,
    pub g_from_g: f32,
    pub g_from_b: f32,
    pub b_from_r: f32,
    pub b_from_g: f32,
    pub b_from_b: f32,
}

impl Default for ChannelMixer {
    fn default() -> Self {
        Self {
            r_from_r: 100.0,
            r_from_g: 0.0,
            r_from_b: 0.0,
            g_from_r: 0.0,
            g_from_g: 100.0,
            g_from_b: 0.0,
            b_from_r: 0.0,
            b_from_g: 0.0,
            b_from_b: 100.0,
        }
    }
}

impl ChannelMixer {
    pub fn clamped(self) -> Self {
        Self {
            r_from_r: self.r_from_r.clamp(0.0, 200.0),
            r_from_g: self.r_from_g.clamp(-100.0, 100.0),
            r_from_b: self.r_from_b.clamp(-100.0, 100.0),
            g_from_r: self.g_from_r.clamp(-100.0, 100.0),
            g_from_g: self.g_from_g.clamp(0.0, 200.0),
            g_from_b: self.g_from_b.clamp(-100.0, 100.0),
            b_from_r: self.b_from_r.clamp(-100.0, 100.0),
            b_from_g: self.b_from_g.clamp(-100.0, 100.0),
            b_from_b: self.b_from_b.clamp(0.0, 200.0),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ColourWheelValue {
    /// Hue angle in degrees `0.0..=360.0`.
    pub hue_deg: f32,
    /// Chroma strength `0.0..=100.0`.
    pub saturation: f32,
    /// Luma offset `-100.0..=+100.0`.
    pub luma: f32,
}

impl ColourWheelValue {
    pub fn is_neutral(self) -> bool {
        self.saturation.abs() < 1e-5 && self.luma.abs() < 1e-5
    }
}

/// Colour balance zone selector (`Adjustments.swift:70-81`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColourBalanceZone {
    #[default]
    Highlights,
    Midtones,
    Shadows,
    Master,
}

/// 4-zone colour wheels (`ColorBalance` in `Adjustments.swift:58-81`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ColourWheels {
    pub master: ColourWheelValue,
    pub shadows: ColourWheelValue,
    pub midtones: ColourWheelValue,
    pub highlights: ColourWheelValue,
}

impl ColourWheels {
    pub fn is_neutral(&self) -> bool {
        self.master.is_neutral()
            && self.shadows.is_neutral()
            && self.midtones.is_neutral()
            && self.highlights.is_neutral()
    }

    pub fn zone(&self, z: ColourBalanceZone) -> ColourWheelValue {
        match z {
            ColourBalanceZone::Master => self.master,
            ColourBalanceZone::Shadows => self.shadows,
            ColourBalanceZone::Midtones => self.midtones,
            ColourBalanceZone::Highlights => self.highlights,
        }
    }

    pub fn zone_mut(&mut self, z: ColourBalanceZone) -> &mut ColourWheelValue {
        match z {
            ColourBalanceZone::Master => &mut self.master,
            ColourBalanceZone::Shadows => &mut self.shadows,
            ColourBalanceZone::Midtones => &mut self.midtones,
            ColourBalanceZone::Highlights => &mut self.highlights,
        }
    }
}

/// Tone sub-page selector (`TonePage` in `AdjustSliders.swift:14-19`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToneViewMode {
    #[default]
    HighlightsShadows,
    WhitesBlacks,
}

/// Curve editor mode (`Point` vs `Parametric`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CurveMode {
    #[default]
    Point,
    Parametric,
}

/// Exact 12 reorderable Edit column sections (`EditTool.swift:57-62`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AdjustTool {
    Brightness,
    Contrast,
    Tone,
    Hsl,
    Channel,
    Wheels,
    Vibrance,
    Saturation,
    Temperature,
    Curve,
    Lens,
    Lut,
}

impl AdjustTool {
    pub const DEFAULT_ORDER: [Self; 12] = [
        Self::Brightness,
        Self::Contrast,
        Self::Tone,
        Self::Hsl,
        Self::Channel,
        Self::Wheels,
        Self::Vibrance,
        Self::Saturation,
        Self::Temperature,
        Self::Curve,
        Self::Lens,
        Self::Lut,
    ];

    /// Leniently normalizes a persisted section order (`AdjustColumn.swift:25-48`):
    /// preserves unique recognized tools in `saved` order and appends any missing tools in `DEFAULT_ORDER`.
    pub fn order_from(saved: &[Self]) -> Vec<Self> {
        let mut out = Vec::with_capacity(Self::DEFAULT_ORDER.len());
        for &tool in saved {
            if !out.contains(&tool) {
                out.push(tool);
            }
        }
        for tool in Self::DEFAULT_ORDER {
            if !out.contains(&tool) {
                out.push(tool);
            }
        }
        out
    }
}

/// User-customizable Edit inspector section layout (`AdjustColumn.swift:25-48`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdjustLayout {
    pub order: Vec<AdjustTool>,
    pub open: BTreeSet<AdjustTool>,
    pub presets_open: bool,
}

impl Default for AdjustLayout {
    fn default() -> Self {
        Self {
            order: AdjustTool::DEFAULT_ORDER.to_vec(),
            open: BTreeSet::from([
                AdjustTool::Brightness,
                AdjustTool::Contrast,
                AdjustTool::Tone,
                AdjustTool::Curve,
            ]),
            presets_open: false,
        }
    }
}

/// Input colour encoding expected by an imported 3D `.cube` LUT (`CubeLUT.swift:36-55`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LutEncoding {
    #[default]
    #[serde(rename = "srgb")]
    SRgb,
    #[serde(rename = "displayP3")]
    DisplayP3,
    #[serde(rename = "rec709")]
    Rec709,
}

pub const SPKLUT_MAGIC: [u8; 8] = *b"SPKLUT01";

/// Normalized managed 3D LUT (`CubeLUT.swift:90-176`, `"SPKLUT01"` binary container) shared by
/// `spk-storage`, `spk-grading`, and `spk-app`.
#[derive(Clone, Debug, PartialEq)]
pub struct CubeLutData {
    /// First 128 bits of SHA-256 over normalized `.spklut` bytes as 32 lowercase hex digits.
    pub id: String,
    /// Cube edge dimension `N` in `2..=65` (`N^3` RGB entries).
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    pub encoding: LutEncoding,
    /// `N^3 * 3` `f32` values, red fastest: `values_rgb[3 * (r + N * (g + N * b)) + c]`.
    pub values_rgb: Arc<Vec<f32>>,
}

impl CubeLutData {
    pub const MIN_SIZE: u32 = 2;
    pub const MAX_SIZE: u32 = 65;

    pub fn new(
        size: u32,
        domain_min: [f32; 3],
        domain_max: [f32; 3],
        encoding: LutEncoding,
        values_rgb: Vec<f32>,
    ) -> Option<Self> {
        if !(Self::MIN_SIZE..=Self::MAX_SIZE).contains(&size) {
            return None;
        }
        let expected_len = (size as usize).pow(3) * 3;
        if values_rgb.len() != expected_len || !values_rgb.iter().all(|v| v.is_finite()) {
            return None;
        }
        for c in 0..3 {
            if !(domain_max[c] > domain_min[c] && (domain_max[c] - domain_min[c]).is_finite()) {
                return None;
            }
        }
        let cleaned: Vec<f32> = values_rgb
            .into_iter()
            .map(|v| if v == 0.0 { 0.0 } else { v })
            .collect();
        let mut lut = Self {
            id: String::new(),
            size,
            domain_min,
            domain_max,
            encoding,
            values_rgb: Arc::new(cleaned),
        };
        let bytes = lut.to_spklut_bytes();
        lut.id = Self::hash_spklut_bytes(&bytes);
        Some(lut)
    }

    pub fn identity(size: u32, encoding: LutEncoding) -> Option<Self> {
        if !(Self::MIN_SIZE..=Self::MAX_SIZE).contains(&size) {
            return None;
        }
        let n = size as usize;
        let top = (size - 1) as f32;
        let mut v = Vec::with_capacity(n * n * n * 3);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    v.push((r as f32) / top);
                    v.push((g as f32) / top);
                    v.push((b as f32) / top);
                }
            }
        }
        Self::new(size, [0.0; 3], [1.0; 3], encoding, v)
    }

    pub fn hash_spklut_bytes(bytes: &[u8]) -> String {
        let digest = Sha256::digest(bytes);
        let mut hex = String::with_capacity(32);
        for &b in &digest[..16] {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        hex
    }

    /// Encodes normalized `.spklut` binary container (`CubeLUT.swift:133-149`).
    pub fn to_spklut_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(40 + self.values_rgb.len() * 4);
        out.extend_from_slice(&SPKLUT_MAGIC);
        out.extend_from_slice(&self.size.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &mn in &self.domain_min {
            out.extend_from_slice(&mn.to_bits().to_le_bytes());
        }
        for &mx in &self.domain_max {
            out.extend_from_slice(&mx.to_bits().to_le_bytes());
        }
        for &val in self.values_rgb.iter() {
            out.extend_from_slice(&val.to_bits().to_le_bytes());
        }
        out
    }

    /// Reads and verifies a `.spklut` binary container (`CubeLUT.swift:156-176`).
    pub fn from_spklut_bytes(
        data: &[u8],
        encoding: LutEncoding,
        expected_id: Option<&str>,
    ) -> Option<Self> {
        if data.len() < 40 || data[..8] != SPKLUT_MAGIC {
            return None;
        }
        let size = u32::from_le_bytes(data[8..12].try_into().ok()?);
        if !(Self::MIN_SIZE..=Self::MAX_SIZE).contains(&size) {
            return None;
        }
        let count = (size as usize).pow(3) * 3;
        if data.len() != 40 + count * 4 {
            return None;
        }
        let actual_id = Self::hash_spklut_bytes(data);
        if let Some(exp) = expected_id {
            if actual_id != exp {
                return None;
            }
        }
        let f32_at = |off: usize| -> Option<f32> {
            Some(f32::from_bits(u32::from_le_bytes(
                data[off..off + 4].try_into().ok()?,
            )))
        };
        let domain_min = [f32_at(16)?, f32_at(20)?, f32_at(24)?];
        let domain_max = [f32_at(28)?, f32_at(32)?, f32_at(36)?];
        for c in 0..3 {
            if !(domain_max[c] > domain_min[c] && (domain_max[c] - domain_min[c]).is_finite()) {
                return None;
            }
        }
        let mut values = Vec::with_capacity(count);
        for chunk in data[40..].chunks_exact(4) {
            let v = f32::from_bits(u32::from_le_bytes(chunk.try_into().ok()?));
            if !v.is_finite() {
                return None;
            }
            values.push(if v == 0.0 { 0.0 } else { v });
        }
        Some(Self {
            id: actual_id,
            size,
            domain_min,
            domain_max,
            encoding,
            values_rgb: Arc::new(values),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lut3dRef {
    pub id: String,
    pub name: String,
    pub enabled: bool,
    /// Blend intensity `0.0..=100.0` (default `100.0`).
    pub intensity: f32,
}

/// Complete Layer 2 real-time GPU adjustments (`Adjustments.swift` & `Layer2Kernel.swift` exact verified ranges).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Layer2Params {
    /// Master switch for Layer 2 adjustments (`Adjustments.enabled`, default `true`).
    pub enabled: bool,
    /// Post-print white balance temperature offset (`-100.0..=+100.0`, default `0.0`).
    pub temperature: f32,
    /// Post-print white balance tint offset (`-100.0..=+100.0`, default `0.0`).
    pub tint: f32,
    /// `-3.00..=+3.00 EV`.
    pub exposure: f32,
    /// `-50.0..=+50.0`.
    pub contrast: f32,
    /// `-50.0..=+50.0`.
    pub brightness: f32,
    /// `-100.0..=+100.0`.
    pub highlights: f32,
    /// `-100.0..=+100.0`.
    pub shadows: f32,
    /// `-50.0..=+50.0` (`white_point = whites / 100.0`, no `* 0.15`).
    pub whites: f32,
    /// `-50.0..=+50.0` (`black_point = -blacks / 100.0`, no `* 0.15`).
    pub blacks: f32,
    /// `-100.0..=+100.0`.
    pub vibrance: f32,
    /// `-100.0..=+100.0`.
    pub saturation: f32,
    /// 8 HSL bands: `[Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta]`.
    pub hsl: [HslBand; 8],
    pub channel_mixer: ChannelMixer,
    pub wheels: ColourWheels,
    pub curve: Curve5x256,
    /// Post-crop vignette amount `-100.0..=+100.0` (default `0.0`).
    pub vignette_amount: f32,
    /// Post-crop vignette midpoint `0.0..=100.0` (default `50.0`).
    pub vignette_midpoint: f32,
    pub lut: Option<Lut3dRef>,
}

impl Default for Layer2Params {
    fn default() -> Self {
        Self {
            enabled: true,
            temperature: 0.0,
            tint: 0.0,
            exposure: 0.0,
            contrast: 0.0,
            brightness: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            hsl: [HslBand::default(); 8],
            channel_mixer: ChannelMixer::default(),
            wheels: ColourWheels::default(),
            curve: Curve5x256::default(),
            vignette_amount: 0.0,
            vignette_midpoint: 50.0,
            lut: None,
        }
    }
}

impl Layer2Params {
    pub const DISPLAY_MID_GREY: f32 = 0.4614;

    pub fn clamped(&self) -> Self {
        let mut c = self.clone();
        c.temperature = c.temperature.clamp(-100.0, 100.0);
        c.tint = c.tint.clamp(-100.0, 100.0);
        c.exposure = c.exposure.clamp(-3.0, 3.0);
        c.contrast = c.contrast.clamp(-50.0, 50.0);
        c.brightness = c.brightness.clamp(-50.0, 50.0);
        c.highlights = c.highlights.clamp(-100.0, 100.0);
        c.shadows = c.shadows.clamp(-100.0, 100.0);
        c.whites = c.whites.clamp(-50.0, 50.0);
        c.blacks = c.blacks.clamp(-50.0, 50.0);
        c.vibrance = c.vibrance.clamp(-100.0, 100.0);
        c.saturation = c.saturation.clamp(-100.0, 100.0);
        for band in &mut c.hsl {
            *band = band.clamped();
        }
        c.channel_mixer = c.channel_mixer.clamped();
        c.vignette_amount = c.vignette_amount.clamp(-100.0, 100.0);
        c.vignette_midpoint = c.vignette_midpoint.clamp(0.0, 100.0);
        c
    }

    /// Exact post-print white balance RGB multiplier (`Adjustments.swift:928-929`).
    #[inline]
    pub fn wb_gain(&self) -> [f32; 3] {
        let t = self.temperature.clamp(-100.0, 100.0) / 100.0;
        let g = self.tint.clamp(-100.0, 100.0) / 100.0;
        [1.0 + 0.18 * t, 1.0 - 0.12 * g, 1.0 - 0.18 * t]
    }

    #[inline]
    pub fn shader_black_point(&self) -> f32 {
        -self.blacks.clamp(-50.0, 50.0) / 100.0
    }

    #[inline]
    pub fn shader_white_point(&self) -> f32 {
        self.whites.clamp(-50.0, 50.0) / 100.0
    }
}

// ============================================================================
// 3. Local Masks, Repair + ConvexQuad, Watermarks, Half-Frame, Double Exposure, Crop
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaskStage {
    /// Pre-film negative mask (`spk_set_scene_layers`, Exposure/Temp/Tint, max 8 active).
    Scene,
    /// Post-film finished Layer 2 mask (max 8 active).
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MaskCombineOp {
    Add,
    Subtract,
    Intersect,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BrushStroke {
    pub radius: f32,
    pub feather: f32,
    pub flow: f32,
    pub erase: bool,
    /// Normalized `[0, 1]` stroke polyline points.
    pub points: Vec<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearGradientMask {
    pub start: [f32; 2],
    pub end: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadialGradientMask {
    pub center: [f32; 2],
    pub radius_x: f32,
    pub radius_y: f32,
    pub angle_deg: f32,
    pub feather: f32,
    pub invert: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoundMaskKind {
    Subject,
    AllPeople,
    PersonInstance(usize),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MaskGeometry {
    Brush(Vec<BrushStroke>),
    Linear(LinearGradientMask),
    Radial(RadialGradientMask),
    Found {
        kind: FoundMaskKind,
        detector_revision: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskPart {
    pub id: Uuid,
    pub op: MaskCombineOp,
    pub inverted: bool,
    pub enabled: bool,
    pub geometry: MaskGeometry,
}

/// Decode lens-correction geometry stamp recorded when a mask layer was created (`LocalLayers.swift:88-102`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MaskMadeOn {
    pub lens_correction: bool,
    pub lens: Option<String>,
}

impl MaskMadeOn {
    pub fn new(lens_correction: bool, lens_word: &str) -> Self {
        Self {
            lens_correction,
            lens: if lens_correction && !lens_word.is_empty() {
                Some(lens_word.to_owned())
            } else {
                None
            },
        }
    }

    pub fn matches(&self, lens_correction: bool, lens_word: &str) -> bool {
        self.lens_correction == lens_correction
            && (!lens_correction || self.lens.as_deref().unwrap_or("") == lens_word)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaskLayer {
    pub id: Uuid,
    pub name: String,
    pub stage: MaskStage,
    pub enabled: bool,
    pub inverted: bool,
    pub opacity: f32,
    /// Folded-mask Gaussian feather sigma (`LocalLayers.swift:119`, default `0.0`).
    pub feather: f32,
    pub made_on: MaskMadeOn,
    pub parts: Vec<MaskPart>,
    /// Scene-stage deltas (`Exposure`, `Temperature`, `Tint`).
    pub scene_exposure_ev: f32,
    pub scene_temperature: f32,
    pub scene_tint: f32,
    /// Finished-stage Layer 2 deltas.
    pub finished_adjustments: Layer2Params,
}

impl MaskLayer {
    pub const MAX_ACTIVE_PER_STAGE: usize = 8;
}

/// 4-corner convex polygon (`Ask.inside` in `SpektraLab-ref`) in normalized `[0, 1]` source coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvexQuad {
    /// Ordered corners `[tl, tr, br, bl]` in normalized source coordinates.
    pub corners: [[f32; 2]; 4],
}

impl Default for ConvexQuad {
    fn default() -> Self {
        Self {
            corners: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        }
    }
}

impl ConvexQuad {
    /// Consistent edge cross-product sign check (`Ask.inside`): works under arbitrary rotation,
    /// perspective keystone, horizontal flip, or vertical flip.
    pub fn contains(&self, x: f32, y: f32) -> bool {
        let mut pos = false;
        let mut neg = false;
        for i in 0..4 {
            let a = self.corners[i];
            let b = self.corners[(i + 1) % 4];
            let cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
            if cross > 1e-7 {
                pos = true;
            } else if cross < -1e-7 {
                neg = true;
            }
            if pos && neg {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RepairKind {
    /// Circular dust spot (`center`, `radius`, `source_offset`).
    Dust {
        center: [f32; 2],
        radius: f32,
        source_offset: [f32; 2],
    },
    /// Polyline scratch (`<= 64` points, `width`, `source_offset`).
    Scratch {
        points: Vec<[f32; 2]>,
        width: f32,
        source_offset: [f32; 2],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RepairItem {
    pub id: Uuid,
    pub enabled: bool,
    pub sensitivity: f32,
    pub kind: RepairKind,
}

impl RepairItem {
    pub const MAX_SCRATCH_POINTS: usize = 64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WatermarkStage {
    /// Pre-film base mark (`Rgba16Float` before `spk_open_device_frame`).
    Base,
    /// Finished-frame mark (`Export` / `Viewport`).
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WatermarkAnchor {
    TopLeft,
    TopCenter,
    TopRight,
    MiddleLeft,
    Center,
    MiddleRight,
    BottomLeft,
    BottomCenter,
    BottomRight,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum WatermarkFill {
    Text {
        content: String,
        font_family: String,
        bold: bool,
        colour_rgba: [u8; 4],
    },
    Picture {
        asset_id: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WatermarkPlacement {
    pub id: Uuid,
    pub enabled: bool,
    pub stage: WatermarkStage,
    pub anchor: WatermarkAnchor,
    pub offset_x: f32,
    pub offset_y: f32,
    pub scale: f32,
    pub opacity: f32,
    pub fill: WatermarkFill,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HalfFramePair {
    pub active: bool,
    pub partner_image_id: Option<String>,
    pub divider_mm: f32,
    pub swap_sides: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DoubleExposure {
    pub active: bool,
    pub second_image_id: Option<String>,
    /// Exposure balance EV (`-4.0..=+4.0`).
    pub second_ev: f32,
    pub quarter_turns: u8,
    pub flip_h: bool,
    pub flip_v: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerspectiveKeystone {
    /// Vertical keystone `-100..=+100`.
    pub vertical: f32,
    /// Horizontal keystone `-100..=+100`.
    pub horizontal: f32,
    /// Aspect stretch `-100..=+100`.
    pub aspect: f32,
}

impl Default for PerspectiveKeystone {
    fn default() -> Self {
        Self {
            vertical: 0.0,
            horizontal: 0.0,
            aspect: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CropState {
    pub crop_x: f32,
    pub crop_y: f32,
    pub crop_w: f32,
    pub crop_h: f32,
    pub rotation_deg: f32,
    pub quarter_turns: u8,
    pub flip_h: bool,
    pub flip_v: bool,
    pub aspect_preset: String,
    pub aspect_locked: bool,
    pub perspective: PerspectiveKeystone,
}

impl Default for CropState {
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
            aspect_preset: "Original".to_owned(),
            aspect_locked: false,
            perspective: PerspectiveKeystone::default(),
        }
    }
}

/// Saved `film_edge.active` & `date_back.active` states while `Apply Film Emulation` is toggled off
/// (`FrameEdit.FilmOff` in `FrameEdit.swift:483-490, 587-607`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FilmOffSaved {
    pub film_edge_active: bool,
    pub date_back_active: bool,
}

/// Complete per-frame non-destructive state (`FrameEdit` in `SpektraLab-ref`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameEdit {
    pub film_simulation_enabled: bool,
    pub film_off_saved: Option<FilmOffSaved>,
    pub film_stock: String,
    pub print_stock: String,
    pub scan_film: bool,
    pub digital_intermediate: bool,
    pub digital_intermediate_blue_compensation: bool,
    pub auto_exposure: bool,
    pub auto_exposure_method: AutoExposureMethod,
    pub exposure_compensation_ev: f32,
    pub decode: DecodeSettings,
    pub enlarger: EnlargerSettings,
    pub effects: FilmEffectsSettings,
    pub film_edge: FilmEdgeSettings,
    pub date_back: DateBackSettings,
    pub leak: LeakSettings,
    pub negative_lens: NegativeLensSettings,
    pub hdr: HdrSettings,
    /// Pre-film source geometry / crop (`Before Film` / `FrameEdit.geometry`).
    pub crop: CropState,
    /// Post-film finished-picture crop (`Finished Picture` / `FrameEdit.printCrop`, perspective always 0).
    pub print_crop: CropState,
    pub adjustments: Layer2Params,
    pub masks: Vec<MaskLayer>,
    pub repairs: Vec<RepairItem>,
    pub watermarks: Vec<WatermarkPlacement>,
    pub half_frame: Option<HalfFramePair>,
    pub double_exposure: Option<DoubleExposure>,
}

impl Default for FrameEdit {
    fn default() -> Self {
        Self {
            film_simulation_enabled: true,
            film_off_saved: None,
            film_stock: "kodak_portra_400".to_owned(),
            print_stock: "kodak_portra_endura".to_owned(),
            scan_film: false,
            digital_intermediate: false,
            digital_intermediate_blue_compensation: false,
            auto_exposure: true,
            auto_exposure_method: AutoExposureMethod::CenterWeighted,
            exposure_compensation_ev: 0.0,
            decode: DecodeSettings::default(),
            enlarger: EnlargerSettings::default(),
            effects: FilmEffectsSettings::default(),
            film_edge: FilmEdgeSettings::default(),
            date_back: DateBackSettings::default(),
            leak: LeakSettings::default(),
            negative_lens: NegativeLensSettings::default(),
            hdr: HdrSettings::default(),
            crop: CropState::default(),
            print_crop: CropState::default(),
            adjustments: Layer2Params::default(),
            masks: Vec::new(),
            repairs: Vec::new(),
            watermarks: Vec::new(),
            half_frame: None,
            double_exposure: None,
        }
    }
}

impl FrameEdit {
    pub fn applies_film(&self) -> bool {
        self.film_simulation_enabled && self.film_off_saved.is_none()
    }

    /// Toggles `Apply Film Emulation`, preserving and restoring `film_edge.active` and `date_back.active`
    /// (`FrameEdit.setAppliesFilm` in `FrameEdit.swift:592-607`).
    pub fn set_applies_film(&mut self, on: bool) {
        if on {
            if let Some(saved) = self.film_off_saved.take() {
                self.film_edge.active = saved.film_edge_active;
                self.date_back.active = saved.date_back_active;
            }
            self.film_simulation_enabled = true;
        } else {
            if self.film_off_saved.is_none() {
                self.film_off_saved = Some(FilmOffSaved {
                    film_edge_active: self.film_edge.active,
                    date_back_active: self.date_back.active,
                });
                self.film_edge.active = false;
                self.date_back.active = false;
            }
            self.film_simulation_enabled = false;
        }
    }
}

// ============================================================================
// 4. ExportRecipe (`ExportRecipe.swift`) & ExportNaming (`ExportNaming.swift`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportFormat {
    JPEG,
    HEIF,
    PNG,
    TIFF,
}

impl ExportFormat {
    pub const ALL: [Self; 4] = [Self::JPEG, Self::HEIF, Self::PNG, Self::TIFF];

    pub const fn file_extension(self) -> &'static str {
        match self {
            Self::JPEG => "jpg",
            Self::HEIF => "heic",
            Self::PNG => "png",
            Self::TIFF => "tif",
        }
    }

    pub const fn bit_depth(self) -> u8 {
        match self {
            Self::TIFF => 16,
            Self::JPEG | Self::HEIF | Self::PNG => 8,
        }
    }

    pub const fn takes_quality(self) -> bool {
        matches!(self, Self::JPEG | Self::HEIF)
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::JPEG => "JPEG",
            Self::HEIF => "HEIF",
            Self::PNG => "PNG",
            Self::TIFF => "TIFF 16-bit",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportColour {
    #[serde(rename = "sRGB")]
    SRgb,
    #[serde(rename = "Adobe RGB")]
    AdobeRgb,
    #[serde(rename = "Display P3")]
    DisplayP3,
    #[serde(rename = "ProPhoto")]
    ProPhoto,
}

impl ExportColour {
    pub const ALL: [Self; 4] = [Self::SRgb, Self::AdobeRgb, Self::DisplayP3, Self::ProPhoto];

    pub const fn raw_name(self) -> &'static str {
        match self {
            Self::SRgb => "sRGB",
            Self::AdobeRgb => "Adobe RGB",
            Self::DisplayP3 => "Display P3",
            Self::ProPhoto => "ProPhoto",
        }
    }

    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::SRgb => "sRGB",
            Self::AdobeRgb => "Adobe RGB (1998)",
            Self::DisplayP3 => "Display P3",
            Self::ProPhoto => "ProPhoto RGB",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrintSizeMeasure {
    pub width_mm: Option<f64>,
    pub height_mm: Option<f64>,
    pub unit: PrintUnit,
}

impl Default for PrintSizeMeasure {
    fn default() -> Self {
        Self {
            width_mm: Some(10.0 * 25.4),
            height_mm: Some(8.0 * 25.4),
            unit: PrintUnit::Inch,
        }
    }
}

impl PrintSizeMeasure {
    pub fn is_empty(&self) -> bool {
        self.width_mm.is_none() && self.height_mm.is_none()
    }
}

/// All 6 `ExportRecipe.Size` cases (`ExportRecipe.swift:54-77`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ExportSize {
    Full,
    Megapixels(f64),
    LongEdge(u32),
    ShortEdge(u32),
    Print(PrintSizeMeasure),
    Preview,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportDestination {
    #[default]
    Files,
    Share,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum NamingChip {
    OriginalName,
    Film,
    Paper,
    /// `yyyy-MM-dd` capture date (`ExportNaming.swift`).
    Date,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NamingSeparator {
    #[default]
    #[serde(rename = "_")]
    Underscore,
    #[serde(rename = "-")]
    Hyphen,
    #[serde(rename = " ")]
    Space,
}

impl NamingSeparator {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Underscore => "_",
            Self::Hyphen => "-",
            Self::Space => " ",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExportNaming {
    pub chosen: Vec<NamingChip>,
    pub separator: NamingSeparator,
}

impl Default for ExportNaming {
    fn default() -> Self {
        Self {
            chosen: vec![NamingChip::OriginalName],
            separator: NamingSeparator::Underscore,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportRecipe {
    pub id: Uuid,
    pub title: Option<String>,
    pub format: ExportFormat,
    /// Explicit Windows ISO 21496-1 HEIF gain-map request; never implies Apple Camera HDR.
    /// Legacy and Mac recipes omit it, preserving the existing HEIF/SDR behavior.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub iso_hdr_heif: bool,
    pub size: ExportSize,
    pub colour: ExportColour,
    /// `1..=100` (default `95`).
    pub quality: u8,
    pub destination: ExportDestination,
    pub naming: ExportNaming,
    /// `72..=1200` (default `300`).
    pub ppi: u32,
    #[serde(rename = "resolution")]
    pub tags_resolution: bool,
}

impl Default for ExportRecipe {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            title: None,
            format: ExportFormat::JPEG,
            iso_hdr_heif: false,
            size: ExportSize::Full,
            colour: ExportColour::DisplayP3,
            quality: 95,
            destination: ExportDestination::Files,
            naming: ExportNaming::default(),
            ppi: 300,
            tags_resolution: false,
        }
    }
}

impl ExportRecipe {
    pub const LONGEST_TITLE: usize = 28;

    /// Fixed 5 built-in recipes (`ExportRecipe.swift:214-220`).
    pub fn built_in() -> [Self; 5] {
        [
            Self {
                id: Uuid::parse_str("5B1D0005-0000-4000-8000-53504B524543").unwrap(),
                format: ExportFormat::JPEG,
                colour: ExportColour::SRgb,
                ..Self::default()
            },
            Self {
                id: Uuid::parse_str("5B1D0001-0000-4000-8000-53504B524543").unwrap(),
                format: ExportFormat::JPEG,
                colour: ExportColour::DisplayP3,
                ..Self::default()
            },
            Self {
                id: Uuid::parse_str("5B1D0002-0000-4000-8000-53504B524543").unwrap(),
                format: ExportFormat::HEIF,
                colour: ExportColour::DisplayP3,
                ..Self::default()
            },
            Self {
                id: Uuid::parse_str("5B1D0003-0000-4000-8000-53504B524543").unwrap(),
                format: ExportFormat::TIFF,
                colour: ExportColour::ProPhoto,
                ..Self::default()
            },
            Self {
                id: Uuid::parse_str("5B1D0004-0000-4000-8000-53504B524543").unwrap(),
                format: ExportFormat::PNG,
                colour: ExportColour::SRgb,
                ..Self::default()
            },
        ]
    }

    pub fn built_name(&self) -> String {
        format!("{} · {}", self.format.title(), self.colour.raw_name())
    }

    pub fn name(&self) -> String {
        self.title.clone().unwrap_or_else(|| self.built_name())
    }

    /// Non-blocking ProPhoto + 8-bit banding warning (`ExportRecipe.swift:198`).
    pub fn may_band(&self) -> bool {
        self.colour == ExportColour::ProPhoto && self.format.bit_depth() == 8
    }

    pub fn resolution_in_effect(&self) -> Option<u32> {
        if matches!(self.size, ExportSize::Print(_)) || self.tags_resolution {
            Some(self.ppi.clamp(72, 1200))
        } else {
            None
        }
    }
}

// ============================================================================
// 5. PrintLayout, PrintSheetPlan & PrintRecipe (`PrintLayout.swift`)
// ============================================================================

/// Exact 13 `PrintLayout.Paper` cases (`PrintLayout.swift:37-40`; no `12x18`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrintPaper {
    #[serde(rename = "A5")]
    A5,
    #[default]
    #[serde(rename = "A4")]
    A4,
    #[serde(rename = "A3")]
    A3,
    #[serde(rename = "A3+")]
    A3Plus,
    #[serde(rename = "Letter")]
    Letter,
    #[serde(rename = "Legal")]
    Legal,
    #[serde(rename = "Tabloid")]
    Tabloid,
    #[serde(rename = "4x6in")]
    In4x6,
    #[serde(rename = "5x7in")]
    In5x7,
    #[serde(rename = "8x10in")]
    In8x10,
    #[serde(rename = "11x14in")]
    In11x14,
    #[serde(rename = "13x19in")]
    In13x19,
    #[serde(rename = "custom")]
    Custom,
}

impl PrintPaper {
    pub const ALL: [Self; 13] = [
        Self::A5,
        Self::A4,
        Self::A3,
        Self::A3Plus,
        Self::Letter,
        Self::Legal,
        Self::Tabloid,
        Self::In4x6,
        Self::In5x7,
        Self::In8x10,
        Self::In11x14,
        Self::In13x19,
        Self::Custom,
    ];

    pub const MM_PER_INCH: f64 = 25.4;

    /// Upright `(width_mm, height_mm)`, or `None` for `Custom`.
    pub const fn portrait_mm(self) -> Option<(f64, f64)> {
        let i = Self::MM_PER_INCH;
        match self {
            Self::A5 => Some((148.0, 210.0)),
            Self::A4 => Some((210.0, 297.0)),
            Self::A3 => Some((297.0, 420.0)),
            Self::A3Plus => Some((329.0, 483.0)),
            Self::Letter => Some((8.5 * i, 11.0 * i)),
            Self::Legal => Some((8.5 * i, 14.0 * i)),
            Self::Tabloid => Some((11.0 * i, 17.0 * i)),
            Self::In4x6 => Some((4.0 * i, 6.0 * i)),
            Self::In5x7 => Some((5.0 * i, 7.0 * i)),
            Self::In8x10 => Some((8.0 * i, 10.0 * i)),
            Self::In11x14 => Some((11.0 * i, 14.0 * i)),
            Self::In13x19 => Some((13.0 * i, 19.0 * i)),
            Self::Custom => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrintOrientation {
    #[default]
    Auto,
    Portrait,
    Landscape,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrintUnit {
    #[default]
    #[serde(rename = "mm")]
    Mm,
    #[serde(rename = "cm")]
    Cm,
    #[serde(rename = "in")]
    Inch,
}

impl PrintUnit {
    pub const fn millimetres(self) -> f64 {
        match self {
            Self::Mm => 1.0,
            Self::Cm => 10.0,
            Self::Inch => 25.4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrintPlacement {
    #[default]
    Fit,
    Fill,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrintPosition {
    pub column: u8,
    pub row: u8,
}

impl Default for PrintPosition {
    fn default() -> Self {
        Self::CENTRE
    }
}

impl PrintPosition {
    pub const CENTRE: Self = Self { column: 1, row: 1 };

    pub fn clamped(self) -> Self {
        Self {
            column: self.column.min(2),
            row: self.row.min(2),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrintMargins {
    pub top: f64,
    pub left: f64,
    pub bottom: f64,
    pub right: f64,
}

impl Default for PrintMargins {
    fn default() -> Self {
        Self::all(PrintLayout::DEFAULT_MARGIN_MM)
    }
}

impl PrintMargins {
    pub const fn all(v: f64) -> Self {
        Self {
            top: v,
            left: v,
            bottom: v,
            right: v,
        }
    }

    pub fn held(self) -> Self {
        let h = |x: f64| {
            if x.is_finite() {
                x.clamp(0.0, 1000.0)
            } else {
                PrintLayout::DEFAULT_MARGIN_MM
            }
        };
        Self {
            top: h(self.top),
            left: h(self.left),
            bottom: h(self.bottom),
            right: h(self.right),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrintLayout {
    pub paper: PrintPaper,
    pub custom_width_mm: f64,
    pub custom_height_mm: f64,
    pub orientation: PrintOrientation,
    #[serde(rename = "margins_mm")]
    pub margins: PrintMargins,
    #[serde(rename = "margins_linked")]
    pub linked: bool,
    pub unit: PrintUnit,
    pub border_mm: f64,
    pub placement: PrintPlacement,
    pub position: PrintPosition,
    pub ppi: u32,
}

impl Default for PrintLayout {
    fn default() -> Self {
        Self {
            paper: PrintPaper::A4,
            custom_width_mm: 210.0,
            custom_height_mm: 297.0,
            orientation: PrintOrientation::Auto,
            margins: PrintMargins::default(),
            linked: true,
            unit: PrintUnit::Mm,
            border_mm: 0.0,
            placement: PrintPlacement::Fit,
            position: PrintPosition::CENTRE,
            ppi: 300,
        }
    }
}

impl PrintLayout {
    pub const DEFAULT_MARGIN_MM: f64 = 10.0;

    pub fn paper_mm(&self) -> (f64, f64) {
        self.paper
            .portrait_mm()
            .unwrap_or((self.custom_width_mm, self.custom_height_mm))
    }

    pub fn held(&self) -> Self {
        Self {
            paper: self.paper,
            custom_width_mm: if self.custom_width_mm.is_finite() {
                self.custom_width_mm.clamp(10.0, 2500.0)
            } else {
                210.0
            },
            custom_height_mm: if self.custom_height_mm.is_finite() {
                self.custom_height_mm.clamp(10.0, 2500.0)
            } else {
                297.0
            },
            orientation: self.orientation,
            margins: self.margins.held(),
            linked: self.linked,
            unit: self.unit,
            border_mm: if self.border_mm.is_finite() {
                self.border_mm.clamp(0.0, 50.0)
            } else {
                0.0
            },
            placement: self.placement,
            position: self.position.clamped(),
            ppi: self.ppi.clamp(72, 1200),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SheetBoxPx {
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
}

impl SheetBoxPx {
    pub const fn width(self) -> i32 {
        self.max_x - self.min_x
    }
    pub const fn height(self) -> i32 {
        self.max_y - self.min_y
    }
    pub const fn is_empty(self) -> bool {
        self.width() <= 0 || self.height() <= 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PrintRefusal {
    NoRoom,
    NoPicture,
    TooLarge { megapixels: f64, limit: f64 },
    FillTooLarge { megapixels: f64, limit: f64 },
}

/// Single authoritative pixel plan for Print Sheet preview and composer (`PrintLayout.swift:230-380`).
#[derive(Clone, Debug, PartialEq)]
pub struct PrintSheetPlan {
    pub layout: PrintLayout,
    pub landscape: bool,
    pub sheet_width_px: u32,
    pub sheet_height_px: u32,
    pub cell: SheetBoxPx,
    pub area: SheetBoxPx,
    pub placed: SheetBoxPx,
    pub picture: SheetBoxPx,
    pub refusal: Option<PrintRefusal>,
}

impl PrintSheetPlan {
    #[inline]
    pub fn mm_to_px(mm: f64, ppi: u32) -> i32 {
        ((mm * (ppi as f64)) / 25.4).round() as i32
    }

    pub fn make(layout: &PrintLayout, pic_w: u32, pic_h: u32, limit_megapixels: f64) -> Self {
        let l = layout.held();
        let ppi = l.ppi;
        let (pw, ph) = l.paper_mm();
        let landscape = match l.orientation {
            PrintOrientation::Auto => pic_w > pic_h,
            PrintOrientation::Portrait => false,
            PrintOrientation::Landscape => true,
        };
        let (long, short) = (pw.max(ph), pw.min(ph));
        let (sheet_w_mm, sheet_h_mm) = if landscape { (long, short) } else { (short, long) };
        let m = l.margins;
        let cell_x = m.left;
        let cell_y = m.top;
        let cell_w = sheet_w_mm - m.left - m.right;
        let cell_h = sheet_h_mm - m.top - m.bottom;
        let b = l.border_mm;
        let area_x = cell_x + b;
        let area_y = cell_y + b;
        let area_w = cell_w - 2.0 * b;
        let area_h = cell_h - 2.0 * b;

        let px = |mm: f64| Self::mm_to_px(mm, ppi);
        let to_box = |x: f64, y: f64, w: f64, h: f64| SheetBoxPx {
            min_x: px(x),
            min_y: px(y),
            max_x: px(x + w),
            max_y: px(y + h),
        };

        let sheet_w_px = px(sheet_w_mm).max(0) as u32;
        let sheet_h_px = px(sheet_h_mm).max(0) as u32;
        let cell = to_box(cell_x, cell_y, cell_w, cell_h);
        let area = to_box(area_x, area_y, area_w, area_h);

        let mut plan = Self {
            layout: l.clone(),
            landscape,
            sheet_width_px: sheet_w_px,
            sheet_height_px: sheet_h_px,
            cell,
            area,
            placed: SheetBoxPx::default(),
            picture: SheetBoxPx::default(),
            refusal: None,
        };

        let sheet_mp = (sheet_w_px as f64) * (sheet_h_px as f64) / 1_000_000.0;
        if sheet_mp > limit_megapixels {
            plan.refusal = Some(PrintRefusal::TooLarge {
                megapixels: sheet_mp,
                limit: limit_megapixels,
            });
        }
        if pic_w == 0 || pic_h == 0 {
            if plan.refusal.is_none() {
                plan.refusal = Some(PrintRefusal::NoPicture);
            }
            return plan;
        }
        if area_w <= 0.0 || area_h <= 0.0 || area.is_empty() {
            plan.refusal = Some(PrintRefusal::NoRoom);
            return plan;
        }

        let r = (pic_w as f64) / (pic_h as f64);
        let wider = r > area_w / area_h;
        let (w, h) = match l.placement {
            PrintPlacement::Fit => {
                if wider {
                    (area_w, area_w / r)
                } else {
                    (area_h * r, area_h)
                }
            }
            PrintPlacement::Fill => {
                if wider {
                    (area_h * r, area_h)
                } else {
                    (area_w, area_w / r)
                }
            }
        };
        let x = area_x + (area_w - w) * (l.position.column as f64) / 2.0;
        let y = area_y + (area_h - h) * (l.position.row as f64) / 2.0;
        plan.placed = to_box(x, y, w, h);
        plan.picture = SheetBoxPx {
            min_x: plan.placed.min_x.max(plan.area.min_x),
            min_y: plan.placed.min_y.max(plan.area.min_y),
            max_x: plan.placed.max_x.min(plan.area.max_x),
            max_y: plan.placed.max_y.min(plan.area.max_y),
        };
        if plan.picture.is_empty() || plan.placed.is_empty() {
            if plan.refusal.is_none() {
                plan.refusal = Some(PrintRefusal::NoRoom);
            }
        }
        let placed_mp = (plan.placed.width().max(0) as f64) * (plan.placed.height().max(0) as f64) / 1_000_000.0;
        if plan.refusal.is_none() && plan.placed != plan.picture && placed_mp > limit_megapixels {
            plan.refusal = Some(PrintRefusal::FillTooLarge {
                megapixels: placed_mp,
                limit: limit_megapixels,
            });
        }
        plan
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrintRecipe {
    pub id: Uuid,
    pub name: String,
    pub layout: PrintLayout,
}

impl PrintRecipe {
    /// Fixed 3 built-in print recipes (`PrintLayout.swift:431-435`).
    pub fn built_in() -> [Self; 3] {
        [
            Self {
                id: Uuid::parse_str("5B1D0101-0000-4000-8000-5052494E5452").unwrap(),
                name: "A4".to_owned(),
                layout: PrintLayout {
                    paper: PrintPaper::A4,
                    ..PrintLayout::default()
                },
            },
            Self {
                id: Uuid::parse_str("5B1D0102-0000-4000-8000-5052494E5452").unwrap(),
                name: "Letter".to_owned(),
                layout: PrintLayout {
                    paper: PrintPaper::Letter,
                    unit: PrintUnit::Inch,
                    ..PrintLayout::default()
                },
            },
            Self {
                id: Uuid::parse_str("5B1D0103-0000-4000-8000-5052494E5452").unwrap(),
                name: "8 × 10 in".to_owned(),
                layout: PrintLayout {
                    paper: PrintPaper::In8x10,
                    unit: PrintUnit::Inch,
                    ..PrintLayout::default()
                },
            },
        ]
    }
}

// ============================================================================
// 6. SettingsClipboard (`SettingsClipboard.swift`)
// ============================================================================

pub const MASK_LAYERS_NOT_COPIED_NOTE: &str = "Mask layers are not copied.";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ClipboardGroup {
    FilmAndPaper,
    FilmExposure,
    Format,
    FilmEdgeAndDateBack,
    Hdr,
    Watermark,
    Repair,
    Enlarger,
    DecodeTemperature,
    DecodeTint,
    DecodeCurve,
    Couplers,
    Preflash,
    LensCorrection,
    Light,
    Curve,
    Colour,
    Lut,
    Lens,
    // Legacy V1 compatibility keys
    Decode,
    Exposure,
    WhiteBalance,
    FilmEffects,
    PrintEffects,
    ScenePlacement,
}

impl ClipboardGroup {
    /// Exact 19 groups offered on the Copy Settings sheet (`SettingsClipboard.swift:97-106`).
    pub const OFFERED: [Self; 19] = [
        Self::FilmAndPaper,
        Self::FilmExposure,
        Self::Format,
        Self::FilmEdgeAndDateBack,
        Self::Hdr,
        Self::Watermark,
        Self::Repair,
        Self::Enlarger,
        Self::DecodeTemperature,
        Self::DecodeTint,
        Self::DecodeCurve,
        Self::Couplers,
        Self::Preflash,
        Self::LensCorrection,
        Self::Light,
        Self::Curve,
        Self::Colour,
        Self::Lut,
        Self::Lens,
    ];

    /// Ticked by default: all `OFFERED` except `FilmEdgeAndDateBack`, `Hdr`, `Watermark`, `Repair`, and `LensCorrection`.
    pub fn default_selection() -> BTreeSet<Self> {
        Self::OFFERED
            .into_iter()
            .filter(|g| {
                !matches!(
                    g,
                    Self::FilmEdgeAndDateBack
                        | Self::Hdr
                        | Self::Watermark
                        | Self::Repair
                        | Self::LensCorrection
                )
            })
            .collect()
    }
}

// ============================================================================
// 7. Library, Variants, Facets, 256-Step History & LightTable Models
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceKind {
    SpektraCatalog,
    SpektraSession,
    CaptureOneCatalog,
    CaptureOneSession,
    LinkedFolder,
}

impl SourceKind {
    pub const fn is_read_only_capture_one(self) -> bool {
        matches!(self, Self::CaptureOneCatalog | Self::CaptureOneSession)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceSummary {
    pub id: String,
    pub name: String,
    pub path: String,
    pub kind: SourceKind,
    pub image_count: usize,
    pub offline: bool,
    pub read_only: bool,
    pub selected: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollectionKind {
    AllImages,
    RecentImports,
    Trash,
    Capture,
    Selects,
    Output,
    Album,
    Project,
    Group,
    Folder,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CollectionNode {
    pub id: String,
    pub name: String,
    pub kind: CollectionKind,
    pub depth: u32,
    pub count: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColourLabel {
    #[default]
    None,
    Red,
    Orange,
    Yellow,
    Green,
    Blue,
    Pink,
    Purple,
}

impl ColourLabel {
    pub const NAMES: [&'static str; 8] = [
        "none", "red", "orange", "yellow", "green", "blue", "pink", "purple",
    ];
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImageRecord {
    pub id: String,
    pub source_id: String,
    pub variant_index: u32,
    pub file_name: String,
    pub path: String,
    pub rating: u8,
    pub color_label: ColourLabel,
    pub capture_time_iso: Option<String>,
    pub camera_model: Option<String>,
    pub lens_model: Option<String>,
    pub trashed: bool,
    pub offline: bool,
    pub film_stock: String,
    pub paper_stock: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FacetFilter {
    pub text: String,
    pub min_rating: u8,
    pub color_labels: Vec<ColourLabel>,
    pub camera_models: Vec<String>,
    pub lens_models: Vec<String>,
    pub film_stocks: Vec<String>,
}

pub const MAX_HISTORY_STEPS: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HistoryEntry {
    pub id: i64,
    pub image_id: String,
    pub timestamp_ms: i64,
    pub label: String,
    /// `"user"` or `"agent"`.
    pub origin: String,
    pub edit_json: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightTableSize {
    #[default]
    A4,
    A5,
    A6,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightTableItem {
    pub image_id: String,
    pub x: f32,
    pub y: f32,
    pub rotation_deg: f32,
    pub z_order: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LightTableState {
    pub surface_size: LightTableSize,
    pub lamp_on: bool,
    pub items: Vec<LightTableItem>,
}

impl LightTableState {
    pub const MAX_ITEMS: usize = 99;
}

// ============================================================================
// 8. All 16 `AgentTool` Definitions & Strict Validator (`AgentTools.swift`)
// ============================================================================

/// Error returned by CLI / MCP agent validation or execution (`AgentTools.swift:23-34`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum AgentError {
    /// Caller's mistake (unknown tool, bad schema, read-only source, export running) -> exit code `2`.
    #[error("{0}")]
    Refused(String),
    /// Runtime failure (socket unreachable, IO error) -> exit code `1`.
    #[error("{0}")]
    Failed(String),
}

impl AgentError {
    pub const fn is_refusal(&self) -> bool {
        matches!(self, Self::Refused(_))
    }

    pub const fn exit_code(&self) -> i32 {
        if self.is_refusal() { 2 } else { 1 }
    }
}

#[derive(Clone, Debug)]
pub struct AgentToolSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub input_schema: Value,
    pub touches_frames: bool,
}

/// Returns all 16 `AgentTool` contracts verbatim from `AgentTools.swift:64-144`.
pub fn agent_tools() -> Vec<AgentToolSpec> {
    let image_id = json!({
        "type": "string",
        "description": "A picture's id as list_images gives it, \"<source id>/<image id>\"; a bare image id means the selected source."
    });
    let images = json!({
        "type": "array",
        "items": image_id,
        "minItems": 1,
        "maxItems": 500,
        "description": "Picture ids from list_images (1 to 500)."
    });
    let source_id = json!({
        "type": "string",
        "description": "A source id from list_sources; the selected source when left out."
    });
    let colours = ColourLabel::NAMES;

    let mk = |name: &'static str,
              summary: &'static str,
              props: Value,
              req: &[&str],
              touches_frames: bool| AgentToolSpec {
        name,
        summary,
        input_schema: json!({
            "type": "object",
            "properties": props,
            "required": req,
            "additionalProperties": false,
        }),
        touches_frames,
    };

    vec![
        mk(
            "list_sources",
            "The library's sources (SpektraLab-WinRust catalogs and sessions, Capture One catalogs and sessions, linked folders): id, name, kind, status, image count, whether read-only, which one is selected.",
            json!({}),
            &[],
            false,
        ),
        mk(
            "open_source",
            "Select a source in the window, by id, or open one from disk by path: a .spkcatalog, a SpektraLab-WinRust session folder, a .cocatalog, a Capture One session or any folder (linked where it is; nothing is copied).",
            json!({
                "id": { "type": "string", "description": "A source id from list_sources." },
                "path": { "type": "string", "description": "An absolute path to a catalog, a session or a folder." }
            }),
            &[],
            false,
        ),
        mk(
            "create_catalog",
            "Make a new SpektraLab-WinRust catalog, <folder>/<name>.spkcatalog, and select it. Imports into it are referenced where the files are, unless copied.",
            json!({
                "name": { "type": "string", "minLength": 1, "description": "The catalog's name." },
                "folder": { "type": "string", "description": "An absolute path to the folder it is made in." }
            }),
            &["name", "folder"],
            false,
        ),
        mk(
            "create_session",
            "Make a new SpektraLab-WinRust session (a folder with Capture, Selects, Output and Trash) in a folder, and select it. Imports into it are copied into Capture, unless referenced.",
            json!({
                "name": { "type": "string", "minLength": 1, "description": "The session's name." },
                "folder": { "type": "string", "description": "An absolute path to the folder it is made in." }
            }),
            &["name", "folder"],
            false,
        ),
        mk(
            "list_collections",
            "A source's collections, flattened in the window's order (All Images, Recent Imports, Trash, albums, projects, folders) with their depth. Selects that source in the window.",
            json!({ "source": source_id }),
            &[],
            false,
        ),
        mk(
            "list_images",
            "Pictures of a collection (All Images when none is named), filtered and paged: id, file name, path, kind, rating, colour label, capture time, trashed, offline, and the film, paper and develop state SpektraLab-WinRust has for it.",
            json!({
                "source": source_id,
                "collection": { "type": "string", "description": "A collection id from list_collections." },
                "text": { "type": "string", "description": "File name contains." },
                "min_rating": { "type": "integer", "minimum": 0, "maximum": 5, "description": "At least this many stars." },
                "color_labels": {
                    "type": "array",
                    "items": { "type": "string", "enum": colours },
                    "description": "Any of these colour labels (\"none\" is no label)."
                },
                "offset": { "type": "integer", "minimum": 0, "description": "Rows to skip (default 0)." },
                "limit": { "type": "integer", "minimum": 1, "maximum": 500, "description": "Rows to return (default 100, at most 500)." }
            }),
            &[],
            false,
        ),
        mk(
            "import_images",
            "Import files into a SpektraLab-WinRust catalog or session. mode \"reference\" leaves them where they are, \"copy\" copies them in.",
            json!({
                "paths": {
                    "type": "array",
                    "items": { "type": "string" },
                    "minItems": 1,
                    "maxItems": 2000,
                    "description": "Absolute paths of picture files or folders."
                },
                "source": source_id,
                "mode": { "type": "string", "enum": ["copy", "reference"], "description": "Copy in, or reference where they are." }
            }),
            &["paths"],
            false,
        ),
        mk(
            "trash_images",
            "Move pictures to their source's Trash collection (Capture One's are read-only). No file is moved or deleted.",
            json!({ "images": images }),
            &["images"],
            false,
        ),
        mk(
            "restore_images",
            "Take pictures out of their source's Trash collection, back where they were.",
            json!({ "images": images }),
            &["images"],
            false,
        ),
        mk(
            "set_rating",
            "Set the star rating, 0 to 5. null hands a Capture One picture back to Capture One's own rating.",
            json!({
                "images": images,
                "rating": { "type": ["integer", "null"], "minimum": 0, "maximum": 5, "description": "0 to 5 stars, or null." }
            }),
            &["images", "rating"],
            false,
        ),
        mk(
            "set_color_label",
            "Set the colour label. \"none\" is no label; null hands a Capture One picture back to Capture One's own label.",
            json!({
                "images": images,
                "color": {
                    "type": ["string", "null"],
                    "enum": ["none", "red", "orange", "yellow", "green", "blue", "pink", "purple", null],
                    "description": "none, red, orange, yellow, green, blue, pink or purple; or null."
                }
            }),
            &["images", "color"],
            false,
        ),
        mk(
            "list_recipes",
            "The export recipes, by name, in the order Export lists them; the first is export_images' default.",
            json!({}),
            &[],
            false,
        ),
        mk(
            "export_images",
            "Export pictures as developed in SpektraLab-WinRust, each rendered again from its original with a saved recipe, into a folder.",
            json!({
                "images": images,
                "recipe": { "type": "string", "description": "A recipe name from list_recipes." },
                "folder": { "type": "string", "description": "An absolute path of the folder the files go into." }
            }),
            &["images", "folder"],
            true,
        ),
        mk(
            "list_stocks",
            "The films and papers by id (kind, positive, monochrome), and the Digital Intermediate.",
            json!({}),
            &[],
            false,
        ),
        mk(
            "get_develop",
            "A picture's develop settings in SpektraLab-WinRust: film, paper, Digital Intermediate, Film Exposure, develop state.",
            json!({ "image": image_id }),
            &["image"],
            false,
        ),
        mk(
            "set_develop",
            "Change a picture's film, paper, Digital Intermediate or Film Exposure, and develop its preview again.",
            json!({
                "image": image_id,
                "film": { "type": "string", "description": "A film id from list_stocks." },
                "paper": { "type": "string", "description": "A paper id from list_stocks." },
                "digital_intermediate": { "type": "boolean", "description": "true: scan the negative as a Digital Intermediate instead of printing it." },
                "film_exposure_ev": { "type": "number", "minimum": -8, "maximum": 8, "description": "Film Exposure, stops (-8 to 8)." }
            }),
            &["image"],
            true,
        ),
    ]
}

/// Validates an agent tool call whole against `agent_tools()` (`AgentTools.swift:152-220`).
pub fn validate_agent_call(
    name: &str,
    arguments: Option<&Value>,
) -> Result<Map<String, Value>, AgentError> {
    let tools = agent_tools();
    let tool = tools.iter().find(|t| t.name == name).ok_or_else(|| {
        AgentError::Refused(format!(
            "No tool named {name}. `SpektraLab-WinRust cli tools` lists them."
        ))
    })?;

    let args: Map<String, Value> = match arguments {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(o)) => o.clone(),
        _ => {
            return Err(AgentError::Refused(format!(
                "{name}'s arguments must be a JSON object."
            )));
        }
    };

    let props = tool.input_schema["properties"]
        .as_object()
        .expect("properties object");
    let mut sorted_keys: Vec<&String> = args.keys().collect();
    sorted_keys.sort();
    for k in &sorted_keys {
        if !props.contains_key(*k) {
            return Err(AgentError::Refused(format!("{name} takes no argument {k}.")));
        }
    }

    if let Some(req_arr) = tool.input_schema["required"].as_array() {
        for r in req_arr {
            if let Some(req_key) = r.as_str() {
                if !args.contains_key(req_key) {
                    return Err(AgentError::Refused(format!("{name} needs {req_key}.")));
                }
            }
        }
    }

    for k in sorted_keys {
        let v = &args[k];
        let prop_schema = &props[k];
        if let Some(problem) = check_json_schema(v, prop_schema) {
            return Err(AgentError::Refused(format!("{name}: {k} {problem}.")));
        }
    }

    Ok(args)
}

fn check_json_schema(value: &Value, schema: &Value) -> Option<String> {
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(s)) => vec![s.as_str()],
        Some(Value::Array(arr)) => arr.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if !types.is_empty() && !types.iter().any(|t| matches_json_type(value, t)) {
        fn type_word(t: &str) -> &str {
            match t {
                "string" => "a string",
                "integer" => "an integer",
                "number" => "a number",
                "boolean" => "true or false",
                "array" => "a list",
                "object" => "an object",
                "null" => "null",
                other => other,
            }
        }
        let joined: Vec<&str> = types.into_iter().map(type_word).collect();
        return Some(format!("must be {}", joined.join(" or ")));
    }
    if let Some(Value::Array(allowed)) = schema.get("enum") {
        if !allowed.contains(value) {
            let labels: Vec<String> = allowed
                .iter()
                .map(|a| {
                    if a.is_null() {
                        "null".to_owned()
                    } else {
                        a.to_string()
                    }
                })
                .collect();
            return Some(format!("must be one of {}", labels.join(", ")));
        }
    }
    if let Some(d) = value.as_f64() {
        if let Some(lo) = schema.get("minimum").and_then(Value::as_f64) {
            if d < lo {
                return Some(format!("must be at least {}", fmt_schema_num(lo)));
            }
        }
        if let Some(hi) = schema.get("maximum").and_then(Value::as_f64) {
            if d > hi {
                return Some(format!("must be at most {}", fmt_schema_num(hi)));
            }
        }
    }
    if let Some(s) = value.as_str() {
        if let Some(least) = schema.get("minLength").and_then(Value::as_u64) {
            if s.trim().chars().count() < least as usize {
                return Some("must not be empty".to_owned());
            }
        }
    }
    if let Some(items) = value.as_array() {
        if let Some(least) = schema.get("minItems").and_then(Value::as_u64) {
            if items.len() < least as usize {
                return Some(format!(
                    "needs at least {least} item{}",
                    if least == 1 { "" } else { "s" }
                ));
            }
        }
        if let Some(most) = schema.get("maxItems").and_then(Value::as_u64) {
            if items.len() > most as usize {
                return Some(format!("takes at most {most} items"));
            }
        }
        if let Some(item_schema) = schema.get("items") {
            for (i, item) in items.iter().enumerate() {
                if let Some(problem) = check_json_schema(item, item_schema) {
                    return Some(format!("[{i}] {problem}"));
                }
            }
        }
    }
    None
}

fn matches_json_type(value: &Value, ty: &str) -> bool {
    match (ty, value) {
        ("null", Value::Null)
        | ("boolean", Value::Bool(_))
        | ("string", Value::String(_))
        | ("array", Value::Array(_))
        | ("object", Value::Object(_))
        | ("number", Value::Number(_)) => true,
        ("integer", Value::Number(n)) => n
            .as_f64()
            .is_some_and(|d| d.fract() == 0.0 && d.abs() < 1e15),
        _ => false,
    }
}

fn fmt_schema_num(d: f64) -> String {
    if d.fract() == 0.0 {
        format!("{}", d as i64)
    } else {
        format!("{d}")
    }
}
