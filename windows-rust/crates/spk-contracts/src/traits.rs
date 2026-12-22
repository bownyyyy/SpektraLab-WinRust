//! Zero-copy GPU and storage service traits shared across all 6 workspace crates.

use std::path::PathBuf;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu::CommandEncoder;

use crate::gpu_types::{GpuContext, GpuImageHandle, InvalidationKind, RenderTier};
use crate::model::{
    CollectionNode, ConvexQuad, CubeLutData, DecodeSettings, ExportRecipe, FacetFilter, FrameEdit,
    HistoryEntry, ImageRecord, Layer2Params, PrintLayout, RepairItem, SourceSummary,
    WatermarkPlacement,
};
use crate::SpkError;

pub type SessionId = Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ColorSpaceTarget {
    DisplayP3,
    SRgb,
    AdobeRgb1998,
    ProPhotoRgb,
}

impl ColorSpaceTarget {
    pub const fn engine_name(self) -> &'static str {
        match self {
            Self::DisplayP3 => "Display P3",
            Self::SRgb => "sRGB",
            Self::AdobeRgb1998 => "Adobe RGB (1998)",
            Self::ProPhotoRgb => "ProPhoto RGB",
        }
    }
}

/// GPU-ready output transform uniform + `C_max` cusp table data (`OutputTransform.swift`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutputTransformSetup {
    pub matrix_3x3: [f32; 9],
    pub cam16_m2x: [f32; 9],
    pub cam16_m2r: [f32; 9],
    pub cam16_k: [f32; 22],
    pub source_cctf_mode: u32,
    pub target_cctf_mode: u32,
    pub cam16_active: bool,
    pub cam16_lightness: bool,
    pub cmax_rows: u32,
    pub cmax_cols: u32,
    pub cmax_table: Vec<f32>,
}

/// Normalized `uint16` pre-film scene mask plane + exposure/WB deltas (`spk_set_scene_layers`).
#[derive(Clone, Debug)]
pub struct SceneMaskPlane {
    pub width: u32,
    pub height: u32,
    pub mask_u16: Vec<u16>,
    pub exposure_ev: f32,
    pub temperature: f32,
    pub tint: f32,
    pub opacity: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LatitudeRequest {
    pub highlight_pullback: f32,
    pub shadow_pullback: f32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LatitudeReply {
    pub bins_256: Vec<f32>,
    pub medium_low_ev: f32,
    pub medium_high_ev: f32,
    pub highlight_knee: f32,
    pub highlight_room: f32,
    pub shadow_knee: f32,
    pub shadow_room: f32,
}

/// Per-session film+print HDR shoulder curve (`HDRSessionCurve` / `HDRRendition`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct HdrSessionCurve {
    pub lo_log2: f32,
    pub hi_log2: f32,
    pub top_log2: f32,
    pub kappa: f32,
    pub rho_max: f32,
    pub tau: f32,
    pub grain_sigma_px: f32,
    pub ks_256: Vec<f32>,
    pub slope_256: Vec<f32>,
}

/// Worker 1 (`spk-engine`): 81-wavelength spectral setup & Layer 1 `wgpu` darkroom compute engine.
pub trait DarkroomEngine: Send + Sync {
    fn open_device_frame(
        &self,
        gpu: &GpuContext,
        source: &GpuImageHandle,
        wire_json: &str,
    ) -> Result<SessionId, SpkError>;

    fn set_params_delta(
        &self,
        session: SessionId,
        delta_json: &str,
    ) -> Result<InvalidationKind, SpkError>;

    fn set_scene_layers(
        &self,
        session: SessionId,
        stamp: &str,
        layers: &[SceneMaskPlane],
    ) -> Result<(), SpkError>;

    fn render(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError>;

    fn reprint(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError>;

    fn preview_stock_lut(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        print_stock: &str,
        max_edge: u32,
    ) -> Result<GpuImageHandle, SpkError>;

    fn output_transform_setup(
        &self,
        src_space: &str,
        dst_space: &str,
        lightness_active: bool,
    ) -> Result<OutputTransformSetup, SpkError>;

    fn scene_latitude(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        req: &LatitudeRequest,
    ) -> Result<LatitudeReply, SpkError>;

    fn session_hdr_curve(
        &self,
        session: SessionId,
        peak_ev: f32,
    ) -> Result<HdrSessionCurve, SpkError>;

    fn release_session(&self, session: SessionId);
    fn cancel(&self, session: SessionId);
    fn trim_pool(&self, keep_bytes: u64) -> u64;
}

#[derive(Clone, Debug)]
pub struct DecodeRequest {
    pub path: PathBuf,
    pub max_long_edge: Option<u32>,
    pub decode: DecodeSettings,
    pub prefer_system_wic: bool,
}

#[derive(Clone, Debug)]
pub struct DecodedSourceGpu {
    pub linear_prophoto: GpuImageHandle,
    pub native_width: u32,
    pub native_height: u32,
    pub is_raw: bool,
    pub as_shot_temp_k: f32,
    pub as_shot_tint: f32,
}

#[derive(Clone, Debug)]
pub struct ExportJob {
    pub source_path: PathBuf,
    pub developed_working: GpuImageHandle,
    pub edit: FrameEdit,
    pub recipe: ExportRecipe,
    pub print_layout: Option<PrintLayout>,
    pub destination_folder: PathBuf,
    pub hdr_curve: Option<HdrSessionCurve>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportOutcome {
    pub written_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub bytes: u64,
}

/// Worker 2 (`spk-io`): Dual RAW decoding, GPU demosaic, `.lcp` lens correction, `OutputTransform`, and atomic Export.
pub trait RawIoService: Send + Sync {
    fn decode_to_gpu(
        &self,
        gpu: &GpuContext,
        req: &DecodeRequest,
    ) -> Result<DecodedSourceGpu, SpkError>;

    fn apply_output_transform(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        working_prophoto: &GpuImageHandle,
        target: ColorSpaceTarget,
    ) -> Result<GpuImageHandle, SpkError>;

    fn export_frame(&self, gpu: &GpuContext, job: &ExportJob) -> Result<ExportOutcome, SpkError>;
}

#[derive(Clone, Debug)]
pub struct BakedMaskGpu {
    pub mask_texture: GpuImageHandle,
    pub opacity: f32,
    pub deltas: Layer2Params,
}

#[derive(Clone, Debug)]
pub struct HdrDisplayConfig {
    pub curve: HdrSessionCurve,
    pub display_headroom_stops: f32,
    pub peak_stops: f32,
}

#[derive(Clone, Debug)]
pub struct ViewportOutputGpu {
    pub image: GpuImageHandle,
    pub histogram_rgb_luma_256x4: Vec<u32>,
}

/// Worker 3 (`spk-grading`): Pre-film Poisson repair, Layer 2 real-time grading, masks, `HDRRendition`, `.spkfull`, and `RenderQueue`.
pub trait GradingPipeline: Send + Sync {
    fn render_pre_film_passes(
        &self,
        gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        repairs: &[RepairItem],
        crop_quad: Option<ConvexQuad>,
        base_marks: &[WatermarkPlacement],
    ) -> Result<GpuImageHandle, SpkError>;

    fn render_layer2_viewport(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        display_p3_input: &GpuImageHandle,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr: Option<&HdrDisplayConfig>,
    ) -> Result<ViewportOutputGpu, SpkError>;
}

/// Source sRGB 8-bit uncut rendition (`<= 4096 px`) passed to [`MaskDetector`] (`SubjectFinder.swift`).
#[derive(Clone, Debug)]
pub struct SourceRendition {
    pub frame_id: Uuid,
    pub width: u32,
    pub height: u32,
    pub srgb8_rgba: Vec<u8>,
    pub geometry_word: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FoundMaskBitmap {
    pub width: u32,
    pub height: u32,
    pub alpha_u8: Vec<u8>,
    pub detector_revision: String,
    pub instance_index: Option<usize>,
}

#[derive(Clone, Debug, thiserror::Error)]
pub enum MaskDetectorError {
    #[error("Mask detection is not available on this device")]
    Unavailable,
    #[error("Mask detection dropped for superseded frame")]
    Dropped,
    #[error("Mask detection failed: {0}")]
    Failed(String),
}

/// Zero-DLL pure-Rust subject & person instance detector (`SubjectFinder.swift` parity; no C++ `ort`).
pub trait MaskDetector: Send + Sync {
    fn find_subject(&self, source: &SourceRendition) -> Result<FoundMaskBitmap, MaskDetectorError>;
    fn find_all_people(&self, source: &SourceRendition) -> Result<FoundMaskBitmap, MaskDetectorError>;
    fn find_person_instances(&self, source: &SourceRendition) -> Result<Vec<FoundMaskBitmap>, MaskDetectorError>;
}

/// Worker 4 (`spk-storage`): SQLite catalogs, sessions, Capture One reader, 256-step history, and Named-Pipe Agent server.
pub trait StorageService: Send + Sync {
    fn list_sources(&self) -> Result<Vec<SourceSummary>, SpkError>;
    fn list_collections(&self, source_id: Option<&str>) -> Result<Vec<CollectionNode>, SpkError>;
    fn query_images(
        &self,
        source_id: Option<&str>,
        collection_id: Option<&str>,
        filter: &FacetFilter,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<ImageRecord>, SpkError>;
    fn load_frame_edit(&self, image_id: &str) -> Result<FrameEdit, SpkError>;
    fn save_frame_edit(&self, image_id: &str, edit: &FrameEdit, history_label: &str, origin: &str) -> Result<(), SpkError>;
    fn list_history(&self, image_id: &str) -> Result<Vec<HistoryEntry>, SpkError>;
}
