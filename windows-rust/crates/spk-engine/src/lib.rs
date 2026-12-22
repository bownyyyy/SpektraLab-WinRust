//! `spk-engine` (Worker 1) — 81-wavelength spectral setup math, `"SPKR"` v1 constants loader,
//! negative/print cache, unlocked Windows Film Edge & Date Back rasterizer, and Layer 1 `wgpu`
//! Direct3D 12 darkroom compute pipeline.

pub mod checkpoint;
pub mod edge_raster;
pub mod overscan;
pub mod pipeline;
pub mod pool;
pub mod setup;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;
use serde_json::{Map, Value};
use uuid::Uuid;

use spk_contracts::blob::SpkrBlob;
use spk_contracts::gpu_types::{GpuContext, GpuImageHandle, InvalidationKind, RenderTier};
use spk_contracts::traits::{
    DarkroomEngine, HdrSessionCurve, LatitudeReply, LatitudeRequest, OutputTransformSetup,
    SceneMaskPlane, SessionId,
};
use spk_contracts::wire::{classify_wire_delta, validate_wire_delta};
use spk_contracts::{AssetLocator, SpkError};

use crate::checkpoint::{CheckpointInfo, DiskCheckpoint};
use crate::pipeline::{
    probe_medium, sample_scene_stops, upload_scene_layers, BuiltPipeline, ExposureEvs, GpuBackend,
    PipelineTap, UploadedSceneLayerSet,
};
use crate::pool::{ImagePlane, PooledBuffer};
use crate::setup::cache::SetupCache;
use crate::setup::cam16::build_output_transform_setup;
use crate::setup::colour::Colour;
use crate::setup::di_minilab::PrintLutLibrary;
use crate::setup::latitude_hdr::{
    build_hdr_session_curve, compute_latitude_reply, Medium,
};
use crate::setup::params::{
    apply_product_defaults, apply_wire_delta, digest, init_params, Params,
};
use crate::setup::printing::{
    load_neutral_print_filters, load_paper_grades,
};
use crate::setup::profile::load_profile;

// ===========================================================================
// Slice 0 Stub (kept intact for downstream compatibility)
// ===========================================================================

#[derive(Debug, Default)]
pub struct StubDarkroomEngine {
    sessions: Mutex<HashMap<SessionId, GpuImageHandle>>,
}

impl StubDarkroomEngine {
    pub fn new() -> Self {
        Self::default()
    }
}

impl DarkroomEngine for StubDarkroomEngine {
    fn open_device_frame(
        &self,
        _gpu: &GpuContext,
        source: &GpuImageHandle,
        wire_json: &str,
    ) -> Result<SessionId, SpkError> {
        let map: Map<String, Value> = serde_json::from_str(wire_json)
            .map_err(|e| SpkError::InvalidParam(format!("Invalid open wire JSON: {e}")))?;
        validate_wire_delta(&map, true)?;
        let id = Uuid::new_v4();
        self.sessions.lock().insert(id, source.clone());
        Ok(id)
    }

    fn set_params_delta(
        &self,
        session: SessionId,
        delta_json: &str,
    ) -> Result<InvalidationKind, SpkError> {
        if !self.sessions.lock().contains_key(&session) {
            return Err(SpkError::InvalidParam(format!("Unknown session {session}")));
        }
        let delta: Map<String, Value> = serde_json::from_str(delta_json)
            .map_err(|e| SpkError::InvalidParam(format!("Invalid delta JSON: {e}")))?;
        validate_wire_delta(&delta, false)?;
        Ok(classify_wire_delta(&delta))
    }

    fn set_scene_layers(
        &self,
        session: SessionId,
        _stamp: &str,
        _layers: &[SceneMaskPlane],
    ) -> Result<(), SpkError> {
        if !self.sessions.lock().contains_key(&session) {
            return Err(SpkError::InvalidParam(format!("Unknown session {session}")));
        }
        Ok(())
    }

    fn render(
        &self,
        _gpu: &GpuContext,
        session: SessionId,
        _tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError> {
        self.sessions
            .lock()
            .get(&session)
            .cloned()
            .ok_or_else(|| SpkError::InvalidParam(format!("Unknown session {session}")))
    }

    fn reprint(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError> {
        self.render(gpu, session, tier)
    }

    fn preview_stock_lut(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        _print_stock: &str,
        _max_edge: u32,
    ) -> Result<GpuImageHandle, SpkError> {
        self.render(gpu, session, RenderTier::Live)
    }

    fn output_transform_setup(
        &self,
        _src_space: &str,
        _dst_space: &str,
        lightness_active: bool,
    ) -> Result<OutputTransformSetup, SpkError> {
        Ok(OutputTransformSetup {
            matrix_3x3: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam16_m2x: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam16_m2r: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            cam16_k: [0.0; 22],
            source_cctf_mode: 0,
            target_cctf_mode: 0,
            cam16_active: false,
            cam16_lightness: lightness_active,
            cmax_rows: 1,
            cmax_cols: 1,
            cmax_table: vec![1.0],
        })
    }

    fn scene_latitude(
        &self,
        _gpu: &GpuContext,
        _session: SessionId,
        _req: &LatitudeRequest,
    ) -> Result<LatitudeReply, SpkError> {
        Ok(LatitudeReply {
            bins_256: vec![0.0; 256],
            ..LatitudeReply::default()
        })
    }

    fn session_hdr_curve(
        &self,
        _session: SessionId,
        peak_ev: f32,
    ) -> Result<HdrSessionCurve, SpkError> {
        Ok(HdrSessionCurve {
            top_log2: peak_ev,
            ks_256: vec![1.0; 256],
            slope_256: vec![1.0; 256],
            ..HdrSessionCurve::default()
        })
    }

    fn release_session(&self, session: SessionId) {
        self.sessions.lock().remove(&session);
    }

    fn cancel(&self, _session: SessionId) {}

    fn trim_pool(&self, _keep_bytes: u64) -> u64 {
        0
    }
}

// ===========================================================================
// Production Layer 1 Darkroom Engine (`SpkDarkroomEngine`)
// ===========================================================================

const METER_LONG_EDGE: u32 = 1600;
const MAX_FRAME_PIXELS: u64 = 14204 * 10652; // 151.3 MP (Phase One IQ4 150)

struct TierState {
    image: Option<ImagePlane>,
    image_long_edge: u32,
    lensed: Option<ImagePlane>,
    lens_key: String,
    negative: Option<ImagePlane>,
    spare: Option<ImagePlane>,
    applied_ev: Option<f64>,
    overscan_layout: overscan::OverscanLayout,
    source_long_edge: u32,
    pixel_size_um: f64,
}

impl Default for TierState {
    fn default() -> Self {
        Self {
            image: None,
            image_long_edge: 0,
            lensed: None,
            lens_key: String::new(),
            negative: None,
            spare: None,
            applied_ev: None,
            overscan_layout: overscan::OverscanLayout::default(),
            source_long_edge: 0,
            pixel_size_um: 0.0,
        }
    }
}

impl TierState {
    fn retire_negative(&mut self) {
        if let Some(neg) = self.negative.take() {
            self.spare = Some(neg);
        }
    }
}

struct SessionState {
    id_str: String,
    device_key: usize,
    last_gpu: GpuContext,
    source: ImagePlane,
    product_defaults: bool,
    applied_wire: Map<String, Value>,
    params: Params,
    pipeline: Option<BuiltPipeline>,
    pipeline_dirty: bool,
    tiers: HashMap<RenderTier, TierState>,
    meter_valid: bool,
    meter_key: String,
    meter_evs: ExposureEvs,
    pending_scene_layers: Option<(String, Vec<SceneMaskPlane>)>,
    uploaded_scene_layers: Option<UploadedSceneLayerSet>,
    scene_layers_epoch: u64,
    cached_medium: Option<(String, Medium)>,
    cached_scene_stats: Option<(String, Vec<f64>)>,
    checkpoint_after_grain_edit: bool,
    cancelled: Arc<AtomicBool>,
}

impl Drop for SessionState {
    fn drop(&mut self) {
        DiskCheckpoint::shared().release(&self.id_str);
    }
}

// Cancellation is signalled by the UI thread. It must never acquire the
// per-session mutex that a worker holds while encoding or waiting for GPU work.
struct SessionEntry {
    state: Arc<Mutex<SessionState>>,
    cancelled: Arc<AtomicBool>,
}

impl SessionState {
    fn check_cancelled(&self) -> Result<(), SpkError> {
        if self.cancelled.swap(false, Ordering::AcqRel) {
            Err(SpkError::Cancelled)
        } else {
            Ok(())
        }
    }
}

pub struct SpkDarkroomEngine {
    locator: AssetLocator,
    blob: SpkrBlob,
    colour: Colour,
    setup_cache: SetupCache,
    print_luts: PrintLutLibrary,
    neutral_filters: Value,
    paper_grades: Value,
    backends: Mutex<HashMap<usize, Arc<GpuBackend>>>,
    print_lut_gpu: Mutex<HashMap<(usize, String), PooledBuffer>>,
    sessions: Mutex<HashMap<SessionId, SessionEntry>>,
}

impl std::fmt::Debug for SpkDarkroomEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpkDarkroomEngine")
            .field("blob_entries", &self.blob.entry_count())
            .field("sessions", &self.sessions.lock().len())
            .finish()
    }
}

impl SpkDarkroomEngine {
    pub fn new(locator: AssetLocator) -> Result<Self, SpkError> {
        let blob_path = locator
            .spektralab_assets_dir()
            .join("spektralab_constants.bin.zst");
        let blob = SpkrBlob::open_file(&blob_path)?;
        let colour = Colour::from_blob(&blob)?;
        let setup_cache = SetupCache::new(locator.clone())?;
        let print_luts = PrintLutLibrary::open(&locator)?;
        let neutral_filters = load_neutral_print_filters(&locator)?;
        let paper_grades = load_paper_grades(&locator)?;

        Ok(Self {
            locator,
            blob,
            colour,
            setup_cache,
            print_luts,
            neutral_filters,
            paper_grades,
            backends: Mutex::new(HashMap::new()),
            print_lut_gpu: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
        })
    }

    pub fn locator(&self) -> &AssetLocator {
        &self.locator
    }

    pub fn blob(&self) -> &SpkrBlob {
        &self.blob
    }

    pub fn colour(&self) -> &Colour {
        &self.colour
    }

    pub fn setup_cache(&self) -> &SetupCache {
        &self.setup_cache
    }

    pub fn print_luts(&self) -> &PrintLutLibrary {
        &self.print_luts
    }

    pub fn neutral_filters(&self) -> &Value {
        &self.neutral_filters
    }

    pub fn paper_grades(&self) -> &Value {
        &self.paper_grades
    }

    pub fn backend_for(&self, gpu: &GpuContext) -> Result<Arc<GpuBackend>, SpkError> {
        let key = Arc::as_ptr(&gpu.device) as usize;
        if let Some(b) = self.backends.lock().get(&key).cloned() {
            return Ok(b);
        }
        let created = GpuBackend::new(gpu)?;
        let mut guard = self.backends.lock();
        Ok(guard.entry(key).or_insert_with(|| Arc::clone(&created)).clone())
    }

    pub fn backend_math_mode(&self, gpu: &GpuContext) -> Result<String, SpkError> {
        Ok(self.backend_for(gpu)?.math_mode().to_owned())
    }

    /// Direct `f32x3` GPU plane simulation helper used for exact numerical parity verification
    /// (`PipelineTap::LogEFilm`, `PipelineTap::CmyFilm`, `PipelineTap::PrintRgb`).
    pub fn simulate_f32_plane(
        &self,
        gpu: &GpuContext,
        height: u32,
        width: u32,
        rgb_in: &[f32],
        params: Params,
        tap: PipelineTap,
        reference_optical: bool,
    ) -> Result<Vec<f32>, SpkError> {
        if rgb_in.len() != (height as usize) * (width as usize) * 3 {
            return Err(SpkError::InvalidParam(format!(
                "simulate_f32_plane expected {} floats, got {}",
                (height as usize) * (width as usize) * 3,
                rgb_in.len()
            )));
        }
        let backend = self.backend_for(gpu)?;
        let src_plane = ImagePlane {
            h: height,
            w: width,
            c: 3,
            buf: backend.pool.upload_f32(rgb_in, "spk-sim-src"),
        };
        let mut pipe = BuiltPipeline::build(
            &backend,
            &self.locator,
            &self.blob,
            &self.colour,
            &self.setup_cache,
            params,
            reference_optical,
        )?;
        let lensed = pipe.lens_source(&backend, gpu, &src_plane)?;
        pipe.set_source_long_edge(lensed.h.max(lensed.w), lensed.h.max(lensed.w));

        if tap == PipelineTap::LogEFilm {
            let log_e = pipe.run_film(
                &backend,
                gpu,
                &self.blob,
                &self.colour,
                &lensed,
                None,
                None,
                PipelineTap::LogEFilm,
            )?;
            return backend.read_plane(gpu, &log_e);
        }

        let cmy = pipe.run_film(
            &backend,
            gpu,
            &self.blob,
            &self.colour,
            &lensed,
            None,
            None,
            PipelineTap::CmyFilm,
        )?;
        if tap == PipelineTap::CmyFilm {
            return backend.read_plane(gpu, &cmy);
        }

        let out_plane =
            pipe.run_print_to_plane(&backend, gpu, &self.blob, &self.colour, &cmy)?;
        backend.read_plane(gpu, &out_plane)
    }

    fn get_session(&self, id: SessionId) -> Result<Arc<Mutex<SessionState>>, SpkError> {
        self.sessions
            .lock()
            .get(&id)
            .map(|entry| Arc::clone(&entry.state))
            .ok_or_else(|| SpkError::InvalidParam(format!("Unknown darkroom session {id}")))
    }

    fn build_params_from_wire(
        &self,
        wire_map: &Map<String, Value>,
        product_defaults: bool,
    ) -> Result<Params, SpkError> {
        let film_stock = wire_map
            .get("film_stock")
            .and_then(Value::as_str)
            .unwrap_or("kodak_portra_400");
        let print_stock = wire_map
            .get("print_stock")
            .and_then(Value::as_str)
            .unwrap_or("kodak_portra_endura");
        let film = load_profile(&self.locator, film_stock)?;
        let print = load_profile(&self.locator, print_stock)?;
        if film.info.stage != "filming" {
            return Err(SpkError::InvalidParam(format!(
                "profile '{film_stock}' is not a filming stock"
            )));
        }
        if print.info.stage != "printing" {
            return Err(SpkError::InvalidParam(format!(
                "profile '{print_stock}' is not a printing stock"
            )));
        }
        let mut params = init_params(&self.locator, film_stock, print_stock, &self.neutral_filters)?;
        apply_product_defaults(&mut params, product_defaults);
        if wire_touches_neutral_filters(wire_map) {
            sync_neutral_filters_from_wire(&mut params.enlarger, wire_map);
        }
        apply_wire_delta(&mut params, wire_map);
        digest(&mut params, &self.neutral_filters);
        Ok(params)
    }

    fn tier_target_long_edge(params: &Params, tier: RenderTier) -> u32 {
        match tier {
            RenderTier::Full => 0,
            RenderTier::Preview => 3400,
            RenderTier::Live => {
                if params.io.preview_long_edge > 0 {
                    params.io.preview_long_edge as u32
                } else {
                    1600
                }
            }
        }
    }

    fn meter_key_for(p: &Params) -> String {
        let g = &p.io.geometry;
        format!(
            "{}|{}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{}|{}|{}",
            p.io.input_color_space,
            p.io.input_cctf_decoding,
            g.crop_x,
            g.crop_y,
            g.crop_w,
            g.crop_h,
            g.rotation_deg,
            g.quarter_turns,
            g.flip_h,
            g.flip_v
        )
    }

    fn lens_key_for(p: &Params, long_edge: u32) -> String {
        let mut h = KeyHasher::new();
        h.u32(long_edge);
        h.str(&p.io.input_color_space);
        h.bool(p.io.input_cctf_decoding);
        let pitch_mm = if p.film_render.overscan.active {
            overscan::overscan_gate_long_mm(p)
        } else {
            p.camera.film_format_mm
        };
        h.f64(pitch_mm);
        hash_diffusion_filter(&mut h, &p.camera.diffusion_filter);
        hash_lens_aberrations(&mut h, &p.camera.lens_aberrations);
        h.f64(p.film_render.halation.boost_ev);
        h.f64(p.film_render.halation.boost_range);
        h.f64(p.film_render.halation.protect_ev);
        h.f64(p.camera.exposure_compensation_ev);
        format!("lens:{long_edge}:{}", h.finish_hex())
    }

    fn medium_key_for(p: &Params) -> String {
        let mut h = KeyHasher::new();
        h.str(&p.film.info.stock);
        h.str(&p.film.info.base_stock);
        h.str(&p.print.info.stock);
        h.str(&p.print.info.base_stock);
        h.f64(p.film_render.density_curve_gamma);
        hash_dir_couplers(&mut h, &p.film_render.dir_couplers);
        h.str(&p.camera.filter);
        h.f64_slice(&p.camera.filter_uv);
        h.f64_slice(&p.camera.filter_ir);
        let e = &p.enlarger;
        h.str(&e.illuminant);
        h.f64(e.print_exposure);
        h.bool(e.print_exposure_compensation);
        h.bool(e.normalize_print_exposure);
        h.f64(e.y_filter_shift);
        h.f64(e.m_filter_shift);
        h.f64(e.filter_shift_scale);
        h.f64(e.c_filter_neutral);
        h.f64(e.m_filter_neutral);
        h.f64(e.y_filter_neutral);
        h.f64(e.preflash_exposure);
        h.f64(e.preflash_y_filter_shift);
        h.f64(e.preflash_m_filter_shift);
        let pm = &p.print_render.density_curves_morph;
        h.bool(pm.active);
        h.f64(pm.gamma_factor);
        h.f64(pm.gamma_factor_fast);
        h.f64(pm.gamma_factor_slow);
        h.f64(pm.gamma_factor_red);
        h.f64(pm.gamma_factor_green);
        h.f64(pm.gamma_factor_blue);
        h.f64(pm.developer_exhaustion);
        h.bool(p.print_render.edr_enabled);
        h.bool(p.io.scan_film);
        h.bool(p.io.digital_intermediate);
        h.bool(p.io.digital_intermediate_blue_compensation);
        h.f64(p.io.scan_hdr_headroom);
        h.bool(p.io.scan_hdr_stretch);
        h.f64(p.io.scan_hdr_output_scale);
        h.bool(p.scanner.white_correction);
        h.bool(p.scanner.black_correction);
        h.f64(p.scanner.white_level);
        h.f64(p.scanner.black_level);
        h.bool(p.settings.hanatos.apply_adaptation_window);
        h.bool(p.settings.hanatos.apply_adaptation_surface);
        h.f64(p.settings.hanatos.spectral_gaussian_blur);
        h.bool(p.debug.reference_optical);
        format!("med:{}:{}:{}", p.film.info.stock, p.print.info.stock, h.finish_hex())
    }

    pub(crate) fn pre_grain_key_for(
        p: &Params,
        tier_edge: u32,
        scene_layers_epoch: u64,
    ) -> String {
        let mut h = KeyHasher::new();
        h.u32(tier_edge);
        h.u64(scene_layers_epoch);
        // IO & Geometry:
        h.str(&p.io.input_color_space);
        h.bool(p.io.input_cctf_decoding);
        hash_gamut_compress(&mut h, &p.io.input_gamut_compress);
        let g = &p.io.geometry;
        h.f64(g.crop_x);
        h.f64(g.crop_y);
        h.f64(g.crop_w);
        h.f64(g.crop_h);
        h.f64(g.rotation_deg);
        h.i32(g.quarter_turns);
        h.bool(g.flip_h);
        h.bool(g.flip_v);
        // Slide HDR modifies `film_curves_src` in Stage 1A when scanning positive slide stocks:
        let slide_hdr_stage1a = p.io.scan_film
            && p.film.info.is_positive()
            && (p.io.scan_hdr_stretch || p.io.scan_hdr_headroom > 1.0);
        h.bool(slide_hdr_stage1a);
        if slide_hdr_stage1a {
            h.f64(p.io.scan_hdr_headroom);
            h.bool(p.io.scan_hdr_stretch);
        }
        // Film stock & Hanatos spectral upsampling:
        h.str(&p.film.info.stock);
        h.str(&p.film.info.base_stock);
        h.bool(p.settings.hanatos.apply_adaptation_window);
        h.bool(p.settings.hanatos.apply_adaptation_surface);
        h.f64(p.settings.hanatos.spectral_gaussian_blur);
        h.bool(p.settings.preview_mode);
        // Camera, AE, filters, scene curve/layers/latitude, lens & mist filter:
        let c = &p.camera;
        h.f64(c.exposure_compensation_ev);
        h.bool(c.auto_exposure);
        h.str(&c.auto_exposure_method);
        h.f64(c.film_format_mm);
        h.f64(c.lens_blur_um);
        h.str(&c.filter);
        h.f64_slice(&c.filter_uv);
        h.f64_slice(&c.filter_ir);
        h.str(&c.scene_curve);
        h.str(&c.scene_layers);
        let sl = &c.scene_latitude;
        h.bool(sl.active);
        h.str(&sl.norm);
        h.f64(sl.highlight_knee);
        h.f64(sl.highlight_room);
        h.f64(sl.shadow_knee);
        h.f64(sl.shadow_room);
        h.f64(sl.rolloff);
        h.f64(sl.max_lift);
        h.f64(sl.split);
        h.bool(sl.b_active);
        h.f64(sl.b_highlight_knee);
        h.f64(sl.b_highlight_room);
        h.f64(sl.b_shadow_knee);
        h.f64(sl.b_shadow_room);
        hash_diffusion_filter(&mut h, &c.diffusion_filter);
        hash_lens_aberrations(&mut h, &c.lens_aberrations);
        // Emulsion development, halation, scatter, back-reflection, DIR couplers:
        h.f64(p.film_render.density_curve_gamma);
        let hal = &p.film_render.halation;
        h.bool(hal.active);
        h.bool(hal.antihalation_removed);
        h.bool(hal.back_reflection);
        h.f64(hal.scatter_amount);
        h.f64(hal.scatter_spatial_scale);
        h.f64(hal.halation_amount);
        h.f64(hal.halation_spatial_scale);
        h.f64_slice(&hal.scatter_core_um);
        h.f64_slice(&hal.scatter_tail_um);
        h.f64_slice(&hal.scatter_tail_weight);
        h.f64(hal.boost_ev);
        h.f64(hal.boost_range);
        h.f64(hal.protect_ev);
        h.f64(hal.base_thickness_um);
        h.f64(hal.headroom_ev);
        h.f64(hal.headroom_from_ev);
        h.f64(hal.headroom_to_ev);
        h.f64_slice(&hal.halation_strength);
        h.f64_slice(&hal.halation_first_sigma_um);
        h.u64(hal.halation_n_bounces as u64);
        h.f64(hal.halation_bounce_decay);
        h.bool(hal.halation_renormalize);
        hash_dir_couplers(&mut h, &p.film_render.dir_couplers);
        // Overscan, date back imprint, light leaks:
        let os = &p.film_render.overscan;
        h.bool(os.active);
        h.str(&os.format);
        h.str(&os.mode);
        h.i32(os.camera_seed);
        h.i32(os.frame_seed);
        h.i32(os.frame_number);
        h.f64(os.fog);
        h.f64(os.leaks);
        h.str(&os.edge_text);
        h.f64(os.f_number);
        h.str(&os.gate);
        h.str(&os.holes);
        h.str(&os.carrier);
        h.str(&os.perforation);
        h.f64(os.falloff);
        h.bool(os.pair);
        let di = &p.film_render.date_imprint;
        h.bool(di.active);
        h.str(&di.text);
        h.str(&di.text_b);
        h.str(&di.data_text);
        h.str(&di.data_placement);
        h.str(&di.data_leader);
        h.str(&di.placement);
        h.f64(di.exposure_ev);
        h.str(&di.style);
        h.f64(di.size);
        h.str(&di.corner);
        h.f64(di.inset_x);
        h.f64(di.inset_y);
        let lk = &p.film_render.leak;
        h.str(&lk.kind);
        h.f64(lk.amount);
        h.f64(lk.rate);
        h.f64(lk.front);
        h.i32(lk.seed);
        h.f64(lk.edge);
        // Debug flags affecting Stage 1A:
        h.bool(p.debug.deactivate_spatial_effects);
        h.bool(p.debug.lut_mode);
        h.bool(p.debug.reference_optical);
        format!("ckpt:{tier_edge}:{}:{}", p.film.info.stock, h.finish_hex())
    }

    fn ensure_pipeline(
        &self,
        backend: &GpuBackend,
        sess: &mut SessionState,
    ) -> Result<(), SpkError> {
        if sess.pipeline.is_none() || sess.pipeline_dirty {
            let built = BuiltPipeline::build(
                backend,
                &self.locator,
                &self.blob,
                &self.colour,
                &self.setup_cache,
                sess.params.clone(),
                false,
            )?;
            sess.pipeline = Some(built);
            sess.pipeline_dirty = false;
        }
        if let Some((stamp, raw_layers)) = sess.pending_scene_layers.take() {
            if raw_layers.is_empty() {
                sess.uploaded_scene_layers = None;
            } else {
                let up = upload_scene_layers(
                    backend,
                    &self.colour,
                    &sess.params.io.input_color_space,
                    &stamp,
                    &raw_layers,
                )?;
                sess.uploaded_scene_layers = Some(up);
            }
        }
        Ok(())
    }

    fn ensure_meter_ev(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        sess: &mut SessionState,
    ) -> Result<Option<f64>, SpkError> {
        if !sess.params.camera.auto_exposure {
            return Ok(None);
        }
        let want_key = Self::meter_key_for(&sess.params);
        if !sess.meter_valid || sess.meter_key != want_key {
            let meter_img =
                backend.downscale_tier(gpu, &sess.source, METER_LONG_EDGE, false)?;
            let pipe = sess.pipeline.as_ref().unwrap();
            let lensed = pipe.lens_source(backend, gpu, &meter_img)?;
            let evs = pipe.measure_meter_evs(backend, gpu, &lensed)?;
            sess.meter_evs = evs;
            sess.meter_key = want_key;
            sess.meter_valid = true;
        }
        Ok(Some(
            sess.meter_evs.of(&sess.params.camera.auto_exposure_method),
        ))
    }

    fn ensure_tier_lensed(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        sess: &mut SessionState,
        tier: RenderTier,
    ) -> Result<(ImagePlane, u32), SpkError> {
        let target_edge = Self::tier_target_long_edge(&sess.params, tier);
        let need_rebuild_img = match sess.tiers.get(&tier) {
            Some(ts) => ts.image.is_none() || ts.image_long_edge != target_edge,
            None => true,
        };
        if need_rebuild_img {
            let down = backend.downscale_tier(gpu, &sess.source, target_edge, true)?;
            let ts = sess.tiers.entry(tier).or_default();
            ts.image = Some(down);
            ts.image_long_edge = target_edge;
            ts.lensed = None;
            ts.lens_key.clear();
            ts.retire_negative();
        }
        let img = sess.tiers.get(&tier).unwrap().image.clone().unwrap();
        let img_long = img.h.max(img.w);
        let l_key = Self::lens_key_for(&sess.params, img_long);
        let need_lens = sess
            .tiers
            .get(&tier)
            .map(|ts| ts.lensed.is_none() || ts.lens_key != l_key)
            .unwrap_or(true);
        if need_lens {
            let pipe = sess.pipeline.as_ref().unwrap();
            let lensed = pipe.lens_source(backend, gpu, &img)?;
            let ts = sess.tiers.get_mut(&tier).unwrap();
            ts.lensed = Some(lensed);
            ts.lens_key = l_key;
        }
        let lensed = sess.tiers.get(&tier).unwrap().lensed.clone().unwrap();
        Ok((lensed, img_long))
    }

    fn ensure_negative(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        sess: &mut SessionState,
        tier: RenderTier,
    ) -> Result<ImagePlane, SpkError> {
        sess.check_cancelled()?;
        self.ensure_pipeline(backend, sess)?;
        sess.check_cancelled()?;

        if let Some(ts) = sess.tiers.get(&tier) {
            if let Some(ref neg) = ts.negative {
                let frame_long = sess.source.h.max(sess.source.w);
                let pipe = sess.pipeline.as_mut().unwrap();
                pipe.source_long_edge = ts.source_long_edge;
                pipe.frame_long_edge = frame_long;
                pipe.pixel_size_um = ts.pixel_size_um;
                pipe.overscan_layout = ts.overscan_layout.clone();
                pipe.last_ae_ev = ts.applied_ev;
                return Ok(neg.clone());
            }
        }

        let injected_ev = self.ensure_meter_ev(backend, gpu, sess)?;
        let (lensed, tier_long) = self.ensure_tier_lensed(backend, gpu, sess, tier)?;
        sess.check_cancelled()?;
        let frame_long = sess.source.h.max(sess.source.w);

        let ckpt_key = Self::pre_grain_key_for(&sess.params, tier_long, sess.scene_layers_epoch);
        if sess.checkpoint_after_grain_edit {
            if let Some((plane_f32, info)) =
                DiskCheckpoint::shared().restore(&sess.id_str, &ckpt_key)
            {
                let expected_dims = {
                    let pipe = sess.pipeline.as_mut().unwrap();
                    pipe.frame_long_edge = frame_long;
                    pipe.reconstruct_overscan_layout(
                        &self.blob,
                        &self.colour,
                        lensed.h,
                        lensed.w,
                    )?
                };
                let expected_len = (info.h as usize) * (info.w as usize) * 3;
                if info.h == expected_dims.0
                    && info.w == expected_dims.1
                    && plane_f32.len() == expected_len
                {
                    let restored = backend.alloc_plane(info.h, info.w, 3);
                    gpu.queue.write_buffer(
                        restored.buf.buffer(),
                        0,
                        bytemuck::cast_slice(&plane_f32),
                    );
                    let (grained, sle, p_um, a_ev, os_lay) = {
                        let pipe = sess.pipeline.as_mut().unwrap();
                        pipe.last_ae_ev = info.applied_ev;
                        let g = pipe.apply_grain_only(backend, gpu, &restored)?;
                        (
                            g,
                            pipe.source_long_edge,
                            pipe.pixel_size_um,
                            pipe.last_ae_ev,
                            pipe.overscan_layout.clone(),
                        )
                    };
                    let neg = Self::persist_negative(
                        backend, gpu, sess, tier, &grained, sle, p_um, a_ev, os_lay,
                    );
                    return Ok(neg);
                }
            }
        }

        let save_ckpt = sess.checkpoint_after_grain_edit && sess.params.film_render.grain.active;
        let t0 = Instant::now();
        let neg_computed = if save_ckpt {
            let mut no_grain_params = sess.params.clone();
            no_grain_params.film_render.grain.active = false;
            let mut pre_pipe = BuiltPipeline::build(
                backend,
                &self.locator,
                &self.blob,
                &self.colour,
                &self.setup_cache,
                no_grain_params,
                false,
            )?;
            pre_pipe.set_source_long_edge(tier_long, frame_long);
            let pre_cmy = pre_pipe.run_film(
                backend,
                gpu,
                &self.blob,
                &self.colour,
                &lensed,
                injected_ev,
                sess.uploaded_scene_layers.as_ref(),
                PipelineTap::CmyFilm,
            )?;
            // A checkpoint rejected by the disk budget must never trigger a full
            // GPU readback. Synchronize only eligible prefixes before timing them.
            sess.check_cancelled()?;
            if DiskCheckpoint::fits_budget(pre_cmy.byte_len()) {
                let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
                let prefix_ms = t0.elapsed().as_secs_f64() * 1000.0;
                sess.check_cancelled()?;
                if DiskCheckpoint::worth_readback(prefix_ms) {
                    if let Ok(raw_f32) = backend.read_plane(gpu, &pre_cmy) {
                        DiskCheckpoint::shared().save(
                            &sess.id_str,
                            &ckpt_key,
                            &raw_f32,
                            CheckpointInfo {
                                w: pre_cmy.w,
                                h: pre_cmy.h,
                                applied_ev: pre_pipe.last_ae_ev,
                                prefix_ms,
                            },
                        );
                    }
                }
            }
            let pipe = sess.pipeline.as_mut().unwrap();
            pipe.source_long_edge = pre_pipe.source_long_edge;
            pipe.frame_long_edge = frame_long;
            pipe.pixel_size_um = pre_pipe.pixel_size_um;
            pipe.geometry_in_h = pre_pipe.geometry_in_h;
            pipe.geometry_in_w = pre_pipe.geometry_in_w;
            pipe.overscan_layout = pre_pipe.overscan_layout;
            pipe.last_ae_ev = pre_pipe.last_ae_ev;
            pipe.apply_grain_only(backend, gpu, &pre_cmy)?
        } else {
            let pipe = sess.pipeline.as_mut().unwrap();
            pipe.set_source_long_edge(tier_long, frame_long);
            pipe.run_film(
                backend,
                gpu,
                &self.blob,
                &self.colour,
                &lensed,
                injected_ev,
                sess.uploaded_scene_layers.as_ref(),
                PipelineTap::CmyFilm,
            )?
        };

        sess.check_cancelled()?;
        let (sle, p_um, a_ev, os_lay) = {
            let pipe = sess.pipeline.as_ref().unwrap();
            (
                pipe.source_long_edge,
                pipe.pixel_size_um,
                pipe.last_ae_ev,
                pipe.overscan_layout.clone(),
            )
        };
        let neg = Self::persist_negative(
            backend,
            gpu,
            sess,
            tier,
            &neg_computed,
            sle,
            p_um,
            a_ev,
            os_lay,
        );
        Ok(neg)
    }

    #[allow(clippy::too_many_arguments)]
    fn persist_negative(
        backend: &GpuBackend,
        gpu: &GpuContext,
        sess: &mut SessionState,
        tier: RenderTier,
        computed: &ImagePlane,
        source_long_edge: u32,
        pixel_size_um: f64,
        applied_ev: Option<f64>,
        overscan_layout: overscan::OverscanLayout,
    ) -> ImagePlane {

        let ts = sess.tiers.entry(tier).or_default();
        let dst = match ts.spare.take() {
            Some(sp) if sp.h == computed.h && sp.w == computed.w && sp.c == 3 => sp,
            _ => backend.alloc_persistent_plane(
                computed.h,
                computed.w,
                3,
                "spk-cached-cmy-negative",
            ),
        };
        let mut enc = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-persist-negative"),
            });
        enc.copy_buffer_to_buffer(
            computed.buf.buffer(),
            0,
            dst.buf.buffer(),
            0,
            computed.byte_len(),
        );
        gpu.queue.submit(std::iter::once(enc.finish()));

        ts.source_long_edge = source_long_edge;
        ts.pixel_size_um = pixel_size_um;
        ts.applied_ev = applied_ev;
        ts.overscan_layout = overscan_layout;
        ts.negative = Some(dst.clone());
        dst
    }
}

impl DarkroomEngine for SpkDarkroomEngine {
    fn open_device_frame(
        &self,
        gpu: &GpuContext,
        source: &GpuImageHandle,
        wire_json: &str,
    ) -> Result<SessionId, SpkError> {
        if source.width == 0 || source.height == 0 {
            return Err(SpkError::InvalidParam(
                "open_device_frame: zero-sized source texture".into(),
            ));
        }
        let total_px = (source.width as u64) * (source.height as u64);
        if total_px > MAX_FRAME_PIXELS {
            return Err(SpkError::InvalidParam(format!(
                "open_device_frame: frame {}x{} ({total_px} px) exceeds 151.3 MP limit",
                source.width, source.height
            )));
        }
        let mut map: Map<String, Value> = serde_json::from_str(wire_json)
            .map_err(|e| SpkError::InvalidParam(format!("Invalid open wire JSON: {e}")))?;
        validate_wire_delta(&map, true)?;
        let product_defaults = map
            .remove("product_defaults")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let params = self.build_params_from_wire(&map, product_defaults)?;
        let backend = self.backend_for(gpu)?;
        let source_plane = backend.ingest_texture(gpu, source)?;

        let id = Uuid::new_v4();
        let sess = SessionState {
            id_str: id.to_string(),
            device_key: Arc::as_ptr(&gpu.device) as usize,
            last_gpu: gpu.clone(),
            source: source_plane,
            product_defaults,
            applied_wire: map,
            params,
            pipeline: None,
            pipeline_dirty: true,
            tiers: HashMap::new(),
            meter_valid: false,
            meter_key: String::new(),
            meter_evs: ExposureEvs::default(),
            pending_scene_layers: None,
            uploaded_scene_layers: None,
            scene_layers_epoch: 0,
            cached_medium: None,
            cached_scene_stats: None,
            checkpoint_after_grain_edit: false,
            cancelled: Arc::new(AtomicBool::new(false)),
        };

        let entry = SessionEntry {
            cancelled: Arc::clone(&sess.cancelled),
            state: Arc::new(Mutex::new(sess)),
        };
        self.sessions.lock().insert(id, entry);
        Ok(id)
    }

    fn set_params_delta(
        &self,
        session: SessionId,
        delta_json: &str,
    ) -> Result<InvalidationKind, SpkError> {
        let sess_arc = self.get_session(session)?;
        let delta: Map<String, Value> = serde_json::from_str(delta_json)
            .map_err(|e| SpkError::InvalidParam(format!("Invalid delta JSON: {e}")))?;
        validate_wire_delta(&delta, false)?;
        if delta.is_empty() {
            return Ok(InvalidationKind::LiveMutableReprint);
        }
        let inv = classify_wire_delta(&delta);

        let only_grain_touched = delta.keys().all(|k| {
            matches!(
                k.as_str(),
                "grain_active"
                    | "grain_sublayers_active"
                    | "grain_softness_um"
                    | "grain_amount"
                    | "grain_seed"
            )
        });
        let touches_stocks =
            delta.contains_key("film_stock") || delta.contains_key("print_stock");

        let mut sess = sess_arc.lock();
        for (k, v) in &delta {
            sess.applied_wire.insert(k.clone(), v.clone());
        }

        if touches_stocks {
            let applied = sess.applied_wire.clone();
            let pd = sess.product_defaults;
            sess.params = self.build_params_from_wire(&applied, pd)?;
            sess.pipeline_dirty = true;
        } else {
            let touches_neutral = wire_touches_neutral_filters(&delta);
            let s = &mut *sess;
            if touches_neutral {
                sync_neutral_filters_from_wire(&mut s.params.enlarger, &s.applied_wire);
            }
            apply_wire_delta(&mut s.params, &delta);
            digest(&mut s.params, &self.neutral_filters);
            if inv == InvalidationKind::LiveMutableReprint {
                if let Some(ref mut pipe) = s.pipeline {
                    if touches_neutral {
                        sync_neutral_filters_from_wire(&mut pipe.params.enlarger, &s.applied_wire);
                    }
                    apply_wire_delta(&mut pipe.params, &delta);
                    digest(&mut pipe.params, &self.neutral_filters);
                }
            } else {
                s.pipeline_dirty = true;
            }
        }

        sess.checkpoint_after_grain_edit = only_grain_touched;

        let slide_hdr_scan_toggled = delta.contains_key("scan_film")
            && sess.params.film.info.is_positive()
            && (sess.params.io.scan_hdr_stretch || sess.params.io.scan_hdr_headroom > 1.0);

        match inv {
            InvalidationKind::ShootFullRebuild => {
                for ts in sess.tiers.values_mut() {
                    ts.retire_negative();
                }
            }
            InvalidationKind::DropLiveTierOnly => {
                if let Some(ts) = sess.tiers.get_mut(&RenderTier::Live) {
                    ts.retire_negative();
                }
            }
            InvalidationKind::ReprintOnly | InvalidationKind::LiveMutableReprint => {
                if slide_hdr_scan_toggled {
                    for ts in sess.tiers.values_mut() {
                        ts.retire_negative();
                    }
                }
            }
        }

        Ok(inv)
    }

    fn set_scene_layers(
        &self,
        session: SessionId,
        stamp: &str,
        layers: &[SceneMaskPlane],
    ) -> Result<(), SpkError> {
        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        if let Some(backend) = self.backends.lock().get(&sess.device_key).cloned() {
            if layers.is_empty() {
                sess.uploaded_scene_layers = None;
            } else {
                sess.uploaded_scene_layers = Some(upload_scene_layers(
                    &backend,
                    &self.colour,
                    &sess.params.io.input_color_space,
                    stamp,
                    layers,
                )?);
            }
            sess.pending_scene_layers = None;
        } else {
            sess.pending_scene_layers = Some((stamp.to_owned(), layers.to_vec()));
        }
        sess.scene_layers_epoch = sess.scene_layers_epoch.wrapping_add(1);
        for ts in sess.tiers.values_mut() {
            ts.retire_negative();
        }
        Ok(())
    }

    fn render(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError> {
        let backend = self.backend_for(gpu)?;
        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        sess.last_gpu = gpu.clone();
        sess.device_key = Arc::as_ptr(&gpu.device) as usize;

        if let Some(ts) = sess.tiers.get_mut(&tier) {
            ts.retire_negative();
        }
        let neg = self.ensure_negative(&backend, gpu, &mut sess, tier)?;
        sess.check_cancelled()?;
        let stamp = format!("{}:{}:render", session, tier.wire_name());
        let pipe = sess.pipeline.as_mut().unwrap();
        let output = pipe.run_print_to_handle(&backend, gpu, &self.blob, &self.colour, &neg, stamp)?;
        sess.check_cancelled()?;
        Ok(output)
    }

    fn reprint(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        tier: RenderTier,
    ) -> Result<GpuImageHandle, SpkError> {
        let backend = self.backend_for(gpu)?;
        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        sess.last_gpu = gpu.clone();
        sess.device_key = Arc::as_ptr(&gpu.device) as usize;

        // Reuses cached `TierState.negative` completely skipping Stage 1A (`SHOOT`)!
        let neg = self.ensure_negative(&backend, gpu, &mut sess, tier)?;
        sess.check_cancelled()?;
        let stamp = format!("{}:{}:reprint", session, tier.wire_name());
        let pipe = sess.pipeline.as_mut().unwrap();
        let output = pipe.run_print_to_handle(&backend, gpu, &self.blob, &self.colour, &neg, stamp)?;
        sess.check_cancelled()?;
        Ok(output)
    }

    fn preview_stock_lut(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        print_stock: &str,
        max_edge: u32,
    ) -> Result<GpuImageHandle, SpkError> {
        let backend = self.backend_for(gpu)?;
        let lut = self.print_luts.load(&self.blob, print_stock)?;
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let lut_buf = {
            let mut guard = self.print_lut_gpu.lock();
            guard
                .entry((dev_key, print_stock.to_owned()))
                .or_insert_with(|| backend.pool.upload_f32(&lut.table, "spk-print-lut-33"))
                .clone()
        };

        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        self.ensure_pipeline(&backend, &mut sess)?;

        // If `max_edge == 0` or matches Live tier and film matches, reuse or downscale cached negative:
        let neg = if sess.params.film.info.stock == lut.paired_film {
            let live_neg = self.ensure_negative(&backend, gpu, &mut sess, RenderTier::Live)?;
            backend.downscale_tier(gpu, &live_neg, max_edge, false)?
        } else {
            let thumb = backend.downscale_tier(gpu, &sess.source, max_edge.max(256), false)?;
            let mut paired_wire = sess.applied_wire.clone();
            paired_wire.insert("film_stock".into(), Value::String(lut.paired_film.clone()));
            paired_wire.insert("print_stock".into(), Value::String(print_stock.to_owned()));
            let mut p = self.build_params_from_wire(&paired_wire, sess.product_defaults)?;
            p.film_render.grain.active = false;
            p.film_render.overscan.active = false;
            p.film_render.date_imprint.active = false;
            let injected_ev = self.ensure_meter_ev(&backend, gpu, &mut sess)?;
            let mut tmp_pipe = BuiltPipeline::build(
                &backend,
                &self.locator,
                &self.blob,
                &self.colour,
                &self.setup_cache,
                p,
                false,
            )?;
            let l_edge = thumb.h.max(thumb.w);
            tmp_pipe.set_source_long_edge(l_edge, l_edge);
            tmp_pipe.run_film(
                &backend,
                gpu,
                &self.blob,
                &self.colour,
                &thumb,
                injected_ev,
                None,
                PipelineTap::CmyFilm,
            )?
        };

        let stamp = format!("{session}:lut:{print_stock}");
        let pipe = sess.pipeline.as_ref().unwrap();
        pipe.apply_print_lut_to_handle(&backend, gpu, &neg, &lut, &lut_buf, stamp)
    }

    fn output_transform_setup(
        &self,
        src_space: &str,
        dst_space: &str,
        lightness_active: bool,
    ) -> Result<OutputTransformSetup, SpkError> {
        let cam16 = self.setup_cache.cam16(&self.colour, dst_space)?;
        build_output_transform_setup(&self.colour, src_space, dst_space, &cam16, lightness_active)
    }

    fn scene_latitude(
        &self,
        gpu: &GpuContext,
        session: SessionId,
        req: &LatitudeRequest,
    ) -> Result<LatitudeReply, SpkError> {
        let backend = self.backend_for(gpu)?;
        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        sess.last_gpu = gpu.clone();
        self.ensure_pipeline(&backend, &mut sess)?;

        let m_key = Self::medium_key_for(&sess.params);
        let medium = match &sess.cached_medium {
            Some((k, m)) if k == &m_key => m.clone(),
            _ => {
                let m = probe_medium(
                    &backend,
                    gpu,
                    &self.locator,
                    &self.blob,
                    &self.colour,
                    &self.setup_cache,
                    &sess.params,
                )?;
                sess.cached_medium = Some((m_key, m.clone()));
                m
            }
        };

        let ev = self
            .ensure_meter_ev(&backend, gpu, &mut sess)?
            .unwrap_or(0.0);
        let s_key = format!(
            "{}|{:.6}|{}",
            Self::meter_key_for(&sess.params),
            ev,
            sess.params.camera.scene_latitude.norm
        );
        let stops = match &sess.cached_scene_stats {
            Some((k, st)) if k == &s_key => st.clone(),
            _ => {
                let meter_img =
                    backend.downscale_tier(gpu, &sess.source, METER_LONG_EDGE, false)?;
                let pipe = sess.pipeline.as_ref().unwrap();
                let st = sample_scene_stops(&backend, gpu, pipe, &meter_img, ev)?;
                sess.cached_scene_stats = Some((s_key, st.clone()));
                st
            }
        };

        compute_latitude_reply(&medium, stops, &sess.params.camera.scene_latitude, req)
    }

    fn session_hdr_curve(
        &self,
        session: SessionId,
        peak_ev: f32,
    ) -> Result<HdrSessionCurve, SpkError> {
        let sess_arc = self.get_session(session)?;
        let mut sess = sess_arc.lock();
        let gpu = sess.last_gpu.clone();
        let backend = self.backend_for(&gpu)?;
        let m_key = Self::medium_key_for(&sess.params);
        let medium = match &sess.cached_medium {
            Some((k, m)) if k == &m_key => m.clone(),
            _ => {
                let m = probe_medium(
                    &backend,
                    &gpu,
                    &self.locator,
                    &self.blob,
                    &self.colour,
                    &self.setup_cache,
                    &sess.params,
                )?;
                sess.cached_medium = Some((m_key, m.clone()));
                m
            }
        };
        let long_edge = sess.source.h.max(sess.source.w).max(1) as f64;
        let px_um = sess.params.camera.film_format_mm * 1000.0 / long_edge;
        let g = &sess.params.film_render.grain;
        let grain_sigma_px = if g.active && px_um > 0.0 {
            ((g.particle_area_um2.max(0.0).sqrt() + g.blur_dye_clouds_um.max(0.0)) / px_um
                + g.blur.max(0.0)) as f32
        } else {
            0.0
        };
        build_hdr_session_curve(&medium.ev, &medium.y, peak_ev, grain_sigma_px)
    }

    fn release_session(&self, session: SessionId) {
        let retired = self.sessions.lock().remove(&session);
        // GPU/checkpoint cleanup must not delay lookups for other sessions.
        drop(retired);
    }

    fn cancel(&self, session: SessionId) {
        if let Some(entry) = self.sessions.lock().get(&session) {
            entry.cancelled.store(true, Ordering::Release);
        }
    }

    fn trim_pool(&self, keep_bytes: u64) -> u64 {
        let backends: Vec<Arc<GpuBackend>> = self.backends.lock().values().cloned().collect();
        let mut freed = 0u64;
        for b in backends {
            let before = b.pool.stats().free_bytes;
            b.pool.trim_pool(keep_bytes);
            let after = b.pool.stats().free_bytes;
            freed += before.saturating_sub(after);
            freed += b.trim_output_textures(keep_bytes);
        }
        freed
    }
}

fn wire_touches_neutral_filters(map: &Map<String, Value>) -> bool {
    map.contains_key("c_filter_neutral")
        || map.contains_key("m_filter_neutral")
        || map.contains_key("y_filter_neutral")
}

fn sync_neutral_filters_from_wire(
    enlarger: &mut setup::params::EnlargerParams,
    wire: &Map<String, Value>,
) {
    enlarger.c_filter_neutral = wire
        .get("c_filter_neutral")
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    enlarger.m_filter_neutral = wire
        .get("m_filter_neutral")
        .and_then(Value::as_f64)
        .unwrap_or(65.0);
    enlarger.y_filter_neutral = wire
        .get("y_filter_neutral")
        .and_then(Value::as_f64)
        .unwrap_or(55.0);
}

/// Deterministic 128-bit cache-key hasher (dual-lane FNV-1a + SplitMix64 avalanche)
/// normalizing `-0.0` to `+0.0` so every Stage 1A / lens / medium parameter is bit-exact.
struct KeyHasher {
    lo: u64,
    hi: u64,
}

impl KeyHasher {
    fn new() -> Self {
        Self {
            lo: 0xcbf2_9ce4_8422_2325,
            hi: 0x8422_2325_cbf2_9ce4,
        }
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.lo = (self.lo ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        let mut z = v.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.hi = (self.hi ^ z ^ (z >> 31)).rotate_left(13).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.u64(v as u64 | (0x32u64 << 48));
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.u64((v as u32 as u64) | (0x33u64 << 48));
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.u64(u64::from(v) | (0x01u64 << 56));
    }

    #[inline]
    fn f64(&mut self, v: f64) {
        let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
        self.u64(bits);
    }

    #[inline]
    fn f64_slice(&mut self, xs: &[f64]) {
        self.u64(xs.len() as u64);
        for &x in xs {
            self.f64(x);
        }
    }

    #[inline]
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in s.as_bytes() {
            h = (h ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.u64(h);
    }

    fn finish_hex(&self) -> String {
        format!("{:016x}{:016x}", self.lo, self.hi)
    }
}

fn hash_diffusion_filter(h: &mut KeyHasher, d: &setup::diffusion::DiffusionFilterParams) {
    h.bool(d.active);
    h.str(&d.filter_family);
    h.f64(d.strength);
    h.f64(d.spatial_scale);
    h.f64(d.halo_warmth);
    h.f64(d.core_intensity);
    h.f64(d.core_size);
    h.f64(d.halo_intensity);
    h.f64(d.halo_size);
    h.f64(d.bloom_intensity);
    h.f64(d.bloom_size);
}

fn hash_lens_aberrations(h: &mut KeyHasher, l: &setup::diffusion::LensAberrationsParams) {
    h.bool(l.active);
    h.f64(l.field_curvature_um);
    h.f64(l.astigmatism_um);
    h.f64(l.field_exponent);
    h.f64(l.sharp_radius);
    h.f64(l.coma_um);
    h.f64(l.spherical_amount);
    h.f64(l.spherical_um);
    h.f64(l.lateral_ca_r);
    h.f64(l.lateral_ca_b);
    h.f64(l.loca_um);
    h.str(&l.loca_sign);
    h.f64(l.loca_highlight_gate);
}

fn hash_dir_couplers(h: &mut KeyHasher, dc: &setup::curves::DirCouplersParams) {
    h.bool(dc.active);
    h.f64(dc.amount);
    h.f64(dc.inhibition_samelayer);
    h.f64(dc.inhibition_interlayer);
    h.f64_slice(&dc.gamma_samelayer_rgb);
    h.f64_slice(&dc.gamma_interlayer_r_to_gb);
    h.f64_slice(&dc.gamma_interlayer_g_to_rb);
    h.f64_slice(&dc.gamma_interlayer_b_to_rg);
    h.f64(dc.diffusion_size_um);
    h.f64(dc.diffusion_tail_um);
    h.f64(dc.diffusion_tail_weight);
}

fn hash_gamut_compress(h: &mut KeyHasher, gc: &setup::cam16::GamutCompressSpec) {
    h.bool(gc.active);
    h.str(&gc.algorithm);
    h.bool(gc.lightness_compression_active);
    h.bool(gc.two_sided_lightness_knee);
    h.f64_slice(&gc.knee);
    h.f64_slice(&gc.lightness_compression);
}

// ===========================================================================
// Unit & Real Direct3D 12 GPU Integration Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use spk_contracts::catalog::StockCatalog;
    use spk_contracts::wire::default_wire_payload;
    use std::io::Read;
    use std::path::{Path, PathBuf};

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    fn make_locator() -> AssetLocator {
        AssetLocator::from_root(workspace_root())
    }

    /// Serializes headless GPU integration tests so 10 concurrent device queues do not starve
    /// the `< 15 ms` live-reprint latency benchmark on single-GPU hardware.
    fn gpu_test_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        LOCK.get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    /// Creates a `GpuImageHandle` (`Rgba16Float`) uploaded with `f32x3` linear RGB pixels.
    fn upload_rgba16f_handle(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        rgb: &[f32],
        stamp: &str,
    ) -> GpuImageHandle {
        assert_eq!(rgb.len(), (width as usize) * (height as usize) * 3);
        let row_bytes_unpadded = width * 8; // 4 x f16
        let row_bytes = pool::align_up(row_bytes_unpadded as u64, 256) as u32;
        let row_u16 = (row_bytes / 2) as usize;
        let mut raw_u16 = vec![0u16; row_u16 * (height as usize)];
        for y in 0..(height as usize) {
            for x in 0..(width as usize) {
                let si = 3 * (y * (width as usize) + x);
                let di = y * row_u16 + 4 * x;
                raw_u16[di] = f16::from_f32(rgb[si]).to_bits();
                raw_u16[di + 1] = f16::from_f32(rgb[si + 1]).to_bits();
                raw_u16[di + 2] = f16::from_f32(rgb[si + 2]).to_bits();
                raw_u16[di + 3] = f16::from_f32(1.0).to_bits();
            }
        }
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(stamp),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&raw_u16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row_bytes),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        GpuImageHandle::from_texture(
            tex,
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            stamp,
        )
    }

    fn readback_rgba16f(gpu: &GpuContext, handle: &GpuImageHandle) -> Vec<[f32; 4]> {
        let row_bytes = pool::align_up((handle.width as u64) * 8, 256);
        let total = row_bytes * (handle.height as u64);
        let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test-tex-readback"),
            size: total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &handle.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes as u32),
                    rows_per_image: Some(handle.height),
                },
            },
            wgpu::Extent3d {
                width: handle.width,
                height: handle.height,
                depth_or_array_layers: 1,
            },
        );
        gpu.queue.submit(std::iter::once(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().expect("get_mapped_range");
        let u16s: &[u16] = bytemuck::cast_slice(&data);
        let row_u16 = (row_bytes / 2) as usize;
        let mut out = Vec::with_capacity((handle.width * handle.height) as usize);
        for y in 0..(handle.height as usize) {
            for x in 0..(handle.width as usize) {
                let off = y * row_u16 + 4 * x;
                out.push([
                    f16::from_bits(u16s[off]).to_f32(),
                    f16::from_bits(u16s[off + 1]).to_f32(),
                    f16::from_bits(u16s[off + 2]).to_f32(),
                    f16::from_bits(u16s[off + 3]).to_f32(),
                ]);
            }
        }
        drop(data);
        staging.unmap();
        out
    }

    /// Minimal NumPy `.npz` (`output.npy`, `<f8` little-endian `f64`) reader for upstream baselines.
    fn load_npz_f64(path: &Path) -> Vec<f64> {
        let file = std::fs::File::open(path).expect("open baseline npz");
        let mut zip = zip::ZipArchive::new(file).expect("parse npz zip");
        let mut entry = zip.by_name("output.npy").expect("output.npy inside npz");
        let mut raw = Vec::new();
        entry.read_to_end(&mut raw).expect("read output.npy");
        assert_eq!(&raw[0..6], b"\x93NUMPY", "npy magic");
        let major = raw[6];
        let (hdr_len, data_start) = if major == 1 {
            let len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (len, 10 + len)
        } else {
            let len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (len, 12 + len)
        };
        let hdr = std::str::from_utf8(&raw[data_start - hdr_len..data_start]).unwrap();
        assert!(hdr.contains("<f8"), "expected <f8 npy dtype, got {hdr}");
        let payload = &raw[data_start..];
        assert_eq!(payload.len() % 8, 0);
        payload
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn stub_engine_output_transform_smoke() {
        let eng = StubDarkroomEngine::new();
        let setup = eng
            .output_transform_setup("ProPhoto RGB", "Display P3", true)
            .expect("setup");
        assert_eq!(setup.matrix_3x3[0], 1.0);
        assert!(setup.cam16_lightness);
    }

    #[test]
    fn numeric_erf_and_all_130_stock_profiles_setup() {
        let e15 = setup::numeric::erf(1.5);
        assert!(
            (e15 - 0.966_105_146_475_310_8).abs() < 1e-14,
            "erf(1.5) = {e15}"
        );

        let locator = make_locator();
        let eng = SpkDarkroomEngine::new(locator.clone()).expect("SpkDarkroomEngine::new");
        assert_eq!(eng.blob().entry_count(), 71);
        assert_eq!(
            eng.paper_grades()
                .get("grades")
                .and_then(|g| g.as_object())
                .map(|m| m.len()),
            Some(7)
        ); // Multigrade 00..5

        // Verify all 130 profiles load & compile curves/couplers cleanly:
        let catalog = StockCatalog::load_from_file(
            &locator.spektralab_assets_dir().join("StockCatalog.json"),
        )
        .expect("StockCatalog.json");
        let mut film_count = 0usize;
        let mut print_count = 0usize;
        for entry in catalog.filming_stocks() {
            let prof = load_profile(&locator, &entry.id)
                .unwrap_or_else(|e| panic!("failed loading film '{}': {e}", entry.id));
            assert_eq!(prof.info.stage, "filming");
            film_count += 1;
        }
        for entry in catalog.printing_stocks() {
            let prof = load_profile(&locator, &entry.id)
                .unwrap_or_else(|e| panic!("failed loading paper '{}': {e}", entry.id));
            assert_eq!(prof.info.stage, "printing");
            print_count += 1;
        }
        assert_eq!(film_count, 121);
        assert_eq!(print_count, 9);
        // Also scan all JSON files across both profile directories to verify all 130 shipped+upstream profiles:
        let mut unique_stocks = std::collections::BTreeSet::new();
        for dir in [
            locator.spektralab_assets_dir().join("profiles"),
            locator.upstream_data_dir().join("profiles"),
        ] {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.extension().and_then(|s| s.to_str()) == Some("json") {
                        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                            unique_stocks.insert(stem.to_owned());
                        }
                    }
                }
            }
        }
        assert_eq!(
            unique_stocks.len(),
            130,
            "expected 130 total stock profiles"
        );
        for stock in &unique_stocks {
            let prof = load_profile(&locator, stock)
                .unwrap_or_else(|e| panic!("load_profile('{stock}') failed: {e}"));
            assert!(prof.data.n_exposure >= 2);
        }
        assert!(film_count >= 20 && print_count >= 5);

        // Verify OutputTransformSetup across Display P3, sRGB, Adobe RGB (1998):
        for dst in ["Display P3", "sRGB", "Adobe RGB (1998)"] {
            let ots = eng
                .output_transform_setup("ProPhoto RGB", dst, true)
                .unwrap_or_else(|e| panic!("output_transform_setup({dst}): {e}"));
            assert!(ots.cam16_active);
            assert_eq!(ots.cmax_rows, 64);
            assert_eq!(ots.cmax_cols, 720);
            assert_eq!(ots.cmax_table.len(), 64 * 720);
        }
    }

    #[test]
    fn dx12_math_probe_and_upstream_npz_baselines_parity() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("DX12 headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");
        let math = eng.backend_math_mode(&gpu).expect("spk_math_probe");
        println!(
            "[spk-engine] GPU adapter='{}' backend={:?} math_mode='{math}'",
            gpu.adapter_info.name, gpu.adapter_info.backend
        );
        assert!(math.contains("exact"), "unexpected math_mode: {math}");

        let baselines_dir = workspace_root().join("tests").join("baselines");

        let gray_ramp_16 = {
            let mut v = Vec::with_capacity(16 * 16 * 3);
            for _y in 0..16 {
                for x in 0..16 {
                    let r = (0.01 + (1.0 - 0.01) * (x as f64) / 15.0) as f32;
                    v.extend_from_slice(&[r, r, r]);
                }
            }
            v
        };
        let green_patch_8 = {
            let mut v = Vec::with_capacity(8 * 8 * 3);
            for _ in 0..64 {
                v.extend_from_slice(&[0.05f32, 0.40f32, 0.05f32]);
            }
            v
        };

        let cases = [
            (
                "print_rgb_portra_endura_gray_ramp16",
                "kodak_portra_400",
                "kodak_portra_endura",
                16u32,
                16u32,
                &gray_ramp_16[..],
                PipelineTap::PrintRgb,
            ),
            (
                "negative_density_portra_endura_gray_ramp16",
                "kodak_portra_400",
                "kodak_portra_endura",
                16u32,
                16u32,
                &gray_ramp_16[..],
                PipelineTap::CmyFilm,
            ),
            (
                "film_raw_portra_endura_gray_ramp16",
                "kodak_portra_400",
                "kodak_portra_endura",
                16u32,
                16u32,
                &gray_ramp_16[..],
                PipelineTap::LogEFilm,
            ),
            (
                "print_rgb_fuji_crystal_gray_ramp16",
                "fujifilm_pro_400h",
                "fujifilm_crystal_archive_typeii",
                16u32,
                16u32,
                &gray_ramp_16[..],
                PipelineTap::PrintRgb,
            ),
            (
                "print_rgb_portra_endura_green_patch8",
                "kodak_portra_400",
                "kodak_portra_endura",
                8u32,
                8u32,
                &green_patch_8[..],
                PipelineTap::PrintRgb,
            ),
        ];

        for (case_id, film_id, print_id, h, w, img_in, tap) in cases {
            let expected = load_npz_f64(&baselines_dir.join(format!("{case_id}.npz")));
            assert_eq!(expected.len(), img_in.len());

            let mut params = init_params(eng.locator(), film_id, print_id, eng.neutral_filters())
                .unwrap_or_else(|e| panic!("{case_id} init_params failed: {e}"));
            params.io.input_color_space = "ProPhoto RGB".to_owned();
            params.io.input_cctf_decoding = false;
            params.io.output_color_space = "sRGB".to_owned();
            params.io.output_cctf_encoding = true;
            // Upstream `tests/baselines/*.npz` were frozen at commit `ac16d86` (`oklch` + two-sided `lightness_knee`):
            params.io.output_gamut_compress = crate::setup::cam16::GamutCompressSpec::oklch_npz_baseline();
            params.camera.auto_exposure = false;
            params.camera.exposure_compensation_ev = 0.0;
            params.debug.deactivate_spatial_effects = true;
            params.debug.deactivate_stochastic_effects = true;
            digest(&mut params, eng.neutral_filters());

            let actual = eng
                .simulate_f32_plane(&gpu, h, w, img_in, params, tap, true)
                .unwrap_or_else(|e| panic!("{case_id} simulate failed: {e}"));

            let mut max_abs = 0.0_f64;
            for (idx, (&act, &exp)) in actual.iter().zip(expected.iter()).enumerate() {
                let diff = ((act as f64) - exp).abs();
                let tol = 1e-6 + 1.5e-3 * exp.abs();
                if diff > max_abs {
                    max_abs = diff;
                }
                assert!(
                    diff <= tol,
                    "baseline '{case_id}' mismatch at flat idx {idx}: actual={act:.7}, expected={exp:.7}, diff={diff:.3e} > tol={tol:.3e}"
                );
            }
            println!("[spk-engine] baseline '{case_id}': PASS (max_abs={max_abs:.3e})");
        }

        // Also verify production default `cam16ucs` + one-sided `lightness_compression` (`6ec371b` / `6deeec3`) on DX12:
        {
            let mut params = init_params(
                eng.locator(),
                "kodak_portra_400",
                "kodak_portra_endura",
                eng.neutral_filters(),
            )
            .expect("cam16ucs init_params");
            params.io.input_color_space = "ProPhoto RGB".to_owned();
            params.io.input_cctf_decoding = false;
            params.io.output_color_space = "sRGB".to_owned();
            params.io.output_cctf_encoding = true;
            params.camera.auto_exposure = false;
            params.camera.exposure_compensation_ev = 0.0;
            params.debug.deactivate_spatial_effects = true;
            params.debug.deactivate_stochastic_effects = true;
            digest(&mut params, eng.neutral_filters());
            let out_cam16 = eng
                .simulate_f32_plane(&gpu, 16, 16, &gray_ramp_16, params, PipelineTap::PrintRgb, true)
                .expect("cam16ucs simulate");
            assert!(out_cam16.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        }
    }

    #[test]
    fn cancel_does_not_wait_for_locked_render_session() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");
        let src = upload_rgba16f_handle(&gpu, 2, 2, &[0.18; 12], "cancel-test");
        let wire = Value::Object(default_wire_payload(true)).to_string();
        let id = eng.open_device_frame(&gpu, &src, &wire).expect("session");
        let state = eng.get_session(id).expect("state");
        std::thread::scope(|scope| {
            let held = state.lock();
            let (tx, rx) = std::sync::mpsc::channel();
            let eng_ref = &eng;
            scope.spawn(move || {
                eng_ref.cancel(id);
                let _ = tx.send(());
            });
            let received = rx.recv_timeout(std::time::Duration::from_secs(1));
            let signalled = held.cancelled.load(Ordering::Acquire);
            drop(held);
            assert!(received.is_ok() && signalled, "cancel waited for the render mutex");
        });
        assert!(matches!(eng.reprint(&gpu, id, RenderTier::Live), Err(SpkError::Cancelled)));
        assert!(!state.lock().cancelled.load(Ordering::Acquire));
    }

    #[test]
    fn dx12_render_and_cached_reprint_under_15ms() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("DX12 headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        let w = 1920u32;
        let h = 1280u32;
        let mut rgb = vec![0.184f32; (w * h * 3) as usize];
        for i in 0..(w * h) as usize {
            let u = ((i as u32 % w) as f32) / (w as f32);
            let v = ((i as u32 / w) as f32) / (h as f32);
            rgb[3 * i] = 0.04 + 0.70 * u;
            rgb[3 * i + 1] = 0.05 + 0.55 * v;
            rgb[3 * i + 2] = 0.06 + 0.45 * (1.0 - 0.5 * u);
        }
        let src_handle = upload_rgba16f_handle(&gpu, w, h, &rgb, "bench-src-1920x1280");
        let open_wire = serde_json::Value::Object(default_wire_payload(true)).to_string();
        let sess = eng
            .open_device_frame(&gpu, &src_handle, &open_wire)
            .expect("open_device_frame");

        let t_render0 = Instant::now();
        let rendered = eng.render(&gpu, sess, RenderTier::Live).expect("render");
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let render_ms = t_render0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(rendered.width, w);
        assert_eq!(rendered.height, h);

        // Warm up pool once, then measure live reprint with GPU fence synchronization:
        let inv = eng
            .set_params_delta(
                sess,
                r#"{"print_exposure": 1.15, "m_filter_shift": 0.08, "y_filter_shift": -0.05}"#,
            )
            .expect("set_params_delta");
        assert_eq!(inv, InvalidationKind::LiveMutableReprint);
        let _warm = eng.reprint(&gpu, sess, RenderTier::Live).expect("warmup reprint");
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

        let mut samples = Vec::with_capacity(30);
        let mut last_handle = rendered.clone();
        for step in 0..30 {
            let exp_val = 1.05 + 0.04 * ((step % 5) as f64);
            eng.set_params_delta(sess, &format!(r#"{{"print_exposure": {exp_val}}}"#))
                .unwrap();
            let t0 = Instant::now();
            last_handle = eng.reprint(&gpu, sess, RenderTier::Live).expect("reprint");
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            samples.push(dt);
        }
        samples.sort_by(f64::total_cmp);
        let best_ms = samples[0];
        println!(
            "[spk-engine] {} ({:?}) 1920x1280 full render = {render_ms:.2} ms; 30 cached reprints best={best_ms:.2} p50={:.2} p95={:.2} ms",
            gpu.adapter_info.name, gpu.adapter_info.backend, samples[14], samples[28]
        );
        assert!(
            best_ms < 15.0,
            "cached Live reprint took {best_ms:.2} ms (>= 15 ms budget)"
        );

        let px0 = readback_rgba16f(&gpu, &rendered);
        let px1 = readback_rgba16f(&gpu, &last_handle);
        assert_ne!(px0[px0.len() / 2], px1[px1.len() / 2]);

        // Verify preview_stock_lut (33^3 baked P3 LUT):
        let lut_preview = eng
            .preview_stock_lut(&gpu, sess, "fujifilm_crystal_archive_typeii", 512)
            .expect("preview_stock_lut");
        assert!(lut_preview.width <= 512 && lut_preview.height <= 512);
        let lut_px = readback_rgba16f(&gpu, &lut_preview);
        assert!(lut_px.iter().all(|p| p[0].is_finite() && p[3] == 1.0));

        eng.release_session(sess);
        let _ = eng.trim_pool(0);
    }

    #[test]
    fn dx12_film_edge_16_formats_and_4_date_back_faces() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("DX12 headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        // Test ALL 16 overscan formats from `overscan_formats.json` (`strip`/`filed`, all 6 gates, `ks65`,
        // `band`/`wash`/`spot` + `Edge Burn`, and all 4 date back faces: `lcd`, `dots`, `data`, `perfs`):
        assert_eq!(overscan::FORMATS.len(), 16);
        let format_cases = [
            ("135", "strip", "auto", "none", "lcd", "perfs", "band"),
            ("135_half", "filed", "rounded", "none", "dots", "gap", "wash"),
            ("120_645", "strip", "eared", "ks65", "lcd", "gap", "spot"),
            ("120_6x6", "filed", "kicked", "none", "dots", "gap", "band"),
            ("120_6x7", "strip", "square", "none", "data", "gap", "off"),
            ("120_6x8", "strip", "shouldered", "none", "data", "gap", "band"),
            ("120_6x9", "strip", "auto", "none", "lcd", "gap", "off"),
            ("135_xpan", "strip", "square", "none", "data", "gap", "band"),
            ("120_6x12", "strip", "auto", "none", "lcd", "gap", "off"),
            ("120_6x17", "strip", "auto", "none", "lcd", "gap", "off"),
            ("135_sprocket", "strip", "auto", "none", "lcd", "perfs", "band"),
            ("8_super", "strip", "auto", "none", "lcd", "gap", "off"),
            ("16_super", "strip", "auto", "none", "lcd", "gap", "off"),
            ("35_4perf", "strip", "auto", "none", "lcd", "gap", "off"),
            ("65_5perf", "strip", "auto", "none", "lcd", "gap", "off"),
            ("65_15perf", "strip", "auto", "none", "lcd", "gap", "off"),
        ];
        assert_eq!(format_cases.len(), 16);

        for (fmt, mode, gate, perf, style, data_place, leak_kind) in format_cases {
            let spec = overscan::find_format(fmt).expect("known format");
            let long_mm = spec.along.max(spec.across);
            let scale = 240.0 / long_mm;
            let w = (spec.along * scale).round().max(32.0) as u32;
            let h = (spec.across * scale).round().max(32.0) as u32;
            let rgb = vec![0.18f32; (w * h * 3) as usize];
            let src = upload_rgba16f_handle(&gpu, w, h, &rgb, fmt);
            let mut wire = default_wire_payload(true);
            wire.insert("overscan_active".into(), Value::Bool(true));
            wire.insert("overscan_format".into(), Value::from(fmt));
            wire.insert("overscan_mode".into(), Value::from(mode));
            wire.insert("overscan_gate".into(), Value::from(gate));
            wire.insert("overscan_perforation".into(), Value::from(perf));
            wire.insert("overscan_frame_number".into(), Value::from(1));
            wire.insert("overscan_edge_text".into(), Value::from("KODAK 400"));
            wire.insert("leak_kind".into(), Value::from(leak_kind));
            wire.insert("leak_edge".into(), Value::from(0.6));
            wire.insert("date_imprint_active".into(), Value::Bool(true));
            wire.insert("date_imprint_style".into(), Value::from(style));
            wire.insert("date_imprint_text".into(), Value::from("'26 12  6"));
            wire.insert(
                "date_imprint_data_text".into(),
                Value::from("F5.6|1/250|ISO400"),
            );
            wire.insert("date_imprint_data_placement".into(), Value::from(data_place));
            wire.insert("date_imprint_data_leader".into(), Value::from("ROLL 01"));

            let sess = eng
                .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
                .unwrap_or_else(|e| panic!("open({fmt}) failed: {e}"));
            let out = eng
                .render(&gpu, sess, RenderTier::Full)
                .unwrap_or_else(|e| panic!("render({fmt}) failed: {e}"));
            assert!(
                out.width > w || out.height > h,
                "overscan canvas for {fmt} should expand beyond gate ({w}x{h} -> {}x{})",
                out.width,
                out.height
            );
            let px = readback_rgba16f(&gpu, &out);
            assert!(px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));
            eng.release_session(sess);
        }
    }

    #[test]
    fn dx12_lens_scene_layers_latitude_hdr_di_and_edr() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("DX12 headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        let w = 128u32;
        let h = 96u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let v = (y as f32 + 0.5) / (h as f32);
                rgb.extend_from_slice(&[0.02 + 1.5 * u * u, 0.05 + 0.8 * u * v, 0.04 + 0.6 * v]);
            }
        }
        let src = upload_rgba16f_handle(&gpu, w, h, &rgb, "full-features");
        let mut wire = default_wire_payload(true);
        wire.insert("diffusion_filter_active".into(), Value::Bool(true));
        wire.insert("diffusion_filter_family".into(), Value::from("black_pro_mist"));
        wire.insert("diffusion_filter_strength".into(), Value::from(0.5));
        wire.insert("lens_aberrations_active".into(), Value::Bool(true));
        wire.insert("lens_lateral_ca_r".into(), Value::from(0.8));
        wire.insert("lens_loca_um".into(), Value::from(8.0));
        wire.insert("lens_coma_um".into(), Value::from(25.0));
        wire.insert("lens_spherical_amount".into(), Value::from(0.15));
        wire.insert("camera_filter".into(), Value::from("w8"));
        wire.insert("scene_layers".into(), Value::from("mask-v1"));
        wire.insert("scene_curve".into(), Value::from("0,0.5,1,0,0.52,1,0,0.5,1,0,0.5,1,0,0.5,1"));
        wire.insert("contrast_mask_active".into(), Value::Bool(true));
        wire.insert("contrast_mask_highlights".into(), Value::from(0.8));
        wire.insert("extended_dynamic_range".into(), Value::Bool(true));

        let sess = eng
            .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
            .expect("open_device_frame");

        // Upload 1x CAT16 SceneMaskPlane:
        let mask = SceneMaskPlane {
            width: 32,
            height: 24,
            mask_u16: vec![32768u16; 32 * 24],
            exposure_ev: 0.4,
            temperature: 0.2,
            tint: -0.1,
            opacity: 0.85,
        };
        eng.set_scene_layers(sess, "mask-v1", &[mask])
            .expect("set_scene_layers");

        let out = eng.render(&gpu, sess, RenderTier::Full).expect("render full features");
        let px = readback_rgba16f(&gpu, &out);
        assert!(px.iter().all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite()));

        // Verify Scene Latitude & Session HDR Curve:
        let lat = eng
            .scene_latitude(
                &gpu,
                sess,
                &LatitudeRequest {
                    highlight_pullback: 0.6,
                    shadow_pullback: 0.5,
                },
            )
            .expect("scene_latitude");
        assert_eq!(lat.bins_256.len(), 256);
        assert!(lat.medium_high_ev > lat.medium_low_ev);

        let hdr = eng
            .session_hdr_curve(sess, 3.0)
            .expect("session_hdr_curve");
        assert_eq!(hdr.ks_256.len(), 256);
        assert_eq!(hdr.slope_256.len(), 256);
        assert!(hdr.top_log2 > 0.0);

        // Switch to Branch A Digital Intermediate via `set_params_delta`:
        eng.set_params_delta(
            sess,
            r#"{"digital_intermediate": true, "digital_intermediate_blue_compensation": true, "extended_dynamic_range": false}"#,
        )
        .expect("switch to DI");
        let di_out = eng.reprint(&gpu, sess, RenderTier::Full).expect("DI reprint");
        let di_px = readback_rgba16f(&gpu, &di_out);
        assert!(di_px.iter().all(|p| p[0] >= 0.0 && p[0] <= 1.0));

        eng.release_session(sess);
    }

    #[test]
    fn all_68_wgsl_compute_pipelines_compile_and_contrast_mask_has_zero_persistent_leak() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");
        let backend = eng.backend_for(&gpu).expect("backend_for");

        let compiled = backend
            .warm_all_pipelines()
            .expect("warm_all_pipelines must compile all 69 compute kernels");
        assert_eq!(compiled, 69);

        // Verify repeated Contrast Mask reprints do not leak Persistent GPU buffers:
        let w = 96u32;
        let h = 64u32;
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for i in 0..(w * h) {
            let t = (i as f32) / ((w * h - 1) as f32);
            rgb.extend_from_slice(&[0.03 + 0.8 * t, 0.05 + 0.6 * t, 0.04 + 0.5 * t]);
        }
        let src = upload_rgba16f_handle(&gpu, w, h, &rgb, "cmask-leak-src");
        let mut wire = default_wire_payload(true);
        wire.insert("contrast_mask_active".into(), Value::Bool(true));
        wire.insert("contrast_mask_highlights".into(), Value::from(0.9));
        wire.insert("contrast_mask_shadows".into(), Value::from(0.7));
        let sess = eng
            .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
            .expect("open_device_frame");
        let _ = eng.render(&gpu, sess, RenderTier::Full).expect("render");
        let _ = eng.reprint(&gpu, sess, RenderTier::Full).expect("warmup reprint");
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

        let stats_before = backend.pool.stats();
        for step in 0..5 {
            let exp_val = 0.95 + 0.05 * (step as f64);
            eng.set_params_delta(sess, &format!(r#"{{"print_exposure": {exp_val}}}"#))
                .expect("set_params_delta");
            let _ = eng.reprint(&gpu, sess, RenderTier::Full).expect("cmask reprint");
            let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        }
        let stats_after = backend.pool.stats();
        assert_eq!(
            stats_after.audit.persistent_allocations,
            stats_before.audit.persistent_allocations,
            "Contrast Mask reprint leaked persistent allocations ({} -> {})",
            stats_before.audit.persistent_allocations,
            stats_after.audit.persistent_allocations
        );
        assert_eq!(
            stats_after.persistent_buffers, stats_before.persistent_buffers,
            "Contrast Mask reprint leaked persistent buffers"
        );
        eng.release_session(sess);
    }

    #[test]
    fn lut_mode_determinism_neighbor_and_global_independence_parity() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        let h = 6u32;
        let w = 6u32;
        let n_px = (h * w) as usize;
        let mut patches = Vec::with_capacity(n_px * 3);
        for i in 0..n_px {
            let r = 0.01 + 1.40 * (((i * 7 + 3) % n_px) as f32) / (n_px as f32);
            let g = 0.02 + 1.10 * (((i * 11 + 5) % n_px) as f32) / (n_px as f32);
            let b = 0.015 + 0.95 * (((i * 13 + 1) % n_px) as f32) / (n_px as f32);
            patches.extend_from_slice(&[r, g, b]);
        }

        let make_noisy_lut_params = || {
            let mut p = init_params(
                eng.locator(),
                "kodak_portra_400",
                "kodak_portra_endura",
                eng.neutral_filters(),
            )
            .expect("init_params");
            // Turn ON every spatial, stochastic, exposure, and v2 frame-global operator first:
            p.camera.auto_exposure = true;
            p.camera.exposure_compensation_ev = 1.85;
            p.camera.lens_blur_um = 25.0;
            p.camera.diffusion_filter.active = true;
            p.camera.diffusion_filter.strength = 0.8;
            p.camera.lens_aberrations.active = true;
            p.camera.lens_aberrations.lateral_ca_r = 1.5;
            p.camera.lens_aberrations.coma_um = 30.0;
            p.camera.scene_latitude.active = true;
            p.camera.scene_latitude.highlight_room = 3.5;
            p.camera.scene_latitude.shadow_room = 2.5;
            p.camera.scene_latitude.split = 0.5;
            p.camera.scene_latitude.b_active = true;
            p.camera.scene_latitude.b_highlight_room = 2.0;
            p.camera.scene_layers = "dangling-layer-stamp".to_owned();
            p.film_render.halation.active = true;
            p.film_render.halation.boost_ev = 2.5;
            p.film_render.halation.headroom_ev = 4.0;
            p.film_render.dir_couplers.active = true;
            p.film_render.dir_couplers.diffusion_size_um = 25.0;
            p.film_render.grain.active = true;
            p.film_render.grain.softness_um = 5.0;
            p.film_render.grain.micro_structure = [0.6, 40.0];
            p.film_render.overscan.active = true;
            p.film_render.date_imprint.active = true;
            p.film_render.date_imprint.text = "'26 12  6".to_owned();
            p.film_render.leak.kind = "band".to_owned();
            p.film_render.leak.edge = 0.9;
            p.enlarger.print_exposure_compensation = true;
            p.enlarger.print_exposure = 1.65;
            p.enlarger.lens_blur = 3.0;
            p.enlarger.diffusion_filter.active = true;
            p.print_render.glare.active = true;
            p.print_render.glare.blur = 2.0;
            p.print_render.contrast_mask.active = true;
            p.print_render.contrast_mask.highlights = 1.2;
            p.scanner.white_correction = true;
            p.scanner.black_correction = true;
            p.scanner.lens_blur = 2.0;
            p.scanner.unsharp_mask = [1.4, 1.2];
            p.io.input_color_space = "ProPhoto RGB".to_owned();
            p.io.input_cctf_decoding = false;
            p.io.output_color_space = "Display P3".to_owned();
            p.io.output_cctf_encoding = true;

            // Enabling `lut_mode` + `digest` must neutralize all spatial/stochastic/global ops (`3bb2c2d`):
            p.debug.lut_mode = true;
            digest(&mut p, eng.neutral_filters());
            p
        };

        let out_a = eng
            .simulate_f32_plane(
                &gpu,
                h,
                w,
                &patches,
                make_noisy_lut_params(),
                PipelineTap::PrintRgb,
                false,
            )
            .expect("lut_mode run A");
        let out_b = eng
            .simulate_f32_plane(
                &gpu,
                h,
                w,
                &patches,
                make_noisy_lut_params(),
                PipelineTap::PrintRgb,
                false,
            )
            .expect("lut_mode run B");
        assert_eq!(out_a.len(), n_px * 3);
        assert_eq!(out_a, out_b, "lut_mode must be 100% deterministic");

        // 1. Pixel-neighbor independence: shuffle pixels, simulate, unshuffle -> identical!
        let perm: Vec<usize> = (0..n_px).map(|i| (i * 19 + 7) % n_px).collect();
        let mut shuffled = vec![0.0f32; n_px * 3];
        for (dst_i, &src_i) in perm.iter().enumerate() {
            shuffled[3 * dst_i..3 * dst_i + 3].copy_from_slice(&patches[3 * src_i..3 * src_i + 3]);
        }
        let out_shuf = eng
            .simulate_f32_plane(
                &gpu,
                h,
                w,
                &shuffled,
                make_noisy_lut_params(),
                PipelineTap::PrintRgb,
                false,
            )
            .expect("lut_mode shuffled");
        let mut max_shuf_diff = 0.0f32;
        for (dst_i, &src_i) in perm.iter().enumerate() {
            for c in 0..3 {
                let d = (out_shuf[3 * dst_i + c] - out_a[3 * src_i + c]).abs();
                max_shuf_diff = max_shuf_diff.max(d);
            }
        }
        assert!(
            max_shuf_diff <= 1e-6,
            "lut_mode violated pixel-neighbor independence: max_diff={max_shuf_diff:.3e}"
        );

        // 2. Image-global independence (`3bb2c2d` 500.0 hot pixel test):
        let mut hot = patches.clone();
        hot[0] = 500.0;
        hot[1] = 500.0;
        hot[2] = 500.0;
        let out_hot = eng
            .simulate_f32_plane(
                &gpu,
                h,
                w,
                &hot,
                make_noisy_lut_params(),
                PipelineTap::PrintRgb,
                false,
            )
            .expect("lut_mode hot pixel");
        let mut max_hot_diff = 0.0f32;
        for idx in 3..(n_px * 3) {
            max_hot_diff = max_hot_diff.max((out_hot[idx] - out_a[idx]).abs());
        }
        assert!(
            max_hot_diff <= 1e-6,
            "lut_mode violated image-global independence under 500.0 hot pixel: max_diff={max_hot_diff:.3e}"
        );
        println!(
            "[spk-engine] lut_mode parity: PASS (shuffle_max={max_shuf_diff:.3e}, hot_pixel_max={max_hot_diff:.3e})"
        );
    }

    #[test]
    fn neutral_print_filters_wire_defaults_and_bw_wratten_multigrade_grades() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        // 1. Verify `default_wire_payload(true)` preserves calibrated neutral_print_filters from database:
        {
            let wire_portra = default_wire_payload(true);
            let p_portra = eng
                .build_params_from_wire(&wire_portra, true)
                .expect("build_params_from_wire portra");
            assert!(p_portra.settings.neutral_print_filters_from_database);
            assert!(
                (p_portra.enlarger.m_filter_neutral - 51.568_014_684_954_96).abs() < 1e-6
                    && (p_portra.enlarger.y_filter_neutral - 52.534_004_223_495_96).abs() < 1e-6,
                "Portra 400 neutral filters clobbered: ({}, {})",
                p_portra.enlarger.m_filter_neutral,
                p_portra.enlarger.y_filter_neutral
            );

            let mut wire_v3 = default_wire_payload(true);
            wire_v3.insert("film_stock".into(), Value::from("kodak_vision3_500t"));
            let p_v3 = eng
                .build_params_from_wire(&wire_v3, true)
                .expect("build_params_from_wire vision3");
            assert!(p_v3.settings.neutral_print_filters_from_database);
            assert!(
                (p_v3.enlarger.m_filter_neutral - 29.297_670_229_860_46).abs() < 1e-6
                    && (p_v3.enlarger.y_filter_neutral - 35.395_462_500_721).abs() < 1e-6,
                "Vision3 500T neutral filters clobbered: ({}, {})",
                p_v3.enlarger.m_filter_neutral,
                p_v3.enlarger.y_filter_neutral
            );

            // Regression test (`#14-2`): single-channel `y_filter_neutral` edit via `set_params_delta`
            // must not retain stale DB `m_filter_neutral` (51.57), and resetting `y_filter_neutral`
            // back to schema default `55.0` must restore automatic DB neutral filters:
            let tiny_src = upload_rgba16f_handle(&gpu, 4, 4, &vec![0.184f32; 4 * 4 * 3], "nf-delta-src");
            let nf_sess = eng
                .open_device_frame(&gpu, &tiny_src, &Value::Object(default_wire_payload(true)).to_string())
                .expect("open nf_sess");
            eng.set_params_delta(nf_sess, r#"{"y_filter_neutral": 68.0}"#)
                .expect("single-channel y_filter_neutral override");
            {
                let s_arc = eng.get_session(nf_sess).unwrap();
                let s = s_arc.lock();
                assert!(!s.params.settings.neutral_print_filters_from_database);
                assert!(
                    (s.params.enlarger.c_filter_neutral - 0.0).abs() < 1e-9
                        && (s.params.enlarger.m_filter_neutral - 65.0).abs() < 1e-9
                        && (s.params.enlarger.y_filter_neutral - 68.0).abs() < 1e-9,
                    "single-channel delta leaked stale DB m_filter_neutral: ({}, {}, {})",
                    s.params.enlarger.c_filter_neutral,
                    s.params.enlarger.m_filter_neutral,
                    s.params.enlarger.y_filter_neutral
                );
            }
            eng.set_params_delta(nf_sess, r#"{"y_filter_neutral": 55.0}"#)
                .expect("reset y_filter_neutral back to 55.0");
            {
                let s_arc = eng.get_session(nf_sess).unwrap();
                let s = s_arc.lock();
                assert!(
                    s.params.settings.neutral_print_filters_from_database,
                    "resetting y_filter_neutral to 55.0 must re-enable DB neutral filters"
                );
                assert!(
                    (s.params.enlarger.m_filter_neutral - 51.568_014_684_954_96).abs() < 1e-6
                        && (s.params.enlarger.y_filter_neutral - 52.534_004_223_495_96).abs() < 1e-6,
                    "DB Portra 400 neutral filters not restored after reset: ({}, {})",
                    s.params.enlarger.m_filter_neutral,
                    s.params.enlarger.y_filter_neutral
                );
            }
            eng.release_session(nf_sess);
        }

        // 2. B&W Film (`kodak_tri_x_400`) + Wratten Camera Filters (`w25` Red vs `w58` Green):
        let rg_patches = [0.55f32, 0.04, 0.04, 0.04, 0.55, 0.04]; // pixel 0 = red, pixel 1 = green
        let run_bw_filter = |flt: &str| -> ([f32; 3], [f32; 3]) {
            let mut p = init_params(
                eng.locator(),
                "kodak_tri_x_400",
                "ilford_multigrade_iv_rc",
                eng.neutral_filters(),
            )
            .expect("init_params bw");
            p.camera.auto_exposure = false;
            p.camera.filter = flt.to_owned();
            p.io.input_color_space = "sRGB".to_owned();
            p.io.input_cctf_decoding = false;
            p.io.output_color_space = "sRGB".to_owned();
            p.io.output_cctf_encoding = true;
            p.debug.deactivate_spatial_effects = true;
            p.debug.deactivate_stochastic_effects = true;
            digest(&mut p, eng.neutral_filters());
            let out = eng
                .simulate_f32_plane(&gpu, 1, 2, &rg_patches, p, PipelineTap::PrintRgb, false)
                .expect("simulate bw");
            ([out[0], out[1], out[2]], [out[3], out[4], out[5]])
        };
        let (red_w25, grn_w25) = run_bw_filter("w25");
        let (red_w58, grn_w58) = run_bw_filter("w58");
        assert!(
            (red_w25[0] - red_w25[1]).abs() < 2e-3 && (red_w25[1] - red_w25[2]).abs() < 2e-3,
            "B&W Multigrade print must be neutral monochrome: {red_w25:?}"
        );
        assert!(
            red_w25[1] > grn_w25[1] + 0.15,
            "Wratten 25 (red filter) must print red brighter than green: red={} vs green={}",
            red_w25[1],
            grn_w25[1]
        );
        assert!(
            grn_w58[1] > red_w58[1] + 0.15,
            "Wratten 58 (green filter) must print green brighter than red: green={} vs red={}",
            grn_w58[1],
            red_w58[1]
        );

        // 3. Ilford Multigrade IV RC Contrast Grades `00..5` (`paper_grades.json`):
        let grades_obj = eng
            .paper_grades()
            .get("grades")
            .and_then(Value::as_object)
            .expect("paper_grades.json grades");
        // 3-patch exposure probe: -1 EV shadow, 0 EV midgray (0.184), +1 EV highlight
        let bw_probe = [
            0.092f32, 0.092, 0.092, // shadow (-1 EV)
            0.184, 0.184, 0.184, // midgray (0 EV)
            0.368, 0.368, 0.368, // highlight (+1 EV)
        ];
        let mut prev_span = -1.0f32;
        let mut midgrays = Vec::new();
        for g_name in ["00", "0", "1", "2", "3", "4", "5"] {
            let g_spec = grades_obj.get(g_name).expect(g_name);
            let m_cc = g_spec["m_filter_neutral"].as_f64().unwrap();
            let y_cc = g_spec["y_filter_neutral"].as_f64().unwrap();
            let p_exp = g_spec["print_exposure"].as_f64().unwrap();

            let mut wire = default_wire_payload(true);
            wire.insert("film_stock".into(), Value::from("kodak_tri_x_400"));
            wire.insert("print_stock".into(), Value::from("ilford_multigrade_iv_rc"));
            wire.insert("auto_exposure".into(), Value::Bool(false));
            wire.insert("input_color_space".into(), Value::from("sRGB"));
            wire.insert("input_cctf_decoding".into(), Value::Bool(false));
            wire.insert("output_color_space".into(), Value::from("sRGB"));
            wire.insert("output_cctf_encoding".into(), Value::Bool(false));
            wire.insert("c_filter_neutral".into(), Value::from(0.0));
            wire.insert("m_filter_neutral".into(), Value::from(m_cc));
            wire.insert("y_filter_neutral".into(), Value::from(y_cc));
            wire.insert("print_exposure".into(), Value::from(p_exp));
            let mut p = eng
                .build_params_from_wire(&wire, true)
                .expect("multigrade wire");
            assert!(
                !p.settings.neutral_print_filters_from_database,
                "explicit Multigrade grade {g_name} must override DB neutral filters"
            );
            p.debug.deactivate_spatial_effects = true;
            p.debug.deactivate_stochastic_effects = true;
            digest(&mut p, eng.neutral_filters());

            let out = eng
                .simulate_f32_plane(&gpu, 1, 3, &bw_probe, p, PipelineTap::PrintRgb, false)
                .expect("simulate multigrade");
            let y_lo = out[1];
            let y_mid = out[4];
            let y_hi = out[7];
            let span = y_hi - y_lo;
            assert!(
                span > prev_span,
                "Multigrade contrast span must increase strictly with grade ({g_name}: {span:.4} <= {prev_span:.4})"
            );
            prev_span = span;
            midgrays.push(y_mid);
        }
        let mg_min = midgrays.iter().cloned().fold(f32::INFINITY, f32::min);
        let mg_max = midgrays.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!(
            (mg_max - mg_min) < 0.04,
            "Multigrade speed compensation should hold midgray tightly across 00..5: {midgrays:?}"
        );
        println!(
            "[spk-engine] Multigrade 00..5 contrast & midgray lock: PASS (midgray_spread={:.4})",
            mg_max - mg_min
        );
    }

    #[test]
    fn slide_positive_scan_hdr_cineon_di_overscan_and_minilab_lut_parity() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        // 1. Positive Slide Scan (`fujifilm_velvia_100`) + Slide HDR headroom & `scan_film` invalidation:
        {
            let hi_ramp = [0.05f32, 0.05, 0.05, 0.184, 0.184, 0.184, 0.75, 0.75, 0.75, 2.5, 2.5, 2.5];
            let run_slide = |hdr_headroom: f64, stretch: bool| -> Vec<f32> {
                let mut p = init_params(
                    eng.locator(),
                    "fujifilm_velvia_100",
                    "kodak_portra_endura",
                    eng.neutral_filters(),
                )
                .expect("velvia");
                p.camera.auto_exposure = false;
                p.io.scan_film = true;
                p.io.scan_hdr_headroom = hdr_headroom;
                p.io.scan_hdr_stretch = stretch;
                p.io.output_color_space = "ProPhoto RGB".to_owned();
                p.io.output_cctf_encoding = false;
                p.io.output_gamut_compress.active = false;
                p.debug.deactivate_spatial_effects = true;
                p.debug.deactivate_stochastic_effects = true;
                digest(&mut p, eng.neutral_filters());
                eng.simulate_f32_plane(&gpu, 1, 4, &hi_ramp, p, PipelineTap::PrintRgb, false)
                    .expect("velvia scan")
            };
            let sdr = run_slide(0.0, false);
            let hdr_unbounded = run_slide(3.0, false);
            let hdr_stretched = run_slide(3.0, true);
            assert!(
                sdr[1] < sdr[4] && sdr[4] < sdr[7] && sdr[7] < sdr[10],
                "positive slide direct scan must have monotonic positive luminance: {sdr:?}"
            );
            assert!(
                hdr_unbounded[10] > 1.8 * sdr[10]
                    && (hdr_unbounded[10] - hdr_unbounded[7]) > 2.0 * (sdr[10] - sdr[7]),
                "Slide HDR headroom=3.0 must lift highlight ceiling & separation: hdr={:?} vs sdr={:?}",
                hdr_unbounded,
                sdr
            );
            assert!(
                hdr_stretched[10] > sdr[10] && hdr_stretched[10] <= 1.0,
                "Slide HDR stretch=true must compress lifted highlights within SDR [0,1]: {:?}",
                hdr_stretched
            );

            // Session test: toggling `scan_film` on positive slide with `scan_hdr_headroom > 1.0` must retire negative:
            let src = upload_rgba16f_handle(&gpu, 8, 8, &vec![2.5f32; 8 * 8 * 3], "velvia-hdr-sess");
            let mut wire = default_wire_payload(true);
            wire.insert("film_stock".into(), Value::from("fujifilm_velvia_100"));
            wire.insert("scan_film".into(), Value::Bool(false));
            wire.insert("scan_hdr_headroom".into(), Value::from(3.0));
            wire.insert("scan_hdr_stretch".into(), Value::Bool(true));
            wire.insert("auto_exposure".into(), Value::Bool(false));
            let sess = eng
                .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
                .expect("open velvia");
            let _ = eng.render(&gpu, sess, RenderTier::Full).unwrap();
            eng.set_params_delta(sess, r#"{"scan_film": true}"#)
                .expect("toggle scan_film");
            let scan_reprint = eng.reprint(&gpu, sess, RenderTier::Full).unwrap();
            let px_reprint = readback_rgba16f(&gpu, &scan_reprint);
            let fresh = eng.render(&gpu, sess, RenderTier::Full).unwrap();
            let px_fresh = readback_rgba16f(&gpu, &fresh);
            assert!(
                (px_reprint[0][1] - px_fresh[0][1]).abs() < 1e-3,
                "toggling scan_film on Slide HDR must rebuild Stage 1A curves ({:?} vs {:?})",
                px_reprint[0],
                px_fresh[0]
            );
            eng.release_session(sess);
        }

        // 2. Cineon DI + Overscan (`spk_overscan_light`) + `blue_compensation`:
        {
            let w = 240u32;
            let h = 160u32; // exact 3:2 135 gate aspect
            let mut rgb = vec![0.184f32; (w * h * 3) as usize];
            // Place a saturated blue patch in the center to verify `digital_intermediate_blue_compensation`:
            for y in 60..100 {
                for x in 100..140 {
                    let i = (y * w + x) as usize;
                    rgb[3 * i] = 0.02;
                    rgb[3 * i + 1] = 0.05;
                    rgb[3 * i + 2] = 0.65;
                }
            }
            let src = upload_rgba16f_handle(&gpu, w, h, &rgb, "di-overscan-src");
            let mut wire = default_wire_payload(true);
            wire.insert("film_stock".into(), Value::from("kodak_vision3_500t"));
            wire.insert("digital_intermediate".into(), Value::Bool(true));
            wire.insert("digital_intermediate_blue_compensation".into(), Value::Bool(false));
            wire.insert("overscan_active".into(), Value::Bool(true));
            wire.insert("overscan_format".into(), Value::from("135"));
            wire.insert("overscan_mode".into(), Value::from("strip"));
            wire.insert("overscan_holes".into(), Value::from("white"));
            wire.insert("overscan_carrier".into(), Value::from("black"));
            wire.insert("grain_active".into(), Value::Bool(false));
            let sess = eng
                .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
                .expect("open DI overscan");

            let out_white = eng.render(&gpu, sess, RenderTier::Full).expect("DI white holes");
            let px_white = readback_rgba16f(&gpu, &out_white);
            assert!(
                px_white
                    .iter()
                    .all(|p| p[0] >= 0.0 && p[0] <= 1.0 && p[1] >= 0.0 && p[1] <= 1.0 && p[2] >= 0.0 && p[2] <= 1.0),
                "Cineon DI + Overscan values must stay strictly in [0, 1]"
            );
            // Cineon 10-bit normalized reference levels: linear black 0.0 -> 95/1023, linear white 1.0 -> 685/1023
            let cineon_black = (setup::di_minilab::DI_CINEON_BLACK / setup::di_minilab::DI_CINEON_MAX) as f32;
            let cineon_white = (setup::di_minilab::DI_CINEON_WHITE / setup::di_minilab::DI_CINEON_MAX) as f32;

            // Outer carrier row (`y == 0`) with `carrier == "black"` (linear 0.0) must encode to Cineon 95/1023:
            let carrier_black = px_white[(out_white.width / 2) as usize];
            assert!(
                (carrier_black[0] - cineon_black).abs() < 1.5e-3
                    && (carrier_black[1] - cineon_black).abs() < 1.5e-3
                    && (carrier_black[2] - cineon_black).abs() < 1.5e-3,
                "DI carrier='black' top border must be Cineon 95/1023 ({cineon_black:.5}), got {carrier_black:?}"
            );
            // Sprocket holes in the top perforation band (`holes == "white"`, linear 1.0) must encode to Cineon 685/1023:
            let max_top_band = px_white[..(out_white.width as usize) * (out_white.height as usize / 4)]
                .iter()
                .map(|p| p[0].min(p[1]).min(p[2]))
                .fold(0.0f32, f32::max);
            assert!(
                (max_top_band - cineon_white).abs() < 3e-3,
                "DI overscan white sprocket holes must encode to Cineon 685/1023 ({cineon_white:.5}), got {max_top_band:.5}"
            );

            // Switch to `holes = "black"`, `carrier = "open"`, and enable `blue_compensation`:
            eng.set_params_delta(
                sess,
                r#"{"overscan_holes": "black", "overscan_carrier": "open", "digital_intermediate_blue_compensation": true}"#,
            )
            .expect("delta DI black holes + open carrier");
            let out_open = eng.render(&gpu, sess, RenderTier::Full).expect("DI open carrier");
            let px_open = readback_rgba16f(&gpu, &out_open);
            let carrier_open = px_open[(out_open.width / 2) as usize];
            assert!(
                (carrier_open[0] - cineon_white).abs() < 1.5e-3
                    && (carrier_open[1] - cineon_white).abs() < 1.5e-3
                    && (carrier_open[2] - cineon_white).abs() < 1.5e-3,
                "DI carrier='open' top border must be Cineon 685/1023 ({cineon_white:.5}), got {carrier_open:?}"
            );
            // Black sprocket holes inside the perforation row (`y ~ 12%` of strip height) must encode to Cineon 95/1023:
            let perf_band_start = (out_open.width as usize) * (out_open.height as usize / 16);
            let perf_band_end = (out_open.width as usize) * (out_open.height as usize / 5);
            let min_perf_band = px_open[perf_band_start..perf_band_end]
                .iter()
                .map(|p| p[0].max(p[1]).max(p[2]))
                .fold(1.0f32, f32::min);
            assert!(
                (min_perf_band - cineon_black).abs() < 1.5e-3,
                "DI overscan black sprocket holes must encode to Cineon 95/1023 ({cineon_black:.5}), got {min_perf_band:.5}"
            );
            let center_idx = ((out_white.height / 2) * out_white.width + (out_white.width / 2)) as usize;
            let blue_diff = (px_open[center_idx][0] - px_white[center_idx][0]).abs()
                + (px_open[center_idx][1] - px_white[center_idx][1]).abs()
                + (px_open[center_idx][2] - px_white[center_idx][2]).abs();
            assert!(
                blue_diff > 1e-3,
                "digital_intermediate_blue_compensation must shift saturated blue Cineon code values (diff={blue_diff:.3e})"
            );
            eng.release_session(sess);
        }

        // 3. `65^3` Minilab LUT + Optical Toe Guard + Live Enlarger Shifts:
        {
            let patches = [
                0.002f32, 0.002, 0.002, // deep toe shadow
                0.184, 0.184, 0.184, // midgray
                0.45, 0.25, 0.18, // warm skin tone
                6.0, 6.0, 6.0, // extreme highlight (optical toe guard region)
            ];
            let run_minilab = |print_exp: f64, m_shift: f64, preflash: f64| -> Vec<f32> {
                let mut p = init_params(
                    eng.locator(),
                    "kodak_portra_400",
                    "kodak_portra_endura",
                    eng.neutral_filters(),
                )
                .expect("init minilab");
                p.camera.auto_exposure = false;
                p.enlarger.filter_shift_scale = 60.0;
                p.enlarger.print_exposure = print_exp;
                p.enlarger.m_filter_shift = m_shift;
                p.enlarger.preflash_exposure = preflash;
                p.debug.deactivate_spatial_effects = true;
                p.debug.deactivate_stochastic_effects = true;
                digest(&mut p, eng.neutral_filters());
                eng.simulate_f32_plane(&gpu, 1, 4, &patches, p, PipelineTap::PrintRgb, false)
                    .expect("simulate minilab")
            };
            let base = run_minilab(1.0, 0.0, 0.0);
            let darker = run_minilab(1.35, 0.0, 0.0);
            let m_plus = run_minilab(1.0, 0.35, 0.0);
            let preflashed = run_minilab(1.0, 0.0, 0.08);
            assert!(base.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
            assert!(
                darker[4] < base[4] - 0.03,
                "higher enlarger print_exposure on negative paper must darken midtones ({} vs {})",
                darker[4],
                base[4]
            );
            assert!(
                (m_plus[4] - base[4]).abs() > 0.01,
                "m_filter_shift must shift green channel on 65^3 Minilab path"
            );
            assert!(
                preflashed[10] < base[10],
                "preflash_exposure must add highlight density / lower highlight reflectance ({} vs {})",
                preflashed[10],
                base[10]
            );
        }
    }

    #[test]
    fn cam16ucs_and_oklch_gamut_compression_black_anchor_and_cusp_bounds() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");
        let backend = eng.backend_for(&gpu).expect("backend");

        // Direct GPU test of `spk_xyz_cam16_compress_fused` vs `spk_xyz_oklch_compress_fused` at pure black XYZ=[0,0,0]
        // and extreme wide-gamut ProPhoto primaries (`6ec371b` one-sided lightness compression guard!):
        let m_pro_to_xyz = eng
            .colour()
            .matrix_rgb_to_xyz("ProPhoto RGB", None, "CAT02")
            .expect("ProPhoto->XYZ");
        let pro_samples = [
            [0.0, 0.0, 0.0],       // pure black
            [1.0, 0.0, 0.0],       // saturated ProPhoto red (far outside sRGB)
            [0.0, 1.0, 0.0],       // saturated ProPhoto green (imaginary primary outside sRGB)
            [0.0, 0.0, 1.0],       // saturated ProPhoto blue
            [1.35, 1.35, 1.35],    // super-white > 1.0
        ];
        let mut xyz_in = Vec::with_capacity(pro_samples.len() * 3);
        for rgb in pro_samples {
            let xyz = m_pro_to_xyz.apply(rgb);
            xyz_in.extend_from_slice(&[xyz[0] as f32, xyz[1] as f32, xyz[2] as f32]);
        }
        let plane_in = backend.alloc_plane(1, pro_samples.len() as u32, 3);
        gpu.queue
            .write_buffer(plane_in.buf.buffer(), 0, bytemuck::cast_slice(&xyz_in));

        // 1. Production CAM16-UCS (`output_default`, one-sided lightness compression):
        let mut p_cam16 = init_params(
            eng.locator(),
            "kodak_portra_400",
            "kodak_portra_endura",
            eng.neutral_filters(),
        )
        .expect("init cam16");
        p_cam16.io.output_color_space = "sRGB".to_owned();
        p_cam16.io.output_gamut_compress = setup::cam16::GamutCompressSpec::output_default();
        let pipe_cam16 = BuiltPipeline::build(
            &backend,
            eng.locator(),
            eng.blob(),
            eng.colour(),
            eng.setup_cache(),
            p_cam16,
            false,
        )
        .expect("build pipe_cam16");
        let out_cam16 = pipe_cam16
            .compress_xyz_for_test(&backend, &gpu, &plane_in)
            .expect("compress_xyz_for_test cam16");
        let cam16_rgb = backend.read_plane(&gpu, &out_cam16).expect("read cam16");
        assert!(
            cam16_rgb[0].abs() <= 1e-7 && cam16_rgb[1].abs() <= 1e-7 && cam16_rgb[2].abs() <= 1e-7,
            "one-sided CAM16-UCS lightness compression (`6ec371b`) must keep black [0,0,0] exact: {:?}",
            &cam16_rgb[0..3]
        );
        for (idx, chunk) in cam16_rgb.chunks_exact(3).enumerate() {
            assert!(
                chunk.iter().all(|&v| v.is_finite() && (-1e-4..=1.0001).contains(&v)),
                "CAM16-UCS sample {idx} out of sRGB [0,1]^3 bounds: {chunk:?}"
            );
        }
        assert!(cam16_rgb[3] > cam16_rgb[4] && cam16_rgb[3] > cam16_rgb[5]); // Red stays red
        assert!(cam16_rgb[7] > cam16_rgb[6] && cam16_rgb[7] > cam16_rgb[8]); // Green stays green
        assert!(cam16_rgb[11] > cam16_rgb[9] && cam16_rgb[11] > cam16_rgb[10]); // Blue stays blue

        // 2. Also verify one-sided OkLch (`two_sided_lightness_knee = false`) anchors black at 0,
        // while legacy two-sided OkLch (`oklch_npz_baseline`) lifts black > 0:
        let mut p_ok1 = init_params(
            eng.locator(),
            "kodak_portra_400",
            "kodak_portra_endura",
            eng.neutral_filters(),
        )
        .expect("init oklch1");
        p_ok1.io.output_color_space = "sRGB".to_owned();
        p_ok1.io.output_gamut_compress = setup::cam16::GamutCompressSpec::oklch_npz_baseline();
        p_ok1.io.output_gamut_compress.two_sided_lightness_knee = false;
        let pipe_ok1 = BuiltPipeline::build(
            &backend,
            eng.locator(),
            eng.blob(),
            eng.colour(),
            eng.setup_cache(),
            p_ok1.clone(),
            false,
        )
        .expect("build pipe_ok1");
        let out_ok1 = pipe_ok1
            .compress_xyz_for_test(&backend, &gpu, &plane_in)
            .expect("compress_xyz_for_test oklch1");
        let ok_rgb = backend.read_plane(&gpu, &out_ok1).expect("read oklch1");
        assert!(
            ok_rgb[0].abs() <= 1e-7 && ok_rgb[1].abs() <= 1e-7 && ok_rgb[2].abs() <= 1e-7,
            "one-sided OkLch lightness compression must keep black [0,0,0] exact: {:?}",
            &ok_rgb[0..3]
        );

        let mut p_ok2 = p_ok1;
        p_ok2.io.output_gamut_compress.two_sided_lightness_knee = true;
        let pipe_ok2 = BuiltPipeline::build(
            &backend,
            eng.locator(),
            eng.blob(),
            eng.colour(),
            eng.setup_cache(),
            p_ok2,
            false,
        )
        .expect("build pipe_ok2");
        let out_ok2 = pipe_ok2
            .compress_xyz_for_test(&backend, &gpu, &plane_in)
            .expect("compress_xyz_for_test oklch2");
        let ok2_rgb = backend.read_plane(&gpu, &out_ok2).expect("read oklch2");
        assert!(
            ok2_rgb[1] > 1e-5,
            "two-sided OkLch baseline mode expected legacy shadow lift at 0, got {:?}",
            &ok2_rgb[0..3]
        );
    }

    #[test]
    fn physics_couplers_halation_grain_ae_and_disk_checkpoint_overscan_roundtrip() {
        let _gpu_guard = gpu_test_guard();
        let gpu = GpuContext::new_headless().expect("headless GpuContext");
        let eng = SpkDarkroomEngine::new(make_locator()).expect("engine");

        // 1. DIR Couplers (interlayer color saturation & spatial Eberhard edge effect):
        {
            let w = 32u32;
            let h = 8u32;
            let mut step_img = Vec::with_capacity((w * h * 3) as usize);
            for _y in 0..h {
                for x in 0..w {
                    if x < w / 2 {
                        step_img.extend_from_slice(&[0.06f32, 0.06, 0.06]);
                    } else {
                        step_img.extend_from_slice(&[0.55f32, 0.12, 0.08]);
                    }
                }
            }
            let run_dc = |active: bool, diff_um: f64| -> Vec<f32> {
                let mut p = init_params(
                    eng.locator(),
                    "kodak_portra_400",
                    "kodak_portra_endura",
                    eng.neutral_filters(),
                )
                .unwrap();
                p.camera.auto_exposure = false;
                p.camera.film_format_mm = 0.5; // 500 um crop -> 15.6 um/px so 40 um diffusion = 2.56 px
                p.film_render.halation.active = false;
                p.film_render.grain.active = false;
                p.film_render.dir_couplers.active = active;
                p.film_render.dir_couplers.amount = 1.5;
                p.film_render.dir_couplers.diffusion_size_um = diff_um;
                digest(&mut p, eng.neutral_filters());
                p.film_render.dir_couplers.diffusion_size_um = diff_um;
                eng.simulate_f32_plane(&gpu, h, w, &step_img, p, PipelineTap::CmyFilm, true)
                    .unwrap()
            };
            let cmy_off = run_dc(false, 0.0);
            let cmy_nodiff = run_dc(true, 0.0);
            let cmy_spatial = run_dc(true, 40.0);
            // Far inside chromatic half (`x = 28, y = 4`), active DIR couplers alter interlayer C-M separation:
            let far = (4 * w + 28) as usize * 3;
            let sep_off = cmy_off[far] - cmy_off[far + 1];
            let sep_on = cmy_nodiff[far] - cmy_nodiff[far + 1];
            assert!(
                (sep_on - sep_off).abs() > 1e-3,
                "DIR couplers must modulate interlayer C-M density separation ({sep_off} vs {sep_on})"
            );
            // Right at the step boundary (`x = 16, y = 4`), spatial coupler diffusion creates Eberhard overshoot:
            let edge = (4 * w + 16) as usize * 3;
            assert!(
                (cmy_spatial[edge] - cmy_nodiff[edge]).abs() > 1e-3,
                "Spatial DIR coupler diffusion must create Eberhard border density shift at step edge"
            );
        }

        // 2. Halation & Rem-Jet Removed (`antihalation_removed` back-reflection):
        {
            let w = 48u32;
            let h = 48u32;
            let mut spot = vec![0.01f32; (w * h * 3) as usize];
            for y in 22..26 {
                for x in 22..26 {
                    let i = (y * w + x) as usize;
                    spot[3 * i] = 12.0;
                    spot[3 * i + 1] = 12.0;
                    spot[3 * i + 2] = 12.0;
                }
            }
            let run_hal = |hal_on: bool, remjet_off: bool| -> Vec<f32> {
                let mut p = init_params(
                    eng.locator(),
                    "kodak_vision3_500t",
                    "kodak_portra_endura",
                    eng.neutral_filters(),
                )
                .unwrap();
                p.camera.auto_exposure = false;
                p.camera.film_format_mm = 2.4; // 50 um/px crop so 5 px = 250 um (~2x 120 um base thickness)
                p.film_render.grain.active = false;
                p.film_render.dir_couplers.active = false;
                p.film_render.halation.active = hal_on;
                p.film_render.halation.antihalation_removed = remjet_off;
                p.film_render.halation.headroom_ev = 0.0;
                digest(&mut p, eng.neutral_filters());
                eng.simulate_f32_plane(&gpu, h, w, &spot, p, PipelineTap::LogEFilm, true)
                    .unwrap()
            };
            let loge_off = run_hal(false, false);
            let loge_strong = run_hal(true, false); // Vision3 strong rem-jet
            let loge_no_ah = run_hal(true, true); // CineStill-style rem-jet removed (`back_reflection = true`)
            let halo_px = (24 * w + 17) as usize * 3; // 5 px outside bright spot
            let red_lift_strong = loge_strong[halo_px] - loge_off[halo_px];
            let red_lift_no_ah = loge_no_ah[halo_px] - loge_off[halo_px];
            let blu_lift_no_ah = loge_no_ah[halo_px + 2] - loge_off[halo_px + 2];
            assert!(
                red_lift_no_ah > red_lift_strong + 0.15 && red_lift_no_ah > blu_lift_no_ah + 0.20,
                "Rem-jet removal must produce strong red-dominant back-reflection halation (no_ah_R=+{red_lift_no_ah:.3}, strong_R=+{red_lift_strong:.3}, no_ah_B=+{blu_lift_no_ah:.3})"
            );
        }

        // 3. Grain determinism (`film_seed`) + 3-sublayer vs simple mode:
        {
            let flat = vec![0.184f32; 32 * 32 * 3];
            let run_grain = |seed: i32, sublayers: bool| -> Vec<f32> {
                let mut p = init_params(
                    eng.locator(),
                    "kodak_portra_400",
                    "kodak_portra_endura",
                    eng.neutral_filters(),
                )
                .unwrap();
                p.camera.auto_exposure = false;
                p.camera.film_format_mm = 0.5; // 500 um crop -> 15.6 um/px so 40 um diffusion = 2.56 px
                p.film_render.halation.active = false;
                p.film_render.dir_couplers.active = false;
                p.film_render.grain.active = true;
                p.film_render.grain.sublayers_active = sublayers;
                p.settings.film_seed = seed;
                digest(&mut p, eng.neutral_filters());
                eng.simulate_f32_plane(&gpu, 32, 32, &flat, p, PipelineTap::CmyFilm, true)
                    .unwrap()
            };
            let g42_a = run_grain(42, true);
            let g42_b = run_grain(42, true);
            let g43 = run_grain(43, true);
            let g_simple = run_grain(42, false);
            assert_eq!(g42_a, g42_b, "fixed film_seed=42 must produce bit-identical grain");
            assert_ne!(g42_a, g43, "different film_seed must produce distinct grain");
            let mean_s: f64 = g_simple.iter().map(|&v| v as f64).sum::<f64>() / (g_simple.len() as f64);
            let var_s: f64 = g_simple
                .iter()
                .map(|&v| {
                    let d = (v as f64) - mean_s;
                    d * d
                })
                .sum::<f64>()
                / (g_simple.len() as f64);
            assert!(
                var_s.sqrt() > 1e-3,
                "spk_grain_simple must produce non-zero density std-dev, got {}",
                var_s.sqrt()
            );
        }

        // 4. All 7 Auto-Exposure Metering Modes:
        {
            let backend = eng.backend_for(&gpu).unwrap();
            let w = 32u32;
            let h = 32u32;
            let mut center_bright = vec![0.03f32; (w * h * 3) as usize];
            for y in 12..20 {
                for x in 12..20 {
                    let i = (y * w + x) as usize;
                    center_bright[3 * i] = 1.6;
                    center_bright[3 * i + 1] = 1.6;
                    center_bright[3 * i + 2] = 1.6;
                }
            }
            let plane = backend.alloc_plane(h, w, 3);
            gpu.queue
                .write_buffer(plane.buf.buffer(), 0, bytemuck::cast_slice(&center_bright));
            let p = init_params(
                eng.locator(),
                "kodak_portra_400",
                "kodak_portra_endura",
                eng.neutral_filters(),
            )
            .unwrap();
            let pipe = BuiltPipeline::build(
                &backend,
                eng.locator(),
                eng.blob(),
                eng.colour(),
                eng.setup_cache(),
                p,
                false,
            )
            .unwrap();
            let evs = pipe.measure_meter_evs(&backend, &gpu, &plane).unwrap();
            for m in [
                "balanced",
                "center",
                "protect_highlights",
                "protect_shadows",
                "center_weighted",
                "average",
                "median",
            ] {
                assert!(evs.of(m).is_finite(), "AE method {m} returned non-finite EV");
            }
            assert!(
                evs.protect_highlights <= evs.balanced && evs.balanced <= evs.protect_shadows,
                "AE ordering violated: ph={} <= bal={} <= ps={}",
                evs.protect_highlights,
                evs.balanced,
                evs.protect_shadows
            );
            assert!(
                evs.center < evs.balanced,
                "bright center spot must give lower EV boost in center meter ({} vs {})",
                evs.center,
                evs.balanced
            );
        }

        // 5. `pre_grain_key_for` completeness + `DiskCheckpoint` save/restore WITH `overscan_active = true`:
        {
            let base_p = init_params(
                eng.locator(),
                "kodak_portra_400",
                "kodak_portra_endura",
                eng.neutral_filters(),
            )
            .unwrap();
            let base_k = SpkDarkroomEngine::pre_grain_key_for(&base_p, 1600, 0);

            let mut mutations: Vec<(&str, Box<dyn FnOnce(&mut Params)>)> = vec![
                ("filter_uv", Box::new(|p| p.camera.filter_uv[0] = 1.0)),
                ("scene_lat_room", Box::new(|p| { p.camera.scene_latitude.active = true; p.camera.scene_latitude.highlight_room = 2.0; })),
                ("mist_strength", Box::new(|p| { p.camera.diffusion_filter.active = true; p.camera.diffusion_filter.strength = 0.7; })),
                ("lens_coma", Box::new(|p| { p.camera.lens_aberrations.active = true; p.camera.lens_aberrations.coma_um = 18.0; })),
                ("hal_scatter", Box::new(|p| p.film_render.halation.scatter_amount = 0.4)),
                ("hal_headroom", Box::new(|p| p.film_render.halation.headroom_ev = 2.0)),
                ("antihalation_removed", Box::new(|p| p.film_render.halation.antihalation_removed = true)),
                ("dir_diff_um", Box::new(|p| p.film_render.dir_couplers.diffusion_size_um = 35.0)),
                ("os_holes", Box::new(|p| p.film_render.overscan.holes = "black".to_owned())),
                ("os_carrier", Box::new(|p| p.film_render.overscan.carrier = "black".to_owned())),
                ("os_fog", Box::new(|p| p.film_render.overscan.fog = 2.0)),
                ("date_text", Box::new(|p| p.film_render.date_imprint.text = "'99  1  1".to_owned())),
                ("leak_kind", Box::new(|p| p.film_render.leak.kind = "wash".to_owned())),
                ("ref_optical", Box::new(|p| p.debug.reference_optical = true)),
            ];
            for (label, mutate) in mutations.drain(..) {
                let mut mp = base_p.clone();
                mutate(&mut mp);
                let mk = SpkDarkroomEngine::pre_grain_key_for(&mp, 1600, 0);
                assert_ne!(
                    mk, base_k,
                    "pre_grain_key_for failed to invalidate on '{label}'"
                );
            }
            assert_ne!(
                SpkDarkroomEngine::pre_grain_key_for(&base_p, 1600, 1),
                base_k,
                "pre_grain_key_for failed to invalidate on scene_layers_epoch"
            );

            // Real GPU DiskCheckpoint save + restore round-trip with `overscan_active = true`:
            let w = 180u32;
            let h = 120u32; // 3:2 135 gate
            let rgb = vec![0.184f32; (w * h * 3) as usize];
            let src = upload_rgba16f_handle(&gpu, w, h, &rgb, "ckpt-overscan-src");
            let mut wire = default_wire_payload(true);
            wire.insert("overscan_active".into(), Value::Bool(true));
            wire.insert("overscan_format".into(), Value::from("135"));
            wire.insert("overscan_mode".into(), Value::from("strip"));
            wire.insert("overscan_holes".into(), Value::from("white"));
            wire.insert("overscan_carrier".into(), Value::from("black"));
            wire.insert("grain_active".into(), Value::Bool(true));
            wire.insert("grain_seed".into(), Value::from(101));
            wire.insert("glare_active".into(), Value::Bool(false));
            let sess = eng
                .open_device_frame(&gpu, &src, &Value::Object(wire).to_string())
                .expect("open ckpt overscan");

            // Prime a pre-grain CmyFilm checkpoint into DiskCheckpoint for this session's exact key:
            let (sess_id_str, ckpt_key, pre_cmy_f32, cw, ch, a_ev) = {
                let backend = eng.backend_for(&gpu).unwrap();
                let s_arc = eng.get_session(sess).unwrap();
                let mut s = s_arc.lock();
                eng.ensure_pipeline(&backend, &mut s).unwrap();
                let ev = eng.ensure_meter_ev(&backend, &gpu, &mut s).unwrap();
                let (lensed, tier_long) =
                    eng.ensure_tier_lensed(&backend, &gpu, &mut s, RenderTier::Full).unwrap();
                let key = SpkDarkroomEngine::pre_grain_key_for(&s.params, tier_long, s.scene_layers_epoch);
                let mut no_grain = s.params.clone();
                no_grain.film_render.grain.active = false;
                let mut pre_pipe = BuiltPipeline::build(
                    &backend,
                    eng.locator(),
                    eng.blob(),
                    eng.colour(),
                    eng.setup_cache(),
                    no_grain,
                    false,
                )
                .unwrap();
                pre_pipe.set_source_long_edge(tier_long, s.source.h.max(s.source.w));
                let pre = pre_pipe
                    .run_film(
                        &backend,
                        &gpu,
                        eng.blob(),
                        eng.colour(),
                        &lensed,
                        ev,
                        None,
                        PipelineTap::CmyFilm,
                    )
                    .unwrap();
                let raw = backend.read_plane(&gpu, &pre).unwrap();
                (s.id_str.clone(), key, raw, pre.w, pre.h, pre_pipe.last_ae_ev)
            };
            DiskCheckpoint::shared().save(
                &sess_id_str,
                &ckpt_key,
                &pre_cmy_f32,
                CheckpointInfo {
                    w: cw,
                    h: ch,
                    applied_ev: a_ev,
                    prefix_ms: 50.0, // above 20 ms save threshold
                },
            );

            // Touch ONLY grain (`checkpoint_after_grain_edit = true`) so `render` takes the `DiskCheckpoint::restore` path!
            eng.set_params_delta(sess, r#"{"grain_amount": 0.75, "grain_seed": 202}"#)
                .expect("grain-only delta");
            let restored_out = eng
                .render(&gpu, sess, RenderTier::Full)
                .expect("render via DiskCheckpoint restore");
            assert_eq!((restored_out.width, restored_out.height), (cw, ch));
            let px_restored = readback_rgba16f(&gpu, &restored_out);

            // Release checkpoint and force a cold Stage 1A render with the exact same `grain_seed = 202`:
            DiskCheckpoint::shared().release(&sess_id_str);
            let cold_out = eng
                .render(&gpu, sess, RenderTier::Full)
                .expect("cold render without checkpoint");
            let px_cold = readback_rgba16f(&gpu, &cold_out);
            assert_eq!(px_restored.len(), px_cold.len());

            // Verify top carrier border is black and sprocket holes are white in the restored render,
            // and every pixel matches the cold render!
            let top_mid = px_restored[(cw / 2) as usize];
            assert!(
                top_mid[0] < 1e-3 && top_mid[1] < 1e-3 && top_mid[2] < 1e-3,
                "DiskCheckpoint restore with overscan lost black carrier border: {top_mid:?}"
            );
            let mut max_diff = 0.0f32;
            for (a, b) in px_restored.iter().zip(px_cold.iter()) {
                for c in 0..3 {
                    max_diff = max_diff.max((a[c] - b[c]).abs());
                }
            }
            assert!(
                max_diff < 2e-3,
                "DiskCheckpoint restore with overscan diverged from cold render: max_diff={max_diff:.4e}"
            );
            println!(
                "[spk-engine] DiskCheckpoint + Overscan roundtrip: PASS (max_diff={max_diff:.3e})"
            );

            eng.release_session(sess);
        }
    }
}
