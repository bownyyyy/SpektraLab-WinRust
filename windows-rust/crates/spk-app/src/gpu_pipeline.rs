//! Production Direct3D 12 / Vulkan Zero-Copy Viewport & Export Pipeline (`Phase 3` integration):
//! - Serializes `FrameEdit` into the exact 140-field `WIRE_SCHEMA_FIELDS` JSON map
//! - Maintains a persistent `GpuContext` + `SessionId` + `working_prophoto` + `proofed_p3` (`Rgba16Float`) cache so:
//!   1. **Layer 2 (`Edit`) changes only** -> skips `SpkDarkroomEngine`, `CineonView`, `OutputTransform`,
//!      and `GamutProof` (`0.0 ms` Layer-1 overhead), running ONLY `Layer2Kernel` (`< 1 ms`)
//!   2. **`PRINT` changes (`LiveMutableReprint` / `ReprintOnly`)** -> `engine.reprint(RenderTier::Live)` (`~6 ms`)
//!   3. **`SHOOT` changes (`ShootFullRebuild`)** -> `engine.render(RenderTier::Live)` + `scene_latitude`
//! - Shares the primary `GpuContext` across `AsyncViewportWorker` and `export_full_on_gpu` so GUI exports
//!   never instantiate a second GPU device or recompile shaders.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use half::f16;
use parking_lot::{Condvar, Mutex};
use serde_json::{json, Map, Value};
use uuid::Uuid;

use spk_contracts::catalog::OverscanCatalog;
use spk_contracts::gpu_types::{
    default_instance_descriptor, preferred_backends, GpuContext, GpuImageHandle, InvalidationKind,
    RenderTier,
};
use spk_contracts::model::{
    AutoExposureMethod, ConvexQuad, CropState, CubeLutData, ExportRecipe, FrameEdit, MaskGeometry,
    MaskLayer, MaskStage, PrintLayout, WatermarkStage,
};
use spk_contracts::traits::{
    BakedMaskGpu, ColorSpaceTarget, DarkroomEngine, DecodeRequest, ExportJob, ExportOutcome,
    GradingPipeline, HdrDisplayConfig, HdrSessionCurve, LatitudeReply, LatitudeRequest,
    MaskDetector, RawIoService, SceneMaskPlane, SessionId, SourceRendition, ViewportOutputGpu,
};
use spk_contracts::wire::{compute_wire_delta, default_wire_payload, find_wire_field};
use spk_contracts::SpkError;
use spk_grading::{
    canonical_plane_size, read_gpu_image_rgba_f32, BooleanFoldFamily, FoundMaskSet,
    SpkGradingPipeline, SpkMaskDetector,
};
use spk_io::SpkRawIoService;

use crate::sample_photo::EvaluatedFrame;

// ============================================================================
// Pure-Rust RFC 6234 SHA-256 Digest (zero external crate dependency)
// ============================================================================

#[derive(Clone)]
struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256State {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress_block(h: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            Self::compress_block(&mut self.h, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn update_u32(&mut self, v: u32) {
        self.update(&v.to_le_bytes());
    }

    fn update_f32(&mut self, v: f32) {
        self.update_u32(v.to_bits());
    }

    fn update_str(&mut self, s: &str) {
        self.update(&(s.len() as u32).to_le_bytes());
        self.update(s.as_bytes());
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress_block(&mut self.h, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.h, &self.buf);

        format!(
            "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
            self.h[0], self.h[1], self.h[2], self.h[3], self.h[4], self.h[5], self.h[6], self.h[7]
        )
    }
}

// ============================================================================
// Per-Engine `GpuContext` & Per-Device `SpkGradingPipeline` Registries
// ============================================================================
//
// The registry is a weak rendezvous between a live viewport cache and an export
// cache. It owns neither the engine nor any GPU/texture/pipeline. An allocator may
// reuse an engine address after its shell exits; a dead binding is never reused.
type GradingServices = (Arc<SpkGradingPipeline>, Arc<dyn MaskDetector>);

struct LiveGpuBinding {
    gpu: GpuContext,
    grading: Mutex<Option<GradingServices>>,
}
impl LiveGpuBinding {
    fn new(gpu: GpuContext) -> Self { Self { gpu, grading: Mutex::new(None) } }
    fn grading(&self) -> GradingServices {
        self.grading.lock().get_or_insert_with(|| (
            Arc::new(SpkGradingPipeline::new()), Arc::new(SpkMaskDetector::new()),
        )).clone()
    }
}

static ENGINE_GPU_REGISTRY: OnceLock<Mutex<HashMap<usize, std::sync::Weak<LiveGpuBinding>>>> = OnceLock::new();
fn bindings() -> &'static Mutex<HashMap<usize, std::sync::Weak<LiveGpuBinding>>> {
    ENGINE_GPU_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}
fn engine_key(engine: &dyn DarkroomEngine) -> usize {
    (engine as *const dyn DarkroomEngine as *const ()) as usize
}

// wgpu 30 CoreDevice equality compares only DeviceId inside an Instance. Independent
// instances can both create DeviceId(0,1). Compare the *actual* device backing the
// handles, not that local ID, adapter name, or the wrapper address (handles clone).
fn same_native_device(a: &wgpu::Device, b: &wgpu::Device) -> bool {
    if std::ptr::eq(a,b) { return true; }
    macro_rules! check_backend {
        ($api:ty) => {{
            // SAFETY: the guards are borrowed only for identity; we never call HAL,
            // retain a raw resource, mutate it or destroy it. Both wgpu handles live
            // throughout the comparison. Obtain one guard at a time.
            if let Some(addr) = unsafe { a.as_hal::<$api>() }.map(|g| std::ptr::from_ref(&*g)) {
                return unsafe { b.as_hal::<$api>() }.is_some_and(|g| std::ptr::eq(addr, &*g));
            }
        }};
    }
    #[cfg(windows)]
    check_backend!(wgpu::hal::api::Dx12);
    #[cfg(any(windows, target_os="linux", target_os="android"))]
    check_backend!(wgpu::hal::api::Vulkan);
    #[cfg(target_os="macos")]
    check_backend!(wgpu::hal::api::Metal);
    false // no trustworthy identity for another backend: never cross-bind its resources
}

fn bind_native(device: &wgpu::Device, queue: &wgpu::Queue, info: Option<wgpu::AdapterInfo>,
               engine: Option<&dyn DarkroomEngine>) -> Arc<LiveGpuBinding> {
    let mut map = bindings().lock();
    map.retain(|_, w| w.strong_count() > 0);
    let key = engine.map(engine_key);
    if let Some(existing) = key.and_then(|k| map.get(&k)).and_then(|w| w.upgrade()) {
        if same_native_device(existing.gpu.device.as_ref(), device) { return existing; }
    }
    let entry = Arc::new(LiveGpuBinding::new(GpuContext {
        device: Arc::new(device.clone()), queue: Arc::new(queue.clone()),
        adapter_info: info.unwrap_or_else(default_gpu_adapter_info),
    }));
    if let Some(k) = key { map.insert(k, Arc::downgrade(&entry)); }
    entry
}
fn export_binding(engine: &dyn DarkroomEngine) -> Result<Arc<LiveGpuBinding>, SpkError> {
    let key = engine_key(engine);
    if let Some(live) = bindings().lock().get(&key).and_then(|w| w.upgrade()) { return Ok(live); }
    // Device creation can be slow. Avoid holding the global lock, and recheck in
    // case the viewport installed a binding while the headless device was created.
    let candidate = Arc::new(LiveGpuBinding::new(GpuContext::new_headless()?));
    let mut map = bindings().lock();
    if let Some(live) = map.get(&key).and_then(|w| w.upgrade()) { return Ok(live); }
    map.retain(|_, w| w.strong_count() > 0);
    map.insert(key, Arc::downgrade(&candidate));
    Ok(candidate)
}

#[inline]
fn clamp_wire_f64(field: &str, val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    if let Some(spec) = find_wire_field(field) {
        if let Some((lo, hi)) = spec.range {
            return val.clamp(lo, hi);
        }
    }
    val
}

/// Converts [`FrameEdit`] into the validated 140-field engine wire JSON map (`WIRE_SCHEMA_FIELDS`).
pub fn build_wire_map_from_edit(edit: &FrameEdit, preview_long_edge: u32) -> Map<String, Value> {
    build_wire_map_from_edit_for_source(edit, preview_long_edge, 0, 0, None)
}

/// Converts [`FrameEdit`] into the 140-field wire JSON map, automatically center-fitting
/// `geometry_crop_{x,y,w,h}` to the active `OverscanFormat` gate aspect ratio (`FilmEdge.swift`)
/// when `edit.film_edge.active` is enabled on a non-gate-shaped source frame (e.g. `4:3` or `16:9`).
pub fn build_wire_map_from_edit_for_source(
    edit: &FrameEdit,
    preview_long_edge: u32,
    source_width: u32,
    source_height: u32,
    overscan_catalog: Option<&OverscanCatalog>,
) -> Map<String, Value> {
    let mut m = default_wire_payload(true);

    let set_f = |m: &mut Map<String, Value>, k: &str, v: f32| {
        m.insert(k.to_owned(), json!(clamp_wire_f64(k, v as f64)));
    };
    let set_i = |m: &mut Map<String, Value>, k: &str, v: i64| {
        let clamped = clamp_wire_f64(k, v as f64).round() as i64;
        m.insert(k.to_owned(), json!(clamped));
    };
    let set_b = |m: &mut Map<String, Value>, k: &str, v: bool| {
        m.insert(k.to_owned(), json!(v));
    };
    let set_s = |m: &mut Map<String, Value>, k: &str, v: &str| {
        m.insert(k.to_owned(), json!(v));
    };

    set_s(&mut m, "film_stock", &edit.film_stock);
    set_s(&mut m, "print_stock", &edit.print_stock);
    set_b(&mut m, "scan_film", edit.scan_film);
    set_b(&mut m, "digital_intermediate", edit.digital_intermediate);
    set_b(
        &mut m,
        "digital_intermediate_blue_compensation",
        edit.digital_intermediate_blue_compensation,
    );
    set_b(&mut m, "auto_exposure", edit.auto_exposure);
    let ae_str = match edit.auto_exposure_method {
        AutoExposureMethod::Balanced => "balanced",
        AutoExposureMethod::Center => "center",
        AutoExposureMethod::ProtectHighlights => "protect_highlights",
        AutoExposureMethod::ProtectShadows => "protect_shadows",
        AutoExposureMethod::CenterWeighted => "center_weighted",
        AutoExposureMethod::Average => "average",
        AutoExposureMethod::Median => "median",
    };
    set_s(&mut m, "auto_exposure_method", ae_str);
    set_f(&mut m, "exposure_compensation_ev", edit.exposure_compensation_ev);

    // Decode pre-film tone curve
    let scene_csv = edit.decode.decode_curve.to_scene_curve_csv();
    set_s(&mut m, "scene_curve", &scene_csv);

    // Enlarger & Print
    let e = &edit.enlarger;
    set_f(&mut m, "print_exposure", e.print_exposure);
    set_f(&mut m, "y_filter_shift", e.y_filter_shift);
    set_f(&mut m, "m_filter_shift", e.m_filter_shift);
    set_f(&mut m, "c_filter_neutral", e.c_filter_neutral);
    set_f(&mut m, "m_filter_neutral", e.m_filter_neutral);
    set_f(&mut m, "y_filter_neutral", e.y_filter_neutral);
    set_f(&mut m, "filter_shift_scale", e.filter_shift_scale);
    set_f(&mut m, "preflash_exposure", e.preflash_exposure);
    set_s(&mut m, "enlarger_illuminant", &e.illuminant);
    set_b(&mut m, "glare_active", e.glare_active);
    set_f(&mut m, "glare_amount", e.glare_amount);
    set_b(&mut m, "contrast_mask_active", e.contrast_mask_active);
    set_f(&mut m, "contrast_mask_highlights", e.contrast_mask_highlights);
    set_f(&mut m, "contrast_mask_shadows", e.contrast_mask_shadows);
    set_f(&mut m, "contrast_mask_core", e.contrast_mask_core);
    set_f(&mut m, "contrast_mask_scale", e.contrast_mask_scale);

    // Film Format & Effects
    let fx = &edit.effects;
    set_f(&mut m, "film_format_mm", fx.film_format_mm);
    set_b(&mut m, "grain_active", fx.grain_active);
    set_b(&mut m, "grain_sublayers_active", fx.grain_sublayers_active);
    set_f(&mut m, "grain_amount", fx.grain_amount);
    set_f(&mut m, "grain_softness_um", fx.grain_softness_um);
    set_i(&mut m, "grain_seed", fx.grain_seed as i64);
    set_b(&mut m, "halation_active", fx.halation_active);
    set_f(&mut m, "halation_amount", fx.halation_amount);
    set_f(&mut m, "halation_scatter_amount", fx.halation_scatter_amount);
    set_f(&mut m, "halation_boost_ev", fx.halation_boost_ev);
    set_f(&mut m, "halation_headroom_ev", fx.halation_headroom_ev);
    set_b(&mut m, "antihalation_removed", fx.antihalation_removed);
    set_b(&mut m, "dir_couplers_active", fx.dir_couplers_active);
    set_f(&mut m, "dir_couplers_amount", fx.dir_couplers_amount);
    set_f(&mut m, "density_curve_gamma", fx.density_curve_gamma);
    set_s(&mut m, "camera_filter", &fx.camera_filter);

    // Film Edge (Overscan)
    let fe = &edit.film_edge;
    set_b(&mut m, "overscan_active", fe.active);
    set_s(&mut m, "overscan_format", &fe.format);
    set_s(&mut m, "overscan_mode", &fe.mode);
    set_i(&mut m, "overscan_camera_seed", fe.camera_seed as i64);
    set_i(&mut m, "overscan_frame_seed", fe.frame_seed as i64);
    set_f(&mut m, "overscan_fog", fe.fog);
    set_f(&mut m, "overscan_leaks", fe.leaks);
    set_s(&mut m, "overscan_edge_text", &fe.edge_text);
    set_f(&mut m, "overscan_f_number", fe.f_number);
    set_s(&mut m, "overscan_gate", &fe.gate);
    set_s(&mut m, "overscan_holes", &fe.holes);
    set_i(&mut m, "overscan_frame_number", fe.frame_number as i64);
    set_s(&mut m, "overscan_carrier", &fe.carrier);
    set_b(&mut m, "overscan_pair", fe.pair);
    let perf = if matches!(fe.perforation.as_str(), "none" | "ks65") {
        fe.perforation.as_str()
    } else {
        "none"
    };
    set_s(&mut m, "overscan_perforation", perf);
    set_f(&mut m, "overscan_falloff", fe.falloff);

    // Date Back
    let db = &edit.date_back;
    set_b(&mut m, "date_imprint_active", db.active);
    set_s(&mut m, "date_imprint_text", &db.text);
    set_s(&mut m, "date_imprint_text_b", &db.text_b);
    set_s(&mut m, "date_imprint_data_text", &db.data_text);
    let data_pl = if matches!(db.data_placement.as_str(), "gap" | "perfs") {
        db.data_placement.as_str()
    } else {
        "gap"
    };
    set_s(&mut m, "date_imprint_data_placement", data_pl);
    set_s(&mut m, "date_imprint_data_leader", &db.data_leader);
    set_s(&mut m, "date_imprint_placement", &db.placement);
    set_f(&mut m, "date_imprint_ev", db.exposure_ev);
    set_s(&mut m, "date_imprint_style", &db.style);
    set_f(&mut m, "date_imprint_size", db.size);
    set_s(&mut m, "date_imprint_corner", &db.corner);
    set_f(&mut m, "date_imprint_inset_x", db.inset_x);
    set_f(&mut m, "date_imprint_inset_y", db.inset_y);

    // Light Leak & Edge Burn
    let lk = &edit.leak;
    let lk_kind = if matches!(lk.kind.as_str(), "off" | "auto" | "band" | "wash" | "spot") {
        lk.kind.as_str()
    } else {
        "off"
    };
    set_s(&mut m, "leak_kind", lk_kind);
    set_f(&mut m, "leak_amount", lk.amount);
    set_f(&mut m, "leak_rate", lk.rate);
    set_f(&mut m, "leak_front", lk.front);
    set_f(&mut m, "leak_edge", lk.edge);
    set_i(&mut m, "leak_seed", lk.seed as i64);

    // Negative Lens (Diffusion / Mist + Seidel Aberrations)
    let nl = &edit.negative_lens;
    set_b(&mut m, "diffusion_filter_active", nl.diffusion_active);
    let fam = if matches!(
        nl.diffusion_family.as_str(),
        "black_pro_mist" | "pro_mist" | "glimmerglass" | "cinebloom"
    ) {
        nl.diffusion_family.as_str()
    } else {
        "black_pro_mist"
    };
    set_s(&mut m, "diffusion_filter_family", fam);
    set_f(&mut m, "diffusion_filter_strength", nl.diffusion_strength);
    set_f(
        &mut m,
        "diffusion_filter_spatial_scale",
        nl.diffusion_spatial_scale,
    );
    set_f(
        &mut m,
        "diffusion_filter_halo_warmth",
        nl.diffusion_halo_warmth,
    );
    set_f(
        &mut m,
        "diffusion_filter_core_intensity",
        nl.diffusion_core_intensity,
    );
    set_f(&mut m, "diffusion_filter_core_size", nl.diffusion_core_size);
    set_f(
        &mut m,
        "diffusion_filter_halo_intensity",
        nl.diffusion_halo_intensity,
    );
    set_f(&mut m, "diffusion_filter_halo_size", nl.diffusion_halo_size);
    set_f(
        &mut m,
        "diffusion_filter_bloom_intensity",
        nl.diffusion_bloom_intensity,
    );
    set_f(
        &mut m,
        "diffusion_filter_bloom_size",
        nl.diffusion_bloom_size,
    );
    set_b(&mut m, "lens_aberrations_active", nl.aberrations_active);
    set_f(&mut m, "lens_blur_um", nl.lens_blur_um);
    set_f(&mut m, "lens_field_curvature_um", nl.field_curvature_um);
    set_f(&mut m, "lens_astigmatism_um", nl.astigmatism_um);
    set_f(&mut m, "lens_field_exponent", nl.field_exponent);
    set_f(&mut m, "lens_sharp_radius", nl.sharp_radius);
    set_f(&mut m, "lens_coma_um", nl.coma_um);
    set_f(&mut m, "lens_spherical_amount", nl.spherical_amount);
    set_f(&mut m, "lens_spherical_um", nl.spherical_um);
    set_f(&mut m, "lens_lateral_ca_r", nl.lateral_ca_r);
    set_f(&mut m, "lens_lateral_ca_b", nl.lateral_ca_b);
    set_f(&mut m, "lens_loca_um", nl.loca_um);
    let loca_s = if matches!(nl.loca_sign.as_str(), "purple" | "green") {
        nl.loca_sign.as_str()
    } else {
        "purple"
    };
    set_s(&mut m, "lens_loca_sign", loca_s);
    set_f(&mut m, "lens_loca_highlight_gate", nl.loca_highlight_gate);

    // HDR / EDR
    set_b(
        &mut m,
        "extended_dynamic_range",
        edit.hdr.extended_dynamic_range,
    );

    // Pre-film Geometry / Crop (`Before Film`), fitted to Film Edge gate aspect when `film_edge.active`
    let cr = &edit.crop;
    let (mut cx, mut cy, mut cw, mut ch) = (
        cr.crop_x.clamp(0.0, 0.999),
        cr.crop_y.clamp(0.0, 0.999),
        cr.crop_w.max(1e-3),
        cr.crop_h.max(1e-3),
    );
    cw = cw.min(1.0 - cx).max(1e-3);
    ch = ch.min(1.0 - cy).max(1e-3);

    if edit.film_edge.active && source_width > 0 && source_height > 0 {
        if let Some((gx, gy, gw, gh)) = fit_crop_to_overscan_gate(
            cx,
            cy,
            cw,
            ch,
            cr.quarter_turns,
            source_width,
            source_height,
            &edit.film_edge.format,
            edit.film_edge.pair,
            overscan_catalog,
        ) {
            cx = gx;
            cy = gy;
            cw = gw;
            ch = gh;
        }
    }

    set_f(&mut m, "geometry_crop_x", cx);
    set_f(&mut m, "geometry_crop_y", cy);
    set_f(&mut m, "geometry_crop_w", cw);
    set_f(&mut m, "geometry_crop_h", ch);
    set_f(&mut m, "geometry_rotation_deg", cr.rotation_deg);
    set_i(&mut m, "geometry_quarter_turns", (cr.quarter_turns % 4) as i64);
    set_b(&mut m, "geometry_flip_h", cr.flip_h);
    set_b(&mut m, "geometry_flip_v", cr.flip_v);

    // Note: `RenderTier::Full` in `SpkDarkroomEngine` ignores `preview_long_edge` (`0` = native >8K);
    // `WIRE_SCHEMA_FIELDS` validates `preview_long_edge` within `[800, 8192]` for `RenderTier::Live`.
    set_i(
        &mut m,
        "preview_long_edge",
        preview_long_edge.clamp(800, 8192) as i64,
    );
    m
}

#[allow(clippy::too_many_arguments)]
fn fit_crop_to_overscan_gate(
    cx: f32,
    cy: f32,
    cw: f32,
    ch: f32,
    quarter_turns: u8,
    src_w: u32,
    src_h: u32,
    fmt_name: &str,
    pair: bool,
    overscan_catalog: Option<&OverscanCatalog>,
) -> Option<(f32, f32, f32, f32)> {
    const PAIR_ADVANCE_MM: f64 = 19.0;
    let (along_mm, across_mm) = if let Some(cat) = overscan_catalog {
        let f = cat.get(fmt_name)?;
        (f.along_mm, f.across_mm)
    } else {
        // Exact 16-format `overscan_formats.json` dimensions (plus legacy short aliases).
        match fmt_name {
            "135" => (36.25, 24.3),
            "135_half" => (18.0, 24.0),
            "120_645" | "645" => (41.5, 56.0),
            "120_6x6" | "6x6" => (56.0, 56.0),
            "120_6x7" | "6x7" => (69.5, 56.0),
            "120_6x8" | "6x8" => (76.0, 56.0),
            "120_6x9" | "6x9" => (84.0, 56.0),
            "135_xpan" | "xpan" => (65.0, 24.0),
            "120_6x12" | "6x12" => (112.0, 56.0),
            "120_6x17" | "6x17" => (168.0, 56.0),
            "135_sprocket" => (72.0, 36.0),
            "8_super" => (4.01, 5.79),
            "16_super" => (7.5, 12.35),
            "35_4perf" => (18.67, 24.89),
            "65_5perf" => (23.01, 52.63),
            "65_15perf" => (70.41, 52.63),
            _ => return None,
        }
    };

    let gate_long = if pair && fmt_name == "135_half" {
        along_mm + PAIR_ADVANCE_MM
    } else {
        along_mm.max(across_mm)
    };
    let gate_short = if pair && fmt_name == "135_half" {
        across_mm
    } else {
        along_mm.min(across_mm)
    };
    let target_long_over_short = (gate_long / gate_short.max(1e-6)) as f32;

    let swapped = quarter_turns % 2 == 1;
    let cur_px_w = (cw * src_w as f32).max(1.0);
    let cur_px_h = (ch * src_h as f32).max(1.0);
    let (frame_w, frame_h) = if swapped {
        (cur_px_h, cur_px_w)
    } else {
        (cur_px_w, cur_px_h)
    };

    let is_landscape = frame_w >= frame_h;
    let desired_w_over_h = if is_landscape {
        target_long_over_short
    } else {
        1.0 / target_long_over_short
    };
    let current_w_over_h = frame_w / frame_h.max(1.0);
    if ((current_w_over_h / desired_w_over_h) - 1.0).abs() <= 0.01 {
        return None;
    }

    let (new_frame_w, new_frame_h) = if current_w_over_h > desired_w_over_h {
        (frame_h * desired_w_over_h, frame_h)
    } else {
        (frame_w, frame_w / desired_w_over_h)
    };
    let (new_px_w, new_px_h) = if swapped {
        (new_frame_h, new_frame_w)
    } else {
        (new_frame_w, new_frame_h)
    };

    let nw = (new_px_w / src_w as f32).clamp(1e-3, cw);
    let nh = (new_px_h / src_h as f32).clamp(1e-3, ch);
    let nx = cx + 0.5 * (cw - nw);
    let ny = cy + 0.5 * (ch - nh);
    Some((nx, ny, nw, nh))
}

/// Computes the 4-corner normalized `ConvexQuad` for pre-film `RepairPass` cut-edge isolation.
pub fn build_crop_quad(crop: &CropState) -> ConvexQuad {
    let x0 = crop.crop_x.clamp(0.0, 0.999);
    let y0 = crop.crop_y.clamp(0.0, 0.999);
    let w = crop.crop_w.clamp(1e-3, 1.0 - x0);
    let h = crop.crop_h.clamp(1e-3, 1.0 - y0);
    let cx = x0 + 0.5 * w;
    let cy = y0 + 0.5 * h;
    let rad = crop.rotation_deg.to_radians();
    let (s, c) = rad.sin_cos();
    let rot = |px: f32, py: f32| -> [f32; 2] {
        let dx = px - cx;
        let dy = py - cy;
        [cx + dx * c - dy * s, cy + dx * s + dy * c]
    };
    ConvexQuad {
        corners: [
            rot(x0, y0),
            rot(x0 + w, y0),
            rot(x0 + w, y0 + h),
            rot(x0, y0 + h),
        ],
    }
}

/// Uploads a linear RGB (`ProPhoto RGB`) scene into a GPU `Rgba16Float` [`GpuImageHandle`].
pub fn upload_linear_rgb_to_gpu(
    gpu: &GpuContext,
    width: u32,
    height: u32,
    linear_rgb: &[[f32; 3]],
    stamp: &str,
) -> GpuImageHandle {
    let w = width.max(1);
    let h = height.max(1);
    let count = (w * h) as usize;
    let mut half_words = Vec::with_capacity(count * 4);
    let one = f16::from_f32(1.0).to_bits();
    for i in 0..count {
        let rgb = linear_rgb.get(i).copied().unwrap_or([0.0; 3]);
        half_words.push(f16::from_f32(rgb[0]).to_bits());
        half_words.push(f16::from_f32(rgb[1]).to_bits());
        half_words.push(f16::from_f32(rgb[2]).to_bits());
        half_words.push(one);
    }
    let extent = wgpu::Extent3d {
        width: w,
        height: h,
        depth_or_array_layers: 1,
    };
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spk_app_linear_scene_rgba16f"),
        size: extent,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&half_words),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 8),
            rows_per_image: Some(h),
        },
        extent,
    );
    GpuImageHandle::from_texture(tex, w, h, wgpu::TextureFormat::Rgba16Float, stamp)
}

fn default_gpu_adapter_info() -> wgpu::AdapterInfo {
    static CACHED_INFO: OnceLock<wgpu::AdapterInfo> = OnceLock::new();
    CACHED_INFO
        .get_or_init(|| {
            let backends = preferred_backends();
            let instance = wgpu::Instance::new(default_instance_descriptor(backends));
            let adapters = pollster::block_on(instance.enumerate_adapters(backends));
            spk_contracts::gpu_types::select_best_adapter(&adapters)
                .expect("at least one GPU adapter")
                .get_info()
        })
        .clone()
}

#[inline]
fn srgb_oetf_u8(lin: f32) -> u8 {
    let c = lin.clamp(0.0, 1.0);
    let enc = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (enc.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[inline]
fn prophoto_linear_to_srgb8_rgba(pro: [f32; 3]) -> [u8; 4] {
    // Bradford chromatic adaptation D50 linear ProPhoto RGB -> D65 linear sRGB
    let r = 2.0341925 * pro[0] - 0.7275637 * pro[1] - 0.3066288 * pro[2];
    let g = -0.2288131 * pro[0] + 1.2317534 * pro[1] - 0.0029403 * pro[2];
    let b = -0.0085620 * pro[0] - 0.1532730 * pro[1] + 1.1618350 * pro[2];
    [srgb_oetf_u8(r), srgb_oetf_u8(g), srgb_oetf_u8(b), 255]
}

fn build_geometry_word(crop: &CropState) -> String {
    format!(
        "crop:{:08x}:{:08x}:{:08x}:{:08x}:rot:{:08x}:qt:{}:fh:{}:fv:{}",
        crop.crop_x.to_bits(),
        crop.crop_y.to_bits(),
        crop.crop_w.to_bits(),
        crop.crop_h.to_bits(),
        crop.rotation_deg.to_bits(),
        crop.quarter_turns % 4,
        u8::from(crop.flip_h),
        u8::from(crop.flip_v),
    )
}

/// Converts a GPU linear ProPhoto `Rgba16Float` image (or CPU fallback scene) into a bounded
/// canonical `<= 4096 px` `sRGB8` `SourceRendition` for `SpkMaskDetector`.
fn build_real_detector_rendition(
    gpu: &GpuContext,
    raw_linear: &GpuImageHandle,
    fallback_linear_rgb: &[[f32; 3]],
    has_real_file: bool,
    crop: &CropState,
) -> SourceRendition {
    let src_w = raw_linear.width.max(1);
    let src_h = raw_linear.height.max(1);
    let (det_w, det_h) = canonical_plane_size(src_w, src_h);
    let geometry_word = build_geometry_word(crop);

    let mut srgb8 = vec![0u8; (det_w as usize) * (det_h as usize) * 4];

    if !has_real_file && fallback_linear_rgb.len() >= (src_w as usize) * (src_h as usize) {
        for dy in 0..det_h as usize {
            let sy = ((dy * (src_h as usize)) / (det_h as usize)).min(src_h as usize - 1);
            for dx in 0..det_w as usize {
                let sx = ((dx * (src_w as usize)) / (det_w as usize)).min(src_w as usize - 1);
                let pro = fallback_linear_rgb[sy * (src_w as usize) + sx];
                let dst = (dy * (det_w as usize) + dx) * 4;
                srgb8[dst..dst + 4].copy_from_slice(&prophoto_linear_to_srgb8_rgba(pro));
            }
        }
    } else if let Ok(gpu_rgba) = read_gpu_image_rgba_f32(gpu, raw_linear) {
        for dy in 0..det_h as usize {
            let sy = ((dy * (src_h as usize)) / (det_h as usize)).min(src_h as usize - 1);
            for dx in 0..det_w as usize {
                let sx = ((dx * (src_w as usize)) / (det_w as usize)).min(src_w as usize - 1);
                let px = gpu_rgba[sy * (src_w as usize) + sx];
                let dst = (dy * (det_w as usize) + dx) * 4;
                srgb8[dst..dst + 4]
                    .copy_from_slice(&prophoto_linear_to_srgb8_rgba([px[0], px[1], px[2]]));
            }
        }
    }

    SourceRendition {
        frame_id: Uuid::new_v4(),
        width: det_w,
        height: det_h,
        srgb8_rgba: srgb8,
        geometry_word,
    }
}

/// Computes a deterministic SHA-256 content stamp over enabled `MaskStage::Scene` planes
/// (`baked_stamp`, `opacity`, `exposure_ev`, `temperature`, `tint`).
pub fn compute_scene_layers_stamp(scene_entries: &[(&str, &SceneMaskPlane)]) -> String {
    if scene_entries.is_empty() {
        return String::new();
    }
    let mut sha = Sha256State::new();
    sha.update(b"SPKSCENE1");
    sha.update_u32(scene_entries.len() as u32);
    for &(baked_stamp, plane) in scene_entries {
        sha.update_str(baked_stamp);
        sha.update_u32(plane.width);
        sha.update_u32(plane.height);
        sha.update_f32(plane.opacity);
        sha.update_f32(plane.exposure_ev);
        sha.update_f32(plane.temperature);
        sha.update_f32(plane.tint);
    }
    format!("sc-{}-{}", scene_entries.len(), &sha.finalize_hex()[..32])
}

fn compute_layer1_fingerprint(
    edit: &FrameEdit,
    preview_long_edge: u32,
    src_w: u32,
    src_h: u32,
    scene_stamp: &str,
) -> String {
    let mut sha = Sha256State::new();
    sha.update(b"SPKL1FP1");
    sha.update_str(&edit.film_stock);
    sha.update_str(&edit.print_stock);
    sha.update(&[
        u8::from(edit.scan_film),
        u8::from(edit.digital_intermediate),
        u8::from(edit.digital_intermediate_blue_compensation),
        u8::from(edit.auto_exposure),
        edit.auto_exposure_method as u8,
        u8::from(edit.hdr.extended_dynamic_range),
    ]);
    sha.update_f32(edit.exposure_compensation_ev);
    sha.update_str(&edit.decode.decode_curve.to_scene_curve_csv());

    let e = &edit.enlarger;
    for v in [
        e.print_exposure,
        e.y_filter_shift,
        e.m_filter_shift,
        e.c_filter_neutral,
        e.m_filter_neutral,
        e.y_filter_neutral,
        e.filter_shift_scale,
        e.preflash_exposure,
        e.glare_amount,
        e.contrast_mask_highlights,
        e.contrast_mask_shadows,
        e.contrast_mask_core,
        e.contrast_mask_scale,
    ] {
        sha.update_f32(v);
    }
    sha.update_str(&e.illuminant);
    sha.update(&[u8::from(e.glare_active), u8::from(e.contrast_mask_active)]);

    let fx = &edit.effects;
    for v in [
        fx.film_format_mm,
        fx.grain_amount,
        fx.grain_softness_um,
        fx.halation_amount,
        fx.halation_scatter_amount,
        fx.halation_boost_ev,
        fx.halation_headroom_ev,
        fx.dir_couplers_amount,
        fx.density_curve_gamma,
    ] {
        sha.update_f32(v);
    }
    sha.update_u32(fx.grain_seed);
    sha.update(&[
        u8::from(fx.grain_active),
        u8::from(fx.grain_sublayers_active),
        u8::from(fx.halation_active),
        u8::from(fx.antihalation_removed),
        u8::from(fx.dir_couplers_active),
    ]);
    sha.update_str(&fx.camera_filter);

    let fe = &edit.film_edge;
    sha.update(&[u8::from(fe.active), u8::from(fe.pair)]);
    sha.update_str(&fe.format);
    sha.update_str(&fe.mode);
    sha.update_u32(fe.camera_seed);
    sha.update_u32(fe.frame_seed);
    sha.update_u32(fe.frame_number);
    for v in [fe.fog, fe.leaks, fe.f_number, fe.falloff] {
        sha.update_f32(v);
    }
    sha.update_str(&fe.edge_text);
    sha.update_str(&fe.gate);
    sha.update_str(&fe.holes);
    sha.update_str(&fe.carrier);
    sha.update_str(&fe.perforation);

    let db = &edit.date_back;
    sha.update(&[u8::from(db.active)]);
    for s in [
        &db.text,
        &db.text_b,
        &db.data_text,
        &db.data_placement,
        &db.data_leader,
        &db.placement,
        &db.style,
        &db.corner,
    ] {
        sha.update_str(s);
    }
    for v in [db.exposure_ev, db.size, db.inset_x, db.inset_y] {
        sha.update_f32(v);
    }

    let lk = &edit.leak;
    sha.update_str(&lk.kind);
    sha.update_u32(lk.seed);
    for v in [lk.amount, lk.rate, lk.front, lk.edge] {
        sha.update_f32(v);
    }

    let nl = &edit.negative_lens;
    sha.update(&[
        u8::from(nl.diffusion_active),
        u8::from(nl.aberrations_active),
    ]);
    sha.update_str(&nl.diffusion_family);
    sha.update_str(&nl.loca_sign);
    for v in [
        nl.diffusion_strength,
        nl.diffusion_spatial_scale,
        nl.diffusion_halo_warmth,
        nl.diffusion_core_intensity,
        nl.diffusion_core_size,
        nl.diffusion_halo_intensity,
        nl.diffusion_halo_size,
        nl.diffusion_bloom_intensity,
        nl.diffusion_bloom_size,
        nl.lens_blur_um,
        nl.field_curvature_um,
        nl.astigmatism_um,
        nl.field_exponent,
        nl.sharp_radius,
        nl.coma_um,
        nl.spherical_amount,
        nl.spherical_um,
        nl.lateral_ca_r,
        nl.lateral_ca_b,
        nl.loca_um,
        nl.loca_highlight_gate,
    ] {
        sha.update_f32(v);
    }

    let cr = &edit.crop;
    for v in [cr.crop_x, cr.crop_y, cr.crop_w, cr.crop_h, cr.rotation_deg] {
        sha.update_f32(v);
    }
    sha.update(&[
        cr.quarter_turns % 4,
        u8::from(cr.flip_h),
        u8::from(cr.flip_v),
    ]);

    sha.update_u32(preview_long_edge.clamp(800, 8192));
    sha.update_u32(src_w);
    sha.update_u32(src_h);
    sha.update_str(scene_stamp);
    sha.finalize_hex()
}

fn compute_latitude_key(edit: &FrameEdit, pre_film_key: &str, scene_stamp: &str) -> String {
    let mut sha = Sha256State::new();
    sha.update_str(pre_film_key);
    sha.update_str(scene_stamp);
    sha.update_str(&edit.film_stock);
    sha.update_str(&edit.print_stock);
    sha.update(&[
        u8::from(edit.scan_film),
        u8::from(edit.digital_intermediate),
        u8::from(edit.auto_exposure),
        edit.auto_exposure_method as u8,
    ]);
    sha.update_f32(edit.exposure_compensation_ev);
    sha.update_str(&edit.decode.decode_curve.to_scene_curve_csv());
    sha.update_str(&edit.effects.camera_filter);
    sha.update_f32(edit.effects.density_curve_gamma);
    let cr = &edit.crop;
    for v in [cr.crop_x, cr.crop_y, cr.crop_w, cr.crop_h, cr.rotation_deg] {
        sha.update_f32(v);
    }
    sha.update(&[
        cr.quarter_turns % 4,
        u8::from(cr.flip_h),
        u8::from(cr.flip_v),
    ]);
    sha.finalize_hex()
}

fn convert_baked_mask_to_u8(mask_u16: &[u16], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || mask_u16.is_empty() {
        return Vec::new();
    }
    if src_w == dst_w && src_h == dst_h && mask_u16.len() == (dst_w as usize) * (dst_h as usize) {
        return mask_u16.iter().map(|&v| (v >> 8) as u8).collect();
    }
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh];
    for y in 0..dh {
        let sy = ((y * sh) / dh).min(sh - 1);
        let row_dst = y * dw;
        let row_src = sy * sw;
        for x in 0..dw {
            let sx = ((x * sw) / dw).min(sw - 1);
            if let Some(&v) = mask_u16.get(row_src + sx) {
                out[row_dst + x] = (v >> 8) as u8;
            }
        }
    }
    out
}

#[inline]
fn invalidation_rank(kind: InvalidationKind) -> u8 {
    match kind {
        InvalidationKind::LiveMutableReprint => 0,
        InvalidationKind::ReprintOnly => 1,
        InvalidationKind::DropLiveTierOnly => 2,
        InvalidationKind::ShootFullRebuild => 3,
    }
}

#[inline]
fn merge_invalidation(
    current: Option<InvalidationKind>,
    incoming: InvalidationKind,
) -> InvalidationKind {
    match current {
        Some(prev) if invalidation_rank(prev) >= invalidation_rank(incoming) => prev,
        _ => incoming,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProofedP3Key {
    base_stamp: String,
    applies_film: bool,
    digital_intermediate: bool,
    canvas_gamut: ColorSpaceTarget,
}

/// Persistent GPU session & intermediate texture cache held on `SpektraLabShell` so `Arc::as_ptr(&gpu.device)`
/// and `SpkDarkroomEngine` `SessionId` / `CMY_FILM` negatives survive across interactive frames!
#[derive(Default)]
pub struct ActiveGpuSessionCache {
    pub gpu_ctx: Option<GpuContext>,
    binding: Option<Arc<LiveGpuBinding>>,
    registered_engine: Option<usize>,
    source_key: String,
    raw_linear: Option<GpuImageHandle>,
    pub(crate) source_geometry: Option<crate::shell::photo_readout::DecodedGeometry>,
    pub native_width: u32,
    pub native_height: u32,
    pub is_raw: bool,
    pre_film_key: String,
    pre_film_linear: Option<GpuImageHandle>,
    before_p3: Option<GpuImageHandle>,
    session_id: Option<SessionId>,
    session_source_stamp: String,
    last_wire: Map<String, Value>,
    last_layer1_fp: String,
    last_scene_stamp: String,
    pending_invalidation: Option<InvalidationKind>,
    working_prophoto: Option<GpuImageHandle>,
    working_gen: u64,
    cached_proofed_p3: Option<(ProofedP3Key, GpuImageHandle)>,
    cached_active_mask_u8: Option<(String, u32, u32, Vec<u8>)>,
    cached_latitude_key: String,
    cached_latitude: LatitudeReply,
    cached_hdr_curve: Option<(f32, HdrSessionCurve)>,
    cached_found_masks: Option<(String, FoundMaskSet)>,
}

impl ActiveGpuSessionCache {
    pub fn ensure_gpu_context(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, adapter_info: Option<wgpu::AdapterInfo>,
    ) -> Result<GpuContext, SpkError> {
        self.ensure_gpu_context_for_engine(device, queue, adapter_info, None)
    }

    fn ensure_gpu_context_for_engine(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue,
        adapter_info: Option<wgpu::AdapterInfo>, engine: Option<&dyn DarkroomEngine>,
    ) -> Result<GpuContext, SpkError> {
        if let Some(binding) = &self.binding {
            if !same_native_device(binding.gpu.device.as_ref(), device) {
                // Texture IDs, bind groups, grading state and sessions are all
                // device-bound. Require fresh services rather than submitting any
                // stale cached handles after device loss/recreation.
                return Err(SpkError::Gpu("Viewport device changed; recreate the render services and session cache".into()));
            }
            if let Some(eng) = engine {
                let key = engine_key(eng);
                if self.registered_engine != Some(key) {
                    bindings().lock().insert(key, Arc::downgrade(binding));
                    self.registered_engine = Some(key);
                }
            }
            return Ok(binding.gpu.clone());
        }
        let binding = bind_native(device, queue, adapter_info, engine);
        let ctx = binding.gpu.clone();
        self.registered_engine = engine.map(engine_key);
        self.binding = Some(binding);
        self.gpu_ctx = Some(ctx.clone());
        Ok(ctx)
    }

    pub fn release(&mut self, engine: &dyn DarkroomEngine) {
        if let Some(sid) = self.session_id.take() {
            engine.release_session(sid);
        }
        self.pending_invalidation = None;
        self.working_prophoto = None;
        self.cached_proofed_p3 = None;
        self.cached_active_mask_u8 = None;
        self.cached_hdr_curve = None;
    }

    #[inline]
    fn stamp_unique_handle(&mut self, mut handle: GpuImageHandle) -> GpuImageHandle {
        self.working_gen = self.working_gen.wrapping_add(1);
        handle.stamp = format!("{}#g{}", handle.stamp, self.working_gen);
        handle
    }

    fn encode_linear_prophoto_to_p3(
        gpu: &GpuContext,
        io: &dyn RawIoService,
        concrete_io: Option<&SpkRawIoService>,
        linear_prophoto: &GpuImageHandle,
    ) -> Result<GpuImageHandle, SpkError> {
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk_linear_to_p3_enc"),
            });
        let out = if let Some(spk_io) = concrete_io {
            let mut setup = spk_io.output_transform_setup(
                ColorSpaceTarget::ProPhotoRgb.engine_name(),
                ColorSpaceTarget::DisplayP3.engine_name(),
                false,
            )?;
            // `cctf_mode = 4` (`ACEScg`) is linear 1.0 transfer curve in `output_transform.wgsl`!
            setup.source_cctf_mode = 4;
            spk_io.output_transformer().encode_to_texture(
                gpu,
                &mut enc,
                linear_prophoto,
                &setup,
                ColorSpaceTarget::DisplayP3.engine_name(),
            )?
        } else {
            io.apply_output_transform(gpu, &mut enc, linear_prophoto, ColorSpaceTarget::DisplayP3)?
        };
        gpu.queue.submit(Some(enc.finish()));
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_found_masks(
        &mut self,
        gpu: &GpuContext,
        source_key: &str,
        raw_linear: &GpuImageHandle,
        fallback_linear_rgb: &[[f32; 3]],
        has_real_file: bool,
        crop: &CropState,
        masks: &[MaskLayer],
        detector: &dyn MaskDetector,
    ) -> FoundMaskSet {
        let needs_found = masks.iter().filter(|m| m.enabled).any(|m| {
            m.parts
                .iter()
                .any(|p| p.enabled && matches!(p.geometry, MaskGeometry::Found { .. }))
        });
        if !needs_found {
            return FoundMaskSet::default();
        }
        let geom_word = build_geometry_word(crop);
        let cache_key = format!("{source_key}|{geom_word}");
        if let Some((cached_key, set)) = &self.cached_found_masks {
            if *cached_key == cache_key {
                return set.clone();
            }
        }
        let src = build_real_detector_rendition(
            gpu,
            raw_linear,
            fallback_linear_rgb,
            has_real_file,
            crop,
        );
        let set = FoundMaskSet {
            subject: detector.find_subject(&src).ok(),
            all_people: detector.find_all_people(&src).ok(),
            person_instances: detector.find_person_instances(&src).unwrap_or_default(),
        };
        self.cached_found_masks = Some((cache_key, set.clone()));
        set
    }

    /// Evaluates the active photograph through the real Direct3D 12 / Vulkan WGSL compute pipeline
    /// (`SpkRawIoService` -> `SpkDarkroomEngine` -> `OutputTransform` / `GamutProof` -> `SpkGradingPipeline`),
    /// returning `(after_gpu, before_gpu, scope_and_mask_summary)`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_viewport_on_gpu(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_info: Option<wgpu::AdapterInfo>,
        image_id: &str,
        record_path: &str,
        fallback_linear_rgb: &[[f32; 3]],
        fallback_w: u32,
        fallback_h: u32,
        edit: &FrameEdit,
        selected_mask_idx: Option<usize>,
        active_lut: Option<&CubeLutData>,
        canvas_gamut: ColorSpaceTarget,
        preview_long_edge: u32,
        prefer_system_wic_raw: bool,
        engine: &dyn DarkroomEngine,
        io: &dyn RawIoService,
        grading: &dyn GradingPipeline,
        detector: &dyn MaskDetector,
        concrete_io: Option<&SpkRawIoService>,
        concrete_grading: Option<&SpkGradingPipeline>,
        overscan_catalog: Option<&OverscanCatalog>,
    ) -> Result<(GpuImageHandle, GpuImageHandle, EvaluatedFrame), SpkError> {
        self.evaluate_viewport_on_gpu_inner(
            device,
            queue,
            adapter_info,
            image_id,
            record_path,
            fallback_linear_rgb,
            fallback_w,
            fallback_h,
            edit,
            selected_mask_idx,
            active_lut,
            canvas_gamut,
            preview_long_edge,
            prefer_system_wic_raw,
            engine,
            io,
            grading,
            detector,
            concrete_io,
            concrete_grading,
            overscan_catalog,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_viewport_on_gpu_inner(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        adapter_info: Option<wgpu::AdapterInfo>,
        image_id: &str,
        record_path: &str,
        fallback_linear_rgb: &[[f32; 3]],
        fallback_w: u32,
        fallback_h: u32,
        edit: &FrameEdit,
        selected_mask_idx: Option<usize>,
        active_lut: Option<&CubeLutData>,
        canvas_gamut: ColorSpaceTarget,
        preview_long_edge: u32,
        prefer_system_wic_raw: bool,
        engine: &dyn DarkroomEngine,
        io: &dyn RawIoService,
        grading: &dyn GradingPipeline,
        detector: &dyn MaskDetector,
        concrete_io: Option<&SpkRawIoService>,
        concrete_grading: Option<&SpkGradingPipeline>,
        overscan_catalog: Option<&OverscanCatalog>,
        on_session_changed: Option<&dyn Fn(Option<SessionId>)>,
    ) -> Result<(GpuImageHandle, GpuImageHandle, EvaluatedFrame), SpkError> {
        let gpu = self.ensure_gpu_context_for_engine(device, queue, adapter_info, Some(engine))?;
        let disk_path = Path::new(record_path);
        let has_real_file = !record_path.is_empty() && disk_path.is_file();

        // 1. Decode real RAW/raster file on disk OR upload studio linear scene into `Rgba16Float`.
        // A real file can be replaced in place; the disk proxy and the two viewport textures
        // must agree about source revision, decoder and active controls.
        let edge = preview_long_edge.clamp(800, 8192);
        let req_src_key = if has_real_file {
            format!("{image_id}|{}", spk_io::RawProxyCache::proxy_file_name(
                disk_path, &edit.decode, edge, prefer_system_wic_raw,
            ))
        } else {
            format!("{image_id}|{record_path}|fb={fallback_w}x{fallback_h}:{}|{edge}|{prefer_system_wic_raw}|{}",
                fallback_linear_rgb.len(), spk_io::RawProxyCache::decode_pixels_key(&edit.decode))
        };

        if self.raw_linear.is_none() || self.source_key != req_src_key {
            self.source_geometry = None;
            let raw_handle = if has_real_file {
                let source_stamp = crate::shell::photo_readout::stamp(disk_path);
                let dec = io.decode_to_gpu(
                    &gpu,
                    &DecodeRequest {
                        path: disk_path.to_path_buf(),
                        max_long_edge: Some(preview_long_edge.clamp(800, 8192)),
                        decode: edit.decode.clone(),
                        prefer_system_wic: prefer_system_wic_raw,
                    },
                )?;
                if let Some(stamp) = source_stamp.filter(|s| Some(*s) == crate::shell::photo_readout::stamp(disk_path)) {
                    self.source_geometry = Some(crate::shell::photo_readout::DecodedGeometry {
                        path: disk_path.to_owned(), stamp, size: [dec.native_width, dec.native_height], raw: dec.is_raw,
                    });
                }
                self.native_width = dec.native_width;
                self.native_height = dec.native_height;
                self.is_raw = dec.is_raw;
                dec.linear_prophoto
            } else {
                self.native_width = fallback_w;
                self.native_height = fallback_h;
                self.is_raw = true;
                upload_linear_rgb_to_gpu(
                    &gpu,
                    fallback_w,
                    fallback_h,
                    fallback_linear_rgb,
                    &format!("demo-src-{image_id}"),
                )
            };
            let before = Self::encode_linear_prophoto_to_p3(&gpu, io, concrete_io, &raw_handle)?;
            self.raw_linear = Some(raw_handle);
            self.before_p3 = Some(before);
            self.source_key = req_src_key;
            self.pre_film_linear = None;
            self.cached_proofed_p3 = None;
        }

        let raw_linear = self.raw_linear.as_ref().unwrap().clone();
        let before_p3 = self.before_p3.as_ref().unwrap().clone();

        // Bake enabled masks (`Scene` & `Finished`) via GPU `MaskBaker` when `SpkGradingPipeline` is active
        let mut scene_planes: Vec<SceneMaskPlane> = Vec::new();
        let mut scene_plane_stamps: Vec<String> = Vec::new();
        let mut finished_masks: Vec<BakedMaskGpu> = Vec::new();
        let mut selected_baked_plane: Option<(String, u32, u32, Vec<u16>)> = None;

        if let Some(spk_g) = concrete_grading {
            let src_key_snapshot = self.source_key.clone();
            let found_set = self.ensure_found_masks(
                &gpu,
                &src_key_snapshot,
                &raw_linear,
                fallback_linear_rgb,
                has_real_file,
                &edit.crop,
                &edit.masks,
                detector,
            );
            for (idx, layer) in edit.masks.iter().enumerate() {
                if !layer.enabled && selected_mask_idx != Some(idx) {
                    continue;
                }
                if let Ok(baked) = spk_g.mask_baker.bake_layer(
                    &gpu,
                    layer,
                    raw_linear.width,
                    raw_linear.height,
                    &found_set,
                    BooleanFoldFamily::Products,
                ) {
                    if selected_mask_idx == Some(idx) {
                        selected_baked_plane = Some((
                            baked.stamp.clone(),
                            baked.width,
                            baked.height,
                            baked.mask_u16.clone(),
                        ));
                    }
                    if layer.enabled {
                        match layer.stage {
                            MaskStage::Scene
                                if scene_planes.len() < MaskLayer::MAX_ACTIVE_PER_STAGE =>
                            {
                                scene_plane_stamps.push(baked.stamp.clone());
                                scene_planes.push(baked.to_scene_mask_plane(layer));
                            }
                            MaskStage::Finished
                                if finished_masks.len() < MaskLayer::MAX_ACTIVE_PER_STAGE =>
                            {
                                finished_masks.push(baked.to_layer2_gpu(layer));
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        let scene_ref_pairs: Vec<(&str, &SceneMaskPlane)> = scene_plane_stamps
            .iter()
            .map(String::as_str)
            .zip(scene_planes.iter())
            .collect();
        let scene_stamp = compute_scene_layers_stamp(&scene_ref_pairs);

        // 2. Pre-film passes: Chebyshev SOR `RepairPass` + `WatermarkBase` (+ `SceneLayerHost` when Film Off)
        let base_marks: Vec<_> = edit
            .watermarks
            .iter()
            .filter(|w| w.enabled && w.stage == WatermarkStage::Base)
            .cloned()
            .collect();
        let full_marks: Vec<_> = edit
            .watermarks
            .iter()
            .filter(|w| w.enabled && w.stage == WatermarkStage::Full)
            .cloned()
            .collect();

        let applies_film = edit.applies_film();
        let quad = build_crop_quad(&edit.crop);
        let quad_key = if edit.repairs.is_empty() {
            String::new()
        } else {
            format!(
                "{:08x}:{:08x}:{:08x}:{:08x}:{:08x}:{:08x}:{:08x}:{:08x}",
                quad.corners[0][0].to_bits(),
                quad.corners[0][1].to_bits(),
                quad.corners[1][0].to_bits(),
                quad.corners[1][1].to_bits(),
                quad.corners[2][0].to_bits(),
                quad.corners[2][1].to_bits(),
                quad.corners[3][0].to_bits(),
                quad.corners[3][1].to_bits(),
            )
        };
        let wm_base_key = if base_marks.is_empty() {
            String::new()
        } else {
            format!(
                "{}:ev={:08x}:di={}",
                serde_json::to_string(&base_marks).unwrap_or_default(),
                edit.exposure_compensation_ev.to_bits(),
                u8::from(edit.digital_intermediate),
            )
        };
        let pre_film_key = format!(
            "{}|film_on={}|rep={}:{quad_key}|wm_base={wm_base_key}|host_scene={}",
            self.source_key,
            u8::from(applies_film),
            serde_json::to_string(&edit.repairs).unwrap_or_default(),
            if applies_film { "" } else { &scene_stamp },
        );

        if self.pre_film_linear.is_none() || self.pre_film_key != pre_film_key {
            let pre_is_noop = edit.repairs.is_empty()
                && base_marks.is_empty()
                && (applies_film || scene_planes.is_empty());
            let pre = if pre_is_noop {
                raw_linear.clone()
            } else if let Some(spk_g) = concrete_grading {
                spk_g.render_pre_film_extended(
                    &gpu,
                    &raw_linear,
                    &edit.repairs,
                    Some(quad),
                    &base_marks,
                    edit.exposure_compensation_ev,
                    edit.digital_intermediate,
                    if applies_film { &[] } else { &scene_planes },
                )?
            } else {
                grading.render_pre_film_passes(
                    &gpu,
                    &raw_linear,
                    &edit.repairs,
                    Some(quad),
                    &base_marks,
                )?
            };
            let stamped_pre = self.stamp_unique_handle(pre);
            self.pre_film_linear = Some(stamped_pre);
            self.pre_film_key = pre_film_key;
            self.cached_proofed_p3 = None;
        }
        let pre_film = self.pre_film_linear.as_ref().unwrap().clone();

        // 3. Layer 1 Darkroom (`SpkDarkroomEngine`: `open_device_frame` / `reprint` / `render`)
        if applies_film {
            let l1_fp = compute_layer1_fingerprint(
                edit,
                preview_long_edge,
                pre_film.width,
                pre_film.height,
                &scene_stamp,
            );
            let need_reopen =
                self.session_id.is_none() || self.session_source_stamp != self.pre_film_key;

            if need_reopen {
                if let Some(old_sid) = self.session_id.take() {
                    if let Some(cb) = on_session_changed {
                        cb(None);
                    }
                    engine.release_session(old_sid);
                }
                self.pending_invalidation = None;
                self.working_prophoto = None;
                self.cached_proofed_p3 = None;

                let mut next_wire = build_wire_map_from_edit_for_source(
                    edit,
                    preview_long_edge,
                    pre_film.width,
                    pre_film.height,
                    overscan_catalog,
                );
                next_wire.insert("scene_layers".to_owned(), json!(scene_stamp));

                let open_json = serde_json::to_string(&next_wire)
                    .map_err(|e| SpkError::InvalidParam(e.to_string()))?;
                let sid = engine.open_device_frame(&gpu, &pre_film, &open_json)?;
                // Publish the live `SessionId` immediately so `AsyncViewportWorker` preemption
                // cancels this in-flight session (and aborts at once if a newer photo is already pending).
                if let Some(cb) = on_session_changed {
                    cb(Some(sid));
                }

                let open_render_res: Result<GpuImageHandle, SpkError> = (|| {
                    if !scene_planes.is_empty() {
                        engine.set_scene_layers(sid, &scene_stamp, &scene_planes)?;
                    }
                    engine.render(&gpu, sid, RenderTier::Live)
                })();
                let rendered = match open_render_res {
                    Ok(r) => r,
                    Err(err) => {
                        if let Some(cb) = on_session_changed {
                            cb(None);
                        }
                        engine.release_session(sid);
                        return Err(err);
                    }
                };

                let lat_key = compute_latitude_key(edit, &self.pre_film_key, &scene_stamp);
                let lat = engine
                    .scene_latitude(&gpu, sid, &LatitudeRequest::default())
                    .unwrap_or_default();

                let stamped = self.stamp_unique_handle(rendered);
                self.session_id = Some(sid);
                self.session_source_stamp = self.pre_film_key.clone();
                self.last_wire = next_wire;
                self.last_layer1_fp = l1_fp;
                self.last_scene_stamp = scene_stamp;
                self.pending_invalidation = None;
                self.working_prophoto = Some(stamped);
                self.cached_proofed_p3 = None;
                self.cached_latitude_key = lat_key;
                self.cached_latitude = lat;
                self.cached_hdr_curve = None;
            } else if self.pending_invalidation.is_some()
                || self.last_layer1_fp != l1_fp
                || self.last_scene_stamp != scene_stamp
            {
                let sid = self.session_id.unwrap();
                let mut next_wire = build_wire_map_from_edit_for_source(
                    edit,
                    preview_long_edge,
                    pre_film.width,
                    pre_film.height,
                    overscan_catalog,
                );
                next_wire.insert("scene_layers".to_owned(), json!(scene_stamp));

                if self.last_scene_stamp != scene_stamp {
                    engine.set_scene_layers(sid, &scene_stamp, &scene_planes)?;
                    self.last_scene_stamp = scene_stamp.clone();
                    self.pending_invalidation = Some(merge_invalidation(
                        self.pending_invalidation,
                        InvalidationKind::ShootFullRebuild,
                    ));
                    self.cached_hdr_curve = None;
                }

                let delta = compute_wire_delta(&self.last_wire, &next_wire);
                if !delta.is_empty() {
                    let delta_json = serde_json::to_string(&delta)
                        .map_err(|e| SpkError::InvalidParam(e.to_string()))?;
                    let inv = engine.set_params_delta(sid, &delta_json)?;
                    self.last_wire = next_wire;
                    self.pending_invalidation =
                        Some(merge_invalidation(self.pending_invalidation, inv));
                    self.cached_hdr_curve = None;
                }

                if let Some(effective_inv) = self.pending_invalidation {
                    let updated = match effective_inv {
                        InvalidationKind::LiveMutableReprint | InvalidationKind::ReprintOnly => {
                            let rep = engine.reprint(&gpu, sid, RenderTier::Live)?;
                            let next_lat_key =
                                compute_latitude_key(edit, &self.pre_film_key, &scene_stamp);
                            if self.cached_latitude_key != next_lat_key {
                                self.cached_latitude = engine
                                    .scene_latitude(&gpu, sid, &LatitudeRequest::default())
                                    .unwrap_or_default();
                                self.cached_latitude_key = next_lat_key;
                            }
                            rep
                        }
                        InvalidationKind::DropLiveTierOnly
                        | InvalidationKind::ShootFullRebuild => {
                            let r = engine.render(&gpu, sid, RenderTier::Live)?;
                            let next_lat_key =
                                compute_latitude_key(edit, &self.pre_film_key, &scene_stamp);
                            if self.cached_latitude_key != next_lat_key {
                                self.cached_latitude = engine
                                    .scene_latitude(&gpu, sid, &LatitudeRequest::default())
                                    .unwrap_or_default();
                                self.cached_latitude_key = next_lat_key;
                            }
                            r
                        }
                    };
                    let stamped = self.stamp_unique_handle(updated);
                    self.working_prophoto = Some(stamped);
                    self.cached_proofed_p3 = None;
                    self.pending_invalidation = None;
                    self.last_layer1_fp = l1_fp;
                } else {
                    self.last_layer1_fp = l1_fp;
                }
            }
        }

        // 3b. Memoized Stage 1B Post-Transform (`CineonView` + `OutputTransform` + Soft-Proof `GamutProof`).
        // Pure Layer-2 slider/mask/LUT drags hit `cached_proofed_p3` with ZERO GPU dispatches or allocations!
        let base_stamp = if applies_film {
            self.working_prophoto
                .as_ref()
                .map(|h| h.stamp.clone())
                .unwrap_or_default()
        } else {
            pre_film.stamp.clone()
        };
        let p3_key = ProofedP3Key {
            base_stamp,
            applies_film,
            digital_intermediate: applies_film && edit.digital_intermediate,
            canvas_gamut,
        };

        let proofed_p3 = match &self.cached_proofed_p3 {
            Some((k, h)) if *k == p3_key => h.clone(),
            _ => {
                let p3_canvas_input = if applies_film {
                    let mut working = self.working_prophoto.as_ref().unwrap().clone();
                    if edit.digital_intermediate {
                        if let Some(spk_io) = concrete_io {
                            if let Ok(viewed) = spk_io.apply_cineon_view(&gpu, &working) {
                                working = viewed;
                            }
                        }
                    }
                    let mut enc =
                        gpu.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("spk_working_to_p3_enc"),
                            });
                    let p3 = io.apply_output_transform(
                        &gpu,
                        &mut enc,
                        &working,
                        ColorSpaceTarget::DisplayP3,
                    )?;
                    gpu.queue.submit(Some(enc.finish()));
                    p3
                } else {
                    Self::encode_linear_prophoto_to_p3(&gpu, io, concrete_io, &pre_film)?
                };

                let proofed = if canvas_gamut != ColorSpaceTarget::DisplayP3 {
                    if let Some(spk_io) = concrete_io {
                        spk_io
                            .proof_canvas(&gpu, &p3_canvas_input, Some(canvas_gamut))
                            .unwrap_or(p3_canvas_input)
                    } else {
                        p3_canvas_input
                    }
                } else {
                    p3_canvas_input
                };
                self.cached_proofed_p3 = Some((p3_key, proofed.clone()));
                proofed
            }
        };

        // 4. Layer 2 Real-Time Grading + Local Masks + 3D LUT + WatermarkComposite + HDRRendition + Scopes
        let hdr_cfg = if edit.hdr.enable_hdr && applies_film {
            if let Some(sid) = self.session_id {
                let peak = edit.hdr.peak_stops.clamp(0.5, 4.0);
                let curve = match &self.cached_hdr_curve {
                    Some((p, c)) if (*p - peak).abs() < 1e-4 => c.clone(),
                    _ => {
                        let c = engine.session_hdr_curve(sid, peak)?;
                        self.cached_hdr_curve = Some((peak, c.clone()));
                        c
                    }
                };
                let headroom = concrete_io
                    .map(|s| s.display_color().headroom_stops.max(0.0))
                    .unwrap_or(0.0);
                Some(HdrDisplayConfig {
                    curve,
                    display_headroom_stops: headroom,
                    peak_stops: peak,
                })
            } else {
                None
            }
        } else {
            None
        };

        let mut hdr_bins_64 = vec![0u32; 64];
        let mut hdr_share = 0.0f32;

        let vp_out = if let Some(spk_g) = concrete_grading {
            if let Some(ref cfg) = hdr_cfg {
                // Single-pass HDR + SDR scope path: avoids duplicate histogram readbacks AND computes
                // genuine 64-bin HDR headroom + above-white share even on SDR displays!
                let display_hdr_active = cfg.display_headroom_stops > 0.0;
                let mut l2_enc =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("spk_layer2_hdr_viewport_enc"),
                        });
                let graded = spk_g.layer2.encode_layer2_pass(
                    &gpu,
                    &mut l2_enc,
                    &proofed_p3,
                    &edit.adjustments,
                    &finished_masks,
                    active_lut,
                    display_hdr_active,
                    false,
                )?;

                let wm_out = if !full_marks.is_empty() {
                    gpu.queue.submit(Some(l2_enc.finish()));
                    l2_enc =
                        gpu.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("spk_post_wm_hdr_enc"),
                            });
                    Some(
                        spk_g
                            .watermarks
                            .composite_full_marks(&gpu, &graded, &full_marks)?,
                    )
                } else {
                    None
                };

                let sdr_img = wm_out.as_ref().map(|w| &w.image).unwrap_or(&graded);
                let hold_plane = wm_out
                    .as_ref()
                    .filter(|w| w.has_marks)
                    .map(|w| w.hold_one_minus_alpha.as_slice());

                let (final_img, scope_hdr_tex) = if display_hdr_active {
                    let ext = spk_g
                        .hdr
                        .apply_viewport_hdr(&gpu, &mut l2_enc, sdr_img, cfg, hold_plane)?;
                    gpu.queue.submit(Some(l2_enc.finish()));
                    (ext.clone(), ext)
                } else {
                    // On an SDR monitor (`display_headroom_stops == 0`), keep `final_img` SDR-encoded
                    // for the swapchain while evaluating full `peak_stops` HDR headroom for the scope!
                    let mut sim_cfg = cfg.clone();
                    sim_cfg.display_headroom_stops = cfg.peak_stops;
                    let sim_ext = spk_g.hdr.apply_viewport_hdr(
                        &gpu,
                        &mut l2_enc,
                        sdr_img,
                        &sim_cfg,
                        hold_plane,
                    )?;
                    gpu.queue.submit(Some(l2_enc.finish()));
                    (sdr_img.clone(), sim_ext)
                };

                let stride = if scope_hdr_tex.width.max(scope_hdr_tex.height) >= 1280 {
                    2
                } else {
                    1
                };
                let max_stops = cfg.peak_stops.max(0.5);
                let scope = spk_g.scopes_lt.compute_histogram_256_sdr_hdr(
                    &gpu,
                    &scope_hdr_tex,
                    true,
                    max_stops,
                    stride,
                )?;

                if scope.hdr_headroom_256.len() == 256 {
                    hdr_bins_64 = scope
                        .hdr_headroom_256
                        .chunks(4)
                        .map(|c| c.iter().copied().sum())
                        .collect();
                }
                let sampled_px = (scope_hdr_tex.width.div_ceil(stride) as u64)
                    * (scope_hdr_tex.height.div_ceil(stride) as u64);
                if sampled_px > 0 {
                    hdr_share =
                        ((scope.hdr_above_white_px as f64) / (sampled_px as f64)).clamp(0.0, 1.0)
                            as f32;
                }

                ViewportOutputGpu {
                    image: final_img,
                    histogram_rgb_luma_256x4: scope.sdr_rgb_luma_256x4,
                }
            } else {
                let mut l2_enc =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("spk_layer2_viewport_enc"),
                        });
                spk_g.render_layer2_viewport_with_watermarks(
                    &gpu,
                    &mut l2_enc,
                    &proofed_p3,
                    &edit.adjustments,
                    &finished_masks,
                    active_lut,
                    &full_marks,
                    None,
                )?
            }
        } else {
            let mut l2_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk_layer2_viewport_enc"),
                });
            let out = grading.render_layer2_viewport(
                &gpu,
                &mut l2_enc,
                &proofed_p3,
                &edit.adjustments,
                &finished_masks,
                active_lut,
                hdr_cfg.as_ref(),
            )?;
            gpu.queue.submit(Some(l2_enc.finish()));
            out
        };

        let out_w = vp_out.image.width;
        let out_h = vp_out.image.height;

        // Memoized `active_mask_u8`: empty when no mask layer is selected (zero per-frame MB allocation),
        // and cached + nearest-resized to `(out_w, out_h)` when a mask layer is selected!
        let active_mask_u8 = if let Some((m_stamp, mw, mh, m_u16)) = selected_baked_plane {
            match &self.cached_active_mask_u8 {
                Some((cs, cw, ch, bytes)) if *cs == m_stamp && *cw == out_w && *ch == out_h => {
                    bytes.clone()
                }
                _ => {
                    let converted = convert_baked_mask_to_u8(&m_u16, mw, mh, out_w, out_h);
                    self.cached_active_mask_u8 =
                        Some((m_stamp, out_w, out_h, converted.clone()));
                    converted
                }
            }
        } else {
            Vec::new()
        };

        let ev = EvaluatedFrame {
            width: out_w,
            height: out_h,
            original_rgba8: Vec::new(),
            developed_rgba8: Vec::new(),
            active_mask_u8,
            histogram_256x4: if vp_out.histogram_rgb_luma_256x4.len() == 1024 {
                vp_out.histogram_rgb_luma_256x4
            } else {
                vec![0u32; 1024]
            },
            hdr_bins_64,
            hdr_share,
            latitude: self.cached_latitude.clone(),
        };

        Ok((vp_out.image, before_p3, ev))
    }

    /// Executes a full-resolution (`RenderTier::Full`) atomic export through `SpkRawIoService::decode_to_gpu`,
    /// `SpkGradingPipeline::render_pre_film_extended` (including `MaskStage::Scene` & `WatermarkBase`),
    /// `SpkDarkroomEngine::render(RenderTier::Full)`, and `SpkRawIoService::export_frame`, reusing the
    /// shared primary `GpuContext` so GUI exports never create a second DX12/Vulkan device!
    #[allow(clippy::too_many_arguments)]
    pub fn export_full_on_gpu(
        &mut self,
        record_path: &str,
        file_stem: &str,
        fallback_linear_rgb: &[[f32; 3]],
        fallback_w: u32,
        fallback_h: u32,
        edit: &FrameEdit,
        recipe: &ExportRecipe,
        print_layout: Option<PrintLayout>,
        destination_folder: &Path,
        prefer_system_wic_raw: bool,
        engine: &dyn DarkroomEngine,
        io: &dyn RawIoService,
        grading: &dyn GradingPipeline,
        concrete_io: Option<&SpkRawIoService>,
        overscan_catalog: Option<&OverscanCatalog>,
    ) -> Result<ExportOutcome, SpkError> {
        let _ = grading;
        // Only the explicit empty-path demo call may materialize synthetic pixels.
        // Fail before provisioning a GPU or creating any destination for a missing original.
        let disk_path = Path::new(record_path);
        let has_real_file = !record_path.is_empty();
        if has_real_file && !disk_path.is_file() {
            return Err(SpkError::InvalidParam(format!("Original file unavailable: {}",disk_path.display())));
        }
        let binding = match &self.binding {
            Some(live) => Arc::clone(live),
            None => export_binding(engine)?,
        };
        let gpu = binding.gpu.clone();
        self.gpu_ctx = Some(gpu.clone());
        self.binding = Some(binding.clone());

        std::fs::create_dir_all(destination_folder)?;

        let (source_path_for_job, temp_source_cleanup, raw_full) = if has_real_file {
            let dec = io.decode_to_gpu(
                &gpu,
                &DecodeRequest {
                    path: disk_path.to_path_buf(),
                    max_long_edge: None,
                    decode: edit.decode.clone(),
                    prefer_system_wic: prefer_system_wic_raw,
                },
            )?;
            (disk_path.to_path_buf(), None, dec.linear_prophoto)
        } else {
            // Materialize a temporary source path carrying the exact `file_stem` so `ExportNaming` preserves it!
            let tmp_dir = std::env::temp_dir().join(format!("spklab_exp_src_{}", Uuid::new_v4()));
            std::fs::create_dir_all(&tmp_dir)?;
            let tmp_file = tmp_dir.join(format!("{file_stem}.png"));
            let mut rgba8 = vec![0u8; (fallback_w.max(1) * fallback_h.max(1) * 4) as usize];
            for (i, px) in fallback_linear_rgb.iter().enumerate() {
                if i * 4 + 3 < rgba8.len() {
                    let srgb = prophoto_linear_to_srgb8_rgba(*px);
                    rgba8[i * 4..i * 4 + 4].copy_from_slice(&srgb);
                }
            }
            let _ = image::save_buffer(
                &tmp_file,
                &rgba8,
                fallback_w.max(1),
                fallback_h.max(1),
                image::ColorType::Rgba8,
            );
            let handle = upload_linear_rgb_to_gpu(
                &gpu,
                fallback_w.max(1),
                fallback_h.max(1),
                fallback_linear_rgb,
                "export-demo-full",
            );
            (tmp_file, Some(tmp_dir), handle)
        };

        // Resolve per-device production `SpkGradingPipeline` & `MaskDetector` (strictly isolated per `wgpu::Device`).
        let (spk_g_arc, detector_arc) = binding.grading();
        let spk_g_ref: &SpkGradingPipeline = spk_g_arc.as_ref();
        let detector_ref: &dyn MaskDetector = detector_arc.as_ref();

        // Bake enabled `MaskStage::Scene` layers for full-resolution export!
        let mut scene_planes: Vec<SceneMaskPlane> = Vec::new();
        let mut scene_plane_stamps: Vec<String> = Vec::new();
        let has_enabled_scene_masks = edit
            .masks
            .iter()
            .any(|m| m.enabled && m.stage == MaskStage::Scene);
        if has_enabled_scene_masks {
            let export_src_key = format!("export|{record_path}|{}x{}", raw_full.width, raw_full.height);
            let found_set = self.ensure_found_masks(
                &gpu,
                &export_src_key,
                &raw_full,
                fallback_linear_rgb,
                has_real_file,
                &edit.crop,
                &edit.masks,
                detector_ref,
            );
            for layer in edit
                .masks
                .iter()
                .filter(|m| m.enabled && m.stage == MaskStage::Scene)
            {
                if scene_planes.len() >= MaskLayer::MAX_ACTIVE_PER_STAGE {
                    break;
                }
                if let Ok(baked) = spk_g_ref.mask_baker.bake_layer(
                    &gpu,
                    layer,
                    raw_full.width,
                    raw_full.height,
                    &found_set,
                    BooleanFoldFamily::Products,
                ) {
                    scene_plane_stamps.push(baked.stamp.clone());
                    scene_planes.push(baked.to_scene_mask_plane(layer));
                }
            }
        }
        let scene_ref_pairs: Vec<(&str, &SceneMaskPlane)> = scene_plane_stamps
            .iter()
            .map(String::as_str)
            .zip(scene_planes.iter())
            .collect();
        let scene_stamp = compute_scene_layers_stamp(&scene_ref_pairs);

        let base_marks: Vec<_> = edit
            .watermarks
            .iter()
            .filter(|w| w.enabled && w.stage == WatermarkStage::Base)
            .cloned()
            .collect();
        let applies_film = edit.applies_film();
        let pre_is_noop = edit.repairs.is_empty()
            && base_marks.is_empty()
            && (applies_film || scene_planes.is_empty());
        let pre_film = if pre_is_noop {
            raw_full
        } else {
            spk_g_ref.render_pre_film_extended(
                &gpu,
                &raw_full,
                &edit.repairs,
                Some(build_crop_quad(&edit.crop)),
                &base_marks,
                edit.exposure_compensation_ev,
                edit.digital_intermediate,
                if applies_film { &[] } else { &scene_planes },
            )?
        };

        let (developed_working, hdr_curve) = if applies_film {
            let mut wire_map = build_wire_map_from_edit_for_source(
                edit,
                3400,
                pre_film.width,
                pre_film.height,
                overscan_catalog,
            );
            wire_map.insert("scene_layers".to_owned(), json!(scene_stamp));
            let open_json = serde_json::to_string(&wire_map)
                .map_err(|e| SpkError::InvalidParam(e.to_string()))?;
            let exp_sid = engine.open_device_frame(&gpu, &pre_film, &open_json)?;
            if !scene_planes.is_empty() {
                if let Err(e) = engine.set_scene_layers(exp_sid, &scene_stamp, &scene_planes) {
                    engine.release_session(exp_sid);
                    if let Some(tmp_dir) = temp_source_cleanup {
                        let _ = std::fs::remove_dir_all(tmp_dir);
                    }
                    return Err(e);
                }
            }
            let rendered = engine.render(&gpu, exp_sid, RenderTier::Full);
            let curve = if edit.hdr.enable_hdr {
                engine
                    .session_hdr_curve(exp_sid, edit.hdr.peak_stops.clamp(0.5, 4.0))
                    .ok()
            } else {
                None
            };
            engine.release_session(exp_sid);
            match rendered {
                Ok(r) => (r, curve),
                Err(e) => {
                    if let Some(tmp_dir) = temp_source_cleanup {
                        let _ = std::fs::remove_dir_all(tmp_dir);
                    }
                    return Err(e);
                }
            }
        } else {
            // Encode linear ProPhoto (`cctf_mode = 4`) to ROMM ProPhoto (`cctf_mode = 1`) for `execute_export_job`
            let romm = if let Some(spk_io) = concrete_io {
                let mut setup = spk_io.output_transform_setup(
                    ColorSpaceTarget::ProPhotoRgb.engine_name(),
                    ColorSpaceTarget::ProPhotoRgb.engine_name(),
                    false,
                )?;
                setup.source_cctf_mode = 4;
                setup.cam16_active = false;
                let mut enc = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("spk_export_filmoff_romm"),
                    });
                let out = spk_io.output_transformer().encode_to_texture(
                    &gpu,
                    &mut enc,
                    &pre_film,
                    &setup,
                    ColorSpaceTarget::ProPhotoRgb.engine_name(),
                )?;
                gpu.queue.submit(Some(enc.finish()));
                out
            } else {
                pre_film
            };
            (romm, None)
        };

        let job = ExportJob {
            source_path: source_path_for_job,
            developed_working,
            edit: edit.clone(),
            recipe: recipe.clone(),
            print_layout,
            destination_folder: destination_folder.to_path_buf(),
            hdr_curve,
        };
        let outcome = io.export_frame(&gpu, &job);

        if let Some(tmp_dir) = temp_source_cleanup {
            let _ = std::fs::remove_dir_all(tmp_dir);
        }

        outcome
    }
}

/// Coalesced viewport render request submitted to the `"com.spektralab.engine"` background serial
/// worker thread (`ENGINE-WIRING.md` §3 `"one door"` rule: UI pages never call the darkroom engine
/// synchronously on the Win32 main thread).
pub struct ViewportJobRequest {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_info: Option<wgpu::AdapterInfo>,
    pub egui_ctx: egui::Context,
    pub image_id: String,
    pub record_path: String,
    pub fallback_linear_rgb: Arc<Vec<[f32; 3]>>,
    pub fallback_w: u32,
    pub fallback_h: u32,
    pub edit: FrameEdit,
    pub selected_mask_idx: Option<usize>,
    pub active_lut: Option<CubeLutData>,
    pub canvas_gamut: ColorSpaceTarget,
    pub preview_long_edge: u32,
    pub prefer_system_wic_raw: bool,
    pub engine: Arc<dyn DarkroomEngine>,
    pub io: Arc<dyn RawIoService>,
    pub grading: Arc<dyn GradingPipeline>,
    pub detector: Arc<dyn MaskDetector>,
    pub concrete_io: Option<Arc<SpkRawIoService>>,
    pub concrete_grading: Option<Arc<SpkGradingPipeline>>,
    pub overscan_catalog: OverscanCatalog,
}

pub struct ViewportJobResult {
    pub(crate) source_geometry: Option<crate::shell::photo_readout::DecodedGeometry>,
    pub image_id: String,
    pub after_gpu: GpuImageHandle,
    pub before_gpu: GpuImageHandle,
    pub evaluated: EvaluatedFrame,
}

#[derive(Default)]
struct AsyncWorkerState {
    pending: Option<(u64, ViewportJobRequest)>,
    completed: Option<ViewportJobResult>,
    running_image_id: Option<String>,
    running_session: Option<(SessionId, Arc<dyn DarkroomEngine>)>,
    last_engine: Option<Arc<dyn DarkroomEngine>>,
    last_grading: Option<Arc<SpkGradingPipeline>>,
    idle_trimmed: bool,
    shutdown: bool,
}

struct AsyncWorkerShared {
    state: Mutex<AsyncWorkerState>,
    cvar: Condvar,
    busy: AtomicBool,
    job_seq: AtomicU64,
    coalesced_count: AtomicU64,
    last_render_us: AtomicU64,
}

/// Background `"One Door"` serial GPU darkroom queue (`com.spektralab.engine` parity).
///
/// Guarantees:
/// 1. Only **one** GPU darkroom render runs at a time on a dedicated background thread, keeping
///    `ActiveGpuSessionCache` (`SessionId` + `CMY_FILM` negative + `proofed_p3`) hot across edits.
/// 2. Rapid slider scrubs overwrite `pending`, coalescing intermediate positions with zero queue backlog.
/// 3. Switching photos signals `engine.cancel(sid)` immediately on any in-flight render and drops stale results.
/// 4. Idle timeout (`5 s`) trims pooled GPU buffers down to `128 MiB`.
pub struct AsyncViewportWorker {
    shared: Arc<AsyncWorkerShared>,
    worker_handle: Option<JoinHandle<()>>,
}

impl Default for AsyncViewportWorker {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncViewportWorker {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(AsyncWorkerShared {
                state: Mutex::new(AsyncWorkerState::default()),
                cvar: Condvar::new(),
                busy: AtomicBool::new(false),
                job_seq: AtomicU64::new(0),
                coalesced_count: AtomicU64::new(0),
                last_render_us: AtomicU64::new(0),
            }),
            worker_handle: None,
        }
    }

    fn ensure_started(&mut self) {
        if self.worker_handle.is_some() {
            return;
        }
        let shared = Arc::clone(&self.shared);
        let handle = std::thread::Builder::new()
            .name("com.spektralab.engine".into())
            .spawn(move || {
                let mut session_cache = ActiveGpuSessionCache::default();
                let idle_trim_wait = Duration::from_secs(5);

                loop {
                    let next_item = {
                        let mut guard = shared.state.lock();
                        while guard.pending.is_none() && !guard.shutdown {
                            if !guard.idle_trimmed {
                                let res = shared.cvar.wait_for(&mut guard, idle_trim_wait);
                                if res.timed_out() && guard.pending.is_none() && !guard.shutdown {
                                    guard.idle_trimmed = true;
                                    let eng_opt = guard.last_engine.clone();
                                    let grd_opt = guard.last_grading.clone();
                                    drop(guard);
                                    if let Some(eng) = eng_opt {
                                        let _ = eng.trim_pool(128 * 1024 * 1024);
                                    }
                                    if let Some(grd) = grd_opt {
                                        grd.trim_caches();
                                    }
                                    guard = shared.state.lock();
                                }
                            } else {
                                shared.cvar.wait(&mut guard);
                            }
                        }
                        if guard.shutdown {
                            let last_eng = guard.last_engine.take();
                            drop(guard);
                            if let Some(eng) = last_eng {
                                session_cache.release(eng.as_ref());
                            }
                            break;
                        }
                        shared.busy.store(true, Ordering::Release);
                        guard.idle_trimmed = false;
                        guard.pending.take()
                    };

                    let Some((_seq, job)) = next_item else {
                        shared.busy.store(false, Ordering::Release);
                        continue;
                    };

                    let bound = session_cache.ensure_gpu_context_for_engine(
                        &job.device, &job.queue, job.adapter_info.clone(), Some(job.engine.as_ref()),
                    );
                    if bound.is_ok() {
                        if let (Some(cg), Some(binding)) = (&job.concrete_grading, &session_cache.binding) {
                            binding.grading.lock().get_or_insert_with(|| (Arc::clone(cg), Arc::clone(&job.detector)));
                        }
                    }
                    {
                        let mut guard = shared.state.lock();
                        guard.running_image_id = Some(job.image_id.clone());
                        guard.running_session = session_cache
                            .session_id
                            .map(|sid| (sid, Arc::clone(&job.engine)));
                        guard.last_engine = Some(Arc::clone(&job.engine));
                        guard.last_grading = job.concrete_grading.clone();
                    }

                    let job_img_for_cb = job.image_id.clone();
                    let job_eng_for_cb = Arc::clone(&job.engine);
                    let shared_for_cb = Arc::clone(&shared);
                    let on_session_cb = move |sid_opt: Option<SessionId>| {
                        let cancel_immediately = {
                            let mut guard = shared_for_cb.state.lock();
                            guard.running_session =
                                sid_opt.map(|s| (s, Arc::clone(&job_eng_for_cb)));
                            sid_opt.filter(|_| {
                                guard.shutdown
                                    || guard
                                        .pending
                                        .as_ref()
                                        .is_some_and(|(_, next)| next.image_id != job_img_for_cb)
                            })
                        };
                        if let Some(sid) = cancel_immediately {
                            job_eng_for_cb.cancel(sid);
                        }
                    };

                    let t0 = Instant::now();
                    let res = bound.and_then(|_| session_cache.evaluate_viewport_on_gpu_inner(
                        &job.device,
                        &job.queue,
                        job.adapter_info,
                        &job.image_id,
                        &job.record_path,
                        &job.fallback_linear_rgb,
                        job.fallback_w,
                        job.fallback_h,
                        &job.edit,
                        job.selected_mask_idx,
                        job.active_lut.as_ref(),
                        job.canvas_gamut,
                        job.preview_long_edge,
                        job.prefer_system_wic_raw,
                        job.engine.as_ref(),
                        job.io.as_ref(),
                        job.grading.as_ref(),
                        job.detector.as_ref(),
                        job.concrete_io.as_deref(),
                        job.concrete_grading.as_deref(),
                        Some(&job.overscan_catalog),
                        Some(&on_session_cb),
                    ));
                    shared.last_render_us.store(
                        t0.elapsed().as_micros().min(u64::MAX as u128) as u64,
                        Ordering::Relaxed,
                    );

                    match res {
                        Ok((after_gpu, before_gpu, evaluated)) => {
                            let mut guard = shared.state.lock();
                            guard.running_image_id = None;
                            guard.running_session = session_cache
                                .session_id
                                .map(|sid| (sid, Arc::clone(&job.engine)));
                            // Drop stale result if user already switched to a different photo in `pending`.
                            let superseded_by_other_photo = guard
                                .pending
                                .as_ref()
                                .is_some_and(|(_, next)| next.image_id != job.image_id);
                            let still_idle = guard.pending.is_none();
                            if !superseded_by_other_photo {
                                guard.completed = Some(ViewportJobResult {
                                    source_geometry: session_cache.source_geometry.clone(),
                                    image_id: job.image_id,
                                    after_gpu,
                                    before_gpu,
                                    evaluated,
                                });
                            }
                            if still_idle {
                                shared.busy.store(false, Ordering::Release);
                            }
                            drop(guard);
                            if !superseded_by_other_photo {
                                job.egui_ctx.request_repaint();
                            }
                        }
                        Err(err) => {
                            if !matches!(err, SpkError::Cancelled) {
                                log::warn!("Background viewport GPU render failed: {err}");
                            }
                            let mut guard = shared.state.lock();
                            guard.running_image_id = None;
                            guard.running_session = session_cache
                                .session_id
                                .map(|sid| (sid, Arc::clone(&job.engine)));
                            if guard.pending.is_none() {
                                shared.busy.store(false, Ordering::Release);
                            }
                        }
                    }
                }
            })
            .expect("spawn com.spektralab.engine worker");
        self.worker_handle = Some(handle);
    }

    /// Submits a viewport render job without blocking the UI thread, coalescing any unstarted job
    /// and preempting any in-flight render if `image_id` changed.
    pub fn submit(&mut self, job: ViewportJobRequest) {
        self.ensure_started();
        let seq = self.shared.job_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let cancel_target = {
            let mut guard = self.shared.state.lock();
            if guard.pending.is_some() {
                self.shared.coalesced_count.fetch_add(1, Ordering::Relaxed);
            }
            let cancel_old = if guard
                .running_image_id
                .as_deref()
                .is_some_and(|cur| cur != job.image_id)
            {
                guard.running_session.clone()
            } else {
                None
            };
            guard.pending = Some((seq, job));
            self.shared.busy.store(true, Ordering::Release);
            self.shared.cvar.notify_one();
            cancel_old
        };
        if let Some((sid, eng)) = cancel_target {
            eng.cancel(sid);
        }
    }

    /// Takes the most recently finished GPU viewport render, if ready (`< 0.01 ms` non-blocking).
    pub fn take_completed(&self) -> Option<ViewportJobResult> {
        self.shared.state.lock().completed.take()
    }

    /// Returns `true` while a background darkroom job is queued or executing.
    pub fn is_busy(&self) -> bool {
        self.shared.busy.load(Ordering::Acquire)
    }

    /// Returns the number of intermediate viewport requests coalesced before starting.
    pub fn coalesced_count(&self) -> u64 {
        self.shared.coalesced_count.load(Ordering::Relaxed)
    }

    /// Returns the duration of the most recent background GPU viewport evaluation in milliseconds.
    pub fn last_render_ms(&self) -> f64 {
        (self.shared.last_render_us.load(Ordering::Relaxed) as f64) / 1000.0
    }
}

impl Drop for AsyncViewportWorker {
    fn drop(&mut self) {
        let cancel_target = {
            let mut guard = self.shared.state.lock();
            guard.pending = None;
            guard.shutdown = true;
            guard.running_session.take()
        };
        if let Some((sid, eng)) = cancel_target {
            eng.cancel(sid);
        }
        self.shared.cvar.notify_all();
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_photo::generate_linear_scene_rgb;
    use crate::shell::SpektraLabShell;
    use spk_contracts::model::{FoundMaskKind, Layer2Params, MaskCombineOp, MaskMadeOn, MaskPart};

    // Never bind the global IPC endpoint or open the user's catalog in GPU tests.
    struct TestGpuData(std::path::PathBuf);
    impl TestGpuData {
        fn new() -> Self { Self(std::env::temp_dir().join(format!("spk_gpu_fixture_{}", Uuid::new_v4()))) }
        fn shell(&self) -> SpektraLabShell { SpektraLabShell::bootstrap_production_in(&self.0, false).expect("isolated shell") }
    }
    impl Drop for TestGpuData {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    #[test]
    fn replacing_a_file_refreshes_before_and_after_without_changing_catalog_id() {
        struct GeneratedFile(std::path::PathBuf);
        impl Drop for GeneratedFile {
            fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
        }
        let file = GeneratedFile(std::env::temp_dir().join(format!("spk-source-{}.bmp", Uuid::new_v4())));
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let scratch = TestGpuData::new();
        let mut shell = scratch.shell();
        let edit = FrameEdit::default();
        let mut render = |w: u32, h: u32, rgb: [u8; 3]| {
            image::RgbImage::from_pixel(w, h, image::Rgb(rgb)).save(&file.0).unwrap();
            let (after, before, _) = shell.gpu_session.evaluate_viewport_on_gpu(
                &gpu.device, &gpu.queue, Some(gpu.adapter_info.clone()), "same-photo",
                file.0.to_str().unwrap(), &[], 1, 1, &edit, None, None,
                ColorSpaceTarget::SRgb, 800, false, shell.engine.as_ref(), shell.io.as_ref(),
                shell.grading.as_ref(), shell.detector.as_ref(), shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(), Some(&shell.overscan_catalog),
            ).unwrap();
            ((before.width, before.height), (after.width, after.height))
        };
        let first = render(64, 48, [200, 50, 30]);
        let replaced = render(48, 32, [10, 100, 200]);
        assert_eq!(first.0, (64, 48));
        assert_eq!(replaced.0, (48, 32));
        assert_ne!(first.1, replaced.1, "graded output must follow the new source too");
    }

    #[test]
    fn scene_stamp_detects_equal_length_value_mutations() {
        let p1 = SceneMaskPlane {
            width: 64,
            height: 64,
            mask_u16: vec![32768; 64 * 64],
            exposure_ev: 0.5,
            temperature: 0.0,
            tint: 0.0,
            opacity: 1.0,
        };
        let mut p2 = p1.clone();
        p2.exposure_ev = 1.5; // Same JSON string byte length as `0.5`!

        let s1 = compute_scene_layers_stamp(&[("plane-a", &p1)]);
        let s2 = compute_scene_layers_stamp(&[("plane-a", &p2)]);
        assert_ne!(
            s1, s2,
            "scene_stamp must hash parameter values rather than string byte length"
        );
    }

    #[test]
    fn overscan_gate_fallback_matches_real_catalog_ids() {
        // 4:3 frame (`1200x900`) fitted to `120_6x6` (`1:1`) and `135_xpan` (`65:24`) without catalog
        let sq = fit_crop_to_overscan_gate(0.0, 0.0, 1.0, 1.0, 0, 1200, 900, "120_6x6", false, None)
            .expect("120_6x6 must match");
        assert!(((sq.2 * 1200.0) - (sq.3 * 900.0)).abs() < 1.0);

        let xp =
            fit_crop_to_overscan_gate(0.0, 0.0, 1.0, 1.0, 0, 1200, 900, "135_xpan", false, None)
                .expect("135_xpan must match");
        let aspect = (xp.2 * 1200.0) / (xp.3 * 900.0);
        assert!((aspect - (65.0 / 24.0)).abs() < 0.05);
    }

    #[test]
    fn independent_instances_cannot_alias_the_viewport_or_export_device() {
        let a = GpuContext::new_headless().unwrap();
        let b = GpuContext::new_headless().unwrap();
        assert!(same_native_device(&a.device, &(*a.device).clone()));
        assert!(!same_native_device(&a.device, &b.device));
        let engine = spk_engine::StubDarkroomEngine::new();
        let key = engine_key(&engine);
        let mut cache_a = ActiveGpuSessionCache::default();
        let ctx_a = cache_a.ensure_gpu_context_for_engine(&a.device, &a.queue, Some(a.adapter_info.clone()), Some(&engine)).unwrap();
        assert!(Arc::ptr_eq(&export_binding(&engine).unwrap().gpu.device, &ctx_a.device));
        assert!(cache_a.ensure_gpu_context_for_engine(&b.device, &b.queue, Some(b.adapter_info.clone()), Some(&engine)).is_err());
        let mut cache_b = ActiveGpuSessionCache::default();
        let ctx_b = cache_b.ensure_gpu_context_for_engine(&b.device, &b.queue, Some(b.adapter_info.clone()), Some(&engine)).unwrap();
        let ctx_export = export_binding(&engine).unwrap();
        assert!(Arc::ptr_eq(&ctx_export.gpu.device, &ctx_b.device));
        assert!(same_native_device(&ctx_b.device, &b.device));
        assert!(!Arc::ptr_eq(&ctx_b.device, &ctx_a.device));
        assert!(!Arc::ptr_eq(&ctx_export.grading().0, &cache_a.binding.as_ref().unwrap().grading().0));
        drop(ctx_export); drop(cache_b);
        assert!(bindings().lock().get(&key).and_then(|w| w.upgrade()).is_none());
    }

    #[test]
    fn viewport_layer2_scrub_cache_ai_found_mask_hdr_scope_and_shared_export_device() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let scratch = TestGpuData::new();
        let mut shell = scratch.shell();
        let scene = generate_linear_scene_rgb(320, 240, 0);

        let mut edit = FrameEdit::default();
        edit.hdr.enable_hdr = true;
        edit.hdr.peak_stops = 2.5;
        // Add an enabled AI Subject (`Found`) Finished mask to verify non-zero detection!
        let mut mask = MaskLayer {
            id: Uuid::new_v4(),
            name: "Subject Boost".to_owned(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.0,
            made_on: MaskMadeOn::default(),
            parts: vec![MaskPart {
                id: Uuid::new_v4(),
                op: MaskCombineOp::Add,
                inverted: false,
                enabled: true,
                geometry: MaskGeometry::Found {
                    kind: FoundMaskKind::Subject,
                    detector_revision: "spk-saliency-v1".to_owned(),
                },
            }],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: Layer2Params::default(),
        };
        mask.finished_adjustments.exposure = 0.6;
        edit.masks.push(mask);

        // 1. Initial full render (populates Stage 1A negative, Stage 1B proofed_p3, AI Found mask, HDR scope)
        let (after0, _before0, ev0) = shell
            .gpu_session
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "perf-test-photo",
                "",
                &scene,
                320,
                240,
                &edit,
                Some(0),
                None,
                ColorSpaceTarget::SRgb, // Also exercise Soft-Proofing cache freshness!
                1280,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("initial viewport eval");

        assert!(
            ev0.active_mask_u8.iter().any(|&v| v > 0),
            "AI Found Subject mask must receive real sRGB8 scene pixels and produce non-zero mask!"
        );
        assert_eq!(ev0.hdr_bins_64.len(), 64);
        assert!(
            ev0.hdr_bins_64.iter().copied().sum::<u32>() > 0 && ev0.hdr_share > 0.0,
            "HDR histogram must report real headroom bins & share when edit.hdr.enable_hdr is active"
        );

        // 2. Pure Layer-2 scrub (selected_mask_idx = None, hdr off for pure L2 latency measurement):
        edit.hdr.enable_hdr = false;
        let _ = shell
            .gpu_session
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "perf-test-photo",
                "",
                &scene,
                320,
                240,
                &edit,
                None,
                None,
                ColorSpaceTarget::SRgb,
                1280,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("warm sdr l2");

        let proof_stamp_before = shell
            .gpu_session
            .cached_proofed_p3
            .as_ref()
            .unwrap()
            .1
            .stamp
            .clone();
        let t_l2 = Instant::now();
        edit.adjustments.contrast = 24.0;
        let (_after_l2, _, ev_l2) = shell
            .gpu_session
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "perf-test-photo",
                "",
                &scene,
                320,
                240,
                &edit,
                None,
                None,
                ColorSpaceTarget::SRgb,
                1280,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("l2 scrub");
        let l2_ms = t_l2.elapsed().as_secs_f64() * 1000.0;
        assert!(
            ev_l2.active_mask_u8.is_empty(),
            "unselected mask must not allocate multi-MB zeroed active_mask_u8 buffer"
        );
        assert_eq!(
            shell
                .gpu_session
                .cached_proofed_p3
                .as_ref()
                .unwrap()
                .1
                .stamp,
            proof_stamp_before,
            "pure Layer-2 scrub must reuse cached_proofed_p3 without re-running Stage 1A/1B"
        );
        assert!(
            l2_ms < 15.0,
            "pure Layer-2 scrub took {l2_ms:.2} ms (expected fast cached L2 pass)"
        );

        // 3. Stage 1B `reprint` under Soft-Proofing (`SRgb`) must NOT return stale `GamutProof` texture!
        let px_before_reprint = read_gpu_image_rgba_f32(&gpu, &after0).expect("px0");
        edit.enlarger.print_exposure = 1.25;
        let (after_reprint, _, _) = shell
            .gpu_session
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "perf-test-photo",
                "",
                &scene,
                320,
                240,
                &edit,
                None,
                None,
                ColorSpaceTarget::SRgb,
                1280,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("reprint under soft proof");
        let px_after_reprint = read_gpu_image_rgba_f32(&gpu, &after_reprint).expect("px1");
        assert!(
            (px_before_reprint[px_before_reprint.len() / 2][0]
                - px_after_reprint[px_after_reprint.len() / 2][0])
                .abs()
                > 1e-2,
            "reprint under Soft-Proofing must update proofed pixels (monotonic working_gen stamp)"
        );

        // 4. Fresh `ActiveGpuSessionCache::default()` (simulating GUI shell export when worker owns viewport)
        // must reuse the shared `Arc<Device>` without creating a second DX12/Vulkan device!
        let mut fresh_export_session = ActiveGpuSessionCache::default();
        let tmp_out = std::env::temp_dir().join(format!("spk_perf_exp_{}", Uuid::new_v4()));
        let recipe = ExportRecipe::built_in()[0].clone();
        let outcome = fresh_export_session
            .export_full_on_gpu(
                "",
                "SharedDeviceExport",
                &scene,
                160,
                120,
                &edit,
                &recipe,
                None,
                &tmp_out,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.concrete_io.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("export_full_on_gpu");
        assert!(outcome.written_path.is_file());
        let exp_dev = &fresh_export_session.gpu_ctx.as_ref().unwrap().device;
        let vp_dev = &shell.gpu_session.gpu_ctx.as_ref().unwrap().device;
        assert!(
            Arc::ptr_eq(exp_dev, vp_dev) && exp_dev.as_ref() == gpu.device.as_ref(),
            "export_full_on_gpu must reuse exact Arc<wgpu::Device> pointer (so GpuBackend shader caches hit 100%) instead of creating a second device"
        );
        let _ = std::fs::remove_dir_all(tmp_out);
        shell.gpu_session.release(shell.engine.as_ref());
    }

    #[test]
    fn async_viewport_worker_coalesces_scrubs_and_export_honors_scene_masks() {
        use spk_contracts::model::LinearGradientMask;

        let gpu = GpuContext::new_headless().expect("headless gpu");
        let scratch = TestGpuData::new();
        let shell = scratch.shell();
        let scene = Arc::new(generate_linear_scene_rgb(240, 160, 1));
        let egui_ctx = egui::Context::default();

        // 1. Submit 24 rapid slider increments to `AsyncViewportWorker`: intermediate frames must coalesce!
        let mut worker = AsyncViewportWorker::new();
        for step in 0..24 {
            let mut edit = FrameEdit::default();
            edit.adjustments.exposure = (step as f32) * 0.05;
            worker.submit(ViewportJobRequest {
                device: (*gpu.device).clone(),
                queue: (*gpu.queue).clone(),
                adapter_info: Some(gpu.adapter_info.clone()),
                egui_ctx: egui_ctx.clone(),
                image_id: "coalesce-photo".to_owned(),
                record_path: String::new(),
                fallback_linear_rgb: Arc::clone(&scene),
                fallback_w: 240,
                fallback_h: 160,
                edit,
                selected_mask_idx: None,
                active_lut: None,
                canvas_gamut: ColorSpaceTarget::DisplayP3,
                preview_long_edge: 1280,
                prefer_system_wic_raw: false,
                engine: Arc::clone(&shell.engine),
                io: Arc::clone(&shell.io),
                grading: Arc::clone(&shell.grading),
                detector: Arc::clone(&shell.detector),
                concrete_io: shell.concrete_io.clone(),
                concrete_grading: shell.concrete_grading.clone(),
                overscan_catalog: shell.overscan_catalog.clone(),
            });
        }

        let deadline = Instant::now() + Duration::from_secs(10);
        while worker.is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!worker.is_busy(), "AsyncViewportWorker must drain coalesced burst");
        assert!(
            worker.coalesced_count() >= 15,
            "expected >= 15 coalesced jobs out of 24 rapid submits, got {}",
            worker.coalesced_count()
        );
        let done = worker.take_completed().expect("completed final viewport frame");
        assert_eq!(done.image_id, "coalesce-photo");
        drop(worker);

        // 2. Verify `export_full_on_gpu` applies `MaskStage::Scene` masks in BOTH Film-On and Film-Off modes!
        let recipe = ExportRecipe::built_in()[3].clone(); // 16-bit TIFF · ProPhoto
        let mut session = ActiveGpuSessionCache::default();
        let tmp_dir = std::env::temp_dir().join(format!("spk_scene_exp_{}", Uuid::new_v4()));

        for film_on in [true, false] {
            let mut base_edit = FrameEdit::default();
            if !film_on {
                base_edit.set_applies_film(false);
            }
            base_edit.auto_exposure = false;

            let mut masked_edit = base_edit.clone();
            masked_edit.masks.push(MaskLayer {
                id: Uuid::new_v4(),
                name: "Scene Boost".to_owned(),
                stage: MaskStage::Scene,
                enabled: true,
                inverted: false,
                opacity: 1.0,
                feather: 0.0,
                made_on: MaskMadeOn::default(),
                parts: vec![MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Linear(LinearGradientMask {
                        start: [0.0, 0.0],
                        end: [0.0, 1.0],
                    }),
                }],
                scene_exposure_ev: 2.0,
                scene_temperature: 0.0,
                scene_tint: 0.0,
                finished_adjustments: Layer2Params::default(),
            });

            let sub_base = tmp_dir.join(format!("base_{film_on}"));
            let sub_mask = tmp_dir.join(format!("mask_{film_on}"));
            let out_base = session
                .export_full_on_gpu(
                    "",
                    "SceneBase",
                    &scene,
                    160,
                    120,
                    &base_edit,
                    &recipe,
                    None,
                    &sub_base,
                    false,
                    shell.engine.as_ref(),
                    shell.io.as_ref(),
                    shell.grading.as_ref(),
                    shell.concrete_io.as_deref(),
                    Some(&shell.overscan_catalog),
                )
                .expect("base export");
            let out_mask = session
                .export_full_on_gpu(
                    "",
                    "SceneMasked",
                    &scene,
                    160,
                    120,
                    &masked_edit,
                    &recipe,
                    None,
                    &sub_mask,
                    false,
                    shell.engine.as_ref(),
                    shell.io.as_ref(),
                    shell.grading.as_ref(),
                    shell.concrete_io.as_deref(),
                    Some(&shell.overscan_catalog),
                )
                .expect("masked export");

            let img_b = image::open(&out_base.written_path).expect("open base").to_rgb16();
            let img_m = image::open(&out_mask.written_path).expect("open mask").to_rgb16();
            let sum_b: u64 = img_b.as_raw().iter().map(|&v| v as u64).sum();
            let sum_m: u64 = img_m.as_raw().iter().map(|&v| v as u64).sum();
            assert_ne!(
                sum_b, sum_m,
                "export_full_on_gpu (film_on={film_on}) must apply MaskStage::Scene exposure delta!"
            );
        }

        let _ = std::fs::remove_dir_all(tmp_dir);
    }

    struct SpyDarkroomEngine {
        inner: Arc<dyn DarkroomEngine>,
        live_sessions: Mutex<std::collections::HashSet<SessionId>>,
        cancelled_sessions: Mutex<Vec<SessionId>>,
        fail_next_render: AtomicBool,
        fail_next_reprint: AtomicBool,
        on_render_enter: Mutex<Option<Box<dyn FnOnce(SessionId) + Send>>>,
    }

    impl SpyDarkroomEngine {
        fn new(inner: Arc<dyn DarkroomEngine>) -> Self {
            Self {
                inner,
                live_sessions: Mutex::new(std::collections::HashSet::new()),
                cancelled_sessions: Mutex::new(Vec::new()),
                fail_next_render: AtomicBool::new(false),
                fail_next_reprint: AtomicBool::new(false),
                on_render_enter: Mutex::new(None),
            }
        }
    }

    impl DarkroomEngine for SpyDarkroomEngine {
        fn open_device_frame(
            &self,
            gpu: &GpuContext,
            source: &GpuImageHandle,
            wire_json: &str,
        ) -> Result<SessionId, SpkError> {
            let sid = self.inner.open_device_frame(gpu, source, wire_json)?;
            self.live_sessions.lock().insert(sid);
            Ok(sid)
        }

        fn set_params_delta(
            &self,
            session: SessionId,
            delta_json: &str,
        ) -> Result<InvalidationKind, SpkError> {
            self.inner.set_params_delta(session, delta_json)
        }

        fn set_scene_layers(
            &self,
            session: SessionId,
            stamp: &str,
            layers: &[SceneMaskPlane],
        ) -> Result<(), SpkError> {
            self.inner.set_scene_layers(session, stamp, layers)
        }

        fn render(
            &self,
            gpu: &GpuContext,
            session: SessionId,
            tier: RenderTier,
        ) -> Result<GpuImageHandle, SpkError> {
            let hook = self.on_render_enter.lock().take();
            if let Some(cb) = hook {
                cb(session);
            }
            if self.fail_next_render.swap(false, Ordering::SeqCst) {
                return Err(SpkError::Cancelled);
            }
            self.inner.render(gpu, session, tier)
        }

        fn reprint(
            &self,
            gpu: &GpuContext,
            session: SessionId,
            tier: RenderTier,
        ) -> Result<GpuImageHandle, SpkError> {
            if self.fail_next_reprint.swap(false, Ordering::SeqCst) {
                return Err(SpkError::Cancelled);
            }
            self.inner.reprint(gpu, session, tier)
        }

        fn preview_stock_lut(
            &self,
            gpu: &GpuContext,
            session: SessionId,
            print_stock: &str,
            max_edge: u32,
        ) -> Result<GpuImageHandle, SpkError> {
            self.inner
                .preview_stock_lut(gpu, session, print_stock, max_edge)
        }

        fn output_transform_setup(
            &self,
            src_space: &str,
            dst_space: &str,
            lightness_active: bool,
        ) -> Result<spk_contracts::traits::OutputTransformSetup, SpkError> {
            self.inner
                .output_transform_setup(src_space, dst_space, lightness_active)
        }

        fn scene_latitude(
            &self,
            gpu: &GpuContext,
            session: SessionId,
            req: &LatitudeRequest,
        ) -> Result<LatitudeReply, SpkError> {
            self.inner.scene_latitude(gpu, session, req)
        }

        fn session_hdr_curve(
            &self,
            session: SessionId,
            peak_ev: f32,
        ) -> Result<HdrSessionCurve, SpkError> {
            self.inner.session_hdr_curve(session, peak_ev)
        }

        fn release_session(&self, session: SessionId) {
            self.live_sessions.lock().remove(&session);
            self.inner.release_session(session);
        }

        fn cancel(&self, session: SessionId) {
            self.cancelled_sessions.lock().push(session);
            self.inner.cancel(session);
        }

        fn trim_pool(&self, keep_bytes: u64) -> u64 {
            self.inner.trim_pool(keep_bytes)
        }
    }

    #[test]
    fn reopen_cancellation_and_preemption_cancel_live_session_and_never_leak() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let scratch = TestGpuData::new();
        let shell = scratch.shell();
        let spy = Arc::new(SpyDarkroomEngine::new(Arc::clone(&shell.engine)));
        let scene_a = Arc::new(generate_linear_scene_rgb(160, 120, 0));
        let scene_b = Arc::new(generate_linear_scene_rgb(160, 120, 2));

        // Part A: Direct `need_reopen` failure/cancellation must release the newly opened `SessionId` (0 leaks)!
        let mut cache = ActiveGpuSessionCache::default();
        spy.fail_next_render.store(true, Ordering::SeqCst);
        let err_res = cache.evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            Some(gpu.adapter_info.clone()),
            "photo-leak-check",
            "",
            &scene_a,
            160,
            120,
            &FrameEdit::default(),
            None,
            None,
            ColorSpaceTarget::DisplayP3,
            1280,
            false,
            spy.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        );
        assert!(matches!(err_res, Err(SpkError::Cancelled)));
        assert!(cache.session_id.is_none());
        assert!(
            spy.live_sessions.lock().is_empty(),
            "failed/cancelled need_reopen must release its newly opened SessionId with zero leaks"
        );

        // Part B: `AsyncViewportWorker` switching `photo-1 -> photo-2` mid-`need_reopen` must cancel
        // the LIVE `sid_new` (NOT `None` or a destroyed previous session) and finish `photo-2` cleanly!
        let (entered_tx, entered_rx) = crossbeam_channel::bounded::<SessionId>(1);
        let (proceed_tx, proceed_rx) = crossbeam_channel::bounded::<()>(1);
        *spy.on_render_enter.lock() = Some(Box::new(move |sid_new| {
            let _ = entered_tx.send(sid_new);
            let _ = proceed_rx.recv_timeout(Duration::from_secs(2));
        }));

        let egui_ctx = egui::Context::default();
        let mut worker = AsyncViewportWorker::new();
        let spy_dyn: Arc<dyn DarkroomEngine> = spy.clone();
        worker.submit(ViewportJobRequest {
            device: (*gpu.device).clone(),
            queue: (*gpu.queue).clone(),
            adapter_info: Some(gpu.adapter_info.clone()),
            egui_ctx: egui_ctx.clone(),
            image_id: "photo-1".to_owned(),
            record_path: String::new(),
            fallback_linear_rgb: Arc::clone(&scene_a),
            fallback_w: 160,
            fallback_h: 120,
            edit: FrameEdit::default(),
            selected_mask_idx: None,
            active_lut: None,
            canvas_gamut: ColorSpaceTarget::DisplayP3,
            preview_long_edge: 1280,
            prefer_system_wic_raw: false,
            engine: Arc::clone(&spy_dyn),
            io: Arc::clone(&shell.io),
            grading: Arc::clone(&shell.grading),
            detector: Arc::clone(&shell.detector),
            concrete_io: shell.concrete_io.clone(),
            concrete_grading: shell.concrete_grading.clone(),
            overscan_catalog: shell.overscan_catalog.clone(),
        });

        let sid_photo1 = entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker entered render on photo-1");

        // User switches to `photo-2` while `photo-1` is mid-render inside `need_reopen`:
        worker.submit(ViewportJobRequest {
            device: (*gpu.device).clone(),
            queue: (*gpu.queue).clone(),
            adapter_info: Some(gpu.adapter_info.clone()),
            egui_ctx: egui_ctx.clone(),
            image_id: "photo-2".to_owned(),
            record_path: String::new(),
            fallback_linear_rgb: Arc::clone(&scene_b),
            fallback_w: 160,
            fallback_h: 120,
            edit: FrameEdit::default(),
            selected_mask_idx: None,
            active_lut: None,
            canvas_gamut: ColorSpaceTarget::DisplayP3,
            preview_long_edge: 1280,
            prefer_system_wic_raw: false,
            engine: Arc::clone(&spy_dyn),
            io: Arc::clone(&shell.io),
            grading: Arc::clone(&shell.grading),
            detector: Arc::clone(&shell.detector),
            concrete_io: shell.concrete_io.clone(),
            concrete_grading: shell.concrete_grading.clone(),
            overscan_catalog: shell.overscan_catalog.clone(),
        });

        assert!(
            spy.cancelled_sessions.lock().contains(&sid_photo1),
            "preempting AsyncViewportWorker during need_reopen must cancel the live sid_photo1"
        );
        let _ = proceed_tx.send(());

        let deadline = Instant::now() + Duration::from_secs(10);
        while worker.is_busy() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let done = worker.take_completed().expect("photo-2 completed");
        assert_eq!(done.image_id, "photo-2");
        assert_eq!(
            spy.live_sessions.lock().len(),
            1,
            "only photo-2's active session should remain alive while worker is running"
        );
        drop(worker);
        assert!(
            spy.live_sessions.lock().is_empty(),
            "dropping AsyncViewportWorker must release all sessions cleanly"
        );
    }

    #[test]
    fn cancelled_shoot_or_reprint_recovers_via_pending_invalidation_without_stale_frame() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let scratch = TestGpuData::new();
        let shell = scratch.shell();
        let spy = Arc::new(SpyDarkroomEngine::new(Arc::clone(&shell.engine)));
        let scene = generate_linear_scene_rgb(160, 120, 0);
        let mut cache = ActiveGpuSessionCache::default();

        // 1. Render initial `kodak_portra_400` on Photo A.
        let mut edit = FrameEdit::default();
        edit.film_stock = "kodak_portra_400".to_owned();
        let (portra_gpu, _, _) = cache
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "photo-a",
                "",
                &scene,
                160,
                120,
                &edit,
                None,
                None,
                ColorSpaceTarget::DisplayP3,
                1280,
                false,
                spy.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("initial portra render");
        let portra_px = read_gpu_image_rgba_f32(&gpu, &portra_gpu).expect("portra px");

        // 2. Switch to `cinestill_800t` (`ShootFullRebuild`), but cancel `engine.render` AFTER `set_params_delta`!
        edit.film_stock = "cinestill_800t".to_owned();
        spy.fail_next_render.store(true, Ordering::SeqCst);
        let cancelled = cache.evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            Some(gpu.adapter_info.clone()),
            "photo-a",
            "",
            &scene,
            160,
            120,
            &edit,
            None,
            None,
            ColorSpaceTarget::DisplayP3,
            1280,
            false,
            spy.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        );
        assert!(matches!(cancelled, Err(SpkError::Cancelled)));
        assert_eq!(
            cache.pending_invalidation,
            Some(InvalidationKind::ShootFullRebuild),
            "cancelled render after set_params_delta must retain ShootFullRebuild in pending_invalidation"
        );

        // 3. Re-enter Photo A with the EXACT SAME `cinestill_800t` edit (`delta.is_empty()`!):
        //    must NOT serve stale Portra 400 — must execute the pending `ShootFullRebuild`!
        let (cinestill_gpu, _, _) = cache
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "photo-a",
                "",
                &scene,
                160,
                120,
                &edit,
                None,
                None,
                ColorSpaceTarget::DisplayP3,
                1280,
                false,
                spy.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("recovered cinestill render");
        assert_eq!(cache.pending_invalidation, None);
        let cinestill_px = read_gpu_image_rgba_f32(&gpu, &cinestill_gpu).expect("cinestill px");
        let max_diff_vs_portra = portra_px
            .iter()
            .zip(cinestill_px.iter())
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_vs_portra > 1e-2,
            "recovered render must reflect Cinestill 800T rather than stale Portra 400 (max_diff={max_diff_vs_portra})"
        );

        // Cross-check against a clean uncancelled `ActiveGpuSessionCache` rendering `cinestill_800t`!
        let mut ref_cache = ActiveGpuSessionCache::default();
        let (ref_gpu, _, _) = ref_cache
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "photo-a-ref",
                "",
                &scene,
                160,
                120,
                &edit,
                None,
                None,
                ColorSpaceTarget::DisplayP3,
                1280,
                false,
                shell.engine.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("reference cinestill");
        let ref_px = read_gpu_image_rgba_f32(&gpu, &ref_gpu).expect("ref px");
        ref_cache.release(shell.engine.as_ref());
        let max_diff_vs_ref = ref_px
            .iter()
            .zip(cinestill_px.iter())
            .map(|(a, b)| {
                (a[0] - b[0])
                    .abs()
                    .max((a[1] - b[1]).abs())
                    .max((a[2] - b[2]).abs())
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_diff_vs_ref <= 1e-4,
            "recovered Cinestill 800T frame must match clean reference render (max_diff={max_diff_vs_ref})"
        );

        // 4. Also verify cancelled `reprint` (`LiveMutableReprint`) recovers cleanly on retry!
        edit.enlarger.print_exposure = 1.4;
        spy.fail_next_reprint.store(true, Ordering::SeqCst);
        let rep_cancel = cache.evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            Some(gpu.adapter_info.clone()),
            "photo-a",
            "",
            &scene,
            160,
            120,
            &edit,
            None,
            None,
            ColorSpaceTarget::DisplayP3,
            1280,
            false,
            spy.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        );
        assert!(matches!(rep_cancel, Err(SpkError::Cancelled)));
        assert_eq!(
            cache.pending_invalidation,
            Some(InvalidationKind::LiveMutableReprint)
        );

        let (reprinted_gpu, _, _) = cache
            .evaluate_viewport_on_gpu(
                &gpu.device,
                &gpu.queue,
                Some(gpu.adapter_info.clone()),
                "photo-a",
                "",
                &scene,
                160,
                120,
                &edit,
                None,
                None,
                ColorSpaceTarget::DisplayP3,
                1280,
                false,
                spy.as_ref(),
                shell.io.as_ref(),
                shell.grading.as_ref(),
                shell.detector.as_ref(),
                shell.concrete_io.as_deref(),
                shell.concrete_grading.as_deref(),
                Some(&shell.overscan_catalog),
            )
            .expect("recovered reprint");
        assert_eq!(cache.pending_invalidation, None);
        let reprinted_px = read_gpu_image_rgba_f32(&gpu, &reprinted_gpu).expect("reprinted px");
        assert!(
            (cinestill_px[cinestill_px.len() / 2][0] - reprinted_px[reprinted_px.len() / 2][0])
                .abs()
                > 1e-2,
            "recovered reprint must update output brightness rather than serving stale texture"
        );

        cache.release(spy.as_ref());
        assert!(spy.live_sessions.lock().is_empty());
    }
}
