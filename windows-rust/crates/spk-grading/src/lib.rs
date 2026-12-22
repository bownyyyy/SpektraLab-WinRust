//! `spk-grading` (Worker 3) — Pre-film log-space Chebyshev SOR Poisson repair (`ConvexQuad`
//! guarded), real-time Layer 2 WGSL grading (`>= 60 FPS` QHD), local `MaskBaker` / `MaskLive`
//! & zero-DLL pure-Rust [`SpkMaskDetector`], grain-aware `HdrRenditionEngine`, `.spkfull`
//! (`SPKFULL1`) `256x256` mip0/mip1 tile streamer, `histogram_256_sdr_hdr` scopes,
//! `LightTableRenderer` (`3x` optical refraction + radial CA loupe), and 2-worker coalescing
//! `RenderQueue` + `CostModel` + Win32/DXGI `MemoryBudget`.

pub mod detector;
pub mod hdr;
pub mod layer2;
pub mod masks;
pub mod repair;
pub mod scheduler;
pub mod scopes_lt;
pub mod spkfull;
pub mod watermark;

use std::sync::Arc;
use wgpu::CommandEncoder;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{
    ConvexQuad, CubeLutData, Layer2Params, RepairItem, WatermarkPlacement,
};
use spk_contracts::traits::{
    BakedMaskGpu, FoundMaskBitmap, GradingPipeline, HdrDisplayConfig, MaskDetector,
    MaskDetectorError, SceneMaskPlane, SourceRendition, ViewportOutputGpu,
};
use spk_contracts::SpkError;

pub use detector::SpkMaskDetector;
pub use hdr::{
    build_grain_gaussian_half_kernel, estimate_grain_sigma_px, hdr_headroom_weight,
    HdrRenditionEngine,
};
pub use layer2::{
    build_layer2_lut_uniforms, build_layer2_uniforms, eval_layer2_full_pixel_cpu,
    eval_layer2_local_uniforms_cpu, eval_layer2_lut_cpu, eval_layer2_pixel_cpu,
    eval_layer2_with_uniforms_cpu, solve_neutral_wb_offset, CachedMaskPlaneGpu, Layer2Kernel,
    LutDispatchCounts, MaskPlaneRegistry,
};
pub use masks::{
    bake_mask_layer_u16_cpu, brush_dab_alpha0, canonical_plane_size, generate_stroke_dabs_metric,
    metric_axes, rubylith_display_p3_rgba, sample_mask_u16_bilinear, BakedPlane,
    BooleanFoldFamily, FoundMaskSet, MaskBaker, MaskLive, MaskOverlayMode,
};
pub use repair::{
    chebyshev_sor_omega, inv3x3_f64, read_gpu_image_rgba_f32, scene_cct_duv,
    scene_cone_log_wb_gains, scene_cone_to_rgb_f32, scene_layer_log_gain_f32, scene_planck_normal,
    scene_planck_uv, scene_rgb_to_cone_f32, scene_white_gain_f64, scene_working_white,
    upload_rgba16f_gpu_image, RepairDetect, RepairPass, SceneLayerHost, SCENE_CAT16_F64,
    SCENE_DUV_PER_UNIT, SCENE_MIRED_PER_UNIT, SCENE_RGB_TO_CONE_F64,
};
pub use scheduler::{
    BandGeometry, BudgetTuning, CancelToken, CostModel, JobKind, JobOutcome, JobRecord,
    JobSnapshot, JobState, MemoryBudget, MemoryProbe, MemoryReading, RenderMode, RenderQueue,
};
pub use scopes_lt::{
    light_table_size_mm, LightTableFilmDraw, LightTableLoupeConfig, LightTableRenderer,
    ScopeHistogramResult,
};
pub use spkfull::{
    spkfull_file_name, SpkFullHeader, SpkFullRegion, SpkFullTileCache, SPKFULL_DATA_START,
    SPKFULL_MAGIC, SPKFULL_SUFFIX, SPKFULL_TILE, SPKFULL_VERSION,
};
pub use watermark::{
    resolve_anchor_origin, unboost_hdr_gain_codes, WatermarkBitmap, WatermarkCompositeOutput,
    WatermarkRenderer,
};

// ============================================================================
// Slice 0 Bootstrap Stubs (Preserved Intact)
// ============================================================================

#[derive(Debug, Default)]
pub struct StubGradingPipeline;

impl StubGradingPipeline {
    pub fn new() -> Self {
        Self
    }
}

impl GradingPipeline for StubGradingPipeline {
    fn render_pre_film_passes(
        &self,
        _gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        _repairs: &[RepairItem],
        _crop_quad: Option<ConvexQuad>,
        _base_marks: &[WatermarkPlacement],
    ) -> Result<GpuImageHandle, SpkError> {
        Ok(raw_linear.clone())
    }

    fn render_layer2_viewport(
        &self,
        _gpu: &GpuContext,
        _enc: &mut CommandEncoder,
        display_p3_input: &GpuImageHandle,
        _edit: &Layer2Params,
        _local_masks: &[BakedMaskGpu],
        _active_lut: Option<&CubeLutData>,
        _hdr: Option<&HdrDisplayConfig>,
    ) -> Result<ViewportOutputGpu, SpkError> {
        Ok(ViewportOutputGpu {
            image: display_p3_input.clone(),
            histogram_rgb_luma_256x4: vec![0u32; 256 * 4],
        })
    }
}

#[derive(Debug, Default)]
pub struct StubMaskDetector;

impl MaskDetector for StubMaskDetector {
    fn find_subject(&self, source: &SourceRendition) -> Result<FoundMaskBitmap, MaskDetectorError> {
        if source.width == 0 || source.height == 0 {
            return Err(MaskDetectorError::Unavailable);
        }
        Ok(FoundMaskBitmap {
            width: source.width,
            height: source.height,
            alpha_u8: vec![255u8; (source.width * source.height) as usize],
            detector_revision: "stub-v0".to_owned(),
            instance_index: None,
        })
    }

    fn find_all_people(
        &self,
        source: &SourceRendition,
    ) -> Result<FoundMaskBitmap, MaskDetectorError> {
        self.find_subject(source)
    }

    fn find_person_instances(
        &self,
        source: &SourceRendition,
    ) -> Result<Vec<FoundMaskBitmap>, MaskDetectorError> {
        Ok(vec![self.find_subject(source)?])
    }
}

// ============================================================================
// Production `SpkGradingPipeline`
// ============================================================================

/// Full production [`GradingPipeline`] uniting pre-film Chebyshev SOR `RepairPass`,
/// `WatermarkBase`, `SceneLayerHost`, real-time `Layer2Kernel` (+ 8 `uint16` local masks + 3D LUT),
/// post-grade `WatermarkComposite` `(1 - alpha)` hold plane, grain-aware `HdrRenditionEngine`,
/// `MaskBaker` / `MaskLive`, and `LightTableRenderer` / `histogram_256_sdr_hdr`.
#[derive(Debug)]
pub struct SpkGradingPipeline {
    pub mask_registry: Arc<MaskPlaneRegistry>,
    pub layer2: Layer2Kernel,
    pub mask_baker: MaskBaker,
    pub mask_live: MaskLive,
    pub repair: RepairPass,
    pub scene_host: SceneLayerHost,
    pub watermarks: WatermarkRenderer,
    pub hdr: HdrRenditionEngine,
    pub scopes_lt: LightTableRenderer,
}

impl Default for SpkGradingPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl SpkGradingPipeline {
    pub fn new() -> Self {
        let mask_registry = Arc::new(MaskPlaneRegistry::default());
        Self {
            layer2: Layer2Kernel::new(mask_registry.clone()),
            mask_baker: MaskBaker::new(mask_registry.clone()),
            mask_live: MaskLive::new(),
            repair: RepairPass::new(),
            scene_host: SceneLayerHost::new(),
            watermarks: WatermarkRenderer::new(),
            hdr: HdrRenditionEngine::new(),
            scopes_lt: LightTableRenderer::new(),
            mask_registry,
        }
    }

    /// Releases pooled GPU textures, LUT buffers, and cached mask planes on memory reclaim.
    pub fn trim_caches(&self) {
        self.layer2.trim_caches();
        self.mask_baker.clear_caches();
    }

    /// Pre-film pass with explicit `film_exposure_ev`, `digital_intermediate` flag, and optional
    /// host-side `SceneMaskPlane`s (used when *Apply Film Emulation* is off).
    pub fn render_pre_film_extended(
        &self,
        gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        repairs: &[RepairItem],
        crop_quad: Option<ConvexQuad>,
        base_marks: &[WatermarkPlacement],
        film_exposure_ev: f32,
        digital_intermediate: bool,
        host_scene_layers: &[SceneMaskPlane],
    ) -> Result<GpuImageHandle, SpkError> {
        let healed = self.repair.apply(gpu, raw_linear, repairs, crop_quad)?;
        let marked = self.watermarks.render_base_marks(
            gpu,
            &healed,
            base_marks,
            film_exposure_ev,
            digital_intermediate,
        )?;
        self.scene_host.apply(gpu, &marked, host_scene_layers)
    }

    /// Full viewport pass including post-grade `WatermarkStage::Full` marks and their `(1 - alpha)`
    /// hold plane into `HdrRenditionEngine`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_layer2_viewport_with_watermarks(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        display_p3_input: &GpuImageHandle,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        full_watermarks: &[WatermarkPlacement],
        hdr: Option<&HdrDisplayConfig>,
    ) -> Result<ViewportOutputGpu, SpkError> {
        let hdr_active = hdr.is_some_and(|h| h.display_headroom_stops > 0.0);
        let graded = self.layer2.encode_layer2_pass(
            gpu,
            enc,
            display_p3_input,
            edit,
            local_masks,
            active_lut,
            hdr_active,
            !hdr_active && full_watermarks.is_empty(),
        )?;

        if !hdr_active && full_watermarks.is_empty() {
            let hist = self.layer2.flush_and_read_sdr_histogram(gpu, enc)?;
            return Ok(ViewportOutputGpu {
                image: graded,
                histogram_rgb_luma_256x4: hist,
            });
        }

        // Flush Layer 2 pass if Full watermarks need GPU readback/upload before HDR
        let wm_out = if !full_watermarks.is_empty() {
            let finished = std::mem::replace(
                enc,
                gpu.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("spk-post-wm-enc"),
                    }),
            )
            .finish();
            gpu.queue.submit(Some(finished));
            Some(
                self.watermarks
                    .composite_full_marks(gpu, &graded, full_watermarks)?,
            )
        } else {
            None
        };

        let sdr_img = wm_out
            .as_ref()
            .map(|w| &w.image)
            .unwrap_or(&graded);
        let hold_plane = wm_out
            .as_ref()
            .filter(|w| w.has_marks)
            .map(|w| w.hold_one_minus_alpha.as_slice());

        let final_img = if let Some(hdr_cfg) = hdr.filter(|h| h.display_headroom_stops > 0.0) {
            self.hdr
                .apply_viewport_hdr(gpu, enc, sdr_img, hdr_cfg, hold_plane)?
        } else {
            sdr_img.clone()
        };

        let finished = std::mem::replace(
            enc,
            gpu.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk-post-hdr-enc"),
                }),
        )
        .finish();
        gpu.queue.submit(Some(finished));

        let stride = if final_img.width.max(final_img.height) >= 1280 {
            2
        } else {
            1
        };
        let max_stops = hdr.map(|h| h.peak_stops.max(1.0)).unwrap_or(4.0);
        let scope = self.scopes_lt.compute_histogram_256_sdr_hdr(
            gpu,
            &final_img,
            hdr_active,
            max_stops,
            stride,
        )?;

        Ok(ViewportOutputGpu {
            image: final_img,
            histogram_rgb_luma_256x4: scope.sdr_rgb_luma_256x4,
        })
    }
}

impl GradingPipeline for SpkGradingPipeline {
    fn render_pre_film_passes(
        &self,
        gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        repairs: &[RepairItem],
        crop_quad: Option<ConvexQuad>,
        base_marks: &[WatermarkPlacement],
    ) -> Result<GpuImageHandle, SpkError> {
        self.render_pre_film_extended(
            gpu,
            raw_linear,
            repairs,
            crop_quad,
            base_marks,
            0.0,
            false,
            &[],
        )
    }

    fn render_layer2_viewport(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        display_p3_input: &GpuImageHandle,
        edit: &Layer2Params,
        local_masks: &[BakedMaskGpu],
        active_lut: Option<&CubeLutData>,
        hdr: Option<&HdrDisplayConfig>,
    ) -> Result<ViewportOutputGpu, SpkError> {
        self.render_layer2_viewport_with_watermarks(
            gpu,
            enc,
            display_p3_input,
            edit,
            local_masks,
            active_lut,
            &[],
            hdr,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};
    use tempfile::tempdir;
    use uuid::Uuid;

    use spk_contracts::model::{
        BrushStroke, ChannelMixer, ColourWheelValue, ColourWheels, Curve5x256, CurvePoint,
        HslBand, LightTableItem, LightTableSize, LightTableState, LinearGradientMask, Lut3dRef,
        LutEncoding, MaskCombineOp, MaskGeometry, MaskLayer, MaskMadeOn, MaskPart, MaskStage,
        ParametricCurve, RadialGradientMask, RepairKind, WatermarkAnchor, WatermarkFill,
        WatermarkStage,
    };
    use spk_contracts::traits::HdrSessionCurve;

    use super::*;

    fn test_gpu() -> GpuContext {
        GpuContext::new_headless().expect("DX12/wgpu headless GpuContext")
    }

    #[test]
    fn stub_mask_detector_zero_dll_smoke() {
        let det = StubMaskDetector;
        let src = SourceRendition {
            frame_id: Uuid::new_v4(),
            width: 8,
            height: 8,
            srgb8_rgba: vec![128; 8 * 8 * 4],
            geometry_word: "r0q0f00".to_owned(),
        };
        let mask = det.find_subject(&src).expect("find_subject");
        assert_eq!(mask.alpha_u8.len(), 64);
    }

    #[test]
    fn layer2_all_stages_gpu_vs_cpu_exact_and_lut_out_of_domain_residual() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();

        let w = 16u32;
        let h = 16u32;
        let mut src_px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                src_px.push([
                    (x as f32 + 0.5) / (w as f32),
                    (y as f32 + 0.5) / (h as f32),
                    0.35 + 0.4 * ((x ^ y) as f32 / 16.0),
                    1.0,
                ]);
            }
        }
        let src_handle = upload_rgba16f_gpu_image(&gpu, w, h, &src_px, "test-l2-src");

        // Exercise ALL 9 stages simultaneously: WB -> Exp/Con/Bri -> Shad/High -> BP/WP ->
        // Sat -> Vib -> Opponent HSL -> Mixer -> 4-Way Wheels -> 5x256 Parametric+Point Curves -> Vignette
        let mut hsl = [HslBand::default(); 8];
        hsl[0] = HslBand {
            hue: 18.0,
            saturation: 25.0,
            luminance: 15.0,
        };
        hsl[4] = HslBand {
            hue: -22.0,
            saturation: -20.0,
            luminance: -10.0,
        };
        let mut curve = Curve5x256::default();
        curve.parametric[0] = ParametricCurve {
            highlights: 18.0,
            lights: 10.0,
            darks: -12.0,
            shadows: -8.0,
            splits: [25.0, 50.0, 75.0],
        };
        curve.point[0].points = vec![
            CurvePoint { x: 0.0, y: 0.02 },
            CurvePoint { x: 0.5, y: 0.54 },
            CurvePoint { x: 1.0, y: 0.98 },
        ];

        let edit = Layer2Params {
            enabled: true,
            temperature: 24.0,
            tint: -15.0,
            exposure: 0.45,
            contrast: 16.0,
            brightness: 12.0,
            highlights: -25.0,
            shadows: 30.0,
            whites: 10.0,
            blacks: -8.0,
            saturation: 15.0,
            vibrance: 22.0,
            hsl,
            channel_mixer: ChannelMixer {
                r_from_r: 96.0,
                r_from_g: 4.0,
                r_from_b: 0.0,
                g_from_r: 2.0,
                g_from_g: 98.0,
                g_from_b: 0.0,
                b_from_r: 0.0,
                b_from_g: 5.0,
                b_from_b: 95.0,
            },
            wheels: ColourWheels {
                master: ColourWheelValue {
                    hue_deg: 35.0,
                    saturation: 12.0,
                    luma: 5.0,
                },
                shadows: ColourWheelValue {
                    hue_deg: 220.0,
                    saturation: 18.0,
                    luma: -4.0,
                },
                midtones: ColourWheelValue {
                    hue_deg: 45.0,
                    saturation: 10.0,
                    luma: 3.0,
                },
                highlights: ColourWheelValue {
                    hue_deg: 55.0,
                    saturation: 14.0,
                    luma: 6.0,
                },
            },
            curve,
            vignette_amount: -28.0,
            vignette_midpoint: 45.0,
            lut: None,
        };

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let vp = pipe
            .render_layer2_viewport(&gpu, &mut enc, &src_handle, &edit, &[], None, None)
            .expect("render_layer2_viewport");
        let gpu_out = read_gpu_image_rgba_f32(&gpu, &vp.image).expect("readback");

        for y in 0..h as usize {
            for x in 0..w as usize {
                let idx = y * (w as usize) + x;
                let uv = [
                    (x as f32 + 0.5) / (w as f32),
                    (y as f32 + 0.5) / (h as f32),
                ];
                // Feed f16-quantized input so we measure exact shader vs CPU formula agreement
                let c_in = [
                    half::f16::from_f32(src_px[idx][0]).to_f32(),
                    half::f16::from_f32(src_px[idx][1]).to_f32(),
                    half::f16::from_f32(src_px[idx][2]).to_f32(),
                ];
                let cpu_rgb = eval_layer2_pixel_cpu(c_in, uv, &edit);
                for ch in 0..3 {
                    let diff = (gpu_out[idx][ch] - cpu_rgb[ch]).abs();
                    assert!(
                        diff < 2.5e-3,
                        "pixel ({x},{y}) ch {ch} mismatch: gpu={} cpu={} diff={diff}",
                        gpu_out[idx][ch],
                        cpu_rgb[ch]
                    );
                }
            }
        }
        assert_eq!(vp.histogram_rgb_luma_256x4.len(), 1024);
        let r_sum: u32 = vp.histogram_rgb_luma_256x4[..256].iter().sum();
        assert_eq!(r_sum, w * h);

        // Verify 3D LUT out-of-domain residual `o = lookup(k) + (e - k)` + fused 16-bit export
        let mut lut_vals = Vec::with_capacity(2 * 2 * 2 * 3);
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    // Identity LUT over [0, 1] scaled by 0.9
                    lut_vals.push(r as f32 * 0.9);
                    lut_vals.push(g as f32 * 0.9);
                    lut_vals.push(b as f32 * 0.9);
                }
            }
        }
        let cube = CubeLutData::new(2, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], LutEncoding::DisplayP3, lut_vals)
            .expect("valid 2x2x2 CubeLutData");
        let superwhite_cpu = eval_layer2_lut_cpu([1.5, 0.5, -0.2], &cube, 1.0);
        // At r = 1.5 > domain_max 1.0, lookup(1.0) = 0.9 and residual (1.5 - 1.0) = +0.5 -> 1.4!
        assert!((superwhite_cpu[0] - 1.4).abs() < 1e-4);
        assert!((superwhite_cpu[2] - (-0.2)).abs() < 1e-4);

        let mut edit_with_lut = Layer2Params::default();
        edit_with_lut.lut = Some(Lut3dRef {
            id: cube.id.clone(),
            name: "Test2x2x2".into(),
            enabled: true,
            intensity: 100.0,
        });
        let exp16 = pipe
            .layer2
            .render_export_16(
                &gpu,
                &src_handle,
                None,
                None,
                true,
                &edit_with_lut,
                &[],
                Some(&cube),
                false,
            )
            .expect("render_export_16");
        assert_eq!(exp16.len(), (w * h * 4) as usize);
    }

    #[test]
    fn qhd_dx12_layer2_scrub_and_histogram_under_2ms() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let w = 2560u32;
        let h = 1440u32;

        // Upload realistic photographic Display P3 colour gradient QHD frame (avoids single-bin atomic degeneracy)
        let bpr = (w * 8).div_ceil(256) * 256;
        let mut qhd_bytes = vec![0u8; (bpr * h) as usize];
        for y in 0..h as usize {
            let row_u16: &mut [u16] =
                bytemuck::cast_slice_mut(&mut qhd_bytes[y * bpr as usize..y * bpr as usize + (w as usize * 8)]);
            let fy = half::f16::from_f32((y as f32) / (h as f32)).to_bits();
            for x in 0..w as usize {
                let fx = half::f16::from_f32((x as f32) / (w as f32)).to_bits();
                let fb = half::f16::from_f32(((x ^ y) & 255) as f32 / 255.0).to_bits();
                row_u16[x * 4] = fx;
                row_u16[x * 4 + 1] = fy;
                row_u16[x * 4 + 2] = fb;
                row_u16[x * 4 + 3] = half::f16::ONE.to_bits();
            }
        }
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("qhd-bench-src"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &qhd_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bpr),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let src = GpuImageHandle::from_texture(
            tex,
            w,
            h,
            wgpu::TextureFormat::Rgba16Float,
            "qhd-src",
        );

        let mut edit = Layer2Params::default();
        edit.exposure = 0.35;
        edit.contrast = 15.0;
        edit.shadows = 20.0;
        edit.highlights = -18.0;
        edit.saturation = 12.0;
        edit.vibrance = 18.0;
        edit.vignette_amount = -20.0;

        // Warmup pipeline compilation & pooled QHD output textures
        for _ in 0..3 {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let _ = pipe
                .render_layer2_viewport(&gpu, &mut enc, &src, &edit, &[], None, None)
                .expect("warmup");
        }

        // 1. Measure pure DX12 GPU execution time for 20 QHD Layer2 + atomic 256x4 histogram passes
        //    + readback (amortizing debug-mode ID3D12Debug per-submit CPU validation overhead)
        let iters = 20u32;
        let t_gpu0 = Instant::now();
        let mut batch_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for i in 0..iters {
            edit.exposure = -0.5 + (i as f32) * 0.05;
            let _out = pipe
                .layer2
                .encode_layer2_pass(&gpu, &mut batch_enc, &src, &edit, &[], None, false, true)
                .expect("encode_layer2_pass");
        }
        let hist = pipe
            .layer2
            .flush_and_read_sdr_histogram(&gpu, &mut batch_enc)
            .expect("flush_and_read_sdr_histogram");
        let gpu_ms = t_gpu0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        assert_eq!(hist.len(), 1024);
        let r_samples: u32 = hist[..256].iter().sum();
        assert_eq!(r_samples, (w / 4) * (h / 4));

        // 2. Also measure synchronous per-frame roundtrip (`submit + map_async + poll` each frame)
        let t_sync0 = Instant::now();
        for i in 0..iters {
            edit.exposure = -0.5 + (i as f32) * 0.05;
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let out = pipe
                .render_layer2_viewport(&gpu, &mut enc, &src, &edit, &[], None, None)
                .expect("bench iter");
            assert_eq!(out.histogram_rgb_luma_256x4.len(), 1024);
        }
        let sync_ms = t_sync0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!(
            "[spk-grading benchmark] Adapter='{}' ({:?}): QHD 2560x1440 Layer2 + 256x4 atomic histogram GPU={:.3} ms/frame ({:.1} FPS), sync-with-fence={:.3} ms/frame ({:.1} FPS)",
            gpu.adapter_info.name,
            gpu.adapter_info.backend,
            gpu_ms,
            1000.0 / gpu_ms,
            sync_ms,
            1000.0 / sync_ms
        );
        if gpu.adapter_info.device_type == wgpu::DeviceType::DiscreteGpu {
            assert!(
                gpu_ms < 2.0,
                "Discrete GPU QHD Layer2 + histogram pass took {gpu_ms:.3} ms (expected < 2.0 ms)"
            );
            if !cfg!(debug_assertions) {
                assert!(
                    sync_ms < 2.0,
                    "Release synchronous QHD Layer2 + fence readback took {sync_ms:.3} ms (expected < 2.0 ms)"
                );
            }
        }
    }

    #[test]
    fn mask_baker_boolean_fold_feather_overlay_live_and_local_layer2() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();

        let layer = MaskLayer {
            id: Uuid::new_v4(),
            name: "Sky + Brush Subtract".into(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.02,
            made_on: MaskMadeOn::default(),
            parts: vec![
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Linear(LinearGradientMask {
                        start: [0.5, 0.0],
                        end: [0.5, 0.8],
                    }),
                },
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Intersect,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.5, 0.25],
                        radius_x: 0.45,
                        radius_y: 0.35,
                        angle_deg: 15.0,
                        feather: 0.3,
                        invert: false,
                    }),
                },
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Subtract,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Brush(vec![BrushStroke {
                        radius: 0.08,
                        feather: 0.25,
                        flow: 1.0,
                        erase: false,
                        points: vec![[0.5, 0.20], [0.5, 0.30]],
                    }]),
                },
            ],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: {
                let mut d = Layer2Params::default();
                d.exposure = 1.0;
                d
            },
        };

        let baked = pipe
            .mask_baker
            .bake_layer(&gpu, &layer, 128, 96, &FoundMaskSet::default(), BooleanFoldFamily::Products)
            .expect("bake_layer");
        assert_eq!(baked.width, 128);
        assert_eq!(baked.height, 96);
        // Top-left inside radial + linear (away from subtracted center brush) > bottom edge
        let top_shoulder = baked.mask_u16[20 * 128 + 38];
        let subtracted_center = baked.mask_u16[24 * 128 + 64];
        let bottom = baked.mask_u16[90 * 128 + 64];
        assert!(top_shoulder > subtracted_center, "{top_shoulder} <= {subtracted_center}");
        assert!(top_shoulder > bottom, "{top_shoulder} <= {bottom}");

        // Rubylith (`M`) and Mask-Alone (`Alt+M`) overlays + Layer2Local evaluation
        let base_px = vec![[0.4f32, 0.4, 0.4, 1.0]; 128 * 96];
        let base_img = upload_rgba16f_gpu_image(&gpu, 128, 96, &base_px, "ov-base");
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let rubylith = pipe
            .mask_baker
            .render_overlay(&gpu, &mut enc, &base_img, &baked, MaskOverlayMode::Rubylith, None)
            .expect("rubylith");
        let alone = pipe
            .mask_baker
            .render_overlay(&gpu, &mut enc, &base_img, &baked, MaskOverlayMode::MaskAlone, None)
            .expect("alone");
        gpu.queue.submit(std::iter::once(enc.finish()));
        let ruby_px = read_gpu_image_rgba_f32(&gpu, &rubylith).expect("read rubylith");
        let alone_px = read_gpu_image_rgba_f32(&gpu, &alone).expect("read alone");
        assert!(ruby_px[20 * 128 + 38][0] > ruby_px[20 * 128 + 38][1]);
        assert!((alone_px[90 * 128 + 64][0] - alone_px[90 * 128 + 64][2]).abs() < 1e-4);

        // Live brush stroke (`MaskLive`)
        pipe.mask_live
            .begin_stroke(&gpu, 128, 96, 128, 96, 0.1, 0.3, 0.9, MaskCombineOp::Add, false);
        let mut live_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let live_img = pipe
            .mask_live
            .append_points_and_compose(
                &gpu,
                &mut live_enc,
                &base_img,
                Some(&baked),
                &[[0.2, 0.8], [0.8, 0.8]],
                MaskOverlayMode::Rubylith,
                1.5,
                None,
            )
            .expect("live compose");
        gpu.queue.submit(std::iter::once(live_enc.finish()));
        let live_px = read_gpu_image_rgba_f32(&gpu, &live_img).expect("read live");
        assert!(live_px[76 * 128 + 64][0] > 0.45);
        pipe.mask_live.end_stroke();

        // Layer2Local with baked mask boosts exposure where mask > 0
        let local_gpu = baked.to_layer2_gpu(&layer);
        let mut l2_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let graded = pipe
            .render_layer2_viewport(
                &gpu,
                &mut l2_enc,
                &base_img,
                &Layer2Params::default(),
                &[local_gpu],
                None,
                None,
            )
            .expect("local l2");
        let graded_px = read_gpu_image_rgba_f32(&gpu, &graded.image).expect("read local l2");
        assert!(graded_px[20 * 128 + 38][0] > graded_px[90 * 128 + 64][0] + 0.08);
    }

    #[test]
    fn pure_rust_mask_detector_subject_and_person_instances() {
        let det = SpkMaskDetector::new();
        let w = 128u32;
        let h = 128u32;
        // Cool sky-blue background with two distinct warm skin+navy-coat person silhouettes
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) as usize) * 4;
                rgba[off] = 42;
                rgba[off + 1] = 88;
                rgba[off + 2] = 155;
                rgba[off + 3] = 255;

                // Person 1 around x=36, Person 2 around x=92
                for &cx in &[36i32, 92i32] {
                    let dx = x as i32 - cx;
                    let dy_head = y as i32 - 38;
                    if dx * dx + dy_head * dy_head <= 10 * 10 {
                        // Warm human skin tone
                        rgba[off] = 218;
                        rgba[off + 1] = 162;
                        rgba[off + 2] = 132;
                    } else if dx.abs() <= 14 && (49..=104).contains(&(y as i32)) {
                        // Dark crimson/charcoal coat contrasting strongly with blue sky
                        rgba[off] = 150;
                        rgba[off + 1] = 35;
                        rgba[off + 2] = 40;
                    }
                }
            }
        }
        let src = SourceRendition {
            frame_id: Uuid::new_v4(),
            width: w,
            height: h,
            srgb8_rgba: rgba,
            geometry_word: "r0q0f00".into(),
        };

        let subj = det.find_subject(&src).expect("find_subject");
        assert_eq!(subj.alpha_u8.len(), (w * h) as usize);
        // Subject hits foreground figures and excludes sky corners
        assert!(subj.alpha_u8[(60 * w + 36) as usize] > 180);
        assert!(subj.alpha_u8[(4 * w + 4) as usize] < 32);

        let instances = det.find_person_instances(&src).expect("find_person_instances");
        assert_eq!(instances.len(), 2, "expected 2 separate person instances");
        assert!(instances[0].alpha_u8[(38 * w + 36) as usize] > 160);
        assert!(instances[0].alpha_u8[(38 * w + 92) as usize] < 40);
        assert!(instances[1].alpha_u8[(38 * w + 92) as usize] > 160);

        let all_people = det.find_all_people(&src).expect("find_all_people");
        assert!(all_people.alpha_u8[(38 * w + 36) as usize] > 160);
        assert!(all_people.alpha_u8[(38 * w + 92) as usize] > 160);

        // Superseded frame drops cleanly
        det.set_active_frame(Some(Uuid::new_v4()));
        assert!(matches!(
            det.find_subject(&src),
            Err(MaskDetectorError::Dropped)
        ));
    }

    #[test]
    fn poisson_sor_repair_heals_dust_and_enforces_zero_convex_quad_cut_edge_bleed() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let w = 96u32;
        let h = 96u32;

        // Crop quad `[0.25 .. 0.75] x [0.25 .. 0.75]`.
        // Inside the crop quad: clean neutral 0.18 linear grey EXCEPT a dark dust spot right next
        // to the left cut edge at (x = 27, y = 48).
        // Outside the crop quad (x < 24): extreme 50.0 neon-magenta contamination!
        // If ANY donor patch, boundary read, or write crosses `ConvexQuad`, magenta will bleed in!
        let quad = ConvexQuad {
            corners: [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        };
        let mut pixels = vec![[0.18f32, 0.18, 0.18, 1.0]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let nx = (x as f32 + 0.5) / (w as f32);
                let ny = (y as f32 + 0.5) / (h as f32);
                let idx = (y * w + x) as usize;
                if !quad.contains(nx, ny) {
                    pixels[idx] = [50.0, 0.0, 50.0, 1.0];
                } else {
                    let dx = x as f32 - 27.0;
                    let dy = y as f32 - 48.0;
                    if dx * dx + dy * dy <= 3.2 * 3.2 {
                        // Black dust speck touching the cut boundary!
                        pixels[idx] = [0.002, 0.002, 0.002, 1.0];
                    }
                }
            }
        }

        // Auto detector finds the dust spot inside `quad` without flagging the outside border
        let detected = RepairDetect::find_dust_and_scratches(w, h, &pixels, 75.0, Some(quad));
        assert!(!detected.is_empty(), "RepairDetect should find the dust spot");

        let raw_gpu = upload_rgba16f_gpu_image(&gpu, w, h, &pixels, "repair-src");
        let repair_item = RepairItem {
            id: Uuid::new_v4(),
            enabled: true,
            sensitivity: 70.0,
            kind: RepairKind::Dust {
                center: [27.5 / 96.0, 48.5 / 96.0],
                radius: 4.5 / 96.0, // Overlaps the cut edge at x = 24!
                source_offset: [0.0, 0.0],
            },
        };

        let healed_gpu = pipe
            .render_pre_film_passes(&gpu, &raw_gpu, &[repair_item], Some(quad), &[])
            .expect("repair pass");
        let out = read_gpu_image_rgba_f32(&gpu, &healed_gpu).expect("read healed");

        // 1. Dust centre at (27, 48) is healed cleanly back to ~0.18 neutral grey (zero magenta bleed!)
        let center_px = out[(48 * w + 27) as usize];
        for ch in 0..3 {
            assert!(
                (center_px[ch] - 0.18).abs() < 0.015,
                "dust centre ch {ch} = {} (expected ~0.18, zero bleed from 50.0 outside quad!)",
                center_px[ch]
            );
        }
        // 2. Pixels outside `quad` (even 1 px outside at x = 23, y = 48 inside the circle's radius!)
        //    remain 100% untouched at [50.0, 0.0, 50.0]!
        let outside_px = out[(48 * w + 23) as usize];
        assert!((outside_px[0] - 50.0).abs() < 0.05);
        assert!(outside_px[1].abs() < 1e-3);
    }

    #[test]
    fn scene_layer_host_watermarks_and_hdr_rendition_hold_plane() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let w = 64u32;
        let h = 64u32;

        // 1. SceneLayerHost +1 EV lift on linear ProPhoto
        let pro_in = upload_rgba16f_gpu_image(
            &gpu,
            w,
            h,
            &vec![[0.18f32, 0.18, 0.18, 1.0]; (w * h) as usize],
            "scene-in",
        );
        let scene_plane = SceneMaskPlane {
            width: w,
            height: h,
            mask_u16: vec![65535u16; (w * h) as usize],
            exposure_ev: 1.0,
            temperature: 25.0,
            tint: -10.0,
            opacity: 1.0,
        };
        let scene_out = pipe
            .scene_host
            .apply(&gpu, &pro_in, &[scene_plane])
            .expect("scene_host");
        let scene_px = read_gpu_image_rgba_f32(&gpu, &scene_out).expect("read scene");
        assert!(scene_px[0][0] > 0.36, "warm +1 EV should exceed 2x 0.18 on R");

        // 2. Full watermark + HDRRendition `(1 - alpha)` hold plane & gain-map codes
        let mut bright_p3 = vec![[0.95f32, 0.92, 0.88, 1.0]; (w * h) as usize];
        bright_p3[0] = [0.2, 0.2, 0.2, 1.0];
        let sdr_handle = upload_rgba16f_gpu_image(&gpu, w, h, &bright_p3, "hdr-sdr");

        let full_wm = WatermarkPlacement {
            id: Uuid::new_v4(),
            enabled: true,
            stage: WatermarkStage::Full,
            anchor: WatermarkAnchor::Center,
            offset_x: 0.0,
            offset_y: 0.0,
            scale: 0.5,
            opacity: 1.0,
            fill: WatermarkFill::Text {
                content: "SPK".into(),
                font_family: "Inter".into(),
                bold: true,
                colour_rgba: [255, 255, 255, 255],
            },
        };
        let hdr_curve = HdrSessionCurve {
            lo_log2: -4.0,
            hi_log2: 0.0,
            top_log2: 2.0,
            kappa: 0.5,
            rho_max: 2.5,
            tau: 1.0,
            grain_sigma_px: 1.2,
            ks_256: (0..256)
                .map(|i| ((i as f32 / 255.0).powi(2)) * 2.0)
                .collect(),
            slope_256: vec![1.0; 256],
        };
        let hdr_cfg = HdrDisplayConfig {
            curve: hdr_curve.clone(),
            display_headroom_stops: 2.0,
            peak_stops: 2.0,
        };

        let wm_comp = pipe
            .watermarks
            .composite_full_marks(&gpu, &sdr_handle, &[full_wm.clone()])
            .expect("composite_full");
        assert!(wm_comp.has_marks);
        // Find an opaque watermark pixel (`hold == 0.0`) and an unmarked highlight pixel (`hold == 1.0`)
        let marked_idx = wm_comp
            .hold_one_minus_alpha
            .iter()
            .position(|&h_val| h_val < 0.05)
            .expect("opaque watermark pixel");
        let unmarked_idx = wm_comp
            .hold_one_minus_alpha
            .iter()
            .enumerate()
            .position(|(i, &h_val)| i > 0 && h_val > 0.99)
            .expect("unmarked highlight pixel");

        let u16_sdr: Vec<u16> = vec![62000u16; (w * h * 4) as usize];
        let (gain_plane, codes) = pipe
            .hdr
            .compute_gain_plane_and_codes(
                &gpu,
                w,
                h,
                &u16_sdr,
                &hdr_curve,
                Some(&wm_comp.hold_one_minus_alpha),
            )
            .expect("gain_plane_and_codes");
        assert_eq!(codes[marked_idx], 0, "opaque watermark must hold HDR gain code to 0!");
        assert!(codes[unmarked_idx] > 180, "unmarked highlight must receive HDR boost!");

        let pq_u16 = pipe
            .hdr
            .show_pq_from_plane(&gpu, w, h, &u16_sdr, &gain_plane, 1.0)
            .expect("hg_show_pq");
        let pq_direct_u16 = pipe
            .hdr
            .render_pq_u16(
                &gpu,
                w,
                h,
                &u16_sdr,
                &hdr_cfg,
                Some(&wm_comp.hold_one_minus_alpha),
            )
            .expect("hg_apply_pq");
        assert_eq!(pq_u16, pq_direct_u16, "hg_show_pq and hg_apply_pq must match bit-exact!");
        assert!(pq_u16[unmarked_idx * 4] > pq_u16[marked_idx * 4]);

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let vp_hdr = pipe
            .render_layer2_viewport_with_watermarks(
                &gpu,
                &mut enc,
                &sdr_handle,
                &Layer2Params::default(),
                &[],
                None,
                &[full_wm],
                Some(&hdr_cfg),
            )
            .expect("hdr viewport");
        let hdr_px = read_gpu_image_rgba_f32(&gpu, &vp_hdr.image).expect("read hdr vp");
        // Unmarked highlight exceeds 1.0 SDR white (`~3.0+`), while watermark pixel stays <= 1.05 SDR white!
        assert!(hdr_px[unmarked_idx][0] > 2.2, "got {}", hdr_px[unmarked_idx][0]);
        assert!(hdr_px[marked_idx][0] <= 1.15, "got {}", hdr_px[marked_idx][0]);
    }

    #[test]
    fn spkfull_tile_writer_streamer_and_lighttable_loupe_and_render_queue() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let dir = tempdir().expect("tempdir");

        // 1. `.spkfull` (`SPKFULL1`) mip0 & mip1 tile write + random-access stream + zoom viewport
        let cache = SpkFullTileCache::new(dir.path(), 64 * 1024 * 1024);
        let fw = 600u32;
        let fh = 400u32;
        let mut full_u16 = vec![0u16; (fw * fh * 4) as usize];
        for y in 0..fh {
            for x in 0..fw {
                let off = ((y * fw + x) as usize) * 4;
                full_u16[off] = ((x * 65535) / fw) as u16;
                full_u16[off + 1] = ((y * 65535) / fh) as u16;
                full_u16[off + 2] = 32768;
                full_u16[off + 3] = 65535;
            }
        }
        let spk_path = cache.path_for(Uuid::new_v4(), "stamp-v1");
        let written = cache
            .write_spkfull(&spk_path, &full_u16, fw, fw, fh, "stamp-v1", 0, || false)
            .expect("write_spkfull");
        assert!(written > SPKFULL_DATA_START);

        let reg0 = cache
            .stream_region(&spk_path, 0, 250, 120, 40, 30)
            .expect("stream mip0 across 256 tile seam");
        assert_eq!(reg0.rgba_u16[0], ((250 * 65535) / fw) as u16);
        let reg1 = cache
            .stream_region(&spk_path, 1, 10, 10, 50, 50)
            .expect("stream mip1");
        assert_eq!(reg1.width, 50);

        let zoomed = cache
            .render_zoomed_viewport(
                &gpu,
                &pipe.layer2,
                &spk_path,
                [0.25, 0.25, 0.25, 0.25],
                160,
                120,
                None,
                &Layer2Params::default(),
                &[],
                None,
            )
            .expect("FullDetail zoomed viewport");
        assert_eq!((zoomed.width, zoomed.height), (160, 120));

        // 2. Light Table (`lt_pad`, `lt_shadow`, `lt_strip`, `lt_loupe` 3x refraction + radial CA)
        let film_tex = upload_rgba16f_gpu_image(
            &gpu,
            64,
            48,
            &vec![[0.82f32, 0.45, 0.28, 1.0]; 64 * 48],
            "lt-film-1",
        );
        let lt_state = LightTableState {
            surface_size: LightTableSize::A4,
            lamp_on: true,
            items: vec![LightTableItem {
                image_id: "img1".into(),
                x: 0.0,
                y: 0.0,
                rotation_deg: -6.0,
                z_order: 0,
            }],
        };
        let lt_out = pipe
            .scopes_lt
            .render_light_table(
                &gpu,
                &lt_state,
                &[LightTableFilmDraw {
                    texture: film_tex,
                    center_mm: [0.0, 0.0],
                    size_mm: [36.0, 24.0],
                    rotation_deg: -6.0,
                    z_order: 0,
                    opacity: 1.0,
                }],
                320,
                240,
                [0.0, 0.0],
                1.0,
                true,
                Some(LightTableLoupeConfig {
                    center_px: [160.0, 120.0],
                    radius_px: 48.0,
                    rim_px: 8.0,
                    magnification: 3.0,
                    alpha: 1.0,
                }),
            )
            .expect("render_light_table with 3x loupe");
        let lt_px = read_gpu_image_rgba_f32(&gpu, &lt_out).expect("read lt");
        assert!(lt_px[120 * 320 + 160][0] > 0.2, "loupe centre must illuminate film");

        // 3. Win32/DXGI MemoryProbe + RenderQueue coalescing cancellation & CostModel EMA
        let mem = MemoryProbe::read();
        assert!(mem.total_phys_bytes > 0 && mem.vram_budget_bytes > 0);
        let budget = MemoryBudget::compute(&mem, 8256, 5504, &BudgetTuning::default());
        assert!(budget.mode.is_some());

        let rq = RenderQueue::new(1);
        let started = Arc::new(AtomicUsize::new(0));
        // Hold worker 0 briefly with an initial job while 5 rapid Canvas scrubs coalesce on "frame-1"
        let blocker_rx = rq.submit(JobKind::Canvas, "frame-0", 1280, 720, |_mode, _tok| {
            std::thread::sleep(Duration::from_millis(45));
            Ok(0usize)
        });
        let mut scrub_rxs = Vec::new();
        for step in 1..=5usize {
            let st_cnt = started.clone();
            scrub_rxs.push(rq.submit(
                JobKind::Canvas,
                "frame-1",
                2560,
                1440,
                move |_mode, _tok| {
                    st_cnt.fetch_add(1, Ordering::SeqCst);
                    Ok(step)
                },
            ));
        }
        assert_eq!(blocker_rx.recv().unwrap(), JobOutcome::Finished(0));
        let outcomes: Vec<_> = scrub_rxs.into_iter().map(|r| r.recv().unwrap()).collect();
        // Steps 1..=4 coalesced into `Cancelled`; ONLY step 5 ran!
        for o in &outcomes[..4] {
            assert_eq!(*o, JobOutcome::Cancelled);
        }
        assert_eq!(outcomes[4], JobOutcome::Finished(5));
        assert_eq!(started.load(Ordering::SeqCst), 1);
        assert!(!rq.records().is_empty());
    }

    #[test]
    fn layer2_saturation_before_vibrance_order_and_8_local_masks_identity() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();

        // 1. Verify Brightness pure power `pow(c, 1 / (1 + 0.8*b))` & Saturation FIRST -> Vibrance SECOND
        let mut p_bright = Layer2Params::default();
        p_bright.brightness = 50.0; // b = 0.5 -> exponent = 1 / 1.4
        let out_b = eval_layer2_pixel_cpu([0.25, 0.5, 0.75], [0.5, 0.5], &p_bright);
        let exp_r = 0.25f32.powf(1.0 / 1.4);
        assert!((out_b[0] - exp_r).abs() < 1e-5);

        // Non-commutativity check: Saturation (+60) BEFORE Vibrance (+80) increases `psat` prior to Vibrance,
        // yielding a strictly lower Vibrance boost than Vibrance-before-Saturation would!
        let mut sv = Layer2Params::default();
        sv.saturation = 60.0;
        sv.vibrance = 80.0;
        let c_in = [0.62f32, 0.44, 0.38];
        let exact_sv = eval_layer2_pixel_cpu(c_in, [0.5, 0.5], &sv);
        // Compute hypothetical wrong order (Vibrance then Saturation) and prove they differ
        let l0 = 0.2126 * c_in[0] + 0.7152 * c_in[1] + 0.0722 * c_in[2];
        let psat0 = (c_in[0] - c_in[2]) / c_in[0];
        let kv0 = 1.0 + 0.8 * (1.0 - psat0);
        let c_vib_first = [
            l0 + (c_in[0] - l0) * kv0 * 1.6,
            l0 + (c_in[1] - l0) * kv0 * 1.6,
            l0 + (c_in[2] - l0) * kv0 * 1.6,
        ];
        assert!(
            (exact_sv[0] - c_vib_first[0]).abs() > 0.015,
            "Saturation FIRST -> Vibrance SECOND must be distinct from reversed order"
        );

        // 2. Verify 8 simultaneous `uint16` local masks (`MaskLayer::MAX_ACTIVE_PER_STAGE = 8`) + `render_export_8`
        let src = upload_rgba16f_gpu_image(&gpu, 8, 8, &vec![[0.35f32, 0.35, 0.35, 1.0]; 64], "m8-src");
        let mut masks8 = Vec::with_capacity(8);
        for slot in 0..8 {
            let mut layer = MaskLayer {
                id: Uuid::new_v4(),
                name: format!("Slot {slot}"),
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
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.5, 0.5],
                        radius_x: 2.0,
                        radius_y: 2.0,
                        angle_deg: 0.0,
                        feather: 0.0,
                        invert: false,
                    }),
                }],
                scene_exposure_ev: 0.0,
                scene_temperature: 0.0,
                scene_tint: 0.0,
                finished_adjustments: Layer2Params::default(),
            };
            // Each of the 8 full-coverage masks adds +0.125 EV -> total = +1.0 EV!
            layer.finished_adjustments.exposure = 0.125;
            let plane = pipe
                .mask_baker
                .bake_layer(&gpu, &layer, 8, 8, &FoundMaskSet::default(), BooleanFoldFamily::Products)
                .expect("bake slot");
            masks8.push(plane.to_layer2_gpu(&layer));
        }

        let mut global_plus1 = Layer2Params::default();
        global_plus1.exposure = 1.0;

        let exp8_local = pipe
            .layer2
            .render_export_8(&gpu, &src, None, None, true, &Layer2Params::default(), &masks8, None, false)
            .expect("export8 local 8 masks");
        let exp8_global = pipe
            .layer2
            .render_export_8(&gpu, &src, None, None, true, &global_plus1, &[], None, false)
            .expect("export8 global +1 EV");
        assert_eq!(exp8_local, exp8_global, "8 full masks of +0.125 EV each must equal global +1.0 EV!");
    }

    #[test]
    fn watermark_base_prophoto_ev_and_hdr_scopes_and_grain_width() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let w = 48u32;
        let h = 48u32;

        let raw_pro = upload_rgba16f_gpu_image(
            &gpu,
            w,
            h,
            &vec![[0.10f32, 0.10, 0.10, 1.0]; (w * h) as usize],
            "wm-base-in",
        );
        let base_wm = WatermarkPlacement {
            id: Uuid::new_v4(),
            enabled: true,
            stage: WatermarkStage::Base,
            anchor: WatermarkAnchor::Center,
            offset_x: 0.0,
            offset_y: 0.0,
            scale: 0.6,
            opacity: 1.0,
            fill: WatermarkFill::Text {
                content: "LAB".into(),
                font_family: "Inter".into(),
                bold: true,
                colour_rgba: [255, 255, 255, 255],
            },
        };
        let out_print = pipe
            .watermarks
            .render_base_marks(&gpu, &raw_pro, &[base_wm.clone()], 0.0, false)
            .expect("base print +3 EV");
        let out_di = pipe
            .watermarks
            .render_base_marks(&gpu, &raw_pro, &[base_wm], 0.0, true)
            .expect("base DI +4.5 EV");
        let px_print = read_gpu_image_rgba_f32(&gpu, &out_print).unwrap();
        let px_di = read_gpu_image_rgba_f32(&gpu, &out_di).unwrap();
        let max_print = px_print.iter().map(|p| p[1]).fold(0.0f32, f32::max);
        let max_di = px_di.iter().map(|p| p[1]).fold(0.0f32, f32::max);
        assert!(max_di > max_print * 2.5, "DI (+4.5 EV) must be 2^1.5 (~2.83x) brighter than Print (+3.0 EV)");

        // Gain-code unboost helper + grain sigma estimator + HDR headroom histogram
        let mut codes = vec![200u8, 200, 200];
        unboost_hdr_gain_codes(&mut codes, &[1.0, 0.5, 0.0]);
        assert_eq!(codes, vec![200, 100, 0]);

        let grain_u16 = vec![32768u16; 32 * 32 * 4];
        let g_sig = estimate_grain_sigma_px(&grain_u16, 32, 32);
        assert!((1.0..=4.0).contains(&g_sig));

        let hdr_superwhite = upload_rgba16f_gpu_image(
            &gpu,
            32,
            32,
            &vec![[2.5f32, 2.5, 2.5, 1.0]; 32 * 32],
            "hdr-scope-in",
        );
        let scope = pipe
            .scopes_lt
            .compute_histogram_256_sdr_hdr(&gpu, &hdr_superwhite, true, 4.0, 1)
            .expect("hdr scope");
        assert_eq!(scope.hdr_above_white_px, 32 * 32);
        assert_eq!(scope.hdr_headroom_256.iter().sum::<u32>(), 32 * 32);
    }

    #[test]
    fn render_queue_preemption_priority_and_band_geometry() {
        // Tight 1 GiB mock reading forces 60 MP frame into 8-row-aligned `RenderMode::Bands`
        let tight_mem = MemoryReading {
            total_phys_bytes: 4 * 1024 * 1024 * 1024,
            avail_phys_bytes: 900 * 1024 * 1024,
            process_working_set_bytes: 200 * 1024 * 1024,
            vram_budget_bytes: 900 * 1024 * 1024,
            vram_usage_bytes: 200 * 1024 * 1024,
        };
        let b = MemoryBudget::compute(&tight_mem, 9504, 6336, &BudgetTuning::default());
        match b.mode {
            Some(RenderMode::Bands { band_rows, band_count }) => {
                assert_eq!(band_rows % 8, 0);
                assert!(band_count >= 2);
            }
            other => panic!("expected Bands mode under 900 MiB budget, got {other:?}"),
        }

        // Single-worker preemption: running `StockPreview` yields immediately when `Canvas` arrives!
        let rq = RenderQueue::new(1);
        let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
        let stock_rx = rq.submit(JobKind::StockPreview, "card-1", 640, 480, move |_mode, tok| {
            let _ = entered_tx.send(());
            let deadline = Instant::now() + Duration::from_secs(2);
            while Instant::now() < deadline {
                if tok.is_cancelled() {
                    return Ok("yielded");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Ok("completed_without_yield")
        });
        entered_rx.recv().unwrap();
        // `foreground_snapshots` excludes `StockPreview`
        assert!(rq.foreground_snapshots().is_empty());

        let canvas_rx = rq.submit(JobKind::Canvas, "main-canvas", 2560, 1440, |_mode, _tok| {
            Ok(42u32)
        });
        assert_eq!(stock_rx.recv().unwrap(), JobOutcome::Cancelled);
        assert_eq!(canvas_rx.recv().unwrap(), JobOutcome::Finished(42));
    }

    #[test]
    fn source_diff_parity_scene_wire_watermark_0184_and_mask_zero_init() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();

        // 1. Exact `SceneLayerWire` `rgbToCone`, `coneToRGB`, Planckian/Duv `whiteGain`, & `SceneLayerHost` f64 parity
        assert!((SCENE_MIRED_PER_UNIT - 1.06).abs() < 1e-12);
        assert!((SCENE_DUV_PER_UNIT - 0.000_34).abs() < 1e-12);
        assert!((SCENE_RGB_TO_CONE_F64[0][0] - 0.5073572616).abs() < 1e-9);

        let (white_xyz, white_k, _white_duv) = scene_working_white();
        // ProPhoto RGB working white is D50 (~5000 K)
        assert!((4950.0..=5050.0).contains(&white_k), "working white CCT = {white_k}");
        assert_eq!(scene_white_gain_f64(0.0, 0.0), [1.0, 1.0, 1.0]);

        // Luminance invariance: `(inv(cat16) * (w * (cat16 * white.xyz))).y == white.xyz.y`
        let w_warm = scene_white_gain_f64(65.0, -30.0);
        assert!(w_warm[0] > 1.0 && w_warm[2] < 1.0, "positive tau warms L vs S: {w_warm:?}");
        let inv_cat16 = inv3x3_f64(SCENE_CAT16_F64);
        let cone0 = [
            SCENE_CAT16_F64[0][0] * white_xyz[0] + SCENE_CAT16_F64[0][1] * white_xyz[1] + SCENE_CAT16_F64[0][2] * white_xyz[2],
            SCENE_CAT16_F64[1][0] * white_xyz[0] + SCENE_CAT16_F64[1][1] * white_xyz[1] + SCENE_CAT16_F64[1][2] * white_xyz[2],
            SCENE_CAT16_F64[2][0] * white_xyz[0] + SCENE_CAT16_F64[2][1] * white_xyz[1] + SCENE_CAT16_F64[2][2] * white_xyz[2],
        ];
        let adapted_y = inv_cat16[1][0] * (w_warm[0] * cone0[0])
            + inv_cat16[1][1] * (w_warm[1] * cone0[1])
            + inv_cat16[1][2] * (w_warm[2] * cone0[2]);
        assert!((adapted_y - white_xyz[1]).abs() < 1e-12, "working white Y must be preserved");

        // GPU `SceneLayerHost` matches `f64` `C^-1 * diag(exp(G)) * C * RGB` + `frame_to_source` homography!
        let test_rgb = [0.22f32, 0.184, 0.14, 1.0];
        let src_pro = upload_rgba16f_gpu_image(&gpu, 4, 4, &vec![test_rgb; 16], "slh-parity");
        // Plane with left half = 0, right half = 65535; `frame_to_source` shifts `s = 0.75` everywhere!
        let mut half_mask = vec![0u16; 16];
        for y in 0..4 {
            half_mask[y * 4 + 2] = 65535;
            half_mask[y * 4 + 3] = 65535;
        }
        let sl_plane = SceneMaskPlane {
            width: 4,
            height: 4,
            mask_u16: half_mask,
            exposure_ev: 0.75,
            temperature: 50.0,
            tint: 25.0,
            opacity: 0.8,
        };
        let f2s = [[0.0, 0.0, 0.85], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sl_out = pipe
            .scene_host
            .apply_with_transform(&gpu, &src_pro, &[sl_plane], Some(f2s))
            .expect("apply_with_transform");
        let sl_px = read_gpu_image_rgba_f32(&gpu, &sl_out).unwrap();

        let g_f32 = scene_layer_log_gain_f32(0.75, 50.0, 25.0);
        let c_inv = inv3x3_f64(SCENE_RGB_TO_CONE_F64);
        let r_in = [
            half::f16::from_f32(test_rgb[0]).to_f32() as f64,
            half::f16::from_f32(test_rgb[1]).to_f32() as f64,
            half::f16::from_f32(test_rgb[2]).to_f32() as f64,
        ];
        let mut lms = [0.0f64; 3];
        for r in 0..3 {
            lms[r] = (SCENE_RGB_TO_CONE_F64[r][0] * r_in[0]
                + SCENE_RGB_TO_CONE_F64[r][1] * r_in[1]
                + SCENE_RGB_TO_CONE_F64[r][2] * r_in[2])
                * ((0.8f64 * g_f32[r] as f64).exp());
        }
        for ch in 0..3 {
            let ref_ch = (c_inv[ch][0] * lms[0] + c_inv[ch][1] * lms[1] + c_inv[ch][2] * lms[2]) as f32;
            let ref_f16 = half::f16::from_f32(ref_ch).to_f32();
            // Even at pixel (0, 0), `f2s` projects `s = 0.85` into the right-half mask!
            assert!(
                (sl_px[0][ch] - ref_f16).abs() <= 1e-3,
                "ch {ch}: gpu={} ref={}",
                sl_px[0][ch],
                ref_f16
            );
        }

        // 2. `WatermarkBase` scene middle grey == `0.184` (`WatermarkBase.swift:89`)
        assert!((WatermarkRenderer::LINEAR_MIDDLE_GREY - 0.184).abs() < 1e-7);

        // 3. `MaskBaker` initial fold `m = 0.0`: `[Add(disabled), Subtract(enabled)]` -> `0` everywhere!
        let sub_only_layer = MaskLayer {
            id: Uuid::new_v4(),
            name: "Disabled Add + Enabled Subtract".into(),
            stage: MaskStage::Finished,
            enabled: true,
            inverted: false,
            opacity: 1.0,
            feather: 0.0,
            made_on: MaskMadeOn::default(),
            parts: vec![
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: false,
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.5, 0.5],
                        radius_x: 1.0,
                        radius_y: 1.0,
                        angle_deg: 0.0,
                        feather: 0.0,
                        invert: false,
                    }),
                },
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Subtract,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.5, 0.5],
                        radius_x: 0.4,
                        radius_y: 0.4,
                        angle_deg: 0.0,
                        feather: 0.1,
                        invert: false,
                    }),
                },
            ],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: Layer2Params::default(),
        };
        let baked_sub = pipe
            .mask_baker
            .bake_layer(&gpu, &sub_only_layer, 16, 16, &FoundMaskSet::default(), BooleanFoldFamily::Products)
            .expect("bake sub_only");
        assert!(
            baked_sub.mask_u16.iter().all(|&v| v == 0),
            "MaskBaker must fold from m = 0.0 so [Add(disabled), Subtract(enabled)] yields 0!"
        );

        // Also verify `MaskLive::begin_stroke_with_layer_invert` (`op = 3`: `1 - (1 - m) * c`)
        pipe.mask_live.begin_stroke_with_layer_invert(
            &gpu,
            16,
            16,
            16,
            16,
            0.25,
            0.0,
            1.0,
            MaskCombineOp::Intersect,
            false,
            true,
        );
        let mut live_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let base16 = upload_rgba16f_gpu_image(&gpu, 16, 16, &vec![[0.2f32, 0.2, 0.2, 1.0]; 256], "l16");
        let live_inv = pipe
            .mask_live
            .append_points_and_compose(
                &gpu,
                &mut live_enc,
                &base16,
                Some(&baked_sub), // m = 0 everywhere -> `1 - (1 - 0) * c = 1 - c` (`0` inside stroke, `1` outside!)
                &[[0.5, 0.5]],
                MaskOverlayMode::MaskAlone,
                0.0,
                None,
            )
            .expect("live inverted intersect");
        gpu.queue.submit(std::iter::once(live_enc.finish()));
        let live_inv_px = read_gpu_image_rgba_f32(&gpu, &live_inv).unwrap();
        assert!(live_inv_px[0][0] > 0.95, "outside dab on inverted intersect must be 1.0");
        assert!(live_inv_px[8 * 16 + 8][0] < 0.05, "centre of dab on inverted intersect (m=0) must be 0.0");
        pipe.mask_live.end_stroke();
    }

    #[test]
    fn layer2_gpu_viewport_vs_export_vs_cpu_with_local_masks_and_srgb_rec709_lut_parity() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();
        let w = 24u32;
        let h = 16u32;

        // Include in-gamut ramps + super-white (> 1.0) pixels to verify residual `lookup(k) + (e - k)`
        let mut src_px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32 + 0.5) / (w as f32);
                let v = (y as f32 + 0.5) / (h as f32);
                let r = if x == w - 1 && y == 0 { 1.28 } else { 0.12 + 0.82 * u };
                let g = 0.10 + 0.78 * v;
                let b = 0.18 + 0.65 * (1.0 - 0.5 * (u + v));
                src_px.push([r, g, b, 1.0]);
            }
        }
        let src_gpu = upload_rgba16f_gpu_image(&gpu, w, h, &src_px, "parity-p3-src");
        let quant_src = read_gpu_image_rgba_f32(&gpu, &src_gpu).expect("readback f16 quantized src");

        // Build non-linear 4^3 `.cube` LUT in `LutEncoding::SRgb` (exercises P3 <-> sRGB 3x3 + residual)
        let lut_n = 4u32;
        let mut lut_vals = Vec::with_capacity(64 * 3);
        for bi in 0..lut_n {
            let bf = (bi as f32) / 3.0;
            for gi in 0..lut_n {
                let gf = (gi as f32) / 3.0;
                for ri in 0..lut_n {
                    let rf = (ri as f32) / 3.0;
                    lut_vals.push((rf.powf(1.12) * 0.94 + 0.03 * gf).clamp(0.0, 1.0));
                    lut_vals.push((gf.powf(0.95) * 0.96 + 0.02 * bf).clamp(0.0, 1.0));
                    lut_vals.push((bf.powf(1.08) * 0.92 + 0.04 * rf).clamp(0.0, 1.0));
                }
            }
        }
        let srgb_lut = CubeLutData::new(lut_n, [0.0; 3], [1.0; 3], LutEncoding::SRgb, lut_vals.clone())
            .expect("valid sRGB 3D LUT");
        let rec709_lut = CubeLutData::new(lut_n, [0.0; 3], [1.0; 3], LutEncoding::Rec709, lut_vals)
            .expect("valid Rec709 3D LUT");

        let mut hsl = [HslBand::default(); 8];
        hsl[0] = HslBand { hue: 14.0, saturation: 22.0, luminance: 10.0 };
        hsl[5] = HslBand { hue: -18.0, saturation: 18.0, luminance: -12.0 };
        let mut curve = Curve5x256::default();
        curve.parametric[0] = ParametricCurve {
            highlights: 12.0,
            lights: 8.0,
            darks: -10.0,
            shadows: -6.0,
            splits: [25.0, 50.0, 75.0],
        };
        curve.point[1].points = vec![
            CurvePoint { x: 0.0, y: 0.01 },
            CurvePoint { x: 0.5, y: 0.53 },
            CurvePoint { x: 1.0, y: 0.99 },
        ];

        for test_lut in [&srgb_lut, &rec709_lut] {
            let edit = Layer2Params {
                enabled: true,
                temperature: 18.0,
                tint: -12.0,
                exposure: 0.35,
                contrast: 14.0,
                brightness: 8.0,
                highlights: -22.0,
                shadows: 26.0,
                whites: 10.0,
                blacks: -8.0,
                vibrance: 20.0,
                saturation: 12.0,
                hsl,
                channel_mixer: ChannelMixer {
                    r_from_r: 96.0,
                    r_from_g: 4.0,
                    r_from_b: 0.0,
                    g_from_r: 2.0,
                    g_from_g: 98.0,
                    g_from_b: 0.0,
                    b_from_r: 0.0,
                    b_from_g: 3.0,
                    b_from_b: 97.0,
                },
                wheels: ColourWheels {
                    master: ColourWheelValue { hue_deg: 35.0, saturation: 12.0, luma: 4.0 },
                    shadows: ColourWheelValue { hue_deg: 220.0, saturation: 16.0, luma: -3.0 },
                    midtones: ColourWheelValue { hue_deg: 45.0, saturation: 8.0, luma: 2.0 },
                    highlights: ColourWheelValue { hue_deg: 55.0, saturation: 14.0, luma: 3.0 },
                },
                curve: curve.clone(),
                vignette_amount: -24.0,
                vignette_midpoint: 48.0,
                lut: Some(Lut3dRef {
                    id: test_lut.id.clone(),
                    name: "Parity Test LUT".into(),
                    enabled: true,
                    intensity: 82.0,
                }),
            };

            // Build 3 distinct `MaskStage::Finished` layers (Linear + Radial + Brush with Products fold & feather)
            let m_lin = MaskLayer {
                id: Uuid::new_v4(),
                name: "Sky Grad".into(),
                stage: MaskStage::Finished,
                enabled: true,
                inverted: false,
                opacity: 0.85,
                feather: 0.02,
                made_on: MaskMadeOn::default(),
                parts: vec![MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Linear(LinearGradientMask {
                        start: [0.1, 0.1],
                        end: [0.85, 0.75],
                    }),
                }],
                scene_exposure_ev: 0.0,
                scene_temperature: 0.0,
                scene_tint: 0.0,
                finished_adjustments: Layer2Params {
                    exposure: -0.55,
                    contrast: 15.0,
                    highlights: -20.0,
                    temperature: -18.0,
                    ..Layer2Params::default()
                },
            };
            let m_rad_brush = MaskLayer {
                id: Uuid::new_v4(),
                name: "Radial + Brush".into(),
                stage: MaskStage::Finished,
                enabled: true,
                inverted: false,
                opacity: 0.75,
                feather: 0.0,
                made_on: MaskMadeOn::default(),
                parts: vec![
                    MaskPart {
                        id: Uuid::new_v4(),
                        op: MaskCombineOp::Add,
                        inverted: false,
                        enabled: true,
                        geometry: MaskGeometry::Radial(RadialGradientMask {
                            center: [0.5, 0.5],
                            radius_x: 0.35,
                            radius_y: 0.28,
                            angle_deg: 22.0,
                            feather: 0.45,
                            invert: false,
                        }),
                    },
                    MaskPart {
                        id: Uuid::new_v4(),
                        op: MaskCombineOp::Add,
                        inverted: false,
                        enabled: true,
                        geometry: MaskGeometry::Brush(vec![BrushStroke {
                            radius: 0.14,
                            feather: 0.5,
                            flow: 0.8,
                            erase: false,
                            points: vec![[0.2, 0.3], [0.7, 0.65]],
                        }]),
                    },
                ],
                scene_exposure_ev: 0.0,
                scene_temperature: 0.0,
                scene_tint: 0.0,
                finished_adjustments: Layer2Params {
                    exposure: 0.40,
                    shadows: 24.0,
                    blacks: 10.0,
                    whites: 12.0,
                    saturation: 18.0,
                    vibrance: 15.0,
                    tint: 14.0,
                    ..Layer2Params::default()
                },
            };

            let mut baked_gpu_masks = Vec::new();
            let mut cpu_mask_planes = Vec::new();
            for ml in [&m_lin, &m_rad_brush] {
                let gpu_plane = pipe
                    .mask_baker
                    .bake_layer(&gpu, ml, w, h, &FoundMaskSet::default(), BooleanFoldFamily::Products)
                    .expect("GPU MaskBaker");
                let cpu_u16 = bake_mask_layer_u16_cpu(
                    ml,
                    w,
                    h,
                    Some(&FoundMaskSet::default()),
                    BooleanFoldFamily::Products,
                );
                for (gi, (&gv, &cv)) in gpu_plane.mask_u16.iter().zip(cpu_u16.iter()).enumerate() {
                    assert!(
                        gv.abs_diff(cv) <= 2,
                        "CPU vs GPU MaskBaker mismatch at {gi}: gpu={gv} cpu={cv}"
                    );
                }
                let mask_f32: Vec<[f32; 4]> = gpu_plane
                    .mask_u16
                    .iter()
                    .map(|&u| [u as f32 / 65535.0, 0.0, 0.0, 1.0])
                    .collect();
                let mask_tex = upload_rgba16f_gpu_image(&gpu, w, h, &mask_f32, &ml.name);
                pipe.layer2.mask_registry.insert(
                    mask_tex.stamp.clone(),
                    CachedMaskPlaneGpu {
                        buffer: gpu_plane.packed_gpu_buffer.clone(),
                        width: w,
                        height: h,
                        u32_words: ((w * h) + 1) / 2,
                    },
                );
                baked_gpu_masks.push(BakedMaskGpu {
                    mask_texture: mask_tex,
                    opacity: ml.opacity,
                    deltas: ml.finished_adjustments.clone(),
                });
                cpu_mask_planes.push((cpu_u16, ml.opacity, ml.finished_adjustments.clone()));
            }

            // 1. GPU Viewport (`layer2_grading.wgsl`)
            let mut vp_enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let vp_img = pipe
                .layer2
                .encode_layer2_pass(&gpu, &mut vp_enc, &src_gpu, &edit, &baked_gpu_masks, Some(test_lut), false, false)
                .expect("GPU viewport Layer 2");
            gpu.queue.submit(std::iter::once(vp_enc.finish()));
            let vp_px = read_gpu_image_rgba_f32(&gpu, &vp_img).expect("readback viewport");

            // 2. GPU Export (`layer2_export.wgsl`, `direct_display_p3 = true`)
            let exp_u16 = pipe
                .layer2
                .render_export_16(
                    &gpu,
                    &src_gpu,
                    None,
                    None,
                    true,
                    &edit,
                    &baked_gpu_masks,
                    Some(test_lut),
                    false,
                )
                .expect("GPU export Layer 2");

            // 3. CPU Exact Evaluator (`eval_layer2_full_pixel_cpu`)
            let base_u = build_layer2_uniforms(&edit, w, h, Layer2Params::DISPLAY_MID_GREY, 1, false);
            let baked_curves = edit.curve.bake_table();
            for y in 0..h {
                for x in 0..w {
                    let i = (y * w + x) as usize;
                    let uv = [(x as f32 + 0.5) / (w as f32), (y as f32 + 0.5) / (h as f32)];
                    let locals: Vec<(f32, &Layer2Params)> = cpu_mask_planes
                        .iter()
                        .map(|(pl, op, d)| (sample_mask_u16_bilinear(pl, w, h, uv[0], uv[1]) * *op, d))
                        .collect();
                    let cpu_rgb = eval_layer2_full_pixel_cpu(
                        [quant_src[i][0], quant_src[i][1], quant_src[i][2]],
                        uv,
                        &base_u,
                        &edit,
                        &baked_curves,
                        &locals,
                        Some((test_lut, 0.82)),
                        false,
                    );

                    // Compare GPU Viewport (`Rgba16Float`) vs CPU (`<= 1.5e-3` f16 precision, including >1.0 superwhite!)
                    for ch in 0..3 {
                        let cpu_f16 = half::f16::from_f32(cpu_rgb[ch]).to_f32();
                        assert!(
                            (vp_px[i][ch] - cpu_f16).abs() <= 1.5e-3,
                            "Viewport vs CPU mismatch at ({x},{y}) ch {ch} ({:?}): vp={} cpu={}",
                            test_lut.encoding,
                            vp_px[i][ch],
                            cpu_f16
                        );
                    }

                    // Compare GPU Export 16-bit (`[0, 1]` clamped unorm16) vs CPU (`<= 3 / 65535`)
                    if quant_src[i][0] <= 1.0 {
                        let in_16 = [
                            (quant_src[i][0].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                            (quant_src[i][1].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                            (quant_src[i][2].clamp(0.0, 1.0) * 65535.0 + 0.5).floor() / 65535.0,
                        ];
                        let cpu_exp = eval_layer2_full_pixel_cpu(
                            in_16,
                            uv,
                            &base_u,
                            &edit,
                            &baked_curves,
                            &locals,
                            Some((test_lut, 0.82)),
                            false,
                        );
                        for ch in 0..3 {
                            let exp_code = exp_u16[i * 4 + ch];
                            let cpu_code = (cpu_exp[ch].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                            assert!(
                                exp_code.abs_diff(cpu_code) <= 4,
                                "GPU Export vs CPU mismatch at ({x},{y}) ch {ch}: gpu={exp_code} cpu={cpu_code}"
                            );
                        }
                    }
                }
            }
            // 4. Verify super-white residual `lookup(k) + (e - k)` survives Stage 9 3D LUT when Stage 7 Curves
            //    is identity (`u.flags.x == 0`, so `[0, 1]` curve LUT is bypassed) across P3, sRGB & Rec.709!
            let sw_edit = Layer2Params {
                exposure: 0.25,
                lut: edit.lut.clone(),
                ..Layer2Params::default()
            };
            let mut sw_enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let sw_img = pipe
                .layer2
                .encode_layer2_pass(&gpu, &mut sw_enc, &src_gpu, &sw_edit, &[], Some(test_lut), false, false)
                .expect("GPU superwhite LUT Layer 2");
            gpu.queue.submit(std::iter::once(sw_enc.finish()));
            let sw_px = read_gpu_image_rgba_f32(&gpu, &sw_img).expect("readback superwhite");
            let sw_u = build_layer2_uniforms(&sw_edit, w, h, Layer2Params::DISPLAY_MID_GREY, 1, false);
            let sw_curves = sw_edit.curve.bake_table();
            let sw_idx = (w - 1) as usize;
            let sw_uv = [((w - 1) as f32 + 0.5) / (w as f32), 0.5 / (h as f32)];
            let sw_cpu = eval_layer2_full_pixel_cpu(
                [quant_src[sw_idx][0], quant_src[sw_idx][1], quant_src[sw_idx][2]],
                sw_uv,
                &sw_u,
                &sw_edit,
                &sw_curves,
                &[],
                Some((test_lut, 0.82)),
                false,
            );
            assert!(
                sw_px[sw_idx][0] > 1.25 && (sw_px[sw_idx][0] - half::f16::from_f32(sw_cpu[0]).to_f32()).abs() <= 1.5e-3,
                "super-white residual must survive 3D LUT in {:?}, got vp={} cpu={}",
                test_lut.encoding,
                sw_px[sw_idx][0],
                sw_cpu[0]
            );
        }
    }

    #[test]
    fn mask_live_feather_idempotency_portrait_watermark_resize_and_loupe_3x_magnification() {
        let gpu = test_gpu();
        let pipe = SpkGradingPipeline::new();

        // 1. `MaskLive` multi-frame feather idempotency (`coverage_buf` never re-blurred in place!)
        let vw = 48u32;
        let vh = 48u32;
        let base_black = upload_rgba16f_gpu_image(&gpu, vw, vh, &vec![[0.0f32, 0.0, 0.0, 1.0]; (vw * vh) as usize], "b0");

        pipe.mask_live.begin_stroke(&gpu, vw, vh, vw, vh, 0.12, 0.0, 1.0, MaskCombineOp::Add, false);
        let mut enc1 = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let first = pipe
            .mask_live
            .append_points_and_compose(&gpu, &mut enc1, &base_black, None, &[[0.5, 0.5]], MaskOverlayMode::MaskAlone, 3.5, None)
            .expect("frame 1");
        gpu.queue.submit(std::iter::once(enc1.finish()));
        let px_first = read_gpu_image_rgba_f32(&gpu, &first).unwrap();

        let mut last_img = first;
        for _ in 0..15 {
            let mut enc_n = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            last_img = pipe
                .mask_live
                .append_points_and_compose(&gpu, &mut enc_n, &base_black, None, &[], MaskOverlayMode::MaskAlone, 3.5, None)
                .expect("idle frame with feather");
            gpu.queue.submit(std::iter::once(enc_n.finish()));
        }
        let px_after_15 = read_gpu_image_rgba_f32(&gpu, &last_img).unwrap();
        pipe.mask_live.end_stroke();

        let center_idx = ((vh / 2) * vw + (vw / 2)) as usize;
        assert!(
            (px_first[center_idx][0] - px_after_15[center_idx][0]).abs() < 1e-4,
            "MaskLive feather corrupted coverage across frames: frame1={} frame16={}",
            px_first[center_idx][0],
            px_after_15[center_idx][0]
        );

        // 2. Portrait `WatermarkBitmap` (`12x48`, `height = 4 * width`): bottom half is pure blue, top half pure red
        let mut tall_rgba = vec![0u8; 12 * 48 * 4];
        for y in 0..48usize {
            for x in 0..12usize {
                let off = (y * 12 + x) * 4;
                if y < 24 {
                    tall_rgba[off] = 255;
                } else {
                    tall_rgba[off + 2] = 255;
                }
                tall_rgba[off + 3] = 255;
            }
        }
        pipe.watermarks
            .register_picture_rgba8("tall-wm", 12, 48, tall_rgba)
            .expect("register tall portrait watermark");
        let canvas = upload_rgba16f_gpu_image(&gpu, 100, 100, &vec![[0.2f32, 0.2, 0.2, 1.0]; 10_000], "wm-c");
        let wm_out = pipe
            .watermarks
            .composite_full_marks(
                &gpu,
                &canvas,
                &[WatermarkPlacement {
                    id: Uuid::new_v4(),
                    enabled: true,
                    stage: WatermarkStage::Full,
                    anchor: WatermarkAnchor::Center,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    scale: 0.40, // 40px tall, 10px wide centered at (50, 50) -> y in 30..70
                    opacity: 1.0,
                    fill: WatermarkFill::Picture { asset_id: "tall-wm".into() },
                }],
            )
            .expect("composite tall watermark");
        let wm_px = read_gpu_image_rgba_f32(&gpu, &wm_out.image).unwrap();
        let top_sample = wm_px[35 * 100 + 50];
        let bot_sample = wm_px[65 * 100 + 50];
        assert!(top_sample[0] > 0.7 && top_sample[2] < 0.2, "top of portrait watermark must be red: {top_sample:?}");
        assert!(bot_sample[2] > 0.7 && bot_sample[0] < 0.2, "bottom of portrait watermark must be blue (not clamped to width): {bot_sample:?}");

        // 3. `LightTableRenderer` `3.0x` optical loupe true magnification on a `320x200` viewport
        let mut checker = Vec::with_capacity(64 * 64);
        for _y in 0..64u32 {
            for x in 0..64u32 {
                // Sharp vertical black/white edge right at x = 32 (center of film!)
                let v = if x < 32 { 0.1f32 } else { 0.9f32 };
                checker.push([v, v, v, 1.0]);
            }
        }
        let strip_tex = upload_rgba16f_gpu_image(&gpu, 64, 64, &checker, "lt-edge");
        let lt_state = LightTableState {
            surface_size: LightTableSize::A4,
            lamp_on: true,
            items: vec![LightTableItem {
                image_id: "f1".into(),
                x: 0.0,
                y: 0.0,
                rotation_deg: 0.0,
                z_order: 0,
            }],
        };
        let film_draw = [LightTableFilmDraw {
            texture: strip_tex,
            center_mm: [0.0, 0.0],
            size_mm: [120.0, 120.0],
            rotation_deg: 0.0,
            z_order: 0,
            opacity: 1.0,
        }];
        let base_lt = pipe
            .scopes_lt
            .render_light_table(&gpu, &lt_state, &film_draw, 320, 200, [0.0, 0.0], 1.0, false, None)
            .expect("base light table");
        let loupe_lt = pipe
            .scopes_lt
            .render_light_table(
                &gpu,
                &lt_state,
                &film_draw,
                320,
                200,
                [0.0, 0.0],
                1.0,
                false,
                Some(LightTableLoupeConfig {
                    center_px: [164.0, 100.0], // 4 px right of the x=160 black/white edge!
                    radius_px: 45.0,
                    rim_px: 3.0,
                    magnification: 3.0,
                    alpha: 1.0,
                }),
            )
            .expect("loupe light table");
        let base_lt_px = read_gpu_image_rgba_f32(&gpu, &base_lt).unwrap();
        let loupe_lt_px = read_gpu_image_rgba_f32(&gpu, &loupe_lt).unwrap();
        // Without loupe, pixel `x = 156` (8 px left of loupe center `164`, i.e. 4 px left of `x = 160` edge) is DARK (`< 0.25`).
        // Under a true `3.0x` loupe centered at `x = 164` (`+4 px` into the bright side), the `x = 160` edge is displaced
        // to `164 - 3 * 4 = 152`, so `x = 156` MUST now be BRIGHT (`> 0.65`)!
        assert!(base_lt_px[100 * 320 + 156][1] < 0.25, "base x=156 should be dark side: {:?}", base_lt_px[100 * 320 + 156]);
        assert!(
            loupe_lt_px[100 * 320 + 156][1] > 0.65,
            "3x loupe centered at x=164 must magnify +4px bright margin out to x=152..164 (x=156 got {:?})",
            loupe_lt_px[100 * 320 + 156]
        );
    }
}
