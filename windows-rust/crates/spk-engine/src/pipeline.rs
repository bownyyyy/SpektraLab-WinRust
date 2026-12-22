//! Layer 1 `wgpu` Direct3D 12 compute pipeline (`GpuBackend`, `ExecBatch`, `BuiltPipeline`).
//!
//! Executes Stage 1A (`SHOOT` -> cached `CMY_FILM` negative) and Stage 1B (`PRINT` -> `Rgba16Float`
//! `GpuImageHandle` or raw float tap) with batched command submission and pooled `f32x3` buffers.

use std::collections::HashMap;
use std::sync::Arc;
use parking_lot::Mutex;

use spk_contracts::blob::SpkrBlob;
use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::traits::SceneMaskPlane;
use spk_contracts::wire::parse_scene_curve_csv;
use spk_contracts::{AssetLocator, SpkError};

use crate::overscan::{
    build_overscan_layout, build_rasterized_imprints, compute_date_light, find_format,
    leak_layout, overscan_gate_long_mm, refresh_overscan_base_rgb, OverscanLayout,
    PAIR_ADVANCE_MM, P_CW,
};
use crate::pool::{align_up, GpuBufferPool, ImagePlane, PooledBuffer};
use crate::setup::cache::SetupCache;
use crate::setup::cam16::{Cam16Setup, OklchSetup};
use crate::setup::colour::{cctf_mode_for, Colour};
use crate::setup::curves::{
    build_interp_tables, density_curves_before_dir_couplers, dir_couplers_matrix,
    print_curves_morph, InterpTables,
};
use crate::setup::di_minilab::{
    build_scan_hdr, di_cineon_black_offset, di_constants, di_live_offsets, negative_hue_constants,
    DiConstants, NegativeHue, PrintLut, ScanHdrModel, DI_BLUE_CHROMA_HI, DI_BLUE_CHROMA_LO,
    DI_BLUE_HUE_CENTRE, DI_BLUE_HUE_HALF_WIDTH, DI_CINEON_MAX, DI_CINEON_NEG_GAMMA,
    DI_CINEON_PER_DECADE, DI_CINEON_WHITE, MINILAB_TOE_DENSITY_HI, MINILAB_TOE_DENSITY_LO,
    NEG_HUE_CHROMA_HI, NEG_HUE_CHROMA_LO, NEG_HUE_GAMUT_HUES, NEG_HUE_GAMUT_KNEE,
    NEG_HUE_GAMUT_LEVELS, NEG_HUE_LAYER_SAMPLES, NEG_HUE_LIGHTNESS, NEG_HUE_MAP_SIDE,
    NEG_HUE_UNRELIABILITY, NEG_HUE_WEIGHT_FLOOR,
};
use crate::setup::diffusion::{
    build_diffusion_psf, exp_cell_2d, exp_lsf_cell, fit_pyramid, gauss_lsf_cell, pyramid_basis,
    pyramid_response_2d, MassHold, PyramidFit, BACK_REFLECTION_COMPONENTS,
    BACK_REFLECTION_SIGMA_OVER_BASE, BACK_REFLECTION_WEIGHT, HEADROOM_CLIP_FROM_EV,
    HEADROOM_CLIP_TO_EV,
};
use crate::setup::hanatos::{film_sensitivity, tc_b_matrix};
use crate::setup::latitude_hdr::{
    read_boundaries, scene_layer_cone_matrices, scene_mask_log_gain, Medium, DOMAIN_STOPS,
    SCENE_CURVE_STOPS, SLM_MIDGRAY,
};
use crate::setup::numeric::{
    exponential_gaussian_fit, gaussian_kernel_1d, interp_clamped, nanmax, yvliet_weights, Mat3,
    NUM_WAVELENGTHS, SMALL_SIGMA_MAX,
};
use crate::setup::params::{GeometryParams, Params};
use crate::setup::printing::{
    print_constants, print_exposure_bw_gain, PrintConstants, MIDGRAY,
};
use crate::setup::spectral::{prepare_spectral_constants, standard_illuminant, SpectralConstants};

const COMMON_WGSL: &str = include_str!("shaders/spk_common.wgsl");
const MATH_PROBE_WGSL: &str = include_str!("shaders/spk_math_probe.wgsl");
const IO_TEXTURES_WGSL: &str = include_str!("shaders/spk_io_textures.wgsl");
const GEOMETRY_AE_WGSL: &str = include_str!("shaders/spk_geometry_ae.wgsl");
const LENS_ABERRATIONS_WGSL: &str = include_str!("shaders/spk_lens_aberrations.wgsl");
const SCENE_UPSAMPLE_WGSL: &str = include_str!("shaders/spk_scene_upsample.wgsl");
const OVERSCAN_WGSL: &str = include_str!("shaders/spk_overscan.wgsl");
const BLUR_HALATION_WGSL: &str = include_str!("shaders/spk_blur_halation.wgsl");
const DEVELOP_GRAIN_WGSL: &str = include_str!("shaders/spk_develop_grain.wgsl");
const PRINT_SCAN_WGSL: &str = include_str!("shaders/spk_print_scan.wgsl");

const MIN_EFFECTIVE_BLUR_SIGMA: f64 = 0.4;
const PROTECT_HIGHLIGHTS_STOPS: f64 = 2.5;
const PROTECT_SHADOWS_STOPS: f64 = 3.5;
const PROTECT_HIGHLIGHTS_CLAMP_EV: f64 = 3.0;
const PROTECT_SHADOWS_CLAMP_EV: f64 = 2.0;
const METER_FLOOR: f64 = MIDGRAY / 4096.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineTap {
    Full,
    LogEFilm,
    CmyFilm,
    PrintRgb,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UniformBlock {
    pub iv: [[u32; 4]; 8],
    pub fv: [[f32; 4]; 40],
}

impl Default for UniformBlock {
    fn default() -> Self {
        Self {
            iv: [[0; 4]; 8],
            fv: [[0.0; 4]; 40],
        }
    }
}

impl UniformBlock {
    #[inline]
    pub fn set_u32(&mut self, idx: usize, v: u32) {
        self.iv[idx >> 2][idx & 3] = v;
    }

    #[inline]
    pub fn set_u32_slice(&mut self, start: usize, vals: &[u32]) {
        for (k, &v) in vals.iter().enumerate() {
            self.set_u32(start + k, v);
        }
    }

    #[inline]
    pub fn set_f32(&mut self, idx: usize, v: f32) {
        self.fv[idx >> 2][idx & 3] = v;
    }

    #[inline]
    pub fn set_f32_slice(&mut self, start: usize, vals: &[f32]) {
        for (k, &v) in vals.iter().enumerate() {
            self.set_f32(start + k, v);
        }
    }

    #[inline]
    pub fn set_vec3_row(&mut self, vec_idx: usize, v: [f32; 3]) {
        self.fv[vec_idx] = [v[0], v[1], v[2], 0.0];
    }

    #[inline]
    pub fn set_mat3_rows(&mut self, first_vec: usize, m9: &[f32; 9]) {
        self.fv[first_vec] = [m9[0], m9[1], m9[2], 0.0];
        self.fv[first_vec + 1] = [m9[3], m9[4], m9[5], 0.0];
        self.fv[first_vec + 2] = [m9[6], m9[7], m9[8], 0.0];
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct IoUniforms {
    m0: [f32; 4],
    m1: [f32; 4],
    m2: [f32; 4],
    width: u32,
    height: u32,
    apply_cctf: u32,
    cctf_mode: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ExposureEvs {
    pub balanced: f64,
    pub center: f64,
    pub protect_highlights: f64,
    pub protect_shadows: f64,
    pub center_weighted: f64,
    pub average: f64,
    pub median: f64,
}

impl ExposureEvs {
    pub fn of(&self, method: &str) -> f64 {
        match method {
            "balanced" => self.balanced,
            "center" => self.center,
            "protect_highlights" => self.protect_highlights,
            "protect_shadows" => self.protect_shadows,
            "average" => self.average,
            "median" => self.median,
            _ => self.center_weighted,
        }
    }
}

#[derive(Clone, Debug)]
pub struct UploadedSceneLayer {
    pub coverage: f64,
    pub log_gain: [f64; 3],
    pub width: u32,
    pub height: u32,
    pub offset_u16: u32,
}

#[derive(Clone, Debug)]
pub struct UploadedSceneLayerSet {
    pub stamp: String,
    pub colour: bool,
    pub frame_to_source: [f64; 9],
    pub layers: Vec<UploadedSceneLayer>,
    pub packed_masks_u32: PooledBuffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ShaderGroup {
    MathProbe,
    IoTextures,
    GeometryAe,
    LensAberrations,
    SceneUpsample,
    Overscan,
    BlurHalation,
    DevelopGrain,
    PrintScan,
}

impl ShaderGroup {
    fn for_entry(entry: &str) -> Option<Self> {
        match entry {
            "spk_math_probe" => Some(Self::MathProbe),
            "spk_ingest_texture" | "spk_cctf_to_rgba16_fused" => Some(Self::IoTextures),
            "spk_cctf_decode"
            | "spk_zoom_bilinear_mirror"
            | "spk_geometry_resample_df"
            | "spk_stride_sample"
            | "spk_reduce_max"
            | "spk_affine3"
            | "spk_lincomb3"
            | "spk_mul"
            | "spk_matmul3" => Some(Self::GeometryAe),
            "spk_lens_pyr_down0"
            | "spk_lens_pyr_down"
            | "spk_lens_pyr_up"
            | "spk_lens_pyr_out"
            | "spk_lens_gauss_1d"
            | "spk_lens_rows_put"
            | "spk_lens_cctf_encode"
            | "spk_lens_tca"
            | "spk_lens_loca_share"
            | "spk_lens_loca_mix"
            | "spk_lens_down2"
            | "spk_lens_line" => Some(Self::LensAberrations),
            "spk_scene_latitude"
            | "spk_scene_layers"
            | "spk_scene_curve"
            | "spk_upsample_expose"
            | "spk_boost"
            | "spk_highlight_headroom" => Some(Self::SceneUpsample),
            "spk_overscan_canvas"
            | "spk_leak_frame"
            | "spk_overscan_add_mask"
            | "spk_overscan_picture_weight"
            | "spk_edr_weighted"
            | "spk_overscan_film_present"
            | "spk_overscan_light" => Some(Self::Overscan),
            "spk_sep_fir_acc" | "spk_sep_fir_fin" | "spk_iir_df_acc" | "spk_iir_df_fin" => {
                Some(Self::BlurHalation)
            }
            "spk_log10_guarded"
            | "spk_curves"
            | "spk_log_curves"
            | "spk_couplers_correction"
            | "spk_dir_finish"
            | "spk_grain_layers"
            | "spk_grain_layer_one"
            | "spk_grain_simple"
            | "spk_lognormal_field" => Some(Self::DevelopGrain),
            "spk_spectral_epilogue"
            | "spk_scan_hdr_expand"
            | "spk_print_exposure"
            | "spk_di_encode"
            | "spk_di_cineon_log"
            | "spk_lut3d_trilinear"
            | "spk_di_normalise"
            | "spk_minilab"
            | "spk_mask_reduce"
            | "spk_mask_epilogue"
            | "spk_negative_hue"
            | "spk_print_fused"
            | "spk_bw_correct"
            | "spk_glare_add"
            | "spk_cam16ucs_compress"
            | "spk_xyz_cam16_compress_fused"
            | "spk_xyz_oklch_compress_fused"
            | "spk_edr"
            | "spk_cctf_encode_matrix" => Some(Self::PrintScan),
            _ => None,
        }
    }

    fn label_and_source(self) -> (&'static str, std::borrow::Cow<'static, str>) {
        use std::borrow::Cow;
        match self {
            Self::MathProbe => (
                "spk_math_probe",
                Cow::Owned(format!("{COMMON_WGSL}\n{MATH_PROBE_WGSL}")),
            ),
            Self::IoTextures => ("spk_io_textures", Cow::Borrowed(IO_TEXTURES_WGSL)),
            Self::GeometryAe => (
                "spk_geometry_ae",
                Cow::Owned(format!("{COMMON_WGSL}\n{GEOMETRY_AE_WGSL}")),
            ),
            Self::LensAberrations => (
                "spk_lens_aberrations",
                Cow::Owned(format!("{COMMON_WGSL}\n{LENS_ABERRATIONS_WGSL}")),
            ),
            Self::SceneUpsample => (
                "spk_scene_upsample",
                Cow::Owned(format!("{COMMON_WGSL}\n{SCENE_UPSAMPLE_WGSL}")),
            ),
            Self::Overscan => (
                "spk_overscan",
                Cow::Owned(format!("{COMMON_WGSL}\n{OVERSCAN_WGSL}")),
            ),
            Self::BlurHalation => (
                "spk_blur_halation",
                Cow::Owned(format!("{COMMON_WGSL}\n{BLUR_HALATION_WGSL}")),
            ),
            Self::DevelopGrain => (
                "spk_develop_grain",
                Cow::Owned(format!("{COMMON_WGSL}\n{DEVELOP_GRAIN_WGSL}")),
            ),
            Self::PrintScan => (
                "spk_print_scan",
                Cow::Owned(format!("{COMMON_WGSL}\n{PRINT_SCAN_WGSL}")),
            ),
        }
    }
}

pub struct GpuBackend {
    pub device: Arc<wgpu::Device>,
    pub pool: GpuBufferPool,
    pub dummy_f32: PooledBuffer,
    pub dummy_u32: PooledBuffer,
    modules: Mutex<HashMap<ShaderGroup, Arc<wgpu::ShaderModule>>>,
    pipelines: Mutex<HashMap<&'static str, Arc<wgpu::ComputePipeline>>>,
    math_mode: String,
    use_dekker: u32,
    fit_cache: Mutex<HashMap<String, PyramidFit>>,
    output_textures: Mutex<Vec<GpuImageHandle>>,
}

impl GpuBackend {
    /// Initializes `GpuBackend` following macOS `metal_gpu.cpp`: only `spk_math_probe` is built at
    /// startup (`< 5 ms`), while all 67 remaining darkroom compute pipelines are built lazily on first
    /// dispatch and cached per `entry_point`.
    pub fn new(gpu: &GpuContext) -> Result<Arc<Self>, SpkError> {
        let device = Arc::clone(&gpu.device);
        let pool = GpuBufferPool::new(Arc::clone(&device));
        let dummy_f32 = pool.upload_f32(&[0.0; 4], "spk-dummy-f32");
        let dummy_u32 = pool.upload_u32(&[0; 4], "spk-dummy-u32");

        let mut backend = Self {
            device,
            pool,
            dummy_f32,
            dummy_u32,
            modules: Mutex::new(HashMap::with_capacity(10)),
            pipelines: Mutex::new(HashMap::with_capacity(68)),
            math_mode: String::new(),
            use_dekker: 0,
            fit_cache: Mutex::new(HashMap::new()),
            output_textures: Mutex::new(Vec::new()),
        };
        backend.verify_math_probe(gpu)?;
        Ok(Arc::new(backend))
    }

    pub fn math_mode(&self) -> &str {
        &self.math_mode
    }

    pub fn use_dekker(&self) -> u32 {
        self.use_dekker
    }

    /// Lazily builds and caches the `ComputePipeline` for `name` (`metal_gpu.cpp:1025-1075` parity).
    pub fn pipeline(&self, name: &'static str) -> Result<Arc<wgpu::ComputePipeline>, SpkError> {
        if let Some(existing) = self.pipelines.lock().get(name) {
            return Ok(Arc::clone(existing));
        }
        let group = ShaderGroup::for_entry(name)
            .ok_or_else(|| SpkError::Gpu(format!("missing compute pipeline '{name}'")))?;

        let module = {
            let mut mods = self.modules.lock();
            if let Some(m) = mods.get(&group) {
                Arc::clone(m)
            } else {
                let (label, src) = group.label_and_source();
                let compiled = Arc::new(self.device.create_shader_module(
                    wgpu::ShaderModuleDescriptor {
                        label: Some(label),
                        source: wgpu::ShaderSource::Wgsl(src),
                    },
                ));
                mods.insert(group, Arc::clone(&compiled));
                compiled
            }
        };

        let cp = Arc::new(self.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            },
        ));
        let mut map = self.pipelines.lock();
        Ok(Arc::clone(map.entry(name).or_insert(cp)))
    }

    /// Compiles and caches all 69 compute pipelines across all 9 shader modules.
    /// Used in verification tests to guarantee zero latent WGSL/HLSL/DXC errors in cold branches.
    pub fn warm_all_pipelines(&self) -> Result<usize, SpkError> {
        const ALL_COMPUTE_ENTRY_POINTS: [&str; 69] = [
            "spk_math_probe",
            "spk_ingest_texture",
            "spk_cctf_to_rgba16_fused",
            "spk_cctf_decode",
            "spk_zoom_bilinear_mirror",
            "spk_geometry_resample_df",
            "spk_stride_sample",
            "spk_reduce_max",
            "spk_affine3",
            "spk_lincomb3",
            "spk_mul",
            "spk_matmul3",
            "spk_lens_pyr_down0",
            "spk_lens_pyr_down",
            "spk_lens_pyr_up",
            "spk_lens_pyr_out",
            "spk_lens_gauss_1d",
            "spk_lens_rows_put",
            "spk_lens_cctf_encode",
            "spk_lens_tca",
            "spk_lens_loca_share",
            "spk_lens_loca_mix",
            "spk_lens_down2",
            "spk_lens_line",
            "spk_scene_latitude",
            "spk_scene_layers",
            "spk_scene_curve",
            "spk_upsample_expose",
            "spk_boost",
            "spk_highlight_headroom",
            "spk_overscan_canvas",
            "spk_leak_frame",
            "spk_overscan_add_mask",
            "spk_overscan_picture_weight",
            "spk_edr_weighted",
            "spk_overscan_film_present",
            "spk_overscan_light",
            "spk_sep_fir_acc",
            "spk_sep_fir_fin",
            "spk_iir_df_acc",
            "spk_iir_df_fin",
            "spk_log10_guarded",
            "spk_curves",
            "spk_log_curves",
            "spk_couplers_correction",
            "spk_dir_finish",
            "spk_grain_layers",
            "spk_grain_layer_one",
            "spk_grain_simple",
            "spk_lognormal_field",
            "spk_spectral_epilogue",
            "spk_scan_hdr_expand",
            "spk_print_exposure",
            "spk_di_encode",
            "spk_di_cineon_log",
            "spk_lut3d_trilinear",
            "spk_di_normalise",
            "spk_minilab",
            "spk_mask_reduce",
            "spk_mask_epilogue",
            "spk_negative_hue",
            "spk_print_fused",
            "spk_bw_correct",
            "spk_glare_add",
            "spk_cam16ucs_compress",
            "spk_xyz_cam16_compress_fused",
            "spk_xyz_oklch_compress_fused",
            "spk_edr",
            "spk_cctf_encode_matrix",
        ];
        for &entry in &ALL_COMPUTE_ENTRY_POINTS {
            self.pipeline(entry)?;
        }
        Ok(ALL_COMPUTE_ENTRY_POINTS.len())
    }

    fn verify_math_probe(&mut self, gpu: &GpuContext) -> Result<(), SpkError> {
        const N: usize = 64;
        let mut input = [0.0f32; 2 * N + 2];
        for i in 0..N {
            let a = 0.1f32 + 0.37f32 * (i as f32);
            let b = a * 0.5f32 + 1.0f32;
            input[2 * i] = a;
            input[2 * i + 1] = b;
        }
        let eps_a = 1e-8_f32;
        let big_b = 1.0_f32;
        input[128] = eps_a;
        input[129] = big_b;

        let src = self.pool.upload_f32(&input, "spk-math-probe-in");
        let dst = self.pool.alloc(130 * 4);
        let ub = UniformBlock::default();
        let u_buf = self.pool.create_uniform(&ub, "spk-math-probe-ub");
        let cp = self.pipeline("spk_math_probe")?;
        let bgl = cp.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-math-probe-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: dst.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: u_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-math-probe-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-math-probe-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cp);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        gpu.queue.submit(std::iter::once(enc.finish()));

        let got = self.read_buffer_f32(gpu, dst.buffer(), 130)?;
        if got[128] != 0.0 || got[129] != eps_a {
            return Err(SpkError::Gpu(format!(
                "spk_math_probe failed IEEE-754 reassociation guard: (1e-8 + 1) - 1 = {}, two_sum.lo = {}",
                got[128], got[129]
            )));
        }

        let mut fma_exact = 0usize;
        let mut fma_zero = 0usize;
        let mut dek_exact = 0usize;
        let mut informative = 0usize;
        for i in 0..N {
            let a = input[2 * i];
            let b = input[2 * i + 1];
            let rounded = a * b;
            let want = ((a as f64) * (b as f64) - (rounded as f64)) as f32;
            if want == 0.0 {
                continue;
            }
            informative += 1;
            if got[i] == want {
                fma_exact += 1;
            } else if got[i] == 0.0 {
                fma_zero += 1;
            }
            if got[64 + i] == want {
                dek_exact += 1;
            }
        }

        if informative == 0 {
            return Err(SpkError::Gpu(
                "spk_math_probe produced zero informative residuals".into(),
            ));
        }

        if fma_exact == informative {
            self.use_dekker = 0;
            self.math_mode = format!(
                "{:?}-fma-exact ({})",
                gpu.adapter_info.backend, gpu.adapter_info.name
            );
            Ok(())
        } else if fma_zero == informative && dek_exact == informative {
            self.use_dekker = 1;
            self.math_mode = format!(
                "{:?}-dekker-exact ({})",
                gpu.adapter_info.backend, gpu.adapter_info.name
            );
            Ok(())
        } else if dek_exact == informative {
            self.use_dekker = 1;
            self.math_mode = format!(
                "{:?}-dekker-fallback ({})",
                gpu.adapter_info.backend, gpu.adapter_info.name
            );
            Ok(())
        } else {
            Err(SpkError::Gpu(format!(
                "spk_math_probe failed residual check on {}: fma_exact={fma_exact}/{informative}, dek_exact={dek_exact}/{informative}",
                gpu.adapter_info.name
            )))
        }
    }

    pub fn read_buffer_f32(
        &self,
        gpu: &GpuContext,
        buf: &wgpu::Buffer,
        count: usize,
    ) -> Result<Vec<f32>, SpkError> {
        let byte_len = (count * 4) as u64;
        let aligned = align_up(byte_len.max(16), 16);
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-readback-staging"),
            size: aligned,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-readback-enc"),
            });
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, byte_len);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let slice = staging.slice(..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| SpkError::Gpu(format!("map_async recv failed: {e}")))?
            .map_err(|e| SpkError::Gpu(format!("map_async failed: {e}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| SpkError::Gpu(format!("get_mapped_range failed: {e}")))?;
        let floats: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        staging.unmap();
        Ok(floats)
    }

    pub fn read_plane(&self, gpu: &GpuContext, plane: &ImagePlane) -> Result<Vec<f32>, SpkError> {
        self.read_buffer_f32(gpu, plane.buf.buffer(), plane.elements())
    }

    pub fn alloc_plane(&self, h: u32, w: u32, c: u32) -> ImagePlane {
        let bytes = (h as u64) * (w as u64) * (c as u64) * 4;
        ImagePlane {
            h,
            w,
            c,
            buf: self.pool.alloc(bytes),
        }
    }

    pub fn alloc_persistent_plane(&self, h: u32, w: u32, c: u32, label: &str) -> ImagePlane {
        let bytes = (h as u64) * (w as u64) * (c as u64) * 4;
        ImagePlane {
            h,
            w,
            c,
            buf: self.pool.alloc_persistent(bytes, label),
        }
    }

    pub fn ingest_texture(
        &self,
        gpu: &GpuContext,
        source: &GpuImageHandle,
    ) -> Result<ImagePlane, SpkError> {
        let out = self.alloc_persistent_plane(source.height, source.width, 3, "spk-session-source");
        let io_u = IoUniforms {
            width: source.width,
            height: source.height,
            ..IoUniforms::default()
        };
        let u_buf = self.pool.create_uniform(&io_u, "spk-ingest-u");
        let cp = self.pipeline("spk_ingest_texture")?;
        let bgl = cp.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-ingest-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&source.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: u_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-ingest-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-ingest-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cp);
            pass.set_bind_group(0, &bg, &[]);
            let (gx, gy) = grid_2d(source.width * source.height);
            pass.dispatch_workgroups(gx, gy, 1);
        }
        gpu.queue.submit(std::iter::once(enc.finish()));
        Ok(out)
    }

    pub fn encode_output_texture(
        &self,
        batch: &mut ExecBatch<'_>,
        plane: &ImagePlane,
        output_matrix_transposed: &[f32; 9],
        apply_cctf: bool,
        cctf_mode: u32,
        stamp: String,
    ) -> Result<GpuImageHandle, SpkError> {
        let handle = {
            let mut pool = self.output_textures.lock();
            let reusable = pool.iter_mut().find(|h| {
                h.width == plane.w
                    && h.height == plane.h
                    && h.format == wgpu::TextureFormat::Rgba16Float
                    && Arc::strong_count(&h.texture) == 1
                    && Arc::strong_count(&h.view) == 1
            });
            if let Some(slot) = reusable {
                slot.stamp = stamp;
                slot.clone()
            } else {
                let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("spk-darkroom-output"),
                    size: wgpu::Extent3d {
                        width: plane.w,
                        height: plane.h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba16Float,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let created = GpuImageHandle::from_texture(
                    tex,
                    plane.w,
                    plane.h,
                    wgpu::TextureFormat::Rgba16Float,
                    stamp,
                );
                if pool.len() < 8 {
                    pool.push(created.clone());
                }
                created
            }
        };
        let io_u = IoUniforms {
            m0: [
                output_matrix_transposed[0],
                output_matrix_transposed[1],
                output_matrix_transposed[2],
                0.0,
            ],
            m1: [
                output_matrix_transposed[3],
                output_matrix_transposed[4],
                output_matrix_transposed[5],
                0.0,
            ],
            m2: [
                output_matrix_transposed[6],
                output_matrix_transposed[7],
                output_matrix_transposed[8],
                0.0,
            ],
            width: plane.w,
            height: plane.h,
            apply_cctf: u32::from(apply_cctf),
            cctf_mode,
        };
        let u_buf = self.pool.create_uniform(&io_u, "spk-out-tex-u");
        let cp = self.pipeline("spk_cctf_to_rgba16_fused")?;
        let bgl = cp.get_bind_group_layout(0);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-out-tex-bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: plane.buf.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&handle.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: u_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut pass = batch.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk_cctf_to_rgba16_fused"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cp);
            pass.set_bind_group(0, &bg, &[]);
            let (gx, gy) = grid_2d(plane.pixels());
            pass.dispatch_workgroups(gx, gy, 1);
        }
        batch.keep_bufs.push(u_buf);
        Ok(handle)
    }

    pub fn trim_output_textures(&self, keep_bytes: u64) -> u64 {
        let mut pool = self.output_textures.lock();
        let mut kept_bytes = 0u64;
        let mut freed_bytes = 0u64;
        pool.retain(|h| {
            let tex_bytes = (h.width as u64) * (h.height as u64) * 8;
            if Arc::strong_count(&h.texture) > 1 || Arc::strong_count(&h.view) > 1 {
                return true;
            }
            if kept_bytes + tex_bytes <= keep_bytes {
                kept_bytes += tex_bytes;
                true
            } else {
                freed_bytes += tex_bytes;
                false
            }
        });
        freed_bytes
    }

    pub fn downscale_tier(
        &self,
        gpu: &GpuContext,
        src: &ImagePlane,
        max_size: u32,
        persistent: bool,
    ) -> Result<ImagePlane, SpkError> {
        let longest = src.h.max(src.w);
        if max_size == 0 || longest <= max_size {
            return Ok(src.clone());
        }
        let scale = (max_size as f64) / (longest as f64);
        let oh = ((src.h as f64) * scale).max(1.0) as u32;
        let ow = ((src.w as f64) * scale).max(1.0) as u32;
        let factors = [(src.h as f64) / (oh as f64), (src.w as f64) / (ow as f64)];

        let mut batch = ExecBatch::new(self, "spk-tier-downscale");
        let mut cur = src.clone();
        for (axis, &factor) in factors.iter().enumerate() {
            let sigma = (0.5 * (factor - 1.0)).max(0.0);
            let (radius, weights) = gaussian_kernel_1d(sigma, 4.0);
            if radius == 0 {
                continue;
            }
            let mut table = vec![0.0f32; 3 * weights.len()];
            for c in 0..3 {
                for (i, &w) in weights.iter().enumerate() {
                    table[c * weights.len() + i] = w as f32;
                }
            }
            let w_buf = self.pool.create_temp_storage(&table, "spk-downscale-fir-w");
            let next = self.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(0, &[cur.h, cur.w, radius as u32, axis as u32, 0, 1]);
            ub.set_vec3_row(0, [1.0, 1.0, 1.0]);
            batch.dispatch_raw(
                "spk_sep_fir_acc",
                &[
                    (0, cur.buf.buffer()),
                    (1, &w_buf),
                    (2, self.dummy_f32.buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            batch.keep_bufs.push(w_buf);
            cur = next;
        }
        let out = if persistent {
            self.alloc_persistent_plane(oh, ow, 3, "spk-tier-source")
        } else {
            self.alloc_plane(oh, ow, 3)
        };
        let mut ub = UniformBlock::default();
        ub.set_u32_slice(0, &[cur.h, cur.w, oh, ow]);
        batch.dispatch_raw(
            "spk_zoom_bilinear_mirror",
            &[(0, cur.buf.buffer()), (4, out.buf.buffer())],
            Some(&ub),
            grid_2d(out.pixels()),
        )?;
        batch.submit(gpu);
        Ok(out)
    }
}

#[inline]
pub fn grid_2d(threads: u32) -> (u32, u32) {
    let groups = threads.div_ceil(256).max(1);
    if groups <= 32768 {
        (groups, 1)
    } else {
        let gy = groups.div_ceil(32768);
        (32768, gy)
    }
}

pub struct ExecBatch<'a> {
    pub backend: &'a GpuBackend,
    pub enc: wgpu::CommandEncoder,
    pub keep_bufs: Vec<wgpu::Buffer>,
    pub keep_pooled: Vec<PooledBuffer>,
}

impl<'a> ExecBatch<'a> {
    pub fn new(backend: &'a GpuBackend, label: &str) -> Self {
        let enc = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        Self {
            backend,
            enc,
            keep_bufs: Vec::new(),
            keep_pooled: Vec::new(),
        }
    }

    pub fn dispatch_raw(
        &mut self,
        entry: &'static str,
        storage_bindings: &[(u32, &wgpu::Buffer)],
        uniform: Option<&UniformBlock>,
        workgroups: (u32, u32),
    ) -> Result<(), SpkError> {
        let cp = self.backend.pipeline(entry)?;
        let bgl = cp.get_bind_group_layout(0);
        let u_buf_opt = uniform.map(|ub| self.backend.pool.create_uniform(ub, entry));

        let mut entries = Vec::with_capacity(storage_bindings.len() + 1);
        for &(slot, buf) in storage_bindings {
            entries.push(wgpu::BindGroupEntry {
                binding: slot,
                resource: buf.as_entire_binding(),
            });
        }
        if let Some(ref u_buf) = u_buf_opt {
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: u_buf.as_entire_binding(),
            });
        }

        let bg = self
            .backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &bgl,
                entries: &entries,
            });
        {
            let mut pass = self.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(entry),
                timestamp_writes: None,
            });
            pass.set_pipeline(&cp);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups.0, workgroups.1, 1);
        }
        if let Some(u_buf) = u_buf_opt {
            self.keep_bufs.push(u_buf);
        }
        Ok(())
    }

    pub fn submit(self, gpu: &GpuContext) {
        gpu.queue.submit(std::iter::once(self.enc.finish()));
    }
}

// ---------------------------------------------------------------------------
// Separable FIR + Double-Float YvV IIR Blur Helper (`blur.cpp`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct BlurComponent {
    pub weight: [f64; 3],
    pub sigma: [f64; 3],
}

pub struct BlurMix<'a> {
    pub x: &'a ImagePlane,
    pub a: [f64; 3],
    pub b: [f64; 3],
}

pub fn exponential_components(
    decay: [f64; 3],
    weight: [f64; 3],
    n_gaussians: usize,
) -> Vec<BlurComponent> {
    let fit = exponential_gaussian_fit(n_gaussians);
    let mut out = Vec::with_capacity(fit.len());
    for (amp, ratio) in fit {
        out.push(BlurComponent {
            weight: [weight[0] * amp, weight[1] * amp, weight[2] * amp],
            sigma: [ratio * decay[0], ratio * decay[1], ratio * decay[2]],
        });
    }
    out
}

fn split_df(v: f64) -> (f32, f32) {
    let hi = v as f32;
    (hi, (v - (hi as f64)) as f32)
}

impl<'a> ExecBatch<'a> {
    pub fn affine3(
        &mut self,
        x: &ImagePlane,
        s: [f64; 3],
        t: [f64; 3],
    ) -> Result<ImagePlane, SpkError> {
        let out = self.backend.alloc_plane(x.h, x.w, x.c);
        self.affine3_into(x, s, t, &out)?;
        Ok(out)
    }

    pub fn affine3_into(
        &mut self,
        x: &ImagePlane,
        s: [f64; 3],
        t: [f64; 3],
        out: &ImagePlane,
    ) -> Result<(), SpkError> {
        let mut ub = UniformBlock::default();
        ub.set_u32(0, x.elements() as u32);
        ub.set_vec3_row(0, [s[0] as f32, s[1] as f32, s[2] as f32]);
        ub.set_vec3_row(1, [t[0] as f32, t[1] as f32, t[2] as f32]);
        self.dispatch_raw(
            "spk_affine3",
            &[(0, x.buf.buffer()), (4, out.buf.buffer())],
            Some(&ub),
            grid_2d(x.elements() as u32),
        )
    }

    pub fn lincomb3(
        &mut self,
        x: &ImagePlane,
        y: &ImagePlane,
        a: [f64; 3],
        b: [f64; 3],
    ) -> Result<ImagePlane, SpkError> {
        let out = self.backend.alloc_plane(x.h, x.w, x.c);
        let mut ub = UniformBlock::default();
        ub.set_u32(0, x.elements() as u32);
        ub.set_vec3_row(0, [a[0] as f32, a[1] as f32, a[2] as f32]);
        ub.set_vec3_row(1, [b[0] as f32, b[1] as f32, b[2] as f32]);
        self.dispatch_raw(
            "spk_lincomb3",
            &[
                (0, x.buf.buffer()),
                (1, y.buf.buffer()),
                (4, out.buf.buffer()),
            ],
            Some(&ub),
            grid_2d(x.elements() as u32),
        )?;
        Ok(out)
    }

    pub fn matmul3_transposed(
        &mut self,
        x: &ImagePlane,
        m_transposed: &[f32; 9],
    ) -> Result<ImagePlane, SpkError> {
        let out = self.backend.alloc_plane(x.h, x.w, x.c);
        let mut ub = UniformBlock::default();
        ub.set_u32(0, x.pixels());
        ub.set_mat3_rows(0, m_transposed);
        self.dispatch_raw(
            "spk_matmul3",
            &[(0, x.buf.buffer()), (4, out.buf.buffer())],
            Some(&ub),
            grid_2d(x.pixels()),
        )?;
        Ok(out)
    }

    pub fn blur_fir(
        &mut self,
        img: &ImagePlane,
        sigmas: [f64; 3],
        truncate: f64,
        active: [bool; 3],
        acc: Option<Option<&ImagePlane>>, // None = plain, Some(None) = zero acc (mode 2), Some(Some(p)) = mode 1
        weight: Option<[f64; 3]>,
        mix: Option<&BlurMix<'_>>,
    ) -> Result<ImagePlane, SpkError> {
        let mut kernels: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut radii = [0usize; 3];
        for c in 0..3 {
            if active[c] && sigmas[c] > 0.0 {
                let (r, k) = gaussian_kernel_1d(sigmas[c], truncate);
                radii[c] = r;
                kernels[c] = k;
            } else {
                radii[c] = 0;
                kernels[c] = vec![1.0];
            }
        }
        let r_max = radii[0].max(radii[1]).max(radii[2]);
        if r_max == 0 && active[0] && active[1] && active[2] && acc.is_none() && mix.is_none() {
            return Ok(img.clone());
        }
        let span = 2 * r_max + 1;
        let mut table = vec![0.0f32; 3 * span];
        for c in 0..3 {
            let r = radii[c];
            for (i, &kv) in kernels[c].iter().enumerate() {
                table[c * span + (r_max - r + i)] = kv as f32;
            }
        }
        let w_buf = self.backend.pool.create_temp_storage(&table, "spk-fir-w");
        let wt = weight.unwrap_or([1.0, 1.0, 1.0]);
        let wtf = [wt[0] as f32, wt[1] as f32, wt[2] as f32];

        let tmp = self.backend.alloc_plane(img.h, img.w, 3);
        let out = self.backend.alloc_plane(img.h, img.w, 3);
        let acc_mode = match acc {
            None => 0u32,
            Some(None) => 2u32,
            Some(Some(_)) => 1u32,
        };
        let acc_buf = match acc {
            Some(Some(p)) => p.buf.buffer(),
            _ => self.backend.dummy_f32.buffer(),
        };

        let mut ub_v = UniformBlock::default();
        ub_v.set_u32_slice(0, &[img.h, img.w, r_max as u32, 0, 0, 0]);
        ub_v.set_vec3_row(0, wtf);
        self.dispatch_raw(
            "spk_sep_fir_acc",
            &[
                (0, img.buf.buffer()),
                (1, &w_buf),
                (2, self.backend.dummy_f32.buffer()),
                (4, tmp.buf.buffer()),
            ],
            Some(&ub_v),
            grid_2d(img.pixels()),
        )?;

        let mut ub_h = UniformBlock::default();
        ub_h.set_u32_slice(0, &[img.h, img.w, r_max as u32, 1, acc_mode, 0]);
        ub_h.set_vec3_row(0, wtf);
        if let Some(m) = mix {
            ub_h.set_vec3_row(1, [m.a[0] as f32, m.a[1] as f32, m.a[2] as f32]);
            ub_h.set_vec3_row(2, [m.b[0] as f32, m.b[1] as f32, m.b[2] as f32]);
            self.dispatch_raw(
                "spk_sep_fir_fin",
                &[
                    (0, tmp.buf.buffer()),
                    (1, &w_buf),
                    (2, acc_buf),
                    (3, m.x.buf.buffer()),
                    (4, out.buf.buffer()),
                ],
                Some(&ub_h),
                grid_2d(img.pixels()),
            )?;
        } else {
            self.dispatch_raw(
                "spk_sep_fir_acc",
                &[
                    (0, tmp.buf.buffer()),
                    (1, &w_buf),
                    (2, acc_buf),
                    (4, out.buf.buffer()),
                ],
                Some(&ub_h),
                grid_2d(img.pixels()),
            )?;
        }
        self.keep_bufs.push(w_buf);
        self.keep_pooled.push(tmp.buf);
        Ok(out)
    }

    pub fn blur_iir(
        &mut self,
        img: &ImagePlane,
        sigmas: [f64; 3],
        active: [bool; 3],
        acc: Option<Option<&ImagePlane>>,
        weight: Option<[f64; 3]>,
        mix: Option<&BlurMix<'_>>,
    ) -> Result<ImagePlane, SpkError> {
        let mut coef = [0.0f32; 24];
        let mut act = [0u32; 3];
        let mut any = false;
        for c in 0..3 {
            if !(active[c] && sigmas[c] > 0.0) {
                continue;
            }
            let b = yvliet_weights(sigmas[c]).coeffs4();
            for j in 0..4 {
                let (hi, lo) = split_df(b[j]);
                coef[8 * c + 2 * j] = hi;
                coef[8 * c + 2 * j + 1] = lo;
            }
            act[c] = 1;
            any = true;
        }
        if !any && acc.is_none() && mix.is_none() {
            return Ok(img.clone());
        }
        let wt = weight.unwrap_or([1.0, 1.0, 1.0]);
        let wtf = [wt[0] as f32, wt[1] as f32, wt[2] as f32];
        let acc_mode = match acc {
            None => 0u32,
            Some(None) => 2u32,
            Some(Some(_)) => 1u32,
        };
        let acc_buf = match acc {
            Some(Some(p)) => p.buf.buffer(),
            _ => self.backend.dummy_f32.buffer(),
        };

        // Pass 1 (horizontal `axis = 1`): `img -> tmp` (distinct buffers!)
        let tmp = self.backend.alloc_plane(img.h, img.w, 3);
        let out = self.backend.alloc_plane(img.h, img.w, 3);

        let mut ub_h = UniformBlock::default();
        ub_h.set_u32_slice(
            0,
            &[
                img.h,
                img.w,
                0,
                1,
                act[0],
                act[1],
                act[2],
                self.backend.use_dekker(),
            ],
        );
        ub_h.set_f32_slice(0, &coef);
        ub_h.set_vec3_row(6, wtf);
        self.dispatch_raw(
            "spk_iir_df_acc",
            &[
                (0, img.buf.buffer()),
                (1, self.backend.dummy_f32.buffer()),
                (4, tmp.buf.buffer()),
            ],
            Some(&ub_h),
            grid_2d(img.h * 3),
        )?;

        // Pass 2 (vertical `axis = 0`): `tmp -> out` (distinct buffers!)
        let mut ub_v = ub_h;
        ub_v.set_u32(2, acc_mode);
        ub_v.set_u32(3, 0);
        if let Some(m) = mix {
            ub_v.set_vec3_row(7, [m.a[0] as f32, m.a[1] as f32, m.a[2] as f32]);
            ub_v.set_vec3_row(8, [m.b[0] as f32, m.b[1] as f32, m.b[2] as f32]);
            self.dispatch_raw(
                "spk_iir_df_fin",
                &[
                    (0, tmp.buf.buffer()),
                    (1, acc_buf),
                    (2, m.x.buf.buffer()),
                    (4, out.buf.buffer()),
                ],
                Some(&ub_v),
                grid_2d(img.w * 3),
            )?;
        } else {
            self.dispatch_raw(
                "spk_iir_df_acc",
                &[(0, tmp.buf.buffer()), (1, acc_buf), (4, out.buf.buffer())],
                Some(&ub_v),
                grid_2d(img.w * 3),
            )?;
        }
        self.keep_pooled.push(tmp.buf);
        Ok(out)
    }

    pub fn blur_gaussian(
        &mut self,
        img: &ImagePlane,
        sigma: [f64; 3],
        truncate: f64,
        acc: Option<Option<&ImagePlane>>,
        weight: Option<[f64; 3]>,
        mix: Option<&BlurMix<'_>>,
    ) -> Result<ImagePlane, SpkError> {
        let mut use_fir = [false; 3];
        let mut use_iir = [false; 3];
        let mut any_fir = false;
        let mut any_iir = false;
        for c in 0..3 {
            use_fir[c] = sigma[c] > 0.0 && sigma[c] < SMALL_SIGMA_MAX;
            use_iir[c] = sigma[c] >= SMALL_SIGMA_MAX;
            any_fir |= use_fir[c];
            any_iir |= use_iir[c];
        }
        let fold = mix.is_some() && (any_fir != any_iir);
        if let Some(m) = mix {
            if !fold {
                let blurred = self.blur_gaussian(img, sigma, truncate, acc, weight, None)?;
                return self.lincomb3(m.x, &blurred, m.a, m.b);
            }
        }
        if acc.is_none() {
            let mut cur = img.clone();
            if any_fir {
                cur = self.blur_fir(
                    &cur,
                    sigma,
                    truncate,
                    use_fir,
                    None,
                    None,
                    if fold { mix } else { None },
                )?;
            }
            if any_iir {
                cur = self.blur_iir(
                    &cur,
                    sigma,
                    use_iir,
                    None,
                    None,
                    if fold { mix } else { None },
                )?;
            }
            return Ok(cur);
        }
        if !any_iir {
            return self.blur_fir(
                img,
                sigma,
                truncate,
                use_fir,
                acc,
                weight,
                if fold { mix } else { None },
            );
        }
        if !any_fir {
            return self.blur_iir(
                img,
                sigma,
                use_iir,
                acc,
                weight,
                if fold { mix } else { None },
            );
        }
        let blurred = self.blur_gaussian(img, sigma, truncate, None, None, None)?;
        let wt = weight.unwrap_or([1.0, 1.0, 1.0]);
        match acc {
            Some(Some(acc_plane)) => self.lincomb3(acc_plane, &blurred, [1.0; 3], wt),
            _ => self.lincomb3(&blurred, &blurred, [0.0; 3], wt),
        }
    }

    pub fn blur_mixture(
        &mut self,
        img: &ImagePlane,
        components: &[BlurComponent],
        truncate: f64,
        mix: Option<&BlurMix<'_>>,
    ) -> Result<ImagePlane, SpkError> {
        if components.is_empty() {
            return Err(SpkError::InvalidParam("blur mixture with no components".into()));
        }
        let mut acc_opt: Option<ImagePlane> = None;
        for (idx, comp) in components.iter().enumerate() {
            let fin = if idx + 1 == components.len() {
                mix
            } else {
                None
            };
            let identity = comp.sigma[0] <= 0.0 && comp.sigma[1] <= 0.0 && comp.sigma[2] <= 0.0;
            if acc_opt.is_none() {
                if identity {
                    let mut cur = self.lincomb3(img, img, [0.0; 3], comp.weight)?;
                    if let Some(m) = fin {
                        cur = self.lincomb3(m.x, &cur, m.a, m.b)?;
                    }
                    acc_opt = Some(cur);
                } else {
                    let cur = self.blur_gaussian(
                        img,
                        comp.sigma,
                        truncate,
                        Some(None),
                        Some(comp.weight),
                        fin,
                    )?;
                    acc_opt = Some(cur);
                }
            } else {
                let prev = acc_opt.take().unwrap();
                let next = self.blur_gaussian(
                    img,
                    comp.sigma,
                    truncate,
                    Some(Some(&prev)),
                    Some(comp.weight),
                    fin,
                )?;
                self.keep_pooled.push(prev.buf);
                acc_opt = Some(next);
            }
        }
        Ok(acc_opt.unwrap())
    }
}

// ---------------------------------------------------------------------------
// Packed Table Builders & Spectral Row Pruning (`pipeline.cpp::spectral_rows`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SpectralRowsHost {
    n: u32,
    chd: Vec<f32>,
    base: Vec<f32>,
    ixs: Vec<f32>,
}

impl SpectralRowsHost {
    fn from_constants(sc: &SpectralConstants) -> Self {
        let mut chd = Vec::with_capacity(NUM_WAVELENGTHS * 3);
        let mut base = Vec::with_capacity(NUM_WAVELENGTHS);
        let mut ixs = Vec::with_capacity(NUM_WAVELENGTHS * 3);
        for l in 0..sc.base_density.len() {
            let cf = [
                sc.channel_density[3 * l] as f32,
                sc.channel_density[3 * l + 1] as f32,
                sc.channel_density[3 * l + 2] as f32,
            ];
            let wf = [
                sc.illum_x_sens[3 * l] as f32,
                sc.illum_x_sens[3 * l + 1] as f32,
                sc.illum_x_sens[3 * l + 2] as f32,
            ];
            let bf = sc.base_density[l] as f32;
            if cf == [0.0; 3] && bf == 0.0 && wf == [0.0; 3] {
                continue;
            }
            chd.extend_from_slice(&cf);
            base.push(bf);
            ixs.extend_from_slice(&wf);
        }
        if base.is_empty() {
            chd = vec![0.0; 3];
            base = vec![0.0; 1];
            ixs = vec![0.0; 3];
        }
        Self {
            n: base.len() as u32,
            chd,
            base,
            ixs,
        }
    }

    fn pack_with_offsets(&self, dst: &mut Vec<f32>) -> (u32, u32, u32) {
        let c_off = dst.len() as u32;
        dst.extend_from_slice(&self.chd);
        let b_off = dst.len() as u32;
        dst.extend_from_slice(&self.base);
        let i_off = dst.len() as u32;
        dst.extend_from_slice(&self.ixs);
        (c_off, b_off, i_off)
    }
}

fn pack_interp_f32(t: &InterpTables, dst: &mut Vec<f32>) -> (u32, u32, u32) {
    let xa_off = dst.len() as u32;
    dst.extend(t.x.iter().map(|&v| v as f32));
    let inv_off = dst.len() as u32;
    dst.extend(t.inv.iter().map(|&v| v as f32));
    let y_off = dst.len() as u32;
    dst.extend(t.y.iter().map(|&v| v as f32));
    (xa_off, inv_off, y_off)
}

pub fn geometry_constants(
    g: &GeometryParams,
    in_h: u32,
    in_w: u32,
) -> ([f32; 16], [u32; 6]) {
    let turns = g.quarter_turns.rem_euclid(4) as u32;
    let mut oh = ((g.crop_h * (in_h as f64)).round() as u32).max(1);
    let mut ow = ((g.crop_w * (in_w as f64)).round() as u32).max(1);
    if turns % 2 == 1 {
        std::mem::swap(&mut oh, &mut ow);
    }
    let cw = if turns % 2 == 0 { ow } else { oh };
    let ch = if turns % 2 == 0 { oh } else { ow };
    let a = g.rotation_deg.to_radians();
    let vals = [
        g.crop_w * (in_w as f64) / (cw as f64),
        g.crop_h * (in_h as f64) / (ch as f64),
        g.crop_w * (in_w as f64) / 2.0,
        g.crop_h * (in_h as f64) / 2.0,
        (g.crop_x + g.crop_w / 2.0) * (in_w as f64) - 0.5,
        (g.crop_y + g.crop_h / 2.0) * (in_h as f64) - 0.5,
        a.cos(),
        a.sin(),
    ];
    let mut consts = [0.0f32; 16];
    for i in 0..8 {
        let (hi, lo) = split_df(vals[i]);
        consts[2 * i] = hi;
        consts[2 * i + 1] = lo;
    }
    let flips = u32::from(g.flip_h) | (u32::from(g.flip_v) << 1);
    (consts, [in_h, in_w, oh, ow, turns, flips])
}

// ---------------------------------------------------------------------------
// Built Darkroom Pipeline (`Pipeline::build`, `run_film`, `run_print`)
// ---------------------------------------------------------------------------

pub struct BuiltPipeline {
    pub params: Params,
    pub reference_optical: bool,
    pub input_cctf_mode: u32,
    pub output_cctf_mode: u32,

    pub film_sensitivity: Vec<f64>,
    pub film_sensitivity_edge: Vec<f64>,
    pub tc_lut_host: Arc<Vec<f64>>,
    pub tc_lut_side: usize,
    pub tc_lut_buf: PooledBuffer,
    pub tc_b_host: Mat3,
    pub tc_b_row_f32: [f32; 9],
    pub rgb_to_xyz_ae: Mat3,

    pub scan_hdr: ScanHdrModel,
    pub film_curve_k: u32,
    pub film_curve_buf: PooledBuffer,
    pub film_curve_offs: (u32, u32, u32),

    pub coupler_curve_buf: Option<PooledBuffer>,
    pub coupler_curve_offs: (u32, u32, u32),
    pub coupler_matrix_f32: [f32; 9],
    pub coupler_dmax_f32: [f32; 3],

    pub grain_tables_buf: Option<PooledBuffer>,
    pub grain_offs: (u32, u32, u32),
    pub grain_streams: [u32; 9],

    pub di_active: bool,
    pub minilab_active: bool,
    pub minilab_side: u32,
    pub minilab_lo: [f32; 3],
    pub minilab_inv: [f32; 3],
    pub minilab_lut_buf: Option<PooledBuffer>,
    pub di_consts: DiConstants,
    di_rows_host: SpectralRowsHost,
    pub di_spectral_buf: Option<PooledBuffer>,
    pub di_spectral_offs: (u32, u32, u32),
    pub di_curve_buf: Option<PooledBuffer>,
    pub di_curve_offs: (u32, u32, u32),

    print_curve_host: InterpTables,
    pub print_curve_k: u32,
    pub print_curve_buf: Option<PooledBuffer>,
    pub print_curve_offs: (u32, u32, u32),
    base_print_constants: Option<PrintConstants>,

    scan_sc_host: SpectralConstants,
    scan_rows_host: SpectralRowsHost,
    pub scan_spectral_buf: PooledBuffer,
    pub scan_spectral_offs: (u32, u32, u32),
    pub scan_hdr_table_f32: [f32; 6],
    pub scan_hdr_scale_f32: [f32; 9],
    pub glare_illuminant_f32: [f32; 3],
    pub xyz_to_rgb_transposed: [f32; 9],
    pub output_matrix_transposed: [f32; 9],

    pub negative_hue_active: bool,
    pub negative_hue: NegativeHue,
    pub negative_hue_buf: Option<PooledBuffer>,
    pub negative_hue_offs: (u32, u32, u32),

    pub edr_params_f32: [f32; 8],
    pub edr_lut_buf: Option<PooledBuffer>,

    pub cam16_active: bool,
    pub cam16_lightness: bool,
    pub cam16_nl: u32,
    pub cam16_nh: u32,
    pub cam16_m2x_row: [f32; 9],
    pub cam16_m2r_row: [f32; 9],
    pub cam16_k_f32: [f32; 22],
    pub cam16_cmax_buf: Option<PooledBuffer>,

    pub oklch_active: bool,
    pub oklch_lc_mode: u32,
    pub oklch_nl: u32,
    pub oklch_nh: u32,
    pub oklch_m2x_row: [f32; 9],
    pub oklch_m2r_row: [f32; 9],
    pub oklch_m2_inv_row: [f32; 9],
    pub oklch_m1_inv_row: [f32; 9],
    pub oklch_k_f32: [f32; 10],
    pub oklch_cmax_buf: Option<PooledBuffer>,

    pub bw_active: bool,
    pub black_level_lin: f64,
    pub white_level_lin: f64,

    // Mutable runtime state across film/print calls:
    pub source_long_edge: u32,
    pub frame_long_edge: u32,
    pub pixel_size_um: f64,
    pub geometry_in_h: u32,
    pub geometry_in_w: u32,
    pub overscan_layout: OverscanLayout,
    pub rng_state: u64,
    pub last_ae_ev: Option<f64>,
}

impl BuiltPipeline {
    pub fn build(
        backend: &GpuBackend,
        _locator: &AssetLocator,
        blob: &SpkrBlob,
        colour: &Colour,
        cache: &SetupCache,
        params: Params,
        reference_optical: bool,
    ) -> Result<Self, SpkError> {
        let sl = &params.camera.scene_latitude;
        if sl.active
            && sl.highlight_room > 0.0
            && sl.shadow_room > 0.0
            && !(sl.shadow_knee < sl.highlight_knee)
        {
            return Err(SpkError::InvalidParam(
                "scene latitude: shadow knee must lie below highlight knee".into(),
            ));
        }
        if params.enlarger.diffusion_filter.active {
            return Err(SpkError::InvalidParam(
                "enlarger diffusion filter is not supported".into(),
            ));
        }
        if params.camera.diffusion_filter.active {
            build_diffusion_psf(&params.camera.diffusion_filter)?;
        }
        if !colour.has_colourspace(&params.io.input_color_space) {
            return Err(SpkError::InvalidParam(format!(
                "unknown input colour space '{}'",
                params.io.input_color_space
            )));
        }
        if !colour.known_cctf(&params.io.output_color_space)
            || !colour.has_colourspace(&params.io.output_color_space)
        {
            return Err(SpkError::InvalidParam(format!(
                "unknown output colour space '{}'",
                params.io.output_color_space
            )));
        }

        let input_cctf_mode = cctf_mode_for(&params.io.input_color_space).unwrap_or(0);
        let output_cctf_mode = cctf_mode_for(&params.io.output_color_space).unwrap_or(0);

        let sens = film_sensitivity(
            colour,
            blob,
            &params.film,
            &params.camera.filter,
            params.camera.filter_uv,
            params.camera.filter_ir,
        )?;
        let sens_edge = film_sensitivity(
            colour,
            blob,
            &params.film,
            "",
            params.camera.filter_uv,
            params.camera.filter_ir,
        )?;

        let cached_tc = cache.tc_lut(
            colour,
            blob,
            &params.film,
            &params.camera.filter,
            params.camera.filter_uv,
            params.camera.filter_ir,
            &params.settings.hanatos,
            &params.io.input_gamut_compress,
            &sens,
        )?;
        let tc_lut_host = cached_tc.lut_f64;
        let tc_lut_side = cached_tc.side;
        let tc_lut_buf = backend.pool.upload_f32(&cached_tc.lut_f32, "spk-tc-lut");
        let tc_b_host = tc_b_matrix(
            colour,
            blob,
            &params.io.input_color_space,
            &params.film.info.reference_illuminant,
        )?;
        let tc_b_row_f32 = tc_b_host.to_row_major_f32();
        let rgb_to_xyz_ae =
            colour.matrix_rgb_to_xyz(&params.io.input_color_space, None, "CAT02")?;

        // Slide HDR scan (`scan_hdr`):
        let mut scan_hdr = ScanHdrModel::default();
        if params.io.scan_film
            && params.film.info.is_positive()
            && (params.io.scan_hdr_stretch || params.io.scan_hdr_headroom > 1.0)
        {
            let illum = standard_illuminant(colour, blob, &params.film.info.viewing_illuminant)?;
            let cmfs = colour.cmfs_1931_2deg();
            let mut norm = 0.0;
            for i in 0..illum.len() {
                norm += illum[i] * cmfs[3 * i + 1];
            }
            let sc_slide = prepare_spectral_constants(
                &params.film.data.channel_density,
                &params.film.data.base_density,
                &illum,
                cmfs,
                norm,
            );
            scan_hdr = build_scan_hdr(
                &params.film.data.log_exposure,
                &params.film.normalized_curves,
                &sc_slide,
                params.io.scan_hdr_stretch,
                params.io.scan_hdr_headroom,
                params.io.scan_hdr_output_scale,
            )?;
        }
        let film_curves_src = if scan_hdr.active {
            &scan_hdr.develop
        } else {
            &params.film.normalized_curves
        };

        let k_film = params.film.data.n_exposure;
        let gamma = [params.film_render.density_curve_gamma; 3];
        let film_t = build_interp_tables(&params.film.data.log_exposure, gamma, film_curves_src);
        let mut film_curve_vec = Vec::new();
        let film_curve_offs = pack_interp_f32(&film_t, &mut film_curve_vec);
        let film_curve_buf = backend
            .pool
            .upload_f32(&film_curve_vec, "spk-film-curves");

        // DIR couplers:
        let mut coupler_curve_buf = None;
        let mut coupler_curve_offs = (0, 0, 0);
        let mut coupler_matrix_f32 = [0.0f32; 9];
        let coupler_dmax_f32 = [
            params.film.density_max[0] as f32,
            params.film.density_max[1] as f32,
            params.film.density_max[2] as f32,
        ];
        if params.film_render.dir_couplers.active {
            let m_dir = dir_couplers_matrix(&params.film_render.dir_couplers);
            coupler_matrix_f32 = Mat3::from_row_major_slice(&m_dir).to_row_major_f32();
            let curves0 = density_curves_before_dir_couplers(
                film_curves_src,
                &params.film.data.log_exposure,
                &m_dir,
                params.film.info.is_positive(),
            );
            let ct = build_interp_tables(&params.film.data.log_exposure, gamma, &curves0);
            let mut c_vec = Vec::new();
            coupler_curve_offs = pack_interp_f32(&ct, &mut c_vec);
            coupler_curve_buf = Some(backend.pool.upload_f32(&c_vec, "spk-coupler-curves"));
        }

        // Grain sub-layer tables:
        let mut grain_tables_buf = None;
        let mut grain_offs = (0, 0, 0);
        let mut grain_streams = [0u32; 9];
        for ch in 0..3u32 {
            for sl_i in 0..3u32 {
                grain_streams[(ch * 3 + sl_i) as usize] = ch + sl_i * 10;
            }
        }
        if params.film_render.grain.active && params.film_render.grain.sublayers_active {
            if params.film.data.density_curves_layers.is_empty() {
                return Err(SpkError::Asset(format!(
                    "film '{}' missing density_curves_layers",
                    params.film.info.stock
                )));
            }
            let mut axis = params.film.normalized_curves.clone();
            if params.film.info.is_positive() {
                for v in &mut axis {
                    *v = -*v;
                }
            }
            let mut inv = vec![0.0; (k_film - 1) * 3];
            for i in 0..(k_film - 1) {
                for c in 0..3 {
                    let dx = axis[3 * (i + 1) + c] - axis[3 * i + c];
                    inv[3 * i + c] = if dx != 0.0 { 1.0 / dx } else { 0.0 };
                }
            }
            let mut ylay = vec![0.0; k_film * 9];
            for i in 0..k_film {
                for sl_i in 0..3 {
                    for ch in 0..3 {
                        ylay[i * 9 + ch * 3 + sl_i] =
                            params.film.data.density_curves_layers[i * 9 + sl_i * 3 + ch];
                    }
                }
            }
            let mut g_vec = Vec::with_capacity(axis.len() + inv.len() + ylay.len());
            let xa_o = 0u32;
            g_vec.extend(axis.iter().map(|&v| v as f32));
            let inv_o = g_vec.len() as u32;
            g_vec.extend(inv.iter().map(|&v| v as f32));
            let yl_o = g_vec.len() as u32;
            g_vec.extend(ylay.iter().map(|&v| v as f32));
            grain_offs = (xa_o, inv_o, yl_o);
            grain_tables_buf = Some(backend.pool.upload_f32(&g_vec, "spk-grain-tables"));
        }

        // Branch A (DI) & Branch B (Minilab):
        let env_ref_opt = reference_optical
            || std::env::var("SPK_V2_REFERENCE_OPTICAL")
                .map(|v| !v.is_empty() && v != "0")
                .unwrap_or(false);
        let di_active = params.io.digital_intermediate
            && !params.io.scan_film
            && !params.film.info.is_positive();
        let mut minilab_active = false;
        let mut minilab_side = 0u32;
        let mut minilab_lo = [0.0f32; 3];
        let mut minilab_inv = [0.0f32; 3];
        let mut minilab_lut_buf = None;

        if !env_ref_opt
            && !di_active
            && !params.io.scan_film
            && !params.film.info.is_positive()
            && params.film.info.channel_model != "monochrome"
        {
            if let Some(table) = cache.minilab(
                &params.film.info.stock,
                &params.print.info.stock,
                &params.io.output_color_space,
            )? {
                minilab_side = table.side;
                minilab_lo = table.lo;
                minilab_inv = table.inv_span;
                minilab_lut_buf = Some(backend.pool.upload_f32(&table.values, "spk-minilab-lut"));
                minilab_active = true;
            }
        }

        let mut di_consts = DiConstants::default();
        let mut di_rows_host = SpectralRowsHost {
            n: 1,
            chd: vec![0.0; 3],
            base: vec![0.0; 1],
            ixs: vec![0.0; 3],
        };
        let mut di_spectral_buf = None;
        let mut di_spectral_offs = (0, 0, 0);
        let mut di_curve_buf = None;
        let mut di_curve_offs = (0, 0, 0);
        if di_active || minilab_active {
            di_consts = di_constants(
                colour,
                blob,
                &params,
                &tc_lut_host,
                tc_lut_side,
                tc_b_host,
                &sens,
                minilab_active && !di_active,
            )?;
            let zero_base = vec![0.0; NUM_WAVELENGTHS];
            let di_sc = SpectralConstants {
                channel_density: di_consts.chd.clone(),
                base_density: zero_base,
                illum_x_sens: di_consts.ixs.clone(),
            };
            di_rows_host = SpectralRowsHost::from_constants(&di_sc);
            let mut ds_vec = Vec::new();
            di_spectral_offs = di_rows_host.pack_with_offsets(&mut ds_vec);
            di_spectral_buf = Some(backend.pool.upload_f32(&ds_vec, "spk-di-spectral"));

            let mut dc_vec = Vec::new();
            di_curve_offs = pack_interp_f32(&di_consts.curve, &mut dc_vec);
            di_curve_buf = Some(backend.pool.upload_f32(&dc_vec, "spk-di-curve"));
        }

        // Paper print curves & cached rest-state `PrintConstants`:
        let mut print_curves_morphed = Vec::new();
        let mut print_curve_host = InterpTables::default();
        let mut print_curve_k = 0u32;
        let mut print_curve_buf = None;
        let mut print_curve_offs = (0, 0, 0);
        let mut base_print_constants = None;
        if !params.io.scan_film && !di_active {
            print_curves_morphed = print_curves_morph(
                &params.print.data.log_exposure,
                &params.print.data.model,
                &params.print_render.density_curves_morph,
                params.print.info.is_positive(),
            )?;
            print_curve_host = build_interp_tables(
                &params.print.data.log_exposure,
                [1.0; 3],
                &print_curves_morphed,
            );
            print_curve_k = print_curve_host.k as u32;
            let mut pc_vec = Vec::new();
            print_curve_offs = pack_interp_f32(&print_curve_host, &mut pc_vec);
            print_curve_buf = Some(backend.pool.upload_f32(&pc_vec, "spk-print-curves"));

            let mut rest = params.clone();
            rest.enlarger.print_exposure = 1.0;
            rest.enlarger.y_filter_shift = 0.0;
            rest.enlarger.m_filter_shift = 0.0;
            rest.enlarger.preflash_exposure = 0.0;
            base_print_constants = Some(print_constants(
                colour,
                blob,
                &rest,
                &tc_lut_host,
                tc_lut_side,
            )?);
        }

        // Scanner spectral constants & NegativeHue:
        let scanned_prof = if params.io.scan_film {
            &params.film
        } else {
            &params.print
        };
        let scan_illum =
            standard_illuminant(colour, blob, &scanned_prof.info.viewing_illuminant)?;
        let cmfs = colour.cmfs_1931_2deg();
        let mut scan_norm = 0.0;
        for i in 0..scan_illum.len() {
            scan_norm += scan_illum[i] * cmfs[3 * i + 1];
        }
        let scan_sc_host = prepare_spectral_constants(
            &scanned_prof.data.channel_density,
            &scanned_prof.data.base_density,
            &scan_illum,
            cmfs,
            scan_norm,
        );
        let scan_rows_host = SpectralRowsHost::from_constants(&scan_sc_host);
        let mut ss_vec = Vec::new();
        let scan_spectral_offs = scan_rows_host.pack_with_offsets(&mut ss_vec);
        let scan_spectral_buf = backend.pool.upload_f32(&ss_vec, "spk-scan-spectral");

        let mut scan_hdr_table_f32 = [0.0f32; 6];
        let mut scan_hdr_scale_f32 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        if scan_hdr.active {
            scan_hdr_table_f32 = scan_hdr.scan_table_f32();
            let ks = scan_hdr.output_scale as f32;
            scan_hdr_scale_f32 = [ks, 0.0, 0.0, 0.0, ks, 0.0, 0.0, 0.0, ks];
        }

        let mut illum_xyz = [0.0; 3];
        for i in 0..scan_illum.len() {
            for c in 0..3 {
                illum_xyz[c] += scan_illum[i] * cmfs[3 * i + c];
            }
        }
        for v in &mut illum_xyz {
            *v /= scan_norm;
        }
        let glare_illuminant_f32 = [
            illum_xyz[0] as f32,
            illum_xyz[1] as f32,
            illum_xyz[2] as f32,
        ];
        let illum_xy = Colour::xyz_to_xy(illum_xyz);
        let xyz_to_rgb =
            colour.matrix_xyz_to_rgb(&params.io.output_color_space, Some(illum_xy), "CAT02")?;
        let xyz_to_rgb_transposed = xyz_to_rgb.to_transposed_f32();

        let out_mat = colour.matrix_rgb_to_rgb(
            &params.io.output_color_space,
            &params.io.output_color_space,
            "",
        )?;
        let output_matrix_transposed = out_mat.to_transposed_f32();

        let mut negative_hue_active = false;
        let mut negative_hue = NegativeHue::default();
        let mut negative_hue_buf = None;
        let mut negative_hue_offs = (0, 0, 0);
        if !env_ref_opt
            && !minilab_active
            && !di_active
            && !params.io.scan_film
            && !params.film.info.is_positive()
            && !params.print.info.is_positive()
            && params.film.info.channel_model == "color"
            && params.print.info.channel_model == "color"
        {
            if let Ok(nh) = negative_hue_constants(
                colour,
                blob,
                &params,
                &tc_lut_host,
                tc_lut_side,
                tc_b_host,
                &scan_sc_host,
                illum_xy,
                &print_curves_morphed,
            ) {
                let mut nh_vec =
                    Vec::with_capacity(nh.layers.len() + nh.gamut.len() + nh.map.len());
                let l_off = 0u32;
                nh_vec.extend(nh.layers.iter().map(|&v| v as f32));
                let g_off = nh_vec.len() as u32;
                nh_vec.extend(nh.gamut.iter().map(|&v| v as f32));
                let m_off = nh_vec.len() as u32;
                nh_vec.extend(nh.map.iter().map(|&v| v as f32));
                negative_hue_offs = (l_off, g_off, m_off);
                negative_hue_buf = Some(backend.pool.upload_f32(&nh_vec, "spk-neg-hue"));
                negative_hue = nh;
                negative_hue_active = true;
            }
        }

        // EDR:
        let mut edr_params_f32 = [0.0f32; 8];
        let mut edr_lut_buf = None;
        if params.print_render.edr_enabled && !params.io.scan_film && !di_active {
            let edr = &params.print.data.edr_tone_map;
            if !edr.valid() {
                return Err(SpkError::InvalidParam(format!(
                    "print profile '{}' has no calibrated EDR tone map",
                    params.print.info.stock
                )));
            }
            let m_y = colour.matrix_rgb_to_xyz(&params.io.output_color_space, None, "CAT02")?;
            let span = edr.domain_log2_y[1] - edr.domain_log2_y[0];
            edr_params_f32 = [
                m_y.m[1][0] as f32,
                m_y.m[1][1] as f32,
                m_y.m[1][2] as f32,
                edr.domain_log2_y[0] as f32,
                (1.0 / span) as f32,
                edr.toe_y as f32,
                edr.shoulder_y as f32,
                edr.target_log2_y.len() as f32,
            ];
            edr_lut_buf = Some(
                backend
                    .pool
                    .upload_f64_as_f32(&edr.target_log2_y, "spk-edr-lut"),
            );
        }

        // Output gamut compression (`cam16ucs` or `oklch`):
        let og = &params.io.output_gamut_compress;
        let mut cam16_active = false;
        let mut cam16_lightness = false;
        let mut cam16_nl = 0u32;
        let mut cam16_nh = 0u32;
        let mut cam16_m2x_row = [0.0f32; 9];
        let mut cam16_m2r_row = [0.0f32; 9];
        let mut cam16_k_f32 = [0.0f32; 22];
        let mut cam16_cmax_buf = None;

        let mut oklch_active = false;
        let mut oklch_lc_mode = 0u32;
        let mut oklch_nl = 0u32;
        let mut oklch_nh = 0u32;
        let mut oklch_m2x_row = [0.0f32; 9];
        let mut oklch_m2r_row = [0.0f32; 9];
        let mut oklch_m2_inv_row = [0.0f32; 9];
        let mut oklch_m1_inv_row = [0.0f32; 9];
        let mut oklch_k_f32 = [0.0f32; 10];
        let mut oklch_cmax_buf = None;

        if og.algorithm != "off" {
            if og.algorithm == "cam16ucs" {
                let cam16: Arc<Cam16Setup> = cache.cam16(colour, &params.io.output_color_space)?;
                cam16_active = true;
                cam16_lightness =
                    og.lightness_compression_active && !(scan_hdr.active && !scan_hdr.stretch);
                cam16_nl = cam16.l_grid.len() as u32;
                cam16_nh = cam16.h_grid.len() as u32;
                cam16_m2x_row = cam16.m_to_xyz.to_row_major_f32();
                cam16_m2r_row = cam16.m_to_rgb.to_row_major_f32();
                let k_d = [
                    cam16.f_l,
                    cam16.n_bb,
                    cam16.n_cb,
                    cam16.n,
                    cam16.z,
                    cam16.a_w,
                    cam16.c,
                    cam16.n_c,
                    cam16.l_grid[0],
                    *cam16.l_grid.last().unwrap(),
                    cam16.h_grid[0],
                    cam16.h_grid[1] - cam16.h_grid[0],
                    og.knee[0],
                    og.knee[1],
                    og.knee[2],
                    if og.lightness_compression_active {
                        og.lightness_compression[0]
                    } else {
                        0.0
                    },
                    if og.lightness_compression_active {
                        og.lightness_compression[1]
                    } else {
                        1.0
                    },
                    if og.lightness_compression_active {
                        og.lightness_compression[2]
                    } else {
                        1.0
                    },
                    cam16.white_jp,
                    cam16.d_rgb[0],
                    cam16.d_rgb[1],
                    cam16.d_rgb[2],
                ];
                for (i, &v) in k_d.iter().enumerate() {
                    cam16_k_f32[i] = v as f32;
                }
                cam16_cmax_buf = Some(backend.pool.upload_f32(&cam16.c_max_f32(), "spk-cam16-cmax"));
            } else if og.algorithm == "oklch" {
                let oklch: Arc<OklchSetup> = cache.oklch(colour, &params.io.output_color_space)?;
                oklch_active = true;
                let lc_on =
                    og.lightness_compression_active && !(scan_hdr.active && !scan_hdr.stretch);
                oklch_lc_mode = if !lc_on {
                    0
                } else if og.two_sided_lightness_knee {
                    2
                } else {
                    1
                };
                oklch_nl = oklch.l_grid.len() as u32;
                oklch_nh = oklch.h_grid.len() as u32;
                oklch_m2x_row = oklch.m_to_xyz.to_row_major_f32();
                oklch_m2r_row = oklch.m_to_rgb.to_row_major_f32();
                oklch_m2_inv_row = oklch.ok_m2_inv.to_row_major_f32();
                oklch_m1_inv_row = oklch.ok_m1_inv.to_row_major_f32();
                let k_d = [
                    oklch.l_grid[0],
                    *oklch.l_grid.last().unwrap(),
                    oklch.h_grid[0],
                    oklch.h_grid[1] - oklch.h_grid[0],
                    og.knee[0],
                    og.knee[1],
                    og.knee[2],
                    if lc_on { og.lightness_compression[0] } else { 0.0 },
                    if lc_on { og.lightness_compression[1] } else { 1.0 },
                    if lc_on { og.lightness_compression[2] } else { 1.0 },
                ];
                for (i, &v) in k_d.iter().enumerate() {
                    oklch_k_f32[i] = v as f32;
                }
                oklch_cmax_buf =
                    Some(backend.pool.upload_f32(&oklch.c_max_f32(), "spk-oklch-cmax"));
            } else {
                return Err(SpkError::InvalidParam(format!(
                    "unsupported output gamut compression '{}'",
                    og.algorithm
                )));
            }
        }

        let bw_active = params.scanner.black_correction || params.scanner.white_correction;
        let (black_level_lin, white_level_lin) = if bw_active {
            (
                colour.cctf_decode(params.scanner.black_level, "sRGB"),
                colour.cctf_decode(params.scanner.white_level, "sRGB"),
            )
        } else {
            (0.0, 1.0)
        };

        Ok(Self {
            params,
            reference_optical: env_ref_opt,
            input_cctf_mode,
            output_cctf_mode,
            film_sensitivity: sens,
            film_sensitivity_edge: sens_edge,
            tc_lut_host,
            tc_lut_side,
            tc_lut_buf,
            tc_b_host,
            tc_b_row_f32,
            rgb_to_xyz_ae,
            scan_hdr,
            film_curve_k: k_film as u32,
            film_curve_buf,
            film_curve_offs,
            coupler_curve_buf,
            coupler_curve_offs,
            coupler_matrix_f32,
            coupler_dmax_f32,
            grain_tables_buf,
            grain_offs,
            grain_streams,
            di_active,
            minilab_active,
            minilab_side,
            minilab_lo,
            minilab_inv,
            minilab_lut_buf,
            di_consts,
            di_rows_host,
            di_spectral_buf,
            di_spectral_offs,
            di_curve_buf,
            di_curve_offs,
            print_curve_host,
            print_curve_k,
            print_curve_buf,
            print_curve_offs,
            base_print_constants,
            scan_sc_host,
            scan_rows_host,
            scan_spectral_buf,
            scan_spectral_offs,
            scan_hdr_table_f32,
            scan_hdr_scale_f32,
            glare_illuminant_f32,
            xyz_to_rgb_transposed,
            output_matrix_transposed,
            negative_hue_active,
            negative_hue,
            negative_hue_buf,
            negative_hue_offs,
            edr_params_f32,
            edr_lut_buf,
            cam16_active,
            cam16_lightness,
            cam16_nl,
            cam16_nh,
            cam16_m2x_row,
            cam16_m2r_row,
            cam16_k_f32,
            cam16_cmax_buf,
            oklch_active,
            oklch_lc_mode,
            oklch_nl,
            oklch_nh,
            oklch_m2x_row,
            oklch_m2r_row,
            oklch_m2_inv_row,
            oklch_m1_inv_row,
            oklch_k_f32,
            oklch_cmax_buf,
            bw_active,
            black_level_lin,
            white_level_lin,
            source_long_edge: 0,
            frame_long_edge: 0,
            pixel_size_um: 0.0,
            geometry_in_h: 0,
            geometry_in_w: 0,
            overscan_layout: OverscanLayout::default(),
            rng_state: 0x853c_49e6_748f_ea9b,
            last_ae_ev: None,
        })
    }

    fn fresh_seed(&mut self) -> u32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        z as u32
    }

    fn draw_film_seed(&mut self) -> u32 {
        let g = &self.params.film_render.grain;
        if !g.active {
            return 0x5EED;
        }
        if self.params.settings.film_seed > 0 {
            self.params.settings.film_seed as u32
        } else {
            self.fresh_seed()
        }
    }

    pub fn set_source_long_edge(&mut self, long_edge: u32, frame_long_edge: u32) {
        if long_edge == 0 {
            return;
        }
        self.source_long_edge = long_edge;
        if frame_long_edge > 0 {
            self.frame_long_edge = frame_long_edge;
        }
        let long_mm = if self.params.film_render.overscan.active {
            overscan_gate_long_mm(&self.params)
        } else {
            self.params.camera.film_format_mm
        };
        self.pixel_size_um = long_mm * 1000.0 / (long_edge as f64);
    }

    /// Reconstructs `self.overscan_layout` and returns the expected `(neg_h, neg_w)` for `in_src_h x in_src_w`
    /// without executing Stage 1A GPU passes (used when restoring a pre-grain `DiskCheckpoint`).
    pub fn reconstruct_overscan_layout(
        &mut self,
        blob: &SpkrBlob,
        colour: &Colour,
        in_src_h: u32,
        in_src_w: u32,
    ) -> Result<(u32, u32), SpkError> {
        self.geometry_in_h = in_src_h;
        self.geometry_in_w = in_src_w;
        let tier_long = in_src_h.max(in_src_w);
        self.set_source_long_edge(tier_long, self.frame_long_edge);

        let (geom_h, geom_w) = if self.params.io.geometry.is_identity() {
            (in_src_h, in_src_w)
        } else {
            let (_, meta) = geometry_constants(&self.params.io.geometry, in_src_h, in_src_w);
            (meta[2], meta[3])
        };

        let overscan_on = self.params.film_render.overscan.active;
        let leak_on =
            self.params.film_render.leak.kind != "off" || self.params.film_render.leak.edge > 0.0;
        let date_only = !overscan_on && self.params.film_render.date_imprint.active;
        if overscan_on {
            self.overscan_layout = build_overscan_layout(
                &self.params,
                colour,
                blob,
                &self.film_sensitivity_edge,
                self.pixel_size_um,
                geom_w,
                geom_h,
            )?;
            Ok((self.overscan_layout.canvas_h, self.overscan_layout.canvas_w))
        } else if date_only || leak_on {
            let mut l_id = OverscanLayout::default();
            l_id.px = self.pixel_size_um / 1000.0;
            l_id.canvas_w = geom_w;
            l_id.canvas_h = geom_h;
            l_id.a_mat = [1.0, 0.0, 0.0, 1.0];
            l_id.date_rgb = compute_date_light(
                colour,
                blob,
                &self.film_sensitivity_edge,
                &self.params.film.info.reference_illuminant,
            )?;
            self.overscan_layout = l_id;
            Ok((geom_h, geom_w))
        } else {
            self.overscan_layout = OverscanLayout::default();
            Ok((geom_h, geom_w))
        }
    }

    fn tier_ratio(&self) -> f64 {
        if self.frame_long_edge > 0 {
            (self.source_long_edge as f64) / (self.frame_long_edge as f64)
        } else {
            1.0
        }
    }

    fn device_max(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        img: &ImagePlane,
    ) -> Result<f64, SpkError> {
        const GROUPS: u32 = 256;
        let partials = backend.pool.alloc((GROUPS as u64) * 4);
        let mut batch = ExecBatch::new(backend, "spk-device-max");
        let mut ub = UniformBlock::default();
        ub.set_u32(0, img.elements() as u32);
        ub.set_u32(1, GROUPS * 256);
        batch.dispatch_raw(
            "spk_reduce_max",
            &[(0, img.buf.buffer()), (4, partials.buffer())],
            Some(&ub),
            (GROUPS, 1),
        )?;
        batch.submit(gpu);
        let vals = backend.read_buffer_f32(gpu, partials.buffer(), GROUPS as usize)?;
        let mut best = vals[0];
        for &v in &vals[1..] {
            if v > best {
                best = v;
            }
        }
        Ok(best as f64)
    }

    // -----------------------------------------------------------------------
    // 7-Method Auto-Exposure Solver (`pipeline.cpp::measure_meter_evs`)
    // -----------------------------------------------------------------------

    pub fn measure_meter_evs(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        src: &ImagePlane,
    ) -> Result<ExposureEvs, SpkError> {
        let mut batch = ExecBatch::new(backend, "spk-meter-prep");
        let mut cur = src.clone();
        if self.params.io.input_cctf_decoding {
            let dec = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.elements() as u32);
            ub.set_u32(1, self.input_cctf_mode);
            batch.dispatch_raw(
                "spk_cctf_decode",
                &[(0, cur.buf.buffer()), (4, dec.buf.buffer())],
                Some(&ub),
                grid_2d(cur.elements() as u32),
            )?;
            cur = dec;
        }
        if !self.params.io.geometry.is_identity() {
            let (consts, meta) = geometry_constants(&self.params.io.geometry, cur.h, cur.w);
            let out = backend.alloc_plane(meta[2], meta[3], 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(0, &meta);
            ub.set_u32(6, backend.use_dekker());
            ub.set_f32_slice(0, &consts);
            batch.dispatch_raw(
                "spk_geometry_resample_df",
                &[(0, cur.buf.buffer()), (4, out.buf.buffer())],
                Some(&ub),
                grid_2d(out.pixels()),
            )?;
            cur = out;
        }
        batch.submit(gpu);
        let host = backend.read_plane(gpu, &cur)?;
        let sh = cur.h as usize;
        let sw = cur.w as usize;
        let mut y_vals = vec![0.0; sh * sw];
        for i in 0..(sh * sw) {
            y_vals[i] = self.rgb_to_xyz_ae.m[1][0] * (host[3 * i] as f64)
                + self.rgb_to_xyz_ae.m[1][1] * (host[3 * i + 1] as f64)
                + self.rgb_to_xyz_ae.m[1][2] * (host[3 * i + 2] as f64);
        }
        let mut evs = compute_exposure_evs(&y_vals, cur.h, cur.w);
        evs.center_weighted = legacy_exposure_ev(&y_vals, cur.h, cur.w, "center_weighted");
        evs.average = legacy_exposure_ev(&y_vals, cur.h, cur.w, "average");
        evs.median = legacy_exposure_ev(&y_vals, cur.h, cur.w, "median");
        Ok(evs)
    }

    fn stride_meter_ev(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        framed: &ImagePlane,
    ) -> Result<f64, SpkError> {
        let n = framed.h.max(framed.w);
        let step = if n > 256 {
            ((n as f64) / 256.0).ceil() as u32
        } else {
            1
        };
        let sh = framed.h.div_ceil(step);
        let sw = framed.w.div_ceil(step);
        let small = backend.alloc_plane(sh, sw, 3);
        let mut batch = ExecBatch::new(backend, "spk-stride-meter");
        let mut ub = UniformBlock::default();
        ub.set_u32_slice(0, &[framed.w, sh, sw, step]);
        batch.dispatch_raw(
            "spk_stride_sample",
            &[(0, framed.buf.buffer()), (4, small.buf.buffer())],
            Some(&ub),
            grid_2d(small.pixels()),
        )?;
        batch.submit(gpu);
        let host = backend.read_plane(gpu, &small)?;
        let count = (sh * sw) as usize;
        let mut y_vals = vec![0.0; count];
        for i in 0..count {
            y_vals[i] = self.rgb_to_xyz_ae.m[1][0] * (host[3 * i] as f64)
                + self.rgb_to_xyz_ae.m[1][1] * (host[3 * i + 1] as f64)
                + self.rgb_to_xyz_ae.m[1][2] * (host[3 * i + 2] as f64);
        }
        let method = self.params.camera.auto_exposure_method.as_str();
        if matches!(method, "center_weighted" | "average" | "median") {
            Ok(legacy_exposure_ev(&y_vals, sh, sw, method))
        } else {
            Ok(compute_exposure_evs(&y_vals, sh, sw).of(method))
        }
    }

    // -----------------------------------------------------------------------
    // Mist Filter Pyramid & Seidel Lens Aberrations (`lens.cpp`)
    // -----------------------------------------------------------------------

    pub fn film_lens_wanted(&self) -> bool {
        self.params.camera.diffusion_filter.active || self.params.camera.lens_aberrations.active
    }

    fn lens_pitch_um(&self, w: u32, h: u32) -> f64 {
        let long_mm = if self.params.film_render.overscan.active {
            overscan_gate_long_mm(&self.params)
        } else {
            self.params.camera.film_format_mm
        };
        long_mm * 1000.0 / (w.max(h) as f64)
    }

    fn lens_pyramid_fit(
        &self,
        backend: &GpuBackend,
        um_per_px: f64,
        w: u32,
        h: u32,
    ) -> Result<([f64; 3], PyramidFit), SpkError> {
        let mut a_id = [1.0; 3];
        if !self.params.camera.diffusion_filter.active || !(um_per_px > 0.0) {
            return Ok((a_id, PyramidFit::default()));
        }
        let psf = build_diffusion_psf(&self.params.camera.diffusion_filter)?;
        let p = psf.p_s;
        if !(p > 0.0) {
            return Ok((a_id, PyramidFit::default()));
        }
        a_id = [1.0 - p; 3];
        let max_levels = (((w.min(h) as f64) / 3.0).log2().floor() as usize).clamp(0, 14);
        let d = &self.params.camera.diffusion_filter;
        let key = format!(
            "{:.9}|{}|{}|{}|{}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}",
            um_per_px,
            w,
            h,
            max_levels,
            d.filter_family,
            d.strength,
            d.spatial_scale,
            d.halo_warmth,
            d.core_intensity,
            d.core_size,
            d.halo_intensity,
            d.halo_size,
            d.bloom_intensity,
            d.bloom_size
        );
        if let Some(cached) = backend.fit_cache.lock().get(&key).cloned() {
            return Ok((a_id, cached));
        }

        let mut lmax = 0.0_f64;
        for e in &psf.exps {
            lmax = lmax.max(e.lambda_um / um_per_px);
        }
        let cap = (4 * w.max(h)) as usize;
        let x_max = (((10.0 * lmax).ceil() as usize) + 4).clamp(8, cap.max(8));
        let mut target: [Vec<f64>; 3] = [
            vec![0.0; x_max + 1],
            vec![0.0; x_max + 1],
            vec![0.0; x_max + 1],
        ];
        for c in 0..3 {
            for e in &psf.exps {
                let l = e.lambda_um / um_per_px;
                for x in 0..=x_max {
                    target[c][x] += p * e.weight[c] * exp_lsf_cell(x as f64, l);
                }
            }
        }
        const R: isize = 5;
        const D: usize = 11;
        let mut t2 = vec![[0.0; 3]; D * D];
        for dy in 0..=R {
            for dx in dy..=R {
                let mut t = [0.0; 3];
                for e in &psf.exps {
                    let ec = exp_cell_2d(dx as i32, dy as i32, e.lambda_um / um_per_px);
                    for c in 0..3 {
                        t[c] += p * e.weight[c] * ec;
                    }
                }
                for sy in [-1isize, 1] {
                    for sx in [-1isize, 1] {
                        t2[((sy * dy + R) as usize) * D + ((sx * dx + R) as usize)] = t;
                        t2[((sx * dx + R) as usize) * D + ((sy * dy + R) as usize)] = t;
                    }
                }
            }
        }
        let mut hold = MassHold::default();
        for c in 0..3 {
            let mut wsum = 0.0;
            for e in &psf.exps {
                wsum += e.weight[c];
            }
            let m = p * wsum;
            let tw: f64 = t2.iter().map(|v| v[c]).sum();
            hold.value[c] = m - tw;
            hold.total[c] = m;
        }
        hold.inside = vec![0.0; 15];
        for kk in 1..=14 {
            let b = pyramid_basis(kk);
            let mut s1 = 0.0;
            for x in -R..=R {
                let xu = x.unsigned_abs();
                if xu < b.len() {
                    s1 += b[xu];
                }
            }
            hold.inside[kk] = s1 * s1;
        }
        let mut fit = fit_pyramid(&target, max_levels, 2, (R + 1) as usize, Some(&hold));
        fit.fir_r = R as usize;
        fit.fir = vec![[0.0; 3]; D * D];
        for dy in -R..=R {
            for dx in -R..=R {
                let idx = ((dy + R) as usize) * D + ((dx + R) as usize);
                for c in 0..3 {
                    fit.fir[idx][c] =
                        t2[idx][c] - pyramid_response_2d(&fit, c, dx as i32, dy as i32);
                }
            }
        }
        for c in 0..3 {
            let mut have = 0.0;
            for kk in 1..=fit.levels {
                have += fit.a[kk][c];
            }
            for fv in &fit.fir {
                have += fv[c];
            }
            fit.fir[(R as usize) * D + (R as usize)][c] += hold.total[c] - have;
        }
        backend.fit_cache.lock().insert(key, fit.clone());
        Ok((a_id, fit))
    }

    pub fn lens_source(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        src: &ImagePlane,
    ) -> Result<ImagePlane, SpkError> {
        if !self.film_lens_wanted() {
            return Ok(src.clone());
        }
        let um_per_px = self.lens_pitch_um(src.w, src.h);
        let (a_id, fit) = self.lens_pyramid_fit(backend, um_per_px, src.w, src.h)?;

        let la = &self.params.camera.lens_aberrations;
        let glow_w = if la.active && um_per_px > 0.0 {
            la.spherical_amount.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let glow_sg = if la.active && um_per_px > 0.0 {
            0.5 * la.spherical_um / um_per_px
        } else {
            0.0
        };
        let glow_on = glow_w > 0.0 && glow_sg >= MIN_EFFECTIVE_BLUR_SIGMA;
        let filter_on = !fit.a.is_empty();

        let sfc = if la.active && um_per_px > 0.0 {
            la.field_curvature_um / um_per_px
        } else {
            0.0
        };
        let sast = if la.active && um_per_px > 0.0 {
            la.astigmatism_um / um_per_px
        } else {
            0.0
        };
        let coma = if la.active && um_per_px > 0.0 {
            la.coma_um / um_per_px
        } else {
            0.0
        };
        let l_abs = coma.abs();
        let var_t1 = sfc * sfc + if sast > 0.0 { sast * sast } else { 0.0 } + l_abs * l_abs / 54.0;
        let var_r1 = sfc * sfc + if sast < 0.0 { sast * sast } else { 0.0 };
        let st = var_t1.sqrt();
        let sr = (var_r1 + l_abs * l_abs / 18.0).sqrt();
        let tang_on = st >= MIN_EFFECTIVE_BLUR_SIGMA;
        let rad_on = sr >= MIN_EFFECTIVE_BLUR_SIGMA || l_abs >= 0.05;
        let aberr_on = la.active
            && um_per_px > 0.0
            && (la.lateral_ca_r != 0.0
                || la.lateral_ca_b != 0.0
                || la.loca_um / um_per_px >= MIN_EFFECTIVE_BLUR_SIGMA
                || tang_on
                || rad_on);

        if !filter_on && !glow_on && !aberr_on {
            return Ok(src.clone());
        }

        let mut cur = src.clone();
        if self.params.io.input_cctf_decoding {
            let mut batch = ExecBatch::new(backend, "spk-lens-decode");
            let dec = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.elements() as u32);
            ub.set_u32(1, self.input_cctf_mode);
            batch.dispatch_raw(
                "spk_cctf_decode",
                &[(0, cur.buf.buffer()), (4, dec.buf.buffer())],
                Some(&ub),
                grid_2d(cur.elements() as u32),
            )?;
            batch.submit(gpu);
            cur = dec;
        }

        if filter_on {
            let mut bp = [0.0f32; 5];
            let hal = &self.params.film_render.halation;
            if hal.boost_ev != 0.0 {
                let mx = self.device_max(backend, gpu, &cur)?;
                if mx > 0.0 {
                    let gain = 2.0_f64.powf(self.params.camera.exposure_compensation_ev);
                    let x0 = (MIDGRAY * 2.0_f64.powf(hal.protect_ev) / gain).clamp(0.0, mx);
                    if x0 < mx {
                        let a = 28.0_f64.powf(1.0 - hal.boost_range);
                        let xn = x0 / mx;
                        let denom = (a * (1.0 - xn)).exp() - a * (1.0 - xn) - 1.0;
                        if denom > 0.0 {
                            let kk = (2.0_f64.powf(hal.boost_ev) - 1.0) / denom;
                            bp = [
                                1.0,
                                x0 as f32,
                                (1.0 / mx) as f32,
                                a as f32,
                                (kk * mx) as f32,
                            ];
                        }
                    }
                }
            }
            let k_lv = fit.levels.max(1);
            let mut levels: Vec<ImagePlane> = Vec::with_capacity(k_lv + 1);
            levels.push(cur.clone());
            let mut batch = ExecBatch::new(backend, "spk-lens-filter");
            for k in 1..=k_lv {
                let prev = &levels[k - 1];
                let oh = prev.h.div_ceil(2);
                let ow = prev.w.div_ceil(2);
                let o = backend.alloc_plane(oh, ow, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[prev.h, prev.w, oh, ow]);
                ub.set_f32_slice(0, &bp);
                let entry = if k == 1 {
                    "spk_lens_pyr_down0"
                } else {
                    "spk_lens_pyr_down"
                };
                batch.dispatch_raw(
                    entry,
                    &[(0, prev.buf.buffer()), (4, o.buf.buffer())],
                    Some(&ub),
                    grid_2d(o.pixels()),
                )?;
                levels.push(o);
            }
            for k in (1..=k_lv).rev() {
                let wt_fn = |kk: usize, c: usize| -> f64 {
                    if kk < fit.a.len() {
                        fit.a[kk][c]
                    } else {
                        0.0
                    }
                };
                let has_coarse = k < k_lv;
                let (ch, cw, coarse_buf) = if has_coarse {
                    (
                        levels[k + 1].h,
                        levels[k + 1].w,
                        levels[k + 1].buf.buffer(),
                    )
                } else {
                    (levels[k].h, levels[k].w, backend.dummy_f32.buffer())
                };
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(
                    0,
                    &[levels[k].h, levels[k].w, ch, cw, u32::from(has_coarse)],
                );
                ub.set_vec3_row(
                    0,
                    [
                        wt_fn(k, 0) as f32,
                        wt_fn(k, 1) as f32,
                        wt_fn(k, 2) as f32,
                    ],
                );
                batch.dispatch_raw(
                    "spk_lens_pyr_up",
                    &[(0, coarse_buf), (4, levels[k].buf.buffer())],
                    Some(&ub),
                    grid_2d(levels[k].pixels()),
                )?;
            }
            let r_core = fit.fir_r.min(5);
            let d_side = 2 * fit.fir_r + 1;
            let q_side = r_core + 1;
            let mut taps = vec![0.0f32; 3 + q_side * q_side * 3];
            let wt0 = |c: usize| -> f64 {
                if !fit.a.is_empty() {
                    fit.a[0][c]
                } else {
                    0.0
                }
            };
            for c in 0..3 {
                taps[c] = (a_id[c] + if bp[0] != 0.0 { 0.0 } else { wt0(c) }) as f32;
            }
            for dy in 0..=r_core {
                for dx in 0..=r_core {
                    for c in 0..3 {
                        let idx = (dy + fit.fir_r) * d_side + (dx + fit.fir_r);
                        let mut v = if idx < fit.fir.len() {
                            fit.fir[idx][c]
                        } else {
                            0.0
                        };
                        if dx == 0 && dy == 0 && bp[0] != 0.0 {
                            v += wt0(c);
                        }
                        taps[3 + (dy * q_side + dx) * 3 + c] = v as f32;
                    }
                }
            }
            let taps_buf = backend.pool.create_temp_storage(&taps, "spk-lens-core-taps");
            let out = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    cur.h,
                    cur.w,
                    levels[1].h,
                    levels[1].w,
                    r_core as u32,
                    0,
                    cur.h,
                ],
            );
            ub.set_f32_slice(0, &bp);
            let n_tiles = cur.w.div_ceil(32) * cur.h.div_ceil(8);
            let wgs = if n_tiles <= 32768 {
                (n_tiles.max(1), 1)
            } else {
                (32768, n_tiles.div_ceil(32768))
            };
            batch.dispatch_raw(
                "spk_lens_pyr_out",
                &[
                    (0, cur.buf.buffer()),
                    (1, levels[1].buf.buffer()),
                    (2, &taps_buf),
                    (4, out.buf.buffer()),
                ],
                Some(&ub),
                wgs,
            )?;
            batch.keep_bufs.push(taps_buf);
            batch.submit(gpu);
            cur = out;
        }

        if glow_on {
            let mut kmax = 1usize;
            while kmax < 14 && (cur.w.min(cur.h) >> (kmax + 1)) >= 4 {
                kmax += 1;
            }
            let k_lv = (((glow_sg / 3.0).log2().floor() as isize).clamp(1, kmax as isize)) as usize;
            let b_basis = pyramid_basis(k_lv);
            let mut var = 0.0;
            for (d, &bv) in b_basis.iter().enumerate().skip(1) {
                var += 2.0 * ((d * d) as f64) * bv;
            }
            let s2 = (glow_sg * glow_sg - var) / ((1u64 << (2 * k_lv)) as f64);
            let sk = if s2 > 0.0 { s2.sqrt() } else { 0.0 };
            let r_g = if sk > 0.0 {
                (3.5 * sk).ceil() as usize
            } else {
                0
            };
            let mut sum = 0.0;
            let mut t_raw = vec![0.0; r_g + 1];
            for i in 0..=r_g {
                t_raw[i] = if sk > 0.0 {
                    gauss_lsf_cell(i as f64, sk)
                } else {
                    1.0
                };
                sum += (if i > 0 { 2.0 } else { 1.0 }) * t_raw[i];
            }
            let taps_0: Vec<f32> = t_raw.iter().map(|&v| (v / sum) as f32).collect();
            let taps_1: Vec<f32> = t_raw
                .iter()
                .map(|&v| (glow_w * v / sum) as f32)
                .collect();
            let t0_buf = backend.pool.create_temp_storage(&taps_0, "spk-glow-t0");
            let t1_buf = backend.pool.create_temp_storage(&taps_1, "spk-glow-t1");

            let mut levels: Vec<ImagePlane> = Vec::with_capacity(k_lv + 1);
            levels.push(cur.clone());
            let mut batch = ExecBatch::new(backend, "spk-lens-glow");
            for j in 1..=k_lv {
                let prev = &levels[j - 1];
                let oh = prev.h.div_ceil(2);
                let ow = prev.w.div_ceil(2);
                let o = backend.alloc_plane(oh, ow, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[prev.h, prev.w, oh, ow]);
                let entry = if j == 1 {
                    "spk_lens_pyr_down0"
                } else {
                    "spk_lens_pyr_down"
                };
                batch.dispatch_raw(
                    entry,
                    &[(0, prev.buf.buffer()), (4, o.buf.buffer())],
                    Some(&ub),
                    grid_2d(o.pixels()),
                )?;
                levels.push(o);
            }
            {
                let lk = &levels[k_lv];
                let tmp = backend.alloc_plane(lk.h, lk.w, 3);
                let blurred = backend.alloc_plane(lk.h, lk.w, 3);
                let mut ub0 = UniformBlock::default();
                ub0.set_u32_slice(0, &[lk.h, lk.w, r_g as u32, 0]);
                batch.dispatch_raw(
                    "spk_lens_gauss_1d",
                    &[(0, lk.buf.buffer()), (1, &t0_buf), (4, tmp.buf.buffer())],
                    Some(&ub0),
                    grid_2d(lk.pixels()),
                )?;
                let mut ub1 = ub0;
                ub1.set_u32(3, 1);
                batch.dispatch_raw(
                    "spk_lens_gauss_1d",
                    &[
                        (0, tmp.buf.buffer()),
                        (1, &t1_buf),
                        (4, blurred.buf.buffer()),
                    ],
                    Some(&ub1),
                    grid_2d(lk.pixels()),
                )?;
                levels[k_lv] = blurred;
            }
            for j in (1..k_lv).rev() {
                let (ch, cw) = (levels[j + 1].h, levels[j + 1].w);
                let coarse_buf = levels[j + 1].buf.clone();
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[levels[j].h, levels[j].w, ch, cw, 1]);
                batch.dispatch_raw(
                    "spk_lens_pyr_up",
                    &[(0, coarse_buf.buffer()), (4, levels[j].buf.buffer())],
                    Some(&ub),
                    grid_2d(levels[j].pixels()),
                )?;
            }
            let c_taps = [
                (1.0 - glow_w) as f32,
                (1.0 - glow_w) as f32,
                (1.0 - glow_w) as f32,
                0.0,
                0.0,
                0.0,
            ];
            let c_buf = backend.pool.create_temp_storage(&c_taps, "spk-glow-cid");
            let out = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[cur.h, cur.w, levels[1].h, levels[1].w, 0, 0, cur.h],
            );
            let n_tiles = cur.w.div_ceil(32) * cur.h.div_ceil(8);
            let wgs = if n_tiles <= 32768 {
                (n_tiles.max(1), 1)
            } else {
                (32768, n_tiles.div_ceil(32768))
            };
            batch.dispatch_raw(
                "spk_lens_pyr_out",
                &[
                    (0, cur.buf.buffer()),
                    (1, levels[1].buf.buffer()),
                    (2, &c_buf),
                    (4, out.buf.buffer()),
                ],
                Some(&ub),
                wgs,
            )?;
            batch.keep_bufs.push(t0_buf);
            batch.keep_bufs.push(t1_buf);
            batch.keep_bufs.push(c_buf);
            batch.submit(gpu);
            cur = out;
        }

        if aberr_on {
            let pcx = 0.5 * ((cur.w as f64) - 1.0);
            let pcy = 0.5 * ((cur.h as f64) - 1.0);
            let hd = 0.5 * (cur.w as f64).hypot(cur.h as f64);
            let mut batch = ExecBatch::new(backend, "spk-lens-aberr");

            let ar = la.lateral_ca_r * 1e-3;
            let ab = la.lateral_ca_b * 1e-3;
            if ar != 0.0 || ab != 0.0 {
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[cur.h, cur.w, 0]);
                ub.set_f32_slice(
                    0,
                    &[
                        pcx as f32,
                        pcy as f32,
                        (1.0 / hd) as f32,
                        ar as f32,
                        ab as f32,
                    ],
                );
                batch.dispatch_raw(
                    "spk_lens_tca",
                    &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                cur = next;
            }

            let sl_sigma = la.loca_um / um_per_px;
            if sl_sigma >= MIN_EFFECTIVE_BLUR_SIGMA {
                let purple = la.loca_sign != "green";
                let loca_p = [
                    if purple { 1.0 } else { 0.0 },
                    if purple { 0.0 } else { 1.0 },
                    if purple { 1.0 } else { 0.0 },
                    la.loca_highlight_gate.clamp(0.0, 1.0) as f32,
                    MIDGRAY as f32,
                ];
                let share = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32(0, cur.pixels());
                ub.set_f32_slice(0, &loca_p);
                batch.dispatch_raw(
                    "spk_lens_loca_share",
                    &[(0, cur.buf.buffer()), (4, share.buf.buffer())],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                let sig3 = if purple {
                    [sl_sigma, 0.0, sl_sigma]
                } else {
                    [0.0, sl_sigma, 0.0]
                };
                let blurred = batch.blur_gaussian(&share, sig3, 3.0, None, None, None)?;
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                batch.dispatch_raw(
                    "spk_lens_loca_mix",
                    &[
                        (0, cur.buf.buffer()),
                        (1, blurred.buf.buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                batch.keep_pooled.push(share.buf);
                batch.keep_pooled.push(blurred.buf);
                cur = next;
            }

            let smax = (if tang_on { st } else { 0.0 }).max(if rad_on { sr } else { 0.0 });
            let lmax_mip = if smax > 4.0 {
                (((smax / 4.0).log2().ceil() as usize).min(4)) as u32
            } else {
                0
            };
            for mode in [0u32, 1u32] {
                if (mode == 0 && !tang_on) || (mode == 1 && !rad_on) {
                    continue;
                }
                let mut mips: Vec<ImagePlane> = Vec::with_capacity((lmax_mip + 1) as usize);
                mips.push(cur.clone());
                for l in 1..=lmax_mip {
                    let prev = &mips[(l - 1) as usize];
                    let oh = ((cur.h - 1) >> l) + 1;
                    let ow = prev.w.div_ceil(2);
                    let o = backend.alloc_plane(oh, ow, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32_slice(0, &[prev.h, prev.w, 0, oh, ow, 0]);
                    batch.dispatch_raw(
                        "spk_lens_down2",
                        &[(0, prev.buf.buffer()), (4, o.buf.buffer())],
                        Some(&ub),
                        grid_2d(o.pixels()),
                    )?;
                    mips.push(o);
                }

                // Pack L1..L4 contiguously into one `mip_tail` buffer:
                let mut total_tail_px = 0u32;
                let mut tail_offs = [0u32; 5];
                for l in 1..=4usize {
                    if l <= (lmax_mip as usize) {
                        tail_offs[l] = total_tail_px;
                        total_tail_px += mips[l].pixels();
                    }
                }
                let tail_buf = if total_tail_px > 0 {
                    let tb = backend.pool.alloc((total_tail_px as u64) * 3 * 4);
                    for l in 1..=(lmax_mip as usize) {
                        let dst_byte = (tail_offs[l] as u64) * 12;
                        let len_byte = mips[l].byte_len();
                        batch
                            .enc
                            .copy_buffer_to_buffer(mips[l].buf.buffer(), 0, tb.buffer(), dst_byte, len_byte);
                    }
                    tb
                } else {
                    backend.dummy_f32.clone()
                };

                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[cur.h, cur.w, 0, mode, lmax_mip]);
                ub.set_f32_slice(
                    0,
                    &[
                        pcx as f32,
                        pcy as f32,
                        (1.0 / hd) as f32,
                        la.sharp_radius as f32,
                        la.field_exponent as f32,
                        sfc as f32,
                        sast as f32,
                        coma as f32,
                    ],
                );
                for l in 0..=4usize {
                    let k = if l <= (lmax_mip as usize) { l } else { 0 };
                    ub.fv[2 + l] = [
                        0.0,
                        mips[k].h as f32,
                        mips[k].w as f32,
                        tail_offs[k] as f32,
                    ];
                }
                batch.dispatch_raw(
                    "spk_lens_line",
                    &[
                        (0, cur.buf.buffer()),
                        (1, tail_buf.buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                batch.keep_pooled.push(tail_buf);
                for m in mips.into_iter().skip(1) {
                    batch.keep_pooled.push(m.buf);
                }
                cur = next;
            }
            batch.submit(gpu);
        }

        if self.params.io.input_cctf_decoding {
            let mut batch = ExecBatch::new(backend, "spk-lens-reencode");
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.elements() as u32);
            ub.set_u32(1, self.input_cctf_mode);
            batch.dispatch_raw(
                "spk_lens_cctf_encode",
                &[(4, cur.buf.buffer())],
                Some(&ub),
                grid_2d(cur.elements() as u32),
            )?;
            batch.submit(gpu);
        }

        Ok(cur)
    }

    // -----------------------------------------------------------------------
    // Stage 1A (`SHOOT` -> `Tap::LogEFilm` or `Tap::CmyFilm` negative)
    // -----------------------------------------------------------------------

    fn halation_blurs(&self) -> (Vec<BlurComponent>, Vec<BlurComponent>) {
        let hal = &self.params.film_render.halation;
        if !hal.active || !(self.pixel_size_um > 0.0) {
            return (Vec::new(), Vec::new());
        }
        let px = self.pixel_size_um;
        let mut scatter = Vec::new();
        let mut bounces = Vec::new();

        let s_amount = hal.scatter_amount;
        let s_scale = hal.scatter_spatial_scale;
        let mut sigma_c = [0.0; 3];
        let mut lambda_t = [0.0; 3];
        let mut core_w = [0.0; 3];
        let mut tail_w = [0.0; 3];
        let mut any_scatter = false;
        for c in 0..3 {
            sigma_c[c] = hal.scatter_core_um[c] * s_scale / px;
            lambda_t[c] = hal.scatter_tail_um[c] * s_scale / px;
            core_w[c] = 1.0 - hal.scatter_tail_weight[c];
            tail_w[c] = hal.scatter_tail_weight[c];
            any_scatter |= sigma_c[c] > 0.0 || lambda_t[c] > 0.0;
        }
        if s_amount > 0.0 && any_scatter {
            scatter.push(BlurComponent {
                weight: core_w,
                sigma: [
                    sigma_c[0].max(1e-6),
                    sigma_c[1].max(1e-6),
                    sigma_c[2].max(1e-6),
                ],
            });
            let tail_lam = [
                lambda_t[0].max(1e-6),
                lambda_t[1].max(1e-6),
                lambda_t[2].max(1e-6),
            ];
            scatter.extend(exponential_components(tail_lam, tail_w, 3));
        }

        let h_amount = hal.halation_amount;
        let h_scale = hal.halation_spatial_scale;
        let h_radius = h_amount.max(0.0).sqrt();
        let mut sigma_h = [0.0; 3];
        let mut any_strength = false;
        let mut any_sigma = false;
        for c in 0..3 {
            let a_tot = ((hal.halation_strength[c] as f32) * (h_amount as f32)) as f64;
            sigma_h[c] = hal.halation_first_sigma_um[c] * h_scale * h_radius / px;
            any_strength |= a_tot > 0.0;
            any_sigma |= sigma_h[c] > 0.0;
        }
        let n_b = hal.halation_n_bounces;
        if hal.back_reflection {
            let d_px = hal.base_thickness_um * h_scale * h_radius / px;
            if any_strength && d_px > 0.0 {
                for k in 0..BACK_REFLECTION_COMPONENTS {
                    bounces.push(BlurComponent {
                        weight: BACK_REFLECTION_WEIGHT[k],
                        sigma: [
                            (BACK_REFLECTION_SIGMA_OVER_BASE[k][0] * d_px).max(1e-6),
                            (BACK_REFLECTION_SIGMA_OVER_BASE[k][1] * d_px).max(1e-6),
                            (BACK_REFLECTION_SIGMA_OVER_BASE[k][2] * d_px).max(1e-6),
                        ],
                    });
                }
            }
        } else if n_b >= 1 && any_strength && any_sigma {
            let n_u = n_b as usize;
            let mut decay = vec![0.0; n_u];
            let mut total = 0.0;
            for k in 1..=n_u {
                decay[k - 1] = hal.halation_bounce_decay.powi((k - 1) as i32);
                total += decay[k - 1];
            }
            for d in &mut decay {
                *d /= total;
            }
            for k in 1..=n_u {
                let rk = (k as f64).sqrt();
                bounces.push(BlurComponent {
                    weight: [decay[k - 1]; 3],
                    sigma: [
                        (sigma_h[0] * rk).max(1e-6),
                        (sigma_h[1] * rk).max(1e-6),
                        (sigma_h[2] * rk).max(1e-6),
                    ],
                });
            }
        }
        (scatter, bounces)
    }

    fn edr_edge_sigma(&self) -> f64 {
        if !(self.pixel_size_um > 0.0) {
            return 0.0;
        }
        let lens = self.params.camera.lens_blur_um / self.pixel_size_um;
        let scanner = self.params.scanner.lens_blur;
        let mut v = lens * lens + scanner * scanner;
        let hal = &self.params.film_render.halation;
        if hal.active {
            let px = self.pixel_size_um;
            if hal.scatter_amount > 0.0 {
                let core = hal.scatter_core_um[1] * hal.scatter_spatial_scale / px;
                let tail = hal.scatter_tail_um[1] * hal.scatter_spatial_scale / px;
                v += (1.0 - hal.scatter_tail_weight[1]) * core * core
                    + hal.scatter_tail_weight[1] * 2.0 * tail * tail;
            }
            if hal.halation_amount > 0.0 {
                let first = hal.halation_first_sigma_um[1]
                    * hal.halation_amount.sqrt()
                    * hal.halation_spatial_scale
                    / px;
                v += first * first;
            }
        }
        v.sqrt()
    }

    fn apply_halation_on_batch(
        &self,
        batch: &mut ExecBatch<'_>,
        in_plane: &ImagePlane,
    ) -> Result<ImagePlane, SpkError> {
        let hal = &self.params.film_render.halation;
        if !hal.active {
            return Ok(in_plane.clone());
        }
        let (scatter, bounces) = self.halation_blurs();
        let mut raw = in_plane.clone();
        if !scatter.is_empty() {
            let mix = BlurMix {
                x: &raw,
                a: [1.0 - hal.scatter_amount; 3],
                b: [hal.scatter_amount; 3],
            };
            raw = batch.blur_mixture(&raw, &scatter, 3.0, Some(&mix))?;
        }
        if !bounces.is_empty() {
            let mut a = [1.0; 3];
            let mut b = [0.0; 3];
            for c in 0..3 {
                let a_tot = ((hal.halation_strength[c] as f32) * (hal.halation_amount as f32)) as f64;
                if hal.halation_renormalize {
                    a[c] = 1.0 / (1.0 + a_tot);
                    b[c] = a_tot / (1.0 + a_tot);
                } else {
                    a[c] = 1.0;
                    b[c] = a_tot;
                }
            }
            let mix = BlurMix { x: &raw, a, b };
            raw = batch.blur_mixture(&raw, &bounces, 3.0, Some(&mix))?;
        }
        Ok(raw)
    }

    pub fn run_film(
        &mut self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        blob: &SpkrBlob,
        colour: &Colour,
        in_src: &ImagePlane,
        injected_ev: Option<f64>,
        scene_layers: Option<&UploadedSceneLayerSet>,
        tap: PipelineTap,
    ) -> Result<ImagePlane, SpkError> {
        // Scene layers stamp validation (`scene_layers.cpp`):
        if !self.params.camera.scene_layers.is_empty() && !self.params.debug.lut_mode {
            match scene_layers {
                Some(set) if set.stamp == self.params.camera.scene_layers => {}
                Some(set) => {
                    return Err(SpkError::InvalidParam(format!(
                        "scene_layers: wire names '{}' but session holds '{}'",
                        self.params.camera.scene_layers, set.stamp
                    )));
                }
                None => {
                    return Err(SpkError::InvalidParam(format!(
                        "scene_layers: wire names '{}' but session holds no set",
                        self.params.camera.scene_layers
                    )));
                }
            }
        }

        let mut cur = in_src.clone();
        let mut batch = ExecBatch::new(backend, "spk-film-prefix");

        if self.params.io.input_cctf_decoding {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.elements() as u32);
            ub.set_u32(1, self.input_cctf_mode);
            batch.dispatch_raw(
                "spk_cctf_decode",
                &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.elements() as u32),
            )?;
            cur = next;
        }

        self.source_long_edge = cur.h.max(cur.w);
        self.geometry_in_h = cur.h;
        self.geometry_in_w = cur.w;

        if !self.params.io.geometry.is_identity() {
            let (consts, meta) = geometry_constants(&self.params.io.geometry, cur.h, cur.w);
            let next = backend.alloc_plane(meta[2], meta[3], 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(0, &meta);
            ub.set_u32(6, backend.use_dekker());
            ub.set_f32_slice(0, &consts);
            batch.dispatch_raw(
                "spk_geometry_resample_df",
                &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(next.pixels()),
            )?;
            cur = next;
        }

        let long_mm = if self.params.film_render.overscan.active {
            overscan_gate_long_mm(&self.params)
        } else {
            self.params.camera.film_format_mm
        };
        self.pixel_size_um = long_mm * 1000.0 / (self.source_long_edge.max(1) as f64);

        // Auto-exposure: if `injected_ev` is missing and `auto_exposure` is on, flush to meter:
        self.last_ae_ev = None;
        if self.params.camera.auto_exposure {
            let ev = if let Some(v) = injected_ev {
                v
            } else {
                batch.submit(gpu);
                batch = ExecBatch::new(backend, "spk-film-post-ae");
                self.stride_meter_ev(backend, gpu, &cur)?
            };
            self.last_ae_ev = Some(ev);
            let gain = ((2.0_f64.powf(ev)) as f32) as f64;
            cur = batch.affine3(&cur, [gain; 3], [0.0; 3])?;
        }

        let film_seed = self.draw_film_seed();

        // Scene Latitude Mapping:
        let sl = &self.params.camera.scene_latitude;
        let sl_first = sl.active && (sl.highlight_room > 0.0 || sl.shadow_room > 0.0);
        let sl_second =
            sl.split > 0.0 && sl.b_active && (sl.b_highlight_room > 0.0 || sl.b_shadow_room > 0.0);
        if (sl_first || sl_second) && !self.params.debug.lut_mode {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let norm_id = match sl.norm.as_str() {
                "y" => 1.0f32,
                "max" => 2.0f32,
                _ => 0.0f32,
            };
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            ub.fv[0] = [
                sl.highlight_knee as f32,
                (if sl.active { sl.highlight_room } else { 0.0 }) as f32,
                sl.shadow_knee as f32,
                (if sl.active { sl.shadow_room } else { 0.0 }) as f32,
            ];
            ub.fv[1] = [
                sl.rolloff as f32,
                sl.max_lift as f32,
                norm_id,
                SLM_MIDGRAY as f32,
            ];
            ub.fv[2] = [
                self.rgb_to_xyz_ae.m[1][0] as f32,
                self.rgb_to_xyz_ae.m[1][1] as f32,
                self.rgb_to_xyz_ae.m[1][2] as f32,
                sl.split as f32,
            ];
            ub.fv[3] = [cur.w as f32, cur.h as f32, 0.0, 0.0];
            ub.fv[4] = [
                sl.b_highlight_knee as f32,
                (if sl_second { sl.b_highlight_room } else { 0.0 }) as f32,
                sl.b_shadow_knee as f32,
                (if sl_second { sl.b_shadow_room } else { 0.0 }) as f32,
            ];
            batch.dispatch_raw(
                "spk_scene_latitude",
                &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }

        // Scene Layers (`spk_scene_layers`):
        if !self.params.camera.scene_layers.is_empty() && !self.params.debug.lut_mode {
            if let Some(set) = scene_layers {
                let any_cov = set.layers.iter().any(|l| l.coverage > 0.0);
                if any_cov {
                    let (g_consts, gm) = geometry_constants(
                        &self.params.io.geometry,
                        self.geometry_in_h,
                        self.geometry_in_w,
                    );
                    let mut p_vec = vec![0.0f32; 27 + 8 * set.layers.len()];
                    for k in 0..9 {
                        p_vec[k] = set.frame_to_source[k] as f32;
                    }
                    if set.colour {
                        let (c_mat, c_inv) =
                            scene_layer_cone_matrices(colour, &self.params.io.input_color_space)?;
                        let cm = c_mat.to_row_major_f32();
                        let ci = c_inv.to_row_major_f32();
                        p_vec[9..18].copy_from_slice(&cm);
                        p_vec[18..27].copy_from_slice(&ci);
                    }
                    for (idx, l) in set.layers.iter().enumerate() {
                        let base = 27 + 8 * idx;
                        p_vec[base] = l.coverage as f32;
                        p_vec[base + 1] = (l.log_gain[0] / std::f64::consts::LN_2) as f32;
                        p_vec[base + 2] = l.log_gain[0] as f32;
                        p_vec[base + 3] = l.log_gain[1] as f32;
                        p_vec[base + 4] = l.log_gain[2] as f32;
                        p_vec[base + 5] = l.width as f32;
                        p_vec[base + 6] = l.height as f32;
                        p_vec[base + 7] = f32::from_bits(l.offset_u16);
                    }
                    let p_buf = backend.pool.create_temp_storage(&p_vec, "spk-sl-params");
                    let next = backend.alloc_plane(cur.h, cur.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32_slice(
                        0,
                        &[
                            cur.pixels(),
                            cur.w,
                            0,
                            gm[0],
                            gm[1],
                            gm[2],
                            gm[3],
                            gm[4],
                            gm[5],
                            set.layers.len() as u32,
                            u32::from(set.colour),
                            backend.use_dekker(),
                        ],
                    );
                    ub.set_f32_slice(0, &g_consts);
                    batch.dispatch_raw(
                        "spk_scene_layers",
                        &[
                            (0, cur.buf.buffer()),
                            (1, &p_buf),
                            (4, next.buf.buffer()),
                            (7, set.packed_masks_u32.buffer()),
                        ],
                        Some(&ub),
                        grid_2d(cur.pixels()),
                    )?;
                    batch.keep_bufs.push(p_buf);
                    cur = next;
                }
            }
        }

        // Scene Curve (`spk_scene_curve`):
        if !self.params.camera.scene_curve.is_empty() && !self.params.debug.lut_mode {
            let table = parse_scene_curve_csv(&self.params.camera.scene_curve)?;
            let n_knots = (table.len() / 5) as u32;
            let t_buf = backend.pool.create_temp_storage(&table, "spk-scene-curve");
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            ub.fv[0] = [
                n_knots as f32,
                SCENE_CURVE_STOPS as f32,
                SLM_MIDGRAY as f32,
                self.params.camera.exposure_compensation_ev as f32,
            ];
            ub.fv[1] = [
                self.rgb_to_xyz_ae.m[1][0] as f32,
                self.rgb_to_xyz_ae.m[1][1] as f32,
                self.rgb_to_xyz_ae.m[1][2] as f32,
                0.0,
            ];
            batch.dispatch_raw(
                "spk_scene_curve",
                &[(0, cur.buf.buffer()), (1, &t_buf), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            batch.keep_bufs.push(t_buf);
            cur = next;
        }

        // Fused Spectral Upsample + Exposure (`spk_upsample_expose`):
        {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let gain = (2.0_f64.powf(self.params.camera.exposure_compensation_ev)) as f32;
            let mut ub = UniformBlock::default();
            ub.set_u32(0, self.tc_lut_side as u32);
            ub.set_u32(1, cur.pixels());
            ub.set_mat3_rows(0, &self.tc_b_row_f32);
            ub.set_vec3_row(3, [gain, gain, gain]);
            ub.set_vec3_row(4, [0.0, 0.0, 0.0]);
            batch.dispatch_raw(
                "spk_upsample_expose",
                &[
                    (0, cur.buf.buffer()),
                    (1, self.tc_lut_buf.buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }

        // Highlight Boost & Headroom (only flush for `device_max` if active!):
        let hal = self.params.film_render.halation.clone();
        let need_boost = hal.boost_ev != 0.0;
        let need_headroom = hal.active
            && hal.back_reflection
            && hal.headroom_ev > 0.0
            && hal.halation_amount > 0.0
            && hal.headroom_to_ev > hal.headroom_from_ev;
        if need_boost || need_headroom {
            batch.submit(gpu);
            batch = ExecBatch::new(backend, "spk-film-boost-post");
            if need_boost {
                let max_raw = self.device_max(backend, gpu, &cur)?;
                if max_raw == 0.0 {
                    cur = batch.affine3(&cur, [0.0; 3], [0.0; 3])?;
                } else {
                    let raw_x0 = (MIDGRAY * 2.0_f64.powf(hal.protect_ev)).clamp(0.0, max_raw);
                    if raw_x0 < max_raw {
                        let a = 28.0_f64.powf(1.0 - hal.boost_range);
                        let x0 = raw_x0 / max_raw;
                        let denom = (a * (1.0 - x0)).exp() - a * (1.0 - x0) - 1.0;
                        if denom <= 0.0 {
                            return Err(SpkError::InvalidParam(
                                "invalid highlight-boost parameters".into(),
                            ));
                        }
                        let kk = (2.0_f64.powf(hal.boost_ev) - 1.0) / denom;
                        let next = backend.alloc_plane(cur.h, cur.w, 3);
                        let mut ub = UniformBlock::default();
                        ub.set_u32(0, cur.elements() as u32);
                        ub.fv[0] = [
                            raw_x0 as f32,
                            (1.0 / max_raw) as f32,
                            a as f32,
                            (kk * max_raw) as f32,
                        ];
                        batch.dispatch_raw(
                            "spk_boost",
                            &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                            Some(&ub),
                            grid_2d(cur.elements() as u32),
                        )?;
                        cur = next;
                    }
                }
            }
            if need_headroom {
                batch.submit(gpu);
                batch = ExecBatch::new(backend, "spk-film-headroom-post");
                let clip = self.device_max(backend, gpu, &cur)?;
                if clip > 0.0 {
                    let next = backend.alloc_plane(cur.h, cur.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32(0, cur.pixels());
                    ub.fv[0] = [
                        (1.0 / clip) as f32,
                        HEADROOM_CLIP_FROM_EV as f32,
                        (1.0 / (HEADROOM_CLIP_TO_EV - HEADROOM_CLIP_FROM_EV)) as f32,
                        hal.headroom_ev as f32,
                    ];
                    ub.fv[1] = [
                        (1.0 / MIDGRAY) as f32,
                        hal.headroom_from_ev as f32,
                        (1.0 / (hal.headroom_to_ev - hal.headroom_from_ev)) as f32,
                        0.0,
                    ];
                    batch.dispatch_raw(
                        "spk_highlight_headroom",
                        &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                        Some(&ub),
                        grid_2d(cur.pixels()),
                    )?;
                    cur = next;
                }
            }
        }

        // Overscan / Date Imprint / Bare-Frame Leak (`node_overscan`):
        let mut factory_exposure: Option<ImagePlane> = None;
        let di_p = &self.params.film_render.date_imprint;
        if di_p.active {
            if !matches!(di_p.style.as_str(), "lcd" | "dots" | "data") {
                return Err(SpkError::InvalidParam(format!(
                    "date_imprint: unknown style '{}'",
                    di_p.style
                )));
            }
            if !matches!(di_p.corner.as_str(), "br" | "bl" | "tr" | "tl") {
                return Err(SpkError::InvalidParam(format!(
                    "date_imprint: unknown corner '{}'",
                    di_p.corner
                )));
            }
            if !matches!(di_p.placement.as_str(), "frame" | "rebate") {
                return Err(SpkError::InvalidParam(format!(
                    "date_imprint: unknown placement '{}'",
                    di_p.placement
                )));
            }
            if !matches!(di_p.data_placement.as_str(), "gap" | "perfs") {
                return Err(SpkError::InvalidParam(format!(
                    "date_imprint: unknown data_placement '{}'",
                    di_p.data_placement
                )));
            }
        }
        let overscan_on = self.params.film_render.overscan.active;
        let leak_on =
            self.params.film_render.leak.kind != "off" || self.params.film_render.leak.edge > 0.0;
        let date_only = !overscan_on && di_p.active;
        if overscan_on || date_only || leak_on {
            let frame_w_mm = (cur.w as f64) * self.pixel_size_um / 1000.0;
            let frame_h_mm = (cur.h as f64) * self.pixel_size_um / 1000.0;
            let canvas = if overscan_on {
                self.overscan_layout = build_overscan_layout(
                    &self.params,
                    colour,
                    blob,
                    &self.film_sensitivity_edge,
                    self.pixel_size_um,
                    cur.w,
                    cur.h,
                )?;
                let p_block = self.overscan_layout.to_params_block();
                let p_buf = backend.pool.create_temp_storage(&p_block, "spk-overscan-p");
                let cnv = backend.alloc_plane(
                    self.overscan_layout.canvas_h,
                    self.overscan_layout.canvas_w,
                    3,
                );
                let mut ub = UniformBlock::default();
                ub.set_u32(0, cnv.pixels());
                batch.dispatch_raw(
                    "spk_overscan_canvas",
                    &[(0, cur.buf.buffer()), (1, &p_buf), (4, cnv.buf.buffer())],
                    Some(&ub),
                    grid_2d(cnv.pixels()),
                )?;
                batch.keep_bufs.push(p_buf);
                cnv
            } else {
                let mut l_id = OverscanLayout::default();
                l_id.px = self.pixel_size_um / 1000.0;
                l_id.canvas_w = cur.w;
                l_id.canvas_h = cur.h;
                l_id.a_mat = [1.0, 0.0, 0.0, 1.0];
                l_id.date_rgb = compute_date_light(
                    colour,
                    blob,
                    &self.film_sensitivity_edge,
                    &self.params.film.info.reference_illuminant,
                )?;
                self.overscan_layout = l_id;

                let mut leak_applied = false;
                let mut cnv = backend.alloc_plane(cur.h, cur.w, 3);
                if leak_on {
                    let o = &self.params.film_render.overscan;
                    let fmt = find_format(&o.format).ok_or_else(|| {
                        SpkError::InvalidParam(format!("overscan: unknown format '{}'", o.format))
                    })?;
                    let mut n_lay = OverscanLayout::default();
                    let pair = o.pair && fmt.name == "135_half";
                    let gate_long = if pair {
                        fmt.along + PAIR_ADVANCE_MM
                    } else {
                        fmt.along.max(fmt.across)
                    };
                    n_lay.px = gate_long / (cur.w.max(cur.h) as f64);
                    let img_w = (cur.w as f64) * n_lay.px;
                    let img_h = (cur.h as f64) * n_lay.px;
                    n_lay.vertical = (img_w - fmt.across).abs() < (img_h - fmt.across).abs()
                        && (img_w - img_h).abs() > 1e-6;
                    n_lay.pair_adv = if pair { PAIR_ADVANCE_MM } else { 0.0 };
                    n_lay.gate_along =
                        (if n_lay.vertical { img_h } else { img_w }) - n_lay.pair_adv;
                    n_lay.gate_across = if n_lay.vertical { img_w } else { img_h };
                    n_lay.film_w = fmt.film_w;
                    n_lay.gate_t0 = 0.5 * (fmt.film_w - n_lay.gate_across);
                    n_lay.frame_w = cur.w;
                    n_lay.frame_h = cur.h;
                    leak_layout(
                        &mut n_lay,
                        &self.params,
                        fmt,
                        colour,
                        blob,
                        &self.film_sensitivity_edge,
                    )?;
                    if n_lay.leak.kind > 0 || n_lay.leak.e_amp > 0.0 {
                        let mut p_block = n_lay.to_params_block();
                        p_block[P_CW] = cur.w as f32;
                        let p_buf = backend.pool.create_temp_storage(&p_block, "spk-leak-frame-p");
                        let mut ub = UniformBlock::default();
                        ub.set_u32(0, cnv.pixels());
                        batch.dispatch_raw(
                            "spk_leak_frame",
                            &[(0, cur.buf.buffer()), (1, &p_buf), (4, cnv.buf.buffer())],
                            Some(&ub),
                            grid_2d(cnv.pixels()),
                        )?;
                        batch.keep_bufs.push(p_buf);
                        leak_applied = true;
                    }
                }
                if !leak_applied {
                    cnv = batch.affine3(&cur, [1.0; 3], [0.0; 3])?;
                }
                cnv
            };

            let imprints = build_rasterized_imprints(
                &self.overscan_layout,
                &self.params,
                frame_w_mm,
                frame_h_mm,
            );
            let separate_factory = !self.reference_optical && imprints.iter().any(|g| g.factory);
            if separate_factory {
                factory_exposure = Some(batch.affine3(&canvas, [0.0; 3], [0.0; 3])?);
            }
            for imp in imprints {
                let m_buf = backend
                    .pool
                    .create_temp_storage(&imp.coverage, "spk-imprint-mask");
                let dst_plane = if separate_factory && imp.factory {
                    factory_exposure.as_ref().unwrap()
                } else {
                    &canvas
                };
                let mut ub = UniformBlock::default();
                ub.set_u32(0, imp.w * imp.h);
                ub.fv[0] = [imp.x0 as f32, imp.y0 as f32, imp.w as f32, imp.h as f32];
                ub.fv[1] = [canvas.w as f32, canvas.h as f32, 0.0, 0.0];
                ub.fv[2] = [
                    imp.exposure[0] as f32,
                    imp.exposure[1] as f32,
                    imp.exposure[2] as f32,
                    0.0,
                ];
                batch.dispatch_raw(
                    "spk_overscan_add_mask",
                    &[(0, &m_buf), (4, dst_plane.buf.buffer())],
                    Some(&ub),
                    grid_2d(imp.w * imp.h),
                )?;
                batch.keep_bufs.push(m_buf);
            }
            cur = canvas;
        } else {
            self.overscan_layout = OverscanLayout::default();
        }

        // Camera lens blur + Halation (+ 2% factory lettering halation):
        let lens_sig = if self.pixel_size_um > 0.0 {
            self.params.camera.lens_blur_um / self.pixel_size_um
        } else {
            0.0
        };
        if lens_sig > 0.0 {
            cur = batch.blur_gaussian(&cur, [lens_sig; 3], 3.0, None, None, None)?;
        }
        cur = self.apply_halation_on_batch(&mut batch, &cur)?;
        if let Some(fac_in) = factory_exposure.take() {
            let saved = self.params.film_render.halation.clone();
            self.params.film_render.halation.halation_amount = 1.0;
            self.params.film_render.halation.scatter_amount = 1.0;
            self.params.film_render.halation.halation_spatial_scale = 1.0;
            self.params.film_render.halation.scatter_spatial_scale = 1.0;
            for c in 0..3 {
                self.params.film_render.halation.halation_strength[c] *= 0.02;
            }
            let fac_hal = self.apply_halation_on_batch(&mut batch, &fac_in);
            self.params.film_render.halation = saved;
            let fac_hal = fac_hal?;
            cur = batch.lincomb3(&cur, &fac_hal, [1.0; 3], [1.0; 3])?;
            batch.keep_pooled.push(fac_in.buf);
            batch.keep_pooled.push(fac_hal.buf);
        }

        // Fused `spk_log_curves`:
        if self.bw_active && self.params.io.scan_film && self.params.film.info.is_positive() {
            return Err(SpkError::InvalidParam(
                "black/white correction on directly scanned positive film is not supported".into(),
            ));
        }
        let log_e_film = backend.alloc_plane(cur.h, cur.w, 3);
        let mut cmy = backend.alloc_plane(cur.h, cur.w, 3);
        {
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    self.film_curve_k,
                    cur.pixels(),
                    self.film_curve_offs.0,
                    self.film_curve_offs.1,
                    self.film_curve_offs.2,
                ],
            );
            ub.set_vec3_row(0, [1.0, 1.0, 1.0]);
            batch.dispatch_raw(
                "spk_log_curves",
                &[
                    (0, cur.buf.buffer()),
                    (1, self.film_curve_buf.buffer()),
                    (4, log_e_film.buf.buffer()),
                    (5, cmy.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
        }
        if tap == PipelineTap::LogEFilm {
            batch.submit(gpu);
            return Ok(log_e_film);
        }

        // DIR couplers (`spk_couplers_correction` -> diffusion -> `spk_dir_finish`):
        if self.params.film_render.dir_couplers.active {
            let mut corr = backend.alloc_plane(cmy.h, cmy.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cmy.pixels());
            ub.set_u32(1, u32::from(self.params.film.info.is_positive()));
            ub.set_mat3_rows(0, &self.coupler_matrix_f32);
            ub.fv[3] = [
                self.coupler_dmax_f32[0],
                self.coupler_dmax_f32[1],
                self.coupler_dmax_f32[2],
                0.0,
            ];
            batch.dispatch_raw(
                "spk_couplers_correction",
                &[(0, cmy.buf.buffer()), (4, corr.buf.buffer())],
                Some(&ub),
                grid_2d(cmy.pixels()),
            )?;

            let dcp = &self.params.film_render.dir_couplers;
            if dcp.diffusion_size_um > 0.0 && self.pixel_size_um > 0.0 {
                let size_px = dcp.diffusion_size_um / self.pixel_size_um;
                let tail_px = dcp.diffusion_tail_um / self.pixel_size_um;
                let wt = dcp.diffusion_tail_weight;
                let mut comps = vec![BlurComponent {
                    weight: [1.0 - wt; 3],
                    sigma: [size_px; 3],
                }];
                comps.extend(exponential_components([tail_px; 3], [wt; 3], 3));
                let diffused = batch.blur_mixture(&corr, &comps, 3.0, None)?;
                batch.keep_pooled.push(corr.buf);
                corr = diffused;
            }

            let finished = backend.alloc_plane(log_e_film.h, log_e_film.w, 3);
            let mut ub_f = UniformBlock::default();
            ub_f.set_u32_slice(
                0,
                &[
                    self.film_curve_k,
                    log_e_film.pixels(),
                    self.coupler_curve_offs.0,
                    self.coupler_curve_offs.1,
                    self.coupler_curve_offs.2,
                ],
            );
            batch.dispatch_raw(
                "spk_dir_finish",
                &[
                    (0, log_e_film.buf.buffer()),
                    (1, self.coupler_curve_buf.as_ref().unwrap().buffer()),
                    (2, corr.buf.buffer()),
                    (4, finished.buf.buffer()),
                ],
                Some(&ub_f),
                grid_2d(log_e_film.pixels()),
            )?;
            batch.keep_pooled.push(corr.buf);
            batch.keep_pooled.push(cmy.buf);
            cmy = finished;
        }
        batch.keep_pooled.push(log_e_film.buf);

        // Film Grain (`node_grain`):
        cmy = self.apply_grain_on_batch(backend, &mut batch, &cmy, film_seed)?;
        batch.submit(gpu);
        Ok(cmy)
    }

    pub fn apply_grain_only(
        &mut self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        pre_grain_cmy: &ImagePlane,
    ) -> Result<ImagePlane, SpkError> {
        let film_seed = self.draw_film_seed();
        let mut batch = ExecBatch::new(backend, "spk-grain-only");
        let out = self.apply_grain_on_batch(backend, &mut batch, pre_grain_cmy, film_seed)?;
        batch.submit(gpu);
        Ok(out)
    }

    fn apply_grain_on_batch(
        &self,
        backend: &GpuBackend,
        batch: &mut ExecBatch<'_>,
        in_cmy: &ImagePlane,
        seed: u32,
    ) -> Result<ImagePlane, SpkError> {
        let g = &self.params.film_render.grain;
        if !g.active || g.amount <= 0.0 {
            return Ok(in_cmy.clone());
        }
        let grained = self.grain_realise_on_batch(backend, batch, in_cmy, seed)?;
        if (g.amount - 1.0).abs() < 1e-12 {
            return Ok(grained);
        }
        let mixed = batch.lincomb3(in_cmy, &grained, [1.0 - g.amount; 3], [g.amount; 3])?;
        batch.keep_pooled.push(grained.buf);
        Ok(mixed)
    }

    fn grain_realise_on_batch(
        &self,
        backend: &GpuBackend,
        batch: &mut ExecBatch<'_>,
        in_cmy: &ImagePlane,
        seed: u32,
    ) -> Result<ImagePlane, SpkError> {
        let g = &self.params.film_render.grain;
        let px = self.pixel_size_um.max(1e-6);
        let soft_sigma = if g.softness_um > 0.0 {
            g.softness_um / px
        } else {
            0.0
        };

        let finish_soften = |batch: &mut ExecBatch<'_>,
                             grained: ImagePlane|
         -> Result<ImagePlane, SpkError> {
            if soft_sigma > g.blur {
                let dev = batch.lincomb3(&grained, in_cmy, [1.0; 3], [-1.0; 3])?;
                let soft_dev = batch.blur_gaussian(&dev, [soft_sigma; 3], 3.0, None, None, None)?;
                let base = if g.blur > 0.0 {
                    batch.blur_gaussian(in_cmy, [g.blur; 3], 3.0, None, None, None)?
                } else {
                    in_cmy.clone()
                };
                let out = batch.lincomb3(&base, &soft_dev, [1.0; 3], [1.0; 3])?;
                batch.keep_pooled.push(dev.buf);
                batch.keep_pooled.push(soft_dev.buf);
                batch.keep_pooled.push(grained.buf);
                Ok(out)
            } else if g.blur > 0.0 && g.sublayers_active {
                let out = batch.blur_gaussian(&grained, [g.blur; 3], 3.0, None, None, None)?;
                batch.keep_pooled.push(grained.buf);
                Ok(out)
            } else if g.blur > MIN_EFFECTIVE_BLUR_SIGMA && !g.sublayers_active {
                let out = batch.blur_gaussian(&grained, [g.blur; 3], 3.0, None, None, None)?;
                batch.keep_pooled.push(grained.buf);
                Ok(out)
            } else {
                Ok(grained)
            }
        };

        if g.sublayers_active {
            let k = self.params.film.data.n_exposure;
            let mut dmax_layers = [[0.0; 3]; 3];
            let mut dmax_total = [0.0; 3];
            for sl in 0..3 {
                for ch in 0..3 {
                    dmax_layers[sl][ch] =
                        nanmax(&self.params.film.data.density_curves_layers, sl * 3 + ch, k, 9);
                    dmax_total[ch] += dmax_layers[sl][ch];
                }
            }
            let mut lp = [[0.0f32; 4]; 9];
            let mut sigma_particle = [[0.0; 3]; 3];
            let mut dye_clouds = false;
            for ch in 0..3 {
                for sl in 0..3 {
                    let frac = dmax_layers[sl][ch] / dmax_total[ch];
                    let dmin_l = frac * g.density_min[ch];
                    let dmax_l = dmax_layers[sl][ch] + dmin_l;
                    let area =
                        g.particle_area_um2 * g.particle_scale[ch] * g.particle_scale_layers[sl];
                    let n_part = px * px * frac / area;
                    let od = dmax_l / n_part;
                    sigma_particle[sl][ch] = if g.blur_dye_clouds_um > 0.0 {
                        g.blur_dye_clouds_um * od.sqrt()
                    } else {
                        0.0
                    };
                    dye_clouds |= sigma_particle[sl][ch] > MIN_EFFECTIVE_BLUR_SIGMA;
                    let col = ch * 3 + sl;
                    lp[col] = [
                        dmin_l as f32,
                        dmax_l as f32,
                        n_part as f32,
                        g.uniformity[ch] as f32,
                    ];
                }
            }

            let gt_buf = self.grain_tables_buf.as_ref().unwrap();
            let mut grain = if !dye_clouds {
                let out_g = backend.alloc_plane(in_cmy.h, in_cmy.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(
                    0,
                    &[
                        k as u32,
                        in_cmy.pixels(),
                        u32::from(self.params.film.info.is_positive()),
                        seed,
                        self.grain_offs.0,
                        self.grain_offs.1,
                        self.grain_offs.2,
                        0,
                    ],
                );
                ub.set_u32_slice(8, &self.grain_streams);
                for col in 0..9 {
                    ub.fv[col] = lp[col];
                }
                batch.dispatch_raw(
                    "spk_grain_layers",
                    &[
                        (0, in_cmy.buf.buffer()),
                        (1, gt_buf.buffer()),
                        (4, out_g.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(in_cmy.pixels()),
                )?;
                out_g
            } else {
                let mut acc_opt: Option<ImagePlane> = None;
                for sl in 0..3u32 {
                    let layer = backend.alloc_plane(in_cmy.h, in_cmy.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32_slice(
                        0,
                        &[
                            k as u32,
                            in_cmy.pixels(),
                            u32::from(self.params.film.info.is_positive()),
                            seed,
                            self.grain_offs.0,
                            self.grain_offs.1,
                            self.grain_offs.2,
                            sl,
                        ],
                    );
                    ub.set_u32_slice(8, &self.grain_streams);
                    for col in 0..9 {
                        ub.fv[col] = lp[col];
                    }
                    batch.dispatch_raw(
                        "spk_grain_layer_one",
                        &[
                            (0, in_cmy.buf.buffer()),
                            (1, gt_buf.buffer()),
                            (4, layer.buf.buffer()),
                        ],
                        Some(&ub),
                        grid_2d(in_cmy.pixels()),
                    )?;
                    let sig = [
                        if sigma_particle[sl as usize][0] > MIN_EFFECTIVE_BLUR_SIGMA {
                            sigma_particle[sl as usize][0]
                        } else {
                            0.0
                        },
                        if sigma_particle[sl as usize][1] > MIN_EFFECTIVE_BLUR_SIGMA {
                            sigma_particle[sl as usize][1]
                        } else {
                            0.0
                        },
                        if sigma_particle[sl as usize][2] > MIN_EFFECTIVE_BLUR_SIGMA {
                            sigma_particle[sl as usize][2]
                        } else {
                            0.0
                        },
                    ];
                    let next = match acc_opt.take() {
                        None => batch.blur_gaussian(&layer, sig, 3.0, Some(None), Some([1.0; 3]), None)?,
                        Some(prev) => {
                            let r = batch.blur_gaussian(
                                &layer,
                                sig,
                                3.0,
                                Some(Some(&prev)),
                                Some([1.0; 3]),
                                None,
                            )?;
                            batch.keep_pooled.push(prev.buf);
                            r
                        }
                    };
                    batch.keep_pooled.push(layer.buf);
                    acc_opt = Some(next);
                }
                acc_opt.unwrap()
            };

            let blur_px = g.micro_structure[0] / px;
            let micro_sigma = g.micro_structure[1] * 0.001 / px;
            if micro_sigma > 0.05 {
                let mut field = backend.alloc_plane(in_cmy.h, in_cmy.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(0, &[field.pixels(), seed, 100, 1]);
                ub.fv[0] = [1.0, micro_sigma as f32, 0.0, 0.0];
                batch.dispatch_raw(
                    "spk_lognormal_field",
                    &[(4, field.buf.buffer())],
                    Some(&ub),
                    grid_2d(field.pixels()),
                )?;
                if blur_px > MIN_EFFECTIVE_BLUR_SIGMA {
                    let bf = batch.blur_gaussian(&field, [blur_px; 3], 3.0, None, None, None)?;
                    batch.keep_pooled.push(field.buf);
                    field = bf;
                }
                let mult = backend.alloc_plane(grain.h, grain.w, 3);
                let mut ub_m = UniformBlock::default();
                ub_m.set_u32(0, grain.elements() as u32);
                batch.dispatch_raw(
                    "spk_mul",
                    &[
                        (0, grain.buf.buffer()),
                        (1, field.buf.buffer()),
                        (4, mult.buf.buffer()),
                    ],
                    Some(&ub_m),
                    grid_2d(grain.elements() as u32),
                )?;
                batch.keep_pooled.push(field.buf);
                batch.keep_pooled.push(grain.buf);
                grain = mult;
            }
            let shifted = batch.affine3(
                &grain,
                [1.0; 3],
                [-g.density_min[0], -g.density_min[1], -g.density_min[2]],
            )?;
            batch.keep_pooled.push(grain.buf);
            finish_soften(batch, shifted)
        } else {
            let nsub = g.n_sub_layers.max(1) as u32;
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(0, &[in_cmy.pixels(), nsub, seed, 0, 1, 2]);
            for ch in 0..3 {
                let dmax_c = self.params.film.density_max[ch] + g.density_min[ch];
                let mut n_part = px * px / (g.particle_area_um2 * g.particle_scale[ch]);
                if nsub > 1 {
                    n_part /= nsub as f64;
                }
                ub.fv[ch] = [
                    g.density_min[ch] as f32,
                    dmax_c as f32,
                    n_part as f32,
                    g.uniformity[ch] as f32,
                ];
            }
            let grain = backend.alloc_plane(in_cmy.h, in_cmy.w, 3);
            batch.dispatch_raw(
                "spk_grain_simple",
                &[(0, in_cmy.buf.buffer()), (4, grain.buf.buffer())],
                Some(&ub),
                grid_2d(in_cmy.pixels()),
            )?;
            let scaled = batch.affine3(
                &grain,
                [1.0 / (nsub as f64); 3],
                [-g.density_min[0], -g.density_min[1], -g.density_min[2]],
            )?;
            batch.keep_pooled.push(grain.buf);
            finish_soften(batch, scaled)
        }
    }

    // -----------------------------------------------------------------------
    // Stage 1B (`PRINT` -> `GpuImageHandle` or `Tap::PrintRgb`)
    // -----------------------------------------------------------------------

    fn compute_bw_line(&self, pc: &PrintConstants) -> (f64, f64, f64, f64) {
        if !self.bw_active
            || self.params.io.scan_film
            || self.params.print.info.is_positive()
        {
            return (1.0, 0.0, 0.0, 1.0);
        }
        let k = self.params.print.data.n_exposure;
        let develop_y = |log_raw: &[f64; 3]| -> f64 {
            let mut cmy = [0.0; 3];
            for c in 0..3 {
                let ys: Vec<f64> = (0..k)
                    .map(|i| self.params.print.data.density_curves[3 * i + c])
                    .collect();
                cmy[c] = interp_clamped(&self.params.print.data.log_exposure, &ys, log_raw[c]);
            }
            let mut acc = 0.0;
            for l in 0..NUM_WAVELENGTHS {
                let d = (self.scan_sc_host.base_density[l] as f32) as f64
                    + cmy[0] * ((self.scan_sc_host.channel_density[3 * l] as f32) as f64)
                    + cmy[1] * ((self.scan_sc_host.channel_density[3 * l + 1] as f32) as f64)
                    + cmy[2] * ((self.scan_sc_host.channel_density[3 * l + 2] as f32) as f64);
                acc += (-d * 3.321928094887362).exp2()
                    * ((self.scan_sc_host.illum_x_sens[3 * l + 1] as f32) as f64);
            }
            acc.max(0.0) + 1e-10
        };
        let y_black = develop_y(&pc.log_raw_black);
        let y_white = develop_y(&pc.log_raw_white);
        let mut white = self.white_level_lin;
        let mut black = self.black_level_lin;
        if self.params.scanner.black_correction && !self.params.scanner.white_correction {
            white = y_white;
        }
        if self.params.scanner.white_correction && !self.params.scanner.black_correction {
            black = y_black;
        }
        let m = (white - black) / (y_white - y_black + 1e-10);
        let q = black - m * y_black;
        (m, q, y_black, y_white)
    }

    fn minilab_enlarger_ep(
        &self,
        blob: &SpkrBlob,
        colour: &Colour,
        at: &PrintConstants,
    ) -> Result<[f32; 6], SpkError> {
        let en = &self.params.enlarger;
        if en.print_exposure == 1.0
            && en.y_filter_shift == 0.0
            && en.m_filter_shift == 0.0
            && en.preflash_exposure <= 0.0
        {
            return Ok([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
        }
        let owned_base;
        let base = if let Some(ref b) = self.base_print_constants {
            b
        } else {
            let mut rest = self.params.clone();
            rest.enlarger.print_exposure = 1.0;
            rest.enlarger.y_filter_shift = 0.0;
            rest.enlarger.m_filter_shift = 0.0;
            rest.enlarger.preflash_exposure = 0.0;
            owned_base = print_constants(colour, blob, &rest, &self.tc_lut_host, self.tc_lut_side)?;
            &owned_base
        };
        let midgray_fn = |pc: &PrintConstants| -> [f64; 3] {
            let mut m = [0.0; 3];
            for l in 0..NUM_WAVELENGTHS {
                let t = 10.0_f64.powf(-pc.density_spectral_midgray[l]) * pc.print_illuminant[l];
                if !t.is_finite() {
                    continue;
                }
                for c in 0..3 {
                    m[c] += t * pc.paper_sensitivity[3 * l + c];
                }
            }
            for c in 0..3 {
                m[c] *= pc.gain[c];
            }
            m
        };
        let m_at = midgray_fn(at);
        let m_rest = midgray_fn(base);
        let mut a_mid = [0.0; 3];
        for l in 0..NUM_WAVELENGTHS {
            let d = base.density_spectral_midgray[l] - base.spectral.base_density[l];
            let t = 10.0_f64.powf(-d);
            if !t.is_finite() {
                continue;
            }
            for c in 0..3 {
                a_mid[c] += t * self.di_consts.ixs[3 * l + c];
            }
        }
        let pe = en.print_exposure;
        let mut ep = [0.0f32; 6];
        for c in 0..3 {
            let r = m_rest[c].max(1e-12);
            ep[c] = (pe * m_at[c] / r) as f32;
            ep[3 + c] = (pe * at.offset[c] / r * a_mid[c]) as f32;
        }
        Ok(ep)
    }

    fn negative_hue_params_f32(
        &self,
        blob: &SpkrBlob,
        colour: &Colour,
        pc: &PrintConstants,
    ) -> Result<[f32; 60], SpkError> {
        let nh = &self.negative_hue;
        let mut offsets = [0.0; 3];
        if self.params.enlarger.y_filter_shift != 0.0 || self.params.enlarger.m_filter_shift != 0.0
        {
            let owned_base;
            let base = if let Some(ref b) = self.base_print_constants {
                b
            } else {
                let mut rest = self.params.clone();
                rest.enlarger.y_filter_shift = 0.0;
                rest.enlarger.m_filter_shift = 0.0;
                owned_base =
                    print_constants(colour, blob, &rest, &self.tc_lut_host, self.tc_lut_side)?;
                &owned_base
            };
            let midgray_fn = |p: &PrintConstants| -> [f64; 3] {
                let mut m = [0.0; 3];
                for l in 0..NUM_WAVELENGTHS {
                    let t = 10.0_f64.powf(-p.density_spectral_midgray[l]) * p.print_illuminant[l];
                    if !t.is_finite() {
                        continue;
                    }
                    for c in 0..3 {
                        m[c] += t * p.paper_sensitivity[3 * l + c];
                    }
                }
                for c in 0..3 {
                    m[c] *= p.gain[c];
                }
                m
            };
            let m_at = midgray_fn(pc);
            let m_rest = midgray_fn(base);
            for c in 0..3 {
                offsets[c] = -(m_at[c].max(1e-30) / m_rest[c].max(1e-30)).log10() / nh.gamma_ref[c];
            }
        }
        let mut p = [0.0f32; 60];
        for c in 0..3 {
            p[c] = (1.0 / nh.neutral[c]) as f32;
            p[4 + c] = nh.layer_lo[c] as f32;
            p[36 + c] = nh.layer_scale[c] as f32;
            p[27 + c] = offsets[c] as f32;
        }
        p[3] = (1.0 / NEG_HUE_LIGHTNESS) as f32;
        p[7] = NEG_HUE_WEIGHT_FLOOR as f32;
        for i in 0..9 {
            p[9 + i] = nh.scan_to_d65[i] as f32;
            p[18 + i] = nh.d65_to_scan[i] as f32;
        }
        p[30] = NEG_HUE_CHROMA_LO as f32;
        p[31] = (1.0 / (NEG_HUE_CHROMA_HI - NEG_HUE_CHROMA_LO)) as f32;
        p[32] = NEG_HUE_UNRELIABILITY as f32;
        p[33] = NEG_HUE_GAMUT_KNEE as f32;
        p[34] = nh.gamut_l_lo as f32;
        p[35] = ((NEG_HUE_GAMUT_LEVELS as f64 - 1.0)
            / (nh.gamut_l_hi - nh.gamut_l_lo).max(1e-6)) as f32;
        if self.params.film_render.overscan.active && self.overscan_layout.valid {
            let l = &self.overscan_layout;
            p[40] = 1.0;
            p[41] = l.canvas_w as f32;
            p[42] = 0.0;
            p[43] = l.px as f32;
            for i in 0..4 {
                p[44 + i] = l.a_mat[i] as f32;
            }
            p[48] = l.cs as f32;
            p[49] = l.ct as f32;
            p[50] = l.cu as f32;
            p[51] = l.cv as f32;
            p[52] = l.gate_s0 as f32;
            p[53] = l.gate_t0 as f32;
            p[54] = l.gate_along as f32;
            p[55] = l.gate_across as f32;
            p[56] = l.pair_adv as f32;
        }
        Ok(p)
    }

    pub fn run_print_to_handle(
        &mut self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        blob: &SpkrBlob,
        colour: &Colour,
        cmy_in: &ImagePlane,
        stamp: String,
    ) -> Result<GpuImageHandle, SpkError> {
        let mut batch = ExecBatch::new(backend, "spk-print");
        let (final_plane, defer_cctf) =
            self.record_print_passes(backend, gpu, blob, colour, cmy_in, &mut batch, true)?;
        let handle = backend.encode_output_texture(
            &mut batch,
            &final_plane,
            &self.output_matrix_transposed,
            defer_cctf,
            self.output_cctf_mode,
            stamp,
        )?;
        batch.submit(gpu);
        Ok(handle)
    }

    pub fn run_print_to_plane(
        &mut self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        blob: &SpkrBlob,
        colour: &Colour,
        cmy_in: &ImagePlane,
    ) -> Result<ImagePlane, SpkError> {
        let mut batch = ExecBatch::new(backend, "spk-print-plane");
        let (final_plane, _) =
            self.record_print_passes(backend, gpu, blob, colour, cmy_in, &mut batch, false)?;
        batch.submit(gpu);
        Ok(final_plane)
    }

    fn record_print_passes<'b>(
        &mut self,
        backend: &'b GpuBackend,
        gpu: &GpuContext,
        blob: &SpkrBlob,
        colour: &Colour,
        cmy_in: &ImagePlane,
        batch: &mut ExecBatch<'b>,
        defer_cctf_to_texture: bool,
    ) -> Result<(ImagePlane, bool), SpkError> {
        if self.pixel_size_um <= 0.0 {
            return Err(SpkError::Other(
                "run_print called before pixel_size_um was initialized".into(),
            ));
        }

        let print_seed = {
            let glare = &self.params.print_render.glare;
            if glare.active && glare.percent * glare.amount > 0.0 {
                self.fresh_seed()
            } else {
                0
            }
        };

        let mut pc_opt: Option<PrintConstants> = None;
        let mut print_rows = SpectralRowsHost {
            n: 1,
            chd: vec![0.0; 3],
            base: vec![0.0; 1],
            ixs: vec![0.0; 3],
        };
        let mut print_gain = [1.0; 3];
        let mut print_offset = [0.0; 3];
        let mut print_exposure_gain = [1.0; 3];
        let mut bw_m_q = (1.0, 0.0);

        if !self.params.io.scan_film && !self.di_active {
            let en = &self.params.enlarger;
            let pc = if en.y_filter_shift == 0.0
                && en.m_filter_shift == 0.0
                && en.preflash_exposure == 0.0
            {
                if let Some(ref base_pc) = self.base_print_constants {
                    base_pc.clone()
                } else {
                    print_constants(colour, blob, &self.params, &self.tc_lut_host, self.tc_lut_side)?
                }
            } else {
                print_constants(colour, blob, &self.params, &self.tc_lut_host, self.tc_lut_side)?
            };
            print_rows = SpectralRowsHost::from_constants(&pc.spectral);
            print_gain = pc.gain;
            print_offset = pc.offset;
            let (m, q, y_black, y_white) = self.compute_bw_line(&pc);
            bw_m_q = (m, q);
            let bw_gain = print_exposure_bw_gain(
                &self.params,
                y_black,
                y_white,
                self.black_level_lin,
                self.white_level_lin,
            );
            print_exposure_gain = [self.params.enlarger.print_exposure * bw_gain; 3];
            pc_opt = Some(pc);
        }

        let overscan_on = self.params.film_render.overscan.active;
        let overscan_p_buf = if overscan_on {
            if !self.overscan_layout.valid && cmy_in.w > 0 && cmy_in.h > 0 && self.geometry_in_h > 0 && self.geometry_in_w > 0 {
                let _ = self.reconstruct_overscan_layout(
                    blob,
                    colour,
                    self.geometry_in_h,
                    self.geometry_in_w,
                );
            }
            if self.overscan_layout.valid {
                refresh_overscan_base_rgb(&mut self.overscan_layout, &self.params, colour, blob);
                let p_block = self.overscan_layout.to_params_block();
                Some(backend.pool.create_temp_storage(&p_block, "spk-print-os-p"))
            } else {
                None
            }
        } else {
            None
        };

        let mut cur = cmy_in.clone();
        if let Some(ref p_buf) = overscan_p_buf {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            batch.dispatch_raw(
                "spk_overscan_film_present",
                &[(0, cur.buf.buffer()), (1, p_buf), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }

        // Branch A: Cineon Digital Intermediate (`di_active`):
        if self.di_active {
            let log_t = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub_s = UniformBlock::default();
            ub_s.set_u32_slice(
                0,
                &[
                    cur.pixels(),
                    self.di_rows_host.n,
                    0,
                    self.di_spectral_offs.0,
                    self.di_spectral_offs.1,
                    self.di_spectral_offs.2,
                ],
            );
            ub_s.set_vec3_row(0, [1.0, 1.0, 1.0]);
            ub_s.set_vec3_row(1, [0.0, 0.0, 0.0]);
            batch.dispatch_raw(
                "spk_spectral_epilogue",
                &[
                    (0, cur.buf.buffer()),
                    (1, self.di_spectral_buf.as_ref().unwrap().buffer()),
                    (4, log_t.buf.buffer()),
                ],
                Some(&ub_s),
                grid_2d(cur.pixels()),
            )?;

            let positive = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub_c = UniformBlock::default();
            ub_c.set_u32_slice(
                0,
                &[
                    self.di_consts.curve.k as u32,
                    cur.pixels(),
                    self.di_curve_offs.0,
                    self.di_curve_offs.1,
                    self.di_curve_offs.2,
                ],
            );
            batch.dispatch_raw(
                "spk_curves",
                &[
                    (0, log_t.buf.buffer()),
                    (1, self.di_curve_buf.as_ref().unwrap().buffer()),
                    (4, positive.buf.buffer()),
                ],
                Some(&ub_c),
                grid_2d(cur.pixels()),
            )?;
            batch.keep_pooled.push(log_t.buf);

            let live = di_live_offsets(&self.params);
            let mut p = [0.0f32; 42];
            for i in 0..9 {
                p[i] = self.di_consts.matrix[i] as f32;
                p[12 + i] = self.di_consts.to_lms[i] as f32;
                p[21 + i] = self.di_consts.from_lms[i] as f32;
            }
            for i in 0..3 {
                p[9 + i] = live[i] as f32;
            }
            p[30] = if self.params.io.digital_intermediate_blue_compensation {
                1.0
            } else {
                0.0
            };
            p[31] = self.di_consts.blue_delta_deg as f32;
            p[32] = self.di_consts.blue_kappa as f32;
            p[33] = DI_BLUE_HUE_CENTRE as f32;
            p[34] = DI_BLUE_HUE_HALF_WIDTH as f32;
            p[35] = DI_BLUE_CHROMA_LO as f32;
            p[36] = DI_BLUE_CHROMA_HI as f32;
            p[37] = DI_CINEON_WHITE as f32;
            p[38] = DI_CINEON_PER_DECADE as f32;
            p[39] = DI_CINEON_MAX as f32;
            p[40] = self.di_consts.positive_floor as f32;
            p[41] = di_cineon_black_offset() as f32;

            if let Some(pb) = overscan_p_buf {
                let di_lin = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub_d = UniformBlock::default();
                ub_d.set_u32(0, positive.pixels());
                ub_d.set_u32(1, 1); // output linear ProPhoto RGB before Cineon 10-bit Log encode
                ub_d.set_f32_slice(0, &p);
                batch.dispatch_raw(
                    "spk_di_encode",
                    &[(0, positive.buf.buffer()), (4, di_lin.buf.buffer())],
                    Some(&ub_d),
                    grid_2d(positive.pixels()),
                )?;
                batch.keep_pooled.push(positive.buf);

                // Composite overscan sprocket holes, wall scatter, and carrier in linear ProPhoto RGB:
                let di_lit = backend.alloc_plane(di_lin.h, di_lin.w, 3);
                let mut ub_l = UniformBlock::default();
                ub_l.set_u32(0, di_lin.pixels());
                batch.dispatch_raw(
                    "spk_overscan_light",
                    &[(0, di_lin.buf.buffer()), (1, &pb), (4, di_lit.buf.buffer())],
                    Some(&ub_l),
                    grid_2d(di_lin.pixels()),
                )?;
                batch.keep_pooled.push(di_lin.buf);
                batch.keep_bufs.push(pb);

                // Encode linear ProPhoto RGB (including overscan border/holes) to normalized 10-bit Cineon Log:
                let out_di = backend.alloc_plane(di_lit.h, di_lit.w, 3);
                let mut ub_c = UniformBlock::default();
                ub_c.set_u32(0, di_lit.pixels());
                ub_c.fv[0] = [
                    DI_CINEON_WHITE as f32,
                    DI_CINEON_PER_DECADE as f32,
                    DI_CINEON_MAX as f32,
                    di_cineon_black_offset() as f32,
                ];
                batch.dispatch_raw(
                    "spk_di_cineon_log",
                    &[(0, di_lit.buf.buffer()), (4, out_di.buf.buffer())],
                    Some(&ub_c),
                    grid_2d(di_lit.pixels()),
                )?;
                batch.keep_pooled.push(di_lit.buf);
                return Ok((out_di, false));
            }

            let out_di = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub_d = UniformBlock::default();
            ub_d.set_u32(0, positive.pixels());
            ub_d.set_f32_slice(0, &p);
            batch.dispatch_raw(
                "spk_di_encode",
                &[(0, positive.buf.buffer()), (4, out_di.buf.buffer())],
                Some(&ub_d),
                grid_2d(positive.pixels()),
            )?;
            batch.keep_pooled.push(positive.buf);
            return Ok((out_di, false));
        }

        let negative = cur.clone();
        let cm = &self.params.print_render.contrast_mask;
        let mask_wanted = cm.active
            && (cm.highlights > 0.0 || cm.shadows > 0.0)
            && !self.params.io.scan_film
            && !self.params.print.info.is_positive()
            && !self.params.debug.lut_mode;

        let fused_optical = !self.minilab_active
            && !self.params.io.scan_film
            && !mask_wanted
            && !self.scan_hdr.active;

        if fused_optical {
            let pc = pc_opt.as_ref().unwrap();
            let mut tables_vec = Vec::new();
            let (pchd, pbase, pixs) = print_rows.pack_with_offsets(&mut tables_vec);
            let (cxa, cinv, cy) = pack_interp_f32(&self.print_curve_host, &mut tables_vec);
            let (schd, sbase, sixs) = self.scan_rows_host.pack_with_offsets(&mut tables_vec);
            let t_buf = backend
                .pool
                .create_temp_storage(&tables_vec, "spk-print-fused-tables");

            let nh_p = if self.negative_hue_active {
                self.negative_hue_params_f32(blob, colour, pc)?
            } else {
                [0.0f32; 60]
            };
            let e_arr = [
                print_gain[0] as f32,
                print_gain[1] as f32,
                print_gain[2] as f32,
                print_offset[0] as f32,
                print_offset[1] as f32,
                print_offset[2] as f32,
                print_exposure_gain[0] as f32,
                print_exposure_gain[1] as f32,
                print_exposure_gain[2] as f32,
            ];
            let nh_buf_ref = self
                .negative_hue_buf
                .as_ref()
                .unwrap_or(&backend.dummy_f32);

            let out_xyz = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    cur.pixels(),
                    print_rows.n,
                    self.print_curve_k,
                    NEG_HUE_LAYER_SAMPLES,
                    u32::from(self.negative_hue_active),
                    NEG_HUE_GAMUT_HUES,
                    NEG_HUE_GAMUT_LEVELS,
                    NEG_HUE_MAP_SIDE,
                    self.scan_rows_host.n,
                    pchd,
                    pbase,
                    pixs,
                    cxa,
                    cinv,
                    cy,
                    schd,
                    sbase,
                    sixs,
                    self.negative_hue_offs.0,
                    self.negative_hue_offs.1,
                    self.negative_hue_offs.2,
                ],
            );
            ub.set_f32_slice(0, &e_arr);
            ub.set_f32_slice(12, &nh_p);
            batch.dispatch_raw(
                "spk_print_fused",
                &[
                    (0, cur.buf.buffer()),
                    (1, &t_buf),
                    (2, nh_buf_ref.buffer()),
                    (4, out_xyz.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            batch.keep_bufs.push(t_buf);
            cur = out_xyz;
        } else {
            if self.minilab_active {
                let mut s2_vec = Vec::new();
                let (di_chd, di_base, di_ixs) = self.di_rows_host.pack_with_offsets(&mut s2_vec);
                let (di_xa, di_inv, di_y) = pack_interp_f32(&self.di_consts.curve, &mut s2_vec);
                let (p_chd, p_base, p_ixs) = print_rows.pack_with_offsets(&mut s2_vec);
                let (p_xa, p_inv, p_y) = pack_interp_f32(&self.print_curve_host, &mut s2_vec);
                let s2_buf = backend
                    .pool
                    .create_temp_storage(&s2_vec, "spk-minilab-tables");

                let pc = pc_opt.as_ref().unwrap();
                let ep = self.minilab_enlarger_ep(blob, colour, pc)?;
                let pe = [
                    print_gain[0] as f32,
                    print_gain[1] as f32,
                    print_gain[2] as f32,
                    print_offset[0] as f32,
                    print_offset[1] as f32,
                    print_offset[2] as f32,
                    print_exposure_gain[0] as f32,
                    print_exposure_gain[1] as f32,
                    print_exposure_gain[2] as f32,
                ];
                let mut lo_guard = [
                    self.minilab_lo[0],
                    self.minilab_lo[1],
                    self.minilab_lo[2],
                    (MINILAB_TOE_DENSITY_LO / DI_CINEON_NEG_GAMMA) as f32,
                    (DI_CINEON_NEG_GAMMA / (MINILAB_TOE_DENSITY_HI - MINILAB_TOE_DENSITY_LO))
                        as f32,
                ];
                if std::env::var("SPK_MINILAB_TOE_GUARD")
                    .map(|v| v == "0")
                    .unwrap_or(false)
                {
                    lo_guard[4] = 0.0;
                }

                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(
                    0,
                    &[
                        cur.pixels(),
                        self.di_rows_host.n,
                        self.di_consts.curve.k as u32,
                        self.minilab_side,
                        print_rows.n,
                        self.print_curve_k,
                        di_chd,
                        di_base,
                        di_ixs,
                        di_xa,
                        di_inv,
                        di_y,
                        p_chd,
                        p_base,
                        p_ixs,
                        p_xa,
                        p_inv,
                        p_y,
                    ],
                );
                ub.set_f32_slice(0, &ep);
                ub.set_f32_slice(8, &pe);
                ub.set_f32_slice(20, &lo_guard);
                ub.set_vec3_row(7, self.minilab_inv);
                batch.dispatch_raw(
                    "spk_minilab",
                    &[
                        (0, cur.buf.buffer()),
                        (1, self.minilab_lut_buf.as_ref().unwrap().buffer()),
                        (2, &s2_buf),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                batch.keep_bufs.push(s2_buf);
                cur = next;
            } else if !self.params.io.scan_film {
                let pc = pc_opt.as_ref().unwrap();
                if mask_wanted {
                    // Contrast mask requires a small grid reduction readback (`gw * gh`), then continues batching:
                    cur = self.run_contrast_mask_enlarger(
                        backend,
                        gpu,
                        batch,
                        &cur,
                        pc,
                        &print_gain,
                        &print_offset,
                    )?;
                } else {
                    let mut pr_vec = Vec::new();
                    let (c_o, b_o, i_o) = print_rows.pack_with_offsets(&mut pr_vec);
                    let pr_buf = backend.pool.create_temp_storage(&pr_vec, "spk-enlarger-sc");
                    let next = backend.alloc_plane(cur.h, cur.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32_slice(0, &[cur.pixels(), print_rows.n, 0, c_o, b_o, i_o]);
                    ub.set_vec3_row(
                        0,
                        [
                            print_gain[0] as f32,
                            print_gain[1] as f32,
                            print_gain[2] as f32,
                        ],
                    );
                    ub.set_vec3_row(
                        1,
                        [
                            print_offset[0] as f32,
                            print_offset[1] as f32,
                            print_offset[2] as f32,
                        ],
                    );
                    batch.dispatch_raw(
                        "spk_spectral_epilogue",
                        &[(0, cur.buf.buffer()), (1, &pr_buf), (4, next.buf.buffer())],
                        Some(&ub),
                        grid_2d(cur.pixels()),
                    )?;
                    batch.keep_bufs.push(pr_buf);
                    cur = next;
                }

                // Print exposure:
                {
                    let next = backend.alloc_plane(cur.h, cur.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32(0, cur.elements() as u32);
                    ub.set_vec3_row(
                        0,
                        [
                            print_exposure_gain[0] as f32,
                            print_exposure_gain[1] as f32,
                            print_exposure_gain[2] as f32,
                        ],
                    );
                    batch.dispatch_raw(
                        "spk_print_exposure",
                        &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                        Some(&ub),
                        grid_2d(cur.elements() as u32),
                    )?;
                    cur = next;
                }

                // Paper curves:
                {
                    let next = backend.alloc_plane(cur.h, cur.w, 3);
                    let mut ub = UniformBlock::default();
                    ub.set_u32_slice(
                        0,
                        &[
                            self.print_curve_k,
                            cur.pixels(),
                            self.print_curve_offs.0,
                            self.print_curve_offs.1,
                            self.print_curve_offs.2,
                        ],
                    );
                    batch.dispatch_raw(
                        "spk_curves",
                        &[
                            (0, cur.buf.buffer()),
                            (1, self.print_curve_buf.as_ref().unwrap().buffer()),
                            (4, next.buf.buffer()),
                        ],
                        Some(&ub),
                        grid_2d(cur.pixels()),
                    )?;
                    cur = next;
                }
            }

            // Scanner spectral integral (`node_scan_spectral`):
            if self.scan_hdr.active {
                let expanded = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32(0, cur.pixels());
                ub.set_f32_slice(0, &self.scan_hdr_table_f32);
                batch.dispatch_raw(
                    "spk_scan_hdr_expand",
                    &[(0, cur.buf.buffer()), (4, expanded.buf.buffer())],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                cur = expanded;
            }
            {
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(
                    0,
                    &[
                        cur.pixels(),
                        self.scan_rows_host.n,
                        1, // linear out
                        self.scan_spectral_offs.0,
                        self.scan_spectral_offs.1,
                        self.scan_spectral_offs.2,
                    ],
                );
                ub.set_vec3_row(0, [1.0, 1.0, 1.0]);
                ub.set_vec3_row(1, [0.0, 0.0, 0.0]);
                batch.dispatch_raw(
                    "spk_spectral_epilogue",
                    &[
                        (0, cur.buf.buffer()),
                        (1, self.scan_spectral_buf.buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                cur = next;
            }

            if self.negative_hue_active {
                let pc = pc_opt.as_ref().unwrap();
                let nh_p = self.negative_hue_params_f32(blob, colour, pc)?;
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub = UniformBlock::default();
                ub.set_u32_slice(
                    0,
                    &[
                        cur.pixels(),
                        NEG_HUE_LAYER_SAMPLES,
                        NEG_HUE_GAMUT_HUES,
                        NEG_HUE_GAMUT_LEVELS,
                        NEG_HUE_MAP_SIDE,
                        self.negative_hue_offs.0,
                        self.negative_hue_offs.1,
                        self.negative_hue_offs.2,
                    ],
                );
                ub.set_f32_slice(0, &nh_p);
                batch.dispatch_raw(
                    "spk_negative_hue",
                    &[
                        (0, negative.buf.buffer()),
                        (1, cur.buf.buffer()),
                        (2, self.negative_hue_buf.as_ref().unwrap().buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub),
                    grid_2d(cur.pixels()),
                )?;
                cur = next;
            }
        }

        // Black/white correction:
        if self.bw_active && !(self.params.io.scan_film && !self.params.film.info.is_positive()) {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            ub.fv[0] = [bw_m_q.0 as f32, bw_m_q.1 as f32, 0.0, 0.0];
            batch.dispatch_raw(
                "spk_bw_correct",
                &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }

        // Print Glare:
        let glare = self.params.print_render.glare.clone();
        let glare_pct = glare.percent * glare.amount;
        if !self.params.io.scan_film && glare.active && glare_pct > 0.0 {
            let mut field = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(0, &[field.pixels(), print_seed, 200, 0]);
            ub.fv[0] = [glare_pct as f32, (glare.roughness * glare_pct) as f32, 0.0, 0.0];
            batch.dispatch_raw(
                "spk_lognormal_field",
                &[(4, field.buf.buffer())],
                Some(&ub),
                grid_2d(field.pixels()),
            )?;
            if glare.blur > 0.0 {
                let sig = glare.blur * self.tier_ratio() * glare.amount.max(0.0).sqrt();
                let bf = batch.blur_gaussian(&field, [sig; 3], 3.0, None, None, None)?;
                batch.keep_pooled.push(field.buf);
                field = bf;
            }
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub_g = UniformBlock::default();
            ub_g.set_u32(0, cur.elements() as u32);
            ub_g.set_vec3_row(0, self.glare_illuminant_f32);
            batch.dispatch_raw(
                "spk_glare_add",
                &[
                    (0, cur.buf.buffer()),
                    (1, field.buf.buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub_g),
                grid_2d(cur.elements() as u32),
            )?;
            batch.keep_pooled.push(field.buf);
            cur = next;
        }

        // XYZ -> RGB + CAM16-UCS / OkLch gamut compression (fused!):
        if self.cam16_active {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    cur.pixels(),
                    self.cam16_nl,
                    self.cam16_nh,
                    u32::from(self.cam16_lightness),
                ],
            );
            ub.set_mat3_rows(0, &self.cam16_m2x_row);
            ub.set_mat3_rows(3, &self.cam16_m2r_row);
            ub.set_mat3_rows(6, &self.xyz_to_rgb_transposed);
            ub.set_f32_slice(36, &self.cam16_k_f32);
            batch.dispatch_raw(
                "spk_xyz_cam16_compress_fused",
                &[
                    (0, cur.buf.buffer()),
                    (1, self.cam16_cmax_buf.as_ref().unwrap().buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        } else if self.oklch_active {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    cur.pixels(),
                    self.oklch_nl,
                    self.oklch_nh,
                    self.oklch_lc_mode,
                ],
            );
            ub.set_mat3_rows(0, &self.oklch_m2x_row);
            ub.set_mat3_rows(3, &self.oklch_m2r_row);
            ub.set_mat3_rows(6, &self.xyz_to_rgb_transposed);
            ub.set_f32_slice(36, &self.oklch_k_f32);
            ub.set_mat3_rows(12, &self.oklch_m2_inv_row);
            ub.set_mat3_rows(15, &self.oklch_m1_inv_row);
            batch.dispatch_raw(
                "spk_xyz_oklch_compress_fused",
                &[
                    (0, cur.buf.buffer()),
                    (1, self.oklch_cmax_buf.as_ref().unwrap().buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        } else {
            cur = batch.matmul3_transposed(&cur, &self.xyz_to_rgb_transposed)?;
        }

        // Slide HDR scale:
        if self.scan_hdr.active
            && !self.scan_hdr.stretch
            && (self.scan_hdr.output_scale - 1.0).abs() > 1e-12
        {
            cur = batch.matmul3_transposed(&cur, &self.scan_hdr_scale_f32)?;
        }

        // Scanner lens blur + Unsharp mask:
        if self.params.scanner.lens_blur > 0.0 {
            cur = batch.blur_gaussian(
                &cur,
                [self.params.scanner.lens_blur; 3],
                3.0,
                None,
                None,
                None,
            )?;
        }
        let us_sigma = self.params.scanner.unsharp_mask[0] * self.tier_ratio();
        let us_amount = self.params.scanner.unsharp_mask[1];
        if us_sigma > 0.0 && us_amount > 0.0 {
            let mix = BlurMix {
                x: &cur,
                a: [1.0 + us_amount; 3],
                b: [-us_amount; 3],
            };
            cur = batch.blur_gaussian(&cur, [us_sigma; 3], 3.0, None, None, Some(&mix))?;
        }

        // Overscan sprocket holes & carrier view (`spk_overscan_light`):
        if let Some(ref p_buf) = overscan_p_buf {
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            batch.dispatch_raw(
                "spk_overscan_light",
                &[(0, cur.buf.buffer()), (1, p_buf), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }

        // Extended Dynamic Range (`spk_edr` / `spk_edr_weighted`):
        if self.params.print_render.edr_enabled && !self.params.io.scan_film {
            let edr_lut = self.edr_lut_buf.as_ref().ok_or_else(|| {
                SpkError::Other("EDR enabled without calibrated LUT".into())
            })?;
            if let Some(ref p_buf) = overscan_p_buf {
                let cov = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub_c = UniformBlock::default();
                ub_c.set_u32(0, cur.pixels());
                batch.dispatch_raw(
                    "spk_overscan_picture_weight",
                    &[(1, p_buf), (4, cov.buf.buffer())],
                    Some(&ub_c),
                    grid_2d(cur.pixels()),
                )?;
                let edge_sig = self.edr_edge_sigma();
                let w_plane = if edge_sig > 0.0 {
                    let b = batch.blur_gaussian(&cov, [edge_sig; 3], 3.0, None, None, None)?;
                    batch.keep_pooled.push(cov.buf);
                    b
                } else {
                    cov
                };
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub_e = UniformBlock::default();
                ub_e.set_u32(0, cur.pixels());
                ub_e.set_f32_slice(0, &self.edr_params_f32);
                batch.dispatch_raw(
                    "spk_edr_weighted",
                    &[
                        (0, cur.buf.buffer()),
                        (1, p_buf),
                        (2, edr_lut.buffer()),
                        (3, w_plane.buf.buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub_e),
                    grid_2d(cur.pixels()),
                )?;
                batch.keep_pooled.push(w_plane.buf);
                cur = next;
            } else {
                let next = backend.alloc_plane(cur.h, cur.w, 3);
                let mut ub_e = UniformBlock::default();
                ub_e.set_u32(0, cur.pixels());
                ub_e.set_f32_slice(0, &self.edr_params_f32);
                batch.dispatch_raw(
                    "spk_edr",
                    &[
                        (0, cur.buf.buffer()),
                        (1, edr_lut.buffer()),
                        (4, next.buf.buffer()),
                    ],
                    Some(&ub_e),
                    grid_2d(cur.pixels()),
                )?;
                cur = next;
            }
        }

        if let Some(pb) = overscan_p_buf {
            batch.keep_bufs.push(pb);
        }

        // Output CCTF:
        if self.params.io.output_cctf_encoding {
            if defer_cctf_to_texture {
                return Ok((cur, true));
            }
            let next = backend.alloc_plane(cur.h, cur.w, 3);
            let mut ub = UniformBlock::default();
            ub.set_u32(0, cur.pixels());
            ub.set_u32(1, self.output_cctf_mode);
            ub.set_mat3_rows(0, &self.output_matrix_transposed);
            batch.dispatch_raw(
                "spk_cctf_encode_matrix",
                &[(0, cur.buf.buffer()), (4, next.buf.buffer())],
                Some(&ub),
                grid_2d(cur.pixels()),
            )?;
            cur = next;
        }
        Ok((cur, false))
    }

    fn run_contrast_mask_enlarger<'b>(
        &self,
        backend: &'b GpuBackend,
        gpu: &GpuContext,
        batch: &mut ExecBatch<'b>,
        cmy: &ImagePlane,
        pc: &PrintConstants,
        print_gain: &[f64; 3],
        print_offset: &[f64; 3],
    ) -> Result<ImagePlane, SpkError> {
        let cm = &self.params.print_render.contrast_mask;
        let mid = if pc.has_comp {
            &pc.density_spectral_midgray_comp
        } else {
            &pc.density_spectral_midgray
        };
        let mut a_ref = [0.0; 3];
        for l in 0..NUM_WAVELENGTHS {
            let t = 10.0_f64.powf(-mid[l]);
            if !t.is_finite() {
                continue;
            }
            for c in 0..3 {
                a_ref[c] += t * pc.spectral.illum_x_sens[3 * l + c];
            }
        }
        for c in 0..3 {
            a_ref[c] *= print_gain[c];
            if !(a_ref[c] > 0.0) {
                return Err(SpkError::Other(
                    "contrast mask: mid-grey reference exposure not positive".into(),
                ));
            }
        }
        let room_for = |amount: f64| -> f64 {
            let l = 6.0_f64;
            let r = 4.0_f64;
            let delta = amount * l / (l * l - amount * amount).sqrt();
            let t = (r - delta).max(1e-3);
            r * t / (r * r - t * t).sqrt()
        };
        let p = [
            print_gain[0] as f32,
            print_gain[1] as f32,
            print_gain[2] as f32,
            (1.0 / a_ref[0]) as f32,
            (1.0 / a_ref[1]) as f32,
            (1.0 / a_ref[2]) as f32,
            print_offset[0] as f32,
            print_offset[1] as f32,
            print_offset[2] as f32,
            (-cm.core) as f32,
            (if cm.highlights > 0.0 {
                room_for(cm.highlights)
            } else {
                1.0
            }) as f32,
            if cm.highlights > 0.0 { 1.0 } else { 0.0 },
            cm.core as f32,
            (if cm.shadows > 0.0 {
                room_for(cm.shadows)
            } else {
                1.0
            }) as f32,
            if cm.shadows > 0.0 { 1.0 } else { 0.0 },
            6.0f32,
        ];

        let long_edge = cmy.w.max(cmy.h);
        let wanted = ((4.0 / cm.scale.max(1e-4)).ceil() as u32).max(512);
        let cells = wanted.min(long_edge);
        let gw = (((cmy.w as f64) * (cells as f64) / (long_edge as f64)).round() as u32).max(1);
        let gh = (((cmy.h as f64) * (cells as f64) / (long_edge as f64)).round() as u32).max(1);

        let mut sc_vec = Vec::with_capacity(NUM_WAVELENGTHS * 7);
        let chd_off = 0u32;
        sc_vec.extend(pc.spectral.channel_density.iter().map(|&v| v as f32));
        let base_off = sc_vec.len() as u32;
        sc_vec.extend(pc.spectral.base_density.iter().map(|&v| v as f32));
        let ixs_off = sc_vec.len() as u32;
        sc_vec.extend(pc.spectral.illum_x_sens.iter().map(|&v| v as f32));
        let sc_buf = backend.pool.create_temp_storage(&sc_vec, "spk-cmask-sc");
        let grid_buf = backend.pool.alloc((gw as u64) * (gh as u64) * 4);

        let mut ub_r = UniformBlock::default();
        ub_r.set_u32_slice(
            0,
            &[
                cmy.w,
                cmy.h,
                gw,
                gh,
                NUM_WAVELENGTHS as u32,
                chd_off,
                base_off,
                ixs_off,
            ],
        );
        ub_r.set_f32_slice(0, &p);
        batch.dispatch_raw(
            "spk_mask_reduce",
            &[
                (0, cmy.buf.buffer()),
                (1, &sc_buf),
                (4, grid_buf.buffer()),
            ],
            Some(&ub_r),
            grid_2d(gw * gh),
        )?;

        let old_batch = std::mem::replace(batch, ExecBatch::new(backend, "spk-cmask-post"));
        old_batch.submit(gpu);

        let gx_f32 = backend.read_buffer_f32(gpu, grid_buf.buffer(), (gw * gh) as usize)?;
        let x_grid: Vec<f64> = gx_f32.iter().map(|&v| v as f64).collect();
        let sigma = (cm.scale * (cells as f64)).max(0.5);
        let b_grid = host_clamped_gaussian_2d(&x_grid, gw as usize, gh as usize, sigma);
        let mut coef = vec![0.0f32; 2 * x_grid.len()];
        for (i, &bv) in b_grid.iter().enumerate() {
            coef[2 * i] = 0.0;
            coef[2 * i + 1] = bv as f32;
        }
        let coef_buf = backend
            .pool
            .create_temp_storage(&coef, "spk-cmask-coef");

        let out = backend.alloc_plane(cmy.h, cmy.w, 3);
        let mut ub_e = UniformBlock::default();
        ub_e.set_u32_slice(
            0,
            &[
                cmy.pixels(),
                NUM_WAVELENGTHS as u32,
                cmy.w,
                cmy.h,
                0,
                gw,
                gh,
                chd_off,
                base_off,
                ixs_off,
            ],
        );
        ub_e.set_f32_slice(0, &p);
        batch.dispatch_raw(
            "spk_mask_epilogue",
            &[
                (0, cmy.buf.buffer()),
                (1, &sc_buf),
                (2, &coef_buf),
                (4, out.buf.buffer()),
            ],
            Some(&ub_e),
            grid_2d(cmy.pixels()),
        )?;
        batch.keep_bufs.push(coef_buf);
        batch.keep_bufs.push(sc_buf);
        Ok(out)
    }

    pub fn apply_print_lut_to_handle(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        cmy_in: &ImagePlane,
        lut: &PrintLut,
        lut_gpu_buf: &PooledBuffer,
        stamp: String,
    ) -> Result<GpuImageHandle, SpkError> {
        let mut batch = ExecBatch::new(backend, "spk-preview-lut");
        let p3_encoded = backend.alloc_plane(cmy_in.h, cmy_in.w, 3);
        let mut ub = UniformBlock::default();
        ub.set_u32(0, cmy_in.pixels());
        ub.set_u32(1, lut.size);
        ub.set_vec3_row(0, lut.lo);
        ub.set_vec3_row(1, lut.inv_span);
        batch.dispatch_raw(
            "spk_lut3d_trilinear",
            &[
                (0, cmy_in.buf.buffer()),
                (1, lut_gpu_buf.buffer()),
                (4, p3_encoded.buf.buffer()),
            ],
            Some(&ub),
            grid_2d(cmy_in.pixels()),
        )?;
        let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let handle = backend.encode_output_texture(
            &mut batch,
            &p3_encoded,
            &identity,
            false, // `PrintLut` values are already Display P3 sRGB-OETF encoded!
            0,
            stamp,
        )?;
        batch.keep_pooled.push(p3_encoded.buf);
        batch.submit(gpu);
        Ok(handle)
    }

    #[cfg(test)]
    pub fn compress_xyz_for_test(
        &self,
        backend: &GpuBackend,
        gpu: &GpuContext,
        xyz_in: &ImagePlane,
    ) -> Result<ImagePlane, SpkError> {
        let mut batch = ExecBatch::new(backend, "spk-test-gamut-compress");
        let next = backend.alloc_plane(xyz_in.h, xyz_in.w, 3);
        if self.cam16_active {
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    xyz_in.pixels(),
                    self.cam16_nl,
                    self.cam16_nh,
                    u32::from(self.cam16_lightness),
                ],
            );
            ub.set_mat3_rows(0, &self.cam16_m2x_row);
            ub.set_mat3_rows(3, &self.cam16_m2r_row);
            ub.set_mat3_rows(6, &self.xyz_to_rgb_transposed);
            ub.set_f32_slice(36, &self.cam16_k_f32);
            batch.dispatch_raw(
                "spk_xyz_cam16_compress_fused",
                &[
                    (0, xyz_in.buf.buffer()),
                    (1, self.cam16_cmax_buf.as_ref().unwrap().buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(xyz_in.pixels()),
            )?;
        } else if self.oklch_active {
            let mut ub = UniformBlock::default();
            ub.set_u32_slice(
                0,
                &[
                    xyz_in.pixels(),
                    self.oklch_nl,
                    self.oklch_nh,
                    self.oklch_lc_mode,
                ],
            );
            ub.set_mat3_rows(0, &self.oklch_m2x_row);
            ub.set_mat3_rows(3, &self.oklch_m2r_row);
            ub.set_mat3_rows(6, &self.xyz_to_rgb_transposed);
            ub.set_f32_slice(36, &self.oklch_k_f32);
            ub.set_mat3_rows(12, &self.oklch_m2_inv_row);
            ub.set_mat3_rows(15, &self.oklch_m1_inv_row);
            batch.dispatch_raw(
                "spk_xyz_oklch_compress_fused",
                &[
                    (0, xyz_in.buf.buffer()),
                    (1, self.oklch_cmax_buf.as_ref().unwrap().buffer()),
                    (4, next.buf.buffer()),
                ],
                Some(&ub),
                grid_2d(xyz_in.pixels()),
            )?;
        } else {
            return Err(SpkError::InvalidParam("gamut compress inactive".into()));
        }
        batch.submit(gpu);
        Ok(next)
    }
}

// ---------------------------------------------------------------------------
// Medium Ramp Probe & Scene Latitude Sampler (`engine.cpp::probe_medium`)
// ---------------------------------------------------------------------------

pub fn probe_medium(
    backend: &GpuBackend,
    gpu: &GpuContext,
    locator: &AssetLocator,
    blob: &SpkrBlob,
    colour: &Colour,
    cache: &SetupCache,
    base_params: &Params,
) -> Result<Medium, SpkError> {
    const N: usize = 97;
    const LO_EV: f64 = -12.0;
    const HI_EV: f64 = 12.0;

    let mut p = base_params.clone();
    p.io.input_color_space = "ProPhoto RGB".to_owned();
    p.io.input_cctf_decoding = false;
    p.io.output_color_space = "ProPhoto RGB".to_owned();
    p.io.output_cctf_encoding = false;
    p.io.geometry = GeometryParams::default();
    p.camera.auto_exposure = false;
    p.camera.exposure_compensation_ev = 0.0;
    p.camera.scene_latitude.active = false;
    p.camera.scene_latitude.b_active = false;
    p.camera.scene_layers.clear();
    p.camera.scene_curve.clear();
    p.camera.diffusion_filter.active = false;
    p.camera.lens_aberrations.active = false;
    p.film_render.overscan.active = false;
    p.film_render.date_imprint.active = false;
    p.film_render.leak.kind = "off".to_owned();
    p.film_render.leak.edge = 0.0;
    p.debug.lut_mode = true;
    let empty_nf = serde_json::Value::Object(serde_json::Map::new());
    crate::setup::params::digest(&mut p, &empty_nf);

    let mut stops = Vec::with_capacity(N);
    let mut ramp_rgb = Vec::with_capacity(N * 3);
    for i in 0..N {
        let e = LO_EV + (HI_EV - LO_EV) * (i as f64) / ((N - 1) as f64);
        stops.push(e);
        let v = (SLM_MIDGRAY * 2.0_f64.powf(e)) as f32;
        ramp_rgb.extend_from_slice(&[v, v, v]);
    }

    let ramp_plane = backend.alloc_plane(1, N as u32, 3);
    gpu.queue.write_buffer(
        ramp_plane.buf.buffer(),
        0,
        bytemuck::cast_slice(&ramp_rgb),
    );

    let mut pipe = BuiltPipeline::build(backend, locator, blob, colour, cache, p, false)?;
    pipe.set_source_long_edge(N as u32, N as u32);
    let cmy = pipe.run_film(
        backend,
        gpu,
        blob,
        colour,
        &ramp_plane,
        None,
        None,
        PipelineTap::CmyFilm,
    )?;
    let out_plane = pipe.run_print_to_plane(backend, gpu, blob, colour, &cmy)?;
    let out_f32 = backend.read_plane(gpu, &out_plane)?;

    let m_xyz = colour.matrix_rgb_to_xyz("ProPhoto RGB", None, "CAT02")?;
    let mut y_out = Vec::with_capacity(N);
    for i in 0..N {
        let y = m_xyz.m[1][0] * (out_f32[3 * i] as f64)
            + m_xyz.m[1][1] * (out_f32[3 * i + 1] as f64)
            + m_xyz.m[1][2] * (out_f32[3 * i + 2] as f64);
        y_out.push(y.max(0.0));
    }
    let mut medium = Medium {
        ev: stops,
        y: y_out,
        ..Medium::default()
    };
    read_boundaries(&mut medium)?;
    Ok(medium)
}

pub fn sample_scene_stops(
    backend: &GpuBackend,
    gpu: &GpuContext,
    pipe: &BuiltPipeline,
    src: &ImagePlane,
    ev: f64,
) -> Result<Vec<f64>, SpkError> {
    let mut batch = ExecBatch::new(backend, "spk-slm-sample");
    let mut cur = src.clone();
    if pipe.params.io.input_cctf_decoding {
        let dec = backend.alloc_plane(cur.h, cur.w, 3);
        let mut ub = UniformBlock::default();
        ub.set_u32(0, cur.elements() as u32);
        ub.set_u32(1, pipe.input_cctf_mode);
        batch.dispatch_raw(
            "spk_cctf_decode",
            &[(0, cur.buf.buffer()), (4, dec.buf.buffer())],
            Some(&ub),
            grid_2d(cur.elements() as u32),
        )?;
        cur = dec;
    }
    if !pipe.params.io.geometry.is_identity() {
        let (consts, meta) = geometry_constants(&pipe.params.io.geometry, cur.h, cur.w);
        let out = backend.alloc_plane(meta[2], meta[3], 3);
        let mut ub = UniformBlock::default();
        ub.set_u32_slice(0, &meta);
        ub.set_u32(6, backend.use_dekker());
        ub.set_f32_slice(0, &consts);
        batch.dispatch_raw(
            "spk_geometry_resample_df",
            &[(0, cur.buf.buffer()), (4, out.buf.buffer())],
            Some(&ub),
            grid_2d(out.pixels()),
        )?;
        cur = out;
    }
    batch.submit(gpu);
    let px = backend.read_plane(gpu, &cur)?;
    let gain = ((2.0_f64.powf(ev)) as f32) as f64;
    let norm = pipe.params.camera.scene_latitude.norm.as_str();
    let (yr, yg, yb) = (
        pipe.rgb_to_xyz_ae.m[1][0],
        pipe.rgb_to_xyz_ae.m[1][1],
        pipe.rgb_to_xyz_ae.m[1][2],
    );
    let count = px.len() / 3;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let r = ((px[3 * i] as f64) * gain).max(0.0);
        let g = ((px[3 * i + 1] as f64) * gain).max(0.0);
        let b = ((px[3 * i + 2] as f64) * gain).max(0.0);
        let v = match norm {
            "y" => yr * r + yg * g + yb * b,
            "max" => r.max(g.max(b)),
            _ => {
                let s2 = r * r + g * g + b * b;
                if s2 > 0.0 {
                    (r * r * r + g * g * g + b * b * b) / s2
                } else {
                    0.0
                }
            }
        };
        if v > 0.0 && v.is_finite() {
            out.push((v / SLM_MIDGRAY).log2().clamp(-DOMAIN_STOPS, DOMAIN_STOPS));
        }
    }
    Ok(out)
}

pub fn upload_scene_layers(
    backend: &GpuBackend,
    colour: &Colour,
    input_color_space: &str,
    stamp: &str,
    layers: &[SceneMaskPlane],
) -> Result<UploadedSceneLayerSet, SpkError> {
    if layers.len() > 8 {
        return Err(SpkError::InvalidParam(
            "scene_layers: at most 8 SceneMaskPlane layers supported".into(),
        ));
    }
    let mut total_u16 = 0usize;
    for l in layers {
        let expected = (l.width as usize) * (l.height as usize);
        if expected == 0 || l.mask_u16.len() != expected {
            return Err(SpkError::InvalidParam(format!(
                "scene_layers: mask {}x{} length {} != {expected}",
                l.width,
                l.height,
                l.mask_u16.len()
            )));
        }
        total_u16 += align_up(expected as u64, 2) as usize;
    }
    let mut packed_u32 = vec![0u32; (total_u16 / 2).max(4)];
    let mut cur_u16 = 0u32;
    let mut uploaded = Vec::with_capacity(layers.len());
    let mut any_colour = false;
    for l in layers {
        let (log_gain, cov) = scene_mask_log_gain(colour, input_color_space, l)?;
        any_colour |= l.temperature != 0.0 || l.tint != 0.0;
        for (idx, &v) in l.mask_u16.iter().enumerate() {
            let pos = (cur_u16 as usize) + idx;
            packed_u32[pos >> 1] |= (v as u32) << ((pos & 1) * 16);
        }
        uploaded.push(UploadedSceneLayer {
            coverage: cov,
            log_gain,
            width: l.width,
            height: l.height,
            offset_u16: cur_u16,
        });
        cur_u16 += align_up((l.mask_u16.len()) as u64, 2) as u32;
    }
    let packed_masks_u32 = backend.pool.upload_u32(&packed_u32, "spk-scene-masks-u16");
    Ok(UploadedSceneLayerSet {
        stamp: stamp.to_owned(),
        colour: any_colour,
        frame_to_source: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        layers: uploaded,
        packed_masks_u32,
    })
}

// ---------------------------------------------------------------------------
// Pure CPU Helpers for Auto-Exposure & Contrast Mask Grid Blur
// ---------------------------------------------------------------------------

fn legacy_exposure_ev(y: &[f64], sh: u32, sw: u32, method: &str) -> f64 {
    if y.is_empty() {
        return 0.0;
    }
    let exposure = match method {
        "average" => (y.iter().sum::<f64>() / (y.len() as f64)) / MIDGRAY,
        "median" => {
            let mut s = y.to_vec();
            s.sort_by(|a, b| a.total_cmp(b));
            let m = s.len();
            let med = if m % 2 == 1 {
                s[m / 2]
            } else {
                0.5 * (s[m / 2 - 1] + s[m / 2])
            };
            med / MIDGRAY
        }
        _ => {
            let m_edge = sh.max(sw) as f64;
            let norm_h = (sh as f64) / m_edge;
            let norm_w = (sw as f64) / m_edge;
            let sigma = 0.2_f64;
            let mut mass = 0.0;
            let mut weighted = 0.0;
            for i in 0..(sh as usize) {
                let yv = ((i as f64) / (sh as f64) - 0.5) * norm_h;
                for j in 0..(sw as usize) {
                    let xv = ((j as f64) / (sw as f64) - 0.5) * norm_w;
                    let w = (-(xv * xv + yv * yv) / (2.0 * sigma * sigma)).exp();
                    mass += w;
                    weighted += y[i * (sw as usize) + j] * w;
                }
            }
            (weighted / mass) / MIDGRAY
        }
    };
    let ev = -exposure.log2();
    if ev.is_finite() { ev } else { 0.0 }
}

fn compute_exposure_evs(raw: &[f64], sh: u32, sw: u32) -> ExposureEvs {
    let n = raw.len();
    if n == 0 {
        return ExposureEvs::default();
    }
    let y: Vec<f64> = raw.iter().map(|&v| v.max(METER_FLOOR)).collect();
    let mut sorted = y.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = |q10: usize| -> f64 { sorted[(q10 * (n - 1)) / 1000] };
    let p1 = rank(10);
    let p5 = rank(50);
    let p99 = rank(990);
    let p995 = rank(995);

    let mut ln_sum = 0.0;
    let mut count = 0usize;
    for &v in &y {
        if v >= p1 && v <= p99 {
            ln_sum += v.ln();
            count += 1;
        }
    }
    let balanced = -((ln_sum / (count.max(1) as f64)).exp() / MIDGRAY).log2();

    let m_edge = sh.max(sw) as f64;
    let norm_h = (sh as f64) / m_edge;
    let norm_w = (sw as f64) / m_edge;
    let sigma = 0.2_f64;
    let mut mass = 0.0;
    let mut weighted = 0.0;
    for i in 0..(sh as usize) {
        let yc = ((i as f64) / (sh as f64) - 0.5) * norm_h;
        for j in 0..(sw as usize) {
            let v = y[i * (sw as usize) + j];
            if v < p1 || v > p99 {
                continue;
            }
            let xc = ((j as f64) / (sw as f64) - 0.5) * norm_w;
            let w = (-(xc * xc + yc * yc) / (2.0 * sigma * sigma)).exp();
            mass += w;
            weighted += v.ln() * w;
        }
    }
    let center = if mass > 0.0 {
        -((weighted / mass).exp() / MIDGRAY).log2()
    } else {
        balanced
    };

    let protect_highlights = (MIDGRAY * 2.0_f64.powf(PROTECT_HIGHLIGHTS_STOPS) / p995)
        .log2()
        .clamp(balanced - PROTECT_HIGHLIGHTS_CLAMP_EV, balanced);
    let protect_shadows = (MIDGRAY * 2.0_f64.powf(-PROTECT_SHADOWS_STOPS) / p5)
        .log2()
        .clamp(balanced, balanced + PROTECT_SHADOWS_CLAMP_EV);

    ExposureEvs {
        balanced,
        center,
        protect_highlights,
        protect_shadows,
        center_weighted: 0.0,
        average: 0.0,
        median: 0.0,
    }
}

fn host_clamped_gaussian_2d(inp: &[f64], w: usize, h: usize, sigma: f64) -> Vec<f64> {
    let r = ((4.0 * sigma).ceil() as isize).max(1);
    let k: Vec<f64> = (-r..=r)
        .map(|i| (-0.5 * ((i * i) as f64) / (sigma * sigma)).exp())
        .collect();
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let lo = ((x as isize) - r).max(0) as usize;
            let hi = ((x as isize) + r).min((w as isize) - 1) as usize;
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for t in lo..=hi {
                let wt = k[((t as isize) - (x as isize) + r) as usize];
                acc += wt * inp[y * w + t];
                wsum += wt;
            }
            tmp[y * w + x] = acc / wsum;
        }
    }
    let mut out = vec![0.0; w * h];
    for x in 0..w {
        for y in 0..h {
            let lo = ((y as isize) - r).max(0) as usize;
            let hi = ((y as isize) + r).min((h as isize) - 1) as usize;
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for t in lo..=hi {
                let wt = k[((t as isize) - (y as isize) + r) as usize];
                acc += wt * tmp[t * w + x];
                wsum += wt;
            }
            out[y * w + x] = acc / wsum;
        }
    }
    out
}
