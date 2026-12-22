//! `spk-io` (Worker 2) — Dual-engine RAW decoder (`rawler` + Win11 WIC fallback), GPU demosaic,
//! Adobe `.lcp` XML lens correction, `OutputTransform` CAM16 gamut mapper, ICC/scRGB HDR display
//! color chain, and atomic Export / PrintSheet composer.

pub mod color_chain;
pub mod display_color;
pub mod export;
pub mod lcp;
pub mod print_sheet;
pub mod raw_decode;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use wgpu::CommandEncoder;

use spk_contracts::catalog::StockCatalog;
use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{CubeLutData, DecodeSettings, PrintLayout, PrintSheetPlan};
use spk_contracts::traits::{
    ColorSpaceTarget, DecodeRequest, DecodedSourceGpu, ExportJob, ExportOutcome,
    OutputTransformSetup, RawIoService,
};
use spk_contracts::{AssetLocator, SpkError};

pub use color_chain::{
    cctf_mode_for, parse_cube_3d, CineonView, ColourSetupCache, GamutProof, OutputTransformer,
    WatermarkHoldNote,
};
pub use display_color::{
    enumerate_displays_color_info, query_os_sdr_white_level_nits, query_primary_display_color,
    query_wcs_default_icc_path, MonitorColorTransform, Win11DisplayColorInfo,
};
pub use export::{
    build_naming_context, build_sanitized_exif_tiff_bytes, compute_hdr_gain_map_codes,
    compute_print_effective_ppi, compute_print_target_pixels, execute_export_job,
    execute_export_job_with_context, format_export_stem, format_print_measure,
    is_layer2_neutral, is_layer2_sliders_neutral, load_export_icc_profile, mux_ultrahdr_jpeg,
    plan_export_size, read_ultrahdr_jpeg, resolve_export_cube_lut,
    resolve_export_destination_path, scale_to_long_edge, scale_to_megapixels, scale_to_short_edge,
    stock_naming_token, ExportFoundMaskSet, ExportPlanSize, ExportResourceContext, NamingChipBoard,
    NamingContext, UltraHdrDeclaration, UltraHdrReadback, BANDING_WARNING_PROPHOTO_8BIT,
    SMALLEST_EXPORT_EDGE,
};
pub use lcp::{
    f_number_to_apex, interpolate_variant_profile, parse_dng_opcode_list3,
    read_embedded_lens_profile, resolve_lens_profile_for_decode,
    resolve_lens_profile_for_decode_with_exif, GpuLensWarpRunner, LcpCamera, LcpDocument, LcpEntry,
    LcpGeometry, LcpTarget, LcpVariant, LcpVignette, LensProfile, LensProfileSource, RadialCurve,
    FULL_FRAME_DIAGONAL_MM,
};
pub use print_sheet::{PrintSheetBuffer, PrintSheetComposer, DEFAULT_PRINT_SHEET_LIMIT_MP};
pub use raw_decode::{
    atomic_move_file, build_camera_wb_and_prophoto_matrix, cat16_adaptation_matrix,
    compute_as_shot_wb, decode_raster_to_gpu, decode_rawler_to_gpu, decode_request_to_gpu,
    decode_via_wic, extract_embedded_preview, is_raw_extension, is_wic_native_extension,
    neutral_pick_prophoto_to_temp_tint, preset_kelvin_and_tint, readback_rgba16f_bytes,
    temperature_tint_to_xy, upload_rgba16f_bytes, xy_to_temperature_tint, ExifMetadata,
    GpuRawDemosaicRunner, RawCfaInput, RawDemosaicUniforms, RawProxyCache, RawProxyHeader,
    RAW_PROXY_MAGIC, SUPPORTED_RASTER_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS, WIC_NATIVE_EXTENSIONS,
};

/// All 8 mandatory camera RAW extensions supported by `SpektraLab` on Windows.
pub const MANDATORY_RAW_EXTENSIONS: [&str; 8] = [
    "cr2", "cr3", "nef", "arw", "raf", "dng", "orf", "rw2",
];

// ============================================================================
// Slice 0 Bootstrap Stub (kept intact for downstream compatibility)
// ============================================================================

#[derive(Debug, Default)]
pub struct StubRawIoService;

impl StubRawIoService {
    pub fn new() -> Self {
        Self
    }

    pub fn is_mandatory_raw_extension(ext: &str) -> bool {
        let lower = ext.trim_start_matches('.').to_ascii_lowercase();
        MANDATORY_RAW_EXTENSIONS.contains(&lower.as_str())
    }
}

impl RawIoService for StubRawIoService {
    fn decode_to_gpu(
        &self,
        gpu: &GpuContext,
        req: &DecodeRequest,
    ) -> Result<DecodedSourceGpu, SpkError> {
        let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("stub-decoded-prophoto"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let ext = req
            .path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        Ok(DecodedSourceGpu {
            linear_prophoto: GpuImageHandle::from_texture(
                tex,
                4,
                4,
                wgpu::TextureFormat::Rgba16Float,
                "stub-raw",
            ),
            native_width: 4,
            native_height: 4,
            is_raw: Self::is_mandatory_raw_extension(ext),
            as_shot_temp_k: 5500.0,
            as_shot_tint: 0.0,
        })
    }

    fn apply_output_transform(
        &self,
        _gpu: &GpuContext,
        _enc: &mut CommandEncoder,
        working_prophoto: &GpuImageHandle,
        _target: ColorSpaceTarget,
    ) -> Result<GpuImageHandle, SpkError> {
        Ok(working_prophoto.clone())
    }

    fn export_frame(&self, _gpu: &GpuContext, job: &ExportJob) -> Result<ExportOutcome, SpkError> {
        let file_name = format!("stub_export.{}", job.recipe.format.file_extension());
        Ok(ExportOutcome {
            written_path: job.destination_folder.join(file_name),
            width: job.developed_working.width,
            height: job.developed_working.height,
            bytes: 0,
        })
    }
}

// ============================================================================
// Production `SpkRawIoService`
// ============================================================================

/// Production Windows 11 RAW/Raster I/O, Lens Correction, `OutputTransform` / `GamutProof` /
/// `CineonView` color pipeline, WCS/DXGI `scRGB` display color service, and atomic `ExportWriter`.
pub struct SpkRawIoService {
    demosaic: GpuRawDemosaicRunner,
    lens_runner: GpuLensWarpRunner,
    lcp_registry: Mutex<HashMap<String, LcpDocument>>,
    lut_registry: Mutex<HashMap<String, CubeLutData>>,
    luts_dir: Mutex<Option<PathBuf>>,
    watermark_registry: Mutex<HashMap<String, (u32, u32, Vec<u8>)>>,
    watermarks_dir: Mutex<Option<PathBuf>>,
    found_masks_registry: Mutex<HashMap<PathBuf, ExportFoundMaskSet>>,
    proxy_cache: Option<RawProxyCache>,
    colour_setups: ColourSetupCache,
    output_transformer: OutputTransformer,
    gamut_proof: GamutProof,
    cineon_lut_path: PathBuf,
    cineon_view: OnceLock<Option<CineonView>>,
    stock_catalog: Option<StockCatalog>,
    display_color: Arc<Mutex<Win11DisplayColorInfo>>,
}

impl std::fmt::Debug for SpkRawIoService {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpkRawIoService")
            .field("lcp_count", &self.lcp_registry.lock().len())
            .field("lut_count", &self.lut_registry.lock().len())
            .field("watermark_count", &self.watermark_registry.lock().len())
            .field("has_proxy_cache", &self.proxy_cache.is_some())
            .field("has_cineon_view", &self.cineon_lut_path.is_file())
            .field("has_stock_catalog", &self.stock_catalog.is_some())
            .field("display_color", &*self.display_color.lock())
            .finish()
    }
}

impl SpkRawIoService {
    /// Initializes the production RAW/color/export service by discovering `assets/spektralab/`
    /// (`spektralab_constants.bin.zst`, `SPKCAM16BAKE` `.cam16` tables, `DIView-Cineon-to-ProPhoto.cube.zst`,
    /// `StockCatalog.json`) and probing active Windows 11 WCS/DXGI `scRGB` display state asynchronously
    /// off the startup thread.
    pub fn new() -> Result<Self, SpkError> {
        let loc = AssetLocator::discover()?;
        Self::from_locator(&loc)
    }

    /// Initializes the production service from an explicit [`AssetLocator`] without blocking startup
    /// on DXGI/WCS display enumeration or `65^3` Cineon `.cube` parsing.
    pub fn from_locator(loc: &AssetLocator) -> Result<Self, SpkError> {
        let assets = loc.spektralab_assets_dir();
        let colour_setups = ColourSetupCache::from_locator(loc)?;
        let cineon_lut_path = assets
            .join("luts")
            .join("di")
            .join("DIView-Cineon-to-ProPhoto.cube.zst");
        let stock_catalog = StockCatalog::load_from_file(&assets.join("StockCatalog.json")).ok();
        let display_color = Arc::new(Mutex::new(Win11DisplayColorInfo::default()));
        {
            let display_slot = Arc::clone(&display_color);
            let _ = std::thread::Builder::new()
                .name("spk-display-color-probe".into())
                .spawn(move || {
                    let fresh = query_primary_display_color();
                    *display_slot.lock() = fresh;
                });
        }

        Ok(Self {
            demosaic: GpuRawDemosaicRunner::new(),
            lens_runner: GpuLensWarpRunner::new(),
            lcp_registry: Mutex::new(HashMap::new()),
            lut_registry: Mutex::new(HashMap::new()),
            luts_dir: Mutex::new(None),
            watermark_registry: Mutex::new(HashMap::new()),
            watermarks_dir: Mutex::new(None),
            found_masks_registry: Mutex::new(HashMap::new()),
            proxy_cache: Some(RawProxyCache::default_temp_cache()),
            colour_setups,
            output_transformer: OutputTransformer::new(),
            gamut_proof: GamutProof::new(),
            cineon_lut_path,
            cineon_view: OnceLock::new(),
            stock_catalog,
            display_color,
        })
    }

    /// Configures a managed `"SPKLUT01"` `.spklut` directory (`LUTs/index.json` + `<id>.spklut`) for export resolution.
    pub fn with_luts_dir(self, dir: impl Into<PathBuf>) -> Self {
        *self.luts_dir.lock() = Some(dir.into());
        self
    }

    pub fn set_luts_dir(&self, dir: Option<PathBuf>) {
        *self.luts_dir.lock() = dir;
    }

    /// Registers an imported [`CubeLutData`] in memory so `export_frame` resolves `edit.adjustments.lut` directly.
    pub fn register_cube_lut(&self, lut: CubeLutData) {
        self.lut_registry.lock().insert(lut.id.clone(), lut);
    }

    pub fn unregister_cube_lut(&self, id: &str) {
        self.lut_registry.lock().remove(id);
    }

    /// Configures a `Watermarks/` directory (`<asset_id>.png`) for `WatermarkStage::Full` picture watermark export.
    pub fn with_watermarks_dir(self, dir: impl Into<PathBuf>) -> Self {
        *self.watermarks_dir.lock() = Some(dir.into());
        self
    }

    pub fn set_watermarks_dir(&self, dir: Option<PathBuf>) {
        *self.watermarks_dir.lock() = dir;
    }

    /// Registers a straight-alpha sRGB8 picture watermark asset for `WatermarkStage::Full` export compositing.
    pub fn register_watermark_rgba8(
        &self,
        asset_id: impl Into<String>,
        width: u32,
        height: u32,
        rgba8: Vec<u8>,
    ) -> Result<(), SpkError> {
        if width == 0 || height == 0 || rgba8.len() < (width as usize) * (height as usize) * 4 {
            return Err(SpkError::InvalidParam("Invalid watermark RGBA8 dimensions".into()));
        }
        self.watermark_registry
            .lock()
            .insert(asset_id.into(), (width, height, rgba8));
        Ok(())
    }

    /// Registers an encoded PNG/JPEG/TIFF byte slice as a `WatermarkStage::Full` picture watermark asset.
    pub fn register_watermark_encoded(
        &self,
        asset_id: impl Into<String>,
        encoded_bytes: &[u8],
    ) -> Result<(), SpkError> {
        let img = image::load_from_memory(encoded_bytes)
            .map_err(|e| SpkError::Io(format!("Watermark decode failed: {e}")))?
            .to_rgba8();
        self.register_watermark_rgba8(asset_id, img.width(), img.height(), img.into_raw())
    }

    /// Associates pre-detected `MaskGeometry::Found` subject/person bitmaps with `source_path` for export.
    pub fn register_found_masks(&self, source_path: impl Into<PathBuf>, masks: ExportFoundMaskSet) {
        self.found_masks_registry
            .lock()
            .insert(source_path.into(), masks);
    }

    /// Configures a custom disk directory for `"SPKRAWP1"` `RawProxy` caching.
    pub fn with_proxy_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.proxy_cache = Some(RawProxyCache::new(dir));
        self
    }

    /// Disables disk `RawProxy` caching (useful for deterministic headless benchmarks).
    pub fn without_proxy_cache(mut self) -> Self {
        self.proxy_cache = None;
        self
    }

    /// Parses and registers an Adobe `.lcp` XML document from disk, returning its 16-hex SHA-256 `id`.
    pub fn register_lcp_file(&self, path: &Path) -> Result<String, SpkError> {
        let doc = LcpDocument::parse_file(path)?;
        Ok(self.register_lcp_document(doc))
    }

    /// Parses and registers an Adobe `.lcp` XML string, returning its 16-hex SHA-256 `id`.
    pub fn register_lcp_xml(&self, xml: &str) -> Result<String, SpkError> {
        let doc = LcpDocument::parse_str(xml)?;
        Ok(self.register_lcp_document(doc))
    }

    /// Inserts a parsed [`LcpDocument`] into the runtime lens profile registry under its `id`.
    pub fn register_lcp_document(&self, doc: LcpDocument) -> String {
        let id = doc.id.clone();
        self.lcp_registry.lock().insert(id.clone(), doc);
        id
    }

    /// Applies an explicit [`LensProfile`] on the GPU (`lens_profile_warp.wgsl`).
    pub fn apply_lens_profile(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        profile: &LensProfile,
        decode: &DecodeSettings,
    ) -> Result<GpuImageHandle, SpkError> {
        self.lens_runner.apply_profile(gpu, src, profile, decode)
    }

    /// Extracts an embedded JPEG preview/thumbnail from a RAW file without full CFA demosaic.
    pub fn extract_fast_preview(&self, path: &Path) -> Result<Option<image::DynamicImage>, SpkError> {
        extract_embedded_preview(path)
    }

    /// Reads EXIF camera/lens/exposure metadata from a RAW or raster file.
    pub fn read_exif(&self, path: &Path) -> ExifMetadata {
        ExifMetadata::read_from_path(path)
    }

    /// Accesses the shared [`ColourSetupCache`].
    pub fn colour_setups(&self) -> &ColourSetupCache {
        &self.colour_setups
    }

    /// Accesses the GPU [`OutputTransformer`] (`spk_output_transform_tex` / `_f16` / `_u8`).
    pub fn output_transformer(&self) -> &OutputTransformer {
        &self.output_transformer
    }

    /// Computes or retrieves a cached [`OutputTransformSetup`].
    pub fn output_transform_setup(
        &self,
        src_space: &str,
        dst_space: &str,
        lightness_active: bool,
    ) -> Result<OutputTransformSetup, SpkError> {
        self.colour_setups
            .output_transform_setup(src_space, dst_space, lightness_active)
    }

    /// Accesses the [`GamutProof`] soft-proofing service (`KEEP_COUNT = 12`, carries watermark hold notes).
    pub fn gamut_proof(&self) -> &GamutProof {
        &self.gamut_proof
    }

    /// Soft-proofs a `Display P3` canvas image into `proof_gamut` (`sRGB` or `Adobe RGB (1998)`),
    /// preserving any attached watermark HDR hold notes with zero false-color overlay.
    pub fn proof_canvas(
        &self,
        gpu: &GpuContext,
        p3_canvas: &GpuImageHandle,
        proof_gamut: Option<ColorSpaceTarget>,
    ) -> Result<GpuImageHandle, SpkError> {
        self.gamut_proof.proof_canvas(
            gpu,
            &self.output_transformer,
            &self.colour_setups,
            p3_canvas,
            proof_gamut,
        )
    }

    /// Soft-proofs between any two colour spaces (`Display P3 -> sRGB`, `Adobe RGB (1998) -> Display P3`, etc.).
    pub fn proof_between(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        src_space: ColorSpaceTarget,
        dst_space: ColorSpaceTarget,
    ) -> Result<GpuImageHandle, SpkError> {
        self.gamut_proof.proof_between(
            gpu,
            &self.output_transformer,
            &self.colour_setups,
            src,
            src_space,
            dst_space,
        )
    }

    /// Accesses the `65^3` `CineonView` LUT service, loading `DIView-Cineon-to-ProPhoto.cube.zst` lazily on first use.
    pub fn cineon_view(&self) -> Option<&CineonView> {
        self.cineon_view
            .get_or_init(|| CineonView::load_from_file(&self.cineon_lut_path).ok())
            .as_ref()
    }

    /// Applies `DIView-Cineon-to-ProPhoto.cube.zst` (`65^3` float32 3D texture) to a Digital Intermediate frame.
    pub fn apply_cineon_view(
        &self,
        gpu: &GpuContext,
        di_cineon: &GpuImageHandle,
    ) -> Result<GpuImageHandle, SpkError> {
        let cv = self
            .cineon_view()
            .ok_or_else(|| SpkError::Asset("CineonView 65^3 LUT is not loaded".into()))?;
        cv.apply_view(gpu, di_cineon)
    }

    /// Refreshes and returns the active Windows 11 monitor color & `scRGB` HDR headroom state.
    pub fn refresh_display_color(&self) -> Win11DisplayColorInfo {
        let fresh = query_primary_display_color();
        *self.display_color.lock() = fresh.clone();
        fresh
    }

    /// Returns the cached Windows 11 monitor color & `scRGB` HDR headroom state.
    pub fn display_color(&self) -> Win11DisplayColorInfo {
        self.display_color.lock().clone()
    }

    /// Builds a `moxcms` [`MonitorColorTransform`] for the active Windows 11 WCS monitor profile.
    pub fn monitor_color_transform(&self) -> MonitorColorTransform {
        let info = self.display_color();
        MonitorColorTransform::from_system_display(&info)
    }

    /// Composes a rendered RGBA buffer onto a 13-paper [`PrintSheetPlan`].
    pub fn compose_print_sheet(
        &self,
        picture: &PrintSheetBuffer,
        layout: &PrintLayout,
    ) -> Result<(PrintSheetPlan, PrintSheetBuffer), SpkError> {
        let plan = PrintSheetPlan::make(
            layout,
            picture.width(),
            picture.height(),
            DEFAULT_PRINT_SHEET_LIMIT_MP,
        );
        let sheet = PrintSheetComposer::compose(picture, &plan)?;
        Ok((plan, sheet))
    }

    /// Direct access to the GPU RAW demosaic runner (`Bayer RCD` + `X-Trans Markesteijn`).
    pub fn demosaic_runner(&self) -> &GpuRawDemosaicRunner {
        &self.demosaic
    }
}

impl RawIoService for SpkRawIoService {
    fn decode_to_gpu(
        &self,
        gpu: &GpuContext,
        req: &DecodeRequest,
    ) -> Result<DecodedSourceGpu, SpkError> {
        decode_request_to_gpu(
            gpu,
            &self.demosaic,
            &self.lens_runner,
            &self.lcp_registry,
            self.proxy_cache.as_ref(),
            req,
        )
    }

    fn apply_output_transform(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        working_prophoto: &GpuImageHandle,
        target: ColorSpaceTarget,
    ) -> Result<GpuImageHandle, SpkError> {
        let setup = self.colour_setups.output_transform_setup(
            ColorSpaceTarget::ProPhotoRgb.engine_name(),
            target.engine_name(),
            false,
        )?;
        self.output_transformer.encode_to_texture(
            gpu,
            enc,
            working_prophoto,
            &setup,
            target.engine_name(),
        )
    }

    fn export_frame(&self, gpu: &GpuContext, job: &ExportJob) -> Result<ExportOutcome, SpkError> {
        let cv = if job.edit.applies_film() && job.edit.digital_intermediate {
            self.cineon_view()
        } else {
            None
        };
        let luts_guard = self.lut_registry.lock().clone();
        let luts_dir = self.luts_dir.lock().clone();
        let wm_guard = self.watermark_registry.lock().clone();
        let wm_dir = self.watermarks_dir.lock().clone();
        let found_entry = self
            .found_masks_registry
            .lock()
            .get(&job.source_path)
            .cloned();
        let ctx = ExportResourceContext {
            cineon_view: cv,
            luts_by_id: Some(&luts_guard),
            luts_dir: luts_dir.as_deref(),
            watermarks_by_id: Some(&wm_guard),
            watermarks_dir: wm_dir.as_deref(),
            found_masks: found_entry.as_ref(),
        };
        execute_export_job_with_context(
            gpu,
            &self.output_transformer,
            &self.colour_setups,
            self.stock_catalog.as_ref(),
            &ctx,
            job,
        )
    }
}

// ============================================================================
// Comprehensive Real DX12 GPU & I/O Roundtrip Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use half::f16;
    use image::ImageEncoder;
    use img_parts::jpeg::Jpeg;
    use img_parts::png::Png;
    use img_parts::{Bytes as ImgBytes, ImageEXIF, ImageICC};
    use uuid::Uuid;

    use spk_contracts::model::{
        ExportColour, ExportFormat, ExportRecipe, ExportSize, FrameEdit, LensProfileChoice,
        NamingChip, NamingSeparator, PrintLayout, PrintMargins, PrintPaper, PrintPlacement,
        PrintPosition, PrintSizeMeasure, PrintUnit, RawExposureTreatment, WatermarkAnchor,
        WatermarkFill, WatermarkPlacement, WatermarkStage,
    };
    use spk_contracts::traits::HdrSessionCurve;

    struct TempTestDir(PathBuf);

    impl TempTestDir {
        fn new(tag: &str) -> Self {
            let p = std::env::temp_dir()
                .join("spk-io-tests")
                .join(format!("{tag}-{}", Uuid::new_v4()));
            std::fs::create_dir_all(&p).expect("create temp test dir");
            Self(p)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempTestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn readback_f32_rgba(gpu: &GpuContext, img: &GpuImageHandle) -> Vec<[f32; 4]> {
        let bytes = readback_rgba16f_bytes(gpu, img).expect("readback Rgba16Float");
        let u16s: &[u16] = bytemuck::cast_slice(&bytes);
        u16s.chunks_exact(4)
            .map(|c| {
                [
                    f16::from_bits(c[0]).to_f32(),
                    f16::from_bits(c[1]).to_f32(),
                    f16::from_bits(c[2]).to_f32(),
                    f16::from_bits(c[3]).to_f32(),
                ]
            })
            .collect()
    }

    fn upload_f32_rgba(
        gpu: &GpuContext,
        w: u32,
        h: u32,
        pixels: &[[f32; 4]],
        stamp: &str,
    ) -> GpuImageHandle {
        assert_eq!(pixels.len(), (w * h) as usize);
        let mut halfs = Vec::with_capacity(pixels.len() * 4);
        for px in pixels {
            halfs.push(f16::from_f32(px[0]).to_bits());
            halfs.push(f16::from_f32(px[1]).to_bits());
            halfs.push(f16::from_f32(px[2]).to_bits());
            halfs.push(f16::from_f32(px[3]).to_bits());
        }
        upload_rgba16f_bytes(gpu, bytemuck::cast_slice(&halfs), w, h, stamp)
            .expect("upload Rgba16Float")
    }

    /// Builds a valid uncompressed 16-bit DNG 1.4 (`RGGB` CFA) on disk, with optional `OpcodeList3`.
    fn build_synthetic_dng_bytes(
        width: u32,
        height: u32,
        cfa_u16: &[u16],
        opcode_list3: Option<&[u8]>,
    ) -> Vec<u8> {
        assert_eq!(cfa_u16.len(), (width * height) as usize);
        struct Entry {
            tag: u16,
            ty: u16,
            count: u32,
            bytes: Vec<u8>,
        }
        let u16_entry = |tag: u16, vals: &[u16]| Entry {
            tag,
            ty: 3,
            count: vals.len() as u32,
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let u32_entry = |tag: u16, vals: &[u32]| Entry {
            tag,
            ty: 4,
            count: vals.len() as u32,
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let byte_entry = |tag: u16, ty: u16, vals: &[u8]| Entry {
            tag,
            ty,
            count: vals.len() as u32,
            bytes: vals.to_vec(),
        };
        let ascii_entry = |tag: u16, s: &str| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            Entry {
                tag,
                ty: 2,
                count: b.len() as u32,
                bytes: b,
            }
        };
        let rational_entry = |tag: u16, pairs: &[(u32, u32)]| Entry {
            tag,
            ty: 5,
            count: pairs.len() as u32,
            bytes: pairs
                .iter()
                .flat_map(|(n, d)| [n.to_le_bytes(), d.to_le_bytes()].concat())
                .collect(),
        };
        let srational_entry = |tag: u16, pairs: &[(i32, i32)]| Entry {
            tag,
            ty: 10,
            count: pairs.len() as u32,
            bytes: pairs
                .iter()
                .flat_map(|(n, d)| [n.to_le_bytes(), d.to_le_bytes()].concat())
                .collect(),
        };

        let raw_byte_count = (cfa_u16.len() * 2) as u32;
        let mut entries = vec![
            u32_entry(0x00FE, &[0]),                       // NewSubfileType = full-resolution
            u32_entry(0x0100, &[width]),                   // ImageWidth
            u32_entry(0x0101, &[height]),                  // ImageLength
            u16_entry(0x0102, &[16]),                      // BitsPerSample = 16
            u16_entry(0x0103, &[1]),                       // Compression = Uncompressed
            u16_entry(0x0106, &[32803]),                   // PhotometricInterpretation = CFA
            ascii_entry(0x010F, "SpektraTest"),            // Make
            ascii_entry(0x0110, "SpektraTest Cam1"),       // Model
            u32_entry(0x0111, &[0]),                       // StripOffsets placeholder
            u16_entry(0x0112, &[1]),                       // Orientation = 1
            u16_entry(0x0115, &[1]),                       // SamplesPerPixel = 1
            u32_entry(0x0116, &[height]),                  // RowsPerStrip
            u32_entry(0x0117, &[raw_byte_count]),          // StripByteCounts
            u16_entry(0x011C, &[1]),                       // PlanarConfiguration = Chunky
            u16_entry(0x828D, &[2, 2]),                    // CFARepeatPatternDim = 2x2
            byte_entry(0x828E, 1, &[0, 1, 1, 2]),          // CFAPattern = RGGB
            byte_entry(0xC612, 1, &[1, 4, 0, 0]),          // DNGVersion = 1.4.0.0
            ascii_entry(0xC614, "SpektraTest Cam1"),       // UniqueCameraModel
            u16_entry(0xC61A, &[512]),                     // BlackLevel = 512
            u32_entry(0xC61D, &[16383]),                   // WhiteLevel = 16383
            srational_entry(
                0xC621, // ColorMatrix1 (XYZ D65 -> sRGB-like camera)
                &[
                    (32406, 10000),
                    (-15372, 10000),
                    (-4986, 10000),
                    (-9689, 10000),
                    (18758, 10000),
                    (415, 10000),
                    (557, 10000),
                    (-2040, 10000),
                    (10570, 10000),
                ],
            ),
            rational_entry(0xC628, &[(4914, 10000), (10000, 10000), (8190, 10000)]), // AsShotNeutral
            u16_entry(0xC65A, &[21]), // CalibrationIlluminant1 = D65
        ];
        if let Some(op3) = opcode_list3 {
            entries.push(byte_entry(0xC74E, 7, op3)); // OpcodeList3 (UNDEFINED)
        }
        entries.sort_by_key(|e| e.tag);

        let ifd0_offset = 8usize;
        let ifd0_end = ifd0_offset + 2 + entries.len() * 12 + 4;
        let mut heap = Vec::new();
        let mut dir_bytes = Vec::with_capacity(2 + entries.len() * 12 + 4);
        dir_bytes.extend_from_slice(&(entries.len() as u16).to_le_bytes());

        let mut strip_offset_entry_pos = 0usize;
        for e in &entries {
            if e.tag == 0x0111 {
                strip_offset_entry_pos = 8 + dir_bytes.len() + 8;
            }
            dir_bytes.extend_from_slice(&e.tag.to_le_bytes());
            dir_bytes.extend_from_slice(&e.ty.to_le_bytes());
            dir_bytes.extend_from_slice(&e.count.to_le_bytes());
            if e.bytes.len() <= 4 {
                let mut inline = [0u8; 4];
                inline[..e.bytes.len()].copy_from_slice(&e.bytes);
                dir_bytes.extend_from_slice(&inline);
            } else {
                let off = (ifd0_end + heap.len()) as u32;
                dir_bytes.extend_from_slice(&off.to_le_bytes());
                heap.extend_from_slice(&e.bytes);
                if heap.len() % 2 == 1 {
                    heap.push(0);
                }
            }
        }
        dir_bytes.extend_from_slice(&0u32.to_le_bytes());

        let mut out = Vec::with_capacity(ifd0_end + heap.len() + cfa_u16.len() * 2 + 4);
        out.extend_from_slice(b"II*\0");
        out.extend_from_slice(&(ifd0_offset as u32).to_le_bytes());
        out.extend_from_slice(&dir_bytes);
        out.extend_from_slice(&heap);
        if out.len() % 2 == 1 {
            out.push(0);
        }
        let strip_off = out.len() as u32;
        out[strip_offset_entry_pos..strip_offset_entry_pos + 4]
            .copy_from_slice(&strip_off.to_le_bytes());
        for &s in cfa_u16 {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn verify_mandatory_raw_extensions_and_rawler_link() {
        let supported: Vec<String> = rawler::decoders::supported_extensions()
            .iter()
            .map(|s| s.to_ascii_lowercase())
            .collect();
        for ext in ["cr2", "cr3", "nef", "arw", "raf", "dng", "orf", "rw2"] {
            assert!(StubRawIoService::is_mandatory_raw_extension(ext));
            assert!(is_raw_extension(ext));
            assert!(
                supported.iter().any(|s| s == ext),
                "rawler::decoders::supported_extensions missing {ext}"
            );
        }
        // All 29 SUPPORTED_RAW_EXTENSIONS must match rawler 0.8.0
        assert_eq!(SUPPORTED_RAW_EXTENSIONS.len(), 29);
        for ext in SUPPORTED_RAW_EXTENSIONS {
            assert!(
                supported.iter().any(|s| s == ext),
                "SUPPORTED_RAW_EXTENSIONS entry {ext} missing from rawler"
            );
        }
    }

    #[test]
    fn dx12_bayer_rcd_and_xtrans_markesteijn_demosaic_wb_and_headroom() {
        let gpu = GpuContext::new_headless().expect("DX12/Vulkan headless GPU");
        let runner = GpuRawDemosaicRunner::new();

        // XYZ(D65) -> Linear sRGB matrix as synthetic camera response
        let xyz_to_cam = [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ];
        // D65 neutral camera response is `[1.0, 1.0, 1.0]` -> `as_shot_wb = [1, 1, 1, 1]`
        let w = 48u32;
        let h = 48u32;
        let black = 512.0f32;
        let white = 16383.0f32;
        let span = white - black;

        // Top half: 0.25 neutral grey; Bottom-left: warm highlight with clipped Red (`16383`)
        let mut bayer_cfa = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = match ((y & 1), (x & 1)) {
                    (0, 0) => 0, // R
                    (1, 1) => 2, // B
                    _ => 1,      // G
                };
                let lin = if y < h / 2 {
                    0.25f32
                } else {
                    match col {
                        0 => 1.0f32,  // clipped at sensor white
                        1 => 0.82f32, // unclipped G carries highlight detail
                        _ => 0.65f32, // unclipped B
                    }
                };
                bayer_cfa[(y * w + x) as usize] = (black + lin * span).round() as u16;
            }
        }

        let mut dec_zero = DecodeSettings {
            raw_exposure_treatment: RawExposureTreatment::SourceReference,
            ..DecodeSettings::default()
        };
        let inp_zero = RawCfaInput {
            raw_width: w,
            raw_height: h,
            crop_x: 0,
            crop_y: 0,
            active_width: w,
            active_height: h,
            cfa_width: 2,
            cfa_height: 2,
            cfa_colors: vec![0, 1, 1, 2],
            cfa_u16: &bayer_cfa,
            black_per_color: [black; 4],
            black_pattern_w: 0,
            black_pattern_h: 0,
            black_pattern: Vec::new(),
            white_per_color: [white; 4],
            orientation: 1,
            xyz_to_cam,
            as_shot_wb: [1.0, 1.0, 1.0, 1.0],
            decode: dec_zero.clone(),
            max_long_edge: None,
            raw_black_pedestal: [0.0; 3],
        };
        let (out_0ev, nw, nh, temp_k, _tint) = runner
            .demosaic_to_prophoto(&gpu, &inp_zero)
            .expect("Bayer RCD 0 EV demosaic");
        assert_eq!((nw, nh), (w, h));
        assert!((temp_k - 6504.0).abs() < 150.0, "expected ~D65 temp, got {temp_k}");

        // +1 EV (`SourceReferencePlusOne`) must double linear ProPhoto mid-grey
        dec_zero.raw_exposure_treatment = RawExposureTreatment::SourceReferencePlusOne;
        let inp_plus1 = RawCfaInput {
            decode: dec_zero,
            ..inp_zero.clone()
        };
        let (out_1ev, _, _, _, _) = runner
            .demosaic_to_prophoto(&gpu, &inp_plus1)
            .expect("Bayer RCD +1 EV demosaic");

        let px0 = readback_f32_rgba(&gpu, &out_0ev);
        let px1 = readback_f32_rgba(&gpu, &out_1ev);
        let mid0 = px0[(12 * w + 24) as usize];
        let mid1 = px1[(12 * w + 24) as usize];
        assert!(
            (mid0[0] - mid0[1]).abs() < 0.008 && (mid0[1] - mid0[2]).abs() < 0.008,
            "neutral Bayer patch must stay achromatic in linear ProPhoto: {mid0:?}"
        );
        let gain = mid1[1] / mid0[1];
        assert!(
            (gain - 2.0).abs() < 0.03,
            "SourceReferencePlusOne must apply +1 EV (2.0x), got {gain}"
        );
        // Verify highlight headroom reconstruction produces finite positive values without NaNs
        let hi = px1[(36 * w + 24) as usize];
        assert!(
            hi[0].is_finite() && hi[1].is_finite() && hi[2].is_finite() && hi[0] > 1.2,
            "highlight headroom reconstruction failed: {hi:?}"
        );

        // Verify Robertson + CAT16 custom Temperature/Tint (`2000..10000 K`, `-150..+150`) roundtrip
        for &(tk, tn) in &[(2850.0, -25.0), (5500.0, 0.0), (8500.0, 40.0)] {
            let (x, y) = temperature_tint_to_xy(tk, tn);
            let (rk, rn) = xy_to_temperature_tint(x, y);
            assert!((rk - tk).abs() < 25.0, "Temp roundtrip {tk} -> {rk}");
            assert!((rn - tn).abs() < 2.5, "Tint roundtrip {tn} -> {rn}");
        }

        // Now test 6x6 Fujifilm X-Trans Markesteijn GPU demosaic!
        #[rustfmt::skip]
        let xtrans_pattern: Vec<u8> = vec![
            1, 2, 1, 1, 0, 1,
            0, 1, 0, 2, 1, 2,
            1, 2, 1, 1, 0, 1,
            1, 0, 1, 1, 2, 1,
            2, 1, 2, 0, 1, 0,
            1, 0, 1, 1, 2, 1,
        ];
        let mut xtrans_cfa = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let c = xtrans_pattern[((y % 6) * 6 + (x % 6)) as usize];
                let lin = if x < w / 2 {
                    0.30f32 // neutral grey left half
                } else {
                    match c {
                        0 => 0.55f32,
                        1 => 0.32f32,
                        _ => 0.18f32,
                    }
                };
                xtrans_cfa[(y * w + x) as usize] = (black + lin * span).round() as u16;
            }
        }
        let xtrans_inp = RawCfaInput {
            cfa_width: 6,
            cfa_height: 6,
            cfa_colors: xtrans_pattern,
            cfa_u16: &xtrans_cfa,
            decode: DecodeSettings {
                raw_exposure_treatment: RawExposureTreatment::SourceReference,
                ..DecodeSettings::default()
            },
            ..inp_zero
        };
        let (xt_out, _, _, _, _) = runner
            .demosaic_to_prophoto(&gpu, &xtrans_inp)
            .expect("X-Trans Markesteijn demosaic");
        let xt_px = readback_f32_rgba(&gpu, &xt_out);
        let xt_grey = xt_px[(24 * w + 12) as usize];
        assert!(
            (xt_grey[0] - xt_grey[1]).abs() < 0.015 && (xt_grey[1] - xt_grey[2]).abs() < 0.015,
            "X-Trans neutral patch must reconstruct achromatically: {xt_grey:?}"
        );
        let xt_warm = xt_px[(24 * w + 36) as usize];
        assert!(
            xt_warm[0] > xt_warm[1] && xt_warm[1] > xt_warm[2],
            "X-Trans chromatic patch ordering R > G > B failed: {xt_warm:?}"
        );
    }

    #[test]
    fn dx12_synthetic_dng_rawler_decode_proxy_cache_and_wic_raster_icc_exif() {
        let tmp = TempTestDir::new("decode-wic-dng");
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let svc = SpkRawIoService::new()
            .expect("SpkRawIoService::new")
            .with_proxy_cache_dir(tmp.path().join("proxies"));

        // 1. Write synthetic uncompressed 16-bit DNG with embedded DNG `OpcodeList3` (`FixVignetteRadial`)
        let w = 64u32;
        let h = 48u32;
        let mut cfa = vec![0u16; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let col = match ((y & 1), (x & 1)) {
                    (0, 0) => 0,
                    (1, 1) => 2,
                    _ => 1,
                };
                // Compensate `AsShotNeutral = [0.4914, 1.0, 0.8190]` so scene is neutral grey
                let cam_v = match col {
                    0 => 0.25 * 0.4914,
                    1 => 0.25 * 1.0,
                    _ => 0.25 * 0.8190,
                };
                cfa[(y * w + x) as usize] = (512.0f64 + cam_v * (16383.0 - 512.0)).round() as u16;
            }
        }
        // Build big-endian DNG OpcodeList3 with 1 opcode: FixVignetteRadial (id=3)
        let mut op3 = Vec::new();
        op3.extend_from_slice(&1u32.to_be_bytes()); // count = 1
        op3.extend_from_slice(&3u32.to_be_bytes()); // id = 3 (FixVignetteRadial)
        op3.extend_from_slice(&0x01030000u32.to_be_bytes()); // dng_spec_version
        op3.extend_from_slice(&0u32.to_be_bytes()); // flags
        op3.extend_from_slice(&56u32.to_be_bytes()); // size = 7 doubles = 56 bytes
        for val in [-0.25f64, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5] {
            op3.extend_from_slice(&val.to_be_bytes());
        }
        assert!(parse_dng_opcode_list3(&op3).is_some(), "OpcodeList3 should parse");

        let dng_path = tmp.path().join("test_scene.dng");
        std::fs::write(&dng_path, build_synthetic_dng_bytes(w, h, &cfa, Some(&op3)))
            .expect("write synthetic DNG");
        assert!(
            read_embedded_lens_profile(&dng_path).is_some(),
            "read_embedded_lens_profile should extract DNG OpcodeList3"
        );

        let mut dec_settings = DecodeSettings::default();
        dec_settings.lens_correction = true;
        dec_settings.vignette_amount = 100.0;

        let req = DecodeRequest {
            path: dng_path.clone(),
            max_long_edge: Some(32),
            decode: dec_settings,
            prefer_system_wic: false,
        };
        let decoded1 = svc.decode_to_gpu(&gpu, &req).expect("decode DNG via rawler");
        assert!(decoded1.is_raw);
        assert_eq!((decoded1.native_width, decoded1.native_height), (w, h));
        assert_eq!((decoded1.linear_prophoto.width, decoded1.linear_prophoto.height), (32, 24));

        // Second call hits `"SPKRAWP1"` RawProxyCache on disk!
        let decoded2 = svc.decode_to_gpu(&gpu, &req).expect("decode DNG from RawProxy");
        assert!(
            decoded2.linear_prophoto.stamp.starts_with("proxy:raw-"),
            "expected RawProxy hit stamp, got {}",
            decoded2.linear_prophoto.stamp
        );

        // 2. Write Display P3 JPEG with full EXIF tags and verify both `image+moxcms` and Win11 COM `WIC` decode!
        let p3_icc = load_export_icc_profile(ExportColour::DisplayP3).expect("DisplayP3 ICC");
        let src_exif = ExifMetadata {
            iso: Some(400),
            shutter_seconds: Some(1.0 / 250.0),
            shutter_display: Some("1/250 s".into()),
            aperture_f: Some(2.8),
            focal_length_mm: Some(50.0),
            focal_length_35mm: None,
            exposure_bias_ev: None,
            camera_make: Some("Sony".into()),
            camera_model: Some("ILCE-7RM5".into()),
            lens_make: None,
            lens_model: Some("FE 50mm F1.4 GM".into()),
            capture_date: Some("2026:05:18 14:30:00".into()),
            orientation: 1,
        };
        let exif_bytes = build_sanitized_exif_tiff_bytes(&src_exif, Some(300));

        let rw = 32u32;
        let rh = 24u32;
        // Pure Display P3 red `(255, 0, 0)` — in linear ProPhoto RGB, Display P3 red has nonzero G (> 0.05)!
        let mut rgb_raw = Vec::with_capacity((rw * rh * 3) as usize);
        for _ in 0..(rw * rh) {
            rgb_raw.extend_from_slice(&[230u8, 40u8, 30u8]);
        }
        let mut jpeg_buf = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg_buf, 98)
            .write_image(&rgb_raw, rw, rh, image::ExtendedColorType::Rgb8)
            .expect("encode test JPEG");
        let mut jpeg = Jpeg::from_bytes(ImgBytes::from(jpeg_buf)).expect("parse JPEG");
        jpeg.set_icc_profile(Some(ImgBytes::from(p3_icc)));
        jpeg.set_exif(Some(ImgBytes::from(exif_bytes)));
        let mut tagged_jpeg = Vec::new();
        jpeg.encoder().write_to(&mut tagged_jpeg).expect("mux JPEG");
        let jpg_path = tmp.path().join("p3_tagged.jpg");
        std::fs::write(&jpg_path, &tagged_jpeg).expect("write tagged JPEG");

        let read_exif = svc.read_exif(&jpg_path);
        assert_eq!(read_exif.iso, Some(400));
        assert_eq!(read_exif.camera_make.as_deref(), Some("Sony"));
        assert_eq!(read_exif.camera_model.as_deref(), Some("ILCE-7RM5"));
        assert_eq!(read_exif.lens_model.as_deref(), Some("FE 50mm F1.4 GM"));
        assert!((read_exif.aperture_f.unwrap() - 2.8).abs() < 0.02);
        assert!((read_exif.focal_length_mm.unwrap() - 50.0).abs() < 0.02);
        assert_eq!(read_exif.capture_date_ymd().as_deref(), Some("2026-05-18"));

        let raster_dec = svc
            .decode_to_gpu(
                &gpu,
                &DecodeRequest {
                    path: jpg_path.clone(),
                    max_long_edge: None,
                    decode: DecodeSettings::default(),
                    prefer_system_wic: false,
                },
            )
            .expect("decode Display P3 JPEG via image+moxcms");
        assert!(!raster_dec.is_raw);
        let wic_dec = svc
            .decode_to_gpu(
                &gpu,
                &DecodeRequest {
                    path: jpg_path.clone(),
                    max_long_edge: None,
                    decode: DecodeSettings::default(),
                    prefer_system_wic: true,
                },
            )
            .expect("decode Display P3 JPEG via Windows 11 WIC");
        let px_rust = readback_f32_rgba(&gpu, &raster_dec.linear_prophoto)[0];
        let px_wic = readback_f32_rgba(&gpu, &wic_dec.linear_prophoto)[0];
        assert!(
            (px_rust[0] - px_wic[0]).abs() < 0.02
                && (px_rust[1] - px_wic[1]).abs() < 0.02
                && (px_rust[2] - px_wic[2]).abs() < 0.02,
            "Rust moxcms ({px_rust:?}) and Win11 WIC ({px_wic:?}) ICC -> ProPhoto mismatch"
        );

        // 3. Verify EXIF Orientation = 6 (90° CW) uprighting on Win11 WIC decode (`32x24` -> `24x32`)
        let mut exif_rot6 = build_sanitized_exif_tiff_bytes(&src_exif, None);
        // Locate IFD0 tag 0x0112 (Orientation, SHORT=3, count=1) and set value to 6
        let ifd0_cnt = u16::from_le_bytes([exif_rot6[8], exif_rot6[9]]) as usize;
        for idx in 0..ifd0_cnt {
            let e = 10 + idx * 12;
            if u16::from_le_bytes([exif_rot6[e], exif_rot6[e + 1]]) == 0x0112 {
                exif_rot6[e + 8..e + 10].copy_from_slice(&6u16.to_le_bytes());
            }
        }
        let mut rot_j = Jpeg::from_bytes(ImgBytes::from(
            std::fs::read(&jpg_path).expect("read base jpeg"),
        ))
        .unwrap();
        rot_j.set_exif(Some(ImgBytes::from(exif_rot6)));
        let mut rot_bytes = Vec::new();
        rot_j.encoder().write_to(&mut rot_bytes).unwrap();
        let rot_path = tmp.path().join("p3_orient6.jpg");
        std::fs::write(&rot_path, &rot_bytes).unwrap();
        assert_eq!(svc.read_exif(&rot_path).orientation, 6);

        let wic_rot = svc
            .decode_to_gpu(
                &gpu,
                &DecodeRequest {
                    path: rot_path,
                    max_long_edge: None,
                    decode: DecodeSettings::default(),
                    prefer_system_wic: true,
                },
            )
            .expect("decode Orientation=6 JPEG via WIC");
        assert_eq!(
            (wic_rot.native_width, wic_rot.native_height),
            (rh, rw),
            "WIC decode must apply EXIF Orientation=6 (32x24 -> 24x32)"
        );
        assert_eq!(
            (wic_rot.linear_prophoto.width, wic_rot.linear_prophoto.height),
            (rh, rw)
        );
    }

    #[test]
    fn dx12_adobe_lcp_streaming_xml_interpolation_and_gpu_warp() {
        let lcp_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
                   xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
   <photoshop:CameraProfiles>
    <rdf:Seq>
     <rdf:li>
      <rdf:Description stCamera:CameraPrettyName="Sony ILCE-7RM5"
                       stCamera:LensPrettyName="FE 24-70mm F2.8 GM II"
                       stCamera:CameraRawProfile="True"
                       stCamera:SensorFormatFactor="1.0"
                       stCamera:ImageWidth="6000"
                       stCamera:ImageLength="4000"
                       stCamera:FocalLength="24.0"
                       stCamera:FocusDistance="3.0"
                       stCamera:ApertureValue="2.970854">
       <stCamera:PerspectiveModel>
        <rdf:Description stCamera:FocalLengthX="0.666667"
                         stCamera:FocalLengthY="0.666667"
                         stCamera:ImageXCenter="0.5"
                         stCamera:ImageYCenter="0.5"
                         stCamera:RadialDistortParam1="-0.12"
                         stCamera:RadialDistortParam2="0.03"
                         stCamera:RadialDistortParam3="-0.005"
                         stCamera:TangentialDistortParam1="0.001"
                         stCamera:TangentialDistortParam2="-0.001"/>
        <stCamera:VignetteModel stCamera:FocalLengthX="0.666667"
                                stCamera:FocalLengthY="0.666667"
                                stCamera:VignetteModelParam1="-0.55"
                                stCamera:VignetteModelParam2="0.15"/>
        <stCamera:ChromaticRedGreenModel stCamera:FocalLengthX="0.666667"
                                         stCamera:ScaleFactor="1.0012"
                                         stCamera:RadialDistortParam1="0.0008"/>
        <stCamera:ChromaticBlueGreenModel stCamera:FocalLengthX="0.666667"
                                          stCamera:ScaleFactor="0.9988"
                                          stCamera:RadialDistortParam1="-0.0008"/>
       </stCamera:PerspectiveModel>
      </rdf:Description>
     </rdf:li>
     <rdf:li>
      <rdf:Description stCamera:CameraPrettyName="Sony ILCE-7RM5"
                       stCamera:LensPrettyName="FE 24-70mm F2.8 GM II"
                       stCamera:CameraRawProfile="True"
                       stCamera:SensorFormatFactor="1.0"
                       stCamera:ImageWidth="6000"
                       stCamera:ImageLength="4000">
       <stCamera:FocalLength>50.0</stCamera:FocalLength>
       <stCamera:FocusDistance>3.0</stCamera:FocusDistance>
       <stCamera:ApertureValue>2.970854</stCamera:ApertureValue>
       <stCamera:PerspectiveModel>
        <rdf:Description stCamera:FocalLengthX="1.388889"
                         stCamera:FocalLengthY="1.388889"
                         stCamera:ImageXCenter="0.5"
                         stCamera:ImageYCenter="0.5"
                         stCamera:RadialDistortParam1="0.14"
                         stCamera:RadialDistortParam2="0.02"/>
        <stCamera:VignetteModel stCamera:FocalLengthX="1.388889"
                                stCamera:VignetteModelParam1="-0.45"/>
       </stCamera:PerspectiveModel>
      </rdf:Description>
     </rdf:li>
    </rdf:Seq>
   </photoshop:CameraProfiles>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;

        let doc = LcpDocument::parse_str(lcp_xml).expect("parse streaming Adobe .lcp XML");
        assert_eq!(doc.variants.len(), 1);
        assert_eq!(doc.variants[0].entries.len(), 2);

        // Interpolate at 35mm f/2.8 (brackets 24mm barrel and 50mm pincushion)
        let target = LcpTarget {
            width: 96.0,
            height: 64.0,
            sensor_factor: Some(1.0),
            focal_mm: Some(35.0),
            focus_distance_m: Some(3.0),
            aperture_f: Some(2.8),
        };
        let profile = doc
            .interpolate_profile(&target, true)
            .expect("interpolated 35mm LensProfile");
        assert!(profile.corrects());
        assert!(profile.distortion.is_some());
        assert!(profile.vignetting.is_some());
        assert!(profile.red_scale.is_some());
        assert!(profile.blue_scale.is_some());

        // Verify both 24mm (`k1 < 0`, `hide_zoom == 1.0`) and 50mm (`k1 > 0`, `hide_zoom > 1.01`)
        let profile_24 = doc
            .interpolate_profile(
                &LcpTarget {
                    focal_mm: Some(24.0),
                    ..target
                },
                true,
            )
            .expect("24mm LensProfile");
        assert!((profile_24.hide_zoom(96.0, 64.0, 1.0, 1.0) - 1.0).abs() < 1e-6);

        let profile_50 = doc
            .interpolate_profile(
                &LcpTarget {
                    focal_mm: Some(50.0),
                    ..target
                },
                true,
            )
            .expect("50mm LensProfile");
        let hz = profile_50.hide_zoom(96.0, 64.0, 1.0, 1.0);
        assert!(hz > 1.01, "expected hide_zoom > 1.01 for pincushion k1 > 0, got {hz}");

        let gpu = GpuContext::new_headless().expect("headless GPU");
        let w = 96u32;
        let h = 64u32;
        let uniform_src = vec![[0.35f32, 0.35f32, 0.35f32, 1.0f32]; (w * h) as usize];
        let src_gpu = upload_f32_rgba(&gpu, w, h, &uniform_src, "lcp-src");

        let warp_runner = GpuLensWarpRunner::new();
        let decode_warp = DecodeSettings {
            lens_correction: true,
            lens_profile: Some(LensProfileChoice {
                id: doc.id.clone(),
                name: "FE 24-70mm F2.8 GM II".into(),
                make: Some("Sony".into()),
            }),
            hide_distorted_areas: true,
            chromatic_aberration_enabled: true,
            distortion_amount: 100.0,
            ca_amount: 100.0,
            vignette_amount: 100.0,
            ..DecodeSettings::default()
        };
        let warped = warp_runner
            .apply_profile(&gpu, &src_gpu, &profile_50, &decode_warp)
            .expect("GPU lens_profile_warp.wgsl");
        let warped_px = readback_f32_rgba(&gpu, &warped);

        // With `hide_distorted_areas = true`, all 4 corners must stay inside sensor bounds (non-black)
        // AND brighter than center (`0.35`) due to `vignette_amount = 100` compensation!
        let center = warped_px[((h / 2) * w + (w / 2)) as usize];
        for &(cx, cy) in &[(0u32, 0u32), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
            let corner = warped_px[(cy * w + cx) as usize];
            assert!(
                corner[3] > 0.99 && corner[1] > center[1] + 0.02,
                "corner ({cx},{cy}) = {corner:?} should be non-black and vignette-boosted above center {center:?}"
            );
        }
    }

    #[test]
    fn dx12_output_transform_gamut_proof_cineon_view_and_win11_display_color() {
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let svc = SpkRawIoService::new().expect("SpkRawIoService::new");

        // 1. Verify OutputTransform (`_tex`, `_f16`, `_u8`) across all 4 colour spaces
        let w = 16u32;
        let h = 16u32;
        let mut prophoto_px = vec![[0.5f32, 0.5f32, 0.5f32, 1.0f32]; (w * h) as usize];
        // Inject ultra-wide-gamut saturated ProPhoto primary at pixel 1 to exercise CAM16 C_max gamut compression
        prophoto_px[1] = [0.95, 0.02, 0.01, 1.0];
        prophoto_px[2] = [0.01, 0.92, 0.02, 1.0];
        let src_gpu = upload_f32_rgba(&gpu, w, h, &prophoto_px, "ot-src");

        for target in [
            ColorSpaceTarget::SRgb,
            ColorSpaceTarget::DisplayP3,
            ColorSpaceTarget::AdobeRgb1998,
            ColorSpaceTarget::ProPhotoRgb,
        ] {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ot-test") });
            let mapped_tex = svc
                .apply_output_transform(&gpu, &mut enc, &src_gpu, target)
                .expect("apply_output_transform");
            gpu.queue.submit(Some(enc.finish()));
            let tex_px = readback_f32_rgba(&gpu, &mapped_tex);
            let grey = tex_px[0];
            assert!(
                (grey[0] - grey[1]).abs() < 0.005 && (grey[1] - grey[2]).abs() < 0.005,
                "neutral grey drifted in {target:?}: {grey:?}"
            );
            for p in &tex_px[1..3] {
                for &ch in &p[..3] {
                    assert!(
                        ch.is_finite() && (0.0..=1.001).contains(&ch),
                        "CAM16 gamut mapper left out-of-bounds value {ch} in {target:?}"
                    );
                }
            }

            let setup = svc
                .output_transform_setup("ProPhoto RGB", target.engine_name(), false)
                .expect("output_transform_setup");
            let u16_rgba = svc
                .output_transformer()
                .transform_to_u16_rgba(&gpu, &src_gpu, &setup)
                .expect("spk_output_transform_f16");
            let u8_rgba = svc
                .output_transformer()
                .transform_to_u8_rgba(&gpu, &src_gpu, &setup)
                .expect("spk_output_transform_u8");
            assert_eq!(u16_rgba.len(), (w * h * 4) as usize);
            assert_eq!(u8_rgba.len(), (w * h * 4) as usize);
            assert_eq!(u16_rgba[3], 65535);
            assert_eq!(u8_rgba[3], 255);
        }

        // 2. Verify GamutProof (`Display P3 -> sRGB` & `Adobe RGB (1998) -> Display P3`) + watermark hold note preservation
        let mut p3_enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("p3-enc") });
        let p3_canvas = svc
            .apply_output_transform(&gpu, &mut p3_enc, &src_gpu, ColorSpaceTarget::DisplayP3)
            .expect("ProPhoto -> Display P3");
        gpu.queue.submit(Some(p3_enc.finish()));

        let hold_note = WatermarkHoldNote {
            marks: vec![WatermarkPlacement {
                id: Uuid::new_v4(),
                enabled: true,
                stage: WatermarkStage::Full,
                anchor: WatermarkAnchor::BottomRight,
                offset_x: 0.0,
                offset_y: 0.0,
                scale: 0.12,
                opacity: 1.0,
                fill: WatermarkFill::Picture {
                    asset_id: "test-wm".into(),
                },
            }],
            frame_width: w,
            frame_height: h,
        };
        svc.gamut_proof()
            .note_watermarks(&p3_canvas.stamp, hold_note.clone());

        let proof_srgb = svc
            .proof_canvas(&gpu, &p3_canvas, Some(ColorSpaceTarget::SRgb))
            .expect("GamutProof Display P3 -> sRGB");
        assert_eq!(
            svc.gamut_proof().noted_watermarks(&proof_srgb.stamp),
            Some(hold_note),
            "GamutProof must carry WatermarkHoldNote onto proofed canvas handle"
        );
        // Proofing neutral grey must produce zero false-color overlay
        let proof_px = readback_f32_rgba(&gpu, &proof_srgb)[0];
        assert!((proof_px[0] - proof_px[1]).abs() < 0.005 && (proof_px[1] - proof_px[2]).abs() < 0.005);

        let proof_argb_to_p3 = svc
            .proof_between(
                &gpu,
                &p3_canvas,
                ColorSpaceTarget::AdobeRgb1998,
                ColorSpaceTarget::DisplayP3,
            )
            .expect("GamutProof Adobe RGB (1998) -> Display P3");
        assert_eq!(proof_argb_to_p3.width, w);

        // 3. Verify `CineonView` (`65^3` `DIView-Cineon-to-ProPhoto.cube.zst` via `ruzstd`)
        let cv = svc.cineon_view().expect("65^3 CineonView loaded");
        assert_eq!(cv.lut_size(), 65);
        let mut cineon_in = vec![[95.0 / 1023.0, 95.0 / 1023.0, 95.0 / 1023.0, 1.0]; 4];
        cineon_in[1] = [445.0 / 1023.0, 445.0 / 1023.0, 445.0 / 1023.0, 1.0];
        cineon_in[2] = [685.0 / 1023.0, 685.0 / 1023.0, 685.0 / 1023.0, 1.0];
        cineon_in[3] = [900.0 / 1023.0, 900.0 / 1023.0, 900.0 / 1023.0, 1.0];
        let cineon_gpu = upload_f32_rgba(&gpu, 2, 2, &cineon_in, "di-cineon");
        let viewed = svc
            .apply_cineon_view(&gpu, &cineon_gpu)
            .expect("spk_cineon_view 3D LUT");
        let v_px = readback_f32_rgba(&gpu, &viewed);
        assert!(
            v_px[0][1] < v_px[1][1] && v_px[1][1] < v_px[2][1] && v_px[2][1] <= v_px[3][1],
            "CineonView 65^3 LUT must be monotonically increasing from D_min to highlight: {v_px:?}"
        );

        // 4. Verify Windows 11 WCS + DXGI `scRGB` display color query & `MonitorColorTransform`
        let disp = svc.refresh_display_color();
        assert!(disp.sdr_white_level_nits >= 40.0 && disp.sdr_white_level_nits <= 1000.0);
        assert!(disp.scrgb_sdr_white_scale() >= 0.5);
        let mon_xform = svc.monitor_color_transform();
        let mapped_mon = mon_xform
            .transform_rgba_f32(ColorSpaceTarget::DisplayP3, &[0.5, 0.5, 0.5, 1.0])
            .expect("moxcms monitor transform");
        assert!((mapped_mon[0] - 0.5).abs() < 0.15);
        let lut33 = mon_xform
            .bake_33x3_lut_rgba(ColorSpaceTarget::DisplayP3)
            .expect("bake 33^3 monitor LUT");
        assert_eq!(lut33.len(), 33 * 33 * 33 * 4);
    }

    #[test]
    fn dx12_atomic_export_roundtrip_ultrahdr_sizing_naming_and_13_paper_print_sheet() {
        let tmp = TempTestDir::new("export-print");
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let svc = SpkRawIoService::new().expect("SpkRawIoService::new");

        // Prepare source file with EXIF so ExportNaming & EXIF sanitizer pick up Original Name + Date
        let src_path = tmp.path().join("DSC04210.jpg");
        {
            let mut jb = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jb, 90)
                .write_image(&[128u8; 12 * 8 * 3], 12, 8, image::ExtendedColorType::Rgb8)
                .unwrap();
            let exif_b = build_sanitized_exif_tiff_bytes(
                &ExifMetadata {
                    iso: Some(160),
                    shutter_seconds: Some(1.0 / 500.0),
                    aperture_f: Some(4.0),
                    focal_length_mm: Some(35.0),
                    camera_make: Some("Canon".into()),
                    camera_model: Some("EOS R5".into()),
                    capture_date: Some("2026:07:04 09:15:22".into()),
                    ..ExifMetadata::default()
                },
                None,
            );
            let mut j = Jpeg::from_bytes(ImgBytes::from(jb)).unwrap();
            j.set_exif(Some(ImgBytes::from(exif_b)));
            let mut out = Vec::new();
            j.encoder().write_to(&mut out).unwrap();
            std::fs::write(&src_path, out).unwrap();
        }

        // Build developed working ProPhoto ROMM image (80x60) with HDR highlights > 1.0 in top rows
        let w = 80u32;
        let h = 60u32;
        let mut working_px = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let u = (x as f32) / ((w - 1) as f32);
                let v = (y as f32) / ((h - 1) as f32);
                let hi = if y < 12 { 1.85 } else { 0.25 + 0.55 * u };
                working_px.push([hi, 0.22 + 0.5 * v, 0.30 + 0.3 * u, 1.0]);
            }
        }
        let working_gpu = upload_f32_rgba(&gpu, w, h, &working_px, "developed-working");

        // 1. Verify all 6 `SizePage` modes NEVER upscale past `(80, 60)`!
        for size_mode in [
            ExportSize::Full,
            ExportSize::Megapixels(24.0),
            ExportSize::LongEdge(4000),
            ExportSize::ShortEdge(3000),
            ExportSize::Preview,
            ExportSize::Print(PrintSizeMeasure {
                width_mm: Some(500.0),
                height_mm: Some(400.0),
                unit: PrintUnit::Mm,
            }),
        ] {
            let r = ExportRecipe {
                size: size_mode,
                ppi: 300,
                ..ExportRecipe::default()
            };
            let sized = plan_export_size(&r, w, h, None, None).expect("plan_export_size");
            assert!(
                sized.width <= w && sized.height <= h,
                "SizePage mode {size_mode:?} upscaled {}x{} past {w}x{h}",
                sized.width,
                sized.height
            );
        }
        let downsized = plan_export_size(
            &ExportRecipe {
                size: ExportSize::LongEdge(40),
                ..ExportRecipe::default()
            },
            w,
            h,
            None,
            None,
        )
        .unwrap();
        assert_eq!((downsized.width, downsized.height), (40, 30));

        // 2. Verify 4-chip `ExportNaming` + `NamingChipBoard` + collision avoidance (`-2`, `-3`)
        assert_eq!(stock_naming_token("Kodak Professional Portra 400"), "Portra_400");
        let mut board = NamingChipBoard::default();
        board.toggle(NamingChip::OriginalName); // cannot turn off last active chip!
        assert_eq!(board.chosen, vec![NamingChip::OriginalName]);
        board.toggle(NamingChip::Film);
        board.toggle(NamingChip::Paper);
        board.toggle(NamingChip::Date);
        board.separator = NamingSeparator::Hyphen;

        let out_dir = tmp.path().join("exports");
        let mut edit_hdr = FrameEdit::default();
        edit_hdr.film_stock = "kodak_portra_400".into();
        edit_hdr.print_stock = "kodak_portra_endura".into();
        edit_hdr.hdr.enable_hdr = true;
        edit_hdr.hdr.peak_stops = 2.0;

        let hdr_curve = HdrSessionCurve {
            lo_log2: -2.0,
            hi_log2: 2.0,
            top_log2: 2.0,
            kappa: 1.0,
            rho_max: 4.0,
            tau: 0.15,
            grain_sigma_px: 0.0,
            ks_256: (0..256).map(|i| 1.0 + (i as f32 / 255.0) * 1.5).collect(),
            slope_256: vec![1.0; 256],
        };

        // 3. Export JPEG 8-bit with UltraHDR Gain Map + ICC + EXIF + 4-chip Naming, plus collision `-2`!
        let mut jpeg_recipe = ExportRecipe::built_in()[0].clone();
        jpeg_recipe.colour = ExportColour::DisplayP3;
        jpeg_recipe.naming = board.to_export_naming();
        jpeg_recipe.tags_resolution = true;
        jpeg_recipe.ppi = 300;

        let job_jpeg = ExportJob {
            source_path: src_path.clone(),
            developed_working: working_gpu.clone(),
            edit: edit_hdr.clone(),
            recipe: jpeg_recipe.clone(),
            print_layout: None,
            destination_folder: out_dir.clone(),
            hdr_curve: Some(hdr_curve),
        };
        let out_j1 = svc.export_frame(&gpu, &job_jpeg).expect("JPEG UltraHDR export #1");
        let out_j2 = svc.export_frame(&gpu, &job_jpeg).expect("JPEG UltraHDR export #2 collision");

        let stem1 = out_j1.written_path.file_stem().unwrap().to_str().unwrap();
        let stem2 = out_j2.written_path.file_stem().unwrap().to_str().unwrap();
        assert_eq!(stem1, "DSC04210-Portra_400-Portra_Endura-2026-07-04");
        assert_eq!(stem2, format!("{stem1}-2"));

        // Inspect muxed UltraHDR JPEG (`hdrgm` XMP + MPF 2-image directory + ICC + EXIF)
        let jpeg_bytes = std::fs::read(&out_j1.written_path).unwrap();
        let uhdr = read_ultrahdr_jpeg(&jpeg_bytes).expect("read_ultrahdr_jpeg");
        assert_eq!(uhdr.primary_version.as_deref(), Some("1.0"));
        assert_eq!(uhdr.map_version.as_deref(), Some("1.0"));
        assert_eq!(uhdr.iso_21496_flags, Some(0x40), "ISO 21496-1 single-channel flags must be 0x40");
        assert_eq!(uhdr.directory_semantics, vec!["Primary", "GainMap"]);
        assert!(uhdr.mpf_map_size > 64);
        let parsed_j = Jpeg::from_bytes(ImgBytes::from(jpeg_bytes)).unwrap();
        assert!(parsed_j.icc_profile().is_some(), "JPEG must embed Display P3 ICC");
        assert!(parsed_j.exif().is_some(), "JPEG must embed sanitized EXIF");

        // 4. Export built-in PNG 8-bit lossless (`recipes[4]`) and verify `iCCP`, `eXIf`, `pHYs`
        let mut png_recipe = ExportRecipe::built_in()[4].clone();
        assert_eq!(png_recipe.format, ExportFormat::PNG);
        png_recipe.tags_resolution = true;
        png_recipe.ppi = 240;
        let out_png = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    recipe: png_recipe,
                    hdr_curve: None,
                    ..job_jpeg.clone()
                },
            )
            .expect("PNG 8-bit export");
        let png_parsed = Png::from_bytes(ImgBytes::from(std::fs::read(&out_png.written_path).unwrap())).unwrap();
        assert!(png_parsed.icc_profile().is_some(), "PNG must embed iCCP");
        assert!(png_parsed.chunk_by_type(*b"eXIf").is_some(), "PNG must embed eXIf");
        assert!(png_parsed.chunk_by_type(*b"pHYs").is_some(), "PNG must embed pHYs DPI");

        // 5. Export built-in TIFF 16-bit ProPhoto (`recipes[3]`) and verify 16-bit samples
        let tiff_recipe = ExportRecipe::built_in()[3].clone();
        assert_eq!(tiff_recipe.format, ExportFormat::TIFF);
        let out_tiff = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    recipe: tiff_recipe,
                    hdr_curve: None,
                    ..job_jpeg.clone()
                },
            )
            .expect("TIFF 16-bit ProPhoto export");
        let tiff_dyn = image::open(&out_tiff.written_path).expect("decode 16-bit TIFF");
        assert!(
            matches!(
                tiff_dyn,
                image::DynamicImage::ImageRgb16(_) | image::DynamicImage::ImageRgba16(_)
            ),
            "TIFF export must be true 16-bit per channel"
        );

        // 6. Test built-in JPEG Display P3 (`recipes[1]`) and HEIF 8-bit (`recipes[2]`):
        //    HEIF succeeds via Win11 WIC or returns clean codec refusal if HEVC extension is absent
        let p3_jpg_recipe = ExportRecipe::built_in()[1].clone();
        assert_eq!(p3_jpg_recipe.format, ExportFormat::JPEG);
        let out_p3_jpg = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    recipe: p3_jpg_recipe,
                    hdr_curve: None,
                    ..job_jpeg.clone()
                },
            )
            .expect("JPEG Display P3 built-in export");
        assert!(out_p3_jpg.written_path.is_file());

        let heif_recipe = ExportRecipe::built_in()[2].clone();
        assert_eq!(heif_recipe.format, ExportFormat::HEIF);
        let hdr_error = svc.export_frame(
            &gpu,
            &ExportJob { recipe: heif_recipe.clone(), ..job_jpeg.clone() },
        ).expect_err("WIC must not publish SDR as HDR HEIF");
        assert!(hdr_error.to_string().contains("HDR HEIF"));
        let mut sdr_edit = job_jpeg.edit.clone();
        sdr_edit.hdr.enable_hdr = false;
        let heif_res = svc.export_frame(
            &gpu,
            &ExportJob {
                recipe: heif_recipe,
                edit: sdr_edit,
                hdr_curve: None,
                ..job_jpeg.clone()
            },
        );
        match heif_res {
            Ok(outcome) => {
                assert!(outcome.written_path.is_file() && outcome.bytes > 0);
            }
            Err(SpkError::Io(msg)) => {
                assert!(
                    msg.contains("HEIF"),
                    "unexpected HEIF WIC fallback message: {msg}"
                );
            }
            Err(other) => panic!("unexpected HEIF error variant: {other}"),
        }

        // 7. Verify 13-paper `PrintSheetComposer` (`Fit` & `Fill`, borders, 3x3 position, SDR JPEG & TIFF)
        assert_eq!(PrintPaper::ALL.len(), 13);
        let sample_rgba8 = vec![120u8; 40 * 30 * 4];
        for &paper in &PrintPaper::ALL {
            let layout = PrintLayout {
                paper,
                ppi: 72, // fast test sheet resolution across all 13 papers
                margins: PrintMargins::all(5.0),
                border_mm: 2.0,
                placement: PrintPlacement::Fit,
                position: PrintPosition { column: 2, row: 2 },
                ..PrintLayout::default()
            };
            let (plan, composed) = svc
                .compose_print_sheet(
                    &PrintSheetBuffer::Rgba8 {
                        width: 40,
                        height: 30,
                        pixels: sample_rgba8.clone(),
                    },
                    &layout,
                )
                .unwrap_or_else(|e| panic!("PrintSheetComposer failed on {paper:?}: {e}"));
            assert_eq!(composed.width(), plan.sheet_width_px);
            assert_eq!(composed.height(), plan.sheet_height_px);
            if let PrintSheetBuffer::Rgba8 { pixels, .. } = composed {
                // Top-left margin pixel `(0, 0)` must be pure paper white `[255, 255, 255, 255]`
                assert_eq!(&pixels[0..4], &[255, 255, 255, 255]);
            }
        }

        // Full atomic PrintSheet export for both SDR JPEG (Fit) and 16-bit TIFF (Fill)
        let print_layout_fill = PrintLayout {
            paper: PrintPaper::In4x6,
            ppi: 100,
            margins: PrintMargins::all(6.0),
            border_mm: 3.0,
            placement: PrintPlacement::Fill,
            position: PrintPosition::CENTRE,
            ..PrintLayout::default()
        };
        let sheet_jpg = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    recipe: ExportRecipe::built_in()[0].clone(),
                    print_layout: Some(print_layout_fill.clone()),
                    hdr_curve: None,
                    ..job_jpeg.clone()
                },
            )
            .expect("PrintSheet JPEG export");
        assert!(sheet_jpg.width > w && sheet_jpg.height > h);

        let sheet_tif = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    recipe: ExportRecipe::built_in()[3].clone(),
                    print_layout: Some(print_layout_fill),
                    hdr_curve: None,
                    ..job_jpeg
                },
            )
            .expect("PrintSheet TIFF 16-bit export");
        assert_eq!((sheet_tif.width, sheet_tif.height), (sheet_jpg.width, sheet_jpg.height));

        // Ensure zero `.partial-*` temp files remain in destination directory!
        for entry in std::fs::read_dir(&out_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.contains(".partial-"),
                "leftover atomic temp file found: {name}"
            );
        }
    }

    #[test]
    fn dx12_export_lut_local_masks_full_watermarks_di_cineon_exif_and_gamut_proof_roundtrip() {
        use spk_contracts::model::{
            CubeLutData, LinearGradientMask, Lut3dRef, LutEncoding, MaskCombineOp, MaskGeometry,
            MaskLayer, MaskMadeOn, MaskPart, MaskStage, RadialGradientMask,
        };

        let tmp = TempTestDir::new("export-parity-all");
        let gpu = GpuContext::new_headless().expect("headless GPU");
        let luts_dir = tmp.path().join("LUTs");
        std::fs::create_dir_all(&luts_dir).unwrap();
        let wm_dir = tmp.path().join("Watermarks");
        std::fs::create_dir_all(&wm_dir).unwrap();

        let svc = SpkRawIoService::new()
            .expect("SpkRawIoService::new")
            .with_proxy_cache_dir(tmp.path().join("proxies"))
            .with_luts_dir(&luts_dir)
            .with_watermarks_dir(&wm_dir);

        // 1. `RawProxyCache::proxy_file_name` MUST hash `decode.ca_amount` & file mtime!
        let dummy_raw = tmp.path().join("sample.dng");
        std::fs::write(&dummy_raw, b"dummy-raw-v1").unwrap();
        let mut dec_a = DecodeSettings::default();
        dec_a.lens_correction = true;
        dec_a.chromatic_aberration_enabled = true;
        dec_a.ca_amount = 100.0;
        let mut dec_b = dec_a.clone();
        dec_b.ca_amount = 40.0;
        assert_ne!(
            RawProxyCache::proxy_file_name(&dummy_raw, &dec_a, 1600, false),
            RawProxyCache::proxy_file_name(&dummy_raw, &dec_b, 1600, false),
            "RawProxyCache key must change when decode.ca_amount changes!"
        );

        // 2. Multi-variant `.lcp` camera/lens & `prefer_raw = false` raster matching
        let multi_lcp_xml = r#"<?xml version="1.0" encoding="utf-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
                   xmlns:stCamera="http://ns.adobe.com/photoshop/1.0/camera-profile">
   <photoshop:CameraProfiles><rdf:Seq>
    <rdf:li><rdf:Description stCamera:CameraPrettyName="Canon EOS R5"
                             stCamera:LensPrettyName="RF 50mm F1.2L USM"
                             stCamera:CameraRawProfile="True"
                             stCamera:FocalLength="50.0">
     <stCamera:PerspectiveModel><rdf:Description stCamera:FocalLengthX="1.38" stCamera:FocalLengthY="1.38" stCamera:RadialDistortParam1="-0.22"/></stCamera:PerspectiveModel>
    </rdf:Description></rdf:li>
    <rdf:li><rdf:Description stCamera:CameraPrettyName="Nikon Z 8"
                             stCamera:LensPrettyName="NIKKOR Z 35mm f/1.8 S"
                             stCamera:CameraRawProfile="False"
                             stCamera:FocalLength="35.0">
     <stCamera:PerspectiveModel><rdf:Description stCamera:FocalLengthX="0.97" stCamera:FocalLengthY="0.97" stCamera:RadialDistortParam1="0.16"/></stCamera:PerspectiveModel>
    </rdf:Description></rdf:li>
   </rdf:Seq></photoshop:CameraProfiles>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>"#;
        let multi_doc = LcpDocument::parse_str(multi_lcp_xml).expect("parse multi-variant LCP");
        let nikon_exif = ExifMetadata {
            camera_make: Some("NIKON CORPORATION".into()),
            camera_model: Some("NIKON Z 8".into()),
            lens_model: Some("NIKKOR Z 35mm f/1.8 S".into()),
            focal_length_mm: Some(35.0),
            ..ExifMetadata::default()
        };
        let matched = multi_doc
            .interpolate_profile_for_exif(
                &LcpTarget {
                    width: 100.0,
                    height: 100.0,
                    sensor_factor: Some(1.0),
                    focal_mm: Some(35.0),
                    focus_distance_m: None,
                    aperture_f: None,
                },
                false,
                Some(&nikon_exif),
                None,
            )
            .expect("match second variant");
        assert!(
            matched.hide_zoom(100.0, 100.0, 1.0, 0.0) > 1.01,
            "must select Nikon Z 8 raster variant (pincushion k1 = +0.16), not first Canon variant!"
        );

        // 3. `GamutProof::proof_canvas` round-trip (`Display P3 -> Adobe RGB (1998) -> Display P3` & `sRGB`)
        let p3_test_px = vec![
            [0.5f32, 0.5, 0.5, 1.0], // neutral mid-grey: MUST NOT suffer gamma 2.199 shift!
            [1.0f32, 0.0, 0.0, 1.0], // pure Display P3 red: out of sRGB gamut!
            [0.2f32, 0.7, 0.3, 1.0],
            [0.3f32, 0.4, 0.8, 1.0],
        ];
        let p3_handle = upload_f32_rgba(&gpu, 2, 2, &p3_test_px, "gp-rt-src");
        for proof_space in [ColorSpaceTarget::AdobeRgb1998, ColorSpaceTarget::SRgb] {
            let proofed = svc
                .proof_canvas(&gpu, &p3_handle, Some(proof_space))
                .expect("proof_canvas roundtrip");
            let px = readback_f32_rgba(&gpu, &proofed);
            // Neutral 0.5 in Display P3 must come back ~0.5 in Display P3 (previously AdobeRGB 2.199 shifted 0.5 -> ~0.486!)
            for ch in 0..3 {
                assert!(
                    (px[0][ch] - 0.5).abs() < 0.004,
                    "GamutProof({proof_space:?}) shifted Display P3 mid-grey 0.5 to {} (missing return to Display P3!)",
                    px[0][ch]
                );
            }
            if proof_space == ColorSpaceTarget::SRgb {
                // Pure Display P3 red `[1, 0, 0]` compressed to sRGB and mapped back to Display P3 has `G > 0.02`!
                assert!(
                    px[1][1] > 0.015 && px[1][0] < 0.96,
                    "sRGB soft-proof on Display P3 red must show gamut compression in Display P3: {:?}",
                    px[1]
                );
            }
        }

        // Prepare source JPEG with camera EXIF tags to verify TIFF 16-bit EXIF Sub-IFD embedding
        let src_jpg = tmp.path().join("IMG_9001.jpg");
        {
            let mut jb = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jb, 90)
                .write_image(&[128u8; 8 * 8 * 3], 8, 8, image::ExtendedColorType::Rgb8)
                .unwrap();
            let exif_b = build_sanitized_exif_tiff_bytes(
                &ExifMetadata {
                    iso: Some(800),
                    shutter_seconds: Some(1.0 / 125.0),
                    aperture_f: Some(2.0),
                    focal_length_mm: Some(35.0),
                    camera_make: Some("Leica".into()),
                    camera_model: Some("M11".into()),
                    lens_model: Some("APO-Summicron-M 35 f/2 ASPH.".into()),
                    capture_date: Some("2026:10:12 17:45:00".into()),
                    ..ExifMetadata::default()
                },
                Some(300),
            );
            let mut j = Jpeg::from_bytes(ImgBytes::from(jb)).unwrap();
            j.set_exif(Some(ImgBytes::from(exif_b)));
            let mut out = Vec::new();
            j.encoder().write_to(&mut out).unwrap();
            std::fs::write(&src_jpg, out).unwrap();
        }

        // 4. Export `.cube` 3D LUT ONLY (all Layer 2 sliders at 0!) loaded from `.spklut` disk store + `MaskStage::Finished` local masks!
        let lut_swapped = {
            // 2^3 LUT that swaps Red <-> Blue channels (`r' = b, g' = g, b' = r`) in sRGB
            let mut vals = Vec::with_capacity(8 * 3);
            for b in 0..2 {
                for g in 0..2 {
                    for r in 0..2 {
                        vals.push(b as f32);
                        vals.push(g as f32);
                        vals.push(r as f32);
                    }
                }
            }
            CubeLutData::new(2, [0.0; 3], [1.0; 3], LutEncoding::SRgb, vals).unwrap()
        };
        std::fs::write(
            luts_dir.join(format!("{}.spklut", lut_swapped.id)),
            lut_swapped.to_spklut_bytes(),
        )
        .unwrap();
        std::fs::write(
            luts_dir.join("index.json"),
            serde_json::to_vec(&serde_json::json!({
                "version": 1,
                "luts": [{
                    "id": lut_swapped.id,
                    "name": "SwapRB",
                    "size": 2,
                    "encoding": "srgb"
                }]
            }))
            .unwrap(),
        )
        .unwrap();

        let ew = 64u32;
        let eh = 48u32;
        // Left half: warm reddish `[0.65, 0.30, 0.15]`, Right half: neutral `[0.35, 0.35, 0.35]`
        let mut romm_px = Vec::with_capacity((ew * eh) as usize);
        for _y in 0..eh {
            for x in 0..ew {
                if x < ew / 2 {
                    romm_px.push([0.65f32, 0.30, 0.15, 1.0]);
                } else {
                    romm_px.push([0.35f32, 0.35, 0.35, 1.0]);
                }
            }
        }
        let romm_gpu = upload_f32_rgba(&gpu, ew, eh, &romm_px, "romm-lut-mask");

        let mut edit_lut_mask = FrameEdit::default();
        edit_lut_mask.film_simulation_enabled = false;
        edit_lut_mask.adjustments.lut = Some(Lut3dRef {
            id: lut_swapped.id.clone(),
            name: "SwapRB".into(),
            enabled: true,
            intensity: 100.0,
        });
        assert!(!is_layer2_neutral(&edit_lut_mask.adjustments), "LUT-only Layer2Params must NOT be treated as neutral!");

        // Add a `MaskStage::Finished` linear gradient boosting exposure `+1.5 EV` on the right half (`x > 0.65`, `start=[1.0, 0.5] -> end=[0.5, 0.5]`)
        edit_lut_mask.masks.push(MaskLayer {
            id: Uuid::new_v4(),
            name: "Right Boost".into(),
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
                    enabled: true,
                    geometry: MaskGeometry::Linear(LinearGradientMask {
                        start: [0.95, 0.5],
                        end: [0.50, 0.5],
                    }),
                },
                MaskPart {
                    id: Uuid::new_v4(),
                    op: MaskCombineOp::Add,
                    inverted: false,
                    enabled: true,
                    geometry: MaskGeometry::Radial(RadialGradientMask {
                        center: [0.85, 0.5],
                        radius_x: 0.12,
                        radius_y: 0.12,
                        angle_deg: 0.0,
                        feather: 0.2,
                        invert: false,
                    }),
                },
            ],
            scene_exposure_ev: 0.0,
            scene_temperature: 0.0,
            scene_tint: 0.0,
            finished_adjustments: spk_contracts::model::Layer2Params {
                exposure: 1.5,
                ..Default::default()
            },
        });

        let mut tiff_p3_recipe = ExportRecipe::built_in()[3].clone();
        tiff_p3_recipe.colour = ExportColour::DisplayP3;
        let out_dir = tmp.path().join("out");
        let lut_mask_out = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    source_path: src_jpg.clone(),
                    developed_working: romm_gpu.clone(),
                    edit: edit_lut_mask,
                    recipe: tiff_p3_recipe.clone(),
                    print_layout: None,
                    destination_folder: out_dir.clone(),
                    hdr_curve: None,
                },
            )
            .expect("export 16-bit TIFF with 3D LUT + Finished local mask");

        let decoded_tiff = image::open(&lut_mask_out.written_path).unwrap().to_rgb16();
        // Left pixel `(8, 24)` had `R > B` before `SwapRB` 3D LUT -> AFTER `SwapRB` LUT, `B > R`!
        let left_px = decoded_tiff.get_pixel(8, 24).0;
        assert!(
            left_px[2] > left_px[0] + 8000,
            "3D .cube LUT (SwapRB) was NOT applied in export! left_px={left_px:?}"
        );
        // Right-edge pixel `(60, 24)` is inside the `+1.5 EV` `Finished` local mask -> much brighter than center-right `(33, 24)`!
        let mid_right = decoded_tiff.get_pixel(33, 24).0;
        let boosted_right = decoded_tiff.get_pixel(60, 24).0;
        assert!(
            boosted_right[1] > mid_right[1] + 12000,
            "MaskStage::Finished local mask was NOT applied in export! mid_right={mid_right:?} boosted={boosted_right:?}"
        );

        // Verify 16-bit TIFF also embedded sanitized camera EXIF (`Make`, `Model`, `ISO`, `LensModel`)!
        let tiff_exif = svc.read_exif(&lut_mask_out.written_path);
        assert_eq!(tiff_exif.camera_make.as_deref(), Some("Leica"));
        assert_eq!(tiff_exif.camera_model.as_deref(), Some("M11"));
        assert_eq!(tiff_exif.iso, Some(800));
        assert_eq!(tiff_exif.lens_model.as_deref(), Some("APO-Summicron-M 35 f/2 ASPH."));

        // 5. `WatermarkStage::Full` Picture + Text pixel compositing AND UltraHDR `(1 - alpha)` Gain-Map Hold!
        let wm_id = Uuid::new_v4().to_string();
        // Opaque pure-white `16x16` picture watermark placed at `Center` (`scale = 0.25` -> `16x16` on `64x48`!)
        let white_wm_rgba = vec![255u8; 16 * 16 * 4];
        svc.register_watermark_rgba8(&wm_id, 16, 16, white_wm_rgba)
            .expect("register white picture watermark");

        // Dark scene `[0.15, 0.15, 0.15]` so opaque white watermark at Center `(32, 24)` jumps to `~255`!
        let dark_gpu = upload_f32_rgba(&gpu, ew, eh, &vec![[0.15f32, 0.15, 0.15, 1.0]; (ew * eh) as usize], "wm-dark");
        let mut edit_wm = FrameEdit::default();
        edit_wm.film_simulation_enabled = false;
        edit_wm.hdr.enable_hdr = true;
        edit_wm.hdr.peak_stops = 2.0;
        edit_wm.watermarks = vec![
            WatermarkPlacement {
                id: Uuid::new_v4(),
                enabled: true,
                stage: WatermarkStage::Full,
                anchor: WatermarkAnchor::Center,
                offset_x: 0.0,
                offset_y: 0.0,
                scale: 0.25,
                opacity: 1.0,
                fill: WatermarkFill::Picture { asset_id: wm_id },
            },
            WatermarkPlacement {
                id: Uuid::new_v4(),
                enabled: true,
                stage: WatermarkStage::Full,
                anchor: WatermarkAnchor::BottomRight,
                offset_x: 0.0,
                offset_y: 0.0,
                scale: 0.22,
                opacity: 1.0,
                fill: WatermarkFill::Text {
                    content: "© SpektraLab-WinRust".into(),
                    font_family: "Segoe UI".into(),
                    bold: true,
                    colour_rgba: [255, 255, 255, 255],
                },
            },
        ];
        let hdr_curve = HdrSessionCurve {
            lo_log2: -4.0,
            hi_log2: 1.0,
            top_log2: 2.0,
            kappa: 1.0,
            rho_max: 2.0,
            tau: 0.1,
            grain_sigma_px: 0.5,
            ks_256: vec![1.8; 256], // Boost everything NOT held under watermark!
            slope_256: vec![0.0; 256],
        };
        let mut uhdr_recipe = ExportRecipe::built_in()[0].clone();
        uhdr_recipe.colour = ExportColour::DisplayP3;
        uhdr_recipe.quality = 98;
        let wm_uhdr_out = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    source_path: src_jpg.clone(),
                    developed_working: dark_gpu,
                    edit: edit_wm,
                    recipe: uhdr_recipe,
                    print_layout: None,
                    destination_folder: out_dir.clone(),
                    hdr_curve: Some(hdr_curve),
                },
            )
            .expect("export UltraHDR JPEG with Full picture + text watermarks");

        let wm_jpg_img = image::open(&wm_uhdr_out.written_path).unwrap().to_rgb8();
        let center_wm_px = wm_jpg_img.get_pixel(32, 24).0;
        let corner_bg_px = wm_jpg_img.get_pixel(2, 2).0;
        assert!(
            center_wm_px[0] > 240 && corner_bg_px[0] < 80,
            "Full watermark must be composited onto exported JPEG pixels! center={center_wm_px:?}, bg={corner_bg_px:?}"
        );
        // Extract secondary GainMap JPEG from MPF offset and verify center pixel is held near 0 while corner boosts!
        let raw_uhdr = std::fs::read(&wm_uhdr_out.written_path).unwrap();
        let uhdr_meta = read_ultrahdr_jpeg(&raw_uhdr).unwrap();
        let gain_jpeg_slice = &raw_uhdr[uhdr_meta.mpf_map_start..uhdr_meta.mpf_map_start + uhdr_meta.mpf_map_size];
        let gain_img = image::load_from_memory(gain_jpeg_slice).unwrap().to_luma8();
        let center_gain = gain_img.get_pixel(32, 24).0[0];
        let uncovered_gain = gain_img.get_pixel(4, 4).0[0];
        assert!(
            center_gain < 15 && uncovered_gain > 180,
            "UltraHDR gain map must suppress HDR boost under Full watermark (`1 - alpha` hold)! center_gain={center_gain}, uncovered_gain={uncovered_gain}"
        );

        // 6. `Digital Intermediate` export MUST apply `CineonView` (`65^3` `DIView-Cineon-to-ProPhoto.cube.zst`)!
        let cineon_code = 300.0f32 / 1023.0; // Cineon dark-mid log density (`~0.293`, which `CineonView` maps much darker than raw `0.293` ROMM!)
        let di_raw_gpu = upload_f32_rgba(&gpu, 16, 16, &vec![[cineon_code, cineon_code, cineon_code, 1.0]; 256], "di-raw-log");
        let mut edit_di_on = FrameEdit::default();
        edit_di_on.film_simulation_enabled = true;
        edit_di_on.digital_intermediate = true;
        let mut edit_di_off = FrameEdit::default();
        edit_di_off.film_simulation_enabled = false;

        let di_on_out = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    source_path: src_jpg.clone(),
                    developed_working: di_raw_gpu.clone(),
                    edit: edit_di_on,
                    recipe: tiff_p3_recipe.clone(),
                    print_layout: None,
                    destination_folder: out_dir.clone(),
                    hdr_curve: None,
                },
            )
            .expect("DI CineonView export");
        let di_off_out = svc
            .export_frame(
                &gpu,
                &ExportJob {
                    source_path: src_jpg,
                    developed_working: di_raw_gpu,
                    edit: edit_di_off,
                    recipe: tiff_p3_recipe,
                    print_layout: None,
                    destination_folder: out_dir,
                    hdr_curve: None,
                },
            )
            .expect("non-DI export");
        let di_on_px = image::open(&di_on_out.written_path).unwrap().to_rgb16().get_pixel(8, 8).0;
        let di_off_px = image::open(&di_off_out.written_path).unwrap().to_rgb16().get_pixel(8, 8).0;
        assert!(
            di_on_px[1].abs_diff(di_off_px[1]) > 5000,
            "DI export must apply CineonView 65^3 LUT (`di_on`={di_on_px:?} vs raw `di_off`={di_off_px:?})"
        );
    }
}
