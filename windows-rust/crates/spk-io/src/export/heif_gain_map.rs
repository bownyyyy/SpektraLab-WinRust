//! Optional native ISO 21496-1 HEIF export. This is not Apple's dual-declaration
//! Camera layout. Never substitute it for the existing Apple-layout request.
use super::{
    build_iso_21496_app2_payload, encode_heif_wic_frame, path_to_wide_nul, verify_heif_partial,
    WicExportApartment, ISO_21496_APP2_PREFIX,
};
use spk_contracts::SpkError;
use std::{ffi::c_void, path::Path, ptr};
use windows::core::{w, IUnknown, IUnknown_Vtbl, Interface, GUID, HRESULT, PCWSTR};
use windows::Win32::Foundation::GENERIC_READ;
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_ContainerFormatHeif, GUID_WICPixelFormat32bppBGR,
    IWICBitmapFrameDecode, IWICBitmapFrameEncode, IWICImagingFactory, WICConvertBitmapSource,
    WICDecodeMetadataCacheOnDemand, WICMapShortNameToGuid, WICRect,
};
use windows::Win32::System::Com::StructuredStorage::{
    InitPropVariantFromBuffer, PropVariantGetElementCount, PropVariantToBuffer, PROPVARIANT,
};
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};

/// Full range monochrome codes, row-major, zero=no extra gain. Relative SDR
/// headroom is 1; alternate rendition headroom is `headroom` (linear ratio).
/// log2(gain) = log2(headroom) * (code / 255)^(1/gamma), in the base color space.
pub struct IsoHeifGainMap<'a> {
    pub width: u32,
    pub height: u32,
    pub codes: &'a [u8],
    pub headroom: f64,
    pub gamma: f64,
}

impl IsoHeifGainMap<'_> {
    fn valid(&self) -> bool {
        self.width > 0
            && self.height > 0
            && self.height <= i32::MAX as u32
            && self.width.checked_mul(4).is_some()
            && (self.width as usize).checked_mul(self.height as usize) == Some(self.codes.len())
            && self.headroom.is_finite()
            && self.headroom.log2() >= 0.000001
            && self.headroom.log2() <= 32.0
            && self.gamma.is_finite()
            && (0.000001..=32.0).contains(&self.gamma)
    }

    fn iso_bytes(&self) -> Vec<u8> {
        // Same rational encoding as the existing JPEG path, without JPEG APP2's namespace.
        build_iso_21496_app2_payload(self.headroom, self.gamma)[ISO_21496_APP2_PREFIX.len()..]
            .to_vec()
    }
}

fn error(op: &str, e: windows::core::Error) -> SpkError {
    SpkError::Io(format!("ISO HDR HEIF: {op}: {e}"))
}

// windows 0.61 predates these two interfaces. SDK 10.0.26100.4654 wincodec.h:
// IUnknown followed by AppendFrameToChain / DoesSupportChainType, or
// GetChainedFrameCount / GetChainedFrame. Only QI the interface from a live frame;
// older Windows/codec versions return E_NOINTERFACE instead of an SDR fallback.
const GAIN_MAP: i32 = 7;
#[repr(transparent)]
#[derive(Clone)]
struct ChainWriter(IUnknown);
#[repr(C)]
struct ChainWriterVtbl {
    parent: IUnknown_Vtbl,
    append:
        unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void, *mut *mut c_void) -> HRESULT,
    supports: unsafe extern "system" fn(*mut c_void, i32, *mut i32) -> HRESULT,
}
unsafe impl Interface for ChainWriter {
    type Vtable = ChainWriterVtbl;
    const IID: GUID = GUID::from_u128(0x40d9ea28_4768_47b3_8c12_558a48e98e38);
}
#[repr(transparent)]
#[derive(Clone)]
struct ChainReader(IUnknown);
#[repr(C)]
struct ChainReaderVtbl {
    parent: IUnknown_Vtbl,
    count: unsafe extern "system" fn(*mut c_void, i32, *mut u32) -> HRESULT,
    get: unsafe extern "system" fn(*mut c_void, i32, u32, *mut *mut c_void) -> HRESULT,
}
unsafe impl Interface for ChainReader {
    type Vtable = ChainReaderVtbl;
    const IID: GUID = GUID::from_u128(0x0c599495_a120_4222_9130_a8c29410bd0b);
}

/// Query the installed HEIF encoder, frame-chain API and ISO metadata handler
/// using a memory stream. Success indicates offered encoder capabilities only:
/// each actual export must still pass independent decode/metadata/pixel read-back.
pub fn probe_iso_heif_gain_map_encoder() -> Result<(), SpkError> {
    use windows::Win32::Foundation::HGLOBAL;
    use windows::Win32::Graphics::Imaging::WICBitmapEncoderNoCache;
    use windows::Win32::System::Com::StructuredStorage::CreateStreamOnHGlobal;
    let _com = WicExportApartment::enter()?;
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| error("open WIC factory", e))?;
        let stream = CreateStreamOnHGlobal(HGLOBAL::default(), true)
            .map_err(|e| error("open in-memory stream", e))?;
        let encoder = factory
            .CreateEncoder(&GUID_ContainerFormatHeif, ptr::null())
            .map_err(|e| error("HEIF encoder unavailable", e))?;
        encoder
            .Initialize(&stream, WICBitmapEncoderNoCache)
            .map_err(|e| error("initialize HEIF encoder", e))?;
        let mut base = None;
        encoder
            .CreateNewFrame(&mut base, ptr::null_mut())
            .map_err(|e| error("create HEIF frame", e))?;
        let base =
            base.ok_or_else(|| SpkError::Io("HEIF encoder did not return a frame".into()))?;
        base.Initialize(None)
            .map_err(|e| error("initialize primary frame", e))?;
        checked_writer(&base)?;
        let fmt = WICMapShortNameToGuid(w!("gainmap"))
            .map_err(|e| error("gain-map metadata unavailable", e))?;
        factory
            .CreateQueryWriter(&fmt, ptr::null())
            .map_err(|e| error("gain-map metadata writer unavailable", e))?;
    }
    Ok(())
}

fn checked_writer(base: &IWICBitmapFrameEncode) -> Result<ChainWriter, SpkError> {
    let writer: ChainWriter = base
        .cast()
        .map_err(|e| error("frame-chain writer not supported by this codec", e))?;
    unsafe {
        let mut capable = 0;
        (writer.vtable().supports)(writer.as_raw(), GAIN_MAP, &mut capable)
            .ok()
            .map_err(|e| error("query gain-map support", e))?;
        if capable == 0 {
            return Err(SpkError::Io(
                "This HEIF encoder does not support a gain-map chain".into(),
            ));
        }
    }
    Ok(writer)
}

pub(super) fn attach(
    factory: &IWICImagingFactory,
    base: &IWICBitmapFrameEncode,
    map: &IsoHeifGainMap<'_>,
) -> Result<(), SpkError> {
    let writer = checked_writer(base)?;
    unsafe {
        let mut raw = ptr::null_mut();
        (writer.vtable().append)(writer.as_raw(), GAIN_MAP, &mut raw, ptr::null_mut())
            .ok()
            .map_err(|e| error("append gain-map frame", e))?;
        if raw.is_null() {
            return Err(SpkError::Io("WIC returned no gain-map frame".into()));
        }
        let aux = IWICBitmapFrameEncode::from_raw(raw);
        aux.Initialize(None)
            .map_err(|e| error("initialize gain-map frame", e))?;
        aux.SetSize(map.width, map.height)
            .map_err(|e| error("set gain-map size", e))?;
        let mut fmt = GUID_WICPixelFormat32bppBGR;
        aux.SetPixelFormat(&mut fmt)
            .map_err(|e| error("set gain-map pixel format", e))?;
        if fmt != GUID_WICPixelFormat32bppBGR {
            return Err(SpkError::Io(
                "HEIF gain-map encoder did not accept BGR32".into(),
            ));
        }
        // The OS codec negotiates BGR32 even for a mono plane. Explicitly
        // replicate codes; don't pass a gray buffer using the negotiated RGB stride.
        let rows = (1_048_576 / (map.width * 4)).clamp(1, map.height);
        let mut bgr = Vec::with_capacity(rows as usize * map.width as usize * 4);
        for chunk in map.codes.chunks(map.width as usize * rows as usize) {
            bgr.clear();
            for &v in chunk {
                bgr.extend_from_slice(&[v, v, v, 255]);
            }
            aux.WritePixels(
                (chunk.len() / map.width as usize) as u32,
                map.width * 4,
                &bgr,
            )
            .map_err(|e| error("write gain-map pixels", e))?;
        }

        let fmt = WICMapShortNameToGuid(w!("gainmap"))
            .map_err(|e| error("gain-map metadata handler unavailable", e))?;
        let block = factory
            .CreateQueryWriter(&fmt, ptr::null())
            .map_err(|e| error("create ISO metadata handler", e))?;
        let bytes = map.iso_bytes();
        let value = InitPropVariantFromBuffer(bytes.as_ptr().cast(), bytes.len() as u32)
            .map_err(|e| error("build ISO metadata vector", e))?;
        block
            .SetMetadataByName(w!("/GainMapMetadata"), &value)
            .map_err(|e| error("set ISO metadata bytes", e))?;
        let block_ref = PROPVARIANT::from(
            block
                .cast::<IUnknown>()
                .map_err(|e| error("metadata block reference", e))?,
        );
        base.GetMetadataQueryWriter()
            .and_then(|q| q.SetMetadataByName(w!("/gainMap"), &block_ref))
            .map_err(|e| error("associate ISO metadata with primary image", e))?;
        aux.Commit().map_err(|e| error("commit gain-map image", e))
    }
}

pub(super) fn verify_map(path: &Path, map: &IsoHeifGainMap<'_>) -> Result<(), SpkError> {
    let _com = WicExportApartment::enter()?;
    let wide = path_to_wide_nul(path);
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| error("open read-back factory", e))?;
        let decoder = factory
            .CreateDecoderFromFilename(
                PCWSTR(wide.as_ptr()),
                None,
                GENERIC_READ,
                WICDecodeMetadataCacheOnDemand,
            )
            .map_err(|e| error("open encoded HEIF", e))?;
        if decoder
            .GetContainerFormat()
            .map_err(|e| error("container format", e))?
            != GUID_ContainerFormatHeif
        {
            return Err(SpkError::Io(
                "ISO HDR read-back did not find a HEIF container".into(),
            ));
        }
        let base = decoder
            .GetFrame(0)
            .map_err(|e| error("open primary image", e))?;
        let reader: ChainReader = base
            .cast()
            .map_err(|e| error("this codec cannot verify its gain-map chain", e))?;
        let mut count = 0;
        (reader.vtable().count)(reader.as_raw(), GAIN_MAP, &mut count)
            .ok()
            .map_err(|e| error("count gain maps", e))?;
        if count != 1 {
            return Err(SpkError::Io(format!(
                "Expected one ISO gain map; decoder found {count}"
            )));
        }
        let metadata = base
            .GetMetadataQueryReader()
            .map_err(|e| error("open primary metadata", e))?;
        let mut value = PROPVARIANT::default();
        metadata
            .GetMetadataByName(w!("/gainMap/GainMapMetadata"), &mut value)
            .map_err(|e| error("read ISO gain-map declaration", e))?;
        let expected = map.iso_bytes();
        if PropVariantGetElementCount(&value) as usize != expected.len() {
            return Err(SpkError::Io(
                "Unexpected ISO gain-map declaration length".into(),
            ));
        }
        let mut actual = vec![0u8; expected.len()];
        PropVariantToBuffer(&value, actual.as_mut_ptr().cast(), actual.len() as u32)
            .map_err(|e| error("read ISO binary parameters", e))?;
        if actual != expected {
            return Err(SpkError::Io(
                "Read-back ISO gain-map parameters differ".into(),
            ));
        }
        let mut raw = ptr::null_mut();
        (reader.vtable().get)(reader.as_raw(), GAIN_MAP, 0, &mut raw)
            .ok()
            .map_err(|e| error("open associated gain image", e))?;
        if raw.is_null() {
            return Err(SpkError::Io("Missing gain-map image".into()));
        }
        let aux = IWICBitmapFrameDecode::from_raw(raw);
        let (mut w, mut h) = (0, 0);
        aux.GetSize(&mut w, &mut h)
            .map_err(|e| error("gain-map dimensions", e))?;
        if (w, h) != (map.width, map.height) {
            return Err(SpkError::Io(format!(
                "Unexpected gain-map dimensions {w}x{h}"
            )));
        }
        let view = WICConvertBitmapSource(&GUID_WICPixelFormat32bppBGR, &aux)
            .map_err(|e| error("gain-map colorspace", e))?;
        let stride = 4 * w;
        let rows = (1_048_576 / stride).clamp(1, h);
        let mut buf = vec![0u8; stride as usize * rows as usize];
        let mut sse = 0.0;
        let mut worst = 0u8;
        for y in (0..h).step_by(rows as usize) {
            let lines = (h - y).min(rows);
            let strip = &mut buf[..lines as usize * stride as usize];
            let rect = WICRect {
                X: 0,
                Y: y as i32,
                Width: w as i32,
                Height: lines as i32,
            };
            view.CopyPixels(&rect, stride, strip)
                .map_err(|e| error("read gain-map pixels", e))?;
            for (pixel, code) in strip
                .chunks_exact(4)
                .zip(&map.codes[y as usize * w as usize..])
            {
                for &channel in &pixel[..3] {
                    let delta = channel.abs_diff(*code);
                    worst = worst.max(delta);
                    sse += f64::from(delta).powi(2);
                }
            }
        }
        // HEVC is lossy. Reject, rather than publish, a flat, shifted or otherwise
        // materially different plane; these are an application fidelity policy, not ISO limits.
        let rmse = (sse / (3.0 * map.codes.len() as f64)).sqrt();
        if worst > 24 || rmse > 4.0 {
            return Err(SpkError::Io(format!(
                "ISO gain-map pixels failed fidelity check (RMSE {rmse:.2}, peak {worst})"
            )));
        }
    }
    Ok(())
}

// Some installed HEVC encoders are nondeterministic even for two SDR-only
// encodes. Do not accept a tolerance or silently publish a changed base: compare
// against a control encoded with exactly the same source, options and color profile.
pub(super) fn verify_sdr_control(
    output: &Path,
    rgba: &[u8],
    w: u32,
    h: u32,
    quality: u8,
    icc: &[u8],
    ppi: Option<u32>,
) -> Result<(), SpkError> {
    let control = output.with_file_name(format!(".sdr-control-{}", uuid::Uuid::new_v4()));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&control)?;
    let _cleanup = Cleanup(&control);
    encode_heif_wic_frame(&control, rgba, w, h, quality, icc, ppi, None)?;
    equal_decoded_sdr(output, &control, w, h)
}

struct Cleanup<'a>(&'a Path);
impl Drop for Cleanup<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

fn equal_decoded_sdr(a: &Path, b: &Path, w: u32, h: u32) -> Result<(), SpkError> {
    use windows::Win32::Graphics::Imaging::GUID_WICPixelFormat32bppRGBA;
    let _com = WicExportApartment::enter()?;
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| error("open SDR reference decoder", e))?;
        let open = |path: &Path| -> Result<_, SpkError> {
            let wide = path_to_wide_nul(path);
            let decoder = factory
                .CreateDecoderFromFilename(
                    PCWSTR(wide.as_ptr()),
                    None,
                    GENERIC_READ,
                    WICDecodeMetadataCacheOnDemand,
                )
                .map_err(|e| error("open SDR reference file", e))?;
            let frame = decoder
                .GetFrame(0)
                .map_err(|e| error("open SDR frame", e))?;
            let (mut dw, mut dh) = (0, 0);
            frame
                .GetSize(&mut dw, &mut dh)
                .map_err(|e| error("read SDR size", e))?;
            if (dw, dh) != (w, h) {
                return Err(SpkError::Io("ISO HEIF SDR base size differs".into()));
            }
            WICConvertBitmapSource(&GUID_WICPixelFormat32bppRGBA, &frame)
                .map_err(|e| error("decode 8-bit SDR primary", e))
        };
        let (first, second) = (open(a)?, open(b)?);
        let stride = w * 4;
        let rows = (1_048_576 / stride).clamp(1, h);
        let mut first_buf = vec![0u8; stride as usize * rows as usize];
        let mut second_buf = vec![0u8; first_buf.len()];
        for y in (0..h).step_by(rows as usize) {
            let n = rows.min(h - y);
            let rect = WICRect {
                X: 0,
                Y: y as i32,
                Width: w as i32,
                Height: n as i32,
            };
            let count = stride as usize * n as usize;
            first
                .CopyPixels(&rect, stride, &mut first_buf[..count])
                .map_err(|e| error("decode ISO SDR reference strip", e))?;
            second
                .CopyPixels(&rect, stride, &mut second_buf[..count])
                .map_err(|e| error("decode plain SDR reference strip", e))?;
            if first_buf[..count] != second_buf[..count] {
                return Err(SpkError::Io("ISO HDR HEIF was not published: Windows HEVC did not reproduce the SDR control exactly. Select SDR HEIF or another HDR format.".into()));
            }
        }
    }
    Ok(())
}
/// Encode an explicitly requested ISO-only HEIF, read its primary image, all map
/// pixels and ISO parameters back, then publish without replacing an existing file.
/// No Apple proprietary declaration is written. No SDR fallback is attempted.
pub fn export_verified_iso_gain_map_heif(
    path: &Path,
    rgba: &[u8],
    w: u32,
    h: u32,
    quality: u8,
    icc: &[u8],
    ppi: Option<u32>,
    map: &IsoHeifGainMap<'_>,
) -> Result<u64, SpkError> {
    if !map.valid()
        || w == 0
        || h == 0
        || h > i32::MAX as u32
        || w.checked_mul(4).is_none()
        || (w as usize)
            .checked_mul(h as usize)
            .and_then(|n| n.checked_mul(4))
            != Some(rgba.len())
    {
        return Err(SpkError::InvalidParam(
            "Invalid ISO HEIF input plane, headroom or gamma".into(),
        ));
    }
    use windows::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};
    let partial = path.with_file_name(format!(".partial-{}", uuid::Uuid::new_v4()));
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)?;
    let _cleanup = Cleanup(&partial);
    encode_heif_wic_frame(&partial, rgba, w, h, quality, icc, ppi, Some(map))?;
    verify_heif_partial(&partial, w, h, ppi)?;
    verify_map(&partial, map)?;
    verify_sdr_control(&partial, rgba, w, h, quality, icc, ppi)?;
    let bytes = std::fs::metadata(&partial)?.len();
    let src = path_to_wide_nul(&partial);
    let dst = path_to_wide_nul(path);
    unsafe {
        MoveFileExW(
            PCWSTR(src.as_ptr()),
            PCWSTR(dst.as_ptr()),
            MOVEFILE_WRITE_THROUGH,
        )
    }
    .map_err(|e| error("publish without replacing existing output", e))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::{encode_heif_via_wic_to_file, load_export_icc_profile};
    use spk_contracts::model::ExportColour;

    #[test]
    fn iso_parameters_are_exact_and_invalid_planes_never_create_outputs() {
        let dir = tempfile::tempdir().unwrap();
        let dst = dir.path().join("not-written.heic");
        let map = IsoHeifGainMap {
            width: 1,
            height: 1,
            codes: &[81],
            headroom: 4.0,
            gamma: 1.0,
        };
        let d = map.iso_bytes();
        assert_eq!(&d[..5], &[0, 0, 0, 0, 0x40]); // v0; one channel; base color space
        let fractions: Vec<_> = d[5..]
            .chunks_exact(8)
            .map(|c| {
                let num = i32::from_be_bytes(c[..4].try_into().unwrap());
                let den = u32::from_be_bytes(c[4..].try_into().unwrap());
                f64::from(num) / f64::from(den)
            })
            .collect();
        // base/alternate headroom (stops), min/max gain, gamma, base/alternate offsets.
        assert_eq!(fractions, [0., 2., 0., 2., 1., 0., 0.]);
        let bad = IsoHeifGainMap {
            gamma: f64::NAN,
            ..map
        };
        assert!(
            export_verified_iso_gain_map_heif(&dst, &[0; 4], 1, 1, 90, &[], None, &bad).is_err()
        );
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    #[ignore = "requires a native WIC HEIF frame-chain codec and HEVC encoder"]
    fn installed_iso_heif_map_roundtrips_and_sdr_base_is_unchanged() {
        probe_iso_heif_gain_map_encoder().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let icc = load_export_icc_profile(ExportColour::SRgb).unwrap();
        let (w, h) = (128u32, 64u32);
        let rgba: Vec<_> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| [(40 + x) as u8, (70 + y) as u8, (128 + x / 2) as u8, 255])
            })
            .collect();
        // Multiple known levels are deliberately placed asymmetrically, at a different
        // size from the primary. Swapping the two planes must not pass verification.
        let (mw, mh) = (64u32, 32u32);
        let codes: Vec<_> = (0..mh)
            .flat_map(|y| {
                (0..mw).map(move |x| {
                    if x < 16 {
                        12
                    } else if y < 16 {
                        200
                    } else {
                        92
                    }
                })
            })
            .collect();
        let map = IsoHeifGainMap {
            width: mw,
            height: mh,
            codes: &codes,
            headroom: 4.,
            gamma: 0.87,
        };
        let sdr = dir.path().join("control.heic");
        encode_heif_via_wic_to_file(&sdr, &rgba, w, h, 92, &icc, None).unwrap();
        assert!(
            verify_map(&sdr, &map).is_err(),
            "SDR must not be mistaken for HDR"
        );
        let iso = dir.path().join("iso.heic");
        let bytes =
            export_verified_iso_gain_map_heif(&iso, &rgba, w, h, 92, &icc, None, &map).unwrap();
        assert_eq!(std::fs::metadata(&iso).unwrap().len(), bytes);
        let decode = |path: &Path| crate::raw_decode::decode_wic_rgba16_cpu(path).unwrap().0;
        assert_eq!(
            decode(&sdr),
            decode(&iso),
            "entire decoded SDR frame must equal standalone control"
        );

        let wrong_gamma = IsoHeifGainMap { gamma: 1.0, ..map };
        assert!(verify_map(&iso, &wrong_gamma)
            .unwrap_err()
            .to_string()
            .contains("parameters"));
        let inverted: Vec<_> = codes.iter().map(|v| 255 - v).collect();
        let wrong_plane = IsoHeifGainMap {
            codes: &inverted,
            ..map
        };
        assert!(verify_map(&iso, &wrong_plane)
            .unwrap_err()
            .to_string()
            .contains("pixels"));
        let original = std::fs::read(&iso).unwrap();
        assert!(
            export_verified_iso_gain_map_heif(&iso, &rgba, w, h, 92, &icc, None, &map).is_err()
        );
        assert_eq!(std::fs::read(iso).unwrap(), original);
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            2,
            "no leftover partial"
        );
        eprintln!("native ISO HEIF {bytes} bytes; {w}x{h} base equal; {mw}x{mh} gain pixels and metadata verified");
    }

    #[test]
    #[ignore = "requires DX12 plus a Windows HEIF/HEVC gain-map encoder"]
    fn explicit_iso_recipe_goes_through_common_export_path() {
        use spk_contracts::gpu_types::GpuContext;
        use spk_contracts::model::{ExportRecipe, FrameEdit};
        use spk_contracts::traits::{ExportJob, HdrSessionCurve, RawIoService};
        let dir = tempfile::tempdir().unwrap();
        let gpu = GpuContext::new_headless().unwrap();
        let io = crate::SpkRawIoService::new().unwrap();
        let (w, h) = (128u32, 128u32);
        let px: Vec<u16> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| {
                    let c = 0.03 + 0.93 * (x + y) as f32 / (w + h) as f32;
                    [c, c, c, 1.0].map(|v| half::f16::from_f32(v).to_bits())
                })
            })
            .collect();
        let working = crate::raw_decode::upload_rgba16f_bytes(
            &gpu,
            bytemuck::cast_slice(&px),
            w,
            h,
            "synthetic-iso",
        )
        .unwrap();
        let mut edit = FrameEdit::default();
        edit.set_applies_film(true);
        edit.hdr.enable_hdr = true;
        let mut recipe = ExportRecipe::built_in()[2].clone();
        recipe.iso_hdr_heif = true;
        recipe.tags_resolution = false;
        let src = dir.path().join("source.png");
        image::save_buffer_with_format(
            &src,
            &[128; 16],
            2,
            2,
            image::ColorType::Rgba8,
            image::ImageFormat::Png,
        )
        .unwrap();
        let curve = HdrSessionCurve {
            lo_log2: -5.0,
            hi_log2: 1.0,
            top_log2: 2.0,
            kappa: 0.0,
            rho_max: 1.0,
            tau: 0.2,
            grain_sigma_px: 0.0,
            ks_256: (0..256).map(|x| x as f32 / 255.0 * 2.0).collect(),
            slope_256: vec![1.0; 256],
        };
        let job = ExportJob {
            source_path: src,
            developed_working: working,
            edit,
            recipe,
            print_layout: None,
            destination_folder: dir.path().join("out"),
            hdr_curve: Some(curve),
        };
        let iso = io.export_frame(&gpu, &job).unwrap();
        let mut sdr = job.clone();
        sdr.recipe.iso_hdr_heif = false;
        sdr.hdr_curve = None;
        sdr.edit.hdr.enable_hdr = false;
        let control = io.export_frame(&gpu, &sdr).unwrap();
        let decode = |p: &Path| crate::raw_decode::decode_wic_rgba16_cpu(p).unwrap().0;
        let hdr_pixels = decode(&iso.written_path);
        let sdr_pixels = decode(&control.written_path);
        let mismatches = hdr_pixels
            .iter()
            .zip(&sdr_pixels)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            mismatches,
            0,
            "decoded base components differ; first differences {:?}",
            hdr_pixels
                .iter()
                .zip(&sdr_pixels)
                .filter(|(a, b)| a != b)
                .take(8)
                .collect::<Vec<_>>()
        );
        let mut empty = job.clone();
        empty.hdr_curve.as_mut().unwrap().ks_256.fill(0.);
        assert!(io
            .export_frame(&gpu, &empty)
            .unwrap_err()
            .to_string()
            .contains("no positive gain"));
        let mut missing = job.clone();
        missing.hdr_curve = None;
        assert!(io
            .export_frame(&gpu, &missing)
            .unwrap_err()
            .to_string()
            .contains("curve"));
        let mut off = job.clone();
        off.edit.hdr.enable_hdr = false;
        assert!(io.export_frame(&gpu, &off).is_err());
        let mut legacy = job.clone();
        legacy.recipe.iso_hdr_heif = false;
        assert!(io
            .export_frame(&gpu, &legacy)
            .unwrap_err()
            .to_string()
            .contains("HDR HEIF"));
        assert_eq!(
            std::fs::read_dir(job.destination_folder).unwrap().count(),
            2
        );
    }
}
