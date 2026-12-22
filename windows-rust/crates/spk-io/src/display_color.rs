//! Windows 11 Display Color Management (`WcsGetDefaultColorProfile` + `moxcms` monitor ICC)
//! and DXGI `scRGB` HDR headroom & OS SDR white-level query (`IDXGIOutput6::GetDesc1` +
//! `DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use spk_contracts::traits::ColorSpaceTarget;
use spk_contracts::SpkError;

/// Discovered Windows 11 display color & `scRGB` HDR capabilities for an active monitor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Win11DisplayColorInfo {
    pub monitor_name: String,
    pub hdr_enabled: bool,
    pub bits_per_color: u32,
    pub max_luminance_nits: f32,
    pub max_full_frame_luminance_nits: f32,
    pub min_luminance_nits: f32,
    /// OS-configured SDR content white level in nits (`80.0` at 100% slider, up to `480.0`).
    pub sdr_white_level_nits: f32,
    /// Available HDR headroom above SDR white in stops (`log2(max_luminance / sdr_white)`), `0.0` in SDR.
    pub headroom_stops: f32,
    /// Path to the active WCS monitor `.icm`/`.icc` profile in `%WINDIR%\System32\spool\drivers\color` if configured.
    pub wcs_icc_profile_path: Option<PathBuf>,
}

impl Default for Win11DisplayColorInfo {
    fn default() -> Self {
        Self {
            monitor_name: "Default Display".to_owned(),
            hdr_enabled: false,
            bits_per_color: 8,
            max_luminance_nits: 80.0,
            max_full_frame_luminance_nits: 80.0,
            min_luminance_nits: 0.05,
            sdr_white_level_nits: 80.0,
            headroom_stops: 0.0,
            wcs_icc_profile_path: None,
        }
    }
}

impl Win11DisplayColorInfo {
    /// Linear `scRGB` (`Rgba16Float` swapchain) multiplier corresponding to `1.0` SDR diffuse white (`sdr_white_nits / 80.0`).
    #[inline]
    pub fn scrgb_sdr_white_scale(&self) -> f32 {
        (self.sdr_white_level_nits / 80.0).clamp(0.5, 6.0)
    }

    /// ISO 21496-1 display share weight `w = clamp(headroom_stops / peak_stops, 0, 1)` (`HDRRendition.swift:21`).
    #[inline]
    pub fn hdr_display_weight(&self, peak_stops: f32) -> f32 {
        if !self.hdr_enabled || self.headroom_stops <= 0.0 || peak_stops <= 1e-4 {
            0.0
        } else {
            (self.headroom_stops / peak_stops).clamp(0.0, 1.0)
        }
    }
}

/// Queries the primary (or brightest HDR-capable) Windows 11 monitor via DXGI 1.6 (`IDXGIOutput6::GetDesc1`),
/// CCD (`DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`), and WCS (`WcsGetDefaultColorProfile`).
pub fn query_primary_display_color() -> Win11DisplayColorInfo {
    let all = enumerate_displays_color_info();
    all.into_iter()
        .max_by(|a, b| {
            a.hdr_enabled
                .cmp(&b.hdr_enabled)
                .then_with(|| a.headroom_stops.total_cmp(&b.headroom_stops))
        })
        .unwrap_or_default()
}

/// Enumerates all attached Windows 11 desktop outputs with DXGI HDR luminance, OS SDR white level, and WCS ICC paths.
///
/// Never passes `PCWSTR::null()` to WCS (`mscms.dll`), which would query the default printer via
/// `winspool.drv` and risk a 60-second RPC timeout on offline/network print spoolers.
pub fn enumerate_displays_color_info() -> Vec<Win11DisplayColorInfo> {
    let sdr_white_nits = query_os_sdr_white_level_nits().unwrap_or(80.0);
    let mut results = Vec::new();

    unsafe {
        use windows::core::Interface;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1, IDXGIOutput6};

        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory1>() else {
            return vec![Win11DisplayColorInfo {
                sdr_white_level_nits: sdr_white_nits,
                wcs_icc_profile_path: None,
                ..Win11DisplayColorInfo::default()
            }];
        };

        let mut adapter_idx = 0u32;
        while let Ok(adapter) = factory.EnumAdapters1(adapter_idx) {
            adapter_idx += 1;
            let mut out_idx = 0u32;
            while let Ok(output) = adapter.EnumOutputs(out_idx) {
                out_idx += 1;
                if let Ok(output6) = output.cast::<IDXGIOutput6>() {
                    if let Ok(desc) = output6.GetDesc1() {
                        if desc.AttachedToDesktop.as_bool() {
                            let nul = desc
                                .DeviceName
                                .iter()
                                .position(|&c| c == 0)
                                .unwrap_or(desc.DeviceName.len());
                            let dev_name = String::from_utf16_lossy(&desc.DeviceName[..nul]);
                            let hdr_enabled =
                                desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
                            let max_lum = desc.MaxLuminance.max(sdr_white_nits);
                            let headroom_stops = if hdr_enabled && max_lum > sdr_white_nits {
                                (max_lum / sdr_white_nits.max(1.0)).log2().max(0.0)
                            } else {
                                0.0
                            };
                            let dev_icc = query_wcs_default_icc_path(Some(&dev_name));

                            results.push(Win11DisplayColorInfo {
                                monitor_name: dev_name,
                                hdr_enabled,
                                bits_per_color: desc.BitsPerColor,
                                max_luminance_nits: max_lum,
                                max_full_frame_luminance_nits: desc
                                    .MaxFullFrameLuminance
                                    .max(sdr_white_nits),
                                min_luminance_nits: desc.MinLuminance,
                                sdr_white_level_nits: sdr_white_nits,
                                headroom_stops,
                                wcs_icc_profile_path: dev_icc,
                            });
                        }
                    }
                }
            }
        }
    }

    if results.is_empty() {
        results.push(Win11DisplayColorInfo {
            sdr_white_level_nits: sdr_white_nits,
            wcs_icc_profile_path: None,
            ..Win11DisplayColorInfo::default()
        });
    }
    results
}

/// Queries the active OS SDR content brightness slider (`DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL`) in nits.
pub fn query_os_sdr_white_level_nits() -> Option<f32> {
    unsafe {
        use windows::Win32::Devices::Display::{
            DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QueryDisplayConfig,
            DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, DISPLAYCONFIG_DEVICE_INFO_HEADER,
            DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SDR_WHITE_LEVEL,
            QDC_ONLY_ACTIVE_PATHS,
        };
        use windows::Win32::Foundation::ERROR_SUCCESS;

        let mut path_count = 0u32;
        let mut mode_count = 0u32;
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
            != ERROR_SUCCESS
            || path_count == 0
        {
            return None;
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        if QueryDisplayConfig(
            QDC_ONLY_ACTIVE_PATHS,
            &mut path_count,
            paths.as_mut_ptr(),
            &mut mode_count,
            modes.as_mut_ptr(),
            None,
        ) != ERROR_SUCCESS
        {
            return None;
        }
        paths.truncate(path_count as usize);

        for p in &paths {
            let mut info = DISPLAYCONFIG_SDR_WHITE_LEVEL {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
                    size: std::mem::size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
                    adapterId: p.targetInfo.adapterId,
                    id: p.targetInfo.id,
                },
                SDRWhiteLevel: 1000,
            };
            let rc = DisplayConfigGetDeviceInfo(&mut info.header);
            if rc == (ERROR_SUCCESS.0 as i32) && info.SDRWhiteLevel > 0 {
                // SDRWhiteLevel is in thousandths of 80 nits (1000 = 80 nits, 2500 = 200 nits)
                let nits = (info.SDRWhiteLevel as f32 / 1000.0) * 80.0;
                if nits.is_finite() && (40.0..=1000.0).contains(&nits) {
                    return Some(nits);
                }
            }
        }
        None
    }
}

/// Queries the active monitor's ICC/ICM profile path via GDI `CreateICW("DISPLAY", device_name)` +
/// `GetICMProfileW` (`< 1 ms`), completely avoiding `WcsGetDefaultColorProfile*` (`mscms.dll`),
/// which forwards `NULL` or `\\.\DISPLAYn` UNC-prefixed names to `winspool.drv!OpenPrinterW` and
/// stalls for 15–60 seconds on Print Spooler RPC timeouts.
pub fn query_wcs_default_icc_path(device_name: Option<&str>) -> Option<PathBuf> {
    let dev = device_name?.trim();
    if dev.is_empty() {
        return None;
    }

    unsafe {
        use windows::core::{PCWSTR, PWSTR};
        use windows::Win32::Graphics::Gdi::{CreateICW, DeleteDC};
        use windows::Win32::UI::ColorSystem::GetICMProfileW;

        let driver_w: [u16; 8] = [
            b'D' as u16,
            b'I' as u16,
            b'S' as u16,
            b'P' as u16,
            b'L' as u16,
            b'A' as u16,
            b'Y' as u16,
            0,
        ];
        let dev_w: Vec<u16> = dev.encode_utf16().chain(std::iter::once(0)).collect();
        let hdc = CreateICW(
            PCWSTR(driver_w.as_ptr()),
            PCWSTR(dev_w.as_ptr()),
            PCWSTR::null(),
            None,
        );
        if hdc.is_invalid() {
            return None;
        }

        let mut cap = 520u32;
        let mut buf = vec![0u16; cap as usize];
        let mut ok = GetICMProfileW(hdc, &mut cap, Some(PWSTR(buf.as_mut_ptr()))).as_bool();
        if !ok && cap > 520 && cap < 4096 {
            buf.resize(cap as usize, 0);
            ok = GetICMProfileW(hdc, &mut cap, Some(PWSTR(buf.as_mut_ptr()))).as_bool();
        }
        let _ = DeleteDC(hdc);

        if !ok {
            return None;
        }
        let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let name = String::from_utf16_lossy(&buf[..end]).trim().to_owned();
        if name.is_empty() {
            return None;
        }

        let as_path = PathBuf::from(&name);
        if as_path.is_absolute() && as_path.is_file() {
            return Some(as_path);
        }
        let windir = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
        let spool = windir
            .join("System32")
            .join("spool")
            .join("drivers")
            .join("color")
            .join(&name);
        spool.is_file().then_some(spool)
    }
}

/// Pure-Rust `moxcms` monitor color transform mapping `Display P3`, `sRGB`, or `Adobe RGB (1998)`
/// canvas pixels to the monitor's active WCS ICC profile (or standard `sRGB` when unprofiled).
pub struct MonitorColorTransform {
    monitor_profile: moxcms::ColorProfile,
    icc_path: Option<PathBuf>,
}

impl std::fmt::Debug for MonitorColorTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonitorColorTransform")
            .field("icc_path", &self.icc_path)
            .finish()
    }
}

impl MonitorColorTransform {
    pub fn from_system_display(display: &Win11DisplayColorInfo) -> Self {
        if let Some(ref path) = display.wcs_icc_profile_path {
            if let Ok(prof) = Self::load_icc_file(path) {
                return Self {
                    monitor_profile: prof,
                    icc_path: Some(path.clone()),
                };
            }
        }
        Self {
            monitor_profile: moxcms::ColorProfile::new_srgb(),
            icc_path: None,
        }
    }

    pub fn from_icc_bytes(icc_bytes: &[u8]) -> Result<Self, SpkError> {
        let monitor_profile = moxcms::ColorProfile::new_from_slice(icc_bytes)
            .map_err(|e| SpkError::Io(format!("Invalid monitor ICC profile: {e:?}")))?;
        Ok(Self {
            monitor_profile,
            icc_path: None,
        })
    }

    fn load_icc_file(path: &Path) -> Result<moxcms::ColorProfile, SpkError> {
        let bytes = std::fs::read(path)?;
        moxcms::ColorProfile::new_from_slice(&bytes)
            .map_err(|e| SpkError::Io(format!("Failed parsing WCS ICC '{}': {e:?}", path.display())))
    }

    pub fn icc_path(&self) -> Option<&Path> {
        self.icc_path.as_deref()
    }

    fn source_profile(src: ColorSpaceTarget) -> moxcms::ColorProfile {
        match src {
            ColorSpaceTarget::DisplayP3 => moxcms::ColorProfile::new_display_p3(),
            ColorSpaceTarget::SRgb => moxcms::ColorProfile::new_srgb(),
            ColorSpaceTarget::AdobeRgb1998 => moxcms::ColorProfile::new_adobe_rgb(),
            ColorSpaceTarget::ProPhotoRgb => moxcms::ColorProfile::new_pro_photo_rgb(),
        }
    }

    /// Transforms normalized `[0..1]` RGBA pixels from `src_space` into the active monitor's ICC space.
    pub fn transform_rgba_f32(
        &self,
        src_space: ColorSpaceTarget,
        rgba_in: &[f32],
    ) -> Result<Vec<f32>, SpkError> {
        if rgba_in.len() % 4 != 0 {
            return Err(SpkError::InvalidParam("RGBA slice length must be multiple of 4".into()));
        }
        let src_prof = Self::source_profile(src_space);
        let xform = src_prof
            .create_transform_f32(
                moxcms::Layout::Rgba,
                &self.monitor_profile,
                moxcms::Layout::Rgba,
                moxcms::TransformOptions::default(),
            )
            .map_err(|e| SpkError::Io(format!("moxcms monitor transform build failed: {e:?}")))?;
        let mut out = vec![0.0f32; rgba_in.len()];
        xform
            .transform(rgba_in, &mut out)
            .map_err(|e| SpkError::Io(format!("moxcms monitor transform run failed: {e:?}")))?;
        Ok(out)
    }

    /// Bakes a `33^3` (`33 * 33 * 33 * 4` `f32`) 3D LUT mapping `src_space` -> active monitor ICC
    /// for zero-overhead GPU swapchain color management in SDR/wide-gamut mode.
    pub fn bake_33x3_lut_rgba(&self, src_space: ColorSpaceTarget) -> Result<Vec<f32>, SpkError> {
        const N: usize = 33;
        let mut grid_rgb = Vec::with_capacity(N * N * N * 3);
        for b in 0..N {
            for g in 0..N {
                for r in 0..N {
                    grid_rgb.push((r as f32) / ((N - 1) as f32));
                    grid_rgb.push((g as f32) / ((N - 1) as f32));
                    grid_rgb.push((b as f32) / ((N - 1) as f32));
                }
            }
        }
        let src_prof = Self::source_profile(src_space);
        let xform = src_prof
            .create_transform_f32(
                moxcms::Layout::Rgb,
                &self.monitor_profile,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions::default(),
            )
            .map_err(|e| SpkError::Io(format!("moxcms 33^3 LUT build failed: {e:?}")))?;
        let mut mapped_rgb = vec![0.0f32; grid_rgb.len()];
        xform
            .transform(&grid_rgb, &mut mapped_rgb)
            .map_err(|e| SpkError::Io(format!("moxcms 33^3 LUT eval failed: {e:?}")))?;

        let mut rgba = Vec::with_capacity(N * N * N * 4);
        for chunk in mapped_rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 1.0]);
        }
        Ok(rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn wcs_null_device_returns_none_immediately_and_display_probe_is_fast() {
        let t0 = Instant::now();
        assert_eq!(query_wcs_default_icc_path(None), None);
        assert_eq!(query_wcs_default_icc_path(Some("")), None);
        assert!(
            t0.elapsed().as_millis() < 20,
            "null/empty WCS query must never invoke winspool.drv"
        );

        let t1 = Instant::now();
        let info = query_primary_display_color();
        assert!(info.sdr_white_level_nits >= 40.0);
        assert!(
            t1.elapsed().as_millis() < 500,
            "display color probe took unexpectedly long: {:?}",
            t1.elapsed()
        );
    }
}
