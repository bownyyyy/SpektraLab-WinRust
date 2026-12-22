//! Dual-engine Windows RAW & raster decoder (`rawler 0.8.0` + Win11 COM `IWICImagingFactory`
//! fallback + pure-Rust `image 0.25` 8/16-bit raster + `moxcms` ICC -> linear `ProPhoto RGB` +
//! `kamadak-exif` EXIF reader + GPU `raw_demosaic.wgsl` RCD Bayer & Markesteijn X-Trans demosaic
//! + `"SPKRAWP1"` `RawProxy` disk cache).

mod panasonic_geometry;

use std::collections::HashMap;
use std::io::BufReader;
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use half::f16;
use img_parts::{DynImage, ImageICC};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{DecodeSettings, WhiteBalancePreset};
use spk_contracts::traits::{DecodeRequest, DecodedSourceGpu};
use spk_contracts::{AssetLocator, SpkError};

const RAW_DEMOSAIC_WGSL: &str = include_str!("shaders/raw_demosaic.wgsl");

/// All 29 RAW file extensions supported by pure-Rust `rawler 0.8.0` (lowercase).
pub const SUPPORTED_RAW_EXTENSIONS: [&str; 29] = [
    "ari", "arw", "cr2", "cr3", "crm", "crw", "dcr", "dcs", "dng", "erf", "iiq", "kdc", "mef",
    "mos", "mrw", "nef", "nrw", "orf", "ori", "pef", "raf", "raw", "rw2", "rwl", "srw", "3fr",
    "fff", "x3f", "qtk",
];

/// Standard & modern raster extensions handled by `image 0.25` or Windows WIC.
pub const SUPPORTED_RASTER_EXTENSIONS: [&str; 14] = [
    "jpg", "jpeg", "jfif", "png", "tif", "tiff", "webp", "bmp", "gif", "heic", "heif", "avif",
    "jxl", "hif",
];

/// Extensions routed directly to Windows 11 WIC (`IWICImagingFactory`) when encountered.
pub const WIC_NATIVE_EXTENSIONS: [&str; 5] = ["heic", "heif", "avif", "jxl", "hif"];

pub fn is_raw_extension(ext: &str) -> bool {
    let lower = ext.trim_start_matches('.').to_ascii_lowercase();
    SUPPORTED_RAW_EXTENSIONS.contains(&lower.as_str())
}

pub fn is_wic_native_extension(ext: &str) -> bool {
    let lower = ext.trim_start_matches('.').to_ascii_lowercase();
    WIC_NATIVE_EXTENSIONS.contains(&lower.as_str())
}

// ============================================================================
// 1. EXIF Metadata Reader (`kamadak-exif` + `rawler` fallback)
// ============================================================================

/// Structured camera & exposure EXIF metadata extracted via pure-Rust `kamadak-exif`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExifMetadata {
    pub iso: Option<u32>,
    pub shutter_seconds: Option<f64>,
    pub shutter_display: Option<String>,
    pub aperture_f: Option<f64>,
    pub focal_length_mm: Option<f64>,
    pub focal_length_35mm: Option<f64>,
    pub exposure_bias_ev: Option<f64>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub capture_date: Option<String>,
    /// EXIF Orientation tag (`1..=8`, defaults to `1`).
    pub orientation: u16,
}

impl Default for ExifMetadata {
    fn default() -> Self {
        Self {
            iso: None,
            shutter_seconds: None,
            shutter_display: None,
            aperture_f: None,
            focal_length_mm: None,
            focal_length_35mm: None,
            exposure_bias_ev: None,
            camera_make: None,
            camera_model: None,
            lens_make: None,
            lens_model: None,
            capture_date: None,
            orientation: 1,
        }
    }
}

impl ExifMetadata {
    /// Reads EXIF metadata from any RAW or raster file on disk (`kamadak-exif` primary + `rawler` fallback).
    pub fn read_from_path(path: &Path) -> Self {
        let mut meta = Self::default();
        if let Ok(file) = std::fs::File::open(path) {
            let mut reader = BufReader::new(file);
            if let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) {
                Self::populate_from_kamadak(&exif, &mut meta);
                return meta;
            }
        }
        // Fallback for BMFF CR3 / custom camera RAW containers via `rawler`
        if let Ok(raw_src) = rawler::rawsource::RawSource::new(path) {
            if let Ok(decoder) = rawler::get_decoder(&raw_src) {
                if let Ok(rm) = decoder.raw_metadata(&raw_src, &rawler::decoders::RawDecodeParams::default()) {
                    if !rm.make.is_empty() {
                        meta.camera_make = Some(rm.make.trim().to_owned());
                    }
                    if !rm.model.is_empty() {
                        meta.camera_model = Some(rm.model.trim().to_owned());
                    }
                    if let Some(iso) = rm.exif.iso_speed.filter(|v| *v != 0)
                        .or_else(|| rm.exif.iso_speed_ratings.filter(|v| *v != 0 && *v != u16::MAX).map(u32::from))
                    {
                        meta.iso = Some(iso);
                    }
                    if let Some(fnum) = rm.exif.fnumber.as_ref() {
                        let f = fnum.as_f32() as f64;
                        if f > 0.0 && f.is_finite() {
                            meta.aperture_f = Some(f);
                        }
                    }
                    if let Some(exp) = rm.exif.exposure_time.as_ref() {
                        let s = exp.as_f32() as f64;
                        if s > 0.0 && s.is_finite() {
                            meta.shutter_seconds = Some(s);
                            meta.shutter_display = Some(format_shutter_speed(s));
                        }
                    }
                    if let Some(fl) = rm.exif.focal_length.as_ref() {
                        let mm = fl.as_f32() as f64;
                        if mm > 0.0 && mm.is_finite() {
                            meta.focal_length_mm = Some(mm);
                        }
                    }
                    if let Some(lens) = rm.exif.lens_model {
                        let trimmed = lens.trim().trim_matches('\0').to_owned();
                        if !trimmed.is_empty() {
                            meta.lens_model = Some(trimmed);
                        }
                    }
                    if let Some(dt) = rm.exif.date_time_original.or(rm.exif.create_date) {
                        meta.capture_date = Some(dt);
                    }
                    if let Some(ori) = rm.exif.orientation {
                        if (1..=8).contains(&ori) {
                            meta.orientation = ori;
                        }
                    }
                }
            }
        }
        meta
    }

    pub fn read_from_exif_bytes(raw_tiff_or_exif: &[u8]) -> Self {
        let mut meta = Self::default();
        let stripped = raw_tiff_or_exif
            .strip_prefix(b"Exif\0\0")
            .unwrap_or(raw_tiff_or_exif);
        if let Ok(exif) = exif::Reader::new().read_raw(stripped.to_vec()) {
            Self::populate_from_kamadak(&exif, &mut meta);
        }
        meta
    }

    fn populate_from_kamadak(exif: &exif::Exif, meta: &mut Self) {
        let get_field = |tag: exif::Tag| {
            exif.get_field(tag, exif::In::PRIMARY)
                .or_else(|| exif.fields().find(|f| f.tag == tag))
        };
        let clean_ascii = |f: &exif::Field| -> Option<String> {
            match &f.value {
                exif::Value::Ascii(vecs) => vecs
                    .iter()
                    .filter_map(|b| std::str::from_utf8(b).ok())
                    .map(|s| s.trim().trim_matches('\0'))
                    .find(|s| !s.is_empty())
                    .map(str::to_owned),
                _ => {
                    let s = f.display_value().to_string();
                    let trimmed = s.trim().trim_matches('"').trim().to_owned();
                    (!trimmed.is_empty()).then_some(trimmed)
                }
            }
        };

        if let Some(f) = get_field(exif::Tag::PhotographicSensitivity)
            .or_else(|| get_field(exif::Tag::StandardOutputSensitivity))
            .or_else(|| get_field(exif::Tag::RecommendedExposureIndex))
        {
            if let Some(v) = f.value.get_uint(0) {
                if v > 0 {
                    meta.iso = Some(v);
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::ExposureTime) {
            if let exif::Value::Rational(rats) = &f.value {
                if let Some(r) = rats.first() {
                    if r.denom != 0 && r.num != 0 {
                        let secs = (r.num as f64) / (r.denom as f64);
                        meta.shutter_seconds = Some(secs);
                        meta.shutter_display = Some(format_shutter_speed(secs));
                    }
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::FNumber) {
            if let exif::Value::Rational(rats) = &f.value {
                if let Some(r) = rats.first() {
                    if r.denom != 0 && r.num != 0 {
                        meta.aperture_f = Some((r.num as f64) / (r.denom as f64));
                    }
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::FocalLength) {
            if let exif::Value::Rational(rats) = &f.value {
                if let Some(r) = rats.first() {
                    if r.denom != 0 && r.num != 0 {
                        meta.focal_length_mm = Some((r.num as f64) / (r.denom as f64));
                    }
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::FocalLengthIn35mmFilm) {
            if let Some(v) = f.value.get_uint(0) {
                if v > 0 {
                    meta.focal_length_35mm = Some(v as f64);
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::ExposureBiasValue) {
            if let exif::Value::SRational(rats) = &f.value {
                if let Some(r) = rats.first() {
                    if r.denom != 0 {
                        meta.exposure_bias_ev = Some((r.num as f64) / (r.denom as f64));
                    }
                }
            }
        }

        if let Some(f) = get_field(exif::Tag::Make) {
            meta.camera_make = clean_ascii(f);
        }
        if let Some(f) = get_field(exif::Tag::Model) {
            meta.camera_model = clean_ascii(f);
        }
        if let Some(f) = get_field(exif::Tag::LensMake) {
            meta.lens_make = clean_ascii(f);
        }
        if let Some(f) = get_field(exif::Tag::LensModel) {
            meta.lens_model = clean_ascii(f);
        }
        if let Some(f) = get_field(exif::Tag::DateTimeOriginal).or_else(|| get_field(exif::Tag::DateTime)) {
            meta.capture_date = clean_ascii(f);
        }
        if let Some(f) = get_field(exif::Tag::Orientation) {
            if let Some(v) = f.value.get_uint(0) {
                if (1..=8).contains(&v) {
                    meta.orientation = v as u16;
                }
            }
        }
    }

    /// Capture One Histogram footer format: `ISO 100 · 1/250 s · f/5.6` (`HistogramPanel.swift`).
    pub fn format_histogram_footer(&self) -> String {
        let mut parts = Vec::with_capacity(3);
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        if let Some(sh) = &self.shutter_display {
            parts.push(sh.clone());
        } else if let Some(s) = self.shutter_seconds {
            parts.push(format_shutter_speed(s));
        }
        if let Some(f) = self.aperture_f {
            parts.push(format_aperture(f));
        }
        parts.join(" · ")
    }

    /// Bottom Info Strip format: `35 mm · f/2.0 · 1/500 s · ISO 400` (`MacInfoStrip`).
    pub fn format_info_strip(&self) -> String {
        let mut parts = Vec::with_capacity(4);
        if let Some(fl) = self.focal_length_mm {
            if (fl - fl.round()).abs() < 0.05 {
                parts.push(format!("{:.0} mm", fl.round()));
            } else {
                parts.push(format!("{fl:.1} mm"));
            }
        }
        if let Some(f) = self.aperture_f {
            parts.push(format_aperture(f));
        }
        if let Some(sh) = &self.shutter_display {
            parts.push(sh.clone());
        } else if let Some(s) = self.shutter_seconds {
            parts.push(format_shutter_speed(s));
        }
        if let Some(iso) = self.iso {
            parts.push(format!("ISO {iso}"));
        }
        parts.join(" · ")
    }

    /// Extracts `yyyy-MM-dd` from EXIF `YYYY:MM:DD HH:MM:SS` or `YYYY-MM-DD` for `ExportNaming`.
    pub fn capture_date_ymd(&self) -> Option<String> {
        let raw = self.capture_date.as_deref()?.trim();
        if raw.len() >= 10 {
            let head = &raw[..10];
            let normalized = head.replace(':', "-");
            let segs: Vec<&str> = normalized.split('-').collect();
            if segs.len() == 3
                && segs[0].len() == 4
                && segs[1].len() == 2
                && segs[2].len() == 2
                && segs.iter().all(|s| s.chars().all(|c| c.is_ascii_digit()))
            {
                return Some(normalized);
            }
        }
        None
    }
}

fn format_shutter_speed(seconds: f64) -> String {
    if seconds >= 1.0 {
        if (seconds - seconds.round()).abs() < 0.05 {
            format!("{:.0} s", seconds.round())
        } else {
            format!("{seconds:.1} s")
        }
    } else {
        let inv = (1.0 / seconds).round().max(1.0);
        format!("1/{inv:.0} s")
    }
}

fn format_aperture(f: f64) -> String {
    if (f - f.round()).abs() < 0.05 && f >= 8.0 {
        format!("f/{:.0}", f.round())
    } else {
        format!("f/{f:.1}")
    }
}

// ============================================================================
// 2. Robertson (1968) Camera WB (`white_balance.cpp`) & CAT16 -> ProPhoto RGB
// ============================================================================

#[derive(Clone, Copy)]
struct Ruvt {
    r: f64,
    u: f64,
    v: f64,
    t: f64,
}

const ROBERTSON_TABLE: [Ruvt; 31] = [
    Ruvt { r: 0.0, u: 0.18006, v: 0.26352, t: -0.24341 },
    Ruvt { r: 10.0, u: 0.18066, v: 0.26589, t: -0.25479 },
    Ruvt { r: 20.0, u: 0.18133, v: 0.26846, t: -0.26876 },
    Ruvt { r: 30.0, u: 0.18208, v: 0.27119, t: -0.28539 },
    Ruvt { r: 40.0, u: 0.18293, v: 0.27407, t: -0.30470 },
    Ruvt { r: 50.0, u: 0.18388, v: 0.27709, t: -0.32675 },
    Ruvt { r: 60.0, u: 0.18494, v: 0.28021, t: -0.35156 },
    Ruvt { r: 70.0, u: 0.18611, v: 0.28342, t: -0.37915 },
    Ruvt { r: 80.0, u: 0.18740, v: 0.28668, t: -0.40955 },
    Ruvt { r: 90.0, u: 0.18880, v: 0.28997, t: -0.44278 },
    Ruvt { r: 100.0, u: 0.19032, v: 0.29326, t: -0.47888 },
    Ruvt { r: 125.0, u: 0.19462, v: 0.30141, t: -0.58204 },
    Ruvt { r: 150.0, u: 0.19962, v: 0.30921, t: -0.70471 },
    Ruvt { r: 175.0, u: 0.20525, v: 0.31647, t: -0.84901 },
    Ruvt { r: 200.0, u: 0.21142, v: 0.32312, t: -1.0182 },
    Ruvt { r: 225.0, u: 0.21807, v: 0.32909, t: -1.2168 },
    Ruvt { r: 250.0, u: 0.22511, v: 0.33439, t: -1.4512 },
    Ruvt { r: 275.0, u: 0.23247, v: 0.33904, t: -1.7298 },
    Ruvt { r: 300.0, u: 0.24010, v: 0.34308, t: -2.0637 },
    Ruvt { r: 325.0, u: 0.24702, v: 0.34655, t: -2.4681 },
    Ruvt { r: 350.0, u: 0.25591, v: 0.34951, t: -2.9641 },
    Ruvt { r: 375.0, u: 0.26400, v: 0.35200, t: -3.5814 },
    Ruvt { r: 400.0, u: 0.27218, v: 0.35407, t: -4.3633 },
    Ruvt { r: 425.0, u: 0.28039, v: 0.35577, t: -5.3762 },
    Ruvt { r: 450.0, u: 0.28863, v: 0.35714, t: -6.7262 },
    Ruvt { r: 475.0, u: 0.29685, v: 0.35823, t: -8.5955 },
    Ruvt { r: 500.0, u: 0.30505, v: 0.35907, t: -11.324 },
    Ruvt { r: 525.0, u: 0.31320, v: 0.35968, t: -15.628 },
    Ruvt { r: 550.0, u: 0.32129, v: 0.36011, t: -23.325 },
    Ruvt { r: 575.0, u: 0.32931, v: 0.36038, t: -40.770 },
    Ruvt { r: 600.0, u: 0.33724, v: 0.36051, t: -116.45 },
];

const TINT_SCALE: f64 = -3000.0;

/// CIE 2016 CAT16 cone-response matrix (`colour/cat/CAT16`).
pub const CAT16_MATRIX: [[f64; 3]; 3] = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

/// Exact ROMM / ProPhoto RGB D50 whitepoint `(x, y)` (`ISO 22028-2`).
pub const PROPHOTO_D50_XY: [f64; 2] = [0.3457, 0.3585];
pub const D65_XY: [f64; 2] = [0.3127, 0.3290];

/// Exact CIE XYZ (D50) -> Linear ProPhoto RGB (ROMM RGB) 3x3 matrix (`colour/cs/ProPhoto RGB/matrix_XYZ_to_RGB`).
pub const XYZ_D50_TO_PROPHOTO: [[f64; 3]; 3] = [
    [1.3457868816471583, -0.2555720873797946, -0.0511018649755453],
    [-0.5446307051249019, 1.5082477428451468, 0.0205274474364214],
    [0.0, 0.0, 1.2119675456389452],
];

/// Exact Linear sRGB (D65) -> CIE XYZ (D65) 3x3 matrix for fallback when camera lacks `xyz_to_cam`.
const SRGB_TO_XYZ_D65: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

/// Exact port of `white_balance.cpp::temperature_tint_to_xy` (`1700..=50000 K`, tint `-150..=+150`).
pub fn temperature_tint_to_xy(temperature_k: f64, tint: f64) -> (f64, f64) {
    let r = 1.0e6 / temperature_k.clamp(1700.0, 50000.0);
    let offset = tint / TINT_SCALE;
    for i in 0..30 {
        if r < ROBERTSON_TABLE[i + 1].r || i == 29 {
            let f = (ROBERTSON_TABLE[i + 1].r - r) / (ROBERTSON_TABLE[i + 1].r - ROBERTSON_TABLE[i].r);
            let mut u = ROBERTSON_TABLE[i].u * f + ROBERTSON_TABLE[i + 1].u * (1.0 - f);
            let mut v = ROBERTSON_TABLE[i].v * f + ROBERTSON_TABLE[i + 1].v * (1.0 - f);
            let (mut uu1, mut vv1) = (1.0, ROBERTSON_TABLE[i].t);
            let (mut uu2, mut vv2) = (1.0, ROBERTSON_TABLE[i + 1].t);
            let len1 = (1.0 + vv1 * vv1).sqrt();
            let len2 = (1.0 + vv2 * vv2).sqrt();
            uu1 /= len1;
            vv1 /= len1;
            uu2 /= len2;
            vv2 /= len2;
            let mut uu3 = uu1 * f + uu2 * (1.0 - f);
            let mut vv3 = vv1 * f + vv2 * (1.0 - f);
            let len3 = (uu3 * uu3 + vv3 * vv3).sqrt();
            uu3 /= len3;
            vv3 /= len3;
            u += uu3 * offset;
            v += vv3 * offset;
            let denom = u - 4.0 * v + 2.0;
            return (1.5 * u / denom, v / denom);
        }
    }
    (D65_XY[0], D65_XY[1])
}

/// Exact port of `white_balance.cpp::xy_to_temperature_tint`.
pub fn xy_to_temperature_tint(x: f64, y: f64) -> (f64, f64) {
    let denom = 1.5 - x + 6.0 * y;
    if denom.abs() < 1e-12 {
        return (5500.0, 0.0);
    }
    let u = 2.0 * x / denom;
    let v = 3.0 * y / denom;
    let mut last_dt = 0.0;
    let mut last_du = 0.0;
    let mut last_dv = 0.0;
    for i in 1..=30 {
        let mut du = 1.0;
        let mut dv = ROBERTSON_TABLE[i].t;
        let len = (1.0 + dv * dv).sqrt();
        du /= len;
        dv /= len;
        let mut uu = u - ROBERTSON_TABLE[i].u;
        let mut vv = v - ROBERTSON_TABLE[i].v;
        let mut dt = -uu * dv + vv * du;
        if dt <= 0.0 || i == 30 {
            if dt > 0.0 {
                dt = 0.0;
            }
            dt = -dt;
            let f = if i == 1 || (last_dt + dt) == 0.0 {
                0.0
            } else {
                dt / (last_dt + dt)
            };
            let mired = ROBERTSON_TABLE[i - 1].r * f + ROBERTSON_TABLE[i].r * (1.0 - f);
            let temp_k = if mired > 1e-6 { 1.0e6 / mired } else { 50000.0 };
            uu = u - (ROBERTSON_TABLE[i - 1].u * f + ROBERTSON_TABLE[i].u * (1.0 - f));
            vv = v - (ROBERTSON_TABLE[i - 1].v * f + ROBERTSON_TABLE[i].v * (1.0 - f));
            du = du * (1.0 - f) + last_du * f;
            dv = dv * (1.0 - f) + last_dv * f;
            let l2 = (du * du + dv * dv).sqrt().max(1e-12);
            du /= l2;
            dv /= l2;
            let tint = (uu * du + vv * dv) * TINT_SCALE;
            return (temp_k.clamp(2000.0, 25000.0), tint.clamp(-150.0, 150.0));
        }
        last_dt = dt;
        last_du = du;
        last_dv = dv;
    }
    (5500.0, 0.0)
}

pub fn preset_kelvin_and_tint(preset: WhiteBalancePreset) -> Option<(f32, f32)> {
    match preset {
        WhiteBalancePreset::AsShot | WhiteBalancePreset::Custom => None,
        WhiteBalancePreset::Daylight => Some((5500.0, 0.0)),
        WhiteBalancePreset::Cloudy => Some((6500.0, 10.0)),
        WhiteBalancePreset::Shade => Some((7500.0, 10.0)),
        WhiteBalancePreset::Tungsten => Some((2850.0, 0.0)),
        WhiteBalancePreset::Fluorescent => Some((3800.0, 21.0)),
        WhiteBalancePreset::Flash => Some((5500.0, 0.0)),
    }
}

pub(crate) fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

pub(crate) fn mat3_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn mat3_inv(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let (a, b, c) = (m[0][0], m[0][1], m[0][2]);
    let (d, e, f) = (m[1][0], m[1][1], m[1][2]);
    let (g, h, i) = (m[2][0], m[2][1], m[2][2]);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            (e * i - f * h) * inv_det,
            (c * h - b * i) * inv_det,
            (b * f - c * e) * inv_det,
        ],
        [
            (f * g - d * i) * inv_det,
            (a * i - c * g) * inv_det,
            (c * d - a * f) * inv_det,
        ],
        [
            (d * h - e * g) * inv_det,
            (b * g - a * h) * inv_det,
            (a * e - b * d) * inv_det,
        ],
    ])
}

pub fn xy_to_xyz(xy: [f64; 2]) -> [f64; 3] {
    let y = xy[1].max(1e-9);
    [xy[0] / y, 1.0, (1.0 - xy[0] - xy[1]) / y]
}

/// Computes the exact CAT16 chromatic adaptation matrix from `xy_src` to `xy_dst`.
pub fn cat16_adaptation_matrix(xy_src: [f64; 2], xy_dst: [f64; 2]) -> [[f64; 3]; 3] {
    let ws_xyz = xy_to_xyz(xy_src);
    let wt_xyz = xy_to_xyz(xy_dst);
    let ws_lms = mat3_vec(&CAT16_MATRIX, ws_xyz);
    let wt_lms = mat3_vec(&CAT16_MATRIX, wt_xyz);
    let diag = [
        [wt_lms[0] / ws_lms[0].max(1e-9), 0.0, 0.0],
        [0.0, wt_lms[1] / ws_lms[1].max(1e-9), 0.0],
        [0.0, 0.0, wt_lms[2] / ws_lms[2].max(1e-9)],
    ];
    let cat_inv = mat3_inv(&CAT16_MATRIX).unwrap();
    mat3_mul(&cat_inv, &mat3_mul(&diag, &CAT16_MATRIX))
}

/// Extracts a valid `3x3` `XYZ -> Camera` calibration matrix from `rawler::RawImage`,
/// falling back cleanly to `XYZ_D65 -> Linear sRGB` if unpopulated.
fn extract_xyz_to_cam(raw: &rawler::RawImage) -> [[f64; 3]; 3] {
    let mut m = [[0.0f64; 3]; 3];
    let mut sum = 0.0;
    for r in 0..3 {
        for c in 0..3 {
            let v = raw.xyz_to_cam[r][c] as f64;
            if v.is_finite() {
                // `rawler` stores `xyz_to_cam` scaled by 10000 in some DNG/camera tables; normalize row scale below.
                m[r][c] = v;
                sum += v.abs();
            }
        }
    }
    if sum > 1e-6 && mat3_inv(&m).is_some() {
        // Normalize so D65 white maps to ~1.0 on G channel (standard DNG ColorMatrix convention)
        let d65_cam = mat3_vec(&m, xy_to_xyz(D65_XY));
        let g_scale = d65_cam[1].abs().max(1e-6);
        for row in &mut m {
            for val in row {
                *val /= g_scale;
            }
        }
        if mat3_inv(&m).is_some() {
            return m;
        }
    }
    // Check `color_matrix` map in `RawImage`
    if let Some((_ill, flat)) = raw.color_matrix.iter().next() {
        if flat.len() >= 9 {
            let cand = [
                [flat[0] as f64, flat[1] as f64, flat[2] as f64],
                [flat[3] as f64, flat[4] as f64, flat[5] as f64],
                [flat[6] as f64, flat[7] as f64, flat[8] as f64],
            ];
            if let Some(_) = mat3_inv(&cand) {
                let d65_cam = mat3_vec(&cand, xy_to_xyz(D65_XY));
                let g_scale = d65_cam[1].abs().max(1e-6);
                let mut norm = cand;
                for row in &mut norm {
                    for val in row {
                        *val /= g_scale;
                    }
                }
                return norm;
            }
        }
    }
    mat3_inv(&SRGB_TO_XYZ_D65).unwrap()
}

/// Computes `(as_shot_temp_k, as_shot_tint)` from camera `xyz_to_cam` and `wb_coeffs`.
pub fn compute_as_shot_wb(xyz_to_cam: &[[f64; 3]; 3], wb_coeffs: [f32; 4]) -> (f32, f32) {
    let mut mul = [
        wb_coeffs[0] as f64,
        wb_coeffs[1] as f64,
        wb_coeffs[2] as f64,
    ];
    if !(mul[0].is_finite() && mul[1].is_finite() && mul[2].is_finite() && mul[0] > 1e-5 && mul[1] > 1e-5 && mul[2] > 1e-5) {
        return (5500.0, 0.0);
    }
    mul[0] /= mul[1];
    mul[2] /= mul[1];
    mul[1] = 1.0;

    if let Some(cam_to_xyz) = mat3_inv(xyz_to_cam) {
        let neutral_cam = [1.0 / mul[0], 1.0, 1.0 / mul[2]];
        let xyz = mat3_vec(&cam_to_xyz, neutral_cam);
        let s = xyz[0] + xyz[1] + xyz[2];
        if s > 1e-9 && xyz[1] > 0.0 {
            let (t, g) = xy_to_temperature_tint(xyz[0] / s, xyz[1] / s);
            return (t as f32, g as f32);
        }
    }
    (5500.0, 0.0)
}

/// Builds `(wb_norm, exposure_restore, cam_wb_to_prophoto_3x3)` for GPU `raw_demosaic.wgsl`.
/// Guarantees that a neutral scene patch under `(temp_k, tint)` maps to `R = G = B` in linear `ProPhoto RGB`,
/// while adapting off-neutral scene chromaticities via CIE **CAT16** to `D50`.
pub fn build_camera_wb_and_prophoto_matrix(
    xyz_to_cam: &[[f64; 3]; 3],
    as_shot_wb: [f32; 4],
    settings: &DecodeSettings,
) -> ([f32; 3], f32, [[f32; 3]; 3], f32, f32) {
    let (as_shot_temp, as_shot_tint) = compute_as_shot_wb(xyz_to_cam, as_shot_wb);

    let (eff_temp, eff_tint, use_exact_as_shot) = match settings.white_balance {
        WhiteBalancePreset::AsShot => {
            let t = if settings.temperature_as_shot {
                as_shot_temp
            } else {
                settings.temperature_k.clamp(2000.0, 25000.0)
            };
            let g = if settings.tint_as_shot {
                as_shot_tint
            } else {
                settings.tint.clamp(-150.0, 150.0)
            };
            (t, g, settings.temperature_as_shot && settings.tint_as_shot)
        }
        WhiteBalancePreset::Custom => {
            let t = if settings.temperature_as_shot {
                as_shot_temp
            } else {
                settings.temperature_k.clamp(2000.0, 25000.0)
            };
            let g = if settings.tint_as_shot {
                as_shot_tint
            } else {
                settings.tint.clamp(-150.0, 150.0)
            };
            (t, g, false)
        }
        preset => {
            let (pk, pt) = preset_kelvin_and_tint(preset).unwrap_or((5500.0, 0.0));
            let g = if settings.tint_as_shot { pt } else { settings.tint.clamp(-150.0, 150.0) };
            (pk, g, false)
        }
    };

    let cam_to_xyz = mat3_inv(xyz_to_cam).unwrap_or(SRGB_TO_XYZ_D65);

    // Determine WB multipliers `[mul_r, 1.0, mul_b]` and scene illuminant `xy_src`
    let (wb_raw, xy_src) = if use_exact_as_shot
        && as_shot_wb[0].is_finite()
        && as_shot_wb[1].is_finite()
        && as_shot_wb[2].is_finite()
        && as_shot_wb[0] > 1e-5
        && as_shot_wb[1] > 1e-5
        && as_shot_wb[2] > 1e-5
    {
        let g = as_shot_wb[1] as f64;
        let mr = (as_shot_wb[0] as f64) / g;
        let mb = (as_shot_wb[2] as f64) / g;
        let neutral = [1.0 / mr, 1.0, 1.0 / mb];
        let xyz = mat3_vec(&cam_to_xyz, neutral);
        let sum = (xyz[0] + xyz[1] + xyz[2]).max(1e-9);
        ([mr, 1.0, mb], [xyz[0] / sum, (xyz[1] / sum).max(1e-6)])
    } else {
        let (x, y) = temperature_tint_to_xy(eff_temp as f64, eff_tint as f64);
        let xyz_ill = xy_to_xyz([x, y]);
        let n_cam = mat3_vec(xyz_to_cam, xyz_ill);
        if n_cam[0] > 1e-6 && n_cam[1] > 1e-6 && n_cam[2] > 1e-6 {
            ([n_cam[1] / n_cam[0], 1.0, n_cam[1] / n_cam[2]], [x, y])
        } else {
            ([1.0, 1.0, 1.0], D65_XY)
        }
    };

    // Max-normalize `wb_norm` (`<= 1.0`) and set `exposure_restore = 1.0 / min(wb_norm)` (`raw_headroom.cpp`)
    let max_wb = wb_raw[0].max(wb_raw[1]).max(wb_raw[2]).max(1e-6);
    let wb_norm = [wb_raw[0] / max_wb, wb_raw[1] / max_wb, wb_raw[2] / max_wb];
    let min_wb_norm = wb_norm[0].min(wb_norm[1]).min(wb_norm[2]).max(1e-4);
    let exposure_restore = (1.0 / min_wb_norm) as f32;

    // `cam_after_restore = exposure_restore * diag(wb_norm) * cam_raw = (wb_raw / min_wb_raw) * cam_raw`
    // Recover unscaled `cam_raw` up to green = 1.0 reference so `neutral_cam = [1/wb_raw.r, 1, 1/wb_raw.b]` -> `[1, 1, 1]`
    let min_wb_raw = wb_raw[0].min(wb_raw[1]).min(wb_raw[2]).max(1e-6);
    let inv_applied_diag = [
        [min_wb_raw / wb_raw[0], 0.0, 0.0],
        [0.0, min_wb_raw / wb_raw[1], 0.0],
        [0.0, 0.0, min_wb_raw / wb_raw[2]],
    ];

    // Normalize `cam_to_xyz` scale so `[1/mr, 1, 1/mb]` maps to `XYZ_src` with `Y = 1.0`
    let unscaled_xyz = mat3_vec(&cam_to_xyz, [1.0 / wb_raw[0], 1.0 / wb_raw[1], 1.0 / wb_raw[2]]);
    let y_norm = if unscaled_xyz[1].abs() > 1e-6 {
        1.0 / unscaled_xyz[1]
    } else {
        1.0
    };
    let mut cam_to_xyz_norm = cam_to_xyz;
    for r in 0..3 {
        for c in 0..3 {
            cam_to_xyz_norm[r][c] *= y_norm;
        }
    }

    let cat16_to_d50 = cat16_adaptation_matrix(xy_src, PROPHOTO_D50_XY);
    let xyz_to_prophoto_adapted = mat3_mul(&XYZ_D50_TO_PROPHOTO, &cat16_to_d50);
    let full_m = mat3_mul(&xyz_to_prophoto_adapted, &mat3_mul(&cam_to_xyz_norm, &inv_applied_diag));

    let m_f32 = [
        [full_m[0][0] as f32, full_m[0][1] as f32, full_m[0][2] as f32],
        [full_m[1][0] as f32, full_m[1][1] as f32, full_m[1][2] as f32],
        [full_m[2][0] as f32, full_m[2][1] as f32, full_m[2][2] as f32],
    ];

    (
        [wb_norm[0] as f32, wb_norm[1] as f32, wb_norm[2] as f32],
        exposure_restore,
        m_f32,
        as_shot_temp,
        as_shot_tint,
    )
}

/// Solves neutral grey `(Temperature K, Tint)` from a linear ProPhoto RGB patch (`NeutralPickButton`).
pub fn neutral_pick_prophoto_to_temp_tint(linear_prophoto_rgb: [f64; 3]) -> Result<(f32, f32), SpkError> {
    if linear_prophoto_rgb
        .iter()
        .any(|&v| !v.is_finite() || v <= 1e-4 || v >= 16.0)
    {
        return Err(SpkError::InvalidParam(
            "Choose a neutral patch away from clipped highlights and deep shadows".into(),
        ));
    }
    let prophoto_to_xyz_d50 = mat3_inv(&XYZ_D50_TO_PROPHOTO).unwrap();
    let xyz_d50 = mat3_vec(&prophoto_to_xyz_d50, linear_prophoto_rgb);
    let s = xyz_d50[0] + xyz_d50[1] + xyz_d50[2];
    if s <= 1e-9 || xyz_d50[1] <= 0.0 {
        return Err(SpkError::InvalidParam("Invalid patch chromaticity".into()));
    }
    let (temp_k, tint) = xy_to_temperature_tint(xyz_d50[0] / s, xyz_d50[1] / s);
    Ok((
        (temp_k as f32).clamp(2000.0, 10000.0),
        (tint as f32).clamp(-150.0, 150.0),
    ))
}

// ============================================================================
// 3. Fast Embedded Preview Extraction (`< 15 ms`)
// ============================================================================

/// Extracts the largest embedded preview or thumbnail from a RAW file without full CFA demosaic.
pub fn extract_embedded_preview(path: &Path) -> Result<Option<image::DynamicImage>, SpkError> {
    if let Ok(raw_src) = rawler::rawsource::RawSource::new(path) {
        if let Ok(decoder) = rawler::get_decoder(&raw_src) {
            let params = rawler::decoders::RawDecodeParams::default();
            if let Ok(Some(img)) = decoder.full_image(&raw_src, &params) {
                return Ok(Some(img));
            }
            if let Ok(Some(img)) = decoder.preview_image(&raw_src, &params) {
                return Ok(Some(img));
            }
            if let Ok(Some(img)) = decoder.thumbnail_image(&raw_src, &params) {
                return Ok(Some(img));
            }
        }
    }
    // Fallback: scan TIFF IFD chain for largest embedded JPEG (`LensProfileReader.largestJPEG`)
    if let Ok(bytes) = std::fs::read(path) {
        if let Some(jpeg_range) = crate::lcp::find_largest_embedded_jpeg(&bytes) {
            if let Ok(img) = image::load_from_memory_with_format(&bytes[jpeg_range], image::ImageFormat::Jpeg) {
                return Ok(Some(img));
            }
        }
    }
    Ok(None)
}

// ============================================================================
// 4. `"SPKRAWP1"` Atomic Disk `RawProxy` Cache (`RawProxy.swift`)
// ============================================================================

pub const RAW_PROXY_MAGIC: &[u8; 8] = b"SPKRAWP1";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RawProxyHeader {
    pub width: u32,
    pub height: u32,
    pub native_width: u32,
    pub native_height: u32,
    pub how: String,
    pub as_shot_temperature: f32,
    pub as_shot_tint: f32,
}

#[derive(Clone, Debug)]
pub struct RawProxyCache {
    dir: PathBuf,
}

impl RawProxyCache {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    pub fn default_temp_cache() -> Self {
        Self {
            dir: std::env::temp_dir().join(spk_contracts::identity::NAME).join("RawProxies"),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Only values used before the film stage belong in the RAW source identity.
    /// Keep active float bits exact: rounding here can return pixels from another edit.
    pub fn decode_pixels_key(decode: &DecodeSettings) -> String {
        let temp = match decode.white_balance {
            WhiteBalancePreset::AsShot | WhiteBalancePreset::Custom if !decode.temperature_as_shot => {
                Some(decode.temperature_k.to_bits())
            }
            _ => None,
        };
        let tint = (!decode.tint_as_shot).then(|| decode.tint.to_bits());
        let lens = decode.lens_correction.then(|| (
            decode.lens_profile.as_ref().map(|p| {
                // A single multi-lens LCP may resolve differently by selected lens name.
                let revision = std::fs::metadata(&p.id).ok().filter(|m| m.is_file()).map(|m| {
                    (m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()))
                });
                (&p.id, &p.name, revision)
            }),
            decode.hide_distorted_areas,
            decode.distortion_amount.to_bits(),
            decode.vignette_amount.to_bits(),
            decode.chromatic_aberration_enabled.then(|| decode.ca_amount.to_bits()),
        ));
        format!("{:?}|{:?}|{temp:?}|{tint:?}|{lens:?}", decode.raw_exposure_treatment, decode.white_balance)
    }

    pub fn proxy_file_name(path: &Path, decode: &DecodeSettings, long_edge: u32, wic: bool) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"spkrawp1.v4|");
        // Do not serve RW2/RWL proxies built before the sensor-vs-camera inset fix.
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("rw2") || e.eq_ignore_ascii_case("rwl")) {
            hasher.update(b"panasonic_camera_frame.v1|");
        }
        for unit in path.as_os_str().encode_wide() {
            hasher.update(unit.to_le_bytes());
        }
        hasher.update([0, 0]);
        if let Ok(meta) = std::fs::metadata(path) {
            hasher.update(meta.len().to_le_bytes());
            if let Ok(modified) = meta.modified() {
                let dur = modified
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default();
                hasher.update(dur.as_secs().to_le_bytes());
                hasher.update(dur.subsec_nanos().to_le_bytes());
            }
        }
        hasher.update(Self::decode_pixels_key(decode).as_bytes());
        hasher.update(long_edge.to_le_bytes());
        hasher.update([u8::from(wic)]);
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(32);
        for &b in &digest[..16] {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        format!("raw-{hex}.spkraw")
    }

    pub fn read_proxy(&self, file_name: &str) -> Option<(RawProxyHeader, Vec<u8>)> {
        let p = self.dir.join(file_name);
        let data = std::fs::read(&p).ok()?;
        if data.len() <= 16 || &data[..8] != RAW_PROXY_MAGIC {
            return None;
        }
        let json_len = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
        let pixel_start = (12 + json_len + 15) & !15;
        if json_len == 0 || data.len() < pixel_start {
            return None;
        }
        let header: RawProxyHeader = serde_json::from_slice(&data[12..12 + json_len]).ok()?;
        let expected_px_bytes = (header.width as usize)
            .checked_mul(header.height as usize)?
            .checked_mul(8)?;
        if data.len() != pixel_start + expected_px_bytes || header.width == 0 || header.height == 0 {
            return None;
        }
        Some((header, data[pixel_start..].to_vec()))
    }

    pub fn write_proxy(&self, file_name: &str, header: &RawProxyHeader, rgba16f_bytes: &[u8]) -> Result<u64, SpkError> {
        let expected = (header.width as usize) * (header.height as usize) * 8;
        if rgba16f_bytes.len() != expected {
            return Err(SpkError::InvalidParam(format!(
                "RawProxy byte count {} != {}x{}x8",
                rgba16f_bytes.len(),
                header.width,
                header.height
            )));
        }
        std::fs::create_dir_all(&self.dir)?;
        let json = serde_json::to_vec(header)
            .map_err(|e| SpkError::Io(format!("RawProxy header serialize error: {e}")))?;
        let unpadded = 12 + json.len();
        let padded = (unpadded + 15) & !15;

        let mut head = Vec::with_capacity(padded);
        head.extend_from_slice(RAW_PROXY_MAGIC);
        head.extend_from_slice(&(json.len() as u32).to_le_bytes());
        head.extend_from_slice(&json);
        head.resize(padded, 0u8);

        let target = self.dir.join(file_name);
        let partial = self.dir.join(format!(".partial-{}", Uuid::new_v4()));
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&partial)?;
            f.write_all(&head)?;
            f.write_all(rgba16f_bytes)?;
            f.sync_all()?;
        }
        atomic_move_file(&partial, &target)?;
        Ok((head.len() + rgba16f_bytes.len()) as u64)
    }
}

/// Atomically replaces `dst` with `src` using Win32 `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`.
pub fn atomic_move_file(src: &Path, dst: &Path) -> Result<(), SpkError> {
    let src_w = path_to_wide_nul(src);
    let dst_w = path_to_wide_nul(dst);
    unsafe {
        use windows::core::PCWSTR;
        use windows::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };
        MoveFileExW(
            PCWSTR(src_w.as_ptr()),
            PCWSTR(dst_w.as_ptr()),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
        .map_err(|e| {
            let _ = std::fs::remove_file(src);
            SpkError::Io(format!(
                "MoveFileExW failed moving '{}' -> '{}': {e}",
                src.display(),
                dst.display()
            ))
        })
    }
}

pub(crate) fn path_to_wide_nul(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

// ============================================================================
// 5. GPU `raw_demosaic.wgsl` Compute Pipeline (Bayer RCD + X-Trans Markesteijn)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RawDemosaicUniforms {
    pub raw_width: u32,
    pub raw_height: u32,
    pub crop_x: u32,
    pub crop_y: u32,
    pub width: u32,
    pub height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub sensor_mode: u32,
    pub cfa_width: u32,
    pub cfa_height: u32,
    pub orientation_code: u32,
    pub black_w: u32,
    pub black_h: u32,
    pub exposure_scale: f32,
    pub exposure_restore: f32,
    pub wb_norm: [f32; 4],
    pub white_per_color: [f32; 4],
    pub black_per_color: [f32; 4],
    pub cam_to_prophoto_r0: [f32; 4],
    pub cam_to_prophoto_r1: [f32; 4],
    pub cam_to_prophoto_r2: [f32; 4],
    pub pedestal_rec2020: [f32; 4],
    pub cfa_lut: [[u32; 4]; 9],
    pub black_pattern: [[f32; 4]; 16],
}

/// Raw CFA sensor descriptor accepted by [`GpuRawDemosaicRunner::demosaic_to_prophoto`].
#[derive(Clone, Debug)]
pub struct RawCfaInput<'a> {
    pub raw_width: u32,
    pub raw_height: u32,
    pub crop_x: u32,
    pub crop_y: u32,
    pub active_width: u32,
    pub active_height: u32,
    /// `2x2` Bayer or `6x6` X-Trans pattern string (`"RGGB"`, `"BGGR"`, 36-char X-Trans, etc.)
    pub cfa_width: u32,
    pub cfa_height: u32,
    /// Row-major `cfa_height * cfa_width` colors (`0 = R, 1 = G, 2 = B`).
    pub cfa_colors: Vec<u8>,
    pub cfa_u16: &'a [u16],
    pub black_per_color: [f32; 4],
    pub black_pattern_w: u32,
    pub black_pattern_h: u32,
    pub black_pattern: Vec<f32>,
    pub white_per_color: [f32; 4],
    /// EXIF orientation `1..=8`.
    pub orientation: u16,
    pub xyz_to_cam: [[f64; 3]; 3],
    pub as_shot_wb: [f32; 4],
    pub decode: DecodeSettings,
    pub max_long_edge: Option<u32>,
    pub raw_black_pedestal: [f32; 3],
}

struct CompiledDemosaicPipelines {
    bgl: wgpu::BindGroupLayout,
    unpack: wgpu::ComputePipeline,
    bayer_green: wgpu::ComputePipeline,
    bayer_rb: wgpu::ComputePipeline,
    xtrans_green: wgpu::ComputePipeline,
    xtrans_rb: wgpu::ComputePipeline,
    headroom: wgpu::ComputePipeline,
    to_prophoto: wgpu::ComputePipeline,
}

#[derive(Default)]
pub struct GpuRawDemosaicRunner {
    cached: Mutex<Option<(usize, Arc<CompiledDemosaicPipelines>)>>,
}

impl std::fmt::Debug for GpuRawDemosaicRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuRawDemosaicRunner").finish()
    }
}

impl GpuRawDemosaicRunner {
    pub fn new() -> Self {
        Self::default()
    }

    fn pipelines(&self, gpu: &GpuContext) -> Arc<CompiledDemosaicPipelines> {
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.cached.lock();
        if let Some((k, p)) = guard.as_ref() {
            if *k == dev_key {
                return Arc::clone(p);
            }
        }

        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-io-raw-demosaic-wgsl"),
            source: wgpu::ShaderSource::Wgsl(RAW_DEMOSAIC_WGSL.into()),
        });

        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-io-raw-demosaic-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-io-raw-demosaic-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let make_cp = |entry: &str| {
            gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let compiled = Arc::new(CompiledDemosaicPipelines {
            unpack: make_cp("unpack_black_white"),
            bayer_green: make_cp("demosaic_bayer_rcd_green"),
            bayer_rb: make_cp("demosaic_bayer_rcd"),
            xtrans_green: make_cp("demosaic_xtrans_green"),
            xtrans_rb: make_cp("demosaic_xtrans_markesteijn"),
            headroom: make_cp("raw_headroom_reconstruct"),
            to_prophoto: make_cp("cam_to_prophoto_cat16"),
            bgl,
        });
        *guard = Some((dev_key, Arc::clone(&compiled)));
        compiled
    }

    /// Uploads a `u16` CFA plane as `R16Uint` to the GPU and executes either RCD Bayer (`2x2`) or
    /// Markesteijn X-Trans (`6x6`) demosaic + highlight headroom + CAT16 Camera WB -> Linear `ProPhoto RGB`.
    pub fn demosaic_to_prophoto(
        &self,
        gpu: &GpuContext,
        inp: &RawCfaInput<'_>,
    ) -> Result<(GpuImageHandle, u32, u32, f32, f32), SpkError> {
        if inp.raw_width == 0 || inp.raw_height == 0 || inp.active_width == 0 || inp.active_height == 0 {
            return Err(SpkError::InvalidParam("Empty RAW sensor dimensions".into()));
        }
        let expected_samples = (inp.raw_width as usize) * (inp.raw_height as usize);
        if inp.cfa_u16.len() < expected_samples {
            return Err(SpkError::InvalidParam(format!(
                "CFA buffer length {} < {}x{}",
                inp.cfa_u16.len(),
                inp.raw_width,
                inp.raw_height
            )));
        }

        let pipes = self.pipelines(gpu);
        let is_xtrans = inp.cfa_width == 6 && inp.cfa_height == 6;

        let transposed = (5..=8).contains(&inp.orientation);
        let native_w = if transposed { inp.active_height } else { inp.active_width };
        let native_h = if transposed { inp.active_width } else { inp.active_height };
        let (out_w, out_h) = clamp_dimensions_to_long_edge(native_w, native_h, inp.max_long_edge);

        let (wb_norm, exposure_restore, m_prophoto, as_shot_temp, as_shot_tint) =
            build_camera_wb_and_prophoto_matrix(&inp.xyz_to_cam, inp.as_shot_wb, &inp.decode);

        let mut cfa_lut = [[1u32; 4]; 9];
        for py in 0..inp.cfa_height.min(6) {
            for px in 0..inp.cfa_width.min(6) {
                let src_idx = (py * inp.cfa_width + px) as usize;
                let dst_idx = (py * 6 + px) as usize;
                let col = inp.cfa_colors.get(src_idx).copied().unwrap_or(1) as u32;
                cfa_lut[dst_idx >> 2][dst_idx & 3] = col.min(2);
            }
        }

        let mut black_pattern = [[0.0f32; 4]; 16];
        let bw = inp.black_pattern_w.min(8);
        let bh = inp.black_pattern_h.min(8);
        if bw > 0 && bh > 0 && inp.black_pattern.len() >= (bw * bh) as usize {
            for i in 0..(bw * bh) as usize {
                black_pattern[i >> 2][i & 3] = inp.black_pattern[i];
            }
        }

        let ped_top = inp.raw_black_pedestal[0]
            .max(inp.raw_black_pedestal[1])
            .max(inp.raw_black_pedestal[2]);
        let exposure_scale = 2.0f32.powf(inp.decode.raw_exposure_treatment.ev_offset());

        let uniforms = RawDemosaicUniforms {
            raw_width: inp.raw_width,
            raw_height: inp.raw_height,
            crop_x: inp.crop_x,
            crop_y: inp.crop_y,
            width: inp.active_width,
            height: inp.active_height,
            out_width: out_w,
            out_height: out_h,
            sensor_mode: if is_xtrans { 1 } else { 0 },
            cfa_width: inp.cfa_width.max(2),
            cfa_height: inp.cfa_height.max(2),
            orientation_code: (inp.orientation as u32).clamp(1, 8),
            black_w: bw,
            black_h: bh,
            exposure_scale,
            exposure_restore,
            wb_norm: [wb_norm[0], wb_norm[1], wb_norm[2], 1.0],
            white_per_color: inp.white_per_color,
            black_per_color: inp.black_per_color,
            cam_to_prophoto_r0: [m_prophoto[0][0], m_prophoto[0][1], m_prophoto[0][2], 0.0],
            cam_to_prophoto_r1: [m_prophoto[1][0], m_prophoto[1][1], m_prophoto[1][2], 0.0],
            cam_to_prophoto_r2: [m_prophoto[2][0], m_prophoto[2][1], m_prophoto[2][2], 0.0],
            pedestal_rec2020: [
                inp.raw_black_pedestal[0],
                inp.raw_black_pedestal[1],
                inp.raw_black_pedestal[2],
                ped_top,
            ],
            cfa_lut,
            black_pattern,
        };

        // Upload single-channel R16Uint CFA texture
        let cfa_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-cfa-r16uint"),
            size: wgpu::Extent3d {
                width: inp.raw_width,
                height: inp.raw_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &cfa_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&inp.cfa_u16[..expected_samples]),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(inp.raw_width * 2),
                rows_per_image: Some(inp.raw_height),
            },
            wgpu::Extent3d {
                width: inp.raw_width,
                height: inp.raw_height,
                depth_or_array_layers: 1,
            },
        );

        let px_count = (inp.active_width as u64) * (inp.active_height as u64);
        let scalar_bytes = (px_count * 4).max(16);
        let vec4_bytes = (px_count * 16).max(16);

        let uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-demosaic-uniforms"),
            size: std::mem::size_of::<RawDemosaicUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let norm_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-demosaic-norm"),
            size: scalar_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let green_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-demosaic-green"),
            size: scalar_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let rgb_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-demosaic-rgb"),
            size: vec4_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-decoded-prophoto"),
            size: wgpu::Extent3d {
                width: out_w,
                height: out_h,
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
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-io-demosaic-bg"),
            layout: &pipes.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &cfa_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: norm_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: green_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: rgb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
            ],
        });

        let wg_x = inp.active_width.div_ceil(16);
        let wg_y = inp.active_height.div_ceil(16);
        let out_wg_x = out_w.div_ceil(16);
        let out_wg_y = out_h.div_ceil(16);

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-demosaic-encoder"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-io-demosaic-pass"),
                timestamp_writes: None,
            });
            cpass.set_bind_group(0, &bg, &[]);

            cpass.set_pipeline(&pipes.unpack);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);

            if is_xtrans {
                cpass.set_pipeline(&pipes.xtrans_green);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
                cpass.set_pipeline(&pipes.xtrans_rb);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            } else {
                cpass.set_pipeline(&pipes.bayer_green);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
                cpass.set_pipeline(&pipes.bayer_rb);
                cpass.dispatch_workgroups(wg_x, wg_y, 1);
            }

            cpass.set_pipeline(&pipes.headroom);
            cpass.dispatch_workgroups(wg_x, wg_y, 1);

            cpass.set_pipeline(&pipes.to_prophoto);
            cpass.dispatch_workgroups(out_wg_x, out_wg_y, 1);
        }
        gpu.queue.submit(Some(enc.finish()));

        let stamp = format!(
            "raw:{}x{}@{:.0}K/{:.0}",
            out_w, out_h, as_shot_temp, as_shot_tint
        );
        let handle = GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: out_w,
            height: out_h,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp,
        };
        Ok((handle, native_w, native_h, as_shot_temp, as_shot_tint))
    }
}

// ============================================================================
// 6. Primary Pure-Rust `rawler 0.8.0` Decoder + Secondary Win11 WIC + Raster
// ============================================================================

pub fn clamp_dimensions_to_long_edge(width: u32, height: u32, max_long_edge: Option<u32>) -> (u32, u32) {
    let w = width.max(1);
    let h = height.max(1);
    let Some(limit) = max_long_edge else {
        return (w, h);
    };
    let limit = limit.max(1);
    let long = w.max(h);
    if long <= limit {
        return (w, h);
    }
    let scale = (limit as f64) / (long as f64);
    let nw = ((w as f64) * scale).round().max(1.0) as u32;
    let nh = ((h as f64) * scale).round().max(1.0) as u32;
    (nw, nh)
}

fn orientation_to_exif_code(ori: rawler::Orientation) -> u16 {
    match ori {
        rawler::Orientation::Normal | rawler::Orientation::Unknown => 1,
        rawler::Orientation::HorizontalFlip => 2,
        rawler::Orientation::Rotate180 => 3,
        rawler::Orientation::VerticalFlip => 4,
        rawler::Orientation::Transpose => 5,
        rawler::Orientation::Rotate90 => 6,
        rawler::Orientation::Transverse => 7,
        rawler::Orientation::Rotate270 => 8,
    }
}

/// Decodes a camera RAW file via pure-Rust `rawler 0.8.0` + `GpuRawDemosaicRunner`.
pub fn decode_rawler_to_gpu(
    gpu: &GpuContext,
    demosaic: &GpuRawDemosaicRunner,
    path: &Path,
    decode: &DecodeSettings,
    max_long_edge: Option<u32>,
) -> Result<DecodedSourceGpu, SpkError> {
    let mut raw = rawler::decode_file(path)
        .map_err(|e| SpkError::Io(format!("rawler failed to decode '{}': {e}", path.display())))?;

    let (camera_frame, orientation) = panasonic_geometry::camera_geometry(path, &raw);
    let xyz_to_cam = extract_xyz_to_cam(&raw);
    let as_shot_wb = raw.wb_coeffs;

    // Multi-channel LinearRaw / SRAW (cpp == 3 or 4)
    if raw.cpp >= 3 {
        let raw_w = raw.width as u32;
        let raw_h = raw.height as u32;
        let crop = camera_frame;
        let (cx, cy, cw, ch) = if let Some(r) = crop {
            let x = (r.p.x as u32).min(raw_w.saturating_sub(1));
            let y = (r.p.y as u32).min(raw_h.saturating_sub(1));
            let w = (r.d.w as u32).min(raw_w - x).max(1);
            let h = (r.d.h as u32).min(raw_h - y).max(1);
            (x, y, w, h)
        } else {
            (0, 0, raw_w, raw_h)
        };

        let floats = raw.data.as_f32();
        let blk_vec = raw.blacklevel.as_vec();
        let wht_vec = raw.whitelevel.as_vec();
        let (wb_norm, exp_restore, m_pro, as_shot_temp, as_shot_tint) =
            build_camera_wb_and_prophoto_matrix(&xyz_to_cam, as_shot_wb, decode);
        let exp_scale = 2.0f32.powf(decode.raw_exposure_treatment.ev_offset());
        let cpp = raw.cpp;

        let mut linear_rgb = vec![[0.0f32; 3]; (cw * ch) as usize];
        for y in 0..ch {
            for x in 0..cw {
                let base = (((cy + y) as usize) * (raw_w as usize) + ((cx + x) as usize)) * cpp;
                let mut cam = [0.0f32; 3];
                for c in 0..3 {
                    let blk = blk_vec.get(c).copied().unwrap_or_else(|| blk_vec.first().copied().unwrap_or(0.0));
                    let wht = wht_vec.get(c).copied().unwrap_or_else(|| wht_vec.first().copied().unwrap_or(65535.0));
                    let v = floats.get(base + c).copied().unwrap_or(0.0);
                    cam[c] = ((v - blk) / (wht - blk).max(1.0)).max(0.0) * wb_norm[c] * exp_restore;
                }
                let p = [
                    (m_pro[0][0] * cam[0] + m_pro[0][1] * cam[1] + m_pro[0][2] * cam[2]) * exp_scale,
                    (m_pro[1][0] * cam[0] + m_pro[1][1] * cam[1] + m_pro[1][2] * cam[2]) * exp_scale,
                    (m_pro[2][0] * cam[0] + m_pro[2][1] * cam[1] + m_pro[2][2] * cam[2]) * exp_scale,
                ];
                linear_rgb[(y * cw + x) as usize] = p;
            }
        }
        let (upright_rgb, native_w, native_h) = orient_rgb_f32(linear_rgb, cw, ch, orientation);
        let (final_rgb, out_w, out_h) = resize_rgb_f32_if_needed(upright_rgb, native_w, native_h, max_long_edge);
        let handle = upload_rgb_f32_as_rgba16f(gpu, &final_rgb, out_w, out_h, "rawler-linear-raw")?;
        return Ok(DecodedSourceGpu {
            linear_prophoto: handle,
            native_width: native_w,
            native_height: native_h,
            is_raw: true,
            as_shot_temp_k: as_shot_temp,
            as_shot_tint,
        });
    }

    // Standard single-channel CFA RAW (`cpp == 1`)
    raw.data.force_integer();
    let RawImageData::Integer(cfa_u16) = &raw.data else {
        return Err(SpkError::Io("Expected integer CFA data after force_integer".into()));
    };
    use rawler::RawImageData;

    let raw_w = raw.width as u32;
    let raw_h = raw.height as u32;
    let cfa = match &raw.photometric {
        rawler::rawimage::RawPhotometricInterpretation::Cfa(cfg) => cfg.cfa.clone(),
        _ => raw.camera.cfa.clone(),
    };
    let cfa_w = (cfa.width as u32).max(2);
    let cfa_h = (cfa.height as u32).max(2);

    let crop_rect = camera_frame;
    let (crop_x, crop_y, mut act_w, mut act_h) = if let Some(r) = crop_rect {
        let x = (r.p.x as u32).min(raw_w.saturating_sub(2));
        let y = (r.p.y as u32).min(raw_h.saturating_sub(2));
        let w = (r.d.w as u32).min(raw_w - x).max(2);
        let h = (r.d.h as u32).min(raw_h - y).max(2);
        (x, y, w, h)
    } else {
        (0, 0, raw_w, raw_h)
    };
    // Keep even dimensions for clean Bayer/X-Trans phase parity
    if act_w > 2 && (act_w & 1) == 1 {
        act_w -= 1;
    }
    if act_h > 2 && (act_h & 1) == 1 {
        act_h -= 1;
    }

    let shifted_cfa = cfa.shift(crop_x as usize, crop_y as usize);
    let mut cfa_colors = Vec::with_capacity((cfa_w * cfa_h) as usize);
    for py in 0..cfa_h as usize {
        for px in 0..cfa_w as usize {
            let c = match shifted_cfa.color_at(py, px) {
                0 => 0u8,
                2 => 2u8,
                _ => 1u8, // R=0, G/E/FujiG=1, B=2
            };
            cfa_colors.push(c);
        }
    }

    // Extract repeating black pattern & white levels
    let shifted_blk = raw.blacklevel.shift(crop_x as usize, crop_y as usize);
    let (black_per_color, bw, bh, black_pattern) = if shifted_blk.width > 1 || shifted_blk.height > 1 {
        let vals = shifted_blk.as_vec();
        ([0.0; 4], shifted_blk.width as u32, shifted_blk.height as u32, vals)
    } else {
        let vals = shifted_blk.as_vec();
        let b0 = vals.first().copied().unwrap_or(0.0);
        let per_c = if vals.len() >= 3 {
            [vals[0], vals[1], vals[2], vals.get(3).copied().unwrap_or(vals[1])]
        } else {
            [b0, b0, b0, b0]
        };
        (per_c, 0, 0, Vec::new())
    };

    let w_vec = raw.whitelevel.as_vec();
    let w0 = w_vec.first().copied().unwrap_or(65535.0);
    let white_per_color = if w_vec.len() >= 3 {
        [w_vec[0], w_vec[1], w_vec[2], w_vec.get(3).copied().unwrap_or(w_vec[1])]
    } else {
        [w0, w0, w0, w0]
    };

    let cfa_input = RawCfaInput {
        raw_width: raw_w,
        raw_height: raw_h,
        crop_x,
        crop_y,
        active_width: act_w,
        active_height: act_h,
        cfa_width: cfa_w,
        cfa_height: cfa_h,
        cfa_colors,
        cfa_u16,
        black_per_color,
        black_pattern_w: bw,
        black_pattern_h: bh,
        black_pattern,
        white_per_color,
        orientation,
        xyz_to_cam,
        as_shot_wb,
        decode: decode.clone(),
        max_long_edge,
        raw_black_pedestal: [0.0; 3],
    };

    let (handle, native_w, native_h, as_shot_temp_k, as_shot_tint) =
        demosaic.demosaic_to_prophoto(gpu, &cfa_input)?;

    Ok(DecodedSourceGpu {
        linear_prophoto: handle,
        native_width: native_w,
        native_height: native_h,
        is_raw: true,
        as_shot_temp_k,
        as_shot_tint,
    })
}

/// Secondary Windows 11 COM `IWICImagingFactory` decoder (`prefer_system_wic`, HEIC, AVIF, JXL, or fallback RAW).
/// Decodes at 16-bit RGBA (`GUID_WICPixelFormat64bppRGBA`), extracts embedded ICC via `IWICColorContext`,
/// transforms to linear `ProPhoto RGB` via `moxcms`, and uploads to `Rgba16Float` GPU texture.
pub fn decode_via_wic(
    gpu: &GpuContext,
    path: &Path,
    decode: &DecodeSettings,
    max_long_edge: Option<u32>,
    is_raw_source: bool,
) -> Result<DecodedSourceGpu, SpkError> {
    let exif_meta = ExifMetadata::read_from_path(path);
    let (rgba_u16, raw_w, raw_h, icc_bytes) = decode_wic_rgba16_cpu(path)?;

    // Convert ICC (or sRGB default) -> Linear ProPhoto RGB
    let mut rgb_f32 = convert_rgba16_icc_to_linear_prophoto(&rgba_u16, icc_bytes.as_deref())?;

    if is_raw_source {
        let ev_gain = 2.0f32.powf(decode.raw_exposure_treatment.ev_offset());
        if (ev_gain - 1.0).abs() > 1e-6 {
            rgb_f32.par_iter_mut().for_each(|px| {
                px[0] *= ev_gain;
                px[1] *= ev_gain;
                px[2] *= ev_gain;
            });
        }
    }

    // `IWICBitmapFrameDecode::CopyPixels` returns unrotated sensor/coded pixels; apply EXIF `Orientation` uprighting.
    let (upright_rgb, native_w, native_h) =
        orient_rgb_f32(rgb_f32, raw_w, raw_h, exif_meta.orientation);
    let (final_rgb, out_w, out_h) =
        resize_rgb_f32_if_needed(upright_rgb, native_w, native_h, max_long_edge);
    let stamp = format!("wic:{}x{}:{}", out_w, out_h, path.file_name().and_then(|s| s.to_str()).unwrap_or("img"));
    let handle = upload_rgb_f32_as_rgba16f(gpu, &final_rgb, out_w, out_h, &stamp)?;

    Ok(DecodedSourceGpu {
        linear_prophoto: handle,
        native_width: native_w,
        native_height: native_h,
        is_raw: is_raw_source,
        as_shot_temp_k: 5500.0,
        as_shot_tint: 0.0,
    })
}

/// Low-level Win11 COM `IWICImagingFactory` reader returning `(rgba_u16, width, height, embedded_icc)`.
pub fn decode_wic_rgba16_cpu(path: &Path) -> Result<(Vec<u16>, u32, u32, Option<Vec<u8>>), SpkError> {
    if !path.is_file() {
        return Err(SpkError::Io(format!("File does not exist: {}", path.display())));
    }
    let wide = path_to_wide_nul(path);
    unsafe {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::GENERIC_READ;
        use windows::Win32::Graphics::Imaging::{
            CLSID_WICImagingFactory, GUID_WICPixelFormat32bppRGBA, GUID_WICPixelFormat64bppRGBA,
            IWICColorContext, IWICFormatConverter, IWICImagingFactory, WICBitmapDitherTypeNone,
            WICBitmapPaletteTypeCustom, WICColorContextProfile, WICDecodeMetadataCacheOnDemand,
        };
        use windows::Win32::System::Com::{
            CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED,
        };

        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)
                .map_err(|e| SpkError::Io(format!("IWICImagingFactory init failed: {e}")))?;

        let decoder = factory
            .CreateDecoderFromFilename(
                PCWSTR(wide.as_ptr()),
                None,
                GENERIC_READ,
                WICDecodeMetadataCacheOnDemand,
            )
            .map_err(|e| {
                SpkError::Io(format!(
                    "Windows WIC has no installed codec for '{}': {e}",
                    path.display()
                ))
            })?;

        let frame = decoder
            .GetFrame(0)
            .map_err(|e| SpkError::Io(format!("WIC GetFrame(0) failed: {e}")))?;

        let mut width = 0u32;
        let mut height = 0u32;
        frame
            .GetSize(&mut width, &mut height)
            .map_err(|e| SpkError::Io(format!("WIC GetSize failed: {e}")))?;
        if width == 0 || height == 0 {
            return Err(SpkError::Io("WIC decoded zero-dimension frame".into()));
        }

        // Extract embedded ICC profile via IWICColorContext if present.
        // NOTE: WIC requires a true `NULL` pointer (NOT Rust `&mut []`'s non-null dangling pointer!)
        // when querying `cCount = 0` or `cbBuffer = 0`.
        use windows::core::Interface;
        let mut icc_bytes: Option<Vec<u8>> = None;
        let mut ctx_count = 0u32;
        if (Interface::vtable(&frame).GetColorContexts)(
            Interface::as_raw(&frame),
            0,
            std::ptr::null_mut(),
            &mut ctx_count,
        )
        .is_ok()
            && ctx_count > 0
        {
            let mut contexts: Vec<Option<IWICColorContext>> = (0..ctx_count)
                .map(|_| factory.CreateColorContext().ok())
                .collect();
            if frame.GetColorContexts(&mut contexts, &mut ctx_count).is_ok() {
                for ctx in contexts.into_iter().flatten() {
                    if ctx.GetType().ok() == Some(WICColorContextProfile) {
                        let mut cb = 0u32;
                        if (Interface::vtable(&ctx).GetProfileBytes)(
                            Interface::as_raw(&ctx),
                            0,
                            std::ptr::null_mut(),
                            &mut cb,
                        )
                        .is_ok()
                            && cb > 0
                            && cb < (16 << 20)
                        {
                            let mut buf = vec![0u8; cb as usize];
                            if ctx.GetProfileBytes(&mut buf, &mut cb).is_ok() {
                                buf.truncate(cb as usize);
                                icc_bytes = Some(buf);
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Convert to 64bppRGBA (16-bit per channel), falling back to 32bppRGBA if codec only supports 8-bit
        let converter: IWICFormatConverter = factory
            .CreateFormatConverter()
            .map_err(|e| SpkError::Io(format!("WIC CreateFormatConverter failed: {e}")))?;

        let px_len = (width as usize) * (height as usize) * 4;
        if converter
            .Initialize(
                &frame,
                &GUID_WICPixelFormat64bppRGBA,
                WICBitmapDitherTypeNone,
                None,
                0.0,
                WICBitmapPaletteTypeCustom,
            )
            .is_ok()
        {
            let stride = width
                .checked_mul(8)
                .ok_or_else(|| SpkError::Io("WIC stride overflow".into()))?;
            let mut out_u16 = vec![0u16; px_len];
            converter
                .CopyPixels(
                    std::ptr::null(),
                    stride,
                    bytemuck::cast_slice_mut(&mut out_u16),
                )
                .map_err(|e| SpkError::Io(format!("WIC 64bpp CopyPixels failed: {e}")))?;
            Ok((out_u16, width, height, icc_bytes))
        } else {
            let converter8: IWICFormatConverter = factory
                .CreateFormatConverter()
                .map_err(|e| SpkError::Io(format!("WIC CreateFormatConverter(32bpp) failed: {e}")))?;
            converter8
                .Initialize(
                    &frame,
                    &GUID_WICPixelFormat32bppRGBA,
                    WICBitmapDitherTypeNone,
                    None,
                    0.0,
                    WICBitmapPaletteTypeCustom,
                )
                .map_err(|e| SpkError::Io(format!("WIC 32bpp Initialize failed: {e}")))?;
            let stride = width
                .checked_mul(4)
                .ok_or_else(|| SpkError::Io("WIC stride overflow".into()))?;
            let mut out_u8 = vec![0u8; px_len];
            converter8
                .CopyPixels(std::ptr::null(), stride, &mut out_u8)
                .map_err(|e| SpkError::Io(format!("WIC 32bpp CopyPixels failed: {e}")))?;
            let out_u16: Vec<u16> = out_u8.into_iter().map(|v| (v as u16) * 257).collect();
            Ok((out_u16, width, height, icc_bytes))
        }
    }
}

/// Pure-Rust `image 0.25` 8/16-bit raster decoder (`TIFF, PNG, JPEG, WebP, BMP, GIF`)
/// with `img-parts`/TIFF embedded ICC extraction and `moxcms` -> linear `ProPhoto RGB` conversion.
pub fn decode_raster_to_gpu(
    gpu: &GpuContext,
    path: &Path,
    max_long_edge: Option<u32>,
) -> Result<DecodedSourceGpu, SpkError> {
    let file_bytes = std::fs::read(path)?;
    let exif_meta = ExifMetadata::read_from_path(path);
    let icc_bytes = extract_raster_icc_bytes(&file_bytes);

    let dyn_img = image::load_from_memory(&file_bytes)
        .map_err(|e| SpkError::Io(format!("Raster decode failed on '{}': {e}", path.display())))?;

    let raw_w = dyn_img.width();
    let raw_h = dyn_img.height();

    let rgb_f32 = match dyn_img {
        image::DynamicImage::ImageRgb16(buf) => {
            let mut rgba16 = Vec::with_capacity((raw_w as usize) * (raw_h as usize) * 4);
            for px in buf.pixels() {
                rgba16.extend_from_slice(&[px[0], px[1], px[2], 65535]);
            }
            convert_rgba16_icc_to_linear_prophoto(&rgba16, icc_bytes.as_deref())?
        }
        image::DynamicImage::ImageRgba16(buf) => {
            convert_rgba16_icc_to_linear_prophoto(buf.as_raw(), icc_bytes.as_deref())?
        }
        image::DynamicImage::ImageLuma16(buf) => {
            let mut rgba16 = Vec::with_capacity((raw_w as usize) * (raw_h as usize) * 4);
            for px in buf.pixels() {
                let v = px[0];
                rgba16.extend_from_slice(&[v, v, v, 65535]);
            }
            convert_rgba16_icc_to_linear_prophoto(&rgba16, icc_bytes.as_deref())?
        }
        image::DynamicImage::ImageLumaA16(buf) => {
            let mut rgba16 = Vec::with_capacity((raw_w as usize) * (raw_h as usize) * 4);
            for px in buf.pixels() {
                let v = px[0];
                rgba16.extend_from_slice(&[v, v, v, px[1]]);
            }
            convert_rgba16_icc_to_linear_prophoto(&rgba16, icc_bytes.as_deref())?
        }
        other => {
            let rgb8 = other.to_rgb8();
            convert_rgb8_icc_to_linear_prophoto(rgb8.as_raw(), icc_bytes.as_deref())?
        }
    };

    let (upright_rgb, native_w, native_h) = orient_rgb_f32(rgb_f32, raw_w, raw_h, exif_meta.orientation);
    let (final_rgb, out_w, out_h) =
        resize_rgb_f32_if_needed(upright_rgb, native_w, native_h, max_long_edge);
    let stamp = format!("raster:{}x{}:{}", out_w, out_h, path.file_name().and_then(|s| s.to_str()).unwrap_or("img"));
    let handle = upload_rgb_f32_as_rgba16f(gpu, &final_rgb, out_w, out_h, &stamp)?;

    Ok(DecodedSourceGpu {
        linear_prophoto: handle,
        native_width: native_w,
        native_height: native_h,
        is_raw: false,
        as_shot_temp_k: 5500.0,
        as_shot_tint: 0.0,
    })
}

/// Extracts embedded ICC profile bytes from JPEG, PNG, WebP (`img-parts`), or TIFF (`0x8773`).
pub fn extract_raster_icc_bytes(file_bytes: &[u8]) -> Option<Vec<u8>> {
    if let Ok(Some(dyn_img)) = DynImage::from_bytes(img_parts::Bytes::copy_from_slice(file_bytes)) {
        if let Some(icc) = dyn_img.icc_profile() {
            if !icc.is_empty() {
                return Some(icc.to_vec());
            }
        }
    }
    // Check TIFF IFD0 tag 0x8773 (InterColorProfile)
    extract_tiff_icc_tag(file_bytes)
}

fn extract_tiff_icc_tag(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 8 {
        return None;
    }
    let le = match &data[0..4] {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b: [u8; 2] = data.get(o..o + 2)?.try_into().ok()?;
        Some(if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b: [u8; 4] = data.get(o..o + 4)?.try_into().ok()?;
        Some(if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
    };
    let ifd0 = u32_at(4)? as usize;
    let count = u16_at(ifd0)? as usize;
    if count > 4096 {
        return None;
    }
    for i in 0..count {
        let entry = ifd0 + 2 + i * 12;
        let tag = u16_at(entry)?;
        if tag == 0x8773 {
            let byte_count = u32_at(entry + 4)? as usize;
            let offset = if byte_count <= 4 {
                entry + 8
            } else {
                u32_at(entry + 8)? as usize
            };
            if byte_count > 0 && offset.saturating_add(byte_count) <= data.len() {
                return Some(data[offset..offset + byte_count].to_vec());
            }
        }
    }
    None
}

fn linear_prophoto_moxcms_profile() -> Option<moxcms::ColorProfile> {
    if let Ok(loc) = AssetLocator::discover() {
        let p = loc
            .upstream_data_dir()
            .join("icc")
            .join("ellelstone")
            .join("LargeRGB-elle-V4-g10.icc");
        if let Ok(bytes) = std::fs::read(&p) {
            if let Ok(prof) = moxcms::ColorProfile::new_from_slice(&bytes) {
                return Some(prof);
            }
        }
    }
    None
}

#[inline]
fn romm_prophoto_decode(v: f32) -> f32 {
    if v <= 0.0 {
        0.0
    } else if v < 16.0 / 512.0 {
        v / 16.0
    } else {
        v.powf(1.8)
    }
}

/// Transforms 8-bit RGB buffer via `moxcms` from embedded ICC (or sRGB) into linear `ProPhoto RGB`.
pub fn convert_rgb8_icc_to_linear_prophoto(
    rgb8: &[u8],
    icc_bytes: Option<&[u8]>,
) -> Result<Vec<[f32; 3]>, SpkError> {
    let px_count = rgb8.len() / 3;
    let src_prof = icc_bytes
        .and_then(|b| moxcms::ColorProfile::new_from_slice(b).ok())
        .unwrap_or_else(moxcms::ColorProfile::new_srgb);

    let mut src_f32 = vec![0.0f32; px_count * 3];
    for (dst, &src) in src_f32.iter_mut().zip(rgb8.iter()) {
        *dst = (src as f32) * (1.0 / 255.0);
    }
    transform_f32_rgb_to_linear_prophoto(&src_prof, &src_f32)
}

/// Transforms 16-bit RGBA buffer via `moxcms` from embedded ICC (or sRGB) into linear `ProPhoto RGB`.
pub fn convert_rgba16_icc_to_linear_prophoto(
    rgba16: &[u16],
    icc_bytes: Option<&[u8]>,
) -> Result<Vec<[f32; 3]>, SpkError> {
    let px_count = rgba16.len() / 4;
    let src_prof = icc_bytes
        .and_then(|b| moxcms::ColorProfile::new_from_slice(b).ok())
        .unwrap_or_else(moxcms::ColorProfile::new_srgb);

    let mut src_f32 = vec![0.0f32; px_count * 3];
    for i in 0..px_count {
        src_f32[i * 3] = (rgba16[i * 4] as f32) * (1.0 / 65535.0);
        src_f32[i * 3 + 1] = (rgba16[i * 4 + 1] as f32) * (1.0 / 65535.0);
        src_f32[i * 3 + 2] = (rgba16[i * 4 + 2] as f32) * (1.0 / 65535.0);
    }
    transform_f32_rgb_to_linear_prophoto(&src_prof, &src_f32)
}

fn transform_f32_rgb_to_linear_prophoto(
    src_prof: &moxcms::ColorProfile,
    src_rgb_f32: &[f32],
) -> Result<Vec<[f32; 3]>, SpkError> {
    let px_count = src_rgb_f32.len() / 3;
    let mut dst_flat = vec![0.0f32; px_count * 3];

    if let Some(lin_prophoto) = linear_prophoto_moxcms_profile() {
        let xform = src_prof
            .create_transform_f32(
                moxcms::Layout::Rgb,
                &lin_prophoto,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions::default(),
            )
            .map_err(|e| SpkError::Io(format!("moxcms ICC->LinearProPhoto transform failed: {e:?}")))?;
        xform
            .transform(src_rgb_f32, &mut dst_flat)
            .map_err(|e| SpkError::Io(format!("moxcms transform execution failed: {e:?}")))?;
        let mut out = Vec::with_capacity(px_count);
        for chunk in dst_flat.chunks_exact(3) {
            out.push([chunk[0], chunk[1], chunk[2]]);
        }
        Ok(out)
    } else {
        let romm = moxcms::ColorProfile::new_pro_photo_rgb();
        let xform = src_prof
            .create_transform_f32(
                moxcms::Layout::Rgb,
                &romm,
                moxcms::Layout::Rgb,
                moxcms::TransformOptions::default(),
            )
            .map_err(|e| SpkError::Io(format!("moxcms ICC->ROMM transform failed: {e:?}")))?;
        xform
            .transform(src_rgb_f32, &mut dst_flat)
            .map_err(|e| SpkError::Io(format!("moxcms transform execution failed: {e:?}")))?;
        let mut out = Vec::with_capacity(px_count);
        for chunk in dst_flat.chunks_exact(3) {
            out.push([
                romm_prophoto_decode(chunk[0]),
                romm_prophoto_decode(chunk[1]),
                romm_prophoto_decode(chunk[2]),
            ]);
        }
        Ok(out)
    }
}

fn orient_rgb_f32(
    src: Vec<[f32; 3]>,
    width: u32,
    height: u32,
    orientation: u16,
) -> (Vec<[f32; 3]>, u32, u32) {
    if orientation <= 1 || orientation > 8 || width == 0 || height == 0 {
        return (src, width, height);
    }
    let transposed = (5..=8).contains(&orientation);
    let out_w = if transposed { height } else { width };
    let out_h = if transposed { width } else { height };
    let mut out = vec![[0.0f32; 3]; (out_w * out_h) as usize];
    let wm1 = width - 1;
    let hm1 = height - 1;
    for oy in 0..out_h {
        for ox in 0..out_w {
            let (sx, sy) = match orientation {
                2 => (wm1 - ox, oy),
                3 => (wm1 - ox, hm1 - oy),
                4 => (ox, hm1 - oy),
                5 => (oy, ox),
                6 => (oy, hm1 - ox),
                7 => (wm1 - oy, hm1 - ox),
                8 => (wm1 - oy, ox),
                _ => (ox, oy),
            };
            out[(oy * out_w + ox) as usize] = src[(sy * width + sx) as usize];
        }
    }
    (out, out_w, out_h)
}

pub(crate) fn resize_rgb_f32_if_needed(
    src: Vec<[f32; 3]>,
    width: u32,
    height: u32,
    max_long_edge: Option<u32>,
) -> (Vec<[f32; 3]>, u32, u32) {
    let (out_w, out_h) = clamp_dimensions_to_long_edge(width, height, max_long_edge);
    if out_w == width && out_h == height {
        return (src, width, height);
    }
    // Box-footprint area downsample in linear light (energy conserving & anti-aliased)
    let mut out = vec![[0.0f32; 3]; (out_w * out_h) as usize];
    out.par_chunks_mut(out_w as usize)
        .enumerate()
        .for_each(|(oy, row)| {
            let sy0 = (oy as f32) * (height as f32) / (out_h as f32);
            let sy1 = ((oy + 1) as f32) * (height as f32) / (out_h as f32);
            let iy0 = sy0.floor() as u32;
            let iy1 = (sy1.ceil() as u32).min(height);
            for (ox, slot) in row.iter_mut().enumerate() {
                let sx0 = (ox as f32) * (width as f32) / (out_w as f32);
                let sx1 = ((ox + 1) as f32) * (width as f32) / (out_w as f32);
                let ix0 = sx0.floor() as u32;
                let ix1 = (sx1.ceil() as u32).min(width);
                let mut acc = [0.0f32; 3];
                let mut wt = 0.0f32;
                for sy in iy0..iy1 {
                    let wy = ((sy + 1) as f32).min(sy1) - (sy as f32).max(sy0);
                    for sx in ix0..ix1 {
                        let wx = ((sx + 1) as f32).min(sx1) - (sx as f32).max(sx0);
                        let w = (wx * wy).max(1e-6);
                        let p = src[(sy * width + sx) as usize];
                        acc[0] += p[0] * w;
                        acc[1] += p[1] * w;
                        acc[2] += p[2] * w;
                        wt += w;
                    }
                }
                let inv = 1.0 / wt.max(1e-6);
                *slot = [acc[0] * inv, acc[1] * inv, acc[2] * inv];
            }
        });
    (out, out_w, out_h)
}

pub fn upload_rgb_f32_as_rgba16f(
    gpu: &GpuContext,
    rgb: &[[f32; 3]],
    width: u32,
    height: u32,
    stamp: impl Into<String>,
) -> Result<GpuImageHandle, SpkError> {
    let mut half_rgba = vec![0u16; (width as usize) * (height as usize) * 4];
    half_rgba
        .par_chunks_exact_mut(4)
        .zip(rgb.par_iter())
        .for_each(|(dst, px)| {
            dst[0] = f16::from_f32(px[0]).to_bits();
            dst[1] = f16::from_f32(px[1]).to_bits();
            dst[2] = f16::from_f32(px[2]).to_bits();
            dst[3] = f16::ONE.to_bits();
        });
    upload_rgba16f_bytes(gpu, bytemuck::cast_slice(&half_rgba), width, height, stamp)
}

pub fn upload_rgba16f_bytes(
    gpu: &GpuContext,
    rgba16f_bytes: &[u8],
    width: u32,
    height: u32,
    stamp: impl Into<String>,
) -> Result<GpuImageHandle, SpkError> {
    let expected = (width as usize) * (height as usize) * 8;
    if rgba16f_bytes.len() != expected {
        return Err(SpkError::InvalidParam(format!(
            "upload_rgba16f_bytes length {} != {}x{}x8",
            rgba16f_bytes.len(),
            width,
            height
        )));
    }
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spk-io-rgba16f"),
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
        rgba16f_bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 8),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Ok(GpuImageHandle::from_texture(
        tex,
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        stamp,
    ))
}

/// Reads back an `Rgba16Float` `GpuImageHandle` to tightly packed little-endian `u16` (`4 * width * height`)
/// handling `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (`256 B`) row padding automatically.
pub fn readback_rgba16f_bytes(gpu: &GpuContext, img: &GpuImageHandle) -> Result<Vec<u8>, SpkError> {
    if img.format != wgpu::TextureFormat::Rgba16Float {
        return Err(SpkError::InvalidParam(format!(
            "Expected Rgba16Float texture, got {:?}",
            img.format
        )));
    }
    let unpadded_bpr = img.width * 8;
    let padded_bpr = (unpadded_bpr + 255) & !255;
    let total_size = (padded_bpr as u64) * (img.height as u64);

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spk-io-rgba16f-readback"),
        size: total_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("spk-io-readback-enc"),
    });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &img.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(img.height),
            },
        },
        wgpu::Extent3d {
            width: img.width,
            height: img.height,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(Some(enc.finish()));

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()
        .map_err(|e| SpkError::Gpu(format!("Readback recv error: {e}")))?
        .map_err(|e| SpkError::Gpu(format!("Readback map_async error: {e}")))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| SpkError::Gpu(format!("get_mapped_range error: {e}")))?;
    let mut out = Vec::with_capacity((unpadded_bpr as usize) * (img.height as usize));
    for row in 0..img.height as usize {
        let start = row * (padded_bpr as usize);
        out.extend_from_slice(&mapped[start..start + (unpadded_bpr as usize)]);
    }
    drop(mapped);
    readback.unmap();
    Ok(out)
}

/// Top-level dual-engine decode orchestrator with `RawProxy` caching and `.lcp` / embedded lens warp.
pub fn decode_request_to_gpu(
    gpu: &GpuContext,
    demosaic: &GpuRawDemosaicRunner,
    lens_runner: &crate::lcp::GpuLensWarpRunner,
    lcp_registry: &Mutex<HashMap<String, crate::lcp::LcpDocument>>,
    proxy_cache: Option<&RawProxyCache>,
    req: &DecodeRequest,
) -> Result<DecodedSourceGpu, SpkError> {
    let ext = req
        .path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_raw = is_raw_extension(&ext);
    let is_wic_only = is_wic_native_extension(&ext);

    // Check `"SPKRAWP1"` RawProxy cache when decoding a RAW at a bounded preview resolution
    let proxy = if is_raw {
        proxy_cache.zip(req.max_long_edge).map(|(cache, edge)| {
            (cache, RawProxyCache::proxy_file_name(&req.path, &req.decode, edge, req.prefer_system_wic))
        })
    } else {
        None
    };
    if let Some((cache, proxy_name)) = &proxy {
        if let Some((hdr, bytes)) = cache.read_proxy(proxy_name) {
            let handle = upload_rgba16f_bytes(
                gpu,
                &bytes,
                hdr.width,
                hdr.height,
                format!("proxy:{proxy_name}"),
            )?;
            return Ok(DecodedSourceGpu {
                linear_prophoto: handle,
                native_width: hdr.native_width,
                native_height: hdr.native_height,
                is_raw: true,
                as_shot_temp_k: hdr.as_shot_temperature,
                as_shot_tint: hdr.as_shot_tint,
            });
        }
    }

    let mut decoded = if is_raw {
        if req.prefer_system_wic {
            decode_via_wic(gpu, &req.path, &req.decode, req.max_long_edge, true)
                .or_else(|_| decode_rawler_to_gpu(gpu, demosaic, &req.path, &req.decode, req.max_long_edge))?
        } else {
            match decode_rawler_to_gpu(gpu, demosaic, &req.path, &req.decode, req.max_long_edge) {
                Ok(d) => d,
                Err(rawler_err) => {
                    decode_via_wic(gpu, &req.path, &req.decode, req.max_long_edge, true)
                        .map_err(|_| rawler_err)?
                }
            }
        }
    } else if req.prefer_system_wic || is_wic_only {
        match decode_via_wic(gpu, &req.path, &req.decode, req.max_long_edge, false) {
            Ok(d) => d,
            Err(wic_err) if !is_wic_only => {
                decode_raster_to_gpu(gpu, &req.path, req.max_long_edge).map_err(|_| wic_err)?
            }
            Err(wic_err) => return Err(wic_err),
        }
    } else {
        match decode_raster_to_gpu(gpu, &req.path, req.max_long_edge) {
            Ok(d) => d,
            Err(raster_err) => {
                decode_via_wic(gpu, &req.path, &req.decode, req.max_long_edge, false)
                    .map_err(|_| raster_err)?
            }
        }
    };

    // Apply pre-film Lens Correction (`lens_profile_warp.wgsl`) when active
    if req.decode.lens_correction {
        let exif = ExifMetadata::read_from_path(&req.path);
        let target = crate::lcp::LcpTarget {
            width: decoded.native_width as f64,
            height: decoded.native_height as f64,
            sensor_factor: match (exif.focal_length_35mm, exif.focal_length_mm) {
                (Some(eq), Some(fl)) if eq > 0.0 && fl > 0.0 => Some(eq / fl),
                _ => None,
            },
            focal_mm: exif.focal_length_mm,
            focus_distance_m: None,
            aperture_f: exif.aperture_f,
        };
        let resolved = crate::lcp::resolve_lens_profile_for_decode_with_exif(
            &req.path,
            &req.decode,
            &target,
            is_raw,
            Some(&exif),
            &lcp_registry.lock(),
        );
        if let Some(profile) = resolved {
            if profile.corrects() {
                decoded.linear_prophoto = lens_runner.apply_profile(
                    gpu,
                    &decoded.linear_prophoto,
                    &profile,
                    &req.decode,
                )?;
            }
        }
    }

    // Persist RawProxy when decoding RAW at bounded preview resolution
    if let Some((cache, proxy_name)) = &proxy {
        if let Ok(bytes) = readback_rgba16f_bytes(gpu, &decoded.linear_prophoto) {
            let hdr = RawProxyHeader {
                width: decoded.linear_prophoto.width,
                height: decoded.linear_prophoto.height,
                native_width: decoded.native_width,
                native_height: decoded.native_height,
                how: format!(
                    "RAW {:?} [wb={:.0}/{:.0}]",
                    req.decode.raw_exposure_treatment,
                    decoded.as_shot_temp_k,
                    decoded.as_shot_tint
                ),
                as_shot_temperature: decoded.as_shot_temp_k,
                as_shot_tint: decoded.as_shot_tint,
            };
            let _ = cache.write_proxy(proxy_name, &hdr, &bytes);
        }
    }

    Ok(decoded)
}

#[cfg(test)]
mod source_revision_tests {
    use super::*;

    #[test]
    fn raw_proxy_and_preview_identity_track_only_active_controls_and_source_revision() {
        let temp = tempfile::tempdir().unwrap();
        let source = temp.path().join("synthetic.dng");
        std::fs::write(&source, b"revision one").unwrap();
        let mut settings = DecodeSettings::default();
        settings.white_balance = WhiteBalancePreset::Custom;
        settings.temperature_as_shot = true;
        settings.tint_as_shot = true;
        settings.lens_correction = false;
        let key = |d: &DecodeSettings| RawProxyCache::proxy_file_name(&source, d, 1600, false);
        let initial = key(&settings);
        settings.tint += 0.01;
        settings.temperature_k += 100.0;
        settings.distortion_amount -= 10.0;
        assert_eq!(initial, key(&settings));
        settings.tint_as_shot = false;
        let old_active = key(&settings);
        settings.tint += 0.01;
        assert_ne!(old_active, key(&settings));
        settings.lens_correction = true;
        settings.lens_profile = Some(spk_contracts::model::LensProfileChoice {
            id: "synthetic-multi-lens".into(), name: "Lens A".into(), make: None,
        });
        let first_lens = key(&settings);
        settings.lens_profile.as_mut().unwrap().name = "Lens B".into();
        assert_ne!(first_lens, key(&settings));
        let before_replacement = key(&settings);
        std::fs::write(&source, b"replacement with new dimensions").unwrap();
        assert_ne!(before_replacement, key(&settings));
    }

    #[test]
    fn upright_rgb_reuses_pixels_and_rotations_remain_correct() {
        let tagged = |start: u32| (start..start + 6).map(|n| [n as f32; 3]).collect::<Vec<_>>();
        let src = tagged(0);
        let ptr = src.as_ptr();
        let (out, w, h) = orient_rgb_f32(src, 3, 2, 1);
        assert_eq!((w, h, out.as_ptr()), (3, 2, ptr));
        let (out, w, h) = orient_rgb_f32(out, 3, 2, 6);
        assert_eq!((w, h), (2, 3));
        assert_eq!(out.iter().map(|p| p[0] as u32).collect::<Vec<_>>(), [3, 0, 4, 1, 5, 2]);
    }
}
