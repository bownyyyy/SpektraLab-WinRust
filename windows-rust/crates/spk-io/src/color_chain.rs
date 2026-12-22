//! GPU `OutputTransform` (`spk_output_transform_tex`, `spk_output_transform_f16`, `spk_output_transform_u8`),
//! exact CAM16-UCS `OutputTransformSetup` (`colour.cpp`, `cam16.cpp`, `cam16_bake.hpp`),
//! `GamutProof` soft-proofing (preserving watermark HDR hold notes, zero false-color overlay),
//! and `CineonView` (`65^3` `DIView-Cineon-to-ProPhoto.cube.zst` via `ruzstd` into float32 3D texture).

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use rayon::prelude::*;
use wgpu::CommandEncoder;

use spk_contracts::blob::SpkrBlob;
use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::WatermarkPlacement;
use spk_contracts::traits::{ColorSpaceTarget, OutputTransformSetup};
use spk_contracts::{AssetLocator, SpkError};

use crate::raw_decode::{mat3_inv, mat3_mul, mat3_vec, xy_to_xyz};

const OUTPUT_TRANSFORM_WGSL: &str = include_str!("shaders/output_transform.wgsl");
const CINEON_VIEW_WGSL: &str = include_str!("shaders/cineon_view.wgsl");

pub const CAM16_LA: f64 = 64.0;
pub const CAM16_YB: f64 = 20.0;
pub const CAM16_F: f64 = 1.0;
pub const CAM16_C: f64 = 0.69;
pub const CAM16_NC: f64 = 1.0;
pub const CMAX_NL: usize = 64;
pub const CMAX_NH: usize = 720;
pub const CMAX_N_BISECT: usize = 18;

const M16_FORWARD: [[f64; 3]; 3] = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

// ============================================================================
// 1. `ColourSpaceRegistry` & Exact `OutputTransformSetup` (`colour.cpp` + `cam16.cpp`)
// ============================================================================

#[derive(Clone, Debug)]
struct ColourspaceDef {
    whitepoint: [f64; 2],
    rgb_to_xyz: [[f64; 3]; 3],
    xyz_to_rgb: [[f64; 3]; 3],
}

#[derive(Clone, Debug)]
struct Cam16CachedSetup {
    n: f64,
    f_l: f64,
    n_bb: f64,
    n_cb: f64,
    z: f64,
    a_w: f64,
    c: f64,
    n_c: f64,
    d_rgb: [f64; 3],
    m_to_xyz: [[f64; 3]; 3],
    m_to_rgb: [[f64; 3]; 3],
    white_jp: f64,
    l_grid: Vec<f64>,
    h_grid: Vec<f64>,
    cmax_f32: Vec<f32>,
}

pub fn cctf_mode_for(cs: &str) -> Option<u32> {
    match cs {
        "sRGB" | "Display P3" => Some(0),
        "ProPhoto RGB" => Some(1),
        "Adobe RGB (1998)" => Some(2),
        "ITU-R BT.709" | "ITU-R BT.2020" => Some(3),
        "ACEScg" | "ACES2065-1" => Some(4),
        _ => None,
    }
}

#[inline]
fn spow_f64(v: f64, p: f64) -> f64 {
    let s = if v < 0.0 {
        -1.0
    } else if v > 0.0 {
        1.0
    } else {
        0.0
    };
    s * v.abs().powf(p)
}

#[inline]
fn allclose2(a: [f64; 2], b: [f64; 2]) -> bool {
    (0..2).all(|i| (a[i] - b[i]).abs() <= 1e-8 + 1e-5 * b[i].abs())
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h = (h ^ (b as u64)).wrapping_mul(1099511628211);
    }
    h
}

/// Colour space and CAM16-UCS cusp table cache initialized from `spektralab_constants.bin.zst`
/// and `assets/spektralab/luts/cam16/*.cam16`.
pub struct ColourSetupCache {
    colourspaces: HashMap<String, ColourspaceDef>,
    cats: HashMap<String, [[f64; 3]; 3]>,
    cam16_dir: Option<std::path::PathBuf>,
    cam16_cache: Mutex<HashMap<String, Arc<Cam16CachedSetup>>>,
    setup_cache: Mutex<HashMap<(String, String, bool), OutputTransformSetup>>,
}

impl std::fmt::Debug for ColourSetupCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColourSetupCache")
            .field("colourspaces", &self.colourspaces.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl ColourSetupCache {
    pub fn load_default() -> Result<Self, SpkError> {
        let loc = AssetLocator::discover()?;
        Self::from_locator(&loc)
    }

    pub fn from_locator(loc: &AssetLocator) -> Result<Self, SpkError> {
        let assets = loc.spektralab_assets_dir();
        let blob = SpkrBlob::open_file(&assets.join("spektralab_constants.bin.zst"))?;
        Self::from_blob(&blob, Some(assets.join("luts").join("cam16")))
    }

    pub fn from_blob(blob: &SpkrBlob, cam16_dir: Option<std::path::PathBuf>) -> Result<Self, SpkError> {
        let mut colourspaces: HashMap<String, ColourspaceDef> = HashMap::new();
        let mut cats: HashMap<String, [[f64; 3]; 3]> = HashMap::new();

        for entry in blob.entries() {
            let key = &entry.name;
            if let Some(cat_name) = key.strip_prefix("colour/cat/") {
                let (v, _, _) = blob.get_f64(key)?;
                if v.len() == 9 {
                    cats.insert(
                        cat_name.to_owned(),
                        [
                            [v[0], v[1], v[2]],
                            [v[3], v[4], v[5]],
                            [v[6], v[7], v[8]],
                        ],
                    );
                }
            } else if let Some(rest) = key.strip_prefix("colour/cs/") {
                if let Some((cs_name, field)) = rest.rsplit_once('/') {
                    let (v, _, _) = blob.get_f64(key)?;
                    let cs = colourspaces.entry(cs_name.to_owned()).or_insert_with(|| ColourspaceDef {
                        whitepoint: [0.0, 0.0],
                        rgb_to_xyz: [[0.0; 3]; 3],
                        xyz_to_rgb: [[0.0; 3]; 3],
                    });
                    match field {
                        "whitepoint" if v.len() >= 2 => {
                            cs.whitepoint = [v[0], v[1]];
                        }
                        "matrix_RGB_to_XYZ" if v.len() == 9 => {
                            cs.rgb_to_xyz = [
                                [v[0], v[1], v[2]],
                                [v[3], v[4], v[5]],
                                [v[6], v[7], v[8]],
                            ];
                        }
                        "matrix_XYZ_to_RGB" if v.len() == 9 => {
                            cs.xyz_to_rgb = [
                                [v[0], v[1], v[2]],
                                [v[3], v[4], v[5]],
                                [v[6], v[7], v[8]],
                            ];
                        }
                        _ => {}
                    }
                }
            }
        }

        if colourspaces.is_empty() || cats.is_empty() {
            return Err(SpkError::Asset(
                "SPKR blob carries no colourspaces or chromatic adaptation matrices".into(),
            ));
        }

        Ok(Self {
            colourspaces,
            cats,
            cam16_dir,
            cam16_cache: Mutex::new(HashMap::new()),
            setup_cache: Mutex::new(HashMap::new()),
        })
    }

    fn matrix_chromatic_adaptation(
        &self,
        xy_src: [f64; 2],
        xy_dst: [f64; 2],
        cat_name: &str,
    ) -> Result<[[f64; 3]; 3], SpkError> {
        let m = self
            .cats
            .get(cat_name)
            .ok_or_else(|| SpkError::Asset(format!("Missing CAT matrix '{cat_name}'")))?;
        let m_inv = mat3_inv(m)
            .ok_or_else(|| SpkError::Asset(format!("Singular CAT matrix '{cat_name}'")))?;
        let ws = mat3_vec(m, xy_to_xyz(xy_src));
        let wt = mat3_vec(m, xy_to_xyz(xy_dst));
        let diag = [
            [wt[0] / ws[0], 0.0, 0.0],
            [0.0, wt[1] / ws[1], 0.0],
            [0.0, 0.0, wt[2] / ws[2]],
        ];
        Ok(mat3_mul(&m_inv, &mat3_mul(&diag, m)))
    }

    fn matrix_rgb_to_rgb(
        &self,
        src_name: &str,
        dst_name: &str,
        cat_name: &str,
    ) -> Result<[[f64; 3]; 3], SpkError> {
        let src = self
            .colourspaces
            .get(src_name)
            .ok_or_else(|| SpkError::InvalidParam(format!("Unknown source colourspace '{src_name}'")))?;
        let dst = self
            .colourspaces
            .get(dst_name)
            .ok_or_else(|| SpkError::InvalidParam(format!("Unknown target colourspace '{dst_name}'")))?;
        if src.whitepoint[1] == 0.0 || dst.whitepoint[1] == 0.0 {
            return Err(SpkError::Asset("Colourspace missing whitepoint".into()));
        }
        let mut out = src.rgb_to_xyz;
        if !cat_name.is_empty() && !allclose2(src.whitepoint, dst.whitepoint) {
            let adapt = self.matrix_chromatic_adaptation(src.whitepoint, dst.whitepoint, cat_name)?;
            out = mat3_mul(&adapt, &out);
        }
        Ok(mat3_mul(&dst.xyz_to_rgb, &out))
    }

    fn cam16_for(&self, dst_name: &str) -> Result<Arc<Cam16CachedSetup>, SpkError> {
        if let Some(hit) = self.cam16_cache.lock().get(dst_name) {
            return Ok(Arc::clone(hit));
        }

        let space = self
            .colourspaces
            .get(dst_name)
            .ok_or_else(|| SpkError::InvalidParam(format!("Unknown target colourspace '{dst_name}'")))?;
        let xyz_w_norm = xy_to_xyz(space.whitepoint);
        let xyz_w = [xyz_w_norm[0] * 100.0, xyz_w_norm[1] * 100.0, xyz_w_norm[2] * 100.0];
        let y_w = xyz_w[1];

        let n = CAM16_YB / y_w;
        let k = 1.0 / (5.0 * CAM16_LA + 1.0);
        let k4 = k * k * k * k;
        let f_l = 0.2 * k4 * (5.0 * CAM16_LA) + 0.1 * (1.0 - k4) * (1.0 - k4) * (5.0 * CAM16_LA).cbrt();
        let n_bb = 0.725 * (1.0 / n).powf(0.2);
        let n_cb = n_bb;
        let z = 1.48 + n.sqrt();
        let d_adapt = (CAM16_F * (1.0 - (1.0 / 3.6) * ((-CAM16_LA - 42.0) / 92.0).exp())).clamp(0.0, 1.0);

        let rgb_w = mat3_vec(&M16_FORWARD, xyz_w);
        let mut d_rgb = [1.0; 3];
        let mut rgb_aw = [0.0; 3];
        for i in 0..3 {
            d_rgb[i] = d_adapt * y_w / rgb_w[i] + 1.0 - d_adapt;
            let rgb_wc = d_rgb[i] * rgb_w[i];
            let f = (f_l * rgb_wc.abs() / 100.0).powf(0.42);
            let sign = if rgb_wc < 0.0 {
                -1.0
            } else if rgb_wc > 0.0 {
                1.0
            } else {
                0.0
            };
            rgb_aw[i] = 400.0 * sign * f / (27.13 + f) + 0.1;
        }
        let a_w = (2.0 * rgb_aw[0] + rgb_aw[1] + rgb_aw[2] / 20.0 - 0.305) * n_bb;

        // Forward XYZ -> J' for whitepoint
        let a_white = (2.0 * rgb_aw[0] + rgb_aw[1] + rgb_aw[2] / 20.0 - 0.305) * n_bb;
        let j_white = 100.0 * spow_f64(a_white / a_w, CAM16_C * z);
        let white_jp = 1.7 * j_white / (1.0 + 0.007 * j_white);

        let m_to_xyz = space.rgb_to_xyz;
        let m_to_rgb = space.xyz_to_rgb;

        let l_grid: Vec<f64> = (0..CMAX_NL)
            .map(|i| 1.0 + (110.0 - 1.0) * (i as f64) / ((CMAX_NL - 1) as f64))
            .collect();
        let h_grid: Vec<f64> = (0..CMAX_NH)
            .map(|i| -std::f64::consts::PI + 2.0 * std::f64::consts::PI * (i as f64) / (CMAX_NH as f64))
            .collect();

        let mut setup = Cam16CachedSetup {
            n,
            f_l,
            n_bb,
            n_cb,
            z,
            a_w,
            c: CAM16_C,
            n_c: CAM16_NC,
            d_rgb,
            m_to_xyz,
            m_to_rgb,
            white_jp,
            l_grid,
            h_grid,
            cmax_f32: Vec::new(),
        };

        // Try loading pre-baked `SPKCAM16BAKE` `.cam16` table from `assets/spektralab/luts/cam16/`
        if let Some(dir) = &self.cam16_dir {
            if let Some(baked) = try_read_cam16_bake(dir, dst_name, &setup) {
                setup.cmax_f32 = baked;
            }
        }

        // Fallback: parallel 18-step CAM16 inverse bisection (`cam16.cpp:235-261`)
        if setup.cmax_f32.len() != CMAX_NL * CMAX_NH {
            let m16_inv = mat3_inv(&M16_FORWARD).unwrap();
            let fl_quarter = setup.f_l.powf(0.25);
            let e_c = (1.64 - 0.29f64.powf(setup.n)).powf(0.73);

            let rows: Vec<Vec<f32>> = (0..CMAX_NL)
                .into_par_iter()
                .map(|li| {
                    let l_val = setup.l_grid[li];
                    let j_val = l_val / (1.7 - 0.007 * l_val);
                    let a_val = setup.a_w * spow_f64(j_val / 100.0, 1.0 / (setup.c * setup.z));
                    let sq = (j_val.abs() / 100.0).sqrt();
                    let mut row_out = vec![0.0f32; CMAX_NH];
                    for hi_idx in 0..CMAX_NH {
                        let hue = setup.h_grid[hi_idx];
                        let (sh, ch) = hue.sin_cos();
                        let mut lo = 0.0f64;
                        let mut hi = 150.0f64;
                        for _ in 0..CMAX_N_BISECT {
                            let mid = 0.5 * (lo + hi);
                            let xyz = cam16_inverse_hoisted(
                                &setup,
                                &m16_inv,
                                [l_val, mid * ch, mid * sh],
                                fl_quarter,
                                e_c,
                                a_val,
                                sq,
                            );
                            let rgb = mat3_vec(&setup.m_to_rgb, xyz);
                            let in_gamut = rgb[0] >= -1e-6
                                && rgb[0] <= 1.0 + 1e-6
                                && rgb[1] >= -1e-6
                                && rgb[1] <= 1.0 + 1e-6
                                && rgb[2] >= -1e-6
                                && rgb[2] <= 1.0 + 1e-6;
                            if in_gamut {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        row_out[hi_idx] = lo as f32;
                    }
                    row_out
                })
                .collect();
            setup.cmax_f32 = rows.into_iter().flatten().collect();
        }

        let arc = Arc::new(setup);
        self.cam16_cache
            .lock()
            .insert(dst_name.to_owned(), Arc::clone(&arc));
        Ok(arc)
    }

    /// Computes [`OutputTransformSetup`] matching `engine.cpp::spk_output_transform` byte for byte.
    pub fn output_transform_setup(
        &self,
        src_space: &str,
        dst_space: &str,
        lightness_active: bool,
    ) -> Result<OutputTransformSetup, SpkError> {
        let cache_key = (src_space.to_owned(), dst_space.to_owned(), lightness_active);
        if let Some(hit) = self.setup_cache.lock().get(&cache_key) {
            return Ok(hit.clone());
        }

        let src_cctf = cctf_mode_for(src_space)
            .ok_or_else(|| SpkError::InvalidParam(format!("No CCTF baked for '{src_space}'")))?;
        let dst_cctf = cctf_mode_for(dst_space)
            .ok_or_else(|| SpkError::InvalidParam(format!("No CCTF baked for '{dst_space}'")))?;

        let mat = self.matrix_rgb_to_rgb(src_space, dst_space, "CAT02")?;
        let cam16 = self.cam16_for(dst_space)?;

        let flatten3 = |m: &[[f64; 3]; 3]| -> [f32; 9] {
            [
                m[0][0] as f32, m[0][1] as f32, m[0][2] as f32,
                m[1][0] as f32, m[1][1] as f32, m[1][2] as f32,
                m[2][0] as f32, m[2][1] as f32, m[2][2] as f32,
            ]
        };

        let knee = [0.0f64, 1.0, 6.0];
        let lc = if lightness_active {
            [0.7f64, 1.0, 2.2]
        } else {
            [0.0f64, 1.0, 1.0]
        };

        let cam16_k: [f32; 22] = [
            cam16.f_l as f32,
            cam16.n_bb as f32,
            cam16.n_cb as f32,
            cam16.n as f32,
            cam16.z as f32,
            cam16.a_w as f32,
            cam16.c as f32,
            cam16.n_c as f32,
            cam16.l_grid[0] as f32,
            (*cam16.l_grid.last().unwrap()) as f32,
            cam16.h_grid[0] as f32,
            (cam16.h_grid[1] - cam16.h_grid[0]) as f32,
            knee[0] as f32,
            knee[1] as f32,
            knee[2] as f32,
            lc[0] as f32,
            lc[1] as f32,
            lc[2] as f32,
            cam16.white_jp as f32,
            cam16.d_rgb[0] as f32,
            cam16.d_rgb[1] as f32,
            cam16.d_rgb[2] as f32,
        ];

        let out = OutputTransformSetup {
            matrix_3x3: flatten3(&mat),
            cam16_m2x: flatten3(&cam16.m_to_xyz),
            cam16_m2r: flatten3(&cam16.m_to_rgb),
            cam16_k,
            source_cctf_mode: src_cctf,
            target_cctf_mode: dst_cctf,
            cam16_active: true,
            cam16_lightness: lightness_active,
            cmax_rows: CMAX_NL as u32,
            cmax_cols: CMAX_NH as u32,
            cmax_table: cam16.cmax_f32.clone(),
        };
        self.setup_cache.lock().insert(cache_key, out.clone());
        Ok(out)
    }
}

fn try_read_cam16_bake(dir: &Path, cs: &str, setup: &Cam16CachedSetup) -> Option<Vec<f32>> {
    let file_name = format!("{:016x}.cam16", fnv1a_64(cs.as_bytes()));
    let data = std::fs::read(dir.join(file_name)).ok()?;

    // Build expected prefix (`cam16_bake.hpp:27-45`)
    let mut prefix = Vec::with_capacity(7000);
    prefix.extend_from_slice(b"SPKCAM16BAKE");
    prefix.extend_from_slice(&1u64.to_le_bytes());
    prefix.extend_from_slice(&(cs.len() as u64).to_le_bytes());
    prefix.extend_from_slice(cs.as_bytes());
    for v in [
        setup.n,
        setup.f_l,
        setup.n_bb,
        setup.n_cb,
        setup.z,
        setup.a_w,
        setup.c,
        setup.n_c,
        setup.white_jp,
        CAM16_LA,
        CAM16_YB,
        CAM16_F,
        CAM16_C,
        CAM16_NC,
        150.0,
        1e-6,
    ] {
        prefix.extend_from_slice(&v.to_le_bytes());
    }
    for v in setup.d_rgb {
        prefix.extend_from_slice(&v.to_le_bytes());
    }
    for row in &setup.m_to_xyz {
        for &v in row {
            prefix.extend_from_slice(&v.to_le_bytes());
        }
    }
    for row in &setup.m_to_rgb {
        for &v in row {
            prefix.extend_from_slice(&v.to_le_bytes());
        }
    }
    prefix.extend_from_slice(&(CMAX_NL as u64).to_le_bytes());
    prefix.extend_from_slice(&(CMAX_NH as u64).to_le_bytes());
    prefix.extend_from_slice(&(CMAX_N_BISECT as u64).to_le_bytes());
    for &v in &setup.l_grid {
        prefix.extend_from_slice(&v.to_le_bytes());
    }
    for &v in &setup.h_grid {
        prefix.extend_from_slice(&v.to_le_bytes());
    }

    let table_count = CMAX_NL * CMAX_NH;
    let table_bytes_len = table_count * 8;
    if data.len() != prefix.len() + 8 + table_bytes_len {
        return None;
    }
    let chk_start = prefix.len();
    let tbl_start = chk_start + 8;
    // Allow minor cross-compiler ulp drift in header doubles while strictly verifying magic, cs, and table FNV-1a checksum!
    if &data[..28 + cs.len()] != &prefix[..28 + cs.len()] {
        return None;
    }
    let stored_checksum = u64::from_le_bytes(data[chk_start..tbl_start].try_into().ok()?);
    let table_slice = &data[tbl_start..];
    if fnv1a_64(table_slice) != stored_checksum {
        return None;
    }

    let mut out = Vec::with_capacity(table_count);
    for chunk in table_slice.chunks_exact(8) {
        let v = f64::from_le_bytes(chunk.try_into().ok()?);
        if !v.is_finite() || !(0.0..=150.0).contains(&v) {
            return None;
        }
        out.push(v as f32);
    }
    Some(out)
}

fn cam16_inverse_hoisted(
    st: &Cam16CachedSetup,
    m16_inv: &[[f64; 3]; 3],
    jab: [f64; 3],
    fl_quarter: f64,
    e_c: f64,
    a_ach: f64,
    sq: f64,
) -> [f64; 3] {
    let mp = jab[1].hypot(jab[2]);
    let h = jab[2].atan2(jab[1]);
    let m = ((mp * 0.0228).exp() - 1.0) / 0.0228;
    let c = m / fl_quarter;
    let t = if sq > 0.0 && c > 0.0 {
        (c / (sq * e_c)).powf(1.0 / 0.9)
    } else {
        0.0
    };
    let e_t = 0.25 * ((h + 2.0).cos() + 3.8);
    let (sa, ca) = h.sin_cos();
    let p2 = a_ach / st.n_bb + 0.305;
    let p3 = 21.0 / 20.0;
    let (a2, b2) = if t == 0.0 {
        (0.0, 0.0)
    } else {
        let p1 = ((50000.0 / 13.0) * st.n_c * st.n_cb * e_t) / t;
        if sa.abs() >= ca.abs() {
            let p4 = p1 / sa;
            let b = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p4 + (2.0 + p3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
            (b * (ca / sa), b)
        } else {
            let p5 = p1 / ca;
            let a = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p5 + (2.0 + p3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * (sa / ca));
            (a, a * (sa / ca))
        }
    };
    let rgb_a = [
        (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0,
        (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0,
        (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0,
    ];
    let mut rgb_c = [0.0; 3];
    for i in 0..3 {
        let vm = rgb_a[i] - 0.1;
        let sign = if vm < 0.0 {
            -1.0
        } else if vm > 0.0 {
            1.0
        } else {
            0.0
        };
        // Unguarded in CPU C_max bisection (`cam16.cpp:192`)
        let base = (27.13 * vm.abs()) / (400.0 - vm.abs());
        rgb_c[i] = (100.0 / st.f_l) * sign * spow_f64(base, 1.0 / 0.42) / st.d_rgb[i];
    }
    let xyz = mat3_vec(m16_inv, rgb_c);
    [xyz[0] / 100.0, xyz[1] / 100.0, xyz[2] / 100.0]
}

// ============================================================================
// 2. GPU `OutputTransformer` (`OutputTransform.swift`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct OutputTransformGpuUniforms {
    matrix: [f32; 9],
    cam16_m2x: [f32; 9],
    cam16_m2r: [f32; 9],
    cam16_k: [f32; 22],
    source_cctf_mode: u32,
    target_cctf_mode: u32,
    cam16_active: u32,
    cam16_lightness: u32,
    cmax_nl: u32,
    cmax_nh: u32,
    width: u32,
    height: u32,
}

struct CompiledOutputTransform {
    bgl: wgpu::BindGroupLayout,
    pipe_tex: wgpu::ComputePipeline,
    pipe_f16: wgpu::ComputePipeline,
    pipe_u8: wgpu::ComputePipeline,
    dummy_tex: wgpu::Texture,
    dummy_buf: wgpu::Buffer,
}

#[derive(Default)]
pub struct OutputTransformer {
    compiled: Mutex<Option<(usize, Arc<CompiledOutputTransform>)>>,
}

impl std::fmt::Debug for OutputTransformer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputTransformer").finish()
    }
}

impl OutputTransformer {
    pub fn new() -> Self {
        Self::default()
    }

    fn pipelines(&self, gpu: &GpuContext) -> Arc<CompiledOutputTransform> {
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.compiled.lock();
        if let Some((k, p)) = guard.as_ref() {
            if *k == dev_key {
                return Arc::clone(p);
            }
        }

        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-io-output-transform-wgsl"),
            source: wgpu::ShaderSource::Wgsl(OUTPUT_TRANSFORM_WGSL.into()),
        });

        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-io-output-transform-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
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
            ],
        });

        let pl = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("spk-io-output-transform-pl"),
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

        let dummy_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-ot-dummy-tex"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });
        let dummy_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-ot-dummy-buf"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let c = Arc::new(CompiledOutputTransform {
            pipe_tex: make_cp("spk_output_transform_tex"),
            pipe_f16: make_cp("spk_output_transform_f16"),
            pipe_u8: make_cp("spk_output_transform_u8"),
            bgl,
            dummy_tex,
            dummy_buf,
        });
        *guard = Some((dev_key, Arc::clone(&c)));
        c
    }

    fn make_uniform_and_cmax_buffers(
        gpu: &GpuContext,
        setup: &OutputTransformSetup,
        width: u32,
        height: u32,
    ) -> Result<(wgpu::Buffer, wgpu::Buffer), SpkError> {
        let expected_cmax = (setup.cmax_rows as usize) * (setup.cmax_cols as usize);
        let cmax_slice: &[f32] = if setup.cam16_active {
            if setup.cmax_table.len() != expected_cmax || expected_cmax == 0 {
                return Err(SpkError::InvalidParam(format!(
                    "OutputTransformSetup cmax_table len {} != {}x{}",
                    setup.cmax_table.len(),
                    setup.cmax_rows,
                    setup.cmax_cols
                )));
            }
            &setup.cmax_table
        } else {
            &[1.0f32; 4]
        };

        let u = OutputTransformGpuUniforms {
            matrix: setup.matrix_3x3,
            cam16_m2x: setup.cam16_m2x,
            cam16_m2r: setup.cam16_m2r,
            cam16_k: setup.cam16_k,
            source_cctf_mode: setup.source_cctf_mode,
            target_cctf_mode: setup.target_cctf_mode,
            cam16_active: u32::from(setup.cam16_active),
            cam16_lightness: u32::from(setup.cam16_lightness),
            cmax_nl: setup.cmax_rows.max(2),
            cmax_nh: setup.cmax_cols.max(2),
            width,
            height,
        };

        let u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-ot-uniforms"),
            size: std::mem::size_of::<OutputTransformGpuUniforms>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&u));

        let cmax_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-ot-cmax"),
            size: (cmax_slice.len() * 4).max(16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&cmax_buf, 0, bytemuck::cast_slice(cmax_slice));

        Ok((u_buf, cmax_buf))
    }

    /// Zero-copy GPU texture output transform recorded directly onto `enc`.
    pub fn encode_to_texture(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        src: &GpuImageHandle,
        setup: &OutputTransformSetup,
        stamp_suffix: &str,
    ) -> Result<GpuImageHandle, SpkError> {
        if src.width == 0 || src.height == 0 {
            return Err(SpkError::InvalidParam("Empty image in OutputTransformer".into()));
        }
        let pipes = self.pipelines(gpu);
        let (u_buf, cmax_buf) = Self::make_uniform_and_cmax_buffers(gpu, setup, src.width, src.height)?;

        let dst_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-output-transformed"),
            size: wgpu::Extent3d {
                width: src.width,
                height: src.height,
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
        let dst_view = dst_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-io-ot-tex-bg"),
            layout: &pipes.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cmax_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pipes.dummy_buf.as_entire_binding(),
                },
            ],
        });

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk_output_transform_tex"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pipes.pipe_tex);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }

        Ok(GpuImageHandle {
            texture: Arc::new(dst_tex),
            view: Arc::new(dst_view),
            width: src.width,
            height: src.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}->{}", src.stamp, stamp_suffix),
        })
    }

    /// Executes `spk_output_transform_f16` on the GPU and returns tightly packed 16-bit RGBA `[u16; W*H*4]`.
    pub fn transform_to_u16_rgba(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        setup: &OutputTransformSetup,
    ) -> Result<Vec<u16>, SpkError> {
        let bytes = self.run_packed_buffer_kernel(gpu, src, setup, true)?;
        Ok(bytemuck::cast_slice(&bytes).to_vec())
    }

    /// Executes `spk_output_transform_u8` on the GPU and returns tightly packed 8-bit RGBA `[u8; W*H*4]`.
    pub fn transform_to_u8_rgba(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        setup: &OutputTransformSetup,
    ) -> Result<Vec<u8>, SpkError> {
        self.run_packed_buffer_kernel(gpu, src, setup, false)
    }

    fn run_packed_buffer_kernel(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        setup: &OutputTransformSetup,
        sixteen_bit: bool,
    ) -> Result<Vec<u8>, SpkError> {
        if src.width == 0 || src.height == 0 {
            return Err(SpkError::InvalidParam("Empty image in OutputTransformer".into()));
        }
        let pipes = self.pipelines(gpu);
        let (u_buf, cmax_buf) = Self::make_uniform_and_cmax_buffers(gpu, setup, src.width, src.height)?;

        let bpp = if sixteen_bit { 8u64 } else { 4u64 };
        let byte_len = (src.width as u64) * (src.height as u64) * bpp;

        let storage_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-ot-packed-out"),
            size: byte_len,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-ot-packed-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let dummy_view = pipes.dummy_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-io-ot-packed-bg"),
            layout: &pipes.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cmax_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&dummy_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: storage_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-ot-packed-enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(if sixteen_bit {
                    "spk_output_transform_f16"
                } else {
                    "spk_output_transform_u8"
                }),
                timestamp_writes: None,
            });
            cpass.set_pipeline(if sixteen_bit {
                &pipes.pipe_f16
            } else {
                &pipes.pipe_u8
            });
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&storage_buf, 0, &readback_buf, 0, byte_len);
        gpu.queue.submit(Some(enc.finish()));

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = gpu.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()
            .map_err(|e| SpkError::Gpu(format!("OutputTransform map recv failed: {e}")))?
            .map_err(|e| SpkError::Gpu(format!("OutputTransform map_async failed: {e}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|e| SpkError::Gpu(format!("OutputTransform get_mapped_range failed: {e}")))?;
        let out = mapped.to_vec();
        drop(mapped);
        readback_buf.unmap();
        Ok(out)
    }
}

// ============================================================================
// 3. `GamutProof` Soft-Proofing (`GamutProof.swift`: zero false-color, carries marks)
// ============================================================================

/// Watermark HDR hold note attached to a picture (`WatermarkComposite.noted` / `GamutProof.carryingMarks`).
#[derive(Clone, Debug, PartialEq)]
pub struct WatermarkHoldNote {
    pub marks: Vec<WatermarkPlacement>,
    pub frame_width: u32,
    pub frame_height: u32,
}

/// Soft-proofing service (`GamutProof.swift`): proofs a canvas picture (`Display P3` -> `sRGB` /
/// `Adobe RGB (1998)`, or `Adobe RGB (1998)` -> `Display P3`) using `OutputTransformer` with
/// `lightness_compression = false`, LRU-caching the last `12` proofed handles and carrying over
/// [`WatermarkHoldNote`]s so white `Full` watermarks stay held at SDR white under HDR.
pub struct GamutProof {
    pub const_keep_count: usize,
    kept: Mutex<VecDeque<(String, ColorSpaceTarget, ColorSpaceTarget, GpuImageHandle)>>,
    watermark_notes: Mutex<HashMap<String, WatermarkHoldNote>>,
}

impl std::fmt::Debug for GamutProof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GamutProof")
            .field("kept_count", &self.kept.lock().len())
            .finish()
    }
}

impl Default for GamutProof {
    fn default() -> Self {
        Self::new()
    }
}

impl GamutProof {
    pub const KEEP_COUNT: usize = 12;

    pub fn new() -> Self {
        Self {
            const_keep_count: Self::KEEP_COUNT,
            kept: Mutex::new(VecDeque::with_capacity(Self::KEEP_COUNT + 1)),
            watermark_notes: Mutex::new(HashMap::new()),
        }
    }

    pub fn note_watermarks(&self, image_stamp: &str, note: WatermarkHoldNote) {
        self.watermark_notes
            .lock()
            .insert(image_stamp.to_owned(), note);
    }

    pub fn noted_watermarks(&self, image_stamp: &str) -> Option<WatermarkHoldNote> {
        self.watermark_notes.lock().get(image_stamp).cloned()
    }

    pub fn clear_cache(&self) {
        self.kept.lock().clear();
    }

    pub fn kept_count(&self) -> usize {
        self.kept.lock().len()
    }

    /// Soft-proofs a `Display P3` canvas image through `proof_gamut` (`sRGB` or `Adobe RGB (1998)`)
    /// and back into `Display P3` (`Display P3 -> ProofSpace (CAM16, lightness=false) -> Display P3`)
    /// so downstream Display P3 grading/canvas passes see true soft-proofed colorimetry with zero false gamma shift.
    pub fn proof_canvas(
        &self,
        gpu: &GpuContext,
        transformer: &OutputTransformer,
        setups: &ColourSetupCache,
        p3_image: &GpuImageHandle,
        proof_gamut: Option<ColorSpaceTarget>,
    ) -> Result<GpuImageHandle, SpkError> {
        let Some(target) = proof_gamut else {
            return Ok(p3_image.clone());
        };
        if !matches!(target, ColorSpaceTarget::SRgb | ColorSpaceTarget::AdobeRgb1998) {
            return Ok(p3_image.clone());
        }
        let cache_src_key = format!("canvas_rt:{}", p3_image.stamp);
        if let Some((_, _, _, hit)) = self.kept.lock().iter().find(|(s, sp, dp, _)| {
            s == &cache_src_key && *sp == ColorSpaceTarget::DisplayP3 && *dp == target
        }) {
            let cloned = hit.clone();
            self.carry_marks(&p3_image.stamp, &cloned.stamp);
            return Ok(cloned);
        }

        let setup_into = setups.output_transform_setup(
            ColorSpaceTarget::DisplayP3.engine_name(),
            target.engine_name(),
            false,
        )?;
        let mut setup_back = setups.output_transform_setup(
            target.engine_name(),
            ColorSpaceTarget::DisplayP3.engine_name(),
            false,
        )?;
        if target == ColorSpaceTarget::SRgb {
            // `sRGB` lies strictly inside `Display P3`; map compressed `[0, 1]` sRGB back into
            // Display P3 via exact linear 3x3 + sRGB OETF without applying a second CAM16 knee.
            setup_back.cam16_active = false;
        }

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-gamut-proof-canvas-enc"),
        });
        let in_proof = transformer.encode_to_texture(
            gpu,
            &mut enc,
            p3_image,
            &setup_into,
            &format!("proof_into:{}", target.engine_name()),
        )?;
        let made = transformer.encode_to_texture(
            gpu,
            &mut enc,
            &in_proof,
            &setup_back,
            "p3_back",
        )?;
        gpu.queue.submit(Some(enc.finish()));

        // Carry watermark HDR hold note from `p3_image` to round-tripped `made` (`GamutProof.swift:83-89`)
        self.carry_marks(&p3_image.stamp, &made.stamp);

        let mut kept = self.kept.lock();
        kept.push_front((
            cache_src_key,
            ColorSpaceTarget::DisplayP3,
            target,
            made.clone(),
        ));
        while kept.len() > self.const_keep_count {
            kept.pop_back();
        }
        Ok(made)
    }

    /// Soft-proofs between any two colour spaces (`Display P3 -> sRGB`, `Display P3 -> Adobe RGB (1998)`,
    /// `Adobe RGB (1998) -> Display P3`, etc.) with `lightness_compression = false` and zero false-color overlay.
    pub fn proof_between(
        &self,
        gpu: &GpuContext,
        transformer: &OutputTransformer,
        setups: &ColourSetupCache,
        src: &GpuImageHandle,
        src_space: ColorSpaceTarget,
        dst_space: ColorSpaceTarget,
    ) -> Result<GpuImageHandle, SpkError> {
        if src_space == dst_space {
            return Ok(src.clone());
        }
        if let Some((_, _, _, hit)) = self
            .kept
            .lock()
            .iter()
            .find(|(s, sp, dp, _)| s == &src.stamp && *sp == src_space && *dp == dst_space)
        {
            let cloned = hit.clone();
            self.carry_marks(&src.stamp, &cloned.stamp);
            return Ok(cloned);
        }

        let setup = setups.output_transform_setup(
            src_space.engine_name(),
            dst_space.engine_name(),
            false,
        )?;
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-gamut-proof-enc"),
        });
        let made = transformer.encode_to_texture(
            gpu,
            &mut enc,
            src,
            &setup,
            &format!("proof:{}", dst_space.engine_name()),
        )?;
        gpu.queue.submit(Some(enc.finish()));

        // Carry watermark HDR hold note from `src` to `made` (`GamutProof.swift:83-89`)
        self.carry_marks(&src.stamp, &made.stamp);

        let mut kept = self.kept.lock();
        kept.push_front((src.stamp.clone(), src_space, dst_space, made.clone()));
        while kept.len() > self.const_keep_count {
            kept.pop_back();
        }
        Ok(made)
    }

    fn carry_marks(&self, from_stamp: &str, to_stamp: &str) {
        if from_stamp == to_stamp {
            return;
        }
        let mut notes = self.watermark_notes.lock();
        if let Some(note) = notes.get(from_stamp).cloned() {
            notes.insert(to_stamp.to_owned(), note);
        }
    }
}

// ============================================================================
// 4. `CineonView` (`65^3` `DIView-Cineon-to-ProPhoto.cube.zst` -> float32 3D Texture)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CineonViewUniforms {
    width: u32,
    height: u32,
    lut_size: u32,
    _pad: u32,
}

struct CompiledCineonView {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    lut_tex: wgpu::Texture,
    lut_view: wgpu::TextureView,
    lut_size: u32,
}

pub struct CineonView {
    lut_size: u32,
    lut_rgba_f32: Vec<f32>,
    compiled: Mutex<Option<(usize, Arc<CompiledCineonView>)>>,
}

impl std::fmt::Debug for CineonView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CineonView")
            .field("lut_size", &self.lut_size)
            .finish()
    }
}

impl CineonView {
    /// Loads and decompresses `assets/spektralab/luts/di/DIView-Cineon-to-ProPhoto.cube.zst` via `ruzstd`.
    pub fn load_default() -> Result<Self, SpkError> {
        let loc = AssetLocator::discover()?;
        Self::load_from_file(
            &loc.spektralab_assets_dir()
                .join("luts")
                .join("di")
                .join("DIView-Cineon-to-ProPhoto.cube.zst"),
        )
    }

    pub fn load_from_file(path: &Path) -> Result<Self, SpkError> {
        let raw_bytes = std::fs::read(path)
            .map_err(|e| SpkError::Asset(format!("Cannot read Cineon LUT '{}': {e}", path.display())))?;
        let text = if path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("zst"))
            || (raw_bytes.len() >= 4 && raw_bytes[0..4] == [0x28, 0xB5, 0x2F, 0xFD])
        {
            let mut cursor = std::io::Cursor::new(&raw_bytes);
            let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut cursor)
                .map_err(|e| SpkError::Asset(format!("Cineon LUT zstd init failed: {e}")))?;
            let mut decompressed = Vec::with_capacity(8_000_000);
            dec.read_to_end(&mut decompressed)
                .map_err(|e| SpkError::Asset(format!("Cineon LUT zstd decode failed: {e}")))?;
            String::from_utf8(decompressed)
                .map_err(|e| SpkError::Asset(format!("Cineon LUT invalid UTF-8: {e}")))?
        } else {
            String::from_utf8(raw_bytes)
                .map_err(|e| SpkError::Asset(format!("Cineon LUT invalid UTF-8: {e}")))?
        };
        Self::from_cube_text(&text)
    }

    /// Exact `.cube` parser (`CineonView.swift:102-122`).
    pub fn from_cube_text(text: &str) -> Result<Self, SpkError> {
        let (size, rgb) = parse_cube_3d(text)?;
        let count = (size as usize).pow(3);
        let mut rgba = Vec::with_capacity(count * 4);
        for chunk in rgb.chunks_exact(3) {
            rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 1.0]);
        }
        Ok(Self {
            lut_size: size,
            lut_rgba_f32: rgba,
            compiled: Mutex::new(None),
        })
    }

    pub fn lut_size(&self) -> u32 {
        self.lut_size
    }

    fn ensure_compiled(&self, gpu: &GpuContext) -> Arc<CompiledCineonView> {
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.compiled.lock();
        if let Some((k, c)) = guard.as_ref() {
            if *k == dev_key {
                return Arc::clone(c);
            }
        }

        let n = self.lut_size;
        let lut_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-cineon-3d-lut-f32"),
            size: wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &lut_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&self.lut_rgba_f32),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(n * 16),
                rows_per_image: Some(n),
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: n,
            },
        );
        let lut_view = lut_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-io-cineon-view-wgsl"),
            source: wgpu::ShaderSource::Wgsl(CINEON_VIEW_WGSL.into()),
        });

        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-io-cineon-view-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D3,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("spk-io-cineon-view-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk_cineon_view"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("spk_cineon_view"),
            compilation_options: Default::default(),
            cache: None,
        });

        let c = Arc::new(CompiledCineonView {
            bgl,
            pipeline,
            lut_tex,
            lut_view,
            lut_size: n,
        });
        *guard = Some((dev_key, Arc::clone(&c)));
        c
    }

    pub fn encode_view(
        &self,
        gpu: &GpuContext,
        enc: &mut CommandEncoder,
        di_cineon: &GpuImageHandle,
    ) -> Result<GpuImageHandle, SpkError> {
        if di_cineon.width == 0 || di_cineon.height == 0 {
            return Ok(di_cineon.clone());
        }
        let comp = self.ensure_compiled(gpu);

        let uniforms = CineonViewUniforms {
            width: di_cineon.width,
            height: di_cineon.height,
            lut_size: comp.lut_size,
            _pad: 0,
        };
        let u_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-cineon-uniforms"),
            size: std::mem::size_of::<CineonViewUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&u_buf, 0, bytemuck::bytes_of(&uniforms));

        let dst_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-cineon-prophoto"),
            size: wgpu::Extent3d {
                width: di_cineon.width,
                height: di_cineon.height,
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
        let dst_view = dst_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-io-cineon-bg"),
            layout: &comp.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&di_cineon.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&comp.lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
            ],
        });

        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk_cineon_view"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(di_cineon.width.div_ceil(16), di_cineon.height.div_ceil(16), 1);
        }

        let _ = &comp.lut_tex;
        Ok(GpuImageHandle {
            texture: Arc::new(dst_tex),
            view: Arc::new(dst_view),
            width: di_cineon.width,
            height: di_cineon.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}|cineon_view", di_cineon.stamp),
        })
    }

    pub fn apply_view(
        &self,
        gpu: &GpuContext,
        di_cineon: &GpuImageHandle,
    ) -> Result<GpuImageHandle, SpkError> {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-cineon-apply-enc"),
        });
        let out = self.encode_view(gpu, &mut enc, di_cineon)?;
        gpu.queue.submit(Some(enc.finish()));
        Ok(out)
    }
}

pub fn parse_cube_3d(text: &str) -> Result<(u32, Vec<f32>), SpkError> {
    let mut n = 0u32;
    let mut values = Vec::new();
    for line in text.lines() {
        let t = line.trim();
        let Some(first) = t.chars().next() else { continue };
        if first == '#' {
            continue;
        }
        if t.starts_with("LUT_3D_SIZE") {
            n = t
                .split_whitespace()
                .last()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            if n >= 2 && n <= 256 {
                values.reserve((n as usize).pow(3) * 3);
            }
            continue;
        }
        if !(first.is_ascii_digit() || first == '-' || first == '.' || first == '+') {
            continue;
        }
        let mut parts = t.split_whitespace();
        if let (Some(a), Some(b), Some(c), None) = (parts.next(), parts.next(), parts.next(), parts.next()) {
            if let (Ok(fa), Ok(fb), Ok(fc)) = (a.parse::<f32>(), b.parse::<f32>(), c.parse::<f32>()) {
                values.push(fa);
                values.push(fb);
                values.push(fc);
            }
        }
    }
    let expected = (n as usize).pow(3) * 3;
    if n < 2 || values.len() != expected {
        return Err(SpkError::Asset(format!(
            "Malformed 3D .cube LUT ({} entries for grid size {})",
            values.len() / 3,
            n
        )));
    }
    Ok((n, values))
}
