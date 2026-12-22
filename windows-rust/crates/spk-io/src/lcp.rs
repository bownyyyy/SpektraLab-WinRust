//! Streaming Adobe `.lcp` XMP/RDF XML parser (`quick-xml`), embedded RAW lens reader
//! (`LensProfileReader.swift`: Sony ARW `0x7037`, Olympus/OM `0x2040`, DNG `OpcodeList3`),
//! focal/distance/aperture interpolation (`LCPReader.swift`), and GPU `lens_profile_warp.wgsl`
//! compute runner (`distortion_amount 0..100`, `vignette_amount 0..100`, `chromatic_aberration_enabled`,
//! `hide_distorted_areas` auto-bound zoom).

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::DecodeSettings;
use spk_contracts::SpkError;

const LENS_WARP_WGSL: &str = include_str!("shaders/lens_profile_warp.wgsl");

/// Full-frame 35mm sensor diagonal in millimetres (`LCP.fullFrameDiagonal = 43.2666`).
pub const FULL_FRAME_DIAGONAL_MM: f64 = 43.2666;
pub const LENS_LUT_WIDTH: usize = 1024;
pub const LENS_LUT_END_RADIUS: f64 = 1.6;

// ============================================================================
// 1. Unified Radial + Tangential `LensProfile` (`LensProfile.swift`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LensProfileSource {
    SonyEmbedded,
    OlympusEmbedded,
    DngOpcodes,
    LcpFile,
}

/// Monotone cubic (Fritsch–Carlson) radial curve sampled at strictly increasing radii (`LensProfile.Radial`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RadialCurve {
    pub radii: Vec<f64>,
    pub values: Vec<f64>,
}

impl RadialCurve {
    pub fn new(radii: Vec<f64>, values: Vec<f64>) -> Option<Self> {
        if radii.len() < 2 || radii.len() != values.len() {
            return None;
        }
        if !radii.iter().all(|v| v.is_finite()) || !values.iter().all(|v| v.is_finite()) {
            return None;
        }
        for w in radii.windows(2) {
            if w[1] <= w[0] {
                return None;
            }
        }
        Some(Self { radii, values })
    }

    pub fn sampled(count: usize, end: f64, mut f: impl FnMut(f64) -> f64) -> Self {
        let n = count.max(2);
        let radii: Vec<f64> = (0..n).map(|i| end * (i as f64) / ((n - 1) as f64)).collect();
        let values: Vec<f64> = radii.iter().map(|&r| f(r)).collect();
        Self { radii, values }
    }

    fn tangents(&self) -> Vec<f64> {
        let n = self.radii.len();
        if n < 2 {
            return vec![0.0; n];
        }
        let mut d = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            let dx = (self.radii[i + 1] - self.radii[i]).max(1e-12);
            d[i] = (self.values[i + 1] - self.values[i]) / dx;
        }
        let mut m = vec![0.0; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..(n - 1) {
            m[i] = if d[i - 1] * d[i] <= 0.0 {
                0.0
            } else {
                0.5 * (d[i - 1] + d[i])
            };
        }
        for i in 0..(n - 1) {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
            }
        }
        for i in 0..(n - 1) {
            if d[i] != 0.0 {
                let a = m[i] / d[i];
                let b = m[i + 1] / d[i];
                let s = a * a + b * b;
                if s > 9.0 {
                    let k = 3.0 / s.sqrt();
                    m[i] = k * a * d[i];
                    m[i + 1] = k * b * d[i];
                }
            }
        }
        m
    }

    /// Evaluates Fritsch–Carlson monotone cubic spline; extrapolates linearly using endpoint tangents.
    pub fn at(&self, r: f64) -> f64 {
        let n = self.radii.len();
        if n == 0 {
            return 1.0;
        }
        if n == 1 {
            return self.values[0];
        }
        let m = self.tangents();
        if r <= self.radii[0] {
            return self.values[0] + m[0] * (r - self.radii[0]);
        }
        if r >= self.radii[n - 1] {
            return self.values[n - 1] + m[n - 1] * (r - self.radii[n - 1]);
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.radii[mid] <= r {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let h = (self.radii[hi] - self.radii[lo]).max(1e-12);
        let t = (r - self.radii[lo]) / h;
        let t2 = t * t;
        let t3 = t2 * t;
        (2.0 * t3 - 3.0 * t2 + 1.0) * self.values[lo]
            + (t3 - 2.0 * t2 + t) * h * m[lo]
            + (-2.0 * t3 + 3.0 * t2) * self.values[hi]
            + (t3 - t2) * h * m[hi]
    }
}

/// Complete resolved lens profile for a frame (`LensProfile.swift` + Adobe tangential `k4, k5`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LensProfile {
    pub source: LensProfileSource,
    /// Principal point in normalized `[0, 1]` top-left image coordinates (`(0.5, 0.5)` = centered).
    pub centre: [f64; 2],
    pub distortion: Option<RadialCurve>,
    pub vignetting: Option<RadialCurve>,
    pub red_scale: Option<RadialCurve>,
    pub blue_scale: Option<RadialCurve>,
    /// Optional tangential distortion parameters `(k4, k5)` and focal scale `s = norm * halfDiag / f_mm`.
    pub tangential_k4_k5: [f64; 2],
    pub focal_norm_scale: f64,
}

impl Default for LensProfile {
    fn default() -> Self {
        Self {
            source: LensProfileSource::LcpFile,
            centre: [0.5, 0.5],
            distortion: None,
            vignetting: None,
            red_scale: None,
            blue_scale: None,
            tangential_k4_k5: [0.0, 0.0],
            focal_norm_scale: 1.0,
        }
    }
}

impl LensProfile {
    pub fn corrects(&self) -> bool {
        self.distortion.is_some()
            || self.vignetting.is_some()
            || self.red_scale.is_some()
            || self.blue_scale.is_some()
            || self.tangential_k4_k5[0].abs() > 1e-9
            || self.tangential_k4_k5[1].abs() > 1e-9
    }

    /// Evaluates `(dg, cr, cb, gain)` at normalized corrected radius `r`, with `distortion_share` (`0..1`),
    /// `vignette_share` (`0..1`), and `ca_share` (`0..1`).
    pub fn evaluate(
        &self,
        r: f64,
        distortion_share: f64,
        vignette_share: f64,
        ca_share: f64,
    ) -> (f64, f64, f64, f64) {
        let raw_d = self.distortion.as_ref().map(|c| c.at(r)).unwrap_or(1.0);
        let d = 1.0 + distortion_share * (raw_d - 1.0);
        let cr = 1.0
            + ca_share
                * (self.red_scale.as_ref().map(|c| c.at(r)).unwrap_or(1.0) - 1.0);
        let cb = 1.0
            + ca_share
                * (self.blue_scale.as_ref().map(|c| c.at(r)).unwrap_or(1.0) - 1.0);
        let gain = self
            .vignetting
            .as_ref()
            .map(|v| v.at(r * d).max(1e-3).powf(vignette_share))
            .unwrap_or(1.0);
        (d, cr, cb, gain)
    }

    /// Builds the `1024`-entry GPU lookup table `[D(r), CR(r), CB(r), log2(G(r))]` over `0..=1.6`.
    pub fn bake_gpu_table(
        &self,
        distortion_share: f64,
        vignette_share: f64,
        ca_share: f64,
    ) -> Vec<[f32; 4]> {
        let mut table = Vec::with_capacity(LENS_LUT_WIDTH);
        for i in 0..LENS_LUT_WIDTH {
            let r = LENS_LUT_END_RADIUS * (i as f64) / ((LENS_LUT_WIDTH - 1) as f64);
            let (dg, cr, cb, _) = self.evaluate(r, distortion_share, 0.0, ca_share);
            let gain_at_rho = self
                .vignetting
                .as_ref()
                .map(|v| v.at(r).max(1e-3).powf(vignette_share))
                .unwrap_or(1.0);
            table.push([dg as f32, cr as f32, cb as f32, gain_at_rho.log2() as f32]);
        }
        table
    }

    /// Computes the exact auto-bound zoom (`>= 1.0`) that hides empty distorted corners (`LensProfile.hideZoom`).
    pub fn hide_zoom(
        &self,
        width: f64,
        height: f64,
        distortion_share: f64,
        ca_share: f64,
    ) -> f64 {
        if width <= 1.0 || height <= 1.0 {
            return 1.0;
        }
        let cx = self.centre[0] * width;
        let cy = self.centre[1] * height;
        let norm = [(0.0, 0.0), (width, 0.0), (0.0, height), (width, height)]
            .into_iter()
            .map(|(px, py)| ((cx - px).powi(2) + (cy - py).powi(2)).sqrt())
            .fold(1.0f64, f64::max);

        let table = self.bake_gpu_table(distortion_share, 0.0, ca_share);
        let k4 = self.tangential_k4_k5[0] * distortion_share;
        let k5 = self.tangential_k4_k5[1] * distortion_share;
        let f_scale = self.focal_norm_scale;

        let sources_of = |px: f64, py: f64, z: f64| -> [[f64; 2]; 3] {
            let qx = (px - cx) / z;
            let qy = (py - cy) / z;
            let r = (qx * qx + qy * qy).sqrt() / norm;
            let u = (r.max(0.0) / LENS_LUT_END_RADIUS) * ((LENS_LUT_WIDTH - 1) as f64);
            let i0 = (u as usize).min(LENS_LUT_WIDTH - 2);
            let t = (u - (i0 as f64)).clamp(0.0, 1.0);
            let lerp = |c: usize| {
                (table[i0][c] as f64) + ((table[i0 + 1][c] as f64) - (table[i0][c] as f64)) * t
            };
            let dg = lerp(0);
            let cr = lerp(1);
            let cb = lerp(2);

            let (mut tx_px, mut ty_px) = (0.0, 0.0);
            if k4.abs() > 1e-9 || k5.abs() > 1e-9 {
                let xn = (qx / norm) * f_scale;
                let yn = (qy / norm) * f_scale;
                let rn2 = xn * xn + yn * yn;
                let tx = 2.0 * (k4 * yn + k5 * xn) * xn + k5 * rn2;
                let ty = 2.0 * (k4 * yn + k5 * xn) * yn + k4 * rn2;
                let inv_f_px = norm / f_scale.max(1e-6);
                tx_px = tx * inv_f_px;
                ty_px = ty * inv_f_px;
            }
            let qdx = qx * dg + tx_px;
            let qdy = qy * dg + ty_px;
            [
                [cx + qdx, cy + qdy],
                [cx + qdx * cr, cy + qdy * cr],
                [cx + qdx * cb, cy + qdy * cb],
            ]
        };

        let inside = |z: f64| -> bool {
            let steps = 256usize;
            for i in 0..=steps {
                let t = (i as f64) / (steps as f64);
                let x = 0.5 + t * (width - 1.0);
                let y = 0.5 + t * (height - 1.0);
                for (px, py) in [
                    (x, 0.5),
                    (x, height - 0.5),
                    (0.5, y),
                    (width - 0.5, y),
                ] {
                    for [sx, sy] in sources_of(px, py, z) {
                        if sx < 0.5 - 1e-6
                            || sy < 0.5 - 1e-6
                            || sx > width - 0.5 + 1e-6
                            || sy > height - 0.5 + 1e-6
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };

        if inside(1.0) {
            return 1.0;
        }
        let mut lo = 1.0;
        let mut hi = 1.5;
        while !inside(hi) && hi < 4.0 {
            hi *= 1.25;
        }
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if inside(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }
}

// ============================================================================
// 2. Streaming Adobe `.lcp` XML Parser (`quick-xml`, `LCPReader.swift` parity)
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LcpCamera {
    pub make: String,
    pub model: String,
    pub unique_model: String,
    pub camera_pretty: String,
    pub lens: String,
    pub lens_pretty: String,
    pub lens_id: String,
    pub lens_info: String,
    pub profile_name: String,
    pub is_raw: bool,
    pub sensor_factor: Option<f64>,
    pub image_width: Option<f64>,
    pub image_length: Option<f64>,
    pub alternate_lens_names: Vec<String>,
    pub alternate_lens_ids: Vec<String>,
}

impl LcpCamera {
    fn grouping_key(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}",
            self.make,
            self.model,
            self.unique_model,
            self.lens,
            self.lens_pretty,
            self.profile_name,
            self.is_raw
        )
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LcpGeometry {
    pub fx: Option<f64>,
    pub fy: Option<f64>,
    pub cx: Option<f64>,
    pub cy: Option<f64>,
    pub k: Vec<f64>,
    pub tangential: Vec<f64>,
    pub scale: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LcpVignette {
    pub fx: Option<f64>,
    pub fy: Option<f64>,
    pub cx: Option<f64>,
    pub cy: Option<f64>,
    pub alpha: Vec<f64>,
    pub piecewise: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LcpEntry {
    pub focal_mm: Option<f64>,
    pub focus_distance_m: Option<f64>,
    pub aperture_apex: Option<f64>,
    pub fisheye: bool,
    pub geometry: Option<LcpGeometry>,
    pub vignette: Option<LcpVignette>,
    pub green: Option<LcpGeometry>,
    pub red: Option<LcpGeometry>,
    pub blue: Option<LcpGeometry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LcpVariant {
    pub camera: LcpCamera,
    pub entries: Vec<LcpEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LcpDocument {
    pub id: String,
    pub variants: Vec<LcpVariant>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LcpTarget {
    pub width: f64,
    pub height: f64,
    pub sensor_factor: Option<f64>,
    pub focal_mm: Option<f64>,
    pub focus_distance_m: Option<f64>,
    pub aperture_f: Option<f64>,
}

impl Default for LcpTarget {
    fn default() -> Self {
        Self {
            width: 3.0,
            height: 2.0,
            sensor_factor: None,
            focal_mm: None,
            focus_distance_m: None,
            aperture_f: None,
        }
    }
}

#[derive(Clone, Default)]
struct XmlNode {
    props: HashMap<String, String>,
    kids: HashMap<String, XmlNode>,
    items: Vec<String>,
    text: String,
}

impl XmlNode {
    fn number(&self, name: &str) -> Option<f64> {
        let s = self.props.get(name)?.trim();
        if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("+inf") || s.eq_ignore_ascii_case("infinity") {
            return Some(10_000.0);
        }
        let v: f64 = s.parse().ok()?;
        if v.is_nan() {
            None
        } else if v.is_infinite() {
            (v > 0.0).then_some(10_000.0)
        } else {
            Some(v)
        }
    }

    fn string(&self, name: &str) -> String {
        self.props
            .get(name)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    }
}

struct StackFrame {
    name: String,
    node: XmlNode,
    transparent: bool,
    is_profile_li: bool,
}

fn is_transparent_xmp_tag(qname: &str) -> bool {
    matches!(
        qname,
        "rdf:Description"
            | "rdf:Seq"
            | "rdf:Bag"
            | "rdf:Alt"
            | "rdf:RDF"
            | "x:xmpmeta"
            | "x:xapmeta"
    )
}

fn local_camera_prop(qname: &str) -> Option<&str> {
    let (prefix, local) = qname.split_once(':')?;
    if prefix == "stCamera" || prefix == "photoshop" {
        Some(local)
    } else {
        None
    }
}

impl LcpDocument {
    /// Parses an Adobe `.lcp` file on disk via streaming `quick-xml` (zero full-DOM allocation).
    pub fn parse_file(path: &Path) -> Result<Self, SpkError> {
        let bytes = std::fs::read(path)
            .map_err(|e| SpkError::Io(format!("Cannot read .lcp '{}': {e}", path.display())))?;
        Self::parse_bytes(&bytes)
    }

    pub fn parse_str(xml: &str) -> Result<Self, SpkError> {
        Self::parse_bytes(xml.as_bytes())
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self, SpkError> {
        let digest = Sha256::digest(bytes);
        let mut id = String::with_capacity(16);
        for &b in &digest[..8] {
            use std::fmt::Write;
            let _ = write!(&mut id, "{b:02x}");
        }

        let mut reader = Reader::from_reader(bytes);
        reader.config_mut().trim_text(false);

        let mut stack: Vec<StackFrame> = vec![StackFrame {
            name: String::new(),
            node: XmlNode::default(),
            transparent: true,
            is_profile_li: false,
        }];
        let mut profile_nodes: Vec<XmlNode> = Vec::new();
        let mut buf = Vec::with_capacity(1024);

        let push_start = |stack: &mut Vec<StackFrame>, e: &BytesStart<'_>| -> Result<(), SpkError> {
            let name = String::from_utf8_lossy(e.name().as_ref()).into_owned();
            let transparent = is_transparent_xmp_tag(&name);
            let is_profile_li = name == "rdf:li"
                && stack
                    .iter()
                    .rev()
                    .find(|f| !f.transparent)
                    .is_some_and(|f| f.name == "photoshop:CameraProfiles");

            let mut node = if transparent {
                stack.last().map(|f| f.node.clone()).unwrap_or_default()
            } else {
                XmlNode::default()
            };

            for attr_res in e.attributes() {
                let attr = attr_res.map_err(|err| SpkError::Asset(format!("Malformed .lcp XML attribute: {err}")))?;
                let key_str = String::from_utf8_lossy(attr.key.as_ref());
                if let Some(local) = local_camera_prop(&key_str) {
                    let val = attr
                        .unescape_value()
                        .map_err(|err| SpkError::Asset(format!("Malformed .lcp attribute escape: {err}")))?;
                    node.props.insert(local.to_owned(), val.into_owned());
                }
            }

            stack.push(StackFrame {
                name,
                node,
                transparent,
                is_profile_li,
            });
            Ok(())
        };

        let pop_end = |stack: &mut Vec<StackFrame>, profile_nodes: &mut Vec<XmlNode>| {
            if stack.len() <= 1 {
                return;
            }
            let done = stack.pop().unwrap();
            if done.transparent {
                // Propagate mutated attributes/children from transparent wrapper back to parent
                if let Some(parent) = stack.last_mut() {
                    parent.node = done.node;
                }
                return;
            }
            let Some(parent) = stack.last_mut() else {
                return;
            };
            let text = done.node.text.trim().to_owned();
            if done.name == "rdf:li" {
                if done.is_profile_li {
                    profile_nodes.push(done.node);
                } else if !text.is_empty() {
                    parent.node.items.push(text);
                }
                return;
            }
            if let Some(local) = local_camera_prop(&done.name) {
                if done.node.props.is_empty() && done.node.kids.is_empty() && done.node.items.is_empty() {
                    parent.node.props.insert(local.to_owned(), text);
                } else {
                    parent.node.kids.insert(local.to_owned(), done.node);
                }
            }
        };

        loop {
            match reader.read_event_into(&mut buf) {
                Ok(Event::Start(ref e)) => {
                    push_start(&mut stack, e)?;
                }
                Ok(Event::Empty(ref e)) => {
                    push_start(&mut stack, e)?;
                    pop_end(&mut stack, &mut profile_nodes);
                }
                Ok(Event::Text(ref e)) => {
                    let txt = e
                        .unescape()
                        .map_err(|err| SpkError::Asset(format!("Malformed .lcp XML text: {err}")))?;
                    if let Some(top) = stack.last_mut() {
                        top.node.text.push_str(&txt);
                    }
                }
                Ok(Event::End(_)) => {
                    pop_end(&mut stack, &mut profile_nodes);
                }
                Ok(Event::Eof) => break,
                Ok(_) => {}
                Err(e) => {
                    return Err(SpkError::Asset(format!("Malformed .lcp XML stream: {e}")));
                }
            }
            buf.clear();
        }

        if profile_nodes.is_empty() {
            return Err(SpkError::Asset("No photoshop:CameraProfiles entries in .lcp".into()));
        }

        let mut order: Vec<String> = Vec::new();
        let mut cameras: HashMap<String, LcpCamera> = HashMap::new();
        let mut entries_by_key: HashMap<String, Vec<LcpEntry>> = HashMap::new();

        for node in profile_nodes {
            let (cam, entry) = interpret_lcp_node(&node);
            let key = cam.grouping_key();
            if !cameras.contains_key(&key) {
                order.push(key.clone());
                cameras.insert(key.clone(), cam);
            }
            entries_by_key.entry(key).or_default().push(entry);
        }

        let variants = order
            .into_iter()
            .filter_map(|k| {
                let camera = cameras.remove(&k)?;
                let entries = entries_by_key.remove(&k).unwrap_or_default();
                Some(LcpVariant { camera, entries })
            })
            .collect();

        Ok(Self { id, variants })
    }

    /// Interpolates the best-matching `LcpVariant` (preferring RAW variants when `prefer_raw` is true)
    /// across focal length, `1 / focus_distance`, and APEX aperture into a ready-to-apply [`LensProfile`].
    pub fn interpolate_profile(&self, target: &LcpTarget, prefer_raw: bool) -> Option<LensProfile> {
        self.interpolate_profile_for_exif(target, prefer_raw, None, None)
    }

    /// Selects the highest-scoring `LcpVariant` matching `prefer_raw`, EXIF camera make/model,
    /// EXIF/chosen lens name, and sensor format factor before interpolating optical parameters.
    pub fn interpolate_profile_for_exif(
        &self,
        target: &LcpTarget,
        prefer_raw: bool,
        exif: Option<&crate::raw_decode::ExifMetadata>,
        choice_name: Option<&str>,
    ) -> Option<LensProfile> {
        let norm = |s: &str| -> String {
            s.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect()
        };
        let exif_make = exif
            .and_then(|e| e.camera_make.as_deref())
            .map(norm)
            .unwrap_or_default();
        let exif_model = exif
            .and_then(|e| e.camera_model.as_deref())
            .map(norm)
            .unwrap_or_default();
        let exif_lens = exif
            .and_then(|e| e.lens_model.as_deref())
            .map(norm)
            .unwrap_or_default();
        let chosen_lens = choice_name.map(norm).unwrap_or_default();

        let matches_field = |needle: &str, hay: &str| -> bool {
            if needle.is_empty() || hay.is_empty() {
                return false;
            }
            let h = norm(hay);
            !h.is_empty() && (h == needle || h.contains(needle) || needle.contains(&h))
        };

        let mut best_variant: Option<&LcpVariant> = None;
        let mut best_score = i32::MIN;
        for v in &self.variants {
            let mut score = 0i32;
            if v.camera.is_raw == prefer_raw {
                score += 40;
            }
            if !exif_make.is_empty()
                && (matches_field(&exif_make, &v.camera.make)
                    || matches_field(&exif_make, &v.camera.camera_pretty))
            {
                score += 25;
            }
            if !exif_model.is_empty()
                && (matches_field(&exif_model, &v.camera.model)
                    || matches_field(&exif_model, &v.camera.unique_model)
                    || matches_field(&exif_model, &v.camera.camera_pretty))
            {
                score += 100;
            }
            for want_lens in [exif_lens.as_str(), chosen_lens.as_str()] {
                if !want_lens.is_empty()
                    && (matches_field(want_lens, &v.camera.lens_pretty)
                        || matches_field(want_lens, &v.camera.lens)
                        || matches_field(want_lens, &v.camera.profile_name)
                        || v.camera
                            .alternate_lens_names
                            .iter()
                            .any(|alt| matches_field(want_lens, alt)))
                {
                    score += 120;
                    break;
                }
            }
            if let (Some(vsf), Some(tsf)) = (v.camera.sensor_factor, target.sensor_factor) {
                if (vsf - tsf).abs() < 0.15 {
                    score += 15;
                }
            }
            if score > best_score {
                best_score = score;
                best_variant = Some(v);
            }
        }

        let variant = best_variant.or_else(|| self.variants.first())?;
        interpolate_variant_profile(variant, target)
    }
}

fn interpret_lcp_node(n: &XmlNode) -> (LcpCamera, LcpEntry) {
    let is_raw = !n.string("CameraRawProfile").eq_ignore_ascii_case("false");
    let camera = LcpCamera {
        make: n.string("Make"),
        model: n.string("Model"),
        unique_model: n.string("UniqueCameraModel"),
        camera_pretty: n.string("CameraPrettyName"),
        lens: n.string("Lens"),
        lens_pretty: n.string("LensPrettyName"),
        lens_id: n.string("LensID"),
        lens_info: n.string("LensInfo"),
        profile_name: n.string("ProfileName"),
        is_raw,
        sensor_factor: n.number("SensorFormatFactor"),
        image_width: n.number("ImageWidth"),
        image_length: n.number("ImageLength"),
        alternate_lens_names: n
            .kids
            .get("AlternateLensNames")
            .map(|k| k.items.clone())
            .unwrap_or_default(),
        alternate_lens_ids: n
            .kids
            .get("AlternateLensIDs")
            .map(|k| k.items.clone())
            .unwrap_or_default(),
    };

    let mut entry = LcpEntry {
        focal_mm: n.number("FocalLength"),
        focus_distance_m: n.number("FocusDistance"),
        aperture_apex: n.number("ApertureValue"),
        ..LcpEntry::default()
    };

    let parse_geom = |g: &XmlNode| -> LcpGeometry {
        let mut k = Vec::new();
        for idx in 1..=5 {
            if let Some(v) = g.number(&format!("RadialDistortParam{idx}")) {
                k.push(v);
            }
        }
        let mut tangential = Vec::new();
        for idx in 1..=2 {
            if let Some(v) = g.number(&format!("TangentialDistortParam{idx}")) {
                tangential.push(v);
            }
        }
        LcpGeometry {
            fx: g.number("FocalLengthX"),
            fy: g.number("FocalLengthY"),
            cx: g.number("ImageXCenter"),
            cy: g.number("ImageYCenter"),
            k,
            tangential,
            scale: g.number("ScaleFactor"),
        }
    };

    let model_node = if let Some(p) = n.kids.get("PerspectiveModel") {
        Some(p)
    } else if let Some(f) = n.kids.get("FisheyeModel") {
        entry.fisheye = true;
        Some(f)
    } else {
        None
    };

    if let Some(m) = model_node {
        entry.geometry = Some(parse_geom(m));
        if let Some(v) = m.kids.get("VignetteModel").or_else(|| n.kids.get("VignetteModel")) {
            let mut alpha = Vec::new();
            for idx in 1..=3 {
                if let Some(val) = v.number(&format!("VignetteModelParam{idx}")) {
                    alpha.push(val);
                }
            }
            let piecewise: Vec<[f64; 2]> = v
                .kids
                .get("VignetteModelPiecewiseParam")
                .map(|pw| {
                    pw.items
                        .iter()
                        .filter_map(|item| {
                            let mut sp = item.split(',').filter_map(|s| s.trim().parse::<f64>().ok());
                            let r = sp.next()?;
                            let l = sp.next()?;
                            (r.is_finite() && l.is_finite()).then_some([r, l])
                        })
                        .collect()
                })
                .unwrap_or_default();
            if !alpha.is_empty() || !piecewise.is_empty() {
                entry.vignette = Some(LcpVignette {
                    fx: v.number("FocalLengthX"),
                    fy: v.number("FocalLengthY"),
                    cx: v.number("ImageXCenter"),
                    cy: v.number("ImageYCenter"),
                    alpha,
                    piecewise,
                });
            }
        }
        entry.green = m
            .kids
            .get("ChromaticGreenModel")
            .or_else(|| n.kids.get("ChromaticGreenModel"))
            .map(parse_geom);
        entry.red = m
            .kids
            .get("ChromaticRedGreenModel")
            .or_else(|| n.kids.get("ChromaticRedGreenModel"))
            .map(parse_geom);
        entry.blue = m
            .kids
            .get("ChromaticBlueGreenModel")
            .or_else(|| n.kids.get("ChromaticBlueGreenModel"))
            .map(parse_geom);
    }

    (camera, entry)
}

/// Converts f-number (e.g. `f/2.8`) to Adobe APEX `ApertureValue` (`2 * log2(f)`).
#[inline]
pub fn f_number_to_apex(f_number: f64) -> f64 {
    2.0 * f_number.max(0.5).log2()
}

/// Exact port of `LCPReader.swift::LCP.profile` + tangential `(k4, k5)` interpolation.
pub fn interpolate_variant_profile(variant: &LcpVariant, target: &LcpTarget) -> Option<LensProfile> {
    let rect: Vec<&LcpEntry> = variant
        .entries
        .iter()
        .filter(|e| !e.fisheye && e.geometry.is_some())
        .collect();
    if rect.is_empty() {
        return None;
    }

    let cam = &variant.camera;
    let lead_weights = entry_weights(&rect, target, |_| true);
    let lead = lead_weights
        .iter()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|&(e, _)| e)
        .unwrap_or(rect[0]);

    let cx = lead.geometry.as_ref().and_then(|g| g.cx).unwrap_or(0.5);
    let cy = lead.geometry.as_ref().and_then(|g| g.cy).unwrap_or(0.5);
    let w = target.width.max(1.0);
    let h = target.height.max(1.0);
    let norm = ((cx.max(1.0 - cx) * w).hypot(cy.max(1.0 - cy) * h)) / (0.5 * w.hypot(h));
    let sensor = target.sensor_factor.or(cam.sensor_factor).unwrap_or(1.0).max(0.1);
    let half_diagonal = 0.5 * FULL_FRAME_DIAGONAL_MM / sensor;

    let pw = cam.image_width.unwrap_or(w).max(1.0);
    let ph = cam.image_length.unwrap_or(h).max(1.0);
    let long_side_mm = FULL_FRAME_DIAGONAL_MM / cam.sensor_factor.unwrap_or(sensor).max(0.1)
        * pw.max(ph)
        / pw.hypot(ph);

    let scale_for = |fx: Option<f64>, e: &LcpEntry| -> Option<f64> {
        let f_mm = fx.map(|f| f * long_side_mm).or(e.focal_mm)?;
        (f_mm > 0.0 && f_mm.is_finite()).then_some(norm * half_diagonal / f_mm)
    };

    let poly = |coeffs: &[f64], q: f64| -> f64 {
        let mut v = 1.0;
        let mut t = q;
        for &c in coeffs.iter().take(3) {
            v += c * t;
            t *= q;
        }
        v
    };

    let radii = RadialCurve::sampled(65, 1.25, |r| r).radii;

    // 1. Radial Distortion + Tangential (k4, k5)
    let dist_ws = entry_weights(&rect, target, |e| {
        e.geometry
            .as_ref()
            .is_some_and(|g| (!g.k.is_empty() || !g.tangential.is_empty()) && scale_for(g.fx, e).is_some())
    });

    let mut distortion_curve = None;
    let mut k4_blend = 0.0;
    let mut k5_blend = 0.0;
    let mut focal_scale_blend = 1.0;
    if !dist_ws.is_empty() {
        let mut vals = vec![0.0; radii.len()];
        let mut fscale_acc = 0.0;
        for &(e, wgt) in &dist_ws {
            let g = e.geometry.as_ref().unwrap();
            let s = scale_for(g.fx, e).unwrap_or(1.0);
            fscale_acc += wgt * s;
            if let Some(&k4) = g.tangential.first() {
                k4_blend += wgt * k4;
            }
            if let Some(&k5) = g.tangential.get(1) {
                k5_blend += wgt * k5;
            }
            for (i, &r) in radii.iter().enumerate() {
                let d = if g.k.is_empty() { 1.0 } else { poly(&g.k, (s * r) * (s * r)) };
                vals[i] += wgt * d;
            }
        }
        focal_scale_blend = fscale_acc.max(1e-6);
        if vals.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
            distortion_curve = RadialCurve::new(radii.clone(), vals);
        }
    }

    // 2. Vignetting (piecewise preferred over polynomial alpha1..3)
    let vig_ws = entry_weights(&rect, target, |e| {
        e.vignette.as_ref().is_some_and(|v| {
            scale_for(v.fx.or_else(|| e.geometry.as_ref().and_then(|g| g.fx)), e).is_some()
                && (v.piecewise.len() >= 2 || !v.alpha.is_empty())
        })
    });
    let vignetting_curve = if !vig_ws.is_empty() {
        let mut vals = vec![0.0; radii.len()];
        for &(e, wgt) in &vig_ws {
            let v = e.vignette.as_ref().unwrap();
            let s = scale_for(v.fx.or_else(|| e.geometry.as_ref().and_then(|g| g.fx)), e).unwrap_or(1.0);
            let pw_curve = if v.piecewise.len() >= 2 {
                RadialCurve::new(
                    v.piecewise.iter().map(|p| p[0]).collect(),
                    v.piecewise.iter().map(|p| p[1]).collect(),
                )
            } else {
                None
            };
            for (i, &r) in radii.iter().enumerate() {
                let falloff = if let Some(ref knots) = pw_curve {
                    knots.at(s * r)
                } else {
                    poly(&v.alpha, (s * r) * (s * r))
                };
                vals[i] += wgt * (1.0 / falloff.max(0.05));
            }
        }
        RadialCurve::new(radii.clone(), vals)
    } else {
        None
    };

    // 3. Red & Blue Lateral Chromatic Aberration (`ScaleFactor * poly(k, rd^2)`)
    let blend_tca = |pick: fn(&LcpEntry) -> Option<&LcpGeometry>| -> Option<RadialCurve> {
        let ws = entry_weights(&rect, target, |e| {
            pick(e).is_some_and(|c| {
                scale_for(c.fx.or_else(|| e.geometry.as_ref().and_then(|g| g.fx)), e).is_some()
            })
        });
        if ws.is_empty() {
            return None;
        }
        let mut vals = vec![0.0; radii.len()];
        for &(e, wgt) in &ws {
            let c = pick(e).unwrap();
            let s = scale_for(c.fx.or_else(|| e.geometry.as_ref().and_then(|g| g.fx)), e).unwrap_or(1.0);
            let sf = c.scale.unwrap_or(1.0);
            for (i, &r) in radii.iter().enumerate() {
                let d_green = e
                    .geometry
                    .as_ref()
                    .and_then(|g| {
                        let sg = scale_for(g.fx, e)?;
                        Some(if g.k.is_empty() { 1.0 } else { poly(&g.k, (sg * r) * (sg * r)) })
                    })
                    .unwrap_or(1.0);
                let rd = s * r * d_green;
                let ratio = sf * poly(&c.k, rd * rd);
                vals[i] += wgt * ratio;
            }
        }
        if vals.iter().all(|&v| (v - 1.0).abs() < 1e-7) {
            None
        } else {
            RadialCurve::new(radii.clone(), vals)
        }
    };

    let red_scale = blend_tca(|e| e.red.as_ref());
    let blue_scale = blend_tca(|e| e.blue.as_ref());

    let profile = LensProfile {
        source: LensProfileSource::LcpFile,
        centre: [cx, cy],
        distortion: distortion_curve,
        vignetting: vignetting_curve,
        red_scale,
        blue_scale,
        tangential_k4_k5: [k4_blend, k5_blend],
        focal_norm_scale: focal_scale_blend,
    };
    profile.corrects().then_some(profile)
}

fn bracket_axis(values: &[f64], x: Option<f64>, key_fn: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
    let mut uniq: Vec<f64> = Vec::new();
    for &v in values {
        if !uniq.iter().any(|&u| (u - v).abs() < 1e-9) {
            uniq.push(v);
        }
    }
    uniq.sort_by(|&a, &b| key_fn(a).total_cmp(&key_fn(b)));
    if uniq.is_empty() {
        return Vec::new();
    }
    let Some(x_val) = x else {
        return vec![(*uniq.last().unwrap(), 1.0)];
    };
    if uniq.len() == 1 {
        return vec![(uniq[0], 1.0)];
    }
    let kx = key_fn(x_val);
    let k0 = key_fn(uniq[0]);
    let kn = key_fn(uniq[uniq.len() - 1]);
    if kx <= k0 {
        return vec![(uniq[0], 1.0)];
    }
    if kx >= kn {
        return vec![(uniq[uniq.len() - 1], 1.0)];
    }
    let hi = uniq.iter().position(|&u| key_fn(u) >= kx).unwrap_or(1).max(1);
    let lo = hi - 1;
    let denom = (key_fn(uniq[hi]) - key_fn(uniq[lo])).max(1e-12);
    let t = ((kx - key_fn(uniq[lo])) / denom).clamp(0.0, 1.0);
    vec![(uniq[lo], 1.0 - t), (uniq[hi], t)]
}

fn entry_weights<'a>(
    entries: &[&'a LcpEntry],
    target: &LcpTarget,
    use_pred: impl Fn(&LcpEntry) -> bool,
) -> Vec<(&'a LcpEntry, f64)> {
    let pool: Vec<&'a LcpEntry> = entries.iter().copied().filter(|e| use_pred(e)).collect();
    if pool.is_empty() {
        return Vec::new();
    }
    let target_apex = target.aperture_f.map(f_number_to_apex);
    let focals: Vec<f64> = pool.iter().map(|e| e.focal_mm.unwrap_or(0.0)).collect();

    let mut out = Vec::new();
    for (f, wf) in bracket_axis(&focals, target.focal_mm, |v| v) {
        if wf <= 0.0 {
            continue;
        }
        let at_f: Vec<&'a LcpEntry> = pool
            .iter()
            .copied()
            .filter(|e| (e.focal_mm.unwrap_or(0.0) - f).abs() < 1e-9)
            .collect();
        let dists: Vec<f64> = at_f.iter().map(|e| e.focus_distance_m.unwrap_or(10_000.0)).collect();
        for (d, wd) in bracket_axis(&dists, target.focus_distance_m, |v| -1.0 / v.max(1e-3)) {
            if wd <= 0.0 {
                continue;
            }
            let at_d: Vec<&'a LcpEntry> = at_f
                .iter()
                .copied()
                .filter(|e| (e.focus_distance_m.unwrap_or(10_000.0) - d).abs() < 1e-9)
                .collect();
            let aps: Vec<f64> = at_d.iter().map(|e| e.aperture_apex.unwrap_or(0.0)).collect();
            for (a, wa) in bracket_axis(&aps, target_apex, |v| v) {
                if wa <= 0.0 {
                    continue;
                }
                let leaves: Vec<&'a LcpEntry> = at_d
                    .iter()
                    .copied()
                    .filter(|e| (e.aperture_apex.unwrap_or(0.0) - a).abs() < 1e-9)
                    .collect();
                if !leaves.is_empty() {
                    let share = wf * wd * wa / (leaves.len() as f64);
                    for leaf in leaves {
                        out.push((leaf, share));
                    }
                }
            }
        }
    }
    out
}

// ============================================================================
// 3. Embedded TIFF/DNG Lens Profile Reader (`LensProfileReader.swift` parity)
// ============================================================================

#[derive(Clone, Copy)]
struct TiffEntry {
    ty: u16,
    count: u32,
    offset: usize,
}

struct TiffIfd {
    entries: HashMap<u16, TiffEntry>,
}

struct TiffWalker<'a> {
    data: &'a [u8],
    little: bool,
    ifds: Vec<TiffIfd>,
}

impl<'a> TiffWalker<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        if data.len() < 8 {
            return None;
        }
        let little = match (data[0], data[1]) {
            (0x49, 0x49) => true,
            (0x4D, 0x4D) => false,
            _ => return None,
        };
        let mut w = Self {
            data,
            little,
            ifds: Vec::new(),
        };
        let start = w.u32_at(4)? as usize;
        let mut seen = BTreeSet::new();
        w.walk(start, true, 0, &mut seen);
        Some(w)
    }

    fn u8_at(&self, o: usize) -> Option<u8> {
        self.data.get(o).copied()
    }

    fn u16_at(&self, o: usize) -> Option<u16> {
        let b: [u8; 2] = self.data.get(o..o + 2)?.try_into().ok()?;
        Some(if self.little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    }

    fn u32_at(&self, o: usize) -> Option<u32> {
        let b: [u8; 4] = self.data.get(o..o + 4)?.try_into().ok()?;
        Some(if self.little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    }

    fn type_size(ty: u16) -> usize {
        match ty {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 => 8,
            _ => 1,
        }
    }

    fn walk(&mut self, mut off: usize, chain: bool, depth: usize, seen: &mut BTreeSet<usize>) {
        let mut idx = 0usize;
        while off > 0 && off + 2 <= self.data.len() && !seen.contains(&off) && depth < 4 && idx < 16 {
            seen.insert(off);
            let Some(n_u16) = self.u16_at(off) else { return };
            let n = n_u16 as usize;
            if n == 0 || n >= 4096 || off + 2 + 12 * n + 4 > self.data.len() {
                return;
            }
            let mut entries = HashMap::with_capacity(n);
            for i in 0..n {
                let o = off + 2 + 12 * i;
                let Some(tag) = self.u16_at(o) else { continue };
                let Some(ty) = self.u16_at(o + 2) else { continue };
                let Some(count) = self.u32_at(o + 4) else { continue };
                let sz = Self::type_size(ty).saturating_mul(count as usize);
                let val_off = if sz <= 4 {
                    o + 8
                } else {
                    self.u32_at(o + 8).unwrap_or(0) as usize
                };
                entries.insert(
                    tag,
                    TiffEntry {
                        ty,
                        count,
                        offset: val_off,
                    },
                );
            }
            let sub_tags: Vec<(u16, TiffEntry)> = [0x014Au16, 0x8769u16]
                .into_iter()
                .filter_map(|t| entries.get(&t).copied().map(|e| (t, e)))
                .collect();
            self.ifds.push(TiffIfd { entries });
            for (_t, e) in sub_tags {
                for k in 0..(e.count as usize).min(8) {
                    if let Some(sub_off) = self.u32_at(e.offset + 4 * k) {
                        self.walk(sub_off as usize, false, depth + 1, seen);
                    }
                }
            }
            if !chain {
                return;
            }
            off = self.u32_at(off + 2 + 12 * n).unwrap_or(0) as usize;
            idx += 1;
        }
    }

    fn uint(&self, e: TiffEntry) -> Option<usize> {
        match e.ty {
            3 => Some(self.u16_at(e.offset)? as usize),
            4 | 13 => Some(self.u32_at(e.offset)? as usize),
            _ => None,
        }
    }

    fn int16s(&self, e: TiffEntry) -> Vec<i32> {
        if e.ty != 3 && e.ty != 8 {
            return Vec::new();
        }
        let n = (e.count as usize).min(256);
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if let Some(u) = self.u16_at(e.offset + 2 * i) {
                out.push(if e.ty == 8 { (u as i16) as i32 } else { u as i32 });
            }
        }
        out
    }

    fn bytes(&self, e: TiffEntry) -> Option<&'a [u8]> {
        let sz = Self::type_size(e.ty).checked_mul(e.count as usize)?;
        self.data.get(e.offset..e.offset.checked_add(sz)?)
    }

    fn ascii(&self, e: TiffEntry) -> Option<String> {
        let b = self.bytes(e)?;
        let s = std::str::from_utf8(b).ok()?;
        Some(s.trim().trim_matches('\0').trim().to_owned())
    }
}

/// Scans TIFF IFDs for the largest embedded JPEG preview (`LensProfileReader.TIFF.largestJPEG`).
pub fn find_largest_embedded_jpeg(data: &[u8]) -> Option<Range<usize>> {
    let tiff = TiffWalker::parse(data)?;
    let mut best: Option<Range<usize>> = None;
    let mut consider = |start: usize, len: usize| {
        if len > 1024
            && start > 0
            && start.saturating_add(len) <= data.len()
            && tiff.u8_at(start) == Some(0xFF)
            && tiff.u8_at(start + 1) == Some(0xD8)
            && best.as_ref().is_none_or(|b| len > b.len())
        {
            best = Some(start..start + len);
        }
    };
    for ifd in &tiff.ifds {
        if let (Some(s), Some(l)) = (
            ifd.entries.get(&0x0201).and_then(|&e| tiff.uint(e)),
            ifd.entries.get(&0x0202).and_then(|&e| tiff.uint(e)),
        ) {
            consider(s, l);
        }
        let photo = ifd.entries.get(&0x0106).and_then(|&e| tiff.uint(e)).unwrap_or(0);
        if let Some(comp) = ifd.entries.get(&0x0103).and_then(|&e| tiff.uint(e)) {
            if (comp == 6 || comp == 7) && photo != 32803 && photo != 34892 {
                if let (Some(s), Some(l)) = (
                    ifd.entries.get(&0x0111).and_then(|&e| tiff.uint(e)),
                    ifd.entries.get(&0x0117).and_then(|&e| tiff.uint(e)),
                ) {
                    consider(s, l);
                }
            }
        }
    }
    best
}

/// Reads embedded Sony ARW (`0x7037`) or DNG `OpcodeList3` (`0xC74E` `WarpRectilinear` + `FixVignetteRadial`)
/// lens profile from a RAW file (`LensProfileReader.swift`).
pub fn read_embedded_lens_profile(path: &Path) -> Option<LensProfile> {
    let bytes = std::fs::read(path).ok()?;
    read_embedded_lens_profile_from_bytes(&bytes)
}

pub fn read_embedded_lens_profile_from_bytes(bytes: &[u8]) -> Option<LensProfile> {
    let tiff = TiffWalker::parse(bytes)?;
    read_sony_embedded(&tiff).or_else(|| read_dng_opcodes(&tiff))
}

fn read_sony_embedded(tiff: &TiffWalker<'_>) -> Option<LensProfile> {
    let make = tiff
        .ifds
        .iter()
        .find_map(|i| i.entries.get(&0x010F).and_then(|&e| tiff.ascii(e)))?;
    if !make.to_ascii_uppercase().starts_with("SONY") {
        return None;
    }
    let ifd = tiff.ifds.iter().find(|i| i.entries.contains_key(&0x7037))?;
    let v = tiff.int16s(*ifd.entries.get(&0x7037)?);
    let n = (*v.first()?) as usize;
    if n < 2 || v.len() < n + 1 {
        return None;
    }
    let knots = &v[1..=n];
    if knots.iter().all(|&x| x == 0) {
        return None;
    }
    let radii: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let values: Vec<f64> = knots.iter().map(|&k| 1.0 + (k as f64) / 16384.0).collect();
    let mut p = LensProfile {
        source: LensProfileSource::SonyEmbedded,
        ..LensProfile::default()
    };
    p.distortion = RadialCurve::new(radii, values);
    p.corrects().then_some(p)
}

fn read_dng_opcodes(tiff: &TiffWalker<'_>) -> Option<LensProfile> {
    if !tiff.ifds.first()?.entries.contains_key(&0xC612) {
        return None;
    }
    let raw_ifd = tiff.ifds.iter().find(|i| {
        i.entries.get(&0x00FE).and_then(|&e| tiff.uint(e)).unwrap_or(0) == 0
            && i.entries.contains_key(&0xC74E)
    })?;
    let list = tiff.bytes(*raw_ifd.entries.get(&0xC74E)?)?;
    parse_dng_opcode_list3(list)
}

pub fn parse_dng_opcode_list3(b: &[u8]) -> Option<LensProfile> {
    let u32_be = |o: usize| -> Option<usize> {
        let s: [u8; 4] = b.get(o..o + 4)?.try_into().ok()?;
        Some(u32::from_be_bytes(s) as usize)
    };
    let f64_be = |o: usize| -> Option<f64> {
        let s: [u8; 8] = b.get(o..o + 8)?.try_into().ok()?;
        let v = f64::from_be_bytes(s);
        v.is_finite().then_some(v)
    };

    let count = u32_be(0)?.min(64);
    let mut o = 4usize;
    let mut p = LensProfile {
        source: LensProfileSource::DngOpcodes,
        ..LensProfile::default()
    };

    for _ in 0..count {
        let Some(id) = u32_be(o) else { break };
        let Some(sz) = u32_be(o + 12) else { break };
        let body = o + 16;
        if body.saturating_add(sz) > b.len() {
            break;
        }
        if id == 1 && sz >= 4 {
            // WarpRectilinear (1 or 3 planes, 6 doubles per plane + cx, cy)
            if let Some(planes_n) = u32_be(body) {
                if (planes_n == 1 || planes_n == 3) && sz >= 4 + 48 * planes_n + 16 {
                    let mut planes = Vec::with_capacity(planes_n);
                    let mut valid = true;
                    for i in 0..planes_n {
                        let mut coeffs = Vec::with_capacity(6);
                        for k in 0..6 {
                            if let Some(v) = f64_be(body + 4 + 48 * i + 8 * k) {
                                coeffs.push(v);
                            } else {
                                valid = false;
                            }
                        }
                        planes.push(coeffs);
                    }
                    if valid {
                        if let (Some(cx), Some(cy)) = (
                            f64_be(body + 4 + 48 * planes_n),
                            f64_be(body + 12 + 48 * planes_n),
                        ) {
                            let eval_poly = |k: &[f64], r: f64| -> f64 {
                                let r2 = r * r;
                                k[0] + r2 * (k[1] + r2 * (k[2] + r2 * k[3]))
                            };
                            let green = if planes_n == 3 { &planes[1] } else { &planes[0] };
                            p.distortion = Some(RadialCurve::sampled(65, 1.25, |r| eval_poly(green, r)));
                            if planes_n == 3 {
                                let red = RadialCurve::sampled(65, 1.25, |r| {
                                    eval_poly(&planes[0], r) / eval_poly(green, r).max(1e-6)
                                });
                                let blue = RadialCurve::sampled(65, 1.25, |r| {
                                    eval_poly(&planes[2], r) / eval_poly(green, r).max(1e-6)
                                });
                                if red.values.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
                                    p.red_scale = Some(red);
                                }
                                if blue.values.iter().any(|&v| (v - 1.0).abs() > 1e-7) {
                                    p.blue_scale = Some(blue);
                                }
                            }
                            p.centre = [cx, cy];
                        }
                    }
                }
            }
        } else if id == 3 && sz >= 56 {
            // FixVignetteRadial (5 doubles k0..k4 + cx, cy)
            let coeffs: Option<Vec<f64>> = (0..5).map(|k| f64_be(body + 8 * k)).collect();
            if let (Some(k), Some(cx), Some(cy)) = (coeffs, f64_be(body + 40), f64_be(body + 48)) {
                p.vignetting = Some(RadialCurve::sampled(65, 1.25, |r| {
                    let r2 = r * r;
                    let falloff =
                        1.0 + r2 * (k[0] + r2 * (k[1] + r2 * (k[2] + r2 * (k[3] + r2 * k[4]))));
                    1.0 / falloff.max(0.05)
                }));
                if p.distortion.is_none() {
                    p.centre = [cx, cy];
                }
            }
        }
        o = body + sz;
    }

    p.corrects().then_some(p)
}

pub fn resolve_lens_profile_for_decode(
    source_path: &Path,
    decode: &DecodeSettings,
    target: &LcpTarget,
    registry: &HashMap<String, LcpDocument>,
) -> Option<LensProfile> {
    let ext = source_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let prefer_raw = crate::raw_decode::is_raw_extension(ext);
    let exif = crate::raw_decode::ExifMetadata::read_from_path(source_path);
    resolve_lens_profile_for_decode_with_exif(
        source_path,
        decode,
        target,
        prefer_raw,
        Some(&exif),
        registry,
    )
}

pub fn resolve_lens_profile_for_decode_with_exif(
    source_path: &Path,
    decode: &DecodeSettings,
    target: &LcpTarget,
    prefer_raw: bool,
    exif: Option<&crate::raw_decode::ExifMetadata>,
    registry: &HashMap<String, LcpDocument>,
) -> Option<LensProfile> {
    if let Some(choice) = &decode.lens_profile {
        let choice_name = (!choice.name.trim().is_empty()).then_some(choice.name.as_str());
        if let Some(doc) = registry.get(&choice.id) {
            if let Some(p) = doc.interpolate_profile_for_exif(target, prefer_raw, exif, choice_name) {
                return Some(p);
            }
        }
        // Also support choice.id pointing directly to an `.lcp` path on disk
        let candidate = Path::new(&choice.id);
        if candidate.is_file() {
            if let Ok(doc) = LcpDocument::parse_file(candidate) {
                if let Some(p) =
                    doc.interpolate_profile_for_exif(target, prefer_raw, exif, choice_name)
                {
                    return Some(p);
                }
            }
        }
    }
    read_embedded_lens_profile(source_path)
}

// ============================================================================
// 4. GPU `lens_profile_warp.wgsl` Runner (`GpuLensWarpRunner`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LensWarpUniforms {
    width: u32,
    height: u32,
    table_len: u32,
    hide_outside_black: u32,
    cx_px: f32,
    cy_px: f32,
    inv_norm: f32,
    zoom: f32,
    texels_per_radius: f32,
    tangential_k4: f32,
    tangential_k5: f32,
    focal_norm_scale: f32,
}

struct CompiledLensWarp {
    bgl: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

#[derive(Default)]
pub struct GpuLensWarpRunner {
    cached: Mutex<Option<(usize, Arc<CompiledLensWarp>)>>,
}

impl std::fmt::Debug for GpuLensWarpRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuLensWarpRunner").finish()
    }
}

impl GpuLensWarpRunner {
    pub fn new() -> Self {
        Self::default()
    }

    fn compiled(&self, gpu: &GpuContext) -> Arc<CompiledLensWarp> {
        let dev_key = Arc::as_ptr(&gpu.device) as usize;
        let mut guard = self.cached.lock();
        if let Some((k, p)) = guard.as_ref() {
            if *k == dev_key {
                return Arc::clone(p);
            }
        }

        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-io-lens-warp-wgsl"),
            source: wgpu::ShaderSource::Wgsl(LENS_WARP_WGSL.into()),
        });

        let bgl = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("spk-io-lens-warp-bgl"),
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
            label: Some("spk-io-lens-warp-pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lcp_warp_vignette_tca"),
            layout: Some(&pl),
            module: &module,
            entry_point: Some("lcp_warp_vignette_tca"),
            compilation_options: Default::default(),
            cache: None,
        });

        let c = Arc::new(CompiledLensWarp { bgl, pipeline });
        *guard = Some((dev_key, Arc::clone(&c)));
        c
    }

    /// Applies `profile` on the GPU to a linear `ProPhoto RGB` `Rgba16Float` image using `decode` amounts.
    pub fn apply_profile(
        &self,
        gpu: &GpuContext,
        src: &GpuImageHandle,
        profile: &LensProfile,
        decode: &DecodeSettings,
    ) -> Result<GpuImageHandle, SpkError> {
        if !profile.corrects() || src.width <= 1 || src.height <= 1 {
            return Ok(src.clone());
        }
        let (dist_pct, vig_pct) = decode.clamped_lens_amounts();
        let dist_share = (dist_pct as f64) / 100.0;
        let vig_share = (vig_pct as f64) / 100.0;
        let ca_share = if decode.chromatic_aberration_enabled {
            (decode.ca_amount.clamp(0.0, 100.0) as f64) / 100.0
        } else {
            0.0
        };
        if dist_share <= 1e-6 && vig_share <= 1e-6 && ca_share <= 1e-6 {
            return Ok(src.clone());
        }

        let comp = self.compiled(gpu);
        let w = src.width as f64;
        let h = src.height as f64;
        let cx = profile.centre[0] * w;
        let cy = profile.centre[1] * h;
        let norm = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
            .into_iter()
            .map(|(px, py)| ((cx - px).powi(2) + (cy - py).powi(2)).sqrt())
            .fold(1.0f64, f64::max);

        let has_geom = profile.distortion.is_some()
            || profile.tangential_k4_k5[0].abs() > 1e-9
            || profile.tangential_k4_k5[1].abs() > 1e-9
            || (ca_share > 0.0 && (profile.red_scale.is_some() || profile.blue_scale.is_some()));
        let zoom = if decode.hide_distorted_areas && has_geom {
            profile.hide_zoom(w, h, dist_share, ca_share)
        } else {
            1.0
        };

        let lut_data = profile.bake_gpu_table(dist_share, vig_share, ca_share);
        let lut_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-lens-lut-buf"),
            size: (lut_data.len() * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&lut_buf, 0, bytemuck::cast_slice(&lut_data));

        let uniforms = LensWarpUniforms {
            width: src.width,
            height: src.height,
            table_len: LENS_LUT_WIDTH as u32,
            hide_outside_black: if decode.hide_distorted_areas { 0 } else { 1 },
            cx_px: cx as f32,
            cy_px: cy as f32,
            inv_norm: (1.0 / norm) as f32,
            zoom: zoom as f32,
            texels_per_radius: (((LENS_LUT_WIDTH - 1) as f64) / LENS_LUT_END_RADIUS) as f32,
            tangential_k4: (profile.tangential_k4_k5[0] * dist_share) as f32,
            tangential_k5: (profile.tangential_k4_k5[1] * dist_share) as f32,
            focal_norm_scale: profile.focal_norm_scale as f32,
        };
        let uniform_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-io-lens-warp-uniforms"),
            size: std::mem::size_of::<LensWarpUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let dst_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-io-lens-warped-prophoto"),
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
            label: Some("spk-io-lens-warp-bg"),
            layout: &comp.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lut_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
            ],
        });

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-io-lens-warp-enc"),
        });
        {
            let mut cpass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk-io-lens-warp-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&comp.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(src.width.div_ceil(16), src.height.div_ceil(16), 1);
        }
        gpu.queue.submit(Some(enc.finish()));

        Ok(GpuImageHandle {
            texture: Arc::new(dst_tex),
            view: Arc::new(dst_view),
            width: src.width,
            height: src.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!(
                "{}|lcp:d{:.1}:v{:.1}:ca{}:{:.1}",
                src.stamp,
                dist_pct,
                vig_pct,
                decode.chromatic_aberration_enabled as u8,
                ca_share * 100.0
            ),
        })
    }
}
