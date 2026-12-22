//! Unlocked Windows TrueType + procedural bitmap Film Edge & Date Back coverage rasterizer.
//! Loads `%WINDIR%\Fonts\{arialbd.ttf, arial.ttf, arialn.ttf, consolab.ttf, consola.ttf}` via
//! `ttf-parser` + `ab_glyph`, rasterizes exact signed-area antialiased outlines (`edge_raster.cpp`),
//! and provides a built-in procedural vector glyph fallback so minimal environments never fail.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::OnceLock;
use ab_glyph::{Font, FontRef, ScaleFont};
use parking_lot::Mutex;
use ttf_parser::{Face as TtfFace, GlyphId, OutlineBuilder};

#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub a: f64,
    pub b: f64,
    pub c: f64,
    pub d: f64,
    pub e: f64,
    pub f: f64,
}

impl Default for Affine {
    fn default() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            e: 0.0,
            f: 0.0,
        }
    }
}

impl Affine {
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x + self.c * y + self.e,
            self.b * x + self.d * y + self.f,
        )
    }

    pub fn then(&self, o: &Self) -> Self {
        Self {
            a: o.a * self.a + o.c * self.b,
            b: o.b * self.a + o.d * self.b,
            c: o.a * self.c + o.c * self.d,
            d: o.b * self.c + o.d * self.d,
            e: o.a * self.e + o.c * self.f + o.e,
            f: o.b * self.e + o.d * self.f + o.f,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Pt {
    x: f64,
    y: f64,
}

struct LoadedFont {
    bytes: &'static [u8],
}

fn font_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("SPEKTRALAB_WINRUST_FONT_DIR").or_else(|_| std::env::var("SPEKTRALAB_FONT_DIR")) {
        if !env_dir.is_empty() {
            dirs.push(PathBuf::from(env_dir));
        }
    }
    let windir = std::env::var("WINDIR").unwrap_or_else(|_| "C:\\Windows".to_owned());
    dirs.push(PathBuf::from(&windir).join("Fonts"));
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        dirs.push(
            PathBuf::from(local)
                .join("Microsoft")
                .join("Windows")
                .join("Fonts"),
        );
    }
    dirs
}

fn candidate_files_for(font_name: &str) -> &'static [&'static str] {
    match font_name {
        "HelveticaNeue" => &["arial.ttf", "segoeui.ttf", "calibri.ttf"],
        "HelveticaNeue-Medium" | "HelveticaNeue-Bold" => {
            &["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf", "arial.ttf"]
        }
        "ArialNarrow" => &["arialn.ttf", "bahnschrift.ttf", "arial.ttf"],
        "Menlo-Bold" => &["consolab.ttf", "consola.ttf", "courbd.ttf", "arialbd.ttf"],
        _ => &["arialbd.ttf", "arial.ttf", "consola.ttf"],
    }
}

fn get_loaded_font(font_name: &str) -> Option<LoadedFont> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<&'static [u8]>>>> = OnceLock::new();
    let map_mutex = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(cached) = map_mutex.lock().get(font_name).copied() {
        return cached.map(|bytes| LoadedFont { bytes });
    }

    let mut found: Option<&'static [u8]> = None;
    let dirs = font_search_dirs();
    'outer: for file in candidate_files_for(font_name) {
        for dir in &dirs {
            let p = dir.join(file);
            if let Ok(raw) = std::fs::read(&p) {
                if TtfFace::parse(&raw, 0).is_ok() {
                    let leaked: &'static [u8] = Box::leak(raw.into_boxed_slice());
                    found = Some(leaked);
                    break 'outer;
                }
            }
        }
    }
    map_mutex.lock().insert(font_name.to_owned(), found);
    found.map(|bytes| LoadedFont { bytes })
}

struct ContourCollector<M: Fn(f64, f64) -> Pt> {
    map_fn: M,
    contours: Vec<Vec<Pt>>,
    cur: Pt,
}

impl<M: Fn(f64, f64) -> Pt> OutlineBuilder for ContourCollector<M> {
    fn move_to(&mut self, x: f32, y: f32) {
        let p = (self.map_fn)(x as f64, y as f64);
        self.cur = p;
        self.contours.push(vec![p]);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = (self.map_fn)(x as f64, y as f64);
        self.cur = p;
        if let Some(c) = self.contours.last_mut() {
            c.push(p);
        }
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let p0 = self.cur;
        let c1 = (self.map_fn)(x1 as f64, y1 as f64);
        let p3 = (self.map_fn)(x as f64, y as f64);
        let len = (c1.x - p0.x).hypot(c1.y - p0.y) + (p3.x - c1.x).hypot(p3.y - c1.y);
        let steps = ((len * 4.0).sqrt().ceil() as usize).clamp(1, 64);
        if let Some(c) = self.contours.last_mut() {
            for k in 1..=steps {
                let t = (k as f64) / (steps as f64);
                let u = 1.0 - t;
                c.push(Pt {
                    x: u * u * p0.x + 2.0 * u * t * c1.x + t * t * p3.x,
                    y: u * u * p0.y + 2.0 * u * t * c1.y + t * t * p3.y,
                });
            }
        }
        self.cur = p3;
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let p0 = self.cur;
        let c1 = (self.map_fn)(x1 as f64, y1 as f64);
        let c2 = (self.map_fn)(x2 as f64, y2 as f64);
        let p3 = (self.map_fn)(x as f64, y as f64);
        let len = (c1.x - p0.x).hypot(c1.y - p0.y)
            + (c2.x - c1.x).hypot(c2.y - c1.y)
            + (p3.x - c2.x).hypot(p3.y - c2.y);
        let steps = ((len * 4.0).sqrt().ceil() as usize).clamp(1, 64);
        if let Some(c) = self.contours.last_mut() {
            for k in 1..=steps {
                let t = (k as f64) / (steps as f64);
                let u = 1.0 - t;
                c.push(Pt {
                    x: u * u * u * p0.x
                        + 3.0 * u * u * t * c1.x
                        + 3.0 * u * t * t * c2.x
                        + t * t * t * p3.x,
                    y: u * u * u * p0.y
                        + 3.0 * u * u * t * c1.y
                        + 3.0 * u * t * t * c2.y
                        + t * t * t * p3.y,
                });
            }
        }
        self.cur = p3;
    }

    fn close(&mut self) {}
}

struct PlacedGlyph {
    glyph_id: GlyphId,
    pen_x: f64,
}

fn layout_ttf(
    ttf: &TtfFace<'_>,
    ab: Option<&FontRef<'_>>,
    size: f64,
    text: &str,
    tracking: f64,
    out: Option<&mut Vec<PlacedGlyph>>,
) -> f64 {
    let upem = (ttf.units_per_em() as f64).max(1.0);
    let sc = size / upem;
    let mut pen = 0.0;
    let mut prev_ab: Option<ab_glyph::GlyphId> = None;
    let mut out_vec = out;

    for ch in text.chars() {
        let gid = ttf.glyph_index(ch).unwrap_or(GlyphId(0));
        if let Some(ab_font) = ab {
            let cur_ab = ab_font.glyph_id(ch);
            if let Some(prev) = prev_ab {
                pen += ab_font.as_scaled(size as f32).kern(prev, cur_ab) as f64;
            }
            prev_ab = Some(cur_ab);
        }
        if let Some(ref mut vec) = out_vec {
            vec.push(PlacedGlyph {
                glyph_id: gid,
                pen_x: pen,
            });
        }
        let adv = ttf.glyph_hor_advance(gid).unwrap_or((upem * 0.5) as u16) as f64;
        pen += sc * adv + tracking;
    }
    pen
}

/// 5x7 dot-matrix glyph table used by Date Back (`dots`/`data`/`perfs`), Eastman/Ilford/CineStill 135,
/// Fuji 120, and as procedural fallback if `%WINDIR%\Fonts` is unavailable.
pub fn glyph5x7(ch: char) -> Option<[u8; 7]> {
    let c = ch.to_ascii_uppercase();
    let rows = match ch {
        'm' => [0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11],
        'v' => [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04],
        's' => [0x00, 0x00, 0x0E, 0x10, 0x0E, 0x01, 0x1E],
        _ => match c {
            '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
            '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
            '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
            '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
            '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
            '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
            '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
            '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
            '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
            '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
            'A' => [0x0E, 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11],
            'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
            'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
            'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
            'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
            'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
            'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
            'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
            'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
            'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
            'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
            'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
            'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
            'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
            'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
            'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
            'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
            'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
            'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
            'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
            'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
            'Y' => [0x11, 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04],
            'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
            '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
            '/' => [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x00],
            '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
            '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
            ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
            '\'' => [0x0C, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
            '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
            ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
            _ => return None,
        },
    };
    Some(rows)
}

pub fn text_width(font_name: &str, size: f64, text: &str, tracking: f64) -> f64 {
    if let Some(loaded) = get_loaded_font(font_name) {
        if let Ok(ttf) = TtfFace::parse(loaded.bytes, 0) {
            let ab = FontRef::try_from_slice(loaded.bytes).ok();
            return layout_ttf(&ttf, ab.as_ref(), size, text, tracking, None);
        }
    }
    // Procedural fallback width (~0.62 em per character):
    let n = text.chars().count();
    (n as f64) * (0.62 * size + tracking)
}

pub struct Bitmap {
    w: usize,
    h: usize,
    px: Vec<f32>,
}

impl Bitmap {
    pub fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![0.0; w * h],
        }
    }

    pub fn fill_polygon(&mut self, xy: &[f64], m: &Affine, gain: f64) {
        let mut c = Vec::with_capacity(xy.len() / 2);
        let mut k = 0;
        while k + 1 < xy.len() {
            let (x, y) = m.apply(xy[k], xy[k + 1]);
            c.push(Pt { x, y });
            k += 2;
        }
        self.fill(&[c], gain);
    }

    pub fn fill_ellipse(&mut self, cx: f64, cy: f64, rx: f64, ry: f64, m: &Affine, gain: f64) {
        let (x0, y0) = m.apply(cx, cy);
        let (x1, y1) = m.apply(cx + rx, cy + ry);
        let rpx = (x1 - x0).abs().max((y1 - y0).abs()) + 1.0;
        let cos_arg = (1.0 - 0.02 / rpx).clamp(-1.0, 1.0);
        let angle_step = cos_arg.acos().max(1e-4);
        let n = ((std::f64::consts::PI / angle_step).ceil() as usize).clamp(16, 1024);
        let mut c = Vec::with_capacity(n);
        for k in 0..n {
            let a = 2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
            let (x, y) = m.apply(cx + rx * a.cos(), cy + ry * a.sin());
            c.push(Pt { x, y });
        }
        self.fill(&c_slice_one(c), gain);
    }

    pub fn fill_text(
        &mut self,
        font_name: &str,
        size: f64,
        text: &str,
        tracking: f64,
        glyph_x: f64,
        m: &Affine,
        gain: f64,
    ) {
        if let Some(loaded) = get_loaded_font(font_name) {
            if let Ok(ttf) = TtfFace::parse(loaded.bytes, 0) {
                let ab = FontRef::try_from_slice(loaded.bytes).ok();
                let mut placed = Vec::new();
                layout_ttf(&ttf, ab.as_ref(), size, text, tracking, Some(&mut placed));
                let upem = (ttf.units_per_em() as f64).max(1.0);
                let sc = size / upem;
                let mut all_contours = Vec::new();
                for p in &placed {
                    if p.glyph_id.0 == 0 {
                        continue;
                    }
                    let pen_x = p.pen_x;
                    let mut collector = ContourCollector {
                        map_fn: |gx: f64, gy: f64| {
                            let (x, y) = m.apply(pen_x + gx * sc * glyph_x, -gy * sc);
                            Pt { x, y }
                        },
                        contours: Vec::new(),
                        cur: Pt { x: 0.0, y: 0.0 },
                    };
                    ttf.outline_glyph(p.glyph_id, &mut collector);
                    all_contours.extend(collector.contours);
                }
                self.fill(&all_contours, gain);
                return;
            }
        }

        // Built-in procedural 5x7 fallback so headless/minimal containers still render legible edge print:
        let cap = 0.714 * size;
        let cell_h = cap / 7.0;
        let cell_w = cell_h * glyph_x;
        let mut pen = 0.0;
        for ch in text.chars() {
            if let Some(rows) = glyph5x7(ch) {
                for (row, &bits) in rows.iter().enumerate() {
                    for col in 0..5 {
                        if (bits & (0x10 >> col)) != 0 {
                            let x0 = pen + (col as f64) * cell_w;
                            let x1 = x0 + cell_w * 1.04;
                            let y0 = -((7 - row) as f64) * cell_h;
                            let y1 = y0 + cell_h * 1.04;
                            self.fill_polygon(&[x0, y0, x1, y0, x1, y1, x0, y1], m, gain);
                        }
                    }
                }
            }
            pen += 0.62 * size + tracking;
        }
    }

    pub fn coverage(&self) -> Vec<f32> {
        self.px
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() * (1.0 / 255.0))
            .collect()
    }

    fn fill(&mut self, contours: &[Vec<Pt>], gain: f64) {
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for c in contours {
            for p in c {
                xmin = xmin.min(p.x);
                xmax = xmax.max(p.x);
                ymin = ymin.min(p.y);
                ymax = ymax.max(p.y);
            }
        }
        if !(xmax > xmin) || !(ymax > ymin) {
            return;
        }
        let w_isize = self.w as isize;
        let h_isize = self.h as isize;
        let bx0 = (xmin.floor() as isize).clamp(0, w_isize) as usize;
        let bx1 = ((xmax.ceil() as isize) + 1).clamp(0, w_isize) as usize;
        let by0 = (ymin.floor() as isize).clamp(0, h_isize) as usize;
        let by1 = ((ymax.ceil() as isize) + 1).clamp(0, h_isize) as usize;
        let bw = bx1.saturating_sub(bx0);
        let bh = by1.saturating_sub(by0);
        if bw == 0 || bh == 0 {
            return;
        }
        let stride = bw + 3;
        let mut acc = vec![0.0f32; stride * bh];

        let mut add_line = |p0: Pt, p1: Pt| {
            let mut x0 = (p0.x - (bx0 as f64)).clamp(0.0, bw as f64);
            let mut y0 = p0.y - (by0 as f64);
            let mut x1 = (p1.x - (bx0 as f64)).clamp(0.0, bw as f64);
            let mut y1 = p1.y - (by0 as f64);
            if y0 == y1 {
                return;
            }
            let mut dir = 1.0_f64;
            if y0 > y1 {
                std::mem::swap(&mut x0, &mut x1);
                std::mem::swap(&mut y0, &mut y1);
                dir = -1.0;
            }
            let dxdy = (x1 - x0) / (y1 - y0);
            let mut x = x0;
            if y0 < 0.0 {
                x -= y0 * dxdy;
            }
            let ys = (y0.floor() as isize).max(0) as usize;
            let ye = (y1.ceil() as isize).clamp(0, bh as isize) as usize;
            for y in ys..ye {
                let row = &mut acc[y * stride..(y + 1) * stride];
                let dy = ((y + 1) as f64).min(y1) - (y as f64).max(y0);
                let xnext = x + dxdy * dy;
                let d = dy * dir;
                let xa = x.min(xnext);
                let xb = x.max(xnext);
                let xaf = xa.floor();
                let xai = xaf as usize;
                let xbc = xb.ceil();
                let xbi = xbc as usize;
                if xbi <= xai + 1 {
                    let xmf = 0.5 * (x + xnext) - xaf;
                    row[xai] += (d - d * xmf) as f32;
                    row[xai + 1] += (d * xmf) as f32;
                } else {
                    let s = 1.0 / (xb - xa);
                    let x0f = xa - xaf;
                    let a0 = 0.5 * s * (1.0 - x0f) * (1.0 - x0f);
                    let x1f = xb - xbc + 1.0;
                    let am = 0.5 * s * x1f * x1f;
                    row[xai] += (d * a0) as f32;
                    if xbi == xai + 2 {
                        row[xai + 1] += (d * (1.0 - a0 - am)) as f32;
                    } else {
                        let a1 = s * (1.5 - x0f);
                        row[xai + 1] += (d * (a1 - a0)) as f32;
                        for xi in (xai + 2)..(xbi - 1) {
                            row[xi] += (d * s) as f32;
                        }
                        let a2 = a1 + ((xbi - xai - 3) as f64) * s;
                        row[xbi - 1] += (d * (1.0 - a2 - am)) as f32;
                    }
                    row[xbi] += (d * am) as f32;
                }
                x = xnext;
            }
        };

        for c in contours {
            if c.len() < 2 {
                continue;
            }
            for i in 0..c.len() {
                add_line(c[i], c[(i + 1) % c.len()]);
            }
        }

        let g = gain.clamp(0.0, 1.0) as f32;
        for y in 0..bh {
            let row = &acc[y * stride..(y + 1) * stride];
            let dst = &mut self.px[(by0 + y) * self.w + bx0..(by0 + y) * self.w + bx0 + bw];
            let mut sum = 0.0f32;
            for x in 0..bw {
                sum += row[x];
                let cov = sum.abs().min(1.0);
                if cov > 0.0 {
                    dst[x] = g * cov + dst[x] * (1.0 - cov);
                }
            }
        }
    }
}

fn c_slice_one(v: Vec<Pt>) -> [Vec<Pt>; 1] {
    [v]
}

/// Separable Gaussian blur with edge-extend clamping (`edge_raster.cpp::soften`).
pub fn soften(img: &mut [f32], w: usize, h: usize, k: &[f32]) {
    let r = (k.len() / 2) as isize;
    if r <= 0 || w == 0 || h == 0 {
        return;
    }
    let w_i = w as isize;
    let h_i = h as isize;
    let mut tmp = vec![0.0f32; img.len()];
    for y in 0..h {
        let src = &img[y * w..(y + 1) * w];
        let dst = &mut tmp[y * w..(y + 1) * w];
        for x in 0..w_i {
            let mut s = 0.0f32;
            for d in -r..=r {
                let xi = (x + d).clamp(0, w_i - 1) as usize;
                s += k[(d + r) as usize] * src[xi];
            }
            dst[x as usize] = s;
        }
    }
    for y in 0..h_i {
        let dst = &mut img[(y as usize) * w..((y as usize) + 1) * w];
        for x in 0..w {
            let mut s = 0.0f32;
            for d in -r..=r {
                let yi = (y + d).clamp(0, h_i - 1) as usize;
                s += k[(d + r) as usize] * tmp[yi * w + x];
            }
            dst[x] = s;
        }
    }
}
