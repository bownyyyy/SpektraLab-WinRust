//! Complete 16-format Film Edge (`strip`/`filed`, 6 gates, `ks65` 120 perfs, Kodak/Fuji/Ilford/CineStill/Cine
//! factory edge lettering, DX barcodes, Fuji stripes), `Light Leak` (`Band`/`Wash`/`Spot` + `Edge Burn`),
//! and 4 Date Back faces (`LCD`, `Dots`, `Data`, `Perfs`).
//! Exact 1:1 port of `overscan.cpp`.

use spk_contracts::blob::SpkrBlob;
use spk_contracts::SpkError;

use crate::edge_raster::{glyph5x7, soften, text_width, Affine, Bitmap};
use crate::setup::colour::Colour;
use crate::setup::params::Params;
use crate::setup::printing::MIDGRAY;
use crate::setup::spectral::standard_illuminant;

pub const P_CW: usize = 0;
pub const P_CH: usize = 1;
pub const P_PX: usize = 2;
pub const P_FW: usize = 3;
pub const P_FH: usize = 4;
pub const P_A00: usize = 5;
pub const P_A01: usize = 6;
pub const P_A10: usize = 7;
pub const P_A11: usize = 8;
pub const P_CS: usize = 9;
pub const P_CT: usize = 10;
pub const P_CU: usize = 11;
pub const P_CV: usize = 12;
pub const P_VERTICAL: usize = 13;
pub const P_GS0: usize = 14;
pub const P_GT0: usize = 15;
pub const P_GW: usize = 16;
pub const P_GH: usize = 17;
pub const P_CORNER: usize = 18;
pub const P_PENUMBRA: usize = 19;
pub const P_WOB_A: usize = 20;
pub const P_WOB_PH: usize = 32;
pub const P_FILM_W: usize = 44;
pub const P_FOG_AMP: usize = 45;
pub const P_FOG_WIDTH: usize = 46;
pub const P_FOG_SEED: usize = 47;
pub const P_FOG_PERIOD: usize = 48;
pub const P_FOG_R: usize = 49;
pub const P_N_LEAKS: usize = 52;
pub const P_PERFORATED: usize = 83;
pub const P_PERF_PITCH: usize = 84;
pub const P_PERF_W: usize = 85;
pub const P_PERF_H: usize = 86;
pub const P_PERF_EDGE: usize = 87;
pub const P_PERF_R: usize = 88;
pub const P_PERF_PHASE: usize = 89;
pub const P_HOLE_C: usize = 90;
pub const P_FLARE_AMP: usize = 93;
pub const P_FLARE_WIDTH: usize = 94;
pub const P_GATE_R: usize = 95;
pub const P_N_Q: usize = 99;
pub const P_Q: usize = 100;
pub const P_ROUGH_AMP: usize = 180;
pub const P_ROUGH_PERIOD: usize = 181;
pub const P_ROUGH_SEED: usize = 182;
pub const P_HOLES_LIGHT: usize = 183;
pub const P_LIGHT_R: usize = 184;
pub const P_PERF_SEED: usize = 187;
pub const P_LIGHT_FALL: usize = 188;
pub const P_LIGHT_DIR: usize = 189;
pub const P_WALL_T: usize = 190;
pub const P_WALL_VS: usize = 191;
pub const P_WALL_VT: usize = 192;
pub const P_WALL_PAR: usize = 193;
pub const P_BASE_R: usize = 194;
pub const P_WALL_GLOW: usize = 197;
pub const P_WALL_SCATTER: usize = 198;
pub const P_CARRIER: usize = 199;
pub const P_LEAKS: usize = 200;
pub const P_PAIR_ADV: usize = 260;
pub const P_LEAK_KIND: usize = 261;
pub const P_LEAK_AMP: usize = 262;
pub const P_LEAK_SC: usize = 263;
pub const P_LEAK_ST: usize = 264;
pub const P_LEAK_EDGE: usize = 265;
pub const P_LEAK_SIG_A: usize = 266;
pub const P_LEAK_SIG_B: usize = 267;
pub const P_LEAK_DIR: usize = 268;
pub const P_LEAK_TILT: usize = 269;
pub const P_LEAK_FRONT: usize = 270;
pub const P_LEAK_LAMBDA: usize = 271;
pub const P_LEAK_LEN: usize = 272;
pub const P_LEAK_CORE: usize = 273;
pub const P_LEAK_REAR_R: usize = 274;
pub const P_LEAK_FRONT_R: usize = 277;
pub const P_FALLOFF: usize = 280;
pub const P_FALLOFF_F: usize = 281;
pub const P_FALLOFF_N: usize = 282;
pub const P_PERF_DT: usize = 283;
pub const P_EDGE_S: usize = 284;
pub const P_EDGE_L: usize = 286;
pub const P_EDGE_U: usize = 288;
pub const P_EDGE_K: usize = 290;
pub const P_EDGE_PH: usize = 292;
pub const P_EDGE_JIT: usize = 296;
pub const P_EDGE_CORE: usize = 297;
pub const P_EDGE_P0: usize = 298;
pub const P_EDGE_P1: usize = 299;
pub const P_EDGE_PA: usize = 300;
pub const P_EDGE_SHIFT: usize = 301;
pub const P_EDGE_TAIL: usize = 302;
pub const P_EDGE_TLEN: usize = 303;
pub const P_PERF_SHAPE: usize = 304;
pub const P_PERF_ROWS: usize = 305;
pub const P_PERF_RMIN: usize = 306;
pub const P_PERF_RMAX: usize = 307;
pub const P_PERF_JIT: usize = 308;
pub const P_NB_PREV: usize = 309;
pub const P_NB_NEXT: usize = 310;
pub const P_EDGE_AMP: usize = 311;
pub const P_EDGE_FRONT: usize = 312;
pub const P_COUNT: usize = 313;

const MAX_LEAKS: usize = 12;
const CARRIER_MM: f64 = 0.40;
pub const PAIR_ADVANCE_MM: f64 = 19.0;
const MAX_QUADS: usize = 8;

struct Rng {
    s: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { s: seed }
    }

    fn next(&mut self) -> u64 {
        self.s = self.s.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    fn uni(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }

    fn uni_range(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.uni()
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uni().max(1e-12);
        let u2 = self.uni();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn stream_seed(seed: u64, level: u64, purpose: u64) -> u64 {
    seed.wrapping_mul(0x9E3779B97F4A7C15)
        ^ (level << 40)
        ^ (purpose << 20)
        ^ 0xD1B54A32D192ED03
}

const LVL_CAMERA: u64 = 2;
const LVL_FRAME: u64 = 3;

#[derive(Clone, Copy)]
pub struct FormatSpec {
    pub name: &'static str,
    pub film_w: f64,
    pub across: f64,
    pub along: f64,
    pub perforated: bool,
    pub families: &'static str,
}

pub const FORMATS: [FormatSpec; 16] = [
    FormatSpec { name: "135", film_w: 35.0, across: 24.3, along: 36.25, perforated: true, families: "square" },
    FormatSpec { name: "135_half", film_w: 35.0, across: 24.0, along: 18.0, perforated: true, families: "square" },
    FormatSpec { name: "120_645", film_w: 61.0, across: 56.0, along: 41.5, perforated: false, families: "eared rounded" },
    FormatSpec { name: "120_6x6", film_w: 61.0, across: 56.0, along: 56.0, perforated: false, families: "kicked square" },
    FormatSpec { name: "120_6x7", film_w: 61.0, across: 56.0, along: 69.5, perforated: false, families: "square" },
    FormatSpec { name: "120_6x8", film_w: 61.0, across: 56.0, along: 76.0, perforated: false, families: "shouldered" },
    FormatSpec { name: "120_6x9", film_w: 61.0, across: 56.0, along: 84.0, perforated: false, families: "square" },
    FormatSpec { name: "135_xpan", film_w: 35.0, across: 24.0, along: 65.0, perforated: true, families: "square" },
    FormatSpec { name: "120_6x12", film_w: 61.0, across: 56.0, along: 112.0, perforated: false, families: "square" },
    FormatSpec { name: "120_6x17", film_w: 61.0, across: 56.0, along: 168.0, perforated: false, families: "square" },
    FormatSpec { name: "135_sprocket", film_w: 35.0, across: 36.0, along: 72.0, perforated: true, families: "square" },
    FormatSpec { name: "8_super", film_w: 7.976, across: 5.79, along: 4.01, perforated: false, families: "rounded" },
    FormatSpec { name: "16_super", film_w: 15.95, across: 12.35, along: 7.50, perforated: false, families: "square" },
    FormatSpec { name: "35_4perf", film_w: 35.0, across: 24.89, along: 18.67, perforated: false, families: "square" },
    FormatSpec { name: "65_5perf", film_w: 64.97, across: 52.63, along: 23.01, perforated: false, families: "square" },
    FormatSpec { name: "65_15perf", film_w: 64.97, across: 52.63, along: 70.41, perforated: false, families: "square" },
];

pub fn find_format(name: &str) -> Option<&'static FormatSpec> {
    FORMATS.iter().find(|f| f.name == name)
}

fn is_120(f: &FormatSpec) -> bool {
    f.name.starts_with("120_")
}

fn normal_lens_mm(name: &str) -> f64 {
    match name {
        "135" => 50.0,
        "135_half" => 30.0,
        "135_xpan" => 45.0,
        "135_sprocket" => 30.0,
        "120_645" => 75.0,
        "120_6x6" => 80.0,
        "120_6x7" => 90.0,
        "120_6x8" | "120_6x9" => 105.0,
        "120_6x12" | "120_6x17" => 90.0,
        "8_super" => 7.0,
        "16_super" => 15.0,
        "35_4perf" => 32.0,
        "65_5perf" => 65.0,
        "65_15perf" => 80.0,
        _ => 50.0,
    }
}

const KS_PITCH: f64 = 4.75;
const KS_ALONG: f64 = 1.981;
const KS_ACROSS: f64 = 2.794;
const KS_RADIUS: f64 = 0.51;
const KS_EDGE: f64 = 2.97 - (64.97 - 61.0) / 2.0;

#[derive(Clone, Copy)]
struct CineSpec {
    name: &'static str,
    pitch: f64,
    hole_along: f64,
    hole_across: f64,
    hole_edge: f64,
    hole_r: f64,
    shape: i32,
    rows: i32,
    perfs: i32,
    aspect_long: i32,
    aspect_short: i32,
    guided: f64,
    mech: f64,
    t_tol: f64,
    reg: f64,
    adv_err: f64,
    r_min: f64,
    r_max: f64,
    jit: f64,
    single_frame: bool,
    at_line: bool,
}

const CINE_SPECS: [CineSpec; 5] = [
    CineSpec { name: "8_super", pitch: 4.234, hole_along: 1.143, hole_across: 0.914, hole_edge: 0.51, hole_r: 0.13, shape: 0, rows: 1, perfs: 1, aspect_long: 3, aspect_short: 2, guided: 1.47, mech: 0.25, t_tol: 0.025, reg: 0.08, adv_err: 0.02, r_min: 0.08, r_max: 0.18, jit: 0.5, single_frame: false, at_line: false },
    CineSpec { name: "16_super", pitch: 7.605, hole_along: 1.270, hole_across: 1.829, hole_edge: 0.902, hole_r: 0.25, shape: 0, rows: 2, perfs: 1, aspect_long: 16, aspect_short: 9, guided: 2.825, mech: 0.35, t_tol: 0.04, reg: 0.04, adv_err: 0.015, r_min: 0.18, r_max: 0.32, jit: 0.75, single_frame: false, at_line: true },
    CineSpec { name: "35_4perf", pitch: 4.740, hole_along: 1.854, hole_across: 2.794, hole_edge: 2.01, hole_r: 0.127, shape: 1, rows: 0, perfs: 4, aspect_long: 3, aspect_short: 2, guided: 0.0, mech: 0.5, t_tol: 0.05, reg: 0.03, adv_err: 0.01, r_min: 0.05, r_max: 0.20, jit: 1.0, single_frame: true, at_line: false },
    CineSpec { name: "65_5perf", pitch: KS_PITCH, hole_along: KS_ALONG, hole_across: KS_ACROSS, hole_edge: 2.97, hole_r: KS_RADIUS, shape: 0, rows: 0, perfs: 5, aspect_long: 20, aspect_short: 9, guided: 0.0, mech: 0.5, t_tol: 0.05, reg: 0.03, adv_err: 0.01, r_min: 0.3, r_max: 0.6, jit: 1.0, single_frame: true, at_line: false },
    CineSpec { name: "65_15perf", pitch: KS_PITCH, hole_along: KS_ALONG, hole_across: KS_ACROSS, hole_edge: 2.97, hole_r: KS_RADIUS, shape: 0, rows: 0, perfs: 15, aspect_long: 4, aspect_short: 3, guided: 0.0, mech: 0.5, t_tol: 0.05, reg: 0.03, adv_err: 0.01, r_min: 0.3, r_max: 0.6, jit: 1.0, single_frame: true, at_line: false },
];

fn find_cine(f: &FormatSpec) -> Option<&'static CineSpec> {
    CINE_SPECS.iter().find(|c| c.name == f.name)
}

fn cine_small(cine: Option<&CineSpec>) -> f64 {
    cine.map_or(1.0, |c| (2.0 * c.mech).min(1.0))
}

#[derive(Clone, Debug, Default)]
pub struct GateQuad {
    pub pts: [f64; 8],
    pub round: f64,
    pub sign: f64,
}

#[derive(Clone, Debug, Default)]
pub struct SpoolLeak {
    pub s: f64,
    pub side: f64,
    pub amp: f64,
    pub sig_s: f64,
    pub sig_t: f64,
}

#[derive(Clone, Debug, Default)]
pub struct BigLeak {
    pub kind: i32,
    pub amp: f64,
    pub sc: f64,
    pub st: f64,
    pub edge: i32,
    pub sig_a: f64,
    pub sig_b: f64,
    pub dir: f64,
    pub tilt: f64,
    pub front: f64,
    pub lambda: f64,
    pub len: f64,
    pub core: f64,
    pub e_amp: f64,
    pub e_front: f64,
    pub e_str: [f64; 2],
    pub e_len: [f64; 2],
    pub e_und: [f64; 2],
    pub e_k: [f64; 2],
    pub e_ph: [f64; 4],
    pub e_jit: f64,
    pub e_core: f64,
    pub e_p0: f64,
    pub e_p1: f64,
    pub e_pa: f64,
    pub e_shift: f64,
}

#[derive(Clone, Debug, Default)]
pub struct OverscanLayout {
    pub valid: bool,
    pub format: String,
    pub px: f64,
    pub frame_w: u32,
    pub frame_h: u32,
    pub canvas_w: u32,
    pub canvas_h: u32,
    pub vertical: bool,
    pub a_mat: [f64; 4],
    pub cs: f64,
    pub ct: f64,
    pub cu: f64,
    pub cv: f64,
    pub scan_rot: f64,
    pub film_w: f64,
    pub gate_s0: f64,
    pub gate_t0: f64,
    pub gate_along: f64,
    pub gate_across: f64,
    pub corner: f64,
    pub penumbra: f64,
    pub gate_r: [f64; 4],
    pub top_recess: f64,
    pub wob_a: [[f64; 3]; 4],
    pub wob_ph: [[f64; 3]; 4],
    pub quads: Vec<GateQuad>,
    pub rough_amp: f64,
    pub rough_period: f64,
    pub rough_seed: u32,
    pub perforated: bool,
    pub holes: bool,
    pub cine: bool,
    pub perf_pitch: f64,
    pub perf_w: f64,
    pub perf_h: f64,
    pub perf_edge: f64,
    pub perf_r: f64,
    pub perf_phase: f64,
    pub perf_dt: f64,
    pub perf_shape: i32,
    pub perf_rows: i32,
    pub perf_rmin: f64,
    pub perf_rmax: f64,
    pub perf_jit: f64,
    pub nb_prev: f64,
    pub nb_next: f64,
    pub pair_adv: f64,
    pub holes_light: bool,
    pub carrier_open: bool,
    pub carrier_none: bool,
    pub fog_amp: f64,
    pub fog_width: f64,
    pub fog_seed: u32,
    pub fog_period: f64,
    pub fog_rgb: [f64; 3],
    pub date_rgb: [f64; 3],
    pub edge_rgb: [f64; 3],
    pub stripes: bool,
    pub stripe_g_rgb: [f64; 3],
    pub stripe_r_rgb: [f64; 3],
    pub leaks: Vec<SpoolLeak>,
    pub flare_amp: f64,
    pub flare_width: f64,
    pub hole_cmy: [f64; 3],
    pub light_rgb: [f64; 3],
    pub light_fall: f64,
    pub light_dir: f64,
    pub perf_seed: u32,
    pub wall_t: f64,
    pub wall_tilt: [f64; 2],
    pub wall_parallax: f64,
    pub wall_glow: f64,
    pub wall_scatter: f64,
    pub base_rgb: [f64; 3],
    pub falloff: f64,
    pub falloff_f: f64,
    pub falloff_n: f64,
    pub leak: BigLeak,
    pub leak_rear_rgb: [f64; 3],
    pub leak_front_rgb: [f64; 3],
}

fn film_and_gate(
    fmt: &FormatSpec,
    cine: Option<&CineSpec>,
    gate_across: f64,
    rc: &mut Rng,
    rf: &mut Rng,
) -> (f64, f64) {
    if let Some(c) = cine {
        let _ = rc.uni();
        let film_w = fmt.film_w;
        let t_off = rc.uni_range(-c.t_tol, c.t_tol) + rf.normal() * 0.025 * cine_small(Some(c));
        let guided = if c.guided <= 0.0 {
            0.5 * (film_w - gate_across)
        } else if c.rows == 2 {
            film_w - c.guided - gate_across
        } else {
            c.guided
        };
        (film_w, guided + t_off)
    } else {
        let film_w = fmt.film_w + if fmt.perforated { 0.0 } else { rc.uni_range(-0.15, 0.15) };
        let t_off = if fmt.perforated {
            rc.uni_range(-0.10, 0.10)
        } else {
            rc.uni_range(-0.45, 0.45)
        } + rf.normal() * 0.025;
        (film_w, 0.5 * (film_w - gate_across) + t_off)
    }
}

fn light_weights(
    colour: &Colour,
    blob: &SpkrBlob,
    sens: &[f64],
    ref_ill: &str,
    kelvin: f64,
    guide: bool,
    t_layer: [f64; 3],
) -> [f64; 3] {
    let wl = colour.wavelengths();
    let name = format!("BB{}", kelvin.round() as i64);
    let (Ok(l_sd), Ok(l_ref)) = (
        standard_illuminant(colour, blob, &name),
        standard_illuminant(colour, blob, ref_ill),
    ) else {
        return [1.0, 0.5, 0.0];
    };
    let mut num = [0.0; 3];
    let mut den = [0.0; 3];
    for i in 0..wl.len() {
        let mut f = 1.0;
        if guide && (420.0..=600.0).contains(&wl[i]) {
            f = 1.0 - 0.95 * (-((wl[i] - 525.0) / 35.0).powi(2)).exp();
        }
        for c in 0..3 {
            let s = sens[3 * i + c];
            if s.is_finite() {
                num[c] += l_sd[i] * f * s;
                den[c] += l_ref[i] * s;
            }
        }
    }
    let mut out = [0.0; 3];
    let mut m = 0.0_f64;
    for c in 0..3 {
        out[c] = if den[c] > 0.0 {
            t_layer[c] * num[c] / den[c]
        } else {
            0.0
        };
        m = m.max(out[c]);
    }
    if m > 0.0 {
        for v in &mut out {
            *v /= m;
        }
    }
    out
}

fn gate_shape(l: &mut OverscanLayout, family: &str, perforated: bool, rc: &mut Rng) {
    if family == "shouldered" {
        l.gate_t0 = rc.uni_range(1.10, 1.35) + (l.gate_t0 - 0.5 * (l.film_w - l.gate_across));
    }
    let (s0, t0, gw, gh) = (l.gate_s0, l.gate_t0, l.gate_along, l.gate_across);
    let mut push_quad = |pts: &[f64], round: f64, sign: f64| {
        if l.quads.len() >= MAX_QUADS {
            return;
        }
        let mut q = GateQuad {
            pts: [0.0; 8],
            round,
            sign,
        };
        for (i, &v) in pts.iter().take(8).enumerate() {
            q.pts[i] = v;
        }
        if pts.len() == 6 {
            q.pts[6] = q.pts[4];
            q.pts[7] = q.pts[5];
        }
        l.quads.push(q);
    };

    if family == "rounded" {
        let r = rc.uni_range(0.42, 0.62);
        for ri in &mut l.gate_r {
            *ri = (r + rc.uni_range(-0.08, 0.08)).max(0.2);
        }
    } else if family == "eared" {
        for ri in &mut l.gate_r {
            *ri = rc.uni_range(0.02, 0.08);
        }
        for top in [true, false] {
            let te = if top { t0 } else { t0 + gh };
            let out = if top { -1.0 } else { 1.0 };
            let depth = rc.uni_range(0.48, 0.65);
            let ea = rc.uni_range(0.0, 0.05);
            let eb = rc.uni_range(0.0, 0.05);
            let la = rc.uni_range(1.5, 2.2);
            let lb = rc.uni_range(1.5, 2.2);
            push_quad(
                &[
                    s0 + ea + la,
                    te + out * 1.0,
                    s0 + gw - eb - lb,
                    te + out * 1.0,
                    s0 + gw - eb - lb,
                    te - out * depth,
                    s0 + ea + la,
                    te - out * depth,
                ],
                0.0,
                -1.0,
            );
            let ra = (la * la + depth * depth) / (2.0 * depth);
            let rb = (lb * lb + depth * depth) / (2.0 * depth);
            push_quad(&[s0 + ea + la, te + out * (ra - depth), ra, ra], 0.0, -2.0);
            push_quad(
                &[s0 + gw - eb - lb, te + out * (rb - depth), rb, rb],
                0.0,
                -2.0,
            );
        }
    } else if family == "shouldered" {
        for ri in &mut l.gate_r {
            *ri = rc.uni_range(0.04, 0.12);
        }
        l.gate_r[0] = rc.uni_range(0.28, 0.5);
        l.gate_r[1] = rc.uni_range(0.28, 0.5);
        let ea = rc.uni_range(3.1, 3.8);
        let eb = rc.uni_range(3.1, 3.8);
        let depth = rc.uni_range(1.35, 1.6);
        let steep = rc.uni_range(0.35, 0.45);
        let knee = rc.uni_range(0.3, 0.4);
        let leg = rc.uni_range(2.0, 2.6);
        let round = 0.03;
        let te = t0;
        let out = -1.0;
        let d_in = knee * depth - round;
        let ext = 1.0;
        let k = steep / (knee * depth).max(1e-3);
        let sa_in = s0 + ea + steep - round;
        let sb_in = s0 + gw - eb - steep + round;
        let sa_out = s0 + ea - k * ext + round;
        let sb_out = s0 + gw - eb + k * ext - round;
        push_quad(
            &[
                sa_out,
                te + out * ext,
                sb_out,
                te + out * ext,
                sb_in,
                te - out * d_in,
                sa_in,
                te - out * d_in,
            ],
            round,
            -1.0,
        );
        let d0 = knee * depth - 0.05;
        let d1 = depth;
        let a0 = steep - 0.03;
        let a1 = steep + leg;
        push_quad(
            &[
                s0 + ea + a0,
                te - out * d0,
                s0 + gw - eb - a0,
                te - out * d0,
                s0 + gw - eb - a1,
                te - out * d1,
                s0 + ea + a1,
                te - out * d1,
            ],
            0.02,
            -1.0,
        );
        l.top_recess = depth;
    } else if family == "kicked" {
        for ri in &mut l.gate_r {
            *ri = rc.uni_range(0.02, 0.10);
        }
        let first = (rc.uni_range(0.0, 4.0) as usize) % 4;
        for j in 0..2 {
            let add = usize::from(rc.uni() < 0.3);
            let c = (first + 2 * j + add) % 4;
            let right = c == 1 || c == 2;
            let bottom = c == 2 || c == 3;
            let sc = if right { s0 + gw } else { s0 };
            let tc = if bottom { t0 + gh } else { t0 };
            let len = rc.uni_range(0.6, 1.0);
            let kick = rc.uni_range(0.14, 0.26);
            let dir = if right { -1.0 } else { 1.0 };
            let out = if bottom { 1.0 } else { -1.0 };
            push_quad(
                &[
                    sc + dir * len,
                    tc - out * 0.05,
                    sc,
                    tc - out * 0.05,
                    sc,
                    tc + out * kick,
                ],
                0.01,
                1.0,
            );
        }
    } else {
        let (lo, hi) = if perforated { (0.10, 0.38) } else { (0.06, 0.32) };
        for ri in &mut l.gate_r {
            *ri = rc.uni_range(lo, hi);
        }
    }

    let nicks = rc.uni_range(0.0, 2.6) as usize;
    for _ in 0..nicks {
        let side = (rc.uni_range(0.0, 4.0) as usize) % 4;
        let sz = rc.uni_range(0.04, 0.12);
        let pos = rc.uni_range(0.08, 0.92);
        let sign = if rc.uni() < 0.5 { 1.0 } else { -1.0 };
        let pts = if side == 0 || side == 2 {
            let te = if side == 0 { t0 } else { t0 + gh };
            let out = (if side == 0 { -1.0 } else { 1.0 }) * sign;
            let sc = s0 + pos * gw;
            [
                sc - sz,
                te,
                sc + sz,
                te,
                sc + rc.uni_range(-0.5, 0.5) * sz,
                te + out * sz,
            ]
        } else {
            let se = if side == 3 { s0 } else { s0 + gw };
            let out = (if side == 3 { -1.0 } else { 1.0 }) * sign;
            let tc = t0 + pos * gh;
            [
                se,
                tc - sz,
                se,
                tc + sz,
                se + out * sz,
                tc + rc.uni_range(-0.5, 0.5) * sz,
            ]
        };
        push_quad(&pts, 0.005, sign);
    }
    l.rough_amp = rc.uni_range(0.003, 0.009);
    l.rough_period = rc.uni_range(0.08, 0.20);
    l.rough_seed = (rc.next() & 0xFFFFFF) as u32;
}

pub fn leak_layout(
    l: &mut OverscanLayout,
    params: &Params,
    fmt: &FormatSpec,
    colour: &Colour,
    blob: &SpkrBlob,
    sens: &[f64],
) -> Result<(), SpkError> {
    let lk = &params.film_render.leak;
    let o = &params.film_render.overscan;
    l.leak = BigLeak::default();
    let edge_on = lk.edge > 0.0;
    if lk.kind == "off" && !edge_on {
        return Ok(());
    }
    let on120 = is_120(fmt);
    let (cam, frm) = if lk.seed != 0 {
        let s = (lk.seed as u32 as u64) | (1u64 << 31);
        (s, s)
    } else {
        (o.camera_seed as u32 as u64, o.frame_seed as u32 as u64)
    };
    let mut rc = Rng::new(stream_seed(cam, LVL_CAMERA, 21));
    let mut rf = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 22));

    let u_kind = rc.uni();
    let u_pos = rc.uni();
    let u_edge = rc.uni();
    let u_width = rc.uni();
    let u_asym = rc.uni();
    let u_tilt = rc.uni();
    let u_front = rc.uni();
    let u_lambda = rc.uni();
    let u_dir = rc.uni();
    let u_len = rc.uni();
    let u_spot_s = rc.uni();
    let u_spot_t = rc.uni();
    let u_spot_r = rc.uni();
    let u_spot_scatter = rc.uni();
    let u_spot_aspect = rc.uni();
    let u_spot_angle = rc.uni();
    let u_spot_rough = rc.uni();
    let u_spot_phase = rc.uni();
    let u_eg_weak = rc.uni();
    let u_eg_len0 = rc.uni();
    let u_eg_len1 = rc.uni();
    let u_eg_k1 = rc.uni();
    let u_eg_k2 = rc.uni();
    let u_eg_ph0 = rc.uni();
    let u_eg_ph1 = rc.uni();
    let u_eg_ph2 = rc.uni();
    let u_eg_ph3 = rc.uni();
    let u_eg_und0 = rc.uni();
    let u_eg_und1 = rc.uni();
    let u_eg_holes = rc.uni();
    let u_eg_front = rc.uni();

    let u_show = rf.uni();
    let u_jit = rf.uni();
    let u_wob = rf.uni();
    let u_wob_t = rf.uni();
    let u_eg_shift = rf.uni();

    let mut kind = match lk.kind.as_str() {
        "band" => 1,
        "wash" => 2,
        "spot" => 3,
        "auto" => {
            if on120 {
                if u_kind < 0.55 {
                    1
                } else if u_kind < 0.85 {
                    2
                } else {
                    3
                }
            } else if u_kind < 0.65 {
                1
            } else {
                2
            }
        }
        _ => 0,
    };

    let n = o.frame_number;
    let roll_w = if n <= 0 {
        1.0
    } else if n <= 2 {
        4.0
    } else if n >= 33 {
        3.0
    } else {
        1.0
    };
    if !(u_show < (lk.rate.clamp(0.0, 1.0) * roll_w).min(1.0)) {
        return Ok(());
    }

    const LEAK_EV0: f64 = 6.0;
    let mut b = BigLeak::default();
    if kind > 0 {
        b.amp = lk.amount.clamp(0.0, 4.0) * MIDGRAY * 2.0_f64.powf(LEAK_EV0 + (2.0 * u_jit - 1.0) * 1.5);
        if !(b.amp > 0.0) {
            kind = 0;
        }
    }
    b.kind = kind;
    if edge_on {
        b.e_amp = lk.edge.clamp(0.0, 4.0) * MIDGRAY * 2.0_f64.powf(LEAK_EV0 + (2.0 * u_jit - 1.0) * 1.5);
    }
    if b.kind == 0 && b.e_amp == 0.0 {
        return Ok(());
    }

    let w_film = l.film_w;
    let along = l.gate_along + l.pair_adv;
    let s_mid = l.gate_s0 + 0.5 * along;
    let cine = find_cine(fmt);
    let small = cine_small(cine);
    let mut wob = (2.0 * u_wob - 1.0) * 1.5;
    if cine.is_some() {
        wob *= small;
    }
    b.edge = if u_edge < 0.5 { 0 } else { 1 };
    b.lambda = (0.45 + 0.65 * u_lambda) * w_film;
    b.tilt = ((2.0 * u_tilt - 1.0) * 6.0_f64.to_radians()).tan();
    let cam_front = if kind == 1 { 0.3 + 0.4 * u_front } else { 0.0 };
    b.front = if lk.front >= 0.0 { lk.front.clamp(0.0, 1.0) } else { cam_front };
    b.e_front = if lk.front >= 0.0 { lk.front.clamp(0.0, 1.0) } else { 0.1 * u_eg_front };

    if kind == 1 {
        let mut width = 5.0 + 9.0 * u_width;
        if cine.is_some() {
            width *= small;
        }
        let asym = 0.2 + 0.6 * u_asym;
        b.sc = s_mid + (2.0 * u_pos - 1.0) * 0.45 * along + wob;
        b.sig_a = 0.5 * asym * width;
        b.sig_b = 0.5 * (1.0 - asym) * width;
        b.dir = if u_dir < 0.5 { -1.0 } else { 1.0 };
        b.core = 0.12 * width;
    } else if kind == 2 {
        b.dir = if u_dir < 0.5 { 1.0 } else { -1.0 };
        b.sc = (if b.dir > 0.0 { l.gate_s0 } else { l.gate_s0 + along }) + wob;
        b.len = (3.5 + 3.0 * u_len) * if cine.is_some() { small } else { 1.0 };
    } else if kind == 3 {
        b.sc = s_mid + (2.0 * u_spot_s - 1.0) * 0.35 * along + wob;
        if on120 {
            b.st = (0.25 + 0.5 * u_spot_t) * w_film + (2.0 * u_wob_t - 1.0) * 1.5;
            b.len = 2.0 + 2.5 * u_spot_r;
            b.sig_a = 1.0 + 1.5 * u_spot_scatter;
        } else {
            b.st = l.gate_t0 + (0.3 + 0.4 * u_spot_t) * l.gate_across + (2.0 * u_wob_t - 1.0) * 1.5 * small;
            b.len = (1.5 + 2.0 * u_spot_r) * small;
            b.sig_a = (1.0 + 1.5 * u_spot_scatter) * small;
        }
        b.sig_b = 0.8 + 0.2 * u_spot_aspect;
        b.tilt = std::f64::consts::PI * u_spot_angle;
        b.core = 0.14 + 0.14 * u_spot_rough;
        b.dir = u_spot_phase;
    }

    if b.e_amp > 0.0 {
        let weak = 2.0_f64.powf(-(0.3 + 1.5 * u_eg_weak));
        let e_idx = b.edge as usize;
        b.e_str[e_idx] = 32.0;
        b.e_str[1 - e_idx] = 32.0 * weak;
        b.e_len[0] = 0.004 * w_film * (0.75 + 0.5 * u_eg_len0);
        b.e_len[1] = 0.004 * w_film * (0.75 + 0.5 * u_eg_len1);
        b.e_und[0] = 0.3 + 0.25 * u_eg_und0;
        b.e_und[1] = 0.3 + 0.25 * u_eg_und1;
        let gauge = w_film / 61.0;
        b.e_k[0] = 2.0 * std::f64::consts::PI / ((18.0 + 22.0 * u_eg_k1) * gauge);
        b.e_k[1] = 2.0 * std::f64::consts::PI / ((5.0 + 7.0 * u_eg_k2) * gauge);
        b.e_ph = [
            2.0 * std::f64::consts::PI * u_eg_ph0,
            2.0 * std::f64::consts::PI * u_eg_ph1,
            2.0 * std::f64::consts::PI * u_eg_ph2,
            2.0 * std::f64::consts::PI * u_eg_ph3,
        ];
        b.e_jit = 0.7;
        b.e_core = 0.5;
        b.e_shift = 300.0 * u_eg_shift;
        if l.holes || fmt.perforated || cine.is_some() {
            let p0 = if l.holes {
                l.perf_edge
            } else if let Some(c) = cine {
                c.hole_edge
            } else {
                2.00
            };
            let ph_ = if l.holes {
                l.perf_h
            } else if let Some(c) = cine {
                c.hole_across
            } else {
                2.80
            };
            b.e_p0 = p0;
            b.e_p1 = p0 + ph_;
            b.e_pa = 0.02 + 0.05 * u_eg_holes;
            if let Some(c) = cine {
                l.perf_rows = c.rows;
            }
        }
    }

    l.leak = b;
    let ref_ill = &params.film.info.reference_illuminant;
    l.leak_rear_rgb = light_weights(colour, blob, sens, ref_ill, 5500.0, false, [1.0, 0.08, 0.003]);
    l.leak_front_rgb = light_weights(colour, blob, sens, ref_ill, 5500.0, false, [1.0, 1.0, 1.0]);
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge135 {
    Kodak,
    FujiSlide,
    FujiNeg,
    Cine,
    Ilford,
    CineStill,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Edge120 {
    Kodak,
    Fuji,
    CineStill,
}

struct EdgeLook {
    stock: &'static str,
    k135: Edge135,
    k120: Edge120,
    layer: [f64; 3],
    ev: f64,
    light_numbers: bool,
    code: &'static str,
    stripes: bool,
    name_blocks: bool,
}

const EDGE_LOOKS: &[EdgeLook] = &[
    EdgeLook { stock: "kodak_gold_200", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_portra_160", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_portra_400", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_portra_800", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_ultramax_400", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_ektar_100", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_portra_160nc", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: true },
    EdgeLook { stock: "kodak_portra_160vc", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: true },
    EdgeLook { stock: "kodak_portra_400nc", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: true },
    EdgeLook { stock: "kodak_portra_400vc", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.40, 0.26], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: true },
    EdgeLook { stock: "kodak_ektachrome_100", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.62, 0.70], ev: 5.7, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_c200", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 0.33, 0.27], ev: 5.3, light_numbers: true, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_xtra_400", k135: Edge135::FujiNeg, k120: Edge120::Fuji, layer: [1.0, 0.72, 0.40], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_pro_400h", k135: Edge135::FujiNeg, k120: Edge120::Fuji, layer: [1.0, 0.51, 0.025], ev: 6.0, light_numbers: false, code: "EFCDCD", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_provia_100f", k135: Edge135::FujiSlide, k120: Edge120::Fuji, layer: [1.0, 0.10, 0.026], ev: 6.4, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_velvia_100", k135: Edge135::FujiSlide, k120: Edge120::Fuji, layer: [1.0, 0.20, 0.08], ev: 5.8, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_velvia_50", k135: Edge135::FujiSlide, k120: Edge120::Fuji, layer: [1.0, 0.20, 0.08], ev: 5.8, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_tri_x_400", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 1.0, 1.0], ev: 5.3, light_numbers: true, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_tmax_100", k135: Edge135::Kodak, k120: Edge120::Kodak, layer: [1.0, 1.0, 1.0], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "fujifilm_neopan_acros_100_ii", k135: Edge135::FujiSlide, k120: Edge120::Fuji, layer: [1.0, 1.0, 1.0], ev: 5.8, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "ilford_hp5_plus_400", k135: Edge135::Ilford, k120: Edge120::Kodak, layer: [1.0, 1.0, 1.0], ev: 5.3, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_vision3_250d", k135: Edge135::Cine, k120: Edge120::Kodak, layer: [0.58, 0.60, 1.0], ev: 4.5, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_vision3_50d", k135: Edge135::Cine, k120: Edge120::Kodak, layer: [0.58, 0.60, 1.0], ev: 4.5, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_vision3_200t", k135: Edge135::Cine, k120: Edge120::Kodak, layer: [0.58, 0.60, 1.0], ev: 4.5, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "kodak_vision3_500t", k135: Edge135::Cine, k120: Edge120::Kodak, layer: [0.58, 0.60, 1.0], ev: 4.5, light_numbers: false, code: "", stripes: false, name_blocks: false },
    EdgeLook { stock: "cinestill_800t", k135: Edge135::CineStill, k120: Edge120::CineStill, layer: [1.0, 0.45, 0.0], ev: 6.0, light_numbers: false, code: "", stripes: false, name_blocks: false },
];

const DEFAULT_EDGE_LOOK: EdgeLook = EdgeLook {
    stock: "",
    k135: Edge135::Kodak,
    k120: Edge120::Kodak,
    layer: [1.0, 0.40, 0.26],
    ev: 5.3,
    light_numbers: false,
    code: "",
    stripes: false,
    name_blocks: false,
};

fn edge_look_for(stock: &str) -> &'static EdgeLook {
    EDGE_LOOKS
        .iter()
        .find(|e| e.stock == stock)
        .unwrap_or(&DEFAULT_EDGE_LOOK)
}

fn dx_extract_for(stock: &str) -> i32 {
    match stock {
        "kodak_portra_400" | "kodak_portra_400nc" | "kodak_portra_400vc" => 1277,
        "kodak_portra_800" | "kodak_portra_800_push1" | "kodak_portra_800_push2" => 1278,
        "kodak_portra_160" => 1534,
        "kodak_portra_160nc" | "kodak_portra_160vc" => 1275,
        "kodak_gold_200" => 1548,
        "kodak_ektar_100" => 1307,
        "kodak_ultramax_400" => 1313,
        "kodak_ektachrome_100" => 382,
        "fujifilm_c200" => 1550,
        "fujifilm_xtra_400" => 628,
        "fujifilm_pro_400h" => 584,
        "fujifilm_provia_100f" => 557,
        "fujifilm_velvia_100" | "fujifilm_velvia_50" => 523,
        "ilford_hp5_plus_400" => 1753,
        _ => -1,
    }
}

fn dx_bits(dx_extract: i32, frame: i32, half: bool) -> [i32; 23] {
    let mut bits = [0i32; 23];
    let p1 = (dx_extract >> 4) & 0x7F;
    let p2 = dx_extract & 0xF;
    for i in 0..7 {
        bits[1 + i] = (p1 >> (6 - i)) & 1;
    }
    for i in 0..4 {
        bits[9 + i] = (p2 >> (3 - i)) & 1;
    }
    let f_clamped = frame.clamp(0, 63);
    for i in 0..6 {
        bits[13 + i] = (f_clamped >> (5 - i)) & 1;
    }
    bits[19] = i32::from(half);
    let sum: i32 = bits[..21].iter().sum();
    bits[21] = sum % 2;
    bits
}

pub fn overscan_gate_long_mm(params: &Params) -> f64 {
    let o = &params.film_render.overscan;
    if let Some(fmt) = find_format(&o.format) {
        if o.pair && fmt.name == "135_half" {
            fmt.along + PAIR_ADVANCE_MM
        } else {
            fmt.along.max(fmt.across)
        }
    } else {
        params.camera.film_format_mm
    }
}

pub fn compute_date_light(
    colour: &Colour,
    blob: &SpkrBlob,
    film_sens_edge: &[f64],
    ref_ill: &str,
) -> Result<[f64; 3], SpkError> {
    Ok(light_weights(
        colour,
        blob,
        film_sens_edge,
        ref_ill,
        2700.0,
        true,
        [1.0, 1.0, 0.0],
    ))
}

pub fn build_overscan_layout(
    params: &Params,
    colour: &Colour,
    blob: &SpkrBlob,
    film_sens_edge: &[f64],
    pixel_size_um: f64,
    frame_w: u32,
    frame_h: u32,
) -> Result<OverscanLayout, SpkError> {
    let o = &params.film_render.overscan;
    let fmt = find_format(&o.format)
        .ok_or_else(|| SpkError::InvalidParam(format!("overscan: unknown format '{}'", o.format)))?;
    if o.mode != "strip" && o.mode != "filed" {
        return Err(SpkError::InvalidParam(format!("overscan: unknown mode '{}'", o.mode)));
    }
    let ks65 = o.perforation == "ks65";
    if ks65 && !is_120(fmt) {
        return Err(SpkError::InvalidParam(
            "overscan: perforation 'ks65' requires a 120 format".into(),
        ));
    }
    if o.pair && fmt.name != "135_half" {
        return Err(SpkError::InvalidParam(
            "overscan: overscan_pair requires overscan_format = 135_half".into(),
        ));
    }

    let gate_long = if o.pair {
        fmt.along + PAIR_ADVANCE_MM
    } else {
        fmt.along.max(fmt.across)
    };
    let gate_short = if o.pair {
        fmt.across
    } else {
        fmt.along.min(fmt.across)
    };
    let frame_long = frame_w.max(frame_h) as f64;
    let frame_short = frame_w.min(frame_h).max(1) as f64;
    let ratio = (frame_long / frame_short) / (gate_long / gate_short);
    if (ratio - 1.0).abs() > 0.05 {
        return Err(SpkError::InvalidParam(format!(
            "overscan: a {frame_w} x {frame_h} frame is not the {} gate's shape ({gate_long} x {gate_short}); crop to gate first",
            fmt.name
        )));
    }

    let mut l = OverscanLayout {
        format: fmt.name.to_owned(),
        px: pixel_size_um / 1000.0,
        frame_w,
        frame_h,
        ..OverscanLayout::default()
    };
    let cine = find_cine(fmt);
    let small = cine_small(cine);
    let img_w = (frame_w as f64) * l.px;
    let img_h = (frame_h as f64) * l.px;
    l.vertical = (img_w - fmt.across).abs() < (img_h - fmt.across).abs() && (img_w - img_h).abs() > 1e-6;
    l.gate_along = if l.vertical { img_h } else { img_w };
    if o.pair {
        l.pair_adv = PAIR_ADVANCE_MM;
        l.gate_along -= l.pair_adv;
    }
    l.gate_across = if l.vertical { img_w } else { img_h };

    let cam = o.camera_seed as u32 as u64;
    let frm = o.frame_seed as u32 as u64;
    let mut rc = Rng::new(stream_seed(cam, LVL_CAMERA, 1));
    let mut rf = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 1));

    let (fw, gt0) = film_and_gate(fmt, cine, l.gate_across, &mut rc, &mut rf);
    l.film_w = fw;
    l.gate_t0 = gt0;
    l.gate_s0 = 0.0;
    for side in 0..4 {
        for k in 0..3 {
            l.wob_a[side][k] = rc.normal() * 0.012 / ((k + 1) as f64);
            l.wob_ph[side][k] = rc.uni_range(0.0, 2.0 * std::f64::consts::PI);
        }
    }
    let mut gate_gap = rc.uni_range(0.18, 0.40);
    if let Some(c) = cine {
        gate_gap *= c.mech;
    }
    let n_f = if o.f_number > 0.5 { o.f_number } else { 5.6 };
    l.penumbra = gate_gap / (2.0 * n_f);

    {
        let mut rg = Rng::new(stream_seed(cam, LVL_CAMERA, 2));
        let family = if o.gate == "auto" {
            let fams: Vec<&str> = fmt.families.split_whitespace().collect();
            let idx = (rg.uni_range(0.0, fams.len() as f64) as usize) % fams.len();
            fams[idx].to_owned()
        } else {
            o.gate.clone()
        };
        gate_shape(&mut l, &family, fmt.perforated, &mut rg);
        if let Some(c) = cine {
            for r in &mut l.gate_r {
                *r *= c.mech;
            }
            l.rough_amp *= c.mech;
            if c.mech < 0.5 {
                l.quads.clear();
            }
            for side in &mut l.wob_a {
                for a in side {
                    *a *= c.mech;
                }
            }
        }
    }

    l.holes_light = o.holes == "white";
    l.carrier_open = o.carrier == "open";
    l.carrier_none = o.carrier == "none";
    l.perforated = fmt.perforated;
    if l.perforated {
        l.perf_pitch = 4.75;
        l.perf_w = 1.98;
        l.perf_h = 2.80;
        l.perf_edge = 2.00;
        l.perf_r = 0.50;
        l.perf_phase = (-3.3 + rc.uni_range(-0.7, 0.7) + rf.normal() * 0.08).clamp(-4.1, -2.6);
        if fmt.name == "135_sprocket" {
            let mut rs = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 26));
            l.perf_phase = -rs.uni_range(0.0, l.perf_pitch);
        }
    }
    l.holes = l.perforated;
    if let Some(c) = cine {
        let mut rk = Rng::new(stream_seed(cam, LVL_CAMERA, 29));
        let mut rn = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 30));
        l.holes = true;
        l.cine = true;
        l.perf_pitch = c.pitch;
        l.perf_w = c.hole_along;
        l.perf_h = c.hole_across;
        l.perf_edge = c.hole_edge;
        l.perf_r = c.hole_r;
        l.perf_shape = c.shape;
        l.perf_rows = c.rows;
        l.perf_rmin = c.r_min;
        l.perf_rmax = c.r_max;
        l.perf_jit = c.jit;
        let reg = rk.uni_range(-c.reg, c.reg);
        let jitter = rn.normal() * c.adv_err;
        let centre = l.gate_s0 + 0.5 * l.gate_along;
        let line = c.at_line || c.perfs % 2 == 0;
        l.perf_phase =
            centre - 0.5 * c.hole_along + if line { 0.5 * c.pitch } else { 0.0 } + reg + jitter;
        let adv = (c.perfs as f64) * c.pitch;
        l.nb_prev = adv + rn.normal() * c.adv_err;
        l.nb_next = adv + rn.normal() * c.adv_err;
        if c.single_frame {
            l.nb_prev = 0.0;
            l.nb_next = 0.0;
        }
    }
    if ks65 {
        l.holes = true;
        l.perf_pitch = KS_PITCH;
        l.perf_w = KS_ALONG;
        l.perf_h = KS_ACROSS;
        l.perf_edge = KS_EDGE;
        l.perf_r = KS_RADIUS;
        let mut rk = Rng::new(stream_seed(cam, LVL_CAMERA, 23));
        let mut rp = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 24));
        l.perf_dt = rk.uni_range(-0.25, 0.25);
        l.perf_phase = -rp.uni_range(0.0, KS_PITCH);
    }

    let (mut margin_along, t_lo, t_hi) = if o.mode == "strip" {
        let ma = if fmt.perforated {
            if fmt.along < 20.0 {
                rc.uni_range(0.40, 0.50)
            } else {
                rc.uni_range(0.75, 0.95)
            }
        } else {
            rc.uni_range(1.3, 2.1) + rf.uni_range(-0.25, 0.25)
        };
        let reach = if l.carrier_none { 0.0 } else { CARRIER_MM };
        (ma, -reach, l.film_w + reach)
    } else {
        (
            0.9 + rf.uni_range(-0.1, 0.1),
            l.gate_t0 - 1.1,
            l.gate_t0 + l.gate_across + 1.1,
        )
    };
    if let Some(c) = cine {
        let long_across = fmt.across > fmt.along;
        let canvas_along = if c.single_frame {
            (c.perfs as f64) * c.pitch
        } else if long_across {
            l.film_w * (c.aspect_short as f64) / (c.aspect_long as f64)
        } else {
            l.film_w * (c.aspect_long as f64) / (c.aspect_short as f64)
        };
        margin_along = (0.5 * (canvas_along - l.gate_along)).max(0.0);
    }

    let m_px = (margin_along / l.px).round() as u32;
    let along_px = (if l.vertical { frame_h } else { frame_w }) + 2 * m_px;
    let across_px = ((t_hi - t_lo) / l.px).round() as u32;
    l.canvas_w = if l.vertical { across_px } else { along_px };
    l.canvas_h = if l.vertical { along_px } else { across_px };
    let t_origin = l.gate_t0 - ((l.gate_t0 - t_lo) / l.px).round() * l.px;
    let s_origin = -(m_px as f64) * l.px;

    let half_along = 0.5 * (along_px as f64) * l.px;
    let tilt_lim = 0.35_f64.min((0.27 / half_along).min(1.0).asin().to_degrees());
    l.scan_rot = (rf.normal() * 0.14).clamp(-tilt_lim, tilt_lim).to_radians();
    let mut ds = rf.normal() * 0.08;
    let mut dt = rf.normal() * 0.06;
    if cine.is_some() {
        ds *= small;
        dt *= small;
    }
    let cu = 0.5 * (l.canvas_w as f64) * l.px;
    let cv = 0.5 * (l.canvas_h as f64) * l.px;
    let (sn, c_cos) = l.scan_rot.sin_cos();
    l.a_mat = if !l.vertical {
        [c_cos, -sn, sn, c_cos]
    } else {
        [sn, c_cos, -c_cos, sn]
    };
    l.cu = cu;
    l.cv = cv;
    l.cs = s_origin + 0.5 * (along_px as f64) * l.px + ds;
    l.ct = t_origin + 0.5 * (across_px as f64) * l.px + dt;

    l.fog_amp = if o.fog > 0.0 {
        o.fog * MIDGRAY * 2.0_f64.powf(0.3 + rc.uni_range(-0.4, 0.4))
    } else {
        0.0
    };
    l.fog_width = if fmt.perforated {
        rc.uni_range(0.8, 1.8)
    } else {
        rc.uni_range(1.2, 2.6)
    };
    if cine.is_some() {
        l.fog_width = (0.8 + (l.fog_width - 1.2) * (1.0 / 1.4)) * small;
    }
    l.flare_amp = rc.uni_range(0.10, 0.35);
    l.flare_width = rc.uni_range(0.03, 0.08);
    l.fog_seed = (rf.next() & 0xFFFFFF) as u32;
    l.fog_period = rc.uni_range(5.0, 11.0);

    let leak_len = ((along_px as f64) * l.px / 90.0).max(1.0);
    let n_leaks = if o.leaks > 0.0 {
        MAX_LEAKS.min(((1.0 + 2.0 * o.leaks).min(6.0) * leak_len).round() as usize)
    } else {
        0
    };
    let leak_side = if rc.uni() < 0.5 { 0.0 } else { 1.0 };
    let s_lo = s_origin;
    let s_hi = s_origin + (along_px as f64) * l.px;
    for _ in 0..n_leaks {
        let side = if rf.uni() < 0.8 { leak_side } else { 1.0 - leak_side };
        let mut sig_s = rf.uni_range(1.2, 4.0);
        let mut sig_t = rf.uni_range(0.4, 1.3);
        if cine.is_some() {
            sig_s *= small;
            sig_t *= small;
        }
        l.leaks.push(SpoolLeak {
            s: rf.uni_range(s_lo, s_hi),
            side,
            amp: o.leaks * MIDGRAY * 2.0_f64.powf(rf.uni_range(0.5, 2.5)),
            sig_s,
            sig_t,
        });
    }

    let ref_ill = &params.film.info.reference_illuminant;
    let look = edge_look_for(params.film.info.lookup_stock());
    l.fog_rgb = light_weights(colour, blob, film_sens_edge, ref_ill, 2800.0, false, [1.0, 1.0, 1.0]);
    l.date_rgb = light_weights(colour, blob, film_sens_edge, ref_ill, 2700.0, true, [1.0, 1.0, 0.0]);
    l.edge_rgb = light_weights(colour, blob, film_sens_edge, ref_ill, 4500.0, false, look.layer);
    if fmt.perforated && (look.k135 == Edge135::FujiNeg || look.stripes) {
        l.stripes = true;
        l.stripe_g_rgb = light_weights(colour, blob, film_sens_edge, ref_ill, 4500.0, false, [0.0, 1.0, 0.0]);
        l.stripe_r_rgb = light_weights(colour, blob, film_sens_edge, ref_ill, 4500.0, false, [1.0, 0.0, 0.0]);
    }
    if o.falloff > 0.0 {
        let mut rn = Rng::new(stream_seed(cam, LVL_CAMERA, 25));
        l.falloff = o.falloff.clamp(0.0, 1.5);
        l.falloff_f = normal_lens_mm(fmt.name);
        l.falloff_n = rn.uni_range(3.8, 4.2);
    }
    leak_layout(&mut l, params, fmt, colour, blob, film_sens_edge)?;

    // Hole CMY least squares:
    {
        let chd = &params.film.data.channel_density;
        let base = &params.film.data.base_density;
        let mut ata = [[0.0; 3]; 3];
        let mut atb = [0.0; 3];
        for idx in 0..base.len() {
            let b = base[idx];
            if !b.is_finite() {
                continue;
            }
            let a = [chd[3 * idx], chd[3 * idx + 1], chd[3 * idx + 2]];
            if !a.iter().all(|v| v.is_finite()) {
                continue;
            }
            for i in 0..3 {
                atb[i] += a[i] * (-b);
                for j in 0..3 {
                    ata[i][j] += a[i] * a[j];
                }
            }
        }
        let det3 = |m: [[f64; 3]; 3]| -> f64 {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        };
        let d = det3(ata);
        if d.abs() > 1e-12 {
            for k in 0..3 {
                let mut m = ata;
                for i in 0..3 {
                    m[i][k] = atb[i];
                }
                l.hole_cmy[k] = det3(m) / d;
            }
        }
    }

    {
        let mut rl = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 3));
        l.light_rgb = if l.holes_light { [1.0; 3] } else { [0.0; 3] };
        l.perf_seed = (rl.next() & 0xFFFFFF) as u32;
        l.wall_t = 0.125;
        let ang = rl.uni_range(0.0, 2.0 * std::f64::consts::PI);
        l.wall_tilt = [ang.cos(), ang.sin()];
        l.wall_glow = if l.holes_light {
            rl.uni_range(0.02, 0.06)
        } else {
            rl.uni_range(0.01, 0.03)
        };
        l.wall_scatter = rl.uni_range(0.02, 0.035);
        refresh_overscan_base_rgb(&mut l, params, colour, blob);
    }

    l.valid = true;
    Ok(l)
}

/// Refreshes `OverscanLayout::base_rgb` for the current `PRINT` stage (`scan_film`, `print_stock`,
/// and `output_color_space`), ensuring cached negatives reprinted into a new colour space or paper
/// stock compute accurate perforation wall tinting.
pub fn refresh_overscan_base_rgb(
    l: &mut OverscanLayout,
    params: &Params,
    colour: &Colour,
    blob: &SpkrBlob,
) {
    let scanned = if params.io.scan_film {
        &params.film
    } else {
        &params.print
    };
    if let Ok(view) = standard_illuminant(colour, blob, &scanned.info.viewing_illuminant) {
        let base = &params.film.data.base_density;
        let cmfs = colour.cmfs_1931_2deg();
        if base.len() == view.len() {
            let mut xyz = [0.0; 3];
            let mut vxyz = [0.0; 3];
            let mut vy = 0.0;
            for i in 0..view.len() {
                let tr = if base[i].is_finite() {
                    10.0_f64.powf(-base[i])
                } else {
                    1.0
                };
                for k in 0..3 {
                    xyz[k] += view[i] * tr * cmfs[3 * i + k];
                    vxyz[k] += view[i] * cmfs[3 * i + k];
                }
                vy += view[i] * cmfs[3 * i + 1];
            }
            if vy > 0.0 {
                for k in 0..3 {
                    xyz[k] /= vy;
                    vxyz[k] /= vy;
                }
                let vxy = Colour::xyz_to_xy(vxyz);
                let dst_cs = if params.io.digital_intermediate {
                    "ProPhoto RGB"
                } else {
                    params.io.output_color_space.as_str()
                };
                if let Ok(m) = colour.matrix_xyz_to_rgb(dst_cs, Some(vxy), "CAT02") {
                    let b_rgb = m.apply(xyz);
                    l.base_rgb = [
                        b_rgb[0].clamp(0.0, 1.0),
                        b_rgb[1].clamp(0.0, 1.0),
                        b_rgb[2].clamp(0.0, 1.0),
                    ];
                }
            }
        }
    }
}

impl OverscanLayout {
    pub fn to_params_block(&self) -> Vec<f32> {
        let mut p = vec![0.0f32; P_COUNT];
        p[P_CW] = self.canvas_w as f32;
        p[P_CH] = self.canvas_h as f32;
        p[P_PX] = self.px as f32;
        p[P_FW] = self.frame_w as f32;
        p[P_FH] = self.frame_h as f32;
        p[P_A00] = self.a_mat[0] as f32;
        p[P_A01] = self.a_mat[1] as f32;
        p[P_A10] = self.a_mat[2] as f32;
        p[P_A11] = self.a_mat[3] as f32;
        p[P_CS] = self.cs as f32;
        p[P_CT] = self.ct as f32;
        p[P_CU] = self.cu as f32;
        p[P_CV] = self.cv as f32;
        p[P_VERTICAL] = if self.vertical { 1.0 } else { 0.0 };
        p[P_GS0] = self.gate_s0 as f32;
        p[P_GT0] = self.gate_t0 as f32;
        p[P_GW] = self.gate_along as f32;
        p[P_GH] = self.gate_across as f32;
        p[P_CORNER] = self.corner as f32;
        p[P_PENUMBRA] = self.penumbra as f32;
        for side in 0..4 {
            for k in 0..3 {
                p[P_WOB_A + side * 3 + k] = self.wob_a[side][k] as f32;
                p[P_WOB_PH + side * 3 + k] = self.wob_ph[side][k] as f32;
            }
        }
        p[P_FILM_W] = self.film_w as f32;
        p[P_FOG_AMP] = self.fog_amp as f32;
        p[P_FOG_WIDTH] = self.fog_width as f32;
        p[P_FOG_SEED] = self.fog_seed as f32;
        p[P_FOG_PERIOD] = self.fog_period as f32;
        for c in 0..3 {
            p[P_FOG_R + c] = self.fog_rgb[c] as f32;
        }
        let nl = self.leaks.len().min(MAX_LEAKS);
        p[P_N_LEAKS] = nl as f32;
        for k in 0..nl {
            let b = P_LEAKS + 5 * k;
            p[b] = self.leaks[k].s as f32;
            p[b + 1] = self.leaks[k].side as f32;
            p[b + 2] = self.leaks[k].amp as f32;
            p[b + 3] = self.leaks[k].sig_s as f32;
            p[b + 4] = self.leaks[k].sig_t as f32;
        }
        p[P_PERFORATED] = if self.holes { 1.0 } else { 0.0 };
        p[P_PERF_DT] = self.perf_dt as f32;
        if self.cine {
            p[P_PERF_SHAPE] = self.perf_shape as f32;
            p[P_PERF_RMIN] = self.perf_rmin as f32;
            p[P_PERF_RMAX] = self.perf_rmax as f32;
            p[P_PERF_JIT] = self.perf_jit as f32;
            p[P_NB_PREV] = self.nb_prev as f32;
            p[P_NB_NEXT] = self.nb_next as f32;
        }
        p[P_PERF_ROWS] = self.perf_rows as f32;
        if self.leak.kind > 0 || self.leak.e_amp > 0.0 {
            let b = &self.leak;
            if b.kind > 0 {
                p[P_LEAK_KIND] = b.kind as f32;
                p[P_LEAK_AMP] = b.amp as f32;
                p[P_LEAK_SC] = b.sc as f32;
                p[P_LEAK_ST] = b.st as f32;
                p[P_LEAK_EDGE] = b.edge as f32;
                p[P_LEAK_SIG_A] = b.sig_a as f32;
                p[P_LEAK_SIG_B] = b.sig_b as f32;
                p[P_LEAK_DIR] = b.dir as f32;
                p[P_LEAK_TILT] = b.tilt as f32;
                p[P_LEAK_FRONT] = b.front as f32;
                p[P_LEAK_LAMBDA] = b.lambda as f32;
                p[P_LEAK_LEN] = b.len as f32;
                p[P_LEAK_CORE] = b.core as f32;
            }
            if b.e_amp > 0.0 {
                p[P_EDGE_AMP] = b.e_amp as f32;
                p[P_EDGE_FRONT] = b.e_front as f32;
                for k in 0..2 {
                    p[P_EDGE_S + k] = b.e_str[k] as f32;
                    p[P_EDGE_L + k] = b.e_len[k] as f32;
                    p[P_EDGE_U + k] = b.e_und[k] as f32;
                    p[P_EDGE_K + k] = b.e_k[k] as f32;
                }
                for k in 0..4 {
                    p[P_EDGE_PH + k] = b.e_ph[k] as f32;
                }
                p[P_EDGE_JIT] = b.e_jit as f32;
                p[P_EDGE_CORE] = b.e_core as f32;
                p[P_EDGE_P0] = b.e_p0 as f32;
                p[P_EDGE_P1] = b.e_p1 as f32;
                p[P_EDGE_PA] = b.e_pa as f32;
                p[P_EDGE_SHIFT] = b.e_shift as f32;
                p[P_EDGE_TAIL] = 0.005;
                p[P_EDGE_TLEN] = 3.5;
            }
            for c in 0..3 {
                p[P_LEAK_REAR_R + c] = self.leak_rear_rgb[c] as f32;
                p[P_LEAK_FRONT_R + c] = self.leak_front_rgb[c] as f32;
            }
        }
        p[P_FALLOFF] = self.falloff as f32;
        p[P_FALLOFF_F] = self.falloff_f as f32;
        p[P_FALLOFF_N] = self.falloff_n as f32;
        p[P_PERF_PITCH] = self.perf_pitch as f32;
        p[P_PERF_W] = self.perf_w as f32;
        p[P_PERF_H] = self.perf_h as f32;
        p[P_PERF_EDGE] = self.perf_edge as f32;
        p[P_PERF_R] = self.perf_r as f32;
        p[P_PERF_PHASE] = self.perf_phase as f32;
        for c in 0..3 {
            p[P_HOLE_C + c] = self.hole_cmy[c] as f32;
        }
        p[P_FLARE_AMP] = self.flare_amp as f32;
        p[P_FLARE_WIDTH] = self.flare_width as f32;
        for k in 0..4 {
            p[P_GATE_R + k] = self.gate_r[k] as f32;
        }
        let nq = self.quads.len().min(MAX_QUADS);
        p[P_N_Q] = nq as f32;
        for k in 0..nq {
            let base = P_Q + 10 * k;
            for j in 0..8 {
                p[base + j] = self.quads[k].pts[j] as f32;
            }
            p[base + 8] = self.quads[k].round as f32;
            p[base + 9] = self.quads[k].sign as f32;
        }
        p[P_ROUGH_AMP] = self.rough_amp as f32;
        p[P_ROUGH_PERIOD] = self.rough_period as f32;
        p[P_ROUGH_SEED] = self.rough_seed as f32;
        p[P_HOLES_LIGHT] = if self.holes_light { 1.0 } else { 0.0 };
        p[P_CARRIER] = if self.carrier_none {
            2.0
        } else if self.carrier_open {
            1.0
        } else {
            0.0
        };
        p[P_PAIR_ADV] = self.pair_adv as f32;
        for c in 0..3 {
            p[P_LIGHT_R + c] = self.light_rgb[c] as f32;
        }
        p[P_PERF_SEED] = self.perf_seed as f32;
        p[P_LIGHT_FALL] = self.light_fall as f32;
        p[P_LIGHT_DIR] = self.light_dir as f32;
        p[P_WALL_T] = self.wall_t as f32;
        p[P_WALL_VS] = self.wall_tilt[0] as f32;
        p[P_WALL_VT] = self.wall_tilt[1] as f32;
        p[P_WALL_PAR] = self.wall_parallax as f32;
        for c in 0..3 {
            p[P_BASE_R + c] = self.base_rgb[c] as f32;
        }
        p[P_WALL_GLOW] = self.wall_glow as f32;
        p[P_WALL_SCATTER] = self.wall_scatter as f32;
        p
    }
}

// ---------------------------------------------------------------------------
// Imprint Rasterization (Factory Edge Lettering + 4 Date Back Faces)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum OpKind {
    Text,
    Poly,
    Circle,
}

#[derive(Clone, Debug)]
struct DrawOp {
    kind: OpKind,
    text: String,
    font: &'static str,
    size_mm: f64,
    s: f64,
    t: f64,
    rot_deg: f64,
    tracking_mm: f64,
    skew: f64,
    hscale: f64,
    scale_advances: bool,
    pts: Vec<f64>,
    gain: f64,
}

impl Default for DrawOp {
    fn default() -> Self {
        Self {
            kind: OpKind::Text,
            text: String::new(),
            font: "HelveticaNeue-Bold",
            size_mm: 1.0,
            s: 0.0,
            t: 0.0,
            rot_deg: 0.0,
            tracking_mm: 0.0,
            skew: 0.0,
            hscale: 1.0,
            scale_advances: false,
            pts: Vec::new(),
            gain: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct RasterizedMask {
    pub factory: bool,
    pub x0: i32,
    pub y0: i32,
    pub w: u32,
    pub h: u32,
    pub exposure: [f32; 3],
    pub coverage: Vec<f32>,
}

struct ImprintGroup {
    factory: bool,
    ops: Vec<DrawOp>,
    exposure: [f64; 3],
    blur_mm: f64,
    tail_mm: f64,
    tail_w: f64,
}

fn film_to_canvas_px(l: &OverscanLayout, s: f64, t: f64) -> (f64, f64) {
    let (a, b, c, d) = (l.a_mat[0], l.a_mat[1], l.a_mat[2], l.a_mat[3]);
    let det = a * d - b * c;
    let ds = s - l.cs;
    let dt = t - l.ct;
    let u = (d * ds - b * dt) / det + l.cu;
    let v = (-c * ds + a * dt) / det + l.cv;
    (u / l.px, v / l.px)
}

fn seven_seg_polys(text: &str, h: f64, s0: f64, t0: f64, skew: f64, out: &mut Vec<DrawOp>) {
    const SEG: [&str; 10] = [
        "abcdef", "bc", "abged", "abgcd", "fgbc", "afgcd", "afgedc", "abc", "abcdefg", "abcdfg",
    ];
    let w = 0.52 * h;
    let th = 0.14 * h;
    let mut x = 0.0;
    let mut push_rect = |x0: f64, y0: f64, ww: f64, hh: f64| {
        let xs = [x0, x0 + ww, x0 + ww, x0];
        let ys = [y0, y0, y0 + hh, y0 + hh];
        let mut pts = Vec::with_capacity(8);
        for k in 0..4 {
            let gx = xs[k] + skew * ys[k];
            pts.push(s0 + gx);
            pts.push(t0 - ys[k]);
        }
        out.push(DrawOp {
            kind: OpKind::Poly,
            pts,
            skew,
            ..DrawOp::default()
        });
    };
    for ch in text.chars() {
        if ch == ' ' {
            x += 0.45 * h;
            continue;
        }
        if ch == '\'' {
            push_rect(x, 0.72 * h, th, 0.28 * h);
            x += 0.35 * h;
            continue;
        }
        if !ch.is_ascii_digit() {
            x += 0.45 * h;
            continue;
        }
        let segs = SEG[(ch as u8 - b'0') as usize];
        let gap = 0.6 * th;
        for b in segs.bytes() {
            match b {
                b'a' => push_rect(x + gap, h - th, w - 2.0 * gap, th),
                b'g' => push_rect(x + gap, 0.5 * h - 0.5 * th, w - 2.0 * gap, th),
                b'd' => push_rect(x + gap, 0.0, w - 2.0 * gap, th),
                b'f' => push_rect(x, 0.5 * h + 0.3 * th, th, 0.5 * h - 0.9 * th),
                b'b' => push_rect(x + w - th, 0.5 * h + 0.3 * th, th, 0.5 * h - 0.9 * th),
                b'e' => push_rect(x, 0.6 * th, th, 0.5 * h - 0.9 * th),
                b'c' => push_rect(x + w - th, 0.6 * th, th, 0.5 * h - 0.9 * th),
                _ => {}
            }
        }
        x += w + 0.28 * h;
    }
}

fn seven_seg_width(text: &str, h: f64) -> f64 {
    let mut x = 0.0;
    for ch in text.chars() {
        if ch == ' ' {
            x += 0.45 * h;
        } else if ch == '\'' {
            x += 0.35 * h;
        } else {
            x += 0.80 * h;
        }
    }
    (x - 0.28 * h).max(0.0)
}

fn dot_matrix<F: FnMut(f64, f64, f64)>(text: &str, h: f64, mut emit: F) -> f64 {
    let pitch = h / 7.0;
    let mut x = 0.0;
    for ch in text.chars() {
        if ch == ' ' {
            x += 4.0 * pitch;
            continue;
        }
        let Some(g) = glyph5x7(ch) else {
            x += 4.0 * pitch;
            continue;
        };
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (0x10 >> col)) != 0 {
                    emit(
                        x + ((col as f64) + 0.5) * pitch,
                        ((6 - row) as f64 + 0.5) * pitch,
                        pitch,
                    );
                }
            }
        }
        x += 6.0 * pitch;
    }
    (x - pitch).max(0.0)
}

fn matrix_text(
    text: &str,
    cap: f64,
    xscale: f64,
    bold: bool,
    s0: f64,
    base_t: f64,
    mut out: Option<&mut Vec<DrawOp>>,
) -> f64 {
    let p = cap / 7.0;
    let cw = p * xscale;
    let ov = 0.02 * p;
    let ncol = if bold { 6 } else { 5 };
    let mut x = 0.0;
    for ch in text.chars() {
        let zero = [0x0Eu8, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E];
        let g_opt = if ch == '0' { Some(zero) } else { glyph5x7(ch) };
        if ch == ' ' || g_opt.is_none() {
            x += 4.0 * cw;
            continue;
        }
        let g = g_opt.unwrap();
        if let Some(ref mut ops) = out {
            for row in 0..7 {
                let bits = if bold {
                    ((g[row] as u32) << 1) | (g[row] as u32)
                } else {
                    g[row] as u32
                };
                let top = if bold { 0x20u32 } else { 0x10u32 };
                let mut c = 0usize;
                while c < ncol {
                    if (bits & (top >> c)) == 0 {
                        c += 1;
                        continue;
                    }
                    let mut e = c;
                    while e < ncol && (bits & (top >> e)) != 0 {
                        e += 1;
                    }
                    let sa = s0 + x + (c as f64) * cw - ov;
                    let sb = s0 + x + (e as f64) * cw + ov;
                    let ta = base_t - ((7 - row) as f64) * p - ov;
                    let tb = base_t - ((6 - row) as f64) * p + ov;
                    ops.push(DrawOp {
                        kind: OpKind::Poly,
                        pts: vec![sa, ta, sb, ta, sb, tb, sa, tb],
                        ..DrawOp::default()
                    });
                    c = e;
                }
            }
        }
        x += ((ncol + 1) as f64) * cw;
    }
    (x - cw).max(0.0)
}

fn dot57_text(
    text: &str,
    ps: f64,
    pt: f64,
    d: f64,
    space: f64,
    s0: f64,
    base_t: f64,
    mut out: Option<&mut Vec<DrawOp>>,
) -> f64 {
    let mut x = 0.0;
    for ch in text.chars() {
        if ch == ' ' {
            x += space * ps;
            continue;
        }
        if let Some(g) = glyph5x7(ch) {
            if let Some(ref mut ops) = out {
                let t0 = base_t - 0.5 * d - 6.0 * pt;
                for (r, &bits) in g.iter().enumerate() {
                    for c in 0..5 {
                        if (bits & (0x10 >> c)) != 0 {
                            ops.push(DrawOp {
                                kind: OpKind::Circle,
                                pts: vec![s0 + x + 0.5 * d + (c as f64) * ps, t0 + (r as f64) * pt],
                                size_mm: 0.5 * d,
                                ..DrawOp::default()
                            });
                        }
                    }
                }
            }
        }
        x += 6.0 * ps;
    }
    (x - 2.0 * ps + d).max(0.0)
}

fn mzs_tokens(s: &str) -> String {
    s.replace("{meter:multi}", "\x01")
        .replace("{meter:center}", "\x02")
        .replace("{meter:spot}", "\x03")
        .replace('\u{00B1}', "\x04")
        .replace('"', "\x05")
}

fn mzs_glyph(ch: char) -> Option<(usize, Vec<&'static str>)> {
    match ch {
        '\x01' => Some((15, vec![
            "####...#...####", "##....###....##", "##...#####...##", "##..#######..##",
            "##...#####...##", "##....###....##", "####...#...####",
        ])),
        '\x02' => Some((15, vec![
            "####.......####", "##....###....##", "##...#...#...##", "##..#.....#..##",
            "##...#...#...##", "##....###....##", "####.......####",
        ])),
        '\x03' => Some((15, vec![
            "####.......####", "##...........##", "##.....#.....##", "##....###....##",
            "##.....#.....##", "##...........##", "####.......####",
        ])),
        '\x04' => Some((6, vec![
            "..##..", "..##..", "######", "..##..", "..##..", "......", "######",
        ])),
        '\x05' => Some((6, vec![
            "##.##.", "##.##.", "##.##.", "......", "......", "......", "......",
        ])),
        _ => None,
    }
}

fn mzs_field(text: &str, h: f64, s_c: f64, foot_t: f64, mut out: Option<&mut Vec<DrawOp>>) -> f64 {
    let p = h / 7.2;
    let cp = 0.6 * p;
    let r = 0.6 * p;
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut x = 0.0;
    let mut dots = Vec::new();
    for ch in text.chars() {
        if ch == ' ' {
            x += 4.0 * cp;
            continue;
        }
        if let Some((ncol, rows)) = mzs_glyph(ch) {
            for (row_idx, row_str) in rows.iter().enumerate() {
                for (c, b) in row_str.bytes().enumerate() {
                    if b == b'#' {
                        let dx = x + (c as f64) * cp;
                        dots.push((dx, ((6 - row_idx) as f64) * p));
                        lo = lo.min(dx);
                        hi = hi.max(dx);
                    }
                }
            }
            x += ((ncol + 1) as f64) * cp;
        } else {
            let zero = [0x0Eu8, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E];
            let Some(g) = (if ch == '0' { Some(zero) } else { glyph5x7(ch) }) else {
                x += 4.0 * cp;
                continue;
            };
            for (row_idx, &gv) in g.iter().enumerate() {
                let bits = ((gv as u32) << 1) | (gv as u32);
                for c in 0..6 {
                    if (bits & (0x20 >> c)) != 0 {
                        let dx = x + (c as f64) * cp;
                        dots.push((dx, ((6 - row_idx) as f64) * p));
                        lo = lo.min(dx);
                        hi = hi.max(dx);
                    }
                }
            }
            x += 7.0 * cp;
        }
    }
    if dots.is_empty() {
        return 0.0;
    }
    let len = hi - lo + 2.0 * r;
    if let Some(ref mut ops) = out {
        for (dx, dy) in dots {
            ops.push(DrawOp {
                kind: OpKind::Circle,
                pts: vec![s_c - 0.5 * len + r + (dx - lo), foot_t - r - dy],
                size_mm: r,
                ..DrawOp::default()
            });
        }
    }
    len
}

fn rect_op(s0: f64, t0: f64, s1: f64, t1: f64) -> DrawOp {
    DrawOp {
        kind: OpKind::Poly,
        pts: vec![s0, t0, s1, t0, s1, t1, s0, t1],
        ..DrawOp::default()
    }
}

fn fit_edge_text(text: &str, slot_mm: f64, size_mm: f64, tracking_mm: f64) -> String {
    let per_char = 0.68 * size_mm + tracking_mm;
    let max_chars = (slot_mm / per_char).floor().max(1.0) as usize;
    if text.len() <= max_chars {
        return text.to_owned();
    }
    let prefix = &text[..max_chars.min(text.len())];
    if let Some(cut) = prefix.rfind(' ') {
        if cut > 0 {
            return prefix[..cut].to_owned();
        }
    }
    prefix.to_owned()
}

fn imprint_groups(l: &OverscanLayout, params: &Params, frame_w_mm: f64, frame_h_mm: f64) -> Vec<ImprintGroup> {
    let mut out = Vec::new();
    let o = &params.film_render.overscan;
    let d = &params.film_render.date_imprint;
    let cam = o.camera_seed as u32 as u64;
    let frm = o.frame_seed as u32 as u64;
    let mut rf = Rng::new(stream_seed(frm ^ (cam << 32), LVL_FRAME, 7));

    let s_min = l.cs - 0.75 * (if l.vertical { l.canvas_h } else { l.canvas_w } as f64) * l.px;
    let s_max = l.cs + 0.75 * (if l.vertical { l.canvas_h } else { l.canvas_w } as f64) * l.px;
    let stock_key = params.film.info.lookup_stock();
    let look = edge_look_for(stock_key);
    let e_edge = MIDGRAY * 2.0_f64.powf(look.ev);

    if l.valid && l.perforated {
        let n0 = if o.frame_number > 0 {
            o.frame_number
        } else {
            1 + ((frm % 34) as i32)
        };
        let grid0 = l.perf_phase + 0.62;
        let e_135 = if look.k135 == Edge135::FujiSlide {
            e_edge * 1.2
        } else {
            e_edge
        };
        let mut top = ImprintGroup {
            factory: true,
            ops: Vec::new(),
            exposure: [l.edge_rgb[0] * e_135, l.edge_rgb[1] * e_135, l.edge_rgb[2] * e_135],
            blur_mm: 0.022,
            tail_mm: 0.0,
            tail_w: 0.0,
        };
        let mut bot = ImprintGroup {
            factory: true,
            ops: Vec::new(),
            exposure: [l.edge_rgb[0] * e_135, l.edge_rgb[1] * e_135, l.edge_rgb[2] * e_135],
            blur_mm: 0.022,
            tail_mm: 0.0,
            tail_w: 0.0,
        };
        let w = l.film_w;
        let k_cap = 0.714;
        let fuji_neg = look.k135 == Edge135::FujiNeg;
        let ilford = look.k135 == Edge135::Ilford;
        let dx = if look.k135 == Edge135::Kodak || fuji_neg || ilford {
            dx_extract_for(stock_key)
        } else {
            -1
        };
        let mod_w = (if fuji_neg {
            14.1
        } else if ilford {
            13.06
        } else {
            12.7
        }) / 31.0;
        let clock_t0 = w - 2.17;
        let data_t0 = w - 0.87;
        let data_t1 = w + 0.10;
        let m_lo = ((s_min - grid0) / 19.0).floor() as i32 - 1;
        let m_hi = ((s_max - grid0) / 19.0).ceil() as i32 + 1;

        let push_dx = |s: f64, num: i32, a_half: bool, dst: &mut Vec<DrawOp>| {
            if dx < 0 {
                return;
            }
            let bits = dx_bits(dx, num.max(0), a_half);
            let mut clock = [0i32; 31];
            let mut data = [0i32; 31];
            for i in 0..31 {
                clock[i] = if !(5..28).contains(&i) { 1 } else { ((i - 5) % 2) as i32 };
                data[i] = if i < 5 {
                    i32::from(i % 2 == 0)
                } else if i >= 28 {
                    i32::from((i - 28) % 2 == 0)
                } else {
                    bits[i - 5]
                };
            }
            for track in 0..2 {
                let row = if track == 0 { &clock } else { &data };
                let ta = if track == 0 { clock_t0 } else { data_t0 };
                let tb = if track == 0 { data_t0 + 0.01 } else { data_t1 };
                let mut i = 0;
                while i < 31 {
                    if row[i] == 0 {
                        i += 1;
                        continue;
                    }
                    let mut j = i;
                    while j < 31 && row[j] != 0 {
                        j += 1;
                    }
                    dst.push(rect_op(s + (i as f64) * mod_w, ta, s + (j as f64) * mod_w, tb));
                    i = j;
                }
            }
        };

        for m in m_lo..=m_hi {
            let s = grid0
                + 19.0 * (m as f64)
                + if look.k135 == Edge135::Kodak || fuji_neg {
                    19.0
                } else {
                    0.0
                };
            let half = 2 * n0 + m;
            let num = half.div_euclid(2);
            let a_half = half.rem_euclid(2) != 0;

            match look.k135 {
                Edge135::Kodak => {
                    let light = look.light_numbers;
                    let (cap_t, base_t) = if light { (1.07, 1.69) } else { (1.22, 1.53) };
                    let font = if light { "HelveticaNeue" } else { "HelveticaNeue-Bold" };
                    if !a_half {
                        top.ops.push(DrawOp {
                            font,
                            size_mm: cap_t / k_cap,
                            hscale: if light { 1.0 } else { 1.25 },
                            tracking_mm: if light { 0.04 } else { 0.25 },
                            text: num.to_string(),
                            s: s + 16.9,
                            t: base_t,
                            ..DrawOp::default()
                        });
                    } else if !o.edge_text.is_empty() {
                        let s0 = s + if light { 5.1 } else { 6.4 };
                        let sz = cap_t / k_cap;
                        let fitted = fit_edge_text(&o.edge_text, 19.0 + 16.9 - (s0 - s) - 2.0, sz, 0.06);
                        top.ops.push(DrawOp {
                            font: "HelveticaNeue-Bold",
                            size_mm: sz,
                            tracking_mm: 0.06,
                            text: fitted.clone(),
                            s: s0,
                            t: base_t,
                            ..DrawOp::default()
                        });
                        if look.name_blocks && !light {
                            let mut b0 = s0 + text_width("HelveticaNeue-Bold", sz, &fitted, 0.06) + 0.58;
                            for _ in 0..2 {
                                top.ops.push(rect_op(b0, base_t - cap_t, b0 + 1.09, base_t));
                                b0 += 1.09 + 0.43;
                            }
                        }
                    }
                    push_dx(s, num, a_half, &mut bot.ops);
                    if a_half {
                        bot.ops.push(DrawOp {
                            font,
                            size_mm: 0.90 / k_cap,
                            hscale: if light { 1.0 } else { 1.25 },
                            tracking_mm: if light { 0.03 } else { 0.25 },
                            text: format!("{num}A"),
                            s: s + 15.3,
                            t: w - 0.84,
                            ..DrawOp::default()
                        });
                        let (a0, a1, tc, head, hh) = (s + 14.47, s + 18.07, w - 0.28, 0.6, 0.26);
                        bot.ops.push(rect_op(a0, tc - 0.09, a1 - 0.75 * head, tc + 0.09));
                        bot.ops.push(DrawOp {
                            kind: OpKind::Poly,
                            pts: vec![a1 - head, tc - hh, a1, tc, a1 - head, tc + hh],
                            ..DrawOp::default()
                        });
                    } else {
                        bot.ops.push(DrawOp {
                            font,
                            size_mm: 1.40 / k_cap,
                            hscale: if light { 1.0 } else { 1.25 },
                            tracking_mm: if light { 0.03 } else { 0.25 },
                            text: num.to_string(),
                            s: s + 16.0,
                            t: w - 0.14,
                            ..DrawOp::default()
                        });
                    }
                }
                Edge135::FujiNeg | Edge135::FujiSlide => {
                    let ns = if a_half { format!("{num}A") } else { num.to_string() };
                    dot57_text(&ns, 0.14, 0.14, 0.12, 4.0, s + 15.5, 1.65, Some(&mut top.ops));
                    if a_half && !o.edge_text.is_empty() {
                        dot57_text(&o.edge_text, 0.12, 0.11, 0.114, 4.0, s + 5.5, 1.55, Some(&mut top.ops));
                    } else if !a_half && !look.code.is_empty() {
                        dot57_text(look.code, 0.12, 0.11, 0.114, 4.0, s + 5.5, 1.55, Some(&mut top.ops));
                    }
                    push_dx(s, num, a_half, &mut bot.ops);
                    dot57_text(&ns, 0.14, 0.14, 0.12, 4.0, s + 15.3, w - 0.35, Some(&mut bot.ops));
                }
                Edge135::Ilford => {
                    let c = l.perf_phase + 2.85 + 19.0 * ((m + 1) as f64);
                    let t0_idx = top.ops.len();
                    let b0_idx = bot.ops.len();
                    push_dx(0.0, num, a_half, &mut top.ops);
                    if a_half {
                        matrix_text(&format!("{num}A"), 1.20, 1.0, false, 14.9, w - 0.35, Some(&mut top.ops));
                        if !o.edge_text.is_empty() {
                            matrix_text(&o.edge_text, 1.50, 1.0, false, 8.7, 1.85, Some(&mut bot.ops));
                        }
                    } else {
                        matrix_text(&num.to_string(), 1.60, 1.0, true, 14.6, w - 0.35, Some(&mut top.ops));
                    }
                    for op in &mut top.ops[t0_idx..] {
                        let mut k = 0;
                        while k + 1 < op.pts.len() {
                            op.pts[k] = c - op.pts[k];
                            op.pts[k + 1] = w - op.pts[k + 1];
                            k += 2;
                        }
                    }
                    for op in &mut bot.ops[b0_idx..] {
                        let mut k = 0;
                        while k + 1 < op.pts.len() {
                            op.pts[k] = c - op.pts[k];
                            op.pts[k + 1] = w - op.pts[k + 1];
                            k += 2;
                        }
                    }
                }
                Edge135::CineStill => {
                    let f = m.div_euclid(2);
                    let numbered = m - 2 * f == 0;
                    let s_n = l.perf_phase + 6.34 + 19.0 * ((2 * f) as f64);
                    let f_num = n0 + f;
                    if numbered {
                        bot.ops.push(DrawOp {
                            font: "Menlo-Bold",
                            size_mm: 1.68 / 0.729,
                            hscale: 1.28,
                            scale_advances: true,
                            text: f_num.to_string(),
                            s: s_n,
                            t: w - 0.02,
                            ..DrawOp::default()
                        });
                        if !o.edge_text.is_empty() {
                            matrix_text(&o.edge_text, 1.38, 1.16, false, s_n - 6.21, 1.64, Some(&mut top.ops));
                        }
                    } else {
                        let sa = s_n + 18.59;
                        bot.ops.push(DrawOp {
                            font: "Menlo-Bold",
                            size_mm: 1.00 / 0.729,
                            hscale: 1.25,
                            scale_advances: true,
                            text: format!("{f_num}A"),
                            s: sa + 1.75,
                            t: w - 0.50,
                            ..DrawOp::default()
                        });
                    }
                }
                Edge135::Cine => {
                    if half.rem_euclid(2) == 0 {
                        let sd = s + 2.06;
                        bot.ops.push(rect_op(sd, w - 0.91, sd + 1.16, w - 0.69));
                        if half.div_euclid(2).rem_euclid(2) == 0 && !o.edge_text.is_empty() {
                            matrix_text(&o.edge_text, 0.88, 0.93, false, sd + 10.1, w - 0.47, Some(&mut bot.ops));
                        }
                    }
                }
            }
        }
        out.push(top);
        out.push(bot);

        if l.stripes {
            let mut green = ImprintGroup {
                factory: true,
                ops: Vec::new(),
                exposure: [
                    l.stripe_g_rgb[0] * e_edge,
                    l.stripe_g_rgb[1] * e_edge,
                    l.stripe_g_rgb[2] * e_edge,
                ],
                blur_mm: 0.022,
                tail_mm: 0.0,
                tail_w: 0.0,
            };
            let mut red = ImprintGroup {
                factory: true,
                ops: Vec::new(),
                exposure: [
                    l.stripe_r_rgb[0] * e_edge,
                    l.stripe_r_rgb[1] * e_edge,
                    l.stripe_r_rgb[2] * e_edge,
                ],
                blur_mm: 0.022,
                tail_mm: 0.0,
                tail_w: 0.0,
            };
            for side in 0..2 {
                let cg = if side == 0 { 2.83 } else { w - 2.83 };
                green.ops.push(rect_op(s_min, cg - 0.165, s_max, cg + 0.165));
                let cr = if side == 0 { 3.73 } else { w - 3.73 };
                let k_lo = ((s_min - grid0) / 38.0).floor() as i32 - 1;
                let k_hi = ((s_max - grid0) / 38.0).ceil() as i32 + 1;
                for k in k_lo..=k_hi {
                    let a = grid0 + (k as f64) * 38.0;
                    red.ops.push(rect_op(a, cr - 0.325, a + 19.0, cr + 0.325));
                }
            }
            out.push(green);
            out.push(red);
        }
    } else if l.valid && !l.holes {
        // 120 edge lettering:
        let e_120 = if look.k120 == Edge120::Fuji {
            e_edge * 1.2
        } else {
            e_edge
        };
        let mut top = ImprintGroup {
            factory: true,
            ops: Vec::new(),
            exposure: [l.edge_rgb[0] * e_120, l.edge_rgb[1] * e_120, l.edge_rgb[2] * e_120],
            blur_mm: 0.038,
            tail_mm: 0.0,
            tail_w: 0.0,
        };
        let mut bot = ImprintGroup {
            factory: true,
            ops: Vec::new(),
            exposure: [l.edge_rgb[0] * e_120, l.edge_rgb[1] * e_120, l.edge_rgb[2] * e_120],
            blur_mm: 0.038,
            tail_mm: 0.0,
            tail_w: 0.0,
        };
        let period = 49.5;
        let size = 1.13 / 0.714;
        let roll = rf.uni_range(0.0, period);
        let n0 = 12 + (rf.uni_range(0.0, 40.0) as i32);
        let t_top = if l.top_recess > 0.0 {
            (l.gate_t0 + l.top_recess - 0.85).max(0.9)
        } else {
            1.60
        };
        let t_bot = l.film_w - 0.54;
        let j_lo = ((s_min + roll) / period).floor() as i32 - 1;
        let j_hi = ((s_max + roll) / period).ceil() as i32 + 1;
        for j in j_lo..=j_hi {
            let s = -roll + (j as f64) * period;
            let num_tx = (n0 + j).to_string();
            top.ops.push(DrawOp {
                size_mm: size,
                tracking_mm: 0.04,
                hscale: 1.3,
                scale_advances: true,
                text: num_tx.clone(),
                s,
                t: t_top,
                ..DrawOp::default()
            });
            if !o.edge_text.is_empty() {
                let all = fit_edge_text(&o.edge_text, period - 13.8, size, 0.30);
                let wnum = text_width("HelveticaNeue-Bold", size, &num_tx, 0.04) * 1.3;
                let wtxt = text_width("HelveticaNeue-Bold", size, &all, 0.04) * 1.15;
                top.ops.push(DrawOp {
                    size_mm: size,
                    hscale: 1.15,
                    scale_advances: true,
                    tracking_mm: 0.04,
                    text: all,
                    s: s + wnum + 0.5 * (period - wnum - wtxt),
                    t: t_top,
                    ..DrawOp::default()
                });
            }
        }
        let mark_p = 29.0;
        let mroll = rf.uni_range(0.0, mark_p);
        let k_lo = ((s_min + mroll) / mark_p).floor() as i32 - 1;
        let k_hi = ((s_max + mroll) / mark_p).ceil() as i32 + 1;
        let mh = 1.12;
        for k in k_lo..=k_hi {
            let s = -mroll + (k as f64) * mark_p;
            bot.ops.push(DrawOp {
                kind: OpKind::Poly,
                pts: vec![s, t_bot - mh, s + 1.83 * mh, t_bot - 0.5 * mh, s, t_bot],
                ..DrawOp::default()
            });
            if k.rem_euclid(2) == 0 {
                let digit = if o.frame_number > 0 {
                    o.frame_number
                } else {
                    1 + k.div_euclid(2).rem_euclid(9)
                };
                if digit >= 1 {
                    bot.ops.push(DrawOp {
                        size_mm: 1.15 / 0.714,
                        hscale: 1.3,
                        tracking_mm: 0.04,
                        scale_advances: true,
                        text: digit.to_string(),
                        s: s + 2.8,
                        t: t_bot,
                        ..DrawOp::default()
                    });
                }
            }
        }
        out.push(top);
        out.push(bot);
    }

    for g in &mut out {
        for op in &mut g.ops {
            op.gain = match op.kind {
                OpKind::Circle => (0.92 + 0.03 * rf.normal()).clamp(0.8, 1.0),
                _ => (0.80 + 0.2 * rf.uni() + 0.05 * rf.normal()).clamp(0.6, 1.0),
            };
        }
    }

    // --- Date Back (4 faces: `lcd`, `dots`, `data`, and `perfs` MZ-S line) ---
    if !d.active {
        return out;
    }
    let data_style = d.style == "data";
    let date_text = if data_style { "" } else { d.text.as_str() };
    let data_text = if data_style { d.text.as_str() } else { d.data_text.as_str() };
    let perfs = d.data_placement == "perfs";
    if date_text.is_empty() && data_text.is_empty() {
        return out;
    }
    let fmt_name = if l.valid {
        l.format.as_str()
    } else if o.format == "135_half" {
        "135_half"
    } else {
        "135"
    };
    let is135 = fmt_name == "135" || fmt_name == "135_half";
    let is120 = matches!(fmt_name, "120_645" | "120_6x6" | "120_6x7" | "120_6x8" | "120_6x9");
    if !is135 && !is120 {
        return out;
    }

    let e_date = MIDGRAY * 2.0_f64.powf(d.exposure_ev);
    let mut g = ImprintGroup {
        factory: false,
        ops: Vec::new(),
        exposure: [l.date_rgb[0] * e_date, l.date_rgb[1] * e_date, l.date_rgb[2] * e_date],
        blur_mm: 0.018,
        tail_mm: 0.09,
        tail_w: 0.30,
    };
    let k_sz = d.size.clamp(0.4, 3.0);

    let draw_date_ops = |text: &str, style: &str, h: f64, place: &dyn Fn(f64, f64) -> (f64, f64), ops: &mut Vec<DrawOp>| {
        if style == "lcd" {
            let skew = 8.0_f64.to_radians().tan();
            let mut segs = Vec::new();
            seven_seg_polys(text, h, 0.0, 0.0, skew, &mut segs);
            for mut op in segs {
                let mut i = 0;
                while i + 1 < op.pts.len() {
                    let (ss, tt) = place(op.pts[i], -op.pts[i + 1]);
                    op.pts[i] = ss;
                    op.pts[i + 1] = tt;
                    i += 2;
                }
                ops.push(op);
            }
            return;
        }
        let is_dots = style == "dots";
        dot_matrix(text, h, |x, y, pitch| {
            if is_dots {
                let (ss, tt) = place(x, y);
                ops.push(DrawOp {
                    kind: OpKind::Circle,
                    pts: vec![ss, tt],
                    size_mm: 0.36 * pitch,
                    ..DrawOp::default()
                });
            } else {
                let hp = 0.5 * pitch * 1.02;
                let xs = [x - hp, x + hp, x + hp, x - hp];
                let ys = [y - hp, y - hp, y + hp, y + hp];
                let mut pts = Vec::with_capacity(8);
                for idx in 0..4 {
                    let (ss, tt) = place(xs[idx], ys[idx]);
                    pts.push(ss);
                    pts.push(tt);
                }
                ops.push(DrawOp {
                    kind: OpKind::Poly,
                    pts,
                    ..DrawOp::default()
                });
            }
        });
    };

    let measure_date = |text: &str, style: &str, h: f64| -> f64 {
        if style == "lcd" {
            seven_seg_width(text, h)
        } else {
            dot_matrix(text, h, |_, _, _| {})
        }
    };

    let gw = if l.valid { l.gate_along } else { frame_w_mm };
    let gh = if l.valid { l.gate_across } else { frame_h_mm };
    let gs = if l.valid { l.gate_s0 } else { 0.0 };
    let gt = if l.valid { l.gate_t0 } else { 0.0 };
    let gap = if l.valid {
        (((if l.vertical { l.canvas_h } else { l.canvas_w } as f64) * l.px - l.gate_along - l.pair_adv) * 0.5)
            .max(0.6)
    } else {
        0.0
    };

    if is120 {
        if !l.valid {
            return out;
        }
        let h = 0.55 * k_sz;
        let t_base = gt + gh + 0.30 + h;
        if !data_text.is_empty() && !perfs {
            let s0 = gs + 0.08 * gw;
            draw_date_ops(data_text, "data", h, &|x, y| (s0 + x, t_base - y), &mut g.ops);
        }
        if !date_text.is_empty() {
            let s0 = gs + 0.92 * gw - measure_date(date_text, &d.style, h);
            draw_date_ops(date_text, &d.style, h, &|x, y| (s0 + x, t_base - y), &mut g.ops);
        }
        if !g.ops.is_empty() {
            out.push(g);
        }
        return out;
    }

    let between = |text: &str, style: &str, h: f64, after: bool, ops: &mut Vec<DrawOp>| {
        let w = measure_date(text, style, h);
        let s_c = if after {
            gs + gw + l.pair_adv + 0.5 * gap
        } else {
            gs - 0.5 * gap
        };
        let t_c = gt + 0.5 * gh + 0.5 * w;
        draw_date_ops(text, style, h, &|x, y| (s_c + 0.5 * h - y, t_c - x), ops);
    };

    let data_drawn = !data_text.is_empty() && l.valid && !perfs;
    if data_drawn {
        between(data_text, "data", 0.50 * k_sz, false, &mut g.ops);
    }
    if perfs && l.valid && l.perforated && l.perf_pitch > 0.0 {
        let pitch = l.perf_pitch;
        let gap_w = pitch - l.perf_w;
        let ph = l.perf_phase;
        let h = 0.82 * k_sz;
        let foot = gt - 0.76;
        let i0 = ((gs - ph) / pitch - 1e-9).ceil() as i32;
        let fields_at = |fields: &[&str], first_gap: i32, ops: &mut Vec<DrawOp>| {
            for (j, &f_str) in fields.iter().enumerate() {
                let mut tx = mzs_tokens(f_str);
                while !tx.is_empty() && mzs_field(&tx, h, 0.0, 0.0, None) > gap_w {
                    tx.pop();
                }
                let s_c = ph + ((first_gap + (j as i32)) as f64) * pitch + 0.5 * (pitch + l.perf_w);
                mzs_field(&tx, h, s_c, foot, Some(ops));
            }
        };
        let fields: Vec<&str> = data_text.split('|').collect();
        fields_at(&fields, i0, &mut g.ops);
        if o.frame_number == 1 && !d.data_leader.is_empty() {
            let lead: Vec<&str> = d.data_leader.split('|').collect();
            fields_at(&lead, i0 - (lead.len() as i32), &mut g.ops);
        }
    }

    if !date_text.is_empty() && d.placement == "rebate" && l.valid {
        between(date_text, &d.style, 0.55 * k_sz, data_drawn, &mut g.ops);
    } else if !date_text.is_empty() {
        let h = (if d.style == "dots" { 0.95 } else { 1.3 }) * k_sz;
        let w = measure_date(date_text, &d.style, h);
        let right = d.corner == "br" || d.corner == "tr";
        let bottom = d.corner == "br" || d.corner == "bl";
        let (turned, fs, ft, fw, fh) = if !l.valid {
            let trn = if fmt_name == "135_half" {
                frame_w_mm > frame_h_mm
            } else {
                frame_h_mm > frame_w_mm
            };
            (
                trn,
                0.0,
                0.0,
                if trn { frame_h_mm } else { frame_w_mm },
                if trn { frame_w_mm } else { frame_h_mm },
            )
        } else {
            (false, gs, gt, gw, gh)
        };
        let over = (if d.style == "lcd" {
            h * 8.0_f64.to_radians().tan()
        } else {
            0.0
        }) + 0.1;
        let s0 = (if right {
            fs + fw - d.inset_x - w
        } else {
            fs + d.inset_x
        })
        .clamp(fs + 0.1, (fs + fw - w - over).max(fs + 0.1));
        let base = (if bottom {
            ft + fh - d.inset_y
        } else {
            ft + d.inset_y + h
        })
        .clamp((ft + h + 0.1).min(ft + fh - 0.1), ft + fh - 0.1);
        draw_date_ops(
            date_text,
            &d.style,
            h,
            &|x, y| {
                let sf = s0 + x;
                let tf = base - y;
                if !turned {
                    (sf, tf)
                } else {
                    (fh - tf, sf)
                }
            },
            &mut g.ops,
        );
    }

    if !g.ops.is_empty() {
        out.push(g);
    }
    out
}

fn rasterize_group(l: &OverscanLayout, g: &ImprintGroup) -> Option<RasterizedMask> {
    let mut xmin = f64::INFINITY;
    let mut ymin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut grow = |s: f64, t: f64| {
        let (x, y) = film_to_canvas_px(l, s, t);
        xmin = xmin.min(x);
        ymin = ymin.min(y);
        xmax = xmax.max(x);
        ymax = ymax.max(y);
    };

    for op in &g.ops {
        match op.kind {
            OpKind::Poly => {
                let mut k = 0;
                while k + 1 < op.pts.len() {
                    grow(op.pts[k], op.pts[k + 1]);
                    k += 2;
                }
            }
            OpKind::Circle => {
                grow(op.pts[0] - op.size_mm, op.pts[1] - op.size_mm);
                grow(op.pts[0] + op.size_mm, op.pts[1] + op.size_mm);
            }
            OpKind::Text => {
                let len = (0.75 * op.size_mm * op.hscale
                    + op.tracking_mm * if op.scale_advances { op.hscale } else { 1.0 })
                    * (op.text.len() as f64)
                    + op.size_mm;
                let r = op.rot_deg.to_radians();
                let (ey, ex) = r.sin_cos();
                for a in [-0.3 * op.size_mm, len] {
                    for b in [-1.1 * op.size_mm, 0.4 * op.size_mm] {
                        grow(op.s + a * ex - b * ey, op.t + a * ey + b * ex);
                    }
                }
            }
        }
    }

    if !xmin.is_finite() || !ymin.is_finite() || xmax < xmin || ymax < ymin {
        return None;
    }
    let max_blur = g.blur_mm.max(if g.tail_w > 0.0 { g.tail_mm } else { 0.0 });
    let pad = 3.0 + 3.0 * max_blur / l.px;
    let x0 = ((xmin - pad).floor().clamp(-1.0e8, 1.0e8) as i32).max(0);
    let y0 = ((ymin - pad).floor().clamp(-1.0e8, 1.0e8) as i32).max(0);
    let x1 = ((xmax + pad).ceil().clamp(-1.0e8, 1.0e8) as i32).min(l.canvas_w as i32);
    let y1 = ((ymax + pad).ceil().clamp(-1.0e8, 1.0e8) as i32).min(l.canvas_h as i32);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let w = x1 - x0;
    let h = y1 - y0;

    let (ox, oy) = film_to_canvas_px(l, 0.0, 0.0);
    let (sx, sy) = film_to_canvas_px(l, 1.0, 0.0);
    let (tx, ty) = film_to_canvas_px(l, 0.0, 1.0);
    let g_aff = Affine {
        a: sx - ox,
        b: sy - oy,
        c: tx - ox,
        d: ty - oy,
        e: ox - (x0 as f64),
        f: oy - (y0 as f64),
    };

    let mut bm = Bitmap::new(w as usize, h as usize);
    for op in &g.ops {
        let gain = op.gain.clamp(0.0, 1.0);
        match op.kind {
            OpKind::Poly => bm.fill_polygon(&op.pts, &g_aff, gain),
            OpKind::Circle => {
                bm.fill_ellipse(op.pts[0], op.pts[1], op.size_mm, op.size_mm, &g_aff, gain);
            }
            OpKind::Text => {
                let mut s_aff = Affine::default();
                if op.scale_advances {
                    s_aff.a = op.hscale;
                }
                s_aff.c = -op.skew;
                let rr = op.rot_deg.to_radians();
                let r_aff = Affine {
                    a: rr.cos(),
                    b: rr.sin(),
                    c: -rr.sin(),
                    d: rr.cos(),
                    e: 0.0,
                    f: 0.0,
                };
                let t_aff = Affine {
                    e: op.s,
                    f: op.t,
                    ..Affine::default()
                };
                let full_aff = s_aff.then(&r_aff).then(&t_aff).then(&g_aff);
                bm.fill_text(
                    op.font,
                    op.size_mm,
                    &op.text,
                    op.tracking_mm,
                    if op.scale_advances { 1.0 } else { op.hscale },
                    &full_aff,
                    gain,
                );
            }
        }
    }

    let mut cov = bm.coverage();
    let blur_cov = |c: &mut [f32], sigma: f64| {
        if !(sigma > 0.3) {
            return;
        }
        let r = (3.0 * sigma).ceil() as isize;
        let mut k = vec![0.0f32; (2 * r + 1) as usize];
        let mut sum = 0.0;
        for i in -r..=r {
            let v = (-0.5 * ((i * i) as f64) / (sigma * sigma)).exp();
            k[(i + r) as usize] = v as f32;
            sum += v;
        }
        for kv in &mut k {
            *kv = ((*kv as f64) / sum) as f32;
        }
        soften(c, w as usize, h as usize, &k);
    };

    if g.tail_w > 0.0 {
        let mut tail = cov.clone();
        blur_cov(&mut cov, g.blur_mm / l.px);
        blur_cov(&mut tail, g.tail_mm / l.px);
        let wc = (1.0 - g.tail_w) as f32;
        let wt = g.tail_w as f32;
        for i in 0..cov.len() {
            cov[i] = wc * cov[i] + wt * tail[i];
        }
    } else {
        blur_cov(&mut cov, g.blur_mm / l.px);
    }

    Some(RasterizedMask {
        factory: g.factory,
        x0,
        y0,
        w: w as u32,
        h: h as u32,
        exposure: [
            g.exposure[0] as f32,
            g.exposure[1] as f32,
            g.exposure[2] as f32,
        ],
        coverage: cov,
    })
}

pub fn build_rasterized_imprints(
    layout: &OverscanLayout,
    params: &Params,
    frame_w_mm: f64,
    frame_h_mm: f64,
) -> Vec<RasterizedMask> {
    let mut groups = imprint_groups(layout, params, frame_w_mm, frame_h_mm);
    let di = &params.film_render.date_imprint;
    if params.film_render.overscan.active && layout.pair_adv > 0.0 && di.active && !di.text_b.is_empty() {
        let mut second = layout.clone();
        second.gate_s0 += second.pair_adv;
        let mut pb = params.clone();
        pb.film_render.date_imprint.active = false;
        let without = imprint_groups(&second, &pb, frame_w_mm, frame_h_mm);
        pb.film_render.date_imprint.active = true;
        pb.film_render.date_imprint.text = di.text_b.clone();
        pb.film_render.date_imprint.data_text.clear();
        let mut with = imprint_groups(&second, &pb, frame_w_mm, frame_h_mm);
        if with.len() > without.len() {
            if let Some(last) = with.pop() {
                groups.push(last);
            }
        }
    }
    groups
        .iter()
        .filter_map(|g| rasterize_group(layout, g))
        .collect()
}
