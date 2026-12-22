//! Scene Latitude Mapping (`slm`), Family-A `HdrSessionCurve` (`spk_session_hdr_curve`),
//! and CAT16 Planckian `SceneLayerWire` log-gains (`SceneLayerWire.swift`).
//! Exact 1:1 port of `latitude_fit.cpp`, `hdr_curves.cpp`, and `SceneLayerWire.swift`.

use spk_contracts::traits::{HdrSessionCurve, LatitudeReply, LatitudeRequest, SceneMaskPlane};
use spk_contracts::SpkError;

use super::colour::Colour;
use super::numeric::{interp_clamped, Mat3};
use super::printing::MIDGRAY;

pub const SLM_DOMAIN_STOPS: f64 = 24.0;
pub const DOMAIN_STOPS: f64 = SLM_DOMAIN_STOPS;
pub const SCENE_CURVE_STOPS: f64 = 8.0;
pub const SLM_MIDGRAY: f64 = MIDGRAY;
pub const SLM_MIN_ROOM: f64 = 0.5;
pub const SLM_LO_EV: f64 = -16.0;
pub const SLM_HI_EV: f64 = 16.0;

#[derive(Clone, Debug)]
pub struct SceneLatitudeParams {
    pub active: bool,
    pub norm: String, // "power" | "y" | "max"
    pub highlight_knee: f64,
    pub highlight_room: f64,
    pub shadow_knee: f64,
    pub shadow_room: f64,
    pub rolloff: f64,
    pub max_lift: f64,
    pub split: f64,
    pub b_active: bool,
    pub b_highlight_knee: f64,
    pub b_highlight_room: f64,
    pub b_shadow_knee: f64,
    pub b_shadow_room: f64,
}

impl Default for SceneLatitudeParams {
    fn default() -> Self {
        Self {
            active: false,
            norm: "power".to_owned(),
            highlight_knee: 2.0,
            highlight_room: 0.0,
            shadow_knee: -2.0,
            shadow_room: 0.0,
            rolloff: 2.0,
            max_lift: 4.0,
            split: 0.0,
            b_active: false,
            b_highlight_knee: 2.0,
            b_highlight_room: 0.0,
            b_shadow_knee: -2.0,
            b_shadow_room: 0.0,
        }
    }
}

fn departure(d: f64, h: f64, m: f64) -> f64 {
    if !(d > 0.0) {
        return 0.0;
    }
    if m == 2.0 {
        let r = (h * h + d * d).sqrt();
        return -(d * d * d) / (r * (h + r));
    }
    if m == 1.0 {
        return -(d * d) / (h + d);
    }
    d * (h / (h.powf(m) + d.powf(m)).powf(1.0 / m) - 1.0)
}

pub fn solve_knee(a: f64, c_bound: f64, n_pull: f64, m: f64) -> Option<f64> {
    let t = a - n_pull;
    if !(n_pull > 0.0) || !(t < c_bound) {
        return None;
    }
    let landing = |k: f64| k + (a - k) + departure(a - k, c_bound - k, m);
    let seed = t - ((a - t) * (c_bound - t)).max(0.0).sqrt();
    let mut lo = seed - 64.0;
    let mut hi = t;
    if !(landing(lo) < t) {
        return None;
    }
    for _ in 0..200 {
        if hi - lo <= 1e-12 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if landing(mid) > t {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Some(0.5 * (lo + hi))
}

#[derive(Clone, Debug, Default)]
pub struct Medium {
    pub ev: Vec<f64>,
    pub y: Vec<f64>,
    pub y_black: f64,
    pub y_white: f64,
    pub shadow_ev: f64,
    pub highlight_ev: f64,
    pub valid: bool,
}

pub fn read_boundaries(m: &mut Medium) -> Result<(), SpkError> {
    m.valid = false;
    let n = m.ev.len();
    if n < 2 || m.y.len() != n {
        return Err(SpkError::Other("scene latitude: empty medium ramp".into()));
    }
    m.y_black = m.y.iter().copied().fold(f64::INFINITY, f64::min);
    m.y_white = m.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !(m.y_black > 0.0) || !(m.y_white > m.y_black) {
        return Err(SpkError::Other("scene latitude: print has no tonal range".into()));
    }
    let t_hi = m.y_black + 0.90 * (m.y_white - m.y_black);
    let t_lo = m.y_black * 10.0_f64.powf(0.04);
    let cross = |target: f64| -> Option<f64> {
        for i in 0..(n - 1) {
            let (a, b) = (m.y[i], m.y[i + 1]);
            if (a - target) * (b - target) <= 0.0 && b != a {
                return Some(m.ev[i] + (target - a) / (b - a) * (m.ev[i + 1] - m.ev[i]));
            }
        }
        None
    };
    let Some(s_ev) = cross(t_lo) else {
        return Err(SpkError::Other("scene latitude: shadow boundary out of range".into()));
    };
    let Some(h_ev) = cross(t_hi) else {
        return Err(SpkError::Other("scene latitude: highlight boundary out of range".into()));
    };
    if !(s_ev < h_ev) {
        return Err(SpkError::Other("scene latitude: inverted boundaries".into()));
    }
    m.shadow_ev = s_ev;
    m.highlight_ev = h_ev;
    m.valid = true;
    Ok(())
}

pub fn compute_latitude_reply(
    medium: &Medium,
    mut stops: Vec<f64>,
    base: &SceneLatitudeParams,
    req: &LatitudeRequest,
) -> Result<LatitudeReply, SpkError> {
    if stops.is_empty() {
        return Err(SpkError::InvalidParam("scene latitude: frame has no positive pixels".into()));
    }
    // 256-bin stop histogram over [-16, +16] EV:
    let mut bins_256 = vec![0.0f32; 256];
    let width = (SLM_HI_EV - SLM_LO_EV) / 256.0;
    let inv_n = 1.0 / (stops.len() as f32);
    for &e in &stops {
        let b = (((e - SLM_LO_EV) / width).floor() as isize).clamp(0, 255) as usize;
        bins_256[b] += inv_n;
    }

    stops.sort_by(|a, b| a.total_cmp(b));
    let rank = |per_10k: usize| -> f64 {
        let idx = (per_10k * (stops.len() - 1)) / 10000;
        stops[idx]
    };
    let p01 = rank(10);
    let p999 = rank(9990);

    // Use explicit pullbacks if > 0, else suggest with 0.25 EV margin:
    let over_h = p999 - medium.highlight_ev;
    let over_s = medium.shadow_ev - p01;
    let nh = if req.highlight_pullback > 0.0 {
        req.highlight_pullback as f64
    } else if over_h > 0.0 {
        over_h + 0.25
    } else {
        0.0
    };
    let ns = if req.shadow_pullback > 0.0 {
        req.shadow_pullback as f64
    } else if over_s > 0.0 {
        over_s + 0.25
    } else {
        0.0
    };

    let mut h_knee = base.highlight_knee;
    let mut h_room = 0.0;
    if nh > 0.0 {
        if let Some(k) = solve_knee(p999, medium.highlight_ev, nh, base.rolloff) {
            h_knee = k;
            h_room = (medium.highlight_ev - k).max(0.0);
        }
    }

    let mut s_knee = base.shadow_knee;
    let mut s_room = 0.0;
    if ns > 0.0 && ns < base.max_lift {
        let l_max = base.max_lift;
        let s_lift = ns * l_max / (l_max * l_max - ns * ns).sqrt();
        if let Some(k) = solve_knee(-p01, -medium.shadow_ev, s_lift, base.rolloff) {
            s_knee = -k;
            s_room = (-k - medium.shadow_ev).max(0.0);
        }
    }

    Ok(LatitudeReply {
        bins_256,
        medium_low_ev: medium.shadow_ev as f32,
        medium_high_ev: medium.highlight_ev as f32,
        highlight_knee: h_knee as f32,
        highlight_room: h_room as f32,
        shadow_knee: s_knee as f32,
        shadow_room: s_room as f32,
    })
}

// ---------------------------------------------------------------------------
// Family A HDR Session Curve (`hdr_curves.cpp` + `HDRSessionCurve.swift`)
// ---------------------------------------------------------------------------

pub const HDR_KAPPA: f64 = 1.0;
pub const HDR_RHO_MAX: f64 = 2.0;
pub const HDR_DETAIL_CLAMP: f64 = 0.10;
pub const HDR_SMOOTHING_STOPS: f64 = 0.12;
pub const HDR_MIN_HEADROOM: f64 = 1.0001;
pub const HDR_MAX_HEADROOM: f64 = 16.0;
pub const HDR_DOMAIN_LO: f64 = -12.0;
pub const HDR_DOMAIN_HI: f64 = 0.0;

fn gradient_1d(d: &[f64], x: &[f64]) -> Vec<f64> {
    let k = d.len();
    let mut g = vec![0.0; k];
    if k < 2 {
        return g;
    }
    g[0] = (d[1] - d[0]) / (x[1] - x[0]);
    g[k - 1] = (d[k - 1] - d[k - 2]) / (x[k - 1] - x[k - 2]);
    for i in 1..(k - 1) {
        let hd = x[i] - x[i - 1];
        let hs = x[i + 1] - x[i];
        let a = -hs / (hd * (hd + hs));
        let b = (hs - hd) / (hd * hs);
        let c = hd / (hs * (hd + hs));
        g[i] = a * d[i - 1] + b * d[i] + c * d[i + 1];
    }
    g
}

fn linspace_1d(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let mut v = vec![0.0; n];
    let step = (hi - lo) / ((n - 1) as f64);
    for i in 0..n {
        v[i] = (i as f64) * step + lo;
    }
    v[n - 1] = hi;
    v
}

pub fn build_hdr_session_curve(
    ramp_ev: &[f64],
    ramp_y: &[f64],
    peak_ev: f32,
    grain_sigma_px: f32,
) -> Result<HdrSessionCurve, SpkError> {
    let n = ramp_ev.len();
    if n < 3 || ramp_y.len() != n {
        return Err(SpkError::InvalidParam("hdr curve: medium has no ramp".into()));
    }
    let headroom = 2.0_f64
        .powf(peak_ev as f64)
        .clamp(HDR_MIN_HEADROOM, HDR_MAX_HEADROOM);
    let log2_h = headroom.log2();

    let mut ly = vec![0.0; n];
    let mut yw = 0.0_f64;
    for i in 0..n {
        let y = ramp_y[i].max(1e-7);
        ly[i] = y.log2();
        yw = yw.max(y);
    }
    let lyw = yw.log2();
    let s = gradient_1d(&ly, ramp_ev);
    let g0 = (interp_clamped(ramp_ev, &ly, 1.0) - interp_clamped(ramp_ev, &ly, -1.0)) / 2.0;
    if !(g0 >= 0.1) {
        return Err(SpkError::InvalidParam("hdr curve: medium has no gamma at mid-grey".into()));
    }
    let ik = (0..n)
        .find(|&i| ramp_ev[i] > 0.0 && s[i] < 0.8 * g0)
        .ok_or_else(|| SpkError::InvalidParam("hdr curve: medium has no knee past mid-grey".into()))?;
    let (e0, e1, s0, s1) = (ramp_ev[ik - 1], ramp_ev[ik], s[ik - 1], s[ik]);
    let ev_k = if s1 != s0 {
        (e0 + (0.8 * g0 - s0) / (s1 - s0) * (e1 - e0)).clamp(e0, e1)
    } else {
        e1
    };
    let ly_k = interp_clamped(ramp_ev, &ly, ev_k);

    let mut imax = 0usize;
    for i in 1..n {
        if ly[i] > ly[imax] {
            imax = i;
        }
    }
    let inv_x = &ly[..=imax];
    let inv_y = &ramp_ev[..=imax];
    let delta = ev_k - interp_clamped(inv_x, inv_y, ly_k - log2_h);

    let grid = linspace_1d(-6.0, 8.0, 561);
    let mut hdr = vec![0.0; grid.len()];
    for i in 0..grid.len() {
        let mv = interp_clamped(ramp_ev, &ly, grid[i]);
        if grid[i] <= ev_k {
            hdr[i] = mv;
        } else {
            let tr = ((grid[i] - ev_k) / 1.0).clamp(0.0, 1.0);
            let t = tr * tr * (3.0 - 2.0 * tr);
            hdr[i] = (1.0 - t) * mv + t * (log2_h + interp_clamped(ramp_ev, &ly, grid[i] - delta));
        }
    }

    if !(lyw < HDR_DOMAIN_HI) {
        return Err(SpkError::InvalidParam(
            "hdr curve: medium white reaches display white".into(),
        ));
    }

    let tab = linspace_1d(HDR_DOMAIN_LO, HDR_DOMAIN_HI, 256);
    let mut gain = vec![0.0; 256];
    for j in 0..256 {
        let e = interp_clamped(inv_x, inv_y, tab[j].min(lyw - 1e-6));
        gain[j] = if tab[j] < ly_k {
            0.0
        } else {
            interp_clamped(&grid, &hdr, e) - tab[j]
        };
    }
    let last_below = (0..256)
        .rfind(|&j| tab[j] < lyw)
        .ok_or_else(|| SpkError::InvalidParam("hdr curve: medium white below domain".into()))?;
    let gw = gain[last_below];
    let span = (0.0 - lyw).max(1e-6);
    for j in 0..256 {
        if tab[j] >= lyw {
            gain[j] = gw + (log2_h - gw) * (tab[j] - lyw) / span;
        }
    }
    let mut run = 0.0_f64;
    for j in 0..256 {
        gain[j] = gain[j].clamp(0.0, log2_h);
        run = if j > 0 { run.max(gain[j]) } else { gain[j] };
        gain[j] = run;
    }
    gain[255] = log2_h;

    // Smooth Ks and compute slope rho (`hdr_derive_tables`):
    let step = (HDR_DOMAIN_HI - HDR_DOMAIN_LO) / 255.0;
    let s_px = HDR_SMOOTHING_STOPS / step;
    let r = (3.0 * s_px).ceil() as isize;
    let two_s2 = 2.0 * s_px.max(1e-6) * s_px.max(1e-6);
    let mut w = Vec::with_capacity((2 * r + 1) as usize);
    let mut ws = 0.0;
    for j in -r..=r {
        let v = (-((j * j) as f64) / two_s2).exp();
        w.push(v);
        ws += v;
    }
    let mut ks = vec![0.0; 256];
    for i in 0..256isize {
        let mut acc = 0.0;
        for j in -r..=r {
            let idx = (i + j).clamp(0, 255) as usize;
            acc += w[(j + r) as usize] * gain[idx];
        }
        ks[i as usize] = (acc / ws).clamp(0.0, log2_h);
    }
    let mut slope = vec![0.0; 256];
    for i in 0..256isize {
        let a = (i - 1).max(0) as usize;
        let b = (i + 1).min(255) as usize;
        slope[i as usize] = (ks[b] - ks[a]) / (((b - a) as f64) * step);
    }

    Ok(HdrSessionCurve {
        lo_log2: HDR_DOMAIN_LO as f32,
        hi_log2: HDR_DOMAIN_HI as f32,
        top_log2: log2_h as f32,
        kappa: HDR_KAPPA as f32,
        rho_max: HDR_RHO_MAX as f32,
        tau: HDR_DETAIL_CLAMP as f32,
        grain_sigma_px,
        ks_256: ks.into_iter().map(|v| v as f32).collect(),
        slope_256: slope.into_iter().map(|v| v as f32).collect(),
    })
}

// ---------------------------------------------------------------------------
// CAT16 Planckian SceneLayerWire (`SceneLayerWire.swift`)
// ---------------------------------------------------------------------------

fn planck_uv(t: f64) -> [f64; 2] {
    let u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t)
        / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
    let v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t)
        / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
    [u, v]
}

fn planck_normal(t: f64) -> [f64; 2] {
    let p_hi = planck_uv(t * 1.0001);
    let p_lo = planck_uv(t * 0.9999);
    let dx = p_hi[0] - p_lo[0];
    let dy = p_hi[1] - p_lo[1];
    let mut nx = -dy;
    let mut ny = dx;
    let len = nx.hypot(ny).max(1e-18);
    nx /= len;
    ny /= len;
    if ny > 0.0 {
        [nx, ny]
    } else {
        [-nx, -ny]
    }
}

fn xyz_to_uv(xyz: [f64; 3]) -> [f64; 2] {
    let d = (xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2]).max(1e-18);
    [4.0 * xyz[0] / d, 6.0 * xyz[1] / d]
}

fn uv_to_xyz(uv: [f64; 2], y: f64) -> [f64; 3] {
    let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    let x = 3.0 * uv[0] / d;
    let yy = (2.0 * uv[1] / d).max(1e-18);
    [x / yy * y, y, (1.0 - x - yy) / yy * y]
}

fn cct_duv(p: [f64; 2]) -> (f64, f64) {
    let dist = |mired: f64| -> f64 {
        let q = planck_uv(1e6 / mired);
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        dx * dx + dy * dy
    };
    let mut lo = 1e6 / 25000.0;
    let mut hi = 1e6 / 1000.0;
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut a = hi - g * (hi - lo);
    let mut b = lo + g * (hi - lo);
    for _ in 0..100 {
        if dist(a) < dist(b) {
            hi = b;
        } else {
            lo = a;
        }
        a = hi - g * (hi - lo);
        b = lo + g * (hi - lo);
    }
    let t = 1e6 / (0.5 * (lo + hi));
    let pl = planck_uv(t);
    let n = planck_normal(t);
    let duv = (p[0] - pl[0]) * n[0] + (p[1] - pl[1]) * n[1];
    (t, duv)
}

/// Computes `(rgb_to_cone, cone_to_rgb)` in `input_color_space` (`scene_layers.cpp::scene_layer_cone_matrix`).
pub fn scene_layer_cone_matrices(
    colour: &Colour,
    input_color_space: &str,
) -> Result<(Mat3, Mat3), SpkError> {
    let to_xyz = colour.matrix_rgb_to_xyz(input_color_space, None, "CAT16")?;
    let cat16 = colour.cat_matrix("CAT16")?;
    let cone = cat16.mul_mat(&to_xyz);
    let inv = cone
        .inverse()
        .ok_or_else(|| SpkError::Other("singular scene layer cone matrix".into()))?;
    Ok((cone, inv))
}

/// Converts `SceneMaskPlane` (`exposure_ev, temperature, tint, opacity`) to `(log_gain[3], coverage)`
/// matching `SceneLayerWire.swift::logGain`.
pub fn scene_mask_log_gain(
    colour: &Colour,
    input_color_space: &str,
    plane: &SceneMaskPlane,
) -> Result<([f64; 3], f64), SpkError> {
    const MIRED_PER_UNIT: f64 = 1.06;
    const DUV_PER_UNIT: f64 = 0.000_34;

    let cov = (plane.opacity as f64).clamp(0.0, 1.0);
    let e = (plane.exposure_ev as f64) * std::f64::consts::LN_2;
    let tau = plane.temperature as f64;
    let nu = plane.tint as f64;
    if tau == 0.0 && nu == 0.0 {
        return Ok(([e, e, e], cov));
    }

    let to_xyz = colour.matrix_rgb_to_xyz(input_color_space, None, "CAT16")?;
    let cat16 = colour.cat_matrix("CAT16")?;
    let cat16_inv = cat16.inverse().unwrap_or_else(Mat3::identity);

    let white_xyz = to_xyz.apply([1.0, 1.0, 1.0]);
    let (kelvin, duv) = cct_duv(xyz_to_uv(white_xyz));
    let mired = (1e6 / kelvin - MIRED_PER_UNIT * tau).clamp(1e6 / 25000.0, 1e6 / 1000.0);
    let t1 = 1e6 / mired;
    let pl1 = planck_uv(t1);
    let n1 = planck_normal(t1);
    let uv1 = [
        pl1[0] + (duv + DUV_PER_UNIT * nu) * n1[0],
        pl1[1] + (duv + DUV_PER_UNIT * nu) * n1[1],
    ];
    let cone0 = cat16.apply(white_xyz);
    let cone1 = cat16.apply(uv_to_xyz(uv1, white_xyz[1]));
    let mut w = [
        cone0[0] / cone1[0].max(1e-18),
        cone0[1] / cone1[1].max(1e-18),
        cone0[2] / cone1[2].max(1e-18),
    ];
    let y = cat16_inv.apply([w[0] * cone0[0], w[1] * cone0[1], w[2] * cone0[2]])[1];
    let y_scale = white_xyz[1] / y.max(1e-18);
    for wv in &mut w {
        *wv *= y_scale;
    }
    Ok(([e + w[0].ln(), e + w[1].ln(), e + w[2].ln()], cov))
}
