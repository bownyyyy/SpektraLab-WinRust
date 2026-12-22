//! Optical diffusion filter PSF (4 families: `glimmerglass`, `black_pro_mist`, `pro_mist`, `cinebloom`),
//! Lawson-Hanson NNLS multi-scale pyramid solver, Seidel lens aberration parameters, and
//! back-reflection halation PSF (`120 um` cellulose triacetate Fresnel TIR 4-Gaussian mixture).
//! Exact 1:1 port of `diffusion_psf.cpp` & `halation_psf.hpp`.

use std::sync::OnceLock;
use spk_contracts::SpkError;

use super::numeric::erf;

pub const BACK_REFLECTION_COMPONENTS: usize = 4;
pub const BACK_REFLECTION_SIGMA_OVER_BASE: [[f64; 3]; BACK_REFLECTION_COMPONENTS] = [
    [0.184586, 0.178469, 0.170237],
    [1.121207, 1.000078, 0.546805],
    [1.651048, 1.581389, 0.808738],
    [4.677567, 9.448921, 1.340598],
];
pub const BACK_REFLECTION_WEIGHT: [[f64; 3]; BACK_REFLECTION_COMPONENTS] = [
    [0.041510, 0.106789, 0.202791],
    [-0.500000, -0.500000, 0.156578],
    [1.034500, 1.384389, -0.500000],
    [0.423990, 0.008822, 1.140631],
];
pub const BACK_REFLECTION_STRENGTH: [f64; 3] = [0.30, 0.03, 0.003];
pub const HEADROOM_CLIP_FROM_EV: f64 = -1.0;
pub const HEADROOM_CLIP_TO_EV: f64 = -0.25;

#[derive(Clone, Debug)]
pub struct HalationParams {
    pub active: bool,
    pub antihalation_removed: bool,
    pub back_reflection: bool,
    pub scatter_amount: f64,
    pub scatter_spatial_scale: f64,
    pub halation_amount: f64,
    pub halation_spatial_scale: f64,
    pub scatter_core_um: [f64; 3],
    pub scatter_tail_um: [f64; 3],
    pub scatter_tail_weight: [f64; 3],
    pub boost_ev: f64,
    pub boost_range: f64,
    pub protect_ev: f64,
    pub base_thickness_um: f64,
    pub headroom_ev: f64,
    pub headroom_from_ev: f64,
    pub headroom_to_ev: f64,
    pub halation_strength: [f64; 3],
    pub halation_first_sigma_um: [f64; 3],
    pub halation_n_bounces: usize,
    pub halation_bounce_decay: f64,
    pub halation_renormalize: bool,
}

impl Default for HalationParams {
    fn default() -> Self {
        Self {
            active: true,
            antihalation_removed: false,
            back_reflection: false,
            scatter_amount: 1.0,
            scatter_spatial_scale: 1.0,
            halation_amount: 1.0,
            halation_spatial_scale: 1.0,
            scatter_core_um: [2.2, 2.0, 1.6],
            scatter_tail_um: [9.3, 9.7, 9.1],
            scatter_tail_weight: [0.78, 0.65, 0.67],
            boost_ev: 0.0,
            boost_range: 0.3,
            protect_ev: 4.0,
            base_thickness_um: 120.0,
            headroom_ev: 4.0,
            headroom_from_ev: 1.5,
            headroom_to_ev: 2.5,
            halation_strength: [0.05, 0.015, 0.0],
            halation_first_sigma_um: [65.0, 65.0, 65.0],
            halation_n_bounces: 3,
            halation_bounce_decay: 0.5,
            halation_renormalize: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DiffusionFilterParams {
    pub active: bool,
    pub filter_family: String,
    pub strength: f64,
    pub spatial_scale: f64,
    pub halo_warmth: f64,
    pub core_intensity: f64,
    pub core_size: f64,
    pub halo_intensity: f64,
    pub halo_size: f64,
    pub bloom_intensity: f64,
    pub bloom_size: f64,
}

impl Default for DiffusionFilterParams {
    fn default() -> Self {
        Self {
            active: false,
            filter_family: "black_pro_mist".to_owned(),
            strength: 0.5,
            spatial_scale: 1.0,
            halo_warmth: 0.0,
            core_intensity: 1.0,
            core_size: 1.0,
            halo_intensity: 1.0,
            halo_size: 1.0,
            bloom_intensity: 1.0,
            bloom_size: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LensAberrationsParams {
    pub active: bool,
    pub field_curvature_um: f64,
    pub astigmatism_um: f64,
    pub field_exponent: f64,
    pub sharp_radius: f64,
    pub coma_um: f64,
    pub spherical_amount: f64,
    pub spherical_um: f64,
    pub lateral_ca_r: f64,
    pub lateral_ca_b: f64,
    pub loca_um: f64,
    pub loca_sign: String,
    pub loca_highlight_gate: f64,
}

impl Default for LensAberrationsParams {
    fn default() -> Self {
        Self {
            active: false,
            field_curvature_um: 0.0,
            astigmatism_um: 0.0,
            field_exponent: 2.0,
            sharp_radius: 0.0,
            coma_um: 0.0,
            spherical_amount: 0.0,
            spherical_um: 60.0,
            lateral_ca_r: 0.0,
            lateral_ca_b: 0.0,
            loca_um: 0.0,
            loca_sign: "purple".to_owned(),
            loca_highlight_gate: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GroupShape {
    pub lambda_um: f64,
    pub spread: f64,
    pub n_components: usize,
    pub alpha: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct FamilyShape {
    pub core: GroupShape,
    pub halo: GroupShape,
    pub bloom: GroupShape,
    pub w_c: f64,
    pub w_h: f64,
    pub w_b: f64,
    pub halo_warmth_base: f64,
}

struct NamedFamily {
    name: &'static str,
    shape: FamilyShape,
    gain: f64,
}

const FAMILIES: [NamedFamily; 4] = [
    NamedFamily {
        name: "glimmerglass",
        shape: FamilyShape {
            core: GroupShape { lambda_um: 10.0, spread: 1.5, n_components: 2, alpha: 3.0 },
            halo: GroupShape { lambda_um: 50.0, spread: 2.0, n_components: 3, alpha: 3.0 },
            bloom: GroupShape { lambda_um: 260.0, spread: 2.5, n_components: 4, alpha: 3.2 },
            w_c: 0.60,
            w_h: 0.30,
            w_b: 0.10,
            halo_warmth_base: 0.0,
        },
        gain: 0.65,
    },
    NamedFamily {
        name: "black_pro_mist",
        shape: FamilyShape {
            core: GroupShape { lambda_um: 16.0, spread: 1.5, n_components: 2, alpha: 3.0 },
            halo: GroupShape { lambda_um: 95.0, spread: 2.0, n_components: 3, alpha: 3.0 },
            bloom: GroupShape { lambda_um: 380.0, spread: 2.5, n_components: 4, alpha: 3.5 },
            w_c: 0.40,
            w_h: 0.47,
            w_b: 0.13,
            halo_warmth_base: 0.65,
        },
        gain: 0.75,
    },
    NamedFamily {
        name: "pro_mist",
        shape: FamilyShape {
            core: GroupShape { lambda_um: 14.0, spread: 1.5, n_components: 2, alpha: 3.0 },
            halo: GroupShape { lambda_um: 150.0, spread: 2.0, n_components: 3, alpha: 3.0 },
            bloom: GroupShape { lambda_um: 650.0, spread: 2.5, n_components: 4, alpha: 2.9 },
            w_c: 0.28,
            w_h: 0.42,
            w_b: 0.30,
            halo_warmth_base: 0.40,
        },
        gain: 1.05,
    },
    NamedFamily {
        name: "cinebloom",
        shape: FamilyShape {
            core: GroupShape { lambda_um: 20.0, spread: 1.5, n_components: 2, alpha: 3.0 },
            halo: GroupShape { lambda_um: 200.0, spread: 2.0, n_components: 3, alpha: 3.0 },
            bloom: GroupShape { lambda_um: 1000.0, spread: 2.5, n_components: 4, alpha: 2.5 },
            w_c: 0.22,
            w_h: 0.30,
            w_b: 0.48,
            halo_warmth_base: 0.85,
        },
        gain: 1.00,
    },
];

const BREAKS: [f64; 5] = [0.125, 0.25, 0.5, 1.0, 2.0];
const FRACTION: [f64; 5] = [0.10, 0.20, 0.35, 0.55, 0.75];
const WARMTH_AXIS: [f64; 3] = [1.30, 0.15, -1.45];

fn np_linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let mut y = vec![0.0; n];
    let step = (hi - lo) / ((n - 1) as f64);
    for i in 0..n {
        y[i] = (i as f64) * step + lo;
    }
    y[n - 1] = hi;
    y
}

fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x < xp[0] {
        return fp[0];
    }
    if x > xp[n - 1] {
        return fp[n - 1];
    }
    let mut j = 0usize;
    while j + 1 < n && xp[j + 1] <= x {
        j += 1;
    }
    if j == n - 1 || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    slope * (x - xp[j]) + fp[j]
}

#[derive(Clone, Debug)]
pub struct ExponentialComp {
    pub lambda_um: f64,
    pub weight: [f64; 3],
    pub group: i32,
}

#[derive(Clone, Debug, Default)]
pub struct DiffusionPsf {
    pub p_s: f64,
    pub exps: Vec<ExponentialComp>,
}

pub fn strength_to_scatter(strength: f64, family: &str) -> f64 {
    if strength <= 0.0 {
        return 0.0;
    }
    let log_s = strength.max(1e-6).log2();
    let log_b = BREAKS.map(f64::log2);
    let base_total = np_interp(log_s, &log_b, &FRACTION);
    let gain = FAMILIES
        .iter()
        .find(|f| f.name == family)
        .map_or(1.0, |f| f.gain);
    (base_total * gain).clamp(0.0, 0.99)
}

fn expand_group(group: &GroupShape, bloom: bool) -> (Vec<f64>, Vec<f64>) {
    let n = group.n_components.max(1);
    if n == 1 || group.spread <= 1.0 {
        return (vec![group.lambda_um], vec![1.0]);
    }
    let log_lo = (group.lambda_um / group.spread).ln();
    let log_hi = (group.lambda_um * group.spread).ln();
    let lambdas: Vec<f64> = np_linspace(log_lo, log_hi, n).into_iter().map(f64::exp).collect();
    let mut weights = vec![1.0; n];
    if bloom {
        for k in 0..n {
            weights[k] = lambdas[k].powf(2.0 - group.alpha);
        }
    }
    let total: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= total;
    }
    (lambdas, weights)
}

fn halo_channel_weights(weights: &[f64], warmth_in: f64) -> [Vec<f64>; 3] {
    let n = weights.len();
    if n < 2 {
        return [weights.to_vec(), weights.to_vec(), weights.to_vec()];
    }
    let warmth = warmth_in.clamp(-1.5, 1.5);
    let mut g = np_linspace(-1.0, 1.0, n);
    let w_sum: f64 = weights.iter().sum();
    let gw_sum: f64 = g.iter().zip(weights.iter()).map(|(&gv, &wv)| gv * wv).sum();
    let avg = gw_sum / w_sum;
    for gv in &mut g {
        *gv -= avg;
    }
    let mut out: [Vec<f64>; 3] = Default::default();
    for c in 0..3 {
        let raw: Vec<f64> = (0..n)
            .map(|k| (weights[k] * (1.0 + warmth * WARMTH_AXIS[c] * g[k])).max(0.0))
            .collect();
        let s: f64 = raw.iter().sum();
        if s > 0.0 {
            out[c] = raw.into_iter().map(|v| v * (w_sum / s)).collect();
        } else {
            out[c] = weights.to_vec();
        }
    }
    out
}

pub fn build_diffusion_psf(p: &DiffusionFilterParams) -> Result<DiffusionPsf, SpkError> {
    let base = FAMILIES
        .iter()
        .find(|f| f.name == p.filter_family)
        .ok_or_else(|| SpkError::InvalidParam(format!("unknown diffusion family '{}'", p.filter_family)))?
        .shape;
    if !p.active || p.strength <= 0.0 || p.spatial_scale <= 0.0 {
        return Ok(DiffusionPsf::default());
    }
    let p_s = strength_to_scatter(p.strength, &p.filter_family);
    if p_s <= 0.0 {
        return Ok(DiffusionPsf::default());
    }

    let mut cfg = base;
    let w_c = base.w_c * p.core_intensity.max(0.0);
    let w_h = base.w_h * p.halo_intensity.max(0.0);
    let w_b = base.w_b * p.bloom_intensity.max(0.0);
    let total = w_c + w_h + w_b;
    if total > 0.0 {
        cfg.core.lambda_um *= p.core_size.max(1e-6);
        cfg.halo.lambda_um *= p.halo_size.max(1e-6);
        cfg.bloom.lambda_um *= p.bloom_size.max(1e-6);
        cfg.w_c = w_c / total;
        cfg.w_h = w_h / total;
        cfg.w_b = w_b / total;
    }

    let warmth = cfg.halo_warmth_base + p.halo_warmth;
    let scale = p.spatial_scale.max(1e-6);
    let (cl, cw) = expand_group(&cfg.core, false);
    let (hl, hw) = expand_group(&cfg.halo, false);
    let (bl, bw) = expand_group(&cfg.bloom, true);
    let halo_ch = halo_channel_weights(&hw, warmth);

    let mut exps = Vec::new();
    for k in 0..cl.len() {
        let w = cfg.w_c * cw[k];
        exps.push(ExponentialComp {
            lambda_um: cl[k] * scale,
            weight: [w, w, w],
            group: 0,
        });
    }
    for k in 0..hl.len() {
        exps.push(ExponentialComp {
            lambda_um: hl[k] * scale,
            weight: [
                cfg.w_h * halo_ch[0][k],
                cfg.w_h * halo_ch[1][k],
                cfg.w_h * halo_ch[2][k],
            ],
            group: 1,
        });
    }
    for k in 0..bl.len() {
        let w = cfg.w_b * bw[k];
        exps.push(ExponentialComp {
            lambda_um: bl[k] * scale,
            weight: [w, w, w],
            group: 2,
        });
    }
    Ok(DiffusionPsf { p_s, exps })
}

fn u_k1(u: f64) -> f64 {
    if u <= 0.0 {
        return 1.0;
    }
    if u <= 2.0 {
        let t = u / 3.75;
        let t2 = t * t;
        let i1 = u
            * (0.5
                + t2 * (0.87890594
                    + t2 * (0.51498869
                        + t2 * (0.15084934
                            + t2 * (0.02658733 + t2 * (0.00301532 + t2 * 0.00032411))))));
        let y = (u / 2.0) * (u / 2.0);
        return u * (u / 2.0).ln() * i1
            + 1.0
            + y * (0.15443144
                + y * (-0.67278579
                    + y * (-0.18156897
                        + y * (-0.01919402 + y * (-0.00110404 + y * -0.00004686)))));
    }
    let z = 2.0 / u;
    let s = 1.25331414
        + z * (0.23498619
            + z * (-0.03655620
                + z * (0.01504268
                    + z * (-0.00780353 + z * (0.00325614 + z * -0.00068245)))));
    u.sqrt() * (-u).exp() * s
}

pub fn exp_lsf_cell(x: f64, lambda_px: f64) -> f64 {
    let l = lambda_px.max(1e-6);
    let n = 16usize;
    let a = x - 0.5;
    let h = 1.0 / (n as f64);
    let f = |t: f64| u_k1(t.abs() / l) / (std::f64::consts::PI * l);
    let mut s = f(a) + f(a + 1.0);
    for i in 1..n {
        let coeff = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += coeff * f(a + (i as f64) * h);
    }
    s * h / 3.0
}

pub fn gauss_lsf_cell(x: f64, sigma_px: f64) -> f64 {
    let s = sigma_px.max(1e-6) * std::f64::consts::SQRT_2;
    0.5 * (erf((x + 0.5) / s) - erf((x - 0.5) / s))
}

fn down1(v: &[f64]) -> Vec<f64> {
    let n = v.len() as isize;
    let m = ((v.len() + 1) / 2) as isize;
    let mut o = vec![0.0; m as usize];
    const C: [f64; 6] = [
        1.0 / 32.0,
        5.0 / 32.0,
        10.0 / 32.0,
        10.0 / 32.0,
        5.0 / 32.0,
        1.0 / 32.0,
    ];
    for i in 0..m {
        for t in 0..6isize {
            let idx = (2 * i - 2 + t).clamp(0, n - 1) as usize;
            o[i as usize] += C[t as usize] * v[idx];
        }
    }
    o
}

fn up1(c: &[f64], n: usize) -> Vec<f64> {
    let m = c.len() as isize;
    let mut o = vec![0.0; n];
    const EV: [f64; 3] = [5.0 / 16.0, 10.0 / 16.0, 1.0 / 16.0];
    const OD: [f64; 3] = [1.0 / 16.0, 10.0 / 16.0, 5.0 / 16.0];
    for j in 0..n {
        let b = (j / 2) as isize;
        let w = if j % 2 == 1 { &OD } else { &EV };
        for t in 0..3isize {
            let idx = (b - 1 + t).clamp(0, m - 1) as usize;
            o[j] += w[t as usize] * c[idx];
        }
    }
    o
}

pub fn pyramid_basis(k_in: usize) -> &'static [f64] {
    static BASES: OnceLock<Vec<Vec<f64>>> = OnceLock::new();
    let all = BASES.get_or_init(|| {
        let mut cache = vec![Vec::new(); 14];
        for k in 1..14usize {
            let span = 1usize << k;
            let n = span * 24 + 64;
            let centre = (n / 2) / span * span;
            let phases = span.min(32);
            let half = span * 10;
            let mut acc = vec![0.0; half + 1];
            for ph in 0..phases {
                let q = centre + ph * span / phases;
                let mut v = vec![0.0; n];
                v[q] = 1.0;
                let mut lv = vec![v];
                for _ in 1..=k {
                    lv.push(down1(lv.last().unwrap()));
                }
                let mut u = lv.last().unwrap().clone();
                for l in (1..=k).rev() {
                    u = up1(&u, lv[l - 1].len());
                }
                for d in -(half as isize)..=(half as isize) {
                    let j = (q as isize) + d;
                    if j >= 0 && (j as usize) < n {
                        acc[d.unsigned_abs()] += if d == 0 { 1.0 } else { 0.5 } * u[j as usize];
                    }
                }
            }
            let mut mass = acc[0];
            for d in 1..acc.len() {
                mass += 2.0 * acc[d];
            }
            for a in &mut acc {
                *a /= mass;
            }
            cache[k] = acc;
        }
        cache
    });
    let k = k_in.clamp(1, 13);
    &all[k]
}

fn nnls(a_mat: &[f64], b_vec: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    let mut p_set = vec![false; n];

    let solve_p = |p_flags: &[bool]| -> Vec<f64> {
        let idx: Vec<usize> = (0..n).filter(|&j| p_flags[j]).collect();
        let p = idx.len();
        let mut m_sq = vec![0.0; p * p];
        let mut r = vec![0.0; p];
        for i in 0..m {
            for a in 0..p {
                let va = a_mat[i * n + idx[a]];
                r[a] += va * b_vec[i];
                for c in 0..p {
                    m_sq[a * p + c] += va * a_mat[i * n + idx[c]];
                }
            }
        }
        for a in 0..p {
            m_sq[a * p + a] *= 1.0 + 1e-12;
        }
        for c in 0..p {
            let mut piv = c;
            for a in (c + 1)..p {
                if m_sq[a * p + c].abs() > m_sq[piv * p + c].abs() {
                    piv = a;
                }
            }
            if piv != c {
                for t in 0..p {
                    m_sq.swap(c * p + t, piv * p + t);
                }
                r.swap(c, piv);
            }
            let d = m_sq[c * p + c];
            if d.abs() < 1e-300 {
                continue;
            }
            for a in (c + 1)..p {
                let f = m_sq[a * p + c] / d;
                for t in c..p {
                    m_sq[a * p + t] -= f * m_sq[c * p + t];
                }
                r[a] -= f * r[c];
            }
        }
        let mut s = vec![0.0; p];
        for a in (0..p).rev() {
            let mut v = r[a];
            for t in (a + 1)..p {
                v -= m_sq[a * p + t] * s[t];
            }
            let d = m_sq[a * p + a];
            s[a] = if d.abs() > 1e-300 { v / d } else { 0.0 };
        }
        let mut z = vec![0.0; n];
        for a in 0..p {
            z[idx[a]] = s[a];
        }
        z
    };

    let scale = b_vec.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let tol = 1e-12 * scale.max(1e-300);
    for _ in 0..(3 * n) {
        let mut w = vec![0.0; n];
        for i in 0..m {
            let mut r = b_vec[i];
            for j in 0..n {
                r -= a_mat[i * n + j] * x[j];
            }
            for j in 0..n {
                w[j] += a_mat[i * n + j] * r;
            }
        }
        let mut best_j: Option<usize> = None;
        let mut best = tol;
        for t in 0..n {
            if !p_set[t] && w[t] > best {
                best = w[t];
                best_j = Some(t);
            }
        }
        let Some(j) = best_j else { break };
        p_set[j] = true;
        for _ in 0..(3 * n) {
            let z = solve_p(&p_set);
            if (0..n).all(|t| !p_set[t] || z[t] > 0.0) {
                x = z;
                break;
            }
            let mut alpha = 1.0_f64;
            for t in 0..n {
                if p_set[t] && z[t] <= 0.0 {
                    let den = x[t] - z[t];
                    if den > 0.0 {
                        alpha = alpha.min(x[t] / den);
                    }
                }
            }
            for t in 0..n {
                x[t] += alpha * (z[t] - x[t]);
                if p_set[t] && x[t] <= 1e-15 {
                    p_set[t] = false;
                    x[t] = 0.0;
                }
            }
        }
    }
    x
}

#[derive(Clone, Debug, Default)]
pub struct MassHold {
    pub value: [f64; 3],
    pub total: [f64; 3],
    pub inside: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct PyramidFit {
    pub levels: usize,
    pub a: Vec<[f64; 3]>,
    pub fir_r: usize,
    pub fir: Vec<[f64; 3]>,
    pub lsf_rms: [f64; 3],
}

pub fn fit_pyramid(
    target: &[Vec<f64>; 3],
    max_levels: usize,
    min_level: usize,
    inner: usize,
    hold: Option<&MassHold>,
) -> PyramidFit {
    if target[0].is_empty() {
        return PyramidFit::default();
    }
    let x_max = target[0].len() - 1;
    let mut k_top = 0usize;
    while k_top < max_levels.min(13) && (1usize << (k_top + 1)) <= (2 * x_max).max(2) {
        k_top += 1;
    }
    let mut cols = Vec::new();
    if inner == 0 {
        cols.push(0usize);
    }
    for k in min_level.max(1)..=k_top {
        cols.push(k);
    }
    let n = cols.len();
    let mut out = PyramidFit {
        levels: 0,
        a: vec![[0.0; 3]; k_top + 1],
        ..PyramidFit::default()
    };
    if n == 0 {
        out.a.resize(1, [0.0; 3]);
        return out;
    }

    let mut xs = Vec::new();
    let mut span = Vec::new();
    let mut x = inner;
    while x <= x_max {
        let s = if x < 64 { 1 } else { (x / 16).max(1) };
        xs.push(x);
        span.push(if x == 0 {
            1.0
        } else {
            2.0 * (s.min(x_max - x + 1) as f64)
        });
        x += s;
    }
    let hold_mass = inner == 0 || hold.is_some();
    let m = xs.len() + usize::from(hold_mass);
    if m == 0 {
        out.a.resize(1, [0.0; 3]);
        return out;
    }
    let basis = |k: usize, xv: usize| -> f64 {
        if k == 0 {
            if xv == 0 { 1.0 } else { 0.0 }
        } else {
            let b = pyramid_basis(k);
            b.get(xv).copied().unwrap_or(0.0)
        }
    };

    for ch in 0..3 {
        let mut mass = target[ch][0];
        for xv in 1..=x_max {
            mass += 2.0 * target[ch][xv];
        }
        let mut a_mat = vec![0.0; m * n];
        let mut b_vec = vec![0.0; m];
        let peak = target[ch].iter().copied().fold(0.0_f64, f64::max);
        for (r, &xv) in xs.iter().enumerate() {
            let w = (span[r] * (1.0 + (xv as f64) / 8.0)).sqrt();
            for j in 0..n {
                a_mat[r * n + j] = w * basis(cols[j], xv);
            }
            b_vec[r] = w * target[ch][xv];
        }
        if hold_mass {
            let wm = 1e3 * (m as f64).sqrt();
            for j in 0..n {
                let k = cols[j];
                let inside = hold
                    .and_then(|h| h.inside.get(k).copied())
                    .unwrap_or(0.0);
                a_mat[(m - 1) * n + j] = wm * if hold.is_some() { 1.0 - inside } else { 1.0 };
            }
            b_vec[m - 1] = wm * hold.map_or(mass, |h| h.value[ch]);
        }
        let sol = nnls(&a_mat, &b_vec, m, n);
        for j in 0..n {
            out.a[cols[j]][ch] = sol[j];
        }
        let mut se = 0.0;
        let mut cnt = 0.0;
        for xv in inner..=x_max {
            let mut v = 0.0;
            for j in 0..n {
                v += sol[j] * basis(cols[j], xv);
            }
            let diff = v - target[ch][xv];
            se += diff * diff;
            cnt += 1.0;
        }
        out.lsf_rms[ch] = if peak > 0.0 && cnt > 0.0 {
            (se / cnt).sqrt() / peak
        } else {
            0.0
        };
    }

    for k in 1..=k_top {
        if out.a[k].iter().any(|&v| v > 0.0) {
            out.levels = k;
        }
    }
    out.a.resize(out.levels + 1, [0.0; 3]);
    out
}

pub fn pyramid_response_2d(fit: &PyramidFit, c: usize, dx: i32, dy: i32) -> f64 {
    let mut v = if dx == 0 && dy == 0 && !fit.a.is_empty() {
        fit.a[0][c]
    } else {
        0.0
    };
    let x = dx.unsigned_abs() as usize;
    let y = dy.unsigned_abs() as usize;
    for k in 1..=fit.levels {
        let a = fit.a[k][c];
        if a == 0.0 {
            continue;
        }
        let b = pyramid_basis(k);
        if x < b.len() && y < b.len() {
            v += a * b[x] * b[y];
        }
    }
    v
}

pub fn exp_cell_2d(dx: i32, dy: i32, lambda_px: f64) -> f64 {
    let l = lambda_px.max(1e-6);
    let centre = dx == 0 && dy == 0;
    if l < 24.0 / 512.0 {
        return if centre { 1.0 } else { 0.0 };
    }
    let n = (((if centre { 24.0 } else { 8.0 }) / l).ceil() as usize)
        .clamp(8, if centre { 512 } else { 128 });
    let h = 1.0 / (n as f64);
    let mut s = 0.0;
    for i in 0..n {
        let y = (dy as f64) - 0.5 + ((i as f64) + 0.5) * h;
        for j in 0..n {
            let x = (dx as f64) - 0.5 + ((j as f64) + 0.5) * h;
            s += (-(x * x + y * y).sqrt() / l).exp();
        }
    }
    s * h * h / (2.0 * std::f64::consts::PI * l * l)
}
