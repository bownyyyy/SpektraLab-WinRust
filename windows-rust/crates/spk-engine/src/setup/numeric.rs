//! Core double-precision linear algebra, IEEE-754 `erf`/`erfc`, interpolation, Gaussian/YvV kernels,
//! Brent's method, and FNV-1a hashing.

pub const NUM_WAVELENGTHS: usize = 81;
pub const K_SMALL_SIGMA_MAX: f64 = 3.0;
pub const SMALL_SIGMA_MAX: f64 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat3 {
    pub m: [[f64; 3]; 3],
}

impl Default for Mat3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Mat3 {
    pub const fn identity() -> Self {
        Self {
            m: [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
        }
    }

    pub const fn zero() -> Self {
        Self { m: [[0.0; 3]; 3] }
    }

    pub fn from_row_major_slice(s: &[f64]) -> Self {
        assert!(s.len() >= 9);
        Self {
            m: [
                [s[0], s[1], s[2]],
                [s[3], s[4], s[5]],
                [s[6], s[7], s[8]],
            ],
        }
    }

    pub fn to_row_major(&self) -> [f64; 9] {
        [
            self.m[0][0], self.m[0][1], self.m[0][2],
            self.m[1][0], self.m[1][1], self.m[1][2],
            self.m[2][0], self.m[2][1], self.m[2][2],
        ]
    }

    pub fn to_row_major_f32(&self) -> [f32; 9] {
        let r = self.to_row_major();
        [
            r[0] as f32, r[1] as f32, r[2] as f32,
            r[3] as f32, r[4] as f32, r[5] as f32,
            r[6] as f32, r[7] as f32, r[8] as f32,
        ]
    }

    /// Transposed flat array (`m^T` row-major), matching `spk_matmul3`, `spk_cctf_encode_matrix`, `spk_di_encode`
    /// where the shader evaluates `out[i] = sum_j M[3*j + i] * x[j] = sum_j self.m[i][j] * x[j]`.
    pub fn to_transposed_f32(&self) -> [f32; 9] {
        [
            self.m[0][0] as f32, self.m[1][0] as f32, self.m[2][0] as f32,
            self.m[0][1] as f32, self.m[1][1] as f32, self.m[2][1] as f32,
            self.m[0][2] as f32, self.m[1][2] as f32, self.m[2][2] as f32,
        ]
    }

    pub fn transpose(&self) -> Self {
        Self {
            m: [
                [self.m[0][0], self.m[1][0], self.m[2][0]],
                [self.m[0][1], self.m[1][1], self.m[2][1]],
                [self.m[0][2], self.m[1][2], self.m[2][2]],
            ],
        }
    }

    pub fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        [
            self.m[0][0] * x[0] + self.m[0][1] * x[1] + self.m[0][2] * x[2],
            self.m[1][0] * x[0] + self.m[1][1] * x[1] + self.m[1][2] * x[2],
            self.m[2][0] * x[0] + self.m[2][1] * x[1] + self.m[2][2] * x[2],
        ]
    }

    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let mut out = Self::zero();
        for i in 0..3 {
            for j in 0..3 {
                out.m[i][j] = self.m[i][0] * rhs.m[0][j]
                    + self.m[i][1] * rhs.m[1][j]
                    + self.m[i][2] * rhs.m[2][j];
            }
        }
        out
    }

    pub fn det(&self) -> f64 {
        self.m[0][0] * (self.m[1][1] * self.m[2][2] - self.m[1][2] * self.m[2][1])
            - self.m[0][1] * (self.m[1][0] * self.m[2][2] - self.m[1][2] * self.m[2][0])
            + self.m[0][2] * (self.m[1][0] * self.m[2][1] - self.m[1][1] * self.m[2][0])
    }

    pub fn inverse(&self) -> Option<Self> {
        let d = self.det();
        if d.abs() < 1e-18 {
            return None;
        }
        let inv_d = 1.0 / d;
        let a = &self.m;
        Some(Self {
            m: [
                [
                    (a[1][1] * a[2][2] - a[1][2] * a[2][1]) * inv_d,
                    (a[0][2] * a[2][1] - a[0][1] * a[2][2]) * inv_d,
                    (a[0][1] * a[1][2] - a[0][2] * a[1][1]) * inv_d,
                ],
                [
                    (a[1][2] * a[2][0] - a[1][0] * a[2][2]) * inv_d,
                    (a[0][0] * a[2][2] - a[0][2] * a[2][0]) * inv_d,
                    (a[0][2] * a[1][0] - a[0][0] * a[1][2]) * inv_d,
                ],
                [
                    (a[1][0] * a[2][1] - a[1][1] * a[2][0]) * inv_d,
                    (a[0][1] * a[2][0] - a[0][0] * a[2][1]) * inv_d,
                    (a[0][0] * a[1][1] - a[0][1] * a[1][0]) * inv_d,
                ],
            ],
        })
    }

    pub fn diag(d: [f64; 3]) -> Self {
        Self {
            m: [
                [d[0], 0.0, 0.0],
                [0.0, d[1], 0.0],
                [0.0, 0.0, d[2]],
            ],
        }
    }
}

/// Sign-preserving power (`colour.algebra.spow`): `sign(v) * |v|^p`.
pub fn spow(v: f64, p: f64) -> f64 {
    if v > 0.0 {
        v.powf(p)
    } else if v < 0.0 {
        -((-v).powf(p))
    } else {
        0.0
    }
}

/// IEEE-754 double-precision `erf(x)` (Cody 1969 / Sun fdlibm rational Chebyshev, accurate to < 1e-16).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax >= 6.0 {
        return x.signum();
    }
    if ax <= 0.84375 {
        if ax < 3.725290298461914e-9 {
            return x * (1.1283791670955126);
        }
        let z = x * x;
        const PP0: f64 = 1.28379167095512558561e-01;
        const PP1: f64 = -3.25042107247001499370e-01;
        const PP2: f64 = -2.84817495755985104766e-02;
        const PP3: f64 = -5.77027029648944159157e-03;
        const PP4: f64 = -2.37630166566501626084e-05;
        const QQ1: f64 = 3.97917223959155352819e-01;
        const QQ2: f64 = 6.50222499887672944485e-02;
        const QQ3: f64 = 5.08130628187576562776e-03;
        const QQ4: f64 = 1.32494738004321644526e-04;
        const QQ5: f64 = -3.96022827877536812320e-06;
        let r = PP0 + z * (PP1 + z * (PP2 + z * (PP3 + z * PP4)));
        let s = 1.0 + z * (QQ1 + z * (QQ2 + z * (QQ3 + z * (QQ4 + z * QQ5))));
        x + x * (r / s)
    } else if ax < 1.25 {
        const ERX: f64 = 8.45062911510467529297e-01;
        const PA0: f64 = -2.36211856075265944077e-03;
        const PA1: f64 = 4.14856118683748331666e-01;
        const PA2: f64 = -3.72207876035701323847e-01;
        const PA3: f64 = 3.18346619901161753674e-01;
        const PA4: f64 = -1.10894694282396677476e-01;
        const PA5: f64 = 3.54783043256182359371e-02;
        const PA6: f64 = -2.16637559486879084300e-03;
        const QA1: f64 = 1.06420880400844228286e-01;
        const QA2: f64 = 5.40397917702171048937e-01;
        const QA3: f64 = 7.18286544141962662868e-02;
        const QA4: f64 = 1.26171219808761642112e-01;
        const QA5: f64 = 1.36370839120290507362e-02;
        const QA6: f64 = 1.19844998467991074170e-02;
        let s = ax - 1.0;
        let p = PA0 + s * (PA1 + s * (PA2 + s * (PA3 + s * (PA4 + s * (PA5 + s * PA6)))));
        let q = 1.0 + s * (QA1 + s * (QA2 + s * (QA3 + s * (QA4 + s * (QA5 + s * QA6)))));
        let y = ERX + p / q;
        if x >= 0.0 { y } else { -y }
    } else {
        let y = 1.0 - erfc_tail(ax);
        if x >= 0.0 { y } else { -y }
    }
}

pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -6.0 {
        return 2.0;
    }
    if x >= 28.0 {
        return 0.0;
    }
    let ax = x.abs();
    if ax < 1.25 {
        1.0 - erf(x)
    } else {
        let r = erfc_tail(ax);
        if x >= 0.0 { r } else { 2.0 - r }
    }
}

fn erfc_tail(ax: f64) -> f64 {
    let s = 1.0 / (ax * ax);
    let (r, q) = if ax < 2.857142857142857 {
        const RA0: f64 = -9.86494403484714822705e-03;
        const RA1: f64 = -6.93858572707181764372e-01;
        const RA2: f64 = -1.05586262253232909814e+01;
        const RA3: f64 = -6.23753324503260060396e+01;
        const RA4: f64 = -1.62396669462573470355e+02;
        const RA5: f64 = -1.84605092906711035994e+02;
        const RA6: f64 = -8.12874355063065934246e+01;
        const RA7: f64 = -9.81432934416914548592e+00;
        const SA1: f64 = 1.96512716674392571292e+01;
        const SA2: f64 = 1.37657754143519042600e+02;
        const SA3: f64 = 4.34565877475229228821e+02;
        const SA4: f64 = 6.45387271733267880336e+02;
        const SA5: f64 = 4.29008140027567833386e+02;
        const SA6: f64 = 1.08635005541779435134e+02;
        const SA7: f64 = 6.57024977031928170135e+00;
        const SA8: f64 = -6.04244152148580987438e-02;
        let r = RA0 + s * (RA1 + s * (RA2 + s * (RA3 + s * (RA4 + s * (RA5 + s * (RA6 + s * RA7))))));
        let q = 1.0 + s * (SA1 + s * (SA2 + s * (SA3 + s * (SA4 + s * (SA5 + s * (SA6 + s * (SA7 + s * SA8)))))));
        (r, q)
    } else {
        const RB0: f64 = -9.86494292470009928597e-03;
        const RB1: f64 = -7.99283237680523006574e-01;
        const RB2: f64 = -1.77579549177547519889e+01;
        const RB3: f64 = -1.60636384855821916062e+02;
        const RB4: f64 = -6.37566443368389627722e+02;
        const RB5: f64 = -1.02509513161107724954e+03;
        const RB6: f64 = -4.83519191608651397019e+02;
        const SB1: f64 = 3.03380607434824582924e+01;
        const SB2: f64 = 3.25792512996573918826e+02;
        const SB3: f64 = 1.53672958608443695994e+03;
        const SB4: f64 = 3.19985821950859553908e+03;
        const SB5: f64 = 2.55305040643316442583e+03;
        const SB6: f64 = 4.74528541206955367215e+02;
        const SB7: f64 = -2.24409524465858183362e+01;
        let r = RB0 + s * (RB1 + s * (RB2 + s * (RB3 + s * (RB4 + s * (RB5 + s * RB6)))));
        let q = 1.0 + s * (SB1 + s * (SB2 + s * (SB3 + s * (SB4 + s * (SB5 + s * (SB6 + s * SB7))))));
        (r, q)
    };
    // Split ax into top 32 bits for exact z*z subtraction:
    let z = f64::from_bits(ax.to_bits() & 0xffffffff00000000);
    (-z * z - 0.5625).exp() * ((z - ax) * (z + ax) + r / q).exp() / ax
}

/// Strided `nanmin`.
pub fn nanmin(data: &[f64], start: usize, count: usize, stride: usize) -> f64 {
    let mut m = f64::INFINITY;
    for i in 0..count {
        let v = data[start + i * stride];
        if v.is_finite() && v < m {
            m = v;
        }
    }
    if m.is_finite() { m } else { 0.0 }
}

/// Strided `nanmax`.
pub fn nanmax(data: &[f64], start: usize, count: usize, stride: usize) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for i in 0..count {
        let v = data[start + i * stride];
        if v.is_finite() && v > m {
            m = v;
        }
    }
    if m.is_finite() { m } else { 0.0 }
}

/// Strided `nanmean`.
pub fn nanmean(data: &[f64], start: usize, count: usize, stride: usize) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    for i in 0..count {
        let v = data[start + i * stride];
        if v.is_finite() {
            s += v;
            n += 1;
        }
    }
    if n > 0 { s / (n as f64) } else { 0.0 }
}

/// Equivalent to `np.searchsorted(xs, x, side='right')`.
pub fn search_sorted_right(xs: &[f64], x: f64) -> usize {
    let mut lo = 0usize;
    let mut hi = xs.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if x < xs[mid] {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// 1D linear interpolation clamped to endpoint values (`np.interp(x, xp, fp)`).
/// Skips `NaN` pairs just like `numeric.cpp::interp`.
pub fn interp_clamped(xp: &[f64], fp: &[f64], x: f64) -> f64 {
    debug_assert_eq!(xp.len(), fp.len());
    let mut xs = Vec::with_capacity(xp.len());
    let mut ys = Vec::with_capacity(fp.len());
    for (&xv, &yv) in xp.iter().zip(fp.iter()) {
        if xv.is_finite() && yv.is_finite() {
            xs.push(xv);
            ys.push(yv);
        }
    }
    if xs.is_empty() {
        return 0.0;
    }
    if xs.len() == 1 || x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let idx = search_sorted_right(&xs, x);
    if idx == 0 {
        return ys[0];
    }
    if idx > last {
        return ys[last];
    }
    let x0 = xs[idx - 1];
    let x1 = xs[idx];
    let y0 = ys[idx - 1];
    let y1 = ys[idx];
    let dx = x1 - x0;
    if dx.abs() < 1e-30 {
        return y0;
    }
    y0 + (x - x0) / dx * (y1 - y0)
}

/// Full symmetric kernel `[-radius ..= +radius]` of length `2 * radius + 1`, normalized to 1.0.
/// Matches `numeric.cpp::gaussian_kernel_1d` (`scipy.ndimage.gaussian_filter1d`).
pub fn gaussian_kernel_1d(sigma: f64, truncate: f64) -> (usize, Vec<f64>) {
    if !(sigma > 0.0) {
        return (0, vec![1.0]);
    }
    let radius = (truncate * sigma + 0.5).floor() as usize;
    if radius == 0 {
        return (0, vec![1.0]);
    }
    let s2 = sigma * sigma;
    let mut full = vec![0.0; 2 * radius + 1];
    let mut total = 0.0;
    for k in -(radius as isize)..=(radius as isize) {
        let v = (-0.5 * (k as f64) * (k as f64) / s2).exp();
        full[(k + radius as isize) as usize] = v;
        total += v;
    }
    for v in &mut full {
        *v /= total;
    }
    (radius, full)
}

/// Young-van Vliet recursive Gaussian filter coefficients (`B, b1, b2, b3, m[9]`).
/// Exact port of `numeric.cpp::yvliet_weights` (Triggs & Sdika 2006 boundary matrix `M`).
#[derive(Clone, Copy, Debug)]
pub struct YvVWeights {
    pub b_in: f64,
    pub b1: f64,
    pub b2: f64,
    pub b3: f64,
    pub m: [f64; 9],
}

impl YvVWeights {
    pub fn coeffs4(&self) -> [f64; 4] {
        [self.b_in, self.b1, self.b2, self.b3]
    }
}

pub fn exponential_gaussian_fit(n: usize) -> Vec<(f64, f64)> {
    if n == 2 {
        vec![(0.6235, 0.9401), (0.3765, 2.5177)]
    } else {
        vec![(0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684)]
    }
}

pub fn yvliet_weights(sigma: f64) -> YvVWeights {
    let q = if sigma >= 2.5 {
        0.98711 * sigma - 0.96330
    } else {
        3.97156 - 4.14554 * (1.0 - 0.26891 * sigma).max(0.0).sqrt()
    };
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q * q + 0.422205 * q * q * q;
    let d1 = 2.44413 * q + 2.85619 * q * q + 1.26661 * q * q * q;
    let d2 = -(1.4281 * q * q + 1.26661 * q * q * q);
    let d3 = 0.422205 * q * q * q;

    let b1 = d1 / b0;
    let b2 = d2 / b0;
    let b3 = d3 / b0;
    let b_in = 1.0 - (b1 + b2 + b3);

    let a1 = b1;
    let a2 = b2;
    let a3 = b3;
    let scale = 1.0
        / ((1.0 + a1 - a2 + a3)
            * (1.0 - a1 - a2 - a3)
            * (1.0 + a2 + (a1 - a3) * a3));
    let m = [
        scale * (-a3 * a1 + 1.0 - a3 * a3 - a2),
        scale * ((a3 + a1) * (a2 + a3 * a1)),
        scale * (a3 * (a1 + a3 * a2)),
        scale * (a1 + a3 * a2),
        scale * (-(a2 - 1.0) * (a2 + a3 * a1)),
        scale * (-(a3 * a1 + a3 * a3 + a2 - 1.0) * a3),
        scale * (a3 * a1 + a2 + a1 * a1 - a2 * a2),
        scale * (a1 * a2 + a3 * a2 * a2 - a1 * a3 * a3 - a3 * a3 * a3 - a3 * a2 + a3),
        scale * (a3 * (a1 + a3 * a2)),
    ];

    YvVWeights {
        b_in,
        b1,
        b2,
        b3,
        m,
    }
}

/// Brent's root-finding algorithm (`curves.cpp::brent`, `xtol = 1e-10`).
pub fn brent<F: FnMut(f64) -> f64>(mut a: f64, mut b: f64, mut fa: f64, mut fb: f64, mut f: F, xtol: f64) -> f64 {
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..200 {
        if fb * fc > 0.0 {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * f64::EPSILON * b.abs() + 0.5 * xtol;
        let m = 0.5 * (c - b);
        if m.abs() <= tol || fb == 0.0 {
            return b;
        }
        if e.abs() < tol || fa.abs() <= fb.abs() {
            d = m;
            e = m;
        } else {
            let s = fb / fa;
            let (mut p, mut q) = if a == c {
                (2.0 * m * s, 1.0 - s)
            } else {
                let qq = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0)),
                    (qq - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < (3.0 * m * q - (tol * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol {
            d
        } else if m > 0.0 {
            tol
        } else {
            -tol
        };
        fb = f(b);
    }
    b
}

/// 64-bit FNV-1a hash matching C++ `fnv1a` in `cam16_bake.hpp` and `minilab.cpp`.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
