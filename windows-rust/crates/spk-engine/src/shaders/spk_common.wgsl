// spk_common.wgsl -- Shared WGSL primitives & canonical binding block for SpektraLab Layer 1.
//
// Pure WebGPU 1.0 WGSL (zero optional `wgpu::Features`).
// Every non-texture compute module shares this single set of unique `@group(0) @binding(0..7)`
// declarations so `naga::back::hlsl` + DXC never encounter duplicate register numbers.

struct UniformBlock {
    iv: array<vec4<u32>, 8>,
    fv: array<vec4<f32>, 40>,
}

@group(0) @binding(0) var<storage, read> s0: array<f32>;
@group(0) @binding(1) var<storage, read> s1: array<f32>;
@group(0) @binding(2) var<storage, read> s2: array<f32>;
@group(0) @binding(3) var<storage, read> s3: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst0: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst1: array<f32>;
@group(0) @binding(6) var<uniform> u: UniformBlock;
@group(0) @binding(7) var<storage, read> su0: array<u32>;

fn ui(idx: u32) -> u32 {
    return u.iv[idx >> 2u][idx & 3u];
}

fn uf(idx: u32) -> f32 {
    return u.fv[idx >> 2u][idx & 3u];
}

const SPK_LOG10_2: f32 = 0.3010299956639812;
const SPK_LOG2_10: f32 = 3.321928094887362;
const SPK_PI: f32 = 3.141592653589793;
const SPK_TWO_PI: f32 = 6.283185307179586;

fn flat_gid(global_id: vec3<u32>, num_wgs: vec3<u32>) -> u32 {
    return global_id.y * (num_wgs.x * 256u) + global_id.x;
}

fn spk_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}

fn spk_is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

fn spk_log10(v: f32) -> f32 {
    return log2(v) * SPK_LOG10_2;
}

fn spk_exp10(v: f32) -> f32 {
    return exp2(v * SPK_LOG2_10);
}

fn spk_pow_pos(v: f32, p: f32) -> f32 {
    if (v <= 0.0) {
        return 0.0;
    }
    return exp2(p * log2(v));
}

fn spow(v: f32, p: f32) -> f32 {
    if (v > 0.0) {
        return exp2(p * log2(v));
    }
    if (v < 0.0) {
        return -exp2(p * log2(-v));
    }
    return 0.0;
}

fn spk_atan2(y: f32, x: f32) -> f32 {
    if (x == 0.0 && y == 0.0) {
        return 0.0;
    }
    return atan2(y, x);
}

fn spk_smoothstep01(t_in: f32) -> f32 {
    let t = clamp(t_in, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn spk_smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let span = edge1 - edge0;
    if (abs(span) < 1e-20) {
        if (x >= edge1) {
            return 1.0;
        }
        return 0.0;
    }
    return spk_smoothstep01((x - edge0) / span);
}

fn spk_q16_3(v: vec3<f32>) -> vec3<f32> {
    let p01 = unpack2x16float(pack2x16float(vec2<f32>(v.x, v.y)));
    let p23 = unpack2x16float(pack2x16float(vec2<f32>(v.z, 0.0)));
    return vec3<f32>(p01.x, p01.y, p23.x);
}

// Binary search & linear curve interpolation over `s1` (`tables` storage buffer) with explicit base offsets:
// `xa` at `xa_off` (`K * 3`), `inv` at `inv_off` (`(K-1) * 3`), `y` at `y_off` (`K * 3`).
fn search_right_s1(xa_off: u32, stride: u32, ch: u32, k_len: u32, v: f32) -> u32 {
    var lo = 0u;
    var hi = k_len;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (s1[xa_off + mid * stride + ch] <= v) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn interp_channel_s1(xa_off: u32, inv_off: u32, y_off: u32, k_len: u32, ch: u32, v: f32) -> f32 {
    let x0 = s1[xa_off + ch];
    let xn = s1[xa_off + (k_len - 1u) * 3u + ch];
    if (v <= x0) {
        return s1[y_off + ch];
    }
    if (v >= xn) {
        return s1[y_off + (k_len - 1u) * 3u + ch];
    }
    let idx = search_right_s1(xa_off, 3u, ch, k_len, v);
    let low = idx - 1u;
    let t = (v - s1[xa_off + low * 3u + ch]) * s1[inv_off + low * 3u + ch];
    let y0 = s1[y_off + low * 3u + ch];
    let y1 = s1[y_off + (low + 1u) * 3u + ch];
    return y0 + t * (y1 - y0);
}

// Same over `s2` (used when `s1` holds a 3D LUT, e.g. `spk_minilab`):
fn search_right_s2(xa_off: u32, stride: u32, ch: u32, k_len: u32, v: f32) -> u32 {
    var lo = 0u;
    var hi = k_len;
    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        if (s2[xa_off + mid * stride + ch] <= v) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

fn interp_channel_s2(xa_off: u32, inv_off: u32, y_off: u32, k_len: u32, ch: u32, v: f32) -> f32 {
    let x0 = s2[xa_off + ch];
    let xn = s2[xa_off + (k_len - 1u) * 3u + ch];
    if (v <= x0) {
        return s2[y_off + ch];
    }
    if (v >= xn) {
        return s2[y_off + (k_len - 1u) * 3u + ch];
    }
    let idx = search_right_s2(xa_off, 3u, ch, k_len, v);
    let low = idx - 1u;
    let t = (v - s2[xa_off + low * 3u + ch]) * s2[inv_off + low * 3u + ch];
    let y0 = s2[y_off + low * 3u + ch];
    let y1 = s2[y_off + (low + 1u) * 3u + ch];
    return y0 + t * (y1 - y0);
}

// Transfer functions matching `core/colour.cpp::Cctf`:
// 0 = sRGB / Display P3, 1 = ProPhoto RGB, 2 = Adobe RGB (1998), 3 = BT.709/BT.2020, 4 = Linear.
fn cctf_decode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            if (0.040449936 >= v) {
                return v / 12.92;
            }
            return spow((v + 0.055) / 1.055, 2.4);
        }
        case 1u: {
            if (v < 16.0 * (1.0 / 512.0)) {
                return v / 16.0;
            }
            return spow(v, 1.8);
        }
        case 2u: {
            return spow(v, 563.0 / 256.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            let bp = alpha * spk_pow_pos(beta, 0.45) - (alpha - 1.0);
            if (bp > v) {
                return v / 4.5;
            }
            return spow((v + (alpha - 1.0)) / alpha, 1.0 / 0.45);
        }
        default: {
            return v;
        }
    }
}

fn cctf_encode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            if (v <= 0.0031308) {
                return 12.92 * v;
            }
            return 1.055 * spow(v, 1.0 / 2.4) - 0.055;
        }
        case 1u: {
            if (v < 1.0 / 512.0) {
                return v * 16.0;
            }
            return spow(v, 1.0 / 1.8);
        }
        case 2u: {
            return spow(v, 256.0 / 563.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            if (beta > v) {
                return v * 4.5;
            }
            return alpha * spow(v, 0.45) - (alpha - 1.0);
        }
        default: {
            return v;
        }
    }
}

fn reflect_index(i: i32, n: i32) -> i32 {
    if (0 <= i && i < n) {
        return i;
    }
    if (-n <= i && i < 0) {
        return -i - 1;
    }
    if (n <= i && i < 2 * n) {
        return 2 * n - 1 - i;
    }
    let period = 2 * n;
    var m = i % period;
    if (m < 0) {
        m += period;
    }
    if (m >= n) {
        m = period - 1 - m;
    }
    return m;
}

fn mirror_index(i_in: i32, n: i32) -> i32 {
    if (n <= 1) {
        return 0;
    }
    let period = 2 * (n - 1);
    var i = i_in;
    if (i < 0) {
        i = -i;
    }
    if (i >= period) {
        i = i % period;
    }
    if (i >= n) {
        i = period - i;
    }
    return i;
}

struct Df {
    hi: f32,
    lo: f32,
}

// Hardware IEEE-754 rounding barrier: XORing the 32-bit IEEE-754 bit pattern with runtime-zero
// `u.iv[7].w` (a 1-cycle integer op) prevents HLSL FXC/DXC from algebraically reassociating or
// cancelling `(a + b) - a -> b`, Dekker splits `ca - (ca - a) -> a`, or `fma(a, b, -p) -> 0`!
fn ieee_f32(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ u.iv[7].w);
}

fn two_sum(a: f32, b: f32) -> Df {
    let s = ieee_f32(a + b);
    let bb = ieee_f32(s - a);
    let s_bb = ieee_f32(s - bb);
    let e = ieee_f32(a - s_bb) + ieee_f32(b - bb);
    return Df(s, e);
}

fn quick_two_sum(a: f32, b: f32) -> Df {
    let s = ieee_f32(a + b);
    let s_a = ieee_f32(s - a);
    let e = b - s_a;
    return Df(s, e);
}

fn two_prod_fma(a: f32, b: f32) -> Df {
    let p = ieee_f32(a * b);
    let e = fma(a, b, -p);
    return Df(p, e);
}

fn two_prod_dekker(a: f32, b: f32) -> Df {
    let p = ieee_f32(a * b);
    let ca = ieee_f32(4097.0 * a);
    let ca_a = ieee_f32(ca - a);
    let ahi = ieee_f32(ca - ca_a);
    let alo = ieee_f32(a - ahi);
    let cb = ieee_f32(4097.0 * b);
    let cb_b = ieee_f32(cb - b);
    let bhi = ieee_f32(cb - cb_b);
    let blo = ieee_f32(b - bhi);
    let e1 = ieee_f32(ieee_f32(ahi * bhi) - p);
    let e2 = ieee_f32(e1 + ieee_f32(ahi * blo));
    let e3 = ieee_f32(e2 + ieee_f32(alo * bhi));
    let e = e3 + ieee_f32(alo * blo);
    return Df(p, e);
}

fn two_prod_mode(a: f32, b: f32, use_dekker: u32) -> Df {
    if (use_dekker != 0u) {
        return two_prod_dekker(a, b);
    }
    return two_prod_fma(a, b);
}

fn df_add(a: Df, b: Df) -> Df {
    var s = two_sum(a.hi, b.hi);
    let t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}

fn df_sub(a: Df, b: Df) -> Df {
    return df_add(a, Df(-b.hi, -b.lo));
}

fn df_mul_mode(a: Df, b: Df, use_dekker: u32) -> Df {
    var p = two_prod_mode(a.hi, b.hi, use_dekker);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return quick_two_sum(p.hi, p.lo);
}

fn df_mul_f_mode(a: Df, b: f32, use_dekker: u32) -> Df {
    var p = two_prod_mode(a.hi, b, use_dekker);
    p.lo += a.lo * b;
    return quick_two_sum(p.hi, p.lo);
}

struct GeomSourcePx {
    fx: Df,
    fy: Df,
}

fn spk_geometry_source_px(
    ox: u32,
    oy: u32,
    g0: vec4<f32>,
    g1: vec4<f32>,
    g2: vec4<f32>,
    g3: vec4<f32>,
    oh: u32,
    ow: u32,
    turns: u32,
    flips: u32,
    use_dekker: u32,
) -> GeomSourcePx {
    var u_px = f32(ox) + 0.5;
    var v_px = f32(oy) + 0.5;
    if ((flips & 1u) != 0u) {
        u_px = f32(ow) - u_px;
    }
    if ((flips & 2u) != 0u) {
        v_px = f32(oh) - v_px;
    }
    switch (turns) {
        case 1u: {
            let t = u_px;
            u_px = v_px;
            v_px = f32(ow) - t;
        }
        case 2u: {
            u_px = f32(ow) - u_px;
            v_px = f32(oh) - v_px;
        }
        case 3u: {
            let t = u_px;
            u_px = f32(oh) - v_px;
            v_px = t;
        }
        default: {}
    }
    let px = df_sub(df_mul_f_mode(Df(g0.x, g0.y), u_px, use_dekker), Df(g1.x, g1.y));
    let py = df_sub(df_mul_f_mode(Df(g0.z, g0.w), v_px, use_dekker), Df(g1.z, g1.w));
    let ca = Df(g3.x, g3.y);
    let sa = Df(g3.z, g3.w);
    let fx = df_add(
        Df(g2.x, g2.y),
        df_sub(df_mul_mode(px, ca, use_dekker), df_mul_mode(py, sa, use_dekker)),
    );
    let fy = df_add(
        Df(g2.z, g2.w),
        df_add(df_mul_mode(px, sa, use_dekker), df_mul_mode(py, ca, use_dekker)),
    );
    return GeomSourcePx(fx, fy);
}

fn mitchell(t: f32) -> f32 {
    let b_c = 1.0 / 3.0;
    let x = abs(t);
    if (x < 1.0) {
        return (1.0 / 6.0) * (
            (12.0 - 9.0 * b_c - 6.0 * b_c) * x * x * x
            + (-18.0 + 12.0 * b_c + 6.0 * b_c) * x * x
            + (6.0 - 2.0 * b_c)
        );
    }
    if (x < 2.0) {
        return (1.0 / 6.0) * (
            (-b_c - 6.0 * b_c) * x * x * x
            + (6.0 * b_c + 30.0 * b_c) * x * x
            + (-12.0 * b_c - 48.0 * b_c) * x
            + (8.0 * b_c + 24.0 * b_c)
        );
    }
    return 0.0;
}

fn safe_index(idx: i32, l_side: i32) -> i32 {
    if (idx < 0) {
        return -idx;
    }
    if (idx >= l_side) {
        return 2 * (l_side - 1) - idx;
    }
    return idx;
}

struct BaseFrac {
    base: i32,
    frac: f32,
}

fn base_frac(coord_in: f32, l_side: i32) -> BaseFrac {
    let upper = f32(l_side - 1);
    var coord = coord_in;
    if (coord <= 0.0) {
        coord = 0.0;
    }
    if (coord >= upper) {
        return BaseFrac(l_side - 2, 1.0);
    }
    let b = i32(floor(coord));
    return BaseFrac(b, coord - f32(b));
}

fn mulhi_u32(a: u32, b: u32) -> u32 {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let cy = ((p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu)) >> 16u;
    return p3 + (p1 >> 16u) + (p2 >> 16u) + cy;
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var ctr = ctr_in;
    var key = key_in;
    for (var r = 0; r < 10; r += 1) {
        let hi0 = mulhi_u32(0xD2511F53u, ctr.x);
        let lo0 = 0xD2511F53u * ctr.x;
        let hi1 = mulhi_u32(0xCD9E8D57u, ctr.z);
        let lo1 = 0xCD9E8D57u * ctr.z;
        ctr = vec4<u32>(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += 0x9E3779B9u;
        key.y += 0xBB67AE85u;
    }
    return ctr;
}

fn u01(x: u32) -> f32 {
    return (f32(x >> 8u) + 0.5) * (1.0 / 16777216.0);
}

struct Rng {
    ctr: vec4<u32>,
    key: vec2<u32>,
    buf: vec4<u32>,
    n: i32,
}

fn rng_init(pixel: u32, stream: u32, seed: u32) -> Rng {
    return Rng(vec4<u32>(pixel, stream, 0u, 0u), vec2<u32>(seed, 0u), vec4<u32>(0u), 0);
}

fn rng_next(rng: ptr<function, Rng>) -> f32 {
    if ((*rng).n == 0) {
        (*rng).buf = philox4x32_10((*rng).ctr, (*rng).key);
        (*rng).ctr.z += 1u;
        (*rng).n = 4;
    }
    let b = (*rng).buf;
    let v = b.x;
    (*rng).buf = vec4<u32>(b.y, b.z, b.w, b.x);
    (*rng).n -= 1;
    return u01(v);
}

fn rng_normal(rng: ptr<function, Rng>) -> f32 {
    let u1 = rng_next(rng);
    let u2 = rng_next(rng);
    return sqrt(-2.0 * log(u1)) * cos(SPK_TWO_PI * u2);
}

fn loggam(x: f32) -> f32 {
    let a0 = 8.333333333333333e-02;
    let a1 = -2.777777777777778e-03;
    let a2 = 7.936507936507937e-04;
    let a3 = -5.952380952380952e-04;
    let a4 = 8.417508417508418e-04;
    var x0 = x;
    var n = 0;
    if (x == 1.0 || x == 2.0) {
        return 0.0;
    }
    if (x <= 7.0) {
        n = i32(7.0 - x);
        x0 = x + f32(n);
    }
    let x2 = 1.0 / (x0 * x0);
    var gl0 = a4;
    gl0 = gl0 * x2 + a3;
    gl0 = gl0 * x2 + a2;
    gl0 = gl0 * x2 + a1;
    gl0 = gl0 * x2 + a0;
    var gl = gl0 / x0 + 0.5 * log(SPK_TWO_PI) + (x0 - 0.5) * log(x0) - x0;
    if (x <= 7.0) {
        for (var k = 1; k <= n; k += 1) {
            gl -= log(x0 - 1.0);
            x0 -= 1.0;
        }
    }
    return gl;
}

fn poisson_draw(rng: ptr<function, Rng>, mu: f32) -> f32 {
    if (mu >= 10.0) {
        let slam = sqrt(mu);
        let loglam = log(mu);
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let invalpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        for (var it = 0; it < 64; it += 1) {
            let u_val = rng_next(rng) - 0.5;
            let v_val = rng_next(rng);
            let us = 0.5 - abs(u_val);
            let k = floor((2.0 * a / us + b) * u_val + mu + 0.43);
            if (us >= 0.07 && v_val <= vr) {
                return k;
            }
            if (k < 0.0 || (us < 0.013 && v_val > us)) {
                continue;
            }
            if (log(v_val) + log(invalpha) - log(a / (us * us) + b) <= -mu + k * loglam - loggam(k + 1.0)) {
                return k;
            }
        }
        return floor(mu);
    }
    let enlam = exp(-mu);
    var x_cnt = 0.0;
    var prod = 1.0;
    for (var it = 0; it < 512; it += 1) {
        prod *= rng_next(rng);
        if (prod > enlam) {
            x_cnt += 1.0;
        } else {
            return x_cnt;
        }
    }
    return x_cnt;
}

fn layer_draw(rng: ptr<function, Rng>, d: f32, dmax: f32, n: f32, u_unif: f32) -> f32 {
    var p = d / dmax;
    p = clamp(p, 1e-6, 1.0 - 1e-6);
    let sat = 1.0 - p * u_unif * (1.0 - 1e-6);
    let rate = (n / sat) * p;
    let od = dmax / n;
    return poisson_draw(rng, rate) * (od * sat);
}

struct SampleAxis {
    i0: i32,
    i1: i32,
    t: f32,
}

fn sample_axis(o: u32, in_len: u32, out_len: u32) -> SampleAxis {
    var num = i32(2u * o + 1u) * i32(in_len) - i32(out_len);
    let den = 2 * i32(out_len);
    let top = den * i32(in_len - 1u);
    if (num > top) {
        num = top - (num - top);
    }
    if (num < 0) {
        num = -num;
    }
    let base = num / den;
    let t = f32(num - base * den) / f32(den);
    let i0 = base;
    let i1 = min(base + 1, i32(in_len) - 1);
    return SampleAxis(i0, i1, t);
}
