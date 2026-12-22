// `layer2_export.wgsl` — Fused OutputTransform + Layer2 (+ 8x uint16 Local Masks + optional L2_LUT)
// single-pass export shader (`Layer2Export.swift`: `spkLayer2Out`, `spkLayer2Out8`,
// `spkLayer2OutLocal`, `spkLayer2Out8Local`, and `L2_LUT` variants).

struct OutputTransformUniforms {
    m_r0: vec4<f32>,
    m_r1: vec4<f32>,
    m_r2: vec4<f32>,
    m2x_r0: vec4<f32>,
    m2x_r1: vec4<f32>,
    m2x_r2: vec4<f32>,
    m2r_r0: vec4<f32>,
    m2r_r1: vec4<f32>,
    m2r_r2: vec4<f32>,
    k0: vec4<f32>,             // F_L, N_bb, N_cb, n_
    k1: vec4<f32>,             // z, A_w, c_, N_c
    k2: vec4<f32>,             // L_grid0, L_grid1, h_grid0, h_step
    k3: vec4<f32>,             // threshold, limit, power_, lc_threshold
    k4: vec4<f32>,             // lc_limit, lc_power, L_white, D0
    k5: vec4<f32>,             // D1, D2, 0, 0
    modes: vec4<u32>,          // sourceCctfMode, targetCctfMode, cam16Active, cam16Lightness
    grid: vec4<u32>,           // cmaxNL, cmaxNH, width, direct
};

struct Layer2Uniforms {
    wb_exp: vec4<f32>,
    cb_master_con: vec4<f32>,
    cb_shad_bri: vec4<f32>,
    cb_mid_sat: vec4<f32>,
    cb_high_hi: vec4<f32>,
    cb_lum: vec4<f32>,
    tone_pts: vec4<f32>,
    vig_mid_vib: vec4<f32>,
    flags: vec4<u32>,
    dims: vec4<u32>,
    hsl_hue0: vec4<f32>,
    hsl_hue1: vec4<f32>,
    hsl_sat0: vec4<f32>,
    hsl_sat1: vec4<f32>,
    hsl_lum0: vec4<f32>,
    hsl_lum1: vec4<f32>,
    mix_r: vec4<f32>,
    mix_g: vec4<f32>,
    mix_b: vec4<f32>,
};

struct L2LocalLayerGpu {
    d0: vec4<f32>,
    d1: vec4<f32>,
    d2: vec4<f32>,
    info: vec4<u32>,
};

struct Layer2LocalBlock {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    base0: vec4<f32>,
    base1: vec4<f32>,
    base2: vec4<f32>,
    header: vec4<u32>,
    layers: array<L2LocalLayerGpu, 8>,
};

struct Layer2LutUniforms {
    in_r: vec4<f32>,
    in_g: vec4<f32>,
    in_b: vec4<f32>,
    out_r: vec4<f32>,
    out_g: vec4<f32>,
    out_b: vec4<f32>,
    dmin: vec4<f32>,
    dmax: vec4<f32>,
    scale: vec4<f32>,
    info: vec4<u32>,
    intensity_v: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> to_page: OutputTransformUniforms;
@group(0) @binding(2) var<storage, read> cmax_page: array<f32>;
@group(0) @binding(3) var<uniform> to_file: OutputTransformUniforms;
@group(0) @binding(4) var<storage, read> cmax_file: array<f32>;
@group(0) @binding(5) var<uniform> u_global: Layer2Uniforms;
@group(0) @binding(6) var<storage, read> u_curves: array<f32>;
@group(0) @binding(7) var<storage, read_write> dst_words: array<u32>;
@group(0) @binding(8) var<uniform> u_local: Layer2LocalBlock;
@group(0) @binding(9) var<storage, read> l2_mask_planes: array<u32>;

@group(1) @binding(0) var<storage, read> l2_lut_table: array<f32>;
@group(1) @binding(1) var<uniform> l2_lut_u: Layer2LutUniforms;

fn sanitize_f32(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0.0;
    }
    return v;
}

fn sanitize_vec3(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(sanitize_f32(c.x), sanitize_f32(c.y), sanitize_f32(c.z));
}

fn safe_pow(x: f32, p: f32) -> f32 {
    if (x <= 0.0) {
        return 0.0;
    }
    return pow(x, p);
}

fn safe_pow3(c: vec3<f32>, p: f32) -> vec3<f32> {
    return vec3<f32>(safe_pow(c.x, p), safe_pow(c.y, p), safe_pow(c.z, p));
}

fn spow(v: f32, p: f32) -> f32 {
    if (v == 0.0) {
        return 0.0;
    }
    let s = select(1.0, -1.0, v < 0.0);
    return s * pow(abs(v), p);
}

fn cctf_decode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            return select(spow((v + 0.055) / 1.055, 2.4), v / 12.92, 0.040449936 >= v);
        }
        case 1u: {
            return select(safe_pow(v, 1.8), v / 16.0, v < 16.0 * (1.0 / 512.0));
        }
        case 2u: {
            return spow(v, 563.0 / 256.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            let bp = alpha * pow(beta, 0.45) - (alpha - 1.0);
            return select(spow((v + (alpha - 1.0)) / alpha, 1.0 / 0.45), v / 4.5, bp > v);
        }
        default: {
            return v;
        }
    }
}

fn cctf_encode_mode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            return select(1.055 * spow(v, 1.0 / 2.4) - 0.055, 12.92 * v, v <= 0.0031308);
        }
        case 1u: {
            return select(safe_pow(v, 1.0 / 1.8), v * 16.0, v < 1.0 / 512.0);
        }
        case 2u: {
            return spow(v, 256.0 / 563.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            return select(alpha * spow(v, 0.45) - (alpha - 1.0), v * 4.5, beta > v);
        }
        default: {
            return v;
        }
    }
}

fn cam16ucs_into_page(rgb: vec3<f32>, u: OutputTransformUniforms) -> vec3<f32> {
    let n_l = u.grid.x;
    let nh = u.grid.y;
    if (n_l < 2u || nh < 1u) {
        return rgb;
    }
    let lc_active = u.modes.w;
    let f_l = u.k0.x; let n_bb = u.k0.y; let n_cb = u.k0.z; let n_ = u.k0.w;
    let z = u.k1.x; let a_w = u.k1.y; let c_ = u.k1.z; let n_c = u.k1.w;
    let l_grid0 = u.k2.x; let l_grid1 = u.k2.y; let h_grid0 = u.k2.z; let h_step = u.k2.w;
    let threshold = u.k3.x; let limit = u.k3.y; let power_ = u.k3.z; let lc_threshold = u.k3.w;
    let lc_limit = u.k4.x; let lc_power = u.k4.y; let l_white = u.k4.z; let d0 = u.k4.w;
    let d1 = u.k5.x; let d2 = u.k5.y;

    let e_c = pow(1.64 - pow(0.29, n_), 0.73);
    let inv_fl4 = pow(f_l, 0.25);

    let x = dot(u.m2x_r0.xyz, rgb) * 100.0;
    let y = dot(u.m2x_r1.xyz, rgb) * 100.0;
    let zc = dot(u.m2x_r2.xyz, rgb) * 100.0;

    let r = 0.401288 * x + 0.650173 * y - 0.051461 * zc;
    let g = -0.250268 * x + 1.204414 * y + 0.045854 * zc;
    let b = -0.002079 * x + 0.048952 * y + 0.953127 * zc;

    let rc = d0 * r; let gc = d1 * g; let bc = d2 * b;
    let sr = select(-1.0, 1.0, rc >= 0.0);
    let sg = select(-1.0, 1.0, gc >= 0.0);
    let sb = select(-1.0, 1.0, bc >= 0.0);
    let fr = safe_pow(f_l * abs(rc) / 100.0, 0.42);
    let fg = safe_pow(f_l * abs(gc) / 100.0, 0.42);
    let fb = safe_pow(f_l * abs(bc) / 100.0, 0.42);
    let ra = 400.0 * sr * fr / (27.13 + fr) + 0.1;
    let ga = 400.0 * sg * fg / (27.13 + fg) + 0.1;
    let ba = 400.0 * sb * fb / (27.13 + fb) + 0.1;

    let a = ra - 12.0 * ga / 11.0 + ba / 11.0;
    let bb = (ra + ga - 2.0 * ba) / 9.0;
    let hrad = atan2(bb, a);
    let e_t = 0.25 * (cos(hrad + 2.0) + 3.8);

    let big_a = (2.0 * ra + ga + ba / 20.0 - 0.305) * n_bb;
    let a_ratio = big_a / a_w;
    let sj = select(-1.0, 1.0, a_ratio >= 0.0);
    let j = 100.0 * sj * safe_pow(abs(a_ratio), c_ * z);

    let den = ra + ga + 21.0 * ba / 20.0;
    var t = 0.0;
    if (den != 0.0) {
        t = (50000.0 / 13.0 * n_c * n_cb * e_t * sqrt(a * a + bb * bb)) / den;
    }
    let sq = sqrt(abs(j) / 100.0);
    let c_val = select(0.0, safe_pow(t, 0.9) * sq * e_c, t > 0.0);
    let m_val = c_val * inv_fl4;

    let mp = (1.0 / 0.0228) * log(1.0 + 0.0228 * m_val);
    var jp = 1.7 * j / (1.0 + 0.007 * j);

    if (lc_active != 0u) {
        var ln_v = jp / l_white;
        if (ln_v > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln_v - lc_threshold) / lsc;
            let ly = lx / safe_pow(1.0 + safe_pow(lx, lc_power), 1.0 / lc_power);
            ln_v = lc_threshold + lsc * ly;
        }
        jp = ln_v * l_white;
    }

    let lc = clamp(jp, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(n_l - 1u);
    let l0 = clamp(i32(floor(li)), 0, i32(n_l) - 2);
    let lf = li - f32(l0);
    let hi_ = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_);
    let nhi = i32(nh);
    let h0 = ((i32(hfl) % nhi) + nhi) % nhi;
    let h1 = (h0 + 1) % nhi;
    let hf = hi_ - hfl;
    let c00 = cmax_page[u32(l0 * nhi + h0)];
    let c01 = cmax_page[u32(l0 * nhi + h1)];
    let c10 = cmax_page[u32((l0 + 1) * nhi + h0)];
    let c11 = cmax_page[u32((l0 + 1) * nhi + h1)];
    let cmax_v = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe_c = max(cmax_v, 1e-9);

    var d = mp / safe_c;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / safe_pow(1.0 + safe_pow(xk, power_), 1.0 / power_);
        d = threshold + sc * yk;
    }
    let mp_new = d * safe_c;
    let m_new = (exp(mp_new * 0.0228) - 1.0) / 0.0228;
    let j_new = jp / (1.7 - 0.007 * jp);
    let c_new = m_new / inv_fl4;

    let sj2 = select(-1.0, 1.0, j_new >= 0.0);
    let a2_big = a_w * sj2 * safe_pow(abs(j_new) / 100.0, 1.0 / (c_ * z));
    let sq2 = sqrt(abs(j_new) / 100.0);
    let t2 = select(0.0, safe_pow(c_new / (sq2 * e_c), 1.0 / 0.9), sq2 > 0.0 && c_new > 0.0);
    let ca = cos(hrad);
    let sa = sin(hrad);
    let p2 = a2_big / n_bb + 0.305;
    let p3 = 21.0 / 20.0;
    var a2 = 0.0;
    var b2 = 0.0;
    if (t2 != 0.0) {
        let p1 = ((50000.0 / 13.0) * n_c * n_cb * e_t) / t2;
        if (abs(sa) >= abs(ca)) {
            let p4 = p1 / sa;
            b2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p4 + (2.0 + p3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
            a2 = b2 * (ca / sa);
        } else {
            let p5 = p1 / ca;
            a2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p5 + (2.0 + p3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * (sa / ca));
            b2 = a2 * (sa / ca);
        }
    }
    let ra2 = (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0;
    let ga2 = (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0;
    let ba2 = (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0;

    let vm_r = ra2 - 0.1; let sv_r = select(-1.0, 1.0, vm_r >= 0.0);
    let br = select(0.0, (27.13 * abs(vm_r)) / (400.0 - abs(vm_r)), abs(vm_r) < 400.0);
    let rf = (100.0 / f_l) * sv_r * safe_pow(br, 1.0 / 0.42) / d0;

    let vm_g = ga2 - 0.1; let sv_g = select(-1.0, 1.0, vm_g >= 0.0);
    let bg = select(0.0, (27.13 * abs(vm_g)) / (400.0 - abs(vm_g)), abs(vm_g) < 400.0);
    let gf = (100.0 / f_l) * sv_g * safe_pow(bg, 1.0 / 0.42) / d1;

    let vm_b = ba2 - 0.1; let sv_b = select(-1.0, 1.0, vm_b >= 0.0);
    let bb_v = select(0.0, (27.13 * abs(vm_b)) / (400.0 - abs(vm_b)), abs(vm_b) < 400.0);
    let bf = (100.0 / f_l) * sv_b * safe_pow(bb_v, 1.0 / 0.42) / d2;

    let xn = (1.86206786 * rf - 1.01125463 * gf + 0.14918677 * bf) / 100.0;
    let yn = (0.38752654 * rf + 0.62144744 * gf - 0.00897398 * bf) / 100.0;
    let zn = (-0.01584150 * rf - 0.03412294 * gf + 1.04996444 * bf) / 100.0;
    let xyz_n = vec3<f32>(xn, yn, zn);

    return vec3<f32>(dot(u.m2r_r0.xyz, xyz_n), dot(u.m2r_r1.xyz, xyz_n), dot(u.m2r_r2.xyz, xyz_n));
}

fn cam16ucs_into_file(rgb: vec3<f32>, u: OutputTransformUniforms) -> vec3<f32> {
    let n_l = u.grid.x;
    let nh = u.grid.y;
    if (n_l < 2u || nh < 1u) {
        return rgb;
    }
    let lc_active = u.modes.w;
    let f_l = u.k0.x; let n_bb = u.k0.y; let n_cb = u.k0.z; let n_ = u.k0.w;
    let z = u.k1.x; let a_w = u.k1.y; let c_ = u.k1.z; let n_c = u.k1.w;
    let l_grid0 = u.k2.x; let l_grid1 = u.k2.y; let h_grid0 = u.k2.z; let h_step = u.k2.w;
    let threshold = u.k3.x; let limit = u.k3.y; let power_ = u.k3.z; let lc_threshold = u.k3.w;
    let lc_limit = u.k4.x; let lc_power = u.k4.y; let l_white = u.k4.z; let d0 = u.k4.w;
    let d1 = u.k5.x; let d2 = u.k5.y;

    let e_c = pow(1.64 - pow(0.29, n_), 0.73);
    let inv_fl4 = pow(f_l, 0.25);

    let x = dot(u.m2x_r0.xyz, rgb) * 100.0;
    let y = dot(u.m2x_r1.xyz, rgb) * 100.0;
    let zc = dot(u.m2x_r2.xyz, rgb) * 100.0;

    let r = 0.401288 * x + 0.650173 * y - 0.051461 * zc;
    let g = -0.250268 * x + 1.204414 * y + 0.045854 * zc;
    let b = -0.002079 * x + 0.048952 * y + 0.953127 * zc;

    let rc = d0 * r; let gc = d1 * g; let bc = d2 * b;
    let sr = select(-1.0, 1.0, rc >= 0.0);
    let sg = select(-1.0, 1.0, gc >= 0.0);
    let sb = select(-1.0, 1.0, bc >= 0.0);
    let fr = safe_pow(f_l * abs(rc) / 100.0, 0.42);
    let fg = safe_pow(f_l * abs(gc) / 100.0, 0.42);
    let fb = safe_pow(f_l * abs(bc) / 100.0, 0.42);
    let ra = 400.0 * sr * fr / (27.13 + fr) + 0.1;
    let ga = 400.0 * sg * fg / (27.13 + fg) + 0.1;
    let ba = 400.0 * sb * fb / (27.13 + fb) + 0.1;

    let a = ra - 12.0 * ga / 11.0 + ba / 11.0;
    let bb = (ra + ga - 2.0 * ba) / 9.0;
    let hrad = atan2(bb, a);
    let e_t = 0.25 * (cos(hrad + 2.0) + 3.8);

    let big_a = (2.0 * ra + ga + ba / 20.0 - 0.305) * n_bb;
    let a_ratio = big_a / a_w;
    let sj = select(-1.0, 1.0, a_ratio >= 0.0);
    let j = 100.0 * sj * safe_pow(abs(a_ratio), c_ * z);

    let den = ra + ga + 21.0 * ba / 20.0;
    var t = 0.0;
    if (den != 0.0) {
        t = (50000.0 / 13.0 * n_c * n_cb * e_t * sqrt(a * a + bb * bb)) / den;
    }
    let sq = sqrt(abs(j) / 100.0);
    let c_val = select(0.0, safe_pow(t, 0.9) * sq * e_c, t > 0.0);
    let m_val = c_val * inv_fl4;

    let mp = (1.0 / 0.0228) * log(1.0 + 0.0228 * m_val);
    var jp = 1.7 * j / (1.0 + 0.007 * j);

    if (lc_active != 0u) {
        var ln_v = jp / l_white;
        if (ln_v > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln_v - lc_threshold) / lsc;
            let ly = lx / safe_pow(1.0 + safe_pow(lx, lc_power), 1.0 / lc_power);
            ln_v = lc_threshold + lsc * ly;
        }
        jp = ln_v * l_white;
    }

    let lc = clamp(jp, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(n_l - 1u);
    let l0 = clamp(i32(floor(li)), 0, i32(n_l) - 2);
    let lf = li - f32(l0);
    let hi_ = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_);
    let nhi = i32(nh);
    let h0 = ((i32(hfl) % nhi) + nhi) % nhi;
    let h1 = (h0 + 1) % nhi;
    let hf = hi_ - hfl;
    let c00 = cmax_file[u32(l0 * nhi + h0)];
    let c01 = cmax_file[u32(l0 * nhi + h1)];
    let c10 = cmax_file[u32((l0 + 1) * nhi + h0)];
    let c11 = cmax_file[u32((l0 + 1) * nhi + h1)];
    let cmax_v = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe_c = max(cmax_v, 1e-9);

    var d = mp / safe_c;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / safe_pow(1.0 + safe_pow(xk, power_), 1.0 / power_);
        d = threshold + sc * yk;
    }
    let mp_new = d * safe_c;
    let m_new = (exp(mp_new * 0.0228) - 1.0) / 0.0228;
    let j_new = jp / (1.7 - 0.007 * jp);
    let c_new = m_new / inv_fl4;

    let sj2 = select(-1.0, 1.0, j_new >= 0.0);
    let a2_big = a_w * sj2 * safe_pow(abs(j_new) / 100.0, 1.0 / (c_ * z));
    let sq2 = sqrt(abs(j_new) / 100.0);
    let t2 = select(0.0, safe_pow(c_new / (sq2 * e_c), 1.0 / 0.9), sq2 > 0.0 && c_new > 0.0);
    let ca = cos(hrad);
    let sa = sin(hrad);
    let p2 = a2_big / n_bb + 0.305;
    let p3 = 21.0 / 20.0;
    var a2 = 0.0;
    var b2 = 0.0;
    if (t2 != 0.0) {
        let p1 = ((50000.0 / 13.0) * n_c * n_cb * e_t) / t2;
        if (abs(sa) >= abs(ca)) {
            let p4 = p1 / sa;
            b2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p4 + (2.0 + p3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
            a2 = b2 * (ca / sa);
        } else {
            let p5 = p1 / ca;
            a2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p5 + (2.0 + p3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * (sa / ca));
            b2 = a2 * (sa / ca);
        }
    }
    let ra2 = (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0;
    let ga2 = (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0;
    let ba2 = (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0;

    let vm_r = ra2 - 0.1; let sv_r = select(-1.0, 1.0, vm_r >= 0.0);
    let br = select(0.0, (27.13 * abs(vm_r)) / (400.0 - abs(vm_r)), abs(vm_r) < 400.0);
    let rf = (100.0 / f_l) * sv_r * safe_pow(br, 1.0 / 0.42) / d0;

    let vm_g = ga2 - 0.1; let sv_g = select(-1.0, 1.0, vm_g >= 0.0);
    let bg = select(0.0, (27.13 * abs(vm_g)) / (400.0 - abs(vm_g)), abs(vm_g) < 400.0);
    let gf = (100.0 / f_l) * sv_g * safe_pow(bg, 1.0 / 0.42) / d1;

    let vm_b = ba2 - 0.1; let sv_b = select(-1.0, 1.0, vm_b >= 0.0);
    let bb_v = select(0.0, (27.13 * abs(vm_b)) / (400.0 - abs(vm_b)), abs(vm_b) < 400.0);
    let bf = (100.0 / f_l) * sv_b * safe_pow(bb_v, 1.0 / 0.42) / d2;

    let xn = (1.86206786 * rf - 1.01125463 * gf + 0.14918677 * bf) / 100.0;
    let yn = (0.38752654 * rf + 0.62144744 * gf - 0.00897398 * bf) / 100.0;
    let zn = (-0.01584150 * rf - 0.03412294 * gf + 1.04996444 * bf) / 100.0;
    let xyz_n = vec3<f32>(xn, yn, zn);

    return vec3<f32>(dot(u.m2r_r0.xyz, xyz_n), dot(u.m2r_r1.xyz, xyz_n), dot(u.m2r_r2.xyz, xyz_n));
}

fn spk_transformed_page(c: vec3<f32>) -> vec3<f32> {
    let v = vec3<f32>(
        cctf_decode_mode(c.r, to_page.modes.x),
        cctf_decode_mode(c.g, to_page.modes.x),
        cctf_decode_mode(c.b, to_page.modes.x)
    );
    var lin = vec3<f32>(dot(to_page.m_r0.xyz, v), dot(to_page.m_r1.xyz, v), dot(to_page.m_r2.xyz, v));
    if (to_page.modes.z != 0u) {
        lin = cam16ucs_into_page(lin, to_page);
    }
    return vec3<f32>(
        cctf_encode_mode(lin.x, to_page.modes.y),
        cctf_encode_mode(lin.y, to_page.modes.y),
        cctf_encode_mode(lin.z, to_page.modes.y)
    );
}

fn spk_transformed_file(c: vec3<f32>) -> vec3<f32> {
    let v = vec3<f32>(
        cctf_decode_mode(c.r, to_file.modes.x),
        cctf_decode_mode(c.g, to_file.modes.x),
        cctf_decode_mode(c.b, to_file.modes.x)
    );
    var lin = vec3<f32>(dot(to_file.m_r0.xyz, v), dot(to_file.m_r1.xyz, v), dot(to_file.m_r2.xyz, v));
    if (to_file.modes.z != 0u) {
        lin = cam16ucs_into_file(lin, to_file);
    }
    return vec3<f32>(
        cctf_encode_mode(lin.x, to_file.modes.y),
        cctf_encode_mode(lin.y, to_file.modes.y),
        cctf_encode_mode(lin.z, to_file.modes.y)
    );
}

fn l2_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn l2_tone_position(l: f32, mid_grey: f32) -> f32 {
    var m = clamp(mid_grey, 0.0, 1.0);
    if (m <= 0.0 || m >= 1.0) {
        m = 0.5;
    }
    if (l <= m) {
        return 0.5 * l / m;
    } else {
        return 0.5 + 0.5 * (l - m) / (1.0 - m);
    }
}

fn l2_chroma(d: vec3<f32>) -> vec2<f32> {
    return vec2<f32>(d.r - 0.5 * (d.g + d.b), 0.8660254 * (d.g - d.b));
}

fn l2_from_chroma(p: vec2<f32>) -> vec3<f32> {
    let q = p.y / 0.8660254;
    let s = -2.0 * 0.2126 * p.x - (0.7152 - 0.0722) * q;
    return vec3<f32>(p.x + 0.5 * s, 0.5 * (s + q), 0.5 * (s - q));
}

fn l2_vibrance(c: vec3<f32>, v: f32) -> vec3<f32> {
    let mx = max(max(c.r, c.g), c.b);
    let mn = min(min(c.r, c.g), c.b);
    let sat = select(0.0, clamp((mx - mn) / mx, 0.0, 1.0), mx > 1e-4);
    let l = l2_luma(c);
    return vec3<f32>(l) + (c - vec3<f32>(l)) * max(1.0 + v * (1.0 - sat), 0.0);
}

fn l2_hsl(c_in: vec3<f32>, u: Layer2Uniforms) -> vec3<f32> {
    let l = l2_luma(c_in);
    let d = c_in - vec3<f32>(l);
    let p = l2_chroma(d);
    let chroma = length(p);
    if (chroma < 1e-6) {
        return c_in;
    }
    var h = atan2(p.y, p.x) * 57.29577951;
    if (h < 0.0) {
        h += 360.0;
    }
    let centres = array<f32, 9>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 270.0, 300.0, 360.0);
    let hue = array<f32, 8>(
        u.hsl_hue0.x, u.hsl_hue0.y, u.hsl_hue0.z, u.hsl_hue0.w,
        u.hsl_hue1.x, u.hsl_hue1.y, u.hsl_hue1.z, u.hsl_hue1.w
    );
    let sat = array<f32, 8>(
        u.hsl_sat0.x, u.hsl_sat0.y, u.hsl_sat0.z, u.hsl_sat0.w,
        u.hsl_sat1.x, u.hsl_sat1.y, u.hsl_sat1.z, u.hsl_sat1.w
    );
    let lum = array<f32, 8>(
        u.hsl_lum0.x, u.hsl_lum0.y, u.hsl_lum0.z, u.hsl_lum0.w,
        u.hsl_lum1.x, u.hsl_lum1.y, u.hsl_lum1.z, u.hsl_lum1.w
    );
    var i: u32 = 0u;
    loop {
        if (i >= 7u || h < centres[i + 1u]) {
            break;
        }
        i += 1u;
    }
    let j = (i + 1u) % 8u;
    var t = clamp((h - centres[i]) / (centres[i + 1u] - centres[i]), 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    let turn = mix(hue[i], hue[j], t);
    let scale = max(1.0 + mix(sat[i], sat[j], t), 0.0);
    let lift = mix(lum[i], lum[j], t);
    let cs = cos(turn);
    let sn = sin(turn);
    let q = vec2<f32>(p.x * cs - p.y * sn, p.x * sn + p.y * cs) * scale;
    let c = vec3<f32>(l) + l2_from_chroma(q);
    return c * (1.0 + 0.5 * lift * smoothstep(0.0, 0.2, chroma));
}

fn l2_tone(c_in: vec3<f32>, u: Layer2Uniforms) -> vec3<f32> {
    var c = c_in;
    let mid_grey = u.vig_mid_vib.y;
    c *= u.wb_exp.xyz;
    let exp_gain = u.wb_exp.w;
    if (exp_gain != 1.0) {
        c = safe_pow3(max(c, vec3<f32>(0.0)), 2.2) * exp_gain;
        c = safe_pow3(c, 1.0 / 2.2);
    }
    let contrast = u.cb_master_con.w;
    if (contrast != 0.0) {
        let k = 1.0 + contrast * 1.2;
        c = (c - vec3<f32>(mid_grey)) * k + vec3<f32>(mid_grey);
    }
    let brightness = u.cb_shad_bri.w;
    if (brightness != 0.0) {
        c = safe_pow3(max(c, vec3<f32>(0.0)), 1.0 / (1.0 + brightness * 0.8));
    }
    var l = l2_tone_position(l2_luma(c), mid_grey);
    let shadows = u.tone_pts.x;
    if (shadows != 0.0) {
        let w0 = 1.0 - l;
        let w = w0 * w0;
        c += shadows * 0.25 * w * (vec3<f32>(1.0) - c);
    }
    let highlights = u.cb_high_hi.w;
    if (highlights != 0.0) {
        let w = l * l;
        let hi_span = select(c, vec3<f32>(1.0) - c, highlights > 0.0);
        c += highlights * 0.25 * w * hi_span;
    }
    let black_point = u.tone_pts.y;
    let white_point = u.tone_pts.z;
    c = (c - vec3<f32>(black_point)) / max(1.0 - black_point - white_point, 0.05);
    l = l2_luma(c);
    let saturation = u.cb_mid_sat.w;
    if (saturation != 1.0) {
        c = vec3<f32>(l) + (c - vec3<f32>(l)) * saturation;
    }
    var moved = false;
    let vibrance = u.vig_mid_vib.z;
    if (vibrance != 0.0) { c = l2_vibrance(c, vibrance); moved = true; }
    if (u.flags.z != 0u) { c = l2_hsl(c, u); moved = true; }
    if (u.flags.w != 0u) {
        c = vec3<f32>(dot(u.mix_r.xyz, c), dot(u.mix_g.xyz, c), dot(u.mix_b.xyz, c));
        moved = true;
    }
    if (moved) { l = l2_luma(c); }
    let cb_master = u.cb_master_con.xyz;
    let cb_shadows = u.cb_shad_bri.xyz;
    let cb_midtones = u.cb_mid_sat.xyz;
    let cb_highlights = u.cb_high_hi.xyz;
    if (any(cb_master != vec3<f32>(0.0))
        || any(cb_shadows != vec3<f32>(0.0))
        || any(cb_midtones != vec3<f32>(0.0))
        || any(cb_highlights != vec3<f32>(0.0))
        || any(u.cb_lum != vec4<f32>(0.0))) {
        let ls = clamp(l2_tone_position(l, mid_grey), 0.0, 1.0);
        let w_s = (1.0 - ls) * (1.0 - ls);
        let w_h = ls * ls;
        let w_m = max(1.0 - w_s - w_h, 0.0);
        c += cb_master + cb_shadows * w_s + cb_midtones * w_m + cb_highlights * w_h;
        c *= 1.0 + u.cb_lum.x + u.cb_lum.y * w_s + u.cb_lum.z * w_m + u.cb_lum.w * w_h;
    }
    return c;
}

fn l2_curve(x: f32, row: u32) -> f32 {
    let v = clamp(x, 0.0, 1.0) * 255.0;
    let i = min(u32(v), 254u);
    let f = v - f32(i);
    let base = row * 256u;
    return mix(u_curves[base + i], u_curves[base + i + 1u], f);
}

fn l2_apply_with_block(c_in: vec3<f32>, uv: vec2<f32>, global_u: Layer2Uniforms, pixel_u: Layer2Uniforms) -> vec3<f32> {
    if (global_u.flags.y == 0u) {
        return c_in;
    }
    var c = l2_tone(c_in, pixel_u);
    if (global_u.flags.x != 0u) {
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        let ly = l2_luma(c);
        let ly2 = l2_curve(ly, 1u);
        c *= select(1.0, ly2 / ly, ly > 1e-4);
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        c = vec3<f32>(l2_curve(c.r, 0u), l2_curve(c.g, 0u), l2_curve(c.b, 0u));
        c = vec3<f32>(l2_curve(c.r, 2u), l2_curve(c.g, 3u), l2_curve(c.b, 4u));
    }
    let vig_amount = global_u.tone_pts.w;
    if (vig_amount != 0.0) {
        let p = uv - vec2<f32>(0.5);
        let d = length(p * 2.0);
        let e0 = clamp(global_u.vig_mid_vib.x, 0.0, 1.0) * 1.2;
        let fall = smoothstep(e0, 1.5, d);
        c *= 1.0 + vig_amount * fall * 0.9;
    }
    return c;
}

fn read_mask_u16(u16_idx: u32) -> f32 {
    let word = l2_mask_planes[u16_idx >> 1u];
    let shift = (u16_idx & 1u) * 16u;
    return f32((word >> shift) & 0xFFFFu);
}

fn l2_mask_sample(base_u16: u32, pw: f32, ph: f32, s: f32, t: f32) -> f32 {
    if (!(s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)) {
        return 0.0;
    }
    let w = u32(pw);
    let h = u32(ph);
    if (w == 0u || h == 0u) {
        return 0.0;
    }
    let x = clamp(s * pw - 0.5, 0.0, pw - 1.0);
    let y = clamp(t * ph - 0.5, 0.0, ph - 1.0);
    let x0f = floor(x);
    let y0f = floor(y);
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = u32(x0f);
    let y0 = u32(y0f);
    let x1 = min(x0 + 1u, w - 1u);
    let y1 = min(y0 + 1u, h - 1u);
    let a = read_mask_u16(base_u16 + y0 * w + x0);
    let b = read_mask_u16(base_u16 + y0 * w + x1);
    let c = read_mask_u16(base_u16 + y1 * w + x0);
    let d = read_mask_u16(base_u16 + y1 * w + x1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return (top + (bot - top) * ty) * (1.0 / 65535.0);
}

fn l2_local_block(u: Layer2Uniforms, f: vec2<f32>) -> Layer2Uniforms {
    var v = u;
    var s = u_local.m0.x * f.x + u_local.m0.y * f.y + u_local.m0.z;
    var t = u_local.m1.x * f.x + u_local.m1.y * f.y + u_local.m1.z;
    let w = u_local.m2.x * f.x + u_local.m2.y * f.y + u_local.m2.z;
    if (w != 1.0 && abs(w) > 1e-12) {
        s /= w;
        t /= w;
    }
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec3<f32>(0.0);
    let count = min(u_local.header.x, 8u);
    for (var l = 0u; l < count; l += 1u) {
        let layer = u_local.layers[l];
        if (layer.info.w == 0u) { continue; }
        let k = layer.d2.w * l2_mask_sample(layer.info.z, f32(layer.info.x), f32(layer.info.y), s, t);
        if (k == 0.0) { continue; }
        acc0 += k * layer.d0;
        acc1 += k * layer.d1;
        acc2 += k * layer.d2.xyz;
    }
    if (acc0.x != 0.0) { v.wb_exp.w = exp2(u_local.base0.x + acc0.x); }
    if (acc0.y != 0.0) { v.cb_master_con.w = (u_local.base0.y + acc0.y) / 100.0; }
    if (acc0.z != 0.0) { v.cb_shad_bri.w = (u_local.base0.z + acc0.z) / 100.0; }
    if (acc0.w != 0.0) { v.cb_high_hi.w = (u_local.base0.w + acc0.w) / 100.0; }
    if (acc1.x != 0.0) { v.tone_pts.x = (u_local.base1.x + acc1.x) / 100.0; }
    if (acc1.y != 0.0) { v.tone_pts.y = (u_local.base1.y + acc1.y) / 100.0; }
    if (acc1.z != 0.0) { v.tone_pts.z = (u_local.base1.z + acc1.z) / 100.0; }
    if (acc1.w != 0.0) { v.cb_mid_sat.w = 1.0 + (u_local.base1.w + acc1.w) / 100.0; }
    if (acc2.x != 0.0) { v.vig_mid_vib.z = (u_local.base2.x + acc2.x) / 100.0; }
    if (acc2.y != 0.0 || acc2.z != 0.0) {
        let tt = (u_local.base2.y + acc2.y) / 100.0;
        let g = (u_local.base2.z + acc2.z) / 100.0;
        v.wb_exp = vec4<f32>(1.0 + 0.18 * tt, 1.0 - 0.12 * g, 1.0 - 0.18 * tt, v.wb_exp.w);
    }
    return v;
}

fn l2_lut_decode(v: f32, curve: u32) -> f32 {
    let a = abs(v);
    let s = select(1.0, -1.0, v < 0.0);
    var l: f32;
    if (curve == 1u) { l = safe_pow(a, 2.4); }
    else if (a <= 0.04045) { l = a / 12.92; }
    else { l = safe_pow((a + 0.055) / 1.055, 2.4); }
    return s * l;
}

fn l2_lut_encode(l: f32, curve: u32) -> f32 {
    let a = abs(l);
    let s = select(1.0, -1.0, l < 0.0);
    var v: f32;
    if (curve == 1u) { v = safe_pow(a, 1.0 / 2.4); }
    else if (a <= 0.0031308) { v = a * 12.92; }
    else { v = 1.055 * safe_pow(a, 1.0 / 2.4) - 0.055; }
    return s * v;
}

fn l2_lut_decode3(v: vec3<f32>, curve: u32) -> vec3<f32> {
    return vec3<f32>(l2_lut_decode(v.r, curve), l2_lut_decode(v.g, curve), l2_lut_decode(v.b, curve));
}

fn l2_lut_encode3(v: vec3<f32>, curve: u32) -> vec3<f32> {
    return vec3<f32>(l2_lut_encode(v.r, curve), l2_lut_encode(v.g, curve), l2_lut_encode(v.b, curve));
}

fn l2_lut_at(n: u32, r: u32, g: u32, b: u32) -> vec3<f32> {
    let i = 3u * (r + n * (g + n * b));
    return vec3<f32>(l2_lut_table[i], l2_lut_table[i + 1u], l2_lut_table[i + 2u]);
}

fn l2_lut_lookup(n: u32, p: vec3<f32>) -> vec3<f32> {
    let top = f32(n - 1u);
    let i0 = vec3<u32>(min(floor(p), vec3<f32>(max(top - 1.0, 0.0))));
    let f = p - vec3<f32>(i0);
    let i1 = min(i0 + vec3<u32>(1u), vec3<u32>(n - 1u));
    let x00 = mix(l2_lut_at(n, i0.x, i0.y, i0.z), l2_lut_at(n, i1.x, i0.y, i0.z), f.x);
    let x10 = mix(l2_lut_at(n, i0.x, i1.y, i0.z), l2_lut_at(n, i1.x, i1.y, i0.z), f.x);
    let x01 = mix(l2_lut_at(n, i0.x, i0.y, i1.z), l2_lut_at(n, i1.x, i0.y, i1.z), f.x);
    let x11 = mix(l2_lut_at(n, i0.x, i1.y, i1.z), l2_lut_at(n, i1.x, i1.y, i1.z), f.x);
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

fn l2_lut_apply(c_raw: vec3<f32>) -> vec3<f32> {
    let c = sanitize_vec3(c_raw);
    var e = c;
    let convert = l2_lut_u.info.y;
    let curve = l2_lut_u.info.z;
    let n = l2_lut_u.info.x;
    if (convert != 0u) {
        let lin = l2_lut_decode3(c, 0u);
        let t = vec3<f32>(dot(l2_lut_u.in_r.xyz, lin), dot(l2_lut_u.in_g.xyz, lin), dot(l2_lut_u.in_b.xyz, lin));
        e = l2_lut_encode3(t, curve);
    }
    let k = clamp(e, l2_lut_u.dmin.xyz, l2_lut_u.dmax.xyz);
    let p = clamp((k - l2_lut_u.dmin.xyz) * l2_lut_u.scale.xyz, vec3<f32>(0.0), vec3<f32>(f32(n - 1u)));
    var o = l2_lut_lookup(n, p) + (e - k);
    if (convert != 0u) {
        let lin = l2_lut_decode3(o, curve);
        let t = vec3<f32>(dot(l2_lut_u.out_r.xyz, lin), dot(l2_lut_u.out_g.xyz, lin), dot(l2_lut_u.out_b.xyz, lin));
        o = l2_lut_encode3(t, 0u);
    }
    let intensity = l2_lut_u.intensity_v.x;
    return select(mix(c, o, intensity), o, intensity >= 1.0);
}

fn to_u16(v: f32) -> u32 {
    let s = sanitize_f32(v);
    return u32(clamp(s, 0.0, 1.0) * 65535.0 + 0.5);
}

fn to_u8(v: f32) -> u32 {
    let s = sanitize_f32(v);
    return u32(clamp(s, 0.0, 1.0) * 255.0 + 0.5);
}

fn write_rgba16(pixel_idx: u32, e: vec3<f32>) {
    let r = to_u16(e.x);
    let g = to_u16(e.y);
    let b = to_u16(e.z);
    let o = pixel_idx * 2u;
    dst_words[o] = r | (g << 16u);
    dst_words[o + 1u] = b | (65535u << 16u);
}

fn write_rgba8(pixel_idx: u32, e: vec3<f32>) {
    let r = to_u8(e.x);
    let g = to_u8(e.y);
    let b = to_u8(e.z);
    dst_words[pixel_idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
}

fn eval_export_global_nolut(gid: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let working = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    var p = sanitize_vec3(spk_transformed_page(working));
    p = floor(clamp(p, vec3<f32>(0.0), vec3<f32>(1.0)) * 65535.0 + vec3<f32>(0.5)) / 65535.0;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(size.x), f32(size.y));
    p = l2_apply_with_block(p, uv, u_global, u_global);
    if (to_page.grid.w == 0u) {
        p = spk_transformed_file(p);
    }
    return p;
}

fn eval_export_global_lut(gid: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let working = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    var p = sanitize_vec3(spk_transformed_page(working));
    p = floor(clamp(p, vec3<f32>(0.0), vec3<f32>(1.0)) * 65535.0 + vec3<f32>(0.5)) / 65535.0;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(size.x), f32(size.y));
    p = l2_apply_with_block(p, uv, u_global, u_global);
    if (u_global.flags.y != 0u) {
        p = l2_lut_apply(p);
    }
    if (to_page.grid.w == 0u) {
        p = spk_transformed_file(p);
    }
    return p;
}

fn eval_export_local_nolut(gid: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let working = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    var p = sanitize_vec3(spk_transformed_page(working));
    p = floor(clamp(p, vec3<f32>(0.0), vec3<f32>(1.0)) * 65535.0 + vec3<f32>(0.5)) / 65535.0;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(size.x), f32(size.y));
    let v = l2_local_block(u_global, uv);
    p = l2_apply_with_block(p, uv, u_global, v);
    if (to_page.grid.w == 0u) {
        p = spk_transformed_file(p);
    }
    return p;
}

fn eval_export_local_lut(gid: vec2<u32>, size: vec2<u32>) -> vec3<f32> {
    let working = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;
    var p = sanitize_vec3(spk_transformed_page(working));
    p = floor(clamp(p, vec3<f32>(0.0), vec3<f32>(1.0)) * 65535.0 + vec3<f32>(0.5)) / 65535.0;
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(size.x), f32(size.y));
    let v = l2_local_block(u_global, uv);
    p = l2_apply_with_block(p, uv, u_global, v);
    if (u_global.flags.y != 0u) {
        p = l2_lut_apply(p);
    }
    if (to_page.grid.w == 0u) {
        p = spk_transformed_file(p);
    }
    return p;
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2Out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_global_nolut(gid.xy, size);
    write_rgba16(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2Out8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_global_nolut(gid.xy, size);
    write_rgba8(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2OutLocal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_local_nolut(gid.xy, size);
    write_rgba16(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2Out8Local(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_local_nolut(gid.xy, size);
    write_rgba8(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2OutLut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_global_lut(gid.xy, size);
    write_rgba16(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2Out8Lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_global_lut(gid.xy, size);
    write_rgba8(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2OutLocalLut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_local_lut(gid.xy, size);
    write_rgba16(gid.y * to_page.grid.z + gid.x, e);
}

@compute @workgroup_size(16, 16, 1)
fn spkLayer2Out8LocalLut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = textureDimensions(src_tex);
    if (gid.x >= to_page.grid.z || gid.x >= size.x || gid.y >= size.y) { return; }
    let e = eval_export_local_lut(gid.xy, size);
    write_rgba8(gid.y * to_page.grid.z + gid.x, e);
}
