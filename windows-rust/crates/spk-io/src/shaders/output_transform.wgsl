// Exact WGSL port of `OutputTransform.swift` (`spk_output_transform_tex`, `spk_output_transform_f16`, `spk_output_transform_u8`).
// Preserves every reference breakpoint, sign-preserving `spow` J, 460/1403 CAM16 inverse normalization,
// and Python-style hue modulo wrap.

struct OutputTransformUniforms {
    matrix: array<f32, 9>,      // source linear RGB -> target linear RGB, row-major
    cam16_m2x: array<f32, 9>,   // target RGB -> XYZ with adaptation, row-major
    cam16_m2r: array<f32, 9>,   // target XYZ -> RGB with adaptation, row-major
    cam16_k: array<f32, 22>,    // 22 CAM16-UCS scalars
    source_cctf_mode: u32,
    target_cctf_mode: u32,
    cam16_active: u32,
    cam16_lightness: u32,
    cmax_nl: u32,
    cmax_nh: u32,
    width: u32,
    height: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> u: OutputTransformUniforms;
@group(0) @binding(2) var<storage, read> cmax: array<f32>;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read_write> dst_packed: array<u32>;

fn spow(v: f32, p: f32) -> f32 {
    var s = 0.0;
    if (v < 0.0) {
        s = -1.0;
    } else if (v > 0.0) {
        s = 1.0;
    }
    return s * pow(abs(v), p);
}

// 0 sRGB / Display P3, 1 ProPhoto RGB, 2 Adobe RGB (1998), 3 BT.709/BT.2020, 4 identity.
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
            let bp = alpha * pow(beta, 0.45) - (alpha - 1.0);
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

fn cam16ucs_into(rgb: vec3<f32>) -> vec3<f32> {
    let nl = u.cmax_nl;
    let nh = u.cmax_nh;
    let lc_active = u.cam16_lightness;

    let f_l = u.cam16_k[0];
    let n_bb = u.cam16_k[1];
    let n_cb = u.cam16_k[2];
    let n_ = u.cam16_k[3];
    let z = u.cam16_k[4];
    let a_w = u.cam16_k[5];
    let c_ = u.cam16_k[6];
    let n_c = u.cam16_k[7];

    let l_grid0 = u.cam16_k[8];
    let l_grid1 = u.cam16_k[9];
    let h_grid0 = u.cam16_k[10];
    let h_step = u.cam16_k[11];

    let threshold = u.cam16_k[12];
    let limit = u.cam16_k[13];
    let power_ = u.cam16_k[14];

    let lc_threshold = u.cam16_k[15];
    let lc_limit = u.cam16_k[16];
    let lc_power = u.cam16_k[17];
    let l_white = u.cam16_k[18];

    let d0 = u.cam16_k[19];
    let d1 = u.cam16_k[20];
    let d2 = u.cam16_k[21];

    let e_c = pow(1.64 - pow(0.29, n_), 0.73);
    let inv_fl4 = pow(f_l, 0.25);

    let r = rgb.x;
    let g = rgb.y;
    let b_ = rgb.z;

    let x_ = (u.cam16_m2x[0] * r + u.cam16_m2x[1] * g + u.cam16_m2x[2] * b_) * 100.0;
    let y_ = (u.cam16_m2x[3] * r + u.cam16_m2x[4] * g + u.cam16_m2x[5] * b_) * 100.0;
    let z_ = (u.cam16_m2x[6] * r + u.cam16_m2x[7] * g + u.cam16_m2x[8] * b_) * 100.0;

    let cap_r = 0.401288 * x_ + 0.650173 * y_ - 0.051461 * z_;
    let cap_g = -0.250268 * x_ + 1.204414 * y_ + 0.045854 * z_;
    let cap_b = -0.002079 * x_ + 0.048952 * y_ + 0.953127 * z_;

    let rc = d0 * cap_r;
    let gc = d1 * cap_g;
    let bc = d2 * cap_b;

    let sr = select(-1.0, 1.0, rc >= 0.0);
    let sg = select(-1.0, 1.0, gc >= 0.0);
    let sb = select(-1.0, 1.0, bc >= 0.0);

    let fr = pow(f_l * abs(rc) / 100.0, 0.42);
    let fg = pow(f_l * abs(gc) / 100.0, 0.42);
    let fb = pow(f_l * abs(bc) / 100.0, 0.42);

    let ra = 400.0 * sr * fr / (27.13 + fr) + 0.1;
    let ga = 400.0 * sg * fg / (27.13 + fg) + 0.1;
    let ba = 400.0 * sb * fb / (27.13 + fb) + 0.1;

    let a = ra - 12.0 * ga / 11.0 + ba / 11.0;
    let bb = (ra + ga - 2.0 * ba) / 9.0;
    let hrad = atan2(bb, a);
    let e_t = 0.25 * (cos(hrad + 2.0) + 3.8);

    let cap_a = (2.0 * ra + ga + ba / 20.0 - 0.305) * n_bb;
    let a_ratio = cap_a / a_w;
    let sj = select(-1.0, 1.0, a_ratio >= 0.0);
    let cap_j = 100.0 * sj * pow(abs(a_ratio), c_ * z);

    let den = ra + ga + 21.0 * ba / 20.0;
    var t = 0.0;
    if (den != 0.0) {
        t = (50000.0 / 13.0 * n_c * n_cb * e_t * sqrt(a * a + bb * bb)) / den;
    }
    let sq = sqrt(abs(cap_j) / 100.0);
    let cap_c = select(0.0, pow(t, 0.9) * sq * e_c, t > 0.0);
    let cap_m = cap_c * inv_fl4;

    let mp = (1.0 / 0.0228) * log(1.0 + 0.0228 * cap_m);
    var jp = 1.7 * cap_j / (1.0 + 0.007 * cap_j);

    if (lc_active != 0u) {
        var ln = jp / l_white;
        if (ln > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln - lc_threshold) / lsc;
            let ly = lx / pow(1.0 + pow(lx, lc_power), 1.0 / lc_power);
            ln = lc_threshold + lsc * ly;
        }
        jp = ln * l_white;
    }

    let lc = clamp(jp, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(nl - 1u);
    let l0 = clamp(i32(floor(li)), 0, i32(nl) - 2);
    let lf = li - f32(l0);

    let hi_ = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_);
    let nhi = i32(nh);
    let h0 = ((i32(hfl) % nhi) + nhi) % nhi;
    let h1 = (h0 + 1) % nhi;
    let hf = hi_ - hfl;

    let c00 = cmax[u32(l0 * nhi + h0)];
    let c01 = cmax[u32(l0 * nhi + h1)];
    let c10 = cmax[u32((l0 + 1) * nhi + h0)];
    let c11 = cmax[u32((l0 + 1) * nhi + h1)];
    let cmax_val = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe_c = max(cmax_val, 1e-9);

    var d = mp / safe_c;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / pow(1.0 + pow(xk, power_), 1.0 / power_);
        d = threshold + sc * yk;
    }
    let mp_new = d * safe_c;

    let m_new = (exp(mp_new * 0.0228) - 1.0) / 0.0228;
    let j_new = jp / (1.7 - 0.007 * jp);
    let c_new = m_new / inv_fl4;

    let sj2 = select(-1.0, 1.0, j_new >= 0.0);
    let a2_ach = a_w * sj2 * pow(abs(j_new) / 100.0, 1.0 / (c_ * z));
    let sq2 = sqrt(abs(j_new) / 100.0);
    var t2 = 0.0;
    if (sq2 > 0.0 && c_new > 0.0) {
        t2 = pow(c_new / (sq2 * e_c), 1.0 / 0.9);
    }

    let ca = cos(hrad);
    let sa = sin(hrad);
    let p2 = a2_ach / n_bb + 0.305;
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

    let vm_r = ra2 - 0.1;
    let sv_r = select(-1.0, 1.0, vm_r >= 0.0);
    let base_r = select(0.0, (27.13 * abs(vm_r)) / (400.0 - abs(vm_r)), abs(vm_r) < 400.0);
    let rf = (100.0 / f_l) * sv_r * pow(base_r, 1.0 / 0.42) / d0;

    let vm_g = ga2 - 0.1;
    let sv_g = select(-1.0, 1.0, vm_g >= 0.0);
    let base_g = select(0.0, (27.13 * abs(vm_g)) / (400.0 - abs(vm_g)), abs(vm_g) < 400.0);
    let gf = (100.0 / f_l) * sv_g * pow(base_g, 1.0 / 0.42) / d1;

    let vm_b = ba2 - 0.1;
    let sv_b = select(-1.0, 1.0, vm_b >= 0.0);
    let base_b = select(0.0, (27.13 * abs(vm_b)) / (400.0 - abs(vm_b)), abs(vm_b) < 400.0);
    let bf = (100.0 / f_l) * sv_b * pow(base_b, 1.0 / 0.42) / d2;

    let xn = (1.86206786 * rf - 1.01125463 * gf + 0.14918677 * bf) / 100.0;
    let yn = (0.38752654 * rf + 0.62144744 * gf - 0.00897398 * bf) / 100.0;
    let zn = (-0.01584150 * rf - 0.03412294 * gf + 1.04996444 * bf) / 100.0;

    return vec3<f32>(
        u.cam16_m2r[0] * xn + u.cam16_m2r[1] * yn + u.cam16_m2r[2] * zn,
        u.cam16_m2r[3] * xn + u.cam16_m2r[4] * yn + u.cam16_m2r[5] * zn,
        u.cam16_m2r[6] * xn + u.cam16_m2r[7] * yn + u.cam16_m2r[8] * zn
    );
}

fn spk_transformed(c: vec3<f32>) -> vec3<f32> {
    let v = vec3<f32>(
        cctf_decode_mode(c.r, u.source_cctf_mode),
        cctf_decode_mode(c.g, u.source_cctf_mode),
        cctf_decode_mode(c.b, u.source_cctf_mode)
    );
    var lin = vec3<f32>(
        u.matrix[0] * v.x + u.matrix[1] * v.y + u.matrix[2] * v.z,
        u.matrix[3] * v.x + u.matrix[4] * v.y + u.matrix[5] * v.z,
        u.matrix[6] * v.x + u.matrix[7] * v.y + u.matrix[8] * v.z
    );
    if (u.cam16_active != 0u) {
        lin = cam16ucs_into(lin);
    }
    return vec3<f32>(
        cctf_encode_mode(lin.x, u.target_cctf_mode),
        cctf_encode_mode(lin.y, u.target_cctf_mode),
        cctf_encode_mode(lin.z, u.target_cctf_mode)
    );
}

fn sanitize_zero_one(v: f32) -> f32 {
    if (!(v == v)) {
        return 0.0;
    }
    return clamp(v, 0.0, 1.0);
}

fn to_u16_code(v: f32) -> u32 {
    return u32(sanitize_zero_one(v) * 65535.0 + 0.5);
}

fn to_u8_code(v: f32) -> u32 {
    return u32(sanitize_zero_one(v) * 255.0 + 0.5);
}

// Zero-copy GPU texture entry point (`RawIoService::apply_output_transform` & `GamutProof`)
@compute @workgroup_size(16, 16, 1)
fn spk_output_transform_tex(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let src_px = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let e = spk_transformed(src_px.rgb);
    let clean = vec3<f32>(
        select(0.0, e.x, e.x == e.x),
        select(0.0, e.y, e.y == e.y),
        select(0.0, e.z, e.z == e.z)
    );
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(clean, src_px.a));
}

// 16-bit packed RGBA buffer entry point (`OutputTransform.swift::spkOutputTransform`)
@compute @workgroup_size(16, 16, 1)
fn spk_output_transform_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let src_px = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let e = spk_transformed(src_px.rgb);
    let r16 = to_u16_code(e.x);
    let g16 = to_u16_code(e.y);
    let b16 = to_u16_code(e.z);
    let a16 = 65535u;
    let idx2 = (gid.y * u.width + gid.x) * 2u;
    dst_packed[idx2] = r16 | (g16 << 16u);
    dst_packed[idx2 + 1u] = b16 | (a16 << 16u);
}

// 8-bit packed RGBA buffer entry point (`OutputTransform.swift::spkOutputTransform8`)
@compute @workgroup_size(16, 16, 1)
fn spk_output_transform_u8(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let src_px = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let e = spk_transformed(src_px.rgb);
    let r8 = to_u8_code(e.x);
    let g8 = to_u8_code(e.y);
    let b8 = to_u8_code(e.z);
    let a8 = 255u;
    let idx = gid.y * u.width + gid.x;
    dst_packed[idx] = r8 | (g8 << 8u) | (b8 << 16u) | (a8 << 24u);
}
