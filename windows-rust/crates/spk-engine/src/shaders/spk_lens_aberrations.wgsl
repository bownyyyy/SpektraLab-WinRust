// spk_lens_aberrations.wgsl -- Mist/Diffusion Filter Pyramid (`pro_mist`, `black_mist`,
// `glimmer`, `cinebloom` + 11x11 symmetric core FIR), Spherical Glow, Lateral CA, LoCA,
// and Seidel Field Curvature + Astigmatism + Coma Wedge (`lens.metal`).
// Concatenated after `spk_common.wgsl`.
//
// Pyramid levels are stored in `f32` planes rounded via `spk_q16_3` (`pack2x16float` / `unpack2x16float`),
// matching upstream Vulkan's exact fp16 pyramid values without requiring `SHADER_F16`.

fn lens_ld3_s0(idx: u32) -> vec3<f32> {
    return vec3<f32>(s0[3u * idx], s0[3u * idx + 1u], s0[3u * idx + 2u]);
}

fn lens_ld3_s1(idx: u32) -> vec3<f32> {
    return vec3<f32>(s1[3u * idx], s1[3u * idx + 1u], s1[3u * idx + 2u]);
}

fn lens_ld3_s2(idx: u32) -> vec3<f32> {
    return vec3<f32>(s2[3u * idx], s2[3u * idx + 1u], s2[3u * idx + 2u]);
}

fn lens_ld3_s3(idx: u32) -> vec3<f32> {
    return vec3<f32>(s3[3u * idx], s3[3u * idx + 1u], s3[3u * idx + 2u]);
}

fn lens_ld3_dst0(idx: u32) -> vec3<f32> {
    return vec3<f32>(dst0[3u * idx], dst0[3u * idx + 1u], dst0[3u * idx + 2u]);
}

fn lens_st3_q16(idx: u32, v: vec3<f32>) {
    let q = spk_q16_3(v);
    dst0[3u * idx] = q.x;
    dst0[3u * idx + 1u] = q.y;
    dst0[3u * idx + 2u] = q.z;
}

fn lens_scatter_ch(x: f32, x0: f32, inv_m: f32, a: f32, sc: f32) -> f32 {
    if (x > x0) {
        let dx = (x - x0) * inv_m;
        return x + sc * (exp(a * dx) - a * dx - 1.0);
    }
    return x;
}

// `bp` in `fv[0..2]`: `(on, x0, inv_max, a)`, `(scale, 0, 0, 0)`
fn lens_scatter_source(v: vec3<f32>) -> vec3<f32> {
    if (u.fv[0].x == 0.0) {
        return v;
    }
    let x0 = u.fv[0].y;
    let inv_m = u.fv[0].z;
    let a = u.fv[0].w;
    let sc = u.fv[1].x;
    return vec3<f32>(
        lens_scatter_ch(v.x, x0, inv_m, a, sc),
        lens_scatter_ch(v.y, x0, inv_m, a, sc),
        lens_scatter_ch(v.z, x0, inv_m, a, sc),
    );
}

// Binomial `[1, 5, 10, 10, 5, 1] / 32` pyramid down0 (from `s0` w/ scatter_source -> `dst0` q16):
// iv[0..4] = (Hin, Win, Hout, Wout); fv[0..2] = bp[0..5]
@compute @workgroup_size(256, 1, 1)
fn spk_lens_pyr_down0(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let hin = ui(0u);
    let win = ui(1u);
    let hout = ui(2u);
    let wout = ui(3u);
    if (i >= hout * wout) {
        return;
    }
    let b6 = array<f32, 6>(1.0 / 32.0, 5.0 / 32.0, 10.0 / 32.0, 10.0 / 32.0, 5.0 / 32.0, 1.0 / 32.0);
    let r = i / wout;
    let j = i % wout;
    let fy = 2 * i32(r) - 2;
    let fx = 2 * i32(j) - 2;
    var xs: array<u32, 6>;
    for (var b = 0; b < 6; b += 1) {
        xs[b] = u32(clamp(fx + b, 0, i32(win) - 1));
    }
    var s = vec3<f32>(0.0);
    for (var a = 0; a < 6; a += 1) {
        let row = u32(clamp(fy + a, 0, i32(hin) - 1)) * win;
        var acc = vec3<f32>(0.0);
        for (var b = 0; b < 6; b += 1) {
            acc += b6[b] * lens_scatter_source(lens_ld3_s0(row + xs[b]));
        }
        s += b6[a] * acc;
    }
    lens_st3_q16(i, s);
}

// Binomial pyramid down (`s0` q16 -> `dst0` q16):
// iv[0..4] = (Hin, Win, Hout, Wout)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_pyr_down(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let hin = ui(0u);
    let win = ui(1u);
    let hout = ui(2u);
    let wout = ui(3u);
    if (i >= hout * wout) {
        return;
    }
    let b6 = array<f32, 6>(1.0 / 32.0, 5.0 / 32.0, 10.0 / 32.0, 10.0 / 32.0, 5.0 / 32.0, 1.0 / 32.0);
    let r = i / wout;
    let j = i % wout;
    let fy = 2 * i32(r) - 2;
    let fx = 2 * i32(j) - 2;
    var xs: array<u32, 6>;
    for (var b = 0; b < 6; b += 1) {
        xs[b] = u32(clamp(fx + b, 0, i32(win) - 1));
    }
    var s = vec3<f32>(0.0);
    for (var a = 0; a < 6; a += 1) {
        let row = u32(clamp(fy + a, 0, i32(hin) - 1)) * win;
        var acc = vec3<f32>(0.0);
        for (var b = 0; b < 6; b += 1) {
            acc += b6[b] * lens_ld3_s0(row + xs[b]);
        }
        s += b6[a] * acc;
    }
    lens_st3_q16(i, s);
}

fn lens_pyr_up_sample(hc: u32, wc: u32, x: u32, y: u32) -> vec3<f32> {
    let ev = array<f32, 3>(5.0 / 16.0, 10.0 / 16.0, 1.0 / 16.0);
    let od = array<f32, 3>(1.0 / 16.0, 10.0 / 16.0, 5.0 / 16.0);
    let bx = i32(x / 2u);
    let by = i32(y / 2u);
    var cs: array<u32, 3>;
    var wx: array<f32, 3>;
    var wy: array<f32, 3>;
    for (var t = 0; t < 3; t += 1) {
        cs[t] = u32(clamp(bx - 1 + t, 0, i32(wc) - 1));
        if ((x & 1u) != 0u) {
            wx[t] = od[t];
        } else {
            wx[t] = ev[t];
        }
        if ((y & 1u) != 0u) {
            wy[t] = od[t];
        } else {
            wy[t] = ev[t];
        }
    }
    var s = vec3<f32>(0.0);
    for (var a = 0; a < 3; a += 1) {
        let row = u32(clamp(by - 1 + a, 0, i32(hc) - 1)) * wc;
        let acc = wx[0] * lens_ld3_s0(row + cs[0]) + wx[1] * lens_ld3_s0(row + cs[1]) + wx[2] * lens_ld3_s0(row + cs[2]);
        s += wy[a] * acc;
    }
    return s;
}

// `dst0`: fine (in-place!), `s0`: coarse (distinct buffer when `has_coarse == 1`, dummy when `0`)
// iv[0..5] = (Hf, Wf, Hc, Wc, has_coarse); fv[0] = (a0, a1, a2, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_pyr_up(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let hf = ui(0u);
    let wf = ui(1u);
    if (i >= hf * wf) {
        return;
    }
    var v = u.fv[0].xyz * lens_ld3_dst0(i);
    if (ui(4u) != 0u) {
        v += lens_pyr_up_sample(ui(2u), ui(3u), i % wf, i / wf);
    }
    lens_st3_q16(i, v);
}

// Cooperative 32x8 tiled pyramid + 11x11 symmetric core combine (`spk_lens_pyr_out`):
// `s0`: E (`H * W * 3`), `s1`: A1 (`Hc * Wc * 3`), `s2`: taps (`c_id[3]` + `f[(R+1)^2][3]`), `dst0`: out
// iv[0..7] = (H, W, Hc, Wc, R, row0, n)
// fv[0..2] = bp[0..5]
const CORE_TW: u32 = 32u;
const CORE_TH: u32 = 8u;
const CORE_RMAX: u32 = 5u;
const COARSE_W: u32 = 18u; // CORE_TW / 2 + 2
const COARSE_H: u32 = 6u;  // CORE_TH / 2 + 2
const SWM_SHM: u32 = 756u; // (32 + 10) * (8 + 10) = 42 * 18

var<workgroup> pyr_ts: array<vec2<u32>, 756>;
var<workgroup> pyr_tc: array<vec4<f32>, 108>;

fn pack_ts(v: vec3<f32>) -> vec2<u32> {
    return vec2<u32>(pack2x16float(vec2<f32>(v.x, v.y)), pack2x16float(vec2<f32>(v.z, 0.0)));
}

fn unpack_ts(p: vec2<u32>) -> vec3<f32> {
    let xy = unpack2x16float(p.x);
    let zw = unpack2x16float(p.y);
    return vec3<f32>(xy.x, xy.y, zw.x);
}

@compute @workgroup_size(256, 1, 1)
fn spk_lens_pyr_out(
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(workgroup_id) wg3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let lid = lid3.x;
    let group_size = 256u;
    let h = ui(0u);
    let w = ui(1u);
    let hc = ui(2u);
    let wc = ui(3u);
    let r_rad = ui(4u);
    let row0 = ui(5u);
    let n = ui(6u);
    let sw = CORE_TW + 2u * r_rad;
    let sh = CORE_TH + 2u * r_rad;
    let q_side = r_rad + 1u;
    let tiles_x = (w + CORE_TW - 1u) / CORE_TW;
    let n_tiles = tiles_x * ((n + CORE_TH - 1u) / CORE_TH);
    let cid = vec3<f32>(s2[0], s2[1], s2[2]);
    let ev = array<f32, 3>(5.0 / 16.0, 10.0 / 16.0, 1.0 / 16.0);
    let od = array<f32, 3>(1.0 / 16.0, 10.0 / 16.0, 5.0 / 16.0);

    let wg_linear = wg3.y * nwgs.x + wg3.x;
    let total_wgs = nwgs.x * nwgs.y;

    var tile = wg_linear;
    while (tile < n_tiles) {
        let tx0 = i32((tile % tiles_x) * CORE_TW);
        let ty0 = i32(row0 + (tile / tiles_x) * CORE_TH);
        var e = lid;
        while (e < sw * sh) {
            let rr = e / sw;
            let qq = e % sw;
            let gy = u32(clamp(ty0 + i32(rr) - i32(r_rad), 0, i32(h) - 1));
            let gx = u32(clamp(tx0 + i32(qq) - i32(r_rad), 0, i32(w) - 1));
            pyr_ts[e] = pack_ts(lens_scatter_source(lens_ld3_s0(gy * w + gx)));
            e += group_size;
        }
        let cy0 = ty0 / 2 - 1;
        let cx0 = tx0 / 2 - 1;
        e = lid;
        while (e < COARSE_W * COARSE_H) {
            let rr = e / COARSE_W;
            let qq = e % COARSE_W;
            let gy = u32(clamp(cy0 + i32(rr), 0, i32(hc) - 1));
            let gx = u32(clamp(cx0 + i32(qq), 0, i32(wc) - 1));
            pyr_tc[e] = vec4<f32>(lens_ld3_s1(gy * wc + gx), 0.0);
            e += group_size;
        }
        workgroupBarrier();

        if (lid < CORE_TW * CORE_TH) {
            let rr = lid / CORE_TW;
            let qq = lid % CORE_TW;
            let gy = u32(ty0) + rr;
            let gx = u32(tx0) + qq;
            if (gy < row0 + n && gx < w) {
                let br = rr / 2u;
                let bq = qq / 2u;
                var up = vec3<f32>(0.0);
                for (var a = 0u; a < 3u; a += 1u) {
                    var wy = ev[a];
                    if ((gy & 1u) != 0u) {
                        wy = od[a];
                    }
                    let row = (br + a) * COARSE_W + bq;
                    var wx0 = ev[0];
                    var wx1 = ev[1];
                    var wx2 = ev[2];
                    if ((gx & 1u) != 0u) {
                        wx0 = od[0];
                        wx1 = od[1];
                        wx2 = od[2];
                    }
                    let acc = wx0 * pyr_tc[row].xyz + wx1 * pyr_tc[row + 1u].xyz + wx2 * pyr_tc[row + 2u].xyz;
                    up += wy * acc;
                }
                let ci = i32((rr + r_rad) * sw + (qq + r_rad));
                let sw_i = i32(sw);
                let e0 = lens_ld3_s0(gy * w + gx);
                var core = vec3<f32>(s2[3], s2[4], s2[5]) * lens_scatter_source(e0);
                for (var dy = 0u; dy <= r_rad; dy += 1u) {
                    for (var dx = max(dy, 1u); dx <= r_rad; dx += 1u) {
                        let x = i32(dx);
                        let y = i32(dy);
                        var s = unpack_ts(pyr_ts[u32(ci + y * sw_i + x)]);
                        if (x != 0) {
                            s += unpack_ts(pyr_ts[u32(ci + y * sw_i - x)]);
                        }
                        if (y != 0) {
                            s += unpack_ts(pyr_ts[u32(ci - y * sw_i + x)]);
                            if (x != 0) {
                                s += unpack_ts(pyr_ts[u32(ci - y * sw_i - x)]);
                            }
                        }
                        if (x != y) {
                            s += unpack_ts(pyr_ts[u32(ci + x * sw_i + y)]) + unpack_ts(pyr_ts[u32(ci - x * sw_i + y)]);
                            if (y != 0) {
                                s += unpack_ts(pyr_ts[u32(ci + x * sw_i - y)]) + unpack_ts(pyr_ts[u32(ci - x * sw_i - y)]);
                            }
                        }
                        let w_idx = 3u + 3u * (dy * q_side + dx);
                        core += vec3<f32>(s2[w_idx], s2[w_idx + 1u], s2[w_idx + 2u]) * s;
                    }
                }
                let oi = (gy - row0) * w + gx;
                let o = cid * e0 + core + up;
                dst0[3u * oi] = o.x;
                dst0[3u * oi + 1u] = o.y;
                dst0[3u * oi + 2u] = o.z;
            }
        }
        workgroupBarrier();
        tile += total_wgs;
    }
}

// Glow 1D symmetric FIR (`s0` -> `dst0` q16, `s1`: `w[0..=r]`):
// iv[0..4] = (H, W, r, axis)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_gauss_1d(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    if (i >= h * w) {
        return;
    }
    let r = i32(ui(2u));
    let axis = ui(3u);
    let y = i32(i / w);
    let x = i32(i % w);
    var s = s1[0] * lens_ld3_s0(i);
    for (var t = 1; t <= r; t += 1) {
        var a: u32;
        var b: u32;
        if (axis == 0u) {
            a = u32(y) * w + u32(clamp(x - t, 0, i32(w) - 1));
            b = u32(y) * w + u32(clamp(x + t, 0, i32(w) - 1));
        } else {
            a = u32(clamp(y - t, 0, i32(h) - 1)) * w + u32(x);
            b = u32(clamp(y + t, 0, i32(h) - 1)) * w + u32(x);
        }
        s += s1[u32(t)] * (lens_ld3_s0(a) + lens_ld3_s0(b));
    }
    lens_st3_q16(i, s);
}

// Copy rows (`s0` -> `dst0`): iv[0..4] = (W, src_row, dst_row, n_floats)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_rows_put(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(3u)) {
        return;
    }
    let row_len = ui(0u) * 3u;
    dst0[ui(2u) * row_len + i] = s0[ui(1u) * row_len + i];
}

// Re-encode CCTF after linear-light lens pass (in-place on `dst0`!):
// iv[0..2] = (elements, mode)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_cctf_encode(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let mode = ui(1u);
    let v = dst0[i];
    var e = v;
    switch (mode) {
        case 0u: {
            if (v <= 0.0031308) {
                e = 12.92 * v;
            } else {
                e = 1.055 * spk_pow_pos(v, 1.0 / 2.4) - 0.055;
            }
        }
        case 1u: {
            if (v < 1.0 / 512.0) {
                e = v * 16.0;
            } else {
                e = spk_pow_pos(v, 1.0 / 1.8);
            }
        }
        case 2u: {
            e = spk_pow_pos(v, 256.0 / 563.0);
        }
        case 3u: {
            if (0.018 > v) {
                e = v * 4.5;
            } else {
                e = 1.099 * spk_pow_pos(v, 0.45) - 0.099;
            }
        }
        default: {}
    }
    dst0[i] = e;
}

// --- Lateral CA (`spk_lens_tca`) ---
// `s0`: img, `dst0`: out
// iv[0..3] = (H, W, row0); fv[0] = (pcx, pcy, inv_hd, a_r), fv[1] = (a_b, 0, 0, 0)
fn lens_bl_sample(h: u32, w: u32, row0: u32, c: u32, qx: f32, qy: f32) -> f32 {
    let xf = floor(qx);
    let yf = floor(qy);
    let fx = qx - xf;
    let fy = qy - yf;
    let x0 = u32(clamp(i32(xf), 0, i32(w) - 1));
    let x1 = u32(clamp(i32(xf) + 1, 0, i32(w) - 1));
    let y0 = u32(clamp(i32(yf) - i32(row0), 0, i32(h) - 1));
    let y1 = u32(clamp(i32(yf) + 1 - i32(row0), 0, i32(h) - 1));
    let v00 = s0[3u * (y0 * w + x0) + c];
    let v01 = s0[3u * (y0 * w + x1) + c];
    let v10 = s0[3u * (y1 * w + x0) + c];
    let v11 = s0[3u * (y1 * w + x1) + c];
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
}

@compute @workgroup_size(256, 1, 1)
fn spk_lens_tca(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    let row0 = ui(2u);
    if (i >= h * w) {
        return;
    }
    let y = i / w;
    let x = i % w;
    let pcx = u.fv[0].x;
    let pcy = u.fv[0].y;
    let inv_hd = u.fv[0].z;
    let dx = f32(x) - pcx;
    let dy = f32(y + row0) - pcy;
    let rd = sqrt(dx * dx + dy * dy);
    let hd = rd * inv_hd;
    dst0[3u * i + 1u] = s0[3u * i + 1u];
    for (var k = 0u; k < 2u; k += 1u) {
        var c = 2u;
        var a = u.fv[1].x;
        if (k == 0u) {
            c = 0u;
            a = u.fv[0].w;
        }
        if (a == 0.0 || rd <= 0.0) {
            dst0[3u * i + c] = s0[3u * i + c];
            continue;
        }
        let ru = 2.0 * rd / (1.0 + sqrt(max(1.0 + 4.0 * a * hd, 1e-6)));
        let s = ru / rd;
        let hu = ru * inv_hd;
        let jac = 1.0 / ((1.0 + 2.0 * a * hu) * (1.0 + a * hu));
        dst0[3u * i + c] = jac * lens_bl_sample(h, w, row0, c, pcx + dx * s, pcy + dy * s);
    }
}

// --- LoCA (`spk_lens_loca_share`, `spk_lens_loca_mix`) ---
// fv[0] = (soft_r, soft_g, soft_b, gate), fv[1] = (mid, 0, 0, 0); iv[0].x = pixels
fn lens_loca_share_val(v: vec3<f32>) -> f32 {
    let y = 0.25 * v.x + 0.5 * v.y + 0.25 * v.z;
    let gate = u.fv[0].w;
    let mid = u.fv[1].x;
    return (1.0 - gate) + gate * spk_smoothstep(mid, 4.0 * mid, y);
}

@compute @workgroup_size(256, 1, 1)
fn spk_lens_loca_share(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let va = lens_ld3_s0(i);
    let o = u.fv[0].xyz * lens_loca_share_val(va) * va;
    dst0[3u * i] = o.x;
    dst0[3u * i + 1u] = o.y;
    dst0[3u * i + 2u] = o.z;
}

@compute @workgroup_size(256, 1, 1)
fn spk_lens_loca_mix(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let va = lens_ld3_s0(i);
    let vb = lens_ld3_s1(i);
    let m = u.fv[0].xyz * lens_loca_share_val(va) * va;
    let o = va - m + vb;
    dst0[3u * i] = o.x;
    dst0[3u * i + 1u] = o.y;
    dst0[3u * i + 2u] = o.z;
}

// --- Field Curvature, Astigmatism & Coma (`spk_lens_down2`, `spk_lens_line`) ---
// iv[0..6] = (Hin, Win, I0in, Hout, Wout, I0out)
@compute @workgroup_size(256, 1, 1)
fn spk_lens_down2(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let hin = ui(0u);
    let win = ui(1u);
    let i0in = ui(2u);
    let hout = ui(3u);
    let wout = ui(4u);
    let i0out = ui(5u);
    if (i >= hout * wout) {
        return;
    }
    let r = i / wout;
    let j = i % wout;
    let c4 = array<f32, 4>(0.125, 0.375, 0.375, 0.125);
    let fy = 2 * i32(i0out + r) - 1 - i32(i0in);
    let fx = 2 * i32(j) - 1;
    var s = vec3<f32>(0.0);
    for (var a = 0; a < 4; a += 1) {
        let yy = u32(clamp(fy + a, 0, i32(hin) - 1));
        var row = vec3<f32>(0.0);
        for (var b = 0; b < 4; b += 1) {
            let xx = u32(clamp(fx + b, 0, i32(win) - 1));
            row += c4[b] * lens_ld3_s0(yy * win + xx);
        }
        s += c4[a] * row;
    }
    dst0[3u * i] = s.x;
    dst0[3u * i + 1u] = s.y;
    dst0[3u * i + 2u] = s.z;
}

struct LensField {
    var_t: f32,
    var_r: f32,
    l_coma: f32,
}

fn lens_norm_cdf(z: f32) -> f32 {
    let x = abs(z) * 0.70710678118654752;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * exp(-x * x);
    if (z >= 0.0) {
        return 0.5 * (1.0 + y);
    }
    return 0.5 * (1.0 - y);
}

fn lens_norm_pdf(z: f32) -> f32 {
    return exp(-0.5 * z * z);
}

fn lens_knee(h: f32, h0: f32) -> f32 {
    if (h0 > 0.0) {
        return spk_smoothstep(h0, min(h0 + 0.1, 1.0), h);
    }
    return 1.0;
}

fn lens_field_at(h: f32) -> LensField {
    // lp in fv[0..2]: `(pcx, pcy, inv_hd, h0)`, `(p, sfc, sast, coma)`
    let h0 = u.fv[0].w;
    let p_exp = u.fv[1].x;
    let sfc = u.fv[1].y;
    let sast = u.fv[1].z;
    let coma = u.fv[1].w;
    var uu = h;
    if (h0 > 0.0) {
        uu = max(h - h0, 0.0) / (1.0 - h0);
    }
    let kn = lens_knee(h, h0);
    let g = kn * spk_pow_pos(max(uu, 0.0), p_exp);
    let sfc_h = sfc * g;
    let sa_h = abs(sast) * g;
    let l_c = coma * (kn * uu);
    var vt = sfc_h * sfc_h + l_c * l_c / 54.0;
    var vr = sfc_h * sfc_h;
    if (sast > 0.0) {
        vt += sa_h * sa_h;
    } else if (sast < 0.0) {
        vr += sa_h * sa_h;
    }
    return LensField(vt, vr, l_c);
}

struct LensLod {
    l0: i32,
    frac: f32,
    va: f32,
    vp: f32,
    q: f32,
    rho: f32,
    is_active: bool,
}

fn lens_level_variance(l: i32) -> f32 {
    let t = f32(1u << u32(l));
    return (t * t - 1.0) / 4.0 + t * t / 6.0;
}

fn lens_lod_for(sigma: f32, lmax: i32, force: bool) -> LensLod {
    let min_s = 0.4;
    let is_active = (sigma >= min_s) || force;
    let q = clamp((sigma - min_s) / (2.0 - min_s), 0.0, 1.0);
    var rho = spk_smoothstep(min_s, 4.0 * min_s, sigma);
    if (force) {
        rho = 1.0;
    }
    if (!is_active) {
        return LensLod(0, 0.0, 0.0, 0.0, q, 0.0, false);
    }
    let lam = log2(sigma / 4.0);
    var l0 = 0;
    var frac = 0.0;
    if (lam <= 0.0) {
        l0 = 0;
        frac = 0.0;
    } else if (lam >= f32(lmax)) {
        l0 = lmax;
        frac = 0.0;
    } else {
        l0 = i32(floor(lam));
        frac = lam - f32(l0);
    }
    let t0 = f32(1u << u32(l0));
    let t1 = 2.0 * t0;
    var va = (1.0 - frac) * lens_level_variance(l0);
    if (frac > 0.0) {
        va += frac * lens_level_variance(l0 + 1);
    }
    let vp = va + 0.25 * q * q * ((1.0 - frac) * t0 * t0 + frac * t1 * t1);
    return LensLod(l0, frac, va, vp, q, rho, true);
}

fn lens_comet_weight(s: f32, sigma: f32, l_c: f32) -> f32 {
    if (l_c < 1e-3) {
        if (sigma > 1e-3) {
            return lens_norm_pdf(s / sigma);
        }
        if (abs(s) < 0.5) {
            return 1.0;
        }
        return 0.0;
    }
    if (sigma < 1e-3) {
        if (s >= 0.0 && s <= l_c) {
            return 1.0 - s / l_c;
        }
        return 0.0;
    }
    let b = s / sigma;
    let a = (s - l_c) / sigma;
    let dp_cdf = lens_norm_cdf(b) - lens_norm_cdf(a);
    let dp_pdf = (lens_norm_pdf(b) - lens_norm_pdf(a)) * 0.39894228040143268;
    return max(dp_cdf - (s * dp_cdf + sigma * dp_pdf) / l_c, 0.0);
}

fn lens_comet_cdf(s: f32, sigma: f32, l_c: f32) -> f32 {
    let a = (s - l_c) / sigma;
    let b = s / sigma;
    let pa_cdf = lens_norm_cdf(a);
    let pb_cdf = lens_norm_cdf(b);
    let pa_pdf = lens_norm_pdf(a) * 0.39894228040143268;
    let pb_pdf = lens_norm_pdf(b) * 0.39894228040143268;
    let i0 = (b * pb_cdf + pb_pdf) - (a * pa_cdf + pa_pdf);
    let i1 = 0.5 * (((b * b - 1.0) * pb_cdf + b * pb_pdf) - ((a * a - 1.0) * pa_cdf + a * pa_pdf));
    return sigma * ((1.0 - s / l_c) * i0 + (sigma / l_c) * i1);
}

fn lens_comet_cell(s: f32, sigma_in: f32, l_c: f32, t_step: f32) -> f32 {
    let sigma = max(sigma_in, 0.02 * t_step);
    return max(
        lens_comet_cdf(s + 0.5 * t_step, sigma, l_c) - lens_comet_cdf(s - 0.5 * t_step, sigma, l_c),
        0.0,
    );
}

// `s0`: L0, `s1`: concatenated L1..L4 mip tail (pixel offsets in `fv[2 + l].w`), `dst0`: out
// iv[0..5] = (H, W, row0, mode, lmax)
// fv[0..2] = lp[0..8]
// fv[2 + l] (l = 0..5): `(I0_l, LH_l, LW_l, pixel_offset_in_s1)`
fn lens_level_sample(l: i32, t_step: f32, px: f32, py: f32) -> vec3<f32> {
    let meta_l = u.fv[2u + u32(l)];
    let i0_lv = i32(meta_l.x);
    let lh = i32(meta_l.y);
    let lw = i32(meta_l.z);
    let pix_off = u32(meta_l.w);
    let uu = (px + 0.5) / t_step - 0.5;
    let vv = (py + 0.5) / t_step - 0.5;
    let uf_v = floor(uu);
    let vf_v = floor(vv);
    let fx = uu - uf_v;
    let fy = vv - vf_v;
    let j0 = u32(clamp(i32(uf_v), 0, lw - 1));
    let j1 = u32(clamp(i32(uf_v) + 1, 0, lw - 1));
    let r0 = u32(clamp(i32(vf_v) - i0_lv, 0, lh - 1));
    let r1 = u32(clamp(i32(vf_v) + 1 - i0_lv, 0, lh - 1));
    let lw_u = u32(lw);
    var v00: vec3<f32>;
    var v01: vec3<f32>;
    var v10: vec3<f32>;
    var v11: vec3<f32>;
    if (l == 0) {
        v00 = lens_ld3_s0(r0 * lw_u + j0);
        v01 = lens_ld3_s0(r0 * lw_u + j1);
        v10 = lens_ld3_s0(r1 * lw_u + j0);
        v11 = lens_ld3_s0(r1 * lw_u + j1);
    } else {
        v00 = lens_ld3_s1(pix_off + r0 * lw_u + j0);
        v01 = lens_ld3_s1(pix_off + r0 * lw_u + j1);
        v10 = lens_ld3_s1(pix_off + r1 * lw_u + j0);
        v11 = lens_ld3_s1(pix_off + r1 * lw_u + j1);
    }
    return (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
}

@compute @workgroup_size(256, 1, 1)
fn spk_lens_line(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let h_img = ui(0u);
    let w_img = ui(1u);
    let row0 = ui(2u);
    let mode = ui(3u);
    let lmax = i32(ui(4u));
    if (i >= h_img * w_img) {
        return;
    }
    let y = i / w_img;
    let x = i % w_img;
    let px = f32(x);
    let py = f32(y + row0);
    let dx = px - u.fv[0].x;
    let dy = py - u.fv[0].y;
    let r = sqrt(dx * dx + dy * dy);
    let inv_hd = u.fv[0].z;
    let h = r * inv_hd;
    let f = lens_field_at(h);
    let la = abs(f.l_coma);
    let lt = lens_lod_for(sqrt(f.var_t), lmax, false);
    let lr = lens_lod_for(sqrt(f.var_r + la * la / 18.0), lmax, la >= 0.05);
    var me = lr;
    if (mode == 0u) {
        me = lt;
    }
    let here = lens_ld3_s0(i);
    var jac = 1.0;
    if (mode == 1u && u.fv[1].w != 0.0 && r > 1.0) {
        let dm = lens_field_at((r - 0.5) * inv_hd).l_coma / 3.0;
        let dp = lens_field_at((r + 0.5) * inv_hd).l_coma / 3.0;
        jac = (1.0 - (dp - dm)) * (1.0 - (f.l_coma / 3.0) / r);
    }
    if (!me.is_active || me.rho <= 0.0) {
        let out_v = here * jac;
        dst0[3u * i] = out_v.x;
        dst0[3u * i + 1u] = out_v.y;
        dst0[3u * i + 2u] = out_v.z;
        return;
    }
    var var_rem = f.var_r - lt.rho * lt.vp;
    if (mode == 0u) {
        var_rem = f.var_t - lr.rho * lr.vp;
    }
    let sigma = sqrt(max(var_rem / me.rho - me.va, 0.0));
    var er = vec2<f32>(1.0, 0.0);
    if (r > 1e-6) {
        er = vec2<f32>(dx, dy) / r;
    }
    var e = er;
    if (mode == 0u) {
        e = vec2<f32>(-er.y, er.x);
    }
    let n_perp = vec2<f32>(-e.y, e.x);
    var ls = 0.0;
    if (mode == 1u) {
        ls = f.l_coma;
    }
    let lp = abs(ls);
    var sgn = 1.0;
    if (ls < 0.0) {
        sgn = -1.0;
    }
    var acc2 = vec3<f32>(0.0);
    for (var k = 0; k < 2; k += 1) {
        let l = me.l0 + k;
        var wl = me.frac;
        if (k == 0) {
            wl = 1.0 - me.frac;
        }
        if (wl <= 0.0) {
            continue;
        }
        let t_sp = f32(1u << u32(l));
        var neg_tail = 0.0;
        var pos_tail = 0.0;
        if (sgn < 0.0) {
            neg_tail = lp;
        } else if (sgn > 0.0) {
            pos_tail = lp;
        }
        let smin = -3.5 * sigma - neg_tail;
        let smax = 3.5 * sigma + pos_tail;
        var step = t_sp;
        if (lp > 0.0) {
            step = min(t_sp, max(lp / 6.0, 0.125));
        }
        var k0 = i32(floor(smin / step));
        var k1 = i32(ceil(smax / step));
        if (k1 - k0 + 1 > 160) {
            step = (smax - smin) / 159.0;
            k0 = i32(floor(smin / step));
            k1 = i32(ceil(smax / step));
        }
        var acc = vec3<f32>(0.0);
        var wsum = 0.0;
        let sigc = sqrt(max(sigma * sigma - step * step / 12.0, 0.0));
        for (var tap = k0; tap <= k1; tap += 1) {
            let s = f32(tap) * step;
            var w_tap: f32;
            if (lp > 0.0) {
                w_tap = lens_comet_cell(sgn * s, sigc, lp, step);
            } else {
                w_tap = lens_comet_weight(s, sigma, 0.0);
            }
            if (w_tap <= 0.0) {
                continue;
            }
            let qx = px - s * e.x;
            let qy = py - s * e.y;
            let o = 0.5 * t_sp * me.q;
            acc += (0.5 * w_tap) * (
                lens_level_sample(l, t_sp, qx + o * n_perp.x, qy + o * n_perp.y)
                + lens_level_sample(l, t_sp, qx - o * n_perp.x, qy - o * n_perp.y)
            );
            wsum += w_tap;
        }
        if (wsum > 0.0) {
            acc2 += wl * (acc / wsum);
        } else {
            acc2 += wl * here;
        }
    }
    let final_v = mix(here, acc2, me.rho) * jac;
    dst0[3u * i] = final_v.x;
    dst0[3u * i + 1u] = final_v.y;
    dst0[3u * i + 2u] = final_v.z;
}
