// spk_scene_upsample.wgsl -- Scene Latitude Mapping, 8x CAT16 Scene Layers,
// 5-channel Scene Decode Curve, fused Hanatos 192x192 spectral upsample + exposure,
// Highlight Boost, and Highlight Headroom.
// Concatenated after `spk_common.wgsl`.

fn slm_departure(d_val: f32, h_val: f32, m_val: f32) -> f32 {
    if (!(d_val > 0.0)) {
        return 0.0;
    }
    if (m_val == 2.0) {
        let r = sqrt(h_val * h_val + d_val * d_val);
        return -(d_val * d_val * d_val) / (r * (h_val + r));
    }
    if (m_val == 1.0) {
        return -(d_val * d_val) / (h_val + d_val);
    }
    return d_val * (h_val / spk_pow_pos(spk_pow_pos(h_val, m_val) + spk_pow_pos(d_val, m_val), 1.0 / m_val) - 1.0);
}

// iv[0].x = pixels
// fv[0] = (Kh, Hh, Ks, Hs), fv[1] = (m, L_max, norm, n_ref), fv[2] = (y_r, y_g, y_b, split),
// fv[3] = (width, height, row0, 0), fv[4] = (b_Kh, b_Hh, b_Ks, b_Hs)
@compute @workgroup_size(256, 1, 1)
fn spk_scene_latitude(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let r = s0[3u * i];
    let g = s0[3u * i + 1u];
    let b = s0[3u * i + 2u];
    let cr = max(r, 0.0);
    let cg = max(g, 0.0);
    let cb = max(b, 0.0);

    var v: f32;
    let norm = u32(u.fv[1].z);
    if (norm == 1u) {
        v = u.fv[2].x * cr + u.fv[2].y * cg + u.fv[2].z * cb;
    } else if (norm == 2u) {
        v = max(cr, max(cg, cb));
    } else {
        let s2 = cr * cr + cg * cg + cb * cb;
        if (s2 > 0.0) {
            v = (cr * cr * cr + cg * cg * cg + cb * cb * cb) / s2;
        } else {
            v = 0.0;
        }
    }

    var k = 1.0;
    if (v > 0.0 && spk_is_finite(v)) {
        let n_ref = u.fv[1].w;
        let e_stops = clamp(log2(max(v, n_ref * exp2(-24.0)) / n_ref), -24.0, 24.0);
        var d = 0.0;
        var kh = u.fv[0].x;
        var hh = u.fv[0].y;
        var ks = u.fv[0].z;
        var hs = u.fv[0].w;
        let split = u.fv[2].w;
        if (split > 0.0) {
            let w = u32(u.fv[3].x);
            let h = u32(u.fv[3].y);
            var along: f32;
            if (w >= h) {
                along = (f32(i % w) + 0.5) / f32(w);
            } else {
                along = (f32(i / w) + u.fv[3].z + 0.5) / f32(h);
            }
            if (along >= split) {
                kh = u.fv[4].x;
                hh = u.fv[4].y;
                ks = u.fv[4].z;
                hs = u.fv[4].w;
            }
        }
        let m_val = u.fv[1].x;
        if (hh > 0.0 && e_stops > kh) {
            d = slm_departure(e_stops - kh, hh, m_val);
        } else if (hs > 0.0 && e_stops < ks) {
            d = -slm_departure(ks - e_stops, hs, m_val);
        }
        if (d > 0.0) {
            let l_max = u.fv[1].y;
            d = d * l_max / sqrt(l_max * l_max + d * d);
        }
        k = clamp(exp2(d), exp2(-30.0), exp2(30.0));
    }
    dst0[3u * i] = r * k;
    dst0[3u * i + 1u] = g * k;
    dst0[3u * i + 2u] = b * k;
}

// Scene Layers:
// `s0`: input rgb (`H * W * 3`)
// `su0`: packed u16 mask planes (`2 u16`s per `u32`)
// `s1`: layer params (`27 + 8 * 8 = 91` floats)
// `dst0`: output rgb
// `iv[0]` = (pixels, width, row0, sh), `iv[1]` = (sw, oh, ow, turns), `iv[2]` = (flips, count, colour, use_dekker)
// `fv[0..4]` = g0..g3
fn read_mask_u16(offset_u16: u32, idx: u32) -> f32 {
    let pos = offset_u16 + idx;
    let word = su0[pos >> 1u];
    let shift = (pos & 1u) * 16u;
    return f32((word >> shift) & 0xFFFFu);
}

fn scene_layer_sample(offset_u16: u32, pw: f32, ph: f32, s: f32, t: f32) -> f32 {
    if (!(s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)) {
        return 0.0;
    }
    let w = u32(pw);
    let h = u32(ph);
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
    let a = read_mask_u16(offset_u16, y0 * w + x0);
    let b = read_mask_u16(offset_u16, y0 * w + x1);
    let c = read_mask_u16(offset_u16, y1 * w + x0);
    let d = read_mask_u16(offset_u16, y1 * w + x1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return (top + (bot - top) * ty) * (1.0 / 65535.0);
}

@compute @workgroup_size(256, 1, 1)
fn spk_scene_layers(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let width = ui(1u);
    let ox = i % width;
    let oy = ui(2u) + i / width;
    let sh = ui(3u);
    let sw = ui(4u);
    let src = spk_geometry_source_px(
        ox,
        oy,
        u.fv[0],
        u.fv[1],
        u.fv[2],
        u.fv[3],
        ui(5u),
        ui(6u),
        ui(7u),
        ui(8u),
        ui(11u),
    );
    let uu = ((src.fx.hi + 0.5) + src.fx.lo) / f32(sw);
    let vv = ((src.fy.hi + 0.5) + src.fy.lo) / f32(sh);
    var s = s1[0] * uu + s1[1] * vv + s1[2];
    var t = s1[3] * uu + s1[4] * vv + s1[5];
    let w_hom = s1[6] * uu + s1[7] * vv + s1[8];
    if (w_hom != 1.0) {
        s /= w_hom;
        t /= w_hom;
    }

    let count = ui(9u);
    let colour = ui(10u);
    var e_sum = 0.0;
    var g_vec = vec3<f32>(0.0);
    for (var l = 0u; l < count; l += 1u) {
        let base = 27u + 8u * l;
        let cov = s1[base];
        let pw = s1[base + 5u];
        let ph = s1[base + 6u];
        let off_u16 = bitcast<u32>(s1[base + 7u]);
        let k = cov * scene_layer_sample(off_u16, pw, ph, s, t);
        if (k == 0.0) {
            continue;
        }
        e_sum += k * s1[base + 1u];
        g_vec += k * vec3<f32>(s1[base + 2u], s1[base + 3u], s1[base + 4u]);
    }

    let r = s0[3u * i];
    let gg = s0[3u * i + 1u];
    let b = s0[3u * i + 2u];
    if (colour == 0u) {
        let gain = exp2(e_sum);
        dst0[3u * i] = r * gain;
        dst0[3u * i + 1u] = gg * gain;
        dst0[3u * i + 2u] = b * gain;
        return;
    }
    if (g_vec.x == 0.0 && g_vec.y == 0.0 && g_vec.z == 0.0) {
        dst0[3u * i] = r;
        dst0[3u * i + 1u] = gg;
        dst0[3u * i + 2u] = b;
        return;
    }
    let e_cone = exp(g_vec);
    let l0 = (s1[9] * r + s1[10] * gg + s1[11] * b) * e_cone.x;
    let l1 = (s1[12] * r + s1[13] * gg + s1[14] * b) * e_cone.y;
    let l2 = (s1[15] * r + s1[16] * gg + s1[17] * b) * e_cone.z;
    dst0[3u * i] = s1[18] * l0 + s1[19] * l1 + s1[20] * l2;
    dst0[3u * i + 1u] = s1[21] * l0 + s1[22] * l1 + s1[23] * l2;
    dst0[3u * i + 2u] = s1[24] * l0 + s1[25] * l1 + s1[26] * l2;
}

// Scene Curve:
// `s0`: rgb, `s1`: 5-row curve table, `dst0`: out
// iv[0].x = pixels; fv[0] = (n_knots, S_stops, n_ref, ec_ev), fv[1] = (y_r, y_g, y_b, 0)
fn scene_curve_gain(v: f32, row: u32, n: u32, s_stops: f32, n_ref: f32, ec: f32) -> f32 {
    if (!(v > 0.0) || !spk_is_finite(v)) {
        return 1.0;
    }
    let e_val = log2(v / n_ref) + ec;
    let u_c = clamp((e_val + s_stops) / (2.0 * s_stops), 0.0, 1.0);
    let x = u_c * f32(n - 1u);
    let idx = min(u32(x), n - 2u);
    let f = x - f32(idx);
    let off = row * n + idx;
    let y = mix(s1[off], s1[off + 1u], f);
    let d = 2.0 * s_stops * (y - u_c);
    return clamp(exp2(d), exp2(-30.0), exp2(30.0));
}

@compute @workgroup_size(256, 1, 1)
fn spk_scene_curve(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let n = u32(u.fv[0].x);
    let s_stops = u.fv[0].y;
    let n_ref = u.fv[0].z;
    let ec = u.fv[0].w;
    var c = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]);
    let y = u.fv[1].x * max(c.x, 0.0) + u.fv[1].y * max(c.y, 0.0) + u.fv[1].z * max(c.z, 0.0);
    c *= scene_curve_gain(y, 1u, n, s_stops, n_ref, ec);
    c = vec3<f32>(
        c.x * scene_curve_gain(c.x, 0u, n, s_stops, n_ref, ec),
        c.y * scene_curve_gain(c.y, 0u, n, s_stops, n_ref, ec),
        c.z * scene_curve_gain(c.z, 0u, n, s_stops, n_ref, ec),
    );
    c = vec3<f32>(
        c.x * scene_curve_gain(c.x, 2u, n, s_stops, n_ref, ec),
        c.y * scene_curve_gain(c.y, 3u, n, s_stops, n_ref, ec),
        c.z * scene_curve_gain(c.z, 4u, n, s_stops, n_ref, ec),
    );
    dst0[3u * i] = c.x;
    dst0[3u * i + 1u] = c.y;
    dst0[3u * i + 2u] = c.z;
}

// Fused Upsample + Expose:
// `s0`: rgb, `s1`: tc_lut (`192*192*3`), `dst0`: out
// iv[0] = (lut_side, pixels, 0, 0)
// fv[0..3] = row-major `tc_b_matrix` rows, fv[3] = gain, fv[4] = offset
@compute @workgroup_size(256, 1, 1)
fn spk_upsample_expose(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let l_side = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let r = s0[3u * i];
    let g = s0[3u * i + 1u];
    let bl = s0[3u * i + 2u];
    let cap_x = u.fv[0].x * r + u.fv[0].y * g + u.fv[0].z * bl;
    let cap_y = u.fv[1].x * r + u.fv[1].y * g + u.fv[1].z * bl;
    let cap_z = u.fv[2].x * r + u.fv[2].y * g + u.fv[2].z * bl;
    let b = cap_x + cap_y + cap_z;
    var denom = 1e-10;
    if (b > 1e-10) {
        denom = b;
    }
    let cx = cap_x / denom;
    let cy = cap_y / denom;
    let omx = 1.0 - cx;
    var omx_safe = 1e-10;
    if (omx > 1e-10) {
        omx_safe = omx;
    }
    let ty = cy / omx_safe;
    let tx = omx * omx;
    let tc0 = clamp(tx, 0.0, 1.0);
    let tc1 = clamp(ty, 0.0, 1.0);
    var bv = b;
    if (spk_is_nan(b)) {
        bv = 0.0;
    }

    let scale = f32(l_side - 1u);
    let bfx = base_frac(tc0 * scale, i32(l_side));
    let bfy = base_frac(tc1 * scale, i32(l_side));
    let wx = array<f32, 4>(
        mitchell(bfx.frac + 1.0),
        mitchell(bfx.frac),
        mitchell(bfx.frac - 1.0),
        mitchell(bfx.frac - 2.0),
    );
    let wy = array<f32, 4>(
        mitchell(bfy.frac + 1.0),
        mitchell(bfy.frac),
        mitchell(bfy.frac - 1.0),
        mitchell(bfy.frac - 2.0),
    );
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var a = 0; a < 4; a += 1) {
        let xi = safe_index(bfx.base - 1 + a, i32(l_side));
        for (var bb = 0; bb < 4; bb += 1) {
            let yj = safe_index(bfy.base - 1 + bb, i32(l_side));
            let wgt = wx[a] * wy[bb];
            wsum += wgt;
            let o = 3u * (u32(xi) * l_side + u32(yj));
            acc += wgt * vec3<f32>(s1[o], s1[o + 1u], s1[o + 2u]);
        }
    }
    if (wsum != 0.0) {
        acc /= wsum;
    }
    dst0[3u * i] = (acc.x * bv) * u.fv[3].x + u.fv[4].x;
    dst0[3u * i + 1u] = (acc.y * bv) * u.fv[3].y + u.fv[4].y;
    dst0[3u * i + 2u] = (acc.z * bv) * u.fv[3].z + u.fv[4].z;
}

// Highlight Boost: iv[0].x = elements; fv[0] = (raw_x0, inv_max_raw, a, boost_scale)
@compute @workgroup_size(256, 1, 1)
fn spk_boost(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let xv = s0[i];
    let raw_x0 = u.fv[0].x;
    if (xv <= raw_x0) {
        dst0[i] = xv;
        return;
    }
    let dx = (xv - raw_x0) * u.fv[0].y;
    let a = u.fv[0].z;
    dst0[i] = xv + u.fv[0].w * (exp(a * dx) - a * dx - 1.0);
}

// Highlight Headroom: iv[0].x = pixels;
// fv[0] = (inv_clip, clip_from, clip_inv_span, headroom_ev), fv[1] = (inv_midgray, floor_from, floor_inv_span, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_highlight_headroom(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let v = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]);
    let m = max(v.x, max(v.y, v.z));
    var g = 1.0;
    if (m > 0.0) {
        let lm = log2(m);
        let near_clip = spk_smoothstep01((lm + log2(u.fv[0].x) - u.fv[0].y) * u.fv[0].z);
        let over_floor = spk_smoothstep01((lm + log2(u.fv[1].x) - u.fv[1].y) * u.fv[1].z);
        g = exp2(u.fv[0].w * near_clip * over_floor);
    }
    dst0[3u * i] = v.x * g;
    dst0[3u * i + 1u] = v.y * g;
    dst0[3u * i + 2u] = v.z * g;
}
