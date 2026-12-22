// spk_blur_halation.wgsl -- Separable FIR Gaussian (`sigma < 3`) and double-float
// Young & van Vliet 2002 3rd-order recursive IIR Gaussian (`sigma >= 3`), with fused
// mixture accumulation and linear combination epilogues.
// Concatenated after `spk_common.wgsl`.

// `s0`: img, `s1`: weights `(3, 2R+1)`, `s2`: accin, `dst0`: out
// iv: (H, W, R, axis, accumulate, mirror)
// fv[0]: (wt0, wt1, wt2, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_sep_fir_acc(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let gid = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    if (gid >= h * w) {
        return;
    }
    let r = i32(ui(2u));
    let axis = ui(3u);
    let accumulate = ui(4u);
    let mirror = ui(5u);
    let y = gid / w;
    let x = gid % w;
    var nlim = i32(w);
    var base = i32(x);
    if (axis == 0u) {
        nlim = i32(h);
        base = i32(y);
    }
    let span = 2u * u32(r) + 1u;
    var acc = vec3<f32>(0.0);
    for (var k = -r; k <= r; k += 1) {
        var j: i32;
        if (mirror != 0u) {
            j = mirror_index(base + k, nlim);
        } else {
            j = reflect_index(base + k, nlim);
        }
        var src: u32;
        if (axis == 0u) {
            src = u32(j) * w + x;
        } else {
            src = y * w + u32(j);
        }
        let wi = u32(k + r);
        let wv = vec3<f32>(s1[wi], s1[span + wi], s1[2u * span + wi]);
        acc += vec3<f32>(s0[3u * src], s0[3u * src + 1u], s0[3u * src + 2u]) * wv;
    }
    let wt = u.fv[0].xyz;
    if (accumulate == 1u) {
        acc = vec3<f32>(s2[3u * gid], s2[3u * gid + 1u], s2[3u * gid + 2u]) + acc * wt;
    } else if (accumulate == 2u) {
        acc = acc * wt;
    }
    dst0[3u * gid] = acc.x;
    dst0[3u * gid + 1u] = acc.y;
    dst0[3u * gid + 2u] = acc.z;
}

// `s0`: img, `s1`: weights, `s2`: accin, `s3`: xin, `dst0`: out
// iv: (H, W, R, axis, accumulate, mirror)
// fv[0]: wt, fv[1]: a, fv[2]: b
@compute @workgroup_size(256, 1, 1)
fn spk_sep_fir_fin(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let gid = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    if (gid >= h * w) {
        return;
    }
    let r = i32(ui(2u));
    let axis = ui(3u);
    let accumulate = ui(4u);
    let mirror = ui(5u);
    let y = gid / w;
    let x = gid % w;
    var nlim = i32(w);
    var base = i32(x);
    if (axis == 0u) {
        nlim = i32(h);
        base = i32(y);
    }
    let span = 2u * u32(r) + 1u;
    var acc = vec3<f32>(0.0);
    for (var k = -r; k <= r; k += 1) {
        var j: i32;
        if (mirror != 0u) {
            j = mirror_index(base + k, nlim);
        } else {
            j = reflect_index(base + k, nlim);
        }
        var src: u32;
        if (axis == 0u) {
            src = u32(j) * w + x;
        } else {
            src = y * w + u32(j);
        }
        let wi = u32(k + r);
        let wv = vec3<f32>(s1[wi], s1[span + wi], s1[2u * span + wi]);
        acc += vec3<f32>(s0[3u * src], s0[3u * src + 1u], s0[3u * src + 2u]) * wv;
    }
    let wt = u.fv[0].xyz;
    if (accumulate == 1u) {
        acc = vec3<f32>(s2[3u * gid], s2[3u * gid + 1u], s2[3u * gid + 2u]) + acc * wt;
    } else if (accumulate == 2u) {
        acc = acc * wt;
    }
    let xv = vec3<f32>(s3[3u * gid], s3[3u * gid + 1u], s3[3u * gid + 2u]);
    acc = u.fv[1].xyz * xv + u.fv[2].xyz * acc;
    dst0[3u * gid] = acc.x;
    dst0[3u * gid + 1u] = acc.y;
    dst0[3u * gid + 2u] = acc.z;
}

// `s0`: img (distinct from `dst0`!), `s1`: accin, `dst0`: out
// iv[0..4]: (H, W, accumulate, axis), iv[4..8]: (act0, act1, act2, use_dekker)
// fv[0..6]: coef[0..24], fv[6]: wt
@compute @workgroup_size(256, 1, 1)
fn spk_iir_df_acc(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let t = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    let accumulate = ui(2u);
    let axis = ui(3u);
    var threads = h * 3u;
    if (axis == 0u) {
        threads = w * 3u;
    }
    if (t >= threads) {
        return;
    }
    let c = t % 3u;
    let k = t / 3u;
    var n = w;
    var stride = 3u;
    var base = k * w * 3u + c;
    if (axis == 0u) {
        n = h;
        stride = w * 3u;
        base = k * 3u + c;
    }
    let act = ui(4u + c);
    let use_dekker = ui(7u);
    let wt_c = u.fv[6][c];
    if (act == 0u) {
        for (var i = 0u; i < n; i += 1u) {
            let idx = base + i * stride;
            let src_v = s0[idx];
            if (accumulate == 1u) {
                dst0[idx] = s1[idx] + wt_c * src_v;
            } else if (accumulate == 2u) {
                dst0[idx] = wt_c * src_v;
            } else {
                dst0[idx] = src_v;
            }
        }
        return;
    }
    let cbase = 8u * c;
    let b0 = Df(uf(cbase + 0u), uf(cbase + 1u));
    let b1 = Df(uf(cbase + 2u), uf(cbase + 3u));
    let b2 = Df(uf(cbase + 4u), uf(cbase + 5u));
    let b3 = Df(uf(cbase + 6u), uf(cbase + 7u));

    let x0 = s0[base];
    var w1 = Df(x0, 0.0);
    var w2 = w1;
    var w3 = w1;
    for (var i = 0u; i < n; i += 1u) {
        var v = df_mul_f_mode(b0, s0[base + i * stride], use_dekker);
        v = df_add(v, df_mul_mode(b1, w1, use_dekker));
        v = df_add(v, df_mul_mode(b2, w2, use_dekker));
        v = df_add(v, df_mul_mode(b3, w3, use_dekker));
        dst0[base + i * stride] = v.hi;
        w3 = w2;
        w2 = w1;
        w1 = v;
    }
    let xn = dst0[base + (n - 1u) * stride];
    var y1 = Df(xn, 0.0);
    var y2 = y1;
    var y3 = y1;
    for (var ii = i32(n) - 1; ii >= 0; ii -= 1) {
        let idx = base + u32(ii) * stride;
        var v = df_mul_f_mode(b0, dst0[idx], use_dekker);
        v = df_add(v, df_mul_mode(b1, y1, use_dekker));
        v = df_add(v, df_mul_mode(b2, y2, use_dekker));
        v = df_add(v, df_mul_mode(b3, y3, use_dekker));
        if (accumulate == 1u) {
            dst0[idx] = s1[idx] + wt_c * v.hi;
        } else if (accumulate == 2u) {
            dst0[idx] = wt_c * v.hi;
        } else {
            dst0[idx] = v.hi;
        }
        y3 = y2;
        y2 = y1;
        y1 = v;
    }
}

// `s0`: img (distinct from `dst0`!), `s1`: accin, `s2`: xin, `dst0`: out
// iv[0..4]: (H, W, accumulate, axis), iv[4..8]: (act0, act1, act2, use_dekker)
// fv[0..6]: coef[0..24], fv[6]: wt, fv[7]: a, fv[8]: b
@compute @workgroup_size(256, 1, 1)
fn spk_iir_df_fin(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let t = flat_gid(gid3, nwgs);
    let h = ui(0u);
    let w = ui(1u);
    let accumulate = ui(2u);
    let axis = ui(3u);
    var threads = h * 3u;
    if (axis == 0u) {
        threads = w * 3u;
    }
    if (t >= threads) {
        return;
    }
    let c = t % 3u;
    let k = t / 3u;
    var n = w;
    var stride = 3u;
    var base = k * w * 3u + c;
    if (axis == 0u) {
        n = h;
        stride = w * 3u;
        base = k * 3u + c;
    }
    let act = ui(4u + c);
    let use_dekker = ui(7u);
    let wt_c = u.fv[6][c];
    let a_c = u.fv[7][c];
    let b_c = u.fv[8][c];
    if (act == 0u) {
        for (var i = 0u; i < n; i += 1u) {
            let idx = base + i * stride;
            let src_v = s0[idx];
            var m: f32;
            if (accumulate == 1u) {
                m = s1[idx] + wt_c * src_v;
            } else if (accumulate == 2u) {
                m = wt_c * src_v;
            } else {
                m = src_v;
            }
            dst0[idx] = a_c * s2[idx] + b_c * m;
        }
        return;
    }
    let cbase = 8u * c;
    let b0 = Df(uf(cbase + 0u), uf(cbase + 1u));
    let b1 = Df(uf(cbase + 2u), uf(cbase + 3u));
    let b2 = Df(uf(cbase + 4u), uf(cbase + 5u));
    let b3 = Df(uf(cbase + 6u), uf(cbase + 7u));

    let x0 = s0[base];
    var w1 = Df(x0, 0.0);
    var w2 = w1;
    var w3 = w1;
    for (var i = 0u; i < n; i += 1u) {
        var v = df_mul_f_mode(b0, s0[base + i * stride], use_dekker);
        v = df_add(v, df_mul_mode(b1, w1, use_dekker));
        v = df_add(v, df_mul_mode(b2, w2, use_dekker));
        v = df_add(v, df_mul_mode(b3, w3, use_dekker));
        dst0[base + i * stride] = v.hi;
        w3 = w2;
        w2 = w1;
        w1 = v;
    }
    let xn = dst0[base + (n - 1u) * stride];
    var y1 = Df(xn, 0.0);
    var y2 = y1;
    var y3 = y1;
    for (var ii = i32(n) - 1; ii >= 0; ii -= 1) {
        let idx = base + u32(ii) * stride;
        var v = df_mul_f_mode(b0, dst0[idx], use_dekker);
        v = df_add(v, df_mul_mode(b1, y1, use_dekker));
        v = df_add(v, df_mul_mode(b2, y2, use_dekker));
        v = df_add(v, df_mul_mode(b3, y3, use_dekker));
        var m: f32;
        if (accumulate == 1u) {
            m = s1[idx] + wt_c * v.hi;
        } else if (accumulate == 2u) {
            m = wt_c * v.hi;
        } else {
            m = v.hi;
        }
        dst0[idx] = a_c * s2[idx] + b_c * m;
        y3 = y2;
        y2 = y1;
        y1 = v;
    }
}
