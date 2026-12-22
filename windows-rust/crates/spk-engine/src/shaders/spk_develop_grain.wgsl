// spk_develop_grain.wgsl -- Guarded log10 exposure, H&D density curve interpolation,
// 3x3 DIR coupler inhibition field + pre-coupler finish, and Philox4x32-10 exact Poisson
// 3-sublayer / 1-layer dye-cloud grain + lognormal micro-structure clumping.
// Concatenated after `spk_common.wgsl`.

// `s0`: x, `dst0`: out; iv[0].x = elements; fv[0] = k[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_log10_guarded(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let v = max(s0[i] * u.fv[0][i % 3u], 0.0) + 1e-10;
    dst0[i] = spk_log10(v);
}

// `s0`: x, `s1`: packed `(xa, inv, y)`, `dst0`: out
// iv[0..5] = (K, pixels, xa_off, inv_off, y_off)
@compute @workgroup_size(256, 1, 1)
fn spk_curves(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let k_len = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let xa_off = ui(2u);
    let inv_off = ui(3u);
    let y_off = ui(4u);
    for (var c = 0u; c < 3u; c += 1u) {
        dst0[3u * i + c] = interp_channel_s1(xa_off, inv_off, y_off, k_len, c, s0[3u * i + c]);
    }
}

// Fused `spk_log10_guarded` + `spk_curves`:
// `s0`: x, `s1`: packed `(xa, inv, y)`, `dst0`: out_log, `dst1`: out_cmy
// iv[0..5] = (K, pixels, xa_off, inv_off, y_off); fv[0] = k[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_log_curves(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let k_len = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let xa_off = ui(2u);
    let inv_off = ui(3u);
    let y_off = ui(4u);
    for (var c = 0u; c < 3u; c += 1u) {
        let v = max(s0[3u * i + c] * u.fv[0][c], 0.0) + 1e-10;
        let l = spk_log10(v);
        dst0[3u * i + c] = l;
        dst1[3u * i + c] = interp_channel_s1(xa_off, inv_off, y_off, k_len, c, l);
    }
}

// DIR couplers pre-diffusion field:
// `s0`: cmy, `dst0`: corr
// iv[0..2] = (pixels, is_positive)
// fv[0..3] = m[0..3], m[3..6], m[6..9] (row-vector `c @ M`: `out[k] = c0*m[k] + c1*m[3+k] + c2*m[6+k]`)
// fv[3] = (dmax0, dmax1, dmax2, shift)
@compute @workgroup_size(256, 1, 1)
fn spk_couplers_correction(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    var c0 = s0[3u * i];
    var c1 = s0[3u * i + 1u];
    var c2 = s0[3u * i + 2u];
    if (ui(1u) != 0u) {
        c0 = u.fv[3].x - c0;
        c1 = u.fv[3].y - c1;
        c2 = u.fv[3].z - c2;
    }
    let sh = u.fv[3].w;
    c0 += sh * c0 * c0;
    c1 += sh * c1 * c1;
    c2 += sh * c2 * c2;
    dst0[3u * i] = c0 * u.fv[0].x + c1 * u.fv[1].x + c2 * u.fv[2].x;
    dst0[3u * i + 1u] = c0 * u.fv[0].y + c1 * u.fv[1].y + c2 * u.fv[2].y;
    dst0[3u * i + 2u] = c0 * u.fv[0].z + c1 * u.fv[1].z + c2 * u.fv[2].z;
}

// `s0`: log_raw, `s1`: packed coupler `(xa, inv, y)`, `s2`: corr, `dst0`: out
// iv[0..5] = (K, pixels, xa_off, inv_off, y_off)
@compute @workgroup_size(256, 1, 1)
fn spk_dir_finish(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let k_len = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let xa_off = ui(2u);
    let inv_off = ui(3u);
    let y_off = ui(4u);
    for (var c = 0u; c < 3u; c += 1u) {
        let q = 1.0 * s0[3u * i + c] + (-1.0) * s2[3u * i + c];
        dst0[3u * i + c] = interp_channel_s1(xa_off, inv_off, y_off, k_len, c, q);
    }
}

// Fused 3-sublayer grain:
// `s0`: cmy, `s1`: packed `(xa, inv, ylay)` where `ylay` has `(K, 9)` floats, `dst0`: out
// iv[0..7] = (K, pixels, positive, seed, xa_off, inv_off, ylay_off)
// iv[8..17] = streams[0..9]
// fv[0..9] = lp[0..36] (9 `vec4<f32>`s: `(dmin, dmax, n_particles, uniformity)` per `col = ch*3 + sl`)
@compute @workgroup_size(256, 1, 1)
fn spk_grain_layers(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let k_len = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let positive = ui(2u);
    let seed = ui(3u);
    let xa_off = ui(4u);
    let inv_off = ui(5u);
    let ylay_off = ui(6u);

    for (var ch = 0u; ch < 3u; ch += 1u) {
        var v = s0[3u * i + ch];
        if (positive != 0u) {
            v = -v;
        }
        let x0 = s1[xa_off + ch];
        let xn = s1[xa_off + (k_len - 1u) * 3u + ch];
        var low = 0u;
        var t = 0.0;
        var mode = 0;
        if (v <= x0) {
            mode = 0;
        } else if (v >= xn) {
            mode = 1;
        } else {
            let idx = search_right_s1(xa_off, 3u, ch, k_len, v);
            low = idx - 1u;
            t = (v - s1[xa_off + low * 3u + ch]) * s1[inv_off + low * 3u + ch];
            mode = 2;
        }
        var acc = 0.0;
        for (var sl = 0u; sl < 3u; sl += 1u) {
            let col = ch * 3u + sl;
            var d: f32;
            if (mode == 0) {
                d = s1[ylay_off + col];
            } else if (mode == 1) {
                d = s1[ylay_off + (k_len - 1u) * 9u + col];
            } else {
                let y0 = s1[ylay_off + low * 9u + col];
                let y1 = s1[ylay_off + (low + 1u) * 9u + col];
                d = y0 + t * (y1 - y0);
            }
            let p4 = u.fv[col];
            d += p4.x;
            var rng = rng_init(i, ui(8u + col), seed);
            acc += layer_draw(&rng, d, p4.y, p4.z, p4.w);
        }
        dst0[3u * i + ch] = acc;
    }
}

// Single sublayer grain (when dye-cloud blur > 0.4 px):
// iv[0..8] = (K, pixels, positive, seed, xa_off, inv_off, ylay_off, sl)
// iv[8..17] = streams[0..9], fv[0..9] = lp[0..36]
@compute @workgroup_size(256, 1, 1)
fn spk_grain_layer_one(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let k_len = ui(0u);
    let pixels = ui(1u);
    if (i >= pixels) {
        return;
    }
    let positive = ui(2u);
    let seed = ui(3u);
    let xa_off = ui(4u);
    let inv_off = ui(5u);
    let ylay_off = ui(6u);
    let sl = ui(7u);

    for (var ch = 0u; ch < 3u; ch += 1u) {
        var v = s0[3u * i + ch];
        if (positive != 0u) {
            v = -v;
        }
        let x0 = s1[xa_off + ch];
        let xn = s1[xa_off + (k_len - 1u) * 3u + ch];
        var low = 0u;
        var t = 0.0;
        var mode = 0;
        if (v <= x0) {
            mode = 0;
        } else if (v >= xn) {
            mode = 1;
        } else {
            let idx = search_right_s1(xa_off, 3u, ch, k_len, v);
            low = idx - 1u;
            t = (v - s1[xa_off + low * 3u + ch]) * s1[inv_off + low * 3u + ch];
            mode = 2;
        }
        let col = ch * 3u + sl;
        var d: f32;
        if (mode == 0) {
            d = s1[ylay_off + col];
        } else if (mode == 1) {
            d = s1[ylay_off + (k_len - 1u) * 9u + col];
        } else {
            let y0 = s1[ylay_off + low * 9u + col];
            let y1 = s1[ylay_off + (low + 1u) * 9u + col];
            d = y0 + t * (y1 - y0);
        }
        let p4 = u.fv[col];
        d += p4.x;
        var rng = rng_init(i, ui(8u + col), seed);
        dst0[3u * i + ch] = layer_draw(&rng, d, p4.y, p4.z, p4.w);
    }
}

// Simple 1-layer grain:
// `s0`: cmy, `dst0`: out
// iv[0..6] = (pixels, nsub, seed, stream0, stream1, stream2)
// fv[0..3] = lp[0..12] (3 `vec4<f32>`s)
@compute @workgroup_size(256, 1, 1)
fn spk_grain_simple(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let pixels = ui(0u);
    if (i >= pixels) {
        return;
    }
    let nsub = ui(1u);
    let seed = ui(2u);
    for (var ch = 0u; ch < 3u; ch += 1u) {
        let p4 = u.fv[ch];
        let d = s0[3u * i + ch] + p4.x;
        let base_stream = ui(3u + ch);
        var acc = 0.0;
        for (var sl = 0u; sl < nsub; sl += 1u) {
            var rng = rng_init(i, base_stream + sl * 10u, seed);
            acc += layer_draw(&rng, d, p4.y, p4.z, p4.w);
        }
        dst0[3u * i + ch] = acc;
    }
}

// Lognormal field:
// `dst0`: out; iv[0..4] = (pixels, seed, stream0, per_channel); fv[0] = (mean, std, 0, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_lognormal_field(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let seed = ui(1u);
    let stream0 = ui(2u);
    let per_channel = ui(3u);
    let m = u.fv[0].x;
    let s = u.fv[0].y;
    let sig = sqrt(log(1.0 + (s * s) / (m * m)));
    let mu = log(m) - 0.5 * sig * sig;
    if (per_channel != 0u) {
        for (var ch = 0u; ch < 3u; ch += 1u) {
            var rng = rng_init(i, stream0 + ch, seed);
            dst0[3u * i + ch] = exp(mu + sig * rng_normal(&rng));
        }
    } else {
        var rng = rng_init(i, stream0, seed);
        let v = exp(mu + sig * rng_normal(&rng));
        dst0[3u * i] = v;
        dst0[3u * i + 1u] = v;
        dst0[3u * i + 2u] = v;
    }
}
