// spk_geometry_ae.wgsl -- CCTF decode, tier resize, double-float crop/turn/rotate,
// strided auto-exposure meter sampling, workgroup max reduction, and pointwise linear ops.
// Concatenated after `spk_common.wgsl`.

// iv[0] = (elements, mode, 0, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_cctf_decode(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    dst0[i] = cctf_decode_mode(s0[i], ui(1u));
}

// iv[0] = (sh, sw, oh, ow)
@compute @workgroup_size(256, 1, 1)
fn spk_zoom_bilinear_mirror(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let sh = ui(0u);
    let sw = ui(1u);
    let oh = ui(2u);
    let ow = ui(3u);
    if (i >= oh * ow) {
        return;
    }
    let oy = i / ow;
    let ox = i % ow;
    let sy = sample_axis(oy, sh, oh);
    let sx = sample_axis(ox, sw, ow);
    for (var c = 0u; c < 3u; c += 1u) {
        let a = s0[3u * (u32(sy.i0) * sw + u32(sx.i0)) + c];
        let b = s0[3u * (u32(sy.i0) * sw + u32(sx.i1)) + c];
        let d = s0[3u * (u32(sy.i1) * sw + u32(sx.i0)) + c];
        let e = s0[3u * (u32(sy.i1) * sw + u32(sx.i1)) + c];
        let top = a + sx.t * (b - a);
        let bot = d + sx.t * (e - d);
        dst0[3u * i + c] = top + sy.t * (bot - top);
    }
}

// iv[0] = (sh, sw, oh, ow), iv[1] = (turns, flips, use_dekker, 0)
// fv[0..4] = g0..g3 (16 floats)
@compute @workgroup_size(256, 1, 1)
fn spk_geometry_resample_df(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let sh = ui(0u);
    let sw = ui(1u);
    let oh = ui(2u);
    let ow = ui(3u);
    if (i >= oh * ow) {
        return;
    }
    let oy = i / ow;
    let ox = i % ow;
    let src = spk_geometry_source_px(
        ox,
        oy,
        u.fv[0],
        u.fv[1],
        u.fv[2],
        u.fv[3],
        oh,
        ow,
        ui(4u),
        ui(5u),
        ui(6u),
    );
    let w1 = f32(sw) - 1.0;
    let h1 = f32(sh) - 1.0;
    var x0f: f32;
    var y0f: f32;
    var tx: f32;
    var ty: f32;
    if (src.fx.hi <= 0.0) {
        x0f = 0.0;
        tx = 0.0;
    } else if (src.fx.hi >= w1) {
        x0f = w1;
        tx = 0.0;
    } else {
        x0f = floor(src.fx.hi);
        tx = clamp((src.fx.hi - x0f) + src.fx.lo, 0.0, 1.0);
    }
    if (src.fy.hi <= 0.0) {
        y0f = 0.0;
        ty = 0.0;
    } else if (src.fy.hi >= h1) {
        y0f = h1;
        ty = 0.0;
    } else {
        y0f = floor(src.fy.hi);
        ty = clamp((src.fy.hi - y0f) + src.fy.lo, 0.0, 1.0);
    }
    let x0 = u32(x0f);
    let y0 = u32(y0f);
    let x1 = min(x0 + 1u, sw - 1u);
    let y1 = min(y0 + 1u, sh - 1u);
    for (var c = 0u; c < 3u; c += 1u) {
        let a = s0[3u * (y0 * sw + x0) + c];
        let b = s0[3u * (y0 * sw + x1) + c];
        let d = s0[3u * (y1 * sw + x0) + c];
        let e = s0[3u * (y1 * sw + x1) + c];
        let top = a * (1.0 - tx) + b * tx;
        let bot = d * (1.0 - tx) + e * tx;
        dst0[3u * i + c] = top * (1.0 - ty) + bot * ty;
    }
}

// iv[0] = (sw, oh, ow, step_px)
@compute @workgroup_size(256, 1, 1)
fn spk_stride_sample(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let sw = ui(0u);
    let oh = ui(1u);
    let ow = ui(2u);
    let step_px = ui(3u);
    if (i >= oh * ow) {
        return;
    }
    let oy = i / ow;
    let ox = i % ow;
    let src = (oy * step_px) * sw + (ox * step_px);
    for (var c = 0u; c < 3u; c += 1u) {
        dst0[3u * i + c] = s0[3u * src + c];
    }
}

var<workgroup> reduce_scratch: array<f32, 256>;

// iv[0] = (elements, grid_threads, 0, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_reduce_max(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(local_invocation_id) lid3: vec3<u32>,
    @builtin(workgroup_id) wg3: vec3<u32>,
) {
    let lid = lid3.x;
    let elements = ui(0u);
    let grid_threads = ui(1u);
    var best: f32 = -3.402823466e+38;
    var i = gid3.x;
    while (i < elements) {
        let v = s0[i];
        if (v > best) {
            best = v;
        }
        i += grid_threads;
    }
    reduce_scratch[lid] = best;
    workgroupBarrier();
    var stride = 128u;
    while (stride > 0u) {
        if (lid < stride) {
            let other = reduce_scratch[lid + stride];
            if (other > reduce_scratch[lid]) {
                reduce_scratch[lid] = other;
            }
        }
        workgroupBarrier();
        stride >>= 1u;
    }
    if (lid == 0u) {
        dst0[wg3.x] = reduce_scratch[0];
    }
}

// iv[0].x = elements; fv[0] = s, fv[1] = t
@compute @workgroup_size(256, 1, 1)
fn spk_affine3(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let c = i % 3u;
    dst0[i] = s0[i] * u.fv[0][c] + u.fv[1][c];
}

// iv[0].x = elements; fv[0] = a, fv[1] = b
@compute @workgroup_size(256, 1, 1)
fn spk_lincomb3(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let c = i % 3u;
    dst0[i] = u.fv[0][c] * s0[i] + u.fv[1][c] * s1[i];
}

// iv[0].x = elements
@compute @workgroup_size(256, 1, 1)
fn spk_mul(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    dst0[i] = s0[i] * s1[i];
}

// iv[0].x = pixels; fv[0..3] = m0, m1, m2 (transposed convention)
@compute @workgroup_size(256, 1, 1)
fn spk_matmul3(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let a = s0[3u * i];
    let b = s0[3u * i + 1u];
    let c = s0[3u * i + 2u];
    dst0[3u * i] = a * u.fv[0].x + b * u.fv[1].x + c * u.fv[2].x;
    dst0[3u * i + 1u] = a * u.fv[0].y + b * u.fv[1].y + c * u.fv[2].y;
    dst0[3u * i + 2u] = a * u.fv[0].z + b * u.fv[1].z + c * u.fv[2].z;
}
