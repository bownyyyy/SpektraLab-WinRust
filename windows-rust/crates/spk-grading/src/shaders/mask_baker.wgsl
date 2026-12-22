// `mask_baker.wgsl` — Canonical 16-bit mask plane baker (`MaskBaker.swift` + `MaskOverlay.swift`):
// GPU cubic-Hermite `0.1r` brush dabs, metric linear & radial gradients, found-mask bilinear resample,
// boolean fold (`Add` / `Subtract` / `Intersect`), separable Gaussian feather, `uint16` quantization,
// and Display P3 Rubylith (`M`) / sRGB grayscale Mask-Alone (`Alt+M`) viewport overlay.

struct BakeInfo {
    w: u32,
    h: u32,
    ax: f32,
    ay: f32,
};

struct LinearGradUniforms {
    w: u32,
    h: u32,
    invert: u32,
    _pad: u32,
    ax: f32,
    ay: f32,
    _pad0: f32,
    _pad1: f32,
    ab: vec4<f32>,             // start_x * ax, start_y * ay, end_x * ax, end_y * ay
};

struct RadialGradUniforms {
    w: u32,
    h: u32,
    invert: u32,
    _pad: u32,
    ax: f32,
    ay: f32,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    cos_a: f32,
    sin_a: f32,
    feather: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

struct BrushBatchUniforms {
    plane_w: u32,
    plane_h: u32,
    bbox_x0: u32,
    bbox_y0: u32,
    bbox_w: u32,
    bbox_h: u32,
    dab_count: u32,
    erase: u32,
    kx: f32,
    ky: f32,
    radius_px: f32,
    hardness: f32,
    alpha0: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

struct FoundMaskUniforms {
    plane_w: u32,
    plane_h: u32,
    src_w: u32,
    src_h: u32,
    invert: u32,
    _p0: u32,
    _p1: u32,
    _p2: u32,
};

struct FoldUniforms {
    count: u32,
    op: u32,                   // 0 = Add, 1 = Subtract, 2 = Intersect
    family: u32,               // 0 = products, 1 = maxMin
    part_invert: u32,
};

struct FeatherUniforms {
    w: u32,
    h: u32,
    vertical: u32,
    radius: u32,
    sigma: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

struct QuantizeUniforms {
    total_pixels: u32,
    layer_invert: u32,
    _p0: u32,
    _p1: u32,
};

struct OverlayUniforms {
    out_w: u32,
    out_h: u32,
    plane_w: u32,
    plane_h: u32,
    mode: u32,                 // 0 = Rubylith (`M`), 1 = Mask Alone (`Alt+M`)
    _p0: u32,
    _p1: u32,
    _p2: u32,
    m0: vec4<f32>,             // view uv -> S 3x3 row 0
    m1: vec4<f32>,             // view uv -> S 3x3 row 1
    m2: vec4<f32>,             // view uv -> S 3x3 row 2
    rubylith_p3_alpha: vec4<f32>, // xyz = Display P3 red, w = 0.5
};

fn s01(t: f32) -> f32 {
    return t * t * (3.0 - 2.0 * t);
}

// `smoothstep(e0, e1, x)` where equal edges evaluate as an exact step branch (`MaskBaker.swift:405`).
fn smooth_edges(e0: f32, e1: f32, x: f32) -> f32 {
    if (e0 == e1) {
        return select(1.0, 0.0, x < e0);
    }
    return s01(clamp((x - e0) / (e1 - e0), 0.0, 1.0));
}

fn metric_at(gx: u32, gy: u32, w: u32, h: u32, ax: f32, ay: f32) -> vec2<f32> {
    return vec2<f32>(
        (f32(gx) + 0.5) / f32(w) * ax,
        (f32(gy) + 0.5) / f32(h) * ay
    );
}

// ============================================================================
// 1. Linear Gradient (`mask_linear_grad`)
// ============================================================================
@group(0) @binding(0) var<storage, read_write> part_cov: array<f32>;
@group(0) @binding(1) var<uniform> u_lin: LinearGradUniforms;

@compute @workgroup_size(16, 16, 1)
fn mask_linear_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_lin.w || gid.y >= u_lin.h) {
        return;
    }
    let p = metric_at(gid.x, gid.y, u_lin.w, u_lin.h, u_lin.ax, u_lin.ay);
    let a = u_lin.ab.xy;
    let d = u_lin.ab.zw - a;
    let l2 = dot(d, d);
    var v = 0.0;
    if (l2 > 0.0) {
        v = 1.0 - s01(clamp(dot(p - a, d) / l2, 0.0, 1.0));
    }
    if (u_lin.invert != 0u) {
        v = 1.0 - v;
    }
    part_cov[gid.y * u_lin.w + gid.x] = v;
}

// ============================================================================
// 2. Radial Gradient (`mask_radial_grad`)
// ============================================================================
@group(0) @binding(2) var<uniform> u_rad: RadialGradUniforms;

@compute @workgroup_size(16, 16, 1)
fn mask_radial_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_rad.w || gid.y >= u_rad.h) {
        return;
    }
    let q = metric_at(gid.x, gid.y, u_rad.w, u_rad.h, u_rad.ax, u_rad.ay) - vec2<f32>(u_rad.cx, u_rad.cy);
    let u = q.x * u_rad.cos_a + q.y * u_rad.sin_a;
    let v_rot = -q.x * u_rad.sin_a + q.y * u_rad.cos_a;
    let d = length(vec2<f32>(u / max(u_rad.rx, 1e-9), v_rot / max(u_rad.ry, 1e-9)));
    var v = 1.0 - smooth_edges(1.0 - clamp(u_rad.feather, 0.0, 1.0), 1.0, d);
    if (u_rad.invert != 0u) {
        v = 1.0 - v;
    }
    part_cov[gid.y * u_rad.w + gid.x] = v;
}

// ============================================================================
// 3. Brush Dabs (`mask_brush_dabs`, exact sequential `0.1r` cubic Hermite blend)
// ============================================================================
@group(0) @binding(3) var<uniform> u_brush: BrushBatchUniforms;
@group(0) @binding(4) var<storage, read> dab_centres: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn mask_brush_dabs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_brush.bbox_w || gid.y >= u_brush.bbox_h) {
        return;
    }
    let px = u_brush.bbox_x0 + gid.x;
    let py = u_brush.bbox_y0 + gid.y;
    if (px >= u_brush.plane_w || py >= u_brush.plane_h) {
        return;
    }
    let idx = py * u_brush.plane_w + px;
    let pos = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let r = max(u_brush.radius_px, 1e-5);
    let r_lim = r + 0.5;
    let scale = vec2<f32>(u_brush.kx, u_brush.ky);

    var v = clamp(part_cov[idx], 0.0, 1.0);
    let n = u_brush.dab_count;
    let erasing = u_brush.erase != 0u;
    for (var i = 0u; i < n; i += 1u) {
        let c = dab_centres[i] * scale;
        let diff = pos - c;
        if (abs(diff.x) > r_lim || abs(diff.y) > r_lim) {
            continue;
        }
        let rho = length(diff) / r;
        if (rho >= 1.0 && u_brush.hardness < 1.0) {
            continue;
        }
        let a = u_brush.alpha0 * (1.0 - smooth_edges(u_brush.hardness, 1.0, rho));
        if (a <= 0.0) {
            continue;
        }
        if (erasing) {
            v = v * (1.0 - a);
        } else {
            v = v + a * (1.0 - v);
        }
    }
    part_cov[idx] = clamp(v, 0.0, 1.0);
}

// ============================================================================
// 4. Found Mask Bilinear Resample (`mask_found`)
// ============================================================================
@group(0) @binding(5) var<uniform> u_found: FoundMaskUniforms;
@group(0) @binding(6) var<storage, read> found_u8_words: array<u32>;

fn read_found_u8(byte_idx: u32) -> f32 {
    let word = found_u8_words[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

@compute @workgroup_size(16, 16, 1)
fn mask_found(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_found.plane_w || gid.y >= u_found.plane_h) {
        return;
    }
    let pw = f32(u_found.src_w);
    let ph = f32(u_found.src_h);
    let s = (f32(gid.x) + 0.5) / f32(u_found.plane_w);
    let t = (f32(gid.y) + 0.5) / f32(u_found.plane_h);
    let x = clamp(s * pw - 0.5, 0.0, pw - 1.0);
    let y = clamp(t * ph - 0.5, 0.0, ph - 1.0);
    let x0f = floor(x);
    let y0f = floor(y);
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = u32(x0f);
    let y0 = u32(y0f);
    let x1 = min(x0 + 1u, u_found.src_w - 1u);
    let y1 = min(y0 + 1u, u_found.src_h - 1u);
    let a = read_found_u8(y0 * u_found.src_w + x0);
    let b = read_found_u8(y0 * u_found.src_w + x1);
    let c = read_found_u8(y1 * u_found.src_w + x0);
    let d = read_found_u8(y1 * u_found.src_w + x1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    var v = (top + (bot - top) * ty) * (1.0 / 255.0);
    if (u_found.invert != 0u) {
        v = 1.0 - v;
    }
    part_cov[gid.y * u_found.plane_w + gid.x] = v;
}

// ============================================================================
// 5. Boolean Fold (`mask_boolean_fold`)
// ============================================================================
@group(0) @binding(7) var<storage, read_write> accum_m: array<f32>;
@group(0) @binding(8) var<uniform> u_fold: FoldUniforms;

@compute @workgroup_size(256, 1, 1)
fn mask_boolean_fold(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_fold.count) {
        return;
    }
    let a = accum_m[i];
    var k = clamp(part_cov[i], 0.0, 1.0);
    if (u_fold.part_invert != 0u) {
        k = 1.0 - k;
    }
    var v: f32;
    if (u_fold.family == 0u) {
        if (u_fold.op == 0u) {
            v = a + k - a * k;
        } else if (u_fold.op == 1u) {
            v = a * (1.0 - k);
        } else {
            v = a * k;
        }
    } else {
        if (u_fold.op == 0u) {
            v = max(a, k);
        } else if (u_fold.op == 1u) {
            v = max(a - k, 0.0);
        } else {
            v = min(a, k);
        }
    }
    accum_m[i] = clamp(v, 0.0, 1.0);
}

// ============================================================================
// 6. Separable 1D Metric Gaussian Feather (`mask_gaussian_feather_1d`)
// ============================================================================
@group(0) @binding(9) var<storage, read> blur_src: array<f32>;
@group(0) @binding(10) var<storage, read_write> blur_dst: array<f32>;
@group(0) @binding(11) var<uniform> u_feather: FeatherUniforms;

@compute @workgroup_size(16, 16, 1)
fn mask_gaussian_feather_1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_feather.w || gid.y >= u_feather.h) {
        return;
    }
    let r = i32(u_feather.radius);
    let k = -0.5 / max(u_feather.sigma * u_feather.sigma, 1e-8);
    var sum = 0.0;
    var wsum = 0.0;
    let w_i = i32(u_feather.w);
    let h_i = i32(u_feather.h);
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    for (var o = -r; o <= r; o += 1) {
        let w = exp(k * f32(o * o));
        var x = gx;
        var y = gy;
        if (u_feather.vertical == 0u) {
            x = clamp(gx + o, 0, w_i - 1);
        } else {
            y = clamp(gy + o, 0, h_i - 1);
        }
        sum += w * blur_src[u32(y) * u_feather.w + u32(x)];
        wsum += w;
    }
    blur_dst[gid.y * u_feather.w + gid.x] = sum / max(wsum, 1e-12);
}

// ============================================================================
// 7. Layer Invert + 16-bit Quantize (`mask_quantize_u16`)
// ============================================================================
@group(0) @binding(12) var<storage, read_write> out_packed_u16: array<u32>;
@group(0) @binding(13) var<uniform> u_quant: QuantizeUniforms;

@compute @workgroup_size(256, 1, 1)
fn mask_quantize_u16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let i0 = word_idx * 2u;
    if (i0 >= u_quant.total_pixels) {
        return;
    }
    var v0 = clamp(accum_m[i0], 0.0, 1.0);
    if (u_quant.layer_invert != 0u) {
        v0 = 1.0 - v0;
    }
    let q0 = u32(round(v0 * 65535.0)) & 0xFFFFu;

    var q1: u32 = 0u;
    let i1 = i0 + 1u;
    if (i1 < u_quant.total_pixels) {
        var v1 = clamp(accum_m[i1], 0.0, 1.0);
        if (u_quant.layer_invert != 0u) {
            v1 = 1.0 - v1;
        }
        q1 = u32(round(v1 * 65535.0)) & 0xFFFFu;
    }
    out_packed_u16[word_idx] = q0 | (q1 << 16u);
}

// ============================================================================
// 8. Rubylith (`M`) & Mask-Alone (`Alt+M`) Overlay (`mask_overlay_rubylith`)
// ============================================================================
@group(1) @binding(0) var overlay_base_tex: texture_2d<f32>;
@group(1) @binding(1) var<storage, read> overlay_plane_u16: array<u32>;
@group(1) @binding(2) var<uniform> u_ov: OverlayUniforms;
@group(1) @binding(3) var overlay_out_tex: texture_storage_2d<rgba16float, write>;

fn read_ov_u16(idx: u32) -> f32 {
    let w = overlay_plane_u16[idx >> 1u];
    let s = (idx & 1u) * 16u;
    return f32((w >> s) & 0xFFFFu);
}

fn sample_ov_plane(s: f32, t: f32) -> f32 {
    if (!(s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)) {
        return 0.0;
    }
    let pw = f32(u_ov.plane_w);
    let ph = f32(u_ov.plane_h);
    let x = clamp(s * pw - 0.5, 0.0, pw - 1.0);
    let y = clamp(t * ph - 0.5, 0.0, ph - 1.0);
    let x0f = floor(x);
    let y0f = floor(y);
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = u32(x0f);
    let y0 = u32(y0f);
    let x1 = min(x0 + 1u, u_ov.plane_w - 1u);
    let y1 = min(y0 + 1u, u_ov.plane_h - 1u);
    let a = read_ov_u16(y0 * u_ov.plane_w + x0);
    let b = read_ov_u16(y0 * u_ov.plane_w + x1);
    let c = read_ov_u16(y1 * u_ov.plane_w + x0);
    let d = read_ov_u16(y1 * u_ov.plane_w + x1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return (top + (bot - top) * ty) * (1.0 / 65535.0);
}

fn srgb_encode_1(v: f32) -> f32 {
    if (v <= 0.0) { return 0.0; }
    if (v <= 0.0031308) { return 12.92 * v; }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(16, 16, 1)
fn mask_overlay_rubylith(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_ov.out_w || gid.y >= u_ov.out_h) {
        return;
    }
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(u_ov.out_w), f32(u_ov.out_h));
    var s = u_ov.m0.x * uv.x + u_ov.m0.y * uv.y + u_ov.m0.z;
    var t = u_ov.m1.x * uv.x + u_ov.m1.y * uv.y + u_ov.m1.z;
    let w = u_ov.m2.x * uv.x + u_ov.m2.y * uv.y + u_ov.m2.z;
    if (w != 1.0 && abs(w) > 1e-12) {
        s /= w;
        t /= w;
    }
    let m = clamp(sample_ov_plane(s, t), 0.0, 1.0);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (u_ov.mode == 1u) {
        let g = srgb_encode_1(m);
        textureStore(overlay_out_tex, coord, vec4<f32>(g, g, g, 1.0));
        return;
    }
    let base = textureLoad(overlay_base_tex, coord, 0).rgb;
    let alpha = u_ov.rubylith_p3_alpha.w * m;
    let out_rgb = mix(base, u_ov.rubylith_p3_alpha.xyz, alpha);
    textureStore(overlay_out_tex, coord, vec4<f32>(out_rgb, 1.0));
}
