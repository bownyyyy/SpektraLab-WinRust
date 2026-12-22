// `mask_live.wgsl` — Low-latency GPU live brush dab accumulator & rubylith/mask-alone compositor
// (`MaskLive.swift` parity: incremental `0.1r` dabs evaluated bilinearly over the 4 canonical-plane
// texel centres around `proj(px_to_s, pos)`, view-space Gaussian feather, and live boolean fold).

struct LiveStrokeUniforms {
    px_to_s_r0: vec4<f32>,
    px_to_s_r1: vec4<f32>,
    px_to_s_r2: vec4<f32>,
    view_w: u32,
    view_h: u32,
    plane_w: u32,
    plane_h: u32,
    bbox_x0: u32,
    bbox_y0: u32,
    bbox_w: u32,
    bbox_h: u32,
    dab_count: u32,
    op: u32,                   // 0: m + c - m*c, 1: m*(1-c), 2: m*c, 3: 1 - (1-m)*c
    alone: u32,                // 0: Rubylith over base, 1: Mask Alone grayscale
    has_plane: u32,
    kx: f32,
    ky: f32,
    radius_texels: f32,
    hardness: f32,
    alpha0: f32,
    feather_sigma_px: f32,
    feather_radius: u32,
    feather_vertical: u32,
    rubylith_p3_alpha: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u_live: LiveStrokeUniforms;
@group(0) @binding(1) var<storage, read> live_dabs: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> live_coverage: array<f32>;
@group(0) @binding(3) var<storage, read> pre_stroke_plane_u16: array<u32>;
@group(0) @binding(4) var base_view_tex: texture_2d<f32>;
@group(0) @binding(5) var live_out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var<storage, read_write> live_blur_scratch: array<f32>;

fn s01(t: f32) -> f32 {
    return t * t * (3.0 - 2.0 * t);
}

fn smooth_edges(e0: f32, e1: f32, x: f32) -> f32 {
    if (e0 == e1) {
        return select(1.0, 0.0, x < e0);
    }
    return s01(clamp((x - e0) / (e1 - e0), 0.0, 1.0));
}

fn proj_px_to_s(pos_px: vec2<f32>) -> vec2<f32> {
    let x = u_live.px_to_s_r0.x * pos_px.x + u_live.px_to_s_r0.y * pos_px.y + u_live.px_to_s_r0.z;
    let y = u_live.px_to_s_r1.x * pos_px.x + u_live.px_to_s_r1.y * pos_px.y + u_live.px_to_s_r1.z;
    let w = u_live.px_to_s_r2.x * pos_px.x + u_live.px_to_s_r2.y * pos_px.y + u_live.px_to_s_r2.z;
    if (abs(w) > 1e-12 && w != 1.0) {
        return vec2<f32>(x / w, y / w);
    }
    return vec2<f32>(x, y);
}

fn read_plane_u16(idx: u32) -> f32 {
    let word = pre_stroke_plane_u16[idx >> 1u];
    let shift = (idx & 1u) * 16u;
    return f32((word >> shift) & 0xFFFFu);
}

fn plane_at_s(s: vec2<f32>) -> f32 {
    let pw = f32(u_live.plane_w);
    let ph = f32(u_live.plane_h);
    let u = s * vec2<f32>(pw, ph) - vec2<f32>(0.5);
    let i0 = floor(u);
    let fr = u - i0;
    var a = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
    for (var k = 0; k < 4; k += 1) {
        let ix = i0.x + f32(k & 1);
        let iy = i0.y + f32(k >> 1);
        if (ix < 0.0 || iy < 0.0 || ix >= pw || iy >= ph) {
            a[k] = 0.0;
        } else {
            a[k] = read_plane_u16(u32(iy) * u_live.plane_w + u32(ix)) * (1.0 / 65535.0);
        }
    }
    return mix(mix(a[0], a[1], fr.x), mix(a[2], a[3], fr.x), fr.y);
}

// Incremental live brush dab evaluation (`MaskLive.swift:498-511`)
@compute @workgroup_size(16, 16, 1)
fn live_brush_dab(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_live.bbox_w || gid.y >= u_live.bbox_h) {
        return;
    }
    let px = u_live.bbox_x0 + gid.x;
    let py = u_live.bbox_y0 + gid.y;
    if (px >= u_live.view_w || py >= u_live.view_h) {
        return;
    }
    let idx = py * u_live.view_w + px;
    let pos_px = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);
    let s = proj_px_to_s(pos_px);
    let pw = f32(u_live.plane_w);
    let ph = f32(u_live.plane_h);
    let u = s * vec2<f32>(pw, ph) - vec2<f32>(0.5);
    let i0 = floor(u);
    let fr = u - i0;
    let r = max(u_live.radius_texels, 1e-5);
    let r_reach = r + 2.0;
    let scale = vec2<f32>(u_live.kx, u_live.ky);

    var cov = clamp(live_coverage[idx], 0.0, 1.0);
    let n = u_live.dab_count;
    for (var d = 0u; d < n; d += 1u) {
        let centre = live_dabs[d] * scale;
        let approx = (i0 + vec2<f32>(0.5)) - centre;
        if (abs(approx.x) > r_reach || abs(approx.y) > r_reach) {
            continue;
        }
        var taps = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
        for (var k = 0; k < 4; k += 1) {
            let ip = i0 + vec2<f32>(f32(k & 1), f32(k >> 1));
            if (ip.x < 0.0 || ip.y < 0.0 || ip.x >= pw || ip.y >= ph) {
                taps[k] = 0.0;
            } else {
                let rho = distance(ip + vec2<f32>(0.5), centre) / r;
                taps[k] = u_live.alpha0 * (1.0 - smooth_edges(u_live.hardness, 1.0, rho));
            }
        }
        let dab_v = mix(mix(taps[0], taps[1], fr.x), mix(taps[2], taps[3], fr.x), fr.y);
        cov = cov + dab_v * (1.0 - cov);
    }
    live_coverage[idx] = clamp(cov, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn live_feather_1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_live.view_w || gid.y >= u_live.view_h) {
        return;
    }
    let r = i32(u_live.feather_radius);
    let k = -0.5 / max(u_live.feather_sigma_px * u_live.feather_sigma_px, 1e-8);
    let w_i = i32(u_live.view_w);
    let h_i = i32(u_live.view_h);
    let gx = i32(gid.x);
    let gy = i32(gid.y);
    var sum = 0.0;
    var wsum = 0.0;
    for (var o = -r; o <= r; o += 1) {
        let w = exp(k * f32(o * o));
        if (u_live.feather_vertical == 0u) {
            let x = clamp(gx + o, 0, w_i - 1);
            sum += w * live_coverage[u32(gy) * u_live.view_w + u32(x)];
        } else {
            let y = clamp(gy + o, 0, h_i - 1);
            sum += w * live_blur_scratch[u32(y) * u_live.view_w + u32(gx)];
        }
        wsum += w;
    }
    let val = sum / max(wsum, 1e-12);
    let idx = gid.y * u_live.view_w + gid.x;
    if (u_live.feather_vertical == 0u) {
        live_blur_scratch[idx] = val;
    } else {
        live_coverage[idx] = val;
    }
}

fn srgb_encode_live(v: f32) -> f32 {
    if (v <= 0.0) { return 0.0; }
    if (v <= 0.0031308) { return 12.92 * v; }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

@compute @workgroup_size(16, 16, 1)
fn live_compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_live.view_w || gid.y >= u_live.view_h) {
        return;
    }
    let pos_px = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let s = proj_px_to_s(pos_px);
    var m = 0.0;
    if (u_live.has_plane != 0u) {
        m = plane_at_s(s);
    }
    let c = clamp(live_coverage[gid.y * u_live.view_w + gid.x], 0.0, 1.0);
    var v: f32;
    if (u_live.op == 0u) {
        v = m + c - m * c;
    } else if (u_live.op == 1u) {
        v = m * (1.0 - c);
    } else if (u_live.op == 2u) {
        v = m * c;
    } else {
        v = 1.0 - (1.0 - m) * c;
    }
    if (!(s.x >= 0.0 && s.x <= 1.0 && s.y >= 0.0 && s.y <= 1.0)) {
        v = 0.0;
    }
    v = clamp(v, 0.0, 1.0);
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    if (u_live.alone != 0u) {
        let g = srgb_encode_live(v);
        textureStore(live_out_tex, coord, vec4<f32>(g, g, g, 1.0));
        return;
    }
    let base = textureLoad(base_view_tex, coord, 0).rgb;
    let alpha = u_live.rubylith_p3_alpha.w * v;
    let out_rgb = mix(base, u_live.rubylith_p3_alpha.xyz, alpha);
    textureStore(live_out_tex, coord, vec4<f32>(out_rgb, 1.0));
}
