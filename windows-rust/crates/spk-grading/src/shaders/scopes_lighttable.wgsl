// `scopes_lighttable.wgsl` — Atomic 256-bin SDR+HDR scopes (`histogram_256_sdr_hdr` + zebra clipping)
// and 1:1 WGSL port of `LightTableShaders.swift` (`lt_vertex`, `lt_pad`, `lt_strip`, `lt_shadow`,
// `lt_loupe_vertex`, `lt_loupe` with 3x magnification, `1 + 0.09*r^2` refraction, and `0.014*r^3` radial CA).

// ============================================================================
// Part A: `histogram_256_sdr_hdr` + Zebra Clipping Overlay
// ============================================================================

struct ScopeUniforms {
    width: u32,
    height: u32,
    stride: u32,
    hdr_linear_input: u32,     // 0 = encoded Display P3 [0..1], 1 = linear extended Display P3 (1.0 = SDR white)
    max_headroom_stops: f32,   // e.g. 4.0 stops -> maps log2(Y) in (0..max_headroom_stops] to HDR bins 0..255
    shadow_clip_thresh: f32,
    highlight_clip_thresh: f32,
    show_clipping: u32,
};

// `scope_bins` layout (1284 x u32):
//   [0..256]     : R (SDR 0..1)
//   [256..512]   : G (SDR 0..1)
//   [512..768]   : B (SDR 0..1)
//   [768..1024]  : Luma (SDR 0..1)
//   [1024..1280] : Extended HDR headroom stops (0..max_headroom_stops above SDR white)
//   [1280..1284] : [shadow_clipped_px, sdr_highlight_clipped_px, hdr_above_white_px, hdr_peak_clipped_px]
@group(0) @binding(0) var scope_src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u_scope: ScopeUniforms;
@group(0) @binding(2) var<storage, read_write> scope_bins: array<atomic<u32>, 1284>;

fn srgb_enc_scope(v: f32) -> f32 {
    let c = max(v, 0.0);
    if (c <= 0.0031308) {
        return 12.92 * c;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

var<workgroup> wg_scope_bins: array<atomic<u32>, 1284>;

@compute @workgroup_size(16, 16, 1)
fn histogram_256_sdr_hdr(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    for (var i = lid; i < 1284u; i = i + 256u) {
        atomicStore(&wg_scope_bins[i], 0u);
    }
    workgroupBarrier();

    let st = max(u_scope.stride, 1u);
    if (gid.x < u_scope.width && gid.y < u_scope.height && (gid.x % st) == 0u && (gid.y % st) == 0u) {
        let raw = textureLoad(scope_src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0).rgb;

        var sdr_rgb: vec3<f32>;
        var lin_y: f32;
        if (u_scope.hdr_linear_input != 0u) {
            sdr_rgb = vec3<f32>(
                srgb_enc_scope(clamp(raw.r, 0.0, 1.0)),
                srgb_enc_scope(clamp(raw.g, 0.0, 1.0)),
                srgb_enc_scope(clamp(raw.b, 0.0, 1.0))
            );
            lin_y = max(dot(max(raw, vec3<f32>(0.0)), vec3<f32>(0.2289746, 0.6917385, 0.0792869)), 0.0);
        } else {
            sdr_rgb = clamp(raw, vec3<f32>(0.0), vec3<f32>(1.0));
            lin_y = dot(sdr_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        }

        let sdr_luma = clamp(dot(sdr_rgb, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.0, 1.0);
        let br = min(u32(round(sdr_rgb.r * 255.0)), 255u);
        let bg = min(u32(round(sdr_rgb.g * 255.0)), 255u);
        let bb = min(u32(round(sdr_rgb.b * 255.0)), 255u);
        let bl = min(u32(round(sdr_luma * 255.0)), 255u);

        atomicAdd(&wg_scope_bins[br], 1u);
        atomicAdd(&wg_scope_bins[256u + bg], 1u);
        atomicAdd(&wg_scope_bins[512u + bb], 1u);
        atomicAdd(&wg_scope_bins[768u + bl], 1u);

        if (sdr_luma <= u_scope.shadow_clip_thresh) {
            atomicAdd(&wg_scope_bins[1280u], 1u);
        }
        let peak_ch = max(raw.r, max(raw.g, raw.b));
        if (u_scope.hdr_linear_input == 0u) {
            if (peak_ch >= u_scope.highlight_clip_thresh) {
                atomicAdd(&wg_scope_bins[1281u], 1u);
            }
        } else if (lin_y > 1.0) {
            atomicAdd(&wg_scope_bins[1282u], 1u);
            let stops = log2(lin_y);
            let max_stops = max(u_scope.max_headroom_stops, 0.25);
            let h_bin = u32(clamp(round((stops / max_stops) * 255.0), 0.0, 255.0));
            atomicAdd(&wg_scope_bins[1024u + h_bin], 1u);
            if (stops >= max_stops * 0.99) {
                atomicAdd(&wg_scope_bins[1283u], 1u);
            }
        }
    }

    workgroupBarrier();
    for (var i = lid; i < 1284u; i = i + 256u) {
        let v = atomicLoad(&wg_scope_bins[i]);
        if (v > 0u) {
            atomicAdd(&scope_bins[i], v);
        }
    }
}

// ============================================================================
// Part B: Light Table Render Shaders (`LightTableShaders.swift` 1:1 port)
// ============================================================================

struct LtQuad {
    place: vec4<f32>,          // (cx_mm, cy_mm, cos_theta, sin_theta)
    scale: vec4<f32>,          // (width_mm, height_mm, 0, 0)
    camera: vec4<f32>,         // (cam_cx_mm, cam_cy_mm, mm_to_ndc_x, mm_to_ndc_y)
};

struct LtVOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_quad: LtQuad;

@vertex
fn lt_vertex(@builtin(vertex_index) vid: u32) -> LtVOut {
    let cx = select(-0.5, 0.5, (vid & 1u) != 0u);
    let cy = select(-0.5, 0.5, (vid & 2u) != 0u);
    let corner = vec2<f32>(cx, cy);
    let l = corner * u_quad.scale.xy;
    let w = u_quad.place.xy + vec2<f32>(
        l.x * u_quad.place.z - l.y * u_quad.place.w,
        l.x * u_quad.place.w + l.y * u_quad.place.z
    );
    var o: LtVOut;
    o.position = vec4<f32>((w - u_quad.camera.xy) * u_quad.camera.zw, 0.0, 1.0);
    o.uv = corner + vec2<f32>(0.5);
    o.world = w;
    return o;
}

fn lt_hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + vec3<f32>(33.33));
    return fract((q.x + q.y) * q.z);
}

fn lt_vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    var f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    let a = mix(lt_hash(i), lt_hash(i + vec2<f32>(1.0, 0.0)), f.x);
    let b = mix(lt_hash(i + vec2<f32>(0.0, 1.0)), lt_hash(i + vec2<f32>(1.0, 1.0)), f.x);
    return mix(a, b, f.y);
}

fn gmod(x: f32, y: f32) -> f32 {
    return x - y * floor(x / y);
}

fn lt_pow3(x: vec3<f32>, p: f32) -> vec3<f32> {
    return vec3<f32>(
        select(0.0, pow(max(x.x, 0.0), p), x.x > 0.0),
        select(0.0, pow(max(x.y, 0.0), p), x.y > 0.0),
        select(0.0, pow(max(x.z, 0.0), p), x.z > 0.0)
    );
}

fn lt_lin(c: vec3<f32>) -> vec3<f32> {
    let hi = lt_pow3((c + vec3<f32>(0.055)) / 1.055, 2.4);
    let lo = c / 12.92;
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn lt_enc(c_in: vec3<f32>) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let hi = 1.055 * lt_pow3(c, 1.0 / 2.4) - vec3<f32>(0.055);
    let lo = c * 12.92;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn lt_p3(srgb: vec3<f32>) -> vec3<f32> {
    let l = lt_lin(srgb);
    let p = vec3<f32>(
        dot(l, vec3<f32>(0.8224621, 0.1775380, 0.0)),
        dot(l, vec3<f32>(0.0331941, 0.9668058, 0.0)),
        dot(l, vec3<f32>(0.0170827, 0.0723974, 0.9105199))
    );
    return lt_enc(p);
}

// ---------------------------------------------------------------- the pad (`lt_pad`)
struct LtPadUniforms {
    half_size: vec4<f32>,      // (half_w_mm, half_h_mm, dark_desk_mix, lamp_on)
    frame: vec4<f32>,          // (rim_width_mm, inner_r_mm, outer_r_mm, 0)
    box_arr: array<vec4<f32>, 99>,
    turn_arr: array<vec4<f32>, 99>,
    count: vec4<f32>,          // (film_count, 0, 0, 0)
    look: vec4<f32>,           // (export_mode, shadow_sigma, shadow_dy, shadow_alpha)
};

@group(1) @binding(0) var<uniform> u_pad: LtPadUniforms;
@group(1) @binding(1) var figures_tex: texture_2d<f32>;
@group(1) @binding(2) var lt_sampler: sampler;

fn lt_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn lt_box_normal(p: vec2<f32>, b: vec2<f32>, r: f32) -> vec2<f32> {
    let q = abs(p) - b + vec2<f32>(r);
    var g: vec2<f32>;
    if (q.x > 0.0 || q.y > 0.0) {
        g = normalize(max(q, vec2<f32>(0.0)) + vec2<f32>(1e-5));
    } else if (q.x > q.y) {
        g = vec2<f32>(1.0, 0.0);
    } else {
        g = vec2<f32>(0.0, 1.0);
    }
    return g * sign(p + vec2<f32>(1e-5));
}

fn erf2(x_in: vec2<f32>) -> vec2<f32> {
    let s = sign(x_in);
    let a = abs(x_in);
    var x = vec2<f32>(1.0) + (vec2<f32>(0.278393) + (vec2<f32>(0.230389) + 0.078108 * (a * a)) * a) * a;
    x = x * x;
    return s - s / (x * x);
}

fn box_shadow(p: vec2<f32>, b: vec2<f32>, sigma: f32) -> f32 {
    let inv = 1.0 / max(sigma * 1.4142136, 1e-4);
    let t = 0.5 * (erf2((p + b) * inv) - erf2((p - b) * inv));
    return t.x * t.y;
}

// Derivatives evaluated unconditionally at function entry to satisfy WGSL uniform control flow!
fn lt_ticks(t: f32, d: f32, len: f32) -> f32 {
    let fw = max(fwidth(t), 1e-4);
    let fd = max(fwidth(d), 1e-4);
    let n = floor(t + 0.5);
    if (n < 1.0 || n > len - 0.5 || d < 0.0) {
        return 0.0;
    }
    let cm = 1.0 - step(0.5, gmod(n, 10.0));
    let h5 = 1.0 - step(0.5, gmod(n, 5.0));
    let l = mix(mix(1.8, 2.8, h5), 4.2, cm);
    let hw = mix(0.075, 0.1, cm);
    return clamp((hw - abs(t - n)) / fw + 0.5, 0.0, 1.0) * clamp((l - d) / fd + 0.5, 0.0, 1.0);
}

fn lt_figures_sample(p: vec2<f32>, n: f32) -> f32 {
    let cell = vec2<f32>(5.7, 3.8);
    let c = p / cell;
    let k = vec2<f32>(1.0 / 6.0, 1.0 / 5.0);
    let dx = dpdx(c) * k;
    let dy = dpdy(c) * k;
    let uv = (vec2<f32>(gmod(n - 1.0, 6.0), floor((n - 1.0) / 6.0)) + clamp(c, vec2<f32>(0.0), vec2<f32>(1.0))) * k;
    let sampled = textureSampleGrad(figures_tex, lt_sampler, uv, dx, dy).r;
    if (p.x < 0.0 || p.y < 0.0 || p.x > cell.x || p.y > cell.y) {
        return 0.0;
    }
    return sampled;
}

@fragment
fn lt_pad(in: LtVOut) -> @location(0) vec4<f32> {
    let p = in.world;
    let u_half = u_pad.half_size.xy;
    let u_frame = u_pad.frame.xyz;
    let d_in = lt_box(p, u_half, u_frame.y);
    let d_out = lt_box(p, u_half + vec2<f32>(u_frame.x), u_frame.z);
    let px = max(fwidth(d_out), 1e-4);

    // Desk
    let t = clamp((p.y + u_half.y + 40.0) / (2.0 * u_half.y + 80.0), 0.0, 1.0);
    var col = mix(vec3<f32>(0.918, 0.918, 0.925), vec3<f32>(0.945, 0.945, 0.952), t);
    let d_s = lt_box(p - vec2<f32>(0.0, -2.4), u_half + vec2<f32>(u_frame.x), u_frame.z);
    col *= 1.0 - 0.13 * exp(-max(d_s, 0.0) / 7.0) - 0.14 * exp(-max(d_out, 0.0) / 0.45);
    let spill_strength = select(0.15, 1.0, u_pad.half_size.w > 0.5);
    let spill = vec3<f32>(1.0, 0.965, 0.9) * (0.1 * exp(-max(d_out, 0.0) / 5.0) + 0.035 * exp(-max(d_out, 0.0) / 18.0)) * spill_strength;
    col = mix(col, spill, u_pad.half_size.z);

    // Brushed aluminum rim
    let uu = clamp(-d_out / max(u_frame.x, 1e-4), 0.0, 1.0);
    let n = lt_box_normal(p, u_half + vec2<f32>(u_frame.x), u_frame.z);
    let facing = dot(n, vec2<f32>(-0.26, 0.966));
    var shade = 0.875 + 0.03 * facing;
    shade -= 0.13 * (1.0 - smoothstep(0.0, 0.18, uu)) * (0.75 - 0.25 * facing);
    let crest = (uu - 0.22) / 0.07;
    shade += 0.09 * exp(-(crest * crest)) * (0.55 + 0.45 * facing);
    let tg = vec2<f32>(-n.y, n.x);
    shade += (lt_vnoise(vec2<f32>(dot(p, tg) * 0.3, dot(p, n) * 26.0)) - 0.5) * 0.025;
    shade -= 0.2 * smoothstep(0.8, 0.95, uu) * (1.0 - smoothstep(0.95, 1.0, uu));
    var rim = vec3<f32>(shade) * vec3<f32>(0.985, 0.99, 1.0);
    rim = mix(rim, vec3<f32>(1.0, 0.985, 0.96), 0.5 * smoothstep(0.93, 1.0, uu));

    // Warm diffuser (dims smoothly when `lamp_on == 0`)
    let inset = max(-d_in, 0.0);
    let fall = smoothstep(0.0, 30.0, inset);
    let fall_pow = select(0.0, pow(fall, 0.7), fall > 0.0);
    let lum_on = mix(0.95, 1.0, fall_pow) * (1.0 - 0.05 * exp(-inset / 0.5));
    let lamp_gain = select(0.28, 1.0, u_pad.half_size.w > 0.5);
    var lit = mix(vec3<f32>(0.995, 0.975, 0.945), vec3<f32>(1.0, 0.997, 0.99), fall) * lum_on * lamp_gain;
    lit += (lt_vnoise(p * 4.0) - 0.5) * 0.014 + (lt_hash(in.position.xy) - 0.5) * 0.006;

    // Millimetre & centimetre scale along top & left edges, masked under every film
    let a = p.x + u_half.x;
    let b = u_half.y - p.y;
    var ink = max(lt_ticks(a, b, 2.0 * u_half.x), lt_ticks(b, a, 2.0 * u_half.y));
    let kt = floor(a / 10.0 + 0.5);
    let kl = floor(b / 10.0 + 0.5);
    let fig_top = lt_figures_sample(vec2<f32>(a - kt * 10.0 + 2.85, b - 4.35), kt);
    let fig_left = lt_figures_sample(vec2<f32>(a - 3.6, b - kl * 10.0 + 1.9), kl);
    if (kt >= 1.0 && kt * 10.0 < 2.0 * u_half.x - 2.0) {
        ink = max(ink, fig_top);
    }
    if (kl >= 1.0 && kl * 10.0 < 2.0 * u_half.y - 2.0) {
        ink = max(ink, fig_left);
    }

    let count = i32(u_pad.count.x);
    if (ink > 0.0) {
        for (var i = 0; i < 99; i += 1) {
            if (i >= count) {
                break;
            }
            let f = u_pad.box_arr[i];
            let r = u_pad.turn_arr[i];
            let d = p - f.xy;
            let q = abs(vec2<f32>(d.x * r.x + d.y * r.y, -d.x * r.y + d.y * r.x)) - f.zw;
            ink *= 1.0 - r.z * (1.0 - smoothstep(-0.5 * px, 0.5 * px, max(q.x, q.y)));
        }
    }
    lit = mix(lit, lit * vec3<f32>(0.33, 0.335, 0.35), 0.82 * ink);

    col = mix(col, rim, 1.0 - smoothstep(-px, px, d_out));
    col = mix(col, lit, 1.0 - smoothstep(-px, px, d_in));

    if (u_pad.look.x > 1.5) {
        return vec4<f32>(lt_p3(mix(vec3<f32>(1.0), vec3<f32>(0.33, 0.335, 0.35), 0.82 * ink)), 1.0);
    }
    if (u_pad.look.x > 0.5) {
        let cov = 1.0 - smoothstep(-px, px, d_out);
        let table = mix(rim, lit, 1.0 - smoothstep(-px, px, d_in));
        let e = u_half + vec2<f32>(u_frame.x);
        var sh = u_pad.look.w * box_shadow(p + vec2<f32>(0.0, u_pad.look.z), e, u_pad.look.y)
            + 0.22 * box_shadow(p + vec2<f32>(0.0, 0.3), e, 0.6);
        sh = clamp(sh, 0.0, 1.0) * (1.0 - cov);
        return vec4<f32>(lt_p3(table) * cov, cov + sh);
    }
    return vec4<f32>(lt_p3(col), 1.0);
}

// ---------------------------------------------------------------- film strip (`lt_strip`)
struct LtStripUniforms {
    size_quad: vec4<f32>,      // (film_w_mm, film_h_mm, quad_w_mm, quad_h_mm)
    sheen: vec4<f32>,          // (sheen_x_mm, sheen_y_mm, sheen_strength, mip_bias)
    misc: vec4<f32>,           // (presence_alpha, 0, 0, 0)
};

@group(1) @binding(0) var<uniform> u_strip: LtStripUniforms;
@group(1) @binding(1) var strip_tex: texture_2d<f32>;
@group(1) @binding(2) var strip_sampler: sampler;

@fragment
fn lt_strip(in: LtVOut) -> @location(0) vec4<f32> {
    let u_size = u_strip.size_quad.xy;
    let u_q = u_strip.size_quad.zw;
    let l = (in.uv - vec2<f32>(0.5)) * u_q;
    let q = abs(l) - 0.5 * u_size;
    let d = max(q.x, q.y);
    let px = max(fwidth(d), 1e-4);
    let cov = 1.0 - smoothstep(-0.5 * px, 0.5 * px, d);
    var uv = clamp(l / max(u_size, vec2<f32>(1e-4)) + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    uv.y = 1.0 - uv.y;
    let tr = textureSampleBias(strip_tex, strip_sampler, uv, u_strip.sheen.w).rgb;

    let sv = in.world - u_strip.sheen.xy;
    let broad = exp(-dot(sv, sv) / 2400.0);
    let r = vec2<f32>(0.906 * sv.x - 0.423 * sv.y, 0.423 * sv.x + 0.906 * sv.y);
    let streak = exp(-(r.y * r.y) / 36.0 - (r.x * r.x) / 4200.0);
    let gloss = u_strip.sheen.z * (0.5 * broad + 0.7 * streak) + 0.01;
    var col = tr + gloss * (vec3<f32>(1.0) - 0.8 * tr);
    col = mix(col, lt_p3(vec3<f32>(1.0, 0.99, 0.97)), 0.22 * exp(min(d, 0.0) / 0.22));
    return vec4<f32>(col * cov, cov) * u_strip.misc.x;
}

// ---------------------------------------------------------------- film shadow (`lt_shadow`)
struct LtShadowUniforms {
    size_quad: vec4<f32>,
    shadow: vec4<f32>,         // (off_x_mm, off_y_mm, blur_mm, alpha)
};

@group(1) @binding(0) var<uniform> u_shadow: LtShadowUniforms;

fn sd_box(p: vec2<f32>, b: vec2<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

@fragment
fn lt_shadow(in: LtVOut) -> @location(0) vec4<f32> {
    let u_size = u_shadow.size_quad.xy;
    let u_q = u_shadow.size_quad.zw;
    let sh = u_shadow.shadow.xyz;
    let l = (in.uv - vec2<f32>(0.5)) * u_q;
    let ds = sd_box(l - sh.xy, 0.5 * u_size - vec2<f32>(0.5));
    var a = u_shadow.shadow.w * (1.0 - smoothstep(-0.7 * sh.z, sh.z, ds));
    let dc = sd_box(l, 0.5 * u_size);
    let px = max(fwidth(dc), 1e-4);
    a += 0.1 * exp(-max(dc, 0.0) / 0.35);
    a *= smoothstep(-0.5 * px, 0.5 * px, dc);
    return vec4<f32>(lt_p3(vec3<f32>(0.11, 0.085, 0.06)) * a, a);
}

// ---------------------------------------------------------------- 3x optical loupe (`lt_loupe`)
struct LtLoupeQuad {
    at: vec4<f32>,             // (cx_pt, cy_pt, quad_side_pt, 0)
    view: vec4<f32>,           // (view_w_pt, view_h_pt, 0, 0)
};

struct LtLoupeUniforms {
    lens: vec4<f32>,           // (R_pt, rim_pt, pad_scale, fade_alpha) — `pad_scale = 3.0` for 3x magnification
};

struct LtLoupeVOut {
    @builtin(position) position: vec4<f32>,
    @location(0) vp: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u_loupe_q: LtLoupeQuad;
@group(1) @binding(0) var<uniform> u_loupe: LtLoupeUniforms;
@group(1) @binding(1) var loupe_tex: texture_2d<f32>;
@group(1) @binding(2) var loupe_sampler: sampler;

@vertex
fn lt_loupe_vertex(@builtin(vertex_index) vid: u32) -> LtLoupeVOut {
    let cx = select(-0.5, 0.5, (vid & 1u) != 0u);
    let cy = select(-0.5, 0.5, (vid & 2u) != 0u);
    let corner = vec2<f32>(cx, cy);
    let vp = corner * u_loupe_q.at.z;
    let p = u_loupe_q.at.xy + vec2<f32>(vp.x, -vp.y);
    var o: LtLoupeVOut;
    o.position = vec4<f32>(
        p.x / max(u_loupe_q.view.x, 1.0) * 2.0 - 1.0,
        1.0 - p.y / max(u_loupe_q.view.y, 1.0) * 2.0,
        0.0,
        1.0
    );
    o.vp = vp;
    return o;
}

fn loupe_to_uv(nn: vec2<f32>, u_pad_scale: f32) -> vec2<f32> {
    return vec2<f32>(nn.x, -nn.y) / max(u_pad_scale, 1e-4) * 0.5 + vec2<f32>(0.5);
}

@fragment
fn lt_loupe(in: LtLoupeVOut) -> @location(0) vec4<f32> {
    let u_r = max(u_loupe.lens.x, 1.0);
    let u_rim = max(u_loupe.lens.y, 0.5);
    let u_pad_scale = max(u_loupe.lens.z, 1e-3);
    let u_a = u_loupe.lens.w;

    let vp = in.vp;
    let d = length(vp);
    let fw = max(fwidth(d), 1e-3);
    let r = d / u_r;
    let n = vp / u_r;
    let dir = vp / max(d, 1e-3);
    let light = vec2<f32>(-0.5, 0.866);

    // Optical barrel refraction `1 + 0.09 * r^2` + radial chromatic aberration `0.014 * r^3`
    let b = n * (1.0 + 0.09 * r * r);
    let ca = 0.014 * r * r * r;
    let uv_r = loupe_to_uv(b * (1.0 + ca), u_pad_scale);
    let uv_g = loupe_to_uv(b, u_pad_scale);
    let uv_b = loupe_to_uv(b * (1.0 - ca), u_pad_scale);
    let tr = clamp((d - u_r) / u_rim, 0.0, 1.0);
    let uv_rim = loupe_to_uv(dir * (1.24 + 0.18 * tr), u_pad_scale);

    // All 4 `textureSample` calls execute in uniform control flow!
    let sr = textureSample(loupe_tex, loupe_sampler, uv_r).r;
    let sg = textureSample(loupe_tex, loupe_sampler, uv_g).g;
    let sb = textureSample(loupe_tex, loupe_sampler, uv_b).b;
    var rim = textureSample(loupe_tex, loupe_sampler, uv_rim).rgb;

    var lens = vec3<f32>(sr, sg, sb);
    lens *= 1.0 - 0.14 * smoothstep(0.72, 1.0, r);
    lens += 0.1 * smoothstep(0.6, 0.97, r) * smoothstep(0.3, 0.95, dot(dir, light));
    lens += 0.025 * (1.0 - smoothstep(0.0, 0.8, length(n - light * 0.45)));

    let facing = dot(dir, light) * 0.5 + 0.5;
    rim = mix(rim, vec3<f32>(1.0), 0.5 + 0.3 * facing) * (0.86 + 0.14 * facing);
    let ring = (tr - 0.3) / 0.16;
    rim += 0.3 * exp(-(ring * ring)) * smoothstep(0.5, 1.0, facing);

    var col = mix(lens, rim, smoothstep(u_r - fw, u_r + fw, d));
    col *= 1.0 - 0.22 * (1.0 - smoothstep(0.0, 1.2 * fw + 0.4, abs(d - u_r)));
    col *= 1.0 - 0.45 * (1.0 - smoothstep(0.0, 1.2 * fw + 0.4, abs(d - u_r - u_rim)));

    let disc = 1.0 - smoothstep(u_r + u_rim - fw, u_r + u_rim + fw, d);
    let sd = length(vp + vec2<f32>(0.0, 9.0)) - (u_r + u_rim);
    let shadow = 0.17 * (1.0 - smoothstep(-12.0, 16.0, sd));
    return vec4<f32>(col * disc, disc + shadow * (1.0 - disc)) * u_a;
}
