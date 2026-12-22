// `layer2_grading.wgsl` — Real-time Layer 2 Display P3 grading, 8x uint16 local masks (`Layer2Local`),
// `.cube` 3D LUT (`L2_LUT` pipeline variants), and subsampled atomic 256x4 RGB+Luma histogram.
// Mirrors `Layer2Kernel.swift`, `Layer2Local.swift`, and `Layer2LUT.swift` statement-for-statement.

struct Layer2Uniforms {
    wb_exp: vec4<f32>,         // xyz = wbGain, w = exposureGain
    cb_master_con: vec4<f32>,  // xyz = cbMaster, w = contrast
    cb_shad_bri: vec4<f32>,    // xyz = cbShadows, w = brightness
    cb_mid_sat: vec4<f32>,     // xyz = cbMidtones, w = saturation
    cb_high_hi: vec4<f32>,     // xyz = cbHighlights, w = highlights
    cb_lum: vec4<f32>,         // x = master, y = shadows, z = midtones, w = highlights
    tone_pts: vec4<f32>,       // x = shadows, y = blackPoint, z = whitePoint, w = vignetteAmount
    vig_mid_vib: vec4<f32>,    // x = vignetteMidpoint, y = midGrey, z = vibrance, w = reserved
    flags: vec4<u32>,          // x = curvesActive, y = enabled, z = hslActive, w = mixerActive
    dims: vec4<u32>,           // x = width, y = height, z = histStride, w = writeHist
    hsl_hue0: vec4<f32>,       // Red, Orange, Yellow, Green (radians)
    hsl_hue1: vec4<f32>,       // Aqua, Blue, Purple, Magenta (radians)
    hsl_sat0: vec4<f32>,       // -1..+1
    hsl_sat1: vec4<f32>,       // -1..+1
    hsl_lum0: vec4<f32>,       // -1..+1
    hsl_lum1: vec4<f32>,       // -1..+1
    mix_r: vec4<f32>,          // xyz = mixR
    mix_g: vec4<f32>,          // xyz = mixG
    mix_b: vec4<f32>,          // xyz = mixB
};

struct L2LocalLayerGpu {
    d0: vec4<f32>,             // exposure, contrast, brightness, highlights
    d1: vec4<f32>,             // shadows, blackPoint, whitePoint, saturation
    d2: vec4<f32>,             // vibrance, temperature, tint, coverage
    info: vec4<u32>,           // width, height, offset_u16, active
};

struct Layer2LocalBlock {
    m0: vec4<f32>,             // row 0 of surface -> S 3x3 matrix
    m1: vec4<f32>,             // row 1 of surface -> S 3x3 matrix
    m2: vec4<f32>,             // row 2 of surface -> S 3x3 matrix
    base0: vec4<f32>,          // exposure, contrast, brightness, highlights (slider units)
    base1: vec4<f32>,          // shadows, blackPoint, whitePoint, saturation (slider units)
    base2: vec4<f32>,          // vibrance, temperature, tint, 0 (slider units)
    header: vec4<u32>,         // x = count (0..8)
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
    info: vec4<u32>,           // x = n, y = convert, z = curve (0 = sRGB, 1 = BT.1886 2.4), w = pad
    intensity_v: vec4<f32>,    // x = intensity (0..1)
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u_global: Layer2Uniforms;
@group(0) @binding(3) var<storage, read> u_curves: array<f32>;
@group(0) @binding(4) var<storage, read_write> hist_bins: array<atomic<u32>, 1024>;
@group(0) @binding(5) var<uniform> u_local: Layer2LocalBlock;
@group(0) @binding(6) var<storage, read> l2_mask_planes: array<u32>;

// Bound ONLY by the separate compiled `L2_LUT` pipeline variants (`*_lut`).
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

    // 1. White balance
    c *= u.wb_exp.xyz;

    // 2. Exposure, Contrast, Brightness (pure power, no >1 linear branch)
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

    // 3. Shadows & Highlights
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

    // 4. Black / White Point
    let black_point = u.tone_pts.y;
    let white_point = u.tone_pts.z;
    c = (c - vec3<f32>(black_point)) / max(1.0 - black_point - white_point, 0.05);

    // 5. Saturation FIRST
    l = l2_luma(c);
    let saturation = u.cb_mid_sat.w;
    if (saturation != 1.0) {
        c = vec3<f32>(l) + (c - vec3<f32>(l)) * saturation;
    }

    // 5b. Vibrance SECOND, 5c. Opponent HSL, 5d. Channel Mixer
    var moved = false;
    let vibrance = u.vig_mid_vib.z;
    if (vibrance != 0.0) {
        c = l2_vibrance(c, vibrance);
        moved = true;
    }
    if (u.flags.z != 0u) {
        c = l2_hsl(c, u);
        moved = true;
    }
    if (u.flags.w != 0u) {
        c = vec3<f32>(dot(u.mix_r.xyz, c), dot(u.mix_g.xyz, c), dot(u.mix_b.xyz, c));
        moved = true;
    }
    if (moved) {
        l = l2_luma(c);
    }

    // 6. Colour Balance (master + 3 zones)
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

    // 7. Saturated 5x256 Curves (saturate -> Luma -> saturate -> RGB -> R, G, B)
    if (global_u.flags.x != 0u) {
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        let ly = l2_luma(c);
        let ly2 = l2_curve(ly, 1u);
        c *= select(1.0, ly2 / ly, ly > 1e-4);
        c = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
        c = vec3<f32>(l2_curve(c.r, 0u), l2_curve(c.g, 0u), l2_curve(c.b, 0u));
        c = vec3<f32>(l2_curve(c.r, 2u), l2_curve(c.g, 3u), l2_curve(c.b, 4u));
    }

    // 8. Vignette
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

// Statement-for-statement port of `Layer2Local.swift::l2MaskSample`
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
        if (layer.info.w == 0u) {
            continue;
        }
        let k = layer.d2.w * l2_mask_sample(layer.info.z, f32(layer.info.x), f32(layer.info.y), s, t);
        if (k == 0.0) {
            continue;
        }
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

// 9. `.cube` 3D LUT helpers (`Layer2LUT.swift`, preserving out-of-domain residual `o = lookup(k) + (e - k)`)
fn l2_lut_decode(v: f32, curve: u32) -> f32 {
    let a = abs(v);
    let s = select(1.0, -1.0, v < 0.0);
    var l: f32;
    if (curve == 1u) {
        l = safe_pow(a, 2.4);
    } else if (a <= 0.04045) {
        l = a / 12.92;
    } else {
        l = safe_pow((a + 0.055) / 1.055, 2.4);
    }
    return s * l;
}

fn l2_lut_encode(l: f32, curve: u32) -> f32 {
    let a = abs(l);
    let s = select(1.0, -1.0, l < 0.0);
    var v: f32;
    if (curve == 1u) {
        v = safe_pow(a, 1.0 / 2.4);
    } else if (a <= 0.0031308) {
        v = a * 12.92;
    } else {
        v = 1.055 * safe_pow(a, 1.0 / 2.4) - 0.055;
    }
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
        let t = vec3<f32>(
            dot(l2_lut_u.in_r.xyz, lin),
            dot(l2_lut_u.in_g.xyz, lin),
            dot(l2_lut_u.in_b.xyz, lin)
        );
        e = l2_lut_encode3(t, curve);
    }
    let k = clamp(e, l2_lut_u.dmin.xyz, l2_lut_u.dmax.xyz);
    let p = clamp((k - l2_lut_u.dmin.xyz) * l2_lut_u.scale.xyz, vec3<f32>(0.0), vec3<f32>(f32(n - 1u)));
    var o = l2_lut_lookup(n, p) + (e - k);
    if (convert != 0u) {
        let lin = l2_lut_decode3(o, curve);
        let t = vec3<f32>(
            dot(l2_lut_u.out_r.xyz, lin),
            dot(l2_lut_u.out_g.xyz, lin),
            dot(l2_lut_u.out_b.xyz, lin)
        );
        o = l2_lut_encode3(t, 0u);
    }
    let intensity = l2_lut_u.intensity_v.x;
    return select(mix(c, o, intensity), o, intensity >= 1.0);
}

var<workgroup> wg_hist: array<atomic<u32>, 1024>;

fn hist_init_wg(lid: u32) {
    let base = lid * 4u;
    atomicStore(&wg_hist[base + 0u], 0u);
    atomicStore(&wg_hist[base + 1u], 0u);
    atomicStore(&wg_hist[base + 2u], 0u);
    atomicStore(&wg_hist[base + 3u], 0u);
}

fn accumulate_histogram_wg(gid: vec2<u32>, c_raw: vec3<f32>) {
    let stride = max(u_global.dims.z, 1u);
    if ((gid.x % stride) != 0u || (gid.y % stride) != 0u) {
        return;
    }
    let c = clamp(sanitize_vec3(c_raw), vec3<f32>(0.0), vec3<f32>(1.0));
    let r = min(u32(c.r * 255.0 + 0.5), 255u);
    let g = min(u32(c.g * 255.0 + 0.5), 255u);
    let b = min(u32(c.b * 255.0 + 0.5), 255u);
    let y = min(u32(clamp(l2_luma(c), 0.0, 1.0) * 255.0 + 0.5), 255u);
    atomicAdd(&wg_hist[r], 1u);
    atomicAdd(&wg_hist[256u + g], 1u);
    atomicAdd(&wg_hist[512u + b], 1u);
    atomicAdd(&wg_hist[768u + y], 1u);
}

fn hist_flush_wg(lid: u32) {
    let base = lid * 4u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let idx = base + k;
        let v = atomicLoad(&wg_hist[idx]);
        if (v > 0u) {
            atomicAdd(&hist_bins[idx], v);
        }
    }
}

@compute @workgroup_size(16, 16, 1)
fn spk_layer2(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let w = u_global.dims.x;
    let h = u_global.dims.y;
    let do_hist = u_global.dims.w != 0u;
    if (do_hist) {
        hist_init_wg(lid);
        workgroupBarrier();
    }
    if (gid.x < w && gid.y < h) {
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));
        let src = textureLoad(src_tex, coord, 0);
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
        let c = sanitize_vec3(l2_apply_with_block(src.rgb, uv, u_global, u_global));
        textureStore(dst_tex, coord, vec4<f32>(c, 1.0));
        if (do_hist) {
            accumulate_histogram_wg(gid.xy, c);
        }
    }
    if (do_hist) {
        workgroupBarrier();
        hist_flush_wg(lid);
    }
}

@compute @workgroup_size(16, 16, 1)
fn spk_layer2_local(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let w = u_global.dims.x;
    let h = u_global.dims.y;
    let do_hist = u_global.dims.w != 0u;
    if (do_hist) {
        hist_init_wg(lid);
        workgroupBarrier();
    }
    if (gid.x < w && gid.y < h) {
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));
        let src = textureLoad(src_tex, coord, 0);
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
        let v = l2_local_block(u_global, uv);
        let c = sanitize_vec3(l2_apply_with_block(src.rgb, uv, u_global, v));
        textureStore(dst_tex, coord, vec4<f32>(c, 1.0));
        if (do_hist) {
            accumulate_histogram_wg(gid.xy, c);
        }
    }
    if (do_hist) {
        workgroupBarrier();
        hist_flush_wg(lid);
    }
}

@compute @workgroup_size(16, 16, 1)
fn spk_layer2_lut(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let w = u_global.dims.x;
    let h = u_global.dims.y;
    let do_hist = u_global.dims.w != 0u;
    if (do_hist) {
        hist_init_wg(lid);
        workgroupBarrier();
    }
    if (gid.x < w && gid.y < h) {
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));
        let src = textureLoad(src_tex, coord, 0);
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
        var c = l2_apply_with_block(src.rgb, uv, u_global, u_global);
        if (u_global.flags.y != 0u) {
            c = l2_lut_apply(c);
        }
        c = sanitize_vec3(c);
        textureStore(dst_tex, coord, vec4<f32>(c, 1.0));
        if (do_hist) {
            accumulate_histogram_wg(gid.xy, c);
        }
    }
    if (do_hist) {
        workgroupBarrier();
        hist_flush_wg(lid);
    }
}

@compute @workgroup_size(16, 16, 1)
fn spk_layer2_local_lut(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let w = u_global.dims.x;
    let h = u_global.dims.y;
    let do_hist = u_global.dims.w != 0u;
    if (do_hist) {
        hist_init_wg(lid);
        workgroupBarrier();
    }
    if (gid.x < w && gid.y < h) {
        let coord = vec2<i32>(i32(gid.x), i32(gid.y));
        let src = textureLoad(src_tex, coord, 0);
        let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(w), f32(h));
        let v = l2_local_block(u_global, uv);
        var c = l2_apply_with_block(src.rgb, uv, u_global, v);
        if (u_global.flags.y != 0u) {
            c = l2_lut_apply(c);
        }
        c = sanitize_vec3(c);
        textureStore(dst_tex, coord, vec4<f32>(c, 1.0));
        if (do_hist) {
            accumulate_histogram_wg(gid.xy, c);
        }
    }
    if (do_hist) {
        workgroupBarrier();
        hist_flush_wg(lid);
    }
}
