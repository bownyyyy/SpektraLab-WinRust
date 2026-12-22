// `spk_scene_layers_host.wgsl` — Pre-film Scene local mask applicator (`SceneLayerHost.swift`)
// when *Apply Film Emulation* is off. Evaluates up to 8 canonical `uint16` mask planes in linear
// ProPhoto RGB using exact texel-center bilinear sampling, `frame_to_source` 3x3 homography,
// and `SceneLayerWire.swift` CAT16 cone-space WB + EV adaptation:
//   - scalar (`!colour`): `RGB' = exp2(sum_i k_i * e_i) * RGB`, `e_i = Float(Double(g_i.x) / ln 2)`
//   - colour: `G = sum_i k_i * g_i`; `G == 0 => RGB`; else `RGB' = C^-1 * diag(exp(G)) * C * RGB`.

struct SceneLayerEntry {
    // `(g_x, g_y, g_z, coverage)` where `g_i = Float(e_i * ln2 + ln(w_i))`
    cone_log_gain_op: vec4<f32>,
    // `(plane_w, plane_h, word_offset, 0)` — `word_offset` into `scene_mask_atlas`
    plane_meta: vec4<u32>,
    // `(e_scalar, 0, 0, 0)` where `e_scalar = Float(Double(g_x) / ln2)` (`SceneLayerHost.swift:59`)
    ev_scalar: vec4<f32>,
};

struct SceneHostUniforms {
    width: u32,
    height: u32,
    count: u32,
    wb_identity: u32,          // 1 when `!colour` (all active layers have `g.x == g.y == g.z`)
    // `frame_to_source` 3x3 (`SceneLayerHost.swift:110-113`: normalized `(u, v)` -> `S`)
    f2s_r0: vec4<f32>,
    f2s_r1: vec4<f32>,
    f2s_r2: vec4<f32>,
    // `rgb_to_cone` 3x3 (`C = M_CAT16 * M_(ProPhoto -> XYZ)`, `SceneLayerWire.swift:61-63`)
    c_r0: vec4<f32>,
    c_r1: vec4<f32>,
    c_r2: vec4<f32>,
    // `cone_to_rgb` 3x3 (`inv(rgb_to_cone)`, `SceneLayerWire.swift:71`)
    ci_r0: vec4<f32>,
    ci_r1: vec4<f32>,
    ci_r2: vec4<f32>,
    layers: array<SceneLayerEntry, 8>,
};

@group(0) @binding(0) var src_prophoto: texture_2d<f32>;
@group(0) @binding(1) var dst_prophoto: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u_scene: SceneHostUniforms;
@group(0) @binding(3) var<storage, read> scene_mask_atlas: array<u32>;

fn read_scene_u16(word_offset: u32, idx: u32) -> f32 {
    let w = scene_mask_atlas[word_offset + (idx >> 1u)];
    let shift = (idx & 1u) * 16u;
    return f32((w >> shift) & 0xFFFFu);
}

fn scene_layer_sample(slot: u32, s: f32, t: f32) -> f32 {
    if (!(s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0)) {
        return 0.0;
    }
    let pinfo = u_scene.layers[slot].plane_meta;
    let pw = pinfo.x;
    let ph = pinfo.y;
    if (pw == 0u || ph == 0u) {
        return 0.0;
    }
    let word_off = pinfo.z;
    let pw_f = f32(pw);
    let ph_f = f32(ph);
    let x = clamp(s * pw_f - 0.5, 0.0, pw_f - 1.0);
    let y = clamp(t * ph_f - 0.5, 0.0, ph_f - 1.0);
    let x0f = floor(x);
    let y0f = floor(y);
    let tx = x - x0f;
    let ty = y - y0f;
    let x0 = u32(x0f);
    let y0 = u32(y0f);
    let x1 = min(x0 + 1u, pw - 1u);
    let y1 = min(y0 + 1u, ph - 1u);
    let a = read_scene_u16(word_off, y0 * pw + x0);
    let b = read_scene_u16(word_off, y0 * pw + x1);
    let c = read_scene_u16(word_off, y1 * pw + x0);
    let d = read_scene_u16(word_off, y1 * pw + x1);
    let top = a + (b - a) * tx;
    let bot = c + (d - c) * tx;
    return (top + (bot - top) * ty) * (1.0 / 65535.0);
}

fn mul3(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(r0.xyz, v),
        dot(r1.xyz, v),
        dot(r2.xyz, v)
    );
}

@compute @workgroup_size(16, 16, 1)
fn spk_scene_layers_host(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_scene.width || gid.y >= u_scene.height) {
        return;
    }
    let coord = vec2<i32>(i32(gid.x), i32(gid.y));
    let px = textureLoad(src_prophoto, coord, 0);
    let n = min(u_scene.count, 8u);
    if (n == 0u) {
        textureStore(dst_prophoto, coord, px);
        return;
    }

    let u = (f32(gid.x) + 0.5) / f32(u_scene.width);
    let v = (f32(gid.y) + 0.5) / f32(u_scene.height);
    var s = u_scene.f2s_r0.x * u + u_scene.f2s_r0.y * v + u_scene.f2s_r0.z;
    var t = u_scene.f2s_r1.x * u + u_scene.f2s_r1.y * v + u_scene.f2s_r1.z;
    let w = u_scene.f2s_r2.x * u + u_scene.f2s_r2.y * v + u_scene.f2s_r2.z;
    if (w != 1.0 && abs(w) > 1e-12) {
        s /= w;
        t /= w;
    }

    if (u_scene.wb_identity != 0u) {
        var ev_sum = 0.0;
        for (var i = 0u; i < n; i += 1u) {
            let op = u_scene.layers[i].cone_log_gain_op.w;
            if (op == 0.0) {
                continue;
            }
            let k = op * scene_layer_sample(i, s, t);
            if (k == 0.0) {
                continue;
            }
            ev_sum += k * u_scene.layers[i].ev_scalar.x;
        }
        let gain = exp2(ev_sum);
        textureStore(dst_prophoto, coord, vec4<f32>(px.rgb * gain, px.a));
        return;
    }

    var g_cone = vec3<f32>(0.0);
    for (var i = 0u; i < n; i += 1u) {
        let entry = u_scene.layers[i].cone_log_gain_op;
        if (entry.w == 0.0) {
            continue;
        }
        let k = entry.w * scene_layer_sample(i, s, t);
        if (k == 0.0) {
            continue;
        }
        g_cone += k * entry.xyz;
    }
    if (g_cone.x == 0.0 && g_cone.y == 0.0 && g_cone.z == 0.0) {
        textureStore(dst_prophoto, coord, px);
        return;
    }
    let gains = exp(g_cone);
    let lms = mul3(u_scene.c_r0, u_scene.c_r1, u_scene.c_r2, px.rgb);
    let out_rgb = mul3(u_scene.ci_r0, u_scene.ci_r1, u_scene.ci_r2, lms * gains);
    textureStore(dst_prophoto, coord, vec4<f32>(out_rgb, px.a));
}
