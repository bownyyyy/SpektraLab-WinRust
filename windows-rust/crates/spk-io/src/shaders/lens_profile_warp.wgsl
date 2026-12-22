// GPU Adobe `.lcp` & DNG OpcodeList3 lens correction shader (`LensProfile.swift` + tangential k4/k5).
// Performs exact float32 bilinear resampling in linear ProPhoto RGB (`Rgba16Float`),
// radial + tangential distortion warp, per-channel R/B lateral TCA, and source-radius vignetting gain.

struct LensWarpUniforms {
    width: u32,
    height: u32,
    table_len: u32,
    hide_outside_black: u32,
    cx_px: f32,
    cy_px: f32,
    inv_norm: f32,
    zoom: f32,
    texels_per_radius: f32,
    tangential_k4: f32,
    tangential_k5: f32,
    focal_norm_scale: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
// 1024 entries: .x = D(r), .y = CR(r), .z = CB(r), .w = log2(G(rho))
@group(0) @binding(1) var<storage, read> radial_lut: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> u: LensWarpUniforms;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;

fn sample_lut(radius: f32) -> vec4<f32> {
    let pos = clamp(max(radius, 0.0) * u.texels_per_radius, 0.0, f32(u.table_len - 1u));
    let i0 = min(u32(floor(pos)), u.table_len - 2u);
    let f = pos - f32(i0);
    return mix(radial_lut[i0], radial_lut[i0 + 1u], f);
}

fn sample_bilinear_f32(coord_px: vec2<f32>) -> vec4<f32> {
    // Pixel centers are at (x + 0.5, y + 0.5)
    let p = coord_px - vec2<f32>(0.5, 0.5);
    let x0 = floor(p.x);
    let y0 = floor(p.y);
    let fx = p.x - x0;
    let fy = p.y - y0;

    let max_x = i32(u.width) - 1;
    let max_y = i32(u.height) - 1;
    let ix0 = clamp(i32(x0), 0, max_x);
    let iy0 = clamp(i32(y0), 0, max_y);
    let ix1 = clamp(ix0 + 1, 0, max_x);
    let iy1 = clamp(iy0 + 1, 0, max_y);

    let c00 = textureLoad(src_tex, vec2<i32>(ix0, iy0), 0);
    let c10 = textureLoad(src_tex, vec2<i32>(ix1, iy0), 0);
    let c01 = textureLoad(src_tex, vec2<i32>(ix0, iy1), 0);
    let c11 = textureLoad(src_tex, vec2<i32>(ix1, iy1), 0);

    let top = mix(c00, c10, fx);
    let bot = mix(c01, c11, fx);
    return mix(top, bot, fy);
}

fn is_outside(p: vec2<f32>) -> bool {
    return p.x < 0.0 || p.y < 0.0 || p.x > f32(u.width) || p.y > f32(u.height);
}

@compute @workgroup_size(16, 16, 1)
fn lcp_warp_vignette_tca(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let dest = vec2<f32>(f32(gid.x) + 0.5, f32(gid.y) + 0.5);
    let center = vec2<f32>(u.cx_px, u.cy_px);
    let q = (dest - center) / max(u.zoom, 1e-6);
    let r = length(q) * u.inv_norm;

    let lut_r = sample_lut(r);
    let dg = lut_r.x;
    let cr = lut_r.y;
    let cb = lut_r.z;

    // Optional Adobe tangential distortion terms (k4, k5) in focal-normalized coordinates
    var tang_px = vec2<f32>(0.0, 0.0);
    if (abs(u.tangential_k4) > 1e-9 || abs(u.tangential_k5) > 1e-9) {
        let xn = q.x * u.inv_norm * u.focal_norm_scale;
        let yn = q.y * u.inv_norm * u.focal_norm_scale;
        let rn2 = xn * xn + yn * yn;
        let tx = 2.0 * (u.tangential_k4 * yn + u.tangential_k5 * xn) * xn + u.tangential_k5 * rn2;
        let ty = 2.0 * (u.tangential_k4 * yn + u.tangential_k5 * xn) * yn + u.tangential_k4 * rn2;
        let inv_focal_px = 1.0 / max(u.inv_norm * u.focal_norm_scale, 1e-6);
        tang_px = vec2<f32>(tx, ty) * inv_focal_px;
    }

    let q_dist = q * dg + tang_px;
    let sg = center + q_dist;
    let sr = center + q_dist * cr;
    let sb = center + q_dist * cb;

    if (u.hide_outside_black != 0u && (is_outside(sg) || is_outside(sr) || is_outside(sb))) {
        textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    // Vignetting gain is evaluated at green's distorted source radius `rho` (`LensProfile.swift:16, 269`)
    let rho = length(q_dist) * u.inv_norm;
    let lut_rho = sample_lut(rho);
    let gain = exp2(lut_rho.w);

    let pg = sample_bilinear_f32(sg);
    let pr = sample_bilinear_f32(sr);
    let pb = sample_bilinear_f32(sb);

    let out_rgb = vec3<f32>(pr.r, pg.g, pb.b) * gain;
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(out_rgb, pg.a));
}
