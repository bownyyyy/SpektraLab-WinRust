// Exact WGSL port of `CineonView.swift` (`spk_cineon_view`).
// Evaluates the `65^3` `DIView-Cineon-to-ProPhoto.cube` float32 3D texture via explicit float32
// trilinear interpolation (never hardware half-float sampler weights) into `Rgba16Float` ProPhoto ROMM.

struct CineonViewUniforms {
    width: u32,
    height: u32,
    lut_size: u32,
    _pad: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var lut_3d: texture_3d<f32>;
@group(0) @binding(2) var<uniform> u: CineonViewUniforms;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;

fn lut_at(r: u32, g: u32, b: u32) -> vec3<f32> {
    return textureLoad(lut_3d, vec3<i32>(i32(r), i32(g), i32(b)), 0).rgb;
}

@compute @workgroup_size(16, 16, 1)
fn spk_cineon_view(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let c = textureLoad(src_tex, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
    let top = f32(u.lut_size - 1u);
    let p = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * top;
    let i0 = vec3<u32>(min(floor(p), vec3<f32>(top - 1.0)));
    let f = p - vec3<f32>(i0);
    let i1 = i0 + vec3<u32>(1u);

    let c000 = lut_at(i0.x, i0.y, i0.z);
    let c100 = lut_at(i1.x, i0.y, i0.z);
    let c010 = lut_at(i0.x, i1.y, i0.z);
    let c110 = lut_at(i1.x, i1.y, i0.z);
    let c001 = lut_at(i0.x, i0.y, i1.z);
    let c101 = lut_at(i1.x, i0.y, i1.z);
    let c011 = lut_at(i0.x, i1.y, i1.z);
    let c111 = lut_at(i1.x, i1.y, i1.z);

    let x00 = mix(c000, c100, f.x);
    let x10 = mix(c010, c110, f.x);
    let x01 = mix(c001, c101, f.x);
    let x11 = mix(c011, c111, f.x);

    let o = clamp(mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z), vec3<f32>(0.0), vec3<f32>(1.0));
    // Match CineonView.swift's 16-bit unorm rounding into working space
    let q = floor(o * 65535.0 + vec3<f32>(0.5)) / 65535.0;
    let qa = floor(clamp(c.a, 0.0, 1.0) * 65535.0 + 0.5) / 65535.0;
    textureStore(dst_tex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(q, qa));
}
