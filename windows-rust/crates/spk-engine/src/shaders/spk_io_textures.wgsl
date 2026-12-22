// spk_io_textures.wgsl -- External `wgpu::Texture` boundary kernels (`open_device_frame` ingest
// and `spk_cctf_to_rgba16_fused` output texture write).
// Standalone WGSL module with unique `@binding(0..4)` indices.

struct IoUniforms {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    width: u32,
    height: u32,
    apply_cctf: u32,
    cctf_mode: u32,
}

@group(0) @binding(0) var tex_in: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> plane_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> plane_out: array<f32>;
@group(0) @binding(3) var tex_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> io_u: IoUniforms;

fn io_spow(v: f32, p: f32) -> f32 {
    if (v > 0.0) {
        return exp2(p * log2(v));
    }
    if (v < 0.0) {
        return -exp2(p * log2(-v));
    }
    return 0.0;
}

fn io_cctf_encode(v: f32, mode: u32) -> f32 {
    switch (mode) {
        case 0u: {
            if (v <= 0.0031308) {
                return 12.92 * v;
            }
            return 1.055 * io_spow(v, 1.0 / 2.4) - 0.055;
        }
        case 1u: {
            if (v < 1.0 / 512.0) {
                return v * 16.0;
            }
            return io_spow(v, 1.0 / 1.8);
        }
        case 2u: {
            return io_spow(v, 256.0 / 563.0);
        }
        case 3u: {
            let alpha = 1.099;
            let beta = 0.018;
            if (beta > v) {
                return v * 4.5;
            }
            return alpha * io_spow(v, 0.45) - (alpha - 1.0);
        }
        default: {
            return v;
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn spk_ingest_texture(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = gid3.y * (nwgs.x * 256u) + gid3.x;
    let n = io_u.width * io_u.height;
    if (i >= n) {
        return;
    }
    let y = i / io_u.width;
    let x = i % io_u.width;
    let px = textureLoad(tex_in, vec2<i32>(i32(x), i32(y)), 0);
    plane_out[3u * i] = px.r;
    plane_out[3u * i + 1u] = px.g;
    plane_out[3u * i + 2u] = px.b;
}

@compute @workgroup_size(256, 1, 1)
fn spk_cctf_to_rgba16_fused(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = gid3.y * (nwgs.x * 256u) + gid3.x;
    let n = io_u.width * io_u.height;
    if (i >= n) {
        return;
    }
    let a = plane_in[3u * i];
    let b = plane_in[3u * i + 1u];
    let c = plane_in[3u * i + 2u];
    var r = a;
    var g = b;
    var bl = c;
    if (io_u.apply_cctf != 0u) {
        let v0 = a * io_u.m0.x + b * io_u.m1.x + c * io_u.m2.x;
        let v1 = a * io_u.m0.y + b * io_u.m1.y + c * io_u.m2.y;
        let v2 = a * io_u.m0.z + b * io_u.m1.z + c * io_u.m2.z;
        r = io_cctf_encode(v0, io_u.cctf_mode);
        g = io_cctf_encode(v1, io_u.cctf_mode);
        bl = io_cctf_encode(v2, io_u.cctf_mode);
    }
    let y = i / io_u.width;
    let x = i % io_u.width;
    textureStore(tex_out, vec2<i32>(i32(x), i32(y)), vec4<f32>(r, g, bl, 1.0));
}
