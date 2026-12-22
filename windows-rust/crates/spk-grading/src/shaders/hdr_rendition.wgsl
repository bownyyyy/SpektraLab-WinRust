// `hdr_rendition.wgsl` — 1:1 WGSL port of `HDRRendition.swift:49-145`:
// `hg_rows`, `hg_plane`, `hg_codes`, `hg_apply`, `hg_apply_pq`, `hg_show_pq`, plus
// `hg_pack_p3_tex_to_u16x4` (zero-copy bridge from `Layer2Kernel` `Rgba16Float` viewport)
// and `(1 - alpha)` hold-plane attenuation under `Full` watermarks (`WatermarkComposite.swift`).

struct HGStrip {
    width: u32,
    rows: u32,
    halo: u32,
    valid_lo: u32,
    valid_hi: u32,
    radius: i32,
    lo: f32,
    hi: f32,
    top: f32,
    kappa: f32,
    rho_max: f32,
    weight: f32,
    out_row0: u32,
    tau: f32,
    has_hold: u32,
    _pad: u32,
};

struct HGShow {
    width: u32,
    height: u32,
    weight: f32,
    _pad: u32,
};

fn safe_pow3(x: vec3<f32>, p: f32) -> vec3<f32> {
    return vec3<f32>(
        select(0.0, pow(max(x.x, 0.0), p), x.x > 0.0),
        select(0.0, pow(max(x.y, 0.0), p), x.y > 0.0),
        select(0.0, pow(max(x.z, 0.0), p), x.z > 0.0)
    );
}

fn hr_lin(c: vec3<f32>) -> vec3<f32> {
    let hi = safe_pow3((c + vec3<f32>(0.055)) * (1.0 / 1.055), 2.4);
    let lo = c * (1.0 / 12.92);
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// Packed `ushort4` stored as `vec2<u32>`: `.x = R | (G << 16)`, `.y = B | (A << 16)`.
fn unpack_rgb01(pk: vec2<u32>) -> vec3<f32> {
    let r = f32(pk.x & 0xFFFFu);
    let g = f32((pk.x >> 16u) & 0xFFFFu);
    let b = f32(pk.y & 0xFFFFu);
    return vec3<f32>(r, g, b) * (1.0 / 65535.0);
}

fn pack_u16x4(rgb01: vec3<f32>, a_u16: u32) -> vec2<u32> {
    let q = vec3<u32>(round(clamp(rgb01, vec3<f32>(0.0), vec3<f32>(1.0)) * 65535.0));
    let w0 = (q.x & 0xFFFFu) | ((q.y & 0xFFFFu) << 16u);
    let w1 = (q.z & 0xFFFFu) | ((a_u16 & 0xFFFFu) << 16u);
    return vec2<u32>(w0, w1);
}

fn hg_l2y(pk: vec2<u32>) -> f32 {
    let l = hr_lin(unpack_rgb01(pk));
    return log2(max(dot(l, vec3<f32>(0.2289746, 0.6917385, 0.0792869)), 1e-30));
}

fn p3_lin_to_pq01(l: vec3<f32>) -> vec3<f32> {
    // Linear Display P3 -> Linear Rec.2020 (D65)
    let r = vec3<f32>(
        dot(l, vec3<f32>(0.7538330, 0.1985974, 0.0475696)),
        dot(l, vec3<f32>(0.0457438, 0.9417772, 0.0124789)),
        dot(l, vec3<f32>(-0.0012105, 0.0176017, 0.9836088))
    );
    // SDR diffuse white = 203 cd/m^2 out of 10,000 cd/m^2 SMPTE ST 2084 PQ ceiling
    let y = safe_pow3(clamp(r * (203.0 / 10000.0), vec3<f32>(0.0), vec3<f32>(1.0)), 0.1593017578125);
    let num = vec3<f32>(0.8359375) + 18.8515625 * y;
    let den = vec3<f32>(1.0) + 18.6875 * y;
    return clamp(safe_pow3(num / den, 78.84375), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ============================================================================
// 0. Helper: Pack `Rgba16Float` Display P3 texture strip into `ushort4` (`vec2<u32>`)
// ============================================================================
struct PackStripInfo {
    width: u32,
    src_height: u32,
    row_start: i32,
    total_rows: u32,
};

@group(0) @binding(0) var pack_src_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u_pack: PackStripInfo;
@group(0) @binding(2) var<storage, read_write> pack_dst_u16x4: array<vec2<u32>>;

@compute @workgroup_size(16, 16, 1)
fn hg_pack_p3_tex_to_u16x4(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_pack.width || gid.y >= u_pack.total_rows) {
        return;
    }
    let sy = clamp(u_pack.row_start + i32(gid.y), 0, i32(u_pack.src_height) - 1);
    let px = textureLoad(pack_src_tex, vec2<i32>(i32(gid.x), sy), 0);
    let a_q = u32(round(clamp(px.a, 0.0, 1.0) * 65535.0));
    pack_dst_u16x4[gid.y * u_pack.width + gid.x] = pack_u16x4(px.rgb, a_q);
}

// ============================================================================
// 1. `hg_rows`: Separable horizontal `log2 Y` Gaussian blur (`HDRRendition.swift:58-69`)
// ============================================================================
@group(0) @binding(3) var<storage, read> hg_src: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> hg_wts: array<f32>;
@group(0) @binding(5) var<uniform> hg_p: HGStrip;
@group(0) @binding(6) var<storage, read_write> hg_tmp_rw: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn hg_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hg_p.width || gid.y >= hg_p.rows + 2u * hg_p.halo) {
        return;
    }
    let y = clamp(gid.y, hg_p.valid_lo, hg_p.valid_hi);
    var a = 0.0;
    let w_max = i32(hg_p.width) - 1;
    let gx = i32(gid.x);
    for (var j = -hg_p.radius; j <= hg_p.radius; j += 1) {
        let x = u32(clamp(gx + j, 0, w_max));
        let w = hg_wts[u32(abs(j))];
        a += w * hg_l2y(hg_src[y * hg_p.width + x]);
    }
    hg_tmp_rw[gid.y * hg_p.width + gid.x] = a;
}

// ============================================================================
// Shared `hg_gain` (`HDRRendition.swift:71-87`) + `(1 - alpha)` watermark hold
// ============================================================================
@group(0) @binding(7) var<storage, read> hg_tmp: array<f32>;
@group(0) @binding(8) var<storage, read> hg_ks: array<f32>;
@group(0) @binding(9) var<storage, read> hg_sl: array<f32>;
@group(0) @binding(10) var<storage, read> hg_hold: array<f32>;

fn eval_hg_gain(gid: vec2<u32>) -> f32 {
    let s = gid.y + hg_p.halo;
    var l_base = 0.0;
    let v_lo = i32(hg_p.valid_lo);
    let v_hi = i32(hg_p.valid_hi);
    let s_i = i32(s);
    for (var j = -hg_p.radius; j <= hg_p.radius; j += 1) {
        let y = u32(clamp(s_i + j, v_lo, v_hi));
        l_base += hg_wts[u32(abs(j))] * hg_tmp[y * hg_p.width + gid.x];
    }
    let own = hg_l2y(hg_src[s * hg_p.width + gid.x]);
    // Clamped base `L'`: never further than `tau` from the pixel's own `log2 Y`
    l_base = own - clamp(own - l_base, -hg_p.tau, hg_p.tau);
    let denom = max(hg_p.hi - hg_p.lo, 1e-6);
    let u = clamp((l_base - hg_p.lo) / denom, 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(u)), 254u);
    let f = u - f32(i0);
    let g = mix(hg_ks[i0], hg_ks[i0 + 1u], f);
    let rho = clamp(mix(hg_sl[i0], hg_sl[i0 + 1u], f), 0.0, hg_p.rho_max);
    var lg = clamp(g + hg_p.kappa * rho * (own - l_base), 0.0, max(hg_p.top, 0.0));
    if (hg_p.has_hold != 0u) {
        let h_idx = (hg_p.out_row0 + gid.y) * hg_p.width + gid.x;
        lg *= clamp(hg_hold[h_idx], 0.0, 1.0);
    }
    return lg;
}

// ============================================================================
// 2. `hg_plane`: Float `log2` gain plane (`HDRRendition.swift:97-103`)
// ============================================================================
@group(0) @binding(11) var<storage, read_write> hg_plane_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn hg_plane(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hg_p.width || gid.y >= hg_p.rows) {
        return;
    }
    let dst_row = hg_p.out_row0 + gid.y;
    hg_plane_out[dst_row * hg_p.width + gid.x] = eval_hg_gain(gid.xy);
}

// ============================================================================
// 3. `hg_codes`: ISO 21496-1 8-bit gain-map codes (`HDRRendition.swift:89-95`)
//    Packed 4 bytes per `u32` word (1 thread writes 4 horizontal pixels in `hg_codes`).
// ============================================================================
@group(0) @binding(12) var<storage, read_write> hg_codes_words: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn hg_codes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let word_idx = gid.x;
    let base_px = word_idx * 4u;
    let total_strip_px = hg_p.width * hg_p.rows;
    if (base_px >= total_strip_px) {
        return;
    }
    let top_safe = max(hg_p.top, 1e-6);
    var packed: u32 = 0u;
    for (var k = 0u; k < 4u; k += 1u) {
        let linear_i = base_px + k;
        if (linear_i < total_strip_px) {
            let x = linear_i % hg_p.width;
            let y = linear_i / hg_p.width;
            let lg = eval_hg_gain(vec2<u32>(x, y));
            let code = u32(round(clamp(lg / top_safe, 0.0, 1.0) * 255.0)) & 0xFFu;
            packed |= code << (k * 8u);
        }
    }
    hg_codes_words[word_idx] = packed;
}

// ============================================================================
// 4. `hg_apply`: Extended linear Display P3 `Rgba16Float` (`1.0 = SDR white`, `HDRRendition.swift:105-113`)
// ============================================================================
@group(0) @binding(13) var hg_out_p3_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn hg_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hg_p.width || gid.y >= hg_p.rows) {
        return;
    }
    let lg = eval_hg_gain(gid.xy);
    let sdr_pk = hg_src[(gid.y + hg_p.halo) * hg_p.width + gid.x];
    let l = hr_lin(unpack_rgb01(sdr_pk)) * exp2(hg_p.weight * lg);
    let dst_coord = vec2<i32>(i32(gid.x), i32(hg_p.out_row0 + gid.y));
    textureStore(hg_out_p3_tex, dst_coord, vec4<f32>(l, 1.0));
}

// ============================================================================
// 5. `hg_apply_pq`: Rec.2020 SMPTE ST 2084 PQ 16-bit (`203 nits = SDR white`, `HDRRendition.swift:116-128`)
// ============================================================================
@group(0) @binding(14) var<storage, read_write> hg_out_pq_u16x4: array<vec2<u32>>;

@compute @workgroup_size(16, 16, 1)
fn hg_apply_pq(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= hg_p.width || gid.y >= hg_p.rows) {
        return;
    }
    let lg = eval_hg_gain(gid.xy);
    let sdr_pk = hg_src[(gid.y + hg_p.halo) * hg_p.width + gid.x];
    let l = hr_lin(unpack_rgb01(sdr_pk)) * exp2(hg_p.weight * lg);
    let pq = p3_lin_to_pq01(l);
    hg_out_pq_u16x4[(hg_p.out_row0 + gid.y) * hg_p.width + gid.x] = pack_u16x4(pq, 65535u);
}

// ============================================================================
// 6. `hg_show_pq`: Fast headroom-change display pass from precomputed `hg_plane` (`HDRRendition.swift:133-144`)
// ============================================================================
@group(1) @binding(0) var<storage, read> show_src: array<vec2<u32>>;
@group(1) @binding(1) var<storage, read> show_plane: array<f32>;
@group(1) @binding(2) var<uniform> show_p: HGShow;
@group(1) @binding(3) var<storage, read_write> show_out_pq: array<vec2<u32>>;

@compute @workgroup_size(16, 16, 1)
fn hg_show_pq(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= show_p.width || gid.y >= show_p.height) {
        return;
    }
    let i = gid.y * show_p.width + gid.x;
    let l = hr_lin(unpack_rgb01(show_src[i])) * exp2(show_p.weight * show_plane[i]);
    let pq = p3_lin_to_pq01(l);
    show_out_pq[i] = pack_u16x4(pq, 65535u);
}
