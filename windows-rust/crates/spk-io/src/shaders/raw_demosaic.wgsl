// Dual-engine RAW GPU demosaic, highlight headroom recovery, and CAT16 -> Linear ProPhoto RGB shader.
// Supports 2x2 Bayer (Ratio-Corrected Demosaicing / RCD) and 6x6 Fujifilm X-Trans (edge-aware Markesteijn),
// plus direct 3-channel LinearRaw / SRAW normalization.

struct RawDemosaicUniforms {
    raw_width: u32,
    raw_height: u32,
    crop_x: u32,
    crop_y: u32,
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
    // 0 = Bayer 2x2, 1 = X-Trans 6x6, 2 = Linear RGB (3-ch interleaved in norm_cfa)
    sensor_mode: u32,
    cfa_width: u32,
    cfa_height: u32,
    orientation_code: u32,
    black_w: u32,
    black_h: u32,
    exposure_scale: f32,
    exposure_restore: f32,
    wb_norm: vec4<f32>,
    white_per_color: vec4<f32>,
    black_per_color: vec4<f32>,
    // Row-major 3x3 camera-WB-RGB -> Linear ProPhoto RGB (CAT16 adapted to D50)
    cam_to_prophoto_r0: vec4<f32>,
    cam_to_prophoto_r1: vec4<f32>,
    cam_to_prophoto_r2: vec4<f32>,
    // Optional RawBlack linear Rec.2020 shadow pedestal + knee fade (pedestal.w > 0 enables fade)
    pedestal_rec2020: vec4<f32>,
    // Packed 6x6 CFA colors (0=R, 1=G, 2=B): 36 entries stored in 9 x vec4<u32> -> 36 u32s
    cfa_lut: array<vec4<u32>, 9>,
    // Up to 8x8 repeating black level pattern (64 floats in 16 x vec4<f32>)
    black_pattern: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var cfa_tex: texture_2d<u32>;
@group(0) @binding(1) var<uniform> u: RawDemosaicUniforms;
@group(0) @binding(2) var<storage, read_write> norm_cfa: array<f32>;
@group(0) @binding(3) var<storage, read_write> green_plane: array<f32>;
@group(0) @binding(4) var<storage, read_write> rgb_plane: array<vec4<f32>>;
@group(0) @binding(5) var out_prophoto: texture_storage_2d<rgba16float, write>;

fn vec4_u32_lane(v: vec4<u32>, lane: u32) -> u32 {
    switch (lane) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn vec4_f32_lane(v: vec4<f32>, lane: u32) -> f32 {
    switch (lane) {
        case 0u: { return v.x; }
        case 1u: { return v.y; }
        case 2u: { return v.z; }
        default: { return v.w; }
    }
}

fn cfa_color(x: i32, y: i32) -> u32 {
    let cw = i32(max(u.cfa_width, 1u));
    let ch = i32(max(u.cfa_height, 1u));
    let px = ((x % cw) + cw) % cw;
    let py = ((y % ch) + ch) % ch;
    let idx = u32(py * 6 + px);
    let vec_i = idx >> 2u;
    let lane = idx & 3u;
    return vec4_u32_lane(u.cfa_lut[vec_i], lane);
}

fn black_at(x: u32, y: u32, color: u32) -> f32 {
    let base_blk = vec4_f32_lane(u.black_per_color, min(color, 3u));
    if (u.black_w > 0u && u.black_h > 0u) {
        let bx = x % u.black_w;
        let by = y % u.black_h;
        let idx = by * u.black_w + bx;
        if (idx < 64u) {
            return vec4_f32_lane(u.black_pattern[idx >> 2u], idx & 3u) + base_blk;
        }
    }
    return base_blk;
}

fn mirror_coord(v: i32, limit: i32) -> i32 {
    if (limit <= 1) {
        return 0;
    }
    var c = v;
    if (c < 0) {
        c = -c;
    }
    if (c >= limit) {
        c = 2 * limit - 2 - c;
    }
    return clamp(c, 0, limit - 1);
}

fn load_norm(x: i32, y: i32) -> f32 {
    let cx = u32(mirror_coord(x, i32(u.width)));
    let cy = u32(mirror_coord(y, i32(u.height)));
    return norm_cfa[cy * u.width + cx];
}

fn load_green(x: i32, y: i32) -> f32 {
    let cx = u32(mirror_coord(x, i32(u.width)));
    let cy = u32(mirror_coord(y, i32(u.height)));
    return green_plane[cy * u.width + cx];
}

// Pass 1: Unpack R16Uint CFA sensor samples with black/white subtraction into normalized [0, 1+] float plane.
@compute @workgroup_size(16, 16, 1)
fn unpack_black_white(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    if (u.sensor_mode == 2u) {
        // Pre-populated 3-channel LinearRaw in rgb_plane; copy luma/green proxy.
        green_plane[idx] = rgb_plane[idx].y;
        return;
    }

    let sx = min(u.crop_x + gid.x, u.raw_width - 1u);
    let sy = min(u.crop_y + gid.y, u.raw_height - 1u);
    let raw_dn = f32(textureLoad(cfa_tex, vec2<i32>(i32(sx), i32(sy)), 0).r);
    let col = cfa_color(i32(gid.x), i32(gid.y));
    let blk = black_at(gid.x, gid.y, col);
    let wht = max(vec4_f32_lane(u.white_per_color, min(col, 3u)), blk + 1.0);
    let norm = max((raw_dn - blk) / (wht - blk), 0.0);
    norm_cfa[idx] = norm;
    if (col == 1u) {
        green_plane[idx] = norm;
    }
}

// Pass 2A (Bayer): Ratio-Corrected Demosaicing (RCD) directional Green pass.
@compute @workgroup_size(16, 16, 1)
fn demosaic_bayer_rcd_green(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * u.width + gid.x;
    let col = cfa_color(x, y);
    let c0 = load_norm(x, y);
    if (col == 1u) {
        green_plane[idx] = c0;
        return;
    }

    // Cardinal samples up to radius 4 for RCD directional variance + Hamilton-Adams / low-pass ratio
    let w1 = load_norm(x - 1, y);
    let e1 = load_norm(x + 1, y);
    let n1 = load_norm(x, y - 1);
    let s1 = load_norm(x, y + 1);

    let w2 = load_norm(x - 2, y);
    let e2 = load_norm(x + 2, y);
    let n2 = load_norm(x, y - 2);
    let s2 = load_norm(x, y + 2);

    let w3 = load_norm(x - 3, y);
    let e3 = load_norm(x + 3, y);
    let n3 = load_norm(x, y - 3);
    let s3 = load_norm(x, y + 3);

    let w4 = load_norm(x - 4, y);
    let e4 = load_norm(x + 4, y);
    let n4 = load_norm(x, y - 4);
    let s4 = load_norm(x, y + 4);

    let eps = 1e-5;
    // Vertical gradient (high on horizontal edges -> favors horizontal interpolation)
    let dv = abs(n1 - s1)
        + abs(2.0 * c0 - n2 - s2)
        + 0.5 * (abs(n1 - n3) + abs(s1 - s3))
        + 0.25 * (abs(c0 - n4) + abs(c0 - s4));
    // Horizontal gradient (high on vertical edges -> favors vertical interpolation)
    let dh = abs(w1 - e1)
        + abs(2.0 * c0 - w2 - e2)
        + 0.5 * (abs(w1 - w3) + abs(e1 - e3))
        + 0.25 * (abs(c0 - w4) + abs(c0 - e4));

    // Low-pass filtered color ratios (RCD core idea) blended with second-derivative correction
    let lpf_c = max(0.5 * c0 + 0.125 * (w2 + e2 + n2 + s2), eps);
    let lpf_w = max(0.25 * (c0 + w2) + 0.125 * (load_norm(x - 1, y - 1) + load_norm(x - 1, y + 1) + w1 * 2.0), eps);
    let lpf_e = max(0.25 * (c0 + e2) + 0.125 * (load_norm(x + 1, y - 1) + load_norm(x + 1, y + 1) + e1 * 2.0), eps);
    let lpf_n = max(0.25 * (c0 + n2) + 0.125 * (load_norm(x - 1, y - 1) + load_norm(x + 1, y - 1) + n1 * 2.0), eps);
    let lpf_s = max(0.25 * (c0 + s2) + 0.125 * (load_norm(x - 1, y + 1) + load_norm(x + 1, y + 1) + s1 * 2.0), eps);

    let ha_h = 0.5 * (w1 + e1) + 0.25 * (2.0 * c0 - w2 - e2);
    let ha_v = 0.5 * (n1 + s1) + 0.25 * (2.0 * c0 - n2 - s2);
    let rcd_h = 0.5 * (w1 * clamp(lpf_c / lpf_w, 0.5, 2.0) + e1 * clamp(lpf_c / lpf_e, 0.5, 2.0));
    let rcd_v = 0.5 * (n1 * clamp(lpf_c / lpf_n, 0.5, 2.0) + s1 * clamp(lpf_c / lpf_s, 0.5, 2.0));

    let g_h = 0.5 * (ha_h + rcd_h);
    let g_v = 0.5 * (ha_v + rcd_v);

    let wh = dv / (dv + dh + eps);
    let g_est = mix(g_v, g_h, wh);
    let lo_nb = min(min(w1, e1), min(n1, s1));
    let hi_nb = max(max(w1, e1), max(n1, s1));
    // Guard against overshoot while allowing mild natural peak recovery
    green_plane[idx] = max(clamp(g_est, lo_nb * 0.85, hi_nb * 1.15), 0.0);
}

// Pass 2B (Bayer): RCD Red & Blue reconstruction using full-resolution Green plane.
@compute @workgroup_size(16, 16, 1)
fn demosaic_bayer_rcd(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * u.width + gid.x;
    let col = cfa_color(x, y);
    let g0 = load_green(x, y);
    let c0 = load_norm(x, y);

    var r = 0.0;
    var g = g0;
    var b = 0.0;

    if (col == 0u || col == 2u) {
        // At R or B site: interpolate the opposite chroma channel along PQ diagonals
        let nw_c = load_norm(x - 1, y - 1);
        let se_c = load_norm(x + 1, y + 1);
        let ne_c = load_norm(x + 1, y - 1);
        let sw_c = load_norm(x - 1, y + 1);

        let nw_g = load_green(x - 1, y - 1);
        let se_g = load_green(x + 1, y + 1);
        let ne_g = load_green(x + 1, y - 1);
        let sw_g = load_green(x - 1, y + 1);

        let dp = abs(nw_c - se_c) + abs(nw_g - se_g) + 1e-5;
        let dq = abs(ne_c - sw_c) + abs(ne_g - sw_g) + 1e-5;

        let opp_p = g0 + 0.5 * ((nw_c - nw_g) + (se_c - se_g));
        let opp_q = g0 + 0.5 * ((ne_c - ne_g) + (sw_c - sw_g));
        let opp = max((dq * opp_p + dp * opp_q) / (dp + dq), 0.0);

        if (col == 0u) {
            r = c0;
            b = opp;
        } else {
            r = opp;
            b = c0;
        }
    } else {
        // At G site: one of R/B is horizontal, the other is vertical
        let h_col = cfa_color(x + 1, y);
        let h_diff = 0.5 * ((load_norm(x - 1, y) - load_green(x - 1, y))
                          + (load_norm(x + 1, y) - load_green(x + 1, y)));
        let v_diff = 0.5 * ((load_norm(x, y - 1) - load_green(x, y - 1))
                          + (load_norm(x, y + 1) - load_green(x, y + 1)));
        let ch_val = max(g0 + h_diff, 0.0);
        let cv_val = max(g0 + v_diff, 0.0);
        if (h_col == 0u) {
            r = ch_val;
            b = cv_val;
        } else {
            r = cv_val;
            b = ch_val;
        }
    }

    rgb_plane[idx] = vec4<f32>(r, g, b, max(max(r, g), b));
}

// Pass 2A (X-Trans): Directional Green interpolation on 6x6 Fujifilm X-Trans lattice.
@compute @workgroup_size(16, 16, 1)
fn demosaic_xtrans_green(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * u.width + gid.x;
    if (cfa_color(x, y) == 1u) {
        green_plane[idx] = load_norm(x, y);
        return;
    }

    let c0 = load_norm(x, y);
    // Collect directional Green estimates along 4 axes (H, V, D1, D2)
    let dirs = array<vec2<i32>, 4>(
        vec2<i32>(1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(1, 1),
        vec2<i32>(1, -1)
    );

    var w_sum = 0.0;
    var g_sum = 0.0;
    for (var d = 0u; d < 4u; d = d + 1u) {
        let step = dirs[d];
        var g_acc = 0.0;
        var g_wt = 0.0;
        for (var k = -2; k <= 2; k = k + 1) {
            if (k != 0) {
                let nx = x + step.x * k;
                let ny = y + step.y * k;
                if (cfa_color(nx, ny) == 1u) {
                    let dist_w = select(0.35, 1.0, abs(k) == 1);
                    g_acc = g_acc + load_norm(nx, ny) * dist_w;
                    g_wt = g_wt + dist_w;
                }
            }
        }
        if (g_wt > 0.0) {
            let p1 = load_norm(x + step.x, y + step.y);
            let m1 = load_norm(x - step.x, y - step.y);
            let p2 = load_norm(x + step.x * 2, y + step.y * 2);
            let m2 = load_norm(x - step.x * 2, y - step.y * 2);
            let grad = abs(p1 - m1) + 0.5 * abs(2.0 * c0 - p2 - m2) + 1e-4;
            let dir_w = 1.0 / (grad * grad + 1e-6);
            let g_dir = g_acc / g_wt + 0.125 * (2.0 * c0 - p2 - m2);
            g_sum = g_sum + max(g_dir, 0.0) * dir_w;
            w_sum = w_sum + dir_w;
        }
    }

    green_plane[idx] = select(c0, g_sum / w_sum, w_sum > 0.0);
}

// Pass 2B (X-Trans): Edge-aware Markesteijn 5x5 chroma-difference R/B reconstruction.
@compute @workgroup_size(16, 16, 1)
fn demosaic_xtrans_markesteijn(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let x = i32(gid.x);
    let y = i32(gid.y);
    let idx = gid.y * u.width + gid.x;
    let col = cfa_color(x, y);
    let g0 = load_green(x, y);
    let c0 = load_norm(x, y);

    var r_diff_sum = 0.0;
    var r_w_sum = 0.0;
    var b_diff_sum = 0.0;
    var b_w_sum = 0.0;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
            let nx = x + dx;
            let ny = y + dy;
            let ncol = cfa_color(nx, ny);
            if (ncol == 0u || ncol == 2u) {
                let ng = load_green(nx, ny);
                let nc = load_norm(nx, ny);
                let r2 = f32(dx * dx + dy * dy);
                let spatial_w = exp(-0.45 * r2);
                let edge_w = 1.0 / (1.0 + 28.0 * abs(ng - g0));
                let w = spatial_w * edge_w;
                if (ncol == 0u) {
                    r_diff_sum = r_diff_sum + (nc - ng) * w;
                    r_w_sum = r_w_sum + w;
                } else {
                    b_diff_sum = b_diff_sum + (nc - ng) * w;
                    b_w_sum = b_w_sum + w;
                }
            }
        }
    }

    var r = select(g0, max(g0 + r_diff_sum / r_w_sum, 0.0), r_w_sum > 0.0);
    var b = select(g0, max(g0 + b_diff_sum / b_w_sum, 0.0), b_w_sum > 0.0);
    if (col == 0u) {
        r = c0;
    } else if (col == 2u) {
        b = c0;
    }

    rgb_plane[idx] = vec4<f32>(r, g0, b, max(max(r, g0), b));
}

// Pass 3: Unclipped highlight headroom reconstruction (`raw_headroom.cpp` + opposing-channel propagation).
@compute @workgroup_size(16, 16, 1)
fn raw_headroom_reconstruct(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }
    let idx = gid.y * u.width + gid.x;
    let cam = rgb_plane[idx].xyz;
    let wb = u.wb_norm.xyz;

    // Max-normalized WB keeps unclipped channels <= 1.0 before exposure_restore (= 1 / min_wb)
    var w_rgb = cam * wb;
    let clip_lo = 0.96;
    let clip_hi = 0.996;
    let sat_mask = smoothstep(vec3<f32>(clip_lo), vec3<f32>(clip_hi), cam);
    let sat_sum = sat_mask.x + sat_mask.y + sat_mask.z;

    if (sat_sum > 0.0 && sat_sum < 2.95) {
        // Propagate luminance from unclipped channels so single-channel sensor saturation never turns magenta
        let unsat_w = vec3<f32>(1.0) - sat_mask;
        let unsat_mean = (w_rgb.x * unsat_w.x + w_rgb.y * unsat_w.y + w_rgb.z * unsat_w.z)
            / max(unsat_w.x + unsat_w.y + unsat_w.z, 1e-4);
        w_rgb.x = mix(w_rgb.x, max(w_rgb.x, unsat_mean), sat_mask.x);
        w_rgb.y = mix(w_rgb.y, max(w_rgb.y, unsat_mean), sat_mask.y);
        w_rgb.z = mix(w_rgb.z, max(w_rgb.z, unsat_mean), sat_mask.z);
    } else if (sat_sum >= 2.95) {
        let peak = max(max(w_rgb.x, w_rgb.y), w_rgb.z);
        w_rgb = mix(w_rgb, vec3<f32>(peak), (sat_sum - 2.95) / 0.05);
    }

    rgb_plane[idx] = vec4<f32>(w_rgb * u.exposure_restore, 1.0);
}

// Maps upright output coordinate (ox, oy) in [0..upright_w, 0..upright_h] back to sensor (sx, sy)
fn upright_to_sensor(ox: u32, oy: u32, upright_w: u32, upright_h: u32) -> vec2<u32> {
    let w_m1 = max(u.width, 1u) - 1u;
    let h_m1 = max(u.height, 1u) - 1u;
    switch (u.orientation_code) {
        case 2u: { return vec2<u32>(w_m1 - ox, oy); }                 // HorizontalFlip
        case 3u: { return vec2<u32>(w_m1 - ox, h_m1 - oy); }          // Rotate180
        case 4u: { return vec2<u32>(ox, h_m1 - oy); }                 // VerticalFlip
        case 5u: { return vec2<u32>(oy, ox); }                        // Transpose
        case 6u: { return vec2<u32>(oy, h_m1 - ox); }                 // Rotate90 CW
        case 7u: { return vec2<u32>(w_m1 - oy, h_m1 - ox); }          // Transverse
        case 8u: { return vec2<u32>(w_m1 - oy, ox); }                 // Rotate270 CW
        default: { return vec2<u32>(ox, oy); }                        // Normal (1)
    }
}

fn apply_raw_black_repair(prophoto: vec3<f32>) -> vec3<f32> {
    let top = u.pedestal_rec2020.w;
    if (top <= 1e-5) {
        return prophoto;
    }
    // ProPhoto D50 -> Rec.2020 D65 (linear) for RawBlack pedestal + log2 smoothstep neutral fade
    let r2020 = vec3<f32>(
        dot(vec3<f32>(1.148955, -0.104592, -0.044363), prophoto),
        dot(vec3<f32>(0.025910,  0.961248,  0.012842), prophoto),
        dot(vec3<f32>(0.004416, -0.017605,  1.013189), prophoto)
    ) + u.pedestal_rec2020.xyz;

    let lum_w = vec3<f32>(0.2627, 0.6780, 0.0593);
    let y = dot(lum_w, r2020);
    let lo = log2(4.0 * top);
    let hi = log2(64.0 * top);
    let t = select(0.0, clamp((log2(max(y, 1e-12)) - lo) / (hi - lo), 0.0, 1.0), y > 0.0);
    let share = t * t * (3.0 - 2.0 * t);
    let repaired = vec3<f32>(y) + (r2020 - vec3<f32>(y)) * share;

    // Back from linear Rec.2020 to linear ProPhoto RGB
    return vec3<f32>(
        dot(vec3<f32>( 0.872665, 0.095620, 0.031715), repaired),
        dot(vec3<f32>(-0.023572, 1.037949, -0.014377), repaired),
        dot(vec3<f32>(-0.004210, 0.017602, 0.986608), repaired)
    );
}

// Pass 4: Camera RGB -> CAT16 WB -> Linear ProPhoto RGB (`Rgba16Float`), with orientation & area downsample.
@compute @workgroup_size(16, 16, 1)
fn cam_to_prophoto_cat16(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.out_width || gid.y >= u.out_height) {
        return;
    }

    let transposed = u.orientation_code >= 5u && u.orientation_code <= 8u;
    let upright_w = select(u.width, u.height, transposed);
    let upright_h = select(u.height, u.width, transposed);

    var acc = vec3<f32>(0.0);
    var w_total = 0.0;

    if (u.out_width == upright_w && u.out_height == upright_h) {
        let s = upright_to_sensor(gid.x, gid.y, upright_w, upright_h);
        acc = rgb_plane[s.y * u.width + s.x].xyz;
        w_total = 1.0;
    } else {
        // Exact box-footprint area average when downsampling to max_long_edge (anti-aliased, energy-conserving)
        let sx0 = f32(gid.x) * f32(upright_w) / f32(u.out_width);
        let sx1 = f32(gid.x + 1u) * f32(upright_w) / f32(u.out_width);
        let sy0 = f32(gid.y) * f32(upright_h) / f32(u.out_height);
        let sy1 = f32(gid.y + 1u) * f32(upright_h) / f32(u.out_height);

        let ix0 = u32(floor(sx0));
        let ix1 = min(u32(ceil(sx1)), upright_w);
        let iy0 = u32(floor(sy0));
        let iy1 = min(u32(ceil(sy1)), upright_h);

        for (var uy = iy0; uy < iy1; uy = uy + 1u) {
            let wy = min(f32(uy + 1u), sy1) - max(f32(uy), sy0);
            for (var ux = ix0; ux < ix1; ux = ux + 1u) {
                let wx = min(f32(ux + 1u), sx1) - max(f32(ux), sx0);
                let w = max(wx * wy, 1e-5);
                let s = upright_to_sensor(ux, uy, upright_w, upright_h);
                acc = acc + rgb_plane[s.y * u.width + s.x].xyz * w;
                w_total = w_total + w;
            }
        }
        acc = acc / max(w_total, 1e-6);
    }

    var prophoto = vec3<f32>(
        dot(u.cam_to_prophoto_r0.xyz, acc),
        dot(u.cam_to_prophoto_r1.xyz, acc),
        dot(u.cam_to_prophoto_r2.xyz, acc)
    ) * u.exposure_scale;

    prophoto = apply_raw_black_repair(prophoto);
    // Clamp extreme negative sensor noise slightly at -0.05 while preserving full positive f16 HDR headroom up to 65504
    prophoto = clamp(prophoto, vec3<f32>(-0.05), vec3<f32>(65000.0));

    textureStore(out_prophoto, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(prophoto, 1.0));
}
