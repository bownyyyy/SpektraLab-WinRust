// spk_print_scan.wgsl -- Stage 1B Darkroom Print, Scan, Gamut & Output Pipeline:
//   * Branch A (`DI`): `spk_spectral_epilogue` + `spk_di_encode` (Cineon + Oklab blue-sector window)
//   * Branch B (`Minilab`): `spk_minilab` (`65^3` trilinear LUT + live enlarger + optical toe guard)
//   * Branch C (`Optical`): `spk_mask_reduce` + `spk_mask_epilogue` (Contrast Mask), `spk_print_exposure`,
//     `spk_scan_hdr_expand` (Slide HDR), `spk_negative_hue`, and `spk_print_fused`
//   * Preview LUT: `spk_lut3d_trilinear` (`33^3` P3 LUT) & `spk_di_normalise`
//   * Epilogue: `spk_bw_correct`, `spk_glare_add`, `spk_cam16ucs_compress` / `spk_xyz_cam16_compress`,
//     `spk_edr`, and `spk_cctf_encode_matrix`.
// Concatenated after `spk_common.wgsl`.

// --- Spectral Integral (`spk_spectral_epilogue`) ---
// `s0`: cmy, `s1`: packed `(chd, base, ixs)`, `dst0`: out
// iv[0..6] = (pixels, nl, mode, chd_off, base_off, ixs_off)
// fv[0] = gain[0..3], fv[1] = offset[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_spectral_epilogue(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let nl = ui(1u);
    let mode = ui(2u);
    let chd_off = ui(3u);
    let base_off = ui(4u);
    let ixs_off = ui(5u);
    let c0 = s0[3u * i];
    let c1 = s0[3u * i + 1u];
    let c2 = s0[3u * i + 2u];
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    for (var l = 0u; l < nl; l += 1u) {
        let d = c0 * s1[chd_off + 3u * l] + c1 * s1[chd_off + 3u * l + 1u] + c2 * s1[chd_off + 3u * l + 2u] + s1[base_off + l];
        let t = exp2(-d * SPK_LOG2_10);
        a0 += t * s1[ixs_off + 3u * l];
        a1 += t * s1[ixs_off + 3u * l + 1u];
        a2 += t * s1[ixs_off + 3u * l + 2u];
    }
    var v0 = max(a0 * u.fv[0].x + u.fv[1].x, 0.0) + 1e-10;
    var v1 = max(a1 * u.fv[0].y + u.fv[1].y, 0.0) + 1e-10;
    var v2 = max(a2 * u.fv[0].z + u.fv[1].z, 0.0) + 1e-10;
    if (mode == 0u) {
        v0 = spk_log10(v0);
        v1 = spk_log10(v1);
        v2 = spk_log10(v2);
    }
    dst0[3u * i] = v0;
    dst0[3u * i + 1u] = v1;
    dst0[3u * i + 2u] = v2;
}

// --- Slide HDR Expand (`spk_scan_hdr_expand`) ---
// `s0`: cmy, `dst0`: out; iv[0].x = pixels; fv[0..2] = (dk0, s0, dk1, s1), (dk2, s2, 0, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_scan_hdr_expand(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    for (var c = 0u; c < 3u; c += 1u) {
        let v = s0[3u * i + c];
        let dk = uf(2u * c);
        let sc = uf(2u * c + 1u);
        if (v < dk) {
            dst0[3u * i + c] = dk - (dk - v) * sc;
        } else {
            dst0[3u * i + c] = v;
        }
    }
}

// --- Print Exposure (`spk_print_exposure`) ---
// `s0`: x, `dst0`: out; iv[0].x = elements; fv[0] = k[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_print_exposure(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let raw = exp2(s0[i] * SPK_LOG2_10) * u.fv[0][i % 3u];
    dst0[i] = spk_log10(max(raw, 0.0) + 1e-10);
}

// --- Digital Intermediate (`spk_di_encode`, `spk_di_cineon_log`, `spk_di_normalise`) ---
// `s0`: positive, `dst0`: out; iv[0].x = pixels, iv[0].y = linear_only (1u skips Cineon log for overscan light); fv[0..11] = p[0..42] (`uf(0u..42u)`)
@compute @workgroup_size(256, 1, 1)
fn spk_di_encode(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let off = vec3<f32>(uf(9u), uf(10u), uf(11u));
    var pos = vec3<f32>(
        spk_exp10(s0[3u * i] + off.x),
        spk_exp10(s0[3u * i + 1u] + off.y),
        spk_exp10(s0[3u * i + 2u] + off.z),
    );
    pos -= vec3<f32>(uf(40u)) * vec3<f32>(spk_exp10(off.x), spk_exp10(off.y), spk_exp10(off.z));
    var lin = vec3<f32>(
        pos.x * uf(0u) + pos.y * uf(3u) + pos.z * uf(6u),
        pos.x * uf(1u) + pos.y * uf(4u) + pos.z * uf(7u),
        pos.x * uf(2u) + pos.y * uf(5u) + pos.z * uf(8u),
    );
    if (uf(30u) != 0.0) {
        var lms = vec3<f32>(
            uf(12u) * lin.x + uf(13u) * lin.y + uf(14u) * lin.z,
            uf(15u) * lin.x + uf(16u) * lin.y + uf(17u) * lin.z,
            uf(18u) * lin.x + uf(19u) * lin.y + uf(20u) * lin.z,
        );
        lms = vec3<f32>(
            spk_pow_pos(max(lms.x, 0.0), 1.0 / 3.0),
            spk_pow_pos(max(lms.y, 0.0), 1.0 / 3.0),
            spk_pow_pos(max(lms.z, 0.0), 1.0 / 3.0),
        );
        let l_ok = 0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z;
        var a = 1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z;
        var b = 0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z;
        let c_ok = sqrt(a * a + b * b);
        let h = spk_atan2(b, a) * 57.29577951308232;
        let d_raw = (h - uf(33u) + 540.0) % 360.0;
        var d_wrap = d_raw;
        if (d_wrap < 0.0) {
            d_wrap += 360.0;
        }
        let d = d_wrap - 180.0;
        var w = 0.0;
        let hw = uf(34u);
        if (abs(d) < hw) {
            w = 0.5 * (1.0 + cos(3.14159265358979 * d / hw));
        }
        let g = clamp((c_ok - uf(35u)) / (uf(36u) - uf(35u)), 0.0, 1.0);
        w *= g * g * (3.0 - 2.0 * g);
        if (w > 0.0) {
            let h2 = (h + w * uf(31u)) * 0.017453292519943295;
            let c2 = c_ok * (1.0 + w * (uf(32u) - 1.0));
            a = c2 * cos(h2);
            b = c2 * sin(h2);
            let l_p = vec3<f32>(
                l_ok + 0.3963377774 * a + 0.2158037573 * b,
                l_ok - 0.1055613458 * a - 0.0638541728 * b,
                l_ok - 0.0894841775 * a - 1.2914855480 * b,
            );
            lms = l_p * l_p * l_p;
            lin = vec3<f32>(
                uf(21u) * lms.x + uf(22u) * lms.y + uf(23u) * lms.z,
                uf(24u) * lms.x + uf(25u) * lms.y + uf(26u) * lms.z,
                uf(27u) * lms.x + uf(28u) * lms.y + uf(29u) * lms.z,
            );
        }
    }
    if (ui(1u) != 0u) {
        dst0[3u * i] = lin.x;
        dst0[3u * i + 1u] = lin.y;
        dst0[3u * i + 2u] = lin.z;
        return;
    }
    let blk = uf(41u);
    let v_clamped = max(lin, vec3<f32>(0.0)) * (1.0 - blk) + vec3<f32>(blk);
    let log_v = vec3<f32>(spk_log10(v_clamped.x), spk_log10(v_clamped.y), spk_log10(v_clamped.z));
    let code = clamp((vec3<f32>(uf(37u)) + uf(38u) * log_v) / uf(39u), vec3<f32>(0.0), vec3<f32>(1.0));
    dst0[3u * i] = code.x;
    dst0[3u * i + 1u] = code.y;
    dst0[3u * i + 2u] = code.z;
}

// `s0`: linear ProPhoto RGB, `dst0`: normalized 10-bit Cineon Log [0, 1]
// iv[0].x = pixels; fv[0] = (white_code=685, per_decade=300, max_code=1023, blk_offset)
@compute @workgroup_size(256, 1, 1)
fn spk_di_cineon_log(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let lin = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]);
    let blk = u.fv[0].w;
    let v_clamped = max(lin, vec3<f32>(0.0)) * (1.0 - blk) + vec3<f32>(blk);
    let log_v = vec3<f32>(spk_log10(v_clamped.x), spk_log10(v_clamped.y), spk_log10(v_clamped.z));
    let code = clamp((vec3<f32>(u.fv[0].x) + u.fv[0].y * log_v) / u.fv[0].z, vec3<f32>(0.0), vec3<f32>(1.0));
    dst0[3u * i] = code.x;
    dst0[3u * i + 1u] = code.y;
    dst0[3u * i + 2u] = code.z;
}

// --- 33^3 Stock-Preview LUT (`spk_lut3d_trilinear`) & `spk_di_normalise` ---
// `s0`: density, `s1`: lut (`S*S*S*3`), `dst0`: out
// iv[0..2] = (pixels, S); fv[0] = lo[0..3], fv[1] = inv_span[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_lut3d_trilinear(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let gid = flat_gid(gid3, nwgs);
    let n = ui(0u);
    let s_side = ui(1u);
    if (gid >= n) {
        return;
    }
    let fs = f32(s_side - 1u);
    let c0 = clamp((s0[3u * gid] - u.fv[0].x) * u.fv[1].x, 0.0, 1.0) * fs;
    let c1 = clamp((s0[3u * gid + 1u] - u.fv[0].y) * u.fv[1].y, 0.0, 1.0) * fs;
    let c2 = clamp((s0[3u * gid + 2u] - u.fv[0].z) * u.fv[1].z, 0.0, 1.0) * fs;
    let i0 = u32(floor(c0));
    let j0 = u32(floor(c1));
    let k0 = u32(floor(c2));
    let fx = c0 - f32(i0);
    let fy = c1 - f32(j0);
    let fz = c2 - f32(k0);
    let i1 = min(i0 + 1u, s_side - 1u);
    let j1 = min(j0 + 1u, s_side - 1u);
    let k1 = min(k0 + 1u, s_side - 1u);

    let b00 = ((i0 * s_side + j0) * s_side) * 3u;
    let b01 = ((i0 * s_side + j1) * s_side) * 3u;
    let b10 = ((i1 * s_side + j0) * s_side) * 3u;
    let b11 = ((i1 * s_side + j1) * s_side) * 3u;
    let k0o = k0 * 3u;
    let k1o = k1 * 3u;

    let w0 = 1.0 - fx;
    let w1 = fx;
    let v0 = 1.0 - fy;
    let v1 = fy;
    let u0 = 1.0 - fz;
    let u1 = fz;

    for (var ch = 0u; ch < 3u; ch += 1u) {
        let c00 = s1[b00 + k0o + ch] * u0 + s1[b00 + k1o + ch] * u1;
        let c01 = s1[b01 + k0o + ch] * u0 + s1[b01 + k1o + ch] * u1;
        let c10 = s1[b10 + k0o + ch] * u0 + s1[b10 + k1o + ch] * u1;
        let c11 = s1[b11 + k0o + ch] * u0 + s1[b11 + k1o + ch] * u1;
        dst0[3u * gid + ch] = (c00 * v0 + c01 * v1) * w0 + (c10 * v0 + c11 * v1) * w1;
    }
}

@compute @workgroup_size(256, 1, 1)
fn spk_di_normalise(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let c = i % 3u;
    dst0[i] = clamp((s0[i] - u.fv[0][c]) * u.fv[1][c], 0.0, 1.0);
}

// --- Branch B: `65^3` Minilab (`spk_minilab` w/ live enlarger + optical toe guard) ---
// `s0`: cmy, `s1`: minilab lut (`65*65*65*3`), `s2`: packed `(di_chd, di_base, di_ixs, di_xa, di_inv, di_y, p_chd, p_base, p_ixs, p_xa, p_inv, p_y)`
// `dst0`: out
// iv[0..6] = (pixels, di_nl, di_K, side, p_nl, p_K)
// iv[6..18] = 12 offsets into `s2`:
//   6: di_chd, 7: di_base, 8: di_ixs, 9: di_xa, 10: di_inv, 11: di_y,
//   12: p_chd, 13: p_base, 14: p_ixs, 15: p_xa, 16: p_inv, 17: p_y
// fv[0..2] = ep[0..6] (live enlarger gain[3], offset[3])
// fv[2..5] = pe[0..9] (optical print gain[3], offset[3], exposure_gain[3])
// fv[5..7] = lo_guard[0..5] (lo0, lo1, lo2, toe_start, toe_inv_width)
// fv[7]    = inv_span[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_minilab(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let n = ui(0u);
    if (i >= n) {
        return;
    }
    let nl = ui(1u);
    let di_k = ui(2u);
    let s_side = ui(3u);
    let c0_neg = s0[3u * i];
    let c1_neg = s0[3u * i + 1u];
    let c2_neg = s0[3u * i + 2u];

    let di_chd = ui(6u);
    let di_base = ui(7u);
    let di_ixs = ui(8u);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    for (var l = 0u; l < nl; l += 1u) {
        let d = c0_neg * s2[di_chd + 3u * l] + c1_neg * s2[di_chd + 3u * l + 1u] + c2_neg * s2[di_chd + 3u * l + 2u] + s2[di_base + l];
        let t = exp2(-d * SPK_LOG2_10);
        a0 += t * s2[di_ixs + 3u * l];
        a1 += t * s2[di_ixs + 3u * l + 1u];
        a2 += t * s2[di_ixs + 3u * l + 2u];
    }
    let v0 = spk_log10(max(a0 * uf(0u) + uf(3u), 0.0) + 1e-10);
    let v1 = spk_log10(max(a1 * uf(1u) + uf(4u), 0.0) + 1e-10);
    let v2 = spk_log10(max(a2 * uf(2u) + uf(5u), 0.0) + 1e-10);

    let di_xa = ui(9u);
    let di_inv = ui(10u);
    let di_y = ui(11u);
    let pos0 = interp_channel_s2(di_xa, di_inv, di_y, di_k, 0u, v0);
    let pos1 = interp_channel_s2(di_xa, di_inv, di_y, di_k, 1u, v1);
    let pos2 = interp_channel_s2(di_xa, di_inv, di_y, di_k, 2u, v2);

    var guard = 1.0;
    var optical = array<f32, 3>(0.0, 0.0, 0.0);
    let lo_start = uf(23u);
    let lo_inv_w = uf(24u);
    if (lo_inv_w > 0.0) {
        let m = (pos0 + pos1 + pos2) * (1.0 / 3.0);
        guard = clamp((m - uf(21u) - lo_start) * lo_inv_w, 0.0, 1.0);
        if (guard < 1.0) {
            guard = guard * guard * (3.0 - 2.0 * guard);
            let pl = ui(4u);
            let pk = ui(5u);
            let pchd = ui(12u);
            let pbase = ui(13u);
            let pixs = ui(14u);
            var b0 = 0.0;
            var b1 = 0.0;
            var b2 = 0.0;
            for (var l = 0u; l < pl; l += 1u) {
                let d = c0_neg * s2[pchd + 3u * l] + c1_neg * s2[pchd + 3u * l + 1u] + c2_neg * s2[pchd + 3u * l + 2u] + s2[pbase + l];
                let t = exp2(-d * SPK_LOG2_10);
                b0 += t * s2[pixs + 3u * l];
                b1 += t * s2[pixs + 3u * l + 1u];
                b2 += t * s2[pixs + 3u * l + 2u];
            }
            var w0 = spk_log10(max(b0 * uf(8u) + uf(11u), 0.0) + 1e-10);
            var w1 = spk_log10(max(b1 * uf(9u) + uf(12u), 0.0) + 1e-10);
            var w2 = spk_log10(max(b2 * uf(10u) + uf(13u), 0.0) + 1e-10);
            w0 = spk_log10(max(exp2(w0 * SPK_LOG2_10) * uf(14u), 0.0) + 1e-10);
            w1 = spk_log10(max(exp2(w1 * SPK_LOG2_10) * uf(15u), 0.0) + 1e-10);
            w2 = spk_log10(max(exp2(w2 * SPK_LOG2_10) * uf(16u), 0.0) + 1e-10);
            let pxa = ui(15u);
            let pinv = ui(16u);
            let py = ui(17u);
            optical[0] = interp_channel_s2(pxa, pinv, py, pk, 0u, w0);
            optical[1] = interp_channel_s2(pxa, pinv, py, pk, 1u, w1);
            optical[2] = interp_channel_s2(pxa, pinv, py, pk, 2u, w2);
        }
    }
    if (guard <= 0.0) {
        dst0[3u * i] = optical[0];
        dst0[3u * i + 1u] = optical[1];
        dst0[3u * i + 2u] = optical[2];
        return;
    }

    let fs = f32(s_side - 1u);
    let c0 = clamp((pos0 - uf(20u)) * u.fv[7].x, 0.0, 1.0) * fs;
    let c1 = clamp((pos1 - uf(21u)) * u.fv[7].y, 0.0, 1.0) * fs;
    let c2 = clamp((pos2 - uf(22u)) * u.fv[7].z, 0.0, 1.0) * fs;
    let i0 = u32(floor(c0));
    let j0 = u32(floor(c1));
    let k0 = u32(floor(c2));
    let fx = c0 - f32(i0);
    let fy = c1 - f32(j0);
    let fz = c2 - f32(k0);
    let i1 = min(i0 + 1u, s_side - 1u);
    let j1 = min(j0 + 1u, s_side - 1u);
    let k1 = min(k0 + 1u, s_side - 1u);

    let b00 = ((i0 * s_side + j0) * s_side) * 3u;
    let b01 = ((i0 * s_side + j1) * s_side) * 3u;
    let b10 = ((i1 * s_side + j0) * s_side) * 3u;
    let b11 = ((i1 * s_side + j1) * s_side) * 3u;
    let k0o = k0 * 3u;
    let k1o = k1 * 3u;

    let w0 = 1.0 - fx;
    let w1 = fx;
    let v0_w = 1.0 - fy;
    let v1_w = fy;
    let u0 = 1.0 - fz;
    let u1 = fz;

    for (var ch = 0u; ch < 3u; ch += 1u) {
        let c00 = s1[b00 + k0o + ch] * u0 + s1[b00 + k1o + ch] * u1;
        let c01 = s1[b01 + k0o + ch] * u0 + s1[b01 + k1o + ch] * u1;
        let c10 = s1[b10 + k0o + ch] * u0 + s1[b10 + k1o + ch] * u1;
        let c11 = s1[b11 + k0o + ch] * u0 + s1[b11 + k1o + ch] * u1;
        let table = (c00 * v0_w + c01 * v1_w) * w0 + (c10 * v0_w + c11 * v1_w) * w1;
        if (guard < 1.0) {
            dst0[3u * i + ch] = optical[ch] + guard * (table - optical[ch]);
        } else {
            dst0[3u * i + ch] = table;
        }
    }
}

// --- Virtual Contrast Mask (`spk_mask_reduce`, `spk_mask_epilogue`) ---
// `s0`: cmy, `s1`: packed `(chd, base, ixs)`, `s2`: coef (`2 * gw * gh`), `dst0`: out
// `fv[0..4]` = `p[0..16]` (`uf(0u..16u)`)
fn mask_image_exposure(i: u32, chd_off: u32, base_off: u32, ixs_off: u32, nl: u32) -> vec3<f32> {
    let c0 = s0[3u * i];
    let c1 = s0[3u * i + 1u];
    let c2 = s0[3u * i + 2u];
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    for (var l = 0u; l < nl; l += 1u) {
        let d = c0 * s1[chd_off + 3u * l] + c1 * s1[chd_off + 3u * l + 1u] + c2 * s1[chd_off + 3u * l + 2u] + s1[base_off + l];
        let t = exp2(-d * SPK_LOG2_10);
        a0 += t * s1[ixs_off + 3u * l];
        a1 += t * s1[ixs_off + 3u * l + 1u];
        a2 += t * s1[ixs_off + 3u * l + 2u];
    }
    return vec3<f32>(a0 * uf(0u), a1 * uf(1u), a2 * uf(2u));
}

fn mask_x(a: vec3<f32>) -> f32 {
    var s = 0.0;
    for (var c = 0u; c < 3u; c += 1u) {
        let r = max(a[c] * uf(3u + c), 0.0);
        var lg = -20.0;
        if (r > exp2(-20.0)) {
            lg = max(log2(r), -20.0);
        }
        s += lg;
    }
    return s * (1.0 / 3.0);
}

fn mask_g(d: f32, h: f32) -> f32 {
    return d * h * inverseSqrt(h * h + d * d);
}

fn mask_delta(b: f32) -> f32 {
    var delta = 0.0;
    if (uf(11u) != 0.0 && b < uf(9u)) {
        let d = uf(9u) - b;
        delta = d - mask_g(d, uf(10u));
    } else if (uf(14u) != 0.0 && b > uf(12u)) {
        let d = b - uf(12u);
        delta = mask_g(d, uf(13u)) - d;
    }
    let lim = uf(15u);
    return delta * lim * inverseSqrt(lim * lim + delta * delta);
}

// iv[0..8] = (W, H, gw, gh, nl, chd_off, base_off, ixs_off)
@compute @workgroup_size(256, 1, 1)
fn spk_mask_reduce(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let cell = flat_gid(gid3, nwgs);
    let w = ui(0u);
    let h = ui(1u);
    let gw = ui(2u);
    let gh = ui(3u);
    let nl = ui(4u);
    if (cell >= gw * gh) {
        return;
    }
    let cy = cell / gw;
    let cx = cell % gw;
    let x0 = (cx * w) / gw;
    let x1 = min(max(((cx + 1u) * w) / gw, x0 + 1u), w);
    let y0 = (cy * h) / gh;
    let y1 = min(max(((cy + 1u) * h) / gh, y0 + 1u), h);
    let chd_off = ui(5u);
    let base_off = ui(6u);
    let ixs_off = ui(7u);
    var acc = 0.0;
    for (var y = y0; y < y1; y += 1u) {
        for (var x = x0; x < x1; x += 1u) {
            acc += mask_x(mask_image_exposure(y * w + x, chd_off, base_off, ixs_off, nl));
        }
    }
    dst0[cell] = acc / f32((x1 - x0) * (y1 - y0));
}

// iv[0..10] = (pixels, nl, W, H, row0, gw, gh, chd_off, base_off, ixs_off)
@compute @workgroup_size(256, 1, 1)
fn spk_mask_epilogue(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let n = ui(0u);
    if (i >= n) {
        return;
    }
    let nl = ui(1u);
    let w = ui(2u);
    let h = ui(3u);
    let row0 = ui(4u);
    let gw = ui(5u);
    let gh = ui(6u);
    let a = mask_image_exposure(i, ui(7u), ui(8u), ui(9u), nl);
    let px = i % w;
    let py = row0 + i / w;
    let uu = clamp((f32(px) + 0.5) * f32(gw) / f32(w) - 0.5, 0.0, f32(gw - 1u));
    let vv = clamp((f32(py) + 0.5) * f32(gh) / f32(h) - 0.5, 0.0, f32(gh - 1u));
    let u0 = u32(floor(uu));
    let v0 = u32(floor(vv));
    let u1 = min(u0 + 1u, gw - 1u);
    let v1 = min(v0 + 1u, gh - 1u);
    let tu = uu - f32(u0);
    let tv = vv - f32(v0);
    let c00 = vec2<f32>(s2[2u * (v0 * gw + u0)], s2[2u * (v0 * gw + u0) + 1u]);
    let c01 = vec2<f32>(s2[2u * (v0 * gw + u1)], s2[2u * (v0 * gw + u1) + 1u]);
    let c10 = vec2<f32>(s2[2u * (v1 * gw + u0)], s2[2u * (v1 * gw + u0) + 1u]);
    let c11 = vec2<f32>(s2[2u * (v1 * gw + u1)], s2[2u * (v1 * gw + u1) + 1u]);
    let ab = mix(mix(c00, c01, tu), mix(c10, c11, tu), tv);
    let b = ab.x * mask_x(a) + ab.y;
    let k = exp2(mask_delta(b));
    dst0[3u * i] = spk_log10(max(k * a.x + uf(6u), 0.0) + 1e-10);
    dst0[3u * i + 1u] = spk_log10(max(k * a.y + uf(7u), 0.0) + 1e-10);
    dst0[3u * i + 2u] = spk_log10(max(k * a.z + uf(8u), 0.0) + 1e-10);
}

// --- Oklab Negative Hue & Fused Optical Print (`negative_hue.metal`) ---
fn nh_read_layer_s2(layers_off: u32, n_s: u32, c: u32, lo: f32, scale: f32, v: f32) -> vec2<f32> {
    let f = clamp((v - lo) * scale, 0.0, f32(n_s - 1u));
    let j = min(u32(f), n_s - 2u);
    let t = f - f32(j);
    let a = layers_off + (j * 3u + c) * 2u;
    let b = a + 6u;
    return vec2<f32>(s2[a] + t * (s2[b] - s2[a]), s2[a + 1u] + t * (s2[b + 1u] - s2[a + 1u]));
}

fn nh_cbrt(v: f32) -> f32 {
    return spk_pow_pos(max(v, 0.0), 1.0 / 3.0);
}

fn nh_oklab_from_xyz(xyz: vec3<f32>) -> vec3<f32> {
    let l = nh_cbrt(0.8189330101 * xyz.x + 0.3618667424 * xyz.y - 0.1288597137 * xyz.z);
    let m = nh_cbrt(0.0329845436 * xyz.x + 0.9293118715 * xyz.y + 0.0361456387 * xyz.z);
    let s = nh_cbrt(0.0482003018 * xyz.x + 0.2643662691 * xyz.y + 0.6338517070 * xyz.z);
    return vec3<f32>(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    );
}

fn nh_xyz_from_oklab(lab: vec3<f32>) -> vec3<f32> {
    var l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    var m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    var s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    l = l * l * l;
    m = m * m * m;
    s = s * s * s;
    return vec3<f32>(
        1.2270138511 * l - 0.5577999807 * m + 0.2812561490 * s,
        -0.0405801784 * l + 1.1122568696 * m - 0.0716766787 * s,
        -0.0763812845 * l - 0.4214819784 * m + 1.5861632204 * s,
    );
}

fn nh_mul3_p(p_base: u32, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        uf(p_base + 0u) * v.x + uf(p_base + 1u) * v.y + uf(p_base + 2u) * v.z,
        uf(p_base + 3u) * v.x + uf(p_base + 4u) * v.y + uf(p_base + 5u) * v.z,
        uf(p_base + 6u) * v.x + uf(p_base + 7u) * v.y + uf(p_base + 8u) * v.z,
    );
}

// `p_base` is the float index into `uf(...)` where `p[0..60]` starts!
// `s2` holds packed `(layers, gamut, map)` at `layers_off, gamut_off, map_off`.
fn spk_negative_hue_pixel(
    i: u32,
    negative: vec3<f32>,
    optical: vec3<f32>,
    layers_off: u32,
    gamut_off: u32,
    map_off: u32,
    p_base: u32,
    n_s: u32,
    nh: u32,
    nl: u32,
    s_map: u32,
) -> vec3<f32> {
    if (uf(p_base + 40u) != 0.0) {
        let cw = u32(uf(p_base + 41u));
        let px = uf(p_base + 43u);
        let uu = (f32(i % cw) + 0.5) * px - uf(p_base + 50u);
        let vv = (f32(i / cw) + uf(p_base + 42u) + 0.5) * px - uf(p_base + 51u);
        let s = uf(p_base + 44u) * uu + uf(p_base + 45u) * vv + uf(p_base + 48u);
        let t = uf(p_base + 46u) * uu + uf(p_base + 47u) * vv + uf(p_base + 49u);
        let gs0 = uf(p_base + 52u);
        let gt0 = uf(p_base + 53u);
        let gw = uf(p_base + 54u);
        let gh = uf(p_base + 55u);
        let padv = uf(p_base + 56u);
        let inside = (t >= gt0 && t <= gt0 + gh)
            && ((s >= gs0 && s <= gs0 + gw) || (padv > 0.0 && s >= gs0 + padv && s <= gs0 + padv + gw));
        if (!inside) {
            return optical;
        }
    }
    let r0 = nh_read_layer_s2(layers_off, n_s, 0u, uf(p_base + 4u), uf(p_base + 36u), negative.x);
    let r1 = nh_read_layer_s2(layers_off, n_s, 1u, uf(p_base + 5u), uf(p_base + 37u), negative.y);
    let r2 = nh_read_layer_s2(layers_off, n_s, 2u, uf(p_base + 6u), uf(p_base + 38u), negative.z);
    let e = vec3<f32>(
        spk_exp10(r0.x + uf(p_base + 27u)) * uf(p_base + 0u),
        spk_exp10(r1.x + uf(p_base + 28u)) * uf(p_base + 1u),
        spk_exp10(r2.x + uf(p_base + 29u)) * uf(p_base + 2u),
    );
    let esum = e.x + e.y + e.z;
    let x65 = nh_mul3_p(p_base + 9u, optical);
    let lab_o = nh_oklab_from_xyz(x65);
    if (!(esum > 0.0)) {
        return optical;
    }

    let fx = clamp(e.x / esum, 0.0, 1.0) * f32(s_map - 1u);
    let fy = clamp(e.y / esum, 0.0, 1.0) * f32(s_map - 1u);
    let mx = min(u32(fx), s_map - 2u);
    let my = min(u32(fy), s_map - 2u);
    let tx = fx - f32(mx);
    let ty = fy - f32(my);
    let m00 = map_off + (mx * s_map + my) * 2u;
    let m10 = map_off + ((mx + 1u) * s_map + my) * 2u;
    let q00 = vec2<f32>(s2[m00], s2[m00 + 1u]);
    let q01 = vec2<f32>(s2[m00 + 2u], s2[m00 + 3u]);
    let q10 = vec2<f32>(s2[m10], s2[m10 + 1u]);
    let q11 = vec2<f32>(s2[m10 + 2u], s2[m10 + 3u]);
    let qa = q00 + (q01 - q00) * ty;
    let qb = q10 + (q11 - q10) * ty;
    let lab_r = qa + (qb - qa) * tx;
    let c_o = length(lab_o.yz);
    let c_r = length(lab_r);
    if (!(c_o > 1e-7) || !(c_r > 1e-9)) {
        return optical;
    }

    let c_at_print = c_r * lab_o.x * uf(p_base + 3u);
    let t = clamp((c_at_print - uf(p_base + 30u)) * uf(p_base + 31u), 0.0, 1.0);
    let ubar = (e.x * r0.y + e.y * r1.y + e.z * r2.y) / esum;
    let ku = uf(p_base + 32u) * ubar;
    let w_fl = uf(p_base + 7u);
    let w = (t * t * (3.0 - 2.0 * t) / (1.0 + ku * ku) - w_fl) / (1.0 - w_fl);
    if (!(w > 0.0)) {
        return optical;
    }

    let od = lab_o.yz / c_o;
    let vd = od + w * (lab_r / c_r - od);
    let vlen = length(vd);
    if (!(vlen > 1e-6)) {
        return optical;
    }
    var a = c_o * vd.x / vlen;
    var b = c_o * vd.y / vlen;

    let fl = clamp((lab_o.x - uf(p_base + 34u)) * uf(p_base + 35u), 0.0, f32(nl - 1u));
    let l0 = min(u32(fl), nl - 2u);
    let tl = fl - f32(l0);
    var fh = spk_atan2(b, a) * (f32(nh) / SPK_TWO_PI);
    fh -= floor(fh / f32(nh)) * f32(nh);
    let h0 = u32(fh) % nh;
    let h1 = (h0 + 1u) % nh;
    let th = fh - floor(fh);
    let g00 = s2[gamut_off + l0 * nh + h0];
    let g01 = s2[gamut_off + l0 * nh + h1];
    let g10 = s2[gamut_off + (l0 + 1u) * nh + h0];
    let g11 = s2[gamut_off + (l0 + 1u) * nh + h1];
    let ga = g00 + (g01 - g00) * th;
    let gb = g10 + (g11 - g10) * th;
    let cmax = max(ga + (gb - ga) * tl, 1e-4);
    let un = c_o / cmax;
    let knee = uf(p_base + 33u);
    if (un > knee) {
        let x = (un - knee) / (1.0 - knee);
        let kn = knee + (1.0 - knee) * x / sqrt(1.0 + x * x);
        let scale = 1.0 - w * (1.0 - kn / un);
        a *= scale;
        b *= scale;
    }
    return max(nh_mul3_p(p_base + 18u, nh_xyz_from_oklab(vec3<f32>(lab_o.x, a, b))), vec3<f32>(1e-10));
}

// Standalone `spk_negative_hue`:
// `s0`: cmy, `s1`: xyz, `s2`: packed `(layers, gamut, map)`, `dst0`: out
// iv[0..8] = (pixels, layer_samples, hues, levels, map_side, layers_off, gamut_off, map_off)
// fv[0..15] = p[0..60] (`p_base = 0u`)
@compute @workgroup_size(256, 1, 1)
fn spk_negative_hue(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let o = spk_negative_hue_pixel(
        i,
        vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]),
        vec3<f32>(s1[3u * i], s1[3u * i + 1u], s1[3u * i + 2u]),
        ui(5u),
        ui(6u),
        ui(7u),
        0u,
        ui(1u),
        ui(2u),
        ui(3u),
        ui(4u),
    );
    dst0[3u * i] = o.x;
    dst0[3u * i + 1u] = o.y;
    dst0[3u * i + 2u] = o.z;
}

// Fused Optical Print (`spk_print_fused`):
// `s0`: cmy
// `s1`: packed `(pchd, pbase, pixs, cxa, cinv, cy, schd, sbase, sixs)`
// `s2`: packed `(nh_layers, nh_gamut, nh_map)`
// `dst0`: out
// iv[0..9]  = (pixels, print_nl, paper_K, nh_samples, hue_on, nh_hues, nh_levels, nh_map_side, scan_nl)
// iv[9..18] = offsets into `s1`: `(pchd, pbase, pixs, cxa, cinv, cy, schd, sbase, sixs)`
// iv[18..21] = offsets into `s2`: `(layers_off, gamut_off, map_off)`
// fv[0..3] = `e[0..9]` (`uf(0u..9u)`: enlarger gain[3], offset[3], exposure_gain[3])
// fv[3..18] = `p[0..60]` (`p_base = 12u`)
@compute @workgroup_size(256, 1, 1)
fn spk_print_fused(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    let n = ui(0u);
    if (i >= n) {
        return;
    }
    let nl = ui(1u);
    let ck = ui(2u);
    let sl = ui(8u);
    let c0 = s0[3u * i];
    let c1 = s0[3u * i + 1u];
    let c2 = s0[3u * i + 2u];

    let pchd = ui(9u);
    let pbase = ui(10u);
    let pixs = ui(11u);
    var a0 = 0.0;
    var a1 = 0.0;
    var a2 = 0.0;
    for (var l = 0u; l < nl; l += 1u) {
        let d = c0 * s1[pchd + 3u * l] + c1 * s1[pchd + 3u * l + 1u] + c2 * s1[pchd + 3u * l + 2u] + s1[pbase + l];
        let t = exp2(-d * SPK_LOG2_10);
        a0 += t * s1[pixs + 3u * l];
        a1 += t * s1[pixs + 3u * l + 1u];
        a2 += t * s1[pixs + 3u * l + 2u];
    }
    var v0 = spk_log10(max(a0 * uf(0u) + uf(3u), 0.0) + 1e-10);
    var v1 = spk_log10(max(a1 * uf(1u) + uf(4u), 0.0) + 1e-10);
    var v2 = spk_log10(max(a2 * uf(2u) + uf(5u), 0.0) + 1e-10);
    v0 = spk_log10(max(exp2(v0 * SPK_LOG2_10) * uf(6u), 0.0) + 1e-10);
    v1 = spk_log10(max(exp2(v1 * SPK_LOG2_10) * uf(7u), 0.0) + 1e-10);
    v2 = spk_log10(max(exp2(v2 * SPK_LOG2_10) * uf(8u), 0.0) + 1e-10);

    let cxa = ui(12u);
    let cinv = ui(13u);
    let cy = ui(14u);
    let q0 = interp_channel_s1(cxa, cinv, cy, ck, 0u, v0);
    let q1 = interp_channel_s1(cxa, cinv, cy, ck, 1u, v1);
    let q2 = interp_channel_s1(cxa, cinv, cy, ck, 2u, v2);

    let schd = ui(15u);
    let sbase = ui(16u);
    let sixs = ui(17u);
    var s0_acc = 0.0;
    var s1_acc = 0.0;
    var s2_acc = 0.0;
    for (var l = 0u; l < sl; l += 1u) {
        let d = q0 * s1[schd + 3u * l] + q1 * s1[schd + 3u * l + 1u] + q2 * s1[schd + 3u * l + 2u] + s1[sbase + l];
        let t = exp2(-d * SPK_LOG2_10);
        s0_acc += t * s1[sixs + 3u * l];
        s1_acc += t * s1[sixs + 3u * l + 1u];
        s2_acc += t * s1[sixs + 3u * l + 2u];
    }
    var o = vec3<f32>(
        max(s0_acc, 0.0) + 1e-10,
        max(s1_acc, 0.0) + 1e-10,
        max(s2_acc, 0.0) + 1e-10,
    );
    if (ui(4u) != 0u) {
        o = spk_negative_hue_pixel(
            i,
            vec3<f32>(c0, c1, c2),
            o,
            ui(18u),
            ui(19u),
            ui(20u),
            12u,
            ui(3u),
            ui(5u),
            ui(6u),
            ui(7u),
        );
    }
    dst0[3u * i] = o.x;
    dst0[3u * i + 1u] = o.y;
    dst0[3u * i + 2u] = o.z;
}

// --- Black/White Correction (`spk_bw_correct`) & Glare (`spk_glare_add`) ---
// `s0`: xyz, `dst0`: out; iv[0].x = pixels; fv[0] = (m, q, 0, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_bw_correct(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let y = s0[3u * i + 1u];
    let corrected = clamp(u.fv[0].x * y + u.fv[0].y, 0.0, 1.0);
    let scale = corrected / (y + 1e-10);
    for (var c = 0u; c < 3u; c += 1u) {
        dst0[3u * i + c] = s0[3u * i + c] * scale;
    }
}

// `s0`: xyz, `s1`: field, `dst0`: out; iv[0].x = elements; fv[0] = illum[0..3]
@compute @workgroup_size(256, 1, 1)
fn spk_glare_add(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let c = i % 3u;
    dst0[i] = s0[i] + (s1[i] / 100.0) * u.fv[0][c];
}

// --- CAM16-UCS Gamut Compression (`gamut.metal`) ---
// `s0`: rgb (or xyz), `s1`: cmax (`nL * nh`), `dst0`: out
// iv[0..4] = (pixels, nL, nh, lc_active)
// fv[0..3] = m2x rows (row-major)
// fv[3..6] = m2r rows (row-major)
// fv[6..9] = conversion (`xyz_to_rgb`, transposed convention)
// fv[9..15] = `k[0..22]` (`uf(36u..58u)`)
fn cam16_compress_pixel(r: f32, g: f32, b_in: f32, i: u32) {
    let nl = ui(1u);
    let nh = ui(2u);
    let lc_active = ui(3u);

    let f_l = uf(36u + 0u);
    let n_bb = uf(36u + 1u);
    let n_cb = uf(36u + 2u);
    let n_bg = uf(36u + 3u);
    let z = uf(36u + 4u);
    let a_w = uf(36u + 5u);
    let c_sur = uf(36u + 6u);
    let n_c = uf(36u + 7u);
    let l_grid0 = uf(36u + 8u);
    let l_grid1 = uf(36u + 9u);
    let h_grid0 = uf(36u + 10u);
    let h_step = uf(36u + 11u);
    let threshold = uf(36u + 12u);
    let limit = uf(36u + 13u);
    let power_p = uf(36u + 14u);
    let lc_threshold = uf(36u + 15u);
    let lc_limit = uf(36u + 16u);
    let lc_power = uf(36u + 17u);
    let l_white = uf(36u + 18u);
    let d0 = uf(36u + 19u);
    let d1 = uf(36u + 20u);
    let d2 = uf(36u + 21u);

    let e_c = spk_pow_pos(1.64 - spk_pow_pos(0.29, n_bg), 0.73);
    let inv_fl4 = spk_pow_pos(f_l, 0.25);

    let cap_x = (u.fv[0].x * r + u.fv[0].y * g + u.fv[0].z * b_in) * 100.0;
    let cap_y = (u.fv[1].x * r + u.fv[1].y * g + u.fv[1].z * b_in) * 100.0;
    let cap_z = (u.fv[2].x * r + u.fv[2].y * g + u.fv[2].z * b_in) * 100.0;

    let cr = 0.401288 * cap_x + 0.650173 * cap_y - 0.051461 * cap_z;
    let cg = -0.250268 * cap_x + 1.204414 * cap_y + 0.045854 * cap_z;
    let cb = -0.002079 * cap_x + 0.048952 * cap_y + 0.953127 * cap_z;

    let rc = d0 * cr;
    let gc = d1 * cg;
    let bc = d2 * cb;
    var sr = -1.0;
    if (rc >= 0.0) {
        sr = 1.0;
    }
    var sg = -1.0;
    if (gc >= 0.0) {
        sg = 1.0;
    }
    var sb = -1.0;
    if (bc >= 0.0) {
        sb = 1.0;
    }
    let fr = spk_pow_pos(f_l * abs(rc) / 100.0, 0.42);
    let fg = spk_pow_pos(f_l * abs(gc) / 100.0, 0.42);
    let fb = spk_pow_pos(f_l * abs(bc) / 100.0, 0.42);
    let ra = 400.0 * sr * fr / (27.13 + fr) + 0.1;
    let ga = 400.0 * sg * fg / (27.13 + fg) + 0.1;
    let ba = 400.0 * sb * fb / (27.13 + fb) + 0.1;

    let a = ra - 12.0 * ga / 11.0 + ba / 11.0;
    let bb = (ra + ga - 2.0 * ba) / 9.0;
    let hrad = spk_atan2(bb, a);
    let e_t = 0.25 * (cos(hrad + 2.0) + 3.8);

    let ach = (2.0 * ra + ga + ba / 20.0 - 0.305) * n_bb;
    let aratio = ach / a_w;
    var sj = -1.0;
    if (aratio >= 0.0) {
        sj = 1.0;
    }
    let j_light = 100.0 * sj * spk_pow_pos(abs(aratio), c_sur * z);

    let den = ra + ga + 21.0 * ba / 20.0;
    var t = 0.0;
    if (den != 0.0) {
        t = (50000.0 / 13.0 * n_c * n_cb * e_t * sqrt(a * a + bb * bb)) / den;
    }
    let sq = sqrt(abs(j_light) / 100.0);
    var c_chr = 0.0;
    if (t > 0.0) {
        c_chr = spk_pow_pos(t, 0.9) * sq * e_c;
    }
    let m_col = c_chr * inv_fl4;
    let mp = (1.0 / 0.0228) * log(1.0 + 0.0228 * m_col);
    var jp = 1.7 * j_light / (1.0 + 0.007 * j_light);

    if (lc_active != 0u) {
        var ln = jp / l_white;
        if (ln > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln - lc_threshold) / lsc;
            let ly = lx / spk_pow_pos(1.0 + spk_pow_pos(lx, lc_power), 1.0 / lc_power);
            ln = lc_threshold + lsc * ly;
        }
        jp = ln * l_white;
    }

    let lc = clamp(jp, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(nl - 1u);
    let l0 = u32(clamp(i32(floor(li)), 0, i32(nl) - 2));
    let lf = li - f32(l0);
    let hi_f = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_f);
    let nhi = i32(nh);
    let h0 = u32(((i32(hfl) % nhi) + nhi) % nhi);
    let h1 = (h0 + 1u) % nh;
    let hf = hi_f - hfl;
    let c00 = s1[l0 * nh + h0];
    let c01 = s1[l0 * nh + h1];
    let c10 = s1[(l0 + 1u) * nh + h0];
    let c11 = s1[(l0 + 1u) * nh + h1];
    let cmax = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe = max(cmax, 1e-9);

    var d = mp / safe;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / spk_pow_pos(1.0 + spk_pow_pos(xk, power_p), 1.0 / power_p);
        d = threshold + sc * yk;
    }
    let mp_new = d * safe;
    let m_new = (exp(mp_new * 0.0228) - 1.0) / 0.0228;
    let j_new = jp / (1.7 - 0.007 * jp);
    let c_new = m_new / inv_fl4;

    var sj2 = -1.0;
    if (j_new >= 0.0) {
        sj2 = 1.0;
    }
    let a2_ach = a_w * sj2 * spk_pow_pos(abs(j_new) / 100.0, 1.0 / (c_sur * z));
    let sq2 = sqrt(abs(j_new) / 100.0);
    var t2 = 0.0;
    if (sq2 > 0.0 && c_new > 0.0) {
        t2 = spk_pow_pos(c_new / (sq2 * e_c), 1.0 / 0.9);
    }
    let ca = cos(hrad);
    let sa = sin(hrad);
    let p2 = a2_ach / n_bb + 0.305;
    let p3 = 21.0 / 20.0;
    var a2 = 0.0;
    var b2 = 0.0;
    if (t2 != 0.0) {
        let p1 = ((50000.0 / 13.0) * n_c * n_cb * e_t) / t2;
        if (abs(sa) >= abs(ca)) {
            let p4 = p1 / sa;
            b2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p4 + (2.0 + p3) * (220.0 / 1403.0) * (ca / sa) - (27.0 / 1403.0) + p3 * (6300.0 / 1403.0));
            a2 = b2 * (ca / sa);
        } else {
            let p5 = p1 / ca;
            a2 = (p2 * (2.0 + p3) * (460.0 / 1403.0))
                / (p5 + (2.0 + p3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - p3 * (6300.0 / 1403.0)) * (sa / ca));
            b2 = a2 * (sa / ca);
        }
    }
    let ra2 = (460.0 * p2 + 451.0 * a2 + 288.0 * b2) / 1403.0;
    let ga2 = (460.0 * p2 - 891.0 * a2 - 261.0 * b2) / 1403.0;
    let ba2 = (460.0 * p2 - 220.0 * a2 - 6300.0 * b2) / 1403.0;

    let vm_r = ra2 - 0.1;
    var sv_r = -1.0;
    if (vm_r >= 0.0) {
        sv_r = 1.0;
    }
    var base_r = 0.0;
    if (abs(vm_r) < 400.0) {
        base_r = (27.13 * abs(vm_r)) / (400.0 - abs(vm_r));
    }
    let rf = (100.0 / f_l) * sv_r * spk_pow_pos(base_r, 1.0 / 0.42) / d0;

    let vm_g = ga2 - 0.1;
    var sv_g = -1.0;
    if (vm_g >= 0.0) {
        sv_g = 1.0;
    }
    var base_g = 0.0;
    if (abs(vm_g) < 400.0) {
        base_g = (27.13 * abs(vm_g)) / (400.0 - abs(vm_g));
    }
    let gf = (100.0 / f_l) * sv_g * spk_pow_pos(base_g, 1.0 / 0.42) / d1;

    let vm_b = ba2 - 0.1;
    var sv_b = -1.0;
    if (vm_b >= 0.0) {
        sv_b = 1.0;
    }
    var base_b = 0.0;
    if (abs(vm_b) < 400.0) {
        base_b = (27.13 * abs(vm_b)) / (400.0 - abs(vm_b));
    }
    let bf = (100.0 / f_l) * sv_b * spk_pow_pos(base_b, 1.0 / 0.42) / d2;

    let xn = (1.86206786 * rf - 1.01125463 * gf + 0.14918677 * bf) / 100.0;
    let yn = (0.38752654 * rf + 0.62144744 * gf - 0.00897398 * bf) / 100.0;
    let zn = (-0.01584150 * rf - 0.03412294 * gf + 1.04996444 * bf) / 100.0;

    dst0[3u * i] = u.fv[3].x * xn + u.fv[3].y * yn + u.fv[3].z * zn;
    dst0[3u * i + 1u] = u.fv[4].x * xn + u.fv[4].y * yn + u.fv[4].z * zn;
    dst0[3u * i + 2u] = u.fv[5].x * xn + u.fv[5].y * yn + u.fv[5].z * zn;
}

@compute @workgroup_size(256, 1, 1)
fn spk_cam16ucs_compress(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    cam16_compress_pixel(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u], i);
}

@compute @workgroup_size(256, 1, 1)
fn spk_xyz_cam16_compress_fused(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let x = s0[3u * i];
    let y = s0[3u * i + 1u];
    let z = s0[3u * i + 2u];
    let r = x * u.fv[6].x + y * u.fv[7].x + z * u.fv[8].x;
    let g = x * u.fv[6].y + y * u.fv[7].y + z * u.fv[8].y;
    let b = x * u.fv[6].z + y * u.fv[7].z + z * u.fv[8].z;
    cam16_compress_pixel(r, g, b, i);
}

// --- OkLch Gamut Compression (`gamut_compression.py::compress_rgb_oklch_chroma`) ---
// `s0`: scan xyz, `s1`: cmax (`nL * nh`), `dst0`: out
// iv[0..4] = (pixels, nL, nh, lc_mode: 0=off, 1=one-sided, 2=two-sided)
// fv[0..3] = m2x rows (row-major)
// fv[3..6] = m2r rows (row-major)
// fv[6..9] = conversion (`xyz_to_rgb`, transposed convention)
// fv[9..12] = `k[0..10]` (`uf(36u..46u)`: l_grid0, l_grid1, h_grid0, h_step, threshold, limit, power, lc_threshold, lc_limit, lc_power)
// fv[12..15] = ok_m2_inv rows (row-major)
// fv[15..18] = ok_m1_inv rows (row-major)
@compute @workgroup_size(256, 1, 1)
fn spk_xyz_oklch_compress_fused(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let nl = ui(1u);
    let nh = ui(2u);
    let lc_mode = ui(3u);

    let x_sc = s0[3u * i];
    let y_sc = s0[3u * i + 1u];
    let z_sc = s0[3u * i + 2u];
    let r = x_sc * u.fv[6].x + y_sc * u.fv[7].x + z_sc * u.fv[8].x;
    let g = x_sc * u.fv[6].y + y_sc * u.fv[7].y + z_sc * u.fv[8].y;
    let b_in = x_sc * u.fv[6].z + y_sc * u.fv[7].z + z_sc * u.fv[8].z;

    let xw = u.fv[0].x * r + u.fv[0].y * g + u.fv[0].z * b_in;
    let yw = u.fv[1].x * r + u.fv[1].y * g + u.fv[1].z * b_in;
    let zw = u.fv[2].x * r + u.fv[2].y * g + u.fv[2].z * b_in;

    let l_lms = spow(0.8189330101 * xw + 0.3618667424 * yw - 0.1288597137 * zw, 1.0 / 3.0);
    let m_lms = spow(0.0329845436 * xw + 0.9293118715 * yw + 0.0361456387 * zw, 1.0 / 3.0);
    let s_lms = spow(0.0482003018 * xw + 0.2643662691 * yw + 0.6338517070 * zw, 1.0 / 3.0);

    var l_ok = 0.2104542553 * l_lms + 0.7936177850 * m_lms - 0.0040720468 * s_lms;
    let a_ok = 1.9779984951 * l_lms - 2.4285922050 * m_lms + 0.4505937099 * s_lms;
    let b_ok = 0.0259040371 * l_lms + 0.7827717662 * m_lms - 0.8086757660 * s_lms;

    let l_grid0 = uf(36u + 0u);
    let l_grid1 = uf(36u + 1u);
    let h_grid0 = uf(36u + 2u);
    let h_step = uf(36u + 3u);
    let threshold = uf(36u + 4u);
    let limit = uf(36u + 5u);
    let power_p = uf(36u + 6u);
    let lc_threshold = uf(36u + 7u);
    let lc_limit = uf(36u + 8u);
    let lc_power = uf(36u + 9u);

    if (lc_mode != 0u) {
        var ln = l_ok;
        if (ln > lc_threshold) {
            let lsc = lc_limit - lc_threshold;
            let lx = (ln - lc_threshold) / lsc;
            let ly = lx / spk_pow_pos(1.0 + spk_pow_pos(lx, lc_power), 1.0 / lc_power);
            ln = lc_threshold + lsc * ly;
        }
        if (lc_mode == 2u) {
            let inv_ln = 1.0 - ln;
            if (inv_ln > lc_threshold) {
                let lsc = lc_limit - lc_threshold;
                let lx = (inv_ln - lc_threshold) / lsc;
                let ly = lx / spk_pow_pos(1.0 + spk_pow_pos(lx, lc_power), 1.0 / lc_power);
                ln = 1.0 - (lc_threshold + lsc * ly);
            }
        }
        l_ok = ln;
    }

    let c_chr = sqrt(a_ok * a_ok + b_ok * b_ok);
    let hrad = spk_atan2(b_ok, a_ok);

    let lc = clamp(l_ok, l_grid0, l_grid1);
    let li = (lc - l_grid0) / (l_grid1 - l_grid0) * f32(nl - 1u);
    let l0 = u32(clamp(i32(floor(li)), 0, i32(nl) - 2));
    let lf = li - f32(l0);
    let hi_f = (hrad - h_grid0) / h_step;
    let hfl = floor(hi_f);
    let nhi = i32(nh);
    let h0 = u32(((i32(hfl) % nhi) + nhi) % nhi);
    let h1 = (h0 + 1u) % nh;
    let hf = hi_f - hfl;
    let c00 = s1[l0 * nh + h0];
    let c01 = s1[l0 * nh + h1];
    let c10 = s1[(l0 + 1u) * nh + h0];
    let c11 = s1[(l0 + 1u) * nh + h1];
    let cmax = (1.0 - lf) * ((1.0 - hf) * c00 + hf * c01) + lf * ((1.0 - hf) * c10 + hf * c11);
    let safe = max(cmax, 1e-9);

    var d = c_chr / safe;
    if (d > threshold) {
        let sc = limit - threshold;
        let xk = (d - threshold) / sc;
        let yk = xk / spk_pow_pos(1.0 + spk_pow_pos(xk, power_p), 1.0 / power_p);
        d = threshold + sc * yk;
    }
    let c_new = d * safe;
    let a_new = c_new * cos(hrad);
    let b_new = c_new * sin(hrad);

    let lp0 = u.fv[12].x * l_ok + u.fv[12].y * a_new + u.fv[12].z * b_new;
    let lp1 = u.fv[13].x * l_ok + u.fv[13].y * a_new + u.fv[13].z * b_new;
    let lp2 = u.fv[14].x * l_ok + u.fv[14].y * a_new + u.fv[14].z * b_new;
    let lms0 = lp0 * lp0 * lp0;
    let lms1 = lp1 * lp1 * lp1;
    let lms2 = lp2 * lp2 * lp2;
    let xn = u.fv[15].x * lms0 + u.fv[15].y * lms1 + u.fv[15].z * lms2;
    let yn = u.fv[16].x * lms0 + u.fv[16].y * lms1 + u.fv[16].z * lms2;
    let zn = u.fv[17].x * lms0 + u.fv[17].y * lms1 + u.fv[17].z * lms2;

    dst0[3u * i] = u.fv[3].x * xn + u.fv[3].y * yn + u.fv[3].z * zn;
    dst0[3u * i + 1u] = u.fv[4].x * xn + u.fv[4].y * yn + u.fv[4].z * zn;
    dst0[3u * i + 2u] = u.fv[5].x * xn + u.fv[5].y * yn + u.fv[5].z * zn;
}

// --- EDR (`spk_edr`) & CCTF Encode (`spk_cctf_encode_matrix`) ---
// `s0`: rgb, `s1`: edr_lut, `dst0`: out; iv[0].x = pixels; fv[0..2] = p[0..8]
@compute @workgroup_size(256, 1, 1)
fn spk_edr(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let r = s0[3u * i];
    let g = s0[3u * i + 1u];
    let b = s0[3u * i + 2u];
    let y = max(u.fv[0].x * r + u.fv[0].y * g + u.fv[0].z * b, 0.0);
    let toe = u.fv[1].y;
    let shoulder = u.fv[1].z;
    var mapped = y;
    if (y > 0.0 && (y < toe || y > shoulder)) {
        let count = max(u32(u.fv[1].w), 2u);
        let uu = clamp((log2(y) - u.fv[0].w) * u.fv[1].x, 0.0, 1.0) * f32(count - 1u);
        let i0 = min(u32(floor(uu)), count - 2u);
        let t = uu - f32(i0);
        mapped = exp2(mix(s1[i0], s1[i0 + 1u], t));
    }
    let scale = mapped / (y + 1e-10);
    dst0[3u * i] = r * scale;
    dst0[3u * i + 1u] = g * scale;
    dst0[3u * i + 2u] = b * scale;
}

// `s0`: x, `dst0`: out; iv[0..2] = (pixels, mode); fv[0..3] = m0, m1, m2 (transposed convention)
@compute @workgroup_size(256, 1, 1)
fn spk_cctf_encode_matrix(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let mode = ui(1u);
    let a = s0[3u * i];
    let b = s0[3u * i + 1u];
    let c = s0[3u * i + 2u];
    let v0 = a * u.fv[0].x + b * u.fv[1].x + c * u.fv[2].x;
    let v1 = a * u.fv[0].y + b * u.fv[1].y + c * u.fv[2].y;
    let v2 = a * u.fv[0].z + b * u.fv[1].z + c * u.fv[2].z;
    dst0[3u * i] = cctf_encode_mode(v0, mode);
    dst0[3u * i + 1u] = cctf_encode_mode(v1, mode);
    dst0[3u * i + 2u] = cctf_encode_mode(v2, mode);
}
