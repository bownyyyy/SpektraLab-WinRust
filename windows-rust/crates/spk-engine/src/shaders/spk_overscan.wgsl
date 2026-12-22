// spk_overscan.wgsl -- Film Edge, Sprockets, Spool Fog, Light Leaks, Edge Burn,
// Rasterized Factory/Date Imprints, and Gate-Weighted EDR (`overscan.metal`).
// Concatenated after `spk_common.wgsl`.
//
// In all overscan kernels, `s1` holds the 313-float `P` layout block (`overscan::P_COUNT`).

const P_CW: u32 = 0u;
const P_CH: u32 = 1u;
const P_PX: u32 = 2u;
const P_FW: u32 = 3u;
const P_FH: u32 = 4u;
const P_A00: u32 = 5u;
const P_A01: u32 = 6u;
const P_A10: u32 = 7u;
const P_A11: u32 = 8u;
const P_CS: u32 = 9u;
const P_CT: u32 = 10u;
const P_CU: u32 = 11u;
const P_CV: u32 = 12u;
const P_VERTICAL: u32 = 13u;
const P_GS0: u32 = 14u;
const P_GT0: u32 = 15u;
const P_GW: u32 = 16u;
const P_GH: u32 = 17u;
const P_CORNER: u32 = 18u;
const P_PENUMBRA: u32 = 19u;
const P_WOB_A: u32 = 20u;
const P_WOB_PH: u32 = 32u;
const P_FILM_W: u32 = 44u;
const P_FOG_AMP: u32 = 45u;
const P_FOG_WIDTH: u32 = 46u;
const P_FOG_SEED: u32 = 47u;
const P_FOG_PERIOD: u32 = 48u;
const P_FOG_R: u32 = 49u;
const P_FOG_G: u32 = 50u;
const P_FOG_B: u32 = 51u;
const P_N_LEAKS: u32 = 52u;
const P_PERFORATED: u32 = 83u;
const P_PERF_PITCH: u32 = 84u;
const P_PERF_W: u32 = 85u;
const P_PERF_H: u32 = 86u;
const P_PERF_EDGE: u32 = 87u;
const P_PERF_R: u32 = 88u;
const P_PERF_PHASE: u32 = 89u;
const P_HOLE_C: u32 = 90u;
const P_HOLE_M: u32 = 91u;
const P_HOLE_Y: u32 = 92u;
const P_FLARE_AMP: u32 = 93u;
const P_FLARE_WIDTH: u32 = 94u;
const P_GATE_R: u32 = 95u;
const P_N_Q: u32 = 99u;
const P_Q: u32 = 100u;
const P_ROUGH_AMP: u32 = 180u;
const P_ROUGH_PERIOD: u32 = 181u;
const P_ROUGH_SEED: u32 = 182u;
const P_HOLES_LIGHT: u32 = 183u;
const P_LIGHT_R: u32 = 184u;
const P_LIGHT_G: u32 = 185u;
const P_LIGHT_B: u32 = 186u;
const P_PERF_SEED: u32 = 187u;
const P_WALL_VS: u32 = 191u;
const P_WALL_VT: u32 = 192u;
const P_BASE_R: u32 = 194u;
const P_BASE_G: u32 = 195u;
const P_BASE_B: u32 = 196u;
const P_WALL_GLOW: u32 = 197u;
const P_WALL_SCATTER: u32 = 198u;
const P_CARRIER: u32 = 199u;
const P_LEAKS: u32 = 200u;
const P_PAIR_ADV: u32 = 260u;
const P_LEAK_KIND: u32 = 261u;
const P_LEAK_AMP: u32 = 262u;
const P_LEAK_SC: u32 = 263u;
const P_LEAK_ST: u32 = 264u;
const P_LEAK_EDGE: u32 = 265u;
const P_LEAK_SIG_A: u32 = 266u;
const P_LEAK_SIG_B: u32 = 267u;
const P_LEAK_DIR: u32 = 268u;
const P_LEAK_TILT: u32 = 269u;
const P_LEAK_FRONT: u32 = 270u;
const P_LEAK_LAMBDA: u32 = 271u;
const P_LEAK_LEN: u32 = 272u;
const P_LEAK_CORE: u32 = 273u;
const P_LEAK_REAR_R: u32 = 274u;
const P_LEAK_REAR_G: u32 = 275u;
const P_LEAK_REAR_B: u32 = 276u;
const P_LEAK_FRONT_R: u32 = 277u;
const P_LEAK_FRONT_G: u32 = 278u;
const P_LEAK_FRONT_B: u32 = 279u;
const P_FALLOFF: u32 = 280u;
const P_FALLOFF_F: u32 = 281u;
const P_FALLOFF_N: u32 = 282u;
const P_PERF_DT: u32 = 283u;
const P_EDGE_S: u32 = 284u;
const P_EDGE_L: u32 = 286u;
const P_EDGE_U: u32 = 288u;
const P_EDGE_K: u32 = 290u;
const P_EDGE_PH: u32 = 292u;
const P_EDGE_JIT: u32 = 296u;
const P_EDGE_CORE: u32 = 297u;
const P_EDGE_P0: u32 = 298u;
const P_EDGE_P1: u32 = 299u;
const P_EDGE_PA: u32 = 300u;
const P_EDGE_SHIFT: u32 = 301u;
const P_EDGE_TAIL: u32 = 302u;
const P_EDGE_TLEN: u32 = 303u;
const P_PERF_SHAPE: u32 = 304u;
const P_PERF_ROWS: u32 = 305u;
const P_PERF_RMIN: u32 = 306u;
const P_PERF_RMAX: u32 = 307u;
const P_PERF_JIT: u32 = 308u;
const P_NB_PREV: u32 = 309u;
const P_NB_NEXT: u32 = 310u;
const P_EDGE_AMP: u32 = 311u;
const P_EDGE_FRONT: u32 = 312u;

const Q_STRIDE: u32 = 10u;
const HOLE_EDGE_SIGMA: f32 = 0.017;

fn os_canvas_to_film(x: f32, y: f32) -> vec2<f32> {
    let uu = (x + 0.5) * s1[P_PX] - s1[P_CU];
    let vv = (y + 0.5) * s1[P_PX] - s1[P_CV];
    return vec2<f32>(
        s1[P_A00] * uu + s1[P_A01] * vv + s1[P_CS],
        s1[P_A10] * uu + s1[P_A11] * vv + s1[P_CT],
    );
}

fn os_hash_u(x_in: u32) -> u32 {
    var x = x_in;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

fn os_hash_f(i: i32, seed: u32) -> f32 {
    return f32(os_hash_u(bitcast<u32>(i) * 0x9E3779B9u ^ seed)) * (1.0 / 4294967295.0);
}

fn os_value_noise(x: f32, seed: u32) -> f32 {
    let i0 = floor(x);
    let f = x - i0;
    let w = f * f * (3.0 - 2.0 * f);
    return mix(os_hash_f(i32(i0), seed), os_hash_f(i32(i0) + 1, seed), w);
}

fn os_sd_quad(p: vec2<f32>, q_off: u32) -> f32 {
    let v = array<vec2<f32>, 4>(
        vec2<f32>(s1[q_off], s1[q_off + 1u]),
        vec2<f32>(s1[q_off + 2u], s1[q_off + 3u]),
        vec2<f32>(s1[q_off + 4u], s1[q_off + 5u]),
        vec2<f32>(s1[q_off + 6u], s1[q_off + 7u]),
    );
    var d = dot(p - v[0], p - v[0]);
    var sgn = 1.0;
    var j = 3u;
    for (var i = 0u; i < 4u; i += 1u) {
        let e = v[j] - v[i];
        let w = p - v[i];
        let ee = dot(e, e);
        if (ee >= 1e-12) {
            let b = w - e * clamp(dot(w, e) / ee, 0.0, 1.0);
            d = min(d, dot(b, b));
            let c0 = p.y >= v[i].y;
            let c1 = p.y < v[j].y;
            let c2 = e.x * w.y > e.y * w.x;
            if ((c0 && c1 && c2) || (!c0 && !c1 && !c2)) {
                sgn = -sgn;
            }
        }
        j = i;
    }
    return sgn * sqrt(d);
}

fn os_gate_sdf(st: vec2<f32>) -> f32 {
    let hw = 0.5 * s1[P_GW];
    let hh = 0.5 * s1[P_GH];
    let ds = st.x - (s1[P_GS0] + hw);
    let dt = st.y - (s1[P_GT0] + hh);
    var r: f32;
    if (ds > 0.0) {
        if (dt > 0.0) {
            r = s1[P_GATE_R + 2u];
        } else {
            r = s1[P_GATE_R + 1u];
        }
    } else {
        if (dt > 0.0) {
            r = s1[P_GATE_R + 3u];
        } else {
            r = s1[P_GATE_R + 0u];
        }
    }
    let qs = abs(ds) - (hw - r);
    let qt = abs(dt) - (hh - r);
    var d = length(max(vec2<f32>(qs, qt), vec2<f32>(0.0))) + min(max(qs, qt), 0.0) - r;
    var side: u32;
    var along: f32;
    var len_s: f32;
    if (qs > qt) {
        if (ds > 0.0) {
            side = 1u;
        } else {
            side = 3u;
        }
        along = dt + hh;
        len_s = 2.0 * hh;
    } else {
        if (dt > 0.0) {
            side = 2u;
        } else {
            side = 0u;
        }
        along = ds + hw;
        len_s = 2.0 * hw;
    }
    let uu = clamp(along / len_s, 0.0, 1.0);
    var w = 0.0;
    for (var k = 0u; k < 3u; k += 1u) {
        w += s1[P_WOB_A + side * 3u + k] * sin(f32(k + 1u) * SPK_PI * uu + s1[P_WOB_PH + side * 3u + k]);
    }
    d -= w * sin(SPK_PI * uu);
    let nq = u32(s1[P_N_Q]);
    for (var k = 0u; k < nq; k += 1u) {
        let q_off = P_Q + Q_STRIDE * k;
        let q_sign = s1[q_off + 9u];
        var dq: f32;
        if (abs(q_sign) > 1.5) {
            let rr = max(vec2<f32>(s1[q_off + 2u], s1[q_off + 3u]), vec2<f32>(1e-4));
            dq = (length((st - vec2<f32>(s1[q_off], s1[q_off + 1u])) / rr) - 1.0) * min(rr.x, rr.y);
        } else {
            dq = os_sd_quad(st, q_off) - s1[q_off + 8u];
        }
        if (q_sign > 0.0) {
            d = min(d, dq);
        } else {
            d = max(d, -dq);
        }
    }
    if (s1[P_ROUGH_AMP] > 0.0) {
        let seed = u32(s1[P_ROUGH_SEED]);
        let per = max(s1[P_ROUGH_PERIOD], 1e-3);
        d += s1[P_ROUGH_AMP] * (os_value_noise(st.x / per, seed) + os_value_noise(st.y / per, seed ^ 0x5bd1e995u) - 1.0);
    }
    return d;
}

fn os_penumbra(d: f32, r: f32) -> f32 {
    if (r <= 1e-6) {
        if (d < 0.0) {
            return 1.0;
        }
        return 0.0;
    }
    let uu = clamp(-d / r, -1.0, 1.0);
    return 0.5 + (uu * sqrt(max(1.0 - uu * uu, 0.0)) + asin(uu)) * (1.0 / SPK_PI);
}

fn os_sample_frame(fx_in: f32, fy_in: f32, fw: u32, fh: u32) -> vec3<f32> {
    let fx = clamp(fx_in, 0.0, f32(fw) - 1.0);
    let fy = clamp(fy_in, 0.0, f32(fh) - 1.0);
    let x0 = u32(floor(fx));
    let y0 = u32(floor(fy));
    let x1 = min(x0 + 1u, fw - 1u);
    let y1 = min(y0 + 1u, fh - 1u);
    let ax = fx - f32(x0);
    let ay = fy - f32(y0);
    let i00 = 3u * (y0 * fw + x0);
    let i01 = 3u * (y0 * fw + x1);
    let i10 = 3u * (y1 * fw + x0);
    let i11 = 3u * (y1 * fw + x1);
    let a = vec3<f32>(s0[i00], s0[i00 + 1u], s0[i00 + 2u]);
    let b = vec3<f32>(s0[i01], s0[i01 + 1u], s0[i01 + 2u]);
    let c = vec3<f32>(s0[i10], s0[i10 + 1u], s0[i10 + 2u]);
    let d = vec3<f32>(s0[i11], s0[i11 + 1u], s0[i11 + 2u]);
    return mix(mix(a, b, ax), mix(c, d, ax), ay);
}

fn os_leak_edge(st: vec2<f32>, rear: vec3<f32>, front: vec3<f32>, amp: f32, f: f32) -> vec3<f32> {
    let w_film = s1[P_FILM_W];
    if (st.y < 0.0 || st.y > w_film) {
        return vec3<f32>(0.0);
    }
    let s = st.x + s1[P_EDGE_SHIFT];
    var e = vec3<f32>(0.0);
    for (var k = 0u; k < 2u; k += 1u) {
        var d_edge = st.y;
        if (k != 0u) {
            d_edge = w_film - st.y;
        }
        let d = max(d_edge, 0.0);
        let p1 = s1[P_EDGE_PH + 2u * k];
        let p2 = s1[P_EDGE_PH + 2u * k + 1u];
        let k1 = s1[P_EDGE_K];
        let k2 = s1[P_EDGE_K + 1u];
        let w = 0.55 * sin(k1 * s + p1) + 0.33 * sin(k2 * s + p2) + 0.12 * sin(2.9 * k2 * s + p1 + p2);
        let w2 = 0.6 * sin(k1 * s + p2 + 2.1) + 0.4 * sin(k2 * s + p1 + 0.7);
        let len_e = max(s1[P_EDGE_L + k] * exp(s1[P_EDGE_U + k] * w), 1e-3);
        let str_e = s1[P_EDGE_S + k] * exp2(s1[P_EDGE_JIT] * (0.6 * w + 0.4 * w2));
        let tlen = len_e * max(s1[P_EDGE_TLEN], 1.0);
        var p = exp(-d / len_e) + s1[P_EDGE_TAIL] * exp(-d / tlen);
        let rows = s1[P_PERF_ROWS];
        var row_here = rows < 0.5;
        if (!row_here) {
            if (rows < 1.5) {
                row_here = (k == 0u);
            } else {
                row_here = (k == 1u);
            }
        }
        if (s1[P_EDGE_PA] > 0.0 && row_here) {
            let dh = max(max(s1[P_EDGE_P0] - d, d - s1[P_EDGE_P1]), 0.0);
            p += s1[P_EDGE_PA] * exp(-dh / tlen);
        }
        let core = exp(-d / (len_e * max(s1[P_EDGE_CORE], 1e-3)));
        e += str_e * ((1.0 - f) * p * rear + f * core * front);
    }
    return amp * e;
}

fn os_leak_kind_field(st: vec2<f32>, kind: f32, rear: vec3<f32>, front: vec3<f32>) -> vec3<f32> {
    let w_film = s1[P_FILM_W];
    let amp = s1[P_LEAK_AMP];
    let f = s1[P_LEAK_FRONT];
    var edge_dist = w_film - st.y;
    if (s1[P_LEAK_EDGE] < 0.5) {
        edge_dist = st.y;
    }
    let d_edge = max(edge_dist, 0.0);
    let across = exp(-d_edge / max(s1[P_LEAK_LAMBDA], 1e-3));
    var p: f32;
    var core: f32;
    if (kind < 1.5) {
        let d = st.x - s1[P_LEAK_SC] + s1[P_LEAK_TILT] * (st.y - 0.5 * w_film);
        var sig = s1[P_LEAK_SIG_B];
        if (d * s1[P_LEAK_DIR] > 0.0) {
            sig = s1[P_LEAK_SIG_A];
        }
        p = exp(-0.5 * d * d / max(sig * sig, 1e-6));
        let c = s1[P_LEAK_CORE];
        core = exp(-0.5 * d * d / max(c * c, 1e-6));
    } else if (kind < 2.5) {
        let x = (st.x - s1[P_LEAK_SC]) * s1[P_LEAK_DIR] + s1[P_LEAK_TILT] * (st.y - 0.5 * w_film);
        let len_w = max(s1[P_LEAK_LEN], 1e-3);
        p = exp(-max(x, -0.5 * len_w) / len_w);
        core = p;
    } else {
        let dd = st - vec2<f32>(s1[P_LEAK_SC], s1[P_LEAK_ST]);
        let ca = cos(s1[P_LEAK_TILT]);
        let sa = sin(s1[P_LEAK_TILT]);
        let q = vec2<f32>(ca * dd.x + sa * dd.y, (ca * dd.y - sa * dd.x) / max(s1[P_LEAK_SIG_B], 0.1));
        let rho = length(q);
        var th = 0.0;
        if (rho > 0.0) {
            th = spk_atan2(q.y, q.x);
        }
        let ph = 6.2831853 * s1[P_LEAK_DIR];
        let edge = 0.55 * cos(2.0 * th + ph) + 0.30 * cos(3.0 * th + 2.7 * ph + 1.3) + 0.15 * cos(5.0 * th + 4.1 * ph + 2.1);
        let r = max(s1[P_LEAK_LEN], 1e-3) * (1.0 + s1[P_LEAK_CORE] * edge);
        let uu = rho / r;
        let window = exp(-uu * uu * uu * uu);
        let scatter = exp(-max(rho - r, 0.0) / max(s1[P_LEAK_SIG_A], 1e-3));
        p = 8.0 * window + 0.125 * scatter;
        return amp * ((1.0 - f) * p * rear + f * p * front);
    }
    return amp * across * ((1.0 - f) * p * rear + f * core * front);
}

fn os_leak_field(st: vec2<f32>) -> vec3<f32> {
    let kind = s1[P_LEAK_KIND];
    let rear = vec3<f32>(s1[P_LEAK_REAR_R], s1[P_LEAK_REAR_G], s1[P_LEAK_REAR_B]);
    let front = vec3<f32>(s1[P_LEAK_FRONT_R], s1[P_LEAK_FRONT_G], s1[P_LEAK_FRONT_B]);
    var e = vec3<f32>(0.0);
    if (kind > 0.5) {
        e = os_leak_kind_field(st, kind, rear, front);
    }
    if (s1[P_EDGE_AMP] > 0.0) {
        e += os_leak_edge(st, rear, front, s1[P_EDGE_AMP], s1[P_EDGE_FRONT]);
    }
    return e;
}

fn os_lens_falloff(sg: vec2<f32>) -> f32 {
    let c = vec2<f32>(s1[P_GS0] + 0.5 * s1[P_GW], s1[P_GT0] + 0.5 * s1[P_GH]);
    let fl = max(s1[P_FALLOFF_F], 1.0);
    let r2 = dot(sg - c, sg - c);
    let cos_t = fl * inverseSqrt(fl * fl + r2);
    return spk_pow_pos(cos_t, s1[P_FALLOFF_N] * s1[P_FALLOFF]);
}

// `s0`: frame, `s1`: P[313], `dst0`: out; iv[0].x = canvas_pixels
@compute @workgroup_size(256, 1, 1)
fn spk_overscan_canvas(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let cw = u32(s1[P_CW]);
    let st = os_canvas_to_film(f32(i % cw), f32(i / cw));
    let w_film = s1[P_FILM_W];
    var e = vec3<f32>(0.0);
    if (s1[P_CARRIER] > 1.5 || (st.y >= 0.0 && st.y <= w_film)) {
        var sg = st;
        var shift = 0.0;
        if (s1[P_PAIR_ADV] > 0.0 && st.x > s1[P_GS0] + 0.5 * (s1[P_GW] + s1[P_PAIR_ADV])) {
            shift = s1[P_PAIR_ADV];
            sg.x -= shift;
        }
        if (s1[P_NB_NEXT] > 0.0) {
            let mid = s1[P_GS0] + 0.5 * s1[P_GW];
            if (st.x > mid + 0.5 * s1[P_NB_NEXT]) {
                shift = s1[P_NB_NEXT];
                sg.x -= shift;
            } else if (st.x < mid - 0.5 * s1[P_NB_PREV]) {
                shift = -s1[P_NB_PREV];
                sg.x -= shift;
            }
        }
        let cov = os_penumbra(os_gate_sdf(sg), s1[P_PENUMBRA]);
        let nb = s1[P_NB_NEXT] > 0.0;
        var s_at = st.x;
        if (nb) {
            s_at = sg.x;
        }
        if (cov > 0.0) {
            let px = s1[P_PX];
            var fx: f32;
            var fy: f32;
            if (s1[P_VERTICAL] < 0.5) {
                fx = (s_at - s1[P_GS0]) / px - 0.5;
                fy = (st.y - s1[P_GT0]) / px - 0.5;
            } else {
                fx = (s1[P_GT0] + s1[P_GH] - st.y) / px - 0.5;
                fy = (s_at - s1[P_GS0]) / px - 0.5;
            }
            let sampled = os_sample_frame(fx, fy, u32(s1[P_FW]), u32(s1[P_FH]));
            if (s1[P_FALLOFF] > 0.0) {
                e += (cov * os_lens_falloff(sg)) * sampled;
            } else {
                e += cov * sampled;
            }
        }
        let d_gate = os_gate_sdf(sg);
        if (s1[P_FLARE_AMP] > 0.0 && d_gate > -0.02 && d_gate < 6.0 * s1[P_FLARE_WIDTH]) {
            let px = s1[P_PX];
            var extra = shift;
            if (nb) {
                extra = 0.0;
            }
            let in_s = clamp(sg.x, s1[P_GS0] + 0.12, s1[P_GS0] + s1[P_GW] - 0.12) + extra;
            let in_t = clamp(st.y, s1[P_GT0] + 0.12, s1[P_GT0] + s1[P_GH] - 0.12);
            var fx: f32;
            var fy: f32;
            if (s1[P_VERTICAL] < 0.5) {
                fx = (in_s - s1[P_GS0]) / px - 0.5;
                fy = (in_t - s1[P_GT0]) / px - 0.5;
            } else {
                fx = (s1[P_GT0] + s1[P_GH] - in_t) / px - 0.5;
                fy = (in_s - s1[P_GS0]) / px - 0.5;
            }
            let edge_light = os_sample_frame(fx, fy, u32(s1[P_FW]), u32(s1[P_FH]));
            let prof = exp(-max(d_gate, 0.0) / s1[P_FLARE_WIDTH]);
            e += s1[P_FLARE_AMP] * prof * edge_light;
        }
        let d_top = max(st.y, 0.0);
        let d_bot = max(w_film - st.y, 0.0);
        let seed = u32(s1[P_FOG_SEED]);
        let period = max(s1[P_FOG_PERIOD], 0.1);
        let nz = 0.6 * os_value_noise(st.x / period, seed) + 0.4 * os_value_noise(st.x / (0.37 * period), seed ^ 0xA5A5A5A5u);
        var fog = s1[P_FOG_AMP] * exp(-min(d_top, d_bot) / max(s1[P_FOG_WIDTH], 1e-3)) * (0.3 + 0.7 * nz);
        let nl = u32(s1[P_N_LEAKS]);
        for (var k = 0u; k < nl; k += 1u) {
            let b = P_LEAKS + 5u * k;
            var dd = d_bot;
            if (s1[b + 1u] < 0.5) {
                dd = d_top;
            }
            let ds = st.x - s1[b];
            fog += s1[b + 2u] * exp(-ds * ds / (2.0 * s1[b + 3u] * s1[b + 3u])) * exp(-dd / s1[b + 4u]);
        }
        e += fog * vec3<f32>(s1[P_FOG_R], s1[P_FOG_G], s1[P_FOG_B]);
        if (s1[P_LEAK_KIND] > 0.5 || s1[P_EDGE_AMP] > 0.0) {
            e += os_leak_field(st);
        }
    }
    dst0[3u * i] = e.x;
    dst0[3u * i + 1u] = e.y;
    dst0[3u * i + 2u] = e.z;
}

// `s0`: frame, `s1`: P[313], `dst0`: out; iv[0].x = pixels
@compute @workgroup_size(256, 1, 1)
fn spk_leak_frame(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let cw = u32(s1[P_CW]);
    let x = f32(i % cw);
    let y = f32(i / cw);
    let px = s1[P_PX];
    var st: vec2<f32>;
    if (s1[P_VERTICAL] < 0.5) {
        st = vec2<f32>(s1[P_GS0] + (x + 0.5) * px, s1[P_GT0] + (y + 0.5) * px);
    } else {
        st = vec2<f32>(s1[P_GS0] + (y + 0.5) * px, s1[P_GT0] + s1[P_GH] - (x + 0.5) * px);
    }
    let e = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]) + os_leak_field(st);
    dst0[3u * i] = e.x;
    dst0[3u * i + 1u] = e.y;
    dst0[3u * i + 2u] = e.z;
}

// `s0`: mask (`mw * mh`), `dst0`: canvas (in-place add!)
// iv[0].x = mask_pixels
// fv[0] = (x0, y0, mw, mh), fv[1] = (cw, ch, 0, 0), fv[2] = (e_r, e_g, e_b, 0)
@compute @workgroup_size(256, 1, 1)
fn spk_overscan_add_mask(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let mw = u32(u.fv[0].z);
    let x = i32(u.fv[0].x) + i32(i % mw);
    let y = i32(u.fv[0].y) + i32(i / mw);
    let cw = i32(u.fv[1].x);
    let ch = i32(u.fv[1].y);
    if (x < 0 || y < 0 || x >= cw || y >= ch) {
        return;
    }
    let c = s0[i];
    if (c <= 0.0) {
        return;
    }
    let o = 3u * (u32(y) * u32(cw) + u32(x));
    dst0[o] += c * u.fv[2].x;
    dst0[o + 1u] += c * u.fv[2].y;
    dst0[o + 2u] += c * u.fv[2].z;
}

struct PerfHit {
    d: f32,
    hole: u32,
}

fn os_perf_sdf(st: vec2<f32>) -> PerfHit {
    let w_film = s1[P_FILM_W];
    let pitch = s1[P_PERF_PITCH];
    let ph = s1[P_PERF_PHASE];
    let k = floor((st.x - ph - 0.5 * s1[P_PERF_W]) / pitch + 0.5);
    let top = st.y < 0.5 * w_film;
    if ((s1[P_PERF_ROWS] > 0.5 && s1[P_PERF_ROWS] < 1.5 && !top) || (s1[P_PERF_ROWS] > 1.5 && top)) {
        return PerfHit(1.0e3, 0u);
    }
    let seed = u32(s1[P_PERF_SEED]);
    var jit = 1.0;
    if (s1[P_PERF_JIT] > 0.0) {
        jit = s1[P_PERF_JIT];
    }
    var rmin = 0.3;
    if (s1[P_PERF_RMIN] > 0.0) {
        rmin = s1[P_PERF_RMIN];
    }
    var rmax = 0.6;
    if (s1[P_PERF_RMAX] > 0.0) {
        rmax = s1[P_PERF_RMAX];
    }
    var row_bit = 1;
    if (top) {
        row_bit = 0;
    }
    let hole = os_hash_u(bitcast<u32>(i32(k) * 2 + row_bit) * 0x9E3779B9u ^ seed);
    let h16 = i32(hole & 0xFFFFu);
    let j0 = os_hash_f(h16, seed ^ 0x1u) - 0.5;
    let j1 = os_hash_f(h16, seed ^ 0x2u) - 0.5;
    let j2 = os_hash_f(h16, seed ^ 0x3u) - 0.5;
    let j3 = os_hash_f(h16, seed ^ 0x4u) - 0.5;
    let j4 = os_hash_f(h16, seed ^ 0x5u) - 0.5;
    let wa = s1[P_PERF_W] + 0.016 * jit * j2;
    let hc = s1[P_PERF_H] + 0.016 * jit * j3;
    let r = clamp(s1[P_PERF_R] + 0.08 * jit * j4, rmin, rmax);
    let sc = ph + k * pitch + 0.5 * s1[P_PERF_W] + 0.020 * jit * j0;
    var tc_base = w_film - s1[P_PERF_EDGE] - 0.5 * s1[P_PERF_H];
    if (top) {
        tc_base = s1[P_PERF_EDGE] + 0.5 * s1[P_PERF_H];
    }
    let tc = tc_base + 0.024 * jit * j1 + s1[P_PERF_DT];
    var d: f32;
    if (s1[P_PERF_SHAPE] > 0.5) {
        let pd = vec2<f32>(st.x - sc, st.y - tc);
        d = max(length(pd) - (0.5 * hc - r), abs(pd.x) - (0.5 * wa - r)) - r;
    } else {
        let q = abs(vec2<f32>(st.x - sc, st.y - tc)) - vec2<f32>(0.5 * wa - r, 0.5 * hc - r);
        d = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    }
    let rough = 0.001 + 0.003 * os_hash_f(h16, seed ^ 0x6u);
    d += rough * (os_value_noise(st.x / 0.05, seed ^ 0x77u) + os_value_noise(st.y / 0.05, seed ^ 0x99u) - 1.0) * 2.0;
    if (os_hash_f(h16, seed ^ 0x7u) < 0.25) {
        let ang = 6.2831853 * os_hash_f(h16, seed ^ 0x8u);
        let pb = vec2<f32>(sc, tc) + vec2<f32>(cos(ang) * 0.5 * wa, sin(ang) * 0.5 * hc);
        let sig = 0.020 + 0.030 * os_hash_f(h16, seed ^ 0x9u);
        var sgn = 1.0;
        if (os_hash_f(h16, seed ^ 0xAu) < 0.5) {
            sgn = -1.0;
        }
        let amp = sgn * (0.006 + 0.010 * os_hash_f(h16, seed ^ 0xBu));
        let dd = st - pb;
        d += amp * exp(-dot(dd, dd) / (sig * sig));
    }
    return PerfHit(d, hole);
}

fn os_erf_as(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * abs(x));
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * exp(-x * x);
    if (x < 0.0) {
        return -y;
    }
    return y;
}

fn os_film_alpha(st: vec2<f32>) -> f32 {
    let w_film = s1[P_FILM_W];
    let px = s1[P_PX];
    var a = clamp(min(st.y, w_film - st.y) / px + 0.5, 0.0, 1.0);
    if (s1[P_CARRIER] > 1.5) {
        a = 1.0;
    }
    if (s1[P_PERFORATED] > 0.5) {
        let sigma = sqrt(HOLE_EDGE_SIGMA * HOLE_EDGE_SIGMA + 0.0961 * px * px);
        let phit = os_perf_sdf(st);
        a *= 0.5 + 0.5 * os_erf_as(phit.d / (1.41421356 * sigma));
    }
    return a;
}

// `s1`: P[313], `dst0`: cov; iv[0].x = pixels
@compute @workgroup_size(256, 1, 1)
fn spk_overscan_picture_weight(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let cw = u32(s1[P_CW]);
    let st = os_canvas_to_film(f32(i % cw), f32(i / cw));
    var cov = 0.0;
    if (s1[P_CARRIER] > 1.5 || (st.y >= 0.0 && st.y <= s1[P_FILM_W])) {
        var sg = st;
        if (s1[P_PAIR_ADV] > 0.0 && st.x > s1[P_GS0] + 0.5 * (s1[P_GW] + s1[P_PAIR_ADV])) {
            sg.x -= s1[P_PAIR_ADV];
        }
        if (s1[P_NB_NEXT] > 0.0) {
            let mid = s1[P_GS0] + 0.5 * s1[P_GW];
            if (st.x > mid + 0.5 * s1[P_NB_NEXT]) {
                sg.x -= s1[P_NB_NEXT];
            } else if (st.x < mid - 0.5 * s1[P_NB_PREV]) {
                sg.x += s1[P_NB_PREV];
            }
        }
        cov = os_penumbra(os_gate_sdf(sg), s1[P_PENUMBRA]);
    }
    dst0[3u * i] = cov;
    dst0[3u * i + 1u] = cov;
    dst0[3u * i + 2u] = cov;
}

// `s0`: rgb, `s1`: P[313], `s2`: edr_lut, `s3`: w_cov, `dst0`: out
// iv[0].x = pixels; fv[0..2] = edr_params[0..8]
@compute @workgroup_size(256, 1, 1)
fn spk_edr_weighted(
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
    var k = s3[3u * i];
    if (k >= 1.0 - 1e-6) {
        k = 1.0;
    }
    if (k > 1e-6) {
        let cw = u32(s1[P_CW]);
        k *= os_film_alpha(os_canvas_to_film(f32(i % cw), f32(i / cw)));
    }
    if (k <= 1e-6) {
        dst0[3u * i] = r;
        dst0[3u * i + 1u] = g;
        dst0[3u * i + 2u] = b;
        return;
    }
    let y = max(u.fv[0].x * r + u.fv[0].y * g + u.fv[0].z * b, 0.0);
    let toe = u.fv[1].y;
    let shoulder = u.fv[1].z;
    var mapped = y;
    if (y > 0.0 && (y < toe || y > shoulder)) {
        let count = max(u32(u.fv[1].w), 2u);
        let uu = clamp((log2(y) - u.fv[0].w) * u.fv[1].x, 0.0, 1.0) * f32(count - 1u);
        let i0 = min(u32(floor(uu)), count - 2u);
        let t = uu - f32(i0);
        mapped = exp2(mix(s2[i0], s2[i0 + 1u], t));
    }
    let scale = mapped / (y + 1e-10);
    if (k >= 1.0) {
        dst0[3u * i] = r * scale;
        dst0[3u * i + 1u] = g * scale;
        dst0[3u * i + 2u] = b * scale;
        return;
    }
    dst0[3u * i] = r + (r * scale - r) * k;
    dst0[3u * i + 1u] = g + (g * scale - g) * k;
    dst0[3u * i + 2u] = b + (b * scale - b) * k;
}

// `s0`: cmy, `s1`: P[313], `dst0`: out; iv[0].x = pixels
@compute @workgroup_size(256, 1, 1)
fn spk_overscan_film_present(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let cw = u32(s1[P_CW]);
    let a = os_film_alpha(os_canvas_to_film(f32(i % cw), f32(i / cw)));
    let c = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]);
    let hole = vec3<f32>(s1[P_HOLE_C], s1[P_HOLE_M], s1[P_HOLE_Y]);
    let r3 = a * c + (1.0 - a) * hole;
    dst0[3u * i] = r3.x;
    dst0[3u * i + 1u] = r3.y;
    dst0[3u * i + 2u] = r3.z;
}

// `s0`: rgb, `s1`: P[313], `dst0`: out; iv[0].x = pixels
@compute @workgroup_size(256, 1, 1)
fn spk_overscan_light(
    @builtin(global_invocation_id) gid3: vec3<u32>,
    @builtin(num_workgroups) nwgs: vec3<u32>,
) {
    let i = flat_gid(gid3, nwgs);
    if (i >= ui(0u)) {
        return;
    }
    let cw = u32(s1[P_CW]);
    let st = os_canvas_to_film(f32(i % cw), f32(i / cw));
    let a = os_film_alpha(st);
    let white = s1[P_HOLES_LIGHT] > 0.5;
    var light = vec3<f32>(s1[P_LIGHT_R], s1[P_LIGHT_G], s1[P_LIGHT_B]);
    var c = vec3<f32>(s0[3u * i], s0[3u * i + 1u], s0[3u * i + 2u]);
    if (s1[P_PERFORATED] > 0.5) {
        let phit = os_perf_sdf(st);
        let d = phit.d;
        let seed = u32(s1[P_PERF_SEED]);
        let h = i32(phit.hole & 0xFFFFu);
        if (d > -0.03 && d < 0.15) {
            let eps = 0.003;
            let gx = os_perf_sdf(st + vec2<f32>(eps, 0.0)).d - os_perf_sdf(st - vec2<f32>(eps, 0.0)).d;
            let gy = os_perf_sdf(st + vec2<f32>(0.0, eps)).d - os_perf_sdf(st - vec2<f32>(0.0, eps)).d;
            let g_vec = vec2<f32>(gx, gy);
            let nrm = g_vec / max(length(g_vec), 1e-6);
            let vdir = vec2<f32>(s1[P_WALL_VS], s1[P_WALL_VT]);
            let per_hole = 0.4 + 0.6 * os_hash_f(h, seed ^ 0xE1u);
            let patch_w = spk_smoothstep(
                0.25,
                0.75,
                0.5 * (os_value_noise(st.x / 0.35, seed ^ bitcast<u32>(h)) + os_value_noise(st.y / 0.35, seed ^ bitcast<u32>(h) ^ 0x3Cu)),
            );
            let side = 0.6 + 0.8 * max(0.0, dot(nrm, vdir));
            let k = per_hole * patch_w * side;
            let tint = mix(vec3<f32>(1.0), vec3<f32>(s1[P_BASE_R], s1[P_BASE_G], s1[P_BASE_B]), 0.3);
            let lam = s1[P_WALL_SCATTER];
            if (d >= 0.0) {
                let lift = s1[P_WALL_GLOW] * k * exp(-d / lam);
                var w_mul = vec3<f32>(1.0);
                if (white) {
                    w_mul = light;
                }
                c += lift * tint * w_mul;
            } else if (white && os_hash_f(h, seed ^ 0xE4u) < 0.5) {
                light *= vec3<f32>(1.0) - 0.12 * k * (vec3<f32>(1.0) - tint) * exp(d / 0.012);
            }
        }
        if (white && d >= 0.0) {
            var stp = 0.0;
            if (os_hash_f(h, seed ^ 0xC5u) >= 0.5) {
                stp = 1.0;
            }
            let fl = 0.012 * os_hash_f(h, seed ^ 0xC4u) * stp;
            c += fl * exp(-d / 0.025) * light;
        }
    }
    let w_film = s1[P_FILM_W];
    let px = s1[P_PX];
    var on_strip = clamp(min(st.y, w_film - st.y) / px + 0.5, 0.0, 1.0);
    if (s1[P_CARRIER] > 1.5) {
        on_strip = 1.0;
    }
    var in_film = 0.0;
    if (on_strip > 0.0) {
        in_film = a / on_strip;
    }
    let r3 = mix(vec3<f32>(s1[P_CARRIER]), mix(light, c, in_film), on_strip);
    dst0[3u * i] = r3.x;
    dst0[3u * i + 1u] = r3.y;
    dst0[3u * i + 2u] = r3.z;
}
