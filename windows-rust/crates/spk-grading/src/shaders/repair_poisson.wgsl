// `repair_poisson.wgsl` — Pre-film log-exposure (`ln(max(v, 0) + 1e-4)`) Chebyshev Red-Black SOR
// Poisson solver (`RepairPass.swift`) with strict `ConvexQuad` (`Ask.inside`) cut-edge isolation:
// pixels outside `crop_quad` are never read as Dirichlet boundaries, donor gradients, or written.

struct RepairBoxUniforms {
    img_w: u32,
    img_h: u32,
    box_x0: u32,
    box_y0: u32,
    box_w: u32,
    box_h: u32,
    parity: u32,               // 0 = red, 1 = black
    _pad0: u32,
    omega: f32,                // Chebyshev SOR `2 / (1 + sin(pi / (2R + 3)))`
    _p1: f32,
    _p2: f32,
    _p3: f32,
    // Ordered `ConvexQuad` corners `[tl, tr, br, bl]` in normalized `[0, 1]` source coords
    q01: vec4<f32>,            // (tl.x, tl.y, tr.x, tr.y)
    q23: vec4<f32>,            // (br.x, br.y, bl.x, bl.y)
};

// Mask flags per box pixel:
// `alpha > 0.0` => inside hole `Omega` AND inside `ConvexQuad`; `alpha == 0.0` => fixed/outside.
@group(0) @binding(0) var<uniform> u_rep: RepairBoxUniforms;
@group(0) @binding(1) var<storage, read> hole_alpha: array<f32>;
@group(0) @binding(2) var<storage, read> quad_inside: array<u32>;
@group(0) @binding(3) var<storage, read> boundary_log_rgb: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> donor_log_rgb: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> sol_log_rgb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> max_res_bits: atomic<u32>;

@compute @workgroup_size(16, 16, 1)
fn repair_sor_rb(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u_rep.box_w || gid.y >= u_rep.box_h) {
        return;
    }
    // Red-Black checkerboard ordering
    if (((gid.x + gid.y) & 1u) != u_rep.parity) {
        return;
    }
    let idx = gid.y * u_rep.box_w + gid.x;
    if (quad_inside[idx] == 0u || hole_alpha[idx] <= 0.0) {
        return;
    }

    let g_p = donor_log_rgb[idx].xyz;
    let u_old = sol_log_rgb[idx].xyz;

    var rhs = vec3<f32>(0.0);
    var deg = 0.0;

    // 4-connected stencil; neighbors outside the box OR outside `ConvexQuad` (`quad_inside == 0`)
    // are treated as homogeneous zero-flux Neumann boundaries (never read!), guaranteeing zero
    // bleed across the pre-film `ConvexQuad` cut edge.
    if (gid.x > 0u) {
        let n_idx = idx - 1u;
        if (quad_inside[n_idx] != 0u) {
            let u_q = select(boundary_log_rgb[n_idx].xyz, sol_log_rgb[n_idx].xyz, hole_alpha[n_idx] > 0.0);
            rhs += u_q + (g_p - donor_log_rgb[n_idx].xyz);
            deg += 1.0;
        }
    }
    if (gid.x + 1u < u_rep.box_w) {
        let n_idx = idx + 1u;
        if (quad_inside[n_idx] != 0u) {
            let u_q = select(boundary_log_rgb[n_idx].xyz, sol_log_rgb[n_idx].xyz, hole_alpha[n_idx] > 0.0);
            rhs += u_q + (g_p - donor_log_rgb[n_idx].xyz);
            deg += 1.0;
        }
    }
    if (gid.y > 0u) {
        let n_idx = idx - u_rep.box_w;
        if (quad_inside[n_idx] != 0u) {
            let u_q = select(boundary_log_rgb[n_idx].xyz, sol_log_rgb[n_idx].xyz, hole_alpha[n_idx] > 0.0);
            rhs += u_q + (g_p - donor_log_rgb[n_idx].xyz);
            deg += 1.0;
        }
    }
    if (gid.y + 1u < u_rep.box_h) {
        let n_idx = idx + u_rep.box_w;
        if (quad_inside[n_idx] != 0u) {
            let u_q = select(boundary_log_rgb[n_idx].xyz, sol_log_rgb[n_idx].xyz, hole_alpha[n_idx] > 0.0);
            rhs += u_q + (g_p - donor_log_rgb[n_idx].xyz);
            deg += 1.0;
        }
    }

    if (deg <= 0.0) {
        return;
    }

    let gs_target = rhs / deg;
    let u_new = u_old + u_rep.omega * (gs_target - u_old);
    sol_log_rgb[idx] = vec4<f32>(u_new, 1.0);

    let diff = abs(gs_target - u_old);
    let r_max = max(diff.x, max(diff.y, diff.z));
    // Positive IEEE-754 f32 bit patterns are monotonically ordered under `atomicMax`!
    if (r_max > 0.0) {
        atomicMax(&max_res_bits, bitcast<u32>(r_max));
    }
}

// Commit pass: dispatched strictly over `(box_w, box_h)` (`base_linear_tex` is the `(box_w, box_h)` sub-rect),
// writing healed linear ProPhoto RGB back ONLY where `quad_inside != 0 && hole_alpha > 0`.
@group(1) @binding(0) var base_linear_tex: texture_2d<f32>;
@group(1) @binding(1) var out_linear_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(16, 16, 1)
fn repair_commit_box(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bx = gid.x;
    let by = gid.y;
    if (bx >= u_rep.box_w || by >= u_rep.box_h) {
        return;
    }
    let gx = u_rep.box_x0 + bx;
    let gy = u_rep.box_y0 + by;
    if (gx >= u_rep.img_w || gy >= u_rep.img_h) {
        return;
    }
    let idx = by * u_rep.box_w + bx;
    let a = clamp(hole_alpha[idx], 0.0, 1.0);
    if (quad_inside[idx] != 0u && a > 0.0) {
        let orig = textureLoad(base_linear_tex, vec2<i32>(i32(bx), i32(by)), 0);
        let e = clamp(sol_log_rgb[idx].xyz, vec3<f32>(-12.0), vec3<f32>(16.0));
        let healed = max(exp(e) - vec3<f32>(1e-4), vec3<f32>(0.0));
        let blended = mix(orig.rgb, healed, a);
        textureStore(out_linear_tex, vec2<i32>(i32(gx), i32(gy)), vec4<f32>(blended, orig.a));
    }
}
