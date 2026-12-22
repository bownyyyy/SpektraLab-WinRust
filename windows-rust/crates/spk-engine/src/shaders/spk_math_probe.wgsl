// spk_math_probe.wgsl -- Startup IEEE-754 non-fast-math & FMA / Dekker residual probe.
// Concatenated after `spk_common.wgsl` (uses `s0` at binding 0 and `dst0` at binding 4).

@compute @workgroup_size(64, 1, 1)
fn spk_math_probe(@builtin(global_invocation_id) gid3: vec3<u32>) {
    let i = gid3.x;
    if (i >= 64u) {
        return;
    }
    let a = s0[2u * i];
    let b = s0[2u * i + 1u];
    let p_fma = two_prod_fma(a, b);
    let p_dek = two_prod_dekker(a, b);
    dst0[i] = p_fma.lo;
    dst0[64u + i] = p_dek.lo;
    if (i == 0u) {
        let eps_a = s0[128u];
        let big_b = s0[129u];
        dst0[128u] = ieee_f32(eps_a + big_b) - big_b;
        let ts = two_sum(big_b, eps_a);
        dst0[129u] = ts.lo;
    }
}
