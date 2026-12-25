"""Fused BF16 residual add and weighted RMSNorm for 4096-wide prefill."""

import mlx.core as mx


# Match MLX's four adjacent values per lane and two successive SIMD sums.
# All 32 partials are populated, so no initialization pass is needed.
_kernel = mx.fast.metal_kernel(
    name="lumine_residual_rms",
    input_names=["x", "dx", "weight"],
    output_names=["hidden", "normed"],
    source="""
    const uint lane = thread_index_in_simdgroup;
    const uint col = 4 * thread_position_in_threadgroup.x;
    const uint idx = 4 * thread_position_in_grid.x;
    threadgroup float sums[32];
    bfloat h[4];
    float acc = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        h[i] = x[idx+i] + dx[idx+i];
        hidden[idx+i] = h[i];
        acc += float(h[i]) * float(h[i]);
    }
    float part = simd_sum(acc);
    if (lane == 0) sums[simdgroup_index_in_threadgroup] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = metal::precise::rsqrt(simd_sum(sums[lane]) / 4096.0f + 1.e-6f);
    for (uint i = 0; i < 4; ++i)
        normed[idx+i] = weight[col+i] * bfloat(float(h[i]) * scale);
    """)


def residual_norm(x, dx, norm):
    """Return the BF16 sum and its normalized value on a supported prefill path."""
    if (x.shape == dx.shape and x.shape[-1] == 4096 and norm.weight.shape == (4096,)
            and x.dtype == dx.dtype == norm.weight.dtype == mx.bfloat16
            and norm.eps == 1.e-6 and x.size):
        return _kernel(
            inputs=[x, dx, norm.weight], grid=(x.size // 4, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[x.shape, x.shape], output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
    h = x + dx
    return h, norm(h)
