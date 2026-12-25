"""Single-sequence BF16 Qwen3.5 convolution, SiLU and head normalization."""

import mlx.core as mx
import mlx.nn as nn


def silu_table():
    # Use MLX's own rounded result for each possible BF16 convolution output.
    return nn.silu(mx.arange(65536).astype(mx.uint16).view(mx.bfloat16))


# One SIMD group owns a 128-element head. The four consecutive channels
# per lane preserve the reduction order of MLX RMSNorm on the M5 Max.
_kernel = mx.fast.metal_kernel(
    name="lumine_gdn_conv",
    input_names=["prev", "src", "weight", "lut"],
    output_names=["q", "k", "v"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    uint t = row / 64;
    uint h = row % 64;
    uint offset = h * 128 + lane * 4;
    float acc[4] = {};
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            uint d = offset + j;
            bfloat x = (t+i < 3) ? prev[(t+i)*8192 + d] : src[(t+i-3)*8192 + d];
            acc[j] += float(x) * float(weight[i*8192 + d]);
        }
    }
    bfloat y[4];
    float norm = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        y[j] = lut[as_type<ushort>(bfloat(acc[j]))];
        norm += float(y[j]) * float(y[j]);
    }
    if (h < 32) {
        float rstd = metal::precise::rsqrt(simd_sum(norm) / 128.0f + 1.e-6f / 128.0f);
        // Round to BF16 before multiplying by 1/128 (Q) or 1/sqrt(128) (K).
        bfloat scale = h < 16 ? bfloat(1.0f/128.0f) : bfloat(0.08838834764831845f);
        for (uint j = 0; j < 4; ++j)
            y[j] = bfloat(float(y[j]) * rstd) * scale;
    }
    for (uint j = 0; j < 4; ++j) {
        uint d = offset + j;
        if (h < 16) q[t*2048+d] = y[j];
        else if (h < 32) k[t*2048+d-2048] = y[j];
        else v[t*4096+d-4096] = y[j];
    }
    """)


def packed_qkv(prev, src, weight, lut):
    length = src.shape[1]
    return _kernel(
        inputs=[prev, src, mx.contiguous(weight[:, :, 0].T), lut],
        grid=(length * 64 * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, length, heads, 128) for heads in (16, 16, 32)],
        output_dtypes=[mx.bfloat16] * 3,
    )
