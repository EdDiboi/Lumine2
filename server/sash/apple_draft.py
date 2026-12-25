"""Affine 8-bit projections for a single 17-token verification block on M5 Max."""
import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import language as qwen

from sash.apple_affine import _affine
from sash.apple_sdpa import _is_supported


def supported():
    # MLX chooses its split-K schedule partly from the GPU core count.
    return (mx.default_device() == mx.gpu and _is_supported()
            and mx.device_info().get("device_name") == "Apple M5 Max")


_kernel = mx.fast.metal_kernel(
    name="draft_affine8",
    input_names=["x", "w", "scales", "biases"],
    output_names=["y"],
    header="#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
    source="""
    const int lane = thread_index_in_simdgroup;
    const int group = simdgroup_index_in_threadgroup;
    const int n = threadgroup_position_in_grid.x * 32;
    // Each lane owns two rows of four values in a 16x16 fragment.
    const int row = ((lane & 16) >> 2) + ((lane >> 1) & 3);
    const int col = (((lane & 8) >> 2) + (lane & 1)) * 4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto c = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    float acc[2][16] = {};
    constexpr int steps = K / (128 * WK);
    #pragma clang loop unroll(disable)
    for (int i = 0; i < steps; ++i) {
        const int block = group * steps + i;
        bfloat2 s[4], bias[4];
        uint4 bytes[8];
        // Restore two consecutive affine groups for each of four channels.
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int channel = n + row + t * 8;
            const int metadata = channel * (K / 64) + block * 2;
            s[t] = *(const device bfloat2*)(scales + metadata);
            bias[t] = *(const device bfloat2*)(biases + metadata);
            const int offset = channel * (K / 4) + block * 32 + col / 4;
            #pragma unroll
            for (int f = 0; f < 8; ++f) bytes[f][t] = w[offset + f * 4];
        }
        #pragma unroll
        for (int f = 0; f < 8; ++f) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float4 q = float4(as_type<uchar4>(bytes[f][t]));
                bfloat4 v = bfloat4(q * float(s[t][f / 4]) + float(bias[t][f / 4]));
                #pragma unroll
                for (int j = 0; j < 4; ++j) b[t * 4 + j] = v[j];
            }
            // Reuse the weight tile for both the first 16 tokens and the last token.
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = t == 0 ? row + h * 8 : 16;
                    const int offset = r * K + block * 128 + col + f * 16;
                    bfloat4 v = *(const device bfloat4*)(x + offset);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) a[h * 4 + j] = v[j];
                }
                #pragma unroll
                for (int j = 0; j < 16; ++j) c[j] = acc[t][j];
                op.run(a, b, c);
                #pragma unroll
                for (int j = 0; j < 16; ++j) acc[t][j] = c[j];
            }
        }
    }
    // Store each partition's two full fragments with the same lane layout.
    threadgroup float4 partial[(WK - 1) * 2 * 4 * 32];
    if (group > 0) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 v;
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = acc[t][j * 4 + k];
                partial[(((group - 1) * 2 + t) * 4 + j) * 32 + lane] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group != 0) return;
    // Preserve MLX's ordered FP32 sum of contiguous split-K partitions.
    #pragma unroll
    for (int part = 0; part < WK - 1; ++part) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float4 v = partial[((part * 2 + t) * 4 + j) * 32 + lane];
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[t][j * 4 + k] += v[k];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = t * 16 + row + (j % 2) * 8;
            if (r < 17) {
                bfloat4 v;
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[k] = bfloat(acc[t][j * 4 + k]);
                *(device bfloat4*)(y + r * N + n + col + (j / 2) * 16) = v;
            }
        }
    }
""")


def project(layer, x):
    """Called only from supported draft replay. Other projection layouts use MLX."""
    if (x.shape not in ((1, 17, 4096), (1, 17, 12288)) or x.dtype != mx.bfloat16
            or type(layer) is not nn.QuantizedLinear or layer.training):
        return layer(x)
    n, k = layer.weight.shape[0], x.shape[-1]
    if ((k, n) not in ((4096, 8192), (4096, 4096), (12288, 4096)) or not _affine(layer, k, n)):
        return layer(x)
    # Two K partitions for QKV and four for Z, output and MLP down.
    wk = 16384 // n
    return _kernel(
        inputs=[x, layer.weight, layer.scales, layer.biases],
        template=[("K", k), ("N", n), ("WK", wk)],
        grid=(n * wk, 1, 1), threadgroup=(32 * wk, 1, 1),
        output_shapes=[(1, 17, n)], output_dtypes=[mx.bfloat16],
    )[0]


def mlp(layer, x):
    """Keep the original gate, up and SwiGLU operations."""
    if type(layer) is not qwen.Qwen3_5MLP or layer.training:
        return layer(x)
    return project(layer.down_proj, qwen.swiglu(layer.gate_proj(x), layer.up_proj(x)))
