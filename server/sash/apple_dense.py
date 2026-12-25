"""Exact batch-one BF16 MLP for the M5 prefill path."""

import mlx.core as mx

from sash.apple_affine import _dense, _header, _prefill


# Pack the activations only. A SIMD group owns 64 rows by 16 gate/up
# pairs, or 64 rows by 32 down-projection outputs.
_layout = """
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
"""

_pack = mx.fast.metal_kernel(
    name="prefill_dense_pack",
    input_names=["x"], output_names=["y"], header=_header,
    source=_layout + """
    uint idx = thread_position_in_grid.x;
    uint slot = idx / 32;
    uint row = (slot / 1024) * 64 + (slot % 4) * 16 + r;
    uint col = (slot / 4 % 256) * 16 + c;
    BF v;
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
        uint rr = min(row + 8*h, uint(x_shape[1]-1));
        bfloat4 p = *(const device bfloat4*)(x + rr*4096 + col);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) v[4*h+i] = p[i];
    }
    ((device BF*)y)[idx] = v;
    """,
)

# The native dense down projection uses three separate FP32 sums of 4096
# products, even when all rows fit in one prefill chunk. Preserve that order.
_project = _layout + """
    uint idx = thread_position_in_grid.x / 32;
    uint tile = idx % x_shape[0];
    uint col = idx / x_shape[0];
    auto a = (const device BF*)x + tile*(K/16)*128 + lane;
    Acc total[4][2] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += 4096) {
        Acc partial[4][2] = {};
        #pragma clang loop unroll(disable)
        for (uint k = base; k < base+4096; k += 32) {
            BF act[2][4], weights[2][2];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < 4; ++m)
                    act[j][m] = a[((k/16+j)*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2; ++n) {
                    auto p = (n ? right : left) + r*K + k + j*16 + c;
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        auto v = *(const device bfloat4*)(p + h*8*K);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) weights[j][n][4*h+i] = v[i];
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 4; ++m) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j)
                    accumulate(partial[m][0], partial[m][1], act[j][m], weights[j][0], weights[j][1]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 4; ++m) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                if constexpr (K == 4096) total[m][n] = partial[m][n];
                else total[m][n] += partial[m][n];
            }
        }
    }
"""

_gate = mx.fast.metal_kernel(
    name="prefill_dense_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source="""
    constexpr uint K = 4096;
    uint start = (thread_position_in_grid.x / 32 / x_shape[0]) * 16*K;
    auto left = gate + start;
    auto right = up + start;
    """ + _project + """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 4; ++m) {
        BF v;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            bfloat g = bfloat(total[m][0][i]);
            bfloat u = bfloat(total[m][1][i]);
            v[i] = lut[as_type<ushort>(g)] * u;
        }
        ((device BF*)y)[((tile*768+col)*4+m)*32+lane] = v;
    }
    """,
)

_down = mx.fast.metal_kernel(
    name="prefill_dense_down",
    input_names=["x", "w", "residual"], output_names=["y"], header=_header,
    source="""
    constexpr uint K = 12288;
    auto left = w + (thread_position_in_grid.x / 32 / x_shape[0]) * 32*K;
    auto right = left + 16*K;
    """ + _project + """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 4; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = tile*64 + m*16 + r + h*8;
                if (row >= residual_shape[1]) continue;
                uint off = row*4096 + col*32 + n*16 + c;
                bfloat4 v = *(const device bfloat4*)(residual + off);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) v[i] += bfloat(total[m][n][h*4+i]);
                *(device bfloat4*)(y + off) = v;
            }
        }
    }
    """,
)


def dense_mlp(mlp, x, lut, residual):
    """Return None for unsupported layouts. Caller selects the M5 prefill path."""
    if (not _prefill(x) or x.shape[2] != 4096 or residual is None
            or residual.shape != x.shape or residual.dtype != mx.bfloat16
            or lut is None or lut.dtype != mx.bfloat16 or lut.shape != (65536,)
            or not _dense(mlp.gate_proj, 4096, 12288)
            or not _dense(mlp.up_proj, 4096, 12288)
            or not _dense(mlp.down_proj, 12288, 4096)):
        return None
    tiles = (x.shape[1] + 63) // 64
    packed = _pack(
        inputs=[x], grid=(tiles * 256 * 128, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(tiles, 256, 4, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]
    act = _gate(
        inputs=[packed, mlp.gate_proj.weight, mlp.up_proj.weight, lut],
        grid=(tiles * 768 * 32, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(tiles, 768, 4, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]
    return _down(
        inputs=[act, mlp.down_proj.weight, residual],
        grid=(tiles * 128 * 32, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
    )[0]
