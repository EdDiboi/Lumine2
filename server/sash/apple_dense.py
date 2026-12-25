"""Exact batch-one BF16 projections for the M5 prefill path."""

import mlx.core as mx

from sash.apple_affine import _dense, _header, _prefill


# Pack the activations only. Each SIMD group owns three or four 16-row
# fragments with 16 gate/up pairs or 32 linear outputs.
_layout = """
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
"""

_pack = mx.fast.metal_kernel(
    name="prefill_panel_dense_pack",
    input_names=["x"], output_names=["y"], header=_header,
    source=_layout + """
    uint idx = thread_position_in_grid.x;
    uint slot = idx / 32;
    uint row = (slot / (256 * TM)) * (16 * TM) + (slot % TM) * 16 + r;
    uint col = (slot / TM % 256) * 16 + c;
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
    // Limit reuse to at most 1024 rows at a time. Keep a partial panel compact.
    constexpr uint panel = 64 / TM;
    uint first = idx >= panel*ncol ? panel : 0;
    uint span = min(uint(x_shape[0])-first, panel);
    uint tile = first + (idx-first*ncol) % span;
    uint col = (idx-first*ncol) / span;
    auto left = left_base + col * channels * K;
    auto right = right_base + col * channels * K;
    auto a = (const device BF*)x + tile*(K/16)*TM*32 + lane;
    Acc total[TM][2] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += 4096) {
        Acc partial[TM][2] = {};
        #pragma clang loop unroll(disable)
        for (uint k = base; k < base+4096; k += 32) {
            BF act[2][TM], weights[2][2];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < TM; ++m)
                    act[j][m] = a[((k/16+j)*TM+m)*32];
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
            for (uint m = 0; m < TM; ++m) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j)
                    accumulate(partial[m][0], partial[m][1], act[j][m], weights[j][0], weights[j][1]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                if constexpr (K == 4096) total[m][n] = partial[m][n];
                else total[m][n] += partial[m][n];
            }
        }
    }
"""

_gate = mx.fast.metal_kernel(
    name="prefill_panel_dense_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source="""
    constexpr uint K = 4096, ncol = 768, channels = 16;
    auto left_base = gate;
    auto right_base = up;
    """ + _project + """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < TM; ++m) {
        BF v;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            bfloat g = bfloat(total[m][0][i]);
            bfloat u = bfloat(total[m][1][i]);
            v[i] = lut[as_type<ushort>(g)] * u;
        }
        ((device BF*)y)[((tile*768+col)*TM+m)*32+lane] = v;
    }
    """,
)

# Only the MLP down projection adds a residual here. Attention already
# combines its residual with the next RMSNorm, so it just writes BF16.
_linear = mx.fast.metal_kernel(
    name="prefill_panel_dense_linear",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source="""
    constexpr uint ncol = N / 32, channels = 32;
    auto left_base = w;
    auto right_base = w + 16*K;
    """ + _project + """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < TM; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = tile*16*TM + m*16 + r + h*8;
                if (row >= src_shape[1]) continue;
                uint off = row*N + col*32 + n*16 + c;
                bfloat4 v;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) v[i] = bfloat(total[m][n][h*4+i]);
                if constexpr (K == 12288) v = *(const device bfloat4*)(src + off) + v;
                *(device bfloat4*)(y + off) = v;
            }
        }
    }
    """,
)


def _pack_input(x, tiles, tm=4):
    return _pack(
        inputs=[x], template=[("TM", tm)], grid=(tiles * 256 * tm * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]


def _linear_output(packed, weight, src, threads):
    width, k = weight.shape
    tiles, _, tm, _, _ = packed.shape
    return _linear(
        inputs=[packed, weight, src], template=[("K", k), ("N", width), ("TM", tm)],
        grid=(tiles * width, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(1, src.shape[1], width)], output_dtypes=[mx.bfloat16],
    )[0]


# One group reads two rows eight apart. They share an eight-value output
# fragment in _pack's layout. Keep the same two SIMD sums as residual_norm.
_residual_pack = mx.fast.metal_kernel(
    name="prefill_dense_residual_pack",
    input_names=["x", "dx", "weight"], output_names=["hidden", "packed"], header=_header,
    source="""
    uint lane = thread_index_in_simdgroup;
    uint col = thread_position_in_threadgroup.x;
    uint gid = threadgroup_position_in_grid.x;
    uint row = (gid / 8) * 16 + gid % 8;
    uint rows = uint(x_shape[1]);
    threadgroup float sums[2][32];
    bfloat4 v[2];
    for (uint h = 0; h < 2; ++h) {
        uint rr = row + 8*h;
        uint idx = min(rr, rows - 1) * 1024 + col;
        v[h] = ((const device bfloat4*)x)[idx] + ((const device bfloat4*)dx)[idx];
        if (rr < rows) ((device bfloat4*)hidden)[idx] = v[h];
        float acc = 0.0f;
        for (uint i = 0; i < 4; ++i) acc += float(v[h][i]) * float(v[h][i]);
        float part = simd_sum(acc);
        if (lane == 0) sums[h][col / 32] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat4 w = ((const device bfloat4*)weight)[col];
    BF result;
    for (uint h = 0; h < 2; ++h) {
        float inv = metal::precise::rsqrt(simd_sum(sums[h][lane]) / 4096.0f + 1.e-6f);
        bfloat4 y = w * bfloat4(float4(v[h]) * inv);
        for (uint i = 0; i < 4; ++i) result[4*h+i] = y[i];
    }
    uint slot = ((row / (16*TM)) * 256 + col / 4) * TM + row / 16 % TM;
    uint dest = ((row & 4) << 2) | ((row & 3) << 1) | ((col & 2) << 2) | (col & 1);
    ((device BF*)packed)[slot * 32 + dest] = result;
    """,
)


def _row_blocks(rows):
    # Three 16-row blocks leave less padding for narrow partial tiles.
    # The 64-row schedule is faster on the adjacent full tiles.
    return 3 if 769 <= rows <= 784 or 897 <= rows <= 912 or 1793 <= rows <= 1808 else 4


def dense_mlp(mlp, x, lut, residual, *, norm=None):
    """Return None for unsupported layouts. Caller selects the M5 prefill path."""
    if (not _prefill(x) or x.shape[2] != 4096 or residual is None
            or residual.shape != x.shape or residual.dtype != mx.bfloat16
            or lut is None or lut.dtype != mx.bfloat16 or lut.shape != (65536,)
            or not _dense(mlp.gate_proj, 4096, 12288)
            or not _dense(mlp.up_proj, 4096, 12288)
            or not _dense(mlp.down_proj, 12288, 4096)):
        return None
    rows = x.shape[1]
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    gate_threads = 128 if tm == 3 or rows > 1024 else 64
    down_threads = 128 if tm == 4 and rows > 1024 else 64
    if norm is None:
        packed = _pack_input(x, tiles, tm)
    else:
        if norm.weight.shape != (4096,) or norm.weight.dtype != mx.bfloat16 or norm.eps != 1.e-6:
            return None
        residual, packed = _residual_pack(
            inputs=[residual, x, norm.weight], template=[("TM", tm)],
            grid=(tiles * tm * 8 * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[x.shape, (tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
    act = _gate(
        inputs=[packed, mlp.gate_proj.weight, mlp.up_proj.weight, lut], template=[("TM", tm)],
        grid=(tiles * 768 * 32, 1, 1), threadgroup=(gate_threads, 1, 1),
        output_shapes=[(tiles, 768, tm, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]
    return _linear_output(act, mlp.down_proj.weight, residual, down_threads)


def dense_project(proj, x, width):
    """Apply a bias-free Q, QKV or output projection on the M5 prefill path."""
    if (not _prefill(x) or x.shape[2] != 4096 or width not in (4096, 8192)
            or not (769 <= x.shape[1] <= 784 or 880 <= x.shape[1] <= 912 or 1793 <= x.shape[1] <= 1808)
            or not _dense(proj, 4096, width)):
        return proj(x)
    rows = x.shape[1]
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    threads = 128 if rows > 1024 else 64
    packed = _pack_input(x, tiles, tm)
    return _linear_output(packed, proj.weight, x, threads)
