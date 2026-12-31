"""Exact batch-one BF16 projections for the M5 prefill path."""

from contextlib import contextmanager
from contextvars import ContextVar
from os import getenv
from string import Template
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn

from sash.apple_affine import _dense, _header, _prefill


# Pack the activations only. The 32-row gate schedule splits each packed 64-row
# tile in half and doubles the number of gate/up channel pairs per SIMD group.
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

_panel = """
    // Limit reuse to at most 1024 rows at a time. Keep a partial panel compact.
    // K/V and gate/up can split a packed 64-row tile into two 32-row multiplies.
    constexpr uint packed_tm = TM == 2 ? 4 : TM;
    constexpr uint subtiles = packed_tm / TM;
    constexpr uint panel = 64 / TM;
    uint first = idx >= panel*ncol ? panel : 0;
    uint span = min(uint(x_shape[0])*subtiles-first, panel);
    uint tile = first + (idx-first*ncol) % span;
    uint col = (idx-first*ncol) / span;
    uint wc = col;
#ifdef GDN_QKV
    // For a half projection read Q0, K0 and V0 directly from the unmodified matrix.
    if constexpr (N == 4096) wc += min(col / (1024 / channels), 2u) * (1024 / channels);
#endif
    auto left = left_base + wc * channels * K;
    auto right = right_base + wc * channels * K;
    uint offset = (tile/subtiles)*(K/16)*packed_tm + (tile%subtiles)*TM;
    auto a = (const device BF*)x + offset*32 + lane;
"""

_weight_steps = """                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2*pairs; ++n) {
#ifdef GDN_QKV
                    auto p = left + n*16*K + r*K + k + j*16 + c;
#else
                    auto p = (n & 1 ? right : left) + (n/2)*16*K + r*K + k + j*16 + c;
#endif
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        auto v = *(const device bfloat4*)(p + h*8*K);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) weights[j][n][4*h+i] = v[i];
                    }
                }
            }
#ifdef GDN_QKV
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2*pairs; n += 2) {
                    #pragma clang loop unroll(full)
                    for (uint m = 0; m < TM; ++m)
                        accumulate(partial[m][n], partial[m][n+1], act[j][m], weights[j][n], weights[j][n+1]);
                }
            }
#else
            #pragma clang loop unroll(full)
            for (uint m = 0; m < TM; ++m) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2*pairs; n += 2) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 2; ++j)
                        accumulate(partial[m][n], partial[m][n+1], act[j][m], weights[j][n], weights[j][n+1]);
                }
            }
#endif
"""
_multiply_step = Template("""            BF act[2][TM], weights[2][2*pairs];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < TM; ++m)
                    act[j][m] = $operand;
""" + _weight_steps)
_partial_init = """
        Acc partial[TM][2*pairs] = {};
"""
_multiply = _partial_init + """        #pragma clang loop unroll(disable)
        for (uint k = base; k < base+part; k += 32) {
""" + _multiply_step.substitute(operand="a[((k/16+j)*packed_tm+m)*32]") + """        }
"""

# The native dense down projection uses three separate FP32 sums of 4096
# products, even when all rows fit in one prefill chunk. Preserve that order.
_project_panel = _layout + """
#ifdef JOINT_QUERY
    uint idx = query_index * groups + simdgroup_index_in_threadgroup;
#else
    uint idx = thread_position_in_grid.x / 32;
#endif
""" + _panel

_project_product = """
    constexpr uint part = 4096;
    Acc total[TM][2*pairs] = {};
    #pragma clang loop unroll(full)
    for (uint base = 0; base < K; base += 4096) {
""" + _multiply + """
        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2*pairs; ++n) {
                if constexpr (K == 4096) total[m][n] = partial[m][n];
                else total[m][n] += partial[m][n];
            }
        }
    }
"""

_project = _project_panel + _project_product

# Preserve both 2048-product FP32 sums used by native 4096 x 1024 projections.
# Each SIMD group produces matched key and value channels for a row tile.
_kv_source = """
    constexpr uint K = 4096, ncol = 64, channels = 16, pairs = 1;
    auto left_base = kw;
    auto right_base = vw;
""" + _layout + """

    uint idx = thread_position_in_grid.x / 32;
""" + _panel + """
    constexpr uint part = 2048;

    Acc total[TM][2] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += 2048) {
""" + _multiply + """

        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m) {
            total[m][0] += partial[m][0];
            total[m][1] += partial[m][1];
        }
    }

    #pragma clang loop unroll(full)
    for (uint n = 0; n < 2; ++n) {

        uint width = uint(src_shape[1]);
        uint ch = col * 16 + c;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m) {
            Acc combined = total[m][n];
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = tile * 16 * TM + m * 16 + r + h * 8;
                if (row >= width) continue;
                bfloat4 v;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    v[i] = bfloat(combined[4*h+i]);
                if (n == 0)
                    *(device bfloat4*)(key + row*1024 + ch) = v;
                else
                    *(device bfloat4*)(value + ((ch / 256)*width + row)*256 + ch%256) = v;
            }
        }
    }
"""

_kv = mx.fast.metal_kernel(
    name="prefill_panel_bfkv_serial", input_names=["x", "kw", "vw", "src"],
    output_names=["key", "value"], header=_header, source=_kv_source,
)


_gate_slot = "            uint slot = (tile/subtiles * 768 + col*pairs + p)*packed_tm + (tile%subtiles)*TM + m;"
_gate_store = """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < TM; ++m) {
        #pragma clang loop unroll(full)
        for (uint p = 0; p < pairs; ++p) {
            BF v;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 8; ++i) {
                bfloat g = bfloat(total[m][2*p][i]);
                bfloat u = bfloat(total[m][2*p+1][i]);
                v[i] = lut[as_type<ushort>(g)] * u;
            }
""" + _gate_slot + """
            ((device BF*)y)[slot*32+lane] = v;
        }
    }
    """

_gate = mx.fast.metal_kernel(
    name="prefill_panel_dense_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source="""
    constexpr uint pairs = TM == 2 ? 2 : 1;
    constexpr uint K = 4096, ncol = 768 / pairs, channels = 16 * pairs;
    auto left_base = gate;
    auto right_base = up;
    """ + _project + _gate_store,
)

# Split a 64-row panel into two 32-row multiplies. Partial windows use
# 19 or 38 tiles of 48 rows, keeping the same order along K.
_pipeline_header = _header + """
// Keep the next K slice ready while multiplying the current slice.
// Each fragment covers 16 rows of inputs or 16 projection channels.
template <uint M, uint N, uint Stride>
struct GateSlice {
    BF act[M], weights[N];

    void read(const device BF* a, const device bfloat* gate, const device bfloat* up,
              uint k) thread {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m)
            act[m] = a[(k/16*Stride + m)*32];
        #pragma clang loop unroll(full)
        for (uint n = 0; n < N; ++n) {
            auto p = (n & 1 ? up : gate) + (n/2)*16*4096 + k;
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                auto v = *(const device bfloat4*)(p + h*8*4096);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) weights[n][4*h+i] = v[i];
            }
        }
    }

    void multiply(thread Acc (&out)[M][N]) const thread {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < M; ++m) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < N; n += 2)
                accumulate(out[m][n], out[m][n+1], act[m], weights[n], weights[n+1]);
        }
    }
};
"""
_pipeline_product = _layout + """
    constexpr uint pairs = TM == 2 ? 2 : 1;
    constexpr uint packed_tm = TM == 2 ? 4 : 3, subtiles = packed_tm / TM;
    using Slice = GateSlice<TM, 2*pairs, packed_tm>;
    uint idx = thread_position_in_grid.x / 32;
    uint tile, col;
    if constexpr (TM == 2) {
        tile = idx % (2*TILES);
        col = idx / (2*TILES);
    } else if constexpr (TILES == 19) {
        tile = idx % 19;
        col = idx / 19;
    } else {
        constexpr uint first = 21 * 768;
        tile = idx < first ? idx % 21 : 21 + (idx - first) % 17;
        col = idx < first ? idx / 21 : (idx - first) / 17;
    }
    auto a = (const device BF*)x + (tile/subtiles*256*packed_tm + tile%subtiles*TM)*32 + lane;
    uint offset = (col*16*pairs + r)*4096 + c;
    auto left = gate + offset;
    auto right = up + offset;
    Acc total[TM][2*pairs] = {};
    Slice current;
    current.read(a, left, right, 0);
    #pragma clang loop unroll(disable)
    for (uint k = 16; k < 4096; k += 16) {
        Slice next;
        next.read(a, left, right, k);
        current.multiply(total);
        current = next;
    }
    current.multiply(total);
    """
_gate_pipeline = mx.fast.metal_kernel(
    name="prefill_panel_dense_gate_pipeline",
    input_names=["x", "gate", "up", "lut"], output_names=["y"],
    header=_pipeline_header, source=_pipeline_product + _gate_store,
)


# These optional M5 layouts keep the packed output consumed by the down projection.
# Read the setting once, before compiling any prefill graphs.
_prefill_gate = getenv("LUMINE_PREFILL_GATE")
_depth_layouts = {
    "depth32": (1, 1), "paired": (1, 2), "square": (2, 2),
    "depth32_rolling": (1, 1), "rolling_square": (2, 2),
}
_depth_start = _layout + """
    constexpr uint TM = 4, packed_tm = 4, subtiles = 1, pairs = 1;
    uint idx = thread_position_in_grid.x / 32;
    // Group adjacent 64-row panels and 16-channel blocks without changing
    // the packed output addresses or the order of its 4096 terms.
    constexpr uint row_blocks = 14 / BLOCK_ROWS;
"""
_depth_block = """    uint block = idx / (BLOCK_ROWS * BLOCK_COLS);
"""
_reverse_block = """    uint block = 2687u - idx / (BLOCK_ROWS * BLOCK_COLS);
"""
_depth_finish = """    uint tile = block % row_blocks * BLOCK_ROWS + idx % BLOCK_ROWS;
    uint col = block / row_blocks * BLOCK_COLS + idx / BLOCK_ROWS % BLOCK_COLS;
    auto a = (const device BF*)x + tile*1024*32 + lane;"""

_depth_tiles = _depth_start + _depth_block + _depth_finish
_reverse_tiles = _depth_start + _reverse_block + _depth_finish
_gate_offset = """
    uint offset = (col*16 + r)*4096 + c;
    auto left = gate + offset;
    auto right = up + offset;
"""

_packed_offset = """
    uint offset = col*16*4096;
    auto left = gate + offset;
    auto right = up + offset;
"""
_depth_panel = _depth_tiles + _gate_offset

# Reuse each K32 weight tile across two 32-row products. Start reading
# the next activation tile between the two products.
_product_start = """
    Acc $dst[TM][2] = {};
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 32, $transpose_left, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto acts0 = op.get_${activation}_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acts1 = op.get_${activation}_input_cooperative_tensor<bfloat, bfloat, float>();
    auto coeff = op.get_${coefficient}_input_cooperative_tensor<bfloat, bfloat, float>();
    using L = metal::remove_addrspace_t<decltype($lhs)>;
    using R = metal::remove_addrspace_t<decltype($rhs)>;
    auto out0 = op.get_destination_cooperative_tensor<L, R, float>();
    auto out1 = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        out0[i] = 0.0f;
        out1[i] = 0.0f;
    }

"""
_rolling_start = """    // Load the first 32 rows before entering the K loop.
    BF head[4], tail[4];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 2; ++d)
            head[2*m+d] = a[(d*4+m)*32];
    }
    #pragma clang loop unroll(disable)
    for (uint step = 0; ; ++step) {"""
_dense_coefficients = """
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                auto w = (n ? right : left) + step*32+d*16;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; ++h) {
                    bfloat4 word = *(const device bfloat4*)(w + h*8*$stride);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        coeff[$coeff_index+h*4+j] = word[j];
                }
            }
        }"""
_packed_coefficients = """
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                BF word = ((const device BF*)(n ? right : left))[(step*2+d)*32+lane];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    coeff[d*16+n*8+j] = word[j];
            }
        }
"""
_rolling_finish = """
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d)
                tail[2*m+d] = a[(step*8+d*4+2+m)*32];
        }
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j)
                acts0[$act_index+j] = head[q][j];
        }
        op.run($top, out0);

        // Refill the top half while the bottom half still uses these weights.
        // Stop before fetching beyond the last 32 columns.
        if (step == 127) break;
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d)
                head[2*m+d] = a[((step+1)*8+d*4+m)*32];
        }
        #pragma clang loop unroll(full)
        for (uint q = 0; q < 4; ++q) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j)
                acts1[$act_index+j] = tail[q][j];
        }
        op.run($bottom, out1);
    }
    // Finish the bottom half with the final weights.
    #pragma clang loop unroll(full)
    for (uint q = 0; q < 4; ++q) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j)
            acts1[$act_index+j] = tail[q][j];
    }
    op.run($bottom, out1);"""
_product_finish = """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                $dst[m][n][j] = out0[$out_index+j];
                $dst[m+2][n][j] = out1[$out_index+j];
            }
        }
    }
    """

_transpose_start = """    #pragma clang loop unroll(disable)
    for (uint step=0; step<128; ++step) {"""
_transpose_finish = """

        #pragma clang loop unroll(full)
        for (uint m=0;m<2;++m) {
            #pragma clang loop unroll(full)
            for (uint d=0;d<2;++d) {
                BF a0=a[(step*8+d*4+m)*32];
                BF a1=a[(step*8+d*4+2+m)*32];
                #pragma clang loop unroll(full)
                for (uint j=0;j<8;++j) {
                    acts0[d*16+m*8+j]=a0[j];
                    acts1[d*16+m*8+j]=a1[j];
                }
            }
        }
        op.run(coeff, acts0, out0);
        op.run(coeff, acts1, out1);
    }"""


def _product(mode):
    """Keep the K32 products in order and select the orientation of each 16x16 fragment."""
    if mode not in ("rolling", "packed", "transpose", "transpose_rolling", "down", "transpose_down"):
        raise ValueError(f"Unknown K32 layout {mode}")
    down = mode in ("down", "transpose_down")
    weights = _packed_coefficients if mode == "packed" else _dense_coefficients
    first, last = _rolling_start, _rolling_finish
    if mode == "transpose":
        first, last = _transpose_start, _transpose_finish
    source = Template(_product_start + first + weights + last + _product_finish)
    # W @ X.T exchanges the operand roles and the two fragment axes.
    # Gate and up still occupy separate accumulators and use the same SiLU table.
    if mode in ("transpose", "transpose_rolling"):
        axes = dict(activation="right", coefficient="left", lhs="coeff", rhs="acts0",
                    coeff_index="n*16+d*8", act_index="16*(q&1)+8*(q>>1)", out_index="n*16+m*8",
                    top="coeff, acts0", bottom="coeff, acts1")
    else:
        axes = dict(activation="left", coefficient="right", lhs="acts0", rhs="coeff",
                    coeff_index="d*16+n*8", act_index="8*q", out_index="m*16+n*8",
                    top="acts0, coeff", bottom="acts1, coeff")
    return source.substitute(dst="partial" if down else "total", stride="K" if down else 4096,
                             transpose_left="true" if mode == "transpose_down" else "false", **axes)


_rolling_product = _product("rolling")
_packed_product = _product("packed")

_rolling_depth32 = mx.fast.metal_kernel(
    name="prefill_refill_depth32",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_depth_panel + _rolling_product + _gate_store,
)

# The 14 by 768 panel grid has 2,688 two-by-two groups. Reverse the
# assignment of whole groups while keeping the four SIMD groups in order.
_reverse_gate = mx.fast.metal_kernel(
    name="prefill_square_reverse",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_reverse_tiles + _gate_offset + _rolling_product + _gate_store,
)
_packed_gate = mx.fast.metal_kernel(
    name="prefill_square_pack",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_depth_tiles + _packed_offset + _packed_product + _gate_store,
)
_packed_reverse_gate = mx.fast.metal_kernel(
    name="prefill_square_pack_reverse",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_reverse_tiles + _packed_offset + _packed_product + _gate_store,
)



# Pair adjacent 64-row panels so they can reuse gate and up weights.
# This kernel needs a 64-thread group and an even number of panels.
_shared_depth64 = mx.fast.metal_kernel(
    name="prefill_shared_depth64",
    input_names=["x", "gate", "up", "lut"], output_names=["y"],
    header=_header,
    source=_layout + """
    static_assert(TM == 4 && TILES == 14, "64-row panels");
    constexpr uint pairs = 1, packed_tm = 4, subtiles = 1;
    uint idx = thread_position_in_grid.x / 32;
    uint tile = idx % TILES, col = idx / TILES;
    uint side = idx & 1u;
    auto input = (const device BF*)x + tile*1024*32 + lane;
    auto weight = (side ? up : gate) + col*16*4096;

    // Neighboring SIMD groups own adjacent panels and the same channel.
    // One loads gate rows, the other loads up rows. Each 4 KiB bank
    // contains a complete 32 by 64 right operand in row-major order.
    threadgroup BF banks[2][256];
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto acts = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto dims = tensor((threadgroup bfloat*)banks[0], extents<int,64,32>(), array<int,2>{1,64});
    using A = metal::remove_addrspace_t<decltype(acts)>;
    using W = metal::remove_addrspace_t<decltype(dims)>;
    auto top = op.get_destination_cooperative_tensor<A,W,float>();
    auto bottom = op.get_destination_cooperative_tensor<A,W,float>();
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 32; ++j) {
        top[j] = 0.0f;
        bottom[j] = 0.0f;
    }

    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 64; ++step) {
        uint bank = step & 1u;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint word = i*32+lane;
            auto src = weight + (word/8)*4096 + step*64 + (word%8)*8;
            banks[bank][side*128+word] = *(const device BF*)src;
        }
        // Fill the first activation while the paired weight loads retire.
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                BF v = input[(step*16+d*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    acts[m*32+d*8+j] = v[j];
            }
        }
        // Alternating banks retire the previous read before reuse two steps later.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto coeff = tensor((threadgroup bfloat*)banks[bank], extents<int,64,32>(), array<int,2>{1,64});
        op.run(acts, coeff, top);
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                BF v = input[(step*16+d*4+2+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    acts[m*32+d*8+j] = v[j];
            }
        }
        op.run(acts, coeff, bottom);
    }
    Acc total[TM][2];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                total[m][n][j] = top[m*16+n*8+j];
                total[m+2][n][j] = bottom[m*16+n*8+j];
            }
        }
    }
    """ + _gate_store,
)


# One SIMD group computes 32 tokens by 32 channels. Read the original
# gate and up matrices in place and share the packed activation between them.
_strided_gate = mx.fast.metal_kernel(
    name="prefill_strided_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source="""
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto act = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto layout = tensor((device bfloat*)gate, extents<int, 16, 32>(), array<int, 2>{1, 4096});
    using A = metal::remove_addrspace_t<decltype(act)>;
    using W = metal::remove_addrspace_t<decltype(layout)>;
    auto g = op.get_destination_cooperative_tensor<A, W, float>();
    auto u = op.get_destination_cooperative_tensor<A, W, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); ++i) {
        g[i] = 0.f;
        u[i] = 0.f;
    }

    uint lane = thread_index_in_simdgroup;
    uint index = thread_position_in_grid.x / 32;
    uint tile = index % 28, col = index / 28;
    // Two adjacent 16-row fragments stay inside a single 64-row panel.
    auto input = (const device BF*)x + (tile/2*1024 + tile%2*2)*32 + lane;
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < 4096; k += 16) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < act.get_capacity(); i += 8) {
            auto pos = act.get_multidimensional_index(i);
            BF block = input[(k/16*4 + pos[1]/16)*32];
            #pragma clang loop unroll(full)
            for (ushort j = 0; j < 8; ++j) act[i+j] = block[j];
        }
        uint start = col*32*4096 + k;
        auto w = tensor((device bfloat*)gate + start, extents<int, 16, 32>(), array<int, 2>{1, 4096});
        auto z = tensor((device bfloat*)up + start, extents<int, 16, 32>(), array<int, 2>{1, 4096});
        op.run(act, w, g);
        op.run(act, z, u);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < g.get_capacity(); i += 8) {
        auto pos = g.get_multidimensional_index(i);
        BF result;
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 8; ++j) {
            bfloat gate_value = bfloat(g[i+j]);
            bfloat up_value = bfloat(u[i+j]);
            result[j] = lut[as_type<ushort>(gate_value)] * up_value;
        }
        uint slot = (tile/2*768 + col*2 + pos[0]/16)*4 + tile%2*2 + pos[1]/16;
        ((device BF*)y)[slot*32 + lane] = result;
    }
    """,
)

# Reuse each pair of weight fragments across two 32-row products.
_depth_product = """
    Acc total[TM][2];
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto acts0 = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acts1 = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto coeff = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using L = metal::remove_addrspace_t<decltype(acts0)>;
    using R = metal::remove_addrspace_t<decltype(coeff)>;
    auto out0 = op.get_destination_cooperative_tensor<L, R, float>();
    auto out1 = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        out0[i] = 0.0f;
        out1[i] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 128; ++step) {
        // Four consecutive 16-row fragments make one packed input panel.
        // Read its top and bottom halves with the same 32-channel weights.
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                BF word = a[(step*8+d*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    acts0[m*16+d*8+j] = word[j];
            }
        }
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                auto w = (n ? right : left) + step*32+d*16;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; ++h) {
                    bfloat4 word = *(const device bfloat4*)(w + h*8*4096);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        coeff[d*16+n*8+h*4+j] = word[j];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                BF word = a[(step*8+d*4+2+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    acts1[m*16+d*8+j] = word[j];
            }
        }
        // Gate and up each own 16 columns in both products.
        op.run(acts0, coeff, out0);
        op.run(acts1, coeff, out1);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                total[m][n][j] = out0[m*16+n*8+j];
                total[m+2][n][j] = out1[m*16+n*8+j];
            }
        }
    }
    """

_depth_gate = mx.fast.metal_kernel(
    name="prefill_gate_depth32",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_depth_panel + _depth_product + _gate_store,
)


# Reuse one 32-row activation tile across separate gate and up products.
# Four SIMD groups cover two row tiles and two pairs of 16-channel blocks.
_dual_gate = mx.fast.metal_kernel(
    name="prefill_dual32_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
    source=_layout + """
    static_assert(TM == 2 && TILES == 14, "32-row pairs only");
    constexpr uint pairs = 2, packed_tm = 4, subtiles = 2;
    uint group = thread_position_in_grid.x / 128;
    uint sid = (thread_position_in_grid.x / 32) & 3;
    uint tile = 2 * (group % TILES) + (sid & 1);
    uint col = 2 * (group / TILES) + (sid >> 1);
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto act = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto rhs = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    using L = metal::remove_addrspace_t<decltype(act)>;
    using R = metal::remove_addrspace_t<decltype(rhs)>;
    auto g = op.get_destination_cooperative_tensor<L, R, float>();
    auto u = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        g[i] = 0.0f;
        u[i] = 0.0f;
    }
    auto a = (const device BF*)x + ((tile/2)*1024 + (tile%2)*2)*32 + lane;
    uint offset = (col*32 + r)*4096 + c;
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 128; ++step) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                BF word = a[(step*8+d*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j)
                    act[m*16+d*8+j] = word[j];
            }
        }
        bfloat4 weights[2][8];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 2; ++k) {
            auto base = (k ? up : gate) + offset + step*32;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t)
                    weights[k][4*d+t] = *(const device bfloat4*)(base + t*8*4096 + d*16);
            }
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 2; ++k) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 32; ++i)
                rhs[i] = weights[k][i/4][i%4];
            if (k == 0) op.run(act, rhs, g);
            else op.run(act, rhs, u);
        }
    }
    Acc total[TM][2*pairs];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        total[i/16][2*(i/8%2)][i%8] = g[i];
        total[i/16][2*(i/8%2)+1][i%8] = u[i];
    }
    """ + _gate_store,
)


# Each group covers six 16-row or 16-column fragments in the same reduction order.
_rect_gate = mx.fast.metal_kernel(
    name="prefill_rectangular_gate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"],
    header=_header + """
struct GatePair {
    BF g, u;

    void load(const device bfloat* left, const device bfloat* right, uint k) thread {
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 2; ++h) {
            auto a = *(const device bfloat4*)(left + h*8*4096 + k);
            auto b = *(const device bfloat4*)(right + h*8*4096 + k);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                g[4*h + i] = a[i];
                u[4*h + i] = b[i];
            }
        }
    }
};

template <uint R, uint C>
struct GateInput {
    BF a[R];
    GatePair w[C];

    void load(const device BF* x, thread const uint (&start)[R], const device bfloat* g,
              const device bfloat* u, uint s) thread {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < R; ++i)
            a[i] = x[start[i] + s*128];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < C; ++j)
            w[j].load(g + j*16*4096, u + j*16*4096, s*16);
    }

    void step(thread Acc (&sum)[6][2]) const thread {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < R; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < C; ++j) {
                uint k = i*C + j;
                accumulate(sum[k][0], sum[k][1], a[i], w[j].g, w[j].u);
            }
        }
    }
};

template <uint R, uint C>
inline void rect_gate(const device BF* x, const device bfloat* g, const device bfloat* u,
                      uint row, uint col, uint lane, uint r, uint c,
                      thread Acc (&sum)[6][2], thread uint (&slot)[6]) {
    static_assert(R*C == 6, "six output fragments");
    // Inputs and outputs both keep the original four-fragment row tiles.
    // A 48-row group can cross a tile boundary.
    uint start[R];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < R; ++i) {
        uint m = row + i;
        start[i] = (m/4*1024 + m%4)*32 + lane;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < C; ++j)
            slot[i*C + j] = (m/4*768 + col + j)*4 + m%4;
    }
    uint offset = (col*16 + r)*4096 + c;
    auto left = g + offset;
    auto right = u + offset;
    #pragma clang loop unroll(disable)
    for (uint s = 0; s < 256; ++s) {
        GateInput<R, C> current;
        current.load(x, start, left, right, s);
        current.step(sum);
    }
}
""",
    source=_layout + """
    // Each stripe spans 56 row fragments and six output fragments.
    // Split rows 0..53 into 18 groups of three. The final two rows use
    // three columns per group to do the same amount of work.
    uint index = thread_position_in_grid.x / 32;
    uint part = index % 56;
    uint col = index / 56 * 6;
    auto inp = (const device BF*)x;
    Acc total[6][2] = {};
    uint slot[6];
    if (part < 54) {
        rect_gate<3, 2>(inp, gate, up, part % 18 * 3, col + part / 18 * 2, lane, r, c, total, slot);
    } else {
        rect_gate<2, 3>(inp, gate, up, 54, col + (part - 54) * 3, lane, r, c, total, slot);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 6; ++m) {
        BF out;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 8; ++i) {
            bfloat g = bfloat(total[m][0][i]);
            bfloat u = bfloat(total[m][1][i]);
            out[i] = lut[as_type<ushort>(g)] * u;
        }
        ((device BF*)y)[slot[m]*32 + lane] = out;
    }
""",
)


# Only the MLP down projection adds a residual here. Attention already
# combines its residual with the next RMSNorm, so it just writes BF16.
_linear_prefix = """
#ifdef GDN_QKV
    constexpr uint pairs = TM == 2 ? 2 : 1, channels = 32 * pairs, ncol = N / channels;
#else
    constexpr uint ncol = N / 32, channels = 32, pairs = 1;
#endif
    auto left_base = w;
    auto right_base = w + 16*K;
    """

_linear_store = """
    #pragma clang loop unroll(full)
    for (uint m = 0; m < TM; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2*pairs; ++n) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = tile*16*TM + m*16 + r + h*8;
                if (row >= src_shape[1]) continue;
                uint off = row*N + col*channels + n*16 + c;
                bfloat4 v;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) v[i] = bfloat(total[m][n][h*4+i]);
                if constexpr (K == 12288) v = *(const device bfloat4*)(src + off) + v;
                *(device bfloat4*)(y + off) = v;
            }
        }
    }
    """

_linear_source = _linear_prefix + _project + _linear_store

_linear = mx.fast.metal_kernel(
    name="prefill_panel_dense_linear",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_linear_source,
)


# Only the two image arrivals with fourteen 64-row tiles use this grid.
# The residual is read after the ordered FP32 sum has rounded to BF16.
_down_grid = _layout + """
    constexpr uint K = 12288, N = 4096, TM = 4, packed_tm = 4, channels = 32, pairs = 1;
    uint idx = thread_position_in_grid.x / 32;
"""
_down_panel = _down_grid + """    uint tile = idx % 14;
    uint col = idx / 14;
"""
_down_fixed = mx.fast.metal_kernel(
    name="prefill_down_sums_fixed",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_down_panel + """
    auto left = w + col*32*K;
    auto right = left + 16*K;
    auto a = (const device BF*)x + tile*3072*32 + lane;
""" + _project_product + _linear_store,
)

# In this layout a 64-channel slab holds four row fragments. Each of
# those contains four adjacent channel fragments for a 16-row group.
_slab_slot = """            const uint f = col*pairs + p;
            const uint row_fragment = (tile%subtiles)*TM + m;
            const uint slot = ((tile/subtiles*192u + f/4u)*4u + row_fragment)*4u + f%4u;"""
_slab_gate = mx.fast.metal_kernel(
    name="prefill_k64_pairgate",
    input_names=["x", "gate", "up", "lut"], output_names=["y"],
    header=_pipeline_header, source=_pipeline_product + _gate_store.replace(_gate_slot, _slab_slot),
)


_slab_panel = _layout + """
    constexpr uint K = 12288, N = 4096, TM = 4, packed_tm = 4, channels = 32, pairs = 1;

    const uint group_id = threadgroup_position_in_grid.x;
    const uint sid = simdgroup_index_in_threadgroup;
    const uint tile = group_id % 14u;
    const uint col = 2u*(group_id/14u) + sid;
    auto left = w + col*32*K;
    auto right = left + 16*K;
    const device BF* bridge = (const device BF*)x;"""


def _indent_slab(source):
    return "".join(line if line.startswith("#") else "    " + line for line in source.splitlines(True))


def _slab_kernel(staged):
    # Two SIMD groups work on adjacent output blocks. Alternate buffers
    # so a group cannot overwrite the other group's current slab.
    panel = _slab_panel
    loop = """        #pragma clang loop unroll(disable)
        for (uint slab = 0; slab < part/64u; ++slab) {
            const uint slab_id = base/64u + slab;
            const uint first_bf = (tile*192u + slab_id)*512u;"""
    if staged:
        panel += """
    threadgroup BF slab_data[1024];
    const uint tid = sid*32u + lane;"""
        loop += """
            const uint bank = (slab_id & 1u)*512u;
            #pragma clang loop unroll(full)
            for (uint z = 0; z < 8u; ++z) {
                const uint local_bf = tid + 64u*z;
                slab_data[bank + local_bf] = bridge[first_bf + local_bf];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);"""
    loop += """
            #pragma clang loop unroll(full)
            for (uint u = 0; u < 2u; ++u) {
                const uint k = base + 64u*slab + 32u*u;
"""
    buffer = "slab_data[bank" if staged else "bridge[first_bf"
    step = _multiply_step.substitute(operand=buffer + " + (4u*m + 2u*u + j)*32u + lane]")
    loop += _indent_slab(step)
    loop += """            }
        }
"""
    product = _project_product.replace(_multiply, _partial_init + loop)
    return mx.fast.metal_kernel(
        name="prefill_k64_pairstaged" if staged else "prefill_k64_pairdirect",
        input_names=["x", "w", "src"], output_names=["y"], header=_header,
        source=panel + "\n" + product + _linear_store,
    )


def _exchange_kernel(width):
    # Each lane keeps its own K16 vectors, then reads its peer's vectors.
    # The next write reuses the slots that same lane just read. One barrier
    # per exchange suffices, including when a 96-channel batch crosses 4096.
    step = """            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
""" + _weight_steps
    body = Template("""
    constexpr uint part = 4096;
    constexpr uint Q = ${width}u;
    constexpr uint BANK = Q*TM*32u;
    threadgroup BF mailbox[2u*BANK];
    Acc total[TM][2*pairs] = {};
    Acc partial[TM][2*pairs] = {};
    #pragma clang loop unroll(disable)
    for (uint epoch = 0; epoch < K/(32u*Q); ++epoch) {
        const uint send = sid ^ (epoch & 1u);
        const uint recv = send ^ 1u;
        BF keep[Q][TM];
        #pragma clang loop unroll(full)
        for (uint q = 0; q < Q; ++q) {
            const uint step = epoch*Q + q;
            const uint first_bf = (tile*192u + step/2u)*512u;
            #pragma clang loop unroll(full)
            for (uint m = 0; m < TM; ++m) {
                const uint src_bf = first_bf + (4u*m + 2u*(step & 1u) + sid)*32u + lane;
                const uint put_bf = send*BANK + (q*TM + m)*32u + lane;
                BF own = bridge[src_bf];
                keep[q][m] = own;
                mailbox[put_bf] = own;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < Q; ++q) {
            const uint k = 32u*(epoch*Q + q);
            BF act[2][TM], weights[2][2*pairs];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < TM; ++m) {
                const uint get_bf = recv*BANK + (q*TM + m)*32u + lane;
                BF peer = mailbox[get_bf];
                BF own = keep[q][m];
                act[0][m] = sid == 0u ? own : peer;
                act[1][m] = sid == 0u ? peer : own;
            }
""").substitute(width=width)
    body += _indent_slab(step) + """            if ((k + 32u) % part == 0u) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < TM; ++m) {
                    #pragma clang loop unroll(full)
                    for (uint n = 0; n < 2*pairs; ++n) {
                        if constexpr (K == 4096) total[m][n] = partial[m][n];
                        else total[m][n] += partial[m][n];
                        partial[m][n] = Acc(0.0f);
                    }
                }
            }
        }
    }
"""
    return mx.fast.metal_kernel(
        name=f"prefill_k64_exchange{width}",
        input_names=["x", "w", "src"], output_names=["y"], header=_header,
        source=_slab_panel + body + _linear_store,
    )


_slab_down = {
    "slab64": _slab_kernel(False),
    "slab64_shared": _slab_kernel(True),
    "exchange64": _exchange_kernel(2),
    "exchange96": _exchange_kernel(3),
    "exchange128": _exchange_kernel(4),
}
_slab_gates = dict.fromkeys(_slab_down, _slab_gate)


_down_prefix = """
    Acc total[TM][2] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += 4096) {
        auto a = (const device BF*)x + (tile*3072+(base/16)*4)*32 + lane;
        auto left = w + (col*32 + r)*K + c + base;
        auto right = left + 16*K;
"""
_down_finish = """
        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m)
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n)
                total[m][n] += partial[m][n];
    }
""" + _linear_store

_down_sums = _down_prefix + _product("down") + _down_finish
_down_rolling = mx.fast.metal_kernel(
    name="prefill_down_sums_loop",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_down_panel + _down_sums,
)

# Each 64-thread group covers two adjacent 64-row tiles. Visit the seven
# pairs in opposite directions on successive strips of output channels.
_down_strips = {"strip1": 1, "strip4": 4, "strip8": 8}
_down_strip = mx.fast.metal_kernel(
    name="prefill_down_strip",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_down_grid + """
    constexpr uint width = STRIP;
    static_assert(width == 1 || width == 4 || width == 8, "unsupported strip width");
    uint group = idx / 2;
    uint line = group / width;
    uint band = line / 7;
    uint pair = line - band * 7;
    uint tile = 2 * ((band & 1) ? 6 - pair : pair) + (idx & 1);
    // Reverse the low bits on odd lines. Each strip has power-of-two width.
    uint flip = 0u - (line & 1u);
    uint col = band * width + ((group ^ flip) & (width - 1));
""" + _down_sums,
)

_prefill_down = getenv("LUMINE_PREFILL_DOWN")
_prefill_mlp = getenv("LUMINE_PREFILL_MLP")

# The gate keeps each 16x16 product transposed in its existing tile slot.
# Only this down projection can read it. Never expose the intermediate to
# the generic linear output path, even if another layout was requested.
_transpose_gates = {
    mode: mx.fast.metal_kernel(
        name=name, input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header,
        source=_depth_panel + _product(mode) + _gate_store,
    )
    for mode, name in (
        ("transpose", "prefill_ordered_swap32"),
        ("transpose_rolling", "prefill_ordered_swaphead"),
    )
}

# The cooperative gate takes contiguous RMS output. A threadgroup multiplies
# a 32- or 64-channel weight panel by all 4096 features of 64 tokens, twice.
# Store the result in the same fragment order as the transposed gate above.
_feed_source = Template("""
    using namespace mpp::tensor_ops;
    constexpr auto d = matmul2d_descriptor($width, 64, dynamic_length_v<int>, false, true, true,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, metal::execution_simdgroups<$groups>> op;
    const uint gid = threadgroup_position_in_grid.x;
    const uint tile = (gid / 4u) % 7u * 2u + gid % 2u;
    const uint chunk = (gid / 28u) * 2u + ((gid >> 1u) & 1u);
    const uint lane = thread_index_in_simdgroup;
    auto tokens = tensor((device bfloat*)x + tile*262144u, extents<int,4096,64>(), array<int,2>{1,4096});
    auto w0 = tensor((device bfloat*)gate + chunk*$width*4096u, extents<int,4096,$width>(), array<int,2>{1,4096});
    auto w1 = tensor((device bfloat*)up + chunk*$width*4096u, extents<int,4096,$width>(), array<int,2>{1,4096});
    using L = metal::remove_addrspace_t<decltype(w0)>;
    using R = metal::remove_addrspace_t<decltype(tokens)>;
    auto d0 = op.get_destination_cooperative_tensor<L, R, float>();
    auto d1 = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (ushort i=0; i<d0.get_capacity(); ++i) {
        d0[i] = 0.0f;
        d1[i] = 0.0f;
    }
    op.run(w0,tokens,d0);
    op.run(w1,tokens,d1);
    #pragma clang loop unroll(full)
    for (ushort j=0; j<d0.get_capacity(); j+=8) {
        auto xy = d0.get_multidimensional_index(j);
        const uint col = chunk*($width/16u)+xy[1]/16u;
        const uint m = xy[0]/16u;
        BF v;
        #pragma clang loop unroll(full)
        for (ushort i=0;i<8;++i) {
            bfloat g = bfloat(d0[j+i]);
            bfloat u = bfloat(d1[j+i]);
            v[i] = lut[as_type<ushort>(g)] * u;
        }
        const uint slot = (tile*768u+col)*4u+m;
        ((device BF*)y)[slot*32u+lane]=v;
    }
""")
_feed_groups = {"feed2": 2, "feed4": 4}
_transpose_gates.update({
    mode: mx.fast.metal_kernel(
        name="prefill_tensor_" + mode, input_names=["x", "gate", "up", "lut"], output_names=["y"],
        header=_header, source=_feed_source.substitute(width=16 * count, groups=count),
    )
    for mode, count in _feed_groups.items()
})

_transpose_down = mx.fast.metal_kernel(
    name="prefill_ordered_directdown",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_down_panel + _down_prefix + _product("transpose_down") + _down_finish,
)


# Keep the normalized input and gate result contiguous throughout the MLP.
# Each down group computes independent sums for three 4096-channel slices.
# Only the last token tile can contain padding.
_row_header = """
    using namespace mpp::tensor_ops;
    constexpr auto d = matmul2d_descriptor(64, $width, dynamic_length_v<int>, false, true, true,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, metal::execution_simdgroups<$groups>> op;
    const uint gid = threadgroup_position_in_grid.x;
    const uint tile = (gid / 4u) % 7u * 2u + gid % 2u;
    const uint chunk = (gid / 28u) * 2u + ((gid >> 1u) & 1u);
"""
_row_inputs = """    auto tokens = tensor((device bfloat*)x + tile*$token_stride, extents<int,4096,$height>(), array<int,2>{1,4096});
    auto w0 = tensor((device bfloat*)gate + chunk*$channel_stride, extents<int,4096,$width>(), array<int,2>{1,4096});
    auto w1 = tensor((device bfloat*)up + chunk*$channel_stride, extents<int,4096,$width>(), array<int,2>{1,4096});
    using L = metal::remove_addrspace_t<decltype(tokens)>;
    using R = metal::remove_addrspace_t<decltype(w0)>;
    auto d0 = op.get_destination_cooperative_tensor<L, R, float>();
"""
_row_dual = """    auto d1 = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (ushort i=0; i<d0.get_capacity(); ++i) {
        d0[i] = 0.0f;
        d1[i] = 0.0f;
    }
    op.run(tokens,w0,d0);
    op.run(tokens,w1,d1);
    #pragma clang loop unroll(full)
    for (ushort j=0; j<d0.get_capacity(); j+=4) {
        auto xy = d0.get_multidimensional_index(j);
        const uint row = tile*${height}u+xy[1];
        const uint col = chunk*$column_step+xy[0];
        const uint pos = row*12288u+col;
        bfloat4 v;
        #pragma clang loop unroll(full)
        for (ushort i=0;i<4;++i) {
            bfloat g = bfloat(d0[j+i]);
            bfloat u = bfloat(d1[j+i]);
            v[i] = lut[as_type<ushort>(g)] * u;
        }
        *(device bfloat4*)(y+pos) = v;
    }
"""
_row_product = Template(_row_header + _row_inputs + _row_dual)

# Each four-group tile has 8,192 results. Keep either both FP32 products
# or just the 16-bit lookup indices while computing the second product.
_large_header = """
    using namespace mpp::tensor_ops;
    constexpr auto d = matmul2d_descriptor($height, $width, dynamic_length_v<int>, false, true, true,
                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, metal::execution_simdgroups<4>> op;
    const uint gid = threadgroup_position_in_grid.x;
    const uint tile = gid % ${tiles}u;
    const uint chunk = gid / ${tiles}u;
"""
_row_indices = """
    #pragma clang loop unroll(full)
    for (ushort i=0; i<d0.get_capacity(); ++i) d0[i]=0.0f;
    op.run(tokens,w0,d0);
    ushort4 keys[16];

    #pragma clang loop unroll(full)
    for (ushort j=0; j<d0.get_capacity(); j+=4) {

        #pragma clang loop unroll(full)
        for (ushort i=0;i<4;++i) {
            keys[j/4][i]=as_type<ushort>(bfloat(d0[j+i]));

            d0[j+i]=0.0f;
        }
    }
    op.run(tokens,w1,d0);
    #pragma clang loop unroll(full)
    for (ushort j=0; j<d0.get_capacity(); j+=4) {
        auto xy = d0.get_multidimensional_index(j);
        const uint row = tile*${height}u+xy[1];
        const uint col = chunk*$column_step+xy[0];
        const uint pos = row*12288u+col;

        bfloat4 value;
        #pragma clang loop unroll(full)
        for (ushort i=0;i<4;++i) value[i]=lut[keys[j/4][i]] * bfloat(d0[j+i]);
        *(device bfloat4*)(y+pos)=value;
    }
"""
_row_reduce = Template(_row_header + """    auto panel = [&](device bfloat* data, uint offset) {
        return tensor(data+offset, extents<int,4096,64>(), array<int,2>{1,12288});
    };
    auto weight = [&](device bfloat* data, uint offset) {
        return tensor(data+offset, extents<int,4096,$width>(), array<int,2>{1,12288});
    };
    const uint x0 = tile*64u*12288u;
    const uint w0 = chunk*$width*12288u;
    using L = metal::remove_addrspace_t<decltype(panel((device bfloat*)x,x0))>;
    using R = metal::remove_addrspace_t<decltype(weight((device bfloat*)w,w0))>;
    auto total = op.get_destination_cooperative_tensor<L, R, float>();
    #pragma clang loop unroll(full)
    for (ushort i=0; i<total.get_capacity(); ++i) total[i] = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint base=0; base<12288; base+=4096) {
        auto a = panel((device bfloat*)x,x0+base);
        auto b = weight((device bfloat*)w,w0+base);
        auto part = op.get_destination_cooperative_tensor<L, R, float>();
        #pragma clang loop unroll(full)
        for (ushort i=0; i<part.get_capacity(); ++i) part[i] = 0.0f;
        op.run(a,b,part);
        #pragma clang loop unroll(full)
        for (ushort i=0; i<part.get_capacity(); ++i) {
            total[i] += part[i];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort j=0; j<total.get_capacity(); j+=4) {
        auto xy = total.get_multidimensional_index(j);
        const uint row = tile*64u+xy[1];
        if (row >= src_shape[1]) continue;
        const uint off = row*4096u+chunk*$width+xy[0];
        bfloat4 v;
        #pragma clang loop unroll(full)
        for (ushort i=0; i<4; ++i) v[i] = bfloat(total[j+i]);
        v = *(const device bfloat4*)(src + off) + v;
        *(device bfloat4*)(y + off) = v;
    }
""")
_row_groups = {"rows2": 2, "rows4": 4}
_row_gates = {
    mode: mx.fast.metal_kernel(
        name=f"prefill_rows_flat{count}", input_names=["x", "gate", "up", "lut"], output_names=["y"],
        header=_header,
        source=_row_product.substitute(width=count * 16, groups=count, height=64, token_stride="262144u",
                                       channel_stride=f"{count * 16}*4096u", column_step=count * 16),
    )
    for mode, count in _row_groups.items()
}
_row_down = {
    mode: mx.fast.metal_kernel(
        name=f"prefill_rows_read{count}", input_names=["x", "w", "src"], output_names=["y"],
        header=_header, source=_row_reduce.substitute(width=count * 16, groups=count),
    )
    for mode, count in _row_groups.items()
}


_large_rows = {"rows_wide": (64, 128), "rows_high": (128, 64),
               "rows_wide_keys": (64, 128), "rows_high_keys": (128, 64)}


def _large_row_gate(mode, height, width):
    finish = _row_indices if mode.endswith("_keys") else _row_dual
    source = Template(_large_header + _row_inputs + finish).substitute(
        height=height, width=width, tiles=896 // height, token_stride=f"{height * 4096}u",
        channel_stride=f"{width * 4096}u", column_step=f"{width}u",
    )
    return mx.fast.metal_kernel(
        name="prefill_two_axes_" + mode.removeprefix("rows_"),
        input_names=["x", "gate", "up", "lut"], output_names=["y"], header=_header, source=source,
    )


for _mode, _tile in _large_rows.items():
    _row_groups[_mode] = 4
    _row_gates[_mode] = _large_row_gate(_mode, *_tile)
    _row_down[_mode] = _row_down["rows4"]

# The 4096-channel output projection consumes the same packed input as
# gate and up. Its two 16-channel halves are adjacent in a single matrix.
# The original product adds the per-lane offsets inside its K loop. The
# two depth-32 products expect them at the base of both weight pointers.
_output_tile = _depth_tiles + """
    constexpr uint K = 4096, N = 4096, channels = 32;
"""
_output_fixed = mx.fast.metal_kernel(
    name="prefill_fixed_output",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_output_tile + """
    auto left = w + col*channels*K;
    auto right = left + 16*K;
    """ + _project_product + _linear_store,
)

_output_weights = _output_tile + """
    auto left = w + (col*channels + r)*K + c;
    auto right = left + 16*K;
"""
_output_depth32 = mx.fast.metal_kernel(
    name="prefill_depth32_output",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_output_weights + _depth_product + _linear_store,
)
_output_rolling = mx.fast.metal_kernel(
    name="prefill_rolling_output",
    input_names=["x", "w", "src"], output_names=["y"], header=_header,
    source=_output_weights + _rolling_product + _linear_store,
)

_prefill_output = getenv("LUMINE_PREFILL_OUTPUT")
_output_layouts = ("fixed", "depth32", "depth32_rolling", "rolling_square")


# Append one SIMD group per 16 rows and 32 gate channels to QKV.
# MLX thin NAX uses four interleaved streams of 64 products, reducing
# the four FP32 partials in order before the single BF16 rounding.
_qkv_source = """
    #define GDN_QKV
    uint tid = thread_position_in_grid.x;
    if (tid >= uint(x_shape[0]) * N) {
    """ + _layout + """
        uint id = (tid - uint(x_shape[0]) * N) / 32;
        uint slab = id / 2;
        auto gate = (id & 1) ? aw : bw;
#ifndef ACTIVATE_GATES
        auto dst = (id & 1) ? out_a : out_b;
#endif
        constexpr uint height = TM == 2 ? 4 : TM;
        auto src_tile = (const device BF*)x + ((slab / height * 256 * height + slab % height)*32 + lane);
        Acc total[2] = {};
        #pragma clang loop unroll(disable)
        for (uint stream = 0; stream < 4; ++stream) {
            Acc partial[2] = {};
            #pragma clang loop unroll(disable)
            for (uint p = stream*4; p < 256; p += 16) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    BF v = src_tile[(p+j)*height*32];
                    BF wt[2];
                    for (uint n = 0; n < 2; ++n) {
                        auto w0 = gate + (r+16*n)*4096 + (p+j)*16 + c;
                        for (uint h = 0; h < 2; ++h) {
                            auto z = *(const device bfloat4*)(w0 + h*8*4096);
                            for (uint i = 0; i < 4; ++i) wt[n][h*4+i] = z[i];
                        }
                    }
                    accumulate(partial[0], partial[1], v, wt[0], wt[1]);
                }
            }
            for (uint n = 0; n < 2; ++n)
                total[n] = stream == 0 ? partial[n] : total[n] + partial[n];
        }
        for (uint h = 0; h < 2; ++h) {
            uint rr = slab*16 + r + h*8;
            if (rr >= uint(src_shape[1])) continue;
            for (uint n = 0; n < 2; ++n) {
                bfloat4 val;
                for (uint i = 0; i < 4; ++i) val[i] = bfloat(total[n][4*h+i]);
#ifdef ACTIVATE_GATES
                uint ch = n*16+c, index = rr*32+ch;
                if ((id & 1) == 0) {
                    for (uint i = 0; i < 4; ++i) val[i] = activate_beta(val[i]);
                    *(device bfloat4*)(out_b + index) = val;
                } else {
                    bfloat4 z = val + *(const device bfloat4*)(bias + ch);
                    float4 decay = -metal::precise::exp(float4(*(const device bfloat4*)(alog + ch)));
                    float4 step;
                    for (uint i = 0; i < 4; ++i) step[i] = float(positive_step(z[i]));
                    *(device float4*)(out_a + index) = metal::precise::exp(decay * step);
                }
#else
                *(device bfloat4*)(dst + rr*32 + n*16 + c) = val;
#endif
            }
        }
        return;
    }
    """ + _linear_source

_qkv_gates = mx.fast.metal_kernel(
    name="prefill_panel_dense_qkv_gates",
    input_names=["x", "w", "src", "bw", "aw"], output_names=["y", "out_b", "out_a"],
    header=_header, source=_qkv_source,
)

# Keep MLX's BF16 sigmoid and logaddexp(x, 0) rounding before the FP32 decay.
_activation_header = """
inline bfloat activate_beta(bfloat x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return x < 0 ? y : 1 - y;
}
inline bfloat positive_step(bfloat x) {
    if (metal::isnan(x)) return metal::numeric_limits<bfloat>::quiet_NaN();
    bfloat p = metal::max(x, bfloat(0));
    bfloat u = metal::exp(-metal::abs(x));
    float t = 1.0f + float(u);
    return p + (t == 1.0f ? u : bfloat(float(u) * (metal::log(t) / (t - 1.0f))));
}
"""

_qkv_activated = mx.fast.metal_kernel(
    name="prefill_panel_dense_qkv_activated",
    input_names=["x", "w", "src", "bw", "aw", "alog", "bias"], output_names=["y", "out_b", "out_a"],
    header=_header + _activation_header, source="#define ACTIVATE_GATES\n" + _qkv_source,
)


def _panel_rows(packed, rows):
    # The Q, KV and GDN input kernels only inspect src_shape[1]. Use a
    # contiguous view of the existing panel to avoid evaluating a second RMSNorm.
    return packed.reshape(1, -1)[:, :rows]


# Each SIMD group owns a complete tile. Changing the number of groups
# scheduled together leaves the products and their order unchanged.
_wide_panels = ContextVar("wide_panels", default=True)


class PanelSchedule:
    """Select the two-frame geometry from completed language calls."""

    def __init__(self):
        self.wide = False
        self._steady = 0
        self._retry_after = 4

    @contextmanager
    def measure(self, rows):
        # Normalize a direct two-image call to the cost of a single image.
        images = 1 if 895 <= rows <= 912 else 2 if 1791 <= rows <= 1808 else 0
        if not images:
            yield
            return
        token = _wide_panels.set(self.wide)
        try:
            start = perf_counter()
            yield
            elapsed = (perf_counter() - start) * 1000 / images
            # Wider groups helped under contention. Use separate thresholds
            # so small timing variations do not switch back and forth.
            if elapsed > 240:
                self.wide = True
                self._steady = 0
            elif elapsed < 225 or not self.wide:
                self.wide = False
                self._steady = 0
                self._retry_after = 4
            elif rows in (895, 896):
                # A single slow call can leave the wider groups in use long
                # after the load drops. Try the normal groups on a real call.
                # Space out retries if the normal groups are still too slow.
                self._steady += 1
                if self._steady >= self._retry_after:
                    self.wide = False
                    self._steady = 0
                    self._retry_after = min(32, self._retry_after * 2)
        finally:
            _wide_panels.reset(token)


def _panel_threads(rows, default):
    if _wide_panels.get() and (895 <= rows <= 912 or 1791 <= rows <= 1808):
        return 256
    return default


def _gdn_image_panel(rows, panel):
    """Layouts shared by both halves of QKV and the paired Z projection."""
    if rows in (895, 896, 1791, 1792):
        return panel.shape == (14 if rows <= 896 else 28, 256, 4, 32, 8)
    if 897 <= rows <= 912 or 1793 <= rows <= 1808:
        return panel.shape == (19 if rows <= 912 else 38, 256, 3, 32, 8)
    return False


def dense_gdn_qkv(gdn, x, packed, *, half=False, activate=False, joint=False):
    """Return QKV and the raw (b, a) or activated (beta, g) gates."""
    tiles, _, tm, _, _ = packed.shape
    rows = x.shape[1]
    width = 4096 if half else 8192
    # Specialize an active full panel to the original 32-row product.
    full = (joint and activate and not half and rows in (895, 896) and _panel_threads(rows, 64) == 64
            and not getattr(gdn, "training", True) and _dense(gdn.in_proj_qkv, 4096, 8192)
            and _dense(gdn.in_proj_b, 4096, 32) and _dense(gdn.in_proj_a, 4096, 32))
    if joint and not full:
        raise ValueError("Joint recurrence requires a full activated panel")
    active = full or (half and rows in (895, 896, 1791, 1792) and tm == 4)
    shape_only = 895 <= rows <= 912 or (half and 1791 <= rows <= 1808)
    inputs = [packed, gdn.in_proj_qkv.weight, _panel_rows(packed, rows) if shape_only else x,
              gdn.in_proj_b.weight, gdn.in_proj_a.weight]
    if activate:
        if (not (half or full) or not _gdn_image_panel(rows, packed) or packed.dtype != mx.bfloat16
                or gdn.A_log.shape != (32,) or gdn.dt_bias.shape != (32,)
                or gdn.A_log.dtype != mx.bfloat16 or gdn.dt_bias.dtype != mx.bfloat16):
            raise ValueError("Gate activation requires an eligible BF16 image panel")
        inputs.extend((gdn.A_log, gdn.dt_bias))
    op = _qkv_activated if activate else _qkv_gates
    return op(
        inputs=inputs,
        template=[("K", 4096), ("N", width), ("TM", 2 if active else tm)],
        grid=(tiles * (width + tm * 64), 1, 1), threadgroup=(_panel_threads(rows, 64), 1, 1),
        output_shapes=[(1, rows, width), (1, rows, 32), (1, rows, 32)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32 if activate else mx.bfloat16],
    )


def _pack_input(x, tiles, tm=4):
    return _pack(
        inputs=[x], template=[("TM", tm)], grid=(tiles * 256 * tm * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]


def _linear_output(packed, weight, src, threads):
    width, k = weight.shape
    tiles, _, tm, _, _ = packed.shape
    kernel = _linear
    template = [("K", k), ("N", width), ("TM", tm)]
    if (_prefill_output in _output_layouts and k == width == 4096 and threads == 64
            and src.shape[1] in (895, 896) and packed.shape == (14, 256, 4, 32, 8)
            and packed.dtype == weight.dtype == mx.bfloat16 and not _wide_panels.get()):
        if _prefill_output == "fixed":
            kernel = _output_fixed
        elif _prefill_output == "depth32":
            kernel = _output_depth32
        else:
            kernel = _output_rolling
        side = 2 if _prefill_output == "rolling_square" else 1
        template = [("BLOCK_ROWS", side), ("BLOCK_COLS", side)]
        threads = 128 if side == 2 else 64
    elif ((_prefill_down in ("fixed", "depth32_rolling") or _prefill_down in _down_strips)
          and k == 12288 and width == 4096
          and threads == 64 and src.shape in ((1, 895, 4096), (1, 896, 4096))
          and packed.shape == (14, 768, 4, 32, 8)
          and packed.dtype == weight.dtype == src.dtype == mx.bfloat16 and not _wide_panels.get()):
        if _prefill_down in _down_strips:
            kernel = _down_strip
            template = [("STRIP", _down_strips[_prefill_down])]
        else:
            kernel = _down_fixed if _prefill_down == "fixed" else _down_rolling
            template = []
    return kernel(
        inputs=[packed, weight, src], template=template,
        grid=(tiles * width, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(1, src.shape[1], width)], output_dtypes=[mx.bfloat16],
    )[0]


# One group reads two rows eight apart. They share an eight-value output
# fragment in _pack's layout. Keep the same two SIMD sums as residual_norm.
_norm_input = """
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
        v[h] = ((const device bfloat4*)x)[idx];
#ifdef ADD_RESIDUAL
        v[h] += ((const device bfloat4*)dx)[idx];
        if (rr < rows) ((device bfloat4*)hidden)[idx] = v[h];
#endif
        float acc = 0.0f;
        for (uint i = 0; i < 4; ++i) acc += float(v[h][i]) * float(v[h][i]);
        float part = simd_sum(acc);
        if (lane == 0) sums[h][col / 32] = part;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bfloat4 w = ((const device bfloat4*)weight)[col];
"""
_norm_rows = """    for (uint h = 0; h < 2; ++h) {
        float inv = metal::precise::rsqrt(simd_sum(sums[h][lane]) / 4096.0f + 1.e-6f);
        bfloat4 y = w * bfloat4(float4(v[h]) * inv);
"""
_norm_source = _norm_input + "    BF result;\n" + _norm_rows + """#ifdef WRITE_NORMALIZED
        if (row+8*h < rows) ((device bfloat4*)hidden)[(row+8*h)*1024+col] = y;
#endif
        for (uint i = 0; i < 4; ++i) result[4*h+i] = y[i];
    }
    uint slot = ((row / (16*TM)) * 256 + col / 4) * TM + row / 16 % TM;
    uint dest = ((row & 4) << 2) | ((row & 3) << 1) | ((col & 2) << 2) | (col & 1);
    ((device BF*)packed)[slot * 32 + dest] = result;
    """

_residual_pack = mx.fast.metal_kernel(
    name="prefill_dense_residual_pack",
    input_names=["x", "dx", "weight"], output_names=["hidden", "packed"], header=_header,
    source="#define ADD_RESIDUAL\n" + _norm_source,
)

_residual_rows = mx.fast.metal_kernel(
    name="prefill_dense_residual_rows",
    input_names=["x", "dx", "weight"], output_names=["hidden", "packed"], header=_header,
    source="#define ADD_RESIDUAL\n" + _norm_input + _norm_rows + """        ((device bfloat4*)packed)[(row+8*h)*1024+col] = y;
    }
    """,
)

_input_pack = mx.fast.metal_kernel(
    name="prefill_dense_input_pack",
    input_names=["x", "weight"], output_names=["hidden", "packed"], header=_header,
    source="#define WRITE_NORMALIZED\n" + _norm_source,
)

_input_panel = mx.fast.metal_kernel(
    name="prefill_dense_input_panel",
    input_names=["x", "weight"], output_names=["packed"], header=_header,
    source=_norm_source,
)


def dense_input(layer, x, *, keep_rows=False):
    """Share one normalized panel. Keep the row-major fallback lazy where possible."""
    norm = layer.input_layernorm
    if (not _prefill(x) or x.shape[2] != 4096 or type(norm) is not nn.RMSNorm
            or norm.eps != 1.e-6 or norm.weight.shape != (4096,) or norm.weight.dtype != mx.bfloat16):
        return norm(x), None
    rows = x.shape[1]
    split_long = False
    if layer.is_linear:
        gdn = layer.linear_attn
        # Only a split projection can consume the long panel without normalized rows.
        split_long = (1776 <= rows <= 1808 and not getattr(gdn, "training", True)
                      and _dense(gdn.in_proj_qkv, 4096, 8192)
                      and _dense(gdn.in_proj_z, 4096, 4096)
                      and gdn.A_log.shape == gdn.dt_bias.shape == (32,))
        if (not (split_long or _projection_layout(gdn.in_proj_qkv, rows, 8192))
                or not _dense(gdn.in_proj_b, 4096, 32) or not _dense(gdn.in_proj_a, 4096, 32)):
            return norm(x), None
    elif not _projection_layout(layer.self_attn.q_proj, rows, 8192):
        return norm(x), None
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    if not keep_rows and (895 <= rows <= 912 or (split_long and rows >= 1791)):
        panel = _input_panel(
            inputs=[x, norm.weight], template=[("TM", tm)],
            grid=(tiles * tm * 8 * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16],
        )[0]
        return norm(x), panel
    return _input_pack(
        inputs=[x, norm.weight], template=[("TM", tm)],
        grid=(tiles * tm * 8 * 1024, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[x.shape, (tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16, mx.bfloat16],
    )


def _row_blocks(rows):
    # Three 16-row blocks leave less padding for narrow partial tiles.
    # The 64-row schedule is faster on the adjacent full tiles.
    return 3 if (769 <= rows <= 784 or 897 <= rows <= 912 or 1793 <= rows <= 1808
                 or (1280 <= rows < 1536 and (rows + 47) // 48 * 48 < (rows + 63) // 64 * 64)) else 4


_PACKED_GATES = ("packed_square", "packed_reverse")


def _tile_gate_weight(weight):
    # One 16 by 16 fragment per step. Each lane reads the two quads
    # eight rows apart as a single vector of eight contiguous coefficients.
    tiles = weight.reshape(768, 2, 2, 4, 256, 2, 2, 4)
    return mx.contiguous(tiles.transpose(0, 4, 2, 5, 3, 6, 1, 7)).reshape(weight.shape)


def _gate_tiles(mlp):
    entry = vars(mlp).get("_prefill_gate_tiles")
    if entry is None:
        return None
    if (entry[0] is not mlp.gate_proj.weight or entry[1] is not mlp.up_proj.weight
            or mlp.gate_proj.training or mlp.up_proj.training):
        vars(mlp).pop("_prefill_gate_tiles", None)
        return None
    return entry[2:]


def initialize_gate_tiles(model):
    """Prepare optional gate weights for frozen models. Keep the originals for decode and fallback."""
    if _prefill_gate not in _PACKED_GATES:
        return False
    from sash.apple_compact import _fits, _supported

    if mx.default_device() != mx.gpu or not _supported():
        return False
    blocks = [layer.mlp for layer in model.execution_layers]
    if len(blocks) != 32 or any(
            not _dense(p, 4096, 12288) or p.training
            for block in blocks for p in (block.gate_proj, block.up_proj)):
        return False
    pending = [block for block in blocks if _gate_tiles(block) is None]
    if not pending:
        return True
    cost = sum(block.gate_proj.weight.nbytes + block.up_proj.weight.nbytes for block in pending)
    if not _fits(cost):
        return False
    entries = []
    try:
        for block in pending:
            gate, up = block.gate_proj.weight, block.up_proj.weight
            pair = _tile_gate_weight(gate), _tile_gate_weight(up)
            mx.eval(*pair)
            entries.append((block, (gate, up, *pair)))
    except (RuntimeError, MemoryError, ValueError):
        return False
    # Publish only completed pairs. Keep them outside the model state.
    if any(entry[0] is not block.gate_proj.weight or entry[1] is not block.up_proj.weight
           for block, entry in entries):
        return False
    for block, entry in entries:
        object.__setattr__(block, "_prefill_gate_tiles", entry)
    return True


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
    gate_tm = 2 if tm == 4 and (880 <= rows <= 896 or 1280 <= rows < 1536) else tm
    partial_gate = 897 <= rows <= 912 or 1793 <= rows <= 1808
    small_gate = partial_gate or rows in (895, 896) or (gate_tm == 4 and rows <= 1024)
    gate_threads = _panel_threads(rows, 64 if small_gate else 128)
    down_threads = _panel_threads(rows, 128 if tm == 4 and rows > 1024 else 64)
    narrow = rows in (895, 896) and gate_threads == 64 and gate_tm == 2 and tiles == 14
    row_groups = _row_groups.get(_prefill_mlp)
    feed = row_groups or _feed_groups.get(_prefill_mlp)
    paired = (narrow and tm == 4 and down_threads == 64 and not _prefill_gate and not _prefill_down
              and (_prefill_mlp in _transpose_gates or _prefill_mlp in _row_groups or _prefill_mlp in _slab_down)
              and (not feed or norm is not None))
    if norm is None:
        packed = _pack_input(x, tiles, tm)
    else:
        if norm.weight.shape != (4096,) or norm.weight.dtype != mx.bfloat16 or norm.eps != 1.e-6:
            return None
        # Select all three layouts together, before emitting the first buffer.
        contiguous = paired and feed
        pack = _residual_rows if contiguous else _residual_pack
        shape = (896, 4096) if contiguous else (tiles, 256, tm, 32, 8)
        residual, packed = pack(
            inputs=[residual, x, norm.weight], template=[] if contiguous else [("TM", tm)],
            grid=(tiles * tm * 8 * 1024, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[x.shape, shape], output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
    pipeline = rows in (895, 896) or partial_gate
    gate_weight, up_weight = mlp.gate_proj.weight, mlp.up_proj.weight
    gate = _gate_pipeline if pipeline else _gate
    template = [("TM", gate_tm)]
    if pipeline:
        template.append(("TILES", tiles))
    groups = tiles * 768
    if narrow:
        if paired and _prefill_mlp in _slab_down:
            act = _slab_gates[_prefill_mlp](
                inputs=[packed, gate_weight, up_weight, lut], template=template,
                grid=(groups * 32, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(14, 3, 64, 4, 4, 32, 8)], output_dtypes=[mx.bfloat16],
            )[0]
            return _slab_down[_prefill_mlp](
                inputs=[act, mlp.down_proj.weight, residual], template=[],
                grid=(14 * 128 * 32, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
            )[0]
        if paired:
            gates = _row_gates if row_groups else _transpose_gates
            down = _row_down[_prefill_mlp] if row_groups else _transpose_down
            if _prefill_mlp in _large_rows:
                # The gate produces 64 values per thread. Down still consumes ordinary rows.
                groups //= 2
            act = gates[_prefill_mlp](
                inputs=[packed, gate_weight, up_weight, lut],
                template=[] if feed else [("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)],
                grid=(groups * 32, 1, 1), threadgroup=(32 * (feed or 4), 1, 1),
                output_shapes=[(896, 12288) if row_groups else (14, 768, 4, 32, 8)],
                output_dtypes=[mx.bfloat16],
            )[0]
            # Each row-major thread owns 32 elements. The packed version owns 64.
            down_grid = 896 * 4096 // (32 if row_groups else 64)
            return down(
                inputs=[act, mlp.down_proj.weight, residual], template=[],
                grid=(down_grid, 1, 1), threadgroup=(32 * (row_groups or 2), 1, 1),
                output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
            )[0]
        if _prefill_gate in _depth_layouts and tm == 4:
            height, width = _depth_layouts[_prefill_gate]
            gate = _rolling_depth32 if _prefill_gate in ("depth32_rolling", "rolling_square") else _depth_gate
            template = [("BLOCK_ROWS", height), ("BLOCK_COLS", width)]
            gate_threads = max(64, 32 * height * width)
        elif _prefill_gate == "rolling_reverse" and tm == 4:
            gate, gate_threads = _reverse_gate, 128
            template = [("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)]
        elif _prefill_gate in _PACKED_GATES and tm == 4:
            weights = _gate_tiles(mlp)
            if weights is not None:
                gate_weight, up_weight = weights
                gate = _packed_reverse_gate if _prefill_gate == "packed_reverse" else _packed_gate
                gate_threads = 128
                template = [("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)]
        elif _prefill_gate == "dual32" and tm == 4:
            gate, gate_threads = _dual_gate, 128
        elif _prefill_gate == "depth64_shared" and tm == 4:
            gate = _shared_depth64
            template = [("TM", tm), ("TILES", tiles)]
        elif _prefill_gate == "strided":
            gate, template = _strided_gate, []
        elif _prefill_gate == "rectangular":
            gate, template = _rect_gate, []
            groups = 56 * (768 // 6)
    act = gate(
        inputs=[packed, gate_weight, up_weight, lut], template=template,
        grid=(groups * 32, 1, 1), threadgroup=(gate_threads, 1, 1),
        output_shapes=[(tiles, 768, tm, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]
    return _linear_output(act, mlp.down_proj.weight, residual, down_threads)


def dense_qkv(attn, x, split_kv, *, packed=None, positions=None, compact=False):
    """Project Q/G, K and V. A joint projection also returns rotated Q and K."""
    if not _prefill(x) or x.shape[2] != 4096:
        return None
    rows = x.shape[1]
    if (not (769 <= rows <= 784 or 880 <= rows <= 912
             or (split_kv and (1280 <= rows < 1536 or 1776 <= rows <= 1808)))
            or not _dense(attn.q_proj, 4096, 8192)
            or not _dense(attn.k_proj, 4096, 1024)
            or not _dense(attn.v_proj, 4096, 1024)):
        return None
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    if packed is None:
        packed = _pack_input(x, tiles, tm)
    threads = _panel_threads(rows, 128 if rows > 1024 else 64)
    if 895 <= rows <= 912:
        x = _panel_rows(packed, rows)
    if positions is not None and 895 <= rows <= 912:
        from sash.apple_attention import joint_qkv

        return joint_qkv(attn, packed, x, positions, compact=compact)
    # Native Q is faster for full 64-row tiles on the long window.
    qg = (attn.q_proj(x) if 1776 <= rows <= 1792
          else _linear_output(packed, attn.q_proj.weight, x, threads))
    if tm == 4:
        tiles, tm = 2 * tiles, 2
    k, v = _kv(
        inputs=[packed, attn.k_proj.weight, attn.v_proj.weight, x], template=[("TM", tm)],
        grid=(tiles * 64 * 32, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(1, rows, 1024), (1, 4, rows, 256)], output_dtypes=[x.dtype, x.dtype],
    )
    return qg, k, v


# Write gated RMSNorm straight to the left operand of the dense GDN output
# projection. Match apple_gdn.gated_norm's four values per lane, two BF16
# RMSNorm roundings, and FP32 gate. Repeat the last input for padded rows.
_gated_pack_source = """
    using Fragment = vec<bfloat, 8>;
    uint lane = thread_index_in_simdgroup;
    uint gid = threadgroup_position_in_grid.x;
    uint row = (gid / 32) * 16 + simdgroup_index_in_threadgroup;
    uint head = gid % 32;
    Fragment values;
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
        uint t = row + 8*h;

    // For split recurrence read the two compact 16-head arrays in place.
    uint token = min(t, uint(x_shape[1]-1));
    uint base = token * 4096 + head * 128 + lane * 4;
    uint index = SPLIT ? token * 2048 + (head % 16) * 128 + lane * 4 : base;
    auto source = SPLIT && head >= 16 ? right : x;
    bfloat4 result;
    float acc = 0.0f;
    float value[4];
    for (uint j = 0; j < 4; ++j) {
        value[j] = float(source[index + j]);
        acc += value[j] * value[j];
    }
    float rstd = metal::precise::rsqrt(simd_sum(acc) / 128.0f + 1.e-6f);
    for (uint j = 0; j < 4; ++j) {
        bfloat norm = weight[lane * 4 + j] * bfloat(value[j] * rstd);
        float gate = float(z[base + j]);
        float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
        float silu = gate * (gate < 0.0f ? tail : 1.0f - tail);
        result[j] = bfloat(silu * float(norm));
    }

        for (uint j = 0; j < 4; ++j) values[4*h+j] = result[j];
    }
    uint tile = row / (16 * TM), m = (row / 16) % TM;
    uint k = head * 8 + lane / 4;
    uint slot = ((row & 4) << 2) | ((row & 3) << 1) | ((lane & 2) << 2) | (lane & 1);
    ((device Fragment*)out)[((tile * 256 + k) * TM + m) * 32 + slot] = values;
"""

_gated_pack = mx.fast.metal_kernel(
    name="prefill_dense_gdn_pack_paired",
    input_names=["x", "right", "z", "weight"], output_names=["out"],
    source=_gated_pack_source,
)

_halves_pack = mx.fast.metal_kernel(
    name="prefill_dense_gdn_pack_halves",
    input_names=["x", "right", "z", "second_z", "weight"], output_names=["out"],
    source=_gated_pack_source.replace("float(z[base + j])", "float((head < 16 ? z : second_z)[index + j])"),
)


def dense_gated_project(proj, x, z, weight, *, right=None):
    """The caller checked the BF16 gated norm and combined prefill layout."""
    rows = x.shape[1]
    # The split update can feed the packed output directly on full 64-row tiles.
    split_long = right is not None and 1791 <= rows <= 1792 and _dense(proj, 4096, 4096)
    if not (split_long or _projection_layout(proj, rows, 4096)):
        return None
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    if isinstance(z, tuple):
        if (rows not in (895, 896) or right is None or len(z) != 2
                or not all(t.shape == x.shape == (1, rows, 16, 128)
                           and t.dtype == x.dtype == mx.bfloat16 for t in (*z, right))):
            return None
        pack, args = _halves_pack, [x, right, *z, weight]
    else:
        pack, args = _gated_pack, [x, x if right is None else right, z, weight]
    packed = pack(
        inputs=args,
        template=[("TM", tm), ("SPLIT", right is not None)],
        grid=(tiles * tm * 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(tiles, 256, tm, 32, 8)], output_dtypes=[mx.bfloat16],
    )[0]
    # At K=4096 the source supplies only src_shape[1], the row count.
    return _linear_output(packed, proj.weight, x, _panel_threads(rows, 128 if rows > 1024 else 64))


def _projection_layout(proj, rows, width):
    return (width in (4096, 8192)
            and (769 <= rows <= 784 or 880 <= rows <= 912
                 or 1280 <= rows < 1536 or 1793 <= rows <= 1808)
            and _dense(proj, 4096, width))


def dense_project(proj, x, width):
    """Apply a bias-free Q, QKV or output projection on the M5 prefill path."""
    if not (_prefill(x) and x.shape[2] == 4096 and _projection_layout(proj, x.shape[1], width)):
        return proj(x)
    rows = x.shape[1]
    tm = _row_blocks(rows)
    tiles = (rows + 16 * tm - 1) // (16 * tm)
    threads = 128 if rows > 1024 else 64
    packed = _pack_input(x, tiles, tm)
    return _linear_output(packed, proj.weight, x, threads)
