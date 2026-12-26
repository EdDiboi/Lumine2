"""Lossless BF16 projection cache for short M5 Max decode blocks.

The caller supplies aligned, dense model weights and fresh row-major activations
from the validated decode path. Weight arrays are immutable during inference.
Replacing the projection's weight object invalidates its packed representation.
"""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5 import language as qwen

from sash.apple_affine import _header
from sash.apple_sdpa import _is_supported


_SHAPES = {(1024, 4096), (4096, 4096), (8192, 4096), (12288, 4096), (4096, 12288)}


@lru_cache(maxsize=1)
def _supported():
    return _is_supported() and mx.device_info().get("device_name") == "Apple M5 Max"


def _base(w):
    return 107 if 12288 in w.shape else 108


_pack = mx.fast.metal_kernel(
    name="lumine_pack_bf16_octets", input_names=["weight"], output_names=["mainw", "subw"],
    source=r"""
    uint t = thread_position_in_grid.x;
    // Pair the two quads consumed by one lane on successive GEMV steps.
    uint i = (t / 32) * 64 + (t % 32);
    auto src = (const device uint2*)weight;
    uint4 w = uint4(src[i], src[i + 32]) - uint4(B * 0x800080u);
    // Each halfword keeps the sign and 11 magnitude bits relative to B.
    // The fourth pair occupies the four free bits in each of the first three.
    uint3 a = w.xyz & 0x87ff87ffu;
    a.x |= (w.w & 0x000f000fu) << 11;
    a.y |= (w.w & 0x00f000f0u) << 7;
    a.z |= ((w.w & 0x07000700u) << 3) | ((w.w & 0x80008000u) >> 1);
    // Cross-halfword borrow always triggers an escape. A natural sentinel
    // collision also reads the original weights.
    if (any((w & 0x78007800u) != 0u)) a.x = 0xffffffffu;
    ((device uint2*)mainw)[t] = a.xy;
    subw[t] = a.z;
""")


_unpack = r"""
inline uint4 expand_octet(uint2 a, uint b, uint base) {
    uint c = ((a.x >> 11) & 0x000f000fu) | ((a.y >> 7) & 0x00f000f0u)
           | ((b >> 3) & 0x07000700u) | ((b << 1) & 0x80008000u);
    return uint4(a & 0x87ff87ffu, b & 0x87ff87ffu, c) + uint4(base * 0x800080u);
}

inline uint4 unpack_octet(const device bfloat* weight, const device uint* mainw,
                          const device uint* subw, uint i, uint base) {
    uint2 a = ((const device uint2*)mainw)[i];
    uint b = subw[i];
    uint4 q = expand_octet(a, b, base);
    if (a.x == 0xffffffffu) {
        uint idx = (i / 32) * 64 + i % 32;
        auto src = (const device uint2*)weight;
        q = uint4(src[idx], src[idx + 32]);
    }
    return q;
}
"""


_joint_wide = mx.fast.metal_kernel(
    name="lumine_joint_wide_bf16_octets", input_names=["marker", "draft", "weight", "mainw", "subw"],
    output_names=["single", "rows"], header=_unpack, compile_options={"math_mode": "safe"},
    source=r"""
    // Two passes over verifier rows, with two output channels per half SIMD group.
    uint lane = thread_index_in_simdgroup % 16;
    uint tile = thread_position_in_grid.x / 16;
    uint col = (tile / 256 * 128 + tile % 128) * 2;
    uint row = tile / 128 % 2 * R;
    auto d = (const device bfloat4*)draft + lane;
    auto m = (const device bfloat4*)marker + lane;
    float sums[R][2] = {};
    float even[2] = {}, odd[2] = {};
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < K/4; p += 128) {
        float partial[R][2] = {};
        // Limit live operands to four quads while retaining the eight-dot subtotal.
        #pragma clang loop unroll(disable)
        for (uint block = 0; block < 2; ++block) {
            uint off = p + block*64;
            float4 tape[2][4];
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint bad = 0;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {
                    uint i = (col+h)*(K/8) + off/2 + lane + j*16;
                    uint2 a = ((const device uint2*)mainw)[i];
                    uint4 q = expand_octet(a, subw[i], B);
                    bad |= uint(a.x == 0xffffffffu);
                    tape[h][j] = float4(as_type<bfloat4>(q.xy));
                    tape[h][j+2] = float4(as_type<bfloat4>(q.zw));
                }
                if (bad) {
                    auto w = (const device bfloat4*)weight + (col+h)*(K/4) + off + lane;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j) tape[h][j] = float4(w[j*16]);
                }
            }
            if (!row) {
                // The marker keeps the two original 32-lane GEMV streams.
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; j += 2) {
                    float4 a = float4(m[off+j*16]), b = float4(m[off+(j+1)*16]);
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        #pragma clang loop unroll(full)
                        for (uint c = 0; c < 4; ++c) {
                            even[h] += a[c] * tape[h][j][c];
                            odd[h] += b[c] * tape[h][j+1][c];
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint r = 0; r < R; ++r) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    float4 a = float4(d[off+min(row+r, uint(draft_shape[1]-1))*(K/4)+j*16]);
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) partial[r][h] += dot(tape[h][j], a);
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) sums[r][h] += partial[r][h];
        }
    }
    #pragma clang loop unroll(full)
    for (uint h = 0; h < 2; ++h) {
        if (!row) {
            float s = even[h] + odd[h];
            #pragma clang loop unroll(full)
            for (ushort k = 8; k > 0; k /= 2) s += simd_shuffle_down(s, k);
            if (!lane) single[col+h] = bfloat(s);
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < R; ++r) {
            float s = sums[r][h];
            #pragma clang loop unroll(full)
            for (ushort k = 8; k > 0; k /= 2) s += simd_shuffle_down(s, k);
            if (!lane && row+r < draft_shape[1]) rows[(row+r)*N+col+h] = bfloat(s);
        }
    }
""")


def pair_wide(marker, draft, weight, packed):
    """Project a marker and a short verifier after joint input validation."""
    n, k = weight.shape
    length = draft.shape[1]
    assert 9 <= length <= 15 and n % 256 == 0 and k % 512 == 0
    return _joint_wide(
        inputs=[marker, draft, weight, *packed],
        template=[("N", n), ("K", k), ("B", _base(weight)), ("R", (length + 1) // 2)],
        grid=(n * 16, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, n), (1, length, n)], output_dtypes=[mx.bfloat16] * 2)


_gemv = mx.fast.metal_kernel(
    name="lumine_gemv_bf16_octets", input_names=["x", "weight", "mainw", "subw"],
    output_names=["out"], header=_unpack, compile_options={"math_mode": "safe"},
    source=r"""
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    float s = 0.f;
    auto v = (const device bfloat4*)x;
    #pragma clang loop unroll_count(4)
    for (uint p = 0; p < K/8; p += 32) {
        uint i = row * (K/8) + p + lane;
        uint4 q = unpack_octet(weight, mainw, subw, i, B);
        uint j = p * 2 + lane;
        float4 x0 = float4(v[j]), x1 = float4(v[j + 32]);
        float4 w0 = float4(as_type<bfloat4>(q.xy)), w1 = float4(as_type<bfloat4>(q.zw));
        // MLX accumulates the two successive quads into the same FP32 lane.
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 4; ++h) s += x0[h] * w0[h];
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 4; ++h) s += x1[h] * w1[h];
    }
    #pragma clang loop unroll(full)
    for (ushort d = 16; d > 0; d /= 2) s += simd_shuffle_down(s, d);
    if (lane == 0) out[row] = bfloat(s);
""")


_wide = mx.fast.metal_kernel(
    name="lumine_wide_bf16_octets", input_names=["x", "weight", "mainw", "subw"],
    output_names=["y"], header=_unpack, compile_options={"math_mode": "safe"},
    source=r"""
    uint row = thread_position_in_grid.x / LANES;
    uint lane = thread_index_in_simdgroup % LANES;
    uint chunk = thread_position_in_grid.y * R;
    auto a4 = (const device bfloat4*)x;
    float acc[R] = {};
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < K/4; k += 8*LANES) {
        float4 w[8];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint wi = row*(K/8) + k/2 + LANES*j + lane;
            uint4 q = unpack_octet(weight, mainw, subw, wi, B);
            // Each octet spans 32 lanes. In a half SIMD group its quads
            // occupy alternating slots of the eight-dot subtotal.
            uint i = LANES == 32 ? j*2 : 4*(j/2) + j%2;
            w[i] = float4(as_type<bfloat4>(q.xy));
            w[i + 32/LANES] = float4(as_type<bfloat4>(q.zw));
        }
        #pragma clang loop unroll(full)
        for (uint m = 0; m < R; ++m) {
            uint ix = min(chunk+m, uint(x_shape[1]-1))*(K/4) + k + lane;
            float sum = 0.f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) sum += dot(w[j], float4(a4[ix+j*LANES]));
            acc[m] += sum;
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < R; ++m) {
        float sum = acc[m];
        #pragma clang loop unroll(full)
        for (ushort d = LANES/2; d > 0; d /= 2) sum += simd_shuffle_down(sum, d);
        if (!lane && chunk+m < x_shape[1]) y[(chunk+m)*N+row] = bfloat(sum);
    }
""")


_nax = mx.fast.metal_kernel(
    name="lumine_nax_bf16_octets", input_names=["x", "weight", "mainw", "subw"],
    output_names=["out"], header=_header + _unpack, compile_options={"math_mode": "safe"},
    source=r"""
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
    uint s = simdgroup_index_in_threadgroup;
    uint col = threadgroup_position_in_grid.x * 16;
    Acc part[2][TM] = {};
    // The two SIMD groups own stripes (0, 2) and (1, 3) respectively.
    #pragma clang loop unroll_count(2)
    for (uint p = s*64; p < K; p += 256) {
        #pragma clang loop unroll(full)
        for (uint b = 0; b < 64; b += 32) {
            BF f[2][TM][2], g[2][2];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                uint off = p + b + 16*t + c;
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; ++h) {
                    // The two quads in one octet are 128 elements apart.
                    uint i = (col + r + 8*h)*(K/8) + (p/256)*32 + (off%128)/4;
                    uint4 bits = unpack_octet(weight, mainw, subw, i, B);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 2; ++j) {
                        auto w = as_type<bfloat4>(j == 0 ? bits.xy : bits.zw);
                        #pragma clang loop unroll(full)
                        for (uint q = 0; q < 4; ++q) g[j][t][h*4+q] = w[q];
                        #pragma clang loop unroll(full)
                        for (uint m = 0; m < TM; ++m) {
                            uint row = m == 0 ? r + 8*h : 16;
                            auto v = *(const device bfloat4*)(x + row*K + off + j*128);
                            #pragma clang loop unroll(full)
                            for (uint q = 0; q < 4; ++q) f[j][m][t][h*4+q] = v[q];
                        }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < TM; ++m)
                    single_tail(part[j][m], f[j][m][0], g[j][0], f[j][m][1], g[j][1]);
            }
        }
    }
    threadgroup Acc saved[2*TM][32];
    if (s == 1) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < TM; ++m)
                saved[j*TM+m][lane] = part[j][m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s == 0) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < TM; ++m) {
            // Match the four-stripe MLX reduction in 0, 1, 2, 3 order.
            Acc a = part[0][m] + saved[m][lane];
            a += part[1][m];
            a += saved[TM+m][lane];
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = m*16 + r + 8*h;
                if (row > 16) continue;
                bfloat4 y;
                #pragma clang loop unroll(full)
                for (uint q = 0; q < 4; ++q) y[q] = bfloat(a[h*4+q]);
                *(device bfloat4*)(out + row*N + col + c) = y;
            }
        }
    }
""")


def _weight(proj):
    if type(proj) is not nn.Linear:
        return None
    w = proj.weight
    cached = vars(proj).get("_compact_bf16")
    if cached is not None and cached[0] is not w:
        del proj._compact_bf16
        cached = None
    if (proj.training or "bias" in proj or w.dtype != mx.bfloat16 or w.shape not in _SHAPES
            or mx.default_device() != mx.gpu or not _supported()):
        return None
    if cached is None:
        # Replacement weights must meet the original GEMV alignment too.
        import numpy as np

        view = memoryview(w)
        if not view.c_contiguous or np.frombuffer(view, dtype=np.uint8, count=1).ctypes.data % 8:
            return None
    return w


def _packed(proj, w):
    cached = vars(proj).get("_compact_bf16")
    if cached is not None and cached[0] is w:
        return cached[1]
    n, k = w.shape
    pair = tuple(_pack(
        inputs=[w], template=[("B", _base(w))],
        grid=(w.size // 8, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n, k // 4), (n, k // 8)], output_dtypes=[mx.uint32, mx.uint32]))
    # Module.__setattr__ would register this tuple as model state. Keep just
    # one entry on the projection, keyed by the actual array rather than id().
    object.__setattr__(proj, "_compact_bf16", (w, pair))
    return pair


def prepare(proj):
    """Return the two lazy packed arrays for optional warmup, or None."""
    w = _weight(proj)
    return None if w is None else _packed(proj, w)


def project(proj, x):
    """Project a fresh, bfloat4-aligned decode activation on the guarded path."""
    w = _weight(proj)
    if (w is None or x.dtype != mx.bfloat16 or x.ndim != 3 or x.shape[0] != 1
            or x.shape[2] != w.shape[1] or (not 1 <= x.shape[1] <= 14 and x.shape[1] not in (16, 17))):
        return proj(x)
    n, k = w.shape
    length = x.shape[1]
    inputs = [x, w, *_packed(proj, w)]
    if length in (16, 17):
        return _nax(
            inputs=inputs, template=[("N", n), ("K", k), ("TM", length - 15), ("B", _base(w))],
            grid=(n * 4, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(1, length, n)], output_dtypes=[mx.bfloat16])[0]
    if length == 1:
        return _gemv(
            inputs=inputs, template=[("K", k), ("B", _base(w))],
            grid=(n * 32, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, n)], output_dtypes=[mx.bfloat16])[0]
    # Keep MLX's reduction width and each ordered eight-dot subtotal.
    # Two passes of up to seven vectors avoid a third read of the weights.
    lanes = 32 if length <= 5 else 16
    passes = 1 if length <= 5 else 2
    rows = (length + passes - 1) // passes
    return _wide(
        inputs=inputs, template=[("K", k), ("N", n), ("R", rows), ("LANES", lanes), ("B", _base(w))],
        grid=(n * lanes, passes, 1), threadgroup=(128 if length >= 10 else 64, 1, 1),
        output_shapes=[(1, length, n)], output_dtypes=[mx.bfloat16])[0]


def mlp(layer, x):
    if type(layer) is not qwen.Qwen3_5MLP or layer.training:
        return layer(x)
    gated = qwen.swiglu(project(layer.gate_proj, x), project(layer.up_proj, x))
    return project(layer.down_proj, gated)


def full_layer(layer, h, mask, cache, positions):
    from sash.apple_joint import _attend

    a = layer.self_attn
    x = layer.input_layernorm(h)
    y = _attend(a, project(a.q_proj, x), project(a.k_proj, x), project(a.v_proj, x),
                cache, positions, mask)
    h = h + project(a.o_proj, y)
    return h + mlp(layer.mlp, layer.post_attention_layernorm(h))


def _projections(model):
    for layer in model.execution_layers:
        if layer.is_linear:
            g = layer.linear_attn
            yield from (g.in_proj_qkv, g.in_proj_z, g.out_proj)
        else:
            a = layer.self_attn
            yield from (a.q_proj, a.k_proj, a.v_proj, a.o_proj)
        yield from (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)


def initialize(model):
    """Warm the additional weight cache only when explicitly requested."""
    import os

    if os.environ.get("LUMINE_COMPACT_DECODE") != "1" or mx.default_device() != mx.gpu or not _supported():
        return False
    projections = list(_projections(model))
    cost = sum(p.weight.nbytes * 3 // 4 for p in projections)
    if not projections or not _fits(cost):
        return False
    try:
        for start in range(0, len(projections), 12):
            batch = [prepare(p) for p in projections[start:start + 12]]
            if any(pair is None for pair in batch):
                raise ValueError("Unsupported projection")
            mx.eval(batch)
        # Compile one example per template at load time. Length 8 shares
        # the same 16-lane schedule as 7. Do not consume sampling RNG.
        from sash.apple_joint_nax import pair

        examples = {p.weight.shape: p for p in projections}
        for (_, width), proj in examples.items():
            x = mx.zeros((1, 17, width), dtype=mx.bfloat16)
            mx.eval([project(proj, x[:, :n]) for n in (1, 2, 3, 4, 5, 6, 7, 9, 12, 14, 16, 17)])
            mx.eval([pair_wide(x[:, :1], x[:, :n], proj.weight, prepare(proj)) for n in (10, 12, 14, 15)])
            mx.eval([pair(x[:, :1], x[:, :n], proj.weight, prepare(proj)) for n in (16, 17)])
    except (RuntimeError, MemoryError, ValueError):
        for proj in projections:
            vars(proj).pop("_compact_bf16", None)
        return False
    return True


def _fits(cost):
    """Leave room for execution and other applications on unified memory."""
    import os
    import re
    import subprocess

    needed = cost + (16 << 30)
    try:
        limit = min(mx.get_memory_limit(), mx.device_info()["max_recommended_working_set_size"])
        if limit < mx.get_active_memory() + mx.get_cache_memory() + needed:
            return False
        report = subprocess.check_output(["/usr/bin/meminfo", "--raw"], timeout=1,
                                         stderr=subprocess.DEVNULL, text=True)
        pages = {k: int(v.replace(",", "")) for k, v in
                 re.findall(r"\b(free|file_backed_inactive):\s*([\d,]+) pages", report)}
        return (pages["free"] + pages["file_backed_inactive"]) * os.sysconf("SC_PAGE_SIZE") >= needed
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, RuntimeError, AttributeError):
        return False
