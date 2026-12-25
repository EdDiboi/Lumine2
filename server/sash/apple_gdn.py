"""Single-sequence BF16 Qwen3.5 convolution, SiLU and head normalization."""

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_update


@lru_cache(maxsize=1)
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


# For dense prefill each lane shares four convolution weights and three
# overlapping inputs across consecutive rows. Keep the original four-channel
# FP32 reduction and the BF16 rounding before each Q/K scale.
_prefill_conv = mx.fast.metal_kernel(
    name="lumine_gdn_prefill_conv",
    input_names=["prev", "src", "weight", "lut"],
    output_names=["q", "k", "v"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint tid = thread_position_in_grid.x;
    uint T = src_shape[1];
    uint t0 = tid / 1024 * D;
    uint head = (tid / 32) % 32;
    // A SIMD group handles either matching Q and K heads or two V heads.
    bool qk_head = head < 16;
    uint d0 = (qk_head ? head : head * 2) * 32 + lane;
    uint d1 = d0 + (qk_head ? 512 : 32);
    auto w = reinterpret_cast<const device bfloat4*>(weight);
    auto x = reinterpret_cast<const device bfloat4*>(src);
    auto history = reinterpret_cast<const device bfloat4*>(prev);
    bfloat4 input[2][D + 3];
    float4 wt[2][4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 2; ++j) {
        uint d = j ? d1 : d0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            wt[j][i] = float4(w[i * 2048 + d]);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 3; ++i) {
            uint tx = t0 + i;
            input[j][i] = (tx < 3) ? history[tx * 2048 + d] : x[(tx - 3) * 2048 + d];
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < D; ++i)
            input[j][3 + i] = x[min(t0 + i, T - 1) * 2048 + d];
    }
    #pragma clang loop unroll(full)
    for (uint dt = 0; dt < D; ++dt) {
        uint t = t0 + dt;
        if (t >= T) return;
        bfloat4 y[2];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            float4 acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                acc += float4(input[j][dt + i]) * wt[j][i];
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                y[j][i] = lut[as_type<ushort>(bfloat(acc[i]))];
                sum += float(y[j][i]) * float(y[j][i]);
            }
            if (qk_head) {
                float rstd = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1.e-6f / 128.0f);
                bfloat scale = j ? bfloat(0.08838834764831845f) : bfloat(1.0f/128.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    y[j][i] = bfloat(float(y[j][i]) * rstd) * scale;
            }
        }
        if (qk_head) {
            reinterpret_cast<device bfloat4*>(q)[t * 512 + d0] = y[0];
            reinterpret_cast<device bfloat4*>(k)[t * 512 + d0] = y[1];
        } else {
            reinterpret_cast<device bfloat4*>(v)[t * 1024 + d0 - 1024] = y[0];
            reinterpret_cast<device bfloat4*>(v)[t * 1024 + d1 - 1024] = y[1];
        }
    }
    """,
)


def packed_qkv(prev, src, weight, lut):
    return _run_qkv(prev, src, mx.contiguous(weight[:, :, 0].T), lut)


def cached_qkv(prev, src, gdn, lut):
    # Keep the transposed tensor outside the module's trainable parameters.
    # A replaced weight invalidates the cached layout.
    weight = gdn.conv1d.weight
    pair = getattr(gdn, "_lumine_conv", None)
    if pair is None or pair[0] is not weight:
        pair = (weight, mx.contiguous(weight[:, :, 0].T))
        object.__setattr__(gdn, "_lumine_conv", pair)
    length = src.shape[1]
    if ((768 <= length <= 1024 or 1776 <= length <= 1900)
            and type(getattr(gdn, "in_proj_qkv", None)) is nn.Linear
            and prev.dtype == src.dtype == weight.dtype == lut.dtype == mx.bfloat16):
        rows = 4 if length <= 1024 else 2
        return _prefill_conv(
            inputs=[prev, src, pair[1], lut], template=[("D", rows)],
            grid=(((length + rows - 1) // rows) * 1024, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, length, heads, 128) for heads in (16, 16, 32)],
            output_dtypes=[mx.bfloat16] * 3,
        )
    return _run_qkv(prev, src, pair[1], lut)


def _run_qkv(prev, src, packed, lut):
    length = src.shape[1]
    return _kernel(
        inputs=[prev, src, packed, lut],
        grid=(length * 64 * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, length, heads, 128) for heads in (16, 16, 32)],
        output_dtypes=[mx.bfloat16] * 3,
    )


# Rejected suffixes need the accepted state only. Replay the same four
# products per lane and SIMD reduction, using the original rounded gates.
_restore = mx.fast.metal_kernel(
    name="lumine_gdn_restore",
    input_names=["k", "v", "g", "beta", "initial", "keep"],
    output_names=["last"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    uint head = row / 128;
    uint offset = row * 128 + lane * 4;
    uint key = head / 2 * 128 + lane * 4;
    float x[4];
    for (uint j = 0; j < 4; ++j) x[j] = initial[offset + j];
    for (uint t = 0; t < keep; ++t) {
        float norm = 0.f;
        float gate = g[t * 32 + head];
        for (uint j = 0; j < 4; ++j) {
            x[j] *= gate;
            norm += x[j] * float(k[t * 2048 + key + j]);
        }
        float d = (float(v[t * 4096 + row]) - simd_sum(norm)) * float(beta[t * 32 + head]);
        for (uint j = 0; j < 4; ++j)
            x[j] += float(k[t * 2048 + key + j]) * d;
    }
    for (uint j = 0; j < 4; ++j) last[offset + j] = x[j];
    """,
)


def restore_state(k, v, g, beta, state, keep):
    if not keep:
        return state
    return _restore(
        inputs=[k, v, g, beta, state, keep],
        grid=(4096 * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[state.shape], output_dtypes=[mx.float32],
    )[0]


# One SIMD group per 128-channel head. Match MLX's two BF16 roundings
# in RMSNorm and keep SiLU and its final multiplication in FP32.
_gated_norm = mx.fast.metal_kernel(
    name="lumine_gdn_gated_norm",
    input_names=["x", "z", "weight"],
    output_names=["out"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint base = thread_position_in_grid.x * 4;
    float acc = 0.0f;
    float value[4];
    for (uint j = 0; j < 4; ++j) {
        value[j] = float(x[base + j]);
        acc += value[j] * value[j];
    }
    float rstd = metal::precise::rsqrt(simd_sum(acc) / 128.0f + 1.e-6f);
    for (uint j = 0; j < 4; ++j) {
        bfloat norm = weight[lane * 4 + j] * bfloat(value[j] * rstd);
        float gate = float(z[base + j]);
        float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gate)));
        float silu = gate * (gate < 0.0f ? tail : 1.0f - tail);
        out[base + j] = bfloat(silu * float(norm));
    }
    """)


def gated_norm(x, z, weight):
    return _gated_norm(
        inputs=[x, z, weight],
        grid=(x.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
    )[0]


# Each eight-lane subgroup keeps two adjacent rows of the recurrent state.
# Sharing the query and key halves the load count for those activations.
# Preserve four-element accumulation chains and the ascending binary tree.
_paired_body = """    uint j = lane % 8;
    uint key = (h / 2) * 32 + j * 4;
    uint row = h * 128 + group * 8 + (lane / 8) * 2;
    uint start = row * 128 + j * 16;

    float s[2][16];
    for (uint r = 0; r < 2; ++r)
        for (uint i = 0; i < 16; ++i)
            s[r][i] = initial[start + r * 128 + i];

    for (int t = 0; t < T; ++t) {
        uint offset = key + t * 512;
        auto k4 = reinterpret_cast<const device bfloat4*>(k) + offset;
        auto q4 = reinterpret_cast<const device bfloat4*>(q) + offset;
        float gate = g[t * 32 + h];
        float part[2][4];
        for (uint r = 0; r < 2; ++r) {
            for (uint p = 0; p < 4; ++p) {
                float acc = 0.f;
                for (uint i = 4*p; i < 4*p+4; ++i) {
                    s[r][i] *= gate;
                    acc += s[r][i] * float(k4[p][i%4]);
                }
                part[r][p] = acc;
            }
        }
        float delta[2];
        bfloat2 value = reinterpret_cast<const device bfloat2*>(v)[t * 2048 + row / 2];
        for (uint r = 0; r < 2; ++r) {
            float x = (part[r][0]+part[r][1]) + (part[r][2]+part[r][3]);
            x += simd_shuffle_xor(x, 1);
            x += simd_shuffle_xor(x, 2);
            x += simd_shuffle_xor(x, 4);
            delta[r] = (float(value[r]) - x) * float(beta[t * 32 + h]);
        }
        for (uint r = 0; r < 2; ++r) {
            for (uint p = 0; p < 4; ++p) {
                float acc = 0.f;
                for (uint i = 4*p; i < 4*p+4; ++i) {
                    s[r][i] += float(k4[p][i%4]) * delta[r];
                    acc += s[r][i] * float(q4[p][i%4]);
                }
                part[r][p] = acc;
            }
        }
        bfloat2 out;
        for (uint r = 0; r < 2; ++r) {
            float x = (part[r][0]+part[r][1]) + (part[r][2]+part[r][3]);
            x += simd_shuffle_xor(x, 1);
            x += simd_shuffle_xor(x, 2);
            x += simd_shuffle_xor(x, 4);
            out[r] = bfloat(x);
        }
        if (j == 0)
            reinterpret_cast<device bfloat2*>(y)[t * 2048 + row / 2] = out;
    }
    for (uint r = 0; r < 2; ++r)
        for (uint i = 0; i < 16; ++i)
            final[start + r * 128 + i] = s[r][i];
    """

_paired = mx.fast.metal_kernel(
    name="lumine_gdn_paired",
    input_names=["q", "k", "v", "g", "beta", "initial", "T"],
    output_names=["y", "final"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint h = thread_position_in_grid.z;
    uint group = thread_position_in_grid.y;
    """ + _paired_body,
)


def _paired_layout(q, k, v, a, b, A_log, dt_bias, state):
    length = q.shape[1]
    return (q.shape == k.shape == (1, length, 16, 128)
            and v.shape == (1, length, 32, 128)
            and a.shape == b.shape == (1, length, 32)
            and A_log.shape == dt_bias.shape == (32,)
            and q.dtype == k.dtype == v.dtype == mx.bfloat16
            and (state is None or (state.shape == (1, 32, 128, 128) and state.dtype == mx.float32)))


def paired_update(q, k, v, a, b, A_log, dt_bias, state=None, *, use_kernel=True):
    """Use only from the prefill path that already checked the GPU and layout."""
    length = q.shape[1]
    if not (use_kernel and length >= 128 and _paired_layout(q, k, v, a, b, A_log, dt_bias, state)):
        return gated_delta_update(
            q, k, v, a, b, A_log, dt_bias, state=state, use_kernel=use_kernel
        )
    if state is None:
        state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    g, beta = _compute_g_beta(A_log, a, b, dt_bias)
    return _paired(
        inputs=[q, k, v, g, beta, state, length],
        grid=(32, 16, 32), threadgroup=(32, 2, 1),
        output_shapes=[v.shape, state.shape],
        output_dtypes=[mx.bfloat16, mx.float32],
    )


# Cache the original affine projection in the native BF16 operand order.
# A changed weight, scale or bias invalidates the corresponding packed copy.
_z_coordinates = """
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
"""


_pack_z = mx.fast.metal_kernel(
    name="prefill_pack_z",
    input_names=["w", "scale", "bias"], output_names=["packed"],
    source=_z_coordinates + """
    uint i = thread_position_in_grid.x;
    uint row = (i / (256 * 4 * 32)) * 64 + (i / 32 % 4) * 16 + r;
    uint col = (i / (4 * 32) % 256) * 16 + c;
    for (uint h = 0; h < 2; ++h) {
        uint off = (row + 8 * h) * 4096 + col;
        uint raw = w[off / 4];
        float a = float(scale[off / 64]), b = float(bias[off / 64]);
        for (uint j = 0; j < 4; ++j)
            packed[i * 8 + h * 4 + j] = bfloat(float(uchar(raw >> (8 * j))) * a + b);
    }
    """,
)


def _packed_z(proj):
    from sash.apple_affine import _weights

    weights = _weights(proj)
    cached = getattr(proj, "_prefill_z_tiles", None)
    if cached is None or any(a is not b for a, b in zip(weights, cached[0], strict=True)):
        data = _pack_z(
            inputs=weights, grid=(4096 * 4096 // 8, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(4096, 4096)], output_dtypes=[mx.bfloat16],
        )[0]
        cached = weights, data
        object.__setattr__(proj, "_prefill_z_tiles", cached)
    return cached[1]


@lru_cache(maxsize=1)
def _paired_z_kernel():
    from sash.apple_affine import _header

    return mx.fast.metal_kernel(
        name="prefill_mixed_z",
        input_names=["x", "w", "q", "k", "v", "g", "beta", "initial"],
        output_names=["y", "final", "z"], header=_header,
        source=_z_coordinates + """
    uint gid = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint T = x_shape[1];
    // Start dense Z with 64 projection-only groups. Rotating the grid
    // preserves both the 512 recurrent pieces and every projection tile.
    if constexpr (DENSE_Z) {
        gid = gid < 64 ? gid + threadgroups_per_grid.x - 64 : gid - 64;
    }
    // The first 256 logical groups split their SIMD groups evenly
    // between recurrence and projection. The rest only project.
    if (gid < 256 && sg < 2) {
        uint h = gid / 8;
        uint group = (gid % 8) * 2 + sg;
    """ + _paired_body + """
        return;
    }
    uint tile = gid * 4 + sg - min(gid + 1, 256u) * 2;
    if constexpr (Z_START > 0) {
        T -= Z_START;
        if (tile >= 64 * ((T + 31) / 32)) return;
    }
    uint tr = tile % 4 + tile / 256 * 4, tc = tile / 4 % 64;
    uint full = T / 128;
    if constexpr (DENSE_Z) {
        // Reuse each 64-row slice of the unmodified weight across token tiles.
        uint row_tiles = (T + 31) / 32;
        tr = tile % row_tiles;
        tc = tile / row_tiles;
    } else if (tile >= full * 256) {
        uint tail = tile - full * 256;
        tr = 4 * full + tail / 64;
        tc = tail % 64;
    }
    auto bp = (const device BF*)w + tc * 256 * 4 * 32 + lane;
    Acc acc[2][4] = {};
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 256; p += 2) {
        BF act[2][2], wt[2][4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 2; ++m)
                #pragma clang loop unroll(full)
                for (uint h = 0; h < 2; ++h) {
                    uint row = min(tr * 32 + m * 16 + h * 8 + r, T - 1);
                    auto a = *(const device bfloat4*)(x + (row + Z_START) * 4096 + (p + j) * 16 + c);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) act[j][m][4 * h + i] = a[i];
                }
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 4; ++n) {
                if constexpr (DENSE_Z) {
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        uint row = tc * 64 + n * 16 + h * 8 + r;
                        auto b = *(const device bfloat4*)(w + row * 4096 + (p + j) * 16 + c);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) wt[j][n][4 * h + i] = b[i];
                    }
                } else {
                    wt[j][n] = bp[((p + j) * 4 + n) * 32];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j)
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 4; n += 2)
                #pragma clang loop unroll(full)
                for (uint m = 0; m < 2; ++m)
                    accumulate(acc[m][n], acc[m][n+1], act[j][m], wt[j][n], wt[j][n+1]);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m)
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 4; ++n)
            #pragma clang loop unroll(full)
            for (uint h = 0; h < 2; ++h) {
                uint row = tr * 32 + m * 16 + h * 8 + r;
                if (row >= T) continue;
                bfloat4 v4;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) v4[i] = bfloat(acc[m][n][4 * h + i]);
                *(device bfloat4*)(z + row * 4096 + tc * 64 + n * 16 + c) = v4;
            }
    """,
    )


def paired_z(gdn, x, q, k, v, a, b, state, *, z_start=0):
    """Return the recurrence and Z projection for a packed inference prefill."""
    from sash.apple_affine import _affine, _dense, _prefill

    length = q.shape[1]
    if z_start and (z_start != 880 or length <= z_start):
        raise ValueError("A retained image must leave at least one Z row")
    proj = gdn.in_proj_z
    # For K=N=4096 the validated NAX prefill sizes use a single K reduction.
    dense = _dense(proj, 4096, 4096)
    if not (_prefill(x) and x.shape == (1, length, 4096) and gdn.head_v_dim == 128
            and _paired_layout(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state)
            and (dense or (not z_start and _affine(proj, 4096, 4096))) and mx.metal.is_nax_available()):
        out, final = paired_update(q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=state)
        z = gdn.in_proj_z(x).reshape(*x.shape[:2], -1, gdn.head_v_dim)[:, z_start:]
        return out, final, z
    if state is None:
        state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    g, beta = _compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
    # Keep all recurrence groups even if the new Z suffix is only a few rows.
    tiles = max(512, 64 * ((length - z_start + 31) // 32))
    return _paired_z_kernel()(
        inputs=[x, proj.weight if dense else _packed_z(proj), q, k, v, g, beta, state],
        template=[("DENSE_Z", dense), ("Z_START", z_start)],
        grid=((512 + tiles) * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[v.shape, state.shape, (1, length - z_start, 32, 128)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
    )
