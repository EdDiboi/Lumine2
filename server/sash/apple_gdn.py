"""Single-sequence BF16 Qwen3.5 convolution, SiLU and head normalization."""

from functools import lru_cache
from os import getenv

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_update


# Reconstruct the first 16 value heads in the recurrent kernel on packed frames.
_RAW_LEFT_V = getenv("LUMINE_GDN_RAW_V") == "1"
_FULL_K32 = getenv("LUMINE_GDN_FULL_K32") == "1"
_RIGHT_V = {"1": "right", "quartet": "quartet", "quartet16": "quartet16"}.get(getenv("LUMINE_GDN_RIGHT_V"))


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


# Each SIMD group handles one Q/K pair or two V heads. Source and outputs
# are local to the selected heads. The history and the transposed convolution
# weights retain the full channel layout across turns.
_head_conv_prefix = """
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    uint T = src_shape[1];
#ifdef IMAGE_PREFIX
    T += 880;
#endif
"""

_head_conv_body = """    uint local0 = (qk ? head : head * 2) * 32 + lane;
    uint full0 = local0 + (qk ? FIRST * 16 : (32 - H + FIRST) * 32);
    auto w = reinterpret_cast<const device bfloat4*>(weight);
    auto x = reinterpret_cast<const device bfloat4*>(src);
    auto history = reinterpret_cast<const device bfloat4*>(prev);
    bfloat4 input[2][D + 3];
    float4 wt[2][4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 2; ++j) {
        uint d = local0 + j * (qk ? H * 16 : 32);
        uint full = full0 + j * (qk ? 512 : 32);
#ifdef IMAGE_PREFIX
        // Each half stores 256 Q, 256 K and 512 V vectors of four channels.
        bool right = full & (qk ? 256u : 512u);
        uint col = qk ? (full / 512) * 256 + full % 256 : 512 + full % 512;
        auto image = reinterpret_cast<const device bfloat4*>(right ? image1 : image0);
        #define ROW(t) ((t) < 880 ? image[(t) * 1024 + col] : x[((t) - 880) * 2048 + full])
#else
        #define ROW(t) x[(t) * (64 * H) + d]
#endif
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            wt[j][i] = float4(w[i * 2048 + full]);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 3; ++i) {
            uint tx = t0 + i;
            input[j][i] = (tx < 3) ? history[tx * 2048 + full] : ROW(tx - 3);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < D; ++i)
            input[j][3 + i] = ROW(min(t0 + i, T - 1));
        #undef ROW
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
            if (qk) {
                float rstd = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1.e-6f / 128.0f);
                bfloat scale = j ? bfloat(0.08838834764831845f) : bfloat(1.0f/128.0f);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    y[j][i] = bfloat(float(y[j][i]) * rstd) * scale;
            }
        }
        if (qk) {
"""
_head_conv_math = _head_conv_body + """            reinterpret_cast<device bfloat4*>(q)[t * (16 * H) + local0] = y[0];
            reinterpret_cast<device bfloat4*>(k)[t * (16 * H) + local0] = y[1];
        }"""

_head_conv_source = _head_conv_prefix + """    uint t0 = (row / H) * D;
    uint head = row % H;
    bool qk = head < H / 2;
""" + _head_conv_math + """ else {
            uint offset = t * (32 * H) + local0 - 32 * H;
            reinterpret_cast<device bfloat4*>(v)[offset] = y[0];
            reinterpret_cast<device bfloat4*>(v)[offset + 32] = y[1];
        }
    }
    """

_head_conv = mx.fast.metal_kernel(
    name="lumine_gdn_head_conv",
    input_names=["prev", "src", "weight", "lut"],
    output_names=["q", "k", "v"],
    source=_head_conv_source,
)

_image_conv = mx.fast.metal_kernel(
    name="lumine_gdn_image_conv",
    input_names=["prev", "src", "weight", "lut", "image0", "image1"],
    output_names=["q", "k", "v"],
    source="#define IMAGE_PREFIX\n" + _head_conv_source,
)


_HEAD_ORDER = ("head", "zip", "decay")
_PAIRED_QK = ("zip", "decay")


def _head_store(mode):
    """One SIMD group owns a query head and the corresponding two value heads."""
    position = """            const uint pos = (head * T + t) * 32u + lane;
"""
    if mode == "head":
        return position + """            reinterpret_cast<device bfloat4*>(q)[pos] = y[0];
            reinterpret_cast<device bfloat4*>(k)[pos] = y[1];"""
    pairs = """            reinterpret_cast<device uint4*>(pairs)[pos] =
                uint4(as_type<uint2>(y[1]), as_type<uint2>(y[0]));"""
    if mode == "decay":
        pairs += """
            if (lane < 2u) {
                const uint value_head = 2u * head + lane;
                const uint input_pos = t * 32u + value_head;
                reinterpret_cast<device float2*>(control)[value_head * T + t] =
                    float2(g[input_pos], float(beta[input_pos]));
            }"""
    return position + pairs


@lru_cache(maxsize=5)
def _left_qk_kernel(full=False, layout=None):
    # H controls the input stride and K displacement. Only launch Q/K groups.
    groups = 16 if full else 8
    name = "lumine_gdn_full_qk" if full else "lumine_gdn_left_qk"
    inputs = ["prev", "src", "weight", "lut"]
    outputs = ["q", "k"]
    body = _head_conv_math
    if layout is not None:
        if not full or layout not in _HEAD_ORDER:
            raise ValueError("Per-head operands require a full Q/K projection")
        name = "prepare_recurrence_" + layout
        body = _head_conv_body + _head_store(layout) + "\n        }"
        if layout in _PAIRED_QK:
            outputs = ["pairs"]
        if layout == "decay":
            inputs.extend(("g", "beta"))
            outputs.append("control")
    return mx.fast.metal_kernel(
        name=name, input_names=inputs, output_names=outputs,
        source=_head_conv_prefix + f"""    uint t0 = (row / {groups}) * D;
    uint head = row % {groups};
    constexpr bool qk = true;
""" + body + """
    }
    """,
    )


def _conv_heads(prev, src, packed, lut, first, heads, rows=4, prefix=()):
    length = src.shape[1] + (880 if prefix else 0)
    kernel = _image_conv if prefix else _head_conv
    return kernel(
        inputs=[prev, src, packed, lut, *prefix],
        template=[("FIRST", first), ("H", heads), ("D", rows)],
        grid=(((length + rows - 1) // rows) * heads * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, length, h, 128) for h in (heads // 2, heads // 2, heads)],
        output_dtypes=[mx.bfloat16] * 3,
    )


def packed_qkv(prev, src, weight, lut):
    return _run_qkv(prev, src, mx.contiguous(weight[:, :, 0].T), lut)


def _conv_weight(gdn):
    # Keep the transposed tensor outside the module's trainable parameters.
    # A replaced weight invalidates the cached layout.
    weight = gdn.conv1d.weight
    pair = getattr(gdn, "_lumine_conv", None)
    if pair is None or pair[0] is not weight:
        pair = (weight, mx.contiguous(weight[:, :, 0].T))
        object.__setattr__(gdn, "_lumine_conv", pair)
    return pair[1]


def cached_qkv(prev, src, gdn, lut, *, prefix=()):
    packed = _conv_weight(gdn)
    length = src.shape[1] + (880 if prefix else 0)
    if prefix:
        return _conv_heads(prev, src, packed, lut, 0, 32, 4 if length <= 1024 else 2, prefix)
    if ((768 <= length <= 1024 or 1776 <= length <= 1900)
            and type(getattr(gdn, "in_proj_qkv", None)) is nn.Linear
            and prev.dtype == src.dtype == packed.dtype == lut.dtype == mx.bfloat16):
        rows = 4 if length <= 1024 else 2
        return _conv_heads(prev, src, packed, lut, 0, 32, rows)
    return _run_qkv(prev, src, packed, lut)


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
    input_names=["x", "right", "z", "weight"],
    output_names=["out"],
    source="""
    uint lane = thread_index_in_simdgroup;
    uint base = thread_position_in_grid.x * 4;
    uint index = SPLIT ? (base / 4096) * 2048 + base % 2048 : base;
    auto data = SPLIT && (base & 2048u) ? right : x;
    float acc = 0.0f;
    float value[4];
    for (uint j = 0; j < 4; ++j) {
        value[j] = float(data[index + j]);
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


def gated_norm(x, z, weight, *, right=None):
    return _gated_norm(
        inputs=[x, x if right is None else right, z, weight],
        template=[("SPLIT", right is not None)],
        grid=(z.size // 4, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[z.shape], output_dtypes=[mx.bfloat16],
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
            s[r][i] = initial[first * 16384 + start + r * 128 + i];

    for (int t = 0; t < T; ++t) {
        uint offset = key + t * (16 * heads);
        auto k4 = reinterpret_cast<const device bfloat4*>(k) + offset;
        auto q4 = reinterpret_cast<const device bfloat4*>(q) + offset;
        float gate = g[t * 32 + first + h];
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
        bfloat2 value = reinterpret_cast<const device bfloat2*>(v)[t * (64 * heads) + row / 2];
        for (uint r = 0; r < 2; ++r) {
            float x = (part[r][0]+part[r][1]) + (part[r][2]+part[r][3]);
            x += simd_shuffle_xor(x, 1);
            x += simd_shuffle_xor(x, 2);
            x += simd_shuffle_xor(x, 4);
            delta[r] = (float(value[r]) - x) * float(beta[t * 32 + first + h]);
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
            reinterpret_cast<device bfloat2*>(y)[t * (64 * heads) + row / 2] = out;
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
    constexpr uint first = 0, heads = 32;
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
    // For QKV retain only Q1, K1 and V1. Z uses all 4096 rows.
    if (w_shape[0] == 8192)
        row += row < 1024 ? 1024 : (row < 2048 ? 2048 : 4096);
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


# Each half of the state block has four rows spread over 16 lanes.
# Lane bits 3, 4, 0, 1 index groups of eight channels. Bit 2 selects
# the row bank. The row order flips with the two low channel bits,
# so the first two shuffles halve the number of row sums each time.
# Both dots preserve the four-term chains and ascending binary tree.
_split_row = """
    uint ch = ((lane >> 3) & 3) | ((lane << 2) & 12);
    uint row = h * 128 + group * 8 + (lane & 4) + (ch & 3);
    uint key = h / 2 * 16 + ch;
"""

_split_init = """    float4 s[2][4];
    for (uint r = 0; r < 4; ++r) {
        for (uint p = 0; p < 2; ++p) {
            uint start = (row ^ r) * 32 + ch * 2 + p;
            float4 state = ((const device float4*)initial)[first * 4096 + start];
            for (uint i = 0; i < 4; ++i) s[p][i][r] = state[i];
        }
    }
    #pragma clang loop unroll(disable)
    for (uint t = 0; t < T; ++t) {
"""

_split_dot = """        uint off = t * (8 * heads) + key;
        uint addr = t * (128 * heads) + row;
        float gate = g[t * 32 + first + h];
        auto kk = (const device bfloat4*)k + 2 * off;
        auto qq = (const device bfloat4*)q + 2 * off;
        float4 delta;
        {
            float4 part[2];
            for (uint p = 0; p < 2; ++p) {
                float4 acc = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    s[p][i] *= gate;
                    acc += s[p][i] * float(kk[p][i]);
                }
                part[p] = acc;
            }
            float4 x = part[0] + part[1];
            float2 pair = x.xz + simd_shuffle_xor(x.yw, 8);
            float sum = pair.x + simd_shuffle_xor(pair.y, 16);
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            // Recover the four deltas in the same row order as the state.
"""

_split_finish = """            float u = (float(v[addr]) - sum) * float(beta[t * 32 + first + h]);
            float2 uv = float2(u, simd_shuffle_xor(u, 8));
            delta = float4(uv, simd_shuffle_xor(uv, 16));
        }
        {
            float4 part[2];
            for (uint p = 0; p < 2; ++p) {
                float4 acc = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    s[p][i] += delta * float(kk[p][i]);
                    acc += s[p][i] * float(qq[p][i]);
                }
                part[p] = acc;
            }
            float4 x = part[0] + part[1];
            float2 pair = x.xz + simd_shuffle_xor(x.yw, 8);
            float sum = pair.x + simd_shuffle_xor(pair.y, 16);
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            if (ch < 4) y[addr] = bfloat(sum);
        }
    }
    for (uint r = 0; r < 4; ++r) {
        for (uint p = 0; p < 2; ++p) {
            float4 state;
            for (uint i = 0; i < 4; ++i) state[i] = s[p][i][r];
#ifdef STORE_CACHE
            // The first 16 heads occupy 16 * 128 * 128 / 4 float4 values.
            ((device float4*)final)[65536 + (row ^ r) * 32 + ch * 2 + p] = state;
#else
            ((device float4*)final)[(row ^ r) * 32 + ch * 2 + p] = state;
#endif
        }
    }
"""


_split_body = _split_row + _split_init + _split_dot + _split_finish

# Each four adjacent lanes share a V row. Assign one time per replica, then
# broadcast the current value inside that quartet. The recurrent state still
# advances in single-row order. Offsets here count scalar BF16 elements.
_raw_v_setup = """
    bfloat4 taps;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i)
        taps[i] = vweight[i * 8192u + 4096u + row];
    float vtile = 0.0f;
"""

_raw_v_step = """
        if ((t & 3u) == 0u) {
            // For T=895 the last replica recomputes row 894, never selected.
            uint tv = min(t + (lane & 3u), T - 1u);
            float vacc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                uint vr = tv + i;
                bfloat xi = vr < 3u ? vprev[vr * 8192u + 4096u + row]
                                    : vsrc[(vr - 3u) * 4096u + 2048u + row];
                vacc += float(xi) * float(taps[i]);
            }
            vtile = float(vlut[as_type<ushort>(bfloat(vacc))]);
        }
        float vt = simd_shuffle(vtile, ushort((lane & 28u) | (t & 3u)));
"""

_raw_split_body = (_split_row + _raw_v_setup + _split_init + _raw_v_step
                   + _split_dot + _split_finish.replace("v[addr]", "vt"))


# Right V starts 2,048 channels later in full history and taps. In the
# half-width projection it still begins at channel 2,048 of each row.
_raw_right_body = (_raw_split_body.replace("8192u + 4096u", "8192u + 6144u")
                   .replace("vsrc[", "raw_right["))


_quartet_init = """    // The four lanes own consecutive times in a shared right V channel.
    // At t=0 the three nonzero slots hold history rows 0 through 2.
    const uint rep = lane & 3u;
    const uint vbase = lane & 28u;
    VWORD vold = 0;
    if (rep != 0u)
        vold = VLOAD(bfloat(vprev[(rep - 1u) * 8192u + 6144u + row]));
"""

_quartet_step = """
        if ((t & 3u) == 0u) {
            // At 895 the last lane must also reproduce every tap of token 894.
            const uint tv = min(t + rep, T - 1u);
            const uint logical = tv - t;
            const VWORD vcur = VLOAD(bfloat(raw_right[tv * 4096u + 2048u + row]));
            float vacc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 3; ++i) {
                // Choose the word at its sender, then request it by logical time.
                const VWORD send = rep <= i ? vcur : vold;
                const ushort src_lane = ushort(vbase | ((logical + i + 1u) & 3u));
                const float xi = float(VDECODE(simd_shuffle(send, src_lane)));
                vacc += xi * float(taps[i]);
            }
            const float last = float(VDECODE(vcur));
            vacc += last * float(taps[3]);
            vold = vcur;
            vtile = float(vlut[as_type<ushort>(bfloat(vacc))]);
        }
        float vt = simd_shuffle(vtile, ushort((lane & 28u) | (t & 3u)));
"""


def _quartet_body(halfword):
    # The two variants change the shuffle operand width only.
    setup = _raw_v_setup.replace("8192u + 4096u", "8192u + 6144u")
    code = (_split_row + setup + _quartet_init + _split_init + _quartet_step
            + _split_dot + _split_finish.replace("v[addr]", "vt"))
    return (code.replace("VWORD", "ushort" if halfword else "float")
            .replace("VLOAD", "as_type<ushort>" if halfword else "float")
            .replace("VDECODE", "as_type<bfloat>" if halfword else "float"))


def _tile_projection(weight):
    # Stage one projects Q1, K1 and V1. Stage two uses all the Z rows.
    if weight.shape[0] == 8192:
        weight = mx.concatenate((weight[1024:2048], weight[3072:4096], weight[6144:]), axis=0)
    # Arrange 64 output channels by 16 input channels per step. Each lane
    # takes four adjacent coefficients from each of two rows eight apart.
    parts = weight.reshape(64, 4, 2, 2, 4, 256, 2, 2, 4)
    return mx.contiguous(parts.transpose(0, 5, 1, 3, 6, 4, 7, 2, 8).reshape(4096, 4096))


def initialize_prefill(model):
    """Optionally tile the mixed projections of a frozen BF16 model at startup."""
    import os

    from sash.apple_affine import _dense
    from sash.apple_compact import _fits, _supported

    if os.environ.get("LUMINE_PACKED_PREFILL") != "1" or mx.default_device() != mx.gpu or not _supported():
        return False
    blocks = [layer.linear_attn for layer in model.execution_layers if layer.is_linear]
    if len(blocks) != 24 or not all(
            _dense(block.in_proj_qkv, 4096, 8192) and _dense(block.in_proj_z, 4096, 4096)
            for block in blocks):
        return False
    # The first layer is submitted in parts as the image arrives. Its
    # original weights keep the second dispatch close to the first.
    blocks = blocks[1:]
    if not _fits(sum(2 * block.in_proj_z.weight.nbytes for block in blocks)):
        return False
    entries = []
    try:
        for i in range(0, len(blocks), 4):
            batch = [(p, p.weight, _tile_projection(p.weight))
                     for block in blocks[i:i + 4] for p in (block.in_proj_qkv, block.in_proj_z)]
            mx.eval([data for _, _, data in batch])
            entries.extend(batch)
    except (RuntimeError, MemoryError, ValueError):
        return False
    for proj, weight, data in entries:
        object.__setattr__(proj, "_mixed_prefill_tiles", (weight, data))
    return True


@lru_cache(maxsize=1)
def _paired_z_kernel():
    return _make_z_kernel(store_cache=False)


@lru_cache(maxsize=1)
def _cached_z_kernel():
    return _make_z_kernel(store_cache=True)


@lru_cache(maxsize=1)
def _raw_left_z_kernel():
    return _make_z_kernel(store_cache=False, raw_v=True)


@lru_cache(maxsize=3)
def _full_z_kernel(stage):
    """Keep the original projection widths and specialize the dot products."""
    if stage not in ("left", "inline", "right"):
        raise ValueError("Unknown full projection stage")
    return _make_z_kernel(store_cache=stage == "right", raw_v=stage == "inline", full_stage=stage)


@lru_cache(maxsize=6)
def _right_z_kernel(mode, depth):
    """Convolve the second half of V from raw_right while preserving the history copy."""
    if mode not in ("right", "quartet", "quartet16"):
        raise ValueError("Unknown right convolution")
    return _make_z_kernel(store_cache=True, full_stage="right" if depth else None, right_mode=mode)


def _make_z_kernel(*, store_cache, raw_v=False, full_stage=None, right_mode=None):
    from sash.apple_affine import _header

    if right_mode:
        side = "depth" if full_stage else "original"
        name = f"prefill_full_z_{side}_{right_mode}"
        values = ["vprev", "vweight", "vlut"]
        body = _raw_right_body if right_mode == "right" else _quartet_body(right_mode == "quartet16")
        recurrence = "    " + body + "\n"
    elif raw_v:
        if store_cache:
            raise ValueError("Raw V is only valid for stage 1")
        name = "prefill_mixed_z_raw_left_v"
        values = ["vsrc", "vprev", "vweight", "vlut"]
        # Omit the alternative consumer entirely. It requires a materialized V.
        recurrence = _raw_split_body
    else:
        name = "prefill_mixed_z_cache" if store_cache else "prefill_mixed_z"
        values = ["v"]
        recurrence = """        if constexpr (STAGE && DENSE_Z) {
    """ + _split_body + """
        } else {
    """ + _paired_body + """
        }
"""
    if full_stage and not right_mode:
        name = f"prefill_full32_{full_stage}_direct"
    return mx.fast.metal_kernel(
        name=name,
        input_names=["x", "w", "q", "k"] + values + ["g", "beta", "initial"]
                    + (["state_left", "raw_left", "raw_right"] if store_cache else []),
        output_names=["y", "final", "z"] + (["history"] if store_cache else []), header=_header,
        source=("#define STORE_CACHE\n" if store_cache else "") + _z_coordinates + """
    uint gid = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint T = q_shape[1];
#ifdef STORE_CACHE
    // Each 32-row tile needs 16 projection groups. Keep all 64
    // recurrence groups. Extra groups copy the first 16 heads and
    // interleave the last three raw Q/K/V rows for the next convolution.
    // The recurrence writes the remaining 16 heads directly into final.
    constexpr uint compute_groups = 64 + ROW_TILES * 16;
    // Insert the copies after 128 projection and 64 recurrent groups.
    if (gid - 192u < 64u) {
        uint id = (gid - 192u) * 128 + thread_position_in_threadgroup.x;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            uint i = id + j * 8192;
            ((device uint4*)final)[i] = ((const device uint4*)state_left)[i];
        }
        if (id < 1536) {
            uint col = id % 512;
            uint origin = (T - 3) * 512 + id;
            // Each half has 128 Q, 128 K and 256 V vectors per row.
            uint dest = id / 512 * 1024 + col + min(col / 128, 2u) * 128;
            auto out = (device uint4*)history;
            out[dest] = ((const device uint4*)raw_left)[origin];
            out[dest + (col < 256 ? 128 : 256)] = ((const device uint4*)raw_right)[origin];
        }
        return;
    }
    if (gid >= 256u) gid -= 64u;
#endif
    // Stage 1 updates the first 16 heads while projecting the other 16.
    // Stage 2 updates the other 16 while projecting all of Z.
    constexpr uint first = STAGE == 2 ? 16 : 0;
    constexpr uint heads = STAGE ? 16 : 32;
    constexpr uint shift = STAGE ? 128 : 64;
    if constexpr (DENSE_Z || STAGE) {
#ifdef STORE_CACHE
        gid = gid < shift ? gid + compute_groups - shift : gid - shift;
#else
        gid = gid < shift ? gid + threadgroups_per_grid.x - shift : gid - shift;
#endif
    }
    constexpr uint nrec = STAGE ? 4 : 2;
    constexpr uint split = 16 * heads / nrec;
    if (gid < split && sg < nrec) {
        uint h = (gid * nrec + sg) / 16;
        uint group = (gid * nrec + sg) % 16;
""" + recurrence + """        return;
    }
    uint tile = gid * 4 + sg - min(gid + 1, split) * nrec;
""" + _z_product_source(full_stage),
    )


def _z_product_source(full_stage):
    return """    if constexpr (Z_START > 0) {
        T -= Z_START;
        if (tile >= 64 * ((T + 31) / 32)) return;
    }
    uint tr = tile % 4 + tile / 256 * 4, tc = tile / 4 % 64;
    // Only the optional BF16 weight layout specializes the row tile count.
    constexpr bool tiled = ROW_TILES != 0;
    uint full = T / 128;
    if constexpr (DENSE_Z || STAGE) {
        // Reuse each 64-row slice of the weight across token tiles.
        uint row_tiles = tiled ? ROW_TILES : (T + 31) / 32;
        tr = tile % row_tiles;
        tc = tile / row_tiles;
    } else if (tile >= full * 256) {
        uint tail = tile - full * 256;
        tr = 4 * full + tail / 64;
        tc = tail % 64;
    }
    // Only the original row-major QKV matrix needs a channel offset.
    uint wc = tc;
    if constexpr (STAGE == 1 && DENSE_Z && !tiled)
        wc += tc < 16 ? 16 : (tc < 32 ? 32 : 64);
    // A 32-row tile can straddle 48-row panels. Compute both bases once.
    // Clamp an unused second fragment to the last live one in either window.
    uint panel_start[2];
    if constexpr (uint(PANEL) == 3) {
        for (uint m=0; m<2; ++m) {
            uint f = min(2*tr + m, (T - 1u) / 16);
            panel_start[m] = (f/3)*768 + f%3;
        }
    }
    auto bp = (const device BF*)w + tc * 256 * 4 * 32 + lane;
    auto ap = (const device BF*)x;
    if constexpr (PANEL != 0 && uint(PANEL) != 3)
        ap += ((tr / 2) * 1024 + (tr % 2) * 2) * 32 + lane;
    Acc acc[2][4] = {};""" + (_full_z_k32 if full_stage else """
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 256; p += 2) {
        BF act[2][2], wt[2][4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 2; ++m) {
                if constexpr (uint(PANEL) == 3) {
                    uint slot = panel_start[m] + (p + j) * 3;
                    act[j][m] = ((const device BF*)x)[slot * 32 + lane];
                } else if constexpr (PANEL != 0) {
                    act[j][m] = ap[((p + j) * 4 + m) * 32];
                } else {
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        uint row = min(tr * 32 + m * 16 + h * 8 + r, T - 1);
                        auto a = *(const device bfloat4*)(x + (row + Z_START) * 4096 + (p + j) * 16 + c);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i) act[j][m][4 * h + i] = a[i];
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 4; ++n) {
                if constexpr (DENSE_Z && !tiled) {
                    #pragma clang loop unroll(full)
                    for (uint h = 0; h < 2; ++h) {
                        uint row = wc * 64 + n * 16 + h * 8 + r;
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
""") + """    #pragma clang loop unroll(full)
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
    """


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
        template=[("DENSE_Z", dense), ("Z_START", z_start), ("STAGE", 0), ("PANEL", False), ("ROW_TILES", 0)],
        grid=((512 + tiles) * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[v.shape, state.shape, (1, length - z_start, 32, 128)],
        output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
    )


def split_tail(src, other):
    """Restore full Q, K, V order only for the three convolution history rows."""
    left = mx.split(src[:, -3:], [1024, 2048], axis=-1)
    right = mx.split(other[:, -3:], [1024, 2048], axis=-1)
    return mx.concatenate([t for pair in zip(left, right, strict=True) for t in pair], axis=-1)


# Split the Z projection across both recurrent updates. The first update
# reads a 32-row input tile once for 64 QKV and 32 Z channels. The second
# computes the remaining 2,048 Z channels in parallel with the cache writes.
# With LUMINE_PACKED_PREFILL=1, set LUMINE_SPLIT_Z to 1 for direct
# reads, shared for staged weights, or k32 for a direct 32-deep tail.
# k32_front changes just the first projection. k32_both also uses the K32 tail.
# k32_right computes the right V convolution in the K32 tail when eligible.
# Both quartet modes share consecutive right V loads across four sibling lanes.
_right_modes = ("k32_right", "k32_quartet", "k32_quartet16")
_split_z = getenv("LUMINE_SPLIT_Z")


# Both projections share a 32-row activation across two 32-channel
# products. Each caller supplies its own weight tile pointer.
def _paired_product(weight_tile):
    return """
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto act = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto coeff = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    using A = metal::remove_addrspace_t<decltype(act)>;
    using B = metal::remove_addrspace_t<decltype(coeff)>;
    auto lo = op.get_destination_cooperative_tensor<A,B,float>();
    auto hi = op.get_destination_cooperative_tensor<A,B,float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        lo[i] = 0.0f;
        hi[i] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 128; ++step) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                BF a = ap[((2*step+d)*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) act[m*16+d*8+j] = a[j];
            }
        }
        #pragma clang loop unroll(full)
        for (uint pair = 0; pair < 2; ++pair) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2; ++n) {
                    BF b = """ + weight_tile + """[((2*step+d)*4+pair*2+n)*32];
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) coeff[d*16+n*8+j] = b[j];
                }
            }
            if (pair == 0) op.run(act, coeff, lo);
            else op.run(act, coeff, hi);
        }
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                uint i = m*16+n*8+j;
                acc[m][n][j] = lo[i];
                acc[m][n+2][j] = hi[i];
            }
        }
    }
"""


_tail_z_k32 = """
    static_assert(cols == 4, "direct Z tail");""" + _paired_product("wp")

_full_z_k32 = """
    static_assert(DENSE_Z && (STAGE == 1 || STAGE == 2) && uint(PANEL) == 1 && ROW_TILES == 28 && Z_START == 0, "active tiled projection only");""" + _paired_product("bp")


# Share a K32 activation tile across two 32-channel QKV products and one Z product.
_front_z_k32 = """
    static_assert(cols == 6, "direct QKV and Z front");
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, metal::execution_simdgroup> op;
    auto act = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto coeff = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    using A = metal::remove_addrspace_t<decltype(act)>;
    using B = metal::remove_addrspace_t<decltype(coeff)>;
    auto lo = op.get_destination_cooperative_tensor<A,B,float>();
    auto hi = op.get_destination_cooperative_tensor<A,B,float>();
    auto zz = op.get_destination_cooperative_tensor<A,B,float>();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 32; ++i) {
        lo[i] = 0.0f;
        hi[i] = 0.0f;
        zz[i] = 0.0f;
    }
    #pragma clang loop unroll(disable)
    for (uint step = 0; step < 128; ++step) {
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                BF a = ap[((2*step+d)*4+m)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) act[m*16+d*8+j] = a[j];
            }
        }
        #pragma clang loop unroll(full)
        for (uint pair = 0; pair < 2; ++pair) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 2; ++d) {
                #pragma clang loop unroll(full)
                for (uint n = 0; n < 2; ++n) {
                    BF b = wp[((2*step+d)*4+pair*2+n)*32];
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 8; ++j) coeff[d*16+n*8+j] = b[j];
                }
            }
            if (pair == 0) op.run(act, coeff, lo);
            else op.run(act, coeff, hi);
        }
        // The first Z half owns 32 channels per column, after both QKV products.
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 2; ++d) {
            #pragma clang loop unroll(full)
            for (uint n = 0; n < 2; ++n) {
                BF b = zp[((2*step+d)*4+n)*32];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) coeff[d*16+n*8+j] = b[j];
            }
        }
        op.run(act, coeff, zz);
    }
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                uint i = m*16+n*8+j;
                acc[m][n][j] = lo[i];
                acc[m][n+2][j] = hi[i];
                acc[m][n+4][j] = zz[i];
            }
        }
    }
"""


def _split_z_source(recurrence, *, k32=False, front_k32=False):
    return _z_coordinates + """
    uint gid = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint T = q_shape[1];
#ifdef STORE_CACHE
    if (gid - 128u < 64u) {
        uint id = (gid - 128u) * 128 + thread_position_in_threadgroup.x;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            uint i = id + j * 8192;
            ((device uint4*)final)[i] = ((const device uint4*)state_left)[i];
        }
        if (id < 1536) {
            uint col = id % 512;
            uint origin = (T - 3) * 512 + id;
            // Each half has 128 Q, 128 K and 256 V vectors per row.
            uint dest = id / 512 * 1024 + col + min(col / 128, 2u) * 128;
            auto out = (device uint4*)history;
            out[dest] = ((const device uint4*)raw_left)[origin];
            out[dest + (col < 256 ? 128 : 256)] = ((const device uint4*)raw_right)[origin];
        }
        return;
    }
    if (gid >= 192u) gid -= 64u;
    // Compact 352 groups to 288 after removing 64 cache groups.
    gid = gid < 128u ? gid + 160u : gid - 128u;
    constexpr uint first = 16, heads = 16, cols = 4;
#else
    gid = gid < 128u ? gid + 384u : gid - 128u;
    constexpr uint first = 0, heads = 16, cols = 6;
#endif
    if (gid < 64u) {
        uint h = (gid * 4 + sg) / 16;
        uint group = (gid * 4 + sg) % 16;
    """ + recurrence + """
        return;
    }
    // Each 64-row activation tile holds four 16-row fragments per step.
    uint tile = (gid - 64u) * 4u + sg;
    uint tr = tile % 28u, tc = tile / 28u;
    auto ap = (const device BF*)x + (tr / 2 * 1024 + tr % 2 * 2) * 32 + lane;
#ifdef STORE_CACHE
    auto wp = (const device BF*)w + (tc + 32) * 1024 * 32 + lane;
#else
    auto wp = (const device BF*)w + tc * 1024 * 32 + lane;
    auto zp = (const device BF*)second + (tc / 2 * 1024 + tc % 2 * 2) * 32 + lane;
#endif
    Acc acc[2][cols] = {};
#ifdef SHARE_Z_WEIGHTS
    // Each threadgroup covers four consecutive row tiles. Since 28 is a
    // multiple of four, all SIMD groups consume the same weight column.
    // Alternate buffers so the next barrier also retires the previous read.
    constexpr uint batch = 2;
    threadgroup BF tiles[2][batch][cols][32];
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 256; p += batch) {
        uint slot = (p / batch) & 1u;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < batch; ++d)
            tiles[slot][d][sg][lane] = wp[((p + d) * 4 + sg) * 32];
#ifndef STORE_CACHE
        // Distribute the two extra Z columns over both depth fragments.
        uint depth = sg / 2;
        uint zcol = sg % 2;
        tiles[slot][depth][4 + zcol][lane] = zp[((p + depth) * 4 + zcol) * 32];
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < batch; ++d) {
            BF a[2], b[cols];
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 2; ++m)
                a[m] = ap[((p + d) * 4 + m) * 32];
            #pragma clang loop unroll(full)
            for (uint n = 0; n < cols; ++n)
                b[n] = tiles[slot][d][n][lane];
            #pragma clang loop unroll(full)
            for (uint n = 0; n < cols; n += 2) {
                #pragma clang loop unroll(full)
                for (uint m = 0; m < 2; ++m)
                    accumulate(acc[m][n], acc[m][n+1], a[m], b[n], b[n+1]);
            }
        }
    }
#else""" + (_front_z_k32 if front_k32 else _tail_z_k32 if k32 else """
    #pragma clang loop unroll(disable)
    for (uint p = 0; p < 256; ++p) {
        BF a[2], b[cols];
        #pragma clang loop unroll(full)
        for (uint m = 0; m < 2; ++m)
            a[m] = ap[(p * 4 + m) * 32];
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 4; ++n)
            b[n] = wp[(p * 4 + n) * 32];
#ifndef STORE_CACHE
        #pragma clang loop unroll(full)
        for (uint n = 0; n < 2; ++n)
            b[n+4] = zp[(p * 4 + n) * 32];
#endif
        #pragma clang loop unroll(full)
        for (uint n = 0; n < cols; n += 2) {
            #pragma clang loop unroll(full)
            for (uint m = 0; m < 2; ++m)
                accumulate(acc[m][n], acc[m][n+1], a[m], b[n], b[n+1]);
        }
    }
""") + """#endif
    #pragma clang loop unroll(full)
    for (uint m = 0; m < 2; ++m) {
        #pragma clang loop unroll(full)
        for (uint n = 0; n < cols; ++n) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                uint row = tr * 32 + m * 16 + i * 8 + r;
                if (row >= T) continue;
                bfloat4 word;
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    word[j] = bfloat(acc[m][n][i*4+j]);
#ifdef STORE_CACHE
                *(device bfloat4*)(z + row*2048 + tc*64 + n*16 + c) = word;
#else
                if (n < 4) {
                    *(device bfloat4*)(other + row*4096 + tc*64 + n*16 + c) = word;
                } else {
                    *(device bfloat4*)(z + row*2048 + tc*32 + (n-4)*16 + c) = word;
                }
#endif
            }
        }
    }
"""


@lru_cache(maxsize=4)
def _coupled_projection(shared=False, *, raw_v=False):
    name = "prefill_shared_z_front" if shared else "prefill_split_z_front"
    return _front_kernel(name, raw_v, shared=shared)


@lru_cache(maxsize=2)
def _coupled_projection_k32(*, raw_v=False):
    return _front_kernel("prefill_k32_z_front", raw_v, front_k32=True)


def _front_kernel(name, raw_v, *, shared=False, front_k32=False):
    from sash.apple_affine import _header

    values = ["vsrc", "vprev", "vweight", "vlut"] if raw_v else ["v"]
    source = _split_z_source(_raw_split_body if raw_v else _split_body, front_k32=front_k32)
    return mx.fast.metal_kernel(
        name=name + "_raw_v" if raw_v else name,
        input_names=["x", "w", "second", "q", "k", *values, "g", "beta", "initial"],
        output_names=["y", "final", "other", "z"], header=_header,
        source=("#define SHARE_Z_WEIGHTS\n" if shared else "") + source,
    )


@lru_cache(maxsize=6)
def _finish_recurrence(mode):
    from sash.apple_affine import _header

    shared = mode == "shared"
    right = mode in _right_modes
    values = ["vprev", "vweight", "vlut"] if right else ["v"]
    body = _raw_right_body if right else _split_body
    if mode in ("k32_quartet", "k32_quartet16"):
        body = _quartet_body(mode == "k32_quartet16")
    source = _split_z_source(body, k32=right or mode == "k32")
    name = "split" if mode == "1" else mode
    return mx.fast.metal_kernel(
        name=f"prefill_{name}_z_tail",
        input_names=["x", "w", "q", "k", *values, "g", "beta", "initial",
                     "state_left", "raw_left", "raw_right"],
        output_names=["y", "final", "history", "z"], header=_header,
        source="#define STORE_CACHE\n" + ("#define SHARE_Z_WEIGHTS\n" if shared else "") + source,
    )


_CONTROL_WIDTH = {"ctrl16": 16, "ctrl32": 32, "packet": 16}
_JOINT_MODES = {"1": "single", "pair": "pair", "shared": "shared",
                "span16": "span16", "packed16": "packed16", "xor16": "xor16",
                **{layout: layout for layout in (*_HEAD_ORDER, *_CONTROL_WIDTH)}}
_JOINT = _JOINT_MODES.get(getenv("LUMINE_GDN_JOINT"))


_shared_slots = """
    threadgroup bfloat4 shared_query[256];
    threadgroup bfloat4 shared_key[256];
"""

_shared_load = """
        if ((t & 7u) == 0u) {
            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tid = thread_position_in_threadgroup.x;
            const uint src = min(t + (tid >> 5), T - 1u) * 512u + (h / 2u) * 32u + (tid & 31u);
            shared_key[tid] = ((const device bfloat4*)k)[src];
            shared_query[tid] = ((const device bfloat4*)q)[src];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
"""

# Address a window by SIMD group and lane to keep each word paired
# with its reader even if thread positions are assigned differently.
# Each SIMD group reads 32 four-element words per row. The paired heads
# consume the same data. Clamp the last load when row 895 is padding.
_packed_slots = """
    threadgroup uint4 packed_qk[512];
"""


# Each SIMD group computes two consecutive Q/K rows from five input
# rows. All lanes participate in each norm, including the final padded
# row. Finish the private calculations before retiring the previous tile.
_packet_load = """            const uint t0 = t + 2u * sg;
            auto xq = reinterpret_cast<const device bfloat4*>(raw);
            auto hq = reinterpret_cast<const device bfloat4*>(vprev);
            auto wq = reinterpret_cast<const device bfloat4*>(vweight);
            bfloat4 packet[2][2];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const uint col = (h >> 1) * 32u + lane + 512u * j;
                bfloat4 input[5];
                float4 wt[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    wt[i] = float4(wq[i * 2048u + col]);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 5; ++i) {
                    const uint tx = t0 + i;
                    input[i] = tx < 3u ? hq[tx * 2048u + col]
                                       : xq[min(tx - 3u, T - 1u) * 2048u + col];
                }
                #pragma clang loop unroll(full)
                for (uint dt = 0; dt < 2; ++dt) {
                    bfloat4 y;
                    float4 acc = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        acc += float4(input[dt + i]) * wt[i];
                    float sum = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        y[i] = vlut[as_type<ushort>(bfloat(acc[i]))];
                        sum += float(y[i]) * float(y[i]);
                    }
                    {
                        float rstd = metal::precise::rsqrt(simd_sum(sum) / 128.0f + 1.e-6f / 128.0f);
                        bfloat scale = j ? bfloat(0.08838834764831845f) : bfloat(1.0f/128.0f);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i)
                            y[i] = bfloat(float(y[i]) * rstd) * scale;
                    }
                    packet[dt][j] = y;
                }
            }
            const uint slot = 64u * sg + lane;
            const uint4 word0 = uint4(as_type<uint2>(packet[0][1]), as_type<uint2>(packet[0][0]));
            const uint4 word1 = uint4(as_type<uint2>(packet[1][1]), as_type<uint2>(packet[1][0]));
            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            packed_qk[slot] = word0;
            packed_qk[slot + 32u] = t0 + 1u < T ? word1 : word0;"""


def _window_copy(mode):
    word = "(ch * 2u + ((lane >> 2) & 1u))" if mode == "xor16" else "lane"
    address = f"at * 512u + (h >> 1) * 32u + {word}"
    if mode in _HEAD_ORDER:
        address = "((h >> 1) * T + at) * 32u + lane"
    if mode in _PAIRED_QK:
        write = "                packed_qk[dst] = ((const device uint4*)pairs)[src];"
    elif mode == "span16":
        write = """                shared_key[dst] = ((const device bfloat4*)k)[src];
                shared_query[dst] = ((const device bfloat4*)q)[src];"""
    else:
        write = """                const uint2 key_word = as_type<uint2>(((const device bfloat4*)k)[src]);
                const uint2 query_word = as_type<uint2>(((const device bfloat4*)q)[src]);
                packed_qk[dst] = uint4(key_word, query_word);"""
    return f"""            if (t) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tid = sg * 32u + lane;
            #pragma clang loop unroll(full)
            for (uint copy = 0; copy < 2; ++copy) {{
                const uint dst = tid + 256u*copy;
                const uint at = min(t + (dst >> 5), T - 1u);
                const uint src = {address};
{write}
            }}"""


def _window_load(mode, width=None, *, packet=False):
    # Each sender keeps one gate and beta pair until the next refill. The
    # larger window reuses the same registers across two QK tiles.
    refill = ""
    if width:
        owner = "lane < 16u" if width == 16 else "(t & 31u) == 0u"
        refill = f"""
            if ({owner} && t + lane < T)
                ctrl_reg = ((const device float2*)control)[(first + h) * T + t + lane];"""
    return f"""
        if ((t & 15u) == 0u) {{{refill}
{_packet_load if packet else _window_copy(mode)}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
"""


def _packed_read(mode):
    # Flipping lane bit two leaves the channel unchanged. The pair
    # loads opposite words, then restores the same order in both lanes.
    if mode == "xor16":
        gather = """        const uint4 peer_pair = simd_shuffle_xor(own_pair, ushort(4));
        const uint4 first_pair = (lane & 4u) ? peer_pair : own_pair;
        const uint4 last_pair = (lane & 4u) ? own_pair : peer_pair;"""
    else:
        gather = """        const uint4 first_pair = simd_shuffle(own_pair, ushort(ch * 2u));
        const uint4 last_pair = simd_shuffle(own_pair, ushort(ch * 2u + 1u));"""
    return f"""        bfloat4 kk[2], qq[2];
        const uint4 own_pair = packed_qk[(t & 15u) * 32u + lane];
{gather}
        kk[0] = as_type<bfloat4>(uint2(first_pair.xy));
        kk[1] = as_type<bfloat4>(uint2(last_pair.xy));
        qq[0] = as_type<bfloat4>(uint2(first_pair.zw));
        qq[1] = as_type<bfloat4>(uint2(last_pair.zw));"""


def _joint_body(mode, width=None, *, packet=False):
    """Read canonical QKV. Keep both recurrent outputs in their existing layout."""
    # The full projection has all V channels after the 2,048 Q and 2,048 K channels.
    code = (_quartet_body(True)
            .replace("8192u + 6144u + row", "8192u + 4096u + row")
            .replace("raw_right[tv * 4096u + 2048u + row]", "raw[tv * 8192u + 4096u + row]")
            .replace("uint addr = t * (128 * heads) + row;", "uint addr = t * 2048u + (row & 2047u);")
            .replace("if (ch < 4) y[addr]", "if (ch < 4) (h < 16u ? y0 : y1)[addr]"))
    # The state is complete here. Each lane writes its own rows directly.
    prefix, store = code.split("#ifdef STORE_CACHE")
    code = prefix + store.split("#else\n")[1].replace("#endif\n", "")
    if mode in ("single", "pair"):
        return code
    load = _shared_load if mode == "shared" else _window_load(mode, width, packet=packet)
    group = "        if ((t & 3u) == 0u)"
    code = code.replace(group, load + group)
    offset = "uint off = t * (8 * heads) + key;"
    if width:
        loop = "    #pragma clang loop unroll(disable)\n    for (uint t = 0; t < T; ++t) {"
        code = code.replace(loop, "    float2 ctrl_reg = float2(0.0f);\n" + loop)
        code = code.replace("float gate = g[t * 32 + first + h];",
                            f"const ushort ctrl_src = ushort(t & {width - 1}u);\n"
                            "        float gate = simd_shuffle(ctrl_reg.x, ctrl_src);")
        code = code.replace("float(beta[t * 32 + first + h])", "simd_shuffle(ctrl_reg.y, ctrl_src)")
    elif mode == "decay":
        code = code.replace("float gate = g[t * 32 + first + h];",
                            "float2 controls = ((const device float2*)control)[(first + h) * T + t];\n"
                            "        float gate = controls.x;")
        code = code.replace("float(beta[t * 32 + first + h])", "controls.y")
    if mode in ("packed16", "xor16", *_HEAD_ORDER):
        read = ("        auto kk = (const device bfloat4*)k + 2 * off;\n"
                "        auto qq = (const device bfloat4*)q + 2 * off;")
        return code.replace(f"        {offset}\n", "").replace(read, _packed_read(mode))
    mask = 7 if mode == "shared" else 15
    return (code.replace(offset, f"uint off = (t & {mask}u) * 16u + ch;")
            .replace("(const device bfloat4*)k + 2 * off", "shared_key + 2 * off")
            .replace("(const device bfloat4*)q + 2 * off", "shared_query + 2 * off"))


@lru_cache(maxsize=24)
def _joint_z_kernel(mode, depth):
    """Update all 32 heads, save three full history rows and project Z."""
    from sash.apple_affine import _header

    if mode not in _JOINT_MODES.values():
        raise ValueError("Invalid joint recurrence schedule")
    schedule = mode
    packet = mode == "packet"
    width = _CONTROL_WIDTH.get(mode)
    if width:
        mode = "decay"
    # A pair of consecutive value heads uses the same Q and K. Assign four
    # SIMD groups per head to each block, with eight groups for a pair.
    simds = 4 if mode == "single" else 8
    head = "gid >> 2" if simds == 4 else "((gid >> 2) << 1) + (sg >> 2)"
    window = mode in ("span16", "packed16", "xor16", *_HEAD_ORDER)
    name = "prefill_window" if window else "prefill_full_heads"
    side = "depth" if depth else "original"
    start = _z_coordinates.lstrip("\n") + """
    uint gid = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;
    uint T = q_shape[1];
"""
    qk = ["q", "k"]
    gates = ["g", "beta"]
    if mode in _HEAD_ORDER:
        name = "local_recurrence"
        if packet:
            qk = []
        elif mode in _PAIRED_QK:
            qk = ["pairs"]
        if mode == "decay":
            gates = ["control"]
        start = start.replace("q_shape[1]", "raw_shape[1]" if packet else f"{qk[0]}_shape[2]")
    if mode == "shared":
        start += _shared_slots
    elif mode == "span16":
        start += _shared_slots.replace("[256]", "[512]")
    elif window:
        start += _packed_slots
    return mx.fast.metal_kernel(
        name=f"{name}_{side}_{schedule}",
        input_names=["x", "w", *qk, "vprev", "vweight", "vlut", *gates, "initial", "raw"],
        output_names=["y0", "y1", "final", "z", "history"], header=_header,
        source=start + f"""
    constexpr uint first = 0;
    constexpr uint heads = 32;
    constexpr uint nrec = {512 // simds};
    constexpr uint copies = {48 // simds};
    if (gid < nrec) {{
        uint h = {head};
        uint group = (gid & 3u) * 4u + (sg & 3u);
    """ + _joint_body(mode, width, packet=packet) + f"""
        return;
    }}
    if (gid < nrec + copies) {{
        uint tid = (gid - nrec) * {simds * 32} + thread_position_in_threadgroup.x;
        auto src = (const device uint4*)raw + (T - 3u) * 1024u;
        auto dst = (device uint4*)history;
        dst[tid] = src[tid];
        dst[tid + 1536u] = src[tid + 1536u];
        return;
    }}
    uint tile = (gid - nrec - copies) * {simds} + sg;
""" + _z_product_source(depth),
    )


def _joint_operands(gdn, x, panel, prev, weight, lut):
    from sash.apple_dense import dense_gdn_qkv

    if _JOINT == "packet":
        raw, control = dense_gdn_qkv(gdn, x, panel, activate=True, joint=True, packet=True)
        return raw, [], [control]

    length = x.shape[1]
    raw, beta, g = dense_gdn_qkv(gdn, x, panel, activate=True, joint=True)
    layout = _JOINT if _JOINT in _HEAD_ORDER else None
    if _JOINT in _CONTROL_WIDTH:
        layout = "decay"
    controls = [g, beta]
    inputs = [prev, raw, weight, lut]
    shapes = [(1, length, 16, 128)] * 2
    types = [mx.bfloat16] * 2
    if layout == "head":
        shapes = [(1, 16, length, 128)] * 2
    if layout in _PAIRED_QK:
        # Each vector contains four K channels followed by four Q channels.
        shapes = [(1, 16, length, 32, 2, 4)]
        types = [mx.bfloat16]
    if layout == "decay":
        inputs.extend(controls)
        shapes.append((1, 32, length, 2))
        types.append(mx.float32)
    qk = _left_qk_kernel(full=True, layout=layout)(
        inputs=inputs,
        template=[("FIRST", 0), ("H", 32), ("D", 4)],
        grid=(114688, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=shapes, output_dtypes=types,
    )
    if layout == "decay":
        qk, controls = qk[:1], qk[1:]
    return raw, qk, controls


def _joint_update(gdn, x, panel, initial, prev, lut):
    """Return None before any dispatch if a full active projection is unavailable."""
    from sash.apple_affine import _dense
    from sash.apple_dense import _panel_threads

    length = x.shape[1]
    if (length not in (895, 896) or _panel_threads(length, 64) != 64 or getattr(gdn, "training", True)
            or panel.shape != (14, 256, 4, 32, 8) or x.shape != (1, length, 4096)
            or x.dtype != mx.bfloat16 or panel.dtype != mx.bfloat16
            or gdn.A_log.shape != (32,) or gdn.dt_bias.shape != (32,)
            or not _dense(gdn.in_proj_a, 4096, 32) or not _dense(gdn.in_proj_b, 4096, 32)
            or lut.shape != (65536,) or lut.dtype != mx.bfloat16
            or gdn.conv1d.weight.shape != (8192, 4, 1) or gdn.conv1d.weight.dtype != mx.bfloat16
            or (prev is not None and (prev.shape != (1, 3, 8192) or prev.dtype != mx.bfloat16))
            or (initial is not None and (initial.shape != (1, 32, 128, 128) or initial.dtype != mx.float32))):
        return None
    for proj, channels in ((gdn.in_proj_qkv, 8192), (gdn.in_proj_z, 4096)):
        tiles = vars(proj).get("_mixed_prefill_tiles")
        if (not _dense(proj, 4096, channels) or not isinstance(tiles, tuple) or len(tiles) != 2
                or tiles[0] is not proj.weight or tiles[1].shape != (4096, 4096)
                or tiles[1].dtype != mx.bfloat16):
            return None
    weight = _conv_weight(gdn)
    if weight.shape != (4, 8192) or weight.dtype != mx.bfloat16:
        return None
    if initial is None:
        initial = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    if prev is None:
        prev = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
    raw, qk, controls = _joint_operands(gdn, x, panel, prev, weight, lut)
    # 512 recurrent groups, 48 history groups and 28 * 64 Z groups.
    y0, y1, state, z, tail = _joint_z_kernel(_JOINT, _FULL_K32)(
        inputs=[panel, gdn.in_proj_z._mixed_prefill_tiles[1], *qk, prev, weight, lut, *controls, initial, raw],
        template=[("DENSE_Z", True), ("Z_START", 0), ("STAGE", 2), ("PANEL", True), ("ROW_TILES", 28)],
        grid=(75264, 1, 1), threadgroup=(128 if _JOINT == "single" else 256, 1, 1),
        output_shapes=[(1, length, 16, 128)] * 2 + [(1, 32, 128, 128), x.shape, (1, 3, 8192)],
        output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32, mx.bfloat16, mx.bfloat16],
    )
    return (y0, y1), state, z.reshape(1, length, 32, 128), tail


def split_update(gdn, x, panel, initial, prev, lut, gates=None, image=None):
    """Project QKV in two independent head groups and overlap both updates."""
    length = x.shape[1]
    dense = panel is not None
    saved = image.previous if image is not None else None
    if dense and saved is not None:
        raise ValueError("A full input panel cannot be combined with a retained image prefix")
    start = 880 if saved is not None else 0
    packed = activate = False
    if dense:
        from sash.apple_dense import _gdn_image_panel, dense_gdn_qkv

        packed = _gdn_image_panel(length, panel)
        if not packed and (895 <= length <= 912 or 1791 <= length <= 1808):
            raise ValueError("Unexpected split image panel shape")
        activate = packed and gdn.A_log.dtype == gdn.dt_bias.dtype == mx.bfloat16
        if _JOINT and activate and image is None and not _split_z and not _RAW_LEFT_V and not _RIGHT_V:
            result = _joint_update(gdn, x, panel, initial, prev, lut)
            if result is not None:
                return result
        if activate and length <= 912 and image is not None and getattr(image, "front", None) is not None:
            src, beta, g = image.front
            image.front = None
        elif activate:
            src, beta, g = dense_gdn_qkv(gdn, x, panel, half=True, activate=True)
            # Submit the fresh image projection while building the rest of the graph.
            if length <= 912 and image is not None and image.current is not None:
                mx.async_eval(src, beta, g)
        else:
            src, b, a = dense_gdn_qkv(gdn, x, panel, half=True)
    else:
        from sash.apple_affine import first_qkv

        src = first_qkv(gdn.in_proj_qkv, x[:, start:] if start else x)
        b, a = gdn._project_gates(x) if gates is None else gates
    if not activate:
        g, beta = _compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
    if initial is None:
        initial = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    if prev is None:
        prev = mx.zeros((1, 3, 8192), dtype=mx.bfloat16)
    weight = _conv_weight(gdn)
    # The mixed kernel rotates 128 threadgroups. Even a short suffix
    # must launch at least that many, including the 64 recurrence groups.
    groups = (length - start + 31) // 32
    tiles = max(256, 64 * groups)

    panel_layout = 3 if packed and panel.shape[2] == 3 else packed

    # Only full, freshly projected panels can replace a materialized V.
    raw_tile = None
    request_full = (_FULL_K32 or _RIGHT_V) and not _split_z
    if ((_RAW_LEFT_V or _split_z in _right_modes or request_full)
            and dense and packed and activate and image is None and not start
            and length in (895, 896) and groups == 28 and panel.shape == (14, 256, 4, 32, 8)
            and src.shape == x.shape == (1, length, 4096)
            and type(gdn.in_proj_qkv) is nn.Linear and "bias" not in gdn.in_proj_qkv
            and isinstance(tile := vars(gdn.in_proj_qkv).get("_mixed_prefill_tiles"), tuple)
            and len(tile) == 2 and tile[0] is gdn.in_proj_qkv.weight
            and tile[1].shape == (4096, 4096) and tile[0].shape == (8192, 4096)
            and prev.shape == (1, 3, 8192) and weight.shape == (4, 8192)
            and lut.shape == (65536,) and initial.shape == (1, 32, 128, 128)
            and g.shape == beta.shape == (1, length, 32)
            and initial.dtype == g.dtype == mx.float32
            and src.dtype == prev.dtype == weight.dtype == lut.dtype == mx.bfloat16
            and panel.dtype == tile[1].dtype == tile[0].dtype == x.dtype == beta.dtype == mx.bfloat16):
        raw_tile = tile[1]
    raw_left = raw_tile if _RAW_LEFT_V else None

    # Require both cached tiles to match the current weights before changing
    # either projection. Retained images and partial panels keep their kernels.
    full_right = None
    if request_full and raw_tile is not None:
        proj = gdn.in_proj_z
        right = vars(proj).get("_mixed_prefill_tiles")
        if (type(proj) is nn.Linear and "bias" not in proj
                and isinstance(right, tuple) and len(right) == 2 and right[0] is proj.weight
                and right[0].shape == right[1].shape == (4096, 4096)
                and right[0].dtype == right[1].dtype == mx.bfloat16):
            full_right = right[1]

    def half_qk(rows, first):
        return _left_qk_kernel()(
            inputs=[prev, rows, weight, lut],
            template=[("FIRST", first), ("H", 16), ("D", 4)],
            grid=(((length + 3) // 4) * 8 * 32, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(1, length, 8, 128)] * 2,
            output_dtypes=[mx.bfloat16] * 2,
        )

    if (_split_z in ("1", "shared", "k32", "k32_front", "k32_both", *_right_modes)
            and dense and activate and image is None and not start
            and packed and panel_layout == 1
            and length in (895, 896) and panel.shape == (14, 256, 4, 32, 8)
            and src.shape == (1, length, 4096) and src.dtype == panel.dtype == mx.bfloat16):
        a = vars(gdn.in_proj_qkv).get("_mixed_prefill_tiles")
        b = vars(gdn.in_proj_z).get("_mixed_prefill_tiles")
        if (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) == 2
                and a[0] is gdn.in_proj_qkv.weight and b[0] is gdn.in_proj_z.weight
                and a[1].shape == b[1].shape == (4096, 4096)
                and a[1].dtype == b[1].dtype == mx.bfloat16):
            shared = _split_z == "shared"
            eligible = (raw_tile is not None and type(gdn.in_proj_z) is nn.Linear
                        and "bias" not in gdn.in_proj_z
                        and b[0].shape == (4096, 4096) and b[0].dtype == mx.bfloat16)
            inline = eligible and _RAW_LEFT_V
            if inline:
                q, k = half_qk(src, 0)
                values = [src, prev, weight, lut]
            else:
                q, k, v = _conv_heads(prev, src, weight, lut, 0, 16)
                values = [v]
            half = (1, length, 16, 128)
            if _split_z in ("k32_front", "k32_both"):
                front = _coupled_projection_k32(raw_v=inline)
                tail_mode = "1" if _split_z == "k32_front" else "k32"
            else:
                front = _coupled_projection(shared, raw_v=inline)
                tail_mode = _split_z
            y0, f0, other, z0 = front(
                inputs=[panel, a[1], b[1], q, k, *values, g, beta, initial], template=[],
                grid=(65536, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[half, (1, 16, 128, 128), src.shape, half],
                output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16, mx.bfloat16],
            )
            if (tail_mode in _right_modes and eligible
                    and other.shape == src.shape and other.dtype == mx.bfloat16):
                q, k = half_qk(other, 16)
                values = [prev, weight, lut]
            else:
                if tail_mode in _right_modes:
                    tail_mode = "k32"
                q, k, v = _conv_heads(prev, other, weight, lut, 16, 16)
                values = [v]
            y1, final, tail, z1 = _finish_recurrence(tail_mode)(
                inputs=[panel, b[1], q, k, *values, g, beta, initial, f0, src, other], template=[],
                grid=(45056, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[half, (1, 32, 128, 128), (1, 3, 8192), half],
                output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16, mx.bfloat16],
            )
            return (y0, y1), final, (z0, z1), tail

    def stage(which, rows, projection, left_state=None):
        if start:
            rows = mx.concatenate((saved[which - 1], rows), axis=1)
        if raw_left is not None and which == 1:
            q, k = half_qk(src, 0)
            kernel = _full_z_kernel("inline") if _FULL_K32 and full_right is not None else _raw_left_z_kernel()
            return kernel(
                inputs=[panel, raw_left, q, k, rows, prev, weight, lut, g, beta, initial],
                template=[("DENSE_Z", True), ("Z_START", 0), ("STAGE", 1),
                          ("PANEL", panel_layout), ("ROW_TILES", groups)],
                grid=((256 + tiles) * 32, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(1, length, 16, 128), (1, 16, 128, 128), src.shape],
                output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
            )
        inline = (which == 2 and _RIGHT_V and full_right is not None
                  and rows.shape == src.shape and rows.dtype == src.dtype)
        if inline:
            q, k = half_qk(rows, 16)
            row_tiles, coeff = groups, full_right
        else:
            q, k, v = _conv_heads(prev, rows, weight, lut, (which - 1) * 16, 16)
            coeff = projection.weight if dense else _packed_z(projection)
            row_tiles = 0
            if packed:
                tiled = vars(projection).get("_mixed_prefill_tiles")
                if tiled is not None:
                    if tiled[0] is coeff:
                        row_tiles, coeff = groups, tiled[1]
                    else:
                        del projection._mixed_prefill_tiles
        # Keep the separate state and history path for retained images,
        # non-tiled weights, system prompts and full two-image windows.
        if (which == 2 and row_tiles and activate and image is None
                and 895 <= length <= 912
                and src.shape == rows.shape == (1, length, 4096)
                and src.dtype == rows.dtype == mx.bfloat16):
            if inline:
                kernel = _right_z_kernel(_RIGHT_V, _FULL_K32)
                values = [prev, weight, lut]
            else:
                kernel = (_full_z_kernel("right") if _FULL_K32 and full_right is not None and coeff is full_right
                          else _cached_z_kernel())
                values = [v]
            return kernel(
                inputs=[panel, coeff, q, k, *values, g, beta, initial, left_state, src, rows],
                template=[("DENSE_Z", True), ("Z_START", 0), ("STAGE", 2),
                          ("PANEL", panel_layout), ("ROW_TILES", row_tiles)],
                grid=((256 + tiles) * 32 + 64 * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(1, length, 16, 128), (1, 32, 128, 128), src.shape, (1, 3, 8192)],
                output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16, mx.bfloat16],
            )
        if _FULL_K32 and full_right is not None and which == 1 and coeff is raw_tile:
            kernel = _full_z_kernel("left")
        else:
            kernel = _paired_z_kernel()
        return kernel(
            inputs=[panel if packed else x, coeff,
                    q, k, v, g, beta, initial],
            template=[("DENSE_Z", dense), ("Z_START", start), ("STAGE", which),
                      ("PANEL", panel_layout), ("ROW_TILES", row_tiles)],
            grid=((256 + tiles) * 32, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[v.shape, (1, 16, 128, 128), src.shape],
            output_dtypes=[mx.bfloat16, mx.float32, mx.bfloat16],
        )

    y0, f0, other = stage(1, src, gdn.in_proj_qkv)
    second = stage(2, other, gdn.in_proj_z, f0)
    if len(second) == 4:
        y1, final, z, tail = second
        return (y0, y1), final, z.reshape(1, length, 32, 128), tail
    y1, f1, z = second
    if image is not None and image.current is not None:
        offset = image.offset - start
        projections = (x, src, other, z.reshape(1, length, 32, 128)) if dense else (src, other, z)
        values = tuple(t[:, offset:offset + 880] for t in projections)
        image.current.projected = image.current.features, image.weights, values
    if start:
        z = mx.concatenate((saved[2], z), axis=1)
    tail = split_tail(src, other)
    final = mx.concatenate((f0, f1), axis=1)
    # Submit the three-row history with its layer. Otherwise its slices
    # retain both full QKV halves until the final cache evaluation.
    if dense and image is None:
        z = mx.depends([z], [tail, final])[0]
    return (y0, y1), final, z.reshape(1, length, 32, 128), tail
