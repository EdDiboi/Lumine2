"""Predict a verifier block while computing the forced Instant marker on M5.

Keep marker and verifier accumulation orders distinct for each weight layout.
The marker updates the real cache. The prediction owns a private branch
which is discarded unless the sampler requests this exact verifier block.
"""
from dataclasses import dataclass

import mlx.core as mx
from mlx_vlm.models.cache import ArraysCache, KVCache
from mlx_vlm.models.qwen3_5 import language as qwen

from sash.apple_gdn import silu_table
from sash.apple_replay import Speculation, _linear_attention
from sash.apple_sdpa import attention


@dataclass
class _Prediction:
    block: list[int]
    hidden: mx.array
    cache: list
    record: Speculation


_project = mx.fast.metal_kernel(
    name="lumine_marker_and_draft", input_names=["marker", "draft", "weight"],
    output_names=["single", "rows"], compile_options={"math_mode": "safe"},
    source=r"""
    constexpr uint R = 4;
    uint col = thread_position_in_grid.x / 16;
    uint lane = thread_index_in_simdgroup % 16;
    uint row = thread_position_in_grid.y * R;
    auto w = (const device bfloat4*)weight + col*(K/4) + lane;
    auto m = (const device bfloat4*)marker + lane;
    auto d = (const device bfloat4*)draft + lane;
    float sums[R] = {};
    float even = 0.f, odd = 0.f;
    #pragma clang loop unroll(disable)
    for (uint p=0; p<K/4; p+=128) {
        float4 tape[8];
        #pragma clang loop unroll(full)
        for (uint j=0; j<8; ++j)
            tape[j] = float4(w[p+16*j]);
        if (row==0) {
            // Recreate lanes i and i+16 of MLX's single-row GEMV.
            #pragma clang loop unroll(full)
            for (uint j=0; j<8; j+=2) {
                float4 a = float4(m[p+16*j]), b = float4(m[p+16*(j+1)]);
                #pragma clang loop unroll(full)
                for (uint c=0; c<4; ++c) {
                    even += a[c]*tape[j][c];
                    odd += b[c]*tape[j+1][c];
                }
            }
        }
        // Keep the separate eight-dot subtotals of the wide GEMV.
        #pragma clang loop unroll(full)
        for (uint h=0; h<R; ++h) {
            float subtotal = 0.f;
            uint off = min(row+h, uint(draft_shape[1]-1))*(K/4) + p;
            #pragma clang loop unroll(full)
            for (uint j=0; j<8; ++j)
                subtotal += dot(tape[j], float4(d[off+16*j]));
            sums[h] += subtotal;
        }
    }
    if (row==0) {
        float s = even + odd;
        #pragma clang loop unroll(full)
        for (ushort off=8; off>0; off/=2)
            s += simd_shuffle_down(s, off);
        if (lane==0) single[col] = bfloat(s);
    }
    #pragma clang loop unroll(full)
    for (uint h=0; h<R; ++h) {
        float s = sums[h];
        #pragma clang loop unroll(full)
        for (ushort off=8; off>0; off/=2)
            s += simd_shuffle_down(s, off);
        if (lane==0 && row+h<draft_shape[1])
            rows[(row+h)*N+col] = bfloat(s);
    }
""")


def _pair(proj, m, d, *, compact=False):
    if proj.weight.dtype == mx.uint32:
        from sash.apple_joint_affine import pair

        return pair(proj, m, d)
    n, k = proj.weight.shape
    length = d.shape[1]
    if (m.dtype != mx.bfloat16 or d.dtype != mx.bfloat16 or proj.weight.dtype != mx.bfloat16
            or m.shape != (1, 1, k) or d.shape != (1, length, k) or not 9 <= length <= 17
            or k not in (4096, 12288) or n not in (1024, 4096, 8192, 12288) or "bias" in proj):
        return proj(m), proj(d)
    packed = None
    if compact:
        # Recheck the layout before caching a replacement weight.
        cached = vars(proj).get("_compact_bf16")
        if cached is None or cached[0] is not proj.weight:
            from sash.apple_compact import prepare

            packed = prepare(proj)
            if packed is None:
                return proj(m), proj(d)
        else:
            packed = cached[1]
    if length <= 15 and packed is not None:
        from sash.apple_compact import pair_wide

        return pair_wide(m, d, proj.weight, packed)
    if length in (16, 17):
        from sash.apple_joint_nax import pair

        return pair(m, d, proj.weight, packed)
    return _project(
        inputs=[m, d, proj.weight], template=[("N", n), ("K", k)],
        grid=(n*16, (length+3)//4, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, n), (1, length, n)], output_dtypes=[mx.bfloat16]*2)


def _attend(a, q, k, v, cache, positions, mask):
    q, k, v, gate, mask = a._prepare_projected_qkv(q, k, v, cache, positions, None, mask)
    context = attention(q, k, v, mask=mask, cache=cache, scale=a.scale)
    context = context.transpose(0, 2, 1, 3).reshape(1, gate.shape[1], -1)
    return context * mx.sigmoid(gate)


def verify_after_marker(model, token, block, first, cache, *, compact=False):
    """Separate causal streams on a supported unpadded BF16 slide."""
    def project(proj, left, right):
        return _pair(proj, left, right, compact=compact)

    m = model.embed_tokens(mx.array([[token]]))
    d = model.embed_tokens(mx.array([block], dtype=mx.int32))
    point = mx.full((3, 1, 1), first, dtype=mx.int32)
    rows = mx.arange(first + 1, first + 1 + len(block), dtype=mx.int32)
    positions = mx.contiguous(mx.broadcast_to(rows[None, None, :], (3, 1, len(block))))
    record, branch, lut = Speculation(len(block)), [], silu_table()
    layers = model.execution_layers
    qwen._set_qwen3_5_decode_left_padding(cache, layers, None)
    for i, (layer, entry) in enumerate(zip(layers, cache, strict=True)):
        x, y = layer.input_layernorm(m), layer.input_layernorm(d)
        if layer.is_linear:
            gdn = layer.linear_attn
            q, r = project(gdn.in_proj_qkv, x, y)
            z, w = project(gdn.in_proj_z, x, y)
            a = _linear_attention(layer, x, entry, None, i, None, False, input_projections=(q, z))
            # GDN replaces both slots without mutating their input tensors.
            fork = ArraysCache.from_state(list(entry.state), entry.meta_state)
            b = _linear_attention(layer, y, fork, record, i, lut, False, input_projections=(r, w))
            a, b = project(gdn.out_proj, a, b)
        else:
            attn = layer.self_attn
            q, r = project(attn.q_proj, x, y)
            k, s = project(attn.k_proj, x, y)
            v, t = project(attn.v_proj, x, y)
            a = _attend(attn, q, k, v, entry, point, None)
            # Preserve the entire marker KV allocation, including unused rows,
            # because a miss can change the next verifier's length.
            fork = KVCache()
            fork.keys = mx.array(entry.keys)
            fork.values = mx.array(entry.values)
            fork.offset = entry.offset
            b = _attend(attn, r, s, t, fork, positions, "causal")
            a, b = project(attn.o_proj, a, b)
        branch.append(fork)
        m, d = m + a, d + b
        x, y = layer.post_attention_layernorm(m), layer.post_attention_layernorm(d)
        mlp = layer.mlp
        g, h = project(mlp.gate_proj, x, y)
        u, v = project(mlp.up_proj, x, y)
        a, b = project(mlp.down_proj, qwen.swiglu(g, u), qwen.swiglu(h, v))
        m, d = m + a, d + b
        mx.async_eval(m, d)
    return model.norm(m), _Prediction(block, model.norm(d), branch, record)
