"""Single-row replay of speculative GDN state and single-row prefill.

Keep exactly the original verification token count (including an end marker),
so QMM and attention see the original shapes. Store the inputs of one short
recurrence per layer instead of one full FP32 state per proposed token.
"""
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.cache import ArraysCache, KVCache
from mlx_vlm.models.qwen3_5 import language as qwen
from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update


@dataclass
class Speculation:
    """What a forward pass keeps to drop a suffix of its last `length` rows afterwards."""

    length: int
    recurrent: dict = field(default_factory=dict)


def _linear(layer, x, cache, record, index, lut):
    gdn = layer.linear_attn
    inputs = layer.input_layernorm(x)
    B, S, _ = inputs.shape
    mixed_qkv = gdn.in_proj_qkv(inputs)
    z = gdn.in_proj_z(inputs).reshape(B, S, -1, gdn.head_v_dim)
    b, a = gdn._project_gates(inputs)
    width = gdn.conv_kernel_size - 1
    conv_state = cache[0]
    if conv_state is None:
        conv_state = mx.zeros((B, width, gdn.conv_dim), dtype=inputs.dtype)
    if lut is not None and mixed_qkv.dtype == mx.bfloat16 and mixed_qkv.shape == (1, S, 8192):
        from sash.apple_gdn import packed_qkv

        # At least three tokens are new. The next convolution window is
        # simply the last three projected rows, independent of the old tail.
        cache[0] = mx.contiguous(mixed_qkv[:, -width:])
        q, k, v = packed_qkv(conv_state, mixed_qkv, gdn.conv1d.weight, lut)
    else:
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        cache.update_window(0, conv_input, width)
        if S == 1 and gdn.conv1d.weight.dtype in (mx.bfloat16, mx.float16):
            conv_out = nn.silu(gdn._causal_conv1d_decode(conv_input))
        else:
            conv_out = nn.silu(gdn.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, heads, dim)
            for t, heads, dim in zip(
                mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
                [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
            )
        ]
        q, k = gdn._normalize_qk(q, k)
    state = cache[1]
    tail = (q, k, v, a, b)
    out, final = gated_delta_update(*tail, gdn.A_log, gdn.dt_bias, state=state, use_kernel=not gdn.training)
    cache[1] = final
    if record is not None:
        record.recurrent[index] = (gdn, state, tail, conv_input)
    if hasattr(cache, "advance"):
        cache.advance(S)
        qwen._qwen3_5_advance_lengths_info(cache, S)
    out = gdn.norm(out, z)
    h = x + gdn.out_proj(out.reshape(B, S, -1))
    return h + layer.mlp(layer.post_attention_layernorm(h))


def _forward(model, h, positions, cache, *, record=None, lut=None):
    layers = model.execution_layers
    qwen._set_qwen3_5_decode_left_padding(cache, layers, None)
    mask = qwen._create_qwen3_5_attention_mask(h, cache[model.fa_idx])
    for i, (layer, entry) in enumerate(zip(layers, cache, strict=True)):
        if layer.is_linear:
            h = _linear(layer, h, entry, record, i, lut)
        else:
            h = layer(h, mask=mask, cache=entry, position_ids=positions)
        if i % 8 == 2:
            mx.async_eval(h)
    return model.norm(h)


def verify(model, ids, positions, cache):
    record = Speculation(ids.shape[1])
    return _forward(model, model.embed_tokens(ids), positions, cache, record=record), record


def _supported(model, cache):
    layers = model.execution_layers
    if len(layers) != 32 or len(cache) != 32:
        return False
    for layer, entry in zip(layers, cache, strict=True):
        if not layer.is_linear:
            if type(entry) is not KVCache or not layer.self_attn.rotary_emb.fused_apply:
                return False
            continue
        if (type(entry) is not ArraysCache or entry.left_padding is not None
                or entry.lengths is not None or entry.is_speculating):
            return False
        if entry[0] is not None and (entry[0].shape != (1, 3, 8192) or entry[0].dtype != mx.bfloat16):
            return False
        gdn = layer.linear_attn
        if (gdn.conv_kernel_size != 4 or gdn.conv_dim != 8192
                or (gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim) != (16, 32, 128, 128)
                or gdn.conv1d.weight.shape != (8192, 4, 1) or gdn.conv1d.weight.dtype != mx.bfloat16
                or "bias" in gdn.conv1d):
            return False
    return True


def prefill(model, ids, embeddings, positions, cache):
    """Use packed convolution only on the validated unpadded M5 layout."""
    if (ids.shape[0] == 1 and ids.shape[1] >= 128 and mx.default_device() == mx.gpu
            and mx.metal.is_available() and mx.device_info().get("architecture") == "applegpu_g17s"
            and _supported(model, cache)):
        h = model.embed_tokens(ids) if embeddings is None else embeddings
        if h.dtype == mx.bfloat16 and h.shape == (1, ids.shape[1], 4096):
            from sash.apple_gdn import silu_table

            return _forward(model, h, positions, cache, lut=silu_table())
    return model(ids, inputs_embeds=embeddings, position_ids=positions, cache=cache)


def rollback(cache, record, keep):
    """Keep only the first `keep` tentative rows of the forward pass that produced `record`."""
    drop = record.length - keep
    if not 0 <= drop <= record.length:
        raise ValueError("Cannot keep more rows than the speculative block holds")
    if not drop:
        return
    for i, entry in enumerate(cache):
        if isinstance(entry, ArraysCache):
            gdn, state, tail, window = record.recurrent[i]
            if keep:
                _, state = gated_delta_update(*(t[:, :keep] for t in tail), gdn.A_log, gdn.dt_bias,
                                              state=state, use_kernel=not gdn.training)
            entry[1] = state
            entry[0] = mx.contiguous(window[:, keep:keep + gdn.conv_kernel_size - 1])
        else:
            entry.trim(drop)
