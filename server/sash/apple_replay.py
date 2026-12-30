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
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta, gated_delta_kernel, gated_delta_update


@dataclass
class Speculation:
    """What a forward pass keeps to drop a suffix of its last `length` rows afterwards."""

    length: int
    recurrent: dict = field(default_factory=dict)


def _window(prev, rows, keep):
    """The convolution tail can straddle the preceding block."""
    if keep >= 3:
        return mx.contiguous(rows[:, keep - 3:keep])
    if not keep:
        return prev
    return mx.concatenate([prev[:, keep:], rows[:, :keep]], axis=1)


@dataclass
class _ShortBlock:
    prev: mx.array
    rows: mx.array
    k: mx.array
    v: mx.array
    g: mx.array
    beta: mx.array
    initial: mx.array

    def restore(self, entry, keep):
        from sash.apple_gdn import restore_state

        entry[0] = _window(self.prev, self.rows, keep)
        entry[1] = restore_state(self.k, self.v, self.g, self.beta, self.initial, keep)


def two_frame_layout(model):
    """Check once at model setup, after the existing version and architecture checks."""
    from sash.apple_affine import _affine, _dense

    if not mx.metal.is_nax_available() or len(model.execution_layers) != 32:
        return None
    # Retiling is validated separately for the original BF16 checkpoint and
    # the affine 8-bit layout. Do not mix projection types across layers.
    matches = _dense if type(model.execution_layers[0].mlp.gate_proj) is nn.Linear else _affine
    for i, layer in enumerate(model.execution_layers):
        if layer.is_linear != (i % 4 != 3):
            return None
        # A promoted norm changes the projection dtype and can bypass
        # the split reductions used for merged attention.
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            if norm.weight.shape != (4096,) or norm.weight.dtype != mx.bfloat16:
                return None
        mlp = layer.mlp
        if not (matches(mlp.gate_proj, 4096, 12288)
                and matches(mlp.up_proj, 4096, 12288)
                and matches(mlp.down_proj, 12288, 4096)):
            return None
        if layer.is_linear:
            gdn = layer.linear_attn
            if not (matches(gdn.in_proj_qkv, 4096, 8192)
                    and matches(gdn.in_proj_z, 4096, 4096)
                    and matches(gdn.in_proj_b, 4096, 32)
                    and matches(gdn.in_proj_a, 4096, 32)
                    and matches(gdn.out_proj, 4096, 4096)):
                return None
        else:
            attn = layer.self_attn
            if not ((attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim) == (16, 4, 256)
                    and matches(attn.q_proj, 4096, 8192)
                    and matches(attn.k_proj, 4096, 1024)
                    and matches(attn.v_proj, 4096, 1024)
                    and matches(attn.o_proj, 4096, 4096)):
                return None
    return "bf16" if matches is _dense else "affine8"


def joint_weights_supported(model):
    """Check loaded projections once. Exporting a buffer can evaluate a lazy array."""
    import numpy as np

    for layer in model.execution_layers:
        if layer.is_linear:
            gdn = layer.linear_attn
            projections = (gdn.in_proj_qkv, gdn.in_proj_z, gdn.out_proj)
        else:
            a = layer.self_attn
            projections = (a.q_proj, a.k_proj, a.v_proj, a.o_proj)
        mlp = layer.mlp
        for proj in (*projections, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
            weight = memoryview(proj.weight)
            if not weight.c_contiguous:
                return False
            # Even a dense view can start mid-vector. MLX then changes
            # reductions for wide GEMV (bfloat4) or affine QMV (uint4).
            if np.frombuffer(weight, dtype=np.uint8, count=1).ctypes.data % (4 * weight.itemsize):
                return False
            if "scales" in proj and not (memoryview(proj.scales).c_contiguous
                                         and memoryview(proj.biases).c_contiguous):
                return False
    return True


def _split_gates(gdn, inputs):
    """Only for merged prefill. Keep the original gate call shapes and K reduction."""
    b0, a0 = gdn._project_gates(inputs[:, :1024])
    b1, a1 = gdn._project_gates(inputs[:, 1024:])
    return mx.concatenate((b0, b1), axis=1), mx.concatenate((a0, a1), axis=1)


@dataclass
class ImageRows:
    """Only first-layer RMSNorm, QKV and Z depend on the image rows alone here."""
    left: object
    current: object = None
    offset: int = 0
    previous: tuple | None = None
    suffix: tuple | None = None
    affine: bool = field(init=False, default=False)
    panel: mx.array | None = field(init=False, default=None)
    normalized: mx.array | None = field(init=False, default=None)
    front: list[mx.array] | None = field(init=False, default=None)
    planned: tuple | None = field(init=False, default=None)

    def begin(self, layer, h):
        if self.normalized is not None:
            # Consume the planned rows once, leaving their panel for split_update.
            normalized, self.normalized = self.normalized, None
            return normalized
        from sash.apple_affine import _affine, _dense, _prefill, _weights
        from sash.apple_dense import _linear_output, _pack_input, dense_input

        gdn = layer.linear_attn
        norm = layer.input_layernorm
        rows = h.shape[1]
        self.previous = self.suffix = self.panel = None
        qkv, z = gdn.in_proj_qkv, gdn.in_proj_z
        self.affine = (895 <= rows <= 910 or 1791 <= rows <= 1810) and (
            _affine(qkv, 4096, 8192) and _affine(z, 4096, 4096))
        if (gdn.training or type(norm) is not nn.RMSNorm or norm.eps != 1e-6
                or norm.weight.shape != (4096,) or norm.weight.dtype != mx.bfloat16
                or not (self.affine or (_dense(qkv, 4096, 8192) and _dense(z, 4096, 4096)))
                or not _prefill(h) or h.shape[-1] != 4096 or rows <= 880
                or (self.current is not None and not 0 <= self.offset <= rows - 880)):
            self.current = None
            return norm(h)
        self.weights = ((norm.weight, *_weights(qkv), *_weights(z)) if self.affine
                        else (norm.weight, qkv.weight, z.weight))
        saved = self.left.projected if self.left is not None else None
        if (not isinstance(saved, tuple) or len(saved) != 3 or saved[0] is not self.left.features
                or not isinstance(saved[1], tuple) or len(self.weights) != len(saved[1])
                or any(w is not s for w, s in zip(self.weights, saved[1], strict=True))
                or (self.current is not None and self.offset < 880)):
            if not self.affine and self.current is not None and (881 <= rows <= 912 or 1776 <= rows <= 1808):
                inputs, self.panel = dense_input(layer, h, keep_rows=True)
                return inputs
            return norm(h)
        # Both recurrence stages must see a full image. A short saved
        # projection would leave fewer rows than the kernel's input length.
        shapes = ((1, 880, 4096),) * 3 if self.affine else (
            (1, 880, 4096), (1, 880, 8192), (1, 880, 32, 128))
        if not self.affine and isinstance(saved[2], tuple) and len(saved[2]) == 4:
            # Split QKV stores X, Q0/K0/V0, Q1/K1/V1 and Z as four independent views.
            shapes = ((1, 880, 4096),) * 3 + ((1, 880, 32, 128),)
        if (not isinstance(saved[2], tuple) or len(saved[2]) != len(shapes)
                or any(not isinstance(t, mx.array) or t.dtype != mx.bfloat16 or t.shape != shape
                       for t, shape in zip(saved[2], shapes, strict=True))):
            return norm(h)
        self.previous = saved[2]
        if self.affine:
            # Keep the original input and reduction shapes for both thin gates.
            return norm(h)
        # Preserve the prefill K reduction even when the new suffix is
        # only a few text rows and a regular matmul would split K.
        x = norm(h[:, 880:])
        tm = 3 if rows <= 928 or 1777 <= rows <= 1792 else 4
        tiles = (rows - 880 + 16 * tm - 1) // (16 * tm)
        packed = _pack_input(x, tiles, tm)
        mixed = _linear_output(packed, gdn.in_proj_qkv.weight, x, 64)
        self.suffix = x, mixed
        return mx.concatenate((self.previous[0], x), axis=1)

    def finish(self, inputs, mixed, z):
        if self.current is not None:
            start = self.offset
            if self.previous is not None:
                inputs, mixed = self.suffix
                start -= 880
            # Keep views into just the fresh suffix on a cache hit.
            values = tuple(t[:, start:start + 880] for t in (inputs, mixed, z))
            self.current.projected = self.current.features, self.weights, values
        if self.previous is not None:
            return mx.concatenate((self.previous[-1], z), axis=1)
        return z


def plan_image(model, embeddings, observation, offset):
    """Construct the input panel without evaluating it or changing a cache."""
    from sash.apple_dense import _wide_panels, dense_gdn_qkv

    layer = model.execution_layers[0]
    gdn = layer.linear_attn
    if (embeddings.dtype != mx.bfloat16 or embeddings.shape not in ((1, 895, 4096), (1, 896, 4096))
            or gdn.A_log.shape != (32,) or gdn.dt_bias.shape != (32,)
            or gdn.A_log.dtype != mx.bfloat16 or gdn.dt_bias.dtype != mx.bfloat16):
        return None
    image = ImageRows(None, observation, offset)
    image.normalized = image.begin(layer, embeddings)
    if image.panel is None:
        return None
    token = _wide_panels.set(False)
    try:
        image.front = dense_gdn_qkv(gdn, image.normalized, image.panel, half=True, activate=True)
    finally:
        _wide_panels.reset(token)
    return image


def _plan_inputs(model, h, positions, cache, image, lut):
    refs = [model, h, positions, cache, image.current, image.current.features, image.current.projected,
            image.front, image.normalized, image.panel, image.weights, lut]
    offsets = [image.offset]
    for layer, entry in zip(model.execution_layers, cache, strict=True):
        mlp = layer.mlp
        refs.extend((layer, entry, layer.input_layernorm.weight, layer.post_attention_layernorm.weight,
                     mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight))
        if layer.is_linear:
            gdn = layer.linear_attn
            if entry[0] is None or entry[1] is None or gdn.training:
                return None
            refs.extend((entry[0], entry[1], gdn.in_proj_qkv.weight, gdn.in_proj_z.weight,
                         gdn.in_proj_b.weight, gdn.in_proj_a.weight, gdn.A_log, gdn.dt_bias,
                         gdn.conv1d.weight, gdn.norm.weight, gdn.out_proj.weight,
                         vars(gdn.in_proj_qkv).get("_mixed_prefill_tiles"),
                         vars(gdn.in_proj_z).get("_mixed_prefill_tiles")))
        else:
            attn = layer.self_attn
            if (entry.keys is None or entry.values is None or entry.offset <= 0
                    or entry.keys.shape[2] < entry.offset + h.shape[1]
                    or entry.keys.shape != entry.values.shape
                    or entry.keys.dtype != mx.bfloat16 or entry.values.dtype != mx.bfloat16):
                return None
            refs.extend((entry.keys, entry.values, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight,
                         attn.q_norm.weight, attn.k_norm.weight, attn.o_proj.weight, attn.rotary_emb.inv_freq,
                         attn.rotary_emb.position_selector))
            offsets.extend((entry.offset, attn.scale))
    return tuple(refs), tuple(offsets)


def plan_history(model, h, positions, cache, image):
    """Leave the live cache, observation and GPU untouched until the vision fence."""
    from copy import copy
    from sash.apple_dense import _wide_panels
    from sash.apple_gdn import silu_table

    if (image.planned is not None or image.front is None or image.current is None
            or image.previous is not None or image.left is not None or image.current.projected is not None
            or h.shape not in ((1, 895, 4096), (1, 896, 4096)) or h.dtype != mx.bfloat16
            or positions.shape != (3, 1, h.shape[1]) or positions.dtype != mx.int32):
        return
    lut = silu_table()
    inputs = _plan_inputs(model, h, positions, cache, image, lut)
    if inputs is None:
        return
    private = []
    for entry in cache:
        if type(entry) is ArraysCache:
            branch = ArraysCache.from_state(list(entry.state), entry.meta_state)
        else:
            # Full slices have distinct assignment handles and retain the original inputs.
            branch = KVCache()
            branch.offset = entry.offset
            branch.keys, branch.values = entry.keys[:], entry.values[:]
            if branch.keys is entry.keys or branch.values is entry.values:
                return
        private.append(branch)
    rows = copy(image)
    rows.current = copy(image.current)
    submits = []
    token = _wide_panels.set(False)
    try:
        _forward(model, h, mx.contiguous(positions[..., :h.shape[1]]), private, lut=lut,
                 image=rows, submissions=submits)
    finally:
        _wide_panels.reset(token)
    if rows.front is None and rows.current is not None and rows.current.projected is not None and len(submits) == 4:
        image.planned = inputs, private, submits, rows.current.projected


def submit_history(model, h, positions, cache, image):
    from sash.apple_dense import _wide_panels
    from sash.apple_gdn import silu_table

    (refs, offsets), private, submits, projected = image.planned
    image.planned = None
    ready = (image.current is not None and not _wide_panels.get() and _supported(model, cache))
    now = _plan_inputs(model, h, positions, cache, image, silu_table()) if ready else None
    image.front = image.normalized = image.panel = None
    if (now is None or now[1] != offsets or len(refs) != len(now[0])
            or any(a is not b for a, b in zip(refs, now[0], strict=True))):
        return False
    qwen._set_qwen3_5_decode_left_padding(cache, model.execution_layers, None)
    for entry, updated in zip(cache, private, strict=True):
        if type(entry) is ArraysCache:
            entry[0], entry[1] = updated[0], updated[1]
            entry.advance(h.shape[1])
            qwen._qwen3_5_advance_lengths_info(entry, h.shape[1])
        else:
            entry.keys, entry.values, entry.offset = updated.keys, updated.values, updated.offset
    image.current.projected = projected
    for hidden in submits:
        mx.async_eval(hidden)
    return True


def _linear_attention(layer, inputs, cache, record, index, lut, split_gates, *,
                      residual=None, panel=None, image=None, input_projections=None, draft=None):
    gdn = layer.linear_attn
    B, S, _ = inputs.shape
    if index != 0:
        image = None
    elif image is not None and image.panel is not None:
        panel, image.panel = image.panel, None
    dense = lut is not None and record is None and S >= 768 and type(gdn.in_proj_qkv) is nn.Linear
    if (panel is not None and dense and not gdn.training
            and (880 <= S <= 912 or 1280 <= S < 1536 or 1776 <= S <= 1808)
            and gdn.A_log.shape == gdn.dt_bias.shape == (32,)):
        from sash.apple_affine import _dense
        from sash.apple_gdn import split_update

        if _dense(gdn.in_proj_z, 4096, 4096):
            # Only the cached second stage can emit a gated panel. The
            # original split path still handles a missing or stale weight tile.
            project = (index != 0 and S in (895, 896) and residual is None
                       and type(gdn.norm) is qwen.Qwen3_5RMSNormGated
                       and gdn.norm.eps == 1e-6 and gdn.norm.weight.shape == (128,)
                       and gdn.norm.weight.dtype == mx.bfloat16 and _dense(gdn.out_proj, 4096, 4096))
            (out, right), final, z, cache[0] = split_update(
                gdn, inputs, panel, cache[1], cache[0], lut, None, image, project=project)
            return _finish_linear_attention(gdn, S, cache, lut, out, final, z, residual, True, True, right=right)
    if (residual is not None and panel is None and record is None and lut is not None
            and input_projections is None and not gdn.training
            and B == 1 and inputs.dtype == mx.bfloat16 and inputs.shape[2] == 4096
            and (895 <= S <= 902 or 1280 <= S < 1536 or 1791 <= S <= 1798
                 or (image is not None and image.affine
                     and (image.previous is not None or image.current is not None)
                     and (903 <= S <= 910 or 1799 <= S <= 1810)))
            and gdn.A_log.shape == gdn.dt_bias.shape == (32,)):
        from sash.apple_affine import _affine
        from sash.apple_gdn import split_update

        if (_affine(gdn.in_proj_qkv, 4096, 8192) and _affine(gdn.in_proj_z, 4096, 4096)
                and _affine(gdn.in_proj_b, 4096, 32) and _affine(gdn.in_proj_a, 4096, 32)):
            gates = _split_gates(gdn, inputs) if split_gates else None
            retained = image if image is not None and image.affine else None
            (out, right), final, z, cache[0] = split_update(gdn, inputs, None, cache[1], cache[0], lut, gates, retained)
            return _finish_linear_attention(gdn, S, cache, lut, out, final, z, residual, False, True, right=right)
    if image is not None and image.affine:
        image = None
    prefix = ()
    if input_projections is not None:
        mixed_qkv, z = input_projections
    elif image is not None and image.previous is not None:
        if len(image.previous) == 4:
            prefix, mixed_qkv = image.previous[1:3], image.suffix[1]
        else:
            mixed_qkv = mx.concatenate((image.previous[1], image.suffix[1]), axis=1)
    elif panel is not None:
        from sash.apple_dense import dense_gdn_qkv

        mixed_qkv, b, a = dense_gdn_qkv(gdn, inputs, panel)
    elif dense or residual is not None:
        from sash.apple_affine import project_query

        mixed_qkv = project_query(gdn.in_proj_qkv, inputs)
    elif draft is not None:
        mixed_qkv = draft.project(gdn.in_proj_qkv, inputs)
    else:
        mixed_qkv = gdn.in_proj_qkv(inputs)
    length = S - 880 if prefix else S
    packed = lut is not None and mixed_qkv.dtype == mx.bfloat16 and mixed_qkv.shape == (1, length, 8192)
    combined = packed and record is None and S >= 768 and not gdn.training
    if not combined:
        if input_projections is None:
            z = gdn.in_proj_z(inputs) if draft is None else draft.project(gdn.in_proj_z, inputs)
        z = z.reshape(B, S, -1, gdn.head_v_dim)
    if panel is None:
        b, a = _split_gates(gdn, inputs) if split_gates else gdn._project_gates(inputs)
    width = gdn.conv_kernel_size - 1
    conv_state = cache[0]
    if conv_state is None:
        conv_state = mx.zeros((B, width, gdn.conv_dim), dtype=inputs.dtype)
    state = cache[1]
    if record is not None:
        packed = (packed and not gdn.training and state is not None
                  and state.shape == (1, 32, 128, 128) and state.dtype == mx.float32)
    if packed:
        from sash.apple_gdn import cached_qkv, split_tail

        history = split_tail(*prefix) if prefix and length < 3 else conv_state
        cache[0] = _window(history, mixed_qkv, length)
        q, k, v = cached_qkv(conv_state, mixed_qkv, gdn, lut, prefix=prefix)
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
    if record is not None and packed:
        g, beta = _compute_g_beta(gdn.A_log, a, b, gdn.dt_bias)
        out, final = gated_delta_kernel(q, k, v, g, beta, state)
        record.recurrent[index] = _ShortBlock(conv_state, mixed_qkv, k, v, g, beta, state)
    elif combined:
        from sash.apple_gdn import paired_z

        offset = 880 if image is not None and image.previous is not None else 0
        out, final, z = paired_z(gdn, inputs, q, k, v, a, b, state, z_start=offset)
        if image is not None:
            z = image.finish(inputs, mixed_qkv, z)
    else:
        tail = (q, k, v, a, b)
        update = gated_delta_update
        if packed:
            from sash.apple_gdn import paired_update

            update = paired_update
        out, final = update(*tail, gdn.A_log, gdn.dt_bias, state=state, use_kernel=not gdn.training)
        if record is not None:
            record.recurrent[index] = (gdn, state, tail, conv_input)
    return _finish_linear_attention(gdn, S, cache, lut, out, final, z, residual, dense, combined,
                                    paired=input_projections is not None, draft=draft)


def _finish_linear_attention(gdn, S, cache, lut, out, final, z, residual, dense, combined,
                             *, right=None, paired=False, draft=None):
    B = out.shape[0]
    cache[1] = final
    if hasattr(cache, "advance"):
        cache.advance(S)
        qwen._qwen3_5_advance_lengths_info(cache, S)
    if z is None:
        # split_update completed the projection while consuming the split panels.
        return out
    fast = (lut is not None and type(gdn.norm) is qwen.Qwen3_5RMSNormGated
            and gdn.norm.eps == 1e-6 and gdn.norm.weight.shape == (128,)
            and out.dtype == z.dtype == gdn.norm.weight.dtype == mx.bfloat16
            and out.shape == (1, S, 32 if right is None else 16, 128)
            and z.shape == (1, S, 32, 128))
    if fast and dense and combined and residual is None:
        from sash.apple_dense import dense_gated_project

        projected = dense_gated_project(gdn.out_proj, out, z, gdn.norm.weight, right=right)
        if projected is not None:
            return projected
    if fast:
        from sash.apple_gdn import gated_norm

        out = gated_norm(out, z, gdn.norm.weight, right=right)
    else:
        if right is not None:
            out = mx.concatenate((out, right), axis=2)
        out = gdn.norm(out, z)
    out = out.reshape(B, S, -1)
    if paired:
        return out
    if residual is not None:
        from sash.apple_affine import project_residual

        return project_residual(gdn.out_proj, out, residual)
    if dense:
        from sash.apple_dense import dense_project

        return dense_project(gdn.out_proj, out, 4096)
    return gdn.out_proj(out) if draft is None else draft.project(gdn.out_proj, out)


def _forward(model, h, positions, cache, *, record=None, lut=None, merged_layout=None,
             image=None, draft=None, compact=False, submissions=None):
    if compact:
        from sash import apple_compact as draft

    layers = model.execution_layers
    qwen._set_qwen3_5_decode_left_padding(cache, layers, None)
    mask = qwen._create_qwen3_5_attention_mask(h, cache[model.fa_idx])
    prefill = lut is not None and record is None
    if prefill:
        from sash.apple_attention import attention
        from sash.apple_affine import _affine, _prefill, prefill_mlp
        from sash.apple_residual import residual_norm

        rotary = (isinstance(mask, str) and mask == "causal"
                  and positions.shape == (3, 1, h.shape[1]) and positions.dtype == mx.int32)
        project_add = _prefill(h) and _affine(layers[0].linear_attn.out_proj, 4096, 4096)
        pack_inputs = _prefill(h) and type(layers[0].mlp.gate_proj) is nn.Linear
        if pack_inputs:
            from sash.apple_dense import dense_input
    for i, (layer, entry) in enumerate(zip(layers, cache, strict=True)):
        if prefill:
            rows = image if i == 0 else None
            if rows is not None:
                inputs, panel = rows.begin(layer, h), None
            elif pack_inputs:
                inputs, panel = dense_input(layer, h)
            else:
                inputs, panel = layer.input_layernorm(h), None
            # Round each projected value to BF16 before adding the residual.
            residual = h if project_add and (layer.is_linear or rotary) else None
            if layer.is_linear:
                out = _linear_attention(layer, inputs, entry, record, i, lut,
                                        merged_layout == "affine8", residual=residual, panel=panel, image=rows)
            elif rotary:
                out = attention(layer.self_attn, inputs, entry, positions, mask, residual=residual,
                                split_kv=merged_layout == "bf16", packed=panel,
                                joint=i < len(layers) - 1,
                                split_system=merged_layout is not None and 1280 <= h.shape[1] < 1536)
            else:
                out = layer.self_attn(inputs, mask=mask, cache=entry, position_ids=positions)
            packed_output = None
            if residual is None and type(layer.mlp.gate_proj) is nn.Linear:
                from sash.apple_dense import dense_mlp

                packed_output = dense_mlp(layer.mlp, out, lut, h, norm=layer.post_attention_layernorm)
            if packed_output is not None:
                h = packed_output
            else:
                if residual is None:
                    h, inputs = residual_norm(h, out, layer.post_attention_layernorm)
                else:
                    h, inputs = out, layer.post_attention_layernorm(out)
                h = prefill_mlp(layer.mlp, inputs, lut, h)
        elif layer.is_linear:
            h = h + _linear_attention(layer, layer.input_layernorm(h), entry, record, i, lut, False,
                                      draft=draft)
            x = layer.post_attention_layernorm(h)
            h = h + (layer.mlp(x) if draft is None else draft.mlp(layer.mlp, x))
        elif compact:
            h = draft.full_layer(layer, h, mask, entry, positions)
        elif lut is not None and 9 <= h.shape[1] <= 17:
            from sash.apple_sdpa import full_layer

            h = full_layer(layer, h, mask, entry, positions, draft=draft)
        else:
            h = layer(h, mask=mask, cache=entry, position_ids=positions)
        if i % 8 == 2 or compact:
            if submissions is None:
                mx.async_eval(h)
            else:
                submissions.append(h)
    return model.norm(h)


def compact_forward(model, ids, positions, cache):
    """Keep the original rollback record for each multi-token verifier."""
    from sash.apple_gdn import silu_table

    h = model.embed_tokens(ids)
    record = Speculation(ids.shape[1]) if ids.shape[1] > 1 else None
    lut = silu_table() if record is not None else None
    return _forward(model, h, positions, cache, record=record, lut=lut, compact=True), record


def verify(model, ids, positions, cache, *, affine=False):
    record = Speculation(ids.shape[1])
    h = model.embed_tokens(ids)
    lut = None
    if (2 <= record.length <= 17 and h.shape == (1, record.length, 4096)
            and h.dtype == mx.bfloat16 and _supported(model, cache)):
        from sash.apple_gdn import silu_table

        lut = silu_table()
    draft = None
    if affine and lut is not None and record.length == 17:
        from sash import apple_draft as draft

    return _forward(model, h, positions, cache, record=record, lut=lut, draft=draft), record


def _supported(model, cache):
    if (mx.default_device() != mx.gpu or not mx.metal.is_available() or not mx.metal.is_nax_available()
            or mx.device_info().get("architecture") != "applegpu_g17s"):
        return False
    from sash.apple_attention import supports_qk

    layers = model.execution_layers
    if len(layers) != 32 or len(cache) != 32:
        return False
    for i, (layer, entry) in enumerate(zip(layers, cache, strict=True)):
        if layer.is_linear != (i % 4 != 3):
            return False
        if not layer.is_linear:
            if type(entry) is not KVCache or not supports_qk(layer.self_attn):
                return False
            continue
        if (type(entry) is not ArraysCache or entry.left_padding is not None
                or entry.lengths is not None or entry.is_speculating):
            return False
        if entry[0] is not None and (entry[0].shape != (1, 3, 8192) or entry[0].dtype != mx.bfloat16):
            return False
        if entry[1] is not None and (entry[1].shape != (1, 32, 128, 128) or entry[1].dtype != mx.float32):
            return False
        gdn = layer.linear_attn
        if (gdn.conv_kernel_size != 4 or gdn.conv_dim != 8192
                or (gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim) != (16, 32, 128, 128)
                or gdn.conv1d.weight.shape != (8192, 4, 1) or gdn.conv1d.weight.dtype != mx.bfloat16
                or "bias" in gdn.conv1d):
            return False
    return True


def prefill(model, ids, embeddings, positions, cache, *, merged_layout=None, image=None):
    """Use packed convolution only on the validated unpadded M5 layout."""
    if ids.shape[0] == 1 and ids.shape[1] >= 128 and _supported(model, cache):
        h = model.embed_tokens(ids) if embeddings is None else embeddings
        if h.dtype == mx.bfloat16 and h.shape == (1, ids.shape[1], 4096):
            from sash.apple_gdn import silu_table

            return _forward(model, h, positions, cache, lut=silu_table(), merged_layout=merged_layout, image=image)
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
            saved = record.recurrent[i]
            if isinstance(saved, _ShortBlock):
                saved.restore(entry, keep)
                continue
            gdn, state, tail, window = saved
            if keep:
                _, state = gated_delta_update(*(t[:, :keep] for t in tail), gdn.A_log, gdn.dt_bias,
                                              state=state, use_kernel=not gdn.training)
            entry[1] = state
            entry[0] = mx.contiguous(window[:, keep:keep + gdn.conv_kernel_size - 1])
        else:
            entry.trim(drop)
