"""Score two consecutive short verifiers with a private predicted continuation."""
from dataclasses import dataclass


@dataclass
class Child:
    first: int
    block: tuple
    cache: list
    hidden: object
    record: object

    def matches(self, first, block):
        return self.first == first and self.block == tuple(block)


def pair(backend, block, first, cache, prediction):
    """Return the ordinary parent result and a child valid only for its next pass."""
    if (not prediction or not getattr(backend, "_compact_decode", False)
            or getattr(backend, "_slide_layout", None) != "bf16"
            or not getattr(backend, "_joint_weights_supported", False)
            or not getattr(backend, "_replay", None)
            or backend.history.history_frames != 2 or backend.prefill_chunk != 1024):
        return None
    keep, future = prediction
    n, m = len(block), len(future)
    if (n, m) not in ((2, 2), (2, 3), (3, 2)) or type(keep) is not int or not 1 <= keep <= n:
        return None

    from mlx_vlm.models.cache import ArraysCache, KVCache
    from mlx_vlm.models.qwen3_5 import language as qwen
    from sash import apple_compact
    from sash.apple_gdn import silu_table
    from sash.apple_joint import _attend
    from sash.apple_replay import Speculation, _linear_attention

    mx, model = backend.mx, backend.lm.model
    if not apple_compact._supported() or not backend._replay._supported(model, cache):
        return None
    # A replacement weight could send a joined projection through a different
    # fallback reduction. Validate the entire pair before modifying the cache.
    if any(apple_compact._weight(p) is None for p in apple_compact._projections(model)):
        return None
    layers = model.execution_layers
    for layer, entry in zip(layers, cache, strict=True):
        if layer.is_linear:
            if layer.linear_attn.training or entry[0] is None or entry[1] is None:
                return None
        elif (entry.keys is None or entry.values is None
              or entry.keys.dtype != mx.bfloat16 or entry.values.dtype != mx.bfloat16
              or entry.keys.shape != entry.values.shape or entry.keys.ndim != 4
              or entry.keys.shape != (1, 4, entry.keys.shape[2], 256)
              or not 0 < entry.offset <= entry.keys.shape[2]
              or getattr(entry, "left_padding", None) is not None
              or hasattr(entry, "_qwen3_5_decode_left_padding")):
            return None

    def positions(start, length):
        rows = mx.arange(start, start + length, dtype=mx.int32)
        return mx.contiguous(mx.broadcast_to(rows[None, None, :], (3, 1, length)))

    def join(left, right):
        return mx.contiguous(mx.concatenate((left, right), axis=1))

    def project(proj, rows):
        # Widths 2 through 5 share the same 32-lane reduction.
        both = apple_compact.project(proj, rows)
        return both[:, :n], both[:, n:]

    h = model.embed_tokens(mx.array([block], dtype=mx.int32))
    d = model.embed_tokens(mx.array([list(future)], dtype=mx.int32))
    if (h.shape != (1, n, 4096) or d.shape != (1, m, 4096)
            or h.dtype != mx.bfloat16 or d.dtype != mx.bfloat16):
        return None
    mask = qwen._create_qwen3_5_attention_mask(h, cache[model.fa_idx])
    if not isinstance(mask, str) or mask != "causal":
        return None

    pos, next_pos = positions(first, n), positions(first + keep, m)
    main, child, branch = Speculation(n), Speculation(m), []
    lut = silu_table()
    for i, (layer, entry) in enumerate(zip(layers, cache, strict=True)):
        x, y = layer.input_layernorm(h), layer.input_layernorm(d)
        rows = join(x, y)
        if layer.is_linear:
            gdn = layer.linear_attn
            q, r = project(gdn.in_proj_qkv, rows)
            z, w = project(gdn.in_proj_z, rows)
            a = _linear_attention(layer, x, entry, main, i, lut, False, input_projections=(q, z))
            fork = ArraysCache.from_state(list(entry.state), entry.meta_state)
            if keep < n:
                main.recurrent[i].restore(fork, keep)
            b = _linear_attention(layer, y, fork, child, i, lut, False, input_projections=(r, w))
            a, b = project(gdn.out_proj, join(a, b))
        else:
            attn = layer.self_attn
            q, r = project(attn.q_proj, rows)
            k, s = project(attn.k_proj, rows)
            v, t = project(attn.v_proj, rows)
            a = _attend(attn, q, k, v, entry, pos, mask)
            # Copy the full allocation after the parent write, including stale rows.
            fork = KVCache()
            fork.keys, fork.values = mx.array(entry.keys), mx.array(entry.values)
            fork.offset = entry.offset
            fork.trim(n - keep)
            b = _attend(attn, r, s, t, fork, next_pos, mask)
            a, b = project(attn.o_proj, join(a, b))
        branch.append(fork)
        h, d = h + a, d + b
        rows = join(layer.post_attention_layernorm(h), layer.post_attention_layernorm(d))
        mlp = layer.mlp
        g, j = project(mlp.gate_proj, rows)
        u, v = project(mlp.up_proj, rows)
        a, b = project(mlp.down_proj, join(qwen.swiglu(g, u), qwen.swiglu(j, v)))
        h, d = h + a, d + b
        mx.async_eval(h, d)
    return model.norm(h), main, Child(first + keep, tuple(future), branch, model.norm(d), child)
