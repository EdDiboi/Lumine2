"""RMSNorm and partial multimodal RoPE for Qwen3.5 prefill."""
import mlx.core as mx
from sash import apple_sdpa


# Keep Q and K independent so cache-only prefill can discard the final Q.
# Two half-row reductions, four elements per lane, match MLX's RMSNorm.
_source = """
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    uint t = row / HEADS;
    uint h = row % HEADS;
    uint len = src_shape[1];
    uint d = lane * 4;
    const device bfloat* x = src + t * src_strides[1] + h * PITCH;
    device bfloat* out = dst + (h * len + t) * 256;
    float a[4], b[4];
    float ss0 = 0.0f, ss1 = 0.0f;
    for (uint j=0; j<4; ++j) {
        a[j] = float(x[d+j]);
        b[j] = float(x[128+d+j]);
        ss0 += a[j]*a[j];
        ss1 += b[j]*b[j];
    }
    float inv = metal::precise::rsqrt((simd_sum(ss0) + simd_sum(ss1)) / 256.0f + 1.e-6f);
    for (uint j=0; j<4; ++j) {
        a[j] = float(w[d+j] * bfloat(a[j]*inv));
        out[128+d+j] = w[128+d+j] * bfloat(b[j]*inv);
    }
    float pair[4];
    for (uint j=0; j<4; ++j) pair[j] = simd_shuffle_xor(a[j], 8);
    if (d < 32) {
        for (uint j=0; j<4; ++j) {
            uint f = d + j;
            float angle = float(positions[selector[f]*len+t]) * float(freq[f]);
            float c = metal::cos(angle), s = metal::sin(angle);
            out[f] = bfloat(a[j]*c - pair[j]*s);
            out[32+f] = bfloat(pair[j]*c + a[j]*s);
        }
    } else if (d >= 64) {
        for (uint j=0; j<4; ++j) out[d+j] = bfloat(a[j]);
    }
    """
_kernel = mx.fast.metal_kernel(
    name="lumine_norm_rotary",
    input_names=["src", "w", "positions", "freq", "selector"],
    output_names=["dst"], source=_source,
)


def prepare_qk(attn, qg, k, positions):
    length = qg.shape[1]
    rot = attn.rotary_emb

    def apply(proj, norm, heads, pitch):
        return _kernel(
            inputs=[proj, norm.weight, positions, rot.inv_freq, rot.position_selector],
            template=[("HEADS", heads), ("PITCH", pitch)],
            grid=(length * heads * 32, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, heads, length, 256)],
            output_dtypes=[mx.bfloat16],
        )[0]

    return apply(qg, attn.q_norm, 16, 512), apply(k, attn.k_norm, 4, 256)


def supports_qk(attn):
    rot = attn.rotary_emb
    return ((attn.num_attention_heads, attn.num_key_value_heads, attn.head_dim) == (16, 4, 256)
            and attn.q_norm.weight.shape == attn.k_norm.weight.shape == (256,)
            and attn.q_norm.weight.dtype == attn.k_norm.weight.dtype == mx.bfloat16
            and attn.q_norm.eps == attn.k_norm.eps == 1.e-6
            and rot.fused_apply and rot.pairing == "half_split"
            and rot.inv_freq.dtype == mx.float32 and rot.position_selector.dtype == mx.int32
            and rot.dim == 64 and rot.inv_freq.shape == rot.position_selector.shape == (32,))


def _dense_kv(proj, x):
    # Preserve the original reduction order for narrow projections.
    # MLX selects different kernels for some single large calls.
    return mx.concatenate((proj(x[:, :1024]), proj(x[:, 1024:])), axis=1)


def attention(attn, x, cache, positions, mask, *, residual=None, split_kv=False, packed=None,
              split_system=False):
    from sash.apple_affine import project_query
    from sash.apple_dense import dense_project, dense_qkv

    n = x.shape[1]
    projected = dense_qkv(attn, x, split_kv, packed=packed) if residual is None else None
    if projected is None:
        qg = project_query(attn.q_proj, x)
        if split_kv or split_system:
            k, v = _dense_kv(attn.k_proj, x), _dense_kv(attn.v_proj, x)
        else:
            k, v = attn.k_proj(x), attn.v_proj(x)
        if (qg.dtype != mx.bfloat16 or k.dtype != mx.bfloat16 or v.dtype != mx.bfloat16
                or qg.shape != (1, n, 8192) or k.shape != (1, n, 1024) or v.shape != k.shape):
            out = attn(x, mask=mask, cache=cache, position_ids=positions)
            return out if residual is None else residual + out
        v = v.reshape(1, n, 4, 256).transpose(0, 2, 1, 3)
    else:
        qg, k, v = projected
    q, k = prepare_qk(attn, qg, k, positions)
    if split_system:
        # Below 512 queries MLX rounds scores to BF16 before softmax.
        # Recreate both causal calls with the original logical cache lengths.
        parts = []
        for span in (slice(0, 1024), slice(1024, n)):
            keys, values = cache.update_and_fetch(k[:, :, span], v[:, :, span])
            parts.append(apple_sdpa.attention(q[:, :, span], keys, values, cache=cache,
                                              scale=attn.scale, mask=mask, qg=qg[:, span]))
        out = mx.concatenate(parts, axis=1)
    else:
        k, v = cache.update_and_fetch(k, v)
        out = apple_sdpa.attention(q, k, v, cache=cache, scale=attn.scale, mask=mask, qg=qg)
    if residual is not None:
        from sash.apple_affine import project_residual

        return project_residual(attn.o_proj, out, residual)
    return dense_project(attn.o_proj, out, 4096)
