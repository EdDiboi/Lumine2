"""RMSNorm and partial multimodal RoPE for Qwen3.5 prefill."""
import mlx.core as mx

from sash import apple_sdpa
from sash.apple_dense import _header, _layout, _linear_source, _multiply


# The final layer keeps Q independent so cache-only prefill can discard it.
# Two half-row reductions, four elements per lane, match MLX's RMSNorm.
_address = """
    uint lane = thread_index_in_simdgroup;
    uint row = thread_position_in_grid.x / 32;
    uint t = row / HEADS;
    uint h = row % HEADS;
    uint len = src_shape[1];
    uint d = lane * 4;
    const device bfloat* x = src + t * src_strides[1] + h * PITCH;
    device bfloat* out = dst + (h * len + t) * 256;
"""
_rotary = """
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
_source = _address + _rotary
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


# Each set of four query groups shares a launch with one K or V group.
# Use 48-row tiles for both projections on partial panels.
# One K threadgroup owns a complete 256-channel head. Publish
# the rounded projection in shared memory for the original RMS reduction.
_joint = mx.fast.metal_kernel(
    name="prefill_joint_rotary", header=_header,
    input_names=["x", "src", "qw", "kw", "vw", "w", "positions", "freq", "selector"],
    output_names=["y", "key", "value"],
    source="""
    uint group = threadgroup_position_in_grid.x;
    constexpr uint stride = 5, rows = PARTIAL ? 48 : 32;
    constexpr uint groups = PARTIAL ? 8 : 4, tiles = PARTIAL ? 19 : 28;
    uint kv = group / stride;
    threadgroup bfloat shared[rows*256];
    if (group % stride != stride - 1) {
        uint query_index = group - kv;
        constexpr uint TM = PARTIAL ? 3 : 4, N = 8192, K = 4096;
        auto w = qw;
#define JOINT_QUERY
    """ + _linear_source + """
#undef JOINT_QUERY
        return;
    }
    """ + _layout + """
    constexpr uint K = 4096, part = 2048, packed_tm = PARTIAL ? 3 : 4;
    constexpr uint TM = rows/16, pairs = 8/groups;
    uint sg = simdgroup_index_in_threadgroup;
    uint tile = kv % tiles;
    uint block = kv / tiles;
    uint head = block % 4;
    uint len = src_shape[1];
    auto a = (const device BF*)x + (PARTIAL ? tile*256*3 : (tile/2)*256*4 + (tile%2)*2)*32 + lane;
    auto left = (block<4 ? kw : vw) + (head*256 + sg*32*pairs)*K;
    auto right = left + 16*pairs*K;
    Acc total[TM][2*pairs] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < K; base += part) {
    """ + _multiply + """
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m) {
            #pragma clang loop unroll(full)
            for (uint n=0; n<2*pairs; ++n) total[m][n] += partial[m][n];
        }
    }
    #pragma clang loop unroll(full)
    for (uint m=0; m<TM; ++m) {
        #pragma clang loop unroll(full)
        for (uint n=0; n<2*pairs; ++n) {
            #pragma clang loop unroll(full)
            for (uint h=0; h<2; ++h) {
                uint ch = sg*32*pairs + c + 16*(n/2 + (n%2)*pairs);
                uint yr = m*16 + h*8 + r;
                uint row = tile*rows + yr;
                bfloat4 v;
                #pragma clang loop unroll(full)
                for (uint j=0; j<4; ++j) v[j] = bfloat(total[m][n][h*4+j]);
                if (block<4)
                    *(threadgroup bfloat4*)(shared + yr*256 + ch) = v;
                else if (row<len)
                    *(device bfloat4*)(value + (head*len + row)*256 + ch) = v;
            }
        }
    }
    if (block>=4) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint d = lane*4;
    #pragma clang loop unroll(disable)
    for (uint yr=sg; yr<rows; yr+=groups) {
        uint t = tile*rows + yr;
        if (t>=len) break;
        const threadgroup bfloat* x = shared + yr*256;
        device bfloat* out = key + (head*len + t)*256;
    """ + _rotary + """
    }
    """,
)


def joint_qkv(attn, packed, x, positions):
    """Project one full image panel and normalize K in the same dispatch."""
    n = x.shape[1]
    shape = (19, 256, 3, 32, 8) if n > 896 else (14, 256, 4, 32, 8)
    if (not 895 <= n <= 912 or packed.shape != shape or packed.dtype != mx.bfloat16
            or positions.shape != (3, 1, n) or positions.dtype != mx.int32):
        raise ValueError("Joint attention requires a BF16 image panel and matching rotary positions")
    rot = attn.rotary_emb
    args = [positions, rot.inv_freq, rot.position_selector]
    tiles, threads = (19, 256) if n > 896 else (28, 128)
    qg, k, v = _joint(
        inputs=[packed, x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.k_norm.weight, *args],
        template=[("PARTIAL", n > 896)],
        grid=(tiles * 8 * 5 * threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=[(1, n, 8192), (1, 4, n, 256), (1, 4, n, 256)],
        output_dtypes=[mx.bfloat16] * 3,
    )
    q = _kernel(
        inputs=[qg, attn.q_norm.weight, *args], template=[("HEADS", 16), ("PITCH", 512)],
        grid=(n * 16 * 32, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, 16, n, 256)], output_dtypes=[mx.bfloat16],
    )[0]
    return qg, q, k, v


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
              split_system=False, joint=False):
    from sash.apple_affine import project_query
    from sash.apple_dense import _linear_output, _panel_rows, _projection_layout, dense_project, dense_qkv

    n = x.shape[1]
    projected = None
    if residual is None:
        projected = dense_qkv(attn, x, split_kv, packed=packed, positions=positions if joint else None)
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
        q, k = prepare_qk(attn, qg, k, positions)
    elif len(projected) == 4:
        qg, q, k, v = projected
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
        panel = (895 <= n <= 912 and projected is not None and _projection_layout(attn.o_proj, n, 4096))
        out = apple_sdpa.attention(q, k, v, cache=cache, scale=attn.scale, mask=mask,
                                   qg=qg, panel=panel)
        if panel and out.ndim == 5:
            return _linear_output(out, attn.o_proj.weight, _panel_rows(out, n), 64)
    if residual is not None:
        from sash.apple_affine import project_residual

        return project_residual(attn.o_proj, out, residual)
    return dense_project(attn.o_proj, out, 4096)
