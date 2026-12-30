"""RMSNorm and partial multimodal RoPE for Qwen3.5 prefill."""
from os import getenv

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


# Each K or V group shares its launch with two full or four partial query groups.
# Use 48-row tiles for both projections on partial panels.
# One K threadgroup owns a complete 256-channel head. Publish
# the rounded projection in shared memory for the original RMS reduction.
_joint_start = """
    constexpr uint groups = PARTIAL ? 8 : 4, tiles = PARTIAL ? 19 : 28;
    uint kv = group / stride;
    threadgroup bfloat shared[rows*256];
    if (group % stride != stride - 1) {
        uint query_index = group - kv;"""
_joint_end = """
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
    """

_joint = mx.fast.metal_kernel(
    name="prefill_joint_rotary", header=_header,
    input_names=["x", "src", "qw", "kw", "vw", "w", "positions", "freq", "selector"],
    output_names=["y", "key", "value"],
    source="""
    uint group = threadgroup_position_in_grid.x;
    constexpr uint stride = 5, rows = PARTIAL ? 48 : 32;""" + _joint_start + """
        constexpr uint TM = PARTIAL ? 3 : 4, N = 8192, K = 4096;
        auto w = qw;
#define JOINT_QUERY
    """ + _linear_source + """
#undef JOINT_QUERY""" + _joint_end,
)

_query_mode = getenv("LUMINE_QUERY_PANELS")
_query_panels = _query_mode in ("1", "compact")
_compact_gates = _query_mode == "compact"

# Share each 32-row input across adjacent channel blocks in one SIMD group.
# Normalize only the rounded queries, using the original reduction and rotary steps.
_joint_mixed = mx.fast.metal_kernel(
    name="prefill_joint_qk_4_1_32", header=_header,
    input_names=["x", "src", "qw", "kw", "vw", "w", "qn", "positions", "freq", "selector"],
    output_names=["y", "key", "value", "query"],
    source="""
    uint group = threadgroup_position_in_grid.x;
    constexpr uint stride = PARTIAL ? 5 : 3, rows = PARTIAL ? 48 : 32;""" + _joint_start + """

        using namespace mpp::tensor_ops;
        constexpr auto desc = matmul2d_descriptor(
            32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        uint len = src_shape[1];
        uint tile = query_index % tiles;
        uint block = query_index / tiles;
        uint head = block;
        uint start = sg * 64;
        uint first = (tile/2)*256*4 + (tile%2)*2;
        auto matrix = (device bfloat*)qw + (head*512 + start)*4096;
        auto a = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
        auto b = tensor(matrix, extents<int,32,32>(), array<int,2>{1,4096});
        auto acc0 = op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc0.get_capacity(); ++i) acc0[i] = 0.0f;
        auto acc1 = op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc1.get_capacity(); ++i) acc1[i] = 0.0f;
        auto acc2 = op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc2.get_capacity(); ++i) acc2[i] = 0.0f;
        auto acc3 = op.get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc3.get_capacity(); ++i) acc3[i] = 0.0f;
        #pragma clang loop unroll(disable)
        for (uint k=0; k<4096; k+=32) {
            #pragma clang loop unroll(full)
            for (ushort i=0; i<a.get_capacity(); i+=8) {
                auto loc = a.get_multidimensional_index(i);
                uint slot = first + (k+loc[0])/16*4 + loc[1]/16;
                BF v = ((const device BF*)x)[slot*32 + lane];
                #pragma clang loop unroll(full)
                for (ushort j=0; j<8; ++j) a[i+j] = v[j];
            }
            auto w0 = tensor(matrix+k+0*4096, extents<int,32,32>(), array<int,2>{1,4096});
            op.run(a, w0, acc0);
            auto w1 = tensor(matrix+k+32*4096, extents<int,32,32>(), array<int,2>{1,4096});
            op.run(a, w1, acc1);
            auto w2 = tensor(matrix+k+256*4096, extents<int,32,32>(), array<int,2>{1,4096});
            op.run(a, w2, acc2);
            auto w3 = tensor(matrix+k+288*4096, extents<int,32,32>(), array<int,2>{1,4096});
            op.run(a, w3, acc3);
        }
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc0.get_capacity(); i+=4) {
            auto loc = acc0.get_multidimensional_index(i);
            uint yr = loc[1], ch = start + 0 + loc[0];
            uint t = tile*rows + yr;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (ushort j=0; j<4; ++j) v[j] = bfloat(acc0[i+j]);
            *(threadgroup bfloat4*)(shared + yr*256 + ch) = v;
            if constexpr (!COMPACT) {
                if (t<len) *(device bfloat4*)(y + t*8192 + head*512 + ch) = v;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc1.get_capacity(); i+=4) {
            auto loc = acc1.get_multidimensional_index(i);
            uint yr = loc[1], ch = start + 32 + loc[0];
            uint t = tile*rows + yr;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (ushort j=0; j<4; ++j) v[j] = bfloat(acc1[i+j]);
            *(threadgroup bfloat4*)(shared + yr*256 + ch) = v;
            if constexpr (!COMPACT) {
                if (t<len) *(device bfloat4*)(y + t*8192 + head*512 + ch) = v;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc2.get_capacity(); i+=4) {
            auto loc = acc2.get_multidimensional_index(i);
            uint yr = loc[1], ch = start + 256 + loc[0];
            uint t = tile*rows + yr;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (ushort j=0; j<4; ++j) v[j] = bfloat(acc2[i+j]);
            if constexpr (!COMPACT) {
                if (t<len) *(device bfloat4*)(y + t*8192 + head*512 + ch) = v;
            } else {
                if (t<len) *(device bfloat4*)(y + t*4096 + head*256 + (ch-256)) = v;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort i=0; i<acc3.get_capacity(); i+=4) {
            auto loc = acc3.get_multidimensional_index(i);
            uint yr = loc[1], ch = start + 288 + loc[0];
            uint t = tile*rows + yr;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (ushort j=0; j<4; ++j) v[j] = bfloat(acc3[i+j]);
            if constexpr (!COMPACT) {
                if (t<len) *(device bfloat4*)(y + t*8192 + head*512 + ch) = v;
            } else {
                if (t<len) *(device bfloat4*)(y + t*4096 + head*256 + (ch-256)) = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d = lane*4;
        #pragma clang loop unroll(disable)
        for (uint yr=sg; yr<rows; yr+=groups) {
            uint t = tile*rows + yr;
            if (t>=len) break;
            const threadgroup bfloat* x = shared + yr*256;
            device bfloat* out = query + (head*len + t)*256;
            const device bfloat* w = qn;
    """ + _rotary + """
        }
    """ + _joint_end,
)


def joint_qkv(attn, packed, x, positions, *, compact=False):
    """Normalize K during projection. Optionally normalize Q in the same call for 895 or 896 rows."""
    n = x.shape[1]
    shape = (19, 256, 3, 32, 8) if n > 896 else (14, 256, 4, 32, 8)
    if (not 895 <= n <= 912 or packed.shape != shape or packed.dtype != mx.bfloat16
            or positions.shape != (3, 1, n) or positions.dtype != mx.int32):
        raise ValueError("Joint attention requires a BF16 image panel and matching rotary positions")
    rot = attn.rotary_emb
    args = [positions, rot.inv_freq, rot.position_selector]
    inputs = [packed, x, attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight, attn.k_norm.weight]
    shapes = [(1, n, 8192), (1, 4, n, 256), (1, 4, n, 256)]
    if _query_panels and n <= 896:
        # After normalizing Q in shared memory, only the gate half is needed by attention.
        if compact:
            shapes[0] = (1, n, 16, 256)
        qg, k, v, q = _joint_mixed(
            inputs=[*inputs, attn.q_norm.weight, *args], template=[("PARTIAL", False), ("COMPACT", compact)],
            grid=(28 * 8 * 3 * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[*shapes, (1, 16, n, 256)], output_dtypes=[mx.bfloat16] * 4,
        )
        return qg, q, k, v
    tiles, threads = (19, 256) if n > 896 else (28, 128)
    qg, k, v = _joint(
        inputs=[*inputs, *args], template=[("PARTIAL", n > 896)],
        grid=(tiles * 8 * 5 * threads, 1, 1), threadgroup=(threads, 1, 1),
        output_shapes=shapes, output_dtypes=[mx.bfloat16] * 3,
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
        projected = dense_qkv(attn, x, split_kv, packed=packed, positions=positions if joint else None,
                              compact=_compact_gates and joint and not split_system)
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
