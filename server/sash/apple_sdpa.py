"""Single-example causal BF16 attention for the M5 Qwen3.5 fast path.

Keep 32-key softmax blocks during prefill. For draft verification keep
MLX's precise softmax and tile the value product across shared query heads.
"""
from functools import lru_cache
import platform

import mlx.core as mx
from mlx_vlm.models.cache import KVCache
from mlx_vlm.models.qwen3_5 import language as qwen


@lru_cache(maxsize=1)
def _is_supported():
    version = platform.mac_ver()[0]
    return (mx.__version__ == "0.32.5" and mx.metal.is_available() and bool(version)
            and tuple(map(int, version.split(".")[:2])) >= (26, 2)
            and mx.metal.is_nax_available()
            and mx.device_info().get("architecture") == "applegpu_g17s")


_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define LOOP _Pragma("clang loop unroll(full)")
using namespace mpp::tensor_ops;
using HalfTile = metal::vec<bfloat,8>;
using FloatTile = metal::vec<float,8>;

inline HalfTile tile(const device bfloat* p, int stride) {
    HalfTile data;
    LOOP for (short r=0; r<2; ++r)
        LOOP for (short c=0; c<4; ++c)
            data[4*r+c] = p[8*r*stride+c];
    return data;
}

// A 32 by 32 right operand. Transposed keys swap the tile coordinates.
struct Fragment {HalfTile tile[4];};

template<bool transpose>
inline Fragment fetch(const device bfloat* w) {
    Fragment f;
    LOOP for(short i=0; i<4; ++i) {
        short row = transpose ? i%2 : i/2;
        short col = transpose ? i/2 : i%2;
        f.tile[i]=tile(w+16*(row*256+col),256);
    }
    return f;
}
template<bool transpose, typename T>
inline void multiply(thread FloatTile& out0, thread FloatTile& out1, thread const T& a0, thread const T& a1,
                     thread const Fragment& w) {
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 32, false, transpose, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    using Left = metal::conditional_t<transpose,bfloat,float>;
    auto l = op.template get_left_input_cooperative_tensor<Left,bfloat,float>();
    auto r = op.template get_right_input_cooperative_tensor<Left,bfloat,float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(l)>,metal::remove_addrspace_t<decltype(r)>,float>();
    LOOP for (short j=0; j<8; ++j) {
        l[j]=a0[j]; l[j+8]=a1[j];
        acc[j]=out0[j]; acc[j+8]=out1[j];
    }
    LOOP for (short i=0; i<4; ++i)
        LOOP for (short j=0; j<8; ++j) r[8*i+j]=w.tile[i][j];
    op.run(l,r,acc);
    LOOP for (short j=0; j<8; ++j) {
        out0[j]=acc[j];
        out1[j]=acc[j+8];
    }
}
template<bool peak>
inline float merge_pair(float x,float y) {return peak ? metal::max(x,y) : x+y;}

template<bool peak>
inline float reduce_row(float prev, thread const FloatTile& s, short r) {
    float v = merge_pair<peak>(merge_pair<peak>(s[r],s[r+1]),merge_pair<peak>(s[r+2],s[r+3]));
    v = merge_pair<peak>(v,simd_shuffle_xor(v,ushort(1)));
    v = merge_pair<peak>(v,simd_shuffle_xor(v,ushort(8)));
    return merge_pair<peak>(prev,v);
}
"""
_BODY = r"""
    // Share key/value cache lines between two query heads for the same
    // 16 rows. Other shapes visit two adjacent fragments of a single head.
    constexpr bool paired = FRAGMENTS > 0;
    constexpr int fragments = paired ? FRAGMENTS : 1;
    constexpr int partner = paired ? 2 : 1;
    const int bank = threadgroup_position_in_grid.y;
    const int gx = threadgroup_position_in_grid.x;
    const int lane = thread_index_in_simdgroup;
    const int group = simdgroup_index_in_threadgroup;
    const short x = ((lane & 1) << 2) | (lane & 8);
    const short y = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const int block = paired ? (fragments - 1 - gx%fragments)*16 : gx*16*WM;
    const int head = paired ? bank*4 + (gx/fragments)*2 + group%2 : bank;
    const int qr = block + y + (paired ? 0 : group/2*16);
    const int offset = 128*(paired ? group/2 : group%2) + x;
    const int nq = query_shape[2];
    const int nk = valid;
    const int prefix = nk-nq;
    const int stride = query_strides[2];
    const device bfloat* q = query + head*query_strides[1] + offset;
    const device bfloat* k = key + (head/4)*key_strides[1] + y*256 + offset;
    const device bfloat* v = value + (head/4)*value_strides[1] + y*256 + offset;
    const device bfloat* vt = tail + ((head/4)*32+y)*256 + offset;
    // Each pair of SIMD groups handles the same 16 query rows,
    // one per 128-channel half. Paired heads alternate within a half,
    // so partners differ in bit 1. Retain the split before the FP32 add.
    HalfTile qt[8];
    FloatTile ot[8];
    LOOP for(short d=0; d<8; ++d) {
        ot[d]=FloatTile(0.f);
        LOOP for(short r=0; r<2; ++r)
            LOOP for(short c=0; c<4; ++c)
                qt[d][4*r+c]=q[min(qr+8*r,nq-1)*stride+16*d+c];
    }
    // Match MLX even if unused backing rows contain nonfinite values.
    // All fragments of its 64-row query tile visit the same 32-key blocks.
    const int stop=min((nk+31)/32,(prefix+(block / 64 + 1)*64+31)/32);
    const int unmasked=(prefix+block)/32;
    constexpr float low=-metal::numeric_limits<float>::max();
    float2 peak(low),mass(0.f);
    // Alternate slots on each 32-key tile. The next store overwrites
    // the slot just read by the same lane, so one publication barrier suffices.
    threadgroup float exchange[2*WM][512];
    // Keep the first 64 QK channels ready for each 32-key block.
    FloatTile next[2] = {FloatTile(0.f),FloatTile(0.f)};
    LOOP for(short d=0; d<4; d+=2)
        multiply<true>(next[0],next[1],qt[d],qt[d+1],fetch<true>(k+16*d));
    // Peel the final block so the hot loop has no lookahead branch.
    LOOP for(short last=0; last<2; ++last) {
        const int begin=last ? stop-1 : 0;
        const int end=last ? stop : stop-1;
        for(int j=begin; j<end; ++j) {
            const device bfloat* rows_v = (last && j == (nk-1)/32) ? vt : v;
            const int slot=group^((j&1)*partner);
            FloatTile s[2] = {next[0],next[1]};
            LOOP for(short d=4; d<8; d+=2)
                multiply<true>(s[0],s[1],qt[d],qt[d+1],fetch<true>(k+16*d));
            LOOP for(short b=0; b<2; ++b)
                LOOP for(short i=0; i<8; ++i)
                    exchange[slot][(b*8+i)*32+lane]=s[b][i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            LOOP for(short b=0; b<2; ++b)
                LOOP for(short i=0; i<8; ++i)
                    s[b][i] += exchange[slot^partner][(b*8+i)*32+lane];
            LOOP for(short b=0; b<2; ++b)
                LOOP for(short i=0; i<8; ++i)
                    s[b][i] *= 1.44269504089f/16.f;
            if(j>=unmasked) {
                LOOP for(short b=0; b<2; ++b)
                    LOOP for(short r=0; r<2; ++r)
                        LOOP for(short c=0; c<4; ++c)
                            if(j*32 + b*16 + x+c > prefix + (PANEL ? min(qr+r*8,nq-1) : qr+r*8))
                                s[b][r*4+c] = low;
            }
            float2 hi=peak;
            // The two key fragments use the same lane layout. Find their
            // maximum before shuffling. Keep the mass reductions separate.
            FloatTile tops;
            LOOP for(short i=0; i<8; ++i)
                tops[i]=metal::max(s[0][i],s[1][i]);
            LOOP for(short r=0; r<2; ++r)
                hi[r]=reduce_row<true>(hi[r],tops,r*4);
            LOOP for(short b=0; b<2; ++b)
                LOOP for(short r=0; r<2; ++r)
                    LOOP for(short c=0; c<4; ++c)
                        s[b][4*r+c]=metal::fast::exp2(s[b][4*r+c]-hi[r]);
            Fragment values[4];
            values[0]=fetch<false>(rows_v);
            float2 scale=metal::fast::exp2(peak-hi);
            peak=hi;
            mass*=scale;
            LOOP for(short b=0; b<2; ++b)
                LOOP for(short r=0; r<2; ++r)
                    mass[r]=reduce_row<false>(mass[r],s[b],r*4);
            // Keep the numerator rescale 1 value product ahead on full panels.
            constexpr short ahead = FRAGMENTS == 56 ? 2 : 8;
            LOOP for(short d=0; d<ahead; ++d)
                LOOP for(short r=0; r<2; ++r)
                    LOOP for(short c=0; c<4; ++c)
                        ot[d][4*r+c]*=scale[r];
            simdgroup_barrier(mem_flags::mem_none);
            // Interleave the last two value products with the next block's
            // first two key products. Never look ahead on the last block.
            if(!last) k+=32*256;
            next[0]=next[1]=FloatTile(0.f);
            LOOP for(short d=0; d<8; d+=2) {
                if(d<6) values[d/2+1]=fetch<false>(rows_v+16*(d+2));
                if(d+ahead<8)
                    LOOP for(short h=0; h<2; ++h)
                        LOOP for(short r=0; r<2; ++r)
                            LOOP for(short c=0; c<4; ++c)
                                ot[d+ahead+h][4*r+c]*=scale[r];
                multiply<false>(ot[d],ot[d+1],s[0],s[1],values[d/2]);
                if(!last && d>=4)
                    multiply<true>(next[0],next[1],qt[d-4],qt[d-3],fetch<true>(k+16*(d-4)));
            }
            v+=32*256;
        }
    }
    float2 reciprocal=1.f/mass;
    if constexpr (PANEL != 0) {
        constexpr int tm = int(PANEL)==3 ? 3 : 4;
        const int frag=qr/16;
        const int slot=(((frag/tm)*256 + head*16 + offset/16)*tm + frag%tm)*32 + lane;
        LOOP for(short d=0; d<8; ++d) {
            HalfTile packed;
            LOOP for(short r=0; r<2; ++r) {
                const int row=min(qr+r*8,nq-1);
                LOOP for(short c=0; c<4; ++c) {
                    bfloat att = bfloat(ot[d][4*r+c]*reciprocal[r]);
                    bfloat z = qg[row*8192+head*512+256+offset+d*16+c];
                    auto u = 1 / (1 + metal::precise::exp(metal::abs(z)));
                    bfloat gate = z < 0 ? u : 1-u;
                    packed[4*r+c] = att * gate;
                }
            }
            ((device HalfTile*)result)[slot+d*tm*32]=packed;
        }
        return;
    }
    LOOP for(short r=0; r<2; ++r) {
        const int row=qr+r*8;
        if(row<nq){
            const int address=row*4096+head*256+offset;
            LOOP for(short d=0; d<8; ++d)
                LOOP for(short c=0; c<4; ++c) {
                    bfloat att = bfloat(ot[d][4*r+c]*reciprocal[r]);
                    if constexpr (GATED) {
                        // Match MLX's sigmoid, including both BF16 roundings.
                        bfloat x = qg[row*8192+head*512+256+offset+d*16+c];
                        auto u = 1 / (1 + metal::precise::exp(metal::abs(x)));
                        bfloat gate = x < 0 ? u : 1-u;
                        att = att * gate;
                    }
                    result[address+d*16+c] = att;
                }
        }
    }
"""


# Inspect the original layout before making the full backing arrays contiguous.
# MLX reads through the end of the 32-row tile for caches with head padding.
# For interleaved layouts it zero-fills the spare rows, which matters for NaNs.
_TAIL = r"""
    const int i = thread_position_in_grid.x;
    const int head = i / 8192;
    const int row = ((valid - 1) / 32) * 32 + ((i / 256) % 32);
    const int col = i % 256;
    const int padded = ((valid + 31) / 32) * 32;
    const bool backed = has_rows(keys_strides, padded) && has_rows(values_strides, padded);
    tail[i] = row < valid || backed
        ? values[head*values_strides[1] + row*values_strides[2] + col*values_strides[3]]
        : bfloat(0);
"""
_TAIL_HEADER = r"""
inline bool has_rows(const constant int64_t* stride, int count) {
    return stride[3] == 1 && stride[2] > 0 && stride[1] >= count*stride[2]
        && stride[1] % stride[2] == 0;
}
"""


@lru_cache(maxsize=1)
def _tail_kernel():
    return mx.fast.metal_kernel(
        name="qwen_attention_tail", input_names=["keys", "values", "valid"],
        output_names=["tail"], source=_TAIL, header=_TAIL_HEADER, ensure_row_contiguous=False)


@lru_cache(maxsize=1)
def _prefill_kernel():
    return mx.fast.metal_kernel(
        name="qwen_causal_prefill", input_names=["query", "key", "value", "valid", "tail", "qg"],
        output_names=["result"], source=_BODY, header=_HEADER, ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"})


def _long(q, keys, values, valid, qg=None, *, panel=False):
    # A full 32-key tile must fit in the allocated buffer. Causal masking
    # uses the logical offset. Values in the reserved tail should be finite.
    n = q.shape[2]
    panel = panel and 895 <= n <= 912 and qg is not None
    partial = panel and n > 896
    blocks = (n + 31) // 32
    # Each KV head serves two pairs of query heads at each fragment.
    paired = panel or (qg is not None and 1791 <= n <= 1808)
    fragments = (n + 15) // 16 if paired else 0
    grid = (128 * fragments * 2, 4, 1) if paired else (128 * blocks, 16, 1)
    tail = _tail_kernel()(
        inputs=[keys, values, valid], grid=(4 * 32 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(4, 32, 256)], output_dtypes=[mx.bfloat16])[0]
    output = _prefill_kernel()(
        inputs=[q, keys, values, valid, tail, q if qg is None else qg],
        template=[("WM", 2), ("GATED", qg is not None), ("PANEL", 3 if partial else panel),
                  ("FRAGMENTS", fragments)],
        grid=grid, threadgroup=(128, 1, 1),
        output_shapes=[(19, 256, 3, 32, 8) if partial else
                       (14, 256, 4, 32, 8) if panel else (1, n, 16, 256)],
        output_dtypes=[mx.bfloat16])[0]
    if panel:
        return output
    if qg is not None:
        return output.reshape(1, n, 4096)
    return output.transpose(0, 2, 1, 3)


# Tile 16 rows across the four query heads sharing one value head. Each
# simdgroup computes 32 output channels, preserving MLX's FP32 accumulation
# and its order over the sequence dimension. Keep the partial tile guarded.
_DRAFT_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define LOOP _Pragma("clang loop unroll(full)")
using namespace mpp::tensor_ops;
"""
_PRODUCT = r"""
    const int lane = thread_index_in_simdgroup;
    const int x = ((lane & 1) << 2) | (lane & 8);
    const int y = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const int length = prob_shape[2];
    const int rows = prob_shape[1];
    const int strips = (rows + 15) / 16;
    const int tile = thread_position_in_grid.x / 32;
    const int head = (tile / 8) / strips;
    const int row = 16 * ((tile / 8) % strips);
    const int col = 32 * (tile % 8);
    const device bfloat* p = prob + (head * rows + row) * length;
    const device bfloat* v = value + head * value_strides[1] + col;
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    LOOP for (int i=0; i<16; ++i) acc[i] = 0.f;

    const int r0 = min(y, rows - row - 1);
    const int r1 = min(y+8, rows - row - 1);
    int base = 0;
    for (; base + BK <= length; base += BK) {
        LOOP for (int pos=0; pos<BK; pos+=16) {
            LOOP for (int j=0; j<4; ++j) {
                a[j] = p[r0*length + base + pos + x + j];
                a[4+j] = p[r1*length + base + pos + x + j];
                LOOP for (int d=0; d<2; ++d) {
                    b[8*d+j] = v[(base + pos + y)*256 + d*16 + x+j];
                    b[8*d+4+j] = v[(base + pos + y+8)*256 + d*16 + x+j];
                }
            }
            op.run(a,b,acc);
        }
    }
    for (; base < length; base += 16) {
        LOOP for (int j=0; j<4; ++j) {
            int t = base + x + j;
            a[j] = t < length ? p[r0*length + t] : bfloat(0);
            a[4+j] = t < length ? p[r1*length + t] : bfloat(0);
            LOOP for (int d=0; d<2; ++d) {
                int c = d*16 + x+j;
                b[8*d+j] = base+y < length ? v[(base+y)*256 + c] : bfloat(0);
                b[8*d+4+j] = base+y+8 < length ? v[(base+y+8)*256 + c] : bfloat(0);
            }
        }
        op.run(a,b,acc);
    }
    LOOP for (int r=0; r<2; ++r) {
        int i = row+y+8*r;
        if (i < rows) {
            int off = (head*rows+i)*256 + col+x;
            LOOP for (int d=0; d<2; ++d)
                LOOP for (int j=0; j<4; ++j)
                    dst[off+d*16+j] = bfloat(acc[8*d+4*r+j]);
        }
    }
"""


@lru_cache(maxsize=1)
def _product_kernel():
    return mx.fast.metal_kernel(
        name="qwen_draft_values", input_names=["prob", "value"], output_names=["dst"],
        source=_PRODUCT, header=_DRAFT_HEADER, ensure_row_contiguous=True,
        compile_options={"math_mode": "safe"})


_SCORES = r"""
    constexpr uint R = 15;
    const uint len=valid, n=q_shape[2];
    const uint lane=thread_index_in_simdgroup%16;
    const uint row=thread_position_in_grid.x/16;
    const uint head=thread_position_in_grid.z;
    // Each half of a SIMD group handles one key and all pending rows.
    // Keep the 16-lane reduction and FP32 accumulation of the MLX GEMV.
    const device bfloat4* keys = (const device bfloat4*)(k+(head/4)*k_strides[1]+min(row,len-1)*256);
    const device bfloat4* query = (const device bfloat4*)(q+head*n*256);
    float dotp[R]={};
    #pragma clang loop unroll(full)
    for(int j=0;j<4;++j) {
        float4 w=float4(keys[j*16+lane]);
        #pragma clang loop unroll(full)
        for(uint r=0;r<R;++r)
            dotp[r] += dot(w,float4(query[min(r,n-1)*64+j*16+lane]));
    }
    #pragma clang loop unroll(full)
    for(uint r=0;r<R;++r)
        #pragma clang loop unroll(full)
        for(ushort d=8;d>0;d/=2)
            dotp[r]+=simd_shuffle_down(dotp[r],d);
    if(lane==0 && row<len){
        #pragma clang loop unroll(full)
        for(uint r=0;r<R;++r)
            if(r<n)
                score[(head*n+r)*len+row]=row<=len-n+r ? bfloat(dotp[r]) : bfloat(-3.38953138925e38f);
    }
"""


@lru_cache(maxsize=1)
def _score_kernel():
    return mx.fast.metal_kernel(
        name="qwen_causal_draft_scores", input_names=["q", "k", "valid"], output_names=["score"],
        source=_SCORES, ensure_row_contiguous=True, compile_options={"math_mode": "safe"})


def _draft(q, k, v, valid=None):
    n, m = q.shape[2], k.shape[2] if valid is None else valid
    if n >= 16:
        # MLX routes these query sizes through GEMM, so the four query
        # heads sharing a key head can be tiled as one matrix.
        scores = (q * 0.0625).reshape(1, 4, 4 * n, 256) @ k.swapaxes(-2, -1)
        mask = mx.arange(m - n, m)[:, None] >= mx.arange(m)[None, :]
        scores = mx.where(mask, scores.reshape(1, 16, n, m), mx.finfo(mx.bfloat16).min)
    else:
        # Use one compiled shape for the entire 9–15 row GEMV range.
        scores = _score_kernel()(
            inputs=[q * 0.0625, k, m], grid=(((m + 7) // 8) * 128, 1, 16),
            threadgroup=(128, 1, 1), output_shapes=[(1, 16, n, m)],
            output_dtypes=[mx.bfloat16])[0]
    probs = mx.softmax(scores, axis=-1, precise=True).reshape(4, 4 * n, m)
    threads = 4 * ((4 * n + 15) // 16) * 8 * 32
    return _product_kernel()(
        inputs=[probs, v], grid=(threads, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, 16, n, 256)], output_dtypes=[mx.bfloat16],
        template=[("BK", 64)])[0]


@mx.compile
def _apply_gate(attention, gate):
    return attention * mx.sigmoid(gate)


def gated_output(attention, qg):
    """Accept SDPA in BHLD order and the original unsplit BLD projection."""
    batch, heads, length, width = attention.shape
    gate = qg.reshape(batch, length, heads, 2 * width)[..., width:]
    # Keeping the head dimension separate avoids copying the strided gate.
    output = _apply_gate(attention.transpose(0, 2, 1, 3), gate)
    return output.reshape(batch, length, heads * width)


def attention(q, k, v, *, mask, cache, scale, qg=None, panel=False):
    """Return BHLD or gated BLD. A requested gated panel may fall back to BLD."""
    n, m = q.shape[2], k.shape[2]
    if (_is_supported() and mx.default_device() == mx.gpu
            and type(cache) is KVCache and isinstance(mask, str) and mask == "causal"
            and scale == 0.0625 and 2048 <= m <= 131072
            and q.dtype == k.dtype == v.dtype == mx.bfloat16
            and q.shape == (1, 16, n, 256) and k.shape == v.shape == (1, 4, m, 256)):
        # Pass whole backing arrays to Metal. They are normally contiguous,
        # so the kernels only materialize a copy for unusual cache layouts.
        # Keep the logical length separate from capacity after a rollback.
        keys, values = cache.keys, cache.values
        if (cache.offset == m and keys is not None and values is not None
                and keys.dtype == values.dtype == mx.bfloat16
                and keys.ndim == values.ndim == 4
                and keys.shape[:2] == values.shape[:2] == (1, 4)
                and keys.shape[3] == values.shape[3] == 256):
            capacity = min(keys.shape[2], values.shape[2])
            if qg is None and 9 <= n <= 17 and capacity >= m:
                # The GEMM path uses the logical slice, the custom kernels
                # bound their own accesses to the valid prefix.
                return _draft(q, keys if n < 16 else k, values, m)
            if (512 <= n <= 1024 or 1776 <= n <= 1900) and capacity >= ((m + 31) // 32) * 32:
                if qg is None or (qg.dtype == mx.bfloat16 and qg.shape == (1, n, 8192)):
                    return _long(q, keys, values, m, qg, panel=panel)
    out = qwen.scaled_dot_product_attention(q, k, v, mask=mask, cache=cache, scale=scale)
    return gated_output(out, qg) if qg is not None else out


def full_layer(layer, h, mask, cache, positions, *, draft=None):
    """Drop-in replacement for a full-attention layer in the guarded M5 replay loop."""
    n = h.shape[1]
    if (type(cache) is not KVCache or not isinstance(mask, str) or mask != "causal"
            or not (9 <= n <= 17 or 512 <= n <= 1024) or cache.offset + n < 2048
            or h.shape != (1, n, 4096) or h.dtype != mx.bfloat16):
        return layer(h, mask=mask, cache=cache, position_ids=positions)
    a = layer.self_attn
    x = layer.input_layernorm(h)
    q, k, v, gate, mask = a._prepare_projected_qkv(
        a.q_proj(x), a.k_proj(x), a.v_proj(x), cache, positions, None, mask)
    context = attention(q, k, v, mask=mask, cache=cache, scale=a.scale)
    context = context.transpose(0, 2, 1, 3).reshape(1, n, -1)
    h = h + a.o_proj(context * mx.sigmoid(gate))
    x = layer.post_attention_layernorm(h)
    return h + (layer.mlp(x) if draft is None else draft.mlp(layer.mlp, x))
