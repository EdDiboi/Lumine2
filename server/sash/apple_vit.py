"""Single-image 72-wide BF16 vision attention on the Metal matrix accelerator.

The input and output projections keep their ordinary 1152-column layout.
Rotated queries, keys and values are stored without any padding.
"""

import mlx.core as mx

_HEADER = r"""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;
#define UNROLL _Pragma("clang loop unroll(full)")

template <typename X, bool transposed>
inline void mma(thread float *result, thread const X *left, thread const bfloat *right) {
    constexpr auto layout = matmul2d_descriptor(
        16,32,16,false,transposed,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<layout, metal::execution_simdgroup> op;
    auto a = op.template get_left_input_cooperative_tensor<X,bfloat,float>();
    auto b = op.template get_right_input_cooperative_tensor<X,bfloat,float>();
    auto c = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,
                                                            metal::remove_addrspace_t<decltype(b)>,float>();
    UNROLL for(int i=0;i<8;++i) a[i]=left[i];
    UNROLL for(int i=0;i<16;++i) {
        b[i]=right[i];
        c[i]=result[i];
    }
    op.run(a,b,c);
    UNROLL for(int i=0;i<16;++i) result[i]=c[i];
}

template<bool maximum>
inline float merge(float x, float y) {return maximum ? metal::max(x,y) : x+y;}

template<bool maximum>
inline float reduce_row(thread const float* x, float total) {
    UNROLL for(int tile=0;tile<2;++tile) {
        float a = merge<maximum>(x[tile*8],x[tile*8+1]);
        float b = merge<maximum>(x[tile*8+2],x[tile*8+3]);
        float value = merge<maximum>(a,b);
        value = merge<maximum>(value,simd_shuffle_xor(value,ushort(1)));
        value = merge<maximum>(value,simd_shuffle_xor(value,ushort(8)));
        total = merge<maximum>(total,value);
    }
    return total;
}
"""

_BODY = r"""
    // Each simdgroup owns 16 query rows. A lane holds two rows of four
    // adjacent columns per tile, separated by eight rows.
    const uint lane = thread_index_in_simdgroup;
    const uint head = threadgroup_position_in_grid.y;
    const uint start = threadgroup_position_in_grid.x*G + simdgroup_index_in_threadgroup;
    const uint row = ((lane>>2)&4) | ((lane>>1)&3);
    const uint col = (lane&8) | ((lane&1)<<2);
    const uint query = 16*start + row;
    q += (head*N + query)*W+col;
    k += (head*N + row)*W+col;
    v += (head*N + row)*W+col;
    out += query*1152 + head*72+col;
    // Match MLX's conversion to base-two exponentials at the true width.
    constexpr float scale2 = 0.11785113019775792f * 1.44269504089f;
    // In the final 16-column tile, only eight columns exist. The upper
    // lanes reuse the lower eight keys and values to keep loads in bounds.
    // Their queries are zero and their output columns are discarded.
    bfloat Q[40];
    UNROLL for(int i=0;i<5;++i)
        UNROLL for(int r=0;r<2;++r)
            UNROLL for(int j=0;j<4;++j)
                Q[i*8+r*4+j] = (i<4 || col<8) ? q[r*8*W + i*16 + j] : bfloat(0);
    float O[48] = {};
    constexpr float floorval = -metal::numeric_limits<float>::max();
    float peak[2] = {floorval, floorval};
    float mass[2] = {};
    // Keep the order of MLX's 32-key updates and its two 16-key reductions.
    // Omit the sixth, all-zero Q/K tile that MLX appends for its width 96 path.
    for (int base=0;base<N;base+=32) {
        float S[16] = {};
        UNROLL for(int i=0;i<5;++i) {
            bfloat K[16];
            UNROLL for(int r=0;r<4;++r)
                UNROLL for(int j=0;j<4;++j)
                    K[r*4+j]=k[(base+r*8)*W+i*16+j-((i==4)?(col&8):0)];
            mma<bfloat,true>(S,Q+i*8,K);
        }
        UNROLL for(int i=0;i<16;++i) S[i]*=scale2;
        float factors[2];
        UNROLL for(int r=0;r<2;++r) {
            float hi = reduce_row<true>(S+r*4,peak[r]);
            float factor = metal::fast::exp2(peak[r]-hi);
            peak[r]=hi;
            UNROLL for(int tile=0;tile<2;++tile)
                UNROLL for(int j=0;j<4;++j) {
                    int i=tile*8+r*4+j;
                    S[i]=metal::fast::exp2(S[i]-hi);
                }
            mass[r]=reduce_row<false>(S+r*4,mass[r]*factor);
            factors[r]=factor;
        }
        // Most 32-key blocks leave the running maximum unchanged. Skip the
        // identity rescale and never touch the discarded sixth output tile.
        if (simd_any(factors[0]!=1.f || factors[1]!=1.f)) {
            UNROLL for(int r=0;r<2;++r)
                UNROLL for(int i=0;i<5;++i)
                    UNROLL for(int j=0;j<4;++j)
                        O[i*8+r*4+j]*=factors[r];
        }
        simdgroup_barrier(mem_flags::mem_none);
        // The last 16x32 multiply has only eight useful output columns.
        // Zero the unused right tile locally, without reading past V.
        UNROLL for(int d=0;d<3;++d)
            UNROLL for(int b=0;b<2;++b) {
                bfloat V[16];
                UNROLL for(int t=0;t<2;++t)
                    UNROLL for(int r=0;r<2;++r)
                        UNROLL for(int j=0;j<4;++j)
                            V[t*8+r*4+j] = (2*d+t<5) ? v[(base+b*16+r*8)*W+d*32+t*16+j-((d==2)?(col&8):0)] : bfloat(0);
                mma<float,false>(O+d*16,S+b*8,V);
            }
    }
    // Store the unpadded 72 columns in token-major projection order.
    UNROLL for(int r=0;r<2;++r) {
        float inv = 1.0f/mass[r];
        UNROLL for(int d=0;d<5;++d)
            if (d<4 || col<8)
                UNROLL for(int j=0;j<4;++j)
                    out[r*8*1152+d*16+j] = bfloat(O[d*8+r*4+j]*inv);
    }
"""

_ROTATE = """
    #pragma clang fp contract(off)
    const uint idx = thread_position_in_grid.x;
    const uint d = idx % 9, row = idx / 9;
    const uint h = row % 16, t = row / 16;
    const uint dest = (h * N + t) * 18 + d;
    device bfloat4 *qo = ((device bfloat4*)q) + dest;
    device bfloat4 *ko = ((device bfloat4*)k) + dest;
    device bfloat4 *vo = ((device bfloat4*)v) + dest;
    const float4 c = ((const device float4*)cs)[t*9+d];
    const float4 s = ((const device float4*)sn)[t*9+d];
    const device bfloat4 *p = ((const device bfloat4*)packed) + t*864 + h*18 + d;
    const float4 qa = float4(p[0]), qb = float4(p[9]);
    const float4 ka = float4(p[288]), kb = float4(p[297]);
    qo[0] = bfloat4(qa*c - qb*s);
    qo[9] = bfloat4(qb*c + qa*s);
    ko[0] = bfloat4(ka*c - kb*s);
    ko[9] = bfloat4(kb*c + ka*s);
    vo[0] = p[576];
    vo[9] = p[585];
"""


_rotate = mx.fast.metal_kernel(
    name="vit_rope4_compact", input_names=["packed", "cs", "sn"],
    output_names=["q", "k", "v"], source=_ROTATE)
_attention = mx.fast.metal_kernel(
    name="vit_attention72_compact", input_names=["q", "k", "v"],
    output_names=["out"], source=_BODY, header=_HEADER,
    compile_options={"math_mode": "safe"})


def packed_attention(qkv, cs, sn):
    """Input is a 3520x3456 BF16 projection and FP32 rotary coefficients."""
    n = qkv.shape[0]
    q, k, v = _rotate(
        inputs=[qkv, cs, sn], template=[("N", n)],
        grid=(n * 16 * 9, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, 16, n, 72)] * 3, output_dtypes=[qkv.dtype] * 3)
    return attend(q, k, v)


def attend(q, k, v):
    """Run the compact attention kernel on already rotated head-major inputs."""
    n = q.shape[-2]
    return _attention(
        inputs=[q, k, v], template=[("G", 2), ("N", n), ("W", 72)],
        grid=(2 * n, 16, 1), threadgroup=(64, 1, 1),
        output_shapes=[(n, 1152)], output_dtypes=[q.dtype])[0]
