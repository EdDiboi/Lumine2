"""Share each packed affine-8 weight load between the marker and its verifier.

MLX's marker accumulates a dot and an input sum for each group of eight
values. The verifier multiplies independently rounded BF16 weights on the
matrix units. Their inner products and final reductions must stay distinct.
"""
import mlx.core as mx
import mlx.nn as nn

from sash.apple_affine import _affine, _header


_project = mx.fast.metal_kernel(
    name="lumine_marker_and_draft_affine8",
    input_names=["marker", "draft", "w", "scales", "biases"],
    output_names=["single", "rows"],
    compile_options={"math_mode": "safe"},
    header="""
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using B8 = vec<bfloat, 8>;
""",
    source="""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = ((lane>>2)&4) | ((lane>>1)&3);
    const uint c = ((lane>>2)&2) | (lane&1);
    const uint length = draft_shape[1];
    const uint n = threadgroup_position_in_grid.x * 16;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 16, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto acc = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(b)>, float>();
    float dotm[2][4] = {};
    float out[4][8] = {};
    // Even and odd 128-wide slabs belong to separate SIMD groups. Each
    // group keeps four of the verifier's eight K partitions in registers.
    #pragma clang loop unroll(disable)
    for (uint k=sg*128; k<K; k+=1024) {
        #pragma unroll
        for (uint h=0; h<4; h++) {
            const uint kk = k + h*256 + c*32;
            uint4 words[2][2];
            float s[2], bias[2];
            #pragma unroll
            for (uint t=0; t<2; t++) {
                const uint off = (n+r+t*8)*K + kk;
                words[t][0] = *(const device uint4*)(w+off/4);
                words[t][1] = *(const device uint4*)(w+off/4+4);
                s[t] = scales[off/64];
                bias[t] = biases[off/64];
            }
            #pragma unroll
            for (uint j=0; j<4; j++) {
                const B8 m = *(const device B8*)(marker+kk+j*8);
                float sum = 0.f;
                #pragma unroll
                for (uint i=0; i<8; i++) sum += float(m[i]);
                B8 x[2];
                #pragma unroll
                for (uint t=0; t<2; t++) {
                    const uint rr = r + 8*t;
                    x[t] = rr<length ? *(const device B8*)(draft+rr*K+kk+j*8) : B8(0);
                }
                float prod[2] = {};
                #pragma unroll
                for (uint p=0; p<2; p++) {
                    #pragma unroll
                    for (uint t=0; t<2; t++) {
                        const uint word = words[t][j>>1][(j&1)*2+p];
                        float4 vals = float4(as_type<uchar4>(word));
                        #pragma unroll
                        for (uint i=0; i<4; i++) {
                            prod[t] += float(m[p*4+i])*vals[i];
                            b[p*8+t*4+i] = bfloat(s[t]*vals[i]+bias[t]);
                        }
                    }
                    #pragma unroll
                    for (uint i=0; i<8; i++) a[p*8+i] = x[i>>2][4*p+(i&3)];
                }
                #pragma unroll
                for (uint i=0; i<8; i++) acc[i] = out[h][i];
                op.run(a,b,acc);
                #pragma unroll
                for (uint i=0; i<8; i++) out[h][i] = acc[i];
                #pragma unroll
                for (uint t=0; t<2; t++) dotm[t][j] += s[t]*prod[t] + sum*bias[t];
            }
        }
    }

    // Transpose both halves into the marker's original 32-lane reduction.
    threadgroup float4 qmv[16*8];
    #pragma unroll
    for (uint t=0; t<2; t++)
        qmv[(r+t*8)*8+sg*4+c] = float4(dotm[t][0], dotm[t][1], dotm[t][2], dotm[t][3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint t=0; t<8; t++) {
        const uint col = t*2 + sg;
        float total = simd_sum(((threadgroup float*)qmv)[col*32+lane]);
        if (!lane) single[n+col] = bfloat(total);
    }

    // The verifier adds the eight partitions in order, then rounds once.
    threadgroup float4 partial[7*2*32];
    #pragma unroll
    for (uint h=0; h<4; h++) {
        uint part = sg + 2*h;
        if (part) {
            #pragma unroll
            for (uint t=0; t<2; t++) {
                float4 v;
                #pragma unroll
                for (uint p=0; p<4; p++) v[p] = out[h][t*4+p];
                partial[((part-1)*2+t)*32+lane] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        #pragma unroll
        for (uint t=0; t<2; t++) {
            float4 result;
            #pragma unroll
            for (uint p=0; p<4; p++) result[p] = out[0][t*4+p];
            #pragma unroll
            for (uint part=0; part<7; part++) result += partial[(part*2+t)*32+lane];
            uint rr = r + t*8;
            if (rr<length) *(device bfloat4*)(rows+rr*N+n+c*4) = bfloat4(result);
        }
    }
""")


_long = mx.fast.metal_kernel(
    name="lumine_marker_and_draft_affine8_17",
    input_names=["marker", "draft", "w", "scales", "biases"], output_names=["single", "rows"],
    compile_options={"math_mode": "safe"}, header=_header,
    source="""
    const uint lane = thread_index_in_simdgroup;
    const uint r = ((lane>>2)&4) | ((lane>>1)&3);
    const uint c = ((lane>>2)&2) | (lane&1);
    const uint n = threadgroup_position_in_grid.x * 16;
    const uint channel = r + 8*(c&1);
    float dotm[16] = {};
    Acc out[2] = {};
    // The verifier uses contiguous split-K partitions at 17 rows.
    // Marker lanes accumulate in order across those partition boundaries.
    #pragma clang loop unroll(disable)
    for (uint part=0; part<WK; ++part) {
        Acc acc[2] = {};
        #pragma clang loop unroll(disable)
        for (uint k=part*(K/WK); k<(part+1)*(K/WK); k+=256) {
            #pragma clang loop unroll(disable)
            for (uint g=0; g<4; ++g) {
                const uint base = k + 64*g;
                float scale[2], bias[2];
                #pragma unroll
                for (uint t=0; t<2; ++t) {
                    const uint off = ((n+r+t*8)*K + base)/64;
                    scale[t] = float(scales[off]);
                    bias[t] = float(biases[off]);
                }
                #pragma unroll
                for (uint b=0; b<2; ++b) {
                    BF x[2][2], wt[2];
                    #pragma unroll
                    for (uint j=0; j<2; ++j) {
                        const uint kk = base + b*32 + j*16;
                        const uint km = kk + (c&2)*4;
                        const uint2 q = *(const device uint2*)(w + ((n+channel)*K + km)/4);
                        const BF m = *(const device BF*)(marker + km);
                        float sum=0.f, prod=0.f;
                        #pragma unroll
                        for (uint i=0; i<8; ++i) {
                            sum += float(m[i]);
                            prod += float(m[i]) * float(uchar(q[i>>2]>>(8*(i&3))));
                        }
                        dotm[4*g+2*b+j] += scale[c&1]*prod + sum*bias[c&1];
                        // Exchange one packed word with the adjacent lane to
                        // map the same bytes to the verifier's 16-wide tile.
                        const uint other = simd_shuffle_xor(q[1-(c&1)], 1);
                        #pragma unroll
                        for (uint t=0; t<2; ++t) {
                            const uint word = t==(c&1) ? q[t] : other;
                            const float4 vals = float4(as_type<uchar4>(word));
                            const bfloat4 v = bfloat4(scale[t]*vals+bias[t]);
                            const bfloat4 a = *(const device bfloat4*)(draft+(r+8*t)*K+kk+c*4);
                            const bfloat4 z = *(const device bfloat4*)(draft+16*K+kk+c*4);
                            #pragma unroll
                            for (uint i=0; i<4; ++i) {
                                wt[j][4*t+i] = v[i];
                                x[0][j][4*t+i] = a[i];
                                x[1][j][4*t+i] = z[i];
                            }
                        }
                    }
                    #pragma unroll
                    for (uint t=0; t<2; ++t)
                        single_tail(acc[t], x[t][0], wt[0], x[t][1], wt[1]);
                }
            }
        }
        #pragma unroll
        for (uint t=0; t<2; ++t) out[t] = part ? out[t]+acc[t] : acc[t];
    }
    threadgroup float qmv[16*32];
    #pragma unroll
    for (uint i=0; i<16; ++i) qmv[channel*32+2*i+(c>>1)] = dotm[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint t=0; t<16; ++t) {
        float total = simd_sum(qmv[t*32+lane]);
        if (!lane) single[n+t] = bfloat(total);
    }
    #pragma unroll
    for (uint t=0; t<2; ++t) {
        #pragma unroll
        for (uint j=0; j<2; ++j) {
            const uint row = t*16 + r + j*8;
            if (row < 17) {
                bfloat4 v;
                #pragma unroll
                for (uint i=0; i<4; ++i) v[i] = bfloat(out[t][4*j+i]);
                *(device bfloat4*)(rows+row*N+n+c*4) = v;
            }
        }
    }
""")


def pair(proj, marker, draft):
    """Called only on the validated unpadded M5 action prediction path."""
    k = marker.shape[-1]
    n = proj.weight.shape[0]
    if (marker.dtype != mx.bfloat16 or draft.dtype != mx.bfloat16
            or marker.shape != (1, 1, k) or draft.ndim != 3 or draft.shape != (1, draft.shape[1], k)
            or not 9 <= draft.shape[1] <= 17
            or (k, n) not in ((4096, 1024), (4096, 4096), (4096, 8192), (4096, 12288), (12288, 4096))
            or type(proj) is not nn.QuantizedLinear or proj.training or not _affine(proj, k, n)):
        return proj(marker), proj(draft)
    if draft.shape[1] == 17:
        # M5 Max only, checked when enabling joint predictions.
        wk = min(4, 16384 // n)
        return _long(
            inputs=[marker, draft, proj.weight, proj.scales, proj.biases],
            template=[("N", n), ("K", k), ("WK", wk)], grid=(n*2, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(1, 1, n), (1, 17, n)], output_dtypes=[mx.bfloat16]*2)
    return _project(
        inputs=[marker, draft, proj.weight, proj.scales, proj.biases],
        template=[("N", n), ("K", k)], grid=(n*4, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, n), (1, draft.shape[1], n)], output_dtypes=[mx.bfloat16]*2)
