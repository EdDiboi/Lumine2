"""Paired BF16 M5 projection for one marker and 16 or 17 verifier rows."""
import mlx.core as mx
from sash.apple_affine import _header


_pair_nax = mx.fast.metal_kernel(
    name="lumine_pair_nax", input_names=["marker", "draft", "weight"],
    output_names=["single", "rows"], header=_header, compile_options={"math_mode": "safe"},
    source=r"""
    // Each SIMD group handles two K stripes 128 apart. This keeps the
    // single-row GEMV's sequential adds in one lane while the four NAX
    // verifier stripes have fully independent accumulators.
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
    uint s = simdgroup_index_in_threadgroup;
    uint col = threadgroup_position_in_grid.x * 16;
    Acc partial[2][TM] = {};
    float sum[2][4] = {};
    #pragma clang loop unroll(disable)
    for (uint p = s*64; p < K; p+=256) {
        #pragma clang loop unroll(full)
        for (uint j=0; j<2; ++j) {
            #pragma clang loop unroll(full)
            for (uint b=0; b<4; b+=2) {
                BF f[TM][2], g[2];
                #pragma clang loop unroll(full)
                for (uint t=0; t<2; ++t) {
                    uint off = p + 128*j + 16*(b+t) + c;
                    float4 x = float4(*(const device bfloat4*)(marker + off));
                    #pragma clang loop unroll(full)
                    for (uint h=0; h<2; ++h) {
                        auto w = *(const device bfloat4*)(weight + (col + r + 8*h)*K + off);
                        #pragma clang loop unroll(full)
                        for (uint q=0; q<4; ++q) {
                            g[t][h*4+q] = w[q];
                            sum[h][b+t] += x[q] * float(w[q]);
                        }
                        #pragma clang loop unroll(full)
                        for (uint m=0; m<TM; ++m) {
                            uint row = m == 0 ? r + 8*h : 16;
                            auto v = *(const device bfloat4*)(draft + row*K + off);
                            #pragma clang loop unroll(full)
                            for (uint q=0; q<4; ++q) f[m][t][h*4+q] = v[q];
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint m=0; m<TM; ++m)
                    single_tail(partial[j][m], f[m][0], g[0], f[m][1], g[1]);
            }
        }
    }
    threadgroup Acc saved[2*TM][32];
    threadgroup float4 marker_parts[2][32];
    if (s==1) {
        #pragma clang loop unroll(full)
        for (uint j=0; j<2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m=0; m<TM; ++m)
                saved[j*TM+m][lane] = partial[j][m];
            marker_parts[j][lane] = float4(sum[j][0],sum[j][1],sum[j][2],sum[j][3]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s==0) {
        #pragma clang loop unroll(full)
        for (uint h=0; h<2; ++h) {
            // MLX's single row reduction adds lanes 16, 8, 4, 2, 1 apart.
            float4 a = float4(sum[h][0],sum[h][1],sum[h][2],sum[h][3]) + marker_parts[h][lane];
            float total = (a.x + a.z) + (a.y + a.w);
            total += simd_shuffle_down(total, 8);
            total += simd_shuffle_down(total, 1);
            if (c==0) single[col + r + 8*h] = bfloat(total);
        }
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m) {
            Acc a = partial[0][m] + saved[m][lane];
            a += partial[1][m];
            a += saved[TM+m][lane];
            #pragma clang loop unroll(full)
            for (uint h=0; h<2; ++h) {
                uint row = m*16+r+8*h;
                if (row > 16) continue;
                bfloat4 y;
                #pragma clang loop unroll(full)
                for (uint q=0; q<4; ++q) y[q] = bfloat(a[h*4+q]);
                *(device bfloat4*)(rows + row*N + col + c) = y;
            }
        }
    }
""")


def pair(marker, draft, weight):
    n, k = weight.shape
    length = draft.shape[1]
    assert length in (16, 17) and n % 16 == 0 and k % 256 == 0
    return _pair_nax(
        inputs=[marker, draft, weight], template=[("N", n), ("K", k), ("TM", length - 15)],
        grid=(n*4, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, n), (1, length, n)], output_dtypes=[mx.bfloat16]*2)
