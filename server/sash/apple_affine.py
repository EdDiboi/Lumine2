"""Fused affine SwiGLU and residual additions for long language prefill sequences."""

import mlx.core as mx
import mlx.nn as nn

_header = """
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using BF = vec<bfloat, 8>;
using Acc = vec<float, 8>;

inline void accumulate(thread Acc& gate, thread Acc& up, const thread BF& input,
                       const thread BF& gate_weight, const thread BF& up_weight) {
    using namespace mpp::tensor_ops;
    constexpr auto d = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto c = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
    #pragma clang loop unroll(full)
    for (uint i=0; i<8; ++i) {
        a[i]=input[i];
        b[i]=gate_weight[i];
        b[i+8]=up_weight[i];
        c[i]=gate[i];
        c[i+8]=up[i];
    }
    op.run(a,b,c);
    #pragma clang loop unroll(full)
    for (uint i=0; i<8; ++i) {
        gate[i]=c[i];
        up[i]=c[i+8];
    }
}

// Each lane decodes half of one group into a double-buffered shared tile.
struct AffineHalf {
    uint word[8];
    bfloat scale;
    bfloat bias;

    void read(const device uint* weights, const device bfloat* scales,
              const device bfloat* offsets, uint k) thread {
        #pragma clang loop unroll(full)
        for (short i=0; i<8; ++i) word[i]=weights[k/4+i];
        scale=scales[k/64];
        bias=offsets[k/64];
    }

    void write(threadgroup bfloat* dst) const thread {
        #pragma clang loop unroll(full)
        for (short j=0; j<4; ++j) {
            BF part;
            #pragma clang loop unroll(full)
            for (short i=0; i<8; ++i) {
                uchar q=uchar(word[2*j+i/4] >> (8*(i%4)));
                part[i]=bfloat(float(scale)*float(q)+float(bias));
            }
            ((threadgroup BF*)dst)[j]=part;
        }
    }
};
"""

_prefix = """
    constexpr uint stride=72, block=64*stride;
    threadgroup bfloat buf[2*block];
    uint sg=simdgroup_index_in_threadgroup;
    uint lane=thread_index_in_simdgroup;
"""

_paired = """    uint col=threadgroup_position_in_grid.x*32;
    uint row=threadgroup_position_in_grid.y*64+sg*16;
    int kdim=x_shape[2], rows=x_shape[1], n=gate_shape[0];
    uint r=((lane>>2)&4) | ((lane>>1)&3);
    uint c=(((lane>>2)&2) | (lane&1))*4;
    // Two adjacent SIMD groups load the same 16 output channels from
    // opposite projections. Every group multiplies all four fragments.
    uint filter=col+(sg/2)*16+lane/2;
    auto weights=((sg&1)?up:gate) + filter*(kdim/4)+(lane&1)*8;
    auto scales=((sg&1)?us:gs) + filter*(kdim/64);
    auto offsets=((sg&1)?ub:gb) + filter*(kdim/64);
"""

_linear_body = """    int kdim=x_shape[2], rows=x_shape[1], n=w_shape[0];
    uint r=((lane>>2)&4) | ((lane>>1)&3);
    uint c=(((lane>>2)&2) | (lane&1))*4;
    uint filter=col+sg*16+lane/2;
    auto weights=w+filter*(kdim/4)+(lane&1)*8;
    auto scales=s+filter*(kdim/64);
    auto offsets=bias+filter*(kdim/64);
"""

_linear = """    uint col=threadgroup_position_in_grid.x*64;
    uint row=threadgroup_position_in_grid.y*64+sg*16;
""" + _linear_body

_linear_flat = """    uint col=(threadgroup_position_in_grid.x%64)*64;
    uint row=(threadgroup_position_in_grid.x/64)*64+sg*16;
""" + _linear_body

_matmul = """    auto dst=buf+(sg*16+lane/2)*stride+(lane&1)*32;
    auto src=buf+r*stride+c;
    auto x0=x+min(row+r,uint(rows-1))*kdim+c;
    auto x1=x+min(row+r+8,uint(rows-1))*kdim+c;

    AffineHalf raw;
    raw.read(weights,scales,offsets,0);
    raw.write(dst);
    Acc output[4]={};
    bfloat4 current[4][2];
    if (row<rows) {
        #pragma clang loop unroll(full)
        for (short j=0; j<4; ++j) {
            current[j][0]=*(const device bfloat4*)(x0+16*j);
            current[j][1]=*(const device bfloat4*)(x1+16*j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k=0; k<kdim; k+=64) {
        bool more=k+64<kdim;
        if (more) raw.read(weights,scales,offsets,k+64);
        if (row<rows) {
            bfloat4 next[4][2];
            int lookahead=more?k+64:k;
            #pragma clang loop unroll(full)
            for (short j=0; j<4; ++j) {
                next[j][0]=*(const device bfloat4*)(x0+lookahead+16*j);
                next[j][1]=*(const device bfloat4*)(x1+lookahead+16*j);
            }
            auto tile=src+((k/64)&1)*block;
            #pragma clang loop unroll(full)
            for (short j=0; j<4; ++j) {
                BF act;
                #pragma clang loop unroll(full)
                for (short i=0; i<8; ++i) act[i]=current[j][i/4][i%4];
                #pragma clang loop unroll(full)
                for (short t=0; t<4; t+=2) {
                    BF b[2];
                    #pragma clang loop unroll(full)
                    for (short h=0; h<4; ++h) {
                        auto p=tile+(16*t+8*h)*stride+16*j;
                        auto u=*(const threadgroup bfloat4*)p;
                        #pragma clang loop unroll(full)
                        for (short i=0; i<4; ++i) b[h/2][(h%2)*4+i]=u[i];
                    }
                    accumulate(output[t],output[t+1],act,b[0],b[1]);
                }
            }
            #pragma clang loop unroll(full)
            for (short j=0; j<4; ++j) {
                current[j][0]=next[j][0];
                current[j][1]=next[j][1];
            }
        }
        if (more) raw.write(dst+(((k/64)+1)&1)*block);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_silu = """    for (uint t=0; t<4; t+=2) {
        for (uint h=0; h<2; ++h) {
            uint rr=row+r+8*h;
            if (rr>=rows) continue;
            bfloat4 v;
            for (uint i=0; i<4; ++i) {
                bfloat g=bfloat(output[t][4*h+i]);
                bfloat u=bfloat(output[t+1][4*h+i]);
                v[i]=lut[as_type<ushort>(g)]*u;
            }
            *(device bfloat4*)(y+rr*n+col+8*t+c)=v;
        }
    }
"""

_residual = """
    for (uint t=0; t<4; ++t) {
        for (uint h=0; h<2; ++h) {
            uint rr=row+r+8*h;
            if (rr>=rows) continue;
            uint off=rr*n+col+16*t+c;
            bfloat4 res=*(const device bfloat4*)(residual+off);
            bfloat4 v;
            for (uint i=0; i<4; ++i) {
                bfloat p=bfloat(output[t][4*h+i]);
                v[i]=res[i]+p;
            }
            *(device bfloat4*)(y+off)=v;
        }
    }
"""

_swiglu_kernel = mx.fast.metal_kernel(
    name="prefill_affine_swiglu",
    input_names=["x", "gate", "gs", "gb", "up", "us", "ub", "lut"],
    output_names=["y"],
    header=_header,
    source=_prefix + _paired + _matmul + _silu,
)

_add_kernel = mx.fast.metal_kernel(
    name="prefill_affine_residual",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear + _matmul + _residual,
)


_flat_add_kernel = mx.fast.metal_kernel(
    name="prefill_affine_flat_residual",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear_flat + _matmul + _residual,
)


def _dense(proj, k, n):
    return (type(proj) is nn.Linear and "bias" not in proj
            and proj.weight.dtype == mx.bfloat16 and proj.weight.shape == (n, k))


def _affine(proj, k, n):
    return (type(proj) is nn.QuantizedLinear and proj.mode == "affine"
            and proj.bits == 8 and proj.group_size == 64 and "bias" not in proj
            and proj.weight.dtype == mx.uint32 and proj.weight.shape == (n, k // 4)
            and proj.scales.dtype == mx.bfloat16 and proj.scales.shape == (n, k // 64)
            and proj.biases is not None and proj.biases.dtype == mx.bfloat16
            and proj.biases.shape == (n, k // 64))


def _prefill(x):
    return (x.dtype == mx.bfloat16 and x.ndim == 3 and x.shape[0] == 1
            and (768 <= x.shape[1] <= 1024 or 1792 <= x.shape[1] <= 1900))


def _weights(proj):
    return [proj.weight, proj.scales, proj.biases]


def project_residual(proj, x, residual):
    """Apply an output or down projection in the validated M5 prefill branch."""
    if (not _prefill(x) or x.shape[2] not in (4096, 12288)
            or residual.shape != (1, x.shape[1], 4096) or residual.dtype != mx.bfloat16
            or not _affine(proj, x.shape[2], 4096)):
        return residual + proj(x)
    # The merged two-frame batch benefits from a single row-major dispatch.
    tiles = (x.shape[1] + 63) // 64
    flat = x.shape[1] >= 1792
    kernel = _flat_add_kernel if flat else _add_kernel
    return kernel(
        inputs=[x, *_weights(proj), residual],
        grid=(tiles * 64 * 128, 1, 1) if flat else (64 * 128, tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[residual.shape], output_dtypes=[mx.bfloat16],
    )[0]


def prefill_mlp(mlp, x, lut, residual=None):
    """Use only in the batch-one M5 prefill branch with the original SiLU table."""
    if type(mlp.gate_proj) is nn.Linear:
        from sash.apple_dense import dense_mlp

        output = dense_mlp(mlp, x, lut, residual)
        if output is not None:
            return output
    if (not _prefill(x) or x.shape[2] != 4096 or lut is None
            or lut.dtype != mx.bfloat16 or lut.shape != (65536,)
            or not _affine(mlp.gate_proj, 4096, 12288)
            or not _affine(mlp.up_proj, 4096, 12288)):
        return mlp(x) if residual is None else residual + mlp(x)
    m = x.shape[1]
    act = _swiglu_kernel(
        inputs=[x, *_weights(mlp.gate_proj), *_weights(mlp.up_proj), lut],
        grid=(384 * 128, (m + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, m, 12288)], output_dtypes=[mx.bfloat16],
    )[0]
    if residual is None:
        return mlp.down_proj(act)
    return project_residual(mlp.down_proj, act, residual)
