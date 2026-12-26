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

// Each SIMD group also owns a 16-column fragment of the partial row tile.
inline void single_tail(thread Acc& result, const thread BF& input,
                       const thread BF& weight, const thread BF& input_1,
                       const thread BF& weight_1) {
    using namespace mpp::tensor_ops;
    constexpr auto d = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d, metal::execution_simdgroup> op;
    auto a = op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b = op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto c = op.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,float>();
    #pragma clang loop unroll(full)
    for (uint i=0; i<8; ++i) {
        a[i]=input[i];
        b[i]=weight[i];
        b[i+8]=weight_1[i];
        c[i]=result[i];
        a[i+8]=input_1[i];
    }
    op.run(a,b,c);
    #pragma clang loop unroll(full)
    for (uint i=0; i<8; ++i) {
        result[i]=c[i];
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
#ifdef GDN_FIRST
    // Read Q0, K0 and V0 directly from the original affine groups.
    n=4096;
    filter+=min(col/1024,2u)*1024;
#endif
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

_matmul_start = """    auto dst=buf+(sg*16+lane/2)*stride+(lane&1)*32;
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
"""

_matmul_end = """            }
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

_matmul = _matmul_start + _matmul_end

# Share the first tile's decoded weights with the last one to sixteen rows.
# Each group computes a different column fragment. The two 16-wide K steps
# feed one 32-wide multiplication, preserving the accumulation order.
_tail_inputs = """
    uint extra=uint(x_shape[1]/64)*64;
    auto x2=x+min(extra+r,uint(rows-1))*kdim+c;
    auto x3=x+min(extra+r+8,uint(rows-1))*kdim+c;
    Acc tail={};
    BF carry_a,carry_b;
"""

_tail_step = """
                BF aa,bb;
                auto b0=*(const threadgroup bfloat4*)(tile+sg*16*stride+16*j);
                auto b1=*(const threadgroup bfloat4*)(tile+(sg*16+8)*stride+16*j);
                auto a0=*(const device bfloat4*)(x2+k+16*j);
                auto a1=*(const device bfloat4*)(x3+k+16*j);
                #pragma clang loop unroll(full)
                for (short i=0; i<4; ++i) {
                    aa[i]=a0[i]; aa[i+4]=a1[i];
                    bb[i]=b0[i]; bb[i+4]=b1[i];
                }
                if (j&1) {
                    single_tail(tail,carry_a,carry_b,aa,bb);
                } else {
                    carry_a=aa;
                    carry_b=bb;
                }
"""

_tail_matmul = _tail_inputs + _matmul_start + _tail_step + _matmul_end

_tail_silu = """
    // Odd groups publish up values. Even groups hold the matching gates.
    if (sg&1) {
        for(uint i=0;i<8;i++)buf[(sg*32+lane)*8+i]=bfloat(tail[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!(sg&1)) {
        for (uint h=0;h<2;++h) {
            uint rr=extra+r+8*h;
            if (rr>=rows) continue;
            bfloat4 v;
            for (uint i=0;i<4;++i) {
                bfloat a=bfloat(tail[4*h+i]);
                bfloat b=buf[((sg+1)*32+lane)*8+h*4+i];
                v[i]=lut[as_type<ushort>(a)]*b;
            }
            *(device bfloat4*)(y+rr*n+col+8*sg+c)=v;
        }
    }
"""

_query = """
    for (uint t=0; t<4; ++t) {
        for (uint h=0; h<2; ++h) {
            uint rr=row+r+8*h;
            if (rr>=rows) continue;
            bfloat4 v;
            for (uint i=0; i<4; ++i) v[i]=bfloat(output[t][4*h+i]);
            *(device bfloat4*)(y+rr*n+col+16*t+c)=v;
        }
    }
"""

_tail_query = """
    for (uint h=0; h<2; ++h) {
        uint rr=extra+r+8*h;
        if (rr>=rows) continue;
        bfloat4 v;
        for (uint i=0; i<4; ++i) v[i]=bfloat(tail[4*h+i]);
        *(device bfloat4*)(y+rr*n+col+16*sg+c)=v;
    }
"""

_tail_residual = """
    for (uint h=0;h<2;++h) {
        uint rr=extra+r+8*h;
        if (rr>=rows) continue;
        uint off=rr*n+col+sg*16+c;
        bfloat4 res=*(const device bfloat4*)(residual+off);
        bfloat4 v;
        for (uint i=0;i<4;++i) v[i]=res[i]+bfloat(tail[4*h+i]);
        *(device bfloat4*)(y+off)=v;
    }
"""

def _with_tail(extra, finish, condition="threadgroup_position_in_grid.y==0"):
    return (
        f"    if ({condition}) {{\n"
        + _tail_matmul + extra + finish
        + "        return;\n    }\n"
        + _matmul + finish
    )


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

_tail_swiglu_kernel = mx.fast.metal_kernel(
    name="prefill_affine_tail_swiglu",
    input_names=["x", "gate", "gs", "gb", "up", "us", "ub", "lut"],
    output_names=["y"],
    header=_header,
    source=_prefix + _paired + _with_tail(_tail_silu, _silu),
)

_add_kernel = mx.fast.metal_kernel(
    name="prefill_affine_residual",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear + _matmul + _residual,
)


_tail_add_kernel = mx.fast.metal_kernel(
    name="prefill_affine_tail_residual",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear + _with_tail(_tail_residual, _residual),
)


_flat_add_kernel = mx.fast.metal_kernel(
    name="prefill_affine_flat_residual",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear_flat + _matmul + _residual,
)


_tail_out_kernel = mx.fast.metal_kernel(
    name="prefill_affine_tail_output",
    input_names=["x", "w", "s", "bias", "residual"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear_flat + _with_tail(
        _tail_residual, _residual, "(threadgroup_position_in_grid.x/64)==uint(x_shape[1]/64-1)"),
)


_first_qkv_kernel = mx.fast.metal_kernel(
    name="prefill_affine_first_qkv",
    input_names=["x", "w", "s", "bias"],
    output_names=["y"],
    header=_header,
    source="#define GDN_FIRST\n" + _prefix + _linear_flat + _matmul + _query,
)


_tail_query_kernel = mx.fast.metal_kernel(
    name="prefill_affine_tail_query",
    input_names=["x", "w", "s", "bias"],
    output_names=["y"],
    header=_header,
    source=_prefix + _linear + _with_tail(
        _tail_query, _query, "threadgroup_position_in_grid.y==uint(x_shape[1]/64-1)"),
)


def _dense(proj, k, n):
    return (type(proj) is nn.Linear and "bias" not in proj
            and proj.weight.dtype == mx.bfloat16 and proj.weight.shape == (n, k))


def _short_tail(rows):
    return 897 <= rows <= 912


def _affine(proj, k, n):
    return (type(proj) is nn.QuantizedLinear and proj.mode == "affine"
            and proj.bits == 8 and proj.group_size == 64 and "bias" not in proj
            and proj.weight.dtype == mx.uint32 and proj.weight.shape == (n, k // 4)
            and proj.scales.dtype == mx.bfloat16 and proj.scales.shape == (n, k // 64)
            and proj.biases is not None and proj.biases.dtype == mx.bfloat16
            and proj.biases.shape == (n, k // 64))


def _prefill(x):
    if x.dtype != mx.bfloat16 or x.ndim != 3 or x.shape[0] != 1:
        return False
    rows = x.shape[1]
    return 768 <= rows <= 1024 or 1280 <= rows < 1536 or 1776 <= rows <= 1900


def _weights(proj):
    return [proj.weight, proj.scales, proj.biases]


def first_qkv(proj, x):
    """Project the first sixteen value heads and their query and key heads."""
    return _first_qkv_kernel(
        inputs=[x, *_weights(proj)],
        grid=(128 * 64 * ((x.shape[1] + 63) // 64), 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.bfloat16],
    )[0]


def project_query(proj, x):
    """Apply a GDN QKV or attention query projection in the M5 prefill branch."""
    if type(proj) is nn.Linear:
        from sash.apple_dense import dense_project

        return dense_project(proj, x, 8192)
    if (not _prefill(x) or x.shape[2] != 4096
            or not (_short_tail(x.shape[1]) or 1793 <= x.shape[1] <= 1808)
            or not _affine(proj, 4096, 8192)):
        return proj(x)
    return _tail_query_kernel(
        inputs=[x, *_weights(proj)],
        grid=(128 * 128, x.shape[1] // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, x.shape[1], 8192)], output_dtypes=[mx.bfloat16],
    )[0]


def project_residual(proj, x, residual):
    """Apply an output or down projection in the validated M5 prefill branch."""
    if (not _prefill(x) or x.shape[2] not in (4096, 12288)
            or residual.shape != (1, x.shape[1], 4096) or residual.dtype != mx.bfloat16
            or not _affine(proj, x.shape[2], 4096)):
        return residual + proj(x)
    # The merged two-frame batch benefits from a single row-major dispatch.
    tiles = (x.shape[1] + 63) // 64
    flat = x.shape[1] >= 1776
    kernel = _flat_add_kernel if flat else _add_kernel
    if _short_tail(x.shape[1]):
        kernel = _tail_add_kernel if x.shape[2] == 12288 else _tail_out_kernel
        flat = x.shape[2] == 4096
        tiles -= 1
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
    tail = _short_tail(m)
    kernel = _tail_swiglu_kernel if tail else _swiglu_kernel
    act = kernel(
        inputs=[x, *_weights(mlp.gate_proj), *_weights(mlp.up_proj), lut],
        grid=(384 * 128, m // 64 if tail else (m + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1, m, 12288)], output_dtypes=[mx.bfloat16],
    )[0]
    if residual is None:
        return mlp.down_proj(act)
    return project_residual(mlp.down_proj, act, residual)
