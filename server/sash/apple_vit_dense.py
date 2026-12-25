"""Dense BF16 vision attention projections for the 3520-patch Metal path."""
import mlx.core as mx
from sash.apple_affine import _header
from sash.apple_vit import attend
from sash.apple_vit_mlp import D, ROWS, _contract, _layout, _read

# Preserve the original order of bias, BF16 conversion and FP32 rotation.
_qkv_source = """
    #pragma clang fp contract(off)
""" + _layout + """
    constexpr uint tiles=220/TM;
    uint idx = thread_position_in_grid.x / 32;
    uint first = (idx/(PANEL*108))*PANEL;
    uint span = min(uint(PANEL), tiles-first);
    uint tile = first + (idx-first*108)%span;
    uint col = (idx-first*108)/span;
    // Pack 16 pairs per tile. Some span two 36-pair heads.
    uint part = col/36, pairbase = (col%36)*16;
    uint first_row = pairbase+r;
    uint row0 = part*1152 + (first_row/36)*72 + first_row%36;
    uint row1 = part*1152 + ((first_row+8)/36)*72 + (first_row+8)%36;
    auto w0 = w + row0*1152+c;
    auto w1 = w + row1*1152+c;
    Acc acc[TM][2] = {};
    #pragma clang loop unroll(disable)
    for (uint k=0; k<1152; k+=32) {
        BF act[2][TM], weights[2][2];
        #pragma clang loop unroll(full)
        for (uint j=0; j<2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m=0; m<TM; ++m) {
                act[j][m] = read16(x+((tile*TM+m)*16+r)*1152+c+k+j*16,1152);
            }
            #pragma clang loop unroll(full)
            for (uint n=0; n<2; ++n) {
                uint offset=k+j*16+n*36*1152;
                bfloat4 v0=*(const device bfloat4*)(w0+offset);
                bfloat4 v1=*(const device bfloat4*)(w1+offset);
                #pragma clang loop unroll(full)
                for (uint i=0; i<4; ++i) {
                    weights[j][n][i]=v0[i];
                    weights[j][n][i+4]=v1[i];
                }
            }
        }
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m)
            #pragma clang loop unroll(full)
            for (uint j=0; j<2; ++j)
                accumulate(acc[m][0],acc[m][1],act[j][m],weights[j][0],weights[j][1]);
    }
    // Each lane stores four contiguous pairs. Round to BF16 before RoPE.
    uint p = pairbase+c, head=p/36, d=(p%36)/4;
    uint channel = part*1152 + head*72 + d*4;
    float4 left_bias=float4(*(const device bfloat4*)(bias+channel));
    float4 right_bias=float4(*(const device bfloat4*)(bias+channel+36));
    device bfloat4 *out=(device bfloat4*)(part==0?q:(part==1?key:value));
    #pragma clang loop unroll(full)
    for (uint m=0; m<TM; ++m) {
        #pragma clang loop unroll(full)
        for (uint h=0; h<2; ++h) {
            uint t=(tile*TM+m)*16+r+8*h;
            uint dest=(head*3520+t)*18+d;
            bfloat4 l, rr;
            #pragma clang loop unroll(full)
            for (uint i=0; i<4; ++i) {
                l[i]=bfloat(acc[m][0][h*4+i]+left_bias[i]);
                rr[i]=bfloat(acc[m][1][h*4+i]+right_bias[i]);
            }
            if (part==2) {
                out[dest]=l;
                out[dest+9]=rr;
            } else {
                float4 co = ((const device float4*)cs)[t*9+d];
                float4 si = ((const device float4*)sn)[t*9+d];
                out[dest]=bfloat4(float4(l)*co-float4(rr)*si);
                out[dest+9]=bfloat4(float4(rr)*co+float4(l)*si);
            }
        }
    }
"""
_qkv = mx.fast.metal_kernel(
    name="vit_qkv_rotate", input_names=["x", "w", "bias", "cs", "sn"],
    output_names=["q", "key", "value"], header=_header + _read, source=_qkv_source)


def rotated_qkv(x, layer, cs, sn):
    return _qkv(
        inputs=[x, layer.weight, layer.bias, cs, sn],
        template=[("TM", 4), ("PANEL", 4)],
        grid=(55 * 108 * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(1, 16, ROWS, 72)] * 3, output_dtypes=[D] * 3)


def project_residual(x, layer, residual):
    return _contract(
        inputs=[x, layer.weight, layer.bias, residual],
        template=[("K", 1152), ("N", 1152), ("TM", 2), ("PANEL", 16),
                  ("PACKED", 0), ("PACK_OUT", 0)],
        grid=(110 * 36 * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(ROWS, 1152)], output_dtypes=[D])[0]


def make_attention(tower):
    """Only accelerate the known dense Qwen attention and normalization layout."""
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_vl.vision import Attention

    def linear(layer, n):
        return (type(layer) is nn.Linear and layer.weight.shape == (n, 1152)
                and getattr(layer, "bias", None) is not None and layer.bias.shape == (n,)
                and layer.weight.dtype == layer.bias.dtype == D)

    if len(tower.blocks) != 27:
        return None
    for block in tower.blocks:
        attn = block.attn
        if (type(attn) is not Attention or attn.scale != 72**-0.5
                or not linear(attn.qkv, 3456) or not linear(attn.proj, 1152)
                or type(block.norm1) is not nn.LayerNorm
                or block.norm1.weight.dtype != D or block.norm1.bias.dtype != D):
            return None

    def run(block, x, cs, sn):
        attn = block.attn
        q, k, v = rotated_qkv(block.norm1(x), attn.qkv, cs, sn)
        return project_residual(attend(q, k, v), attn.proj, x)

    return run
