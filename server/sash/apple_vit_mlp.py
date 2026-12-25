"""BF16 Qwen3.5 vision MLP for the 3520-patch Apple Metal path."""
import mlx.core as mx
from sash.apple_affine import _header

D = mx.bfloat16
ROWS = 3520
MID = 4304


def make_table(activation):
    """Generate all 65536 outputs with the deployed MLX activation itself."""
    table = activation(mx.arange(65536).astype(mx.uint16).view(D))
    assert table.dtype == D and table.shape == (65536,)
    return table


_layout = """
    uint lane = thread_index_in_simdgroup;
    uint r = ((lane >> 2) & 4) | ((lane >> 1) & 3);
    uint c = (((lane >> 2) & 2) | (lane & 1)) * 4;
"""
_read = """
inline BF read16(const device bfloat *src, uint stride) {
    BF v;
    #pragma clang loop unroll(full)
    for (uint h=0; h<2; ++h) {
        bfloat4 values = *(const device bfloat4*)(src + h*8*stride);
        #pragma clang loop unroll(full)
        for (uint i=0; i<4; ++i) v[4*h+i] = values[i];
    }
    return v;
}
"""

# Each group of 32 lanes owns TM x 16 rows and 32 outputs. The first
# projection has a half-width final tile. Duplicate its left 16 weights,
# then drop the duplicate results. The second projection consumes 269
# genuine 16-wide fragments, with no added zero multiplies.
_product = _layout + """
    constexpr uint tiles = 220/TM, ncols = (N+31)/32;
    uint idx = thread_position_in_grid.x/32;
    uint first = (idx/(PANEL*ncols))*PANEL;
    uint span = min(uint(PANEL), tiles-first);
    uint tile = first + (idx-first*ncols)%span;
    uint col = (idx-first*ncols)/span;
    auto a = (const device BF*)x + tile*(K/16)*TM*32 + lane;
    auto left = w + (col*32+r)*K + c;
    auto right = w + (min(uint(N-16),col*32+16)+r)*K + c;
    Acc total[TM][2] = {};
    #pragma clang loop unroll(disable)
    for (uint k=0; k<(K/32)*32; k+=32) {
        BF act[2][TM], weights[2][2];
        #pragma clang loop unroll(full)
        for (uint j=0; j<2; ++j) {
            #pragma clang loop unroll(full)
            for (uint m=0; m<TM; ++m) {
                if constexpr (PACKED) act[j][m] = a[((k/16+j)*TM+m)*32];
                else act[j][m] = read16(x+((tile*TM+m)*16+r)*K+c+k+j*16,K);
            }
            weights[j][0] = read16(left+k+j*16, K);
            weights[j][1] = read16(right+k+j*16, K);
        }
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m)
            #pragma clang loop unroll(full)
            for (uint j=0; j<2; ++j)
                accumulate(total[m][0], total[m][1], act[j][m], weights[j][0], weights[j][1]);
    }
    if constexpr (K%32) {
        BF wl = read16(left+K-16,K), wr = read16(right+K-16,K);
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m) {
            BF input;
            if constexpr (PACKED) input = a[(((K/16)-1)*TM+m)*32];
            else input = read16(x+((tile*TM+m)*16+r)*K+c+K-16,K);
            accumulate(total[m][0],total[m][1],input,wl,wr);
        }
    }
    #pragma clang loop unroll(full)
    for (uint n=0; n<2; ++n) {
        uint channel = col*32 + n*16 + c;
        if (channel >= N) continue;
        float4 bias4 = float4(*(const device bfloat4*)(bias+channel));
        #pragma clang loop unroll(full)
        for (uint m=0; m<TM; ++m) {
            BF v;
            #pragma clang loop unroll(full)
            for (uint h=0; h<2; ++h) {
                uint off = ((tile*TM+m)*16+r+h*8)*N+channel;
                bfloat4 rounded;
                #pragma clang loop unroll(full)
                for (uint i=0; i<4; ++i)
                    rounded[i] = bfloat(total[m][n][4*h+i]+bias4[i]);
"""
_ends = """
            }
            if constexpr (PACK_OUT)
                ((device BF*)y)[((tile*(N/16)+col*2+n)*TM+m)*32+lane] = v;
        }
    }
"""
_expand = mx.fast.metal_kernel(
    name="vit_expand_gelu", input_names=["x", "w", "bias", "lut"],
    output_names=["y"], header=_header+_read, source=_product + """
                #pragma clang loop unroll(full)
                for (uint i=0; i<4; ++i) {
                    rounded[i] = lut[as_type<ushort>(rounded[i])];
                    v[h*4+i] = rounded[i];
                }
                if constexpr (!PACK_OUT) *(device bfloat4*)(y+off) = rounded;
    """ + _ends,
)
_contract = mx.fast.metal_kernel(
    name="vit_contract_residual", input_names=["x", "w", "bias", "residual"],
    output_names=["y"], header=_header+_read, source=_product + """
                *(device bfloat4*)(y+off) = *(const device bfloat4*)(residual+off) + rounded;
    """ + _ends,
)


def _project(x, layer, extra, expand):
    n, k = layer.weight.shape
    kernel = _expand if expand else _contract
    return kernel(
        inputs=[x, layer.weight, layer.bias, extra],
        template=[("K", k), ("N", n), ("TM", 4), ("PANEL", 16),
                  ("PACKED", int(not expand)), ("PACK_OUT", int(expand))],
        grid=(55 * ((n + 31) // 32) * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(ROWS, n)], output_dtypes=[D],
    )[0]


def make_mlp(tower):
    """Build one small GELU table only for the original dense vision blocks."""
    import mlx.nn as nn
    from mlx_vlm.models.qwen3_vl.vision import MLP

    def linear(layer, n, k):
        return (type(layer) is nn.Linear and layer.weight.shape == (n, k)
                and getattr(layer, "bias", None) is not None and layer.bias.shape == (n,)
                and layer.weight.dtype == layer.bias.dtype == D)

    if len(tower.blocks) != 27:
        return None
    for block in tower.blocks:
        mlp = block.mlp
        if (type(mlp) is not MLP or type(mlp.act_fn) is not nn.GELU
                or getattr(mlp.act_fn, "_approx", None) != "tanh"
                or not linear(mlp.linear_fc1, MID, 1152)
                or not linear(mlp.linear_fc2, 1152, MID)):
            return None
    table = make_table(tower.blocks[0].mlp.act_fn)

    def run(mlp, x, residual):
        if x.dtype != D or residual.dtype != D or x.shape != (ROWS, 1152) or residual.shape != x.shape:
            return residual + mlp(x)
        packed = _project(x, mlp.linear_fc1, table, True)
        return _project(packed, mlp.linear_fc2, residual, False)

    return run
