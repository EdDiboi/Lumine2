"""Single-image Qwen3.5 ViT. Cache geometry, never pixels or frame features."""
import mlx.core as mx
import numpy as np
from PIL import Image


class PatchPixels:
    """Keep PIL bicubic and the processor's FP32 normalization in a 3x256 LUT."""
    def __init__(self, processor, dtype):
        self.processor = processor
        self.dtype = dtype
        x = np.arange(256, dtype=np.float32)[None, :]
        if processor.do_rescale:
            x = x * processor.rescale_factor
        if processor.do_normalize:
            x = (x - np.array(processor.image_mean, np.float32)[:, None]) / np.array(
                processor.image_std, np.float32)[:, None]
        self.table = mx.array(np.broadcast_to(x, (3, 256)).copy()).astype(dtype)
        self.kernel = mx.fast.metal_kernel(name="lumine_patch_lut",
            input_names=["rgb", "lut"], output_names=["patches"], source="""
            uint i = thread_position_in_grid.x;
            uint patch = i / 768;
            uint channel = (i / 256) % 3;
            uint block = patch >> 2;
            uint y = (block / (W / 32)) * 32 + ((patch >> 1) & 1) * 16 + ((i >> 4) & 15);
            uint x = (block % (W / 32)) * 32 + (patch & 1) * 16 + (i & 15);
            uint j = (i >> 8) * 512 + (i & 255);
            auto value = lut[256 * channel + rgb[3*(y*W+x)+channel]];
            patches[j] = value;
            patches[j+256] = value;
            """)

    def __call__(self, image):
        p = self.processor
        if not isinstance(image, Image.Image) or image.mode != "RGB":
            return None
        h, w = p._resolved_size(image.height, image.width, factor=32)
        if image.size != (w, h):
            image = image.resize((w, h), resample=Image.Resampling.BICUBIC)
        pixels = mx.array(np.asarray(image))
        n = h * w // 256
        patches, = self.kernel(inputs=[pixels, self.table], template=[("W", w)],
            grid=(h * w * 3, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(n, 1536)], output_dtypes=[self.dtype])
        return patches, (1, h // 16, w // 16)


def make_kernel():
    # One thread handles a pair of rotary partners. Write head-major, already
    # padded to the width expected by MLX fused SDPA. Use the true scale.
    return mx.fast.metal_kernel(
        name="lumine_rope_pack", input_names=["packed", "cs", "sn"],
        output_names=["q", "k", "v"], source="""
        #pragma clang fp contract(off)
        const uint idx = thread_position_in_grid.x;
        const uint d = idx % 40, row = idx / 40;
        const uint h = row % 16, t = row / 16;
        const uint dest = (h * N + t) * 80;
        if (d >= 36) {
            q[dest + d + 36] = k[dest + d + 36] = v[dest + d + 36] = T(0);
            q[dest + d + 40] = k[dest + d + 40] = v[dest + d + 40] = T(0);
            return;
        }
        const uint i = t * 3456 + h * 72 + d;
        const float c = cs[t*36+d], s = sn[t*36+d];
        const float qa = packed[i], qb = packed[i+36];
        const float ka = packed[i+1152], kb = packed[i+1188];
        q[dest+d] = T(qa*c - qb*s);
        q[dest+d+36] = T(qb*c + qa*s);
        k[dest+d] = T(ka*c - kb*s);
        k[dest+d+36] = T(kb*c + ka*s);
        v[dest+d] = packed[i+2304];
        v[dest+d+36] = packed[i+2340];
        """)


class SingleImage:
    def __init__(self, tower):
        self.tower = tower
        self.kernel = make_kernel()
        self.grid = None
        self.fused_attention = None
        self.fused_mlp = None

    def __call__(self, values, grid, thw):
        tower = self.tower
        if thw[0] != 1 or tower.deepstack_visual_indexes or tower.config.hidden_size != 1152 or tower.config.num_heads != 16:
            return tower(values, grid)[0]
        if thw != self.grid:
            pos = tower.fast_pos_embed_interpolate(grid)
            rope = tower.rot_pos_emb(grid)
            self.pos, self.cos, self.sin = pos, mx.cos(rope), mx.sin(rope)
            mx.eval(self.pos, self.cos, self.sin)
            self.grid = thw
        x = tower.patch_embed(values) + self.pos
        n = x.shape[0]
        packed = None
        if (n == 3520 and mx.metal.is_nax_available()
                and mx.config.get("MLX_SDPA_PAD_HEAD_DIM", 1) == 1
                and self.cos.dtype == self.sin.dtype == mx.float32
                and self.cos.shape == self.sin.shape == (n, 36)):
            from sash.apple_vit import packed_attention
            packed = packed_attention
        for i, block in enumerate(tower.blocks):
            if (packed is not None and self.fused_attention is not None
                    and x.dtype == mx.bfloat16 and x.shape == (n, 1152)):
                x = self.fused_attention(block, x, self.cos, self.sin)
            else:
                attn = block.attn
                qkv = attn.qkv(block.norm1(x))
                if (packed is not None and qkv.dtype == mx.bfloat16
                        and qkv.shape == (n, 3456) and attn.scale == 72**-0.5):
                    y = packed(qkv, self.cos, self.sin)
                else:
                    q, k, v = self.kernel(inputs=[qkv, self.cos, self.sin],
                        template=[("T", qkv.dtype), ("N", n)], grid=(n * 16 * 40, 1, 1),
                        threadgroup=(256, 1, 1), output_shapes=[(1, 16, n, 80)] * 3,
                        output_dtypes=[qkv.dtype] * 3)
                    y = mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale)
                    y = y[..., :72].transpose(0, 2, 1, 3).reshape(n, 1152)
                x = x + attn.proj(y)
            if packed is not None and self.fused_mlp is not None:
                x = self.fused_mlp(block.mlp, block.norm2(x), x)
            else:
                x = x + block.mlp(block.norm2(x))
            # Start the image tower while the host builds later blocks.
            if i % 8 == 0:
                mx.async_eval(x)
        return tower.merger(x)


def enable(backend):
    """Specialize only the pinned Qwen image layout on Apple Metal."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return
    from importlib.metadata import version
    if (mx.__version__ != "0.32.5" or version("mlx-vlm") != "0.8.2"
            or mx.device_info().get("architecture") != "applegpu_g17s"):
        return
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
    from mlx_vlm.models.qwen3_5.vision import VisionModel
    p = backend.processor.image_processor
    tower = backend.model.vision_tower
    if (type(p) is Qwen3VLImageProcessor and isinstance(tower, VisionModel)
            and (p.patch_size, p.merge_size, p.temporal_patch_size) == (16, 2, 2)
            and (tower.config.patch_size, tower.config.spatial_merge_size, tower.config.temporal_patch_size) == (16, 2, 2)
            and tower.config.hidden_size == 1152 and tower.config.num_heads == 16
            and not tower.deepstack_visual_indexes):
        backend._patch_pixels = PatchPixels(p, tower.patch_embed.proj.weight.dtype)
        from sash.apple_resize import make_vertical_patcher
        backend._resize_rgb720 = make_vertical_patcher(backend._patch_pixels)
        backend._fast_vision = SingleImage(tower)
        if mx.metal.is_nax_available():
            from sash.apple_vit_dense import make_attention
            from sash.apple_vit_mlp import make_mlp
            backend._fast_vision.fused_attention = make_attention(tower)
            backend._fast_vision.fused_mlp = make_mlp(tower)
