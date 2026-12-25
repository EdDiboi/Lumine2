"""Dense vision projection and rounding checks without model weights."""
import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and MLX-VLM")
class DenseVisionTests(unittest.TestCase):
    def test_attention_and_residual(self):
        from importlib.metadata import version
        import mlx.core as mx
        import mlx.nn as nn
        if (mx.__version__ != "0.32.5" or version("mlx-vlm") != "0.8.2"
                or not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the supported M5 Metal layout")
        from mlx_vlm.models.qwen3_vl.vision import Attention
        from sash.apple_vit import _rotate, packed_attention
        from sash.apple_vit_dense import make_attention, project_residual, rotated_qkv

        def exact(left, right):
            self.assertEqual(left.dtype, mx.bfloat16)
            self.assertEqual(left.shape, right.shape)
            self.assertTrue(mx.array_equal(left.view(mx.uint16), right.view(mx.uint16)).item())

        mx.set_default_device(mx.gpu)
        attn = Attention(1152, 16)
        block = SimpleNamespace(attn=attn, norm1=nn.LayerNorm(1152, eps=1e-6),
                                norm2=nn.LayerNorm(1152, eps=1e-6))
        for i, layer in enumerate((attn.qkv, attn.proj, block.norm1, block.norm2)):
            layer.weight = mx.random.normal(layer.weight.shape, dtype=mx.bfloat16,
                                            key=mx.random.key(550 + i))
            if i < 2:
                layer.weight = layer.weight * 1152**-0.5
            layer.bias = mx.random.normal(layer.bias.shape, dtype=mx.bfloat16,
                                          key=mx.random.key(560 + i))
        tower = SimpleNamespace(blocks=[block] * 27)
        run = make_attention(tower)
        self.assertIsNotNone(run)
        n = 3520
        angles = mx.random.uniform(-90, 90, shape=(n, 36), key=mx.random.key(23))
        cs, sn = mx.cos(angles), mx.sin(angles)
        values = mx.random.normal((n, 1152), dtype=mx.bfloat16, key=mx.random.key(24))
        for scale in (0, 1e-5, 1, 32):
            x = values * scale
            z = block.norm1(x)
            expected = attn.qkv(z)
            reference = _rotate(
                inputs=[expected, cs, sn], template=[("N", n)],
                grid=(n * 16 * 9, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, 16, n, 72)] * 3, output_dtypes=[mx.bfloat16] * 3)
            for a, b in zip(reference, rotated_qkv(z, attn.qkv, cs, sn)):
                exact(a, b)
            y = packed_attention(expected, cs, sn)
            h = x + attn.proj(y)
            exact(h, project_residual(y, attn.proj, x))
            exact(h, run(block, x, cs, sn))
        attn.scale = 80**-0.5
        self.assertIsNone(make_attention(tower))
        attn.scale = 72**-0.5
        attn.qkv.bias = attn.qkv.bias.astype(mx.float32)
        self.assertIsNone(make_attention(tower))
