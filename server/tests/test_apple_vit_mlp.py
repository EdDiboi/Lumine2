"""Bitwise checks for the 720p vision MLP without checkpoint weights."""
import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and MLX-VLM")
class VisionMLPTests(unittest.TestCase):
    def test_projection_and_residual(self):
        from importlib.metadata import version
        import mlx.core as mx
        import mlx.nn as nn
        if (mx.__version__ != "0.32.5" or version("mlx-vlm") != "0.8.2"
                or not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the supported M5 Metal layout")
        from mlx_vlm.models.qwen3_vl.vision import MLP
        from sash.apple_vit_mlp import make_mlp

        mx.set_default_device(mx.gpu)
        mlp = MLP(1152, 4304)
        for index, layer in enumerate((mlp.linear_fc1, mlp.linear_fc2)):
            layer.weight = (mx.random.normal(layer.weight.shape, dtype=mx.bfloat16,
                                             key=mx.random.key(20 + index)) * layer.weight.shape[1]**-0.5)
            layer.bias = mx.random.normal(layer.bias.shape, dtype=mx.bfloat16, key=mx.random.key(30 + index))
        tower = SimpleNamespace(blocks=[SimpleNamespace(mlp=mlp)] * 27)
        run = make_mlp(tower)
        self.assertIsNotNone(run)
        for rows in (3520, 16):
            x = mx.random.normal((rows, 1152), dtype=mx.bfloat16, key=mx.random.key(100))
            residual = mx.random.normal(x.shape, dtype=mx.bfloat16, key=mx.random.key(101))
            expected = residual + mlp(x)
            result = run(mlp, x, residual)
            self.assertEqual(result.dtype, mx.bfloat16)
            self.assertTrue(mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item())
        mlp.act_fn = nn.GELU()
        self.assertIsNone(make_mlp(tower))
