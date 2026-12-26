"""Check native dense MLP parity, padding and split-K accumulation."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DensePrefillTests(unittest.TestCase):
    def test_mlp_matches_native(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        from sash import apple_dense
        from sash.apple_dense import dense_mlp
        from sash.apple_gdn import silu_table

        mx.random.seed(814)
        mlp = Qwen3_5MLP(1, 1)
        for proj, shape in ((mlp.gate_proj, (12288, 4096)), (mlp.up_proj, (12288, 4096)),
                            (mlp.down_proj, (4096, 12288))):
            proj.weight = mx.random.uniform(-0.03, 0.03, shape, dtype=mx.bfloat16)
            mx.eval(proj.weight)
        mlp.eval()
        lut = silu_table()
        norm = nn.RMSNorm(4096, eps=1.e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        for rows in (17, 767, 768, 769, 774, 784, 785, 879, 880, 881, 895, 896, *range(897, 913),
                     913, 1024, 1025, 1279, 1280, 1297, 1328, 1431, 1479, 1535, 1536,
                     1775, 1776, 1791, 1792, *range(1793, 1809), 1809, 1900, 1901):
            with self.subTest(rows=rows):
                step = 2 if rows in (880, 895, 1791) else 1
                x = mx.random.normal((1, rows * step, 4096), dtype=mx.bfloat16)[:, ::step]
                h = mx.random.normal((1, rows * step, 4096), dtype=mx.bfloat16)[:, ::step]
                if 895 <= rows <= 912 or 1793 <= rows <= 1808:
                    with patch.object(apple_dense, "_linear_output", wraps=apple_dense._linear_output) as down:
                        result = dense_mlp(mlp, x, lut, h)
                    actual = down.call_args.args[0]
                    native = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
                    tm = 4 if rows <= 896 else 3
                    tiles = (rows + 16 * tm - 1) // (16 * tm)
                    padding = tiles * tm * 16 - rows
                    if padding:
                        native = mx.concatenate([native, mx.repeat(native[:, -1:], padding, axis=1)], axis=1)
                    # Each packed lane holds two groups of four values eight rows apart.
                    packed = native.reshape(tiles, tm, 2, 2, 4, 768, 2, 2, 4)
                    packed = packed.transpose(0, 5, 1, 3, 6, 4, 7, 2, 8).reshape(tiles, 768, tm, 32, 8)
                    self.assertTrue(mx.array_equal(actual.view(mx.uint16), packed.view(mx.uint16)).item())
                else:
                    result = dense_mlp(mlp, x, lut, h)
                if not (768 <= rows <= 1024 or 1280 <= rows < 1536 or 1776 <= rows <= 1900):
                    self.assertIsNone(result)
                    continue
                expected = h + mlp(x)
                self.assertTrue(mx.array_equal(expected.view(mx.uint16), result.view(mx.uint16)).item())
                summed = h + x
                expected = summed + mlp(norm(summed))
                packed = dense_mlp(mlp, x, lut, h, norm=norm)
                self.assertTrue(mx.array_equal(expected.view(mx.uint16), packed.view(mx.uint16)).item())
                if rows > 1024:
                    two = h + mx.concatenate((mlp(x[:, :1024]), mlp(x[:, 1024:])), axis=1)
                    self.assertTrue(mx.array_equal(two.view(mx.uint16), result.view(mx.uint16)).item())

        x = mx.zeros((1, 896, 4096), dtype=mx.bfloat16)
        self.assertIsNone(dense_mlp(mlp, x, lut, None))
        self.assertIsNone(dense_mlp(mlp, x.astype(mx.float16), lut, x))
        self.assertIsNone(dense_mlp(mlp, x, lut, x[:, :512]))
        self.assertIsNone(dense_mlp(mlp, x, lut[:256], x))
        norm.eps = 1.e-5
        self.assertIsNone(dense_mlp(mlp, x, lut, x, norm=norm))
        norm.eps = 1.e-6
        norm.weight = norm.weight.astype(mx.float32)
        self.assertIsNone(dense_mlp(mlp, x, lut, x, norm=norm))
        mlp.gate_proj = nn.Linear(64, 64, bias=True)
        self.assertIsNone(dense_mlp(mlp, x, lut, x))
