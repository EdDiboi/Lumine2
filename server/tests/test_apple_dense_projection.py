"""Check exact attention projection rounding and fallback layouts."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DenseProjectionTests(unittest.TestCase):
    def test_projection_matches_native(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense
        from sash.apple_dense import dense_project

        mx.random.seed(937)
        proj = nn.Linear(1, 1, bias=False)
        blocks = {769: 3, 774: 3, 784: 3, 880: 4, 895: 4, 896: 4, 897: 3,
                  901: 3, 912: 3, 1793: 3, 1798: 3, 1808: 3}
        fallback = (17, 768, 785, 879, 913, 1024, 1775, 1776, 1792, 1809, 1901)
        for width in (4096, 8192):
            proj.weight = mx.random.uniform(-0.03, 0.03, (width, 4096), dtype=mx.bfloat16)
            mx.eval(proj.weight)
            for rows in sorted((*blocks, *fallback)):
                with self.subTest(rows=rows, width=width):
                    x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                    with patch.object(apple_dense, "_pack_input", wraps=apple_dense._pack_input) as pack:
                        actual = dense_project(proj, x, width)
                    if rows in blocks:
                        pack.assert_called_once()
                        self.assertEqual(pack.call_args.args[2], blocks[rows])
                    else:
                        pack.assert_not_called()
                    expected = proj(x)
                    if rows >= 1776:
                        expected = mx.concatenate((proj(x[:, :1024]), proj(x[:, 1024:])), axis=1)
                    self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

        proj.bias = mx.ones((8192,), dtype=mx.bfloat16)
        x = mx.zeros((1, 896, 4096), dtype=mx.bfloat16)
        self.assertTrue(mx.array_equal(dense_project(proj, x, 8192), proj(x)).item())
        self.assertTrue(mx.array_equal(dense_project(proj, x, 4096), proj(x)).item())

    def test_gated_norm_projection_matches_separate_steps(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash.apple_dense import dense_gated_project, dense_project
        from sash.apple_gdn import gated_norm

        mx.random.seed(238)
        proj = nn.Linear(1, 1, bias=False)
        proj.weight = mx.random.uniform(-0.03, 0.03, (4096, 4096), dtype=mx.bfloat16)
        weight = mx.random.normal((128,), dtype=mx.bfloat16)
        mx.eval(proj.weight, weight)
        for rows in (774, 895, 896, 897, 901, 912, 1798):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 32, 128), dtype=mx.bfloat16)
                z = mx.random.normal(x.shape, dtype=mx.bfloat16)
                if rows == 895:
                    x = mx.swapaxes(x.reshape(1, 32, rows, 128), 1, 2)
                norm = gated_norm(x, z, weight).reshape(1, rows, 4096)
                expected = dense_project(proj, norm, 4096)
                actual = dense_gated_project(proj, x, z, weight)
                self.assertIsNotNone(actual)
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

        for rows in (1790, 1791, 1792):
            with self.subTest(split=rows):
                x = mx.random.normal((1, rows, 32, 128), dtype=mx.bfloat16)
                z = mx.random.normal(x.shape, dtype=mx.bfloat16)
                left, right = mx.split(x, 2, axis=2)
                got = dense_gated_project(proj, left, z, weight, right=right)
                if rows == 1790:
                    self.assertIsNone(got)
                    continue
                norm = gated_norm(x, z, weight).reshape(1, rows, 4096)
                expected = mx.concatenate((proj(norm[:, :1024]), proj(norm[:, 1024:])), axis=1)
                self.assertTrue(mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item())

        for rows in (17, 768, 879, 913, 1024, 1792):
            x = mx.zeros((1, rows, 32, 128), dtype=mx.bfloat16)
            self.assertIsNone(dense_gated_project(proj, x, x, weight))
        proj.bias = mx.zeros((4096,), dtype=mx.bfloat16)
        x = mx.zeros((1, 896, 32, 128), dtype=mx.bfloat16)
        self.assertIsNone(dense_gated_project(proj, x, x, weight))
