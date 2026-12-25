"""Bitwise checks for the batch-one M5 prefill projection kernels."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class AffinePrefillTests(unittest.TestCase):
    def test_affine_mlp_and_residual(self):
        import mlx.core as mx
        import mlx.nn as nn

        if not mx.metal.is_available() or mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        from sash import apple_affine as fused
        from sash.apple_gdn import silu_table

        def projection(k, n):
            # Generate packed bytes without materializing a full floating-point matrix.
            proj = nn.QuantizedLinear(64, 1, bias=False, group_size=64, bits=8)
            proj.weight = mx.random.randint(0, 256, (n, k), dtype=mx.uint8).view(mx.uint32)
            proj.scales = mx.random.uniform(0.00005, 0.00018, (n, k // 64), dtype=mx.bfloat16)
            proj.biases = proj.scales * mx.array(-127.0, dtype=mx.bfloat16)
            mx.eval(proj.parameters())
            return proj

        mx.random.seed(117)
        mlp = Qwen3_5MLP(64, 64)
        mlp.gate_proj = projection(4096, 12288)
        mlp.up_proj = projection(4096, 12288)
        mlp.down_proj = projection(12288, 4096)
        out = projection(4096, 4096)
        lut = silu_table()
        for rows in (6, 767, 768, 774, 896, 906, 1024, 1025, 1792, 1798, 1900, 1901):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                residual = mx.random.normal(x.shape, dtype=mx.bfloat16)
                expected_h = residual + out(x)
                expected = expected_h + mlp(expected_h)
                with (patch.object(fused, "_swiglu_kernel", wraps=fused._swiglu_kernel) as gate,
                      patch.object(fused, "_add_kernel", wraps=fused._add_kernel) as add,
                      patch.object(fused, "_flat_add_kernel", wraps=fused._flat_add_kernel) as flat):
                    h = fused.project_residual(out, x, residual)
                    actual = fused.prefill_mlp(mlp, h, lut, h)
                active = int(768 <= rows <= 1024 or 1792 <= rows <= 1900)
                self.assertEqual(gate.call_count, active)
                self.assertEqual(add.call_count, 2 * int(768 <= rows <= 1024))
                self.assertEqual(flat.call_count, 2 * int(1792 <= rows <= 1900))
                self.assertTrue(mx.array_equal(h.view(mx.uint16), expected_h.view(mx.uint16)).item())
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
