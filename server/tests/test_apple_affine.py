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
        query = projection(4096, 8192)
        out = projection(4096, 4096)
        lut = silu_table()
        for rows in (6, 767, 768, 774, 896, 897, 901, 904, 905, 906, 912, 913, 1024, 1025,
                     1279, 1280, 1297, 1328, 1431, 1479, 1535, 1536,
                     1775, 1776, 1791, 1792, 1793, 1798, 1800, 1801, 1808, 1809, 1900, 1901):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                residual = mx.random.normal(x.shape, dtype=mx.bfloat16)
                expected_q = query(x)
                expected_h = residual + out(x)
                expected = expected_h + mlp(expected_h)
                with (patch.object(fused, "_tail_query_kernel", wraps=fused._tail_query_kernel) as tail_query,
                      patch.object(fused, "_swiglu_kernel", wraps=fused._swiglu_kernel) as gate,
                      patch.object(fused, "_add_kernel", wraps=fused._add_kernel) as add,
                      patch.object(fused, "_tail_swiglu_kernel", wraps=fused._tail_swiglu_kernel) as tail_gate,
                      patch.object(fused, "_tail_add_kernel", wraps=fused._tail_add_kernel) as tail_down,
                      patch.object(fused, "_tail_out_kernel", wraps=fused._tail_out_kernel) as tail_out,
                      patch.object(fused, "_flat_add_kernel", wraps=fused._flat_add_kernel) as flat):
                    q = fused.project_query(query, x)
                    h = fused.project_residual(out, x, residual)
                    actual = fused.prefill_mlp(mlp, h, lut, h)
                active = int(768 <= rows <= 1024 or 1280 <= rows < 1536 or 1776 <= rows <= 1900)
                tail = int(897 <= rows <= 912)
                self.assertEqual(tail_query.call_count, int(tail or 1793 <= rows <= 1808))
                self.assertTrue(mx.array_equal(q.view(mx.uint16), expected_q.view(mx.uint16)).item())
                self.assertEqual(gate.call_count, active - tail)
                self.assertEqual(tail_gate.call_count, tail)
                self.assertEqual(tail_down.call_count, tail)
                self.assertEqual(tail_out.call_count, tail)
                self.assertEqual(add.call_count, 2 * int(768 <= rows <= 1024 or 1280 <= rows < 1536) - 2 * tail)
                self.assertEqual(flat.call_count, 2 * int(1776 <= rows <= 1900))
                self.assertTrue(mx.array_equal(h.view(mx.uint16), expected_h.view(mx.uint16)).item())
                self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
