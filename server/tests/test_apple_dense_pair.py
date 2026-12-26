"""Regression test for split-K BF16 attention prefill using generated tensors."""

import importlib.util
from types import SimpleNamespace
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DensePairTests(unittest.TestCase):
    def test_projected_qkv(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash.apple_attention import _dense_kv
        from sash.apple_dense import dense_qkv

        mx.random.seed(518)

        def linear(width):
            proj = nn.Linear(1, 1, bias=False)
            proj.weight = mx.random.uniform(-0.03, 0.03, (width, 4096), dtype=mx.bfloat16)
            mx.eval(proj.weight)
            return proj

        attn = SimpleNamespace(q_proj=linear(8192), k_proj=linear(1024), v_proj=linear(1024))
        for rows in (769, 774, 784, 880, 895, 896, 897, 901, 912, 1280, 1297, 1328, 1366, 1431, 1479, 1535,
                     1776, 1791, 1792, 1793, 1798, 1808):
            with self.subTest(rows=rows):
                split = rows > 1024
                step = 2 if rows in (895, 1798) else 1
                x = mx.random.normal((1, step * rows, 4096), dtype=mx.bfloat16)[:, ::step]
                actual = dense_qkv(attn, x, split)
                q = attn.q_proj(x)
                k = _dense_kv(attn.k_proj, x) if split else attn.k_proj(x)
                v = _dense_kv(attn.v_proj, x) if split else attn.v_proj(x)
                expected = q, k, v.reshape(1, rows, 4, 256).transpose(0, 2, 1, 3)
                for ref, got in zip(expected, actual, strict=True):
                    self.assertEqual(got.shape, ref.shape)
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertTrue(mx.array_equal(got.view(mx.uint16), mx.contiguous(ref).view(mx.uint16)).item())

        for rows in (17, 768, 785, 879, 913, 1024, 1279, 1536, 1775, 1809):
            x = mx.zeros((1, rows, 4096), dtype=mx.bfloat16)
            self.assertIsNone(dense_qkv(attn, x, rows > 1024))
        # A single larger chunk uses a different native K/V reduction.
        x = mx.zeros((1, 1366, 4096), dtype=mx.bfloat16)
        self.assertIsNone(dense_qkv(attn, x, False))
        x = mx.zeros((1, 1798, 4096), dtype=mx.bfloat16)
        self.assertIsNone(dense_qkv(attn, x, False))
        attn.v_proj.bias = mx.zeros((1024,), dtype=mx.bfloat16)
        self.assertIsNone(dense_qkv(attn, x, True))
