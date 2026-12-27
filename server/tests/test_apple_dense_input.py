"""Check joint weighted input, dense QKV and the two 32-wide gate projections."""
import importlib.util
import unittest
from unittest.mock import patch
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DenseInputTests(unittest.TestCase):
    def test_input_and_gate_bits(self):
        import mlx.core as mx
        import mlx.nn as nn
        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash.apple_dense import dense_gdn_qkv, dense_input

        mx.random.seed(1729)

        def linear(width):
            proj = nn.Linear(1, 1, bias=False)
            proj.weight = mx.random.uniform(-0.03, 0.03, (width, 4096), dtype=mx.bfloat16)
            mx.eval(proj.weight)
            return proj

        norm = nn.RMSNorm(4096, eps=1.e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        gdn = SimpleNamespace(in_proj_qkv=linear(8192), in_proj_b=linear(32), in_proj_a=linear(32))
        layer = SimpleNamespace(input_layernorm=norm, is_linear=True, linear_attn=gdn)
        for n in (769, 774, 784, 880, 895, 896, 897, 902, 912, 1297, 1328, 1431, 1479, 1793, 1798, 1808):
            with self.subTest(rows=n):
                step = 2 if n in (895, 1793) else 1
                x = mx.random.normal((1, n * step, 4096), dtype=mx.bfloat16)[:, ::step]
                h, panel = dense_input(layer, x)
                ref = norm(x)
                got = h, *dense_gdn_qkv(gdn, h, panel)
                expected = ref, gdn.in_proj_qkv(ref), gdn.in_proj_b(ref), gdn.in_proj_a(ref)
                for a, b in zip(got, expected, strict=True):
                    self.assertEqual(a.shape, b.shape)
                    self.assertEqual(a.dtype, b.dtype)
                    self.assertTrue(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())

        for n in (17, 768, 785, 879, 913, 1024, 1279, 1536, 1776, 1792, 1809):
            x = mx.zeros((1, n, 4096), dtype=mx.bfloat16)
            self.assertIsNone(dense_input(layer, x)[1])
        x = mx.zeros((1, 896, 4096), dtype=mx.bfloat16)
        norm.eps = 1.e-5
        self.assertIsNone(dense_input(layer, x)[1])
        norm.eps = 1.e-6
        gdn.in_proj_a.bias = mx.zeros((32,), dtype=mx.bfloat16)
        self.assertIsNone(dense_input(layer, x)[1])

    def test_shared_input_panel(self):
        import mlx.core as mx
        import mlx.nn as nn
        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense as dense

        mx.random.seed(2261)

        def linear(width):
            proj = nn.Linear(1, 1, bias=False)
            proj.weight = mx.random.uniform(-0.03, 0.03, (width, 4096), dtype=mx.bfloat16)
            mx.eval(proj.weight)
            return proj

        norm = nn.RMSNorm(4096, eps=1.e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        attn = SimpleNamespace(q_proj=linear(8192), k_proj=linear(1024), v_proj=linear(1024))
        layer = SimpleNamespace(input_layernorm=norm, is_linear=False, self_attn=attn)

        def equal(a, b):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            self.assertTrue(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())

        for n in (895, 896, 897, 902, 912, 913):
            with self.subTest(rows=n):
                x = mx.random.normal((1, n * 2, 4096), dtype=mx.bfloat16)[:, ::2]
                with patch.object(dense, "_input_panel", wraps=dense._input_panel) as panel_norm:
                    src, panel = dense.dense_input(layer, x)
                self.assertEqual(panel_norm.call_count, int(895 <= n <= 912))
                ref = norm(x)
                if n > 912:
                    self.assertIsNone(panel)
                    self.assertIsNone(dense.dense_qkv(attn, src, False, packed=panel))
                    equal(src, ref)
                    continue
                tm = dense._row_blocks(n)
                equal(panel, dense._pack_input(ref, (n + 16 * tm - 1) // (16 * tm), tm))
                # Supply unnormalized rows to prove that only shape metadata is read.
                layout = x if 895 <= n <= 912 else src
                q, k, v = dense.dense_qkv(attn, layout, False, packed=panel)
                equal(q, attn.q_proj(ref))
                equal(k, attn.k_proj(ref))
                equal(v, attn.v_proj(ref).reshape(1, n, 4, 256).transpose(0, 2, 1, 3))

        # A biased K projection must receive the actual row-major RMSNorm.
        x = mx.random.normal((1, 895, 4096), dtype=mx.bfloat16)
        attn.k_proj.bias = mx.zeros((1024,), dtype=mx.bfloat16)
        src, panel = dense.dense_input(layer, x)
        self.assertIsNone(dense.dense_qkv(attn, src, False, packed=panel))
        equal(src, norm(x))
