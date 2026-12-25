"""Check all outputs and dispatch boundaries of the mixed GDN and Z kernel."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class PairedZTests(unittest.TestCase):
    def test_paired_z_outputs_and_dispatch(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"
                or not mx.metal.is_nax_available()):
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
        from sash import apple_gdn

        key = mx.random.key(324)

        def rand(*shape, dtype=mx.bfloat16):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.normal(shape, key=sample).astype(dtype)

        proj = nn.QuantizedLinear(64, 1, bias=False, group_size=64, bits=8)
        proj.weight = mx.random.randint(0, 256, (4096, 4096), dtype=mx.uint8,
                                        key=mx.random.key(328)).view(mx.uint32)
        proj.scales = mx.abs(rand(4096, 64)) * 0.0001
        proj.biases = proj.scales * -127.0
        dense = nn.Linear(1, 1, bias=False)
        dense.weight = rand(4096, 4096) * 0.01
        gdn = SimpleNamespace(head_v_dim=128, in_proj_z=proj, A_log=rand(32), dt_bias=rand(32))
        state = rand(1, 32, 128, 128, dtype=mx.float32)
        for rows in (767, 768, 774, 896, 1024, 1025, 1775, 1776, 1791, 1792, 1798, 1900, 1901):
            with self.subTest(rows=rows):
                initial = None if rows in (768, 1798) else state
                x = rand(1, rows, 4096)
                q, k = (mx.fast.rms_norm(rand(1, rows, 16, 128), None, 1e-6 / 128) * scale
                        for scale in (1 / 128, 128 ** -0.5))
                args = (q, k, rand(1, rows, 32, 128), rand(1, rows, 32), rand(1, rows, 32))
                y, final = gated_delta_update(*args, gdn.A_log, gdn.dt_bias, state=initial,
                                              use_kernel=True)
                for projection in (proj, dense):
                    gdn.in_proj_z = projection
                    expected = y, final, projection(x).reshape(1, rows, 32, 128)
                    with patch.object(apple_gdn, "_paired_z_kernel",
                                      wraps=apple_gdn._paired_z_kernel) as make_kernel:
                        result = apple_gdn.paired_z(gdn, x, *args, initial)
                    self.assertEqual(make_kernel.call_count, int(768 <= rows <= 1024 or 1776 <= rows <= 1900))
                    for got, ref in zip(result, expected, strict=True):
                        self.assertEqual(got.dtype, ref.dtype)
                        self.assertEqual(got.shape, ref.shape)
                        bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                        self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item())
        self.assertFalse(hasattr(dense, "_prefill_z_tiles"))

        # Packed tiles are derived inference state. Replacing any quantized
        # tensor must rebuild them without registering extra parameters.
        previous = apple_gdn._packed_z(proj)
        for key in ("weight", "scales", "biases"):
            self.assertIs(apple_gdn._packed_z(proj), previous)
            setattr(proj, key, mx.array(getattr(proj, key)))
            current = apple_gdn._packed_z(proj)
            mx.eval(current)
            self.assertIsNot(current, previous)
            self.assertNotIn("_prefill_z_tiles", proj.parameters())
            previous = current
