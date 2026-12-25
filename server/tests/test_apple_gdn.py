"""Compare paired prefill with stock Qwen3.5, including every recurrent state bit."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class PairedUpdateTests(unittest.TestCase):
    def test_paired_update_bitwise_and_dispatch(self):
        import mlx.core as mx

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 reduction layout")
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
        from sash import apple_gdn

        key = mx.random.key(173)

        def rand(*shape, dtype=mx.bfloat16):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.normal(shape, key=sample).astype(dtype)

        state = rand(1, 32, 128, 128, dtype=mx.float32)
        for length, initial, enabled, paired in (
            (1, state, True, False), (127, state, True, False),
            (128, None, True, True), (129, state, True, True),
            (774, state, True, True), (1024, state, True, True), (1798, state, True, True),
            (128, state.astype(mx.bfloat16), True, False), (128, state, False, False),
        ):
            with self.subTest(length=length, initial=None if initial is None else initial.dtype,
                              enabled=enabled):
                q, k = (mx.fast.rms_norm(rand(1, length, 16, 128), None, 1e-6 / 128) * scale
                        for scale in (1 / 128, 128 ** -0.5))
                args = (q, k, rand(1, length, 32, 128), rand(1, length, 32),
                        rand(1, length, 32), rand(32), rand(32))
                expected = gated_delta_update(*args, state=initial, use_kernel=enabled)
                with patch.object(apple_gdn, "_paired", wraps=apple_gdn._paired) as kernel:
                    actual = apple_gdn.paired_update(*args, state=initial, use_kernel=enabled)
                self.assertEqual(kernel.call_count, int(paired))
                for got, ref in zip(actual, expected, strict=True):
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertEqual(got.shape, ref.shape)
                    bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                    self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item())
