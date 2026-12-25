"""Bitwise projection and fallback checks for the 8-bit M5 draft verifier."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"), "requires MLX VLM")
class DraftProjectionTests(unittest.TestCase):
    def test_projection_bits_and_guards(self):
        import mlx.core as mx
        import mlx.nn as nn

        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        from sash import apple_draft as draft

        if not draft.supported():
            self.skipTest("requires the supported M5 split-K schedule")
        mx.random.seed(931)
        for k, n in ((4096, 1024), (4096, 4096), (4096, 8192), (12288, 4096)):
            with self.subTest(k=k, n=n):
                layer = nn.QuantizedLinear(64, 1, bits=8, group_size=64, bias=False)
                layer.weight = mx.random.randint(0, 256, (n, k), dtype=mx.uint8).view(mx.uint32)
                layer.scales = mx.random.uniform(0.00005, 0.00018, (n, k // 64), dtype=mx.bfloat16)
                layer.biases = layer.scales * mx.array(-127.0, dtype=mx.bfloat16)
                layer.eval()
                mx.eval(layer.parameters())
                with patch.object(draft, "_kernel", wraps=draft._kernel) as kernel:
                    for rows in range(1, 19):
                        x = mx.random.normal((1, rows, k), dtype=mx.bfloat16)
                        expected = layer(x)
                        actual = draft.project(layer, x)
                        self.assertEqual(kernel.call_count, int(rows == 17 and n != 1024))
                        kernel.reset_mock()
                        self.assertEqual(actual.dtype, expected.dtype)
                        self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())
                if (k, n) == (4096, 4096):
                    self._check_fallbacks(draft, layer)
                del layer
        x = mx.random.normal((1, 17, 4096), dtype=mx.bfloat16)
        with patch.object(draft, "_kernel", side_effect=AssertionError("unsupported input reached Metal")):
            for layer in (nn.Linear(4096, 32), nn.QuantizedLinear(4096, 32, bits=8, bias=False),
                          nn.QuantizedLinear(4096, 1024, bits=4, bias=False),
                          nn.QuantizedLinear(4096, 1024, bits=8, bias=True)):
                layer.eval()
                self.assertTrue(mx.array_equal(draft.project(layer, x), layer(x)).item())

    def _check_fallbacks(self, draft, layer):
        import mlx.core as mx

        def fallback(x):
            expected = layer(x)
            actual = draft.project(layer, x)
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertTrue(mx.array_equal(actual, expected).item())

        with patch.object(draft, "_kernel", side_effect=AssertionError("unsupported input reached Metal")):
            x = mx.random.normal((1, 17, 4096), dtype=mx.bfloat16)
            fallback(x[0])
            fallback(mx.concatenate([x, x]))
            fallback(x.astype(mx.float32))
            layer.train()
            fallback(x)
            layer.eval()
            layer.bias = mx.zeros((4096,), dtype=mx.bfloat16)
            fallback(x)
            del layer.bias
            layer.scales = layer.scales.astype(mx.float32)
            layer.biases = layer.biases.astype(mx.float32)
            fallback(x)
