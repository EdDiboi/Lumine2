"""Check fixed-point Pillow coefficients and every BF16 patch without weights."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("PIL") and importlib.util.find_spec("numpy"),
                     "requires Pillow and NumPy")
class VerticalResizeTests(unittest.TestCase):
    def test_unsupported_version_and_grid_fall_back(self):
        from PIL import Image
        from sash.apple_resize import make_vertical_patcher
        with patch.object(Image, "__version__", "other"):
            self.assertIsNone(make_vertical_patcher(None))
        processor = SimpleNamespace(_resolved_size=lambda h, w, factor: (352, 640))
        self.assertIsNone(make_vertical_patcher(SimpleNamespace(processor=processor)))

    def test_integer_impulses(self):
        import numpy as np
        from PIL import Image
        from sash.apple_resize import coefficients
        if Image.__version__ != "13.0.0":
            self.skipTest("requires the supported Pillow version")
        basis = np.eye(720, dtype=np.int32) * (1 << 22)
        expected = np.asarray(Image.fromarray(basis).resize((720, 704), Image.Resampling.BICUBIC))
        actual = np.zeros_like(expected)
        for row, taps in enumerate(coefficients()):
            for j, weight in enumerate(taps[1:]):
                if weight:
                    actual[row, taps[0] + j] = weight
        np.testing.assert_array_equal(actual, expected)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
    def test_vertical_bitwise(self):
        import mlx.core as mx
        import numpy as np
        from PIL import Image
        if (Image.__version__ != "13.0.0" or mx.__version__ != "0.32.5"
                or not mx.metal.is_available() or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the supported Pillow and Metal versions")
        from sash.apple_resize import make_vertical_patcher
        from sash.apple_vision import PatchPixels
        processor = SimpleNamespace(
            do_rescale=True, rescale_factor=1/255, do_normalize=True,
            image_mean=[0.5] * 3, image_std=[0.5] * 3, _resolved_size=lambda h, w, factor: (704, 1280))
        baseline = PatchPixels(processor, mx.bfloat16)
        fused = make_vertical_patcher(baseline)
        rng = np.random.default_rng(6292)
        values = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
        for array in (values, (values >= 128).astype(np.uint8) * 255):
            frame = Image.fromarray(array)
            expected, grid = baseline(frame)
            result, new_grid = fused(frame.tobytes())
            self.assertEqual(grid, new_grid)
            self.assertTrue(mx.array_equal(result.view(mx.uint16), expected.view(mx.uint16)).item())
