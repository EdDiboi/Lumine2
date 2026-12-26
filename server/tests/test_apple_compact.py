"""Bitwise projection checks for single-token and short BF16 decode blocks."""

import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class CompactProjectionTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from sash import apple_compact

        if mx.default_device() != mx.gpu or not apple_compact._supported():
            self.skipTest("requires the supported M5 Max GPU and MLX build")
        mx.random.seed(3561)

    def assert_projection(self, proj, x):
        import mlx.core as mx
        from sash import apple_compact

        actual, expected = apple_compact.project(proj, x), proj(x)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_decode_lengths_and_projection_shapes(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_compact as compact

        proj = nn.Linear(1, 1, bias=False)
        proj.eval()
        for n, k in ((1024, 4096), (4096, 4096), (8192, 4096), (12288, 4096), (4096, 12288)):
            proj.weight = mx.random.uniform(-0.03, 0.03, (n, k), dtype=mx.bfloat16)
            with (patch.object(compact, "_pack", wraps=compact._pack) as pack,
                  patch.object(compact, "_gemv", wraps=compact._gemv) as single,
                  patch.object(compact, "_nax", wraps=compact._nax) as nax,
                  patch.object(compact, "_wide", wraps=compact._wide) as wide):
                pair = compact.prepare(proj)
                mx.async_eval(pair)
                self.assertEqual(sum(a.nbytes for a in pair), proj.weight.nbytes * 3 // 4)
                for rows in (*range(1, 15), 16, 17):
                    with self.subTest(n=n, k=k, rows=rows):
                        x = mx.random.normal((1, rows, k), dtype=mx.bfloat16)
                        self.assert_projection(proj, x)
                        self.assertIs(compact.prepare(proj), pair)
                pack.assert_called_once()
                single.assert_called_once()
                self.assertEqual(wide.call_count, 13)
                self.assertEqual(nax.call_count, 2)
                self.assertEqual(set(proj.parameters()), {"weight"})
                self.assertEqual(set(proj.state), {"weight"})

    def test_escape_collision_and_replacement(self):
        import mlx.core as mx
        import mlx.nn as nn
        import numpy as np
        from sash import apple_compact as compact

        rng = np.random.default_rng(3421)
        bits = rng.integers(109 * 128, 122 * 128, (1024, 4096), dtype=np.uint16)
        bits[:, ::3] |= 0x8000
        bits[::13, :4] = [0, 0x8000, 0x3f80, 0xbf80]
        # Both quads fit in the exponent window but collide with the sentinel.
        bits[1, :4] = bits[1, 128:132] = 0x8000 | (108 * 128 + 2047)
        proj = nn.Linear(1, 1, bias=False)
        proj.eval()
        proj.weight = mx.array(bits).view(mx.bfloat16)
        x = mx.random.normal((1, 17, 4096), dtype=mx.bfloat16)
        for rows in (1, 3, 6, 9, 10, 11, 12, 13, 14, 16, 17):
            self.assert_projection(proj, x[:, :rows])
        old = compact.prepare(proj)
        self.assertEqual(old[0][0, 0].item(), 0xffffffff)
        self.assertEqual(old[0][1, 0].item(), 0xffffffff)
        proj.weight = -proj.weight
        self.assert_projection(proj, x)
        self.assertIsNot(compact.prepare(proj), old)
        proj.weight = proj.weight.astype(mx.float32)
        self.assertIsNone(compact.prepare(proj))
        self.assertNotIn("_compact_bf16", vars(proj))

    def test_fallback_before_packing(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_compact as compact

        class Custom(nn.Linear):
            pass

        def native(proj, x):
            with (patch.object(nn.Linear, "__call__", return_value=object()) as call,
                  patch.object(compact, "_pack", wraps=compact._pack) as pack):
                self.assertIs(compact.project(proj, x), call.return_value)
                call.assert_called_once_with(x)
                pack.assert_not_called()

        proj = nn.Linear(1, 1, bias=False)
        proj.weight = mx.zeros((1024, 4096), dtype=mx.bfloat16)
        x = mx.zeros((1, 3, 4096), dtype=mx.bfloat16)
        native(proj, x)
        proj.eval()
        special = Custom(1, 1, bias=False)
        special.weight = proj.weight
        special.eval()
        native(special, x)
        for shape in ((1, 0, 4096), (1, 15, 4096), (1, 18, 4096), (2, 3, 4096), (3, 4096), (1, 3, 4095)):
            native(proj, mx.zeros(shape, dtype=mx.bfloat16))
        native(proj, x.astype(mx.float32))
        with patch.object(compact, "_supported", return_value=False):
            native(proj, x)
        with patch.object(mx, "default_device", return_value=mx.cpu):
            native(proj, x)
        proj.bias = mx.zeros((1024,), dtype=mx.bfloat16)
        native(proj, x)
        del proj.bias
        proj.weight = proj.weight.astype(mx.float16)
        native(proj, x)
        proj.weight = mx.zeros((32, 4096), dtype=mx.bfloat16)
        native(proj, x)

    def test_alignment_after_weight_swap(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_compact as compact

        proj = nn.Linear(4096, 1024, bias=False)
        proj.weight = proj.weight.astype(mx.bfloat16)
        proj.eval()
        self.assertIsNotNone(compact.prepare(proj))
        proj.weight = mx.zeros((1024 * 4096 + 1,), dtype=mx.bfloat16)[1:].reshape(1024, 4096)
        self.assertIsNone(compact.prepare(proj))
        self.assertNotIn("_compact_bf16", vars(proj))

        from sash import apple_joint, apple_joint_nax

        x = mx.zeros((1, 17, 4096), dtype=mx.bfloat16)
        with (patch.object(apple_joint, "_project", side_effect=AssertionError),
              patch.object(apple_joint_nax, "pair", side_effect=AssertionError)):
            for rows in (12, 16, 17):
                marker, draft = apple_joint._pair(proj, x[:, :1], x[:, :rows], compact=True)
                self.assertEqual(marker.shape, (1, 1, 1024))
                self.assertEqual(draft.shape, (1, rows, 1024))
                self.assertNotIn("_compact_bf16", vars(proj))

    def test_memory_limits(self):
        import subprocess
        import mlx.core as mx
        from sash import apple_compact as compact

        size = 10_368_319_488
        cap = size + (16 << 30)
        nr = cap // 16384
        with (patch.object(mx, "get_memory_limit", return_value=cap + 3) as limit,
              patch.object(mx, "get_active_memory", return_value=2),
              patch.object(mx, "get_cache_memory", return_value=1),
              patch.object(mx, "device_info", return_value={"max_recommended_working_set_size": cap + 4}),
              patch("os.sysconf", return_value=16384),
              patch("subprocess.check_output") as report):
            report.return_value = f"free: 2 pages, file_backed_inactive: {nr - 2:,} pages"
            self.assertTrue(compact._fits(size))
            self.assertFalse(compact._fits(size + 1))
            report.return_value = f"free: 1 pages, file_backed_inactive: {nr - 2:,} pages"
            self.assertFalse(compact._fits(size))
            report.return_value = "n/a"
            self.assertFalse(compact._fits(size))
            report.side_effect = subprocess.TimeoutExpired("meminfo", 1)
            self.assertFalse(compact._fits(size))
            report.reset_mock()
            limit.return_value = cap
            self.assertFalse(compact._fits(size))
            report.assert_not_called()

    def test_opt_in_and_cleanup(self):
        import os
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_compact as compact

        proj = nn.Linear(4096, 1024, bias=False)
        proj.weight = proj.weight.astype(mx.bfloat16)
        proj.eval()
        with (patch.object(compact, "_projections", return_value=[proj]),
              patch.object(compact, "_fits", return_value=False) as fits,
              patch.dict(os.environ, {"LUMINE_COMPACT_DECODE": "0"})):
            self.assertFalse(compact.initialize(None))
            fits.assert_not_called()
            os.environ["LUMINE_COMPACT_DECODE"] = "1"
            self.assertFalse(compact.initialize(None))
            fits.assert_called_once_with(1024 * 4096 * 3 // 2)
            self.assertNotIn("_compact_bf16", vars(proj))
            fits.return_value = True
            mx.eval(proj.weight)
            with patch.object(mx, "eval", side_effect=MemoryError):
                self.assertFalse(compact.initialize(None))
            self.assertNotIn("_compact_bf16", vars(proj))
            self.assertTrue(compact.initialize(None))
            self.assertIn("_compact_bf16", vars(proj))
