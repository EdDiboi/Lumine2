"""Check native dense MLP parity, padding and split-K accumulation."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DensePrefillTests(unittest.TestCase):
    def test_schedule_only_times_complete_bf16_image_calls(self):
        from sash import apple_dense
        from sash.apple_backend import AppleBackend

        backend = AppleBackend.__new__(AppleBackend)
        backend._panel_schedule = None
        backend.prefill_chunk = 1024
        backend._slide_layout = "bf16"

        def chunks(*args):
            return apple_dense._panel_threads(896, 64)

        with (patch.object(backend, "_prefill_chunks", side_effect=chunks),
              patch.object(apple_dense, "perf_counter", side_effect=[0, .27, 1, 1.2]) as timer):
            def run(*, image=True, start=0, hidden=False):
                return backend._prefill(None, None, None, [], start, 896,
                                        need_hidden=hidden, image=object() if image else None)

            self.assertEqual(run(image=False), 256)
            self.assertEqual(run(start=1), 256)
            self.assertEqual(run(hidden=True), 256)
            backend._slide_layout = "affine8"
            self.assertEqual(run(), 256)
            backend._slide_layout = "bf16"
            backend.prefill_chunk = 256
            self.assertEqual(run(), 256)
            timer.assert_not_called()
            backend.prefill_chunk = 1024
            self.assertEqual(run(), 64)
            self.assertEqual(run(), 256)
            self.assertFalse(backend._panel_schedule.wide)
            self.assertEqual(timer.call_count, 4)

    def test_prefill_group_schedule(self):
        from sash import apple_dense

        schedule = apple_dense.PanelSchedule()

        def run(rows, seconds, expected):
            with patch.object(apple_dense, "perf_counter", side_effect=[0, seconds]):
                with schedule.measure(rows):
                    self.assertEqual(apple_dense._panel_threads(rows, 64), expected)
                    self.assertEqual(apple_dense._panel_threads(1297, 64), 64)

        run(895, .203, 64)
        run(896, .232, 64)
        run(902, .268, 64)
        run(896, .233, 256)
        run(1798, .424, 256)
        run(1791, .414, 64)
        run(896, .204, 64)
        # Unrelated context lengths retain their normal dispatch and cannot
        # switch the schedule even if a long prompt takes more than 240 ms.
        run(1297, .4, 64)
        run(895, .201, 64)

    def test_retry_normal_groups_after_a_transient_delay(self):
        from sash import apple_dense

        schedule = apple_dense.PanelSchedule()

        def run(ms, rows=895):
            with patch.object(apple_dense, "perf_counter", side_effect=[0, ms / 1000]):
                with schedule.measure(rows):
                    return apple_dense._panel_threads(rows, 64)

        self.assertEqual(run(245), 64)
        self.assertEqual(run(231), 256)
        self.assertEqual(run(233, 896), 256)
        self.assertEqual(run(459, 1792), 256)
        self.assertEqual(run(246), 256)
        self.assertEqual([run(233) for _ in range(4)], [256] * 4)
        self.assertEqual(run(226), 64)
        self.assertEqual(run(231), 64)
        self.assertFalse(schedule.wide)

    def test_back_off_after_an_unsuccessful_retry(self):
        from sash import apple_dense

        schedule = apple_dense.PanelSchedule()

        def run(ms):
            with patch.object(apple_dense, "perf_counter", side_effect=[0, ms / 1000]):
                with schedule.measure(896):
                    return apple_dense._panel_threads(896, 64)

        for count in (4, 8, 16, 32, 32):
            self.assertEqual(run(252), 64)
            self.assertEqual([run(230) for _ in range(count)], [256] * count)
        self.assertEqual(run(250), 64)
        self.assertEqual(run(220), 256)
        self.assertEqual(run(245), 64)
        self.assertEqual([run(228) for _ in range(4)], [256] * 4)
        self.assertEqual(run(208), 64)

    def test_group_selection_is_scoped_to_the_call(self):
        from sash import apple_dense

        a, b = apple_dense.PanelSchedule(), apple_dense.PanelSchedule()
        b.wide = True
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with a.measure(896):
                self.assertEqual(apple_dense._panel_threads(896, 128), 128)
                with b.measure(896):
                    self.assertEqual(apple_dense._panel_threads(896, 128), 256)
                self.assertEqual(apple_dense._panel_threads(896, 128), 128)
                raise RuntimeError("interrupted")
        self.assertFalse(a.wide)
        self.assertEqual(apple_dense._panel_threads(896, 128), 256)

    def test_down_projection_rounding_boundaries(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash.apple_dense import _linear_output

        # Using ones for every packed input makes each weight a summand.
        # Put one case in each half of two adjacent 32-channel groups.
        weights = np.zeros((256, 12288), dtype=np.float32)
        # Three isolated ones survive in their own 4096-product sum. Adding
        # them individually to 2**25 would discard all three.
        weights[0, [0, 4096, 5120, 6144, 8192]] = [2**25, 1, 1, 1, -(2**25)]
        # Cancel the first two partials before adding the last one.
        weights[16, [0, 4096, 8192]] = [2**25, -(2**25), 1]
        # Rounding the first partial to BF16 would leave a tie at 1 + 2**-8.
        weights[32, [0, 1, 4096, 8192]] = [1, 2**-9, 2**-9, 2**-9]
        # Round the projection before adding the residual of one.
        weights[48, [0, 1]] = [2**-8, 2**-17]
        weights = mx.array(weights, dtype=mx.bfloat16)
        expected = np.zeros(256, dtype=np.uint16)
        expected[[0, 16, 32, 48]] = [0x4080, 0x3F80, 0x3F81, 0x3F80]

        for tm in (3, 4):
            inputs = mx.ones((1, 768, tm, 32, 8), dtype=mx.bfloat16)
            residual = np.zeros((1, 16 * tm - 1, 256), dtype=np.float32)
            residual[:, :, 48] = 1
            src = mx.array(residual, dtype=mx.bfloat16)
            for threads in (64, 256):
                with self.subTest(tm=tm, threads=threads):
                    actual = _linear_output(inputs, weights, src, threads)
                    self.assertEqual(actual.shape, src.shape)
                    self.assertEqual(actual.dtype, mx.bfloat16)
                    np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)),
                                                  np.broadcast_to(expected, src.shape))

    def test_down_pipeline_boundaries(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense

        # Probe the first two loads and the last drain of each 4096-wide sum.
        # Alternate signs between 16-row blocks and between 64-row panels.
        signs = np.where(np.indices((14, 4)).sum(axis=0) % 2, -1, 1).astype(np.float32)
        packed = mx.broadcast_to(mx.array(signs[:, None, :, None, None], dtype=mx.bfloat16),
                                 (14, 768, 4, 32, 8))
        signs = np.repeat(signs.reshape(-1), 16)[:, None]
        weights = np.zeros((64, 12288), dtype=np.float32)
        expected = np.zeros(64, dtype=np.float32)
        for part in range(3):
            for j, offset in enumerate((0, 15, 16, 4095)):
                channel = 16 * j + 4 * part
                weights[channel, part * 4096 + offset] = expected[channel] = 4 * part + j + 1

        # The first two results depend on the three separate partial sums.
        # The last two check the projection rounding and residual boundary.
        weights[3, [0, 4096, 5120, 6144, 8192]] = [2**25, 1, 1, 1, -(2**25)]
        weights[19, [0, 4096, 8192]] = [2**25, -(2**25), 1]
        weights[35, [0, 1, 4096, 8192]] = [1, 2**-9, 2**-9, 2**-9]
        weights[63, [0, 1]] = [2**-8, 2**-17]
        expected[[3, 19, 35, 63]] = [4, 1, 1 + 2**-7, 1]
        weights = mx.tile(mx.array(weights, dtype=mx.bfloat16), (64, 1))
        residual = np.zeros((896, 4096), dtype=np.float32)
        residual[:, 63::64] = signs
        expected = signs * np.tile(expected, 64)
        # Empty channels are positive zero regardless of the input sign.
        expected[expected == 0] = 0
        bits = (expected.view(np.uint32) >> 16).astype(np.uint16)
        for rows, threads in ((894, 64), (895, 64), (896, 256)):
            with self.subTest(rows=rows, threads=threads):
                src = mx.array(residual[None, :rows], dtype=mx.bfloat16)
                with patch.object(apple_dense, "_down_pipeline", wraps=apple_dense._down_pipeline) as pipe:
                    actual = apple_dense._linear_output(packed, weights, src, threads)
                self.assertEqual(pipe.call_count, int(rows in (895, 896)))
                self.assertEqual(actual.dtype, mx.bfloat16)
                np.testing.assert_array_equal(np.asarray(actual.view(mx.uint16)), bits[None, :rows])

    def test_down_pipeline_channel_order(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense

        # Pick one distinct input per output in each partial sum. Each
        # partition uses a permutation so every input channel contributes.
        columns = np.arange(4096)
        picks = (columns, 4095 - columns, (37 * columns + 13) % 4096)
        weights = np.zeros((4096, 12288), dtype=np.uint16)
        for part, (indices, word) in enumerate(zip(picks, (0x3F80, 0x4080, 0x4180))):
            weights[columns, part * 4096 + indices] = word
        weights = mx.array(weights).view(mx.bfloat16)

        # Each input is -1, 0 or 1. Weights 1, 4 and 16 keep all sums
        # exact in BF16 and distinguish the three contributions.
        rng = np.random.default_rng(843)
        data = rng.integers(-1, 2, (3, 896, 4096), dtype=np.int8)
        expected = np.full((896, 4096), 32, dtype=np.int8)
        for part, indices in enumerate(picks):
            expected += data[part][:, indices] * (4**part)

        for rows, threads in ((895, 64), (896, 256)):
            with self.subTest(rows=rows, threads=threads):
                panels = [apple_dense._pack_input(mx.array(x[None, :rows], dtype=mx.bfloat16), 14)
                          for x in data]
                packed = mx.concatenate(panels, axis=1)
                src = mx.full((1, rows, 4096), 32, dtype=mx.bfloat16)
                actual = apple_dense._linear_output(packed, weights, src, threads)
                self.assertEqual(actual.dtype, mx.bfloat16)
                np.testing.assert_array_equal(np.asarray(actual.astype(mx.float32)),
                                              expected[None, :rows])

    def test_gate_lookup_uses_rounded_bf16_words(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash.apple_dense import _gate_pipeline

        # Ones in the input panel turn each dot product into a sum. The last
        # fragment makes two BF16 ties. The other two sums are outside the
        # finite nonzero range of FP16. Every four-channel vector repeats.
        panel = mx.ones((14, 256, 4, 32, 8), dtype=mx.bfloat16)
        gate = np.zeros((4, 4096), dtype=np.float32)
        gate[:, 0] = [1, 1, 2**20, -(2**-32)]
        gate[0, 4080] = 2**-8
        gate[1, 4095] = 3 * 2**-8
        gate = mx.tile(mx.array(gate, dtype=mx.bfloat16), (3072, 1))
        up = mx.zeros((12288, 4096), dtype=mx.bfloat16)
        up[:, 4095] = 1

        # A reversible table and a unit up projection expose the address
        # used by the kernel, even where a SiLU table would round to zero.
        table = mx.array(np.arange(65536, dtype=np.uint16) ^ 0x8041).view(mx.bfloat16)
        indices = np.array([0x3F80, 0x3F82, 0x4980, 0xAF80], dtype=np.uint16)
        expected = mx.array(np.tile(indices ^ 0x8041, 2))
        for threads in (64, 256):
            with self.subTest(threads=threads):
                actual = _gate_pipeline(
                    inputs=[panel, gate, up, table], template=[("TM", 2), ("TILES", 14)],
                    grid=(14 * 768 * 32, 1, 1), threadgroup=(threads, 1, 1),
                    output_shapes=[(14, 768, 4, 32, 8)], output_dtypes=[mx.bfloat16],
                )[0]
                self.assertTrue(mx.all(actual.view(mx.uint16) == expected).item())

    def test_mlp_matches_native(self):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP
        from sash import apple_dense
        from sash.apple_dense import dense_mlp
        from sash.apple_gdn import silu_table

        mx.random.seed(814)
        mlp = Qwen3_5MLP(1, 1)
        for proj, shape in ((mlp.gate_proj, (12288, 4096)), (mlp.up_proj, (12288, 4096)),
                            (mlp.down_proj, (4096, 12288))):
            proj.weight = mx.random.uniform(-0.03, 0.03, shape, dtype=mx.bfloat16)
            mx.eval(proj.weight)
        mlp.eval()
        lut = silu_table()
        norm = nn.RMSNorm(4096, eps=1.e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        for rows in (17, 767, 768, 769, 774, 784, 785, 879, 880, 881, 895, 896, *range(897, 913),
                     913, 1024, 1025, 1279, 1280, 1297, 1328, 1431, 1479, 1535, 1536,
                     1775, 1776, 1791, 1792, *range(1793, 1809), 1809, 1900, 1901):
            with self.subTest(rows=rows):
                step = 2 if rows in (880, 895, 1791) else 1
                x = mx.random.normal((1, rows * step, 4096), dtype=mx.bfloat16)[:, ::step]
                h = mx.random.normal((1, rows * step, 4096), dtype=mx.bfloat16)[:, ::step]
                if 895 <= rows <= 912 or 1793 <= rows <= 1808:
                    # Exercise the normal image schedule here. The normalized
                    # call below runs with the wider default groups.
                    with (apple_dense.PanelSchedule().measure(rows),
                          patch.object(apple_dense, "_linear_output", wraps=apple_dense._linear_output) as down):
                        result = dense_mlp(mlp, x, lut, h)
                        mx.eval(result)
                    self.assertEqual(down.call_args.args[3], 64)
                    actual = down.call_args.args[0]
                    native = nn.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
                    tm = 4 if rows <= 896 else 3
                    tiles = (rows + 16 * tm - 1) // (16 * tm)
                    padding = tiles * tm * 16 - rows
                    if padding:
                        native = mx.concatenate([native, mx.repeat(native[:, -1:], padding, axis=1)], axis=1)
                    # Each packed lane holds two groups of four values eight rows apart.
                    packed = native.reshape(tiles, tm, 2, 2, 4, 768, 2, 2, 4)
                    packed = packed.transpose(0, 5, 1, 3, 6, 4, 7, 2, 8).reshape(tiles, 768, tm, 32, 8)
                    self.assertTrue(mx.array_equal(actual.view(mx.uint16), packed.view(mx.uint16)).item())
                else:
                    result = dense_mlp(mlp, x, lut, h)
                if not (768 <= rows <= 1024 or 1280 <= rows < 1536 or 1776 <= rows <= 1900):
                    self.assertIsNone(result)
                    continue
                expected = h + mlp(x)
                self.assertTrue(mx.array_equal(expected.view(mx.uint16), result.view(mx.uint16)).item())
                summed = h + x
                expected = summed + mlp(norm(summed))
                packed = dense_mlp(mlp, x, lut, h, norm=norm)
                self.assertTrue(mx.array_equal(expected.view(mx.uint16), packed.view(mx.uint16)).item())
                if rows > 1024:
                    two = h + mx.concatenate((mlp(x[:, :1024]), mlp(x[:, 1024:])), axis=1)
                    self.assertTrue(mx.array_equal(two.view(mx.uint16), result.view(mx.uint16)).item())

        x = mx.zeros((1, 896, 4096), dtype=mx.bfloat16)
        self.assertIsNone(dense_mlp(mlp, x, lut, None))
        self.assertIsNone(dense_mlp(mlp, x.astype(mx.float16), lut, x))
        self.assertIsNone(dense_mlp(mlp, x, lut, x[:, :512]))
        self.assertIsNone(dense_mlp(mlp, x, lut[:256], x))
        norm.eps = 1.e-5
        self.assertIsNone(dense_mlp(mlp, x, lut, x, norm=norm))
        norm.eps = 1.e-6
        norm.weight = norm.weight.astype(mx.float32)
        self.assertIsNone(dense_mlp(mlp, x, lut, x, norm=norm))
        mlp.gate_proj = nn.Linear(64, 64, bias=True)
        self.assertIsNone(dense_mlp(mlp, x, lut, x))
