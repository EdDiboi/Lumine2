"""Check split GDN projection, padded gate panels and recurrent cache updates."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class GDNProjectionTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"
                or not mx.metal.is_nax_available()):
            self.skipTest("requires the M5 matrix layout")

    def test_adjacent_panel_rows(self):
        import mlx.core as mx

        from sash import apple_dense

        # Four and eight nonzero channels give distinct BF16 scales. Changing
        # only the amplitude would give the same rounded RMS output in both rows.
        weight = mx.ones((4096,), dtype=mx.bfloat16)
        expected = mx.zeros((14, 256, 4, 32, 8), dtype=mx.bfloat16)
        expected[0, 0, 0, 8, :4] = 32
        expected[0, 0, 0, 2, :4] = 22.625
        expected[0, 0, 0, 10, :4] = 22.625
        for rows in (895, 896):
            with self.subTest(rows=rows):
                x = mx.zeros((1, rows, 4096), dtype=mx.bfloat16)
                x[0, 0, 8:12] = 1
                x[0, 1, :4] = 4
                x[0, 1, 8:12] = 4
                panel, = apple_dense._input_panel(
                    inputs=[x, weight], template=[("TM", 4), ("ARRIVAL", True)],
                    grid=(224 * 1024, 1, 1), threadgroup=(1024, 1, 1),
                    output_shapes=[expected.shape], output_dtypes=[mx.bfloat16])
                self.assertTrue(mx.array_equal(panel.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_rolling_convolution(self):
        import mlx.core as mx

        from sash import apple_gdn

        # Use the four-row kernel as an independent reference. Its last tile
        # loads replicated padding, while the rolling kernel stops at the end.
        stats = mx.fast.metal_kernel(
            name="reference_gdn_left_stats",
            input_names=["prev", "src", "weight", "lut", "y_left"],
            output_names=["q", "k", "v", "row_rstd"],
            source="#define LEFT_STATS\n" + apple_gdn._head_conv_source,
        )
        lut = apple_gdn.silu_table()
        key = mx.random.key(372)

        def draw(*shape):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.uniform(-1, 1, shape, dtype=mx.bfloat16, key=sample)

        prev, weight = draw(1, 3, 8192), draw(4, 8192)
        for rows in (895, 896):
            x, y = draw(1, rows, 4096), draw(1, rows, 2048)

            def apply(kernel, first, tile):
                shapes = [(1, rows, h, 128) for h in (8, 8, 16)]
                return kernel(
                    inputs=[prev, x, weight, lut] + ([y] if first else []),
                    template=[("FIRST", first), ("H", 16), ("D", tile)],
                    grid=(((rows + tile - 1) // tile) * 16 * 32, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=shapes + ([(1, rows, 16)] if first else []),
                    output_dtypes=[mx.bfloat16] * 3 + ([mx.float32] if first else []),
                )

            for first, original, rolling in (
                (0, apple_gdn._head_conv, apple_gdn._ring_head_conv),
                (16, stats, apple_gdn._left_stats_conv),
            ):
                with self.subTest(rows=rows, first=first):
                    reference = apply(original, first, 4)
                    actual = apply(rolling, first, 32)
                    for index, (a, b) in enumerate(zip(reference, actual, strict=True)):
                        bits = mx.uint32 if index == 3 else mx.uint16
                        self.assertTrue(mx.array_equal(a.view(bits), b.view(bits)).item(), index)

    def test_split_projection_bitwise(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated
        from sash import apple_dense, apple_gdn, apple_replay

        key = mx.random.key(719)

        def draw(*shape, scale=1.0, dtype=mx.bfloat16):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.uniform(-scale, scale, shape, dtype=dtype, key=sample)

        def linear(width):
            proj = nn.Linear(1, 1, bias=False)
            proj.weight = draw(width, 4096, scale=0.03)
            mx.eval(proj.weight)
            return proj

        gdn = SimpleNamespace(
            training=False, in_proj_qkv=linear(8192), in_proj_z=linear(4096),
            in_proj_b=linear(32), in_proj_a=linear(32), out_proj=linear(4096),
            A_log=draw(32), dt_bias=draw(32), conv1d=SimpleNamespace(weight=draw(8192, 4, 1)),
            norm=Qwen3_5RMSNormGated(128, eps=1e-6))
        gdn.norm.weight = draw(128)
        for proj in (gdn.in_proj_qkv, gdn.in_proj_z):
            tile = apple_gdn._tile_projection(proj.weight)
            mx.eval(tile)
            object.__setattr__(proj, "_mixed_prefill_tiles", (proj.weight, tile))
        layer = SimpleNamespace(linear_attn=gdn)
        lut = apple_gdn.silu_table()
        history = draw(1, 3, 8192)
        state = draw(1, 32, 128, 128, dtype=mx.float32)
        # Keep a distinct physical row 895 even when only 895 rows are valid.
        x = draw(1, 896, 4096)
        panel = apple_dense._pack_input(x, 14)
        mx.eval(lut, history, state, panel)
        self.assertFalse(mx.array_equal(x[:, -1], x[:, -2]).item())

        def run(rows, index):
            cache = [history, state]
            out = apple_replay._linear_attention(
                layer, x[:, :rows], cache, None, index, lut, False, panel=panel)
            mx.eval(out, *cache)
            self.assertIsNot(cache[0], history)
            self.assertIsNot(cache[1], state)
            return out, *cache

        def check(name, got, ref):
            self.assertEqual(got.shape, ref.shape, name)
            self.assertEqual(got.dtype, ref.dtype, name)
            bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
            self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item(), name)

        def check_result(actual, expected):
            for name, got, ref in zip(("output", "history", "state"), actual, expected, strict=True):
                check(name, got, ref)

        for rows in (895, 896):
            with (self.subTest(rows=rows),
                  patch.object(apple_dense, "_linear_output", wraps=apple_dense._linear_output) as full,
                  patch.object(apple_gdn, "_ring_head_conv", wraps=apple_gdn._ring_head_conv) as head,
                  patch.object(apple_gdn, "_left_stats_conv", wraps=apple_gdn._left_stats_conv) as conv,
                  patch.object(apple_dense, "_linear_halves", wraps=apple_dense._linear_halves) as halves):
                # The first layer always uses the separate convolution and gated projection.
                expected = run(rows, 0)
                full.assert_called_once()
                head.assert_not_called()
                conv.assert_not_called()
                halves.assert_not_called()
                packed = full.call_args.args[0]

                actual = run(rows, 1)
                for start, op in ((0, head), (16, conv)):
                    op.assert_called_once()
                    options = op.call_args.kwargs
                    self.assertEqual(dict(options["template"]), {"FIRST": start, "H": 16, "D": 32})
                    self.assertEqual(options["grid"], (28 * 16 * 32, 1, 1))
                    self.assertEqual(options["threadgroup"], (128, 1, 1))
                halves.assert_called_once()
                full.assert_called_once()
                left, right = halves.call_args.kwargs["inputs"][:2]
                # The projection drops the padded row, so compare its operands too.
                panels = mx.concatenate((left, right), axis=1)
                check("gated panels", panels, packed)
                check_result(actual, expected)

                if rows == 895:
                    # Rows 894 and 895 differ only in lane bit 1 of the last fragment.
                    tail = panels[-1, :, -1, 16:, 4:].reshape(256, 2, 4, 2, 4)
                    check("padded row", tail[:, :, 3], tail[:, :, 2])

                    # Tiling belongs to each projection independently. Removing
                    # the Z tiles keeps the first convolution and separates packing.
                    with patch.dict(vars(gdn.in_proj_z), _mixed_prefill_tiles=None):
                        fallback = run(rows, 1)
                    self.assertEqual(full.call_count, 2)
                    self.assertEqual(head.call_count, 2)
                    conv.assert_called_once()
                    halves.assert_called_once()
                    check_result(fallback, expected)

                    with patch.dict(vars(gdn.in_proj_qkv), _mixed_prefill_tiles=None):
                        fallback = run(rows, 1)
                    self.assertEqual(head.call_count, 2)
                    self.assertEqual(conv.call_count, 2)
                    self.assertEqual(halves.call_count, 2)
                    self.assertEqual(full.call_count, 2)
                    check_result(fallback, expected)
