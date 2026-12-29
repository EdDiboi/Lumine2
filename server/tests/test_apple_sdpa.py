"""Bitwise M5 attention checks using live KVCache updates and no model weights."""
import importlib.util
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class CachedSDPATests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache
        from sash import apple_sdpa

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        self.mx, self.sdpa, self.cache = mx, apple_sdpa, KVCache()
        self.key = mx.random.key(8001)

    def normal(self, rows, heads=4, width=256):
        mx = self.mx
        self.key, k = mx.random.split(self.key)
        return mx.random.normal((1, heads, rows, width), dtype=mx.bfloat16, key=k)

    def check(self, q, k, v, path):
        mx, module, cache = self.mx, self.sdpa, self.cache
        offset = cache.offset
        expected = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask="causal")
        with (patch.object(module, "_draft", wraps=module._draft) as draft,
              patch.object(module, "_long", wraps=module._long) as prefill):
            actual = module.attention(q, k, v, mask="causal", cache=cache, scale=0.0625)
        self.assertEqual((draft.call_count, prefill.call_count),
                         (int(path == "draft"), int(path == "prefill")))
        self.assertEqual(cache.offset, offset)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(mx.sum(actual.view(mx.uint16) != expected.view(mx.uint16)).item(), 0)

    def append(self, rows):
        v = self.normal(4, rows).transpose(0, 2, 1, 3)
        return self.cache.update_and_fetch(self.normal(rows), v)

    def test_growing_cache_and_reserved_prefill(self):
        self.append(1297)
        k, v = self.append(1024)
        # Appending a multiple of the cache step leaves no padded tail.
        self.assertEqual(self.cache.keys.shape[2], 2321)
        q = self.normal(1024, 16)
        self.check(q, k, v, "stock")
        self.cache.prefix_cache_reserve(3328)
        self.check(q, *self.cache.state, "prefill")
        k, v = self.append(774)
        self.check(self.normal(774, 16), k, v, "prefill")

    def test_gated_prefill_and_unreserved_fallback(self):
        mx = self.mx
        self.append(1297)
        bits = mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16)
        for n, m in ((1024, 2321), (902, 2199), (896, 3095), (1798, 3095)):
            with self.subTest(n=n, m=m):
                if n != 1024:
                    self.cache.prefix_cache_reserve(3328)
                    self.cache.trim(self.cache.offset - (m - n))
                k, v = self.append(n)
                q = self.normal(n, 16)
                # Visit every BF16 sigmoid input, including nonfinite values.
                gate = mx.tile(bits, (n + 15) // 16)[:n*4096].reshape(1, n, 16, 256)
                qg = mx.concatenate([mx.zeros_like(gate), gate], axis=-1).reshape(1, n, 8192)
                raw = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.0625, mask="causal")
                expected = raw.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
                with patch.object(self.sdpa, "_long", wraps=self.sdpa._long) as prefill:
                    out = self.sdpa.attention(
                        q, k, v, mask="causal", cache=self.cache, scale=0.0625, qg=qg)
                self.assertEqual(prefill.call_count, int(n != 1024))
                self.assertEqual(out.shape, (1, n, 4096))
                self.assertTrue(mx.array_equal(
                    out.view(mx.uint16), expected.reshape(out.shape).view(mx.uint16)).item())

    def test_direct_panel_matches_gated_pack(self):
        from sash import apple_dense

        mx = self.mx
        bits = mx.arange(65536, dtype=mx.uint16).view(mx.bfloat16)
        for n, prefix in ((895, 2193), (896, 2199), (897, 2199), (902, 1297), (912, 1297), (913, 1297)):
            m = n + prefix
            self.cache = type(self.cache)()
            self.append(3839)
            self.cache.trim(3839 - prefix)
            self.append(n)
            q = self.normal(n, 16)
            gate = mx.tile(bits, (n + 15) // 16)[:n*4096].reshape(1, n, 16, 256)
            all_bits = mx.concatenate([mx.zeros_like(gate), gate], axis=-1).reshape(1, n, 8192)
            finite = self.normal(n, 1, 8192).reshape(1, n, 8192)
            for case in ("finite_values", "masked_nan", "short_backing"):
                with self.subTest(n=n, case=case):
                    if case == "masked_nan":
                        for pos in (prefix + 64, m):
                            self.cache.values[:, 1, pos, 129] = mx.array(float("nan"), mx.bfloat16)
                    if case == "short_backing":
                        self.cache.values = self.cache.values[:, :, :m, :]
                    k, v = self.cache.state
                    qg = finite if case == "finite_values" else all_bits
                    kwargs = dict(mask="causal", cache=self.cache, scale=0.0625, qg=qg)
                    reference = self.sdpa.attention(q, k, v, **kwargs)
                    expected = reference
                    if n <= 912 and case != "short_backing":
                        tiles, tm = (19, 3) if n > 896 else (14, 4)
                        expected = apple_dense._pack_input(reference, tiles, tm)
                    panel = self.sdpa.attention(q, k, v, panel=True, **kwargs)
                    self.assertEqual(panel.shape, expected.shape)
                    self.assertEqual(panel.dtype, expected.dtype)
                    self.assertTrue(mx.array_equal(
                        panel.view(mx.uint16), expected.view(mx.uint16)).item())
                    self.assertEqual(self.cache.offset, m)

    def test_wide_prefill_on_reserved_cache(self):
        for prefix in (1297, 2304):
            self.cache = type(self.cache)()
            self.append(prefix)
            self.cache.prefix_cache_reserve(prefix + 1900)
            for rows in (1776, 1791, 1792, 1798, 1900):
                with self.subTest(prefix=prefix, rows=rows):
                    self.cache.trim(self.cache.offset - prefix)
                    k, v = self.append(rows)
                    self.assertEqual(self.cache.offset, prefix + rows)
                    self.check(self.normal(rows, 16), k, v, "prefill")

    def test_short_drafts_and_fallbacks(self):
        # Repeatedly roll back an initial surplus of random cache rows.
        self.append(4352)
        for rows in range(8, 19):
            with self.subTest(rows=rows):
                self.cache.trim(self.cache.offset - 4084)
                k, v = self.append(rows)
                q = self.normal(16, rows).transpose(0, 2, 1, 3)
                self.check(q, k, v, "draft" if 9 <= rows <= 17 else "stock")

    def test_strided_cache_and_queries_after_update(self):
        # The cache state setter can accept token-major or stepped views.
        for layout in ("head", "step"):
            for rows in (9, 15, 16, 17, 513, 774):
                with self.subTest(layout=layout, rows=rows):
                    def backing():
                        if layout == "head":
                            return self.normal(4, 3328).transpose(0, 2, 1, 3)
                        return self.normal(6656)[:, :, ::2, :]

                    self.cache.state = backing(), backing()
                    self.cache.trim(3328 - 3095 + rows)
                    k, v = self.append(rows)
                    q = self.normal(rows, 16, 512)[..., ::2]
                    self.check(q, k, v, "prefill" if rows >= 512 else "draft")

    def test_rollback_with_independent_key_and_value_layouts(self):
        mx = self.mx
        rows, end, capacity = 895, 3095, 3328
        q = self.normal(rows, 16, 512)[..., ::2]
        keys, values = self.normal(capacity), self.normal(capacity)
        values[:, :, end:, :] = mx.array(float("nan"), mx.bfloat16)

        def layout(a, interleaved):
            if interleaved:
                return mx.contiguous(a.transpose(0, 2, 1, 3)).transpose(0, 2, 1, 3)
            return mx.contiguous(a)

        # Either cache can make MLX zero-fill the unused part of the last
        # tile. Keep the same logical inputs and vary the two strides alone.
        for key_view in (False, True):
            for value_view in (False, True):
                with self.subTest(key_view=key_view, value_view=value_view):
                    self.cache.state = layout(keys, key_view), layout(values, value_view)
                    self.cache.trim(capacity - end)
                    self.check(q, *self.cache.state, "prefill")

    def test_rollbacks_match_mlx_masked_tile_boundaries(self):
        # A zero probability times a nonfinite backed value can be NaN.
        # Compare the raw bits to MLX, including its exact masked tile span.
        mx = self.mx
        # Filling the initial step exactly can preserve a token-major view.
        # Leaving a spare row forces a head-major backing allocation.
        for initial in (3327, 3328):
            self.cache = type(self.cache)()
            self.append(initial)
            for tail in (mx.finfo(mx.bfloat16).max, float("nan"), float("inf")):
                for rows in (9, 17, 774, 1798):
                    with self.subTest(initial=initial, tail=tail, rows=rows):
                        self.cache.values[:, :, 3095:, :] = mx.array(tail, mx.bfloat16)
                        self.cache.trim(self.cache.offset - (3095 - rows))
                        k, v = self.append(rows)
                        self.check(self.normal(rows, 16), k, v, "prefill" if rows >= 512 else "draft")

    def test_prefill_value_lookahead_at_every_tail_length(self):
        # The last causal block for an early query tile may still be
        # hundreds of rows before the last block in the backing cache.
        mx = self.mx
        self.append(3327)
        for remainder in range(32):
            rows = 895 + remainder % 2
            end = 3072 + remainder
            with self.subTest(rows=rows, end=end):
                self.cache.values[:, :, end:, :] = mx.array(float("nan"), mx.bfloat16)
                self.cache.trim(self.cache.offset - (end - rows))
                k, v = self.append(rows)
                self.check(self.normal(rows, 16), k, v, "prefill")

    def test_paired_heads_on_rolled_back_cache(self):
        # Poison the spare rows in both backing layouts. Check each possible
        # 32-key tail across full and partial query fragments, including
        # direct two-image calls that do not use a packed output.
        from sash import apple_dense

        mx = self.mx
        for initial in (3327, 3328):
            self.cache = type(self.cache)()
            self.append(initial)
            for tail in range(32):
                end = 3072 + tail
                for n in (895, 896, 897, 912, 1791, 1792, 1793, 1808):
                    with self.subTest(initial=initial, rows=n, end=end):
                        self.cache.values[:, :, end:, :] = mx.array(float("nan"), mx.bfloat16)
                        self.cache.trim(self.cache.offset - (end - n))
                        k, v = self.append(n)
                        q = self.normal(n, 16)
                        gate = self.normal(n, 1, 8192).reshape(1, n, 8192)
                        options = dict(mask="causal", cache=self.cache, scale=0.0625)
                        raw = self.sdpa.attention(q, k, v, **options)
                        expected = self.sdpa.gated_output(raw, gate)
                        if n <= 912:
                            tiles, tm = (14, 4) if n <= 896 else (19, 3)
                            expected = apple_dense._pack_input(expected.reshape(1, n, 4096), tiles, tm)
                        actual = self.sdpa.attention(q, k, v, qg=gate, panel=n <= 912, **options)
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(mx.array_equal(
                            actual.view(mx.uint16), expected.view(mx.uint16)).item())
                        self.assertEqual(self.cache.offset, end)

    def test_capacity_and_offset_guard(self):
        self.append(3328)
        self.cache.trim(3328 - 3095)
        k, v = self.cache.state
        q = self.normal(774, 16)
        # One backing buffer is one row too short for the next 32-key tile.
        self.cache.values = self.cache.values[:, :, :3103, :]
        self.check(q, k, v, "stock")
        self.cache.trim(1)
        self.check(self.normal(17, 16), k, v, "stock")
