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

    def test_wide_prefill_on_reserved_cache(self):
        for prefix in (1297, 2304):
            self.cache = type(self.cache)()
            self.append(prefix)
            self.cache.prefix_cache_reserve(prefix + 1900)
            for rows in (1792, 1798, 1900):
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
