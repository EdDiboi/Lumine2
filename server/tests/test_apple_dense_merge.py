"""Regression checks for two-frame prefill with dense BF16 language weights."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sash.apple_backend import AppleBackend


class SlideScheduleTests(unittest.TestCase):
    def test_only_supported_action_slides_merge(self):
        b = AppleBackend.__new__(AppleBackend)
        b.mx = SimpleNamespace(int32=np.int32, bfloat16=np.float16, default_device=lambda: "gpu", gpu="gpu",
                               contiguous=np.ascontiguousarray, async_eval=Mock(), eval=Mock())
        b.lm = SimpleNamespace(model=object())
        cache = [SimpleNamespace(state=[]) for _ in range(32)]

        def schedule(n, layout="bf16", *, hidden=False, supported=True, chunk=1024, start=0,
                     axes=3, dtype=np.int32):
            b._slide_layout, b.prefill_chunk = layout, chunk
            b._replay = SimpleNamespace(_supported=lambda *args: supported,
                                        prefill=Mock(side_effect=lambda model, ids, x, *a, **kw: x))
            ids = np.arange(n, dtype=np.int32)[None]
            positions = np.broadcast_to(ids.astype(dtype), (axes, 1, n))
            x = np.broadcast_to(np.float16(0), (1, n, 4096))
            b._prefill(ids, x, positions, cache, start, n, need_hidden=hidden)
            return [(call.args[1].shape[1], call.kwargs["merged_layout"])
                    for call in b._replay.prefill.call_args_list]

        for layout in ("bf16", "affine8"):
            for rows in (1776, 1791, 1792, 1797, 1798, 1900):
                self.assertEqual(schedule(rows, layout), [(rows, layout)])
        for rows in (1775, 1901):
            self.assertEqual(schedule(rows), [(1024, None), (rows - 1024, None)])
        for kwargs in (dict(layout=None), dict(hidden=True), dict(supported=False),
                       dict(axes=1), dict(dtype=np.int64)):
            self.assertEqual(schedule(1798, **kwargs), [(1024, None), (774, None)])
        self.assertEqual(schedule(1798, start=1), [(1024, None), (773, None)])
        self.assertEqual(schedule(1798, chunk=2048), [(1798, None)])


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class DenseMergeTests(unittest.TestCase):
    def test_mixed_norms_decline_the_slide_layout(self):
        import mlx.core as mx
        from sash import apple_replay

        norm = SimpleNamespace(weight=mx.ones((4096,), dtype=mx.bfloat16))
        other = SimpleNamespace(weight=mx.ones((4096,), dtype=mx.float32))
        layer = SimpleNamespace(is_linear=True, mlp=SimpleNamespace(gate_proj=None),
                                input_layernorm=norm, post_attention_layernorm=other)
        model = SimpleNamespace(execution_layers=[layer] * 32)
        with patch.object(mx.metal, "is_nax_available", return_value=True):
            self.assertIsNone(apple_replay.two_frame_layout(model))
            layer.input_layernorm, layer.post_attention_layernorm = other, norm
            self.assertIsNone(apple_replay.two_frame_layout(model))

    def test_other_layer_orders_decline_the_prefill_path(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache
        from sash import apple_replay, apple_sdpa

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        model = SimpleNamespace(execution_layers=[SimpleNamespace(is_linear=False) for _ in range(32)])
        self.assertFalse(apple_replay._supported(model, [KVCache() for _ in range(32)]))

    def test_merged_hidden_and_cache_bits(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
        from sash import apple_attention, apple_dense, apple_replay, apple_sdpa
        from sash.apple_gdn import silu_table

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        mx.random.seed(751)
        # Exercise the full recurrent MLP and the fallback on the attention layer.
        config = SimpleNamespace(
            hidden_size=4096, intermediate_size=32, full_attention_interval=4,
            linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128,
            linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
            num_attention_heads=16, num_key_value_heads=4, head_dim=256, attention_bias=False,
            max_position_embeddings=262144, rope_parameters=dict(
                partial_rotary_factor=0.25, rope_theta=10_000_000, mrope_section=[11, 11, 10]))
        full = SimpleNamespace(**vars(config))
        full.intermediate_size = 12288
        layers = [Qwen3_5DecoderLayer(full, 0), Qwen3_5DecoderLayer(config, 3)]
        for layer in layers:
            layer.set_dtype(mx.bfloat16)
            layer.eval()
            mx.eval(layer.parameters())
        self.assertTrue(apple_attention.supports_qk(layers[1].self_attn))
        model = SimpleNamespace(execution_layers=layers, fa_idx=1, norm=layers[0].input_layernorm)
        prev = (mx.random.normal((1, 3, 8192), dtype=mx.bfloat16),
                mx.random.normal((1, 32, 128, 128)))
        prefix = tuple(mx.random.normal((1, 4, 1297, 256), dtype=mx.bfloat16) for _ in range(2))

        def run(x, pos, merged):
            cache = [ArraysCache(2), KVCache()]
            cache[0][0], cache[0][1] = prev
            cache[1].state = prefix
            cache[1].prefix_cache_reserve(3328)
            spans = [(0, x.shape[1])] if merged else [(0, 1024), (1024, x.shape[1])]
            outputs = [apple_replay._forward(
                model, x[:, left:right], mx.contiguous(pos[..., left:right]), cache,
                lut=silu_table(), merged_layout="bf16" if merged else None) for left, right in spans]
            self.assertEqual(cache[1].offset, 1297 + x.shape[1])
            return mx.concatenate(outputs, axis=1), *cache[0].state, *cache[1].state

        for rows in (1776, 1791, 1792, 1797, 1798, 1900):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                t = mx.arange(rows)
                pos = mx.stack((t // 880, (t // 40) % 22, t % 40))[:, None, :] + 1297
                with patch.object(apple_dense, "dense_mlp", return_value=None):
                    expected = run(x, pos, False)
                with (patch.object(apple_attention, "_dense_kv", wraps=apple_attention._dense_kv) as kv,
                      patch.object(apple_dense, "_kv", wraps=apple_dense._kv) as pair,
                      patch.object(apple_dense, "_residual_pack", wraps=apple_dense._residual_pack) as pack,
                      patch.object(apple_replay, "_split_gates", wraps=apple_replay._split_gates) as gates):
                    actual = run(x, pos, True)
                self.assertEqual(kv.call_count, 0 if rows <= 1808 else 2)
                self.assertEqual(pair.call_count, 1 if rows <= 1808 else 0)
                pack.assert_called_once()
                gates.assert_not_called()
                for name, got, ref in zip(("hidden", "conv", "state", "K", "V"), actual, expected, strict=True):
                    self.assertEqual(got.dtype, ref.dtype)
                    bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                    self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item(), name)


if __name__ == "__main__":
    unittest.main()
