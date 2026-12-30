"""Regression checks for two-frame and initial prompt prefill."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sash.apple_backend import AppleBackend


class SlideScheduleTests(unittest.TestCase):
    def test_only_fresh_supported_system_prompts_merge(self):
        b = AppleBackend.__new__(AppleBackend)
        b.mx = SimpleNamespace(int32=np.int32, bfloat16=np.float16, default_device=lambda: "gpu", gpu="gpu",
                               contiguous=np.ascontiguousarray, async_eval=Mock(), eval=Mock())

        def schedule(n, layout="bf16", *, hidden=False, supported=True, chunk=1024,
                     empty=True, dtype=np.float16, axes=3, token_type=np.int32):
            b._slide_layout, b.prefill_chunk = layout, chunk
            b._replay = SimpleNamespace(_supported=lambda *args: supported,
                                        prefill=Mock(return_value=np.empty((1, 1, 1))))

            def embed(ids):
                return np.broadcast_to(dtype(0), (1, ids.shape[1], 4096))

            b.lm = SimpleNamespace(model=SimpleNamespace(embed_tokens=embed))
            cache = [SimpleNamespace(state=[], empty=lambda: True) for _ in range(32)]
            cache[-1].empty = lambda: empty
            # The prompt has trailing image placeholders outside the system prefix.
            ids = np.arange(n + 9, dtype=token_type)[None]
            positions = np.broadcast_to(ids.astype(np.int32), (axes, 1, n + 9))
            b._prefill(ids, None, positions, cache, 0, n, need_hidden=hidden)
            return [(call.args[1].shape[1], call.kwargs["merged_layout"])
                    for call in b._replay.prefill.call_args_list]

        for layout in ("bf16", "affine8"):
            for rows in (1280, 1297, 1328, 1366, 1431, 1479, 1535):
                self.assertEqual(schedule(rows, layout), [(rows, layout)])
        for rows in (1279, 1536, 1792):
            self.assertEqual(schedule(rows), [(1024, None), (rows - 1024, None)])
        for kwargs in (dict(layout=None), dict(hidden=True), dict(supported=False),
                       dict(empty=False), dict(dtype=np.float32), dict(axes=1), dict(token_type=np.int64)):
            self.assertEqual(schedule(1297, **kwargs), [(1024, None), (273, None)])
        self.assertEqual(schedule(1297, chunk=2048), [(1297, None)])
        self.assertEqual(schedule(1328, chunk=512), [(512, None), (512, None), (304, None)])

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

    def test_joint_qkv_matches_separate_causal_prefill(self):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.cache import KVCache
        from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention
        from sash import apple_attention, apple_dense, apple_sdpa

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        mx.random.seed(518)
        attn = Qwen3_5Attention(SimpleNamespace(
            hidden_size=4096, head_dim=256, num_attention_heads=16, num_key_value_heads=4,
            attention_bias=False, rms_norm_eps=1e-6, max_position_embeddings=262144,
            rope_parameters=dict(partial_rotary_factor=0.25, rope_theta=10_000_000, mrope_section=[11, 11, 10])))
        attn.set_dtype(mx.bfloat16)
        for norm in (attn.q_norm, attn.k_norm):
            norm.weight = mx.random.normal((256,), dtype=mx.bfloat16)
        attn.eval()
        mx.eval(attn.parameters())
        self.assertTrue(apple_attention.supports_qk(attn))

        norm = nn.RMSNorm(4096, eps=1e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        layer = SimpleNamespace(is_linear=False, input_layernorm=norm, self_attn=attn)

        def run(joint, *, panels=False, compact=False):
            cache = KVCache()
            if offset:
                cache.state = prefix
                cache.prefix_cache_reserve(3328)
            with (patch.object(apple_attention, "_query_panels", panels),
                  patch.object(apple_attention, "_compact_gates", compact),
                  patch.object(apple_attention, "_joint", wraps=apple_attention._joint) as fused,
                  patch.object(apple_attention, "_joint_mixed", wraps=apple_attention._joint_mixed) as mixed,
                  patch.object(apple_dense, "_kv", wraps=apple_dense._kv) as separate,
                  patch.object(apple_sdpa, "attention", wraps=apple_sdpa.attention) as sdpa):
                out = apple_attention.attention(attn, x, cache, pos, "causal", packed=panel, joint=joint)
            use_joint = joint and 895 <= n <= 912
            self.assertEqual(mixed.call_count, int(use_joint and panels and n <= 896))
            self.assertEqual(fused.call_count, int(use_joint and (not panels or n > 896)))
            self.assertEqual(separate.call_count, int(n <= 912 and not use_joint))
            self.assertEqual(cache.offset, offset + n)
            sdpa.assert_called_once()
            q, k, v = sdpa.call_args.args
            qg = sdpa.call_args.kwargs["qg"]
            short = use_joint and panels and compact and n <= 896
            self.assertEqual(qg.shape, (1, n, 16, 256) if short else (1, n, 8192))
            return qg, q, k, v, out

        for n, offset in ((894, 2193), (895, 0), (896, 0), (895, 2193), (896, 1152),
                          (896, 2199), (897, 2199), (902, 1297), (912, 1297), (913, 1297)):
            with self.subTest(rows=n, prefix=offset):
                prefix = tuple(mx.random.normal((1, 4, offset, 256), dtype=mx.bfloat16)
                               for _ in range(2)) if offset else None
                step = 2 if n == 895 or (n, offset) == (896, 1152) else 1
                x = mx.random.normal((1, n * step, 4096), dtype=mx.bfloat16)[:, ::step]
                # Reuse the normalized panel on the cached path, pack inside attention otherwise.
                x, panel = apple_dense.dense_input(layer, x) if offset else (x, None)
                t = mx.arange(n)
                pos = mx.stack((t // 880, (t // 40) % 22, t % 40))[:, None, :] + offset
                if step == 2:
                    pos = mx.repeat(pos, 2, axis=-1)[..., ::2]
                # The independent final-layer path leaves Q outside the KV cache graph.
                expected = run(False)
                modes = ((False, False), (True, False), (True, True)) if n in (895, 896) else ((True, True),)
                for panels, compact in modes:
                    with self.subTest(panels=panels, compact=compact):
                        actual = run(True, panels=panels, compact=compact)
                        reference = expected
                        if compact and n in (895, 896):
                            gate = expected[0].reshape(1, n, 16, 512)[..., 256:]
                            reference = (gate, *expected[1:])
                        labels = ("Q/G", "Q", "cached K", "cached V", "output")
                        for name, got, ref in zip(labels, actual, reference, strict=True):
                            self.assertEqual(got.shape, ref.shape, name)
                            self.assertEqual(got.dtype, mx.bfloat16, name)
                            self.assertEqual(ref.dtype, got.dtype, name)
                            self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), name)

    def test_affine_system_preserves_short_attention_and_kv_reductions(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache
        from mlx_vlm.models.qwen3_5.language import Qwen3_5Attention
        from sash import apple_attention, apple_sdpa

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        mx.random.seed(428)
        attn = Qwen3_5Attention(SimpleNamespace(
            hidden_size=4096, head_dim=256, num_attention_heads=16, num_key_value_heads=4,
            attention_bias=False, rms_norm_eps=1e-6, max_position_embeddings=262144,
            rope_parameters=dict(partial_rotary_factor=0.25, rope_theta=10_000_000, mrope_section=[11, 11, 10])))
        attn.set_dtype(mx.bfloat16)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(attn, name, getattr(attn, name).to_quantized(group_size=64, bits=8))
        attn.eval()
        mx.eval(attn.parameters())

        def run(x, pos, merged):
            cache = KVCache()
            rows = x.shape[1]
            spans = [(0, rows)] if merged else [(0, 1024), (1024, rows)]
            parts = []
            for start, end in spans:
                value = x[:, start:end]
                parts.append(apple_attention.attention(
                    attn, value, cache, mx.contiguous(pos[..., start:end]), "causal",
                    residual=value, split_system=merged))
            self.assertEqual(cache.offset, rows)
            return mx.concatenate(parts, axis=1), *cache.state

        for rows in (1280, 1297, 1366, 1479, 1535):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                pos = mx.broadcast_to(mx.arange(rows), (3, 1, rows))
                expected = run(x, pos, False)
                actual = run(x, pos, True)
                for name, got, ref in zip(("output", "K", "V"), actual, expected, strict=True):
                    self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item(), name)

    def _dense_fixture(self):
        import mlx.core as mx
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
        from sash import apple_attention, apple_sdpa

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
        return model, prev

    def test_preparation_hidden_and_cache_bits(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from sash import apple_attention, apple_dense, apple_gdn, apple_replay, apple_sdpa

        model, prev = self._dense_fixture()
        # Keep attention off the final layer and feed its output to fresh recurrent state.
        model.execution_layers.append(model.execution_layers[0])
        rng = np.random.default_rng(614)

        def run():
            cache = [ArraysCache(2), KVCache(), ArraysCache(2)]
            cache[0][0], cache[0][1] = prev
            cache[1].state = prefix
            cache[1].prefix_cache_reserve(3328)
            hidden = apple_replay._forward(model, x, pos, cache, lut=apple_gdn.silu_table())
            self.assertEqual(cache[1].offset, offset + rows)
            return hidden, *cache[0].state, *cache[1].state, *cache[2].state

        # With the same 895 new rows, one more prefix token selects long attention.
        for rows, offset in ((895, 1152), (895, 1153), (895, 2193), (896, 1152),
                             (897, 1152), (902, 1297), (912, 2199), (913, 2199)):
            with self.subTest(rows=rows, prefix=offset):
                prefix = tuple(mx.random.normal((1, 4, offset, 256), dtype=mx.bfloat16) for _ in range(2))
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                # Independent strided rotary axes exercise positions unrelated to the cache offset.
                pos = mx.array(rng.integers(0, 8192, (3, 1, 2 * rows), dtype=np.int32))[..., ::2]
                with (patch.object(apple_dense, "dense_input", lambda layer, h: (layer.input_layernorm(h), None)),
                      patch.object(apple_dense, "dense_qkv", return_value=None)):
                    expected = run()
                    mx.eval(*expected)
                modes = ((False, False), (True, False), (True, True)) if rows in (895, 896) else ((True, True),)
                for panels, compact in modes:
                    with self.subTest(panels=panels, compact=compact):
                        with (patch.object(apple_attention, "_query_panels", panels),
                              patch.object(apple_attention, "_compact_gates", compact),
                              patch.object(apple_gdn, "split_update", wraps=apple_gdn.split_update) as split,
                              patch.object(apple_attention, "_joint", wraps=apple_attention._joint) as joint,
                              patch.object(apple_attention, "_joint_mixed", wraps=apple_attention._joint_mixed) as mixed,
                              patch.object(apple_sdpa, "_long", wraps=apple_sdpa._long) as sdpa):
                            actual = run()
                        eligible = rows <= 912
                        self.assertEqual(split.call_count, 2 if eligible else 0)
                        self.assertEqual(mixed.call_count, int(eligible and panels and rows <= 896))
                        self.assertEqual(joint.call_count, int(eligible and (not panels or rows > 896)))
                        if rows + offset >= 2048:
                            sdpa.assert_called_once()
                            self.assertEqual(sdpa.call_args.args[3], rows + offset)
                            self.assertEqual(sdpa.call_args.kwargs["panel"], eligible)
                        else:
                            sdpa.assert_not_called()
                        labels = ("hidden", "conv", "state", "K", "V", "next conv", "next state")
                        for name, got, ref in zip(labels, actual, expected, strict=True):
                            self.assertEqual(got.shape, ref.shape, name)
                            self.assertEqual(got.dtype, ref.dtype, name)
                            bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                            self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item(), name)

    def test_merged_hidden_and_cache_bits(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from sash import apple_attention, apple_dense, apple_replay
        from sash.apple_gdn import silu_table

        model, prev = self._dense_fixture()
        prefix = tuple(mx.random.normal((1, 4, 1297, 256), dtype=mx.bfloat16) for _ in range(2))

        def run(x, pos, merged):
            cache = [ArraysCache(2), KVCache()]
            offset = 0 if x.shape[1] < 1536 else 1297
            if offset:
                cache[0][0], cache[0][1] = prev
                cache[1].state = prefix
                cache[1].prefix_cache_reserve(3328)
            spans = [(0, x.shape[1])] if merged else [(0, 1024), (1024, x.shape[1])]
            outputs = [apple_replay._forward(
                model, x[:, left:right], mx.contiguous(pos[..., left:right]), cache,
                lut=silu_table(), merged_layout="bf16" if merged else None) for left, right in spans]
            self.assertEqual(cache[1].offset, offset + x.shape[1])
            return mx.concatenate(outputs, axis=1), *cache[0].state, *cache[1].state

        for rows in (1280, 1297, 1328, 1366, 1431, 1479, 1535, 1776, 1791, 1792, 1797, 1798, 1900):
            with self.subTest(rows=rows):
                x = mx.random.normal((1, rows, 4096), dtype=mx.bfloat16)
                t = mx.arange(rows)
                if rows < 1536:
                    pos = mx.stack((t, t, t))[:, None, :]
                else:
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
