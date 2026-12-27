"""Bitwise checks for the first-layer projection cache on two-image prefill."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class FirstProjectionTests(unittest.TestCase):
    def test_repeated_observation_tracks_latest_projections(self):
        from PIL import Image
        from sash.apple_backend import AppleBackend, _Observation

        frame = Image.new("RGB", (8, 8))
        features = SimpleNamespace(shape=(880, 4096))
        latest = object()
        backend = AppleBackend.__new__(AppleBackend)
        backend.mx, backend.max_len, backend._serial = None, 8192, 1
        backend._last_rgb = frame.size, frame.tobytes()
        backend._last_image = _Observation(1, features, (1, 44, 80), latest)
        for serial in (2, 3):
            observation = backend._observe(frame, 512)
            self.assertIs(backend._last_image, observation)
            self.assertEqual(observation.serial, serial)
            self.assertIs(observation.features, features)
            self.assertIs(observation.projected, latest)
            latest = observation.projected = object()

    def test_retained_rows_and_fallbacks(self):
        self._check_retained_rows(False)

    def test_affine_retained_rows_and_fallbacks(self):
        self._check_retained_rows(True)

    def _check_retained_rows(self, affine):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.cache import ArraysCache
        from mlx_vlm.models.qwen3_5.language import Qwen3_5DecoderLayer
        from sash import apple_affine, apple_gdn, apple_replay

        if (mx.default_device() != mx.gpu or not mx.metal.is_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"
                or not mx.metal.is_nax_available()):
            self.skipTest("requires the M5 matrix layout")
        mx.random.seed(755)
        config = SimpleNamespace(
            hidden_size=4096, intermediate_size=32, full_attention_interval=4,
            linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128,
            linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6)
        layer = Qwen3_5DecoderLayer(config, 0)
        layer.set_dtype(mx.bfloat16)
        if affine:
            gdn = layer.linear_attn
            for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                proj = nn.QuantizedLinear.from_linear(getattr(gdn, name), group_size=64, bits=8)
                setattr(gdn, name, proj)
        layer.eval()
        mx.eval(layer.parameters())
        lut = apple_gdn.silu_table()

        def rows(length):
            return mx.random.normal((1, length, 4096), dtype=mx.bfloat16)

        def frame():
            return SimpleNamespace(projected=None, features=rows(880)[0])

        def run(x, state, image=None):
            cache = ArraysCache(2)
            cache[0], cache[1] = state
            inputs = layer.input_layernorm(x) if image is None else image.begin(layer, x)
            out = apple_replay._linear_attention(
                layer, inputs, cache, None, 0, lut, affine and x.shape[1] > 1024, image=image,
                residual=x if affine else None)
            return inputs, out, cache[0], cache[1]

        def check(x, request, hit):
            # A fresh state makes accidental convolution or recurrence reuse visible.
            state = (mx.random.normal((1, 3, 8192), dtype=mx.bfloat16),
                     mx.random.normal((1, 32, 128, 128)))
            expected = run(x, state)
            if affine:
                with (patch.object(apple_affine, "first_qkv", wraps=apple_affine.first_qkv) as first,
                      patch.object(apple_replay, "_split_gates", wraps=apple_replay._split_gates) as split):
                    actual = run(x, state, request)
                self.assertEqual(first.call_args.args[1].shape[1], x.shape[1] - (880 if hit else 0))
                self.assertEqual(split.call_count, int(x.shape[1] > 1024))
            else:
                with (patch.object(apple_gdn, "paired_z", wraps=apple_gdn.paired_z) as paired,
                      patch.object(apple_gdn, "split_update", wraps=apple_gdn.split_update) as split):
                    actual = run(x, state, request)
                fresh = not hit and request.current is not None and (
                    881 <= x.shape[1] <= 912 or 1776 <= x.shape[1] <= 1808)
                self.assertEqual(split.call_count, int(fresh))
                if fresh:
                    paired.assert_not_called()
                else:
                    self.assertEqual(paired.call_args.kwargs.get("z_start", 0), 880 if hit else 0)
                if request.current is not None:
                    # Check the retained rows themselves, including a fresh suffix on a direct hit.
                    features, weights, values = request.current.projected
                    self.assertIs(features, request.current.features)
                    self.assertIs(weights, request.weights)
                    target = expected[0][:, request.offset:request.offset + 880]
                    qkv = layer.linear_attn.in_proj_qkv(target)
                    z = layer.linear_attn.in_proj_z(target).reshape(1, 880, 32, 128)
                    if fresh:
                        q0, q1, k0, k1, v0, v1 = mx.split(qkv, [1024, 2048, 3072, 4096, 6144], -1)
                        reference = target, mx.concatenate((q0, k0, v0), -1), mx.concatenate((q1, k1, v1), -1), z
                    else:
                        reference = target, qkv, z
                    for got, ref in zip(values, reference, strict=True):
                        self.assertEqual(got.shape, ref.shape)
                        self.assertEqual(got.dtype, ref.dtype)
                        self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())
            self.assertEqual(request.previous is not None, hit)
            for name, got, ref in zip(("inputs", "output", "conv", "state"), actual, expected, strict=True):
                self.assertEqual(got.dtype, ref.dtype)
                self.assertEqual(got.shape, ref.shape)
                bits = mx.uint32 if ref.dtype == mx.float32 else mx.uint16
                self.assertTrue(mx.array_equal(got.view(bits), ref.view(bits)).item(), name)

        left = frame()
        for offset in ((9,) if affine else (9, 10)):
            initial = mx.concatenate((rows(offset), left.features[None], rows(6)), axis=1)
            check(initial, apple_replay.ImageRows(None, left, offset), False)
            if not affine:
                model = SimpleNamespace(execution_layers=[layer])
                plan = apple_replay.plan_image(model, initial, left, offset)
                self.assertIsNotNone(plan)
                self.assertIsNotNone(plan.normalized)
                mx.async_eval(*plan.front)
                with patch("sash.apple_dense.dense_gdn_qkv", side_effect=AssertionError):
                    check(initial, plan, False)
                self.assertIsNone(plan.front)
                self.assertIsNone(plan.panel)
                self.assertIsNone(plan.normalized)
                # A second call must read the new activation, even with the same layout.
                changed = mx.concatenate((rows(offset), left.features[None], rows(6)), axis=1)
                check(changed, plan, False)
        self.assertIsNotNone(left.projected)
        if not affine:
            with self.assertRaisesRegex(ValueError, "retained image prefix"):
                apple_gdn.split_update(layer.linear_attn, initial, mx.zeros((14, 256, 4, 32, 8), dtype=mx.bfloat16),
                                       None, None, lut, image=SimpleNamespace(previous=left.projected[2]))
            for total in (897, 912, 913, 1793, 1808):
                with self.subTest(cold=total):
                    right = frame()
                    offset = total - 886
                    x = mx.concatenate((rows(offset), right.features[None], rows(6)), axis=1)
                    check(x, apple_replay.ImageRows(None, right, offset), False)
                    check(mx.concatenate((right.features[None], rows(16)), axis=1),
                          apple_replay.ImageRows(right), True)
            features, weights, values = left.projected
            x = mx.concatenate((left.features[None], rows(16)), axis=1)
            for i in range(len(values)):
                bad = features, weights, (*values[:i], values[i][:, :-1], *values[i + 1:])
                with self.subTest(split_slot=i), patch.object(left, "projected", bad):
                    check(x, apple_replay.ImageRows(left), False)
        sizes = (*range(895, 911), *range(1791, 1811)) if affine else (
            881, 882, 883, 886, 896, 902, 1024, 1791, 1798, 1776, 1900, 896)
        for total in sizes:
            with self.subTest(total=total):
                if total <= 1024:
                    x = mx.concatenate((left.features[None], rows(total - 880)), axis=1)
                    check(x, apple_replay.ImageRows(left), True)
                else:
                    right = frame()
                    x = mx.concatenate((left.features[None], rows(total - 1766),
                                        right.features[None], rows(6)), axis=1)
                    check(x, apple_replay.ImageRows(left, right, total - 886), True)
                    self.assertIsNotNone(right.projected)
                    left = right

        x = mx.concatenate((left.features[None], rows(16)), axis=1)
        features, weights, values = left.projected
        for bad in ((), (features, None, values), (features, weights, values[:2])):
            with self.subTest(incomplete=len(bad)), patch.object(left, "projected", bad):
                check(x, apple_replay.ImageRows(left), False)
        for i, value in enumerate(values):
            for invalid in (value[:, :-1], value.astype(mx.float16)):
                bad = features, weights, (*values[:i], invalid, *values[i + 1:])
                with self.subTest(slot=i, dtype=invalid.dtype), patch.object(left, "projected", bad):
                    check(x, apple_replay.ImageRows(left), False)
        if affine:
            for proj in (gdn.in_proj_qkv, gdn.in_proj_z):
                for key in ("scales", "biases"):
                    with self.subTest(proj=proj, key=key), patch.object(proj, key, mx.array(getattr(proj, key))):
                        check(x, apple_replay.ImageRows(left), False)
        for obj, key in ((left, "features"), (layer.input_layernorm, "weight"),
                         (layer.linear_attn.in_proj_z, "weight"), (layer.linear_attn.in_proj_qkv, "weight")):
            with self.subTest(key=key), patch.object(obj, key, mx.array(getattr(obj, key))):
                check(x, apple_replay.ImageRows(left), False)
        # An unsupported call must neither consume nor populate projections.
        def decline(h, start=0):
            image = apple_replay.ImageRows(left, frame(), start)
            got = image.begin(layer, h)
            self.assertIsNone(image.previous)
            self.assertIsNone(image.current)
            self.assertTrue(mx.array_equal(got, layer.input_layernorm(h)).item())

        for count in (880, 1025, 1775, 1901):
            with self.subTest(count=count):
                decline(rows(count))
        if affine:
            for count in (894, 911, 1790, 1811):
                decline(rows(count))
        decline(x, -1)
        decline(x, 17)
        decline(x.astype(mx.float32))
        with patch.object(layer.input_layernorm, "eps", 1e-5):
            decline(x)
        with patch.object(layer.input_layernorm, "weight", layer.input_layernorm.weight.astype(mx.float32)):
            decline(x)
        layer.train()
        try:
            decline(x)
        finally:
            layer.eval()
        # Empty or invalid suffixes must never reach a Metal kernel.
        for start in (-1, 879, 880, 881):
            q = mx.zeros((1, 880, 16, 128), dtype=mx.bfloat16)
            with self.assertRaises(ValueError):
                apple_gdn.paired_z(layer.linear_attn, x, q, q, None, None, None, None, z_start=start)
        left.projected = None
        check(x, apple_replay.ImageRows(left), False)
