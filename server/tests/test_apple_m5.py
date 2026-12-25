"""Checks for the production Metal fast paths, independent of the full weights."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class M5Tests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        if not mx.metal.is_available():
            self.skipTest("requires Metal")
        mx.set_default_device(mx.gpu)

    def test_staged_kv_preserves_live_rows_and_clears_spare_capacity(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache
        from sash.apple_backend import _branch_entry

        src = KVCache()
        src.keys = mx.full((1, 4, 512, 16), float("nan"), mx.bfloat16)
        src.values = mx.full((1, 4, 512, 16), float("nan"), mx.bfloat16)
        seed = mx.arange(257 * 4 * 16).reshape(1, 4, 257, 16).astype(mx.bfloat16)
        src.update_and_fetch(seed, -seed)
        for target in (258, 768, 769):
            pending = []
            child = _branch_entry(src, pending, capacity=target)
            mx.eval(pending, child.keys, child.values)
            self.assertEqual(child.offset, 257)
            for got, expected in zip((child.keys, child.values), (seed, -seed), strict=True):
                self.assertEqual(got.shape[2], ((target + src.step - 1) // src.step) * src.step)
                self.assertTrue(mx.array_equal(got[..., :257, :].view(mx.uint16),
                                               expected.view(mx.uint16)).item())
                self.assertTrue(mx.all(got[..., 257:, :] == 0).item())
            child.trim(1)
            child.update_and_fetch(-seed[..., :2, :], seed[..., :2, :])
            mx.eval(child.state)
            self.assertEqual(src.offset, 257)
            self.assertTrue(mx.array_equal(src.state[0], seed).item())
            self.assertTrue(mx.array_equal(src.state[1], -seed).item())
            self.assertTrue(mx.all(mx.isnan(src.values[..., 257:, :])).item())

    def test_packed_convolution_bitwise(self):
        import mlx.core as mx
        import mlx.nn as nn
        if mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 reduction layout")
        from types import SimpleNamespace
        from sash.apple_gdn import cached_qkv, packed_qkv, silu_table

        mx.random.seed(174)
        conv = nn.Conv1d(8192, 8192, 4, bias=False, groups=8192)
        conv.weight = mx.random.normal((8192, 4, 1), dtype=mx.bfloat16)
        lut = silu_table()
        gdn = SimpleNamespace(conv1d=conv, in_proj_qkv=nn.Linear(1, 1, bias=False))
        for length in (128, 771, 895, 1024, 1791):
            previous = mx.random.normal((1, 3, 8192), dtype=mx.bfloat16)
            src = mx.random.normal((1, length, 8192), dtype=mx.bfloat16)
            y = nn.silu(conv(mx.concatenate([previous, src], axis=1)))
            q, k, v = [a.reshape(1, length, -1, 128) for a in mx.split(y, [2048, 4096], axis=-1)]
            reference = (128**-1 * mx.fast.rms_norm(q, None, 1e-6 / 128),
                         128**-0.5 * mx.fast.rms_norm(k, None, 1e-6 / 128), v)
            for actual in (packed_qkv(previous, src, conv.weight, lut), cached_qkv(previous, src, gdn, lut)):
                for value, expected in zip(actual, reference, strict=True):
                    self.assertTrue(mx.array_equal(value.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_all_short_replay_prefixes_bitwise(self):
        from types import SimpleNamespace

        import mlx.core as mx
        import mlx.nn as nn
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_kernel
        from sash.apple_gdn import cached_qkv, silu_table
        from sash.apple_replay import _ShortBlock

        if mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 reduction layout")
        key = mx.random.key(19)

        def rand(*shape):
            nonlocal key
            key, sample = mx.random.split(key)
            return mx.random.normal(shape, key=sample).astype(mx.bfloat16)

        initial = rand(1, 32, 128, 128).astype(mx.float32)
        prev = rand(1, 3, 8192)
        gdn = SimpleNamespace(conv1d=SimpleNamespace(weight=rand(8192, 4, 1)))
        lut = silu_table()
        for length in range(2, 18):
            if length == 10:
                gdn.conv1d.weight = rand(8192, 4, 1)
            rows = rand(1, length, 8192)
            seq = mx.concatenate([prev, rows], axis=1)
            ref = nn.silu(mx.conv1d(seq, gdn.conv1d.weight, groups=8192))
            rq, rk, rv = [x.reshape(1, length, -1, 128) for x in mx.split(ref, [2048, 4096], -1)]
            rq = mx.fast.rms_norm(rq, None, 1e-6 / 128) * (128 ** -0.5) ** 2
            rk = mx.fast.rms_norm(rk, None, 1e-6 / 128) * (128 ** -0.5)
            q, k, v = cached_qkv(prev, rows, gdn, lut)
            checks = [mx.all(x.view(mx.uint16) == y.view(mx.uint16))
                      for x, y in ((q, rq), (k, rk), (v, rv))]
            g = mx.sigmoid(rand(1, length, 32).astype(mx.float32))
            beta = mx.sigmoid(rand(1, length, 32))
            record = _ShortBlock(prev, rows, k, v, g, beta, initial)
            for keep in range(length + 1):
                target = initial
                if keep:
                    _, target = gated_delta_kernel(
                        *(x[:, :keep] for x in (rq, rk, rv, g, beta)), initial)
                entry = [None, None]
                record.restore(entry, keep)
                checks.extend((mx.all(entry[0].view(mx.uint16) == seq[:, keep:keep + 3].view(mx.uint16)),
                               mx.all(entry[1].view(mx.uint32) == target.view(mx.uint32))))
            mx.eval(checks)
            self.assertTrue(all(x.item() for x in checks), f"Mismatch at length {length}")

    def test_residual_norm_bitwise(self):
        import mlx.core as mx
        import mlx.nn as nn
        if mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 reduction layout")
        from sash.apple_residual import residual_norm

        mx.random.seed(101)
        norm = nn.RMSNorm(4096, eps=1e-6)
        norm.weight = mx.random.normal((4096,), dtype=mx.bfloat16)
        for length in (128, 774, 1024):
            x = mx.random.normal((1, length, 4096), dtype=mx.bfloat16)
            y = mx.random.normal(x.shape, dtype=mx.bfloat16)
            for delta in (y, -x):
                h = x + delta
                actual = residual_norm(x, delta, norm)
                for value, expected in zip(actual, (h, norm(h)), strict=True):
                    self.assertTrue(mx.array_equal(value.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_gated_norm_bitwise(self):
        import mlx.core as mx
        if mx.device_info().get("architecture") != "applegpu_g17s":
            self.skipTest("requires the M5 reduction layout")
        from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated
        from sash.apple_gdn import gated_norm

        mx.random.seed(619)
        norm = Qwen3_5RMSNormGated(128, eps=1e-6)
        norm.weight = mx.random.normal((128,), dtype=mx.bfloat16)
        for length in (128, 774, 1024):
            shape = (1, length, 32, 128)
            x = mx.random.normal(shape, dtype=mx.bfloat16)
            if length == 128:
                bits = mx.arange(65536).astype(mx.uint16).view(mx.bfloat16)
                z = mx.tile(bits, 8).reshape(shape)
            else:
                z = mx.random.normal(shape, dtype=mx.bfloat16)
            actual = gated_norm(x, z, norm.weight)
            expected = norm(x, z)
            self.assertTrue(mx.array_equal(actual.view(mx.uint16), expected.view(mx.uint16)).item())

    def test_rotary_padding_bitwise(self):
        import mlx.core as mx
        from mlx_vlm.models.qwen3_vl.vision import apply_rotary_pos_emb_vision
        from sash.apple_vision import make_kernel
        n = 3520
        mx.random.seed(42)
        x = mx.random.normal((n, 3456), dtype=mx.bfloat16)
        rope = mx.random.uniform(shape=(n, 36), low=0, high=80)
        q, k, v = mx.split(x.reshape(n, 3, 16, 72).transpose(1, 0, 2, 3), 3)
        q, k = [apply_rotary_pos_emb_vision(y[None], rope)[0] for y in [q, k]]
        out = make_kernel()(inputs=[x, mx.cos(rope), mx.sin(rope)],
                            template=[("T", x.dtype), ("N", n)], grid=(n * 640, 1, 1),
                            threadgroup=(256, 1, 1), output_shapes=[(1, 16, n, 80)] * 3,
                            output_dtypes=[x.dtype] * 3)
        for result, expected in zip(out, (q, k, v), strict=True):
            self.assertTrue(mx.array_equal(result[..., :72], expected.transpose(0, 2, 1, 3)).item())
            self.assertTrue(mx.all(result[..., 72:] == 0).item())

    def test_preprocess_bitwise(self):
        import mlx.core as mx
        import numpy as np
        from PIL import Image
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLImageProcessor
        from sash.apple_vision import PatchPixels
        rng = np.random.default_rng(1)
        p = Qwen3VLImageProcessor(min_pixels=1024, max_pixels=16777216)
        p.image_mean = [0.1, 0.3, 0.6]
        p.image_std = [0.2, 0.4, 0.8]
        pack = PatchPixels(p, mx.bfloat16)
        for h, w in ((720, 1280), (540, 960), (360, 640), (64, 32), (33, 195)):
            im = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
            old = p(images=[im], return_tensors="np")
            patches, grid = pack(im)
            self.assertEqual(list(grid), old["image_grid_thw"][0].tolist())
            ref = mx.array(old["pixel_values"]).astype(mx.bfloat16)
            self.assertTrue(mx.array_equal(patches, ref).item())
        self.assertIsNone(pack(im.convert("L")))

    def test_replay_rejected_cache(self):
        from tests.test_apple_speculative import RejectedDraftTests
        from sash import apple_replay
        from sash.apple_backend import AppleBackend
        from unittest.mock import patch
        with patch.object(AppleBackend, "_replay", apple_replay, create=True):
            RejectedDraftTests().test_wrong_drafts_roll_back_to_the_plain_result()


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class RepeatedFrameTests(unittest.TestCase):
    def test_static_scores_still_sample_and_verify_each_turn(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from PIL import Image
        from sash import apple_backend, apple_replay
        from tests.test_apple_backend import _tiny_components

        model, processor = _tiny_components()
        image = Image.new("RGB", (64, 32), "red")

        def make_backend(memo):
            b = apple_backend.AppleBackend.__new__(apple_backend.AppleBackend)
            b._setup(model, processor, 2, 0, 0, 2048, draft_tokens=16,
                     sampling=apple_backend.sampling_settings(action_temperature=0, seed=42))
            # Exercise the cache protocol with the tiny model's ordinary replay.
            b._replay = SimpleNamespace(_supported=lambda *_: memo, verify=apple_replay.verify,
                                        rollback=apple_replay.rollback)
            return b

        direct, memo = make_backend(False), make_backend(True)

        def compare():
            self.assertEqual(direct.generate("x", image, 32), memo.generate("x", image, 32))
            self.assertEqual(direct._rng.bit_generator.state, memo._rng.bit_generator.state)
            self.assertEqual(direct.last_draft_stats, memo.last_draft_stats)
            for a, b in zip(direct._turn_prefix.cache, memo._turn_prefix.cache, strict=True):
                for x, y in zip(a.state, b.state, strict=True):
                    self.assertTrue(memo.mx.array_equal(x, y).item())

        for _ in range(4):
            compare()
        with (patch.object(memo, "_compact_logits", wraps=memo._compact_logits) as project,
              patch.object(memo, "_draft", wraps=memo._draft) as draft,
              patch.object(apple_backend, "_verify_draft", wraps=apple_backend._verify_draft) as verify):
            compare()
            self.assertEqual(project.call_count, 0)
            self.assertEqual(draft.call_count, 1)
            self.assertEqual(verify.call_count, 4)  # Both backends verify marker and first proposal.
            direct.draft_tokens = memo.draft_tokens = 2
            compare()
            self.assertGreater(project.call_count, 0)
        memo.reset()
        self.assertIsNone(memo._static)

    def test_static_prefill_reuses_context_but_decodes_each_action(self):
        from unittest.mock import patch
        from PIL import Image
        from sash.apple_backend import AppleBackend, sampling_settings
        from tests.test_apple_backend import _tiny_components

        model, processor = _tiny_components()
        backend = AppleBackend.__new__(AppleBackend)
        backend._setup(model, processor, 2, 0, 0, 2048, draft_tokens=16,
                       sampling=sampling_settings(action_temperature=0, seed=42))
        image = Image.new("RGB", (64, 32), "red")

        def turn(prompt):
            reply = backend.generate(prompt, image.copy(), 32)
            return reply, backend.last_metrics["reused_prefill"]

        def warm(prompt):
            with patch.object(backend, "_decode", wraps=backend._decode) as decode:
                turns = [turn(prompt) for _ in range(4)]
            self.assertEqual(decode.call_count, len(turns))
            self.assertEqual(len({reply for reply, _ in turns}), 1)
            self.assertFalse(turns[0][1])
            self.assertTrue(turns[-1][1])

        warm("x")
        image.putpixel((63, 31), (254, 0, 0))
        warm("x")
        warm("xx")
        backend.reset()
        self.assertFalse(turn("xx")[1])


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class ImagePositionTests(unittest.TestCase):
    def test_mixed_grids_and_invalid_placeholders(self):
        from types import SimpleNamespace

        import mlx.core as mx
        import numpy as np

        from sash import special_tokens as st
        from sash.apple_backend import _image_positions
        from tests.test_apple_backend import _tiny_components

        model, _ = _tiny_components()
        lm = model.language_model
        grids = [(1, 4, 10), (1, 8, 2), (1, 44, 80)]
        images = [SimpleNamespace(grid=grid) for grid in grids]
        tokens = [2, 3]
        for _, height, width in grids:
            tokens.append(st.VISION_START_ID)
            tokens.extend([st.IMAGE_PAD_ID] * (height * width // 4))
            tokens.extend([st.VISION_END_ID, 2])
        expected, delta = lm.get_rope_index(mx.array([tokens]), mx.array(grids))
        positions, following = _image_positions(mx.array(tokens), images, lm.config)
        np.testing.assert_array_equal(positions, np.asarray(expected))
        self.assertEqual(following, len(tokens) + delta.item())

        for malformed in (tokens[3:], tokens[:-3], tokens + [st.IMAGE_PAD_ID],
                          tokens[:4] + [2] + tokens[5:]):
            self.assertIsNone(_image_positions(malformed, images, lm.config))
