"""Completion, sampler and cache parity for marker and verifier prediction."""
from collections import deque
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from sash import special_tokens as st
from sash.apple_backend import AppleBackend, sampling_settings


class PredictionPolicyTests(unittest.TestCase):
    def test_only_complete_supported_actions(self):
        b = AppleBackend.__new__(AppleBackend)
        b._slide_layout, b._replay = "bf16", object()
        b._joint_weights_supported = True
        b.history, b.prefill_chunk = SimpleNamespace(history_frames=2), 1024
        b.draft_tokens, b.sampling = 16, sampling_settings()
        b._recent_replies = deque()
        self.assertIsNone(b._predict_first_block(512))
        for n in range(8, 21):
            reply = [st.ACTION_START_ID, *range(n - 1), st.ACTION_END_ID]
            b._recent_replies = deque([reply])
            expected = reply[1:18] if n >= 9 else None
            self.assertEqual(b._predict_first_block(512), expected)
            with patch.object(b, "draft_tokens", 12):
                self.assertEqual(b._predict_first_block(512), reply[1:14] if n >= 9 else None)
            for incomplete in (reply[:-1], reply[1:]):
                with patch.object(b, "_recent_replies", deque([incomplete])):
                    self.assertIsNone(b._predict_first_block(512))
            b._recent_replies.append(reply.copy())
            self.assertEqual(b._predict_first_block(512), reply[1:18] if n >= 9 else None)
            self.assertIsNone(b._predict_first_block(len(reply)))
            with patch.object(b, "_slide_layout", "affine8"):
                self.assertEqual(b._predict_first_block(512), expected)
                with patch.object(b, "_recent_replies", deque([reply])):
                    self.assertEqual(b._predict_first_block(512), expected if n <= 15 else None)
            for attr, value in (("_slide_layout", None), ("prefill_chunk", 512),
                                ("_replay", None), ("draft_tokens", 0), ("_joint_weights_supported", False)):
                with patch.object(b, attr, value):
                    self.assertIsNone(b._predict_first_block(512))
            with patch.dict(b.sampling, action_temperature=1.1):
                self.assertIsNone(b._predict_first_block(512))
            with patch.dict(b.sampling, action_top_p=1.0):
                self.assertIsNone(b._predict_first_block(512))
            b._recent_replies[-1][1] += 1
            with patch.object(b, "_slide_layout", "affine8"):
                value = b._recent_replies[-1][1:] if 9 <= n <= 15 else None
                self.assertEqual(b._predict_first_block(512), value)
            expected = b._recent_replies[-1][1:18] if n >= 9 else None
            self.assertEqual(b._predict_first_block(512), expected)


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class JointVerifierTests(unittest.TestCase):
    def test_exact_match_only_and_same_sampler_state(self):
        # A deterministic grammar isolates the transfer decision. Seeded
        # sampling still consumes the marker and each draft acceptance draw.
        import mlx.core as mx

        b = AppleBackend.__new__(AppleBackend)
        b.mx, b.sampling = mx, sampling_settings()
        b._replay = SimpleNamespace(rollback=Mock())
        for n in range(9, 18):
            block = [*range(n - 1), st.ACTION_END_ID]
            b.grammar = SimpleNamespace(token_ids=block, next_state=lambda state, token: state + 1)
            b._costs_host = np.zeros((n + 1, n), dtype=np.int32)
            b._column = {token: i for i, token in enumerate(block)}
            b._draft = lambda *args: block[1:]
            logits = np.full((n + 1, n), -np.inf, dtype=np.float32)
            np.fill_diagonal(logits, 0)
            b._compact_logits = lambda hidden: mx.array(logits[:1])
            outcomes = []
            for mode in ("baseline", "miss", "match"):
                cache = [SimpleNamespace(state=[], label="marker")]
                result = [SimpleNamespace(state=[], label="actual")]
                b._rng = np.random.default_rng(127)
                b._replay.rollback.reset_mock()

                def score(*args):
                    cache[:] = result
                    return logits[1:], "ordinary"

                b._score_block = Mock(side_effect=score)
                b._finish_block = Mock(return_value=(logits[1:], "transferred"))
                prediction = None
                if mode != "baseline":
                    prediction = SimpleNamespace(block=block if mode == "match" else [*block[:-1], 0],
                                                 cache=result, hidden=None, record="transferred")
                b.lm = SimpleNamespace(model=None)
                with patch("sash.apple_joint.verify_after_marker", return_value=(None, prediction)):
                    tokens = b._decode_action(None, cache, 0, 512, [st.ACTION_START_ID], 0,
                                              predict=prediction.block if prediction else None)
                self.assertEqual(tokens, [st.ACTION_START_ID, *block])
                self.assertEqual(cache[0].label, "actual")
                self.assertEqual(b._score_block.call_count, int(mode != "match"))
                self.assertEqual(b._finish_block.call_count, int(mode == "match"))
                record = "transferred" if mode == "match" else "ordinary"
                b._replay.rollback.assert_called_once_with(cache, record, n - 1)
                outcomes.append((b._rng.bit_generator.state, b.last_draft_stats))
            self.assertEqual(outcomes[0], outcomes[1])
            self.assertEqual(outcomes[0], outcomes[2])

    def test_joint_weights_require_contiguous_rows_and_aligned_vectors(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash.apple_replay import joint_weights_supported

        dense = nn.Linear(128, 8, bias=False)
        dense.set_dtype(mx.bfloat16)
        affine = nn.QuantizedLinear.from_linear(dense, group_size=64, bits=8)
        for proj in (dense, affine):
            mlp = SimpleNamespace(gate_proj=proj, up_proj=proj, down_proj=proj)
            gdn = SimpleNamespace(in_proj_qkv=proj, in_proj_z=proj, out_proj=proj)
            layer = SimpleNamespace(is_linear=True, mlp=mlp, linear_attn=gdn)
            model = SimpleNamespace(execution_layers=[layer])
            self.assertTrue(joint_weights_supported(model))
            for key in proj:
                value = proj[key]
                with self.subTest(key=key, dtype=value.dtype):
                    proj[key] = mx.contiguous(value.T).T
                    self.assertFalse(joint_weights_supported(model))
                    proj[key] = value
            weight = proj.weight
            storage = mx.arange(weight.size + 4, dtype=weight.dtype)
            proj.weight = storage[1:-3].reshape(weight.shape)
            self.assertTrue(memoryview(proj.weight).c_contiguous)
            self.assertFalse(joint_weights_supported(model))
            proj.weight = storage[4:].reshape(weight.shape)
            self.assertTrue(joint_weights_supported(model))

    def test_packed_joint_matches_plain_with_escapes(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash.apple_compact import _supported, prepare
        from sash.apple_joint import _pair

        if mx.default_device() != mx.gpu or not _supported():
            self.skipTest("requires supported M5 attention")
        rng = np.random.default_rng(1403)
        mx.random.seed(4907)
        for n, k in ((1024, 4096), (4096, 12288)):
            base = (107 if k == 12288 else 108) << 7
            words = rng.integers(0, 4096, size=(n, k), dtype=np.uint16)
            words = base + (words & 2047) + ((words & 2048) << 4)
            # Natural sentinel, lower and upper escapes, signed zero.
            words[0, :4] = words[0, 128:132] = base + 0x87ff
            words[1, :4] = [base - 1, base + 2048, 0, 0x8000]
            weight = mx.array(words).view(mx.bfloat16)
            proj = nn.Linear(1, 1, bias=False)
            proj.eval()
            proj.weight = weight
            packed = prepare(proj)
            self.assertTrue(mx.all(packed[0][:2, 0] == 0xffffffff).item())
            marker = mx.random.normal((1, 1, k), dtype=mx.bfloat16)
            for length in range(9, 18):
                draft = mx.random.normal((1, length, k), dtype=mx.bfloat16)
                with self.subTest(n=n, k=k, length=length):
                    expected = _pair(proj, marker, draft)
                    actual = _pair(proj, marker, draft, compact=True)
                    for ref, got in zip(expected, actual, strict=True):
                        self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())

    def test_affine_projection_and_fallback(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_draft, apple_joint_affine, apple_sdpa
        from sash.apple_joint import _pair

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        mx.random.seed(418)
        for k, n in ((4096, 1024), (4096, 8192), (4096, 4096), (4096, 12288), (12288, 4096)):
            linear = nn.Linear(k, n, bias=False)
            linear.set_dtype(mx.bfloat16)
            proj = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8, mode="affine")
            proj.eval()
            marker = mx.random.normal((1, 1, k), dtype=mx.bfloat16)
            for length in (8, 9, 12, 15, 16, 17, 18):
                if length == 17 and not apple_draft.supported():
                    continue
                with self.subTest(k=k, n=n, length=length):
                    draft = mx.random.normal((1, length, k), dtype=mx.bfloat16)
                    name = "_long" if length == 17 else "_project"
                    with patch.object(apple_joint_affine, name, wraps=getattr(apple_joint_affine, name)) as kernel:
                        actual = _pair(proj, marker, draft)
                    self.assertEqual(kernel.call_count, int(9 <= length <= 17))
                    for ref, got in zip((proj(marker), proj(draft)), actual, strict=True):
                        self.assertEqual(got.shape, ref.shape)
                        self.assertEqual(got.dtype, ref.dtype)
                        self.assertTrue(mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item())

    def _joint_fixture(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from mlx_vlm.models.qwen3_5.language import Qwen3_5Model
        from sash import apple_sdpa

        if mx.default_device() != mx.gpu or not apple_sdpa._is_supported():
            self.skipTest("requires supported M5 attention")
        mx.random.seed(731)
        cfg = SimpleNamespace(
            hidden_size=4096, intermediate_size=12288, full_attention_interval=2,
            num_hidden_layers=2, vocab_size=18,
            linear_num_value_heads=32, linear_num_key_heads=16, linear_key_head_dim=128,
            linear_value_head_dim=128, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
            num_attention_heads=16, num_key_value_heads=4, head_dim=256, attention_bias=False,
            max_position_embeddings=262144, rope_parameters=dict(
                partial_rotary_factor=0.25, rope_theta=10_000_000, mrope_section=[11, 11, 10]))
        model = Qwen3_5Model(cfg)
        model.set_dtype(mx.bfloat16)
        model.eval()
        mx.eval(model.parameters())
        cache = [ArraysCache(2), KVCache()]
        cache[0][0] = mx.random.normal((1, 3, 8192), dtype=mx.bfloat16)
        cache[0][1] = mx.random.normal((1, 32, 128, 128))
        cache[1].state = tuple(mx.random.normal((1, 4, 2299, 256), dtype=mx.bfloat16) for _ in range(2))

        def equal(x, y):
            self.assertEqual(x.dtype, y.dtype)
            bits = mx.uint32 if x.dtype == mx.float32 else mx.uint16
            self.assertTrue(mx.array_equal(x.view(bits), y.view(bits)).item())

        def same(a, b):
            self.assertEqual(a[1].offset, b[1].offset)
            for x, y in zip(a, b, strict=True):
                for u, v in zip(x.state, y.state, strict=True):
                    equal(u, v)

        return model, cache, equal, same

    def test_predicted_rejection_then_compact_forward(self):
        import mlx.core as mx
        from sash import apple_compact, apple_joint, apple_replay
        from sash.apple_backend import _branch_cache

        if mx.default_device() != mx.gpu or not apple_compact._supported():
            self.skipTest("requires supported M5 Max compact decode")
        model, initial, equal, same = self._joint_fixture()
        # Give the two special tokens distinct rows in the small embedding table.
        start, end = st.ACTION_START_ID, st.ACTION_END_ID
        embed = model.embed_tokens
        model.embed_tokens = lambda ids: embed(mx.where(ids == start, 16, mx.where(ids == end, 17, ids)))
        block = [*range(1, 12), end]
        retry = [9, 10, 11, end]
        b = AppleBackend.__new__(AppleBackend)
        b.mx, b.lm, b._replay = mx, SimpleNamespace(model=model), apple_replay
        b.history, b.prefill_chunk = SimpleNamespace(history_frames=2), 1024
        b._slide_layout, b.draft_tokens, b.sampling = "bf16", 16, sampling_settings(seed=42)
        b._recent_replies = deque([[start, *block]])
        b.grammar = SimpleNamespace(token_ids=block, initial_state=0, thought_state=-1,
                                    next_state=lambda state, token: state + 1)
        b._column = {token: i for i, token in enumerate(block)}
        b._costs_host = np.zeros((32, len(block)), dtype=np.int32)

        def run(compact):
            cache = _branch_cache(mx, initial)
            b._joint_weights_supported = b._compact_decode = compact
            b._rng = np.random.default_rng(b.sampling["seed"])
            outputs = []

            def logits(hidden):
                # The real sampler accepts 2, rejects a 50% chance of 3, then draws
                # 9. The real suffix search now finds the final four rows of block.
                outputs.append(hidden)
                n = hidden.shape[1]
                targets = {1: [1], 12: [2, 3], 4: retry[1:]}[n]
                rows = np.full((1, n, len(block)), -np.inf, dtype=np.float32)
                for i, token in enumerate(targets):
                    rows[0, i, b._column[token]] = 0
                if n == 12:
                    rows[0, 1, b._column[9]] = 0
                return mx.array(rows)

            b._compact_logits = logits
            # The fixture contains one GDN layer and one attention layer.
            with (patch.object(apple_replay, "_supported", return_value=True),
                  patch.object(apple_joint, "verify_after_marker", wraps=apple_joint.verify_after_marker) as joint,
                  patch.object(apple_replay, "compact_forward", wraps=apple_replay.compact_forward) as short,
                  patch.object(apple_replay, "rollback", wraps=apple_replay.rollback) as rollback,
                  patch.object(b, "_score_block", wraps=b._score_block) as score):
                tokens = b._decode(None, cache, 619, 32, action_only=True, force_thought=False)
            self.assertEqual(tokens, [start, 1, 2, *retry])
            self.assertEqual([c.args[0] for c in score.call_args_list], [retry] if compact else [block, retry])
            self.assertEqual([(c.args[1].length, c.args[2]) for c in rollback.call_args_list], [(12, 2), (4, 3)])
            self.assertEqual((joint.call_count, short.call_count), (int(compact), int(compact)))
            if compact:
                self.assertTrue(joint.call_args.kwargs["compact"])
                self.assertEqual(short.call_args.args[1].tolist(), [retry])
            return cache, outputs, b._rng.bit_generator.state, b.last_draft_stats

        ref, expected, *state = run(False)
        result, actual, *updated = run(True)
        self.assertEqual(state, updated)
        for x, y in zip(expected, actual, strict=True):
            equal(x, y)
        same(ref, result)

    def test_followup_requires_both_the_position_and_the_full_block(self):
        import mlx.core as mx
        from sash import apple_backend
        from sash.apple_followup import Child

        sep, repeated, changed, other, end = 1, 2, 3, 4, st.ACTION_END_ID
        vocab = [sep, repeated, changed, other, end]
        b = AppleBackend.__new__(AppleBackend)
        b.mx, b.sampling = mx, sampling_settings()
        b._slide_layout, b._action_sep = "bf16", sep
        b._column = {token: i for i, token in enumerate(vocab)}
        b._costs_host = np.zeros((15, len(vocab)), dtype=np.int32)
        b.grammar = SimpleNamespace(token_ids=vocab, next_state=lambda state, token: state + 1)
        b._replay = SimpleNamespace(rollback=Mock())
        b._finish_block = lambda hidden, cache, record: (hidden, record)

        def rows(*targets):
            values = np.full((len(targets), len(vocab)), -np.inf, dtype=np.float32)
            for i, token in enumerate(targets):
                values[i, b._column[token]] = 0
            return values

        b._compact_logits = lambda hidden: mx.array(rows(sep))

        def draft(tokens, state, left):
            if tokens[-1] == sep:
                return [repeated if len(tokens) == 2 else changed]
            return [end]

        b._draft = draft
        for mode in ("repeat", "wrong position", "wrong block"):
            def score(block, first, cache, replay):
                if block == [sep, repeated]:
                    return rows(repeated, sep), "initial"
                if block == [sep, changed]:
                    # Accept a different parent length or reject and choose another key.
                    choice = {"repeat": repeated, "wrong position": changed, "wrong block": other}[mode]
                    return rows(choice, repeated), "parent"
                return rows(end, end), "ordinary"

            def pair(backend, block, first, cache, prediction):
                self.assertEqual(block, [sep, changed])
                self.assertEqual(prediction, (1, (repeated, end)))
                return (*score(block, first, cache, b._replay),
                        Child(first + 1, prediction[1], [], rows(end, end), "transferred"))

            reference = None
            for enabled in (False, True):
                b._compact_decode = enabled
                b._rng = np.random.default_rng(56)
                b._replay.rollback.reset_mock()
                b._score_block = Mock(side_effect=score)
                with (patch("sash.apple_followup.pair", side_effect=pair) as run,
                      patch.object(apple_backend, "_verify_draft", wraps=apple_backend._verify_draft) as verify):
                    ids = b._decode_action(None, [], 620, 64, [st.ACTION_START_ID], 0)
                self.assertEqual(run.call_count, int(enabled))
                # Lookahead can ask for an extra draft. Compare the blocks that
                # reach the sampler, including the initial marker and bonus flag.
                self.assertEqual(verify.call_count, 1 + b.last_draft_stats["verify_passes"])
                blocks = []
                for call in verify.call_args_list:
                    scores, columns = call.args[:2]
                    blocks.append((tuple(columns), call.kwargs.get("bonus", True),
                                   scores.shape, scores.dtype, scores.tobytes()))
                actual = ids, b._rng.bit_generator.state, b.last_draft_stats, blocks
                if not enabled:
                    reference = actual
                self.assertEqual(actual, reference)
                record = "transferred" if enabled and mode == "repeat" else "ordinary"
                b._replay.rollback.assert_called_with([], record, 1)

    def test_short_pair_matches_sequential_compact_verifiers(self):
        import mlx.core as mx
        from mlx_vlm.models.cache import ArraysCache, KVCache
        from sash import apple_compact, apple_replay
        from sash.apple_followup import pair

        if mx.default_device() != mx.gpu or not apple_compact._supported():
            self.skipTest("requires supported M5 Max compact decode")
        model, initial, equal, same = self._joint_fixture()
        b = SimpleNamespace(mx=mx, lm=SimpleNamespace(model=model), _replay=apple_replay,
                            history=SimpleNamespace(history_frames=2), prefill_chunk=1024,
                            _slide_layout="bf16", _joint_weights_supported=True, _compact_decode=True)

        def fork(cache):
            # KVCache.state exposes only live rows. Keep the rejected rows and spare storage too.
            gdn, kv = cache
            copy = KVCache()
            copy.keys, copy.values = mx.array(kv.keys), mx.array(kv.values)
            copy.offset = kv.offset
            return [ArraysCache.from_state(list(gdn.state), gdn.meta_state), copy]

        def check(ref, got):
            same(ref, got)
            equal(ref[1].keys, got[1].keys)
            equal(ref[1].values, got[1].values)

        def forward(cache, first, block):
            ids = mx.array([list(block)], dtype=mx.int32)
            positions = mx.contiguous(mx.broadcast_to(mx.arange(first, first + len(block)), (3, 1, len(block))))
            return apple_replay.compact_forward(model, ids, positions, cache)

        def check_rollbacks(ref, record, got, transaction):
            self.assertEqual(record.length, transaction.length)
            check(ref, got)
            for rows in range(record.length):
                with self.subTest(retained=rows):
                    left, right = fork(ref), fork(got)
                    apple_replay.rollback(left, record, rows)
                    apple_replay.rollback(right, transaction, rows)
                    check(left, right)

        # The fixture has just one layer of each kind.
        with patch.object(apple_replay, "_supported", return_value=True):
            untouched = fork(initial)
            for keep, future in ((0, (4, 5)), (3, (4, 5)), (1, (4,)), (1, (4, 5, 6, 7))):
                self.assertIsNone(pair(b, [1, 2], 620, untouched, (keep, future)))
            with patch.object(b, "_compact_decode", False):
                self.assertIsNone(pair(b, [1, 2], 620, untouched, (1, (4, 5))))
            with patch.object(apple_compact, "_weight", return_value=None):
                self.assertIsNone(pair(b, [1, 2], 620, untouched, (1, (4, 5))))
            check(initial, untouched)

            # Grow the parent, grow only the child, or leave nonzero slack after both writes.
            for n, m, spare in ((2, 2, 0), (2, 3, 2), (3, 2, 7)):
                block, future = [1, 2, 3][:n], (8, 9, 10)[:m]
                seed = fork(initial)
                seed[1].trim(spare)
                for keep in range(1, n + 1):
                    with self.subTest(parent=n, child=m, keep=keep):
                        ref, got = fork(seed), fork(seed)
                        expected, record = forward(ref, 620, block)
                        hidden, transaction, child = pair(b, block, 620, got, (keep, future))
                        equal(expected, hidden)
                        check_rollbacks(ref, record, got, transaction)
                        first = 620 + keep
                        self.assertTrue(child.matches(first, list(future)))
                        self.assertFalse(child.matches(first, [*future[:-1], 11]))
                        self.assertFalse(child.matches(first, future[:-1]))
                        for retained in range(1, n + 1):
                            self.assertEqual(child.matches(620 + retained, list(future)), retained == keep)

                        apple_replay.rollback(ref, record, keep)
                        apple_replay.rollback(got, transaction, keep)
                        expected, record = forward(ref, first, future)
                        equal(expected, child.hidden)
                        check_rollbacks(ref, record, child.cache, child.record)

    def test_compact_followup_and_all_rollbacks(self):
        import mlx.core as mx
        from sash import apple_replay
        from sash.apple_backend import _branch_cache
        from sash.apple_gdn import silu_table

        model, cache, equal, same = self._joint_fixture()
        for n in range(10, 15):
            with self.subTest(rows=n):
                original, actual = _branch_cache(mx, cache), _branch_cache(mx, cache)
                ids = mx.arange(1, n + 1, dtype=mx.int32)[None]
                positions = mx.contiguous(mx.broadcast_to(mx.arange(620, 620 + n), (3, 1, n)))
                record = apple_replay.Speculation(n)
                expected = apple_replay._forward(model, model.embed_tokens(ids), positions, original,
                                                 record=record, lut=silu_table())
                got, transaction = apple_replay.compact_forward(model, ids, positions, actual)
                equal(expected, got)
                same(original, actual)
                for keep in range(n):
                    left, right = _branch_cache(mx, original), _branch_cache(mx, actual)
                    apple_replay.rollback(left, record, keep)
                    apple_replay.rollback(right, transaction, keep)
                    same(left, right)

    def test_marker_block_and_all_rollbacks(self):
        import mlx.core as mx
        from sash import apple_replay
        from sash.apple_backend import _branch_cache
        from sash.apple_gdn import silu_table
        from sash.apple_joint import verify_after_marker

        model, cache, equal, same = self._joint_fixture()
        layers = model.execution_layers
        lengths = [(n, compact) for n in range(9, 18) for compact in (False, True)]
        for n, compact in lengths:
            with self.subTest(n=n, compact=compact):
                original, actual = _branch_cache(mx, cache), _branch_cache(mx, cache)
                block = list(range(1, n + 1))
                point = mx.full((3, 1, 1), 619, dtype=mx.int32)
                marker = model.embed_tokens(mx.array([[0]]))
                for layer, entry in zip(layers, original, strict=True):
                    marker = layer(marker, mask=None, cache=entry, position_ids=point)
                hidden, prediction = verify_after_marker(model, 0, block, 619, actual, compact=compact)
                equal(model.norm(marker), hidden)
                same(original, actual)
                positions = mx.contiguous(mx.broadcast_to(mx.arange(620, 620 + n), (3, 1, n)))
                record = apple_replay.Speculation(n)
                expected = apple_replay._forward(model, model.embed_tokens(mx.array([block])), positions,
                                                 original, record=record, lut=silu_table())
                equal(expected, prediction.hidden)
                same(original, prediction.cache)
                for keep in range(n):
                    left, right = _branch_cache(mx, original), _branch_cache(mx, prediction.cache)
                    apple_replay.rollback(left, record, keep)
                    apple_replay.rollback(right, prediction.record, keep)
                    same(left, right)
                same(original, prediction.cache)
