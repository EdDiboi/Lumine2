"""Check the two mutable cache types without loading the language checkpoint."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_vlm"),
                     "requires MLX and mlx-vlm")
class ArrivalCacheTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx
        from sash import apple_replay as replay

        self.mx, self.replay = mx, replay
        # Exercise the actual cache objects with one layer of each kind. The
        # forward stub writes the same state fields as a populated full model.
        def weights(*names):
            return {key: SimpleNamespace(weight=object()) for key in names}

        common = weights("input_layernorm", "post_attention_layernorm")
        common["mlp"] = SimpleNamespace(**weights("gate_proj", "up_proj", "down_proj"))
        gdn = SimpleNamespace(training=False, A_log=object(), dt_bias=object(),
                              **weights("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b",
                                        "conv1d", "norm", "out_proj"))
        rotary = SimpleNamespace(inv_freq=object(), position_selector=object())
        attn = SimpleNamespace(scale=0.0625, rotary_emb=rotary,
                               **weights("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"))
        self.model = SimpleNamespace(execution_layers=[
            SimpleNamespace(is_linear=True, linear_attn=gdn, **common),
            SimpleNamespace(is_linear=False, self_attn=attn, **common),
        ])
        state, kv = replay.ArraysCache(size=2), replay.KVCache()
        state[0], state[1] = mx.array([1]), mx.array([2])
        kv.keys = mx.zeros((1, 1, 900, 1), dtype=mx.bfloat16)
        kv.values = mx.zeros_like(kv.keys)
        kv.offset = 3
        self.cache = [state, kv]
        self.initial = state[0], state[1], kv.keys, kv.values
        self.h = mx.broadcast_to(mx.array(0, dtype=mx.bfloat16), (1, 896, 4096))
        self.positions = mx.zeros((3, 1, 896), dtype=mx.int32)
        self.image = replay.ImageRows(None, SimpleNamespace(features=object(), projected=None), 9)
        self.image.front = [object(), object(), object()]
        self.image.weights = ()
        self.outputs = [mx.array([i]) for i in range(4)]
        self.projected = object()
        self.enterContext(patch.object(replay, "_supported", return_value=True))
        self.enterContext(patch.object(replay, "_forward", self.update))
        self.submit = self.enterContext(patch.object(mx, "async_eval"))

    def update(self, model, h, positions, private, *, lut, image, submissions):
        self.assertIsNot(image.current, self.image.current)
        self.assertIsNot(private[0].cache, self.cache[0].cache)
        self.assertIsNot(private[1].keys, self.cache[1].keys)
        self.assertIsNot(private[1].values, self.cache[1].values)
        private[0][0], private[0][1] = self.outputs[:2]
        private[1].keys[:, :, 3:] = 3
        private[1].values[:, :, 3:] = 4
        private[1].offset += h.shape[1]
        image.front = None
        image.current.projected = self.projected
        submissions.extend(self.outputs)

    def plan(self):
        with patch.object(self.mx, "eval", side_effect=AssertionError), \
             patch.object(self.mx, "synchronize", side_effect=AssertionError):
            self.replay.plan_history(self.model, self.h, self.positions, self.cache, self.image)
        self.assertIsNotNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.submit.assert_not_called()
        state, kv = self.cache
        self.assertEqual(kv.offset, 3)
        for a, b in zip((state[0], state[1], kv.keys, kv.values), self.initial, strict=True):
            self.assertIs(a, b)

    def publish(self, *, wide=False):
        from sash.apple_dense import PanelSchedule

        schedule = PanelSchedule()
        schedule.wide = wide
        with schedule.measure(self.h.shape[1]):
            return self.replay.submit_history(self.model, self.h, self.positions, self.cache, self.image)

    def test_schedule_change_discards_pending_submissions(self):
        self.plan()
        self.assertFalse(self.publish(wide=True))
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.submit.assert_not_called()

    def test_publish_advances_once_and_preserves_original_buffers(self):
        self.plan()
        self.assertTrue(self.publish())
        self.assertIsNone(self.image.planned)
        self.assertIs(self.image.current.projected, self.projected)
        self.assertEqual(self.submit.call_count, 4)
        for call, tensor in zip(self.submit.call_args_list, self.outputs, strict=True):
            self.assertIs(call.args[0], tensor)
        state, kv = self.cache
        self.assertIs(state[0], self.outputs[0])
        self.assertIs(state[1], self.outputs[1])
        self.assertEqual(kv.offset, 899)
        for a, b, expected in zip(self.initial[2:], (kv.keys, kv.values), (3, 4), strict=True):
            self.assertEqual(a[0, 0, 3, 0].item(), 0)
            self.assertEqual(b[0, 0, 3, 0].item(), expected)

    def test_changed_offset_rejects_the_entire_plan(self):
        self.plan()
        state, kv = self.cache
        kv.offset += 1
        self.assertFalse(self.publish())
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.front)
        self.assertIsNone(self.image.current.projected)
        self.assertIs(state[0], self.initial[0])
        self.assertIs(kv.keys, self.initial[2])
        self.assertEqual(kv.offset, 4)
        self.submit.assert_not_called()

    def test_weight_replacement_rejects_plan(self):
        self.plan()
        self.model.execution_layers[0].mlp.gate_proj.weight = object()
        self.assertFalse(self.publish())
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.submit.assert_not_called()

    def test_replacement_cache_array_is_preserved(self):
        self.plan()
        replacement = self.mx.zeros_like(self.cache[1].keys)
        self.cache[1].keys = replacement
        self.assertFalse(self.publish())
        self.assertIs(self.cache[1].keys, replacement)
        self.assertIs(self.cache[1].values, self.initial[3])
        self.assertIs(self.cache[0][0], self.initial[0])
        self.assertEqual(self.cache[1].offset, 3)
        self.assertIsNone(self.image.current.projected)
        self.submit.assert_not_called()

    def test_replacing_the_input_image_discards_the_plan(self):
        self.plan()
        self.image.current.features = object()
        self.assertFalse(self.publish())
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.assertEqual(self.cache[1].offset, 3)
        self.submit.assert_not_called()

    def test_failed_construction_restores_the_schedule_and_leaves_no_partial_updates(self):
        from sash.apple_dense import _wide_panels

        def fail(*args, **kwargs):
            self.assertFalse(_wide_panels.get())
            self.update(*args, **kwargs)
            raise RuntimeError("interrupted graph construction")

        token = _wide_panels.set(True)
        try:
            with patch.object(self.replay, "_forward", fail), self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.replay.plan_history(self.model, self.h, self.positions, self.cache, self.image)
            self.assertTrue(_wide_panels.get())
        finally:
            _wide_panels.reset(token)
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.assertIsNotNone(self.image.front)
        state, kv = self.cache
        self.assertEqual(kv.offset, 3)
        for actual, original in zip((state[0], state[1], kv.keys, kv.values), self.initial, strict=True):
            self.assertIs(actual, original)
        self.submit.assert_not_called()

    def test_insufficient_capacity_does_not_construct_a_graph(self):
        self.cache[1].offset = 5
        with patch.object(self.replay, "_forward", side_effect=AssertionError):
            self.replay.plan_history(self.model, self.h, self.positions, self.cache, self.image)
        self.assertIsNone(self.image.planned)
        self.assertIsNone(self.image.current.projected)
        self.submit.assert_not_called()
