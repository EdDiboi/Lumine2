"""Exercise the two-frame prefill boundary without MLX or weights."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from sash import special_tokens as st
from sash.apple_backend import AppleBackend, _Observation
from sash.apple_history import AppleHistory
from tests.test_apple_backend import _TinyProcessor


class _RecordingModel:
    def embed_tokens(self, ids):
        return np.broadcast_to(ids[..., None], (*ids.shape, 4096))

    def __call__(self, ids, *, inputs_embeds, position_ids, cache):
        # Record token ids, one embedding channel and all three rotary coordinates.
        hidden = self.embed_tokens(ids) if inputs_embeds is None else inputs_embeds
        cache[0].state.append(np.vstack((ids, hidden[..., 0], position_ids[:, 0])))
        return hidden


def _frame(serial, grid=(1, 44, 80)):
    features = np.broadcast_to(np.int32(-serial), (880, 4096))
    return _Observation(serial, features, grid)


class PreparedPrefixTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict("sys.modules", {"mlx_vlm.models.cache": SimpleNamespace(KVCache=object)}))
        self.enterContext(patch("sash.apple_backend._branch_entry",
                                lambda entry, pending, *, capacity=0: SimpleNamespace(
                                    state=entry.state.copy(), capacity=capacity)))

    def backend(self):
        b = AppleBackend.__new__(AppleBackend)
        b.mx = SimpleNamespace(array=np.array, int32=np.int32, bfloat16=np.float16, async_eval=lambda *a: None, contiguous=np.ascontiguousarray,
                               concatenate=np.concatenate, eval=lambda *args: None,
                               metal=SimpleNamespace(is_nax_available=lambda: True))
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2),
                                 vision_start_token_id=st.VISION_START_ID, image_token_id=st.IMAGE_PAD_ID)
        b.lm = SimpleNamespace(model=_RecordingModel(), config=config, make_cache=lambda: [SimpleNamespace(state=[])])
        b.processor = _TinyProcessor()
        b.tokenizer = b.processor.tokenizer
        b.history = AppleHistory(2)
        b._recent_replies, b.sampling = [], {"seed": None}
        b.prefill_chunk, b.max_len, b._action_budget, b.force_thinking_steps = 1024, 4096, 9, 0
        b._slide_layout = "affine8"
        b.runtime_info = {"output_weight_bits": 8}
        b._replay = SimpleNamespace(_supported=lambda *args: True)
        b._observe = lambda frame, budget: frame
        reply = st.ACTION_START + "0 0 0" + st.ACTION_SEP * 6 + st.ACTION_END
        b._decode = lambda *args: b.tokenizer.encode(reply)
        b.reset()
        b.generate("x", _frame(1), 32)
        b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
        b.generate("x", _frame(2), 32)
        return b

    def test_prepared_slide_matches_ordinary_rows_and_positions(self):
        b = self.backend()
        previous = b._turn_prefix
        b.prepare_next_frame("x")
        staged = b._prepared
        self.assertIs(b._turn_prefix, previous)
        self.assertEqual(len(b._system_prefix.cache[0].state), 1)
        staged_rows = staged.prefix.cache[0].state[-1].shape[1]
        self.assertEqual(staged_rows, max(896, staged.length - len(b._system_prefix.ids) - 896))
        b.generate("x", _frame(3), 32)
        self.assertIsNone(b._prepared)
        self.assertEqual(b.last_metrics["prepared_tokens"], staged_rows)
        self.assertIs(b._turn_prefix.cache, staged.prefix.cache)
        actual = b._turn_prefix
        b = self.backend()
        b.generate("x", _frame(3), 32)
        self.assertEqual(b.last_metrics["prepared_tokens"], 0)
        self.assertEqual(actual.next_position, b._turn_prefix.next_position)
        np.testing.assert_array_equal(np.hstack(actual.cache[0].state), np.hstack(b._turn_prefix.cache[0].state))

    def test_prepared_capacity_covers_arrival_and_decode(self):
        b = self.backend()
        for limit in (4096, 2048):
            b.max_len = limit
            b.prepare_next_frame("x")
            staged = b._prepared
            self.assertEqual(staged.prefix.cache[0].capacity, min(limit, staged.length + 512))

    def test_mismatches_discard_private_branch(self):
        for change in ("serial", "tokens", "length", "grid", "adaptive", "chunk", "evicted"):
            with self.subTest(change=change):
                b = self.backend()
                b.prepare_next_frame("x")
                staged = b._prepared
                self.assertIsNotNone(staged)
                if change == "serial":
                    staged.prefix.observations = (-1,)
                if change == "tokens":
                    staged.prefix.ids[-1] += 1
                if change == "length":
                    staged.length += 1
                frame = _frame(3, (1, 80, 44)) if change == "grid" else _frame(3)
                if change == "evicted":
                    b.history.drop_oldest()
                with patch.object(b, "prefill_chunk", 512 if change == "chunk" else 1024):
                    b.generate("x", frame, 32, action_only=change != "adaptive")
                self.assertIsNone(b._prepared)
                self.assertIsNot(b._turn_prefix.cache, staged.prefix.cache)
                self.assertEqual(b.last_metrics["prepared_tokens"], 0)
                self.assertEqual(b.last_metrics["cached_prefix_tokens"], len(b._system_prefix.ids))

    def test_unsupported_or_changed_session_discards_staging(self):
        b = self.backend()
        for system in ("other", "x"):
            b.prepare_next_frame("x")
            self.assertIsNotNone(b._prepared)
            supported = system != "x"
            with patch.object(b, "_replay", SimpleNamespace(
                    _supported=lambda *args: supported)):
                b.prepare_next_frame(system)
            self.assertIsNone(b._prepared)
            self.assertEqual(b.history._system, "x")

    def test_failure_and_reset_leave_no_partial_branch(self):
        b = self.backend()
        previous = b._turn_prefix
        with patch.object(b, "_prefill", side_effect=RuntimeError("interrupted")), self.assertRaisesRegex(
                RuntimeError, "interrupted"):
            b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
        self.assertIs(b._turn_prefix, previous)
        b.prepare_next_frame("x")
        self.assertIsNotNone(b._prepared)
        b.reset()
        self.assertIsNone(b._prepared)

    def test_repeated_frame_still_reuses_snapshot(self):
        b = self.backend()
        retained = b.history.entries("x")[0][0]
        for serial in (3, 4):
            b.prepare_next_frame("x")
            b.generate("x", _Observation(serial, retained.features, retained.grid), 32)
        self.assertTrue(b.last_metrics["reused_prefill"])

    def test_second_vision_start_stays_in_suffix(self):
        b = self.backend()
        ids, starts, obs = b._prompt("x", b.history.entries("x"), b.history.entries("x")[0][0])
        # Only 16 tokens from the first vision end through the second vision start.
        del ids[starts[0] + 895:starts[1] - 1]
        starts[1] = starts[0] + 896
        with patch.object(b, "_prompt", return_value=(ids, starts, obs)):
            b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
