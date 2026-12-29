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

    def test_bf16_preparation_encodes_the_suffix_only(self):
        b = self.backend()
        b._slide_layout = "bf16"
        entries = b.history.entries("x")
        frame = _frame(3)
        ids, starts, _ = b._prompt("x", entries, frame)
        with patch.object(b.tokenizer, "encode", wraps=b.tokenizer.encode) as encode:
            b.prepare_next_frame("x")
            text = encode.call_args.args[0]
            self.assertTrue(text.startswith(st.IMAGE_PAD))
            self.assertEqual(text.count(st.IMAGE_PAD), 2)
            staged = b._prepared
            self.assertEqual(staged.prefix.ids, ids[:len(staged.prefix.ids)])
            self.assertEqual(staged.prefix.ids + staged.arrival.ids, ids)
            self.assertEqual(starts[1], len(staged.prefix.ids) + staged.arrival.offset)
            b.generate("x", frame, 32)
            full = encode.call_args_list[1].args[0]
            self.assertNotEqual(full, text)
            self.assertTrue(full.endswith(text))
            self.assertIs(b._turn_prefix.cache, staged.prefix.cache)

    def test_bf16_prepared_suffix_requires_full_token_match(self):
        b = self.backend()
        b._slide_layout = "bf16"
        native = b.tokenizer.encode

        def encode(text, **kwargs):
            ids = native(text, **kwargs)
            if text.startswith(st.IMAGE_PAD):
                # Simulate a context-sensitive tokenizer without changing length.
                ids[ids.index(st.VISION_END_ID) + 1] += 1
            return ids

        with patch.object(b.tokenizer, "encode", side_effect=encode):
            b.prepare_next_frame("x")
            staged = b._prepared
            b.generate("x", _frame(3), 32)
        self.assertIsNot(b._turn_prefix.cache, staged.prefix.cache)
        self.assertEqual(b.last_metrics["prepared_tokens"], 0)
        expected = self.backend()
        expected._slide_layout = "bf16"
        expected.generate("x", _frame(3), 32)
        self.assertEqual(b._turn_prefix.next_position, expected._turn_prefix.next_position)
        np.testing.assert_array_equal(np.hstack(b._turn_prefix.cache[0].state),
                                      np.hstack(expected._turn_prefix.cache[0].state))

    def test_bf16_rebuilds_a_changed_system_prefix(self):
        b = self.backend()
        b._slide_layout = "bf16"
        original = b._system_prefix
        b.prepare_next_frame("x")
        staged = b._prepared
        native = b.tokenizer.encode

        def encode(text, **kwargs):
            ids = native(text, **kwargs)
            if st.IMAGE_PAD in text:
                ids[1] += 1
            return ids

        with patch.object(b.tokenizer, "encode", side_effect=encode):
            b.generate("x", _frame(3), 32)
        self.assertIsNot(b._turn_prefix.cache, staged.prefix.cache)
        self.assertIsNot(b._system_prefix, original)
        self.assertEqual(b._system_prefix.ids[1], original.ids[1] + 1)
        self.assertEqual(b.last_metrics["cached_prefix_tokens"], 0)
        self.assertEqual(b.last_metrics["prepared_tokens"], 0)

    def test_bf16_arrival_reuses_only_known_text_and_positions(self):
        for size in (895, 896):
            with self.subTest(size=size):
                b = self.backend()
                b._slide_layout = "bf16"
                prompt = b._prompt

                def render(system, entries, frame, **kwargs):
                    ids, starts, observations = prompt(system, entries, frame, **kwargs)
                    # Shorten the fixture's assistant text for the partial panel.
                    if size == 895:
                        cut = len(ids) - starts[0] - 896 - size
                        del ids[starts[0] + 880:starts[0] + 880 + cut]
                        starts[1] -= cut
                    return ids, starts, observations

                b._prompt = render
                b.prepare_next_frame("x")
                staged = b._prepared
                self.assertEqual(staged.length - len(staged.prefix.ids), size)
                frame = _frame(3)
                b._panel_schedule = SimpleNamespace(wide=False)
                with patch.object(b, "_positions", side_effect=AssertionError), \
                     patch.object(b.lm.model, "embed_tokens", side_effect=AssertionError), \
                     patch.object(b._replay, "plan_image", create=True, return_value=None) as decline:
                    b.generate("x", frame, 32)
                decline.assert_called_once()
                self.assertIs(b._turn_prefix.cache, staged.prefix.cache)
                expected = self.backend()
                expected._prompt = render
                expected.generate("x", frame, 32)
                self.assertEqual(b._turn_prefix.next_position, expected._turn_prefix.next_position)
                np.testing.assert_array_equal(np.hstack(b._turn_prefix.cache[0].state),
                                              np.hstack(expected._turn_prefix.cache[0].state))

    def test_bf16_arrival_checks_equal_length_changes(self):
        for change in ("text", "grid"):
            with self.subTest(change=change):
                b = self.backend()
                b._slide_layout = "bf16"
                b.prepare_next_frame("x")
                staged = b._prepared
                frame = _frame(3, (1, 80, 44)) if change == "grid" else _frame(3)
                ids, starts, images = b._prompt("x", b.history.entries("x"), frame)
                if change == "text":
                    ids[-1] += 1
                self.assertEqual(len(ids), staged.length)
                expected = self.backend()
                for backend in (b, expected):
                    with patch.object(backend, "_prompt", return_value=(ids, starts, images)):
                        backend.generate("x", frame, 32)
                # A changed tail can reuse the left prefix. A new grid cannot.
                self.assertEqual(b._turn_prefix.cache is staged.prefix.cache, change == "text")
                self.assertEqual(b._turn_prefix.next_position, expected._turn_prefix.next_position)
                np.testing.assert_array_equal(np.hstack(b._turn_prefix.cache[0].state),
                                              np.hstack(expected._turn_prefix.cache[0].state))

    def test_bf16_plan_submits_the_fresh_frame_after_the_vision_fence(self):
        b = self.backend()
        b._slide_layout = "bf16"
        b.prepare_next_frame("x")
        staged, frame = b._prepared, _frame(3)
        b._panel_schedule = SimpleNamespace(wide=False)
        events = []
        image = SimpleNamespace(front=(object(), object(), object()))
        original = b._prefill

        def plan(model, embeddings, current, offset):
            self.assertIs(model, b.lm.model)
            self.assertIs(current, frame)
            self.assertEqual(offset, staged.arrival.offset)
            np.testing.assert_array_equal(embeddings[0, offset:offset + 880], frame.features)
            image.embeddings = embeddings
            events.append("plan")
            return image

        def fence(value, *rest):
            events.append("vision" if value is frame.features else "cache")

        def submit(*arrays):
            self.assertEqual(arrays, image.front)
            events.append("submit")

        def prefill(ids, embeddings, positions, cache, start, stop, **kwargs):
            self.assertIs(kwargs["image"], image)
            self.assertIs(embeddings, image.embeddings)
            self.assertIs(cache, staged.prefix.cache)
            self.assertIs(positions, staged.arrival.positions)
            self.assertFalse(kwargs["need_hidden"])
            events.append("prefill")
            return original(ids, embeddings, positions, cache, start, stop, need_hidden=False)

        b._replay.plan_image = plan
        b.mx.eval, b.mx.async_eval = fence, submit
        with patch.object(b, "_prefill", prefill), \
             patch("sash.apple_backend.perf_counter", side_effect=lambda: len(events)):
            b.generate("x", frame, 32)
        self.assertEqual(events, ["plan", "vision", "submit", "prefill", "cache"])
        self.assertEqual(b.last_metrics["vision_ms"], 2000)
        self.assertEqual(b.last_metrics["prefill_ms"], 3000)

    def test_bf16_plan_falls_back_on_changed_inputs_or_context(self):
        for change in ("prefix", "text", "grid", "serial", "static", "adaptive", "chunk", "wide", "layout"):
            with self.subTest(change=change):
                b = self.backend()
                b._slide_layout = "bf16"
                b.prepare_next_frame("x")
                self.assertIsNotNone(b._prepared.arrival)
                b._panel_schedule = SimpleNamespace(wide=change == "wide")
                frame = _frame(3, (1, 80, 44)) if change == "grid" else _frame(3)
                if change == "prefix":
                    b._prepared.prefix.ids[-1] += 1
                if change == "text":
                    b._prepared.arrival.ids[-1] += 1
                if change == "serial":
                    b._prepared.prefix.observations = (-1,)
                if change == "static":
                    frame.features = b.history.entries("x")[0][0].features
                if change == "chunk":
                    b.prefill_chunk = 512
                if change == "layout":
                    b._replay._supported = lambda *args: False
                with patch.object(b._replay, "plan_image", create=True, side_effect=AssertionError):
                    b.generate("x", frame, 32, action_only=change != "adaptive")
                self.assertIsNone(b._prepared)

    def test_arrival_graph_publishes_after_vision_or_retries_with_current_inputs(self):
        from contextlib import nullcontext

        for accepted in (True, False):
            with self.subTest(accepted=accepted):
                b = self.backend()
                b._slide_layout = "bf16"
                b.prepare_next_frame("x")
                prefix, arrival = b._prepared.prefix, b._prepared.arrival
                frame = _frame(3)
                b._panel_schedule = SimpleNamespace(wide=False, measure=lambda n: nullcontext())
                image = SimpleNamespace(front=(object(), object(), object()), planned=None)
                events = []

                def plan(model, embeddings, positions, cache, rows):
                    self.assertIs(model, b.lm.model)
                    self.assertIs(cache, prefix.cache)
                    self.assertIs(positions, arrival.positions)
                    self.assertIs(rows, image)
                    image.planned = embeddings
                    events.append("plan")

                def apply(model, embeddings, positions, cache, rows):
                    self.assertIs(model, b.lm.model)
                    self.assertIs(cache, prefix.cache)
                    self.assertIs(positions, arrival.positions)
                    self.assertIs(rows, image)
                    self.assertIs(embeddings, image.planned)
                    image.planned = None
                    events.append("publish")
                    return accepted

                def fence(*args):
                    events.append("vision" if args[0] is frame.features else "cache")

                original_call = _RecordingModel.__call__

                def ordinary(model, *args, **kwargs):
                    events.append("retry")
                    return original_call(model, *args, **kwargs)

                b._replay.plan_image = lambda *args: image
                b._replay.plan_history = plan
                b._replay.submit_history = apply
                b.mx.eval = fence
                b.mx.async_eval = lambda *args: events.append("submit")
                with patch.dict("sys.modules", {"sash.apple_dense": SimpleNamespace(PanelSchedule=object)}), \
                     patch.object(_RecordingModel, "__call__", ordinary):
                    b.generate("x", frame, 32)
                self.assertEqual(events, ["plan", "vision", "submit", "publish"]
                                 + ([] if accepted else ["retry"]) + ["cache"])
                self.assertIsNone(image.planned)
                self.assertIsNone(b._prepared)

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

    def test_changed_action_on_static_hit_stages_next_prefix(self):
        for layout in ("bf16", "affine8"):
            with self.subTest(layout=layout):
                self._changed_action_on_static_hit(layout)

    def _changed_action_on_static_hit(self, layout):
        b = self.backend()
        b._slide_layout = layout
        image = _frame(3)

        def repeat(serial, slot):
            keys = [st.ACTION_SEP] * 6
            keys[slot] += " X"
            reply = st.ACTION_START + "0 0 0" + "".join(keys) + st.ACTION_END
            with patch.object(b, "_decode", return_value=b.tokenizer.encode(reply)):
                b.generate("x", _Observation(serial, image.features, image.grid), 32)

        repeat(3, 0)
        repeat(4, 0)
        b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
        previous_ids = b._static.ids

        # A cache hit can sample a different action with the same token count.
        repeat(5, 5)
        self.assertTrue(b.last_metrics["reused_prefill"])
        ids, _, _ = b._prompt("x", b.history.entries("x"), image)
        self.assertEqual(len(ids), len(previous_ids))
        self.assertNotEqual(ids, previous_ids)
        b.prepare_next_frame("x")
        self.assertIsNotNone(b._prepared)
        repeat(6, 5)
        self.assertFalse(b.last_metrics["reused_prefill"])
        self.assertGreater(b.last_metrics["prepared_tokens"], 0)
        np.testing.assert_array_equal(np.hstack(b._turn_prefix.cache[0].state)[0], ids)

        # Once the same action repeats, the complete snapshot is useful again.
        b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
        repeat(7, 5)
        self.assertTrue(b.last_metrics["reused_prefill"])

    def test_changed_action_before_movement_prepares_new_suffix(self):
        b = self.backend()
        retained = b.history.entries("x")[0][0]
        reply = st.ACTION_START + "0 0 0" + (st.ACTION_SEP + " X") * 6 + st.ACTION_END
        with patch.object(b, "_decode", return_value=b.tokenizer.encode(reply)):
            b.generate("x", _Observation(3, retained.features, retained.grid), 32)
        self.assertFalse(b.last_metrics["reused_prefill"])
        b.prepare_next_frame("x")
        b.generate("x", _frame(4), 32)
        self.assertGreater(b.last_metrics["prepared_tokens"], 0)
        rows = np.hstack(b._turn_prefix.cache[0].state)
        # The placeholder never enters the new image's embeddings.
        self.assertEqual(np.count_nonzero(rows[1] == -2), 880)
        self.assertEqual(np.count_nonzero(rows[1] == -4), 880)
        self.assertIsNone(b._static)

    def test_opening_image_is_reused_on_a_slide_but_never_on_the_first_append(self):
        b = self.backend()
        for move in (False, True):
            with self.subTest(move=move):
                b.reset()
                first = _frame(1)
                b.generate("x", first, 32)
                initial = b._initial_image.prefix
                self.assertIsNot(initial.cache, b._turn_prefix.cache)
                append_start = len(b._turn_prefix.ids)
                b.generate("x", _Observation(2, first.features, first.grid), 32)
                self.assertFalse(b.last_metrics["reused_initial"])
                self.assertEqual(b.last_metrics["cached_prefix_tokens"], append_start)
                frame = _frame(3) if move else _Observation(3, first.features, first.grid)
                ids, _, _ = b._prompt("x", b.history.entries("x"), frame)
                b.generate("x", frame, 32)
                self.assertTrue(b.last_metrics["reused_initial"])
                self.assertEqual(b.last_metrics["prepared_tokens"], 0)
                self.assertEqual(b.last_metrics["cached_prefix_tokens"], len(initial.ids))
                rows = np.hstack(b._turn_prefix.cache[0].state)
                np.testing.assert_array_equal(rows[0], ids)
                self.assertEqual(np.count_nonzero(rows[1] == -1), 880 if move else 1760)
                if move:
                    self.assertIsNone(b._initial_image)
                else:
                    self.assertIs(b._static.retained, initial)
                    self.assertIsNot(initial.cache, b._turn_prefix.cache)
                    b.generate("x", _frame(4), 32)
                    self.assertTrue(b.last_metrics["reused_retained"])
                    self.assertIsNone(b._initial_image)

    def test_opening_image_must_match_the_prefix_and_runtime(self):
        b = self.backend()
        for change in ("pixels", "template", "layout", "replay", "reset", "copy", "prepared"):
            with self.subTest(change=change):
                b.reset()
                first = _frame(1)
                b.generate("x", first, 32)
                b.generate("x", _Observation(2, first.features, first.grid), 32)
                if change == "pixels":
                    b._initial_image.features = _frame(0).features
                elif change == "template":
                    b._initial_image.prefix.ids = [0] + b._initial_image.prefix.ids[1:]
                elif change == "layout":
                    b._initial_image.prefix.ids = b._initial_image.prefix.ids[:-18]
                elif change == "replay":
                    b._initial_image.replay = object()
                elif change == "reset":
                    b.reset()
                    self.assertIsNone(b._initial_image)
                    continue
                elif change == "prepared":
                    b.prepare_next_frame("x")
                if change == "copy":
                    with patch("sash.apple_backend._branch_cache", side_effect=MemoryError):
                        b.generate("x", _Observation(3, first.features, first.grid), 32)
                else:
                    b.generate("x", _frame(3), 32)
                self.assertFalse(b.last_metrics["reused_initial"])
                self.assertEqual(bool(b.last_metrics["prepared_tokens"]), change == "prepared")

    def test_motion_after_static_frames_reuses_only_the_retained_image(self):
        for idle in (False, True):
            with self.subTest(idle=idle):
                b = self.backend()
                image = b.history.entries("x")[0][0]
                if idle:
                    b.prepare_next_frame("x")
                b.generate("x", _Observation(3, image.features, image.grid), 32)
                self.assertIsNotNone(b._static.retained)
                self.assertEqual(bool(b.last_metrics["prepared_tokens"]), idle)
                b.generate("x", _Observation(4, image.features, image.grid), 32)
                self.assertTrue(b.last_metrics["reused_prefill"])
                self.assertFalse(b.last_metrics["reused_retained"])
                b.generate("x", _frame(5), 32)
                self.assertIsNone(b._static)
                self.assertTrue(b.last_metrics["reused_retained"])
                self.assertFalse(b.last_metrics["reused_prefill"])
                self.assertEqual(b.last_metrics["prepared_tokens"], 0)
                expected = self.backend()
                expected.generate("x", _frame(5), 32)
                self.assertEqual(expected._turn_prefix.next_position, b._turn_prefix.next_position)
                np.testing.assert_array_equal(np.hstack(b._turn_prefix.cache[0].state),
                                              np.hstack(expected._turn_prefix.cache[0].state))
                b.generate("x", _frame(6), 32)
                self.assertFalse(b.last_metrics["reused_retained"])

    def test_new_pause_reuses_image_before_the_previous_action(self):
        for moving in (False, True):
            with self.subTest(moving=moving):
                b = self.backend()
                # The opening frame has already gone. Pause on the second one.
                image = b.history.entries("x")[0][0]
                paused = _Observation(3, image.features, image.grid)
                b.generate("x", paused, 32)
                prefix = b._static.retained
                self.assertIsNotNone(prefix)
                self.assertIsNot(prefix.cache, b._turn_prefix.cache)
                self.assertFalse(b.last_metrics["reused_initial"])
                # Same visual input, different action in history.
                changed = st.ACTION_START + "2 1 0" + st.ACTION_SEP * 6 + st.ACTION_END
                b.history.append("x", paused, changed)
                current = _frame(4) if moving else _Observation(4, image.features, image.grid)
                ids, _, _ = b._prompt("x", b.history.entries("x"), current)
                b.generate("x", current, 32)
                self.assertFalse(b.last_metrics["reused_prefill"])
                self.assertTrue(b.last_metrics["reused_initial"])
                self.assertEqual(b.last_metrics["prepared_tokens"], 0)
                self.assertEqual(b.last_metrics["cached_prefix_tokens"], len(prefix.ids))
                rows = np.hstack(b._turn_prefix.cache[0].state)
                np.testing.assert_array_equal(rows[0], ids)
                self.assertEqual(np.count_nonzero(rows[1] == -2), 880 if moving else 1760)
                if moving:
                    self.assertIsNone(b._initial_image)
                else:
                    self.assertIs(b._static.retained, prefix)
                    self.assertIsNot(prefix.cache, b._turn_prefix.cache)

    def test_resume_requires_unchanged_prompt_and_layout(self):
        for change in ("chunk", "replay", "tokens", "grid"):
            with self.subTest(change=change):
                b = self.backend()
                image = b.history.entries("x")[0][0]
                b.generate("x", _Observation(3, image.features, image.grid), 32)
                current = _frame(4)
                if change == "chunk":
                    b.prefill_chunk = 256
                if change == "replay":
                    b._replay = SimpleNamespace(_supported=lambda *a: True)
                if change == "tokens":
                    b._static.ids = b._static.ids[:-1] + [0]
                if change == "grid":
                    current.grid = (1, 80, 44)
                b.generate("x", current, 32)
                self.assertFalse(b.last_metrics["reused_retained"])

    def test_optional_retention_failure_still_processes_current_input(self):
        from sash import apple_backend

        for failure in ("stage", "copy"):
            with self.subTest(failure=failure):
                b = self.backend()
                image = b.history.entries("x")[0][0]
                if failure == "stage":
                    broken = patch.object(b, "prepare_next_frame", side_effect=RuntimeError)
                else:
                    b.prepare_next_frame("x")
                    staged = b._prepared.prefix.cache
                    clone = apple_backend._branch_cache

                    def fail_optional(mx, cache):
                        if cache is staged:
                            raise MemoryError
                        return clone(mx, cache)

                    broken = patch.object(apple_backend, "_branch_cache", fail_optional)
                with broken, self.assertLogs("sash.apple_backend", level="WARNING"):
                    b.generate("x", _Observation(3, image.features, image.grid), 32)
                self.assertIsNone(b._prepared)
                self.assertTrue(b._static is None or b._static.retained is None)
                self.assertEqual(bool(b.last_metrics["prepared_tokens"]), failure == "copy")
                b.generate("x", _frame(4), 32)
                self.assertFalse(b.last_metrics["reused_retained"])

    def test_changed_runtime_discards_prepared_state(self):
        b = self.backend()
        b.prepare_next_frame("x")
        b._replay = SimpleNamespace(_supported=lambda *a: True)
        b.generate("x", _frame(3), 32)
        self.assertEqual(b.last_metrics["prepared_tokens"], 0)

    def test_second_vision_start_stays_in_suffix(self):
        b = self.backend()
        ids, starts, obs = b._prompt("x", b.history.entries("x"), b.history.entries("x")[0][0])
        # Only 16 tokens from the first vision end through the second vision start.
        del ids[starts[0] + 895:starts[1] - 1]
        starts[1] = starts[0] + 896
        with patch.object(b, "_prompt", return_value=(ids, starts, obs)):
            b.prepare_next_frame("x")
        self.assertIsNone(b._prepared)
