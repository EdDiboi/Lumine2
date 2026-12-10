import importlib.util
import unittest

import numpy as np

from sash.apple_backend import AppleBackend, _action_distribution, _verify_draft, sampling_settings


class RejectedDraftTests(unittest.TestCase):
    def test_wrong_drafts_roll_back_to_the_plain_result(self):
        import random

        import numpy as np
        from PIL import Image
        from sash import special_tokens as st
        from sash.apple_backend import AppleBackend, sampling_settings
        from tests.test_apple_backend import _tiny_components

        model, processor = _tiny_components()
        greedy = sampling_settings(action_temperature=0, reasoning_temperature=0)

        def backend(draft):
            created = AppleBackend.__new__(AppleBackend)
            created._setup(model, processor, 4, 1, 0, 2048, draft_tokens=draft, sampling=greedy)
            return created

        plain, fast = backend(0), backend(16)
        rng = random.Random(3)
        drafted = []

        def wrong_draft(tokens, state, remaining):
            # Copy a few correct tokens, then legal but mostly wrong ones.
            oracle, grammar = plain._recent_replies[-1], fast.grammar
            draft, walk, good = [], state, rng.randint(0, 3)
            while len(draft) < min(fast.draft_tokens, remaining - 1):
                index = len(tokens) + len(draft)
                legal = [int(token) for column, token in enumerate(grammar.token_ids)
                         if grammar.next_state(walk, int(token)) >= 0
                         and fast._costs_host[walk][column] <= remaining - len(draft) - 1]
                if not legal:
                    break
                wanted = oracle[index] if len(draft) < good and index < len(oracle) else None
                token = wanted if wanted in legal else rng.choice(legal)
                draft.append(token)
                walk = grammar.next_state(walk, token)
                if token == st.ACTION_END_ID:
                    break
            drafted.append(len(draft))
            return draft

        fast._draft = wrong_draft
        colors = ["red", "blue", "green", "white", "black", "yellow"]
        for index in range(6):
            image = Image.new("RGB", (64, 32), colors[index])
            self.assertEqual(plain.generate("x", image, 64), fast.generate("x", image, 64))
            for slow_entry, fast_entry in zip(plain._turn_prefix.cache, fast._turn_prefix.cache, strict=True):
                for slow_array, fast_array in zip(slow_entry.state, fast_entry.state, strict=True):
                    if slow_array is None:
                        continue
                    slow_array = np.array(slow_array.astype(fast.mx.float32))
                    fast_array = np.array(fast_array.astype(fast.mx.float32))
                    self.assertEqual(slow_array.shape, fast_array.shape)
                    scale = float(np.abs(slow_array).max()) + 1e-9
                    self.assertLess(float(np.abs(slow_array - fast_array).max()) / scale, 0.01)
        self.assertLess(fast.last_draft_stats["accepted_draft_tokens"], fast.last_draft_stats["draft_tokens"])
        self.assertTrue(any(drafted))


class EpisodePrefixTests(unittest.TestCase):
    def test_resume_after_thought_matches_cold_rebuild(self):
        from PIL import Image
        from sash.apple_backend import AppleBackend, sampling_settings
        from tests.test_apple_backend import _tiny_components

        model, processor = _tiny_components()
        greedy = sampling_settings(action_temperature=0, reasoning_temperature=0)
        colors = ["red", "blue", "green", "white", "black", "yellow", "purple", "orange"]
        sizes = [(64, 32), (32, 64), (64, 64)]
        thoughts = {2, 5, 6, 9, 11}

        def backend(draft, rounds, trim):
            created = AppleBackend.__new__(AppleBackend)
            created._setup(model, processor, 3, rounds, 0, 2048, draft_tokens=draft,
                           episode_trim=trim, sampling=greedy)
            return created

        # With room for several episodes, a thought keeps the earlier ones and can resume.
        for rounds, trim in ((3, 1), (3, 2)):
            warm, cold = backend(16, rounds, trim), backend(0, rounds, trim)
            resumed = 0
            for index in range(13):
                image = Image.new("RGB", sizes[index % 3], colors[index % len(colors)])
                thought = index in thoughts
                cold._turn_prefix = cold._episode_prefix = cold._system_prefix = None
                episode = warm._episode_prefix
                reply = warm.generate("x", image, 48, action_only=False, force_thought=thought)
                expected = cold.generate("x", image, 48, action_only=False, force_thought=thought)
                self.assertEqual(reply, expected, (rounds, trim, index))
                if episode is not None and index - 1 in thoughts:
                    resumed += warm.last_metrics["cached_prefix_tokens"] == len(episode.ids)
            self.assertGreater(resumed, 0, (rounds, trim))


class EpisodeTrimTests(unittest.TestCase):
    def test_full_episode_window_evicts_several(self):
        from sash.apple_history import AppleHistory

        history = AppleHistory(4, 3, episode_trim=2)
        for index in range(4):
            history.append("x", index, f"<|thought_start|>t{index}<|thought_end|><|action_start|>", index)
        self.assertEqual([entry for entry, _ in history.entries("x")], [2, 3])
        with self.assertRaises(ValueError):
            AppleHistory(4, 3, episode_trim=4)


class VerifyDraftTests(unittest.TestCase):
    def test_emitted_tokens_follow_target_distribution(self):
        # Two positions: the draft proposes column 2, then column 0.
        targets = [np.array([0.1, 0.2, 0.6, 0.1]), np.array([0.5, 0.25, 0.25, 0.0]),
                   np.array([0.25, 0.25, 0.25, 0.25])]
        rng = np.random.default_rng(1)
        first = np.zeros(4)
        second = np.zeros(4)
        trials = 60000
        for _ in range(trials):
            accepted, column = _verify_draft(None, [2, 0], lambda i: targets[i], rng)
            emitted = [2, 0][:accepted] + [column]
            first[emitted[0]] += 1
            if accepted >= 1:
                second[emitted[1]] += 1
        np.testing.assert_allclose(first / trials, targets[0], atol=0.01)
        # Given the first token was the draft, the second follows the second target.
        np.testing.assert_allclose(second / second.sum(), targets[1], atol=0.01)

    def test_distribution_matches_nucleus_rule(self):
        logits = np.array([2.0, 1.0, 1.0, -1.0, 0.5], dtype=np.float32)
        legal = np.array([True, True, True, True, False])
        probs = _action_distribution(logits, legal, 1.0, 0.99)
        self.assertEqual(probs[4], 0)
        self.assertAlmostEqual(probs.sum(), 1, places=6)
        greedy = _action_distribution(logits, legal, 0.0, 0.99)
        self.assertEqual(int(np.argmax(greedy)), 0)
        self.assertEqual(greedy.sum(), 1)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires the MLX backend")
class SpeculativeBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PIL import Image
        from tests.test_apple_backend import _tiny_components

        cls.model, cls.processor = _tiny_components()
        cls.images = [Image.new("RGB", (64, 32), color) for color in ("red", "blue", "green", "red", "blue")]

    def backend(self, draft, **sampling):
        backend = AppleBackend.__new__(AppleBackend)
        backend._setup(self.model, self.processor, 4, 1, 0, 2048, draft_tokens=draft,
                       sampling=sampling_settings(**sampling))
        return backend

    def test_greedy_output_is_unchanged(self):
        plain = self.backend(0, action_temperature=0, reasoning_temperature=0)
        fast = self.backend(16, action_temperature=0, reasoning_temperature=0)
        for image in self.images:
            self.assertEqual(plain.generate("x", image, 64), fast.generate("x", image, 64))
            prefix = fast._turn_prefix
            offsets = {entry.offset for entry in prefix.cache if hasattr(entry, "offset")}
            self.assertEqual(offsets, {len(prefix.ids)})
        self.assertGreater(fast.last_draft_stats["draft_tokens"], 0)

    def test_seeded_sampling_replays_and_completes(self):
        from sash.protocol.action_validation import parse_output

        fast = self.backend(16, seed=7)
        replies = [fast.generate("x", image, 64) for image in self.images]
        for reply in replies:
            self.assertEqual(len(parse_output(reply)[1]), 6)
        fast.reset()
        self.assertEqual(replies, [fast.generate("x", image, 64) for image in self.images])


if __name__ == "__main__":
    unittest.main()
