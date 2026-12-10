import importlib.util
import unittest

import numpy as np

from sash.apple_backend import AppleBackend, _action_distribution, _verify_draft, sampling_settings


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
