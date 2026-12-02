import json
import unittest
import weakref

from sash.apple_history import AppleHistory


ACTION = "<|action_start|>0 0 0<|action_sep|>W<|action_end|>"
THOUGHT = "<|thought_start|>Find the gate.<|thought_end|>" + ACTION


class Feature:
    pass


class AppleHistoryTests(unittest.TestCase):
    def test_bounds_include_current_frame_and_reset_on_prompt_change(self):
        history = AppleHistory(3)
        feature = Feature()
        old = weakref.ref(feature)
        history.append("first", feature, ACTION)
        del feature
        for index in range(1, 8):
            history.append("first", index, ACTION)
        self.assertIsNone(old())
        self.assertEqual(history.entries("first"), [(6, ACTION), (7, ACTION)])
        self.assertEqual(history.entries("changed instruction"), [])
        self.assertFalse(history.should_force_thought(2))

    def test_episode_compaction_and_log_references(self):
        history = AppleHistory(3, 2)
        for index, reply in enumerate((ACTION, THOUGHT, ACTION, THOUGHT, THOUGHT, ACTION)):
            history.append("game", index, reply + "<|im_end|>", observation_index=index + 70)
        self.assertEqual(history.entries("game"), [(3, THOUGHT), (4, THOUGHT), (5, ACTION)])
        snapshot = history.snapshot("game")
        self.assertEqual([pair[0]["observation_index"] for pair in snapshot["history"]], [73, 74])
        self.assertEqual(snapshot["action_frames_before_current"], 1)
        self.assertNotIn("image_url", json.dumps(snapshot))
        self.assertTrue(history.drop_oldest())
        self.assertEqual(history.entries("game"), [(3, THOUGHT), (4, THOUGHT)])
        self.assertTrue(history.drop_oldest())
        self.assertTrue(history.drop_oldest())
        self.assertFalse(history.drop_oldest())

    def test_schedule_advances_when_frame_window_is_one(self):
        history = AppleHistory(1, 0)
        for _ in range(2):
            self.assertFalse(history.should_force_thought(3))
            history.append("game", None, ACTION)
        self.assertTrue(history.should_force_thought(3))
        history.append("game", None, THOUGHT)
        self.assertFalse(history.should_force_thought(3))
        self.assertFalse(history.should_force_thought(0))
        self.assertTrue(history.should_force_thought(1))
        self.assertEqual(history.entries("game"), [])

    def test_invalid_bounds(self):
        for bounds in ((0, 2), (2, -1)):
            with self.assertRaises(ValueError):
                AppleHistory(*bounds)
        for trim in (0, 4):
            with self.assertRaises(ValueError):
                AppleHistory(4, history_trim=trim)

    def test_grouped_trim_keeps_newest_frames_and_episode(self):
        history = AppleHistory(4, 1, history_trim=2)
        history.append("game", 0, THOUGHT)
        for index in range(1, 5):
            history.append("game", index, ACTION)
        self.assertEqual(history.entries("game"), [(0, THOUGHT), (3, ACTION), (4, ACTION)])
        history.append("game", 5, ACTION)
        self.assertEqual(history.entries("game"), [(0, THOUGHT), (3, ACTION), (4, ACTION), (5, ACTION)])
