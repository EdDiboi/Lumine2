import copy
from contextlib import redirect_stderr
import io
import unittest

from experiment.compare_apple_prefill import compare_prefill
from experiment.benchmark_apple_loopback import summarize


def report(times):
    turns = []
    for index, ms in enumerate([15, 50, *times]):
        server = dict(input_tokens=3088, cached_prefix_tokens=2193, prefill_ms=ms, queue_ms=0)
        turns.append(dict(index=index, jpeg="frame", reply="reply", tokens="tokens", logits="scores",
                          scores=19, slices="slices", server=server, prepare_ms=0))
    return dict(settings={}, gap_ms=200, prompt="prompt", mlx="version", mlx_vlm="version",
                model_config="config", turns=turns)


class PrefillComparisonTests(unittest.TestCase):
    def compare(self, a, b, **kwargs):
        with redirect_stderr(io.StringIO()):
            return compare_prefill(a, b, **kwargs)

    def test_excludes_diagnostic_runs_in_either_order(self):
        a = report([190, 191])
        b = report([189, 188])
        b["summary"] = {"trace_prefill": True}
        with self.assertRaisesRegex(ValueError, "untraced"):
            self.compare(a, b)
        del b["summary"]
        b["turns"][2]["prefill_calls"] = []
        with self.assertRaisesRegex(ValueError, "untraced"):
            self.compare(b, a)

    def test_optional_budget_uses_frame_counts(self):
        a = report([190] * 131 + [204.268] + [210] * 6)
        b = report([199.999] * 138)
        b["turns"][0]["server"]["prefill_ms"] = 900
        default = self.compare(a, b)
        self.assertNotIn("budget_200_ms", default)
        result = self.compare(a, b, budget=True)
        budget = result.pop("budget_200_ms")
        self.assertEqual(budget, result["by_rows"][0].pop("budget_200_ms"))
        self.assertEqual(default, result)
        self.assertEqual(budget["reference"]["prefill_saving_ms"],
                         {"90%": 0, "95%": 4.269, "100%": 10.001})
        self.assertEqual(budget["candidate"]["prefill_saving_ms"],
                         {"90%": 0, "95%": 0, "100%": 0})

    def test_budget_counts_strict_queue_crossings(self):
        a = report([199.998, 199.999, 200])
        b = copy.deepcopy(a)
        for t in b["turns"][2:]:
            t["server"]["queue_ms"] = .001
            t["prepare_ms"] = 500
        result = self.compare(a, b, budget=True)["budget_200_ms"]
        self.assertEqual(result["reference"]["lost_to_queue"], 0)
        self.assertEqual(result["candidate"]["lost_to_queue"], 1)
        self.assertEqual(result["candidate"]["prefill_saving_ms"]["100%"], .001)
        self.assertEqual(result["candidate"]["prefill_with_queue_saving_ms"]["100%"], .002)

    def test_budget_preserves_complete_groups_on_missing_queue(self):
        a = report([195, 201])
        b = copy.deepcopy(a)
        b["turns"][3]["server"]["input_tokens"] += 1
        del b["turns"][3]["server"]["queue_ms"]
        result = self.compare(a, b, budget=True)
        budget = result["budget_200_ms"]
        self.assertIsNone(budget["candidate"]["lost_to_queue"])
        self.assertIsNone(budget["candidate"]["prefill_with_queue_saving_ms"])
        self.assertEqual(budget["reference"]["prefill_with_queue_saving_ms"]["95%"], 1.001)
        first, second = [g["budget_200_ms"]["candidate"] for g in result["by_rows"]]
        self.assertEqual(first["prefill_with_queue_saving_ms"]["95%"], 0)
        self.assertIsNone(second["lost_to_queue"])
        self.assertEqual(second["prefill_saving_ms"]["95%"], 1.001)

    def test_shared_budget_caps_each_stage_and_rounds_up(self):
        # Each tuple lists active, queue, preparation and required saving per stage.
        for active, queue, prepare, needed in [
            (199.999, 0, 203, 0), (200, 0, 204, .001),
            (200, .002, .001, .002), (204.320, 1.891, 205, 4.321),
            (199, 5, 1, 3.001), (201, 3, 0, 4.001),
            (1, 205, 10, 5.001), (0, 201, 1, None),
        ]:
            with self.subTest(active=active, queue=queue, prepare=prepare):
                a = report([active])
                a["turns"][2]["server"]["queue_ms"] = queue
                a["turns"][2]["prepare_ms"] = prepare
                result = self.compare(a, a, budget=True)["budget_200_ms"]["reference"]
                self.assertEqual(result["optimistic_shared_saving_ms"]["100%"], needed)

    def test_shared_budget_ranks_per_frame_and_keeps_unattainable_slides(self):
        a = report([200] * 19 + [1])
        for t in a["turns"][2:-1]:
            t["server"]["queue_ms"] = 1
            t["prepare_ms"] = 3
        a["turns"][-1]["server"]["queue_ms"] = 250
        result = self.compare(a, a, budget=True)["budget_200_ms"]["reference"]
        self.assertEqual(result["optimistic_shared_saving_ms"],
                         {"90%": .501, "95%": .501, "100%": None})

    def test_shared_budget_requires_both_measurements_in_each_group(self):
        a = report([201, 202])
        b = copy.deepcopy(a)
        b["turns"][3]["server"]["input_tokens"] += 1
        del a["turns"][2]["prepare_ms"]
        del b["turns"][3]["server"]["queue_ms"]
        result = self.compare(a, b, budget=True)
        for side in ("reference", "candidate"):
            self.assertIsNone(result["budget_200_ms"][side]["optimistic_shared_saving_ms"])
        first, second = [g["budget_200_ms"] for g in result["by_rows"]]
        self.assertIsNone(first["reference"]["optimistic_shared_saving_ms"])
        self.assertEqual(second["reference"]["optimistic_shared_saving_ms"]["95%"], 2.001)
        self.assertEqual(first["candidate"]["optimistic_shared_saving_ms"]["95%"], 1.001)
        self.assertIsNone(second["candidate"]["optimistic_shared_saving_ms"])

    def test_pair_before_median_and_exclude_startup(self):
        a = report([199.999, 201, 200, 300, 420])
        b = report([200, 199.999, 200, 301, 201])
        b["turns"][0]["server"]["prefill_ms"] = 900
        b["summary"] = dict(gpu_accounting=dict(other_gpu_ms_per_second=440, unmatched_clients=2))
        result = self.compare(a, b)
        self.assertEqual(result["slides"], 5)
        self.assertEqual(result["prefill"], dict(
            reference=dict(p50_ms=201, p95_ms=396, under_200_ms=1),
            candidate=dict(p50_ms=200, p95_ms=281, under_200_ms=1),
            median_delta_ms=0, faster=2, tied=1, slower=2, gained_under_200_ms=1, lost_under_200_ms=1))
        self.assertIsNone(result["reference"]["other_gpu_ms_per_second"])
        self.assertEqual(result["candidate"]["other_gpu_ms_per_second"], 440)
        self.assertEqual(result["candidate"]["unmatched_clients"], 2)

    def test_queue_and_preparation_thresholds(self):
        a = report([199.999])
        b = copy.deepcopy(a)
        a["turns"][2]["server"]["queue_ms"] = .001
        b["turns"][2]["prepare_ms"] = .001
        result = self.compare(a, b)
        self.assertEqual(result["prefill"]["tied"], 1)
        self.assertEqual(result["prefill_with_queue"]["gained_under_200_ms"], 1)
        self.assertEqual(result["prefill_with_preparation"]["lost_under_200_ms"], 1)
        self.assertEqual(result["prefill_with_queue"]["median_delta_ms"], -.001)
        self.assertEqual(result["prefill_with_preparation"]["median_delta_ms"], .001)

    def test_loopback_rounding_and_queue_ties(self):
        a = report([199.998, 200, 200.002, 201.999])
        b = copy.deepcopy(a)
        a["turns"][2]["server"]["queue_ms"] = .001
        b["turns"][2]["server"]["prefill_ms"] = 199.999
        for turn in a["turns"]:
            turn.update(wall_ms=350, interreply_ms=550, gap_ms=200, prepared_tokens=0, encode_ms=2)
            turn["server"].update(decode_ms=35, vision_ms=90, server_total_ms=349)
        result = self.compare(a, b)
        self.assertEqual(result["prefill_with_queue"]["tied"], 4)
        summary = summarize(a["turns"])
        for scope in ("prefill", "prefill_with_queue", "prefill_with_preparation"):
            for key, value in result[scope]["reference"].items():
                self.assertEqual(value, summary[scope][key])

    def test_suffix_pairs_with_missing_data(self):
        a = report([210, 220, 230])
        b = report([200, 199.999, 210])
        a["turns"][-1]["server"]["cached_prefix_tokens"] = 3088
        b["turns"][2]["server"]["cached_prefix_tokens"] = 2192
        del b["turns"][2]["server"]["queue_ms"]
        del b["turns"][3]["prepare_ms"]
        result = self.compare(a, b)
        self.assertIsNone(result["prefill_with_queue"])
        self.assertIsNone(result["prefill_with_preparation"])
        groups = result["by_rows"]
        self.assertEqual([(g["reference_rows"], g["candidate_rows"]) for g in groups],
                         [(0, 895), (895, 895), (895, 896)])
        self.assertEqual(groups[1]["prefill_with_queue"]["faster"], 1)
        self.assertIsNone(groups[2]["prefill_with_queue"])
        del b["turns"][2]["server"]["input_tokens"]
        self.assertIsNone(self.compare(a, b)["by_rows"])

    def test_check_even_startup_before_reporting(self):
        a = report([198])
        for field, value in [("scores", 18), ("logits", "changed"), ("jpeg", "changed"),
                             ("reply", "changed"), ("tokens", "changed")]:
            with self.subTest(field=field), self.assertRaises(SystemExit):
                b = copy.deepcopy(a)
                b["turns"][0][field] = value
                self.compare(a, b)
        with self.assertRaises(SystemExit):
            self.compare(a, dict(a, gap_ms=0))

    def test_reject_invalid_measurements(self):
        for field, value in [("prefill_ms", float("nan")), ("queue_ms", -1), ("cached_prefix_tokens", 3090)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                a = report([200])
                a["turns"][2]["server"][field] = value
                self.compare(a, report([200]))
        with self.assertRaises(ValueError):
            self.compare(report([]), report([]))
        with self.assertRaises(ValueError):
            self.compare({}, {})
