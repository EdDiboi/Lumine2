"""Timing and parity checks for saved HTTP replay data. No server or model required."""
import os
import plistlib
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiment.benchmark_apple_loopback import (
    arguments, check, check_joint, check_mlp, gpu_interval, gpu_sample, joint_request, mlp_request, requested_prefill,
    summarize, trace_prefill,
)


class PrefillOptionTests(unittest.TestCase):
    def test_paired_mlp_request_and_trace(self):
        argv = ["loopback", "--model-path", ".", "--frames-dir", ".", "--output", "unused.json", "--require-mlp"]
        for mode in ("transpose", "transpose_rolling", "feed2", "feed4", "rows2", "rows4",
                     "rows_wide", "rows_high", "rows_wide_keys", "rows_high_keys", "slab64", "slab64_shared"):
            label = mode + ("/64" if mode in ("feed2", "rows2", "slab64", "slab64_shared") else "/128")
            down = label if mode.startswith(("rows", "slab")) else "transpose/64"
            env = {"LUMINE_PREFILL_MLP": mode}
            with patch.dict(os.environ, env, clear=True), patch("sys.argv", argv):
                self.assertTrue(arguments().trace_prefill)
                self.assertEqual(mlp_request(requested_prefill()), mode)
            for other in ("LUMINE_PREFILL_GATE", "LUMINE_PREFILL_DOWN"):
                with patch.dict(os.environ, {**env, other: "unknown"}, clear=True), self.assertRaises(ValueError):
                    mlp_request(requested_prefill())
            panel = dict(rows=895, gate={label: 32}, down={down: 32})
            turns = [dict(index=0, prefill_calls=[dict(rows=1297), panel, dict(panel, rows=896)])]
            self.assertEqual(check_mlp(turns, mode), 2)
            for stage, key in (("gate", label), ("down", down)):
                for wrong in ({}, {key: 31}, {key: 32.0}, {"normal/64": 32}, {key: 32, "normal/64": 1}):
                    with patch.dict(panel, {stage: wrong}), self.assertRaises(ValueError):
                        check_mlp(turns, mode)
            with self.assertRaises(ValueError):
                check_mlp([dict(index=1, prefill_calls=[dict(rows=912)])], mode)
        with patch.dict(os.environ, {"LUMINE_PREFILL_MLP": "other"}, clear=True), self.assertRaises(ValueError):
            mlp_request(requested_prefill())

    def test_requested_schedules(self):
        for gate, split, label in (("rectangular", "1", "direct"), ("depth32", "shared", "shared"),
                                   ("strided", "1", "direct"), ("paired", "1", "direct"),
                                   ("square", "shared", "shared"), ("depth64_shared", "1", "direct"),
                                   ("depth32", "k32", "k32"), ("depth32_rolling", "k32", "k32"),
                                   ("dual32", "k32_right", "k32_right"),
                                   ("depth32_rolling", "k32_front", "k32_front"),
                                   ("depth32_rolling", "k32_both", "k32_both"),
                                   ("depth32_rolling", "k32_right", "k32_right"),
                                   ("rolling_square", "k32_right", "k32_right"),
                                   ("rolling_reverse", "k32_right", "k32_right"),
                                   ("packed_square", "k32_right", "k32_right"),
                                   ("packed_reverse", "k32_right", "k32_right"),
                                   ("rolling_square", "k32_quartet", "k32_quartet"),
                                   ("rolling_square", "k32_quartet16", "k32_quartet16")):
            with self.subTest(gate=gate, split=split), patch.dict(
                    os.environ, clear=True, LUMINE_PREFILL_GATE=gate, LUMINE_SPLIT_Z=split, LUMINE_QUERY_PANELS="1"):
                self.assertEqual(requested_prefill(), dict(gate=gate, output="default", split_z=label, query_panels=True,
                                                          compact_gate=False, inline_v=False))

    def test_joint_request(self):
        for mode in ("1", "pair", "shared", "span16", "packed16", "xor16", "head", "zip", "decay",
                     "ctrl16", "ctrl32", "packet",
                     "", "0", "unknown", "xor8", "span32"):
            with self.subTest(mode=mode), patch.dict(os.environ, clear=True, LUMINE_GDN_JOINT=mode):
                expected = {"1": "single", "pair": "pair", "shared": "shared",
                            "span16": "span16", "packed16": "packed16", "xor16": "xor16",
                            "head": "head", "zip": "zip", "decay": "decay",
                            "ctrl16": "ctrl16", "ctrl32": "ctrl32", "packet": "packet"}.get(mode)
                self.assertEqual(requested_prefill().get("joint"), expected)

    def test_right_v_request(self):
        for mode in ("1", "quartet", "quartet16", "", "0", "unknown"):
            with self.subTest(mode=mode), patch.dict(os.environ, clear=True, LUMINE_GDN_RIGHT_V=mode):
                expected = {"1": "right", "quartet": "quartet", "quartet16": "quartet16"}.get(mode)
                self.assertEqual(requested_prefill().get("right_v"), expected)

    def test_full_k32_request(self):
        for setting in ("0", "1", "true"):
            with self.subTest(setting=setting), patch.dict(os.environ, clear=True, LUMINE_GDN_FULL_K32=setting):
                self.assertEqual(requested_prefill().get("full_k32"), True if setting == "1" else None)

    def test_inline_v_request_with_split_z(self):
        for mode in ("shared", "k32", "k32_front", "k32_both", "k32_right", "k32_quartet", "k32_quartet16"):
            with self.subTest(mode=mode), patch.dict(os.environ, LUMINE_GDN_RAW_V="1", LUMINE_SPLIT_Z=mode, clear=True):
                options = requested_prefill()
                self.assertTrue(options["inline_v"])
                self.assertEqual(options["split_z"], mode)

    def test_output_setting_is_independent_of_gate(self):
        for value in ("fixed", "depth32", "depth32_rolling", "rolling_square", "unknown"):
            with self.subTest(value=value), patch.dict(os.environ, clear=True, LUMINE_PREFILL_OUTPUT=value):
                options = requested_prefill()
                self.assertEqual(options["gate"], "default")
                self.assertEqual(options["output"], value if value != "unknown" else "default")

    def test_down_setting_is_independent_of_output(self):
        valid = ("fixed", "depth32_rolling", "strip1", "strip4", "strip8")
        for value in (*valid, "depth32", "rolling_square", "strip0", "strip2", "strip16"):
            with self.subTest(value=value), patch.dict(
                    os.environ, clear=True, LUMINE_PREFILL_OUTPUT="depth32", LUMINE_PREFILL_DOWN=value):
                options = requested_prefill()
                self.assertEqual(options["output"], "depth32")
                if value in valid:
                    self.assertEqual(options["down"], value)
                else:
                    self.assertNotIn("down", options)

    def test_compact_gate_requests_joint_projection(self):
        with patch.dict(os.environ, LUMINE_QUERY_PANELS="compact", clear=True):
            self.assertEqual(requested_prefill(), dict(gate="default", output="default", split_z="default",
                                                      query_panels=True,
                                                      compact_gate=True, inline_v=False))

    def test_unknown_values_are_omitted(self):
        for value in (None, "", "0", "unrecognized"):
            with self.subTest(value=value), patch.dict(os.environ, clear=True):
                if value is not None:
                    for key in ("LUMINE_PREFILL_GATE", "LUMINE_PREFILL_DOWN", "LUMINE_SPLIT_Z",
                                "LUMINE_QUERY_PANELS", "LUMINE_GDN_RAW_V"):
                        os.environ[key] = value
                self.assertEqual(requested_prefill(), dict(gate="default", output="default", split_z="default",
                                                          query_panels=False,
                                                          compact_gate=False, inline_v=False))


class JointVerificationTests(unittest.TestCase):
    def test_diagnostic_enables_tracing(self):
        argv = ["loopback", "--model-path", ".", "--frames-dir", ".", "--output", "unused.json", "--require-joint"]
        env = {"LUMINE_PACKED_PREFILL": "1", "LUMINE_GDN_JOINT": "pair"}
        with patch("sys.argv", argv), patch.dict(os.environ, env, clear=True), patch("pathlib.Path.exists", return_value=False):
            args = arguments()
            self.assertTrue(args.require_joint)
            self.assertTrue(args.trace_prefill)

    def test_reject_unavailable_combinations(self):
        env = {"LUMINE_PACKED_PREFILL": "1", "LUMINE_GDN_JOINT": "shared"}
        for key, value in (("LUMINE_PACKED_PREFILL", "0"), ("LUMINE_GDN_JOINT", "single"),
                           ("LUMINE_SPLIT_Z", "0"), ("LUMINE_SPLIT_Z", "k32"), ("LUMINE_GDN_RAW_V", "1"),
                           ("LUMINE_GDN_RIGHT_V", "quartet")):
            with self.subTest(key=key, value=value), patch.dict(os.environ, dict(env, **{key: value}), clear=True):
                with self.assertRaises(ValueError):
                    joint_request(requested_prefill())

    def test_every_full_panel_is_checked(self):
        for mode in ("single", "pair", "shared", "span16", "packed16", "xor16", "head", "zip", "decay",
                     "ctrl16", "ctrl32", "packet"):
            a = dict(rows=895, joint={mode: 23})
            b = dict(a, rows=896)
            turns = [dict(index=1, prefill_calls=[dict(rows=901), a]), dict(index=2, prefill_calls=[b])]
            self.assertEqual(check_joint(turns, mode, False), 2)
            with self.assertRaises(ValueError):
                check_joint(turns, mode, True)
            a["full_k32"] = b["full_k32"] = {"right": 23}
            self.assertEqual(check_joint(turns, mode, True), 2)
            for wrong in ({}, {mode: 22}, {mode: 24}, {mode: 23, "other": 1}, {"other": 23}):
                b["joint"] = wrong
                with self.assertRaisesRegex(ValueError, "frame 2"):
                    check_joint(turns, mode, True)

    def test_reject_empty_diagnostic(self):
        for calls in ([], [dict(rows=894)], [dict(rows=896)], [dict(rows=895, joint={})]):
            with self.assertRaises(ValueError):
                check_joint([dict(index=1, prefill_calls=calls)], "pair", False)


class PrefillTraceTests(unittest.TestCase):
    def setUp(self):
        def kernel(**kwargs):
            return kwargs

        def build(*args, **kwargs):
            return kernel

        self.dense = SimpleNamespace(_gate=kernel, _gate_pipeline=kernel, _depth_gate=kernel, _dual_gate=kernel,
                                     _rolling_depth32=kernel, _shared_depth64=kernel,
                                     _reverse_gate=kernel, _packed_gate=kernel, _packed_reverse_gate=kernel,
                                     _strided_gate=kernel, _rect_gate=kernel, _linear=kernel,
                                     _output_fixed=kernel, _output_depth32=kernel, _output_rolling=kernel)
        self.gdn = SimpleNamespace(_coupled_projection=build, _coupled_projection_k32=build,
                                   _finish_recurrence=build)
        self.original = vars(self.dense).copy(), vars(self.gdn).copy()

        class Base:
            def _prefill_chunks(inner, ids, embeddings, positions, cache, start, stop, need_hidden, image):
                return self.work(ids, embeddings, positions, cache, start, stop, need_hidden, image)

        self.base = Base
        self.backend = trace_prefill(Base, self.dense, self.gdn)()
        self.args = (object(), object(), object(), object(), 1, 896, False, object())

    def tearDown(self):
        self.assertEqual((vars(self.dense), vars(self.gdn)), self.original)

    def test_count_chosen_kernels_and_restore_factories(self):
        def run(*args):
            self.assertEqual(args, self.args)
            for _ in range(2):
                self.dense._rolling_depth32(template=[("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)],
                                            threadgroup=(128, 1, 1))
            self.dense._gate_pipeline(template=[], threadgroup=(256, 1, 1))
            self.dense._dual_gate(template=[("TM", 2), ("TILES", 14)], threadgroup=(128, 1, 1))
            self.dense._packed_gate(template=[], threadgroup=(128, 1, 1))
            self.dense._packed_reverse_gate(template=[], threadgroup=(128, 1, 1))
            self.dense._reverse_gate(template=[], threadgroup=(128, 1, 1))
            self.dense._output_rolling(template=[("BLOCK_ROWS", 1), ("BLOCK_COLS", 1)],
                                       threadgroup=(64, 1, 1))
            for k, n in ((4096, 4096), (12288, 4096), (4096, 8192)):
                self.dense._linear(template=[("K", k), ("N", n)], threadgroup=(256, 1, 1))
            self.gdn._coupled_projection(False, raw_v=True)(inputs=[])
            self.gdn._coupled_projection_k32()(inputs=[])
            self.gdn._finish_recurrence("1")(inputs=[])
            self.gdn._finish_recurrence("k32_quartet16")(inputs=[])
            self.gdn._finish_recurrence("k32")
            return self.dense._depth_gate(template=[("BLOCK_ROWS", 1), ("BLOCK_COLS", 2)],
                                          threadgroup=(64, 1, 1))

        self.work = run
        self.backend.prefill_calls = []
        result = self.backend._prefill_chunks(*self.args)
        self.assertEqual(result["threadgroup"], (64, 1, 1))
        self.assertEqual(self.backend.prefill_calls, [
            dict(rows=895, gate={"rolling_square/128": 2, "pipeline/256": 1, "paired/64": 1, "dual32/128": 1,
                                 "packed_square/128": 1, "packed_reverse/128": 1, "rolling_reverse/128": 1},
                 output={"depth32_rolling/64": 1, "normal/256": 1},
                 split_front={"direct_raw_v": 1, "k32": 1}, split_tail={"direct": 1, "k32_quartet16": 1})])
        self.work = lambda *args: None
        self.backend._prefill_chunks(*self.args)
        self.assertEqual(self.backend.prefill_calls[1], dict(rows=895, gate={}, output={}, split_front={}, split_tail={}))

    def test_full_k32_counts_invocations_and_restores_factory(self):
        def run(*args):
            self.gdn._full_z_kernel("left")
            self.gdn._full_z_kernel("inline")(inputs=[])
            return self.gdn._full_z_kernel("right")(inputs=[42])

        build = self.gdn._finish_recurrence
        with patch.object(self.gdn, "_FULL_K32", True, create=True), \
                patch.object(self.gdn, "_full_z_kernel", build, create=True):
            self.work = run
            backend = trace_prefill(self.base, self.dense, self.gdn)()
            backend.prefill_calls = []
            self.assertEqual(backend._prefill_chunks(*self.args), {"inputs": [42]})
            self.assertEqual(backend.prefill_calls[0]["full_k32"], {"inline": 1, "right": 1})
            self.work = lambda *args: None
            backend._prefill_chunks(*self.args)
            self.assertEqual(backend.prefill_calls[1]["full_k32"], {})
            self.assertIs(self.gdn._full_z_kernel, build)

    def test_joint_trace_counts_one_full_z_and_no_left_projection(self):
        for mode in ("pair", "packet"):
            with self.subTest(mode=mode):
                self._check_joint_trace(mode)

    def _check_joint_trace(self, mode):
        def build(mode, depth):
            return lambda **kwargs: kwargs

        def run(*args):
            self.gdn._joint_z_kernel("single", True)
            return self.gdn._joint_z_kernel(mode, True)(inputs=[42])

        with patch.object(self.gdn, "_FULL_K32", True, create=True), \
                patch.object(self.gdn, "_full_z_kernel", self.gdn._finish_recurrence, create=True), \
                patch.object(self.gdn, "_JOINT", mode, create=True), \
                patch.object(self.gdn, "_joint_z_kernel", build, create=True):
            self.work = run
            backend = trace_prefill(self.base, self.dense, self.gdn)()
            backend.prefill_calls = []
            self.assertEqual(backend._prefill_chunks(*self.args), {"inputs": [42]})
            self.assertEqual(backend.prefill_calls[0]["joint"], {mode: 1})
            self.assertEqual(backend.prefill_calls[0]["full_k32"], {"right": 1})
            self.work = lambda *args: None
            backend._prefill_chunks(*self.args)
            self.assertEqual(backend.prefill_calls[1]["joint"], {})
            self.assertEqual(backend.prefill_calls[1]["full_k32"], {})
            self.work = lambda *args: self.gdn._joint_z_kernel(mode, False)(inputs=[])
            backend._prefill_chunks(*self.args)
            self.assertEqual(backend.prefill_calls[2]["joint"], {mode: 1})
            self.assertEqual(backend.prefill_calls[2]["full_k32"], {})
            self.assertIs(self.gdn._joint_z_kernel, build)

    def test_right_v_counts_only_calls_and_reports_depth(self):
        def build(mode, depth):
            return lambda **kwargs: kwargs

        def run(*args):
            self.gdn._right_z_kernel("right", False)
            return self.gdn._right_z_kernel("quartet", depth)(inputs=[42])

        for depth in (True, False):
            with patch.object(self.gdn, "_FULL_K32", depth, create=True), \
                    patch.object(self.gdn, "_full_z_kernel", self.gdn._finish_recurrence, create=True), \
                    patch.object(self.gdn, "_RIGHT_V", "quartet", create=True), \
                    patch.object(self.gdn, "_right_z_kernel", build, create=True):
                self.work = run
                backend = trace_prefill(self.base, self.dense, self.gdn)()
                backend.prefill_calls = []
                self.assertEqual(backend._prefill_chunks(*self.args), {"inputs": [42]})
                self.assertEqual(backend.prefill_calls[0]["right_v"], {"quartet": 1})
                self.assertEqual(backend.prefill_calls[0].get("full_k32"), {"right": 1} if depth else None)
                self.work = lambda *args: None
                backend._prefill_chunks(*self.args)
                self.assertEqual(backend.prefill_calls[1]["right_v"], {})
                self.assertIs(self.gdn._right_z_kernel, build)

    def test_paired_trace_restores_dispatch_tables(self):
        kernel = self.dense._gate
        names = ("rows2", "rows4", "rows_wide", "rows_high", "rows_wide_keys", "rows_high_keys",
                 "slab64", "slab64_shared")
        original = dict.fromkeys(names, kernel)
        gates, downs = original.copy(), original.copy()
        for mode in names:
            threads = 64 if mode in ("rows2", "slab64", "slab64_shared") else 128
            key = "_slab" if mode.startswith("slab") else "_row"
            tables = {key + "_gates": gates, key + "_down": downs}

            def run(*args):
                gates[mode](threadgroup=(threads, 1, 1))
                downs[mode](threadgroup=(threads, 1, 1))
                if fail:
                    raise RuntimeError("test interruption")

            self.work = run
            with patch.multiple(self.dense, create=True, _prefill_mlp=mode, _down_fixed=kernel,
                                _down_rolling=kernel, _down_strip=kernel, **tables):
                backend = trace_prefill(self.base, self.dense, self.gdn)()
                backend.prefill_calls = []
                fail = False
                backend._prefill_chunks(*self.args)
                for stage in ("gate", "down"):
                    self.assertEqual(backend.prefill_calls[0][stage], {f"{mode}/{threads}": 1})
                fail = True
                with self.assertRaises(RuntimeError):
                    backend._prefill_chunks(*self.args)
                self.assertEqual(len(backend.prefill_calls), 1)
                self.assertEqual(gates, original)
                self.assertEqual(downs, original)

    def test_paired_trace_restores_both_projections_on_failure(self):
        kernel = self.dense._gate
        original = dict.fromkeys(("transpose", "transpose_rolling", "feed2", "feed4"), kernel)
        gates = original.copy()
        for mode in original:
            threads = 64 if mode == "feed2" else 128

            def run(*args):
                self.dense._transpose_gates[mode](threadgroup=(threads, 1, 1))
                self.dense._transpose_down(threadgroup=(64, 1, 1))
                if fail:
                    raise RuntimeError("test interruption")

            self.work = run
            with patch.multiple(self.dense, create=True, _prefill_mlp=mode, _transpose_gates=gates,
                                _transpose_down=kernel, _down_fixed=kernel, _down_rolling=kernel, _down_strip=kernel):
                backend = trace_prefill(self.base, self.dense, self.gdn)()
                backend.prefill_calls = []
                fail = False
                backend._prefill_chunks(*self.args)
                self.assertEqual(backend.prefill_calls[0]["gate"], {f"{mode}/{threads}": 1})
                self.assertEqual(backend.prefill_calls[0]["down"], {"transpose/64": 1})
                fail = True
                with self.assertRaises(RuntimeError):
                    backend._prefill_chunks(*self.args)
                self.assertEqual(len(backend.prefill_calls), 1)
                self.assertEqual(gates, original)
                self.assertIs(self.dense._transpose_down, kernel)

    def test_down_trace_distinguishes_selected_kernel_and_fallback(self):
        def run(*args):
            template = [("STRIP", int(mode[-1]))] if attr == "_down_strip" else []
            getattr(self.dense, attr)(template=template, threadgroup=(64, 1, 1))
            for k in (4096, 12288):
                self.dense._linear(template=[("K", k), ("N", 4096)], threadgroup=(128, 1, 1))

        self.work = run
        for mode, attr in (("fixed", "_down_fixed"), ("depth32_rolling", "_down_rolling"),
                           ("strip1", "_down_strip"), ("strip4", "_down_strip"), ("strip8", "_down_strip")):
            with self.subTest(mode=mode), patch.dict(vars(self.dense), _prefill_down=mode,
                                                    _down_fixed=self.dense._linear, _down_rolling=self.dense._linear,
                                                    _down_strip=self.dense._linear):
                original = vars(self.dense).copy()
                backend = trace_prefill(self.base, self.dense, self.gdn)()
                backend.prefill_calls = []
                backend._prefill_chunks(*self.args)
                self.assertEqual(backend.prefill_calls[0]["down"], {f"{mode}/64": 1, "normal/128": 1})
                self.assertEqual(backend.prefill_calls[0]["output"], {"normal/128": 1})
                self.assertEqual(vars(self.dense), original)

    def test_no_wrappers_outside_generation(self):
        def run(*args):
            self.assertEqual((vars(self.dense), vars(self.gdn)), self.original)
            return args[0]

        self.work = run
        self.assertIs(self.backend._prefill_chunks(*self.args), self.args[0])
        self.assertIsNone(self.backend.prefill_calls)

    def test_restore_after_interruption(self):
        def interrupt(*args):
            self.dense._gate_pipeline(threadgroup=(256, 1, 1))
            raise RuntimeError("interrupted")

        self.work = interrupt
        self.backend.prefill_calls = []
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.backend._prefill_chunks(*self.args)
        self.assertEqual(self.backend.prefill_calls, [])


class GPUAccountingTests(unittest.TestCase):
    @staticmethod
    def snapshot(*rows):
        clients = [dict(IORegistryEntryID=entry, IOUserClientCreator=f"pid {pid}, example",
                        AppUsage=[dict(accumulatedGPUTime=value) for value in values])
                   for entry, pid, values in rows]
        with patch.object(subprocess, "check_output", return_value=plistlib.dumps(clients)):
            return gpu_sample()[1]

    def test_split_by_client_and_drop_identities(self):
        pid = os.getpid()
        a = self.snapshot((11, pid, [10, 20]), (12, pid, [12]), (13, pid + 1, [20]), (14, pid + 2, []))
        b = self.snapshot((13, pid + 1, [500_000_020]), (12, pid, [100_000_012]), (11, pid, [10, 400_000_020]))
        self.assertEqual(gpu_interval((0, a), (2_000_000_000, b)), dict(
            interval_ms=2000, replay_gpu_ms=500, other_gpu_ms=500, other_gpu_ms_per_second=250,
            unmatched_clients=0))

    def test_ignore_resets_and_clients_that_join_or_leave(self):
        a = {(1, True): 0, (2, False): 100, (3, False): 80}
        b = {(1, True): 900_000_000, (2, False): 30, (4, False): 900_000_000}
        stats = gpu_interval((1, a), (1_000_000_001, b))
        self.assertEqual(stats["unmatched_clients"], 3)
        self.assertEqual(stats["other_gpu_ms"], 0)
        self.assertEqual(stats["replay_gpu_ms"], 900)

    def test_missing_or_unsupported_counters_are_unavailable(self):
        for data in (b"invalid", b"<?xml version='1.0'?><plist>", plistlib.dumps({}),
                     plistlib.dumps([dict(AppUsage=[{}])])):
            with self.subTest(data=data), patch.object(subprocess, "check_output", return_value=data):
                self.assertIsNone(gpu_sample())
        for exc in (PermissionError(), subprocess.TimeoutExpired("ioreg", 3)):
            with patch.object(subprocess, "check_output", side_effect=exc):
                self.assertIsNone(gpu_sample())
        sample = (2, {(1, True): 10})
        for missing in (None, (1, {}), (1, {(1, False): 10}), (1, {(1, True): 20}), sample):
            self.assertIsNone(gpu_interval(missing, sample))


class LoopbackReportTests(unittest.TestCase):
    @staticmethod
    def sample(preparation, active, wait=None):
        server = dict(prefill_ms=active, decode_ms=30, vision_ms=100, server_total_ms=132 + active)
        if wait is not None:
            server["queue_ms"] = wait
        wall = server["server_total_ms"] + (wait or 0) + 3
        return dict(wall_ms=wall, interreply_ms=200 + wall, gap_ms=200,
                    prepare_ms=preparation, prepared_tokens=900 if preparation else 0,
                    encode_ms=1, server=server)

    def test_compute_per_turn_before_taking_percentiles(self):
        turns = [self.sample(0, 700), self.sample(0, 350),
                 self.sample(240, 210, 40), self.sample(220, 250, 20), self.sample(200, 235, 0)]
        result = summarize(turns)
        self.assertEqual(result["slides"], 3)
        self.assertEqual(result["prepared_slides"], 3)
        self.assertEqual(result["prefill"]["p50_ms"], 235)
        self.assertEqual(result["queue"]["p50_ms"], 20)
        self.assertEqual(result["prefill_with_queue"]["p50_ms"], 250)
        self.assertEqual(result["prefill_with_preparation"]["p50_ms"], 450)
        self.assertEqual(result["p50_ms"], 385)
        self.assertEqual(result["interreply"]["p50_ms"], 585)

    def test_older_reports_have_an_unknown_queue_duration(self):
        result = summarize([self.sample(0, 450)] * 3)
        self.assertIsNone(result["queue"])
        self.assertIsNone(result["prefill_with_queue"])
        self.assertIsNone(result["prefill_by_rows"])
        self.assertEqual(result["prepared_slides"], 0)
        self.assertEqual(result["prefill_with_preparation"], result["prefill"])

    def test_strict_prefill_target_counts_each_scope_after_startup(self):
        turns = [self.sample(0, 10, 0), self.sample(0, 40, 0),
                 self.sample(50, 199.999, 0.001), self.sample(0, 200, 0),
                 self.sample(1, 195, 3), self.sample(30, 180, 2)]
        result = summarize(turns)
        self.assertEqual(result["slides"], 4)
        self.assertEqual(result["prefill"]["under_200_ms"], 3)
        self.assertEqual(result["prefill_with_queue"]["under_200_ms"], 2)
        self.assertEqual(result["prefill_with_preparation"]["under_200_ms"], 1)
        self.assertEqual(result["over_200_ms"], 4)

    def test_uncached_rows_separate_cache_hits_and_keep_queue_boundaries(self):
        turns = [self.sample(0, 700), self.sample(0, 350)]
        for cached, active, wait in [(2192, 200, None), (2193, 199.999, 0.001),
                                     (3088, 1, 0), (2193, 197, 2)]:
            turn = self.sample(0, active, wait)
            turn["server"].update(input_tokens=3088, cached_prefix_tokens=cached)
            turns.append(turn)
        result = summarize(turns)
        self.assertEqual(result["slides"], 4)
        self.assertIsNone(result["prefill_with_queue"])
        groups = result["prefill_by_rows"]
        self.assertEqual([(g["rows"], g["slides"]) for g in groups], [(0, 1), (895, 2), (896, 1)])
        self.assertEqual(groups[1]["prefill"]["under_200_ms"], 2)
        self.assertEqual(groups[1]["prefill_with_queue"]["under_200_ms"], 1)
        self.assertEqual(groups[2]["prefill"]["under_200_ms"], 0)
        self.assertIsNone(groups[2]["prefill_with_queue"])
        del turns[-1]["server"]["cached_prefix_tokens"]
        self.assertIsNone(summarize(turns)["prefill_by_rows"])

    def test_preparation_by_active_rows_uses_each_actual_gap(self):
        turns = [self.sample(300, 700), self.sample(300, 350)]
        for rows, prepared, duration, gap in [
            (896, 897, 199, 198), (896, 910, 201, 201), (896, 0, 0, 200),
            (895, 896, 198, 200), (1792, 0, 0, 0),
        ]:
            turn = self.sample(duration, 190, 0)
            turn.update(prepared_tokens=prepared, gap_ms=gap)
            turn["server"].update(input_tokens=1297 + prepared + rows,
                                  cached_prefix_tokens=1297 + prepared)
            turns.append(turn)
        short, long, direct = summarize(turns)["prefill_by_rows"]
        self.assertEqual(short["preparation"]["over_gap"], 0)
        self.assertEqual(long["slides"], 3)
        self.assertEqual(long["preparation"], dict(
            slides=2, min_rows=897, max_rows=910, over_gap=1, mean_ms=200, p50_ms=200, p95_ms=200.9))
        self.assertEqual(long["queue"]["p50_ms"], 0)
        self.assertIsNone(direct["preparation"])

    def test_reject_different_gap_reply_and_score_count(self):
        turn = dict(index=10, reply="a", scores=123)
        original = dict(gap_ms=200, turns=[turn])
        with self.assertRaisesRegex(SystemExit, "gaps"):
            check(dict(original, gap_ms=0), original)
        for field, value, message in (("reply", "b", "HTTP reply"), ("scores", 0, "score count")):
            with self.subTest(field=field), self.assertRaisesRegex(SystemExit, message):
                check(dict(original, turns=[dict(turn, **{field: value})]), original)
