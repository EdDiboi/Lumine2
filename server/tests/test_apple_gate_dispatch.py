"""Exercise the real MLP launch selection without constructing Metal buffers."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def _load(setting):
    calls = []

    def kernel(*, name, **spec):
        def run(**options):
            calls.append((name, options))
            return [SimpleNamespace(shape=shape, dtype=dtype)
                    for shape, dtype in zip(options["output_shapes"], options["output_dtypes"], strict=True)]
        return run

    class Linear(dict):
        def __init__(self, n, k):
            super().__init__()
            self.weight = SimpleNamespace(shape=(n, k), dtype=mx.bfloat16)

    mx, nn = ModuleType("mlx.core"), ModuleType("mlx.nn")
    mx.bfloat16 = object()
    mx.fast = SimpleNamespace(metal_kernel=kernel)
    nn.Linear = Linear
    modules = {"mlx": ModuleType("mlx"), "mlx.core": mx, "mlx.nn": nn, "sash": ModuleType("sash")}
    src = Path(__file__).resolve().parents[1] / "sash"
    with patch.dict(sys.modules, modules), patch.dict(os.environ):
        os.environ.pop("LUMINE_PREFILL_GATE", None)
        if setting is not None:
            os.environ["LUMINE_PREFILL_GATE"] = setting
        sys.modules["sash.apple_affine"] = SimpleNamespace(**runpy.run_path(str(src / "apple_affine.py")))
        ops = SimpleNamespace(**runpy.run_path(str(src / "apple_dense.py")))
    mlp = SimpleNamespace(gate_proj=Linear(12288, 4096), up_proj=Linear(12288, 4096),
                          down_proj=Linear(4096, 12288))
    return ops, mlp, calls


class GateDispatchTests(unittest.TestCase):
    def test_schedule(self):
        for setting in (None, "0", "1", "depth32", "rectangular", "strided", "paired", "square",
                        "depth32_rolling", "rolling_square", "depth64_shared", "unknown"):
            ops, mlp, calls = _load(setting)
            bf = ops.mx.bfloat16
            lut = SimpleNamespace(shape=(65536,), dtype=bf)
            for rows in (894, 895, 896, 897, 912, 1791, 1792):
                for wide in (False, True):
                    with self.subTest(setting=setting, rows=rows, wide=wide):
                        x = SimpleNamespace(shape=(1, rows, 4096), dtype=bf, ndim=3)
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with schedule.measure(rows):
                            result = ops.dense_mlp(mlp, x, lut, x)
                        self.assertEqual(result.shape, x.shape)
                        self.assertIs(result.dtype, bf)
                        (_, pack), (name, gate), (_, down) = calls
                        tm = 3 if 897 <= rows <= 912 else 4
                        tiles = (rows + 16 * tm - 1) // (16 * tm)
                        pipeline = 895 <= rows <= 912
                        threads = 256 if wide and rows != 894 else 64 if pipeline else 128
                        mode = setting if rows in (895, 896) and not wide else None
                        expected = "prefill_panel_dense_gate_pipeline" if pipeline else "prefill_panel_dense_gate"
                        groups = tiles * 768
                        template = [("TM", 2 if rows <= 896 else tm)]
                        if pipeline:
                            template.append(("TILES", tiles))
                        if mode in ("depth32", "paired", "square"):
                            expected = "prefill_gate_depth32"
                            height, width = {"depth32": (1, 1), "paired": (1, 2), "square": (2, 2)}[mode]
                            template = [("BLOCK_ROWS", height), ("BLOCK_COLS", width)]
                            if mode == "square":
                                threads = 128
                        elif mode in ("depth32_rolling", "rolling_square"):
                            expected = "prefill_refill_depth32"
                            side = 2 if mode == "rolling_square" else 1
                            template = [("BLOCK_ROWS", side), ("BLOCK_COLS", side)]
                            if side == 2:
                                threads = 128
                        elif mode == "depth64_shared":
                            expected = "prefill_shared_depth64"
                            template = [("TM", 4), ("TILES", 14)]
                        elif mode == "strided":
                            expected, template = "prefill_strided_gate", []
                        elif mode == "rectangular":
                            expected, template, groups = "prefill_rectangular_gate", [], 56 * 128
                        self.assertEqual(name, expected)
                        self.assertEqual(gate["template"], template)
                        self.assertEqual(gate["threadgroup"], (threads, 1, 1))
                        self.assertEqual(gate["grid"], (groups * 32, 1, 1))
                        self.assertEqual(pack["output_shapes"], [(tiles, 256, tm, 32, 8)])
                        self.assertEqual(gate["output_shapes"], [(tiles, 768, tm, 32, 8)])
                        self.assertIs(gate["inputs"][1], mlp.gate_proj.weight)
                        self.assertIs(gate["inputs"][2], mlp.up_proj.weight)
                        self.assertIs(gate["inputs"][3], lut)
                        self.assertEqual(down["inputs"][0].shape, gate["output_shapes"][0])
                        self.assertIs(down["inputs"][1], mlp.down_proj.weight)

    def test_invalid_inputs_do_not_launch(self):
        for setting in ("depth32", "rectangular", "strided", "paired", "square",
                        "depth32_rolling", "rolling_square", "depth64_shared"):
            ops, mlp, calls = _load(setting)
            x = SimpleNamespace(shape=(1, 895, 4096), dtype=ops.mx.bfloat16, ndim=3)
            lut = SimpleNamespace(shape=(65536,), dtype=x.dtype)
            with ops.PanelSchedule().measure(895):
                self.assertIsNone(ops.dense_mlp(mlp, x, None, x))
                self.assertIsNone(ops.dense_mlp(mlp, x, lut, None))
                mlp.gate_proj["bias"] = object()
                self.assertIsNone(ops.dense_mlp(mlp, x, lut, x))
            self.assertEqual(calls, [])


class OutputDispatchTests(unittest.TestCase):
    def test_full_output_tiles(self):
        kernels = {"fixed": "prefill_fixed_output", "depth32": "prefill_depth32_output",
                   "depth32_rolling": "prefill_rolling_output", "rolling_square": "prefill_rolling_output"}
        for setting in ("", "unknown", *kernels):
            with patch.dict(os.environ, LUMINE_PREFILL_OUTPUT=setting):
                ops, _, calls = _load("depth32")
            bf = ops.mx.bfloat16
            weight = SimpleNamespace(shape=(4096, 4096), dtype=bf)
            packed = SimpleNamespace(shape=(14, 256, 4, 32, 8), dtype=bf)
            for rows in (895, 896):
                for channels in ((), (4096,), (16, 128)):
                    src = SimpleNamespace(shape=(1, rows, *channels))
                    for wide in (False, True):
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with self.subTest(setting=setting, rows=rows, channels=channels, wide=wide):
                            with schedule.measure(rows):
                                y = ops._linear_output(packed, weight, src, 64)
                            (name, options), = calls
                            selected = setting in kernels and not wide
                            side = 2 if selected and setting == "rolling_square" else 1
                            template = ([("BLOCK_ROWS", side), ("BLOCK_COLS", side)] if selected else
                                        [("K", 4096), ("N", 4096), ("TM", 4)])
                            self.assertEqual(name, kernels[setting] if selected else "prefill_panel_dense_linear")
                            self.assertEqual(options["grid"], (57344, 1, 1))
                            self.assertEqual(options["threadgroup"], (64 * side, 1, 1))
                            self.assertEqual(options["template"], template)
                            self.assertEqual(options["inputs"], [packed, weight, src])
                            self.assertEqual(y.shape, (1, rows, 4096))
                            self.assertIs(y.dtype, bf)

    def test_partial_panels_and_other_products(self):
        with patch.dict(os.environ, LUMINE_PREFILL_OUTPUT="rolling_square"):
            ops, _, calls = _load(None)
        bf = ops.mx.bfloat16

        def check(rows=895, threads=64, shape=(14, 256, 4, 32, 8), width=4096, k=4096, dtype=bf, weight=bf):
            x = SimpleNamespace(shape=shape, dtype=dtype)
            w = SimpleNamespace(shape=(width, k), dtype=weight)
            src = SimpleNamespace(shape=(1, rows, width))
            calls.clear()
            ops._linear_output(x, w, src, threads)
            (name, options), = calls
            self.assertEqual(name, "prefill_panel_dense_linear")
            self.assertEqual(options["template"], [("K", k), ("N", width), ("TM", shape[2])])
            self.assertEqual(options["threadgroup"], (threads, 1, 1))

        check(894)
        check(897, shape=(19, 256, 3, 32, 8))
        check(1792, shape=(28, 256, 4, 32, 8))
        check(threads=128)
        check(threads=256)
        check(k=12288, shape=(14, 768, 4, 32, 8))
        check(width=8192)
        check(shape=(14, 255, 4, 32, 8))
        check(dtype=object())
        check(weight=object())
