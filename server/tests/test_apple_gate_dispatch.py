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
