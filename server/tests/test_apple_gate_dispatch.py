"""Exercise the real MLP launch selection without constructing Metal buffers."""

import os
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


def _load(setting, *, down=None, paired=None):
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
        os.environ.pop("LUMINE_PREFILL_MLP", None)
        if paired is not None:
            os.environ["LUMINE_PREFILL_MLP"] = paired
        os.environ.pop("LUMINE_PREFILL_DOWN", None)
        if down is not None:
            os.environ["LUMINE_PREFILL_DOWN"] = down
        os.environ.pop("LUMINE_PREFILL_GATE", None)
        if setting is not None:
            os.environ["LUMINE_PREFILL_GATE"] = setting
        sys.modules["sash.apple_affine"] = SimpleNamespace(**runpy.run_path(str(src / "apple_affine.py")))
        ops = SimpleNamespace(**runpy.run_path(str(src / "apple_dense.py")))
    mlp = SimpleNamespace(gate_proj=Linear(12288, 4096), up_proj=Linear(12288, 4096),
                          down_proj=Linear(4096, 12288))
    return ops, mlp, calls


class GateDispatchTests(unittest.TestCase):
    def test_cooperative_gate_requires_matching_normalization_and_down(self):
        for mode in ("feed2", "feed4", "rows2", "rows4", "rows_wide", "rows_high",
                     "rows_wide_keys", "rows_high_keys"):
            threads = 64 if mode in ("feed2", "rows2") else 128
            large = mode.startswith("rows_")
            linear = mode.startswith("rows")
            first = "prefill_rows_flat" + mode[-1] if linear else "prefill_tensor_" + mode
            last = "prefill_rows_read" + mode[-1] if linear else "prefill_ordered_directdown"
            if large:
                first = "prefill_two_axes_" + mode.removeprefix("rows_")
                last = "prefill_rows_read4"
            for gate, down in ((None, None), ("unknown", None), (None, "fixed")):
                ops, mlp, calls = _load(gate, down=down, paired=mode)
                bf = ops.mx.bfloat16
                lut = SimpleNamespace(shape=(65536,), dtype=bf)
                norm = SimpleNamespace(weight=SimpleNamespace(shape=(4096,), dtype=bf), eps=1e-6)
                for rows in (894, 895, 896, 897):
                    x = SimpleNamespace(shape=(1, rows, 4096), dtype=bf, ndim=3)
                    for wide, fused in ((False, True), (True, True), (False, False)):
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with self.subTest(mode=mode, gate=gate, down=down, rows=rows, wide=wide, fused=fused):
                            with schedule.measure(rows):
                                result = ops.dense_mlp(mlp, x, lut, x, norm=norm if fused else None)
                            self.assertEqual(result.shape, x.shape)
                            (prepare, p), (left, a), (right, b) = calls
                            active = fused and not wide and rows in (895, 896) and not gate and not down
                            self.assertEqual(prepare == "prefill_dense_residual_rows", active)
                            self.assertEqual(left.startswith(("prefill_tensor_", "prefill_rows_", "prefill_two_axes_")), active)
                            self.assertEqual(right.startswith(("prefill_ordered_", "prefill_rows_")), active)
                            if active:
                                self.assertEqual((left, right), (first, last))
                                self.assertEqual(p["template"], [])
                                self.assertEqual(p["output_shapes"], [x.shape, (896, 4096)])
                                self.assertEqual(p["grid"], (458752, 1, 1))
                                self.assertEqual(a["inputs"][0].shape, (896, 4096))
                                self.assertEqual(a["template"], [])
                                self.assertEqual(a["grid"], (172032 if large else 344064, 1, 1))
                                self.assertEqual(a["threadgroup"], (threads, 1, 1))
                                shape = (896, 12288) if linear else (14, 768, 4, 32, 8)
                                self.assertEqual(b["inputs"][0].shape, shape)
                                self.assertEqual(b["grid"], (114688 if linear else 57344, 1, 1))
                                self.assertEqual(b["threadgroup"], (threads if linear else 64, 1, 1))

    def test_slab_gate_requires_its_matching_down(self):
        layouts = (("slab64", "pairdirect"), ("slab64_shared", "pairstaged"),
                   ("exchange64", "exchange2"), ("exchange96", "exchange3"), ("exchange128", "exchange4"))
        for mode, reader in layouts:
            for gate, down in ((None, None), ("dual32", None), (None, "fixed"), (None, "unknown")):
                ops, mlp, calls = _load(gate, down=down, paired=mode)
                bf = ops.mx.bfloat16
                lut = SimpleNamespace(shape=(65536,), dtype=bf)
                norm = SimpleNamespace(weight=SimpleNamespace(shape=(4096,), dtype=bf), eps=1e-6)
                for rows in (894, 895, 896, 897):
                    x = SimpleNamespace(shape=(1, rows, 4096), dtype=bf, ndim=3)
                    for wide, fused in ((False, True), (False, False), (True, True)):
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with self.subTest(mode=mode, rows=rows, wide=wide, fused=fused, gate=gate, down=down):
                            with schedule.measure(rows):
                                result = ops.dense_mlp(mlp, x, lut, x, norm=norm if fused else None)
                            self.assertEqual(result.shape, x.shape)
                            _, (left, a), (right, b) = calls
                            active = rows in (895, 896) and not wide and not gate and not down
                            self.assertEqual(left == "prefill_k64_pairgate", active)
                            self.assertEqual(right.startswith("prefill_k64_"), active)
                            if active:
                                self.assertEqual(right, "prefill_k64_" + reader)
                                self.assertEqual(a["template"], [("TM", 2), ("TILES", 14)])
                                self.assertEqual(b["template"], [])
                                self.assertEqual(a["inputs"][0].shape, (14, 256, 4, 32, 8))
                                self.assertEqual(a["output_shapes"], [(14, 3, 64, 4, 4, 32, 8)])
                                self.assertEqual(b["inputs"][0].shape, a["output_shapes"][0])
                                self.assertEqual((a["grid"][0], b["grid"][0]), (344064, 57344))
                                for call in (a, b):
                                    self.assertEqual(call["threadgroup"], (64, 1, 1))

    def test_transposed_tiles_stay_inside_the_pair(self):
        for mode, label in (("transpose", "swap32"), ("transpose_rolling", "swaphead")):
            for gate, down in ((None, None), ("dual32", None), (None, "fixed"), (None, "unknown")):
                ops, mlp, calls = _load(gate, down=down, paired=mode)
                bf = ops.mx.bfloat16
                lut = SimpleNamespace(shape=(65536,), dtype=bf)
                norm = SimpleNamespace(weight=SimpleNamespace(shape=(4096,), dtype=bf), eps=1e-6)
                for rows in (894, 895, 896, 897, 1792):
                    for wide in (False, True):
                        x = SimpleNamespace(shape=(1, rows, 4096), dtype=bf, ndim=3)
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with self.subTest(mode=mode, gate=gate, down=down, rows=rows, wide=wide):
                            with schedule.measure(rows):
                                result = ops.dense_mlp(mlp, x, lut, x, norm=norm if rows % 2 else None)
                            self.assertEqual(result.shape, x.shape)
                            _, (left, a), (right, b) = calls
                            if wide or rows not in (895, 896) or gate or down:
                                self.assertFalse(left.startswith("prefill_ordered_"))
                                self.assertFalse(right.startswith("prefill_ordered_"))
                                if gate and not wide and rows in (895, 896):
                                    self.assertEqual(left, "prefill_dual32_gate")
                                if down == "fixed" and not wide and rows in (895, 896):
                                    self.assertEqual(right, "prefill_down_sums_fixed")
                                continue
                            self.assertEqual(left, "prefill_ordered_" + label)
                            self.assertEqual(right, "prefill_ordered_directdown")
                            self.assertEqual(a["template"], [("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)])
                            self.assertEqual(b["template"], [])
                            self.assertEqual(a["grid"], (344064, 1, 1))
                            self.assertEqual(b["grid"], (57344, 1, 1))
                            self.assertEqual(a["threadgroup"], (128, 1, 1))
                            self.assertEqual(b["threadgroup"], (64, 1, 1))
                            self.assertIs(a["inputs"][1], mlp.gate_proj.weight)
                            self.assertIs(a["inputs"][2], mlp.up_proj.weight)
                            self.assertIs(a["inputs"][3], lut)
                            self.assertEqual(b["inputs"][0].shape, (14, 768, 4, 32, 8))
                            self.assertIs(b["inputs"][1], mlp.down_proj.weight)
                            if rows % 2:
                                self.assertIsNot(b["inputs"][2], x)
                            else:
                                self.assertIs(b["inputs"][2], x)

    def test_schedule(self):
        for setting in (None, "0", "1", "depth32", "rectangular", "strided", "paired", "square",
                        "depth32_rolling", "rolling_square", "dual32", "depth64_shared", "unknown"):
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
                        elif mode == "dual32":
                            expected, threads = "prefill_dual32_gate", 128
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
                        "depth32_rolling", "rolling_square", "dual32", "depth64_shared"):
            ops, mlp, calls = _load(setting)
            x = SimpleNamespace(shape=(1, 895, 4096), dtype=ops.mx.bfloat16, ndim=3)
            lut = SimpleNamespace(shape=(65536,), dtype=x.dtype)
            with ops.PanelSchedule().measure(895):
                self.assertIsNone(ops.dense_mlp(mlp, x, None, x))
                self.assertIsNone(ops.dense_mlp(mlp, x, lut, None))
                mlp.gate_proj["bias"] = object()
                self.assertIsNone(ops.dense_mlp(mlp, x, lut, x))
            self.assertEqual(calls, [])


class PackedGateTests(unittest.TestCase):
    def setUp(self):
        self.ops, self.mlp, self.calls = _load("packed_reverse")
        self.mx = self.ops.mx
        self.mx.gpu = object()
        self.mx.default_device = lambda: self.mx.gpu
        self.mx.eval = lambda *args: None
        self.layers = [SimpleNamespace(mlp=self.mlp)]
        self.model = SimpleNamespace(execution_layers=self.layers)
        self.costs = []

        def fits(cost):
            self.costs.append(cost)
            return True

        self.compact = SimpleNamespace(_supported=lambda: True, _fits=fits)
        loaded = patch.dict(sys.modules, {"sash": ModuleType("sash"), "sash.apple_compact": self.compact})
        loaded.start()
        self.addCleanup(loaded.stop)
        linear = type(self.mlp.gate_proj)
        self.layers.extend(SimpleNamespace(mlp=SimpleNamespace(
            gate_proj=linear(12288, 4096), up_proj=linear(12288, 4096))) for _ in range(31))
        for layer in self.layers:
            for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                proj.training = False
                proj.weight.nbytes = 96 << 20
        self.settings = self.ops.dense_mlp.__globals__

        def tile(weight):
            return SimpleNamespace(source=weight, shape=weight.shape, dtype=weight.dtype)

        self.settings["_tile_gate_weight"] = tile

    def project(self, mode, rows=895, wide=False):
        self.settings["_prefill_gate"] = mode
        self.calls.clear()
        x = SimpleNamespace(shape=(1, rows, 4096), dtype=self.mx.bfloat16, ndim=3)
        lut = SimpleNamespace(shape=(65536,), dtype=x.dtype)
        schedule = self.ops.PanelSchedule()
        schedule.wide = wide
        with schedule.measure(rows):
            self.ops.dense_mlp(self.mlp, x, lut, x)
        _, (kernel, gate), (down, linear) = self.calls
        self.assertEqual(down, "prefill_panel_dense_linear")
        self.assertIs(linear["inputs"][1], self.mlp.down_proj.weight)
        self.assertEqual(linear["threadgroup"], (256 if wide else 64, 1, 1))
        return kernel, gate

    def test_pack_and_select(self):
        self.assertEqual(self.project("packed_reverse")[0], "prefill_panel_dense_gate_pipeline")
        self.assertTrue(self.ops.initialize_gate_tiles(self.model))
        self.assertTrue(self.ops.initialize_gate_tiles(self.model))
        self.assertEqual(self.costs, [6 << 30])
        for rows in (895, 896):
            for mode, name in (("packed_square", "prefill_square_pack"),
                               ("packed_reverse", "prefill_square_pack_reverse"),
                               ("rolling_reverse", "prefill_square_reverse")):
                for wide in (False, True):
                    kernel, gate = self.project(mode, rows, wide)
                    self.assertEqual(kernel, "prefill_panel_dense_gate_pipeline" if wide else name)
                    self.assertEqual(gate["grid"], (344064, 1, 1))
                    self.assertEqual(gate["threadgroup"], (256 if wide else 128, 1, 1))
                    if not wide:
                        self.assertEqual(gate["template"], [("BLOCK_ROWS", 2), ("BLOCK_COLS", 2)])
                    for projection, value in zip((self.mlp.gate_proj, self.mlp.up_proj), gate["inputs"][1:3]):
                        if wide or mode == "rolling_reverse":
                            self.assertIs(value, projection.weight)
                        else:
                            self.assertIs(value.source, projection.weight)
        for rows_outside in (894, 897):
            self.assertNotIn(self.project("packed_reverse", rows_outside)[0],
                             ("prefill_square_pack", "prefill_square_pack_reverse"))

    def test_replaced_weights_and_training(self):
        for projection in (self.mlp.gate_proj, self.mlp.up_proj):
            self.assertTrue(self.ops.initialize_gate_tiles(self.model))
            projection.weight = SimpleNamespace(**vars(projection.weight))
            kernel, args = self.project("packed_square")
            self.assertEqual(kernel, "prefill_panel_dense_gate_pipeline")
            self.assertIs(args["inputs"][1], self.mlp.gate_proj.weight)
            self.assertIs(args["inputs"][2], self.mlp.up_proj.weight)
            self.assertNotIn("_prefill_gate_tiles", vars(self.mlp))
            self.assertTrue(self.ops.initialize_gate_tiles(self.model))
            projection.training = True
            self.assertEqual(self.project("packed_square")[0], "prefill_panel_dense_gate_pipeline")
            self.assertFalse(self.ops.initialize_gate_tiles(self.model))
            projection.training = False
        self.assertEqual(self.costs, [6 << 30] + [192 << 20] * 3)

    def test_startup_guards_and_allocation_failure(self):
        self.settings["_prefill_gate"] = "rolling_reverse"
        self.assertFalse(self.ops.initialize_gate_tiles(self.model))
        self.settings["_prefill_gate"] = "packed_square"
        self.assertFalse(self.ops.initialize_gate_tiles(SimpleNamespace(execution_layers=self.layers[:-1])))
        self.assertFalse(self.costs)
        self.compact._fits = lambda cost: False
        self.assertFalse(self.ops.initialize_gate_tiles(self.model))
        self.compact._fits = lambda cost: True
        count = 0

        def fail(*weights):
            nonlocal count
            count += 1
            if count == 16:
                raise MemoryError

        self.mx.eval = fail
        self.assertFalse(self.ops.initialize_gate_tiles(self.model))
        self.assertEqual(count, 16)
        self.assertTrue(all("_prefill_gate_tiles" not in vars(layer.mlp) for layer in self.layers))


class DownDispatchTests(unittest.TestCase):
    def test_down_schedule(self):
        strips = {"strip1": 1, "strip4": 4, "strip8": 8}
        kernels = {"fixed": "prefill_down_sums_fixed", "depth32_rolling": "prefill_down_sums_loop",
                   **dict.fromkeys(strips, "prefill_down_strip")}
        for setting in (None, "unknown", "strip0", "strip2", "strip16", *kernels):
            with patch.dict(os.environ, LUMINE_PREFILL_OUTPUT="rolling_square"):
                ops, _, calls = _load("rolling_square", down=setting)
            bf = ops.mx.bfloat16
            for rows in (895, 896):
                for wide in (False, True):
                    with self.subTest(setting=setting, rows=rows, wide=wide):
                        packed = SimpleNamespace(shape=(14, 768, 4, 32, 8), dtype=bf)
                        weight = SimpleNamespace(shape=(4096, 12288), dtype=bf)
                        src = SimpleNamespace(shape=(1, rows, 4096), dtype=bf)
                        schedule = ops.PanelSchedule()
                        schedule.wide = wide
                        calls.clear()
                        with schedule.measure(rows):
                            y = ops._linear_output(packed, weight, src, 64)
                        (name, args), = calls
                        selected = setting in kernels and not wide
                        self.assertEqual(name, kernels[setting] if selected else "prefill_panel_dense_linear")
                        template = [] if selected else [("K", 12288), ("N", 4096), ("TM", 4)]
                        if selected and setting in strips:
                            template = [("STRIP", strips[setting])]
                        self.assertEqual(args["template"], template)
                        self.assertEqual(args["grid"], (57344, 1, 1))
                        self.assertEqual(args["threadgroup"], (64, 1, 1))
                        self.assertEqual(args["inputs"], [packed, weight, src])
                        self.assertEqual(y.shape, src.shape)
                        self.assertIs(y.dtype, bf)

    def test_down_fallbacks(self):
        for setting in ("fixed", "depth32_rolling", "strip1", "strip4", "strip8"):
            with self.subTest(setting=setting):
                self._check_down_fallbacks(setting)

    def _check_down_fallbacks(self, setting):
        ops, _, calls = _load(None, down=setting)
        bf = ops.mx.bfloat16

        def check(rows=895, threads=64, shape=(14, 768, 4, 32, 8), dims=(4096, 12288),
                  dtype=bf, weights=bf, residual=bf, channels=4096):
            x = SimpleNamespace(shape=shape, dtype=dtype)
            w = SimpleNamespace(shape=dims, dtype=weights)
            src = SimpleNamespace(shape=(1, rows, channels), dtype=residual)
            calls.clear()
            with ops.PanelSchedule().measure(rows):
                ops._linear_output(x, w, src, threads)
            (name, args), = calls
            self.assertEqual(name, "prefill_panel_dense_linear")
            self.assertEqual(args["threadgroup"], (threads, 1, 1))
            self.assertEqual(args["template"], [("K", dims[1]), ("N", dims[0]), ("TM", shape[2])])

        for rows in (894, 897, 912, 1791, 1792):
            check(rows=rows)
        for threads in (32, 128, 256):
            check(threads=threads)
        check(shape=(13, 768, 4, 32, 8))
        check(shape=(14, 768, 2, 32, 8))
        check(shape=(14, 256, 4, 32, 8), dims=(4096, 4096))
        check(dims=(8192, 12288))
        check(dtype=object())
        check(weights=object())
        check(residual=object())
        check(channels=2048)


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
