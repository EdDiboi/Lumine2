"""Check inline V dispatch with shape-only arrays and recorded kernel calls."""

import os
import runpy
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


class _Array:
    def __init__(self, shape, dtype="bf16"):
        self.shape, self.dtype = shape, dtype

    def reshape(self, *shape):
        return _Array(shape, self.dtype)


class _Linear(dict):
    def __init__(self, channels):
        super().__init__()
        self.weight = _Array((channels, 4096))
        self._mixed_prefill_tiles = self.weight, _Array((4096, 4096))


def _run(rows, *, setting="1", split="", wide=False, stale=False, stale_z=False, bias=None, warm=(), full="", right="",
         joint="", training=False):
    calls = []

    def kernel(*, name, **spec):
        def launch(**options):
            outputs = [_Array(shape, dtype)
                       for shape, dtype in zip(options["output_shapes"], options["output_dtypes"])]
            calls.append(SimpleNamespace(name=name, spec=spec, outputs=outputs, **options))
            return outputs
        return launch

    mx, nn = ModuleType("mlx.core"), ModuleType("mlx.nn")
    mx.bfloat16, mx.float32 = "bf16", "fp32"
    mx.fast = SimpleNamespace(metal_kernel=kernel)
    mx.depends = lambda values, deps: values
    mx.concatenate = lambda halves, axis: _Array((1, 32, 128, 128), mx.float32)
    nn.Linear = _Linear
    delta = SimpleNamespace(_compute_g_beta=None, gated_delta_update=None)
    modules = {"mlx": ModuleType("mlx"), "mlx.core": mx, "mlx.nn": nn,
               "mlx_vlm.models.qwen3_5.gated_delta": delta}
    with patch.dict(sys.modules, modules), patch.dict(os.environ, LUMINE_SPLIT_Z=split, LUMINE_GDN_FULL_K32=full):
        os.environ["LUMINE_GDN_RIGHT_V"] = right
        os.environ["LUMINE_GDN_JOINT"] = joint
        os.environ.pop("LUMINE_GDN_RAW_V", None)
        if setting is not None:
            os.environ["LUMINE_GDN_RAW_V"] = setting
        for name in ("sash.apple_affine", "sash.apple_dense", "sash.apple_gdn"):
            sys.modules.pop(name, None)
        sys.modules["sash.apple_affine"] = SimpleNamespace(**runpy.run_module("sash.apple_affine"))
        dense = runpy.run_module("sash.apple_dense")
        dense["_panel_rows"] = lambda packed, n: _Array((1, n))
        sys.modules["sash.apple_dense"] = SimpleNamespace(**dense)
        ops = runpy.run_module("sash.apple_gdn")
        for mode in warm:
            ops["_finish_recurrence"](mode)
        ops["split_tail"] = lambda left, right: _Array((1, 3, 8192))

        conv = _Array((8192, 4, 1))
        gate = _Linear(32)
        gdn = SimpleNamespace(in_proj_qkv=_Linear(8192), in_proj_z=_Linear(4096), training=training,
                              in_proj_a=gate, in_proj_b=gate, A_log=_Array((32,)), dt_bias=_Array((32,)),
                              conv1d=SimpleNamespace(weight=conv), _lumine_conv=(conv, _Array((4, 8192))))
        if bias:
            getattr(gdn, bias)["bias"] = None
        if stale_z:
            gdn.in_proj_z.weight = _Array((4096, 4096))
        if stale:
            gdn.in_proj_qkv.weight = _Array((8192, 4096))
        tm = 3 if 897 <= rows <= 912 or 1793 <= rows <= 1808 else 4
        panel = _Array(((rows + 16 * tm - 1) // (16 * tm), 256, tm, 32, 8))
        schedule = dense["PanelSchedule"]()
        schedule.wide = wide
        with schedule.measure(rows):
            result = ops["split_update"](gdn, _Array((1, rows, 4096)), panel,
                                         _Array((1, 32, 128, 128), mx.float32),
                                         _Array((1, 3, 8192)), _Array((65536,)))
    return calls, result


class JointRecurrenceTests(unittest.TestCase):
    def test_canonical_qkv_and_cache(self):
        for n in (895, 896):
            for full, side in (("", "original"), ("1", "depth")):
                for mode, label in (("1", "single"), ("pair", "pair"), ("shared", "shared"),
                                    ("span16", "span16"), ("packed16", "packed16"), ("xor16", "xor16")):
                    with self.subTest(rows=n, full=full, mode=mode):
                        calls, (y, state, z, history) = _run(n, setting=None, full=full, joint=mode)
                        front, qk, body = calls
                        self.assertEqual(front.name, "prefill_panel_dense_qkv_activated")
                        self.assertEqual(dict(front.template), {"K": 4096, "N": 8192, "TM": 2})
                        self.assertEqual(front.grid, (118272, 1, 1))
                        self.assertEqual(front.threadgroup, (64, 1, 1))
                        raw, beta, g = front.outputs
                        self.assertEqual(raw.shape, (1, n, 8192))
                        self.assertEqual(qk.name, "lumine_gdn_full_qk")
                        self.assertEqual(dict(qk.template), {"FIRST": 0, "H": 32, "D": 4})
                        self.assertEqual(qk.grid, (114688, 1, 1))
                        self.assertEqual(qk.output_shapes, [(1, n, 16, 128)] * 2)
                        self.assertIs(qk.inputs[1], raw)
                        prefix = "prefill_window" if label.endswith("16") else "prefill_full_heads"
                        self.assertEqual(body.name, f"{prefix}_{side}_{label}")
                        self.assertEqual(body.grid, (75264, 1, 1))
                        self.assertEqual(body.threadgroup, (128 if mode == "1" else 256, 1, 1))
                        self.assertEqual(body.inputs[2:9],
                                         [*qk.outputs, qk.inputs[0], *qk.inputs[2:], g, beta])
                        self.assertIs(body.inputs[-1], raw)
                        self.assertEqual(body.output_shapes, [(1, n, 16, 128)] * 2 +
                                         [(1, 32, 128, 128), (1, n, 4096), (1, 3, 8192)])
                        self.assertEqual(body.output_dtypes, ["bf16", "bf16", "fp32", "bf16", "bf16"])
                        self.assertEqual(list(y), body.outputs[:2])
                        self.assertIs(state, body.outputs[2])
                        self.assertEqual(z.shape, (1, n, 32, 128))
                        self.assertIs(history, body.outputs[4])

    def test_head_order_operands(self):
        for n in (895, 896):
            for full, side in (("", "original"), ("1", "depth")):
                for mode in ("head", "zip", "decay", "ctrl16", "ctrl32"):
                    with self.subTest(rows=n, full=full, mode=mode):
                        calls, (y, state, z, tail) = _run(n, setting=None, full=full, joint=mode)
                        front, qk, body = calls
                        raw, beta, g = front.outputs
                        width = {"ctrl16": 16, "ctrl32": 32}.get(mode)
                        layout = "decay" if width else mode
                        self.assertEqual(qk.name, "prepare_recurrence_" + layout)
                        self.assertIs(qk.inputs[1], raw)
                        self.assertEqual(qk.grid, (114688, 1, 1))
                        self.assertEqual(qk.threadgroup, (128, 1, 1))
                        self.assertEqual(qk.inputs[4:], [g, beta] if layout == "decay" else [])
                        shapes = [(1, 16, n, 128)] * 2 if mode == "head" else [(1, 16, n, 32, 2, 4)]
                        types = ["bf16"] * len(shapes)
                        vectors = qk.outputs[:len(shapes)]
                        controls = [g, beta]
                        if layout == "decay":
                            controls = qk.outputs[1:]
                            shapes.append((1, 32, n, 2))
                            types.append("fp32")
                        self.assertEqual(qk.output_shapes, shapes)
                        self.assertEqual(qk.output_dtypes, types)
                        self.assertEqual(body.name, f"local_recurrence_{side}_{mode}")
                        self.assertEqual(body.grid, (75264, 1, 1))
                        self.assertEqual(body.threadgroup, (256, 1, 1))
                        self.assertEqual(body.inputs[2:-2],
                                         [*vectors, qk.inputs[0], *qk.inputs[2:4], *controls])
                        self.assertIs(body.inputs[-1], raw)
                        self.assertEqual(list(y), body.outputs[:2])
                        self.assertIs(state, body.outputs[2])
                        self.assertEqual(z.shape, (1, n, 32, 128))
                        self.assertIs(tail, body.outputs[4])
                        source = body.spec["source"]
                        self.assertIn("((h >> 1) * T + at) * 32u + lane", source)
                        self.assertEqual("float2 controls" in source, mode == "decay")
                        self.assertEqual(source.count("simd_shuffle(ctrl_reg."), 2 if width else 0)
                        if width:
                            owner = "lane < 16u" if width == 16 else "(t & 31u) == 0u"
                            self.assertIn(f"if ({owner} && t + lane < T)", source)
                            self.assertIn(f"ctrl_src = ushort(t & {width - 1}u)", source)
                            self.assertIn("[(first + h) * T + t + lane]", source)
                        self.assertEqual("uint4*)pairs" in source, mode != "head")

    def test_packet_projection_and_update(self):
        for n in (895, 896):
            for full, side in (("", "original"), ("1", "depth")):
                with self.subTest(rows=n, full=full):
                    calls, (y, state, z, tail) = _run(n, setting=None, full=full, joint="packet")
                    front, body = calls
                    self.assertEqual(front.name, "prefill_panel_dense_qkv_packet")
                    self.assertEqual(front.template, [("K", 4096), ("N", 8192), ("TM", 2)])
                    self.assertEqual(front.grid, (118272, 1, 1))
                    self.assertEqual(front.threadgroup, (64, 1, 1))
                    self.assertEqual(front.spec["output_names"], ["y", "control"])
                    self.assertEqual(front.output_shapes, [(1, n, 8192), (1, 32, n, 2)])
                    self.assertEqual(front.output_dtypes, ["bf16", "fp32"])
                    self.assertIn("control[index+i*uint(src_shape[1])*2u+1u] = float(val[i])", front.spec["source"])
                    self.assertIn("control[index+i*uint(src_shape[1])*2u] = result[i]", front.spec["source"])
                    raw, control = front.outputs
                    self.assertEqual(body.name, f"local_recurrence_{side}_packet")
                    self.assertEqual(body.spec["input_names"],
                                     ["x", "w", "vprev", "vweight", "vlut", "control", "initial", "raw"])
                    self.assertIs(body.inputs[0], front.inputs[0])
                    self.assertIs(body.inputs[5], control)
                    self.assertIs(body.inputs[-1], raw)
                    self.assertEqual(body.grid, (75264, 1, 1))
                    self.assertEqual(body.threadgroup, (256, 1, 1))
                    self.assertEqual(list(y), body.outputs[:2])
                    self.assertIs(state, body.outputs[2])
                    self.assertEqual(z.shape, (1, n, 32, 128))
                    self.assertIs(tail, body.outputs[4])
                    source = body.spec["source"]
                    self.assertIn("uint T = raw_shape[1]", source)
                    self.assertIn("t0 = t + 2u * sg", source)
                    self.assertIn("min(tx - 3u, T - 1u)", source)
                    self.assertIn("packed_qk[slot + 32u] = t0 + 1u < T ? word1 : word0", source)
                    self.assertEqual(source.count("threadgroup_barrier("), 2)
                    self.assertLess(source.index("packet[dt][j] = y"), source.index("if (t) threadgroup_barrier"))
                    self.assertLess(source.index("packed_qk[slot + 32u]"), source.rindex("threadgroup_barrier("))
                    self.assertEqual(source.count("simd_shuffle(ctrl_reg."), 2)

    def test_control_refills_across_qk_windows(self):
        for n in (895, 896):
            for width in (16, 32):
                with self.subTest(rows=n, width=width):
                    calls, _ = _run(n, setting=None, joint=f"ctrl{width}")
                    source = calls[-1].spec["source"]
                    start = source.index("for (uint t = 0; t < T; ++t)")
                    self.assertLess(source.index("float2 ctrl_reg = float2(0.0f)"), start)
                    refill = source.index("ctrl_reg = ((const device float2*)control)")
                    self.assertLess(source.index("if ((t & 15u) == 0u)", start), refill)
                    self.assertLess(refill, source.index("simd_shuffle(ctrl_reg.x, ctrl_src)"))
                    self.assertIn("(float(vt) - sum) * simd_shuffle(ctrl_reg.y, ctrl_src)", source)
                    # At 895 tokens the last refill has one unused sender.
                    # The 32-token mode must retain its upper half at t = 16 mod 32.
                    registers = [None] * 32
                    loaded = []
                    for t in range(n):
                        if t % 16 == 0:
                            for lane in range(32):
                                owner = lane < 16 if width == 16 else t % 32 == 0
                                if owner and t + lane < n:
                                    registers[lane] = t + lane
                                    loaded.append(t + lane)
                        self.assertEqual(registers[t & (width - 1)], t)
                    self.assertEqual(loaded, list(range(n)))

    def test_joint_query_windows(self):
        for mode in ("pair", "shared", "span16", "packed16", "xor16"):
            with self.subTest(mode=mode):
                calls, _ = _run(895, setting=None, joint=mode)
                source = calls[-1].spec["source"]
                if mode == "pair":
                    self.assertNotIn("threadgroup_barrier(", source)
                    continue
                self.assertEqual(source.count("threadgroup_barrier("), 2)
                self.assertIn("T - 1u", source)
                if mode != "shared":
                    self.assertIn("const uint tid = sg * 32u + lane;", source)
                if mode in ("shared", "span16"):
                    count = 256 if mode == "shared" else 512
                    for name in ("query", "key"):
                        self.assertIn(f"shared_{name}[{count}]", source)
                    self.assertNotIn("packed_qk", source)
                else:
                    self.assertIn("threadgroup uint4 packed_qk[512]", source)
                    self.assertNotIn("shared_key", source)
                    self.assertEqual("simd_shuffle_xor(own_pair" in source, mode == "xor16")
                    self.assertEqual(source.count("simd_shuffle(own_pair"), 2 if mode == "packed16" else 0)

    def test_joint_falls_back_before_projection(self):
        cases = [{"wide": True}, {"training": True}, {"stale": True}, {"stale_z": True},
                 {"bias": "in_proj_qkv"}, {"bias": "in_proj_z"}, {"bias": "in_proj_a"},
                 {"bias": "in_proj_b"}, {"setting": "1"}, {"right": "quartet"}, {"split": "1"},
                 {"split": "k32_right"}, {"split": "unknown"}]
        for n, choices in ((895, cases), (896, cases), (897, [{}]), (1792, [{}]), (1793, [{}])):
            for options in choices:
                with self.subTest(rows=n, options=options):
                    kwargs = {"setting": None, **options}
                    old, _ = _run(n, **kwargs)
                    for mode in ("shared", "span16", "packed16", "xor16", "head", "zip", "decay",
                                 "ctrl16", "ctrl32", "packet"):
                        new, _ = _run(n, joint=mode, **kwargs)
                        self.assertEqual([(c.name, c.spec, c.template, c.grid) for c in old],
                                         [(c.name, c.spec, c.template, c.grid) for c in new], mode)
        self.assertEqual(len(_run(896, setting=None, joint="unknown")[0]), 5)


class FullProjectionTests(unittest.TestCase):
    def test_full_products_keep_projection_shapes(self):
        for rows in (895, 896):
            for raw in (None, "1"):
                for wide in (False, True):
                    with self.subTest(rows=rows, raw=raw, wide=wide):
                        base, _ = _run(rows, setting=raw, wide=wide)
                        calls, (_, state, z, history) = _run(rows, setting=raw, wide=wide, full="1")
                        first = "inline" if raw else "left"
                        self.assertEqual(len(calls), 5)
                        self.assertEqual([op.name for op in calls[2::2]],
                                         [f"prefill_full32_{first}_direct", "prefill_full32_right_direct"])
                        for index, (old, new) in enumerate(zip(base, calls, strict=True)):
                            self.assertEqual((old.template, old.grid, old.threadgroup),
                                             (new.template, new.grid, new.threadgroup))
                            self.assertEqual((old.output_shapes, old.output_dtypes),
                                             (new.output_shapes, new.output_dtypes))
                            if index in (2, 4):
                                self.assertEqual(new.spec["input_names"], old.spec["input_names"])
                                self.assertEqual(new.spec["output_names"], old.spec["output_names"])
                                self.assertIn("32, 32, 32, false, true, true", new.spec["source"])
                            else:
                                self.assertEqual((old.name, old.spec), (new.name, new.spec))
                        self.assertIs(calls[3].inputs[1], calls[2].outputs[2])
                        self.assertEqual(calls[4].inputs[-3:], [calls[2].outputs[1], calls[0].outputs[0],
                                                               calls[2].outputs[2]])
                        self.assertIs(state, calls[4].outputs[1])
                        self.assertIs(history, calls[4].outputs[3])
                        self.assertEqual(z.shape, (1, rows, 32, 128))

    def test_right_convolution_reads_the_second_projection(self):
        for rows in (895, 896):
            for raw in (None, "1"):
                for full, side in (("", "original"), ("1", "depth")):
                    base, _ = _run(rows, setting=raw, full=full)
                    for mode in ("1", "quartet", "quartet16"):
                        with self.subTest(rows=rows, raw=raw, full=full, mode=mode):
                            calls, (y, state, z, tail) = _run(rows, setting=raw, full=full, right=mode)
                            self.assertEqual([c.spec for c in calls[:3]], [c.spec for c in base[:3]])
                            front, _, left, qk, cache = calls
                            kind = "right" if mode == "1" else mode
                            self.assertEqual(cache.name, f"prefill_full_z_{side}_{kind}")
                            self.assertEqual(qk.name, "lumine_gdn_left_qk")
                            self.assertEqual(dict(qk.template), {"FIRST": 16, "H": 16, "D": 4})
                            self.assertEqual(qk.output_shapes, [(1, rows, 8, 128)] * 2)
                            prev, other, weight, lut = qk.inputs
                            self.assertIs(other, left.outputs[2])
                            self.assertEqual(cache.inputs[2:7], [*qk.outputs, prev, weight, lut])
                            self.assertEqual(cache.inputs[-3:], [left.outputs[1], front.outputs[0], other])
                            self.assertEqual(cache.output_shapes, base[4].output_shapes)
                            self.assertEqual(cache.output_dtypes, base[4].output_dtypes)
                            self.assertEqual(cache.template, base[4].template)
                            self.assertEqual(cache.grid, base[4].grid)
                            self.assertIs(y[1], cache.outputs[0])
                            self.assertIs(state, cache.outputs[1])
                            self.assertIs(tail, cache.outputs[3])
                            self.assertEqual(z.shape, (1, rows, 32, 128))

    def test_unknown_right_mode_preserves_both_products(self):
        for full in ("", "1"):
            before, _ = _run(895, full=full)
            after, _ = _run(895, full=full, right="unknown")
            self.assertEqual([op.spec for op in before], [op.spec for op in after])

    def test_full_products_require_both_tiles_and_no_split(self):
        settings = [{}, {"stale": True}, {"stale_z": True}, {"bias": "in_proj_qkv"}, {"bias": "in_proj_z"}]
        settings.extend({"split": mode} for mode in ("1", "k32", "k32_both", "k32_quartet16", "unknown"))
        for n in (895, 896, 897, 1792):
            for options in settings:
                if n in (895, 896) and not options:
                    continue
                with self.subTest(n=n, options=options):
                    before, _ = _run(n, **options)
                    for full, right in (("1", ""), ("", "1"), ("1", "quartet"), ("1", "quartet16")):
                        after, _ = _run(n, full=full, right=right, **options)
                        self.assertEqual([(c.name, c.spec, c.template, c.grid) for c in before],
                                         [(c.name, c.spec, c.template, c.grid) for c in after])


class InlineVTests(unittest.TestCase):
    def test_left_only_and_cache_inputs(self):
        for rows in (895, 896):
            for wide in (False, True):
                with self.subTest(rows=rows, wide=wide):
                    calls, (y, final, z, tail) = _run(rows, wide=wide)
                    front, qk, left, right, cache = calls
                    self.assertEqual(front.threadgroup, (256 if wide else 64, 1, 1))
                    self.assertEqual([c.name for c in calls[1:]], [
                        "lumine_gdn_left_qk", "prefill_mixed_z_raw_left_v",
                        "lumine_gdn_head_conv", "prefill_mixed_z_cache"])
                    self.assertEqual(qk.output_shapes, [(1, rows, 8, 128)] * 2)
                    self.assertEqual(qk.grid, (((rows + 3) // 4) * 8 * 32, 1, 1))
                    self.assertEqual(dict(qk.template), {"FIRST": 0, "H": 16, "D": 4})
                    prev, raw, weight, lut = qk.inputs
                    self.assertIs(raw, front.outputs[0])
                    self.assertEqual(left.inputs[2:8], [*qk.outputs, raw, prev, weight, lut])
                    self.assertEqual(cache.inputs[-3:], [left.outputs[1], raw, left.outputs[2]])
                    self.assertIs(right.inputs[1], left.outputs[2])
                    self.assertEqual([part.shape for part in y], [(1, rows, 16, 128)] * 2)
                    self.assertEqual((final.shape, final.dtype), ((1, 32, 128, 128), "fp32"))
                    self.assertEqual(z.shape, (1, rows, 32, 128))
                    self.assertIs(tail, cache.outputs[3])

    def test_fallback(self):
        for rows, setting, stale in ((895, None, False), (896, "0", False), (895, "1", True),
                                     (897, "1", False), (1792, "1", False)):
            with self.subTest(rows=rows, setting=setting, stale=stale):
                calls, _ = _run(rows, setting=setting, stale=stale)
                self.assertEqual(calls[1].name, "lumine_gdn_head_conv")
                self.assertEqual(calls[2].name, "prefill_mixed_z")
                self.assertIs(calls[2].inputs[4], calls[1].outputs[2])
                if stale:
                    self.assertEqual(dict(calls[2].template)["ROW_TILES"], 0)

    def test_split_z_together_and_alone(self):
        for rows in (895, 896):
            modes = (("1", "split", "split"), ("shared", "shared", "shared"), ("k32", "split", "k32"),
                     ("k32_front", "k32", "split"), ("k32_both", "k32", "k32"))
            for split, front_mode, tail_mode in modes:
                for setting, bias in ((None, None), ("1", "in_proj_qkv"), ("1", "in_proj_z"), ("1", None)):
                    with self.subTest(rows=rows, split=split, raw=setting, bias=bias):
                        calls, (_, final, z, history) = _run(rows, split=split, setting=setting, bias=bias)
                        _, conv, left, right, tail = calls
                        inline = setting == "1" and not bias
                        suffix = "_raw_v" if inline else ""
                        self.assertEqual(conv.name, "lumine_gdn_left_qk" if inline else "lumine_gdn_head_conv")
                        self.assertEqual(left.name, f"prefill_{front_mode}_z_front{suffix}")
                        self.assertEqual(tail.name, f"prefill_{tail_mode}_z_tail")
                        self.assertEqual(left.threadgroup, (128, 1, 1))
                        self.assertEqual(tail.threadgroup, (128, 1, 1))
                        self.assertIs(tail.inputs[0], left.inputs[0])
                        self.assertIs(tail.inputs[1], left.inputs[2])
                        self.assertEqual((left.grid[0], tail.grid[0]), (65536, 45056))
                        self.assertEqual(left.inputs[3:5], conv.outputs[:2])
                        if inline:
                            prev, raw, weight, lut = conv.inputs
                            self.assertEqual(left.inputs[5:9], [raw, prev, weight, lut])
                            self.assertEqual(len(conv.outputs), 2)
                        else:
                            self.assertIs(left.inputs[5], conv.outputs[2])
                        self.assertIs(right.inputs[1], left.outputs[2])
                        self.assertEqual(tail.inputs[-3:], [left.outputs[1], conv.inputs[1], left.outputs[2]])
                        self.assertIs(final, tail.outputs[1])
                        self.assertIs(history, tail.outputs[2])
                        self.assertEqual(z, (left.outputs[3], tail.outputs[3]))
                        self.assertEqual([part.shape for part in z], [(1, rows, 16, 128)] * 2)

    def test_front_and_tail_can_be_selected_independently(self):
        for setting in (None, "1"):
            with self.subTest(inline=setting):
                runs = {m: _run(895, setting=setting, split=m)[0]
                        for m in ("1", "k32", "k32_front", "k32_both")}
                for a, b in (("1", "k32_front"), ("k32", "k32_both")):
                    self.assertEqual([job.spec for i, job in enumerate(runs[a]) if i != 2],
                                     [job.spec for i, job in enumerate(runs[b]) if i != 2])
                    self.assertNotEqual(runs[a][2].spec["source"], runs[b][2].spec["source"])
                for a, b in (("1", "k32"), ("k32_front", "k32_both")):
                    self.assertEqual([job.spec for job in runs[a][:-1]],
                                     [job.spec for job in runs[b][:-1]])
                    self.assertNotEqual(runs[a][-1].spec["source"], runs[b][-1].spec["source"])

    def test_right_v_and_cache_inputs(self):
        for mode in ("k32_right", "k32_quartet", "k32_quartet16"):
            for rows in (895, 896):
                for setting in (None, "1"):
                    for bias in (None, "in_proj_qkv", "in_proj_z"):
                        with self.subTest(rows=rows, mode=mode, left=setting, bias=bias):
                            ref, _ = _run(rows, split="k32", setting=setting, bias=bias)
                            calls, (y, state, z, history) = _run(rows, split=mode, setting=setting, bias=bias)
                            self.assertEqual([c.spec for c in calls[:3]], [c.spec for c in ref[:3]])
                            _, conv, front, right, tail = calls
                            if bias:
                                self.assertEqual([c.spec for c in calls[3:]], [c.spec for c in ref[3:]])
                                self.assertIs(tail.inputs[4], right.outputs[2])
                                continue
                            self.assertEqual(right.name, "lumine_gdn_left_qk")
                            self.assertEqual(dict(right.template), {"FIRST": 16, "H": 16, "D": 4})
                            self.assertEqual(len(right.outputs), 2)
                            prev, _, weight, lut = conv.inputs
                            self.assertEqual(right.inputs, [prev, front.outputs[2], weight, lut])
                            self.assertEqual(tail.name, f"prefill_{mode}_z_tail")
                            self.assertEqual(tail.inputs[2:4], right.outputs)
                            self.assertEqual(tail.inputs[4:7], [prev, weight, lut])
                            self.assertEqual(tail.inputs[-3:], [front.outputs[1], conv.inputs[1], front.outputs[2]])
                            self.assertEqual(tail.outputs, [y[1], state, history, z[1]])
                            self.assertEqual(y[1].shape, (1, rows, 16, 128))
                            self.assertEqual(z[1].shape, y[1].shape)

    def test_quartet_taps_include_discarded_replicas(self):
        for rows in (895, 896):
            for mode, word in (("k32_quartet", "float"), ("k32_quartet16", "ushort")):
                with self.subTest(mode=mode, rows=rows):
                    calls, _ = _run(rows, split=mode)
                    source = calls[-1].spec["source"]
                    self.assertIn(f"const {word} send = rep <= i ? vcur : vold", source)
                    self.assertIn("const uint logical = tv - t", source)
                    self.assertIn("vbase | ((logical + i + 1u) & 3u)", source)
                    self.assertIn("simd_shuffle(send, src_lane)", source)
                    self.assertIn("vtile = float(vlut[as_type<ushort>(bfloat(vacc))])", source)
                    previous = [None, -3, -2, -1]
                    for t in range(0, rows, 4):
                        current = [min(t + rep, rows - 1) for rep in range(4)]
                        for tv in current:
                            # The discarded lane at row 895 must also reproduce row 894.
                            taps = []
                            for i in range(3):
                                lane = (tv - t + i + 1) & 3
                                taps.append((current if lane <= i else previous)[lane])
                            self.assertEqual(taps + [tv], list(range(tv - 3, tv + 1)))
                        previous = current

    def test_tail_cache_distinguishes_modes(self):
        for mode, label in (("1", "split"), ("shared", "shared"), ("k32", "k32"),
                            ("k32_front", "split"), ("k32_both", "k32"), ("k32_right", "k32_right"),
                            ("k32_quartet", "k32_quartet"), ("k32_quartet16", "k32_quartet16")):
            with self.subTest(mode=mode):
                calls, _ = _run(895, split=mode, wide=True, warm=("1", "shared", "k32", "k32_right",
                                                         "k32_quartet", "k32_quartet16"))
                self.assertEqual(calls[-1].name, f"prefill_{label}_z_tail")

    def test_k32_fallback(self):
        for mode in ("k32", "k32_front", "k32_both", "k32_right", "k32_quartet", "k32_quartet16"):
            for rows, split in ((895, mode.upper()), (896, mode + " "), (897, mode), (912, mode), (1792, mode)):
                with self.subTest(rows=rows, split=split):
                    calls, (_, _, z, _) = _run(rows, split=split)
                    self.assertFalse(any(call.name.startswith("prefill_k32") for call in calls))
                    self.assertEqual(z.shape, (1, rows, 32, 128))

    def test_split_z_requires_both_current_weights(self):
        for rows in (895, 896):
            for mode in ("1", "shared", "k32", "k32_front", "k32_both", "k32_right", "k32_quartet", "k32_quartet16"):
                for stale, stale_z in ((True, False), (False, True), (True, True)):
                    with self.subTest(rows=rows, mode=mode, stale=stale, stale_z=stale_z):
                        calls, (_, _, z, _) = _run(rows, split=mode, stale=stale, stale_z=stale_z)
                        self.assertEqual(calls[2].name, "prefill_mixed_z" if stale else "prefill_mixed_z_raw_left_v")
                        self.assertEqual(calls[-1].name, "prefill_mixed_z" if stale_z else "prefill_mixed_z_cache")
                        self.assertEqual(z.shape, (1, rows, 32, 128))
                        if stale_z:
                            self.assertEqual(dict(calls[-1].template)["ROW_TILES"], 0)
