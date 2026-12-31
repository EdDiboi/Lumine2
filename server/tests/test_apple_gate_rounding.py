"""Check both 895/896-row dense gate schedules on M5 using generated BF16 inputs."""
from contextlib import ExitStack, contextmanager
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def _bf16(values):
    """Round finite FP32 to BF16. All nonzero products in this test are normal."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _float(words):
    return (np.asarray(words, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def _case():
    row = np.arange(896)
    # Exercise each pair once per residue. Vary the active positions through
    # both halves, leaving 0 for the leading term and 1 for the row tag.
    pair = np.arange(128)
    low = 32 * pair + (pair + 2) % 16
    high = 32 * pair + 16 + 2 * (pair % 8)
    # Distinguish K slices even if a wrong load selects the same offset.
    factor = np.ldexp(1.0 - 2 * (pair // 64), pair % 64 - 32).astype(np.float32)
    k = row % 128
    residue = np.array([1, -1, 0, 3, -3, 2, -2])[row // 128]
    x = np.zeros((896, 4096), dtype=np.float32)
    x[:, 0] = 1
    x[row, low[k]] = factor[k] * 2**-12
    x[row, high[k]] = factor[k]
    x[row, high[k] + 1] = residue * factor[k] * 2**-12
    # Distinct signed row tags and distinct per-group scales exercise up and padding.
    x[:, 1] = np.ldexp((1 - 2 * (row % 2)) * (1 + row % 128 / 128), row // 128 - 3)
    group = np.arange(382)
    scale = np.ldexp(1 + group % 128 / 128, group // 128 - 1).astype(np.float32)
    channel = np.arange(32)
    base = ((channel % 2) * 0x8000 + (119 + channel // 2) * 128).astype(np.uint16)
    w = np.zeros((32, 4096), dtype=np.float32)
    w[:, 0] = _float(base)
    for column, shift in ((low, 12), (high, 8), (high + 1, 13)):
        w[:, column] = w[:, :1] * 2.0**-shift / factor
    # In units of the leading power of two, the first K16 adds half an FP32
    # ulp and ties down. The next adds 2**-8 + residue * 2**-25. Only +3
    # rounds above the BF16 midpoint. A joined K32 also crosses for +1 and +2.
    gate = base[None, :] + (residue[:, None] == 3).astype(np.uint16)
    return x, _bf16(w), gate, scale


def _projection(w, scale, up):
    weights = np.zeros((384, 32, 4096), dtype=np.uint16)
    if up:
        weights[0, :, 0] = 0x3F80
        weights[1] = w
        weights[2:, :, 1] = _bf16(scale)[:, None]
    else:
        weights[0] = w
        weights[2:] = w
        weights[1, :, 0] = 0x3F80
    return weights.reshape(12288, 4096)


def _expected(gate, tags, scale, lut):
    """Return one packed 64-row tile of BF16 words, including padding."""
    activated = _float(lut[gate])
    # BF16 times BF16 fits in FP32 exactly. Round at both production boundaries.
    up = _float(_bf16(tags[:, None] * scale[None, :]))
    expected = np.empty((64, 384, 32), dtype=np.uint16)
    expected[:, 0] = lut[gate]                                  # gate witness
    expected[:, 1] = _bf16(_float(lut[0x3F80]) * _float(gate))   # up witness
    expected[:, 2:] = _bf16(activated[:, None, :] * up[:, :, None])
    panel = expected.reshape(4, 2, 2, 4, 768, 2, 2, 4)
    return panel.transpose(4, 0, 2, 5, 3, 6, 1, 7).reshape(768, 4, 32, 8)


@contextmanager
def _gate_launches(dense):
    """Observe the actual gate dispatch without retaining any input tensors."""
    calls = []

    def observe(name, kernel):
        def run(**kwargs):
            calls.append((name, kwargs["grid"], kwargs["threadgroup"]))
            return kernel(**kwargs)
        return run

    with ExitStack() as stack:
        for name in ("_gate_pipeline", "_rect_gate", "_depth_gate", "_strided_gate",
                     "_rolling_depth32", "_shared_depth64", "_reverse_gate", "_packed_gate",
                     "_packed_reverse_gate", "_dual_gate"):
            stack.enter_context(patch.object(dense, name, observe(name, getattr(dense, name))))
        yield calls


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DenseGateRoundingTests(unittest.TestCase):
    def test_pair_boundaries_before_down(self):
        self._check_layout(None)

    def test_rectangles_and_wide_fallback(self):
        self._check_layout("rectangular")

    def test_depth_and_wide_fallback(self):
        self._check_layout("depth32")

    def test_strided_weights_and_wide_fallback(self):
        self._check_layout("strided")

    def test_adjacent_columns_and_wide_fallback(self):
        self._check_layout("paired")

    def test_adjacent_panels_and_wide_fallback(self):
        self._check_layout("square")

    def test_rolling_activations_and_wide_fallback(self):
        self._check_layout("depth32_rolling")

    def test_rolling_square_and_wide_fallback(self):
        self._check_layout("rolling_square")

    def test_rolling_reverse_and_wide_fallback(self):
        self._check_layout("rolling_reverse")

    def test_packed_square_and_wide_fallback(self):
        self._check_layout("packed_square")

    def test_packed_reverse_and_wide_fallback(self):
        self._check_layout("packed_reverse")

    def test_shared_weights_and_wide_fallback(self):
        self._check_layout("depth64_shared")

    def test_dual_products_and_wide_fallback(self):
        self._check_layout("dual32")

    def _check_layout(self, setting):
        import mlx.core as mx
        import mlx.nn as nn

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense
        from sash.apple_gdn import silu_table

        setting_patch = patch.object(apple_dense, "_prefill_gate", setting)
        setting_patch.start()
        self.addCleanup(setting_patch.stop)

        x, w, gate, scale = _case()

        def linear(weight):
            layer = nn.Linear(1, 1, bias=False)
            layer.weight = weight
            return layer

        def projection(up):
            words = mx.array(_projection(w, scale, up), dtype=mx.uint16)
            return linear(words.view(mx.bfloat16))

        mlp = SimpleNamespace(gate_proj=projection(False), up_proj=projection(True))
        # Shape and dtype are validated by dense_mlp. The patched down call only
        # exposes the packed gate, so this transpose never needs materialization.
        mlp.down_proj = linear(mlp.up_proj.weight.T)
        if setting in ("packed_square", "packed_reverse"):
            mlp.gate_proj.eval()
            mlp.up_proj.eval()
            originals = mlp.gate_proj.weight, mlp.up_proj.weight
            tiled = tuple(apple_dense._tile_gate_weight(w) for w in originals)
            mx.eval(*tiled)
            mlp._prefill_gate_tiles = (*originals, *tiled)
        identity = mx.array(np.arange(65536, dtype=np.uint16), dtype=mx.uint16).view(mx.bfloat16)
        silu = silu_table()
        self.assertEqual(silu.shape, (65536,))
        self.assertEqual(silu.dtype, mx.bfloat16)
        active = np.unique(gate)
        self.assertEqual(active.size, 64)
        reference = nn.silu(mx.array(active, dtype=mx.uint16).view(mx.bfloat16))
        np.testing.assert_array_equal(np.asarray(silu.view(mx.uint16))[active],
                                      np.asarray(reference.view(mx.uint16)))
        for rows in (895, 896):
            src = mx.array(x[None, :rows], dtype=mx.bfloat16)
            for wide in (False, True):
                for kind, lut in (("identity", identity), ("silu", silu)):
                    with self.subTest(rows=rows, wide=wide, kind=kind):
                        schedule = apple_dense.PanelSchedule()
                        schedule.wide = wide
                        with _gate_launches(apple_dense) as launches, schedule.measure(rows), patch.object(
                                apple_dense, "_linear_output", side_effect=lambda panel, *_: panel) as down:
                            result = apple_dense.dense_mlp(mlp, src, lut, src)
                            self.assertIsNotNone(result)
                            mx.eval(result)
                        down.assert_called_once()
                        threads = 256 if wide else 64
                        selected = None if wide else setting
                        rectangular = selected == "rectangular"
                        name = {None: "_gate_pipeline", "rectangular": "_rect_gate",
                                "depth32": "_depth_gate", "strided": "_strided_gate",
                                "paired": "_depth_gate", "square": "_depth_gate",
                                "depth32_rolling": "_rolling_depth32", "rolling_square": "_rolling_depth32",
                                "rolling_reverse": "_reverse_gate", "packed_square": "_packed_gate",
                                "packed_reverse": "_packed_reverse_gate", "dual32": "_dual_gate",
                                "depth64_shared": "_shared_depth64"}[selected]
                        groups = 56 * 128 if rectangular else 14 * 768
                        large = ("square", "rolling_square", "rolling_reverse", "packed_square",
                                 "packed_reverse", "dual32")
                        gate_threads = 128 if selected in large else threads
                        self.assertEqual(launches, [(name, (groups * 32, 1, 1), (gate_threads, 1, 1))])
                        self.assertEqual(down.call_args.args[3], threads)
                        self.assertEqual(result.shape, (14, 768, 4, 32, 8))
                        self.assertEqual(result.dtype, mx.bfloat16)
                        words = np.asarray(lut.view(mx.uint16))
                        output = np.asarray(result.view(mx.uint16))
                        for tile in range(14):
                            index = np.minimum(tile * 64 + np.arange(64), rows - 1)
                            expected = _expected(gate[index], x[index, 1], scale, words)
                            np.testing.assert_array_equal(output[tile], expected, err_msg=f"tile {tile}")


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class OutputProjectionTests(unittest.TestCase):
    def test_weight_lane_offsets_and_output_positions(self):
        import mlx.core as mx

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense as ops

        # A distinct input channel supplies each output. Odd stride permutes
        # all 4096 channels and crosses both halves of each weight tile.
        col = np.arange(4096)
        source = (193 * col + 125) % 4096
        w = np.zeros((4096, 4096), np.uint16)
        w[col, source] = 0x3F80
        weight = mx.array(w).view(mx.bfloat16)
        for rows in (895, 896):
            row = np.arange(rows)[:, None]
            x = (0x3A80 + (117 * row + 43 * col + row * col % 107) % 2048).astype(np.uint16)
            x[(col // 2 + row // 7) % 2 == 1] |= 0x8000
            expected = x[:, source]
            packed = ops._pack_input(mx.array(x[None]).view(mx.bfloat16), 14)
            proxy = mx.zeros((1, rows), dtype=mx.bfloat16)
            for mode in (None, "fixed", "depth32", "depth32_rolling", "rolling_square"):
                with self.subTest(rows=rows, mode=mode), patch.object(ops, "_prefill_output", mode):
                    y = ops._linear_output(packed, weight, proxy, 64)
                    self.assertEqual(y.shape, (1, rows, 4096))
                    self.assertEqual(y.dtype, mx.bfloat16)
                    np.testing.assert_array_equal(np.asarray(y[0].view(mx.uint16)), expected)
