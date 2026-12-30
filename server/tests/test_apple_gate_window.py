"""Check the optional M5 gate cache against unmodified BF16 weights."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def _fixture():
    # All 4,096 in-range words occur multiple times. A single value in
    # each of the last 32 blocks forces fallback in one or both halves.
    row, col = np.indices((32, 4096), dtype=np.uint32)
    code = (row * 191 + col * 17) & 4095
    words = ((code & 2047) + (107 << 7) | ((code & 2048) << 4)).astype(np.uint16)
    for i in range(32):
        k = (224 + i) * 16
        if i % 3 != 1:
            words[i % 16, k + (i * 7) % 16] = (107 << 7) - 1
        if i % 3 != 0:
            words[16 + i % 16, k + (i * 3) % 16] = 0x8000 | (123 << 7)
    return words


def _fragments(words):
    # Each lane owns four adjacent entries in two rows eight rows apart.
    lane = np.arange(32)[:, None]
    word = np.arange(8)
    rows = (lane // 16) * 4 + (lane // 2) % 4 + 8 * (word // 4)
    cols = ((lane // 8) % 2) * 8 + (lane % 2) * 4 + word % 4
    blocks = words.reshape(2, 16, 256, 16).transpose(2, 0, 1, 3)
    return blocks[:, :, rows, cols]


def _unpack(data):
    masks = data[:256]
    raw = data[256:].reshape(256, 2, 96)
    body = raw[:, :, :64].view(np.uint8).reshape(256, 2, 32, 8).astype(np.uint16)
    head = raw[:, :, 64:].view(np.uint8).reshape(256, 2, 32, 4).astype(np.uint16)
    delta = np.concatenate((head & 15, head >> 4), axis=-1)
    restored = ((body & 128) << 8) | ((delta + 107) << 7) | (body & 127)
    return masks, restored


class GateWordTests(unittest.TestCase):
    def test_word_range_and_fallback(self):
        original = np.arange(65536, dtype=np.uint16)
        exponent = (original >> 7) & 255
        keep = (exponent >= 107) & (exponent <= 122)
        self.assertEqual(np.count_nonzero(keep), 4096)
        # Every other 16-bit input requires fallthrough to the dense load.
        packed = ((original >> 8) & 128) | (original & 127)
        offset = (exponent - 107) & 15
        restored = ((packed & 128) << 8) | ((offset + 107) << 7) | (packed & 127)
        np.testing.assert_array_equal(restored == original, keep)
        values = _fragments(_fixture())
        np.testing.assert_array_equal(np.unique(values[:224]), original[keep])
        rejected = np.any(~keep[values], axis=(2, 3))
        flags = rejected[:, 0].astype(np.uint32) + 2 * rejected[:, 1]
        np.testing.assert_array_equal(flags[:224], 0)
        np.testing.assert_array_equal(flags[224:], np.arange(32) % 3 + 1)
        np.testing.assert_array_equal(np.where(rejected[:, :, None, None], values, restored[values]), values)


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class GateWindowTests(unittest.TestCase):
    def setUp(self):
        import mlx.core as mx

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")

    def test_block_contents_and_masks(self):
        import mlx.core as mx
        from sash import apple_dense as dense

        words = _fixture()
        gate = mx.array(words).view(mx.bfloat16)
        data, = dense._window_pack(
            inputs=[gate, -gate], template=[], grid=(256 * 32, 1, 1),
            threadgroup=(128, 1, 1), output_shapes=[(1, 49408)], output_dtypes=[mx.uint32],
        )
        masks, restored = _unpack(np.asarray(data[0]))
        np.testing.assert_array_equal(masks[:224], 0)
        np.testing.assert_array_equal(masks[224:], np.arange(32) % 3 + 1)
        expected = _fragments(words)
        bad = (masks[:, None] & np.array([1, 2])) != 0
        np.testing.assert_array_equal(restored[~bad], expected[~bad])
        np.testing.assert_array_equal(np.any(restored != expected, axis=(2, 3)), bad)

    def test_narrow_wide_and_cache_lifetime(self):
        import mlx.core as mx
        import mlx.nn as nn
        from sash import apple_dense as dense
        from sash.apple_gdn import silu_table

        def projection(weight):
            module = nn.Linear(1, 1, bias=False)
            module.weight = weight
            return module

        w = mx.tile(mx.array(_fixture()).view(mx.bfloat16), (384, 1))
        mlp = SimpleNamespace(training=False, gate_proj=projection(w), up_proj=projection(-w),
                              down_proj=projection(w.T))
        table = silu_table()
        positions = np.arange(896 * 4096, dtype=np.uint32)
        values = ((positions * 37) % 503).astype(np.float32) / 256 - 1
        x = mx.array(values.reshape(1, 896, 4096), dtype=mx.bfloat16)

        def output(rows, wide, cached):
            schedule = dense.PanelSchedule()
            schedule.wide = wide
            inputs = x[:, :rows]
            with schedule.measure(rows), patch.object(
                    dense, "_linear_output", side_effect=lambda act, *_: act), patch.object(
                    dense, "_window_gate", wraps=dense._window_gate) as trial:
                y = dense.dense_mlp(mlp, inputs, table, inputs)
                self.assertEqual(trial.call_count, int(cached))
                self.assertEqual(y.shape, (14, 768, 4, 32, 8))
                self.assertEqual(y.dtype, mx.bfloat16)
                return np.asarray(y.view(mx.uint16)).copy()

        self.assertIsNone(dense._gate_window(mlp))
        expected = {rows: output(rows, False, False) for rows in (895, 896)}
        self.assertTrue(dense.prepare_gate_window(mlp))
        with patch.object(dense, "_window_pack") as prepare:
            self.assertTrue(dense.prepare_gate_window(mlp))
            prepare.assert_not_called()
        for rows in expected:
            self.assertTrue(np.any(expected[rows] & 0x7fff))
            for wide in (False, True):
                with self.subTest(rows=rows, wide=wide):
                    np.testing.assert_array_equal(output(rows, wide, not wide), expected[rows])

        for proj, other in ((mlp.gate_proj, mlp.up_proj), (mlp.up_proj, mlp.gate_proj)):
            saved = proj.weight
            proj.weight = other.weight
            self.assertIsNone(dense._gate_window(mlp))
            proj.weight = saved
        mlp.training = True
        self.assertIsNone(dense._gate_window(mlp))
        self.assertFalse(dense.prepare_gate_window(mlp))
        mlp.training = False
        self.assertIsNone(dense._gate_window(mlp))
        with patch.object(dense, "_window_pack", side_effect=MemoryError):
            self.assertFalse(dense.prepare_gate_window(mlp))
        self.assertIsNone(dense._gate_window(mlp))
        np.testing.assert_array_equal(output(895, False, False), expected[895])
        self.assertTrue(dense.prepare_gate_window(mlp))
        dense.clear_gate_window(mlp)
        self.assertIsNone(dense._gate_window(mlp))
