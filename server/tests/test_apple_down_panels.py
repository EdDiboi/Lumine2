"""Check the production down-projection grid with an independent BF16 fixture."""
import importlib.util
import unittest
from unittest.mock import patch


def _pack(rows):
    # The lane bits are row[2], column[3], row[1:0], column[2].
    # Each lane holds two bfloat4 vectors from rows eight apart.
    blocks = rows.reshape(14, 4, 2, 2, 4, 768, 2, 2, 4)
    return blocks.transpose(0, 5, 1, 3, 6, 4, 7, 2, 8).reshape(14, 768, 4, 32, 8)


def _case():
    import numpy as np

    # Reserve four outputs in each group of 32 for rounding boundaries. Give
    # every other output its own source column, spread over all three sums.
    channels = np.arange(4096)
    direct = channels[channels % 8 != 0]
    ones = [0, 1, 4096, 5120, 6144, 8192]
    edges = [15, 16, 4095, 4097, 8191, 8193, 12287]
    pool = np.setdiff1d(np.arange(12288), ones + edges)
    columns = np.concatenate((edges, np.random.default_rng(596).choice(
        pool, direct.size - len(edges), replace=False)))

    # A nonzero, finite BF16 value for every row and direct output. The
    # final physical row stays distinct even when only 895 rows are used.
    packed = np.zeros((896, 12288), dtype=np.uint16)
    packed[:, ones] = 0x3F80
    tokens = np.arange(896, dtype=np.uint32)[:, None]
    values = (0x3800 + ((tokens * 31 + direct * 17) & 4095)).astype(np.uint16)
    packed[:, columns] = values
    packed = _pack(packed)

    weights = np.zeros((4096, 12288), dtype=np.uint16)
    weights[direct, columns] = 0x3F80
    # Keep three 4096-term FP32 sums. At 2**25, adding the middle
    # terms separately would lose them. Adding their sum yields 2**25 + 4.
    weights[0::32, [0, 4096, 5120, 6144, 8192]] = [0x4C00, 0x3F80, 0x3F80, 0x3F80, 0xCC00]
    weights[8::32, [0, 4096, 8192]] = [0x4C00, 0xCC00, 0x3F80]
    # The last two cases distinguish rounding each partial too early
    # and rounding only after the residual addition.
    weights[16::32, [0, 1, 4096, 8192]] = [0x3F80, 0x3B00, 0x3B00, 0x3B00]
    weights[24::32, [0, 1]] = [0x3B80, 0x3700]
    residual = np.zeros((1, 896, 4096), dtype=np.uint16)
    residual[:, :, 24::32] = 0x3F80
    expect = np.empty_like(residual)
    expect[0, :, direct] = values.T
    for start, bits in enumerate((0x4080, 0x3F80, 0x3F81, 0x3F80)):
        expect[:, :, 8 * start::32] = bits
    return packed, weights, residual, expect


def _dot_case():
    """Make the order within a 4096-term partial visible after BF16 conversion."""
    import numpy as np

    # All 496 distinct pairs within 32 positions and 400 across the boundary.
    i, j = np.triu_indices(32, k=1)
    rows = np.arange(896)
    base = 32 * (1 + (37 * rows) % 126)
    first = base + np.concatenate((i, np.repeat(np.arange(12, 32), 20)))
    second = base + np.concatenate((j, np.tile(np.arange(32, 52), 20)))
    x = np.zeros((896, 12288), dtype=np.uint16)
    w = np.zeros((4096, 12288), dtype=np.uint16)
    for part in range(3):
        start = part * 4096
        x[:, start] = 0x4580  # 4096
        x[rows, start + first] = x[rows, start + second] = 0x3F80
        # Add two ones to 2**24 in one partial. Cancel the large term in
        # another partial so a different grouping can change the final output.
        w[part::3, start] = 0x4580
        w[part::3, start + 1:start + 4096] = 0x3F80
        w[part::3, ((part + 1) % 3) * 4096] = 0xC580
    return x, w


class DownFixtureTests(unittest.TestCase):
    def test_strip_traversals(self):
        # Build the expected path with row and column walks rather than
        # the quotient and remainder expressions used by the kernel.
        for width in (1, 4, 8):
            with self.subTest(width=width):
                groups = []
                for start in range(0, 128, width):
                    rows = range(7)
                    if start // width % 2:
                        rows = reversed(rows)
                    for row in rows:
                        cols = range(start, start + width)
                        if len(groups) // width % 2:
                            cols = reversed(cols)
                        groups.extend((row, col) for col in cols)
                panels = []
                for idx in range(1792):
                    line, offset = divmod(idx // 2, width)
                    band, row = divmod(line, 7)
                    tile = 2 * (6 - row if band & 1 else row) + (idx & 1)
                    col = band * width + (width - 1 - offset if line & 1 else offset)
                    self.assertEqual((tile // 2, col), groups[idx // 2])
                    panels.append(14 * col + tile)
                self.assertEqual(sorted(panels), list(range(1792)))

    def test_dot_order_controls(self):
        import numpy as np

        def fp(words):
            return (words.astype(np.uint32) << np.uint32(16)).view(np.float32)

        x, w = _dot_case()
        for part in range(3):
            start = part * 4096
            values = x[:, start:start + 4096]
            rows, positions = np.nonzero(values == 0x3F80)
            np.testing.assert_array_equal(rows, np.repeat(np.arange(896), 2))
            a, b = positions.reshape(896, 2).T
            self.assertTrue(np.all(a >= 32))
            self.assertEqual(np.count_nonzero(a // 32 == b // 32), 496)
            self.assertEqual(len(set(zip(a % 32, b - a))), 896)
            for col in (part, part + 4092):
                big = fp(x[:, start]) * fp(w[col, start])
                cancel = ((part + 1) % 3) * 4096
                negative = fp(x[:, cancel]) * fp(w[col, cancel])
                left, right = (fp(values[np.arange(896), t]) * fp(w[col, start + t]) for t in (a, b))
                np.testing.assert_array_equal(((big + left) + right) + negative, 0)
                np.testing.assert_array_equal((big + (left + right)) + negative, 2)

    def test_lane_addresses_and_rounding_controls(self):
        import numpy as np

        packed, weights, residual, expected = _case()
        # Invert the lane mapping directly, independently of the reshape.
        rows = np.empty((896, 12288), dtype=np.uint16)
        for lane in range(32):
            row = ((lane >> 2) & 4) | ((lane >> 1) & 3)
            col = 4 * (((lane >> 2) & 2) | (lane & 1))
            for j in range(8):
                part = packed[:, :, :, lane, j].transpose(0, 2, 1)
                start = row + 8 * (j // 4)
                rows[start::16, col + j % 4::16] = part.reshape(56, 768)
        direct = np.flatnonzero(np.count_nonzero(weights, axis=1) == 1)
        self.assertEqual(direct.size, 3584)
        columns = weights[direct].argmax(axis=1)
        self.assertEqual(np.unique(columns).size, direct.size)
        self.assertTrue(np.all(weights[direct, columns] == 0x3F80))
        self.assertTrue(np.all(residual[0, :, direct] == 0))
        self.assertTrue(np.all(rows[894, columns] != rows[895, columns]))
        np.testing.assert_array_equal(rows[:, columns], expected[0][:, direct])

        def fp(bits):
            return (bits.astype(np.uint32) << 16).view(np.float32)

        def bf(x):
            bits = x.view(np.uint32)
            return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)

        for channel in range(0, 4096, 8):
            indices = np.flatnonzero(weights[channel])
            products = fp(rows[:, indices]) * fp(weights[channel, indices])
            sums = np.zeros((3, 896), dtype=np.float32)
            for index, product in zip(indices, products.T):
                sums[index // 4096] += product
            total = (sums[0] + sums[1]) + sums[2]
            add = fp(residual[0, :, channel])
            result = bf(fp(bf(total)) + add)
            np.testing.assert_array_equal(result, expected[0, :, channel])
            # Verify that each case can detect the error it targets.
            if channel % 32 == 0:
                wrong = bf(np.add.accumulate(products, axis=1)[:, -1])
            elif channel % 32 == 8:
                wrong = bf(sums[0] + (sums[1] + sums[2]))
            elif channel % 32 == 16:
                wrong = bf(fp(bf(sums[0])) + sums[1] + sums[2])
            else:
                wrong = bf(total + add)
            self.assertTrue(np.all(wrong != result))


@unittest.skipUnless(importlib.util.find_spec("mlx"), "requires MLX")
class DownPanelTests(unittest.TestCase):
    def test_dot_order_matches_original(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense

        values, weights = _dot_case()
        x = mx.array(_pack(values)).view(mx.bfloat16)
        w = mx.array(weights).view(mx.bfloat16)
        for rows in (895, 896):
            src = mx.zeros((1, rows, 4096), dtype=mx.bfloat16)
            reference = None
            for setting, kernel in ((None, "_linear"), ("fixed", "_down_fixed"),
                                    ("depth32_rolling", "_down_rolling"), ("strip1", "_down_strip"),
                                    ("strip4", "_down_strip"), ("strip8", "_down_strip"), (None, "_linear")):
                with self.subTest(rows=rows, setting=setting):
                    with patch.object(apple_dense, "_prefill_down", setting), apple_dense.PanelSchedule().measure(rows), \
                            patch.object(apple_dense, kernel, wraps=getattr(apple_dense, kernel)) as selected:
                        y = apple_dense._linear_output(x, w, src, 64)
                    selected.assert_called_once()
                    self.assertEqual(y.shape, src.shape)
                    self.assertEqual(y.dtype, mx.bfloat16)
                    bits = np.asarray(y.view(mx.uint16))
                    if reference is None:
                        # Use the actual device as the reference for the order of the dot products.
                        self.assertTrue(np.any(bits == 0) and np.any(bits == 0x4000))
                        reference = bits.copy()
                    else:
                        np.testing.assert_array_equal(bits, reference)

    def test_full_grid_addresses_and_rounding(self):
        import mlx.core as mx
        import numpy as np

        if (not mx.metal.is_available() or not mx.metal.is_nax_available()
                or mx.device_info().get("architecture") != "applegpu_g17s"):
            self.skipTest("requires the M5 matrix layout")
        from sash import apple_dense

        packed, weights, residual, expected = _case()
        x = mx.array(packed).view(mx.bfloat16)
        w = mx.array(weights).view(mx.bfloat16)
        for rows in (895, 896):
            src = mx.array(residual[:, :rows]).view(mx.bfloat16)
            for setting, threads in ((None, 64), (None, 256), ("fixed", 64), ("depth32_rolling", 64),
                                     ("strip1", 64), ("strip4", 64), ("strip8", 64)):
                with self.subTest(rows=rows, threads=threads, setting=setting):
                    with patch.object(apple_dense, "_prefill_down", setting), apple_dense.PanelSchedule().measure(rows):
                        y = apple_dense._linear_output(x, w, src, threads)
                    self.assertEqual(y.shape, src.shape)
                    self.assertEqual(y.dtype, mx.bfloat16)
                    np.testing.assert_array_equal(np.asarray(y.view(mx.uint16)), expected[:, :rows])
