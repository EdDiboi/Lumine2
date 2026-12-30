"""CPU checks for the synthetic M5 gate regression. Only NumPy is required."""
import unittest

import numpy as np

if __package__:
    from . import test_apple_gate_rounding as fixture
else:
    import test_apple_gate_rounding as fixture


# Captured BF16 lookup values in ascending gate-word order. This is fixed test
# data only. The hardware test uses the installed implementation's own table.
_SILU = np.array([
    0x3B00, 0x3B01, 0x3B80, 0x3B81, 0x3C01, 0x3C02, 0x3C82, 0x3C83,
    0x3D04, 0x3D05, 0x3D88, 0x3D89, 0x3E10, 0x3E11, 0x3EA0, 0x3EA1,
    0x3F3B, 0x3F3D, 0x3FE1, 0x3FE4, 0x407B, 0x407E, 0x4100, 0x4101,
    0x4180, 0x4181, 0x4200, 0x4201, 0x4280, 0x4281, 0x4300, 0x4301,
    0xBB00, 0xBB01, 0xBB80, 0xBB81, 0xBBFE, 0xBC00, 0xBC7C, 0xBC7E,
    0xBCF8, 0xBCFA, 0xBD71, 0xBD73, 0xBDE0, 0xBDE2, 0xBE41, 0xBE43,
    0xBE8A, 0xBE8A, 0xBE75, 0xBE73, 0xBD94, 0xBD90, 0xBB30, 0xBB26,
    0xB5F1, 0xB5D7, 0xAAE4, 0xAAB3, 0x944C, 0x93F8, 0x8000, 0x8000,
], dtype=np.uint16)


def _even(n, unit):
    quotient, rem = np.divmod(n, unit)
    return quotient + ((2 * rem > unit) | ((2 * rem == unit) & (quotient % 2 == 1)))


def _mul(a, b):
    """Exact integer BF16 multiplication for this fixture's normal values and signed zeros."""
    a, b = np.asarray(a, dtype=np.int32), np.asarray(b, dtype=np.int32)
    p = (128 + (a & 127)) * (128 + (b & 127))
    carry = p >= 32768
    significand = _even(p, np.where(carry, 256, 128))
    exponent = ((a >> 7) & 255) + ((b >> 7) & 255) - 128 + carry
    zero = ((a & 0x7FFF) == 0) | ((b & 0x7FFF) == 0)
    mag = np.where(zero, 0, exponent * 128 + significand)
    return (mag | ((a ^ b) & 0x8000)).astype(np.uint16)


def _words(values):
    return (values.view(np.uint32) >> 16).astype(np.uint16)


def _addresses():
    """Map logical rows and channels directly to the Metal store's word offset."""
    r = np.arange(64, dtype=np.int32)[:, None]
    c = np.arange(12288, dtype=np.int32)[None, :]
    lane = (r & 4) * 4 + (r & 3) * 2 + (c & 8) + ((c >> 2) & 1)
    element = (r & 8) // 2 + (c & 3)
    slot = (c // 16) * 4 + r // 16
    return ((slot * 32 + lane) * 8 + element).reshape(64, 384, 32)


class GateFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.w, cls.gate, cls.scale = fixture._case()

    def test_every_pair_and_rounding_boundary(self):
        # Read the generated terms. Normalize by the signed leading power of
        # two and express the two halves as integers in units of 2**-25.
        x, words = self.x, self.w
        self.assertFalse(np.any(x.view(np.uint32) & 65535))
        self.assertFalse(np.any(self.scale.view(np.uint32) & 65535))
        self.assertEqual(np.unique(x[:, 1]).size, 896)
        self.assertEqual(np.unique(self.scale).size, 382)
        self.assertTrue(np.all(x[:, 0] == 1) and np.all(words[:, 1] == 0))
        row = np.arange(896)
        pair = row % 128
        local = x.reshape(896, 128, 32)[row, pair]
        local[pair == 0, :2] = 0  # Account for the leading term separately.
        self.assertEqual(np.count_nonzero(x), 2 * 896 + np.count_nonzero(local))
        w = (words.astype(np.uint32) << 16).view(np.float32)
        by_pair = w.reshape(32, 128, 32).transpose(1, 0, 2)[pair]
        terms = local[:, None, :] * by_pair / w[None, :, :1] * 2**25
        self.assertTrue(np.all(terms == terms.astype(np.int32)))
        lo, hi = terms.reshape(896, 32, 2, 16).sum(-1, dtype=np.int64).transpose(2, 0, 1)
        residue = np.repeat([1, -1, 0, 3, -3, 2, -2], 128)
        self.assertTrue(np.all(lo == 2) and np.all(hi == 2**17 + residue[:, None]))
        seq = _even(4 * _even(2**25 + lo, 4) + hi, 4)
        joined = _even(2**25 + lo + hi, 4)
        self.assertEqual(np.count_nonzero(seq != joined), 12288)
        for sums, changed in ((seq, 0), (joined, 8192)):
            rounded = words[:, 0] + _even(sums - 2**23, 2**16)
            self.assertEqual(np.count_nonzero(rounded != self.gate), changed)

    def test_depth_fragments(self):
        # Give every element a unique integer. Check all 128 depth steps
        # against the inverse packing map used by the full gate fixture.
        slots = _addresses().reshape(64, -1)[:16, :16]
        lane = np.arange(32)[:, None]
        word = np.arange(8)
        row = (((lane >> 2) & 4) | ((lane >> 1) & 3)) + 8 * (word // 4)
        col = (((lane >> 2) & 2) | (lane & 1)) * 4 + word % 4
        np.testing.assert_array_equal(slots[row, col], lane * 8 + word)

        x = np.arange(64 * 4096, dtype=np.int32).reshape(64, 4096)
        w = np.arange(32 * 4096, dtype=np.int32).reshape(32, 4096)
        packed = x.reshape(4, 16, 256, 16).transpose(2, 0, 1, 3)
        packed = packed[:, :, row, col].reshape(1024, 256)
        step = np.arange(128)[:, None, None]
        coeff = np.empty((128, 2, 2, 256), dtype=np.int32)
        for d in range(2):
            for n in range(2):
                block = w[n * 16 + row, step * 32 + d * 16 + col]
                coeff[:, d, n] = block.reshape(128, 256)
        # The same two weight fragments serve both 32-row halves.
        decoded = coeff[..., slots].transpose(2, 3, 0, 1, 4).reshape(32, 4096)
        np.testing.assert_array_equal(decoded, w)
        for half in range(2):
            act = np.empty_like(coeff)
            for m in range(2):
                for d in range(2):
                    act[:, m, d] = packed[np.arange(128) * 8 + d * 4 + 2 * half + m]
            decoded = act[..., slots].transpose(1, 3, 0, 2, 4).reshape(32, 4096)
            np.testing.assert_array_equal(decoded, x[32 * half:32 * (half + 1)])

    def test_rectangle_coverage(self):
        # Mark the complete 896 by 12288 plane in its native 16 by 16
        # fragments. Each stripe ends with two transposed groups.
        packed = np.zeros((14, 768, 4), dtype=np.int32)
        for index in range(56 * 128):
            stripe, part = divmod(index, 56)
            if part < 54:
                row, col = part % 18 * 3, stripe * 6 + part // 18 * 2
                height, width = 3, 2
            else:
                row, col = 54, stripe * 6 + (part - 54) * 3
                height, width = 2, 3
            for m in range(row, row + height):
                for n in range(col, col + width):
                    packed[m // 4, n, m % 4] += 1
        np.testing.assert_array_equal(packed, 1)

    def test_projection_groups(self):
        # Inspect one production-sized synthetic matrix at a time.
        for up in (False, True):
            weights = fixture._projection(self.w, self.scale, up)
            self.assertEqual((weights.shape, weights.dtype), ((12288, 4096), np.uint16))
            groups = weights.reshape(384, 32, 4096)
            np.testing.assert_array_equal(groups[int(up)], self.w)
            unit = groups[int(not up)]
            self.assertEqual(np.count_nonzero(unit), 32)
            self.assertTrue(np.all(unit[:, 0] == 0x3F80))
            if up:
                self.assertEqual(np.count_nonzero(groups[2:]), 382 * 32)
                self.assertTrue(np.all(groups[2:, :, 1] == _words(self.scale)[:, None]))
            else:
                self.assertTrue(all(np.array_equal(w, self.w) for w in groups[2:]))
            del unit, groups, weights

    def test_packed_products_and_padding(self):
        addr = _addresses()
        self.assertEqual(addr.max(), 64 * 12288 - 1)
        self.assertTrue(np.all(np.bincount(addr.ravel()) == 1))
        keys = np.unique(self.gate)
        self.assertEqual(keys.size, 64)
        identity = np.arange(65536, dtype=np.uint16)
        silu = np.zeros_like(identity)
        silu[keys] = _SILU
        with self.subTest(lookup="identity"):
            self._check_packed(addr, keys, identity, (8192, 8192, 3129344))
        with self.subTest(lookup="silu"):
            self._check_packed(addr, keys, silu, (7680, 8192, 2930058))

    def _check_packed(self, addr, keys, lut, deltas):
        gate = self.gate
        indices = np.searchsorted(keys, gate)
        tags = self.x[:, 1]
        up = _mul(_words(tags)[:, None], _words(self.scale)[None, :])
        unique, inverse = np.unique(up, return_inverse=True)
        inverse = inverse.reshape(up.shape)
        # A small table covers every distinct nonunit product, including -0.
        product = _mul(lut[keys, None], unique[None, :])
        flipped = _mul(lut[0x3F80], gate)
        for tile in range(14):
            for rows in ((895, 896) if tile == 13 else (896,)):
                i = np.minimum(tile * 64 + np.arange(64), rows - 1)
                packed = fixture._expected(gate[i], tags[i], self.scale, lut)
                self.assertEqual((packed.shape, packed.dtype), ((768, 4, 32, 8), np.uint16))
                observed = packed.ravel()[addr]
                np.testing.assert_array_equal(observed[:, 0], lut[gate[i]])
                np.testing.assert_array_equal(observed[:, 1], flipped[i])
                expected = product[indices[i, None, :], inverse[i, :, None]]
                np.testing.assert_array_equal(observed[:, 2:], expected)
                if rows == 895:
                    np.testing.assert_array_equal(observed[-1], observed[-2])
                    last = observed[-1].copy()
                elif tile == 13:
                    self.assertEqual(np.count_nonzero(last != observed[-1]), 12224)
        # K32 additionally crosses the BF16 midpoint for residues +1 and +2.
        rows = np.r_[0:128, 640:768]
        alt = gate[rows] + 1
        first = np.count_nonzero(lut[gate[rows]] != lut[alt])
        second = np.count_nonzero(flipped[rows] != _mul(lut[0x3F80], alt))
        base = product[indices[rows, None, :], inverse[rows, :, None]]
        other = product[np.searchsorted(keys, alt)[:, None, :], inverse[rows, :, None]]
        self.assertEqual((first, second, np.count_nonzero(base != other)), deltas)


if __name__ == "__main__":
    unittest.main()
