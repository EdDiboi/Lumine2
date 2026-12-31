import csv
from io import StringIO
import unittest

from experiment.summarize_apple_layers import DATA, FIELDS, OPTIONS, read_trials, summarize, tables


def example():
    keys = ("base", "plain", *OPTIONS["recurrence"])
    rows = {}
    for i in range(12):
        order = [keys[(i + j) % 6] for j in (0, 1, 5, 2, 4, 3)]
        if i >= 6:
            order.reverse()
        nominal = (12_000, 18_000, 30_000)[i % 3]
        shift = (2_000, -3_000, 0)[i % 3]
        times = dict.fromkeys(keys, nominal)
        times.update(base=nominal - 200, plain=nominal + 200, packet=nominal + shift)
        rows[i + 1] = {p: (name, times[name]) for p, name in enumerate(order, 1)}
    return rows


def source(rows):
    out = StringIO()
    writer = csv.writer(out)
    writer.writerow(FIELDS)
    writer.writerows(rows)
    out.seek(0)
    return out


class LayerComparisonTests(unittest.TestCase):
    def test_pair_before_taking_median_and_exclude_ties(self):
        ref, gap, deltas = summarize("recurrence", example())
        self.assertEqual((ref, gap), (18.0, 0.4))
        self.assertEqual(deltas["packet"], (0.0, 4))
        self.assertEqual(deltas["ctrl16"], (0.0, 0))

    def test_reject_incomplete_sets_and_repeated_configurations(self):
        rows = example()
        del rows[4]
        with self.assertRaisesRegex(ValueError, "set"):
            summarize("recurrence", rows)
        rows = example()
        rows[1][3] = rows[1][4]
        with self.assertRaisesRegex(ValueError, "configuration"):
            summarize("recurrence", rows)

    def test_check_positions_and_transitions_separately(self):
        rows = example()
        rows[4][1], rows[4][2] = rows[4][2], rows[4][1]
        with self.assertRaisesRegex(ValueError, "positions"):
            summarize("recurrence", rows)
        rows = example()
        for row in rows.values():
            row[2], row[3] = row[3], row[2]
        with self.assertRaisesRegex(ValueError, "transitions"):
            summarize("recurrence", rows)

    def test_csv_record_checks(self):
        row = ["gate", "warm", 895, 13, 1, 1, "plain", 3000]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_trials(source([row, row]))
        for field, value in enumerate(["other", "paused", 897, 30, "x", "", "trial", 0]):
            with self.subTest(field=field), self.assertRaises(ValueError):
                read_trials(source([row[:field] + [value] + row[field + 1:]]))

    def test_each_published_row_is_reproducible(self):
        with DATA.open(newline="", encoding="utf-8") as src:
            rows = list(csv.reader(src))[1:]
        self.assertEqual(len(rows), 1268)
        computed = tables(source(reversed(rows)))
        page = DATA.with_name("apple-layer-comparison.md").read_text(encoding="utf-8")

        def values(text):
            return [s for s in text.splitlines() if s.startswith(("| 895 ", "| 896 "))]

        self.assertEqual(len(values(computed)), 14)
        self.assertEqual(values(computed), values(page))


if __name__ == "__main__":
    unittest.main()
