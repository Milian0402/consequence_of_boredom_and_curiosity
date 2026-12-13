"""Offline checks for paired blocks. Run with python3 tools/apple-pairs/test_pairs.py."""
import unittest
from collections import Counter

import pairs


class TestPairs(unittest.TestCase):
    def test_schedule(self):
        order = Counter()
        for shape, seed, other, methods, calls, work in pairs.tasks():
            self.assertLessEqual(calls, 65536)
            self.assertLessEqual(work, 10**12)
            self.assertGreater(work, 500_000_000_000)
            order[shape, other, methods] += 1
        self.assertEqual(len(order), 35 * 16 * 2)
        self.assertEqual(set(order.values()), {2})

    def test_real_order_and_ratio(self):
        for task in pairs.tasks():
            shape, seed, other, methods, batch, _ = task
            rows = []
            durations = (1, 3, 5, 1)
            for i, t in enumerate(durations):
                pos = i % 2 if seed % 2 else 1 - i % 2
                method = methods[(seed + i // 2 + pos) % 2]
                size = 1234 if method in ("xsmm", "cached") else 0
                rows.append(shape.split() + [seed, i // 2, i % 2, method, batch, t,
                                             .0001, t, t, 1, .00001, size])
            ratio, shortest = pairs.check_block(task, rows)
            self.assertEqual(ratio, 4 if methods[0] == other else .25)
            self.assertEqual(shortest, batch * 1e-6)

    def test_corruption(self):
        task = next(pairs.tasks())
        shape, seed, other, _, batch, _ = task
        rows = [shape.split() + [seed, i // 2, i % 2, name, batch, 1, .0001, 1, 1, 1, .00001, 0]
                for i, name in enumerate(("cob", other, other, "cob"))]
        self.assertEqual(pairs.check_block(task, rows)[0], 1)
        with self.assertRaises(ValueError):
            pairs.check_block(task, rows[:-1])
        for column, change in [(5, 3), (6, 1), (7, "unknown"), (8, 1), (9, "nan"),
                               (10, .0021), (11, 2), (13, 3), (14, "nan"), (15, 123)]:
            copy = [row[:] for row in rows]
            copy[0][column] = change
            with self.assertRaises(ValueError):
                pairs.check_block(task, copy)


if __name__ == "__main__":
    unittest.main()
