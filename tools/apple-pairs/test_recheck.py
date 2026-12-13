#!/usr/bin/env python3
"""Offline checks for the follow-up panels and variable-size timing fields."""
import contextlib
import csv
import gzip
import io
import tempfile
import unittest
from pathlib import Path

import balanced
from pairs import FIELDS
from recheck import PANELS, SEEDS, common, setup


class RecheckTests(unittest.TestCase):
    def test_panels(self):
        all_shapes = set()
        sizes = dict(tiny=200, thin=72, blocks=16, fringe=32, medium=72, long=64, general=36)
        for panel in PANELS:
            rows, names, work = setup(panel)
            self.assertEqual(len(rows), sizes[panel])
            self.assertEqual(names[:2], ("cob", "base"))
            self.assertEqual(len(set(names)), len(names))
            self.assertEqual(len(names), 4 if panel in ("fringe", "blocks") else 8)
            self.assertTrue(work > 0)
            for row in rows:
                _, m, n, k = row.split()
                self.assertTrue(all(0 < int(d) <= 65536 for d in (m, n, k)))
                self.assertNotIn((m, n, k), all_shapes)
                all_shapes.add((m, n, k))
        self.assertEqual(len(all_shapes), 492)
        self.assertEqual(len(all_shapes & common()), 3)

    def simulate(self, bad=False):
        methods = ("cob", "base", "maxmul", "openblas")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for seed in SEEDS:
                with gzip.open(folder / f"demo-{seed}.csv.gz", "wt", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    for r in range(4):
                        order = [(r + seed + offset) % 4 for offset in (0, 1, -1, 2)]
                        if not seed % 2:
                            order.reverse()
                        for position, i in enumerate(order):
                            value = (1, 4, 3, 2)[i]
                            cpu = 7 if bad and i == 2 else value
                            writer.writerow(["demo", 8, 8, 8, seed, r, position, methods[i],
                                             10, value, .001, cpu, value, 1, .0001, 0])
            with contextlib.redirect_stdout(io.StringIO()):
                return balanced.replay("demo", folder, ["demo 8 8 8"], SEEDS, methods, 5120, True)

    def test_variable_field(self):
        row, = self.simulate()
        self.assertEqual(row["best"], "openblas")
        self.assertEqual(row["speed"], 2.)
        self.assertEqual(row["base_speed"], .5)

    def test_reject_extra_workers(self):
        with self.assertRaisesRegex(ValueError, "CPU ratio"):
            self.simulate(bad=True)


if __name__ == "__main__":
    unittest.main()
