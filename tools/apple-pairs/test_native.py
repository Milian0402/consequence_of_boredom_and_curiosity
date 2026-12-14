"""Check the exact generator, seed order and per-shape admission rule."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native
from pairs import FIELDS
import unit


class NativeTest(unittest.TestCase):
    def test_driver(self):
        source = native.driver()
        self.assertIn("0x9e3779b9u ^ (m * 131u + n * 17u + k + seed * 17777u)", source)
        self.assertIn("*state = *state * 1664525u + 1013904223u;", source)
        self.assertIn("((bits >> 8) % 2001u) - 1000", source)
        self.assertIn("(float)value / 997.0f", source)
        self.assertNotIn("mt19937", source)
        self.assertIn("method.error > 0.008", source)
        self.assertEqual(native.SEEDS, (0, 1, 2, 3))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            score = unit.reader(folder)
            pin = {"sources": {p.name: native.digest(p) for p in native.SOURCES},
                   "earlier": ["cob " + native.PREVIOUS], "revisions": ["cob " + "2" * 40],
                   "before": "1" * 64, "after": "2" * 64}
            (folder / "native.json").write_text(json.dumps(pin))
            methods = ("cob", "base", *native.PEERS)
            count = len(methods)
            cases = native.PUBLIC.read_text().splitlines()
            for seed in native.SEEDS:
                with gzip.open(folder / f"native-{seed}.csv.gz", "wt") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    for index, case in enumerate(cases if seed % 2 else cases[::-1]):
                        batch, copies = score.schedule("native", *map(int, case.split()[1:]))
                        for r in range(count):
                            for j in range(count):
                                p = j if seed % 2 else count - 1 - j
                                step = (p + 1) // 2 if p % 2 else -(p // 2)
                                q = methods[(seed + index + r + step) % count]
                                error = .0021 if seed == 0 and q == "mp" else .002
                                us = {"mp": 1, "cob": 2, "apple": 3}.get(q, 4)
                                writer.writerow([*case.split(), seed, r, j, q, batch, us, error,
                                                 us, us, copies, .001, 0])
            with patch("builtins.print"):
                rows = native.report(folder, folder, score, True)
            self.assertEqual(len(rows), 35)
            for row in rows:
                self.assertEqual(row["speed"], .5)
                self.assertEqual(row["failed"], "mp")
                self.assertEqual(row["best_eligible"], "apple")
                self.assertEqual(row["eligible_speed"], 1.5)


if __name__ == "__main__":
    unittest.main()
