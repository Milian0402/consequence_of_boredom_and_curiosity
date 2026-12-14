"""Replay full-scale results including the eligibility boundary."""
import csv
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pairs
import unit


class UnitTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = folder = Path(work.name)
        self.score = unit.reader(folder)
        (folder / "unit.txt").write_text("square 256 256 256\n")
        pin = {"sources": {p.name: unit.digest(p) for p in unit.SOURCES}}
        (folder / "unit.json").write_text(json.dumps(pin))

    def measure(self, errors):
        score = self.score
        batch, copies = score.schedule("unit", 256, 256, 256)
        for seed in score.SEEDS:
            with gzip.open(self.folder / f"unit-{seed}.csv.gz", "wt") as stream:
                writer = csv.writer(stream)
                writer.writerow(pairs.FIELDS)
                for r in range(score.ROUNDS):
                    for position in range(len(score.METHODS)):
                        p = position if seed % 2 else len(score.METHODS) - 1 - position
                        step = (p + 1) // 2 if p % 2 else -(p // 2)
                        method = score.METHODS[(seed + r + step) % len(score.METHODS)]
                        error = errors.get(method, .001) if seed == score.SEEDS[-1] else .001
                        time = {"cob": 2, "apple": 1, "mp": 3}.get(method, 4)
                        code = int(method in score.JIT)
                        writer.writerow(["square", 256, 256, 256, seed, r, position, method,
                                         batch, time, error, time, time, copies, .0001, code])
        with patch("builtins.print"):
            row, = unit.report(self.folder, score, table=True)
        return row

    def test_strict_cutoff(self):
        row = self.measure({"apple": .002001, "mp": .002})
        self.assertEqual(row["speed"], .5)
        self.assertEqual(row["best"], "apple")
        self.assertEqual(row["eligible_speed"], 1.5)
        self.assertEqual(row["best_eligible"], "mp")
        self.assertEqual(row["failed"], "apple")
        with (self.folder / "errors.csv").open() as source:
            entry, = csv.DictReader(source)
            self.assertEqual(float(entry["apple"]), .002001)

    def test_cob_outside_limit(self):
        row = self.measure({"cob": .008})
        self.assertFalse(row["cob_pass"])
        self.assertEqual(row["eligible_speed"], "")

    def test_collection_limit(self):
        for error in (.008001, -1, float("nan")):
            with self.assertRaisesRegex(ValueError, "failed FP64"):
                self.measure({"apple": error})


if __name__ == "__main__":
    unittest.main()
