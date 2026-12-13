"""Sanity checks for paired ratios, order validation and full-panel replay."""
import csv
import gzip
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import score
import sensitivity


class TestReplay(unittest.TestCase):
    def test_stability(self):
        self.assertEqual(sensitivity.sign_test([1, 1, 1]), 1.)
        self.assertEqual(sensitivity.sign_test([2., 2., .9, .8]), 1.)
        self.assertEqual(sensitivity.sign_test([2., 2., 2., 2., 2., 1.]), .0625)
        values = {method: {(s, r): 5. for s in score.SEEDS for r in range(score.ROUNDS)}
                  for method in score.METHODS}
        for seed, r in values["cob"]:
            values["cob"][seed, r] = 1.
            values["mp"][seed, r] = 2. if seed in score.SEEDS[:2] else .75
            values["maxmul"][seed, r] = 1.25
        row = sensitivity.analyze(("sq", "8", "8", "8"), values, random.Random(7))
        self.assertEqual(row["speed"], 1.25)
        self.assertEqual(row["first"], 1.25)
        self.assertEqual(row["last"], .75)
        self.assertEqual(row["seeds_ahead"], 2)
        self.assertEqual(row["paired_lo"], 1.25)
        self.assertEqual(row["paired_hi"], 1.25)

    def test_batch(self):
        self.assertEqual(score.schedule("public", 256, 256, 256), (238, 1))
        self.assertEqual(score.schedule("rotating", 23, 1379, 199), (540, 108))
        self.assertEqual(score.schedule("rotating", 4096, 4096, 4096), (3, 3))

    def test_scorer_pin(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "protocol.sha256").write_text("0" * 64 + "  ./score.py\n")
            with self.assertRaisesRegex(ValueError, "wrong scorer"):
                score.load("public", folder)

    def test_paired(self):
        # This shape's fastest rival by median raw time differs from the
        # fastest by paired ratios. The rival must also stay fixed per shape.
        cases = {"cob": [1., 10., 100.], "base": [2., 20., 200.],
                 "mp": [1., 30., 200.], "maxmul": [4., 15., 400.]}
        data = {method: {(0, i): val for i, val in enumerate(cases.get(method, [99., 99., 999.]))}
                for method in score.METHODS}
        result = score.metrics(data)
        self.assertEqual(result["best"], "mp")
        self.assertEqual(result["speed"], 2.)
        self.assertEqual(result["base_speed"], 1.)
        self.assertEqual(result["fastest_us"], 15.)

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as work, patch.object(score, "SEEDS", (3, 4)):
            folder = Path(work)
            (folder / "test.txt").write_text("square 256 256 256\n")
            names = list(score.METHODS)
            shifts = [0]
            for i in range(1, len(names)):
                shifts.append(-shifts[-1] + (i % 2))
            with patch.object(score, "HERE", folder):
                def write(seed, change=None):
                    with gzip.open(folder / f"test-{seed}.csv.gz", "wt") as dest:
                        writer = csv.writer(dest)
                        writer.writerow("family m n k seed round position name batch us error "
                                        "process_us thread_us copies rms jit_bytes".split())
                        for r in range(score.ROUNDS):
                            seq = shifts if seed % 2 else shifts[::-1]
                            for pos, shift in enumerate(seq):
                                name = names[(r + seed + shift) % len(names)]
                                row = ["square", 256, 256, 256, seed, r, pos, name, 238, 1, 0, 1, 1, 1, 0,
                                       1256 if name in score.JIT else 0]
                                if change and not (r or pos):
                                    if change[0] is None:
                                        continue
                                    row[change[0]] = change[1]
                                writer.writerow(row)

                write(3)
                write(4)
                timings, _, _, _ = score.load("test", folder)
                self.assertEqual(len(timings), 1)
                for change in [(None, None), (6, 1), (7, "missing"), (8, 237),
                               (9, "nan"), (10, .003), (11, 500), (13, 3), (14, .001), (14, "nan"), (15, 42)]:
                    write(4, change)
                    with self.assertRaises(ValueError):
                        score.load("test", folder)


if __name__ == "__main__":
    unittest.main()
