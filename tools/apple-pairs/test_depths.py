"""Verify the additional server shapes and the original absolute error cutoff."""
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import depths
from pairs import FIELDS


class ServerTest(unittest.TestCase):
    def test_driver(self):
        source = depths.driver()
        self.assertIn("std::max({m, n, k}) > 65536 &&", source)
        self.assertIn("k == 500000", source)
        self.assertIn("!std::isfinite(method.error)", source)
        self.assertEqual(set(depths.ALL_RIVALS) - set(depths.RIVALS), {"xsmm", "cached"})
        self.assertEqual(len(depths.CASES), 6)
        self.assertEqual({tuple(map(int, x.split()[1:])) for x in depths.CASES},
                         {(m, n, 500000) for m in (512, 1024) for n in (1, 2, 4)})

    def test_replay(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            sources = {p.name: depths.digest(p) for p in depths.SOURCES}
            (folder / "depths.json").write_text(json.dumps({"sources": sources}))
            methods = ("cob", "base", *depths.RIVALS)
            count = len(methods)
            for seed in depths.SEEDS:
                cases = depths.CASES if seed % 2 else depths.CASES[::-1]
                with gzip.open(folder / f"depths-{seed}.csv.gz", "wt") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    for index, case in enumerate(cases):
                        for r in range(count):
                            for j in range(count):
                                p = j if seed % 2 else count - 1 - j
                                step = (p + 1) // 2 if p % 2 else -(p // 2)
                                q = methods[(seed + index + r + step) % count]
                                error = .03 if seed == depths.SEEDS[0] and q == "mp" else .002
                                us = {"mp": 1, "cob": 2, "apple": 3}.get(q, 4)
                                code = int(q in ("cached", "xsmm"))
                                writer.writerow([*case.split(), seed, r, j, q, 1, us, error,
                                                 us, us, 1, .001, code])
            with patch("builtins.print"):
                rows = depths.report(folder, folder, True)
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(row["speed"], .5)
                self.assertEqual(row["failed"], "mp")
                self.assertEqual(row["best_eligible"], "apple")
                self.assertEqual(row["eligible_speed"], 1.5)


if __name__ == "__main__":
    unittest.main()
