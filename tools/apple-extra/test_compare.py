"""Small artificial results for the comparison across independent runs."""
import contextlib
import csv
import hashlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import compare


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("next", "extra", "variants", "legacy"):
            (self.root / folder).mkdir()
        build = {}
        for file in ("binaries.sha256", "protocol.sha256", "revisions.txt"):
            (self.root / "next" / file).write_bytes(file.encode())
            build[file] = hashlib.sha256(file.encode()).hexdigest()
        for folder in ("extra", "variants", "legacy"):
            info = dict(primary=dict(build=build), variants=folder == "variants")
            (self.root / folder / "sources.json").write_text(json.dumps(info))
        for name in ("public", "unseen", "edges"):
            self.write("next", name, compare.PRIMARY, "maxmul", 1.10)
            extra = compare.PUBLIC if name == "public" else compare.GENERAL
            self.write("extra", name, extra, "maxmul", .98)
            self.write("variants", name, compare.VARIANTS, "v92", 1.03)
        self.write("legacy", "public", compare.LEGACY, "mm", 1.02)

    def write(self, folder, name, peers, best, speed):
        path = self.root / folder / ("legacy.csv" if folder == "legacy" else f"{name}.csv")
        seeds = (2309, 4218, 6637, 8716) if folder == "next" else (4931, 7254, 12709, 17026)
        with path.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow([*compare.KEY, "best", "speed", "base_speed", *peers.split(),
                          *(f"speed_{s}" for s in seeds)])
            # A different row order tests the shape join.
            sizes = list(range(20 if name == "edges" else 35))
            for n in reversed(sizes) if folder == "variants" else sizes:
                ratio = speed + .0001 * n
                out.writerow([name, 128, n + 1, ord(name[0]), best, ratio, .89,
                              *(ratio if p == best else 2 for p in peers.split()),
                              ratio, ratio, .95, ratio])

    def test_primary_anchors_and_repeats(self):
        with patch.object(compare, "check_measurements"), contextlib.redirect_stdout(io.StringIO()):
            rows = list(csv.DictReader(io.StringIO(compare.report(self.root))))
        self.assertEqual(len(rows), 90)
        self.assertEqual([rows[0][q] for q in ("best", "rivals", "speed")], ["mm", "30", "1.02"])
        self.assertEqual([rows[35][q] for q in ("best", "rivals", "speed")], ["v92", "22", "1.03"])
        self.assertEqual(rows[37]["speed"], "1.0302")
        self.assertEqual(rows[44]["mm"], "")
        self.assertEqual(rows[0]["maxmul"], "1.1")
        self.assertEqual(rows[0]["repeat_folder"], "extra")
        self.assertEqual(rows[0]["repeat_speed"], "0.98")
        self.assertEqual(rows[0]["worst_seed"], "0.95")

    def test_verify_timings_before_combining(self):
        with patch.object(compare.extra.balanced, "replay", return_value=[dict(name="stale")]):
            with self.assertRaisesRegex(ValueError, "summary differs"):
                compare.report(self.root)

    def test_check_published_precision(self):
        path = self.root / "sample.csv"
        path.write_text("method,speed\nmp,1.12345679\n")
        compare.check_table(path, [dict(method="mp", speed=1.1234567893)])
        with self.assertRaisesRegex(ValueError, "summary differs"):
            compare.check_table(path, [dict(method="mp", speed=1.123456781)])

    def test_refuse_changed_build(self):
        (self.root / "next/binaries.sha256").write_text("different")
        with self.assertRaisesRegex(ValueError, "different build"):
            compare.report(self.root)

    def test_refuse_repeated_dimensions(self):
        path = self.root / "next/public.csv"
        data = path.read_text().splitlines()
        path.write_text("\n".join(data + [data[-1]]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(compare.panel(self.root, "public"))

    def test_refuse_incomplete_table(self):
        path = self.root / "variants/edges.csv"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "unmatched sizes"):
            list(compare.panel(self.root, "edges"))


if __name__ == "__main__":
    unittest.main()
