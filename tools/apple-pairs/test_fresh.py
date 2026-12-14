"""Offline checks for the revision-seeded and prepacked comparisons."""
import contextlib
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest

import fresh
from pairs import FIELDS
import reuse


class RevisionTest(unittest.TestCase):
    def test_draws(self):
        for version in ("a" * 40, "12" * 20):
            seen = set()
            for group in fresh.WORK:
                shapes = fresh.draws(group, version)
                self.assertEqual(len(shapes), 32)
                self.assertEqual(shapes, fresh.draws(group, version))
                self.assertNotEqual(shapes, fresh.draws(group, "5" * 40))
                for line in shapes:
                    _, *case = line.split()
                    m, n, k = map(int, case)
                    self.assertTrue(1 <= min(m, n, k) <= max(m, n, k) <= 8192)
                    self.assertNotIn((m, n, k), seen)
                    seen.add((m, n, k))
                self.assertEqual(len({s.split()[0] for s in shapes}), 2)
            self.assertEqual(len(seen), 128)
        with self.assertRaises(ValueError):
            fresh.draws("slim", "shortsha")

    def test_focus_draws(self):
        version = "ca" * 20
        seen = set()
        for name in fresh.FOCUS:
            draws = fresh.draws(name, version)
            self.assertEqual(len(draws), 64)
            self.assertEqual(draws, fresh.draws(name, version))
            self.assertNotEqual(draws, fresh.draws(name, "f" * 40))
            for line in draws:
                label, *case = line.split()
                m, n, k = map(int, case)
                if name == "long_dots":
                    self.assertTrue(1 <= m <= 4 and 1 <= n <= 4 and 8193 <= k <= 65536)
                    self.assertLessEqual(k, int(label[2:]))
                elif name == "column":
                    self.assertTrue(1 <= m <= 512 and n == 1 and 2049 <= k <= 8192)
                elif name == "narrow":
                    self.assertTrue(1 <= m <= 128 and 2 <= n <= 4 and 128 <= k <= 8192)
                else:
                    self.assertTrue(17 <= m <= 256 and 449 <= n <= 2111 and 193 <= k <= 768)
                    self.assertEqual(n % 512 == 0, label == "aligned")
                seen.add((m, n, k))
        self.assertEqual(len(seen), 256)
        with self.assertRaisesRegex(ValueError, "panel"):
            fresh.run(None, None, None, "long_dots", False)

    def test_revision_and_source_check(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            item = dict(revisions=["cob " + "1" * 40], earlier=["cob " + fresh.PREVIOUS],
                        sources=fresh.sources(), before="1" * 64, after="2" * 64)
            pin = folder / "fresh.json"
            pin.write_text(json.dumps(item))
            self.assertEqual(fresh.prepare(folder), "1" * 40)
            with self.assertRaisesRegex(ValueError, "different COB"):
                fresh.distinct(dict(item, after=item["before"]))
            with self.assertRaisesRegex(ValueError, "need a new revision"):
                fresh.distinct(dict(item, revisions=item["earlier"]))
            item["sources"]["bench.cpp"] = "different"
            pin.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError, "different scoring"):
                fresh.prepare(folder)


class PackedTest(unittest.TestCase):
    def test_panel(self):
        rows = (reuse.HERE / "reuse.txt").read_text().splitlines()
        self.assertEqual(len(rows), 160)
        shapes = [tuple(r.split()[1:]) for r in rows]
        self.assertEqual(len(set(shapes)), len(rows))
        fixed = [tuple(r.split()[1:]) for p in ("public", "unseen", "edges")
                 for r in (reuse.RANK / (p + ".txt")).read_text().splitlines()]
        self.assertEqual(shapes[:90], fixed)
        for line in rows[90:]:
            label, *size = line.split()
            m, n, k = map(int, size)
            self.assertEqual(label == "clipped", bool((m | n) % 32))
            self.assertTrue(m >= 16 and n >= 32 and k >= 64)

    def test_pairing(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            cases = ["pair 16 32 64"]
            for seed in reuse.SEEDS:
                with gzip.open(folder / f"ab-{seed}.csv.gz", "wt", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(FIELDS)
                    for r in range(reuse.ROUNDS):
                        for pos in range(2):
                            p = pos if seed % 2 else 1 - pos
                            key = ("cob", "base")[(seed + r + p) % 2]
                            ratio = 2 if seed in reuse.SEEDS[:2] else 4
                            time = 2 if key == "cob" else 2 * ratio
                            writer.writerow(["pair", 16, 32, 64, seed, r, pos, key,
                                             reuse.WORK // (16 * 32 * 64), time, 0,
                                             time, time, 1, 0, 0])
            with contextlib.redirect_stdout(io.StringIO()):
                table = reuse.score_mode(folder, folder, "ab", cases)
            item, = csv.DictReader(io.StringIO(table))
            self.assertEqual([float(item[k]) for k in ("ratio", "first", "last")], [3, 2, 4])
            with self.assertRaisesRegex(ValueError, "invalid pairing"):
                with contextlib.redirect_stdout(io.StringIO()):
                    path = folder / f"ab-{reuse.SEEDS[0]}.csv.gz"
                    data = gzip.decompress(path.read_bytes())
                    batch = str(reuse.WORK // (16 * 32 * 64)).encode()
                    path.write_bytes(gzip.compress(data.replace(b"," + batch + b",", b",1,", 1)))
                    reuse.score_mode(folder, folder, "ab", cases)


if __name__ == "__main__":
    unittest.main()
