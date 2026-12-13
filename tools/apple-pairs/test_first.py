"""Offline checks for the fresh-process schedule and replay."""
import csv
import gzip
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import first


def sample(job):
    us = 1 if job[6] == "cob" else 3 if job[6] == "base" else 2
    jit = 1234 if job[6] in ("xsmm", "cached") else 0
    return list(job) + list(map(str, (us, us, us, .001, .0001, jit)))


class FirstTest(unittest.TestCase):
    def test_schedule(self):
        slots, before, seeds = Counter(), Counter(), Counter()
        previous = None
        for job in first.jobs():
            case = job[:4]
            seed, position, method = job[4:]
            slots[case, position, method] += 1
            seeds[case, seed, method] += 1
            if position != "0":
                self.assertNotEqual(previous, method)
                before[case, previous, method] += 1
            previous = method
        for counts, total in ((slots, 35 * 16**2), (before, 35 * 16 * 15),
                              (seeds, 35 * 16**2)):
            self.assertEqual(len(counts), total)
            self.assertEqual(set(counts.values()), {1})

    def test_one_call(self):
        for job in first.jobs():
            row = sample(job)
            self.assertEqual(first.check(job, row)[0], int(row[7]))
            for i, bad in ((4, "-1"), (5, "-1"), (6, "unknown"), (7, "nan"),
                           (8, "inf"), (9, "-2"), (10, ".0021"), (11, ".0015"),
                           (12, "-1")):
                with self.assertRaises(ValueError):
                    first.check(job, row[:i] + [bad] + row[i + 1:])
            if int(job[5]) == 15:
                break

    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch("builtins.print"):
            folder = Path(tmp)
            for name in ("binaries.sha256", "protocol.sha256", "revisions.txt"):
                (folder / name).write_text("test")
            pin = dict(inputs=first.metadata(folder))
            (folder / "first.json").write_text(json.dumps(pin))
            raw = folder / "first.csv"
            jobs = first.jobs()
            with raw.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(first.HEADER)
                writer.writerow(sample(next(jobs)))
                stream.flush()
                self.assertEqual(first.read(folder, partial=True)[2], 1)
                with self.assertRaises(ValueError):
                    first.read(folder)
                writer.writerows(map(sample, jobs))
            valid = raw.read_bytes()
            # Simulate another CPU worker on one shape, even if it is
            # too short to change that method's whole-panel CPU ratio.
            changed = list(sample(next(first.jobs())))
            old = ",".join(changed).encode()
            changed[8] = "45"
            raw.write_bytes(valid.replace(old, ",".join(changed).encode(), 1))
            with self.assertRaisesRegex(ValueError, "CPU ratio"):
                first.read(folder)
            raw.with_suffix(".csv.gz").write_bytes(gzip.compress(valid))
            raw.unlink()
            result = folder / "scores.csv"
            first.score(folder, result)
            with result.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 35)
            for row in rows:
                self.assertEqual(float(row["speed"]), 2.)
                self.assertEqual(float(row["base"]), 3.)
            (folder / "revisions.txt").write_text("different")
            with self.assertRaises(ValueError):
                first.read(folder)


if __name__ == "__main__":
    unittest.main()
