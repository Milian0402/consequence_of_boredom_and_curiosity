#!/usr/bin/env python3
"""Check large cancellations, interleaved signs and the output rounding limit.

Run from the repository root. Each synthetic matrix repeats a single
dot product or has several equal rows or columns. This lets us verify
every entry, including the distractor outputs, at modest cost.
"""
import argparse
import csv
import gzip
import hashlib
import io
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
LIMIT = .002
HEADERS = ("group", "case", "m", "n", "k", "pad", "side", "offset", "build",
           "expected", "actual", "error", "rounding_floor", "passed")


def scale(np):
    rng = random.Random(383565)
    for m in (1, 2, 3, 4, 5, 8, 11, 16, 19, 32, 63, 128):
        for n in (5, 16, 17, 31, 32, 33, 48, 63, 64):
            for k in (302, 413, 512, 577, 768, 1024, 1184, 1319, 1536, 1781,
                      2048, 2207, 2512, 2871, 3200):
                if k > 1184 and m > 16 and n > 32:
                    continue
                for pad in (0, 3):
                    a = np.full((m, k + pad), np.nan, dtype="f")
                    b = np.full((k, n + pad), np.nan, dtype="f")
                    left = rng.randrange(2)
                    for name in ("early", "large", "later"):
                        a[:, :k] = 1.
                        b[:, :n] = 1 / 256
                        if name == "large":
                            offset = -1
                            b[:, :n] = 0.
                            b[:k//2*2:2, :n] = 2.**125
                            b[1:k//2*2:2, :n] = -(2.**125)
                            exact = 0.
                        else:
                            offset = 0 if name == "early" else 4 * rng.randint(1, k//4 - 1)
                            b[offset, :n] = 65536.
                            b[offset + 2, :n] = -65536.
                            exact = (k - 2) / 256
                        if left:
                            a[:, :k] = b[:, :1].T
                            b[:, :n] = 1.
                        yield name, a[:, :k], b[:, :n], pad, "A" if left else "B", offset, exact


def interleaved(np):
    # The first column alternates signs. In the latter half of
    # a group the positive terms move slightly closer to zero.
    # Gaps interrupt repeated runs, including at the quarter points.
    for k in (2048, 2560, 3072, 3584, 4096, 4608, 5120, 6144, 7168, 8192, 12288, 16384):
        t = np.arange(k)
        omit = (t < 32) | (t >= k - 8) | ((t >= 113) & ((t - 113) % 241 < 8))
        for q in (k//4, k//2, 3*k//4):
            omit |= (t >= q - 4) & (t < q + 8)
        keep = ~omit.reshape(-1, 4).any(axis=1)
        rank = keep.reshape(-1, 128).cumsum(axis=1).reshape(-1).repeat(4)
        x = keep.repeat(4).astype("f")
        sign = np.where(t % 2, -1., 1.)
        delta = np.where((rank > 64) & (t % 2 == 0), 2.**-18, 0.)
        first = x * (sign - delta)
        other = x * sign * (1 + t % 509) / 2048.
        # All entries of A are zero or one and the omitted B rows
        # are zero, so these two sums are the exact dot products.
        target = math.fsum(first), math.fsum(other)
        for n in (5, 16, 17, 31, 32, 33, 48, 63, 64, 65, 129, 257):
            b = np.empty((k, n), dtype="f")
            b[:, 0], b[:, 1:] = first, other[:, None]
            ref = np.full((1, n), target[1], dtype="d")
            ref[0, 0] = target[0]
            for m in (1, 2, 3, 4, 5, 16):
                a = np.tile(x, (m, 1))
                yield "alternating", a, b, 0, "B", 0, ref
                yield "alternating", b.T.copy(), a.T.copy(), 0, "A", 0, ref.T


def floor(np):
    for k in (32769, 65536, 65537, 131073):
        a = np.ones((1, k), dtype="f")
        b = np.ones((k, 1), dtype="f")
        b[-1] = 1 / 256
        yield "rounding", a, b, 0, "B", k-1, k-1+1/256


def check_build(path, revision):
    folder = path.parent
    if "cob " + revision not in (folder / "revisions.txt").read_text().splitlines():
        raise ValueError(f"{path} expected revision {revision}")
    signature = hashlib.sha256(path.read_bytes()).hexdigest() + "  ./cob.dylib"
    if signature not in (folder / "binaries.sha256").read_text().splitlines():
        raise ValueError(f"{path} does not match the recorded library")


def produce(path, before, after):
    import numpy as np
    sys.path.insert(0, "tools/apple-pairs")
    from rounding import library
    check_build(before, "07f12122b5b43b27aa8981b4306f5d1a6675e23a")
    check_build(after, "29b200aaa39eb1d129c4ea12503de474bd0fd086")
    methods = [("07f1212", library(before)), ("29b200a", library(after))]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(HEADERS)
    for suite in (scale, interleaved, floor):
        for i, (name, a, b, pad, side, offset, target) in enumerate(suite(np)):
            m, k = a.shape
            n = b.shape[1]
            c = np.empty((m, n), dtype="f")
            ref = np.asarray(target, dtype="d")
            nearest = float(np.max(np.abs(ref.astype("f").astype("d") - ref)))
            row = (name, i, m, n, k, pad, side, offset)
            for label, gemm in methods:
                c.fill(np.nan)
                gemm(m, n, k, a.ctypes.data, k+pad, b.ctypes.data, n+pad, c.ctypes.data, n)
                error = float(np.max(np.abs(c - ref)))
                writer.writerow((*row, label, float(ref.flat[0]), float(c[0, 0]), error,
                                 nearest, int(error <= LIMIT)))
    with path.open("xb") as stream:
        stream.write(gzip.compress(text.getvalue().encode(), mtime=0))


def replay(path):
    counts, cells, misses, floors = {}, {}, {}, {}
    previous = None
    with gzip.open(path, "rt") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames) != HEADERS:
            raise ValueError("unexpected header")
        for r in reader:
            name = r["group"]
            if name in ("early", "large", "later"):
                name = "scale"
            key = name, r["build"]
            case = [r[f] for f in HEADERS[:8]] + [r["expected"], r["rounding_floor"]]
            if previous is None:
                if r["build"] != "07f1212":
                    raise ValueError("wrong baseline")
                previous = case
            elif previous != case or r["build"] != "29b200a":
                raise ValueError("unmatched cases")
            else:
                previous = None
            error, least = float(r["error"]), float(r["rounding_floor"])
            if not (0 <= least <= error < math.inf and
                    abs(float(r["actual"]) - float(r["expected"])) <= error and
                    (error <= LIMIT) == bool(int(r["passed"]))):
                raise ValueError(r)
            counts[key] = counts.get(key, 0) + 1
            cells[key] = cells.get(key, 0) + int(r["m"]) * int(r["n"])
            misses[key] = misses.get(key, 0) + int(error > LIMIT)
            floors[key] = floors.get(key, 0) + int(least > LIMIT)
            if r["build"] == "29b200a" and error > LIMIT and error != least:
                raise ValueError(r)
    if previous is not None or len(counts) != 6:
        raise ValueError("incomplete pairs")
    for (group, label), count in counts.items():
        key = group, label
        if count != {"scale": 8952, "alternating": 1728, "rounding": 4}[group]:
            raise ValueError("incomplete comparison")
        print(group, label, count, "products,", cells[key], "outputs,",
              misses[key], "above 0.002,", floors[key], "unrepresentable within 0.002")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("table", type=Path, nargs="?", default=HERE / "banks.csv.gz")
    cli.add_argument("--before", type=Path)
    cli.add_argument("--after", type=Path)
    args = cli.parse_args()
    if bool(args.before) != bool(args.after):
        cli.error("provide both libraries to regenerate the archive")
    if args.before:
        produce(args.table, args.before, args.after)
    replay(args.table)
