#!/usr/bin/env python3
"""Check reductions made by joining correlated and independent blocks."""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

from cancellation import evaluate, library, signed


def cases():
    for k in (2048, 4096, 8192, 16384, 32768, 65536):
        rng = np.random.default_rng(116904 + k)
        a = signed(rng, (128, k)) / 2
        b = a.T.copy()
        other = signed(rng, (k, 131)) / 2
        t = np.arange(k, dtype=np.int32)
        px, py = signed(rng, (2, k)) / 2
        sign = np.where(signed(rng, k) >= 0, 1, -1).astype(np.float32)
        for width in (128, 256, 512, 1024):
            direction = np.where(t & width, -1, 1).astype(np.float32)
            for level in (.5, .25, .125):
                x = (level + (1 - level) * rng.random(k, dtype=np.float32)).clip(level + .001, 1)
                for scale in (.25, .5, 1):
                    y = direction * (level - direction * (width * level * scale * 2.**-24)) / x
                    # Keep each group of two consecutive runs intact.
                    group = t // (2 * width)
                    count = k // (2 * width)
                    for tag, mask in (
                        ("all", group >= 0), ("prefix", group < count // 4),
                        ("suffix", group >= count // 2),
                        ("outside", (group < count // 4) | (group >= count // 2)),
                        ("alternate", group % 2 == 0),
                        ("interrupted", group % 4 != 2),
                    ):
                        if not np.any(mask) or (tag != "all" and np.all(mask)):
                            continue
                        for fill in ("plain",) if tag == "all" else ("zero", "mixed", "oneside"):
                            name = f"{tag}_{fill}_{width}_{level:g}_{scale:g}"
                            a[1] = b[:, 1] = np.where(mask, sign * x, px if fill == "mixed" else 0)
                            a[2] = b[:, 2] = other[:, 2] = np.where(
                                mask, sign * y, 0 if fill == "zero" else py)
                            yield name, False, a[:33], other, 1, 2
                            yield name, True, a, b, 1, 2


def islands():
    # Keep correlated terms in the interior, away from both ends.
    for k in (3072, 4096, 6144, 8192, 12288, 16384, 32768, 65536):
        rng = np.random.default_rng(116879 + k)
        a = signed(rng, (128, k)) / 2
        b = a.T.copy()
        other = signed(rng, (k, 131)) / 2
        t = np.arange(k, dtype=np.int32)
        px, py = signed(rng, (2, k)) / 2
        u = rng.random(k, dtype=np.float32)
        sign = np.where(signed(rng, k) >= 0, 1, -1).astype(np.float32)
        for width, level in itertools.product((128, 256, 512, 1024), (.5, .25, .125)):
            group = 2 * width
            x = (level + (1 - level) * u).clip(level + .001, 1)
            for start in (147, 512, (k // 4 // 256) * 256, (k * 5 // 8 // 512) * 512 + 37):
                direction = np.where((t - start) & width, -1, 1).astype(np.float32)
                y = direction * (level - direction * (width * level * 2.**-26)) / x
                for span in sorted({group, 2 * group, max(group, k // 4 // group * group)}):
                    stop = start + span
                    if stop > k - 64:
                        continue
                    mask = (t >= start) & (t < stop)
                    for fill, active in (
                        ("mixed", mask), ("zero", mask), ("holes", mask & (t % 7 != 2)),
                        ("stray", mask & (t % 37 != 5)), ("shift", mask & (t % 2 == 0)),
                    ):
                        name = f"inside_{fill}_{width}_{level:g}_{start}_{span}"
                        zero = fill in ("zero", "holes", "shift")
                        a[1] = b[:, 1] = np.where(active, sign * x, 0 if zero else px)
                        a[2] = b[:, 2] = other[:, 2] = np.where(active, sign * y, 0 if zero else py)
                        yield name, False, a[:33], other, 1, 2
                        yield name, True, a, b, 1, 2


def skinny():
    # Cross the transitions between matrix, vector and multi-column kernels.
    sizes = ((1, 131), (4, 127), (5, 131), (8, 63), (15, 17), (17, 15),
             (33, 8), (128, 4), (64, 3), (127, 2), (127, 1))
    for k in (2048, 4096, 8192, 12288, 16384, 32768, 65536):
        rng = np.random.default_rng(111629 + k)
        a = signed(rng, (128, k)) / 2
        b = signed(rng, (k, 131)) / 2
        t = np.arange(k, dtype=np.int32)
        u = rng.random(k, dtype=np.float32)
        px, py = signed(rng, (2, k)) / 2
        sign = np.where(signed(rng, k) >= 0, 1, -1).astype(np.float32)
        for width, level in itertools.product((128, 256, 512, 1024), (.5, .25, .125)):
            direction = np.where(t & width, -1, 1).astype(np.float32)
            x = (level + (1 - level) * u).clip(level + .001, 1)
            for scale in (.25, .5):
                y = direction * (level - direction * (width * level * scale * 2.**-24)) / x
                for fill, mask in (
                    ("all", t >= 0), ("mix", t < k // 2), ("mostly", t >= k // 2),
                    ("off", (t >= 512) & (t < k - 512)),
                ):
                    for m, n in sizes:
                        name = f"skinny_{fill}_{width}_{level:g}_{scale:g}"
                        i, j = min(1, m - 1), min(2, n - 1)
                        lhs = a[:m].copy()
                        rhs = b[:, :n].copy()
                        lhs[i] = np.where(mask, sign * x, px)
                        rhs[:, j] = np.where(mask, sign * y, py)
                        yield name, False, lhs, rhs, i, j


def partial():
    # Keep both operands within a smaller interval. Shift the onset of the
    # run and its sign reversals independently of the reduction boundaries.
    for k in (4096, 7168, 8192, 16384, 19321, 32768, 65536):
        rng = np.random.default_rng(116420 + k)
        a = signed(rng, (128, k)) / 2
        b = a.T.copy()
        other = signed(rng, (k, 131)) / 2
        t = np.arange(k, dtype=np.int32)
        px, py = signed(rng, (2, k)) / 2
        u = rng.random(k, dtype=np.float32)
        sign = np.where(signed(rng, k) >= 0, 1, -1).astype(np.float32)
        for width, level in itertools.product((128, 256, 512, 1024), (.125, .0625, .03125)):
            group = 2 * width
            for top in (.5, .375, .25, 1.):
                if level >= top * top:
                    continue
                floor = level / top
                x = (floor + (top - floor) * u).clip(floor + .001, top)
                for start in (211, k // 3 + 13, k // 2, k // 7 + 7):
                    direction = np.where((t - start) & width, -1, 1).astype(np.float32)
                    span = ((k - 64 - start) // group) * group
                    if not span:
                        continue
                    mask = (t >= start) & (t < start + span)
                    for ratio in (.25, .5):
                        y = direction * (level - direction * (width * level * ratio * 2.**-24)) / x
                        for fill in ("mixed", "zero", "holes"):
                            name = f"low_{fill}_{width}_{level:g}_{start}_{span}_{top:g}_{ratio:g}"
                            active = mask & (t % 9 != 4) if fill == "holes" else mask
                            zero = fill in ("zero", "holes")
                            a[1] = b[:, 1] = np.where(active, sign * x, 0 if zero else px)
                            a[2] = b[:, 2] = other[:, 2] = np.where(active, sign * y, 0 if zero else py)
                            yield name, False, a[:33], other, 1, 2
                            yield name, True, a, b, 1, 2


SUITES = {"blocks": cases, "islands": islands, "skinny": skinny, "partial": partial}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--before", type=Path, help="another shared library for comparison")
    parser.add_argument("--suite", choices=SUITES, default="blocks")
    args = parser.parse_args()
    methods = {}
    if args.before:
        methods["before"] = library(args.before)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("test gram m n k row col name target actual max_error passed".split())
    bad = dict.fromkeys(methods, 0)
    count = 0
    for inputs in SUITES[args.suite]():
        count += 1
        for result in evaluate(methods, *inputs):
            out.writerow(result)
            bad[result[7]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
