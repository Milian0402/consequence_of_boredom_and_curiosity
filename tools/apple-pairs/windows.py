#!/usr/bin/env python3
"""Check reductions made by joining correlated and independent blocks."""
import argparse
import csv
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--before", type=Path, help="another shared library for comparison")
    args = parser.parse_args()
    methods = {}
    if args.before:
        methods["before"] = library(args.before)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("test gram m n k row col name target actual max_error passed".split())
    bad = dict.fromkeys(methods, 0)
    count = 0
    for inputs in cases():
        count += 1
        for result in evaluate(methods, *inputs):
            out.writerow(result)
            bad[result[7]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
