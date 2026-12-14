#!/usr/bin/env python3
"""Check correlations hidden outside the sample in an otherwise mixed product.

Use the same four-dot, full-matrix reference as outliers.py. The two
orientations put the same vectors through different kernels. Cases include
shared signs without repeated magnitudes, periodic magnitudes with
independent signs, quantized inputs and a mixture of ordinary controls.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from outliers import evaluate
from rounding import library


def vectors(k):
    rng = np.random.Generator(np.random.PCG64(112311 + k))
    p = np.arange(k, dtype=np.int64)
    one = np.ones(k, dtype=np.float32)

    def signed(size=k):
        return 2 * rng.random(size, dtype=np.float32) - 1

    x, y = signed() * .5, signed() * .5
    for t in range(8):
        a, b = rng.random((2, k), dtype=np.float32)
        s = np.copysign(one, signed())
        cases = (
            ("paired", s * a, s * b),
            ("high", s * (.7 + .3*a), s * (.82 + .18*b)),
            ("mid", s * (.5 + .5*a), s * (.52 + .48*b)),
            ("low", s * (.25 + .75*a), s * (.15 + .85*b)),
            ("square", s * a, s * a),
            ("unit", s * a, s),
            ("scale", s * .98435, s * b),
            ("positive", .6 + .4*a, .57 + .43*b),
            ("quantized", s * np.round(a*127)/127, s * np.round(b*127)/127),
            ("half", (s*a).astype("e").astype("f"), (s*b).astype("e").astype("f")),
            ("independent", a, signed()),
            ("clipped", s * np.clip(.61 + .2*signed(), 0, 1),
             s * np.clip(.55 + .27*signed(), 0, 1)),
        )
        for name, u, v in cases:
            yield f"{name}_{t}", x, y, u, v
    for period in (3, 5, 7, 9, 13, 16, 19, 23, 24, 27, 31, 32, 49, 60, 64, 127,
                   128, 255, 256, 257, 511, 512, 513, 1024, 2091):
        a, b = [np.resize(w, k) for w in rng.random((2, period), dtype=np.float32)]
        for direction in ("random", "repeated"):
            source = signed() if direction == "random" else np.resize(signed(period), k)
            s = np.copysign(one, source)
            yield f"{direction}_{period}", x, y, s * a, s * b
            yield f"{direction}_mid_{period}", x, y, s * (.42 + .58*a), s * (.55 + .45*b)
            yield f"{direction}_high_{period}", x, y, s * (.8 + .2*a), s * (.7 + .3*b)
        yield f"aligned_{period}", x, y, .42 + .58*a, .55 + .45*b
        yield f"dense_{period}", a, b, a, b
        yield (f"shifted_{period}", x, y, np.where(p < period, x, s * .991),
               np.where(p < period, y, s * .913))
        yield (f"reduced_{period}", x, y, np.where(p == 0, x, s * a),
               np.where(p % 4 == 0, .62 * s, s * b))
        yield f"column_{period}", x, y, a, one
        yield f"ratio_{period}", x, y, a, .5 + .5*a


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
    out.writerow("test m n k row col name target actual max_error passed".split())
    bad = dict.fromkeys(methods, 0)
    count = 0
    for k in (302, 319, 321, 384, 507, 512, 1001, 1536, 2560, 3072, 4095, 4096,
              6143, 8191, 8192, 8193, 11264, 16384, 22131, 24576, 32768, 46619, 65536):
        for name, x, y, a, b in vectors(k):
            for m, n in ((16, 64), (64, 16)):
                count += 1
                for result in evaluate(methods, name, m, n, x, y, 0, 0, a, b):
                    out.writerow(result)
                    bad[result[6]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
