#!/usr/bin/env python3
"""Check complete FP32 outputs against accurately summed products of two vectors.

Repeat one row and one column over each matrix. This lets us verify every
entry on large, deliberately ill-conditioned inputs using one reference dot.
These inputs are outside the timing experiments.
"""
import argparse
import csv
import ctypes as ct
import math
from pathlib import Path
import sys

import numpy as np


def library(path):
    gemm = ct.CDLL(str(path.resolve())).cob_sgemm_rowmajor
    integer, ptr = ct.c_int, ct.c_void_p
    gemm.argtypes = [integer, integer, integer, ptr, integer, ptr, integer, ptr, integer]
    gemm.restype = None
    return gemm


def repeated():
    for m, n in ((17, 64), (5, 37), (1, 128), (3, 1), (256, 1), (129, 2), (63, 4)):
        for k in (255, 319, 383, 447, 511, 512, 1023, 1024, 1535, 2047, 3071, 4095, 8191, 32768):
            x = np.ones(k, dtype=np.float32)
            for bit in (13, 15, 17, 19, 21, 23):
                yield f"near_one_{bit}", m, n, x, x - np.float32(2**-bit)


def cancellation():
    for m, n, k in ((17, 128, 3072), (128, 345, 8192), (257, 3, 16384),
                    (7, 385, 16383), (1, 4096, 4096), (72, 1, 32768),
                    (2560, 2560, 2560), (2795, 2795, 2795), (4096, 4096, 4096),
                    (3072, 5888, 4608), (6656, 6656, 6656)):
        h = k // 2
        x, y = np.ones((2, k), dtype=np.float32)
        x[:h] = 2**-15
        y[h:] = 0
        yield "separate", m, n, x, y
        yield "swap", m, n, y, x
        yield "reverse", m, n, x[::-1], y[::-1]
        x, y = np.ones((2, k), dtype=np.float32)
        x[1::2] = 2**-14
        y[::2] = 0
        yield "interleave", m, n, x, y
        x, y = np.ones((2, k), dtype=np.float32)
        x[h:] = .35
        y[:h] = .25
        y[h:] = -.25 / .35
        yield "unequal_halves", m, n, x, y
        for bands in (2, 4, 8, 16):
            rng = np.random.Generator(np.random.PCG64(739391 + bands + k))
            sign = np.where(np.arange(k) * bands // k % 2, -1, 1).astype(np.float32)
            a, b = rng.random((2, k), dtype=np.float32)
            yield f"bands_{bands}", m, n, a, b * sign
            yield f"shifted_{bands}", m, n, .7 + .3 * a, (.55 + .45 * b) * sign
            yield f"masked_{bands}", m, n, .727 * np.rint(a), .581 * np.rint(b) * sign


def evaluate(methods, case, m, n, x, y):
    if x.dtype != np.float32 or y.dtype != np.float32 or x.shape != y.shape:
        raise ValueError("expected FP32 vectors of equal lengths")
    k = len(x)
    a = np.broadcast_to(x, (m, k)).copy()
    b = np.broadcast_to(y[:, None], (k, n)).copy()
    c = np.empty((m, n), dtype=np.float32)
    # A product of two finite binary32 numbers is exact in binary64.
    target = math.fsum(float(u) * float(v) for u, v in zip(x, y))
    for label, fn in methods.items():
        c.fill(np.nan)
        fn(m, n, k, a.ctypes.data, k, b.ctypes.data, n, c.ctypes.data, n)
        lo, hi = float(c.min()), float(c.max())
        error = max(abs(lo - target), abs(hi - target))
        if not math.isfinite(lo) or not math.isfinite(hi):
            error = math.inf
        yield (case, m, n, k, label, target, lo, hi, error, int(error <= .002))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--earlier", type=Path, help="directory with the initial comparison build")
    args = parser.parse_args()
    methods = {"base": library(args.build / "base.dylib")}
    if args.earlier:
        methods["initial"] = library(args.earlier / "cob.dylib")
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("inputs m n k name target minimum maximum max_error passed".split())
    failures = dict.fromkeys(methods, 0)
    count = 0
    for generator in (repeated, cancellation):
        for inputs in generator():
            count += 1
            for row in evaluate(methods, *inputs):
                failures[row[4]] += 1 - row[-1]
                out.writerow(row)
    print(f"{count} products per method, failures {failures}", file=sys.stderr)
    return int(failures["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
