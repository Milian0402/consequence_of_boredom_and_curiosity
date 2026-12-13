#!/usr/bin/env python3
"""Check bounded positive and correlated inputs separately from the speed test."""
import argparse
import csv
import ctypes as ct
import sys
from pathlib import Path

import numpy as np


# The 4096 control repeats the earlier positive-input study's RNG and seed.
# Other controls cross depth and workspace boundaries, down to a single dot.
SEED = 204716321 + 7919 * 3
SHAPES = (
    (4096, 4096, 4096), (3072, 3072, 3072), (2048, 2048, 2048),
    (2048, 1024, 2048), (4096, 7168, 2048), (4096, 256, 4096),
    (5120, 256, 13824), (128, 2112, 7168), (128, 1024, 8096),
    (256, 512, 8191), (64, 512, 32768), (513, 1025, 6145),
    (512, 1024, 6143), (512, 2048, 24575), (17, 128, 65536),
    (1, 128, 65536), (2, 128, 32768), (5, 128, 32768),
    (7, 4096, 16384), (256, 2, 32768), (512, 32, 32768),
    (4096, 1, 8192), (257, 63, 32768), (256, 256, 8192),
    (1024, 1, 32768), (1024, 2, 8192), (1024, 8, 8192), (1, 1, 65536),
)
# Partly cancelling terms, a shifted distribution and repeated products
# exercise different failure modes from the all-positive sample.
ADDITIONAL = ((256, 512, 5551), (64, 512, 32768), (71, 189, 48344),
              (128, 256, 65536), (1, 128, 65536), (1024, 256, 8192),
              (257, 63, 32768), (128, 128, 24575))
CONSTANTS = ((4096, 4096, 4096), (513, 515, 1025), (1, 128, 65536))
# Whole-dot cosines can miss near-parallel halves or quarters that
# cancel. Both one- and two-level products are sensitive to this case.
BANDS = ((3072, 2, 3277 / 8192), (4096, 4, 6555 / 16384),
         (6656, 4, 6555 / 16384), (6656, 8, 6555 / 16384))
I, P, D = ct.c_int, ct.c_void_p, ct.c_double


def function(library, symbol, arguments):
    f = getattr(library, symbol)
    f.argtypes = arguments
    f.restype = None
    return f


def measure(writer, methods, case, a, b, reference):
    """Report all failures. The old revision is a historical control."""
    m, k = a.shape
    n = b.shape[1]
    result = np.empty((m, n), dtype=np.float32)
    ok = True
    for name, gemm in methods.items():
        result.fill(np.nan)
        gemm(m, n, k, a.ctypes.data, k, b.ctypes.data, n, result.ctypes.data, n)
        error = np.abs(reference - result)
        failed = np.count_nonzero(~(error <= 0.002))
        writer.writerow((case, m, n, k, name, m * n, failed, f"{error.max():.10g}",
                         f"{np.sqrt(np.mean(np.square(error, dtype=np.float64))):.10g}"))
        if failed and name == "cob":
            ok = False
    return ok


def reference(dgemm, a, b):
    m, k = a.shape
    n = b.shape[1]
    ref = np.empty((m, n), dtype=np.float64)
    ad, bd = a.astype(np.float64), b.astype(np.float64)
    dgemm(101, 111, 111, m, n, k, 1., ad.ctypes.data, k, bd.ctypes.data, n, 0.,
          ref.ctypes.data, n)
    return ref


def long_inputs(writer, methods, dgemm):
    """Check the six server products outside the timing harness depth range."""
    k = 500_000
    ok = True
    for n in (1, 2, 4):
        for m in (512, 1024):
            rng = np.random.Generator(np.random.PCG64(SEED + m + 7 * n + 31 * k))
            # The larger A is about 1.91 GiB. Convert only a block of
            # rows at a time for the double-precision reference.
            a = rng.random((m, k), dtype=np.float32)
            b = rng.random((k, n), dtype=np.float32)
            a -= .5
            b -= .5
            ref = np.empty((m, n), dtype=np.float64)
            for i in range(0, m, 32):
                ref[i:i+32] = reference(dgemm, a[i:i+32], b)
            ok &= measure(writer, methods, "server_signed", a, b, ref)
            del a, b
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--server-depths", action="store_true",
                        help="run only the six K=500000 accuracy checks (over 2 GiB of RAM)")
    args = parser.parse_args()
    print(f"NumPy {np.__version__}, PCG64 seeds {SEED}, 789445", file=sys.stderr)
    accelerate = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    if accelerate.BLASSetThreading(1) or accelerate.BLASGetThreading() != 1:
        raise RuntimeError("expected single-threaded Accelerate")
    dgemm = function(accelerate, "cblas_dgemm", [I, I, I, I, I, I, D, P, I, P, I, D, P, I])
    methods = {
        name: function(ct.CDLL(str((args.build / f"{name}.dylib").resolve())),
                       "cob_sgemm_rowmajor", [I, I, I, P, I, P, I, P, I])
        for name in ("base", "cob")
    }
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("inputs", "m", "n", "k", "name", "cells", "failed", "max_error", "rms"))
    if args.server_depths:
        return 0 if long_inputs(out, methods, dgemm) else 1
    ok = True
    for m, n, k in SHAPES:
        rng = np.random.Generator(np.random.PCG64(SEED))
        a = rng.random((m, k), dtype=np.float32)
        b = rng.random((k, n), dtype=np.float32)
        ref = reference(dgemm, a, b)
        ok &= measure(out, methods, "positive", a, b, ref)
        # Signs change both operands but leave every product term unchanged.
        a[:, k // 2:] *= -1
        b[k // 2:, :] *= -1
        ok &= measure(out, methods, "paired_signs", a, b, ref)
        del a, b, ref
    for m, n, k in ADDITIONAL:
        rng = np.random.Generator(np.random.PCG64(789445))
        x = rng.random((m, k), dtype=np.float32)
        y = rng.random((k, n), dtype=np.float32)
        for case in ("masked", "shifted", "two_values", "periodic"):
            if case == "masked":
                a, b = .5 * x + .5, .5 * y + .5
                a[:, ::3] *= -1
            elif case == "shifted":
                a, b = .7 * (x - .5) + .65, .7 * (y - .5) + .65
            elif case == "two_values":
                a, b = np.rint(x), np.rint(y) * np.float32(.61)
            else:
                a = np.full_like(x, .75)
                b = np.full_like(y, 10923 / 16384)
                a[:, 1::4] = 0
            ok &= measure(out, methods, case, a, b, reference(dgemm, a, b))
            del a, b
        del x, y
    for m, n, k in CONSTANTS:
        a = np.full((m, k), 0.75, dtype=np.float32)
        b = np.full((k, n), 10923 / 16384, dtype=np.float32)
        # Keep the reference in binary64 even under NumPy scalar promotion.
        ref = np.float64(k * (0.5 + 2 ** -16))
        ok &= measure(out, methods, "constant", a, b, ref)
    for n, bands, value in BANDS:
        odd = (np.arange(n) // (n // bands)) % 2 == 1
        signs = np.where(odd, -1., 1.)[:, None]
        a = (signs * np.where(odd, -.25, .375)).astype(np.float32)
        b = np.full((n, n), value, dtype=np.float32)
        # Each row has n/2 copies of each exactly representable term.
        ref = signs * (n / 2 * (.375 - .25) * value)
        ok &= measure(out, methods, f"bands_{bands}", a, b, ref)
        del a, b, ref
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
