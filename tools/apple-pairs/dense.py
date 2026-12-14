#!/usr/bin/env python3
"""Check long dense reductions against FP64, including unequal input scales."""
import argparse
import csv
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

from rounding import library

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apple-rank"))
from stress import D, I, P, function, measure, reference  # noqa: E402


SHAPES = (
    (128, 320, 8192), (64, 128, 8193), (73, 257, 9123), (128, 512, 12288),
    (384, 129, 15513), (107, 513, 16383), (48, 129, 16384), (131, 277, 19999),
    (65, 233, 23837), (127, 320, 30720), (128, 512, 32768), (64, 257, 33001),
    (85, 131, 40127), (128, 192, 49152), (65, 129, 55777), (128, 256, 62577),
    (128, 320, 65536), (33, 267, 65535), (131, 73, 48111), (515, 137, 23339),
)
BOUNDARIES = (
    (25, 117, 8191), (64, 193, 10991), (170, 544, 15360), (31, 128, 16383),
    (32, 127, 16385), (31, 177, 21907), (32, 128, 27689), (226, 225, 32767),
    (513, 131, 32769), (65, 515, 43211), (113, 257, 49151), (114, 257, 49153),
    (1, 273, 51113), (3, 119, 58981), (128, 1, 65473), (67, 3, 65536),
    (31, 512, 65536), (128, 127, 65535), (128, 256, 65536), (139, 257, 65533),
)


def varied():
    for m, n, k in SHAPES:
        rng = np.random.Generator(np.random.PCG64(196025 + m + 31*n + 19*k))
        x = rng.random((m, k), dtype=np.float32)
        y = rng.random((k, n), dtype=np.float32)
        v = rng.random(k, dtype=np.float32)
        yield "positive", x, y
        yield "negative", x, -y
        for frac in (.15, .25, .35, .45, .6):
            yield f"shifted{frac}", frac+(1-frac)*x, frac+(1-frac)*y
        sign = np.where(rng.random(k, dtype=np.float32) < .5, -1, 1).astype(np.float32)
        yield "paired", x*sign, y*sign[:, None]
        yield "higher_right", x, .5+.5*y
        yield "higher_left", .5+.5*x, y
        yield "reshaped_transpose", x, np.resize(np.ascontiguousarray(x.T), (k, n))
        yield "clipped", np.minimum(x, .75), np.minimum(y, .75)
        yield "roots", np.sqrt(x), np.sqrt(y)
        yield "mixed", .5*(x+v), .5*(y+v[:, None])
        yield "tenth", .9*x+.1*v, .9*y+.1*v[:, None]
        yield "paired_shift", x*sign, (.15+.85*y)*sign[:, None]
        z = rng.random(k, dtype=np.float32)
        g = np.where(z < .1, -1, 1).astype(np.float32)
        yield "noisy", x*.98+.02*v, (.99*y+.01*v[:, None])*g[:, None]
        rate = np.where(z < .5, .9, .1).astype(np.float32)
        yield "bimodal", rate+.1*x, rate[:, None]+.1*y
        up = np.linspace(.1, .9, k, dtype=np.float32)
        yield "ramp", .1*x+up, .1*y+up[::-1, None]
        yield "sparse", np.where(x < .5, np.float32(0), x), y
        yield "correlated", .2*x+.8*v, .2*y+.8*v[:, None]
        yield "signed", x-.5, y-.5


def skewed():
    for seed in (40391, 281233, 916719):
        rng = np.random.Generator(np.random.PCG64(seed))
        for m, n, k in BOUNDARIES:
            x = rng.random((m, k), dtype=np.float32)
            y = rng.random((k, n), dtype=np.float32)
            for bias in (0., .3, .5, .67, .78):
                yield f"right_{seed}_{bias}", x, bias+(1-bias)*y
                if bias:
                    yield f"left_{seed}_{bias}", bias+(1-bias)*x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--before", type=Path, help="earlier shared library")
    args = parser.parse_args()
    accelerate = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    if accelerate.BLASSetThreading(1) or accelerate.BLASGetThreading() != 1:
        raise RuntimeError("expected single-threaded Accelerate")
    dgemm = function(accelerate, "cblas_dgemm", [I, I, I, I, I, I, D, P, I, P, I, D, P, I])
    methods = {}
    if args.before:
        methods["before"] = library(args.before)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("test m n k name cells failed max_error rms".split())
    count = failures = 0
    for suite in (varied(), skewed()):
        for label, x, y in suite:
            a, b = np.ascontiguousarray(x), np.ascontiguousarray(y)
            if a.dtype != np.float32 or b.dtype != np.float32:
                raise ValueError(f"{label} needs FP32 inputs")
            count += 1
            if not measure(out, methods, label, a, b, reference(dgemm, a, b)):
                failures += 1
    print(f"{count} products per method, {failures} COB failures", file=sys.stderr)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
