#!/usr/bin/env python3
"""Exercise long narrow products with repeated magnitudes, spikes and sign changes.

Reuse the full-output check from rounding.py. Each suite has a fixed order
and seed. This counts products, including a few repeated random controls
alongside the different pulse periods. No results feed back into timing.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from isolated import boundaries, evaluate_masked, partial, sparse
from rounding import evaluate, library


def narrow():
    shapes = (
        (1, 128, 4096), (2, 255, 4097), (3, 384, 6143), (4, 192, 8192),
        (1, 257, 16377), (4, 129, 16384), (3, 193, 24578), (2, 512, 32768),
        (5, 256, 16384), (6, 384, 12289), (7, 640, 8192), (8, 320, 16384),
        (32, 1, 1216), (64, 1, 1536), (17, 1, 16383), (128, 1, 32768),
        (16, 2, 4096), (33, 2, 16384), (64, 2, 32768), (31, 3, 8191),
        (75, 3, 32767), (17, 4, 511), (32, 4, 4096), (59, 4, 8193), (257, 4, 32640),
    )
    for m, n, k in shapes:
        t = np.arange(k, dtype=np.int64)
        rng = np.random.Generator(np.random.PCG64(641537 + k))
        x, y = rng.random((2, k), dtype=np.float32)
        z = np.ones(k, dtype=np.float32)
        for period in (1, 3, 16, 64, 128, 256, 512, 2048, k // 2):
            sign = np.where((t // period) % 2, 1, -1).astype(np.float32)
            yield f"random_{period}", m, n, x, y * sign
            yield f"constant_{period}", m, n, .663 * z, .991 * sign
            yield f"sparse_{period}", m, n, .751 * np.rint(x), .783 * np.rint(y) * sign
            yield f"varying_{period}", m, n, z, (.1875 + .8125 * y) * sign
        for stride in (2, 3, 5, 7, 31, 64, 129):
            sub = t % stride == 0
            yield f"pulses_{stride}", m, n, z, np.where(sub, .9998, .00182).astype(np.float32)
            yield f"blocks_{stride}", m, n, z, np.where(sub, -.939, .927).astype(np.float32)
            yield f"mixed_{stride}", m, n, .9 * x + .1, np.where(sub, -.789, .456).astype(np.float32)
        for shift in (-.6, -.3, -.15, 0, .15, .3, .6):
            yield f"dense_{shift}", m, n, x - .5 + shift * .5, y - .5 + shift * .5


def bursts():
    depths = (
        257, 319, 320, 391, 496, 512, 640, 768, 1024, 1136, 1391, 1535, 1536, 1664, 1792,
        2048, 2432, 2816, 3072, 4095, 4096, 6144, 7488, 8192, 9000, 12287, 16384, 24832,
        32768, 49152, 65536,
    )
    for k in depths:
        t = np.arange(k, dtype=np.int64)
        rng = np.random.Generator(np.random.PCG64(641537 + k))
        x, y = rng.random((2, k), dtype=np.float32)
        z = np.ones(k, dtype=np.float32)
        alternate = np.where(t % 3 == 0, .71, .19).astype(np.float32)
        for m, n in ((1, 128), (6, 9), (17, 5), (32, 1), (4, 137)):
            if k > 8192 and m * n > 200:
                continue
            for period in (2, 3, 5, 7, 17, 31, 64, 123):
                f = np.where(t % period == 0, .9998, .00182).astype(np.float32)
                yield f"spikesA_{period}", m, n, z, f
                yield f"spikesB_{period}", m, n, f, z
                yield f"variable_{period}", m, n, f, x
                yield f"shifted_{period}", m, n, f, x * .7 + .3
                yield f"mixture_{period}", m, n, alternate, f
                yield f"sparse_{period}", m, n, .977 * np.rint(x), f
            for sign in (z, np.where(t < k // 2, 1, -1).astype(np.float32)):
                yield f"positive_{int(sign[-1])}", m, n, x, y * sign
                yield f"square_{int(sign[-1])}", m, n, x, x * sign
                yield f"mask_{int(sign[-1])}", m, n, .8 * np.rint(x), .73 * np.rint(y) * sign


def signs():
    rng = np.random.Generator(np.random.PCG64(7173471))
    shapes = ((1, 131), (2, 40), (3, 138), (5, 67), (32, 7), (8, 17), (25, 1), (32, 4))
    depths = (
        323, 501, 644, 911, 1027, 1273, 1471, 1579, 2016, 2560, 3104, 4093, 4613, 5517,
        7987, 12345, 14849, 16495, 21376, 25600, 32571, 37233, 58000, 65280,
    )
    for k in depths:
        m, n = shapes[int(rng.integers(len(shapes)))]
        t = np.arange(k, dtype=np.int64)
        x, y = rng.random((2, k), dtype=np.float32)
        z = np.ones(k, dtype=np.float32)
        r = np.where(x < .31, -.42, .78).astype(np.float32)
        d = np.where(t % 3 == 0, .53, .993).astype(np.float32)
        s = np.where(t >= k // 2, -1, 1).astype(np.float32)
        for period in (2, 4, 9, 13, 28, 53, 152):
            f = np.where(t % period == 0, .9399, .00087).astype(np.float32)
            g = np.where(t % period == 0, .9573, -.00117).astype(np.float32)
            u = np.where(t % period == 0, .775, .0763).astype(np.float32)
            pulses = (
                ("two", z, f), ("negative", z, g), ("sign", r, f),
                ("sparse", .75 * np.rint(x), f), ("high", d, f), ("biased", d, g),
                ("couple", d, u), ("half", s, f), ("mask2", s * .789, np.rint(x) * u),
                ("biased2", s * d, g), ("half2", s, f + np.float32(.011)),
                ("long", .163 + .68 * np.rint(x), f),
                ("custom", np.where(t % 3 == 0, -.7, .2).astype(np.float32), u),
                # Repeat the same dense and binary controls for every pulse train.
                ("full", .3 + .7 * x, .25 + .75 * y), ("scaled", x, np.float32(.3) * y),
                ("binary", .789 * np.rint(x), .701 * np.rint(y)), ("ordinary", x, y),
                ("alternating", x * y, r),
            )
            for name, a, b in pulses:
                yield f"{name}_{period}", m, n, a, b


def column():
    rng = np.random.Generator(np.random.PCG64(717348961))
    depths = (
        127, 319, 513, 833, 1023, 1216, 1391, 1408, 1472, 1535, 1536, 1663, 1792, 1856,
        2035, 2047, 2048, 2177, 2304, 2432, 2560, 2816, 3071, 3072, 3137, 3328, 3584,
        3840, 4095, 4096, 4608, 5759, 6144, 7168, 8191, 8192, 12737, 20045, 32768, 49153, 65536,
    )
    for k in depths:
        for m in (3, 32):
            t = np.arange(k, dtype=np.int64)
            z = np.ones(k, dtype=np.float32)
            x, y = rng.random((2, k), dtype=np.float32)
            for bit in (12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23):
                yield f"nearone_{bit}", m, 1, z, z - np.float32(2**-bit)
            for idx in range(32):
                first = np.float32(rng.uniform(.875, 1.0))
                second = np.float32(rng.uniform(.875, 1.0))
                yield f"constant_{idx}", m, 1, z * first, z * second
            for period in (2, 3, 7, 9, 16, 27, 64, 256, k // 2):
                sign = np.where(t // period % 2, -1, 1).astype(np.float32)
                yield f"band_{period}", m, 1, z, (.765432 + .123456 * y) * sign
                yield f"periodic_{period}", m, 1, z * .831, (.93 * np.rint(x) + .07) * sign
                comb = np.where(t % period, .9812, .0001923).astype(np.float32)
                yield f"comb_{period}", m, 1, z * .972537, comb
            yield "positive", m, 1, x, y
            yield "biased", m, 1, .5 + .5 * x, .5 + .5 * y
            yield "linear", m, 1, x, .975 * x
            yield "skewed", m, 1, .1 + .9 * x, .85 + .15 * y
            a = np.where(t < k // 2, .031, 1).astype(np.float32)
            b = np.where(t < k // 2, 1, -.031).astype(np.float32)
            yield "separate", m, 1, a, b


def short_dots():
    # One or two ZA tiles per group. Include nearly half-ulp increments
    # at several binades as the sum in each partial grows.
    rng = np.random.Generator(np.random.PCG64(23117385))
    for k in (64, 127, 192, 481, 511, 512, 513, 543, 544, 769, 992, 1024, 1055, 1056,
              1087, 1088, 1089, 1152, 1216, 1344, 1472, 1504, 1535, 1536, 1537):
        t = np.arange(k, dtype=np.int64)
        one = np.ones(k, dtype=np.float32)
        for m in (32, 63, 64, 96, 128, 137):
            for i in range(16):
                u, v = rng.uniform(.87, 1., size=2).astype(np.float32)
                yield f"constant_{i}", m, 1, one * u, one * v
            for bit in (15, 17, 18, 19, 20, 21, 22, 23):
                near = one - np.float32(2**-bit)
                yield f"near_{bit}", m, 1, one, near
                yield f"pulses_{bit}", m, 1, one, np.where(t % 13, near, 1 - near)
            for period in (16, 32, 64, 128):
                sign = np.where(t // period % 2, -1, 1).astype(np.float32)
                x, y = rng.random((2, k), dtype=np.float32)
                yield f"bands_{period}", m, 1, sign * (.95 + .05 * x), .95 + .05 * y
                yield f"paired_{period}", m, 1, sign * x, sign * y


def halfway():
    # Place each term halfway between two rounded partial sums.
    # On a single chain the first failure without a check is at 302.
    for k in (300, 301, 302, 303, 319, 320, 511, 512, 513):
        one = np.ones(k, dtype=np.float32)
        y = np.array([1. - 2.**(t.bit_length() - 25) for t in range(k)], dtype=np.float32)
        for m, n in ((1, 64), (15, 5), (16, 64), (17, 65), (32, 64), (128, 256)):
            yield "linear", m, n, one, y
            yield "linear_swap", m, n, -y, one
    for k in (1088, 1089, 1536, 1537, 2047, 2048, 2049, 2560, 2816, 3072, 4095, 4096):
        one = np.ones(k, dtype=np.float32)
        for m in (1, 5, 16, 23, 31, 32, 64, 79):
            for chains in (16, 32, 64):
                for block in (1024, 1536, k):
                    y = np.array([1. - 2.**((t % block // chains).bit_length() - 25)
                                  for t in range(k)], dtype=np.float32)
                    yield f"lane_{chains}_{block}", m, 1, one, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--earlier", type=Path, help="directory with the initial comparison build")
    parser.add_argument("--corrected", type=Path, help="shared library after the first rounding fix")
    args = parser.parse_args()
    methods = {"base": library(args.build / "base.dylib")}
    if args.earlier:
        methods["initial"] = library(args.earlier / "cob.dylib")
    if args.corrected:
        methods["corrected"] = library(args.corrected)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("suite inputs m n k name target minimum maximum inactive max_error passed".split())
    failures = dict.fromkeys(methods, 0)
    count = 0
    for generator in (narrow, bursts, signs, column, sparse, partial, boundaries, short_dots, halfway):
        for inputs in generator():
            count += 1
            if len(inputs) == 5:
                rows = (r[:8] + (0.,) + r[8:] for r in evaluate(methods, *inputs))
            else:
                rows = evaluate_masked(methods, *inputs)
            for row in rows:
                failures[row[4]] += 1 - row[-1]
                out.writerow((generator.__name__, *row))
    print(f"{count} products per method, failures {failures}", file=sys.stderr)
    return int(failures["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
