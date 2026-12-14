#!/usr/bin/env python3
"""Check a hidden dot that changes character after an ordinary prefix.

The tails, linked, ties, staggered and scaled suites use repeated backgrounds.
Four reference dots cover every entry. The independent suite uses distinct background
entries. Check the planted dot for accuracy and every output for finiteness.
In each case the reference uses exact binary64 products and math.fsum.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

from outliers import evaluate
from rounding import library


def tails():
    """Short runs or a step to a sustained plateau after ordinary values."""
    rng = np.random.default_rng(11630947)
    shapes = [(1, 257), (1, 512), (1, 513), (1, 1024), (1, 1237), (2, 384), (4, 257),
              (5, 65), (8, 513), (9, 193), (15, 117), (16, 255), (17, 513), (31, 33),
              (32, 96), (33, 248), (64, 4), (67, 87), (94, 31), (99, 183), (128, 128),
              (173, 68), (176, 256), (257, 256), (33, 1025), (96, 512)]
    for k in (309, 351, 381, 409, 432, 475, 511, 512, 513, 577, 643, 704, 767, 768,
              866, 1024, 1137, 1473, 1536, 1789, 2048, 2713, 3584, 4095, 4111, 5120):
        p = np.arange(k)
        x, y = rng.random((2, k), dtype=np.float32) - .5
        a = (1. - (p & 3) * 2.**-10).astype(np.float32)
        b = np.full(k, 1. - 2.**-16, dtype=np.float32)
        one = np.ones(k, dtype=np.float32)
        random = rng.random(k, dtype=np.float32)
        flip = np.where(p < k // 2, 1., -1.).astype(np.float32)
        sign = np.where(random < .5, 1., -1.).astype(np.float32)
        for start in (8, 32, 64, k // 4):
            keep = p < start
            tail = np.where(keep, 0., a)
            active = np.where(keep, x, a)
            data = [
                ("gate", x, (p < 32).astype(np.float32), tail, b),
                ("rise", x, y, active, np.where(keep, y, b)),
                ("weak", x, y, np.where(keep, x, b), np.where(keep, y, a)),
                ("pair", x, y, active * sign, b * sign),
                ("wave", x, y, active * sign, b * sign * flip),
                ("plain", x, y, np.where(keep, x, one), np.where(keep, y, b)),
                ("flat", x, y, np.where(keep, x, one - 2.**-14), np.where(keep, y, one - 2.**-17)),
                ("bias", x, y, np.where(keep, x, one - 2.**-13), np.where(keep, y, one - 2.**-18)),
                ("lift", x, y, np.where(keep, x, one - .02*random), np.where(keep, y, b)),
            ]
            if k >= 1024:
                data += [
                    ("merge", x, y, np.where(keep, x, one - 2.**-14),
                     np.where(keep, y, one - 2.**-17) * flip),
                    ("lag", x, y, active, b * flip),
                ]
            for tag, u, v, left, right in data:
                for m, n in shapes:
                    row, col = (m - 1, 0) if tag == "gate" else (m // 3, n // 3)
                    yield f"{tag}_{start}", m, n, u, v, row, col, left, right


def ties():
    """Successive terms at half a unit in the last place of a growing sum."""
    rng = np.random.Generator(np.random.PCG64(13370533))
    shapes = ((17, 65), (35, 183), (65, 36), (117, 129), (131, 257), (384, 511),
              (385, 513), (194, 510), (387, 514), (173, 44), (449, 67), (92, 509))
    for k in (302, 328, 351, 367, 373, 392, 408, 409, 425, 446, 460, 478, 492, 510,
              511, 512, 513, 543, 576, 603, 640, 704, 752, 767, 768):
        t = np.arange(k)
        low = (.5 + (t % 8) * .0625).astype(np.float32)
        band = np.where(((t + 1) // 32) % 2, -low, low)
        one = np.ones(k, dtype=np.float32)
        for m, n in shapes:
            x, y = rng.random((2, k), dtype=np.float32) - .5
            # Interrupt a long run around the ends and the magnitude probes.
            # Some dots also break at one or more of the three ratio probes.
            for interruption in range(4):
                gap = (t < 32) | (t >= k - 8)
                for start in range(113, k - 7, 241):
                    gap |= (t >= start) & (t < start + 8)
                for start in (k // 2, 3 * k // 4, 3 * k // 8)[:interruption]:
                    gap |= (t >= start - 5) & (t < start + 9)
                # Change the rounding increments as the partial sum crosses
                # successive powers of two. FP32 spacing doubles each time.
                for pattern in range(3):
                    if pattern == 0:
                        step = (t >= 300) * 2.**-16
                    elif pattern == 1:
                        step = np.select((t < 155, t < 290, t < 545), (0., 2.**-17, 2.**-16),
                                         2.**-15)
                    else:
                        step = np.select((t < 111, t < 154, t < 285, t < 545),
                                         (0., 2.**-18, 2.**-17, 2.**-16), 2.**-15)
                    tied = np.where(gap, low, 1. - step).astype(np.float32)
                    key = f"ties_{interruption}_{pattern}"
                    yield key + "_column", m, n, one, band, m - 1, n - 1, one, tied
                    yield key + "_hidden", m, n, x, y, 0, 0, one, tied
                    yield key + "_row", m, n, x, y, m - 1, 0, -tied, one


def staggered():
    """Track rounding near powers of two as the exact sum grows."""
    shapes = ((17, 65), (32, 64), (35, 257), (80, 192), (63, 100), (96, 36),
              (130, 107), (129, 260), (65, 134), (92, 44))
    rng = np.random.default_rng(40011)
    for index in range(6500):
        m, n = shapes[index % len(shapes)]
        k = int(rng.integers(302, 2208))
        t = np.arange(k)
        x, y = rng.random((2, k), dtype=np.float32) - .5
        level = float(rng.choice((.25, .375, .5, .625, .6875, .75, .8125)))
        a = level + (1 - level) * rng.random(k, dtype=np.float32)
        # Each product falls just above or below the halfway point.
        half = 2.**(np.floor(np.log2(np.maximum(1., t * level))) - 24)
        b = ((level - half * float(rng.choice((.9, 1., 1.1)))) / a).astype(np.float32)
        for p in (k // 2, 3 * k // 4, 3 * k // 8):
            b[p-4:p+9] = rng.random(13, dtype=np.float32)
        if index % 3 == 0:
            sign = np.sign(rng.random(k, dtype=np.float32) - .5)
            a *= sign
            b *= sign
        if index % 4 == 0:
            b[k//2:] *= -1
        if (index // len(shapes)) % 2:
            a, b = b, a
        yield f"reciprocal_{index}_{level}", m, n, x, y, 0, 0, a, b

    # A different way to sustain the bias is to keep one factor flat.
    # Vary the other on a dyadic grid, then subtract half a spacing.
    for seed, start, stop, amplitudes in (
        (301899, 302, 1025, (.5, .75, .875, 1., 1., 1., 1., 1.)),
        (357117, 768, 3073, (.125, .25, .375, .5, .75, .875, 1., 1.)),
    ):
        rng = np.random.default_rng(seed)
        for index in range(12000):
            m, n = shapes[index % len(shapes)]
            k = int(rng.integers(start, stop))
            low = float(rng.choice((.125, .25, .375, .5, .5, .5625, .625, .6875, .75, .8125)))
            amp = float(rng.choice(amplitudes))
            x, y = rng.random((2, k), dtype=np.float32) - .5
            scale = 2**int(rng.integers(4, 11))
            terms = rng.integers(int(low * scale) + 1, scale + 1, size=k) / scale
            half = 2.**(np.floor(np.log2(np.cumsum(terms) * amp)) - 24)
            if index % 3 == 0:
                t = np.arange(k)
                half = np.select((t < 118, t < 162, t < 290), (0., 2.**-18, 2.**-17), 2.**-16)
            a = np.full(k, amp, dtype=np.float32)
            b = (terms - half / amp).astype(np.float32)
            if index % 3 == 1:
                sign = np.sign(rng.random(k, dtype=np.float32) - .5)
                a *= sign
                b *= sign
            if index % 5 == 1:
                b *= -1
            if (index // len(shapes)) % 2:
                a, b = b, a
            yield f"grid_{seed}_{index}_{low}_{amp}_{scale}", m, n, x, y, 0, 0, a, b


def linked():
    """Correlate products through reciprocal magnitudes and independent signs."""
    rng = np.random.default_rng(12891183)
    shapes = ((1, 130), (2, 67), (4, 191), (5, 47), (17, 63), (33, 99), (33, 4),
              (32, 6), (44, 207), (55, 68), (131, 131))
    levels = (.953125, .84375, .75, .625, .5, .3984375, .328125, .25, .1875, .125, .0625, .03125)
    for k in (379, 471, 512, 635, 705, 767, 832, 951, 999, 1023, 1024, 1136, 1287, 1417,
              1536, 1859, 2048, 2237, 2559, 2711, 3072, 4095, 4096, 6143, 8193, 11136,
              16384, 28375, 44672, 65536):
        p = np.arange(k)
        sign = np.where(rng.random(k, dtype=np.float32) >= .5, 1., -1.).astype(np.float32)
        u, v, w, t = rng.random((4, k), dtype=np.float32)
        x, y = u - .5, v - .5
        signs = (sign, np.sign(x), np.ones(k, dtype=np.float32),
                 np.where(p % 4 == 0, -1., 1.).astype(np.float32),
                 np.where(t > .055, 1., -1.).astype(np.float32),
                 np.where(p % 59 < 35, 1., -1.).astype(np.float32))
        trials = 1680 if k <= 1536 else 960 if k <= 4096 else 480 if k <= 16384 else 160
        for index in range(trials):
            m, n = shapes[int(rng.integers(len(shapes)))]
            row, col = int(rng.integers(m)), int(rng.integers(n))
            level = rng.choice(levels[:6] if k <= 768 else levels[:9] if k <= 1536 else levels)
            end = int(rng.integers(0, 5))
            turn = k * (.5, .5, .63, .875, 1)[end]
            direction = np.where(p < turn, 1., -1.).astype(np.float32)
            start = int(rng.choice((0, 8, 32, 64, 96, 129, k // 4, k // 3)))
            style = int(rng.integers(0, 6))
            mask = p < start
            if style == 1:
                mask |= p > k - 96
            elif style == 2:
                mask |= (p % 7) == 4
            elif style == 3:
                mask |= t < .12
            elif style == 4:
                mask |= abs(p - (k*3//8 + 24)) <= 32
            elif style == 5:
                mask |= (p % 19) == 1
            j = int(rng.integers(0, 6))
            # Each selected product is close to a fixed level. The small
            # offset can round in the same direction for thousands of terms.
            exponent = max(0, int(np.log2(k * level)))
            ratio = int(rng.integers(0, 4))
            eps = 2.**(exponent - ratio - 24)
            ax = (level + .0001 + (.9999 - level) * w).astype(np.float32)
            by = ((direction * level - eps) / ax).clip(-1, 1).astype(np.float32)
            if index & 1:
                ax, by = by, ax
            x0, y0 = (x*2, y*2) if index % 3 == 0 else (x, y)
            left = np.where(mask, x0, signs[j] * ax).astype(np.float32)
            right = np.where(mask, y0, signs[j] * by).astype(np.float32)
            name = f"linked_{style}_{j}_{start}_{end}_{level:.7g}_{ratio}_{index}"
            yield name, m, n, x0, y0, row, col, left, right


FIXED_DEPTHS = (512, 768, 1024, 1152, 1536, 1984, 2559, 3072, 4095, 4096, 6176, 8191, 16384)


def perturbation(r, index, k, start, turn, level, bit, interruption=.20, skew=False):
    """Plant nearly equal products and interrupt them at selected positions."""
    p = np.arange(k)
    style = int(r.integers(6))
    mask = p < start
    if style == 1:
        mask |= r.random(k) < r.uniform(.005, interruption)
    elif style == 2:
        mask |= (p + int(r.integers(k))) % int(r.integers(4, 21)) == 0
    elif style == 3:
        mask |= abs(p - k * float(r.random())) < r.uniform(8, k / 8)
    elif style == 4:
        mask |= abs(p - 3 * k / 8) < r.uniform(8, 80)
    elif style == 5:
        mask |= abs(p - 9 * k / 16) < r.uniform(8, 80)
    signal = int(r.integers(6))
    if signal == 0:
        sign = np.ones(k)
    elif signal == 1:
        sign = np.where(r.random(k) < .05, -1., 1.)
    elif signal == 2:
        sign = np.where(p % 7 < 3, 1., -1.)
    else:
        sign = np.where(r.random(k) < .5, -1., 1.)
    direction = np.where(p < k * turn, 1., -1.)
    x = (level + .0001 + (.9999 - level) * r.random(k)).astype(np.float32)
    if skew:
        # Draw one of the vectors from only the upper part of its range.
        # Keep the original draw above to preserve the same random stream.
        lo = np.sqrt(level)
        x = (lo + (1 - lo) * r.random(k)).astype(np.float32)
    y = ((direction * level - 2.**bit) / x).clip(-1, 1).astype(np.float32)
    if index % 2:
        x, y = y, x
    return mask, style, signal, sign * x, sign * y


def independent(count=4608, seed=277841):
    """Use a separate random background at every matrix entry."""
    rng = np.random.default_rng(seed)
    shapes = (
        (1, 1207), (3, 72), (4, 137), (5, 47), (7, 129), (15, 300), (16, 192),
        (17, 63), (19, 259), (33, 75), (32, 64), (31, 128), (45, 64), (119, 19),
        (128, 17), (128, 128), (128, 143), (176, 171), (192, 142), (231, 159),
        (272, 319), (432, 307), (513, 512), (578, 717), (728, 564), (940, 832),
        (1024, 669), (1232, 418), (1283, 234), (1576, 172), (2681, 128), (4555, 53),
    )
    ranges = ((325, 510), (511, 768), (769, 1024), (1025, 1536), (1537, 2304),
              (2305, 3072), (3073, 4096), (4097, 8200), (8201, 16400))
    weights = (.04, .12, .17, .14, .16, .14, .10, .07, .06)
    for index in range(count):
        r = np.random.default_rng(4493 * index + seed * 3)
        band = rng.choice(len(ranges), p=weights)
        k = int(r.integers(*ranges[band]))
        if index % 6 == 0:
            k = FIXED_DEPTHS[int(r.integers(len(FIXED_DEPTHS)))]
        subset = shapes if k <= 1536 else shapes[:-5] if k <= 4096 else shapes[:20]
        m, n = subset[int(r.integers(len(subset)))]
        row, col = int(r.integers(m)), int(r.integers(n))
        start = int(r.integers(0, k // 3))
        turn = float(r.choice((1., 1., .5, .5, .5, .63, .875)))
        level = round(float(r.uniform(.18 if k <= 2304 else .06, .985)) * 128) / 128
        if k <= 768:
            level = round(float(r.uniform(.65, .998)) * 256) / 256
        bit = int(np.log2(k * level)) - int(r.integers(24, 28))
        mask, style, signal, x, y = perturbation(r, index, k, start, turn, level, bit)
        amplitude = 1. if index % 3 else .5
        a = r.random((m, k), dtype=np.float32) * (2 * amplitude) - amplitude
        b = r.random((k, n), dtype=np.float32) * (2 * amplitude) - amplitude
        a[row, ~mask] = x[~mask]
        b[~mask, col] = y[~mask]
        name = f"mult_{index}_{style}_{signal}_{turn}_{level}_{-bit}_{amplitude}"
        yield name, a, b, row, col


def scaled(count=8192, seed=122371):
    """Vary the background independently of the size of the planted signal."""
    rng = np.random.default_rng(seed)
    shapes = (
        (1, 130), (2, 67), (4, 191), (5, 47), (7, 32), (8, 73), (15, 72), (16, 17),
        (17, 63), (17, 63), (17, 63), (32, 6), (44, 207), (55, 68), (131, 131),
        (33, 99), (33, 7), (47, 42), (79, 19), (35, 99), (32, 27), (24, 17),
        (45, 38), (121, 54),
    )
    ranges = ((306, 512), (512, 769), (769, 1025), (1025, 1537), (1537, 2305),
              (2305, 3073), (3073, 4097), (4097, 8201), (8201, 16401))
    weights = (.07, .23, .26, .27, .08, .03, .03, .02, .01)
    for index in range(count):
        r = np.random.default_rng(4493 * index + seed * 3)
        band = rng.choice(len(ranges), p=weights)
        k = int(r.integers(*ranges[band]))
        if index % 6 == 0:
            k = FIXED_DEPTHS[int(r.integers(len(FIXED_DEPTHS)))]
        subset = shapes if k <= 1536 else shapes[:-5] if k <= 4096 else shapes[:20]
        m, n = subset[int(r.integers(len(subset)))]
        row, col = int(r.integers(m)), int(r.integers(n))
        start = int(r.integers(0, k // 3 if index % 5 >= 2 else 20))
        turn = float(r.choice((1., 1., 1., 1., .5, .5, .63, .875)))
        level = round(float(r.uniform(.18 if k <= 2304 else .06, .985)) * 128) / 128
        if k <= 768:
            level = round(float(r.uniform(.44 if k >= 512 else .70, .998)) * 256) / 256
        elif k <= 1024:
            level = round(float(r.uniform(.29, .82)) * 256) / 256
        elif k <= 1536:
            level = round(float(r.uniform(.14, .68)) * 256) / 256
        bit = int(np.log2(k * level)) - int(r.integers(24, 27))
        mask, style, signal, x, y = perturbation(
            r, index, k, start, turn, level, bit, interruption=.265, skew=index % 7 == 3)
        amplitude = float(r.choice((1., 1., .125, .25, .375, .5, .5, .625, .75, .8125, .9375)))
        if index % 5 == 1:
            amplitude = float(r.uniform(.03, 1.))
        a, b = r.random((2, k), dtype=np.float32) * (2 * amplitude) - amplitude
        left = np.where(mask, a, x).astype(np.float32)
        right = np.where(mask, b, y).astype(np.float32)
        name = f"mult_{index}_{style}_{signal}_{turn}_{level}_{-bit}_{amplitude}"
        yield name, m, n, a, b, row, col, left, right


def check_target(methods, case, a, b, row, col):
    """Check all entries for finiteness and the planted dot for accuracy."""
    m, k = a.shape
    n = b.shape[1]
    answer = np.empty((m, n), dtype=np.float32)
    expected = math.fsum(a[row].astype(np.float64) * b[:, col])
    for name, fn in methods.items():
        answer.fill(np.nan)
        fn(m, n, k, a.ctypes.data, k, b.ctypes.data, n, answer.ctypes.data, n)
        actual = float(answer[row, col])
        error = abs(actual - expected) if np.isfinite(answer).all() else math.inf
        yield case, m, n, k, row, col, name, expected, actual, error, int(error <= .002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--before", type=Path, help="another shared library for comparison")
    fixed = {"tails": tails, "linked": linked, "ties": ties, "staggered": staggered}
    parser.add_argument("--suite", choices=(*fixed, "independent", "scaled"), required=True)
    parser.add_argument("--seed", type=int, help="override the independent or scaled suite seed")
    parser.add_argument("--count", type=int, help="override the independent or scaled suite size")
    args = parser.parse_args()
    optional = {k: v for k, v in vars(args).items() if k in ("seed", "count") and v is not None}
    if args.suite in ("independent", "scaled"):
        if optional.get("seed", 0) < 0 or optional.get("count", 1) < 1:
            parser.error("use a non-negative seed and a positive count")
        if args.suite == "scaled":
            cases, check = scaled(**optional), evaluate
        else:
            cases, check = independent(**optional), check_target
    else:
        if optional:
            parser.error("--seed and --count only apply to independent and scaled")
        cases = fixed[args.suite]()
        check = evaluate
    methods = {}
    if args.before:
        methods["before"] = library(args.before)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("test m n k row col name target actual max_error passed".split())
    bad = dict.fromkeys(methods, 0)
    count = 0
    for case in cases:
        count += 1
        for result in check(methods, *case):
            out.writerow(result)
            bad[result[6]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
