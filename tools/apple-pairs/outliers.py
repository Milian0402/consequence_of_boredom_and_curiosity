#!/usr/bin/env python3
"""Hide an unusual dot product in a mostly ordinary dense product.

The background rows of A and columns of B repeat two signed random
vectors or a pair of ramps. One row and one column are replaced. There are just four
possible dots, so a carefully summed reference can cover every entry.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

from rounding import library


def cases(wide):
    rng = np.random.Generator(np.random.PCG64(98918111))
    if wide:
        sizes = ((768, 768), (1152, 1088), (1701, 513), (631, 2308), (2560, 2560), (1024, 2688))
        depths = (512, 1536, 2560, 4096)
    else:
        sizes = (
            (1, 511), (3, 254), (8, 73), (17, 65), (32, 64), (35, 257), (67, 32),
            (128, 311), (523, 121), (1248, 4), (77, 3), (209, 1), (1072, 1),
        )
        depths = (
            320, 381, 449, 510, 512, 577, 671, 799, 970, 1024, 1133, 1371, 1521, 1536,
            1787, 2047, 2679, 3265, 4337, 5443, 7025, 11043, 17255, 26745, 44733, 57177,
        )
    for m, n in sizes:
        for k in depths:
            if not wide and m * n * k > 200_000_000:
                continue
            t = np.arange(k, dtype=np.int64)
            x, y, z = rng.random((3, k), dtype=np.float32)
            x -= .5
            y -= .5
            one = np.ones(k, dtype=np.float32)
            near = one - np.float32(2**-17)
            for i, j, name in (
                (0, 0, "first"), (m - 1, n - 1, "last"),
                (int(rng.integers(m)), int(rng.integers(n)), "inside"),
            ):
                yield name + "_near", m, n, x, y, i, j, one, near
            i, j = int(rng.integers(m)), int(rng.integers(n))
            for bit in (15, 18, 20, 22):
                yield f"constant_{bit}", m, n, x, y, i, j, one, one - np.float32(2**-bit)
            if wide:
                continue
            yield "constant", m, n, x, y, i, j, .975265 * one, .998567 * one
            yield "both_random", m, n, x, y, i, j, .7 + .3 * z, .94 + .08 * x
            yield "one_random", m, n, x, y, i, j, one, .98 + .04 * y
            yield "half_random", m, n, x, y, i, j, .1 + .9 * z, .6 + .65 * x
            yield "same", m, n, x, y, i, j, z, z
            ramp_a = np.linspace(.72, .999, k, dtype=np.float32)
            ramp_b = np.linspace(.63, .98, k, dtype=np.float32)
            yield "smooth", m, n, x, y, i, j, ramp_a, ramp_b
            for period in (2, 9, 47, k // 2):
                sign = np.where(t // period % 2, -1., 1.).astype(np.float32)
                yield f"flip_{period}", m, n, x, y, i, j, sign, near * sign
                yield f"bands_{period}", m, n, x, y, i, j, .991 * sign, .992 * one
                spike = np.where(t % period, .991, .126).astype(np.float32)
                yield f"spike_{period}", m, n, x, y, i, j, spike, .6357 * one
            if k > 512:
                stop = int(rng.integers(467, k))
                for label, mask in (("prefix", t < stop), ("suffix", t >= k - stop)):
                    yield label, m, n, x, y, i, j, np.where(mask, one, x), np.where(mask, near, y)


def periodic():
    """Place a sparse, periodic or narrow-range vector in the first line."""
    rng = np.random.Generator(np.random.PCG64(71138))
    shapes = (
        (1, 128), (3, 37), (8, 73), (17, 65), (32, 64), (35, 257), (67, 32),
        (128, 311), (523, 121), (1248, 4), (77, 3), (209, 1), (1072, 1),
    )
    for k in (8191, 8192, 8193, 2027, 4337, 2560, 3013, 17408, 32768, 61441):
        t = np.arange(k, dtype=np.int64)
        one = np.ones(k, dtype=np.float32)
        near = one - np.float32(2**-18)
        for m, n in shapes:
            if m * n * k > 90_000_000:
                continue
            x, y, z = rng.random((3, k), dtype=np.float32)
            x -= .5
            y -= .5
            ramp = ((t + 1) / k).astype(np.float32)
            if k == 8191 and m == 1:
                ramp = (t + 1).astype(np.float32) / 8192
            # At odd depths, probes with stride two can accidentally
            # sample only zeros at both ends of a column.
            for period in (2, 3, 4, 5, 8, 11, 16, 24, 64, 256):
                up = (t % period == 0).astype(np.float32)
                sign = 1 - 2 * up
                patterns = (
                    ("front", one, near * up), ("odd", one, near * (1 - up)),
                    ("both", up, near * up), ("flip", one * sign, near * sign),
                    ("spike", up, near * (.25 + .75 * up)),
                )
                for name, a, b in patterns:
                    yield f"ramp_{name}_{period}", m, n, ramp[::-1], ramp, 0, 0, a, b
                    if period in (2, 3, 8):
                        yield f"mixed_{name}_{period}", m, n, x, y, 0, 0, a, b
                if period in (2, 3, 8):
                    yield (f"pairs_{period}", m, n, x, y, 0, 0, (.97 + .03 * z) * sign,
                           (.84 + .16 * z) * sign)
            yield "ramp_vary", m, n, ramp[::-1], ramp, 0, 0, one, .97 + .03 * z
            yield "mixed_vary", m, n, x, y, 0, 0, one, .97 + .03 * z
            for start in (8, 17, 26, 32, 64, 128):
                active = (t >= start) & (t <= k - start)
                yield (f"middle_{start}", m, n, x, y, 0, 0,
                       np.where(active, one, x), np.where(active, near, y))
            for scale in (.01, .125, .25, .5):
                yield (f"near_{scale}", m, n, x, y, 0, 0,
                       one - scale * z, one - scale * np.abs(y))


def long_cycles():
    """Several distinct values can repeat in the same order within a slab."""
    for k in (512, 1001, 2048, 2537, 4096, 6143, 8191, 8192, 8193, 11264,
              16384, 22131, 24576, 32768, 46619, 65536):
        rng = np.random.Generator(np.random.PCG64(188113 + k))
        p = np.arange(k, dtype=np.int64)
        x, y = rng.random((2, k), dtype=np.float32) - .5
        u = ((p + 1) / k).astype(np.float32)
        ramp = (u*u) * (u*u)
        one = np.ones(k, dtype=np.float32)
        v = u.copy()
        v[0] = -.125
        for bit in (15, 17, 18, 19, 21):
            step = 2.**-bit
            delta = np.resize(np.array([1., 4., 8., 12.]), k)
            b = np.where(p % 256 == 0, -.125, 1.-delta*step).astype(np.float32)
            yield f"near_cycle_{bit}", 16, 64, one, v, 0, 0, one, b
            yield f"hidden_cycle_{bit}", 16, 64, x, y, 0, 0, one, b
            a = np.resize(np.array([-1., .5, .875, 1.], dtype=np.float32), k)
            b = np.resize(np.array([-1.+step, .5, .5-32*step, 1.-12*step], dtype=np.float32), k)
            yield f"phase_{bit}", 16, 64, a, np.copysign(ramp, a), 0, 0, a, b
            yield f"phase_hidden_{bit}", 16, 64, x, y, 0, 0, a, b
            yield f"phase_swapped_{bit}", 16, 64, b, np.copysign(ramp, b), 0, 0, b, a
        sign = np.where(p % 4 < 2, 1, -1).astype(np.float32)
        for period in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 23, 24, 27,
                       31, 32, 49, 60, 64, 127, 128, 255):
            a, b = [np.resize(w, k) for w in rng.random((2, period), dtype=np.float32)]
            yield f"cycle_{period}", 16, 64, x, y, 0, 0, a, b
            yield f"cycle_ramp_{period}", 16, 64, a, ramp, 0, 0, a, b
            yield f"cycle_high_{period}", 16, 64, x, y, 0, 0, .85+.15*a, .91+.09*b
            yield f"cycle_sign_{period}", 16, 64, x, y, 0, 0, sign*a, sign*b
            yield f"cycle_one_{period}", 16, 64, x, y, 0, 0, one, b
            yield f"cycle_bias_{period}", 16, 64, x, y, 0, 0, a, .88+.12*b
            yield f"cycle_dense_{period}", 16, 64, a, b, 0, 0, a, b


def interior():
    """A long plateau can miss short checks at the edges and in the middle."""
    sizes = ((17, 40), (67, 32), (37, 91), (1, 256), (65, 2), (64, 1),
             (3, 37), (16, 192), (32, 64), (9, 63), (219, 113), (4, 127))
    for k in (4096, 4337, 512, 768, 1024, 1761, 2048, 3072, 4095, 8192, 8993,
              16384, 24000, 32768, 65536):
        p = np.arange(k, dtype=np.int64)
        x = ((p >= 64) & (abs(p - k // 2 + .5) >= 2) & (p < k - 8)).astype(np.float32)
        y = ((p - k // 2) * 2. / k).astype(np.float32)
        y[0] = .125
        # The useful part can be shorter than the cutoff for a large dot.
        near = 1. - 2**-16
        b = np.where(x == 0, y, np.where(p < 512, near, 0.)).astype(np.float32)
        yield "ramp_window", 17, 40, x, y, 0, 0, x, b
        rng = np.random.default_rng(k + 5192)
        x, y = rng.random((2, k), dtype=np.float32) - .5
        for m, n in sizes:
            if k * m * n > 130_000_000:
                continue
            i, j = rng.integers([m, n])
            for start in (64, 128, 256, 512, 773, k // 3):
                if start >= k - 290:
                    continue
                for length in (448, 763, 1102, k - 256):
                    inside = (p >= start) & (p < min(k - 8, start + length))
                    if inside.sum() < min(length, 300):
                        continue
                    a = np.where(inside, 1., x).astype(np.float32)
                    b = np.where(inside, near, y).astype(np.float32)
                    label = f"{start}_{length}"
                    yield "span_" + label, m, n, x, y, i, j, a, b
                    b = np.where(inside & (p >= start + length // 2), -1., b).astype(np.float32)
                    yield "invert_" + label, m, n, x, y, i, j, a, b
                    if k <= 512:
                        continue
                    b = np.where(inside & (p - start < 411), near,
                                 np.where(inside, -.999, y)).astype(np.float32)
                    yield "partial_" + label, m, n, x, y, i, j, a, b
                    if length >= 1102:
                        cycle = np.where((p - start) % 1024 < 512, near, -1.)
                        b = np.where(inside, cycle, y).astype(np.float32)
                        yield "cycle_window_" + label, m, n, x, y, i, j, a, b


def masked_cycles():
    """Interleave a recurring value with zeros or unrelated signed inputs."""
    for k in (973, 1237, 1536, 1859, 2048, 2457, 2816, 3354, 4093, 4096,
              4453, 6144, 8192, 8259, 16384, 32769):
        p = np.arange(k, dtype=np.int64)
        rng = np.random.default_rng(k + 782)
        x, y = rng.random((2, k), dtype=np.float32) - .5
        a = np.ones(k, dtype=np.float32)
        alt = np.where(p // (k // 2) % 2, -1., 1.).astype(np.float32)
        near = 1. - 2**-16
        for period in (2, 3, 4, 5, 7, 9, 13, 16, 24, 35, 64):
            for shift in sorted({0, 1, period // 2}):
                bit = np.float32(1. - 2**-(16 + shift % 3))
                for width in sorted({1, period // 2}):
                    if k > 4096 and width == 1 and shift == 1:
                        continue
                    mask = ((p - shift) % period < width).astype(np.float32)
                    if mask.sum() < 297:
                        continue
                    tag = f"{period}_{shift}_{width}"
                    common = (17, 40, x, y, 0, 0)
                    yield "b_" + tag, *common, a, mask*bit
                    yield "ab_" + tag, *common, mask, mask*bit
                    yield "a_" + tag, *common, mask*bit, a
                    yield "cancel_" + tag, *common, mask*bit, alt
                    yield "opposite_" + tag, *common, mask*bit, alt*mask
                    if k < 3072:
                        continue
                    yield "flip_" + tag, *common, .9347*mask, alt*mask*.89971
                    for label, cut in (("step_", .5), ("edge_", .59)):
                        b = np.where(p < k*cut, near, -1.).astype(np.float32)
                        yield label + tag, *common, mask, mask*b
                    yield "noise_" + tag, *common, np.where(mask, bit, x), np.where(mask, bit, y)


def ramps():
    """Give two opposing trends a small offset, with or without a mixed background."""
    for k in (302, 509, 512, 777, 896, 1024, 1136, 1408, 1536, 1859, 2048, 2559, 3171,
              4095, 4301, 6144, 8192, 12745, 16384, 32768, 65536):
        p = np.arange(k)
        x, y = np.random.default_rng(k + 782).random((2, k), dtype=np.float32) - .5
        one = np.ones_like(x)
        half = k // 2
        scale = 2. ** -half.bit_length()
        cross = np.where(p < half, p, half - p) * scale
        sign = np.where(p < half, 1, -1)
        slope = np.abs(cross)
        for tag, wave in (("ramp", cross), ("mirror", np.where(p < half, p, p-k) * scale),
                          ("opposed", (p - half) * scale), ("tent", sign * (.965 - .9*slope)),
                          ("linear", slope), ("center", sign * (.5 - slope)),
                          ("sin", np.sin(2*np.pi*p/k) * .875),
                          ("cos", np.cos(2*np.pi*p/k) * .875)):
            for bits in (17, 15, 20):
                v = (wave + 2. ** -bits).clip(-1, 1).astype(np.float32)
                for kind, u in (("one", one), ("low", one - 2**-16),
                                ("slope", slope.astype(np.float32))):
                    if kind == "slope" and bits != 17:
                        continue
                    label = f"{kind}_{tag}_{bits}"
                    yield "full_" + label, 32, 48, u, v, 0, 0, u, v
                    yield "row_" + label, 17, 40, x, y, 0, 0, u, v
                    yield "col_" + label, 17, 40, x, y, 0, 0, v, u
                    yield "swap_" + label, 32, 48, v, u, 0, 0, v, u
                    if k <= 8192 and bits == 17:
                        yield "vector_" + label, 1, 128, u, v, 0, 0, u, v
                        yield "vector_sparse_" + label, 1, 128, x, y, 0, 0, u, v
                        yield "n1_" + label, 64, 1, u, v, 0, 0, u, v


def after_prefix():
    """Hide a near-constant product behind 32 mixed terms."""
    for k in (511, 512, 708, 833, 1024, 1279, 1537, 1967, 2048, 2237, 3072, 3571, 4031,
              4096, 4453, 8192, 11264, 16384):
        p = np.arange(k)
        x, y = np.random.default_rng(k + 182).random((2, k), dtype=np.float32) - .5
        for period in (3, 4, 7, 9, 13, 16, 24, 32, 65):
            for phase in (0, 1, 3):
                if phase >= period:
                    continue
                t = 1 + (p + phase) % period
                a = np.where(p < 32, x, 1. - t * 2**-24).astype(np.float32)
                for shift in (64, 128, 256):
                    if period >= shift:
                        continue
                    b = np.where(p < 32, 0., 1. - (shift - t) * 2**-24).astype(np.float32)
                    label = f"{period}_{shift}_{phase}"
                    if phase == 0 and period <= 16:
                        yield "hidden_" + label, 1, 1024, x, y, 0, 0, a, b
                    if phase == 1:
                        yield "vec_" + label, 1, 129, x, y, 0, 0, a, b
                        yield "pairs_" + label, 2, 256, x, y, 0, 0, a, b
                    yield "dense_" + label, 17, 40, x, y, 0, 0, a, b
                    yield "swapped_" + label, 32, 32, x, y, 0, 0, b, a
                    if k >= 1536 and phase == 3:
                        flip = np.where(p < k/2, b, -b)
                        yield "flip_" + label, 17, 40, x, y, 0, 0, a, flip
                        yield "cancel_" + label, 1, 128, x, y, 0, 0, a, flip


def interrupted():
    """Interrupt a gradual drift, including a gap through the middle."""
    for k in (302, 319, 385, 432, 511, 534, 639, 713, 913, 1041, 1536, 1859,
              2048, 2559, 3171, 4095, 4301, 6144, 8179, 12443, 16382, 24578, 32768, 65536):
        p = np.arange(k)
        x, y = np.random.default_rng(k + 487).random((2, k), dtype=np.float32) - .5
        for period in (3, 5, 10, 16, 24, 31, 43, 127):
            t = 1 + (p + 1) % period
            u = (1. - t * 2**-24).astype(np.float32)
            v = (1. - (128 - t) * 2**-24).astype(np.float32)
            for tag, mask in (("both", (p >= 32) & (np.abs(p - k//2) >= 8) & (p < k-8)),
                              ("blocks", (p >= 64) & (p < k//2)), ("after", p >= k//2 + 16),
                              ("gaps", (p % 97 >= 32) & (p % 23 != 5)), ("odd", p % 2 != 0),
                              ("tail", np.abs(p - k//2) < k//4),
                              ("full", np.ones_like(p, dtype=bool)),
                              ("short", (p >= k//4) & (p < k//4 + 494))):
                length = mask.sum()
                if length < 297:
                    continue
                a = np.where(mask, u, x)
                b = np.where(mask, v, y)
                label = f"{tag}_{period}"
                yield "dense_" + label, 17, 40, x, y, 0, 0, a, b
                yield "swap_" + label, 32, 32, x, y, 0, 0, b, a
                if k <= 8192:
                    yield "one_" + label, 1, 128, x, y, 0, 0, a, b
                    yield "n1_" + label, 64, 1, x, y, 0, 0, a, b
                cut = np.argmax(np.cumsum(mask) >= length * .53)
                flip = np.where(p <= cut, b, -b)
                yield "cancel_" + label, 17, 40, x, y, 0, 0, a, flip
                if k >= 1536:
                    yield "cancel_one_" + label, 1, 128, x, y, 0, 0, a, flip
                if k <= 4096:
                    yield "cancel_all_" + label, 17, 40, a, flip, 0, 0, a, flip


def waves():
    """Include periodic functions whose magnitudes rarely repeat exactly."""
    for k in (302, 385, 511, 534, 639, 913, 1024, 1536, 1859, 2048, 2559, 3171, 4095,
              4301, 6144, 8179, 12443, 16382, 32768, 65536):
        p = np.arange(k)
        x, y = np.random.default_rng(k + 939).random((2, k), dtype=np.float32) - .5
        one = np.ones_like(x)
        for period in (3, 7, 23, 47, 63, 79, 128, 255, 503):
            if k < period:
                continue
            t = p % period
            square = np.where(t < period//2, .95, -.955).astype(np.float32)
            triangle = np.where(t < period//2, t, t - period) / period * 1.98
            for tag, wave in (("sine", np.sin(2*np.pi*p/period)), ("tri", triangle),
                              ("square", square)):
                v = (wave * .99 + 2**-16).astype(np.float32)
                label = f"{tag}_{period}"
                yield "unit_" + label, 32, 48, x, y, 0, 0, one, v
                yield "wave_" + label, 32, 48, x, y, 0, 0, v, v * .99 + .001
                yield "full_" + label, 32, 48, one, v, 0, 0, one, v


def evaluate(methods, case, m, n, x, y, i, j, a, b):
    k = len(x)
    vectors = (x, y, a, b)
    if any(v.dtype != np.float32 or v.shape != (k,) for v in vectors):
        raise ValueError("expected FP32 vectors of equal lengths")
    left = np.broadcast_to(x, (m, k)).copy()
    right = np.broadcast_to(y[:, None], (k, n)).copy()
    left[i] = a
    right[:, j] = b
    answer = np.empty((m, n), dtype=np.float32)
    # A product of two finite FP32 numbers is exact in FP64. Sum each
    # of the four possible dots independently, including mixed pairs.
    ref = np.array([[math.fsum(u.astype(np.float64) * v) for v in (y, b)] for u in (x, a)])
    row = (np.arange(m)[:, None] == i).astype(np.int32)
    col = (np.arange(n)[None, :] == j).astype(np.int32)
    target = ref[row, col]
    for name, fn in methods.items():
        answer.fill(np.nan)
        fn(m, n, k, left.ctypes.data, k, right.ctypes.data, n, answer.ctypes.data, n)
        error = float(np.abs(answer - target).max())
        if not np.isfinite(answer).all():
            error = math.inf
        yield case, m, n, k, i, j, name, ref[1, 1], float(answer[i, j]), error, int(error <= .002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--before", type=Path, help="shared library before checking outliers")
    args = parser.parse_args()
    methods = {}
    if args.before:
        methods["before"] = library(args.before)
    methods["cob"] = library(args.build / "cob.dylib")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("test m n k row col name target actual max_error passed".split())
    bad = dict.fromkeys(methods, 0)
    count = 0
    for suite in (cases(False), cases(True), periodic(), long_cycles(), interior(),
                  masked_cycles(), ramps(), after_prefix(), interrupted(), waves()):
        for inputs in suite:
            count += 1
            for result in evaluate(methods, *inputs):
                out.writerow(result)
                bad[result[6]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
