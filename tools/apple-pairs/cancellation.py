#!/usr/bin/env python3
"""Check cancellation in a single deliberately hidden row/column pair.

The other rows and columns vary independently. Use math.fsum for the
inserted dot and check for nonfinite outputs everywhere. With an exact
transpose also test the mirror and both modified diagonal entries. The
complementary dense, outliers and correlated suites check entire products.
"""
import argparse
import csv
import itertools
import math
from pathlib import Path
import sys

import numpy as np

from rounding import library


DEPTHS = (1136, 1287, 1536, 1859, 2047, 2048, 2237, 3072, 4095, 4096,
          4097, 5120, 6144, 7168, 8192, 9024, 11264, 16384, 24576,
          32768, 49152, 65536)


def signed(rng, shape):
    return 2 * rng.random(shape, dtype=np.float32) - 1


def inputs(k, rng):
    signs = (rng.integers(0, 2, size=k) * 2 - 1).astype("f")
    return np.arange(k, dtype=np.int32), signs, signed(rng, k), signed(rng, k)


def inverse(k, rng):
    # Both vectors vary, but the product stays very close to a power
    # of two. Reverse at halfway and perturb either end or the interior.
    t, signs, u, v = inputs(k, rng)
    direction = np.where(t < k // 2, 1, -1).astype("f")
    masks = (t < 64, (t < 192) | (t > k - 128), (t % 17 == 0) | (t % 71 == 0),
             t % 4 == 0, (t >= 72) & (t < 312), (t < k // 5) | (t >= k - k // 5))
    for bit, exp in itertools.product(range(15, 23), range(1, 6)):
        scale = 2.**-exp
        amplitudes = (scale + (1 - scale) * np.abs(u),
                      np.exp2((np.abs(u) - 1.) * exp).astype("f"),
                      .5 + .5 * np.abs(u), 2**((1 - exp) / 2) * (.5 + .5 * np.abs(u)))
        for j, mask in enumerate(masks):
            for i, amplitude in enumerate(amplitudes):
                a = .9998 * amplitude + .0002
                b = np.clip(direction * (scale - direction * 2**-bit) / a, -1, 1)
                yield (f"inverse_{bit}_{exp}_{j}_{i}", np.where(mask, u, signs * a),
                       np.where(mask, v, signs * b))


def correlated(k, rng):
    t, signs, u, v = inputs(k, rng)
    stop = k // 2
    direction = np.where(t < stop, 1, -1).astype("f")
    one = np.ones(k, dtype=np.float32)
    for bit, shift in itertools.product((13, 16, 17, 18, 19, 20, 21, 22, 23), (0, 1, 6)):
        small = 2.**-bit
        step = one - small
        near = one - (1 + t % 9) * 2**-24
        a = .51 + .48 * np.abs(u)
        band = np.where((t + shift) % 7 < 6, one, 0.)
        prefix = np.where(t < 64, u, step)
        cases = ((one, direction - small), (step, step), (near, near - small),
                 (near, direction * (near - small)), (a, (.5 - small) / a),
                 (a, direction * (.5 - direction * small) / a),
                 (prefix, prefix), (band, direction * (band - small)))
        mask = t < 32
        if shift == 1:
            mask |= t >= k - 32
        if shift == 6:
            mask = ((t + 2) % 8 == 0) | (t % 71 == 0)
        for group, (left, right) in enumerate(cases):
            x = np.where(mask, u, signs * left).astype("f")
            y = np.where(mask, v, signs * np.clip(right, -1, 1)).astype("f")
            yield f"near_{bit}_{shift}_{group}", x, y

    for w in (3, 5, 11, 17, 19, 23, 29, 31, 37, 48, 53, 64, 127, 241, 383):
        a = u[t % w]
        sine = np.sin(2 * np.pi * t / w)
        cases = ((a, v[t % w]), (a, a), (a, np.where(t < stop, a, -a + 2**-17)),
                 (a, a + 2**-13), (sine, sine), (sine, sine * direction),
                 (sine, sine * direction + 2**-17))
        for group, (x, y) in enumerate(cases):
            yield f"periodic_{w}_{group}", x.astype("f"), np.clip(y, -1, 1).astype("f")

    for shift in (0, .03, .1, .2, .3, .4, .45, .5, .56, .63, .77, .89):
        for j in range(10):
            x = (1 - shift) * signed(rng, k) + shift
            y = (1 - shift) * signed(rng, k) + shift
            yield f"bias_{shift}_{j}", x, y
            yield f"reverse_{shift}_{j}", x * signs, y * signs * direction
            yield f"tied_{shift}_{j}", x * signs, x * signs * direction


def interrupted(k, rng):
    t, signs, u, v = inputs(k, rng)
    jitter = rng.random(k, dtype=np.float32)
    masks = (t < 32, (t < 192) | (t > k - 128), (t % 17 == 0) | (t % 71 == 0),
             t % 4 == 0, (t >= 72) & (t < 312), (t < k // 5) | (t >= k - k // 5),
             jitter <= .08, jitter <= .16, t % 5 == 1, t % 8 == 6, jitter <= .25)
    for i, scale, h, split in itertools.product(
            range(len(masks)), (.82, .5, .333, .25, .19, .125), range(3), (.5, .8, 1)):
        bit = int(np.clip(np.round(24 - np.log2(k * scale)) + h + 1, 12, 23))
        level = scale if scale in (.5, .25, .125) else np.floor(scale * 128) / 128
        direction = np.where(t < k * split, 1, -1).astype("f")
        a = level + .0001 + (.9999 - level) * np.abs(u)
        b = np.clip(direction * (level - direction * 2**-bit) / a, -1, 1)
        yield (f"interrupted_{i}_{scale}_{h}_{split}", np.where(masks[i], u, signs * a).astype("f"),
               np.where(masks[i], v, signs * b).astype("f"))


def within():
    # Keep several bits of jitter and interrupt the signal with zeros.
    # Each reversal falls within or on a 512-term accumulation boundary.
    for k in (2048, 3072, 4096, 8192, 12288, 16384, 24576, 32768, 65536):
        p = np.arange(k, dtype=np.int32)
        d = p % 4
        steps = (128, 256, 512) if 4096 <= k <= 16384 else (256,)
        a = np.empty((128, k), dtype="f")
        a[2:64] = np.where(p == 1, 0., ((43 * p + 17) % 509 - 256) / 65536.)
        a[64:] = np.where(p == 1, 0., ((79 * p + 41) % 503 - 249) / 65536.)
        b = np.random.default_rng(8553 + k).random((k, 131), dtype="f") - .5
        for exp, live, step, rel in itertools.product(range(3), range(3, 9), steps, range(17, 20)):
            scale = 2.**(-exp / 2)
            active = (p >= 512) & (p % 8 < live)
            left = 1. - d * 2.**-24
            right = np.where(p & step, -1. + (3 - d) * 2.**-24,
                             1. - (2**(24 - rel - exp) - d) * 2.**-24)
            a[0] = scale * np.where(active, left, 0.)
            a[1] = scale * np.where(active, right, 0.)
            b[:, 1] = a[1]
            label = f"within_{exp}_{live}_{step}_{rel}"
            yield label, False, a[:33], b, 0, 1
            yield label, True, a, a.T.copy(), 0, 1


def reversals():
    # Reciprocal magnitudes can make the product nearly constant.
    # Reverse at various phases, including halfway through an accumulation.
    for k in (2048, 4096, 8192, 16384, 32768, 65536):
        rng = np.random.default_rng(64731 + k)
        a = rng.random((128, k), dtype="f") - .5
        b = a.T.copy()
        other = rng.random((k, 131), dtype="f") - .5
        rng = np.random.default_rng(74411 + k)
        t = np.arange(k, dtype=np.int32)
        u = rng.random(k, dtype="f")
        signs = np.where(rng.random(k, dtype="f") >= .5, 1, -1).astype("f")
        for exp, width in itertools.product(range(1, 5), (128, 256, 512, 1024)):
            level = 2.**-exp
            levels = (level + (1 - level) * u, np.exp2((u - 1) * exp), .5 + .5 * u)
            for phase in (0, 32, width // 2):
                direction = np.where((t + phase) & width, -1, 1).astype("f")
                for d in ((-1, 0) if width >= 512 else (-1, 0, 1, 2)):
                    bit = int(25 + exp - np.log2(width) + d)
                    for group, left in enumerate(levels[:2] if phase else levels):
                        x = np.clip(left + 2.**-12, level + .0001, 1).astype("f")
                        y = (np.clip(level - direction * 2.**-bit, 0, 1) / x).astype("f")
                        a[1] = b[:, 1] = signs * x
                        a[2] = b[:, 2] = other[:, 2] = signs * direction * y
                        label = f"reversal_{exp}_{width}_{phase}_{d}_{group}"
                        yield label, False, a[:33], other, 1, 2
                        yield label, True, a, b, 1, 2


def fixtures():
    yield from within()
    yield from reversals()
    for suite, depths in ((inverse, (896, *DEPTHS)),
                          (correlated, (512, 640, 768, 960, 1023, 1024, *DEPTHS)),
                          (interrupted, (503, 637, 773, 832, 951, 999, 1023, 1024, *DEPTHS))):
        for k in depths:
            if suite is interrupted:
                dims = ((1, 257), (145, 1), (137, 3), (43, 12), (7, 161),
                        (31, 129), (34, 139), (96, 139))
            else:
                dims = ((128 + k % 3, 128 + k % 3),)
                if suite is inverse:
                    dims += ((64 + k % 3, 128),)
            for m, n in dims:
                transposes = (False, True) if suite is correlated else (m == n,)
                for gram in transposes:
                    seed = 5951 + k + 31 * m + n if suite is interrupted else 7635471 + k
                    rng = np.random.Generator(np.random.PCG64(seed))
                    a = signed(rng, (m, k))
                    b = a.T.copy() if gram else signed(rng, (k, n))
                    if suite is interrupted and min(m, n) >= 16:
                        a *= .5
                        b *= .5
                    i = min(1, m - 1)
                    j = max(n - 2, 0) if suite is interrupted else 2
                    for t, (label, x, y) in enumerate(suite(k, rng)):
                        # Thin out the most expensive depths at a fixed cadence.
                        divisor = (4 if k <= 16384 else 12) if suite is correlated else (
                            7 if k <= 16384 else 119)
                        if k > 8192 and t % divisor:
                            continue
                        a[i], b[:, j] = x, y
                        if gram:
                            a[j], b[:, i] = y, x
                        yield label, gram, a, b, i, j


def evaluate(methods, case, gram, a, b, i, j):
    m, k = a.shape
    n = b.shape[1]
    c = np.empty((m, n), dtype=np.float32)
    pairs = [(i, j)] if not gram else [(i, j), (j, i), (i, i), (j, j)]
    ref = [math.fsum(a[r].astype("d") * b[:, s]) for r, s in pairs]
    for name, fn in methods.items():
        c.fill(np.nan)
        fn(m, n, k, a.ctypes.data, k, b.ctypes.data, n, c.ctypes.data, n)
        errors = [abs(float(c[r, s]) - value) for (r, s), value in zip(pairs, ref)]
        worst = int(np.argmax(errors))
        row, col = pairs[worst]
        error = errors[worst] if np.isfinite(c).all() else math.inf
        yield (case, int(gram), m, n, k, row, col, name, ref[worst], float(c[row, col]),
               error, int(error <= .002))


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
    for inputs in fixtures():
        count += 1
        for result in evaluate(methods, *inputs):
            out.writerow(result)
            bad[result[7]] += 1 - result[-1]
    print(f"{count} products per method, failures {bad}", file=sys.stderr)
    return int(bad["cob"] > 0)


if __name__ == "__main__":
    sys.exit(main())
