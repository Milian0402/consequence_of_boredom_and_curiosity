"""Additional sparse and near-constant inputs for patterns.py."""
import math

import numpy as np


def sparse():
    """Only part of each dot, one row, one column or one entry carries the result."""
    shapes = (
        (1, 128), (2, 128), (4, 97), (6, 12), (8, 193), (13, 9), (17, 128),
        (16, 1), (64, 1), (68, 3), (83, 4), (97, 17), (56, 73),
    )
    for m, n in shapes:
        for k in (511, 769, 1024, 1792, 2048, 4096, 5017, 8192, 16384, 32768, 65536):
            if k > 16384 and m * n > 600:
                continue
            t = np.arange(k, dtype=np.int64)
            z = np.ones(k, dtype=np.float32)
            near = z - np.float32(2**-17)
            for stop in (320, 513, 768, 1024, 1631, 2130, 3329, 6145, 8159):
                if stop > k:
                    continue
                x = (t < stop).astype(np.float32)
                ramp = .9375 + ((t - stop) % 16127) * 2**-18
                y = np.where(t < stop, 1. - 2**-17, ramp).astype(np.float32)
                yield f"prefix_{stop}", m, n, x, y
                yield f"suffix_{stop}", m, n, y[::-1], x[::-1]
            if m > 1:
                yield "row", m, n, z, near, 0, None
                yield "last_row", m, n, near, z, m - 1, None
            if n > 1:
                yield "col", m, n, z, near, None, 0
                yield "last_col", m, n, near, z, None, n - 1
            if m > 1 and n > 1:
                yield "entry", m, n, z, near, 0, 0
                yield "corner", m, n, z, near, m - 1, 0


def partial():
    """Combine a nearly constant prefix with a section of unrelated values."""
    rng = np.random.Generator(np.random.PCG64(733495))
    depths = (
        320, 381, 449, 510, 512, 577, 671, 799, 853, 973, 1024, 1133, 1371, 1521, 1536,
        1787, 2047, 2679, 3265, 4337, 5443, 7025, 11043, 17255, 26745, 44733, 57177,
    )
    for k in depths:
        for m, n in ((1, 129), (3, 254), (8, 251), (17, 65), (32, 4)):
            if k > 12000 and m * n > 650:
                continue
            t = np.arange(k, dtype=np.int64)
            z = np.ones(k, dtype=np.float32)
            x, y = rng.random((2, k), dtype=np.float32)
            stop = min(k - 41, int(rng.integers(455, 2524)))
            for bit in (15, 17, 19, 21):
                near = z - np.float32(2**-bit)
                sx = (t < stop).astype(np.float32)
                sy = np.where(t < stop, near, .89 * y + .08)
                yield f"prefix_{stop}_{bit}", m, n, sx, sy
                yield f"suffix_{stop}_{bit}", m, n, sy[::-1], sx[::-1]
                sy = np.where(t < stop, near, y - .5)
                yield f"full_{stop}_{bit}", m, n, sx, sy
                mixed = np.where(t < stop, z, .08 * x + .7)
                yield f"compete_{stop}_{bit}", m, n, mixed, sy
            for period in (2, 4, 9, 13, 31, 77):
                pulses = np.where(t % period == 0, .9399, .00087).astype(np.float32)
                mask = (y < rng.random()).astype(np.float32)
                yield f"sparse_{period}", m, n, pulses, mask
                yield f"flip_{period}", m, n, mask, pulses
                yield f"random_{period}", m, n, .8174 * mask, x
                mix = np.where(t % period == 0, .613, .141).astype(np.float32)
                yield f"mixed_{period}", m, n, .8174 * mask, mix
            yield "first_col", m, n, .937124 * z, .9821 * z, None, 0
            yield "last_row", m, n, .997127 * z, .9481 * z, m - 1, None


def boundaries():
    """Probe the 16-row kernel and its shorter tail around partial-sum boundaries."""
    rng = np.random.Generator(np.random.PCG64(1390013))
    depths = (
        961, 1259, 1479, 1535, 1536, 1641, 1791, 1889, 1983, 2037, 2047, 2048, 2049,
        2297, 2432, 2551, 2722, 2816, 2939, 3071, 3072, 3203, 3399, 3507, 3584, 3745,
        3839, 3968, 4009, 4095,
    )
    for k in depths:
        t = np.arange(k, dtype=np.int64)
        z = np.ones(k, dtype=np.float32)
        for bit in range(14, 24):
            for mult in (1, 3, 7, 9, 15, 17, 21):
                for m in (3, 16):
                    yield f"nearone{bit}_{mult}", m, 1, z, z - np.float32(mult * 2**-bit)
        for j in range(512):
            x = z * np.float32(rng.uniform(.85, 1.0))
            y = z * np.float32(rng.uniform(.85, 1.0))
            for m in (3, 16):
                yield f"constant_{j}", m, 1, x, y
        for period in (2, 3, 5, 7, 9, 16, 32, 63, 64, 68, 256, k // 4, k // 3, k // 2):
            r = rng.random(k, dtype=np.float32)
            s = np.where(t // period % 2, -1., 1.).astype(np.float32)
            spikes = np.where(t % period == 0, .00333, .9915277).astype(np.float32)
            for m in (3, 16):
                yield f"block_{period}", m, 1, z - .025 * r, .94153 * s
                yield f"spikes_{period}", m, 1, .987432 * z, spikes
                yield f"binary_{period}", m, 1, .994713 * z, (.1263 * np.rint(r) + .87) * s


def evaluate_masked(methods, case, m, n, x, y, row, col):
    """Report the extremes on active entries and maximum absolute value elsewhere."""
    if x.dtype != np.float32 or y.dtype != np.float32 or x.shape != y.shape:
        raise ValueError("expected FP32 vectors of equal lengths")
    k = len(x)
    a = np.broadcast_to(x, (m, k)).copy()
    b = np.broadcast_to(y[:, None], (k, n)).copy()
    active = np.ones((m, n), dtype=bool)
    if row is not None:
        a[np.arange(m) != row, :] = 0.
        active[np.arange(m) != row, :] = False
    if col is not None:
        b[:, np.arange(n) != col] = 0.
        active[:, np.arange(n) != col] = False
    target = math.fsum(float(u) * float(v) for u, v in zip(x, y))
    c = np.empty((m, n), dtype=np.float32)
    for name, fn in methods.items():
        c.fill(np.nan)
        fn(m, n, k, a.ctypes.data, k, b.ctypes.data, n, c.ctypes.data, n)
        lo, hi = float(c[active].min()), float(c[active].max())
        inactive = float(np.max(np.abs(c[~active]), initial=0.))
        error = max(abs(lo - target), abs(hi - target), inactive)
        if not np.isfinite(c).all():
            error = math.inf
        yield case, m, n, k, name, target, lo, hi, inactive, error, int(error <= .002)
