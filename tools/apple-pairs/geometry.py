#!/usr/bin/env python3
"""Generate the follow-up geometry controls without inspecting any timings."""
import hashlib
import sys


def pick(group, prefix="apple-fresh-rectangles-28"):
    counter = 0

    def choose(a, b):
        nonlocal counter
        counter += 1
        assert a <= b
        key = f"{prefix}/{group}/{counter}"
        return a + int(hashlib.sha256(key.encode()).hexdigest(), 16) % (1 + b - a)
    return choose


def tiny():
    selected = set()
    for lo, hi in ((0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, 16384)):
        draw = pick(hi, "extra-matrices-v1")
        for _ in range(40):
            while True:
                m, n = draw(4, 64), draw(4, 64)
                k0, k1 = lo // (m * n) + 1, min(192, hi // (m * n))
                if k0 <= k1:
                    k = draw(k0, k1)
                    if (m, n, k) not in selected:
                        break
            selected.add((m, n, k))
            yield f"to{hi}", m, n, k


def thin():
    for m in (1, 2, 3, 4, 5, 6, 8, 11, 16):
        draw = pick(f"row{m}", "extra-matrices-v1")
        for lo, hi in ((2, 12), (13, 30), (31, 56), (57, 110)):
            for cut in (False, True):
                n = draw(lo, hi) * 128
                k = draw(3, min(112, 64 * 1024**2 // (128 * n))) * 128
                if cut:
                    n -= 2 * draw(0, 60) + 1
                    k -= 2 * draw(0, 60) + 1
                yield f"m{m}", m, n, k


def fringe():
    for lower, upper in ((2560, 3839), (3840, 5375), (5376, 6783), (6784, 8767)):
        draw = pick(f"edge{lower}", "extra-matrices-v1")
        for square in (True, False):
            for residue in (0, 1, 2, 3):
                x = [4 * draw(lower // 4, upper // 4) + (residue + i) % 4 for i in range(3)]
                if square:
                    x = [x[0]] * 3
                if not x[0] % 32 and not x[1] % 32:
                    x[0] -= 4
                    if square:
                        x[1] = x[2] = x[0]
                yield f"fringe{lower}", *x


def blocks():
    draw = pick("outer", "extra-matrices-v1")
    squares = set()
    for lo, hi in ((52, 63), (64, 75), (76, 87), (88, 98)):
        for _ in range(2):
            s = 128 * draw(lo, hi)
            while s in squares:
                s = 128 * draw(lo, hi)
            squares.add(s)
            yield "large", s, s, s
    for lo, hi in ((52, 64), (65, 78)):
        for _ in range(4):
            while True:
                m, n, k = (128 * draw(lo, hi) for _ in range(3))
                if (m * n + m * k + n * k <= 2**28 and
                        3 * m * n * k >= 6656 * (m * n + m * k + n * k)):
                    break
            yield "large_rect", m, n, k


def long_k():
    # N in four bands. For each draw eight heights in whole tiles,
    # including widths which leave a last panel of one, two or three tiles.
    for low, high in ((2, 5), (6, 9), (10, 15), (16, 39)):
        draw = pick(f"long{low}")
        for height in range(2, 17, 2):
            for odd in (False, True):
                m = (height + draw(-1, 0) if height != 2 else 2) * 16
                n = draw(low, high) * 64
                k = 64 * draw(33, min(504, (32 * 1024**2) // (64 * n)))
                if odd:
                    m -= draw(1, 15)
                    n -= draw(1, 63)
                    k -= draw(1, 63)
                yield "longEdge" if odd else "longFull", m, n, k


def medium():
    for height in (2, 3, 5, 8, 13, 21, 34, 55, 89):
        draw = pick(f"other{height}")
        for low, high in ((2, 7), (8, 15), (16, 32), (33, 72)):
            for uneven in (False, True):
                m, n = height * 16, draw(low, high) * 64
                k = 32 * draw(8, 140)
                if uneven:
                    m -= draw(1, 15)
                    n -= draw(1, 63)
                    k -= draw(1, 31)
                yield "midEdge" if uneven else "midFull", m, n, k


def general():
    # A separate, deterministic panel made of larger tensors similar to
    # commonly published square, deep, wide, small-batch and tall products.
    for group in range(6):
        draw = pick(f"general{group}")
        for j in range(6):
            if group == 0:
                s = 64 * draw(4 + 8 * j, 11 + 8 * j)
                yield "square", s, s, s
            elif group == 1:
                yield "depth", 16 * draw(2, 12), 64 * draw(3, 17), 128 * draw(54, 209)
            elif group < 5:
                lo, hi = ((2, 5), (6, 14), (80, 264))[group - 2]
                m = 16 * draw(lo, hi)
                n = 64 * draw(24, 350)
                k = 64 * draw(8, min(224, 96 * 1024**2 // (64 * n)))
                yield ("small", "medium", "large")[group - 2], m, n, k
            else:
                m = 128 * draw(21, 118)
                n = 64 * draw(2, 9)
                k = 64 * draw(27, min(226, 96 * 1024**2 // (64 * m)))
                yield "tall", m, n, k


PANELS = {
    "tiny": tiny, "thin": thin, "fringe": fringe, "blocks": blocks,
    "long": long_k, "medium": medium, "general": general,
}


def generate(name):
    for family, m, n, k in PANELS[name]():
        assert min(m, n, k) > 0
        yield f"{family} {m} {n} {k}\n"


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PANELS:
        sys.exit("Provide one of " + ", ".join(PANELS))
    sys.stdout.writelines(generate(sys.argv[1]))
