#!/usr/bin/env python3
"""Roundoff budgets for a linear FMA chain and short dot-product tiles.

Assume finite binary32 inputs of magnitude <= 1, round-to-nearest
and one FMA per term. A masked lane is an extra zero term. This is
specific to the operation order in the code, not a general GEMM bound.
"""
from fractions import Fraction


def error(terms):
    # A partial sum after t terms is at most t in magnitude. Induct
    # through FMA and addition. The integer endpoints are representable,
    # and rounding is monotone. Half the spacing just below the next
    # power of two is sufficient, including at a power-of-two endpoint.
    assert 0 < terms < 2**24
    return Fraction(1 << (terms - 1).bit_length(), 1 << 25)


def bound(rows, depth):
    """Sum absolute local errors as each rounded value is consumed once.

    Rows refers to the equivalent single-column layout. A 16-lane
    dot for two to four columns has the 64-row budget. The 64-lane
    version folds each of four tiles before combining them in pairs,
    so the 16-row budget applies, including on an incomplete group.
    """
    if rows not in (16, 32, 64):
        raise ValueError("the dot paths use 16, 32 or 64 rows")
    tiles = 64 // rows
    chains = tiles * 16
    # For 32 rows each 64-wide load feeds two chains, alternating.
    # Bound even the busiest one by filling the whole masked load.
    length = ((depth + 63) // 64) * (4 // tiles)
    partials = chains * sum(error(t) for t in range(1, length + 1))
    # Within each tile the vertical fold adds four groups in a line.
    columns = 4 * tiles * sum(error(length * i) for i in (2, 3, 4))
    # Combine pairs of tiles, then combine the two pairs if present.
    merge = (tiles // 2) * 4 * error(length * 8)
    if tiles == 4:
        merge += 4 * error(length * 16)
    # cob_sme_finish_dots uses the same grouping with 64 chains.
    # Its smaller fallback has only balanced pairs, including FADDV.
    # For each four inputs, bounds at lengths (2, 2, 4) are no larger
    # than those at (2, 3, 4) used above.
    # Add four vectors in a balanced tree.
    finish = 2 * error(length * chains // 2) + error(length * chains)
    return partials + columns + merge + finish


def row_bound(terms, depth, scale):
    """Sum a sequence of short FMA chains into the output in binary32."""
    # The one-row kernel can divide a slab into even and odd banks.
    # Up to three remaining terms go to the even bank. When the odd
    # bank is empty, the final add of zero is exact. Check every other
    # length against the linear bound, including the cost of the add.
    linear = [Fraction(0)]
    for count in range(1, depth + 1):
        linear.append(linear[-1] + error(count))
        odd = 2 * (count // 4)
        if odd and linear[odd] + linear[count - odd] + error(count) > linear[count]:
            raise ValueError(f"row banks exceed the linear bound at {count}")
    # Increasing K only adds terms or increases the final add bound,
    # so it suffices to check the largest K at each depth. Half-size
    # A scales every representable endpoint and bound by exactly 1/2.
    total = sum(linear[min(depth, terms - p)] for p in range(0, terms, depth))
    total += sum(error(min(terms, p + depth)) for p in range(depth, terms, depth))
    return total / scale


def row_budget():
    """Check the padding and integer ranges in cob_sme_certify_rows."""
    # At most 15 binary32 adds sum the absolute values in a group.
    # A multiple of 2^-8 obtained by truncating and then adding two
    # units therefore exceeds the exact group mass by more than the
    # entire permitted rounding error of a dot product.
    margin = Fraction(1, 256) - 15 * error(16)
    limit = (1 << 33) // 500
    if not Fraction(limit, 1 << 33) <= Fraction(1, 500) < margin:
        raise ValueError("the row mass does not cover prior rounding")
    # Every fraction of the exact dot, including an odd or even bank,
    # is bounded by the mass of A through the end of its group. Even
    # after adding all previous errors it lies strictly below the
    # corresponding padded bound. Round an intermediate at most once
    # per term, once per pair of banks and once per combined slab.
    # With a mass bound P in units of 2^-8 the cost of each such
    # rounding is at most 2^bit_length(P) units of 2^-33. All costs
    # are positive, so this gives an induction for any accepted row.
    for depth in (64, 96):
        units = 16 * 256 + 2
        part = (depth // 16) * units
        prefix = (2752 // 16) * units
        # The previous slab passed. Even the most expensive next slab
        # must fit before the comparison, and both shifts must be valid.
        worst = limit + (depth + 1) * (1 << part.bit_length()) + (1 << prefix.bit_length())
        if not (0 < part <= prefix < 2**31 and worst < 2**32):
            raise ValueError("row budget overflow")
    return Fraction(limit, 1 << 33)


def strip_bound(terms, depth, scale):
    """Four independent FMA chains per output of cob_sme_banked_rows."""
    total = Fraction(0)
    for p in range(0, terms, depth):
        count = min(depth, terms - p)
        # Each bank gets at most ceil(count/4) terms, including the
        # scalar tail. Combine the two pairs, then merge with C.
        span = (count + 3) // 4
        total += 4 * sum(error(t) for t in range(1, span + 1))
        total += 2 * error(2 * span) + error(4 * span)
        if p:
            total += error(p + count)
    return total / scale


def narrow_bound(depth, parts, scale):
    """One to four compact columns, with each slab rounded to binary32."""
    # The first slab overwrites C. Subsequent slabs add to C in order.
    # With |B| <= 1/2, each endpoint t/2 is exactly representable and
    # half the original spacing bound suffices at each step, including
    # for subnormal partial sums. No rescaling of the actual data is used.
    slabs = parts * bound(16, depth)
    combine = sum(error(depth * t) for t in range(2, parts + 1))
    return (slabs + combine) / scale


def wide_narrow_bound(depth, parts, scale):
    """Two to four columns, with each FP32 slab added in binary64."""
    # Add at most 'parts' exactly widened sums, then round the result
    # once. Each intermediate magnitude is bounded by the term count.
    terms = parts * depth
    assert parts > 7
    wide = Fraction(parts * terms, 1 << 53)
    return (parts * bound(16, depth) + wide + error(terms)) / scale


def column_bound(depth, parts, scale):
    """One column, with the final four vectors per slab added in binary64."""
    # Each input to the four-way fold is a binary32 number and widens
    # exactly. Replace the three binary32 additions in bound() with
    # a conservative allowance for all additions in binary64.
    unmerged = bound(16, depth) - 2 * error(depth // 2) - error(depth)
    terms = parts * depth
    assert terms <= 8192
    # Even a left-to-right sum uses at most 4 * parts binary64 adds,
    # each on a partial sum bounded by the represented term count.
    wide = Fraction(4 * parts * terms, 1 << 53)
    return (parts * unmerged + wide + error(terms)) / scale


def direct_bound(terms):
    """Widen both FP32 operands before multiplying them."""
    # Each first FMA into zero is exact. Only K-1 additions or FMAs
    # can round in this tree. Unit inputs keep each subtotal within
    # the exactly representable integer endpoints +/- K. Round once
    # more to binary32 at the end.
    assert 0 < terms <= 65536
    return Fraction(terms * (terms - 1), 1 << 53) + error(terms)


def main():
    budget = Fraction(2, 1000)
    linear = sum(error(t) for t in range(1, 302))
    if not (linear <= budget < linear + error(302)):
        raise ValueError("unexpected first depth outside the linear FMA budget")
    print(f"Linear FMA, K <= 301, absolute error <= {float(linear)!r}")
    # Each partial has a representable endpoint t - min(t, prefix)/2.
    # Rounding that endpoint up to an integer only enlarges the bound.
    costs = []
    for k in range(302, 409):
        prefix = 16 * (1 + (k - 302) // 7) if k < 354 else 128 + 16 * ((k - 354) // 6)
        cost = sum(error(t - min(t, prefix) // 2) for t in range(1, k + 1))
        if cost > budget:
            raise ValueError(f"{prefix} half-sized terms at K={k} exceed the budget")
        costs.append(cost)
    print(f"Linear FMA with half-sized prefix, 302 <= K <= 408, "
          f"absolute error <= {float(max(costs))!r}")
    print(f"Certified row slabs, absolute error <= {float(row_budget())!r}")
    for terms, depth, scale in (
        (512, 192, 1), (752, 128, 1), (848, 96, 1), (1184, 64, 1),
        (768, 256, 2), (928, 192, 2), (1408, 128, 2), (1600, 96, 2), (2048, 64, 2),
    ):
        total = row_bound(terms, depth, scale)
        if total > budget:
            raise ValueError(f"row slabs at K={terms} exceed the budget")
        print(f"Row slabs, K <= {terms}, depth {depth}, |A| <= {1 / scale:g}, "
              f"absolute error <= {float(total)!r}")
    # Costs are monotone in K at a fixed depth, also across the
    # transition to a new slab. Check the endpoint of every range.
    for terms, depth, scale in ((832, 512, 1), (1408, 256, 1), (1952, 128, 1), (3200, 128, 2)):
        total = strip_bound(terms, depth, scale)
        if total > budget:
            raise ValueError(f"four banks at K={terms} exceed the budget")
        print(f"Four banks, K <= {terms}, depth {depth}, |A| <= {1 / scale:g}, "
              f"absolute error <= {float(total)!r}")
    for rows, limit in ((64, 1088), (32, 1536), (16, 2048)):
        total = bound(rows, limit)
        if total > budget:
            raise ValueError(f"{rows} rows at K={limit} exceed the budget")
        print(f"{rows} rows, K <= {limit}, absolute error <= {float(total)!r}")
    total = direct_bound(65536)
    if total > budget:
        raise ValueError("direct dot at K=65536 exceeds the budget")
    print(f"Direct FP64 dot, K <= 65536, absolute error <= {float(total)!r}")
    for label, fn, cases in (
        ("Two to four columns", narrow_bound, ((1024, 3, 1), (512, 7, 1), (2048, 2, 2), (1024, 6, 2))),
        ("Two to four columns with FP64 sum", wide_narrow_bound,
         ((512, 9, 1), (256, 24, 1), (128, 57, 1), (512, 19, 2), (256, 49, 2))),
        ("One column", column_bound, ((1024, 4, 1), (512, 11, 1), (256, 31, 1), (1024, 8, 2))),
    ):
        for depth, parts, scale in cases:
            total = fn(depth, parts, scale)
            if total > budget:
                raise ValueError(f"{label} at {parts} x {depth} exceed the budget")
            print(f"{label}, K <= {parts * depth} ({parts} x {depth}), "
                  f"|B| <= {1 / scale:g}, absolute error <= {float(total)!r}")


if __name__ == "__main__":
    main()
