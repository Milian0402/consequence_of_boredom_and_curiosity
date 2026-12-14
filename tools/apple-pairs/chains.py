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
    for rows, limit in ((64, 1088), (32, 1536), (16, 2048)):
        total = bound(rows, limit)
        if total > budget:
            raise ValueError(f"{rows} rows at K={limit} exceed the budget")
        print(f"{rows} rows, K <= {limit}, absolute error <= {float(total)!r}")


if __name__ == "__main__":
    main()
