#!/usr/bin/env python3
"""Check timing sensitivity without changing the registered score."""
import argparse
import csv
import math
import random
from pathlib import Path
from statistics import geometric_mean, median, stdev

from score import PEERS, SEEDS, load, metrics


def sign_test(ratios):
    """Two-sided exact sign test around 1, ignoring ties."""
    wins = sum(r > 1 for r in ratios)
    losses = sum(r < 1 for r in ratios)
    n = wins + losses
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1))
    return min(1., 2 * tail / 2**n)


def interval(numbers, aggregate, rng, samples=4000):
    estimates = sorted(aggregate(rng.choices(numbers, k=len(numbers))) for _ in range(samples))
    tail = samples // 40
    return estimates[tail], estimates[-tail - 1]


def half(values, seeds):
    return metrics({name: {key: t for key, t in times.items() if key[0] in seeds}
                    for name, times in values.items()})


def analyze(case, values, rng):
    full = metrics(values)
    first, last = half(values, SEEDS[:2]), half(values, SEEDS[2:])
    times = values["cob"]
    peer = full["best"]
    pairs = [values[peer][key] / t for key, t in times.items()]
    versus_base = [values["base"][key] / t for key, t in times.items()]
    limits = interval(pairs, median, rng)
    seeds_ahead = sum(metrics(values, s)["speed"] > 1 for s in SEEDS)
    return dict(family=case[0], m=case[1], n=case[2], k=case[3],
                best=peer, speed=full["speed"], first=first["speed"], last=last["speed"],
                seeds_ahead=seeds_ahead, pairs_won=sum(x > 1 for x in pairs),
                paired_lo=limits[0], paired_hi=limits[1], paired_p=sign_test(pairs),
                paired_cv=stdev(pairs) / (sum(pairs) / len(pairs)),
                base=full["base"], base_first=first["base"], base_last=last["base"],
                base_pairs_won=sum(x > 1 for x in versus_base),
                median_ratio=min(full[f"{name}_us"] for name in PEERS) / full["cob_us"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("public", "unseen", "edges", "rotating", "large", "compact"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    times, _, _, _ = load(args.panel, args.folder)
    rng = random.Random(28471836)
    rows = [analyze(case, values, rng) for case, values in times.items()]
    if args.table:
        with args.table.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
    print(args.panel, len(rows), "shapes")
    for field in ("speed", "base", "median_ratio"):
        ratios = [r[field] for r in rows]
        print(field, f"{geometric_mean(ratios):.5f}", sum(r > 1 for r in ratios), "wins")
        if len(rows) > 1:
            lo, hi = interval(ratios, geometric_mean, rng, 10000)
            print(f"  shape bootstrap [{lo:.5f}, {hi:.5f}], sign p={sign_test(ratios):.4g}")
    for field in ("first", "last", "base_first", "base_last"):
        print(field, f"{geometric_mean(r[field] for r in rows):.5f}")
    print("Ahead in both seed pairs", sum(min(r["first"], r["last"]) > 1 for r in rows))
    print("Paired interval above 1", sum(r["paired_lo"] > 1 for r in rows))
    print("Paired CV above 2%", sum(r["paired_cv"] > .02 for r in rows))
    print("Ahead of the previous revision and all rivals",
          sum(min(r["speed"], r["base"]) > 1 for r in rows))


if __name__ == "__main__":
    main()
