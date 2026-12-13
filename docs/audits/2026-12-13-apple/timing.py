#!/usr/bin/env python3
"""Compare elapsed-time and calling-thread scores on exactly the same observations."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent


def checked_blocks(folder, panel):
    # Run verify.py first for the complete validation of timing records.
    raw = "public" if panel == "legacy" else panel
    with (folder / f"{panel}.csv").open(newline="") as stream:
        table = csv.DictReader(stream)
        methods = [f[:-3] for f in table.fieldnames
                   if f.endswith("_us") and f != "fastest_us"]
        seeds = [int(f[6:]) for f in table.fieldnames if f.startswith("speed_")]
        shapes = {(r["m"], r["n"], r["k"]) for r in table}
    for seed in seeds:
        with gzip.open(folder / f"{raw}-{seed}.csv.gz", "rt", newline="") as stream:
            seen = set()
            block = {}
            for row in csv.DictReader(stream):
                key = (row["m"], row["n"], row["k"])
                group = key, int(row["round"])
                if not block:
                    start = group
                name = row["name"]
                if group != start or name in block or int(row["seed"]) != seed:
                    raise ValueError(f"{panel} unexpected timing order")
                block[name] = float(row["us"]), float(row["thread_us"]), int(row["batch"])
                if len(block) == len(methods):
                    if start in seen or set(block) != set(methods):
                        raise ValueError(f"{panel} duplicate block or different methods")
                    seen.add(start)
                    yield seed, key, block
                    block = {}
            if block or seen != {(k, r) for k in shapes for r in range(len(methods))}:
                raise ValueError(f"{panel} incomplete measurement")


def new_group():
    return dict(times=defaultdict(lambda: defaultdict(list)),
                samples=0, below=0, elapsed=0., caller=0.)


def observe(group, shape, block):
    elapsed, caller, _ = block["cob"]
    for name, (wall, cpu, batch) in block.items():
        group["samples"] += 1
        group["elapsed"] += wall * batch
        group["caller"] += cpu * batch
        group["below"] += cpu < .9 * wall
        if name not in ("cob", "base"):
            group["times"][shape][name].append((wall / elapsed, cpu / caller))


def show(label, group):
    wall, cpu = [], []
    for times in group["times"].values():
        for i, scores in enumerate((wall, cpu)):
            scores.append(min(median(pair[i] for pair in obs) for obs in times.values()))
    if not wall:
        raise ValueError(f"{label} missing data")
    print(f"{label:24s}  {len(wall):3}  {geometric_mean(wall):.5f}  "
          f"{sum(x>1 for x in wall):3}  {geometric_mean(cpu):.5f}  {sum(x>1 for x in cpu):3}  "
          f"{sum((x>1)!=(y>1) for x,y in zip(wall,cpu)):3}   "
          f"{100 * group['caller'] / group['elapsed']:6.2f}%  "
          f"{group['below']:5}/{group['samples']}")


def run(folder, names, per_seed=False):
    print("Panel                        N     wall  win   caller  win  flip   CPU/wall   <90%")
    pooled = new_group()
    for name in names:
        stats, split = new_group(), defaultdict(new_group)
        for seed, key, block in checked_blocks(folder, name):
            observe(stats, key, block)
            if per_seed:
                observe(split[seed], key, block)
            if name in ("public", "unseen", "edges"):
                observe(pooled, key, block)
        show(name, stats)
        for seed, group in split.items():
            show(f"  {seed}", group)
    if {"public", "unseen", "edges"} <= set(names):
        show("Three ranking panels", pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("panels", nargs="+")
    parser.add_argument("--per-seed", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.panels, args.per_seed)
