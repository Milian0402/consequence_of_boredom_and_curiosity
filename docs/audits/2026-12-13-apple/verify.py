#!/usr/bin/env python3
"""Independent offline replay of the archived timing and accuracy summaries."""
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RIVALS = "maxmul mp apple eigen fixed elastic openblas ulm blis brew xsmm cached mpcol vdsp".split()
PANELS = ("public", "unseen", "edges", "rotating", "large", "compact", "device", "server")
SEEDS = (2309, 4218, 6637, 8716)


def check(valid, message):
    if not valid:
        raise ValueError(message)


def digest():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)


def same(observed, expected, label):
    check(math.isclose(float(observed), float(expected), rel_tol=1e-8), label)


def geo(values):
    return math.exp(math.fsum(map(math.log, values)) / len(values))


def key(row):
    return tuple(row[k] for k in ("family", "m", "n", "k"))


def read(name):
    source = ROOT / name
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def timing(row):
    us, process, caller = (float(row[f]) for f in ("us", "process_us", "thread_us"))
    check(all(0 < x < math.inf for x in (us, process, caller)), "invalid time")
    check(0 <= float(row["rms"]) <= float(row["error"]) <= .002, "invalid error")
    return us, process, caller


def panel(name, folder="rank", rivals=RIVALS, seeds=SEEDS, raw=None):
    # Reconstruct each pair by its seed and round number. Numbers in
    # the archived tables are used only for the subsequent comparison.
    labels = set(rivals + ["base", "cob"])
    samples = defaultdict(lambda: defaultdict(dict))
    totals = defaultdict(lambda: [0., 0.])
    maximum = defaultdict(float)
    for seed in seeds:
        for row in read(f"{folder}/{raw or name}-{seed}.csv.gz"):
            shape, method = key(row), row["name"]
            block = samples[shape][seed, int(row["round"])]
            check(int(row["seed"]) == seed and method not in block, "duplicate or wrong seed")
            block[method], process, caller = timing(row)
            spent = totals[shape, method]
            spent[0] += process * int(row["batch"])
            spent[1] += caller * int(row["batch"])
            maximum[method] = max(maximum[method], float(row["error"]))
    for process, caller in totals.values():
        check(.98 < process / caller < 1.02, "CPU ratio")
    rows = list(read(f"{folder}/{name}.csv"))
    check(len(rows) == len(samples) and {key(r) for r in rows} == samples.keys(), name)
    wins, old, relative, total = [], [], [], []
    for row in rows:
        series = samples[key(row)]
        check(set(series) == {(s, i) for s in seeds for i in range(len(labels))}, "rounds")
        blocks = list(series.values())
        check(all(set(block) == labels for block in blocks), "incomplete block")
        raw = {q: median(t[q] for t in blocks) for q in labels}
        vs = {q: median(t[q] / t["cob"] for t in blocks) for q in labels}
        for q in labels:
            same(raw[q], row[q + "_us"], q)
            if q != "cob":
                same(vs[q], row[q], q)
        speed = min(vs[q] for q in rivals)
        base = min(median(t[q] / t["base"] for t in blocks) for q in rivals)
        same(speed, row["speed"], "speed")
        same(speed, vs[row["best"]], "leading rival")
        same(base, row["base_speed"], "baseline")
        for seed in seeds:
            group = [t for (s, _), t in series.items() if s == seed]
            rate = min(median(t[q] / t["cob"] for t in group) for q in rivals)
            same(rate, row[f"speed_{seed}"], "seed")
        wins.append(speed)
        old.append(base)
        relative.append(vs["base"])
        total.append((min(raw[q] for q in rivals), raw["cob"]))
    elapsed = sum(x for x, _ in total) / sum(y for _, y in total)
    print(f"{folder:8s} {name:9s} {sum(v > 1 for v in wins):2d}/{len(wins):2d}  {geo(wins):.5f}  "
          f"{geo(old):.5f}  {geo(relative):.5f}  {min(wins):.5f}  {elapsed:.5f}  "
          f"{maximum['cob']:.9f}")
    return len(rows) * len(seeds) * len(labels)**2


def combined(folder):
    public, unseen, edges = [list(read(f"{folder}/{p}.csv")) for p in PANELS[:3]]
    check([len(public), len(unseen), len(edges)] == [35, 35, 20], "ranking panel sizes")
    rows = public + unseen + edges
    check(len({key(r)[1:] for r in rows}) == 90, "repeated shape across panels")
    for group in (unseen + edges, rows):
        a, b, c = [[float(r[k]) for r in group] for k in ("speed", "base_speed", "base")]
        elapsed = sum(float(r["fastest_us"]) for r in group) / sum(float(r["cob_us"]) for r in group)
        print(f"{folder}  {len(group)} shapes  "
              f"leads {sum(x > 1 for x in a)} vs {sum(x > 1 for x in b)}  "
              f"above old {sum(x > 1 for x in c)}  vs best {geo(a):.5f}  "
              f"vs old {geo(c):.5f}  total {elapsed:.5f}")


def rounding(file, labels):
    rows = list(read(f"checks/{file}.csv"))
    check(len(rows) == 775 * len(labels), file)
    seen = defaultdict(dict)
    for r in rows:
        k = tuple(r[q] for q in ("inputs", "m", "n", "k"))
        check(r["name"] in labels and r["name"] not in seen[k], file)
        target, lo, hi = (float(r[q]) for q in ("target", "minimum", "maximum"))
        check(lo <= hi and all(map(math.isfinite, (target, lo, hi))), file)
        error = max(abs(lo - target), abs(hi - target))
        same(error, r["max_error"], file)
        check(int(error <= .002) == int(r["passed"]), file)
        seen[k][r["name"]] = error
    check(len(seen) == 775 and all(set(v) == set(labels) for v in seen.values()), file)
    for label in labels:
        errors = [v[label] for v in seen.values()]
        print(f"{file} {label}  {sum(e > .002 for e in errors)}/775 failed, "
              f"maximum {max(errors):.10g}")
    return seen


def accuracy(file):
    rows = list(read(f"checks/{file}.csv"))
    for name in ("base", "cob"):
        group = [r for r in rows if r["name"] == name]
        errors = sum(int(r["failed"]) for r in group)
        cells = sum(int(r["cells"]) for r in group)
        cases = sum(int(r["failed"]) > 0 for r in group)
        peak = max(float(r["max_error"]) for r in group)
        check(len(group) == (95 if file == "stress" else 6), file)
        if name == "cob":
            check(errors == 0 and peak <= .002, file)
        print(f"{file} {name}  {cases}/{len(group)} cases failed, "
              f"{errors}/{cells} values failed, maximum {peak:.10g}")


if __name__ == "__main__":
    digest()
    print("Field    Panel     leads  vs best  old/best  vs old  worst    total    max error")
    print(sum(panel(p) for p in PANELS), "timed batches")
    combined("rank")
    accuracy("stress")
    accuracy("depths")
    initial = rounding("rounding-initial", ["base", "cob"])
    fix = rounding("rounding-fix", ["guard49"])
    check(fix.keys() == initial.keys() and all(v["guard49"] <= .002 for v in fix.values()),
          "rounding correction")
