#!/usr/bin/env python3
"""Replay apple-rank paired timings. All speed ratios above one favor COB."""
import argparse
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

HERE = Path(__file__).resolve().parent
JIT = ("xsmm", "cached")
ORIGINAL = ("maxmul", "mp", "apple", "eigen", "fixed", "elastic", "openblas", "ulm", "blis", "brew")
PEERS = ORIGINAL + JIT + ("mpcol", "vdsp")
METHODS = ("cob", "base") + PEERS
PANELS = ("public", "unseen", "edges", "rotating", "large", "compact", "device", "server")
SEEDS = (2309, 4218, 6637, 8716)
ROUNDS = len(METHODS)
WORK = 4_000_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule(panel, m, n, k):
    batch = min(65536, max(1, WORK // (m * n * k)))
    if panel != "rotating":
        return batch, 1
    size = 4 * (m * k + k * n + m * n)
    copies = min(1024, max(3, ((128 << 20) + size - 1) // size))
    return max(1, batch // copies) * copies, copies


def load(panel, folder):
    protocol = folder / "protocol"
    if not protocol.is_dir():
        protocol = HERE
    manifest = folder / "protocol.sha256"
    if manifest.exists():
        checksums = {}
        for record in manifest.read_text().splitlines():
            digest, name = record.split(maxsplit=1)
            checksums[Path(name).name] = digest
        running_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        require(checksums.get("score.py") == running_hash, "wrong scorer for this run")
        for name in (f"{panel}.txt", "score.py", "run.sh", "bench.cpp"):
            actual = hashlib.sha256((protocol / name).read_bytes()).hexdigest()
            require(checksums.get(name) == actual, f"{name} has changed since the run")
    cases = [tuple(line.split()) for line in (protocol / f"{panel}.txt").read_text().splitlines()]
    require(len(set(c[1:] for c in cases)) == len(cases), "duplicate shape")
    timings = {case: defaultdict(dict) for case in cases}
    errors, cpu, thread = (defaultdict(float) for _ in range(3))
    shape_cpu, shape_thread = defaultdict(float), defaultdict(float)
    rms = defaultdict(float)
    for seed in SEEDS:
        path = folder / f"{panel}-{seed}.csv.gz"
        with gzip.open(path, "rt") as source:
            data = csv.DictReader(source)
            for index, case in enumerate(cases if seed % 2 else reversed(cases)):
                m, n, k = map(int, case[1:])
                batch, copies = schedule(panel, m, n, k)
                initial = {}
                for r in range(ROUNDS):
                    for position in range(len(METHODS)):
                        row = next(data, None)
                        require(row is not None, f"{path} ended early")
                        where = f"{path.name} line {data.line_num}"
                        require(tuple(row[f] for f in ("family", "m", "n", "k")) == case, where)
                        p = position if seed % 2 else len(METHODS) - 1 - position
                        step = (p + 1) // 2 if p % 2 else -(p // 2)
                        method = METHODS[(seed + index + r + step) % len(METHODS)]
                        require(method == row["name"], f"{where} unexpected method")
                        require([int(row[x]) for x in ("seed", "round", "position", "batch", "copies")] ==
                                [seed, r, position, batch, copies], f"{where} invalid pairing")
                        us, error, process, caller = (float(row[f]) for f in
                                                      ("us", "error", "process_us", "thread_us"))
                        require(all(math.isfinite(x) and x > 0 for x in (us, process, caller)), where)
                        require(0 <= error <= .002, f"{where} failed FP64 check")
                        root_mean = float(row["rms"])
                        require(0 <= root_mean <= error, f"{where} invalid RMS error")
                        code = int(row["jit_bytes"])
                        require(code > 0 if method in JIT else code == 0, f"{where} wrong JIT size")
                        check = error, root_mean, code
                        require(initial.setdefault(method, check) == check, where)
                        rms[method] = max(rms[method], root_mean)
                        errors[method] = max(errors[method], error)
                        cpu[method] += process * batch
                        thread[method] += caller * batch
                        shape_cpu[case, method] += process * batch
                        shape_thread[case, method] += caller * batch
                        timings[case][method][seed, r] = us
            require(next(data, None) is None, f"{path} has extra data")
    for (case, method), total in shape_cpu.items():
        ratio = total / shape_thread[case, method]
        require(0.98 < ratio < 1.02, f"CPU ratio for {method} at {case} is {ratio:.4f}")
    utilization = {method: cpu[method] / thread[method] for method in METHODS}
    for method, ratio in utilization.items():
        require(0.98 < ratio < 1.02, f"check thread settings for {method} ({ratio:.4f})")
    return timings, errors, utilization, rms


def metrics(values, seed=None):
    """The rival can vary between shapes, never between rounds on one shape."""
    keys = [key for key in values["cob"] if seed is None or seed == key[0]]

    def ratio(a, b):
        return median(values[a][key] / values[b][key] for key in keys)

    times = {f"{q}_us": median(values[q][key] for key in keys) for q in METHODS}
    ratios = {q: ratio(q, "cob") for q in METHODS if q != "cob"}
    best = min(PEERS, key=ratios.get)
    return dict(best=best, speed=ratios[best],
                base_speed=min(ratio(q, "base") for q in PEERS),
                fastest_us=min(times[f"{q}_us"] for q in PEERS), **times, **ratios)


def summary(name, records):
    speed = [r["speed"] for r in records]
    base = [r["base_speed"] for r in records]
    total = sum(r["fastest_us"] for r in records) / sum(r["cob_us"] for r in records)
    print(f"{name:>12}  {len(records):3d}  {geometric_mean(speed):.4f}  "
          f"{sum(x > 1 for x in speed):3d}  {sum(x > 1.05 for x in speed):3d}  "
          f"{sum(x < 0.95 for x in speed):3d}  {min(speed):.4f}  {total:.4f}  "
          f"{geometric_mean(base):.4f}  {sum(x > 1 for x in base):3d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    times, errors, cpu, rms = load(args.panel, args.folder)
    print("       panel    N   speed  win  >5%  <-5%  worst   total    old   won")
    records, groups = [], defaultdict(list)
    for case, values in times.items():
        row = dict(zip(("family", "m", "n", "k"), case))
        row.update(metrics(values))
        row.update({f"speed_{s}": metrics(values, s)["speed"] for s in SEEDS})
        records.append(row)
        groups[case[0]].append(row)
    for group, rows in groups.items():
        summary(group, rows)
    for seed in SEEDS:
        summary(str(seed), [metrics(v, seed) for v in times.values()])
    summary(args.panel, records)
    original = [min(r[p] for p in ORIGINAL) for r in records]
    print("Initial ten rivals", f"{geometric_mean(original):.5f}", sum(x > 1 for x in original), "wins")
    print("Ahead on every seed", sum(min(r[f"speed_{s}"] for s in SEEDS) > 1 for r in records))
    print("Within 1%", sum(.99 <= r["speed"] <= 1.01 for r in records))
    print("Within 3%", sum(.97 <= r["speed"] <= 1.03 for r in records))
    print("Five lowest scores")
    for row in sorted(records, key=lambda x: x["speed"])[:5]:
        print("{m}x{n}x{k} {best} {speed:.5f}".format(**row))
    print("   reference  ratio  wins   max error     max RMS  CPU / caller")
    for q in METHODS:
        ratios = [r[q] if q != "cob" else 1.0 for r in records]
        print(f"{q:>12}  {geometric_mean(ratios):.4f}  {sum(x > 1 for x in ratios):3d}   "
              f"{errors[q]:.8f}  {rms[q]:.8f}   {cpu[q]:.5f}")
    if args.table:
        with args.table.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            for row in records:
                writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()
