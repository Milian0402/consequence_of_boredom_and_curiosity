#!/usr/bin/env python3
"""Long paired blocks using the unchanged Apple single-thread comparison build."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT.parent / "apple-rank" / "public.txt"
SEEDS = (9721, 15458, 21019, 29624)
COB = "./cob.dylib"
RIVALS = {
    "maxmul": "./peers.dylib:maxmul", "mp": "./peers.dylib:mp",
    "apple": "./peers.dylib:apple", "eigen": "./eigen.dylib",
    "fixed": "./fixed.dylib", "elastic": "./elastic.dylib",
    "openblas": "./openblas.dylib", "ulm": "./ulm.dylib",
    "blis": "./blis.dylib", "brew": "./brew.dylib",
    "xsmm": "./xsmm0.dylib:rank_vendor_sgemm", "cached": "./xsmm1.dylib:rank_vendor_sgemm",
    "mpcol": "./peers.dylib:mpcol", "vdsp": "./peers.dylib:vdsp",
}
ALL = dict(RIVALS, base="./base.dylib", self=COB)
FIELDS = ("family m n k seed round position name batch us error process_us "
          "thread_us copies rms jit_bytes").split()


def require(check, message):
    if not check:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    files = ("binaries.sha256", "protocol.sha256", "revisions.txt")
    return dict(runner=digest(Path(__file__)), public=digest(PUBLIC),
                build={f: digest(folder / f) for f in files})


def tasks():
    shapes = PUBLIC.read_text().splitlines()
    names = tuple(ALL)
    for s, seed in enumerate(SEEDS):
        for i, shape in enumerate(shapes if s % 2 == 0 else reversed(shapes)):
            product = math.prod(map(int, shape.split()[1:]))
            calls = -(-500_000_000_000 // product)
            require(calls <= 65536 and calls * product < 10**12, "invalid batch")
            # In a two-method, one-shape process, the benchmark always
            # runs the SECOND listed method first, regardless of seed.
            for j in range(len(ALL)):
                index = (j + i + 5 * s) % len(ALL)
                other = names[index]
                order = ("cob", other) if (s + index) % 2 else (other, "cob")
                yield shape, seed, other, order, calls, calls * product + 1


def check_block(task, rows):
    shape, seed, other, order, calls, _ = task
    require(len(rows) == 4, f"incomplete block at {shape} {seed} {other}")
    times, checks = defaultdict(float), {}
    shortest = math.inf
    for i, data in enumerate(rows):
        require(len(data) == len(FIELDS), "invalid row")
        row = dict(zip(FIELDS, data))
        name = order[1] if i in (0, 3) else order[0]
        require(data[:4] == shape.split() and name == row["name"] and
                list(map(int, data[4:7])) == [seed, i // 2, i % 2] and
                int(row["batch"]) == calls and int(row["copies"]) == 1, "wrong design")
        duration, cpu, thread = (float(row[f]) for f in ("us", "process_us", "thread_us"))
        require(all(0 < t < math.inf for t in (duration, cpu, thread)), "invalid duration")
        require(.98 < cpu / thread < 1.02, f"CPU ratio at {shape} for {name}")
        error, rms, code = float(row["error"]), float(row["rms"]), int(row["jit_bytes"])
        require(0 <= rms <= error <= .002, "failed reference")
        require(code > 0 if name in ("xsmm", "cached") else code == 0, "JIT metadata")
        check = error, rms, code
        require(checks.setdefault(name, check) == check, "mismatched preflight")
        times[name] += duration
        shortest = min(shortest, duration * calls * 1e-6)
    if other == "self":
        require(checks["self"] == checks["cob"], "self-check disagreement")
    return times[other] / times["cob"], shortest


def replay(folder, complete):
    pinned = json.loads((folder / "paired.json").read_text())
    require(pinned == manifest(folder), "runner, shapes or build manifest changed")
    source = folder / "blocks.csv"
    if not source.exists() and complete:
        source = folder / "blocks.csv.gz"
    opener = gzip.open if source.suffix == ".gz" else open
    results = defaultdict(lambda: defaultdict(list))
    shortest, done = math.inf, 0
    with opener(source, "rt", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == FIELDS, "header")
        for task in tasks():
            first = next(reader, None)
            if first is None and not complete:
                break
            block = [first] + [next(reader, None) for _ in range(3)]
            ratio, duration = check_block(task, [r for r in block if r])
            results[task[0]][task[2]].append(ratio)
            shortest, done = min(shortest, duration), done + 1
        require(next(reader, None) is None, "extra data")
    return done, results, shortest


def verify(build):
    require(digest(build / "tools/apple-rank/public.txt") == digest(PUBLIC), "different shapes")
    for folder, hashes in ((build, "binaries"), (build / "tools/apple-rank", "protocol")):
        subprocess.run(["shasum", "-c", str(build / f"{hashes}.sha256")],
                       cwd=folder, check=True, stdout=subprocess.DEVNULL)


def run(folder, build):
    build = build.resolve()
    verify(build)
    if not folder.exists():
        folder.mkdir()
        for f in manifest(build)["build"]:
            shutil.copyfile(build / f, folder / f)
        (folder / "paired.json").write_text(json.dumps(manifest(build), indent=2) + "\n")
        (folder / "blocks.csv").write_text(",".join(FIELDS) + "\n")
    done, _, _ = replay(folder, False)
    require(manifest(folder) == manifest(build), "build changed")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", ULMBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    entries = dict(ALL, cob=COB)
    with (folder / "blocks.csv").open("a", newline="") as dest:
        writer = csv.writer(dest, lineterminator="\n")
        for index, task in enumerate(tasks()):
            if index < done:
                continue
            shape, seed, other, order, _, work = task
            print(index + 1, seed, shape, other, flush=True)
            command = ["./bench", str(seed), "2", str(work)] + [
                f"{name}={entries[name]}" for name in order]
            output = subprocess.check_output(command, input=shape + "\n", cwd=build,
                                             env=env, text=True)
            header, *rows = csv.reader(output.splitlines())
            require(header == FIELDS, "unexpected benchmark")
            check_block(task, rows)
            writer.writerows(rows)
            dest.flush()
    verify(build)


def score(folder, table):
    done, results, shortest = replay(folder, True)
    rows = []
    for shape, values in results.items():
        ratios = {name: median(blocks) for name, blocks in values.items()}
        best = min(RIVALS, key=ratios.get)
        row = dict(zip(FIELDS[:4], shape.split()))
        row.update(best=best, speed=ratios[best], **ratios)
        rows.append(row)
    control = [row["self"] for row in rows]
    noise = max(max(control), 1 / min(control))
    print(done, "blocks,", len(rows), "shapes, shortest segment", f"{shortest:.3f}s")
    print("Self range", f"{min(control):.5f} to {max(control):.5f}")
    for key in ("speed", *ALL):
        r = [row[key] for row in rows]
        print(f"{key:>10} {geometric_mean(r):.5f}  {sum(x > 1 for x in r)} leads  "
              f"{sum(x > noise for x in r)} above self range  worst {min(r):.5f}")
    if table:
        with table.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "score"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        if not args.build:
            parser.error("run requires --build")
        run(args.folder, args.build)
    score(args.folder, args.table)
