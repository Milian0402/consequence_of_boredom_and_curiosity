#!/usr/bin/env python3
"""Measure the first multiply after library loading in separate fresh processes."""
import argparse
import csv
import gzip
import json
import math
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

from pairs import COB, PUBLIC, RIVALS, digest, manifest, require, verify

HERE = Path(__file__).resolve().parent
ALL = dict(cob=COB, base="./base.dylib", **RIVALS)
SEEDS = tuple(30337 + 7907 * i for i in range(len(ALL)))
HEADER = "family m n k seed position method us process_us thread_us error rms jit_bytes".split()


def jobs():
    # One row of a balanced Williams square per seed. Each library has
    # every position once and every distinct predecessor once per shape.
    cases = PUBLIC.read_text().splitlines()
    labels = tuple(ALL)
    for r, seed in enumerate(SEEDS):
        for i in (range(len(cases)) if r % 2 == 0 else reversed(range(len(cases)))):
            for position in range(len(labels)):
                step = (position + 1) // 2 if position % 2 else -(position // 2)
                name = labels[(i + r + step) % len(labels)]
                yield tuple(cases[i].split()) + (str(seed), str(position), name)


def metadata(folder):
    return dict(paired=manifest(folder), script=digest(HERE / "first.py"),
                program=digest(HERE / "first.cpp"))


def check(job, row):
    require(len(row) == len(HEADER) and tuple(row[:7]) == job, f"wrong call for {job}")
    us, process, caller, maximum, rms = map(float, row[7:12])
    require(all(0 < t < math.inf for t in (us, process, caller)), "invalid time")
    require(0 <= rms <= maximum <= .002, "failed reference")
    jit = int(row[-1])
    require(jit > 0 if job[6] in ("xsmm", "cached") else jit == 0, "JIT metadata")
    return us, process, caller


def read(folder, partial=False):
    pin = json.loads((folder / "first.json").read_text())
    require(metadata(folder) == pin["inputs"], "runner, shapes or build manifest changed")
    source = folder / "first.csv"
    if not source.exists() and not partial:
        source = folder / "first.csv.gz"
    opener = gzip.open if source.suffix == ".gz" else open
    times = defaultdict(lambda: defaultdict(dict))
    totals = defaultdict(lambda: [0., 0.])
    per_shape = defaultdict(lambda: [0., 0., 0])
    done = 0
    with opener(source, "rt", newline="") as stream:
        reader = csv.reader(stream)
        require(next(reader) == HEADER, "header")
        for job in jobs():
            row = next(reader, None)
            if row is None and partial:
                break
            require(row is not None, "missing row")
            us, process, caller = check(job, row)
            method = job[6]
            times[job[:4]][method][job[4]] = us
            totals[method][0] += process
            totals[method][1] += caller
            clocks = per_shape[job[:4], method]
            clocks[0] += process
            clocks[1] += caller
            clocks[2] += 1
            done += 1
        require(next(reader, None) is None, "extra data")
    if not partial:
        for (shape, label), (process, caller, count) in per_shape.items():
            # CLOCK_PROCESS brackets both reads of CLOCK_THREAD. Allow
            # two microseconds per process for clock resolution and calls.
            require(abs(process - caller) < .02 * caller + 2 * count,
                    f"CPU ratio at {shape} for {label}")
    return times, totals, done


def run(folder, build):
    build = build.resolve()
    verify(build)
    program = build / "first"
    if not folder.exists():
        require(not program.exists(), "use a build without an existing first executable")
        subprocess.run(["c++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-D_DARWIN_C_SOURCE",
                        "-Wl,-stack_size,0x20000000", "-framework", "Accelerate",
                        str(HERE / "first.cpp"), "-o", str(program)], check=True)
        folder.mkdir()
        for f in manifest(build)["build"]:
            shutil.copyfile(build / f, folder / f)
        pin = dict(inputs=metadata(build), binary=digest(program))
        (folder / "first.json").write_text(json.dumps(pin, indent=2) + "\n")
        (folder / "first.csv").write_text(",".join(HEADER) + "\n")
    _, _, done = read(folder, partial=True)
    require(manifest(folder) == manifest(build), "different library build")
    saved = json.loads((folder / "first.json").read_text())
    require(digest(program) == saved["binary"], "binary changed")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", ULMBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with (folder / "first.csv").open("a", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for index, job in enumerate(jobs()):
            if index < done:
                continue
            if index == done or index % len(ALL) == 0:
                print(index, *job[:5], flush=True)
            lib, _, entry = ALL[job[6]].partition(":")
            output = subprocess.check_output(
                [str(program), *job[1:5], lib, entry or "cob_sgemm_rowmajor"],
                cwd=build, env=env, text=True)
            row = list(job) + output.strip().split(",")
            check(job, row)
            writer.writerow(row)
            stream.flush()
    verify(build)
    require(digest(program) == saved["binary"], "binary changed during run")


def score(folder, table):
    times, totals, n = read(folder)
    print(n, "processes")
    for method, (process, caller) in totals.items():
        # A first call can be much shorter than one scheduler time slice.
        # Sum the clocks across all such processes for each entry point.
        ratio = process / caller
        print(f"{method:>10}  CPU / caller {ratio:.6f}")
        require(.98 < ratio < 1.02, f"check CPU usage for {method}")
    rows = []
    for shape, values in times.items():
        current = values["cob"]
        ratios = {name: median(t[key] / current[key] for key in current)
                  for name, t in values.items() if name != "cob"}
        best = min(RIVALS, key=ratios.get)
        row = dict(zip(HEADER[:4], shape))
        row.update(best=best, speed=ratios[best], **ratios)
        row.update({name + "_us": median(values[name].values()) for name in ALL})
        rows.append(row)
    for method in ("speed", "base", *RIVALS):
        ratios = [r[method] for r in rows]
        print(f"{method:>10} {geometric_mean(ratios):.5f}  {sum(x > 1 for x in ratios)} leads  "
              f"worst {min(ratios):.5f}")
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
