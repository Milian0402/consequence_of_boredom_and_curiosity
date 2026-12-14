#!/usr/bin/env python3
"""Replay bench_gemm's default input distribution in the balanced Apple harness.

Seed zero reproduces the repository benchmark, before any warmups. Three
additional initial states vary the sample. Keep the 0.002 absolute cutoff
for eligibility, including against the previous build.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import balanced
from fresh import PREVIOUS, distinct
from pairs import COB, PUBLIC, RIVALS, digest, manifest, require, verify
import unit

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1] / "bench" / "bench_gemm.c"
SOURCES = (*unit.SOURCES, Path(__file__), HERE / "fresh.py", BENCH)
SEEDS = (0, 1, 2, 3)
PEERS = ("maxmul", "mp", "apple", "openblas")


def driver():
    source = BENCH.read_text()
    start = source.index("static uint32_t rng_next")
    end = source.index("static void fill_random", start)
    seed = "0x9e3779b9u ^ (uint32_t)(shape.m * 131 + shape.n * 17 + shape.k);"
    require(source.count(seed) == 1, "bench_gemm seed changed")
    require("fill_random(a, a_count, &state);\n        fill_random(b, b_count, &state);" in source,
            "bench_gemm fill order changed")
    return unit.modified(
        "bench.cpp",
        ("seed + m + 7u * n + 31u * k;", "0x9e3779b9u ^ (m * 131u + n * 17u + k + seed * 17777u);"),
        ("struct Matrix {", source[start:end] + "struct Matrix {"),
        ("std::mt19937 rng(mat.key);", "uint32_t rng(mat.key);"),
        ("std::mt19937 rng(mat->key);", "uint32_t rng(mat->key);"),
        ("""auto sample = [rotating](std::mt19937 &rng) {
        float v = float(rng() >> 8) * 0x1p-24f - 0.5f;
        return rotating ? 2 * v : v;
    };""", "auto sample = [](uint32_t &rng) { return rng_f32(&rng); };"),
        ("method.error > 0.002", "method.error > 0.008"))


def collect(folder, tmp, score, build, previous):
    verify(build)
    verify(previous)
    earlier = (previous / "revisions.txt").read_text().splitlines()
    require(f"cob {PREVIOUS}" in earlier, "wrong previous build")
    program = tmp / "bench.cpp"
    program.write_text(driver())
    subprocess.run(["c++", "-O3", "-std=c++20", "-D_DARWIN_C_SOURCE", "-Wall", "-Wextra",
                    "-Wl,-stack_size,0x20000000", "-framework", "Accelerate", "bench.cpp",
                    "-o", "bench"], cwd=tmp, check=True)
    pin = dict(sources={p.name: digest(p) for p in SOURCES}, new=manifest(build),
               previous=manifest(previous), earlier=earlier,
               before=digest(previous / COB), after=digest(build / COB),
               revisions=(build / "revisions.txt").read_text().splitlines(),
               executable=digest(tmp / "bench"), source=digest(program))
    distinct(pin)
    file = folder / "native.json"
    if not folder.exists():
        folder.mkdir()
        file.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    require(pin == json.loads(file.read_text()), "runner or build changed")
    entries = dict(cob=str(build / COB), base=str(previous / COB))
    entries.update((key, str(build / RIVALS[key])) for key in PEERS)
    balanced.measure("native", folder, tmp, PUBLIC.read_text().splitlines(), SEEDS, entries, score.WORK)
    verify(build)
    verify(previous)


def report(folder, tmp, score, table):
    pin = json.loads((folder / "native.json").read_text())
    require(pin["sources"] == {p.name: digest(p) for p in SOURCES}, "different sources")
    distinct(pin)
    score.PEERS, score.SEEDS = PEERS, SEEDS
    score.METHODS = ("cob", "base", *PEERS)
    score.ROUNDS = len(score.METHODS)
    (tmp / "native.txt").write_bytes(PUBLIC.read_bytes())
    return unit.summarize("native", folder, score, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    require(bool(args.build) == bool(args.previous), "specify both builds to measure")
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        module = unit.reader(directory)
        if args.build:
            collect(args.folder, directory, module, args.build.resolve(), args.previous.resolve())
        report(args.folder, directory, module, args.table)
