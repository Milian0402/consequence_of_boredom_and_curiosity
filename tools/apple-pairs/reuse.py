#!/usr/bin/env python3
"""Measure packed AB, packed B and ordinary calls separately against a prior revision."""
import argparse
import csv
import gzip
import importlib.util
import io
import json
import os
from pathlib import Path
import random
from statistics import geometric_mean, mean, median, stdev
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RANK = ROOT / "tools/apple-rank"
sys.path.insert(0, str(RANK))
from sensitivity import interval, sign_test
sys.path.insert(0, str(ROOT / "tools/apple-pairs"))
from pairs import digest, require
from unit import modified


SEEDS = (16391, 22052, 31463, 43216)
ROUNDS = 24
WORK = 2_000_000_000
MODES = ("ab", "b", "one")
INC = HERE / "reuse.inc"


def compile_runner(tmp, mode):
    if mode == "one":
        src = (RANK / "bench.cpp").read_text()
    else:
        func = f"cob_sgemm_rowmajor_packed_{mode}"
        left = "&saved.pa" if mode == "ab" else "mat.a.data, k"
        src = modified(
            "bench.cpp",
            ('using Gemm = void (*)(int, int, int, const float *, int, const float *, int, float *, int);',
             '#include "cob_gemm.h"\nusing Gemm = decltype(&' + func + ');'),
            ('"cob_sgemm_rowmajor"', f'"{func}"'),
            ("struct Product {", INC.read_text() + "\nstruct Product {"),
            ("auto call = [&](Gemm", 'if (rotating) fail("unexpected rotation");\n'
             '    Packed saved;\n    auto call = [&](Gemm'),
            ("f(m, n, k, mat.a.data, k, mat.b.data, n, mat.c.data, n);",
             f"f(m, n, k, {left}, &saved.pb, mat.c.data, n);"),
            ("std::vector<double> ad(", "saved.prepare(m, n, k, a.data, b.data);\n"
             "        std::vector<double> ad("),
            ("            a.check();", "            saved.check();\n            a.check();"),
            ("        mat->a.check();", "        saved.check();\n        mat->a.check();"))
    (tmp / "bench.cpp").write_text(src)
    subprocess.run(["c++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-D_DARWIN_C_SOURCE", f"-DPACK_BOTH={int(mode == 'ab')}",
                    "-I", ROOT / "include", "-framework", "Accelerate", "bench.cpp", "-o", mode],
                   cwd=tmp, check=True)


def measure(tmp, folder, modes, cases, before, after):
    env = dict(os.environ, COB_PACK_PROVIDER=str(before), VECLIB_MAXIMUM_THREADS="1")
    for mode in modes:
        compile_runner(tmp, mode)
        for seed in SEEDS:
            packed = folder / f"{mode}-{seed}.csv.gz"
            if packed.exists():
                continue
            print(mode, seed, len(cases), "shapes", flush=True)
            data = "\n".join(cases if seed % 2 else cases[::-1]) + "\n"
            path = folder / f"{mode}-{seed}.csv"
            with path.open("xb") as out:
                subprocess.run([tmp / mode, str(seed), str(ROUNDS), str(WORK), f"cob={after}",
                                f"base={before}"], input=data.encode(), env=env, stdout=out, check=True)
            with packed.open("xb") as out:
                out.write(gzip.compress(path.read_bytes(), mtime=0))


def score_mode(tmp, folder, mode, cases):
    spec = importlib.util.spec_from_file_location("paired_score", RANK / "score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    score.HERE = tmp
    score.METHODS = ("cob", "base")
    score.SEEDS, score.ROUNDS, score.WORK = SEEDS, ROUNDS, WORK
    (tmp / f"{mode}.txt").write_text("\n".join(cases) + "\n")
    data, errors, cpu, rms = score.load(mode, folder)
    rng = random.Random(1999)
    rows = []
    for case, values in data.items():
        before, after = values["base"], values["cob"]
        ratios = [before[s, r] / after[s, r] for s in SEEDS for r in range(ROUNDS)]
        half = len(ratios) // 2
        ci = interval(ratios, median, rng)
        row = dict(zip(("family", "m", "n", "k"), case))
        rows.append(dict(row, base_us=median(before.values()), cob_us=median(after.values()),
                         ratio=median(ratios), first=median(ratios[:half]), last=median(ratios[half:]),
                         lo=ci[0], hi=ci[1], sign_p=sign_test(ratios),
                         cv=stdev(ratios) / mean(ratios)))
    for group in ["all", *dict.fromkeys(r["family"] for r in rows)]:
        results = [r for r in rows if group == "all" or group == r["family"]]
        ratios = [r["ratio"] for r in results]
        print(f"{mode:4} {group:12} {sum(v>1 for v in ratios):3d}/{len(ratios):3d}"
              f" {geometric_mean(ratios):.5f}  >5% {sum(v>1.05 for v in ratios):3d}"
              f"  <-5% {sum(v<.95 for v in ratios):3d}  worst {min(ratios):.5f}")
    print(f"max abs {errors}, max RMS {rms}, process / thread {cpu}")
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def sources():
    files = (Path(__file__), INC, RANK / "bench.cpp", RANK / "score.py", RANK / "sensitivity.py",
             ROOT / "tools/apple-pairs/pairs.py", ROOT / "tools/apple-pairs/unit.py",
             ROOT / "include/cob_gemm.h")
    return {f.name: digest(f) for f in files}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--before", type=Path)
    cli.add_argument("--after", type=Path)
    cli.add_argument("--list", type=Path, help="ordinary panel.txt in family M N K format")
    cli.add_argument("--mode", choices=MODES)
    cli.add_argument("--table", action="store_true")
    args = cli.parse_args()
    folder = args.folder
    header = folder / "reuse.json"
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        if args.before or args.after or args.list:
            require(args.before and args.after and args.list, "supply both libraries and the list")
            a, b = args.before.resolve(), args.after.resolve()
            cases = args.list.read_text().splitlines()
            modes = [args.mode] if args.mode else list(MODES)
            pin = dict(sources=sources(), before=digest(a), after=digest(b), cases=cases, modes=modes)
            require(pin["before"] != pin["after"], "need different COB libraries")
            if not folder.exists():
                folder.mkdir()
                header.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
            require(pin == json.loads(header.read_text()), "different comparison")
            measure(tmp, folder, modes, cases, a, b)
            require(digest(a) == pin["before"] and digest(b) == pin["after"], "libraries changed")
        pin = json.loads(header.read_text())
        require(pin["before"] != pin["after"], "need different COB libraries")
        require(pin["sources"] == sources(), "comparison sources changed")
        require(pin["modes"] and set(pin["modes"]) <= set(MODES), "unknown modes")
        require(not args.mode or args.mode in pin["modes"], "requested mode was never run")
        for mode in pin["modes"]:
            if args.mode and args.mode != mode:
                continue
            text = score_mode(tmp, folder, mode, pin["cases"])
            path = folder / f"{mode}.csv"
            if args.table:
                path.write_text(text)
            else:
                require(text == path.read_text(), f"wrong {mode} table")
