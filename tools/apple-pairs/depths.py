#!/usr/bin/env python3
"""Measure the six untransposed DeepBench server sizes beyond the usual K limit."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

import balanced
from pairs import COB, RIVALS as ALL_RIVALS, digest, manifest, require, verify
from recheck import FIRST, SEEDS
import unit

# Both LIBXSMM adapters generate the same specialized code. The first
# 1024 x 4 x 500000 preflight did not finish in five minutes.
RIVALS = {key: path for key, path in ALL_RIVALS.items() if key not in ("xsmm", "cached")}
CASES = [f"depths {m} {n} 500000" for n in (1, 2, 4) for m in (512, 1024)]
WORK = 100_000_000
SOURCES = (*unit.SOURCES, Path(__file__), Path(__file__).with_name("recheck.py"))


def driver():
    # Keep the original bounds everywhere else. A single full A can
    # occupy almost 2 GiB and reference operands use twice as much.
    return unit.modified("bench.cpp",
                         ("std::max({m, n, k}) > 65536",
                          "(std::max({m, n, k}) > 65536 && "
                          "!(k == 500000 && (m == 512 || m == 1024) && "
                          "(n == 1 || n == 2 || n == 4)))"),
                         ("method.error > 0.002", "!std::isfinite(method.error)"))


def compile_driver(tmp):
    (tmp / "bench.cpp").write_text(driver())
    subprocess.run(["c++", "-O3", "-std=c++20", "-D_DARWIN_C_SOURCE", "-Wall", "-Wextra",
                    "-Wl,-stack_size,0x20000000", "-framework", "Accelerate", "bench.cpp",
                    "-o", "bench"], cwd=tmp, check=True)


def collect(folder, tmp, build, earlier):
    verify(build)
    verify(earlier)
    previous = (earlier / "revisions.txt").read_text().splitlines()
    require(f"cob {FIRST}" in previous, "use the initial measured revision")
    compile_driver(tmp)
    pin = dict(sources={p.name: digest(p) for p in SOURCES}, new=manifest(build),
               previous=manifest(earlier), earlier=previous,
               revisions=(build / "revisions.txt").read_text().splitlines(),
               executable=digest(tmp / "bench"), source=digest(tmp / "bench.cpp"))
    file = folder / "depths.json"
    if not folder.exists():
        folder.mkdir()
        file.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    require(pin == json.loads(file.read_text()), "runner or build changed")
    entries = dict(cob=str(build / COB), base=str(earlier / COB))
    entries.update((key, str(build / path)) for key, path in RIVALS.items())
    balanced.measure("depths", folder, tmp, CASES, SEEDS, entries, WORK)
    verify(build)
    verify(earlier)


def report(folder, tmp, table):
    pin = json.loads((folder / "depths.json").read_text())
    require(pin["sources"] == {p.name: digest(p) for p in SOURCES}, "different sources")
    # Keep speeds of inaccurate products separate. The same 0.002 maximum
    # absolute error as the main study determines eligibility across all seeds.
    path = tmp / "score.py"
    path.write_text(unit.modified("score.py", ("0 <= error <= .002", "0 <= error < math.inf")))
    spec = importlib.util.spec_from_file_location("depth_score", path)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    score.METHODS, score.PEERS = ("cob", "base", *RIVALS), tuple(RIVALS)
    score.SEEDS, score.ROUNDS, score.WORK = SEEDS, len(score.METHODS), WORK
    (tmp / "depths.txt").write_text("\n".join(CASES) + "\n")
    return unit.summarize("depths", folder, score, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    require(bool(args.build) == bool(args.earlier), "specify both builds to measure")
    with tempfile.TemporaryDirectory() as work:
        if args.build:
            collect(args.folder, Path(work), args.build.resolve(), args.earlier.resolve())
        report(args.folder, Path(work), args.table)
