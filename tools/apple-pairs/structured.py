#!/usr/bin/env python3
"""Measure the cost of data-dependent paths and independent strides."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile

import balanced
from pairs import COB, RIVALS, digest, manifest, require, verify
from recheck import FIRST
import unit

ROOT = Path(__file__).resolve().parent
SOURCES = (Path(__file__), ROOT / "structured.inc", ROOT / "syrk.c", ROOT / "recheck.py",
           *unit.SOURCES)
SEEDS = (11981, 20682, 31723, 46954)
WORK = 2_000_000_000
GRAM = ("gram", "positivegram")
PANELS = ("signed", "strided", "half", "padded", "positive", "relu", "binary", "q6",
          "q7", "offgrid", "almost", *GRAM)
GENERAL = ((256, 256, 256), (512, 512, 512), (1024, 1024, 1024), (2048, 2048, 2048),
           (4096, 4096, 4096), (64, 2112, 7168), (128, 512, 16384), (1024, 4096, 1024),
           (11008, 256, 4096), (145, 419, 1223), (65, 487, 12347), (3072, 1, 1024))
SQUARE = ((256, 256), (511, 511), (1024, 1024), (2048, 2048), (4096, 4096),
          (256, 8192), (1024, 4096), (1024, 16384), (2048, 512), (2048, 8192))


def shapes(panel):
    triples = ((m, m, k) for m, k in SQUARE) if panel in GRAM + ("almost",) else GENERAL
    return [f"{panel} {m} {n} {k}" for m, n, k in triples]


def methods(panel):
    rivals = ("apple", "openblas", "blis", "ulm", "fixed") if panel == "strided" else (
        "apple", "openblas", "mp", "maxmul", "eigen")
    if panel in GRAM:
        rivals += ("ssyrk", "dsyrk")
    return ("cob", "base", "initial", *rivals)


def compile_driver(tmp):
    # Reuse the primary library loader, guards, thread settings, command
    # line and CSV header. Swap only the per-shape generation and timing.
    source = (balanced.RANK / "bench.cpp").read_text()
    prefix, _, body = source.partition("struct Product {")
    _, main, suffix = body.partition("int main(")
    require(prefix and main, "unexpected driver")
    (tmp / "bench.cpp").write_text(prefix + (ROOT / "structured.inc").read_text() + main + suffix)
    (tmp / "syrk.c").write_bytes((ROOT / "syrk.c").read_bytes())
    common = ["-O3", "-Wall", "-Wextra", "-D_DARWIN_C_SOURCE", "-framework", "Accelerate"]
    subprocess.run(["c++", "-std=c++20", *common, "bench.cpp", "-o", "bench"], cwd=tmp, check=True)
    subprocess.run(["cc", "-std=c11", *common, "-dynamiclib", "syrk.c", "-o", "syrk.dylib"],
                   cwd=tmp, check=True)


def prepare(folder, build, earlier, tmp):
    fingerprint = {p.name: digest(p) for p in SOURCES}
    file = folder / "structured.json"
    if build:
        verify(build)
        verify(earlier)
        previous = (earlier / "revisions.txt").read_text().splitlines()
        require(f"cob {FIRST}" in previous, "use the initial measured revision")
        compile_driver(tmp)
        pin = dict(sources=fingerprint, new=manifest(build), previous=manifest(earlier),
                   revisions=(build / "revisions.txt").read_text().splitlines(), earlier=previous,
                   binaries={p: digest(tmp / p) for p in ("bench.cpp", "bench", "syrk.dylib")})
        if not folder.exists():
            folder.mkdir()
            file.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
        require(json.loads(file.read_text()) == pin, "runner or build changed")
    require(json.loads(file.read_text())["sources"] == fingerprint, "different source files")


def compare(panel, folder, tmp, build, earlier, table):
    names, cases = methods(panel), shapes(panel)
    if build:
        lib = dict(cob=str(build / COB), base=str(build / "base.dylib"), initial=str(earlier / COB),
                   ssyrk="./syrk.dylib:rank_ssyrk", dsyrk="./syrk.dylib:rank_dsyrk")
        lib.update((q, str(build / f)) for q, f in RIVALS.items())
        balanced.measure(panel, folder, tmp, cases, SEEDS, {q: lib[q] for q in names}, WORK)
    # Allow all finite results for collection and retain the original absolute
    # limit in unit.summarize. No claim is made for a failed measurement.
    path = tmp / "score.py"
    path.write_text(unit.modified("score.py", ("0 <= error <= .002", "0 <= error < math.inf")))
    spec = importlib.util.spec_from_file_location("structured_score", path)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    specialized = ("ssyrk", "dsyrk") if panel in GRAM else ()
    score.METHODS, score.PEERS = names, names[3:8]
    score.SEEDS, score.ROUNDS, score.WORK = SEEDS, len(names), WORK
    (tmp / f"{panel}.txt").write_text("\n".join(cases) + "\n")
    return unit.summarize(panel, folder, score, table, specialized)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--earlier", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--panel", choices=PANELS)
    args = parser.parse_args()
    require(bool(args.build) == bool(args.earlier), "specify both builds to measure")
    if args.build:
        args.build = args.build.resolve()
        args.earlier = args.earlier.resolve()
    with tempfile.TemporaryDirectory() as work:
        prepare(args.folder, args.build, args.earlier, Path(work))
        for name in [args.panel] if args.panel else PANELS:
            compare(name, args.folder, Path(work), args.build, args.earlier, args.table)
    if args.build:
        verify(args.build)
        verify(args.earlier)
