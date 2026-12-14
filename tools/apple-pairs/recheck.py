#!/usr/bin/env python3
"""Compare the follow-up build with the initial Apple ranking and selected rivals."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean

import balanced
import controls
from geometry import PANELS, generate
from pairs import COB, RIVALS, digest, manifest, require, verify

FIRST = "8dd7d095aba8e04664c9fd8759e6e0b525a4211d"
SEEDS = (39019, 40528, 48907, 51732)
WORK = dict(tiny=32_000_000, thin=100_000_000, long=10**9, medium=10**9)
HERE = Path(__file__).resolve().parent


def setup(name):
    if name in controls.CONTROLS:
        return controls.setup(name)
    cases = [row.strip() for row in generate(name)]
    methods = ("cob", "base", "maxmul", "openblas")
    if name not in ("fringe", "blocks"):
        methods += ("mp", "apple", "fixed", "cached" if name == "tiny" else "eigen")
    return cases, methods, WORK.get(name, 4_000_000_000)


def common():
    # Keep the three overlaps in the design. Show the score without them too.
    return {tuple(row.split()[1:]) for panel in balanced.RANK.glob("*.txt")
            for row in panel.read_text().splitlines()}


def sources():
    files = [HERE / p for p in ("recheck.py", "geometry.py", "balanced.py", "pairs.py", "controls.py")]
    files += [balanced.RANK / name for name in ("bench.cpp", "score.py")]
    files += list(balanced.RANK.glob("*.txt"))
    return {p.name: digest(p) for p in files}


def prepare(folder, build, earlier):
    file = folder / "comparison.json"
    if build:
        if not folder.exists():
            folder.mkdir()
        original = (earlier / "revisions.txt").read_text().splitlines()
        require(f"cob {FIRST}" in original, "use the initial measured revision")
        require(digest(build / "bench") == digest(earlier / "bench"), "different executables")
        current = (build / "revisions.txt").read_text().splitlines()
        pin = dict(sources=sources(), new=manifest(build), previous=manifest(earlier),
                   revisions=current, earlier=original)
        if not file.exists():
            require(not any(folder.iterdir()), "unexpected files")
            file.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
        require(json.loads(file.read_text()) == pin, "build or runner changed")
    require(json.loads(file.read_text())["sources"] == sources(), "different scoring source")


def compare(name, folder, build, earlier, table):
    cases, methods, work = setup(name)
    if build:
        entries = {"cob": COB, "base": str(earlier / COB)}
        entries.update((key, RIVALS[key]) for key in methods[2:])
        balanced.measure(name, folder, build, cases, SEEDS, entries, work)
    rows = balanced.replay(name, folder, cases, SEEDS, methods, work, table)
    previous = common()
    fresh = [r for r in rows if (r["m"], r["n"], r["k"]) not in previous]
    if fresh and len(fresh) < len(rows):
        for key in ("speed", "base"):
            ratios = [r[key] for r in fresh]
            print(f"{key} excluding overlap {geometric_mean(ratios):.5f}  "
                  f"{sum(x > 1 for x in ratios)}/{len(ratios)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path)
    parser.add_argument("--earlier", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--panel", choices=(*PANELS, *controls.CONTROLS))
    choice.add_argument("--controls", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    require(bool(args.build) == bool(args.earlier), "provide both builds to measure")
    if args.build:
        args.build = args.build.resolve()
        args.earlier = args.earlier.resolve()
        verify(args.build)
        verify(args.earlier)
    prepare(args.folder, args.build, args.earlier)
    selected = controls.CONTROLS if args.controls else PANELS
    for panel in [args.panel] if args.panel else selected:
        compare(panel, args.folder, args.build, args.earlier, args.table)
    if args.build:
        verify(args.build)
        verify(args.earlier)
