#!/usr/bin/env python3
"""Draw new sizes from a frozen revision for two independent comparisons."""
import argparse
import json
from pathlib import Path
import re
from statistics import geometric_mean

import balanced
from geometry import pick
from pairs import COB, RIVALS, digest, manifest, require, verify

HERE = Path(__file__).resolve().parent
PREVIOUS = "6617064da58119882390895bbe41b74d61c7014a"
SEEDS = (13271, 28468, 35101, 47860)
WORK = dict(boundary=1_000_000_000, rectangles=1_000_000_000,
            slim=64_000_000, short=64_000_000)
FOCUS = dict(column=8_000_000, narrow=8_000_000, long_dots=4_000_000, wide=800_000_000)
SELECTED = {name: RIVALS[name] for name in ("maxmul", "openblas", "apple", "vdsp")}


def draws(name, revision):
    """The generator never reads shape lists, measured times or winners."""
    require(re.fullmatch(r"[a-f0-9]{40}", revision), "expected a full source revision")
    draw = pick(name, "sgemm-sizes/" + revision)
    seen = set()
    rows = []
    for i in range(64 if name in FOCUS else 32):
        while True:
            if name == "boundary":
                # Split evenly between exact squares and nearby rectangles.
                s = 64 * draw(4, 17)
                d = s + draw(-15, 15)
                case = (d, d, d) if i % 2 == 0 else (d, s + draw(-15, 15), s + draw(-15, 15))
                label = "square" if i % 2 == 0 else "nearby"
            elif name == "rectangles":
                # Interchange tall and wide products. Half use complete panels.
                a, b = 16 * draw(3, 16), 64 * draw(8, 40)
                k = 64 * draw(8, 116)
                if i % 4 >= 2:
                    a, b, k = a - draw(1, 15), b - draw(1, 63), k - draw(1, 63)
                case = (a, b, k) if i % 2 == 0 else (b, a, k)
                label = "wide" if i % 2 == 0 else "tall"
            elif name == "slim":
                if i % 2:
                    case = (draw(64, 2304), 1 + (i // 2) % 4, draw(128, 8192))
                    label = "few_cols"
                else:
                    case = (1 + i // 2, draw(96, 5120), draw(128, 4096))
                    label = "few_rows"
            elif name == "short":
                case = (draw(8, 96), draw(4, 96), draw(1, 16) if i % 2 else draw(17, 128))
                label = "shallow" if i % 2 else "compact"
            elif name == "column":
                m = draw(1, 16) if i % 2 else draw(17, 512)
                case = (m, 1, draw(2049, 8192))
                label = "few_rows" if m <= 16 else "tall"
            elif name == "narrow":
                m = draw(1, 16) if i % 2 else draw(17, 128)
                case = (m, draw(2, 4), draw(128, 8192))
                label = "few_rows" if m <= 16 else "tall"
            elif name == "long_dots":
                # All sixteen output shapes, once in each depth range.
                lo, hi = ((8193, 12544), (12545, 16384),
                          (16385, 32768), (32769, 65536))[i // 16]
                case = (1 + (i // 4) % 4, 1 + i % 4, draw(lo, hi))
                label = f"to{hi}"
            elif name == "wide":
                width = 512 * draw(1, 4)
                if i % 2:
                    width += draw(1, 63) * (-1 if i % 4 == 1 else 1)
                case = (draw(17, 256), width, draw(193, 768))
                label = "partial" if i % 2 else "aligned"
            else:
                raise ValueError(f"unknown group {name}")
            if case not in seen:
                break
        seen.add(case)
        rows.append(" ".join(map(str, (label, *case))))
    return rows


def sources():
    files = [HERE / name for name in ("fresh.py", "geometry.py", "pairs.py", "balanced.py")]
    files += [balanced.RANK / name for name in ("bench.cpp", "score.py")]
    return {f.name: digest(f) for f in files}


def distinct(pin):
    require(f"cob {PREVIOUS}" in pin["earlier"], "wrong previous revision")
    current, = [line.split()[1] for line in pin["revisions"] if line.startswith("cob ")]
    require(re.fullmatch(r"[a-f0-9]{40}", current) and current != PREVIOUS, "need a new revision")
    a, b = pin["before"], pin["after"]
    require(all(re.fullmatch(r"[a-f0-9]{64}", s) for s in (a, b)) and a != b,
            "need different COB libraries")
    return current


def prepare(folder, build=None, previous=None):
    info = folder / "fresh.json"
    if build:
        revisions = (build / "revisions.txt").read_text().splitlines()
        before = (previous / "revisions.txt").read_text().splitlines()
        require(f"cob {PREVIOUS}" in before, "wrong previous build")
        require(digest(build / "bench") == digest(previous / "bench"), "different benchmarks")
        pin = dict(sources=sources(), new=manifest(build), previous=manifest(previous),
                   revisions=revisions, earlier=before, before=digest(previous / COB),
                   after=digest(build / COB))
        distinct(pin)
        folder.mkdir(exist_ok=True)
        if not info.exists():
            require(not any(folder.iterdir()), "unexpected files")
            info.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
        require(pin == json.loads(info.read_text()), "build changed")
    pin = json.loads(info.read_text())
    require(pin["sources"] == sources(), "different scoring source")
    return distinct(pin)


def run(folder, build, previous, panel, table, focus=False):
    work, peers, expected = (FOCUS, SELECTED, 256) if focus else (WORK, RIVALS, 128)
    require(panel is None or panel in work, "panel and comparison disagree")
    require(bool(build) == bool(previous), "provide both builds to measure")
    if build:
        build, previous = build.resolve(), previous.resolve()
        verify(build)
        verify(previous)
    revision = prepare(folder, build, previous)
    print("Drawing dimensions from", revision)
    all_cases = [tuple(row.split()[1:]) for name in work for row in draws(name, revision)]
    require(len(all_cases) == len(set(all_cases)) == expected, "repeated confirmation case")
    for name in [panel] if panel else work:
        cases = draws(name, revision)
        if build:
            entries = dict(cob=COB, base=str(previous / COB), **peers)
            balanced.measure(name, folder, build, cases, SEEDS, entries, work[name])
        methods = ("cob", "base", *peers)
        rows = balanced.replay(name, folder, cases, SEEDS, methods, work[name], table)
        for group in dict.fromkeys(r["family"] for r in rows):
            speeds = [r["speed"] for r in rows if r["family"] == group]
            print(group, f"{sum(x > 1 for x in speeds)}/{len(speeds)}",
                  f"{geometric_mean(speeds):.5f}")
    if build:
        verify(build)
        verify(previous)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--build", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--panel", choices=(*WORK, *FOCUS))
    cli.add_argument("--focus", action="store_true",
                     help="wide and narrow outputs against the four selected rivals")
    cli.add_argument("--table", action="store_true")
    args = cli.parse_args()
    run(args.folder, args.build, args.previous, args.panel, args.table, args.focus)
