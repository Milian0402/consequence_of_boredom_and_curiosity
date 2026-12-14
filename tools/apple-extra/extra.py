#!/usr/bin/env python3
"""Separate comparison with further Apple SME kernels using the original executable."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
sys.path.insert(0, str(TOOLS / "apple-pairs"))
import balanced
from pairs import COB, RIVALS, digest, manifest, require, verify

RUST = "mm coral rustgemm tract"
PLANS = "sw twosw d48 r336 r363 r633 r363633 r363363"
EXTRA = {
    "v92": "v92.dylib", "hpc": "hpc.dylib:packed", "hdirect": "hpc.dylib:direct",
    "blasfeo": "blasfeo.dylib:rank_vendor_sgemm",
    **{name: "rust.dylib:" + name for name in RUST.split()},
    **{name: "levels.dylib:" + name for name in PLANS.split()},
    "mt": "mt.dylib:mt", "paper": "mt.dylib:paper", "electric": "electric.dylib:direct",
    "epack": "electric.dylib:pack", "rust": "rust.dylib", "kirby": "kirby.dylib",
    "tiles": "tiles.dylib:packed", "tdirect": "tiles.dylib:direct", "march": "march.dylib",
    "exact": "first.dylib", "gdb": "second.dylib",
}
CONTROLS = dict(cob=COB, base="./base.dylib", **RIVALS)
SEEDS = (4931, 7254, 12709, 17026)
GENERAL = "cob base maxmul openblas mt paper electric epack rust mp"
ALIGNED = GENERAL + " kirby tiles tdirect apple"
VARIANTS = {p: ("cob base maxmul openblas apple v92 hpc hdirect", 4_000_000_000)
            for p in ("public", "unseen", "edges")}
GROUPS = {
    "public": (ALIGNED, 4_000_000_000),
    "squares": (ALIGNED + " march eigen", 1_000_000_000),
    "rows": ("cob base maxmul openblas mt mp apple electric epack rust exact gdb", 180_000_000),
    "unseen": (GENERAL, 4_000_000_000),
    "edges": (GENERAL, 4_000_000_000),
    "legacy": ("cob base apple blasfeo " + RUST, 4_000_000_000),
    "levels": ("cob base apple maxmul " + PLANS, 4_000_000_000),
}


def protocol():
    paths = [HERE / name for name in (
        "extra.py", "public.c", "public.cpp", "serial.h", "rust.rs", "build.sh", "rows.txt",
        "squares.txt", "levels.c", "levels.sh", "levels.txt", "variants.sh", "variants.cpp")]
    paths += [TOOLS / "apple-rank" / name for name in (
        "bench.cpp", "public.txt", "unseen.txt", "edges.txt", "score.py")]
    paths += [HERE / "legacy" / name for name in (
        "Cargo.lock", "Cargo.toml", "lib.rs", "initialize.c", "build.sh")]
    paths.append(TOOLS / "world-rank/blasfeo/adapter.c")
    paths.append(TOOLS / "world-rank/vendor.h")
    paths += [TOOLS / "apple-pairs" / f for f in ("pairs.py", "balanced.py")]
    return {str(p.relative_to(HERE) if HERE in p.parents else p.relative_to(TOOLS)):
            digest(p) for p in paths}


def method_list(panel, variants=False):
    methods, work = (VARIANTS if variants else GROUPS)[panel]
    names = tuple(methods.split())
    require(len(names) % 2 == 0 and len(set(names)) == len(names), "use even groups")
    return names, work


def source(panel):
    return HERE if panel in ("squares", "rows", "levels") else TOOLS / "apple-rank"


def verify_extra(directory):
    subprocess.run(["shasum", "-c", "extra.sha256"], cwd=directory, check=True,
                   stdout=subprocess.DEVNULL)


def run_panel(panel, folder, primary, extra, variants=False):
    names, work = method_list(panel, variants)
    script = folder / "sources.json"
    documents = ("extra.sha256", "revisions.txt")
    pinned = dict(protocol=protocol(), primary=manifest(primary), variants=variants,
                  other={f: digest(extra / f) for f in documents})
    if not folder.exists():
        folder.mkdir()
        script.write_text(json.dumps(pinned, sort_keys=True, indent=2) + "\n")
        for doc in documents:
            shutil.copyfile(extra / doc, folder / doc)
    require(json.loads(script.read_text()) == pinned, "comparison sources changed")
    entries = {q: str(extra / EXTRA[q]) if q in EXTRA else CONTROLS[q] for q in names}
    options = dict(FMM_PAD="1040", FMM_ZVA="1", FMM_F64PASS="0") if panel == "levels" else {}
    name = "public" if panel == "legacy" else panel
    cases = (source(panel) / f"{name}.txt").read_text().splitlines()
    balanced.measure(name, folder, primary, cases, SEEDS, entries, work, options)


def replay(panel, folder, table=False, variants=False):
    pin = json.loads((folder / "sources.json").read_text())
    require(protocol() == pin["protocol"], "wrong runner or timing files")
    for f, expected in pin["other"].items():
        require(digest(folder / f) == expected, f"changed {f}")
    require(variants == pin["variants"], "wrong field")
    names, work = method_list(panel, variants)
    name = "public" if panel == "legacy" else panel
    cases = (source(panel) / f"{name}.txt").read_text().splitlines()
    return balanced.replay(panel, folder, cases, SEEDS, names, work, table, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--extra", type=Path)
    parser.add_argument("--panel", choices=GROUPS)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--variants", action="store_true", help="use the three additional SME variants")
    args = parser.parse_args()
    require(bool(args.primary) == bool(args.extra), "provide both builds to measure")
    if args.primary:
        verify(args.primary.resolve())
        verify_extra(args.extra)
    if args.variants and args.panel and args.panel not in VARIANTS:
        parser.error("--variants covers public, unseen and edges")
    panels = list(VARIANTS) if args.variants else [p for p in GROUPS if p not in ("levels", "legacy")]
    if args.panel:
        panels = [args.panel]
    for panel in panels:
        if args.primary:
            run_panel(panel, args.folder, args.primary.resolve(), args.extra.resolve(), args.variants)
        replay(panel, args.folder, args.table, args.variants)
    if args.primary:
        verify(args.primary.resolve())
        verify_extra(args.extra)
