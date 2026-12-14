#!/usr/bin/env python3
"""Regenerate the product checks or recount their saved CSV output.

Run from the measured revision. See the accompanying README for the
three comparison libraries, environment and exact commands. The raw
files are kept locally, with their SHA-256 digests in the summary.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


OLD = {"base": "a13b6bb", "before": "368b294"}
WINDOWS = {"blocks": 6426, "islands": 9660, "skinny": 7392, "partial": 13320}
TRANSITIONS = {"tails": 26624, "linked": 35280, "ties": 10800, "staggered": 30500}
INDEPENDENT = {277841: 4608, 34088791: 18432, 7015293: 36864, 3159497: 24576, 482513: 12288}
SCALED = {122371: 262144, 317977: 262144}
HERE = Path(__file__).resolve().parent
LIMIT = .002
REVISIONS = {
    "cob": "29b200aaa39eb1d129c4ea12503de474bd0fd086",
    "a13b6bb": "a13b6bb50545aa37afce30c903b111c7d2b24d71",
    "6617064": "6617064da58119882390895bbe41b74d61c7014a",
    "368b294": "368b294bb0f34f65c7745ad75434c03fbe0803d7",
}
# This particular intermediate control was built directly from a Git archive.
# Re-linking its two rebuilt objects with the same install name matched byte for byte.
INTERMEDIATE = "0095a787ae05a656e44b8ce58ad8daf699b5c2c5c6ce993d4a5fc7e4fe77124a"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identify(build, earlier, intermediate):
    """Check all four libraries against their revision and build manifests."""
    files = {"cob": build / "cob.dylib", "a13b6bb": build / "base.dylib",
             "6617064": earlier, "368b294": intermediate}
    records = {}
    for key, path in files.items():
        revision = REVISIONS[key]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if key != "368b294" or digest != INTERMEDIATE:
            label = "base" if key == "a13b6bb" else "cob"
            require(path.name == label + ".dylib", path)
            commits = (path.parent / "revisions.txt").read_text().splitlines()
            hashes = (path.parent / "binaries.sha256").read_text().splitlines()
            require([s for s in commits if s.startswith(label + " ")] == [f"{label} {revision}"],
                    f"{path} expected revision {revision}")
            require(f"{digest}  ./{path.name}" in hashes, f"unverified library {path}")
        records[key] = {"revision": revision, "sha256": digest}
    return records


def jobs(args):
    """Specify the suites, counts and identity of the comparison builds."""
    for name, count in (("rounding", 775), ("patterns", 70646), ("dense", 980),
                        ("correlated", 18216), ("outliers", 57122), ("cancellation", 179068)):
        labels = ("base", "cob") if name in ("rounding", "patterns") else ("cob",)
        yield name, count, labels, name, []
    for name, count in WINDOWS.items():
        yield name, count, ("before", "cob"), "windows", [
            "--suite", name, "--before", args.earlier]
    for name, count in TRANSITIONS.items():
        yield name, count, ("before", "cob"), "transitions", [
            "--suite", name, "--before", args.intermediate]
    for suite, seeds in (("scaled", SCALED), ("independent", INDEPENDENT)):
        for seed, count in seeds.items():
            options = ["--suite", suite, "--seed", str(seed), "--count", str(count)]
            compare = suite == "scaled" or seed == 277841
            if compare:
                options += ["--before", args.intermediate]
            labels = ("before", "cob") if compare else ("cob",)
            yield f"{suite}-{seed}", count, labels, "transitions", options
    yield "stress", 95, ("base", "cob"), "stress", []
    yield "depths", 6, ("base", "cob"), "stress", ["--server-depths"]


def summarize(path, name, count, labels, libraries):
    """Check all counts and recompute each failure flag for every method."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    whole = name not in ("cancellation", *WINDOWS) and not name.startswith("independent-")
    stats = {q: dict(products=0, outputs=0, references=0, failures=0, max_error=-1.)
             for q in labels}
    with path.open(newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            q = row["name"]
            require(q == labels[i % len(labels)], f"{name} method order at {i}")
            state = stats[q]
            m, n, k = (int(row[d]) for d in "mnk")
            case = row.get("test", row.get("inputs"))
            if row.get("suite"):
                case = row["suite"] + "/" + case
            if i % len(labels) == 0:
                identity = (case, m, n, k)
            require((case, m, n, k) == identity and min(m, n, k) > 0, f"{name} case at {i}")
            error = float(row["max_error"])
            require(math.isfinite(error) and error >= 0., f"{name} error at {i}")
            if "cells" in row:
                require(int(row["cells"]) == m * n and 0 <= int(row["failed"]) <= m * n,
                        f"{name} cell count at {i}")
                passed = int(row["failed"]) == 0
            else:
                passed = row["passed"] == "1"
                require(row["passed"] in ("0", "1"), f"{name} invalid flag")
            require(passed == (error <= LIMIT), f"{name} flag at {i}")
            if "gram" in row:
                require(row["gram"] in ("0", "1"), "invalid Gram flag")
            points = 4 if row.get("gram") == "1" else 1
            state["products"] += 1
            state["outputs"] += m * n
            state["references"] += m * n if whole else points
            state["failures"] += int(not passed)
            if error > state["max_error"]:
                state.update(max_error=error, m=m, n=n, k=k, case=case)
    for q, state in stats.items():
        require(state["products"] == count, f"wrong count for {name} {q}")
        label = "6617064" if q == "before" and name in WINDOWS else OLD.get(q, q)
        yield dict(suite=name, build=label, coverage="all" if whole else "selected",
                   **state, sha256=digest, library_sha256=libraries[label]['sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory for the raw CSV files")
    parser.add_argument("--build", type=Path, help="generate CSV files with this comparison build")
    parser.add_argument("--earlier", type=Path, help="6617064 shared library")
    parser.add_argument("--intermediate", type=Path, help="368b294 shared library")
    parser.add_argument("--table", type=Path, help="write the summary to a new file")
    args = parser.parse_args()
    metadata = args.folder / "libraries.json"
    if args.build:
        if not (args.earlier and args.intermediate):
            parser.error("generating raw files requires --earlier and --intermediate")
        inputs = identify(args.build, args.earlier, args.intermediate)
        args.folder.mkdir(parents=True)
        metadata.write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
        for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "ULMBLAS_NUM_THREADS"):
            os.environ[key] = "1"
    libraries = json.loads(metadata.read_text())
    require({k: r["revision"] for k, r in libraries.items()} == REVISIONS, "different revisions")
    result = []
    for name, count, labels, script, options in jobs(args):
        path = args.folder / (name + ".csv")
        if args.build:
            package = "apple-rank" if script == "stress" else "apple-pairs"
            driver = Path("tools") / package / (script + ".py")
            with path.open("x") as stream:
                subprocess.run([sys.executable, driver, args.build, *options],
                               check=True, stdout=stream)
        result.extend(summarize(path, name, count, labels, libraries))
    if args.build:
        require(identify(args.build, args.earlier, args.intermediate) == libraries,
                "libraries changed during testing")
    if args.table:
        with args.table.open("x", newline="") as stream:
            out = csv.DictWriter(stream, fieldnames=result[0].keys(), lineterminator="\n")
            out.writeheader()
            out.writerows(result)
    else:
        with (HERE / "accuracy.csv").open(newline="") as stream:
            expected = list(csv.DictReader(stream))
        require(expected == [{k: str(v) for k, v in r.items()} for r in result],
                "different raw files or summary")
    current = [r for r in result if r["build"] == "cob"]
    for coverage in ("all", "selected"):
        rows = [r for r in current if r["coverage"] == coverage]
        print(coverage, *(f"{q}={sum(r[q] for r in rows)}"
                          for q in ("products", "outputs", "references", "failures")),
              f"max_error={max(r['max_error'] for r in rows):.10g}")
    return int(any(r["failures"] for r in current))


if __name__ == "__main__":
    sys.exit(main())
