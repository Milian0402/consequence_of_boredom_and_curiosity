#!/usr/bin/env python3
"""Verify the frozen accuracy summary and replay the per-product bank tests offline."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import accuracy
import banks
from accuracy import require

HERE = Path(__file__).resolve().parent


def read_manifest():
    recorded = {}
    for line in (HERE.parent / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        require(name not in recorded, f"duplicate checksum for {name}")
        recorded[name] = digest
    paths = ["accuracy.csv", "accuracy.py", "banks.py", "banks.csv.gz",
             "libraries.json", "bounds.txt", "tests.txt", "compact.txt", "fault.txt"]
    for folder in ("next", "../next", "rows/prior"):
        paths += [folder + "/" + f for f in ("binaries.sha256", "revisions.txt")]
    for relative in paths:
        path = (HERE / relative).resolve()
        name = path.relative_to(HERE.parent).as_posix()
        require(hashlib.sha256(path.read_bytes()).hexdigest() == recorded.get(name),
                f"{name} checksum mismatch")


def libraries():
    versions = json.loads((HERE / "libraries.json").read_text())
    require({k: r["revision"] for k, r in versions.items()} == accuracy.REVISIONS,
            "different library versions")
    for key, folder, label in (("cob", "next", "cob"), ("a13b6bb", "next", "base"),
                               ("6617064", "../next", "cob")):
        entry = versions[key]
        path = HERE / folder
        require(f"{label} {entry['revision']}" in (path / "revisions.txt").read_text().splitlines(),
                f"{key} revision")
        require(f"{entry['sha256']}  ./{label}.dylib" in
                (path / "binaries.sha256").read_text().splitlines(), f"{key} binary")
    require(versions["368b294"]["sha256"] == accuracy.INTERMEDIATE, "intermediate control")
    return versions


def summary(versions):
    with (HERE / "accuracy.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    by_key = {(r["suite"], r["build"]): r for r in rows}
    require(len(by_key) == len(rows), "duplicate summary row")
    # jobs() only needs the extra paths for regeneration, never for this replay.
    for suite, count, methods, _, _ in accuracy.jobs(argparse.Namespace(earlier=None, intermediate=None)):
        same_inputs = None
        for method in methods:
            name = accuracy.OLD.get(method, method)
            if method == "before" and suite in accuracy.WINDOWS:
                name = "6617064"
            row = by_key.pop((suite, name))
            require(row["library_sha256"] == versions[name]["sha256"], "library digest")
            require(len(bytes.fromhex(row["sha256"])) == 32, "raw file digest")
            pair = tuple(row[k] for k in ("coverage", "outputs", "references", "sha256"))
            require(same_inputs is None or pair == same_inputs, "unmatched tests")
            same_inputs = pair
            cells, refs = int(row["outputs"]), int(row["references"])
            require(count == int(row["products"]) <= refs <= cells, "case count")
            require(row["coverage"] == ("all" if refs == cells else "selected"), "coverage")
            peak, failures = float(row["max_error"]), int(row["failures"])
            require(0 <= peak < math.inf and 0 <= failures <= count, "invalid result")
            require((peak > accuracy.LIMIT) == bool(failures), "inconsistent result")
            require(name != "cob" or failures == 0, "accuracy failure")
    require(not by_key, "unexpected tests")
    for mode in ("all", "selected"):
        data = [r for r in rows if r["coverage"] == mode and r["build"] == "cob"]
        products = sum(int(r["products"]) for r in data)
        refs = sum(int(r["references"]) for r in data)
        maximum = max(float(r["max_error"]) for r in data)
        print(f"{mode}: {products:,} products, {refs:,} references, max error {maximum:.10g}")


if __name__ == "__main__":
    read_manifest()
    summary(libraries())
    banks.replay(HERE / "banks.csv.gz")
