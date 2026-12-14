#!/usr/bin/env python3
"""Compare the paired speed ratios in the four verified Apple result folders."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import geometric_mean

import extra


PRIMARY = "maxmul mp apple eigen fixed elastic openblas ulm blis brew xsmm cached mpcol vdsp"
GENERAL = "maxmul openblas mt paper electric epack rust mp"
PUBLIC = GENERAL + " kirby tiles tdirect apple"
VARIANTS = "maxmul openblas apple v92 hpc hdirect"
LEGACY = "apple blasfeo mm coral rustgemm tract"
KEY = ("family", "m", "n", "k")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sources(root):
    # The four panels time exactly the same COB and primary libraries.
    build = {f: hashlib.sha256((root / "next" / f).read_bytes()).hexdigest()
             for f in ("binaries.sha256", "protocol.sha256", "revisions.txt")}
    for name in ("extra", "variants", "legacy"):
        data = json.loads((root / name / "sources.json").read_text())
        require(build == data["primary"]["build"], f"different build in {name}")
        require(data["variants"] == (name == "variants"), f"unexpected variant in {name}")


def check_table(path, rows):
    # Reconstruct the exact CSV using the same precision as both scorers.
    output = io.StringIO()
    writer = csv.DictWriter(output, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
    require(path.read_text() == output.getvalue(), f"summary differs from raw timings in {path}")


def check_measurements(root):
    # Reject stale tables even when their reported best method is consistent
    # with the rest of the table. Both scorers also check preflight eligibility.
    with contextlib.redirect_stdout(io.StringIO()):
        for name in ("public", "unseen", "edges"):
            cases = (extra.source(name) / f"{name}.txt").read_text().splitlines()
            rows = extra.balanced.replay(name, root / "next", cases, (2309, 4218, 6637, 8716),
                                         ("cob", "base", *PRIMARY.split()), 4_000_000_000, False)
            check_table(root / "next" / f"{name}.csv", rows)
            for folder in ("extra", "variants"):
                rows = extra.replay(name, root / folder, variants=folder == "variants")
                check_table(root / folder / f"{name}.csv", rows)
        check_table(root / "legacy/legacy.csv", extra.replay("legacy", root / "legacy"))


def load(path, peers, seeds):
    with path.open(newline="") as stream:
        table = csv.DictReader(stream)
        keys = [k for k in table.fieldnames if k.startswith("speed_")]
        require(keys == [f"speed_{s}" for s in seeds], f"wrong seed list in {path}")
        data = {}
        for row in table:
            shape = tuple(row[k] for k in KEY)
            require(shape not in data, f"duplicate {shape} in {path}")
            vs = {p: float(row[p]) for p in peers.split()}
            base = float(row["base_speed"])
            worst = min(float(row[k]) for k in keys)
            require(all(0 < x < math.inf for x in (*vs.values(), base, worst)), path)
            require(min(vs.values()) == float(row["speed"]) == vs[row["best"]], path)
            data[shape] = vs, base, worst
    return data


def panel(root, name):
    public = name == "public"
    groups = {"next": PRIMARY, "extra": PUBLIC if public else GENERAL, "variants": VARIANTS}
    if public:
        groups["legacy"] = LEGACY
    tables = {}
    for folder, peers in groups.items():
        seeds = (2309, 4218, 6637, 8716) if folder == "next" else (4931, 7254, 12709, 17026)
        src = folder if folder == "legacy" else name
        tables[folder] = load(root / folder / f"{src}.csv", peers, seeds)
        require(tables[folder].keys() == tables["next"].keys(), f"unmatched sizes in {folder}")
    require(len(tables["next"]) == (20 if name == "edges" else 35), name)
    for shape in tables["next"]:
        unique, all_runs, old, worst = {}, {}, [], []
        for folder, table in tables.items():
            vs, base, seed = table[shape]
            old.append(base)
            worst.append(seed)
            for peer, ratio in vs.items():
                # Keep the original result for a recurring primary competitor.
                # Independently ask if any complete repeat changes the outcome.
                unique.setdefault(peer, ratio)
                all_runs[folder, peer] = ratio
        require(len(unique) == (30 if public else 22), "field size")
        best = min(unique, key=unique.get)
        pick = min(all_runs, key=all_runs.get)
        yield dict(panel=name, **dict(zip(KEY, shape)), rivals=len(unique), best=best,
                   speed=unique[best], repeat_folder=pick[0], repeat_best=pick[1],
                   repeat_speed=all_runs[pick], base_repeat_speed=min(old),
                   worst_seed=min(worst), **unique)


def summary(name, rows):
    print(f"{name:>10} {len(rows):3d}", end="")
    for key in ("speed", "repeat_speed", "base_repeat_speed", "worst_seed"):
        scores = [row[key] for row in rows]
        print(f"   {sum(v > 1 for v in scores):2d} {geometric_mean(scores):.5f}", end="")
    print()


def report(root):
    sources(root)
    check_measurements(root)
    rows = []
    print("               one per rival    all repeats   old repeats   worst seed")
    for p in ("public", "unseen", "edges"):
        results = list(panel(root, p))
        summary(p, results)
        rows.extend(results)
    require(len({(r["m"], r["n"], r["k"]) for r in rows}) == 90, "repeated sizes")
    summary("all", rows)
    # The public field is a superset. Missing ratios in other panels stay blank.
    stream = io.StringIO()
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in r.items()})
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--table", type=Path, help="write the combined CSV")
    args = parser.parse_args()
    text = report(args.archive)
    if args.table:
        args.table.write_text(text)
    else:
        require((args.archive / "field.csv").read_text() == text, "field.csv differs")
