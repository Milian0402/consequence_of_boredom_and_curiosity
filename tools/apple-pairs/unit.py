#!/usr/bin/env python3
"""Double both operands of the 35 public cases without changing the primary run.

The original 0.002 absolute cutoff determines eligibility on each shape.
Keep measurements above it visible too. Collection stops at the equivalent
scale-adjusted error of 0.008, since doubling both operands quadruples C.
The raw times, RMS errors and maximum errors are never rescaled.
"""
import argparse
import csv
import gzip
import importlib.util
import json
from pathlib import Path
from statistics import geometric_mean
import subprocess
import tempfile

import balanced
from pairs import COB, PUBLIC, RIVALS, digest, manifest, require, verify

CUTOFF = .002
SOURCES = (Path(__file__), Path(balanced.__file__), Path(__file__).with_name("pairs.py"),
           PUBLIC, balanced.RANK / "bench.cpp", balanced.RANK / "score.py")


def modified(name, *edits):
    text = (balanced.RANK / name).read_text()
    for before, after in edits:
        require(text.count(before) == 1, f"{name} has changed")
        text = text.replace(before, after)
    return text


def reader(tmp):
    # Load a private copy. Leave the primary scorer and all checks of
    # shape, seed, order, batch size, JIT status and CPU usage untouched.
    path = tmp / "score.py"
    path.write_text(modified("score.py", ("0 <= error <= .002", "0 <= error <= .008")))
    spec = importlib.util.spec_from_file_location("unit_score", path)
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    (tmp / "unit.txt").write_bytes(PUBLIC.read_bytes())
    require(score.METHODS == ("cob", "base", *RIVALS), "different comparison field")
    return score


def run(folder, build, tmp, score):
    verify(build)
    source = tmp / "bench.cpp"
    source.write_text(modified("bench.cpp",
                               ("auto sample = [rotating]", "auto sample = []"),
                               ("return rotating ? 2 * v : v;", "return 2 * v;"),
                               ("method.error > 0.002", "method.error > 0.008")))
    subprocess.run(["c++", "-O3", "-std=c++20", "-D_DARWIN_C_SOURCE", "-Wall", "-Wextra",
                    "-Wl,-stack_size,0x20000000", "-framework", "Accelerate", "bench.cpp",
                    "-o", "bench"], cwd=tmp, check=True)
    pin = dict(sources={p.name: digest(p) for p in SOURCES}, build=manifest(build),
               executable=digest(tmp / "bench"), source=digest(source),
               revisions=(build / "revisions.txt").read_text().splitlines())
    folder.mkdir(exist_ok=True)
    file = folder / "unit.json"
    if not file.exists():
        require(not any(folder.iterdir()), "unexpected files")
        file.write_text(json.dumps(pin, indent=2, sort_keys=True) + "\n")
    require(pin == json.loads(file.read_text()), "runner or build changed")
    entries = dict(cob=COB, base="./base.dylib", **RIVALS)
    libraries = {name: str(build / entry) for name, entry in entries.items()}
    balanced.measure("unit", folder, tmp, PUBLIC.read_text().splitlines(), score.SEEDS,
                     libraries, score.WORK)
    verify(build)


def eligibility(folder, seeds, panel):
    maxima = {}
    for seed in seeds:
        with gzip.open(folder / f"{panel}-{seed}.csv.gz", "rt") as source:
            for row in csv.DictReader(source):
                case = tuple(row[x] for x in ("family", "m", "n", "k"))
                group = maxima.setdefault(case, {})
                name = row["name"]
                group[name] = max(group.get(name, 0), float(row["error"]))
    return maxima


def write_csv(path, rows, precision=9):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.{precision}g}" if isinstance(v, float) else v for k, v in row.items()})


def report(folder, score, table=False):
    pin = json.loads((folder / "unit.json").read_text())
    require(pin["sources"] == {p.name: digest(p) for p in SOURCES}, "different sources")
    return summarize("unit", folder, score, table)


def summarize(panel, folder, score, table, specialized=()):
    require(not (folder / "protocol").exists(), "unexpected shape override")
    require(not set(specialized).intersection(score.PEERS), "specialized control in ranking")
    data, errors, cpu, rms = score.load(panel, folder)
    maxima = eligibility(folder, score.SEEDS, panel)
    rows, checks = [], []
    for case, values in data.items():
        fields = dict(zip(("family", "m", "n", "k"), case))
        row = dict(fields, **score.metrics(values))
        eligible = {key for key, peak in maxima[case].items() if peak <= CUTOFF}
        admitted = [key for key in score.PEERS if key in eligible]
        best = min(admitted, key=row.get) if admitted else ""
        row.update(cob_pass=int("cob" in eligible), best_eligible=best,
                   eligible_speed=row[best] if best and "cob" in eligible else "",
                   failed=" ".join(key for key in score.METHODS if key not in eligible))
        if specialized:
            passing = [q for q in specialized if q in eligible]
            row["specialized_speed"] = min(row[q] for q in specialized)
            row["specialized_eligible"] = (min(row[q] for q in passing)
                                           if passing and "cob" in eligible else "")
        row.update({f"speed_{s}": score.metrics(values, s)["speed"] for s in score.SEEDS})
        rows.append(row)
        checks.append(dict(fields, **maxima[case]))
    print("All measured times, even for methods over the absolute cutoff")
    print("       panel    N   speed  win  >5%  <-5%  worst   total    old   won")
    score.summary(panel, rows)
    valid = [r["eligible_speed"] for r in rows if r["eligible_speed"] != ""]
    print(f"At {CUTOFF} absolute error, {sum(r['cob_pass'] for r in rows)}/{len(rows)} COB passes")
    if valid:
        print(f"{sum(x > 1 for x in valid)}/{len(valid)} leads with a passing rival, "
              f"{geometric_mean(valid):.5f} on that subset")
    if specialized:
        for key in ("specialized_speed", "specialized_eligible"):
            ratios = [r[key] for r in rows if r[key] != ""]
            if ratios:
                print(f"{key} {sum(v > 1 for v in ratios)}/{len(ratios)} leads, "
                      f"{geometric_mean(ratios):.5f}")
    for name in score.METHODS:
        count = sum(x[name] <= CUTOFF for x in checks)
        print(f"{name:>12} {count}/{len(rows)} pass, max {errors[name]:.9g}  "
              f"RMS {rms[name]:.9g}  CPU/caller {cpu[name]:.6f}")
    if table:
        write_csv(folder / f"{panel}.csv", rows)
        name = "errors.csv" if panel == "unit" else f"{panel}-errors.csv"
        write_csv(folder / name, checks, precision=17)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--build", type=Path, help="if omitted, replay the archived timings")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        module = reader(Path(work))
        if args.build:
            run(args.folder, args.build.resolve(), Path(work), module)
        report(args.folder, module, args.table)
