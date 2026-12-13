"""Repeat the original balanced measurement with a named comparison field."""
import csv
import gzip
import importlib.util
import io
import os
import subprocess
from pathlib import Path
from statistics import geometric_mean
import tempfile

from pairs import require

RANK = Path(__file__).resolve().parents[1] / "apple-rank"


def measure(name, folder, primary, cases, seeds, entries, work, extra_env=None):
    methods = [f"{key}={value}" for key, value in entries.items()]
    count = len(entries)
    require(count >= 4 and count % 2 == 0, "use an even number of entries")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", ULMBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.update(extra_env or {})
    for seed in seeds:
        path = folder / f"{name}-{seed}.csv"
        packed = path.with_suffix(".csv.gz")
        if packed.exists():
            continue
        print(name, seed, len(cases), "shapes", count, "entries", flush=True)
        lines = cases if seed % 2 else cases[::-1]
        with path.open("xb") as out:
            command = ["./bench", "--rotate"] if name == "rotating" else ["./bench"]
            subprocess.run([*command, str(seed), str(count), str(work), *methods],
                           input=("\n".join(lines) + "\n").encode(), cwd=primary, env=env,
                           stdout=out, check=True)
        with packed.open("xb") as target:
            target.write(gzip.compress(path.read_bytes(), mtime=0))


def replay(name, folder, cases, seeds, methods, work, table, raw=None):
    # The original scorer reads an ordered text file and a directory of
    # compressed timings. Supply the expected shapes from the source tree.
    require(methods[:2] == ("cob", "base"), "both versions must be present")
    require(len(methods) % 2 == 0 and len(set(methods)) == len(methods), "invalid field")
    source = raw or name
    # Load a private copy so the primary field constants remain unchanged
    # if this module is used from another report or test.
    spec = importlib.util.spec_from_file_location("private_score", RANK / "score.py")
    score = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(score)
    score.METHODS, score.PEERS = methods, methods[2:]
    score.SEEDS, score.ROUNDS, score.WORK = seeds, len(methods), work
    with tempfile.TemporaryDirectory() as tmp:
        score.HERE = Path(tmp)
        (score.HERE / f"{source}.txt").write_text("\n".join(cases) + "\n")
        if (folder / "protocol.sha256").exists():
            for script in ("score.py", "run.sh", "bench.cpp"):
                (score.HERE / script).write_bytes((RANK / script).read_bytes())
        require(not (folder / "protocol").exists(), "unexpected local list override")
        data, errors, cpu, rms = score.load(source, folder)
    rows = []
    for case, values in data.items():
        row = dict(zip(("family", "m", "n", "k"), case))
        row.update(score.metrics(values))
        row.update({f"speed_{s}": score.metrics(values, s)["speed"] for s in seeds})
        rows.append(row)
    print("       panel    N   speed  win  >5%  <-5%  worst   total    old   won")
    score.summary(name, rows)
    for method in methods:
        ratios = [r.get(method, 1.) for r in rows]
        print(f"{method:>12} {geometric_mean(ratios):.5f}  {sum(x>1 for x in ratios):3d} leads "
              f"max abs {errors[method]:.8f} RMS {rms[method]:.8f} CPU/caller {cpu[method]:.6f}")
    if table:
        stream = io.StringIO()
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.9g}" if isinstance(v, float) else v for k, v in row.items()})
        (folder / f"{name}.csv").write_text(stream.getvalue())
    return rows
