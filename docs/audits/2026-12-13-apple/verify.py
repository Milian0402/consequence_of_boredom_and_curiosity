#!/usr/bin/env python3
"""Independent offline replay of the archived timing and accuracy summaries."""
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
RIVALS = "maxmul mp apple eigen fixed elastic openblas ulm blis brew xsmm cached mpcol vdsp".split()
DEEP = [p for p in RIVALS if p not in ("xsmm", "cached")]
EXTRA_SEEDS = (39019, 40528, 48907, 51732)
PANELS = ("public", "unseen", "edges", "rotating", "large", "compact", "device", "server")
SEEDS = (2309, 4218, 6637, 8716)


def check(valid, message):
    if not valid:
        raise ValueError(message)


def digest():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name)


def same(observed, expected, label):
    check(math.isclose(float(observed), float(expected), rel_tol=1e-8), label)


def geo(values):
    return math.exp(math.fsum(map(math.log, values)) / len(values))


def key(row):
    return tuple(row[k] for k in ("family", "m", "n", "k"))


def read(name):
    source = ROOT / name
    opener = gzip.open if source.suffix == ".gz" else open
    with opener(source, "rt", newline="") as stream:
        yield from csv.DictReader(stream)


def timing(row, limit=.002):
    us, process, caller = (float(row[f]) for f in ("us", "process_us", "thread_us"))
    check(all(0 < x < math.inf for x in (us, process, caller)), "invalid time")
    check(0 <= float(row["rms"]) <= float(row["error"]) <= limit and
          math.isfinite(float(row["error"])), "invalid error")
    return us, process, caller


def panel(name, folder="rank", rivals=RIVALS, seeds=SEEDS, raw=None, auxiliary=()):
    # Reconstruct each pair by its seed and round number. Numbers in
    # the archived tables are used only for the subsequent comparison.
    labels = set(rivals + ["base", "cob"])
    if folder == "structured":
        labels.update(["initial", *auxiliary])
    limit = {"unit": .008, "structured": math.inf, "depths": math.inf}.get(folder, .002)
    errors = defaultdict(lambda: defaultdict(float))
    samples = defaultdict(lambda: defaultdict(dict))
    runs = {}
    preflight = {}
    totals = defaultdict(lambda: [0., 0.])
    maximum = defaultdict(float)
    for seed in seeds:
        for row in read(f"{folder}/{raw or name}-{seed}.csv.gz"):
            shape, method = key(row), row["name"]
            block = samples[shape][seed, int(row["round"])]
            check(int(row["seed"]) == seed and method not in block, "duplicate or wrong seed")
            check(int(row["position"]) == len(block), "out-of-order position")
            code = int(row["jit_bytes"])
            check(code > 0 if method in ("xsmm", "cached") else code == 0, "JIT metadata")
            copies, batch = int(row["copies"]), int(row["batch"])
            check(1 <= copies <= batch and batch % copies == 0, "batch size")
            check(runs.setdefault(shape, (copies, batch)) == (copies, batch), "changing batch")
            info = row["error"], row["rms"], code
            check(preflight.setdefault((seed, shape, method), info) == info, "changed preflight")
            block[method], process, caller = timing(row, limit)
            if limit != .002:
                errors[shape][method] = max(errors[shape][method], float(row["error"]))
            spent = totals[shape, method]
            spent[0] += process * int(row["batch"])
            spent[1] += caller * int(row["batch"])
            maximum[method] = max(maximum[method], float(row["error"]))
    for process, caller in totals.values():
        check(.98 < process / caller < 1.02, "CPU ratio")
    rows = list(read(f"{folder}/{name}.csv"))
    check(len(rows) == len(samples) and {key(r) for r in rows} == samples.keys(), name)
    if folder == "unit" or name == "legacy" or (folder != "rank" and name in PANELS[:3]):
        source = name if name in PANELS[:3] else "public"
        check(samples.keys() == {key(r) for r in read(f"rank/{source}.csv")}, "changed cases")
    wins, old, relative, total = [], [], [], []
    for row in rows:
        series = samples[key(row)]
        check(set(series) == {(s, i) for s in seeds for i in range(len(labels))}, "rounds")
        blocks = list(series.values())
        check(all(set(block) == labels for block in blocks), "incomplete block")
        raw = {q: median(t[q] for t in blocks) for q in labels}
        vs = {q: median(t[q] / t["cob"] for t in blocks) for q in labels}
        for q in labels:
            same(raw[q], row[q + "_us"], q)
            if q != "cob":
                same(vs[q], row[q], q)
        speed = min(vs[q] for q in rivals)
        base = min(median(t[q] / t["base"] for t in blocks) for q in rivals)
        same(speed, row["speed"], "speed")
        same(speed, vs[row["best"]], "leading rival")
        same(base, row["base_speed"], "baseline")
        for seed in seeds:
            group = [t for (s, _), t in series.items() if s == seed]
            # A complete cycle places every entry in every position and
            # every ordered pair of distinct entries consecutively once.
            orders = [tuple(t) for t in group]
            check(all(set(col) == labels for col in zip(*orders)), "position imbalance")
            adjacent = {(u, v) for order in orders for u, v in zip(order, order[1:])}
            check(len(adjacent) == len(labels) * (len(labels) - 1), "predecessor imbalance")
            rate = min(median(t[q] / t["cob"] for t in group) for q in rivals)
            same(rate, row[f"speed_{seed}"], "seed")
        wins.append(speed)
        old.append(base)
        relative.append(vs["base"])
        total.append((min(raw[q] for q in rivals), raw["cob"]))
    elapsed = sum(x for x, _ in total) / sum(y for _, y in total)
    print(f"{folder:8s} {name:9s} {sum(v > 1 for v in wins):2d}/{len(wins):2d}  {geo(wins):.5f}  "
          f"{geo(old):.5f}  {geo(relative):.5f}  {min(wins):.5f}  {elapsed:.5f}  "
          f"{maximum['cob']:.9f}")
    if errors:
        eligibility(folder, name, labels, rivals, errors, rows, auxiliary)
    return len(rows) * len(seeds) * len(labels)**2


def eligibility(folder, name, labels, rivals, measured, rows, auxiliary):
    table = "errors.csv" if name == "unit" else f"{name}-errors.csv"
    checks = list(read(f"{folder}/{table}"))
    check([key(r) for r in checks] == [key(r) for r in rows], "error order")
    passed = 0
    speeds = []
    for errors, row in zip(checks, rows):
        maxima = measured[key(row)]
        for q in labels:
            same(maxima[q], errors[q], q)
        valid = {q for q in labels if maxima[q] <= .002}
        passed += "cob" in valid
        check(int(row["cob_pass"]) == int("cob" in valid), "COB eligibility")
        check(set(row["failed"].split()) == labels - valid, "failed methods")
        for group, field in ((rivals, "eligible_speed"), (auxiliary, "specialized_eligible")):
            if not group:
                continue
            eligible = [q for q in group if q in valid]
            if group == rivals:
                best = min(eligible, key=lambda q: float(row[q])) if eligible else ""
                check(row["best_eligible"] in eligible if eligible else
                      row["best_eligible"] == "", "eligible rival")
                if best:
                    same(row[best], row[row["best_eligible"]], "eligible ratio")
            else:
                same(min(float(row[q]) for q in group), row["specialized_speed"], "SYRK ratio")
            if "cob" in valid and eligible:
                ratio = min(float(row[q]) for q in eligible)
                same(ratio, row[field], field)
                if group == rivals:
                    speeds.append(ratio)
            else:
                check(row[field] == "", "unqualified time")
    rate = f"{geo(speeds):.5f}" if speeds else "n/a"
    print(f"{name} eligibility  {passed}/{len(rows)} passed, "
          f"{sum(x > 1 for x in speeds)}/{len(speeds)} leads, ratio {rate}")


def structured():
    count = 0
    for name in ("signed", "strided", "half", "padded", "positive", "relu", "binary", "q6",
                 "q7", "offgrid", "almost", "gram", "positivegram"):
        rivals = ["apple", "openblas"]
        rivals.extend(["blis", "ulm", "fixed"] if name == "strided" else ["mp", "maxmul", "eigen"])
        control = ["ssyrk", "dsyrk"] if name in ("gram", "positivegram") else []
        count += panel(name, "structured", rivals, (11981, 20682, 31723, 46954), auxiliary=control)
        n = 10 if name in ("gram", "positivegram", "almost") else 12
        check(len(list(read(f"structured/{name}.csv"))) == n, "structured panel size")
    return count


def combined(folder):
    public, unseen, edges = [list(read(f"{folder}/{p}.csv")) for p in PANELS[:3]]
    check([len(public), len(unseen), len(edges)] == [35, 35, 20], "ranking panel sizes")
    rows = public + unseen + edges
    check(len({key(r)[1:] for r in rows}) == 90, "repeated shape across panels")
    for group in (unseen + edges, rows):
        a, b, c = [[float(r[k]) for r in group] for k in ("speed", "base_speed", "base")]
        elapsed = sum(float(r["fastest_us"]) for r in group) / sum(float(r["cob_us"]) for r in group)
        print(f"{folder}  {len(group)} shapes  "
              f"leads {sum(x > 1 for x in a)} vs {sum(x > 1 for x in b)}  "
              f"above old {sum(x > 1 for x in c)}  vs best {geo(a):.5f}  "
              f"vs old {geo(c):.5f}  total {elapsed:.5f}")


def development(initial=False):
    inventory = list(read("checks/development-shapes.csv.gz"))
    check(len(inventory) == len({key_part(r) for r in inventory}) == 11769, "timing inventory")
    for item in inventory:
        check(0 <= int(item["initial_logs"]) <= int(item["logs"]) <= 1515, "file counts")
    return {key_part(r) for r in inventory if not initial or int(r["initial_logs"])}


def key_part(row):
    return tuple(row[k] for k in ("m", "n", "k"))


def initial_overlap():
    earlier = development(True)
    rows = [r for p in ("unseen", "edges") for r in read(f"rank/{p}.csv")]
    check(earlier.intersection(map(key_part, rows)) ==
          {(s, s, s) for s in ("320", "704", "2688")}, "confirmation matches")
    ratios = [float(r["speed"]) for r in rows if key_part(r) not in earlier]
    print(f"Initial confirmation excluding recorded matches  {sum(x>1 for x in ratios)}/"
          f"{len(ratios)}  {geo(ratios):.5f}")


def without_development_matches(folder, group, expected):
    rows = list(read(f"{folder}/{group}.csv"))
    candidates = development()
    kept = [r for r in rows if key_part(r) not in candidates]
    check(len(kept) == len(rows) - expected, "development matches")
    if expected:
        ratios = [float(r["speed"]) for r in kept]
        before = [float(r["base"]) for r in kept]
        print(f"{group} excluding all recorded matches  {sum(x>1 for x in ratios)}/"
              f"{len(ratios)}  {geo(ratios):.5f}  vs initial {geo(before):.5f}")
    return len(kept)


def ragged():
    # A separate development comparison with the classical kernel forced.
    rows = defaultdict(lambda: defaultdict(dict))
    peers = {"class", "v250", "op", "maxmul"}
    with gzip.open(ROOT / "checks/ragged.csv.gz", "rt") as source:
        for r in csv.DictReader(source):
            q = tuple(int(r[k]) for k in "mnk")
            seed, step = int(r["seed"]), int(r["round"])
            bucket = rows[q][seed, step]
            check(seed in (19775, 29336) and 0 <= step < 4 and r["name"] in peers and
                  r["name"] not in bucket and int(r["batch"]) == 1 and
                  0 <= float(r["error"]) <= .002 and 0 < float(r["us"]), "ragged sample")
            bucket[r["name"]] = float(r["us"])
    scores = []
    for (m, n, k), series in rows.items():
        check(len(series) == 8 and all(t.keys() == peers for t in series.values()), "ragged pairs")
        if (m | n) % 32 and 3*m*n*k >= 6144*(m*n + n*k + k*m):
            scores.append(median(t["v250"] / t["class"] for t in series.values()))
    check(len(rows) == 21 and len(scores) == 16 and min(scores) > 1, "ragged panel")
    same(geo(scores), 1.06028611781, "ragged speed")
    print(f"Classical on uneven outputs  {len(scores)}/16  {geo(scores):.5f}")


def geometry():
    seeds = (39019, 40528, 48907, 51732)
    previous = {key(r)[1:] for p in PANELS for r in read(f"rank/{p}.csv")}
    seen, count = set(), 0
    sizes = dict(tiny=200, thin=72, blocks=16, fringe=32, long=64, medium=72, general=36)
    for name, n in sizes.items():
        labels = ["maxmul", "openblas"]
        if name not in ("fringe", "blocks"):
            labels.extend(["mp", "apple", "fixed", "cached" if name == "tiny" else "eigen"])
        count += panel(name, "geometry", labels, seeds)
        rows = list(read(f"geometry/{name}.csv"))
        check(len(rows) == n, "wrong panel size")
        seen.update(key(r)[1:] for r in rows)
        fresh = [float(r["speed"]) for r in rows if key(r)[1:] not in previous]
        if len(fresh) < n:
            print(f"{name} excluding overlap {sum(v > 1 for v in fresh)}/{len(fresh)} "
                  f"{geo(fresh):.5f}")
    duplicates = {"tiny": 3, "blocks": 2, "general": 6}
    count_new = sum(without_development_matches("geometry", p, duplicates.get(p, 0)) for p in sizes)
    check(count_new == 481, "geometry inventory")
    # Count decisions only. The panels differ in workload and rival set.
    known = development()
    fresh = [r for p in sizes for r in read(f"geometry/{p}.csv") if key_part(r) not in known]
    current = sum(float(r["speed"]) > 1 for r in fresh)
    initial = sum(float(r["base_speed"]) > 1 for r in fresh)
    stable = sum(all(float(r[f"speed_{s}"]) > 1 for s in seeds) for r in fresh)
    check((current, initial, stable) == (427, 345, 418), "geometry decisions")
    print(f"Fresh leads {current}/{count_new}, earlier {initial}, on every seed {stable}")
    check(len(seen) == 492 and len(seen & previous) == 3, "geometry overlap")
    return count


def controls():
    seeds = (39019, 40528, 48907, 51732)
    count = 0
    sizes = dict(vectors=96, compact=16, large=1, rotating=9, device=13, server=69)
    for name, size in sizes.items():
        labels = ("maxmul mp apple eigen elastic openblas".split() if name == "large"
                  else RIVALS)
        count += panel(name, "controls", labels, seeds)
        cases = {key(r)[1:] for r in read(f"controls/{name}.csv")}
        check(len(cases) == size, "control size")
        if name == "vectors":
            original = {key(r)[1:] for p in PANELS for r in read(f"rank/{p}.csv")}
            check(not cases & original, "vector overlap")
            without_development_matches("controls", name, 1)
        else:
            check(cases == {key(r)[1:] for r in read(f"rank/{name}.csv")}, "control changed")
    return count


def additional():
    general = "maxmul openblas mt paper electric epack rust mp"
    aligned = general + " kirby tiles tdirect apple"
    groups = {
        "public": aligned,
        "squares": aligned + " march eigen",
        "rows": "maxmul openblas mt mp apple electric epack rust exact gdb",
        "unseen": general,
        "edges": general,
        "levels": "apple maxmul sw twosw d48 r336 r363 r633 r363633 r363363",
        "legacy": "apple blasfeo mm coral rustgemm tract",
    }
    total = 0
    for name, rivals in groups.items():
        folder = name if name in ("levels", "legacy") else "extra"
        raw = "public" if name == "legacy" else name
        total += panel(name, folder, rivals.split(), (4931, 7254, 12709, 17026), raw)
    for name in ("public", "unseen", "edges"):
        total += panel(name, "variants", "maxmul openblas apple v92 hpc hdirect".split(),
                       (4931, 7254, 12709, 17026))
    return total


def field_check():
    """Reconstruct the combined fields from the individual, checked ratios."""
    repeated = ("speed", "repeat_speed", "base_repeat_speed", "worst_seed")
    total = list(read("field.csv"))
    check(len(total) == len({key(r)[1:] for r in total}) == 90, "repeated layout")
    for group in PANELS[:3]:
        public = group == "public"
        sources = ["next", "extra", "variants"] + (["legacy"] if public else [])
        tables = {}
        for folder in sources:
            name = "legacy" if folder == "legacy" else group
            tables[folder] = {key(r): r for r in read(f"{folder}/{name}.csv")}
        combined = {key(r): r for r in total if r["panel"] == group}
        check(all(data.keys() == combined.keys() for data in tables.values()), "field layouts")
        for shape, result in combined.items():
            rows = {folder: data[shape] for folder, data in tables.items()}
            peers = {p[:-3] for row in rows.values() for p in row if p.endswith("_us")}
            peers -= {"cob", "base", "fastest"}
            check(len(peers) == int(result["rivals"]) == (30 if public else 22), "field count")
            ratios = {p: float(next(r[p] for r in rows.values() if p in r)) for p in peers}
            for p, ratio in ratios.items():
                same(ratio, result[p], p)
            same(min(ratios.values()), result["speed"], "field lead")
            same(ratios[result["best"]], result["speed"], "field leader")
            same(min(float(r["speed"]) for r in rows.values()), result["repeat_speed"], "repeat")
            same(rows[result["repeat_folder"]][result["repeat_best"]], result["repeat_speed"],
                 "repeat leader")
            same(min(float(r["base_speed"]) for r in rows.values()), result["base_repeat_speed"],
                 "repeat baseline")
            low = min(float(v) for r in rows.values() for p, v in r.items() if p.startswith("speed_"))
            same(low, result["worst_seed"], "worst seed")
        print(group, "across fields", end="")
        for label in repeated:
            ratios = [float(r[label]) for r in combined.values()]
            print(f"  {sum(x > 1 for x in ratios)}/{len(ratios)} {geo(ratios):.5f}", end="")
        print()


def rounding(file, labels):
    rows = list(read(f"checks/{file}.csv"))
    check(len(rows) == 775 * len(labels), file)
    seen = defaultdict(dict)
    for r in rows:
        k = tuple(r[q] for q in ("inputs", "m", "n", "k"))
        check(r["name"] in labels and r["name"] not in seen[k], file)
        target, lo, hi = (float(r[q]) for q in ("target", "minimum", "maximum"))
        check(lo <= hi and all(map(math.isfinite, (target, lo, hi))), file)
        error = max(abs(lo - target), abs(hi - target))
        same(error, r["max_error"], file)
        check(int(error <= .002) == int(r["passed"]), file)
        seen[k][r["name"]] = error
    check(len(seen) == 775 and all(set(v) == set(labels) for v in seen.values()), file)
    for label in labels:
        errors = [v[label] for v in seen.values()]
        print(f"{file} {label}  {sum(e > .002 for e in errors)}/775 failed, "
              f"maximum {max(errors):.10g}")
    return seen


def fixtures(name, count, labels, expected_failures=0):
    """Check complete groups in generation order. Some controls repeat."""
    failures = dict.fromkeys(labels, 0)
    peak = dict.fromkeys(labels, 0.)
    size = 0
    for i, row in enumerate(read(f"checks/{name}.csv.gz")):
        size += 1
        method = row["name"]
        check(method == labels[i % len(labels)], "method order")
        tag = tuple(row.get(k) for k in ("suite", "inputs", "test", "gram", "m", "n", "k"))
        if i % len(labels) == 0:
            previous = tag
        check(tag == previous, "different fixtures")
        m, n, k = (int(row[t]) for t in ("m", "n", "k"))
        check(min(m, n, k) > 0, "dimensions")
        error = float(row["max_error"])
        check(0 <= error < math.inf, name)
        passed = error <= .002
        if name == "dense":
            check(int(row["cells"]) == m * n and 0 <= float(row["rms"]) <= error, name)
            check(0 <= int(row["failed"]) <= m * n, name)
            check((int(row["failed"]) == 0) == passed, name)
        else:
            check(int(row["passed"]) == passed, name)
            ref = float(row["target"])
            if name == "patterns":
                lo, hi, inactive = (float(row[t]) for t in ("minimum", "maximum", "inactive"))
                check(lo <= hi and 0 <= inactive < math.inf, name)
                same(max(abs(lo - ref), abs(hi - ref), inactive), error, name)
            else:
                check(0 <= int(row["row"]) < m and 0 <= int(row["col"]) < n, name)
                diff = abs(float(row["actual"]) - ref)
                if name in ("cancellation", "windows-next"):
                    same(diff, error, name)
                else:
                    # For the four-dot product the reported element may be
                    # more accurate than another entry in the same output.
                    check(diff <= error, name)
        failures[method] += int(not passed)
        peak[method] = max(error, peak[method])
    check(size == len(labels) * count and failures["cob"] == expected_failures, name)
    print(f"{name} {count} products per method, max for COB {peak['cob']:.10g}, "
          f"failures {failures}")
    return count


def followup(initial):
    accuracy("stress-next")
    accuracy("depths-next")
    later = rounding("rounding-next", ["v250"])
    check(later.keys() == initial.keys() and all(v["v250"] <= .002 for v in later.values()),
          "rounding regression")
    count = len(later)
    count += fixtures("patterns", 70646, ("base", "initial", "corrected", "cob"))
    for name, n in (("outliers", 57122), ("dense", 980), ("correlated", 18216),
                    ("cancellation", 179068)):
        count += fixtures(name, n, ("before", "cob"))
    print(count, "follow-up accuracy fixtures passed")
    lines = (ROOT / "checks/fault-next.txt").read_text().splitlines()
    check(len(lines) == 29 and all(", 0 wrong" in line for line in lines), "allocation")
    for test in ("throughput", "lanes"):
        rates = defaultdict(list)
        for row in read(f"checks/{test}.csv"):
            mode = (row.get("panels", row.get("load")), row.get("form", ""))
            wall, process, caller = (float(row[k]) for k in ("wall_us", "cpu_us", "caller_us"))
            check(wall > 0 and .98 < process / caller < 1.02, test)
            rate = float(row["GF_s"])
            check(0 < rate < math.inf, test)
            rates[mode].append(rate)
        check(len(rates) == (2 if test == "throughput" else 6), test)
        check(all(len(v) == 12 for v in rates.values()), test)
        print(test, "median GF/s", {k: round(median(v), 2) for k, v in rates.items()})


def accuracy(file):
    rows = list(read(f"checks/{file}.csv"))
    for name in ("base", "cob"):
        group = [r for r in rows if r["name"] == name]
        errors = sum(int(r["failed"]) for r in group)
        cells = sum(int(r["cells"]) for r in group)
        cases = sum(int(r["failed"]) > 0 for r in group)
        peak = max(float(r["max_error"]) for r in group)
        check(len(group) == (95 if file.startswith("stress") else 6), file)
        if name == "cob":
            check(errors == 0 and peak <= .002, file)
        print(f"{file} {name}  {cases}/{len(group)} cases failed, "
              f"{errors}/{cells} values failed, maximum {peak:.10g}")


def paired():
    groups = defaultdict(list)
    for row in read("pairs/blocks.csv.gz"):
        _, process, caller = timing(row)
        check(.98 < process / caller < 1.02, "paired CPU ratio")
        shape = key(row)
        calls = -(-500_000_000_000 // math.prod(map(int, shape[1:])))
        check(int(row["batch"]) == calls and int(row["copies"]) == 1, "paired work")
        groups[shape, int(row["seed"])].append(row)
    results = defaultdict(list)
    other_labels = RIVALS + ["base", "self"]
    seeds = (9721, 15458, 21019, 29624)
    shapes = {key(r) for r in read("rank/public.csv")}
    check(groups.keys() == {(case, s) for case in shapes for s in seeds}, "paired shape or seed")
    for (shape, seed), rows in groups.items():
        check(len(rows) == 4 * (len(RIVALS) + 2), "missing paired rows")
        seen = set()
        for start in range(0, len(rows), 4):
            block = rows[start:start + 4]
            names = [r["name"] for r in block]
            check(names == names[::-1] and names.count("cob") == 2, "order")
            other = next(q for q in names if q != "cob")
            check(other in other_labels and other not in seen, "paired opponent")
            seen.add(other)
            first = (seeds.index(seed) + other_labels.index(other)) % 2 == 0
            check((names[0] == "cob") == first, "paired order")
            check([(int(r["round"]), int(r["position"])) for r in block] ==
                  [(0, 0), (0, 1), (1, 0), (1, 1)], "paired positions")
            if other == "self":
                check(len({(r["error"], r["rms"]) for r in block}) == 1, "paired self error")
            times = {q: sum(float(r["us"]) for r in block if r["name"] == q) for q in names}
            results[shape, other].append(times[other] / times["cob"])
    rows = list(read("pairs/scores.csv"))
    check(len(rows) == 35 and {key(r) for r in rows} == shapes, "paired shape list")
    speeds, control = [], []
    for row in rows:
        shape = key(row)
        for q in RIVALS + ["self", "base"]:
            check(len(results[shape, q]) == 4, "missing opponent")
            same(median(results[shape, q]), row[q], q)
        value = min(median(results[shape, q]) for q in RIVALS)
        check(row["best"] in RIVALS, "paired rival")
        same(value, row["speed"], "paired speed")
        same(value, row[row["best"]], "paired leader")
        speeds.append(value)
        control.append(median(results[shape, "self"]))
    print(f"Long blocks  {sum(x > 1 for x in speeds)}/35  {geo(speeds):.5f}  "
          f"self {min(control):.5f} to {max(control):.5f}")


def first():
    timings = defaultdict(lambda: defaultdict(dict))
    totals = defaultdict(lambda: [0., 0.])
    maximum = defaultdict(float)
    by_case = defaultdict(lambda: [0., 0.])
    names = set(RIVALS + ["cob", "base"])
    positions, predecessors = set(), set()
    for row in read("first/first.csv.gz"):
        shape, seed, method = key(row), int(row["seed"]), row["method"]
        position = int(row["position"])
        check(0 <= position < len(names), "first-call position")
        check(method in names and method not in timings[shape][seed], "first-call duplicate")
        timings[shape][seed][method], process, caller = timing(row)
        totals[method][0] += process
        totals[method][1] += caller
        by_case[shape, method][0] += process
        by_case[shape, method][1] += caller
        maximum[method] = max(maximum[method], float(row["error"]))
        positions.add((shape, position, method))
        if position:
            check(previous[:3] == (shape, seed, position - 1), "first-call sequence")
            predecessors.add((shape, previous[3], method))
        previous = shape, seed, position, method
    check(len(positions) == 35 * 16**2 and len(predecessors) == 35 * 16 * 15, "imbalance")
    for process, caller in totals.values():
        check(.98 < process / caller < 1.02, "first-call thread use")
    for process, caller in by_case.values():
        check(abs(process - caller) < .02 * caller + 32, "first-call CPU ratio per case")
    rows = list(read("first/scores.csv"))
    check(len(rows) == len(timings) == 35 and {key(r) for r in rows} == timings.keys(), "panel")
    check(timings.keys() == {key(r) for r in read("rank/public.csv")}, "first-call shape list")
    scores = []
    for row in rows:
        series = timings[key(row)]
        check(set(series) == {30337 + 7907 * i for i in range(16)}, "first-call seeds")
        check(all(set(t) == names for t in series.values()), "incomplete first call")
        ratios = {}
        for q in names:
            same(median(t[q] for t in series.values()), row[q + "_us"], q)
            if q != "cob":
                ratios[q] = median(t[q] / t["cob"] for t in series.values())
                same(ratios[q], row[q], q)
        scores.append(min(ratios[q] for q in RIVALS))
        same(scores[-1], row["speed"], "first call")
        check(row["best"] in RIVALS, "first-call rival")
        same(scores[-1], row[row["best"]], "first-call leader")
    print(f"First calls  {sum(x > 1 for x in scores)}/35  {geo(scores):.5f}  "
          f"max error {maximum['cob']:.9f}")


if __name__ == "__main__":
    digest()
    print("Field    Panel     leads  vs best  old/best  vs old  worst    total    max error")
    print(sum(panel(p) for p in PANELS), "timed batches")
    combined("rank")
    print(sum(panel(p, "next") for p in PANELS[:3]), "follow-up batches")
    combined("next")
    initial_overlap()
    ragged()
    print(panel("depths", "depths", DEEP, EXTRA_SEEDS), "long reduction batches")
    print(geometry(), "geometry batches")
    print(controls(), "control batches")
    accuracy("stress")
    accuracy("depths")
    initial = rounding("rounding-initial", ["base", "cob"])
    fix = rounding("rounding-fix", ["guard49"])
    check(fix.keys() == initial.keys() and all(v["guard49"] <= .002 for v in fix.values()),
          "rounding correction")
    followup(initial)
    fixtures("windows-next", 6426, ("cob",), 234)
