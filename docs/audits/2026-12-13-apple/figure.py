#!/usr/bin/env python3
"""Regenerate the public-shape figure from the replayed CSV using Matplotlib."""
import csv
import io
import math
from itertools import groupby
from pathlib import Path
from statistics import geometric_mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LABELS = {
    "square": "Square", "longK": "Long K", "deep64": "DeepSeek\n64 rows",
    "deep128": "DeepSeek\n128 rows", "deep4096": "DeepSeek\n4,096 rows", "llama": "LLaMA",
}
INK, MUTED, TEAL, GRID, OLD = "#122e3a", "#445b68", "#007967", "#dce5e8", "#758691"


def draw(table):
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 35
    new, old = [[float(r[k]) for r in rows] for k in ("speed", "base_speed")]
    ahead = sum(x > 1 for x in new)
    rate = geometric_mean(new)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "cob-sgemm"})
    fig = plt.figure(figsize=(12, 5.2), facecolor="white")
    fig.text(.031, .903, "Single-thread FP32 on Apple M5 Max", color=INK, size=17, weight="bold")
    fig.text(.975, .905, "35 shapes   /   14 rival configurations   /   4 seeds",
             color=MUTED, size=10.4, ha="right")
    ax = fig.add_axes((.079, .163, .897, .59))
    ax.set_xlim(0, 35)
    bottom = min(.6, math.floor(5 * min(new + old)) / 5.)
    top = max(1.6, math.ceil(5 * max(new + old)) / 5.)
    ax.set_ylim(bottom - .032, top + .048)
    ax.spines[:].set_visible(False)
    ax.tick_params(left=False, bottom=False, pad=9)
    ticks = [x / 5 for x in range(round(5 * bottom), round(5 * top) + 1)]
    ax.set_yticks(ticks, [f"{x:.1f}×" for x in ticks], color=MUTED, fontsize=11)
    labels, centers, start = [], [], 0
    for family, members in groupby(rows, key=lambda x: x["family"]):
        size = len(list(members))
        centers.append(start + size / 2)
        labels.append(LABELS[family])
        if start:
            ax.axvline(start, color=GRID, lw=.8)
        start += size
    ax.set_xticks(centers, labels, color=INK, fontsize=11)
    for y in ticks:
        if y != 1.:
            ax.axhline(y, color=GRID, lw=.7)
    line = ax.axhline(1., color=INK, ls=(0, (5, 3)), lw=1.3, label="Fastest rival on each shape")
    x = [i + .5 for i in range(len(rows))]
    ax.vlines(x, old, new, color="#a6c7c4", lw=1.6)
    past = ax.scatter(x, old, s=41, color="white", ec=OLD, lw=1.6,
                      zorder=4, label=f"Previous COB  {geometric_mean(old):.3f}×")
    current = ax.scatter(x, new, s=56, color=TEAL, ec="white", lw=.85,
                         zorder=5, label=f"COB  {rate:.3f}×")
    fig.legend(handles=(current, past, line), ncol=3, loc="center left",
               bbox_to_anchor=(.021, .815), labelcolor=INK, frameon=False,
               handletextpad=.45, columnspacing=2, fontsize=11.6)
    fig.text(.975, .019, "Each column represents one shape. Legend values are geometric means.",
             fontsize=9.7, color=MUTED, ha="right")
    summary = (f"Relative to the best paired rival on each of 35 shapes, COB led on {ahead}. "
               f"Geometric mean throughput was {rate:.3f} times the best rival, "
               f"up from {geometric_mean(old):.3f} times for the earlier version.")
    return fig, summary


def save(fig, description, output):
    svg = io.StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    data = svg.getvalue()
    start = data.index("<svg ")
    end = data.index(">", start)
    data = (data[:start] + '<svg role="img" aria-labelledby="title description" ' +
            data[start + 5:end + 1] + '\n <title id="title">Single-thread FP32 throughput</title>'
            f'\n <desc id="description">{description}</desc>' + data[end + 1:])
    output.write_text("".join(line.rstrip() + "\n" for line in data.splitlines()))


if __name__ == "__main__":
    chart, text = draw(HERE / "rank/public.csv")
    save(chart, text, HERE.parents[1] / "figures/apple-single-thread.svg")
