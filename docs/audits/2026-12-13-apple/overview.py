#!/usr/bin/env python3
"""Regenerate the primary 90-shape chart from the follow-up result tables."""
import csv
from statistics import geometric_mean

from figure import HERE, INK, MUTED, TEAL, GRID, OLD, plt, save


def draw(folder):
    panels = []
    for file, label in (("public", "MaxMulSK"), ("unseen", "Additional sizes"),
                        ("edges", "Uneven sizes")):
        with (folder / f"{file}.csv").open() as stream:
            pairs = [(float(r["speed"]), float(r["base_speed"])) for r in csv.DictReader(stream)]
        panels.append((label, sorted(pairs)))
    if [len(pairs) for _, pairs in panels] != [35, 35, 20]:
        raise ValueError("unexpected number of shapes")
    current, old = zip(*(pair for _, pairs in panels for pair in pairs))
    if min(*current, *old) <= 0 or max(*current, *old) > 1.72:
        raise ValueError("adjust chart range")
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "cob-90"})
    fig = plt.figure(figsize=(12, 5.7), facecolor="white")
    fig.text(.028, .91, "Single-thread FP32 on Apple M5 Max", color=INK, size=17, weight="bold")
    fig.text(.974, .912, "90 shapes   /   14 rival configurations   /   4 input seeds",
             color=MUTED, size=10.4, ha="right")
    ax = fig.add_axes((.078, .225, .894, .535))
    pos, x = 0, []
    ax.set_xlim(0, 94)
    ax.set_ylim(0, 1.75)
    ax.spines[:].set_visible(False)
    ax.tick_params(left=False, bottom=False, pad=9)
    ticks = [0, .25, .5, .75, 1., 1.25, 1.5]
    ax.set_yticks(ticks, [f"{v:g}×" for v in ticks], color=MUTED, fontsize=11)
    ax.set_xticks([])
    for v in ticks:
        if v != 1.:
            ax.axhline(v, color=GRID, lw=.7)
    line = ax.axhline(1., color=INK, ls=(0, (5, 3)), lw=1.3, label="Fastest rival on each shape")
    for label, pairs in panels:
        n = len(pairs)
        if pos:
            ax.axvline(pos - 1, color=GRID, lw=1)
        wins = sum(r > 1 for r, _ in pairs)
        mid = pos + n / 2
        ax.text(mid, -.20, label, size=11.8, weight="bold", color=INK, ha="center")
        ax.text(mid, -.345, f"{wins} of {n} ahead   ·   {geometric_mean(r for r, _ in pairs):.3f}×",
                size=10.4, color=MUTED, ha="center")
        x.extend(pos + i + .5 for i in range(n))
        pos += n + 2
    ax.vlines(x, old, current, color="#a6c7c4", lw=1.4)
    past = ax.scatter(x, old, s=22, color="white", ec=OLD, lw=1.25, zorder=4,
                      label=f"Previous COB  {geometric_mean(old):.3f}×")
    now = ax.scatter(x, current, s=33, color=TEAL, ec="white", lw=.65, zorder=5,
                     label=f"COB  {geometric_mean(current):.3f}×")
    fig.legend(handles=(now, past, line), ncol=3, loc="center left",
               bbox_to_anchor=(.018, .815), labelcolor=INK, frameon=False,
               handletextpad=.45, columnspacing=2, fontsize=11.6)
    fig.text(.974, .027, "Higher is faster. Shapes are sorted within each group. "
             "Averages are geometric means.", fontsize=9.7, color=MUTED, ha="right")
    desc = (f"COB led on {sum(v > 1 for v in current)} of 90 shapes. "
            f"The previous version led on {sum(v > 1 for v in old)}. "
            f"Relative to the best paired rival per shape, COB reached "
            f"{geometric_mean(current):.3f} times the throughput.")
    return fig, desc


if __name__ == "__main__":
    chart, description = draw(HERE / "next")
    save(chart, description, HERE.parents[1] / "figures/apple-single-thread-90.svg")
