"""Render the two pointwise RK4 refinement panels from saved measurements."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

root = Path(__file__).resolve().parents[1]
with (root / "data/convergence/episodes.csv").open() as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    }
)
fig, axes = plt.subplots(1, 2, figsize=(3.50, 1.68))
fig.subplots_adjust(left=0.17, right=0.983, bottom=0.23, top=0.79, wspace=0.6)
styles = [("Closed loop", "#007f82", "-"), ("Fixed command", "#5c6574", "--")]
for ax, key, ylabel in zip(
    axes,
    ("pos_max_diff_mm", "angle_max_diff_deg"),
    ("Max pos. diff. (mm)", "Max angle diff. (deg)"),
):
    for mode, color, ls in styles:
        records = sorted(
            (float(r["rk4_step_ms"]), abs(float(r[key])))
            for r in rows
            if r["mode"] == mode and r["integrator"] == "RK4"
        )
        ax.loglog(*zip(*records), color=color, ls=ls, marker="o", ms=2.6, lw=1.0)
    ax.set(
        xticks=[0.15625, 0.625, 2.5, 5],
        xticklabels=[".156", ".625", "2.5", "5"],
        ylabel=ylabel,
    )
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())
    if key == "pos_max_diff_mm":
        ax.set_yticks([1e-9, 1e-7, 1e-5])
    ax.grid(True, axis="y", lw=0.3, color="#ccd3db")
fig.text(0.575, 0.037, "RK4 step (ms)", ha="center")
fig.legend(
    [
        Line2D([], [], color=color, ls=ls, marker="o", ms=2.6, lw=1)
        for _, color, ls in styles
    ],
    [mode for mode, _, _ in styles],
    ncol=2,
    loc="upper center",
    frameon=False,
)
fig.savefig(root / "report/generated/integration.pdf")
