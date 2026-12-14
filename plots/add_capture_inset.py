"""Overlay the 12 kg acceleration inset from saved confirmatory stages."""

import argparse
import io
from pathlib import Path

import pymupdf as fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
args = parser.parse_args()
with np.load(
    args.root / "open_mpc/confirmatory_capture/confirmatory_trajectories.npz"
) as arrays:
    names = list(arrays["columns"])
    ti, ai = names.index("t"), names.index("stage_accel")
    traces = {
        method: arrays[f"c01p2_0.05_{method}"] for method in ("PABTA", "OSQP MPC")
    }

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 7.3,
        "axes.linewidth": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 1,
        "ytick.major.pad": 1,
    }
)
fig = plt.figure(figsize=(116 / 72, 46 / 72))
fig.patch.set_edgecolor("#a4a4a4")
fig.patch.set_linewidth(0.65)
ax = fig.add_axes((0.18, 0.36, 0.74, 0.49))
for method, color, style in (("PABTA", "#007f82", "-"), ("OSQP MPC", "#4a58a4", "--")):
    data = traces[method]
    dt = data[:, ti] - 5.5
    use = (dt >= -1e-9) & (dt <= 0.5 + 1e-9)
    ax.plot(dt[use], data[use, ai], style, color=color, lw=1.0)
    ax.plot(0, data[use, ai][0], "o", color=color, ms=2.2)
ax.axhline(4, color="#555555", ls=":", lw=0.7)
ax.set(
    xlim=(-0.018, 0.52),
    ylim=(0, 4.65),
    xticks=[0, 0.25, 0.5],
    xticklabels=["0", ".25", ".50"],
    yticks=[0, 2, 4],
    xlabel="Time after capture (s)",
)
ax.xaxis.labelpad = 0
ax.set_title("Peak joint accel. (rad/s$^2$)", fontsize=7.1, pad=1.5)
f = io.BytesIO()
fig.savefig(f, format="pdf")
plt.close(fig)
with fitz.open(
    args.root / "report/generated/matched_capture_base.pdf"
) as page, fitz.open(stream=f.getvalue(), filetype="pdf") as overlay:
    page[0].show_pdf_page(fitz.Rect(140, 194, 256, 240), overlay, 0)
    page.save(args.root / "report/generated/matched_capture.pdf")
