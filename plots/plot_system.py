"""Replot the submitted system schematic."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
import numpy as np

root = Path(__file__).resolve().parents[1]
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.color": "#dce1e6",
        "grid.linewidth": 0.4,
    }
)
K, P, R, C = "#28323b", "#007f82", "#65717c", "#ab8026"


def schematic():
    fig, a = plt.subplots(figsize=(3.5, 1.62))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    a.set_axis_off()
    a.set(xlim=(-1.13, 5.16), ylim=(-1.10, 1.37), aspect="equal")
    p = np.array([[0.19, 0.03], [1.38, 0.75], [2.57, 0.13], [3.62, 0.56]])
    a.add_patch(
        Rectangle((-0.62, -0.43), 0.81, 0.76, edgecolor=K, facecolor="#f2f3f5", lw=1.1)
    )
    for y in (-0.78, 0.51):
        a.add_patch(
            Rectangle((-0.71, y), 0.97, 0.19, edgecolor=K, facecolor="#dee6ed", lw=0.7)
        )
        a.plot([-0.24, -0.24], [y + 0.095, 0], color=K, lw=0.7, zorder=0)
    a.plot(*p.T, color=P, lw=2)
    a.scatter(*p[:3].T, facecolor="white", edgecolor=P, zorder=4, s=27)
    for i, delta in enumerate(((0.12, -0.25), (-0.19, 0.12), (-0.17, -0.22))):
        a.text(*(p[i] + delta), rf"$q_{i+1}$", color=K, fontsize=8.5)
        mid = (p[i] + p[i + 1]) / 2 + np.array([0, 0.11])
        a.text(*mid, rf"$\ell_{i+1}$", ha="center", fontsize=10)
    arc = np.linspace(0, 2 * np.pi, 160)
    r = np.c_[3.85 + 0.42 * np.cos(arc), 0.82 + 0.28 * np.sin(arc)]
    a.plot(*r.T, color=R, ls="--", lw=0.9)
    a.scatter(3.62, 0.56, marker="D", s=25, facecolor="white", edgecolor=C, zorder=5)
    pos = p[-1] + 0.60 * (p[-1] - p[-2]) / np.linalg.norm(p[-1] - p[-2])
    a.add_patch(Circle(pos, 0.155, facecolor="#f1e6c9", edgecolor=C, lw=1))
    a.plot(*pos, ".", color=K)
    a.plot([p[-1, 0], pos[0]], [p[-1, 1], pos[1]], color=C, ls="--")
    a.text(*(pos + [0.20, 0.09]), r"$m_p,\,I_p$", fontsize=10)
    a.text(4.04, 0.23, r"$d_p$", fontsize=10)
    a.text(3.94, 1.22, r"$\mathbf{x}_d(t)$", fontsize=10)

    def frame(xy, angle, name, length, labels):
        u = np.array([np.cos(angle), np.sin(angle)])
        v = np.array([-u[1], u[0]])
        for d, label, at in ((u, "x", labels[0]), (v, "y", labels[1])):
            a.annotate(
                "",
                xy=np.array(xy) + length * d,
                xytext=xy,
                arrowprops=dict(arrowstyle="->", color=K, lw=0.75),
            )
            a.text(*at, f"${label}_{{{name}}}$", fontsize=8, ha="center", va="center")

    frame((-0.93, -0.92), 0, "I", 0.32, ((-0.49, -0.92), (-0.93, -0.48)))
    frame((-0.48, -0.27), 0.27, "B", 0.30, ((-0.06, -0.10), (-0.40, 0.12)))
    frame(tuple(p[-1]), 0.38, "E", 0.30, ((3.82, 0.84), (3.27, 0.88)))
    a.add_patch(Arc((-0.48, -0.27), 0.42, 0.42, theta1=0, theta2=16, color=K, lw=0.7))
    a.text(-0.17, -0.31, r"$\theta_b$", fontsize=9, va="center")
    output = root / "report/generated"
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "system.pdf")


if __name__ == "__main__":
    schematic()
