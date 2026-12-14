"""Plotting helpers for the post-capture report figures."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "report/generated"
P = "#007c78"
X = "#ab533d"
R = "#626972"
C = "#a77b22"
K = "#272b31"
V = "#52598b"
COL = {"PABTA": P, "Xu": X, "Xu + RLS": X}
ST = {"PABTA": "-", "Xu": "-", "Xu + RLS": "--"}
METH = ("Xu", "Xu + RLS", "PABTA")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8.5,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "lines.linewidth": 1.15,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def sub(rows=1, cols=1, h=2.5, w=None, **kw):
    fig, ax = plt.subplots(
        rows,
        cols,
        figsize=(w or (3.50 if cols == 1 else 7.16), h),
        layout="constrained",
        squeeze=False,
        **kw,
    )
    for a in ax.flat:
        a.grid(color="#e5e7e9", linewidth=0.5)
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.yaxis.set_major_locator(MaxNLocator(5))
    return fig, ax


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", dpi=600)
    plt.close(fig)


def curve(ax, x, y, method, label=None, **kw):
    return ax.plot(
        x, y, ST.get(method, "-"), color=COL.get(method, P), label=label or method, **kw
    )[0]


def figure_key(fig, axes, handles, ncol=3):
    # Reserve a figure-wide legend row so a narrow data axis can stay uncluttered.
    leg = fig.legend(
        handles=handles,
        loc="upper center",
        ncol=ncol,
        handlelength=2.3,
        columnspacing=1.2,
        borderaxespad=0.35,
    )
    fig.canvas.draw()
    y = (
        leg.get_window_extent(fig.canvas.get_renderer())
        .transformed(fig.transFigure.inverted())
        .y0
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, y - 0.006))
    return leg


def handle(c, label, ls="-", marker=None):
    return Line2D([], [], color=c, ls=ls, label=label, marker=marker, ms=3)


def capture_mark(a):
    a.axvline(4, color=C, ls="--", lw=0.9)


def norm(a):
    return 1000 * np.linalg.norm(a[:, 1:3] - a[:, 3:5], axis=1)


def data(name):
    return pd.read_csv(DATA / name / "episodes.csv"), np.load(
        DATA / name / "histories.npz"
    )


def mmxy(a, h, col=(3, 4), origin=None, **kwargs):
    origin = h[0, 1:3] if origin is None else origin
    xy = 1000 * (h[:, col] - origin)
    return a.plot(*xy.T, **kwargs)[0]


def time_series(ax, logs, f):
    hs = []
    base = logs["Xu"]
    select = base[:, 0] <= 4
    hs.append(
        ax.plot(base[select, 0], f(base)[select], color=R, label="Shared approach")[0]
    )
    for name in METH:
        h = logs[name]
        mask = h[:, 0] >= 4
        hs.append(curve(ax, h[mask, 0], f(h)[mask], name))
    capture_mark(ax)
    ax.set_xlim(0, 15)
    ax.set_xticks([0, 4, 8, 12, 15])
    return hs


def architecture():
    f, aa = sub(h=2.7, w=7.16)
    a = aa[0, 0]
    a.set(xlim=(0, 16), ylim=(0, 4.65))
    a.axis("off")
    blocks = {
        "ref": (
            0.15,
            3.35,
            2.55,
            0.93,
            "Reference\n" + r"$\mathbf{x}_d,\dot{\mathbf{x}}_d,\ddot{\mathbf{x}}_d$",
            "#f1f2f4",
        ),
        "obj": (
            3.23,
            3.35,
            2.61,
            0.93,
            "Tracking target\n" + r"$\mathbf{a}_d$",
            "#f1f2f4",
        ),
        "est": (
            0.15,
            1.72,
            2.55,
            0.93,
            "Payload estimate\n" + r"$\hat{m}_p,\hat{d}_p$",
            "#e5f2ef",
        ),
        "model": (
            3.23,
            1.72,
            2.61,
            0.93,
            "Loaded task maps\n" + r"$\hat M,\hat h,\hat J,\hat{\mathbf{b}}$",
            "#e9ecf9",
        ),
        "qp": (
            6.28,
            2.48,
            3.10,
            1.08,
            "Torque allocation\n"
            + r"$\boldsymbol{\tau}_{\rm req}=\tau_s\mathbf{u}^{\star}$",
            "#e5f2ef",
        ),
        "motor": (
            9.95,
            2.48,
            2.36,
            1.08,
            "Motor envelope\n" + r"$\boldsymbol{\tau}^{-},\boldsymbol{\tau}^{+}$",
            "#f6eee1",
        ),
        "plant": (
            12.97,
            2.48,
            2.85,
            1.08,
            "Free-floating 3R plant\n" + r"$\boldsymbol{\tau}_{\rm applied}$",
            "#f1f2f4",
        ),
        "budget": (
            6.28,
            0.74,
            3.10,
            0.98,
            "Attitude and soft limits\n"
            + r"$\alpha_d,\beta,\theta_{\max},\dot q_{\max}$",
            "#f6eee1",
        ),
    }
    for x, y, w, h, label, fc in blocks.values():
        a.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=K, lw=0.65))
        a.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=7.8)

    def arrow(xy, uv):
        a.annotate(
            "",
            xy=uv,
            xytext=xy,
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=K, shrinkA=0, shrinkB=0),
        )

    arrow((2.7, 3.82), (3.23, 3.82))
    arrow((2.7, 2.19), (3.23, 2.19))
    a.plot([5.84, 6.04, 6.04], [3.82, 3.82, 3.31], color=K, lw=0.8)
    arrow((6.04, 3.31), (6.28, 3.31))
    a.plot([5.84, 6.04, 6.04], [2.19, 2.19, 2.7], color=K, lw=0.8)
    arrow((6.04, 2.7), (6.28, 2.7))
    arrow((9.38, 3.02), (9.95, 3.02))
    arrow((12.31, 3.02), (12.97, 3.02))
    arrow((7.83, 1.72), (7.83, 2.48))
    a.plot([14.4, 14.4, 1.45], [2.48, 0.25, 0.25], color=K, lw=0.8)
    arrow((1.45, 0.25), (1.45, 1.72))
    arrow((7.83, 0.25), (7.83, 0.74))
    a.plot([2.96, 2.96, 4.54], [0.25, 3.05, 3.05], color=K, lw=0.65)
    arrow((4.54, 3.05), (4.54, 3.35))
    arrow((4.54, 3.05), (4.54, 2.65))
    # The allocator evaluates its motor box on the measured joint rates.
    a.plot([9.62, 9.62], [0.25, 2.62], color=K, lw=0.65)
    arrow((9.62, 2.62), (9.38, 2.62))
    a.text(
        13.1,
        0.49,
        r"$\tilde{\theta},\tilde{\mathbf{q}},\dot{\tilde{\theta}},\dot{\tilde{\mathbf{q}}},\tilde{\mathbf{x}},\dot{\tilde{\mathbf{x}}}$",
        ha="center",
        fontsize=8,
    )
    a.annotate(
        "",
        xy=(0.72, 1.72),
        xytext=(0.72, 1.17),
        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=C),
    )
    a.text(0.87, 1.23, r"$t_c$", fontsize=8, color=C)
    save(f, "architecture")


def capture_figures():
    counts, logs = data("capture")
    a = logs["PABTA"]
    t = a[:, 0]
    m = t >= 4
    f, axs = sub(2, 2, h=4.4)
    ax = axs[0, 0]
    ref = mmxy(ax, a, (1, 2), color=R, ls=":", label="Reference", lw=1.45)
    for name in METH:
        mmxy(ax, logs[name][m], origin=a[0, 1:3], color=COL[name], ls=ST[name], lw=0.92)
    xy = 1000 * (a[m, :][0, 3:5] - a[0, 1:3])
    for tm in (2.0, 6.0, 9.0, 12.0):
        j = np.searchsorted(t, tm)
        line = a[j : j + 2, 3:5] if tm > 4 else logs["Xu"][j : j + 2, 3:5]
        start = 1000 * (line[0] - a[0, 1:3])
        end = start + 11 * 1000 * (line[1] - line[0])
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=P if tm > 4 else R),
        )
    mmxy(ax, a[~m], color=R, alpha=0.85)
    ax.scatter(
        *xy, s=21, facecolor="white", edgecolor=C, marker="D", zorder=6, label="Capture"
    )
    ax.set(xlabel=r"$x-x(0)$ (mm)", ylabel=r"$y-y(0)$ (mm)", aspect="equal")
    ax = axs[0, 1]
    hs = time_series(ax, logs, norm)
    ax.set(xlabel="Time (s)", ylabel="Tracking error (mm)")
    ax = axs[1, 0]
    time_series(ax, logs, lambda h: h[:, 5])
    ax.set(xlabel="Time (s)", ylabel="Base angle (deg)")
    ax = axs[1, 1]
    q = counts.set_index("run").loc[list(METH)]
    ax.bar(range(3), q.rms, color=[X, X, P], edgecolor=[X, "white", P], width=0.6)
    ax.set_xticks(range(3), METH)
    ax.patches[1].set_hatch("///")
    ax.set(ylabel="Post-capture RMS (mm)")
    figure_key(f, axs, [ref, *hs, handle(C, "Capture", "--")], 6)
    save(f, "capture_10kg")
