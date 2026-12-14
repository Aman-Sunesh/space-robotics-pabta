"""Plot the four-panel ellipse comparison from the saved confirmatory run."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plots.report_figures import (
    C,
    COL,
    METH,
    P,
    R,
    ST,
    X,
    curve,
    figure_key,
    handle,
    norm,
    plt,
    sub,
)


def main():
    data = ROOT / "open_mpc/confirmatory_capture"
    case = "c05p2_0.05"
    rows = (
        pd.read_csv(data / "confirmatory_episodes.csv")
        .query("id == @case")
        .set_index("method")
    )
    capture = rows.at["PABTA", "capture"]
    with np.load(data / "confirmatory_trajectories.npz") as raw:
        histories = {method: raw[f"{case}_{method}"] for method in METH}
    pabta = histories["PABTA"]
    t = pabta[:, 0]
    i = np.searchsorted(t, capture)
    before, after = slice(0, i + 1), slice(i, None)
    origin = pabta[0, 1:3]
    reference = 1000 * (pabta[:, 1:3] - origin)
    executed = {method: 1000 * (h[:, 3:5] - origin) for method, h in histories.items()}
    rms = {}
    for method, h in histories.items():
        np.testing.assert_array_equal(h[:, :3], pabta[:, :3])
        np.testing.assert_array_equal(h[before, :12], pabta[before, :12])
        rms[method] = np.sqrt(
            np.trapezoid(norm(h)[after] ** 2, t[after]) / (t[-1] - capture)
        )
        np.testing.assert_allclose(rms[method], rows.at[method, "rms"], rtol=1e-9)
        print(f"{method}: {rms[method]:.6f} mm")

    fig, axes = sub(2, 2, h=4.4)
    xy, error, attitude, bars = axes.flat
    xy.plot(*reference.T, color=R, ls=":", lw=1.45)
    xy.plot(*executed["Xu"][before].T, color=R, alpha=0.85)
    for method in METH:
        xy.plot(
            *executed[method][after].T,
            color=COL[method],
            ls=ST[method],
            lw=0.95,
            zorder=4 if method == "PABTA" else 3,
        )
    xy.scatter(
        *executed["PABTA"][i],
        s=21,
        facecolor="white",
        edgecolor=C,
        marker="D",
        zorder=6,
    )
    for tm in (2.0, 8.0, 11.0, 14.0):
        j = np.searchsorted(t, tm)
        line = executed["PABTA" if tm > capture else "Xu"]
        tail = line[j]
        head = tail + 11 * (line[j + 1] - tail)
        xy.annotate(
            "",
            xy=head,
            xytext=tail,
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=P if tm > capture else R),
        )
    xy.set(xlabel=r"$x-x(0)$ (mm)", ylabel=r"$y-y(0)$ (mm)", aspect="equal")

    for ax, read, label in (
        (error, norm, "Tracking error (mm)"),
        (attitude, lambda h: h[:, 5], "Base angle (deg)"),
    ):
        ax.plot(t[before], read(histories["Xu"])[before], color=R)
        for method, h in histories.items():
            curve(
                ax,
                t[after],
                read(h)[after],
                method,
                zorder=4 if method == "PABTA" else 3,
            )
        ax.axvline(capture, color=C, ls="--", lw=0.9)
        ax.set(
            xlim=(0, t[-1]), xticks=[0, 4, 8, 12, 16], xlabel="Time (s)", ylabel=label
        )
    chart = bars.bar(
        range(3),
        [rms[method] for method in METH],
        color=[X, X, P],
        edgecolor=[X, "white", P],
        width=0.6,
    )
    chart[1].set_hatch("///")
    bars.set(xticks=range(3), xticklabels=METH, ylabel="Post-capture RMS (mm)")
    figure_key(
        fig,
        axes,
        [
            handle(R, "Reference", ":"),
            handle(R, "Shared approach"),
            *[handle(COL[m], m, ST[m]) for m in METH],
            handle(C, "Capture", "--"),
        ],
        6,
    )
    out = ROOT / "report/generated"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "ellipse_48kg_capture_comparison.pdf", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
