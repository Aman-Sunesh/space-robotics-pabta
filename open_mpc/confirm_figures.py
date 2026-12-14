"""Plot the matched captures and tracking–attitude comparison."""

import numpy as np
import pandas as pd

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from confirm_capture import METHODS, OUT, ROOT
from plots.report_figures import C, K, P, R, V, X, figure_key, handle, plt, sub

FIGURES = ROOT / "report/generated"
COLORS = dict(zip(METHODS, (P, V, "#798a9b", K, X, "#816444", "#808080")))
STYLES = dict(zip(METHODS, ("-", "--", ":", "-.", "-", "--", ":")))
LABELS = {
    "Xu + RLS": "Xu + RLS",
    "Computed torque": "Computed torque",
    "Fixed-weight torque": "Fixed-weight torque",
    "OSQP MPC": "Torque MPC",
}


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", dpi=600)
    plt.close(fig)


def case_selection(frame):
    full = frame.pivot(index="id", columns="method", values="full_pass")
    pabta = full.index[full.PABTA & ~full["OSQP MPC"]].tolist()
    mpc = full.index[~full.PABTA & full["OSQP MPC"]].tolist()
    heavy = frame[(frame.method == "PABTA") & (frame.mass == 85)].id
    both_miss = full.index[
        ~full.PABTA & ~full["OSQP MPC"] & full.index.isin(heavy)
    ].tolist()
    ids = ([pabta[0]] if pabta else []) + ([mpc[0]] if mpc else [])
    if len(ids) < 2 and both_miss:
        ids.append(both_miss[0])
    return ids or ["c03p1_0.05"]


def time_series(frame):
    ids = case_selection(frame)
    fig, axes = sub(3, len(ids), h=4.05, w=7.16 if len(ids) > 1 else 3.5, sharex="col")
    metadata = []
    with np.load(OUT / "confirmatory_trajectories.npz") as files:
        for case_id, column in zip(ids, axes.T):
            subframe = frame[frame.id == case_id].set_index("method")
            row = subframe.loc["PABTA"]
            selected = column[0]
            selected.set_title(
                f"{row.mass:g} kg {row.path.lower()} · ±{row.attitude_cap:g}°"
            )
            tc = row.capture
            metadata.append(
                dict(
                    id=case_id,
                    mass_kg=row.mass,
                    path=row.path,
                    capture_s=tc,
                    attitude_deg=row.attitude_cap,
                    pabta_pass=bool(row.full_pass),
                    mpc_pass=bool(subframe.loc["OSQP MPC"].full_pass),
                )
            )
            shared = files[f"{case_id}_PABTA"]
            pre = shared[:, 0] <= tc + 1e-9
            post = shared[:, 0] >= tc - 1e-9
            for method in ("PABTA", "OSQP MPC"):
                data = files[f"{case_id}_{method}"]
                e = np.linalg.norm(data[:, 1:3] - data[:, 3:5], axis=1) * 1000.0
                measures = (
                    e,
                    data[:, 5],
                    np.maximum(data[:, 29] / 0.25, data[:, 30] / 4.0),
                )
                for ax, values in zip(column, measures):
                    if method == "PABTA":
                        trace = values.copy()
                        if ax == column[2]:
                            trace[-post.sum() :] = (
                                np.nan
                            )  # The impact interval is the start of post-capture.
                        ax.plot(data[pre, 0], trace[pre], color=R, lw=1.1)
                    ax.plot(
                        data[post, 0],
                        values[post],
                        color=COLORS[method],
                        ls=STYLES[method],
                        zorder=5 if method == "PABTA" else 4,
                    )
            column[1].axhline(row.attitude_cap, color=R, ls=":", lw=0.8)
            column[1].axhline(-row.attitude_cap, color=R, ls=":", lw=0.8)
            column[2].axhline(1.0, color=R, ls=":", lw=0.8)
            for ax in column:
                ax.axvline(tc, color=C, ls="--", lw=0.9)
                ax.set_xlim(0.0, row.duration)
            column[-1].set_xlabel("Time (s)")
    for ax, label in zip(
        axes[:, 0],
        ("Tracking error (mm)", "Base angle (deg)", "Joint limit utilization"),
    ):
        ax.set_ylabel(label)
    figure_key(
        fig,
        axes,
        [
            handle(P, "PABTA"),
            handle(V, "Torque MPC", "--"),
            handle(R, "Shared approach"),
            handle(C, "Capture", "--"),
            handle(R, "Limit", ":"),
        ],
        ncol=5 if len(ids) > 1 else 3,
    )
    save(fig, "matched_capture_base")
    pd.DataFrame(metadata).to_csv(FIGURES / "plotted_cases.csv", index=False)


def tradeoff(frame):
    fig, axes = sub(1, 2, h=2.66, sharex=True, sharey=True)
    labels = METHODS[:6]
    marks = ("o", "s", "D", "^", "x", "+")
    for ax, (cap, data) in zip(axes[0], frame.groupby("attitude_cap")):
        ax.axhline(1.0, color=R, ls=":", lw=0.8)
        ax.axvline(2.0, color=R, ls=":", lw=0.8)
        for method, mark in zip(labels, marks):
            d = data[data.method == method]
            ax.scatter(
                d.rms,
                d.attitude / d.attitude_cap,
                marker=mark,
                s=13,
                color=COLORS[method],
                linewidths=0.65,
                alpha=0.88,
                zorder=5 if method == "PABTA" else 4,
            )
        ax.set(
            title=f"±{cap:g}°",
            xscale="log",
            yscale="log",
            xlabel="Post-capture tracking RMS (mm)",
        )
    axes[0, 0].set_ylabel("Peak attitude / limit")
    handles = [
        handle(COLORS[m], LABELS.get(m, m), "", mk) for m, mk in zip(labels, marks)
    ]
    handles.append(handle(R, "Threshold", ":"))
    figure_key(fig, axes, handles, ncol=7)
    save(fig, "tracking_attitude")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(OUT / "confirmatory_episodes.csv")
    time_series(frame)
    tradeoff(frame)


if __name__ == "__main__":
    main()
