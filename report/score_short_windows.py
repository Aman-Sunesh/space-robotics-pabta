"""Score the report's exploratory post-capture windows from saved trajectories."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("open_mpc/confirmatory_capture")
WINDOWS = (0.24, 1.0)


def score_windows(episodes, trajectories):
    results = []
    columns = list(trajectories["columns"])
    for row in episodes.itertuples(index=False):
        h = trajectories[f"{row.id}_{row.method}"]
        i = np.flatnonzero(np.isclose(h[:, 0], row.capture, atol=1e-9, rtol=0))[0]
        for window in WINDOWS:
            j = i + round(window / 0.02)
            samples = h[i : j + 1]
            stages = h[i:j]
            assert np.isclose(samples[-1, 0] - samples[0, 0], window)
            square = np.square(samples[:, 1:3] - samples[:, 3:5]).sum(axis=1)
            rms = 1000 * np.sqrt(np.trapezoid(square, x=samples[:, 0]) / window)
            attitude, speed, accel, torque = (
                float(stages[:, columns.index(name)].max())
                for name in (
                    "stage_att",
                    "stage_speed",
                    "stage_accel",
                    "stage_motor_excess",
                )
            )
            passed = (
                rms <= 2
                and attitude <= row.attitude_cap
                and speed <= row.rate_cap
                and accel <= 4
                and torque <= 1e-9
            )
            results.append(
                dict(
                    id=row.id,
                    method=row.method,
                    window_s=window,
                    rms_mm=rms,
                    attitude_deg=attitude,
                    speed_rad_s=speed,
                    acceleration_rad_s2=accel,
                    motor_excess_nm=torque,
                    passed=passed,
                )
            )
    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "report/generated")
    args = parser.parse_args()
    episodes = pd.read_csv(ROOT / DATA / "confirmatory_episodes.csv")
    with np.load(ROOT / DATA / "confirmatory_trajectories.npz") as trajectories:
        scores = score_windows(episodes, trajectories)
    counts = scores.pivot_table(
        index="method", columns="window_s", values="passed", aggfunc="sum"
    )
    counts.columns = ["first_240_ms", "first_1_s"]
    counts["full_11_s"] = episodes.groupby("method").full_pass.sum()
    expected = {
        "Xu": [26, 12, 8],
        "Xu + RLS": [14, 10, 6],
        "Computed torque": [27, 26, 18],
        "OSQP MPC": [27, 27, 21],
        "Fixed-weight torque": [32, 30, 22],
        "PABTA": [33, 31, 22],
    }
    for name, values in expected.items():
        assert counts.loc[name].tolist() == values, (name, counts.loc[name].tolist())
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "short_window_per_case.csv", index=False)
    counts.to_csv(args.out / "short_window_counts.csv")
    print(counts.to_string())


if __name__ == "__main__":
    main()
