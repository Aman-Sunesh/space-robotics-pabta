"""Run the finer closed-loop study and an independent fixed-input integrator check."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulation.capture import CAPTURE_ROBOT, COLS, DT, OUT_DATA
from simulation.capture import circle_capture, metrics, rhs, simulate


def dop853(z, tau, C, k, H, stall, nl, sub):
    def derivative(t, state):
        dz, ap, _, _ = rhs(state[:7], tau, C, k, H, stall, nl)
        return np.r_[dz, ap @ state[4:7]]

    result = solve_ivp(
        derivative,
        (0, DT),
        np.r_[z, 0.0],
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
        max_step=0.0025,
        dense_output=True,
    )
    if not result.success:
        raise RuntimeError(result.message)
    sample = result.sol(np.linspace(0, DT, max(sub, 32) + 1)).T
    points = []
    for s in sample:
        dz, a, l, h = rhs(s[:7], tau, C, k, H, stall, nl)
        points.append(np.r_[s[0], s[4:7], dz[4:], a, np.maximum(l - a, a - h)])
    return result.y[:7, -1], result.y[7, -1], np.asarray(points)


def run():
    out = OUT_DATA / "convergence"
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(
        tc=4.0, limits=(54.2460596133, 8.0, 0.25, 5.0), rate_target=0.245, iters=40000
    )
    case = circle_capture()
    history = {}
    results = []

    def replay(name, sub, stepper=None, fixed=None, record=None):
        a, _ = simulate(
            CAPTURE_ROBOT,
            case,
            sub=sub,
            stepper=stepper,
            fixed_commands=fixed,
            save_commands=record,
            **settings,
        )
        mode = "Closed loop" if fixed is None else "Fixed command"
        row = dict(
            run=name,
            mode=mode,
            substeps=sub,
            rk4_step_ms=1000 * DT / sub if stepper is None else np.nan,
            integrator="RK4" if stepper is None else "DOP853",
            **metrics(a, settings["limits"], 4.0),
        )
        history[name] = a
        results.append(row)
        print(name, row["rms"], row["attitude"], flush=True)

    requests = []
    replay("closed_dop853", 64, dop853, record=requests)
    for sub in (64, 128):
        replay(f"closed_rk{sub}", sub)
    with np.load(OUT_DATA / "capture/histories.npz") as old:
        for key, sub in (("rk4", 4), ("PABTA", 8), ("rk16", 16), ("rk32", 32)):
            name = f"closed_rk{sub}"
            history[name] = old[key]
            results.append(
                dict(
                    run=name,
                    mode="Closed loop",
                    integrator="RK4",
                    substeps=sub,
                    rk4_step_ms=1000 * DT / sub,
                    **metrics(history[name], settings["limits"], 4.0),
                )
            )
    replay("fixed_dop853", 64, dop853, fixed=requests)
    for sub in (4, 8, 16, 32, 64, 128):
        replay(f"fixed_rk{sub}", sub, fixed=requests)
    for r in results:
        a = history[r["run"]]
        b = history["closed_dop853" if r["mode"] == "Closed loop" else "fixed_dop853"]
        r["pos_max_diff_mm"] = float(
            np.linalg.norm(a[:, 3:5] - b[:, 3:5], axis=1).max() * 1000
        )
        r["angle_max_diff_deg"] = float(np.abs(a[:, 5] - b[:, 5]).max())
        r["rms_diff_mm"] = r["rms"] - metrics(b, settings["limits"], 4.0)["rms"]
        r["peak_att_diff_deg"] = (
            r["attitude"] - metrics(b, settings["limits"], 4.0)["attitude"]
        )
    pd.DataFrame(results).to_csv(out / "episodes.csv", index=False)
    np.savez_compressed(
        out / "histories.npz", columns=COLS, logged_requests=requests, **history
    )
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                settings,
                rtol=1e-12,
                atol=1e-14,
                max_step_s=0.0025,
                fixed_command_source="closed_dop853 commanded torques before plant saturation",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
