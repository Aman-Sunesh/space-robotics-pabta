"""Matched capture tests for the design objective of original PABTA."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_benchmark import BASE_STALL, METHODS

import numpy as np
import pandas as pd
from simulation.capture import COLS, DT, ROBOT, initial, metrics, plant, simulate
from torque_mpc import TorqueMPC

OUT = Path(__file__).resolve().parent / "mission_results"
CONTROLLERS = (*METHODS, "Xu")
DIAGNOSTICS = ("Fixed payload", "No attitude objective", "Exact witness")
ALL_METHODS = (*CONTROLLERS, *DIAGNOSTICS)
GATES = ("tracking_ok", "attitude_ok", "speed_ok", "accel_ok", "torque_ok", "full_pass")


def reference_case(case):
    t = DT * np.arange(round(case["duration"] / DT) + 1)
    duration = case["period"]
    # Start from rest without a reference jump. The approach accelerates to
    # the prescribed orbit speed over the first two seconds.
    blend = 2.0
    s = np.minimum(t / blend, 1.0)
    rate = 2 * np.pi / duration
    phase = rate * (blend * (s**3 - 0.5 * s**4) + np.maximum(t - blend, 0.0))
    speed = rate * (3 * s**2 - 2 * s**3)
    acceleration = rate * (6 * s - 6 * s**2) / blend
    unit = np.column_stack((np.cos(phase), np.sin(phase)))
    tangent = np.column_stack((-unit[:, 1], unit[:, 0]))
    axes = case["radius"] * np.array([1.0, 1.0 if case["path"] == "Circle" else 0.5])
    state = initial(ROBOT, np.asarray(case["pose"]), np.zeros(3), np.zeros(2))
    z, matrix, tip, momentum, _, origin, _ = state
    xy0 = origin + plant(z, matrix, tip, momentum)[4]
    refs = np.hstack(
        (
            xy0 + (unit - unit[0]) * axes,
            tangent * speed[:, None] * axes,
            (tangent * acceleration[:, None] - unit * speed[:, None] ** 2) * axes,
        )
    )
    return state, t, refs, (case["mass"], case["axial"], 0.0, case["inertia"])


def evaluate(job, control_timings=None):
    case, method, frozen = job
    limits = (BASE_STALL, 8.0, case["rate_cap"], case["attitude_cap"])
    kwargs = {}
    mpc = TorqueMPC(*frozen["mpc"]) if method == "OSQP MPC" else None
    if method == "Computed torque":
        kwargs["beta"], kwargs["damping"] = frozen["computed"]
    if method == "Fixed-weight torque":
        kwargs["beta"] = frozen["fixed"]
    if method == "No attitude objective":
        kwargs.update(beta=0.0, att_pen=0.0)
    history, event = simulate(
        ROBOT,
        reference_case(case),
        tc=case["capture"],
        contact=case["contact"],
        method=method,
        limits=limits,
        noise=case["noise"],
        seed=case["seed"],
        iters=4000,
        torque_policy=mpc,
        control_timings=control_timings,
        **kwargs,
    )
    scored = metrics(history, limits, case["capture"])
    scored["tracking_ok"] = scored["rms"] <= 2.0 and scored["final"] <= 2.0
    scored["fallback_updates"] = (
        0 if mpc is None else sum(bool(r[-1]) for r in mpc.diagnostics)
    )
    return dict(**case, method=method, **scored), history, event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=7)
    options = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    settings = manifest["fixed_settings"]
    rows, histories, events = [], {}, {}
    jobs = [(case, method, settings) for case in cases for method in ALL_METHODS]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for i, (row, history, event) in enumerate(pool.map(evaluate, jobs), 1):
            key = f'{row["id"]}_{row["method"]}'
            rows.append(row)
            histories[key], events[key] = history, event
            print(
                i,
                len(jobs),
                key,
                round(row["rms"], 4),
                round(row["attitude"], 4),
                row["full_pass"],
                flush=True,
            )
    for case in cases:
        stem = case["id"]
        shared = histories[f"{stem}_PABTA"]
        before = shared[:, 0] <= case["capture"]
        for method in ALL_METHODS:
            other = histories[f"{stem}_{method}"]
            assert np.array_equal(shared[:, :3], other[:, :3])
            assert np.array_equal(shared[before, :12], other[before, :12])
            assert events[f"{stem}_{method}"] == events[f"{stem}_PABTA"]
    frame = pd.DataFrame(rows)
    witness = frame[frame.method == "Exact witness"].set_index("id").full_pass
    observed = frame[frame.method.isin(CONTROLLERS)].groupby("id").full_pass.any()
    frame["feasibility_established"] = frame.id.map(witness | observed)
    frame.to_csv(OUT / "episodes.csv", index=False)
    counts = []
    groups = (
        ("All 12", frame),
        ("±0.05°", frame[frame.attitude_cap == 0.05]),
        ("±0.25°", frame[frame.attitude_cap == 0.25]),
    )
    for group, data in groups:
        for method, method_data in data.groupby("method", sort=False):
            counts.append(
                dict(
                    group=group,
                    method=method,
                    cases=len(method_data),
                    confirmed_feasible=int(method_data.feasibility_established.sum()),
                    median_rms_mm=method_data.rms.median(),
                    median_peak_base_deg=method_data.attitude.median(),
                    **{gate: int(method_data[gate].sum()) for gate in GATES},
                )
            )
    pd.DataFrame(counts).to_csv(OUT / "summary.csv", index=False)
    np.savez_compressed(OUT / "histories.npz", columns=COLS, **histories)
    (OUT / "capture_states.json").write_text(
        json.dumps(events, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
