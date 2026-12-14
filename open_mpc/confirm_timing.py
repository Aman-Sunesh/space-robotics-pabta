"""Serial, deadline-aware timing on fixed confirmation inputs."""

import argparse
import importlib.metadata
import platform
from time import perf_counter

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from confirm_capture import (
    CONTROL_COLS,
    DEADLINE,
    METHODS,
    OUT,
    evaluate,
    read_json,
    write_json,
)

import numpy as np
import pandas as pd

IDS = ("c01p01_0.05", "c02p01_0.25", "c06p02_0.05", "c04p01_0.25")


def prepare():
    write_json(
        OUT / "timing_plan.json",
        dict(
            ids=IDS,
            warmup="Run first selected case once per method",
            rotate_method_order=True,
            control_deadline_ms=DEADLINE,
            timer="Starts after observation and immediately before estimation and control. Stops before wrapper, plant, timing log and fallback.",
            scope="Serial replay of four already-counted cases. Cold refers to the first post-capture control call of each case with no solver setup. Warm C/Python imports and JIT.",
        ),
    )
    print("Timing subset frozen", IDS, flush=True)


def run():
    plan = read_json(OUT / "timing_plan.json")
    assert tuple(plan["ids"]) == IDS
    # Canonical manifest IDs store the phase index without zero padding.
    order = []
    for item in plan["ids"]:
        cell, rest = item.split("p")
        phase, cap = rest.split("_")
        order.append(f"{cell}p{int(phase)}_{cap}")
    cases = {case["id"]: case for case in read_json(OUT / "confirmatory_cases.json")}
    settings = read_json(OUT / "frozen_settings.json")["parameters"]
    scores = pd.read_csv(OUT / "confirmatory_episodes.csv").set_index(["id", "method"])
    for method in METHODS:
        evaluate(cases[order[0]], method, settings.get(method, ()), timing=True)
    raw, replay = [], []
    for i, case_id in enumerate(order):
        case = cases[case_id]
        for method in (*METHODS[i:], *METHODS[:i]):
            begin = perf_counter()
            row, _, control, _, diag, _ = evaluate(
                case, method, settings.get(method, ()), timing=True
            )
            wall = (perf_counter() - begin) * 1000.0
            post = control[:, 0] >= case["capture"]
            times = control[post, CONTROL_COLS.index("elapsed_ms")]
            late = control[post, CONTROL_COLS.index("late")].astype(bool)
            nonfinite = control[post, CONTROL_COLS.index("nonfinite")].astype(bool)
            assert len(times) == 550 and np.array_equal(late, times > DEADLINE)
            original = scores.loc[(case_id, method)]
            any_late = control[:, CONTROL_COLS.index("late")].astype(bool)
            if not any_late.any():
                assert np.isclose(row["rms"], original.rms, rtol=1e-9, atol=1e-11)
                assert row["full_pass"] == original.full_pass
            if diag.size:
                assert len(diag) == len(times)
            for j, (t, ms, missed, failed) in enumerate(
                zip(control[post, 0], times, late, nonfinite)
            ):
                raw.append(
                    dict(
                        id=case_id,
                        method=method,
                        t=t,
                        phase="cold" if j == 0 else "warm",
                        elapsed_ms=ms,
                        late=missed,
                        nonfinite=failed,
                        solver_fallback=bool(diag[j, 4]) if diag.size else False,
                        osqp_status=int(diag[j, 5]) if diag.size else np.nan,
                        mpc_internal_ms=diag[j, 1] if diag.size else np.nan,
                    )
                )
            row.update(
                episode_total_wall_ms=wall,
                episode_control_wall_ms=float(
                    control[:, CONTROL_COLS.index("elapsed_ms")].sum()
                ),
                precapture_deadline_misses=int(any_late[~post].sum()),
                original_full_pass=bool(original.full_pass),
            )
            row["episode_outside_control_wall_ms"] = (
                wall - row["episode_control_wall_ms"]
            )
            replay.append(row)
            print(case_id, method, int(late.sum()), "late", flush=True)
    sample = pd.DataFrame(raw)
    sample.to_csv(OUT / "serial_calls.csv", index=False)
    pd.DataFrame(replay).to_csv(OUT / "serial_deadline_replays.csv", index=False)
    summary = []
    for method, d in sample.groupby("method", sort=False):
        for phase, data in (("all", d), *d.groupby("phase", sort=False)):
            summary.append(
                dict(
                    method=method,
                    phase=phase,
                    calls=len(data),
                    median_ms=data.elapsed_ms.median(),
                    p99_ms=data.elapsed_ms.quantile(0.99),
                    max_ms=data.elapsed_ms.max(),
                    deadline_misses=int(data.late.sum()),
                    solver_fallbacks=int(data.solver_fallback.sum()),
                    nonfinite=int(data.nonfinite.sum()),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "serial_summary.csv", index=False)
    write_json(
        OUT / "environment.json",
        dict(
            python=platform.python_version(),
            os=platform.platform(),
            cpu=platform.processor(),
            dependencies={
                m: importlib.metadata.version(m)
                for m in (
                    "numpy",
                    "scipy",
                    "pandas",
                    "numba",
                    "llvmlite",
                    "matplotlib",
                    "osqp",
                    "pillow",
                )
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    prepare() if args.plan else run()
