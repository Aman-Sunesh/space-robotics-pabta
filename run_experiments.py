"""Run the report's 10 kg circular capture experiment."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulation.capture import (
    CAPTURE_ROBOT,
    COLS,
    DT,
    OUT_DATA,
    ROBOT,
    circle_capture,
    metrics,
    simulate,
)


def run_capture():
    folder = OUT_DATA / "capture"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    history = {}
    captures = {}

    def run(
        name,
        scenario,
        method="PABTA",
        limits=(54.2460596133, 8.0, 0.25, 1.0),
        robot=ROBOT,
        tc=None,
        sub=8,
        **cfg,
    ):
        a, event = simulate(
            robot, scenario, tc=tc, method=method, limits=limits, sub=sub, **cfg
        )
        row = dict(
            run=name,
            method=method,
            mass=scenario[3][0],
            axial=scenario[3][1],
            lateral=scenario[3][2],
            inertia=scenario[3][3],
            seconds=scenario[1][-1],
            rate_limit=limits[2],
            att_limit=limits[3],
            stall=limits[0],
            no_load=limits[1],
            rk4_step_ms=1000 * DT / sub,
            **cfg,
            **metrics(a, limits, tc or 0.0),
        )
        rows.append(row)
        history[name] = a
        if event:
            captures[name] = event
        print(
            name,
            round(row["rms"], 3),
            round(row["attitude"], 4),
            round(row["speed"], 4),
            row["full_pass"],
            flush=True,
        )

    demo = (54.2460596133, 8.0, 0.25, 5.0)
    for method in ("Xu", "Xu + RLS", "PABTA"):
        run(
            method,
            circle_capture(),
            method,
            demo,
            CAPTURE_ROBOT,
            tc=4.0,
            iters=40000,
            rate_target=0.245,
        )
    for sub in (4, 16, 32):
        run(
            f"rk{sub}",
            circle_capture(),
            limits=demo,
            robot=CAPTURE_ROBOT,
            tc=4.0,
            iters=40000,
            rate_target=0.245,
            sub=sub,
        )
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (folder / "episodes.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (folder / "capture.json").write_text(json.dumps(captures, indent=2))
    np.savez_compressed(folder / "histories.npz", columns=COLS, **history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("capture",))
    parser.parse_args()
    run_capture()
