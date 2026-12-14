"""Check the 12 kg capture with progressively finer RK4 substeps."""

import argparse
import csv
import json
import platform
from pathlib import Path
import sys

import numba
import numpy
import osqp
import pandas
import scipy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("refinement_12kg.csv"))
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo / "open_mpc"))
    import confirm_capture as cc

    manifest = json.loads((cc.OUT / "confirmatory_cases.json").read_text())
    case = next(row for row in manifest if row["id"] == "c01p2_0.05")
    assert (
        case["mass"] == 12 and case["path"] == "Circle" and case["attitude_cap"] == 0.05
    )
    settings = json.loads((cc.OUT / "frozen_settings.json").read_text())["parameters"]
    fields = (
        "id",
        "method",
        "rms",
        "final",
        "attitude",
        "speed",
        "accel",
        "motor_excess",
        "native_solver_fallbacks",
        "full_pass",
    )
    extra = dict(
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        pandas=pandas.__version__,
        numba=numba.__version__,
        osqp=osqp.__version__,
    )
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("substeps", "step_ms", *fields, *extra))
        writer.writeheader()
        for substeps in (8, 16, 32, 64):
            # The integration substep is the only parameter changed.
            cc.SUBSTEPS = substeps
            for method in ("PABTA", "OSQP MPC"):
                result, *_ = cc.evaluate(case, method, settings.get(method, ()))
                row = dict(
                    substeps=substeps,
                    step_ms=1000 * cc.DT / substeps,
                    **{name: result[name] for name in fields},
                    **extra
                )
                writer.writerow(row)
                f.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
