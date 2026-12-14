"""Regenerate the report's main tables and figures from saved data."""

from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plots import report_figures


def run(script):
    subprocess.run([sys.executable, "-B", str(ROOT / script)], cwd=ROOT, check=True)


def main():
    generated = ROOT / "report/generated"
    generated.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(
        ROOT / "open_mpc/confirmatory_capture/confirmatory_episodes.csv"
    )
    columns = [
        "tracking_ok",
        "attitude_ok",
        "speed_ok",
        "torque_ok",
        "accel_ok",
        "full_pass",
    ]
    counts = scores.groupby("method")[columns].sum()
    expected = {
        "Xu": 8,
        "Xu + RLS": 6,
        "Computed torque": 18,
        "OSQP MPC": 21,
        "Fixed-weight torque": 22,
        "PABTA": 22,
        "No attitude objective": 0,
    }
    assert counts.full_pass.to_dict() == expected
    assert scores.groupby("method").size().eq(48).all()
    counts.to_csv(generated / "full_maneuver_counts.csv")
    refinement = pd.read_csv(ROOT / "validation/refinement_12kg.csv")
    refinement[["substeps", "step_ms", "method", "accel", "full_pass"]].to_csv(
        generated / "refinement_12kg_table.csv", index=False
    )
    run("report/score_short_windows.py")
    run("open_mpc/confirm_results.py")
    run("open_mpc/confirm_figures.py")
    report_figures.architecture()
    report_figures.capture_figures()
    for script in (
        "plot_system",
        "plot_integration",
        "plot_48kg_ellipse",
        "compare_circle_and_ellipse",
        "add_capture_inset",
    ):
        run(f"plots/{script}.py")
    print(counts.to_string())


if __name__ == "__main__":
    main()
