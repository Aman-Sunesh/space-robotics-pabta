"""Replay the plotted shared failure with two separate interventions."""

import pandas as pd

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from confirm_capture import OUT, collect, read_json, save_runs
from confirm_figures import case_selection


def main():
    frame = pd.read_csv(OUT / "confirmatory_episodes.csv")
    outcomes = frame.pivot(index="id", columns="method", values="full_pass")
    ids = [
        key
        for key in case_selection(frame)
        if not (outcomes.at[key, "PABTA"] or outcomes.at[key, "OSQP MPC"])
    ]
    if not ids:
        return
    setup = read_json(OUT / "frozen_settings.json")["parameters"]
    cases = (
        case for case in read_json(OUT / "confirmatory_cases.json") if case["id"] in ids
    )
    jobs = [
        (case, ctrl, setup.get(ctrl, ()), change)
        for case in cases
        for ctrl in ("PABTA", "OSQP MPC")
        for change in ("True payload model", "Zero closing speed")
    ]
    save_runs("shared_failure_diagnostic", collect(jobs, 4, "Shared-failure diagnosis"))


if __name__ == "__main__":
    main()
