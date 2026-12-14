"""Fixed paired capture stress tests for the unmodified controller comparison."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "stress_results"
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from simulation.capture import CAPTURE_ROBOT, COLS, circle_capture, metrics, simulate
from torque_mpc import TorqueMPC

METHODS = ("PABTA", "OSQP MPC", "Computed torque", "Fixed-weight torque")
BASE_STALL = 54.2460596133


def scenarios():
    """A short one-factor design around each declared operating point."""
    cases = []

    def add(
        key,
        family,
        mass,
        *,
        att=1.0,
        rate=0.25,
        stall_fraction=1.0,
        contact=0.01,
        noise=0.0,
        radius=0.02,
        period=8.0,
        lateral=0.0,
        axial=0.25,
        iters=4000,
        seed=36001,
    ):
        cases.append(
            dict(
                id=key,
                family=family,
                mass=mass,
                att=att,
                rate=rate,
                stall_fraction=stall_fraction,
                contact=contact,
                noise=noise,
                radius=radius,
                period=period,
                axial=axial,
                lateral=lateral,
                iters=iters,
                seed=seed,
                end=15.0,
                capture=4.0,
            )
        )

    for mass in (10.0, 40.0, 75.0):
        for attitude in (0.25, 0.5, 1.0):
            add(f"att_{mass:g}_{attitude:g}", "Attitude budget", mass, att=attitude)
    for mass in (10.0, 45.0, 85.0):
        for speed in (0.003, 0.015, 0.03):
            add(
                f"impact_{mass:g}_{speed:g}",
                "Capture impulse",
                mass,
                contact=speed,
                radius=0.014,
                period=11.0,
            )
    for torque in (1.0, 0.55):
        for noise in (0.0, 0.15):
            add(
                f"motor_{torque:g}_{noise:g}",
                "Actuator and sensing",
                10.0,
                stall_fraction=torque,
                noise=noise,
                period=6.0,
                seed=36009,
            )
    for rate in (0.15, 0.25, 0.5):
        add(
            f"rate_{rate:g}", "Joint rate limit", 60.0, att=0.5, rate=rate, radius=0.016
        )
    add(
        "known_circle_10kg",
        "Prior demonstration",
        10.0,
        att=5.0,
        period=6.0,
        iters=40000,
    )
    return cases


def load_settings():
    mpc = tuple(json.loads((HERE / "protocol.json").read_text())["chosen"])
    old = json.loads((ROOT / "data/heldout/frozen_baselines.json").read_text())[
        "parameters"
    ]
    return dict(
        mpc=mpc, fixed=old["Fixed-weight torque"][0], computed=old["Computed torque"]
    )


def episode(job):
    s, method, cfg = job
    start, t, ref, p = circle_capture(
        s["mass"], end=s["end"], period=s["period"], radius=s["radius"]
    )
    plant = (start, t, ref, (p[0], s["axial"], s["lateral"], p[3]))
    lim = (BASE_STALL * s["stall_fraction"], 8.0, s["rate"], s["att"])
    ctrl = TorqueMPC(*cfg["mpc"]) if method == "OSQP MPC" else None
    beta, damping = None, 0.03
    if method == "Computed torque":
        beta, damping = cfg["computed"]
    if method == "Fixed-weight torque":
        beta = cfg["fixed"]
    # The 10 kg demonstration uses a 0.245 rad/s internal speed target.
    target = 0.245 if s["id"] == "known_circle_10kg" else s["rate"]
    h, event = simulate(
        CAPTURE_ROBOT,
        plant,
        tc=s["capture"],
        contact=s["contact"],
        method=method,
        limits=lim,
        iters=s["iters"],
        rate_target=target,
        noise=s["noise"],
        seed=s["seed"],
        beta=beta,
        damping=damping,
        torque_policy=ctrl,
    )
    post = h[h[:, 0] >= s["capture"] - 1e-9]
    torque = post[:, 15:18]
    rate = post[:, 9:12]
    directional = np.where(torque >= 0, post[:, 21:24], -post[:, 18:21])
    use = np.abs(torque) / directional
    row = dict(**s, method=method, rate_target=target, **metrics(h, lim, s["capture"]))
    row.update(
        tracking_ok=bool(row["rms"] <= 2 and row["final"] <= 2),
        rms_before_mm=float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (
                            h[h[:, 0] < s["capture"], 1:3]
                            - h[h[:, 0] < s["capture"], 3:5]
                        )
                        ** 2,
                        axis=1,
                    )
                )
            )
            * 1000
        ),
        sampled_abs_mech_work_j=float(
            np.trapezoid(np.sum(np.abs(torque * rate), axis=1), post[:, 0])
        ),
        sampled_peak_mech_power_w=float(np.abs(torque * rate).sum(axis=1).max()),
        sampled_near_motor_limit_fraction=float((np.max(use, axis=1) >= 0.98).mean()),
        fallbacks=0 if ctrl is None else sum(bool(r[-1]) for r in ctrl.diagnostics),
    )
    return row, h, event


def audit_pre_capture(histories, cases):
    for case in cases:
        traces = [histories[f'{case["id"]}_{method}'] for method in METHODS]
        pref = traces[0]
        before = pref[:, 0] <= case["capture"] + 1e-9
        for measured in traces[1:]:
            assert np.array_equal(pref[:, :3], measured[:, :3])
            assert np.array_equal(pref[before, :12], measured[before, :12])


def summarize(frame):
    failures = (
        "full_pass",
        "tracking_ok",
        "attitude_ok",
        "speed_ok",
        "accel_ok",
        "torque_ok",
    )
    raw = frame[frame.family != "Prior demonstration"]
    rows = []
    for family in ["All new", *raw.family.unique()]:
        group = raw if family == "All new" else raw[raw.family == family]
        for m in METHODS:
            a = group[group.method == m]
            rows.append(
                dict(
                    family=family,
                    method=m,
                    episodes=len(a),
                    median_rms_mm=a.rms.median(),
                    median_peak_att_deg=a.attitude.median(),
                    median_peak_speed_rad_s=a.speed.median(),
                    max_accel_rad_s2=a.accel.max(),
                    **{k: int(a[k].sum()) for k in failures},
                )
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    options = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    cases = scenarios()
    cfg = load_settings()
    manifest = OUT / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                candidates=cases,
                methods=METHODS,
                settings=cfg,
                controller_step_s=0.02,
                rk4_substeps=8,
                thresholds=dict(
                    rms_mm=2.0,
                    final_mm=2.0,
                    accel_rad_s2=4.0,
                    attitude_and_rate="case settings",
                    applied_torque="speed-dependent motor envelope",
                ),
                primary="all-criteria passes on all 25 new cases",
                secondary="executed attitude, tracking, speed, acceleration and torque compliance by family",
                showcase_rule="Report prior demonstration separately. Rank new cases by original PABTA-only full pass, then all PABTA passes with MPC failure. For tied cases select lower PABTA peak angle.",
                scoring_window="post-attachment only with shared pre-attachment trajectory",
            ),
            indent=2,
        )
    )
    print(
        "Protocol written before evaluation",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
        flush=True,
    )
    jobs = [(case, m, cfg) for case in cases for m in METHODS]
    rows, histories, impulses = [], {}, {}
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        for i, (r, h, e) in enumerate(pool.map(episode, jobs, chunksize=1), 1):
            key = f'{r["id"]}_{r["method"]}'
            rows.append(r)
            histories[key] = h
            impulses[key] = e
            print(
                i,
                len(jobs),
                key,
                round(r["rms"], 3),
                round(r["attitude"], 3),
                r["full_pass"],
                flush=True,
            )
    audit_pre_capture(histories, cases)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "episodes.csv", index=False)
    summarize(frame).to_csv(OUT / "summary.csv", index=False)
    np.savez_compressed(OUT / "histories.npz", columns=COLS, **histories)
    (OUT / "capture_states.json").write_text(json.dumps(impulses, indent=2))


if __name__ == "__main__":
    main()
