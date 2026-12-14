"""Run the matched continuous-capture benchmark and its diagnostics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stress_benchmark import BASE_STALL, ROOT

import numpy as np
import osqp
import pandas as pd
from mission_benchmark import reference_case
from simulation.capture import COLS, DT, ROBOT, metrics, simulate
from torque_mpc import TorqueMPC

HERE = Path(__file__).resolve().parent
OUT = HERE / "confirmatory_capture"
METHODS = (
    "PABTA",
    "OSQP MPC",
    "Fixed-weight torque",
    "Computed torque",
    "Xu",
    "Xu + RLS",
    "No attitude objective",
)
GRID = {
    "OSQP MPC": ((8, 0.5), (12, 0.5), (12, 2.0), (16, 1.0)),
    "Fixed-weight torque": ((0.01,), (0.10,), (0.40,), (1.0,)),
    "Computed torque": ((0.03, 0.08), (0.10, 0.08), (0.30, 0.08), (0.10, 0.15)),
}
CANDIDATES = ("PABTA", *GRID, "Xu", "Xu + RLS")
GATES = ("tracking_ok", "attitude_ok", "speed_ok", "torque_ok", "accel_ok", "full_pass")
POSE = [0.0, np.pi / 4, -5 * np.pi / 12, -np.pi / 3]
NO_LOAD = 8.0
SPEED = 0.25
ACCEL = 4.0
DEADLINE = 20.0
ITERATIONS = 4000
SUBSTEPS = 8
CONTROL_COLS = (
    "t",
    "theta",
    "q1",
    "q2",
    "q3",
    "omega",
    "u1",
    "u2",
    "u3",
    "x",
    "y",
    "vx",
    "vy",
    "req1",
    "req2",
    "req3",
    "tau1",
    "tau2",
    "tau3",
    "nonfinite",
    "late",
    "elapsed_ms",
)
MOTOR_COLS = ("t", "peak_motor_utilization", "fraction_stages_at_or_above_98pct")
MPC_COLS = (
    "index",
    "elapsed_ms",
    "iterations",
    "normalized_qp_violation",
    "fallback",
    "osqp_status",
)
SIGNAL_SCALES = np.r_[
    np.full(4, np.deg2rad(0.05)), 0.002, np.full(3, 0.005), 0.0005, 0.0005, 0.005, 0.005
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cases():
    physical = list(product(("Circle", "Ellipse"), (12.0, 48.0, 85.0)))
    profiles = (
        ("Near nominal", 0.004, 0.00, 0.00, False),
        ("Offset and inertia", 0.012, 0.035, 0.00, False),
        ("Noise and bias", 0.022, 0.16, 0.10, False),
        ("Delayed sensing", 0.032, 0.10, 0.06, True),
    )
    confirm, development = [], []
    for cell, (path, mass) in enumerate(physical):
        for phase_id, t in enumerate((3.0, 5.5, 8.0, 10.5)):
            profile_id = (phase_id + cell) % 4
            profile, contact, noise, bias, delay = profiles[profile_id]
            physical_id = f"c{cell+1:02d}p{phase_id+1}"
            # Cycle the mass distribution independently of the controller and the capture phase.
            offsets = (0.18, 0.23, 0.29, 0.34)
            inertias = (0.65, 1.0, 1.8, 2.75)
            axial = offsets[(phase_id + 2 * cell) % 4]
            multiple = inertias[(phase_id + 3 * cell + 1) % 4]
            for attitude in (0.05, 0.25):
                confirm.append(
                    make_case(
                        path,
                        mass,
                        t,
                        attitude,
                        physical_id,
                        profile,
                        contact,
                        noise,
                        bias,
                        delay,
                        axial,
                        multiple,
                        64100 + 10 * cell + phase_id,
                    )
                )
        development.append(
            make_case(
                path,
                mass,
                (3.8, 6.3, 9.1)[cell % 3],
                0.05 if cell % 2 == 0 else 0.25,
                f"d{cell+1:02d}",
                "Calibration",
                (0.009, 0.024, 0.016)[cell % 3],
                (0.025, 0.10, 0.07)[cell % 3],
                0.055 if cell % 2 else 0.0,
                cell in (2, 5),
                (0.205, 0.265, 0.315)[cell % 3],
                (0.85, 1.35, 2.30)[cell % 3],
                64300 + cell,
            )
        )
    return development, confirm


def make_case(
    path,
    mass,
    capture,
    attitude,
    physical_id,
    profile,
    contact,
    noise,
    bias,
    delay,
    axial,
    multiple,
    seed,
):
    return dict(
        id=f"{physical_id}_{attitude:g}",
        physical_id=physical_id,
        profile=profile,
        mass=mass,
        path=path,
        capture=capture,
        capture_phase_deg=((capture - 1.0) * 36.0) % 360.0,
        duration=capture + 11.0,
        attitude_cap=attitude,
        rate_cap=SPEED,
        pose=POSE,
        radius=0.02,
        period=10.0,
        axial=axial,
        inertia=0.5 * mass * 0.15**2 * multiple,
        inertia_multiple=multiple,
        contact=contact,
        noise=noise,
        bias=bias,
        delay=delay,
        seed=seed,
    )


def configure(method, setting, statuses):
    kwargs = {}
    controller = (
        TorqueMPC(*setting, statuses=statuses) if method == "OSQP MPC" else None
    )
    if method == "Computed torque":
        kwargs["beta"], kwargs["damping"] = setting
    elif method == "Fixed-weight torque":
        (kwargs["beta"],) = setting
    elif method == "No attitude objective":
        kwargs.update(beta=0.0, att_pen=0.0)
    return controller, kwargs


def score(history, controls, stages, case, limits, mpc):
    result = metrics(history, limits, case["capture"])
    select = history[:, 0] >= case["capture"] - 1e-9
    post = history[select]
    t = post[:, 0]
    tc = case["capture"]
    errors = np.linalg.norm(post[:, 1:3] - post[:, 3:5], axis=1) * 1000
    energy = np.cumsum((errors[1:] ** 2 + errors[:-1] ** 2) * DT * 0.5)
    running = np.r_[errors[0], np.sqrt(energy / (t[1:] - t[0]))]
    criteria = {
        "attitude": (post[:, 28], limits[3]),
        "speed": (post[:, 29], SPEED),
        "acceleration": (post[:, 30], ACCEL),
        "torque": (post[:, 31], 1e-9),
    }

    def first(values, limit):
        idx = np.flatnonzero(values > limit)
        return float(t[idx[0]]) if len(idx) else np.nan

    crossings = {label: first(values, cap) for label, (values, cap) in criteria.items()}
    permanent = dict(crossings)
    result.update(
        tracking_ok=result["rms"] <= 2 and result["final"] <= 2,
        tracking_rms_margin_mm=2 - result["rms"],
        terminal_margin_mm=2 - result["final"],
        attitude_margin_deg=limits[3] - result["attitude"],
        speed_margin_rad_s=SPEED - result["speed"],
        accel_margin_rad_s2=ACCEL - result["accel"],
        motor_margin_nm=-result["motor_excess"],
        peak_motor_use=float(stages[select, 1].max()),
        near_motor_limit_fraction=float(stages[select, 2].mean()),
        peak_attitude_use=result["attitude"] / limits[3],
        peak_speed_use=result["speed"] / SPEED,
        peak_accel_use=result["accel"] / ACCEL,
        first_running_rms_cross_s=first(running, 2.0),
    )
    if result["rms"] > 2:
        permanent["tracking RMS"] = float(t[-1])
    if result["final"] > 2:
        permanent["terminal error"] = float(t[-1])
    breaches = [
        (value, name) for name, value in permanent.items() if np.isfinite(value)
    ]
    result["first_failed_time_s"], result["first_failed_criterion"] = (
        min(breaches) if breaches else (np.nan, "None")
    )
    result.update(
        {f"first_{name}_breach_s": value for name, value in crossings.items()}
    )
    cpost = controls[controls[:, 0] >= tc - 1e-9]
    result["nonfinite_commands"] = int(cpost[:, CONTROL_COLS.index("nonfinite")].sum())
    result["deadline_fallbacks"] = int(cpost[:, CONTROL_COLS.index("late")].sum())
    result["native_solver_fallbacks"] = int(mpc[:, 4].sum()) if len(mpc) else 0
    vals = post[:-1, 35]
    finite = np.isfinite(vals)
    result["allocation_residual_over_tol"] = int((vals[finite] >= 1e-6).sum())
    result["allocation_residual_count"] = int(finite.sum())
    result["operational_pass"] = bool(
        result["full_pass"]
        and not any(
            result[name]
            for name in (
                "nonfinite_commands",
                "deadline_fallbacks",
                "native_solver_fallbacks",
            )
        )
    )
    return result


def evaluate(case, method, setting=(), diagnostic="", timing=False):
    limits = (BASE_STALL, NO_LOAD, SPEED, case["attitude_cap"])
    scenario = reference_case(case)
    capture_index = round(case["capture"] / DT)
    assert np.linalg.norm(scenario[2][capture_index, 2:4]) > 0.0
    rng = np.random.default_rng(case["seed"])
    errors = (
        rng.normal(size=(len(scenario[1]), 12)) * case["noise"]
        + case["bias"] * rng.choice([-1.0, 1.0], size=12)
    ) * SIGNAL_SCALES
    statuses = []
    policy, kwargs = configure(method, setting, statuses)
    accepted = np.zeros(3)
    control, stage = [], []

    def command_hook(index, time, obs, request, elapsed):
        nonlocal accepted
        nonfinite = not np.isfinite(request).all()
        late = bool(timing and elapsed > DEADLINE)
        if not (nonfinite or late):
            accepted = request
        control.append(
            np.r_[
                time,
                obs,
                request,
                accepted,
                nonfinite,
                late,
                elapsed if timing else np.nan,
            ]
        )
        return accepted

    def log_stages(index, time, speed, applied, rk):
        velocities = speed[None, :] if rk is None else np.vstack((speed, rk[:, 1:4]))
        torques = applied[None, :] if rk is None else np.vstack((applied, rk[:, 7:10]))
        # Motor power direction determines which side of the measured envelope applies.
        motoring = np.sign(torques) * velocities
        envelope = BASE_STALL * np.maximum(
            0.0, 1.0 - np.maximum(motoring, 0.0) / NO_LOAD
        )
        utilization = np.zeros_like(torques)
        np.divide(abs(torques), envelope, out=utilization, where=envelope > 0.0)
        stage.append(
            (time, utilization.max(), np.mean(utilization.max(axis=1) >= 0.98))
        )

    log, event = simulate(
        ROBOT,
        scenario,
        tc=case["capture"],
        contact=0.0 if diagnostic == "Zero closing speed" else case["contact"],
        method=method,
        iters=ITERATIONS,
        sub=SUBSTEPS,
        limits=limits,
        observation_error=errors,
        delay=case["delay"],
        reset_rls_at_capture=True,
        command_hook=command_hook,
        stage_log=log_stages,
        torque_policy=policy,
        diagnostic_model=diagnostic == "True payload model",
        **kwargs,
    )
    c, s = np.asarray(control), np.asarray(stage)
    m = (
        np.column_stack((policy.diagnostics, statuses))
        if policy is not None
        else np.empty((0, len(MPC_COLS)))
    )
    result = score(log, c, s, case, limits, m)
    result.update(
        case,
        method=method,
        setting=json.dumps(setting),
        diagnostic=diagnostic,
        capture_velocity_jump_m_s=event["velocity_jump"],
        capture_position_residual_m=event["position_residual"],
        capture_impulse_norm=float(np.linalg.norm(event["impulse"])),
    )
    return result, log, c, s, m, event


def worker(job):
    return evaluate(*job)


def collect(jobs, workers, phase):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(worker, jobs), 1):
            if i % 18 == 0 or i == len(jobs):
                print(phase, i, "/", len(jobs), flush=True)
            yield result


def freeze():
    OUT.mkdir(exist_ok=True)
    dev, confirm = cases()
    write_json(OUT / "development_cases.json", dev)
    write_json(OUT / "confirmatory_cases.json", confirm)
    source_checks = read_json(ROOT / "report/code-checksums.json")
    parent_sources = [ROOT / name for name in source_checks]
    protocol = dict(
        design="24 distinct physical captures crossed with both attitude targets. Four capture phases per mass and path pair, with disturbances rotated across phase.",
        reference="Single continuous periodic 20 mm Cartesian reference, 10 s period with a 2 s acceleration ramp. Capture occurs while moving. End at capture plus 11 s.",
        starting_pose_reason="Bare-arm link headings +45, -30 and -90 degrees selected from geometry. Same posture and reference for all payloads without dynamic or oracle search.",
        primary="All task criteria met on the unchanged timed reference. Each budget is a separate requirement applied to each physical capture. Both retained.",
        tracking_rms_mm=2.0,
        terminal_mm=2.0,
        attitude_deg=[0.05, 0.25],
        speed_rad_s=SPEED,
        accel_rad_s2=ACCEL,
        torque_slack_nm=1e-9,
        motor_stall_nm=BASE_STALL,
        motor_no_load_rad_s=NO_LOAD,
        scoring_window="capture sample through capture+11 s inclusive",
        control_s=DT,
        substeps=SUBSTEPS,
        integration="RK4",
        plant="ROBOT from simulation/capture.py",
        contact="Original rigid inelastic attachment with continuous positions and logged velocity jump. Impulse is not a finite acceleration sample.",
        observations="Paired deterministic noise and bias. Delayed profile uses previous observation from the second sample in each phase. Capture sample uses current observation.",
        deadline_policy="Primary physics replays are deterministic and use finite commands regardless of host time. Separate serial timing-replay holds the last finite accepted torque when compute exceeds 20 ms, subject to plant motor clipping.",
        solver_policy="Original PABTA/fixed use the returned finite projected iterate and log residuals above the native 1e-6 stop threshold. MPC retains its native clipped rate-damping fallback. A nonfinite request holds the prior accepted command. Fallback-free operational pass also reported separately.",
        original_pabta=dict(
            iterations=ITERATIONS, attitude_penalty=100, speed_penalty=100
        ),
        mpc=dict(
            qp="frozen local output prediction and hard motor bounds, soft attitude/rate/acceleration",
            osqp=osqp.__version__,
            eps_abs=2e-4,
            eps_rel=2e-4,
            max_iterations=800,
            constraint_acceptance=5e-3,
            preview="prescribed reference only",
            reported_status_codes={
                1: "solved",
                2: "solved inaccurate",
                7: "maximum iterations",
            },
        ),
        xu_rls="Reset kinematic RLS covariance to 100I at capture. Keep fitted approach estimate and original dynamic update.",
        calibration="Six distinct development cases per option. Maximize full passes, then minimize mean log1p normalized RMS, terminal, attitude, speed and acceleration sum, then fallback count, then grid order.",
        candidate_grid=GRID,
        diagnostics="All PABTA/MPC disagreements rerun with true model or with zero relative closing speed, each tested separately. True model is diagnostic only.",
        visual_case_rule="Use one physical case from each direction of disagreement if present. Choose smallest case ID by direction. If there are none, use c03p01_0.05.",
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in parent_sources},
        development_sha256=sha(OUT / "development_cases.json"),
        confirmatory_sha256=sha(OUT / "confirmatory_cases.json"),
    )
    write_json(OUT / "protocol.json", protocol)
    print("Frozen protocol", sha(OUT / "protocol.json"), flush=True)


def calibrate(workers):
    manifest = read_json(OUT / "development_cases.json")
    jobs = [
        (case, method, option)
        for method, options in GRID.items()
        for option in options
        for case in manifest
    ]
    rows = [r[0] for r in collect(jobs, workers, "Development")]
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "development_episodes.csv", index=False)
    selection, scores = {}, []
    for method, options in GRID.items():
        ranking = []
        for index, option in enumerate(options):
            sub = frame[
                (frame.method == method) & (frame.setting == json.dumps(option))
            ]
            ratios = np.c_[
                sub.rms / 2.0,
                sub.final / 2.0,
                sub.attitude / sub.attitude_cap,
                sub.speed / SPEED,
                sub.accel / ACCEL,
            ]
            key = (
                -int(sub.full_pass.sum()),
                float(np.log1p(ratios).sum(axis=1).mean()),
                int(sub.native_solver_fallbacks.sum()),
                index,
            )
            scores.append(
                dict(
                    method=method,
                    setting=json.dumps(option),
                    full_passes=-key[0],
                    mean_normalized_loss=key[1],
                    fallback_calls=key[2],
                    candidate_order=index,
                )
            )
            ranking.append((key, option))
        selection[method] = min(ranking)[1]
    pd.DataFrame(scores).to_csv(OUT / "development_scores.csv", index=False)
    write_json(
        OUT / "frozen_settings.json",
        dict(
            parameters=selection,
            protocol_sha256=sha(OUT / "protocol.json"),
            development_scores_sha256=sha(OUT / "development_scores.csv"),
        ),
    )
    print("Selected settings", selection, flush=True)


def save_runs(prefix, iterator, audit=False):
    rows, records, traces = [], {}, {}
    for row, history, control, motors, mpc, impact in iterator:
        name = f'{row["id"]}_{row["method"]}'
        if row["diagnostic"]:
            name += "_" + row["diagnostic"]
        rows.append(row)
        records[name] = impact
        traces[name] = history, control, motors, mpc
    if audit:
        check_matching(rows, traces, records)
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}_episodes.csv", index=False)
    write_json(OUT / f"{prefix}_impacts.json", records)
    for column, fields in enumerate((COLS, CONTROL_COLS, MOTOR_COLS, MPC_COLS)):
        label = ("trajectories", "controls", "stages", "mpc_solver")[column]
        if label == "mpc_solver":
            for trace in traces.values():
                trace[column][
                    :, 1
                ] = np.nan  # Parallel per-solve timings are not performance evidence.
        np.savez_compressed(
            OUT / f"{prefix}_{label}.npz",
            columns=fields,
            **{
                name: trace[column]
                for name, trace in traces.items()
                if len(trace[column])
            },
        )


def check_matching(rows, traces, impacts):
    for case_id, group in pd.DataFrame(rows).groupby("id"):
        reference = f"{case_id}_PABTA"
        h, c, _, _ = traces[reference]
        tc = group.capture.iloc[0]
        before = h[:, 0] <= tc + 1e-9
        cbefore = c[:, 0] <= tc + 1e-9
        for method in group.method:
            key = f"{case_id}_{method}"
            other, control, _, _ = traces[key]
            assert np.array_equal(h[:, :3], other[:, :3]), key
            assert np.array_equal(h[before, :12], other[before, :12]), key
            assert np.array_equal(c[cbefore, :13], control[cbefore, :13]), key
            assert impacts[key] == impacts[reference], key


def confirmation(workers):
    protocol = read_json(OUT / "protocol.json")
    assert sha(OUT / "confirmatory_cases.json") == protocol["confirmatory_sha256"]
    selected = read_json(OUT / "frozen_settings.json")
    assert selected["protocol_sha256"] == sha(OUT / "protocol.json")
    entries = read_json(OUT / "confirmatory_cases.json")
    jobs = [
        (case, method, selected["parameters"].get(method, ()))
        for case in entries
        for method in METHODS
    ]
    save_runs("confirmatory", collect(jobs, workers, "Confirmation"), audit=True)


def counterfactuals(workers):
    data = pd.read_csv(OUT / "confirmatory_episodes.csv")
    pivot = data.pivot(index="id", columns="method", values="full_pass")
    differing = pivot.index[pivot.PABTA != pivot["OSQP MPC"]]
    controls = read_json(OUT / "frozen_settings.json")["parameters"]
    entries = [
        s for s in read_json(OUT / "confirmatory_cases.json") if s["id"] in differing
    ]
    jobs = [
        (s, method, controls.get(method, ()), diagnostic)
        for s in entries
        for method in ("PABTA", "OSQP MPC")
        for diagnostic in ("True payload model", "Zero closing speed")
    ]
    if jobs:
        save_runs("diagnostic", collect(jobs, workers, "Diagnostics"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "calibrate", "confirm", "diagnose"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        stages = dict(
            calibrate=calibrate, confirm=confirmation, diagnose=counterfactuals
        )
        stages[args.stage](args.workers)


if __name__ == "__main__":
    main()
