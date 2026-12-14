"""Verify and summarize the saved benchmark results."""

import numpy as np
import pandas as pd

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from confirm_capture import (
    ACCEL,
    BASE_STALL,
    DT,
    GATES,
    HERE,
    NO_LOAD,
    OUT,
    ROOT,
    SPEED,
    METHODS,
    read_json,
    score,
    sha,
)
from simulation.capture import ROBOT, dynamics, load_model, terms

AUDIT = ROOT / "report/generated/audit"


def reference_suites():
    nominal = pd.read_csv(HERE / "mission_results/episodes.csv")
    stress = pd.read_csv(HERE / "stress_results/episodes.csv")
    stress = stress[stress.family != "Prior demonstration"]
    held = pd.read_csv(ROOT / "data/heldout/episodes.csv")
    open_mpc = pd.read_csv(HERE / "episodes.csv")
    original = held[held.method == "PABTA"].set_index("id").sort_index()
    replay = open_mpc[open_mpc.method == "PABTA"].set_index("id").sort_index()
    assert original.index.equals(replay.index)
    for field in ("rms", "final", "attitude", "speed", "accel"):
        np.testing.assert_allclose(
            original[field], replay[field], rtol=1e-9, atol=1e-10
        )
    assert original.full_pass.equals(replay.full_pass)
    extras = held[~held.method.isin(("PABTA", "Exact witness"))]
    held = pd.concat([open_mpc, extras], ignore_index=True)
    held = held[held.capture.notna()]
    old_settings = read_json(HERE / "protocol.json")
    assert old_settings["manifest_sha256"] == sha(
        ROOT / "data/heldout/scenario_manifest.json"
    )
    for method in ("PABTA", "OSQP MPC", "Fixed-weight torque"):
        subset = nominal[nominal.method == method]
        assert len(subset) == subset.full_pass.sum() == 12
    minima = (
        nominal[nominal.method.isin(METHODS)]
        .groupby("method")[["rms", "attitude"]]
        .median()
    )
    assert (minima.idxmin() == "OSQP MPC").all()
    expected = {"PABTA": (21, 8), "OSQP MPC": (16, 6)}
    for method, pair in expected.items():
        subset = stress[stress.method == method]
        assert (
            len(subset) == 25
            and (subset.attitude_ok.sum(), subset.full_pass.sum()) == pair
        )
        subset = held[held.method == method]
        assert len(subset) == 12 and subset.full_pass.sum() == 0
    return {"Nominal": nominal, "Stress": stress, "Archived held-out": held}


def check_new(frame):
    assert len(frame) == 48 * len(METHODS) and frame.physical_id.nunique() == 24
    assert frame.groupby("id").size().eq(len(METHODS)).all()
    assert frame.groupby("physical_id").attitude_cap.nunique().eq(2).all()
    assert (frame.capture_velocity_jump_m_s > 0.0).all()
    assert frame.capture_position_residual_m.max() < 1e-10
    protocol = read_json(OUT / "protocol.json")
    assert protocol["confirmatory_sha256"] == sha(OUT / "confirmatory_cases.json")
    assert protocol["development_sha256"] == sha(OUT / "development_cases.json")
    for path, digest in read_json(ROOT / "report/code-checksums.json").items():
        assert sha(ROOT / path) == digest, f"Code checksum mismatch: {path}"
    frozen = read_json(OUT / "frozen_settings.json")
    assert frozen["protocol_sha256"] == sha(OUT / "protocol.json")
    assert frozen["development_scores_sha256"] == sha(OUT / "development_scores.csv")
    with (
        np.load(OUT / "confirmatory_trajectories.npz") as traces,
        np.load(OUT / "confirmatory_controls.npz") as controls,
        np.load(OUT / "confirmatory_stages.npz") as stages,
        np.load(OUT / "confirmatory_mpc_solver.npz") as diag,
    ):
        for row in frame.itertuples(index=False):
            key = f"{row.id}_{row.method}"
            lim = (BASE_STALL, NO_LOAD, SPEED, row.attitude_cap)
            logs = diag[key] if key in diag else np.zeros((0, 6))
            trace = traces[key]
            assert np.allclose(np.diff(trace[:, 0]), DT, atol=1e-12, rtol=0.0)
            assert np.isfinite(trace[:, :24]).all()
            recompute = score(
                trace, controls[key], stages[key], row._asdict(), lim, logs
            )
            for col in (
                *GATES,
                "rms",
                "final",
                "attitude",
                "speed",
                "accel",
                "motor_excess",
                "native_solver_fallbacks",
                "peak_motor_use",
                "operational_pass",
                "nonfinite_commands",
            ):
                np.testing.assert_allclose(
                    getattr(row, col), recompute[col], rtol=1e-9, atol=1e-11
                )


def aggregate(suites):
    summaries, spread = [], []
    for suite, frame in suites.items():
        methods = frame[frame.method.isin(METHODS)]
        if "peak_attitude_use" not in methods:
            cap_column = {
                "Nominal": "attitude_cap",
                "Stress": "att",
                "Archived held-out": None,
            }[suite]
            speed_column = {
                "Nominal": "rate_cap",
                "Stress": "rate",
                "Archived held-out": None,
            }[suite]
            methods = methods.assign(
                peak_attitude_use=methods.attitude
                / (1.0 if cap_column is None else methods[cap_column]),
                peak_speed_use=methods.speed
                / (0.25 if speed_column is None else methods[speed_column]),
                peak_accel_use=methods.accel / ACCEL,
            )
        fields = [
            "rms",
            "final",
            "attitude",
            "speed",
            "accel",
            "motor_excess",
            "peak_attitude_use",
            "peak_speed_use",
            "peak_accel_use",
        ]
        if "peak_motor_use" in methods:
            fields.append("peak_motor_use")
            methods = methods.assign(worst_limit_use=methods[fields[-4:]].max(axis=1))
        else:
            methods = methods.assign(
                worst_measured_state_limit_use=methods[fields[-3:]].max(axis=1)
            )
        fields.append(
            "worst_limit_use"
            if "peak_motor_use" in methods
            else "worst_measured_state_limit_use"
        )
        sections = [("All", methods)]
        if suite == "Confirmatory":
            for label in (
                "attitude_cap",
                "profile",
                "path",
                "mass",
                "capture_phase_deg",
            ):
                sections.extend(
                    (f"{label}={v}", g) for v, g in methods.groupby(label, sort=False)
                )
        for stratum, subset in sections:
            for controller, data in subset.groupby("method", sort=False):
                common = dict(
                    suite=suite, stratum=stratum, method=controller, cases=len(data)
                )
                summaries.append(
                    dict(
                        **common,
                        **{gate: int(data[gate].sum()) for gate in GATES},
                        operational_pass=(
                            int(data.operational_pass.sum())
                            if "operational_pass" in data
                            else None
                        ),
                    )
                )
                for field in fields:
                    values = data[field]
                    spread.append(
                        dict(
                            **common,
                            metric=field,
                            median=values.median(),
                            p25=values.quantile(0.25),
                            p75=values.quantile(0.75),
                            minimum=values.min(),
                            maximum=values.max(),
                        )
                    )
    pd.DataFrame(summaries).to_csv(AUDIT / "suite_pass_counts.csv", index=False)
    pd.DataFrame(spread).to_csv(AUDIT / "suite_continuous_metrics.csv", index=False)


def paired(suites):
    counts, deltas = [], []
    for name, frame in suites.items():
        slices = [("All", frame)]
        if name == "Confirmatory":
            for cap, subset in frame.groupby("attitude_cap"):
                slices.append((f"{cap:g}°", subset))
        for stratum, data in slices:
            base = data[data.method == "PABTA"].set_index("id")
            for method in METHODS[1:]:
                other = data[data.method == method].set_index("id")
                ix = base.index.intersection(other.index)
                if not len(ix):
                    continue
                p, q = base.loc[ix], other.loc[ix]
                a, b = p.full_pass, q.full_pass
                counts.append(
                    dict(
                        suite=name,
                        stratum=stratum,
                        comparator=method,
                        n=len(ix),
                        both=int((a & b).sum()),
                        pabta_only=int((a & ~b).sum()),
                        comparator_only=int((~a & b).sum()),
                        neither=int((~a & ~b).sum()),
                    )
                )
                if name == "Confirmatory":
                    for field in (
                        "full_pass",
                        "attitude_ok",
                        "tracking_ok",
                        "rms",
                        "attitude",
                        "final",
                        "peak_speed_use",
                        "peak_accel_use",
                        "peak_motor_use",
                    ):
                        diff = p[field].astype(float) - q[field].astype(float)
                        if field in GATES:
                            diff *= 100.0
                        physical = (
                            p.assign(delta=diff)
                            .groupby(["mass", "path", "physical_id"])
                            .delta.mean()
                        )
                        # Resample the four physical captures in each mass/path block.
                        rng = np.random.default_rng(20261213)
                        resamples = []
                        for _, values in physical.groupby(level=(0, 1)):
                            v = values.to_numpy()
                            resamples.append(
                                rng.choice(v, size=(10000, len(v)), replace=True).mean(
                                    axis=1
                                )
                            )
                        low, high = np.quantile(
                            np.mean(resamples, axis=0), (0.025, 0.975)
                        )
                        deltas.append(
                            dict(
                                stratum=stratum,
                                comparator=method,
                                metric=field,
                                difference="PABTA minus comparator",
                                observations=len(diff),
                                clusters=len(physical),
                                mean=diff.mean(),
                                median=diff.median(),
                                paired_cluster_p025=low,
                                paired_cluster_p975=high,
                            )
                        )
    pd.DataFrame(counts).to_csv(AUDIT / "paired_counts.csv", index=False)
    pd.DataFrame(deltas).to_csv(AUDIT / "paired_effects.csv", index=False)


def trace_disagreements(frame):
    pair = frame[frame.method.isin(("PABTA", "OSQP MPC"))]
    result = pair.pivot(index="id", columns="method", values="full_pass")
    disputed = result.index[result.PABTA != result["OSQP MPC"]]
    subset = pair[pair.id.isin(disputed)].sort_values(["id", "method"])
    subset.to_csv(AUDIT / "disagreement_episodes.csv", index=False)
    diagnostics = OUT / "diagnostic_episodes.csv"
    if len(disputed):
        extra = pd.read_csv(diagnostics)
        assert len(extra) == 4 * len(disputed)
        compared = extra.merge(
            subset[["id", "method", "full_pass", "rms", "attitude", "speed", "accel"]],
            on=["id", "method"],
            suffixes=("", "_original"),
            validate="many_to_one",
        )
        compared.to_csv(AUDIT / "diagnostic_changes.csv", index=False)
    rows = []
    with (
        np.load(OUT / "confirmatory_trajectories.npz") as trajectories,
        np.load(OUT / "confirmatory_controls.npz") as control,
        np.load(OUT / "confirmatory_mpc_solver.npz") as solver,
    ):
        for case in subset.itertuples():
            key = f"{case.id}_{case.method}"
            h, c = trajectories[key], control[key]
            first = np.searchsorted(h[:, 0], case.capture - 1e-9)
            last = (
                np.searchsorted(h[:, 0], case.first_failed_time_s)
                if np.isfinite(case.first_failed_time_s)
                else first
            )
            diag = {int(r[0]): r for r in solver[key]} if key in solver else {}
            indices = sorted(
                set(range(first, first + 5)) | {max(first, min(last, len(c) - 1))}
            )
            for i in indices:
                observed, held = c[i, 1:13], c[i, 16:19]
                q, g, x, v = (
                    observed[:4],
                    observed[4:8],
                    observed[8:10],
                    observed[10:12],
                )
                model, tip, _ = load_model(ROBOT, h[i, 24:28])
                M, bias, J, _, jdot = dynamics(q, g, model, tip)
                a, R, drift = terms(M, bias)
                acceleration = np.linalg.solve(R, held - drift)
                alpha = -bias[0] / M[0, 0] - a @ acceleration
                tool_accel = jdot + J[:, 0] * alpha + J[:, 1:] @ acceleration
                expected_x = x + DT * v + 0.5 * DT**2 * tool_accel
                expected_att = np.rad2deg(q[0] + DT * g[0] + 0.5 * DT**2 * alpha)
                status = diag.get(i, np.full(6, np.nan))
                rows.append(
                    dict(
                        id=case.id,
                        method=case.method,
                        time_s=h[i, 0],
                        time_since_attach_s=h[i, 0] - case.capture,
                        position_prediction_error_mm=np.linalg.norm(
                            expected_x - h[i + 1, 3:5]
                        )
                        * 1000,
                        attitude_prediction_error_deg=expected_att - h[i + 1, 5],
                        rate_prediction_error_rad_s=np.max(
                            abs(g[1:] + DT * acceleration - h[i + 1, 9:12])
                        ),
                        predicted_peak_acceleration_rad_s2=np.max(abs(acceleration)),
                        executed_peak_acceleration_rad_s2=h[i, 30],
                        peak_observed_motor_torque_nm=np.max(abs(h[i, 15:18])),
                        allocation_residual=h[i, 35],
                        osqp_iters=status[2],
                        osqp_qp_violation=status[3],
                        osqp_fallback=status[4],
                        osqp_status=status[5],
                    )
                )
    if rows:
        pd.DataFrame(rows).to_csv(AUDIT / "disagreement_updates.csv", index=False)


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT / "confirmatory_episodes.csv")
    check_new(data)
    suites = reference_suites()
    suites["Confirmatory"] = data
    aggregate(suites)
    paired(suites)
    trace_disagreements(data)
    print(
        "Verified 336 confirmation runs, all benchmark counts and paired results.",
        flush=True,
    )


if __name__ == "__main__":
    main()
