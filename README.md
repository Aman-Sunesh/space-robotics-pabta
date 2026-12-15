# Post-Capture Tracking and Attitude Regulation for a Free-Floating Space Manipulator

<p align="center">
  <img src="results/animations/pabta-two-cases.gif" alt="Case 202 heavy-payload and Case 208 offset-payload transport, Xu on the left and PABTA on the right" width="900">
</p>

<p align="center">
  <em>Transport demonstrations: Case 202 (heavy payload) and Case 208 (offset payload), with the Xu adapter on the left and PABTA on the right. These earlier cases are illustrative and are not part of the report's confirmatory benchmark.</em>
</p>

<p align="center">
  <a href="results/animations/pabta-two-cases.mp4?raw=true">Two-case MP4</a> · <a href="results/animations/case-202.mp4?raw=true">Case 202 MP4</a> · <a href="results/animations/case-208.mp4?raw=true">Case 208 MP4</a>
</p>

## Overview

This repository contains the **Python benchmark and final report** for a study of **mid-trajectory payload capture** by a **planar, three-revolute-joint (3R) free-floating space manipulator**. The arm captures an unknown payload while moving and must keep following the **same timed Cartesian reference**, without replanning, while holding spacecraft attitude within a budget and respecting motor and joint limits.

The study compares:

- **Xu adapters**: the adaptive reaction-null-space controller of Xu *et al.* (2016), driven through a finite-torque rate servo, with gradient or **capture-triggered RLS** kinematic adaptation.
- **PABTA** (payload-adaptive budget-aware torque allocation): online estimation of payload mass and axial center-of-mass offset, with per-step torque allocation under a speed-dependent motor limit and a budget-aware attitude weight.
- **Torque baselines**: fixed-weight allocation, computed torque, and an OSQP-based torque MPC.

The [final report](report/report.pdf) gives the model, frames, numerical settings, validation, and limitations. The [midterm MATLAB reproduction](https://github.com/Aman-Sunesh/free-floating-space-manipulator-adaptive-control) of Xu *et al.* is a separate project and is not needed here.

## Quick start

**Requirements:** Python **3.11.9** with the pinned dependencies. Run all commands from the **repository root**.

1. Download `pabta-confirmatory-data.zip` from the [final-project release](https://github.com/Aman-Sunesh/space-robotics-pabta/releases/tag/final-project) into the repository root.
2. Install, verify the data, and regenerate the report's figures and tables:

```sh
python -m pip install -r requirements.txt
python -B report/install_data.py pabta-confirmatory-data.zip
python -B report/regenerate.py
```

The installer checks the archive against recorded SHA-256 checksums. Regeneration re-scores all **336 saved runs** and writes **Figures 1–6**, **Tables I–II**, and the 12 kg refinement values to `report/generated/`. The [evidence map](report/REPRODUCIBILITY.md) links each figure and table to its inputs and script.

## Results

<p align="center">
  <img src="results/figures/capture-circle-ellipse.png" alt="Final report Figure 4: 10 kg circular and 48 kg elliptical capture comparisons" width="900">
</p>
<p align="center"><em>Matched 10 kg circular capture and 48 kg elliptical capture (report Fig. 4). All methods share the approach, impact state, and timed reference.</em></p>

The confirmatory suite crosses **24 capture conditions** (circle and ellipse; 12, 48, and 85 kg; four capture times) with **two attitude budgets** (0.05° and 0.25°). A full pass requires tracking RMS and terminal error ≤ 2 mm, attitude within budget, joint speed ≤ 0.25 rad/s, acceleration ≤ 4 rad/s², and torque within the motor limit.

| Controller | First 240 ms | First 1 s | Full maneuver |
| --- | ---: | ---: | ---: |
| Xu | 26/48 | 12/48 | 8/48 |
| Xu + RLS | 14/48 | 10/48 | 6/48 |
| Computed torque | 27/48 | 26/48 | 18/48 |
| Torque MPC | 27/48 | 27/48 | 21/48 |
| Fixed-weight torque | 32/48 | 30/48 | 22/48 |
| PABTA | 33/48 | 31/48 | 22/48 |

- **Capture-triggered RLS does not help Xu:** full passes fall from 8 to 6, with acceleration the most common first failure.
- **PABTA ties fixed-weight allocation** on the same 22 full maneuvers; MPC passes 21 of those 22.
- **Attitude regulation matters:** removing it from PABTA raises tracking passes from 26 to 42 but leaves no attitude passes.
- The two short windows are **exploratory**; PABTA had the most combined passes in both.

Further figures: [tracking–attitude trade-off (Fig. 5)](report/images/tracking_attitude.pdf) · [12 kg and 85 kg captures (Fig. 6)](report/images/matched_capture.pdf)

## Verification and tests

- **Momentum and impact:** linear and angular momentum residuals at attachment are about 10⁻¹⁶, and the energy–work residual within a continuous phase is about 10⁻¹⁵ J.
- **Integration:** the 10 kg case is repeated with RK4 substeps from 5 to 0.156 ms and compared with SciPy's DOP853; closed-loop tracking RMS differs by less than 10⁻⁶ mm.
- **Decisive case:** the 12 kg capture that separates PABTA from MPC keeps the same peak accelerations and pass decisions at every tested substep (Section VI-D).

```sh
python -B run_experiments.py capture             # 10 kg capture example
python -B refine_convergence.py                  # RK4 vs. DOP853 refinement
python -B validation/check_12kg_refinement.py    # 12 kg refinement, writes refinement_12kg.csv
```

## Rerun the benchmark

Use a separate checkout for fresh runs; these scripts overwrite saved results in their output folders.

```sh
python -B open_mpc/confirm_capture.py freeze
python -B open_mpc/confirm_capture.py calibrate
python -B open_mpc/confirm_capture.py confirm
python -B open_mpc/confirm_capture.py diagnose
python -B open_mpc/confirm_shared_failure.py
python -B report/regenerate.py
```

For the serial timing replay, run `python -B open_mpc/confirm_timing.py --plan` and then `python -B open_mpc/confirm_timing.py` on an otherwise idle machine. Timing and the last decimals of diverged runs depend on the hardware; pass/fail decisions do not.

## Repository structure

```text
adaptation/          Online payload mass and center-of-mass estimation
controllers/         PABTA allocation, Xu regressors, bounded torque projection
data/                10 kg capture, integration study, held-out suite
model/               Planar rigid-body dynamics, geometry, motor limits
open_mpc/            Torque MPC, confirmatory benchmark, case settings and results
plots/               Report figure generation and assembly
report/              Final report, evidence map, data installer, regeneration
results/
  animations/        Transport demonstration GIF and videos
  figures/           Previews of the report figures
simulation/          Rigid capture, RK4 integration, shared simulation loop
validation/          12 kg refinement script and saved values
refine_convergence.py   RK4 vs. DOP853 integration check
run_experiments.py      10 kg capture example
requirements.txt        Pinned Python dependencies
```

## Assumptions and limitations

- The system is **planar** and **free-floating**, with no external forces or torques; results do not establish three-dimensional stabilization.
- Capture is a **rigid, perfectly inelastic latch** with continuous position and a velocity jump; contact compliance, grapple hardware, and approach guidance are not modeled.
- The payload estimator identifies **mass and axial offset only** and uses a nominal inertia, so estimated and true inertia can differ.
- PABTA's attitude and speed terms are **soft**, and acceleration is **scored rather than enforced**.
- No compared controller passes the separate **held-out suite**, and the early-window results should be confirmed with prespecified windows on a fresh suite.

## Citation

> S. Xu, H. Wang, D. Zhang, and B. Yang, “Adaptive Zero Reaction Motion Control for Free-Floating Space Manipulators,” *IEEE Transactions on Aerospace and Electronic Systems*, vol. 52, no. 3, pp. 1067–1076, 2016.

**Final project for APHY-GH 7064 Space Robotics by Aman Sunesh, New York University Abu Dhabi.**
