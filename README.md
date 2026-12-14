# Post-Capture Tracking and Attitude Regulation

<p align="center">
  <img src="results/figures/capture-circle-ellipse.png" alt="Final report Figure 4: 10 kg circular and 48 kg elliptical capture comparisons" width="900">
</p>

This study tests whether a free-floating planar spacecraft arm can capture an unknown payload and continue tracking the same timed Cartesian reference. Payload-adaptive budget-aware torque allocation (PABTA) is compared against finite-torque Xu adapters, computed torque, fixed-weight allocation, and torque MPC.

The [final report](report/report.pdf) describes the model, experimental design, and limitations. The [midterm MATLAB reproduction](https://github.com/Aman-Sunesh/free-floating-space-manipulator-adaptive-control) is a separate project and is not needed to run this benchmark.

## Quick start

Use Python 3.11.9 with the pinned dependencies. Download `pabta-confirmatory-data.zip` from the [final-project release](https://github.com/Aman-Sunesh/space-robotics-pabta/releases/tag/final-project) to the repository root, then run:

```sh
python -m pip install -r requirements.txt
python -B report/install_data.py pabta-confirmatory-data.zip
python -B report/regenerate.py
```

The installer verifies the download. Regeneration checks the scores for 336 saved runs and writes Figures 1–6 and Tables I–III to `report/generated/`. See the [evidence map](report/REPRODUCIBILITY.md) for the inputs and numerical checks.

## Results

The confirmatory suite pairs 24 capture conditions with two spacecraft attitude limits. A full pass requires meeting the tracking, attitude, speed, torque, and acceleration criteria.

| Controller | First 240 ms | First 1 s | Full maneuver |
|---|---:|---:|---:|
| Xu | 26/48 | 12/48 | 8/48 |
| Xu + RLS | 14/48 | 10/48 | 6/48 |
| Computed torque | 27/48 | 26/48 | 18/48 |
| Torque MPC | 27/48 | 27/48 | 21/48 |
| Fixed-weight torque | 32/48 | 30/48 | 22/48 |
| PABTA | 33/48 | 31/48 | 22/48 |

The two short windows are exploratory. PABTA had the most combined passes in those windows and tied fixed-weight torque on the same 22 full maneuvers.

[Tracking and attitude (Fig. 5)](report/images/tracking_attitude.pdf) · [Matched captures (Fig. 6)](report/images/matched_capture.pdf)

## Rerun the simulations

Use a separate checkout for fresh simulations; some scripts overwrite the saved results in their output directories.

**10 kg capture, integration check, and 12 kg refinement**

```sh
python -B run_experiments.py capture
python -B refine_convergence.py
python -B validation/check_12kg_refinement.py
```

The last command writes eight new simulations to `refinement_12kg.csv`, independently of the saved Table III data.

**Confirmatory benchmark and diagnostics**

```sh
python -B open_mpc/confirm_capture.py freeze
python -B open_mpc/confirm_capture.py calibrate
python -B open_mpc/confirm_capture.py confirm
python -B open_mpc/confirm_capture.py diagnose
python -B open_mpc/confirm_shared_failure.py
python -B report/regenerate.py
```

For the timing replay, use an idle machine and run `python -B open_mpc/confirm_timing.py --plan` followed by `python -B open_mpc/confirm_timing.py`. Timing depends on the hardware.

## Repository structure

| Path | Contents |
|---|---|
| `model/` | Planar rigid-body dynamics and motor envelope |
| `adaptation/` | Online payload estimation |
| `controllers/` | Torque allocation and Xu regressors |
| `simulation/` | Capture, RK4 integration, and the shared simulation loop |
| `open_mpc/` | Torque MPC, matched benchmark, and case settings/results |
| `validation/` | 12 kg refinement script and reference values |
| `plots/` | Figure generation and assembly |
| `data/` | Capture, integration, and held-out evidence |
| `results/figures/` | Previews of the final report figures |
| `report/` | Final PDF, LaTeX source, evidence map, and regeneration scripts |

**Author:** Aman Sunesh, New York University Abu Dhabi.
