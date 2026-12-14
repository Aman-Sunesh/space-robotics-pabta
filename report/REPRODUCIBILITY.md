# Report reproducibility

Use Python 3.11.9 and run from the repository root. Download `pabta-confirmatory-data.zip` from the [final-project release](https://github.com/Aman-Sunesh/space-robotics-pabta/releases/tag/final-project) before installing the trajectory data.

```sh
python -m pip install -r requirements.txt
python -B report/install_data.py pabta-confirmatory-data.zip
python -B report/regenerate.py
```

The installer checks the archive and its 12 trajectory files against [data-assets.json](data-assets.json). Regeneration verifies the case manifests, current code checksums, and saved per-run scores. It writes figures and tables to `report/generated/` and detailed scoring to `report/generated/audit/`. The release tag and recorded benchmark inputs remain unchanged.

## Evidence map

| Report item | Source | Generator |
|---|---|---|
| Fig. 1 — System | Geometry in the plotting script | `plots/plot_system.py` |
| Fig. 2 — Architecture | Diagram in the plotting module | `plots/report_figures.py`, called by `report/regenerate.py` |
| Fig. 3 — Integration check | `data/convergence/episodes.csv` | `plots/plot_integration.py` |
| Fig. 4 — Circular and elliptical captures | `data/capture/{episodes.csv,histories.npz}`; confirmatory case `c05p2_0.05` | `plots/report_figures.py`, `plots/plot_48kg_ellipse.py`, `plots/compare_circle_and_ellipse.py` |
| Fig. 5 — Tracking and attitude | `open_mpc/confirmatory_capture/confirmatory_episodes.csv` | `open_mpc/confirm_figures.py` |
| Fig. 6 — 12 kg and 85 kg captures | Confirmatory cases `c01p2_0.05` and `c03p1_0.05`; inset uses logged stage acceleration | `open_mpc/confirm_figures.py`, `plots/add_capture_inset.py` |
| Table I — Full maneuver | Confirmatory episode scores and trajectory, command, and integration-stage logs | `open_mpc/confirm_results.py` and `report/regenerate.py` |
| Table II — Short windows | Confirmatory episodes and trajectories | `report/score_short_windows.py` |
| Table III — 12 kg RK4 refinement | `validation/refinement_12kg.csv` | `report/regenerate.py`; rerun with `python -B validation/check_12kg_refinement.py` |
| Nominal, stress, and held-out counts | `open_mpc/mission_results/episodes.csv`, `open_mpc/stress_results/episodes.csv`, `data/heldout/episodes.csv`, and `open_mpc/episodes.csv` | `open_mpc/confirm_results.py` |
| Serial timing | `serial_calls.csv`, `serial_summary.csv`, and `serial_deadline_replays.csv` under `open_mpc/confirmatory_capture/` | `open_mpc/confirm_timing.py` |

The case manifests, random seeds, benchmark protocol, and selected controller settings are in [open_mpc/confirmatory_capture/](../open_mpc/confirmatory_capture/). The benchmark uses a 20 ms controller period and eight RK4 substeps per update. See the [README](../README.md#rerun-the-simulations) for fresh-run commands. Exact decimals and timing may vary across machines; the report uses the saved reference outputs.

The [eight-page PDF](report.pdf) and [LaTeX source](report.tex) are in this directory. From `report/`, use pdfLaTeX with Times-compatible IEEEtran fonts for the report pagination:

```sh
mkdir -p generated/build
pdflatex -output-directory=generated/build report.tex
pdflatex -output-directory=generated/build report.tex
```

Building the LaTeX uses the figures bundled in `report/images/` and does not require downloading the trajectories.
