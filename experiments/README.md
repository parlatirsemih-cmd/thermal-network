# Experiments

Two kinds of content:

- **Numerical studies** behind numbers quoted in `DECISIONS.md`, so every such
  number can be reproduced from the repository. Each script states its
  assumptions and sources in its docstring and prints the tables.

  | Script | Decision | What it prints |
  |---|---|---|
  | `s01_fit.py` | D-035 | Fit a single pulse, predict the held-out profile and audit recovery in separate commands |
  | `s01_residuals.py` | D-035 | Check one-second residual correlations and optionally refine the calibration mesh |
  | `s01_bias.py` | D-035 amendment | Fit noiseless FEM data to show how far the nodal mesh alone moves the parameters. `--refine` adds 864 cells |
  | `s01_plot.py` | D-035 | Plot the heater history and residuals from both runs (plot extra) |
  | `s01_data.py` | D-034 | Synthetic calibration and holdout files with seeded noise, known offsets and quality flags |
  | `s01_baseline.py` | D-034 | Decompose the calibration residual before fitting |
  | `r02_plate.py` | D-033 | Compare four area means with the frozen FEM reference. Use `--refine` for the mesh, time and energy study. |
  | `r02_fem.py` | D-033 | Generate a new synthetic reference with `--out PATH.csv` (fem extra) |
  | `r02_plot.py` | D-033 | Reproduce the figure with `--out docs/images/r02_plate.png` (plot extra) |
  | `verdict_errors.py` | D-043 amendment | How far the numerical error of `assess` can be trusted, on random networks and thermostats (20 minutes) |
  | `benchmark.py` | D-051 | Run times of the 3U example and of plates with up to 900 nodes |
  | `penumbra.py` | D-014 | Penumbra transit times; sunlit-time error of the cylindrical shadow |
  | `albedo_models.py` | D-016 | Simple vs exact albedo factor: θ_ss sweep, orbit averages |
  | `rickman_r01.py` | VALIDATION R-01a | Rickman's box: our simple and exact models vs his closed form and TSS, per β |
  | `bannister_fig18.py` | VALIDATION R-01b | Raw readings of Figure 18 of NASA TN D-2750 (needs the PDF, poppler and Pillow) |
  | `cubesat_face_radiation.py` | DECISIONS D-020 amendment | Historical six links vs closed interior (two sweeps). `--approx` reproduces the older estimate |
  | `cubesat_node_count.py` | D-020 | +y panel mean and local extremes for 1×1, 2×2, 4×4. Use `--plot docs/images/cubesat_panel.png` with matplotlib to reproduce the maps |
  | `mc_view_factors.py` | D-025 | Convergence of raw Monte Carlo factors with ray count |
  | `enforce_view_factors.py` | D-028 | Direct, escape and reciprocity errors before and after the fit for four scenes over 20 seeds |
  | `orbit_notes.py` | docs/notes 04, 05 | Periods, eclipse durations, equilibrium temperatures, view factors, design pairs quoted in the notes |
  | `r01c_esatan.py` | D-022 | Six albedo comparisons and leave-one-out errors. Supply the external ThermalAnalysis checkout as the first argument. |
  | `r01b_plot.py` | VALIDATION R-01b | `docs/images/r01b_bannister.png`: exact model vs the readings (needs matplotlib) |

  Run from the repository root, e.g. `python experiments/penumbra.py`.

- **Test data for model correlation.** The two files under `reference/`
  are noiseless FEM temperatures. Generate S-01 using the
  [README commands](../README.md#synthetic-plate-observations). Use
  `calibration.csv` and `settings.json` for fitting. Keep `holdout.csv`
  separate for a single prediction check. Files in `audit/` use the
  synthetic truth and must stay outside the fit. Generated datasets
  belong under `*/raw/` and are excluded from Git.
