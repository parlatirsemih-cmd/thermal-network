# Experiments

Two kinds of content:

- **Numerical studies** behind numbers quoted in `DECISIONS.md`, so every such
  number can be reproduced from the repository. Each script states its
  assumptions and sources in its docstring and prints the tables.

  | Script | Decision | What it prints |
  |---|---|---|
  | `r02_plate.py` | D-033 | Compare four area means with the frozen FEM reference. Use `--refine` for the mesh, time and energy study. |
  | `r02_fem.py` | D-033 | Generate a new synthetic reference with `--out PATH.csv` (fem extra) |
  | `r02_plot.py` | D-033 | Reproduce the figure with `--out docs/images/r02_plate.png` (plot extra) |
  | `penumbra.py` | D-014 | Penumbra transit times; sunlit-time error of the cylindrical shadow |
  | `albedo_models.py` | D-016 | Simple vs exact albedo factor: θ_ss sweep, orbit averages |
  | `rickman_r01.py` | VALIDATION R-01a | Rickman's box: our simple and exact models vs his closed form and TSS, per β |
  | `bannister_fig18.py` | VALIDATION R-01b | Raw readings of Figure 18 of NASA TN D-2750 (needs the PDF, poppler and Pillow) |
  | `cubesat_face_radiation.py` | DECISIONS D-020 amendment | Historical six links vs closed interior (two sweeps). `--approx` reproduces the older estimate |
  | `cubesat_node_count.py` | D-020 | +y panel mean and local extremes for 1×1, 2×2, 4×4. Use `--plot docs/images/cubesat_panel.png` with matplotlib to reproduce the maps |
  | `mc_view_factors.py` | D-025 | Convergence of raw Monte Carlo factors with ray count |
  | `enforce_view_factors.py` | D-028 | Direct, escape and reciprocity errors before and after the fit for four scenes over 20 seeds |
  | `orbit_notes.py` | docs/notes 04, 05 | Periods, eclipse durations, equilibrium temperatures, view factors, design pairs quoted in the notes |
  | `r01b_plot.py` | VALIDATION R-01b | `docs/images/r01b_bannister.png`: exact model vs the readings (needs matplotlib) |

  Run from the repository root, e.g. `python experiments/penumbra.py`.

- **Test data for model correlation.** No physical experiment is planned at
  present (see D-012); the first data set will be synthetic: results of an
  open-source finite-element reference model with a known parameter error and
  added sensor noise, clearly labelled as such. Raw files go in `*/raw/` and
  are not committed.
