# Validation

Every physical feature has at least one case here. "Expected" is the
closed-form value; "Obtained", "Error" and "Status" are computed by
`python scripts/update_validation.py`. The cases are defined once in
`tests/models.py`, shared by the tests and the script; reference formulas are
in `tests/analytic_solutions.py`.

"Error" is the largest absolute temperature error over the diffusion nodes,
and in brackets a relative error, because dividing by the absolute
temperature would make every error look small:

- steady cases and the end state of V-07: relative to the node's expected
  rise above the boundary temperature, $|T - T_\text{exp}| / (T_\text{exp} - T_b)$;
- transient histories (V-04, V-05, V-06, V-08): relative to the largest change of
  the exact solution during the run.

For V-04b, "Obtained" lists the observed orders of accuracy from successive
halvings of the time step, and "Error" is their largest deviation from 1.
V-09 compares eclipse fractions, so its error is a fraction of an orbit. V-10
and V-12 compare view and albedo factors (absolute error) and V-11 orbit-average loads (relative
error). The V-11 tolerance is the trapezoid error of a cosine sampled every
30 s, $(\omega \Delta t)^2/12 \approx 1\times10^{-4}$, with a factor of two.

## Analytic cases

| ID | Case | Feature tested | Expected | Tolerance | Obtained | Error | Status |
|---|---|---|---|---|---|---|---|
| V-01 | 3-node linear chain, steady | Conduction, boundary | T1 = 318.15 K, T2 = 298.15 K | 1e-6 K | T1 = 318.150000 K, T2 = 298.150000 K | 0.0e+00 K (0.0e+00 %) | pass |
| V-02 | Single node radiating to 3 K sink, steady | Radiation, nonlinear solve | T = (q/σR + T_s⁴)^¼ = 364.416 K | 1e-6 K | T = 364.415689 K | 0.0e+00 K (0.0e+00 %) | pass |
| V-03 | Heater –G– radiator –R– space, steady | Mixed links; convergence from 50 K and 1000 K guesses; energy conservation | 374.416 K / 364.416 K | 1e-6 K | 374.415689 K / 364.415689 K | 0.0e+00 K (0.0e+00 %); energy balance 1.8e-16 (rel.) | pass |
| V-04 | Single node conductive cooling, τ = 1000 s | Transient, linear | T_b + ΔT e^(−t/τ) | 0.05 K (dt = 1 s) | max error at t = 1000 s (tau = 1000 s) | 1.8e-02 K (1.9e-02 %) | pass |
| V-04b | Same, dt = 20/10/5 s | Observed order of accuracy | p = 1 (backward Euler) | ±0.1 | p = 0.994, 0.997 | 6.0e-03 (largest deviation of p from 1) | pass |
| V-05 | 2 diffusion nodes + boundary, τ ≈ 2.1e3 s and 1.8e2 s | Transient, coupled linear (exact via matrix exponential) | expm solution | 0.05 K | T1 = 322.951 K, T2 = 312.975 K at t = 10000 s | 5.6e-03 K (1.9e-02 %) | pass |
| V-06 | Single node radiating to 0 K | Transient, nonlinear | (T0⁻³ + 3σRt/C)^(−⅓) | 0.05 K | T = 272.086 K at t = 20000 s | 2.7e-03 K (2.1e-03 %) | pass |
| V-07 | V-03 network, long transient | Transient → steady consistency | V-03 values | 1e-3 K | 374.415689 K / 364.415689 K at t = 20000 s | 6.5e-08 K (1.7e-08 %) | pass |
| V-08 | Single node, sinusoidal load from a table, τ = 1000 s, P = 5400 s | Time-dependent loads (step average, D-013) | Closed form incl. initial transient; transfer-function bound | 8.7e-2 K (bound, dt = 10 s) | max error at t = 4020 s; bound 0.086 K; 3e-13 K from the discrete backward Euler prediction | 3.1e-02 K (1.5e-01 %) | pass |
| V-09 | Eclipse fraction of a circular orbit, 400 and 800 km, β = 0–60° | Orbit geometry, cylindrical shadow (D-014) | Closed form (Gilmore) vs direct vector test of the shadow cylinder | 1e-6 (2 samples in 2e6) | 0.3901 at 400 km, beta = 0 (36.1 of 92.6 min) | 4.9e-07 (fraction of an orbit, worst of 8 cases) | pass |
| V-10 | View factor from a flat surface to the Earth, 400 and 800 km, tilt 0–155° from nadir | Earth IR geometry, full and partial view of the Earth (D-015) | Closed form (Howell catalog B-43, Cunningham 1961) vs numerical integral over the visible cap | 1e-6 | F_E = 0.8855 (nadir), 0.2887 (sideways) at 400 km | 8.2e-08 (absolute, worst of 20 cases) | pass |
| V-11 | Orbit-average direct solar load on zenith, ram and wake plates, 400 km, β = 0 and 30° | Load table: sampling, eclipse jumps, incidence kinks (D-015) | cos β/π (zenith); cos β (1 + cos a)/(2π) (ram, wake; a = eclipse half-angle) | 2e-4 (relative) | zenith 1/pi = 0.3183, ram 0.2130 at beta = 0 | 9.5e-05 (relative, worst of 6 cases) | pass |
| V-12 | Albedo factor F_a on the product grid (128 × 256), 400 and 800 km, θ_ss = 0–100°, 4 surface orientations, Sun azimuth 0 and 180° | Exact albedo of a Lambertian, uniform-albedo Earth (D-016) | Same cap integral on a 1200 × 2400 grid | 2.5e-5 | F_a = 0.8819 (nadir, Sun at zenith, 400 km) | 7.1e-06 (absolute, worst of 64 cases) | pass |
| V-13 | Orbit-average albedo correction for the solar zenith angle, β = 0–90° | SZA correction polynomial of NASA/TM-2001-211221 (D-017) | Table 4.2.1-1 of the TM (two decimals); cos θ_ss-weighted average over the sunlit half orbit | 0.005 | ⟨c⟩ = 0.0422 (beta = 0), 0.1165 (60), 0.3139 (90) | 0.0048 (absolute, worst of 10 rows) | pass |

Pre-check of the expected backward-Euler error for V-04 from
$\frac{\Delta t}{2e\tau}\Delta T$: 0.018 K, well inside the 0.05 K tolerance.

## Reference data and solutions

No physical experiment is planned at present; see DECISIONS.md D-012.

| ID | Case | Feature tested | Expected | Tolerance | Obtained | Error | Status |
|---|---|---|---|---|---|---|---|
| R-01a | Orbit-average absorbed heat of a 1 ft unit box (α = ε = 1 on all faces), nadir pointing, 220 nmi, β = 0–90° (8 values) | Direct solar, Earth IR, exact albedo and cylindrical shadow together (D-014 to D-016), against an independent tool | TSS Monte Carlo ("detailed solution"), Rickman (NASA JSC), TFAWS paper, Table 1 | 1 % (relative; TSS uses 10 000 rays per surface and component) | 608.0 Btu/hr at beta = 90 (TSS 607.4); simple model vs Rickman's closed form within 0.09 Btu/hr at all 8 beta | 0.22 % (worst of 8 beta, at beta = 70) | pass |
| R-01b | Albedo factor on single tilted plates | Exact albedo, face by face (azimuth effect, D-016) | Bannister, NASA TN D-2750, figures for γ = 30° | – | – | – | planned |
| R-02 | Conduction and radiation in a small box or plate | – | Open-source finite-element code (candidate: Elmer FEM) | – | – | – | planned |

R-01a notes. Rickman's fluxes are 443.7 Btu/(hr ft²) solar, albedo 0.3 and
77.0 Btu/(hr ft²) IR; with faces of 1 ft² the totals come out in Btu/hr. The
paper does not give the Earth radius; WGS 84 is used. The simple albedo model
reproduces Rickman's closed form, which makes the same assumptions, at every
β. The largest difference to TSS of the simple model is at β = 90° (−1.2 %):
there the spacecraft flies along the terminator, where the simple model sets
the albedo to zero but a sunlit strip beyond the terminator is still in view;
the exact model is within 0.11 % of TSS there. At 220 nmi the critical β is
70.04°, so β = 70° lies in the band of grazing eclipses where the cylindrical
shadow is least accurate (D-014). A box with identical faces tests the totals
only: the azimuth errors of the simple model on single faces largely cancel
in the sum, which R-01b is meant to test. The per-β table behind these numbers is printed
by `experiments/rickman_r01.py`.

## Synthetic test data

| ID | Case | Status |
|---|---|---|
| S-01 | Correlation test: R-02 results with a known parameter error and sensor noise, clearly labelled as synthetic | Phase 2, planned |
