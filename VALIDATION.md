# Validation

Every physical feature has at least one case here. "Expected" is the
closed-form value; "Obtained", "Error" and "Status" are computed by
`python scripts/update_validation.py` (steady cases V-01..V-03 so far). Tests
live in `tests/test_analytic_*.py`; reference formulas in
`tests/analytic_solutions.py`.

"Error" is the largest absolute temperature error over the diffusion nodes, and
in brackets the largest error relative to the node's expected rise above the
boundary temperature, $|T - T_\text{exp}| / (T_\text{exp} - T_b)$, because
dividing by the absolute temperature would make every error look small.

## Analytic cases

| ID | Case | Feature tested | Expected | Tolerance | Obtained | Error | Status |
|---|---|---|---|---|---|---|---|
| V-01 | 3-node linear chain, steady | Conduction, boundary | T1 = 318.15 K, T2 = 298.15 K | 1e-6 K | T1 = 318.150000 K, T2 = 298.150000 K | 0.0e+00 K (0.0e+00 %) | pass |
| V-02 | Single node radiating to 3 K sink, steady | Radiation, nonlinear solve | T = (q/σR + T_s⁴)^¼ = 364.416 K | 1e-6 K | T = 364.415689 K | 0.0e+00 K (0.0e+00 %) | pass |
| V-03 | Heater –G– radiator –R– space, steady | Mixed links; convergence from 50 K and 1000 K guesses; energy conservation | 374.416 K / 364.416 K | 1e-6 K | 374.415689 K / 364.415689 K | 0.0e+00 K (0.0e+00 %); energy balance 1.8e-16 (rel.) | pass |
| V-04 | Single node conductive cooling, τ = 1000 s | Transient, linear | T_b + ΔT e^(−t/τ) | 0.05 K (dt = 1 s) | — | — | pending |
| V-04b | Same, dt = 20/10/5 s | Observed order of accuracy | p = 1 (backward Euler) | ±0.1 | — | — | pending |
| V-05 | 2 diffusion nodes + boundary, τ ≈ 2.1e3 s and 1.8e2 s | Transient, coupled linear (exact via matrix exponential) | expm solution | 0.05 K | — | — | pending |
| V-06 | Single node radiating to 0 K | Transient, nonlinear | (T0⁻³ + 3σRt/C)^(−⅓) | 0.05 K | — | — | pending |
| V-07 | V-03 network, long transient | Transient → steady consistency | V-03 values | 1e-3 K | — | — | pending |

Pre-check of the expected backward-Euler error for V-04 from
$\frac{\Delta t}{2e\tau}\Delta T$: 0.018 K, well inside the 0.05 K tolerance.

## Reference solutions

| ID | Case | Reference | Status |
|---|---|---|---|
| R-01 | CubeSat model | Own FORTRAN nodal code (undergraduate) | Phase 1 |

## Physical experiment

| ID | Case | Status |
|---|---|---|
| E-01 | Heated Al plate, 4–6 sensors | Phase 1 |
