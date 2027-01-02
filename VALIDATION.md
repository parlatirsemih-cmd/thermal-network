# Validation

## What the evidence covers

| Evidence | Question | Reproduction |
|---|---|---|
| V series | Does each tested equation or numerical limit match its reference? | `python scripts/update_validation.py` |
| Reference R-01a and R-01b | Do selected loads agree with published calculations? | Same command, using transcribed values |
| Reference R-01c | How well do six ESATAN-TMS cases agree after fitting a common albedo coefficient? | Separate external data and script, see D-022 |
| Reference R-02 | Does the plate agree with a separate FEM calculation? | Same update command using frozen histories. Rebuild with the fem extra |
| Synthetic S-01 | Can the two fitted parameters predict a new pulse sequence? | Separate fit, prediction and audit commands in the [README](README.md#fit-a-thermal-model-and-predict-a-second-run) |

The update script rewrites the computed rows and exits with an error on
a missed tolerance. CI computes these rows again and compares them with the
table (D-054). R-01c and S-01 require separate runs. Each threshold
belongs to that test case. Hardware and mission requirements need their
own evidence. No hardware validation is claimed.

For the temperature cases below, the reported error is the largest absolute
temperature difference over the diffusion nodes. Relative errors use a
temperature change as their denominator.

- steady cases and the end state of V-07: relative to the node's expected
  rise above the boundary temperature, $|T - T_\text{exp}| / (T_\text{exp} - T_b)$;
- transient histories (V-04, V-05, V-06, V-08): relative to the largest change of
  the exact solution during the run.

For V-04b, "Obtained" lists the observed orders of accuracy from successive
halvings of the time step, and "Error" is their largest deviation from 1.
V-18a and V-18b do the same for the cell size (nodal convergence), and
"Error" is the largest deviation of p from 2.
V-09 compares eclipse fractions, so its error is a fraction of an orbit. V-10,
V-12 and V-15 compare view and albedo factors (absolute error), V-11
orbit-average loads and V-16 exchange factors and net heats (relative error).
V-17 gives the error of Monte Carlo estimates in units of their standard error. The V-11 tolerance is the trapezoid
error of a cosine sampled every 30 s, $(\omega \Delta t)^2/12 \approx 1\times10^{-4}$, with a factor of two.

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
| V-14 | Heated sphere inside a sphere held at 250 K, ε = 0.8 and 0.3, steady | Grey-body exchange factor between two surfaces (D-020) | Closed form of the two-surface enclosure (Incropera), concentric spheres | 1e-6 K | T = 395.588914 K (expected 395.588914 K) | 0.0e+00 K | pass |
| V-15 | View factors between rectangles: aligned parallel (5 shapes, sides 0.05–6.7 times the gap) and perpendicular with a common edge (7 shapes, sides 0.2–5 times the common edge); 6 × 6 matrices of 4 closed boxes | Closed forms of Incropera Table 13.2 / Howell's catalog, made stable for distant plates (D-023) | Lambert's contour formula from each point of the emitting rectangle, integrated by 64 × 64 Gauss–Legendre (tests/view_factor_reference.py); box rows sum to 1 and A_i F_ij = A_j F_ji | 1e-7 (absolute) | cube: 0.199825 (opposite), 0.200044 (adjacent); 4 boxes: rows sum to 1 within 7e-16, reciprocity within 4e-17 | 2.3e-08 (absolute, worst of 12 pairs and 4 boxes) | pass |
| V-16 | Radiosity exchange factors of grey, diffuse enclosures: (a) concentric spheres, the outer one seeing itself; (b) two plates in a box whose four walls reradiate (ε = 0); (c) the 3U box with one end open to space, ε = 0.05, 0.86 and 1 on its five faces, at fixed temperatures | Radiosity network as radiative links, openings to space (D-024) | (a) two-surface closed form (Incropera); (b) Incropera's three-surface network with a reradiating surface; (c) the radiosity equations solved directly at the given temperatures | 1e-12 (relative) | R = 171.3596 cm² (spheres), 0.044599 m² (plates); open box: largest net heat 3.018 W | 1.4e-15 (relative; a 2e-16, b 2e-16, c 1e-15) | pass |
| V-17 | Monte Carlo view factors: two aligned parallel 1 m squares 1 m apart, two perpendicular rectangles with a common edge (0.34 × 0.1 m and 0.34 × 0.1 m), the closed 3U box (0.1 × 0.1 × 0.34 m); 200 000 rays per surface, fixed seed | Ray tracing from uniformly sampled points in cosine-weighted directions, nearest front-side hit (D-025) | Closed forms of V-15; each element compared in units of its binomial standard error sqrt(F (1 − F) / N) | 4 (standard errors) | worst abs(F_mc − F) = 2.1e-03 at N = 200,000 rays per surface | 2.8 standard errors (worst; parallel squares 0.4, perpendicular rectangles 0.8, 3U box 2.8) | pass |
| V-18a | Straight fin, base at T_b, adiabatic tip, linear exchange hP with T_inf along it, m L = 1, steady; N = 8, 16, 32 cell-centred nodes | Nodal (spatial) convergence: one node per cell, kA/Δx between neighbours, half a cell to the boundary (D-026) | Fin solution cosh(m (L − x)) / cosh(m L) (Incropera 3.6.2); observed order p = 2 | ±0.1 | p = 1.946, 1.973 (worst node, N = 8, 16, 32; from N = 4 to 8: 1.887); heat rate p = 1.987, 1.997 (N = 4, 8, 16); one node: heat rate -12.5 %, worst node 6.4 % of θ_b; N = 32: 0.012 % | 5.4e-02 (largest deviation of p from 2) | pass |
| V-18b | Slab insulated on one face, the other set to T_w at t = 0, compared at Fo = 0.2; N = 4, 8, 16 cell-centred nodes, dt = 1 ms (L²/α = 100 s) | Nodal (spatial) convergence of a transient: capacitance ρcAΔx per node (D-026) | Series solution, Bi → ∞ (Incropera 5.5); observed order p = 2 | ±0.1 | p = 2.002, 1.995 (worst node, N = 4, 8, 16); N = 2: 4.3 %, N = 16: 0.057 % of T0 − T_w; time error 0.9 % of the spatial error at N = 16 | 5.5e-03 (largest deviation of p from 2) | pass |
| V-19 | V-17 scenes plus the 3U box with +z removed, 200 000 rays per surface, seed 2026 | Non-negative least squares for closure and reciprocity (D-028) | V-15 closed forms including the missing face as escape, corrected matrices accepted by radiosity_R | 0.005 (absolute) | worst absolute error, raw 2.081e-03, corrected 1.969e-03 | 1.969e-03 (including escape) | pass |
| V-20 | Six faces of the centred 3U stack to their facing walls, 200 000 rays per surface, seed 2026 | Direct views with the stack present, after closure, reciprocity and symmetry (D-020) | Superposition of four aligned parallel-rectangle exchange areas per pair (V-15) | 0.005 (absolute) | end 0.504462 (exact 0.504064), long 0.953368 (exact 0.953585) | 3.984e-04 (absolute) | pass |
| V-21 | Circular SSO at 400, 500 and 800 km, six LTANs and six solar longitudes | Inclination and signed β from mean LTAN | J2 advance per revolution and inertial Sun dot orbit normal | 1e-10 deg | 108 cases, -84.272 to 82.970 deg | 4.263e-14 deg | pass |
| V-22 | Two differently coated faces at ±y on one node, 400 km, β = ±30° | Mean absorbed solar + IR power and emission to space | Illuminated fraction, half-disk Earth view and sum of εA | 1e-12 relative | absorbed 10.429783 / 4.308714 W, emitted 19.290614 W | 2.220e-15 (relative) | pass |
| V-23 | One node at 280 K + Q/G, independent uniform Q and G | Linear propagation and seeded sampling of the steady solver | Analytic derivatives and exact standard deviation (D-032) | 0.02 relative | linear 0.2581989 K, sampled 0.2572551 K | 3.710e-03 (relative) | pass |
| V-23b | V-23 with a 30 % half-width on G | Seeded sampling where the first-order value is wrong | Exact standard deviation (D-032) | 0.02 relative | sampled 3.72427 K, exact 3.71896 K; linear 3.47179 K is 6.6 % below exact | 1.427e-03 (relative) | pass |
| V-24 | Heater inside a 280 K spherical shell | Enclosure radiation, support conduction and three input effects | Scalar heat balance and implicit derivatives (D-036) | 1e-6 relative | heater 302.32694 K, standard uncertainty 0.94872 K | 2.384e-07 (relative) | pass |
| V-25 | Board pulse from 2.35 to 2.60 s | Off-grid switching, internal heat and transient peak | Piecewise exponential response (D-037) | 0.008 K | 280.933198 K at 2.60 s, 2 J | 6.827e-03 K | pass |
| V-26 | Two nodes and a sink in a conductive loop, pulsed and ramped loads, 200 s cycle, 25 s steps | Heat through every link over a periodic cycle | Steady equations of the cycle means (D-038) | 1e-9 relative | -70.7692 J (a to b), 250.7692 J (a to sink), 429.2308 J (b to sink) | 1.6e-14 (relative, worst of 3 links) | pass |
| V-27 | One node with τ = 10 cycles, tenth cycle after a cold start | Distance from the periodic state | Exact exponential decay towards the periodic state (D-038) | 0.001 K | 7.8098 K from periodic (exact 7.8094 K), while the last cycle changed by 0.7432 K | 3.7e-04 K | pass |
| V-27b | One node that only radiates, 20 000 J/K, second 5400 s cycle after a start at 293.15 K, 30 s steps | Distance from the periodic state as `assess` counts it (with minus without `periodic`) | Constant load, so the periodic state is the balance at 248 K (D-043) | 1e-4 K | 44.0638 K from periodic (exact 44.0638 K), linear estimate 35.25 K | 3.3e-06 K | pass |
| V-28 | One node with a 5 W heater, 290 to 292 K, read every 10 s, 0.5 s steps | Switching decisions and temperatures of a sampled thermostat | Exact exponentials with their own switching decisions (D-039) | 0.02 K | 26 switches at the same readings | 2.3e-03 K | pass |
| V-28b | Same node, read every 0.1 s | Duty cycle over whole on-off cycles | Continuous sensing, tau ln(20/18) on and tau ln(32/30) off (D-039) | 0.01 relative | duty cycle 0.62013 (continuous 0.62014) | 3.2e-06 (relative) | pass |
| V-29 | One node, 10 W for 600 s of every 2000 s, limits 300 and 320 K, 1 s steps, twelfth cycle | Margins to both limits of a periodic temperature | Exact periodic exponentials (D-043) | 0.05 K | -7.126 K to the lower and -12.170 K to the upper limit (exact -7.132, -12.181), estimated error 0.033 K | 1.1e-02 K | pass |
| V-29b | Same run | Start and end of three breaches, linear between samples | Logarithms of the same exponentials (D-043) | 1.0 s | 0.0 to 85.4, 373.2 to 865.8, 1559.3 to 2000.0 s | 0.27 s | pass |
| V-30 | V-28 with the heater stuck on, a cutoff opening at 300 K and closing at 296 K, read every 10 s | Cutoff in series with a failed thermostat | Exact exponentials with their own switching decisions (D-045) | 0.02 K | 9 switches at the same readings, at most 300.04 K | 2.8e-03 K | pass |
| V-31 | Two plates that only radiate, 150 and 2700 J/K, 5.5 W for 3240 s and 0.5 W for 2160 s, 2 s steps | Periodic state found directly | Closed-form heating and cooling times of a radiating plate (D-049) | 0.02 K | thin 257.954 to 298.598 K (exact 257.948, 298.603), thick 279.088 to 281.487 K (exact 279.088, 281.487) | 6.7e-03 K | pass |
| V-32 | Smooth non-metals with normal emissivities from 0.4 to 0.999 | Hemispherical emissivity from a normal one | Fresnel's equations integrated in closed form (D-052) | 1e-12 | 0.4: 0.4247, 0.5: 0.5142, 0.67: 0.6582, 0.82: 0.7812, 0.88: 0.8317, 0.96: 0.9082, 0.99: 0.9518, 0.999: 0.9825 | 1.3e-15 | pass |
| V-32b | Silver coated Teflon, 5 mil, 300 K, measured normal emissivity 0.805 ± 0.010 | The same conversion on a real coating | 0.76 from calorimetry, Heaney, NASA GSFC 1974, p. 7 (D-052) | 0.010 (accuracy of the normal value) | 0.769 | 0.009 (1.2%) | pass |

V-17 convergence (`python experiments/mc_view_factors.py`): for the 3U box
with N = 10³ … 10⁶ rays per face and ten seeds each, the RMS error over the 30
off-diagonal elements is 0.88–1.11 times the binomial prediction
$\sqrt{F(1-F)/N}$, and log(RMS) falls with log(N) at a slope of −0.508
(expected −1/2): 1.2·10⁻² at 10³ rays, 4.0·10⁻⁴ at 10⁶. Raw estimates
generally violate reciprocity. V-19 checks the optional correction before
the matrices enter `radiosity_R` (D-028).

V-18 (nodal convergence): the error is the largest difference between a
node's temperature and the exact solution at that node's position (cell
centre), as a fraction of θ_b (V-18a) or of T0 − T_w (V-18b). Halving the
cell size should quarter it: p = log2(e_N / e_2N) → 2. In the fin the worst
node is always the one next to the base, linked to the fixed temperature
through half a cell; it reaches p = 2 later than the base heat rate (from
N = 4 to 8: 1.89 against 1.99, both printed in the row), so V-18a is judged
on N = 8, 16, 32. In V-18b the time step is set so
that the backward-Euler error stays near 1 % of the spatial error at N = 16
(estimated from a run at 2 dt, printed in the row); a coarser step would
mix the two and lower p.

V-19 compares each corrected factor and each row's escape to the same
geometry in closed form. For the open box the reference escape is the view
to the omitted end. The absolute tolerance 0.005 is a regression threshold
for these fixed scenes and sample size. After fitting, errors are correlated
and the raw binomial standard errors no longer apply. Tests check closure
and reciprocity separately to numerical precision. See D-028 for the
20-seed comparison, including the escape error.

V-20 checks the two distinct facing pairs (end gap 45 mm, side gap 10 mm).
For centred intervals of widths A and a with A > a, the overlap at offset
x is the difference of two triangular functions, of half-widths (A+a)/2
and (A−a)/2. Multiply by the corresponding overlap along the other axis.
The four terms integrate to four equal-rectangle exchange areas with
signs +, −, −, +. Divide the sum by the emitting stack face area.
These rays travel entirely outside the convex stack. The comparison tests
direct views, with the same absolute tolerance as V-19. Separate tests
compare the grouped heat flows to the twelve radiosity equations at
unequal temperatures. Neither check measures spacecraft temperature accuracy.

V-21 compares the signed angle to the inertial vector calculation for
108 combinations of altitude, mean LTAN and season. The two calculations
share a circular Earth orbit, first-order J2 and 23.44° obliquity.
Their difference measures arithmetic agreement within this approximation.
A separate regression checks the 7000 km geocentric radius example from
the [FreeFlyer University Guide](https://ai-solutions.com/wp-content/uploads/2023/04/FreeFlyerUniversityGuide.pdf#page=198)
to 0.0003° in inclination, allowing for the different constants.

V-22 uses a 0.03 m² panel with solar absorptivities 0.85 and 0.20 and
emissivities 0.8 and 0.6 on its +y and −y faces. Test fluxes are
1000 W/m² solar, 200 W/m² Earth IR and zero albedo. With ρ the angular
Earth radius, each side sees a factor (ρ − sin(2ρ)/2)/π. Multiply the
illuminated side's solar power by the sunlit fraction and add both IR terms.
The net power emitted to 3 K space at 300 K uses R = (0.8 + 0.6) × 0.03 m².
The reported error is the largest relative error across both mean inputs
and the emitted power. Separate tests include reflected sunlight and compare
one combined history with the sum of two separately recorded histories.

V-23 evaluates the steady solver for a node connected to a 280 K sink.
Independent uniform inputs have means q = 5 W and g = 0.25 W/K and
half-widths a = 0.10 W and b = 0.0025 W/K. The rise X = Q/G has moments
E[X] = q atanh(b/g)/b and E[X²] = (q² + a²/3)/(g² − b²), from integrating
1/G and 1/G² over the uniform support. The exact standard deviation is
0.2582130 K. The first-order reference is
sqrt(((a/g)² + (qb/g²)²)/3) = 0.2581989 K. Compare linear propagation
against the latter and the sample standard deviation (16,384 solves,
PCG64 seed 817) against the former. Report the worse relative error.
The 2% regression threshold applies to this seeded calculation only.
A separate unit test checks linear propagation to 1e-6 relative.

In V-23 the exact and first-order references differ by only 5e-5, so the
case cannot tell which one the sampling follows. V-23b widens b to
0.075 W/K. The exact standard deviation is then 3.71896 K and the
first-order value 3.47179 K, a gap more than three times the tolerance.

V-24 compares the heater rise, three signed one-standard-deviation effects
and combined standard uncertainty against a separate scalar root solve
and the analytic derivatives in [note 07](docs/notes/07-uncertainty-and-correlation.md).
The reported error is the largest relative difference. Central differences
use 1% of each half-width. A unit test repeats at 0.5%. The Monte Carlo
sample in the worked example is illustrative and outside this criterion.

V-25 applies 8 W for 0.25 s to a 2 J/K board with a 1 W/K link to a
280 K sink. Its rise during the pulse is 8(1 − exp(−Δt/2)) K, followed
by exponential decay with the same 2 s time constant. Check both events,
2 J of heat and the peak time before testing maximum absolute error over
the history at a maximum step of 1/32 s. The coarse 1 s test in
`tests/test_mission.py` checks the same transitions and peak refinement.

V-26 repeats a 200 s cycle 80 times. Node a (50 J/K) receives 6 W for 30 s,
node b (120 J/K) a constant 0.5 W plus a ramp from 0 to 4 W. Links are
0.4 W/K between them, 0.2 and 0.3 W/K to a 290 K sink. Storage vanishes
over a periodic cycle, so the mean temperatures solve the steady equations
with the mean loads, also for the discrete solution at any step. The two
links to the sink carry 680 J together, which is the total input.

V-27 heats a 1000 J/K node for 200 s of each 1000 s cycle at 10 W, with a
0.1 W/K link to the sink. A cycle removes 9.5 % of the distance to the
periodic state. The change over a cycle is therefore about ten times
smaller than the distance that remains.

V-27b has an εA of 0.02 m² to space at 3 K and a load that balances the radiation at
248 K. The node starts each cycle at its largest distance. Radiation weakens
towards 248 K, so an estimate linearised at the temperatures of the run is too small.

V-28 uses C = 100 J/K and G = 0.1 W/K to a 260 K sink, so tau = 1000 s and
the heater drives the node towards 310 K. The reference steps from reading
to reading with exact exponentials and decides on its own temperatures. The
case fails if a switch happens at another reading. V-28b starts at the
lower limit and counts whole on-off cycles only.

V-29 uses C = 100 J/K and G = 0.1 W/K to a 280 K sink. The temperature is
below 300 K at the start and the end of the cycle and above 320 K in between.
The reported numerical error, estimated from a second run with half the step,
has to cover the actual error. V-29b times those three breaches.

V-30 starts at 280 K with the heater on. Without the cutoff the node would
settle at 310 K. The highest temperature passes 300 K by the change over
one sample at most.

V-31 needs no start temperature. For constant heat q a plate with
C dT/dt = q − σRT⁴ has a closed form for the time between two temperatures. The
reference finds the coldest temperature from which the plate, heated for the time
in sunlight, cools back in exactly the time in eclipse. R is 0.01 m², the sink at
0 K. The error is that of the time step: it is ten times larger at 20 s.

V-32 checks the integration only: both sides use Fresnel's equations for a smooth,
opaque surface. V-32b asks whether that is good enough for a real coating. The normal
value is typical for 21 samples, the calorimetric one comes from other samples of the
same material. Its tolerance is the stated accuracy of the reflectometer. The film is
partly transparent and has silver behind it, so Fresnel's equations do not describe it
exactly. The function follows the published curves of
NASA/TP-2005-212792, figures 1.1-5 and 1.1-6, within 0.001 for non-metals and 0.002
for metals (`tests/test_emissivity.py`). No measured pair was found for paint,
anodize or solar cells.

The optional YAML example reproduces the V-03 solution and the transient
history of the equivalent network built in Python.

Pre-check of the expected backward-Euler error for V-04 from
$\frac{\Delta t}{2e\tau}\Delta T$: 0.018 K, well inside the 0.05 K tolerance.

## Reference data and solutions

No physical experiment is planned at present; see DECISIONS.md D-012.

| ID | Case | Feature tested | Expected | Tolerance | Obtained | Error | Status |
|---|---|---|---|---|---|---|---|
| R-01a | Orbit-average absorbed heat of a 1 ft unit box (α = ε = 1 on all faces), nadir pointing, 220 nmi, β = 0–90° (8 values) | Direct solar, Earth IR, exact albedo and cylindrical shadow together (D-014 to D-016), against an independent tool | TSS Monte Carlo ("detailed solution"), Rickman (NASA JSC), TFAWS paper, Table 1 | 1 % (relative; TSS uses 10 000 rays per surface and component) | 608.0 Btu/hr at beta = 90 (TSS 607.4); simple model vs Rickman's closed form within 0.09 Btu/hr at all 8 beta | 0.22 % (worst of 8 beta, at beta = 70) | pass |
| R-01b | Albedo factor of one side of a flat plate tilted 30° from nadir, θ_s = 0, 60, 90°, φ_c = 0, 90, 180°, 720–3510 km | Exact albedo face by face: azimuth effect and sunlit ground beyond the terminator (D-016) | Numerical integration by Convair (Ballinger and Christensen 1961), reproduced in Bannister, NASA TN D-2750, Figure 18, read from the page scan | 0.015 (absolute; source uncertainty: the figure's dashed F_E curve lies 0.007–0.013 above its closed form) | 46 readings; azimuth spread at theta_s = 60, 1766 km: 0.049 (figure 0.049); the figure's dashed F_E curve is 0.013 off its closed form | 0.010 (absolute, worst of 46 readings) | pass |
| R-01c | Absorbed albedo flux on one plate (α = 1) over one orbit, 51–55 samples (51 at β = 80°): facing the flight direction at 408 km (β = 0, 45, 80°) and at 300 and 1000 km (β = 0°), facing nadir at 408 km (β = 0°) | Exact albedo along the orbit, terminator included, against an industry tool (D-016, D-022) | ESATAN-TMS results of Meijering, TU Delft MSc thesis (2024), Table 4.1; time series from the thesis repository at commit 2658c76 | 3 % (RMSE in % of the case's mean albedo; one albedo coefficient fitted to all six cases) | a = 0.306; RMSE 1.4, 0.4, 1.6, 1.9, 0.7, 1.6 %; with a fitted to the other five cases 1.5, 1.6, 1.6, 1.9, 0.8, 1.7 % (simple model, own fit a = 0.304: 12.7, 0.6, 12.6, 16.6, 10.0, 23.4 %) | 1.9 % (worst of six cases) | pass |
| R-02 | Heated plate with edge contact and one emitting face | 384 thermal cells, four area means, 181 times per region | Separate scikit-fem transient calculation (D-033) | 0.15 K maximum absolute | RMS 0.03073 K, largest difference at heater (58 s) | 0.10767 K | pass |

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

R-01b notes. Figure 18 of TN D-2750 has linear axes and both the integrated
curves (solid) and the cos θ_s approximation (dashed) for a plate tilted
γ = 30° from nadir; θ_s is the Sun angle from the local zenith and φ_c the
azimuth of the tilt from the Sun's azimuth (0 = tilted towards the Sun), as
in our local frame. The values were read from a 300 dpi scan
(`experiments/bannister_fig18.py` prints the raw readings; the PDF is public,
NTRS 19650019693). The integrated curves are not Bannister's own: he
reproduces them from the Convair reports (Ballinger and Christensen 1961), so
this case tests our exact model against Convair's numerical integration. The
reading error is about 0.001 (two independent readings agree to that). The
tolerance reflects the source: the figure's dashed F_E curve, whose closed
form is known (V-10), lies systematically above it, by +0.007 at 1242 km to
+0.013 at 3510 km; the Earth radius moves it by only 0.0003, and Bannister
gives ±2 % of F_max (0.013–0.016 here) for the polynomial fit he probably
used for the dashed curves. The solid curves show no such trend: our model
differs from them by −0.001 to +0.005 on average per altitude band, 0.010 at
most. The simple model would miss the tolerance at 32 of the 46 readings. The source's Earth
radius is not stated; WGS 84 is used. What this case adds to R-01a: at
θ_s = 60° the three azimuths differ by about 0.05 (0.049 at 1766 km in the
figure and in our model), and at θ_s = 90° the plate still gets 0.02–0.06
from ground beyond the terminator; the simple model gives the same value for
all azimuths and zero at θ_s = 90°. Bannister estimates the error of the
cos θ_s approximation as "less than ±5 % of F_max" without defining F_max; if
it is F at θ_s = 0 for the same plate and altitude, his own figure exceeds it
above about 1000 km (at 1763 km: 0.058 at θ_s = 90°, φ_c = 0, against
F = 0.521, i.e. 11 %).

R-01b plot: `docs/images/r01b_bannister.png`, made by
`experiments/r01b_plot.py` from the readings in `tests/models.py`. It shows
the albedo factor against altitude (600–3600 km) for the seven curves of
Figure 18: our exact model as lines and the 46 readings as markers lie on top
of each other for all three Sun angles and all three azimuths, while the grey
simple-model lines run above the readings at θ_s = 0° at high altitude, cannot
separate the three azimuths at θ_s = 60°, and are zero at θ_s = 90°.
`python experiments/r01b_plot.py FILE.png --social` draws the same data and
model as a 1080 × 1350 px figure for phone screens (not kept in the
repository): large type, the three Sun angles labelled on the lines, and the
worst of the 46 differences (0.010) in the title.

R-01c notes. Meijering compared his own Python code (simple albedo model,
a = 0.294) with ESATAN-TMS for six plate cases and found albedo errors of
5.8–23.4 % (thesis Table 4.1), growing with altitude and largest near the
dark side; he left the cause open as future work. The ESATAN time series are
in the thesis repository (folder `ESATAN/`), which states no licence, so they
are not copied here; the author agreed to this use (D-022).
`python experiments/r01c_esatan.py PATH [--plot FILE]` reads them from a
clone and prints every number of this row.
ESATAN's inputs are not stated; they are inferred from the data. The solar
constant is 1414 W/m²: the direct-solar peaks of all six cases match it to
0.03 %. Earth IR comes out at 238.2–239.7 W/m² on the flight-direction faces
but 236.5 W/m² on the nadir face, i.e. ESATAN's nadir view of the Earth is
about 1 % below that of a Lambertian sphere; the cause is not known (planet
discretisation in ESATAN is a guess, not checked). The albedo coefficient is
fitted: one value for all six cases tests the shape of each curve and the
ratios between the cases, not the coefficient. Fitted per case, a is
0.305–0.310 and the exact model's error drops to 0.02–0.20 %; with a = 0.3
fixed it is 2.7–4.7 % (simple model 2.1–23.3 %). The simple model, even with
its own best coefficient, stays 10–23 % off on the flight-direction faces:
its curve is symmetric about noon, while the real one is shifted earlier: a
face looking ahead sees the ground the spacecraft is about to fly over, so
its albedo rises and falls before the sub-satellite Sun angle says it should.
At nadir the simple model is good (0.6 %). The thesis's Table 4.1 uses
another definition of the percentage (its code divides by the mean of its
own model on a fine angle grid and drops outliers), so it is not compared
number by number; its pattern is the same (small at nadir, largest on the
flight-direction faces and at 1000 km), which points to the simple model,
not to the coefficient or the orbit, as the cause of the discrepancy
reported there. The fitted coefficient is not tuned to each case: fitted to
five cases and tested on the sixth, the exact model stays within 0.8–1.9 %.
The samples are not equally spaced in time and the RMSE weights them
equally. Time is matched by
orbit angle from noon: ESATAN's period differs from ours by 0.03–0.05 % across the tested altitudes.

R-01c plot: `docs/images/r01c_esatan.png`, made by
`experiments/r01c_esatan.py` (needs the thesis repository, see above). It shows
the absorbed albedo flux over one orbit on a plate facing the flight
direction at 408 km and 1000 km (β = 0°): the ESATAN points lie on our exact
model in both panels, while the grey simple-model curve, symmetric about
noon, lags behind them: it falls later after noon and rises later before
noon, most visibly at 1000 km.

### R-02 Heated plate

![Plate histories and signed differences for four area averages](docs/images/r02_plate.png)

Compare one 6 W heating pulse and subsequent cooling on a thin plate.
At each integer second from 0 to 180, compare the same four 20 × 20 mm
area means. The pass criterion is the largest absolute difference across
all 724 pairs. RMS is descriptive. Sampling includes the switch at 60 s.
This criterion says nothing about peaks between samples or within a patch.

| Region | FEM peak (K) | Nodal peak (K) | Largest absolute difference (K) |
|---|---:|---:|---:|
| Mount | 284.266 | 284.258 | 0.0130 |
| Heater | 291.145 | 291.253 | 0.1077 |
| Upper | 287.339 | 287.328 | 0.0185 |
| Far | 290.542 | 290.516 | 0.0325 |

The largest difference occurs 58 s into the heating pulse. Around the
heater the nodal temperature is higher. The mount peaks 29 s after
switch-off in both calculations. A separate 864-cell check lowers the
largest difference to 0.06265 K. See [D-033](DECISIONS.md#d-033-transient-plate-reference)
for convergence, inputs, energy and limitations.

The [reference CSV](experiments/reference/r02_fem.csv) was produced by
[the standalone FEM script](experiments/r02_fem.py). The validation
updater reruns the network against this file without altering it.
Recompute the FEM data and compare in memory with
`python experiments/r02_plate.py --refine` after installing the `fem` extra.
The data are noiseless synthetic temperatures. S-01 remains separate.

## Synthetic test data

| ID | Case | Status |
|---|---|---|
| S-01 | Synthetic R-02 calibration records and two-pulse prediction records | Baseline, fit, recovery and held-out prediction checked at seed 901. Synthetic only. |

The noiseless calibration source is the original R-02 CSV. The
[reserved excitation](experiments/reference/s01_holdout_fem.csv) uses the
same geometry and properties with a 420 J two-pulse input. Against the
finer FEM grid the last mesh change is 0.01642 K and the last time-step
change is 0.00245 K. Both are below the 0.03 K numerical check for this
benchmark. These figures concern the forward FEM calculation only.

At seed 901 both generated runs retain 724 rows, including three missing
readings and one suspect spike per run. The guard checks the expected
source and role, sensor geometry, time grid, heater history and boundary
temperatures. The calibration audit uses only 720 good records after
applying the known sensor corrections once.

| Calibration component at seed 901 | RMS (K) |
|---|---:|
| Corrected observation minus clean FEM | 0.051279 |
| FEM minus nodal at the generating parameters | 0.030795 |
| Nodal at generating parameters minus nodal at starting parameters | 0.209556 |
| Corrected observation minus starting model | 0.219723 |

Signed differences add per observation. Their RMS values generally do
not add. The 0.030795 K component uses the good subset, while R-02 uses
all 724 pairs. See [D-034](DECISIONS.md#d-034-synthetic-plate-observations)
for the data contract. No experimental correlation has been performed.

### S-01 fit and prediction

At seed 901 fit a 384-cell nodal plate to one 360 J pulse. Use the same
parameters for the separate 420 J two-pulse prediction. Statistics pool
720 usable observations per run across four regions. Residuals are
corrected observations minus predictions in kelvin.

| Profile | Initial RMS (K) | Final RMS (K) | Final mean (K) | Largest absolute error (K) |
|---|---:|---:|---:|---:|
| Calibration | 0.219723 | 0.059642 | −0.002986 | 0.197310 |
| Held-out prediction | 0.183312 | 0.058401 | −0.005381 | 0.207707 |

Both pooled RMS values improved and fell below the study target of 0.10 K.
At 36 s the model overpredicts the held-out heater reading by 0.208 K.
An RMS threshold does not constrain each individual reading.

| Parameter | Start | FEM input | Fit | Relative error |
|---|---:|---:|---:|---:|
| Total contact conductance (W/K) | 0.20 | 0.25 | 0.248579 | −0.57% |
| Emissivity | 0.70 | 0.80 | 0.815637 | +1.95% |

Both pass the 10% relative recovery check. A separate noiseless inverse
test with the same 24-cell model in both directions recovered both inputs
within 1e-5 relative error. That test checks the inverse implementation.

![Heater temperatures and residuals for both synthetic profiles](docs/images/s01_fit.png)

The heater errors cluster in time. Refining only the calibration mesh to
864 cells at fixed G and ε lowers heater RMS from 0.07675 K to 0.05666 K
and its one-second correlation from 0.50 to 0.20. Spatial resolution
contributes to the discrepancy. Fitting the noiseless FEM history with the
same 384 cells still gives G −0.72% and ε +1.51%, and −0.40% and +0.63%
with 864 cells (`python experiments/s01_bias.py --refine`). The mesh error
is absorbed by the parameters while the RMS stays near 0.03 K. These
results concern one synthetic plate, one seed and two excitations. See
[D-035](DECISIONS.md#d-035-bounded-thermal-correlation) for the procedure.
