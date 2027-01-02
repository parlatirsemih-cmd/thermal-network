# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 the API may still
change between minor versions; such changes are listed under **Changed**.

## [Unreleased]

### Added

- `hemispherical_emissivity` converts the normal emissivity that coating tables list
  into the hemispherical one that a radiating node needs, for non-metals and bare
  metals (D-052, V-32, V-32b).
- The 3U example loses electricity between solar cells and loads. The lost part becomes
  heat on a power board of its own (D-053).
- Solar cells in whole numbers, also on the end faces, titanium rods under the payload and
  a rule for the payload in the hottest orbits (D-053).
- `examples/cubesat_design.py --options` compares the layouts that were considered.

### Changed

- The 3U example uses hemispherical emissivities instead of the normal ones of the
  tables. It gets 2 to 3 K warmer (D-052).
- The selected design of the 3U example is another one. It meets every published limit
  with its uncertainty allowance, and the cells feed the heaters over the full input
  ranges. In 0.3.0 the power was missing for that (D-053).
- A node whose time constant is close to a tabulated averaging time is judged in both
  environments (D-053).
- In survival mode the battery keeps its charging limits, 0 to 45 °C instead of −20 to
  60 °C. An end at the Sun does not have to last any more. The example says how long the
  battery bridges it (D-053).
- The report lists operating limits that do not pass, or else the two thinnest margins.

### Fixed

- `examples/cubesat_design.py` stopped with "no heater power found" for one of its
  designs with the new values. The iteration converges slowly there and may now take
  twenty steps instead of ten.
- `solve_transient` rejected some runs of `n * dt` with `dt = P / n` and a load table over
  `[0, P]`, because `n * dt` can exceed `P` by a rounding error (D-011).
- Some scripts stopped with a `UnicodeEncodeError` on Windows when their output went to a
  file. They now print only characters that a Windows code page can show.
- `assess` took a radiating node that is still cooling down for closer to its periodic
  state than it is, and could pass it. The distance is now exact (D-043, V-27b).
- `assess` estimated the numerical error from all temperatures of a node, also if the
  limit holds only in some modes or at switch-on. It now uses the times at which the
  limit holds (D-043).
- Next to a thermostat that never repeats its pattern, such a limit could pass after two
  cycles. It now needs 32 assessed cycles and is unresolved before (D-043).
- A mode that lasts from the end of a periodic run to its start no longer counts as
  switched on at the start, unless `periodic=False` (D-043).
- A node without a path to a boundary passed if such a thermostat was in the model. It is
  now rejected with a `ValueError` (D-043).

## [0.3.0] - 2026-12-23

From a temperature history to a design review: missions with heaters, heat flows,
requirements with verdicts, and a 3U example worked through to a review report.
Nothing was removed from the API. Models written for 0.2.0 run unchanged, but may now
give an `InputWarning`.

### Added

**Missions and heaters**

- `solve_mission` with `MissionCase` and `MissionMode`: repeated operating modes,
  eclipse events, prescribed boundaries and external loads. The time steps end on every
  event. Heat and electrical consumption are kept apart (D-037, V-25).
- `Heater`: a sampled thermostat with hysteresis, its own sensor node, and stuck-on
  and stuck-off faults (D-039, V-28, V-28b).
- `Cutoff`: an over-temperature switch in series with a `Heater`. It also stops a
  heater that is stuck on (D-045, V-30).
- `solve_periodic` finds the state of a cycle that repeats itself with Newton's method,
  in a few cycles also for slow nodes (D-049, V-31).

**Checks of a result**

- `heat_flows`: conduction, radiation, loads and storage per node and link over one
  cycle. A balance that does not close is an error (D-038, V-26).
- `periodic_error`: how far each node still is from its periodic state (D-038, V-27).
- `Requirement`, `Allowance`, `assess` and `governing_case`: temperature limits per
  mode or at switch-on, margins with and without an uncertainty allowance, and the start
  and duration of every breach. A missing allowance, case or convergence check keeps a
  verdict from being "pass" (D-043, V-29, V-29b).
- `InputWarning` for inputs that are probably mistakes: temperatures in °C, areas
  in cm², an inclination in radians, a surface added twice or never (D-048).

**3U example**

- A review report in `examples/reports/cubesat_3u`: Markdown pages made from CSV and
  JSON files, with temperatures, uncertainty, heat paths, design changes, verdicts and
  what every assumption is worth. `examples/cubesat_report.py --check` computes it again
  and compares (D-050).
- `examples/cubesat_cases.py`: a case list over environment, β, attitude and power mode,
  with orbits on which the cells cannot deliver the load (D-040, D-044, D-046).
- `examples/cubesat_boards.py`: payload, computer, transceiver and magnetorquer board as
  nodes of their own. The transceiver reaches 65.6 °C while transmitting, where one
  node for the whole stack gives 49.2 °C (D-044).
- `examples/cubesat_requirements.py` checks published limits (D-043, D-046),
  `examples/cubesat_design.py` compares coatings, mounts, panels and heaters (D-047).
- `examples/cubesat_mission.py` and `examples/cubesat_heater.py`: a start-up over two
  orbits and a battery heater.

**Studies**

- `experiments/benchmark.py`: run times of the 3U and of plates with up to 900 nodes
  (D-051).
- `experiments/s01_bias.py`: how much of the error of fitted parameters comes from the
  mesh (D-035 amendment). V-23b tests sampling where first-order propagation is 6.6 %
  low.

### Changed

- The 3U example is another spacecraft than in 0.2.0. Its cells deliver exactly the
  electricity used inside. Before, cold cases lost 5.4 W of sunlight while 2.3 W was
  used, and hot cases gained the dissipation without a source (D-020 amendment). The
  battery also radiates to the electronics (D-041). Limits, powers and cells of 30 %
  come from published sources (D-046). Battery extremes of the nadir sweep change from
  −18.1 and 44.8 °C to −17.4 and 38.6 °C.
- `examples/cubesat_uncertainty.py` uses 14 inputs with published ranges in the three
  orbits that set the battery's envelope. Its result files changed (D-042, D-044).
- The solvers read the links of a model once per solve instead of in every Newton
  iteration. Results are the same to rounding.

### Fixed

- The README names all nodes of the 3U example that are outside their limits, not only
  the battery. Note 05 describes the current interior radiation model.
- A test compares two separate readings of the NASA design tables. A wrong digit in
  most pairs went unnoticed before (D-017 amendment).

## [0.2.0] - 2026-12-20

### Worked example and release checks

- Add notes 06 and 07, a runnable enclosure example and a separate
  scalar reference for its heat balance and signed sensitivities (V-24).
- Group evidence by scope in the validation matrix. The update script
  now exits with a non-zero status if any computed case misses its limit.
- Restore the historical 3U radiation comparison after the model builder
  began passing a ray seed. Cover both the baseline and approximate paths.
- Test source versions, chapter navigation and validation coverage.
  Add an installed-wheel CI job with the optional FEM dependency.
  S-01 uses synthetic observations. Hardware correlation remains open.

### Bounded thermal correlation

- Add `FitParameter`, `FitResult`, `Residual`, `fit_thermal_run` and
  `evaluate_thermal_run`. Report active bounds, local identifiability
  and noise-only parameter scales.
- Fit S-01 on a single pulse and predict a reserved two-pulse profile.
  Separate noiseless recovery, synthetic FEM comparison and the
  fixed-parameter mesh check (D-035).

### Synthetic plate observations

- Add `read_thermal_csv`, `ThermalRun` and `Observation` for labelled,
  synchronised thermal histories with per-channel quality flags.
- Generate S-01 calibration and held-out records with separate random
  streams. Audit the pre-fit residual on calibration data only (D-034).
- The two R-02 implementations now accept one-second heater schedules.
  The original pulse and stored reference remain unchanged.

### Separate finite-element comparison

- R-02 compares a transient plate network with an independently assembled
  scikit-fem solution (D-033). Add a frozen synthetic CSV, a regeneration
  script, a plot, energy checks and separate space and time studies.
- The optional `fem` extra enables FEM regeneration. Standard tests and
  the validation table use the stored reference. The solver is unchanged.

### Uncertainty and sensitivity

- Add `UniformInput`, `linearized_uncertainty` and `monte_carlo` for independent
  symmetric uniform inputs, with retained failed draws (D-032, V-23).
- Add `examples/cubesat_uncertainty.py` with paired 3U cases, signed local
  effects, empirical quantiles, CSV/JSON outputs and separate time-step
  and ray-seed checks. The default 3U model retains its original inputs.

### Orbit and model inputs

- `CircularOrbit.from_ltan` builds a fixed-β sun-synchronous snapshot from
  altitude, mean LTAN and solar longitude. The helpers `sso_inclination`
  and `sso_beta_deg` also drive the note 04 sweep (V-21, D-030).
- `examples/sso_panel.py` compares four seasons for a two-sided panel.
  V-22 verifies the heat absorbed and emitted by both faces on one node.
- `load_model_yaml` reads version 1 networks with the optional `yaml` extra
  (D-031). The `dev` extra includes the reader and its type stubs.

### Input guards and distant geometries

- **Changed** — `CircularOrbit` requires at least 100 000 m. Use `400e3` for 400 km.
- The solvers check the power balance when Newton steps repeatedly hit
  the lower temperature limit. A cooling bound for nodes with only fixed
  neighbours catches some impossible runs even at coarse time steps (D-029).
- In distant frames closed ray tracing aligns shared edges within a bounded
  rounding tolerance. Use local coordinates for small features.
- The README clarifies units and R-02 status. The ESATAN period difference
  spans 0.03–0.05 % across the tested altitudes.

- The 3U preview samples both signs of beta. It identifies reduced coverage
  in text, plot and return value and suppresses design margins. Use the full
  example for the nominal envelope.
- The Earth view calculation now handles grazing roundoff and checks angles
  in radians. Direct albedo calls require finite unit vectors within 1e-6.
  The steady solver rejects infinite tolerance.
- Radiosity reciprocity is checked per surface pair. Inconsistent small
  exchanges previously masked by a larger pair can now raise ValueError.

### Added

- `monte_carlo_view_factors(..., enforce="closed")` and `enforce="open"`
  fit non-negative, reciprocal factors with row balances, including
  sampled escape to space in open scenes. The trace checks for asymmetric
  visibility before fitting. The default still returns raw fractions.
  V-19 compares four scenes to analytic solutions. Run
  `python experiments/enforce_view_factors.py` for the seed study (D-028).
- Optional extra `plot` (matplotlib) for the example and experiment plots:
  `pip install -e ".[plot]"`.
- `py.typed` marker: type checkers use the package's type hints.
- README: an orbital-loads example; a test runs every README example.
- Package metadata: project URLs, keywords and classifiers; mypy also checks
  `examples/`.
- Theory notes 4 (orbit, eclipse, attitude) and 5 (environmental loads and
  the hot/cold workflow), with `experiments/orbit_notes.py` for their numbers.
- V-20 checks six direct stack-to-panel views against closed forms.
- `experiments/cubesat_node_count.py` compares mean and local extremes on
  the +y panel at three resolutions, with optional temperature maps.
- Notes website (https://parlatirsemih-cmd.github.io/thermal-network/):
  Zensical with MathJax, built in strict mode on every push and pull request
  and published from `main` (`mkdocs.yml`, `.github/workflows/docs.yml`,
  `docs` extra; D-021).
- `monte_carlo_view_factors`, `Rectangle` and `box_rectangles`: view factors
  of one-sided flat rectangles by ray tracing, with shadowing and openings
  (V-17, D-025); `experiments/mc_view_factors.py` for the convergence study.
- `radiosity_R` and `add_enclosure`: exact exchange factors of an enclosure
  of grey, diffuse surfaces, with openings to space, as radiative links
  (V-16, D-024).
- `thermal_network.view_factors`: view factors between aligned parallel
  rectangles and between perpendicular rectangles with a common edge, and the
  6 × 6 matrix of a closed box (V-15, D-023).
- Validation case R-01c: albedo on a flat plate against ESATAN-TMS results of
  a TU Delft MSc thesis, six cases (`experiments/r01c_esatan.py`, which reads
  the data from the thesis repository; figure `docs/images/r01c_esatan.png`;
  D-022).
- `experiments/r01b_plot.py --social`: the R-01b figure laid out for phone
  screens (1080 × 1350 px).
- Validation case V-18 (D-026): nodal (spatial) convergence of cell-centred
  nodes, a steady fin (V-18a) and a transient slab (V-18b) against their
  analytic solutions; observed order of the largest nodal error 1.95–2.00.
- `experiments/albedo_models.py --social FILE`: the orbit-average errors of the
  simple albedo model on five faces at β = 60° (D-016) as a 4:5 bar chart for
  phone screens; the printed tables are unchanged.

### Fixed

- The 3U example now refines every gap above 0.25° next to an extreme.
  Both time-step comparisons contribute to the first-order error estimate
  for the reported step. Notes 3 and 5 give the scaling (D-020).
- Short solar pulses now include samples across grid and orbit boundaries
  (D-027). The grazing regression stays within 0.1 % of its analytic energy
  at all tested phases. `LoadTable` prevents field replacement and re-enabling
  array writes. Closed groups of perfect reflectors raise `ValueError` even
  when every surface is a reflector.
- Theory notes, after an independent review: a steady state needs a path to
  a boundary node from every connected group of diffusion nodes, and only
  the block of the diffusion nodes is positive definite (notes 1, 2); Bi
  through a panel's thickness says nothing about in-plane gradients (note 1);
  Newton is quadratic only at a simple root (note 2, `solve_steady`); with
  radiation the modes can be complex, the explicit-Euler stability limit is
  not always twice the positivity bound, C/Δt does not always improve the
  condition number, and transient sensitivities need their own equation
  (note 3); the partial-eclipse band at 400 km is 69.95–70.49° (note 4,
  `experiments/penumbra.py` prints it); the albedo grid error is the worst
  of V-12's cases, short-time TM pairs are not harsher for every node, and
  the cell efficiency is relative to the incident sunlight (note 5,
  `examples/cubesat_3u.py`). D-026: the worst node of V-18 is next to the
  fixed boundary in the fin only. R-01c: 51–55 samples, the error measure
  is not the thesis's, and a leave-one-out test of the fitted coefficient
  (0.8–1.9 %) is added (D-022 amendment).
- `examples/cubesat_3u.py` (D-020 amendment): the β grid now contains the
  critical β (70.218° at 400 km), where most hot extremes are, and is
  refined around every node's extremes; the old grid (±69°, ±75°) missed
  the battery's peak by 2.3 K. The time-step check covers every run that
  sets the envelope; a run without a periodic state or a step finer than
  P/1440 being needed is an error.
- Library fixes after an independent review of 9a405ef (D-027):
  `radiosity_R` gives a perfect reflector (ε = 0) exactly zero links (it
  gave 1e-16 m² residues, which became links) and rejects a group of
  reflectors that see only each other (singular) with a clear error;
  `add_enclosure` checks every name before adding a link;
  `monte_carlo_view_factors` traces in the scene's own frame (two plates
  6.8e6 m from the origin gave F = 0.018 instead of 0.980); `LoadTable`
  copies its inputs and keeps them read-only; `grey_body_R` rejects
  A_a F_ab > A_b; `Surface.add_to` adds no link for ε = 0; the solar
  incidence crossings are found in closed form, and a lit part shorter than
  one grid step is sampled (it was missed: 0 J instead of 0.23 J per orbit
  in the grazing case); `solve_steady` returns the fixed temperatures of a
  model of boundary nodes only; both solvers refuse a converged step that
  leaves a node below 0 K.
- `add_enclosure`: closed enclosures whose view-factor rows sum to one only
  up to rounding no longer ask for a space node; surfaces on the same node
  are allowed, their mutual exchange is left out (exact) and links between
  the same two nodes are summed (D-024 amendment), also when a surface sits
  on the space node.
- VALIDATION.md: the V-17 result text contained `|`, which split its table
  cell, and `scripts/update_validation.py` added a cell on every run; the
  script now refuses rows that are not eight cells. V-16c now has a face
  with ε = 0.05 (it was on the open end, so unused).
- README status line: verification cases, references and plans brought up
  to date.
- Notes: the sub-satellite solar zenith angle is measured from the vertical;
  the β range holds for retrograde orbits too, |β| ≤ min(90°, i' + 23.44°)
  with i' = min(i, 180° − i); the simple albedo model is not exact even at
  nadir with the Sun overhead; R-01b's integration is Convair's; author of
  NASA TN D-2750 is T. C. Bannister; a sun-synchronous orbit's β swings by
  about 30° over the year for dawn–dusk orbits (eclipse season), not "a
  little"; an orbit-normal face is lit only outside eclipse.
- `grey_body_R` and D-020 state that the two-surface formula is approximate
  in enclosures of more than two surfaces (10–12 % high in the empty 3U box).
- Display math inside lists and math with `<` or `>` now render on GitHub.
- Note 1 lists all five chapters (it stopped at chapter 3).

### Changed

- The 3U example replaces the six assumed grey-body links with a closed
  twelve-surface radiosity model including stack shadowing and reflections.
  The two illustrative stack view factors now live only in the comparison
  experiment. D-020 records the new envelope and panel refinement results.
- `experiments/cubesat_face_radiation.py` now compares the original six links
  to the closed interior. Pass `--approx` for the older empty-box estimate.
- README: the theory notes come right after the validation figure, with one
  line per chapter saying what it answers.
- `examples/cubesat_3u.py --plot`: two panels (hottest and coldest orbit per
  node), eclipse shaded, direct labels, inputs marked illustrative in the title.

## [0.1.0] - 2026-12-03

First release: nodal model, steady and transient solvers, orbital
environment for circular orbits, and a validation suite.

### Added

- Model definition in Python: diffusion and boundary nodes, linear conductors
  and radiative links (`Model`), with input validation.
- `grey_body_R`: radiative exchange factor between two diffuse grey surfaces.
- Steady state: Newton's method with a per-node step limit (`solve_steady`);
  analytic Jacobian (`jacobian`).
- Transient: backward Euler with a fixed step (`solve_transient`); loads may
  be constant or a `LoadTable` (piecewise linear in time, exact step averages).
- Circular orbit with a cylindrical shadow (`CircularOrbit`): eclipse
  intervals, β angle, local and orbit frames.
- External surfaces (`Surface`) and orbital loads (`orbital_loads`): direct
  solar, Earth IR (closed-form view factor `earth_view_factor`) and albedo
  (exact cap integral by default, the simple cos θ model as an option;
  `albedo_view_factor`).
- Attitudes fixed in the local frame (nadir pointing and fixed offsets) or in
  the inertial frame, including sun pointing (`Attitude`).
- Hot and cold design environments from NASA/TM-2001-211221 for three
  inclination bands and seven averaging times, with the solar-zenith-angle
  albedo correction (`Environment`, `design_environments`, `averaging_time`).
- Example 3U CubeSat model (`examples/cubesat_3u.py`): six hot and cold cases
  over 13 β angles, per-node averaging times, time-step check, periodic
  orbit, temperature envelope with margins.
- Validation: 14 analytic cases and two published references (TSS Monte Carlo
  results for a box, and the albedo factor of a tilted plate from NASA
  TN D-2750), all passing; see `VALIDATION.md`. Theory notes in `docs/notes/`.

### Notes

- `Environment.source_altitude` has no default: the altitude of the albedo and
  Earth IR source sphere must be given (30 km for the NASA/TM-2001-211221
  environments). Code written against development versions before the design
  environments were added must pass it.
- Units are SI; temperatures are kelvin.

[Unreleased]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/parlatirsemih-cmd/thermal-network/releases/tag/v0.1.0
