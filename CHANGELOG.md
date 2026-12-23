# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 the API may still
change between minor versions; such changes are listed under **Changed**.

## [Unreleased]

### Added

- Add MissionCase, MissionMode and solve_mission for repeated operating
  modes, eclipse intervals, prescribed boundaries and external loads.
- Return event times, temperatures, internal energy and optional
  electrical consumption. Preserve the fixed-step solve_transient API.
- Add a two-orbit 3U startup example and an analytic off-grid pulse
  check (D-037, V-25).
- `experiments/s01_bias.py` fits the noiseless plate history and shows how
  much of the parameter error comes from the mesh (D-035 amendment). V-23b
  tests sampling where first-order propagation is 6.6 % low.
- `heat_flows` integrates conduction, radiation, loads and storage per node
  and link over one cycle and raises an error if a balance does not close.
  `periodic_error` estimates each node's distance from the periodic state
  (D-038, V-26, V-27). The 3U mission example prints both. Each node's
  balance is checked against its own heat flows. A periodic state below
  0 K at any sample, or one too slow to resolve, is an error.
- `Heater` and `solve_mission(..., heaters=[...])`: a sampled thermostat
  with hysteresis, its own sensor node, stuck-on and stuck-off faults and
  separate energy totals (D-039, V-28, V-28b).
  `examples/cubesat_heater.py` studies a 3U battery heater.
- `Cutoff`: an over-temperature switch in series with a `Heater`, with its own
  sensor. It also stops a heater that is stuck on, and closes again after
  cooling (D-045, V-30).
- `examples/cubesat_cases.py` runs the 3U example over environment, β, attitude
  and power mode, and marks orbits on which the cells cannot deliver the load
  (D-040, D-044, D-046).
- `Requirement`, `Allowance`, `assess` and `governing_case`: temperature limits
  per mode or at switch-on, margins with and without an uncertainty allowance,
  start and duration of every breach, and verdicts that a missing allowance,
  case or convergence check keeps from passing (D-043, V-29, V-29b).
  `examples/cubesat_requirements.py` checks the 3U example.
- `examples/cubesat_boards.py` splits the electronics stack of the 3U example
  into payload, computer, transceiver and magnetorquer board (D-044). The
  transceiver reaches 65.6 °C while transmitting, where one node for the whole
  stack gives 49.2 °C.
- `InputWarning` for inputs that are probably mistakes: temperatures in °C, areas
  in cm², an inclination in radians, a surface added twice or never (D-048).
- `solve_periodic` finds the state of a cycle that repeats itself with Newton's
  method, in three or four cycles also for slow nodes (D-049, V-31). `assess` accepts
  two such runs, so one cycle each is enough for a verdict.
- `examples/cubesat_design.py`: a design study of the 3U example with coatings,
  mounts, panels, heaters, their demand and their faults (D-047).
- A review report of the 3U example in `examples/reports/cubesat_3u`: Markdown pages
  made from CSV and JSON files, with what every assumption is worth in kelvin and
  watts. `examples/cubesat_report.py --check` computes it again and compares (D-050).

### Changed

- The 3U example uses published temperature limits and cells of 30 %. It has to
  operate in two attitudes and to survive in five. Whether the cells carry an
  orbit is judged with the environment of a whole orbit. The limits of the electronics
  and the solar panels come from ISISPACE product pages (D-046).
- The cells of the 3U example deliver exactly the electricity used inside,
  in every case. Before, hot cases turned all sunlight into heat and added
  the dissipation on top, and cold cases removed 5.4 W while only 2.3 W was
  used. Battery extremes change from −18.1 and 44.8 °C to −12.0 and 42.2 °C,
  both still outside the illustrative limits (D-020 amendment). The mission,
  heater, uncertainty and panel studies are rerun.
- The battery of the 3U example also radiates to the stack, about 0.08 W/K at
  0 °C on top of the 0.05 W/K mount. Battery extremes of the nadir sweep
  change from −12.0 and 42.2 °C to −17.4 and 38.6 °C, those of the case list
  from −15.5 and 49.1 °C to −18.9 and 47.6 °C. The heater example needs 3.0
  instead of 1.5 W (D-041).
- `examples/cubesat_uncertainty.py` runs the three orbits that set the
  battery's envelope, with 13 inputs and the ranges of the ECSS thermal
  analysis handbook, and combines full range shifts as well as samples. They
  give about ±8 K hot and ±5 K cold (D-042). The result files changed.
- The case list, the uncertainty study and the requirements of the 3U example use
  the split stack, the hot transmit mode that was missing, and both signs of β
  where they differ (D-044). Battery extremes of the case list change from −18.9
  and 47.6 °C to −18.5 and 49.8 °C.
- The solvers read the links of a model once per solve instead of in every
  Newton iteration. Results are the same to rounding.

### Fixed

- The README names all nodes of the 3U example that are outside their
  illustrative limits, not only the battery, and limits the heater result to
  the battery in one cold case. Note 05 describes the current interior
  radiation model.
- A test compares two separate readings of the NASA design tables. A wrong
  digit in most pairs went unnoticed before (D-017 amendment).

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

[Unreleased]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/parlatirsemih-cmd/thermal-network/releases/tag/v0.1.0
