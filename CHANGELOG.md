# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/). Before 1.0 the API may still
change between minor versions; such changes are listed under **Changed**.

## [Unreleased]

### Added

- Optional extra `plot` (matplotlib) for the example and experiment plots:
  `pip install -e ".[plot]"`.
- `py.typed` marker: type checkers use the package's type hints.
- README: an orbital-loads example; a test runs every README example.
- Package metadata: project URLs, keywords and classifiers; mypy also checks
  `examples/`.
- Theory notes 4 (orbit, eclipse, attitude) and 5 (environmental loads and
  the hot/cold workflow), with `experiments/orbit_notes.py` for their numbers.

### Changed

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

[Unreleased]: https://github.com/parlatirsemih-cmd/thermal-network/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/parlatirsemih-cmd/thermal-network/releases/tag/v0.1.0
