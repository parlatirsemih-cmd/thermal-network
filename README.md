# thermal-network

Code-first, open-source lumped-parameter (nodal) thermal solver for small
satellites, CubeSats and electronics boxes.

Goals:

- build a first thermal model in a day,
- solve a one-orbit transient in seconds,
- trust the results: every physical feature is checked against an analytic
  case, published data or an independent open-source solver (see
  `VALIDATION.md`).

> Status: **Phase 1 in progress**, not yet released. Steady-state (Newton) and
> transient (backward Euler) solvers, time-dependent load tables, circular-orbit
> geometry with eclipses, direct solar, albedo and Earth IR loads on flat
> surfaces with nadir, offset and inertial (e.g. sun-pointing) attitudes, and
> hot and cold design environments from NASA/TM-2001-211221, and an example
> 3U CubeSat model with its hot and cold envelope (`examples/cubesat_3u.py`).
> Validated against fourteen analytic cases and two published references
> (`VALIDATION.md`). Next: a validation plot, a CHANGELOG and the v0.1 tag.

## Validation at a glance

![Albedo factor of a tilted plate: exact model against NASA TN D-2750, Figure 18](docs/images/r01b_bannister.png)

Albedo factor of one side of a plate tilted 30° from nadir, for three Sun
angles and three azimuths: our exact model (lines) against the numerical
integration in NASA TN D-2750, Figure 18 (markers), within 0.010 at all 46
readings; the simple cos θ_s model (grey) misses the azimuth effect and the
sunlit ground beyond the terminator. All cases: [`VALIDATION.md`](VALIDATION.md).

## Quick look

```python
from thermal_network import Model, solve_steady, solve_transient

m = Model()
m.add_node("heater", capacitance=50.0, T0=293.15, q=10.0)  # J/K, K, W
m.add_node("radiator", capacitance=50.0, T0=293.15)
m.add_boundary("space", T=3.0)  # K
m.add_conductor("heater", "radiator", G=1.0)  # W/K
m.add_radiative_link("radiator", "space", R=0.01)  # m^2 (eps*A*F)

T = solve_steady(m)  # kelvin, in node insertion order

t, T_hist = solve_transient(m, t_end=3600.0, dt=10.0)  # T_hist[k] is the state at t[k]
```

## Learn the theory

New to thermal networks, or want to know why the solver is built the way it
is? Start with the notes in `docs/notes/`:

1. [Thermal networks: the idea](docs/notes/01-thermal-networks.md)
2. [Steady state: solving for equilibrium](docs/notes/02-steady-state.md)
3. [Transient: following temperatures in time](docs/notes/03-transient.md)

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # add ",plot" for the plots (matplotlib)
ruff check . && ruff format --check . && mypy && pytest
```

Units are SI everywhere; temperatures are kelvin internally.

## Repository layout

```
src/thermal_network/   package
tests/                 pytest suite, incl. analytic validation cases
examples/              runnable example models (3U CubeSat: examples/cubesat_3u.py)
docs/notes/            theory notes: thermal networks, steady state, transient
docs/images/           figures used in README and VALIDATION.md
scripts/               maintenance scripts (fills VALIDATION.md)
experiments/           scripts that reproduce numbers in DECISIONS.md and VALIDATION.md
CHANGELOG.md           release notes
DECISIONS.md           design decisions log
VALIDATION.md          validation cases and results
```

## Authorship

Developed by Semih Parlatır, with Claude (Anthropic) as an AI pair
programmer. Scaffolding, tests and parts of the documentation were written
together; those commits list Claude as co-author. Design decisions, the solver
core and validation are the author's responsibility.

## License

Apache-2.0, see `LICENSE`.
