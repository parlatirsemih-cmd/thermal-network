# thermal-network

Code-first, open-source lumped-parameter (nodal) thermal solver for small
satellites, CubeSats and electronics boxes.

Goals:

- build a first thermal model in a day,
- solve a one-orbit transient in seconds,
- trust the results: every physical feature is checked against an analytic
  case, a reference solution or a physical experiment (see `VALIDATION.md`).

> Status: **Phase 0**, pre-alpha. The model API exists; the solver core is
> being written. Not usable yet.

## Quick look

```python
from thermal_network import Model, solve_steady

m = Model()
m.add_node("heater", capacitance=50.0, T0=293.15, q=10.0)  # J/K, K, W
m.add_node("radiator", capacitance=50.0, T0=293.15)
m.add_boundary("space", T=3.0)  # K
m.add_conductor("heater", "radiator", G=1.0)  # W/K
m.add_radiative_link("radiator", "space", R=0.01)  # m^2 (eps*A*F)

T = solve_steady(m)  # kelvin, in node insertion order
```

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

Units are SI everywhere; temperatures are kelvin internally.

## Repository layout

```
src/thermal_network/   package
tests/                 pytest suite, incl. analytic validation cases
examples/              runnable example models
docs/                  physics notes (MkDocs later)
experiments/           physical validation experiment (Phase 1)
DECISIONS.md           design decisions log
VALIDATION.md          validation cases and results
```

## License

Not decided yet (see `DECISIONS.md`, D-004).
