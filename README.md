# thermal-network

[![CI](https://github.com/parlatirsemih-cmd/thermal-network/actions/workflows/ci.yml/badge.svg)](https://github.com/parlatirsemih-cmd/thermal-network/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/parlatirsemih-cmd/thermal-network)](https://github.com/parlatirsemih-cmd/thermal-network/releases)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Code-first, open-source lumped-parameter (nodal) thermal solver for small
satellites, CubeSats and electronics boxes.

Goals:

- build a first thermal model in a day,
- solve a one-orbit transient in seconds,
- check the physics against analytic cases, published reference data and
  a separate finite-element model of a heated plate
  (see [R-02](VALIDATION.md#r-02-heated-plate)).

> **v0.3.0** · From a temperature history to a design review: operating modes and
> heaters, heat flows, temperature limits with verdicts, and a
> [review report of a 3U CubeSat](examples/reports/cubesat_3u/report.md). Orbital
> heating, enclosure radiation, uncertainty and model fitting are included as before.
> The [validation matrix](VALIDATION.md) separates numerical checks, published
> comparisons and synthetic predictions. Hardware validation remains open. See the
> [changelog](CHANGELOG.md).

## Start here

From the repository root in an activated Python 3.11–3.14 environment,
install the package and run the first two examples.

```bash
python -m pip install -e .
python examples/three_node_mixed.py
python examples/enclosure_uncertainty.py
```

The second example computes a 302.327 K heater temperature and a 0.949 K
first-order standard uncertainty for the stated input ranges. See
[V-24](VALIDATION.md) for a separate calculation.

On a cloud machine with two cores one orbit of the 3U example (13 nodes, 360 steps)
takes about 0.04 s and its repeating orbit 0.13 s. A plate of 400 nodes takes 3 s, one
of 900 nodes 25 s ([D-051](DECISIONS.md#d-051-run-times-and-the-size-of-a-model)).

| Task | Entry point | What to check |
|---|---|---|
| Run a seasonal orbit example | [SSO panel](examples/sso_panel.py) | LTAN, seasonal angle, step size |
| Screen a design | [Full 3U sweep](examples/cubesat_3u.py) | Negative margins, cold and hot cases |
| Compare attitudes and power modes | [3U case list](examples/cubesat_cases.py) | Setting attitude, orbits without enough power |
| Find the hottest board | [3U stack as five units](examples/cubesat_boards.py) | Conductance between boards, transmit mode |
| Change the design until it fits | [3U design study](examples/cubesat_design.py) | Heat demand, power left, heater faults |
| Check temperature limits | [3U requirements](examples/cubesat_requirements.py) | Allowance, missing cases, numerical error |
| Review a design | [3U report](examples/reports/cubesat_3u/report.md), [its script](examples/cubesat_report.py) | Open points, [assumptions](examples/reports/cubesat_3u/assumptions.md) |
| Rank uncertain inputs | [Paired 3U study](examples/cubesat_uncertainty.py) | Ranges, failed draws, sample stability |
| Fit a plate and predict a second run | [Synthetic observations](#synthetic-plate-observations) | Residuals, bounds, parameter correlation |

The full 3U demonstration gives battery extrema of −15.3 °C and 41.3 °C
against published charging limits of 0 to 45 °C under conservative averaging
(D-020, D-041, D-046, D-052). In the cold cases the battery, the electronics stack
(−23.6 °C, illustrative limit −20 °C) and one of the four long faces (−40.6 °C,
limit −40 °C) are outside their limits.

That sweep keeps nadir pointing and 2.3 W. The case list adds attitudes,
published powers per mode, a stack split into five units and the losses between solar
cells and loads. While operating the battery then reaches 47.9 °C hot and −14.6 °C cold.
The transceiver reaches 68.6 °C while it transmits, against a limit of
60 °C (D-040, D-044, D-046, D-053). Orbits on which the cells cannot deliver the load
are listed and left out. Ranges on 15 inputs, mostly published, shift the battery by
about ±8 K hot and ±6 K cold (D-042, D-053). The design study changes cells, coatings,
mounts, panels and heaters until every limit holds, also over these ranges (D-047, D-053).
Inspect the inputs and assumptions before using the model as a starting point for another
design.

## Validation at a glance

![Albedo factor of a tilted plate: exact model against NASA TN D-2750, Figure 18](docs/images/r01b_bannister.png)

Albedo factor of one side of a plate tilted 30° from nadir, for three Sun
angles and three azimuths: our exact model (lines) against Convair's numerical
integration as reproduced in NASA TN D-2750, Figure 18 (markers), within 0.010 at all 46
readings; the simple cos θ_s model (grey) misses the azimuth effect and the
sunlit ground beyond the terminator. All cases: [`VALIDATION.md`](VALIDATION.md).

## Learn the theory

Seven chapters, from a single node to uncertainty and model calibration,
with exercises: on the website,
**https://parlatirsemih-cmd.github.io/thermal-network/**, and here in
`docs/notes/`. They assume first-year calculus and physics; their numbers
are reproduced by the tests or by scripts in `experiments/`.

1. [Thermal networks: the idea](docs/notes/01-thermal-networks.md): how a
   spacecraft becomes nodes, conductors and radiation links, and a
   heater–radiator pair you can solve by hand.
2. [Steady state: solving for equilibrium](docs/notes/02-steady-state.md):
   why the simple fixed-point (Picard) iteration diverges on one radiator even
   when started within 1 K of the answer, and what Newton's method does
   instead.
3. [Transient: following temperatures in time](docs/notes/03-transient.md):
   why one small, fast part can force thousands of explicit steps per orbit,
   and why backward Euler stays stable at any step size.
4. [Orbit, eclipse and attitude](docs/notes/04-orbit-and-attitude.md): when an
   orbit has no eclipse at all (β above 70.2° at 400 km), and why a dawn–dusk
   orbit still gets an eclipse season.
5. [Environmental loads: Sun, albedo and Earth IR](docs/notes/05-environmental-loads.md):
   why the textbook albedo shortcut overestimates the albedo on a typical
   radiator face by 27 % (400 km, β = 60°).
6. [Radiation inside an enclosure](docs/notes/06-enclosure-radiation.md)
   follows reflections from a heater to its surrounding shell.
7. [Uncertainty and model correlation](docs/notes/07-uncertainty-and-correlation.md)
   ranks uncertain inputs and tests fitted parameters on a second profile.

## Quick look

**Input units.** Enter absolute temperatures in kelvin (`T_K = T_C + 273.15`).
An input of `25` means 25 K. For 25 °C enter `298.15`. Use metres for lengths
and orbit altitude. For 400 km enter `400e3`. `CircularOrbit` rejects heights
below 100 km. An `InputWarning` points at numbers that look like °C, cm² or
radians, and at a surface added twice or never. The run goes on, since a 40 K
detector is no mistake
([D-048](DECISIONS.md#d-048-warnings-for-inputs-in-a-likely-wrong-unit)).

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

Orbital loads for a circular orbit, with a NASA/TM-2001-211221 design
environment (optical values illustrative):

```python
from thermal_network import (
    CircularOrbit,
    MissionCase,
    MissionMode,
    Model,
    Surface,
    design_environments,
    orbital_loads,
    solve_periodic,
)

orbit = CircularOrbit(altitude=400e3, beta_deg=30.0)  # m, deg
env = design_environments(inclination_deg=51.6, averaging_time_s=5400.0)["hot_combined"]

# One plate facing the ram direction (body +x; nadir pointing by default).
plate = Surface("plate", area=0.01, absorptivity=0.86, emissivity=0.82, normal=(1.0, 0.0, 0.0))
m = Model()
m.add_node("plate", capacitance=50.0, T0=293.15)
m.add_boundary("space", T=3.0)
plate.add_to(m)  # emission to deep space, R = eps * A

loads = orbital_loads(orbit, [plate], env, orbit.period)  # W per node, eclipses included
case = MissionCase(orbit.period, (MissionMode(0.0, "orbit"),))
run = solve_periodic(m, case, dt=orbit.period / 180, loads=loads)  # the orbit that repeats
print(run.T[:, 0].min(), run.T[:, 0].max())  # K, about 222 and 356
```

Tables of coatings mostly list the emissivity normal to the surface, a radiating node
needs the hemispherical one: `hemispherical_emissivity(0.82)` gives 0.78
([D-052](DECISIONS.md#d-052-hemispherical-emissivity)).

`solve_periodic` estimates from each orbit where the repeating one starts, so three
or four orbits are enough and `T0` does not matter. To follow the temperatures from
a given start use `solve_transient` or `solve_mission`
([D-049](DECISIONS.md#d-049-periodic-state-by-newtons-method)).

A complete model with six hot and cold cases over the whole β range:
`examples/cubesat_3u.py`.

### A sun-synchronous orbit from LTAN

Use the **mean local solar time at the ascending node** in decimal hours.
For 10:30 enter `10.5`. The Sun's ecliptic longitude specifies the season.
A 500 km orbit with LTAN 06:00 has no eclipse at the March equinox and
about 22.66 minutes of eclipse at the December solstice in this model.

```python
from thermal_network import CircularOrbit

for longitude in (0, 90, 180, 270):
    orbit = CircularOrbit.from_ltan(500e3, ltan_h=6.0, solar_longitude_deg=longitude)
    print(longitude, orbit.beta_deg, orbit.eclipse_fraction * orbit.period / 60)
```

Each call returns an ordinary fixed-β orbit. See [note 04](docs/notes/04-orbit-and-attitude.md)
for the circular-year approximation. Run `python examples/sso_panel.py` to
compare four first orbits of one isothermal panel. Its two external faces
share a node name. Pass both to `orbital_loads` and call `face.add_to(model)`
once per face for emission. Adding a separate link for the same emission
would double count it.

Compare `python examples/sso_panel.py --steps 720` and `--steps 1440`
with the 360-step default. At solar longitude 270°, the first-orbit
minimum moves from 222.84 to 222.58 to 222.45 K. Both the load sampling
and integration grids are refined. The printed decimals help compare
runs. They do not establish temperature accuracy for real hardware.

### Mission profiles

Run `python examples/cubesat_mission.py` for two startup orbits with
standby, payload, safe and downlink modes. The example uses illustrative
powers and prints the change in peaks as the maximum time step decreases.
It then repeats the orbit until the temperatures are periodic, compares
the last orbit with `solve_periodic` and prints the heat into every node. The original
[constant-power sweep](examples/cubesat_3u.py) remains the reference for
hot and cold battery margins.

```python
from thermal_network import (
    MissionCase,
    MissionMode,
    Model,
    heat_flows,
    periodic_error,
    solve_mission,
)

board = Model()
board.add_node("board", capacitance=2, T0=280)
board.add_boundary("sink", 280)
board.add_conductor("board", "sink", 1)
case = MissionCase(
    6,
    (
        MissionMode(0, "safe", electrical_w=0),
        MissionMode(2.35, "payload", {"board": 8}, electrical_w=10),
        MissionMode(2.60, "safe", electrical_w=0),
    ),
)
run = solve_mission(board, case, dt=1 / 32)
print(run.internal_j["board"], run.electrical_wh, run.T[:, 0].max())

flows = heat_flows(board, run)  # of the last cycle
print(flows.boundary_j["sink"], flows.nodes["board"].stored_j)  # J
print(periodic_error(board, run))  # K, at the start of the last cycle
```

The board dissipates 2 J. Its electrical input is 2.5 J. The peak is
about 280.933 K at 2.60 s (V-25). Mode powers replace the named nodes'
internal loads. Omitted nodes revert to their model defaults. Use
`boundary_k` to prescribe boundary temperatures. Supply a one-cycle
external `LoadTable` via `loads=` for additive environmental heating.
Pass `eclipse_s=tuple(orbit.eclipse_intervals(orbit.period))` to the case
to mark shadow intervals. Shadow labels alone do not modify loads.

The result includes the event samples, so use `run.t` for actual times.
For each span, `run.t[span.first]` and `run.t[span.last]` bound the active
mode. See [D-037](DECISIONS.md#d-037-mission-timeline-and-event-handling)
for repeated cycles, switching conventions and energy accounting.

`heat_flows` integrates the heat through every link and into every node
over one cycle. Of the board's 2 J, 1.65 J reach the sink within the cycle
and 0.35 J stay in the board. Pass the same `loads=` as in the run. A
balance that does not close raises an error.

`periodic_error` estimates how far the last cycle is from the periodic
state. A small change from one cycle to the next does not prove
periodicity: in its eighth orbit the 3U battery changes by 0.008 K and is
0.013 K away
([D-038](DECISIONS.md#d-038-heat-accounting-and-periodic-state)).

### Heaters

A `Heater` reads its sensor node at fixed intervals and switches with
hysteresis. The command holds until the next reading.

```python
from thermal_network import Heater, MissionCase, MissionMode, Model, solve_mission

m = Model()
m.add_node("battery", capacitance=250, T0=275)
m.add_boundary("structure", 250)
m.add_conductor("battery", "structure", 0.05)
heater = Heater(
    "h1",
    node="battery",
    sensor="battery",
    power_w=3,
    on_below_k=275,
    off_above_k=278,
    sample_s=60,
)
run = solve_mission(m, MissionCase(6000, (MissionMode(0, "cold"),)), 20, heaters=[heater])
print(run.T[:, 0].min(), run.T[:, 0].max())  # close to 275 and 278 K
print(run.heater_j["h1"] / 3600)  # Wh
```

Set `fault="on"` or `fault="off"` for a stuck heater. A `Cutoff` with its own
sensor interrupts the power whatever the thermostat does:
`Heater(..., cutoff=Cutoff("battery", open_above_k=303, close_below_k=298))`
([D-045](DECISIONS.md#d-045-over-temperature-cutoff-of-a-heater)). The switching pattern
often never repeats from orbit to orbit, so average the energy over many
orbits. `python examples/cubesat_heater.py` does this for a 3U battery in one
cold and one hot case. In the cold one the heater keeps the battery inside its
limits for 2.4 Wh per orbit, while the stack stays below its own. It does
nothing for the hot one, and stuck on would take the battery to 61 °C there.
All inputs are illustrative ([D-039](DECISIONS.md#d-039-thermostatic-heaters),
[D-041](DECISIONS.md#d-041-the-battery-also-radiates-to-the-stack)).

### Requirements and margins

`assess` checks temperature limits in the modes where they apply. A limit
passes only with an uncertainty allowance, its source and a second run with
smaller steps.

```python
from thermal_network import (
    Allowance,
    MissionCase,
    MissionMode,
    Model,
    Requirement,
    assess,
    solve_mission,
)

m = Model()
m.add_node("board", capacitance=100, T0=290)
m.add_boundary("frame", 290)
m.add_conductor("board", "frame", 0.2)
modes = (MissionMode(0, "idle"), MissionMode(500, "payload", {"board": 4}))
run, finer = (solve_mission(m, MissionCase(2000, modes, repeats=10), dt) for dt in (10, 5))

limit = Requirement("T-1", "board", "data sheet", lower_k=263, upper_k=313, modes=("payload",))
allowance = {"T-1": Allowance(5.0, "early design estimate")}
(result,) = assess(m, run, [limit], allowance, finer=finer, startup_cycles=9)
print(result.verdict)  # fail with allowance
print(result.margin_k, result.adjusted_margin_k)  # 3.7 and -1.3 K
```

| Verdict | Meaning |
|---|---|
| pass | Margin left after the allowance and the numerical error |
| fail | Beyond the limit, with the time and duration of every breach |
| fail with allowance | Inside the limit, but by less than the allowance |
| unresolved | Too close for the numerical error, no finer run or too few cycles |
| not assessed | No limit, no allowance, or a required case is missing |

`governing_case` combines one requirement over several cases. For a node held
by a thermostat, look at the heater's duty cycle as well: its temperature
margin says little about the power left. `python examples/cubesat_requirements.py`
checks the 3U example against published limits. The baseline is too hot with the Sun on
one side all the time and too cold with the longest eclipse: battery and transceiver
exceed their upper limits, battery, payload and one long face their lower ones
([D-043](DECISIONS.md#d-043-requirements-margins-and-verdicts),
[D-046](DECISIONS.md#d-046-published-limits-and-required-attitudes-of-the-3u-example),
[D-053](DECISIONS.md#d-053-power-and-survival-of-the-3u-example)).

`python examples/cubesat_design.py` changes one thing at a time and then adds the
useful changes up. The selected design meets every published limit with its uncertainty
allowance, and the cells feed the heaters over the full input ranges. Two of these margins
are thin: 0.1 K at the transmitting transceiver and 0.09 W. Two rules belong to the design.
The payload runs for half of the time while the angle between orbit plane and Sun is above
65°, about 23 days a year. An end may point at the Sun for hours, not for ever
([D-047](DECISIONS.md#d-047-design-study-of-the-3u-example),
[D-053](DECISIONS.md#d-053-power-and-survival-of-the-3u-example)).

The [review report](examples/reports/cubesat_3u/report.md) puts this together:
temperatures, uncertainty, heat paths, design changes, verdicts and evidence, with one
page on what every [assumption](examples/reports/cubesat_3u/assumptions.md) is worth.
All numbers are in CSV and JSON files next to the pages, and this computes them again in
four to seven minutes ([D-050](DECISIONS.md#d-050-review-report-of-the-3u-example)):

```bash
python examples/cubesat_report.py --check examples/reports/cubesat_3u
```

### Model input from YAML

Install the optional reader from this checkout with `python -m pip install -e ".[yaml]"`.
From the repository root, try the [three-node network](examples/three_node_mixed.yaml).

```python
from thermal_network import load_model_yaml, solve_steady

model = load_model_yaml("examples/three_node_mixed.yaml")
temperatures = solve_steady(model)
print(temperatures)  # heater, radiator, space, in kelvin
```

Use one UTF-8 document with `version: 1`. Every list item is a mapping.

| List | Required fields per row | Optional |
|---|---|---|
| `nodes` (diffusion) | `name`, `capacitance_J_per_K`, `T0_K` | `q_W` defaults to 0 |
| `nodes` (fixed) | `name`, `boundary_K` | — |
| `conductors` | `a`, `b`, `G_W_per_K` | entire list |
| `radiative_links` | `a`, `b`, `R_m2` | entire list |

List each node once in the desired result order. Link endpoints are node
names. Each link row adds a path, including parallel paths. Use finite
decimal numbers, e.g. `1e-2`. Unknown fields, duplicate keys, explicit tags,
anchors and aliases raise errors. Define external surfaces, orbits, time
histories and solver settings in Python. See D-031 in [DECISIONS.md](DECISIONS.md).

### From Monte Carlo rays to a radiosity network

Choose `enforce="closed"` for a sealed box. The least-squares
fit makes each pair reciprocal and keeps each row sum at one.

```python
from thermal_network import box_rectangles, monte_carlo_view_factors, radiosity_R

faces = box_rectangles(0.10, 0.10, 0.34)
areas = [face.area for face in faces]
F = monte_carlo_view_factors(faces, 20_000, seed=2026, enforce="closed")
R, R_space = radiosity_R(areas, [0.8] * len(faces), F)
assert not R_space.any()
```

For an opening use `enforce="open"`. The corrected view to space is
`1 - F.sum(axis=1)` up to rounding. Give an opaque internal plate two
back-to-back faces. Omitting `enforce` returns the original raw data.
Check small views and escape fractions at higher ray counts. See
[V-19](VALIDATION.md) and D-028 in [the decision log](DECISIONS.md).

### How much does one node per panel hide?

The 3U example traces rays between six panels and six faces of a centred
electronics stack. It solves the twelve surface radiosities before summing
the stack powers onto one thermal node. See [V-20](VALIDATION.md) for the
analytic check of facing views.

In the hot case of the +y panel, a 4×4 grid gives a peak panel mean
1.83 K below the single-node peak. Its hottest cell comes within 0.05 K
of that peak while temperatures on the panel can differ by 5.09 K.
The study covers two selected orbits of an illustrative model.
See [D-020](DECISIONS.md) for assumptions and the full envelope comparison.

- `python examples/cubesat_3u.py` runs the full sweep.
- `python experiments/cubesat_node_count.py` compares the 1×1, 2×2 and
  4×4 grids. Add `--plot panel.png` with the plot extra for the
  [cell temperatures](docs/images/cubesat_panel.png).
- `python experiments/cubesat_face_radiation.py` compares the previous
  and current models. Use `--quick` for a reduced beta range.

### Reproduce the plate comparison

Run `python experiments/r02_plate.py` against the stored FEM solution.
The default check uses only the package dependencies. For fresh FEM
assembly, spatial and temporal refinement, use a new output directory.

```bash
python -m pip install -e ".[fem]"
python experiments/r02_plate.py --refine --out experiments/r02/raw/check01
```

The two methods use the same physical inputs. The largest difference
across the four area means at one-second intervals is 0.108 K.
[See the assumptions and figure](VALIDATION.md#r-02-heated-plate).
This checks a numerical plate benchmark. Spacecraft temperatures and
hardware performance still require evidence for the specific model.

### Synthetic plate observations

Generate two reproducible CSV files from the stored FEM histories.
The first contains a single heater pulse for calibration. Reserve the
two-pulse run for prediction after fitting. Use a fresh directory.

```bash
python experiments/s01_data.py --seed 901 --out experiments/s01/raw/demo
python experiments/s01_baseline.py experiments/s01/raw/demo
```

The second command audits the calibration residual using known synthetic
inputs. It never fits parameters. To repeat both FEM computations and
check the second mesh, add `--verify-fem` to the first command with
the optional `fem` extra installed.

Use `read_thermal_csv(path, expected_role="calibration", expected_source="synthetic")`
from `thermal_network` to open the generated `calibration.csv`.
The returned run retains every raw record in `.observations`. Use
`.usable` for good rows only and subtract the documented sensor offsets
once. Heater energy in joules is available as `.energy_J`.
See [D-034](DECISIONS.md#d-034-synthetic-plate-observations) for units,
flag semantics, sensor bounds and assumptions.

### Fit a thermal model and predict a second run

Use the generated demo above. Choose a new output directory for each fit.
The 384-cell calibration needs multiple forward solves and can take minutes.

```bash
python experiments/s01_fit.py fit experiments/s01/raw/demo experiments/s01/raw/fit01
python experiments/s01_fit.py predict experiments/s01/raw/demo experiments/s01/raw/fit01
python experiments/s01_fit.py audit experiments/s01/raw/demo experiments/s01/raw/fit01
python experiments/s01_residuals.py experiments/s01/raw/demo experiments/s01/raw/fit01 --refine
```

1. Fit total mount conductance G (W/K) and emissivity ε using only
   `calibration.csv` and `settings.json`. Inspect `fit.json` for bounds,
   local sensitivities, correlations and warnings.
2. Keep those parameters fixed for the two-pulse input. Inspect
   `prediction.json` and the two residual CSV files. Positive residuals
   mean that the model predicted a temperature below the corrected reading.
3. Compare against the synthetic inputs in `recovery.json`. The optional
   last command checks serial correlation and refines the calibration mesh
   with the same parameters.

For other models, pass a calibration `ThermalRun`, a deterministic model
callback and named `FitParameter` bounds to `fit_thermal_run`. The callback
takes a parameter dictionary and returns kelvin keyed by
`(time_s, sensor)`. Supply the known `offsets_K` and a common positive
`noise_std_K`. Use `evaluate_thermal_run` with fixed predictions to score
another profile. See [D-035](DECISIONS.md#d-035-bounded-thermal-correlation)
for assumptions and [S-01 results](VALIDATION.md#s-01-fit-and-prediction)
for the remaining heater residuals. Hardware accuracy remains untested.

### Uncertainty and sensitivity

Describe each independent input by a nominal value, an absolute half-width,
a unit and a source. The callback receives a fresh dictionary and returns
named scalar outputs. Here a component dissipates 5 W through a single
conductive path to a 280 K sink.

```python
from thermal_network import UniformInput, linearized_uncertainty, monte_carlo

inputs = {
    "Q": UniformInput(5.0, 0.1, "W", "illustrative"),
    "G": UniformInput(0.25, 0.0025, "W/K", "illustrative"),
}


def evaluate(x):
    return {"T_K": 280.0 + x["Q"] / x["G"]}


local = linearized_uncertainty(evaluate, inputs)["T_K"]
print(local.nominal, local.u, local.effect)  # 300 K, about 0.258 K, signed shifts
mc = monte_carlo(evaluate, inputs, samples=16384, seed=817)
print(mc.failures)
print(mc.summary()["T_K"])  # refuses a sample set containing failures
```

Unit labels carry no conversion. Supply SI values and check the whole
interval against physical limits. Reuse a single named variable for a
common factor. Correlated distributions need a separate model (D-032).

For the 3U battery study use a fresh output directory for each run.

```bash
python examples/cubesat_uncertainty.py --out experiments/uq/raw/run01 --samples 256 --seed 817
```

This runs the three orbits that set the battery's envelope (hot transmit,
cold operating, survival) with the same draws of 15 inputs, about five minutes.
Most ranges are those of the ECSS thermal analysis handbook. It also moves each
input to both ends of its range and repeats the nominal case with half the
time step and with other rays. For a smoke test use `--samples 8 --steps 90`
in another directory. Open `settings.json` for assumptions, each case CSV for
the paired inputs and all eleven nodes' periodic extrema in K, and each case
JSON for the range shifts and P05/P50/P95. Compare the last doubling and
repeat with another seed before using the tails. The intervals describe the
assumed ranges in three fixed orbits. They exclude numerical bias, missing
physics and every input that is not listed. See
[D-042](DECISIONS.md#d-042-uncertainty-of-the-cases-that-set-the-envelope).

### Interpreting example results

Use the full `python examples/cubesat_3u.py` run for the example envelope.
The `--quick` flag samples fewer beta angles and only previews the model.
The two beta signs exchange the roles of the y panels. Neither mode
establishes hardware margins. The environment is held constant in its
design parameters for each orbit. Short environmental pulses can produce
different temperatures.

For pulsed loads, resolve both the pulse and the shortest relevant thermal
time constant. Compare extrema after successive time-step halvings.
Exact step-average power preserves input energy but a coarse integration
can miss a temperature peak.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # add ",plot" for the plots (matplotlib)
ruff check . && ruff format --check . && mypy && pytest
```

The notes site: `pip install -e ".[docs]"`, then `zensical serve` for a local
preview or `zensical build --strict` (output in `site/`).

Use SI units except where a parameter explicitly specifies degrees.

## Repository layout

```
src/thermal_network/   package
tests/                 pytest suite, incl. analytic validation cases
examples/              runnable example models (3U CubeSat: examples/cubesat_3u.py)
docs/notes/            theory notes 01–07 with worked examples and exercises
docs/index.md          home page of the notes site (mkdocs.yml, D-021)
docs/images/           figures used in README and VALIDATION.md
scripts/               maintenance scripts (fills VALIDATION.md)
experiments/           scripts that reproduce numbers in DECISIONS.md and VALIDATION.md
CHANGELOG.md           release notes
DECISIONS.md           design decisions log
VALIDATION.md          validation cases and results
```

## Authorship

Developed by Semih Parlatır, with Claude (Anthropic) as an AI pair
programmer. Claude writes most of the code, tests and documentation; commits
it contributed to carry a `Co-Authored-By` line. The author sets the scope,
makes the design decisions together with Claude and has the final say
(`DECISIONS.md`), reviews every change before it is committed, checks
transcribed reference data against the original sources, and is responsible
for the validation (`VALIDATION.md`). Errors found in review are corrected in
the open: the decision log records what was changed and why.

## License

Apache-2.0, see `LICENSE`.
