"""3U battery uncertainty in the three cases that set its envelope (D-042, D-044).

    python examples/cubesat_uncertainty.py --out NEW_DIRECTORY [--samples 256]

Each case is one orbit of examples/cubesat_cases.py, with its attitude and
power mode. The ranges come from the ECSS thermal analysis handbook. They are
applied in two ways:

- one input at a time, moved to both ends of its range, with the shifts
  combined as a root sum of squares (the method of the handbook);
- sampled together as independent uniform inputs, with the same draws in all
  cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

import cubesat_3u as cube
import cubesat_boards as boards
import cubesat_cases as cases
from cubesat_3u_data import DATA, value

from thermal_network import CircularOrbit, UniformInput, design_environments, monte_carlo

HOT, TRANSMIT, COLD, HOT_SURVIVAL, SURVIVAL = cases.MODES
Orbit = tuple[cases.Mode, str, cases.Key]  # power mode, attitude, environment and beta
SETTING: dict[str, Orbit] = {
    # the orbits that set the battery's envelope in examples/cubesat_cases.py
    "hot transmit": (TRANSMIT, "nadir", (896.0, "hot_olr", 70.218)),
    "cold operating": (COLD, "nadir", (1800.0, "cold_olr", 0.0)),
    "cold survival": (SURVIVAL, "nadir", (1800.0, "cold_olr", 0.0)),
}
RAY_SEED = 2026
ECSS = "ECSS-E-HB-31-03A, Table 6-2: "
DELFT = "D. Patadia, TU Delft 2026, section 5.4: 0.01 to 0.1 W/K, cut to a symmetric range"


def _factor(half_width: float, row: str) -> UniformInput:
    return UniformInput(1.0, half_width, "1", ECSS + row)


def _optical(name: str, half_width: float, row: str) -> UniformInput:
    return UniformInput(DATA[name].value, half_width, "1", ECSS + row)


INPUTS = {
    "cell_alpha": _optical("cell_alpha", 0.10, "absorptivity"),
    "end_alpha": _optical("end_alpha", 0.10, "absorptivity"),
    "cell_eps": _optical("cell_eps", 0.03, "emissivity"),
    "end_eps": _optical("end_eps", 0.03, "emissivity"),
    "inner_eps": _optical("inner_eps", 0.03, "emissivity"),
    "edge_resistance": _factor(0.50, "contact resistance by similarity"),
    "stack_resistance": _factor(0.50, "contact resistance by similarity"),
    "battery_resistance": _factor(0.50, "contact resistance by similarity"),
    "board_conductance": UniformInput(DATA["G_boards"].value, 0.03, "W/K", DELFT),
    "battery_view": _factor(0.50, "shape factor, complex geometry"),
    "stack_capacity": _factor(0.25, "thermal capacity of equipment"),
    "battery_capacity": _factor(0.25, "thermal capacity of equipment"),
    "stack_power": _factor(0.10, "dissipation below 10 W"),
    "battery_power": _factor(0.10, "dissipation below 10 W"),
    "path_efficiency": UniformInput(
        DATA["path_efficiency"].value, 0.10, "1", "assumed around KYSAT and MEIJERING (D-053)"
    ),
}
NOMINAL = {name: p.nominal for name, p in INPUTS.items()}
Values = dict[str, float]


def inputs_of(design: boards.Design) -> dict[str, UniformInput]:
    """The same ranges around the nominal values of a design, and those of its coatings."""

    def around(name: str, coating: str, half_width: float, row: str) -> UniformInput:
        nominal = value(f"{coating}_{name.split('_')[1]}")
        # a range must stay physical, so a value near 0 or 1 gets a narrower one
        half_width = min(half_width, 0.99 * nominal, 1.0 - nominal)
        return UniformInput(nominal, half_width, "1", ECSS + row)

    out = dict(INPUTS)
    out["end_alpha"] = around("end_alpha", design.end, 0.10, "absorptivity")
    out["end_eps"] = around("end_eps", design.end, 0.03, "emissivity")
    out["inner_eps"] = around("inner_eps", design.inner, 0.03, "emissivity")
    if min(design.cells, design.side_cells or 1.0) < 1:
        out["rest_alpha"] = around("rest_alpha", design.rest, 0.10, "absorptivity")
        out["rest_eps"] = around("rest_eps", design.rest, 0.03, "emissivity")
    if design.battery_foil or design.payload_foil:
        out["foil_eps"] = around("foil_eps", "foil", 0.03, "emissivity")
    if design.standoff:
        source = "assumed: length between the joints and conductivity of the alloy (D-053)"
        out["standoff_resistance"] = UniformInput(1.0, 0.15, "1", source)
    return out


def power(
    orbit: Orbit, design: boards.Design, x: Values, heat: dict[str, float] | None = None
) -> dict[str, float]:
    """Heat [W] per node with the inputs x, the heaters and the losses of both. The sum
    is what the cells have to deliver."""
    mode, _, (_, _, beta) = orbit
    loads = design.loads(mode.loads, beta)
    factor = dict.fromkeys(loads, x["stack_power"]) | {"battery": x["battery_power"]}
    used = {n: P * factor[n] + (heat or {}).get(n, 0.0) for n, P in loads.items()}
    return boards.with_losses(used, x["path_efficiency"])


def response(
    orbit: Orbit,
    *,
    steps: int,
    ray_seed: int = RAY_SEED,
    design: boards.Design = boards.BASELINE,
    heat: dict[str, float] | None = None,
) -> Callable[[Values], Values]:
    """Extremes of every node [K]. Only the unit flux tables are shared by the draws.

    heat adds a constant heater power [W] per unit, which the cells deliver too.
    """
    _, attitude, (averaging, environment, beta) = orbit
    u = cases.units(attitude, beta)
    env = design_environments(value("inclination"), averaging)[environment]
    period = CircularOrbit(value("altitude"), beta).period

    def evaluate(x: Values) -> Values:
        params = design.inputs(x)
        heating = power(orbit, design, x, heat)
        # the battery covers what the cells cannot deliver in a short extreme
        load = min(sum(heating.values()), design.cell_output(u, env))
        table = cube.case_table(u, env, params=params, load_w=load)
        builder = partial(boards.build, params=params, ray_seed=ray_seed, power=heating)
        run = cube.periodic_run(table, period, steps, nodes=boards.NODES, builder=builder)
        if not abs(run.energy_residual) < 1e-8:
            raise RuntimeError(f"energy balance residual {run.energy_residual!r}")
        out = {}
        for j, name in enumerate(boards.NODES):
            out[name + "_min_K"] = float(run.T[:, j].min())
            out[name + "_max_K"] = float(run.T[:, j].max())
        return out

    return evaluate


def range_shifts(
    evaluate: Callable[[Values], Values],
    nominal: Values,
    inputs: dict[str, UniformInput] | None = None,
) -> dict[str, tuple[Values, Values]]:
    """Change of every output with one input at the low and at the high end.

    Full ranges, not slopes: these inputs do not act linearly. Half a contact
    resistance doubles its conductance, 1.5 times the resistance removes a third.
    """

    inputs = inputs or INPUTS
    centre = {k: p.nominal for k, p in inputs.items()}

    def shift(name: str, x: float) -> Values:
        y = evaluate(centre | {name: x})
        return {k: y[k] - nominal[k] for k in nominal}

    return {
        name: (shift(name, p.nominal - p.half_width), shift(name, p.nominal + p.half_width))
        for name, p in inputs.items()
    }


def combined(shifts: dict[str, tuple[Values, Values]], output: str) -> float:
    """Root sum of squares of the larger shift of every input [K]."""
    return math.hypot(*(max(abs(lo[output]), abs(hi[output])) for lo, hi in shifts.values()))


def study(case: str, folder: Path, samples: int, seed: int, steps: int) -> bool:
    orbit = SETTING[case]
    evaluate = response(orbit, steps=steps)
    mc = monte_carlo(evaluate, INPUTS, samples=samples, seed=seed)
    names = [name + "_" + side + "_K" for name in boards.NODES for side in ("min", "max")]
    stem = case.replace(" ", "_")
    with (folder / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["draw", *INPUTS, *names, "error"])
        writer.writeheader()
        for i, row in enumerate(mc.samples, 1):
            writer.writerow(dict(draw=i, error=row.error, **row.inputs, **row.outputs))
    if mc.failures:
        print(f"{case}: {mc.failures}/{samples} failed. No statistics. Inspect {stem}.csv")
        return False

    nominal = evaluate(NOMINAL)
    shifts = range_shifts(evaluate, nominal)
    refined = response(orbit, steps=2 * steps)(NOMINAL)
    other_rays = response(orbit, steps=steps, ray_seed=RAY_SEED + 1)(NOMINAL)
    checkpoints = sorted({samples // 2, samples})
    summaries = {n: mc.summary(count=n) for n in checkpoints}
    reports = {
        name: {
            "nominal_K": nominal[name],
            "range_shift_K": {k: [lo[name], hi[name]] for k, (lo, hi) in shifts.items()},
            "combined_shift_K": combined(shifts, name),
            "nominal_dt_halving_change_K": refined[name] - nominal[name],
            "nominal_ray_seed_change_K": other_rays[name] - nominal[name],
            "prefixes": {str(n): asdict(s[name]) for n, s in summaries.items()},
        }
        for name in names
    }
    write_json(folder / f"{stem}.json", reports)

    side = "max" if orbit[0].hot else "min"
    pick = max if side == "max" else min
    for node in ("battery", pick(boards.UNITS, key=lambda unit: nominal[f"{unit}_{side}_K"])):
        target = f"{node}_{side}_K"
        s = summaries[samples][target]
        print(
            f"\n{case}, {node} {side}: nominal {nominal[target] - 273.15:.1f} degC, "
            f"range shifts combined {combined(shifts, target):.1f} K"
        )
        p05, p50, p95 = (p - 273.15 for p in (s.p05, s.p50, s.p95))
        print(
            f"  {samples} draws: std {s.std:.2f} K, "
            f"P05/P50/P95 {p05:.1f}/{p50:.1f}/{p95:.1f} degC, 0 failures"
        )
        half = summaries[checkpoints[0]][target]
        print(f"  last doubling: P05 {s.p05 - half.p05:+.2f} K, P95 {s.p95 - half.p95:+.2f} K")
        print(
            f"  P/{2 * steps} instead of P/{steps}: {refined[target] - nominal[target]:+.3f} K, "
            f"other ray seed: {other_rays[target] - nominal[target]:+.3f} K"
        )
        order = sorted(
            shifts, key=lambda k: -max(abs(shifts[k][0][target]), abs(shifts[k][1][target]))
        )
        for k in order:
            lo, hi = shifts[k]
            print(f"  {k:18s} low {lo[target]:+6.2f} K   high {hi[target]:+6.2f} K")
    return True


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_settings(folder: Path, samples: int, seed: int, steps: int) -> None:
    for sign in (-1, 1):  # both corners of the ranges must be physical
        boards.BASELINE.inputs({k: p.nominal + sign * p.half_width for k, p in INPUTS.items()})
    write_json(
        folder / "settings.json",
        {
            "inputs": {k: asdict(p) for k, p in INPUTS.items()},
            "assumptions": "Independent uniform inputs over the full ranges, the same draws in "
            "all cases. Sources describe the ranges. Nominal values: examples/cubesat_3u_data.py.",
            "cases": {
                name: {
                    "power_W": mode.power,
                    "attitude": attitude,
                    "averaging_s": averaging,
                    "environment": environment,
                    "beta_deg": beta,
                }
                for name, (mode, attitude, (averaging, environment, beta)) in SETTING.items()
            },
            "altitude_m": value("altitude"),
            "inclination_deg": value("inclination"),
            "steps_per_orbit": steps,
            "periodic_tol_K": cube.TOL_PERIODIC,
            "max_orbits": cube.MAX_ORBITS,
            "samples": samples,
            "seed": seed,
            "ray_seed": RAY_SEED,
            "check_ray_seed": RAY_SEED + 1,
            "rays_per_surface": 200000,
            "temperature_unit": "K",
            "method": "PCG64, sorted input names. Linear quantiles. Range shifts at both ends.",
            "scope": "Three fixed orbits, constant internal powers delivered by the cells. "
            "No hardware evidence.",
            "energy_residual_limit": 1e-8,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--samples", type=int, default=64, help="paired draws (at least 8)")
    parser.add_argument("--seed", type=int, default=817)
    parser.add_argument("--steps", type=int, default=360, help="steps per orbit (at least 90)")
    args = parser.parse_args()
    if args.samples < 8 or args.steps < 90 or args.seed < 0:
        parser.error("require samples >= 8, steps >= 90 and seed >= 0")
    if args.out.exists():
        parser.error("--out must be a new directory to avoid mixing studies")
    args.out.mkdir(parents=True)
    save_settings(args.out, args.samples, args.seed, args.steps)
    print("Assumed ranges only. Check the last doubling before using percentiles.", flush=True)
    ok = [study(case, args.out, args.samples, args.seed, args.steps) for case in SETTING]
    if not all(ok):
        raise SystemExit("Incomplete study. See failed draws in CSV.")


if __name__ == "__main__":
    main()
