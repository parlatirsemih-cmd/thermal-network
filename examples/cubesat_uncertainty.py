"""Paired 3U uncertainty study. See D-032 for assumptions and interpretation."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path

import cubesat_3u as cube
from cubesat_3u_data import DATA, value

from thermal_network import (
    CircularOrbit,
    UniformInput,
    design_environments,
    linearized_uncertainty,
    monte_carlo,
)

CASES = {"cold_olr": 0.0, "hot_olr": -70.218}
AVERAGING = 1800.0  # s, fixed across draws
RAY_SEED = 2026
INPUTS = {
    "alpha": UniformInput(cube.DEFAULTS.alpha, 0.02, "1", DATA["cell_alpha"].source),
    "eps": UniformInput(cube.DEFAULTS.eps, 0.02, "1", DATA["cell_eps"].source),
    "G": UniformInput(cube.DEFAULTS.G, 0.01, "W/K", DATA["G_battery_stack"].source),
    "C": UniformInput(cube.DEFAULTS.C, 25.0, "J/K", "illustrative mass times specific heat"),
}
NOMINAL = {name: p.nominal for name, p in INPUTS.items()}


def response(
    case: str, *, steps: int, ray_seed: int = RAY_SEED
) -> Callable[[dict[str, float]], dict[str, float]]:
    """Cache only the unit flux tables, with optical factors applied per draw."""
    orbit = CircularOrbit(value("altitude"), CASES[case])
    u = cube.unit_tables(orbit)
    env = design_environments(value("inclination"), AVERAGING)[case]

    def evaluate(x: dict[str, float]) -> dict[str, float]:
        params = cube.ThermalInputs(**x)
        table = cube.case_table(u, env, params=params)
        builder = partial(cube.build, params=params, ray_seed=ray_seed)
        run = cube.periodic_run(table, orbit.period, steps, builder=builder)
        if not abs(run.energy_residual) < 1e-8:
            raise RuntimeError(f"energy balance residual {run.energy_residual!r}")
        out = {}
        for j, name in enumerate(cube.NODES):
            out[name + "_min_K"] = float(run.T[:, j].min())
            out[name + "_max_K"] = float(run.T[:, j].max())
        return out

    return evaluate


def study(case: str, folder: Path, samples: int, seed: int, steps: int) -> bool:
    evaluate = response(case, steps=steps)
    mc = monte_carlo(evaluate, INPUTS, samples=samples, seed=seed)
    names = [name + "_" + side + "_K" for name in cube.NODES for side in ("min", "max")]
    with (folder / f"{case}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["draw", *INPUTS, *names, "error"])
        writer.writeheader()
        for i, row in enumerate(mc.samples, 1):
            writer.writerow(dict(draw=i, error=row.error, **row.inputs, **row.outputs))
    if mc.failures:
        print(f"{case}: {mc.failures}/{samples} failed. No statistics. Inspect {case}.csv")
        return False

    fine = linearized_uncertainty(evaluate, INPUTS, fraction=0.05)
    coarse = linearized_uncertainty(evaluate, INPUTS, fraction=0.1)
    refined = response(case, steps=2 * steps)(NOMINAL)
    other_rays = response(case, steps=steps, ray_seed=RAY_SEED + 1)(NOMINAL)
    checkpoints = sorted({samples // 4, samples // 2, samples})
    summaries = {n: mc.summary(count=n) for n in checkpoints}
    reports = {}
    for name in names:
        y = fine[name]
        effects = y.effect
        reports[name] = {
            "local": asdict(y),
            "rank_by_abs_effect": sorted(effects, key=lambda k: abs(effects[k]), reverse=True),
            "effect_change_on_halving_K": {k: effects[k] - coarse[name].effect[k] for k in effects},
            "nominal_dt_halving_change_K": refined[name] - y.nominal,
            "nominal_ray_seed_change_K": other_rays[name] - y.nominal,
            "prefixes": {str(n): asdict(s[name]) for n, s in summaries.items()},
        }
    write_json(folder / f"{case}.json", reports)
    target = "battery_min_K" if case.startswith("cold") else "battery_max_K"
    print(
        f"{case} {target}: nominal {fine[target].nominal:.3f} K, "
        f"linear u {fine[target].u:.3f} K, {mc.failures} failures"
    )
    for n, stats in summaries.items():
        s = stats[target]
        print(f"  n={n}: std {s.std:.3f} K, P05/P50/P95 {s.p05:.3f}/{s.p50:.3f}/{s.p95:.3f} K")
    prev, last = (summaries[n][target] for n in checkpoints[-2:])
    print(
        f"  last doubling: P05 shift {last.p05 - prev.p05:+.3f} K, "
        f"P95 shift {last.p95 - prev.p95:+.3f} K (diagnostic only)"
    )
    for k in sorted(INPUTS, key=lambda k: abs(fine[target].effect[k]), reverse=True):
        print(f"  {k} +1 standard uncertainty: {fine[target].effect[k]:+.3f} K (local)")
    return True


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_settings(folder: Path, samples: int, seed: int, steps: int) -> None:
    expected = {"alpha": "1", "eps": "1", "G": "W/K", "C": "J/K"}
    if {k: p.unit for k, p in INPUTS.items()} != expected:
        raise ValueError(f"expected input units {expected}")
    for sign in (-1, 1):
        cube.ThermalInputs(**{k: p.nominal + sign * p.half_width for k, p in INPUTS.items()})
    write_json(
        folder / "settings.json",
        {
            "inputs": {k: asdict(p) for k, p in INPUTS.items()},
            "assumptions": "Sources describe nominal values only. All widths illustrative. "
            "Independent uniform inputs shared across both cases and all cell faces.",
            "cases_beta_deg": CASES,
            "altitude_m": value("altitude"),
            "inclination_deg": value("inclination"),
            "averaging_s": AVERAGING,
            "steps_per_orbit": steps,
            "periodic_tol_K": cube.TOL_PERIODIC,
            "max_orbits": cube.MAX_ORBITS,
            "samples": samples,
            "seed": seed,
            "ray_seed": RAY_SEED,
            "check_ray_seed": RAY_SEED + 1,
            "rays_per_surface": 200000,
            "difference_fractions": [0.1, 0.05],
            "temperature_unit": "K",
            "method": "PCG64, sorted input names. Central differences. Linear quantiles.",
            "width_source": "Assumed for sensitivity exploration only (D-032).",
            "scope": "Two fixed cases, constant internal powers delivered by the cells. "
            "No hardware evidence.",
            "energy_residual_limit": 1e-8,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    print(
        "Illustrative paired draws only. Check prefix stability before using percentiles.",
        flush=True,
    )
    ok = [study(case, args.out, args.samples, args.seed, args.steps) for case in CASES]
    if not all(ok):
        raise SystemExit("Incomplete study. See failed draws in CSV.")


if __name__ == "__main__":
    main()
