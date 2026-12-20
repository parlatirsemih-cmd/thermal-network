"""Generate the synthetic S-01 plate records from two frozen FEM histories (D-034).

Run python experiments/s01_data.py --out experiments/s01/raw/run01.
No fit is performed. Keep holdout and audit files out of parameter selection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import r02_case as c
from r02_plate import REFERENCE, reference

from thermal_network import ThermalRun, read_thermal_csv
from thermal_network.measurements import Role

ROLES: tuple[Role, ...] = ("calibration", "holdout")
FILES = {"calibration": REFERENCE, "holdout": REFERENCE.with_name("s01_holdout_fem.csv")}
OFFSETS_K = {"mount": 0.08, "heater": -0.06, "upper": 0.04, "far": -0.03}
NOISE_K = 0.05  # assumed standard deviation, not an instrument specification
SPIKE_K = 1.5
# (first missing second on upper, suspect second on far)
FAULTS = {"calibration": (72, 40), "holdout": (49, 112)}


def power(role: Role) -> c.Array:
    """One value per one-second interval. The last sample is an endpoint."""
    if role == "calibration":
        return c.heater_profile()
    if role != "holdout":
        raise ValueError("unknown role")
    p = np.zeros(c.END)
    p[15:45] = 8
    p[90:135] = 4
    return p


def check_fem() -> dict:
    """Independent regeneration is optional. Do not overwrite either reference."""
    from r02_fem import fem

    checks = {}
    for role in ROLES:
        p = power(role)
        full = fem(power_W=p)
        frozen = reference(FILES[role])
        error = float(np.max(abs(full.temperature - frozen)))
        if error > 1e-7:
            raise RuntimeError(f"{role}: FEM differs from stored data by {error:g} K")
        checks[role] = {"max_difference_K": error, "relative_energy_residual": full.balance}
        if role == "holdout":
            for key, n, rate in (("mesh", 8, 4), ("time", 16, 2)):
                coarse = fem(n, rate, power_W=p)
                change = float(np.max(abs(coarse.temperature - full.temperature)))
                if change > 0.03:
                    raise RuntimeError(f"{role}: refine {key}, change {change:g} K")
                checks[role][key + "_change_K"] = change
    return checks


def load_s01(path: Path, *, role: Role) -> ThermalRun:
    """Load exactly one S-01 profile and verify the full schedule and geometry."""
    run = read_thermal_csv(path, expected_role=role, expected_source="synthetic")
    p = np.r_[power(role), 0.0]
    if run.run_id != "S01-" + role or len(run.observations) != len(p) * len(c.PATCHES):
        raise ValueError("unexpected S-01 ID or sample count")
    for i, r in enumerate(run.observations):
        t = i // len(c.PATCHES)
        if r.time_s != t or r.bounds_m != c.PATCHES.get(r.sensor):
            raise ValueError(f"unexpected S-01 time or patch at row {i + 2}")
        if (r.heater_W, r.mount_K, r.shroud_K) != (p[t], c.BATH, c.BATH):
            raise ValueError(f"unexpected S-01 excitation at {t} s")
    return run


def _write_run(out: Path, role: Role, seed: int) -> dict:
    clean = reference(FILES[role])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, ROLES.index(role)])))
    noise = rng.normal(0.0, NOISE_K, clean.shape)
    p = np.r_[power(role), 0.0]
    gap, spike = FAULTS[role]
    path = out / f"{role}.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(ThermalRun.columns)
        for t, watts in enumerate(p):
            for j, (sensor, rect) in enumerate(c.PATCHES.items()):
                temp = clean[t, j] + OFFSETS_K[sensor] + noise[t, j]
                flag = "good"
                if sensor == "upper" and gap <= t < gap + 3:
                    flag = "missing"
                if sensor == "far" and t == spike:
                    flag = "suspect"
                    temp += SPIKE_K
                writer.writerow(
                    (
                        "synthetic",
                        "S01-" + role,
                        role,
                        t,
                        sensor,
                        *rect,
                        "" if flag == "missing" else f"{temp:.9f}",
                        flag,
                        watts,
                        c.BATH,
                        c.BATH,
                    )
                )

    run = load_s01(path, role=role)
    residual = []
    for r in run.usable:
        j = list(c.PATCHES).index(r.sensor)
        if r.temperature_K is None:
            raise RuntimeError("good reading missing")
        residual.append(r.temperature_K - OFFSETS_K[r.sensor] - clean[int(r.time_s), j])
    return {
        "reference": FILES[role].name,
        "stream": ROLES.index(role),
        "input_J": run.energy_J,
        "rows": len(run.observations),
        "good": len(run.usable),
        "missing_upper_s": list(range(gap, gap + 3)),
        "suspect_far_s": spike,
        "mean_after_offset_minus_fem_K": float(np.mean(residual)),
        "std_after_offset_minus_fem_K": float(np.std(residual, ddof=1)),
    }


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def generate(out: Path, *, seed: int = 901, verify_fem: bool = False) -> None:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if out.exists():
        raise FileExistsError(f"choose a new output directory: {out}")
    checks = check_fem() if verify_fem else None
    out.mkdir(parents=True)
    audit = out / "audit"
    audit.mkdir()
    runs = {role: _write_run(out, role, seed) for role in ROLES}
    _json(
        out / "settings.json",
        {
            "source": "synthetic",
            "schema": 1,
            "case": "S-01",
            "initial_K": c.BATH,
            "time": "elapsed seconds, 1 Hz, 0 to 180 inclusive",
            "power": "W, held on [t,t+1). The terminal zero has no duration.",
            "coordinates": "m, lower left origin, area means on R-02 plate",
            "sensor_offset_K": OFFSETS_K,
            "correction": "subtract once from good raw readings",
            "noise_std_K": NOISE_K,
            "starting_model": {"contact_W_per_K": 0.20, "emissivity": 0.70},
            "fit_file": "calibration.csv",
            "prediction_only_file": "holdout.csv",
        },
    )
    _json(
        audit / "truth.json",
        {
            "source": "synthetic",
            "seed": seed,
            "numpy": np.__version__,
            "generator": "PCG64, SeedSequence([seed, stream]), independent normal noise",
            "true_contact_W_per_K": c.CONTACT,
            "true_emissivity": c.EMISSIVITY,
            "spike_K": SPIKE_K,
            "runs": runs,
            "regeneration": checks,
        },
    )
    for role, data in runs.items():
        print(f"Synthetic {role}: {data['good']}/{data['rows']} good, {data['input_J']:g} J")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--seed", type=int, default=901)
    parser.add_argument(
        "--verify-fem", action="store_true", help="also regenerate and check FEM grids"
    )
    args = parser.parse_args()
    if args.seed < 0 or args.out.exists():
        parser.error("require a nonnegative seed and a new output directory")
    if args.verify_fem:
        from importlib.util import find_spec

        if find_spec("skfem") is None:
            parser.error('install the extra with python -m pip install -e ".[fem]"')
    generate(args.out, seed=args.seed, verify_fem=args.verify_fem)
