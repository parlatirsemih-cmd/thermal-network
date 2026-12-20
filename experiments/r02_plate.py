"""Compare the R-02 nodal plate to a frozen FEM history in SI units (D-033).

Run python experiments/r02_plate.py for the comparison alone. Install the
fem extra and add --refine to recompute the independent reference and study
space and time resolutions separately. All data are synthetic.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import r02_case as c

from thermal_network import SIGMA, LoadTable, Model, solve_transient

REFERENCE = Path(__file__).parent / "reference" / "r02_fem.csv"


def reference(path: Path = REFERENCE) -> c.Array:
    """Check time, sensor identities, and units before comparing rows."""
    with path.open(encoding="utf-8") as f:
        if f.readline().strip() != c.HEADER:
            raise ValueError("unexpected reference columns or units")
        data = np.loadtxt(f, delimiter=",", ndmin=2)
    if data.shape != (c.END + 1, len(c.PATCHES) + 1) or not np.array_equal(
        data[:, 0], np.arange(c.END + 1)
    ):
        raise ValueError("reference time grid must be 0 through 180 s at 1 Hz")
    if not np.isfinite(data).all() or np.any(data[:, 1:] <= 0) or not np.all(data[0, 1:] == c.BATH):
        raise ValueError("invalid reference temperatures")
    return data[:, 1:]


def nodal(
    n: int = 4,
    rate: int = 4,
    *,
    contact: float = c.CONTACT,
    eps: float = c.EMISSIVITY,
    power_W: c.Array | None = None,
) -> c.History:
    """Square cell-centred network with a half-cell in series at the mount."""
    c.validate(n, rate, contact, eps)
    power = c.heater_profile(power_W)
    nx, ny = 6 * n, 4 * n
    h = c.LENGTH / nx
    if not np.isclose(h * ny, c.WIDTH):
        raise ValueError("expected square cells")
    cap = c.RHO * c.CP * c.THICKNESS * h * h
    g = c.K * c.THICKNESS
    # Contact area is distributed uniformly over ny parallel paths.
    edge = 0.0 if contact == 0 else 1 / (ny / contact + 0.5 / g)
    model = Model()
    names = [f"p{i}_{j}" for j in range(ny) for i in range(nx)]
    for name in names:
        model.add_node(name, cap, c.BATH)
    model.add_boundary("mount", c.BATH)
    model.add_boundary("walls", c.BATH)
    for k, name in enumerate(names):
        if k % nx:
            model.add_conductor(name, names[k - 1], g)
        elif edge:
            model.add_conductor(name, "mount", edge)
        if k >= nx:
            model.add_conductor(name, names[k - nx], g)
        if eps:
            model.add_radiative_link(name, "walls", eps * h * h)

    def cells(rect):
        x0, x1, y0, y1 = rect
        bounds = np.array([x0, x1, y0, y1]) / h
        if not np.allclose(bounds, np.rint(bounds), atol=1e-10, rtol=0):
            raise ValueError("patch must follow cell boundaries")
        a, b, d, e = np.rint(bounds).astype(int)
        return [i + nx * j for j in range(d, e) for i in range(a, b)]

    hot = cells(c.HEATER)
    # Repeat transition times to avoid ramping across a switch.
    starts = np.r_[0, np.flatnonzero(np.diff(power)) + 1]
    times = np.repeat(np.r_[starts, c.END], 2)[1:-1]
    q = np.repeat(power[starts], 2) / len(hot)
    loads = LoadTable(times, {names[k]: q for k in hot})
    t, T = solve_transient(model, c.END, dt=1 / rate, loads=loads)
    plate = T[:, : len(names)]
    sensors = np.column_stack(
        [plate[::rate, cells(rect)].mean(axis=1) for rect in c.PATCHES.values()]
    )
    # Integrate losses at the ends of the backward Euler steps.
    stored = cap * (plate[1:] - c.BATH).sum(axis=1)
    mount = edge * np.cumsum((plate[1:, ::nx] - c.BATH).sum(axis=1)) / rate
    rad = eps * h * h * SIGMA * np.cumsum((plate[1:] ** 4 - c.BATH**4).sum(axis=1)) / rate
    supplied = np.interp(t[1:], np.arange(c.END + 1), np.r_[0.0, np.cumsum(power)])
    balance = np.max(np.abs(supplied - stored - mount - rad)) / supplied[-1]
    return c.History(
        sensors,
        float(stored[-1]),
        float(mount[-1]),
        float(rad[-1]),
        float(balance),
        float(supplied[-1]),
    )


def compare(actual: c.Array, expected: c.Array) -> dict:
    if actual.shape != expected.shape or actual.shape != (c.END + 1, len(c.PATCHES)):
        raise ValueError("expected one column per patch and one row per second")
    delta = actual - expected
    if not np.isfinite(delta).all():
        raise ValueError("nonfinite temperature difference")
    i, j = np.unravel_index(np.abs(delta).argmax(), delta.shape)
    return {
        "max_abs_K": float(abs(delta[i, j])),
        "time_s": int(i),
        "patch": list(c.PATCHES)[j],
        "signed_K": float(delta[i, j]),
        "rms_K": float(np.sqrt(np.mean(delta**2))),
        "patch_max_abs_K": dict(zip(c.PATCHES, map(float, np.abs(delta).max(axis=0)), strict=True)),
    }


def refinements(fine: c.History, frozen: c.Array) -> dict:
    from r02_fem import fem

    ref = fem()
    report = {"frozen_max_change_K": compare(ref.temperature, frozen)["max_abs_K"]}
    if report["frozen_max_change_K"] > 1e-7:
        raise RuntimeError("regenerated FEM differs from frozen history")
    for name, run, final, n in (("FE", fem, ref, 16), ("network", nodal, fine, 4)):
        report[name + "_energy"] = {k: v for k, v in asdict(final).items() if k != "temperature"}
        for mode, grids in (("mesh", [(n // 4, 4), (n // 2, 4)]), ("time", [(n, 1), (n, 2)])):
            histories = [run(size, rate).temperature for size, rate in grids] + [final.temperature]
            changes = [
                compare(a, b)["max_abs_K"]
                for a, b in zip(histories[:-1], histories[1:], strict=True)
            ]
            print(f"{name} {mode} changes [K]: {changes[0]:.6f}, {changes[1]:.6f}")
            report[name + "_" + mode + "_K"] = changes
            if changes[1] >= changes[0]:
                raise RuntimeError(f"{name} {mode} differences did not decrease")
            if name == "FE" and changes[1] > 0.03:
                raise RuntimeError(f"refine FEM {mode} further")
    # Inspect the residual mesh dependence of the regression grid as well.
    extra = nodal(6, 4)
    check = compare(extra.temperature, frozen)
    report["network_864_vs_fem"] = check
    report["network_384_to_864_K"] = compare(extra.temperature, fine.temperature)["max_abs_K"]
    print(f"864 cells vs FEM: max {check['max_abs_K']:.6f} K")
    if check["max_abs_K"] >= compare(fine.temperature, frozen)["max_abs_K"]:
        raise RuntimeError("extra nodal refinement did not improve agreement")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refine", action="store_true", help="also run scikit-fem and refinement grids"
    )
    parser.add_argument("--out", type=Path, help="new directory for aligned histories and metrics")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("--out must be a new directory")
    if args.refine and find_spec("skfem") is None:
        parser.error('install the FEM extra with python -m pip install -e ".[fem]"')
    frozen = reference()
    run = nodal()
    result = compare(run.temperature, frozen)
    print(
        f"R-02: max {result['max_abs_K']:.6f} K at {result['patch']}, "
        f"{result['time_s']} s. RMS {result['rms_K']:.6f} K."
    )
    result["limit_K"] = c.TOL_K
    result["status"] = "pass" if result["max_abs_K"] <= c.TOL_K else "FAIL"
    result["description"] = "Synthetic R-02 simulation. Four patch means sampled at 1 Hz."
    if args.refine:
        result["refinement"] = refinements(run, frozen)
    if args.out:
        args.out.mkdir(parents=True)
        for label, T in (
            ("fem", frozen),
            ("nodal", run.temperature),
            ("nodal_minus_fem", run.temperature - frozen),
        ):
            np.savetxt(
                args.out / f"{label}.csv",
                np.column_stack((np.arange(c.END + 1), T)),
                fmt=["%d"] + ["%.9f"] * len(c.PATCHES),
                delimiter=",",
                header=c.HEADER,
                comments="",
            )
        (args.out / "metrics.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if result["max_abs_K"] > c.TOL_K:
        raise SystemExit(f"R-02 exceeds {c.TOL_K} K")
    print("R-02 pass")


if __name__ == "__main__":
    main()
