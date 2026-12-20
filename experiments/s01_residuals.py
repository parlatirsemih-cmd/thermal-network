"""Post-fit residual checks for S-01. No parameter updates or held-out re-solves."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import numpy as np
import r02_case as c
from r02_plate import nodal
from s01_data import load_s01
from s01_fit import frozen, metrics, save

from thermal_network import Residual, evaluate_thermal_run


def lag_one(rows):
    """Pearson correlation of residuals at t and t+1 s within a single sensor."""
    order = sorted(rows, key=lambda r: r.time_s)
    pairs = [
        (a.error_K, b.error_K)
        for a, b in zip(order[:-1], order[1:], strict=True)
        if b.time_s - a.time_s == 1
    ]
    if len(pairs) < 3:
        return None
    x, y = np.array(pairs).T
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def describe(rows):
    worst = max(rows, key=lambda r: abs(r.error_K))
    return {
        "pooled": metrics(rows),
        "worst": asdict(worst) | {"error_K": worst.error_K},
        "lag_1s": {k: lag_one([r for r in rows if r.sensor == k]) for k in c.PATCHES},
        "heater": metrics([r for r in rows if r.sensor == "heater"]),
    }


def check(folder: Path, out: Path, *, refine: bool):
    s, _, x = frozen(folder, out)
    results = {"source": "synthetic", "fixed_parameters": x}
    for role in ("calibration", "holdout"):
        with (out / f"{role}_residuals.csv").open(encoding="utf-8", newline="") as stream:
            rows = [
                Residual(
                    float(r["time_s"]), r["sensor"], float(r["corrected_K"]), float(r["final_K"])
                )
                for r in csv.DictReader(stream)
            ]
        results[role] = describe(rows)
    if refine:
        run = load_s01(folder / "calibration.csv", role="calibration")
        T = nodal(6, 4, contact=x["G"], eps=x["eps"]).temperature
        predictions = {
            (t, k): float(row[j]) for t, row in enumerate(T) for j, k in enumerate(c.PATCHES)
        }
        rows = evaluate_thermal_run(run, predictions, offsets_K=s["sensor_offset_K"])
        results["calibration_864_cells"] = describe(rows)
    save(out / "residual_check.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refine", action="store_true", help="also solve calibration at 864 cells")
    args = parser.parse_args()
    print(check(args.data, args.out, refine=args.refine))
