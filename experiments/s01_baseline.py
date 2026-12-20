"""Audit the S-01 calibration residual before any parameter fitting (D-034).

Run python experiments/s01_baseline.py DIRECTORY produced by s01_data.py.
Use the known FEM inputs ONLY for this synthetic audit, never as fitted values.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import r02_case as c
from r02_plate import nodal, reference
from s01_data import load_s01


def audit(folder: Path) -> dict[str, float]:
    run = load_s01(folder / "calibration.csv", role="calibration")
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    target = folder / "audit" / "synthetic_calibration_residuals.csv"
    if target.exists():
        raise FileExistsError(f"existing audit: {target}")
    if settings["source"] != "synthetic" or settings["case"] != "S-01" or settings["schema"] != 1:
        raise ValueError("unexpected S-01 settings")
    start = settings["starting_model"]
    offsets = settings["sensor_offset_K"]
    if set(offsets) != set(c.PATCHES) or not np.isfinite(list(offsets.values())).all():
        raise ValueError("expected finite offsets for all patches")
    clean = reference()
    at_truth = nodal().temperature
    initial = nodal(contact=start["contact_W_per_K"], eps=start["emissivity"]).temperature
    rows = []
    for r in run.usable:
        t = int(r.time_s)
        j = list(c.PATCHES).index(r.sensor)
        observed = r.temperature_K - offsets[r.sensor]
        noise = observed - clean[t, j]
        spatial_temporal = clean[t, j] - at_truth[t, j]
        parameters = at_truth[t, j] - initial[t, j]
        residual = observed - initial[t, j]
        rows.append((t, r.sensor, noise, spatial_temporal, parameters, residual))
    if not rows:
        raise ValueError("no usable calibration observations")
    values = np.asarray([r[2:] for r in rows], dtype=float)
    if not np.allclose(values[:, :3].sum(axis=1), values[:, 3], rtol=0, atol=1e-10):
        raise RuntimeError("residual components do not close")
    names = ["noise_K", "fem_minus_nodal_K", "parameter_effect_K", "residual_K"]
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_s", "sensor", *names])
        writer.writerows(rows)
    return dict(zip(names, map(float, np.sqrt(np.mean(values**2, axis=0))), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for name, value in audit(args.folder).items():
        print(f"Synthetic calibration RMS {name}: {value:.6f}")
