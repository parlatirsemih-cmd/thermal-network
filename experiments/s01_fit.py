"""S-01 bounded correlation. Fit, freeze, predict and audit separately (D-035)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import r02_case as c
import scipy
from r02_plate import nodal
from s01_data import load_s01, power

from thermal_network import FitParameter, evaluate_thermal_run, fit_thermal_run

SCORE_LIMIT_K = 0.10
RECOVERY_LIMIT = 0.10
CONTROL_LIMIT = 1e-5


def settings(folder: Path):
    s = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if (s["case"], s["schema"], s["source"], s["initial_K"]) != ("S-01", 1, "synthetic", c.BATH):
        raise ValueError("unexpected S-01 settings")
    start = s["starting_model"]
    params = {
        "G": FitParameter(start["contact_W_per_K"], 0.05, 0.60, "W/K"),
        "eps": FitParameter(start["emissivity"], 0.10, 1.0, "1"),
    }
    return s, params


def fingerprint(folder: Path):
    return {
        f: hashlib.sha256((folder / f).read_bytes()).hexdigest()
        for f in ("settings.json", "calibration.csv")
    }


def simulate(x, role, *, small=False):
    """Fixed plate and prescribed power only. No observation temperatures needed."""
    dims = (1, 1) if small else (4, 4)
    h = nodal(*dims, contact=x["G"], eps=x["eps"], power_W=power(role))
    return {
        (t, name): float(T[j])
        for t, T in enumerate(h.temperature)
        for j, name in enumerate(c.PATCHES)
    }


def metrics(rows):
    if not rows:
        raise ValueError("no residuals")
    d = np.array([r.error_K for r in rows])
    return {
        "count": len(rows),
        "rms_K": float(np.sqrt(np.mean(d * d))),
        "bias_K": float(d.mean()),
        "max_abs_K": float(np.max(np.abs(d))),
    }


def compare(folder, role, before, after):
    pairs = list(zip(before, after, strict=True))
    for a, b in pairs:
        if (a.sensor, a.time_s, a.observed_K) != (b.sensor, b.time_s, b.observed_K):
            raise ValueError("misaligned residuals")
    summary = {}
    for label, seq in (("initial", before), ("final", after)):
        summary[label] = metrics(seq)
        summary[label]["sensors"] = {
            name: metrics([r for r in seq if r.sensor == name]) for name in c.PATCHES
        }
    summary["rms_check"] = summary["final"]["rms_K"] < min(
        SCORE_LIMIT_K, summary["initial"]["rms_K"]
    )
    with (folder / f"{role}_residuals.csv").open("x", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            [
                "source",
                "role",
                "time_s",
                "sensor",
                "corrected_K",
                "initial_K",
                "final_K",
                "initial_residual_K",
                "final_residual_K",
            ]
        )
        for a, b in pairs:
            w.writerow(
                [
                    "synthetic",
                    role,
                    a.time_s,
                    a.sensor,
                    a.observed_K,
                    a.predicted_K,
                    b.predicted_K,
                    a.error_K,
                    b.error_K,
                ]
            )
    print(f"{role} RMS: {summary['initial']['rms_K']:.6f} -> {summary['final']['rms_K']:.6f} K")
    return summary


def save(path, data):
    text = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def fit(folder: Path, out: Path):
    if out.exists():
        raise FileExistsError("choose a new fit directory")
    s, specs = settings(folder)
    inputs = fingerprint(folder)
    run = load_s01(folder / "calibration.csv", role="calibration")

    def predict(x):
        print(f"Calibration solve G={x['G']:.7f} W/K, eps={x['eps']:.7f}", flush=True)
        return simulate(x, "calibration")

    result = fit_thermal_run(
        run, predict, specs, offsets_K=s["sensor_offset_K"], noise_std_K=s["noise_std_K"]
    )
    if inputs != fingerprint(folder):
        raise RuntimeError("inputs changed during calibration")
    out.mkdir(parents=True)
    stats = compare(out, "calibration", result.initial, result.fitted)
    diagnostics = asdict(result)
    del diagnostics["initial"], diagnostics["fitted"]
    record = {
        "case": "S-01",
        "source": "synthetic",
        "input_sha256": inputs,
        "settings": {k: asdict(p) for k, p in specs.items()},
        "grid": {"n": 4, "rate": 4},
        "rms_limit_K": SCORE_LIMIT_K,
        "relative_recovery_limit": RECOVERY_LIMIT,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "diagnostics": diagnostics,
        "calibration": stats,
    }
    save(out / "fit.json", record)
    print("Frozen estimates:", result.parameters, "Warnings:", result.warnings)


def frozen(folder: Path, out: Path):
    """Check that the recorded fit refers to this calibration data and recipe."""
    s, specs = settings(folder)
    rec = json.loads((out / "fit.json").read_text(encoding="utf-8"))
    if (
        rec["case"] != "S-01"
        or rec["source"] != "synthetic"
        or rec["input_sha256"] != fingerprint(folder)
        or rec["settings"] != {k: asdict(p) for k, p in specs.items()}
        or rec["grid"] != {"n": 4, "rate": 4}
        or rec["relative_recovery_limit"] != RECOVERY_LIMIT
        or rec["rms_limit_K"] != SCORE_LIMIT_K
    ):
        raise ValueError("calibration inputs or protocol changed since fit")
    x = rec["diagnostics"]["parameters"]
    if set(x) != set(specs) or not all(
        type(x[k]) in (float, int) and p.lower <= x[k] <= p.upper for k, p in specs.items()
    ):
        raise ValueError("invalid frozen parameters")
    return s, specs, x


def predict(folder: Path, out: Path):
    """Make predictions before reading any held-out sensor temperature."""
    s, specs, x = frozen(folder, out)
    if (out / "prediction.json").exists() or (out / "holdout_residuals.csv").exists():
        raise FileExistsError("prediction already recorded")
    start = {k: p.start for k, p in specs.items()}
    y0 = simulate(start, "holdout")
    y1 = simulate(x, "holdout")
    run = load_s01(folder / "holdout.csv", role="holdout")
    before = evaluate_thermal_run(run, y0, offsets_K=s["sensor_offset_K"])
    after = evaluate_thermal_run(run, y1, offsets_K=s["sensor_offset_K"])
    score = compare(out, "holdout", before, after)
    save(
        out / "prediction.json",
        {
            "source": "synthetic",
            "parameters": x,
            "rms_limit_K": SCORE_LIMIT_K,
            "holdout_sha256": hashlib.sha256((folder / "holdout.csv").read_bytes()).hexdigest(),
            "holdout": score,
        },
    )
    return score


def control(run, specs, truth):
    """Isolate inverse-code recovery with a cheap, identical noiseless forward model."""

    def forward(x):
        return simulate(x, "calibration", small=True)

    exact = forward(truth)
    perfect = replace(
        run,
        observations=tuple(replace(r, temperature_K=exact[r.time_s, r.sensor]) for r in run.usable),
    )
    result = fit_thermal_run(
        perfect, forward, specs, offsets_K=dict.fromkeys(c.PATCHES, 0.0), noise_std_K=1.0
    )
    return result.parameters


def recovery(folder: Path, out: Path):
    """Open the synthetic truth only after freezing and evaluating the fit."""
    _, specs, x = frozen(folder, out)
    prediction = json.loads((out / "prediction.json").read_text(encoding="utf-8"))
    if x != prediction["parameters"]:
        raise ValueError("prediction and fit do not match")
    audit = json.loads((folder / "audit/truth.json").read_text(encoding="utf-8"))
    truth = {"G": audit["true_contact_W_per_K"], "eps": audit["true_emissivity"]}
    if audit["source"] != "synthetic" or not all(
        type(truth[k]) in (float, int) and math.isfinite(truth[k]) and truth[k] > 0 for k in specs
    ):
        raise ValueError("invalid synthetic truth")
    run = load_s01(folder / "calibration.csv", role="calibration")
    same = control(run, specs, truth)

    def assess(values, limit):
        errors = {k: values[k] / v - 1 for k, v in truth.items()}
        return {
            "parameters": values,
            "signed_relative_errors": errors,
            "relative_limit": limit,
            "within_limit": all(abs(e) <= limit for e in errors.values()),
        }

    report = {
        "source": "synthetic",
        "generating_parameters": truth,
        "noiseless_24_cell_control": assess(same, CONTROL_LIMIT),
        "noisy_fem_to_384_cells": assess(x, RECOVERY_LIMIT),
    }
    save(out / "recovery.json", report)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict", "audit"))
    parser.add_argument("data", type=Path, help="S-01 CSV and settings directory")
    parser.add_argument("out", type=Path, help="new for fit, same path for predict and audit")
    args = parser.parse_args()
    if args.stage == "fit":
        fit(args.data, args.out)
    elif args.stage == "predict":
        predict(args.data, args.out)
    else:
        recovery(args.data, args.out)


if __name__ == "__main__":
    main()
