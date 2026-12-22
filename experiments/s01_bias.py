"""How much of the S-01 fit error comes from the nodal mesh alone (D-035)?

Fit G and emissivity to the frozen FEM calibration history itself, without
noise, offsets or missing rows. The FEM inputs are known, so any difference
from them is the structural bias of the nodal model. Compare it with the
noise-only standard deviation of the same fit at 0.05 K.

    python experiments/s01_bias.py [--refine]

The default uses 384 cells as in the S-01 fit (a few minutes). --refine
repeats the fit with 864 cells (about half an hour). All data are synthetic.
"""

from __future__ import annotations

import argparse

import numpy as np
import r02_case as c
from r02_plate import nodal, reference
from s01_data import FILES, NOISE_K, OFFSETS_K, power

from thermal_network import FitParameter, Observation, ThermalRun, fit_thermal_run

TRUTH = {"G": c.CONTACT, "eps": c.EMISSIVITY}
START = {"G": FitParameter(0.20, 0.05, 0.60, "W/K"), "eps": FitParameter(0.70, 0.10, 1.0, "1")}


def noiseless_run(history: c.Array) -> ThermalRun:
    """The FEM patch means as perfect observations."""
    p = np.r_[power("calibration"), 0.0]
    return ThermalRun(
        "synthetic",
        "S01-noiseless",
        "calibration",
        tuple(
            Observation(float(t), name, bounds, float(row[j]), "good", float(p[t]), c.BATH, c.BATH)
            for t, row in enumerate(history)
            for j, (name, bounds) in enumerate(c.PATCHES.items())
        ),
    )


def bias(n: int, history: c.Array) -> dict[str, float]:
    """Fit with 24 n^2 cells. Relative errors in %, RMS in K, bias in noise-only sigmas."""

    def predict(x):
        T = nodal(n, 4, contact=x["G"], eps=x["eps"]).temperature
        return {(t, k): float(row[j]) for t, row in enumerate(T) for j, k in enumerate(c.PATCHES)}

    fit = fit_thermal_run(
        noiseless_run(history),
        predict,
        START,
        offsets_K=dict.fromkeys(OFFSETS_K, 0.0),
        noise_std_K=NOISE_K,
    )
    sigma = fit.noise_only_std
    if sigma is None:
        raise RuntimeError(f"fit is not locally identifiable: {fit.warnings}")
    at_truth = nodal(n, 4).temperature - history
    out = {
        "cells": 24.0 * n * n,
        "rms_truth_K": float(np.sqrt(np.mean(at_truth**2))),
        "rms_fit_K": float(np.sqrt(np.mean([r.error_K**2 for r in fit.fitted]))),
    }
    for k, true in TRUTH.items():
        out[f"{k}_percent"] = 100.0 * (fit.parameters[k] / true - 1.0)
        out[f"{k}_sigmas"] = (fit.parameters[k] - true) / sigma[k]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="also fit with 864 cells")
    args = parser.parse_args()
    history = reference(FILES["calibration"])
    print("cells  RMS at the FEM inputs [K]  RMS after the fit [K]  G error        eps error")
    for n in (4, 6) if args.refine else (4,):
        r = bias(n, history)
        print(
            f"{r['cells']:5.0f}  {r['rms_truth_K']:25.4f}  {r['rms_fit_K']:21.4f}  "
            f"{r['G_percent']:+.2f} % ({r['G_sigmas']:+.1f} s)  "
            f"{r['eps_percent']:+.2f} % ({r['eps_sigmas']:+.1f} s)",
            flush=True,
        )
    print(f"s: standard deviation of the fit from {NOISE_K} K noise alone, 724 readings.")


if __name__ == "__main__":
    main()
