"""Convergence of the Monte Carlo view factors (V-17, D-025).

The closed 3U box (0.10 x 0.10 x 0.34 m) is ray traced with N rays per face
for N = 1e3 ... 1e6 and ten seeds each. For every N the script prints the RMS
error over the 30 off-diagonal elements against the closed forms, the same
RMS predicted by the binomial standard error sqrt(F (1 - F) / N), their
ratio, and the slope of log(RMS) against log(N) (expected: -1/2). It also
prints the time per million rays.

Run:  python experiments/mc_view_factors.py
"""

from __future__ import annotations

import time

import numpy as np

from thermal_network.view_factors import box_rectangles, box_view_factors, monte_carlo_view_factors

DIMS = (0.1, 0.1, 0.34)
RAYS = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
SEEDS = range(10)


def main() -> None:
    faces = box_rectangles(*DIMS)
    exact = box_view_factors(*DIMS)
    mask = exact > 0.0
    print("| N per face | RMS error | predicted | ratio |")
    print("|---|---|---|---|")
    rms_list = []
    rays_traced, seconds = 0, 0.0
    for n in RAYS:
        sq = []
        for seed in SEEDS:
            t0 = time.perf_counter()
            F = monte_carlo_view_factors(faces, n, seed=seed)
            seconds += time.perf_counter() - t0
            rays_traced += n * len(faces)
            sq.append(((F - exact)[mask] ** 2).mean())
        rms = float(np.sqrt(np.mean(sq)))
        predicted = float(np.sqrt((exact[mask] * (1.0 - exact[mask]) / n).mean()))
        rms_list.append(rms)
        print(f"| {n:,} | {rms:.2e} | {predicted:.2e} | {rms / predicted:.2f} |")
    slope = np.polyfit(np.log(RAYS), np.log(rms_list), 1)[0]
    print(f"\nSlope of log(RMS) against log(N): {slope:.3f} (expected -0.5)")
    print(f"Speed on this machine: {seconds / rays_traced * 1e6:.2f} s per million rays")


if __name__ == "__main__":
    main()
