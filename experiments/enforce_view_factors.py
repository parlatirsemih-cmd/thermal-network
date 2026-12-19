"""Compare raw and corrected Monte Carlo results with closed forms (D-028).

Run: python experiments/enforce_view_factors.py
For each geometry use the same rays in both runs. Pool squared errors across
seeds 0..19 and all off-diagonal entries before taking the square root.
Report the escape column separately. A win is a strictly smaller off-diagonal
RMS for that seed. Exchange residuals are in square metres.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from models import v19_cases, v19_errors  # noqa: E402

from thermal_network import monte_carlo_view_factors, radiosity_R  # noqa: E402

N = 20_000
SEEDS = range(20)


def main() -> None:
    print(f"{N:,} rays per face, {len(SEEDS)} seeds. Columns show raw / corrected.")
    print("| Scene | RMS F | RMS escape | Max reciprocity residual [m²] | Wins |")
    print("|---|---|---|---|---|")
    for name, faces, exact, mode in v19_cases():
        A = np.array([face.area for face in faces])
        mask = ~np.eye(len(A), dtype=bool)
        errors = np.zeros((len(SEEDS), 2, 2))
        residual = np.zeros(2)
        for k, seed in enumerate(SEEDS):
            for j, option in enumerate((None, mode)):
                F = monte_carlo_view_factors(faces, N, seed=seed, enforce=option)
                if option is not None:
                    radiosity_R(A, np.full(len(A), 0.8), F)
                E = v19_errors(F, exact)
                errors[k, j, 0] = np.mean(E[:, :-1][mask] ** 2)
                errors[k, j, 1] = np.mean(E[:, -1] ** 2)
                X = A[:, None] * F
                residual[j] = max(residual[j], np.abs(X - X.T).max())
        rms = np.sqrt(errors.mean(axis=0))
        wins = np.count_nonzero(errors[:, 1, 0] < errors[:, 0, 0])
        escape = f"{rms[0, 1]:.3e} / {rms[1, 1]:.3e}" if mode == "open" else "sealed"
        print(
            f"| {name} | {rms[0, 0]:.3e} / {rms[1, 0]:.3e} | {escape} | "
            f"{residual[0]:.2e} / {residual[1]:.2e} | {wins}/{len(SEEDS)} |"
        )


if __name__ == "__main__":
    main()
