"""Compute the steady-state validation cases and fill their rows in VALIDATION.md.

Fills the "Obtained", "Error" and "Status" columns of V-01..V-03. "Error" is
the largest absolute temperature error over the diffusion nodes, and in
brackets the largest error relative to the node's expected rise above the
boundary temperature, |T - T_exp| / (T_exp - T_b). For V-03 both are the worst
over all starting guesses. The tolerance (in K) is read from the table itself.

The cases are taken from tests/models.py, the same definitions the tests use.

Run:  python scripts/update_validation.py
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from models import (  # noqa: E402
    expected_mixed,
    expected_v01,
    expected_v02,
    make_mixed_model,
    make_v01_model,
    make_v02_model,
)

from thermal_network import Model, net_heat, solve_steady  # noqa: E402

VALIDATION = ROOT / "VALIDATION.md"

Result = tuple[str, float, float, str]  # obtained, error [K], error [%], extra


def v01() -> Result:
    m = make_v01_model()
    T = solve_steady(m)
    return f"T1 = {T[0]:.6f} K, T2 = {T[1]:.6f} K", *_errors(m, T, expected_v01()), ""


def v02() -> Result:
    m = make_v02_model()
    T = solve_steady(m)
    return f"T = {T[0]:.6f} K", *_errors(m, T, expected_v02()), ""


def v03() -> Result:
    error, percent, balance = 0.0, 0.0, 0.0
    for guess in (None, 50.0, 1000.0):
        m = make_mixed_model()
        T = solve_steady(m, T_guess=None if guess is None else np.full(m.n_nodes, guess))
        e, p = _errors(m, T, expected_mixed())
        error, percent = max(error, e), max(percent, p)
        balance = max(balance, _energy_balance_error(m, T))
    obtained = f"{T[0]:.6f} K / {T[1]:.6f} K"
    return obtained, error, percent, f"; energy balance {balance:.1e} (rel.)"


def _errors(m: Model, T: NDArray[np.float64], expected: NDArray[np.float64]) -> tuple[float, float]:
    """Largest absolute error [K] and largest error relative to the expected
    rise above the boundary [%], over the diffusion nodes."""
    boundary = m.boundary_mask()
    T_b = np.unique(m.initial_temperatures()[boundary])
    if T_b.size != 1:
        raise ValueError("relative error needs a single boundary temperature")
    free = ~boundary
    error = np.abs(T[free] - expected[free])
    rise = expected[free] - T_b[0]
    return float(error.max()), float(100.0 * (error / rise).max())


def _energy_balance_error(m: Model, T: NDArray[np.float64]) -> float:
    """|heat absorbed by the boundaries - total load|, relative to the heat
    that flows: the larger of the total |load| and the total |boundary heat|.
    Dividing by the total load alone fails when loads cancel (sum q = 0)."""
    Q = net_heat(m, T)
    q = m.loads()
    Q_b = Q[m.boundary_mask()]
    scale = max(np.abs(q).sum(), np.abs(Q_b).sum())
    if scale == 0.0:
        return 0.0  # no heat flows at all
    return float(abs(Q_b.sum() - q.sum()) / scale)


CASES: dict[str, Callable[[], Result]] = {
    "V-01": v01,
    "V-02": v02,
    "V-03": v03,
}


def main() -> None:
    lines = VALIDATION.read_text(encoding="utf-8").splitlines(keepends=True)
    for case_id, run in CASES.items():
        prefix = f"| {case_id} |"
        rows = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(rows) != 1:
            raise SystemExit(f"expected one row for {case_id} in VALIDATION.md, found {len(rows)}")
        i = rows[0]
        # Cells: "", ID, Case, Feature, Expected, Tolerance, Obtained, Error, Status, ""
        cells = lines[i].rstrip("\n").split("|")
        # Only plain kelvin tolerances ("1e-6 K") for now; the transient rows
        # ("0.05 K (dt = 1 s)", "±0.1") will need their own parsing.
        tolerance = float(cells[5].strip().removesuffix("K").strip())

        obtained, error, percent, extra = run()
        status = "pass" if error <= tolerance else "FAIL"
        error_text = f"{error:.1e} K ({percent:.1e} %){extra}"
        cells[6:9] = [f" {obtained} ", f" {error_text} ", f" {status} "]
        lines[i] = "|".join(cells) + "\n"
        print(f"{case_id}: {obtained}, error {error_text} -> {status}")

    VALIDATION.write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
