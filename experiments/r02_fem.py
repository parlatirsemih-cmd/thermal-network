"""Standalone scikit-fem plate calculation (D-033). No thermal_network imports.

Run with python experiments/r02_fem.py --out PATH.csv after installing the fem extra.
The synthetic reference is a computation, not a sensor measurement.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import r02_case as c
from scipy.sparse.linalg import factorized
from skfem import Basis, ElementTriP1, FacetBasis, LinearForm, MeshTri, asm
from skfem.models.poisson import laplace, mass, unit_load

SIGMA = 5.6703744191844314e-8  # W / (m² K⁴), SI


@LinearForm
def emission(v, w):
    # Temperature unknown is the rise over the common bath.
    return ((c.BATH + w.rise) ** 4 - c.BATH**4) * v


def fem(n=16, rate=4, *, contact=c.CONTACT, eps=c.EMISSIVITY, power_W=None):
    """Consistent-mass triangular P1 FEM, trapezoidal rule, nonlinear radiation."""
    c.validate(n, rate, contact, eps)
    power = c.heater_profile(power_W)
    energy = float(power.sum())
    mesh = MeshTri.init_tensor(
        np.linspace(0, c.LENGTH, 6 * n + 1), np.linspace(0, c.WIDTH, 4 * n + 1)
    )
    element = ElementTriP1()
    basis = Basis(mesh, element, intorder=5)  # includes the degree-five radiation integrand
    edge = FacetBasis(mesh, element, facets=mesh.facets_satisfying(lambda x: x[0] == 0.0))
    M = (c.RHO * c.CP * c.THICKNESS) * asm(mass, basis)
    H = (contact / c.WIDTH) * asm(mass, edge)
    A = c.K * c.THICKNESS * asm(laplace, basis) + H

    def average(rect):
        x0, x1, y0, y1 = rect
        cells = mesh.elements_satisfying(
            lambda x: (x[0] > x0) & (x[0] < x1) & (x[1] > y0) & (x[1] < y1)
        )
        weights = asm(unit_load, basis.with_elements(cells))
        area = (x1 - x0) * (y1 - y0)
        if not np.isclose(weights.sum(), area, rtol=1e-12, atol=0.0):
            raise RuntimeError("patch must follow element boundaries")
        return weights / area

    sensors = np.vstack([average(box) for box in c.PATCHES.values()])
    heater = average(c.HEATER)
    # The pulse edges lie exactly on time boundaries. On each step use
    # the constant source inside the interval, including the last hot step.
    dt = 1.0 / rate
    solve = factorized((M / dt + 0.5 * A).tocsc())
    previous = M / dt - 0.5 * A
    u = np.zeros(basis.N)
    radiated = np.zeros_like(u)
    out = np.full((c.END + 1, len(sensors)), c.BATH)
    mount = rad = worst = supplied = 0.0
    for step in range(1, c.END * rate + 1):
        rhs = previous @ u - 0.5 * radiated
        watts = power[(step - 1) // rate]
        rhs += watts * heater
        guess = radiated
        for _ in range(20):
            new = solve(rhs - 0.5 * guess)
            flux = eps * SIGMA * asm(emission, basis, rise=new)
            # Check the residual in W after evaluating the new T^4.
            if np.linalg.norm(flux - guess, ord=1) < 1e-10:
                break
            guess = flux
        else:
            raise RuntimeError(f"radiation iteration failed at step {step}")
        mount += dt * 0.5 * float((H @ (u + new)).sum())
        rad += dt * 0.5 * float((radiated + flux).sum())
        u, radiated = new, flux
        stored = float((M @ u).sum())
        supplied += watts * dt
        worst = max(worst, abs(supplied - stored - mount - rad))
        if step % rate == 0:
            out[step // rate] += sensors @ u
    return c.History(out, stored, mount, rad, worst / energy, energy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    history = fem()
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        np.savetxt(
            stream,
            np.column_stack((np.arange(c.END + 1), history.temperature)),
            fmt=["%d"] + ["%.9f"] * len(c.PATCHES),
            delimiter=",",
            header=c.HEADER,
            comments="",
        )
    print(f"Synthetic FEM history saved to {args.out}, balance {history.balance:.3g}")
