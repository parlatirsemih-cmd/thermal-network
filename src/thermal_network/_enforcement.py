"""Non-negative projection of flat-surface Monte Carlo view factors (D-028).

Frangi (2025), section 3.5.5 and Appendix A, adapted to one unknown per
unordered pair. Space is a sink with one unknown per observed opening.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

_TOL = 1e-11  # dimensionless, checked separately on every row


def _project(
    B: NDArray[np.float64], a: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Closest x to target with B x = a and x >= 0."""
    # The minimum-norm correction gives the equality-constrained optimum.
    # A closed bipartite graph can have redundant balance equations.
    delta, _, rank, _ = np.linalg.lstsq(B, a - B @ target, rcond=None)
    x = target + delta
    error = (
        "cannot balance the observed view factors: check the surface areas, "
        "openings and visibility, or trace more rays"
    )
    if np.any(np.abs(B @ x - a) > _TOL * a):
        raise ValueError(error)
    if np.all(x >= 0.0):
        return x

    # Clipping a negative edge alone breaks both incident balances. Re-solve
    # the convex problem with bounds. SLSQP needs independent equalities.
    if rank < len(a):
        u = np.linalg.svd(B, full_matrices=False)[0][:, :rank]
        B, a = u.T @ B, u.T @ a

    def objective(z: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        d = z - target
        return 0.5 * float(d @ d), d

    result = minimize(
        objective,
        np.maximum(x, 0.0),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, None)] * x.size,
        constraints={"type": "eq", "fun": lambda z: B @ z - a, "jac": lambda z: B},
        options={"ftol": 1e-13, "maxiter": 300},
    )
    if not result.success:
        raise ValueError(f"{error} ({result.message})")
    return np.asarray(result.x, dtype=np.float64)


def enforce(
    areas: NDArray[np.float64], raw: NDArray[np.float64], escape: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Project a checked ray trace. See monte_carlo_view_factors for the public API."""
    # Use the same units for all rows, so rescaling the geometry cannot
    # change the objective or its stopping tolerance.
    a = areas / areas.max()
    # A hit in either direction supports the pair. Avoid adding unsupported
    # links between occluded surfaces, or a space leak to a closed row.
    i, j = np.nonzero(np.triu((raw > 0) | (raw.T > 0), 1))
    space = np.flatnonzero(escape > 0.0)
    m = len(i)
    B = np.zeros((len(a), m + len(space)))
    # The two directional squared errors have weight two about their
    # average. With x_ij = sqrt(2) * A_i F_ij the metric becomes Euclidean.
    root2 = np.sqrt(2.0)
    B[i, np.arange(m)] = B[j, np.arange(m)] = 1.0 / root2
    B[space, m + np.arange(len(space))] = 1.0
    pair = (a[i] * raw[i, j] + a[j] * raw[j, i]) / root2
    target = np.concatenate((pair, a[space] * escape[space]))
    x = _project(B, a, target)

    # Check all original balances, even when some were redundant.
    if not np.all(np.isfinite(x)) or np.any(x < 0) or np.any(np.abs(B @ x - a) > _TOL * a):
        raise ValueError("view-factor projection failed the balance check: trace more rays")
    exchange = np.zeros_like(raw)
    exchange[i, j] = exchange[j, i] = x[:m] / root2
    exchange /= a[:, None]
    return exchange
