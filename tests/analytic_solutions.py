"""Closed-form reference solutions for the validation cases (see VALIDATION.md).

Each function documents the assumptions under which the formula is exact.
Numbers used in the tests are round, abstract values, not material data.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from thermal_network import SIGMA


def single_node_conductive_cooling(
    t: NDArray[np.float64], T0: float, T_b: float, C: float, G: float
) -> NDArray[np.float64]:
    """V-04. One node, capacitance C, linked by G to a boundary at T_b, no load.

    C dT/dt = G (T_b - T)  =>  T(t) = T_b + (T0 - T_b) exp(-t / tau),  tau = C / G.
    """
    return T_b + (T0 - T_b) * np.exp(-t * G / C)


def single_node_radiative_cooling(
    t: NDArray[np.float64], T0: float, C: float, R: float
) -> NDArray[np.float64]:
    """V-06. One node radiating to a 0 K sink, no load.

    C dT/dt = -sigma R T^4  =>  T(t) = (T0^-3 + 3 sigma R t / C)^(-1/3).
    Exact only for a sink at exactly 0 K.
    """
    return (T0**-3 + 3.0 * SIGMA * R * t / C) ** (-1.0 / 3.0)


def radiative_equilibrium(q: float, R: float, T_sink: float) -> float:
    """V-02. One node with load q radiating to a sink at T_sink, steady state.

    q = sigma R (T^4 - T_sink^4)  =>  T = (q / (sigma R) + T_sink^4)^(1/4).
    """
    return float((q / (SIGMA * R) + T_sink**4) ** 0.25)


def linear_network_transient(
    t: NDArray[np.float64],
    C: NDArray[np.float64],
    K: NDArray[np.float64],
    b: NDArray[np.float64],
    T0: NDArray[np.float64],
) -> NDArray[np.float64]:
    """V-05. Exact solution of a linear network  C dT/dt = -K T + b.

    With A = -C^-1 K, the solution is T(t) = T_ss + expm(A t) (T0 - T_ss),
    where K T_ss = b. Valid for conduction-only networks with constant loads
    and boundary temperatures folded into b.

    Returns:
        Array of shape (len(t), n) for the diffusion nodes only.
    """
    A = -K / C[:, None]
    T_ss = np.linalg.solve(K, b)
    return np.array([T_ss + expm(A * ti) @ (T0 - T_ss) for ti in t])
