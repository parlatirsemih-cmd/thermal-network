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


def single_node_sinusoidal_load(
    t: NDArray[np.float64],
    T0: float,
    T_b: float,
    C: float,
    G: float,
    q0: float,
    q1: float,
    omega: float,
) -> NDArray[np.float64]:
    """V-08. One node, C dT/dt = q0 + q1 sin(omega t) - G (T - T_b).

    T(t) = T_b + q0/G + q1/G / (1 + (omega tau)^2) (sin(omega t) - omega tau cos(omega t))
           + K exp(-t / tau),  tau = C / G,
    with K set by T(0) = T0. The periodic part has amplitude
    (q1/G) / sqrt(1 + (omega tau)^2) and lags the load by arctan(omega tau).
    """
    tau = C / G
    wt = omega * tau
    periodic = q1 / G / (1.0 + wt**2) * (np.sin(omega * t) - wt * np.cos(omega * t))
    K = T0 - T_b - q0 / G + q1 / G * wt / (1.0 + wt**2)
    return T_b + q0 / G + periodic + K * np.exp(-t / tau)


def fin_adiabatic_tip(
    x: NDArray[np.float64], L: float, m: float
) -> tuple[NDArray[np.float64], float]:
    """V-18a. Straight fin, base held at T_b, adiabatic tip, steady state
    (Incropera, Fundamentals of Heat and Mass Transfer, section 3.6.2).

    kA T'' = hP (T - T_inf)  with  T(0) = T_b,  T'(L) = 0  gives

        theta(x) / theta_b = cosh(m (L - x)) / cosh(m L),  m^2 = hP / (kA),
        q_f = sqrt(hP kA) theta_b tanh(m L),

    with theta = T - T_inf. Exact for constant kA and hP: one-dimensional
    conduction along the fin and a linear exchange with T_inf along its length.

    Returns:
        theta / theta_b at the positions x, and tanh(m L) / m, the fin's heat
        rate divided by hP theta_b (so q_f = hP theta_b times this value).
    """
    return np.cosh(m * (L - x)) / np.cosh(m * L), float(np.tanh(m * L) / m)


def slab_sudden_wall_temperature(
    x: NDArray[np.float64], Fo: float, L: float, n_terms: int = 400
) -> NDArray[np.float64]:
    """V-18b. Slab of thickness L, insulated at x = 0, uniform initial
    temperature T0; at t = 0 the face x = L is set to T_w and held there
    (Incropera, section 5.5, the limit Bi -> infinity). Dimensionless

        theta* = (T - T_w) / (T0 - T_w)
               = sum_n 4 (-1)^(n+1) / ((2n - 1) pi) exp(-lambda_n^2 Fo) cos(lambda_n x / L),

    lambda_n = (2n - 1) pi / 2, Fo = alpha t / L^2. Exact for constant
    properties. With 400 terms the truncation error is below 1e-12 for
    Fo >= 0.01.
    """
    n = np.arange(1, n_terms + 1)
    lam = (2 * n - 1) * np.pi / 2.0
    c = 4.0 * (-1.0) ** (n + 1) / ((2 * n - 1) * np.pi)
    terms = c * np.exp(-(lam**2) * Fo) * np.cos(np.outer(x / L, lam))
    return np.asarray(terms.sum(axis=1))
