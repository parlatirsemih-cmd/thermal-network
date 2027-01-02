"""Test networks, defined once and shared by the tests and scripts/update_validation.py.

Each validation case of VALIDATION.md (V-01..V-09) has a model builder and an
``expected_*`` function next to it, and the transient cases also their run
parameters (end time, time step), so that a case lives in exactly one place.
Closed-form formulas are in ``analytic_solutions.py``. The remaining networks
are for unit tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from analytic_solutions import (
    fin_adiabatic_tip,
    linear_network_transient,
    radiative_equilibrium,
    single_node_conductive_cooling,
    single_node_radiative_cooling,
    single_node_sinusoidal_load,
    slab_sudden_wall_temperature,
)
from numpy.typing import NDArray
from scipy.optimize import brentq

from thermal_network import (
    SIGMA,
    Assessment,
    LoadTable,
    MissionCase,
    MissionMode,
    MissionResult,
    Model,
    Requirement,
    assess,
    net_heat,
    periodic_error,
    solve_mission,
    solve_periodic,
    solve_steady,
    solve_transient,
)
from thermal_network.view_factors import Rectangle

T_SPACE = 3.0  # K, deep-space sink used by the radiative cases

# --- V-01: linear chain -----------------------------------------------------

V01_Q, V01_G12, V01_G23, V01_T_B = 10.0, 0.5, 2.0, 293.15


def make_v01_model() -> Model:
    """V-01. n1 (load q) -G12- n2 -G23- boundary n3."""
    m = Model()
    m.add_node("n1", capacitance=1.0, T0=300.0, q=V01_Q)
    m.add_node("n2", capacitance=1.0, T0=300.0)
    m.add_boundary("n3", T=V01_T_B)
    m.add_conductor("n1", "n2", V01_G12)
    m.add_conductor("n2", "n3", V01_G23)
    return m


def expected_v01() -> NDArray[np.float64]:
    """Series resistances: the full load q passes through both conductors."""
    T2 = V01_T_B + V01_Q / V01_G23
    return np.array([T2 + V01_Q / V01_G12, T2, V01_T_B])


# --- V-02: radiative equilibrium --------------------------------------------

V02_Q, V02_R = 10.0, 0.01


def make_v02_model() -> Model:
    """V-02. One node with load q radiating to deep space."""
    m = Model()
    m.add_node("n", capacitance=1.0, T0=300.0, q=V02_Q)
    m.add_boundary("space", T=T_SPACE)
    m.add_radiative_link("n", "space", V02_R)
    return m


def expected_v02() -> NDArray[np.float64]:
    return np.array([radiative_equilibrium(V02_Q, V02_R, T_SPACE), T_SPACE])


# --- V-03: conduction and radiation in series --------------------------------

V03_Q, V03_G, V03_R = 10.0, 1.0, 0.01


def make_mixed_model(T0: float = 300.0, capacitance: float = 1.0) -> Model:
    """V-03 (and, with capacitance, V-07). heater (load q) -G- radiator -R- space.

    ``capacitance`` [J/K] of both diffusion nodes only matters for transients.
    """
    m = Model()
    m.add_node("heater", capacitance=capacitance, T0=T0, q=V03_Q)
    m.add_node("radiator", capacitance=capacitance, T0=T0)
    m.add_boundary("space", T=T_SPACE)
    m.add_conductor("heater", "radiator", G=V03_G)
    m.add_radiative_link("radiator", "space", R=V03_R)
    return m


def expected_mixed() -> NDArray[np.float64]:
    """The full load q passes through both links in series."""
    T_rad = radiative_equilibrium(V03_Q, V03_R, T_SPACE)
    return np.array([T_rad + V03_Q / V03_G, T_rad, T_SPACE])


# --- V-04: single node, conductive cooling ----------------------------------

V04_C, V04_G, V04_T0, V04_T_B = 1000.0, 1.0, 373.15, 273.15  # tau = C / G = 1000 s
V04_T_END, V04_DT = 5000.0, 1.0
V04B_T_END, V04B_DTS = 2000.0, (20.0, 10.0, 5.0)  # observed order of accuracy


def make_v04_model() -> Model:
    """V-04. One node cooling through G to a boundary at T_b."""
    m = Model()
    m.add_node("n", capacitance=V04_C, T0=V04_T0)
    m.add_boundary("b", T=V04_T_B)
    m.add_conductor("n", "b", G=V04_G)
    return m


def expected_v04(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Temperature of the diffusion node at times t."""
    return single_node_conductive_cooling(t, V04_T0, V04_T_B, C=V04_C, G=V04_G)


# --- V-05: two diffusion nodes, linear --------------------------------------

V05_C1, V05_C2, V05_G12, V05_G2B, V05_Q1, V05_T_B = 500.0, 1500.0, 2.0, 1.0, 20.0, 293.15
V05_T_END, V05_DT = 10_000.0, 1.0


def make_v05_model() -> Model:
    """V-05. n1 (load q1) -G12- n2 -G2b- boundary, all starting at T_b.

    Time constants ~2.1e3 s and ~1.8e2 s.
    """
    m = Model()
    m.add_node("n1", capacitance=V05_C1, T0=V05_T_B, q=V05_Q1)
    m.add_node("n2", capacitance=V05_C2, T0=V05_T_B)
    m.add_boundary("b", T=V05_T_B)
    m.add_conductor("n1", "n2", V05_G12)
    m.add_conductor("n2", "b", V05_G2B)
    return m


def expected_v05(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Temperatures of n1 and n2 at times t, shape (len(t), 2)."""
    K = np.array([[V05_G12, -V05_G12], [-V05_G12, V05_G12 + V05_G2B]])
    b = np.array([V05_Q1, V05_G2B * V05_T_B])
    T0 = np.array([V05_T_B, V05_T_B])
    return linear_network_transient(t, np.array([V05_C1, V05_C2]), K, b, T0)


# --- V-06: single node, radiative cooling to 0 K ----------------------------

V06_C, V06_R, V06_T0 = 1000.0, 0.01, 400.0  # linearised tau ~ 6.9e3 s at T0
V06_T_END, V06_DT = 20_000.0, 1.0


def make_v06_model() -> Model:
    """V-06. One node radiating to a sink at exactly 0 K."""
    m = Model()
    m.add_node("n", capacitance=V06_C, T0=V06_T0)
    m.add_boundary("space", T=0.0)
    m.add_radiative_link("n", "space", V06_R)
    return m


def expected_v06(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Temperature of the diffusion node at times t."""
    return single_node_radiative_cooling(t, V06_T0, V06_C, V06_R)


# --- V-07: V-03 network, long transient -------------------------------------

V07_T0, V07_C = 293.15, 50.0
V07_T_END, V07_DT = 20_000.0, 10.0  # ~20 times the slowest mode (~0.9e3 s)


def make_v07_model() -> Model:
    """V-07. The V-03 network with capacitance, starting at room temperature;
    after a long run it must reach ``expected_mixed()``."""
    return make_mixed_model(T0=V07_T0, capacitance=V07_C)


# --- V-08: single node, sinusoidal time-dependent load ----------------------

V08_C, V08_G, V08_T_B, V08_Q0, V08_Q1 = 1000.0, 1.0, 250.0, 5.0, 10.0  # tau = 1000 s
V08_T0 = 270.0  # away from the periodic state, so the initial transient matters
V08_PERIOD = 5400.0  # a 90 min orbit
V08_OMEGA = 2.0 * np.pi / V08_PERIOD
V08_T_END, V08_DT = 5 * V08_PERIOD, 10.0


def make_v08_model() -> Model:
    """V-08. One node with a constant load q0, linked by G to a boundary; the
    sinusoidal part of the load comes from ``make_v08_loads``."""
    m = Model()
    m.add_node("n", capacitance=V08_C, T0=V08_T0, q=V08_Q0)
    m.add_boundary("b", T=V08_T_B)
    m.add_conductor("n", "b", G=V08_G)
    return m


def make_v08_loads() -> LoadTable:
    """q1 sin(omega t), sampled at the time steps of the run and linear in
    between (the table a user would build from an orbit calculation)."""
    t = np.linspace(0.0, V08_T_END, round(V08_T_END / V08_DT) + 1)
    return LoadTable(t, {"n": V08_Q1 * np.sin(V08_OMEGA * t)})


def expected_v08(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact solution of the continuous problem with the sinusoidal load."""
    return single_node_sinusoidal_load(t, V08_T0, V08_T_B, V08_C, V08_G, V08_Q0, V08_Q1, V08_OMEGA)


def backward_euler_v08(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact solution of the *discrete* problem the solver should solve.

    Backward Euler with the step average of the tabulated load. The table is
    linear between samples at the step times, so the step average of the
    sinusoid is (sin(w t_n) + sin(w t_n+1)) / 2 = Im[e^(i w t_n+1) F] with
    F = cos(w h / 2) e^(-i w h / 2). The discrete response is then
    T_n = T_p(t_n) + (T(0) - T_p(0)) g^n, with g = 1 / (1 + h / tau) and the
    periodic part T_p from the discrete transfer function.
    """
    h, tau = V08_DT, V08_C / V08_G
    z = np.exp(-1j * V08_OMEGA * h)
    F = np.cos(V08_OMEGA * h / 2) * np.exp(-1j * V08_OMEGA * h / 2)
    H_discrete = F / (V08_G + V08_C * (1.0 - z) / h)
    mean = V08_T_B + V08_Q0 / V08_G
    periodic = mean + V08_Q1 * np.imag(H_discrete * np.exp(1j * V08_OMEGA * t))
    n = np.round(t / h)
    return periodic + (V08_T0 - periodic[0]) * (1.0 / (1.0 + h / tau)) ** n


def v08_error_bound() -> float:
    """Bound for |solver - exact| [K] (D-013).

    error(t) = dP(t) - dP(0) g^n + K (g^n - e^(-t/tau)), where dP is the
    difference of the discrete and continuous periodic parts,
    |dP| <= q1 |H_discrete - H|, and the last term is backward Euler's error
    on a decaying exponential, at most (h / tau) / (2e) |K|. Hence
    |error| <= 2 q1 |H_discrete - H| + (h / tau) / (2e) |K|.
    """
    h, tau = V08_DT, V08_C / V08_G
    z = np.exp(-1j * V08_OMEGA * h)
    F = np.cos(V08_OMEGA * h / 2) * np.exp(-1j * V08_OMEGA * h / 2)
    H = 1.0 / (V08_G + 1j * V08_OMEGA * V08_C)
    H_discrete = F / (V08_G + V08_C * (1.0 - z) / h)
    wt = V08_OMEGA * tau
    K = V08_T0 - V08_T_B - V08_Q0 / V08_G + V08_Q1 / V08_G * wt / (1.0 + wt**2)
    periodic = V08_Q1 * abs(H_discrete - H)
    transient = h / tau / (2.0 * np.e) * abs(K)
    return float(2.0 * periodic + transient)


# --- V-09: eclipse fraction of a circular orbit -----------------------------

V09_ALTITUDES = (400e3, 800e3)  # m
V09_BETAS = (0.0, 30.0, 50.0, 60.0)  # deg; 800 km has an eclipse up to ~62 deg
V09_SAMPLES = 2_000_000  # samples per orbit for the direct cylinder test
V09_TOL = 2.0 / V09_SAMPLES  # one sample at entry and one at exit


# --- V-10: view factor from a flat surface to the Earth ---------------------

V10_ALTITUDES = (400e3, 800e3)  # m
# deg from nadir: full view, both sides of the edge of full view (~19-28 deg),
# partial view, and close to the horizon (~159 and ~152 deg)
V10_GAMMAS = (0.0, 15.0, 18.0, 22.0, 30.0, 60.0, 90.0, 120.0, 150.0, 155.0)
V10_TOL = 1e-6  # absolute, on F_E

# --- V-11: orbit-average direct solar load from the load table --------------

# Arbitrary test values, not environment data (D-015: environment values are
# always given explicitly, with a source).
V11_SOLAR, V11_IR, V11_ALBEDO = 1000.0, 200.0, 0.3  # W/m^2, W/m^2, -
V11_ALTITUDE = 400e3  # m
V11_BETAS = (0.0, 30.0)  # deg
V11_TOL = 2e-4  # relative; piecewise-linear error of a cosine at 30 s ~ (w dt)^2 / 12


def expected_v11(normal: tuple[float, float, float], beta_deg: float, half_angle: float) -> float:
    """Orbit average of max(0, n . s) times the sunlit flag, for three normals.

    With the local frame of D-015, n . s = cos(beta) * (n_x (-sin u) + n_z cos u)
    for normals in the ram-zenith plane:
    - zenith (0, 0, 1): lit for |u| < 90 deg, always outside the eclipse
      (centred at u = 180 deg), average cos(beta) / pi;
    - ram (1, 0, 0) and wake (-1, 0, 0): lit for half an orbit, one end of which
      falls in the eclipse of half-angle a, average cos(beta) (1 + cos a) / (2 pi).
    """
    cb = np.cos(np.radians(beta_deg))
    if normal == (0.0, 0.0, 1.0):
        return float(cb / np.pi)
    if normal in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)):
        return float(cb * (1.0 + np.cos(half_angle)) / (2.0 * np.pi))
    raise ValueError(f"no closed form for normal {normal}")


V11_NORMALS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 1.0),  # zenith
    (1.0, 0.0, 0.0),  # ram
    (-1.0, 0.0, 0.0),  # wake
)

# --- V-12: exact albedo factor on the product grid --------------------------

V12_ALTITUDES = (400e3, 800e3)  # m
V12_THETA_SS = (0.0, 60.0, 90.0, 100.0)  # deg, Sun angle from the zenith
V12_SUN_AZIMUTHS = (0.0, 180.0)  # deg from ram towards the orbit normal
V12_NORMALS: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, -1.0),  # nadir
    (1.0, 0.0, 0.0),  # ram
    (0.0, 1.0, 0.0),  # orbit normal
    (0.6427876096865393, 0.0, -0.766044443118978),  # 40 deg from nadir towards ram
)
V12_TOL = 2.5e-5  # absolute, on F_a; reference grid 1200 x 2400


def v12_sun(theta_ss_deg: float, azimuth_deg: float) -> NDArray[np.float64]:
    """Sun direction in the local frame (ram, orbit normal, zenith)."""
    th, az = np.radians(theta_ss_deg), np.radians(azimuth_deg)
    return np.array([np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)])


# --- V-13: SZA albedo correction, orbit averages ----------------------------

# NASA/TM-2001-211221, Table 4.2.1-1: orbital-average albedo correction <c> by
# beta angle [deg]. Defined as the max(0, cos theta_ss)-weighted orbit average
# of c(theta_ss) (STEM user's guide, NASA/TM-2001-211222, eq. 2.21).
V13_TABLE = {
    0.0: 0.04,
    10.0: 0.04,
    20.0: 0.05,
    30.0: 0.06,
    40.0: 0.07,
    50.0: 0.09,
    60.0: 0.12,
    70.0: 0.16,
    80.0: 0.22,
    90.0: 0.31,
}
V13_TOL = 0.005  # the table has two decimals


def orbit_average_sza_correction(beta_deg: float, n: int = 200_001) -> float:
    """<c> = int c(theta) cos(theta) du / int cos(theta) du over the sunlit
    half, cos(theta) = cos(beta) cos(u). At beta = 90 deg, theta = 90 deg."""
    from thermal_network.environment import sza_albedo_correction

    if beta_deg >= 90.0:
        return float(sza_albedo_correction(90.0)[0])
    u = np.linspace(-np.pi / 2, np.pi / 2, n)
    cos_theta = np.cos(np.radians(beta_deg)) * np.cos(u)
    c = sza_albedo_correction(np.degrees(np.arccos(cos_theta)))
    return float(np.sum(c * cos_theta) / np.sum(cos_theta))


# --- R-01a: Rickman's unit box against TSS Monte Carlo ----------------------

# S. L. Rickman (NASA JSC), "A Simplified, Closed-Form Method for Screening
# Spacecraft Orbital Heating Variations", TFAWS paper, Table 1 and p. 10.
# A 1 ft x 1 ft x 1 ft box, alpha = epsilon = 1 on all six faces, nadir
# pointing, circular orbit at 220 nmi. The loads are linear in the fluxes and
# each face has an area of 1 ft^2, so with the fluxes in Btu/(hr ft^2) and
# areas of 1 the orbit-average heating comes out directly in Btu/hr.
# The paper does not give the Earth radius; WGS 84 is used.
R01A_SOLAR, R01A_ALBEDO, R01A_IR = 443.7, 0.3, 77.0  # Btu/(hr ft^2), -, Btu/(hr ft^2)
R01A_ALTITUDE = 220 * 1852.0  # m (220 nautical miles)
# beta [deg] -> (closed-form solution, detailed TSS solution) [Btu/hr]. The
# table also lists -beta with the same values (the box is symmetric).
R01A_TABLE = {
    0.0: (581.7, 581.9),
    20.0: (653.9, 654.2),
    40.0: (682.8, 682.6),
    60.0: (691.9, 692.3),
    70.0: (784.2, 786.5),
    71.0: (787.9, 788.6),
    80.0: (706.4, 707.8),
    90.0: (600.1, 607.4),
}
R01A_TOL_PERCENT = 1.0  # TSS: 10 000 rays per surface and component, ~0.5 % noise
R01A_CLOSED_FORM_TOL = 0.15  # Btu/hr; the table has one decimal


def r01a_box_heating(beta_deg: float, albedo: str = "exact") -> float:
    """Orbit-average absorbed heating of Rickman's box [Btu/hr]."""
    from thermal_network import CircularOrbit, Environment, Surface, orbital_loads

    faces = ((0, 0, 1), (0, 0, -1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))
    box = [Surface("box", 1.0, 1.0, 1.0, tuple(float(c) for c in f)) for f in faces]
    env = Environment(R01A_SOLAR, R01A_IR, R01A_ALBEDO, source_altitude=0.0)
    orbit = CircularOrbit(altitude=R01A_ALTITUDE, beta_deg=beta_deg)
    table = orbital_loads(orbit, box, env, orbit.period, albedo=albedo)  # type: ignore[arg-type]
    return float(table.mean(0.0, orbit.period)[0])


# --- R-01b: Bannister, NASA TN D-2750, Figure 18 ----------------------------

# T. C. Bannister, "Radiation Geometry Factor Between the Earth and a
# Satellite", NASA TN D-2750, 1965, Figure 18: albedo factor of one side of a
# flat plate tilted gamma = 30 deg from nadir, versus altitude. Solid curves:
# numerical integration; dashed:
# F_E and F_E cos 60 deg. The integrated curves are Convair's (Ballinger and
# Christensen 1961), reproduced by Bannister. theta_s is the Sun angle from the local zenith (our
# theta_ss), phi_c the azimuth of the plate tilt from the Sun's azimuth
# (0 = tilted towards the Sun). Read from a 300 dpi scan of the page,
# calibrated on the grid lines and corrected for a 0.4 deg skew
# (experiments/bannister_fig18.py prints the raw readings).
# Rows: (theta_s [deg], phi_c [deg], altitude [km], value). phi_c is None for
# theta_s = 0 (all phi_c give the same curve).
R01B_GAMMA = 30.0  # deg
R01B_SOLID: tuple[tuple[float, float | None, float, float], ...] = (
    (0.0, None, 728, 0.698), (0.0, None, 1242, 0.599), (0.0, None, 1770, 0.521),
    (0.0, None, 2285, 0.455), (0.0, None, 2814, 0.398), (0.0, None, 3329, 0.351),
    (0.0, None, 3510, 0.338),
    (60.0, 0.0, 723, 0.367), (60.0, 0.0, 1238, 0.323), (60.0, 0.0, 1767, 0.285),
    (60.0, 0.0, 2282, 0.250), (60.0, 0.0, 2811, 0.217), (60.0, 0.0, 3326, 0.186),
    (60.0, 0.0, 3507, 0.176),
    (60.0, 90.0, 722, 0.344), (60.0, 90.0, 1237, 0.296), (60.0, 90.0, 1766, 0.258),
    (60.0, 90.0, 2281, 0.227), (60.0, 90.0, 2811, 0.200), (60.0, 90.0, 3326, 0.175),
    (60.0, 90.0, 3507, 0.167),
    (60.0, 180.0, 722, 0.327), (60.0, 180.0, 1237, 0.275), (60.0, 180.0, 1766, 0.236),
    (60.0, 180.0, 2281, 0.204), (60.0, 180.0, 2810, 0.179), (60.0, 180.0, 3326, 0.157),
    (60.0, 180.0, 3507, 0.149),
    (90.0, 0.0, 1233, 0.052), (90.0, 0.0, 1763, 0.058), (90.0, 0.0, 2279, 0.057),
    (90.0, 0.0, 2808, 0.055), (90.0, 0.0, 3324, 0.049), (90.0, 0.0, 3505, 0.048),
    (90.0, 90.0, 1233, 0.036), (90.0, 90.0, 1763, 0.042), (90.0, 90.0, 2278, 0.041),
    (90.0, 90.0, 2808, 0.040), (90.0, 90.0, 3324, 0.038), (90.0, 90.0, 3505, 0.038),
    (90.0, 180.0, 1233, 0.022), (90.0, 180.0, 1762, 0.028), (90.0, 180.0, 2278, 0.029),
    (90.0, 180.0, 2808, 0.029), (90.0, 180.0, 3324, 0.026), (90.0, 180.0, 3505, 0.026),
)  # fmt: skip
# Dashed "F for IR" readings. Their exact value is known (closed form, V-10).
# The reading error itself is about 0.001 (two independent readings of the
# figure agree to that), but the dashed curve lies systematically above the
# closed form, by +0.007 at 1242 km to +0.013 at 3510 km; changing the Earth
# radius moves it by only 0.0003. Bannister drew the dashed curves from an
# assumption, probably with his polynomial fit, whose error he gives as
# +-2 % of F_max (0.013-0.016 here). That is the uncertainty of the source.
R01B_DASHED_IR: tuple[tuple[float, float], ...] = (
    (1242, 0.614),
    (1771, 0.539),
    (2285, 0.478),
    (3329, 0.386),
    (3510, 0.373),
)
R01B_TOL = 0.015  # absolute; source uncertainty, see the dashed F_E curve above


def r01b_albedo_factor(theta_s: float, phi_c: float | None, altitude_km: float) -> float:
    """Exact albedo factor of one side of Bannister's tilted plate."""
    from thermal_network import albedo_view_factor
    from thermal_network.orbit import EARTH_RADIUS

    g, t = np.radians(R01B_GAMMA), np.radians(theta_s)
    p = np.radians(phi_c or 0.0)
    sun = np.array([np.sin(t), 0.0, np.cos(t)])
    normal = np.array([np.sin(g) * np.cos(p), np.sin(g) * np.sin(p), -np.cos(g)])
    H = (EARTH_RADIUS + altitude_km * 1e3) / EARTH_RADIUS
    return float(albedo_view_factor(sun, normal, H)[0, 0])


# --- V-14: grey-body exchange between concentric spheres --------------------

# Inner sphere (heater) inside an outer sphere held at T_out. Closed form
# (Incropera, two-surface enclosure; F_12 = 1):
#   q = sigma A_1 (T_1^4 - T_2^4) / (1/eps_1 + (A_1/A_2)(1/eps_2 - 1))
V14_R1, V14_R2 = 0.05, 0.10  # m
V14_EPS1, V14_EPS2 = 0.8, 0.3
V14_Q = 20.0  # W
V14_T_OUT = 250.0  # K
V14_TOL = 1e-6  # K


def expected_v14() -> float:
    """Inner sphere temperature [K]."""
    A1, A2 = 4 * np.pi * V14_R1**2, 4 * np.pi * V14_R2**2
    denom = 1 / V14_EPS1 + (A1 / A2) * (1 / V14_EPS2 - 1)
    return float((V14_Q * denom / (SIGMA * A1) + V14_T_OUT**4) ** 0.25)


def make_v14_model() -> Model:
    from thermal_network import grey_body_R

    A1, A2 = 4 * np.pi * V14_R1**2, 4 * np.pi * V14_R2**2
    m = Model()
    m.add_node("inner", capacitance=100.0, T0=300.0, q=V14_Q)
    m.add_boundary("outer", T=V14_T_OUT)
    m.add_radiative_link("inner", "outer", R=grey_body_R(V14_EPS1, A1, V14_EPS2, A2, 1.0))
    return m


# --- V-15: view factors between rectangles ----------------------------------

# Closed forms (thermal_network.view_factors) against Lambert's contour formula
# integrated over the emitting rectangle (tests/view_factor_reference.py), and
# the 6 x 6 matrices of closed boxes against summation and reciprocity.
V15_PARALLEL = [  # (a, b, c): a x b rectangles at distance c [m]
    (1.0, 1.0, 1.0),
    (0.1, 0.34, 0.1),
    (0.1, 0.1, 0.34),
    (2.0, 0.5, 0.3),
    (0.05, 3.0, 1.0),
]
V15_PERPENDICULAR = [  # (common edge, own side, other side) [m]
    (1.0, 1.0, 1.0),
    (0.34, 0.1, 0.1),
    (0.1, 0.34, 0.1),
    (0.1, 0.1, 0.34),
    (1.0, 3.0, 0.2),
    (1.0, 0.2, 3.0),
    (0.2, 1.0, 1.0),
]
V15_BOXES = [(1.0, 1.0, 1.0), (0.1, 0.1, 0.34), (0.2, 0.5, 1.3), (3.0, 0.1, 0.7)]  # m
V15_TOL = 1e-7  # absolute; the reference's own error is below 3e-8 (64 x 64 Gauss)


def box_areas(lx: float, ly: float, lz: float) -> NDArray[np.float64]:
    """Face areas in the order of BOX_FACES."""
    return np.array([ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly])


# --- V-16: radiosity exchange factors ---------------------------------------

# (a) Concentric spheres (V-14 geometry): two-surface closed form (grey_body_R),
#     with the outer sphere seeing itself.
# (b) Box with two grey end plates and four reradiating walls (eps = 0) lumped
#     into one surface: Incropera's three-surface network with a reradiating
#     surface,
#       q_12 = sigma (T1^4 - T2^4) / [(1 - e1)/(e1 A1)
#              + 1/(A1 F12 + 1/(1/(A1 F1R) + 1/(A2 F2R))) + (1 - e2)/(e2 A2)].
# (c) The 3U box with the +z end open to space and mixed emissivities: net
#     heats from the links against a direct solution of the radiosity
#     equations at given temperatures.
V16B_DIMS = (0.3, 0.5, 0.2)  # plate a x b, gap c [m]
V16B_EPS = (0.7, 0.4)
V16C_DIMS = (0.1, 0.1, 0.34)  # m
V16C_FACES = (0, 1, 2, 3, 5)  # +x, -x, +y, -y, -z of BOX_FACES; +z is the open end
V16C_EPS = (0.86, 0.86, 0.86, 0.05, 1.0)  # for those five faces
V16C_T = (290.0, 300.0, 310.0, 280.0, 330.0)  # K, for those five faces
V16C_T_SPACE = 3.0  # K
V16_TOL = 1e-12  # relative


def v16b_inputs() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Areas, emissivities and F of the plate-plate-walls enclosure."""
    from thermal_network import parallel_rectangles

    a, b, c = V16B_DIMS
    A1 = a * b
    F12 = parallel_rectangles(a, b, c)
    AR = 2.0 * (a + b) * c
    FR1 = A1 * (1.0 - F12) / AR
    F = np.array([[0.0, F12, 1.0 - F12], [F12, 0.0, 1.0 - F12], [FR1, FR1, 1.0 - 2.0 * FR1]])
    return np.array([A1, A1, AR]), np.array([*V16B_EPS, 0.0]), F


def expected_v16b() -> float:
    """R between the two plates from the three-surface network [m^2]."""
    A, eps, F = v16b_inputs()
    e1, e2 = eps[0], eps[1]
    A1F12, A1F1R, A2F2R = A[0] * F[0, 1], A[0] * F[0, 2], A[1] * F[1, 2]
    space = 1.0 / (A1F12 + 1.0 / (1.0 / A1F1R + 1.0 / A2F2R))
    return float(1.0 / ((1.0 - e1) / (e1 * A[0]) + space + (1.0 - e2) / (e2 * A[1])))


def v16c_inputs() -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Areas, emissivities and F of the 3U box without its +z face (5 surfaces)."""
    from thermal_network import box_view_factors

    keep = list(V16C_FACES)
    F = box_view_factors(*V16C_DIMS)[np.ix_(keep, keep)]
    return box_areas(*V16C_DIMS)[keep], np.array(V16C_EPS), F


def radiosity_net_heat(
    A: NDArray[np.float64],
    eps: NDArray[np.float64],
    F: NDArray[np.float64],
    T: NDArray[np.float64],
    T_space: float,
) -> NDArray[np.float64]:
    """Net heat leaving each surface [W], from the radiosity equations solved
    at the given temperatures (no exchange factors involved)."""
    Eb, Eb_space = SIGMA * T**4, SIGMA * T_space**4
    f_space = 1.0 - F.sum(axis=1)
    M = np.eye(len(A)) - (1.0 - eps)[:, None] * F
    J = np.linalg.solve(M, eps * Eb + (1.0 - eps) * f_space * Eb_space)
    return np.asarray(A * (J - F @ J - f_space * Eb_space), dtype=np.float64)


# --- V-17: Monte Carlo view factors -----------------------------------------

# Ray-traced F against the closed forms of V-15: two aligned parallel
# squares, two perpendicular rectangles with a common edge, and the closed
# 3U box. Each element is compared in units of its binomial standard error
# sqrt(F (1 - F) / N); with 34 compared elements a 4-sigma limit is crossed by
# chance with probability about 0.2 %, and the seed is fixed.
V17_N = 200_000  # rays per surface
V17_SEED = 2026
V17_TOL = 4.0  # in standard errors
V17_PARALLEL = (1.0, 1.0, 1.0)  # a, b, gap [m]
V17_PERPENDICULAR = (0.34, 0.1, 0.1)  # common edge, own side, other side [m]
V17_BOX = (0.1, 0.1, 0.34)  # m


def v17_cases() -> list[tuple[str, list[Rectangle], NDArray[np.float64]]]:
    """(name, surfaces, exact F) of the three V-17 scenes."""
    from thermal_network.view_factors import (
        box_rectangles,
        box_view_factors,
        parallel_rectangles,
        perpendicular_rectangles,
    )

    a, b, c = V17_PARALLEL
    bottom = Rectangle((0.0, 0.0, 0.0), (a, 0.0, 0.0), (0.0, b, 0.0))  # normal +z
    top = Rectangle((0.0, 0.0, c), (0.0, b, 0.0), (a, 0.0, 0.0))  # normal -z
    f = parallel_rectangles(a, b, c)
    parallel = np.array([[0.0, f], [f, 0.0]])

    common, own, other = V17_PERPENDICULAR
    floor = Rectangle((0.0, 0.0, 0.0), (common, 0.0, 0.0), (0.0, own, 0.0))  # z = 0, +z
    wall = Rectangle((0.0, 0.0, 0.0), (0.0, 0.0, other), (common, 0.0, 0.0))  # y = 0, +y
    perp = np.array(
        [
            [0.0, perpendicular_rectangles(common, own, other)],
            [perpendicular_rectangles(common, other, own), 0.0],
        ]
    )
    return [
        ("parallel squares", [bottom, top], parallel),
        ("perpendicular rectangles", [floor, wall], perp),
        ("3U box", box_rectangles(*V17_BOX), box_view_factors(*V17_BOX)),
    ]


def worst_z(F_mc: NDArray[np.float64], F: NDArray[np.float64], n: int) -> float:
    """Largest |F_mc - F| in standard errors, over the elements with F > 0."""
    mask = F > 0.0
    sigma = np.sqrt(F[mask] * (1.0 - F[mask]) / n)
    return float((np.abs(F_mc[mask] - F[mask]) / sigma).max())


# --- unit-test networks -----------------------------------------------------


def make_complex_model() -> Model:
    """V-03 plus a box and a second boundary: two boundaries, a negative load,
    a parallel conductor, and radiation between two diffusion nodes.

    Unlinked pairs (used by the structure test): heater-base, radiator-base,
    space-base, box-space.
    """
    m = make_mixed_model()
    m.add_node("box", capacitance=1.0, T0=300.0, q=-2.5)
    m.add_boundary("base", T=280.0)
    m.add_conductor("box", "heater", G=0.3)
    m.add_conductor("box", "base", G=2.0)
    m.add_radiative_link("box", "radiator", R=0.02)
    m.add_radiative_link("heater", "space", R=0.005)
    m.add_conductor("heater", "radiator", G=0.7)  # parallel link, adds up
    return m


# --- V-18: nodal (spatial) convergence --------------------------------------
#
# A part split into N equal cells with one node at the centre of each
# (cell-centred nodes): capacitance rho c A dx per node, kA / dx between
# neighbours, and kA / (dx / 2) from the end node to a boundary held at a
# fixed temperature. The observed order p = log2(e_N / e_2N) of the largest
# nodal error should tend to 2. Round, abstract values, not material data.

V18_P_TOL = 0.1  # allowed deviation of the observed order from 2

# V-18a: fin, base at T_b, adiabatic tip, linear exchange with T_inf along it
V18A_KA, V18A_HP, V18A_L = 0.02, 2.0, 0.1  # W m/K, W/(m K), m; m L = 1
V18A_T_B, V18A_T_INF = 350.0, 250.0  # K
V18A_NS = (8, 16, 32)
V18A_SMALL_NS = (1, 2, 4)  # reported only

# V-18b: slab insulated at x = 0, face x = L set to T_w at t = 0
V18B_L, V18B_K, V18B_RHO_C, V18B_AREA = 0.1, 1.0, 1.0e4, 1.0  # m, W/(m K), J/(m3 K), m2
V18B_T0, V18B_T_W = 300.0, 400.0  # K
V18B_FO = 0.2  # Fourier number of the comparison; L^2 / alpha = 100 s
V18B_TIME = V18B_FO * V18B_L**2 * V18B_RHO_C / V18B_K  # 20 s
V18B_DT = 1.0e-3  # s; time error about 1 % of the spatial error at N = 16
V18B_NS = (4, 8, 16)


def _cell_chain(m: Model, n: int, length: float, kA: float, C: float, T0: float, end: str) -> None:
    """Nodes c0..c{n-1}, each of capacitance C, at the cell centres of a bar
    of the given length; c{n-1} is linked through half a cell to ``end``."""
    dx = length / n
    names = [f"c{i}" for i in range(n)]
    for name in names:
        m.add_node(name, capacitance=C, T0=T0)
    for a, b in zip(names[:-1], names[1:], strict=True):
        m.add_conductor(a, b, G=kA / dx)
    m.add_conductor(names[-1], end, G=kA / (dx / 2.0))


def make_v18a_model(n: int) -> Model:
    """V-18a. Fin of n cell-centred nodes; c{n-1} next to the base, c0 at the
    tip (no link beyond it: adiabatic). Each node exchanges hP dx with T_inf."""
    m = Model()
    m.add_boundary("base", T=V18A_T_B)
    m.add_boundary("ambient", T=V18A_T_INF)
    _cell_chain(m, n, V18A_L, V18A_KA, C=1.0, T0=300.0, end="base")
    for i in range(n):
        m.add_conductor(f"c{i}", "ambient", G=V18A_HP * V18A_L / n)
    return m


def v18a_errors(n: int) -> tuple[float, float]:
    """V-18a with n nodes, steady state: the largest nodal error of
    theta / theta_b, and the relative error of the heat rate from the base."""
    m = make_v18a_model(n)
    T = solve_steady(m)
    x = (n - np.arange(n) - 0.5) * V18A_L / n  # distance of c_i from the base
    exact, q_per_hp_theta = fin_adiabatic_tip(x, V18A_L, np.sqrt(V18A_HP / V18A_KA))
    theta_b = V18A_T_B - V18A_T_INF
    theta = (T[[m.index(f"c{i}") for i in range(n)]] - V18A_T_INF) / theta_b
    q = -net_heat(m, T)[m.index("base")]  # heat the base gives to the fin
    return float(np.abs(theta - exact).max()), float(q / (V18A_HP * theta_b * q_per_hp_theta) - 1)


def make_v18b_model(n: int) -> Model:
    """V-18b. Slab of n cell-centred nodes; c0 next to the insulated face,
    c{n-1} next to the wall held at T_w. Starts uniform at T0."""
    m = Model()
    m.add_boundary("wall", T=V18B_T_W)
    C = V18B_RHO_C * V18B_AREA * V18B_L / n
    _cell_chain(m, n, V18B_L, V18B_K * V18B_AREA, C=C, T0=V18B_T0, end="wall")
    return m


def v18b_node_errors(n: int, dt: float = V18B_DT) -> NDArray[np.float64]:
    """V-18b with n nodes: |theta* - exact| of every node at Fo = V18B_FO,
    from c0 (insulated face) to c{n-1} (next to the wall)."""
    m = make_v18b_model(n)
    _, T = solve_transient(m, t_end=V18B_TIME, dt=dt)
    x = (np.arange(n) + 0.5) * V18B_L / n
    exact = slab_sudden_wall_temperature(x, V18B_FO, V18B_L)
    theta = (T[-1, [m.index(f"c{i}") for i in range(n)]] - V18B_T_W) / (V18B_T0 - V18B_T_W)
    return np.abs(theta - exact)


def v18b_error(n: int, dt: float = V18B_DT) -> float:
    """V-18b with n nodes: the largest nodal error of theta* at Fo = V18B_FO."""
    return float(v18b_node_errors(n, dt).max())


def observed_orders(errors: list[float]) -> NDArray[np.float64]:
    """p = log2(e_N / e_2N) for errors at successively doubled N."""
    e = np.abs(np.array(errors))
    return np.asarray(np.log2(e[:-1] / e[1:]))


# --- V-19: simultaneous closure and reciprocity (D-028) ----------------------

V19_TOL = 0.005  # absolute error of a corrected view factor, including escape


def v19_cases() -> list[tuple[str, list[Rectangle], NDArray[np.float64], str]]:
    """V-17 scenes plus the open V-16c box. Removing +z turns hits on it
    into escapes. It leaves all the other direct views unchanged."""
    from thermal_network import box_rectangles

    pair, corner, box = v17_cases()
    faces = box_rectangles(*V16C_DIMS)
    return [
        (*pair, "open"),
        (*corner, "open"),
        (*box, "closed"),
        ("open 3U box", [faces[k] for k in V16C_FACES], v16c_inputs()[2], "open"),
    ]


def v19_errors(F: NDArray[np.float64], exact: NDArray[np.float64]) -> NDArray[np.float64]:
    """Signed errors of the direct views and the view to space (last column)."""
    diff = F - exact
    return np.column_stack((diff, -diff.sum(axis=1)))


# --- V-20: stack-to-facing-wall direct views in the 3U example (D-020) -------

V20_TOL = 0.005  # absolute factor, as in V-19


def v20_expected() -> NDArray[np.float64]:
    """Centred unequal parallel rectangles. Dimensions fixed independently
    of the scene builder. In one dimension the overlap at offset x is
    (s - abs(x))_+ minus (d - abs(x))_+, where s and d are half the sum
    and difference of the lengths. Expand the product for the two axes.
    """
    from thermal_network import parallel_rectangles

    def facing(a: float, b: float, A: float, B: float, gap: float) -> float:
        exchange = 0.0
        for i in (1, -1):
            for j in (1, -1):
                u, v = (A + i * a) / 2, (B + j * b) / 2
                exchange += i * j * u * v * parallel_rectangles(u, v, gap)
        return exchange / (a * b)

    end = facing(0.08, 0.08, 0.10, 0.10, 0.045)
    side = facing(0.25, 0.08, 0.34, 0.10, 0.010)
    return np.array([end, end, side, side, side, side])


# --- V-21: LTAN and signed solar beta ---------------------------------------

V21_TOL = 1e-10  # deg, arithmetic agreement in the same idealised geometry


def v21_betas() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compare the orbit API to the dot product of inertial Sun and orbit normal.

    Derive the inclination independently from the J2 advance per revolution
    (3 pi J2 (R/a)^2 times -cos i) and the target advance 2 pi P / year.
    """
    from thermal_network import CircularOrbit

    actual, expected = [], []
    eps = np.deg2rad(23.44)
    for h in (400e3, 500e3, 800e3):
        a = 6378137.0 + h
        period = 2 * np.pi * np.sqrt(a**3 / 3.986004418e14)
        ci = -2 * period * (a / 6378137.0) ** 2 / (3 * 1.08262668e-3 * 365.2422 * 86400)
        si = np.sqrt(1 - ci**2)
        for hour in (0.0, 6.0, 10.5, 12.0, 13.5, 18.0):
            for season in (0.0, 37.0, 90.0, 180.0, 270.0, 315.0):
                orbit = CircularOrbit.from_ltan(h, ltan_h=hour, solar_longitude_deg=season)
                lam = np.deg2rad(season)
                omega = lam + 2 * np.pi * (hour / 24 - 0.5)
                sun = [np.cos(lam), np.sin(lam) * np.cos(eps), np.sin(lam) * np.sin(eps)]
                normal = [si * np.sin(omega), -si * np.cos(omega), ci]
                expected.append(np.rad2deg(np.arcsin(np.dot(sun, normal))))
                actual.append(orbit.beta_deg)
    return np.array(actual), np.array(expected)


# --- V-22: two sides of one isothermal panel ---------------------------------

V22_TOL = 1e-12  # relative


def v22_powers() -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Mean absorbed power at +/-30 deg and outgoing power at 300 K [W].

    The two faces point along +/- angular momentum. Only one sees direct
    sunlight at a time. Both see half of the apparent Earth disk.
    """
    from thermal_network import CircularOrbit, Environment, Surface, orbital_loads

    area = 0.03
    faces = [
        Surface("panel", area, 0.85, 0.8, (0.0, 1.0, 0.0)),
        Surface("panel", area, 0.2, 0.6, (0.0, -1.0, 0.0)),
    ]
    m = Model()
    m.add_node("panel", capacitance=100.0, T0=300.0)
    m.add_boundary("space", T=3.0)
    for face in faces:
        face.add_to(m)
    emitted = -net_heat(m, m.initial_temperatures())[0]
    env = Environment(V11_SOLAR, V11_IR, 0.0, source_altitude=0.0)
    actual = []
    for beta in (30.0, -30.0):
        orbit = CircularOrbit(400e3, beta)
        table = orbital_loads(orbit, faces, env, orbit.period)
        if table.names != ("panel",):
            raise ValueError("V-22 needs a single heat history for the shared node")
        actual.append(table.mean(0.0, orbit.period)[0])

    rho = np.arcsin(6378137.0 / 6778137.0)
    lit = 1.0 - np.arccos(np.cos(rho) / np.cos(np.pi / 6)) / np.pi
    ir = V11_IR * (rho - np.sin(2 * rho) / 2) / np.pi
    expected = [area * (alpha * V11_SOLAR * 0.5 * lit + 1.4 * ir) for alpha in (0.85, 0.2)]
    loss = SIGMA * area * 1.4 * (300.0**4 - 3.0**4)
    return np.array([*actual, emitted]), np.array([*expected, loss])


# --- V-23: exact moments for a single conductive path -------------------------

V23_N = 16384
V23_SEED = 817
V23_TOL = 0.02
V23_B = 0.0025  # W/K, 1 % of G: linear and exact std agree to 5e-5
V23B_B = 0.075  # W/K, 30 % of G: they differ by 7 %, so sampling can tell them apart


def v23_uncertainty(b: float = V23_B) -> tuple[float, float, float, float]:
    """Return analytic linear u, estimated linear u, exact std and sampled std (K).

    ``b`` is the half-width of G [W/K].
    """
    from thermal_network import UniformInput, linearized_uncertainty, monte_carlo

    q, a = 5.0, 0.10
    g = 0.25
    inputs = {
        "Q": UniformInput(q, a, "W", "V-23"),
        "G": UniformInput(g, b, "W/K", "V-23"),
    }

    def temperature(x: dict[str, float]) -> dict[str, float]:
        m = Model()
        m.add_boundary("sink", 280.0)
        m.add_node("part", 10.0, 290.0, x["Q"])
        m.add_conductor("part", "sink", x["G"])
        return {"T": float(solve_steady(m)[m.index("part")])}

    ref = np.hypot(a / g, q * b / g**2) / np.sqrt(3.0)
    mean_rise = q * np.arctanh(b / g) / b
    second = (q**2 + a**2 / 3) / (g**2 - b**2)
    exact = np.sqrt(second - mean_rise**2)
    estimate = linearized_uncertainty(temperature, inputs)["T"]
    mc = monte_carlo(temperature, inputs, samples=V23_N, seed=V23_SEED)
    return float(ref), estimate.u, float(exact), mc.summary()["T"].std


# --- V-26: heat through every link of a periodic loop (D-038) ----------------

V26_TOL = 1e-9
V26_PERIOD = 200.0  # s


def v26_heat(dt: float = 25.0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return computed and expected heat [J] through a-b, a-sink and b-sink.

    Averaged over a periodic cycle the storage terms vanish, so the mean
    temperatures of a network without radiation obey the steady equations with
    the mean loads. This also holds for the discrete solution at any step.
    """
    from thermal_network import LoadTable, MissionCase, MissionMode, heat_flows, solve_mission

    ab, a_sink, b_sink = 0.4, 0.2, 0.3
    m = Model()
    m.add_node("a", 50.0, 300.0)
    m.add_node("b", 120.0, 300.0, 0.5)
    m.add_boundary("sink", 290.0)
    m.add_conductor("a", "b", ab)
    m.add_conductor("a", "sink", a_sink)
    m.add_conductor("b", "sink", b_sink)
    modes = (MissionMode(0, "off"), MissionMode(20, "on", {"a": 6.0}), MissionMode(50, "off"))
    ramp = LoadTable([0.0, V26_PERIOD], {"b": [0.0, 4.0]})
    run = solve_mission(m, MissionCase(V26_PERIOD, modes, repeats=80), dt, ramp)
    computed = np.array([link.heat_j for link in heat_flows(m, run, ramp).links])

    qa, qb = 6.0 * 30.0 / V26_PERIOD, 0.5 + 2.0  # mean loads [W]
    det = (ab + a_sink) * (ab + b_sink) - ab**2  # Cramer's rule for the mean rises
    rise_a = ((ab + b_sink) * qa + ab * qb) / det
    rise_b = ((ab + a_sink) * qb + ab * qa) / det
    expected = V26_PERIOD * np.array([ab * (rise_a - rise_b), a_sink * rise_a, b_sink * rise_b])
    return computed, expected


# --- V-27: a slow node far from its periodic state (D-038) -------------------

V27_TOL = 0.001  # K


def v27_distance() -> tuple[float, float, float]:
    """Return estimated distance, exact distance and last-cycle change [K].

    One node with tau = C/G = 10 000 s and a 1000 s cycle: 10 W for 200 s.
    The periodic state starts each cycle at the rise
    q/G (exp(-(P - d)/tau) - exp(-P/tau)) / (1 - exp(-P/tau)),
    and any difference from it decays by exp(-P/tau) per cycle.
    """
    from thermal_network import MissionCase, MissionMode, periodic_error, solve_mission

    C, G, q, P, d, cycles = 1000.0, 0.1, 10.0, 1000.0, 200.0, 10
    m = Model()
    m.add_node("slow", C, 280.0)
    m.add_boundary("sink", 280.0)
    m.add_conductor("slow", "sink", G)
    case = MissionCase(P, (MissionMode(0, "on", {"slow": q}), MissionMode(d, "off")), (), cycles)
    run = solve_mission(m, case, 1.0)
    keep = np.exp(-P * G / C)
    start = q / G * (np.exp(-(P - d) * G / C) - keep) / (1 - keep)
    exact = start * keep ** (cycles - 1)
    first = next(s.first for s in run.spans if s.cycle == cycles - 1)
    change = float(run.T[-1, 0] - run.T[first, 0])
    return periodic_error(m, run)["slow"], float(exact), change


V27B_TOL = 1e-4  # K


def v27b_runs(T0: float = 293.15) -> tuple[Model, MissionResult, MissionResult]:
    """A box that only radiates, with its balance at 248 K, in 30 and 15 s steps."""
    m = Model()
    m.add_node("box", 20000.0, T0, q=SIGMA * 0.02 * (248.0**4 - 3.0**4))
    m.add_boundary("space", 3.0)
    m.add_radiative_link("box", "space", 0.02)
    case = MissionCase(5400.0, (MissionMode(0.0, "on"),), repeats=2)
    return m, solve_mission(m, case, 30.0), solve_mission(m, case, 15.0)


def v27b_distance() -> tuple[float, float, float]:
    """Distance inside assess, exact distance and linear estimate [K] of the second cycle.

    The load is constant, so the periodic state is the balance at 248 K. The
    distance is largest at the start of the cycle.
    """
    m, run, finer = v27b_runs()
    limit = Requirement("MIN", "box", "V-27b", lower_k=253.15)
    repeated, alone = (
        assess(m, run, [limit], {}, finer=finer, startup_cycles=1, periodic=periodic)[0]
        for periodic in (True, False)
    )
    assert repeated.numerical_k is not None and alone.numerical_k is not None
    first = next(s.first for s in run.spans if s.cycle == 1)
    exact = float(run.T[first, 0]) - 248.0
    return repeated.numerical_k - alone.numerical_k, exact, abs(periodic_error(m, run)["box"])


# --- V-28: sampled thermostat on one node (D-039) -----------------------------

V28_TOL = 0.02  # K
V28B_TOL = 0.01  # relative duty cycle
V28 = {"C": 100.0, "G": 0.1, "sink": 260.0, "power": 5.0, "low": 290.0, "high": 292.0}
V30_TOL = 0.02  # K, the same node with the thermostat stuck on (D-045)
V30 = {"open": 300.0, "close": 296.0}


def v28_run(  # type: ignore[no-untyped-def]
    sample_s: float, period: float, dt: float, T0: float = 280.0, **changes
):
    """One node with a heater and its own sensor. Returns the mission result."""
    from thermal_network import Heater, MissionCase, MissionMode, solve_mission

    m = Model()
    m.add_node("part", V28["C"], T0)
    m.add_boundary("sink", V28["sink"])
    m.add_conductor("part", "sink", V28["G"])
    heater = Heater("h", "part", "part", V28["power"], V28["low"], V28["high"], sample_s)
    heater = replace(heater, **changes)
    return solve_mission(m, MissionCase(period, (MissionMode(0, "hold"),)), dt, heaters=[heater])


def v28_errors() -> tuple[float, int]:
    """Sampled thermostat: largest temperature error [K] and number of switches."""
    return _switching_errors(
        v28_run(10.0, 3000.0, 0.5),
        lambda T, on: T <= V28["low"] or (on and T < V28["high"]),
        on=False,
    )


def v30_errors() -> tuple[float, int, float]:
    """A heater stuck on behind its cutoff: error [K], switches and hottest value [K]."""
    from thermal_network import Cutoff

    cutoff = Cutoff("part", V30["open"], V30["close"])
    run = v28_run(10.0, 3000.0, 0.5, fault="on", cutoff=cutoff)
    error, switches = _switching_errors(
        run, lambda T, on: T < V30["open"] and (on or T <= V30["close"]), on=True
    )
    return error, switches, float(run.T[:, 0].max())


def _switching_errors(
    run: MissionResult, rule: Callable[[float, bool], bool], *, on: bool
) -> tuple[float, int]:
    """Largest temperature error [K] against exact exponentials, number of switches.

    Between readings the node relaxes towards 260 K (off) or 310 K (on) with
    tau = C/G = 1000 s. The reference applies the switching rule to its own
    exact temperatures, so a wrong or shifted switch shows up as an error.
    """
    sample = run.heaters[0].sample_s
    tau = V28["C"] / V28["G"]
    first = on
    T, k, worst, switches = float(run.T[0, 0]), 0, 0.0, 0
    for reading in range(round(run.t[-1] / sample)):
        new = rule(T, on)
        switches += new != on
        on = new
        target = V28["sink"] + (V28["power"] / V28["G"] if on else 0.0)
        while k < len(run.t) and run.t[k] <= (reading + 1) * sample + 1e-9:
            exact = target + (T - target) * np.exp(-(run.t[k] - reading * sample) / tau)
            worst = max(worst, abs(float(run.T[k, 0]) - exact))
            k += 1
        T = target + (T - target) * np.exp(-sample / tau)
    states = [bool(s.heaters_on) for s in run.spans]  # one span per state
    if len(states) != switches + (states[0] == first):
        raise RuntimeError("the heater switched at other readings than the reference")
    return worst, switches


def v28b_duty(sample_s: float = 0.1) -> tuple[float, float]:
    """Duty cycle over whole on-off cycles and its limit for continuous sensing.

    Between 290 and 292 K the node needs tau ln(20/18) on and tau ln(32/30) off.
    """
    run = v28_run(sample_s, 2000.0, sample_s, T0=290.0)
    starts = [s.first for s in run.spans if s.heaters_on]
    first, last = run.t[starts[1]], run.t[starts[-1]]
    on = sum(
        run.t[s.last] - run.t[s.first]
        for s in run.spans
        if s.heaters_on and first <= run.t[s.first] < last
    )
    t_on, t_off = np.log(20.0 / 18.0), np.log(32.0 / 30.0)
    return float(on / (last - first)), float(t_on / (t_on + t_off))


# --- V-29: margins and breaches of a periodic temperature (D-043) --------------

V29_TOL = 0.05  # K, margins
V29B_TOL = 1.0  # s, start and end of every breach
V29 = {"C": 100.0, "G": 0.1, "sink": 280.0, "power": 10.0, "period": 2000.0, "on": 600.0,
       "lower": 300.0, "upper": 320.0}  # fmt: skip


def v29_runs(dt: float = 1.0, repeats: int = 12) -> tuple[Model, MissionResult, MissionResult]:
    """A node heated for 600 s of every 2000 s, and the same run with half the step."""
    m = Model()
    m.add_node("part", V29["C"], V29["sink"])
    m.add_boundary("sink", V29["sink"])
    m.add_conductor("part", "sink", V29["G"])
    modes = (
        MissionMode(0.0, "on", {"part": V29["power"]}),
        MissionMode(V29["on"], "off", {"part": 0.0}),
    )
    case = MissionCase(V29["period"], modes, repeats=repeats)
    return m, solve_mission(m, case, dt), solve_mission(m, case, dt / 2)


def v29_exact() -> tuple[float, float, list[tuple[float, float]]]:
    """Margins [K] to the lower and upper limit and the breaches [s] of one cycle.

    With x the rise above the sink and x_inf = P / G the periodic solution is
    x_inf - (x_inf - x_min) exp(-t / tau) with the heat on and
    x_max exp(-(t - t_on) / tau) with the heat off.
    """
    tau, x_inf = V29["C"] / V29["G"], V29["power"] / V29["G"]
    on, period = V29["on"], V29["period"]
    x_max = x_inf * (1.0 - np.exp(-on / tau)) / (1.0 - np.exp(-period / tau))
    x_min = x_max * np.exp(-(period - on) / tau)
    low, high = V29["lower"] - V29["sink"], V29["upper"] - V29["sink"]
    up = [tau * np.log((x_inf - x_min) / (x_inf - x)) for x in (low, high)]
    down = [on + tau * np.log(x_max / x) for x in (low, high)]
    breaches = [(0.0, up[0]), (up[1], down[1]), (down[0], period)]
    return x_min - low, high - x_max, [(float(a), float(b)) for a, b in breaches]


def v29_assessment(dt: float = 1.0) -> Assessment:
    m, run, finer = v29_runs(dt)
    limits = Requirement("TEMP", "part", "V-29", V29["lower"], V29["upper"])
    return assess(m, run, [limits], {}, finer=finer, startup_cycles=11)[0]


# --- V-31: periodic state of two radiating plates (D-049) ---------------------

V31_TOL = 0.02  # K
V31_AREA = 0.01  # m^2, eps * A
V31_C = {"thin": 150.0, "thick": 2700.0}  # J/K
V31_Q = (5.5, 0.5)  # W, sunlight and eclipse
V31_T = (3240.0, 2160.0)  # s, sunlight and eclipse


def v31_exact(C: float) -> tuple[float, float]:
    """Coldest and hottest temperature [K] of a plate C dT/dt = q - sigma R T^4.

    With T_e^4 = q / (sigma R) the time from T_1 to T_2 is f(T_2) - f(T_1),
    f(T) = C / (4 sigma R T_e^3) (ln |(T_e + T) / (T_e - T)| + 2 atan(T / T_e)).
    The plate is periodic if it cools from its hottest to its coldest temperature
    in exactly the time of the eclipse.
    """

    def f(T: float, q: float) -> float:
        Te = (q / (SIGMA * V31_AREA)) ** 0.25
        shape = np.log(abs((Te + T) / (Te - T))) + 2.0 * np.arctan(T / Te)
        return float(C / (4.0 * SIGMA * V31_AREA * Te**3) * shape)

    bounds = [(q / (SIGMA * V31_AREA)) ** 0.25 for q in V31_Q]
    low, high = bounds[1] * (1.0 + 1e-12), bounds[0] * (1.0 - 1e-12)

    def heated(cold: float) -> float:
        return float(
            brentq(lambda T: f(T, V31_Q[0]) - f(cold, V31_Q[0]) - V31_T[0], cold, high, xtol=1e-12)
        )

    def excess(cold: float) -> float:
        return f(cold, V31_Q[1]) - f(heated(cold), V31_Q[1]) - V31_T[1]

    cold = float(brentq(excess, low, high * 0.9999, xtol=1e-12))
    return cold, heated(cold)


def v31_plates() -> tuple[Model, MissionCase]:
    m = Model()
    m.add_boundary("space", 0.0)
    for name, C in V31_C.items():
        m.add_node(name, C, 290.0)
        m.add_radiative_link(name, "space", V31_AREA)
    sun, dark = (dict.fromkeys(V31_C, q) for q in V31_Q)
    return m, MissionCase(
        sum(V31_T), (MissionMode(0.0, "sunlight", sun), MissionMode(V31_T[0], "eclipse", dark))
    )


def v31_ranges(dt: float = 2.0) -> dict[str, tuple[float, float, float, float]]:
    """Computed and exact coldest and hottest temperature [K] of both plates."""
    m, case = v31_plates()
    run = solve_periodic(m, case, dt)
    return {
        name: (float(T.min()), float(T.max()), *v31_exact(C))
        for name, C in V31_C.items()
        for T in (run.T[:, m.index(name)],)
    }


# --- V-32: hemispherical from normal emissivity (D-052) ------------------------

V32_NORMALS = (0.4, 0.5, 0.67, 0.82, 0.88, 0.96, 0.99, 0.999)
# J. B. Heaney, NASA GSFC, January 1974 (NTRS 19740009173), p. 7: silver coated
# Teflon of 5 mil at 300 K, near-normal with a reflectometer (accuracy 0.010,
# typical value of 21 samples) and hemispherical from calorimetry.
V32B_NORMAL, V32B_CALORIMETRIC = 0.805, 0.76


def v32_exact(normal: float) -> float:
    """Fresnel's equations for a non-metal integrated over the hemisphere in closed form."""
    r = math.sqrt(1.0 - normal)
    n = (1.0 + r) / (1.0 - r)
    n2, n4 = n * n, n**4
    return (
        0.5
        - (3 * n + 1) * (n - 1) / (6 * (n + 1) ** 2)
        - n2 * (n2 - 1) ** 2 / (n2 + 1) ** 3 * math.log((n - 1) / (n + 1))
        + 2 * n**3 * (n2 + 2 * n - 1) / ((n2 + 1) * (n4 - 1))
        - 8 * n4 * (n4 + 1) / ((n2 + 1) * (n4 - 1) ** 2) * math.log(n)
    )
