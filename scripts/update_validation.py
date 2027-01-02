"""Compute the validation cases and fill their rows in VALIDATION.md.

Fills the "Obtained", "Error" and "Status" columns of V-01..V-29, R-01a, R-01b and R-02.
"Error" is the largest absolute temperature error over the diffusion nodes, and in
brackets a relative error:

- steady cases and V-07 (end state): relative to the node's expected rise
  above the boundary temperature, |T - T_exp| / (T_exp - T_b);
- transient histories (V-04, V-05, V-06, V-08): relative to the largest change of
  the exact solution during the run.

V-04b reports the observed orders of accuracy; its error is max |p - 1|.
V-18a and V-18b report observed orders of the nodal (spatial) error; their
error is max |p - 2|.
V-09 compares eclipse fractions (dimensionless), V-10, V-12 and V-15 view and
albedo factors (absolute), V-11 orbit-average loads and V-16 exchange factors
and net heats (relative); V-17 gives Monte Carlo errors in standard errors.
V-19 reports the largest absolute corrected view error including escape.
V-20 reports the largest absolute stack-to-facing-wall view error.
V-21 reports the worst absolute beta error in degrees and V-22 the worst
relative error in absorbed or emitted panel power. V-23 compares first-order
and sampled standard uncertainties to their separate analytic references.
V-23b repeats the sampling where the exact and linear values differ by 7 %.
V-24 checks a mixed conduction and enclosure example against implicit derivatives.
V-25 checks a switched board against its analytic pulse response.
V-26 compares link heat over a periodic cycle, V-27 the distance from a periodic state,
V-27b the same for a node that only radiates, as `assess` counts it.
V-28 checks a sampled thermostat against exact exponentials, V-28b its duty cycle.
V-29 checks the margins of a periodic temperature, V-29b the times beyond a limit.
V-30 checks a heater that is stuck on behind its cutoff.
V-31 compares the periodic state of two radiating plates with a closed form.
V-32 compares the hemispherical emissivity with a closed form, V-32b with a measurement.
For V-03 the errors are the worst over all starting guesses. The tolerance is
read from the table itself (its leading number).

R-02 compares four patch histories to a frozen FEM result. Regeneration
is a separate step. The other cases use the definitions in tests/models.py.

Run:  python scripts/update_validation.py
With --check it writes nothing and fails if a stored cell differs from the computed
one by more than rounding (D-054).
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "experiments"))

from cap_integral import cap_integral, cap_integrals, tilted_normal  # noqa: E402
from cubesat_interior import interior  # noqa: E402
from enclosure_reference import reference as shell_reference  # noqa: E402
from enclosure_uncertainty import INPUTS as shell_inputs  # noqa: E402
from enclosure_uncertainty import response as shell_response  # noqa: E402
from models import (  # noqa: E402
    R01A_TABLE,
    R01B_DASHED_IR,
    R01B_GAMMA,
    R01B_SOLID,
    V04_DT,
    V04_T_END,
    V04B_DTS,
    V04B_T_END,
    V05_DT,
    V05_T_END,
    V06_DT,
    V06_T_END,
    V07_DT,
    V07_T_END,
    V08_DT,
    V08_T_END,
    V09_ALTITUDES,
    V09_BETAS,
    V09_SAMPLES,
    V10_ALTITUDES,
    V10_GAMMAS,
    V11_ALTITUDE,
    V11_BETAS,
    V11_NORMALS,
    V11_SOLAR,
    V12_ALTITUDES,
    V12_NORMALS,
    V12_SUN_AZIMUTHS,
    V12_THETA_SS,
    V13_TABLE,
    V14_EPS1,
    V14_EPS2,
    V14_R1,
    V14_R2,
    V15_BOXES,
    V15_PARALLEL,
    V15_PERPENDICULAR,
    V16C_T,
    V16C_T_SPACE,
    V17_N,
    V17_SEED,
    V18A_NS,
    V18A_SMALL_NS,
    V18B_DT,
    V18B_NS,
    V23B_B,
    V29,
    V32_NORMALS,
    V32B_CALORIMETRIC,
    V32B_NORMAL,
    backward_euler_v08,
    box_areas,
    expected_mixed,
    expected_v01,
    expected_v02,
    expected_v04,
    expected_v05,
    expected_v06,
    expected_v08,
    expected_v11,
    expected_v14,
    expected_v16b,
    make_mixed_model,
    make_v01_model,
    make_v02_model,
    make_v04_model,
    make_v05_model,
    make_v06_model,
    make_v07_model,
    make_v08_loads,
    make_v08_model,
    make_v14_model,
    observed_orders,
    orbit_average_sza_correction,
    r01a_box_heating,
    r01b_albedo_factor,
    radiosity_net_heat,
    v08_error_bound,
    v12_sun,
    v16b_inputs,
    v16c_inputs,
    v17_cases,
    v18a_errors,
    v18b_error,
    v19_cases,
    v19_errors,
    v20_expected,
    v21_betas,
    v22_powers,
    v23_uncertainty,
    v26_heat,
    v27_distance,
    v27b_distance,
    v28_errors,
    v28b_duty,
    v29_assessment,
    v29_exact,
    v30_errors,
    v31_ranges,
    v32_exact,
    worst_z,
)
from r02_plate import compare, nodal, reference  # noqa: E402
from view_factor_reference import parallel_reference, perpendicular_reference  # noqa: E402

from thermal_network import (  # noqa: E402
    SIGMA,
    CircularOrbit,
    Environment,
    MissionCase,
    MissionMode,
    Model,
    Surface,
    albedo_view_factor,
    box_view_factors,
    earth_view_factor,
    grey_body_R,
    hemispherical_emissivity,
    linearized_uncertainty,
    net_heat,
    orbital_loads,
    parallel_rectangles,
    perpendicular_rectangles,
    radiosity_R,
    solve_mission,
    solve_steady,
    solve_transient,
)
from thermal_network.orbit import EARTH_RADIUS  # noqa: E402
from thermal_network.view_factors import monte_carlo_view_factors  # noqa: E402

VALIDATION = ROOT / "VALIDATION.md"

Result = tuple[str, float, str]  # obtained, error compared with the tolerance, error text


def v01() -> Result:
    m = make_v01_model()
    T = solve_steady(m)
    error, percent = _errors(m, T, expected_v01())
    return f"T1 = {T[0]:.6f} K, T2 = {T[1]:.6f} K", error, _error_text(error, percent)


def v02() -> Result:
    m = make_v02_model()
    T = solve_steady(m)
    error, percent = _errors(m, T, expected_v02())
    return f"T = {T[0]:.6f} K", error, _error_text(error, percent)


def v03() -> Result:
    error, percent, balance = 0.0, 0.0, 0.0
    for guess in (None, 50.0, 1000.0):
        m = make_mixed_model()
        T = solve_steady(m, T_guess=None if guess is None else np.full(m.n_nodes, guess))
        e, p = _errors(m, T, expected_mixed())
        error, percent = max(error, e), max(percent, p)
        balance = max(balance, _energy_balance_error(m, T))
    obtained = f"{T[0]:.6f} K / {T[1]:.6f} K"
    text = _error_text(error, percent) + f"; energy balance {balance:.1e} (rel.)"
    return obtained, error, text


def v04() -> Result:
    t, T = solve_transient(make_v04_model(), t_end=V04_T_END, dt=V04_DT)
    exact = expected_v04(t)
    error, percent = _history_errors(T[:, 0], exact)
    k = int(np.argmax(np.abs(T[:, 0] - exact)))
    obtained = f"max error at t = {t[k]:g} s (tau = 1000 s)"
    return obtained, error, _error_text(error, percent)


def v04b() -> Result:
    m = make_v04_model()
    errors = []
    for dt in V04B_DTS:
        t, T = solve_transient(m, t_end=V04B_T_END, dt=dt)
        errors.append(float(np.abs(T[:, 0] - expected_v04(t)).max()))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    deviation = float(np.abs(orders - 1.0).max())
    obtained = "p = " + ", ".join(f"{p:.3f}" for p in orders)
    # No "|" in the text: it is the Markdown table separator.
    return obtained, deviation, f"{deviation:.1e} (largest deviation of p from 1)"


def v18a() -> Result:
    worst = [v18a_errors(n)[0] for n in V18A_NS]
    orders = observed_orders(worst)
    rate_orders = observed_orders([v18a_errors(n)[1] for n in (4, 8, 16)])
    one_node, _, four = (v18a_errors(n) for n in V18A_SMALL_NS)
    early = float(observed_orders([four[0], worst[0]])[0])
    deviation = float(np.abs(orders - 2.0).max())
    obtained = (
        "p = " + ", ".join(f"{p:.3f}" for p in orders) + " (worst node, N = 8, 16, 32; "
        f"from N = 4 to 8: {early:.3f}); "
        "heat rate p = " + ", ".join(f"{p:.3f}" for p in rate_orders) + " (N = 4, 8, 16); "
        f"one node: heat rate {100 * one_node[1]:+.1f} %, worst node {100 * one_node[0]:.1f} % "
        f"of θ_b; N = 32: {100 * worst[-1]:.3f} %"
    )
    return obtained, deviation, f"{deviation:.1e} (largest deviation of p from 2)"


def v18b() -> Result:
    errors = [v18b_error(n) for n in V18B_NS]
    orders = observed_orders(errors)
    time_error = v18b_error(V18B_NS[-1], dt=2 * V18B_DT) - errors[-1]  # first order in dt
    deviation = float(np.abs(orders - 2.0).max())
    obtained = (
        "p = " + ", ".join(f"{p:.3f}" for p in orders) + " (worst node, N = 4, 8, 16); "
        f"N = 2: {100 * v18b_error(2):.1f} %, N = 16: {100 * errors[-1]:.3f} % of T0 − T_w; "
        f"time error {100 * time_error / errors[-1]:.1f} % of the spatial error at N = 16"
    )
    return obtained, deviation, f"{deviation:.1e} (largest deviation of p from 2)"


def v05() -> Result:
    t, T = solve_transient(make_v05_model(), t_end=V05_T_END, dt=V05_DT)
    error, percent = _history_errors(T[:, :2], expected_v05(t))
    obtained = f"T1 = {T[-1, 0]:.3f} K, T2 = {T[-1, 1]:.3f} K at t = {t[-1]:g} s"
    return obtained, error, _error_text(error, percent)


def v06() -> Result:
    t, T = solve_transient(make_v06_model(), t_end=V06_T_END, dt=V06_DT)
    error, percent = _history_errors(T[:, 0], expected_v06(t))
    obtained = f"T = {T[-1, 0]:.3f} K at t = {t[-1]:g} s"
    return obtained, error, _error_text(error, percent)


def v07() -> Result:
    m = make_v07_model()
    t, T = solve_transient(m, t_end=V07_T_END, dt=V07_DT)
    error, percent = _errors(m, T[-1], expected_mixed())
    obtained = f"{T[-1, 0]:.6f} K / {T[-1, 1]:.6f} K at t = {t[-1]:g} s"
    return obtained, error, _error_text(error, percent)


def v08() -> Result:
    t, T = solve_transient(make_v08_model(), t_end=V08_T_END, dt=V08_DT, loads=make_v08_loads())
    exact = expected_v08(t)
    error, percent = _history_errors(T[:, 0], exact)
    k = int(np.argmax(np.abs(T[:, 0] - exact)))
    discrete = float(np.abs(T[:, 0] - backward_euler_v08(t)).max())
    obtained = (
        f"max error at t = {t[k]:g} s; bound {v08_error_bound():.3f} K; "
        f"{discrete:.0e} K from the discrete backward Euler prediction"
    )
    return obtained, error, _error_text(error, percent)


def v09() -> Result:
    worst = 0.0
    for altitude in V09_ALTITUDES:
        for beta in V09_BETAS:
            orbit = CircularOrbit(altitude=altitude, beta_deg=beta)
            t = np.linspace(0.0, orbit.period, V09_SAMPLES + 1)[:-1]
            worst = max(worst, abs(orbit.in_shadow(t).mean() - orbit.eclipse_fraction))
    f0 = CircularOrbit(altitude=V09_ALTITUDES[0], beta_deg=0.0)
    obtained = (
        f"{f0.eclipse_fraction:.4f} at 400 km, beta = 0 "
        f"({f0.eclipse_fraction * f0.period / 60:.1f} of {f0.period / 60:.1f} min)"
    )
    return obtained, worst, f"{worst:.1e} (fraction of an orbit, worst of 8 cases)"


def v10() -> Result:
    worst = 0.0
    for altitude in V10_ALTITUDES:
        H = (EARTH_RADIUS + altitude) / EARTH_RADIUS
        for gamma_deg in V10_GAMMAS:
            gamma = np.radians(gamma_deg)
            closed = float(earth_view_factor(gamma, H)[0])
            worst = max(worst, abs(closed - cap_integral(tilted_normal(gamma), H)))
    H0 = (EARTH_RADIUS + V10_ALTITUDES[0]) / EARTH_RADIUS
    F0, F90 = earth_view_factor([0.0, np.pi / 2], H0)
    obtained = f"F_E = {F0:.4f} (nadir), {F90:.4f} (sideways) at 400 km"
    n_cases = len(V10_ALTITUDES) * len(V10_GAMMAS)
    return obtained, worst, f"{worst:.1e} (absolute, worst of {n_cases} cases)"


def v11() -> Result:
    worst = 0.0
    environment = Environment(solar_flux=V11_SOLAR, earth_ir=0.0, albedo=0.0, source_altitude=0.0)
    for beta in V11_BETAS:
        orbit = CircularOrbit(altitude=V11_ALTITUDE, beta_deg=beta)
        for normal in V11_NORMALS:
            surface = Surface("p", area=1.0, absorptivity=1.0, emissivity=1.0, normal=normal)
            table = orbital_loads(orbit, [surface], environment, orbit.period)
            mean = float(table.mean(0.0, orbit.period)[0]) / V11_SOLAR
            expected = expected_v11(normal, beta, orbit.eclipse_half_angle)
            worst = max(worst, abs(mean / expected - 1.0))
    o = CircularOrbit(altitude=V11_ALTITUDE, beta_deg=0.0)
    ram = expected_v11((1.0, 0.0, 0.0), 0.0, o.eclipse_half_angle)
    obtained = f"zenith 1/pi = {1 / np.pi:.4f}, ram {ram:.4f} at beta = 0"
    n_cases = len(V11_BETAS) * len(V11_NORMALS)
    return obtained, worst, f"{worst:.1e} (relative, worst of {n_cases} cases)"


def v12() -> Result:
    worst = 0.0
    normals = np.array(V12_NORMALS)
    for altitude in V12_ALTITUDES:
        H = (EARTH_RADIUS + altitude) / EARTH_RADIUS
        for theta_ss in V12_THETA_SS:
            for azimuth in V12_SUN_AZIMUTHS:
                s = v12_sun(theta_ss, azimuth)
                product = albedo_view_factor(s, normals, H)[0]
                reference = cap_integrals(normals, H, weight=lambda P, s=s: np.clip(P @ s, 0, None))
                worst = max(worst, float(np.abs(product - reference).max()))
    H0 = (EARTH_RADIUS + V12_ALTITUDES[0]) / EARTH_RADIUS
    F0 = float(albedo_view_factor(v12_sun(0.0, 0.0), normals[0], H0)[0, 0])
    obtained = f"F_a = {F0:.4f} (nadir, Sun at zenith, 400 km)"
    n_cases = len(V12_ALTITUDES) * len(V12_THETA_SS) * len(V12_SUN_AZIMUTHS) * len(normals)
    return obtained, worst, f"{worst:.1e} (absolute, worst of {n_cases} cases)"


def v13() -> Result:
    computed = {beta: orbit_average_sza_correction(beta) for beta in V13_TABLE}
    worst = max(abs(computed[b] - v) for b, v in V13_TABLE.items())
    c0, c60, c90 = computed[0.0], computed[60.0], computed[90.0]
    # not "<c>": GitHub would read it as an HTML tag inside the table
    obtained = f"⟨c⟩ = {c0:.4f} (beta = 0), {c60:.4f} (60), {c90:.4f} (90)"
    return obtained, worst, f"{worst:.4f} (absolute, worst of {len(V13_TABLE)} rows)"


def v14() -> Result:
    m = make_v14_model()
    T = float(solve_steady(m)[m.index("inner")])
    expected = expected_v14()
    error = abs(T - expected)
    return f"T = {T:.6f} K (expected {expected:.6f} K)", error, f"{error:.1e} K"


def v15() -> Result:
    worst = 0.0
    for dims in V15_PARALLEL:
        worst = max(worst, abs(parallel_rectangles(*dims) - parallel_reference(*dims)))
    for dims in V15_PERPENDICULAR:
        worst = max(worst, abs(perpendicular_rectangles(*dims) - perpendicular_reference(*dims)))
    closure, reciprocity = 0.0, 0.0
    for dims in V15_BOXES:
        F = box_view_factors(*dims)
        AF = box_areas(*dims)[:, None] * F
        closure = max(closure, float(np.abs(F.sum(axis=1) - 1.0).max()))
        reciprocity = max(reciprocity, float(np.abs(AF - AF.T).max() / AF.max()))
    cube = box_view_factors(1.0, 1.0, 1.0)
    obtained = (
        f"cube: {cube[0, 1]:.6f} (opposite), {cube[0, 2]:.6f} (adjacent); "
        f"{len(V15_BOXES)} boxes: rows sum to 1 within {closure:.0e}, "
        f"reciprocity within {reciprocity:.0e}"
    )
    n_cases = len(V15_PARALLEL) + len(V15_PERPENDICULAR)
    error = max(worst, closure, reciprocity)
    return (
        obtained,
        error,
        f"{error:.1e} (absolute, worst of {n_cases} pairs and {len(V15_BOXES)} boxes)",
    )


def v16() -> Result:
    A1, A2 = 4 * np.pi * V14_R1**2, 4 * np.pi * V14_R2**2
    F = np.array([[0.0, 1.0], [A1 / A2, 1.0 - A1 / A2]])
    Ra, _ = radiosity_R([A1, A2], [V14_EPS1, V14_EPS2], F)
    err_a = abs(Ra[0, 1] / grey_body_R(V14_EPS1, A1, V14_EPS2, A2, 1.0) - 1.0)
    Rb, _ = radiosity_R(*v16b_inputs())
    err_b = abs(Rb[0, 1] / expected_v16b() - 1.0)
    A, eps, Fc = v16c_inputs()
    T = np.array(V16C_T)
    Rc, Rs = radiosity_R(A, eps, Fc)
    T4 = T**4
    q_links = SIGMA * ((Rc * (T4[:, None] - T4[None, :])).sum(axis=1) + Rs * (T4 - V16C_T_SPACE**4))
    q_direct = radiosity_net_heat(A, eps, Fc, T, V16C_T_SPACE)
    err_c = float(np.abs(q_links - q_direct).max() / np.abs(q_direct).max())
    error = max(err_a, err_b, err_c)
    obtained = (
        f"R = {Ra[0, 1] * 1e4:.4f} cm² (spheres), {Rb[0, 1]:.6f} m² (plates); "
        f"open box: largest net heat {np.abs(q_direct).max():.3f} W"
    )
    return obtained, error, f"{error:.1e} (relative; a {err_a:.0e}, b {err_b:.0e}, c {err_c:.0e})"


def v17() -> Result:
    worst, worst_abs, parts = 0.0, 0.0, []
    for name, surfaces, F in v17_cases():
        F_mc = monte_carlo_view_factors(surfaces, V17_N, seed=V17_SEED)
        z = worst_z(F_mc, F, V17_N)
        worst = max(worst, z)
        worst_abs = max(worst_abs, float(np.abs(F_mc - F).max()))
        parts.append(f"{name} {z:.1f}")
    obtained = f"worst abs(F_mc − F) = {worst_abs:.1e} at N = {V17_N:,} rays per surface"
    return obtained, worst, f"{worst:.1f} standard errors (worst; " + ", ".join(parts) + ")"


def v19() -> Result:
    raw_max = corrected_max = 0.0
    for _, faces, exact, mode in v19_cases():
        raw = monte_carlo_view_factors(faces, V17_N, seed=V17_SEED)
        F = monte_carlo_view_factors(faces, V17_N, seed=V17_SEED, enforce=mode)
        areas = [f.area for f in faces]
        radiosity_R(areas, [0.8] * len(faces), F)
        if mode == "closed" and np.max(np.abs(F.sum(axis=1) - 1.0)) > 1e-11:
            raise ValueError("V-19 closed box leaks")
        raw_max = max(raw_max, float(np.abs(v19_errors(raw, exact)).max()))
        corrected_max = max(corrected_max, float(np.abs(v19_errors(F, exact)).max()))
    return (
        f"worst absolute error, raw {raw_max:.3e}, corrected {corrected_max:.3e}",
        corrected_max,
        f"{corrected_max:.3e} (including escape)",
    )


def v20() -> Result:
    views = interior().F[6:, :6].diagonal()
    exact = v20_expected()
    err = float(np.max(np.abs(views - exact)))
    return (
        f"end {views[0]:.6f} (exact {exact[0]:.6f}), long {views[2]:.6f} (exact {exact[2]:.6f})",
        err,
        f"{err:.3e} (absolute)",
    )


def v21() -> Result:
    beta, expected = v21_betas()
    err = float(np.max(np.abs(beta - expected)))
    return f"{len(beta)} cases, {beta.min():.3f} to {beta.max():.3f} deg", err, f"{err:.3e} deg"


def v22() -> Result:
    powers, expected = v22_powers()
    err = float(np.max(np.abs(powers / expected - 1)))
    return (
        f"absorbed {powers[0]:.6f} / {powers[1]:.6f} W, emitted {powers[2]:.6f} W",
        err,
        f"{err:.3e} (relative)",
    )


def v23() -> Result:
    ref, linear, exact, sampled = v23_uncertainty()
    error = max(abs(linear / ref - 1), abs(sampled / exact - 1))
    return (f"linear {linear:.7f} K, sampled {sampled:.7f} K", error, f"{error:.3e} (relative)")


def v23b() -> Result:
    ref, _, exact, sampled = v23_uncertainty(V23B_B)
    error = abs(sampled / exact - 1)
    return (
        f"sampled {sampled:.5f} K, exact {exact:.5f} K; linear {ref:.5f} K is "
        f"{100 * (1 - ref / exact):.1f} % below exact",
        error,
        f"{error:.3e} (relative)",
    )


def v24() -> Result:
    estimate = linearized_uncertainty(shell_response, shell_inputs, fraction=0.01)["T_K"]
    t, _, effects, u = shell_reference()
    errors = [abs(estimate.effect[k] / value - 1) for k, value in effects.items()]
    error = max(*errors, abs(estimate.u / u - 1), abs((estimate.nominal - t) / (t - 280.0)))
    return (
        f"heater {estimate.nominal:.5f} K, standard uncertainty {estimate.u:.5f} K",
        error,
        f"{error:.3e} (relative)",
    )


def v25() -> Result:
    m = Model()
    m.add_node("board", 2, 280)
    m.add_boundary("sink", 280)
    m.add_conductor("board", "sink", 1)
    modes = (
        MissionMode(0, "safe"),
        MissionMode(2.35, "payload", {"board": 8}),
        MissionMode(2.60, "safe"),
    )
    r = solve_mission(m, MissionCase(6, modes), dt=1 / 32)
    rise = -8 * np.expm1(-np.clip(r.t - 2.35, 0, 0.25) / 2)
    exact = 280 + rise * np.exp(-np.maximum(r.t - 2.60, 0) / 2)
    peak = int(np.argmax(r.T[:, 0]))
    if r.t[peak] != 2.60 or 2.35 not in r.t or r.internal_j["board"] != 2.0:
        raise RuntimeError("V-25 missed an event or changed the pulse energy")
    error = float(np.max(np.abs(r.T[:, 0] - exact)))
    return (f"{r.T[peak, 0]:.6f} K at 2.60 s, 2 J", error, f"{error:.3e} K")


def v26() -> Result:
    computed, expected = v26_heat()
    error = float(np.max(np.abs(computed / expected - 1)))
    ab, a_sink, b_sink = computed
    return (
        f"{ab:.4f} J (a to b), {a_sink:.4f} J (a to sink), {b_sink:.4f} J (b to sink)",
        error,
        f"{error:.1e} (relative, worst of 3 links)",
    )


def v27() -> Result:
    estimate, exact, change = v27_distance()
    error = abs(estimate - exact)
    return (
        f"{estimate:.4f} K from periodic (exact {exact:.4f} K), "
        f"while the last cycle changed by {change:.4f} K",
        error,
        f"{error:.1e} K",
    )


def v27b() -> Result:
    computed, exact, linear = v27b_distance()
    error = abs(computed - exact)
    return (
        f"{computed:.4f} K from periodic (exact {exact:.4f} K), linear estimate {linear:.2f} K",
        error,
        f"{error:.1e} K",
    )


def v28() -> Result:
    error, switches = v28_errors()
    return f"{switches} switches at the same readings", error, f"{error:.1e} K"


def v28b() -> Result:
    duty, exact = v28b_duty()
    error = abs(duty / exact - 1)
    return f"duty cycle {duty:.5f} (continuous {exact:.5f})", error, f"{error:.1e} (relative)"


def v30() -> Result:
    error, switches, hottest = v30_errors()
    result = f"{switches} switches at the same readings, at most {hottest:.2f} K"
    return result, error, f"{error:.1e} K"


def v31() -> Result:
    ranges = v31_ranges()
    error = max(max(abs(a - c), abs(b - d)) for a, b, c, d in ranges.values())
    text = ", ".join(
        f"{name} {cold:.3f} to {hot:.3f} K (exact {c:.3f}, {h:.3f})"
        for name, (cold, hot, c, h) in ranges.items()
    )
    return text, error, f"{error:.1e} K"


def v32() -> Result:
    computed = [hemispherical_emissivity(e) for e in V32_NORMALS]
    error = max(abs(a - v32_exact(e)) for a, e in zip(computed, V32_NORMALS, strict=True))
    text = ", ".join(f"{e:g}: {a:.4f}" for e, a in zip(V32_NORMALS, computed, strict=True))
    return text, error, f"{error:.1e}"


def v32b() -> Result:
    computed = hemispherical_emissivity(V32B_NORMAL)
    error = abs(computed - V32B_CALORIMETRIC)
    return f"{computed:.3f}", error, f"{error:.3f} ({error / V32B_CALORIMETRIC:.1%})"


def v29() -> Result:
    a = v29_assessment()
    lower, upper, _ = v29_exact()
    assert a.margin_lower_k is not None and a.margin_upper_k is not None
    error = max(abs(a.margin_lower_k - lower), abs(a.margin_upper_k - upper))
    return (
        f"{a.margin_lower_k:.3f} K to the lower and {a.margin_upper_k:.3f} K to the upper limit "
        f"(exact {lower:.3f}, {upper:.3f}), estimated error {a.numerical_k:.3f} K",
        error,
        f"{error:.1e} K",
    )


def v29b() -> Result:
    breaches = np.array(v29_assessment().breaches) - 11 * V29["period"]
    exact = np.array(v29_exact()[2])
    if breaches.shape != exact.shape:
        raise SystemExit(f"V-29b found {len(breaches)} breaches instead of {len(exact)}")
    error = float(np.abs(breaches - exact).max())
    text = ", ".join(f"{a:.1f} to {b:.1f}" for a, b in breaches)
    return f"{text} s", error, f"{error:.2f} s"


def r01a() -> Result:
    worst, worst_beta, closed_worst = 0.0, 0.0, 0.0
    for beta, (closed, tss) in R01A_TABLE.items():
        error = abs(r01a_box_heating(beta) - tss) / tss * 100.0
        if error > worst:
            worst, worst_beta = error, beta
        closed_worst = max(closed_worst, abs(r01a_box_heating(beta, albedo="simple") - closed))
    exact90 = r01a_box_heating(90.0)
    obtained = (
        f"{exact90:.1f} Btu/hr at beta = 90 (TSS 607.4); simple model vs Rickman's closed "
        f"form within {closed_worst:.2f} Btu/hr at all 8 beta"
    )
    return obtained, worst, f"{worst:.2f} % (worst of 8 beta, at beta = {worst_beta:.0f})"


def r01b() -> Result:
    diffs = [r01b_albedo_factor(t, p, h) - v for t, p, h, v in R01B_SOLID]
    worst = max(abs(d) for d in diffs)
    reading = max(
        abs(
            v
            - float(
                earth_view_factor(np.radians(R01B_GAMMA), (EARTH_RADIUS + h * 1e3) / EARTH_RADIUS)[
                    0
                ]
            )
        )
        for h, v in R01B_DASHED_IR
    )
    spread = r01b_albedo_factor(60.0, 0.0, 1766) - r01b_albedo_factor(60.0, 180.0, 1766)
    obtained = (
        f"{len(diffs)} readings; azimuth spread at theta_s = 60, 1766 km: {spread:.3f} "
        f"(figure 0.049); the figure's dashed F_E curve is {reading:.3f} off its closed form"
    )
    return obtained, worst, f"{worst:.3f} (absolute, worst of {len(diffs)} readings)"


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


def _history_errors(T: NDArray[np.float64], exact: NDArray[np.float64]) -> tuple[float, float]:
    """Largest absolute error [K] over a time history, and that error relative
    to the largest change of the exact solution during the run [%]."""
    error = float(np.abs(T - exact).max())
    swing = float(np.abs(exact - exact[0]).max())
    return error, 100.0 * error / swing


def _error_text(error: float, percent: float) -> str:
    return f"{error:.1e} K ({percent:.1e} %)"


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


def r02() -> Result:
    metrics = compare(nodal().temperature, reference())
    error = metrics["max_abs_K"]
    return (
        f"RMS {metrics['rms_K']:.5f} K, largest difference at "
        f"{metrics['patch']} ({metrics['time_s']} s)",
        error,
        f"{error:.5f} K",
    )


CASES: dict[str, Callable[[], Result]] = {
    "V-01": v01,
    "V-02": v02,
    "V-03": v03,
    "V-04": v04,
    "V-04b": v04b,
    "V-05": v05,
    "V-06": v06,
    "V-07": v07,
    "V-08": v08,
    "V-09": v09,
    "V-10": v10,
    "V-11": v11,
    "V-12": v12,
    "V-13": v13,
    "V-14": v14,
    "V-15": v15,
    "V-16": v16,
    "V-17": v17,
    "V-18a": v18a,
    "V-18b": v18b,
    "V-19": v19,
    "V-20": v20,
    "V-21": v21,
    "V-22": v22,
    "V-23": v23,
    "V-23b": v23b,
    "V-24": v24,
    "V-25": v25,
    "V-26": v26,
    "V-27": v27,
    "V-27b": v27b,
    "V-28": v28,
    "V-28b": v28b,
    "V-29": v29,
    "V-29b": v29b,
    "V-30": v30,
    "V-31": v31,
    "V-32": v32,
    "V-32b": v32b,
    "R-01a": r01a,
    "R-01b": r01b,
    "R-02": r02,
}


NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
ROUNDING = Decimal("1e-12")


def same(old: str, new: str) -> bool:
    """Whether two table cells agree up to rounding (D-054).

    Text and integers must be identical. Decimals may differ by one unit of the last
    written digit or by 1e-12, whichever is larger. The finer unit counts if the two
    differ in it, or "0.0e+00" would match everything up to 0.1.
    """
    if NUMBER.split(old) != NUMBER.split(new):
        return False
    for a, b in zip(NUMBER.findall(old), NUMBER.findall(new), strict=True):
        if a == b:
            continue
        if a.lstrip("+-").isdigit() or b.lstrip("+-").isdigit():
            return False
        x, y = Decimal(a), Decimal(b)
        unit = Decimal(10) ** min(x.as_tuple().exponent, y.as_tuple().exponent)
        if abs(x - y) > max(unit, ROUNDING):
            return False
    return True


def main(check: bool = False) -> None:
    """Compute every case, then rewrite its row or, with ``check``, only compare it."""
    lines = VALIDATION.read_text(encoding="utf-8").splitlines(keepends=True)
    failed, changed = [], []
    for case_id, run in CASES.items():
        prefix = f"| {case_id} |"
        rows = [i for i, line in enumerate(lines) if line.startswith(prefix)]
        if len(rows) != 1:
            raise SystemExit(f"expected one row for {case_id} in VALIDATION.md, found {len(rows)}")
        i = rows[0]
        # Cells: "", ID, Case, Feature, Expected, Tolerance, Obtained, Error, Status, ""
        cells = lines[i].rstrip("\n").split("|")
        # The tolerance is the leading number of the cell: "1e-6 K",
        # "0.05 K (dt = 1 s)" or "±0.1" (for an order of accuracy).
        match = re.search(r"[0-9.]+(?:e[-+]?[0-9]+)?", cells[5])
        if match is None:
            raise SystemExit(f"no tolerance found for {case_id}: {cells[5]!r}")
        tolerance = float(match.group())

        if len(cells) != 10:
            raise SystemExit(
                f"row {case_id} has {len(cells) - 2} cells, expected 8: fix it by hand"
            )
        obtained, error, error_text = run()
        if "|" in obtained + error_text:
            raise SystemExit(f"{case_id}: '|' in the result text would split the table cell")
        status = "pass" if error <= tolerance else "FAIL"
        if status != "pass":
            failed.append(case_id)
        computed = [f" {obtained} ", f" {error_text} ", f" {status} "]
        if not all(map(same, cells[6:9], computed)):
            changed.append(case_id)
        cells[6:9] = computed
        lines[i] = "|".join(cells) + "\n"
        print(f"{case_id}: error {error:.3g} -> {status}")

    problems = []
    if not check:
        VALIDATION.write_text("".join(lines), encoding="utf-8")
    elif changed:
        problems.append("VALIDATION.md differs from the computed values: " + ", ".join(changed))
    if failed:
        problems.append("validation limits exceeded: " + ", ".join(failed))
    if problems:
        raise SystemExit("\n".join(problems))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="compare with the stored table, write nothing"
    )
    main(check=parser.parse_args().check)
