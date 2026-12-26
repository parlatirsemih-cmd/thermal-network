"""3U CubeSat in a 400 km, 51.6 deg orbit: hot and cold temperature envelope (D-020).

Nine nodes: six faces (four long faces with body-mounted cells, two clear
anodized end faces), an electronics stack and a battery. The battery exchanges
heat with the stack only, by conduction and by radiation (D-041). Nadir pointing,
body axes = local axes (+x ram along the long axis, +y orbit normal, +z zenith).
Inputs and their sources: examples/cubesat_3u_data.py (many are illustrative).

What the script does:
1. Time constants: local tau_i = C_i / |J_ii| and the modal time constants
   of C^-1 J, at the steady state of a mean environment; the estimate of the
   orbits needed to reach a periodic state from the slowest mode.
2. Averaging time per node from tau_i (conservative rule, D-017; the STEM rule
   for comparison). One set of runs per averaging time (6 cases x the beta
   grid: 15 deg steps, the range ends, and points around the critical beta);
   a node's envelope comes only from the runs of its own averaging time.
   The pair is held for the whole orbit. The difference from the TM pulse
   method depends on the node and case (D-017).
3. Beta refinement: the beta steps next to each node's extremes are halved
   down to 0.25 deg; the change of the envelope in the last halving is
   reported (a note if it is 0.1 K or more).
4. Check every envelope-setting run against P/(2n) and P/(4n). Estimate
   the error at P/n from both changes assuming first-order convergence.
   If either estimate reaches 0.5 K, repeat the sweep at P/(2n). Raise
   an error if P/1440 is insufficient or a run fails to reach periodicity.
5. Periodic state: start from the steady state of the orbit-average loads,
   then whole orbits until max |T(t + P) - T(t)| < 0.01 K.
6. Envelope table with margins to illustrative limits, an energy consistency
   check of the last orbit, and timings.

Run:  python examples/cubesat_3u.py [--quick] [--plot FILE.png]
(--plot needs matplotlib: python -m pip install -e ".[plot]")
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).parent))
from cubesat_3u_data import value  # noqa: E402
from cubesat_interior import interior  # noqa: E402

from thermal_network import (  # noqa: E402
    SIGMA,
    Attitude,
    CircularOrbit,
    Environment,
    LoadTable,
    Model,
    Surface,
    averaging_time,
    design_environments,
    jacobian,
    orbital_loads,
    solve_steady,
    solve_transient,
)
from thermal_network.design_environments import (  # noqa: E402
    CASES,
    MEANS,
    SOLAR_MEAN,
    SOURCE_ALTITUDE,
    inclination_band,
)

FACES = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}
LONG = ("+y", "-y", "+z", "-z")  # body-mounted cells
SIDES = ("+y", "-y")
END = ("+x", "-x")  # clear anodize
NODES = (*FACES, "stack", "battery")
SPACE_T = 3.0  # K
TOL_PERIODIC = 0.01  # K
TOL_STEP = 0.5  # K, estimated error of the reported extremes at dt
MAX_STEPS = 1440  # time steps per orbit, upper limit of the time-step check
MAX_ORBITS = 30
TOL_BETA = 0.1  # K, largest change of the envelope in the last halving of the beta steps
BETA_STEP_MIN = 0.25  # deg, the beta steps next to every extreme are halved down to this
NEAR_CRITICAL = (-1.0, 0.0, 1.0)  # deg, beta added around the critical beta


def area(face: str) -> float:
    L, W = value("length"), value("width")
    return L * W if face in LONG else W * W


def battery_exchange_area() -> float:
    """Battery to stack: whole surface of the pack times its effective emittance [m^2]."""
    a, t = value("battery_side"), value("battery_thickness")
    return value("battery_eps_eff") * (2.0 * a * a + 4.0 * a * t)


@dataclass(frozen=True)
class ThermalInputs:
    """Inputs of one spacecraft that the uncertainty study varies (D-032, D-042)."""

    cell_alpha: float = value("cell_alpha")
    cell_eps: float = value("cell_eps")
    end_alpha: float = value("end_alpha")
    end_eps: float = value("end_eps")
    inner_eps: float = value("inner_eps")
    edge_joints: float = 1.0  # factor on the contacts of all panel edges
    G_mount: float = value("G_stack_end_face")  # stack to each end face [W/K]
    G_battery: float = value("G_battery_stack")  # [W/K]
    R_battery: float = battery_exchange_area()  # battery to stack [m^2]
    C_stack: float = value("stack_mass") * value("al_specific_heat")  # [J/K]
    C_battery: float = value("battery_mass") * value("battery_specific_heat")  # [J/K]
    t_long: float = value("t_long_face")  # thickness of the long faces [m]
    # share of a face covered with cells. cell_alpha to end_eps are means of the whole face.
    cells_long: float = 1.0
    cells_end: float = 0.0
    # absorptivity, emissivity and share of cells of +y and -y, None: as the other long faces
    sides: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        for face in FACES:
            alpha, _, share = self.outside(face)
            if not (0 <= share <= 1 and value("cell_efficiency") * share <= alpha <= 1):
                raise ValueError(
                    "require 0 <= share of cells <= 1, share * efficiency <= alpha <= 1"
                )
        if not all(0 < eps <= 1 for eps in (self.cell_eps, self.end_eps, self.inner_eps)):
            raise ValueError("every emittance must be in (0, 1]")
        positive = (
            "edge_joints",
            "G_mount",
            "G_battery",
            "R_battery",
            "C_stack",
            "C_battery",
            "t_long",
        )
        for name in positive:
            if not (math.isfinite(getattr(self, name)) and getattr(self, name) > 0):
                raise ValueError(f"{name} must be positive and finite")

    def outside(self, face: str) -> tuple[float, float, float]:
        """Absorptivity, emissivity and share of cells of one face."""
        if face in END:
            return self.end_alpha, self.end_eps, self.cells_end
        if face in SIDES and self.sides is not None:
            return self.sides
        return self.cell_alpha, self.cell_eps, self.cells_long


DEFAULTS = ThermalInputs()
POWER = {"stack": value("stack_power"), "battery": value("battery_power")}
LOAD_W = sum(POWER.values())  # electricity used inside [W]


def capacitances(params: ThermalInputs = DEFAULTS) -> dict[str, float]:
    rho, cp = value("al_density"), value("al_specific_heat")
    C = {f: rho * area(f) * params.t_long * cp for f in LONG}
    C |= {f: rho * area(f) * value("t_end_face") * cp for f in END}
    return C | {"stack": params.C_stack, "battery": params.C_battery}


def conductors(params: ThermalInputs = DEFAULTS) -> list[tuple[str, str, float]]:
    """Edge joints: plate conduction (centre to centre) in series with a contact."""
    k, L, W = value("al_conductivity"), value("length"), value("width")
    t_long, t_end = params.t_long, value("t_end_face")

    def series(*G: float) -> float:
        return 1.0 / sum(1.0 / g for g in G)

    joint = params.edge_joints
    long_long = series(k * t_long * L / W, joint * value("G_contact_long_edge"))
    plate_long_end = 1.0 / ((L / 2) / (k * t_long * W) + (W / 2) / (k * t_end * W))
    long_end = series(plate_long_end, joint * value("G_contact_short_edge"))
    links = [(a, b, long_long) for a, b in (("+y", "+z"), ("+z", "-y"), ("-y", "-z"), ("-z", "+y"))]
    links += [(a, b, long_end) for a in LONG for b in END]
    links += [(f, "stack", params.G_mount) for f in END]
    links.append(("battery", "stack", params.G_battery))
    return links


def internal_radiation(
    *, seed: int = 2026, eps: float | None = None
) -> list[tuple[str, str, float]]:
    """Closed panel/stack enclosure, including panel-to-panel exchange (D-020)."""
    return list(interior(seed=seed, eps=eps).links)


def outer_surfaces(params: ThermalInputs = DEFAULTS, electric: float = 0.0) -> list[Surface]:
    """Outer sides. ``electric`` is the fraction of the sunlight on the cells
    (direct and albedo) that leaves them as electricity, so
    alpha_eff = alpha - electric * share of cells (``electric_fraction``)."""
    out = []
    for f, n in FACES.items():
        alpha, eps, cells = params.outside(f)
        out.append(Surface(f, area(f), alpha - electric * cells, eps, n))
    return out


def build(
    T0: dict[str, float],
    extra_q: dict[str, float] | None = None,
    *,
    params: ThermalInputs = DEFAULTS,
    ray_seed: int = 2026,
    power: dict[str, float] = POWER,
) -> Model:
    extra_q = extra_q or {}
    C = capacitances(params)
    m = Model()
    for name in NODES:
        m.add_node(name, C[name], T0[name], power.get(name, 0.0) + extra_q.get(name, 0.0))
    m.add_boundary("space", SPACE_T)
    for a, b, G in conductors(params):
        m.add_conductor(a, b, G)
    for a, b, R in internal_radiation(seed=ray_seed, eps=params.inner_eps):
        m.add_radiative_link(a, b, R)
    m.add_radiative_link("battery", "stack", params.R_battery)
    for surface in outer_surfaces(params):  # R = eps A
        surface.add_to(m)
    return m


# --- loads: unit tables per beta, combined linearly per case ----------------


@dataclass
class UnitTables:
    times: NDArray[np.float64]
    solar: dict[str, NDArray[np.float64]]  # S = 1, alpha = 1
    albedo: dict[str, NDArray[np.float64]]  # S = 1, a = 1, alpha = 1
    sza: dict[str, NDArray[np.float64]]  # S = 1, a0 = 0 plus the SZA correction
    ir: dict[str, NDArray[np.float64]]  # q_IR = 1, eps = 1


def unit_tables(orbit: CircularOrbit, attitude: Attitude | None = None) -> UnitTables:
    """Loads for unit fluxes and optical values. Nadir pointing by default."""
    unit = [Surface(f, area(f), 1.0, 1.0, n) for f, n in FACES.items()]

    def table(env: Environment) -> LoadTable:
        return orbital_loads(orbit, unit, env, orbit.period, attitude=attitude)

    h = SOURCE_ALTITUDE
    solar = table(Environment(1.0, 0.0, 0.0, source_altitude=h))
    albedo = table(Environment(1.0, 0.0, 1.0, source_altitude=h))
    sza = table(Environment(1.0, 0.0, 0.0, source_altitude=h, sza_correction=True))
    ir = table(Environment(0.0, 1.0, 0.0, source_altitude=h))
    for other in (albedo, sza, ir):
        assert np.array_equal(other.times, solar.times)  # rows do not depend on fluxes

    def rows(t: LoadTable, minus: LoadTable | None = None) -> dict[str, NDArray[np.float64]]:
        return {
            f: t.values[i] - (minus.values[i] if minus is not None else 0.0)
            for i, f in enumerate(t.names)
        }

    return UnitTables(solar.times, rows(solar), rows(albedo, solar), rows(sza, solar), rows(ir))


def cell_sunlight(u: UnitTables, env: Environment, params: ThermalInputs = DEFAULTS) -> float:
    """Orbit-average sunlight on all cells, direct and reflected [W]."""
    rows = {}
    for f in FACES:
        share = params.outside(f)[2]
        if share:
            reflected = env.albedo * u.albedo[f] + (u.sza[f] if env.sza_correction else 0.0)
            rows[f] = share * env.solar_flux * (u.solar[f] + reflected)
    return float(LoadTable(u.times, rows).mean(0.0, float(u.times[-1])).sum())


def cell_output(u: UnitTables, env: Environment, params: ThermalInputs = DEFAULTS) -> float:
    """Largest orbit-average electrical power of the cells [W]."""
    return value("cell_efficiency") * cell_sunlight(u, env, params)


def electric_fraction(
    u: UnitTables, env: Environment, load_w: float, params: ThermalInputs = DEFAULTS
) -> float:
    """Fraction of the sunlight on the cells that has to leave as electricity
    so that the orbit average equals ``load_w`` (D-020). Sunlight the cells
    could convert but nobody uses stays in them as heat. The battery carries
    the load through eclipse without losses."""
    limit = cell_output(u, env, params)
    if not 0.0 <= load_w <= limit:
        raise ValueError(
            f"the load of {load_w:.2f} W must be between 0 and the {limit:.2f} W "
            "that the cells can deliver on orbit average"
        )
    return load_w / cell_sunlight(u, env, params)


def case_table(
    u: UnitTables, env: Environment, *, params: ThermalInputs = DEFAULTS, load_w: float = LOAD_W
) -> LoadTable:
    """External loads of one case. ``load_w`` is the orbit-average electrical
    load, which the cells deliver and the panels therefore do not get as heat."""
    loads = {}
    for s in outer_surfaces(params, electric_fraction(u, env, load_w, params)):
        f = s.node
        reflected = env.albedo * u.albedo[f] + (u.sza[f] if env.sza_correction else 0.0)
        loads[f] = s.absorptivity * env.solar_flux * (u.solar[f] + reflected)
        loads[f] = loads[f] + s.emissivity * env.earth_ir * u.ir[f]
    return LoadTable(u.times, loads)


# --- solving ----------------------------------------------------------------


@dataclass
class Run:
    t: NDArray[np.float64]
    T: NDArray[np.float64]  # last orbit, columns in requested node order
    orbits: int
    energy_residual: float  # (E_in - E_out - sum C dT) / E_in over the last orbit


Builder = Callable[[dict[str, float], dict[str, float] | None], Model]


def steady_start(
    table: LoadTable, period: float, *, nodes: tuple[str, ...] = NODES, builder: Builder = build
) -> dict[str, float]:
    mean = {name: float(v) for name, v in zip(table.names, table.mean(0.0, period), strict=True)}
    m = builder({n: 280.0 for n in nodes}, mean)
    T = solve_steady(m)
    return {n: float(T[m.index(n)]) for n in nodes}


def periodic_run(
    table: LoadTable,
    period: float,
    n_steps: int,
    *,
    nodes: tuple[str, ...] = NODES,
    builder: Builder = build,
) -> Run:
    """The panel refinement study uses the same start, integrator and stop test."""
    T0 = steady_start(table, period, nodes=nodes, builder=builder)
    previous = None
    orbits = 0
    while True:
        orbits += 1
        m = builder(T0, None)
        t, T = solve_transient(m, period, dt=period / n_steps, loads=table)
        T0 = {name: float(T[-1, m.index(name)]) for name in nodes}
        if previous is not None and np.abs(T - previous).max() < TOL_PERIODIC:
            break
        if orbits == MAX_ORBITS:
            change = float(np.abs(T - previous).max()) if previous is not None else math.inf
            raise RuntimeError(
                f"no periodic state after {MAX_ORBITS} orbits (last change {change:.3g} K)"
            )
        previous = T
    columns = [m.index(name) for name in nodes]
    return Run(t, T[:, columns], orbits, _energy_residual(m, t, T, table))


def _energy_residual(
    m: Model, t: NDArray[np.float64], T: NDArray[np.float64], table: LoadTable
) -> float:
    """Consistency check of the last orbit (not an independent validation).

    With backward Euler, sum_i C_i (T_i(end) - T_i(start)) equals the energy
    put in minus the energy radiated to space when the radiation uses the
    end-of-step temperatures and the loads their step averages, as the solver
    does. Internal links cancel in the sum.
    """
    h = np.diff(t)
    free = np.flatnonzero(~m.boundary_mask())
    C = np.array([m.nodes[i].capacitance for i in free])
    q_internal = sum(m.nodes[i].q for i in free)
    q_env = np.array([table.mean(a, b).sum() for a, b in zip(t[:-1], t[1:], strict=True)])
    q_space = sum(
        SIGMA * link.R * (T[1:, m.index(link.a)] ** 4 - SPACE_T**4)
        for link in m.radiative_links
        if link.b == "space"
    )
    E_in = float(np.sum(h * (q_env + q_internal)))
    E_out = float(np.sum(h * q_space))
    stored = float(C @ (T[-1, free] - T[0, free]))
    return (E_in - E_out - stored) / E_in


# --- time constants -----------------------------------------------------------


def time_constants(
    orbit: CircularOrbit,
    u: UnitTables,
    *,
    nodes: tuple[str, ...] = NODES,
    builder: Builder = build,
) -> tuple[dict[str, float], NDArray[np.float64]]:
    """Local tau_i = C_i / |J_ii| and modal time constants, at the steady state
    of the mean environment of the inclination band (MEANS of the TM)."""
    a, olr = MEANS[inclination_band(value("inclination"))]
    env = Environment(SOLAR_MEAN, olr, a, source_altitude=SOURCE_ALTITUDE, sza_correction=True)
    T_ss = steady_start(case_table(u, env), orbit.period, nodes=nodes, builder=builder)
    m = builder(T_ss, None)
    T = np.full(len(m.nodes), SPACE_T)
    for n in nodes:
        T[m.index(n)] = T_ss[n]
    J = jacobian(m, T)
    free = [m.index(n) for n in nodes]
    J_ff = J[np.ix_(free, free)]
    C = np.array([m.nodes[i].capacitance for i in free])
    local = {n: float(C[k] / abs(J_ff[k, k])) for k, n in enumerate(nodes)}
    modal = np.sort(-1.0 / np.linalg.eigvals(J_ff / C[:, None]).real)[::-1]
    return local, modal


# --- main ---------------------------------------------------------------------


Key = tuple[float, str, float]  # averaging time [s], case, beta [deg]


def betas(quick: bool) -> list[float]:
    """Starting beta grid [deg]: 15 deg steps, the ends of the reachable range,
    and the critical beta with points 1 deg on either side. The eclipse
    shrinks like sqrt(beta* - beta) and vanishes at beta*, while the faces stay
    well turned to the Sun, so the hottest orbit of a node can be at beta*
    itself (D-020 amendment). The grid is then refined around each node's
    extremes (``refine_betas``)."""
    # rounded up, so that the critical point itself has no eclipse
    critical = math.ceil(1000.0 * CircularOrbit(value("altitude"), 0.0).beta_critical_deg) / 1000.0
    near = [round(critical + d, 3) for d in NEAR_CRITICAL]
    if quick:
        return [-near[1], -30.0, 0.0, 30.0, near[1]]
    i = value("inclination")
    i_folded = min(i, 180.0 - i)  # retrograde orbits fold back onto prograde ones
    b_max = round(min(90.0, i_folded + value("obliquity")), 3)  # 75.04 deg for 51.6 deg
    grid = [float(b) for b in range(-90, 91, 15) if abs(b) <= b_max] + [-b_max, b_max]
    extra = [sign * b for b in near if b <= b_max for sign in (-1.0, 1.0)]
    return sorted(set(grid + extra))


def extreme_keys(results: dict[Key, Run], t_of: dict[str, float]) -> dict[tuple[str, str], Key]:
    """For each node and side ("min", "max"): the run that sets it, among the
    runs of the node's own averaging time."""
    out = {}
    for k, n in enumerate(NODES):
        keys = [key for key in results if key[0] == t_of[n]]
        out[(n, "min")] = min(keys, key=lambda key: results[key].T[:, k].min())
        out[(n, "max")] = max(keys, key=lambda key: results[key].T[:, k].max())
    return out


def _extreme(run: Run, node: str, side: str) -> float:
    column = run.T[:, NODES.index(node)]
    return float(column.min() if side == "min" else column.max())


def extreme_values(results: dict[Key, Run], t_sets: list[dict[str, float]]) -> NDArray[np.float64]:
    """All envelope values [K], for comparing two states of the sweep."""
    return np.array(
        [
            _extreme(results[key], n, side)
            for t_of in t_sets
            for (n, side), key in extreme_keys(results, t_of).items()
        ]
    )


def refine_betas(
    results: dict[Key, Run],
    run: Callable[[Key], Run],
    t_sets: list[dict[str, float]],
) -> tuple[int, float]:
    """Halve the beta steps next to every extreme until they are no larger
    than BETA_STEP_MIN. A tolerance on the change alone would stop too early:
    when the extreme stays at the same beta after one halving, the change is
    zero while the steps around it are still wide. Returns the number of
    added runs and the change of the envelope in the last halving [K]."""
    added, change = 0, math.inf
    before = extreme_values(results, t_sets)
    while True:
        new: set[Key] = set()
        for t_of in t_sets:
            for t_avg, case, b in extreme_keys(results, t_of).values():
                bs = sorted({key[2] for key in results if key[:2] == (t_avg, case)})
                i = bs.index(b)
                for j in (i - 1, i + 1):
                    if 0 <= j < len(bs) and abs(bs[j] - b) > BETA_STEP_MIN + 1e-9:
                        new.add((t_avg, case, round(0.5 * (b + bs[j]), 3)))
        new -= results.keys()
        if not new:
            break  # all neighbouring steps are at most BETA_STEP_MIN
        for key in sorted(new):
            results[key] = run(key)
        added += len(new)
        after = extreme_values(results, t_sets)
        change = float(np.abs(after - before).max())
        before = after
    return added, change


def coarse_step_error(change_half: float, change_quarter: float) -> float:
    """Estimate the error at dt [K] from changes relative to that same step.

    For Q(h) = Q(0) + c h + O(h^2), Q(h) - Q(h/r) has leading term
    (1 - 1/r) c h. Keep the larger estimate. This is a convergence
    diagnostic, not a bound when a peak moves between time samples.
    """
    return max(2.0 * abs(change_half), (4.0 / 3.0) * abs(change_quarter))


def main(quick: bool = False, plot: str | None = None) -> dict[str, object]:
    t_start = time.perf_counter()
    inc = value("inclination")
    beta_list = betas(quick)
    if quick:
        print("PREVIEW ONLY: reduced beta coverage. Run without --quick for margins.")
    orbit0 = CircularOrbit(value("altitude"), 0.0)
    P = orbit0.period

    units: dict[float, UnitTables] = {}

    def unit(b: float) -> UnitTables:
        if b not in units:
            units[b] = unit_tables(CircularOrbit(value("altitude"), b))
        return units[b]

    t0 = time.perf_counter()
    for b in beta_list:
        unit(b)
    t_tables = (time.perf_counter() - t0) / len(beta_list)

    local, modal = time_constants(orbit0, unit(0.0))
    tau_sys = float(modal[0])
    print("## Time constants\n")
    print("| Node | local tau_i [s] | averaging time, conservative [s] | STEM rule [s] |")
    print("|---|---|---|---|")
    t_cons = {n: averaging_time(local[n]) for n in NODES}
    t_stem = {n: averaging_time(local[n], rule="stem") for n in NODES}
    for n in NODES:
        print(f"| {n} | {local[n]:.0f} | {t_cons[n]:.0f} | {t_stem[n]:.0f} |")
    print(f"\nModal time constants [s]: {', '.join(f'{x:.0f}' for x in modal)}")
    estimate = tau_sys / P * math.log(10.0 / TOL_PERIODIC)
    print(f"Slowest mode {tau_sys:.0f} s = {tau_sys / P:.2f} orbits; from a 10 K start error")
    print(f"about {estimate:.1f} orbits to reach {TOL_PERIODIC} K (limit {MAX_ORBITS}).\n")

    # one set of runs per averaging time needed; a node's envelope comes only
    # from the runs of its own averaging time
    t_sets = [t_cons, t_stem]
    needed = sorted(set(t_cons.values()) | set(t_stem.values()))
    envs = {t_avg: design_environments(inc, t_avg) for t_avg in needed}

    def run_at(key: Key, n: int) -> Run:
        t_avg, case, b = key
        table = case_table(unit(b), envs[t_avg][case])
        return periodic_run(table, P, n)

    n_steps = 180
    t0 = time.perf_counter()
    while True:
        results: dict[Key, Run] = {}
        for t_avg in needed:
            for b in beta_list:
                for case in CASES:
                    results[(t_avg, case, b)] = run_at((t_avg, case, b), n_steps)
        n_base = len(results)  # before the refinement

        def run_now(key: Key, n: int = n_steps) -> Run:
            return run_at(key, n)

        added, beta_change = refine_betas(results, run_now, t_sets)
        # Keep the same runs, nodes and sides for both comparisons with dt.
        extremes = [
            (key, node, side)
            for t_of in t_sets
            for (node, side), key in extreme_keys(results, t_of).items()
        ]
        setting = {key for key, _, _ in extremes}
        changes = []
        for factor in (2, 4):
            fine = {key: run_at(key, factor * n_steps) for key in setting}
            changes.append(
                max(
                    abs(_extreme(fine[key], n, side) - _extreme(results[key], n, side))
                    for key, n, side in extremes
                )
            )
        estimate = coarse_step_error(changes[0], changes[1])
        print(
            f"Time step P/{n_steps}: the extremes change by {changes[0]:.2f} K with "
            f"P/{2 * n_steps} and by {changes[1]:.2f} K with P/{4 * n_steps} "
            f"(runs that set the envelope). Estimated error at P/{n_steps}: {estimate:.2f} K."
        )
        if estimate < TOL_STEP:
            break
        if 2 * n_steps > MAX_STEPS:
            raise RuntimeError(
                f"time step not converged: {estimate:.2f} K >= {TOL_STEP} K at P/{n_steps}"
            )
        n_steps *= 2
    t_runs = time.perf_counter() - t0
    t1 = time.perf_counter()
    timed = run_at((needed[0], "hot_albedo", 0.0), 180)
    t_orbit = (time.perf_counter() - t1) / timed.orbits
    print(f"Using dt = P/{n_steps} = {P / n_steps:.1f} s.")
    note = "" if beta_change < TOL_BETA else f" (more than {TOL_BETA} K: not converged in beta)"
    print(
        f"Beta: {len(beta_list)} starting values ({n_base} runs), {added} runs added around "
        "the extremes; "
        f"the last halving changed the envelope by {beta_change:.2f} K{note}.\n"
    )

    def envelope(t_of: dict[str, float]) -> dict[str, tuple[float, str, float, float, str, float]]:
        keys = extreme_keys(results, t_of)
        out = {}
        for n in NODES:
            lo, hi = keys[(n, "min")], keys[(n, "max")]
            out[n] = (
                _extreme(results[lo], n, "min") - 273.15, lo[1], lo[2],
                _extreme(results[hi], n, "max") - 273.15, hi[1], hi[2],
            )  # fmt: skip
        return out

    cons, stem = envelope(t_cons), envelope(t_stem)
    limits = {
        **{f: (value("limit_long_face"), value("limit_long_face_max")) for f in LONG},
        **{f: (value("limit_end_face"), value("limit_end_face_max")) for f in END},
        "stack": (value("limit_stack"), value("limit_stack_max")),
        "battery": (value("limit_battery"), value("limit_battery_max")),
    }
    heading = "PREVIEW ONLY (reduced beta grid)" if quick else "Envelope"
    print(f"## {heading} (conservative averaging time, STEM rule in brackets)\n")
    print("| Node | T min [°C] | case, beta | margin | T max [°C] | case, beta | margin |")
    print("|---|---|---|---|---|---|---|")
    for n in NODES:
        lo, lo_case, lo_b, hi, hi_case, hi_b = cons[n]
        lim_lo, lim_hi = limits[n]
        cold_margin = "n/a" if quick else f"{lo - lim_lo:+.1f}"
        hot_margin = "n/a" if quick else f"{lim_hi - hi:+.1f}"
        print(
            f"| {n} | {lo:.1f} [{stem[n][0]:.1f}] | {lo_case}, {lo_b:g}° | {cold_margin} "
            f"| {hi:.1f} [{stem[n][3]:.1f}] | {hi_case}, {hi_b:g}° | {hot_margin} |"
        )
    orbits = [r.orbits for r in results.values()]
    residual = max(abs(r.energy_residual) for r in results.values())
    print(f"\nRuns: {len(results)}; orbits to periodic state: {min(orbits)} to {max(orbits)}.")
    print("±beta are mirror images (±y swapped); for a tie the first beta is listed.")
    print(f"Energy consistency of the last orbit (not a validation): worst {residual:.1e}.")
    print(
        f"Timing: load tables {t_tables:.2f} s per beta (4 unit tables), one orbit "
        f"(dt = P/180) {t_orbit:.3f} s, all runs {t_runs:.0f} s, total "
        f"{time.perf_counter() - t_start:.0f} s."
    )
    if plot:
        _plot(results, t_cons, plot, n_steps, quick)
    return {
        "envelope": cons,
        "preview": quick,
        "orbits": orbits,
        "residual": residual,
        "n_steps": n_steps,
        "betas": sorted({key[2] for key in results}),
    }


def _plot(
    results: dict[Key, Run], t_cons: dict[str, float], path: str, n_steps: int, quick: bool
) -> None:
    """Two panels: for each shown node, its hottest and its coldest periodic
    orbit (from the runs of its own averaging time); eclipse shaded when all
    curves of a panel share one beta."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('--plot needs matplotlib: python -m pip install -e ".[plot]"')
        return

    shown = {"+y": "#257de0", "stack": "#f47230", "battery": "#00b894"}  # node -> color
    text, grid = "#333333", "#e5e5e5"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, side in zip(axes, ("hot", "cold"), strict=True):
        betas: set[float] = set()
        ends: list[tuple[float, str]] = []
        for n, color in shown.items():
            k = NODES.index(n)
            keys = [key for key in results if key[0] == t_cons[n]]
            if side == "hot":
                key = max(keys, key=lambda key: results[key].T[:, k].max())
            else:
                key = min(keys, key=lambda key: results[key].T[:, k].min())
            betas.add(abs(key[2]))  # the shadow depends on |beta| only
            r = results[key]
            y = r.T[:, k] - 273.15
            label = f"{n} ({key[1]}, β = {key[2]:g}°)"
            ax.plot(r.t / 60, y, color=color, lw=2.0, label=label)
            ends.append((float(y[-1]), n))
        ends.sort()  # direct labels at the line ends, at least 5 K apart
        placed: list[float] = []
        for y_end, n in ends:
            y_end = max(y_end, placed[-1] + 5.0) if placed else y_end
            placed.append(y_end)
            ax.text(r.t[-1] / 60 + 1.5, y_end, n, color=text, fontsize=9, va="center")
        if len(betas) == 1:
            orbit = CircularOrbit(value("altitude"), betas.pop())
            shadow = orbit.eclipse_intervals(orbit.period)
            for t_in, t_out in shadow:
                ax.axvspan(t_in / 60, t_out / 60, color="#000000", alpha=0.07, lw=0)
            note = "shaded: eclipse" if shadow else "no eclipse at this β"
            ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right",
                    fontsize=8, color=text)  # fmt: skip
        title = "Hot: hottest orbit per node" if side == "hot" else "Cold: coldest orbit per node"
        ax.set_title(title, fontsize=10, color=text, loc="left")
        ax.set_xlabel("time from orbit noon [min]", color=text)
        ax.legend(fontsize=8, frameon=False, loc="best")
        ax.grid(color=grid, lw=0.8)
        ax.set_xlim(0, r.t[-1] / 60 + 12)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=text)
    axes[0].set_ylabel("temperature [°C]", color=text)
    prefix = "PREVIEW ONLY / " if quick else ""
    fig.suptitle(
        f"{prefix}3U CubeSat, 400 km, 51.6°, nadir pointing, NASA hot and cold "
        f"environments, {len({key[2] for key in results})} β angles\nperiodic orbits, "
        f"backward Euler, dt = P/{n_steps} (illustrative inputs, not a design result)",
        fontsize=10, color=text, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--quick",
        action="store_true",
        help="preview with five starting beta values and local refinement, no margins",
    )
    parser.add_argument("--plot", help="write a temperature plot to this file (needs matplotlib)")
    args = parser.parse_args()
    main(quick=args.quick, plot=args.plot)
