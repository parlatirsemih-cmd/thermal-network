"""Refine only the +y panel at the two cases setting its nominal extremes.

Keep its 128 s design environment, total heat capacity, incident power,
emitting area and joint conductance fixed. Each cell has its own radiosity.
Report extrema of the panel mean and of individual cells over the last
periodic orbit. The other five panels stay lumped (D-020).

    python experiments/cubesat_node_count.py [--steps 360] [--seed 2026] [--plot FILE.png]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as c  # noqa: E402
from cubesat_3u_data import value  # noqa: E402
from cubesat_interior import Link, interior, panel_names  # noqa: E402

from thermal_network import CircularOrbit, LoadTable, Model, design_environments  # noqa: E402


def panel_conductors(n: int) -> list[Link]:
    cells = panel_names(n)
    dx, dz = value("length") / n, value("width") / n
    k = value("al_conductivity")
    kt, kt_end = k * value("t_long_face"), k * value("t_end_face")
    # Half a cell, 1/n of the joint conductance, half the adjacent panel.
    rx = dx / (2 * kt * dz) + n / value("G_contact_short_edge") + value("width") / (2 * kt_end * dz)
    rz = dz / (2 * kt * dx) + n / value("G_contact_long_edge") + value("width") / (2 * kt * dx)
    links: list[Link] = []
    for p, name in enumerate(cells):
        i, j = divmod(p, n)
        if i == 0:
            links.append((name, "-x", 1 / rx))
        if i == n - 1:
            links.append((name, "+x", 1 / rx))
        else:
            links.append((name, cells[p + n], kt * dz / dx))
        if j == 0:
            links.append((name, "-z", 1 / rz))
        if j == n - 1:
            links.append((name, "+z", 1 / rz))
        else:
            links.append((name, cells[p + 1], kt * dx / dz))
    return links


def split_table(table: LoadTable, n: int) -> LoadTable:
    rows = dict(zip(table.names, table.values, strict=True))
    cell = rows.pop("+y") / (n * n)
    rows.update(dict.fromkeys(panel_names(n), cell))
    return LoadTable(table.times, rows)


def network(n: int, seed: int) -> tuple[tuple[str, ...], c.Builder]:
    cells = panel_names(n)
    nodes = (*c.NODES[:2], *cells, *c.NODES[3:])
    C = c.capacitances()
    C.update(dict.fromkeys(cells, C.pop("+y") / (n * n)))
    q = {"stack": value("stack_power"), "battery": value("battery_power")}
    G = [(a, b, g) for a, b, g in c.conductors() if "+y" not in (a, b)] + panel_conductors(n)
    R = [*interior(n, seed=seed).links, ("battery", "stack", c.battery_exchange_area())]
    for surface in c.outer_surfaces():
        names = cells if surface.node == "+y" else (surface.node,)
        R.extend((name, "space", surface.emissivity * surface.area / len(names)) for name in names)

    def build(T0: dict[str, float], extra: dict[str, float] | None = None) -> Model:
        m = Model()
        for name in nodes:
            m.add_node(name, C[name], T0[name], q.get(name, 0.0) + (extra or {}).get(name, 0.0))
        m.add_boundary("space", c.SPACE_T)
        for link in G:
            m.add_conductor(*link)
        for link in R:
            m.add_radiative_link(*link)
        return m

    return nodes, build


def plot_cells(
    path: str, fields: list[tuple[str, float, float, np.ndarray]], steps: int, seed: int
) -> None:
    """One simultaneous field at the instant of each local extreme."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, axes = plt.subplots(2, 1, figsize=(8, 7.9))
    fig.subplots_adjust(left=0.12, right=0.96, bottom=0.115, top=0.81, hspace=0.6)
    ink = "#162d42"
    fig.text(0.073, 0.944, "3U CubeSat   /   +y panel", fontsize=19, weight="bold", color=ink)
    fig.text(
        0.073,
        0.907,
        "Cell temperatures at the coldest and hottest local readings",
        fontsize=12,
        color=ink,
    )
    L, W = 1000 * value("length"), 1000 * value("width")
    for ax, (case, beta, phase, field) in zip(axes, fields, strict=True):
        cold = case.startswith("cold")
        colors = ["#124779", "#e6f5fa"] if cold else ["#fff1d2", "#9d2919"]
        cmap = LinearSegmentedColormap.from_list(case, colors)
        im = ax.imshow(
            field.T, origin="lower", extent=(0, L, 0, W), cmap=cmap, interpolation="nearest"
        )
        for (i, j), v in np.ndenumerate(field):
            color = "white" if (im.norm(v) < 0.5 if cold else im.norm(v) > 0.5) else ink
            ax.text(
                (i + 0.5) * L / 4,
                (j + 0.5) * W / 4,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                color=color,
            )
        ax.set_xticks(np.linspace(0, L, 5))
        ax.set_yticks(np.linspace(0, W, 5))
        ax.set_ylabel("z (mm)")
        ax.set_xlabel("x (mm)")
        ax.set_title(
            f"{case}   ·   β = {beta:g}°   ·   t/P = {phase:.3f}",
            loc="left",
            pad=10,
            color=ink,
            weight="bold",
            fontsize=11,
        )
        ax.set_title(f"Range  {np.ptp(field):.2f} K", loc="right", pad=10, color=ink, fontsize=11)
        ax.grid(color="white", linewidth=1.5)
        ax.tick_params(length=0, pad=5, colors=ink)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(
        0.073,
        0.025,
        "Illustrative model   ·   °C, separate colour scales   ·   "
        f"128 s environment   ·   P/{steps}   ·   seed {seed}",
        fontsize=9,
        color=ink,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(steps: int, seed: int, plot: str | None = None) -> None:
    fields = []
    envs = design_environments(value("inclination"), 128.0)
    print(f"+y, 128 s, P/{steps}, seed {seed}, 200000 rays per surface")
    print(
        "| Case | Grid | Mean extreme °C | Cell extreme °C | delta mean K | delta cell K "
        "| Max spread K | Orbits | Energy residual |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for case, beta in zip(("cold_olr", "hot_olr"), (0.0, max(c.betas(quick=True))), strict=True):
        orbit = CircularOrbit(value("altitude"), beta)
        table = c.case_table(c.unit_tables(orbit), envs[case])
        extreme = np.min if case.startswith("cold") else np.max
        for n in (1, 2, 4):
            nodes, build = network(n, seed)
            run = c.periodic_run(
                split_table(table, n), orbit.period, steps, nodes=nodes, builder=build
            )
            panel = run.T[:, [nodes.index(f) for f in panel_names(n)]] - 273.15
            mean, cell = extreme(panel.mean(axis=1)), extreme(panel)
            if plot and n == 4:
                row = int(np.argwhere(panel == cell)[0, 0])
                fields.append((case, beta, run.t[row] / orbit.period, panel[row].reshape(n, n)))
            if n == 1:
                base = mean
            print(
                f"| {case} {beta:g}° | {n}×{n} | {mean:.3f} | {cell:.3f} "
                f"| {mean - base:+.3f} | {cell - base:+.3f} | {np.ptp(panel, axis=1).max():.3f} "
                f"| {run.orbits} | {abs(run.energy_residual):.1e} |"
            )

    if plot:
        plot_cells(plot, fields, steps, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--plot", help="4×4 field snapshots (requires matplotlib)")
    args = parser.parse_args()
    main(args.steps, args.seed, args.plot)
