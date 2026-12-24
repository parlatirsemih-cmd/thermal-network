"""The 3U network with a split stack against the one with a single node (D-044)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cube  # noqa: E402
import cubesat_boards as boards  # noqa: E402
import cubesat_cases as cases  # noqa: E402
from cubesat_3u_data import value  # noqa: E402
from cubesat_interior import interior  # noqa: E402

from thermal_network import SIGMA, CircularOrbit, design_environments, net_heat  # noqa: E402

LENGTHS = tuple((unit, value(f"{unit}_length")) for unit in boards.UNITS)
POWER = cases.MODES[0].power


def test_the_split_keeps_the_totals() -> None:
    one, split = cube.capacitances(), boards.capacitances()
    assert sum(split.values()) == pytest.approx(sum(one.values()))
    assert split["payload"] / split["obc"] == pytest.approx(1.000 / 0.096)
    whole, parts = interior().links, interior(units=LENGTHS).links

    def to_stack(links: tuple[tuple[str, str, float], ...], face: str) -> float:
        return sum(R for a, b, R in links if a == face and b not in cube.FACES)

    for face in cube.FACES:
        assert to_stack(parts, face) == pytest.approx(to_stack(whole, face), rel=0.01)
    mounts = [
        link for link in boards.conductors() if link[0] in cube.END and link[1] in boards.UNITS
    ]
    assert mounts == [("-x", "payload", 0.3), ("+x", "magnetorquer", 0.3)]


def test_the_sides_of_the_units_add_up_to_the_sides_of_the_stack() -> None:
    """Views from coplanar strips, weighted with their area, give the view of the whole side."""
    F, parts = interior().F, interior(units=LENGTHS).F
    share = np.array([length for _, length in LENGTHS]) / value("stack_length")
    for side in range(4):
        strips = parts[[8 + 4 * unit + side for unit in range(len(LENGTHS))], :6]
        np.testing.assert_allclose(share @ strips, F[8 + side, :6], atol=3e-3)
    assert not parts[6:, 6:].any()  # convex
    # the strip at the end sees more of the end wall than the one next to it
    last = len(LENGTHS) - 1
    assert parts[8 + 4 * last, 0] > 2 * parts[8 + 4 * (last - 1), 0]


def test_stiff_gaps_give_back_the_single_node() -> None:
    """Same orbit, all units tied together: the network of cubesat_3u.py."""
    orbit = CircularOrbit(400e3, 20.0)
    env = design_environments(51.6, 1800.0)["cold_olr"]
    table = cube.case_table(cube.unit_tables(orbit), env, load_w=sum(POWER.values()))
    stiff = boards.Inputs(G_boards=1e4)
    split = cube.periodic_run(
        table, orbit.period, 180, nodes=boards.NODES,
        builder=lambda T0, q: boards.build(T0, q, power=POWER, params=stiff),
    )  # fmt: skip
    total = {"stack": sum(POWER[u] for u in boards.UNITS), "battery": POWER["battery"]}
    one = cube.periodic_run(
        table, orbit.period, 180, builder=lambda T0, q: cube.build(T0, q, power=total)
    )
    np.testing.assert_allclose(split.T[:, :6], one.T[:, :6], atol=0.05)
    for unit in boards.UNITS:
        np.testing.assert_allclose(split.T[:, boards.NODES.index(unit)], one.T[:, 6], atol=0.05)
    np.testing.assert_allclose(split.T[:, -1], one.T[:, 7], atol=0.05)


def test_heat_between_neighbours() -> None:
    """Only the transceiver is warm: hand sums over its two gaps and the panels."""
    T = dict.fromkeys(boards.NODES, 300.0) | {"transceiver": 330.0}
    m = boards.build(T, power={})
    q = dict(zip([n.name for n in m.nodes], net_heat(m, m.initial_temperatures()), strict=True))
    emission = SIGMA * (330.0**4 - 300.0**4)
    # 0.04 W/K and two grey plates of 9 x 9 cm with emittance 0.9
    gap = 0.04 * 30.0 + 0.09**2 / (2 / 0.9 - 1) * emission
    links = {frozenset((a, b)): R for a, b, R in interior(units=LENGTHS).links}
    for unit in ("obc", "magnetorquer"):
        around = links[frozenset(("transceiver", unit))] * emission
        assert q[unit] == pytest.approx(gap + around)
    assert q["payload"] < 0.2 * gap  # around the battery, by radiation only
    assert q["battery"] == pytest.approx(0.0, abs=1e-12)


def test_losses_become_heat_on_the_power_board() -> None:
    """4.25 W at the loads need 5.3125 W from the cells at an efficiency of 0.8 (D-053)."""
    power = boards.with_losses(cases.MODES[0].loads, 0.8)
    assert power["converter"] == pytest.approx(4.25 / 0.8 - 4.25)
    assert sum(power.values()) == pytest.approx(5.3125)
    assert {n: power[n] for n in cases.MODES[0].loads} == cases.MODES[0].loads
    with pytest.raises(ValueError, match="efficiency"):
        boards.with_losses({"obc": 1.0}, 0.0)


def test_electricity_only_moves_heat() -> None:
    """Whatever the cells deliver ends as heat inside, so the total does not change."""
    design = boards.Design(cells=0.6, rest="white", end_cells=0.5, end="hard")
    env = design_environments(51.6, 1800.0)["hot_combined"]
    u, params = cases.units("nadir", 30.0), design.inputs()

    def total(draw: float) -> float:
        table = cube.case_table(u, env, params=params, load_w=draw)
        return float(table.mean(table.t_start, table.t_end).sum()) + draw

    most = design.cell_output(u, env)
    assert total(0.0) == pytest.approx(total(0.5 * most)) == pytest.approx(total(most))


def test_cells_on_long_and_end_faces() -> None:
    """Output against a hand sum over the faces, and the optics of a mixed face."""
    assert boards.share(7, "+y") == pytest.approx(7 * 30.175 / 340.0)
    assert boards.share(2, "-x") == pytest.approx(2 * 30.175 / 100.0)
    design = boards.Design(cells=0.6, rest="white", end_cells=0.5, end="hard")
    env = design_environments(51.6, 1800.0)["cold_albedo"]
    u = cases.units("nadir", 30.0)
    by_hand = 0.0
    for face in cube.FACES:
        sun = u.solar[face] + env.albedo * u.albedo[face] + u.sza[face]
        mean = cube.LoadTable(u.times, {face: sun}).mean(0.0, float(u.times[-1]))
        by_hand += 0.30 * (0.6 if face in cube.LONG else 0.5) * env.solar_flux * float(mean[0])
    assert design.cell_output(u, env) == pytest.approx(by_hand)
    p = design.inputs()
    assert p.end_alpha == pytest.approx(0.5 * 0.86 + 0.5 * 0.90)
    with pytest.raises(ValueError, match="share"):
        cube.ThermalInputs(cells_end=0.5, end_alpha=0.1)


def test_standoffs_are_in_series_with_their_contacts() -> None:
    """Four rods of 6 mm and 7.37 W/(m K), 10 mm long, under a mount of 0.3 W/K."""
    rods = 4 * 7.3665 * np.pi / 4 * 0.006**2 / 0.010
    assert boards.standoffs(0.010) == pytest.approx(rods, rel=1e-4)
    params = boards.Design(standoff=0.010).inputs()
    assert params.G_payload == pytest.approx(1 / (1 / 0.3 + 1 / rods), rel=1e-4)
    assert params.G_mount == 0.3
    # half the contact resistance does not halve the resistance of the rods
    eased = boards.Design(standoff=0.010).inputs({"stack_resistance": 0.5}).G_payload
    assert eased == pytest.approx(1 / (0.5 / 0.3 + 1 / rods), rel=1e-4)


def test_the_payload_rule_applies_above_its_beta_only() -> None:
    design = boards.Design(payload_duty=0.5)
    hot = cases.MODES[0]
    for beta, payload in ((65.0, 2.0), (-65.0, 2.0), (65.25, 1.0), (-70.0, 1.0)):
        power = cases.power(hot, beta, design)
        assert power["payload"] == payload
        assert sum(power.values()) == pytest.approx((2.25 + payload) / 0.8)


def test_units_must_fill_the_stack() -> None:
    with pytest.raises(ValueError, match="length of the stack"):
        interior(units=(("a", 0.1), ("b", 0.1)))
    with pytest.raises(ValueError, match="G_boards"):
        boards.Inputs(G_boards=0.0)


def test_the_script_covers_every_mode_it_compares(capsys: pytest.CaptureFixture[str]) -> None:
    boards.main(steps=24)
    out = capsys.readouterr().out
    for mode in ("hot operating", "hot transmit", "cold operating", "cold survival"):
        assert out.count(f"| {mode} |") == 5  # one node and four conductances
