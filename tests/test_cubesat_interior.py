"""Verification of the 3U interior and the +y panel study (D-020, V-20)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from models import V20_TOL, v20_expected

from thermal_network import SIGMA, LoadTable, Model, net_heat

root = Path(__file__).parents[1]
sys.path.insert(0, str(root / "examples"))
sys.path.insert(0, str(root / "experiments"))
import cubesat_3u as c  # noqa: E402
import cubesat_node_count as study  # noqa: E402
from cubesat_3u_data import DATA, ILLUSTRATIVE, Datum, value  # noqa: E402
from cubesat_face_radiation import legacy_links  # noqa: E402
from cubesat_interior import interior, panel_names  # noqa: E402


def test_v20_stack_to_facing_walls() -> None:
    views = interior().F[6:, :6].diagonal()
    np.testing.assert_allclose(views, v20_expected(), atol=V20_TOL, rtol=0)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_closed_interior(n: int) -> None:
    scene = interior(n)
    A = np.array([s.area for s in scene.surfaces])
    F = scene.F
    AF = A[:, None] * F
    np.testing.assert_allclose(AF, AF.T, atol=1e-13, rtol=0)
    np.testing.assert_allclose(F.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    assert np.min(F) >= 0 and not F.flags.writeable
    assert not F[-6:, -6:].any()  # convex stack
    assert not F[2 : 2 + n * n, 2 : 2 + n * n].any()  # coplanar cells
    assert AF[:-6, -6:].sum() == pytest.approx(0.0928, abs=1e-12)
    assert A[:-6].sum() == pytest.approx(0.156)
    for i, normal in enumerate(c.FACES.values()):
        np.testing.assert_allclose(scene.surfaces[-6 + i].normal, normal)
    for name, s in zip(scene.names[:-6], scene.surfaces[:-6], strict=True):
        np.testing.assert_allclose(s.normal, -np.array(c.FACES[name[:2]]))


def test_grouped_links_reproduce_surface_powers() -> None:
    """Different incident powers on each of the six isothermal stack faces."""
    scene = interior()
    T = np.array([240.0, 300.0, 270.0, 285.0, 320.0, 250.0, 295.0])
    eps = value("inner_eps")
    F = scene.F
    T_faces = np.r_[T[:6], np.repeat(T[-1], 6)]
    J = np.linalg.solve(np.eye(12) - (1 - eps) * F, eps * SIGMA * T_faces**4)
    q = np.array([r.area for r in scene.surfaces]) * (F @ J - J)
    m = Model()
    for name in (*c.FACES, "stack"):
        m.add_node(name, 1.0, 280.0)
    for link in scene.links:
        m.add_radiative_link(*link)
    np.testing.assert_allclose(net_heat(m, T), np.r_[q[:6], q[6:].sum()], atol=1e-12, rtol=0)
    assert abs(net_heat(m, T).sum()) < 1e-12
    assert len({(a, b) for a, b, _ in scene.links}) == len(scene.links) == 21


def test_only_exterior_sees_space_and_no_legacy_links() -> None:
    m = c.build(dict.fromkeys(c.NODES, 280.0))
    links = [(r.a, r.b, r.R) for r in m.radiative_links if r.b != "space"]
    # the pack radiates to the stack only: 0.75 * (2 * 0.09 * 0.09 + 4 * 0.09 * 0.02) m^2
    assert links == [*interior().links, ("battery", "stack", pytest.approx(0.01755))]
    assert len(legacy_links()) == 6
    assert not set(links).intersection(legacy_links())
    exterior = [(r.a, r.R) for r in m.radiative_links if r.b == "space"]
    assert exterior == [(s.node, s.emissivity * s.area) for s in c.outer_surfaces()]


def test_cache_respects_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    assert interior() is interior()
    monkeypatch.setitem(DATA, "stack_size", Datum(value("width"), ILLUSTRATIVE))
    with pytest.raises(ValueError, match="fit strictly"):
        interior()


def test_single_cell_matches_nominal_network() -> None:
    nodes, build = study.network(1, 2026)
    assert nodes == c.NODES
    T0 = dict.fromkeys(nodes, 280.0)
    extra = {"+y": 5.0}
    model, reference = build(T0, extra), c.build(T0, extra)
    T = np.linspace(240.0, 330.0, model.n_nodes)
    np.testing.assert_allclose(net_heat(model, T), net_heat(reference, T), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(model.capacitances(), reference.capacitances())


@pytest.mark.parametrize("n", [2, 4])
def test_refinement_preserves_inputs_and_edge_contacts(n: int) -> None:
    nodes, build = study.network(n, 2026)
    cells = panel_names(n)
    m = build(dict.fromkeys(nodes, 280.0))
    assert m.n_nodes == 8 + n * n
    assert m.capacitances()[:-1].sum() == pytest.approx(sum(c.capacitances().values()))
    assert m.loads().sum() == pytest.approx(2.3)
    assert sum(r.R for r in m.radiative_links if r.b == "space" and r.a in cells) == pytest.approx(
        value("cell_eps") * c.area("+y")
    )
    t = LoadTable([0, 1, 1, 2], {"+y": [1, 2, 3, 4], "-x": [4, 4, 0, 0]})
    split = study.split_table(t, n)
    np.testing.assert_array_equal(split.times, t.times)
    np.testing.assert_allclose(split.values.sum(axis=0), t.values.sum(axis=0))
    links = study.panel_conductors(n)
    assert len(links) == 4 * n + 2 * n * (n - 1)
    for edge in ("+x", "-x", "+z", "-z"):
        assert sum(b == edge for _, b, _ in links) == n
    # Strip the two half-plate resistances from each path and sum the
    # remaining parallel joint conductances along each complete edge.
    k = value("al_conductivity")
    L, W = value("length"), value("width")
    t1, t2 = value("t_long_face"), value("t_end_face")
    for edge, plate, contact in [
        ("+x", (L / t1 + n * W / t2) / (2 * k * W), "G_contact_short_edge"),
        ("+z", (1 + n) * W / (2 * k * t1 * L), "G_contact_long_edge"),
    ]:
        joint = sum(1 / (1 / g - plate) for _, b, g in links if b == edge)
        assert joint == pytest.approx(value(contact))


def test_refined_links_match_add_enclosure() -> None:
    """Compare the precomputed matrix reduction to the public model builder."""
    from thermal_network import add_enclosure

    scene = interior(4)
    model = Model()
    for name in dict.fromkeys(scene.names):
        model.add_node(name, 1.0, 280.0)
    links = add_enclosure(
        model,
        scene.names,
        [f.area for f in scene.surfaces],
        [value("inner_eps")] * len(scene.names),
        scene.F,
    )
    actual = {frozenset((a, b)): r for a, b, r in scene.links}
    expected = {frozenset((r.a, r.b)): r.R for r in links}
    assert actual == pytest.approx(expected, abs=1e-14)


@pytest.mark.parametrize(
    ("case", "beta", "expected"), [("cold_olr", 0.0, -38.760), ("hot_olr", 70.218, 64.678)]
)
def test_nominal_panel_extremes(case: str, beta: float, expected: float) -> None:
    """Regression only. The V-20 reference is independent of these temperatures."""
    orbit = c.CircularOrbit(value("altitude"), beta)
    env = c.design_environments(value("inclination"), 128.0)[case]
    cold = case.startswith("cold")
    table = c.case_table(c.unit_tables(orbit), env)
    run = c.periodic_run(table, orbit.period, 360)
    panel = run.T[:, c.NODES.index("+y")] - 273.15
    assert (panel.min() if cold else panel.max()) == pytest.approx(expected, abs=0.01)
