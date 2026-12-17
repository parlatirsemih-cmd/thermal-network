"""Radiosity exchange factors (V-16, D-024)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from models import (
    V14_EPS1,
    V14_EPS2,
    V14_R1,
    V14_R2,
    V16_TOL,
    V16C_T,
    V16C_T_SPACE,
    box_areas,
    expected_v16b,
    radiosity_net_heat,
    v16b_inputs,
    v16c_inputs,
)

from thermal_network import SIGMA, Model, box_view_factors, grey_body_R, net_heat, solve_steady
from thermal_network.radiosity import add_enclosure, radiosity_R


def test_concentric_spheres_match_two_surface_formula() -> None:
    """V-16a: the outer sphere sees itself (F_22 = 1 - A1/A2)."""
    A1, A2 = 4 * math.pi * V14_R1**2, 4 * math.pi * V14_R2**2
    F = np.array([[0.0, 1.0], [A1 / A2, 1.0 - A1 / A2]])
    R, R_space = radiosity_R([A1, A2], [V14_EPS1, V14_EPS2], F)
    expected = grey_body_R(V14_EPS1, A1, V14_EPS2, A2, 1.0)
    assert R[0, 1] == pytest.approx(expected, rel=V16_TOL)
    assert np.all(R_space == 0.0)


def test_reradiating_walls_match_three_surface_network() -> None:
    """V-16b: plates linked only through each other and the reradiating walls."""
    R, R_space = radiosity_R(*v16b_inputs())
    assert R[0, 1] == pytest.approx(expected_v16b(), rel=V16_TOL)
    assert R[0, 2] == 0.0 and R[1, 2] == 0.0  # eps = 0: no net exchange with the walls
    assert np.all(R_space == 0.0)


def test_links_reproduce_radiosity_solution_with_an_opening() -> None:
    """V-16c: net heats from the links equal the radiosity equations solved
    directly, for an enclosure with one end open to space."""
    A, eps, F = v16c_inputs()
    T = np.array(V16C_T)
    R, R_space = radiosity_R(A, eps, F)
    T4 = T**4
    q_links = SIGMA * (
        (R * (T4[:, None] - T4[None, :])).sum(axis=1) + R_space * (T4 - V16C_T_SPACE**4)
    )
    q_direct = radiosity_net_heat(A, eps, F, T, V16C_T_SPACE)
    assert np.allclose(q_links, q_direct, rtol=V16_TOL, atol=V16_TOL * np.abs(q_direct).max())
    assert np.all(R_space > 0.0)  # every face sees the opening


def test_empty_3u_box_numbers_of_d020() -> None:
    """The radiosity values quoted in D-020 (eps = 0.86), in cm^2."""
    dims = (0.1, 0.1, 0.34)
    R, _ = radiosity_R(box_areas(*dims), [0.86] * 6, box_view_factors(*dims))
    assert R[2, 3] * 1e4 == pytest.approx(91.5, abs=0.05)  # opposite long faces
    assert R[2, 0] * 1e4 == pytest.approx(74.3, abs=0.05)  # adjacent long faces
    assert R[2, 4] * 1e4 == pytest.approx(20.6, abs=0.05)  # long face to end face


def test_black_surfaces_give_area_times_view_factor() -> None:
    dims = (0.2, 0.5, 1.3)
    A, F = box_areas(*dims), box_view_factors(*dims)
    keep = [0, 1, 2, 3, 4]  # one end open
    A, F = A[keep], F[np.ix_(keep, keep)]
    R, R_space = radiosity_R(A, np.ones(5), F)
    assert np.allclose(R, A[:, None] * F, rtol=1e-12, atol=0.0)
    assert np.allclose(R_space, A * (1.0 - F.sum(axis=1)), rtol=1e-12)


def test_single_surface_sees_only_space() -> None:
    """eps A, the same as Surface.add_to."""
    R, R_space = radiosity_R([2.0], [0.6], [[0.0]])
    assert R.shape == (1, 1) and R[0, 0] == 0.0
    assert R_space[0] == pytest.approx(1.2, rel=1e-15)


def test_symmetry_and_no_emission() -> None:
    A, eps, F = v16c_inputs()
    R, _ = radiosity_R(A, eps, F)
    assert np.array_equal(R, R.T)
    assert np.all(np.diag(R) == 0.0)
    R0, Rs0 = radiosity_R(A, np.zeros(5), F)
    assert not R0.any() and not Rs0.any()


def test_add_enclosure_in_a_steady_solve() -> None:
    """A heater plate in the plate-walls box: the steady temperatures satisfy
    the radiosity equations (heater emits q, the cold plate absorbs it)."""
    A, eps, F = v16b_inputs()
    m = Model()
    m.add_node("hot", capacitance=1.0, T0=300.0, q=5.0)
    m.add_boundary("cold", T=250.0)
    m.add_boundary("walls", T=270.0)  # any value: with eps = 0 it has no links
    links = add_enclosure(m, ["hot", "cold", "walls"], A, eps, F)
    assert len(links) == 1  # the reradiating walls get no links
    T = solve_steady(m)
    T_hot = T[m.index("hot")]
    q = radiosity_net_heat(A, eps, F, np.array([T_hot, 250.0, 270.0]), 3.0)
    assert q[0] == pytest.approx(5.0, rel=1e-9)
    assert q[1] == pytest.approx(-5.0, rel=1e-9)


def test_add_enclosure_needs_space_for_an_opening() -> None:
    A, eps, F = v16c_inputs()
    m = Model()
    names = ["a", "b", "c", "d", "e"]
    for name in names:
        m.add_node(name, capacitance=1.0, T0=300.0)
    with pytest.raises(ValueError, match="space"):
        add_enclosure(m, names, A, eps, F)
    m.add_boundary("space", T=3.0)
    links = add_enclosure(m, names, A, eps, F, space="space")
    assert len(links) == 10 + 5  # all pairs, and each face to space


@pytest.mark.parametrize(
    ("areas", "eps", "F", "match"),
    [
        ([1.0, 1.0], [0.5, 0.5], [[0.0, 1.1], [1.1, 0.0]], "sums to"),
        ([1.0, 2.0], [0.5, 0.5], [[0.0, 0.5], [0.5, 0.0]], "reciprocal"),
        ([1.0, 1.0], [0.5, 1.5], [[0.0, 0.5], [0.5, 0.0]], "emissivities"),
        ([1.0, 0.0], [0.5, 0.5], [[0.0, 0.5], [0.5, 0.0]], "areas"),
        ([1.0, 1.0], [0.5, 0.5], [[0.0, -0.1], [-0.1, 0.0]], "view factors"),
        ([1.0, 1.0], [0.5, 0.5], [[0.0, 0.5]], "need"),
    ],
)
def test_rejects_bad_input(
    areas: list[float], eps: list[float], F: list[list[float]], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        radiosity_R(areas, eps, F)


@pytest.mark.parametrize(
    "dims",
    [(1.0, 1.0, 1.0), (0.1, 0.1, 0.34), (0.2, 0.5, 1.3), (3.0, 0.1, 0.7), (1.0, 2.0, 3.0)],
)
def test_closed_boxes_need_no_space(dims: tuple[float, float, float]) -> None:
    """Row sums of 1 - 1e-16 are rounding, not an opening (found in review:
    the cube and four of six other boxes asked for space=)."""
    A, F = box_areas(*dims), box_view_factors(*dims)
    R, R_space = radiosity_R(A, [0.8] * 6, F)
    assert np.all(R_space == 0.0)
    m = Model()
    names = ["a", "b", "c", "d", "e", "f"]
    for name in names:
        m.add_node(name, capacitance=1.0, T0=300.0)
    assert len(add_enclosure(m, names, A, [0.8] * 6, F)) == 15


def test_surfaces_on_one_node() -> None:
    """Two plates that see only a common wall still exchange through
    reflections (R > 0). On one node that exchange is internal and is left
    out, exactly: the net heats equal the full radiosity solution with both
    plates at the node's temperature."""
    A = np.array([1.0, 1.0, 2.0])
    F = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.5, 0.5, 0.0]])
    eps = np.array([0.8, 0.6, 0.7])
    R, _ = radiosity_R(A, eps, F)
    assert R[0, 1] > 0.0
    m = Model()
    m.add_node("plates", capacitance=1.0, T0=350.0)
    m.add_boundary("wall", T=280.0)
    links = add_enclosure(m, ["plates", "plates", "wall"], A, eps, F)
    assert len(links) == 1  # one summed link plates-wall, none plates-plates
    T = m.initial_temperatures()
    q = radiosity_net_heat(A, eps, F, np.array([350.0, 350.0, 280.0]), 3.0)
    Q = net_heat(m, T)  # heat into each node
    assert Q[m.index("plates")] == pytest.approx(-(q[0] + q[1]), rel=1e-12)


def test_surface_on_the_space_node() -> None:
    """A surface may sit on the space node itself. Its pair link and the
    open-part link of the other surface join the same two nodes and must
    become one link, whatever the alphabetical order of the names."""
    A = np.array([1.0, 1.0])
    F = np.array([[0.0, 0.4], [0.4, 0.0]])
    eps = np.array([0.8, 0.6])
    for plate, space in (("zz", "aaa"), ("aaa", "zz")):
        m = Model()
        m.add_node(plate, capacitance=1.0, T0=350.0)
        m.add_boundary(space, T=3.0)
        links = add_enclosure(m, [plate, space], A, eps, F, space=space)
        assert len(links) == 1
        R, R_space = radiosity_R(A, eps, F)
        T = m.initial_temperatures()
        Q = net_heat(m, T)
        expected = SIGMA * (R[0, 1] + R_space[0]) * (3.0**4 - 350.0**4)
        assert Q[m.index(plate)] == pytest.approx(expected, rel=1e-12)


def test_perfect_reflector_has_no_links() -> None:
    """eps = 0: the surface reflects everything and neither emits nor
    absorbs, so every link of it is exactly zero (R_ij = A_i eps_i B_ij);
    rounding residues of 1e-16 m^2 must not become links."""
    A, eps, F = [1.0, 1.0], [0.0, 0.8], [[0.0, 0.1], [0.1, 0.0]]
    R, R_space = radiosity_R(A, eps, F)
    assert R[0, 1] == 0.0 and R[1, 0] == 0.0 and R_space[0] == 0.0
    m = Model()
    m.add_node("mirror", capacitance=1.0, T0=300.0, q=1.0)
    m.add_boundary("body", T=300.0)
    m.add_boundary("space", T=3.0)
    links = add_enclosure(m, ["mirror", "body"], A, eps, F, space="space")
    assert [(link.a, link.b) for link in links] == [("body", "space")]


def test_small_emissivity_is_kept() -> None:
    """Only eps = 0 is cut: a small real emissivity keeps its small links."""
    R, R_space = radiosity_R([1.0, 1.0], [1e-6, 0.8], [[0.0, 0.1], [0.1, 0.0]])
    assert R[0, 1] > 0.0 and R_space[0] > 0.0


def test_closed_group_of_reflectors_is_rejected() -> None:
    """Reflectors that see only each other trap radiation that nothing can
    absorb: the system is singular. A clear error names them."""
    F = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="surfaces 0, 1"):
        radiosity_R([1.0, 1.0, 1.0], [0.0, 0.0, 1.0], F)


def test_failed_add_enclosure_leaves_the_model_unchanged() -> None:
    """All names are checked before the first link is added."""
    m = Model()
    m.add_node("a", capacitance=1.0, T0=300.0)
    m.add_node("b", capacitance=1.0, T0=300.0)
    F = [[0.0, 0.4], [0.4, 0.0]]
    with pytest.raises(KeyError, match="missing"):
        add_enclosure(m, ["a", "b"], [1.0, 1.0], [1.0, 1.0], F, space="missing")
    with pytest.raises(KeyError, match="nobody"):
        add_enclosure(m, ["a", "nobody"], [1.0, 1.0], [1.0, 1.0], F, space=None)
    assert m.radiative_links == []


def test_closed_mirrors_rejected_even_without_other_surfaces() -> None:
    with pytest.raises(ValueError, match="surfaces 0, 1"):
        radiosity_R([1.0, 1.0], [0.0, 0.0], [[0.0, 1.0], [1.0, 0.0]])


def test_open_mirrors_still_exchange_no_heat() -> None:
    # Only the second mirror sees space. The first can reach it by reflection.
    R, R_space = radiosity_R([1.0, 2.0], [0.0, 0.0], [[0.0, 1.0], [0.5, 0.0]])
    assert not R.any() and not R_space.any()
