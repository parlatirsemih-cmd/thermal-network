"""Unit tests for net_heat, independent of the solvers."""

import numpy as np
import pytest

from thermal_network import SIGMA, Model, net_heat

T_SPACE = 3.0  # K


def make_mixed_model() -> Model:
    """Same network as V-03: heater -G- radiator -R- space."""
    m = Model()
    m.add_node("heater", capacitance=1.0, T0=300.0, q=10.0)
    m.add_node("radiator", capacitance=1.0, T0=300.0)
    m.add_boundary("space", T=T_SPACE)
    m.add_conductor("heater", "radiator", G=1.0)
    m.add_radiative_link("radiator", "space", R=0.01)
    return m


def test_hand_calculated_mixed_case() -> None:
    m = make_mixed_model()
    T = np.array([300.0, 290.0, T_SPACE])
    rad = SIGMA * 0.01 * (290.0**4 - T_SPACE**4)  # radiator -> space [W]

    Q = net_heat(m, T)

    expected = [10.0 + 1.0 * (290.0 - 300.0), 1.0 * (300.0 - 290.0) - rad, rad]
    np.testing.assert_allclose(Q, expected, rtol=0, atol=1e-12)
    # Rounded values worked out by hand.
    assert Q[1] == pytest.approx(5.9895, abs=1e-4)
    assert Q[2] == pytest.approx(4.0105, abs=1e-4)


def test_link_orientation_does_not_matter() -> None:
    """A link defined as (a, b) or as (b, a) is the same physical link."""
    reverse = Model()
    reverse.add_node("heater", capacitance=1.0, T0=300.0, q=10.0)
    reverse.add_node("radiator", capacitance=1.0, T0=300.0)
    reverse.add_boundary("space", T=T_SPACE)
    reverse.add_conductor("radiator", "heater", G=1.0)
    reverse.add_radiative_link("space", "radiator", R=0.01)
    T = np.array([300.0, 290.0, T_SPACE])

    np.testing.assert_allclose(
        net_heat(reverse, T), net_heat(make_mixed_model(), T), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("seed", range(5))
def test_sum_equals_total_load_for_any_temperatures(seed: int) -> None:
    """Every link takes from one end what it gives to the other."""
    m = make_mixed_model()
    m.add_node("box", capacitance=1.0, T0=300.0, q=-2.5)
    m.add_boundary("base", T=280.0)
    m.add_conductor("box", "heater", G=0.3)
    m.add_conductor("box", "base", G=2.0)
    m.add_radiative_link("box", "radiator", R=0.02)
    m.add_radiative_link("heater", "space", R=0.005)
    m.add_conductor("heater", "radiator", G=0.7)  # parallel link, adds up

    T = np.random.default_rng(seed).uniform(3.0, 500.0, m.n_nodes)

    assert net_heat(m, T).sum() == pytest.approx(m.loads().sum(), abs=1e-9)


def test_isothermal_without_loads_is_zero() -> None:
    m = Model()
    m.add_node("a", capacitance=1.0, T0=300.0)
    m.add_node("b", capacitance=1.0, T0=300.0)
    m.add_boundary("c", T=300.0)
    m.add_conductor("a", "b", G=1.0)
    m.add_conductor("b", "c", G=2.0)
    m.add_radiative_link("a", "c", R=0.01)

    np.testing.assert_array_equal(net_heat(m, np.full(3, 300.0)), np.zeros(3))


def test_input_is_not_modified() -> None:
    m = make_mixed_model()
    T = np.array([300.0, 290.0, T_SPACE])
    T_before = T.copy()

    Q = net_heat(m, T)

    np.testing.assert_array_equal(T, T_before)
    assert Q is not T


def test_wrong_shape_rejected() -> None:
    m = make_mixed_model()
    with pytest.raises(ValueError, match="shape"):
        net_heat(m, np.array([300.0, 290.0]))
