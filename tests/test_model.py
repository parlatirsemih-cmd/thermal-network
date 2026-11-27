"""Tests for model construction and input validation."""

import math

import numpy as np
import pytest

from thermal_network import Model


def make_chain() -> Model:
    m = Model()
    m.add_node("heater", capacitance=100.0, T0=300.0, q=5.0)
    m.add_node("plate", capacitance=200.0, T0=290.0)
    m.add_boundary("sink", T=280.0)
    m.add_conductor("heater", "plate", G=1.0)
    m.add_radiative_link("plate", "sink", R=0.01)
    return m


def test_index_follows_insertion_order() -> None:
    m = make_chain()
    assert [m.index(n) for n in ("heater", "plate", "sink")] == [0, 1, 2]
    assert m.n_nodes == 3


def test_arrays() -> None:
    m = make_chain()
    np.testing.assert_array_equal(m.initial_temperatures(), [300.0, 290.0, 280.0])
    np.testing.assert_array_equal(m.loads(), [5.0, 0.0, 0.0])
    np.testing.assert_array_equal(m.boundary_mask(), [False, False, True])
    C = m.capacitances()
    assert C[:2].tolist() == [100.0, 200.0]
    assert math.isinf(C[2])


def test_duplicate_name_rejected() -> None:
    m = make_chain()
    with pytest.raises(ValueError, match="duplicate"):
        m.add_node("plate", capacitance=1.0, T0=300.0)


def test_unknown_node_rejected() -> None:
    m = make_chain()
    with pytest.raises(KeyError, match="unknown node"):
        m.add_conductor("heater", "nowhere", G=1.0)


def test_self_link_rejected() -> None:
    m = make_chain()
    with pytest.raises(ValueError, match="different nodes"):
        m.add_radiative_link("plate", "plate", R=0.1)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_non_positive_or_non_finite_conductance_rejected(bad: float) -> None:
    m = make_chain()
    with pytest.raises(ValueError):
        m.add_conductor("heater", "plate", G=bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf])
def test_bad_capacitance_rejected(bad: float) -> None:
    m = Model()
    with pytest.raises(ValueError):
        m.add_node("n", capacitance=bad, T0=300.0)


def test_negative_temperature_rejected() -> None:
    # Most likely a value in degC by mistake.
    m = Model()
    with pytest.raises(ValueError, match="kelvin"):
        m.add_node("n", capacitance=1.0, T0=-20.0)
    with pytest.raises(ValueError, match="kelvin"):
        m.add_boundary("b", T=-270.0)


def test_zero_kelvin_boundary_allowed() -> None:
    # Idealised deep-space sink, used by the radiative cooling analytic case.
    m = Model()
    m.add_boundary("space", T=0.0)
