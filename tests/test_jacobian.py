"""Unit tests for jacobian, checked against net_heat."""

from collections.abc import Callable

import numpy as np
import pytest
from models import make_complex_model, make_mixed_model
from numpy.typing import NDArray

from thermal_network import SIGMA, Model, jacobian, net_heat, solve_steady

MODELS: dict[str, Callable[[], Model]] = {
    "mixed": make_mixed_model,
    "complex": make_complex_model,
}

# Central differences: truncation ~ h^2 F''' and rounding ~ eps |F| / h balance
# at h ~ eps^(1/3) * T, i.e. ~2e-3 K at 300 K, with an error of order eps^(2/3)
# (~1e-11) relative to the size of the terms in F.
H_REL = np.finfo(np.float64).eps ** (1.0 / 3.0)


def central_difference_jacobian(m: Model, T: NDArray[np.float64]) -> NDArray[np.float64]:
    J = np.empty((m.n_nodes, m.n_nodes))
    for k in range(m.n_nodes):
        h = H_REL * max(1.0, abs(T[k]))
        T_plus, T_minus = T.copy(), T.copy()
        T_plus[k] += h
        T_minus[k] -= h
        # Divide by the step that was actually taken, not by the nominal 2h.
        J[:, k] = (net_heat(m, T_plus) - net_heat(m, T_minus)) / (T_plus[k] - T_minus[k])
    return J


def random_temperatures(m: Model, seed: int) -> NDArray[np.float64]:
    return np.random.default_rng(seed).uniform(3.0, 500.0, m.n_nodes)


def linked_pairs(m: Model) -> NDArray[np.bool_]:
    """True where i == k or nodes i and k share at least one link."""
    linked = np.eye(m.n_nodes, dtype=np.bool_)
    for link in [*m.conductors, *m.radiative_links]:
        ia, ib = m.index(link.a), m.index(link.b)
        linked[ia, ib] = linked[ib, ia] = True
    return linked


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", MODELS)
def test_matches_central_differences(name: str, seed: int) -> None:
    m = MODELS[name]()
    T = random_temperatures(m, seed)

    # The expected error is ~1e-11 relative to the terms in F (hundreds of W),
    # so a few 1e-9 W/K absolute; 1e-7 leaves a wide margin while any real
    # mistake (a sign, a missing factor 4, a wrong index) is O(1e-2) or larger.
    np.testing.assert_allclose(
        jacobian(m, T), central_difference_jacobian(m, T), rtol=1e-7, atol=1e-7
    )


@pytest.mark.parametrize("seed", range(5))
def test_unlinked_pairs_are_exactly_zero(seed: int) -> None:
    """The sparsity pattern of J is the link structure of the network."""
    m = make_complex_model()
    J = jacobian(m, random_temperatures(m, seed))
    linked = linked_pairs(m)

    assert (~linked).sum() == 8  # 4 unlinked pairs (see make_complex_model), both ways
    np.testing.assert_array_equal(J[~linked], 0.0)
    assert np.all(J[linked] != 0.0)


@pytest.mark.parametrize("seed", range(5))
def test_columns_sum_to_zero(seed: int) -> None:
    """d/dT_k of sum(net_heat) = 0, since that sum is the constant total load."""
    m = make_complex_model()
    J = jacobian(m, random_temperatures(m, seed))

    np.testing.assert_allclose(J.sum(axis=0), 0.0, rtol=0, atol=1e-12)


def test_wrong_shape_rejected() -> None:
    m = make_mixed_model()
    with pytest.raises(ValueError, match="shape"):
        jacobian(m, np.array([300.0, 290.0]))


def test_mixed_network_can_have_complex_modes() -> None:
    """Theory note 3: with radiation J is not symmetric, and C^-1 J can have
    complex eigenvalues. Three nodes of 1 J/K, steady at 400, 200 and 300 K
    (loads chosen for that), linked by conduction and one radiative link."""
    m = Model()
    for name, T0, q in (("a", 400.0, 46.23), ("b", 200.0, 21.02), ("c", 300.0, 41.58)):
        m.add_node(name, capacitance=1.0, T0=T0, q=q)
    m.add_boundary("s", T=3.0)
    for name, G in (("a", 0.09), ("b", 0.16), ("c", 0.14)):
        m.add_conductor(name, "s", G)
    m.add_conductor("a", "c", 0.03)
    m.add_conductor("b", "c", 0.03)
    m.add_radiative_link("a", "b", 0.01 / (4.0 * SIGMA * 200.0**3))
    T = solve_steady(m)
    np.testing.assert_allclose(T[:3], [400.0, 200.0, 300.0], atol=1e-6)
    lam = np.sort_complex(np.linalg.eigvals(jacobian(m, T)[:3, :3]))
    np.testing.assert_allclose(lam, [-0.231215 - 0.017975j, -0.231215 + 0.017975j, -0.137570],
                               atol=1e-6)  # fmt: skip
