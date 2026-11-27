"""Unit tests for jacobian, checked against net_heat."""

from collections.abc import Callable

import numpy as np
import pytest
from models import make_complex_model, make_mixed_model
from numpy.typing import NDArray

from thermal_network import Model, jacobian, net_heat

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
