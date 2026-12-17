"""Tests for LoadTable: validation and exact step averages (D-013)."""

import numpy as np
import pytest

from thermal_network import LoadTable


def test_constant_load_average() -> None:
    table = LoadTable([0.0, 100.0], {"a": [5.0, 5.0]})
    np.testing.assert_allclose(table.mean(10.0, 30.0), [5.0])


def test_linear_ramp_average_is_midpoint_value() -> None:
    table = LoadTable([0.0, 100.0], {"a": [0.0, 10.0]})
    # Exact: the average of a linear function is its value at the midpoint.
    np.testing.assert_allclose(table.mean(20.0, 60.0), [4.0], rtol=1e-14)


def test_jump_inside_interval_is_exact() -> None:
    """Sun at 10 W until t = 40 s, then eclipse: average over [30, 50] is 5 W."""
    table = LoadTable([0.0, 40.0, 40.0, 100.0], {"panel": [10.0, 10.0, 0.0, 0.0]})
    np.testing.assert_allclose(table.mean(30.0, 50.0), [5.0], rtol=1e-14)
    np.testing.assert_allclose(table.mean(0.0, 40.0), [10.0], rtol=1e-14)
    np.testing.assert_allclose(table.mean(40.0, 100.0), [0.0], atol=1e-14)


def test_several_nodes_keep_their_order() -> None:
    table = LoadTable([0.0, 10.0], {"b": [1.0, 1.0], "a": [2.0, 4.0]})
    assert table.names == ("b", "a")
    np.testing.assert_allclose(table.mean(0.0, 10.0), [1.0, 3.0])


@pytest.mark.parametrize("seed", range(5))
def test_average_matches_fine_numerical_integration(seed: int) -> None:
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0.0, 100.0, 12))
    times = np.insert(times, 6, times[5])  # one jump
    times[0], times[-1] = 0.0, 100.0
    values = rng.uniform(-5.0, 20.0, times.size)
    table = LoadTable(times, {"n": values})
    t0, t1 = sorted(rng.uniform(0.0, 100.0, 2))

    # Reference: integrate each segment's overlap with [t0, t1] analytically.
    total = 0.0
    for k in range(times.size - 1):
        a, b = max(t0, times[k]), min(t1, times[k + 1])
        if b > a:
            slope = (values[k + 1] - values[k]) / (times[k + 1] - times[k])
            va, vb = values[k] + slope * (a - times[k]), values[k] + slope * (b - times[k])
            total += 0.5 * (va + vb) * (b - a)
    np.testing.assert_allclose(table.mean(t0, t1), [total / (t1 - t0)], rtol=1e-12)


@pytest.mark.parametrize(
    ("times", "loads"),
    [
        ([0.0], {"a": [1.0]}),  # fewer than two times
        ([0.0, -1.0], {"a": [1.0, 1.0]}),  # decreasing
        ([0.0, 5.0, 5.0, 5.0, 10.0], {"a": [1.0] * 5}),  # a time three times
        ([0.0, 0.0], {"a": [1.0, 2.0]}),  # zero span
        ([0.0, np.nan], {"a": [1.0, 1.0]}),  # non-finite time
        ([0.0, 1.0], {"a": [1.0]}),  # wrong length
        ([0.0, 1.0], {"a": [1.0, np.inf]}),  # non-finite load
        ([0.0, 1.0], {}),  # no node
    ],
)
def test_malformed_tables_rejected(times: list[float], loads: dict[str, list[float]]) -> None:
    with pytest.raises(ValueError):
        LoadTable(times, loads)


@pytest.mark.parametrize(("t0", "t1"), [(5.0, 5.0), (6.0, 5.0), (-1.0, 5.0), (5.0, 11.0)])
def test_bad_intervals_rejected(t0: float, t1: float) -> None:
    table = LoadTable([0.0, 10.0], {"a": [1.0, 1.0]})
    with pytest.raises(ValueError):
        table.mean(t0, t1)


def test_table_is_not_changed_through_the_caller_s_arrays() -> None:
    """The table keeps its own copy: changing the caller's array afterwards
    does not move its times, and its own arrays are read-only (a change
    would not reach the stored integrals)."""
    times = np.array([0.0, 1.0, 2.0])
    loads = np.array([0.0, 2.0, 0.0])
    table = LoadTable(times, {"a": loads})
    times[1], loads[1] = 0.5, 9.0
    np.testing.assert_array_equal(table.times, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(table.values, [[0.0, 2.0, 0.0]])
    with pytest.raises(ValueError, match="read-only"):
        table.values[:] = 0.0
    with pytest.raises(ValueError, match="read-only"):
        table.times[0] = -1.0


def test_table_fields_cannot_be_replaced_after_integration() -> None:
    table = LoadTable([0.0, 1.0], {"a": [1.0, 1.0]})
    with pytest.raises(AttributeError):
        table.values = table.values * 2
    with pytest.raises(AttributeError):
        table.times = table.times + 1
    with pytest.raises(AttributeError):
        table.names = ("b",)
    assert table.names == ("a",)
    np.testing.assert_array_equal(table.mean(0.0, 1.0), [1.0])


def test_table_arrays_cannot_be_made_writeable() -> None:
    table = LoadTable([0.0, 1.0], {"a": [1.0, 3.0]})
    for array in (table.times, table.values):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    np.testing.assert_array_equal(table.mean(0.0, 1.0), [2.0])
