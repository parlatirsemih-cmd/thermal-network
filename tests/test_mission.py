"""Checks of the mission timeline independent of the run's reported energies."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from thermal_network import (
    LoadTable,
    MissionCase,
    MissionMode,
    Model,
    solve_mission,
    solve_transient,
)


def isolated():
    m = Model()
    m.add_node("board", 2, 280, q=1)
    return m


def test_repeated_pulse_and_external_jump():
    model = isolated()
    case = MissionCase(
        10,
        (
            MissionMode(0, "safe", electrical_w=2),
            MissionMode(3.2, "payload", {"board": 6}, electrical_w=10),
            MissionMode(3.45, "safe", electrical_w=2),
        ),
        ((3.2, 6),),
        repeats=2,
    )
    table = LoadTable([0, 5, 5, 10], {"board": [0, 0, 2, 2]})
    r = solve_mission(model, case, 2, table)
    assert r.nodes == ("board",)
    assert r.internal_j == {"board": 22.5}
    assert r.electrical_wh == pytest.approx(44 / 3600)
    assert np.all((np.diff(r.t) > 0) & (np.diff(r.t) <= 2))
    assert [(s.cycle, s.mode.name, s.eclipse) for s in r.spans] == [
        (i, mode, flag)
        for i in [0, 1]
        for mode, flag in [
            ("safe", False),
            ("payload", True),
            ("safe", True),
            ("safe", True),
            ("safe", False),
        ]
    ]
    assert [r.t[s.first] for s in r.spans] == [0, 3.2, 3.45, 5, 6, 10, 13.2, 13.45, 15, 16]
    for s in r.spans:
        assert r.t[s.last] > r.t[s.first]
    t = r.t
    joules = t.copy()
    for start in (0, 10):
        joules += 5 * np.clip(t - start - 3.2, 0, 0.25) + 2 * np.clip(t - start - 5, 0, 5)
    np.testing.assert_allclose(r.T[:, 0], 280 + joules / 2, atol=1e-11, rtol=0)
    assert model.nodes[0].q == 1
    assert model.nodes[0].T0 == 280


def test_pulse_peak_converges_with_refinement():
    model = isolated()
    model.add_boundary("sink", 280)
    model.add_conductor("board", "sink", 1)
    case = MissionCase(
        6,
        (
            MissionMode(0, "off", {"board": 0}),
            MissionMode(2.35, "on", {"board": 8}),
            MissionMode(2.6, "off", {"board": 0}),
        ),
    )
    exact = 280 + 8 * (1 - math.exp(-0.25 / 2))
    errors = []
    for h in (1, 0.125, 0.0625, 0.03125):
        r = solve_mission(model, case, h)
        assert r.t[r.T[:, 0].argmax()] == 2.6
        assert r.internal_j["board"] == 2
        errors.append(exact - r.T[:, 0].max())
    assert all(0 < b < a for a, b in zip(errors[:-1], errors[1:], strict=True))
    assert errors[-1] < 0.008


def test_boundary_step_and_missing_draw():
    m = isolated()
    m.add_boundary("sink", 280)
    m.add_conductor("board", "sink", 2)
    case = MissionCase(
        3,
        (
            MissionMode(0, "cold", electrical_w=2),
            MissionMode(1, "hot", boundary_k={"sink": 290}),
            MissionMode(2, "cold", electrical_w=2),
        ),
    )
    r = solve_mission(m, case, 1)
    assert r.electrical_wh is None
    np.testing.assert_array_equal(r.T[:, 1], [280, 290, 280, 280])
    np.testing.assert_allclose(r.T[:, 0], [280, 280.25, 285.375, 282.9375])
    assert m.nodes[1].T0 == 280


def test_cycle_boundary_state():
    m = Model()
    m.add_boundary("wall", 280)
    case = MissionCase(
        1, (MissionMode(0, "a"), MissionMode(0.5, "b", boundary_k={"wall": 300})), repeats=2
    )
    r = solve_mission(m, case, 1)
    np.testing.assert_array_equal(r.T[:, 0], [280, 300, 280, 300, 300])


def test_frozen_inputs():
    powers = {"board": 2}
    mode = MissionMode(0, "active", powers)
    powers["board"] = 8
    assert mode.heat_w["board"] == 2
    with pytest.raises(TypeError):
        mode.heat_w["board"] = 3


@pytest.mark.filterwarnings("ignore::thermal_network.InputWarning")
def test_cooling_error_has_context():
    m = Model()
    m.add_node("cold", 1, 1, q=-2)
    with pytest.raises(RuntimeError, match="cycle 0, mode 'cold'.*below 0 K"):
        solve_mission(m, MissionCase(1, (MissionMode(0, "cold"),)), 1)


@pytest.mark.parametrize("value", [-1, math.inf, math.nan, True])
@pytest.mark.parametrize("key", ["start_s", "electrical_w", "heat_w", "boundary_k"])
def test_invalid_mode(key, value):
    args = dict(start_s=0, name="on")
    args[key] = {"board": value} if key.endswith(("_k", "heat_w")) else value
    with pytest.raises(ValueError):
        MissionMode(**args)


@pytest.mark.parametrize("starts", [(), (1,), (0, 0), (0, 2, 1), (0, 3)])
def test_bad_order(starts):
    with pytest.raises(ValueError):
        MissionCase(3, tuple(MissionMode(x, "m") for x in starts))


@pytest.mark.parametrize("intervals", [((-1, 1),), ((0, 4),), ((1, 1),), ((1, 2), (1.5, 3))])
def test_bad_shadow(intervals):
    with pytest.raises(ValueError):
        MissionCase(3, (MissionMode(0, "m"),), intervals)


@pytest.mark.parametrize("n", [0, -1, True, 1.3])
def test_bad_repeat(n):
    with pytest.raises(ValueError):
        MissionCase(3, (MissionMode(0, "m"),), repeats=n)


@pytest.mark.parametrize("key,name", [("heat_w", "wall"), ("boundary_k", "board"), ("heat_w", "x")])
def test_wrong_target(key, name):
    m = isolated()
    m.add_boundary("wall", 260)
    with pytest.raises(ValueError, match="node"):
        solve_mission(m, MissionCase(3, (MissionMode(0, "m", **{key: {name: 1}}),)), 1)


def test_load_coverage():
    with pytest.raises(ValueError, match="period"):
        solve_mission(
            isolated(),
            MissionCase(3, (MissionMode(0, "m"),)),
            1,
            LoadTable([0, 2], {"board": [1, 2]}),
        )


def test_constant_power_3u_regression():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        from cubesat_3u import NODES, build, case_table, unit_tables
        from cubesat_mission import mean_draw, scenario
    finally:
        sys.path.pop(0)
    from thermal_network import CircularOrbit, Environment

    orbit = CircularOrbit(400_000, 0)
    p = orbit.period
    model = build(dict.fromkeys(NODES, 280.0))
    table = case_table(unit_tables(orbit), Environment(1361, 237, 0.3, source_altitude=400_000))
    # Use a smooth external table for identical grids. The actual orbit has
    # jumps, for which the mission grid must land on entry and exit.
    mean = LoadTable(
        [0, p], {k: [v, v] for k, v in zip(table.names, table.mean(0, p), strict=True)}
    )
    t, T = solve_transient(model, p, p / 64, mean)
    r = solve_mission(model, MissionCase(p, (MissionMode(0, "constant"),)), p / 64, mean)
    np.testing.assert_array_equal(t, r.t)
    np.testing.assert_array_equal(T, r.T)
    run = solve_mission(model, scenario(orbit), p / 64, table)
    assert np.all(np.diff(run.t) > 0)
    assert run.t[-1] == 2 * p
    assert [s.mode.name for s in run.spans if s.eclipse] == ["safe", "safe"]
    assert mean_draw(scenario(orbit)) * 2 * p == pytest.approx(run.electrical_wh * 3600)
    assert run.electrical_wh * 3600 - sum(run.internal_j.values()) == pytest.approx(480)
