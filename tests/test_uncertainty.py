"""Numerical and reporting checks for D-032."""

import math

import numpy as np
import pytest
from models import V23_TOL, V23B_B, v23_uncertainty

from thermal_network import UniformInput, linearized_uncertainty, monte_carlo

INPUTS = {"x": UniformInput(4, 1, "W", "test"), "z": UniformInput(0, 0.5, "K", "test")}


def linear(p):
    return {"a": 300 - 2 * p["x"] + p["z"], "b": p["x"], "constant": 1.0}


def test_v23_against_two_independent_references():
    ref, estimate, exact, sampled = v23_uncertainty()
    assert ref == pytest.approx(
        math.sqrt((0.1 / 0.25) ** 2 + (0.0025 * 5 / 0.25**2) ** 2) / math.sqrt(3)
    )
    assert estimate == pytest.approx(ref, rel=1e-6)
    assert sampled == pytest.approx(exact, rel=V23_TOL)
    assert sampled == pytest.approx(estimate, rel=V23_TOL)


def test_v23b_sampling_follows_the_exact_std_not_the_linear_one():
    ref, estimate, exact, sampled = v23_uncertainty(V23B_B)
    assert estimate == pytest.approx(ref, rel=1e-3)
    assert exact / ref == pytest.approx(1.071, abs=1e-3)
    assert sampled == pytest.approx(exact, rel=V23_TOL)
    assert abs(sampled / ref - 1) > 2 * V23_TOL


def test_signed_effects_and_units():
    r = linearized_uncertainty(linear, INPUTS)
    assert r["a"].nominal == 292
    assert r["a"].derivative == pytest.approx({"x": -2, "z": 1})
    assert r["a"].effect == pytest.approx({"x": -2 / np.sqrt(3), "z": 0.5 / np.sqrt(3)})
    assert r["a"].u == pytest.approx(math.sqrt(4.25 / 3))
    assert r["b"].u == pytest.approx(1 / math.sqrt(3))
    assert r["constant"].u == 0


def test_repeated_factor_is_shared_not_resampled():
    r = linearized_uncertainty(lambda p: {"y": p["x"] + p["x"]}, INPUTS)
    assert r["y"].u == pytest.approx(2 * INPUTS["x"].u)


def test_sampling_bounds_seed_prefix_and_statistics():
    a = monte_carlo(linear, INPUTS, samples=1024, seed=8)
    b = monte_carlo(linear, dict(reversed(INPUTS.items())), samples=64, seed=8)
    assert b.samples == a.samples[:64]
    assert b.summary() == a.summary(count=64)
    assert b.samples != monte_carlo(linear, INPUTS, samples=64, seed=9).samples
    assert a.failures == 0
    assert all(3 <= row.inputs["x"] <= 5 and abs(row.inputs["z"]) <= 0.5 for row in a.samples)
    y = [row.outputs["a"] for row in a.samples]
    s = a.summary()["a"]
    assert s.mean == pytest.approx(np.mean(y))
    assert s.std == pytest.approx(np.std(y, ddof=1))
    assert (s.p05, s.p50, s.p95) == pytest.approx(np.percentile(y, [5, 50, 95]))
    assert a.summary()["constant"].std == 0
    for bad in (1, 1025, True, 5.5):
        with pytest.raises(ValueError):
            a.summary(count=bad)


def test_failed_draws_keep_inputs_and_block_summary():
    def sometimes(p):
        if p.pop("x") > 4:
            raise RuntimeError("no periodic state")
        return {"y": 1}

    r = monte_carlo(sometimes, INPUTS, samples=32, seed=0)
    assert 0 < r.failures < 32
    assert all("x" in row.inputs for row in r.samples)
    assert all("no periodic state" in row.error for row in r.samples if row.error)
    with pytest.raises(ValueError, match="failed draws"):
        r.summary()
    with pytest.raises(RuntimeError, match="periodic"):
        linearized_uncertainty(sometimes, INPUTS)


def test_outputs_checked():
    for model in (
        lambda p: {"T": float("inf")},
        lambda p: {},
        lambda p: {"a" if p["x"] > 4 else "b": 1},
    ):
        with pytest.raises(ValueError):
            linearized_uncertainty(model, INPUTS)
        assert monte_carlo(model, INPUTS, samples=32, seed=2).failures > 0
    with pytest.raises(KeyError):
        monte_carlo(lambda p: {"y": p["typo"]}, INPUTS, samples=2, seed=1)


@pytest.mark.parametrize(
    "x,a", [(np.inf, 1), (1, np.nan), (1, 0), (1, -1), (True, 1), (1e300, 1), (1e308, 1e308)]
)
def test_bad_intervals(x, a):
    with pytest.raises(ValueError):
        UniformInput(x, a, "1", "test")


def test_metadata_and_names():
    for unit, source in ((" ", "test"), ("W", "")):
        with pytest.raises(ValueError):
            UniformInput(1, 0.1, unit, source)
    for inputs in ({}, {" ": INPUTS["x"]}):
        with pytest.raises(ValueError):
            linearized_uncertainty(linear, inputs)
    with pytest.raises(TypeError):
        monte_carlo(linear, {"x": 1}, samples=2, seed=0)


@pytest.mark.parametrize("fraction", [0, 1.1, -0.2, True, 1e-20, np.nan])
def test_bad_fraction(fraction):
    with pytest.raises(ValueError):
        linearized_uncertainty(linear, INPUTS, fraction=fraction)


@pytest.mark.parametrize("n,seed", [(1, 0), (True, 0), (2.5, 0), (3, -1), (3, 2.1), (3, True)])
def test_bad_sampling_options(n, seed):
    with pytest.raises(ValueError):
        monte_carlo(linear, INPUTS, samples=n, seed=seed)
