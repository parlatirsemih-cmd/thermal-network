"""Small analytic inverse problems and contract failures for D-035."""

from dataclasses import replace

import numpy as np
import pytest

from thermal_network import (
    FitParameter,
    Observation,
    ThermalRun,
    evaluate_thermal_run,
    fit_thermal_run,
)

P = {"a": FitParameter(2, 0, 4, "K"), "b": FitParameter(0.5, 0, 2, "K/s")}
CORRECTION = {"p": 0.1}


def run(a=1, b=1):
    return ThermalRun(
        "synthetic",
        "linear",
        "calibration",
        tuple(
            Observation(float(t), "p", (0, 1, 0, 1), 280.1 + a + b * t, "good", 0, 280, 280)
            for t in range(6)
        ),
    )


def model(x):
    return {(float(t), "p"): 280 + x["a"] + x["b"] * t for t in reversed(range(6))}


def fit(data=None, forward=model, specs=P, offsets=CORRECTION, sigma=0.04, **kwargs):
    return fit_thermal_run(
        data or run(), forward, specs, offsets_K=offsets, noise_std_K=sigma, **kwargs
    )


def test_exact_fit_covariance_and_alignment():
    answer = fit()
    assert answer.parameters == pytest.approx({"a": 1, "b": 1}, abs=1e-8)
    assert answer.rank == 2 and answer.parameter_order == ("a", "b")
    assert answer.warnings == ()
    assert answer.initial[0].error_K == pytest.approx(-1)
    assert max(abs(r.error_K) for r in answer.fitted) < 1e-8
    design = np.column_stack([np.ones(6), np.arange(6)])
    cov = 0.04**2 * np.linalg.inv(design.T @ design)
    std = np.sqrt(np.diag(cov))
    np.testing.assert_allclose(list(answer.noise_only_std.values()), std, rtol=1e-6)
    np.testing.assert_allclose(answer.correlation, cov / np.outer(std, std), rtol=1e-6)
    assert answer.scaled_condition == pytest.approx(np.linalg.cond(design * [4, 2]), rel=1e-6)
    assert answer.model_calls > 1
    assert fit(sigma=0.08).noise_only_std["a"] == pytest.approx(2 * std[0])


def test_held_out_cannot_be_fitted_but_can_be_scored():
    data = replace(run(), role="holdout")
    with pytest.raises(ValueError, match="calibration"):
        fit(data, forward=lambda _: pytest.fail("model called for holdout"))
    scores = evaluate_thermal_run(data, model({"a": 1, "b": 1}), offsets_K=CORRECTION)
    assert len(scores) == 6 and scores[-1].error_K == pytest.approx(0)


def test_flags_filter_and_no_interpolation():
    data = run()
    records = list(data.observations)
    records[1] = replace(records[1], quality="missing", temperature_K=None)
    records[4] = replace(records[4], quality="suspect", temperature_K=310)
    answer = fit(replace(data, observations=tuple(records)))
    assert [r.time_s for r in answer.fitted] == [0, 2, 3, 5]
    assert answer.parameters == pytest.approx({"a": 1, "b": 1})
    with pytest.raises(ValueError, match="missing model prediction"):
        fit(forward=lambda x: {(t + 0.001, n): v for (t, n), v in model(x).items()})


def test_rank_loss_with_successful_optimisation():
    def degenerate(x):
        return model({"a": x["a"] + x["b"], "b": 1})

    r = fit(forward=degenerate)
    assert r.rank == 1 and r.warnings
    assert r.noise_only_std is None and r.correlation is None and r.scaled_condition is None
    assert fit(forward=lambda x: model({"a": 1, "b": 1})).rank == 0


def test_strong_correlation_is_reported():
    def almost(x):
        return model({"a": x["a"] + x["b"], "b": 1 + 0.001 * (x["a"] - x["b"])})

    r = fit(forward=almost)
    assert r.rank == 2 and r.correlation[0][1] < -0.95
    assert any("strong" in w for w in r.warnings)


@pytest.mark.parametrize("a,side", [(-3, "lower"), (6, "upper")])
def test_bounds_are_reported(a, side):
    r = fit(run(a=a))
    assert r.active_bounds["a"] == side
    assert r.noise_only_std is None and r.correlation is None


@pytest.mark.parametrize(
    "p",
    [
        (0, 0, 1, "1"),
        (0.5, 0.4, 0.3, "K"),
        (0.3, 0.1, np.inf, "K"),
        (np.nan, 0.1, 1, "K"),
        (True, 0, 2, "K"),
        (2, 1, 3, " "),
    ],
)
def test_bad_specs(p):
    with pytest.raises(ValueError):
        FitParameter(*p)


@pytest.mark.parametrize(
    "kw",
    [
        {"sigma": 0},
        {"sigma": np.inf},
        {"sigma": True},
        {"offsets": {}},
        {"offsets": {"p": np.nan}},
        {"offsets": {"p": 300}},
        {"specs": {}},
        {"max_nfev": 0},
    ],
)
def test_invalid_fit(kw):
    with pytest.raises(ValueError):
        fit(**kw)


@pytest.mark.parametrize("v", [np.nan, -1, 0, np.inf, True])
def test_bad_temperatures(v):
    with pytest.raises(ValueError):
        fit(forward=lambda x: model(x) | {(0, "p"): v})


def test_too_little_data_and_failed_model():
    data = run()
    with pytest.raises(ValueError, match="more good"):
        fit(replace(data, observations=data.observations[:2]))
    with pytest.raises(ValueError, match="usable"):
        fit(replace(data, observations=()))
    with pytest.raises(RuntimeError, match="fit failed"):
        fit(max_nfev=1)

    def broken(x):
        raise RuntimeError("no periodic solution")

    with pytest.raises(RuntimeError, match="periodic"):
        fit(forward=broken)
