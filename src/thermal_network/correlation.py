"""Bounded least-squares correlation of one synchronised thermal run (D-035)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from thermal_network.measurements import ThermalRun

Vector = NDArray[np.float64]
Key = tuple[float, str]
Predictor = Callable[[dict[str, float]], Mapping[Key, float]]


def _finite(x: float, label: str) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"{label} must be a finite real number")
    return float(x)


@dataclass(frozen=True)
class FitParameter:
    """An initial guess strictly inside finite engineering bounds, in model units."""

    start: float
    lower: float
    upper: float
    unit: str

    def __post_init__(self) -> None:
        for name in ("start", "lower", "upper"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        if not self.lower < self.start < self.upper or not math.isfinite(self.upper - self.lower):
            raise ValueError("require lower < start < upper with finite span")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("provide a unit, e.g. '1' for emissivity")


@dataclass(frozen=True)
class Residual:
    """Observed means corrected measurement. Residual sign is observed minus predicted."""

    time_s: float
    sensor: str
    observed_K: float
    predicted_K: float

    @property
    def error_K(self) -> float:
        return self.observed_K - self.predicted_K


@dataclass(frozen=True)
class FitResult:
    """Local diagnostics. Parameter order applies to both correlation matrix axes."""

    parameters: dict[str, float]
    parameter_order: tuple[str, ...]
    initial: tuple[Residual, ...]
    fitted: tuple[Residual, ...]
    singular_values: tuple[float, ...]
    rank: int
    scaled_condition: float | None
    active_bounds: dict[str, str]
    noise_only_std: dict[str, float] | None
    correlation: tuple[tuple[float, ...], ...] | None
    warnings: tuple[str, ...]
    model_calls: int
    termination: str
    optimality: float


def _targets(run: ThermalRun, offsets: Mapping[str, float]) -> dict[Key, float]:
    usable = run.usable
    if not usable:
        raise ValueError("no usable observations")
    if set(offsets) != {r.sensor for r in run.observations}:
        raise ValueError("provide exactly one known offset in K per sensor, including zeros")
    correction = {k: _finite(x, k) for k, x in offsets.items()}
    y = {}
    for row in usable:
        key = (row.time_s, row.sensor)
        if key in y or row.temperature_K is None:
            raise ValueError(f"duplicate or missing usable observation at {key}")
        value = _finite(row.temperature_K, "temperature") - correction[row.sensor]
        if not 0 < value < math.inf:
            raise ValueError(f"invalid corrected temperature at {key}")
        y[key] = value
    return y


def _match(y: Mapping[Key, float], predictions: Mapping[Key, float]) -> tuple[Residual, ...]:
    rows = []
    for key, value in y.items():
        if key not in predictions:
            raise ValueError(f"missing model prediction for {key}")
        T = _finite(predictions[key], "predicted temperature")
        if T <= 0:
            raise ValueError(f"nonpositive prediction for {key}")
        rows.append(Residual(*key, value, T))
    return tuple(rows)


def evaluate_thermal_run(
    run: ThermalRun, predictions: Mapping[Key, float], *, offsets_K: Mapping[str, float]
) -> tuple[Residual, ...]:
    """Match predictions in kelvin on exact (time_s, sensor) keys for good rows only.

    Extra predictions are allowed. No interpolation, time shifting or fitting.
    Subtract the known additive sensor offsets once from raw measurements.
    """
    return _match(_targets(run, offsets_K), predictions)


def fit_thermal_run(
    run: ThermalRun,
    predict: Predictor,
    parameters: Mapping[str, FitParameter],
    *,
    offsets_K: Mapping[str, float],
    noise_std_K: float,
    max_nfev: int = 60,
) -> FitResult:
    """Fit a deterministic model to good calibration rows with one absolute noise scale.

    predict receives trial parameters and returns kelvin keyed by (time_s, sensor).
    The caller supplies the corresponding physical model and excitation. Failed
    evaluations abort the fit. Use evaluate_thermal_run for held-out predictions.

    Solve bounded least squares with relative finite differences. Local singular
    values use parameter spans and noise-normalised residuals. The linearised
    standard deviations assume independent noise and omit model error. They are
    withheld at active bounds and on rank loss. Inspect warnings before use.
    """
    if run.role != "calibration":
        raise ValueError("only calibration runs may be fitted")
    if type(max_nfev) is not int or max_nfev < 1:
        raise ValueError("max_nfev must be a positive integer")
    sigma = _finite(noise_std_K, "noise_std_K")
    if sigma <= 0:
        raise ValueError("noise_std_K must be positive")
    names = tuple(parameters)
    if not names or not all(isinstance(k, str) and k.strip() for k in names):
        raise ValueError("need named parameters")
    specs = [parameters[k] for k in names]
    if not all(isinstance(p, FitParameter) for p in specs):
        raise TypeError("expected FitParameter values")
    y = _targets(run, offsets_K)
    if len(y) <= len(names):
        raise ValueError("need more good observations than parameters")
    lower = np.array([p.lower for p in specs])
    upper = np.array([p.upper for p in specs])
    start = np.array([p.start for p in specs])
    span = upper - lower
    calls = 0
    initial: tuple[Residual, ...] = ()

    def values(x: Vector) -> dict[str, float]:
        return dict(zip(names, map(float, x), strict=True))

    def fun(x: Vector) -> Vector:
        nonlocal calls, initial
        rows = _match(y, predict(values(x)))
        if calls == 0:
            initial = rows
        calls += 1
        with np.errstate(over="raise", invalid="raise"):
            values_K: Vector = np.array([row.error_K for row in rows], dtype=float)
            values_K /= sigma
            return values_K

    result = least_squares(
        fun,
        start,
        bounds=(lower, upper),
        method="trf",
        x_scale=span,
        jac="2-point",
        diff_step=1e-4,
        max_nfev=max_nfev,
    )
    if not result.success or not np.isfinite(result.cost):
        raise RuntimeError(f"thermal fit failed: {result.message}")
    best = values(result.x)
    fitted = _match(y, predict(best.copy()))
    calls += 1
    if not np.allclose([r.error_K for r in fitted], result.fun * sigma, rtol=1e-9, atol=1e-9):
        raise RuntimeError("model did not reproduce the fitted residuals")
    # Use SVD directly, avoiding the squared condition number of J.T @ J.
    jac = result.jac * span
    if not np.isfinite(jac).all():
        raise RuntimeError("nonfinite scaled Jacobian")
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    rank = int(np.count_nonzero(s > s[0] * 1e-8))
    active = {}
    for i, k in enumerate(names):
        if result.active_mask[i] < 0 or best[k] - lower[i] <= 1e-6 * span[i]:
            active[k] = "lower"
        elif result.active_mask[i] > 0 or upper[i] - best[k] <= 1e-6 * span[i]:
            active[k] = "upper"
    warnings = []
    condition = None
    std = None
    correlation = None
    if active:
        warnings.append("at or near a parameter bound")
    if rank < len(names):
        warnings.append("rank deficient: parameters cannot be separated locally")
    else:
        condition = float(s[0] / s[-1])
        if condition > 30:
            warnings.append("ill-conditioned scaled sensitivities")
        if s[-1] < 1:
            warnings.append("weak absolute sensitivity relative to noise")
        if not active:
            factor = (vt.T / s) * span[:, None]
            lengths = np.linalg.norm(factor, axis=1)
            if not np.isfinite(lengths).all() or np.any(lengths <= 0):
                raise RuntimeError("invalid noise-only scale")
            std = values(lengths)
            unit = factor / lengths[:, None]
            matrix = np.clip(unit @ unit.T, -1, 1)
            correlation = tuple(tuple(map(float, row)) for row in matrix)
            if np.any(np.abs(np.triu(matrix, 1)) >= 0.95):
                warnings.append("strong local parameter correlation")
    return FitResult(
        best,
        names,
        initial,
        fitted,
        tuple(map(float, s)),
        rank,
        condition,
        active,
        std,
        correlation,
        tuple(warnings),
        calls,
        str(result.message),
        float(result.optimality),
    )
