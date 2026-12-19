"""First-order propagation and sampling for independent uniform inputs (D-032)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np

Values = dict[str, float]
Response = Callable[[Values], Mapping[str, float]]


def _finite(x: float, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite real number")
    return float(x)


@dataclass(frozen=True)
class UniformInput:
    """Symmetric continuous uniform input in the model's units.

    Provide an absolute half-width, a unit ('1' for dimensionless) and a
    source for the assumption. Units are labels. Check physical bounds
    against the specific model before calling either analysis.
    """

    nominal: float
    half_width: float
    unit: str
    source: str

    def __post_init__(self) -> None:
        x = _finite(self.nominal, "nominal")
        a = _finite(self.half_width, "half_width")
        if not (math.isfinite(x - a) and math.isfinite(x + a) and x - a < x < x + a):
            raise ValueError("half_width must give a positive finite, resolvable interval")
        if not all(isinstance(s, str) and s.strip() for s in (self.unit, self.source)):
            raise ValueError("unit and source must be nonempty strings")
        object.__setattr__(self, "nominal", x)
        object.__setattr__(self, "half_width", a)

    @property
    def u(self) -> float:
        """Standard uncertainty, in the same unit as nominal."""
        return self.half_width / math.sqrt(3.0)


Inputs = Mapping[str, UniformInput]


def _prepare(inputs: Inputs) -> dict[str, UniformInput]:
    if not inputs or not all(isinstance(k, str) and k.strip() for k in inputs):
        raise ValueError("provide at least one input with a nonempty name")
    if not all(isinstance(v, UniformInput) for v in inputs.values()):
        raise TypeError("expected UniformInput values")
    return dict(sorted(inputs.items()))


def _output(model: Response, point: Values) -> Values:
    values = model(point.copy())
    if not values or not all(isinstance(k, str) and k.strip() for k in values):
        raise ValueError("expected named scalar outputs")
    return {k: _finite(v, k) for k, v in values.items()}


@dataclass(frozen=True)
class LinearEstimate:
    """One response. Derivatives use output units per input unit.

    Each signed effect is the local derivative times one input standard
    uncertainty. Combined standard uncertainty uses independent inputs.
    """

    nominal: float
    derivative: Values
    effect: Values
    u: float


def linearized_uncertainty(
    model: Response, inputs: Inputs, *, fraction: float = 0.1
) -> dict[str, LinearEstimate]:
    """First-order GUM propagation using central differences.

    Evaluate a deterministic callback at nominal and ±fraction of each
    half-width. All failures propagate. Repeat with a smaller fraction
    to assess step dependence, especially for extrema.
    """
    specs = _prepare(inputs)
    fraction = _finite(fraction, "fraction")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    point = {k: p.nominal for k, p in specs.items()}
    y = _output(model, point)
    slopes: dict[str, Values] = {k: {} for k in y}
    for name, p in specs.items():
        h = p.half_width * fraction
        lo, hi = p.nominal - h, p.nominal + h
        if not lo < p.nominal < hi or not math.isfinite(hi - lo):
            raise ValueError(f"unresolvable difference step for {name}")
        left = _output(model, point | {name: lo})
        right = _output(model, point | {name: hi})
        if left.keys() != y.keys() or right.keys() != y.keys():
            raise ValueError(f"output names changed while varying {name}")
        for k in y:
            slopes[k][name] = _finite((right[k] - left[k]) / (hi - lo), k)
    result = {}
    for k, d in slopes.items():
        effect = {name: _finite(v * specs[name].u, name) for name, v in d.items()}
        result[k] = LinearEstimate(y[k], d, effect, _finite(math.hypot(*effect.values()), k))
    return result


@dataclass(frozen=True)
class Sample:
    """A retained draw, including its inputs even when the solve failed."""

    inputs: Values
    outputs: Values
    error: str | None = None


@dataclass(frozen=True)
class SampleStats:
    """Empirical quantiles and sample standard deviation in output units."""

    mean: float
    std: float
    p05: float
    p50: float
    p95: float


@dataclass(frozen=True)
class MonteCarloResult:
    seed: int
    samples: tuple[Sample, ...]

    @property
    def failures(self) -> int:
        return sum(row.error is not None for row in self.samples)

    def summary(self, *, count: int | None = None) -> dict[str, SampleStats]:
        """Summarise the first count draws. Refuse incomplete samples."""
        n = len(self.samples) if count is None else count
        if type(n) is not int or not 2 <= n <= len(self.samples):
            raise ValueError("count must select at least two available draws")
        rows = self.samples[:n]
        if any(row.error is not None for row in rows):
            raise ValueError("failed draws in selection, inspect samples before reporting")
        result = {}
        for k in rows[0].outputs:
            x = np.array([r.outputs[k] for r in rows])
            with np.errstate(over="raise", invalid="raise"):
                q = np.quantile(x, [0.05, 0.50, 0.95], method="linear")
                result[k] = SampleStats(float(x.mean()), float(x.std(ddof=1)), *map(float, q))
        return result


def monte_carlo(model: Response, inputs: Inputs, *, samples: int, seed: int) -> MonteCarloResult:
    """Propagate independent uniforms using PCG64 in sorted input-name order.

    Each call gets a fresh dictionary. Reuse a single named input inside
    the model for common factors. Equal seeds pair draws across cases
    using identical specifications. Keep ValueError, RuntimeError and
    arithmetic failures as rows. Unexpected programming errors propagate.
    """
    if type(samples) is not int or samples < 2:
        raise ValueError("samples must be an integer >= 2")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    specs = _prepare(inputs)
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = []
    schema: set[str] | None = None
    for _ in range(samples):
        point = {k: p.nominal + p.half_width * (2 * rng.random() - 1) for k, p in specs.items()}
        try:
            y = _output(model, point)
            if schema is None:
                schema = set(y)
            elif schema != y.keys():
                raise ValueError("output names changed")
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            rows.append(Sample(point, {}, f"{type(exc).__name__}: {exc}"))
        else:
            rows.append(Sample(point, y))
    return MonteCarloResult(seed, tuple(rows))
