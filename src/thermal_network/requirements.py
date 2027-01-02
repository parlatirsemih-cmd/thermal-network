"""Temperature requirements, margins and verdicts of mission runs (D-043)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from thermal_network._checks import check_kelvin
from thermal_network.heat_flows import _cycle, _cycle_map, _periodic_distance, _repeats
from thermal_network.mission import MissionResult
from thermal_network.model import Model
from thermal_network.solvers import _check_paths_to_boundary

Verdict = Literal[
    "pass", "fail", "fail with allowance", "unresolved", "not assessed", "not applicable"
]
SEVERITY: tuple[Verdict, ...] = (
    "fail",
    "fail with allowance",
    "not assessed",
    "unresolved",
    "pass",
    "not applicable",
)
"""Order in which ``governing_case`` lets one case decide over the others."""

STEP_SAFETY: float = 3.0
"""Factor on the time-step error estimated from two runs. Two runs cannot show
that the error really falls with the first power of the step (D-043)."""

MIN_CYCLES: int = 32
"""Cycles to assess if a thermostat never repeats its pattern and the limits hold
only part of the time. A choice from a random sample, not a guarantee (D-043)."""

CLOSED_K: float = 1e-3
"""Largest difference between end and start of a run that repeats itself [K]."""


def _text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")


@dataclass(frozen=True)
class Requirement:
    """Inclusive temperature limits [K] of one node.

    modes names the mission modes in which the limits hold, empty for all.
    With at_start they hold only at the moment such a mode begins (switch-on).
    Leave both limits out if a requirement exists but its value is not known.
    It is then reported as not assessed instead of being forgotten.
    """

    id: str
    node: str
    source: str
    lower_k: float | None = None
    upper_k: float | None = None
    modes: tuple[str, ...] = ()
    at_start: bool = False

    def __post_init__(self) -> None:
        for label in ("id", "node", "source"):
            _text(getattr(self, label), label)
        if isinstance(self.modes, str):
            raise ValueError("modes must be a tuple of names, not one string")
        object.__setattr__(self, "modes", tuple(self.modes))
        for limit in (self.lower_k, self.upper_k):
            if limit is not None and not (math.isfinite(limit) and limit >= 0):
                raise ValueError(f"limits of {self.id!r} must be finite and not below 0 K")
        if self.lower_k is not None and self.upper_k is not None and self.lower_k >= self.upper_k:
            raise ValueError(f"lower limit of {self.id!r} must be below the upper limit")
        given = [limit for limit in (self.lower_k, self.upper_k) if limit is not None]
        if given:
            check_kelvin(f"limit of {self.id!r}", min(given), 3)


@dataclass(frozen=True)
class Allowance:
    """Uncertainty allowance of a prediction [K] and where it comes from.

    There is no default. Zero is a claim like any other and needs a source.
    """

    kelvin: float
    source: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.kelvin) and self.kelvin >= 0):
            raise ValueError("an allowance must be finite and non-negative")
        _text(self.source, "allowance source")


@dataclass(frozen=True)
class Assessment:
    """One requirement checked against one run.

    Margins are positive inside the limits and use the computed samples.
    breaches lists every (start, end) [s] beyond a limit without allowance,
    interpolated linearly between samples. numerical_k estimates the error
    of the run itself, None if the evidence is missing.
    """

    requirement: Requirement
    verdict: Verdict
    reason: str
    lowest_k: float | None = None
    highest_k: float | None = None
    margin_lower_k: float | None = None
    margin_upper_k: float | None = None
    worst_at_s: float | None = None
    breaches: tuple[tuple[float, float], ...] = ()
    allowance: Allowance | None = None
    numerical_k: float | None = None
    modes_seen: frozenset[str] = frozenset()

    @property
    def margin_k(self) -> float | None:
        """Smaller of the two margins, without allowance."""
        margins = [m for m in (self.margin_lower_k, self.margin_upper_k) if m is not None]
        return min(margins) if margins else None

    @property
    def adjusted_margin_k(self) -> float | None:
        """Margin after the uncertainty allowance, None if there is none."""
        if self.margin_k is None or self.allowance is None:
            return None
        return self.margin_k - self.allowance.kelvin

    @property
    def breach_s(self) -> float:
        """Total time beyond a limit [s]."""
        return math.fsum(end - start for start, end in self.breaches)


def assess(
    model: Model,
    run: MissionResult,
    requirements: Iterable[Requirement],
    allowances: Mapping[str, Allowance],
    *,
    finer: MissionResult | None = None,
    startup_cycles: int = 0,
    periodic: bool = True,
) -> tuple[Assessment, ...]:
    """Check requirements against a run, ignoring its first startup_cycles.

    allowances gives the uncertainty allowance per requirement id, so a hot and
    a cold limit can have their own. finer is the same case with every time
    step divided. Without both a requirement cannot pass.

    periodic claims that the run stands for repeated operation. The estimated
    distance from the periodic state then counts as numerical error, and a mode
    that lasts from the end of the run to its start is not switched on there.
    Set it to False to judge the run as it is, for example a start-up. A pass
    then holds for its initial temperatures only.

    If a thermostat never repeats its pattern, limits that hold in some modes or
    at switch-on only need MIN_CYCLES assessed cycles to pass for repeated operation.
    """
    cycles = run.spans[-1].cycle + 1
    if type(startup_cycles) is not int or not 0 <= startup_cycles < cycles:
        raise ValueError(f"startup_cycles must leave at least one of {cycles} cycles")
    _cycle(model, run, -1)  # same nodes
    requirements = tuple(requirements)
    ids = {r.id for r in requirements}
    if len(ids) != len(requirements):
        raise ValueError("requirement ids must be unique")
    if unknown := allowances.keys() - ids:
        raise ValueError(f"allowances for unknown requirements: {sorted(unknown)}")
    free = {node.name for node in model.nodes if not node.boundary}
    for r in requirements:
        if r.node not in free:
            raise ValueError(f"{r.node!r} in {r.id!r} is not a diffusion node of the model")
    assessed = range(startup_cycles, cycles)
    numerical = (
        None
        if finer is None
        else _numerical_error(model, run, finer, requirements, assessed, periodic=periodic)
    )
    return tuple(
        _assess(run, r, allowances.get(r.id), numerical, assessed, periodic) for r in requirements
    )


def _blocks(
    run: MissionResult, r: Requirement, cycles: range, periodic: bool
) -> tuple[list[list[int]], set[str]]:
    """Sample ranges [first, last] in which the limits hold, joined where they touch.

    In repeated operation the last span of the run comes before the first one.
    """
    blocks: list[list[int]] = []
    seen = set()
    for i, span in enumerate(run.spans):
        if span.cycle not in cycles or (r.modes and span.mode.name not in r.modes):
            continue
        if r.at_start:
            before = run.spans[i - 1].mode.name if i > 0 or periodic else None
            if before != span.mode.name:
                blocks.append([span.first, span.first])
                seen.add(span.mode.name)
            continue
        seen.add(span.mode.name)
        if blocks and blocks[-1][1] == span.first:
            blocks[-1][1] = span.last
        else:
            blocks.append([span.first, span.last])
    return blocks, seen


def _beyond(t: NDArray[np.float64], excess: NDArray[np.float64]) -> list[tuple[float, float]]:
    """Intervals with positive excess, linear between samples."""
    if len(t) == 1:
        return [(float(t[0]), float(t[0]))] if excess[0] > 0 else []
    out: list[tuple[float, float]] = []
    for k in np.flatnonzero((excess[:-1] > 0) | (excess[1:] > 0)):
        (a, b), (x, y) = t[k : k + 2], excess[k : k + 2]
        start = a if x > 0 else a + (b - a) * -x / (y - x)
        end = b if y > 0 else a + (b - a) * x / (x - y)
        if out and out[-1][1] == start:
            out[-1] = (out[-1][0], float(end))
        else:
            out.append((float(start), float(end)))
    return out


def _assess(
    run: MissionResult,
    r: Requirement,
    allowance: Allowance | None,
    numerical: Mapping[str, float] | None,
    cycles: range,
    periodic: bool,
) -> Assessment:
    blocks, seen = _blocks(run, r, cycles, periodic)
    if not blocks:
        what = "no switch-on of" if r.at_start else "no time in"
        modes = ", ".join(r.modes) or "any mode"
        return Assessment(r, "not applicable", f"{what} {modes} in the assessed cycles")
    column = run.T[:, run.nodes.index(r.node)]
    index = np.concatenate([np.arange(a, b + 1) for a, b in blocks])
    T = column[index]
    lower = None if r.lower_k is None else float(T.min()) - r.lower_k
    upper = None if r.upper_k is None else r.upper_k - float(T.max())
    margin = min(m for m in (lower, upper, math.inf) if m is not None)
    worst = None
    if margin < math.inf:
        worst = float(run.t[index[int(T.argmin() if margin == lower else T.argmax())]])
    breaches = []
    for a, b in blocks:
        t, x = run.t[a : b + 1], column[a : b + 1]
        if r.lower_k is not None:
            breaches += _beyond(t, r.lower_k - x)
        if r.upper_k is not None:
            breaches += _beyond(t, x - r.upper_k)
    error = None if numerical is None else numerical[r.id]

    verdict: Verdict
    if worst is None:
        verdict, reason = "not assessed", "no limit given"
    elif margin < 0:
        verdict, reason = "fail", "beyond the limit without any allowance"
        if error is not None and -margin < error:
            reason = "beyond the limit, but by less than the numerical error"
    elif allowance is None:
        verdict, reason = "not assessed", "no uncertainty allowance given"
    elif margin < allowance.kelvin:
        verdict, reason = "fail with allowance", "the allowance uses up the margin"
    elif error is None:
        verdict, reason = "unresolved", "no finer run to estimate the numerical error"
    elif error == math.inf:
        verdict, reason = "unresolved", "too few cycles to estimate the numerical error"
    elif margin - allowance.kelvin < error:
        verdict, reason = "unresolved", "the numerical error exceeds the remaining margin"
    else:
        verdict, reason = "pass", "margin left after allowance and numerical error"
    return Assessment(
        r,
        verdict,
        reason,
        float(T.min()),
        float(T.max()),
        lower,
        upper,
        worst,
        tuple(sorted(breaches)),
        allowance,
        error,
        frozenset(seen),
    )


def _numerical_error(
    model: Model,
    run: MissionResult,
    finer: MissionResult,
    requirements: Iterable[Requirement],
    cycles: range,
    *,
    periodic: bool,
) -> dict[str, float]:
    """Time-step error plus distance from the periodic state [K] of every limit that applies."""
    ratio = _step_ratio(model, run, finer)
    applied = [r for r in requirements if _blocks(run, r, cycles, periodic)[0]]
    first = next(s.first for s in run.spans if s.cycle == cycles.start)
    t = run.t[first:]
    alike = _switches(run) == _switches(finer)
    error = {}
    for r in applied:
        if alike:
            # Same switching: compare the histories, which leaves no room for
            # errors that cancel in the extremes.
            j = run.nodes.index(r.node)
            change = np.interp(t, finer.t, finer.T[:, j]) - run.T[first:, j]
        else:
            a, b = (_extremes(x, r, cycles, periodic) for x in (run, finer))
            change = a - b
        # First order in the step: the change is the share (1 - ratio) of the error.
        error[r.id] = STEP_SAFETY * float(np.abs(change).max()) / (1.0 - ratio)
    if periodic:
        settling = _settling_error(model, run, applied, cycles)
        error = {name: x + settling[name] for name, x in error.items()}
    return error


def _step_ratio(model: Model, run: MissionResult, finer: MissionResult) -> float:
    """Largest step of the finer run relative to the step it replaces."""
    free = ~model.boundary_mask()
    # Runs of solve_periodic start in their own periodic state, so only the
    # boundaries start alike. A different case then shows as a large change.
    closed = all(np.abs(r.T[-1] - r.T[0])[free].max() < CLOSED_K for r in (run, finer))
    same = ~free if closed else slice(None)
    modes = [{s.mode.start_s: s.mode for s in r.spans} for r in (run, finer)]
    if (
        modes[0] != modes[1]
        or finer.nodes != run.nodes
        or finer.heaters != run.heaters
        or finer.t[-1] != run.t[-1]
        or not np.array_equal(finer.T[0, same], run.T[0, same])
    ):
        raise ValueError("the finer run belongs to another case or start")
    middle = 0.5 * (finer.t[1:] + finer.t[:-1])
    k = np.searchsorted(run.t, middle, side="right") - 1
    ratio = float((np.diff(finer.t) / np.diff(run.t)[k]).max())
    if ratio > 0.75:
        raise ValueError(
            "the finer run must divide every step, also the short ones between events: "
            "reduce its dt further"
        )
    return ratio


def _switches(run: MissionResult) -> list[tuple[float, tuple[str, ...]]]:
    return [(float(run.t[s.first]), s.heaters_on) for s in run.spans]


def _extremes(
    run: MissionResult, r: Requirement, cycles: range, periodic: bool
) -> NDArray[np.float64]:
    """Lowest and highest temperature of the node while the limits hold in these cycles."""
    column = run.T[:, run.nodes.index(r.node)]
    T = np.concatenate([column[a : b + 1] for a, b in _blocks(run, r, cycles, periodic)[0]])
    return np.array([T.min(), T.max()])


def _settling_error(
    model: Model, run: MissionResult, requirements: list[Requirement], cycles: range
) -> dict[str, float]:
    """Distance of the assessed cycles from repeated operation [K] per requirement.

    A heater whose switching never repeats has no periodic state. Compare the
    extremes of the first and second half of the assessed cycles instead.
    """
    if _repeats(run):
        # An error spreads to other nodes but does not grow, so the largest counts.
        return dict.fromkeys((r.id for r in requirements), _periodic_distance(model, run))
    _check_paths_to_boundary(model)
    half = len(cycles) // 2
    # A slow drift changes little from half to half. If a fraction q of it
    # survives one half, q / (1 - q) times the change is still to come.
    spans = _cycle(model, run, -1)
    M = _cycle_map(model, run, spans[0].first, spans[-1].last)
    q = float(np.abs(np.linalg.eigvals(M)).max()) ** half
    first = next(s.first for s in run.spans if s.cycle == cycles.start)
    error = {}
    for r in requirements:
        # Few cycles show few of the moments at which a mode can meet the thermostat.
        always = _blocks(run, r, cycles, True)[0] == [[first, len(run.t) - 1]]
        if len(cycles) < (2 if always else MIN_CYCLES) or q >= 1.0:
            error[r.id] = math.inf
            continue
        a, b = (_extremes(run, r, part, True) for part in (cycles[:half], cycles[-half:]))
        error[r.id] = max(1.0, q / (1.0 - q)) * float(np.abs(a - b).max())
    return error


def governing_case(
    requirement: Requirement, cases: Mapping[str, Assessment | None]
) -> tuple[str | None, Assessment]:
    """Combine one requirement over the cases it has to hold in.

    cases maps every required case to its assessment, or to None if there is
    no result, for example because the orbit is not repeatable. Returns the
    case with the worst verdict, among equal ones the one with the least margin
    left after the allowance, and its assessment. The verdict becomes "not assessed"
    if nothing failed although a case or a mode is missing.
    """
    if not cases:
        raise ValueError("name at least one case")
    found = {name: a for name, a in cases.items() if a is not None}
    if any(a.requirement != requirement for a in found.values()):
        raise ValueError(f"an assessment belongs to another requirement than {requirement.id!r}")
    judged = {name: a for name, a in found.items() if a.verdict != "not applicable"}
    missing = [f"no result for {name!r}" for name, a in cases.items() if a is None]
    seen = frozenset[str]().union(*(a.modes_seen for a in judged.values()))
    missing += [f"mode {name!r} was not run" for name in requirement.modes if name not in seen]
    if not judged:
        reason = "; ".join(missing) or "no case has a mode in which it applies"
        return None, Assessment(requirement, "not assessed", reason)

    def order(name: str) -> tuple[int, float]:
        a = judged[name]
        margin = a.adjusted_margin_k if a.adjusted_margin_k is not None else a.margin_k
        return SEVERITY.index(a.verdict), math.inf if margin is None else margin

    name = min(judged, key=order)
    result = judged[name]
    if missing and result.verdict in ("pass", "unresolved"):
        result = replace(result, verdict="not assessed", reason="; ".join(missing))
    return name, result
