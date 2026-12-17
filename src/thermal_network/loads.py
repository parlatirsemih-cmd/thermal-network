"""Time-dependent heat loads given as tables (D-013).

A load table holds, for a set of nodes, heat loads [W] at given times [s].
Between two times the load varies linearly; a time written twice marks a jump
(e.g. eclipse entry). The transient solver uses the exact average of the load
over each time step, so the energy put into the network is exact even when a
jump falls inside a step.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray


class LoadTable:
    """Piecewise-linear heat loads for a set of nodes.

    Args:
        times: Times [s], at least two, non-decreasing. A time may appear twice
            in a row to describe a jump; never three times.
        loads: Node name -> loads [W] at ``times``, one value per time.

    The table keeps copies of ``times`` and ``loads``; its own ``times`` and
    ``values`` arrays are read-only.

    Raises:
        ValueError: If the times or loads are malformed or not finite.
    """

    def __init__(self, times: ArrayLike, loads: Mapping[str, ArrayLike]) -> None:
        t = np.array(times, dtype=np.float64)  # own copy: see "read-only" below
        if t.ndim != 1 or t.size < 2:
            raise ValueError("times must be a 1-D array with at least two entries")
        if not np.all(np.isfinite(t)):
            raise ValueError("times must be finite")
        dt = np.diff(t)
        if np.any(dt < 0.0):
            raise ValueError("times must be non-decreasing")
        if np.any((dt[:-1] == 0.0) & (dt[1:] == 0.0)):
            raise ValueError("a time may appear at most twice (a jump), not three times")
        if t[-1] <= t[0]:
            raise ValueError("times must span a positive interval")
        if not loads:
            raise ValueError("loads must name at least one node")

        names = tuple(loads)
        values = np.empty((len(names), t.size), dtype=np.float64)
        for row, name in enumerate(names):
            v = np.asarray(loads[name], dtype=np.float64)
            if v.shape != t.shape:
                raise ValueError(f"loads[{name!r}] must have {t.size} values, got shape {v.shape}")
            if not np.all(np.isfinite(v)):
                raise ValueError(f"loads[{name!r}] must be finite")
            values[row] = v

        self.times: NDArray[np.float64] = t
        self.names: tuple[str, ...] = names
        self.values: NDArray[np.float64] = values
        # Integral of each load from times[0] to times[k] (trapezoids are exact
        # for piecewise-linear data; a jump is a zero-width segment and adds 0).
        segments = 0.5 * (values[:, 1:] + values[:, :-1]) * dt
        self._cumulative: NDArray[np.float64] = np.concatenate(
            [np.zeros((len(names), 1)), np.cumsum(segments, axis=1)], axis=1
        )
        # The integrals above are computed once; a later change of times or
        # values would not reach them. Read-only arrays make such a change an
        # error instead of a silently wrong mean.
        for array in (self.times, self.values, self._cumulative):
            array.flags.writeable = False

    @property
    def t_start(self) -> float:
        """First time of the table [s]."""
        return float(self.times[0])

    @property
    def t_end(self) -> float:
        """Last time of the table [s]."""
        return float(self.times[-1])

    def mean(self, t0: float, t1: float) -> NDArray[np.float64]:
        """Exact average of every load over [t0, t1] [W], in ``names`` order.

        Raises:
            ValueError: If t0 >= t1 or the interval is not inside the table.
        """
        if not t0 < t1:
            raise ValueError(f"need t0 < t1, got t0 = {t0!r}, t1 = {t1!r}")
        if t0 < self.t_start or t1 > self.t_end:
            raise ValueError(
                f"interval [{t0:g}, {t1:g}] s is outside the load table "
                f"[{self.t_start:g}, {self.t_end:g}] s"
            )
        return (self._integral(t1) - self._integral(t0)) / (t1 - t0)

    def _integral(self, t: float) -> NDArray[np.float64]:
        """Integral of every load from t_start to t [J]."""
        # Last index with times[k] <= t; for a jump at t this is the value after
        # the jump, whose segment starts at t, so the partial integral is 0.
        k = int(np.searchsorted(self.times, t, side="right")) - 1
        if k >= self.times.size - 1:
            return self._cumulative[:, -1].copy()
        t_k, t_next = self.times[k], self.times[k + 1]
        v_k, v_next = self.values[:, k], self.values[:, k + 1]
        v_t = v_k + (v_next - v_k) * (t - t_k) / (t_next - t_k)
        partial = 0.5 * (v_k + v_t) * (t - t_k)
        return np.asarray(self._cumulative[:, k] + partial, dtype=np.float64)
