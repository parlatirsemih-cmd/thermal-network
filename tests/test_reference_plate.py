"""R-02 regression against stored data and independent limiting cases."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import r02_case as case  # noqa: E402
from r02_plate import REFERENCE, compare, nodal, reference  # noqa: E402


def test_r02_frozen_fem_vs_network():
    expected = reference()
    network = nodal()
    result = compare(network.temperature, expected)
    assert expected.shape == (181, 4)
    assert result["max_abs_K"] <= case.TOL_K
    assert np.allclose(expected.max(axis=0), [284.27, 291.13, 287.34, 290.54], atol=0.03, rtol=0)
    assert np.argmax(expected[:, 1]) == 60
    assert np.argmax(expected[:, 0]) > 60  # delayed response at the cold edge
    # Regression limits a little above today's differences, not a claim of accuracy (D-033).
    for patch, limit in {"mount": 0.02, "heater": 0.12, "upper": 0.03, "far": 0.05}.items():
        assert result["patch_max_abs_K"][patch] <= limit, patch
    assert network.mount_J == pytest.approx(117.348, abs=0.5)
    assert network.radiation_J == pytest.approx(36.067, abs=0.3)
    assert network.stored_J + network.mount_J + network.radiation_J == pytest.approx(360, abs=1e-6)


@pytest.mark.parametrize("method", ["nodal", "fem"])
def test_isolated_uniform_plate_matches_exact_pulse(method, monkeypatch):
    if method == "fem":
        pytest.importorskip("skfem")
        from r02_fem import fem

        run = fem
    else:
        run = nodal
    monkeypatch.setattr(case, "HEATER", (0, 0.12, 0, 0.08))
    result = run(1, 1, contact=0, eps=0)
    rise = 6 * np.minimum(np.arange(181), 60) / (2700 * 900 * 0.002 * 0.12 * 0.08)
    for curve in result.temperature.T:
        np.testing.assert_allclose(curve, 280 + rise, atol=1e-8, rtol=0)
    assert result.mount_J == result.radiation_J == 0


def test_fem_reproduces_reference():
    pytest.importorskip("skfem")
    from r02_fem import fem

    new = fem()
    np.testing.assert_allclose(new.temperature, reference(), rtol=0, atol=1e-7)
    assert new.balance < case.TOL_BALANCE


def test_warmer_when_heat_losses_removed():
    default = nodal(1, 1)
    insulated = nodal(1, 1, contact=0)
    reflective = nodal(1, 1, eps=0)
    assert insulated.mount_J == reflective.radiation_J == 0
    assert np.all(insulated.temperature[-1] > default.temperature[-1])
    assert np.all(reflective.temperature[-1] > default.temperature[-1])


@pytest.mark.parametrize(
    "n,rate,g,eps",
    [
        (0, 1, 0.25, 0.8),
        (1.5, 1, 0.25, 0.8),
        (1, 0, 0.25, 0.8),
        (1, 1, -1, 0.8),
        (1, 1, np.inf, 0.8),
        (1, 1, 0.25, np.nan),
        (1, 1, 0.25, 1.1),
    ],
)
def test_bad_plate_inputs(n, rate, g, eps):
    with pytest.raises(ValueError):
        nodal(n, rate, contact=g, eps=eps)


@pytest.mark.parametrize("damage", ["units", "order", "time", "missing", "nan", "start"])
def test_bad_reference_file(tmp_path, damage):
    rows = REFERENCE.read_text().splitlines()
    if damage == "units":
        rows[0] = rows[0].replace("_K", "_C")
    if damage == "order":
        rows[0] = rows[0].replace("mount_K,heater_K", "heater_K,mount_K")
    if damage == "time":
        rows[2] = rows[1]
    if damage == "missing":
        rows.pop()
    if damage == "nan":
        rows[12] = "11,nan,280,280,280"
    if damage == "start":
        rows[1] = "0,280,280,279,280"
    path = tmp_path / "broken.csv"
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError):
        reference(path)


def test_comparison_detects_a_single_bad_sample():
    ref = reference()
    other = ref.copy()
    other[127, 3] -= 0.2
    result = compare(other, ref)
    assert result["max_abs_K"] > case.TOL_K
    assert result["signed_K"] == pytest.approx(-0.2)
    assert result["patch"] == "far" and result["time_s"] == 127
    with pytest.raises(ValueError):
        compare(other[:1], ref)
    other[0, 0] = np.nan
    with pytest.raises(ValueError):
        compare(other, ref)


def test_final_energy_guard():
    with pytest.raises(RuntimeError, match="final energy"):
        case.History(reference(), 100, 10, 10, 0)
