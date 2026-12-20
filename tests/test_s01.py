"""S-01 data generation, missing records, profile identity and FEM checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import r02_case as c  # noqa: E402
import s01_data as s01  # noqa: E402
from r02_plate import nodal, reference  # noqa: E402


@pytest.fixture()
def dataset(tmp_path):
    out = tmp_path / "run"
    s01.generate(out)
    return out


def test_reproducibility_and_clean_separation(dataset, tmp_path):
    other = tmp_path / "copy"
    changed = tmp_path / "new"
    s01.generate(other)
    s01.generate(changed, seed=902)
    for name in ("calibration.csv", "holdout.csv", "settings.json", "audit/truth.json"):
        assert (dataset / name).read_bytes() == (other / name).read_bytes()
    for role in s01.ROLES:
        assert (dataset / f"{role}.csv").read_bytes() != (changed / f"{role}.csv").read_bytes()
    with pytest.raises(FileExistsError):
        s01.generate(dataset)
    settings = json.loads((dataset / "settings.json").read_text())
    assert settings["starting_model"] == {"contact_W_per_K": 0.20, "emissivity": 0.70}
    assert settings["source"] == "synthetic"
    truth = json.loads((dataset / "audit/truth.json").read_text())
    assert truth["true_contact_W_per_K"] == 0.25
    assert truth["true_emissivity"] == 0.8
    assert not set(("true_contact_W_per_K", "true_emissivity")) & settings.keys()
    with pytest.raises(ValueError, match="source or role"):
        s01.load_s01(dataset / "holdout.csv", role="calibration")
    (dataset / "holdout.csv").unlink()
    (dataset / "audit/truth.json").unlink()
    assert len(s01.load_s01(dataset / "calibration.csv", role="calibration").usable) == 720


@pytest.mark.parametrize("role,energy,stream", [("calibration", 360, 0), ("holdout", 420, 1)])
def test_synthetic_observations(dataset, role, energy, stream):
    run = s01.load_s01(dataset / f"{role}.csv", role=role)
    assert len(run.observations) == 724 and len(run.usable) == 720
    assert run.energy_J == energy
    assert sum(r.quality == "suspect" for r in run.observations) == 1
    assert sum(r.temperature_K is None for r in run.observations) == 3
    clean = reference(s01.FILES[role])
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([901, stream])))
    noise = rng.normal(0, 0.05, (181, 4))
    offsets = [0.08, -0.06, 0.04, -0.03]
    for i, r in enumerate(run.observations):
        t, j = divmod(i, 4)
        assert r.time_s == t and r.sensor == list(c.PATCHES)[j]
        assert c.PATCHES[r.sensor] == r.bounds_m
        if r.quality == "missing":
            assert r.sensor == "upper" and r.temperature_K is None
            continue
        spike = 1.5 if r.quality == "suspect" else 0
        assert r.temperature_K == pytest.approx(
            clean[t, j] + offsets[j] + noise[t, j] + spike, abs=1e-8
        )
    assert 0.045 < noise.std() < 0.055


def test_s01_rejects_complete_frame_loss_and_changed_power(dataset):
    path = dataset / "calibration.csv"
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:5] + rows[9:]))
    with pytest.raises(ValueError, match="sample count"):
        s01.load_s01(path, role="calibration")
    for j in range(1, 5):
        fields = rows[j].split(",")
        fields[11] = "1"
        rows[j] = ",".join(fields)
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="excitation"):
        s01.load_s01(path, role="calibration")


@pytest.mark.parametrize(
    "bad",
    [
        np.ones(179),
        np.zeros(180),
        np.full(180, np.inf),
        np.full(180, -1.0),
        np.full(180, np.nan),
        np.ones((180, 1)),
    ],
)
def test_profile_support(bad):
    with pytest.raises(ValueError):
        c.heater_profile(bad)


def test_two_pulses_integrate_exactly(monkeypatch):
    power = s01.power("holdout")
    assert np.array_equal(np.flatnonzero(np.diff(power)) + 1, [15, 45, 90, 135])
    assert power[15] == 8 and power[90] == 4
    monkeypatch.setattr(c, "HEATER", (0, c.LENGTH, 0, c.WIDTH))
    run = nodal(1, 2, contact=0, eps=0, power_W=power)
    assert run.supplied_J == pytest.approx(420)
    expected = 280 + np.r_[0, np.cumsum(power)] / 46.656
    for series in run.temperature.T:
        np.testing.assert_allclose(series, expected, rtol=0, atol=1e-8)


def test_s01_holdout_regeneration():
    pytest.importorskip("skfem")
    from r02_fem import fem

    run = fem(power_W=s01.power("holdout"))
    np.testing.assert_allclose(run.temperature, reference(s01.FILES["holdout"]), rtol=0, atol=1e-7)
    assert run.supplied_J == 420 and run.balance < c.TOL_BALANCE


def test_audit_has_no_holdout_dependency(dataset, monkeypatch):
    import s01_baseline as baseline

    (dataset / "holdout.csv").unlink()
    (dataset / "audit/truth.json").unlink()

    def cheap(**kwargs):
        from types import SimpleNamespace

        delta = 0.2 if kwargs else 0
        return SimpleNamespace(temperature=reference() + delta)

    monkeypatch.setattr(baseline, "nodal", cheap)
    rms = baseline.audit(dataset)
    assert rms["noise_K"] == pytest.approx(0.051279, abs=1e-6)
    assert rms["fem_minus_nodal_K"] == pytest.approx(0)
    assert rms["parameter_effect_K"] == pytest.approx(0.2)
    assert rms["residual_K"] > 0.2
    assert (
        len((dataset / "audit/synthetic_calibration_residuals.csv").read_text().splitlines()) == 721
    )
