"""Integration and data separation checks for the S-01 inverse benchmark."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
import s01_data as data  # noqa: E402
import s01_fit as study  # noqa: E402


@pytest.fixture()
def dataset(tmp_path):
    source = tmp_path / "data"
    data.generate(source)
    return source, tmp_path / "output"


def test_identical_model_noiseless_recovery(dataset):
    folder, _ = dataset
    _, specs = study.settings(folder)
    run = data.load_s01(folder / "calibration.csv", role="calibration")
    truth = {"G": 0.25, "eps": 0.8}
    recovered = study.control(run, specs, truth)
    assert recovered == pytest.approx(truth, rel=study.CONTROL_LIMIT)


def test_bias_study_is_zero_when_the_model_made_the_data():
    from r02_plate import nodal
    from s01_bias import bias

    result = bias(1, nodal(1, 4).temperature)
    assert result["rms_truth_K"] == 0
    assert abs(result["G_percent"]) < 1e-3
    assert abs(result["eps_percent"]) < 1e-3


def test_separated_stages(dataset, monkeypatch):
    folder, out = dataset
    hold = folder / "holdout.csv"
    truth = folder / "audit/truth.json"
    reserved = hold.read_bytes()
    answers = truth.read_bytes()
    hold.unlink()
    truth.unlink()
    small = study.simulate
    events = []

    def fast(x, role, **kwargs):
        events.append(role)
        return small(x, role, small=True)

    monkeypatch.setattr(study, "simulate", fast)
    study.fit(folder, out)
    assert set(events) == {"calibration"}
    with pytest.raises(FileExistsError):
        study.fit(folder, out)
    rec = (out / "fit.json").read_bytes()
    assert json.loads(rec)["calibration"]["initial"]["count"] == 720
    hold.write_bytes(reserved)
    events.clear()

    def no_fit(*args, **kwargs):
        pytest.fail("prediction must not re-fit")

    with monkeypatch.context() as m:
        m.setattr(study, "fit_thermal_run", no_fit)
        result = study.predict(folder, out)
        assert events == ["holdout", "holdout"]
        assert result["final"]["count"] == 720
        assert (out / "fit.json").read_bytes() == rec
        with pytest.raises(FileExistsError):
            study.predict(folder, out)
    from s01_residuals import check

    summary = check(folder, out, refine=False)
    assert summary["holdout"]["pooled"]["rms_K"] == result["final"]["rms_K"]
    truth.write_bytes(answers)
    report = study.recovery(folder, out)
    assert report["noiseless_24_cell_control"]["within_limit"]
    (folder / "calibration.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        study.frozen(folder, out)


def test_prediction_requires_a_frozen_fit(dataset):
    folder, out = dataset
    with pytest.raises(FileNotFoundError):
        study.predict(folder, out)
    assert not out.exists()


def test_lag_never_bridges_missing_observations():
    from s01_residuals import lag_one

    from thermal_network import Residual

    rows = [Residual(t, "p", 280 + e, 280) for t, e in [(0, 1), (1, 2), (4, 7), (5, 8), (6, 9)]]
    assert lag_one(rows) == pytest.approx(1.0)
    assert lag_one(rows[:4]) is None
