"""Both historical comparison paths must still work with the seeded 3U builder."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import cubesat_face_radiation as study  # noqa: E402


@pytest.mark.parametrize("approx", [False, True])
def test_comparison_builds_both_networks(monkeypatch, approx):
    cube = study.cubesat
    original = cube.internal_radiation
    links = []

    def build_once(*, quick):
        assert quick
        model = cube.build(dict.fromkeys(cube.NODES, 280.0), ray_seed=2026)
        links.append([(r.a, r.b, r.R) for r in model.radiative_links if "space" not in (r.a, r.b)])
        return {"envelope": dict.fromkeys(cube.NODES, (0, 0, 0, 0))}

    monkeypatch.setattr(cube, "main", build_once)
    study.main(quick=True, approx=approx)
    battery = ("battery", "stack", cube.battery_exchange_area())  # the same in both (D-041)
    assert links[0] == [*study.legacy_links(seed=37), battery]
    new = study.approximate_links(seed=37) if approx else original(seed=2026)
    assert links[1] == [*new, battery]
    assert cube.internal_radiation is original
