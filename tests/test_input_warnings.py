"""Warnings for valid numbers that are probably mistakes (D-048)."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import pytest

from thermal_network import (
    CircularOrbit,
    Cutoff,
    Environment,
    Heater,
    InputWarning,
    MissionCase,
    MissionMode,
    Model,
    Requirement,
    Surface,
    design_environments,
    grey_body_R,
    orbital_loads,
    radiosity_R,
    solve_mission,
    solve_transient,
    sso_beta_deg,
    sso_inclination,
)

ORBIT = CircularOrbit(400e3, 0.0)
SPACE = Environment(1361.0, 240.0, 0.3, source_altitude=30e3)


def heater(on: float, off: float) -> Heater:
    return Heater("h", "a", "a", 1.0, on, off, 60.0)


def surface(area: float) -> Surface:
    return Surface("a", area, 0.5, 0.8, (0.0, 0.0, 1.0))


@pytest.mark.parametrize(
    "call,message",
    [
        (lambda: Model().add_node("a", 1.0, 25.0), "T0 of 'a' is 25 K.*25 degC is 298.15 K"),
        (lambda: Model().add_node("a", 1.0, 0.0), "T0 of 'a' is 0 K"),
        (lambda: Model().add_boundary("lab", 20.0), "T of 'lab' is 20 K"),
        (lambda: MissionMode(0.0, "on", boundary_k={"lab": 20.0}), "boundary_k.'lab'. is 20 K"),
        (lambda: heater(2.0, 5.0), "on_below_k of 'h' is 2 K"),
        (lambda: Cutoff("a", 60.0, 55.0), "close_below_k of 'a' is 55 K"),
        (lambda: Requirement("MIN", "a", "test", lower_k=0.0), "limit of 'MIN' is 0 K"),
        (lambda: surface(340.0), "area of 'a' is 340 m.2.*340 cm.2 is 0.034 m.2"),
        (lambda: grey_body_R(0.8, 100.0, 0.8, 100.0, 1.0), "the larger area is 100 m.2"),
        (lambda: radiosity_R([100.0], [0.8], [[0.0]]), "the largest area is 100 m.2"),
        (lambda: design_environments(0.9, 128.0), "0.9 rad is 51.5662 deg"),
        (lambda: sso_beta_deg(1.7, 10.5, 0.0), "inclination_deg is 1.7 deg"),
    ],
)
def test_a_wrong_unit_warns_at_the_line_of_the_user(
    call: Callable[[], object], message: str
) -> None:
    with pytest.warns(InputWarning, match=message) as record:
        call()
    assert {w.filename for w in record} == {__file__}


def test_usual_values_do_not_warn() -> None:
    """The suite turns every InputWarning into an error."""
    m = Model()
    m.add_boundary("space", 2.7)
    m.add_boundary("helium", 4.2)
    m.add_boundary("shroud", 77.0)  # liquid nitrogen
    m.add_node("a", 100.0, 77.0)
    heater(275.0, 278.0)
    Requirement("R", "a", "test", 233.15, 398.15)
    surface(10.0)
    for inclination in (0.0, 5.0, 51.6, 97.4, 180.0):
        design_environments(inclination, 128.0)
    sso_beta_deg(sso_inclination(500e3), 10.5, 0.0)


def plate(times_added: int) -> tuple[Model, list[Surface]]:
    m = Model()
    m.add_node("a", 500.0, 280.0)
    m.add_boundary("space", 3.0)
    surfaces = [surface(0.01), Surface("a", 0.01, 0.5, 0.8, (0.0, 0.0, -1.0))]
    for _ in range(times_added):
        for s in surfaces:
            s.add_to(m)
    return m, surfaces


def test_a_surface_added_twice_warns_and_still_counts_twice() -> None:
    m, _ = plate(1)
    assert sum(link.R for link in m.radiative_links) == pytest.approx(0.016)
    with pytest.warns(InputWarning, match="equal surface of 'a' was added before") as record:
        m, surfaces = plate(2)
    assert len(record) == 2 and {w.filename for w in record} == {__file__}
    assert sum(link.R for link in m.radiative_links) == pytest.approx(0.032)
    other, _ = plate(0)
    surfaces[0].add_to(other)  # the same surface in another model is fine


def test_orbital_loads_without_emission_warn_in_both_solvers() -> None:
    m, surfaces = plate(0)
    loads = orbital_loads(ORBIT, surfaces, SPACE, ORBIT.period)
    dt = ORBIT.period / 60
    with pytest.warns(InputWarning, match="'a' absorb orbital loads but have no") as record:
        solve_transient(m, ORBIT.period, dt, loads)
    assert record[0].filename == __file__
    with pytest.warns(InputWarning, match="add_to") as record:
        solve_mission(m, MissionCase(ORBIT.period, (MissionMode(0.0, "on"),)), dt, loads)
    assert record[0].filename == __file__


def test_emission_through_other_links_is_enough() -> None:
    """A link to a boundary by hand, or a surface that cannot emit, is no mistake."""
    m, surfaces = plate(0)
    m.add_radiative_link("space", "a", 0.01)
    solve_transient(
        m, ORBIT.period, ORBIT.period / 60, orbital_loads(ORBIT, surfaces, SPACE, ORBIT.period)
    )
    mirror = [Surface("a", 0.01, 0.1, 0.0, (0.0, 0.0, 1.0))]
    m, _ = plate(0)
    solve_transient(
        m, ORBIT.period, ORBIT.period / 60, orbital_loads(ORBIT, mirror, SPACE, ORBIT.period)
    )


def test_warnings_can_be_silenced_for_a_cryogenic_model() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=InputWarning)
        Model().add_node("detector", 1.0, 40.0)
    assert record == []
