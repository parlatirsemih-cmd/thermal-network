"""Checks of the 3U review report (examples/cubesat_report.py, D-050)."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples"))
import cubesat_evidence as evidence  # noqa: E402
import cubesat_report as report  # noqa: E402
from cubesat_3u_data import DATA, unit  # noqa: E402

FOLDER = ROOT / "examples" / "reports" / "cubesat_3u"
PAGES = ("report.md", "assumptions.md")


@pytest.fixture(scope="module")
def stored() -> evidence.Evidence:
    return evidence.load(FOLDER)


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_the_pages_come_from_the_files_next_to_them(stored: evidence.Evidence) -> None:
    assert report.report_page(stored, figure=True) == text(FOLDER / "report.md")
    assert report.assumptions_page(stored) == text(FOLDER / "assumptions.md")


def test_the_report_belongs_to_the_current_design(stored: evidence.Evidence) -> None:
    """Fails if the design or its data change and the report is not made again."""
    units = ["1" if r["unit"] == 1.0 else r["unit"] for r in stored.inputs]  # read as a number
    assert units == [unit(name) for name in DATA]
    assert [(r["input"], r["source"]) for r in stored.inputs] == [
        (name, d.source) for name, d in DATA.items()
    ]
    assert [r["value"] for r in stored.inputs] == pytest.approx([d.value for d in DATA.values()])
    heat = evidence.design_study.demand(evidence.DESIGN)
    power = evidence.power(heat)
    for key in ("left_W", "output_W", "heater_demand_W"):
        assert power[key] == pytest.approx(
            stored.facts["power"][key], rel=0, abs=evidence.TOLERANCE
        )
    assert power["demand_W"] == pytest.approx(
        stored.facts["power"]["demand_W"], rel=0, abs=evidence.TOLERANCE
    )


def test_units_of_the_inputs() -> None:
    assert (unit("t_long_face"), unit("battery_side"), unit("G_boards")) == ("m", "m", "W/K")
    assert (unit("obliquity"), unit("survival_limit_battery"), unit("foil_eps")) == (
        "deg",
        "degC",
        "1",
    )
    with pytest.raises(KeyError):
        unit("something_new")


def test_heat_paths_of_every_node_add_up_to_zero(stored: evidence.Evidence) -> None:
    """Averaged over orbits that repeat, a node stores nothing."""
    sums: dict[tuple[str, str], float] = {}
    for r in stored.heat:
        sums[r["case"], r["node"]] = sums.get((r["case"], r["node"]), 0.0) + r["heat [W]"]
    assert len(sums) == 2 * len(evidence.boards.NODES)
    assert max(map(abs, sums.values())) < 0.005
    heaters = sum(r["heat [W]"] for r in stored.heat if r["from"] == "heater")
    # thermostats hold a little more than the constant 1.18 W of D-053
    assert 1.18 < heaters < 1.35


def test_interval_of_a_quantile_from_ranks() -> None:
    values = [float(x) for x in range(10, 0, -1)]
    # median of ten values: ranks 2 and 9, as in tables of the sign test
    assert report.rank_interval(values, 0.5) == [2.0, 9.0]
    assert report.rank_interval(values, 0.95)[1] == 10.0


@pytest.mark.parametrize("page", PAGES)
def test_links_of_the_pages_lead_somewhere(page: str) -> None:
    links = re.findall(r"\]\(([^)#]+)(?:#([^)]+))?\)", text(FOLDER / page))
    assert links
    for target, anchor in links:
        path = (FOLDER / target).resolve()
        assert path.is_file(), target
        if anchor:
            headings = re.findall(r"^#+ (.+)$", text(path), flags=re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}
            assert anchor in slugs


def test_saved_evidence_reads_back_unchanged(stored: evidence.Evidence, tmp_path: Path) -> None:
    evidence.save(stored, tmp_path)
    assert evidence.load(tmp_path) == stored
    assert evidence.compare(stored, evidence.load(tmp_path))[0] == 0.0
    for name in (*(f"{t}.csv" for t in evidence.TABLES), "facts.json"):
        assert text(tmp_path / name) == text(FOLDER / name), name


def test_compare_finds_the_largest_change(stored: evidence.Evidence) -> None:
    rows = [dict(r) for r in stored.temperatures]
    rows[3]["battery [degC]"] += 0.02
    rows[9]["payload [degC]"] -= 0.05
    size, where = evidence.compare(stored, replace(stored, temperatures=rows))
    assert size == pytest.approx(0.05)
    assert where == "temperatures 10 payload [degC]"


def test_another_verdict_or_a_missing_row_is_no_rounding_error(
    stored: evidence.Evidence,
) -> None:
    rows = [dict(r) for r in stored.requirements]
    rows[1]["verdict"] = "fail"
    with pytest.raises(ValueError, match="requirements 2 verdict: 'pass' became 'fail'"):
        evidence.compare(stored, replace(stored, requirements=rows))
    with pytest.raises(ValueError, match="samples"):
        evidence.compare(stored, replace(stored, samples=stored.samples[:-1]))


def test_versions_of_the_code_may_differ(stored: evidence.Evidence) -> None:
    other = stored.facts | {"code": {"thermal_network": "9.9.9"}}
    assert evidence.compare(stored, replace(stored, facts=other))[0] == 0.0


def test_a_failed_limit_reaches_the_first_lines(stored: evidence.Evidence) -> None:
    rows = [dict(r) for r in stored.requirements]
    operating = [r for r in rows if not r["requirement"].startswith("SURVIVAL")]
    for r in operating:
        r["verdict"] = "pass"
    page = report.report_page(replace(stored, requirements=rows), figure=False)
    assert f"{len(operating)} of {len(operating)} operating limits pass" in page
    assert "All of them hold with their allowance." in page
    operating[1]["verdict"] = "fail"
    page = report.report_page(replace(stored, requirements=rows), figure=False)
    assert f"{len(operating) - 1} of {len(operating)} operating limits pass" in page
    assert "Coldest battery:\n   fail, margin" in page
    assert "| fail |" in page and "temperatures.png" not in page


def test_a_model_choice_larger_than_the_margin_is_an_open_point(
    stored: evidence.Evidence,
) -> None:
    rows = [dict(r) for r in stored.assumptions]
    for r in rows:
        if r["kind"] == "model":
            r["battery hottest, low"] = r["transceiver hottest, low"] = 0.1
    limits = [dict(r) for r in stored.requirements]
    for r in limits:
        if r["requirement"] in ("MAX battery", "MAX transceiver"):
            r["margin [K]"], r["allowance [K]"] = 9.0, 7.0
    calm = replace(stored, assumptions=rows, requirements=limits)
    assert report.beyond_the_allowance(calm) == "None of them uses up a hot margin that is left."
    rows[1]["transceiver hottest, low"] = 30.0
    found = " ".join(report.beyond_the_allowance(calm).split())
    assert "the transceiver gets 30.0 K hotter" in found and "battery" not in found
    limits[0]["allowance [K]"] = 9.5  # already an open point of its own
    rows[1]["battery hottest, low"] = 30.0
    assert "battery" not in report.beyond_the_allowance(calm)


def test_curves_beyond_the_table_are_measured(stored: evidence.Evidence) -> None:
    operating = [r for r in stored.requirements if not r["requirement"].startswith("SURVIVAL")]
    before = report.outside(stored, operating)
    assert 0.0 < before < 2.5
    rows = [dict(r) for r in stored.temperatures]
    battery = next(r for r in operating if r["requirement"] == "MAX battery")
    rows[5]["battery [degC]"] = battery["reached [degC]"] + 4.0
    assert report.outside(replace(stored, temperatures=rows), operating) == pytest.approx(4.0)


def test_check_ends_with_an_error_if_a_number_differs(
    stored: evidence.Evidence, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(report, "collect", lambda: stored)
    report.check(FOLDER)
    assert "Largest difference 0.0e+00" in capsys.readouterr().out
    rows = [dict(r) for r in stored.temperatures]
    rows[0]["battery [degC]"] += 2 * evidence.TOLERANCE
    monkeypatch.setattr(report, "collect", lambda: replace(stored, temperatures=rows))
    with pytest.raises(SystemExit, match="not reproduced within 0.001"):
        report.check(FOLDER)


def test_pages_without_matplotlib(
    stored: evidence.Evidence, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(e: evidence.Evidence, path: Path) -> None:
        raise ModuleNotFoundError("No module named 'matplotlib'", name="matplotlib")

    monkeypatch.setattr(report, "draw", missing)
    evidence.save(stored, tmp_path)
    report.write_pages(tmp_path)
    assert text(tmp_path / "report.md") == report.report_page(stored, figure=False)


def test_short_passes_are_cooler_than_constant_transmission(stored: evidence.Evidence) -> None:
    """The transmitter is on for PASS_S per orbit in one of the model assumptions."""
    short = evidence.hottest_with_short_passes(evidence.HOTTEST_TRANSCEIVER, "transceiver")
    x = evidence.design_study.nominal(evidence.DESIGN)
    always = evidence.outputs(x, {})["transceiver hottest"]
    row = next(r for r in stored.assumptions if r["assumption"] == "Transmits all the time")
    assert short - always == pytest.approx(
        row["transceiver hottest, low"], rel=0, abs=evidence.TOLERANCE
    )
    assert short < always


def test_shares_of_cells_are_shown_as_numbers_of_cells() -> None:
    share = evidence.boards.share
    assert report.covered("cells", share(7, "+y")) == "62 %, 7 cells"
    assert report.covered("end_cells", share(2, "+x")) == "60 %, 2 cells"
    assert report.covered("cells", 1.0) == "100 %"
    assert report.covered("standoff", 0.01) is None


def test_the_thinnest_margins_are_named(stored: evidence.Evidence) -> None:
    operating = [r for r in stored.requirements if not r["requirement"].startswith("SURVIVAL")]
    assert all(r["verdict"] == "pass" for r in stored.requirements if r["limit [degC]"] != "")
    text_ = report.not_passed(operating)
    assert "hot transceiver with 0.1 K" in text_ and "hot battery with 1.2 K" in text_
    broken = [dict(r) for r in operating]
    broken[0]["verdict"] = "fail"
    assert "Hottest battery" in report.not_passed(broken)
