"""Cross-check the note 06–07 example against V-24."""

import sys
from pathlib import Path

import pytest
from enclosure_reference import reference

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import enclosure_uncertainty as example  # noqa: E402

from thermal_network import linearized_uncertainty  # noqa: E402


def test_v24_concentric_shell_balance():
    t, area = example.solve({k: p.nominal for k, p in example.INPUTS.items()})
    expected, exchange, _, _ = reference()
    assert area == pytest.approx(exchange, rel=1e-12)
    assert t == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize("fraction", [0.01, 0.005])
def test_v24_signed_effects(fraction):
    result = linearized_uncertainty(example.response, example.INPUTS, fraction=fraction)["T_K"]
    _, _, effects, u = reference()
    assert result.effect == pytest.approx(effects, rel=1e-6)
    assert result.u == pytest.approx(u, rel=1e-6)
