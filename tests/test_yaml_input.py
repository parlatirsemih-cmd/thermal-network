"""The optional YAML reader builds the same Model as the Python API."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from models import expected_mixed, make_mixed_model

from thermal_network import load_model_yaml, solve_steady, solve_transient

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "three_node_mixed.yaml"


def test_v03_yaml_model_and_transient() -> None:
    m = load_model_yaml(EXAMPLE)
    other = make_mixed_model(T0=293.15, capacitance=50.0)
    assert m.nodes == other.nodes
    assert m.conductors == other.conductors
    assert m.radiative_links == other.radiative_links
    np.testing.assert_allclose(solve_steady(m), expected_mixed(), rtol=0, atol=1e-9)
    _, T = solve_transient(m, 1000, 10)
    _, reference = solve_transient(other, 1000, 10)
    np.testing.assert_array_equal(T, reference)


def test_yaml_literal_names_order_and_exponents(tmp_path: Path) -> None:
    path = tmp_path / "input.yaml"
    path.write_text(
        """version: 1
conductors: [{a: on, b: off, G_W_per_K: 1e-2}]
nodes:
  - {name: off, boundary_K: 300}
  - {name: on, capacitance_J_per_K: 1.0e2, T0_K: 200, q_W: -0.5}
""",
        encoding="utf-8-sig",
    )
    m = load_model_yaml(str(path))
    assert [n.name for n in m.nodes] == ["off", "on"]
    np.testing.assert_allclose(solve_steady(m), [300, 250])


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("", "mapping"),
        ("version: 1", "missing field 'nodes'"),
        ("version: 2\nnodes: []", "version"),
        ("version: 1\nnodes: []", "cannot be empty"),
        ("version: 1\nnodes: {}", "list"),
        ("nodes: []", "missing field 'version'"),
        ("version: 1\nversion: 1\nnodes: []", "duplicate field"),
        ("version: 1\nnodes: []\nsurfaces: []", "unknown field"),
        ("version: 1\nnodes: [{name: a, boundary_K: 3, boundary_K: 300}]", "duplicate field"),
        ("version: 1\nnodes: [{name: a, boundary_K: 3, q_W: 1}]", "excludes"),
        ("version: 1\nnodes: [{name: a, boundary_K: -1}]", "kelvin"),
        ("version: 1\nnodes: [{name: a, T0_K: 300}]", "capacitance"),
        ("version: 1\nnodes: [{name: a, T0_C: 20, capacitance_J_per_K: 2}]", "T0_C"),
        (
            "version: 1\nnodes: [{name: a, boundary_K: 1}, {name: a, boundary_K: 2}]",
            "duplicate node",
        ),
        ("version: 1\nnodes: [{name: '', boundary_K: 2}]", "non-empty"),
        (
            "version: 1\nnodes: [{name: a, boundary_K: 3}]\n"
            "conductors: [{a: a, b: z, G_W_per_K: 1}]",
            "unknown node",
        ),
        (
            "version: 1\nnodes: [{name: a, boundary_K: 3}]\n"
            "radiative_links: [{a: a, b: a, R_m2: 1}]",
            "different nodes",
        ),
        ("version: 1\nnodes: [", "invalid model YAML"),
        ("version: 1\n---\nversion: 1", "invalid model YAML"),
        ("version: 1\nnodes: &a [*a]", "aliases"),
        ("!!python/object:unknown {}", "tags"),
    ],
)
def test_yaml_invalid_models(tmp_path: Path, data: str, message: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_model_yaml(path)


@pytest.mark.parametrize(
    "token", ["yes", "false", "0x11", "010", "30:30", "1e999", ".nan", ".inf", "20 C", "null", "[]"]
)
def test_yaml_bad_numbers(tmp_path: Path, token: str) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("version: 1\nnodes:\n  - name: a\n    boundary_K: " + token, encoding="utf-8")
    with pytest.raises(ValueError, match=r"nodes\[0\].*boundary_K"):
        load_model_yaml(path)


def test_yaml_extra_is_lazy() -> None:
    code = """
import sys
sys.modules['yaml'] = None
from thermal_network import Model, load_model_yaml, solve_steady
m = Model()
m.add_boundary("wall", 300.0)
assert solve_steady(m)[0] == 300
try:
    load_model_yaml("unused.yaml")
except ImportError as exc:
    assert "thermal-network[yaml]" in str(exc)
else:
    raise AssertionError("expected an optional-dependency error")
"""
    subprocess.run([sys.executable, "-c", code], check=True)
