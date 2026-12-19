"""Version 1 network files (D-031). Imported only by load_model_yaml."""

from __future__ import annotations

import math
import re
from pathlib import Path

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode
from yaml.tokens import AliasToken, AnchorToken, TagToken

from thermal_network.model import Model

# Explicit decimal grammar avoids YAML 1.1 octal, sexagesimal and boolean
# conversions. Scientific notation such as 1e-3 is unambiguous.
_NUMBER = re.compile(r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _mapping(node: Node | None, path: str, allowed: set[str]) -> dict[str, Node]:
    if not isinstance(node, MappingNode):
        raise ValueError(f"{path}: expected a mapping")
    fields: dict[str, Node] = {}
    for key, value in node.value:
        if not isinstance(key, ScalarNode) or key.value not in allowed:
            raise ValueError(f"{path}: unknown field {key.value!r}, expected {sorted(allowed)}")
        if key.value in fields:
            raise ValueError(f"{path}: duplicate field {key.value!r}")
        fields[key.value] = value
    return fields


def _text(fields: dict[str, Node], key: str) -> str:
    if key not in fields:
        raise ValueError(f"missing field {key!r}")
    item = fields[key]
    if not isinstance(item, ScalarNode) or not item.value or item.value.strip() != item.value:
        raise ValueError(f"{key} must be a non-empty scalar without surrounding whitespace")
    return str(item.value)


def _number(fields: dict[str, Node], key: str) -> float:
    raw = _text(fields, key)
    if not _NUMBER.fullmatch(raw) or not math.isfinite(float(raw)):
        raise ValueError(f"{key} must be a finite decimal number, got {raw!r}")
    return float(raw)


def read_network(path: str | Path) -> Model:
    """Parse just the expected tree. Never construct Python objects from tags."""
    source = Path(path).read_text(encoding="utf-8-sig")
    try:
        for token in yaml.scan(source, Loader=yaml.BaseLoader):
            if isinstance(token, (AliasToken, AnchorToken, TagToken)):
                raise ValueError("YAML aliases, anchors and explicit tags are unsupported")
        root = yaml.compose(source, Loader=yaml.BaseLoader)
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"invalid model YAML: {exc}") from exc

    groups = {
        "nodes": {"name", "capacitance_J_per_K", "T0_K", "q_W", "boundary_K"},
        "conductors": {"a", "b", "G_W_per_K"},
        "radiative_links": {"a", "b", "R_m2"},
    }
    doc = _mapping(root, "model", {"version", *groups})
    if _text(doc, "version") != "1":
        raise ValueError("unsupported model version, expected 1")
    if "nodes" not in doc:
        raise ValueError("missing field 'nodes'")

    model = Model()
    for group, allowed in groups.items():
        if group not in doc:
            continue
        rows = doc[group]
        if not isinstance(rows, SequenceNode) or (group == "nodes" and not rows.value):
            raise ValueError(f"{group} must be a list and nodes cannot be empty")
        for index, row in enumerate(rows.value):
            location = f"{group}[{index}]"
            fields = _mapping(row, location, allowed)
            try:
                if group == "nodes":
                    name = _text(fields, "name")
                    if "boundary_K" in fields:
                        if fields.keys() - {"name", "boundary_K"}:
                            raise ValueError(
                                "boundary_K excludes capacitance_J_per_K, T0_K and q_W"
                            )
                        model.add_boundary(name, _number(fields, "boundary_K"))
                    else:
                        model.add_node(
                            name,
                            capacitance=_number(fields, "capacitance_J_per_K"),
                            T0=_number(fields, "T0_K"),
                            q=_number(fields, "q_W") if "q_W" in fields else 0.0,
                        )
                elif group == "conductors":
                    model.add_conductor(
                        _text(fields, "a"), _text(fields, "b"), _number(fields, "G_W_per_K")
                    )
                else:
                    model.add_radiative_link(
                        _text(fields, "a"), _text(fields, "b"), _number(fields, "R_m2")
                    )
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{location}: {exc.args[0]}") from exc
    return model
