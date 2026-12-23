"""Compare the earlier six-link CubeSat to the closed interior (D-020).

Default: rerun the six historical grey-body links and the current model
with the same exterior, conduction, load and convergence rules. Use
--approx to reproduce the earlier empty-box estimate instead of the closed interior.

Historical approximation only:
View factors, an approximation stated here: the unobstructed view factors of
the empty 0.10 x 0.10 x 0.34 m box (Incropera, Table 13.2: aligned parallel
rectangles and perpendicular rectangles with a common edge) are scaled so
that each face's total to the other faces is 1 - F_face,stack, the share the
legacy model does not give to the stack. Reciprocity is restored by using, for
each pair, the mean of A_i F_ij and A_j F_ji. Exchange factors use the
two-surface grey-body formula (grey_body_R), which overestimates the exchange
in a closed box by 10-12 % (printed below against the radiosity solution of
the empty box). The stack's shadowing of the face-to-face views is otherwise
ignored, and the historical stack view factors are not a closed set (also
printed). The result is an estimate of the size of the effect, not a model.

    python experiments/cubesat_face_radiation.py [--quick] [--approx]
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cubesat  # noqa: E402
from cubesat_3u_data import value  # noqa: E402

from thermal_network import (  # noqa: E402
    SIGMA,
    grey_body_R,
    parallel_rectangles,
    perpendicular_rectangles,
)
from thermal_network.radiosity import radiosity_R as enclosure_R  # noqa: E402


def legacy_view(f: str) -> float:
    return 0.45 if f in cubesat.LONG else 0.30


def legacy_links(*, seed: int = 2026, eps: float | None = None) -> list[tuple[str, str, float]]:
    """Deterministic historical inputs. Accept the model builder’s ray seed for compatibility."""
    eps = value("inner_eps") if eps is None else eps
    s, ls = value("stack_size"), value("stack_length")
    return [
        (
            f,
            "stack",
            grey_body_R(
                eps, cubesat.area(f), eps, s * ls if f in cubesat.LONG else s * s, legacy_view(f)
            ),
        )
        for f in cubesat.FACES
    ]


def box_view_factors() -> dict[tuple[str, str], float]:
    """Unobstructed F_ij between the inner sides of the six faces."""
    L, W = value("length"), value("width")
    F: dict[tuple[str, str], float] = {}
    opposite = {"+x": "-x", "+y": "-y", "+z": "-z"}
    opposite |= {v: k for k, v in opposite.items()}
    for i in cubesat.FACES:
        for j in cubesat.FACES:
            if i == j:
                continue
            if opposite[i] == j:
                F[i, j] = (
                    parallel_rectangles(W, L, W)
                    if i in cubesat.LONG
                    else parallel_rectangles(W, W, L)
                )
            elif i in cubesat.LONG and j in cubesat.LONG:
                F[i, j] = perpendicular_rectangles(L, W, W)
            elif i in cubesat.LONG:  # long face to end face, common edge W
                F[i, j] = perpendicular_rectangles(W, L, W)
            else:  # end face to long face
                F[i, j] = perpendicular_rectangles(W, W, L)
    return F


def face_links() -> list[tuple[str, str, float]]:
    F = box_view_factors()
    for i in cubesat.FACES:
        total = sum(F[i, j] for j in cubesat.FACES if j != i)
        assert abs(total - 1.0) < 1e-9, (i, total)  # sum rule of the empty box
    share = {f: 1.0 - legacy_view(f)
             for f in cubesat.FACES}  # fmt: skip
    eps = value("inner_eps")
    links = []
    for i, j in combinations(cubesat.FACES, 2):
        Ai, Aj = cubesat.area(i), cubesat.area(j)
        AF = 0.5 * (Ai * share[i] * F[i, j] + Aj * share[j] * F[j, i])
        links.append((i, j, grey_body_R(eps, Ai, eps, Aj, AF / Ai)))
    return links


def approximate_links(
    *, seed: int = 2026, eps: float | None = None
) -> list[tuple[str, str, float]]:
    """Use the same builder interface as the seeded closed enclosure."""
    return legacy_links(seed=seed, eps=eps) + face_links()


def radiosity_R(eps: float) -> dict[tuple[str, str], float]:
    """Exact exchange factors of the empty box (all six faces grey, eps), from
    the radiosity network (thermal_network.radiosity, D-024)."""
    faces = list(cubesat.FACES)
    F = box_view_factors()
    A = np.array([cubesat.area(f) for f in faces])
    Fm = np.array([[0.0 if a == b else F[a, b] for b in faces] for a in faces])
    R, _ = enclosure_R(A, [eps] * len(faces), Fm)
    return {
        (fm, fk): float(R[m, k])
        for m, fm in enumerate(faces)
        for k, fk in enumerate(faces)
        if m != k
    }


def historical_estimate() -> None:
    F = box_view_factors()
    print("Empty-box view factors from a long face (+y): "
          f"opposite {F['+y', '-y']:.3f}, adjacent {F['+y', '+z']:.3f} each, "
          f"end {F['+y', '+x']:.3f} each")  # fmt: skip
    print("Linearised conductance 4 sigma R T^3 at 280 K of the added links [W/K]:")
    for i, j, R in face_links():
        if i == "+y" and j in ("-y", "+z", "+x"):
            print(f"  {i}-{j}: R = {R * 1e4:.2f} cm^2, G_rad = {4 * SIGMA * R * 280**3:.4f}")
    eps = value("inner_eps")
    exact = radiosity_R(eps)
    print(f"Empty box, eps = {eps}: two-surface formula vs radiosity [cm^2]")
    for a, b in (("+y", "-y"), ("+y", "+z"), ("+y", "+x")):
        two = grey_body_R(eps, cubesat.area(a), eps, cubesat.area(b), F[a, b])
        print(
            f"  {a}-{b}: {two * 1e4:.2f} vs {exact[a, b] * 1e4:.2f} ({two / exact[a, b] - 1:+.1%})"
        )
    edge = next(G for a, b, G in cubesat.conductors() if {a, b} == {"+y", "+z"})
    print(f"Edge conduction +y-+z: {edge:.3f} W/K")


def main(quick: bool, approx: bool = False) -> None:
    s, ls = value("stack_size"), value("stack_length")
    A_stack = 4 * s * ls + 2 * s * s
    seen = sum(cubesat.area(f) * legacy_view(f) for f in cubesat.FACES)
    print(f"Stack: sum A_f F_f,stack = {seen:.4f} m^2, A_stack = {A_stack:.4f} m^2: "
          f"{seen / A_stack:.1%} of the stack's view goes to the faces (reciprocity)")  # fmt: skip
    print("### Six historical links")
    with patch.object(cubesat, "internal_radiation", legacy_links):
        base = cubesat.main(quick=quick)["envelope"]

    if approx:
        historical_estimate()
        print("### Historical links plus approximate panel exchange")
        with patch.object(cubesat, "internal_radiation", approximate_links):
            with_links = cubesat.main(quick=quick)["envelope"]
    else:
        scene = cubesat.interior()
        AF = np.array([f.area for f in scene.surfaces])[:, None] * scene.F
        print("### Closed enclosure with stack shadowing")
        print(f"Panel-to-stack exchange area (direct): {AF[:6, 6:].sum():.6f} m²")
        print(
            f"Largest row error {abs(scene.F.sum(axis=1) - 1).max():.2e}, "
            f"reciprocity error {abs(AF - AF.T).max():.2e} m²"
        )
        print(f"F to stack: long {scene.F[2, 6:].sum():.6f}, end {scene.F[0, 6:].sum():.6f}")
        with_links = cubesat.main(quick=quick)["envelope"]

    print("\n## Change from the historical envelope [K]\n")
    print("| Node | T min: old, new, change | T max: old, new, change |")
    print("|---|---|---|")
    worst = 0.0
    for n in cubesat.NODES:
        lo0, hi0 = base[n][0], base[n][3]
        lo1, hi1 = with_links[n][0], with_links[n][3]
        worst = max(worst, abs(lo1 - lo0), abs(hi1 - hi0))
        cold = f"{lo0:.2f}, {lo1:.2f}, {lo1 - lo0:+.2f}"
        hot = f"{hi0:.2f}, {hi1:.2f}, {hi1 - hi0:+.2f}"
        print(f"| {n} | {cold} | {hot} |")
    print(f"\nLargest change: {worst:.2f} K")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--approx", action="store_true")
    args = parser.parse_args()
    main(args.quick, args.approx)
