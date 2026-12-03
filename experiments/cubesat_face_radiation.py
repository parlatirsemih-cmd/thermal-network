"""Effect of face-to-face internal radiation on the 3U CubeSat example (D-020).

The example links the inner side of each face only to the stack. Inside a
closed box the rest of each face's view goes to the other faces. This script
adds those links and reruns the envelope, to measure what leaving them out
costs.

View factors, an approximation stated here: the unobstructed view factors of
the empty 0.10 x 0.10 x 0.34 m box (Incropera, Table 13.2: aligned parallel
rectangles and perpendicular rectangles with a common edge) are scaled so
that each face's total to the other faces is 1 - F_face,stack, the share the
example does not give to the stack. Reciprocity is restored by using, for
each pair, the mean of A_i F_ij and A_j F_ji. Exchange factors use the
two-surface grey-body formula (grey_body_R), which overestimates the exchange
in a closed box by 10-12 % (printed below against the radiosity solution of
the empty box). The stack's shadowing of the face-to-face views is otherwise
ignored, and the example's stack view factors are not a closed set (also
printed). The result is an estimate of the size of the effect, not a model.

    python experiments/cubesat_face_radiation.py [--quick]
"""

from __future__ import annotations

import argparse
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import cubesat_3u as cubesat  # noqa: E402
from cubesat_3u_data import value  # noqa: E402

from thermal_network import SIGMA, grey_body_R  # noqa: E402


def f_parallel(x: float, y: float, gap: float) -> float:
    """Aligned parallel rectangles x by y, distance gap (Incropera Table 13.2)."""
    X, Y = x / gap, y / gap
    a, b = math.sqrt(1 + X * X), math.sqrt(1 + Y * Y)
    s = 0.5 * math.log((1 + X * X) * (1 + Y * Y) / (1 + X * X + Y * Y))
    s += X * b * math.atan(X / b) + Y * a * math.atan(Y / a) - X * math.atan(X) - Y * math.atan(Y)
    return 2.0 / (math.pi * X * Y) * s


def f_perpendicular(common: float, own: float, other: float) -> float:
    """From rectangle common x own to rectangle common x other, at right angles
    with a common edge (Incropera Table 13.2)."""
    H, W = other / common, own / common
    r = math.sqrt(H * H + W * W)
    t = W * math.atan(1 / W) + H * math.atan(1 / H) - r * math.atan(1 / r)
    ln = math.log((1 + W * W) * (1 + H * H) / (1 + W * W + H * H))
    ln += W * W * math.log(W * W * (1 + W * W + H * H) / ((1 + W * W) * (W * W + H * H)))
    ln += H * H * math.log(H * H * (1 + H * H + W * W) / ((1 + H * H) * (H * H + W * W)))
    return (t + ln / 4) / (math.pi * W)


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
                F[i, j] = f_parallel(W, L, W) if i in cubesat.LONG else f_parallel(W, W, L)
            elif i in cubesat.LONG and j in cubesat.LONG:
                F[i, j] = f_perpendicular(L, W, W)
            elif i in cubesat.LONG:  # long face to end face, common edge W
                F[i, j] = f_perpendicular(W, L, W)
            else:  # end face to long face
                F[i, j] = f_perpendicular(W, W, L)
    return F


def face_links() -> list[tuple[str, str, float]]:
    F = box_view_factors()
    for i in cubesat.FACES:
        total = sum(F[i, j] for j in cubesat.FACES if j != i)
        assert abs(total - 1.0) < 1e-9, (i, total)  # sum rule of the empty box
    share = {f: 1.0 - value("F_long_face_stack" if f in cubesat.LONG else "F_end_face_stack")
             for f in cubesat.FACES}  # fmt: skip
    eps = value("inner_eps")
    links = []
    for i, j in combinations(cubesat.FACES, 2):
        Ai, Aj = cubesat.area(i), cubesat.area(j)
        AF = 0.5 * (Ai * share[i] * F[i, j] + Aj * share[j] * F[j, i])
        links.append((i, j, grey_body_R(eps, Ai, eps, Aj, AF / Ai)))
    return links


def radiosity_R(eps: float) -> dict[tuple[str, str], float]:
    """Exact exchange factors of the empty box (all six faces grey, eps), from
    the radiosity equations: J = eps Eb + (1 - eps) F J (Incropera 13.3)."""
    faces = list(cubesat.FACES)
    F = box_view_factors()
    A = np.array([cubesat.area(f) for f in faces])
    Fm = np.array([[0.0 if a == b else F[a, b] for b in faces] for a in faces])
    M = np.eye(len(faces)) - (1.0 - eps) * Fm
    out = {}
    for k, fk in enumerate(faces):
        Eb = np.zeros(len(faces))
        Eb[k] = 1.0
        J = np.linalg.solve(M, eps * Eb)
        absorbed = -A * eps / (1.0 - eps) * (Eb - J)  # net into each surface
        for m, fm in enumerate(faces):
            if m != k:
                out[fm, fk] = float(absorbed[m])
    return out


def main(quick: bool) -> None:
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
            f"  {a}-{b}: {two * 1e4:.1f} vs {exact[a, b] * 1e4:.1f} ({two / exact[a, b] - 1:+.1%})"
        )
    s, ls = value("stack_size"), value("stack_length")
    A_stack = 4 * s * ls + 2 * s * s
    seen = sum(
        cubesat.area(f) * value("F_long_face_stack" if f in cubesat.LONG else "F_end_face_stack")
        for f in cubesat.FACES
    )
    print(f"Stack: sum A_f F_f,stack = {seen:.4f} m^2, A_stack = {A_stack:.4f} m^2: "
          f"{seen / A_stack:.0%} of the stack's view goes to the faces (reciprocity)")  # fmt: skip
    edge = [G for a, b, G in cubesat.conductors() if {a, b} == {"+y", "+z"}][0]
    print(f"  for comparison, edge conduction +y-+z: {edge:.3f} W/K\n")

    base = cubesat.main(quick=quick)["envelope"]
    original = cubesat.internal_radiation
    cubesat.internal_radiation = lambda: original() + face_links()  # type: ignore[assignment]
    try:
        print("\n### Rerun with face-to-face links\n")
        with_links = cubesat.main(quick=quick)["envelope"]
    finally:
        cubesat.internal_radiation = original  # type: ignore[assignment]

    print("\n## Change of the envelope with face-to-face links [K]\n")
    print("| Node | T min: without, with, change | T max: without, with, change |")
    print("|---|---|---|")
    worst = 0.0
    for n in cubesat.NODES:
        lo0, hi0 = base[n][0], base[n][3]
        lo1, hi1 = with_links[n][0], with_links[n][3]
        worst = max(worst, abs(lo1 - lo0), abs(hi1 - hi0))
        cold = f"{lo0:.1f}, {lo1:.1f}, {lo1 - lo0:+.1f}"
        hot = f"{hi0:.1f}, {hi1:.1f}, {hi1 - hi0:+.1f}"
        print(f"| {n} | {cold} | {hot} |")
    print(f"\nLargest change: {worst:.1f} K")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    main(parser.parse_args().quick)
