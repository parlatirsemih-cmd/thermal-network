"""Read Figure 18 of Bannister, NASA TN D-2750 (1965), for R-01b.

Figure 18: albedo factor of one side of a flat plate tilted 30 deg from nadir,
versus altitude (linear axes, 0-3600 km, 0-1.0). The PDF (public, NTRS
19650019693) is not in the repository; pass its path:

    python experiments/bannister_fig18.py Bannister.pdf

Needs `pdftoppm` (poppler) and Pillow, which the package itself does not use.

The page (PDF page 29) is rendered at 300 dpi. The grid lines (every 0.1 and
every 200 km) were located on that render; the scan is skewed by about
0.4 deg, so both axes are corrected for it. For each selected pixel column
the script prints every dark run that is as thick as a curve: altitude,
value, and the fraction of the 41 neighbouring columns where the line is
dark (about 1 for a solid curve, less for a dashed one or for text). Which
run belongs to which curve is read from the order of the curves in the
figure (theta_s = 0 on top; at theta_s = 60 and 90 deg the order is
phi_c = 0, 90, 180 from top to bottom) and recorded in tests/models.py
(R01B_SOLID, R01B_DASHED_IR).
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# Grid lines on the 300 dpi render: y of the lines 1.0, 0.9, ..., 0.0 at
# x = 2500 px, and x of the lines 0, 200, ..., 3400 km at y = 1690 px.
GRID_Y = np.array([522, 647, 770, 894, 1016, 1135, 1257, 1377, 1501, 1622, 1743]) + 1.5
GRID_X = np.array([590, 706, 821, 938, 1052, 1169, 1283, 1398, 1510, 1625, 1740, 1853,
                   1968, 2082, 2198, 2314, 2430, 2546])  # fmt: skip
TILT_Y = -0.00633  # grid lines rise to the right by this many px per px
LEAN_X = 0.0076  # vertical grid lines lean left upwards by this many px per px
COLUMNS = (1004, 1300, 1604, 1900, 2204, 2500, 2604)


def render(pdf: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fig18"
        subprocess.run(
            ["pdftoppm", "-f", "29", "-l", "29", "-r", "300", "-png", str(pdf), str(out)],
            check=True,
        )
        png = next(Path(tmp).glob("fig18*.png"))
        return np.array(Image.open(png).convert("L")).astype(int)


def main(pdf: Path) -> None:
    im = render(pdf)
    a_v, b_v = np.polyfit(GRID_Y, 1.0 - 0.1 * np.arange(11), 1)
    a_h, b_h = np.polyfit(GRID_X, 200.0 * np.arange(len(GRID_X)), 1)

    def to_km_value(px: float, py: float) -> tuple[float, float]:
        x0 = px - LEAN_X * (py - 1690)
        y0 = py - TILT_Y * (px - 2500)
        return a_h * x0 + b_h, a_v * y0 + b_v

    def solid_fraction(px: int, py: float) -> float:
        hits = [(im[int(py) - 4 : int(py) + 5, px + dx] < 150).any() for dx in range(-20, 21)]
        return float(np.mean(hits))

    for px in COLUMNS:
        dark = im[480:1760, px] < 150
        print(f"column {px}:")
        i = 0
        while i < dark.size:
            if not dark[i]:
                i += 1
                continue
            j = i
            while j < dark.size and dark[j]:
                j += 1
            width, py = j - i, 480 + (i + j - 1) / 2
            if 5 <= width <= 11 and py <= 1735:  # curve thickness; skip the x axis
                km, value = to_km_value(px, py)
                print(f"  {km:6.0f} km  {value:.3f}  solid {solid_fraction(px, py):.2f}")
            i = j


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python experiments/bannister_fig18.py <path to TN D-2750 PDF>")
    main(Path(sys.argv[1]))
