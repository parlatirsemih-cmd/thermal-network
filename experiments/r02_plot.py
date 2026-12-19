"""Reproduce the R-02 figure using the frozen reference and a fresh nodal solve."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import r02_case as c
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from r02_plate import compare, nodal, reference


def plot(path: Path):
    ref = reference()
    network = nodal().temperature
    delta = network - ref
    stats = compare(network, ref)
    t = np.arange(c.END + 1)
    ink = "#112f46"
    muted = "#506578"
    colours = ["#3266af", "#ce4e1b", "#00867d", "#8352a6"]
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#b3c5cd",
        }
    )
    fig = plt.figure(figsize=(12, 7.6), facecolor="white")
    fig.text(
        0.073, 0.94, "R-02    /    TRANSIENT PLATE", fontsize=10, color="#00786c", weight="bold"
    )
    fig.text(
        0.073, 0.882, "How closely does the nodal model follow FEM?", fontsize=20, weight="bold"
    )
    fig.text(
        0.073,
        0.84,
        "6 W for 60 s, then passive cooling    •    384 thermal cells    •    "
        "12,288 triangular elements    •    Synthetic data",
        color=muted,
    )
    main = fig.add_axes([0.078, 0.465, 0.585, 0.285])
    err = fig.add_axes([0.078, 0.133, 0.585, 0.21])
    for ax in (main, err):
        ax.axvspan(0, c.OFF, color="#fff4e5")
        ax.axvline(c.OFF, color="#ae8f64", lw=1, ls="--")
        ax.set_xticks(np.arange(0, c.END + 1, 30))
        ax.set_xlim(0, c.END)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.grid(axis="y", color="#dce6ea", lw=0.8)
        ax.spines["left"].set_visible(False)
    main.set_ylim(279.7, 292)
    main.set_ylabel("Temperature (K)")
    err.set_ylabel("Nodal − FEM (K)")
    err.set_xlabel("Time (s)")
    err.set_ylim(-0.165, 0.165)
    err.set_yticks([-0.15, -0.075, 0, 0.075, 0.15], ["−0.15", "−0.075", "0", "+0.075", "+0.15"])
    for y in [-c.TOL_K, c.TOL_K]:
        err.axhline(y, ls=(0, (4, 4)), color="#777", lw=1)
    err.axhline(0, color=muted, lw=0.8)
    for j, col in enumerate(colours):
        main.plot(t, ref[:, j], color=col, lw=2)
        main.plot(
            t,
            network[:, j],
            ls="none",
            marker="o",
            mfc="white",
            mec=col,
            markersize=4,
            markevery=10,
        )
        err.plot(t, delta[:, j], color=col, lw=1.8)
    main.legend(
        handles=[
            Line2D([], [], color=ink, label="FEM"),
            Line2D(
                [],
                [],
                marker="o",
                ms=5,
                color=ink,
                mfc="white",
                ls="none",
                label="Nodal (every 10 s)",
            ),
        ],
        loc="upper right",
        frameon=False,
        fontsize=9,
        ncol=2,
    )
    fig.text(0.078, 0.777, "Area-averaged temperature", weight="bold", fontsize=12)
    fig.text(0.078, 0.37, "Signed difference", weight="bold", fontsize=12)
    fig.text(0.663, 0.37, "Dashed limits ±0.15 K", fontsize=10, color=muted, ha="right")
    fig.text(0.72, 0.777, "Plate and readout areas", weight="bold", fontsize=12)
    plate = fig.add_axes([0.72, 0.498, 0.236, 0.245])
    plate.set_aspect("equal")
    plate.add_patch(Rectangle((0, 0), 120, 80, fc="#eef4f7", ec=muted))
    plate.plot([0, 0], [0, 80], color=ink, lw=5)
    for i, box in enumerate(c.PATCHES.values()):
        x, x1, y, y1 = 1000 * np.array(box)
        plate.add_patch(Rectangle((x, y), x1 - x, y1 - y, fc=colours[i]))
        plate.text(
            x + 10, y + 10, str(i + 1), ha="center", va="center", color="white", weight="bold"
        )
    plate.add_patch(Rectangle((60, 20), 40, 20, fc="none", ec=ink, lw=1.5, ls="--"))
    plate.set(xlim=(-2, 122), ylim=(-2, 82))
    plate.axis("off")
    fig.text(0.72, 0.462, "120 × 80 mm  ·  Left edge mounted", fontsize=9, color=muted)
    fig.text(0.72, 0.438, "Dashed rectangle = heater", fontsize=9, color=muted)
    fig.text(0.72, 0.37, "Peak absolute difference", weight="bold", fontsize=12)
    for i, key in enumerate(c.PATCHES):
        y = 0.32 - 0.045 * i
        fig.text(0.72, y, f"{i + 1}   {key.title()}", color=colours[i], weight="bold")
        fig.text(0.955, y, f"{stats['patch_max_abs_K'][key]:.4f} K", ha="right")
    fig.text(
        0.72, 0.122, f"RMS across 724 pairs    {stats['rms_K']:.4f} K", fontsize=10, weight="bold"
    )
    fig.text(
        0.078,
        0.018,
        "thermal-network     /     D-033     •     Separate implementations of the "
        "same thin-plate assumptions",
        color=muted,
        fontsize=9,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    plot(parser.parse_args().out)
