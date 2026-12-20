"""Plot the frozen S-01 reports, no simulation or fitting required (D-035)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def plot(folder: Path, path: Path):
    ink, muted, teal, orange = "#112f46", "#506578", "#007c72", "#c65821"
    plt.rcParams.update(
        {
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(12, 7), facecolor="white")
    fig.text(
        0.073, 0.94, "S-01    /    SYNTHETIC PLATE TEST", fontsize=10, color=teal, weight="bold"
    )
    fig.text(0.073, 0.877, "One fit, two heater profiles", fontsize=22, weight="bold")
    fig.text(
        0.073,
        0.826,
        "Heater region    •    Shading marks powered intervals    •    "
        "Residual = corrected observation − model",
        fontsize=11,
        color=muted,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=orange, lw=1.6, label="Initial"),
            Line2D([], [], color=teal, lw=1.8, label="Fitted"),
            Line2D([], [], ls="", color=ink, marker=".", ms=6, label="Synthetic data"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.935),
        frameon=False,
        ncol=3,
        fontsize=10,
    )
    fitted = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    scored = json.loads((folder / "prediction.json").read_text(encoding="utf-8"))
    if fitted["diagnostics"]["parameters"] != scored["parameters"]:
        raise ValueError("fit and prediction parameters differ")
    for j, (role, title, intervals, report) in enumerate(
        (
            ("calibration", "Calibration", [(0, 60)], fitted),
            ("holdout", "Held-out prediction", [(15, 45), (90, 135)], scored),
        )
    ):
        x = 0.078 + 0.473 * j
        top = fig.add_axes([x, 0.466, 0.407, 0.25])
        bottom = fig.add_axes([x, 0.173, 0.407, 0.175])
        for ax in (top, bottom):
            for spine in ax.spines.values():
                spine.set_visible(False)
            for start, end in intervals:
                ax.axvspan(start, end, color="#fff2df")
            ax.set_xlim(0, 180)
            ax.set_xticks(np.arange(0, 181, 30))
            ax.grid(axis="y", color="#dce6ea", lw=0.8)
            ax.tick_params(length=0, pad=6)
        top.tick_params(labelbottom=False)
        top.set_ylim(279.5, 293)
        bottom.set_ylim(-0.48, 0.24)
        bottom.axhline(0, color=muted, lw=0.8, ls="--")
        bottom.set_xlabel("Elapsed time (s)")
        if not j:
            top.set_ylabel("Temperature (K)")
            bottom.set_ylabel("Residual (K)")
        with (folder / f"{role}_residuals.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["sensor"] == "heater"]
        t = np.array([float(r["time_s"]) for r in rows])
        for label, col in (("initial", orange), ("final", teal)):
            top.plot(t, [float(r[label + "_K"]) for r in rows], color=col, lw=1.9)
            bottom.plot(t, [float(r[label + "_residual_K"]) for r in rows], color=col, lw=1.2)
        top.scatter(
            t, [float(r["corrected_K"]) for r in rows], s=4, color=ink, alpha=0.55, zorder=3
        )
        fig.text(x, 0.751, title, fontsize=13, weight="bold")
        scores = report[role]
        a, b = [scores[k]["rms_K"] for k in ("initial", "final")]
        fig.text(
            x,
            0.065,
            f"All four regions   /   RMS   {a:.4f} → {b:.4f} K",
            color=teal,
            weight="bold",
            fontsize=11,
        )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(args.folder, args.out)
