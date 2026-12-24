"""Shared publication-grade plotting style matching BCDA_SentimentAnalysis_23AI.pdf."""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean color palette matching the PDF template
BLUE = "#1F77B4"
ORANGE = "#F28E2B"
GREEN = "#2CA02C"
RED = "#D62728"
GRAY = "#7F7F7F"
NAVY = "#1B365D"
SLATE = "#48637F"
TEAL = "#1C6B50"
LIGHT_BG = "#F7F9FB"

PALETTE = [BLUE, ORANGE, GREEN, RED, "#9467BD", "#8C564B", GRAY]


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 10.0,
        "axes.labelcolor": "#1E293B",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "legend.frameon": False,
        "legend.fontsize": 9.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def figure(height=3.4, width=6.8, nrows=1, ncols=1, **kwargs):
    apply_style()
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(width, height), dpi=160, **kwargs)
    return fig, ax


def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#E2E8F0", linewidth=0.7)


def fmt_vn(val, dec=4):
    return f"{val:.{dec}f}".replace(".", ",")


def save(fig, name: str):
    path = FIG_DIR / name
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12, facecolor="white")
    return path
