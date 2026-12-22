"""Shared Matplotlib theme and figure helpers for the Voyage Analytics project."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

# Headless Agg for scripts/tests; keep the interactive inline backend inside a
# Jupyter kernel so figures render inline in the executed notebook.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from . import config

# ---- palette ---------------------------------------------------------------
NAVY = "#12324A"
TEAL = "#1B8A9B"
CORAL = "#E8663C"
AMBER = "#F0A63A"
SAGE = "#6FA37A"
PURPLE = "#7A5EA8"
MUTED = "#6B7785"
GRID = "#DCE3E9"
SAND = "#F7F3EA"
LIGHT_TEAL = "#E4F1F2"
LIGHT_CORAL = "#FBE9E3"
LIGHT_AMBER = "#FDF2DF"
LIGHT_NAVY = "#E7ECF1"

# categorical palette used consistently across figures
CATEGORICAL = [TEAL, CORAL, AMBER, SAGE, PURPLE, NAVY, MUTED]
FLIGHT_TYPE_COLORS = {"economic": TEAL, "premium": AMBER, "firstClass": CORAL}
AGENCY_COLORS = {"CloudFy": TEAL, "Rainbow": CORAL, "FlyingDrops": AMBER}
GENDER_COLORS = {"female": CORAL, "male": TEAL, "none": MUTED}
SET2 = [TEAL, CORAL, AMBER, SAGE, PURPLE, "#4C72B0", "#C44E52", "#8172B2", "#937860"]


def setup_theme() -> None:
    """Apply the project-wide chart theme (idempotent)."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font="DejaVu Sans",
        rc={
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#B8C2CC",
            "axes.linewidth": 0.8,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.titlecolor": NAVY,
            "axes.titlepad": 22,
            "axes.labelsize": 10.5,
            "axes.labelcolor": "#33404D",
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.9,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "xtick.color": "#4A5663",
            "ytick.color": "#4A5663",
            "legend.fontsize": 9.5,
            "legend.frameon": False,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
            "savefig.facecolor": "white",
            "savefig.dpi": 170,
            "axes.spines.top": False,
            "axes.spines.right": False,
        },
    )


def style_axes(ax, title: str | None = None, subtitle: str | None = None) -> None:
    """Apply consistent axis dressing and optional title/subtitle."""
    if title:
        ax.set_title(title, loc="left", pad=12 if subtitle else 8)
    if subtitle:
        ax.text(0.0, 1.025, subtitle, transform=ax.transAxes, fontsize=9.2, color=MUTED, ha="left", va="bottom")


def save_fig(fig, name: str, note: str | None = None, fig_dir: Path | str = config.FIGURES_DIR) -> Path:
    """Save a figure to ``reports/figures`` with a consistent footer and return the path."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    if note is None:
        note = "Source: Voyage Analytics travel dataset (users, flights, hotels) · Module 9 capstone"
    # Reserve a little space below the axes so the footer never collides with
    # x-axis labels (xlabel, tick labels) on dense charts.
    try:
        bottom = float(fig.subplotpars.bottom)
        fig.subplots_adjust(bottom=min(0.90, bottom + 0.05))
    except Exception:
        pass
    fig.text(0.005, 0.006, note, fontsize=7.4, color=MUTED, ha="left", va="bottom")
    out = fig_dir / name
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    return out


def add_stat_card(ax, value: str, label: str, color: str = NAVY) -> None:
    """Draw a simple text stat card inside an axes (used on overview charts)."""
    ax.text(0.5, 0.58, value, ha="center", va="center", fontsize=20, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.5, 0.3, label, ha="center", va="center", fontsize=9.2, color=MUTED, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_facecolor(SAND)
