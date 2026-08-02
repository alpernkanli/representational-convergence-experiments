"""Shared plotting style for public-facing lab figures.

The colors intentionally mirror the portfolio/blog design language in
``../alper-portfolio``: warm paper, black ink, muted rules, amber highlight,
and sky/teal secondary markers. The lab can still be plain and researchy, but
its exported plots should look like they belong beside the essays.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

PAPER = "#fbfaf7"
SUBTLE = "#f2f0e8"
CARD = "#ffffff"
INK = "#1b1a17"
MUTED = "#6b6862"
BORDER = "#e6e2d6"
ACCENT = "#b45309"
ACCENT_HOVER = "#92400e"
HL_AMBER = "#fcebc4"
HL_SKY = "#d9ecfb"
HL_TEAL = "#d2ede4"
HL_STONE = "#e8e3d4"

BLUE = "#2d5e9d"
TEAL = "#007f7a"
RED = "#b75b4a"
ORANGE = "#e25a1c"
VIOLET = "#6266d1"
STONE = "#8a8173"

# Warm dark palette (the portfolio's default dark theme, [data-theme='warm']).
# Constants only for now — no dark set_lab_style() variant exists because no
# consumer needs one yet; add the API when a dark figure is actually required.
DARK_PAPER = "#1a1713"
DARK_SUBTLE = "#221e18"
DARK_CARD = "#201c16"
DARK_INK = "#e8e1d2"
DARK_MUTED = "#9c9482"
DARK_BORDER = "#322c22"
DARK_ACCENT = "#d98a3d"
DARK_ACCENT_HOVER = "#e8a155"

CHART_COLORS = [
    ACCENT,
    BLUE,
    TEAL,
    ORANGE,
    VIOLET,
    STONE,
    RED,
    ACCENT_HOVER,
]

METRIC_COLORS = {
    "paired_cosine": ACCENT,
    "linear_cka": BLUE,
    "mutual_knn": TEAL,
    "distance_corr": ORANGE,
    "pairwise_distance_corr": ORANGE,
    "cov_eig_corr": VIOLET,
    "spectral_overlap": STONE,
    "laplacian_align": RED,
    "laplacian_spectrum_corr": RED,
    "self_retrieval": TEAL,
    "topk_retrieval": TEAL,
    "rank_agreement": BLUE,
    "probe_acc_x": ACCENT,
    "probe_acc_y": ACCENT_HOVER,
}

SERIES_COLORS = {
    "exact image->text": ACCENT,
    "mutual exact": ACCENT_HOVER,
    "same-class image->text": TEAL,
    "image same-class NN": BLUE,
    "text same-class NN": VIOLET,
    "1 / class density": MUTED,
}

CLUSTER_COLORS = [
    BLUE,
    TEAL,
    ACCENT,
    VIOLET,
    ORANGE,
    STONE,
    RED,
    "#4f8fbf",
    "#4f9f73",
    "#9b6a35",
    "#9a6fb0",
    "#7c8b3f",
]


def set_lab_style() -> None:
    """Install a light matplotlib rc style matching the portfolio."""

    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "savefig.edgecolor": PAPER,
            "axes.edgecolor": BORDER,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": BORDER,
            "grid.alpha": 0.8,
            "legend.facecolor": CARD,
            "legend.edgecolor": BORDER,
            "legend.framealpha": 0.92,
            # Match the portfolio's sans stack (Inter); DejaVu Sans is
            # matplotlib's bundled fallback so figures render everywhere.
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Inter",
                "SF Pro Text",
                "Helvetica Neue",
                "Arial",
                "DejaVu Sans",
            ],
            "axes.titleweight": "semibold",
            "axes.titlesize": 13,
            "axes.labelsize": 10,
        }
    )


def metric_color(name: str, index: int = 0) -> str:
    return METRIC_COLORS.get(name, CHART_COLORS[index % len(CHART_COLORS)])


def series_color(name: str, index: int = 0) -> str:
    return SERIES_COLORS.get(name, CHART_COLORS[index % len(CHART_COLORS)])


def cluster_cmap() -> ListedColormap:
    return ListedColormap(CLUSTER_COLORS)


def style_axes(ax, *, grid_axis: str = "y") -> None:
    """Apply warm-paper axes styling."""

    ax.set_facecolor(PAPER)
    ax.grid(axis=grid_axis, color=BORDER, alpha=0.75, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(colors=INK)
    ax.title.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def style_legend(legend) -> None:
    if legend is None:
        return
    legend.get_frame().set_facecolor(CARD)
    legend.get_frame().set_edgecolor(BORDER)
    for text in legend.get_texts():
        text.set_color(INK)


def colors_for(names: Iterable[str]) -> list[str]:
    return [metric_color(name, index) for index, name in enumerate(names)]
