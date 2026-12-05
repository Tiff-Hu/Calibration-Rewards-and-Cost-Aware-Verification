"""Render the realized payoff comparisons from the variable-price lookup replay."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np


INK = "#182C3F"
MUTED = "#475D70"
GRID = "#DFE6EE"
NARROW = "#176A79"
WIDE = "#805193"
CONDITIONS = (
    ("flat_narrow", "Flat price, similar reliability", NARROW, "--"),
    ("variable_narrow", "Variable price, similar reliability", NARROW, "-"),
    ("flat_wide", "Flat price, varied reliability", WIDE, "--"),
    ("variable_wide", "Variable price, varied reliability", WIDE, "-"),
)
INITIAL_RELIABILITIES = (0.55, 0.70, 0.78, 0.90)


def _figure(title, subtitle):
    figure = Figure(figsize=(9.4, 5.9), facecolor="white")
    FigureCanvasAgg(figure)
    figure.text(0.115, 0.941, title, fontsize=22, weight="bold", color=INK, va="top")
    figure.text(0.115, 0.877, subtitle, fontsize=11, color=MUTED, va="top")
    return figure


def _payoff_distribution(conditions, destination):
    figure = _figure(
        "Distribution of realized payoff gains",
        "Simulated workloads compared at the same spending cap",
    )
    ax = figure.add_axes((0.115, 0.236, 0.84, 0.585))
    distributions = {
        key: np.asarray(conditions[key]["paired_workload_gains"], dtype=float)
        for key, _, _, _ in CONDITIONS
    }
    if any(series.ndim != 1 or not series.size or not np.isfinite(series).all()
           for series in distributions.values()):
        raise ValueError("Expected nonempty, finite paired payoff gains for each condition")
    pooled = np.concatenate(list(distributions.values()))
    low, high = min(0, pooled.min()), max(0, pooled.max())
    pad = max(0.002, (high - low) * 0.045)
    low, high = low - pad, high + pad
    ax.axvline(0, color=MUTED, linewidth=1.0, alpha=0.85, zorder=1)
    for key, label, color, style in CONDITIONS:
        values, counts = np.unique(distributions[key], return_counts=True)
        ax.step(
            np.r_[low, values, high],
            np.r_[0, np.cumsum(counts) / counts.sum(), 1],
            where="post",
            label=label,
            color=color,
            linestyle=style,
            linewidth=2.0,
        )

    ax.set(xlim=(low, high), ylim=(-0.02, 1.02))
    ax.set_yticks(np.linspace(0, 1, 6), minor=False)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(GRID)
    ax.tick_params(axis="both", colors=MUTED, length=0, labelsize=10)
    ax.set_xlabel("Net payoff gain per question (points)", color=INK, labelpad=9)
    ax.set_ylabel("Share of workloads at or below gain", color=INK, labelpad=9)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0, -0.18), borderaxespad=0,
        ncol=2, frameon=False, labelcolor=INK, fontsize=10, columnspacing=2.8,
    )
    figure.text(
        0.115, 0.032, "Positive values favor expected-payoff ranking over cost-aware confidence.",
        color=MUTED, fontsize=10,
    )
    figure.savefig(destination, dpi=180)


def _payoff_heatmap(conditions, destination):
    figure = _figure(
        "Where payoff ranking gained or lost",
        "Variable prices and varied source reliability in simulated workloads with the same spending cap",
    )
    ax = figure.add_axes((0.22, 0.215, 0.61, 0.59))
    gains = np.asarray(conditions["variable_wide"]["cell_gain_by_initial_and_sources"], dtype=float)
    if gains.shape != (4, 4) or not np.isfinite(gains).all():
        raise ValueError("Expected a finite 4-by-4 payoff heatmap")
    limit = max(0.001, float(np.abs(gains).max()))
    heatmap = ax.imshow(gains, cmap="PuOr_r", vmin=-limit, vmax=limit, aspect="auto")
    for (row, column), value in np.ndenumerate(gains):
        rgb = np.asarray(heatmap.cmap(heatmap.norm(value))[:3])
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        luminance = linear @ [0.2126, 0.7152, 0.0722]
        label = f"{value:+.3f}" if abs(value) >= 0.0005 else "0.000"
        ax.text(
            column, row, label, ha="center", va="center", color=INK if luminance > 0.23 else "white",
            fontsize=15, weight="semibold",
        )

    ax.set_xticks(range(4), labels=["1", "2", "3", "4"])
    ax.set_yticks(range(4), labels=[f"{reliability:.0%}" for reliability in INITIAL_RELIABILITIES])
    ax.tick_params(axis="both", length=0, colors=INK, labelsize=11, pad=8)
    ax.set_xlabel("Number of available sources", color=INK, labelpad=13)
    ax.set_ylabel("Initial evidence reliability", color=INK, labelpad=12)
    ax.spines[:].set_visible(False)

    colorbar_ax = figure.add_axes((0.857, 0.215, 0.022, 0.59))
    colorbar = figure.colorbar(
        heatmap, cax=colorbar_ax, ticks=[-limit, 0, limit], format=StrMethodFormatter("{x:.3f}"),
    )
    colorbar.set_label("Realized gain (points per question)", color=INK, labelpad=12)
    colorbar.ax.tick_params(colors=MUTED, labelsize=9, length=0)
    colorbar.outline.set_visible(False)
    figure.text(
        0.115, 0.082, "Averages across reading-effort tiers. Each workload shares one budget across all its cases.",
        color=MUTED, fontsize=10,
    )
    figure.text(
        0.115, 0.044, "Positive values favor expected-payoff ranking over cost-aware confidence.", color=MUTED, fontsize=10,
    )
    figure.savefig(destination, dpi=180)


def write_plots(result: dict, directory: Path) -> tuple[Path, Path]:
    """Write the distribution and heatmap PNGs from one completed replay."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    distribution = directory / "variable_lookup_payoff_distribution.png"
    heatmap = directory / "variable_lookup_heatmap.png"
    with mpl.rc_context({"font.family": "DejaVu Sans", "font.size": 11}):
        _payoff_distribution(result["conditions"], distribution)
        _payoff_heatmap(result["conditions"], heatmap)
    return distribution, heatmap
