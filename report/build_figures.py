"""Build vector figures from the project's saved experiment results."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


INK = "#21333D"
GRAY = "#677A87"
LIGHT_GRAY = "#B9C3CB"
TEAL = "#00747D"
DARK_TEAL = "#004B51"
PURPLE = "#76578B"
DARK_PURPLE = "#4D395A"
GRID = "#DDE4E7"
LOSS = "#9F4531"


def configure():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.55,
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.fontsize": 7.25,
        "pdf.fonttype": 42,
    })


def load(root, filename):
    return json.loads((root / filename).read_text(encoding="utf-8"))


def style_axis(ax, grid="x"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", labelsize=7.5, length=2, pad=3)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis=grid, color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)


def heading(ax, letter, title):
    ax.text(0, 1.105, letter, transform=ax.transAxes, fontsize=11.5,
            weight="bold", ha="left", va="bottom")
    ax.text(0.088, 1.119, title, transform=ax.transAxes, fontsize=9.2,
            weight="bold", ha="left", va="bottom")


def label_bar(ax, x, y, label, pad):
    ax.text(x + pad, y, label, ha="left", va="center", fontsize=8)


def confidence_figure(root, output):
    scores = load(root, "decision_value.json")["proper_scores"]
    small = load(root, "evidence_training.json")["mean_across_seeds"]["fixed_candidate"]
    fig = plt.figure(figsize=(7.1, 2.72))
    left = fig.add_axes((0.175, 0.24, 0.285, 0.60))
    right = fig.add_axes((0.605, 0.24, 0.357, 0.60))
    heading(left, "a", "Archived SimpleQA")
    heading(right, "b", "Matched networks")

    labels = ("Raw confidence", "Recalibrated", "Constant rate")
    keys = ("raw", "calibrated", "constant_reference")
    for y, key, color in zip((2, 1, 0), keys, (GRAY, TEAL, LIGHT_GRAY), strict=True):
        value = scores[key]["brier"]
        left.barh(y, value, height=0.46, color=color)
        label_bar(left, value, y, f"{value:.4f}", 0.005)
    left.set(yticks=[2, 1, 0], yticklabels=labels, ylim=(-0.50, 2.50),
             xlim=(0, 0.306), xlabel="Brier loss")
    left.set_xticks((0, 0.10, 0.20, 0.30), labels=("0", "0.10", "0.20", "0.30"))

    for offset, key, color, display in ((0.16, "correctness_only", GRAY, "Correctness only"),
                                        (-0.16, "rlcr", TEAL, "RLCR")):
        for row, state in zip((1, 0), ("raw", "recalibrated"), strict=True):
            value = small[key]["scores"]["test"][state]["posterior_mse"]
            right.barh(row + offset, value, height=0.28, color=color,
                       label=display if row == 1 else None)
            digits = 4 if state == "raw" else 5
            label_bar(right, value, row + offset, f"{value:.{digits}f}", 0.00135)
    right.set(yticks=[1, 0], yticklabels=("Raw", "Recalibrated"), ylim=(-0.53, 1.53),
              xlim=(0, 0.082), xlabel="Squared error against exact probability")
    right.set_xticks((0, 0.02, 0.04, 0.06, 0.08), labels=("0", "0.02", "0.04", "0.06", "0.08"))
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26),
                 ncol=2, handlelength=1.05, columnspacing=1.35, borderaxespad=0)
    for ax in (left, right):
        style_axis(ax)
    fig.savefig(output)
    plt.close(fig)


def lookup_figure(root, output):
    fixed = load(root, "evidence_lookup.json")["evaluations"]["recalibrated"][0]
    scores = fixed["mean_across_seeds"]["rlcr"]
    varied = load(root, "variable_lookup.json")["conditions"]
    fig = plt.figure(figsize=(7.1, 2.92))
    left = fig.add_axes((0.183, 0.28, 0.268, 0.58))
    right = fig.add_axes((0.585, 0.28, 0.373, 0.58))
    heading(left, "a", "Fixed budget of 600 checks")
    heading(right, "b", "Gains across paired workloads")

    names = ("Confidence", "Source strength", "Expected payoff")
    for y, key, color in zip((2, 1, 0), ("confidence", "source_strength", "expected_payoff"),
                             (GRAY, LIGHT_GRAY, TEAL), strict=True):
        value = scores[key]["expected_net_per_question"]
        left.barh(y, value, height=0.46, color=color)
        label_bar(left, value, y, f"{value:.4f}", 0.006)
    left.set(yticks=[2, 1, 0], yticklabels=names, ylim=(-0.5, 2.5), xlim=(0, 0.405),
             xlabel="Expected net payoff per question")
    left.set_xticks((0, 0.1, 0.2, 0.3, 0.4), labels=("0", "0.1", "0.2", "0.3", "0.4"))
    style_axis(left)

    entries = (
        ("flat_narrow", "Narrow, flat", DARK_PURPLE, (0, (3.3, 2.1))),
        ("variable_narrow", "Narrow, variable", PURPLE, "-"),
        ("flat_wide", "Wide, flat", DARK_TEAL, (0, (3.3, 2.1))),
        ("variable_wide", "Wide, variable", TEAL, "-"),
    )
    gains = {key: np.asarray(varied[key]["paired_workload_gains"]) for key, _, _, _ in entries}
    pooled = np.concatenate(list(gains.values()))
    lo = math.floor((min(pooled.min(), 0) - 0.004) * 10) / 10
    hi = math.ceil((max(pooled.max(), 0) + 0.004) * 10) / 10
    right.axvline(0, color=GRAY, lw=0.9, zorder=1)
    for key, label, color, line in entries:
        values, counts = np.unique(gains[key], return_counts=True)
        right.step(np.r_[lo, values, hi], np.r_[0, np.cumsum(counts) / counts.sum(), 1],
                   where="post", color=color, ls=line, lw=1.4, label=label)
    right.set(xlim=(lo, hi), ylim=(-0.012, 1.012), xlabel="Realized payoff gain per question",
              ylabel="Workloads at or below gain")
    right.set_yticks(np.linspace(0, 1, 5))
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))
    style_axis(right, grid="y")
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.27),
                 ncol=2, handlelength=1.5, columnspacing=1.1, borderaxespad=0.0)
    fig.savefig(output)
    plt.close(fig)


def factorial_figure(root, output):
    cells = np.asarray(load(root, "variable_lookup.json")["conditions"]["variable_wide"]
                       ["cell_gain_by_initial_and_sources"])
    fig = plt.figure(figsize=(7.1, 2.53))
    ax = fig.add_axes((0.245, 0.205, 0.505, 0.68))
    legend = fig.add_axes((0.775, 0.205, 0.018, 0.68))
    limit = max(0.1, math.ceil(10 * np.abs(cells).max()) / 10)
    cmap = LinearSegmentedColormap.from_list("gain", (LOSS, "#F7F8F8", TEAL))
    edges = np.arange(5) - 0.5
    shown = ax.pcolormesh(edges, edges, cells, cmap=cmap,
                         norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), shading="flat")
    ax.set_ylim(3.5, -0.5)
    for (i, j), gain in np.ndenumerate(cells):
        label = f"{gain:+.3f}" if abs(gain) >= 0.0005 else "0.000"
        ax.text(j, i, label, ha="center", va="center", weight="semibold",
                color="white" if abs(gain) > 0.58 * limit else INK)
    ax.set_xticks(range(4), labels=(1, 2, 3, 4))
    ax.set_yticks(range(4), labels=("55%", "70%", "78%", "90%"))
    ax.set(xlabel="Sources available", ylabel="First-report reliability")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(shown, cax=legend, ticks=(-limit, 0, limit))
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.ax.set_ylabel("Realized gain per question", labelpad=5)
    bar.ax.tick_params(labelsize=7.5, length=0)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="project results directory holding input JSON files")
    parser.add_argument("output", type=Path, help="destination directory for the three vector PDFs")
    args = parser.parse_args()
    configure()
    args.output.mkdir(parents=True, exist_ok=True)
    confidence_figure(args.results, args.output / "figure-confidence.pdf")
    lookup_figure(args.results, args.output / "figure-lookup.pdf")
    factorial_figure(args.results, args.output / "figure-factorial.pdf")


if __name__ == "__main__":
    main()
