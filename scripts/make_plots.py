"""
Figures 1–4 for the report, made from the Spearman CSV files written by make_results and make_scaling.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_DIR / "csv"
FIGURE_DIR = PROJECT_DIR / "figures"

# One fixed color per method, used in every figure.
METHODS = {
    "time": ("Time-uniform", "#257de0"),
    "length": ("Length", "#f47230"),
    "final_value": ("Final-value padding", "#00b894"),
    "zero": ("Zero padding", "#f2a600"),
    "h3": ("H3", "#ee7fac"),
}
REFERENCES = {"dtw": "DTW", "frechet": "Fréchet", "sspd": "SSPD"}
# Euclidean for the coordinate methods; cosine for H3 (its Euclidean distance mostly measures trip size).
HEADLINE_METRIC = {"time": "euclidean", "length": "euclidean", "final_value": "euclidean",
                   "zero": "euclidean", "h3": "cosine"}
H3_EDGE_KM = {4: 22.6, 5: 8.5, 6: 3.2, 7: 1.2}  # average hexagon edge length per resolution

TEXT = "#4a4a4a"
GRID = "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "font.size": 10, "legend.frameon": False, "axes.axisbelow": True,
})


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / name, dpi=200)
    plt.close(fig)
    print(f"  {name}")


def headline(spearman: pd.DataFrame) -> pd.DataFrame:
    """Keep each method's headline distance (Euclidean, or cosine for H3)."""
    return spearman[spearman["vector_distance"] == spearman["method"].map(HEADLINE_METRIC)]


# --- A. Spearman ---------------------------------------------------------------

def plot_spearman_by_method(spearman: pd.DataFrame) -> None:
    """Figure 1: ρ per method and reference, at v = 0 (route only) and v = 4.69 (route + timing)."""
    data = headline(spearman)
    methods = list(METHODS)[::-1]  # top to bottom in METHODS order
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, sharex=True)
    for ax, (reference, reference_label) in zip(axes, REFERENCES.items()):
        for row, method in enumerate(methods):
            label, color = METHODS[method]
            for speed, filled in [(0.0, False), (4.69, True)]:
                value = data[(data["method"] == method) & (data["reference"] == reference)
                             & np.isclose(data["speed"], speed)]["spearman"]
                if value.empty:
                    continue
                ax.scatter(value, row, s=60, color=color if filled else "white",
                           edgecolor=color, linewidth=2, zorder=3)
        ax.axvline(0, color=TEXT, linewidth=0.8)
        ax.set_title(reference_label, loc="left")
        ax.set_xlabel("Spearman ρ")
        ax.set_xlim(-0.35, 1.02)
    axes[0].set_yticks(range(len(methods)), [METHODS[m][0] for m in methods])
    # Legend for the two speeds, drawn in neutral gray so it doesn't suggest a method.
    axes[0].scatter([], [], s=60, color="white", edgecolor=TEXT, linewidth=2, label="v = 0 (route only)")
    axes[0].scatter([], [], s=60, color=TEXT, edgecolor=TEXT, linewidth=2, label="v = 4.69 m/s (route + timing)")
    fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("How well vector distances rank pairs like the reference distances "
                 "(Euclidean; cosine for H3)", x=0.01, ha="left", color=TEXT)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURE_DIR / "fig1_spearman_by_method.png", dpi=200)
    plt.close(fig)
    print("  fig1_spearman_by_method.png")


def plot_spearman_vs_speed(spearman: pd.DataFrame) -> None:
    """Figure 2: ρ against the time weight v, one line per method."""
    data = headline(spearman)
    speeds = sorted(data["speed"].unique())
    positions = {speed: i for i, speed in enumerate(speeds)}  # equal spacing: speeds are categories
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, (reference, reference_label) in zip(axes, REFERENCES.items()):
        for method, (label, color) in METHODS.items():
            rows = data[(data["method"] == method) & (data["reference"] == reference)].sort_values("speed")
            ax.plot(rows["speed"].map(positions), rows["spearman"], color=color, linewidth=2,
                    marker="o", markersize=5, label=label)
        ax.axvspan(positions[speeds[-1]] - 0.5, positions[speeds[-1]] + 0.5, color=GRID, alpha=0.6, zorder=0)
        ax.set_xticks(range(len(speeds)), [f"{speed:g}" for speed in speeds])
        ax.set_xlim(-0.3, len(speeds) - 0.5)
        ax.set_xlabel("Time weight v (m/s)")
        ax.set_title(reference_label, loc="left")
    axes[0].set_ylabel("Spearman ρ")
    axes[-1].text(positions[speeds[-1]], axes[-1].get_ylim()[0] + 0.03, "duration\ndominates",
                  ha="center", va="bottom", fontsize=8, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHODS), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURE_DIR / "fig2_spearman_vs_speed.png", dpi=200)
    plt.close(fig)
    print("  fig2_spearman_vs_speed.png")


def plot_spearman_vs_points(scaling: pd.DataFrame) -> None:
    """Figure 3: ρ against the number of resampled points, time-uniform vs length."""
    data = scaling[scaling["method"].isin(["time", "length"]) & (scaling["vector_distance"] == "euclidean")]
    speed = data["speed"].iloc[0]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (reference, reference_label) in zip(axes, REFERENCES.items()):
        for method in ["time", "length"]:
            label, color = METHODS[method]
            rows = data[(data["method"] == method) & (data["reference"] == reference)].sort_values("parameter")
            ax.plot(rows["parameter"], rows["spearman"], color=color, linewidth=2,
                    marker="o", markersize=4, label=label)
        ax.axvline(10, color=TEXT, linewidth=0.8, linestyle=":")  # the value used in make_results
        ax.set_xscale("log", base=2)
        ticks = sorted(data["parameter"].unique())
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(ticks, [str(tick) for tick in ticks], fontsize=8)
        ax.set_xlabel("Points per trajectory (log scale)")
        ax.set_title(reference_label, loc="left")
    axes[0].set_ylabel("Spearman ρ (Euclidean)")
    axes[0].legend(loc="lower right")
    fig.suptitle(f"Spearman against points per trajectory (v = {speed:g} m/s; dotted line = the 10 points used in make_results)",
                 x=0.01, ha="left", color=TEXT)
    save(fig, "fig3_spearman_vs_points.png")


def plot_spearman_vs_h3_resolution(scaling: pd.DataFrame) -> None:
    """Figure 4: ρ against H3 resolution, cosine vs Euclidean."""
    data = scaling[scaling["method"] == "h3"]
    speed = data["speed"].iloc[0]
    _, color = METHODS["h3"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (reference, reference_label) in zip(axes, REFERENCES.items()):
        # Solid line + filled circles = cosine; dashed line + hollow squares = Euclidean.
        for metric, style, marker, face in [("cosine", "-", "o", color), ("euclidean", "--", "s", "white")]:
            rows = data[(data["reference"] == reference) & (data["vector_distance"] == metric)].sort_values("parameter")
            ax.plot(rows["parameter"], rows["spearman"], color=color, linewidth=2, linestyle=style,
                    marker=marker, markersize=7, markerfacecolor=face, markeredgewidth=2,
                    label=metric.capitalize())
            # Name each line at its right end, so the reader doesn't need the legend.
            last = rows.iloc[-1]
            ax.annotate(metric.capitalize(), (last["parameter"], last["spearman"]), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9, color=TEXT)
        resolutions = sorted(data["parameter"].unique())
        ax.set_xticks(resolutions, [f"{r}\n({H3_EDGE_KM.get(r, float('nan')):g} km)" for r in resolutions])
        ax.set_xlim(resolutions[0] - 0.3, resolutions[-1] + 0.9)  # room for the end labels
        ax.set_xlabel("H3 resolution (cell edge)")
        ax.set_title(reference_label, loc="left")
    axes[0].set_ylabel("Spearman ρ")
    fig.suptitle(f"H3: coarser cells preserve distances better (v = {speed:g} m/s)",
                 x=0.01, ha="left", color=TEXT)
    save(fig, "fig4_spearman_vs_h3_resolution.png")


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    print(f"Reading {CSV_DIR}, writing figures to {FIGURE_DIR}")

    spearman = pd.read_csv(CSV_DIR / "spearman_total.csv")
    plot_spearman_by_method(spearman)
    plot_spearman_vs_speed(spearman)

    scaling_path = next((CSV_DIR / "scaling").glob("speed_*/spearman_all.csv"), None)
    if scaling_path is not None:
        scaling = pd.read_csv(scaling_path)
        plot_spearman_vs_points(scaling)
        plot_spearman_vs_h3_resolution(scaling)


if __name__ == "__main__":
    main()