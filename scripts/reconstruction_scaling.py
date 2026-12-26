"""Reconstruction error for time-uniform and length resampling at 2, 4, ..., 1024 points.

Reconstruction error is per trip, so no pairs are needed. Each (method, points) result is
cached as csv/scaling/reconstruction/<method>_<points>.csv; delete a file to recompute it.

Usage (from the repo root):
    python -m scripts.reconstruction_scaling                 # compute missing results, then plot
    python -m scripts.reconstruction_scaling --plot-only     # only plot what's already computed
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter

PROJECT_DIR = Path(__file__).resolve().parent.parent
TRIPS_PATH = PROJECT_DIR / "csv" / "nari_trips.csv"
OUTPUT_DIR = PROJECT_DIR / "csv" / "scaling" / "reconstruction"
FIGURE_DIR = PROJECT_DIR / "figures"

POINTS = [2 ** power for power in range(1, 11)]  # 2, 4, ..., 1024
METHODS = {"time": ("Time-uniform", "#257de0"), "length": ("Length", "#f47230")}
TEXT = "#4a4a4a"
GRID = "#e6e6e6"


def compute(method: str, n_points: int, trips: pd.DataFrame, coords: dict) -> pd.DataFrame:
    """Reconstruction error of every trip for one method and point count."""
    # Imported here so --plot-only works without the project's vectorizer dependencies.
    from results import reconstruction_error
    from src import length_resampling, time_uniform_resampling

    # The reconstruction error only uses x and y, so the speed doesn't matter; 0 keeps it simple.
    if method == "time":
        vectorizer = time_uniform_resampling.Time_uniform_resampling(sampling_rate=n_points, speed=0.0)
    else:
        vectorizer = length_resampling.Length_resampling(length_intervals=n_points, speed=0.0)

    rows = [
        (trip_id, *reconstruction_error.reconstruction_error(coords[trip_id], features))
        for trip_id, features in vectorizer.vectorize(trips)
    ]
    return pd.DataFrame(rows, columns=["trip_id", "mean_error", "max_error"]).assign(method=method, points=n_points)


def compute_missing() -> None:
    from src import projection

    trips = pd.read_csv(TRIPS_PATH, usecols=["trip_id", "n_points", "wkt"])
    coords = {trip_id: projection.to_xyt(wkt, 0.0) for trip_id, wkt in zip(trips["trip_id"], trips["wkt"])}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for method in METHODS:
        for n_points in POINTS:
            path = OUTPUT_DIR / f"{method}_{n_points}.csv"
            if path.exists():
                print(f"  cached: {path.name}")
                continue
            print(f"  computing: {path.name}")
            compute(method, n_points, trips, coords).to_csv(path, index=False)


def plot() -> None:
    """Median reconstruction error per point count, with a 25th–75th percentile band."""
    results = pd.concat(pd.read_csv(path) for path in sorted(OUTPUT_DIR.glob("*_*.csv")))
    summary = results.groupby(["method", "points"])["mean_error"].describe(percentiles=[0.25, 0.5, 0.75])

    plt.rcParams.update({
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, (label, color) in METHODS.items():
        if method not in summary.index.get_level_values("method"):
            continue
        rows = summary.loc[method]
        ax.fill_between(rows.index, rows["25%"], rows["75%"], color=color, alpha=0.15, linewidth=0)
        ax.plot(rows.index, rows["50%"], color=color, linewidth=2, marker="o", markersize=5, label=label)

    ticks = sorted(results["points"].unique())
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.set_yscale("log")
    ax.axvline(16, color=TEXT, linewidth=0.8, linestyle=":")
    ax.annotate("16 points: enough to rank pairs (Figure 3)", (16, 1), xycoords=("data", "axes fraction"),
                xytext=(5, -12), textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xlabel("Points per trip (log scale)")
    ax.set_ylabel("Mean distance to the real path (m, log scale)")
    ax.set_title("Reconstruction error by number of points (line = median trip, band = 25th–75th percentile)",
                 loc="left", fontsize=9)
    ax.legend(loc="upper right")
    FIGURE_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "reconstruction_vs_points.png", dpi=200)
    print(f"  {FIGURE_DIR / 'reconstruction_vs_points.png'}")

    # The numbers behind the figure, for the text.
    print(summary[["25%", "50%", "75%"]].round(1).to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        compute_missing()
    plot()


if __name__ == "__main__":
    main()