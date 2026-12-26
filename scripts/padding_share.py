"""Padding share by length ratio, for zero and last-value padding: as a bar chart and as a table.

Usage (from the repo root):
    python -m scripts.padding_share_figure            # v = 4.69
    python -m scripts.padding_share_figure 0          # another speed
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = PROJECT_DIR / "csv"
FIGURE_DIR = PROJECT_DIR / "figures"
SPEED = float(sys.argv[1]) if len(sys.argv) > 1 else 4.69

FILES = {  # the two padding methods' files have slightly different names
    "zero": ("Zero padding", "#f2a600", f"padding_distortion_zero_speed_{SPEED:g}.csv"),
    "final_value": ("Final-value padding", "#00b894", f"padding_distortion_last_value_{SPEED:g}.csv"),
}
# "Equal" gets its own group: there the two padding methods behave completely differently.
RATIO_BINS = [1, 1.0001, 1.5, 3, 10, np.inf]
RATIO_LABELS = ["Equal length", "1–1.5×", "1.5–3×", "3–10×", "10× or more"]

TEXT = "#4a4a4a"
GRID = "#e6e6e6"
plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 10, "legend.frameon": False,
})


def share_table() -> pd.DataFrame:
    """Median padding share (%) per length-ratio group, plus the number of pairs."""
    columns = {}
    for method, (label, _, filename) in FILES.items():
        data = pd.read_csv(CSV_DIR / filename, usecols=["length_ratio", "padding_share"])
        groups = pd.cut(data["length_ratio"], RATIO_BINS, labels=RATIO_LABELS, include_lowest=True)
        columns["Pairs"] = data.groupby(groups, observed=False).size()
        columns[label] = 100 * data.groupby(groups, observed=False)["padding_share"].median()
    return pd.DataFrame(columns)

def plot_table(table: pd.DataFrame) -> None:
    labels = [FILES[method][0] for method in FILES]
    cells = [[group, f"{pairs:,}", *((table.loc[group, label]) for label in labels)]
             for group, pairs in zip(table.index, table["Pairs"])]
    header = ["Length ratio", "Pairs", *labels]

    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    ax.axis("off")
    drawn = ax.table(cellText=cells, colLabels=header, loc="center", cellLoc="center")
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(10)
    drawn.scale(1, 1.6)
    for (row, column), cell in drawn.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_text_props(weight="bold", color=TEXT)
            cell.set_facecolor("#f4f4f4")
        else:
            cell.set_text_props(color=TEXT)
    ax.set_title(f"Median share of the distance from padding (v = {SPEED:g} m/s)", loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"padding_share_table_speed_{SPEED:g}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURE_DIR.mkdir(exist_ok=True)
    table = share_table()
    print(table.to_string())
    plot_table(table)
    print(f"Figures written to {FIGURE_DIR}")


if __name__ == "__main__":
    main()