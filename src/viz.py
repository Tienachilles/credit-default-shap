"""Shared figure style and helpers so all figures look consistent."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

# Colour-blind safe pair (blue / orange), never red vs green.
C_NO = "#4C78A8"     # non-default
C_YES = "#E45756"    # default (orange-red, distinguishable from blue)
C_MAIN = "#4C78A8"   # single-series bars
C_GREY = "#9E9E9E"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.3,
        "legend.frameon": False,
    })


def save_fig(fig, name: str):
    """Save a 300-dpi PNG into figures/."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")


def wilson_ci(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion k/n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def default_rate_table(df: pd.DataFrame, by: str, target: str = "DEFAULT") -> pd.DataFrame:
    """Default rate per group with n and 95% Wilson CI."""
    g = df.groupby(by, observed=True)[target].agg(n="size", k="sum").reset_index()
    g["rate"] = g["k"] / g["n"]
    g["lo"], g["hi"] = wilson_ci(g["k"], g["n"])
    return g
