"""Fig 0: study design (pipeline) and a worked SHAP example.

Run from the project root:  python -m src.make_method_figure
Panel B uses illustrative toy numbers (stated on the figure), not model output.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from src.viz import C_GREY, save_fig, set_style

C_POS, C_NEG = "#E45756", "#4C78A8"
FILL = {"data": "#EEF1F5", "rq1": "#E3EDF8", "rq2": "#FDEBD8", "rq3": "#E4F2E3"}
EDGE = {"data": "#8A94A6", "rq1": "#4C78A8", "rq2": "#F58518", "rq3": "#54A24B"}


def box(ax, x, y, w, h, text, kind, size=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.2, shrinkA=0, shrinkB=0))


def main():
    set_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.75, 1]})

    # Panel A: pipeline
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
    box(ax, 0.1, 2.2, 2.0, 1.6, "UCI data\nn = 30,000\n23 features", "data")
    box(ax, 2.8, 4.1, 2.6, 1.5, "RQ1 Explore\ngroup default rates,\nWilson CI, Spearman", "rq1")
    box(ax, 2.8, 2.0, 2.6, 1.4, "Stratified split\n(once, seed 42)", "data")
    box(ax, 6.0, 3.3, 2.7, 1.7, "Train 80% (n = 24,000)\ntune XGBoost;\n5-fold CV vs logistic", "rq2")
    box(ax, 6.0, 0.3, 2.7, 1.9, "Test 20% (n = 6,000)\nused once: AUC,\nPR-AUC, Brier, ECE", "rq2")
    box(ax, 9.3, 0.3, 2.6, 1.9, "RQ3 Explain\nTreeSHAP on test:\nglobal, local,\nsubgroups", "rq3")
    arrow(ax, 2.1, 3.4, 2.8, 4.6); arrow(ax, 2.1, 2.9, 2.8, 2.7)
    arrow(ax, 5.4, 3.0, 6.0, 3.9); arrow(ax, 5.4, 2.4, 6.0, 1.4)
    arrow(ax, 7.35, 3.3, 7.35, 2.2)
    ax.text(7.45, 2.65, "final model", fontsize=7.5, color="#555555")
    arrow(ax, 8.7, 1.25, 9.3, 1.25)
    ax.annotate("", xy=(10.6, 2.2), xytext=(5.4, 5.3),
                arrowprops=dict(arrowstyle="-|>", color=EDGE["rq1"], lw=1.1, ls="--",
                                connectionstyle="arc3,rad=-0.3"))
    ax.text(10.6, 4.3, "compare feature\nrankings", fontsize=7.5, color=EDGE["rq1"], ha="center")
    ax.set_title("A: Study design — test data untouched until final evaluation", loc="left",
                 fontsize=10.5, fontweight="bold")

    # Panel B: worked SHAP example (toy numbers)
    sig = lambda z: 1 / (1 + np.exp(-z))
    base, contrib = -1.26, [("PAY_0 = 2", 1.48), ("LIMIT_BAL = 90k", 0.28)]
    cum = base
    bx.barh(0, 0.02, left=base, color="black", height=0.5)
    labels = ["Base value\n(average customer)"]
    for j, (lab, v) in enumerate(contrib, start=1):
        bx.barh(j, v, left=cum, color=C_POS if v > 0 else C_NEG, height=0.5)
        bx.text(cum + v + 0.05, j, f"{v:+.2f}", va="center", fontsize=9)
        cum += v
        labels.append(lab)
    bx.barh(3, 0.02, left=cum, color="black", height=0.5)
    labels.append("Prediction")
    bx.text(base - 0.05, 0, f"{base:.2f}  ({sig(base):.0%})", va="center", ha="right", fontsize=9)
    bx.text(cum + 0.08, 3, f"{cum:.2f}  ({sig(cum):.0%})", va="center", fontsize=9)
    bx.axvline(base, color=C_GREY, ls="--", lw=1); bx.axvline(cum, color=C_GREY, ls="--", lw=1)
    bx.set_yticks(range(4), labels, fontsize=9); bx.invert_yaxis()
    bx.set_xlim(-2.6, 1.3); bx.set_xlabel("log-odds of default (probability in brackets)")
    bx.grid(axis="x", alpha=0.3); bx.grid(axis="y", visible=False)
    bx.set_title("B: SHAP splits one prediction into feature contributions", loc="left",
                 fontsize=10.5, fontweight="bold")
    bx.text(0, -0.28, "base + Σ SHAP = prediction:  −1.26 + 1.48 + 0.28 = 0.50", transform=bx.transAxes,
            fontsize=8.5, color="#333333")
    bx.text(0, -0.36, "SHAP = marginal contribution averaged over all feature orders. Toy numbers.",
            transform=bx.transAxes, fontsize=7.5, color=C_GREY)
    fig.tight_layout()
    save_fig(fig, "fig00_method")


if __name__ == "__main__":
    main()
