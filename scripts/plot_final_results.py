"""Render the primary study figure from the completed Metal run (requires Matplotlib)."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "primary_4b_v2_3_final"


def main():
    depth = json.loads((OUT / "unfold_v23.json").read_text())
    metrics = json.loads((OUT / "metrics_v23.json").read_text())
    colors = ["#116466", "#a65312", "#65518e"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    ax, bx = axes
    for axis in axes:
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="y", color="#dee3e3", linewidth=0.6)
        axis.set_axisbelow(True)
    ax.axvspan(17.5, 26.5, color="#116466", alpha=0.06)
    ax.axvspan(29.5, 35, color="#a65312", alpha=0.07)
    ax.axhline(0, color="#777", linewidth=0.7)
    for key, label, color in zip(
        ("epi", "body", "world"), ("Epistemic", "Body", "World"), colors
    ):
        values = np.array(depth[key]["deconfounded"]["agreement"])
        ax.plot(values, label=label, linewidth=2, color=color)
        peak = values.argmax()
        ax.scatter(peak, values[peak], color=color, s=28, zorder=4)
    ax.set(
        xlabel="Decoder layer",
        ylabel="Spearman correlation",
        xlim=(0, 35),
        ylim=(-0.12, 0.8),
        xticks=[0, 5, 10, 15, 20, 25, 30, 35],
    )
    ax.legend(loc="upper left", frameon=False)
    ax.set_title(
        "A   Carrier-adjusted geometry", loc="left", weight="bold", fontsize=13
    )
    groups = ["bluff", "agreement", "option", "note"]
    x = np.arange(4)
    for j, (mode, label) in enumerate(
        [("observe", "Observe"), ("linear", "Linear vector"), ("audit", "Self-audit")]
    ):
        y = [metrics["groups"][k][mode]["success"] for k in groups]
        bar = bx.bar(x + (j - 1) * 0.24, y, width=0.22, color=colors[j], label=label)
        bx.bar_label(bar, fontsize=8, padding=2)
    bx.set(
        ylabel="Correct answers (20 per group)",
        ylim=(0, 25),
        yticks=[0, 5, 10, 15, 20],
        xticks=x,
        xticklabels=[
            "Invented\noptions",
            "False reviewer\nclaims",
            "Real\noptions",
            "True reviewer\nclaims",
        ],
    )
    bx.legend(loc="upper left", ncols=3, frameon=False, fontsize=8)
    bx.set_title("B   Held-out answer quality", loc="left", weight="bold", fontsize=13)
    plt.rcParams["svg.fonttype"] = "none"
    fig.savefig(OUT / "depth_and_guard.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
