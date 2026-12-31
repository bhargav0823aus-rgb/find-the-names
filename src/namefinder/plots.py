"""Draw what the links between labels learned, and the results."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .data import LABELS  # noqa: E402

BLUE, ORANGE, GREEN, GREY = "#2563a8", "#c2571a", "#2e7d4f", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 150})


def main():
    m = json.loads(Path("results/metrics.json").read_text(encoding="utf-8"))
    table = np.array(m["follow"])
    top = np.abs(table).max()
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.imshow(table, cmap="RdBu", vmin=-top, vmax=top)
    for i, row in enumerate(table):
        for j, x in enumerate(row):
            impossible = LABELS[j][0] == "I" and (LABELS[i] == "O" or LABELS[i][2:] != LABELS[j][2:])
            ax.text(j, i, f"{x:+.1f}", ha="center", va="center", color="white" if abs(x) > top * 0.6 else "black", fontsize=9)
            if impossible:
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fill=False, edgecolor="black", lw=1.4))
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set(xlabel="this label", ylabel="the label before it")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    fig.text(0.5, 0.02, "Blue: likely to follow. Red: unlikely. Black boxes: combinations that make no sense.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("results/links.png")

    fig, ax = plt.subplots(figsize=(8, 3.3))
    kinds = [("all", "all names"), ("PER", "people"), ("LOC", "places"), ("ORG", "organisations")][::-1]
    for n, (name, colour) in enumerate((("one word at a time", "#bfbfbf"), ("CRF", BLUE))):
        bars = ax.barh([i + (0.2 if n == 0 else -0.2) for i in range(4)], [m["test"][name][k]["f1"] for k, _ in kinds], 0.38, color=colour, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_yticks(range(4), [k for _, k in kinds])
    ax.set(xlabel="F1 for whole names (higher is better)", xlim=(0, 1))
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.16))
    fig.tight_layout()
    fig.savefig("results/scores.png")


if __name__ == "__main__":
    main()
