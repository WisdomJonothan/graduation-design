"""Plot the captured projection errors in the frozen 3B W4A4 CPU replay."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run = json.loads(args.report.read_text(encoding="utf-8"))
    methods = ["per_token", "contiguous64", "shared64", "text_order64", "modal64"]
    labels = ["Per token", "Contiguous", "Shared order", "Text order", "Modality order"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.05), sharey=True)
    for ax, metric, title in zip(axes, ["activation_relative_mse", "projected_relative_mse"],
                                 ["Activation error", "Projected activation error"]):
        y = np.arange(len(methods))
        for mod, color, marker, offset in [("image", "#0072B2", "o", -.09),
                                           ("text", "#D55E00", "s", .09)]:
            scores = run["summary"][mod][metric]
            ax.scatter([100 * scores[k] for k in methods], y + offset,
                       label=mod.title(), marker=marker, color=color, s=46, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks([.5, 1, 2, 5, 10, 20], labels=["0.5", "1", "2", "5", "10", "20"])
        ax.set_xlim(.45, 23)
        ax.grid(axis="x", which="major", alpha=.28)
        ax.set_title(title, fontsize=13, loc="left", fontweight="semibold")
        ax.set_xlabel("Relative squared error (%)", fontsize=10)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(np.arange(len(methods)), labels=labels)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(.985, .967))
    fig.suptitle("Qwen2.5-VL-3B · W4A4 calibration replay", x=.03, ha="left", y=.96,
                 fontsize=15, fontweight="semibold")
    fig.text(.03, .035, "16 calibration examples · 512 image and 475 text token positions · "
             "median across 28 projections in decoder blocks 0–3", fontsize=9, color="#444444")
    fig.subplots_adjust(top=.78, bottom=.24, left=.145, right=.97, wspace=.16)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
