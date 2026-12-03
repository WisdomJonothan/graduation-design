"""Export the matched group-width-64 accuracy and generation comparison."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARMS = (
    ("contiguous", "Contiguous groups", "#6B7786"),
    ("shared_averaged_order", "Shared average order", "#636BB2"),
    ("shared_text_order", "Shared text order", "#2986A0"),
    ("modality_specific_orders", "Separate image / text orders", "#0F6856"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    study = json.loads(args.data.read_text(encoding="utf-8"))
    tasks = [(name, study["tasks"][task]) for task, name in (("textvqa", "TextVQA"), ("ocrbench", "OCRBench"))]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, panels = plt.subplots(2, 2, figsize=(8.0, 4.8), sharey=True)
    fig.subplots_adjust(left=.279, right=.973, top=.84, bottom=.24, wspace=.20, hspace=.52)
    positions = list(reversed(range(len(ARMS))))
    labels = [label for _, label, _ in ARMS]
    colors = [color for _, _, color in ARMS]
    fig.text(.04, .948, "Channel order in 4-bit activation groups", fontsize=14, fontweight="semibold")
    for col, (task, result) in enumerate(tasks):
        n = result["n"]
        score = [result["scores"][key]["score"] for key, _, _ in ARMS]
        cap = [100 * result["scores"][key]["capped_128"] / n for key, _, _ in ARMS]
        for row, (series, limit, axis_label) in enumerate(((score, 80, "Official score"), (cap, 36, "128-token cap hit (%)"))):
            ax = panels[row, col]
            ax.barh(positions, series, color=colors, height=.60, zorder=2)
            ax.set_xlim(0, limit)
            ax.set_yticks(positions, labels=labels)
            ax.tick_params(axis="y", length=0, pad=5)
            ax.set_xlabel(axis_label, labelpad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.25, linewidth=.6)
            for y, value in zip(positions, series):
                ax.text(value + limit * .018, y, f"{value:.1f}", ha="left", va="center", fontsize=8.5)
        panels[0, col].set_title(f"{task}  ({n:,} questions)", fontsize=10, loc="left", pad=9)
        comparison = result["paired_exploratory_95ci"]["modality_specific_orders compared with contiguous"]
        lo, hi = comparison["image_bootstrap_95ci_pp"]
        fig.text(.279 + .38 * col, .119, f"{comparison['gain_pp']:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]",
                 fontsize=8, color="#0F594E")
    fig.text(.04, .108, "Separate vs contiguous\nPaired 95% CI", fontsize=8, color="#0F594E", va="center")
    fig.text(.04, .045, "Qwen2.5-VL-3B · W4A4 simulation · Group width 64 · A8 calibration · BF16 CMC rank ratio 0.2",
             fontsize=8, color="#495360")
    fig.savefig(args.output, dpi=200, metadata={"Title": "Matched W4A4 activation group order comparison"})
    plt.close(fig)


if __name__ == "__main__":
    main()
