"""Make Fig. 2 (main results + ablation) for the paper. Data are verified numbers."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})

BLUE, GREEN, ORANGE, RED = "#4C72B0", "#55A868", "#DD8452", "#C44E52"

fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), gridspec_kw={"width_ratios": [1.15, 1.15, 1.5]})

# Panel A: TextVQA-5000
labels = ["Base", "+Onset\nGuard", "+Range\nGate", "+Both"]
vals = [63.912, 64.700, 64.220, 65.016]
colors = [RED, BLUE, ORANGE, GREEN]
ax = axes[0]
bars = ax.bar(labels, vals, color=colors, width=0.62)
ax.set_ylim(63.0, 65.6)
ax.set_title("TextVQA-5000 (W4A4)")
ax.set_ylabel("accuracy")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

# Panel B: OCRBench-1000
labels = ["Base", "+Onset\nGuard", "+Range\nGate", "+Both"]
vals = [68.4, 69.2, 71.0, 71.3]
ax = axes[1]
bars = ax.bar(labels, vals, color=colors, width=0.62)
ax.set_ylim(66.5, 72.6)
ax.set_title("OCRBench-1000 (W4A4)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

# Panel C: ablation, TextVQA shard-0 (n=500), base 64.8
labels = ["Base", "Onset\n(top-2, vote)", "First-3 pos.\n(vote)", "Any pos.\n(vote)", "Blind swap\n(no vote)"]
vals = [64.8, 65.4, 65.24, 64.02, 62.88]
colors = [RED, GREEN, BLUE, BLUE, "#8C8C8C"]
ax = axes[2]
bars = ax.bar(labels, vals, color=colors, width=0.62)
ax.set_ylim(61.5, 66.3)
ax.set_title("Ablation, TextVQA shard-0 (n=500)")
ax.axhline(64.8, color="black", lw=0.7, ls="--")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
for t in ax.get_xticklabels():
    t.set_fontsize(6.8)

fig.tight_layout()
fig.savefig("fig_results.pdf", bbox_inches="tight")
fig.savefig("fig_results.png", dpi=220, bbox_inches="tight")
print("saved")
