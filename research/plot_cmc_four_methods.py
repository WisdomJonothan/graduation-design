"""Plot the frozen equal-budget CMC contrasts, including multiplicity-adjusted intervals."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path("D:/MASQuant复现/results/server-author/20261203阶段结果")
SOURCE = ROOT/"谱秩全量/cmc-four-methods-full-paired.json"
OUTPUT = ROOT/"图表"


def main():
    record = json.loads(SOURCE.read_text(encoding="utf8"))
    assert record["cmc_bf16_bytes_each"] == 262545408
    assert record["dynamic_scales_per_token_each"] == 13104
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
                         "axes.spines.right":False,"svg.fonttype":"none"})
    fig, axes = plt.subplots(1,2,figsize=(10.5,4.3),sharey=True)
    methods = [("fitted","Activation-error fit","#0072B2"),
               ("shuffled","Within-family shuffle","#D55E00"),
               ("spectral","Spectral allocation","#009E73")]
    for axis,(task,title,n) in zip(axes,[("textvqa","TextVQA",5000),("ocrbench","OCRBench",1000)]):
        data = record["tasks"][task]
        assert data["n"] == n
        axis.axvline(0,color="0.35",linestyle="--",linewidth=1,zorder=0)
        for pos,(key,label,color) in enumerate(methods):
            contrast = data["paired"][f"uniform05 minus {key}"]
            gain = -contrast["gain_pp"]
            lo,hi = [-v for v in contrast["image_bootstrap_95ci_pp"][::-1]]
            alo,ahi = [-v for v in contrast["six_comparison_bonferroni_99_1667ci_pp"][::-1]]
            y = 2-pos
            axis.errorbar(gain,y,xerr=[[gain-alo],[ahi-gain]],fmt="none",ecolor="0.6",
                          elinewidth=1.4,capsize=4,zorder=1)
            axis.errorbar(gain,y,xerr=[[gain-lo],[hi-gain]],fmt="o",color=color,
                          elinewidth=4,capsize=0,markersize=6,zorder=2)
            axis.annotate(f"{gain:+.2f}",(gain,y),xytext=(0,11),textcoords="offset points",
                          ha="center",color=color,fontsize=9)
        axis.set(title=f"{title} ({n:,} questions)",xlabel="Gain vs uniform rank 0.05 (percentage points)",
                 xlim=(-1.6,6.6),ylim=(-.45,2.65),yticks=[2,1,0])
        axis.set_yticklabels([m[1] for m in methods])
        axis.xaxis.grid(True,color="0.92",zorder=0)
    fig.suptitle("Equal CMC budget: full-task results",fontsize=14,y=.96)
    fig.text(.5,.84,"W4A4 simulation; group size 64; separate modality ordering; CMC 250.38 MiB per method",
             ha="center",fontsize=9,color="0.3")
    legend = [Line2D([0],[0],color="0.25",linewidth=4,label="95% paired image bootstrap interval"),
              Line2D([0],[0],color="0.6",linewidth=1.4,marker="|",label="Bonferroni interval, 6 contrasts/task")]
    fig.legend(handles=legend,loc="lower center",bbox_to_anchor=(.55,.09),frameon=False,ncol=2,fontsize=8)
    fig.text(.55,.035,"Exploratory four-method comparison; original registered primary results remain separately archived.",
             ha="center",fontsize=8,color="0.35")
    fig.subplots_adjust(left=.225,right=.98,bottom=.27,top=.77,wspace=.12)
    target = OUTPUT/"CMC等预算全量对照_20261203"
    fig.savefig(str(target)+".png",dpi=200)
    fig.savefig(str(target)+".svg")
    provenance = {"source":str(SOURCE),"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  "plot_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "matplotlib":matplotlib.__version__,"units":"percentage-point difference",
                  "intervals":"All plotted intervals are paired image-cluster percentile intervals."}
    Path(str(target)+".json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf8")
    print(str(target)+".png")


if __name__ == "__main__":
    main()
