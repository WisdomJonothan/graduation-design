"""Full-task budget curves with the completed matched-loss control visible."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DAY=Path('D:/MASQuant复现/results/server-author/20261204并行对照')
SOURCE=DAY/'低预算与损失消融全量完成'
low=json.loads((SOURCE/'masquant-normalized-modal-low-full-20261204/low-budget-paired.json').read_text(encoding='utf8'))
loss=json.loads((SOURCE/'masquant-author-loss-modal-full-20261204/loss-ablation-paired.json').read_text(encoding='utf8'))
x=[262545408/2**20,1027104768/2**20]
fig,axes=plt.subplots(1,2,figsize=(11,4.8));fig.subplots_adjust(left=.07,right=.98,top=.76,bottom=.24,wspace=.25)
for ax,task,old,new,author in zip(axes,['TextVQA: 5,000 questions','OCRBench: 1,000 questions'],[[59.852,61.652],[63.9,67.8]],[[62.976,63.912],[67.8,68.4]],[62.032,69.9]):
    for label,y,color in [('Legacy A8 calibration',old,'#7d8792'),('Normalized A4 calibration',new,'#1665a8')]:
        ax.plot(x,y,'o--',color=color,label=label,linewidth=1.6,markersize=6)
        for xx,yy in zip(x,y):ax.annotate(f'{yy:.2f}',(xx,yy),xytext=(0,8 if label.startswith('Normalized') else -17),textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.scatter([x[1]],[author],marker='^',color='#c47b28',s=55,label='Author loss, A4 calibration')
    ax.annotate(f'{author:.2f}',(x[1],author),xytext=(-30,5),textcoords='offset points',fontsize=9,color='#a9651a')
    ax.set_title(task,fontsize=11);ax.set_xlabel('BF16 CMC storage (MiB)');ax.set_xlim(100,1120);ax.set_ylim(min(old)-2,max(new+[author])+2);ax.set_xticks(x,['250.38','979.52']);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Official score (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.88),frameon=False,fontsize=9)
fig.suptitle('Full validation: accuracy versus compensation storage',fontsize=14,y=.98)
fig.text(.025,.055,'Same model, W4A4 inference and group64 ordering. Each marker is measured; connecting lines are guides.\nOnly CMC factor storage is on the x-axis; whole-model memory and real INT4 latency are not measured here.\nThe matched author-loss control improves OCRBench over normalized loss; it remains in the comparison.',fontsize=8.4,color='#505b66')
for ext in ['png','svg']:fig.savefig(DAY/'图表'/('full_budget_loss_20261204.'+ext),dpi=220,facecolor='white')
print('Saved complete budget and loss comparison')
