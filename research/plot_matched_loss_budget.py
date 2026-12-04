"""Plot the complete matched-A4 loss control at both measured CMC budgets."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('D:/MASQuant复现/graduation-design');OUT=Path('D:/MASQuant复现/results/server-author/20261204并行对照/图表')
source=ROOT/'results/scoreboard.json';board=json.loads(source.read_text(encoding='utf8'));rows={r['id']:r for r in board['full_3b']}
groups=[('Legacy A8 calibration',['mas-a4-modal-r005','mas-a4-modal-r02'],'#89939d','--','o'),
        ('A4: author joint loss',['author-loss-modal-a4-low','author-loss-modal-a4-high'],'#c47b28','-','^'),
        ('A4: separate means',['normalized-modal-a4-low','normalized-modal-a4-high'],'#1665a8','-','o')]
x=[262545408/2**20,1027104768/2**20]
fig,axes=plt.subplots(1,2,figsize=(11.8,5.1));fig.subplots_adjust(left=.07,right=.97,top=.76,bottom=.22,wspace=.28)
for ax,task,title in zip(axes,['textvqa','ocrbench'],['TextVQA: 5,000 questions','OCRBench: 1,000 questions']):
    data=[]
    for label,ids,color,line,marker in groups:
        y=[rows[i][task] for i in ids];data+=y;ax.plot(x,y,color=color,linestyle=line,marker=marker,label=label,linewidth=1.7,markersize=6)
        for k,(xx,yy) in enumerate(zip(x,y)):
            shift=(0,9)
            if label.startswith('Legacy'):shift=(0,-18)
            if task=='textvqa' and label.startswith('A4: author'):shift=(0,-18 if k==0 else 8)
            if task=='textvqa' and label.startswith('Legacy') and k==0:shift=(0,8)
            ax.annotate(f'{yy:.3f}' if task=='textvqa' else f'{yy:.1f}',(xx,yy),xytext=shift,textcoords='offset points',ha='center',fontsize=9,color=color)
    ax.set_title(title,fontsize=11);ax.set_xlim(110,1120);ax.set_ylim(min(data)-1.6,max(data)+1.5)
    ax.set_xticks(x,['250.38','979.52']);ax.set_xlabel('BF16 CMC factor storage (MiB)');ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Official score (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',bbox_to_anchor=(.5,.88),frameon=False,fontsize=9)
fig.suptitle('Matched A4 calibration: loss and compensation budget',fontsize=14,y=.98)
fig.text(.03,.055,'Every marker uses complete validation. Solid curves share A4 calibration, grouping and CMC bytes.\nSeparate means improve TextVQA at both budgets; OCRBench loss differences have confidence intervals crossing zero.\nThe x-axis counts compensation factors only. Connecting lines do not imply measured intermediate budgets.',fontsize=8.5,color='#505b66')
OUT.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(OUT/('full_matched_loss_budget_20261204.'+ext),dpi=200,facecolor='white')
values={i:{'textvqa':rows[i]['textvqa'],'ocrbench':rows[i]['ocrbench']} for _,ids,*_ in groups for i in ids}
(OUT/'full_matched_loss_budget_20261204.source.json').write_text(json.dumps({'scoreboard_sha256_at_plot':hashlib.sha256(source.read_bytes()).hexdigest(),'points':values,'cmc_bf16_bytes':[262545408,1027104768]},indent=2)+'\n')
print('Saved measured matched-loss budget curves')
