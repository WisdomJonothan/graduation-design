"""Plot only the four measured arms on the same fresh DocVQA cohort."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DAY=Path('D:/MASQuant复现/results/server-author/20261204并行对照')
data=json.loads((DAY/'文档确认完成与低预算准备/masquant-normalized-docvqa-20261204/docvqa-paired.json').read_text(encoding='utf8'))
fig,ax=plt.subplots(figsize=(8.8,4.9));fig.subplots_adjust(left=.12,right=.96,bottom=.23,top=.79)
for method,label,color in [('legacy','Legacy (A8 calibration)','#7d8792'),('normalized','Normalized (A4 calibration)','#1665a8')]:
    rows=[data['scores'][method+'-'+budget] for budget in ['low','high']]
    x=[r['cmc_bf16_bytes']/2**20 for r in rows];y=[r['official_anls_percent'] for r in rows]
    ax.plot(x,y,'o--',color=color,label=label,linewidth=1.7,markersize=7)
    for i,(xx,yy) in enumerate(zip(x,y)):
        ax.annotate(f'{yy:.2f}',(xx,yy),xytext=(0,11 if method=='normalized' else -19),textcoords='offset points',ha='center',color=color,fontsize=11)
ax.set_xlabel('BF16 CMC factor storage (MiB)');ax.set_ylabel('Official ANLS (%)');ax.set_xticks([262545408/2**20,1027104768/2**20],['250.38 (ratio 0.05)','979.52 (ratio 0.2)']);ax.set_xlim(110,1120);ax.set_ylim(68,83);ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False);ax.legend(loc='upper left',frameon=False)
fig.suptitle('Fresh DocVQA: effect of the calibration change at two CMC budgets',fontsize=13,y=.96)
fig.text(.5,.86,'256 identical pages / 243 source documents; 469 previously used documents excluded',ha='center',fontsize=9)
fig.text(.03,.055,'Markers are measured configurations; dashed lines are guides, not measured intermediate ranks.\nLow-budget paired change: +5.61 pp, 95% CI [0.92, 10.35]; two-comparison 97.5% CI [0.23, 11.05].\nThe registered primary comparison is the high budget; the low budget remains secondary.',fontsize=8.6,color='#4d5762')
out=DAY/'图表'
for ext in ['png','svg']:fig.savefig(out/('docvqa_two_budgets_20261204.'+ext),dpi=220,facecolor='white')
print('Saved fresh DocVQA budget plot')
