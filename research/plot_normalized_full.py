"""Publication-style paired confidence intervals from verified output files."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DAY=Path('D:/MASQuant复现/results/server-author/20261204并行对照')
FULL=DAY/'全量验证完成'
paired=json.loads((FULL/'masquant-normalized-modal-full-20261204/full-paired.json').read_text(encoding='utf8'))
doc=json.loads((FULL/'masquant-normalized-docvqa-20261204/docvqa-primary-high-paired.json').read_text(encoding='utf8'))
rows=[]
for key,label in [('textvqa_full','TextVQA: 5,000 questions'),('ocrbench_full','OCRBench: 1,000 questions')]:
    r=paired[key];rows.append({'label':label,'gain':r['gain_pp'],'ci':r['paired_cluster_bootstrap95_pp']})
r=doc['primary_normalized_minus_legacy_high'];rows.append({'label':'DocVQA: 256 fresh pages','gain':r['gain_pp'],'ci':r['document_bootstrap_95ci_pp']})
fig,ax=plt.subplots(figsize=(10,4.1));fig.subplots_adjust(left=.29,right=.96,top=.75,bottom=.22)
for i,row in enumerate(rows):
    y=len(rows)-1-i;gain=row['gain'];lo,hi=row['ci'];color='#1665a8' if lo>0 else '#68727d'
    ax.errorbar(gain,y,xerr=[[gain-lo],[hi-gain]],fmt='o',color=color,elinewidth=2,capsize=5,markersize=7)
    ax.annotate(f'{gain:+.2f}  [{lo:.2f}, {hi:.2f}]',(hi,y),xytext=(7,0),textcoords='offset points',va='center',fontsize=10)
ax.axvline(0,color='#9a4141',linestyle='--',linewidth=1);ax.set_yticks([2,1,0],[r['label'] for r in rows]);ax.set_ylim(-.6,2.6);ax.set_xlim(-3,11);ax.set_xlabel('Accuracy / ANLS change (percentage points), paired 95% interval')
ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',color='#e5e7eb');ax.set_axisbelow(True);ax.tick_params(axis='y',length=0)
fig.suptitle('Normalized A4 calibration versus the legacy A4 configuration',fontsize=14,x=.5,y=.96)
fig.text(.5,.855,'Same group64 ordering and 1,027,104,768-byte BF16 CMC storage',ha='center',fontsize=10,color='#424b57')
fig.text(.02,.04,'Bootstrap: 20,000 image/document-cluster draws, seed 20261204.\nLegacy smoothing was trained at A8; normalized smoothing at A4. This comparison includes both training changes.',fontsize=8.5,color='#555f6b')
out=DAY/'图表';out.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(out/('normalized_full_paired_20261204.'+ext),dpi=220,facecolor='white')
(out/'normalized_full_paired_20261204.json').write_text(json.dumps({'rows':rows,'comparison':'Whole calibration change, identical inference scale count and CMC storage','textvqa_excluding_development_images':paired['textvqa_excluding_all_development_images']},indent=2)+'\n',encoding='utf8')
print('Saved paired plot and source data')
