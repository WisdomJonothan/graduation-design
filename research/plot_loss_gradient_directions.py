"""Render the eight-example gradient diagnostic; these are not QA results."""
import hashlib
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
 source=Path(__file__).with_name('loss-gradient-block0-result.json');data=json.loads(source.read_text(encoding='utf8'))
 assert data['verified'] and data['model_parameters_unchanged'] and data['model_optimizer_steps']==0 and len(data['samples'])==8
 dest=Path('D:/MASQuant复现/results/server-author/20261204并行对照/图表');dest.mkdir(exist_ok=True)
 angle=lambda v:math.degrees(math.acos(max(-1,min(1,v))))
 methods=[('L0__L1','Joint .5 vs joint 1','#0072B2','o'),('L1__L2','Joint 1 vs modality means','#D55E00','s'),('L0__L2','Joint .5 vs modality means','#009E73','^')]
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
 fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
 for panel,(axis,title) in enumerate(zip(axes,['Gradient direction','One fresh AdamW update (BF16)'])):
  for key,label,color,marker in methods:
   vals=[row['combined_comparisons'][key]['cosine'] if panel==0 else row['fresh_adam_update']['native_bf16_cpu']['comparisons'][key]['cosine'] for row in data['samples']]
   axis.plot(range(1,9),[angle(v) for v in vals],label=label,color=color,marker=marker,linewidth=1.7,markersize=5)
  axis.axhline(0,color='0.4',linestyle='--',linewidth=1);axis.set(title=title,xlabel='Calibration example',xticks=range(1,9),ylim=(-1,38));axis.grid(axis='y',color='0.92')
 axes[0].set_ylabel('Angle between update directions (degrees)')
 fig.suptitle('Loss normalization: direction changes in decoder block 0',fontsize=14,y=.97)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.105),ncol=3,frameon=False,fontsize=9)
 delta=angle(data['samples'][0]['direct_public_half_vs_recombined_L0']['cosine'])
 fig.text(.5,.065,f'Sample 1: native BF16 joint-loss backward vs FP32 recombination differs by {delta:.2f} degrees.',ha='center',fontsize=8,color='0.35')
 fig.text(.5,.025,'Eight fixed calibration examples; original W4A8 initialization; no model optimization or QA evaluation.',ha='center',fontsize=8,color='0.35')
 fig.subplots_adjust(left=.075,right=.985,top=.82,bottom=.26,wspace=.1)
 stem=dest/'损失归一化梯度方向_20261204';fig.savefig(str(stem)+'.png',dpi=180);fig.savefig(str(stem)+'.svg')
 record={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'scope':data['scope'],'samples':8,'no_model_optimizer_steps':True,'units':'degrees, arccos of measured cosine','matplotlib':matplotlib.__version__}
 Path(str(stem)+'.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(str(stem)+'.png')


if __name__=='__main__':main()
