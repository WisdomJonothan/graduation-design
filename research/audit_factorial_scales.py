"""Describe signed text/vision smoothing scales; no quality claim from parameter distances."""
import json
from pathlib import Path
import sys


def main():
 import torch
 torch.set_num_threads(4)
 parent=Path('/homeB/wujiaheng');sys.path.append(str(parent/'masquant-train-group64-20261203'))
 from qwen_vl_layout import projection_shapes
 root=Path('/homeC/wujiaheng/masquant-repro');shapes=projection_shapes(json.loads((root/'models/Qwen2.5-VL-3B-Instruct/config.json').read_text()))
 definitions={
  'author_A4_contiguous':parent/'masquant-train-group64-20261203',
  'author_A4_modal':parent/'masquant-train-modal64-20261204',
  'normalized_A4_contiguous':parent/'masquant-normalized-contig64-a4-20261204',
  'normalized_A4_modal':parent/'masquant-normalized-modal64-a4-20261204',
  'normalized_A8_global':parent/'masquant-normalized-global-a8-20261204'}
 report={'scope':'Parameter distribution after completed calibration; not inference MSE or QA accuracy. Negative scales are not inherently invalid.', 'arms':{}}
 paths={k:Path(json.loads((s/'full-done.json').read_text())['checkpoint']) for k,s in definitions.items()}
 paths['author_A8_global']=next((root/'results/w4a8-work/training').rglob('mas_parameters.pth'))
 for label,path in paths.items():
  values=torch.load(path,map_location='cpu',weights_only=True);texts=[];visions=[];layers=[]
  for name,(n,k) in shapes.items():
   if name.endswith('.down_proj'):continue
   layer,suffix=name.split('.',4)[3:];a=values[int(layer)][suffix+'.text_smooth_scale'].float();b=values[int(layer)][suffix+'.vision_smooth_scale'].float()
   assert a.shape==b.shape==(k,) and torch.isfinite(a).all() and torch.isfinite(b).all() and (a!=0).all() and (b!=0).all()
   ratio=(b/a).abs().log2().abs();layers.append({'name':name,'opposite_sign_elements':int((a.sign()!=b.sign()).sum()),'median_abs_log2_ratio':float(ratio.median()),'p95_abs_log2_ratio':float(torch.quantile(ratio,.95))})
   texts.append(a);visions.append(b)
  a,b=torch.cat(texts),torch.cat(visions);r=(b/a).abs().log2().abs()
  report['arms'][label]={'checkpoint':str(path),'active_elements_per_modality':a.numel(),
                         'negative_text':int((a<0).sum()),'negative_vision':int((b<0).sum()),'opposite_sign_elements':int((a.sign()!=b.sign()).sum()),
                         'text_min_abs':float(a.abs().min()),'vision_min_abs':float(b.abs().min()),
                         'median_abs_log2_vision_text_ratio':float(r.median()),'p95_abs_log2_vision_text_ratio':float(torch.quantile(r,.95)),
                         'p99_abs_log2_vision_text_ratio':float(torch.quantile(r,.99)),'rows':layers}
  print(label,{k:v for k,v in report['arms'][label].items() if k!='rows'},flush=True)
 out=parent/'masquant-factorial-20261204/smoothing-distributions.json';out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
