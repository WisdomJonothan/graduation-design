"""Check whether quantized-zero weight columns contaminate native A4 activation ranges."""
import json
from pathlib import Path
import sys


def main():
 import torch
 import torch.nn.functional as F
 torch.set_num_threads(4)
 parent=Path('/homeB/wujiaheng');budget=parent/'masquant-budget-20261202';stage=parent/'masquant-normalized-modal64-a4-20261204'
 sys.path.insert(0,str(budget/'graph-gap-stage'))
 from fit_widths import setup,active_scales,load_weight
 root=Path('/homeC/wujiaheng/masquant-repro');group,act,wq=setup(root)
 audit=json.loads((stage/'active-scale-audit.json').read_text());small=min(audit['text']['rows'],key=lambda x:x['min_abs']);name=small['name']
 model=root/'models/Qwen2.5-VL-3B-Instruct';index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
 w=load_weight(model,index,name,'cpu');done=json.loads((stage/'full-done.json').read_text());parameters=torch.load(done['checkpoint'],map_location='cpu',weights_only=True);st,sv=active_scales(parameters,name,w)
 qw=wq(w*st);zero=(qw==0).all(0);assert zero.any();mapping=torch.load(parent/'masquant-group64-20261201/mapping.pt',map_location='cpu',weights_only=True)['mappings'][name]
 inputs={'text':[],'vision':[]}
 for i in range(128):
  trace=torch.load(budget/'traces-v3'/f'sample-{i:03}.pt',map_location='cpu',weights_only=True,mmap=True);x=trace['features'][name];ni=len(trace['image_positions']);inputs['vision'].append(x[:ni].clone());inputs['text'].append(x[ni:].clone())
 result={'scope':'One projection selected by smallest saved text scale, before new QA outcomes; clean teacher features from128 previously seen calibration examples. This is not a QA result.',
         'projection':name,'minimum_text_scale':float(st.abs().min()),'zero_weight_columns':int(zero.sum()),'zero_columns':zero.nonzero().flatten().tolist(),'rows':{}}
 with torch.inference_mode():
  for kind,scale,order in [('text',st,mapping['text']),('vision',sv,mapping['image'])]:
   x=torch.cat(inputs[kind]);z=x/scale;masked=z.masked_fill(zero,0);before=F.linear(z,qw);after=F.linear(masked,qw)
   assert torch.equal(before,after),'The unchanged quantized-weight linear map must be bitwise identical without activation quantization'
   inv=torch.argsort(order);q=group(z,act,order,group=64,bits=4,inverse=inv);qm=group(masked,act,order,group=64,bits=4,inverse=inv)
   y=F.linear(q,qw);ym=F.linear(qm,qw);error=(y.float()-before.float()).square().sum(-1);newerror=(ym.float()-before.float()).square().sum(-1)
   peak=z.index_select(-1,order).reshape(len(z),-1,64).abs().amax(-1);peakm=masked.index_select(-1,order).reshape(len(z),-1,64).abs().amax(-1)
   result['rows'][kind]={'n':len(z),'unquantized_main_exact':True,'old_activation_error_sum':float(error.sum()),'masked_activation_error_sum':float(newerror.sum()),
                         'activation_error_reduction_percent':float((1-newerror.sum()/error.sum())*100),
                         'improved_same_worse_rows':[int((newerror<error).sum()),int((newerror==error).sum()),int((newerror>error).sum())],
                         'group_peak_reduced_fraction':float((peakm<peak).float().mean()),'maximum_group_peak_ratio':float((peak/peakm.clamp_min(1e-30)).max())}
 out=parent/'masquant-factorial-20261204/zero-weight-channel-probe.json';out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
