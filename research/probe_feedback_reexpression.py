"""Separate basis/coordinate arithmetic from the frozen feedback repair on real CPU traces."""
import argparse
import json
import math
from pathlib import Path
import sys
import time


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--budget',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 a=ap.parse_args();b=a.budget;sys.path.insert(0,str(b/'graph-gap-stage'))
 import torch
 import torch.nn.functional as F
 from probe_cmc_output_feedback import orth_rows,run_feedback
 from audit_training_inference_gap import NAMES,checked_quant,read_image_rows
 from fit_widths import active_scales,checkpoint_scales,load_weight,setup,sha256
 from probe_actual_residual_refit import model_bias,scores,target_norm,INPUT_SHA,MAP_SHA,SCALE_SHA
 from qwen_vl_layout import projection_shapes
 torch.set_num_threads(6);group,act,wq=setup(a.root)
 old=json.loads((b/'output-feedback-stage/feedback.json').read_text());cap=json.loads((b/'traces-v3/capture.json').read_text())
 require=lambda ok:None if ok else (_ for _ in ()).throw(ValueError('Frozen reference differs'))
 require(old['completed']);shapes=projection_shapes(cap['model_config']);features,counts,inputs=read_image_rows(b/'traces-v3',cap,shapes)
 sp,scale=checkpoint_scales(a.root,8);mp=b.parent/'masquant-group64-20261201/mapping.pt'
 require(inputs==INPUT_SHA and counts==[8]*128 and sha256(sp)==SCALE_SHA and sha256(mp)==MAP_SHA)
 mapping=torch.load(mp,map_location='cpu',weights_only=True)['mappings'];model=Path(cap['model']);index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
 bank=torch.load(a.root/'results/w4a8-work/cmc-rank02.pt',map_location='cpu',weights_only=True,mmap=True)['vision']
 report={'scope':'Exploratory clean-feature arithmetic diagnostic; six projections, same128 calibration images, last64 previously viewed feature-holdout. Not QA or independent validation.',
         'question':'Can the BF16 basis/physical-coordinate re-expression itself explain part of the feedback change?',
         'inputs_sha256':inputs,'source_sha256':sha256(Path(__file__)),'alphas':[0,.25,.5,1],'projections':{},'completed':False}
 a.output.mkdir(exist_ok=True)
 with torch.inference_mode():
  for name in NAMES:
   start=time.monotonic();x=features[name];w=load_weight(model,index,name,'cpu');bias=model_bias(model,index,name)
   st,sv=active_scales(scale,name,w);n,k=w.shape;r=max(32,int(min(n,k)*.05))
   l=bank[name]['L'][:,:r].bfloat16().contiguous();raw_r=bank[name]['R'][:r].bfloat16().contiguous()
   v,_=orth_rows(raw_r);basis=v.T.bfloat16().contiguous();rotation=raw_r.double()@v
   c0=l.double()@rotation;a0=(l.double()/sv.double().unsqueeze(1))@rotation;a1=w.double().T@v
   z=x/sv;order=mapping[name]['image'];qa=group(z,act,order,group=64,bits=4,inverse=torch.argsort(order));qt=checked_quant(wq,w*st,4)
   base=F.linear(qa,qt);main=base+bias if bias is not None else base;target=F.linear(x,w,bias);original=main+(z@l)@raw_r
   old_saved=torch.load(b/'output-feedback-stage'/(name+'.pt'),map_location='cpu',weights_only=True)['arms']['feedback_original_r']
   require(torch.equal(a1.bfloat16(),old_saved['A']) and torch.equal(basis,old_saved['R']))
   z_exact=x.double()/sv.double();reference=(z_exact@l.double())@raw_r.double();basis_ref=(z_exact@c0)@v.T;physical_ref=(x.double()@a0)@v.T
   torch.testing.assert_close(basis_ref,reference,rtol=1e-8,atol=1e-8);torch.testing.assert_close(physical_ref,reference,rtol=1e-8,atol=1e-8)
   outputs={'original_cmc':original,'basis_only':main+(z@c0.bfloat16())@basis}
   for alpha in [0,.25,.5,1]:
    aa=((1-alpha)*a0+alpha*a1).bfloat16().contiguous()
    if alpha==0:out=main+(x@aa)@basis
    elif alpha==1:out=run_feedback(x,main,bias,(aa,basis))
    else:
     no_bias=main if bias is None else main-bias
     out=main+(x@aa-(no_bias@basis.T)*alpha)@basis
    outputs['physical_alpha_'+str(alpha)]=out
   metrics={key:scores(value,target,target_norm(target)) for key,value in outputs.items()}
   native_mode='bf16_with_model_bias' if bias is not None else 'bf16_no_bias'
   old_metric=old['projections'][name]['activation_bits']['4']['arms']['feedback_original_r'][native_mode]['feature_holdout']['relative_mse']
   require(math.isclose(metrics['physical_alpha_1']['feature_holdout']['relative_mse'],old_metric,rel_tol=1e-10,abs_tol=1e-12))
   report['projections'][name]={'rank':r,'factor_bytes_each':2*r*(k+n),'bias':bias is not None,'metrics':metrics,
                               'ideal_float64_basis_max_abs':float((basis_ref-reference).abs().max()),
                               'ideal_float64_physical_max_abs':float((physical_ref-reference).abs().max()),
                               'bf16_basis_output_max_abs_change':float((outputs['basis_only'].float()-original.float()).abs().max()),'seconds':time.monotonic()-start}
   (a.output/'reexpression.json').write_text(json.dumps(report,indent=2)+'\n');print(name,'done',flush=True)
 report['completed']=True;(a.output/'reexpression.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
