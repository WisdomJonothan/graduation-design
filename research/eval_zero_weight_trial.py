"""Extra diagnostic: exclude quantized-zero weight columns from activation ranges only."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import types


def main():
 ap=argparse.ArgumentParser(add_help=False);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
 a,_=ap.parse_known_args();stage,out=a.stage.resolve(),a.output.resolve()
 sys.path.extend(['/homeB/wujiaheng/masquant-equal-a4-20261203','/homeB/wujiaheng/masquant-budget-20261202'])
 import torch
 import torch.nn.functional as F
 import eval_factorial128 as evaluator
 import eval_budget as budget
 from factorial_common import save,digest
 original_verify=budget.verify_generation;original_save=evaluator.save;audit={}
 def verify(model,model_path,cache,modules):
  assert not audit
  total_bytes=0;total_columns=0;changed=[]
  for name,module in modules:
   weight=module.q_weight;zero=(weight==0).all(0);count=int(zero.sum())
   if not count:continue
   # Independent actual-device linear identity before changing the activation quantizer.
   x=torch.linspace(-1,1,module.in_features,device=weight.device,dtype=torch.bfloat16).reshape(1,1,-1)
   x=x.expand(1,2,-1).contiguous();x[:,:,::7]*=100
   ref=F.linear(x,weight,module.bias);check=F.linear(x.masked_fill(zero,0),weight,module.bias)
   assert torch.equal(ref,check),'Mask changed the unquantized-activation main linear map'
   quantizer=module.act_quantizer;previous=quantizer.forward;ptr=weight.untyped_storage().data_ptr()
   quantizer.register_buffer('_zero_weight_columns',zero,persistent=False)
   def install(q,old):
    def forward(self,value):return old(value.masked_fill(self._zero_weight_columns,0))
    q.forward=types.MethodType(forward,q)
   install(quantizer,previous)
   assert module.q_weight.untyped_storage().data_ptr()==ptr
   total_bytes+=zero.untyped_storage().nbytes();total_columns+=count
   changed.append({'name':name,'zero_columns':count,'input_width':module.in_features,'unquantized_main_exact':True})
  audit.update({'intervention':'Zero input coordinates only at the activation quantizer when the deployed shared W4 weight column is identically zero. CMC unquantized inputs, weights, scales and factors unchanged.',
                'changed_projections':len(changed),'zero_columns':total_columns,'resident_boolean_mask_bytes':total_bytes,
                'no_parameters_refit':True,'rows':changed,'source_sha256':digest(Path(__file__))})
  save(out/'zero-weight-mask-audit.json',audit)
  return original_verify(model,model_path,cache,modules)
 def write(path,record):
  if Path(path).name in ('run.json','factorial-eval-done.json'):
   record={**record,'intervention':'zero_weight_activation_range_mask','intervention_audit':audit}
  return original_save(path,record)
 budget.verify_generation=verify;evaluator.save=write
 evaluator.main()


if __name__=='__main__':main()
