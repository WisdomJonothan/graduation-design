"""Frozen TextVQA128 pilot for each completed calibration, with its own verified CMC."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys
import time
from factorial_common import *


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--root',type=Path,default=Path('/homeC/wujiaheng/masquant-repro'));ap.add_argument('--rank',type=float,choices=(.05,.2),required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--gpu-cap-mib',type=int,default=12800)
 a=ap.parse_args();stage,project,out=a.stage.resolve(),a.root.resolve(),a.output.resolve()
 require(stage in out.parents and not out.exists(),'Use a fresh arm-specific output directory')
 profile,registration,trained=verify_training(stage,project);bank=read(stage/'factorial-cmc-done.json')
 require(bank['verified'] and bank['profile']==profile and bank['scales_sha256']==trained['checkpoint_sha256'] and bank['training_done_sha256']==digest(stage/'full-done.json'),'Wrong CMC provenance')
 scales,cmc=Path(bank['scales']),Path(bank['cmc'])
 require(digest(scales)==bank['scales_sha256'] and digest(cmc)==bank['cmc_sha256'],'Changed scales/CMC')
 sys.path.extend([str(HISTORICAL),str(stage.parent/'masquant-equal-a4-20261203'),str(stage.parent/'masquant-budget-20261202'),str(stage.parent/'masquant-stream-infer-20261201')])
 import torch
 torch.set_num_threads(4);require(torch.cuda.device_count()==1,'Lease one GPU')
 torch.cuda.set_per_process_memory_fraction(a.gpu_cap_mib*2**20/torch.cuda.get_device_properties(0).total_memory)
 import eval_train_contiguous64_128 as control
 import eval_budget as budget
 from qwen_vl_layout import projection_shapes
 model_path=project/'models'/MODEL;shapes=projection_shapes(read(model_path/'config.json'))
 plan_path=stage.parent/'masquant-replication128-20261201/plan.json';plan=control.load_plan(plan_path)
 cache=project/'author/masquant/cache'/CACHE
 mappings=torch.load(MAP,map_location='cpu',weights_only=True)['mappings'] if profile['order']=='modal' else None
 sys.path[:0]=[str(project/'author/masquant'),str(project)]
 import main as author
 from quantize.int_linear import QuantLinear
 require(Path(inspect.getfile(QuantLinear)).resolve()==project/'author/masquant/quantize/int_linear.py','Training overlay leaked into evaluation')
 os.environ.update(inference_mode='split_scales',DECODE_CACHE='1',EOS_BIAS='0',HF_HUB_OFFLINE='1',STUDY_QUESTION_PLAN=str(plan_path))
 out.mkdir();(out/'evaluation-plan.json').write_bytes(plan_path.read_bytes())
 def evaluate(llm,args,logger):
  model=llm.model.cuda().eval();modules=[(n,m) for n,m in model.named_modules() if isinstance(m,QuantLinear)]
  require(set(n for n,m in modules)==set(shapes),'Wrong252 projection coverage')
  compensated=0;factor_bytes=0
  for name,m in modules:
   n,k=shapes[name]
   require(m.weight_quantizer.n_bits==4 and m.weight_quantizer.symmetric and not m.weight_quantizer.group_size and m.act_quantizer.n_bits==profile['activation_bits'] and m.act_quantizer.symmetric,'Wrong quantization coverage/grain')
   require(tuple(m.q_weight.shape)==(n,k) and m.La is m.Ra is None,'Wrong matrix shape or audio factors')
   if name.endswith('down_proj'):require(m.Lv is m.Rv is None,'Unexpected down CMC');continue
   rank=max(32,int(min(n,k)*a.rank));require(m.Lv.shape==(k,rank) and m.Rv.shape==(rank,n) and m.Lv.dtype==m.Rv.dtype==torch.bfloat16,'Wrong CMC shape/storage')
   compensated+=1;factor_bytes+=sum(t.numel()*t.element_size() for t in (m.Lv,m.Rv))
  require(compensated==216 and factor_bytes=={.05:262545408,.2:1027104768}[a.rank],'CMC budget changed')
  if profile['order']!='global':
   entries=mappings if mappings is not None else {name:{kind:torch.arange(k) for kind in ('text','image','shared')} for name,(n,k) in shapes.items()}
   budget.configure(model,dict.fromkeys(shapes,64),entries,13104,shapes,separate_orders=profile['order']=='modal')
  metadata={'profile':profile,'rank_ratio':a.rank,'mode':f"W4A{profile['activation_bits']} simulated",'cmc_bf16_bytes':factor_bytes,
            'decoder_quantized_linear_layers':252,'cmc_projections':216,'dtype':str(model.dtype),
            'scales_per_token':252 if profile['order']=='global' else 13104,'eos_bias':0,'max_new_tokens':128,
            'scales':str(scales),'smoothing_sha256':bank['scales_sha256'],'cmc':str(cmc),'cmc_sha256':bank['cmc_sha256'],
            'mapping_sha256':MAP_SHA if profile['order']=='modal' else None,'training_registration_sha256':trained['registration_sha256'],
            'evaluation_wrapper_sha256':digest(Path(__file__)),'quantizer_source_sha256':digest(project/'author/masquant/quantize/quantizer.py')}
  metadata['smoke']=budget.verify_generation(model,model_path,cache,modules)
  if profile['activation_bits']==4:
   from decode_fast import install,validate
   data=torch.load(cache,map_location='cpu',weights_only=False)
   fixtures=[{k:v for k,v in data[i].items() if k in control.TENSOR_KEYS} for i in (0,1,39,119)]
   state=install(model);metadata['fast_decode']=validate(model,state,fixtures,out/'decode-equivalence')
   require(metadata['fast_decode']['passed'] and not metadata['fast_decode']['mismatches'],'Decode optimization changed outputs')
  save(out/'run.json',metadata)
  import textvqa_by_manifest as formal
  started=time.monotonic();control.trace_formal_inputs(formal.evaluate_model,formal.adapter.LMMClass,model_path,model,out,128,plan)
  summary=control.check_results(out,plan_path)
  require(digest(out/'input_tensor_trace.jsonl')=='39e19200114e43bc24fec3d1cc742b48c1a357dca75ab330e63d036eb1cc01e3','Actual128 inputs differ from fixed control')
  metadata.update(summary,verified=True,failures=0,seconds=time.monotonic()-started,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  input_tensor_trace_sha256=digest(out/'input_tensor_trace.jsonl'),per_question_scores_sha256=digest(out/'per_question_scores.jsonl'))
  save(out/'factorial-eval-done.json',metadata)
 author.evaluate=evaluate
 source=project/'author/masquant/infer_mas.py';code=source.read_text()
 replacements={'from quantize.infer_quant import mas_quantize_model':'from stream_mas import mas_quantize_model','torch.load(save_low_rank_adapters)':'read_cmc(save_low_rank_adapters)'}
 for old,new in replacements.items():require(code.count(old)==1,'Unexpected original infer entry');code=code.replace(old,new)
 from stream_mas import read_cmc
 from cmc_rank_replay import truncate
 def read_factors(path):
  factors=read_cmc(path)
  if a.rank!=.2:factors['vision']=truncate(factors['vision'],a.rank)
  return factors
 sys.argv=[str(source),'--model',str(model_path),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits',str(profile['activation_bits']),
           '--quantize','--LR','--rank','.2','--quant_cmc','0','--scales_path',str(scales),'--save_low_rank_adapters',str(cmc),'--output_dir',str(out/'loader')]
 os.chdir(out)
 exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source),'read_cmc':read_factors})
 require((out/'factorial-eval-done.json').exists(),'Formal callback not completed')


if __name__=='__main__':main()
