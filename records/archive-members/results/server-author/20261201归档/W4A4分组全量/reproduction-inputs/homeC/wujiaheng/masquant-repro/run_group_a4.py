"""Prepared calibration/evaluation entry. Calibration is NOT run during preparation."""
import os,sys,argparse,json,runpy,hashlib
from pathlib import Path
import torch
from group_a4 import EnergyCollector,install,cpu_test

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['cpu-test','calibrate','evaluate']);p.add_argument('--root',default=str(Path.home()/'masquant-repro'));p.add_argument('--variant',choices=['per-token','group64','shared','modal'],default='per-token');p.add_argument('--mapping',required=True);p.add_argument('--output');a=p.parse_args()
 root=Path(a.root).resolve();sys.path[:0]=[str(root),str(root/'author/masquant')]
 if a.stage=='cpu-test':print(cpu_test(root/'author/masquant'));return
 from quantize.int_linear import QuantLinear
 import main as author_main
 scales=next((root/'results/w4a8-work/training').rglob('mas_parameters.pth'))
 cmc=root/'results/w4a8-work/cmc-rank02.pt'
 def evaluate(llm,args,logger):
  model=llm.model.cuda().eval();mods=[(n,m) for n,m in model.named_modules() if isinstance(m,QuantLinear)]
  assert len(mods)==252 and sum(m.Lv is not None for n,m in mods)==216
  if a.stage=='calibrate':
   path=Path(a.mapping)
   if path.exists():raise FileExistsError(path)
   collector=EnergyCollector();handles=[]
   for name,m in mods:
    phase=[0]
    def start(module,args,phase=phase):phase[0]=0
    def observe(q,args,name=name,phase=phase):
     idx=phase[0];phase[0]+=1
     if idx in (1,2):collector.update(name,'image' if idx==1 else 'text',args[0])
    def finish(module,args,out,phase=phase):assert phase[0]==3
    handles.extend([m.register_forward_pre_hook(start),m.act_quantizer.register_forward_pre_hook(observe),m.register_forward_hook(finish)])
   cache=root/'author/masquant/cache/dataloader_Qwen2.5-VL-3B-Instruct_text-vision_128.cache'
   data=torch.load(cache,map_location='cpu',weights_only=False);assert len(data)==128
   with torch.inference_mode():
    for i,e in enumerate(data):
     model(**{k:v.cuda() for k,v in e.items() if isinstance(v,torch.Tensor)},use_cache=False)
     print('calibration',i+1,128,flush=True)
   for h in handles:h.remove()
   mapping=collector.finalize([(n,m.in_features) for n,m in mods])
   meta={'sample_count':128,'scale_source':str(scales),'scale_sha256':hashlib.sha256(scales.read_bytes()).hexdigest(),'cmc':str(cmc),'definition':'per nonzero token channel squared activation / token mean square; within sample mean; samples equal; shared=equal average of text and image energies; stable descending sort','group':64,'seed':2,'calibration_path':'actual A8-scale W4A4 per-token unmodified model','down_proj':'author masks absent, all tokens text branch; image fallback=text, recorded individually','scores_used':False,'scales_per_token_baseline':252,'scales_per_token_group64':sum(m.in_features//64 for n,m in mods),'shared_perm_bytes_int64':sum(m.in_features*8 for n,m in mods),'modal_perm_bytes_int64':sum(m.in_features*16 for n,m in mods),'extra_inverse_perm_same_size':True}
   path.parent.mkdir(parents=True,exist_ok=True);torch.save({'mappings':mapping,'metadata':meta},path);path.with_suffix('.json').write_text(json.dumps(meta,indent=2));return
  d=torch.load(a.mapping,map_location='cpu',weights_only=True)
  assert d['metadata']['scale_sha256']==hashlib.sha256(scales.read_bytes()).hexdigest()
  install(model,a.variant,d['mappings'])
  out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=False)
  (out/'group_manifest.json').write_text(json.dumps({'variant':a.variant,'mapping_meta':d['metadata'],'weights_changed':False,'CMC_changed':False,'max_new_tokens':128,'EOS_bias':0},indent=2))
  from clip_holdout_eval import evaluate_model
  evaluate_model(str(root/'models/Qwen2.5-VL-3B-Instruct'),model,out,32)
 author_main.evaluate=evaluate
 os.environ.update(inference_mode='split_scales',DECODE_CACHE='1',EOS_BIAS='0')
 sys.argv=['infer_mas.py','--model',str(root/'models/Qwen2.5-VL-3B-Instruct'),'--net','qwen2.5-vl-3b','--mode','infer','--wbits','4','--abits','4','--quantize','--LR','--rank','.2','--quant_cmc','0','--scales_path',str(scales),'--save_low_rank_adapters',str(cmc),'--output_dir',str(Path(a.mapping).resolve().parent/'loader')]
 os.chdir(root/'author/masquant');runpy.run_path(str(root/'author/masquant/infer_mas.py'),run_name='__main__')
if __name__=='__main__':main()
